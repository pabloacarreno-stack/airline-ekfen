"""
ekfen.py  -  the E.KF.EN model and the benchmark models.

Based on: Alsayed, Al-Jawarneh, Ayyoub and Cameletti (2026), "A hybrid
decomposition-filtering-penalised regression framework for non-stationary
financial time series: an application to aviation stock prices",
Computational Management Science 24:1.

The method has three stages (paper, Sect. 3.4):
  Stage 1  EEMD splits each predictor into IMFs plus a residual.
  Stage 2  A Kalman filter smooths each component.
  Stage 3  Elastic net shrinks the coefficients and keeps the relevant ones.

Models are scored with RSS, RMSE, MAE and MASE (paper, Sect. 3.5).
"""

import numpy as np
import pandas as pd
from PyEMD import EEMD
from sklearn.linear_model import (LinearRegression, RidgeCV, LassoCV,
                                  ElasticNetCV)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit, KFold
from numba import njit

# Cross-validation folds used to pick the penalty strength.
#   "kfold": 10 shuffled folds (standard K-fold, used in the simulation)
#   "time" : 5 forward-moving folds that respect time order (used on stocks)
CV = KFold(n_splits=10, shuffle=True, random_state=0)


def set_cv(kind):
    global CV
    CV = (KFold(n_splits=10, shuffle=True, random_state=0) if kind == "kfold"
          else TimeSeriesSplit(n_splits=5))


# =================================================================== STAGE 1
def eemd_components(x, n_imfs=5, trials=100, seed=0):
    """Split one series into IMF1..IMFn plus a residual (paper Eq. 6).

    IMF1 is the fastest wiggle, the last IMF the slowest cycle, and the
    residual is the long-run trend. The count is fixed at n_imfs so the
    columns line up; any extra slow IMFs are folded into the residual.
    """
    x = np.asarray(x, dtype=float)
    eemd = EEMD(trials=trials, parallel=False)
    eemd.noise_seed(seed)
    imfs = eemd.eemd(x, max_imf=n_imfs)
    out = np.zeros((n_imfs + 1, len(x)))
    k = min(n_imfs, len(imfs))
    out[:k] = imfs[:k]
    out[n_imfs] = x - out[:n_imfs].sum(axis=0)     # residual
    return out


# =================================================================== STAGE 2
def kalman_smooth(c, V=1.0, W=1.0):
    """Local level Kalman filter (paper Eqs. 7 to 13 with A = H = 1).

    State:        z_t = z_{t-1} + w_t      w ~ N(0, W)
    Observation:  c_t = z_t + v_t          v ~ N(0, V)
    V = W = 1 as in the paper (Sect. 3.5). The filter starts from a vague
    guess (z = 0, P very large) and only looks backward, so it can run in
    real time.
    """
    c = np.asarray(c, dtype=float)
    z, P = 0.0, 1e7
    out = np.empty_like(c)
    for t in range(len(c)):
        P = P + W                       # Eq. 10: predicted covariance
        G = P / (P + V)                 # Eq. 11: Kalman gain
        z = z + G * (c[t] - z)          # Eq. 12: update with measurement
        P = (1 - G) * P                 # Eq. 13: updated covariance
        out[t] = z
    return out


# ============================================================ FEATURE SETS
def make_features(X, use_eemd=True, use_kf=True, n_imfs=5, seed=0,
                  decomp=None):
    """Turn the raw predictors into model inputs.

    use_eemd=True,  use_kf=True   -> E.KF   (the paper's method)
    use_eemd=True,  use_kf=False  -> EEMD only
    use_eemd=False, use_kf=True   -> KF only
    use_eemd=False, use_kf=False  -> raw predictors
    decomp: optional precomputed EEMD components, to avoid running it twice
    """
    cols = {}
    for name in X.columns:
        x = X[name].values
        if use_eemd:
            comps = (decomp[name] if decomp is not None
                     else eemd_components(x, n_imfs, seed=seed))
            names = [f"{name}_IMF{j + 1}" for j in range(n_imfs)] + \
                    [f"{name}_resid"]
        else:
            comps, names = [x], [name]
        for cname, c in zip(names, comps):
            cols[cname] = kalman_smooth(c) if use_kf else c
    return pd.DataFrame(cols, index=X.index)


# =================================================================== STAGE 3
@njit(cache=True)
def _threshold(z, lam, kind, gamma):
    """One-coefficient update: SCAD (kind 0) or MCP (kind 1)."""
    a = abs(z)
    soft = np.sign(z) * max(a - lam, 0.0)
    if kind == 1:                                   # MCP
        return soft / (1 - 1 / gamma) if a <= gamma * lam else z
    if a <= 2 * lam:                                # SCAD
        return soft
    if a <= gamma * lam:
        return (np.sign(z) * max(a - gamma * lam / (gamma - 1), 0.0)
                / (1 - 1 / (gamma - 1)))
    return z


@njit(cache=True)
def _cd_path(X, y, lams, kind, gamma):
    """Coordinate descent along a path of penalty values (warm starts).
    X must be standardized and y centered."""
    n, p = X.shape
    B = np.zeros((len(lams), p))
    b = np.zeros(p)
    r = y.copy()
    for k in range(len(lams)):
        for _ in range(2000):
            biggest = 0.0
            for j in range(p):
                z = X[:, j] @ r / n + b[j]
                new = _threshold(z, lams[k], kind, gamma)
                d = new - b[j]
                if d != 0.0:
                    r -= d * X[:, j]
                    b[j] = new
                    biggest = max(biggest, abs(d))
            if biggest < 1e-7:
                break
        B[k] = b
    return B


class _PenalizedCV:
    """SCAD or MCP regression, penalty strength picked by cross-validation.
    (scikit-learn has no SCAD or MCP, so this small solver fills the gap.)"""

    def __init__(self, kind):
        self.kind = {"SCAD": 0, "MCP": 1}[kind]
        self.mixes = [3.7] if kind == "SCAD" else [3.0]

    def _path(self, X, y, lams, g):
        sc = StandardScaler().fit(X)
        ym = y.mean()
        return sc, ym, _cd_path(sc.transform(X), y - ym, lams, self.kind, g)

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Xs = StandardScaler().fit_transform(X)
        best = (np.inf, None, None)
        for g in self.mixes:
            lam_max = np.max(np.abs(Xs.T @ (y - y.mean()))) / len(y)
            lams = lam_max * np.logspace(0, -3, 50)
            err = np.zeros(len(lams))
            for tr, va in CV.split(X):
                sc, ym, B = self._path(X[tr], y[tr], lams, g)
                P = sc.transform(X[va]) @ B.T + ym
                err += ((y[va][:, None] - P) ** 2).mean(axis=0)
            k = int(np.argmin(err))
            if err[k] < best[0]:
                best = (err[k], g, lams[:k + 1])
        _, self.mix_, lams = best
        self.lambda_ = lams[-1]
        self.sc, self.ym, B = self._path(X, y, lams, self.mix_)
        self.coef_ = B[-1]
        return self

    def predict(self, X):
        return self.sc.transform(np.asarray(X, float)) @ self.coef_ + self.ym


class _AdaptiveLassoCV:
    """Adaptive LASSO: weights from a ridge fit, then a weighted LASSO."""

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        b = RidgeCV(alphas=np.logspace(-3, 3, 30)).fit(Xs, y).coef_
        self.w = 1 / (np.abs(b) + 1e-6)
        self.m = LassoCV(cv=CV, max_iter=50000).fit(Xs / self.w, y)
        self.coef_ = self.m.coef_ / self.w
        return self

    def predict(self, X):
        return self.m.predict(self.sc.transform(X) / self.w)


def make_model(name):
    """Build one regression model by name. All inputs are standardized."""
    scaled = lambda est: make_pipeline(StandardScaler(), est)
    if name == "OLS":
        return scaled(LinearRegression())
    if name == "Ridge":
        return scaled(RidgeCV(alphas=np.logspace(-3, 3, 50)))
    if name == "LASSO":
        return scaled(LassoCV(cv=CV, max_iter=50000))
    if name == "adLASSO":
        return _AdaptiveLassoCV()
    if name in ("SCAD", "MCP"):
        return _PenalizedCV(name)
    if name == "EN":
        # Paper Eq. 16. sklearn's l1_ratio = paper's alpha (L1/L2 mix),
        # sklearn's alpha = paper's lambda (strength). Both picked by CV.
        return scaled(ElasticNetCV(l1_ratio=np.linspace(0.1, 1, 10),
                                   alphas=50, cv=CV, max_iter=50000))
    raise ValueError(name)


def coefficients(model, columns):
    """Fitted coefficients, on standardized inputs."""
    c = model.coef_ if hasattr(model, "coef_") else model[-1].coef_
    return pd.Series(c, index=columns)


# ================================================================= METRICS
def metrics(y, yhat):
    """Paper Eqs. 25 to 28. MASE below 1 = better than the naive forecast."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    naive = np.mean(np.abs(np.diff(y)))
    return {"RSS": np.sum(e ** 2),
            "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAE": np.mean(np.abs(e)),
            "MASE": np.mean(np.abs(e)) / naive}


# ========================================================== FULL COMPARISON
REGRESSIONS = ["OLS", "SCAD", "MCP", "Ridge", "adLASSO", "LASSO", "EN"]


def compare(X, y, train_frac=0.7, n_imfs=5, seed=0, cv="kfold"):
    """Fit every model on the first 70% and score it on the last 30%.

    Rows:
      E.KF.<model>  for each of the 7 regressions (paper Table 1)
      EEMD-only EN, KF-only EN, EN-only, OLS (benchmarks, paper Sect. 1)
    Returns (results table, test predictions, E.KF.EN coefficients).
    """
    set_cv(cv)
    n_train = int(len(y) * train_frac)
    y = np.asarray(y, float)
    ytr, yte = y[:n_train], y[n_train:]

    decomp = {c: eemd_components(X[c].values, n_imfs, seed=seed)
              for c in X.columns}                    # decompose once, reuse
    feats = {
        "E.KF": make_features(X, True, True, n_imfs, decomp=decomp),
        "EEMD-only": make_features(X, True, False, n_imfs, decomp=decomp),
        "KF-only": make_features(X, False, True),
        "raw": X,
    }
    runs = [(f"E.KF.{m}", "E.KF", m) for m in REGRESSIONS] + [
        ("EEMD-only EN", "EEMD-only", "EN"),
        ("KF-only EN", "KF-only", "EN"),
        ("EN-only", "raw", "EN"),
        ("OLS", "raw", "OLS"),
    ]

    rows, preds, coef = {}, {"actual": yte}, None
    for label, fset, mname in runs:
        F = feats[fset].values
        model = make_model(mname).fit(F[:n_train], ytr)
        p = model.predict(F[n_train:])
        rows[label] = metrics(yte, p)
        preds[label] = p
        if label == "E.KF.EN":
            coef = coefficients(model, feats["E.KF"].columns)

    idx = X.index[n_train:]
    return pd.DataFrame(rows).T, pd.DataFrame(preds, index=idx), coef
