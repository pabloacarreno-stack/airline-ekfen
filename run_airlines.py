"""
run_airlines.py  -  apply E.KF.EN to American Airlines (AAL) and Delta (DAL).

Follows the paper's empirical design (Sect. 5) adapted to US airlines, with
one deliberate change: the model works on DAILY LOG RETURNS, not prices.
Prices drift over time, and two drifting series can look related when they
are not (spurious regression). Returns do not drift, so a relationship that
holds in training is far more likely to hold out of sample. The KPSS table
shows this: prices are non-stationary, returns are stationary.

  - response:   airline daily log return
  - predictors: oil (USO) and the US market (SPY) daily log returns
  - 70% train / 30% test, scored with RSS, RMSE, MAE, MASE and
    out-of-sample R^2 against a zero-return forecast
  - runs on 2024 (the paper's sample year) and on the full 5 years

Two setups, and every model in a setup gets the same information:
  same-day  : today's oil and SPY returns explain today's airline return.
              This measures association (as in the paper). It is not a
              forecast, because you only know today's oil move at the close.
  next-day  : yesterday's oil and SPY returns predict today's airline return.
              This is a real forecast.
The naive benchmark in both setups is a zero return (tomorrow's price equals
today's), which is the standard random-walk forecast for a stock.

Files it reads:
  data/american.xlsx, data/delta.xlsx   airline prices + annual financials
  data/drivers/*.xlsx or *.csv          one file per predictor (uso, spy)

Run:  python run_airlines.py
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import kpss

import ekfen

# KPSS only reports p-values inside a lookup table; outside it, statsmodels
# warns that the p-value is a bound. We print the statistic and the 5%
# critical value instead, so this one specific warning is not needed.
warnings.filterwarnings("ignore", category=InterpolationWarning)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
AIRLINES = {"AAL": "american.xlsx", "DAL": "delta.xlsx"}
PERIODS = {"2024": ("2024-01-01", "2024-12-31"),        # paper's sample year
           "5yr": ("2021-12-10", "2026-12-10")}
NAIVE = "Zero return (naive)"


# ------------------------------------------------------------- 1. load data
def read_yahoo(path):
    """Read a Yahoo Finance export (Excel or CSV) and return Adj Close.
    Dividend lines have no price, so they drop out."""
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    col = "Adj Close" if "Adj Close" in df.columns else "Close"
    s = pd.to_numeric(df[col], errors="coerce")
    s.index = pd.to_datetime(df["Date"])
    s = s.dropna().sort_index()
    return s[~s.index.duplicated(keep="last")]


def load_all():
    prices = pd.DataFrame({t: read_yahoo(DATA / f) for t, f in AIRLINES.items()})
    files = [f for f in sorted((DATA / "drivers").iterdir())
             if f.suffix.lower() in (".xlsx", ".xls", ".csv")]
    drivers = pd.DataFrame({f.stem.lower(): read_yahoo(f) for f in files})
    data = prices.join(drivers, how="inner").dropna()
    return data[list(AIRLINES)], data[drivers.columns]


def parse_money(v):
    """'50.58B' -> 50.58e9, '-834M' -> -834e6."""
    v = str(v).strip().replace(",", "")
    mult = {"B": 1e9, "M": 1e6, "K": 1e3}.get(v[-1:], 1)
    try:
        return float(v.rstrip("BMK")) * mult
    except ValueError:
        return np.nan


# ------------------------------------------------- 2. fuel cost exposure
def fuel_exposure():
    """Fuel as a share of revenue and of total operating costs.
    The paper cites fuel at 24.2% of global airline operating costs (2019)."""
    rows = {}
    for tic, f in AIRLINES.items():
        fin = pd.read_excel(DATA / f, sheet_name=1, index_col=0,
                            engine="openpyxl")
        fin = fin.dropna(how="all").map(parse_money)
        fin.columns = [c.strftime("%Y") if hasattr(c, "strftime") else str(c)
                       for c in fin.columns]
        rev = fin.loc["Total Revenue"]
        op = fin.loc["Total Operating Profit/Loss"]
        fuel = -fin.loc["Purchased Fuel Power and Gas"]
        opcost = rev - op
        for c in fin.columns:
            rows[(tic, c)] = {"Revenue $B": rev[c] / 1e9,
                              "Fuel $B": fuel[c] / 1e9,
                              "Operating profit $B": op[c] / 1e9,
                              "Fuel % of revenue": 100 * fuel[c] / rev[c],
                              "Fuel % of operating costs":
                                  100 * fuel[c] / opcost[c]}
    t = pd.DataFrame(rows).T.round(2)
    t.to_csv(OUT / "fuel_exposure.csv")
    return t


# -------------------------------------- 3. descriptive stats + KPSS test
def describe_with_kpss(prices, returns):
    """Paper Table 2 for price levels, plus the KPSS test on returns.
    KPSS null hypothesis = the series is level stationary. A statistic above
    the 5% critical value (0.463) rejects it (= non-stationary)."""
    rows = {}
    for c in prices.columns:
        p, r = prices[c], returns[c]
        kp, _, _, crit = kpss(p.values, regression="c", nlags="auto",
                              result_object=False)
        kr, _, _, _ = kpss(r.values, regression="c", nlags="auto",
                           result_object=False)
        rows[c] = {"Mean": p.mean(), "Median": p.median(),
                   "Std. dev.": p.std(), "Minimum": p.min(),
                   "Maximum": p.max(), "Skewness": p.skew(),
                   "KPSS price": kp,
                   "Price non-stationary": kp > crit["5%"],
                   "KPSS return": kr,
                   "Return non-stationary": kr > crit["5%"]}
    return pd.DataFrame(rows).T


# ---------------------------------------------------- 4. daily return betas
def return_betas(prices, drivers):
    """Regress each airline's daily log return on oil and market returns
    together, and compare the two sensitivities. Context: the paper cites
    Mollick and Amin (2021), who found US airline stocks react more to oil
    than to the broad market. These betas test whether that holds here."""
    rows = {}
    r_x = np.log(drivers).diff().dropna()
    for tic in prices.columns:
        r_y = np.log(prices[tic]).diff().dropna()
        X = np.column_stack([np.ones(len(r_x)), r_x.values])
        b, *_ = np.linalg.lstsq(X, r_y.values, rcond=None)
        res = r_y.values - X @ b
        se = np.sqrt(np.diag(res @ res / (len(res) - X.shape[1])
                             * np.linalg.inv(X.T @ X)))
        for i, c in enumerate(r_x.columns, start=1):
            rows[(tic, c)] = {"beta": b[i], "t_stat": b[i] / se[i],
                              "R2": 1 - res.var() / r_y.var()}
    return pd.DataFrame(rows).T.round(3)


# ---------------------------------------------------------- 5. modelling
def shift_features(feats, lag=1):
    """Use features from `lag` days earlier, for the next-day forecast."""
    return {k: v.shift(lag).iloc[lag:] for k, v in feats.items()}


def run_setup(feats, y, n_train, tag):
    """Run all models for one airline, period and setup. Counts solver
    convergence warnings instead of hiding them."""
    y_te = y.iloc[n_train:]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table, preds, coef = ekfen.compare(
            None, y.values, n_train=n_train, features=feats, cv="time",
            extra={NAIVE: np.zeros(len(y_te))})
    n_warn = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    # out-of-sample R^2 against the zero-return forecast: above 0 = better
    rss0 = float((y_te ** 2).sum())
    table["R2_vs_zero"] = 1 - table["RSS"] / rss0
    table.round(6).to_csv(OUT / f"accuracy_{tag}.csv")
    preds.to_csv(OUT / f"predictions_{tag}.csv")
    coef.to_csv(OUT / f"coefficients_{tag}.csv")
    return table, coef, n_warn


def short_long_run(coef):
    """Group E.KF.EN coefficients by time scale of the return series.
    Short run = IMF1 and IMF2 (moves over a few days).
    Long run  = IMF3 onward + residual (swings over weeks to months)."""
    out = {}
    for name, v in coef.items():
        drv, comp = name.rsplit("_", 1)
        key = (drv, "short run" if comp in ("IMF1", "IMF2") else "long run")
        out[key] = out.get(key, 0.0) + v
    return pd.Series(out).round(5)


# ------------------------------------------------------------- 6. charts
def plot_coefficients(coef, title, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    coef.plot.bar(ax=ax, color=["#c0392b" if v < 0 else "#2c7fb8"
                                for v in coef])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel("Coefficient (standardized inputs)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_r2(summary, period, path):
    """Out-of-sample R^2 vs the zero-return forecast, by model and setup."""
    models = ["E.KF.EN", "EEMD-only EN", "KF-only EN", "EN-only", "OLS"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, setup in zip(axes, ["same-day", "next-day"]):
        d = summary[(summary.period == period) & (summary.setup == setup)]
        piv = d.pivot(index="model", columns="ticker",
                      values="R2_vs_zero").reindex(models)
        piv.plot.bar(ax=ax, color=["#c0392b", "#2c7fb8"], rot=20)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"{setup}: {'association' if setup == 'same-day' else 'forecast'}")
        ax.set_xlabel("")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Out-of-sample R² vs zero return")
    fig.suptitle(f"{period}: above 0 = beats the naive forecast")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(exist_ok=True)
    prices, drivers = load_all()
    returns = np.log(prices.join(drivers)).diff().dropna()
    print(f"Predictors: {list(drivers.columns)}   "
          f"{prices.index[0].date()} to {prices.index[-1].date()}")

    print("\nFuel exposure\n", fuel_exposure())

    betas = return_betas(prices, drivers)
    betas.to_csv(OUT / "return_betas.csv")
    print("\nDaily return betas (5 years)\n", betas)

    rows = []
    for period, (start, end) in PERIODS.items():
        p = prices.join(drivers).loc[start:end]
        r = returns.loc[start:end]
        stats = describe_with_kpss(p, r)
        stats.to_csv(OUT / f"table2_descriptive_kpss_{period}.csv")
        print(f"\n=== {period}: {len(r)} daily returns ===")
        print("Descriptive statistics (prices) and KPSS\n", stats.round(4))

        X = r[drivers.columns]
        n_train = int(len(X) * 0.7)
        print(f"Building walk-forward features ({len(X) - n_train} test "
              f"days)...")
        feats = ekfen.make_feature_sets(X, n_train, n_imfs=5, jobs=-1)
        setups = {"same-day": (feats, n_train),
                  "next-day": (shift_features(feats), n_train - 1)}

        for tic in prices.columns:
            for setup, (F, nt) in setups.items():
                y = r[tic].loc[F["raw"].index]
                tag = f"{tic}_{period}_{setup}"
                table, coef, n_warn = run_setup(F, y, nt, tag)
                print(f"\n{tic} {period} {setup}  (convergence warnings: "
                      f"{n_warn})\n{table.round(6)}")
                if setup == "same-day":
                    print("Short run vs long run:\n", short_long_run(coef))
                    plot_coefficients(
                        coef, f"{tic} {period}: E.KF.EN coefficients "
                              "(same-day returns)",
                        OUT / f"coefficients_{tic}_{period}.png")
                for model, m in table.iterrows():
                    rows.append({"ticker": tic, "period": period,
                                 "setup": setup, "model": model, **m,
                                 "convergence_warnings": n_warn})

    summary = pd.DataFrame(rows)
    summary.round(6).to_csv(OUT / "ekfen_summary.csv", index=False)
    for period in PERIODS:
        plot_r2(summary, period, OUT / f"r2_{period}.png")
    print(f"\nAll results saved in {OUT}")


if __name__ == "__main__":
    main()
