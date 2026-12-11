"""
run_airlines.py  -  apply E.KF.EN to American Airlines (AAL) and Delta (DAL).

Follows the paper's empirical design (Sect. 5) adapted to US airlines:
  - response:   daily adjusted closing price of each airline
  - predictors: oil (USO) and the US market (SPY), daily adjusted closes
  - KPSS test on every series to confirm non-stationarity (paper Table 2)
  - 70% train / 30% test, scored with RSS, RMSE, MAE, MASE
  - runs on 2024 (the paper's sample year) and on the full 5 years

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
from statsmodels.tsa.stattools import kpss

import ekfen

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
AIRLINES = {"AAL": "american.xlsx", "DAL": "delta.xlsx"}
PERIODS = {"2024": ("2024-01-01", "2024-12-31"),        # paper's sample year
           "5yr": ("2021-12-10", "2026-12-10")}


# ------------------------------------------------------------- 1. load data
def read_yahoo(path):
    """Read a Yahoo Finance export (Excel or CSV) and return Adj Close.
    Dividend lines have no price, so they drop out."""
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, sheet_name=0)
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
        fin = pd.read_excel(DATA / f, sheet_name=1, index_col=0)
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
def describe_with_kpss(df):
    """Paper Table 2. KPSS null hypothesis = the series is level stationary.
    A statistic above the 5% critical value (0.463) rejects it."""
    rows = {}
    for c in df.columns:
        stat, pval, _, crit = kpss(df[c].values, regression="c", nlags="auto")
        rows[c] = {"Mean": df[c].mean(), "Median": df[c].median(),
                   "Std. dev.": df[c].std(), "Minimum": df[c].min(),
                   "Maximum": df[c].max(), "Skewness": df[c].skew(),
                   "KPSS": stat,
                   "Non-stationary at 5%": stat > crit["5%"]}
    return pd.DataFrame(rows).T


# ---------------------------------------------------- 4. daily return betas
def return_betas(prices, drivers):
    """Regress daily log returns of each airline on oil and market returns.
    Tests the paper's cited finding (Mollick and Amin 2021) that US airline
    stocks react more strongly to oil than to the broader market."""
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


# ------------------------------------------------------------- 5. charts
def plot_predictions(preds, title, path):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(preds.index, preds["actual"], color="black", lw=1.6, label="Actual")
    ax.plot(preds.index, preds["E.KF.EN"], color="#c0392b", lw=1.2,
            label="E.KF.EN")
    ax.plot(preds.index, preds["OLS"], color="#7f8c8d", lw=1, label="OLS")
    ax.set_title(title)
    ax.set_ylabel("Adjusted close ($)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_coefficients(coef, title, path):
    fig, ax = plt.subplots(figsize=(10, 4))
    coef.plot.bar(ax=ax, color=["#c0392b" if v < 0 else "#2c7fb8"
                                for v in coef])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel("Standardized coefficient")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def short_long_run(coef):
    """Group E.KF.EN coefficients by time scale.
    Short run = IMF1 and IMF2 (fast). Long run = IMF3 onward + residual."""
    out = {}
    for name, v in coef.items():
        drv, comp = name.rsplit("_", 1)
        key = (drv, "short run" if comp in ("IMF1", "IMF2") else "long run")
        out[key] = out.get(key, 0.0) + v
    return pd.Series(out).round(3)


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(exist_ok=True)
    prices, drivers = load_all()
    print(f"Predictors: {list(drivers.columns)}   "
          f"{prices.index[0].date()} to {prices.index[-1].date()}")

    print("\nFuel exposure\n", fuel_exposure())

    betas = return_betas(prices, drivers)
    betas.to_csv(OUT / "return_betas.csv")
    print("\nDaily return betas (5 years)\n", betas)

    summary = []
    for period, (start, end) in PERIODS.items():
        p, d = prices.loc[start:end], drivers.loc[start:end]
        stats = describe_with_kpss(p.join(d))
        stats.to_csv(OUT / f"table2_descriptive_kpss_{period}.csv")
        print(f"\n=== {period}: {len(p)} trading days ===")
        print("Descriptive statistics and KPSS\n", stats.round(4))

        for tic in prices.columns:
            table, preds, coef = ekfen.compare(d, p[tic], train_frac=0.7,
                                               n_imfs=5, cv="time")
            tag = f"{tic}_{period}"
            table.round(4).to_csv(OUT / f"accuracy_{tag}.csv")
            preds.to_csv(OUT / f"predictions_{tag}.csv")
            coef.to_csv(OUT / f"coefficients_{tag}.csv")
            plot_predictions(preds, f"{tic} {period}: test set (last 30%)",
                             OUT / f"predictions_{tag}.png")
            plot_coefficients(coef, f"{tic} {period}: E.KF.EN coefficients",
                              OUT / f"coefficients_{tag}.png")
            print(f"\n{tic} {period}\n{table.round(4)}")
            print("Short run vs long run:\n", short_long_run(coef))
            summary.append(table.loc[["E.KF.EN"]].assign(
                ticker=tic, period=period))

    pd.concat(summary).round(4).to_csv(OUT / "ekfen_summary.csv")
    print(f"\nAll results saved in {OUT}")


if __name__ == "__main__":
    main()
