"""
oil_volatility.py  -  how AAL, DAL and SPY react to oil price volatility.

Oil volatility = 21-day rolling standard deviation of USO daily log
returns, annualized (x sqrt(252)). Then four tests:

  1. Return regressions: each stock's daily return on oil's return and on the
     daily change in oil volatility (Newey-West standard errors).
  2. Volatility link: does each stock get more volatile when oil does?
  3. Regimes: split days into low, medium and high oil volatility (thirds)
     and compare each stock's oil beta, return and volatility in each.
  4. Rolling 63-day oil beta over time, with oil volatility behind it.

Run:  python oil_volatility.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from run_airlines import load_all

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160)

OUT = Path(__file__).parent / "outputs" / "oil_volatility"
VOL_WINDOW = 21          # about one trading month
BETA_WINDOW = 63         # about one quarter
TICKERS = ["AAL", "DAL", "SPY"]


# ------------------------------------------------------------- data
def build_data():
    prices, drivers = load_all()
    px = prices.join(drivers).rename(columns={"spy": "SPY", "uso": "USO"})
    r = np.log(px).diff().dropna()                     # daily log returns
    oil_vol = r["USO"].rolling(VOL_WINDOW).std() * np.sqrt(252)
    stock_vol = r[TICKERS].rolling(VOL_WINDOW).std() * np.sqrt(252)
    df = r.join(oil_vol.rename("oil_vol")).join(stock_vol.add_suffix("_vol"))
    df["d_oil_vol"] = df["oil_vol"].diff()             # daily change in vol
    return df.dropna()


# ------------------------------------------------- 1. return regressions
def return_regressions(df):
    """Stock return = a + b1 * oil return + b2 * change in oil vol
    (+ b3 * market return for the airlines, to remove market moves).
    Newey-West (HAC) standard errors because rolling volatility overlaps."""
    rows = {}
    for t in TICKERS:
        cols = ["USO", "d_oil_vol"] + (["SPY"] if t != "SPY" else [])
        X = sm.add_constant(df[cols])
        m = sm.OLS(df[t], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        rows[t] = {
            "oil return beta": m.params["USO"],
            "t (oil return)": m.tvalues["USO"],
            "oil vol change beta": m.params["d_oil_vol"],
            "t (oil vol change)": m.tvalues["d_oil_vol"],
            "market beta": m.params.get("SPY", np.nan),
            "R2": m.rsquared,
        }
    return pd.DataFrame(rows).T.round(3)


# ---------------------------------------------------- 2. volatility link
def volatility_link(df):
    """Correlation and slope between each stock's 21-day volatility and
    oil's 21-day volatility. Positive = the stock gets choppier when oil does."""
    rows = {}
    for t in TICKERS:
        y, x = df[f"{t}_vol"], df["oil_vol"]
        m = sm.OLS(y, sm.add_constant(x)).fit(
            cov_type="HAC", cov_kwds={"maxlags": VOL_WINDOW})
        rows[t] = {"corr with oil vol": y.corr(x),
                   "slope": m.params["oil_vol"],
                   "t (slope)": m.tvalues["oil_vol"]}
    return pd.DataFrame(rows).T.round(3)


# ------------------------------------------------------------ 3. regimes
def regimes(df):
    """Split days into thirds by oil volatility and compare."""
    df = df.copy()
    df["regime"] = pd.qcut(df["oil_vol"], 3, labels=["low", "medium", "high"])
    rows = {}
    for reg, g in df.groupby("regime", observed=True):
        for t in TICKERS:
            beta = np.cov(g[t], g["USO"])[0, 1] / g["USO"].var()
            rows[(t, reg)] = {
                "oil vol range %": f"{g['oil_vol'].min()*100:.0f}-"
                                   f"{g['oil_vol'].max()*100:.0f}",
                "days": len(g),
                "oil beta": beta,
                "corr with oil": g[t].corr(g["USO"]),
                "ann. return %": g[t].mean() * 252 * 100,
                "ann. volatility %": g[t].std() * np.sqrt(252) * 100,
            }
    t = pd.DataFrame(rows).T
    t.index.names = ["Ticker", "Oil vol regime"]
    num = ["oil beta", "corr with oil", "ann. return %", "ann. volatility %"]
    t[num] = t[num].astype(float).round(3)
    return t


# ---------------------------------------------------------- 4. charts
def rolling_betas(df):
    var = df["USO"].rolling(BETA_WINDOW).var()
    return pd.DataFrame({t: df[t].rolling(BETA_WINDOW).cov(df["USO"]) / var
                         for t in TICKERS}).dropna()


COLORS = {"AAL": "#c0392b", "DAL": "#2c7fb8", "SPY": "#7f8c8d"}


def plot_rolling(df, betas, path):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax2 = ax.twinx()
    ax2.fill_between(df.index, df["oil_vol"] * 100, color="#f0b429",
                     alpha=0.25, label="Oil volatility (right)")
    ax2.set_ylabel("Oil volatility, annualized %")
    for t in TICKERS:
        ax.plot(betas.index, betas[t], color=COLORS[t], lw=1.3,
                label=f"{t} oil beta")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel(f"Rolling {BETA_WINDOW}-day beta to oil (USO)")
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", ncol=4)
    ax.set_title("How AAL, DAL and SPY move with oil, and how that changes "
                 "with oil volatility")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_regimes(reg, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, title in [(axes[0], "oil beta", "Oil beta by regime"),
                           (axes[1], "ann. volatility %",
                            "Stock volatility by regime (%)")]:
        piv = reg[col].unstack(0)[TICKERS].reindex(["low", "medium", "high"])
        piv.plot.bar(ax=ax, color=[COLORS[t] for t in TICKERS], rot=0)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Oil volatility regime")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_vol_link(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True)
    for ax, t in zip(axes, TICKERS):
        ax.scatter(df["oil_vol"] * 100, df[f"{t}_vol"] * 100, s=5,
                   alpha=0.35, color=COLORS[t])
        b = np.polyfit(df["oil_vol"] * 100, df[f"{t}_vol"] * 100, 1)
        xs = np.linspace(df["oil_vol"].min(), df["oil_vol"].max(), 50) * 100
        ax.plot(xs, np.polyval(b, xs), color="black", lw=1)
        ax.set_title(f"{t}  (corr {df[f'{t}_vol'].corr(df['oil_vol']):.2f})")
        ax.set_xlabel("Oil volatility %")
    axes[0].set_ylabel("Stock volatility %")
    fig.suptitle("21-day volatility: stock vs oil")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_data()
    print(f"{df.index[0].date()} to {df.index[-1].date()}, {len(df)} days")
    print(f"Oil volatility: average {df['oil_vol'].mean()*100:.1f}%, "
          f"low {df['oil_vol'].min()*100:.1f}%, "
          f"high {df['oil_vol'].max()*100:.1f}%")

    reg1 = return_regressions(df)
    reg1.to_csv(OUT / "1_return_regressions.csv")
    print("\n1. Daily return on oil return and change in oil volatility\n",
          reg1)

    link = volatility_link(df)
    link.to_csv(OUT / "2_volatility_link.csv")
    print("\n2. Stock volatility vs oil volatility\n", link)

    reg = regimes(df)
    reg.to_csv(OUT / "3_regimes.csv")
    print("\n3. Low, medium and high oil volatility periods\n", reg)

    betas = rolling_betas(df)
    betas.to_csv(OUT / "4_rolling_oil_betas.csv")
    plot_rolling(df, betas, OUT / "rolling_oil_beta.png")
    plot_regimes(reg, OUT / "regimes.png")
    plot_vol_link(df, OUT / "volatility_link.png")
    print(f"\nSaved tables and charts in {OUT}")


if __name__ == "__main__":
    main()
