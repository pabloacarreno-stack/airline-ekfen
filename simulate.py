"""
simulate.py  -  Monte Carlo simulation from the paper (Sect. 4).

Data generating process (paper, p.13):
  y(t)  =  0.5t + sin(t) + sin(2t) + cos(t) + cos(6t)
  x1(t) = -0.2t + sin(2t) + cos(t) + sin(5t)            + e(t)
  x2(t) =  0.2t + sin(t)  + cos(6t) + cos(9t)           + e(t)
  x3(t) = -0.7t + sin(t)  + sin(8t) + cos(7t) + cos(13t) + e(t)
  e ~ iid N(0, 1),  n = 100 points on [0, 9]

y is built from harmonics that also appear in the predictors, while the
predictors carry extra harmonics that do not affect y. The test is whether
the method finds the useful components and ignores the rest.

Each replication: first 70% train, last 30% test. Every model is scored with
RSS, RMSE, MAE and MASE against the true y. The paper uses 2,000 replications.

Run:  python simulate.py              (2,000 replications)
      python simulate.py --reps 200   (quicker)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

import ekfen

OUT = Path(__file__).parent / "outputs" / "simulation"


def generate(seed, n=100):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 9, n)
    e = lambda: rng.normal(0, 1, n)
    y = 0.5 * t + np.sin(t) + np.sin(2 * t) + np.cos(t) + np.cos(6 * t)
    X = pd.DataFrame({
        "x1": -0.2 * t + np.sin(2 * t) + np.cos(t) + np.sin(5 * t) + e(),
        "x2": 0.2 * t + np.sin(t) + np.cos(6 * t) + np.cos(9 * t) + e(),
        "x3": (-0.7 * t + np.sin(t) + np.sin(8 * t) + np.cos(7 * t)
               + np.cos(13 * t) + e()),
    })
    return X, y


def one_replication(seed):
    import warnings
    warnings.filterwarnings("ignore")      # hide solver convergence notes
    X, y = generate(seed)
    table, _, _ = ekfen.compare(X, y, train_frac=0.7, n_imfs=4, seed=seed,
                                cv="kfold")
    table["rep"] = seed
    return table


def main(reps, jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    results = Parallel(n_jobs=jobs, verbose=5)(
        delayed(one_replication)(s) for s in range(reps))
    allr = pd.concat(results).rename_axis("model").reset_index()
    allr.to_csv(OUT / "all_replications.csv", index=False)

    # Table 1 style: average over replications
    table = allr.groupby("model")[["RSS", "RMSE", "MAE", "MASE"]].mean()
    table = table.sort_values("RMSE")
    # how often each model had the lowest test RMSE
    wins = allr.loc[allr.groupby("rep")["RMSE"].idxmin(), "model"]
    table["best_RMSE_%"] = (wins.value_counts(normalize=True) * 100) \
        .reindex(table.index).fillna(0)
    table.round(4).to_csv(OUT / "table1_average_performance.csv")
    print(f"\nAverage test performance over {reps} replications\n",
          table.round(4).to_string())

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#c0392b" if m == "E.KF.EN" else "#7f8c8d" for m in table.index]
    table["RMSE"].plot.barh(ax=ax, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Average test RMSE (lower is better)")
    ax.set_title(f"Simulation: {reps} Monte Carlo replications, 70/30 split")
    fig.tight_layout()
    fig.savefig(OUT / "table1_rmse.png", dpi=130)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=-1, help="CPU cores, -1 = all")
    a = p.parse_args()
    main(a.reps, a.jobs)
