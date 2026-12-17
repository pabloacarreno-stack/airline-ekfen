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
The decomposition never sees test data while training (see ekfen.py).
The number of replications is saved in outputs/simulation/run_info.txt.

Run:  python simulate.py              (2,000 replications)
      python simulate.py --reps 200   (quicker)
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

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
    """Run all models on one simulated dataset. Solver convergence warnings
    are counted (not hidden) and reported at the end."""
    X, y = generate(seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table, _, _ = ekfen.compare(X, y, train_frac=0.7, n_imfs=4,
                                    seed=seed, cv="kfold")
    table["rep"] = seed
    table["convergence_warnings"] = sum(
        issubclass(w.category, ConvergenceWarning) for w in caught)
    return table


def main(reps, jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    results = Parallel(n_jobs=jobs, verbose=5)(
        delayed(one_replication)(s) for s in range(reps))
    allr = pd.concat(results).rename_axis("model").reset_index()
    allr.to_csv(OUT / "all_replications.csv", index=False)
    summarize(allr)


def summarize(allr):
    """Build Table 1, run_info.txt and the chart from all_replications.csv.
    Can be rerun on its own:  python simulate.py --summarize-only"""
    reps = allr["rep"].nunique()

    # Table 1 style: average over replications, plus the median, because a
    # few extreme replications can dominate the average
    table = allr.groupby("model")[["RSS", "RMSE", "MAE", "MASE"]].mean()
    table["median_RMSE"] = allr.groupby("model")["RMSE"].median()
    table = table.sort_values("median_RMSE")
    # how often each model had the lowest test RMSE
    wins = allr.loc[allr.groupby("rep")["RMSE"].idxmin(), "model"]
    table["best_RMSE_%"] = (wins.value_counts(normalize=True) * 100) \
        .reindex(table.index).fillna(0)
    table.round(4).to_csv(OUT / "table1_average_performance.csv")
    print(f"\nTest performance over {reps} replications\n",
          table.round(4).to_string())

    # report solver convergence problems instead of hiding them
    warn_reps = allr.groupby("rep")["convergence_warnings"].first()
    print(f"\nConvergence warnings: {int(warn_reps.sum())} in total, "
          f"in {int((warn_reps > 0).sum())} of {reps} replications, "
          f"median {warn_reps.median():.0f} per replication")
    with open(OUT / "run_info.txt", "w") as f:
        f.write(f"replications: {reps}\n"
                f"convergence warnings: {int(warn_reps.sum())} "
                f"(in {int((warn_reps > 0).sum())} replications, "
                f"median {warn_reps.median():.0f} per replication)\n")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#c0392b" if m == "E.KF.EN" else "#7f8c8d" for m in table.index]
    table["median_RMSE"].plot.barh(ax=ax, color=colors, logx=True)
    ax.invert_yaxis()
    ax.set_xlabel("Median test RMSE, log scale (lower is better)")
    ax.set_ylabel("")
    ax.set_title(f"Simulation: {reps} replications, 70/30 split, "
                 "no look-ahead")
    fig.tight_layout()
    fig.savefig(OUT / "table1_rmse.png", dpi=130)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--jobs", type=int, default=-1, help="CPU cores, -1 = all")
    p.add_argument("--summarize-only", action="store_true",
                   help="rebuild the table and chart from all_replications.csv")
    a = p.parse_args()
    if a.summarize_only:
        summarize(pd.read_csv(OUT / "all_replications.csv"))
    else:
        main(a.reps, a.jobs)
