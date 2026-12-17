# Guide: Setup, Code Walkthrough and Outputs

## Part 1. Setup

### Requirements
- Python 3.13 or 3.14
- Git
- A code editor, for example VS Code with the Python extension

### Get the code
```
git clone https://github.com/pabloacarreno-stack/airline-ekfen.git
cd airline-ekfen
```

### Create a virtual environment and install the pinned packages

Windows (PowerShell):
```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

Mac or Linux:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins exact versions, so results match the README.

---

## Part 2. Project layout

```
airline-ekfen/
  ekfen.py            the model: EEMD, Kalman filter, regressions, metrics
  simulate.py         Monte Carlo simulation from the paper (Sect. 4)
  run_airlines.py     the model applied to AAL and DAL daily returns
  oil_volatility.py   how AAL, DAL and SPY react to oil volatility
  requirements.txt    pinned package versions
  README.md           project summary and results
  GUIDE.md            this file
  data/
    american.xlsx     AAL daily prices (Yahoo Finance export) + annual financials
    delta.xlsx        DAL daily prices (Yahoo Finance export) + annual financials
    drivers/
      uso.xlsx        USO daily prices (oil)
      spy.xlsx        SPY daily prices (market)
  outputs/            tables and charts the scripts write
```

To add a predictor (jet fuel, for example), save a Yahoo Finance export in `data/drivers/`. The file name becomes the variable name, so `jets.xlsx` becomes `jets`. No code changes are needed.

---

## Part 3. Code walkthrough

### ekfen.py: the model

**Stage 1: `eemd_components(x, n_imfs)`.** EEMD splits one series into IMF1 (fastest) through IMFn (slowest) plus a residual. Adding all rows back gives the original series (paper Eq. 6). The number of IMFs is fixed so every run produces the same columns.

**Stage 2: `kalman_smooth(c)`.** A local level Kalman filter smooths each component. Each loop step runs the paper's Eqs. 10 to 13, marked in the comments. The noise settings are V = W = 1, as in the paper. The filter only uses past data.

**`make_feature_sets(X, n_train)`: no look-ahead.** Builds four input sets:

| Set | Meaning |
|---|---|
| E.KF | EEMD + Kalman (the paper's method) |
| EEMD-only | EEMD without the Kalman step |
| KF-only | Kalman filter on the raw predictors |
| raw | the predictors as they are |

Training rows come from an EEMD of the training data only. For each test date, `_endpoint` runs an EEMD on the data up to that date and keeps the last value. That is why the scripts take longer than a single decomposition would: there is one EEMD per test date. EEMD is least accurate at the end of a series, which is the real-time constraint any live use of this model would face.

**Stage 3: `make_model(name)`.** The seven regressions from the paper:
- `OLS`: least squares, no penalty.
- `Ridge`: L2 penalty; shrinks all coefficients.
- `LASSO`: L1 penalty; sets weak coefficients to zero.
- `adLASSO`: LASSO with per-coefficient weights from a ridge fit.
- `SCAD` and `MCP`: penalties that shrink small coefficients and leave large ones almost untouched. scikit-learn has neither, so `_threshold` and `_cd_path` are a small solver written for this project. It raises a `ConvergenceWarning` if it hits its iteration limit.
- `EN`: elastic net; cross-validation picks the L1/L2 mix and the penalty strength.

**`metrics(y, yhat, y_train)`.** RSS, RMSE, MAE and MASE (paper Eqs. 25 to 28). The MASE scale is mean |y(t) − y(t−1)| on the training data.

**`compare(...)`.** Fits every model on the training rows and scores it on the test rows. All models in one call see the same rows and the same information. Extra benchmarks, such as a zero-return forecast, can be passed in.

### simulate.py: Monte Carlo simulation

Follows the paper's Sect. 4: four sine/cosine equations, n = 100 on [0, 9], 70/30 split, seven E.KF regressions plus the benchmarks.
- `generate(seed)` builds one dataset.
- `one_replication(seed)` runs `compare` on it and counts convergence warnings.
- `main` runs replications in parallel on all CPU cores, averages the scores (paper Table 1 format), records how often each model wins, and writes the replication count and warning count to `outputs/simulation/run_info.txt`.

```
python simulate.py --reps 200
```
With no `--reps`, it runs the paper's 2,000 replications. To rebuild the table and chart from saved results without rerunning: `python simulate.py --summarize-only`.

### run_airlines.py: AAL and DAL

1. `read_yahoo` reads a Yahoo export (Excel or CSV), takes Adj Close, and drops dividend lines.
2. `load_all` lines up the airlines and predictors on the same dates.
3. `fuel_exposure` computes fuel as a share of revenue and of operating costs, to compare with the paper's 24.2%.
4. `describe_with_kpss` builds the paper's Table 2 for prices and adds the KPSS test on returns.
5. `return_betas` regresses each airline's daily return on oil and market returns together.
6. The main loop converts prices to daily log returns, builds the walk-forward features once per period, and runs two setups:
   - **same-day**: today's oil and SPY returns explain today's airline return (association).
   - **next-day**: `shift_features` moves the predictors back one day, making it a real forecast.

   Both setups use the same split date. Every model also gets a zero-return benchmark, and the main score is out-of-sample R² against it.
7. `short_long_run` sums the E.KF.EN coefficients by time scale: IMF1 and IMF2 = a few days; IMF3 onward and the residual = weeks to months.

```
python run_airlines.py
```

### oil_volatility.py: oil volatility

1. `build_data` turns prices into daily log returns and computes oil volatility: the 21-day standard deviation of USO returns, times the square root of 252.
2. `return_regressions` tests whether a stock's daily return depends on oil's return and on the day's change in oil volatility, with Newey-West standard errors. The airline regressions include SPY to remove market moves.
3. `volatility_link` tests whether each stock gets more volatile when oil does.
4. `regimes` sorts days into thirds by oil volatility and compares oil betas and volatility across them.
5. `rolling_betas` computes the oil beta over each 63-day window.

```
python oil_volatility.py
```

---

## Part 4. Outputs

| File | Contents |
|---|---|
| `simulation/table1_average_performance.csv` | Average RSS, RMSE, MAE, MASE per model, and how often each model won |
| `simulation/run_info.txt` | Number of replications and convergence warnings |
| `simulation/table1_rmse.png` | Bar chart of average RMSE |
| `table2_descriptive_kpss_2024.csv`, `..._5yr.csv` | Paper Table 2 format, plus KPSS on returns |
| `accuracy_<ticker>_<period>_<setup>.csv` | Scores for every model, including R2_vs_zero |
| `predictions_<ticker>_<period>_<setup>.csv` | Test-period predictions |
| `coefficients_<ticker>_<period>_<setup>.csv` | E.KF.EN coefficients |
| `coefficients_<ticker>_<period>.png` | Chart of same-day E.KF.EN coefficients |
| `r2_2024.png`, `r2_5yr.png` | Out-of-sample R² vs zero return, by model and setup |
| `ekfen_summary.csv` | All scores in one table, with convergence warning counts |
| `return_betas.csv` | Oil and market betas of daily returns |
| `fuel_exposure.csv` | Fuel cost share from the financials |
| `oil_volatility/*.csv`, `*.png` | Oil volatility regressions, regimes and rolling betas |

---

## Part 5. Saving changes to GitHub

In VS Code: open Source Control, type a short message, click **Commit**, then **Sync Changes**.

From the terminal:
```
git add .
git commit -m "Describe the change"
git push
```

---

## Common errors

| Error | Fix |
|---|---|
| `python` not recognized | Use `py` on Windows or `python3` on Mac/Linux |
| `ModuleNotFoundError` | Activate the virtual environment, then `pip install -r requirements.txt` |
| `FileNotFoundError: data/...` | Run the script from inside the `airline-ekfen` folder |
| `ConvergenceWarning` printed | A solver stopped at its iteration limit. Results for that model may be less reliable; the count is recorded in the output files |
