# Step-by-Step Guide: Setting Up, Understanding and Running the Code

This guide takes you from an empty computer to the project running and published on GitHub. Part 3 explains what every section of the code does and which part of the paper it comes from.

---

## Part 1. Where you write the code

You write Python in a code editor and run it from a terminal. Use VS Code. It's free and has both built in.

### Step 1. Install Python
1. Go to python.org/downloads and download Python 3.12.
2. Windows: on the first installer screen, check "Add python.exe to PATH" before clicking Install.
3. Mac: run the installer with the default options.
4. Check it worked. Open Terminal (Mac) or Command Prompt (Windows) and type:
   ```
   python --version
   ```
   On a Mac you may need `python3 --version`. You should see `Python 3.12.x`.

### Step 2. Install VS Code
1. Go to code.visualstudio.com and install it.
2. Open VS Code, click the Extensions icon on the left bar (four squares), search "Python", and install the one by Microsoft.

### Step 3. Open the project
1. Unzip `airline-ekfen.zip` somewhere easy to find, for example `Documents/airline-ekfen`.
2. In VS Code: File > Open Folder, then pick the `airline-ekfen` folder.
3. The files appear in the left panel. Click any file to read or edit it.

### Step 4. Open the terminal inside VS Code
Menu: Terminal > New Terminal. A panel opens at the bottom, already inside the project folder. Every command in this guide is typed there.

### Step 5. Create a virtual environment
A virtual environment is a private set of Python packages for this project, so it doesn't conflict with anything else on your computer.

Windows:
```
python -m venv .venv
.venv\Scripts\activate
```
Mac:
```
python3 -m venv .venv
source .venv/bin/activate
```
You'll see `(.venv)` at the start of the terminal line. Activate it again each time you reopen VS Code. VS Code may also ask "select this environment for the workspace". Click Yes.

### Step 6. Install the packages
```
pip install -r requirements.txt
```
This reads `requirements.txt` and installs everything the code uses: numpy, pandas, scikit-learn, EMD-signal (for EEMD), statsmodels (for KPSS), matplotlib, openpyxl, numba and joblib.

---

## Part 2. Project layout

```
airline-ekfen/
  ekfen.py            the model: EEMD, Kalman filter, regressions, metrics
  simulate.py         Monte Carlo simulation from the paper (Sect. 4)
  run_airlines.py     applies the model to AAL and DAL (paper Sect. 5)
  requirements.txt    package list
  README.md           the project front page on GitHub, with results
  GUIDE.md            this file
  data/
    american.xlsx     AAL prices + financials (your upload)
    delta.xlsx        DAL prices + financials (your upload)
    drivers/
      uso.xlsx        oil (your upload)
      spy.xlsx        market (your upload)
  outputs/            tables and charts the scripts write
```

To add a new predictor later (jet fuel, for example), export it from Yahoo Finance and save it in `data/drivers/`. The file name becomes the variable name, so `jets.xlsx` becomes `jets`. You don't need to change any code.

---

## Part 3. Code walkthrough

### ekfen.py: the model

This file holds the method. The other two scripts import it.

**Imports (top of file).** These load the tools: numpy for math, pandas for tables, PyEMD for EEMD, scikit-learn for regressions, numba to speed up one solver.

**Stage 1: `eemd_components(x, n_imfs)`**
Paper p.6 and p.10: EEMD decomposes a non-stationary series into IMFs plus a residual, adding white noise and averaging to fix mode mixing.
- Input: one price series.
- Output: rows IMF1 (fastest wiggles) through IMFn (slowest cycle), plus the residual (long-run trend).
- Adding all rows back together gives the original series (paper Eq. 6).
- `trials=100` is how many noisy copies EEMD averages.
- The number of IMFs is fixed (5 for stocks, 4 for the 100-point simulation) so every run produces the same columns.

**Stage 2: `kalman_smooth(c)`**
Paper p.8 and p.10: the Kalman filter estimates the true hidden state of a noisy series and smooths each component.
- It models each component as a hidden true value plus noise.
- Each loop step runs the paper's equations: predict covariance (Eq. 10), compute the gain (Eq. 11), update the estimate (Eq. 12), update the covariance (Eq. 13). The comments in the code mark each one.
- The gain G is between 0 and 1. Near 1 means trust the new data point. Near 0 means trust the previous estimate, which gives a smoother output.
- The noise settings are V = 1 (measurement noise) and W = 1 (state noise), the values the paper uses. These matter: in testing, a stronger smoothing setting more than doubled the simulation error, because heavy smoothing makes the filter lag behind the signal.
- It only uses past data, so it works in real time.

**`make_features(X, use_eemd, use_kf)`**
Builds the inputs for each version of the model:
| use_eemd | use_kf | Result |
|---|---|---|
| True | True | E.KF (the paper's method) |
| True | False | EEMD-only benchmark |
| False | True | KF-only benchmark |
| False | False | raw predictors |

The paper (p.3) lists these benchmarks: EEMD-only, KF-only, elastic net only, and standard OLS.

**Stage 3: regressions, `make_model(name)`**
Paper p.9 and p.14: elastic net combines the LASSO (L1) and ridge (L2) penalties, balancing shrinkage and selection. The simulation compares OLS, SCAD, MCP, ridge, LASSO, adaptive LASSO and EN.
- `OLS`: plain least squares, no penalty.
- `Ridge`: L2 penalty. Shrinks every coefficient, keeps all of them.
- `LASSO`: L1 penalty. Sets weak coefficients to exactly zero.
- `adLASSO`: LASSO with a weight on each coefficient taken from a first ridge fit, so strong predictors are penalized less.
- `SCAD` and `MCP`: penalties that shrink small coefficients but leave large ones almost untouched. scikit-learn doesn't include them, so `_threshold` and `_cd_path` are a small solver written for this project.
- `EN`: elastic net. It searches the L1/L2 mix and the penalty strength, and cross-validation picks the pair with the lowest error.
- All inputs are standardized (mean 0, std 1) so the penalty treats every component equally.

**`metrics(y, yhat)`**
Paper p.12 and p.13: RSS, RMSE, MAE and MASE. MASE below 1 means the model beats the naive forecast (yesterday's value).
- RSS: sum of squared errors.
- RMSE: typical error size, in dollars for stocks.
- MAE: average absolute error.
- MASE: MAE divided by the average day-to-day change. Below 1, the model beats "tomorrow equals today".

**`compare(X, y, train_frac=0.7)`**
Paper p.14: 70% training data, 30% testing data.
- Splits the data in time order: first 70% train, last 30% test.
- Runs EEMD once and reuses it.
- Fits all 7 E.KF models plus the 4 benchmarks.
- Returns the score table, the test predictions and the E.KF.EN coefficients.
- `cv="kfold"` uses 10 shuffled folds (for the simulation). `cv="time"` uses forward-moving folds so the model never trains on the future (for stocks).

### simulate.py: Monte Carlo simulation

Paper p.13 and p.14: sine and cosine waves create non-stationary signals. Predictors combine trends, harmonics and Gaussian noise. y is built from harmonics that also appear in the predictors, and the predictors carry extra harmonics that don't affect y. n = 100 over [0, 9], 2,000 replications.

- `generate(seed)` builds one dataset from the paper's four equations.
- `one_replication(seed)` runs `compare` on that dataset.
- `main` runs many replications in parallel on all CPU cores, averages the scores (the paper's Table 1 format), counts how often each model wins, and saves a chart.

Run it:
```
python simulate.py --reps 200
```
With no `--reps` it runs the paper's 2,000 replications. That takes roughly an hour on a laptop.

### run_airlines.py: AAL and DAL

Paper p.15: daily adjusted closing prices; non-stationarity confirmed with a KPSS test (null of level stationarity rejected at 5%). Paper p.3 and p.5: fuel is about 24.2% of airline operating costs, and US airline stocks show a negative relationship with oil.

1. `read_yahoo` reads any Yahoo export, takes Adj Close, and drops dividend lines.
2. `load_all` lines the two airlines and the predictors up on the same dates.
3. `fuel_exposure` computes fuel as a share of revenue and of operating costs from your financials, to compare with the paper's 24.2%.
4. `describe_with_kpss` builds the paper's Table 2 (mean, median, std, min, max, skewness, KPSS) for each series.
5. `return_betas` regresses daily airline returns on oil and market returns. This tests the cited finding that airline stocks react more strongly to oil than to the market.
6. The main loop runs `compare` for each airline on 2024 (the paper's year) and on the full 5 years, then saves tables and charts.
7. `short_long_run` adds up the E.KF.EN coefficients: IMF1 and IMF2 count as short run, everything slower as long run. That is how the paper reaches "oil has a long-run effect".

Run it:
```
python run_airlines.py
```

### oil_volatility.py: oil volatility

1. `build_data` turns prices into daily log returns and computes oil volatility: the standard deviation of USO returns over the last 21 trading days, times the square root of 252 to make it a yearly figure.
2. `return_regressions` asks whether a stock's daily return depends on oil's return and on the day's change in oil volatility. The airlines also include SPY, so market moves are removed. It uses Newey-West standard errors, which account for overlapping 21-day windows.
3. `volatility_link` asks whether each stock gets more volatile when oil does.
4. `regimes` sorts all days into thirds (low, medium, high oil volatility) and compares each stock's oil beta and volatility across them.
5. `rolling_betas` computes the oil beta over each 63-day window, so you can see how it changes over time.

Run it:
```
python oil_volatility.py
```

---

## Part 4. Reading the outputs

Everything goes into `outputs/`:
| File | What it shows |
|---|---|
| `simulation/table1_average_performance.csv` | Average RSS, RMSE, MAE, MASE per model (paper Table 1 format) |
| `simulation/table1_rmse.png` | Bar chart of the above |
| `table2_descriptive_kpss_2024.csv` | Paper Table 2 format for AAL, DAL, USO, SPY |
| `accuracy_AAL_2024.csv` etc. | Test scores for every model |
| `predictions_AAL_2024.png` etc. | Actual price vs E.KF.EN vs OLS on the test period |
| `coefficients_AAL_2024.png` etc. | Which components E.KF.EN kept, and their signs |
| `return_betas.csv` | Oil and market sensitivity of daily returns |
| `fuel_exposure.csv` | Fuel cost share from the financials |
| `oil_volatility/1_return_regressions.csv` | Return sensitivity to oil returns and oil volatility changes |
| `oil_volatility/2_volatility_link.csv` | Stock volatility vs oil volatility |
| `oil_volatility/3_regimes.csv` | Low, medium, high oil volatility comparison |
| `oil_volatility/rolling_oil_beta.png` | Oil beta over time with oil volatility shaded |

To view a chart, click the .png file in the VS Code side panel.

---

## Part 5. Publishing to GitHub

### Option A: GitHub Desktop (easiest)
1. Install GitHub Desktop from desktop.github.com and sign in.
2. File > Add Local Repository, pick the `airline-ekfen` folder. When it says this isn't a repository yet, click "create a repository".
3. Name: `airline-ekfen`. Click Create Repository.
4. Click "Publish repository" at the top. Uncheck "Keep this code private" if you want it public for recruiters.
5. Later changes: edit files, write a short summary in the bottom left box, click Commit, then Push origin.

### Option B: terminal
1. On github.com click New repository, name it `airline-ekfen`, leave it empty (no README), and create it.
2. In the VS Code terminal:
   ```
   git init
   git add .
   git commit -m "E.KF.EN model for AAL and DAL"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/airline-ekfen.git
   git push -u origin main
   ```

`.gitignore` keeps `.venv` and cache files out of GitHub.

---

## Common errors

| Error | Fix |
|---|---|
| `python` not recognized | Reinstall Python with "Add to PATH" checked, or use `python3` / `py` |
| `ModuleNotFoundError` | The environment isn't active. Run the activate command from Step 5, then `pip install -r requirements.txt` |
| `FileNotFoundError: data/...` | Run the script from inside the `airline-ekfen` folder |
| Mac asks to install developer tools when you run git | Click Install and wait, then run the command again |
