# E.KF.EN for US Airline Stocks: American Airlines (AAL) and Delta (DAL)

A Python implementation of the E.KF.EN framework from Alsayed, Al-Jawarneh, Ayyoub and Cameletti (2026), "A hybrid decomposition-filtering-penalised regression framework for non-stationary financial time series: an application to aviation stock prices," *Computational Management Science* 24:1, [doi.org/10.1007/s10287-026-00589-y](https://doi.org/10.1007/s10287-026-00589-y).

The paper applied the model to Lufthansa in 2024. This project reproduces its Monte Carlo simulation, applies the model to the two largest US carriers with oil (USO) and the US market (SPY) as predictors, and measures how the airlines react to oil price volatility.

Setup and a walkthrough of every file are in [GUIDE.md](GUIDE.md).

## Method

| Stage | Tool | Purpose |
|---|---|---|
| 1 | EEMD | Splits each predictor into intrinsic mode functions (fast to slow cycles) plus a residual |
| 2 | Kalman filter | Smooths each component (local level model, V = W = 1 as in the paper) |
| 3 | Elastic net | Combines L1 and L2 penalties to shrink coefficients and keep the relevant components |

**No look-ahead.** The decomposition never sees test data during training. Training features come from an EEMD of the training data only. Each test date gets its own EEMD of the data up to and including that date, and only the last value is kept. A test prediction therefore uses only information that existed on that date. This is stricter than the paper, which decomposes the full sample before splitting.

**Scoring.** 70% train and 30% test, in time order. Metrics are RSS, RMSE, MAE and MASE. The MASE scale is the average one-step naive error on the training data (Hyndman and Koehler 2006).

## 1. Monte Carlo simulation (paper Sect. 4)

The data comes from the paper's equations: sine and cosine harmonics plus linear trends, with N(0,1) noise on the predictors. n = 100 points on [0, 9]. The response shares some harmonics with the predictors, and the predictors carry extra harmonics that don't affect it.

Results from 200 replications (`outputs/simulation/table1_average_performance.csv`; the count is recorded in `run_info.txt`). The paper uses 2,000, which `python simulate.py` runs by default. The response y ranges from about 0 to 9, which puts the errors below in scale.

| Model | Median RMSE | Mean RMSE | Best RMSE in % of runs |
|---|---|---|---|
| E.KF.EN | 52.28 | 106.10 | 0.5 |
| E.KF.LASSO | 52.28 | 106.65 | 2.5 |
| E.KF.SCAD | 81.60 | 164.15 | 2.0 |
| E.KF.MCP | 81.62 | 163.89 | 2.5 |
| E.KF.adLASSO | 98.04 | 164.78 | 1.0 |
| E.KF.Ridge | 103.87 | 177.89 | 1.0 |
| E.KF.OLS | 174.60 | 382.76 | 0.0 |
| *Benchmarks* | | | |
| KF-only EN | 2.55 | 2.53 | 85.0 |
| OLS (raw predictors) | 2.78 | 2.78 | 0.5 |
| EN-only | 2.84 | 2.85 | 0.0 |
| EEMD-only EN | 52.69 | 102.61 | 5.0 |

![Simulation RMSE](outputs/simulation/table1_rmse.png)

**Findings**
- Among the seven E.KF models, elastic net has the lowest median error (tied with LASSO), and OLS the highest. E.KF.EN beats E.KF.OLS in 97.5% of runs. That ranking matches the paper's Table 1.
- Once look-ahead is removed, every EEMD-based model loses badly to models without EEMD. The best model is KF-only EN, which wins 85% of runs.
- The cause is the decomposition at the edge of the data. Training features are interior points of a decomposition of the training window. Each test feature is the last point of a new decomposition, where EEMD is least reliable and the boundaries between IMFs can shift from one day to the next. Test features then land outside the range the model was trained on, and the linear model extrapolates far off.
- Before this fix, with the whole sample decomposed at once as in the paper, E.KF.EN's average RMSE was about 4.0. The gap between 4.0 and 106 shows how much of the accuracy reported for full-sample decomposition models can come from look-ahead.
- Solver convergence warnings: median 2 per replication. A few replications had hundreds, all from the LASSO, adaptive LASSO and elastic net solvers during cross-validation on the EEMD features, which are close to collinear. The raw and KF-only models produced none.

## 2. US airline application (paper Sect. 5)

Data: daily adjusted closes for AAL, DAL, USO and SPY, Dec 2021 to Dec 2026 (1,254 daily returns). The model runs on 2024 (the paper's year) and on the full 5 years.

### Why returns instead of prices

The paper models price levels. Prices drift over time, and two drifting series can look related when they are not (spurious regression), so a fitted relationship between levels often breaks out of sample. An earlier version of this project modeled prices and missed DAL's late-2024 rally by about $21. This version models daily log returns. The KPSS test confirms the difference (5% critical value 0.463; above it = non-stationary):

| Series | KPSS price, 5yr | KPSS return, 5yr | KPSS price, 2024 | KPSS return, 2024 |
|---|---|---|---|---|
| AAL | 1.317 (non-stationary) | 0.027 (stationary) | 0.514 (non-stationary) | 0.327 (stationary) |
| DAL | 4.883 (non-stationary) | 0.059 (stationary) | 1.276 (non-stationary) | 0.137 (stationary) |
| SPY | 5.484 (non-stationary) | 0.178 (stationary) | 2.268 (non-stationary) | 0.053 (stationary) |
| USO | 2.708 (non-stationary) | 0.075 (stationary) | 0.360 (stationary) | 0.086 (stationary) |

### Two setups, same information for every model

| Setup | Predictors | What it measures |
|---|---|---|
| Same-day | Today's oil and SPY returns | Association, as in the paper. Not a forecast: today's oil move is only known at the close. |
| Next-day | Yesterday's oil and SPY returns | A real forecast |

Within each setup, E.KF.EN and every benchmark see exactly the same data. The naive benchmark is a zero return (tomorrow's price equals today's), the standard random-walk forecast for a stock. The main score is out-of-sample R² against that zero-return forecast: above 0 means the model beats it.

MASE is reported in the output files but is not the main score here. For returns, the training-data naive error, mean |r(t) − r(t−1)|, is about 1.4 times the size of a typical return, so even the zero forecast scores a MASE below 1.

### Out-of-sample R² vs zero-return forecast

| | E.KF.EN | EEMD-only EN | KF-only EN | EN-only | OLS |
|---|---|---|---|---|---|
| AAL 5yr same-day | 0.301 | 0.320 | 0.248 | 0.316 | **0.370** |
| DAL 5yr same-day | 0.291 | 0.327 | 0.292 | 0.374 | **0.375** |
| AAL 5yr next-day | -0.072 | -0.079 | -0.002 | -0.005 | -0.005 |
| DAL 5yr next-day | -0.068 | -0.074 | -0.003 | 0.001 | -0.002 |
| AAL 2024 same-day | 0.028 | 0.038 | 0.046 | 0.043 | **0.052** |
| DAL 2024 same-day | 0.145 | 0.207 | 0.234 | 0.277 | **0.284** |
| AAL 2024 next-day | -0.077 | -0.054 | -0.021 | -0.019 | -0.024 |
| DAL 2024 next-day | -0.018 | 0.007 | 0.010 | 0.015 | 0.016 |

![5-year R²](outputs/r2_5yr.png)

**Findings**
- Same day, oil and the market explain about 30% to 37% of airline returns out of sample over 5 years. Plain OLS on raw returns does best. The decomposition does not add explanatory power.
- Next day, no model beats the zero-return forecast. Yesterday's oil and market moves do not predict today's airline return. E.KF.EN is about 7% worse than predicting zero.
- The 2024 test window (Sept to Dec 2024) is only 76 days, so the 2024 numbers are noisy.
- Solver convergence warnings are counted, not hidden: 3 in the DAL 2024 same-day run, 0 in all others (column `convergence_warnings` in `outputs/ekfen_summary.csv`).

### Oil effect by time scale (E.KF.EN, 5 years, same-day)

![AAL coefficients](outputs/coefficients_AAL_5yr.png)

For returns, IMF1 and IMF2 are moves over a few days; IMF3 onward and the residual are swings over weeks to months. Over 5 years, oil enters negatively for both airlines at both short and longer time scales. The market components carry most of the weight. In 2024 alone, the model dropped oil almost entirely.

### Fuel exposure

| | Fuel % of revenue (TTM) | Fuel % of operating costs (TTM) | Operating profit TTM |
|---|---|---|---|
| AAL | 24.8% | 25.3% | $1.04B |
| DAL | 18.9% | 20.4% | $5.29B |

The paper cites fuel at 24.2% of global airline operating costs in 2019 (IATA). AAL is right at that level. Delta is lower and has five times the operating profit to absorb a fuel shock.

### Daily return betas (5 years, OLS on oil and market together)

| | Market (SPY) beta | Oil (USO) beta | Oil t-stat | R² |
|---|---|---|---|---|
| AAL | 1.58 | -0.29 | -10.1 | 0.38 |
| DAL | 1.42 | -0.19 | -8.0 | 0.41 |

Both airlines react to oil negatively and significantly, and AAL about 55% more than DAL, consistent with its higher fuel share and thinner margins. But both react far more to the market: the market beta is about 5.5 times the oil beta for AAL and 7.7 times for DAL. This differs from Mollick and Amin (2021), cited in the paper, who found US airline stocks react more to oil than to the broad market.

## 3. Oil price volatility: AAL, DAL and SPY

`oil_volatility.py` measures oil volatility as the 21-day rolling standard deviation of USO daily returns, annualized. Over this sample it averaged 35.4%, with a range of 15.1% to 83.1%.

### Daily returns vs oil return and change in oil volatility (Newey-West t-stats)

| | Oil return beta | t | Oil vol change beta | t | Market beta | R² |
|---|---|---|---|---|---|---|
| AAL | -0.285 | -8.7 | 0.027 | 0.9 | 1.583 | 0.38 |
| DAL | -0.184 | -6.2 | 0.020 | 0.7 | 1.421 | 0.41 |
| SPY | 0.010 | 0.4 | 0.011 | 0.5 | | 0.00 |

Oil's direction drives airline returns, but a change in oil volatility on its own does not move returns on the day. SPY has no meaningful link to oil returns.

### Stock volatility vs oil volatility

| | Correlation with oil vol | Slope | t |
|---|---|---|---|
| AAL | 0.41 | 0.44 | 4.1 |
| DAL | 0.43 | 0.43 | 3.9 |
| SPY | 0.31 | 0.17 | 3.0 |

When oil gets choppier, all three get choppier. For the airlines the effect is about 2.5 times SPY's.

![Volatility link](outputs/oil_volatility/volatility_link.png)

### Low, medium and high oil volatility periods (411 days each)

| | Oil vol range | AAL oil beta | DAL oil beta | SPY oil beta | AAL vol | DAL vol | SPY vol |
|---|---|---|---|---|---|---|---|
| Low | 15-27% | -0.26 | -0.15 | 0.05 | 44% | 36% | 15% |
| Medium | 27-37% | -0.04 | -0.03 | 0.07 | 43% | 37% | 16% |
| High | 37-83% | -0.38 | -0.24 | -0.03 | 56% | 47% | 21% |

![Regimes](outputs/oil_volatility/regimes.png)

In high oil volatility periods, the airlines' negative oil beta is strongest and their own volatility rises by about 11 to 12 points. The medium regime breaks the pattern, so the relationship is not a smooth line.

### Rolling 63-day oil beta

![Rolling oil beta](outputs/oil_volatility/rolling_oil_beta.png)

The oil beta changes over time. In spring 2025 all three turned strongly positive together, which fits a market-wide shock rather than fuel costs. In 2026 both airline betas fell to their most negative levels of the sample.

## Summary

1. The simulation reproduces the paper's ranking among E.KF models (elastic net best, OLS worst), but without look-ahead, models using EEMD lose badly to simpler models.
2. With no look-ahead, E.KF.EN does not beat simple OLS on daily airline returns, and no model forecasts next-day returns better than a zero forecast.
3. Oil has a real, negative, significant effect on airline returns, about 55% stronger for AAL than DAL, but the market effect is 5 to 8 times larger.
4. When oil gets choppier, airline volatility rises about 2.5 times as much as the market's, and the negative oil beta is strongest in high oil volatility periods.

## Implications for investors

This section summarizes what the results above mean for someone considering AAL or DAL. It is an educational reading of historical data, not investment advice or a recommendation to buy or sell any security.

**Bottom line.** In this data, Delta handled oil volatility better than American Airlines: a smaller oil beta, lower volatility when oil swung hardest, a lower fuel share of costs, and a much larger profit cushion. An investor looking at major US airlines can use this project as a guide to how each stock behaves when oil moves and when oil gets volatile. It should be read together with current market trends before entering a position. The project measures risk and sensitivity; it doesn't predict where either stock goes next.

**1. Check the market trend first.** The market explains far more of each airline's daily move than oil does: market betas of 1.58 (AAL) and 1.42 (DAL), against oil betas of -0.29 and -0.19. Both stocks also move more than the market itself. In a falling market, being right about oil is unlikely to save an airline position. Before taking a position, look at the trend and volatility of the S&P 500, because that is the largest driver of the outcome.

**2. Then check oil, in both direction and volatility.**
- Rising oil is a headwind. A 1% rise in oil has lined up with a 0.29% drop in AAL and 0.19% in DAL on the same day, after removing market moves.
- In high oil volatility periods, the negative oil beta was strongest (AAL -0.38, DAL -0.24), and airline volatility jumped to 56% (AAL) and 47% (DAL). Position sizes that are comfortable in calm oil markets can carry much more risk when oil is swinging.

**3. AAL and DAL are not interchangeable.**
- AAL is more exposed: fuel is 25.3% of its operating costs against 20.4% for DAL, and its trailing operating profit is $1.04B against DAL's $5.29B. A 10% fuel price rise would cost AAL about $1.5B, more than its full operating profit.
- DAL has a larger cushion and a smaller oil beta. For an investor who wants airline exposure with less oil risk, these numbers point to DAL. For an investor who expects oil to fall, AAL has more to gain from the same move.

**4. Don't trade on these models alone.** No model in this project forecast next-day airline returns better than assuming zero. Oil and market moves explain airline returns on the same day, but they don't predict tomorrow's. These results are useful for understanding risk and sizing positions, not for timing entries.

**5. Ways to manage the oil exposure.** An investor holding an airline can offset part of the oil risk with an oil position, for example a long position in an oil ETF or oil futures, sized using the oil beta. The rolling beta chart shows that beta changes over time, including turning positive in spring 2025, so any hedge needs regular review.

**Other factors outside this analysis** also matter: debt levels, labor contracts, fuel hedging programs, travel demand, interest rates and valuation. A full investment decision would weigh those too.

## Revisions

December 2026, after review:
1. Removed look-ahead in the decomposition (training-only EEMD for training rows, walk-forward EEMD for test rows).
2. MASE now scales by the naive error on the training data, not the test data.
3. Airline models use daily returns instead of prices.
4. Every model in a setup sees the same information; added a next-day forecast setup and a zero-return benchmark.
5. Corrected the return-beta description to match the results.
6. Simulation results in this README now come from the files in `outputs/simulation`, which record the number of replications in `run_info.txt`.
7. Rewrote the guide.
8. Pinned package versions.
9. Solver convergence warnings are counted and reported instead of hidden.

## Repo layout

```
ekfen.py           model: EEMD, Kalman filter, 7 regressions, metrics, comparison
simulate.py        Monte Carlo simulation (paper Sect. 4)
run_airlines.py    AAL and DAL application (paper Sect. 5)
oil_volatility.py  how AAL, DAL and SPY react to oil volatility
GUIDE.md           setup and code walkthrough
data/              airline prices + financials, drivers/ (USO, SPY)
outputs/           tables and charts
```

## Run

Tested with Python 3.14 (Windows) and 3.13 (Linux), using the versions pinned in `requirements.txt`.

```
pip install -r requirements.txt
python run_airlines.py        # a few minutes; walk-forward EEMD for every test day
python oil_volatility.py      # seconds
python simulate.py --reps 200 # minutes on a multi-core laptop; default is 2,000
```

If you rerun `simulate.py` with a different number of replications, the files in `outputs/simulation` change and the simulation table above needs updating to match.
