# E.KF.EN for US Airline Stocks: American Airlines (AAL) and Delta (DAL)

A Python implementation of the E.KF.EN framework from Alsayed, Al-Jawarneh, Ayyoub and Cameletti (2026), "A hybrid decomposition-filtering-penalised regression framework for non-stationary financial time series: an application to aviation stock prices," *Computational Management Science* 24:1, [doi.org/10.1007/s10287-026-00589-y](https://doi.org/10.1007/s10287-026-00589-y).

The paper applied the model to Lufthansa in 2024. This project reproduces its Monte Carlo simulation and applies the model to the two largest US carriers, with oil (USO) and the US market (SPY) as predictors.

New to the code? Start with [GUIDE.md](GUIDE.md) for setup, a walkthrough of every file, and how to run it.

## Method

| Stage | Tool | Purpose |
|---|---|---|
| 1 | EEMD | Splits each predictor into intrinsic mode functions (fast to slow cycles) plus a residual trend |
| 2 | Kalman filter | Smooths each component to remove noise (local level model, V = W = 1) |
| 3 | Elastic net | Combines L1 and L2 penalties to shrink coefficients and keep only the relevant components |

Short run = IMF1 and IMF2. Long run = IMF3 onward plus the residual.

Evaluation follows the paper: 70% train and 30% test, scored with RSS, RMSE, MAE and MASE. MASE below 1 means the model beats the naive forecast.

## 1. Monte Carlo simulation (paper Sect. 4)

The data comes from the paper's equations: sine and cosine harmonics plus linear trends, with N(0,1) noise on the predictors. n = 100 points on [0, 9]. The response shares some harmonics with the predictors, and the predictors carry extra harmonics that don't affect it. Results are from 300 replications. The paper uses 2,000, which `python simulate.py` runs by default.

| Model | RSS | RMSE | MAE | MASE |
|---|---|---|---|---|
| E.KF.EN | 863.6 | 4.023 | 3.480 | 10.50 |
| E.KF.LASSO | 885.8 | 4.075 | 3.524 | 10.63 |
| E.KF.adLASSO | 1033.3 | 4.241 | 3.655 | 11.03 |
| E.KF.Ridge | 1659.5 | 5.045 | 4.336 | 13.08 |
| E.KF.MCP | 1692.9 | 5.068 | 4.364 | 13.16 |
| E.KF.SCAD | 1697.6 | 5.075 | 4.371 | 13.18 |
| E.KF.OLS | 2769.6 | 6.304 | 5.400 | 16.29 |
| *Benchmarks* | | | | |
| KF-only EN | 193.7 | 2.531 | 2.306 | 6.95 |
| OLS (raw predictors) | 233.4 | 2.785 | 2.568 | 7.75 |
| EN-only | 244.7 | 2.851 | 2.638 | 7.96 |
| EEMD-only EN | 655.6 | 3.323 | 2.863 | 8.64 |

![Simulation RMSE](outputs/simulation/table1_rmse.png)

**Findings**
- Among the seven E.KF models, elastic net scores best on all four metrics and OLS scores worst. This matches the ranking in the paper's Table 1.
- E.KF.EN beats E.KF.OLS in 90% of replications.
- The simpler benchmarks (KF-only, raw OLS, EN-only) have lower average error than E.KF.EN in this replication. Decomposing the series adds coefficients, and those can extrapolate badly into the test period.
- The Kalman noise setting matters. With the paper's V = W = 1, median E.KF.EN RMSE was 2.55. A heavier-smoothing setting tested earlier gave 5.68.

## 2. US airline application (paper Sect. 5)

Data: daily adjusted closes for AAL, DAL, USO and SPY, Dec 2021 to Dec 2026 (1,255 days). The model runs on 2024 (the paper's year) and on the full 5 years.

### Fuel exposure

| | Fuel % of revenue (TTM) | Fuel % of operating costs (TTM) | Operating profit TTM |
|---|---|---|---|
| AAL | 24.8% | 25.3% | $1.04B |
| DAL | 18.9% | 20.4% | $5.29B |

The paper cites fuel at 24.2% of global airline operating costs in 2019 (IATA). AAL is right at that level. Delta is lower and has five times the operating profit to absorb a fuel shock.

### Stationarity (paper Table 2 format, KPSS, 5% critical value 0.463)

| Series | 2024 KPSS | 5yr KPSS |
|---|---|---|
| AAL | 0.514 (non-stationary) | 1.317 (non-stationary) |
| DAL | 1.276 (non-stationary) | 4.883 (non-stationary) |
| SPY | 2.268 (non-stationary) | 5.484 (non-stationary) |
| USO | 0.360 (stationary) | 2.708 (non-stationary) |

All series are non-stationary over 5 years, which supports a decomposition approach. In 2024 alone, USO is the exception: oil moved sideways that year.

### Test accuracy, E.KF.EN vs benchmarks (RMSE in $)

| | E.KF.EN | KF-only EN | EN-only | OLS | E.KF.EN MASE |
|---|---|---|---|---|---|
| AAL 2024 | 7.16 | 5.74 | 5.63 | 6.18 | 25.1 |
| DAL 2024 | 21.30 | 13.83 | 13.74 | 14.71 | 21.6 |
| AAL 5yr | 2.22 | 1.91 | 1.91 | 3.26 | 5.7 |
| DAL 5yr | 11.58 | 7.63 | 7.56 | 7.23 | 6.6 |

![DAL 2024 test set](outputs/predictions_DAL_2024.png)

On real US airline data, E.KF.EN doesn't outperform the benchmarks, and every model has a MASE far above 1, so all of them lose to "tomorrow equals today." A model built on price levels learns a relationship from the training window, and that relationship didn't hold in the test window. In late 2024 DAL rallied from $44 to $64 while the fitted relationship to oil and the market pointed lower.

### Oil effect by time scale (E.KF.EN, standardized coefficients)

| | Oil short run | Oil long run |
|---|---|---|
| AAL 5yr | 0.000 | -0.109 |
| DAL 5yr | -0.207 | 0.624 |
| AAL 2024 | 0.000 | 0.477 |
| DAL 2024 | -0.187 | 3.441 |

Over 5 years, AAL shows the paper's pattern: a negative long-run oil effect. DAL shows a negative short-run effect, but its long-run coefficient is positive. That may reflect the market-inertia channel the paper's literature review describes, or it may just be a coincidence of the levels moving together.

### Daily return betas (5 years)

This is a supplementary check of the US finding cited in the paper (Mollick and Amin 2021): a negative oil effect on US airline returns.

| | Market (SPY) beta | Oil (USO) beta | Oil t-stat | R² |
|---|---|---|---|---|
| AAL | 1.58 | -0.29 | -10.1 | 0.38 |
| DAL | 1.42 | -0.19 | -8.0 | 0.41 |

Oil has a clear negative effect on both stocks' daily returns, and it is about 55% larger for AAL, which matches AAL's higher fuel share and thinner margins. Both stocks move more with the market than with oil.

## 3. Oil price volatility: AAL, DAL and SPY

`oil_volatility.py` measures oil volatility as the 21-day rolling standard deviation of USO daily returns, annualized. Over this sample it averaged 35.4%, with a range of 15.1% to 83.1%.

### Daily returns vs oil return and change in oil volatility (Newey-West t-stats)

| | Oil return beta | t | Oil vol change beta | t | Market beta | R² |
|---|---|---|---|---|---|---|
| AAL | -0.285 | -8.7 | 0.027 | 0.9 | 1.583 | 0.38 |
| DAL | -0.184 | -6.2 | 0.020 | 0.7 | 1.421 | 0.41 |
| SPY | 0.010 | 0.4 | 0.011 | 0.5 | | 0.00 |

Oil's direction drives airline returns, but a change in oil volatility on its own does not move returns on the day (t-stats below 1). SPY has no meaningful link to oil returns.

### Stock volatility vs oil volatility

| | Correlation with oil vol | Slope | t |
|---|---|---|---|
| AAL | 0.41 | 0.44 | 4.1 |
| DAL | 0.43 | 0.43 | 3.9 |
| SPY | 0.31 | 0.17 | 3.0 |

When oil gets choppier, all three get choppier. For the airlines the effect is about 2.5 times SPY's: each 10-point rise in oil volatility adds about 4.4 points to AAL's volatility and 4.3 to DAL's, against 1.7 for SPY.

![Volatility link](outputs/oil_volatility/volatility_link.png)

### Low, medium and high oil volatility periods (411 days each)

| | Oil vol range | AAL oil beta | DAL oil beta | SPY oil beta | AAL vol | DAL vol | SPY vol |
|---|---|---|---|---|---|---|---|
| Low | 15-27% | -0.26 | -0.15 | 0.05 | 44% | 36% | 15% |
| Medium | 27-37% | -0.04 | -0.03 | 0.07 | 43% | 37% | 16% |
| High | 37-83% | -0.38 | -0.24 | -0.03 | 56% | 47% | 21% |

![Regimes](outputs/oil_volatility/regimes.png)

In high oil volatility periods, the airlines' negative oil beta is the strongest (AAL -0.38, DAL -0.24) and their own volatility jumps by about 11 to 12 points. The medium regime breaks the pattern, with betas near zero, so the relationship is not a smooth line. Average returns by regime are left out of this table. Each regime is a scattered set of days, so its annualized average return is too noisy to rely on.

### Rolling 63-day oil beta

![Rolling oil beta](outputs/oil_volatility/rolling_oil_beta.png)

The oil beta is not constant. Most of the time AAL and DAL sit below zero and SPY near zero. In spring 2025, all three turned strongly positive at the same time, meaning oil and stocks moved together. That pattern fits a market-wide shock that hit both, not a fuel-cost story. From late 2025 into 2026, both airline betas fell to their most negative levels of the sample (about -0.5 to -0.75), and oil volatility was elevated.

## Summary

1. The simulation reproduces the paper's ranking among E.KF models: elastic net is best and OLS worst.
2. On US airline price levels, E.KF.EN doesn't beat simpler benchmarks or the naive forecast.
3. The negative oil effect is real and measurable. AAL is more exposed than DAL in both the financials and daily returns.
4. Oil volatility matters through risk, not direction: when oil gets choppier, airline volatility rises about 2.5 times as much as the market's, and the negative oil beta is strongest in high oil volatility periods.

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

```
pip install -r requirements.txt
python simulate.py           # 2,000 replications, about 1 hour on 2 cores
python run_airlines.py       # about 15 seconds
python oil_volatility.py     # about 5 seconds
```
