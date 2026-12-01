
# Experiment 01 — SPY Return Distribution

**Date:** December 1, 2026  
**Status:** Setup in progress

## Objective
Evaluate the performance of LightSBB-M against LightSB-M in transporting a standard Gaussian distribution to empirical SPY daily returns.

## Planned Methodology
1. Download dividend-adjusted SPY daily prices.
2. Calculate and standardize log returns.
3. Validate the original synthetic benchmark.
4. Train the SB baseline and SBB models.
5. Compare distributional accuracy and tail behavior.
6. Estimate and visualize the learned volatility function.

## Initial Configuration
| Parameter | Value |
|---|---|
| Source | N(0,1) |
| Target | Standardized SPY returns |
| Epsilon | 1 |
| T | 1 |
| Outer iterations K | 5 |
| SBB beta | 10, 50, 100 |
| Baseline | LightSB-M |
| Evaluation | W2, kurtosis, quantiles, KS |

Configuration will be verified against the supplied scripts before training.

## Research Questions
1. Does SBB improve the modeling of financial return tails?
2. How does the learned volatility vary across states and time?
3. Can this framework be extended toward option-implied local volatility calibration?

## Results
Pending.

## Observations and Limitations
Pending experimental validation.
