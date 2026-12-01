
# Schrödinger–Bass Bridges for Financial Returns

## Research Objective
Investigate whether Schrödinger–Bass Bridges (SBB) can improve the modeling of heavy-tailed financial return distributions relative to classical Schrödinger Bridges (SB).

A longer-term objective is to study the financial interpretation of the learned state-dependent volatility and its relationship to option-implied local volatility.

## Reference Paper
Alouadi, A., Henry-Labordère, P., Loeper, G., Mazhar, O., Pham, H., and Touzi, N. (2026).
*LightSBB-M: Bridging Schrödinger and Bass for Generative Diffusion Modeling.*
arXiv:2601.19312.

**Paper:** https://arxiv.org/abs/2601.19312

Official implementation:
https://github.com/alexouadi/LightSBB-M

## Initial Experiment
- Source distribution: N(0,1)
- Target distribution: Standardized SPY daily log returns
- Data period: January 2000 – November 2026
- Models: LightSB-M and LightSBB-M
- SBB parameters: beta = 10, 50, 100
- Evaluation: W2, excess kurtosis, tail quantiles, KS statistic
- Additional analysis: Learned volatility sigma*(t,x)

## Repository Structure
- `get_spy_data.py`: Download and prepare SPY data
- `run_spy_sbb.py`: Train the bridge models
- `analyze.py`: Evaluate results and generate figures
- `docs/`: Research methodology and experiment reports
- `data/`: Local datasets (excluded from Git)
- `results/`: Generated outputs (excluded from Git)

The original LightSBB-M implementation is maintained separately in the sibling directory.

## Research Progress
- [x] Clone original repository
- [x] Set up Python 3.11 virtual environment
- [x] Initialize personal Git repository
- [x] Review dependencies and experiment code
- [x] Download and validate SPY returns
- [x] Reproduce the synthetic benchmark
- [x] Run financial return experiments
- [x] Analyze tail behavior and learned volatility
- [x] Document findings and limitations

## Status
Initial setup. No empirical results have been validated yet. Done!
Initial SPY experiment completed and documented. Robustness testing and financial calibration remain future work.


## Initial Experimental Findings — December 1, 2026

The first experiment compared classical Schrödinger Bridge (SB) with Schrödinger–Bass Bridges (SBB) using 6,767 standardized SPY daily log returns from January 2000 through November 2026.

**Key findings:**

- SBB with beta=100 achieved W2 = 0.059, compared with 0.127 for SB, a 53.5% reduction.
- SBB beta=100 produced excess kurtosis of 9.364, closer to the empirical value of 11.489 than SB's 5.049.
- SB achieved the lowest KS statistic (0.010), indicating that performance improvements depend on the evaluation metric.
- The learned SBB volatility varies across states, providing a preliminary motivation for research on option-implied local volatility.
- Beta=10 exhibited fitting difficulties and requires further investigation.

These are preliminary in-sample results from one random seed.

**Detailed report:** [Experiment 01 — Initial Results](docs/02_initial_results.md)

**Figures:**

- [Tail fit and Q–Q analysis](docs/figures/fig_tails.png)
- [Learned state-dependent volatility](docs/figures/fig_sigma.png)

