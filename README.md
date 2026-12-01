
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
- [ ] Review dependencies and experiment code
- [ ] Download and validate SPY returns
- [ ] Reproduce the synthetic benchmark
- [ ] Run financial return experiments
- [ ] Analyze tail behavior and learned volatility
- [ ] Document findings and limitations

## Status
Initial setup. No empirical results have been validated yet.
