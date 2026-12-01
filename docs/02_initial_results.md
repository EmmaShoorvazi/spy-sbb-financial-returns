# Experiment 01 — Initial Results: Schrödinger–Bass Bridges for SPY Returns

**Experiment date:** December 1, 2026  
**Status:** First computational experiment completed; preliminary findings  
**Reference:** Alouadi et al. (2026), *LightSBB-M: Bridging Schrödinger and Bass for Generative Diffusion Modeling.* arXiv:2601.19312.

## 1. Research Objective

Investigate whether Schrödinger–Bass Bridges (SBB), which jointly optimize drift and volatility, can reproduce heavy-tailed financial return distributions more accurately than classical Schrödinger Bridges (SB).

The experiment also examines the learned state-dependent diffusion coefficient, σ*(t,x), as a preliminary motivation for future research on financial local volatility.

## 2. Data and Experimental Setup

**Dataset:** SPY dividend-adjusted daily closing prices retrieved using `yfinance` with `auto_adjust=True`.

- Period: January 3, 2000 – November 30, 2026
- Price observations: 6,768
- Daily log returns: 6,767
- Source distribution: N(0,1)
- Target distribution: Standardized SPY daily log returns
- Standardization: Full-sample mean and standard deviation

### Model Configuration

| Parameter | Value |
|---|---|
| Baseline | LightSB-M (classical SB) |
| SBB beta | 10, 50, 100 |
| Epsilon | 1 |
| Time horizon T | 1 |
| Outer iterations K | 1 for SB; 5 for SBB |
| Training epochs | 5,000 per stage |
| Gaussian potentials | 50 |
| Batch size | 512 |
| Safe terminal offset (`safe_t`) | 0.01 |
| Generated samples | 20,000 |
| Random seed | 42 |
| Python version | 3.11.9 |
| Device | CPU (PyTorch) |
| Wasserstein distance | W2 from 2,000 matched quantiles |
| KS statistic | Two-sample Kolmogorov–Smirnov statistic |

**Implementation details:**

The experiments use the official LightSBB-M implementation, with two different training procedures depending on beta:

- **Beta = 10 and 50:** Full LightSBB-M algorithm, including the learned inverse mapping network.
- **Beta = 100:** Large-beta approximation from Appendix B.1, Algorithm 2, using Y ≈ X − s(t,X)/beta without training an inverse network.

Consequently, beta=50 and beta=100 differ in both the beta parameter and the numerical algorithm. Their relative performance cannot be attributed exclusively to beta.

The `--beta 0` argument is an implementation-specific flag selecting classical SB, not the mathematical beta=0 limit. The classical SB limit corresponds to beta approaching infinity.

The learned volatility is evaluated using:

**σ*(t,x) = √ε [1 + (1/β) ∂s(t,y)/∂y], evaluated at y = Y_t(x).**

The derivative is approximated using central finite differences with step size h = 0.001.

## 3. Quantitative Results

| Model | W2 | Excess kurtosis | q0.1% | q1% | q99% | q99.9% | KS |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPY data | 0.000 | 11.489 | -6.078 | -2.871 | 2.678 | 5.366 | 0.000 |
| SB | 0.127 | 5.049 | -4.915 | -3.370 | 3.080 | 4.689 | **0.010** |
| SBB beta=10 | 0.196 | 8.063 | -6.013 | -2.704 | 2.598 | 5.788 | 0.213 |
| SBB beta=50 | 0.064 | 8.275 | -6.121 | -2.891 | 2.608 | 5.900 | 0.012 |
| SBB beta=100 | **0.059** | **9.364** | -6.170 | -2.957 | 2.746 | 6.270 | 0.015 |

### 3.1 Distributional Accuracy

SBB with beta=100 achieves the lowest 2-Wasserstein distance:

- SB: W2 = 0.127
- SBB beta=100: W2 = 0.059
- Relative W2 reduction: approximately **53.5%**

SBB beta=50 performs similarly, with W2 = 0.064.

However, SB achieves the best Kolmogorov–Smirnov statistic (0.010).

In this experiment, SB fits the body of the distribution well but underrepresents the most extreme tails. SBB trades a small reduction in overall CDF agreement for substantially better tail representation.

The distinction reflects the different sensitivities of the metrics: W2 incorporates the magnitude of distributional deviations, whereas KS measures the maximum difference between empirical cumulative distribution functions.

### 3.2 Heavy-Tail Modeling

The empirical SPY distribution exhibits substantial excess kurtosis (11.489).

The SB baseline produces excess kurtosis of only 5.049, while SBB beta=100 produces 9.364, considerably closer to the empirical distribution.

At the 0.1% quantile:

- SPY: -6.078
- SB: -4.915
- SBB beta=100: -6.170

This suggests that SBB captures the extreme negative tail more accurately in this experiment.

At the 99.9% quantile, SBB beta=100 overshoots the observed positive tail (6.270 versus 5.366).

Therefore, SBB improves important aspects of tail fit but does not reproduce the empirical distribution perfectly.

### 3.3 Tail Distribution and Q–Q Analysis

![Tail fit and Q–Q comparison](figures/fig_tails.png)

The absolute-return survival plot indicates that SB loses tail mass more rapidly than the empirical SPY distribution.

SBB beta=50 and beta=100 maintain a closer fit across much of the tail region.

The SB survival curve falls off sharply around absolute standardized returns of approximately 5, while SBB retains more probability mass in the extremes.

Nevertheless, none of the fitted distributions fully reproduces the most extreme observed returns.

The Q–Q plot shows substantial deviations for beta=10, particularly around the central quantiles.

Its KS statistic of 0.213 suggests that the model may not have converged adequately within 5,000 epochs. This requires further investigation and should not be interpreted as an inherent failure of the SBB formulation.

## 4. Learned State-Dependent Volatility

![Estimated volatility σ*(t,x)](figures/fig_sigma.png)

The estimated volatility field changes with the state x and transport time t.

### Main Observations

1. **State dependence:** For beta=50 and beta=100, volatility generally falls below the constant SB benchmark near x=0 and increases around moderate positive and negative states.

2. **Beta sensitivity:** The beta=50 model exhibits larger volatility variations than beta=100, consistent with the explicit 1/beta dependence in the volatility formula. The observed variations are approximately ±8% for beta=50 and ±4% for beta=100.

3. **Numerical behavior:** Beta=10 produces substantially larger and more irregular fluctuations. The t=0.95 curves also exhibit oscillatory behavior, especially for smaller beta, suggesting possible numerical instability near terminal time.

4. **Classical SB benchmark:** The SB baseline retains constant volatility √ε = 1.

The variation across beta is consistent with the mathematical structure of the SBB diffusion coefficient. However, these results alone do not establish that the learned field is numerically accurate at every state and time.

### Financial Interpretation

The learned σ*(t,x) is a state-dependent diffusion coefficient for the transport process.

Its shape provides a preliminary connection to the concept of local volatility.

However, it is not yet Dupire local volatility or an option-implied volatility smile.

The state variable represents standardized returns, and transport time is not directly identified with financial maturity.

Establishing a meaningful connection requires a risk-neutral, option-implied calibration framework.

## 5. Limitations

The findings should be interpreted as preliminary because:

- Only one random seed (42) was used.
- Training was limited to 5,000 epochs per stage.
- The comparison is in-sample.
- The target is a one-dimensional unconditional return distribution.
- No temporal dependence or volatility clustering is modeled.
- Beta=10 shows substantial fitting problems requiring investigation.
- Beta=100 uses a different numerical algorithm from beta=10 and beta=50, limiting direct attribution of performance differences to beta alone.
- Numerical behavior near terminal time requires additional validation.
- The learned volatility is not calibrated to traded option prices.

The reported W2 improvement does not by itself demonstrate superiority in out-of-sample financial applications.

## 6. Research Questions

### R1 — Option-Implied Local Volatility

Can SBB transport between risk-neutral marginal distributions recovered from option prices?

How does its learned state-dependent volatility compare with Dupire and Bass local volatility?

Can intermediate beta values be assigned an economically meaningful interpretation?

### R2 — Financial Time-Series Modeling

Can SBB be extended to conditional or multi-marginal transport to reproduce the temporal dependence and volatility clustering observed in financial returns?

## 7. Proposed Next Experiments

1. Repeat beta=50 and beta=100 across multiple random seeds to assess robustness.
2. Investigate beta=10 using 20,000 epochs and convergence diagnostics.
3. Reproduce the original Student-t(2) benchmark from the paper.
4. Test generalization using separated training and evaluation periods.
5. Explore option-implied marginal distributions and compare learned volatility with financial local-volatility benchmarks.

## 8. Preliminary Conclusion

The initial experiment provides evidence that SBB can improve the representation of heavy-tailed financial returns compared with the tested classical SB baseline.

The strongest result is obtained with beta=100, which reduces W2 by approximately 53.5% while producing excess kurtosis closer to that of SPY.

The classical SB baseline produces a better KS statistic but substantially underrepresents the extreme tails.

The learned state-dependent volatility provides a potential starting point for a more substantive financial-engineering investigation involving option-implied marginals.

These results are a computational proof of concept, not yet evidence of an economically calibrated volatility model.

## 9. Reproducibility

The experiment was executed using Python 3.11.9 and PyTorch on CPU.

**Official repository commit:** `fe459f2825a5870bd6924d7b5b1c0e2eec2d0935`

https://github.com/alexouadi/LightSBB-M

**Official repository commit:**

`[Insert output of: git -C ../LightSBB-M rev-parse HEAD]`

The original implementation is stored separately from the personal experimental repository. Its source code has not been copied into the personal Git repository. No license file was identified during the initial repository review, so redistribution permissions should not be assumed.

**Experiment commands:**

1. `python get_spy_data.py`
2. `python run_spy_sbb.py --beta 0 --epochs 5000`
3. `python run_spy_sbb.py --beta 10 --epochs 5000`
4. `python run_spy_sbb.py --beta 50 --epochs 5000`
5. `python run_spy_sbb.py --beta 100 --epochs 5000`
6. `python analyze.py`

The original numerical outputs remain stored locally in `results/`.

The experiment scripts and research documentation are maintained in the personal Git repository:

https://github.com/EmmaShoorvazi/spy-sbb-financial-returns

