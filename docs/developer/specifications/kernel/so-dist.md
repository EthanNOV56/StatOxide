# Crate Specification: `so-dist`

**Tier:** `kernel` (Rank 0) &bull; **Wave:** Wave 1 &bull; **Status:** Shipped (`0.4.0`)

`so-dist` is StatOxide's pure-Rust probability distribution, unconstrained parameter bijector, and differentiable log-density kernel. It provides SciPy/`arch`/`lifelines`/EVT/PyMC/Stan-grade continuous, discrete, and multivariate distributions alongside exact Jacobian bijectors and symbolic `so-autodiff` log-density lowering for downstream frequentist MLE, survival, volatility, causal, and Bayesian inference crates.

---

## 1. Scope & Non-Goals

### In Scope

1. **Unified Distribution Traits (`traits`):**
   - `ContinuousDist`: `pdf`, `log_pdf`, `cdf`, `sf`, `log_cdf`, `log_sf`, `ppf`, `isf`, `mean`, `variance`, `skewness`, `excess_kurtosis`, `entropy`, `support`, `sample`, `sample_vec`.
   - `DiscreteDist`: `pmf`, `log_pmf`, `cdf`, `sf`, `ppf`, `mean`, `variance`, `entropy`, `support`, `sample`, `sample_vec`.
   - On the development branch, multivariate sampling returns `SoResult<Vec<f64>>` and covariance returns `SoResult<Option<Mat<f64>>>`. This distinguishes an undefined covariance from a failed solve. Matrix draws from `Wishart`, `InverseWishart`, `MatrixNormal`, and `LkjCorr` are fallible as well.
   - `MultivariateDist`: `dim`, `log_pdf`, `pdf`, `mean`, `cov`, `entropy`, `sample`.
2. **Unconstrained Parameter Bijectors (`bijector`):**
   - `Bijector`: `Identity`, `Exp`, `LowerBound(f64)`, `UpperBound(f64)`, `Interval { low, high }`, `Simplex` (Stan stick-breaking centered at uniform simplex), `Ordered`, `CholeskyCorr { dim }` (Stan/LKJ tanh-sech unit-row-norm correlation Cholesky factor), `LowerCholeskyPosDiag { dim }`.
   - Numeric `forward`, `inverse`, `log_det_jacobian_forward`, `forward_mat`, scalar helpers (`forward_scalar`, `inverse_scalar`, `log_det_jacobian_scalar`), and symbolic `so_autodiff::GraphBuilder` lowering (`forward_var`, `log_det_jacobian_var`, `forward_and_log_det_var`, `forward_vars`, `log_det_jacobian_vars`, `forward_and_log_det_vars`).
3. **33 Continuous Distributions (`continuous`):**
   - Core & Location-Scale: `Normal`, `LogNormal`, `HalfNormal`, `TruncatedNormal`, `StudentT`, `NoncentralT`, `Cauchy`, `Laplace`, `Logistic`, `Uniform`.
   - Gamma / Beta / Sampling: `Exponential`, `Gamma` (shape-rate + `from_shape_scale`), `InverseGamma`, `ChiSquared`, `NoncentralChiSquared`, `FisherF`, `NoncentralF`, `Beta`, `BetaPrime`.
   - Financial & Volatility (`arch`): `SkewNormal`, `HansenSkewT` (Hansen 1994 unit-variance skewed-$t$), `GeneralizedError` (GED + `unit_variance`).
   - Survival & Reliability (`lifelines`): `Weibull`, `LogLogistic` (Fisk), `InverseGaussian` (Wald), `Gompertz`, `GeneralizedGamma` (Stacy + `from_scipy`), `Rayleigh`.
   - Extreme Value Theory (`EVT`): `Gumbel`, `GeneralizedExtremeValue` (GEV with continuous $\xi \to 0$ limit), `GeneralizedPareto` (GPD with continuous $\xi \to 0$ limit), `Pareto`.
   - Circular / Specialty: `VonMises`.
4. **14 Discrete Distributions (`discrete`):**
   - `Bernoulli`, `Binomial`, `BetaBinomial`, `Poisson`, `NegativeBinomial` (failures + NB2 `from_mean_dispersion`), `ZeroInflatedPoisson`, `ZeroInflatedNegBin`, `Geometric` (trials $k \ge 1$), `Hypergeometric`, `DiscreteUniform`, `Categorical`, `Skellam`, `Zipf` (Riemann zeta), `ConwayMaxwellPoisson` (CMP).
5. **8 Multivariate & Matrix-Variate Distributions (`multivariate`):**
   - `MultivariateNormal` (covariance + `from_precision`), `MultivariateStudentT`, `Dirichlet`, `Multinomial`, `Wishart`, `InverseWishart`, `LkjCorr` (correlation matrix + PyMC/Stan Cholesky factor density), `MatrixNormal`.
6. **Differentiable AD Log-Density Primitives (`ad_logprob`):**
   - 14 exact normalized `GraphBuilder` helpers: `normal_logpdf_var`, `half_normal_logpdf_var`, `student_t_logpdf_var`, `cauchy_logpdf_var`, `exponential_logpdf_var`, `gamma_logpdf_var`, `inverse_gamma_logpdf_var`, `beta_logpdf_var`, `laplace_logpdf_var`, `lognormal_logpdf_var`, `bernoulli_logit_logpmf_var`, `poisson_log_logpmf_var`, `dirichlet_logpdf_var`, `lkj_cholesky_logpdf_var`.

### Explicit Non-Goals

- No empirical distribution estimation, kernel density estimation, or goodness-of-fit tests (those belong in `so-stats`).
- No MCMC/NUTS samplers, variational inference, or model-graph DSL (those belong in `so-bayes`).
- No direct `libm`, `linearspan`, or `statrs` dependencies (all special functions flow through `so-special`, all matrix algebra through `so-linalg`, all AD through `so-autodiff`).
- No `unsafe` code anywhere (`#![forbid(unsafe_code)]`).

### Dependency Boundary

Enforced mechanically by [tools/policy.toml](../../../../tools/policy.toml):

- Allowed workspace dependencies: `so-core`, `so-special`, `so-linalg`, `so-autodiff`.
- Allowed external dependencies: `serde` (`derive`).
- No `build.rs`.

---

## 2. Public Rust API Contract

### Crate-Root Re-Exports (`so_dist`)

- Traits: `ContinuousDist`, `DiscreteDist`, `MultivariateDist`.
- Bijectors: `Bijector`.
- Continuous (33): `Normal`, `LogNormal`, `HalfNormal`, `TruncatedNormal`, `StudentT`, `NoncentralT`, `Cauchy`, `Laplace`, `Logistic`, `Uniform`, `Exponential`, `Gamma`, `InverseGamma`, `ChiSquared`, `NoncentralChiSquared`, `FisherF`, `NoncentralF`, `Beta`, `BetaPrime`, `SkewNormal`, `HansenSkewT`, `GeneralizedError`, `Weibull`, `LogLogistic`, `InverseGaussian`, `Gompertz`, `GeneralizedGamma`, `Rayleigh`, `Gumbel`, `GeneralizedExtremeValue`, `GeneralizedPareto`, `Pareto`, `VonMises`.
- Discrete (14): `Bernoulli`, `Binomial`, `BetaBinomial`, `Poisson`, `NegativeBinomial`, `ZeroInflatedPoisson`, `ZeroInflatedNegBin`, `Geometric`, `Hypergeometric`, `DiscreteUniform`, `Categorical`, `Skellam`, `Zipf`, `ConwayMaxwellPoisson`.
- Multivariate (8): `MultivariateNormal`, `MultivariateStudentT`, `Dirichlet`, `Multinomial`, `Wishart`, `InverseWishart`, `LkjCorr`, `MatrixNormal`.
- AD Log-Prob (14): `normal_logpdf_var`, `half_normal_logpdf_var`, `student_t_logpdf_var`, `cauchy_logpdf_var`, `exponential_logpdf_var`, `gamma_logpdf_var`, `inverse_gamma_logpdf_var`, `beta_logpdf_var`, `laplace_logpdf_var`, `lognormal_logpdf_var`, `bernoulli_logit_logpmf_var`, `poisson_log_logpmf_var`, `dirichlet_logpdf_var`, `lkj_cholesky_logpdf_var`.

### Parameterization Conventions

| Family | Convention | Notes |
| :--- | :--- | :--- |
| `Gamma` | Shape $\alpha > 0$, rate $\beta > 0$ | Also provides `Gamma::from_shape_scale(shape, scale)` |
| `InverseGamma` | Shape $\alpha > 0$, scale $\beta > 0$ | Density $\propto x^{-\alpha - 1} e^{-\beta / x}$ |
| `GeneralizedExtremeValue` | Coles (2001): $\xi > 0$ Fréchet, $\xi = 0$ Gumbel, $\xi < 0$ Weibull | SciPy `genextreme` uses $c = -\xi$ |
| `GeneralizedPareto` | Coles (2001) & SciPy `genpareto`: $S(x) = (1 + \xi z)^{-1/\xi}$ | Continuous Exponential limit at $\xi \to 0$ |
| `GeneralizedGamma` | Stacy (1962) `(scale, d, p)` | Also provides `GeneralizedGamma::from_scipy(a, c, scale)` |
| `Gompertz` | SciPy `gompertz(shape, scale)` | $S(x) = \exp(-c(e^{x/s} - 1))$ |
| `HansenSkewT` | Hansen (1994) `nu > 2`, `lambda in (-1, 1)` | Standardized zero mean, unit variance for all $(\nu, \lambda)$ |
| `Geometric` | SciPy `geom(p)` trials $k \in \{1, 2, \dots\}$ | Use `NegativeBinomial::new(1.0, p)` for 0-based failures |
| `NegativeBinomial` | SciPy `nbinom(r, p)` failures before $r$ successes | Also provides NB2 `from_mean_dispersion(mu, alpha)` |
| `CholeskyCorr` & `LowerCholeskyPosDiag` | Packed row-major lower triangle `lower_tri_index(i, j)` | Matches `so_autodiff::lower_tri_index` and `lkj_cholesky_logpdf_var` |

### Error Taxonomy (`so_core::SoError`)

| Condition | Returned `SoError` Variant |
| :--- | :--- |
| Invalid scale/shape/rate/probability/bounds, asymmetric covariance/scale matrix, invalid `LkjCorr` / `Dirichlet` / `Bijector` dimension or domain violation in `inverse` | `SoError::InvalidInput` |
| Empty probability or mean vector in `Categorical`, `Multinomial`, `MultivariateNormal`, `MultivariateStudentT` | `SoError::InsufficientObservations` |
| Mismatched vector/matrix dimensions in multivariate constructors, `log_pdf`, `Bijector`, or `ad_logprob` | `SoError::DimensionMismatch` |
| Any `NaN` or infinite parameter or input coordinate where finite values are required | `SoError::NonFiniteInput` |
| Non-SPD covariance, precision, or scale matrix in `CholeskySolver::factor` | `SoError::SingularMatrix` |
| Overflow to non-finite values in exponential/ordered/Cholesky forward transforms | `SoError::NumericalInstability` |
| Calling scalar-only or matrix-only `Bijector` helpers on incompatible variants | `SoError::UnsupportedOperation` |

---

## 3. Mathematical & Numerical Invariants

1. **Cancellation-Free Upper Tails:** `sf(x)` and `isf(q)` never suffer naive `1.0 - cdf(x)` or `1.0 - q` catastrophic cancellation:
   - Normal/LogNormal/HalfNormal use `erfc`/`erfcinv`/`log_norm_sf`/`norm_isf`.
   - `TruncatedNormal` normalizes via `logsubexp` on matching tail logs; `InverseGaussian` uses `logsubexp(log_norm_sf(a), 2*lambda/mu + log_ndtr(b))` so $2\lambda/\mu \gg 700$ never overflows.
   - `NoncentralT` exploits exact symmetry $\bar{F}(x; \nu, \delta) = F(-x; \nu, -\delta)$; `SkewNormal` exploits $\bar{F}(z; \alpha) = F(-z; -\alpha)$ plus compressed-tail quadrature; `NoncentralF` uses a saddlepoint-centered positive `betaincc` mixture; `Skellam` maps both tails to exact `nchisq_cdf`/`nchisq_sf`.
2. **Exact Continuous EVT Limits:** `GeneralizedExtremeValue` and `GeneralizedPareto` evaluate $\ln(1 + \xi z)/\xi$ and $(e^{\xi y} - 1)/\xi$ through order-5 Taylor expansions around $\xi = 0$, and GEV computes small-$|\xi|$ central moments via cancellation-free $\text{Exp}(1)$ quadrature.
3. **Deterministic Exact Sampling:** Every sampler draws strictly from `&mut SoRng` without external RNG state: Marsaglia-Tsang Gamma (+ log-space tiny-$\alpha$ Beta/Dirichlet), Knuth + Hörmann PTRD Poisson, waiting-time + Devroye $O(\log\log n)$ Beta order-statistic Binomial, Michael-Schucany-Haas Vieta InverseGaussian, Best-Fisher VonMises, Devroye Zipf, Benson-Friel exact CMP, Bartlett Wishart, inverse-free InverseWishart, and $O(d^2)$ LKJ row-ball Beta-sphere Cholesky sampling.
4. **Exact Change-of-Variables Bijectors & AD Parity:** Every `Bijector` produces exact analytic $\ln |\det J_T(z)|$ matching numerical Jacobians and lowers smoothly into `so_autodiff::GraphBuilder` (using $C^\infty$ $\ln\operatorname{sech}(z) = \ln 2 - z - \operatorname{softplus}(-2z)$ for `CholeskyCorr`). Detailed derivations live in [Distributions & Bijectors Algorithm Note](../../algorithms/kernel/distributions-and-bijectors.md).

---

## 4. Surface Exposure Contract

- **Kernel & Domain Consumers:** `so-stats` (hypothesis tests & p-values), `so-reg` (GLM/NB2/ZIP/ZINB/Tobit/Probit/BetaReg), `so-tsa` (GARCH Hansen Skew-$t$ and GED innovations), `so-survival` (Weibull/LogLogistic/Gompertz/GeneralizedGamma/InverseGaussian AFT), `so-multivar` (copulas, GEV/GPD EVT, multivariate models), and `so-bayes` (priors, bijectors, and compiled AD log-posterior graphs).
- **Rust Umbrella (`statoxide`):** Re-exported as `statoxide::dist` behind the `dist` Cargo feature (included in `kernel` and default `full`), with traits, `Bijector`, and high-frequency distributions in `statoxide::prelude`.
- **Python Facade (`so-py`):** Shipped as `statoxide.dist` (`so.dist`), exposing `eval_continuous`, `eval_discrete`, `eval_multivariate`, `sample_continuous`, `sample_discrete`, `sample_multivariate`, `bijector_forward`, `bijector_inverse`, and `lkj_log_normalizer` across all 55 distributions and 9 bijectors with zero duplicated statistical math.

---

## 5. Oracle Verification Plan

Verification tolerances follow [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracle / Identity | Target Tolerance |
| :--- | :--- | :--- |
| All 33 continuous distributions | `quad_adaptive` integral $= 1$, `cdf + sf == 1`, `cdf(ppf(p)) == p`, `sf(isf(q)) == q`, MC moments, SciPy / `arch` / `lifelines` / R `evd` | $\le 10^{-6}$ (quadrature / tails), $\le 10^{-10}$ (identities) |
| All 14 discrete distributions | $\sum \mathrm{pmf} = 1$, `cdf + sf == 1`, exact `ppf` bracket invariants, MC moments, SciPy / R `stats` / `COMPoissonReg` | $\le 10^{-8}$ (PMF sums), $\le 10^{-10}$ (CDF/SF) |
| All 8 multivariate distributions | Univariate special cases (`d=1`), `MVN` cov vs precision, `MatrixNormal == MVN(U \otimes V)`, `LkjCorr` Cholesky vs matrix + Jacobian, MC moments | $\le 10^{-12}$ (analytic identities) |
| All 9 `Bijector` variants | `inverse(forward(z)) == z`, 4-point central FD SVD Jacobian $\ln\lvert\det J\rvert$, AD graph gradients vs FD | $\le 10^{-9}$ (Jacobians), $\le 10^{-10}$ (AD grads) |
| All 14 `ad_logprob` primitives | Exact distribution `log_pdf`/`log_pmf` parity and 4-point central FD gradients | $\le 10^{-12}$ (values), $\le 10^{-10}$ (grads) |

---

[Architecture Overview](../../architecture/overview.md) &bull; [ADR-001](../../decisions/ADR-001-first-principles-statistical-workspace.md) &bull; [Distributions & Bijectors Algorithm Note](../../algorithms/kernel/distributions-and-bijectors.md) &bull; [Crate Specifications](../README.md)
