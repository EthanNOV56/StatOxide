# Crate Specification: `so-bayes`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 5 (Probabilistic Programming, Hamiltonian MCMC, Variational / Pathfinder / Laplace Inference, Adaptive-Tempering SMC & `ArviZ`-Grade Diagnostics)
> **Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

`so-bayes` is StatOxide's 18th and final crate: a pure-Rust Probabilistic Programming Language (PPL) and Bayesian inference engine (`PyMC` + `Stan`-grade NUTS/VI/SMC paired with `ArviZ`-grade diagnostics & PSIS-LOO). It runs with `#![forbid(unsafe_code)]`, zero panics in library code, zero per-leapfrog heap allocations on hot trajectories, and bit-reproducible multi-chain Rayon parallelism.

### In Scope

1. **Pure-Rust First-Class PPL DSL & Compiled Targets (`model`)** —
   - `ModelBuilder`: Declarative graph builder wrapping `so_autodiff::GraphBuilder` and `so_dist::Bijector`, automatically lowering constrained priors into unconstrained Euclidean coordinates with exact log-determinant Jacobians (`Identity`, `Exp`, `Interval`, `Simplex`, `Ordered`, `CholeskyCorr`).
   - Scalar, vector, and structured priors supporting both fixed `f64` constants and differentiable `Var` / `RvHandle` hyperparameters (`Param`): `normal`, `half_normal`, `student_t`, `cauchy`, `half_cauchy`, `exponential`, `gamma`, `inverse_gamma`, `beta`, `log_normal`, `uniform`, `laplace`, `normal_vec`, `ordered_normal`, `half_normal_vec`, `student_t_vec`, `exponential_vec`, `gamma_vec`, `beta_vec`, `dirichlet`, `dirichlet_vars`, `lkj_cholesky`.
   - Deterministic `Var` algebra (`constant`, `add`, `sub`, `mul`, `div`, `neg`, `exp`, `ln`, `ln_1p`, `sqrt`, `square`, `abs`, `tanh`, `expit`, `softplus`, `logit`, `lgamma`, `dot`, `linear_combination`, `sum`, `logsumexp`, `graph_mut()` escape hatch) plus named `deterministic(name, var)` posterior outputs.
   - Observed likelihoods compiling both fused AD graph nodes (`normal_logpdf_sum`, `linear_normal_logpdf_sum`, `linear_bernoulli_logit_logpmf_sum`) and structured per-observation evaluators for exact pointwise log-likelihoods and predictive draws: `observe_normal`, `observe_normal_vec`, `observe_normal_known_sd`, `observe_normal_vec_sd`, `observe_linear_normal`, `observe_bernoulli`, `observe_binomial`, `observe_bernoulli_logit`, `observe_linear_bernoulli_logit`, `observe_poisson_log`, `observe_linear_poisson_log`, `observe_student_t`, `observe_exponential`, `observe_gamma`, `observe_beta`, `observe_multinomial`, and `add_potential`.
   - `CompiledBayesModel`: Immutable `Sync` target compiling separate `joint_graph`, `prior_graph`, and `lik_graph` tapes (enabling exact SMC tempering), deterministic output graphs, ancestral prior sampling (`sample_prior_unconstrained`), `constrain_draw`, `unconstrain_point`, `eval_pointwise_log_lik`, `sample_prior_predictive`, and `sample_posterior_predictive`.
   - Open `LogDensity` + `LogDensityEval` traits and `ClosureLogDensity` wrapper enabling arbitrary pure-Rust targets to plug directly into all MCMC, VI, Pathfinder, and Laplace engines.
2. **Hamiltonian & Derivative-Free MCMC (`mcmc`)** —
   - `sample_nuts`: Iterative (non-recursive) dynamic multinomial No-U-Turn Sampler with Betancourt (2017) biased progressive subtree transitions, Stan 2.24 generalized subtree U-turn checks, divergence tracking, Hoffman–Gelman dual-averaging step-size adaptation, and Stan 3-stage windowed Welford mass-matrix adaptation (`MassMatrixKind::{Unit, Diagonal, Dense}`).
   - `sample_hmc`: Static Euclidean HMC with dual-averaging step size and Stan windowed metric adaptation.
   - `sample_slice`: Neal (2003) gradient-free univariate coordinate-wise slice sampler with stepping-out, shrinkage, and warmup width tuning.
   - `sample_metropolis`: Haario–Saksman–Tamminen (2001) adaptive Random-Walk Metropolis-Hastings with empirical covariance scaled by $2.38^2 / d$ and Robbins–Monro scale adaptation frozen after warmup.
   - Unified `InferenceData` + `SampleStats` container holding constrained/unconstrained draws, `lp`, `energy`, `diverging`, `tree_depth`, `step_size`, `accept_stat`, `n_leapfrog`, optional pointwise `log_likelihood`, and a nominal `so_infer::PosteriorDrawPlan` (`idata.plan()`, `idata.posterior_estimate(name)`) for joint cross-parameter posterior algebra while preserving 2D `(n_chains, n_draws)` chain geometry.
3. **Variational, Pathfinder & Laplace Inference (`vi`)** —
   - `fit_advi`: Mean-Field (`AdviMode::MeanField`) and Full-Rank (`AdviMode::FullRank`) Gaussian ADVI with antithetic pathwise reparameterization gradients, global gradient clipping, Adam optimization, ELBO history, and constrained posterior draws.
   - `fit_pathfinder`: Single- and multi-path Pathfinder (Zhang et al. 2022) constructing L-BFGS SPD inverse-Hessian Gaussian approximations along optimization paths, selecting ELBO-maximizing iterates, and combining paths via exact mixture Pareto-Smoothed Importance Resampling (PSIS).
   - `fit_laplace`: Exact MAP via `so_optim::minimize_lbfgs` paired with exact Forward-over-Reverse Hessian evaluation (`CompiledGraph::eval_hessian` or central-FD fallback), SPD stabilization, exact Laplace log marginal likelihood $\ln \hat{Z}$, and posterior draws.
4. **Adaptive-Tempering Sequential Monte Carlo (`smc`)** —
   - `sample_smc` & `SmcTarget`: Multi-chain adaptive-tempering SMC selecting $\Delta\beta_t$ via exact bisection on log-space particle ESS, accumulating unbiased log marginal likelihood $\ln \hat{Z}$, systematic resampling, and adaptive-covariance `RandomWalkMh` or tempered `Hmc` rejuvenation, plus `bayes_factor` with Kass–Raftery qualitative evidence labels.
5. **`ArviZ`-Grade Diagnostics & Model Comparison (`diagnostics`)** —
   - Vehtari et al. (2021) Split Rank-Normalized `r_hat` (max of bulk and folded-tail), FFT-accelerated `ess_bulk` and `ess_tail`, `mcse_mean`, `mcse_sd`, exact shortest `hdi`, and `eti` (delegated directly to `so-infer` so zero 1D chain-diagnostic math is duplicated across crates), plus Betancourt `bfmi_per_chain` and full `summarize`.
   - `psis_smooth_log_weights` & `psis_loo`: Zhang & Stephens (2009) empirical Bayes profile-likelihood GPD tail smoothing with Vehtari et al. (2017/2024) prior shrinkage, relative efficiency $R_{\text{eff}}$, `elpd_loo`, `looic`, `p_loo`, `se`, pointwise `elpd_i`, `pareto_k`, and diagnostic bucket counts (`n_good`, `n_ok`, `n_bad`, `n_very_bad`).
   - `waic`: Variance-form Widely Applicable Information Criterion.
   - `compare_models`: Ranked model comparison supporting exact Bayesian Stacking (`WeightMethod::Stacking` solved over the simplex via `so_optim::minimize_fista` + `project_simplex_in_place`), `WeightMethod::PseudoBma`, and Dirichlet Bayesian Bootstrap `WeightMethod::PseudoBmaBb`.
   - `savage_dickey_bf`: Silverman Gaussian KDE Savage–Dickey density ratio Bayes factor.
6. **High-Level Presets (`presets`)** —
   - `bayesian_linear_regression`, `bayesian_logistic_regression`, `hierarchical_normal_model`, `hierarchical_normal_model_configured`, and `fit_hierarchical_normal` (Eight Schools in both centered and non-centered parameterizations).

### Explicit Non-Goals & Tier Boundaries

- **No discrete latent-variable Gibbs/SMC enumeration:** Discrete latent variables should be marginalized analytically in the log-posterior graph (standard Stan/NUTS practice).
- **No external C++/Stan/PyTorch/JAX runtimes:** Strictly 100% pure Rust built on StatOxide's `kernel` crates (`so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`, `so-dist`, `so-infer`), `rayon`, and `serde`.
- **Independent domain sibling:** `so-bayes` never depends on `so-causal`, `so-survival`, `so-multivar`, `statoxide`, or `so-py`; zero direct `linearspan` or `libm` dependencies; `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

### Primary Entry Points & Contracts

| Module | Public Entry Points | Primary Config & Result Structs |
| :--- | :--- | :--- |
| `model` | `ModelBuilder::{new, normal, half_normal, student_t, cauchy, half_cauchy, exponential, gamma, inverse_gamma, beta, log_normal, uniform, laplace, normal_vec, ordered_normal, dirichlet, lkj_cholesky, deterministic, observe_*, add_potential, compile}`, `CompiledBayesModel::{eval_unconstrained_logp_and_grad, eval_prior_and_lik, constrain_draw, unconstrain_point, eval_pointwise_log_lik, sample_prior_predictive, sample_posterior_predictive}` | `Param`, `RvHandle`, `RvVecHandle`, `LogDensity`, `LogDensityEval`, `ClosureLogDensity`, `PredictiveSamples` |
| `mcmc` | `sample_nuts`, `sample_hmc`, `sample_slice`, `sample_metropolis`, `InferenceData::{plan, posterior_estimate}` | `NutsConfig`, `HmcConfig`, `SliceConfig`, `MetropolisConfig`, `MassMatrixKind`, `InferenceData`, `SampleStats` |
| `vi` | `fit_advi`, `fit_pathfinder`, `fit_laplace` | `AdviConfig`, `AdviMode`, `AdviResult`, `PathfinderConfig`, `PathfinderResult`, `LaplaceConfig`, `LaplaceResult` |
| `smc` | `sample_smc`, `bayes_factor` | `SmcTarget`, `SmcConfig`, `SmcKernel`, `SmcResult`, `BayesFactorResult` |
| `diagnostics` | `r_hat`, `ess_bulk`, `ess_tail`, `mcse_mean`, `mcse_sd`, `hdi`, `eti`, `bfmi_per_chain`, `summarize`, `psis_smooth_log_weights`, `psis_loo`, `waic`, `compare_models`, `savage_dickey_bf` | `ParamSummary`, `PosteriorSummary`, `PsisLooResult`, `WaicResult`, `WeightMethod`, `ModelComparisonRow`, `ModelComparisonResult`, `SavageDickeyResult` |
| `presets` | `bayesian_linear_regression`, `bayesian_logistic_regression`, `hierarchical_normal_model`, `hierarchical_normal_model_configured`, `fit_hierarchical_normal` | `SigmaPrior`, `BayesLinearConfig`, `BayesLogisticConfig`, `HierarchicalNormalConfig`, `BayesRegressionResult` |

### Error Taxonomy (`so_core::SoError`)

- `SoError::NonFiniteInput` — Any `NaN`/`Inf` in observed data, fixed hyperparameters, initial coordinates, or diagnostic inputs.
- `SoError::DimensionMismatch` — Mismatched design-matrix dimensions, observation lengths, chain lengths, or comparison model observation counts.
- `SoError::InsufficientObservations` — Empty observations, fewer than 4 draws for split-$\hat{R}$ / ESS, or fewer than 5 weights for PSIS tail smoothing.
- `SoError::InvalidInput` — Empty model at `compile()`, invalid scale/rate/probability parameters, invalid `target_accept`, `max_treedepth`, or SMC `ess_threshold`.
- `SoError::NumericalInstability` — Failure to locate a finite initial point, non-finite leapfrog/gradient states, or insufficient finite Pathfinder importance candidates.
- `SoError::ConvergenceFailure` — SMC failing to reach $\beta = 1$ within `max_stages`.

---

## 3. Mathematical & Numerical Invariants

1. **Zero-allocation hot leapfrog paths:** Every NUTS/HMC chain allocates one `EvalWorkspace` and one `NutsWorkspace` before warmup and performs zero heap reallocations across leapfrog evaluations.
2. **Bit-reproducible parallel determinism:** All multi-chain MCMC, multi-chain SMC, ADVI, and multi-path Pathfinder runs derive independent streams from `SoRng::seed(seed).split_streams(...)`, guaranteeing bit-identical results independent of `RAYON_NUM_THREADS`.
3. **Exact fused vs. pointwise likelihood parity:** Fused `so-autodiff` nodes (`normal_logpdf_sum`, `linear_normal_logpdf_sum`, `linear_bernoulli_logit_logpmf_sum`) match explicit per-observation sums and `eval_pointwise_log_lik` totals to $< 10^{-12}$.
4. **Exact conjugate & marginal-likelihood recovery:** On conjugate Normal–Normal, Beta–Binomial, Dirichlet–Multinomial, and Gamma–Exponential models, NUTS/HMC/Slice/MH/ADVI/Pathfinder/Laplace/SMC recover exact analytical posterior moments, and Laplace & SMC recover the exact closed-form log marginal likelihood $\ln p(y)$.
5. **Funnel geometry resilience:** Non-centered hierarchical parameterization (`hierarchical_normal_model(..., false)`) explores the Eight Schools posterior with $\hat{R} < 1.03$, healthy BFMI, and Gelman BDA3 shrinkage.
6. **Overflow-free log-space diagnostics & exact simplex stacking:** PSIS tail exceedances operate on relative shifted log scale `exp(r - cutoff) - 1`, SMC ESS/marginal likelihood operate via `logsumexp`, and Bayesian Stacking optimizes over the simplex with exact KKT projection via `so_optim::minimize_fista`.

Detailed mathematical derivations are documented in [bayesian-ppl-nuts-vi-psis.md](../../algorithms/domain/bayesian-ppl-nuts-vi-psis.md).

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::bayes` behind the `bayes` Cargo feature (included in `domain` and default `full`), with `ModelBuilder`, `CompiledBayesModel`, MCMC/VI/SMC samplers, presets, and `ArviZ`-grade diagnostics in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.bayes` (`so.bayes`) paired with the ergonomic zero-math context manager `statoxide.bayes_dsl.Model` (also re-exported at top level as `so.bayes_dsl`), releasing the GIL around `so-bayes` Rayon-parallel MCMC, ADVI, Pathfinder, Laplace, SMC, presets (`bayesian_linear_regression`, `bayesian_logistic_regression`, `fit_hierarchical_normal`, `hierarchical_normal_model`), and diagnostic execution (`r_hat`, `ess_bulk`, `ess_tail`, `mcse_mean`, `mcse_sd`, `hdi`, `eti`, `bfmi`, `psis_loo`, `waic`, `compare_models`, `bayes_factor`, `savage_dickey_bf`).

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance / Validation Target |
| :--- | :--- | :--- |
| NUTS, HMC, Slice, Adaptive MH | `PyMC`, `CmdStanPy` / Stan, `NumPyro` | Conjugate posterior means/SDs within Monte Carlo SE; Eight Schools shrinkage parity; $\hat{R} < 1.02$ |
| ADVI, Pathfinder, Laplace | `PyMC` (`ADVI`), Stan `pathfinder`, analytical Gaussian-Gaussian | Exact machine-precision Laplace $\ln Z$ on quadratic targets; ADVI ELBO & Pathfinder PSIS parity |
| Adaptive-Tempering SMC | `PyMC` (`sample_smc`), closed-form marginal likelihoods | Unbiased $\ln \hat{Z}$ parity on conjugate & multimodal models |
| Diagnostics, PSIS-LOO, WAIC, Stacking | `ArviZ` (`summary`, `rhat`, `ess`, `hdi`, `bfmi`, `loo`, `waic`, `compare`), R `loo` | Exact $\hat{R}$, FFT Bulk/Tail ESS, Zhang–Stephens Pareto $\hat{k}$, `elpd_loo`, `waic`, and stacking weight parity |
