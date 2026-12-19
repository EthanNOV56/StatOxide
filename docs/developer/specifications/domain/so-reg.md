# Crate Specification: `so-reg`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 2 (Regression, GLM/GEE/BetaReg, Discrete Choice, Robust/Quantile, Mixed-Effects, Penalized/Debiased, Nonparametric/GAM)
> **Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

`so-reg` provides pure-Rust parametric, semi-parametric, mixed-effects, penalized, and nonparametric regression estimation with unified heteroskedasticity-, autocorrelation-, and cluster-robust inference across StatOxide.

### In Scope

1. **Unified Sandwich & Robust Covariance Engine (`vcov`)** — Homoskedastic, White/MacKinnon–White/Cribari-Neto `HC0`–`HC4`, Newey–West / Andrews HAC (`Bartlett`, `Parzen`, `QuadraticSpectral`) with Andrews (1991) AR(1) automatic plug-in bandwidth, one-way and Cameron–Gelbach–Miller (2011) multi-way clustered covariance with finite-sample correction and optional PSD projection, Driscoll–Kraay panel covariance, Bell–McCaffrey (2002) leverage-adjusted `CR2` with exact Satterthwaite degrees of freedom, and fast deterministic Rayon-parallel Restricted Wild Cluster Bootstrap (Rademacher and Webb 6-point).
2. **Linear Models (`linear`)** — Rank-revealing column-pivoted QR OLS (array & Wilkinson–Rogers formula entry points with stateful out-of-sample `predict_table`), WLS, Cholesky-whitened GLS, iterated Prais–Winsten / Cochrane–Orcutt GLSAR, equality-constrained Restricted Least Squares ($R \beta = q$), Rolling OLS, and exact Brown–Durbin–Evans Recursive Least Squares with CUSUM / CUSUM-SQ.
3. **Regression Diagnostics (`diagnostics`)** — Breusch–Pagan / Koenker (LM & F), White (LM & F), Goldfeld–Quandt, Durbin–Watson, Breusch–Godfrey (LM & F), Ramsey RESET, Chow structural break, Likelihood Ratio $\chi^2$, and multivariate Delta-method inference.
4. **Generalized Linear Models & GEE (`glm`, `gee`)** — QR step-halving IRLS GLMs across Gaussian, Binomial, Poisson, Gamma, InverseGaussian, NegativeBinomial (fixed $\alpha$), Tweedie, QuasiPoisson, and QuasiBinomial families with canonical and non-canonical links, offsets, prior weights, robust covariances, and analytical Delta-method AME/MEM marginal effects; Liang–Zeger GEE with Independence, Exchangeable, AR(1), and Unstructured working correlations, robust sandwich SEs, and Pan (2001) QIC/QICu.
5. **Discrete Choice, Count, Censored & Selection MLEs (`discrete`)** — Binary Logit/Probit (McFadden $R^2$, LLR, AME/MEM), Multinomial Logit (base-0 softmax with exact analytic block Hessian and Trust-Region Newton-CG), Ordered Logit/Probit (monotone cutpoints via `Bijector::Ordered`), joint NB2 Negative Binomial MLE, Zero-Inflated ZIP/ZINB with Vuong (1989) closeness test, two-part Hurdle (Poisson/NegBin), left/right/two-sided Tobit (globally strictly convex Olsen parameterization), and Heckman Two-Step with exact Greene (1981) corrected covariance.
6. **Robust & Quantile Regression (`robust`, `quantile`)** — M-estimation IRLS (`HuberT`, `TukeyBiweight`, `AndrewsWave`, `Hampel`, `RamsayE`) with MAD / Huber Proposal 2 scale and `H1`/`H2`/`H3` covariances, 50%-breakdown Yohai MM-estimator, 1D Theil–Sen with Sen CI, and Portnoy–Koenker IPM Quantile Regression (`fit` / `fit_multi`) with Powell kernel sandwich (Hall–Sheather bandwidth) and pairs bootstrap SEs.
7. **Mixed-Effects Models (`mixed`)** — Bates–Mächler–Bolker–Walker (`lme4`) exact profiled REML/ML Linear Mixed Models using block-diagonal group Woodbury Cholesky factorizations ($O(G(q^3 + q^2 p + q p^2))$ per evaluation, zero $n \times n$ matrices), BLUPs, ICC, and Nakagawa–Schielzeth marginal/conditional $R^2$; random-intercept Binomial/Poisson GLMMs via Laplace (`n_agq = 1`) and Adaptive Gauss–Hermite Quadrature (`n_agq >= 3`).
8. **Penalized & High-Dimensional Post-Selection Inference (`penalized`)** — SVD closed-form Ridge with $O(np)$ analytic GCV/LOOCV, ElasticNet/Lasso with deterministic K-fold CV (`lambda_min` & `lambda_1se`), proximal-Newton Penalized Logistic Regression, and Zhang–Zhang / van de Geer et al. (2014) Debiased Lasso with Rayon-parallel nodewise precision estimation valid for $p \ge n$.
9. **Nonparametric & Additive Smoothers (`nonparametric`)** — Cleveland (1979) LOWESS (linear & quadratic with Tukey biweight robustness), Nadaraya–Watson & Local Linear kernel regression with LOO-CV bandwidth selection, Reinsch $O(n)$ natural cubic smoothing splines solved via banded SPD Cholesky with exact Takahashi $O(n)$ GCV trace, and Eilers–Marx P-spline GAMs via PIRLS + GCV.

### Explicit Non-Goals & Tier Boundaries

- **No panel HDFE / IV / GMM / causal quasi-experiments:** High-dimensional absorbed fixed effects (`FeOlsModel`), 2SLS/LIML/GMM/JIVE, and DiD/RDD belong in `so-panel` (Wave 3).
- **No descriptive statistics / nonparametric hypothesis tests:** Core tests and multiple-testing adjustments belong in `so-stats` (Wave 2 sibling); `so-reg` has **zero dependency on `so-stats`**.
- **Strict kernel-only dependency boundary:** Depends exclusively on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`, `rayon`, and `serde`. Zero direct `linearspan`, zero direct `libm`, zero `pyo3`, and `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

### Primary Types & Entry Points

| Module | Public Entry Points | Primary Result Structs |
| :--- | :--- | :--- |
| `vcov` | `compute_sandwich_vcov`, `compute_cr2_vcov`, `wild_cluster_bootstrap` | `VcovRequest`, `ClusterSpec`, `Cr2Result`, `WildBootstrapResult` |
| `linear` | `OlsModel::{fit, fit_formula}`, `WlsModel::fit`, `GlsModel::fit`, `GlsarModel::fit`, `RestrictedLsModel::fit`, `RollingOls::{fit, fit_with_config}`, `RecursiveLs::fit` | `LinearFit`, `GlsarFit`, `RestrictedLsFit`, `RollingOlsConfig`, `RollingOlsResult` (with per-window `rank`, `n_obs`), `RecursiveLsResult` |
| `diagnostics` | `breusch_pagan_test`, `white_test`, `goldfeld_quandt_test`, `durbin_watson`, `breusch_godfrey_test`, `ramsey_reset_test`, `chow_test`, `likelihood_ratio_test`, `delta_method` | `LmFTestResult`, `DeltaMethodResult`, `HypothesisTest` |
| `glm` | `GlmModel::{fit, fit_formula}` | `GlmFit`, `GlmConfig`, `GlmFamily`, `GlmLink`, `MarginalEffectsResult` |
| `gee` | `GeeModel::fit` | `GeeFit`, `GeeConfig`, `WorkingCorrelation` |
| `discrete` | `LogitModel::fit`, `ProbitModel::fit`, `MultinomialLogit::fit`, `OrderedModel::fit`, `NegBinModel::fit`, `ZeroInflatedModel::fit`, `HurdleModel::fit`, `TobitModel::fit`, `HeckmanTwoStep::fit` | `BinaryChoiceFit`, `MultinomialLogitFit`, `OrderedFit`, `NegBinFit`, `ZeroInflatedFit`, `HurdleFit`, `TobitFit`, `HeckmanFit` |
| `robust` | `RlmModel::fit`, `MmEstimator::fit`, `theil_sen_1d` | `RlmFit`, `RlmConfig`, `RobustNorm`, `RlmCovType`, `TheilSenResult` |
| `quantile` | `QuantRegModel::{fit, fit_multi}` | `QuantRegFit`, `QuantRegConfig`, `QuantRegSeMethod` |
| `mixed` | `LmmModel::fit`, `GlmmModel::fit` | `LmmFit`, `LmmConfig`, `GlmmFit`, `GlmmConfig` |
| `penalized` | `RidgeModel::{fit, fit_non_negative, fit_cv, fit_cv_with_options}`, `solve_ridge_gram`, `ElasticNetModel::{fit, fit_cv}`, `PenalizedLogitModel::fit`, `DebiasedLasso::fit` | `RidgeFit`, `RidgeGramFit`, `RidgeCvFit`, `ElasticNetCvFit`, `PenalizedLogitFit`, `DebiasedLassoFit` |
| `nonparametric` | `lowess`, `KernelReg::fit`, `SmoothingSpline::fit`, `GamModel::fit` | `LowessResult`, `KernelRegFit`, `SmoothingSplineFit`, `GamFit` |

### Error Taxonomy (`so_core::SoError`)

- `SoError::NonFiniteInput` — Any `NaN`/`Inf` in `X`, `y`, weights, offsets, bounds, or hyperparameters.
- `SoError::DimensionMismatch` — Row/column mismatches across `X`, `y`, `Z`, `weights`, `groups`, `R`/`q`, or prediction matrices.
- `SoError::InvalidInput` — Support violations (e.g., Binomial $y \notin [0, 1]$, Gamma $y \le 0$, `OrderedModel` containing an explicit constant column, `tau` $\notin (0, 1)$, `frac` $\notin (0, 1]$).
- `SoError::InsufficientObservations` — $n \le \operatorname{rank}(X)$, fewer than 2 clusters/groups/time periods, or empty regimes in Chow/Goldfeld–Quandt/Hurdle.
- `SoError::SingularMatrix` — Zero-rank design, non-SPD covariance in GLS/Wald/Cholesky, or collinear contrast in wild bootstrap.
- `SoError::NumericalInstability` — Unit leverage ($h_{ii} \ge 1$) under `HC2`/`HC3`/`HC4` or non-finite objective evaluation.

---

## 3. Mathematical & Numerical Invariants

1. **No normal equations or Gram downdating in least squares:** OLS, WLS, GLS, GLSAR, RLM IRLS, GLM IRLS, `RollingOls` (hybrid zero-copy `DirectLeanQr` + subtraction-free Anchored `TwoStackQr`), and `RecursiveLs` ($O(p^2)$-per-step Givens-QR) use power-of-two column-equilibrated orthogonal QR factorizations, preserving $\kappa_2(X)$ rather than squaring it to $\kappa_2(X)^2$ and guaranteeing $\sqrt{f_t} \ge 1$ in RLS and zero post-outlier-exit drift in `RollingOls`.
2. **Explicit rolling missingness, weight, and rank-drop contracts:** `RollingOls::fit` defaults to `MissingPolicy::Raise` (rejecting `NaN`/`±Inf`); `RollingOls::fit_with_config` adds opt-in `MissingPolicy::Omit` (dropping `NaN` rows and `w_t == 0` while still rejecting `±Inf`, negative/non-finite weights, and `MissingPolicy::Propagate`), records per-window `rank` and `n_obs`, and emits `NaN` rows (never aborting the series) on windows with `rank == 0`, `n_obs < min_n_obs`, or `n_obs <= rank`.
2. **Tail-safe log-space likelihoods:** Tobit, Probit, Heckman, Multinomial Logit, ZIP/ZINB, and AGQ GLMM evaluate extreme tails using `so_special::{log_ndtr, log_norm_sf, logaddexp, logsumexp, softplus}` so $0/0$ and $\exp(\pm 800)$ overflows never occur.
3. **Zero $n \times n$ allocation in LMM & Smoothing Splines:** `LmmModel` reduces every REML/ML evaluation to $G$ independent $q \times q$ Cholesky factorizations; `SmoothingSpline` solves the pentadiagonal Reinsch system and computes exact GCV effective degrees of freedom in $O(n)$ memory and time.
4. **Rank-truncated Ridge SVD continuity, Gram-matrix Ridge, and non-negative Ridge across $\lambda \ge 0$:** `RidgeModel` uses two-part compensated centering (`so_linalg::accurate_mean_and_residuals`) with exact two-part intercept recovery and truncates numerical-zero singular values $\sigma_c \le \max(n, p) \cdot \varepsilon_{\text{mach}} \cdot \sigma_{\max}$ for all $\lambda \ge 0$, guaranteeing shift-invariant collinear rank preservation and smooth convergence to the exact minimum-$\ell_2$-norm Moore–Penrose solution at $\lambda = 0$. `solve_ridge_gram` solves the unnormalized penalty $(G + \lambda I_p)\beta = c$ directly from `so_optim::GramSufficientStats` via `validate_psd` (sequential Cholesky for well-conditioned $\lambda > 10^{-8} d_{\max}$, rank-truncated spectral fallback at $\lambda = 0$ or near-singular regimes, and covariance-update coordinate descent with active-set effective degrees of freedom when `non_negative == true`), matching `RidgeModel::fit_non_negative` and `RidgeModel::fit_cv_with_options(..., non_negative)`.
5. **Deterministic parallel reproducibility:** Wild Cluster Bootstrap, QuantReg pairs bootstrap, ElasticNet K-fold CV, MM-estimator Fast-S, and Debiased Lasso nodewise CV derive independent child streams via `SoRng::split_streams` / seeded `SoRng`, guaranteeing bit-reproducible outputs regardless of Rayon thread scheduling.
6. **Strict zero-panic & zero-unsafe guarantee:** Enforced at compile time by `#![forbid(unsafe_code)]` and `#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, ...))]`.

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::reg` behind the `reg` Cargo feature (included in `domain` and default `full`), with primary estimators, configs, and diagnostics in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.reg` (`so.reg`), providing thin zero-copy NumPy and Arrow PyCapsule formula wrappers releasing the GIL around `so-reg` Rust compute (`fit_ols`, `fit_ols_formula`, `fit_glm`, `fit_glm_formula`, `fit_gee`, `fit_beta_reg`, `fit_logit`/`fit_probit`/`fit_mnlogit`/`fit_ordered`/`fit_negbin`/`fit_zip`/`fit_zinb`/`fit_hurdle`/`fit_tobit`/`fit_heckman`, `fit_rlm`/`fit_mm`/`fit_quantreg`, `fit_lmm`/`fit_glmm`, `fit_ridge_cv`/`fit_elastic_net_cv`/`fit_debiased_lasso`, `lowess`/`fit_kernel_reg`/`fit_smoothing_spline`/`fit_gam`, `ols_influence_diagnostics`, `anova_lm_nested`, `compute_cr2_vcov`, `wild_cluster_bootstrap`).

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance Budget |
| :--- | :--- | :--- |
| OLS / Rolling / Recursive LS (`LinearFit`, `RollingOls`, `RecursiveLs`) | NIST StRD (`Longley`, `Wampler`, `Filip`), `statsmodels` (`OLS`, `RollingOLS`, `RecursiveLS`), R `stats::lm` | $\le 10^{-10}$ rel. on Longley $\hat{\beta}$, $\le 10^{-9}$ on SE; $\le 10^{-12}$ on `RollingOLS`/`RecursiveLS` fixtures |
| Sandwich (`HC0`–`HC4`, `HAC`, `Cluster`, `CR2`) | R `sandwich` (`vcovHC`, `NeweyWest`, `vcovCL`, `vcovSCC`), `clubSandwich`, `fixest`, `statsmodels` | $\le 10^{-10}$ exact algebra; CR2 df $= G - 1$ to $10^{-10}$ |
| GLM & GEE | R `stats::glm`, `geepack`, `statsmodels.GLM` / `GEE` | $\le 10^{-8}$ on $\hat{\beta}$, deviance, AME, QIC |
| Discrete / Count / Tobit / Heckman | `statsmodels` (`Logit`, `MNLogit`, `OrderedModel`, `NegativeBinomial`, `ZIP`/`ZINB`), R `MASS::polr`, `pscl`, `AER::tobit`, `sampleSelection` | $\le 10^{-6}$ on MLE $\hat{\beta}$ and log-likelihood |
| RLM / MM / QuantReg | `statsmodels.RLM` (`H1`–`H3`), `robustbase::lmrob`, `statsmodels.QuantReg` & R `quantreg` | $\le 10^{-8}$ on point estimates, $\le 10^{-4}$ on Powell SEs |
| LMM & GLMM | R `lme4::lmer` / `glmer`, closed-form balanced ANOVA | $\le 10^{-8}$ exact ANOVA REML; $\le 10^{-5}$ on multi-dim REML/AGQ |
| Penalized & Debiased Lasso | R `glmnet`, `hdi::lasso.proj`, `scikit-learn` RidgeCV | $\le 10^{-8}$ on Ridge GCV/LOOCV & CD KKT residuals |
| Nonparametric & GAM | `statsmodels.lowess`, R `stats::smooth.spline`, `mgcv::gam` | $\le 10^{-10}$ Reinsch exact linear invariant; GCV/EDF parity |
