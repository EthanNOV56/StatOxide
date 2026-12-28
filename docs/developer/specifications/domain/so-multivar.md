# Crate Specification: `so-multivar`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 5 (Multivariate Analysis, Structural Equation Modeling, Copulas & Extreme Value Theory)
> **Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

`so-multivar` provides StatOxide's pure-Rust multivariate statistical modeling, latent-variable Structural Equation Modeling (`lavaan`-compatible), elliptical/Archimedean/vine dependence modeling, and Extreme Value Theory (EVT) engines in 100% pure Rust with `#![forbid(unsafe_code)]` and zero panics in production library code.

### In Scope

1. **Dimension Reduction, Factor Analysis & CCA (`pca`)** —
   - `Pca`: Exact thin-SVD Principal Component Analysis (centered or standardized to unit sample variance) with deterministic right-singular-vector sign orientation, explained variance/ratio, scores, loadings, `transform`, and `inverse_transform`.
   - `RandomizedPca`: Halko–Martinsson–Tropp (2011) Algorithm 4.4 randomized SVD with Householder QR re-orthogonalized subspace iterations and deterministic `SoRng` seeding.
   - `ProbabilisticPca`: Tipping & Bishop (1999) closed-form MLE $(\hat{W}, \hat{\sigma}^2)$, exact marginal Gaussian log-likelihood, AIC, BIC, implied covariance, and posterior latent expectations.
   - `SparsePca`: Zou–Hastie–Tibshirani (2006) alternating L1-penalized regression backed by `so_optim::solve_elastic_net_cd` and Procrustes orthogonal updates with QR-adjusted explained variance.
   - `FactorAnalysis`: Exploratory Factor Analysis (EFA) supporting Jöreskog (1967) profiled ML with exact analytical gradient and Heywood-case bounds $[0.005, 1]$, Principal Axis Factoring (PAF), and profiled Minimum Residual (MinRes), paired with `None`, Kaiser-normalized `Varimax`, oblique `Promax` ($\kappa = 4$), and Jennrich (2002) GPA oblique `Oblimin` (Direct Quartimin, $\gamma = 0$), communalities/uniquenesses, Bartlett $\chi^2$ goodness-of-fit test, and `Regression`/`Bartlett` factor scores.
   - `Cca`: Regularized Canonical Correlation Analysis via Cholesky-whitened SVD with sequential Wilks' $\Lambda$ Rao $F$-tests.
2. **Structural Equation Modeling (`sem`)** —
   - `SemModelSpec::parse`: Lavaan-compatible DSL (`=~` measurement loadings, `~` structural regressions, `~~` variances/covariances, `c*var` fixed parameter modifiers, `;`/newline separators, `#` comments) with automatic marker-variable identification (`std_lv = false`) or standardized exogenous latents (`std_lv = true`).
   - Exact Reticular Action Model (RAM) engine $\Sigma(\theta) = F(I - A)^{-1} S (I - A)^{-\top} F^\top$ supporting arbitrary CFA, path analysis, mediation, and latent-variable SEM.
   - Four discrepancy estimators (`Ml`, `Gls`, `Uls`, `Dwls`) with exact analytical matrix-calculus gradients optimized by `so_optim::minimize_lbfgs_b`.
   - `Expected` Fisher Information, `Observed` Hessian Information, and **Satorra–Bentler (1994)** `Robust` scaled $\chi^2$ and sandwich standard errors from raw data.
   - Full `lavaan`-grade fit indices ($\chi^2$, df, p-value, baseline $\chi^2_0$ / $\text{df}_0$, CFI, TLI, RMSEA with exact 90% noncentral $\chi^2$ CI, SRMR, log-likelihood, AIC, BIC), completely standardized estimates (`std_all`), and 1-df Lagrange Multiplier **Modification Indices** (MI & EPC).
3. **Multivariate Inference, Discriminant Analysis, GMM & High-Dimensional Covariance (`inference`)** —
   - `hotelling_t2_1samp` and `hotelling_t2_2samp` with exact $F$-distribution p-values.
   - `manova`: One-way MANOVA solving the symmetric whitened eigenproblem $L_E^{-1} H L_E^{-\top}$ and reporting Pillai's Trace, Wilks' $\Lambda$, Hotelling–Lawley Trace, and Roy's Largest Root with exact/Rao $F$-tests.
   - `box_m_test` (covariance homogeneity with $\chi^2$ and Box's $F$ approximations), `mardia_normality_test` (multivariate skewness & kurtosis), and `henze_zirkler_test` (affine-invariant characteristic-function MVN test).
   - `LdaModel` and `QdaModel` with optional isotropic shrinkage regularization, log-space posterior probabilities, and class prediction.
   - `GaussianMixture`: Multi-start Rayon-parallel $k$-means++ seeded EM over deterministic `SoRng::split_streams` with log-space responsibilities (`logsumexp`), four covariance structures (`Full`, `Tied`, `Diag`, `Spherical`), AIC, BIC, and Integrated Completed Likelihood (ICL).
   - `ledoit_wolf_cov` (exact $O(n p^2)$ analytical optimal shrinkage), `ledoit_wolf_cov_low_rank` (exact $O(T^2 N)$ dual-Gram factorized Ledoit–Wolf without $N \times N$ allocation), `ledoit_wolf_cov_pairwise_nan` (pairwise-complete `NaN`-masked Ledoit–Wolf with exact linear-shrinkage PSD floor), `ewma_cov` (causal reliability-weighted EWMA covariance with cancellation-free denominator and variance-preserving diagonal shrinkage), `oas_cov` (Oracle Approximating Shrinkage), and `graphical_lasso` (Friedman–Hastie–Tibshirani block coordinate descent with duality gap).
4. **Elliptical, Archimedean & Vine Copulas (`copula`)** —
   - `pseudo_observations`: Column-wise empirical probability integral transform $\operatorname{rank}(x_{ij}) / (n + 1)$.
   - `BivariateCopula` (`Independence`, `Gaussian`, `StudentT`, `Clayton`, `Gumbel`, `Frank`, `Joe`) with exact `pdf`, `log_pdf`, `cdf`, conditional `h_func` ($\partial C/\partial v$), exact inverse `h_inv`, analytical `kendall_tau`, lower/upper `tail_dependence`, MLE & inversion-of-Kendall-$\tau$ fitting, and exact Rosenblatt sampling.
   - Arbitrary-dimension `GaussianCopula` and `StudentTCopula` (Kendall-$\tau$ + Demarta–McNeil EM correlation refinement + profile MLE on $\nu$).
   - `VineCopula`: Unified C-Vine, D-Vine, and Dißmann (2013) sequential MST R-Vine engine with Rayon-parallel AIC/BIC pair-copula selection, canonical natural-order R-Vine matrix storage, exact joint `log_pdf`, and exact Rosenblatt inverse sampling.
5. **Extreme Value Theory (`evt`)** —
   - `GevFit`: Block maxima GEV MLE (continuous $\xi \to 0$ analytical gradients via L-BFGS-B + observed Fisher covariance) and Hosking–Wallis–Wood (1985) PWM/L-moments estimator, $T$-block return levels with Delta-method and exact Coles (2001) 2D **profile-likelihood** confidence intervals.
   - `GpdFit`: Peaks-Over-Threshold GPD MLE and Hosking–Wallis (1987) PWM, empirical exceedance rate $\hat{\zeta}_u$, $m$-period return levels incorporating binomial rate variance, and `mean_residual_life` threshold diagnostics.
   - `hill_estimator` and `pickands_estimator` nonparametric tail-index estimators with exact asymptotic standard errors (Dekkers–de Haan 1989 for Pickands) and 95% CIs.

### Explicit Non-Goals & Tier Boundaries

- **No MCMC / Bayesian SEM or Bayesian Copulas:** Probabilistic programming, HMC/NUTS, and variational inference belong in `so-bayes` (Wave 5B).
- **No C/C++ or Fortran FFI:** Strictly pure Rust; no LAPACK/BLAS, `nloptr`, `lavaan`, `VineCopula` C++, or `statrs` dependencies.
- **Strict tier & dependency isolation:** Depends exclusively on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-stats`, `rayon`, `serde`, and `indexmap`. Zero direct `linearspan`, zero direct `libm`, zero `pyo3`, and `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

### Primary Entry Points & Contracts

| Module | Public Entry Points | Primary Config & Result Structs |
| :--- | :--- | :--- |
| `pca` | `Pca::fit`, `RandomizedPca::fit`, `ProbabilisticPca::fit`, `SparsePca::fit`, `FactorAnalysis::{fit, scores}`, `Cca::{fit, transform}` | `FactorMethod`, `FactorRotation`, `FactorScoreMethod`, `CanonicalTest` |
| `sem` | `SemModelSpec::parse`, `SemModel::{fit, fit_cov, discrepancy_and_grad}` | `SemConfig`, `SemEstimator`, `SemSeKind`, `SemOperator`, `SemFit`, `SemFitIndices`, `SemParamEstimate`, `ModificationIndex` |
| `inference` | `hotelling_t2_1samp`, `hotelling_t2_2samp`, `manova`, `box_m_test`, `mardia_normality_test`, `henze_zirkler_test`, `LdaModel::fit`, `QdaModel::fit`, `GaussianMixture::fit`, `ledoit_wolf_cov`, `ledoit_wolf_cov_low_rank`, `ledoit_wolf_cov_pairwise_nan`, `ewma_cov`, `oas_cov`, `graphical_lasso` | `HotellingResult`, `ManovaResult`, `ManovaStat`, `BoxMResult`, `MardiaTestResult`, `HenzeZirklerResult`, `GmmCovType`, `GmmConfig`, `ShrinkageCovResult`, `LowRankLedoitWolfResult`, `GraphicalLassoResult` |
| `copula` | `pseudo_observations`, `BivariateCopula::{pdf, log_pdf, cdf, h_func, h_inv, kendall_tau, tail_dependence, sample, fit_itau, fit_mle}`, `GaussianCopula::{new, fit, log_pdf, sample}`, `StudentTCopula::{new, fit, log_pdf, sample}`, `VineCopula::{fit, log_pdf, sample}` | `BivariateCopulaFamily`, `VineStructure`, `VineCriterion` |
| `evt` | `GevFit::{fit, return_level, profile_return_level_ci}`, `GpdFit::{fit, return_level}`, `mean_residual_life`, `hill_estimator`, `pickands_estimator` | `EvtMethod`, `ReturnLevelResult`, `MeanResidualLifePoint`, `TailIndexEstimate` |

`ProbabilisticPca::covariance()` returns `SoResult<Mat<f64>>`. It checks
the loading dimensions and reports a numerical error if the implied
covariance cannot be represented in binary64.

### Error Taxonomy (`so_core::SoError`)

- `SoError::NonFiniteInput` — Any `NaN`/`Inf` in input matrices, slices, fixed modifiers, or scalar parameters.
- `SoError::DimensionMismatch` — Row/column count mismatches across paired blocks (`Cca`, `hotelling_t2_2samp`), labels (`manova`, `LdaModel`, `QdaModel`), column names (`SemModel`), or query transforms.
- `SoError::InsufficientObservations` — Sample size below identifiability thresholds ($n \le p$ for Hotelling/EFA/Box's M, $n \le p + 1$ for Mardia/Henze–Zirkler, $\nu_e < p$ for MANOVA, fewer than 3 maxima/exceedances for GEV/GPD).
- `SoError::InvalidInput` — Out-of-range component/factor counts, invalid shrinkage/probability parameters, under-identified SEM (`n_free > p(p+1)/2`), copula parameters outside domain, observations outside $[0, 1]$, invalid return periods or $k$ bounds.
- `SoError::FormulaError` — Malformed SEM DSL syntax, invalid variable identifiers, or self-regression.
- `SoError::SingularMatrix` — Non-SPD sample/error/pooled covariance matrices or singular $I - A$ in SEM.
- `SoError::NumericalInstability` — Order-statistic spacing collapse in Pickands or non-finite solver iterates.

---

## 3. Mathematical & Numerical Invariants

1. **Deterministic sign & thread-count invariance:** PCA/RandomizedPCA/SparsePCA/EFA/CCA orient every eigenvector/loading column deterministically; parallel GMM restarts use `SoRng::split_streams` so results are bit-identical independent of `RAYON_NUM_THREADS`.
2. **Exact rotation covariance invariance:** All orthogonal (`Varimax`) and oblique (`Promax`, `Oblimin`) EFA rotations preserve $\Lambda \Phi \Lambda^\top = \Lambda_0 \Lambda_0^\top$ to $< 10^{-10}$.
3. **Machine-precision SEM analytical gradients:** RAM matrix-calculus gradients for ML, GLS, ULS, and DWLS match central finite differences to $< 10^{-9}$; under multivariate normality, Satorra–Bentler $c_{\text{SB}} \to 1$ and sandwich SEs reduce identically to normal-theory expected SEs.
4. **Exact MANOVA–Hotelling equivalence:** For two groups ($g = 2$), all four MANOVA $F$-statistics (Pillai, Wilks, Hotelling–Lawley, Roy) and p-values match `hotelling_t2_2samp` to $< 10^{-10}$.
5. **Exact copula $h$-function inversion:** All seven bivariate copulas satisfy $h(h^{-1}(p \mid v) \mid v) = p$ and $h^{-1}(h(u \mid v) \mid v) = u$ to $< 10^{-11}$, with exact $C^1$ partial-derivative agreement $\partial C / \partial v = h$ and $\partial h / \partial u = c$.
6. **Singularity-free $\xi \to 0$ EVT gradients:** Both GEV and GPD use unified cancellation-free Taylor series for $s(z, \xi) = -\ln(1 + \xi z)/\xi$ and $\partial s / \partial \xi$ across $\xi = 0$, guaranteeing smooth convergence on Gumbel and Exponential regimes.
7. **Scale- & Shift-Equivariant Analytical Shrinkage, Low-Rank, NaN-Masked, & EWMA Covariances:** `ledoit_wolf_cov`, `ledoit_wolf_cov_low_rank`, and `oas_cov` center with near-`f64::MAX` `2^-512` pre-scaling, per-column Sterbenz anchoring, and two-step compensated subtraction, equilibrate $X_c$ by an exact power of two, apply a scale-relative isotropy guard $\tau_{\text{iso}} = (p \cdot \varepsilon_{\text{mach}} \cdot \tilde{\mu})^2$, and reject overflowing final covariances with `SoError::NumericalInstability`. Across all four shrinkage estimators (`ledoit_wolf_cov`, `ledoit_wolf_cov_low_rank`, `ledoit_wolf_cov_pairwise_nan`, `oas_cov`), degenerate isotropy ($p = 1$, $S = \mu I_p$ within $\tau_{\text{iso}}$, or all-constant $X_c \equiv 0$) canonically reports `shrinkage = 1.0` — matching the exact continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$ (whereas `scikit-learn` jumps discontinuously to `0.0`) and preserving the Woodbury invariant `diag_shift = \mu > 0, factor = 0` on isotropic SPD covariance in `LowRankLedoitWolfResult`. `ledoit_wolf_cov_low_rank` evaluates all Ledoit–Wolf invariants from the $T \times T$ dual Gram matrix $K = X_c X_c^\top$ in $O(T^2 N)$ time without allocating an $N \times N$ matrix (falling back to the direct anisotropy sum only when $N < T$ and near-isotropic), guaranteeing $\hat{\Sigma} = \texttt{diag\_shift}\cdot I_N + \texttt{factor}^\top \texttt{factor}$ matches `ledoit_wolf_cov` to machine precision. `ledoit_wolf_cov_pairwise_nan` treats only `NaN` as missing (rejecting `±Inf` and pairs with overlap `< min_periods`, even on constant columns) and enforces the exact linear-shrinkage PSD floor $\hat{\rho} = \max(\hat{\rho}_0, -\lambda_{\min}(S)/(\mu - \lambda_{\min}(S)))$ whenever pairwise $S$ is indefinite. `ewma_cov` evaluates the reliability denominator via the cancellation-free identity $D_{\text{rel}} = (2 S_1 + \max(S_1^2 - S_2, 0))/(1 + S_1)$, rejecting underflowed `half_life` where $S_1 = 0$ (effective sample size $= 1$) with `SoError::NumericalInstability`.

Detailed mathematical derivations are documented in [multivariate-sem-copulas-evt.md](../../algorithms/domain/multivariate-sem-copulas-evt.md).

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::multivar` behind the `multivar` Cargo feature (included in `domain` and default `full`), with PCA/FastICA/PLS/EFA/CCA, `SemModel`, multivariate tests, LDA/QDA/GMM, shrinkage/GLasso, Copulas, and EVT estimators in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.multivar` (`so.multivar`), providing zero-copy NumPy wrappers releasing the GIL around `so-multivar` compute (`fit_pca`, `fit_randomized_pca`, `fit_probabilistic_pca`, `fit_sparse_pca`, `fit_factor_analysis`, `fit_cca`, `fit_pls`, `fit_fast_ica`, `fit_sem`, `hotelling_t2_1samp`, `hotelling_t2_2samp`, `manova`, `box_m_test`, `mardia_normality_test`, `henze_zirkler_test`, `fit_lda`, `fit_qda`, `fit_gmm`, `ledoit_wolf_cov`, `oas_cov`, `graphical_lasso`, `pseudo_observations`, `fit_bivariate_copula`, `fit_gaussian_copula`, `fit_student_t_copula`, `fit_vine_copula`, `fit_gev`, `fit_gpd`, `mean_residual_life`, `hill_estimator`, `pickands_estimator`).

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance / Validation Target |
| :--- | :--- | :--- |
| PCA, PPCA, SparsePCA, EFA, CCA | `scikit-learn` (`PCA`, `FactorAnalysis`, `SparsePCA`), R `stats::factanal`, `psych::fa`, `CCP::p.asym` | $\le 10^{-10}$ on PCA/PPCA/CCA; $\le 10^{-5}$ on EFA ML loadings, uniquenesses & Bartlett $\chi^2$ |
| Structural Equation Modeling (SEM) | R `lavaan` (`cfa`, `sem`, `modindices`), `semopy` | $\le 10^{-5}$ on ML parameter estimates, CFI/TLI/RMSEA (90% CI)/SRMR, Satorra–Bentler scaled $\chi^2$, and MIs |
| MANOVA, Box's M, Mardia, HZ, GMM, Shrinkage, Glasso | R `stats::summary.manova`, `biotools::boxM`, `MVN::mvn`, `scikit-learn` (`GaussianMixture`, `LedoitWolf`, `OAS`, `GraphicalLasso`) | $\le 10^{-10}$ on MANOVA/Box's M/Mardia/HZ/Ledoit–Wolf/OAS; exact BIC/ICL parity on GMM & support/gap parity on Glasso |
| Elliptical, Archimedean & Vine Copulas | R `VineCopula` (`BiCopPDF`, `BiCopHfunc`, `BiCopPar2Tau`, `RVineStructureSelect`, `RVineLogLik`, `RVineSim`) | $\le 10^{-11}$ on bivariate densities, $h$ / $h^{-1}$, analytical $\tau$ & tail dependence; joint vine log-likelihood parity |
| EVT (GEV, GPD, Return Levels, Hill, Pickands) | R `ismev` (`gev.fit`, `gpd.fit`, `gev.prof`), `extRemes`, `lmom`, `evir` | $\le 10^{-6}$ on GEV/GPD MLE & PWM parameters, return levels, profile CIs, Hill & Pickands |
