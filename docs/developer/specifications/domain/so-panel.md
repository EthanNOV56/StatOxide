# Crate Specification: `so-panel`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 3 (Panel Econometrics, Instrumental Variables, Equation Systems & Quasi-Experiments)
> **Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

`so-panel` delivers pure-Rust panel econometrics, high-dimensional fixed-effects regression, dynamic panel GMM, instrumental variables, multi-equation systems, empirical asset pricing, and modern quasi-experimental causal inference (staggered DiD, synthetic control / SDID, and regression discontinuity) as a pure-Rust library crate.

### In Scope

1. **Multi-Way HDFE Panel Regression & Dynamic Panel GMM (`panel`)** — `FeOlsModel` (`prepare`, `fit`, `fit_multi`, `fit_formula` supporting `y ~ x1 + x2 | fe1 + fe2`) and reusable `PreparedFeOls` (`fit_outcome`, `fit_outcome_with_config`, `fit_outcomes`) powered by `so_linalg::HdfeSpec` (Correia singleton pruning, `u32` compact group indices, scale-equivariant CG-accelerated symmetric alternating projections, exact connected-component absorbed DOF), supporting OLS/WLS and unified `so_reg::compute_sandwich_vcov` (Homoskedastic, `HC0`–`HC4`, HAC, One-Way/Multi-Way Clustered with nested-FE DOF adjustment matching `fixest`/`linearmodels`, and Driscoll–Kraay); `RandomEffectsModel` (Swamy–Arora, Wallace–Hussain, Nerlove variance components with unbalanced exact quasi-demeaning GLS); `FirstDifferenceModel`, `BetweenModel`, `PooledOlsModel`; `hausman_test` & `pesaran_cd_test`; and `DynamicPanelGmm` (Arellano–Bond Difference GMM & Blundell–Bond System GMM with 1-step/2-step estimation, full or collapsed instruments, Windmeijer 2005 finite-sample covariance correction, Hansen $J$, and Arellano–Bond AR(1)/AR(2) tests).
2. **Instrumental Variables (`iv`)** — `IvModel` (`fit` & `fit_formula` supporting `y ~ x_exog | fe | (endog ~ z1 + z2)`) covering 2SLS, LIML, Fuller($\alpha$), 1-step/2-step/iterated IV-GMM, and Hansen–Heaton–Yaron IV-CUE (via `so_optim::minimize_lbfgs`), optional multi-way HDFE absorption, and full weak-IV / specification diagnostics: first-stage $F$, Cragg–Donald minimum eigenvalue $F$, Kleibergen–Paap robust $rk$ Wald $F$, Anderson–Rubin joint test & exact 1D weak-IV robust confidence interval (detecting unbounded confidence sets), Sargan / Hansen $J$ overidentification test, and Wu–Hausman / Wooldridge control-function endogeneity test.
3. **Equation Systems & Asset Pricing (`systems`)** — Zellner `SurModel` (FGLS and Iterated SUR via Cholesky-whitened stacked QR, McElroy system $R^2$, Breusch–Pagan independence LM test), Zellner–Theil `ThreeSlsModel` (3SLS system IV), and two-pass `FamaMacBeth` cross-sectional asset pricing with classical FM, Newey–West HAC, and Shanken (1992) errors-in-variables covariances plus the exact Gibbons–Ross–Shanken (1989) $F$-test for zero pricing errors.
4. **Modern Staggered Difference-in-Differences & Event Study (`did`)** — `CallawaySantAnna` (Never-Treated & Not-Yet-Treated controls; Outcome Regression, stabilized Hajek IPW via `so_reg::LogitModel`, and Sant'Anna–Zhao Doubly Robust $\mathrm{ATT}(g, t)$; analytical influence functions; Rayon-parallel deterministic Mammen multiplier bootstrap simultaneous uniform bands; Simple, Dynamic, Group, and Calendar aggregations), `SunAbraham` (cohort-interacted TWFE with exact cohort-share weighting), `BorusyakImputation` (untreated-only 2-way FE imputation via `HdfeSpec` + spanning-tree FE recovery + BJS Theorem-3 conservative variance via matrix-free bipartite CG), canonical TWFE `EventStudy` with joint pre-trend Wald $F$-test, and Rambachan–Roth (2023) `HonestDidSensitivity` ($\Delta^{\text{RM}}(\bar{M})$ and $\Delta^{\text{SD}}(M)$ sharp identified sets via `so_optim::solve_lp`, Imbens–Manski robust CIs, and breakdown values).
5. **Synthetic Control & Synthetic DiD (`synth`)** — Abadie–Diamond–Hainmueller `SyntheticControl` (simplex weights via `so_optim::solve_qp`, pre/post RMSPE ratio, Rayon-parallel in-space placebo permutation p-value), Arkhangelsky et al. (2021) `SyntheticDid` (noise-calibrated regularized unit weights $\hat{\omega}$, time weights $\hat{\lambda}$, weighted two-way FE double-difference $\hat{\tau}^{\text{sdid}}$, and Placebo / Jackknife / Bootstrap SEs), and Ben-Michael–Feller–Rothstein (2021) Ridge-`AugmentedSynth` with automatic leave-one-period-out CV penalty selection.
6. **Regression Discontinuity Design (`rdd`)** — Sharp & Fuzzy `RddModel` (`Triangular`, `Epanechnikov`, `Uniform` kernels; local linear $p = 1$ and local quadratic $p = 2$; MSE-optimal CCT / Imbens–Kalyanaraman bandwidth selector; exact Calonico–Cattaneo–Titiunik 2014 robust bias-corrected inference with same-side nearest-neighbor variance estimation) and Cattaneo–Jansson–Ma (2020) `rdd_density_test` local polynomial CDF density manipulation test with $O(n \log n)$ U-statistic variance.

### Explicit Non-Goals & Tier Boundaries

- **No time-series forecasting / state-space / GARCH:** ARIMA, SARIMAX, VAR/SVAR/VECM, Kalman/ETS, and GARCH belong in `so-tsa` (Wave 3A independent sibling); `so-panel` and `so-tsa` are strictly independent siblings enforced by `tools/policy.toml`.
- **No ML-based causal learners (DML, Causal Forest, Meta-Learners):** Nuisance learners and orthogonal ML causal estimators belong in `so-learners` and `so-causal` (Wave 4).
- **Strict tier & dependency isolation:** Depends exclusively on `so-core`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`, `so-reg`, `rayon`, and `serde`. Zero direct `linearspan`, zero direct `libm`, zero `pyo3`, and `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

### Primary Types & Entry Points

| Module | Public Entry Points | Primary Result & Config Structs |
| :--- | :--- | :--- |
| `panel` | `FeOlsModel::{prepare, fit, fit_multi, fit_formula}`, `PreparedFeOls::{fit_outcome, fit_outcome_with_config, fit_outcomes}`, `RandomEffectsModel::fit`, `FirstDifferenceModel::fit`, `BetweenModel::fit`, `PooledOlsModel::fit`, `hausman_test`, `pesaran_cd_test`, `DynamicPanelGmm::fit` | `PreparedFeOls`, `FeOlsFit`, `FeOlsConfig`, `PanelVcovSpec`, `RandomEffectsFit`, `ReVarianceMethod`, `PanelLinearFit`, `DynamicPanelGmmFit`, `DynamicPanelMethod` |
| `iv` | `IvModel::{fit, fit_formula}` | `IvFit`, `IvConfig`, `IvEstimator`, `IvDiagnostics` |
| `systems` | `SurModel::fit`, `ThreeSlsModel::fit`, `FamaMacBeth::fit` | `SystemEquation`, `SurConfig`, `SurFit`, `ThreeSlsFit`, `EquationFit`, `FamaMacBethFit`, `FamaMacBethSeMethod` |
| `did` | `CallawaySantAnna::fit`, `SunAbraham::fit`, `BorusyakImputation::fit`, `EventStudy::fit`, `HonestDidSensitivity::compute` | `CallawaySantAnnaFit`, `AttGtCell`, `DidAggregationResult`, `SunAbrahamFit`, `BorusyakFit`, `EventStudyFit`, `HonestDidResult` |
| `synth` | `SyntheticControl::{fit, fit_with_covariates}`, `SyntheticDid::fit`, `AugmentedSynth::fit` | `SynthFit`, `SynthConfig`, `SdidFit`, `SdidConfig`, `SdidSeMethod`, `AugSynthFit`, `AugSynthConfig` |
| `rdd` | `RddModel::fit`, `rdd_density_test` | `RddFit`, `RddConfig`, `RddKernel`, `RddDensityTestResult` |

### Error Taxonomy (`so_core::SoError`)

- `SoError::NonFiniteInput` — Any `NaN`/`Inf` in outcomes, regressors, instruments, weights, covariates, cutoffs, or hyperparameters.
- `SoError::DimensionMismatch` — Row/column mismatches across `y`, `X`, `Z`, `fe_groups`, `entity_ids`, `time_ids`, `first_treat`, `weights`, `returns`, `factors`, or contrast vectors.
- `SoError::InvalidInput` — Identification violations ($l_2 < k_2$, underidentified dynamic GMM), duplicate `(entity, time)` observations, inconsistent unit-level `first_treat`, invalid bandwidth/cutoff/quantile/trim parameters, or invalid polynomial order.
- `SoError::InsufficientObservations` — Non-positive residual DOF after absorbing fixed effects, fewer than 2 clusters/entities/controls/pre-periods, or too few observations within RDD windows.
- `SoError::SingularMatrix` — All regressors collinear with absorbed FEs, zero-rank instrument projection, zero first-stage Fuzzy RDD jump, or zero-rank covariance difference in Hausman/Wald tests.

---

## 3. Mathematical & Numerical Invariants

1. **Exact FWL equivalence & shared-state preconditions for multi-way HDFE:** `FeOlsModel::fit` delegates directly to `FeOlsModel::prepare` + `PreparedFeOls::fit_outcome`. `PreparedFeOls` caches `HdfeResult`, demeaned $\tilde{X}$, weighted `ColPivQrSolver`, bread $(X^\top W M_D X)^+$, and nested-FE cluster DOF across outcomes $Y_1, \dots, Y_K$ (with `FeOlsModel::fit_multi` sharing one `CgScratch` pass via `HdfeResult::for_each_demeaned_slice` and streaming each demeaned outcome into the cached QR solver without $N \times K$ intermediate copies). Reuse enforces preconditions (P1)–(P5) explicitly: outcomes with `NaN`/`±Inf` are never sliced against stale $\tilde{X}$, `drop_singletons` and proportional weight support ($w_B = c w_A, c > 0$) are checked, and `hdfe_tol` obeys monotonicity (`tol_cached <= tol_query`). `FeOlsModel::fit_multi` supports common-sample listwise completeness under `MissingPolicy::Omit` by subsetting `(X, Y_1..Y_K, fe, weights, vcov)` *before* singleton pruning and demeaning.
2. **Exact nested-FE clustered DOF:** When clustering along dimensions that nest one or more absorbed fixed effects, `FeOlsModel` and `IvModel` deduct only non-nested absorbed FE degrees of freedom from cluster finite-sample adjustments (matching `fixest` / `reghdfe` / `linearmodels`).
3. **Deterministic parallel resampling:** Multiplier bootstrap (`CallawaySantAnna`), in-space placebo (`SyntheticControl`), and Placebo/Bootstrap/Jackknife SEs (`SyntheticDid`) use `SoRng::split_streams` over Rayon `into_par_iter()`, ensuring bit-reproducible inference independent of thread scheduling.
4. **Scale-invariant local polynomials in RDD:** All local polynomial design matrices operate in normalized coordinates $u_i = (R_i - c) / h$ and $v_i = (R_i - c) / b$, preserving $O(1)$ Gram conditioning across arbitrary bandwidth scales and yielding exact finite-sample CCT linear smoother weights.
5. **Strict zero-panic & zero-unsafe guarantee:** Enforced at compile time by `#![forbid(unsafe_code)]` and `#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, ...))]`.
6. **Composable `so-infer` HDFE contract (`PreparedFeOls::{estimate_outcome, estimate_outcome_all}`, `FeOlsModel::{estimate, estimate_formula}`):** Computes active signed unit contributions $c_{\mathcal{A},r}^{(j)} = (\tilde{X}_W(\tilde{X}_W^\top \tilde{X}_W)^{-1} e_j)_r \tilde{e}_{W,r}$ directly from `ColPivQrSolver::solve_x_xtx_inv_contrast` (avoiding normal-equation $\kappa^2$ squaring and remaining 0-ULP weight-scale invariant) and scatters them onto the root `Sample` via `rows.select_local_indices(&active_indices)` so zero-weight and cascading singleton rows receive exact `0.0` and are excluded from declared `Support`. Hard-rejects rank deficiency (`rank < n_features` -> `SoError::SingularMatrix`), supports zero-re-factorization multi-outcome SUR covariance reuse across `HC0`, `CR0`, and `DriscollKraay`, attaches `EvidenceReport` disclosures (`hdfe_projection_and_full_rank`, `hdfe_conditional_exogeneity`, `hdfe_asymptotic_incidental_parameter_regime`), and enforces an $O(n_{\mathcal{A}} p^2)$ dual leave-one-cluster-out `CR0` guard on both $\tilde{X}_W$ and nested-FE-only $\check{X}_W$ via `so_reg::check_design_cr0_estimability` to catch Conley–Taber single-treated-cluster TWFE designs without false positives.

Detailed derivations are documented in [panel-and-quasi-experiments.md](../../algorithms/domain/panel-and-quasi-experiments.md).

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::panel` behind the `panel` Cargo feature (included in `domain` and default `full`), with primary panel, IV, DiD, synthetic-control, and RDD types in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.panel` (`so.panel`), providing thin zero-copy NumPy and Arrow PyCapsule formula wrappers releasing the GIL around `so-panel` compute (`fit_fe_ols`, `fit_fe_ols_formula`, `fit_random_effects`, `fit_first_difference`, `fit_between`, `fit_pooled_ols`, `hausman_test`, `pesaran_cd_test`, `fit_dynamic_panel_gmm`, `fit_iv`, `fit_iv_formula`, `iv_c_statistic`, `iv_endogeneity_c_statistic`, `fit_sur`, `fit_three_sls`, `fit_fama_macbeth`, `fit_callaway_santanna`, `fit_sun_abraham`, `fit_borusyak_imputation`, `fit_event_study`, `honest_did_sensitivity`, `fit_synthetic_control`, `fit_synthetic_did`, `fit_augmented_synth`, `fit_rdd`, `rdd_density_test`).

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance Budget |
| :--- | :--- | :--- |
| HDFE Panel OLS / WLS & Clustered SE | R `fixest::feols`, Python `linearmodels.PanelOLS`, Stata `reghdfe` | $\le 10^{-10}$ on $\hat{\beta}$ & classical SE; $\le 10^{-8}$ on clustered/DK SE |
| Random Effects / Hausman / Pesaran CD | Python `linearmodels.RandomEffects`, Stata `xtreg, re sa`, R `plm::pcdtest` | $\le 10^{-10}$ on Swamy–Arora $\hat{\sigma}_u^2, \hat{\sigma}_\alpha^2, \hat{\beta}_{\text{RE}}$ |
| Dynamic Panel GMM | Stata `xtabond2`, R `plm::pgmm` | $\le 10^{-7}$ on 1-step/2-step $\hat{\theta}$, Windmeijer SE, Hansen $J$, AR(1)/AR(2) |
| IV (2SLS/LIML/Fuller/GMM/CUE + Diagnostics) | Python `linearmodels.iv`, Stata `ivreg2` | $\le 10^{-9}$ on 2SLS/LIML/Fuller & CD/KP/AR/Sargan/Wu–Hausman; $\le 10^{-6}$ on CUE |
| SUR / 3SLS / Fama–MacBeth + Shanken + GRS | Python `linearmodels.system`, R `systemfit`, Cochrane textbook GRS/Shanken | $\le 10^{-9}$ on SUR/3SLS/FM/GRS/Shanken |
| Staggered DiD & HonestDiD | R `did::att_gt`, `fixest::sunab`, `didimputation`, `HonestDiD` | $\le 10^{-8}$ on $\mathrm{ATT}(g,t)$, analytical SEs, BJS imputation, LP bounds |
| Synthetic Control / SDID / ASCM | R `Synth`, `synthdid`, `augsynth` | $\le 10^{-6}$ on simplex QP weights, $\hat{\tau}^{\text{sdid}}$, and ASCM weights |
| Sharp & Fuzzy RDD + CJM Density | R/Python `rdrobust`, `rddensity` | $\le 10^{-6}$ on CCT $\hat{\tau}, \hat{\tau}_{\text{bc}}, \widehat{\mathrm{SE}}_{\text{robust}}$ for fixed $(h, b)$ |
