# Crate Specification: `so-survival`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 5 (Survival & Reliability Analysis)
> **Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

`so-survival` provides pure-Rust survival, reliability, and competing-risks statistical computing in pure Rust with full mathematical parity to `lifelines`, R `survival`, R `flexsurv`, and R `cmprsk`.

### In Scope

1. **Non-Parametric Survival & Cumulative Hazard (`nonparametric`)** — `KaplanMeier` product-limit survival curve $\hat{S}(t)$ with exact Greenwood variance, complementary log-log (`KmCiMethod::LogLog`, default matching `lifelines` and R `survfit(conf.type = "log-log")`), linear (`Linear`), and log (`Log`) confidence intervals, step-function evaluation (`survival_at`, `left_survival_at`, `cumulative_density_at`), survival quantiles & Brookmeyer–Crowley median survival CIs (`median_survival`), Restricted Mean Survival Time `rmst(tau)` with exact Greenwood RMST variance, and structured `life_table()`; `NelsonAalen` cumulative hazard $\hat{H}(t)$ with Aalen variance, log-transformed CIs, and Breslow survival $\exp(-\hat{H}(t))$; and tie-adjusted `FlemingHarrington` matching R `survfit(type = "fh")`.
2. **$K$-Sample & Stratified Survival Comparison Tests (`tests_surv`)** — Unified `weighted_logrank_test` supporting `LogRank`, `WilcoxonBreslow` ($w_j = n_j$), `TaroneWare` ($w_j = \sqrt{n_j}$), `PetoPeto` ($w_j = \tilde{S}(t_j)$), and the general Fleming–Harrington $G^{\rho,\gamma}$ family ($w_j = \hat{S}(t_j^-)^\rho (1 - \hat{S}(t_j^-))^\gamma$) across $K \ge 2$ groups with optional stratification and exact hypergeometric covariance matrices, plus two-sample convenience wrapper `logrank_test`.
3. **Semi-Parametric Cox PH & Counting-Process Time-Varying Cox (`cox`)** — `CoxPhModel::{fit, fit_formula}` supporting `Efron` (default), `Breslow`, and `Exact` (Kalbfleisch–Prentice / Cox 1972 discrete conditional logistic partial likelihood via log-space elementary symmetric polynomial recursion) tie methods, stratification (`strata`), non-negative case weights, elastic-net $L_1$ / $L_2$ penalization via exact proximal Newton, classical inverse-information and Lin–Wei (1989) robust / cluster-robust sandwich SEs, per-stratum Breslow/Efron baseline cumulative hazards, global LR/Wald/Score tests, Harrell concordance, Martingale / Deviance / Score / unscaled & scaled Schoenfeld residuals, `predict_partial_hazard`, `predict_survival_function`, and Grambsch–Therneau (1994) `cox_zph_test` (`KaplanMeier`, `Rank`, `Identity`, `Log` transforms); plus Andersen–Gill counting-process `CoxTimeVarying::fit(x, start, stop, event, id_opt, config)` with entry/exit risk-set sweep and subject-clustered Lin–Wei SEs.
4. **Parametric AFT & Flexible Spline Survival Models (`aft`)** — `AftModel::{fit, fit_interval}` supporting right-, left-, and interval-censored lifetimes across all six parametric families (`Weibull`, `Exponential`, `LogNormal`, `LogLogistic`, Prentice 1974 smooth `GeneralizedGamma`, and `PiecewiseExponential { knots }`) with exact analytic gradients (`so-optim` L-BFGS/BFGS), observed Hessian SEs, AIC/BIC, and conditional `predict_median`, `predict_expectation`, and `predict_survival_function`; plus `RoystonParmarModel::fit` modeling cumulative log-hazard (`Hazard`), log-odds (`Odds`), or probit (`Normal`) via `so_formula::NaturalSplineBasis` with exact analytic spline first derivatives.
5. **Competing Risks (`competing_risks`)** — Non-parametric `AalenJohansen` Cumulative Incidence Function $\hat{F}_k(t)$ with cancellation-free multinomial variance and complementary log-log CIs; and `FineGrayModel::fit` implementing Fine & Gray (1999) proportional subdistribution hazard regression via $O(n p^2)$ factorized IPCW censoring-distribution weights and exact censoring-corrected sandwich variance.
6. **Survival Evaluation Metrics (`metrics`)** — $O(n \log n)$ Fenwick-tree tie-aware Harrell's `concordance_index` / `concordance_index_details`, $O(n \log n)$ Uno et al. (2011) IPCW `uno_c_index`, Graf et al. (1999) `ipcw_brier_score` and trapezoidal `integrated_brier_score`, and $O(n \log n)$ Hung–Chiang / Uno IPCW cumulative/dynamic `time_dependent_auc`.

### Explicit Non-Goals & Tier Boundaries

- **No ML-based survival learners (Survival Forests / Survival GBDT):** Tree/forest learners live in `so-learners`; orthogonal causal estimators live in `so-causal`; multivariate / SEM / copula models live in `so-multivar`.
- **Strict kernel-only dependency discipline:** `so-survival` depends exclusively on `so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`, and `serde`. Zero peer-domain dependencies, zero direct `linearspan`, zero direct `libm`, zero `pyo3`, and `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

### Primary Types & Entry Points

| Module | Public Entry Points | Primary Config & Result Types |
| :--- | :--- | :--- |
| `nonparametric` | `KaplanMeier::{fit, fit_with_ci}`, `NelsonAalen::fit`, `FlemingHarrington::fit` | `KaplanMeierFit`, `KmCiMethod`, `LifeTableRow`, `MedianSurvival`, `RmstResult`, `NelsonAalenFit`, `FlemingHarringtonFit` |
| `tests_surv` | `weighted_logrank_test`, `logrank_test` | `LogRankWeight`, `LogRankTestResult` |
| `cox` | `CoxPhModel::{fit, fit_formula}`, `cox_zph_test`, `CoxTimeVarying::fit` | `CoxConfig`, `TieMethod`, `ZphTransform`, `CoxPhFit`, `StratumBaseline`, `CoxZphResult`, `ZphCovariateRow`, `CoxTimeVaryingFit` |
| `aft` | `AftModel::{fit, fit_interval}`, `RoystonParmarModel::fit` | `AftFamily`, `AftConfig`, `AftFit`, `RoystonParmarScale`, `RoystonParmarConfig`, `RoystonParmarFit` |
| `competing_risks` | `AalenJohansen::fit`, `FineGrayModel::fit` | `AalenJohansenFit`, `FineGrayConfig`, `FineGrayFit` |
| `metrics` | `concordance_index`, `concordance_index_details`, `uno_c_index`, `ipcw_brier_score`, `integrated_brier_score`, `time_dependent_auc` | `ConcordanceResult` |

### Error Taxonomy (`so_core::SoError`)

- `SoError::NonFiniteInput` — Any `NaN`/`Inf` in durations, covariates, weights, scores, probabilities, knots, or hyperparameters.
- `SoError::DimensionMismatch` — Length or matrix-shape mismatches across `x`, `durations`, `events`, `event_types`, `groups`, `strata`, `clusters`, `weights`, `start`/`stop`, `lower`/`upper`, or `times`.
- `SoError::InvalidInput` — Negative durations (or non-positive durations for AFT / Royston–Parmar), invalid `alpha` outside `(0, 1)`, invalid `start >= stop` intervals, invalid censoring bounds `lower > upper`, `target_cause == 0` in competing risks, fewer than 2 groups in log-rank tests, non-increasing knots or IBS times, or `df == 0` in Royston–Parmar.
- `SoError::InsufficientObservations` — Empty datasets, zero uncensored events (or zero target-cause events), zero comparable pairs in $C$-index, or empty cases/controls in time-dependent AUC.
- `SoError::UnsupportedOperation` — Requesting `TieMethod::Exact` with non-uniform case weights, or requesting composable `so-infer` `Estimate`s with `TieMethod::Exact` or `penalizer > 0.0`.
- `SoError::SingularMatrix` / `SoError::NumericalInstability` — Zero-eigenvalue information matrices or overflow outside safe exponential bounds.

---

## 3. Mathematical & Numerical Invariants

1. **Exact non-parametric conservation laws:** Across competing causes $k = 1, \dots, K$, Aalen–Johansen CIFs satisfy $\sum_{k=1}^K \hat{F}_k(t) = 1 - \hat{S}_{\mathrm{KM}}(t)$ identically; for $K = 1$, Aalen–Johansen reduces identically to $1 - \hat{S}_{\mathrm{KM}}(t)$ with identical Greenwood variance and complementary log-log CIs.
2. **Overflow-free Cox partial likelihood & exact zero-sum residuals:** Covariates are internally centered at $\bar{x}$ and stratum linear predictors shifted by $\max \eta_i$; `TieMethod::Exact` uses log-space elementary symmetric polynomial mixture recursion guaranteeing PSD information matrices without underflow; Martingale and score residuals satisfy $\sum_i w_i M_i = 0$ and $\sum_i w_i R_i^{\mathrm{score}} = 0$ under both Breslow and Efron ties.
3. **Exact cross-family parametric equivalences:** `RoystonParmarModel` with `df = 1` reproduces `Weibull` (`Hazard`), `LogLogistic` (`Odds`), and `LogNormal` (`Normal`) AFT log-likelihoods and survival curves; `PiecewiseExponential` with empty knots reproduces `Exponential`; `GeneralizedGamma` (Prentice 1974) smoothly interpolates across $q = 0$ (`LogNormal`) and $q = 1$ (`Weibull`) without singularity.
4. **Exact single-cause Fine–Gray equivalence:** With zero competing events, `FineGrayModel` reproduces Breslow `CoxPhModel` coefficients, partial log-likelihood, and Lin–Wei robust sandwich SEs identically.
5. **Exact $O(n \log n)$ concordance parity:** Fenwick-tree Harrell's $C$-index matches $O(n^2)$ pair enumeration identically across arbitrary event-time and score ties, and uncensored `uno_c_index` matches Harrell's $C$-index identically.
6. **Zero-panic & zero-unsafe compile-time contract:** Enforced via `#![forbid(unsafe_code)]` and workspace strict clippy denials.
7. **Composable `so-infer` Cox contract (`CoxPhModel::{estimate, estimate_all, estimate_formula}`, `CoxTimeVarying::{estimate, estimate_all}`):** Emits log-hazard-ratio `Estimate`s with exact $O(np)$ Breslow or Efron Lin–Wei score residuals ($\sum_i w_i R_i^{\mathrm{score}} \equiv 0$) solved via null-equilibrated Cholesky (`c_i = I(beta_hat)^{-1} U_i`, never Moore–Penrose pseudoinverse) and power-of-two weight normalization for 0-ULP weight-scale invariance. `CoxTimeVarying` maps episodes to unique subjects via `Rows::map_unit_ids_to_local`, rejects within-subject overlapping positive-weight intervals (`InvalidInput`), and aggregates weighted episode scores per subject via `NeumaierSum` so `HC0` matches subject-clustered Andersen–Gill SEs and `CR0` supports higher-level clinic/center clustering. Hard-rejects `TieMethod::Exact` and `penalizer > 0.0` (`UnsupportedOperation`), non-convergence (`ConvergenceFailure`), collinearity (`SingularMatrix`), and partial/monotone separation (`NumericalInstability`), while attaching LOCO `CR0` event-risk restrictions lazily and emitting `EvidenceReport` disclosures (`cox_partial_likelihood_convergence_and_curvature`, `cox_counting_process_non_overlapping_episodes`, `cox_independent_censoring`, `cox_lin_wei_target_interpretation`).

Detailed derivations are documented in [survival-cox-aft-competing-risks.md](../../algorithms/domain/survival-cox-aft-competing-risks.md).

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::survival` behind the `survival` Cargo feature (included in `domain` and default `full`), with nonparametric curves, log-rank/trend tests, Cox PH/time-varying, AFT/Royston–Parmar, competing risks, and concordance/Brier/AUC metrics in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.survival` (`so.survival`), providing thin zero-copy NumPy and Arrow PyCapsule formula wrappers releasing the GIL around `so-survival` compute (`kaplan_meier`, `nelson_aalen`, `fleming_harrington`, `logrank_test`, `logrank_trend_test`, `fit_cox_ph`, `fit_cox_ph_formula`, `fit_cox_time_varying`, `cox_zph_test`, `fit_aft`, `fit_royston_parmar`, `aalen_johansen`, `fit_fine_gray`, `concordance_index`, `concordance_index_details`, `uno_c_index`, `ipcw_brier_score`, `integrated_brier_score`, `time_dependent_auc`).

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance Budget |
| :--- | :--- | :--- |
| Kaplan–Meier, Greenwood CI, RMST, Nelson–Aalen, FH | R `survival::survfit`, `survRM2`, Python `lifelines` | $\le 10^{-11}$ on $\hat{S}(t)$, Greenwood variance, log-log CI, RMST, $\hat{H}(t)$ |
| Weighted & Stratified Log-Rank Tests | R `survival::survdiff`, Python `lifelines.statistics` | $\le 10^{-10}$ on $\chi^2$ statistic, $O_g, E_g$, and p-value |
| Cox PH (Efron/Breslow/Exact, Strata, Lin–Wei, `cox.zph`) & Andersen–Gill | R `survival::coxph` / `cox.zph`, Python `lifelines.CoxPHFitter` | $\le 10^{-9}$ on $\hat{\beta}$, partial LL, naive/robust SEs, residuals, and `cox.zph` |
| Parametric AFT (All 6 Families) & Royston–Parmar | R `survival::survreg`, R `flexsurv::flexsurvreg` / `flexsurvspline`, `lifelines` | $\le 10^{-6}$ on MLE parameters, log-likelihood, and survival predictions |
| Aalen–Johansen CIF & Fine–Gray Subdistribution Hazard | R `cmprsk::cuminc` / `cmprsk::crr`, R `survival::finegray`, `lifelines` | $\le 10^{-10}$ on AJ CIF/variance; $\le 10^{-7}$ on Fine–Gray $\hat{\beta}$ and sandwich SEs |
| Harrell $C$, Uno $C$, IPCW Brier/IBS, Time-Dependent AUC | Python `lifelines`, `scikit-survival`, R `survival::concordance`, `timeROC` | $\le 10^{-11}$ on exact $C$-index, IPCW Brier/IBS, and time-dependent AUC |
