# Crate Specification: `so-causal`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 4 (Causal Inference: `DoWhy` + `DoubleML` + `EconML`)
> **Status:** Shipped (`0.4.0`)

---

## 1. Scope & Non-Goals

`so-causal` delivers a pure-Rust causal inference library in 100% pure Rust + Rayon, unifying structural causal graph identification (`DoWhy`), simulation refutation & omitted-variable sensitivity analysis, classical observational estimators (Matching, IPW, AIPW, TMLE), Chernozhukov et al. (2018) Double/Debiased Machine Learning (`DoubleML`), heterogeneous CATE estimation (`EconML`), heterogeneity tests, and globally optimal doubly-robust policy trees (Athey & Wager 2021).

### In Scope

1. **Structural Causal Models & Complete Identification (`scm`)** — Acyclic Directed Mixed Graphs (`CausalGraph`) supporting directed causal edges ($u \to v$) with strict cycle enforcement and bidirected latent-confounder arcs ($u \leftrightarrow v$), simplified DOT/edge-list parsing (`from_dot`, `from_edges`), graph queries (`parents`, `children`, `ancestors`, `descendants`, `markov_blanket`, `c_components`, `mutilate_incoming`, `mutilate_outgoing`), exact $O(|V| + |E|)$ Bayes-Ball $d$-separation (`is_d_separated`) on full ADMGs, minimal Backdoor / Frontdoor / Instrumental Variable discovery, and the complete 7-line recursive Shpitser–Pearl (2006) `ID` algorithm (`identify_causal_effect`, `identify_joint_effect`) returning either a symbolic `ProbExpr` observational estimand or the exact obstructing hedge $(F, F')$.
2. **Refutation & Omitted Variable Sensitivity (`refutation`)** — Parallel deterministic DoWhy-style refuters (`placebo_treatment_refuter`, `random_common_cause_refuter`, `data_subset_refuter`, `bootstrap_refuter`, `dummy_outcome_refuter`), exact VanderWeele & Ding (2017) E-values (`e_value` across `RiskRatio`, `OddsRatio`, `HazardRatio`, and `Smd` scales), and exact Cinelli & Hazlett (2020) omitted variable bias sensitivity (`cinelli_hazlett_sensitivity`, $RV_q$, $RV_{q,\alpha}$, bias-adjusted estimates/SEs/t-stats, and Theorem 2 covariate benchmarking via `benchmark_confounder`).
3. **Classical Observational Estimators (`classical`)** — Pre/post-weighting covariate balance (`covariate_balance_smd`: SMD and variance ratios), Crump et al. (2009) variance-minimizing overlap trimming (`crump_overlap_mask`), nearest-$k$ Mahalanobis / Standardized Euclidean / Propensity matching (`MatchingEstimator`) with caliper, Abadie–Imbens (2011) regression bias adjustment, and Abadie–Imbens (2006) analytical SEs (ATE & ATT), Horvitz–Thompson and stabilized Hajek IPW (`IpwEstimator`), cross-fitted Doubly Robust AIPW (`AipwEstimator`), and van der Laan & Rubin (2006) Targeted Maximum Likelihood Estimation (`TmleEstimator`) with bounded outcome scaling, clever covariates, 1D Newton logistic fluctuation targeting, and exact EIF inference.
4. **Double/Debiased Machine Learning (`doubleml`)** — Unified `DmlConfig` supporting $K$-fold cross-fitting, $S$-repetition Chernozhukov et al. (2018) Eq. 3.10 median aggregation, and cluster-grouped cross-fitting with cluster-robust orthogonal score variance across all 6 canonical models:
   - `DmlPlr`: Partially Linear Regression (`PartiallingOut` and `IvType` scores, single and multi-treatment $D \in \mathbb{R}^{n \times p_d}$).
   - `DmlPliv`: Partially Linear Instrumental Variable regression.
   - `DmlIrm`: Interactive Regression Model for binary treatments (`Ate` and `Atte`).
   - `DmlIivm`: Interactive Instrumental Variable Model for binary $Z$ and binary $D$ (LATE).
   - `DmlDid` & `DmlDidCs`: Panel and Repeated Cross-Section DoubleML Difference-in-Differences (Sant'Anna & Zhao 2020).
   - `DmlSsm`: DoubleML Sample Selection under Missing-At-Random outcome selection (Bia, Huber & Lafférs 2023).
   - `multiplier_bootstrap`: Simultaneous Gaussian, Rademacher, and Mammen Wild multiplier bootstrap returning simultaneous critical values $c_{1 - \alpha}$, joint uniform confidence bands, and Romano–Wolf (2005) stepdown FWER-adjusted $p$-values.
5. **Heterogeneous Treatment Effects, Validation & Optimal Policy Learning (`econml`)** —
   - Parametric and nonparametric CATE estimators: `LinearDml` (HC1/HC3/Clustered pointwise CATE & ATE CIs), `SparseLinearDml` (high-dimensional `so_reg::DebiasedLasso` over orthogonalized interactions), `NonParamDml` (weighted Robinson R-loss), `CausalForestDml` (cross-fitted orthogonalization into `so_learners::GrfCausalForest` with BLB CIs), `DrLearner` (cross-fitted AIPW pseudo-outcomes with `Linear`, `Forest`, or `NonParam` final stage), and meta-learners (`SLearner`, `TLearner`, `XLearner`, `RLearner`).
   - CATE calibration & heterogeneity tests: `blp_test` (Best Linear Projection with HC3 SEs), `gates_test` (Sorted Group ATEs with top-vs-bottom contrast and omnibus $\chi^2_{K - 1}$ Wald test), and `uplift_qini_autoc` (exact Uplift curve, Qini AUC, and Yadlowsky et al. 2024 RATE/AUTOC with harmonic-rank EIF standard errors).
   - `PolicyTree`: Globally optimal depth-0/1/2/3 Athey–Wager (2021) Doubly-Robust Policy Tree solved via exact dynamic programming and branch-and-bound over binned thresholds with out-of-sample DR evaluation (`evaluate_policy`).

### Explicit Non-Goals & Tier Boundaries

- **Pluggable pure-Rust / external nuisance learners:** `so-causal` consumes learners strictly through the object-safe `so_learners::{RegressorFactory, ClassifierFactory}` traits (see [so-learners.md](so-learners.md)), enabling seamless Python callback bridging in `so-py` without coupling `so-causal` to PyO3.
- **No direct heavy dependencies:** Depends strictly on `so-core`, `so-linalg`, `so-dist`, `so-reg`, `so-learners`, `rayon`, `serde`, and `indexmap`. Zero direct `linearspan`, zero direct `libm`, zero `pyo3`, zero C/C++ FFI, and `#![forbid(unsafe_code)]`.
- **Independent domain sibling:** Mutually independent of sibling domain crates `so-survival` and `so-multivar` (enforced by `tools/policy.toml`).

---

## 2. Public Rust API Contract

| Module | Primary Public Entry Points | Config & Result Types |
| :--- | :--- | :--- |
| `scm` | `CausalGraph::{new, from_edges, from_dot, add_directed, add_bidirected, is_d_separated, is_valid_backdoor_set, find_backdoor_sets, find_frontdoor_sets, find_instrumental_variables, identify_causal_effect, identify_joint_effect}` | `ProbExpr`, `IdentificationMethod`, `IdentificationResult` |
| `refutation` | `placebo_treatment_refuter`, `random_common_cause_refuter`, `data_subset_refuter`, `bootstrap_refuter`, `dummy_outcome_refuter`, `e_value`, `cinelli_hazlett_sensitivity`, `benchmark_confounder_from_stats` | `RefutationResult`, `EValueScale`, `EValueResult`, `CinelliHazlettResult`, `BenchmarkConfounderResult` |
| `classical` | `covariate_balance_smd`, `crump_overlap_mask`, `MatchingEstimator::fit`, `IpwEstimator::fit`, `AipwEstimator::fit`, `TmleEstimator::fit` | `CausalEstimand`, `CovariateBalance`, `OverlapMask`, `MatchingMetric`, `MatchingConfig`, `MatchingResult`, `IpwConfig`, `AipwConfig`, `ClassicalCausalResult`, `TmleConfig`, `TmleResult` |
| `doubleml` | `DmlPlr::{fit, fit_single}`, `DmlPliv::fit`, `DmlIrm::fit`, `DmlIivm::fit`, `DmlDid::fit`, `DmlDidCs::fit`, `DmlSsm::fit`, `multiplier_bootstrap` | `DmlConfig`, `DmlResult`, `PlrScore`, `IrmScore`, `MultiplierBootMethod`, `MultiplierBootstrapResult` |
| `econml` | `LinearDml::fit`, `SparseLinearDml::fit`, `NonParamDml::fit`, `CausalForestDml::fit`, `DrLearner::fit`, `SLearner::fit`, `TLearner::fit`, `XLearner::fit`, `RLearner::fit`, `blp_test`, `gates_test`, `uplift_qini_autoc`, `PolicyTree::{fit, fit_with_max_thresholds}` | `CatePrediction`, `LinearDmlConfig`, `SparseLinearDmlConfig`, `NonParamDmlConfig`, `CausalForestDmlConfig`, `DrFinalKind`, `DrLearnerConfig`, `BlpTestResult`, `GatesTestResult`, `UpliftRateResult`, `PolicyNode`, `PolicyEvaluation` |

### Error Taxonomy (`so_core::SoError`)

- `SoError::InvalidInput` — Directed cycles or self-loops in `CausalGraph`, unknown node references, non-binary treatment/instrument/selection indicators, invalid `alpha`, `propensity_clip`, `n_folds < 2`, `n_rep == 0`, `max_depth > 3`, or infeasible Cinelli–Hazlett benchmark multipliers.
- `SoError::DimensionMismatch` — Row or column count mismatches across `y`, `t`/`d`, `z`, `s_selected`, `x_het`, `w_controls`, `clusters`, or test-time query matrices.
- `SoError::NonFiniteInput` — Any `NaN` or `Inf` in observations, covariates, scores, or scalar parameters.
- `SoError::InsufficientObservations` — Too few observations per treatment/instrument/time/selection cell, too few distinct clusters for cluster-grouped cross-fitting, or caliper dropping nearly all units.
- `SoError::SingularMatrix` — Vanishing orthogonal score Jacobian $\mathbb{E}[\psi_a] \approx 0$ (weak/zero first stage in PLIV/IIVM or zero residual treatment variance in PLR/LinearDml).
- `SoError::UnsupportedOperation` — Requesting analytical pointwise CIs (`effect_interval`) on `DrLearner` with an arbitrary `DrFinalKind::NonParam` learner, or requesting composable linear `so-infer` `Estimate`s with `DmlConfig::n_rep != 1`.

---

## 3. Mathematical & Numerical Invariants

1. **Soundness & completeness of Shpitser–Pearl `ID`:** Identifies every nonparametrically identifiable query (including Backdoor, Frontdoor, and Napkin graphs) and returns an explicit hedge obstruction $(F, F')$ on every non-identifiable ADMG (e.g., Bow-arc $X \to Y, X \leftrightarrow Y$).
2. **Strict cross-fitting & cluster separation:** All nuisance predictions $\hat{\eta}(W_i)$ used in DoubleML, AIPW, CV-TMLE, DR-Learner, and EconML orthogonalization are strictly out-of-fold; when `clusters` is supplied, entire clusters stay together inside a single fold.
3. **Propensity clipping & overflow-free targeting:** Every propensity score is clipped symmetrically to $[\text{clip}, 1 - \text{clip}]$, and TMLE targeting optimizes the overflow-free softplus quasi-binomial log-likelihood via safeguarded Newton-Raphson.
4. **Deterministic parallelism:** All Rayon-parallel refuters, cross-fitting folds, multiplier bootstrap replications, and PolicyTree root searches derive child PRNG streams via `SoRng::split_streams`, guaranteeing bit-identical outputs regardless of thread count.
5. **Global PolicyTree optimality:** `PolicyTree::fit` guarantees globally optimal DR value over the threshold grid (`in_sample_value(depth d+1) >= in_sample_value(depth d) >= max(0, always_treat_value)`).
6. **Composable `so-infer` DoubleML contract (`DmlPlr::{estimate, estimate_all}`, `DmlIrm::estimate`):** Emits signed unit contributions $c_i = -(n \hat{J})^{-1}\psi_i$ (`PartiallingOut`, asymmetric equilibrated-LU `IvType`, `Ate`, and `Atte` with exact $-\frac{D_i}{\hat{p}}\hat{\theta}_{\text{ATTE}}$ centering). When `rows` belongs to a clustered `Sample`, folds are automatically grouped by `rows.cluster_codes()` ($G_{\text{active}} \ge K$) and any explicit `DmlConfig::clusters` splitting a root cluster is rejected (`InvalidInput`), verified mechanically in $O(n)$ before attaching `EvidenceReport` checks (`dml_score_orthogonality_and_jacobian`, `dml_cluster_grouped_cross_fitting`, `dml_propensity_overlap`) and assumptions (`dml_conditional_unconfoundedness`, `dml_nuisance_convergence_rate`). Unclipped out-of-fold propensity violations (`[tau, 1-tau]` for `Ate`; `p_hat < tau` or `m_hat > 1-tau` for `Atte`) and insufficient per-fold treatment arms are rejected explicitly rather than silently clamped.

Detailed derivations are documented in [causal-identification-dml-econml.md](../../algorithms/domain/causal-identification-dml-econml.md).

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::causal` behind the `causal` Cargo feature (included in `domain` and default `full`), with `CausalGraph`, refuters, sensitivity bounds, classical estimators, DoubleML models (including `DmlApo`), EconML CATE learners, and `PolicyTree` in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.causal` (`so.causal`), providing zero-copy NumPy wrappers releasing the GIL around `so-causal` compute plus seamless Python `RegressorFactory`/`ClassifierFactory` callback bridging for scikit-learn and custom estimators (`CausalGraph`, refuters, `e_value`, `cinelli_hazlett_sensitivity`, `dml_sensitivity_bounds`, `fit_matching`/`ipw`/`aipw`/`tmle`, `fit_dml_*`, `multiplier_bootstrap`, `fit_linear_dml`/`sparse_linear_dml`/`nonparam_dml`/`causal_forest_dml`/`dr_learner`/`s_learner`/`t_learner`/`x_learner`/`r_learner`, `blp_test`/`gates_test`/`uplift_qini_autoc`, `fit_policy_tree`).

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance / Validation Target |
| :--- | :--- | :--- |
| ADMG $d$-Separation & `ID` | `DoWhy`, R `causaleffect` & `dagitty` | Exact parity on Backdoor, Frontdoor, M-bias, Napkin, Bow-arc, and graphical IVs |
| Sensitivity Analysis | R `sensemakr` & `EValue` | $\le 10^{-10}$ on E-values, $R^2_{Y \sim D \mid X}$, $RV_q$, $RV_{q,\alpha}$, bias-adjusted estimates & SEs |
| Matching / IPW / AIPW / TMLE | R `Matching`, `WeightIt`, `tmle` | Close finite-sample ATE/ATT & EIF SE parity across confounded DGPs |
| DoubleML (6 Models + Bootstrap) | Python `doubleml`, R `DoubleML` | Exact score/SE identity given identical folds/nuisances; calibrated 95% uniform band coverage |
| EconML CATE, RATE & PolicyTree | Python `econml`, R `grf` & `policytree` | Linear/GRF CATE parity, exact BLP/GATES/AUTOC parity, globally optimal PolicyTree value parity |
