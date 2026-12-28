# Crate Specification: `so-learners`

> **Tier:** Modeling Domain (`domain`)
> **Wave:** Wave 4 (Pure-Rust Nuisance Learners, Honest Random Forests, Generalized Random Forests & Histogram GBDT)
> **Status:** Shipped (`0.4.0`–`0.8.0`, backed by `ArborSum 0.3.0`)

---

## 1. Scope & Non-Goals

`so-learners` delivers 100% pure-Rust, zero-FFI machine learning and nuisance-estimation engines for StatOxide, built natively on Rayon parallelism and deterministic stream-splittable RNG (`so_core::SoRng`). It serves both as a standalone pure-Rust ML library and as the pluggable nuisance-learner backbone for Wave 4B orthogonal causal inference (`so-causal`) and optional Python callback bridging (`so-py`).

### In Scope

1. **Unified Nuisance & Learner Traits (`traits`)** — Object-safe `Send + Sync` contracts (`Predictor`, `ProbPredictor`, `RegressorFactory`, `ClassifierFactory`) with guaranteed probability clipping into $[10^{-12}, 1 - 10^{-12}]$, plus the declarative `LearnerSpec` enum (`RidgeCv`, `ElasticNetCv`, `PenalizedLogit`, `SplineGam`, `DecisionTree`, `RandomForest`, `HonestForest`, `HistGbdt`) with zero-boilerplate factory builders (`into_regressor`, `into_classifier`).
2. **Penalized Linear, Logistic & Spline-GAM Learners (`linear_learners`)** — `RidgeLearner` (SVD closed-form Ridge with analytic $O(np)$ GCV/LOOCV and exact weighted centering), `ElasticNetLearner` (fixed $\lambda$ and Rayon-parallel deterministic K-fold CV with `lambda_min`/`lambda_1se`, unweighted and weighted via `so_optim::solve_elastic_net_cd`), `PenalizedLogitLearner` (proximal Newton IRLS + weighted CD with stratified K-fold log-loss CV), and `SplineGamLearner` (Eilers–Marx P-spline GAM via `so_reg::GamModel` and natural cubic spline additive basis via `so_formula::NaturalSplineBasis`, resilient to binary/constant columns and supporting both regression and classification).
3. **Exact Fast CART Decision Trees (`tree`)** — `DecisionTreeRegressor` (`Mse`) and `DecisionTreeClassifier` (`Gini`, `Entropy`) delegating flat-tree storage and exact split search to `arborsum-core` / `arborsum-forest` `0.3.0`, preserving cancellation-free mean-shifted weighted variance reduction, deterministic feature subsampling, impurity-decrease feature importances, `apply_leaf_ids`, and Athey–Imbens honest leaf re-estimation with bottom-up empty-leaf pruning.
4. **Honest Random Forests & Bagging (`forest`)** — `RandomForestRegressor` and `RandomForestClassifier` backed by `arborsum-forest` `0.3.0` with independent `SoRng::split_streams` seeds for bit-identical reproducibility across thread counts. Supports both classic Breiman bootstrap bagging and Athey–Imbens (2016) honest without-replacement subsampling ($I_1$ structure / $I_2$ leaf estimation), out-of-bag predictions, feature importances, and exact normalized sparse observation weights `SparseForestWeights` ($\alpha_i(x)$).
5. **Generalized Random Forests (`grf`)** — Athey, Tibshirani & Wager (2019) orthogonal gradient-splitting forest engine delegating exact custom-split forest growth and sparse leaf membership to `arborsum-forest` `0.3.0`, while keeping `alpha_imbalance` child balance protection, honest bottom-up empty-leaf pruning, Robinson/IV/quantile estimating equations, and Bootstrap-of-Little-Bags (BLB) half-sample variance estimation in `so-learners`:
   - `GrfRegressionForest`: honest conditional-mean forest with BLB standard errors and `(1 - alpha)` CIs.
   - `GrfQuantileForest`: relabeled multi-quantile splitting and exact forest-weighted conditional CDF inversion `predict_quantiles(x, taus)` guaranteeing zero quantile crossing.
   - `GrfCausalForest`: flagship CATE estimator accepting either pre-orthogonalized $(\tilde{Y}, \tilde{W})$ or raw $(Y, W)$ with automatic cross-fitted nuisance orthogonalization (or custom `RegressorFactory` nuisances), solving the exact forest-weighted local Robinson estimating equation with BLB CIs and depth-weighted variable importances.
   - `GrfIvForest`: heterogeneous Local Average Treatment Effect (LATE) estimator under endogeneity using orthogonalized instrument gradients and local forest-weighted Wald ratios with BLB CIs.
6. **Histogram GBDT (`gbdt`)** — `HistGbdtRegressor` (`Squared`, `Huber { delta }`, `Quantile { tau }`) and `HistGbdtClassifier` (`LogLoss`) backed by the pure-Rust `arborsum-core` and `arborsum-gbdt` `0.3.0` native `f64` engine (leaf-wise histogram boosting, L1/L2-regularized Newton gain, histogram subtraction, monotone constraints, quantile leaf renewal in residual units with `reg_lambda` applied only to split selection). The `so-learners` adapter owns strict `f64` validation, scale- and shift-equivariant target normalization, unit-consistent hyperparameter mapping, deterministic holdout early stopping with a zero-tree baseline, normalized gain importances, and serde persistence through `.arbor` bytes.

### Explicit Non-Goals & Tier Boundaries

- **Zero C/C++ ML FFI:** Strictly pure Rust + Rayon; never wraps LightGBM, XGBoost, CatBoost, or C++ GRF libraries.
- **No causal identification / DML / PolicyTree orchestration:** DAG identification, DoubleML (PLR/PLIV/IRM/IIVM), DR-Learner, and PolicyTree belong in `so-causal` (Wave 4B), which consumes `so-learners` via `RegressorFactory`, `ClassifierFactory`, and `GrfCausalForest`.
- **Strict tier & dependency isolation:** Depends exclusively on `so-core`, `so-special`, `so-linalg`, `so-optim`, `so-formula`, `so-reg`, `arborsum-core`, `arborsum-forest`, `arborsum-gbdt` (`0.3.0`, isolated exclusively to `so-learners` by `tools/policy.toml`), `rayon`, and `serde`. Zero direct `linearspan`, zero `faer`, zero direct `libm`, zero `pyo3`, and `#![forbid(unsafe_code)]`.

---

## 2. Public Rust API Contract

### Primary Types & Entry Points

| Module | Public Entry Points | Primary Config & Result Structs |
| :--- | :--- | :--- |
| `traits` | `Predictor`, `ProbPredictor`, `RegressorFactory`, `ClassifierFactory`, `LearnerSpec::{into_regressor, into_classifier}` | `LearnerSpec` |
| `linear_learners` | `RidgeLearner::fit_model`, `ElasticNetLearner::fit_model`, `PenalizedLogitLearner::fit_model`, `SplineGamLearner::{fit_regressor, fit_classifier}` | `FittedRidge`, `FittedElasticNet`, `FittedPenalizedLogit`, `SplineBasisKind`, `FittedSplineGamRegressor`, `FittedSplineGamClassifier` |
| `tree` | `DecisionTreeRegressor::fit`, `DecisionTreeClassifier::fit` | `TreeConfig`, `TreeCriterion`, `TreeNode`, `DecisionTreeRegressorFactory`, `DecisionTreeClassifierFactory` |
| `forest` | `RandomForestRegressor::fit`, `RandomForestClassifier::fit` | `ForestConfig`, `SparseForestWeights`, `RandomForestRegressorFactory`, `RandomForestClassifierFactory` |
| `grf` | `GrfRegressionForest::fit`, `GrfQuantileForest::fit`, `GrfCausalForest::{fit, fit_orthogonalized, fit_with_nuisance}`, `GrfIvForest::{fit, fit_orthogonalized}` | `GrfConfig`, `GrfPrediction` |
| `gbdt` | `HistGbdtRegressor::fit`, `HistGbdtClassifier::fit` | `GbdtConfig`, `GbdtLoss`, `HistGbdtRegressorFactory`, `HistGbdtClassifierFactory` |

### Error Taxonomy (`so_core::SoError`)

- `SoError::NonFiniteInput` — Any `NaN`/`Inf` in `x`, `y`, `w`, `z`, observation weights, or continuous hyperparameters.
- `SoError::DimensionMismatch` — Row/column mismatches across `x`, `y`, `w`, `z`, `weights`, `monotone_constraints`, or query matrices at prediction time.
- `SoError::InvalidInput` — Negative or zero-sum weights, non-binary classification targets outside `[0, 1]`, out-of-range hyperparameters (`max_bins` outside `2..=255`, `sample_fraction > 0.5` with BLB grouping, invalid quantile levels, `alpha_imbalance` outside `[0, 0.45]`, invalid monotone constraint codes).
- `SoError::InsufficientObservations` — Empty datasets or fewer than 8 observations for GRF / fewer than 4 for honest forests.
- `SoError::SingularMatrix` — Zero variance in orthogonalized treatment `w_tilde` (`GrfCausalForest`) or zero first-stage covariance between `z_tilde` and `w_tilde` (`GrfIvForest`).
- `SoError::UnsupportedOperation` — Requesting `into_regressor` on a classification-only `LearnerSpec` or `into_classifier` on a continuous-only `LearnerSpec`.

---

## 3. Mathematical & Numerical Invariants

1. **Bit-reproducible Rayon ensembles:** All parallel tree builders (`RandomForest`, `Grf*Forest`) derive independent child PRNG streams via `SoRng::split_streams`, guaranteeing bit-identical predictions, OOB scores, forest weights, and BLB standard errors independent of `RAYON_NUM_THREADS`.
2. **Exact forest-weight equivalence:** For `RandomForestRegressor` and `GrfRegressionForest`, `forest_weights(x)` produces non-negative sparse weights summing to `1.0` per query such that $\sum_i \alpha_i(x) Y_i$ matches `predict(x)` to $< 10^{-12}$.
3. **Strict honesty without empty leaves:** When `honesty = true`, leaf estimates depend exclusively on the disjoint estimation half $I_2$; bottom-up empty-leaf pruning guarantees every reachable leaf contains at least one $I_2$ observation.
4. **Zero quantile crossing:** `GrfQuantileForest::predict_quantiles` inverts the exact forest-weighted empirical CDF in one sorted pass, guaranteeing $\hat{Q}_{\tau_1}(x) \le \hat{Q}_{\tau_2}(x)$ whenever $\tau_1 \le \tau_2$.
5. **GBDT scale equivariance & global monotonicity:** `HistGbdtRegressor` predictions satisfy $\hat y(c\,y) = c\,\hat y(y)$ to $\le 10^{-11}$ relative error for $c \in \{10^{-9}, 10^{9}\}$ and $\hat y(y + 10^{13}) = \hat y(y) + 10^{13}$ up to the binary64 spacing at $10^{13}$; monotone bound propagation enforces non-decreasing (`+1`) or non-increasing (`-1`) predictions across all boosting rounds and all four loss functions.
6. **Strict zero-panic & zero-unsafe guarantee:** Enforced at compile time by `#![forbid(unsafe_code)]` and `#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, ...))]`.

Detailed derivations are documented in [grf-and-hist-gbdt.md](../../algorithms/domain/grf-and-hist-gbdt.md).

---

## 4. Surface Exposure Contract

- **Rust umbrella (`statoxide`):** Re-exported as `statoxide::learners` behind the `learners` Cargo feature (included in `domain` and default `full`), with learner traits, `LearnerSpec`, linear/spline learners, CART, Honest RF, GRF forests, and Histogram GBDT types in `statoxide::prelude`.
- **Python facade (`so-py` / `py-statoxide`):** Shipped as `statoxide.learners` (`so.learners`), providing thin zero-copy NumPy wrappers releasing the GIL around `so-learners` compute (`fit_ridge_learner`, `fit_elastic_net_learner`, `fit_penalized_logit_learner`, `fit_spline_gam_regressor`/`classifier`, `fit_decision_tree_*`, `fit_random_forest_*`, `fit_grf_*_forest`, `fit_hist_gbdt_*`), alongside the Python `RegressorFactory`/`ClassifierFactory` callback bridge consumed by `statoxide.causal`.

---

## 5. Oracle Verification Plan

Following [Verification & Oracles](../../architecture/verification-and-oracles.md):

| Component | Reference Oracles | Tolerance / Validation Target |
| :--- | :--- | :--- |
| Penalized Linear / Logistic / Spline GAM | `scikit-learn` (`RidgeCV`, `ElasticNetCV`, `LogisticRegression`), R `glmnet` & `mgcv` | $\le 10^{-6}$ on fixed $\lambda$ Ridge/ElasticNet/Logit; out-of-sample $R^2$ / AUC parity |
| CART & Random Forest | `scikit-learn` (`DecisionTree*`, `RandomForest*`) | Exact split/leaf parity on deterministic trees; OOB & test $R^2$ / AUC parity |
| GRF Regression / Quantile / Causal / IV | R `grf` (`regression_forest`, `quantile_forest`, `causal_forest`, `instrumental_forest`) | CATE correlation $> 0.85$ vs truth & R `grf`, calibrated BLB 95% CI coverage, non-crossing quantiles |
| 256-Bin Histogram GBDT | `lightgbm`, `scikit-learn` (`HistGradientBoosting*`) | Matching test $R^2$ / AUC / pinball loss, exact monotone constraint satisfaction, scale/shift equivariance |
