//! Deterministic Random Forests backed by `arborsum-forest` (`SplitStrategy::Exact`,
//! native `f64`), supporting classic Breiman bootstrap bagging and Athey–Imbens (2016)
//! Honest Subsampling, exact out-of-bag (OOB) predictions, MDI feature importances,
//! and sparse normalized forest weights $\alpha_i(x)$.

use arborsum_core::{GradHessPrecision, ThreadPool, TreeEnsemble};
use arborsum_forest::{
    ClassificationCriterion, ForestFitOptions, HonestConfig, MAX_FOREST_DEPTH, MaxFeatures,
    RandomForestClassifier as ArborRfClassifier, RandomForestConfig as ArborRfConfig,
    RandomForestRegressor as ArborRfRegressor, SplitStrategy, SubsampleSpec,
};
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};
use so_linalg::{Mat, MatRef};

use crate::arbor::{
    ConditionedWeights, CsrLeafMembership, TargetConditioner, arbor_ensemble_serde, arbor_err,
    arbor_threads, condition_weights_pow2, feature_block, predict_ensemble_raw,
};
use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::tree::{TreeConfig, TreeCriterion};
use crate::utils::{clip_prob, validate_binary_targets, validate_predict_x, validate_xyw};

/// Sparse normalized forest observation weights $\alpha_i(x) \ge 0$, $\sum_i \alpha_i(x) = 1$,
/// returned by [`RandomForestRegressor::forest_weights`], [`RandomForestClassifier::forest_weights`],
/// and Generalized Random Forests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseForestWeights {
    /// Number of query rows.
    pub n_queries: usize,
    /// Number of training observations.
    pub n_train: usize,
    /// For each query row, sorted `(train_idx, alpha_i)` pairs with strictly positive weights.
    pub rows: Vec<Vec<(usize, f64)>>,
}

impl SparseForestWeights {
    /// Retrieve sparse `(train_idx, weight)` entries for query `query_idx`.
    #[must_use]
    pub fn row(&self, query_idx: usize) -> &[(usize, f64)] {
        &self.rows[query_idx]
    }

    /// Materialize sparse forest weights into a dense `n_queries x n_train` matrix.
    #[must_use]
    pub fn to_dense(&self) -> Mat<f64> {
        let mut mat = Mat::<f64>::zeros(self.n_queries, self.n_train);
        for (q, entries) in self.rows.iter().enumerate() {
            for &(train_idx, w) in entries {
                mat[(q, train_idx)] = w;
            }
        }
        mat
    }
}

/// Hyperparameter configuration for [`RandomForestRegressor`] and [`RandomForestClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForestConfig {
    /// Number of trees in the ensemble (default `200`).
    pub n_trees: usize,
    /// Maximum tree depth (default `16`).
    pub max_depth: usize,
    /// Minimum samples required to attempt splitting an internal node (default `2`).
    pub min_samples_split: usize,
    /// Minimum samples required per leaf (default `1` for Breiman RF, `5` for honest forests).
    pub min_samples_leaf: usize,
    /// Number of candidate features per split (`None` uses Breiman default: `max(1, p/3)` for
    /// regression and `max(1, floor(sqrt(p)))` for classification).
    pub max_features: Option<usize>,
    /// Subsample fraction in `(0, 1]` (default `1.0`: bootstrap with replacement when `honesty == false`;
    /// without-replacement subsampling when `< 1.0` or `honesty == true`).
    pub sample_fraction: f64,
    /// Enable Athey–Imbens (2016) honest subsampling: disjoint $I_1$ (structure) and $I_2$
    /// (leaf estimation) halves sampled without replacement (default `false`).
    pub honesty: bool,
    /// Fraction of each tree's subsample assigned to tree structure $I_1$ when `honesty == true`
    /// (default `0.5`).
    pub honesty_fraction: f64,
    /// Splitting impurity criterion (`Mse` for regression; `Gini` or `Entropy` for classification).
    pub criterion: TreeCriterion,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 200,
            max_depth: 16,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
            sample_fraction: 1.0,
            honesty: false,
            honesty_fraction: 0.5,
            criterion: TreeCriterion::Mse,
            seed: 42,
        }
    }
}

impl ForestConfig {
    /// Construct an Athey–Imbens (2016) Honest Subsampled Forest configuration with `n_trees` trees.
    #[must_use]
    pub fn honest(n_trees: usize) -> Self {
        Self {
            n_trees,
            max_depth: 12,
            min_samples_split: 10,
            min_samples_leaf: 5,
            max_features: None,
            sample_fraction: 0.5,
            honesty: true,
            honesty_fraction: 0.5,
            criterion: TreeCriterion::Mse,
            seed: 42,
        }
    }

    fn validate(&self, n_obs: usize, n_features: usize, for_classification: bool) -> SoResult<()> {
        if self.n_trees == 0 || u32::try_from(self.n_trees).is_err() {
            return Err(SoError::InvalidInput(format!(
                "ForestConfig::n_trees must lie in 1..={}, got {}",
                u32::MAX,
                self.n_trees
            )));
        }
        if !self.sample_fraction.is_finite()
            || self.sample_fraction <= 0.0
            || self.sample_fraction > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "ForestConfig::sample_fraction must lie in (0, 1], got {}",
                self.sample_fraction
            )));
        }
        if self.honesty
            && (!self.honesty_fraction.is_finite()
                || self.honesty_fraction <= 0.0
                || self.honesty_fraction >= 1.0)
        {
            return Err(SoError::InvalidInput(format!(
                "ForestConfig::honesty_fraction must lie strictly in (0, 1), got {}",
                self.honesty_fraction
            )));
        }
        if self.honesty && n_obs < 4 {
            return Err(SoError::InsufficientObservations {
                context: "honest RandomForest".to_owned(),
                required: 4,
                actual: n_obs,
            });
        }
        let tree_cfg = self.resolve_tree_config(n_features, for_classification);
        tree_cfg.validate(n_features, for_classification)
    }

    fn resolve_mtry(&self, n_features: usize, for_classification: bool) -> usize {
        let default_mtry = if for_classification {
            ((n_features as f64).sqrt().floor() as usize).clamp(1, n_features)
        } else if n_features >= 3 {
            (n_features / 3).max(1)
        } else {
            n_features
        };
        self.max_features.unwrap_or(default_mtry)
    }

    fn resolve_tree_config(&self, n_features: usize, for_classification: bool) -> TreeConfig {
        let criterion = if for_classification && matches!(self.criterion, TreeCriterion::Mse) {
            TreeCriterion::Gini
        } else {
            self.criterion
        };
        TreeConfig {
            criterion,
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            max_features: Some(self.resolve_mtry(n_features, for_classification)),
            min_impurity_decrease: 0.0,
            honest_split_fraction: None,
        }
    }

    fn build_arbor_config(
        &self,
        n_active: usize,
        n_features: usize,
        for_classification: bool,
        threads: usize,
    ) -> SoResult<(ArborRfConfig, bool)> {
        let n_trees = u32::try_from(self.n_trees).map_err(|_| {
            SoError::InvalidInput(format!(
                "ForestConfig::n_trees {} exceeds u32::MAX",
                self.n_trees
            ))
        })?;
        let max_depth = if self.max_depth > MAX_FOREST_DEPTH as usize {
            None
        } else {
            Some(self.max_depth as u32)
        };
        let mtry = self.resolve_mtry(n_features, for_classification);

        let (bootstrap, max_samples, oob_enabled, honesty) = if self.honesty {
            let sub_n =
                (((n_active as f64) * self.sample_fraction).round() as usize).clamp(4, n_active);
            let n1 = ((sub_n as f64) * self.honesty_fraction).round() as usize;
            let eff_frac = if n1 >= 1 && n1 < sub_n {
                self.honesty_fraction
            } else {
                (n1.clamp(1, sub_n - 1) as f64) / (sub_n as f64)
            };
            (
                false,
                Some(SubsampleSpec::Count(sub_n)),
                sub_n < n_active,
                Some(HonestConfig::new(eff_frac)),
            )
        } else if (self.sample_fraction - 1.0).abs() <= 1e-12 {
            (true, None, true, None)
        } else {
            let sub_n = (((n_active as f64) * self.sample_fraction).round() as usize)
                .clamp(2.min(n_active), n_active);
            (
                false,
                Some(SubsampleSpec::Count(sub_n)),
                sub_n < n_active,
                None,
            )
        };

        let mut cfg = ArborRfConfig::default()
            .with_n_trees(n_trees)
            .with_max_depth(max_depth)
            .with_min_samples_split(u32::try_from(self.min_samples_split).unwrap_or(u32::MAX))
            .with_min_samples_leaf(u32::try_from(self.min_samples_leaf).unwrap_or(u32::MAX))
            .with_max_features(Some(MaxFeatures::Count(mtry)))
            .with_bootstrap(bootstrap)
            .with_max_samples(max_samples)
            .with_oob_score(oob_enabled)
            .with_split_strategy(SplitStrategy::Exact)
            .with_grad_hess_precision(GradHessPrecision::F64)
            .with_honesty(honesty)
            .with_leaf_membership(true)
            .with_zero_gain_balanced_tiebreak(true)
            .with_threads(threads)
            .with_seed(self.seed)
            .with_deterministic(true);
        if for_classification {
            cfg = cfg.with_soft_binary_targets(true);
        }
        Ok((cfg, oob_enabled))
    }
}

/// Scatter active-row OOB predictions into a full length-`n` vector and evaluate dropped
/// zero-weight rows (out-of-bag for all trees) directly through `ensemble`.
fn assemble_full_oob<F>(
    context: &str,
    n: usize,
    x: MatRef<'_, f64>,
    ensemble: &TreeEnsemble,
    active_rows: Option<&[usize]>,
    active_oob: Vec<f64>,
    transform: F,
) -> SoResult<Vec<f64>>
where
    F: Fn(f64) -> f64,
{
    let Some(act) = active_rows else {
        return Ok(active_oob
            .into_iter()
            .map(|v| {
                if v.is_finite() {
                    transform(v)
                } else {
                    f64::NAN
                }
            })
            .collect());
    };
    let mut full = vec![f64::NAN; n];
    let mut is_active = vec![false; n];
    for (&orig, &val) in act.iter().zip(active_oob.iter()) {
        is_active[orig] = true;
        full[orig] = if val.is_finite() {
            transform(val)
        } else {
            f64::NAN
        };
    }
    let inactive_rows: Vec<usize> = (0..n).filter(|&i| !is_active[i]).collect();
    if !inactive_rows.is_empty() {
        let mut scratch = Vec::new();
        let block = feature_block(context, x, Some(&inactive_rows), &mut scratch)?;
        let mut raw = vec![0.0_f64; inactive_rows.len()];
        ensemble
            .predict_block_seq_into(block, false, &mut raw)
            .map_err(|e| arbor_err(context, e))?;
        for (&orig, &val) in inactive_rows.iter().zip(raw.iter()) {
            full[orig] = transform(val);
        }
    }
    Ok(full)
}

fn validate_rf_parts(
    context: &str,
    n_features: usize,
    n_train: usize,
    ensemble: &TreeEnsemble,
    leaf_membership: &CsrLeafMembership,
    oob_predictions: &[f64],
    feature_importances: &[f64],
) -> Result<(), String> {
    if ensemble.n_features() != n_features {
        return Err(format!(
            "{context}: ensemble.n_features() ({}) != n_features ({n_features})",
            ensemble.n_features()
        ));
    }
    leaf_membership.validate(ensemble)?;
    if leaf_membership.n_train_rows != n_train {
        return Err(format!(
            "{context}: leaf_membership.n_train_rows ({}) != n_train ({n_train})",
            leaf_membership.n_train_rows
        ));
    }
    if oob_predictions.len() != n_train {
        return Err(format!(
            "{context}: oob_predictions.len() ({}) != n_train ({n_train})",
            oob_predictions.len()
        ));
    }
    if feature_importances.len() != n_features {
        return Err(format!(
            "{context}: feature_importances.len() ({}) != n_features ({n_features})",
            feature_importances.len()
        ));
    }
    Ok(())
}

// ============================================================================
// 1. RandomForestRegressor
// ============================================================================

#[derive(Deserialize)]
struct RawRandomForestRegressor {
    n_features: usize,
    n_train: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    cond: TargetConditioner,
    leaf_membership: CsrLeafMembership,
    oob_predictions: Vec<f64>,
    feature_importances: Vec<f64>,
    config: ForestConfig,
}

/// Deterministic Random Forest Regressor backed by `arborsum-forest`, supporting bootstrap
/// bagging and Athey–Imbens (2016) honest subsampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawRandomForestRegressor")]
pub struct RandomForestRegressor {
    n_features: usize,
    n_train: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    cond: TargetConditioner,
    leaf_membership: CsrLeafMembership,
    oob_predictions: Vec<f64>,
    feature_importances: Vec<f64>,
    config: ForestConfig,
}

impl TryFrom<RawRandomForestRegressor> for RandomForestRegressor {
    type Error = String;

    fn try_from(raw: RawRandomForestRegressor) -> Result<Self, Self::Error> {
        validate_rf_parts(
            "RandomForestRegressor",
            raw.n_features,
            raw.n_train,
            &raw.ensemble,
            &raw.leaf_membership,
            &raw.oob_predictions,
            &raw.feature_importances,
        )?;
        Ok(Self {
            n_features: raw.n_features,
            n_train: raw.n_train,
            ensemble: raw.ensemble,
            cond: raw.cond,
            leaf_membership: raw.leaf_membership,
            oob_predictions: raw.oob_predictions,
            feature_importances: raw.feature_importances,
            config: raw.config,
        })
    }
}

impl RandomForestRegressor {
    /// Fit a Random Forest Regressor on `(x, y)` with optional observation `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or configuration.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &ForestConfig,
    ) -> SoResult<Self> {
        const CTX: &str = "RandomForestRegressor::fit";
        let (n, p) = validate_xyw(CTX, x, y, weights)?;
        let ConditionedWeights {
            w_exp: _,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        config.validate(n_active, p, false)?;

        let y_active_buf: Vec<f64>;
        let y_active: &[f64] = match active_rows.as_deref() {
            Some(rows) => {
                y_active_buf = rows.iter().map(|&i| y[i]).collect();
                &y_active_buf
            }
            None => y,
        };

        let (cond, is_const) = TargetConditioner::from_targets(y_active, active_w.as_deref());
        let y_cond_buf: Vec<f64>;
        let y_use: &[f64] = if is_const {
            y_cond_buf = vec![0.0_f64; n_active];
            &y_cond_buf
        } else if cond.is_identity() {
            y_active
        } else {
            y_cond_buf = y_active.iter().map(|&v| cond.normalize(v)).collect();
            &y_cond_buf
        };

        let threads = arbor_threads();
        let (rf_cfg, oob_enabled) = config.build_arbor_config(n_active, p, false, threads)?;
        let trainer = ArborRfRegressor::new(rf_cfg).map_err(|e| arbor_err(CTX, e))?;
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;

        let mut x_scratch = Vec::new();
        let block = feature_block(CTX, x, active_rows.as_deref(), &mut x_scratch)?;
        let mut opts = ForestFitOptions::new();
        if let Some(w) = active_w.as_deref() {
            opts = opts.with_sample_weight_f64(w);
        }

        let fitted = trainer
            .fit_block_f64_with_pool(block, y_use, opts, &pool)
            .map_err(|e| arbor_err(CTX, e))?;
        let feature_importances = fitted.feature_importances().to_vec();
        let active_oob = if oob_enabled {
            fitted
                .oob_predictions()
                .map_or_else(|| vec![f64::NAN; n_active], <[f64]>::to_vec)
        } else {
            vec![f64::NAN; n_active]
        };
        let raw_mem = fitted.leaf_membership().ok_or_else(|| {
            SoError::InvalidInput(format!("{CTX}: leaf membership unexpectedly absent"))
        })?;
        let leaf_membership =
            CsrLeafMembership::from_forest_membership(raw_mem, active_rows.as_deref(), n)?;
        let ensemble = fitted.into_ensemble();
        let oob_predictions = assemble_full_oob(
            CTX,
            n,
            x,
            &ensemble,
            active_rows.as_deref(),
            active_oob,
            |v| cond.denormalize(v),
        )?;

        Ok(Self {
            n_features: p,
            n_train: n,
            ensemble,
            cond,
            leaf_membership,
            oob_predictions,
            feature_importances,
            config: config.clone(),
        })
    }

    /// Predict continuous outcomes by averaging across all trees.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "RandomForestRegressor::predict";
        validate_predict_x(CTX, x, self.n_features)?;
        let mut preds = predict_ensemble_raw(CTX, &self.ensemble, x, false)?;
        if !self.cond.is_identity() {
            for p in &mut preds {
                *p = self.cond.denormalize(*p);
            }
        }
        Ok(preds)
    }

    /// Compute exact sparse normalized observation weights $\alpha_i(x)$ for every row of `x_query`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x_query: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        const CTX: &str = "RandomForestRegressor::forest_weights";
        validate_predict_x(CTX, x_query, self.n_features)?;
        self.leaf_membership
            .compute_sparse_weights(CTX, &self.ensemble, x_query)
    }

    /// Out-of-bag predictions aligned with the training observations (`NaN` if never OOB).
    #[must_use]
    pub fn oob_predictions(&self) -> &[f64] {
        &self.oob_predictions
    }

    /// Normalized mean impurity-decrease feature importances.
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Number of fitted trees in the forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Configuration used to train this forest.
    #[must_use]
    pub fn config(&self) -> &ForestConfig {
        &self.config
    }

    pub(crate) fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    pub(crate) fn cond(&self) -> TargetConditioner {
        self.cond
    }
}

impl Predictor for RandomForestRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

/// [`RegressorFactory`] wrapper for [`RandomForestRegressor`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RandomForestRegressorFactory {
    /// Forest configuration (`seed` is overridden per `fit(..., seed)` call).
    pub config: ForestConfig,
}

impl RandomForestRegressorFactory {
    /// Construct a Random Forest regressor factory.
    #[must_use]
    pub fn new(config: ForestConfig) -> Self {
        Self { config }
    }
}

impl RegressorFactory for RandomForestRegressorFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        let mut cfg = self.config.clone();
        cfg.seed = seed;
        cfg.criterion = TreeCriterion::Mse;
        Ok(Box::new(RandomForestRegressor::fit(x, y, weights, &cfg)?))
    }
}

// ============================================================================
// 2. RandomForestClassifier
// ============================================================================

#[derive(Deserialize)]
struct RawRandomForestClassifier {
    n_features: usize,
    n_train: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    leaf_membership: CsrLeafMembership,
    oob_predictions: Vec<f64>,
    feature_importances: Vec<f64>,
    config: ForestConfig,
}

/// Deterministic Random Forest Binary Classifier backed by `arborsum-forest`, supporting
/// bootstrap bagging and Athey–Imbens (2016) honest subsampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawRandomForestClassifier")]
pub struct RandomForestClassifier {
    n_features: usize,
    n_train: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    leaf_membership: CsrLeafMembership,
    oob_predictions: Vec<f64>,
    feature_importances: Vec<f64>,
    config: ForestConfig,
}

impl TryFrom<RawRandomForestClassifier> for RandomForestClassifier {
    type Error = String;

    fn try_from(raw: RawRandomForestClassifier) -> Result<Self, Self::Error> {
        validate_rf_parts(
            "RandomForestClassifier",
            raw.n_features,
            raw.n_train,
            &raw.ensemble,
            &raw.leaf_membership,
            &raw.oob_predictions,
            &raw.feature_importances,
        )?;
        Ok(Self {
            n_features: raw.n_features,
            n_train: raw.n_train,
            ensemble: raw.ensemble,
            leaf_membership: raw.leaf_membership,
            oob_predictions: raw.oob_predictions,
            feature_importances: raw.feature_importances,
            config: raw.config,
        })
    }
}

impl RandomForestClassifier {
    /// Fit a Random Forest binary classifier on `(x, y)` with `y` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, non-binary targets, weights, or configuration.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &ForestConfig,
    ) -> SoResult<Self> {
        const CTX: &str = "RandomForestClassifier::fit";
        let (n, p) = validate_xyw(CTX, x, y, weights)?;
        validate_binary_targets(CTX, y)?;
        let mut cls_cfg = config.clone();
        if matches!(cls_cfg.criterion, TreeCriterion::Mse) {
            cls_cfg.criterion = TreeCriterion::Gini;
        }
        let ConditionedWeights {
            w_exp: _,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        cls_cfg.validate(n_active, p, true)?;

        let y_active_buf: Vec<f64>;
        let y_active: &[f64] = match active_rows.as_deref() {
            Some(rows) => {
                y_active_buf = rows.iter().map(|&i| y[i]).collect();
                &y_active_buf
            }
            None => y,
        };

        let criterion = match cls_cfg.criterion {
            TreeCriterion::Gini => ClassificationCriterion::Gini,
            TreeCriterion::Entropy => ClassificationCriterion::EntropyLn,
            TreeCriterion::Mse => ClassificationCriterion::Gini,
        };

        let threads = arbor_threads();
        let (rf_cfg, oob_enabled) = cls_cfg.build_arbor_config(n_active, p, true, threads)?;
        let trainer = ArborRfClassifier::new(rf_cfg, criterion).map_err(|e| arbor_err(CTX, e))?;
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;

        let mut x_scratch = Vec::new();
        let block = feature_block(CTX, x, active_rows.as_deref(), &mut x_scratch)?;
        let mut opts = ForestFitOptions::new();
        if let Some(w) = active_w.as_deref() {
            opts = opts.with_sample_weight_f64(w);
        }

        let fitted = trainer
            .fit_block_f64_with_pool(block, y_active, opts, &pool)
            .map_err(|e| arbor_err(CTX, e))?;
        let feature_importances = fitted.feature_importances().to_vec();

        // Binary OOB decision function has row-major shape `[n_active, 2]` (`[p0, p1]`).
        let active_oob = if oob_enabled {
            match fitted.oob_decision_function() {
                Some(df) if df.len() == 2 * n_active => {
                    (0..n_active).map(|r| df[2 * r + 1]).collect()
                }
                _ => vec![f64::NAN; n_active],
            }
        } else {
            vec![f64::NAN; n_active]
        };

        let raw_mem = fitted.leaf_membership().ok_or_else(|| {
            SoError::InvalidInput(format!("{CTX}: leaf membership unexpectedly absent"))
        })?;
        let leaf_membership =
            CsrLeafMembership::from_forest_membership(raw_mem, active_rows.as_deref(), n)?;
        let ensemble = fitted.into_ensemble();
        let oob_predictions = assemble_full_oob(
            CTX,
            n,
            x,
            &ensemble,
            active_rows.as_deref(),
            active_oob,
            clip_prob,
        )?;

        Ok(Self {
            n_features: p,
            n_train: n,
            ensemble,
            leaf_membership,
            oob_predictions,
            feature_importances,
            config: cls_cfg,
        })
    }

    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "RandomForestClassifier::predict_proba";
        validate_predict_x(CTX, x, self.n_features)?;
        let raw = predict_ensemble_raw(CTX, &self.ensemble, x, false)?;
        Ok(raw.into_iter().map(clip_prob).collect())
    }

    /// Compute exact sparse normalized observation weights $\alpha_i(x)$ for every row of `x_query`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x_query: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        const CTX: &str = "RandomForestClassifier::forest_weights";
        validate_predict_x(CTX, x_query, self.n_features)?;
        self.leaf_membership
            .compute_sparse_weights(CTX, &self.ensemble, x_query)
    }

    /// Out-of-bag positive-class probability predictions aligned with training observations.
    #[must_use]
    pub fn oob_predictions(&self) -> &[f64] {
        &self.oob_predictions
    }

    /// Normalized mean impurity-decrease feature importances.
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Number of fitted trees in the forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Configuration used to train this forest.
    #[must_use]
    pub fn config(&self) -> &ForestConfig {
        &self.config
    }

    pub(crate) fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }
}

impl ProbPredictor for RandomForestClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

/// [`ClassifierFactory`] wrapper for [`RandomForestClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomForestClassifierFactory {
    /// Forest configuration (`seed` is overridden per `fit(..., seed)` call).
    pub config: ForestConfig,
}

impl RandomForestClassifierFactory {
    /// Construct a Random Forest classifier factory.
    #[must_use]
    pub fn new(config: ForestConfig) -> Self {
        Self { config }
    }
}

impl Default for RandomForestClassifierFactory {
    fn default() -> Self {
        Self {
            config: ForestConfig {
                criterion: TreeCriterion::Gini,
                ..ForestConfig::default()
            },
        }
    }
}

impl ClassifierFactory for RandomForestClassifierFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        let mut cfg = self.config.clone();
        cfg.seed = seed;
        if matches!(cfg.criterion, TreeCriterion::Mse) {
            cfg.criterion = TreeCriterion::Gini;
        }
        Ok(Box::new(RandomForestClassifier::fit(x, y, weights, &cfg)?))
    }
}
