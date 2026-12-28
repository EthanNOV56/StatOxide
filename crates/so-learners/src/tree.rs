//! Exact CART decision trees for regression and binary classification backed by
//! `arborsum-forest` (`SplitStrategy::Exact`, native `f64`), with Athey–Imbens honest
//! leaf estimation, bottom-up empty-leaf pruning, and inspection projection via [`TreeNode`].

use arborsum_core::{FlatTree, GradHessPrecision, ThreadPool, TreeEnsemble};
use arborsum_forest::{
    CartClassifier as ArborCartClassifier, CartConfig as ArborCartConfig,
    CartRegressor as ArborCartRegressor, ClassificationCriterion, ForestFitOptions, HonestConfig,
    MAX_FOREST_DEPTH, MaxFeatures, SplitStrategy,
};
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_non_negative};
use so_linalg::{MatRef, scale_by_pow2_exp};

use crate::arbor::{
    ConditionedWeights, TargetConditioner, arbor_ensemble_serde, arbor_err, arbor_threads,
    condition_weights_pow2, feature_block, predict_ensemble_raw, scale_nonneg_pow2,
};
use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{clip_prob, validate_binary_targets, validate_predict_x, validate_xyw};

/// Splitting impurity criterion for CART decision trees and random forests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeCriterion {
    /// Mean squared error (exact weighted variance reduction; regression only).
    #[default]
    Mse,
    /// Binary Gini impurity $2 p (1 - p)$ (classification only).
    Gini,
    /// Binary Shannon entropy $-p \ln p - (1 - p) \ln(1 - p)$ (classification only).
    Entropy,
}

/// Hyperparameter configuration for [`DecisionTreeRegressor`] and [`DecisionTreeClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeConfig {
    /// Impurity criterion (`Mse` for regression; `Gini` or `Entropy` for classification).
    pub criterion: TreeCriterion,
    /// Maximum tree depth (`0` produces a single root leaf; default `12`).
    pub max_depth: usize,
    /// Minimum observations required to attempt splitting an internal node (default `2`).
    pub min_samples_split: usize,
    /// Minimum observations required in each child leaf (default `1`).
    pub min_samples_leaf: usize,
    /// Optional number of candidate features sampled uniformly without replacement per split
    /// (`None` scans all features).
    pub max_features: Option<usize>,
    /// Minimum normalized impurity decrease required to accept a split (default `0.0`).
    pub min_impurity_decrease: f64,
    /// Optional Athey–Imbens honest split fraction $h \in (0, 1)$ allocating fraction $h$ of
    /// observations to tree structure $I_1$ and $(1 - h)$ to disjoint leaf estimation $I_2$.
    pub honest_split_fraction: Option<f64>,
}

impl Default for TreeConfig {
    fn default() -> Self {
        Self {
            criterion: TreeCriterion::Mse,
            max_depth: 12,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
            min_impurity_decrease: 0.0,
            honest_split_fraction: None,
        }
    }
}

impl TreeConfig {
    /// Validate hyperparameters against feature count `n_features` and task type.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on out-of-range hyperparameters or criterion mismatch.
    pub fn validate(&self, n_features: usize, for_classification: bool) -> SoResult<()> {
        if for_classification && matches!(self.criterion, TreeCriterion::Mse) {
            return Err(SoError::InvalidInput(
                "DecisionTreeClassifier requires TreeCriterion::Gini or Entropy, got Mse"
                    .to_owned(),
            ));
        }
        if !for_classification && !matches!(self.criterion, TreeCriterion::Mse) {
            return Err(SoError::InvalidInput(
                "DecisionTreeRegressor requires TreeCriterion::Mse".to_owned(),
            ));
        }
        if self.min_samples_split < 2 {
            return Err(SoError::InvalidInput(format!(
                "TreeConfig::min_samples_split must be >= 2, got {}",
                self.min_samples_split
            )));
        }
        if self.min_samples_leaf == 0 {
            return Err(SoError::InvalidInput(
                "TreeConfig::min_samples_leaf must be >= 1".to_owned(),
            ));
        }
        if let Some(mf) = self.max_features
            && (mf == 0 || mf > n_features)
        {
            return Err(SoError::InvalidInput(format!(
                "TreeConfig::max_features must lie in 1..={n_features}, got {mf}"
            )));
        }
        validate_non_negative(
            "TreeConfig::min_impurity_decrease",
            self.min_impurity_decrease,
        )?;
        if let Some(h) = self.honest_split_fraction
            && (!h.is_finite() || h <= 0.0 || h >= 1.0)
        {
            return Err(SoError::InvalidInput(format!(
                "TreeConfig::honest_split_fraction must lie strictly in (0, 1), got {h}"
            )));
        }
        Ok(())
    }
}

/// Inspection projection of a flat decision-tree node stored contiguously in `Vec<TreeNode>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TreeNode {
    /// Feature index for an internal split, or `None` for a terminal leaf.
    pub feature: Option<usize>,
    /// Split threshold: observations with `x[i, feature] <= threshold` route left.
    pub threshold: f64,
    /// Left child index in `nodes` (`0` for leaves).
    pub left: usize,
    /// Right child index in `nodes` (`0` for leaves).
    pub right: usize,
    /// Leaf prediction value (weighted mean response or positive-class probability).
    pub value: f64,
    /// Node impurity recorded during structure fitting.
    pub impurity: f64,
    /// Total observation weight inside this node.
    pub n_weighted: f64,
    /// Unweighted observation count inside this node.
    pub n_samples: usize,
}

impl TreeNode {
    /// Return `true` if this node is a terminal leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.feature.is_none()
    }
}

/// Build an `arborsum_forest::CartConfig` matching `config` for `SplitStrategy::Exact`.
fn build_arbor_cart_config(
    config: &TreeConfig,
    n_active: usize,
    min_impurity_decrease: f64,
    for_classification: bool,
    threads: usize,
    seed: u64,
) -> ArborCartConfig {
    let max_depth = if config.max_depth > MAX_FOREST_DEPTH as usize {
        None
    } else {
        Some(config.max_depth as u32)
    };
    let honesty = config.honest_split_fraction.and_then(|frac| {
        if n_active < 2 {
            None
        } else {
            let n1 = ((n_active as f64) * frac).round() as usize;
            let eff_frac = if n1 >= 1 && n1 < n_active {
                frac
            } else {
                (n1.clamp(1, n_active - 1) as f64) / (n_active as f64)
            };
            Some(HonestConfig::new(eff_frac))
        }
    });
    let mut cfg = ArborCartConfig::default()
        .with_split_strategy(SplitStrategy::Exact)
        .with_grad_hess_precision(GradHessPrecision::F64)
        .with_max_depth(max_depth)
        .with_min_samples_split(u32::try_from(config.min_samples_split).unwrap_or(u32::MAX))
        .with_min_samples_leaf(u32::try_from(config.min_samples_leaf).unwrap_or(u32::MAX))
        .with_max_features(
            config
                .max_features
                .map_or(MaxFeatures::All, MaxFeatures::Count),
        )
        .with_min_impurity_decrease(min_impurity_decrease)
        .with_honesty(honesty)
        .with_zero_gain_balanced_tiebreak(true)
        .with_threads(threads)
        .with_seed(seed)
        .with_deterministic(true);
    if for_classification {
        cfg = cfg.with_soft_binary_targets(true);
    }
    cfg
}

/// Project an `arborsum_core::FlatTree` + its node impurities into public [`TreeNode`] entries.
fn project_flat_tree_nodes(
    tree: &FlatTree,
    impurities: &[f64],
    cond: TargetConditioner,
    w_exp: i32,
) -> Vec<TreeNode> {
    let raw_nodes = tree.nodes();
    let stats = tree.stats();
    let mut out = Vec::with_capacity(raw_nodes.len());
    for (idx, raw) in raw_nodes.iter().enumerate() {
        let stat = stats.and_then(|s| s.get(idx));
        let imp = impurities.get(idx).copied().unwrap_or(0.0);
        let n_weighted = stat.map_or(0.0, |s| scale_by_pow2_exp(s.sum_hess, -w_exp));
        let n_samples = stat.map_or(0, |s| s.sample_count as usize);
        let scaled_imp = if cond.y_exp == 0 {
            imp
        } else {
            scale_by_pow2_exp(imp, -2_i32.saturating_mul(cond.y_exp))
        };
        if raw.is_leaf() {
            out.push(TreeNode {
                feature: None,
                threshold: 0.0,
                left: 0,
                right: 0,
                value: cond.denormalize(raw.leaf_value()),
                impurity: scaled_imp,
                n_weighted,
                n_samples,
            });
        } else {
            let base_val = stat.map_or(0.0, |s| cond.denormalize(s.base_value));
            out.push(TreeNode {
                feature: Some(raw.feature as usize),
                threshold: raw.threshold(),
                left: raw.left_child as usize,
                right: raw.right_child() as usize,
                value: base_val,
                impurity: scaled_imp,
                n_weighted,
                n_samples,
            });
        }
    }
    out
}

/// Borrow the unique [`FlatTree`] stored in a single-tree CART ensemble.
fn single_flat_tree<'a>(context: &str, ensemble: &'a TreeEnsemble) -> SoResult<&'a FlatTree> {
    let trees = ensemble.flat_trees().ok_or_else(|| {
        SoError::InvalidInput(format!(
            "{context}: tree ensemble is not backed by flat trees"
        ))
    })?;
    trees
        .first()
        .ok_or_else(|| SoError::InvalidInput(format!("{context}: tree ensemble contains no trees")))
}

/// Route rows of `x` through the single-tree `ensemble`, mapping dense `leaf_id` into node
/// indices of `nodes()` via `FlatTree::leaf_node_indices()`.
fn apply_leaf_ids_impl(
    context: &str,
    ensemble: &TreeEnsemble,
    x: MatRef<'_, f64>,
) -> SoResult<Vec<usize>> {
    let n = x.nrows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let tree = single_flat_tree(context, ensemble)?;
    let leaf_to_node = tree.leaf_node_indices();
    let mut scratch = Vec::new();
    let block = feature_block(context, x, None, &mut scratch)?;
    let mut out = vec![0usize; n];
    tree.visit_leaf_block_seq(block, |r, lid| {
        out[r] = leaf_to_node[lid as usize] as usize;
    })
    .map_err(|e| arbor_err(context, e))?;
    Ok(out)
}

fn validate_single_tree_parts(
    context: &str,
    n_features: usize,
    ensemble: &TreeEnsemble,
    nodes: &[TreeNode],
    feature_importances: &[f64],
) -> Result<(), String> {
    if ensemble.num_trees() != 1 {
        return Err(format!(
            "{context}: expected 1 tree in ensemble, got {}",
            ensemble.num_trees()
        ));
    }
    if ensemble.n_features() != n_features {
        return Err(format!(
            "{context}: ensemble.n_features() ({}) != n_features ({n_features})",
            ensemble.n_features()
        ));
    }
    let flat_trees = ensemble
        .flat_trees()
        .ok_or_else(|| format!("{context}: tree ensemble is not backed by flat trees"))?;
    if flat_trees.len() != 1 {
        return Err(format!(
            "{context}: expected 1 flat tree in ensemble, got {}",
            flat_trees.len()
        ));
    }
    if nodes.len() != flat_trees[0].num_nodes() {
        return Err(format!(
            "{context}: nodes.len() ({}) != FlatTree::num_nodes() ({})",
            nodes.len(),
            flat_trees[0].num_nodes()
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
// 1. DecisionTreeRegressor
// ============================================================================

#[derive(Deserialize)]
struct RawDecisionTreeRegressor {
    n_features: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    cond: TargetConditioner,
    nodes: Vec<TreeNode>,
    feature_importances: Vec<f64>,
    config: TreeConfig,
}

/// Exact weighted CART regression tree backed by `arborsum-forest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawDecisionTreeRegressor")]
pub struct DecisionTreeRegressor {
    n_features: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    cond: TargetConditioner,
    nodes: Vec<TreeNode>,
    feature_importances: Vec<f64>,
    config: TreeConfig,
}

impl TryFrom<RawDecisionTreeRegressor> for DecisionTreeRegressor {
    type Error = String;

    fn try_from(raw: RawDecisionTreeRegressor) -> Result<Self, Self::Error> {
        validate_single_tree_parts(
            "DecisionTreeRegressor",
            raw.n_features,
            &raw.ensemble,
            &raw.nodes,
            &raw.feature_importances,
        )?;
        Ok(Self {
            n_features: raw.n_features,
            ensemble: raw.ensemble,
            cond: raw.cond,
            nodes: raw.nodes,
            feature_importances: raw.feature_importances,
            config: raw.config,
        })
    }
}

impl DecisionTreeRegressor {
    /// Fit a CART regression tree on `(x, y)` with optional observation `weights` and `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or hyperparameters.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &TreeConfig,
        seed: u64,
    ) -> SoResult<Self> {
        const CTX: &str = "DecisionTreeRegressor::fit";
        let (n, p) = validate_xyw(CTX, x, y, weights)?;
        config.validate(p, false)?;

        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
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

        let min_imp = scale_nonneg_pow2(config.min_impurity_decrease, cond.y_exp.saturating_mul(2));
        let threads = arbor_threads();
        let cart_cfg = build_arbor_cart_config(config, n_active, min_imp, false, threads, seed);
        let trainer = ArborCartRegressor::new(cart_cfg).map_err(|e| arbor_err(CTX, e))?;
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
        let impurities = fitted
            .tree_node_impurities(0)
            .map_err(|e| arbor_err(CTX, e))?
            .to_vec();
        let ensemble = fitted.into_ensemble();
        let tree = single_flat_tree(CTX, &ensemble)?;
        let nodes = project_flat_tree_nodes(tree, &impurities, cond, w_exp);

        Ok(Self {
            n_features: p,
            ensemble,
            cond,
            nodes,
            feature_importances,
            config: config.clone(),
        })
    }

    /// Return the terminal leaf node index in [`Self::nodes`] reached by each row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn apply_leaf_ids(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        validate_predict_x("DecisionTreeRegressor::apply_leaf_ids", x, self.n_features)?;
        apply_leaf_ids_impl("DecisionTreeRegressor::apply_leaf_ids", &self.ensemble, x)
    }

    /// Predict continuous outcomes for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "DecisionTreeRegressor::predict";
        validate_predict_x(CTX, x, self.n_features)?;
        let mut preds = predict_ensemble_raw(CTX, &self.ensemble, x, false)?;
        if !self.cond.is_identity() {
            for p in &mut preds {
                *p = self.cond.denormalize(*p);
            }
        }
        Ok(preds)
    }

    /// Normalized impurity-decrease feature importances (summing to `1.0` when at least one split occurs).
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Immutable slice of flat tree nodes.
    #[must_use]
    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    /// Maximum depth reached by the fitted tree.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.ensemble
            .flat_trees()
            .and_then(|trees| trees.first())
            .map_or(0, |tree| tree.max_depth() as usize)
    }

    /// Number of reachable terminal leaves in the fitted tree.
    #[must_use]
    pub fn n_leaves(&self) -> usize {
        self.ensemble
            .flat_trees()
            .and_then(|trees| trees.first())
            .map_or(0, |tree| tree.num_leaves() as usize)
    }

    /// Hyperparameter configuration used to fit this tree.
    #[must_use]
    pub fn config(&self) -> &TreeConfig {
        &self.config
    }
}

impl Predictor for DecisionTreeRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

/// [`RegressorFactory`] wrapper for [`DecisionTreeRegressor`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DecisionTreeRegressorFactory {
    /// Tree hyperparameters.
    pub config: TreeConfig,
}

impl DecisionTreeRegressorFactory {
    /// Construct a regression tree factory with `config`.
    #[must_use]
    pub fn new(config: TreeConfig) -> Self {
        Self { config }
    }
}

impl RegressorFactory for DecisionTreeRegressorFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        Ok(Box::new(DecisionTreeRegressor::fit(
            x,
            y,
            weights,
            &self.config,
            seed,
        )?))
    }
}

// ============================================================================
// 2. DecisionTreeClassifier
// ============================================================================

#[derive(Deserialize)]
struct RawDecisionTreeClassifier {
    n_features: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    nodes: Vec<TreeNode>,
    feature_importances: Vec<f64>,
    config: TreeConfig,
}

/// Exact weighted CART binary classification tree (`Gini` or `Entropy`) backed by `arborsum-forest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawDecisionTreeClassifier")]
pub struct DecisionTreeClassifier {
    n_features: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    nodes: Vec<TreeNode>,
    feature_importances: Vec<f64>,
    config: TreeConfig,
}

impl TryFrom<RawDecisionTreeClassifier> for DecisionTreeClassifier {
    type Error = String;

    fn try_from(raw: RawDecisionTreeClassifier) -> Result<Self, Self::Error> {
        validate_single_tree_parts(
            "DecisionTreeClassifier",
            raw.n_features,
            &raw.ensemble,
            &raw.nodes,
            &raw.feature_importances,
        )?;
        Ok(Self {
            n_features: raw.n_features,
            ensemble: raw.ensemble,
            nodes: raw.nodes,
            feature_importances: raw.feature_importances,
            config: raw.config,
        })
    }
}

impl DecisionTreeClassifier {
    /// Fit a CART binary classification tree on `(x, y)` with `y` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, non-binary targets, weights, or hyperparameters.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &TreeConfig,
        seed: u64,
    ) -> SoResult<Self> {
        const CTX: &str = "DecisionTreeClassifier::fit";
        let (n, p) = validate_xyw(CTX, x, y, weights)?;
        validate_binary_targets(CTX, y)?;
        config.validate(p, true)?;

        let ConditionedWeights {
            w_exp,
            active_rows,
            weights: active_w,
        } = condition_weights_pow2(CTX, weights, n)?;
        let n_active = active_rows.as_ref().map_or(n, Vec::len);
        let y_active_buf: Vec<f64>;
        let y_active: &[f64] = match active_rows.as_deref() {
            Some(rows) => {
                y_active_buf = rows.iter().map(|&i| y[i]).collect();
                &y_active_buf
            }
            None => y,
        };

        let criterion = match config.criterion {
            TreeCriterion::Gini => ClassificationCriterion::Gini,
            TreeCriterion::Entropy => ClassificationCriterion::EntropyLn,
            TreeCriterion::Mse => {
                return Err(SoError::InvalidInput(
                    "DecisionTreeClassifier requires TreeCriterion::Gini or Entropy, got Mse"
                        .to_owned(),
                ));
            }
        };

        let threads = arbor_threads();
        let cart_cfg = build_arbor_cart_config(
            config,
            n_active,
            config.min_impurity_decrease,
            true,
            threads,
            seed,
        );
        let trainer =
            ArborCartClassifier::new(cart_cfg, criterion).map_err(|e| arbor_err(CTX, e))?;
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
        let impurities = fitted
            .tree_node_impurities(0)
            .map_err(|e| arbor_err(CTX, e))?
            .to_vec();
        let ensemble = fitted.into_ensemble();
        let tree = single_flat_tree(CTX, &ensemble)?;
        let nodes = project_flat_tree_nodes(tree, &impurities, TargetConditioner::IDENTITY, w_exp);

        Ok(Self {
            n_features: p,
            ensemble,
            nodes,
            feature_importances,
            config: config.clone(),
        })
    }

    /// Return the terminal leaf node index in [`Self::nodes`] reached by each row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn apply_leaf_ids(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        validate_predict_x("DecisionTreeClassifier::apply_leaf_ids", x, self.n_features)?;
        apply_leaf_ids_impl("DecisionTreeClassifier::apply_leaf_ids", &self.ensemble, x)
    }

    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        const CTX: &str = "DecisionTreeClassifier::predict_proba";
        validate_predict_x(CTX, x, self.n_features)?;
        let raw = predict_ensemble_raw(CTX, &self.ensemble, x, false)?;
        Ok(raw.into_iter().map(clip_prob).collect())
    }

    /// Normalized impurity-decrease feature importances.
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Immutable slice of flat tree nodes.
    #[must_use]
    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    /// Maximum depth reached by the fitted tree.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.ensemble
            .flat_trees()
            .and_then(|trees| trees.first())
            .map_or(0, |tree| tree.max_depth() as usize)
    }

    /// Number of reachable terminal leaves in the fitted tree.
    #[must_use]
    pub fn n_leaves(&self) -> usize {
        self.ensemble
            .flat_trees()
            .and_then(|trees| trees.first())
            .map_or(0, |tree| tree.num_leaves() as usize)
    }

    /// Hyperparameter configuration used to fit this tree.
    #[must_use]
    pub fn config(&self) -> &TreeConfig {
        &self.config
    }
}

impl ProbPredictor for DecisionTreeClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

/// [`ClassifierFactory`] wrapper for [`DecisionTreeClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTreeClassifierFactory {
    /// Tree hyperparameters (`criterion` defaults to [`TreeCriterion::Gini`]).
    pub config: TreeConfig,
}

impl DecisionTreeClassifierFactory {
    /// Construct a classification tree factory with `config`.
    #[must_use]
    pub fn new(config: TreeConfig) -> Self {
        Self { config }
    }
}

impl Default for DecisionTreeClassifierFactory {
    fn default() -> Self {
        Self {
            config: TreeConfig {
                criterion: TreeCriterion::Gini,
                ..TreeConfig::default()
            },
        }
    }
}

impl ClassifierFactory for DecisionTreeClassifierFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        Ok(Box::new(DecisionTreeClassifier::fit(
            x,
            y,
            weights,
            &self.config,
            seed,
        )?))
    }
}
