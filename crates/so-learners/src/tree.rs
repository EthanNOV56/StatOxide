//! Exact fast CART decision trees for regression and binary classification,
//! with flat cache-friendly node storage, Athey–Imbens honest leaf estimation,
//! bottom-up empty-leaf pruning, and shared leaf-membership tables for forests.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_non_negative};
use so_linalg::MatRef;

use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{
    ColumnMajorFeatures, clip_prob, midpoint, normalize_importances, validate_binary_targets,
    validate_predict_x, validate_xyw,
};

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

/// Cache-friendly flat decision-tree node stored contiguously in `Vec<TreeNode>`.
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
    /// Construct a terminal leaf node.
    #[inline]
    pub(crate) fn leaf(value: f64, impurity: f64, n_weighted: f64, n_samples: usize) -> Self {
        Self {
            feature: None,
            threshold: 0.0,
            left: 0,
            right: 0,
            value,
            impurity,
            n_weighted,
            n_samples,
        }
    }

    /// Return `true` if this node is a terminal leaf.
    #[inline]
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.feature.is_none()
    }
}

/// Compact per-tree mapping from leaf node IDs to estimation-sample observation indices and
/// normalized within-leaf weights, shared by `RandomForest` and `GRF`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct TreeLeafTable {
    /// Dense map indexed by `node_id`: empty for internal nodes, non-empty `(obs_idx, norm_w)`
    /// sorted by `obs_idx` for every active leaf where `sum(norm_w) == 1.0`.
    pub(crate) leaves: Vec<Vec<(usize, f64)>>,
}

impl TreeLeafTable {
    /// Build a normalized leaf membership table from `nodes`, training features `x`,
    /// estimation indices `est_indices` (possibly with bootstrap multiplicities), and optional weights.
    pub(crate) fn build(
        nodes: &[TreeNode],
        x: &ColumnMajorFeatures,
        est_indices: &[usize],
        weights: Option<&[f64]>,
    ) -> Self {
        let mut raw_maps: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nodes.len()];
        for &obs in est_indices {
            let wi = weights.map_or(1.0, |w| w[obs]);
            if wi <= 0.0 {
                continue;
            }
            let leaf_id = traverse_col_row(nodes, x, obs);
            *raw_maps[leaf_id].entry(obs).or_insert(0.0) += wi;
        }
        let mut leaves = Vec::with_capacity(nodes.len());
        for map in raw_maps {
            let sum_w: f64 = map.values().sum();
            if sum_w > 0.0 {
                let entries: Vec<(usize, f64)> =
                    map.into_iter().map(|(i, w)| (i, w / sum_w)).collect();
                leaves.push(entries);
            } else {
                leaves.push(Vec::new());
            }
        }
        Self { leaves }
    }

    /// Retrieve normalized `(obs_idx, weight)` pairs for `leaf_id`.
    #[inline]
    pub(crate) fn leaf_entries(&self, leaf_id: usize) -> &[(usize, f64)] {
        &self.leaves[leaf_id]
    }
}

/// Traverse a flat `TreeNode` array on row `row` of a `MatRef<'_, f64>` and return the leaf index.
#[inline]
pub(crate) fn traverse_mat_row(nodes: &[TreeNode], x: MatRef<'_, f64>, row: usize) -> usize {
    let mut idx = 0usize;
    while let Some(feat) = nodes[idx].feature {
        if x[(row, feat)] <= nodes[idx].threshold {
            idx = nodes[idx].left;
        } else {
            idx = nodes[idx].right;
        }
    }
    idx
}

/// Traverse a flat `TreeNode` array on row `row` of [`ColumnMajorFeatures`] and return the leaf index.
#[inline]
pub(crate) fn traverse_col_row(nodes: &[TreeNode], x: &ColumnMajorFeatures, row: usize) -> usize {
    let mut idx = 0usize;
    while let Some(feat) = nodes[idx].feature {
        if x.get(row, feat) <= nodes[idx].threshold {
            idx = nodes[idx].left;
        } else {
            idx = nodes[idx].right;
        }
    }
    idx
}

/// Compute maximum depth of a flat tree rooted at node `0`.
pub(crate) fn compute_tree_depth(nodes: &[TreeNode]) -> usize {
    if nodes.is_empty() {
        return 0;
    }
    let mut stack = vec![(0usize, 0usize)];
    let mut max_d = 0usize;
    while let Some((idx, d)) = stack.pop() {
        max_d = max_d.max(d);
        if nodes[idx].feature.is_some() {
            stack.push((nodes[idx].left, d + 1));
            stack.push((nodes[idx].right, d + 1));
        }
    }
    max_d
}

/// Count reachable terminal leaves in a flat tree rooted at node `0`.
pub(crate) fn count_reachable_leaves(nodes: &[TreeNode]) -> usize {
    if nodes.is_empty() {
        return 0;
    }
    let mut stack = vec![0usize];
    let mut count = 0usize;
    while let Some(idx) = stack.pop() {
        if nodes[idx].feature.is_some() {
            stack.push(nodes[idx].left);
            stack.push(nodes[idx].right);
        } else {
            count += 1;
        }
    }
    count
}

#[inline]
fn binary_gini(p: f64) -> f64 {
    let p_clamped = p.clamp(0.0, 1.0);
    2.0 * p_clamped * (1.0 - p_clamped)
}

#[inline]
fn binary_entropy(p: f64) -> f64 {
    let p_clamped = p.clamp(0.0, 1.0);
    let mut ent = 0.0_f64;
    if p_clamped > 0.0 {
        ent -= p_clamped * p_clamped.ln();
    }
    if p_clamped < 1.0 {
        ent -= (1.0 - p_clamped) * (1.0 - p_clamped).ln();
    }
    ent
}

/// Shared context passed into recursive CART node construction (keeps parameter count <= 7).
struct CartBuilder<'a> {
    x: &'a ColumnMajorFeatures,
    y: &'a [f64],
    weights: Option<&'a [f64]>,
    config: &'a TreeConfig,
    root_weight: f64,
    root_impurity: f64,
    nodes: Vec<TreeNode>,
    raw_importances: Vec<f64>,
    scratch_pairs: Vec<(f64, usize)>,
    rng: &'a mut SoRng,
}

impl<'a> CartBuilder<'a> {
    fn node_stats(&self, indices: &[usize]) -> (f64, f64, f64) {
        let mut w_sum = 0.0_f64;
        let mut wy_sum = 0.0_f64;
        let first_y = indices.first().map_or(0.0, |&idx| self.y[idx]);
        let mut is_constant = true;
        for &idx in indices {
            let wi = self.weights.map_or(1.0, |w| w[idx]);
            let yi = self.y[idx];
            if yi != first_y {
                is_constant = false;
            }
            w_sum += wi;
            wy_sum += wi * yi;
        }
        let mean = if is_constant {
            first_y
        } else if w_sum > 0.0 {
            wy_sum / w_sum
        } else {
            0.0
        };
        let impurity = match self.config.criterion {
            TreeCriterion::Mse => {
                if is_constant || w_sum <= 0.0 {
                    0.0
                } else {
                    let mut sse = 0.0_f64;
                    for &idx in indices {
                        let wi = self.weights.map_or(1.0, |w| w[idx]);
                        let d = self.y[idx] - mean;
                        sse += wi * d * d;
                    }
                    sse / w_sum
                }
            }
            TreeCriterion::Gini => binary_gini(mean),
            TreeCriterion::Entropy => binary_entropy(mean),
        };
        (mean, impurity, w_sum)
    }

    fn build_node(&mut self, indices: &mut [usize], depth: usize) -> usize {
        let n_node = indices.len();
        let (mean, impurity, w_node) = self.node_stats(indices);
        let node_id = self.nodes.len();
        self.nodes
            .push(TreeNode::leaf(mean, impurity, w_node, n_node));

        let impurity_tol = match self.config.criterion {
            TreeCriterion::Mse => 64.0 * f64::EPSILON * self.root_impurity.abs(),
            TreeCriterion::Gini | TreeCriterion::Entropy => {
                64.0 * f64::EPSILON * self.root_impurity.max(1.0)
            }
        };
        let weight_tol = 64.0 * f64::EPSILON * self.root_weight;

        if depth >= self.config.max_depth
            || n_node < self.config.min_samples_split
            || n_node < 2 * self.config.min_samples_leaf
            || impurity <= impurity_tol
            || w_node <= weight_tol
            || self.root_weight <= 0.0
        {
            return node_id;
        }

        let p = self.x.ncols;
        let candidate_features: Vec<usize> = match self.config.max_features {
            Some(mf) if mf < p => self
                .rng
                .sample_indices_without_replacement(p, mf)
                .unwrap_or_else(|_| (0..p).collect()),
            _ => (0..p).collect(),
        };

        let mut best_gain = self.config.min_impurity_decrease;
        let mut best_feature: Option<usize> = None;
        let mut best_threshold = 0.0_f64;

        let allow_zero_gain = self.config.min_impurity_decrease <= 0.0 && impurity > impurity_tol;
        let mut zero_gain_balance = 0.0_f64;
        let mut zero_gain_feature: Option<usize> = None;
        let mut zero_gain_threshold = 0.0_f64;

        let min_leaf = self.config.min_samples_leaf;

        for feat in candidate_features {
            let col = &self.x.cols[feat];
            self.scratch_pairs.clear();
            for &idx in indices.iter() {
                self.scratch_pairs.push((col[idx], idx));
            }
            self.scratch_pairs
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let first_x = self.scratch_pairs[0].0;
            let last_x = self.scratch_pairs[n_node - 1].0;
            if first_x >= last_x {
                continue;
            }

            let mut w_left = 0.0_f64;
            let mut sum_left = 0.0_f64;

            // For MSE we shift y by `mean` so sum_left_shifted + sum_right_shifted == 0 (cancellation-free!).
            // For Gini/Entropy we track weighted positive-class sum W_{1,L}.
            let total_pos = match self.config.criterion {
                TreeCriterion::Mse => 0.0,
                TreeCriterion::Gini | TreeCriterion::Entropy => mean * w_node,
            };

            for k in 0..(n_node - 1) {
                let (xk, obs) = self.scratch_pairs[k];
                let wi = self.weights.map_or(1.0, |w| w[obs]);
                w_left += wi;
                match self.config.criterion {
                    TreeCriterion::Mse => {
                        sum_left += wi * (self.y[obs] - mean);
                    }
                    TreeCriterion::Gini | TreeCriterion::Entropy => {
                        sum_left += wi * self.y[obs];
                    }
                }

                let left_cnt = k + 1;
                let right_cnt = n_node - left_cnt;
                if left_cnt < min_leaf || right_cnt < min_leaf {
                    continue;
                }
                let x_next = self.scratch_pairs[k + 1].0;
                if xk >= x_next {
                    continue;
                }
                let w_right = w_node - w_left;
                if w_left <= weight_tol || w_right <= weight_tol {
                    continue;
                }

                let gain = match self.config.criterion {
                    TreeCriterion::Mse => {
                        let sse_drop = (sum_left * sum_left) * (w_node / (w_left * w_right));
                        sse_drop / self.root_weight
                    }
                    TreeCriterion::Gini => {
                        let imp_l = binary_gini(sum_left / w_left);
                        let imp_r = binary_gini((total_pos - sum_left) / w_right);
                        (w_node * impurity - w_left * imp_l - w_right * imp_r) / self.root_weight
                    }
                    TreeCriterion::Entropy => {
                        let imp_l = binary_entropy(sum_left / w_left);
                        let imp_r = binary_entropy((total_pos - sum_left) / w_right);
                        (w_node * impurity - w_left * imp_l - w_right * imp_r) / self.root_weight
                    }
                };

                if gain > best_gain + impurity_tol {
                    best_gain = gain;
                    best_feature = Some(feat);
                    best_threshold = midpoint(xk, x_next);
                } else if allow_zero_gain && best_feature.is_none() && gain >= -impurity_tol {
                    let balance = w_left.min(w_right);
                    if balance > zero_gain_balance + weight_tol {
                        zero_gain_balance = balance;
                        zero_gain_feature = Some(feat);
                        zero_gain_threshold = midpoint(xk, x_next);
                    }
                }
            }
        }

        let (split_feat, split_threshold, split_gain) = match best_feature {
            Some(feat) => (feat, best_threshold, best_gain),
            None => match zero_gain_feature {
                Some(feat) => (feat, zero_gain_threshold, 0.0),
                None => return node_id,
            },
        };

        // Partition `indices` in-place around `(split_feat, split_threshold)`.
        let col = &self.x.cols[split_feat];
        let mut split_pos = 0usize;
        for i in 0..n_node {
            if col[indices[i]] <= split_threshold {
                indices.swap(i, split_pos);
                split_pos += 1;
            }
        }
        if split_pos < min_leaf || (n_node - split_pos) < min_leaf {
            return node_id;
        }

        self.raw_importances[split_feat] += split_gain.max(0.0);
        let (left_slice, right_slice) = indices.split_at_mut(split_pos);
        let left_id = self.build_node(left_slice, depth + 1);
        let right_id = self.build_node(right_slice, depth + 1);

        self.nodes[node_id].feature = Some(split_feat);
        self.nodes[node_id].threshold = split_threshold;
        self.nodes[node_id].left = left_id;
        self.nodes[node_id].right = right_id;

        node_id
    }
}

/// Repopulate tree leaves strictly from disjoint honest estimation indices `est_indices` and
/// prune bottom-up any internal node whose left or right child receives zero honest observations.
pub(crate) fn repopulate_honest_leaves(
    nodes: &mut [TreeNode],
    x: &ColumnMajorFeatures,
    y: &[f64],
    weights: Option<&[f64]>,
    est_indices: &[usize],
) {
    let m = nodes.len();
    let mut sum_wy = vec![0.0_f64; m];
    let mut sum_w = vec![0.0_f64; m];
    let mut counts = vec![0usize; m];

    for &obs in est_indices {
        let wi = weights.map_or(1.0, |w| w[obs]);
        if wi <= 0.0 {
            continue;
        }
        let leaf = traverse_col_row(nodes, x, obs);
        sum_wy[leaf] += wi * y[obs];
        sum_w[leaf] += wi;
        counts[leaf] += 1;
    }

    // Reverse node order guarantees children are always processed before their parent.
    for node_id in (0..m).rev() {
        if nodes[node_id].feature.is_some() {
            let l = nodes[node_id].left;
            let r = nodes[node_id].right;
            sum_wy[node_id] = sum_wy[l] + sum_wy[r];
            sum_w[node_id] = sum_w[l] + sum_w[r];
            counts[node_id] = counts[l] + counts[r];

            if counts[l] == 0 || counts[r] == 0 || sum_w[l] <= 0.0 || sum_w[r] <= 0.0 {
                nodes[node_id].feature = None;
                nodes[node_id].left = 0;
                nodes[node_id].right = 0;
            }
        }
        if sum_w[node_id] > 0.0 {
            nodes[node_id].value = sum_wy[node_id] / sum_w[node_id];
        }
        nodes[node_id].n_weighted = sum_w[node_id];
        nodes[node_id].n_samples = counts[node_id];
    }
}

/// Core internal CART tree builder operating on pre-extracted column-major features and arbitrary
/// structure/estimation index sets (shared by standalone trees and Random Forests).
pub(crate) fn fit_cart_tree_core(
    x: &ColumnMajorFeatures,
    y: &[f64],
    weights: Option<&[f64]>,
    struct_indices: &[usize],
    est_indices: Option<&[usize]>,
    config: &TreeConfig,
    rng: &mut SoRng,
) -> (Vec<TreeNode>, Vec<f64>) {
    let mut active: Vec<usize> = match weights {
        Some(w) => struct_indices
            .iter()
            .copied()
            .filter(|&idx| w[idx] > 0.0)
            .collect(),
        None => struct_indices.to_vec(),
    };
    let root_weight: f64 = active
        .iter()
        .map(|&idx| weights.map_or(1.0, |w| w[idx]))
        .sum();

    let mut builder = CartBuilder {
        x,
        y,
        weights,
        config,
        root_weight,
        root_impurity: 0.0,
        nodes: Vec::with_capacity(64),
        raw_importances: vec![0.0_f64; x.ncols],
        scratch_pairs: Vec::with_capacity(active.len()),
        rng,
    };
    builder.root_impurity = builder.node_stats(&active).1;
    let _ = builder.build_node(&mut active, 0);
    let mut nodes = builder.nodes;
    let mut importances = builder.raw_importances;
    normalize_importances(&mut importances);

    if let Some(est) = est_indices
        && !est.is_empty()
    {
        repopulate_honest_leaves(&mut nodes, x, y, weights, est);
    }
    (nodes, importances)
}

/// Filter indices `0..n` to strictly positive-weight observations and split into
/// optional honest `(structure, estimation)` index sets.
fn prepare_tree_indices(
    context: &str,
    n: usize,
    weights: Option<&[f64]>,
    honest_split_fraction: Option<f64>,
    rng: &mut SoRng,
) -> SoResult<(Vec<usize>, Option<Vec<usize>>)> {
    let mut active: Vec<usize> = match weights {
        Some(w) => (0..n).filter(|&i| w[i] > 0.0).collect(),
        None => (0..n).collect(),
    };
    if active.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "{context}: no observations with strictly positive weight remain"
        )));
    }
    let n_active = active.len();
    match honest_split_fraction {
        Some(frac) if n_active >= 2 => {
            rng.shuffle(&mut active);
            let n_struct = ((n_active as f64) * frac).round() as usize;
            let n_struct = n_struct.clamp(1, n_active - 1);
            let est = active.split_off(n_struct);
            Ok((active, Some(est)))
        }
        _ => Ok((active, None)),
    }
}

// ============================================================================
// 1. DecisionTreeRegressor
// ============================================================================

/// Exact weighted CART regression tree with flat cache-friendly node layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTreeRegressor {
    n_features: usize,
    nodes: Vec<TreeNode>,
    feature_importances: Vec<f64>,
    config: TreeConfig,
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
        let (n, p) = validate_xyw("DecisionTreeRegressor::fit", x, y, weights)?;
        config.validate(p, false)?;
        let cols = ColumnMajorFeatures::from_mat(x);
        let mut rng = SoRng::seed(seed);
        let (struct_idx, est_idx) = prepare_tree_indices(
            "DecisionTreeRegressor::fit",
            n,
            weights,
            config.honest_split_fraction,
            &mut rng,
        )?;
        let (nodes, feature_importances) = fit_cart_tree_core(
            &cols,
            y,
            weights,
            &struct_idx,
            est_idx.as_deref(),
            config,
            &mut rng,
        );
        Ok(Self {
            n_features: p,
            nodes,
            feature_importances,
            config: config.clone(),
        })
    }

    /// Return the terminal leaf node index reached by each row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn apply_leaf_ids(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        validate_predict_x("DecisionTreeRegressor::apply_leaf_ids", x, self.n_features)?;
        Ok((0..x.nrows())
            .map(|i| traverse_mat_row(&self.nodes, x, i))
            .collect())
    }

    /// Predict continuous outcomes for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("DecisionTreeRegressor::predict", x, self.n_features)?;
        Ok((0..x.nrows())
            .map(|i| self.nodes[traverse_mat_row(&self.nodes, x, i)].value)
            .collect())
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
        compute_tree_depth(&self.nodes)
    }

    /// Number of reachable terminal leaves in the fitted tree.
    #[must_use]
    pub fn n_leaves(&self) -> usize {
        count_reachable_leaves(&self.nodes)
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

/// Exact weighted CART binary classification tree (`Gini` or `Entropy`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTreeClassifier {
    n_features: usize,
    nodes: Vec<TreeNode>,
    feature_importances: Vec<f64>,
    config: TreeConfig,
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
        let (n, p) = validate_xyw("DecisionTreeClassifier::fit", x, y, weights)?;
        validate_binary_targets("DecisionTreeClassifier::fit", y)?;
        config.validate(p, true)?;
        let cols = ColumnMajorFeatures::from_mat(x);
        let mut rng = SoRng::seed(seed);
        let (struct_idx, est_idx) = prepare_tree_indices(
            "DecisionTreeClassifier::fit",
            n,
            weights,
            config.honest_split_fraction,
            &mut rng,
        )?;
        let (nodes, feature_importances) = fit_cart_tree_core(
            &cols,
            y,
            weights,
            &struct_idx,
            est_idx.as_deref(),
            config,
            &mut rng,
        );
        Ok(Self {
            n_features: p,
            nodes,
            feature_importances,
            config: config.clone(),
        })
    }

    /// Return the terminal leaf node index reached by each row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn apply_leaf_ids(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        validate_predict_x("DecisionTreeClassifier::apply_leaf_ids", x, self.n_features)?;
        Ok((0..x.nrows())
            .map(|i| traverse_mat_row(&self.nodes, x, i))
            .collect())
    }

    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("DecisionTreeClassifier::predict_proba", x, self.n_features)?;
        Ok((0..x.nrows())
            .map(|i| clip_prob(self.nodes[traverse_mat_row(&self.nodes, x, i)].value))
            .collect())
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
        compute_tree_depth(&self.nodes)
    }

    /// Number of reachable terminal leaves in the fitted tree.
    #[must_use]
    pub fn n_leaves(&self) -> usize {
        count_reachable_leaves(&self.nodes)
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
