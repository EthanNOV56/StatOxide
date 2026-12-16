//! Generalized Random Forests (Athey, Tibshirani & Wager 2019, *Annals of Statistics*):
//! orthogonal gradient-based tree splitting, Athey–Imbens honest subsampling with
//! bottom-up empty-leaf pruning, Bootstrap-of-Little-Bags (BLB) half-sample variance
//! estimation, and forest-weighted local estimating equations for Regression, Quantile,
//! Causal (CATE), and Instrumental Variable (IV / LATE) forests.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, validate_finite_slice, validate_probability};
use so_linalg::{Mat, MatRef, validate_finite_mat};
use so_special::norm_ppf;

use crate::forest::{
    ForestConfig, RandomForestRegressorFactory, SparseForestWeights, compute_sparse_forest_weights,
};
use crate::traits::{Predictor, RegressorFactory};
use crate::tree::{TreeLeafTable, TreeNode, traverse_col_row, traverse_mat_row};
use crate::utils::{
    ColumnMajorFeatures, midpoint, normalize_importances, subset_mat, subset_slice,
    validate_predict_x,
};

/// Hyperparameter configuration for all Generalized Random Forests
/// ([`GrfRegressionForest`], [`GrfQuantileForest`], [`GrfCausalForest`], [`GrfIvForest`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrfConfig {
    /// Total number of trees $B$ in the forest (default `200`).
    pub n_trees: usize,
    /// Without-replacement subsample fraction $s / n$ (default `0.5`; must be $\le 0.5$ when
    /// BLB half-sample variance estimation is enabled with `num_groups >= 2`).
    pub sample_fraction: f64,
    /// Enable Athey–Imbens–Wager honesty: disjoint $I_1$ (splitting) and $I_2$ (estimation)
    /// halves with bottom-up pruning of empty $I_2$ leaves (default `true`).
    pub honesty: bool,
    /// Fraction of each tree's subsample allocated to structure $I_1$ (default `0.5`).
    pub honesty_fraction: f64,
    /// Minimum observations per child leaf during tree splitting (default `5`).
    pub min_node_size: usize,
    /// Maximum tree depth (default `12`).
    pub max_depth: usize,
    /// Number of candidate features sampled without replacement at each split
    /// (`None` uses R `grf` default `min(p, ceil(sqrt(p)) + 20)`).
    pub mtry: Option<usize>,
    /// Leaf balance constraint $\alpha \in [0, 0.25]$: every child node must receive at least
    /// $\max(\text{min\_node\_size}, \lceil \alpha \cdot n_{\text{parent}} \rceil)$ observations
    /// (default `0.05`).
    pub alpha_imbalance: f64,
    /// Number of Bootstrap-of-Little-Bags (BLB) half-sample tree groups for variance estimation
    /// (default `50`; clamped to `n_trees / 2` so every group contains at least 2 trees).
    pub num_groups: usize,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
}

impl Default for GrfConfig {
    fn default() -> Self {
        Self {
            n_trees: 200,
            sample_fraction: 0.5,
            honesty: true,
            honesty_fraction: 0.5,
            min_node_size: 5,
            max_depth: 12,
            mtry: None,
            alpha_imbalance: 0.05,
            num_groups: 50,
            seed: 42,
        }
    }
}

impl GrfConfig {
    fn validate(&self, n: usize, p: usize) -> SoResult<()> {
        if n < 8 {
            return Err(SoError::InsufficientObservations {
                context: "GRF".to_owned(),
                required: 8,
                actual: n,
            });
        }
        if p == 0 {
            return Err(SoError::InvalidInput(
                "GRF requires at least 1 feature column".to_owned(),
            ));
        }
        if self.n_trees == 0 {
            return Err(SoError::InvalidInput(
                "GrfConfig::n_trees must be at least 1".to_owned(),
            ));
        }
        let max_frac = if self.num_groups >= 2 && self.n_trees >= 4 {
            0.5
        } else {
            1.0
        };
        if !self.sample_fraction.is_finite()
            || self.sample_fraction <= 0.0
            || self.sample_fraction > max_frac + 1e-12
        {
            return Err(SoError::InvalidInput(format!(
                "GrfConfig::sample_fraction must lie in (0, {max_frac}], got {}",
                self.sample_fraction
            )));
        }
        if self.honesty
            && (!self.honesty_fraction.is_finite()
                || self.honesty_fraction <= 0.0
                || self.honesty_fraction >= 1.0)
        {
            return Err(SoError::InvalidInput(format!(
                "GrfConfig::honesty_fraction must lie strictly in (0, 1), got {}",
                self.honesty_fraction
            )));
        }
        if self.min_node_size == 0 {
            return Err(SoError::InvalidInput(
                "GrfConfig::min_node_size must be >= 1".to_owned(),
            ));
        }
        if !self.alpha_imbalance.is_finite()
            || self.alpha_imbalance < 0.0
            || self.alpha_imbalance > 0.45
        {
            return Err(SoError::InvalidInput(format!(
                "GrfConfig::alpha_imbalance must lie in [0, 0.45], got {}",
                self.alpha_imbalance
            )));
        }
        if let Some(m) = self.mtry
            && (m == 0 || m > p)
        {
            return Err(SoError::InvalidInput(format!(
                "GrfConfig::mtry must lie in 1..={p}, got {m}"
            )));
        }
        Ok(())
    }

    fn resolve_mtry(&self, p: usize) -> usize {
        self.mtry
            .unwrap_or_else(|| (((p as f64).sqrt().ceil() as usize) + 20).min(p))
            .clamp(1, p)
    }

    fn resolve_groups(&self) -> (usize, Vec<usize>) {
        if self.num_groups < 2 || self.n_trees < 4 {
            return (1, vec![self.n_trees]);
        }
        let g = self.num_groups.min(self.n_trees / 2);
        let base = self.n_trees / g;
        let rem = self.n_trees % g;
        let sizes = (0..g).map(|idx| base + usize::from(idx < rem)).collect();
        (g, sizes)
    }
}

/// Pointwise GRF predictions paired with Bootstrap-of-Little-Bags (BLB) standard errors and
/// `(1 - alpha)` normal-approximation confidence intervals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrfPrediction {
    /// Point estimates $\hat{\theta}(x_q)$.
    pub estimates: Vec<f64>,
    /// Pointwise BLB standard errors $\widehat{\mathrm{SE}}(\hat{\theta}(x_q))$.
    pub std_errors: Vec<f64>,
    /// Pointwise `(1 - alpha)` confidence intervals.
    pub conf_int: Vec<ConfInt>,
}

/// GRF node-level orthogonal splitting mode.
enum GrfSplitMode<'a> {
    Regression {
        y: &'a [f64],
    },
    Causal {
        y_tilde: &'a [f64],
        w_tilde: &'a [f64],
    },
    Iv {
        y_tilde: &'a [f64],
        w_tilde: &'a [f64],
        z_tilde: &'a [f64],
    },
    Quantile {
        y: &'a [f64],
        split_quantiles: &'a [f64],
    },
}

struct PseudoOutcomeStats {
    rho: Vec<f64>,
    rho_sq: f64,
    aux_dw: Option<Vec<f64>>,
    aux_dz: Option<Vec<f64>>,
}

struct BuiltGrfTree {
    nodes: Vec<TreeNode>,
    leaf_table: TreeLeafTable,
    importances: Vec<f64>,
}

fn indexed_centered_ss(values: &[f64], indices: &[usize]) -> f64 {
    if indices.len() <= 1 {
        return 0.0;
    }
    let first = values[indices[0]];
    if indices.iter().all(|&i| values[i] == first) {
        return 0.0;
    }
    let mean = indices.iter().map(|&i| values[i]).sum::<f64>() / (indices.len() as f64);
    indices
        .iter()
        .map(|&i| {
            let d = values[i] - mean;
            d * d
        })
        .sum()
}

struct GrfTreeBuilder<'a> {
    x: &'a ColumnMajorFeatures,
    mode: &'a GrfSplitMode<'a>,
    config: &'a GrfConfig,
    mtry: usize,
    root_y_ss: f64,
    root_w_ss: f64,
    root_z_ss: f64,
    nodes: Vec<TreeNode>,
    depth_weighted_splits: Vec<f64>,
    scratch_pairs: Vec<(f64, usize)>,
    rng: &'a mut SoRng,
}

impl<'a> GrfTreeBuilder<'a> {
    fn build_node(&mut self, indices: &mut [usize], depth: usize) -> usize {
        let n_node = indices.len();
        let node_id = self.nodes.len();
        self.nodes
            .push(TreeNode::leaf(0.0, 0.0, n_node as f64, n_node));

        let min_child = self
            .config
            .min_node_size
            .max(((self.config.alpha_imbalance * (n_node as f64)).ceil()) as usize);

        if depth >= self.config.max_depth || n_node < 2 * min_child {
            return node_id;
        }

        let best_split = match self.mode {
            GrfSplitMode::Quantile { y, split_quantiles } => {
                self.find_best_quantile_split(indices, y, split_quantiles, min_child)
            }
            GrfSplitMode::Regression { .. }
            | GrfSplitMode::Causal { .. }
            | GrfSplitMode::Iv { .. } => self.find_best_gradient_split(indices, min_child),
        };

        let Some((split_feat, best_threshold)) = best_split else {
            return node_id;
        };

        let col = &self.x.cols[split_feat];
        let mut split_pos = 0usize;
        for i in 0..n_node {
            if col[indices[i]] <= best_threshold {
                indices.swap(i, split_pos);
                split_pos += 1;
            }
        }
        if split_pos < min_child || (n_node - split_pos) < min_child {
            return node_id;
        }

        // R `grf` variable importance: depth-decayed split weight (depth + 1)^(-2).
        let d_weight = 1.0 / (((depth + 1) * (depth + 1)) as f64);
        self.depth_weighted_splits[split_feat] += d_weight;

        let (left_slice, right_slice) = indices.split_at_mut(split_pos);
        let left_id = self.build_node(left_slice, depth + 1);
        let right_id = self.build_node(right_slice, depth + 1);

        self.nodes[node_id].feature = Some(split_feat);
        self.nodes[node_id].threshold = best_threshold;
        self.nodes[node_id].left = left_id;
        self.nodes[node_id].right = right_id;

        node_id
    }

    /// Compute parent gradient pseudo-outcomes $\rho_i$ (centered so $\sum_{i \in P} \rho_i = 0$)
    /// and optional auxiliary centered treatment/instrument vectors for child-variation checks.
    fn compute_pseudo_outcomes(&self, indices: &[usize]) -> Option<PseudoOutcomeStats> {
        let n_node = indices.len();
        let nf = n_node as f64;
        match self.mode {
            GrfSplitMode::Regression { y } => {
                if self.root_y_ss <= 0.0 {
                    return None;
                }
                let first_y = y[indices[0]];
                if indices.iter().all(|&i| y[i] == first_y) {
                    return None;
                }
                let y_mean = indices.iter().map(|&i| y[i]).sum::<f64>() / nf;
                let rho: Vec<f64> = indices.iter().map(|&i| y[i] - y_mean).collect();
                let var: f64 = rho.iter().map(|&r| r * r).sum();
                if var <= 64.0 * f64::EPSILON * self.root_y_ss {
                    return None;
                }
                Some(PseudoOutcomeStats {
                    rho,
                    rho_sq: var,
                    aux_dw: None,
                    aux_dz: None,
                })
            }
            GrfSplitMode::Causal { y_tilde, w_tilde } => {
                if self.root_w_ss <= 0.0 {
                    return None;
                }
                let y_mean = indices.iter().map(|&i| y_tilde[i]).sum::<f64>() / nf;
                let w_mean = indices.iter().map(|&i| w_tilde[i]).sum::<f64>() / nf;
                let mut dw = Vec::with_capacity(n_node);
                let mut dy = Vec::with_capacity(n_node);
                let mut s_ww = 0.0_f64;
                let mut s_wy = 0.0_f64;
                for &i in indices {
                    let dwi = w_tilde[i] - w_mean;
                    let dyi = y_tilde[i] - y_mean;
                    dw.push(dwi);
                    dy.push(dyi);
                    s_ww += dwi * dwi;
                    s_wy += dwi * dyi;
                }
                if s_ww <= 64.0 * f64::EPSILON * self.root_w_ss {
                    return None;
                }
                let tau_p = s_wy / s_ww;
                let inv_a = nf / s_ww;
                let mut rho = Vec::with_capacity(n_node);
                let mut rho_sq = 0.0_f64;
                for (&dwi, &dyi) in dw.iter().zip(dy.iter()) {
                    let r = dwi * (dyi - tau_p * dwi) * inv_a;
                    rho_sq += r * r;
                    rho.push(r);
                }
                let rho_scale = nf * (self.root_y_ss / self.root_w_ss);
                if rho_sq <= 64.0 * f64::EPSILON * rho_scale {
                    return None;
                }
                Some(PseudoOutcomeStats {
                    rho,
                    rho_sq,
                    aux_dw: Some(dw),
                    aux_dz: None,
                })
            }
            GrfSplitMode::Iv {
                y_tilde,
                w_tilde,
                z_tilde,
            } => {
                if self.root_z_ss <= 0.0 || self.root_w_ss <= 0.0 {
                    return None;
                }
                let y_mean = indices.iter().map(|&i| y_tilde[i]).sum::<f64>() / nf;
                let w_mean = indices.iter().map(|&i| w_tilde[i]).sum::<f64>() / nf;
                let z_mean = indices.iter().map(|&i| z_tilde[i]).sum::<f64>() / nf;
                let mut dz = Vec::with_capacity(n_node);
                let mut dw = Vec::with_capacity(n_node);
                let mut dy = Vec::with_capacity(n_node);
                let mut s_zw = 0.0_f64;
                let mut s_zy = 0.0_f64;
                let mut s_zz = 0.0_f64;
                for &i in indices {
                    let dzi = z_tilde[i] - z_mean;
                    let dwi = w_tilde[i] - w_mean;
                    let dyi = y_tilde[i] - y_mean;
                    dz.push(dzi);
                    dw.push(dwi);
                    dy.push(dyi);
                    s_zw += dzi * dwi;
                    s_zy += dzi * dyi;
                    s_zz += dzi * dzi;
                }
                let zw_scale = (self.root_z_ss * self.root_w_ss).sqrt();
                if s_zw.abs() <= 64.0 * f64::EPSILON * zw_scale
                    || s_zz <= 64.0 * f64::EPSILON * self.root_z_ss
                {
                    return None;
                }
                let tau_p = s_zy / s_zw;
                let inv_a = nf / s_zw;
                let mut rho = Vec::with_capacity(n_node);
                let mut rho_sq = 0.0_f64;
                for ((&dzi, &dwi), &dyi) in dz.iter().zip(dw.iter()).zip(dy.iter()) {
                    let r = dzi * (dyi - tau_p * dwi) * inv_a;
                    rho_sq += r * r;
                    rho.push(r);
                }
                let rho_scale = nf * (self.root_y_ss / self.root_w_ss);
                if rho_sq <= 64.0 * f64::EPSILON * rho_scale {
                    return None;
                }
                Some(PseudoOutcomeStats {
                    rho,
                    rho_sq,
                    aux_dw: Some(dw),
                    aux_dz: Some(dz),
                })
            }
            GrfSplitMode::Quantile { .. } => None,
        }
    }

    fn find_best_gradient_split(
        &mut self,
        indices: &[usize],
        min_child: usize,
    ) -> Option<(usize, f64)> {
        let PseudoOutcomeStats {
            rho,
            rho_sq,
            aux_dw,
            aux_dz,
        } = self.compute_pseudo_outcomes(indices)?;
        let score_tol = 64.0 * f64::EPSILON * rho_sq;
        let var_z_tol = 64.0 * f64::EPSILON * self.root_z_ss;
        let var_w_tol = 64.0 * f64::EPSILON * self.root_w_ss;
        let n_node = indices.len();
        let p = self.x.ncols;
        let candidate_features: Vec<usize> = if self.mtry < p {
            self.rng
                .sample_indices_without_replacement(p, self.mtry)
                .unwrap_or_else(|_| (0..p).collect())
        } else {
            (0..p).collect()
        };

        let total_w2: f64 = aux_dw
            .as_ref()
            .map_or(0.0, |dw| dw.iter().map(|&v| v * v).sum());
        let total_z2: f64 = aux_dz
            .as_ref()
            .map_or(0.0, |dz| dz.iter().map(|&v| v * v).sum());

        let mut best_score = 0.0_f64;
        let mut best_split: Option<(usize, f64)> = None;

        for feat in candidate_features {
            let col = &self.x.cols[feat];
            self.scratch_pairs.clear();
            // Store (x_value, local_pos) so rho/dw/dz lookup is O(1) contiguous!
            for (local_pos, &obs) in indices.iter().enumerate() {
                self.scratch_pairs.push((col[obs], local_pos));
            }
            self.scratch_pairs
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            if self.scratch_pairs[0].0 >= self.scratch_pairs[n_node - 1].0 {
                continue;
            }

            let mut sum_rho_l = 0.0_f64;
            let mut sum_dw_l = 0.0_f64;
            let mut sum_dw2_l = 0.0_f64;
            let mut sum_dz_l = 0.0_f64;
            let mut sum_dz2_l = 0.0_f64;

            for k in 0..(n_node - 1) {
                let (xk, local_pos) = self.scratch_pairs[k];
                sum_rho_l += rho[local_pos];
                if let Some(ref dw) = aux_dw {
                    let v = dw[local_pos];
                    sum_dw_l += v;
                    sum_dw2_l += v * v;
                }
                if let Some(ref dz) = aux_dz {
                    let v = dz[local_pos];
                    sum_dz_l += v;
                    sum_dz2_l += v * v;
                }

                let n_l = k + 1;
                let n_r = n_node - n_l;
                if n_l < min_child || n_r < min_child {
                    continue;
                }
                let x_next = self.scratch_pairs[k + 1].0;
                if xk >= x_next {
                    continue;
                }

                let nl_f = n_l as f64;
                let nr_f = n_r as f64;

                // Enforce non-degenerate treatment/instrument variation in both children.
                if aux_dz.is_some() {
                    let var_zl = sum_dz2_l - (sum_dz_l * sum_dz_l) / nl_f;
                    let var_zr = (total_z2 - sum_dz2_l) - (sum_dz_l * sum_dz_l) / nr_f;
                    if var_zl <= var_z_tol || var_zr <= var_z_tol {
                        continue;
                    }
                } else if aux_dw.is_some() {
                    let var_wl = sum_dw2_l - (sum_dw_l * sum_dw_l) / nl_f;
                    let var_wr = (total_w2 - sum_dw2_l) - (sum_dw_l * sum_dw_l) / nr_f;
                    if var_wl <= var_w_tol || var_wr <= var_w_tol {
                        continue;
                    }
                }

                // Exact ATW (2019) Eq. 11 pseudo-outcome heterogeneity score (sum(rho) == 0).
                let score = (sum_rho_l * sum_rho_l) * (1.0 / nl_f + 1.0 / nr_f);
                if score > best_score + score_tol {
                    best_score = score;
                    best_split = Some((feat, midpoint(xk, x_next)));
                }
            }
        }
        best_split
    }

    /// Exact Athey–Tibshirani–Wager (2019) Section 5 relabeled multi-quantile split finder.
    fn find_best_quantile_split(
        &mut self,
        indices: &[usize],
        y: &[f64],
        split_quantiles: &[f64],
        min_child: usize,
    ) -> Option<(usize, f64)> {
        let n_node = indices.len();
        let mut sorted_y: Vec<f64> = indices.iter().map(|&i| y[i]).collect();
        sorted_y.sort_by(f64::total_cmp);
        if sorted_y[0] >= sorted_y[n_node - 1] {
            return None;
        }

        let cutoffs: Vec<f64> = split_quantiles
            .iter()
            .map(|&q| {
                let pos = ((q * ((n_node - 1) as f64)).round() as usize).min(n_node - 1);
                sorted_y[pos]
            })
            .collect();

        let n_classes = cutoffs.len() + 1;
        let mut labels = Vec::with_capacity(n_node);
        let mut total_counts = vec![0usize; n_classes];
        for &obs in indices {
            let yi = y[obs];
            let cls = cutoffs.iter().filter(|&&c| yi > c).count();
            labels.push(cls);
            total_counts[cls] += 1;
        }

        let parent_score: f64 = total_counts
            .iter()
            .map(|&c| (c as f64) * (c as f64))
            .sum::<f64>()
            / (n_node as f64);

        let p = self.x.ncols;
        let candidate_features: Vec<usize> = if self.mtry < p {
            self.rng
                .sample_indices_without_replacement(p, self.mtry)
                .unwrap_or_else(|_| (0..p).collect())
        } else {
            (0..p).collect()
        };

        let mut best_gain = 0.0_f64;
        let mut best_split: Option<(usize, f64)> = None;
        let mut left_counts = vec![0usize; n_classes];

        for feat in candidate_features {
            let col = &self.x.cols[feat];
            self.scratch_pairs.clear();
            for (local_pos, &obs) in indices.iter().enumerate() {
                self.scratch_pairs.push((col[obs], local_pos));
            }
            self.scratch_pairs
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            if self.scratch_pairs[0].0 >= self.scratch_pairs[n_node - 1].0 {
                continue;
            }

            left_counts.fill(0);
            for k in 0..(n_node - 1) {
                let (xk, local_pos) = self.scratch_pairs[k];
                left_counts[labels[local_pos]] += 1;

                let n_l = k + 1;
                let n_r = n_node - n_l;
                if n_l < min_child || n_r < min_child {
                    continue;
                }
                let x_next = self.scratch_pairs[k + 1].0;
                if xk >= x_next {
                    continue;
                }

                let mut sq_l = 0.0_f64;
                let mut sq_r = 0.0_f64;
                for c in 0..n_classes {
                    let lc = left_counts[c] as f64;
                    let rc = (total_counts[c] - left_counts[c]) as f64;
                    sq_l += lc * lc;
                    sq_r += rc * rc;
                }
                let gain = sq_l / (n_l as f64) + sq_r / (n_r as f64) - parent_score;
                if gain > best_gain + 1e-15 {
                    best_gain = gain;
                    best_split = Some((feat, midpoint(xk, x_next)));
                }
            }
        }
        best_split
    }
}

/// Bottom-up honest pruning for GRF: collapses any internal node whose left or right child
/// contains zero honest $I_2$ estimation observations.
fn prune_empty_grf_leaves(nodes: &mut [TreeNode], x: &ColumnMajorFeatures, est_indices: &[usize]) {
    let m = nodes.len();
    let mut counts = vec![0usize; m];
    for &obs in est_indices {
        let leaf = traverse_col_row(nodes, x, obs);
        counts[leaf] += 1;
    }
    for node_id in (0..m).rev() {
        if nodes[node_id].feature.is_some() {
            let l = nodes[node_id].left;
            let r = nodes[node_id].right;
            counts[node_id] = counts[l] + counts[r];
            if counts[l] == 0 || counts[r] == 0 {
                nodes[node_id].feature = None;
                nodes[node_id].left = 0;
                nodes[node_id].right = 0;
            }
        }
        nodes[node_id].n_samples = counts[node_id];
        nodes[node_id].n_weighted = counts[node_id] as f64;
    }
}

/// Internal ensemble core shared across all 4 GRF forest estimators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GrfForestCore {
    n_features: usize,
    n_train: usize,
    trees: Vec<Vec<TreeNode>>,
    leaf_tables: Vec<TreeLeafTable>,
    group_sizes: Vec<usize>,
    variable_importances: Vec<f64>,
    config: GrfConfig,
}

impl GrfForestCore {
    fn fit(
        cols: &ColumnMajorFeatures,
        mode: &GrfSplitMode<'_>,
        config: &GrfConfig,
    ) -> SoResult<Self> {
        let n = cols.nrows;
        let p = cols.ncols;
        config.validate(n, p)?;
        let mtry = config.resolve_mtry(p);
        let (n_groups, group_sizes) = config.resolve_groups();

        let half_n = (n / 2).max(4);
        let target_sub_n = (((n as f64) * config.sample_fraction).round() as usize).clamp(4, n);
        let group_streams = SoRng::seed(config.seed).split_streams(n_groups);

        // Pre-draw deterministic half-samples per BLB group, then build all trees in parallel.
        struct TreeTask {
            rng: SoRng,
            pool: Vec<usize>,
            sub_n: usize,
        }

        let mut tasks = Vec::with_capacity(config.n_trees);
        for (g_idx, (mut g_rng, &g_size)) in group_streams
            .into_iter()
            .zip(group_sizes.iter())
            .enumerate()
        {
            let pool: Vec<usize> = if n_groups >= 2 {
                g_rng.sample_indices_without_replacement(n, half_n)?
            } else {
                (0..n).collect()
            };
            let sub_n = target_sub_n.min(pool.len()).max(4);
            let tree_rngs = g_rng.split_streams(g_size);
            for (local_b, t_rng) in tree_rngs.into_iter().enumerate() {
                let _ = (g_idx, local_b);
                tasks.push(TreeTask {
                    rng: t_rng,
                    pool: pool.clone(),
                    sub_n,
                });
            }
        }

        let built: Vec<SoResult<BuiltGrfTree>> = tasks
            .into_par_iter()
            .map(|mut task| {
                let mut sub = if task.sub_n < task.pool.len() {
                    let chosen = task
                        .rng
                        .sample_indices_without_replacement(task.pool.len(), task.sub_n)?;
                    chosen.into_iter().map(|i| task.pool[i]).collect::<Vec<_>>()
                } else {
                    let mut all = task.pool;
                    task.rng.shuffle(&mut all);
                    all
                };

                let (mut struct_idx, est_idx): (Vec<usize>, Vec<usize>) = if config.honesty {
                    let n_split = (((sub.len() as f64) * config.honesty_fraction).round() as usize)
                        .clamp(2, sub.len() - 2);
                    let est = sub.split_off(n_split);
                    (sub, est)
                } else {
                    let est = sub.clone();
                    (sub, est)
                };

                let (root_y_ss, root_w_ss, root_z_ss) = match mode {
                    GrfSplitMode::Regression { y } | GrfSplitMode::Quantile { y, .. } => {
                        (indexed_centered_ss(y, &struct_idx), 0.0, 0.0)
                    }
                    GrfSplitMode::Causal { y_tilde, w_tilde } => (
                        indexed_centered_ss(y_tilde, &struct_idx),
                        indexed_centered_ss(w_tilde, &struct_idx),
                        0.0,
                    ),
                    GrfSplitMode::Iv {
                        y_tilde,
                        w_tilde,
                        z_tilde,
                    } => (
                        indexed_centered_ss(y_tilde, &struct_idx),
                        indexed_centered_ss(w_tilde, &struct_idx),
                        indexed_centered_ss(z_tilde, &struct_idx),
                    ),
                };

                let mut builder = GrfTreeBuilder {
                    x: cols,
                    mode,
                    config,
                    mtry,
                    root_y_ss,
                    root_w_ss,
                    root_z_ss,
                    nodes: Vec::with_capacity(64),
                    depth_weighted_splits: vec![0.0_f64; p],
                    scratch_pairs: Vec::with_capacity(struct_idx.len()),
                    rng: &mut task.rng,
                };
                let _ = builder.build_node(&mut struct_idx, 0);
                let mut nodes = builder.nodes;
                if config.honesty {
                    prune_empty_grf_leaves(&mut nodes, cols, &est_idx);
                }
                let leaf_table = TreeLeafTable::build(&nodes, cols, &est_idx, None);
                Ok(BuiltGrfTree {
                    nodes,
                    leaf_table,
                    importances: builder.depth_weighted_splits,
                })
            })
            .collect();

        let mut trees = Vec::with_capacity(config.n_trees);
        let mut leaf_tables = Vec::with_capacity(config.n_trees);
        let mut imp_acc = vec![0.0_f64; p];

        for item in built {
            let tree = item?;
            for (slot, &v) in imp_acc.iter_mut().zip(tree.importances.iter()) {
                *slot += v;
            }
            trees.push(tree.nodes);
            leaf_tables.push(tree.leaf_table);
        }
        normalize_importances(&mut imp_acc);

        Ok(Self {
            n_features: p,
            n_train: n,
            trees,
            leaf_tables,
            group_sizes,
            variable_importances: imp_acc,
            config: config.clone(),
        })
    }

    fn forest_weights(&self, x_query: MatRef<'_, f64>) -> SparseForestWeights {
        compute_sparse_forest_weights(&self.trees, &self.leaf_tables, self.n_train, x_query)
    }

    /// Compute the Bootstrap-of-Little-Bags (BLB) debiased half-sample standard error from
    /// per-tree linearized influence scores `psi_per_tree` (length == `self.trees.len()`).
    fn blb_std_error(&self, psi_per_tree: &[f64]) -> f64 {
        let g = self.group_sizes.len();
        if g < 2 {
            // Single-group fallback: standard error of tree mean.
            let b = psi_per_tree.len();
            if b <= 1 {
                return 0.0;
            }
            let mean = psi_per_tree.iter().sum::<f64>() / (b as f64);
            let var = psi_per_tree
                .iter()
                .map(|&v| (v - mean).powi(2))
                .sum::<f64>()
                / ((b - 1) as f64);
            return (var / (b as f64)).sqrt();
        }

        let mut group_means = Vec::with_capacity(g);
        let mut v_within_acc = 0.0_f64;
        let mut offset = 0usize;

        for &ell in &self.group_sizes {
            let slice = &psi_per_tree[offset..(offset + ell)];
            offset += ell;
            let ell_f = ell as f64;
            let g_mean = slice.iter().sum::<f64>() / ell_f;
            group_means.push(g_mean);
            if ell >= 2 {
                let s2: f64 =
                    slice.iter().map(|&v| (v - g_mean).powi(2)).sum::<f64>() / (ell_f - 1.0);
                v_within_acc += s2 / ell_f;
            }
        }

        let g_f = g as f64;
        let grand_mean = group_means.iter().sum::<f64>() / g_f;
        let v_total = group_means
            .iter()
            .map(|&m| (m - grand_mean).powi(2))
            .sum::<f64>()
            / (g_f - 1.0);
        let v_within = v_within_acc / g_f;

        // Exact half-sample variance + finite-B Monte Carlo component:
        // E[V_total] = Var(theta) + V_within, while finite-B forest adds V_within / G.
        let debiased = v_total - ((g_f - 1.0) / g_f) * v_within;
        let variance = if debiased > 0.0 {
            debiased
        } else {
            (v_total / g_f).max(0.0)
        };
        variance.sqrt()
    }
}

fn build_grf_prediction(
    estimates: Vec<f64>,
    std_errors: Vec<f64>,
    alpha: f64,
) -> SoResult<GrfPrediction> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "GRF confidence interval `alpha` must lie strictly in (0, 1), got {alpha}"
        )));
    }
    let z = norm_ppf(1.0 - 0.5 * alpha);
    let mut conf_int = Vec::with_capacity(estimates.len());
    for (&est, &se) in estimates.iter().zip(std_errors.iter()) {
        let half = z * se.max(0.0);
        conf_int.push(ConfInt::new(est - half, est + half, 1.0 - alpha)?);
    }
    Ok(GrfPrediction {
        estimates,
        std_errors,
        conf_int,
    })
}

/// Deterministic K-fold cross-fitting helper for internal GRF nuisance orthogonalization.
fn cross_fit_nuisance(
    x: MatRef<'_, f64>,
    target: &[f64],
    learner: &dyn RegressorFactory,
    n_folds: usize,
    seed: u64,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let folds_k = n_folds.min(n).max(2);
    let mut rng = SoRng::seed(seed);
    let folds = rng.kfold_indices(n, folds_k)?;
    let fold_seeds = rng.split_streams(folds_k);

    let fold_preds: Vec<SoResult<Vec<(usize, f64)>>> = folds
        .iter()
        .zip(fold_seeds.iter())
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(val_rows, fold_rng)| {
            let mut is_val = vec![false; n];
            for &idx in val_rows {
                is_val[idx] = true;
            }
            let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
            let x_tr = subset_mat(x, &train_rows);
            let y_tr = subset_slice(target, &train_rows);
            let fitted = learner.fit(x_tr.as_ref(), &y_tr, None, fold_rng.seed_value())?;
            let x_val = subset_mat(x, val_rows);
            let preds = fitted.predict(x_val.as_ref())?;
            Ok(val_rows.iter().copied().zip(preds).collect())
        })
        .collect();

    let mut out = vec![0.0_f64; n];
    for res in fold_preds {
        for (idx, val) in res? {
            out[idx] = val;
        }
    }
    Ok(out)
}

fn default_grf_nuisance_learner() -> RandomForestRegressorFactory {
    let mut cfg = ForestConfig::honest(100);
    cfg.min_samples_leaf = 5;
    cfg.max_depth = 10;
    RandomForestRegressorFactory::new(cfg)
}

// ============================================================================
// 1. GrfRegressionForest
// ============================================================================

/// Generalized Random Forest for conditional mean regression with Athey–Imbens honesty
/// and Bootstrap-of-Little-Bags (BLB) pointwise standard errors & confidence intervals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrfRegressionForest {
    core: GrfForestCore,
    y_train: Vec<f64>,
}

impl GrfRegressionForest {
    /// Fit a GRF Regression Forest on `(x, y)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimensions, or hyperparameters.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], config: &GrfConfig) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfRegressionForest::fit y".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        config.validate(n, p)?;

        let cols = ColumnMajorFeatures::from_mat(x);
        let mode = GrfSplitMode::Regression { y };
        let core = GrfForestCore::fit(&cols, &mode, config)?;
        Ok(Self {
            core,
            y_train: y.to_vec(),
        })
    }

    /// Predict conditional mean $\hat{\mu}(x) = \sum_i \alpha_i(x) Y_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("GrfRegressionForest::predict", x, self.core.n_features)?;
        let inv_b = 1.0 / (self.core.trees.len() as f64);
        let preds: Vec<f64> = (0..x.nrows())
            .into_par_iter()
            .map(|q| {
                let mut est = 0.0_f64;
                for (nodes, table) in self.core.trees.iter().zip(self.core.leaf_tables.iter()) {
                    let leaf = traverse_mat_row(nodes, x, q);
                    let mut leaf_mean = 0.0_f64;
                    for &(obs_idx, w) in table.leaf_entries(leaf) {
                        leaf_mean += w * self.y_train[obs_idx];
                    }
                    est += leaf_mean;
                }
                est * inv_b
            })
            .collect();
        Ok(preds)
    }

    /// Predict conditional mean with pointwise BLB standard errors and `(1 - alpha)` CIs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `alpha`, column mismatch, or non-finite inputs.
    pub fn predict_with_se(&self, x: MatRef<'_, f64>, alpha: f64) -> SoResult<GrfPrediction> {
        validate_predict_x(
            "GrfRegressionForest::predict_with_se",
            x,
            self.core.n_features,
        )?;
        let n_trees = self.core.trees.len();
        let inv_b = 1.0 / (n_trees as f64);

        let pairs: Vec<(f64, f64)> = (0..x.nrows())
            .into_par_iter()
            .map(|q| {
                let mut tree_vals = Vec::with_capacity(n_trees);
                let mut sum = 0.0_f64;
                for (nodes, table) in self.core.trees.iter().zip(self.core.leaf_tables.iter()) {
                    let leaf = traverse_mat_row(nodes, x, q);
                    let mut leaf_mean = 0.0_f64;
                    for &(obs_idx, w) in table.leaf_entries(leaf) {
                        leaf_mean += w * self.y_train[obs_idx];
                    }
                    tree_vals.push(leaf_mean);
                    sum += leaf_mean;
                }
                let est = sum * inv_b;
                for v in &mut tree_vals {
                    *v -= est;
                }
                let se = self.core.blb_std_error(&tree_vals);
                (est, se)
            })
            .collect();

        let (estimates, std_errors): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
        build_grf_prediction(estimates, std_errors, alpha)
    }

    /// Compute sparse normalized observation weights $\alpha_i(x)$ for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        validate_predict_x(
            "GrfRegressionForest::forest_weights",
            x,
            self.core.n_features,
        )?;
        Ok(self.core.forest_weights(x))
    }

    /// Depth-weighted normalized variable importances.
    #[must_use]
    pub fn variable_importances(&self) -> &[f64] {
        &self.core.variable_importances
    }

    /// Number of trees in the fitted forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.trees.len()
    }
}

impl Predictor for GrfRegressionForest {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

// ============================================================================
// 2. GrfQuantileForest
// ============================================================================

/// Generalized Random Forest for conditional quantiles using relabeled multi-quantile
/// splitting and exact forest-weighted conditional CDF inversion (ATW 2019, Section 5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrfQuantileForest {
    core: GrfForestCore,
    y_train: Vec<f64>,
    split_quantiles: Vec<f64>,
}

impl GrfQuantileForest {
    /// Fit a GRF Quantile Forest on `(x, y)` using target `split_quantiles` (default `[0.1, 0.5, 0.9]`
    /// if `None`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimensions, quantile levels outside `(0, 1)`, or config.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        split_quantiles: Option<&[f64]>,
        config: &GrfConfig,
    ) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfQuantileForest::fit y".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        config.validate(n, p)?;

        let mut qs: Vec<f64> = match split_quantiles {
            Some(slice) => {
                if slice.is_empty() {
                    return Err(SoError::InvalidInput(
                        "GrfQuantileForest requires non-empty `split_quantiles`".to_owned(),
                    ));
                }
                for &q in slice {
                    if !q.is_finite() || q <= 0.0 || q >= 1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GrfQuantileForest split quantile must lie in (0, 1), got {q}"
                        )));
                    }
                }
                slice.to_vec()
            }
            None => vec![0.1, 0.5, 0.9],
        };
        qs.sort_by(f64::total_cmp);
        qs.dedup();

        let cols = ColumnMajorFeatures::from_mat(x);
        let mode = GrfSplitMode::Quantile {
            y,
            split_quantiles: &qs,
        };
        let core = GrfForestCore::fit(&cols, &mode, config)?;
        Ok(Self {
            core,
            y_train: y.to_vec(),
            split_quantiles: qs,
        })
    }

    /// Predict conditional quantiles $\hat{Q}_\tau(x)$ for every row of `x` and every $\tau \in \text{taus}$,
    /// returning an `(x.nrows(), taus.len())` matrix guaranteed monotonically non-decreasing in $\tau$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/invalid `taus`, column mismatch, or non-finite inputs.
    pub fn predict_quantiles(&self, x: MatRef<'_, f64>, taus: &[f64]) -> SoResult<Mat<f64>> {
        validate_predict_x(
            "GrfQuantileForest::predict_quantiles",
            x,
            self.core.n_features,
        )?;
        if taus.is_empty() {
            return Err(SoError::InvalidInput(
                "GrfQuantileForest::predict_quantiles requires at least one quantile `tau`"
                    .to_owned(),
            ));
        }
        for &tau in taus {
            validate_probability("GrfQuantileForest::tau", tau)?;
        }

        let weights = self.core.forest_weights(x);
        let n_q = x.nrows();
        let k = taus.len();

        let rows: Vec<Vec<f64>> = (0..n_q)
            .into_par_iter()
            .map(|q| {
                let entries = weights.row(q);
                let mut pairs: Vec<(f64, f64)> = entries
                    .iter()
                    .map(|&(obs_idx, w)| (self.y_train[obs_idx], w))
                    .collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

                let mut out_row = Vec::with_capacity(k);
                for &tau in taus {
                    let mut cum = 0.0_f64;
                    let mut val = pairs.last().map_or(0.0, |&(y_v, _)| y_v);
                    for &(y_v, w) in &pairs {
                        cum += w;
                        if cum >= tau {
                            val = y_v;
                            break;
                        }
                    }
                    out_row.push(val);
                }
                out_row
            })
            .collect();

        Ok(Mat::from_fn(n_q, k, |i, j| rows[i][j]))
    }

    /// Compute sparse normalized observation weights $\alpha_i(x)$ for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        validate_predict_x("GrfQuantileForest::forest_weights", x, self.core.n_features)?;
        Ok(self.core.forest_weights(x))
    }

    /// Quantile levels used during relabeled tree splitting.
    #[must_use]
    pub fn split_quantiles(&self) -> &[f64] {
        &self.split_quantiles
    }

    /// Depth-weighted normalized variable importances.
    #[must_use]
    pub fn variable_importances(&self) -> &[f64] {
        &self.core.variable_importances
    }
}

// ============================================================================
// 3. GrfCausalForest (Athey, Tibshirani & Wager 2019 Flagship CATE Forest)
// ============================================================================

/// Generalized Random Forest Causal Forest for heterogeneous Conditional Average Treatment
/// Effects (CATE) $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$ with Robinson orthogonal
/// gradient splitting, local weighted Robinson estimation, and BLB variance inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrfCausalForest {
    core: GrfForestCore,
    y_tilde: Vec<f64>,
    w_tilde: Vec<f64>,
    global_ate: f64,
    #[serde(default)]
    w_var_scale: f64,
    y_hat: Option<Vec<f64>>,
    w_hat: Option<Vec<f64>>,
}

impl GrfCausalForest {
    /// Fit a GRF Causal Forest directly on pre-orthogonalized residuals
    /// $(\tilde{Y}_i, \tilde{W}_i) = (Y_i - \hat{m}(X_i), W_i - \hat{e}(X_i))$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero treatment variation,
    /// or invalid hyperparameters.
    pub fn fit_orthogonalized(
        x: MatRef<'_, f64>,
        y_tilde: &[f64],
        w_tilde: &[f64],
        config: &GrfConfig,
    ) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        if y_tilde.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfCausalForest::fit_orthogonalized y_tilde".to_owned(),
                expected: n,
                actual: y_tilde.len(),
            });
        }
        if w_tilde.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfCausalForest::fit_orthogonalized w_tilde".to_owned(),
                expected: n,
                actual: w_tilde.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y_tilde", y_tilde)?;
        validate_finite_slice("w_tilde", w_tilde)?;
        config.validate(n, p)?;

        let nf = n as f64;
        let w_mean = w_tilde.iter().sum::<f64>() / nf;
        let y_mean = y_tilde.iter().sum::<f64>() / nf;
        let mut s_ww = 0.0_f64;
        let mut s_wy = 0.0_f64;
        let mut w_sq_raw = 0.0_f64;
        for (&yi, &wi) in y_tilde.iter().zip(w_tilde.iter()) {
            let dw = wi - w_mean;
            s_ww += dw * dw;
            s_wy += dw * (yi - y_mean);
            w_sq_raw += wi * wi;
        }
        if !s_ww.is_finite() || s_ww <= 0.0 || s_ww <= 64.0 * f64::EPSILON * w_sq_raw {
            return Err(SoError::SingularMatrix(
                "GrfCausalForest: orthogonalized treatment `w_tilde` has zero variance".to_owned(),
            ));
        }
        let global_ate = s_wy / s_ww;
        let w_var_scale = s_ww / nf;

        let cols = ColumnMajorFeatures::from_mat(x);
        let mode = GrfSplitMode::Causal { y_tilde, w_tilde };
        let core = GrfForestCore::fit(&cols, &mode, config)?;
        Ok(Self {
            core,
            y_tilde: y_tilde.to_vec(),
            w_tilde: w_tilde.to_vec(),
            global_ate,
            w_var_scale,
            y_hat: None,
            w_hat: None,
        })
    }

    /// Fit a GRF Causal Forest on raw `(x, y, w)` with automatic 5-fold cross-fitted honest
    /// random-forest nuisance orthogonalization for $\hat{m}(X) = \mathbb{E}[Y \mid X]$ and
    /// $\hat{e}(X) = \mathbb{E}[W \mid X]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimensions, zero residual treatment variation,
    /// or invalid hyperparameters.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], w: &[f64], config: &GrfConfig) -> SoResult<Self> {
        let nuisance = default_grf_nuisance_learner();
        Self::fit_with_nuisance(x, y, w, &nuisance, &nuisance, 5, config)
    }

    /// Fit a GRF Causal Forest on raw `(x, y, w)` using caller-supplied [`RegressorFactory`]
    /// nuisance learners for $\hat{m}(X)$ and $\hat{e}(X)$ across `n_folds` deterministic cross-fit folds.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, nuisance fitting failure, or zero residual treatment variation.
    pub fn fit_with_nuisance(
        x: MatRef<'_, f64>,
        y: &[f64],
        w: &[f64],
        y_learner: &dyn RegressorFactory,
        w_learner: &dyn RegressorFactory,
        n_folds: usize,
        config: &GrfConfig,
    ) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfCausalForest::fit y".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        if w.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfCausalForest::fit w".to_owned(),
                expected: n,
                actual: w.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        validate_finite_slice("w", w)?;
        config.validate(n, p)?;

        let rng = SoRng::seed(config.seed);
        let y_seed = rng.split_stream(0xA11C_E001).seed_value();
        let w_seed = rng.split_stream(0xA11C_E002).seed_value();

        let y_hat = cross_fit_nuisance(x, y, y_learner, n_folds, y_seed)?;
        let w_hat = cross_fit_nuisance(x, w, w_learner, n_folds, w_seed)?;

        let y_tilde: Vec<f64> = y
            .iter()
            .zip(y_hat.iter())
            .map(|(&yi, &mh)| yi - mh)
            .collect();
        let w_tilde: Vec<f64> = w
            .iter()
            .zip(w_hat.iter())
            .map(|(&wi, &eh)| wi - eh)
            .collect();

        let mut forest = Self::fit_orthogonalized(x, &y_tilde, &w_tilde, config)?;
        forest.y_hat = Some(y_hat);
        forest.w_hat = Some(w_hat);
        Ok(forest)
    }

    /// Solve the exact forest-weighted local Robinson estimating equation and per-tree linearized
    /// influence scores for query row `q`.
    fn eval_query_row(&self, x: MatRef<'_, f64>, q: usize, compute_se: bool) -> (f64, f64) {
        let n_trees = self.core.trees.len();
        let inv_b = 1.0 / (n_trees as f64);

        let mut leaf_ids = Vec::with_capacity(n_trees);
        let mut weights_map: BTreeMap<usize, f64> = BTreeMap::new();
        for (nodes, table) in self.core.trees.iter().zip(self.core.leaf_tables.iter()) {
            let leaf = traverse_mat_row(nodes, x, q);
            leaf_ids.push(leaf);
            for &(obs_idx, w_leaf) in table.leaf_entries(leaf) {
                *weights_map.entry(obs_idx).or_insert(0.0) += w_leaf * inv_b;
            }
        }

        let mut w_bar = 0.0_f64;
        let mut y_bar = 0.0_f64;
        for (&obs_idx, &alpha_i) in &weights_map {
            w_bar += alpha_i * self.w_tilde[obs_idx];
            y_bar += alpha_i * self.y_tilde[obs_idx];
        }

        let mut denom = 0.0_f64;
        let mut numer = 0.0_f64;
        for (&obs_idx, &alpha_i) in &weights_map {
            let dw = self.w_tilde[obs_idx] - w_bar;
            let dy = self.y_tilde[obs_idx] - y_bar;
            denom += alpha_i * dw * dw;
            numer += alpha_i * dw * dy;
        }

        if denom <= 0.0 || denom <= 64.0 * f64::EPSILON * self.w_var_scale {
            return (self.global_ate, 0.0);
        }
        let tau_hat = numer / denom;

        if !compute_se {
            return (tau_hat, 0.0);
        }

        // Per-tree linearized influence score at tau_hat:
        // psi_b(x) = (1 / A(x)) * sum_{i in L_b(x)} alpha_{b,i}(x) * dw_i * (dy_i - tau_hat * dw_i).
        let mut psi_trees = Vec::with_capacity(n_trees);
        for (&leaf, table) in leaf_ids.iter().zip(self.core.leaf_tables.iter()) {
            let mut score_b = 0.0_f64;
            for &(obs_idx, w_leaf) in table.leaf_entries(leaf) {
                let dw = self.w_tilde[obs_idx] - w_bar;
                let dy = self.y_tilde[obs_idx] - y_bar;
                score_b += w_leaf * dw * (dy - tau_hat * dw);
            }
            psi_trees.push(score_b / denom);
        }

        let se = self.core.blb_std_error(&psi_trees);
        (tau_hat, se)
    }

    /// Predict heterogeneous CATE $\hat{\tau}(x)$ for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("GrfCausalForest::predict", x, self.core.n_features)?;
        let out: Vec<f64> = (0..x.nrows())
            .into_par_iter()
            .map(|q| self.eval_query_row(x, q, false).0)
            .collect();
        Ok(out)
    }

    /// Predict heterogeneous CATE $\hat{\tau}(x)$ paired with BLB standard errors and
    /// `(1 - alpha)` confidence intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `alpha`, column mismatch, or non-finite inputs.
    pub fn predict_with_se(&self, x: MatRef<'_, f64>, alpha: f64) -> SoResult<GrfPrediction> {
        validate_predict_x("GrfCausalForest::predict_with_se", x, self.core.n_features)?;
        let pairs: Vec<(f64, f64)> = (0..x.nrows())
            .into_par_iter()
            .map(|q| self.eval_query_row(x, q, true))
            .collect();
        let (estimates, std_errors): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
        build_grf_prediction(estimates, std_errors, alpha)
    }

    /// Compute sparse normalized observation weights $\alpha_i(x)$ for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        validate_predict_x("GrfCausalForest::forest_weights", x, self.core.n_features)?;
        Ok(self.core.forest_weights(x))
    }

    /// Depth-weighted normalized variable importances.
    #[must_use]
    pub fn variable_importances(&self) -> &[f64] {
        &self.core.variable_importances
    }

    /// Global Robinson ATE computed over the orthogonalized training sample.
    #[must_use]
    pub fn global_ate(&self) -> f64 {
        self.global_ate
    }

    /// Cross-fitted outcome nuisance predictions $\hat{m}(X_i)$ (present when fit from raw `(y, w)`).
    #[must_use]
    pub fn y_hat(&self) -> Option<&[f64]> {
        self.y_hat.as_deref()
    }

    /// Cross-fitted treatment propensity predictions $\hat{e}(X_i)$ (present when fit from raw `(y, w)`).
    #[must_use]
    pub fn w_hat(&self) -> Option<&[f64]> {
        self.w_hat.as_deref()
    }

    /// Number of trees in the fitted forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.trees.len()
    }
}

impl Predictor for GrfCausalForest {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

// ============================================================================
// 4. GrfIvForest (Generalized Random Forest Instrumental Variable Forest)
// ============================================================================

/// Generalized Random Forest Instrumental Variable (IV) Forest for heterogeneous Local
/// Average Treatment Effects (LATE) under treatment endogeneity (ATW 2019, Section 7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GrfIvForest {
    core: GrfForestCore,
    y_tilde: Vec<f64>,
    w_tilde: Vec<f64>,
    z_tilde: Vec<f64>,
    global_late: f64,
    #[serde(default)]
    zw_cov_scale: f64,
}

impl GrfIvForest {
    /// Fit a GRF IV Forest directly on pre-orthogonalized residuals
    /// $(\tilde{Y}_i, \tilde{W}_i, \tilde{Z}_i)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero first stage,
    /// or invalid hyperparameters.
    pub fn fit_orthogonalized(
        x: MatRef<'_, f64>,
        y_tilde: &[f64],
        w_tilde: &[f64],
        z_tilde: &[f64],
        config: &GrfConfig,
    ) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        if y_tilde.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfIvForest::fit_orthogonalized y_tilde".to_owned(),
                expected: n,
                actual: y_tilde.len(),
            });
        }
        if w_tilde.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfIvForest::fit_orthogonalized w_tilde".to_owned(),
                expected: n,
                actual: w_tilde.len(),
            });
        }
        if z_tilde.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfIvForest::fit_orthogonalized z_tilde".to_owned(),
                expected: n,
                actual: z_tilde.len(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y_tilde", y_tilde)?;
        validate_finite_slice("w_tilde", w_tilde)?;
        validate_finite_slice("z_tilde", z_tilde)?;
        config.validate(n, p)?;

        let nf = n as f64;
        let z_mean = z_tilde.iter().sum::<f64>() / nf;
        let w_mean = w_tilde.iter().sum::<f64>() / nf;
        let y_mean = y_tilde.iter().sum::<f64>() / nf;
        let mut s_zw = 0.0_f64;
        let mut s_zy = 0.0_f64;
        let mut s_zz = 0.0_f64;
        let mut s_ww = 0.0_f64;
        let mut z_sq_raw = 0.0_f64;
        let mut w_sq_raw = 0.0_f64;
        for ((&yi, &wi), &zi) in y_tilde.iter().zip(w_tilde.iter()).zip(z_tilde.iter()) {
            let dz = zi - z_mean;
            let dw = wi - w_mean;
            s_zw += dz * dw;
            s_zy += dz * (yi - y_mean);
            s_zz += dz * dz;
            s_ww += dw * dw;
            z_sq_raw += zi * zi;
            w_sq_raw += wi * wi;
        }
        if !s_zw.is_finite()
            || s_zz <= 0.0
            || s_ww <= 0.0
            || s_zz <= 64.0 * f64::EPSILON * z_sq_raw
            || s_ww <= 64.0 * f64::EPSILON * w_sq_raw
            || s_zw.abs() <= 64.0 * f64::EPSILON * (s_zz * s_ww).sqrt()
        {
            return Err(SoError::SingularMatrix(
                "GrfIvForest: orthogonalized instrument `z_tilde` has zero covariance with `w_tilde`"
                    .to_owned(),
            ));
        }
        let global_late = s_zy / s_zw;
        let zw_cov_scale = s_zw.abs() / nf;

        let cols = ColumnMajorFeatures::from_mat(x);
        let mode = GrfSplitMode::Iv {
            y_tilde,
            w_tilde,
            z_tilde,
        };
        let core = GrfForestCore::fit(&cols, &mode, config)?;
        Ok(Self {
            core,
            y_tilde: y_tilde.to_vec(),
            w_tilde: w_tilde.to_vec(),
            z_tilde: z_tilde.to_vec(),
            global_late,
            zw_cov_scale,
        })
    }

    /// Fit a GRF IV Forest on raw `(x, y, w, z)` with automatic 5-fold cross-fitted nuisance
    /// orthogonalization for $\mathbb{E}[Y \mid X]$, $\mathbb{E}[W \mid X]$, and $\mathbb{E}[Z \mid X]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, dimensions, zero first stage, or invalid config.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        w: &[f64],
        z: &[f64],
        config: &GrfConfig,
    ) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        if y.len() != n || w.len() != n || z.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GrfIvForest::fit (y, w, z)".to_owned(),
                expected: n,
                actual: if y.len() != n {
                    y.len()
                } else if w.len() != n {
                    w.len()
                } else {
                    z.len()
                },
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        validate_finite_slice("w", w)?;
        validate_finite_slice("z", z)?;
        config.validate(n, p)?;

        let nuisance = default_grf_nuisance_learner();
        let rng = SoRng::seed(config.seed);
        let y_hat = cross_fit_nuisance(x, y, &nuisance, 5, rng.split_stream(0x1F01).seed_value())?;
        let w_hat = cross_fit_nuisance(x, w, &nuisance, 5, rng.split_stream(0x1F02).seed_value())?;
        let z_hat = cross_fit_nuisance(x, z, &nuisance, 5, rng.split_stream(0x1F03).seed_value())?;

        let y_tilde: Vec<f64> = y.iter().zip(y_hat.iter()).map(|(&a, &b)| a - b).collect();
        let w_tilde: Vec<f64> = w.iter().zip(w_hat.iter()).map(|(&a, &b)| a - b).collect();
        let z_tilde: Vec<f64> = z.iter().zip(z_hat.iter()).map(|(&a, &b)| a - b).collect();
        Self::fit_orthogonalized(x, &y_tilde, &w_tilde, &z_tilde, config)
    }

    fn eval_query_row(&self, x: MatRef<'_, f64>, q: usize, compute_se: bool) -> (f64, f64) {
        let n_trees = self.core.trees.len();
        let inv_b = 1.0 / (n_trees as f64);

        let mut leaf_ids = Vec::with_capacity(n_trees);
        let mut weights_map: BTreeMap<usize, f64> = BTreeMap::new();
        for (nodes, table) in self.core.trees.iter().zip(self.core.leaf_tables.iter()) {
            let leaf = traverse_mat_row(nodes, x, q);
            leaf_ids.push(leaf);
            for &(obs_idx, w_leaf) in table.leaf_entries(leaf) {
                *weights_map.entry(obs_idx).or_insert(0.0) += w_leaf * inv_b;
            }
        }

        let mut z_bar = 0.0_f64;
        let mut w_bar = 0.0_f64;
        let mut y_bar = 0.0_f64;
        for (&obs_idx, &alpha_i) in &weights_map {
            z_bar += alpha_i * self.z_tilde[obs_idx];
            w_bar += alpha_i * self.w_tilde[obs_idx];
            y_bar += alpha_i * self.y_tilde[obs_idx];
        }

        let mut denom = 0.0_f64;
        let mut numer = 0.0_f64;
        for (&obs_idx, &alpha_i) in &weights_map {
            let dz = self.z_tilde[obs_idx] - z_bar;
            let dw = self.w_tilde[obs_idx] - w_bar;
            let dy = self.y_tilde[obs_idx] - y_bar;
            denom += alpha_i * dz * dw;
            numer += alpha_i * dz * dy;
        }

        if denom == 0.0 || denom.abs() <= 64.0 * f64::EPSILON * self.zw_cov_scale {
            return (self.global_late, 0.0);
        }
        let tau_hat = numer / denom;

        if !compute_se {
            return (tau_hat, 0.0);
        }

        let mut psi_trees = Vec::with_capacity(n_trees);
        for (&leaf, table) in leaf_ids.iter().zip(self.core.leaf_tables.iter()) {
            let mut score_b = 0.0_f64;
            for &(obs_idx, w_leaf) in table.leaf_entries(leaf) {
                let dz = self.z_tilde[obs_idx] - z_bar;
                let dw = self.w_tilde[obs_idx] - w_bar;
                let dy = self.y_tilde[obs_idx] - y_bar;
                score_b += w_leaf * dz * (dy - tau_hat * dw);
            }
            psi_trees.push(score_b / denom);
        }

        let se = self.core.blb_std_error(&psi_trees);
        (tau_hat, se)
    }

    /// Predict heterogeneous local Wald LATE $\hat{\tau}(x)$ for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("GrfIvForest::predict", x, self.core.n_features)?;
        let out: Vec<f64> = (0..x.nrows())
            .into_par_iter()
            .map(|q| self.eval_query_row(x, q, false).0)
            .collect();
        Ok(out)
    }

    /// Predict heterogeneous LATE $\hat{\tau}(x)$ paired with BLB standard errors and
    /// `(1 - alpha)` confidence intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `alpha`, column mismatch, or non-finite inputs.
    pub fn predict_with_se(&self, x: MatRef<'_, f64>, alpha: f64) -> SoResult<GrfPrediction> {
        validate_predict_x("GrfIvForest::predict_with_se", x, self.core.n_features)?;
        let pairs: Vec<(f64, f64)> = (0..x.nrows())
            .into_par_iter()
            .map(|q| self.eval_query_row(x, q, true))
            .collect();
        let (estimates, std_errors): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
        build_grf_prediction(estimates, std_errors, alpha)
    }

    /// Compute sparse normalized observation weights $\alpha_i(x)$ for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        validate_predict_x("GrfIvForest::forest_weights", x, self.core.n_features)?;
        Ok(self.core.forest_weights(x))
    }

    /// Global Wald LATE computed over the orthogonalized training sample.
    #[must_use]
    pub fn global_late(&self) -> f64 {
        self.global_late
    }

    /// Depth-weighted normalized variable importances.
    #[must_use]
    pub fn variable_importances(&self) -> &[f64] {
        &self.core.variable_importances
    }
}

impl Predictor for GrfIvForest {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}
