//! Generalized Random Forests (Athey, Tibshirani & Wager 2019, *Annals of Statistics*):
//! orthogonal gradient-based tree splitting via `arborsum-forest`'s
//! `ExactCustomForestBuilder` + `ExactSplitRule`, Athey–Imbens honest subsampling
//! (`TreeSampleSplit::Honest`) with bottom-up empty-$I_2$-leaf splicing, Bootstrap-of-Little-Bags
//! (BLB) half-sample variance estimation, and forest-weighted local estimating equations for
//! Regression, Quantile, Causal (CATE), and Instrumental Variable (IV / LATE) forests.

use std::collections::BTreeMap;

use arborsum_core::{ThreadPool, TreeEnsemble};
use arborsum_forest::{
    CustomFitError, ExactCustomForestBuilder, ExactSplitRule, MAX_FOREST_DEPTH, MaxFeatures,
    NodeSplitContext, NumericalSplitChoice, SortedNumericalFeature, TreeSampleSplit,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, validate_finite_slice, validate_probability};
use so_linalg::{Mat, MatRef, pow2_exponent, scale_by_pow2_exp, validate_finite_mat};
use so_special::norm_ppf;

use crate::arbor::{
    CsrLeafMembership, arbor_ensemble_serde, arbor_err, arbor_threads, feature_block,
    route_forest_leaves,
};
use crate::forest::{ForestConfig, RandomForestRegressorFactory, SparseForestWeights};
use crate::traits::{Predictor, RegressorFactory};
use crate::utils::{normalize_importances, subset_mat, subset_slice, validate_predict_x};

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
        if self.n_trees == 0 || u32::try_from(self.n_trees).is_err() {
            return Err(SoError::InvalidInput(format!(
                "GrfConfig::n_trees must lie in 1..={}, got {}",
                u32::MAX,
                self.n_trees
            )));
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

fn indexed_centered_ss_u32(values: &[f64], indices: &[u32]) -> f64 {
    if indices.len() <= 1 {
        return 0.0;
    }
    let first = values[indices[0] as usize];
    if indices.iter().all(|&i| values[i as usize] == first) {
        return 0.0;
    }
    let mean = indices.iter().map(|&i| values[i as usize]).sum::<f64>() / (indices.len() as f64);
    indices
        .iter()
        .map(|&i| {
            let d = values[i as usize] - mean;
            d * d
        })
        .sum()
}

/// Losslessly rescale a split-target slice by an exact power of two into `[1.0, 2.0)` only
/// when `max_abs` falls outside `[1e-100, 1e100]`, borrowing zero-copy otherwise.
fn scale_slice_pow2_if_extreme<'a>(v: &'a [f64], buf: &'a mut Vec<f64>) -> &'a [f64] {
    let max_abs = v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 || (1e-100..=1e100).contains(&max_abs) {
        return v;
    }
    let exp = -pow2_exponent(max_abs);
    buf.clear();
    buf.extend(v.iter().map(|&x| scale_by_pow2_exp(x, exp)));
    buf.as_slice()
}

/// Zero-allocation per-worker scratch workspace for [`GrfSplitRule`].
struct GrfNodeScratch {
    min_child: usize,
    node_best_score: f64,
    rho: Vec<f64>,
    rho_sq: f64,
    score_tol: f64,
    aux_dw: Vec<f64>,
    aux_dz: Vec<f64>,
    has_dw: bool,
    has_dz: bool,
    var_w_tol: f64,
    var_z_tol: f64,
    // Reverse-pass suffix accumulators for exact L<->R symmetry & cancellation-free child variance.
    suffix_rho: Vec<f64>,
    suffix_dw: Vec<f64>,
    suffix_dw2: Vec<f64>,
    suffix_dz: Vec<f64>,
    suffix_dz2: Vec<f64>,
    // Quantile multi-class relabeling state.
    sorted_y: Vec<f64>,
    cutoffs: Vec<f64>,
    labels: Vec<usize>,
    total_counts: Vec<usize>,
    left_counts: Vec<usize>,
    parent_score: f64,
}

/// Statically dispatched GRF split rule implementing [`ExactSplitRule`], operating strictly on
/// each tree's structure sample $I_1$ (`node.structure_rows`) with zero $I_2$ outcome leakage.
struct GrfSplitRule<'a> {
    mode: &'a GrfSplitMode<'a>,
    min_node_size: usize,
    alpha_imbalance: f64,
    /// Per-tree `(root_y_ss, root_w_ss, root_z_ss)` computed on each tree's root $I_1$.
    tree_root_ss: Vec<(f64, f64, f64)>,
}

impl ExactSplitRule for GrfSplitRule<'_> {
    type Scratch = GrfNodeScratch;
    type Error = SoError;

    fn make_scratch(&self, max_node_samples: usize) -> Result<Self::Scratch, Self::Error> {
        let n_q = match self.mode {
            GrfSplitMode::Quantile {
                split_quantiles, ..
            } => split_quantiles.len() + 1,
            _ => 0,
        };
        Ok(GrfNodeScratch {
            min_child: self.min_node_size,
            node_best_score: 0.0,
            rho: Vec::with_capacity(max_node_samples),
            rho_sq: 0.0,
            score_tol: 64.0 * f64::EPSILON,
            aux_dw: Vec::with_capacity(max_node_samples),
            aux_dz: Vec::with_capacity(max_node_samples),
            has_dw: false,
            has_dz: false,
            var_w_tol: 0.0,
            var_z_tol: 0.0,
            suffix_rho: Vec::with_capacity(max_node_samples),
            suffix_dw: Vec::with_capacity(max_node_samples),
            suffix_dw2: Vec::with_capacity(max_node_samples),
            suffix_dz: Vec::with_capacity(max_node_samples),
            suffix_dz2: Vec::with_capacity(max_node_samples),
            sorted_y: Vec::with_capacity(max_node_samples),
            cutoffs: Vec::with_capacity(n_q),
            labels: Vec::with_capacity(max_node_samples),
            total_counts: Vec::with_capacity(n_q),
            left_counts: Vec::with_capacity(n_q),
            parent_score: 0.0,
        })
    }

    fn prepare_node(
        &self,
        node: &NodeSplitContext<'_>,
        scratch: &mut Self::Scratch,
    ) -> Result<bool, Self::Error> {
        let rows = node.structure_rows;
        let n_node = rows.len();
        let min_child = self
            .min_node_size
            .max(((self.alpha_imbalance * (n_node as f64)).ceil()) as usize);
        scratch.min_child = min_child;
        scratch.node_best_score = 0.0;
        if n_node < 2 * min_child {
            return Ok(false);
        }

        let (root_y_ss, root_w_ss, root_z_ss) = self.tree_root_ss[node.tree_idx];
        let nf = n_node as f64;

        match self.mode {
            GrfSplitMode::Regression { y } => {
                if root_y_ss <= 0.0 {
                    return Ok(false);
                }
                let first_y = y[rows[0] as usize];
                if rows.iter().all(|&r| y[r as usize] == first_y) {
                    return Ok(false);
                }
                let y_mean = rows.iter().map(|&r| y[r as usize]).sum::<f64>() / nf;
                scratch.rho.clear();
                let mut rho_sq = 0.0_f64;
                for &r in rows {
                    let d = y[r as usize] - y_mean;
                    rho_sq += d * d;
                    scratch.rho.push(d);
                }
                if rho_sq <= 64.0 * f64::EPSILON * root_y_ss {
                    return Ok(false);
                }
                scratch.rho_sq = rho_sq;
                scratch.score_tol = 64.0 * f64::EPSILON;
                scratch.has_dw = false;
                scratch.has_dz = false;
                Ok(true)
            }
            GrfSplitMode::Causal { y_tilde, w_tilde } => {
                if root_w_ss <= 0.0 {
                    return Ok(false);
                }
                let y_mean = rows.iter().map(|&r| y_tilde[r as usize]).sum::<f64>() / nf;
                let w_mean = rows.iter().map(|&r| w_tilde[r as usize]).sum::<f64>() / nf;
                scratch.aux_dw.clear();
                let mut s_ww = 0.0_f64;
                let mut s_wy = 0.0_f64;
                for &r in rows {
                    let ru = r as usize;
                    let dwi = w_tilde[ru] - w_mean;
                    let dyi = y_tilde[ru] - y_mean;
                    scratch.aux_dw.push(dwi);
                    s_ww += dwi * dwi;
                    s_wy += dwi * dyi;
                }
                if s_ww <= 64.0 * f64::EPSILON * root_w_ss {
                    return Ok(false);
                }
                let tau_p = s_wy / s_ww;
                let inv_a = nf / s_ww;
                scratch.rho.clear();
                let mut rho_sq = 0.0_f64;
                for (&r, &dwi) in rows.iter().zip(scratch.aux_dw.iter()) {
                    let dyi = y_tilde[r as usize] - y_mean;
                    let val = dwi * (dyi - tau_p * dwi) * inv_a;
                    rho_sq += val * val;
                    scratch.rho.push(val);
                }
                let rho_scale = nf * (root_y_ss / root_w_ss);
                if rho_sq <= 64.0 * f64::EPSILON * rho_scale {
                    return Ok(false);
                }
                scratch.rho_sq = rho_sq;
                scratch.score_tol = 64.0 * f64::EPSILON;
                scratch.has_dw = true;
                scratch.has_dz = false;
                scratch.var_w_tol = 64.0 * f64::EPSILON * root_w_ss;
                Ok(true)
            }
            GrfSplitMode::Iv {
                y_tilde,
                w_tilde,
                z_tilde,
            } => {
                if root_z_ss <= 0.0 || root_w_ss <= 0.0 {
                    return Ok(false);
                }
                let y_mean = rows.iter().map(|&r| y_tilde[r as usize]).sum::<f64>() / nf;
                let w_mean = rows.iter().map(|&r| w_tilde[r as usize]).sum::<f64>() / nf;
                let z_mean = rows.iter().map(|&r| z_tilde[r as usize]).sum::<f64>() / nf;
                scratch.aux_dz.clear();
                scratch.aux_dw.clear();
                let mut s_zw = 0.0_f64;
                let mut s_zy = 0.0_f64;
                let mut s_zz = 0.0_f64;
                for &r in rows {
                    let ru = r as usize;
                    let dzi = z_tilde[ru] - z_mean;
                    let dwi = w_tilde[ru] - w_mean;
                    let dyi = y_tilde[ru] - y_mean;
                    scratch.aux_dz.push(dzi);
                    scratch.aux_dw.push(dwi);
                    s_zw += dzi * dwi;
                    s_zy += dzi * dyi;
                    s_zz += dzi * dzi;
                }
                let zw_scale = (root_z_ss * root_w_ss).sqrt();
                if s_zw.abs() <= 64.0 * f64::EPSILON * zw_scale
                    || s_zz <= 64.0 * f64::EPSILON * root_z_ss
                {
                    return Ok(false);
                }
                let tau_p = s_zy / s_zw;
                let inv_a = nf / s_zw;
                scratch.rho.clear();
                let mut rho_sq = 0.0_f64;
                for ((&r, &dzi), &dwi) in rows
                    .iter()
                    .zip(scratch.aux_dz.iter())
                    .zip(scratch.aux_dw.iter())
                {
                    let dyi = y_tilde[r as usize] - y_mean;
                    let val = dzi * (dyi - tau_p * dwi) * inv_a;
                    rho_sq += val * val;
                    scratch.rho.push(val);
                }
                let rho_scale = nf * (root_y_ss / root_w_ss);
                if rho_sq <= 64.0 * f64::EPSILON * rho_scale {
                    return Ok(false);
                }
                scratch.rho_sq = rho_sq;
                scratch.score_tol = 64.0 * f64::EPSILON;
                scratch.has_dw = true;
                scratch.has_dz = true;
                scratch.var_z_tol = 64.0 * f64::EPSILON * root_z_ss;
                Ok(true)
            }
            GrfSplitMode::Quantile { y, split_quantiles } => {
                scratch.sorted_y.clear();
                scratch.sorted_y.extend(rows.iter().map(|&r| y[r as usize]));
                scratch.sorted_y.sort_by(f64::total_cmp);
                if scratch.sorted_y[0] >= scratch.sorted_y[n_node - 1] {
                    return Ok(false);
                }
                scratch.cutoffs.clear();
                for &q in *split_quantiles {
                    let pos = ((q * ((n_node - 1) as f64)).round() as usize).min(n_node - 1);
                    scratch.cutoffs.push(scratch.sorted_y[pos]);
                }
                let n_classes = scratch.cutoffs.len() + 1;
                scratch.total_counts.clear();
                scratch.total_counts.resize(n_classes, 0);
                scratch.labels.clear();
                for &r in rows {
                    let yi = y[r as usize];
                    let cls = scratch.cutoffs.iter().filter(|&&c| yi > c).count();
                    scratch.labels.push(cls);
                    scratch.total_counts[cls] += 1;
                }
                scratch.parent_score = scratch
                    .total_counts
                    .iter()
                    .map(|&c| (c as f64) * (c as f64))
                    .sum::<f64>()
                    / nf;
                Ok(true)
            }
        }
    }

    fn score_feature(
        &self,
        _node: &NodeSplitContext<'_>,
        feature: &SortedNumericalFeature<'_>,
        scratch: &mut Self::Scratch,
    ) -> Result<Option<NumericalSplitChoice>, Self::Error> {
        let cuts = feature.distinct_cut_ends;
        if cuts.is_empty() {
            return Ok(None);
        }
        let order = feature.finite_local_order;
        let n_node = order.len();
        let min_child = scratch.min_child;

        match self.mode {
            GrfSplitMode::Regression { .. }
            | GrfSplitMode::Causal { .. }
            | GrfSplitMode::Iv { .. } => {
                let m_cuts = cuts.len();
                // Cancellation-free reverse pass over `distinct_cut_ends` for right-child
                // pseudo-outcome sum (exact L<->R symmetry) and instrument / treatment variance.
                scratch.suffix_rho.resize(m_cuts, 0.0);
                if scratch.has_dz {
                    scratch.suffix_dz.resize(m_cuts, 0.0);
                    scratch.suffix_dz2.resize(m_cuts, 0.0);
                    let mut sum_rho_r = 0.0_f64;
                    let mut sum_r = 0.0_f64;
                    let mut sum2_r = 0.0_f64;
                    let mut pos = n_node;
                    for c in (0..m_cuts).rev() {
                        let cut_k = cuts[c] as usize;
                        for &lp in &order[cut_k..pos] {
                            let idx = lp as usize;
                            sum_rho_r += scratch.rho[idx];
                            let v = scratch.aux_dz[idx];
                            sum_r += v;
                            sum2_r += v * v;
                        }
                        scratch.suffix_rho[c] = sum_rho_r;
                        scratch.suffix_dz[c] = sum_r;
                        scratch.suffix_dz2[c] = sum2_r;
                        pos = cut_k;
                    }
                } else if scratch.has_dw {
                    scratch.suffix_dw.resize(m_cuts, 0.0);
                    scratch.suffix_dw2.resize(m_cuts, 0.0);
                    let mut sum_rho_r = 0.0_f64;
                    let mut sum_r = 0.0_f64;
                    let mut sum2_r = 0.0_f64;
                    let mut pos = n_node;
                    for c in (0..m_cuts).rev() {
                        let cut_k = cuts[c] as usize;
                        for &lp in &order[cut_k..pos] {
                            let idx = lp as usize;
                            sum_rho_r += scratch.rho[idx];
                            let v = scratch.aux_dw[idx];
                            sum_r += v;
                            sum2_r += v * v;
                        }
                        scratch.suffix_rho[c] = sum_rho_r;
                        scratch.suffix_dw[c] = sum_r;
                        scratch.suffix_dw2[c] = sum2_r;
                        pos = cut_k;
                    }
                } else {
                    let mut sum_rho_r = 0.0_f64;
                    let mut pos = n_node;
                    for c in (0..m_cuts).rev() {
                        let cut_k = cuts[c] as usize;
                        for &lp in &order[cut_k..pos] {
                            sum_rho_r += scratch.rho[lp as usize];
                        }
                        scratch.suffix_rho[c] = sum_rho_r;
                        pos = cut_k;
                    }
                }

                let mut sum_rho_l = 0.0_f64;
                let mut sum_dw_l = 0.0_f64;
                let mut sum_dw2_l = 0.0_f64;
                let mut sum_dz_l = 0.0_f64;
                let mut sum_dz2_l = 0.0_f64;
                let mut prev_k = 0usize;
                let mut best_score = scratch.node_best_score;
                let mut best_cut: Option<u32> = None;

                for (c, &cut_u32) in cuts.iter().enumerate() {
                    let cut_k = cut_u32 as usize;
                    for &lp in &order[prev_k..cut_k] {
                        let idx = lp as usize;
                        sum_rho_l += scratch.rho[idx];
                        if scratch.has_dz {
                            let v = scratch.aux_dz[idx];
                            sum_dz_l += v;
                            sum_dz2_l += v * v;
                        } else if scratch.has_dw {
                            let v = scratch.aux_dw[idx];
                            sum_dw_l += v;
                            sum_dw2_l += v * v;
                        }
                    }
                    prev_k = cut_k;

                    let n_l = cut_k;
                    let n_r = n_node - n_l;
                    if n_l < min_child || n_r < min_child {
                        continue;
                    }
                    let nl_f = n_l as f64;
                    let nr_f = n_r as f64;

                    if scratch.has_dz {
                        let var_zl = (sum_dz2_l - (sum_dz_l * sum_dz_l) / nl_f).max(0.0);
                        let s_r = scratch.suffix_dz[c];
                        let var_zr = (scratch.suffix_dz2[c] - (s_r * s_r) / nr_f).max(0.0);
                        if var_zl <= scratch.var_z_tol || var_zr <= scratch.var_z_tol {
                            continue;
                        }
                    } else if scratch.has_dw {
                        let var_wl = (sum_dw2_l - (sum_dw_l * sum_dw_l) / nl_f).max(0.0);
                        let s_r = scratch.suffix_dw[c];
                        let var_wr = (scratch.suffix_dw2[c] - (s_r * s_r) / nr_f).max(0.0);
                        if var_wl <= scratch.var_w_tol || var_wr <= scratch.var_w_tol {
                            continue;
                        }
                    }

                    // Symmetric, scale-invariant ATW (2019) Eq. 11 heterogeneity score in [0, 1]:
                    // ((n_l * n_r) / n) * (mean_l - mean_r)^2 / ||rho||_2^2.
                    let diff = (sum_rho_l / nl_f) - (scratch.suffix_rho[c] / nr_f);
                    let score =
                        (((nl_f * nr_f) / (n_node as f64)) * (diff * diff)) / scratch.rho_sq;
                    if score.is_finite() && score > best_score + scratch.score_tol {
                        best_score = score;
                        best_cut = Some(cut_u32);
                    }
                }

                if let Some(k) = best_cut {
                    scratch.node_best_score = best_score;
                    Ok(Some(NumericalSplitChoice {
                        finite_left_len: k,
                        missing_left: None,
                        score: best_score,
                    }))
                } else {
                    Ok(None)
                }
            }
            GrfSplitMode::Quantile { .. } => {
                let n_classes = scratch.total_counts.len();
                scratch.left_counts.clear();
                scratch.left_counts.resize(n_classes, 0);

                let mut prev_k = 0usize;
                let mut best_gain = scratch.node_best_score;
                let mut best_cut: Option<u32> = None;

                for &cut_u32 in cuts {
                    let cut_k = cut_u32 as usize;
                    for &lp in &order[prev_k..cut_k] {
                        scratch.left_counts[scratch.labels[lp as usize]] += 1;
                    }
                    prev_k = cut_k;

                    let n_l = cut_k;
                    let n_r = n_node - n_l;
                    if n_l < min_child || n_r < min_child {
                        continue;
                    }

                    let mut sq_l = 0.0_f64;
                    let mut sq_r = 0.0_f64;
                    for c in 0..n_classes {
                        let lc = scratch.left_counts[c] as f64;
                        let rc = (scratch.total_counts[c] - scratch.left_counts[c]) as f64;
                        sq_l += lc * lc;
                        sq_r += rc * rc;
                    }
                    let gain = sq_l / (n_l as f64) + sq_r / (n_r as f64) - scratch.parent_score;
                    if gain.is_finite() && gain > best_gain + 1e-15 {
                        best_gain = gain;
                        best_cut = Some(cut_u32);
                    }
                }

                if let Some(k) = best_cut {
                    scratch.node_best_score = best_gain;
                    Ok(Some(NumericalSplitChoice {
                        finite_left_len: k,
                        missing_left: None,
                        score: best_gain,
                    }))
                } else {
                    Ok(None)
                }
            }
        }
    }
}

/// Deterministic BLB half-sample pool & per-tree `(structure_rows, estimation_rows)` draws.
pub(crate) struct GrfSampleSplits {
    pub(crate) group_sizes: Vec<usize>,
    pub(crate) struct_sets: Vec<Vec<u32>>,
    pub(crate) est_sets: Vec<Vec<u32>>,
}

/// Deterministic BLB half-sample pool & per-tree `(structure_rows, estimation_rows)` draw.
///
/// Exposed `pub(crate)` under `#[cfg(test)]` for the $I_2$ zero-leakage invariance test.
pub(crate) fn draw_grf_sample_splits(n: usize, config: &GrfConfig) -> SoResult<GrfSampleSplits> {
    let (n_groups, group_sizes) = config.resolve_groups();
    let half_n = (n / 2).max(4);
    let target_sub_n = (((n as f64) * config.sample_fraction).round() as usize).clamp(4, n);
    let group_streams = SoRng::seed(config.seed).split_streams(n_groups);

    let mut struct_sets = Vec::with_capacity(config.n_trees);
    let mut est_sets = Vec::with_capacity(config.n_trees);

    for (mut g_rng, &g_size) in group_streams.into_iter().zip(group_sizes.iter()) {
        let pool: Vec<usize> = if n_groups >= 2 {
            g_rng.sample_indices_without_replacement(n, half_n)?
        } else {
            (0..n).collect()
        };
        let sub_n = target_sub_n.min(pool.len()).max(4);
        let tree_rngs = g_rng.split_streams(g_size);
        for mut t_rng in tree_rngs {
            let mut sub: Vec<usize> = if sub_n < pool.len() {
                let chosen = t_rng.sample_indices_without_replacement(pool.len(), sub_n)?;
                chosen.into_iter().map(|i| pool[i]).collect()
            } else {
                let mut all = pool.clone();
                t_rng.shuffle(&mut all);
                all
            };

            let (struct_idx, est_idx): (Vec<usize>, Vec<usize>) = if config.honesty {
                let n_split = (((sub.len() as f64) * config.honesty_fraction).round() as usize)
                    .clamp(2, sub.len() - 2);
                let est = sub.split_off(n_split);
                (sub, est)
            } else {
                (sub, Vec::new())
            };

            let s_u32: Vec<u32> = struct_idx
                .into_iter()
                .map(|idx| {
                    u32::try_from(idx).map_err(|_| {
                        SoError::InvalidInput(format!("GRF: row index {idx} exceeds u32::MAX"))
                    })
                })
                .collect::<SoResult<_>>()?;
            let e_u32: Vec<u32> = est_idx
                .into_iter()
                .map(|idx| {
                    u32::try_from(idx).map_err(|_| {
                        SoError::InvalidInput(format!("GRF: row index {idx} exceeds u32::MAX"))
                    })
                })
                .collect::<SoResult<_>>()?;

            struct_sets.push(s_u32);
            est_sets.push(e_u32);
        }
    }

    Ok(GrfSampleSplits {
        group_sizes,
        struct_sets,
        est_sets,
    })
}

/// Internal ensemble core shared across all 4 GRF forest estimators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GrfForestCore {
    n_features: usize,
    n_train: usize,
    #[serde(with = "arbor_ensemble_serde")]
    ensemble: TreeEnsemble,
    leaf_membership: CsrLeafMembership,
    group_sizes: Vec<usize>,
    variable_importances: Vec<f64>,
    config: GrfConfig,
}

impl GrfForestCore {
    fn validate(&self, context: &str) -> Result<(), String> {
        if self.ensemble.n_features() != self.n_features {
            return Err(format!(
                "{context}: ensemble.n_features() ({}) != n_features ({})",
                self.ensemble.n_features(),
                self.n_features
            ));
        }
        self.leaf_membership.validate(&self.ensemble)?;
        if self.leaf_membership.n_train_rows != self.n_train {
            return Err(format!(
                "{context}: leaf_membership.n_train_rows ({}) != n_train ({})",
                self.leaf_membership.n_train_rows, self.n_train
            ));
        }
        if self.group_sizes.is_empty() || self.group_sizes.contains(&0) {
            return Err(format!(
                "{context}: group_sizes must be non-empty and strictly positive"
            ));
        }
        let group_sum = self
            .group_sizes
            .iter()
            .try_fold(0usize, |acc, &g| acc.checked_add(g));
        if group_sum != Some(self.ensemble.num_trees()) {
            return Err(format!(
                "{context}: group_sizes sum ({group_sum:?}) != n_trees ({})",
                self.ensemble.num_trees()
            ));
        }
        if self.variable_importances.len() != self.n_features {
            return Err(format!(
                "{context}: variable_importances.len() ({}) != n_features ({})",
                self.variable_importances.len(),
                self.n_features
            ));
        }
        Ok(())
    }

    fn fit(x: MatRef<'_, f64>, mode: &GrfSplitMode<'_>, config: &GrfConfig) -> SoResult<Self> {
        const CTX: &str = "GrfForestCore::fit";
        let (n, p) = (x.nrows(), x.ncols());
        config.validate(n, p)?;
        let mtry = config.resolve_mtry(p);
        let GrfSampleSplits {
            group_sizes,
            struct_sets,
            est_sets,
        } = draw_grf_sample_splits(n, config)?;

        // Losslessly rescale extreme split targets (`|v| < 1e-100` or `> 1e100`) by exact
        // powers of two so squared sums never underflow or overflow during splitting.
        let mut y_buf = Vec::new();
        let mut w_buf = Vec::new();
        let mut z_buf = Vec::new();
        let cond_mode = match *mode {
            GrfSplitMode::Regression { y } => GrfSplitMode::Regression {
                y: scale_slice_pow2_if_extreme(y, &mut y_buf),
            },
            GrfSplitMode::Causal { y_tilde, w_tilde } => GrfSplitMode::Causal {
                y_tilde: scale_slice_pow2_if_extreme(y_tilde, &mut y_buf),
                w_tilde: scale_slice_pow2_if_extreme(w_tilde, &mut w_buf),
            },
            GrfSplitMode::Iv {
                y_tilde,
                w_tilde,
                z_tilde,
            } => GrfSplitMode::Iv {
                y_tilde: scale_slice_pow2_if_extreme(y_tilde, &mut y_buf),
                w_tilde: scale_slice_pow2_if_extreme(w_tilde, &mut w_buf),
                z_tilde: scale_slice_pow2_if_extreme(z_tilde, &mut z_buf),
            },
            GrfSplitMode::Quantile { y, split_quantiles } => GrfSplitMode::Quantile {
                y: scale_slice_pow2_if_extreme(y, &mut y_buf),
                split_quantiles,
            },
        };

        // Per-tree root variance scales computed strictly on each tree's root I_1 (`struct_sets[t]`).
        let tree_root_ss: Vec<(f64, f64, f64)> = struct_sets
            .iter()
            .map(|s_rows| match &cond_mode {
                GrfSplitMode::Regression { y } | GrfSplitMode::Quantile { y, .. } => {
                    (indexed_centered_ss_u32(y, s_rows), 0.0, 0.0)
                }
                GrfSplitMode::Causal { y_tilde, w_tilde } => (
                    indexed_centered_ss_u32(y_tilde, s_rows),
                    indexed_centered_ss_u32(w_tilde, s_rows),
                    0.0,
                ),
                GrfSplitMode::Iv {
                    y_tilde,
                    w_tilde,
                    z_tilde,
                } => (
                    indexed_centered_ss_u32(y_tilde, s_rows),
                    indexed_centered_ss_u32(w_tilde, s_rows),
                    indexed_centered_ss_u32(z_tilde, s_rows),
                ),
            })
            .collect();

        let sample_splits: Vec<TreeSampleSplit<'_>> = if config.honesty {
            struct_sets
                .iter()
                .zip(est_sets.iter())
                .map(|(s, e)| TreeSampleSplit::Honest {
                    structure_rows: s.as_slice(),
                    estimation_rows: e.as_slice(),
                })
                .collect()
        } else {
            struct_sets
                .iter()
                .map(|s| TreeSampleSplit::InBag { rows: s.as_slice() })
                .collect()
        };

        let n_trees_u32 = u32::try_from(config.n_trees).map_err(|_| {
            SoError::InvalidInput(format!(
                "GrfConfig::n_trees {} exceeds u32::MAX",
                config.n_trees
            ))
        })?;
        let max_depth = if config.max_depth > MAX_FOREST_DEPTH as usize {
            None
        } else {
            Some(config.max_depth as u32)
        };
        let min_leaf = u32::try_from(config.min_node_size).unwrap_or(u32::MAX);
        let min_split =
            u32::try_from(config.min_node_size.saturating_mul(2).max(2)).unwrap_or(u32::MAX);
        let threads = arbor_threads();

        let builder = ExactCustomForestBuilder::new(n_trees_u32)
            .with_max_depth(max_depth)
            .with_min_samples_leaf(min_leaf)
            .with_min_samples_split(min_split)
            .with_max_features(MaxFeatures::Count(mtry))
            .with_min_split_score(0.0)
            .with_leaf_membership(true)
            .with_threads(threads)
            .with_seed(config.seed)
            .with_deterministic(true);

        let rule = GrfSplitRule {
            mode: &cond_mode,
            min_node_size: config.min_node_size,
            alpha_imbalance: config.alpha_imbalance,
            tree_root_ss,
        };

        let mut x_scratch = Vec::new();
        let block = feature_block(CTX, x, None, &mut x_scratch)?;
        let pool = ThreadPool::new(threads).map_err(|e| arbor_err(CTX, e))?;

        let fitted = builder
            .fit_block_with_pool(block, &sample_splits, &rule, None, None, &pool)
            .map_err(|err| match err {
                CustomFitError::Arbor(e) => arbor_err(CTX, e),
                CustomFitError::Rule(e) => e,
            })?;

        let (ensemble, leaf_membership_opt, _split_score_mdi) = fitted.into_parts();
        let raw_mem = leaf_membership_opt.ok_or_else(|| {
            SoError::InvalidInput(format!("{CTX}: leaf membership unexpectedly absent"))
        })?;
        let leaf_membership = CsrLeafMembership::from_forest_membership(&raw_mem, None, n)?;

        // R `grf` depth-decayed split-frequency variable importances from `ensemble.flat_trees()`:
        // each internal node at depth `d` contributes `(d + 1)^(-2)` to its split feature.
        let flat_trees = ensemble.flat_trees().ok_or_else(|| {
            SoError::InvalidInput(format!("{CTX}: GRF ensemble is not backed by flat trees"))
        })?;
        let mut imp_acc = vec![0.0_f64; p];
        for tree in flat_trees {
            for node in tree.nodes() {
                if !node.is_leaf() {
                    let d = usize::from(node.depth) + 1;
                    imp_acc[node.feature as usize] += 1.0 / ((d * d) as f64);
                }
            }
        }
        normalize_importances(&mut imp_acc);

        Ok(Self {
            n_features: p,
            n_train: n,
            ensemble,
            leaf_membership,
            group_sizes,
            variable_importances: imp_acc,
            config: config.clone(),
        })
    }

    fn forest_weights(
        &self,
        context: &str,
        x_query: MatRef<'_, f64>,
    ) -> SoResult<SparseForestWeights> {
        self.leaf_membership
            .compute_sparse_weights(context, &self.ensemble, x_query)
    }

    /// Compute the Bootstrap-of-Little-Bags (BLB) debiased half-sample standard error from
    /// per-tree linearized influence scores `psi_per_tree` (length == `self.ensemble.num_trees()`).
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

#[derive(Deserialize)]
struct RawGrfRegressionForest {
    core: GrfForestCore,
    y_train: Vec<f64>,
}

/// Generalized Random Forest for conditional mean regression with Athey–Imbens honesty
/// and Bootstrap-of-Little-Bags (BLB) pointwise standard errors & confidence intervals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawGrfRegressionForest")]
pub struct GrfRegressionForest {
    core: GrfForestCore,
    y_train: Vec<f64>,
}

impl TryFrom<RawGrfRegressionForest> for GrfRegressionForest {
    type Error = String;

    fn try_from(raw: RawGrfRegressionForest) -> Result<Self, Self::Error> {
        raw.core.validate("GrfRegressionForest")?;
        if raw.y_train.len() != raw.core.n_train {
            return Err(format!(
                "GrfRegressionForest: y_train.len() ({}) != n_train_rows ({})",
                raw.y_train.len(),
                raw.core.n_train
            ));
        }
        Ok(Self {
            core: raw.core,
            y_train: raw.y_train,
        })
    }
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

        let mode = GrfSplitMode::Regression { y };
        let core = GrfForestCore::fit(x, &mode, config)?;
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
        const CTX: &str = "GrfRegressionForest::predict";
        validate_predict_x(CTX, x, self.core.n_features)?;
        let n_q = x.nrows();
        if n_q == 0 {
            return Ok(Vec::new());
        }
        let all_leaves = route_forest_leaves(CTX, &self.core.ensemble, x)?;
        let n_trees = self.core.ensemble.num_trees();
        let inv_b = 1.0 / (n_trees as f64);

        let preds: Vec<f64> = (0..n_q)
            .into_par_iter()
            .map(|q| {
                let mut est = 0.0_f64;
                for (t, tree_lids) in all_leaves.iter().enumerate() {
                    let (idxs, ws) = self.core.leaf_membership.leaf_members(t, tree_lids[q]);
                    let mut leaf_mean = 0.0_f64;
                    for (&obs_idx, &w) in idxs.iter().zip(ws.iter()) {
                        leaf_mean += w * self.y_train[obs_idx as usize];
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
        const CTX: &str = "GrfRegressionForest::predict_with_se";
        validate_predict_x(CTX, x, self.core.n_features)?;
        let n_q = x.nrows();
        if n_q == 0 {
            return build_grf_prediction(Vec::new(), Vec::new(), alpha);
        }
        let all_leaves = route_forest_leaves(CTX, &self.core.ensemble, x)?;
        let n_trees = self.core.ensemble.num_trees();
        let inv_b = 1.0 / (n_trees as f64);

        let pairs: Vec<(f64, f64)> = (0..n_q)
            .into_par_iter()
            .map(|q| {
                let mut tree_vals = Vec::with_capacity(n_trees);
                let mut sum = 0.0_f64;
                for (t, tree_lids) in all_leaves.iter().enumerate() {
                    let (idxs, ws) = self.core.leaf_membership.leaf_members(t, tree_lids[q]);
                    let mut leaf_mean = 0.0_f64;
                    for (&obs_idx, &w) in idxs.iter().zip(ws.iter()) {
                        leaf_mean += w * self.y_train[obs_idx as usize];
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
        const CTX: &str = "GrfRegressionForest::forest_weights";
        validate_predict_x(CTX, x, self.core.n_features)?;
        self.core.forest_weights(CTX, x)
    }

    /// Depth-weighted normalized variable importances.
    #[must_use]
    pub fn variable_importances(&self) -> &[f64] {
        &self.core.variable_importances
    }

    /// Number of trees in the fitted forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.ensemble.num_trees()
    }

    #[cfg(test)]
    pub(crate) fn debug_ensemble(&self) -> &TreeEnsemble {
        &self.core.ensemble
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

#[derive(Deserialize)]
struct RawGrfQuantileForest {
    core: GrfForestCore,
    y_train: Vec<f64>,
    split_quantiles: Vec<f64>,
}

/// Generalized Random Forest for conditional quantiles using relabeled multi-quantile
/// splitting and exact forest-weighted conditional CDF inversion (ATW 2019, Section 5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawGrfQuantileForest")]
pub struct GrfQuantileForest {
    core: GrfForestCore,
    y_train: Vec<f64>,
    split_quantiles: Vec<f64>,
}

impl TryFrom<RawGrfQuantileForest> for GrfQuantileForest {
    type Error = String;

    fn try_from(raw: RawGrfQuantileForest) -> Result<Self, Self::Error> {
        raw.core.validate("GrfQuantileForest")?;
        if raw.y_train.len() != raw.core.n_train {
            return Err(format!(
                "GrfQuantileForest: y_train.len() ({}) != n_train_rows ({})",
                raw.y_train.len(),
                raw.core.n_train
            ));
        }
        Ok(Self {
            core: raw.core,
            y_train: raw.y_train,
            split_quantiles: raw.split_quantiles,
        })
    }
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

        let mode = GrfSplitMode::Quantile {
            y,
            split_quantiles: &qs,
        };
        let core = GrfForestCore::fit(x, &mode, config)?;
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
        const CTX: &str = "GrfQuantileForest::predict_quantiles";
        validate_predict_x(CTX, x, self.core.n_features)?;
        if taus.is_empty() {
            return Err(SoError::InvalidInput(
                "GrfQuantileForest::predict_quantiles requires at least one quantile `tau`"
                    .to_owned(),
            ));
        }
        for &tau in taus {
            validate_probability("GrfQuantileForest::tau", tau)?;
        }

        let n_q = x.nrows();
        let k = taus.len();
        if n_q == 0 {
            return Ok(Mat::zeros(0, k));
        }
        let weights = self.core.forest_weights(CTX, x)?;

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
        const CTX: &str = "GrfQuantileForest::forest_weights";
        validate_predict_x(CTX, x, self.core.n_features)?;
        self.core.forest_weights(CTX, x)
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

#[derive(Deserialize)]
struct RawGrfCausalForest {
    core: GrfForestCore,
    y_tilde: Vec<f64>,
    w_tilde: Vec<f64>,
    global_ate: f64,
    #[serde(default)]
    w_var_scale: f64,
    y_hat: Option<Vec<f64>>,
    w_hat: Option<Vec<f64>>,
}

/// Generalized Random Forest Causal Forest for heterogeneous Conditional Average Treatment
/// Effects (CATE) $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$ with Robinson orthogonal
/// gradient splitting, local weighted Robinson estimation, and BLB variance inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawGrfCausalForest")]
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

impl TryFrom<RawGrfCausalForest> for GrfCausalForest {
    type Error = String;

    fn try_from(raw: RawGrfCausalForest) -> Result<Self, Self::Error> {
        raw.core.validate("GrfCausalForest")?;
        if raw.y_tilde.len() != raw.core.n_train || raw.w_tilde.len() != raw.core.n_train {
            return Err(format!(
                "GrfCausalForest: residual lengths ({}, {}) != n_train_rows ({})",
                raw.y_tilde.len(),
                raw.w_tilde.len(),
                raw.core.n_train
            ));
        }
        Ok(Self {
            core: raw.core,
            y_tilde: raw.y_tilde,
            w_tilde: raw.w_tilde,
            global_ate: raw.global_ate,
            w_var_scale: raw.w_var_scale,
            y_hat: raw.y_hat,
            w_hat: raw.w_hat,
        })
    }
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

        let mode = GrfSplitMode::Causal { y_tilde, w_tilde };
        let core = GrfForestCore::fit(x, &mode, config)?;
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
    /// influence scores for pre-routed query row `q`.
    fn eval_query_row(&self, all_leaves: &[Vec<u32>], q: usize, compute_se: bool) -> (f64, f64) {
        let n_trees = all_leaves.len();
        let inv_b = 1.0 / (n_trees as f64);

        let mut weights_map: BTreeMap<usize, f64> = BTreeMap::new();
        for (t, tree_lids) in all_leaves.iter().enumerate() {
            let (idxs, ws) = self.core.leaf_membership.leaf_members(t, tree_lids[q]);
            for (&obs_idx, &w_leaf) in idxs.iter().zip(ws.iter()) {
                *weights_map.entry(obs_idx as usize).or_insert(0.0) += w_leaf;
            }
        }

        let mut w_bar = 0.0_f64;
        let mut y_bar = 0.0_f64;
        for (&obs_idx, &w_sum) in &weights_map {
            let alpha_i = w_sum * inv_b;
            w_bar += alpha_i * self.w_tilde[obs_idx];
            y_bar += alpha_i * self.y_tilde[obs_idx];
        }

        let mut denom = 0.0_f64;
        let mut numer = 0.0_f64;
        for (&obs_idx, &w_sum) in &weights_map {
            let alpha_i = w_sum * inv_b;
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
        for (t, tree_lids) in all_leaves.iter().enumerate() {
            let (idxs, ws) = self.core.leaf_membership.leaf_members(t, tree_lids[q]);
            let mut score_b = 0.0_f64;
            for (&obs_idx, &w_leaf) in idxs.iter().zip(ws.iter()) {
                let ru = obs_idx as usize;
                let dw = self.w_tilde[ru] - w_bar;
                let dy = self.y_tilde[ru] - y_bar;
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
        const CTX: &str = "GrfCausalForest::predict";
        validate_predict_x(CTX, x, self.core.n_features)?;
        let n_q = x.nrows();
        if n_q == 0 {
            return Ok(Vec::new());
        }
        let all_leaves = route_forest_leaves(CTX, &self.core.ensemble, x)?;
        let out: Vec<f64> = (0..n_q)
            .into_par_iter()
            .map(|q| self.eval_query_row(&all_leaves, q, false).0)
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
        const CTX: &str = "GrfCausalForest::predict_with_se";
        validate_predict_x(CTX, x, self.core.n_features)?;
        let n_q = x.nrows();
        if n_q == 0 {
            return build_grf_prediction(Vec::new(), Vec::new(), alpha);
        }
        let all_leaves = route_forest_leaves(CTX, &self.core.ensemble, x)?;
        let pairs: Vec<(f64, f64)> = (0..n_q)
            .into_par_iter()
            .map(|q| self.eval_query_row(&all_leaves, q, true))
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
        const CTX: &str = "GrfCausalForest::forest_weights";
        validate_predict_x(CTX, x, self.core.n_features)?;
        self.core.forest_weights(CTX, x)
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
        self.core.ensemble.num_trees()
    }

    #[cfg(test)]
    pub(crate) fn debug_ensemble(&self) -> &TreeEnsemble {
        &self.core.ensemble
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

#[derive(Deserialize)]
struct RawGrfIvForest {
    core: GrfForestCore,
    y_tilde: Vec<f64>,
    w_tilde: Vec<f64>,
    z_tilde: Vec<f64>,
    global_late: f64,
    #[serde(default)]
    zw_cov_scale: f64,
}

/// Generalized Random Forest Instrumental Variable (IV) Forest for heterogeneous Local
/// Average Treatment Effects (LATE) under treatment endogeneity (ATW 2019, Section 7).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawGrfIvForest")]
pub struct GrfIvForest {
    core: GrfForestCore,
    y_tilde: Vec<f64>,
    w_tilde: Vec<f64>,
    z_tilde: Vec<f64>,
    global_late: f64,
    #[serde(default)]
    zw_cov_scale: f64,
}

impl TryFrom<RawGrfIvForest> for GrfIvForest {
    type Error = String;

    fn try_from(raw: RawGrfIvForest) -> Result<Self, Self::Error> {
        raw.core.validate("GrfIvForest")?;
        if raw.y_tilde.len() != raw.core.n_train
            || raw.w_tilde.len() != raw.core.n_train
            || raw.z_tilde.len() != raw.core.n_train
        {
            return Err(format!(
                "GrfIvForest: residual lengths ({}, {}, {}) != n_train_rows ({})",
                raw.y_tilde.len(),
                raw.w_tilde.len(),
                raw.z_tilde.len(),
                raw.core.n_train
            ));
        }
        Ok(Self {
            core: raw.core,
            y_tilde: raw.y_tilde,
            w_tilde: raw.w_tilde,
            z_tilde: raw.z_tilde,
            global_late: raw.global_late,
            zw_cov_scale: raw.zw_cov_scale,
        })
    }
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

        let mode = GrfSplitMode::Iv {
            y_tilde,
            w_tilde,
            z_tilde,
        };
        let core = GrfForestCore::fit(x, &mode, config)?;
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

    fn eval_query_row(&self, all_leaves: &[Vec<u32>], q: usize, compute_se: bool) -> (f64, f64) {
        let n_trees = all_leaves.len();
        let inv_b = 1.0 / (n_trees as f64);

        let mut weights_map: BTreeMap<usize, f64> = BTreeMap::new();
        for (t, tree_lids) in all_leaves.iter().enumerate() {
            let (idxs, ws) = self.core.leaf_membership.leaf_members(t, tree_lids[q]);
            for (&obs_idx, &w_leaf) in idxs.iter().zip(ws.iter()) {
                *weights_map.entry(obs_idx as usize).or_insert(0.0) += w_leaf;
            }
        }

        let mut z_bar = 0.0_f64;
        let mut w_bar = 0.0_f64;
        let mut y_bar = 0.0_f64;
        for (&obs_idx, &w_sum) in &weights_map {
            let alpha_i = w_sum * inv_b;
            z_bar += alpha_i * self.z_tilde[obs_idx];
            w_bar += alpha_i * self.w_tilde[obs_idx];
            y_bar += alpha_i * self.y_tilde[obs_idx];
        }

        let mut denom = 0.0_f64;
        let mut numer = 0.0_f64;
        for (&obs_idx, &w_sum) in &weights_map {
            let alpha_i = w_sum * inv_b;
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
        for (t, tree_lids) in all_leaves.iter().enumerate() {
            let (idxs, ws) = self.core.leaf_membership.leaf_members(t, tree_lids[q]);
            let mut score_b = 0.0_f64;
            for (&obs_idx, &w_leaf) in idxs.iter().zip(ws.iter()) {
                let ru = obs_idx as usize;
                let dz = self.z_tilde[ru] - z_bar;
                let dw = self.w_tilde[ru] - w_bar;
                let dy = self.y_tilde[ru] - y_bar;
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
        const CTX: &str = "GrfIvForest::predict";
        validate_predict_x(CTX, x, self.core.n_features)?;
        let n_q = x.nrows();
        if n_q == 0 {
            return Ok(Vec::new());
        }
        let all_leaves = route_forest_leaves(CTX, &self.core.ensemble, x)?;
        let out: Vec<f64> = (0..n_q)
            .into_par_iter()
            .map(|q| self.eval_query_row(&all_leaves, q, false).0)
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
        const CTX: &str = "GrfIvForest::predict_with_se";
        validate_predict_x(CTX, x, self.core.n_features)?;
        let n_q = x.nrows();
        if n_q == 0 {
            return build_grf_prediction(Vec::new(), Vec::new(), alpha);
        }
        let all_leaves = route_forest_leaves(CTX, &self.core.ensemble, x)?;
        let pairs: Vec<(f64, f64)> = (0..n_q)
            .into_par_iter()
            .map(|q| self.eval_query_row(&all_leaves, q, true))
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
        const CTX: &str = "GrfIvForest::forest_weights";
        validate_predict_x(CTX, x, self.core.n_features)?;
        self.core.forest_weights(CTX, x)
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
