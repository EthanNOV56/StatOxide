//! Pure-Rust 256-bin Histogram Gradient Boosted Decision Trees (LightGBM-style
//! leaf-wise best-first growth, exact 2nd-order Newton gain with L1/L2 regularization,
//! exact histogram subtraction trick, monotone split constraints, and early stopping —
//! 100% pure Rust + Rayon with zero C/C++ FFI).

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_linalg::MatRef;
use so_special::{expit, logit, softplus};

use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::utils::{
    clip_prob, midpoint, normalize_importances, validate_binary_targets, validate_predict_x,
    validate_xyw, weighted_mean, weighted_quantile,
};

/// Loss function for [`HistGbdtRegressor`] and [`HistGbdtClassifier`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GbdtLoss {
    /// Mean squared error $\frac{1}{2}(y - f)^2$.
    #[default]
    Squared,
    /// Binary logistic cross-entropy $-[y \ln \sigma(f) + (1 - y) \ln(1 - \sigma(f))]$.
    LogLoss,
    /// Robust Huber loss with transition threshold `delta > 0`.
    Huber {
        /// Quadratic-to-linear transition radius $\delta > 0$.
        delta: f64,
    },
    /// Pinball (check) loss $\rho_\tau(y - f)$ for conditional quantile $\tau \in (0, 1)$.
    Quantile {
        /// Target quantile level $\tau \in (0, 1)$.
        tau: f64,
    },
}

impl GbdtLoss {
    fn validate(&self) -> SoResult<()> {
        match *self {
            Self::Squared | Self::LogLoss => Ok(()),
            Self::Huber { delta } => validate_positive("GbdtLoss::Huber::delta", delta),
            Self::Quantile { tau } => {
                if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtLoss::Quantile::tau must lie strictly in (0, 1), got {tau}"
                    )));
                }
                Ok(())
            }
        }
    }

    fn init_score(&self, y: &[f64], weights: Option<&[f64]>) -> f64 {
        match *self {
            Self::Squared => weighted_mean(y, weights),
            Self::LogLoss => {
                let p = weighted_mean(y, weights).clamp(1e-6, 1.0 - 1e-6);
                logit(p)
            }
            Self::Huber { .. } => weighted_quantile(y, weights, 0.5),
            Self::Quantile { tau } => weighted_quantile(y, weights, tau),
        }
    }

    fn eval_loss(&self, y: &[f64], raw_preds: &[f64], weights: Option<&[f64]>) -> f64 {
        let mut total = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (i, (&yi, &fi)) in y.iter().zip(raw_preds.iter()).enumerate() {
            let wi = weights.map_or(1.0, |w| w[i]);
            let l = match *self {
                Self::Squared => {
                    let r = fi - yi;
                    0.5 * r * r
                }
                Self::LogLoss => {
                    let e = fi.clamp(-35.0, 35.0);
                    softplus(e) - yi * e
                }
                Self::Huber { delta } => {
                    let r = (fi - yi).abs();
                    if r <= delta {
                        0.5 * r * r
                    } else {
                        delta * (r - 0.5 * delta)
                    }
                }
                Self::Quantile { tau } => {
                    let diff = yi - fi;
                    if diff >= 0.0 {
                        tau * diff
                    } else {
                        (tau - 1.0) * diff
                    }
                }
            };
            total += wi * l;
            w_sum += wi;
        }
        if w_sum > 0.0 { total / w_sum } else { 0.0 }
    }

    fn compute_grad_hess(
        &self,
        y: &[f64],
        raw_preds: &[f64],
        weights: Option<&[f64]>,
        gh: &mut [(f64, f64)],
    ) {
        for (i, slot) in gh.iter_mut().enumerate() {
            let wi = weights.map_or(1.0, |w| w[i]);
            let yi = y[i];
            let fi = raw_preds[i];
            let (g, h) = match *self {
                Self::Squared => (fi - yi, 1.0),
                Self::LogLoss => {
                    let p = expit(fi.clamp(-35.0, 35.0));
                    (p - yi, (p * (1.0 - p)).max(1e-16))
                }
                Self::Huber { delta } => {
                    let r = fi - yi;
                    let g = if r.abs() <= delta {
                        r
                    } else {
                        delta.copysign(r)
                    };
                    // Majorization Hessian = 1.0 (LightGBM RegressionHuber convention):
                    // guarantees monotone Huber loss decrease without outlier step explosions.
                    (g, 1.0)
                }
                Self::Quantile { tau } => {
                    let g = if yi > fi {
                        -tau
                    } else if yi < fi {
                        1.0 - tau
                    } else {
                        0.0
                    };
                    (g, 1.0)
                }
            };
            *slot = (wi * g, wi * h);
        }
    }
}

/// Hyperparameter configuration for [`HistGbdtRegressor`] and [`HistGbdtClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GbdtConfig {
    /// Loss function (`Squared`, `LogLoss`, `Huber`, `Quantile`; default `Squared`).
    pub loss: GbdtLoss,
    /// Number of boosting iterations / trees (default `100`).
    pub n_estimators: usize,
    /// Shrinkage learning rate $\eta > 0$ (default `0.1`).
    pub learning_rate: f64,
    /// Maximum tree depth (default `6`).
    pub max_depth: usize,
    /// Maximum terminal leaves per tree under LightGBM leaf-wise growth (default `31`).
    pub max_leaves: usize,
    /// Minimum observations per child leaf (default `20`).
    pub min_child_samples: usize,
    /// Minimum sum of Hessians per child leaf (default `1e-3`).
    pub min_child_weight: f64,
    /// L2 leaf weight regularization $\lambda \ge 0$ (default `1.0`).
    pub reg_lambda: f64,
    /// L1 leaf weight soft-thresholding regularization $\alpha \ge 0$ (default `0.0`).
    pub reg_alpha: f64,
    /// Minimum loss reduction $\gamma \ge 0$ required to split a leaf (default `0.0`).
    pub min_split_gain: f64,
    /// Maximum histogram bins per feature in `2..=255` (default `255`).
    pub max_bins: usize,
    /// Feature subsampling ratio per tree in `(0, 1]` (default `1.0`).
    pub colsample_bytree: f64,
    /// Row subsampling ratio per tree in `(0, 1]` (default `1.0`).
    pub subsample: f64,
    /// Optional per-feature monotone split constraints (`-1` decreasing, `0` unconstrained, `+1` increasing).
    pub monotone_constraints: Option<Vec<i8>>,
    /// Optional patience rounds on an internal holdout split for early stopping (`None` disables).
    pub early_stopping_rounds: Option<usize>,
    /// Holdout validation fraction in `(0, 0.5)` used when `early_stopping_rounds` is `Some` (default `0.1`).
    pub validation_fraction: f64,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
}

impl Default for GbdtConfig {
    fn default() -> Self {
        Self {
            loss: GbdtLoss::Squared,
            n_estimators: 100,
            learning_rate: 0.1,
            max_depth: 6,
            max_leaves: 31,
            min_child_samples: 20,
            min_child_weight: 1e-3,
            reg_lambda: 1.0,
            reg_alpha: 0.0,
            min_split_gain: 0.0,
            max_bins: 255,
            colsample_bytree: 1.0,
            subsample: 1.0,
            monotone_constraints: None,
            early_stopping_rounds: None,
            validation_fraction: 0.1,
            seed: 42,
        }
    }
}

impl GbdtConfig {
    fn validate(&self, n_features: usize, for_classification: bool) -> SoResult<()> {
        self.loss.validate()?;
        if for_classification && !matches!(self.loss, GbdtLoss::LogLoss) {
            return Err(SoError::InvalidInput(
                "HistGbdtClassifier requires GbdtLoss::LogLoss".to_owned(),
            ));
        }
        if !for_classification && matches!(self.loss, GbdtLoss::LogLoss) {
            return Err(SoError::InvalidInput(
                "HistGbdtRegressor requires Squared, Huber, or Quantile loss (use HistGbdtClassifier for LogLoss)"
                    .to_owned(),
            ));
        }
        if self.n_estimators == 0 {
            return Err(SoError::InvalidInput(
                "GbdtConfig::n_estimators must be at least 1".to_owned(),
            ));
        }
        validate_positive("GbdtConfig::learning_rate", self.learning_rate)?;
        if self.max_leaves < 2 {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::max_leaves must be >= 2, got {}",
                self.max_leaves
            )));
        }
        if self.min_child_samples == 0 {
            return Err(SoError::InvalidInput(
                "GbdtConfig::min_child_samples must be >= 1".to_owned(),
            ));
        }
        validate_non_negative("GbdtConfig::min_child_weight", self.min_child_weight)?;
        validate_non_negative("GbdtConfig::reg_lambda", self.reg_lambda)?;
        validate_non_negative("GbdtConfig::reg_alpha", self.reg_alpha)?;
        validate_non_negative("GbdtConfig::min_split_gain", self.min_split_gain)?;
        if self.max_bins < 2 || self.max_bins > 255 {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::max_bins must lie in 2..=255, got {}",
                self.max_bins
            )));
        }
        if !self.colsample_bytree.is_finite()
            || self.colsample_bytree <= 0.0
            || self.colsample_bytree > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::colsample_bytree must lie in (0, 1], got {}",
                self.colsample_bytree
            )));
        }
        if !self.subsample.is_finite() || self.subsample <= 0.0 || self.subsample > 1.0 {
            return Err(SoError::InvalidInput(format!(
                "GbdtConfig::subsample must lie in (0, 1], got {}",
                self.subsample
            )));
        }
        if let Some(ref mc) = self.monotone_constraints {
            if mc.len() != n_features {
                return Err(SoError::DimensionMismatch {
                    context: "GbdtConfig::monotone_constraints".to_owned(),
                    expected: n_features,
                    actual: mc.len(),
                });
            }
            for (j, &c) in mc.iter().enumerate() {
                if !(-1..=1).contains(&c) {
                    return Err(SoError::InvalidInput(format!(
                        "GbdtConfig::monotone_constraints[{j}] must be -1, 0, or +1, got {c}"
                    )));
                }
            }
        }
        if let Some(es) = self.early_stopping_rounds {
            if es == 0 {
                return Err(SoError::InvalidInput(
                    "GbdtConfig::early_stopping_rounds must be >= 1 when enabled".to_owned(),
                ));
            }
            if !self.validation_fraction.is_finite()
                || self.validation_fraction <= 0.0
                || self.validation_fraction >= 0.5
            {
                return Err(SoError::InvalidInput(format!(
                    "GbdtConfig::validation_fraction must lie strictly in (0, 0.5), got {}",
                    self.validation_fraction
                )));
            }
        }
        Ok(())
    }
}

/// Column-major 256-bin quantile discretizer storing exact bin upper edges and `Vec<u8>`
/// binned features for L1-cache-resident histogram construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct QuantileBinner {
    pub(crate) nrows: usize,
    pub(crate) ncols: usize,
    /// Strictly ascending bin upper thresholds per feature (`edges[j].len() + 1 == n_bins[j]`).
    pub(crate) edges: Vec<Vec<f64>>,
    /// Number of bins per feature (in `1..=255`).
    pub(crate) n_bins: Vec<usize>,
    /// Starting offset of feature `j` inside flat per-node histograms (`len == ncols + 1`).
    pub(crate) bin_offsets: Vec<usize>,
    /// Column-major `u8` binned training matrix (`len == ncols * nrows`).
    pub(crate) bins_col_major: Vec<u8>,
}

impl QuantileBinner {
    pub(crate) fn fit_rows(x: MatRef<'_, f64>, rows: &[usize], max_bins: usize) -> Self {
        let n = rows.len();
        let p = x.ncols();

        let per_col: Vec<(Vec<f64>, Vec<u8>)> = (0..p)
            .into_par_iter()
            .map(|j| {
                let mut vals: Vec<f64> = rows.iter().map(|&r| x[(r, j)]).collect();
                let mut sorted = vals.clone();
                sorted.sort_by(f64::total_cmp);
                let mut unique = sorted.clone();
                unique.dedup();

                let edges: Vec<f64> = if unique.len() <= 1 {
                    Vec::new()
                } else if unique.len() <= max_bins {
                    unique.windows(2).map(|w| midpoint(w[0], w[1])).collect()
                } else {
                    let n_edges = max_bins - 1;
                    let mut raw_edges = Vec::with_capacity(n_edges);
                    for k in 1..=n_edges {
                        let pos =
                            ((k as f64) * ((n - 1) as f64) / (max_bins as f64)).round() as usize;
                        let v = sorted[pos.min(n - 1)];
                        if raw_edges.last().is_none_or(|&prev: &f64| v > prev) {
                            raw_edges.push(v);
                        }
                    }
                    // Ensure strict separation below the maximum so the last bin is non-empty.
                    if let Some(&last_val) = sorted.last() {
                        while raw_edges.last().is_some_and(|&e| e >= last_val) {
                            raw_edges.pop();
                        }
                    }
                    raw_edges
                };

                let binned: Vec<u8> = vals
                    .drain(..)
                    .map(|v| edges.partition_point(|&e| v > e) as u8)
                    .collect();
                (edges, binned)
            })
            .collect();

        let mut edges = Vec::with_capacity(p);
        let mut n_bins = Vec::with_capacity(p);
        let mut bin_offsets = Vec::with_capacity(p + 1);
        let mut bins_col_major = Vec::with_capacity(p * n);
        let mut offset = 0usize;
        bin_offsets.push(0);

        for (e, b) in per_col {
            let nb = e.len() + 1;
            offset += nb;
            edges.push(e);
            n_bins.push(nb);
            bin_offsets.push(offset);
            bins_col_major.extend_from_slice(&b);
        }

        Self {
            nrows: n,
            ncols: p,
            edges,
            n_bins,
            bin_offsets,
            bins_col_major,
        }
    }

    #[inline]
    pub(crate) fn total_bins(&self) -> usize {
        self.bin_offsets[self.ncols]
    }

    #[inline]
    pub(crate) fn feature_bins(&self, feature: usize) -> &[u8] {
        let start = feature * self.nrows;
        &self.bins_col_major[start..(start + self.nrows)]
    }
}

/// Per-bin gradient/Hessian accumulator inside a node histogram.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct BinStat {
    pub(crate) grad: f64,
    pub(crate) hess: f64,
    pub(crate) count: usize,
}

#[inline]
fn should_parallelize_histogram(n_rows: usize, n_features: usize) -> bool {
    (n_rows >= 1024 && n_features >= 4) || (n_rows >= 8192 && n_features >= 2)
}

/// Accumulate a single feature histogram directly from contiguous root `(grad, hess)` pairs
/// into an L1-resident stack buffer (`[BinStat; 256]`) with zero bounds checks and zero
/// heap allocation, preserving exact sequential floating-point summation order.
#[inline]
fn accumulate_feature_contiguous(col: &[u8], gh: &[(f64, f64)], dst: &mut [BinStat]) {
    let mut local = [BinStat::default(); 256];
    let (c_chunks, c_rem) = col.as_chunks::<4>();
    let (gh_chunks, gh_rem) = gh.as_chunks::<4>();
    for (cc, ghc) in c_chunks.iter().zip(gh_chunks.iter()) {
        let s0 = &mut local[cc[0] as usize];
        s0.grad += ghc[0].0;
        s0.hess += ghc[0].1;
        s0.count += 1;
        let s1 = &mut local[cc[1] as usize];
        s1.grad += ghc[1].0;
        s1.hess += ghc[1].1;
        s1.count += 1;
        let s2 = &mut local[cc[2] as usize];
        s2.grad += ghc[2].0;
        s2.hess += ghc[2].1;
        s2.count += 1;
        let s3 = &mut local[cc[3] as usize];
        s3.grad += ghc[3].0;
        s3.hess += ghc[3].1;
        s3.count += 1;
    }
    for (&b, &(g, h)) in c_rem.iter().zip(gh_rem.iter()) {
        let slot = &mut local[b as usize];
        slot.grad += g;
        slot.hess += h;
        slot.count += 1;
    }
    dst.copy_from_slice(&local[..dst.len()]);
}

/// Accumulate a single feature histogram for indexed `rows` using pre-packed contiguous
/// `(grad, hess)` pairs so every feature reads gradients sequentially without redundant
/// random gathers.
#[inline]
fn accumulate_feature_packed(
    col: &[u8],
    rows: &[usize],
    packed_gh: &[(f64, f64)],
    dst: &mut [BinStat],
) {
    let mut local = [BinStat::default(); 256];
    let (r_chunks, r_rem) = rows.as_chunks::<4>();
    let (gh_chunks, gh_rem) = packed_gh.as_chunks::<4>();
    for (rc, ghc) in r_chunks.iter().zip(gh_chunks.iter()) {
        let b0 = col[rc[0]] as usize;
        let b1 = col[rc[1]] as usize;
        let b2 = col[rc[2]] as usize;
        let b3 = col[rc[3]] as usize;
        let s0 = &mut local[b0];
        s0.grad += ghc[0].0;
        s0.hess += ghc[0].1;
        s0.count += 1;
        let s1 = &mut local[b1];
        s1.grad += ghc[1].0;
        s1.hess += ghc[1].1;
        s1.count += 1;
        let s2 = &mut local[b2];
        s2.grad += ghc[2].0;
        s2.hess += ghc[2].1;
        s2.count += 1;
        let s3 = &mut local[b3];
        s3.grad += ghc[3].0;
        s3.hess += ghc[3].1;
        s3.count += 1;
    }
    for (&r, &(g, h)) in r_rem.iter().zip(gh_rem.iter()) {
        let slot = &mut local[col[r] as usize];
        slot.grad += g;
        slot.hess += h;
        slot.count += 1;
    }
    dst.copy_from_slice(&local[..dst.len()]);
}

/// Accumulate a single feature histogram without packing (optimal when `active_features.len() == 1`).
#[inline]
fn accumulate_feature_indexed(
    col: &[u8],
    rows: &[usize],
    gh_all: &[(f64, f64)],
    dst: &mut [BinStat],
) {
    let mut local = [BinStat::default(); 256];
    for &r in rows {
        let (g, h) = gh_all[r];
        let slot = &mut local[col[r] as usize];
        slot.grad += g;
        slot.hess += h;
        slot.count += 1;
    }
    dst.copy_from_slice(&local[..dst.len()]);
}

/// Split a flat node histogram into disjoint mutable per-feature slices for strictly
/// ascending `active_features` so Rayon threads write directly without per-feature allocations.
fn split_active_slices<'a>(
    binner: &QuantileBinner,
    active_features: &[usize],
    hist: &'a mut [BinStat],
) -> Vec<(usize, &'a mut [BinStat])> {
    let mut rem = hist;
    let mut cursor = 0usize;
    let mut slices = Vec::with_capacity(active_features.len());
    for &feat in active_features {
        let start = binner.bin_offsets[feat];
        let nb = binner.n_bins[feat];
        let (_, after_gap) = rem.split_at_mut(start - cursor);
        let (feat_slice, tail) = after_gap.split_at_mut(nb);
        slices.push((feat, feat_slice));
        rem = tail;
        cursor = start + nb;
    }
    slices
}

/// Build flat per-node histogram into pre-allocated `hist` for contiguous root rows `0..n_tr`.
fn build_histogram_contiguous_into(
    binner: &QuantileBinner,
    active_features: &[usize],
    gh: &[(f64, f64)],
    hist: &mut [BinStat],
) {
    if active_features.len() < binner.ncols {
        hist.fill(BinStat::default());
    }
    if active_features.is_empty() {
        return;
    }

    let is_strictly_ascending = active_features.windows(2).all(|w| w[0] < w[1]);
    if is_strictly_ascending && should_parallelize_histogram(gh.len(), active_features.len()) {
        split_active_slices(binner, active_features, hist)
            .into_par_iter()
            .for_each(|(feat, slice)| {
                accumulate_feature_contiguous(binner.feature_bins(feat), gh, slice);
            });
    } else {
        for &feat in active_features {
            let start = binner.bin_offsets[feat];
            let nb = binner.n_bins[feat];
            accumulate_feature_contiguous(
                binner.feature_bins(feat),
                gh,
                &mut hist[start..(start + nb)],
            );
        }
    }
}

/// Build flat per-node histogram into pre-allocated `hist` for arbitrary observation slice `rows`,
/// packing `(grad, hess)` once into `packed_gh` so every feature reads gradients sequentially.
fn build_histogram_rows_into(
    binner: &QuantileBinner,
    active_features: &[usize],
    rows: &[usize],
    gh_all: &[(f64, f64)],
    packed_gh: &mut Vec<(f64, f64)>,
    hist: &mut [BinStat],
) {
    if active_features.len() < binner.ncols {
        hist.fill(BinStat::default());
    }
    if active_features.is_empty() {
        return;
    }

    if active_features.len() == 1 {
        let feat = active_features[0];
        let start = binner.bin_offsets[feat];
        let nb = binner.n_bins[feat];
        accumulate_feature_indexed(
            binner.feature_bins(feat),
            rows,
            gh_all,
            &mut hist[start..(start + nb)],
        );
        return;
    }

    packed_gh.clear();
    packed_gh.extend(rows.iter().map(|&r| gh_all[r]));
    let packed: &[(f64, f64)] = packed_gh.as_slice();

    let is_strictly_ascending = active_features.windows(2).all(|w| w[0] < w[1]);
    if is_strictly_ascending && should_parallelize_histogram(rows.len(), active_features.len()) {
        split_active_slices(binner, active_features, hist)
            .into_par_iter()
            .for_each(|(feat, slice)| {
                accumulate_feature_packed(binner.feature_bins(feat), rows, packed, slice);
            });
    } else {
        for &feat in active_features {
            let start = binner.bin_offsets[feat];
            let nb = binner.n_bins[feat];
            accumulate_feature_packed(
                binner.feature_bins(feat),
                rows,
                packed,
                &mut hist[start..(start + nb)],
            );
        }
    }
}

/// Build flat per-node histogram across `active_features` for observations `rows`.
#[cfg(test)]
pub(crate) fn build_histogram(
    binner: &QuantileBinner,
    active_features: &[usize],
    rows: &[usize],
    grads: &[f64],
    hess: &[f64],
) -> Vec<BinStat> {
    let mut hist = vec![BinStat::default(); binner.total_bins()];
    if active_features.is_empty() || rows.is_empty() {
        return hist;
    }
    let packed_gh: Vec<(f64, f64)> = rows.iter().map(|&r| (grads[r], hess[r])).collect();
    let is_strictly_ascending = active_features.windows(2).all(|w| w[0] < w[1]);
    if is_strictly_ascending && should_parallelize_histogram(rows.len(), active_features.len()) {
        split_active_slices(binner, active_features, &mut hist)
            .into_par_iter()
            .for_each(|(feat, slice)| {
                accumulate_feature_packed(binner.feature_bins(feat), rows, &packed_gh, slice);
            });
    } else {
        for &feat in active_features {
            let start = binner.bin_offsets[feat];
            let nb = binner.n_bins[feat];
            accumulate_feature_packed(
                binner.feature_bins(feat),
                rows,
                &packed_gh,
                &mut hist[start..(start + nb)],
            );
        }
    }
    hist
}

/// In-place LightGBM histogram subtraction trick: overwrites `parent` with `parent - smaller`
/// in $O(\text{total\_bins})$ with zero heap allocation.
fn subtract_histogram_in_place(parent: &mut [BinStat], smaller: &[BinStat]) {
    for (p, s) in parent.iter_mut().zip(smaller.iter()) {
        let count = p.count.saturating_sub(s.count);
        if count == 0 {
            *p = BinStat::default();
        } else {
            p.grad -= s.grad;
            p.hess -= s.hess;
            p.count = count;
        }
    }
}

/// Exact LightGBM histogram subtraction trick: `larger = parent - smaller` in $O(\text{total\_bins})$.
#[cfg(test)]
pub(crate) fn subtract_histogram(parent: &[BinStat], smaller: &[BinStat]) -> Vec<BinStat> {
    let mut out = parent.to_vec();
    subtract_histogram_in_place(&mut out, smaller);
    out
}

/// L1 soft-thresholding operator $S(g, \alpha) = \operatorname{sign}(g)\max(|g| - \alpha, 0)$.
#[inline]
fn soft_threshold(g: f64, alpha: f64) -> f64 {
    if g > alpha {
        g - alpha
    } else if g < -alpha {
        g + alpha
    } else {
        0.0
    }
}

/// Regularized leaf weight clamped to monotone bounds `[lo, hi]`.
#[inline]
fn leaf_weight(g: f64, h: f64, reg_alpha: f64, reg_lambda: f64, lo: f64, hi: f64) -> f64 {
    let denom = h + reg_lambda;
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0_f64.clamp(lo, hi);
    }
    (-soft_threshold(g, reg_alpha) / denom).clamp(lo, hi)
}

/// Exact regularized second-order leaf objective $G w + \frac{1}{2}(H + \lambda) w^2 + \alpha |w|$.
#[inline]
fn leaf_objective(w: f64, g: f64, h: f64, reg_alpha: f64, reg_lambda: f64) -> f64 {
    g * w + 0.5 * (h + reg_lambda) * w * w + reg_alpha * w.abs()
}

/// Flat decision tree node for a single boosting round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GbdtNode {
    /// Split feature index (`None` for terminal leaves).
    pub feature: Option<usize>,
    /// Raw feature split threshold (`x[i, feature] <= threshold` goes left).
    pub threshold: f64,
    /// Left child node index (`0` for leaves).
    pub left: usize,
    /// Right child node index (`0` for leaves).
    pub right: usize,
    /// Terminal leaf output value (before `learning_rate` multiplication).
    pub value: f64,
}

impl GbdtNode {
    #[inline]
    fn leaf(value: f64) -> Self {
        Self {
            feature: None,
            threshold: 0.0,
            left: 0,
            right: 0,
            value,
        }
    }
}

/// Single boosted regression tree stored as a flat contiguous node array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GbdtTree {
    /// Flat node array rooted at index `0`.
    pub nodes: Vec<GbdtNode>,
}

impl GbdtTree {
    #[inline]
    fn predict_row(&self, x: MatRef<'_, f64>, row: usize) -> f64 {
        let mut idx = 0usize;
        while let Some(feat) = self.nodes[idx].feature {
            if x[(row, feat)] <= self.nodes[idx].threshold {
                idx = self.nodes[idx].left;
            } else {
                idx = self.nodes[idx].right;
            }
        }
        self.nodes[idx].value
    }

    #[inline]
    fn predict_binned_row(&self, binner: &QuantileBinner, row: usize) -> f64 {
        let mut idx = 0usize;
        while let Some(feat) = self.nodes[idx].feature {
            let bin = binner.feature_bins(feat)[row] as usize;
            let edges = &binner.edges[feat];
            let goes_left = if bin < edges.len() {
                edges[bin] <= self.nodes[idx].threshold
            } else {
                false
            };
            if goes_left {
                idx = self.nodes[idx].left;
            } else {
                idx = self.nodes[idx].right;
            }
        }
        self.nodes[idx].value
    }
}

#[derive(Debug, Clone)]
struct SplitCandidate {
    node_id: usize,
    feature: usize,
    bin: usize,
    threshold: f64,
    gain: f64,
    left_weight: f64,
    right_weight: f64,
    left_grad: f64,
    left_hess: f64,
    right_grad: f64,
    right_hess: f64,
}

impl PartialEq for SplitCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.node_id == other.node_id && self.gain.to_bits() == other.gain.to_bits()
    }
}

impl Eq for SplitCandidate {}

impl PartialOrd for SplitCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SplitCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

struct NodeBuildState {
    row_start: usize,
    row_end: usize,
    depth: usize,
    sum_grad: f64,
    sum_hess: f64,
    lower_bound: f64,
    upper_bound: f64,
    hist: Option<Vec<BinStat>>,
}

/// Scan a node's histogram across `active_features` to find the highest-gain valid split,
/// enforcing `min_child_samples`, `min_child_weight`, `min_split_gain`, L1/L2 penalties,
/// and exact monotone split constraints.
fn find_best_histogram_split(
    node_id: usize,
    state: &NodeBuildState,
    binner: &QuantileBinner,
    active_features: &[usize],
    config: &GbdtConfig,
    gain_tol: f64,
    weight_tol: f64,
) -> Option<SplitCandidate> {
    let hist = state.hist.as_ref()?;
    let n_node = state.row_end - state.row_start;
    if state.depth >= config.max_depth || n_node < 2 * config.min_child_samples {
        return None;
    }

    let lo = state.lower_bound;
    let hi = state.upper_bound;
    let w_p = leaf_weight(
        state.sum_grad,
        state.sum_hess,
        config.reg_alpha,
        config.reg_lambda,
        lo,
        hi,
    );
    let obj_p = leaf_objective(
        w_p,
        state.sum_grad,
        state.sum_hess,
        config.reg_alpha,
        config.reg_lambda,
    );

    let scan_feature = |feat: usize| -> Option<SplitCandidate> {
        let nb = binner.n_bins[feat];
        if nb <= 1 {
            return None;
        }
        let start = binner.bin_offsets[feat];
        let bins = &hist[start..(start + nb)];
        let mono = config
            .monotone_constraints
            .as_ref()
            .map_or(0_i8, |mc| mc[feat]);

        let mut g_l = 0.0_f64;
        let mut h_l = 0.0_f64;
        let mut c_l = 0usize;
        let mut best: Option<SplitCandidate> = None;

        for (bin_idx, stat) in bins.iter().enumerate().take(nb - 1) {
            g_l += stat.grad;
            h_l += stat.hess;
            c_l += stat.count;

            let c_r = n_node - c_l;
            if c_l < config.min_child_samples || c_r < config.min_child_samples {
                continue;
            }
            let h_r = state.sum_hess - h_l;
            if h_l < config.min_child_weight || h_r < config.min_child_weight {
                continue;
            }
            let g_r = state.sum_grad - g_l;

            let w_l = leaf_weight(g_l, h_l, config.reg_alpha, config.reg_lambda, lo, hi);
            let w_r = leaf_weight(g_r, h_r, config.reg_alpha, config.reg_lambda, lo, hi);

            if (mono > 0 && w_l > w_r + weight_tol) || (mono < 0 && w_l < w_r - weight_tol) {
                continue;
            }

            let obj_l = leaf_objective(w_l, g_l, h_l, config.reg_alpha, config.reg_lambda);
            let obj_r = leaf_objective(w_r, g_r, h_r, config.reg_alpha, config.reg_lambda);
            let gain = (obj_p - (obj_l + obj_r)) - config.min_split_gain;

            if gain > gain_tol && best.as_ref().is_none_or(|cur| gain > cur.gain + gain_tol) {
                best = Some(SplitCandidate {
                    node_id,
                    feature: feat,
                    bin: bin_idx,
                    threshold: binner.edges[feat][bin_idx],
                    gain,
                    left_weight: w_l,
                    right_weight: w_r,
                    left_grad: g_l,
                    left_hess: h_l,
                    right_grad: g_r,
                    right_hess: h_r,
                });
            }
        }
        best
    };

    let merge_best =
        |best: Option<SplitCandidate>, cand: Option<SplitCandidate>| -> Option<SplitCandidate> {
            let Some(cand) = cand else {
                return best;
            };
            let replace = match &best {
                None => true,
                Some(cur) => {
                    cand.gain > cur.gain + gain_tol
                        || ((cand.gain - cur.gain).abs() <= gain_tol && cand.feature < cur.feature)
                }
            };
            if replace { Some(cand) } else { best }
        };

    if active_features.len() >= 64 {
        let candidates: Vec<Option<SplitCandidate>> = active_features
            .par_iter()
            .map(|&f| scan_feature(f))
            .collect();
        candidates.into_iter().fold(None, merge_best)
    } else {
        active_features
            .iter()
            .fold(None, |acc, &f| merge_best(acc, scan_feature(f)))
    }
}

/// Reusable scratch buffers shared across all boosting rounds to eliminate per-node
/// and per-tree histogram and gather-buffer heap allocations.
struct TreeScratch {
    hist_pool: Vec<Vec<BinStat>>,
    packed_gh: Vec<(f64, f64)>,
    row_indices: Vec<usize>,
    total_bins: usize,
}

impl TreeScratch {
    fn new(n_rows: usize, max_leaves: usize, total_bins: usize) -> Self {
        Self {
            hist_pool: Vec::with_capacity(max_leaves),
            packed_gh: Vec::with_capacity(n_rows),
            row_indices: Vec::with_capacity(n_rows),
            total_bins,
        }
    }

    fn acquire_hist(&mut self) -> Vec<BinStat> {
        self.hist_pool
            .pop()
            .unwrap_or_else(|| vec![BinStat::default(); self.total_bins])
    }

    fn release_hist(&mut self, hist: Vec<BinStat>) {
        self.hist_pool.push(hist);
    }
}

/// Context passed into a single leaf-wise boosting round.
struct BoostRoundInput<'a> {
    binner: &'a QuantileBinner,
    y_train: &'a [f64],
    w_train: Option<&'a [f64]>,
    gh: &'a [(f64, f64)],
    config: &'a GbdtConfig,
}

/// Fit one leaf-wise histogram tree using pre-allocated flat histogram buffers and the
/// in-place LightGBM histogram subtraction trick.
fn fit_histogram_tree(
    input: &BoostRoundInput<'_>,
    scratch: &mut TreeScratch,
    active_features: &[usize],
    is_full_contiguous: bool,
    raw_preds: &mut [f64],
    gain_importances: &mut [f64],
) -> GbdtTree {
    let binner = input.binner;
    let config = input.config;
    let n_root = scratch.row_indices.len();

    let mut root_g = 0.0_f64;
    let mut root_h = 0.0_f64;
    let mut root_sum_g2 = 0.0_f64;
    let mut root_sum_abs_g = 0.0_f64;
    if is_full_contiguous {
        for &(g, h) in input.gh {
            root_g += g;
            root_h += h;
            root_sum_g2 += g * g;
            root_sum_abs_g += g.abs();
        }
    } else {
        for &r in &scratch.row_indices {
            let (g, h) = input.gh[r];
            root_g += g;
            root_h += h;
            root_sum_g2 += g * g;
            root_sum_abs_g += g.abs();
        }
    }
    let mean_h = root_h / (n_root.max(1) as f64);
    let root_gain_scale = root_sum_g2 / (mean_h + config.reg_lambda).max(f64::MIN_POSITIVE);
    let gain_tol = 64.0 * f64::EPSILON * root_gain_scale;
    let root_w_scale = root_sum_abs_g / (root_h + config.reg_lambda).max(f64::MIN_POSITIVE);
    let weight_tol = 64.0 * f64::EPSILON * root_w_scale;

    let root_w = leaf_weight(
        root_g,
        root_h,
        config.reg_alpha,
        config.reg_lambda,
        f64::NEG_INFINITY,
        f64::INFINITY,
    );
    let mut root_hist = scratch.acquire_hist();
    if is_full_contiguous {
        build_histogram_contiguous_into(binner, active_features, input.gh, &mut root_hist);
    } else {
        build_histogram_rows_into(
            binner,
            active_features,
            &scratch.row_indices,
            input.gh,
            &mut scratch.packed_gh,
            &mut root_hist,
        );
    }

    let mut nodes = vec![GbdtNode::leaf(root_w)];
    let mut states = vec![NodeBuildState {
        row_start: 0,
        row_end: n_root,
        depth: 0,
        sum_grad: root_g,
        sum_hess: root_h,
        lower_bound: f64::NEG_INFINITY,
        upper_bound: f64::INFINITY,
        hist: Some(root_hist),
    }];

    let mut heap = BinaryHeap::new();
    if let Some(cand) = find_best_histogram_split(
        0,
        &states[0],
        binner,
        active_features,
        config,
        gain_tol,
        weight_tol,
    ) {
        heap.push(cand);
    }

    let mut n_leaves = 1usize;

    while n_leaves < config.max_leaves {
        let Some(split) = heap.pop() else {
            break;
        };
        let parent_id = split.node_id;
        let mut parent_hist = match states[parent_id].hist.take() {
            Some(h) => h,
            None => continue,
        };
        let row_start = states[parent_id].row_start;
        let row_end = states[parent_id].row_end;
        let depth = states[parent_id].depth;
        let lo = states[parent_id].lower_bound;
        let hi = states[parent_id].upper_bound;

        // In-place partition of `row_indices[row_start..row_end]` around `(split.feature, split.bin)`.
        let col_bins = binner.feature_bins(split.feature);
        let split_bin = split.bin as u8;
        let mut mid_pos = row_start;
        for i in row_start..row_end {
            if col_bins[scratch.row_indices[i]] <= split_bin {
                scratch.row_indices.swap(i, mid_pos);
                mid_pos += 1;
            }
        }
        let n_left = mid_pos - row_start;
        let n_right = row_end - mid_pos;
        if n_left < config.min_child_samples || n_right < config.min_child_samples {
            scratch.release_hist(parent_hist);
            continue;
        }

        // Propagate monotone value bounds to guarantee global ensemble monotonicity.
        let mono = config
            .monotone_constraints
            .as_ref()
            .map_or(0_i8, |mc| mc[split.feature]);
        let (left_lo, left_hi, right_lo, right_hi) = if mono > 0 {
            let m = midpoint(split.left_weight, split.right_weight);
            (lo, m.min(hi), m.max(lo), hi)
        } else if mono < 0 {
            let m = midpoint(split.left_weight, split.right_weight);
            (m.max(lo), hi, lo, m.min(hi))
        } else {
            (lo, hi, lo, hi)
        };

        let left_id = nodes.len();
        let right_id = left_id + 1;
        nodes.push(GbdtNode::leaf(split.left_weight));
        nodes.push(GbdtNode::leaf(split.right_weight));

        nodes[parent_id].feature = Some(split.feature);
        nodes[parent_id].threshold = split.threshold;
        nodes[parent_id].left = left_id;
        nodes[parent_id].right = right_id;

        gain_importances[split.feature] += split.gain + config.min_split_gain;
        n_leaves += 1;

        // Exact LightGBM histogram subtraction trick: build only smaller child's histogram
        // into a pooled buffer and overwrite parent_hist in place for the larger child!
        let (left_hist, right_hist) =
            if n_leaves < config.max_leaves && depth + 1 < config.max_depth {
                let mut small_hist = scratch.acquire_hist();
                if n_left <= n_right {
                    build_histogram_rows_into(
                        binner,
                        active_features,
                        &scratch.row_indices[row_start..mid_pos],
                        input.gh,
                        &mut scratch.packed_gh,
                        &mut small_hist,
                    );
                    subtract_histogram_in_place(&mut parent_hist, &small_hist);
                    (Some(small_hist), Some(parent_hist))
                } else {
                    build_histogram_rows_into(
                        binner,
                        active_features,
                        &scratch.row_indices[mid_pos..row_end],
                        input.gh,
                        &mut scratch.packed_gh,
                        &mut small_hist,
                    );
                    subtract_histogram_in_place(&mut parent_hist, &small_hist);
                    (Some(parent_hist), Some(small_hist))
                }
            } else {
                scratch.release_hist(parent_hist);
                (None, None)
            };

        states.push(NodeBuildState {
            row_start,
            row_end: mid_pos,
            depth: depth + 1,
            sum_grad: split.left_grad,
            sum_hess: split.left_hess,
            lower_bound: left_lo,
            upper_bound: left_hi,
            hist: left_hist,
        });
        states.push(NodeBuildState {
            row_start: mid_pos,
            row_end,
            depth: depth + 1,
            sum_grad: split.right_grad,
            sum_hess: split.right_hess,
            lower_bound: right_lo,
            upper_bound: right_hi,
            hist: right_hist,
        });

        if n_leaves < config.max_leaves && depth + 1 < config.max_depth {
            if let Some(cand_l) = find_best_histogram_split(
                left_id,
                &states[left_id],
                binner,
                active_features,
                config,
                gain_tol,
                weight_tol,
            ) {
                heap.push(cand_l);
            }
            if let Some(cand_r) = find_best_histogram_split(
                right_id,
                &states[right_id],
                binner,
                active_features,
                config,
                gain_tol,
                weight_tol,
            ) {
                heap.push(cand_r);
            }
        }
    }

    // Recycle all live node histogram buffers back into the pool for the next tree.
    for state in &mut states {
        if let Some(h) = state.hist.take() {
            scratch.release_hist(h);
        }
    }

    // Exact LightGBM `RenewTreeOutput` for quantile pinball loss: refit each leaf value
    // to the exact weighted tau-quantile of residuals inside that leaf (clamped to monotone bounds!).
    if let GbdtLoss::Quantile { tau } = config.loss {
        for (node, state) in nodes.iter_mut().zip(states.iter()) {
            if node.feature.is_none() {
                let slice = &scratch.row_indices[state.row_start..state.row_end];
                if !slice.is_empty() {
                    let resids: Vec<f64> = slice
                        .iter()
                        .map(|&r| input.y_train[r] - raw_preds[r])
                        .collect();
                    let w_leaf: Option<Vec<f64>> =
                        input.w_train.map(|w| slice.iter().map(|&r| w[r]).collect());
                    let q = weighted_quantile(&resids, w_leaf.as_deref(), tau);
                    node.value = q.clamp(state.lower_bound, state.upper_bound);
                }
            }
        }
    }

    // When all training rows participated (subsample == 1.0), every leaf already holds its exact
    // partitioned row slice, so update `raw_preds` directly without re-traversing the tree.
    if is_full_contiguous {
        let lr = config.learning_rate;
        for (node, state) in nodes.iter().zip(states.iter()) {
            if node.feature.is_none() {
                let delta = lr * node.value;
                for &r in &scratch.row_indices[state.row_start..state.row_end] {
                    raw_preds[r] += delta;
                }
            }
        }
    }

    GbdtTree { nodes }
}

/// Split indices into deterministic `(train_rows, val_rows)` when early stopping is active.
fn split_train_val(
    n: usize,
    y: &[f64],
    for_classification: bool,
    val_frac: f64,
    rng: &mut SoRng,
) -> (Vec<usize>, Vec<usize>) {
    let n_val = (((n as f64) * val_frac).round() as usize).clamp(1, n / 2);
    if for_classification {
        let mut pos: Vec<usize> = (0..n).filter(|&i| y[i] >= 0.5).collect();
        let mut neg: Vec<usize> = (0..n).filter(|&i| y[i] < 0.5).collect();
        if pos.len() >= 2 && neg.len() >= 2 {
            rng.shuffle(&mut pos);
            rng.shuffle(&mut neg);
            let val_pos =
                (((pos.len() as f64) * val_frac).round() as usize).clamp(1, pos.len() - 1);
            let val_neg =
                (((neg.len() as f64) * val_frac).round() as usize).clamp(1, neg.len() - 1);
            let mut val = Vec::with_capacity(val_pos + val_neg);
            val.extend_from_slice(&pos[..val_pos]);
            val.extend_from_slice(&neg[..val_neg]);
            let mut tr = Vec::with_capacity(n - val.len());
            tr.extend_from_slice(&pos[val_pos..]);
            tr.extend_from_slice(&neg[val_neg..]);
            tr.sort_unstable();
            val.sort_unstable();
            return (tr, val);
        }
    }
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm);
    let mut val = perm.split_off(n - n_val);
    perm.sort_unstable();
    val.sort_unstable();
    (perm, val)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct GbdtEnsembleCore {
    n_features: usize,
    init_score: f64,
    learning_rate: f64,
    trees: Vec<GbdtTree>,
    feature_importances: Vec<f64>,
    best_iteration: usize,
    config: GbdtConfig,
}

impl GbdtEnsembleCore {
    fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &GbdtConfig,
        for_classification: bool,
    ) -> SoResult<Self> {
        let (n, p) = validate_xyw("HistGbdt::fit", x, y, weights)?;
        if for_classification {
            validate_binary_targets("HistGbdtClassifier::fit", y)?;
        }
        config.validate(p, for_classification)?;

        let mut rng = SoRng::seed(config.seed);

        let (train_rows, val_rows) = match config.early_stopping_rounds {
            Some(_) if n >= 10 => split_train_val(
                n,
                y,
                for_classification,
                config.validation_fraction,
                &mut rng,
            ),
            _ => ((0..n).collect(), Vec::new()),
        };

        let n_tr = train_rows.len();
        let y_tr: Vec<f64> = train_rows.iter().map(|&r| y[r]).collect();
        let w_tr: Option<Vec<f64>> = weights.map(|w| train_rows.iter().map(|&r| w[r]).collect());
        let binner = QuantileBinner::fit_rows(x, &train_rows, config.max_bins);

        let init_score = config.loss.init_score(&y_tr, w_tr.as_deref());
        let mut raw_preds = vec![init_score; n_tr];
        let mut gh = vec![(0.0_f64, 0.0_f64); n_tr];

        let has_val = !val_rows.is_empty();
        let y_val: Vec<f64> = val_rows.iter().map(|&r| y[r]).collect();
        let w_val: Option<Vec<f64>> = weights.map(|w| val_rows.iter().map(|&r| w[r]).collect());
        let mut val_preds = vec![init_score; val_rows.len()];
        let mut best_val_loss = if has_val {
            config.loss.eval_loss(&y_val, &val_preds, w_val.as_deref())
        } else {
            f64::INFINITY
        };
        let mut best_iteration = 0usize;
        let mut stale_rounds = 0usize;

        let n_col_sub = (((p as f64) * config.colsample_bytree).round() as usize).clamp(1, p);
        let n_row_sub = (((n_tr as f64) * config.subsample).round() as usize).clamp(1, n_tr);
        let all_features: Vec<usize> = (0..p).collect();
        let mut scratch = TreeScratch::new(n_tr, config.max_leaves, binner.total_bins());

        let mut trees = Vec::with_capacity(config.n_estimators);
        let mut gain_importances = vec![0.0_f64; p];
        let mut best_gain_importances = vec![0.0_f64; p];

        for iter in 0..config.n_estimators {
            config
                .loss
                .compute_grad_hess(&y_tr, &raw_preds, w_tr.as_deref(), &mut gh);

            let subsampled_features: Vec<usize>;
            let active_features: &[usize] = if n_col_sub < p {
                let mut f = rng.sample_indices_without_replacement(p, n_col_sub)?;
                f.sort_unstable();
                subsampled_features = f;
                &subsampled_features
            } else {
                &all_features
            };

            let is_full_contiguous = if n_row_sub < n_tr {
                scratch.row_indices = rng.sample_indices_without_replacement(n_tr, n_row_sub)?;
                false
            } else {
                scratch.row_indices.clear();
                scratch.row_indices.extend(0..n_tr);
                true
            };

            let round_in = BoostRoundInput {
                binner: &binner,
                y_train: &y_tr,
                w_train: w_tr.as_deref(),
                gh: &gh,
                config,
            };
            let tree = fit_histogram_tree(
                &round_in,
                &mut scratch,
                active_features,
                is_full_contiguous,
                &mut raw_preds,
                &mut gain_importances,
            );

            let lr = config.learning_rate;
            if !is_full_contiguous {
                if raw_preds.len() >= 4096 {
                    raw_preds.par_iter_mut().enumerate().for_each(|(r, slot)| {
                        *slot += lr * tree.predict_binned_row(&binner, r);
                    });
                } else {
                    for (r, slot) in raw_preds.iter_mut().enumerate() {
                        *slot += lr * tree.predict_binned_row(&binner, r);
                    }
                }
            }
            trees.push(tree);

            if let Some(patience) = config.early_stopping_rounds
                && has_val
            {
                let latest = &trees[trees.len() - 1];
                for (&orig_r, slot) in val_rows.iter().zip(val_preds.iter_mut()) {
                    *slot += lr * latest.predict_row(x, orig_r);
                }
                let val_loss = config.loss.eval_loss(&y_val, &val_preds, w_val.as_deref());
                let val_tol = 64.0 * f64::EPSILON * best_val_loss.abs();
                if val_loss < best_val_loss - val_tol {
                    best_val_loss = val_loss;
                    best_iteration = iter + 1;
                    best_gain_importances.copy_from_slice(&gain_importances);
                    stale_rounds = 0;
                } else {
                    stale_rounds += 1;
                    if stale_rounds >= patience {
                        break;
                    }
                }
            }
        }

        if config.early_stopping_rounds.is_some() && has_val {
            trees.truncate(best_iteration);
            gain_importances = best_gain_importances;
        } else {
            best_iteration = trees.len();
        }
        normalize_importances(&mut gain_importances);

        Ok(Self {
            n_features: p,
            init_score,
            learning_rate: config.learning_rate,
            trees,
            feature_importances: gain_importances,
            best_iteration,
            config: config.clone(),
        })
    }

    fn predict_raw(&self, x: MatRef<'_, f64>) -> Vec<f64> {
        let lr = self.learning_rate;
        let base = self.init_score;
        (0..x.nrows())
            .into_par_iter()
            .map(|r| {
                let mut acc = base;
                for tree in &self.trees {
                    acc += lr * tree.predict_row(x, r);
                }
                acc
            })
            .collect()
    }
}

// ============================================================================
// 1. HistGbdtRegressor
// ============================================================================

/// Pure-Rust 256-bin Histogram GBDT Regressor (`Squared`, `Huber`, `Quantile`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtRegressor {
    core: GbdtEnsembleCore,
}

impl HistGbdtRegressor {
    /// Fit a Histogram GBDT Regressor on `(x, y)` with optional observation `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or hyperparameters.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &GbdtConfig,
    ) -> SoResult<Self> {
        let core = GbdtEnsembleCore::fit(x, y, weights, config, false)?;
        Ok(Self { core })
    }

    /// Predict continuous responses for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("HistGbdtRegressor::predict", x, self.core.n_features)?;
        Ok(self.core.predict_raw(x))
    }

    /// Normalized total-gain feature importances.
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Number of retained boosted trees (reflects early stopping if triggered).
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.trees.len()
    }

    /// Best boosting iteration selected (equals `n_trees()` when early stopping is disabled).
    #[must_use]
    pub fn best_iteration(&self) -> usize {
        self.core.best_iteration
    }

    /// Hyperparameter configuration used to train this ensemble.
    #[must_use]
    pub fn config(&self) -> &GbdtConfig {
        &self.core.config
    }
}

impl Predictor for HistGbdtRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

/// [`RegressorFactory`] wrapper for [`HistGbdtRegressor`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct HistGbdtRegressorFactory {
    /// GBDT hyperparameters (`seed` is overridden per `fit(..., seed)` call).
    pub config: GbdtConfig,
}

impl HistGbdtRegressorFactory {
    /// Construct a Histogram GBDT regressor factory.
    #[must_use]
    pub fn new(config: GbdtConfig) -> Self {
        Self { config }
    }
}

impl RegressorFactory for HistGbdtRegressorFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        let mut cfg = self.config.clone();
        cfg.seed = seed;
        Ok(Box::new(HistGbdtRegressor::fit(x, y, weights, &cfg)?))
    }
}

// ============================================================================
// 2. HistGbdtClassifier
// ============================================================================

/// Pure-Rust 256-bin Histogram GBDT Binary Classifier (`LogLoss`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtClassifier {
    core: GbdtEnsembleCore,
}

impl HistGbdtClassifier {
    /// Fit a Histogram GBDT binary classifier on `(x, y)` with `y` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, non-binary targets, weights, or hyperparameters.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &GbdtConfig,
    ) -> SoResult<Self> {
        let mut cls_cfg = config.clone();
        cls_cfg.loss = GbdtLoss::LogLoss;
        let core = GbdtEnsembleCore::fit(x, y, weights, &cls_cfg, true)?;
        Ok(Self { core })
    }

    /// Predict raw log-odds margin scores for every row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_raw(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("HistGbdtClassifier::predict_raw", x, self.core.n_features)?;
        Ok(self.core.predict_raw(x))
    }

    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let raw = self.predict_raw(x)?;
        Ok(raw.into_iter().map(|eta| clip_prob(expit(eta))).collect())
    }

    /// Normalized total-gain feature importances.
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.core.feature_importances
    }

    /// Number of retained boosted trees.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.core.trees.len()
    }

    /// Best boosting iteration selected.
    #[must_use]
    pub fn best_iteration(&self) -> usize {
        self.core.best_iteration
    }

    /// Hyperparameter configuration used to train this classifier.
    #[must_use]
    pub fn config(&self) -> &GbdtConfig {
        &self.core.config
    }
}

impl ProbPredictor for HistGbdtClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

/// [`ClassifierFactory`] wrapper for [`HistGbdtClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistGbdtClassifierFactory {
    /// GBDT hyperparameters (`loss` is enforced as [`GbdtLoss::LogLoss`] and `seed` overridden per `fit`).
    pub config: GbdtConfig,
}

impl HistGbdtClassifierFactory {
    /// Construct a Histogram GBDT classifier factory.
    #[must_use]
    pub fn new(config: GbdtConfig) -> Self {
        Self { config }
    }
}

impl Default for HistGbdtClassifierFactory {
    fn default() -> Self {
        Self {
            config: GbdtConfig {
                loss: GbdtLoss::LogLoss,
                ..GbdtConfig::default()
            },
        }
    }
}

impl ClassifierFactory for HistGbdtClassifierFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        let mut cfg = self.config.clone();
        cfg.loss = GbdtLoss::LogLoss;
        cfg.seed = seed;
        Ok(Box::new(HistGbdtClassifier::fit(x, y, weights, &cfg)?))
    }
}
