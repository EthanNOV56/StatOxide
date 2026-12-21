//! Classical observational causal inference estimators:
//! covariate balance diagnostics (SMD & variance ratios), Crump et al. (2009)
//! optimal overlap trimming, Abadie–Imbens (2006, 2011) bias-corrected nearest-$k$
//! matching with analytical SEs, Horvitz–Thompson & Hajek IPW, cross-fitted Doubly
//! Robust AIPW, and van der Laan & Rubin (2006) Targeted Maximum Likelihood Estimation (TMLE).

use std::borrow::Cow;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, SoError, SoResult, SoRng, validate_finite_slice, validate_positive,
    validate_probability,
};
use so_learners::{ClassifierFactory, RegressorFactory};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, SymEigSolver, col_ref_from_slice, col_to_vec, gram_xtx, mat_mul,
    mat_scal_in_place, nearest_pow2_scale, sterbenz_anchor,
};

use crate::utils::{
    build_folds, cross_fit_classifier, cross_fit_subset_regressor, logit_clipped, mean_slice,
    normal_crit, normal_two_sided_p, sigmoid, subset_mat, subset_slice, validate_alpha,
    validate_binary_slice, validate_propensity_clip, validate_vec_len, validate_x_and_y,
};

/// Target population estimand for binary-treatment causal estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalEstimand {
    /// Average Treatment Effect $\mathbb{E}[Y(1) - Y(0)]$.
    #[default]
    Ate,
    /// Average Treatment Effect on the Treated $\mathbb{E}[Y(1) - Y(0) \mid D = 1]$.
    Att,
}

// ============================================================================
// 1. Covariate Balance & Crump Overlap Diagnostics
// ============================================================================

/// Covariate balance summary comparing treated ($D = 1$) and control ($D = 0$) groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CovariateBalance {
    /// Weighted mean per covariate among treated units.
    pub mean_treated: Vec<f64>,
    /// Weighted mean per covariate among control units.
    pub mean_control: Vec<f64>,
    /// Weighted variance per covariate among treated units.
    pub var_treated: Vec<f64>,
    /// Weighted variance per covariate among control units.
    pub var_control: Vec<f64>,
    /// Standardized Mean Difference (SMD) per covariate.
    pub smd: Vec<f64>,
    /// Treated-to-control variance ratio per covariate.
    pub variance_ratio: Vec<f64>,
    /// Maximum absolute SMD across all covariates ($\max_j |\mathrm{SMD}_j|$).
    pub max_abs_smd: f64,
}

fn weighted_mean_var(values: &[f64], weights: &[f64]) -> (f64, f64) {
    let w_sum: f64 = weights.iter().sum();
    if w_sum <= 0.0 || values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values
        .iter()
        .zip(weights.iter())
        .map(|(&v, &w)| w * v)
        .sum::<f64>()
        / w_sum;
    let sq_sum: f64 = values
        .iter()
        .zip(weights.iter())
        .map(|(&v, &w)| w * (v - mean).powi(2))
        .sum();
    let w2_sum: f64 = weights.iter().map(|&w| w * w).sum();
    let denom = w_sum - w2_sum / w_sum;
    let var = if denom > 1e-12 * w_sum {
        sq_sum / denom
    } else {
        sq_sum / w_sum
    };
    (mean, var.max(0.0))
}

/// Compute Standardized Mean Differences (SMD) and variance ratios across all columns of `x`,
/// either unweighted (`weights = None`) or under inverse-propensity/matching weights.
///
/// # Errors
///
/// Returns [`SoError`] on invalid dimensions, non-finite inputs, non-binary `treat`,
/// negative weights, or fewer than 2 treated or control units.
pub fn covariate_balance_smd(
    x: MatRef<'_, f64>,
    treat: &[f64],
    weights: Option<&[f64]>,
) -> SoResult<CovariateBalance> {
    let (n, p) = validate_x_and_y("covariate_balance_smd", x, treat)?;
    validate_binary_slice("covariate_balance_smd treat", treat)?;
    if let Some(w) = weights {
        validate_vec_len("covariate_balance_smd weights", w.len(), n)?;
        validate_finite_slice("covariate_balance_smd weights", w)?;
        for (idx, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "covariate_balance_smd weights must be non-negative, got {wi} at index {idx}"
                )));
            }
        }
    }

    let mut t_idx = Vec::new();
    let mut c_idx = Vec::new();
    for (i, &d) in treat.iter().enumerate() {
        if d >= 0.5 {
            t_idx.push(i);
        } else {
            c_idx.push(i);
        }
    }
    if t_idx.len() < 2 || c_idx.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "covariate_balance_smd treated/control groups".to_owned(),
            required: 2,
            actual: t_idx.len().min(c_idx.len()),
        });
    }

    let w_t: Vec<f64> = t_idx
        .iter()
        .map(|&i| weights.map_or(1.0, |w| w[i]))
        .collect();
    let w_c: Vec<f64> = c_idx
        .iter()
        .map(|&i| weights.map_or(1.0, |w| w[i]))
        .collect();
    if w_t.iter().sum::<f64>() <= 0.0 || w_c.iter().sum::<f64>() <= 0.0 {
        return Err(SoError::InvalidInput(
            "covariate_balance_smd requires strictly positive weight sum in both arms".to_owned(),
        ));
    }

    let mut mean_treated = Vec::with_capacity(p);
    let mut mean_control = Vec::with_capacity(p);
    let mut var_treated = Vec::with_capacity(p);
    let mut var_control = Vec::with_capacity(p);
    let mut smd = Vec::with_capacity(p);
    let mut variance_ratio = Vec::with_capacity(p);
    let mut max_abs_smd = 0.0_f64;

    for j in 0..p {
        let xt: Vec<f64> = t_idx.iter().map(|&i| x[(i, j)]).collect();
        let xc: Vec<f64> = c_idx.iter().map(|&i| x[(i, j)]).collect();
        let (mt, vt) = weighted_mean_var(&xt, &w_t);
        let (mc, vc) = weighted_mean_var(&xc, &w_c);
        let pooled_sd = (0.5 * (vt + vc)).sqrt();
        let diff = mt - mc;
        let smd_j = if pooled_sd > 1e-15 {
            diff / pooled_sd
        } else if diff.abs() <= 1e-15 {
            0.0
        } else {
            f64::INFINITY * diff.signum()
        };
        let vr_j = if vc > 1e-15 {
            vt / vc
        } else if vt <= 1e-15 {
            1.0
        } else {
            f64::INFINITY
        };

        mean_treated.push(mt);
        mean_control.push(mc);
        var_treated.push(vt);
        var_control.push(vc);
        smd.push(smd_j);
        variance_ratio.push(vr_j);
        if smd_j.abs() > max_abs_smd {
            max_abs_smd = smd_j.abs();
        }
    }

    Ok(CovariateBalance {
        mean_treated,
        mean_control,
        var_treated,
        var_control,
        smd,
        variance_ratio,
        max_abs_smd,
    })
}

/// Result of Crump et al. (2009) or fixed-threshold propensity overlap trimming.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlapMask {
    /// Boolean keep mask (`true` = observation retained inside overlap support `[threshold, 1 - threshold]`).
    pub mask: Vec<bool>,
    /// Applied symmetric trimming threshold $\alpha^* \in [0, 0.5)$.
    pub threshold: f64,
    /// Number of retained observations.
    pub n_kept: usize,
    /// Number of trimmed observations.
    pub n_trimmed: usize,
}

/// Compute an overlap retention mask $[\alpha^*, 1 - \alpha^*]$ over estimated propensity scores.
///
/// - When `trim_tol` is `Some(alpha)`, uses the caller-specified symmetric cutoff (e.g., `0.01`).
/// - When `trim_tol` is `None`, computes the exact Crump, Hotz, Imbens & Mitnik (2009,
///   *Biometrika*) variance-minimizing threshold $\alpha^*$ solving
///   $\gamma^* = 2\,\mathbb{E}\!\left[\frac{1}{e(1-e)} \;\middle|\; \frac{1}{e(1-e)} \le \gamma^*\right]$
///   with $\alpha^* = \frac{1}{2} - \sqrt{\frac{1}{4} - \frac{1}{\gamma^*}}$.
///
/// # Errors
///
/// Returns [`SoError`] on empty/non-finite probabilities outside `[0, 1]` or invalid `trim_tol`.
pub fn crump_overlap_mask(propensity: &[f64], trim_tol: Option<f64>) -> SoResult<OverlapMask> {
    if propensity.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "crump_overlap_mask".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    for &p in propensity {
        validate_probability("crump_overlap_mask propensity", p)?;
    }

    let threshold = match trim_tol {
        Some(tol) => {
            validate_propensity_clip("crump_overlap_mask", tol)?;
            tol
        }
        None => {
            let mut g_vals: Vec<f64> = propensity
                .iter()
                .map(|&p| {
                    let pc = p.clamp(1e-12, 1.0 - 1e-12);
                    1.0 / (pc * (1.0 - pc))
                })
                .collect();
            g_vals.sort_by(f64::total_cmp);
            let n = g_vals.len();
            let mean_all = g_vals.iter().sum::<f64>() / (n as f64);
            let max_g = g_vals[n - 1];
            if max_g <= 2.0 * mean_all {
                0.0
            } else {
                // Find largest prefix k where g_sorted[k - 1] <= 2 * mean(g_sorted[..k]).
                let mut prefix_sum = 0.0_f64;
                let mut gamma_star = 2.0 * g_vals[0];
                for (idx, &g) in g_vals.iter().enumerate() {
                    prefix_sum += g;
                    let cond_mean = prefix_sum / ((idx + 1) as f64);
                    if g <= 2.0 * cond_mean {
                        gamma_star = 2.0 * cond_mean;
                    }
                }
                let disc = (0.25 - 1.0 / gamma_star).max(0.0);
                (0.5 - disc.sqrt()).clamp(0.0, 0.499_999)
            }
        }
    };

    let mask: Vec<bool> = propensity
        .iter()
        .map(|&p| p >= threshold && p <= 1.0 - threshold)
        .collect();
    let n_kept = mask.iter().filter(|&&keep| keep).count();
    let n_trimmed = propensity.len() - n_kept;

    Ok(OverlapMask {
        mask,
        threshold,
        n_kept,
        n_trimmed,
    })
}

// ============================================================================
// 2. Abadie–Imbens (2006, 2011) Nearest-k Matching Estimator
// ============================================================================

/// Distance metric used by [`MatchingEstimator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MatchingMetric {
    /// Mahalanobis distance $(x_i - x_j)^\top \hat{\Sigma}^{-1} (x_i - x_j)$.
    Mahalanobis,
    /// Standardized Euclidean distance (columns divided by sample standard deviation).
    StandardizedEuclidean,
    /// Propensity-score distance $|e_i - e_j|$ using caller-provided propensity scores.
    Propensity {
        /// Propensity score vector of length `n`.
        scores: Vec<f64>,
    },
}

/// Configuration for [`MatchingEstimator::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchingConfig {
    /// Target causal estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Distance metric (default `MatchingMetric::Mahalanobis`).
    pub metric: MatchingMetric,
    /// Number of nearest opposite-arm neighbors $M \ge 1$ matched with replacement (default `4`).
    pub n_neighbors: usize,
    /// Optional maximum distance caliper; unmatched units outside caliper are dropped.
    pub caliper: Option<f64>,
    /// Enable Abadie–Imbens (2011) linear regression bias adjustment (default `true`).
    pub bias_adjustment: bool,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
}

impl Default for MatchingConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            metric: MatchingMetric::Mahalanobis,
            n_neighbors: 4,
            caliper: None,
            bias_adjustment: true,
            alpha: 0.05,
        }
    }
}

/// Result of [`MatchingEstimator::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchingResult {
    /// Estimated ATE or ATT.
    pub estimate: f64,
    /// Abadie–Imbens (2006) analytical standard error.
    pub std_error: f64,
    /// Asymptotic $z$-statistic.
    pub z_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// `(1 - alpha)` confidence interval.
    pub conf_int: ConfInt,
    /// Target estimand (`Ate` or `Att`).
    pub estimand: CausalEstimand,
    /// Number of units matched and retained in estimation.
    pub n_matched: usize,
    /// Number of eligible units dropped by the caliper constraint.
    pub n_dropped: usize,
    /// Weighted match-reuse count $K_M(i)$ for each observation $i \in 0..n$.
    pub match_counts: Vec<f64>,
}

/// Nearest-$k$ covariate / propensity-score matching estimator with Abadie–Imbens (2011)
/// regression bias adjustment and Abadie–Imbens (2006) analytical standard errors.
#[derive(Debug, Clone, Copy, Default)]
pub struct MatchingEstimator;

const KD_LEAF_SIZE: usize = 16;
const SOA_BLOCK: usize = 64;
const MATCH_PAR_THRESHOLD: usize = 128;
const MATCH_PAR_CHUNK: usize = 64;
const KD_MAX_STACK: usize = 64;

#[derive(Clone, Copy)]
struct ColumnStats {
    anchor: f64,
    pre_scale: f64,
    mean_scaled: f64,
    sd_scaled: f64,
    active: bool,
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

/// Compute overflow-, underflow-, and shift-safe column statistics over all rows of `x`
/// (with Bessel denominator `max(n - 1, 1)`), preserving exact bitwise parity across
/// C-order (`RowMajor`) and F-order (`ColMajor`) layouts.
fn compute_column_stats(x: MatRef<'_, f64>) -> Vec<ColumnStats> {
    let (n, p) = (x.nrows(), x.ncols());
    let nf = n as f64;
    let denom = ((n - 1).max(1)) as f64;

    if let Some(raw) = x.try_as_row_major_slice() {
        let mut mins = vec![f64::INFINITY; p];
        let mut maxs = vec![f64::NEG_INFINITY; p];
        for row in raw.chunks_exact(p) {
            for ((&v, lo), hi) in row.iter().zip(mins.iter_mut()).zip(maxs.iter_mut()) {
                if v < *lo {
                    *lo = v;
                }
                if v > *hi {
                    *hi = v;
                }
            }
        }

        let mut anchors = Vec::with_capacity(p);
        let mut max_abs_shifted = Vec::with_capacity(p);
        let mut pre_scales = Vec::with_capacity(p);
        for (&lo, &hi) in mins.iter().zip(maxs.iter()) {
            let anchor = sterbenz_anchor(lo, hi);
            let shifted_max = (lo - anchor).abs().max((hi - anchor).abs());
            let pre_scale = if shifted_max > 0.0 {
                nearest_pow2_scale(shifted_max)
            } else {
                1.0
            };
            anchors.push(anchor);
            max_abs_shifted.push(shifted_max);
            pre_scales.push(pre_scale);
        }

        let mut sums = vec![0.0_f64; p];
        let mut comps = vec![0.0_f64; p];
        for row in raw.chunks_exact(p) {
            for ((((&v, &anchor), &pre_scale), sum), comp) in row
                .iter()
                .zip(anchors.iter())
                .zip(pre_scales.iter())
                .zip(sums.iter_mut())
                .zip(comps.iter_mut())
            {
                neumaier_add(sum, comp, (v - anchor) / pre_scale);
            }
        }
        let means_scaled: Vec<f64> = sums
            .iter()
            .zip(comps.iter())
            .map(|(&s, &c)| (s + c) / nf)
            .collect();

        let mut ss = vec![0.0_f64; p];
        let mut ss_comps = vec![0.0_f64; p];
        for row in raw.chunks_exact(p) {
            for (((((&v, &anchor), &pre_scale), &m_sc), s_acc), c_acc) in row
                .iter()
                .zip(anchors.iter())
                .zip(pre_scales.iter())
                .zip(means_scaled.iter())
                .zip(ss.iter_mut())
                .zip(ss_comps.iter_mut())
            {
                let d = (v - anchor) / pre_scale - m_sc;
                neumaier_add(s_acc, c_acc, d * d);
            }
        }

        let mut out = Vec::with_capacity(p);
        for j in 0..p {
            let ss_total = (ss[j] + ss_comps[j]).max(0.0);
            let sd_scaled = (ss_total / denom).sqrt();
            let active = max_abs_shifted[j] > 0.0
                && sd_scaled.is_finite()
                && sd_scaled > 0.0
                && sd_scaled > 64.0 * f64::EPSILON * (max_abs_shifted[j] / pre_scales[j]);
            out.push(ColumnStats {
                anchor: anchors[j],
                pre_scale: pre_scales[j],
                mean_scaled: means_scaled[j],
                sd_scaled,
                active,
            });
        }
        return out;
    }

    let mut out = Vec::with_capacity(p);
    for j in 0..p {
        let stats = if let Ok(col) = x.col(j)
            && let Some(slice) = col.try_as_col_major_slice()
        {
            compute_single_column_stats_iter(slice.iter().copied(), nf, denom)
        } else {
            compute_single_column_stats_iter((0..n).map(|i| x[(i, j)]), nf, denom)
        };
        out.push(stats);
    }
    out
}

fn compute_single_column_stats_iter<I>(iter: I, nf: f64, denom: f64) -> ColumnStats
where
    I: Iterator<Item = f64> + Clone,
{
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for v in iter.clone() {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    let anchor = sterbenz_anchor(lo, hi);
    let max_abs_shifted = (lo - anchor).abs().max((hi - anchor).abs());
    let pre_scale = if max_abs_shifted > 0.0 {
        nearest_pow2_scale(max_abs_shifted)
    } else {
        1.0
    };
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for v in iter.clone() {
        neumaier_add(&mut sum, &mut comp, (v - anchor) / pre_scale);
    }
    let mean_scaled = (sum + comp) / nf;

    let mut ss = 0.0_f64;
    let mut ss_comp = 0.0_f64;
    for v in iter {
        let d = (v - anchor) / pre_scale - mean_scaled;
        neumaier_add(&mut ss, &mut ss_comp, d * d);
    }
    let sd_scaled = ((ss + ss_comp).max(0.0) / denom).sqrt();
    let active = max_abs_shifted > 0.0
        && sd_scaled.is_finite()
        && sd_scaled > 0.0
        && sd_scaled > 64.0 * f64::EPSILON * (max_abs_shifted / pre_scale);
    ColumnStats {
        anchor,
        pre_scale,
        mean_scaled,
        sd_scaled,
        active,
    }
}

enum MatchingEmbedding<'a> {
    ZeroRank,
    Scalar1D(Cow<'a, [f64]>),
    Dense { data: Vec<f64>, dim: usize },
}

impl<'a> MatchingEmbedding<'a> {
    fn build(x: MatRef<'_, f64>, metric: &'a MatchingMetric) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        match metric {
            MatchingMetric::Propensity { scores } => {
                validate_vec_len("MatchingMetric::Propensity scores", scores.len(), n)?;
                validate_finite_slice("MatchingMetric::Propensity scores", scores)?;
                Ok(Self::Scalar1D(Cow::Borrowed(scores.as_slice())))
            }
            MatchingMetric::StandardizedEuclidean => {
                let stats = compute_column_stats(x);
                let active_cols: Vec<usize> = stats
                    .iter()
                    .enumerate()
                    .filter_map(|(j, s)| s.active.then_some(j))
                    .collect();
                match active_cols.len() {
                    0 => Ok(Self::ZeroRank),
                    1 => {
                        let j = active_cols[0];
                        let s = stats[j];
                        let vals: Vec<f64> = if let Ok(col) = x.col(j)
                            && let Some(slice) = col.try_as_col_major_slice()
                        {
                            slice
                                .iter()
                                .map(|&v| ((v - s.anchor) / s.pre_scale) / s.sd_scaled)
                                .collect()
                        } else if let Some(raw) = x.try_as_row_major_slice() {
                            raw.chunks_exact(p)
                                .map(|row| ((row[j] - s.anchor) / s.pre_scale) / s.sd_scaled)
                                .collect()
                        } else {
                            (0..n)
                                .map(|i| ((x[(i, j)] - s.anchor) / s.pre_scale) / s.sd_scaled)
                                .collect()
                        };
                        Ok(Self::Scalar1D(Cow::Owned(vals)))
                    }
                    dim => {
                        let data = if let Some(raw) = x.try_as_row_major_slice() {
                            let mut buf = Vec::with_capacity(n * dim);
                            for row in raw.chunks_exact(p) {
                                for &j in &active_cols {
                                    let s = stats[j];
                                    buf.push(((row[j] - s.anchor) / s.pre_scale) / s.sd_scaled);
                                }
                            }
                            buf
                        } else {
                            let mut buf = vec![0.0_f64; n * dim];
                            for (c, &j) in active_cols.iter().enumerate() {
                                let s = stats[j];
                                if let Ok(col) = x.col(j)
                                    && let Some(slice) = col.try_as_col_major_slice()
                                {
                                    for (i, &v) in slice.iter().enumerate() {
                                        buf[i * dim + c] =
                                            ((v - s.anchor) / s.pre_scale) / s.sd_scaled;
                                    }
                                } else {
                                    for i in 0..n {
                                        buf[i * dim + c] =
                                            ((x[(i, j)] - s.anchor) / s.pre_scale) / s.sd_scaled;
                                    }
                                }
                            }
                            buf
                        };
                        Ok(Self::Dense { data, dim })
                    }
                }
            }
            MatchingMetric::Mahalanobis => {
                let stats = compute_column_stats(x);
                let active_cols: Vec<usize> = stats
                    .iter()
                    .enumerate()
                    .filter_map(|(j, s)| s.active.then_some(j))
                    .collect();
                let p_act = active_cols.len();
                if p_act == 0 {
                    return Ok(Self::ZeroRank);
                }
                if p_act == 1 {
                    let j = active_cols[0];
                    let s = stats[j];
                    let vals: Vec<f64> = if let Ok(col) = x.col(j)
                        && let Some(slice) = col.try_as_col_major_slice()
                    {
                        slice
                            .iter()
                            .map(|&v| ((v - s.anchor) / s.pre_scale - s.mean_scaled) / s.sd_scaled)
                            .collect()
                    } else if let Some(raw) = x.try_as_row_major_slice() {
                        raw.chunks_exact(p)
                            .map(|row| {
                                ((row[j] - s.anchor) / s.pre_scale - s.mean_scaled) / s.sd_scaled
                            })
                            .collect()
                    } else {
                        (0..n)
                            .map(|i| {
                                ((x[(i, j)] - s.anchor) / s.pre_scale - s.mean_scaled) / s.sd_scaled
                            })
                            .collect()
                    };
                    return Ok(Self::Scalar1D(Cow::Owned(vals)));
                }

                // Standardized centered matrix Z_act (n x p_act) -> scale-free correlation R.
                let mut z_act = Mat::<f64>::zeros(n, p_act);
                if let Some(raw) = x.try_as_row_major_slice() {
                    for (i, row) in raw.chunks_exact(p).enumerate() {
                        for (c, &j) in active_cols.iter().enumerate() {
                            let s = stats[j];
                            z_act[(i, c)] =
                                ((row[j] - s.anchor) / s.pre_scale - s.mean_scaled) / s.sd_scaled;
                        }
                    }
                } else {
                    for (c, &j) in active_cols.iter().enumerate() {
                        let s = stats[j];
                        if let Ok(col) = x.col(j)
                            && let Some(slice) = col.try_as_col_major_slice()
                        {
                            for (i, &v) in slice.iter().enumerate() {
                                z_act[(i, c)] =
                                    ((v - s.anchor) / s.pre_scale - s.mean_scaled) / s.sd_scaled;
                            }
                        } else {
                            for i in 0..n {
                                z_act[(i, c)] = ((x[(i, j)] - s.anchor) / s.pre_scale
                                    - s.mean_scaled)
                                    / s.sd_scaled;
                            }
                        }
                    }
                }

                let denom = ((n - 1).max(1)) as f64;
                let mut corr = gram_xtx(z_act.as_ref())?;
                mat_scal_in_place(1.0 / denom, corr.as_mut())?;
                let eig = SymEigSolver::factor(corr.as_ref())?;
                let evals = eig.eigenvalues();
                let evecs = eig.eigenvectors();
                let max_eval = evals.iter().copied().fold(0.0_f64, f64::max);
                if !max_eval.is_finite() || max_eval <= 0.0 {
                    return Ok(Self::ZeroRank);
                }
                // Match SymEigSolver::psd_pinv_with_rank(1e-12): retain lambda > 1e-12 * max_eval
                // and pre-whiten once via W = U_r diag(lambda_r^{-1/2}) so Mahalanobis distance
                // reduces to exact Euclidean distance in Z_white = Z_act * W.
                let cutoff = 1e-12 * max_eval;
                let retained: Vec<usize> = (0..p_act).filter(|&k| evals[k] > cutoff).collect();
                let rank = retained.len();
                if rank == 0 {
                    return Ok(Self::ZeroRank);
                }
                let w = Mat::from_fn(p_act, rank, |row, col| {
                    let k = retained[col];
                    evecs[(row, k)] / evals[k].sqrt()
                });
                let z_white = mat_mul(z_act.as_ref(), w.as_ref())?;
                if rank == 1 {
                    let vals: Vec<f64> = (0..n).map(|i| z_white[(i, 0)]).collect();
                    return Ok(Self::Scalar1D(Cow::Owned(vals)));
                }
                let mut data = vec![0.0_f64; n * rank];
                for c in 0..rank {
                    if let Ok(col) = z_white.as_ref().col(c)
                        && let Some(slice) = col.try_as_col_major_slice()
                    {
                        for (i, &v) in slice.iter().enumerate() {
                            data[i * rank + c] = v;
                        }
                    } else {
                        for i in 0..n {
                            data[i * rank + c] = z_white[(i, c)];
                        }
                    }
                }
                Ok(Self::Dense { data, dim: rank })
            }
        }
    }
}

#[derive(Clone, Copy)]
struct QuerySpec {
    target: usize,
    k: usize,
    caliper: Option<f64>,
    exclude_self: bool,
}

#[derive(Clone, Copy)]
struct CaliperBounds {
    cap: f64,
    sq_lower: f64,
    sq_upper: f64,
}

impl CaliperBounds {
    #[inline]
    fn from_option(caliper: Option<f64>) -> Self {
        match caliper {
            None => Self {
                cap: f64::INFINITY,
                sq_lower: f64::INFINITY,
                sq_upper: f64::INFINITY,
            },
            Some(cap) => {
                let sq = cap * cap;
                if !sq.is_finite() {
                    Self {
                        cap,
                        sq_lower: f64::MAX,
                        sq_upper: f64::INFINITY,
                    }
                } else {
                    Self {
                        cap,
                        sq_lower: sq.next_down().next_down().next_down().max(0.0),
                        sq_upper: sq.next_up().next_up().next_up(),
                    }
                }
            }
        }
    }

    #[inline]
    fn passes(self, d2: f64) -> bool {
        d2 <= self.sq_lower || d2.sqrt() <= self.cap
    }
}

trait NeighborCollector {
    fn cutoff_d2(&self) -> f64;
    fn cutoff_id(&self) -> usize;
    fn consider(&mut self, d2: f64, orig_id: usize);
}

struct Top1 {
    d0: f64,
    id0: usize,
    cal: CaliperBounds,
}

impl Top1 {
    #[inline]
    fn new(cal: CaliperBounds) -> Self {
        Self {
            d0: cal.sq_upper,
            id0: usize::MAX,
            cal,
        }
    }

    #[inline]
    fn write_ids(&self, out: &mut [usize]) -> usize {
        if self.id0 == usize::MAX {
            0
        } else {
            out[0] = self.id0;
            1
        }
    }
}

impl NeighborCollector for Top1 {
    #[inline]
    fn cutoff_d2(&self) -> f64 {
        self.d0
    }

    #[inline]
    fn cutoff_id(&self) -> usize {
        self.id0
    }

    #[inline]
    fn consider(&mut self, d2: f64, orig_id: usize) {
        if d2 > self.d0 || d2.is_nan() || (d2 == self.d0 && orig_id >= self.id0) {
            return;
        }
        if !self.cal.passes(d2) {
            return;
        }
        self.d0 = d2;
        self.id0 = orig_id;
    }
}

struct Top2 {
    d0: f64,
    id0: usize,
    d1: f64,
    id1: usize,
    cal: CaliperBounds,
}

impl Top2 {
    #[inline]
    fn new(cal: CaliperBounds) -> Self {
        Self {
            d0: f64::INFINITY,
            id0: usize::MAX,
            d1: cal.sq_upper,
            id1: usize::MAX,
            cal,
        }
    }

    #[inline]
    fn write_ids(&self, out: &mut [usize]) -> usize {
        if self.id0 == usize::MAX {
            0
        } else if self.id1 == usize::MAX {
            out[0] = self.id0;
            1
        } else {
            out[0] = self.id0;
            out[1] = self.id1;
            2
        }
    }
}

impl NeighborCollector for Top2 {
    #[inline]
    fn cutoff_d2(&self) -> f64 {
        self.d1
    }

    #[inline]
    fn cutoff_id(&self) -> usize {
        self.id1
    }

    #[inline]
    fn consider(&mut self, d2: f64, orig_id: usize) {
        if d2 > self.d1 || d2.is_nan() || (d2 == self.d1 && orig_id >= self.id1) {
            return;
        }
        if !self.cal.passes(d2) {
            return;
        }
        if self.id0 == usize::MAX {
            self.d0 = d2;
            self.id0 = orig_id;
        } else if d2 < self.d0 || (d2 == self.d0 && orig_id < self.id0) {
            self.d1 = self.d0;
            self.id1 = self.id0;
            self.d0 = d2;
            self.id0 = orig_id;
        } else {
            self.d1 = d2;
            self.id1 = orig_id;
        }
    }
}

#[inline]
fn is_worse_pair(a: (f64, usize), b: (f64, usize)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 > b.1)
}

struct TopKHeap<'a> {
    k: usize,
    buf: &'a mut Vec<(f64, usize)>,
    cutoff_d2: f64,
    cutoff_id: usize,
    cal: CaliperBounds,
}

impl<'a> TopKHeap<'a> {
    #[inline]
    fn new(k: usize, buf: &'a mut Vec<(f64, usize)>, cal: CaliperBounds) -> Self {
        buf.clear();
        if buf.capacity() < k {
            buf.reserve(k - buf.capacity());
        }
        Self {
            k,
            buf,
            cutoff_d2: cal.sq_upper,
            cutoff_id: usize::MAX,
            cal,
        }
    }

    fn finish_into(self, out: &mut [usize]) -> usize {
        self.buf
            .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let count = self.buf.len();
        for (dst, &(_, id)) in out[..count].iter_mut().zip(self.buf.iter()) {
            *dst = id;
        }
        count
    }
}

impl NeighborCollector for TopKHeap<'_> {
    #[inline]
    fn cutoff_d2(&self) -> f64 {
        self.cutoff_d2
    }

    #[inline]
    fn cutoff_id(&self) -> usize {
        self.cutoff_id
    }

    #[inline]
    fn consider(&mut self, d2: f64, orig_id: usize) {
        if d2 > self.cutoff_d2 || d2.is_nan() || (d2 == self.cutoff_d2 && orig_id >= self.cutoff_id)
        {
            return;
        }
        if !self.cal.passes(d2) {
            return;
        }
        if self.buf.len() < self.k {
            let mut idx = self.buf.len();
            self.buf.push((d2, orig_id));
            while idx > 0 {
                let parent = (idx - 1) / 2;
                if is_worse_pair(self.buf[idx], self.buf[parent]) {
                    self.buf.swap(idx, parent);
                    idx = parent;
                } else {
                    break;
                }
            }
            if self.buf.len() == self.k {
                self.cutoff_d2 = self.buf[0].0;
                self.cutoff_id = self.buf[0].1;
            }
        } else {
            self.buf[0] = (d2, orig_id);
            let n = self.buf.len();
            let mut idx = 0usize;
            loop {
                let left = 2 * idx + 1;
                if left >= n {
                    break;
                }
                let right = left + 1;
                let mut largest = idx;
                if is_worse_pair(self.buf[left], self.buf[largest]) {
                    largest = left;
                }
                if right < n && is_worse_pair(self.buf[right], self.buf[largest]) {
                    largest = right;
                }
                if largest == idx {
                    break;
                }
                self.buf.swap(idx, largest);
                idx = largest;
            }
            self.cutoff_d2 = self.buf[0].0;
            self.cutoff_id = self.buf[0].1;
        }
    }
}

/// Evaluate exact left-to-right squared Euclidean distances from query `q` to all `len`
/// (`<= SOA_BLOCK`) points packed in SoA layout `block_coords[axis * len .. (axis + 1) * len]`.
#[inline]
fn eval_soa_block_sq_dists(
    q: &[f64],
    block_coords: &[f64],
    len: usize,
    out: &mut [f64; SOA_BLOCK],
) {
    let out_slice = &mut out[..len];
    let col0 = &block_coords[..len];
    let q0 = q[0];
    for (dst, &c) in out_slice.iter_mut().zip(col0.iter()) {
        let diff = q0 - c;
        *dst = diff * diff;
    }
    for (axis, &qa) in q.iter().enumerate().skip(1) {
        let col = &block_coords[axis * len..(axis + 1) * len];
        for (dst, &c) in out_slice.iter_mut().zip(col.iter()) {
            let diff = qa - c;
            *dst += diff * diff;
        }
    }
}

/// Exact IEEE-754 monotonic lower bound on left-to-right squared Euclidean distance from `q`
/// to any point inside axis-aligned box `[bmin, bmax]`.
#[inline]
fn box_sq_dist(q: &[f64], bmin: &[f64], bmax: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for ((&qi, &lo), &hi) in q.iter().zip(bmin.iter()).zip(bmax.iter()) {
        let gap = if qi < lo {
            lo - qi
        } else if qi > hi {
            qi - hi
        } else {
            0.0
        };
        sum += gap * gap;
    }
    sum
}

#[inline]
fn can_prune_node(box_lb: f64, min_orig_id: usize, cutoff_d2: f64, cutoff_id: usize) -> bool {
    box_lb > cutoff_d2 || (box_lb == cutoff_d2 && min_orig_id >= cutoff_id)
}

struct Sorted1DIndex {
    vals: Vec<f64>,
    ids: Vec<usize>,
}

impl Sorted1DIndex {
    fn build(all_vals: &[f64], pool: &[usize]) -> Self {
        let mut pairs: Vec<(f64, usize)> = pool.iter().map(|&id| (all_vals[id], id)).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut vals = Vec::with_capacity(pairs.len());
        let mut ids = Vec::with_capacity(pairs.len());
        for (v, id) in pairs {
            vals.push(v);
            ids.push(id);
        }
        Self { vals, ids }
    }

    fn query_into(&self, q_val: f64, spec: QuerySpec, out_ids: &mut [usize]) -> usize {
        let m = self.vals.len();
        if spec.k == 0 || m == 0 {
            return 0;
        }
        let pos = self.vals.partition_point(|&v| v < q_val);
        let mut l_cursor = pos;
        let mut r_cursor = pos;
        let mut count = 0usize;
        let mut tie_ids: Vec<usize> = Vec::new();

        while count < spec.k {
            while spec.exclude_self && r_cursor < m && self.ids[r_cursor] == spec.target {
                r_cursor += 1;
            }
            while spec.exclude_self && l_cursor > 0 && self.ids[l_cursor - 1] == spec.target {
                l_cursor -= 1;
            }
            let has_left = l_cursor > 0;
            let has_right = r_cursor < m;
            if !has_left && !has_right {
                break;
            }
            let d_left = if has_left {
                q_val - self.vals[l_cursor - 1]
            } else {
                f64::INFINITY
            };
            let d_right = if has_right {
                self.vals[r_cursor] - q_val
            } else {
                f64::INFINITY
            };
            let d_min = d_left.min(d_right);
            if spec.caliper.is_some_and(|cap| d_min > cap) {
                break;
            }

            if d_left < d_right {
                let prev = l_cursor - 1;
                if prev == 0 {
                    out_ids[count] = self.ids[0];
                    count += 1;
                    l_cursor = 0;
                    continue;
                }
                let mut peek = prev - 1;
                let mut has_prev_tie = false;
                loop {
                    if spec.exclude_self && self.ids[peek] == spec.target {
                        if peek == 0 {
                            break;
                        }
                        peek -= 1;
                        continue;
                    }
                    has_prev_tie = (q_val - self.vals[peek]) == d_left;
                    break;
                }
                if !has_prev_tie {
                    out_ids[count] = self.ids[prev];
                    count += 1;
                    l_cursor = prev;
                    continue;
                }
            } else if d_right < d_left {
                let next = r_cursor + 1;
                let mut peek = next;
                let mut has_next_tie = false;
                while peek < m {
                    if spec.exclude_self && self.ids[peek] == spec.target {
                        peek += 1;
                        continue;
                    }
                    has_next_tie = (self.vals[peek] - q_val) == d_right;
                    break;
                }
                if !has_next_tie {
                    out_ids[count] = self.ids[r_cursor];
                    count += 1;
                    r_cursor = next;
                    continue;
                }
            }

            tie_ids.clear();
            while l_cursor > 0 && (q_val - self.vals[l_cursor - 1]) == d_min {
                l_cursor -= 1;
                let id = self.ids[l_cursor];
                if !(spec.exclude_self && id == spec.target) {
                    tie_ids.push(id);
                }
            }
            while r_cursor < m && (self.vals[r_cursor] - q_val) == d_min {
                let id = self.ids[r_cursor];
                r_cursor += 1;
                if !(spec.exclude_self && id == spec.target) {
                    tie_ids.push(id);
                }
            }
            tie_ids.sort_unstable();
            for &id in &tie_ids {
                if count == spec.k {
                    break;
                }
                out_ids[count] = id;
                count += 1;
            }
        }
        count
    }
}

#[derive(Clone, Copy)]
enum KdNodeKind {
    Leaf { start: usize, end: usize },
    Internal { left: usize, right: usize },
}

#[derive(Clone, Copy)]
struct KdNode {
    kind: KdNodeKind,
    min_orig_id: usize,
}

struct KdBuilder<'a> {
    data: &'a [f64],
    dim: usize,
    perm: Vec<usize>,
    nodes: Vec<KdNode>,
    bboxes: Vec<f64>,
    coords: Vec<f64>,
}

impl KdBuilder<'_> {
    fn build_node(&mut self, start: usize, end: usize) -> usize {
        let dim = self.dim;
        let node_idx = self.nodes.len();
        let bbox_base = self.bboxes.len();
        self.bboxes.resize(bbox_base + 2 * dim, 0.0);

        let first_id = self.perm[start];
        let first_row = &self.data[first_id * dim..(first_id + 1) * dim];
        self.bboxes[bbox_base..bbox_base + dim].copy_from_slice(first_row);
        self.bboxes[bbox_base + dim..bbox_base + 2 * dim].copy_from_slice(first_row);
        let mut min_orig_id = first_id;

        for &orig_id in &self.perm[start + 1..end] {
            if orig_id < min_orig_id {
                min_orig_id = orig_id;
            }
            let row = &self.data[orig_id * dim..(orig_id + 1) * dim];
            let (bmin, bmax) = self.bboxes[bbox_base..bbox_base + 2 * dim].split_at_mut(dim);
            for ((&v, lo), hi) in row.iter().zip(bmin.iter_mut()).zip(bmax.iter_mut()) {
                if v < *lo {
                    *lo = v;
                }
                if v > *hi {
                    *hi = v;
                }
            }
        }

        self.nodes.push(KdNode {
            kind: KdNodeKind::Leaf { start, end },
            min_orig_id,
        });

        let len = end - start;
        if len <= KD_LEAF_SIZE {
            let leaf_slice = &mut self.coords[start * dim..end * dim];
            for (slot, &orig_id) in self.perm[start..end].iter().enumerate() {
                let row = &self.data[orig_id * dim..(orig_id + 1) * dim];
                for (axis, &v) in row.iter().enumerate() {
                    leaf_slice[axis * len + slot] = v;
                }
            }
            return node_idx;
        }

        let mut split_axis = 0usize;
        let mut best_spread = -1.0_f64;
        for axis in 0..dim {
            let spread = self.bboxes[bbox_base + dim + axis] - self.bboxes[bbox_base + axis];
            if spread > best_spread {
                best_spread = spread;
                split_axis = axis;
            }
        }

        let mid = start + len / 2;
        if best_spread <= 0.0 {
            self.perm[start..end].sort_unstable();
        } else {
            let data = self.data;
            self.perm[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                data[a * dim + split_axis]
                    .total_cmp(&data[b * dim + split_axis])
                    .then_with(|| a.cmp(&b))
            });
        }

        let left = self.build_node(start, mid);
        let right = self.build_node(mid, end);
        self.nodes[node_idx].kind = KdNodeKind::Internal { left, right };
        node_idx
    }
}

struct KdTreeIndex {
    dim: usize,
    nodes: Vec<KdNode>,
    bboxes: Vec<f64>,
    coords: Vec<f64>,
    orig_ids: Vec<usize>,
}

impl KdTreeIndex {
    fn build(data: &[f64], dim: usize, pool: &[usize]) -> Self {
        let m = pool.len();
        let est_nodes = (2 * m / KD_LEAF_SIZE).max(4);
        let mut builder = KdBuilder {
            data,
            dim,
            perm: pool.to_vec(),
            nodes: Vec::with_capacity(est_nodes),
            bboxes: Vec::with_capacity(est_nodes * 2 * dim),
            coords: vec![0.0_f64; m * dim],
        };
        builder.build_node(0, m);
        Self {
            dim,
            nodes: builder.nodes,
            bboxes: builder.bboxes,
            coords: builder.coords,
            orig_ids: builder.perm,
        }
    }

    #[inline]
    fn node_min(&self, node_idx: usize) -> &[f64] {
        let base = node_idx * 2 * self.dim;
        &self.bboxes[base..base + self.dim]
    }

    #[inline]
    fn node_max(&self, node_idx: usize) -> &[f64] {
        let base = node_idx * 2 * self.dim + self.dim;
        &self.bboxes[base..base + self.dim]
    }

    fn query_with_collector<C: NeighborCollector>(
        &self,
        q: &[f64],
        target: usize,
        exclude_self: bool,
        collector: &mut C,
    ) {
        let root_lb = box_sq_dist(q, self.node_min(0), self.node_max(0));
        if can_prune_node(
            root_lb,
            self.nodes[0].min_orig_id,
            collector.cutoff_d2(),
            collector.cutoff_id(),
        ) {
            return;
        }
        let mut stack: [(usize, f64); KD_MAX_STACK] = [(0, 0.0); KD_MAX_STACK];
        stack[0] = (0, root_lb);
        let mut sp = 1usize;
        let mut d2_buf = [0.0_f64; SOA_BLOCK];

        while sp > 0 {
            sp -= 1;
            let (node_idx, node_lb) = stack[sp];
            let node = self.nodes[node_idx];
            if can_prune_node(
                node_lb,
                node.min_orig_id,
                collector.cutoff_d2(),
                collector.cutoff_id(),
            ) {
                continue;
            }
            match node.kind {
                KdNodeKind::Leaf { start, end } => {
                    let len = end - start;
                    let block = &self.coords[start * self.dim..end * self.dim];
                    eval_soa_block_sq_dists(q, block, len, &mut d2_buf);
                    let ids = &self.orig_ids[start..end];
                    if exclude_self {
                        for (&d2, &id) in d2_buf[..len].iter().zip(ids.iter()) {
                            if id != target {
                                collector.consider(d2, id);
                            }
                        }
                    } else {
                        for (&d2, &id) in d2_buf[..len].iter().zip(ids.iter()) {
                            collector.consider(d2, id);
                        }
                    }
                }
                KdNodeKind::Internal { left, right } => {
                    let lb_left = box_sq_dist(q, self.node_min(left), self.node_max(left));
                    let lb_right = box_sq_dist(q, self.node_min(right), self.node_max(right));
                    let cutoff_d2 = collector.cutoff_d2();
                    let cutoff_id = collector.cutoff_id();
                    let prune_left =
                        can_prune_node(lb_left, self.nodes[left].min_orig_id, cutoff_d2, cutoff_id);
                    let prune_right = can_prune_node(
                        lb_right,
                        self.nodes[right].min_orig_id,
                        cutoff_d2,
                        cutoff_id,
                    );
                    match (prune_left, prune_right) {
                        (true, true) => {}
                        (false, true) => {
                            stack[sp] = (left, lb_left);
                            sp += 1;
                        }
                        (true, false) => {
                            stack[sp] = (right, lb_right);
                            sp += 1;
                        }
                        (false, false) => {
                            let left_first = lb_left < lb_right
                                || (lb_left == lb_right
                                    && self.nodes[left].min_orig_id
                                        <= self.nodes[right].min_orig_id);
                            if left_first {
                                stack[sp] = (right, lb_right);
                                stack[sp + 1] = (left, lb_left);
                            } else {
                                stack[sp] = (left, lb_left);
                                stack[sp + 1] = (right, lb_right);
                            }
                            sp += 2;
                        }
                    }
                }
            }
        }
    }

    fn query_into(
        &self,
        q: &[f64],
        spec: QuerySpec,
        out_ids: &mut [usize],
        scratch: &mut Vec<(f64, usize)>,
    ) -> usize {
        if spec.k == 0 {
            return 0;
        }
        let cal = CaliperBounds::from_option(spec.caliper);
        match spec.k {
            1 => {
                let mut col = Top1::new(cal);
                self.query_with_collector(q, spec.target, spec.exclude_self, &mut col);
                col.write_ids(out_ids)
            }
            2 => {
                let mut col = Top2::new(cal);
                self.query_with_collector(q, spec.target, spec.exclude_self, &mut col);
                col.write_ids(out_ids)
            }
            k => {
                let mut col = TopKHeap::new(k, scratch, cal);
                self.query_with_collector(q, spec.target, spec.exclude_self, &mut col);
                col.finish_into(out_ids)
            }
        }
    }
}

struct FlatScanIndex {
    dim: usize,
    coords: Vec<f64>,
    orig_ids: Vec<usize>,
}

impl FlatScanIndex {
    fn build(data: &[f64], dim: usize, pool: &[usize]) -> Self {
        let m = pool.len();
        let orig_ids = pool.to_vec();
        let mut coords = vec![0.0_f64; m * dim];
        let mut start = 0usize;
        while start < m {
            let end = (start + SOA_BLOCK).min(m);
            let len = end - start;
            let block = &mut coords[start * dim..end * dim];
            for (slot, &orig_id) in pool[start..end].iter().enumerate() {
                let row = &data[orig_id * dim..(orig_id + 1) * dim];
                for (axis, &v) in row.iter().enumerate() {
                    block[axis * len + slot] = v;
                }
            }
            start = end;
        }
        Self {
            dim,
            coords,
            orig_ids,
        }
    }

    fn query_with_collector<C: NeighborCollector>(
        &self,
        q: &[f64],
        target: usize,
        exclude_self: bool,
        collector: &mut C,
    ) {
        let m = self.orig_ids.len();
        let mut d2_buf = [0.0_f64; SOA_BLOCK];
        let mut start = 0usize;
        while start < m {
            let end = (start + SOA_BLOCK).min(m);
            let len = end - start;
            let block = &self.coords[start * self.dim..end * self.dim];
            eval_soa_block_sq_dists(q, block, len, &mut d2_buf);
            let ids = &self.orig_ids[start..end];
            if exclude_self {
                for (&d2, &id) in d2_buf[..len].iter().zip(ids.iter()) {
                    if id != target {
                        collector.consider(d2, id);
                    }
                }
            } else {
                for (&d2, &id) in d2_buf[..len].iter().zip(ids.iter()) {
                    collector.consider(d2, id);
                }
            }
            start = end;
        }
    }

    fn query_into(
        &self,
        q: &[f64],
        spec: QuerySpec,
        out_ids: &mut [usize],
        scratch: &mut Vec<(f64, usize)>,
    ) -> usize {
        if spec.k == 0 {
            return 0;
        }
        let cal = CaliperBounds::from_option(spec.caliper);
        match spec.k {
            1 => {
                let mut col = Top1::new(cal);
                self.query_with_collector(q, spec.target, spec.exclude_self, &mut col);
                col.write_ids(out_ids)
            }
            2 => {
                let mut col = Top2::new(cal);
                self.query_with_collector(q, spec.target, spec.exclude_self, &mut col);
                col.write_ids(out_ids)
            }
            k => {
                let mut col = TopKHeap::new(k, scratch, cal);
                self.query_with_collector(q, spec.target, spec.exclude_self, &mut col);
                col.finish_into(out_ids)
            }
        }
    }
}

enum PoolIndex {
    ZeroRank { pool: Vec<usize> },
    Scalar1D(Sorted1DIndex),
    KdTree(KdTreeIndex),
    FlatScan(FlatScanIndex),
}

impl PoolIndex {
    fn build(embedding: &MatchingEmbedding<'_>, pool: &[usize], max_k: usize) -> Self {
        match embedding {
            MatchingEmbedding::ZeroRank => Self::ZeroRank {
                pool: pool.to_vec(),
            },
            MatchingEmbedding::Scalar1D(vals) => {
                Self::Scalar1D(Sorted1DIndex::build(vals.as_ref(), pool))
            }
            MatchingEmbedding::Dense { data, dim } => {
                let min_n_for_kd = if *dim <= 8 {
                    4 * KD_LEAF_SIZE
                } else {
                    16 * KD_LEAF_SIZE
                };
                let use_kd = *dim >= 2
                    && *dim <= 12
                    && pool.len() >= min_n_for_kd
                    && max_k.saturating_mul(4) < pool.len();
                if use_kd {
                    Self::KdTree(KdTreeIndex::build(data, *dim, pool))
                } else {
                    Self::FlatScan(FlatScanIndex::build(data, *dim, pool))
                }
            }
        }
    }

    fn query_into(
        &self,
        embedding: &MatchingEmbedding<'_>,
        spec: QuerySpec,
        out_ids: &mut [usize],
        scratch: &mut Vec<(f64, usize)>,
    ) -> usize {
        if spec.k == 0 {
            return 0;
        }
        match (self, embedding) {
            (Self::ZeroRank { pool }, _) => {
                let mut count = 0usize;
                for &id in pool {
                    if spec.exclude_self && id == spec.target {
                        continue;
                    }
                    out_ids[count] = id;
                    count += 1;
                    if count == spec.k {
                        break;
                    }
                }
                count
            }
            (Self::Scalar1D(idx), MatchingEmbedding::Scalar1D(vals)) => {
                idx.query_into(vals[spec.target], spec, out_ids)
            }
            (Self::KdTree(kd), MatchingEmbedding::Dense { data, dim }) => {
                let dim = *dim;
                let q = &data[spec.target * dim..(spec.target + 1) * dim];
                kd.query_into(q, spec, out_ids, scratch)
            }
            (Self::FlatScan(scan), MatchingEmbedding::Dense { data, dim }) => {
                let dim = *dim;
                let q = &data[spec.target * dim..(spec.target + 1) * dim];
                scan.query_into(q, spec, out_ids, scratch)
            }
            _ => 0,
        }
    }
}

fn fit_ols_intercept_pred_rows(
    x_all: MatRef<'_, f64>,
    arm_rows: &[usize],
    y_all: &[f64],
) -> SoResult<Vec<f64>> {
    let n_arm = arm_rows.len();
    let n_all = x_all.nrows();
    let p = x_all.ncols();
    let y_arm: Vec<f64> = arm_rows.iter().map(|&i| y_all[i]).collect();
    if n_arm <= p + 1 {
        let m = mean_slice(&y_arm);
        return Ok(vec![m; n_all]);
    }

    // Center and equilibrate each covariate column with Sterbenz shift removal and exact
    // power-of-two pre-scaling so shifted (+1e7) and extreme-scale ([1e-140, 1e140])
    // covariates never trip ColPivQrSolver's relative rank tolerance.
    let nf = n_arm as f64;
    let mut stats = Vec::with_capacity(p);
    for j in 0..p {
        let s = if let Ok(col) = x_all.col(j)
            && let Some(slice) = col.try_as_col_major_slice()
        {
            compute_single_column_stats_iter(arm_rows.iter().map(|&i| slice[i]), nf, nf)
        } else {
            compute_single_column_stats_iter(arm_rows.iter().map(|&i| x_all[(i, j)]), nf, nf)
        };
        stats.push(s);
    }

    let inv_sd_pow2: Vec<f64> = stats
        .iter()
        .map(|s| {
            if s.active {
                nearest_pow2_scale(s.sd_scaled).recip()
            } else {
                0.0
            }
        })
        .collect();

    let design_arm = Mat::from_fn(n_arm, p + 1, |i, j| {
        if j == 0 {
            1.0
        } else {
            let col_idx = j - 1;
            let s = stats[col_idx];
            if s.active {
                ((x_all[(arm_rows[i], col_idx)] - s.anchor) / s.pre_scale - s.mean_scaled)
                    * inv_sd_pow2[col_idx]
            } else {
                0.0
            }
        }
    });
    let Ok(qr) = ColPivQrSolver::factor(design_arm.as_ref(), None) else {
        let m = mean_slice(&y_arm);
        return Ok(vec![m; n_all]);
    };
    let Ok(beta_col) = qr.solve_ls(col_ref_from_slice(&y_arm)) else {
        let m = mean_slice(&y_arm);
        return Ok(vec![m; n_all]);
    };
    let beta = col_to_vec(beta_col.as_ref());

    // Predict across all rows directly in exact left-to-right column order (bitwise identical
    // across C-order and F-order layouts) without materializing `design_all`.
    let mut pred = vec![beta[0]; n_all];
    if let Some(raw) = x_all.try_as_row_major_slice() {
        for (dst, row) in pred.iter_mut().zip(raw.chunks_exact(p)) {
            let mut acc = *dst;
            for j in 0..p {
                let s = stats[j];
                if s.active {
                    let scaled =
                        ((row[j] - s.anchor) / s.pre_scale - s.mean_scaled) * inv_sd_pow2[j];
                    acc += beta[j + 1] * scaled;
                }
            }
            *dst = acc;
        }
    } else {
        for j in 0..p {
            let s = stats[j];
            if !s.active {
                continue;
            }
            let bj = beta[j + 1];
            let inv_s = inv_sd_pow2[j];
            if let Ok(col) = x_all.col(j)
                && let Some(slice) = col.try_as_col_major_slice()
            {
                for (dst, &v) in pred.iter_mut().zip(slice.iter()) {
                    let scaled = ((v - s.anchor) / s.pre_scale - s.mean_scaled) * inv_s;
                    *dst += bj * scaled;
                }
            } else {
                for (i, dst) in pred.iter_mut().enumerate() {
                    let scaled = ((x_all[(i, j)] - s.anchor) / s.pre_scale - s.mean_scaled) * inv_s;
                    *dst += bj * scaled;
                }
            }
        }
    }
    Ok(pred)
}

#[inline]
fn compute_unit_tau(
    i: usize,
    is_treated: bool,
    nbrs: &[usize],
    y: &[f64],
    mu0_hat: Option<&[f64]>,
    mu1_hat: Option<&[f64]>,
) -> f64 {
    let k_actual = nbrs.len() as f64;
    if is_treated {
        let sum_cf: f64 = match mu0_hat {
            Some(m0) => {
                let m0_i = m0[i];
                nbrs.iter().map(|&j| y[j] + (m0_i - m0[j])).sum()
            }
            None => nbrs.iter().map(|&j| y[j]).sum(),
        };
        y[i] - sum_cf / k_actual
    } else {
        let sum_cf: f64 = match mu1_hat {
            Some(m1) => {
                let m1_i = m1[i];
                nbrs.iter().map(|&j| y[j] + (m1_i - m1[j])).sum()
            }
            None => nbrs.iter().map(|&j| y[j]).sum(),
        };
        sum_cf / k_actual - y[i]
    }
}

#[inline]
fn compute_unit_sigma2(i: usize, same_nbrs: &[usize], y: &[f64]) -> f64 {
    if same_nbrs.is_empty() {
        return 0.0;
    }
    let l_f = same_nbrs.len() as f64;
    let y_bar = same_nbrs.iter().map(|&j| y[j]).sum::<f64>() / l_f;
    let diff = y[i] - y_bar;
    (l_f / (l_f + 1.0)) * diff * diff
}

impl MatchingEstimator {
    /// Fit nearest-$k$ covariate or propensity-score matching with optional Abadie–Imbens
    /// regression bias correction and exact Abadie–Imbens (2006) analytical standard errors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, invalid caliper/neighbor
    /// count, or if fewer than 2 matched units remain.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        config: &MatchingConfig,
    ) -> SoResult<MatchingResult> {
        let (n, _) = validate_x_and_y("MatchingEstimator::fit", x, y)?;
        validate_vec_len("MatchingEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("MatchingEstimator::fit treat", treat)?;
        validate_alpha("MatchingEstimator::fit", config.alpha)?;
        if config.n_neighbors == 0 {
            return Err(SoError::InvalidInput(
                "MatchingConfig::n_neighbors must be >= 1".to_owned(),
            ));
        }
        if let Some(cal) = config.caliper {
            validate_positive("MatchingConfig::caliper", cal)?;
        }

        let mut treated_rows = Vec::new();
        let mut control_rows = Vec::new();
        for (i, &d) in treat.iter().enumerate() {
            if d >= 0.5 {
                treated_rows.push(i);
            } else {
                control_rows.push(i);
            }
        }
        if treated_rows.len() < 2 || control_rows.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "MatchingEstimator treated/control arms".to_owned(),
                required: 2,
                actual: treated_rows.len().min(control_rows.len()),
            });
        }

        let embedding = MatchingEmbedding::build(x, &config.metric)?;

        // Optional Abadie-Imbens (2011) linear regression bias-adjustment functions mu_0(x), mu_1(x).
        let (mu0_hat, mu1_hat) = if config.bias_adjustment {
            match config.estimand {
                CausalEstimand::Ate => {
                    let (r0, r1) = if n >= 256 {
                        rayon::join(
                            || fit_ols_intercept_pred_rows(x, &control_rows, y),
                            || fit_ols_intercept_pred_rows(x, &treated_rows, y),
                        )
                    } else {
                        (
                            fit_ols_intercept_pred_rows(x, &control_rows, y),
                            fit_ols_intercept_pred_rows(x, &treated_rows, y),
                        )
                    };
                    (Some(r0?), Some(r1?))
                }
                CausalEstimand::Att => (
                    Some(fit_ols_intercept_pred_rows(x, &control_rows, y)?),
                    None,
                ),
            }
        } else {
            (None, None)
        };

        let m_req = config.n_neighbors;
        let l_var = m_req.max(2);
        let max_pool = control_rows.len().max(treated_rows.len());
        let opp_stride = m_req.min(max_pool).max(1);
        let same_stride = l_var.min(max_pool.saturating_sub(1)).max(1);
        let max_k_ctrl = m_req.max(l_var).min(control_rows.len());
        let max_k_trt = m_req.max(l_var).min(treated_rows.len());

        let (control_index, treated_index) = if n >= 512 {
            rayon::join(
                || PoolIndex::build(&embedding, &control_rows, max_k_ctrl),
                || PoolIndex::build(&embedding, &treated_rows, max_k_trt),
            )
        } else {
            (
                PoolIndex::build(&embedding, &control_rows, max_k_ctrl),
                PoolIndex::build(&embedding, &treated_rows, max_k_trt),
            )
        };

        let mf = m_req as f64;
        let (estimate, var_est, n_matched, n_dropped, match_counts) = if config.estimand
            == CausalEstimand::Ate
            && config.caliper.is_none()
        {
            // Fused single-pass ATE path (no caliper): every unit is guaranteed matched, so
            // opposite-arm counterfactual matching and same-arm conditional variance queries
            // share one chunked parallel dispatch and zero per-query heap allocations.
            let mut tau_vals = vec![0.0_f64; n];
            let mut sigma2 = vec![0.0_f64; n];
            let mut opp_lens = vec![0usize; n];
            let mut opp_nbrs = vec![0usize; n * opp_stride];

            let run_chunk = |chunk_idx: usize,
                             tau_c: &mut [f64],
                             sig_c: &mut [f64],
                             len_c: &mut [usize],
                             nbr_c: &mut [usize]| {
                let base = chunk_idx * MATCH_PAR_CHUNK;
                let mut scratch: Vec<(f64, usize)> = Vec::new();
                let mut same_ids = vec![0usize; same_stride];
                for offset in 0..tau_c.len() {
                    let i = base + offset;
                    let is_treated = treat[i] >= 0.5;
                    let (opp_idx, opp_len, same_idx, same_len) = if is_treated {
                        (
                            &control_index,
                            control_rows.len(),
                            &treated_index,
                            treated_rows.len(),
                        )
                    } else {
                        (
                            &treated_index,
                            treated_rows.len(),
                            &control_index,
                            control_rows.len(),
                        )
                    };
                    let k_opp = m_req.min(opp_len);
                    let dst_nbrs = &mut nbr_c[offset * opp_stride..(offset + 1) * opp_stride];
                    let got_opp = opp_idx.query_into(
                        &embedding,
                        QuerySpec {
                            target: i,
                            k: k_opp,
                            caliper: None,
                            exclude_self: false,
                        },
                        dst_nbrs,
                        &mut scratch,
                    );
                    len_c[offset] = got_opp;
                    tau_c[offset] = compute_unit_tau(
                        i,
                        is_treated,
                        &dst_nbrs[..got_opp],
                        y,
                        mu0_hat.as_deref(),
                        mu1_hat.as_deref(),
                    );

                    let k_same = l_var.min(same_len.saturating_sub(1));
                    let got_same = same_idx.query_into(
                        &embedding,
                        QuerySpec {
                            target: i,
                            k: k_same,
                            caliper: None,
                            exclude_self: true,
                        },
                        &mut same_ids,
                        &mut scratch,
                    );
                    sig_c[offset] = compute_unit_sigma2(i, &same_ids[..got_same], y);
                }
            };

            if n >= MATCH_PAR_THRESHOLD {
                tau_vals
                    .par_chunks_mut(MATCH_PAR_CHUNK)
                    .zip(sigma2.par_chunks_mut(MATCH_PAR_CHUNK))
                    .zip(opp_lens.par_chunks_mut(MATCH_PAR_CHUNK))
                    .zip(opp_nbrs.par_chunks_mut(MATCH_PAR_CHUNK * opp_stride))
                    .enumerate()
                    .for_each(|(chunk_idx, (((tau_c, sig_c), len_c), nbr_c))| {
                        run_chunk(chunk_idx, tau_c, sig_c, len_c, nbr_c);
                    });
            } else {
                tau_vals
                    .chunks_mut(MATCH_PAR_CHUNK)
                    .zip(sigma2.chunks_mut(MATCH_PAR_CHUNK))
                    .zip(opp_lens.chunks_mut(MATCH_PAR_CHUNK))
                    .zip(opp_nbrs.chunks_mut(MATCH_PAR_CHUNK * opp_stride))
                    .enumerate()
                    .for_each(|(chunk_idx, (((tau_c, sig_c), len_c), nbr_c))| {
                        run_chunk(chunk_idx, tau_c, sig_c, len_c, nbr_c);
                    });
            }

            let mut match_counts = vec![0.0_f64; n];
            for (i, &got) in opp_lens.iter().enumerate() {
                let w_nbr = 1.0 / (got as f64);
                for &j in &opp_nbrs[i * opp_stride..i * opp_stride + got] {
                    match_counts[j] += w_nbr;
                }
            }

            let n_m_f = n as f64;
            let estimate = tau_vals.iter().sum::<f64>() / n_m_f;
            let het_ss: f64 = tau_vals.iter().map(|&ti| (ti - estimate).powi(2)).sum();
            let cond_var_term: f64 = (0..n)
                .map(|i| {
                    let km = match_counts[i];
                    (km * km + ((2.0 * mf - 1.0) / mf) * km) * sigma2[i]
                })
                .sum();
            let cond_floor: f64 = (0..n)
                .map(|i| (1.0 + match_counts[i]).powi(2) * sigma2[i])
                .sum();
            let var_est = ((het_ss + cond_var_term).max(cond_floor)) / (n_m_f * n_m_f);
            (estimate, var_est, n, 0usize, match_counts)
        } else {
            // General path for ATT and/or caliper-constrained ATE.
            let targets: Vec<usize> = match config.estimand {
                CausalEstimand::Ate => (0..n).collect(),
                CausalEstimand::Att => treated_rows.clone(),
            };
            let n_targets = targets.len();
            let mut opp_lens = vec![0usize; n_targets];
            let mut opp_nbrs = vec![0usize; n_targets * opp_stride];
            let mut opp_tau = vec![0.0_f64; n_targets];

            let run_opp_chunk =
                |t_chunk: &[usize], len_c: &mut [usize], nbr_c: &mut [usize], tau_c: &mut [f64]| {
                    let mut scratch: Vec<(f64, usize)> = Vec::new();
                    for (offset, &i) in t_chunk.iter().enumerate() {
                        let is_treated = treat[i] >= 0.5;
                        let (opp_idx, opp_len) = if is_treated {
                            (&control_index, control_rows.len())
                        } else {
                            (&treated_index, treated_rows.len())
                        };
                        let k_opp = m_req.min(opp_len);
                        let dst_nbrs = &mut nbr_c[offset * opp_stride..(offset + 1) * opp_stride];
                        let got = opp_idx.query_into(
                            &embedding,
                            QuerySpec {
                                target: i,
                                k: k_opp,
                                caliper: config.caliper,
                                exclude_self: false,
                            },
                            dst_nbrs,
                            &mut scratch,
                        );
                        len_c[offset] = got;
                        if got > 0 {
                            tau_c[offset] = compute_unit_tau(
                                i,
                                is_treated,
                                &dst_nbrs[..got],
                                y,
                                mu0_hat.as_deref(),
                                mu1_hat.as_deref(),
                            );
                        }
                    }
                };

            if n_targets >= MATCH_PAR_THRESHOLD {
                targets
                    .par_chunks(MATCH_PAR_CHUNK)
                    .zip(opp_lens.par_chunks_mut(MATCH_PAR_CHUNK))
                    .zip(opp_nbrs.par_chunks_mut(MATCH_PAR_CHUNK * opp_stride))
                    .zip(opp_tau.par_chunks_mut(MATCH_PAR_CHUNK))
                    .for_each(|(((t_c, len_c), nbr_c), tau_c)| {
                        run_opp_chunk(t_c, len_c, nbr_c, tau_c);
                    });
            } else {
                targets
                    .chunks(MATCH_PAR_CHUNK)
                    .zip(opp_lens.chunks_mut(MATCH_PAR_CHUNK))
                    .zip(opp_nbrs.chunks_mut(MATCH_PAR_CHUNK * opp_stride))
                    .zip(opp_tau.chunks_mut(MATCH_PAR_CHUNK))
                    .for_each(|(((t_c, len_c), nbr_c), tau_c)| {
                        run_opp_chunk(t_c, len_c, nbr_c, tau_c);
                    });
            }

            let mut match_counts = vec![0.0_f64; n];
            let mut tau_i_vals = Vec::with_capacity(n_targets);
            let mut matched_flags = vec![false; n];
            let mut n_dropped = 0usize;

            for (slot, &i) in targets.iter().enumerate() {
                let got = opp_lens[slot];
                if got == 0 {
                    n_dropped += 1;
                    continue;
                }
                matched_flags[i] = true;
                let w_nbr = 1.0 / (got as f64);
                for &j in &opp_nbrs[slot * opp_stride..slot * opp_stride + got] {
                    match_counts[j] += w_nbr;
                }
                tau_i_vals.push(opp_tau[slot]);
            }

            let n_matched = tau_i_vals.len();
            if n_matched < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "MatchingEstimator matched sample".to_owned(),
                    required: 2,
                    actual: n_matched,
                });
            }

            let n_m_f = n_matched as f64;
            let estimate = tau_i_vals.iter().sum::<f64>() / n_m_f;

            // Conditional variance sigma_i^2 via nearest-L same-arm matches
            // (Abadie & Imbens 2006 Eq. 14). Only units that are matched or reused
            // contribute non-zero weight to the variance estimator.
            let active_var_units: Vec<usize> = (0..n)
                .filter(|&i| matched_flags[i] || match_counts[i] > 0.0)
                .collect();
            let mut active_sigma2 = vec![0.0_f64; active_var_units.len()];

            let run_var_chunk = |u_chunk: &[usize], sig_c: &mut [f64]| {
                let mut scratch: Vec<(f64, usize)> = Vec::new();
                let mut same_ids = vec![0usize; same_stride];
                for (&i, dst) in u_chunk.iter().zip(sig_c.iter_mut()) {
                    let (same_idx, same_len) = if treat[i] >= 0.5 {
                        (&treated_index, treated_rows.len())
                    } else {
                        (&control_index, control_rows.len())
                    };
                    let k_same = l_var.min(same_len.saturating_sub(1));
                    let got = same_idx.query_into(
                        &embedding,
                        QuerySpec {
                            target: i,
                            k: k_same,
                            caliper: None,
                            exclude_self: true,
                        },
                        &mut same_ids,
                        &mut scratch,
                    );
                    *dst = compute_unit_sigma2(i, &same_ids[..got], y);
                }
            };

            if active_var_units.len() >= MATCH_PAR_THRESHOLD {
                active_var_units
                    .par_chunks(MATCH_PAR_CHUNK)
                    .zip(active_sigma2.par_chunks_mut(MATCH_PAR_CHUNK))
                    .for_each(|(u_c, sig_c)| run_var_chunk(u_c, sig_c));
            } else {
                active_var_units
                    .chunks(MATCH_PAR_CHUNK)
                    .zip(active_sigma2.chunks_mut(MATCH_PAR_CHUNK))
                    .for_each(|(u_c, sig_c)| run_var_chunk(u_c, sig_c));
            }

            let mut sigma2 = vec![0.0_f64; n];
            for (&i, &s2) in active_var_units.iter().zip(active_sigma2.iter()) {
                sigma2[i] = s2;
            }

            let het_ss: f64 = tau_i_vals.iter().map(|&ti| (ti - estimate).powi(2)).sum();
            let var_est = match config.estimand {
                CausalEstimand::Ate => {
                    let cond_var_term: f64 = (0..n)
                        .map(|i| {
                            let km = match_counts[i];
                            (km * km + ((2.0 * mf - 1.0) / mf) * km) * sigma2[i]
                        })
                        .sum();
                    let cond_floor: f64 = (0..n)
                        .map(|i| {
                            let base = if matched_flags[i] { 1.0 } else { 0.0 };
                            (base + match_counts[i]).powi(2) * sigma2[i]
                        })
                        .sum();
                    ((het_ss + cond_var_term).max(cond_floor)) / (n_m_f * n_m_f)
                }
                CausalEstimand::Att => {
                    let adj_ctrl: f64 = control_rows
                        .iter()
                        .map(|&i| {
                            let km = match_counts[i];
                            (km * km - km / mf) * sigma2[i]
                        })
                        .sum();
                    let cond_floor: f64 = treated_rows
                        .iter()
                        .filter(|&&i| matched_flags[i])
                        .map(|&i| sigma2[i])
                        .sum::<f64>()
                        + control_rows
                            .iter()
                            .map(|&i| match_counts[i].powi(2) * sigma2[i])
                            .sum::<f64>();
                    ((het_ss + adj_ctrl).max(cond_floor)) / (n_m_f * n_m_f)
                }
            };
            (estimate, var_est, n_matched, n_dropped, match_counts)
        };

        let std_error = var_est.max(0.0).sqrt();
        let z_stat = if std_error > 0.0 {
            estimate / std_error
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(z_stat);
        let half = normal_crit(config.alpha) * std_error;
        let conf_int = ConfInt::new(estimate - half, estimate + half, 1.0 - config.alpha)?;

        Ok(MatchingResult {
            estimate,
            std_error,
            z_stat,
            p_value,
            conf_int,
            estimand: config.estimand,
            n_matched,
            n_dropped,
            match_counts,
        })
    }
}

// ============================================================================
// 3. Classical Propensity-Score & Doubly Robust Estimators (IPW, AIPW, TMLE)
// ============================================================================

/// Shared inference result returned by [`IpwEstimator`] and [`AipwEstimator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassicalCausalResult {
    /// Point estimate of the causal effect (ATE or ATT).
    pub estimate: f64,
    /// Analytical influence-function standard error.
    pub std_error: f64,
    /// Asymptotic $z$-statistic.
    pub z_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// `(1 - alpha)` normal confidence interval.
    pub conf_int: ConfInt,
    /// Observation-level centered influence function values $\hat{\psi}_i$.
    pub influence_function: Vec<f64>,
    /// Clipped estimated propensity scores $\hat{e}(X_i)$.
    pub propensity_scores: Vec<f64>,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Target estimand (`Ate` or `Att`).
    pub estimand: CausalEstimand,
}

fn finalize_eif_result(
    estimate: f64,
    eif_centered: Vec<f64>,
    propensity_scores: Vec<f64>,
    estimand: CausalEstimand,
    alpha: f64,
) -> SoResult<ClassicalCausalResult> {
    let n = eif_centered.len();
    let var = if n >= 2 {
        eif_centered.iter().map(|&v| v * v).sum::<f64>() / ((n * (n - 1)) as f64)
    } else {
        0.0
    };
    let std_error = var.max(0.0).sqrt();
    let z_stat = if std_error > 0.0 {
        estimate / std_error
    } else {
        0.0
    };
    let p_value = normal_two_sided_p(z_stat);
    let half = normal_crit(alpha) * std_error;
    let conf_int = ConfInt::new(estimate - half, estimate + half, 1.0 - alpha)?;

    Ok(ClassicalCausalResult {
        estimate,
        std_error,
        z_stat,
        p_value,
        conf_int,
        influence_function: eif_centered,
        propensity_scores,
        n_obs: n,
        estimand,
    })
}

/// Configuration for [`IpwEstimator::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IpwConfig {
    /// Target estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Use stabilized Hajek weights (`true`, default) instead of raw Horvitz–Thompson (`false`).
    pub stabilized: bool,
    /// Number of cross-fitting folds (`>= 2` cross-fits propensity; `1` fits in-sample; default `5`).
    pub n_folds: usize,
    /// Symmetric clipping floor/ceiling for propensity scores (default `0.01`).
    pub propensity_clip: f64,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for IpwConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            stabilized: true,
            n_folds: 5,
            propensity_clip: 0.01,
            alpha: 0.05,
            seed: 42,
        }
    }
}

/// Inverse Probability Weighting (Horvitz–Thompson and Stabilized Hajek IPW) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct IpwEstimator;

impl IpwEstimator {
    /// Fit IPW (Horvitz–Thompson or Stabilized Hajek) for ATE or ATT with analytical
    /// influence-function standard errors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, or propensity fitting failure.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        propensity_factory: &dyn ClassifierFactory,
        config: &IpwConfig,
    ) -> SoResult<ClassicalCausalResult> {
        let (n, _) = validate_x_and_y("IpwEstimator::fit", x, y)?;
        validate_vec_len("IpwEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("IpwEstimator::fit treat", treat)?;
        validate_propensity_clip("IpwEstimator::fit", config.propensity_clip)?;
        validate_alpha("IpwEstimator::fit", config.alpha)?;

        let n_treated = treat.iter().filter(|&&d| d >= 0.5).count();
        if n_treated < 2 || n - n_treated < 2 {
            return Err(SoError::InsufficientObservations {
                context: "IpwEstimator::fit treatment arms".to_owned(),
                required: 2,
                actual: n_treated.min(n - n_treated),
            });
        }

        let prop = if config.n_folds <= 1 {
            let fitted = propensity_factory.fit(x, treat, None, config.seed)?;
            fitted
                .predict_proba(x)?
                .into_iter()
                .map(|p| p.clamp(config.propensity_clip, 1.0 - config.propensity_clip))
                .collect::<Vec<_>>()
        } else {
            let strata: Vec<i32> = treat.iter().map(|&d| i32::from(d >= 0.5)).collect();
            let mut rng = SoRng::seed(config.seed);
            let folds = build_folds(n, config.n_folds, Some(&strata), None, &mut rng)?;
            cross_fit_classifier(
                x,
                treat,
                &folds,
                propensity_factory,
                config.propensity_clip,
                rng.split_stream(1).seed_value(),
            )?
        };

        let nf = n as f64;
        let (estimate, eif) = match (config.estimand, config.stabilized) {
            (CausalEstimand::Ate, false) => {
                let raw: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        d * y[i] / e - (1.0 - d) * y[i] / (1.0 - e)
                    })
                    .collect();
                let est = mean_slice(&raw);
                let centered: Vec<f64> = raw.into_iter().map(|v| v - est).collect();
                (est, centered)
            }
            (CausalEstimand::Ate, true) => {
                let w1: Vec<f64> = (0..n).map(|i| treat[i] / prop[i]).collect();
                let w0: Vec<f64> = (0..n).map(|i| (1.0 - treat[i]) / (1.0 - prop[i])).collect();
                let sum_w1: f64 = w1.iter().sum();
                let sum_w0: f64 = w0.iter().sum();
                let mu1 = w1.iter().zip(y.iter()).map(|(&w, &yi)| w * yi).sum::<f64>() / sum_w1;
                let mu0 = w0.iter().zip(y.iter()).map(|(&w, &yi)| w * yi).sum::<f64>() / sum_w0;
                let est = mu1 - mu0;
                let bar_w1 = sum_w1 / nf;
                let bar_w0 = sum_w0 / nf;
                let centered: Vec<f64> = (0..n)
                    .map(|i| w1[i] * (y[i] - mu1) / bar_w1 - w0[i] * (y[i] - mu0) / bar_w0)
                    .collect();
                (est, centered)
            }
            (CausalEstimand::Att, false) => {
                let p_hat = (n_treated as f64) / nf;
                let mut est = 0.0_f64;
                for i in 0..n {
                    let d = treat[i];
                    let e = prop[i];
                    est += (d - (1.0 - d) * e / (1.0 - e)) * y[i];
                }
                est /= nf * p_hat;
                let centered: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        ((d - (1.0 - d) * e / (1.0 - e)) * y[i] - d * est) / p_hat
                    })
                    .collect();
                (est, centered)
            }
            (CausalEstimand::Att, true) => {
                let p_hat = (n_treated as f64) / nf;
                let w0: Vec<f64> = (0..n)
                    .map(|i| (1.0 - treat[i]) * prop[i] / (1.0 - prop[i]))
                    .collect();
                let sum_w0: f64 = w0.iter().sum();
                let mu1 = treat
                    .iter()
                    .zip(y.iter())
                    .map(|(&d, &yi)| d * yi)
                    .sum::<f64>()
                    / (n_treated as f64);
                let mu0 = w0.iter().zip(y.iter()).map(|(&w, &yi)| w * yi).sum::<f64>() / sum_w0;
                let est = mu1 - mu0;
                let bar_w0 = sum_w0 / nf;
                let centered: Vec<f64> = (0..n)
                    .map(|i| treat[i] * (y[i] - mu1) / p_hat - w0[i] * (y[i] - mu0) / bar_w0)
                    .collect();
                (est, centered)
            }
        };

        finalize_eif_result(estimate, eif, prop, config.estimand, config.alpha)
    }
}

/// Configuration for [`AipwEstimator::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AipwConfig {
    /// Target estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Number of cross-fitting folds (`>= 2`; default `5`).
    pub n_folds: usize,
    /// Symmetric propensity clipping margin (default `0.01`).
    pub propensity_clip: f64,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for AipwConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            n_folds: 5,
            propensity_clip: 0.01,
            alpha: 0.05,
            seed: 42,
        }
    }
}

/// Cross-fitted Doubly Robust Augmented IPW (AIPW) estimator with exact Efficient
/// Influence Function (EIF) standard errors.
#[derive(Debug, Clone, Copy, Default)]
pub struct AipwEstimator;

impl AipwEstimator {
    /// Fit cross-fitted AIPW for ATE or ATT using arbitrary `outcome_factory` and
    /// `propensity_factory` nuisance learners.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        outcome_factory: &dyn RegressorFactory,
        propensity_factory: &dyn ClassifierFactory,
        config: &AipwConfig,
    ) -> SoResult<ClassicalCausalResult> {
        let (n, _) = validate_x_and_y("AipwEstimator::fit", x, y)?;
        validate_vec_len("AipwEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("AipwEstimator::fit treat", treat)?;
        validate_propensity_clip("AipwEstimator::fit", config.propensity_clip)?;
        validate_alpha("AipwEstimator::fit", config.alpha)?;

        let n_treated = treat.iter().filter(|&&d| d >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "AipwEstimator::fit treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let strata: Vec<i32> = treat.iter().map(|&d| i32::from(d >= 0.5)).collect();
        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(n, config.n_folds, Some(&strata), None, &mut rng)?;
        let mask0: Vec<bool> = treat.iter().map(|&d| d < 0.5).collect();
        let mask1: Vec<bool> = treat.iter().map(|&d| d >= 0.5).collect();

        let prop = cross_fit_classifier(
            x,
            treat,
            &folds,
            propensity_factory,
            config.propensity_clip,
            rng.split_stream(1).seed_value(),
        )?;
        let mu0 = cross_fit_subset_regressor(
            x,
            y,
            Some(&mask0),
            &folds,
            outcome_factory,
            rng.split_stream(2).seed_value(),
        )?;
        let mu1 = match config.estimand {
            CausalEstimand::Ate => Some(cross_fit_subset_regressor(
                x,
                y,
                Some(&mask1),
                &folds,
                outcome_factory,
                rng.split_stream(3).seed_value(),
            )?),
            CausalEstimand::Att => None,
        };

        let nf = n as f64;
        let (estimate, eif) = match config.estimand {
            CausalEstimand::Ate => {
                let m1 = mu1.as_deref().unwrap_or(&mu0);
                let scores: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        m1[i] - mu0[i] + d * (y[i] - m1[i]) / e
                            - (1.0 - d) * (y[i] - mu0[i]) / (1.0 - e)
                    })
                    .collect();
                let est = mean_slice(&scores);
                let centered: Vec<f64> = scores.into_iter().map(|v| v - est).collect();
                (est, centered)
            }
            CausalEstimand::Att => {
                let p_hat = (n_treated as f64) / nf;
                let mut sum_num = 0.0_f64;
                for i in 0..n {
                    let d = treat[i];
                    let e = prop[i];
                    sum_num += d * (y[i] - mu0[i]) - (1.0 - d) * (e / (1.0 - e)) * (y[i] - mu0[i]);
                }
                let est = sum_num / (nf * p_hat);
                let centered: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        (d * (y[i] - mu0[i] - est) - (1.0 - d) * (e / (1.0 - e)) * (y[i] - mu0[i]))
                            / p_hat
                    })
                    .collect();
                (est, centered)
            }
        };

        finalize_eif_result(estimate, eif, prop, config.estimand, config.alpha)
    }
}

// ============================================================================
// 4. Targeted Maximum Likelihood Estimation (van der Laan & Rubin 2006)
// ============================================================================

/// Configuration for [`TmleEstimator::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TmleConfig {
    /// Target estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Number of cross-fitting folds (`>= 2` for CV-TMLE; `1` for classical in-sample TMLE; default `5`).
    pub n_folds: usize,
    /// Symmetric propensity clipping margin (default `0.01`).
    pub propensity_clip: f64,
    /// Maximum 1D Newton-Raphson targeting iterations (default `100`).
    pub max_iter: usize,
    /// Convergence tolerance on targeting score $|s(\epsilon)|$ (default `1e-10`).
    pub tol: f64,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for TmleConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            n_folds: 5,
            propensity_clip: 0.01,
            max_iter: 100,
            tol: 1e-10,
            alpha: 0.05,
            seed: 42,
        }
    }
}

/// Fitted Targeted Maximum Likelihood Estimation (TMLE) result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmleResult {
    /// Rescaled TMLE point estimate (ATE or ATT).
    pub estimate: f64,
    /// Exact Efficient Influence Function (EIF) standard error.
    pub std_error: f64,
    /// Asymptotic $z$-statistic.
    pub z_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// `(1 - alpha)` normal confidence interval.
    pub conf_int: ConfInt,
    /// Estimated logistic fluctuation parameter $\hat{\epsilon}$.
    pub epsilon: f64,
    /// Whether the 1D targeting MLE converged within tolerance.
    pub converged: bool,
    /// Number of Newton targeting iterations performed.
    pub iterations: usize,
    /// Observation-level Efficient Influence Function values on original outcome scale.
    pub influence_function: Vec<f64>,
    /// Clipped propensity scores $\hat{g}(X_i)$.
    pub propensity_scores: Vec<f64>,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Target estimand (`Ate` or `Att`).
    pub estimand: CausalEstimand,
}

/// Exact overflow-free quasi-binomial log-likelihood $\sum_i [y_i^* \eta_i - \mathrm{softplus}(\eta_i)]$.
fn quasi_binom_ll(y_scaled: &[f64], offset: &[f64], clever_h: &[f64], eps: f64) -> f64 {
    let mut ll = 0.0_f64;
    for ((&yi, &eta0), &hi) in y_scaled.iter().zip(offset.iter()).zip(clever_h.iter()) {
        let eta = eta0 + eps * hi;
        let sp = if eta >= 0.0 {
            eta + (-eta).exp().ln_1p()
        } else {
            eta.exp().ln_1p()
        };
        ll += yi * eta - sp;
    }
    ll
}

/// Safeguarded 1D Newton-Raphson solver for the TMLE logistic fluctuation MLE $\hat{\epsilon}$.
fn solve_tmle_fluctuation(
    y_scaled: &[f64],
    offset: &[f64],
    clever_h: &[f64],
    max_iter: usize,
    tol: f64,
) -> (f64, bool, usize) {
    let n = y_scaled.len() as f64;
    let mut eps = 0.0_f64;
    let mut cur_ll = quasi_binom_ll(y_scaled, offset, clever_h, eps);
    let mut converged = false;
    let mut iters = 0usize;

    for it in 0..max_iter {
        iters = it + 1;
        let mut grad = 0.0_f64;
        let mut neg_hess = 0.0_f64;
        for ((&yi, &eta0), &hi) in y_scaled.iter().zip(offset.iter()).zip(clever_h.iter()) {
            let p = sigmoid(eta0 + eps * hi);
            grad += hi * (yi - p);
            neg_hess += hi * hi * p * (1.0 - p);
        }
        if (grad / n).abs() <= tol {
            converged = true;
            break;
        }
        if neg_hess <= 1e-18 || !neg_hess.is_finite() {
            break;
        }
        let raw_step = (grad / neg_hess).clamp(-5.0, 5.0);
        let mut step = raw_step;
        let mut accepted = false;
        for _ in 0..30 {
            let cand = eps + step;
            let cand_ll = quasi_binom_ll(y_scaled, offset, clever_h, cand);
            if cand_ll.is_finite() && cand_ll >= cur_ll - 1e-12 * cur_ll.abs().max(1.0) {
                eps = cand;
                cur_ll = cand_ll;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted || step.abs() <= tol * eps.abs().max(1.0) {
            converged = (grad / n).abs() <= tol.max(1e-6);
            break;
        }
    }
    (eps, converged, iters)
}

/// Targeted Maximum Likelihood Estimation (van der Laan & Rubin 2006) with bounded-outcome
/// logistic fluctuation targeting and exact Efficient Influence Function inference.
#[derive(Debug, Clone, Copy, Default)]
pub struct TmleEstimator;

impl TmleEstimator {
    /// Fit TMLE (or CV-TMLE when `config.n_folds >= 2`) for ATE or ATT.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        outcome_factory: &dyn RegressorFactory,
        propensity_factory: &dyn ClassifierFactory,
        config: &TmleConfig,
    ) -> SoResult<TmleResult> {
        let (n, _) = validate_x_and_y("TmleEstimator::fit", x, y)?;
        validate_vec_len("TmleEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("TmleEstimator::fit treat", treat)?;
        validate_propensity_clip("TmleEstimator::fit", config.propensity_clip)?;
        validate_alpha("TmleEstimator::fit", config.alpha)?;
        validate_positive("TmleConfig::tol", config.tol)?;
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "TmleConfig::max_iter must be >= 1".to_owned(),
            ));
        }

        let n_treated = treat.iter().filter(|&&d| d >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "TmleEstimator::fit treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        // Step 1: Bounded outcome transformation to [0, 1].
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for &yi in y {
            y_min = y_min.min(yi);
            y_max = y_max.max(yi);
        }
        let span = y_max - y_min;
        if span <= 1e-15 {
            let conf_int = ConfInt::new(0.0, 0.0, 1.0 - config.alpha)?;
            return Ok(TmleResult {
                estimate: 0.0,
                std_error: 0.0,
                z_stat: 0.0,
                p_value: 1.0,
                conf_int,
                epsilon: 0.0,
                converged: true,
                iterations: 0,
                influence_function: vec![0.0; n],
                propensity_scores: vec![(n_treated as f64) / (n as f64); n],
                n_obs: n,
                estimand: config.estimand,
            });
        }
        let y_scaled: Vec<f64> = y.iter().map(|&yi| (yi - y_min) / span).collect();

        // Step 2: Fit initial outcome models Q^0(0, X), Q^0(1, X) and propensity g(X).
        let (q0_raw, q1_raw, prop) = if config.n_folds <= 1 {
            let rng = SoRng::seed(config.seed);
            let idx0: Vec<usize> = (0..n).filter(|&i| treat[i] < 0.5).collect();
            let idx1: Vec<usize> = (0..n).filter(|&i| treat[i] >= 0.5).collect();
            let g_fit = propensity_factory.fit(x, treat, None, rng.split_stream(1).seed_value())?;
            let p_vec: Vec<f64> = g_fit
                .predict_proba(x)?
                .into_iter()
                .map(|p| p.clamp(config.propensity_clip, 1.0 - config.propensity_clip))
                .collect();
            let x0 = subset_mat(x, &idx0);
            let y0 = subset_slice(&y_scaled, &idx0);
            let q0_fit =
                outcome_factory.fit(x0.as_ref(), &y0, None, rng.split_stream(2).seed_value())?;
            let x1 = subset_mat(x, &idx1);
            let y1 = subset_slice(&y_scaled, &idx1);
            let q1_fit =
                outcome_factory.fit(x1.as_ref(), &y1, None, rng.split_stream(3).seed_value())?;
            (q0_fit.predict(x)?, q1_fit.predict(x)?, p_vec)
        } else {
            let strata: Vec<i32> = treat.iter().map(|&d| i32::from(d >= 0.5)).collect();
            let mut rng = SoRng::seed(config.seed);
            let folds = build_folds(n, config.n_folds, Some(&strata), None, &mut rng)?;
            let mask0: Vec<bool> = treat.iter().map(|&d| d < 0.5).collect();
            let mask1: Vec<bool> = treat.iter().map(|&d| d >= 0.5).collect();

            let p_vec = cross_fit_classifier(
                x,
                treat,
                &folds,
                propensity_factory,
                config.propensity_clip,
                rng.split_stream(1).seed_value(),
            )?;
            let q0 = cross_fit_subset_regressor(
                x,
                &y_scaled,
                Some(&mask0),
                &folds,
                outcome_factory,
                rng.split_stream(2).seed_value(),
            )?;
            let q1 = cross_fit_subset_regressor(
                x,
                &y_scaled,
                Some(&mask1),
                &folds,
                outcome_factory,
                rng.split_stream(3).seed_value(),
            )?;
            (q0, q1, p_vec)
        };

        // Step 3: Clever covariates & 1D logistic fluctuation targeting.
        let q_eps = 1e-6;
        let nf = n as f64;
        let p_treat = (n_treated as f64) / nf;

        let mut h1 = Vec::with_capacity(n);
        let mut h0 = Vec::with_capacity(n);
        let mut h_obs = Vec::with_capacity(n);
        let mut offset_obs = Vec::with_capacity(n);
        let mut logit_q1 = Vec::with_capacity(n);
        let mut logit_q0 = Vec::with_capacity(n);

        for i in 0..n {
            let g = prop[i];
            let (h1_i, h0_i) = match config.estimand {
                CausalEstimand::Ate => (1.0 / g, -1.0 / (1.0 - g)),
                CausalEstimand::Att => (1.0 / p_treat, -g / (p_treat * (1.0 - g))),
            };
            let lq1 = logit_clipped(q1_raw[i], q_eps);
            let lq0 = logit_clipped(q0_raw[i], q_eps);
            h1.push(h1_i);
            h0.push(h0_i);
            logit_q1.push(lq1);
            logit_q0.push(lq0);
            if treat[i] >= 0.5 {
                h_obs.push(h1_i);
                offset_obs.push(lq1);
            } else {
                h_obs.push(h0_i);
                offset_obs.push(lq0);
            }
        }

        let (epsilon, converged, iterations) =
            solve_tmle_fluctuation(&y_scaled, &offset_obs, &h_obs, config.max_iter, config.tol);

        // Step 4: Targeted predictions Q* rescaled to original Y scale + exact EIF variance.
        let mut mu1_star = Vec::with_capacity(n);
        let mut mu0_star = Vec::with_capacity(n);
        for i in 0..n {
            let q1_s = sigmoid(logit_q1[i] + epsilon * h1[i]);
            let q0_s = sigmoid(logit_q0[i] + epsilon * h0[i]);
            mu1_star.push(y_min + span * q1_s);
            mu0_star.push(y_min + span * q0_s);
        }

        let (estimate, eif) = match config.estimand {
            CausalEstimand::Ate => {
                let est = (0..n).map(|i| mu1_star[i] - mu0_star[i]).sum::<f64>() / nf;
                let eif_vec: Vec<f64> = (0..n)
                    .map(|i| {
                        let mu_a = if treat[i] >= 0.5 {
                            mu1_star[i]
                        } else {
                            mu0_star[i]
                        };
                        (mu1_star[i] - mu0_star[i] - est) + h_obs[i] * (y[i] - mu_a)
                    })
                    .collect();
                (est, eif_vec)
            }
            CausalEstimand::Att => {
                let est = (0..n)
                    .filter(|&i| treat[i] >= 0.5)
                    .map(|i| mu1_star[i] - mu0_star[i])
                    .sum::<f64>()
                    / (n_treated as f64);
                let eif_vec: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let g = prop[i];
                        (d * (y[i] - mu0_star[i] - est)
                            - (1.0 - d) * (g / (1.0 - g)) * (y[i] - mu0_star[i]))
                            / p_treat
                    })
                    .collect();
                (est, eif_vec)
            }
        };

        let var = eif.iter().map(|&v| v * v).sum::<f64>() / ((n * (n - 1)) as f64);
        let std_error = var.max(0.0).sqrt();
        let z_stat = if std_error > 0.0 {
            estimate / std_error
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(z_stat);
        let half = normal_crit(config.alpha) * std_error;
        let conf_int = ConfInt::new(estimate - half, estimate + half, 1.0 - config.alpha)?;

        Ok(TmleResult {
            estimate,
            std_error,
            z_stat,
            p_value,
            conf_int,
            epsilon,
            converged,
            iterations,
            influence_function: eif,
            propensity_scores: prop,
            n_obs: n,
            estimand: config.estimand,
        })
    }
}

#[cfg(test)]
mod matching_tests {
    use super::*;
    use so_linalg::{
        accurate_mean_and_residuals, l2_norm, mat_ref_col_major, mat_ref_row_major,
        mat_to_row_major, mat_vec_mul,
    };

    /// Completely independent, unpruned brute-force O(n^2 p) reference implementation
    /// sharing zero pruning logic, spatial indexing, or pre-whitening code with
    /// [`MatchingEstimator`].
    fn brute_force_matching_reference(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        config: &MatchingConfig,
    ) -> SoResult<MatchingResult> {
        let (n, p) = (x.nrows(), x.ncols());
        let denom = ((n - 1).max(1)) as f64;
        let sqrt_denom = denom.sqrt();

        let treated_rows: Vec<usize> = (0..n).filter(|&i| treat[i] >= 0.5).collect();
        let control_rows: Vec<usize> = (0..n).filter(|&i| treat[i] < 0.5).collect();

        enum RefMetric {
            Euclidean { sds: Vec<f64> },
            Mahalanobis { sds: Vec<f64>, inv_corr: Mat<f64> },
            Propensity(Vec<f64>),
        }

        let ref_metric = match &config.metric {
            MatchingMetric::Propensity { scores } => RefMetric::Propensity(scores.clone()),
            MatchingMetric::StandardizedEuclidean => {
                let mut sds = vec![0.0_f64; p];
                for (j, slot) in sds.iter_mut().enumerate() {
                    let col: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
                    let non_constant = col.iter().any(|&v| v != col[0]);
                    if non_constant {
                        let parts = accurate_mean_and_residuals(&col)?;
                        let sd = l2_norm(&parts.residuals) / sqrt_denom;
                        if sd.is_finite() && sd > 0.0 {
                            *slot = sd;
                        }
                    }
                }
                RefMetric::Euclidean { sds }
            }
            MatchingMetric::Mahalanobis => {
                let mut sds = vec![0.0_f64; p];
                let mut z = Mat::<f64>::zeros(n, p);
                for (j, slot) in sds.iter_mut().enumerate() {
                    let col: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
                    let non_constant = col.iter().any(|&v| v != col[0]);
                    if non_constant {
                        let parts = accurate_mean_and_residuals(&col)?;
                        let sd = l2_norm(&parts.residuals) / sqrt_denom;
                        if sd.is_finite() && sd > 0.0 {
                            *slot = sd;
                            for (i, &res) in parts.residuals.iter().enumerate() {
                                z[(i, j)] = res / sd;
                            }
                        }
                    }
                }
                let mut corr = gram_xtx(z.as_ref())?;
                mat_scal_in_place(1.0 / denom, corr.as_mut())?;
                let (inv_corr, _) =
                    SymEigSolver::factor(corr.as_ref())?.psd_pinv_with_rank(1e-12)?;
                RefMetric::Mahalanobis { sds, inv_corr }
            }
        };

        let ref_dist = |i: usize, j: usize| -> f64 {
            match &ref_metric {
                RefMetric::Propensity(scores) => (scores[i] - scores[j]).abs(),
                RefMetric::Euclidean { sds } => {
                    let diff: Vec<f64> = (0..p)
                        .map(|col| {
                            if sds[col] > 0.0 {
                                (x[(i, col)] - x[(j, col)]) / sds[col]
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    l2_norm(&diff)
                }
                RefMetric::Mahalanobis { sds, inv_corr } => {
                    let diff: Vec<f64> = (0..p)
                        .map(|col| {
                            if sds[col] > 0.0 {
                                (x[(i, col)] - x[(j, col)]) / sds[col]
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    crate::utils::quad_form(&diff, inv_corr.as_ref())
                        .map_or(f64::INFINITY, |q| q.max(0.0).sqrt())
                }
            }
        };

        let ref_nearest_k =
            |target: usize, pool: &[usize], k: usize, cap: Option<f64>, excl: bool| -> Vec<usize> {
                let mut scored: Vec<(f64, usize)> = Vec::with_capacity(pool.len());
                for &cand in pool {
                    if excl && cand == target {
                        continue;
                    }
                    let d = ref_dist(target, cand);
                    if cap.is_none_or(|c| d <= c) {
                        scored.push((d, cand));
                    }
                }
                scored.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                scored.into_iter().take(k).map(|(_, idx)| idx).collect()
            };

        let ref_ols = |rows: &[usize]| -> SoResult<Vec<f64>> {
            let y_arm: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
            let n_arm = rows.len();
            if n_arm <= p + 1 {
                return Ok(vec![mean_slice(&y_arm); n]);
            }
            let mut mean_his = vec![0.0_f64; p];
            let mut mean_los = vec![0.0_f64; p];
            let mut scales = vec![0.0_f64; p];
            let sqrt_arm = (n_arm as f64).sqrt();
            for j in 0..p {
                let col: Vec<f64> = rows.iter().map(|&i| x[(i, j)]).collect();
                if col.iter().any(|&v| v != col[0]) {
                    let parts = accurate_mean_and_residuals(&col)?;
                    let sd = l2_norm(&parts.residuals) / sqrt_arm;
                    if sd.is_finite() && sd > 0.0 {
                        mean_his[j] = parts.mean;
                        mean_los[j] = parts.mean_lo;
                        scales[j] = sd;
                    }
                }
            }
            let design_arm = Mat::from_fn(n_arm, p + 1, |i, j| {
                if j == 0 {
                    1.0
                } else {
                    let c = j - 1;
                    if scales[c] > 0.0 {
                        ((x[(rows[i], c)] - mean_his[c]) - mean_los[c]) / scales[c]
                    } else {
                        0.0
                    }
                }
            });
            let qr = ColPivQrSolver::factor(design_arm.as_ref(), None)?;
            let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_arm))?.as_ref());
            let design_all = Mat::from_fn(n, p + 1, |i, j| {
                if j == 0 {
                    1.0
                } else {
                    let c = j - 1;
                    if scales[c] > 0.0 {
                        ((x[(i, c)] - mean_his[c]) - mean_los[c]) / scales[c]
                    } else {
                        0.0
                    }
                }
            });
            mat_vec_mul(design_all.as_ref(), &beta)
        };

        let (mu0_hat, mu1_hat) = if config.bias_adjustment {
            (Some(ref_ols(&control_rows)?), Some(ref_ols(&treated_rows)?))
        } else {
            (None, None)
        };

        let targets: Vec<usize> = match config.estimand {
            CausalEstimand::Ate => (0..n).collect(),
            CausalEstimand::Att => treated_rows.clone(),
        };
        let m_req = config.n_neighbors;

        let mut match_counts = vec![0.0_f64; n];
        let mut tau_vals = Vec::with_capacity(targets.len());
        let mut matched_flags = vec![false; n];
        let mut n_dropped = 0usize;

        for &i in &targets {
            let is_treated = treat[i] >= 0.5;
            let pool = if is_treated {
                &control_rows
            } else {
                &treated_rows
            };
            let nbrs = ref_nearest_k(i, pool, m_req.min(pool.len()), config.caliper, false);
            if nbrs.is_empty() {
                n_dropped += 1;
                continue;
            }
            matched_flags[i] = true;
            let k_actual = nbrs.len() as f64;
            for &j in &nbrs {
                match_counts[j] += 1.0 / k_actual;
            }
            let imputed = if is_treated {
                let s: f64 = nbrs
                    .iter()
                    .map(|&j| y[j] + mu0_hat.as_ref().map_or(0.0, |m0| m0[i] - m0[j]))
                    .sum();
                y[i] - s / k_actual
            } else {
                let s: f64 = nbrs
                    .iter()
                    .map(|&j| y[j] + mu1_hat.as_ref().map_or(0.0, |m1| m1[i] - m1[j]))
                    .sum();
                s / k_actual - y[i]
            };
            tau_vals.push(imputed);
        }

        let n_matched = tau_vals.len();
        let n_m_f = n_matched as f64;
        let estimate = tau_vals.iter().sum::<f64>() / n_m_f;

        let l_var = m_req.max(2);
        let mut sigma2 = vec![0.0_f64; n];
        for i in 0..n {
            let pool = if treat[i] >= 0.5 {
                &treated_rows
            } else {
                &control_rows
            };
            let k_same = l_var.min(pool.len().saturating_sub(1));
            let same_nbrs = ref_nearest_k(i, pool, k_same, None, true);
            if !same_nbrs.is_empty() {
                let l_f = same_nbrs.len() as f64;
                let y_bar = same_nbrs.iter().map(|&j| y[j]).sum::<f64>() / l_f;
                let diff = y[i] - y_bar;
                sigma2[i] = (l_f / (l_f + 1.0)) * diff * diff;
            }
        }

        let mf = m_req as f64;
        let het_ss: f64 = tau_vals.iter().map(|&ti| (ti - estimate).powi(2)).sum();
        let var_est = match config.estimand {
            CausalEstimand::Ate => {
                let cond_var: f64 = (0..n)
                    .map(|i| {
                        let km = match_counts[i];
                        (km * km + ((2.0 * mf - 1.0) / mf) * km) * sigma2[i]
                    })
                    .sum();
                let floor: f64 = (0..n)
                    .map(|i| {
                        let base = if matched_flags[i] { 1.0 } else { 0.0 };
                        (base + match_counts[i]).powi(2) * sigma2[i]
                    })
                    .sum();
                ((het_ss + cond_var).max(floor)) / (n_m_f * n_m_f)
            }
            CausalEstimand::Att => {
                let adj: f64 = control_rows
                    .iter()
                    .map(|&i| {
                        let km = match_counts[i];
                        (km * km - km / mf) * sigma2[i]
                    })
                    .sum();
                let floor: f64 = treated_rows
                    .iter()
                    .filter(|&&i| matched_flags[i])
                    .map(|&i| sigma2[i])
                    .sum::<f64>()
                    + control_rows
                        .iter()
                        .map(|&i| match_counts[i].powi(2) * sigma2[i])
                        .sum::<f64>();
                ((het_ss + adj).max(floor)) / (n_m_f * n_m_f)
            }
        };

        let std_error = var_est.max(0.0).sqrt();
        let z_stat = if std_error > 0.0 {
            estimate / std_error
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(z_stat);
        let half = normal_crit(config.alpha) * std_error;
        let conf_int = ConfInt::new(estimate - half, estimate + half, 1.0 - config.alpha)?;

        Ok(MatchingResult {
            estimate,
            std_error,
            z_stat,
            p_value,
            conf_int,
            estimand: config.estimand,
            n_matched,
            n_dropped,
            match_counts,
        })
    }

    fn assert_matching_close(
        got: &MatchingResult,
        expected: &MatchingResult,
        tol: f64,
        label: &str,
    ) {
        assert_eq!(got.estimand, expected.estimand, "{label}: estimand");
        assert_eq!(got.n_matched, expected.n_matched, "{label}: n_matched");
        assert_eq!(got.n_dropped, expected.n_dropped, "{label}: n_dropped");
        assert!(
            (got.estimate - expected.estimate).abs() <= tol,
            "{label}: estimate {} vs {} (diff {:.3e})",
            got.estimate,
            expected.estimate,
            (got.estimate - expected.estimate).abs()
        );
        assert!(
            (got.std_error - expected.std_error).abs() <= tol,
            "{label}: std_error {} vs {} (diff {:.3e})",
            got.std_error,
            expected.std_error,
            (got.std_error - expected.std_error).abs()
        );
        assert!(
            (got.z_stat - expected.z_stat).abs() <= tol.max(tol * expected.z_stat.abs()),
            "{label}: z_stat {} vs {}",
            got.z_stat,
            expected.z_stat
        );
        assert!(
            (got.p_value - expected.p_value).abs() <= tol,
            "{label}: p_value {} vs {}",
            got.p_value,
            expected.p_value
        );
        assert!(
            (got.conf_int.lower - expected.conf_int.lower).abs() <= tol
                && (got.conf_int.upper - expected.conf_int.upper).abs() <= tol,
            "{label}: conf_int mismatch"
        );
        assert_eq!(
            got.match_counts.len(),
            expected.match_counts.len(),
            "{label}: match_counts len"
        );
        for (i, (&a, &b)) in got
            .match_counts
            .iter()
            .zip(expected.match_counts.iter())
            .enumerate()
        {
            assert!(
                (a - b).abs() <= tol,
                "{label}: match_counts[{i}] = {a} vs {b}"
            );
        }
    }

    fn synth_matching_data(
        n: usize,
        p: usize,
        seed: u64,
    ) -> (Mat<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut rng = SoRng::seed(seed);
        let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let mut ps = Vec::with_capacity(n);
        let mut treat = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let x0 = x[(i, 0)];
            let x1 = if p > 1 { x[(i, 1)] } else { 0.0 };
            let e = sigmoid(0.55 * x0 - 0.35 * x1);
            let d = if rng.next_f64() < e { 1.0 } else { 0.0 };
            let yi = 2.25 * d + 1.1 * x0 - 0.7 * x1 + 0.45 * rng.standard_normal();
            ps.push(e);
            treat.push(d);
            y.push(yi);
        }
        (x, treat, y, ps)
    }

    #[test]
    fn matching_exact_parity_vs_brute_force_grid() -> SoResult<()> {
        // Exercise Scalar1D (p=1), KdTreeIndex (p=5, n=260), and FlatScanIndex (p=15, n=160).
        for &(n, p, seed) in &[(180usize, 1usize, 11u64), (260, 5, 22), (160, 15, 33)] {
            let (x, treat, y, ps) = synth_matching_data(n, p, seed);
            let metrics = [
                ("euc", MatchingMetric::StandardizedEuclidean),
                ("mahal", MatchingMetric::Mahalanobis),
                ("pscore", MatchingMetric::Propensity { scores: ps }),
            ];
            for (m_name, metric) in &metrics {
                for &estimand in &[CausalEstimand::Ate, CausalEstimand::Att] {
                    for &k in &[1usize, 2, 5] {
                        for &bias_adjustment in &[false, true] {
                            let cfg = MatchingConfig {
                                estimand,
                                metric: metric.clone(),
                                n_neighbors: k,
                                caliper: None,
                                bias_adjustment,
                                alpha: 0.05,
                            };
                            let got = MatchingEstimator::fit(&y, &treat, x.as_ref(), &cfg)?;
                            let expected =
                                brute_force_matching_reference(&y, &treat, x.as_ref(), &cfg)?;
                            assert_matching_close(
                                &got,
                                &expected,
                                1e-13,
                                &format!(
                                    "n={n} p={p} {m_name} {estimand:?} k={k} ba={bias_adjustment}"
                                ),
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn matching_exact_ties_zero_rank_and_collinear() -> SoResult<()> {
        // 1. Heavy discrete duplicate ties exercising KD-tree tie pruning and 1D tie bands.
        let n = 180;
        let mut rng = SoRng::seed(404);
        let x_disc = Mat::from_fn(n, 3, |i, j| ((i * (j + 2) + j * 5) % 3) as f64);
        let mut treat = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut ps_disc = Vec::with_capacity(n);
        for i in 0..n {
            let d = if i.is_multiple_of(2) { 1.0 } else { 0.0 };
            treat.push(d);
            ps_disc.push(0.2 + 0.2 * ((i % 4) as f64));
            y.push(1.5 * d + 0.4 * x_disc[(i, 0)] - 0.3 * x_disc[(i, 1)] + rng.standard_normal());
        }

        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
            MatchingMetric::Propensity { scores: ps_disc },
        ] {
            for &estimand in &[CausalEstimand::Ate, CausalEstimand::Att] {
                for &k in &[1usize, 2, 5] {
                    let cfg = MatchingConfig {
                        estimand,
                        metric: metric.clone(),
                        n_neighbors: k,
                        caliper: None,
                        bias_adjustment: false,
                        alpha: 0.05,
                    };
                    let got = MatchingEstimator::fit(&y, &treat, x_disc.as_ref(), &cfg)?;
                    let expected =
                        brute_force_matching_reference(&y, &treat, x_disc.as_ref(), &cfg)?;
                    assert_matching_close(
                        &got,
                        &expected,
                        1e-13,
                        &format!("ties {estimand:?} k={k}"),
                    );
                }
            }
        }

        // 2. All-constant covariates -> ZeroRank path.
        let x_const = Mat::from_fn(n, 4, |_, j| 3.5 + (j as f64));
        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            let cfg = MatchingConfig {
                estimand: CausalEstimand::Ate,
                metric,
                n_neighbors: 2,
                caliper: Some(0.5),
                bias_adjustment: true,
                alpha: 0.05,
            };
            let got = MatchingEstimator::fit(&y, &treat, x_const.as_ref(), &cfg)?;
            let expected = brute_force_matching_reference(&y, &treat, x_const.as_ref(), &cfg)?;
            assert_matching_close(&got, &expected, 1e-13, "zero_rank");
        }

        // 3. Perfectly collinear columns -> Mahalanobis reduces to rank-1 Scalar1D.
        let x_coll = Mat::from_fn(n, 3, |i, j| {
            let base = ((i as f64) * 0.13).sin();
            match j {
                0 => base,
                1 => 2.0 * base + 5.0,
                _ => -0.5 * base - 1.0,
            }
        });
        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            let cfg = MatchingConfig {
                estimand: CausalEstimand::Ate,
                metric,
                n_neighbors: 2,
                caliper: None,
                bias_adjustment: true,
                alpha: 0.05,
            };
            let got = MatchingEstimator::fit(&y, &treat, x_coll.as_ref(), &cfg)?;
            let expected = brute_force_matching_reference(&y, &treat, x_coll.as_ref(), &cfg)?;
            assert_matching_close(&got, &expected, 1e-13, "collinear");
        }
        Ok(())
    }

    #[test]
    fn matching_caliper_exact_and_boundary() -> SoResult<()> {
        let (x, treat, y, ps) = synth_matching_data(240, 5, 505);
        let cases = [
            ("euc", MatchingMetric::StandardizedEuclidean, 1.15),
            ("mahal", MatchingMetric::Mahalanobis, 1.25),
            (
                "pscore",
                MatchingMetric::Propensity { scores: ps.clone() },
                0.02,
            ),
        ];
        for (name, metric, cal) in cases {
            for &estimand in &[CausalEstimand::Ate, CausalEstimand::Att] {
                for &k in &[1usize, 2, 4] {
                    let cfg = MatchingConfig {
                        estimand,
                        metric: metric.clone(),
                        n_neighbors: k,
                        caliper: Some(cal),
                        bias_adjustment: true,
                        alpha: 0.05,
                    };
                    let got = MatchingEstimator::fit(&y, &treat, x.as_ref(), &cfg)?;
                    let expected = brute_force_matching_reference(&y, &treat, x.as_ref(), &cfg)?;
                    assert!(got.n_dropped > 0, "{name}: expected caliper drops");
                    assert_matching_close(
                        &got,
                        &expected,
                        1e-13,
                        &format!("caliper {name} {estimand:?} k={k}"),
                    );
                }
            }
        }

        // Ultra-tight caliper dropping all/almost all matches -> InsufficientObservations.
        let err = MatchingEstimator::fit(
            &y,
            &treat,
            x.as_ref(),
            &MatchingConfig {
                metric: MatchingMetric::StandardizedEuclidean,
                caliper: Some(1e-12),
                ..MatchingConfig::default()
            },
        );
        assert!(matches!(err, Err(SoError::InsufficientObservations { .. })));

        // Verify CaliperBounds exact ULP boundary around cap = 1.0 and tiny cap = 1e-160.
        let b1 = CaliperBounds::from_option(Some(1.0));
        assert!(b1.passes(1.0_f64.next_up()));
        assert!(!b1.passes(1.0_f64.next_up().next_up()));
        let b_tiny = CaliperBounds::from_option(Some(1e-200));
        assert!(b_tiny.passes(0.0));
        assert!(!b_tiny.passes(f64::from_bits(1)));
        Ok(())
    }

    #[test]
    fn matching_c_order_vs_f_order_bitwise_parity() -> SoResult<()> {
        let (x_col_mat, treat, y, ps) = synth_matching_data(220, 5, 606);
        let n = x_col_mat.nrows();
        let p = x_col_mat.ncols();
        let row_buf = mat_to_row_major(x_col_mat.as_ref());
        let mut col_buf = Vec::with_capacity(n * p);
        for j in 0..p {
            for i in 0..n {
                col_buf.push(x_col_mat[(i, j)]);
            }
        }
        let x_c = mat_ref_row_major(&row_buf, n, p)?;
        let x_f = mat_ref_col_major(&col_buf, n, p)?;

        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
            MatchingMetric::Propensity { scores: ps },
        ] {
            for &estimand in &[CausalEstimand::Ate, CausalEstimand::Att] {
                for &k in &[1usize, 2, 5] {
                    for &bias_adjustment in &[false, true] {
                        let cfg = MatchingConfig {
                            estimand,
                            metric: metric.clone(),
                            n_neighbors: k,
                            caliper: None,
                            bias_adjustment,
                            alpha: 0.05,
                        };
                        let res_c = MatchingEstimator::fit(&y, &treat, x_c, &cfg)?;
                        let res_f = MatchingEstimator::fit(&y, &treat, x_f, &cfg)?;
                        assert_eq!(
                            res_c, res_f,
                            "C-order vs F-order must be bit-for-bit identical ({estimand:?}, k={k}, ba={bias_adjustment})"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn matching_shifted_1e7_and_extreme_scales() -> SoResult<()> {
        let (x_base, treat, y, _) = synth_matching_data(220, 5, 707);
        let (n, p) = (x_base.nrows(), x_base.ncols());

        // 1. Large constant shift (+1e7): exact parity vs brute-force on shifted matrix
        //    and strong agreement with unshifted baseline.
        let x_shift = Mat::from_fn(n, p, |i, j| x_base[(i, j)] + 1e7);
        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            for &bias_adjustment in &[false, true] {
                let cfg = MatchingConfig {
                    estimand: CausalEstimand::Ate,
                    metric: metric.clone(),
                    n_neighbors: 2,
                    caliper: None,
                    bias_adjustment,
                    alpha: 0.05,
                };
                let got_shift = MatchingEstimator::fit(&y, &treat, x_shift.as_ref(), &cfg)?;
                let ref_shift = brute_force_matching_reference(&y, &treat, x_shift.as_ref(), &cfg)?;
                let tol = if bias_adjustment { 1e-11 } else { 1e-13 };
                assert_matching_close(
                    &got_shift,
                    &ref_shift,
                    tol,
                    &format!("shift_1e7 ba={bias_adjustment}"),
                );
                let base_res = MatchingEstimator::fit(&y, &treat, x_base.as_ref(), &cfg)?;
                assert!(
                    (got_shift.estimate - base_res.estimate).abs() < 1e-6,
                    "shift_1e7 drift vs unshifted: {} vs {}",
                    got_shift.estimate,
                    base_res.estimate
                );
            }
        }

        // 2. Uniform and mixed extreme column scales: exact scale invariance.
        let scale_sets: [[f64; 5]; 5] = [
            [1e-8; 5],
            [1e8; 5],
            [1e-140; 5],
            [1e140; 5],
            [1e-8, 1e8, 1.0, 1e-140, 1e140],
        ];
        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            for &bias_adjustment in &[false, true] {
                let cfg = MatchingConfig {
                    estimand: CausalEstimand::Ate,
                    metric: metric.clone(),
                    n_neighbors: 2,
                    caliper: None,
                    bias_adjustment,
                    alpha: 0.05,
                };
                let base_res = MatchingEstimator::fit(&y, &treat, x_base.as_ref(), &cfg)?;
                for scales in scale_sets {
                    let x_scaled = Mat::from_fn(n, p, |i, j| x_base[(i, j)] * scales[j]);
                    let got = MatchingEstimator::fit(&y, &treat, x_scaled.as_ref(), &cfg)?;
                    assert_matching_close(
                        &got,
                        &base_res,
                        1e-13,
                        &format!("scales {scales:?} ba={bias_adjustment}"),
                    );
                }
            }
        }

        // 3. Exact dyadic +2^48 shift and deep subnormal 2^-1030 scale:
        //    Verify zero collapse to ZeroRank, exact invariance vs unshifted/unscaled baseline,
        //    C-order vs F-order bitwise parity, and parity vs unpruned brute-force reference.
        let shift_2p48 = 2.0_f64.powi(48);
        let scale_subnormal = f64::from_bits(1_u64 << 44); // 2^-1030 (subnormal)
        let mut rng_d = SoRng::seed(1707);
        let x_dyadic = Mat::from_fn(n, p, |_, _| {
            (rng_d.standard_normal() * 16.0).round() * 0.0625
        });
        let x_2p48 = Mat::from_fn(n, p, |i, j| x_dyadic[(i, j)] + shift_2p48);
        let x_2p48_row_buf = mat_to_row_major(x_2p48.as_ref());
        let x_2p48_c = mat_ref_row_major(&x_2p48_row_buf, n, p)?;
        let x_sub = Mat::from_fn(n, p, |i, j| x_dyadic[(i, j)] * scale_subnormal);

        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            let emb_2p48 = MatchingEmbedding::build(x_2p48.as_ref(), &metric)?;
            assert!(
                matches!(emb_2p48, MatchingEmbedding::Dense { dim: 5, .. }),
                "+2^48 shift must retain all 5 active columns"
            );
            let emb_sub = MatchingEmbedding::build(x_sub.as_ref(), &metric)?;
            assert!(
                matches!(emb_sub, MatchingEmbedding::Dense { dim: 5, .. }),
                "2^-1030 subnormal scale must retain all 5 active columns"
            );
            for &bias_adjustment in &[false, true] {
                let cfg = MatchingConfig {
                    estimand: CausalEstimand::Ate,
                    metric: metric.clone(),
                    n_neighbors: 2,
                    caliper: None,
                    bias_adjustment,
                    alpha: 0.05,
                };
                let base_dyadic = MatchingEstimator::fit(&y, &treat, x_dyadic.as_ref(), &cfg)?;
                let got_2p48_f = MatchingEstimator::fit(&y, &treat, x_2p48.as_ref(), &cfg)?;
                let got_2p48_c = MatchingEstimator::fit(&y, &treat, x_2p48_c, &cfg)?;
                assert_eq!(got_2p48_f, got_2p48_c, "+2^48 C/F bitwise parity");
                let ref_2p48 = brute_force_matching_reference(&y, &treat, x_2p48.as_ref(), &cfg)?;
                assert_matching_close(
                    &got_2p48_f,
                    &base_dyadic,
                    1e-13,
                    &format!("shift_2p48_vs_unshifted ba={bias_adjustment}"),
                );
                assert_matching_close(
                    &got_2p48_f,
                    &ref_2p48,
                    1e-13,
                    &format!("shift_2p48_vs_bruteforce ba={bias_adjustment}"),
                );

                let got_sub = MatchingEstimator::fit(&y, &treat, x_sub.as_ref(), &cfg)?;
                let ref_sub = brute_force_matching_reference(&y, &treat, x_sub.as_ref(), &cfg)?;
                assert_matching_close(
                    &got_sub,
                    &base_dyadic,
                    1e-13,
                    &format!("subnormal_2m1030_vs_unscaled ba={bias_adjustment}"),
                );
                assert_matching_close(
                    &got_sub,
                    &ref_sub,
                    1e-13,
                    &format!("subnormal_2m1030_vs_bruteforce ba={bias_adjustment}"),
                );
            }
        }

        // 4. Compact exact-dyadic {-0.25, -0.125, 0.0, 0.125, 0.25} 3D counterexample at +2^48
        //    (n = 200, every pattern replicated across both arms) and +1e7-shifted 1e-8-scaled
        //    covariates verifying neither collapses active columns to ZeroRank.
        let n_ce = 200;
        let patterns: [[f64; 3]; 10] = [
            [-0.25, -0.125, 0.0],
            [-0.125, 0.0, 0.125],
            [0.0, 0.125, 0.25],
            [0.125, 0.25, -0.25],
            [0.25, -0.25, -0.125],
            [-0.25, 0.125, 0.25],
            [-0.125, 0.25, -0.125],
            [0.0, -0.25, 0.125],
            [0.125, -0.125, 0.0],
            [0.25, 0.0, -0.25],
        ];
        let x_ce = Mat::from_fn(n_ce, 3, |i, j| patterns[i % 10][j]);
        let x_ce_2p48 = Mat::from_fn(n_ce, 3, |i, j| patterns[i % 10][j] + shift_2p48);
        let mut treat_ce = Vec::with_capacity(n_ce);
        let mut y_ce = Vec::with_capacity(n_ce);
        for i in 0..n_ce {
            let d = if (i / 10).is_multiple_of(2) { 1.0 } else { 0.0 };
            treat_ce.push(d);
            y_ce.push(
                2.0 * d + 1.5 * x_ce[(i, 0)] - 1.2 * x_ce[(i, 1)]
                    + 0.8 * x_ce[(i, 2)]
                    + 0.05 * ((i % 7) as f64),
            );
        }
        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            let emb = MatchingEmbedding::build(x_ce_2p48.as_ref(), &metric)?;
            assert!(
                matches!(emb, MatchingEmbedding::Dense { dim: 3, .. }),
                "+2^48 compact dyadic counterexample must retain all 3 active columns"
            );
            for &bias_adjustment in &[false, true] {
                let cfg = MatchingConfig {
                    estimand: CausalEstimand::Ate,
                    metric: metric.clone(),
                    n_neighbors: 2,
                    caliper: None,
                    bias_adjustment,
                    alpha: 0.05,
                };
                let base_ce = MatchingEstimator::fit(&y_ce, &treat_ce, x_ce.as_ref(), &cfg)?;
                let got_ce = MatchingEstimator::fit(&y_ce, &treat_ce, x_ce_2p48.as_ref(), &cfg)?;
                let ref_ce =
                    brute_force_matching_reference(&y_ce, &treat_ce, x_ce_2p48.as_ref(), &cfg)?;
                assert_matching_close(&got_ce, &base_ce, 1e-13, "ce_2p48_vs_unshifted");
                assert_matching_close(&got_ce, &ref_ce, 1e-13, "ce_2p48_vs_bruteforce");
            }
        }

        // +1e7 shift on 1e-8-scaled covariates (max_abs / shifted_max ~ 2.5e14).
        let x_tiny_shift = Mat::from_fn(n, p, |i, j| 1e7 + 1e-8 * x_base[(i, j)]);
        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            let emb = MatchingEmbedding::build(x_tiny_shift.as_ref(), &metric)?;
            assert!(
                matches!(emb, MatchingEmbedding::Dense { dim: 5, .. }),
                "1e7 + 1e-8*X must retain all 5 active columns"
            );
            let cfg = MatchingConfig {
                estimand: CausalEstimand::Ate,
                metric,
                n_neighbors: 2,
                caliper: None,
                bias_adjustment: true,
                alpha: 0.05,
            };
            let got = MatchingEstimator::fit(&y, &treat, x_tiny_shift.as_ref(), &cfg)?;
            let expected = brute_force_matching_reference(&y, &treat, x_tiny_shift.as_ref(), &cfg)?;
            assert_matching_close(&got, &expected, 1e-12, "shift_1e7_tiny_1e-8");
        }
        Ok(())
    }

    #[test]
    fn matching_nan_inf_and_invalid_inputs_rejected() -> SoResult<()> {
        let (x, treat, y, ps) = synth_matching_data(30, 3, 808);
        let cfg = MatchingConfig::default();

        // NaN & Inf in X
        let mut x_nan = x.clone();
        x_nan[(3, 1)] = f64::NAN;
        assert!(matches!(
            MatchingEstimator::fit(&y, &treat, x_nan.as_ref(), &cfg),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut x_inf = x.clone();
        x_inf[(2, 0)] = f64::INFINITY;
        assert!(matches!(
            MatchingEstimator::fit(&y, &treat, x_inf.as_ref(), &cfg),
            Err(SoError::NonFiniteInput { .. })
        ));

        // NaN in y & treat & propensity scores
        let mut y_nan = y.clone();
        y_nan[5] = f64::NAN;
        assert!(matches!(
            MatchingEstimator::fit(&y_nan, &treat, x.as_ref(), &cfg),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut d_nan = treat.clone();
        d_nan[0] = f64::NEG_INFINITY;
        assert!(matches!(
            MatchingEstimator::fit(&y, &d_nan, x.as_ref(), &cfg),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut ps_nan = ps.clone();
        ps_nan[4] = f64::NAN;
        assert!(matches!(
            MatchingEstimator::fit(
                &y,
                &treat,
                x.as_ref(),
                &MatchingConfig {
                    metric: MatchingMetric::Propensity { scores: ps_nan },
                    ..MatchingConfig::default()
                },
            ),
            Err(SoError::NonFiniteInput { .. })
        ));

        // Invalid n_neighbors, caliper, non-binary treat, insufficient arm counts
        assert!(matches!(
            MatchingEstimator::fit(
                &y,
                &treat,
                x.as_ref(),
                &MatchingConfig {
                    n_neighbors: 0,
                    ..MatchingConfig::default()
                },
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            MatchingEstimator::fit(
                &y,
                &treat,
                x.as_ref(),
                &MatchingConfig {
                    caliper: Some(0.0),
                    ..MatchingConfig::default()
                },
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            MatchingEstimator::fit(
                &y,
                &treat,
                x.as_ref(),
                &MatchingConfig {
                    caliper: Some(f64::NAN),
                    ..MatchingConfig::default()
                },
            ),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut d_nonbin = treat.clone();
        d_nonbin[1] = 2.0;
        assert!(matches!(
            MatchingEstimator::fit(&y, &d_nonbin, x.as_ref(), &cfg),
            Err(SoError::InvalidInput(_))
        ));
        let mut d_one_treated = vec![0.0_f64; y.len()];
        d_one_treated[0] = 1.0;
        assert!(matches!(
            MatchingEstimator::fit(&y, &d_one_treated, x.as_ref(), &cfg),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            MatchingEstimator::fit(
                &y,
                &treat,
                x.as_ref(),
                &MatchingConfig {
                    metric: MatchingMetric::Propensity {
                        scores: ps[..10].to_vec(),
                    },
                    ..MatchingConfig::default()
                },
            ),
            Err(SoError::DimensionMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn matching_benchmark_shape_n2000_p5_recovery_and_kd_vs_flat_parity() -> SoResult<()> {
        // Exact KD-tree vs unpruned FlatScanIndex parity on N=600, p=5.
        let (x600, treat600, _, _) = synth_matching_data(600, 5, 909);
        for metric in [
            MatchingMetric::StandardizedEuclidean,
            MatchingMetric::Mahalanobis,
        ] {
            let emb = MatchingEmbedding::build(x600.as_ref(), &metric)?;
            if let MatchingEmbedding::Dense { data, dim } = &emb {
                let dim = *dim;
                let pool: Vec<usize> = (0..600).filter(|&i| treat600[i] < 0.5).collect();
                let kd = KdTreeIndex::build(data, dim, &pool);
                let flat = FlatScanIndex::build(data, dim, &pool);
                let mut scratch_a = Vec::new();
                let mut scratch_b = Vec::new();
                for &k in &[1usize, 2, 5] {
                    let mut out_kd = vec![0usize; k];
                    let mut out_flat = vec![0usize; k];
                    for target in 0..600 {
                        let q = &data[target * dim..(target + 1) * dim];
                        let spec = QuerySpec {
                            target,
                            k,
                            caliper: None,
                            exclude_self: treat600[target] < 0.5,
                        };
                        let n_kd = kd.query_into(q, spec, &mut out_kd, &mut scratch_a);
                        let n_flat = flat.query_into(q, spec, &mut out_flat, &mut scratch_b);
                        assert_eq!(n_kd, n_flat);
                        assert_eq!(&out_kd[..n_kd], &out_flat[..n_flat]);
                    }
                }
            }
        }

        // n_neighbors > pool size must clamp cleanly without over-allocating.
        let (x24, treat24, y24, _) = synth_matching_data(24, 3, 910);
        let cfg_big_k = MatchingConfig {
            estimand: CausalEstimand::Ate,
            metric: MatchingMetric::StandardizedEuclidean,
            n_neighbors: 100,
            caliper: None,
            bias_adjustment: false,
            alpha: 0.05,
        };
        let got_big = MatchingEstimator::fit(&y24, &treat24, x24.as_ref(), &cfg_big_k)?;
        let ref_big = brute_force_matching_reference(&y24, &treat24, x24.as_ref(), &cfg_big_k)?;
        assert_matching_close(&got_big, &ref_big, 1e-13, "big_k_clamped");

        // Full benchmark shape (N=2000, p=5, k=2 ATE) sanity & recovery check.
        let (x2k, treat2k, y2k, _) = synth_matching_data(2_000, 5, 1010);
        let res = MatchingEstimator::fit(
            &y2k,
            &treat2k,
            x2k.as_ref(),
            &MatchingConfig {
                estimand: CausalEstimand::Ate,
                metric: MatchingMetric::StandardizedEuclidean,
                n_neighbors: 2,
                caliper: None,
                bias_adjustment: false,
                alpha: 0.05,
            },
        )?;
        assert_eq!(res.n_matched, 2_000);
        assert_eq!(res.n_dropped, 0);
        assert!((res.estimate - 2.25).abs() < 0.15);
        assert!(res.std_error > 0.0 && res.std_error.is_finite());
        let sum_km: f64 = res.match_counts.iter().sum();
        assert!((sum_km - 2_000.0).abs() < 1e-11);
        Ok(())
    }
}
