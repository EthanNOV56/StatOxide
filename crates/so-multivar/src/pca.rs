//! Dimension reduction, probabilistic & sparse PCA, exploratory factor analysis (EFA),
//! and regularized canonical correlation analysis (CCA).
//!
//! Includes:
//! - [`Pca`]: Exact thin-SVD Principal Component Analysis with deterministic sign convention
//! - [`RandomizedPca`]: Halko–Martinsson–Tropp randomized SVD with QR subspace iterations
//! - [`ProbabilisticPca`]: Tipping & Bishop (1999) closed-form MLE with marginal log-likelihood & BIC
//! - [`SparsePca`]: Zou–Hastie–Tibshirani alternating L1-penalized regression via `so_optim::solve_elastic_net_cd`
//! - [`FactorAnalysis`]: Jöreskog profiled ML, PAF, and MinRes with Varimax, Promax, and Oblimin rotations
//! - [`Cca`]: Regularized Canonical Correlation Analysis via whitened SVD + Wilks' $\Lambda$ Rao $F$-tests

use std::borrow::Cow;
use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    MissingPolicy, SoError, SoResult, SoRng, WeightKind, Weights, validate_non_negative,
    validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{
    CholeskySolver, L2NormAccumulator, LowRankPlusDiag, LuSolver, Mat, MatMut, MatRef, Par,
    ProductWorkspace, SvdSolver, SymEigSolver, Workspace, accurate_mean_and_residuals,
    dd_add_with_err, frobenius_norm, gram_xtx, l2_norm, map_error, mat_axpy_in_place, mat_max_abs,
    mat_mul, mat_mul_t, mat_scal_in_place, mat_sub, neumaier_sum, pow2_exponent, scale_by_pow2_exp,
    sterbenz_anchor, syrk_plus_diag_into, two_prod, two_sum, validate_finite_mat,
};
use so_optim::{
    Bounds, CoordinateDescentConfig, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective,
    minimize_lbfgs_b, solve_elastic_net_cd,
};
use so_special::NeumaierSum;
use so_stats::corr_matrix;

use crate::utils::{
    aic_bic, center_and_scale, deterministic_sign_flip, invert_symmetric_safe, serde_mat,
    symmetrize, validate_data_mat,
};

// ============================================================================
// 1. Exact Thin-SVD PCA
// ============================================================================

const fn default_true() -> bool {
    true
}

const fn default_missing_raise() -> MissingPolicy {
    MissingPolicy::Raise
}

/// Configuration for exact thin-SVD Principal Component Analysis ([`Pca::fit_with_config`]).
///
/// Explicitly defaults `missing` to [`MissingPolicy::Raise`] (never deriving `Default`,
/// which would inherit [`MissingPolicy::Propagate`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcaConfig {
    /// Number of principal components to retain (`None` defaults to `min(n_active, p)`).
    pub n_components: Option<usize>,
    /// Whether to subtract training column means before SVD (default `true`).
    ///
    /// When `true`, exact constant active columns are zeroed identically (`z_active[:, j] = 0.0`)
    /// to prevent floating-point rounding dust from introducing spurious singular directions.
    pub center: bool,
    /// Whether to scale columns to unit sample dispersion (`ddof = 1`, default `false`).
    ///
    /// When `center == true`, divides by weighted sample standard deviation
    /// $\sqrt{\operatorname{diag}(\hat{\Sigma}_w)}$ using ADR-005 denominator $D_{\text{var}}(1)$;
    /// when `center == false`, divides by weighted root-mean-square
    /// $\sqrt{\sum_{i \in \mathcal{A}} w_i x_{ij}^2 / D_{\text{var}}(1)}$
    /// (matching R `stats::prcomp(..., center = FALSE, scale. = TRUE)`).
    pub standardize: bool,
    /// When `true`, allow `n_components <= p` even when `n_active < p` or `x` is rank-deficient,
    /// zero-padding trailing components, singular values, scores, loadings, and explained variance
    /// for indices `>= r_eff` (where `r_eff` counts singular values exceeding
    /// `max(n_active, p) * f64::EPSILON * sigma_0`). Default `false`.
    pub zero_pad_rank_deficient: bool,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    /// Default [`Weights::Uniform`].
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value handling policy (`Raise` or `Omit`; `Propagate` is rejected).
    /// Explicitly defaults to [`MissingPolicy::Raise`].
    #[serde(default = "default_missing_raise")]
    pub missing: MissingPolicy,
}

impl Default for PcaConfig {
    fn default() -> Self {
        Self {
            n_components: None,
            center: true,
            standardize: false,
            zero_pad_rank_deficient: false,
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
        }
    }
}

/// Exact Principal Component Analysis computed via thin SVD with deterministic sign convention.
///
/// The right singular vectors (`components`, $p \times K$) are oriented so the largest-magnitude
/// entry in every column is non-negative.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pca {
    /// Number of retained training observations $n_{\text{ret}}$ (after [`MissingPolicy::Omit`]).
    pub n_obs: usize,
    /// Raw input observation count $n_{\text{raw}}$ prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Number of strictly positive active observations $n_{\text{act}} = |\{i : w_i > 0\}|$.
    #[serde(default)]
    pub n_active: usize,
    /// Effective sample size (`n_obs` for `Uniform`, $N_f$ for `Frequency`, `n_active` for `Analytic`/`Sampling`).
    #[serde(default)]
    pub n_eff: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Strictly ascending raw row indices retained when [`MissingPolicy::Omit`] dropped rows
    /// (`None` when all input rows were retained).
    #[serde(default)]
    pub kept_rows: Option<Vec<usize>>,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Number of retained components $K$.
    pub n_components: usize,
    /// Whether columns were centered by subtracting training means.
    #[serde(default = "default_true")]
    pub center: bool,
    /// Whether columns were standardized to unit dispersion (`ddof = 1`).
    pub standardize: bool,
    /// Training feature means $\hat{\mu}_w \in \mathbb{R}^p$ (`0.0` when `!center`).
    pub mean: Vec<f64>,
    /// Low-order limbs of training feature means for 106-bit centering parity across
    /// large-offset shifts (`+1e16`) in both `scores` and [`Pca::transform`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mean_lo: Vec<f64>,
    /// Training feature scales (`1.0` when `!standardize`, sample SD/RMS when `standardize`).
    pub scale: Vec<f64>,
    /// Retained singular values $\sigma_1 \ge \dots \ge \sigma_K \ge 0$ scaled by $\sqrt{n_{\text{eff}} - 1}$.
    pub singular_values: Vec<f64>,
    /// Explained variance $\lambda_k$ (eigenvalues of $\hat{\Sigma}_w$ or $\hat{R}_w$) per retained component.
    pub explained_variance: Vec<f64>,
    /// Fraction of total variance explained by each retained component.
    pub explained_variance_ratio: Vec<f64>,
    /// Total variance $\sum_k \lambda_k$ across retained/effective components.
    pub total_variance: f64,
    /// Orthonormal principal axes $V_K \in \mathbb{R}^{p \times K}$ (columns are eigenvectors,
    /// with trailing zero columns when `zero_pad_rank_deficient` is active beyond numerical rank).
    #[serde(with = "serde_mat")]
    pub components: Mat<f64>,
    /// Unwhitened principal component scores $T = Z V_K \in \mathbb{R}^{n_{\text{ret}} \times K}$
    /// (matching [`Pca::transform`] on retained rows, including zero-weight rows).
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// Factor-style loadings $L = V_K \operatorname{diag}(\sqrt{\lambda_k}) \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub loadings: Mat<f64>,
}

/// Scan `x` (layout-aware for both `RowMajor` and `ColMajor`) and optional `weights` for
/// `±Inf` (rejected unconditionally under all policies) and build listwise `kept_rows`.
fn pca_listwise_kept_rows(
    x: MatRef<'_, f64>,
    weights: &Weights,
    missing: MissingPolicy,
) -> SoResult<Option<Vec<usize>>> {
    let n_raw = x.nrows();
    let p = x.ncols();
    if p < 1 {
        return Err(SoError::InvalidInput(format!(
            "Pca::fit_with_config: need at least 1 column(s), got {p}"
        )));
    }
    if let Some(w) = weights.as_slice()
        && w.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "Pca::fit_with_config weights".to_owned(),
            expected: n_raw,
            actual: w.len(),
        });
    }
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: "Pca::fit_with_config".to_owned(),
            required: 2,
            actual: 0,
        });
    }

    let mut valid = if missing == MissingPolicy::Omit {
        vec![true; n_raw]
    } else {
        Vec::new()
    };
    let mut first_nan_idx: Option<usize> = None;

    if let Some((src, row_stride)) = x.try_strided_row_major() {
        for i in 0..n_raw {
            let row = &src[i * row_stride..i * row_stride + p];
            for (j, &v) in row.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Pca::fit_with_config".to_owned(),
                        index: i * p + j,
                    });
                }
                if v.is_nan() {
                    if missing == MissingPolicy::Omit {
                        valid[i] = false;
                    } else if first_nan_idx.is_none() {
                        first_nan_idx = Some(i * p + j);
                    }
                }
            }
        }
    } else if let Some((src, col_stride)) = x.try_strided_col_major() {
        for j in 0..p {
            let col = &src[j * col_stride..j * col_stride + n_raw];
            for (i, &v) in col.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Pca::fit_with_config".to_owned(),
                        index: i * p + j,
                    });
                }
                if v.is_nan() {
                    if missing == MissingPolicy::Omit {
                        valid[i] = false;
                    } else if first_nan_idx.is_none() {
                        first_nan_idx = Some(i * p + j);
                    }
                }
            }
        }
    } else {
        for i in 0..n_raw {
            for j in 0..p {
                let v = x[(i, j)];
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "Pca::fit_with_config".to_owned(),
                        index: i * p + j,
                    });
                }
                if v.is_nan() {
                    if missing == MissingPolicy::Omit {
                        valid[i] = false;
                    } else if first_nan_idx.is_none() {
                        first_nan_idx = Some(i * p + j);
                    }
                }
            }
        }
    }

    if let Some(w) = weights.as_slice() {
        for (i, &v) in w.iter().enumerate() {
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index: i,
                });
            }
            if v.is_nan() && missing == MissingPolicy::Omit {
                valid[i] = false;
            }
        }
    }

    missing.validate_for_estimation("Pca::fit_with_config")?;

    match missing {
        MissingPolicy::Raise => {
            if let Some(index) = first_nan_idx {
                return Err(SoError::NonFiniteInput {
                    name: "Pca::fit_with_config".to_owned(),
                    index,
                });
            }
            weights.validate_len(n_raw)?;
            Ok(None)
        }
        MissingPolicy::Omit => {
            let kept: Vec<usize> = valid
                .into_iter()
                .enumerate()
                .filter_map(|(i, ok)| ok.then_some(i))
                .collect();
            if kept.is_empty() {
                return Err(SoError::InsufficientObservations {
                    context: "Pca::fit_with_config (all rows dropped by MissingPolicy::Omit)"
                        .to_owned(),
                    required: 2,
                    actual: 0,
                });
            }
            if kept.len() == n_raw {
                weights.validate_len(n_raw)?;
                Ok(None)
            } else {
                Ok(Some(kept))
            }
        }
        MissingPolicy::Propagate => Err(SoError::InvalidInput(
            "Pca::fit_with_config does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
                .to_owned(),
        )),
    }
}

/// Compute `(w1, d_var_1, n_eff)` from validated active equilibrated weights `w_eq` for `ddof = 1`.
fn pca_weighted_denom_d1(
    kind: WeightKind,
    n_ret: usize,
    w_eq: &[f64],
) -> SoResult<(f64, f64, f64)> {
    let n_act = w_eq.len();
    match kind {
        WeightKind::Uniform => {
            if n_ret < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Pca::fit_with_config".to_owned(),
                    required: 2,
                    actual: n_ret,
                });
            }
            let nf = n_ret as f64;
            Ok((nf, (n_ret - 1) as f64, nf))
        }
        WeightKind::Frequency => {
            let n_f: u64 = w_eq.iter().map(|&v| v as u64).sum();
            if n_f < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Pca::fit_with_config".to_owned(),
                    required: 2,
                    actual: n_f as usize,
                });
            }
            let nf = n_f as f64;
            Ok((nf, (n_f - 1) as f64, nf))
        }
        WeightKind::Analytic => {
            if n_act < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Pca::fit_with_config".to_owned(),
                    required: 2,
                    actual: n_act,
                });
            }
            let mut idx_max = 0usize;
            let mut w_max = w_eq[0];
            let mut w1_acc = NeumaierSum::new();
            for (a, &wt) in w_eq.iter().enumerate() {
                w1_acc.add(wt);
                if wt > w_max {
                    w_max = wt;
                    idx_max = a;
                }
            }
            let w1 = w1_acc.sum();
            let mut rem_acc = NeumaierSum::new();
            for (a, &wt) in w_eq.iter().enumerate() {
                if a != idx_max {
                    rem_acc.add(wt);
                }
            }
            let rem_sum = rem_acc.sum();
            let mut rem_cross = NeumaierSum::new();
            for (a, &wt) in w_eq.iter().enumerate() {
                if a != idx_max {
                    rem_cross.add(wt * (rem_sum - wt).max(0.0));
                }
            }
            let d_var = ((2.0 * w_max * rem_sum) + rem_cross.sum()) / w1;
            if !d_var.is_finite() || d_var <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "Pca::fit_with_config: analytic variance denominator is not finite positive"
                        .to_owned(),
                ));
            }
            Ok((w1, d_var, n_act as f64))
        }
        WeightKind::Sampling => {
            if n_act < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Pca::fit_with_config".to_owned(),
                    required: 2,
                    actual: n_act,
                });
            }
            let mut w1_acc = NeumaierSum::new();
            for &wt in w_eq {
                w1_acc.add(wt);
            }
            let w1 = w1_acc.sum();
            let d_var = w1 * ((n_act - 1) as f64) / (n_act as f64);
            if !d_var.is_finite() || d_var <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "Pca::fit_with_config: sampling variance denominator is not finite positive"
                        .to_owned(),
                ));
            }
            Ok((w1, d_var, n_act as f64))
        }
    }
}

/// Subnormal/tiny upscaling threshold $2^{-900}$ for PCA preprocessing.
const PCA_TINY_THRESHOLD: f64 = f64::from_bits(((1023 - 900) as u64) << 52);

/// Center (using 106-bit two-part `(mu_hi, mu_lo)`) and optionally standardize one feature
/// entry without intermediate overflow near `±f64::MAX` or subnormal quantization below `2^-900`.
#[inline]
fn pca_center_entry(val: f64, mu_hi: f64, mu_lo: f64, scale: f64, standardize: bool) -> f64 {
    if !standardize {
        let (hi, lo) = two_sum(val, -mu_hi);
        return hi + (lo - mu_lo);
    }
    let peak = val.abs().max(mu_hi.abs()).max(scale.abs());
    let ep: i32 = if peak > 1.0e280 {
        -512
    } else if peak > 0.0 && peak < PCA_TINY_THRESHOLD {
        512
    } else {
        0
    };
    let vs = scale_by_pow2_exp(val, ep);
    let mh = scale_by_pow2_exp(mu_hi, ep);
    let ml = scale_by_pow2_exp(mu_lo, ep);
    let sc = scale_by_pow2_exp(scale, ep);
    let (hi, lo) = two_sum(vs, -mh);
    (hi + (lo - ml)) / sc
}

type PcaUniformPreprocessed = (Mat<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Preprocess design matrix `x` for uniform [`Pca::fit_with_config`], zeroing exact constant columns
/// identically when `center == true` so rounding dust never creates spurious singular directions,
/// and prescaling extreme/subnormal standardized columns to avoid `±Inf` overflow.
fn pca_preprocess_matrix(
    x: MatRef<'_, f64>,
    center: bool,
    standardize: bool,
) -> SoResult<PcaUniformPreprocessed> {
    let n = x.nrows();
    let p = x.ncols();
    let denom_sqrt = ((n - 1) as f64).sqrt();
    let mut means = vec![0.0_f64; p];
    let mut mean_lo = vec![0.0_f64; p];
    let mut scales = vec![1.0_f64; p];
    let mut z = Mat::<f64>::zeros(n, p);
    let mut col_buf = vec![0.0_f64; n];

    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for (i, slot) in col_buf.iter_mut().enumerate() {
            let v = x[(i, j)];
            *slot = v;
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
        if center {
            let first = col_buf[0];
            if col_buf.iter().all(|&v| v == first) {
                means[j] = first;
                if standardize {
                    return Err(SoError::InvalidInput(format!(
                        "Pca::fit_with_config: column {j} has zero variance and cannot be standardized"
                    )));
                }
                // Column j of `z` stays identically 0.0.
                continue;
            }
            let e_px: i32 = if standardize && max_abs > 1.0e280 {
                -512
            } else if standardize && max_abs > 0.0 && max_abs < PCA_TINY_THRESHOLD {
                512
            } else {
                0
            };
            if e_px != 0 {
                for slot in &mut col_buf {
                    *slot = scale_by_pow2_exp(*slot, e_px);
                }
            }
            let parts = accurate_mean_and_residuals(&col_buf)?;
            means[j] = scale_by_pow2_exp(parts.mean, -e_px);
            mean_lo[j] = scale_by_pow2_exp(parts.mean_lo, -e_px);
            if standardize {
                let sd_pre = l2_norm(&parts.residuals) / denom_sqrt;
                let sd = scale_by_pow2_exp(sd_pre, -e_px);
                if !sd_pre.is_finite() || sd_pre <= 0.0 || !sd.is_finite() || sd <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "Pca::fit_with_config: column {j} has zero variance and cannot be standardized"
                    )));
                }
                scales[j] = sd;
                for (i, &r) in parts.residuals.iter().enumerate() {
                    z[(i, j)] = r / sd_pre;
                }
            } else {
                for (i, &r) in parts.residuals.iter().enumerate() {
                    z[(i, j)] = r;
                }
            }
        } else if standardize {
            let e_px: i32 = if max_abs > 1.0e280 {
                -512
            } else if max_abs > 0.0 && max_abs < PCA_TINY_THRESHOLD {
                512
            } else {
                0
            };
            if e_px != 0 {
                for slot in &mut col_buf {
                    *slot = scale_by_pow2_exp(*slot, e_px);
                }
            }
            let rms_pre = l2_norm(&col_buf) / denom_sqrt;
            let rms = scale_by_pow2_exp(rms_pre, -e_px);
            if !rms_pre.is_finite() || rms_pre <= 0.0 || !rms.is_finite() || rms <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Pca::fit_with_config: column {j} has zero norm and cannot be standardized"
                )));
            }
            scales[j] = rms;
            for (i, &v) in col_buf.iter().enumerate() {
                z[(i, j)] = v / rms_pre;
            }
        } else {
            for (i, &v) in col_buf.iter().enumerate() {
                z[(i, j)] = v;
            }
        }
    }
    Ok((z, means, mean_lo, scales))
}

type PcaWeightedPreprocessed = (Mat<f64>, Mat<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Preprocess retained matrix rows `kept_rows` (or all rows when `None`) with active indices
/// `active_rel` and equilibrated active weights `w_eq` for weighted PCA, returning
/// `(z_tilde_active, z_all_retained, means, mean_lo, scales)`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal weighted PCA preprocessing shares prevalidated retained/active slices"
)]
fn pca_preprocess_weighted(
    x: MatRef<'_, f64>,
    kept_opt: Option<&[usize]>,
    active_rel: &[usize],
    w_eq: &[f64],
    w1: f64,
    d_var: f64,
    center: bool,
    standardize: bool,
) -> SoResult<PcaWeightedPreprocessed> {
    let n_ret = kept_opt.map_or(x.nrows(), |k| k.len());
    let n_act = active_rel.len();
    let p = x.ncols();
    let mut means = vec![0.0_f64; p];
    let mut mean_lo = vec![0.0_f64; p];
    let mut scales = vec![1.0_f64; p];
    let mut z_tilde = Mat::<f64>::zeros(n_act, p);
    let mut z_all = Mat::<f64>::zeros(n_ret, p);

    let sqrt_w_over_d: Vec<f64> = w_eq.iter().map(|&wt| (wt / d_var).sqrt()).collect();
    let active_raw: Vec<usize> = match kept_opt {
        None => active_rel.to_vec(),
        Some(kept) => active_rel.iter().map(|&r| kept[r]).collect(),
    };

    let mut act_col = vec![0.0_f64; n_act];
    for j in 0..p {
        for (a, &raw_i) in active_raw.iter().enumerate() {
            act_col[a] = x[(raw_i, j)];
        }
        if center {
            let first = act_col[0];
            if act_col.iter().all(|&v| v == first) {
                means[j] = first;
                if standardize {
                    return Err(SoError::InvalidInput(format!(
                        "Pca::fit_with_config: column {j} has zero active variance and cannot be standardized"
                    )));
                }
                // Active rows of z_tilde stay identically 0.0; fill z_all for zero-weight rows too.
                for r in 0..n_ret {
                    let raw_i = kept_opt.map_or(r, |k| k[r]);
                    let val = x[(raw_i, j)];
                    z_all[(r, j)] = if val == first { 0.0 } else { val - first };
                }
                continue;
            }

            let mut min_v = first;
            let mut max_v = first;
            let mut max_abs = first.abs();
            for &v in &act_col[1..] {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            let e_px: i32 = if max_abs > 1.0e280 {
                -512
            } else if max_abs > 0.0 && max_abs < PCA_TINY_THRESHOLD {
                512
            } else {
                0
            };
            let anchor = sterbenz_anchor(
                scale_by_pow2_exp(min_v, e_px),
                scale_by_pow2_exp(max_v, e_px),
            );

            // Pass 1: exact two_prod with ExactAccumulator fallback on cancellation.
            let mut s0_acc = NeumaierSum::new();
            let mut abs0 = 0.0_f64;
            for (&v, &wt) in act_col.iter().zip(w_eq.iter()) {
                let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                let (p_hi, p_lo) = two_prod(wt, shifted);
                s0_acc.add(p_hi);
                s0_acc.add(p_lo);
                abs0 += p_hi.abs() + p_lo.abs();
            }
            let s0_fast = s0_acc.sum();
            let s0 = if !s0_fast.is_finite() || abs0 > 64.0 * s0_fast.abs() {
                let mut terms = Vec::with_capacity(n_act.saturating_mul(2));
                for (&v, &wt) in act_col.iter().zip(w_eq.iter()) {
                    let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                    let (p_hi, p_lo) = two_prod(wt, shifted);
                    terms.push(p_hi);
                    terms.push(p_lo);
                }
                neumaier_sum(&terms)?
            } else {
                s0_fast
            };
            let mu0 = s0 / w1;

            // Pass 2: error-free two_sum residual split + two_prod with ExactAccumulator fallback.
            let mut s1_acc = NeumaierSum::new();
            let mut abs1 = 0.0_f64;
            for (&v, &wt) in act_col.iter().zip(w_eq.iter()) {
                let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                let (r_hi, r_lo) = two_sum(shifted, -mu0);
                let (ph1, pl1) = two_prod(wt, r_hi);
                let (ph2, pl2) = two_prod(wt, r_lo);
                s1_acc.add(ph1);
                s1_acc.add(pl1);
                s1_acc.add(ph2);
                s1_acc.add(pl2);
                abs1 += ph1.abs() + pl1.abs() + ph2.abs() + pl2.abs();
            }
            let s1_fast = s1_acc.sum();
            let s1 = if !s1_fast.is_finite() || abs1 > 64.0 * s1_fast.abs() {
                let mut terms = Vec::with_capacity(n_act.saturating_mul(4));
                for (&v, &wt) in act_col.iter().zip(w_eq.iter()) {
                    let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                    let (r_hi, r_lo) = two_sum(shifted, -mu0);
                    let (ph1, pl1) = two_prod(wt, r_hi);
                    let (ph2, pl2) = two_prod(wt, r_lo);
                    terms.push(ph1);
                    terms.push(pl1);
                    terms.push(ph2);
                    terms.push(pl2);
                }
                neumaier_sum(&terms)?
            } else {
                s1_fast
            };
            let delta_mu = s1 / w1;

            let ((m_hi0, m_lo0), _) = dd_add_with_err(anchor, 0.0, mu0, 0.0)?;
            let ((ms_hi, ms_lo), _) = dd_add_with_err(m_hi0, m_lo0, delta_mu, 0.0)?;
            let mu = scale_by_pow2_exp(ms_hi, -e_px);
            let mu_lo = scale_by_pow2_exp(ms_lo, -e_px);
            if !mu.is_finite() || !mu_lo.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "Pca::fit_with_config: weighted mean overflowed on column {j}"
                )));
            }
            means[j] = mu;
            mean_lo[j] = if mu == 0.0 { 0.0 } else { mu_lo };

            if standardize {
                let mut max_d = 0.0_f64;
                for &v in &act_col {
                    let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                    let (hi, lo) = two_sum(shifted, -mu0);
                    let d = (hi + (lo - delta_mu)).abs();
                    if d > max_d {
                        max_d = d;
                    }
                }
                if max_d == 0.0 || !max_d.is_finite() {
                    return Err(SoError::InvalidInput(format!(
                        "Pca::fit_with_config: column {j} has zero active variance and cannot be standardized"
                    )));
                }
                let e_d = pow2_exponent(max_d);
                let mut s2 = NeumaierSum::new();
                for (&v, &wt) in act_col.iter().zip(w_eq.iter()) {
                    let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                    let (hi, lo) = two_sum(shifted, -mu0);
                    let d = hi + (lo - delta_mu);
                    let u = scale_by_pow2_exp(d, -e_d);
                    s2.add(wt * u * u);
                }
                let sd_prescaled = scale_by_pow2_exp((s2.sum().max(0.0) / d_var).sqrt(), e_d);
                let sd = scale_by_pow2_exp(sd_prescaled, -e_px);
                if !sd_prescaled.is_finite() || sd_prescaled <= 0.0 || !sd.is_finite() || sd <= 0.0
                {
                    return Err(SoError::InvalidInput(format!(
                        "Pca::fit_with_config: column {j} has zero active variance and cannot be standardized"
                    )));
                }
                scales[j] = sd;
                // Divide strictly inside the `e_px`-prescaled coordinate system so `|x - mu| > f64::MAX`
                // never overflows to ±Inf before standardization.
                for (a, (&v, &sw)) in act_col.iter().zip(sqrt_w_over_d.iter()).enumerate() {
                    let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                    let (hi, lo) = two_sum(shifted, -mu0);
                    let d_pre = hi + (lo - delta_mu);
                    z_tilde[(a, j)] = sw * (d_pre / sd_prescaled);
                }
                for r in 0..n_ret {
                    let raw_i = kept_opt.map_or(r, |k| k[r]);
                    let val = x[(raw_i, j)];
                    let vs = scale_by_pow2_exp(val, e_px);
                    z_all[(r, j)] = if vs.is_finite() {
                        let shifted = vs - anchor;
                        let (hi, lo) = two_sum(shifted, -mu0);
                        (hi + (lo - delta_mu)) / sd_prescaled
                    } else {
                        pca_center_entry(val, means[j], mean_lo[j], scales[j], true)
                    };
                }
            } else {
                for (a, (&v, &sw)) in act_col.iter().zip(sqrt_w_over_d.iter()).enumerate() {
                    let shifted = scale_by_pow2_exp(v, e_px) - anchor;
                    let (hi, lo) = two_sum(shifted, -mu0);
                    let d = scale_by_pow2_exp(hi + (lo - delta_mu), -e_px);
                    z_tilde[(a, j)] = sw * d;
                }
                for r in 0..n_ret {
                    let raw_i = kept_opt.map_or(r, |k| k[r]);
                    z_all[(r, j)] =
                        pca_center_entry(x[(raw_i, j)], means[j], mean_lo[j], 1.0, false);
                }
            }
        } else if standardize {
            let max_abs = act_col.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if max_abs == 0.0 || !max_abs.is_finite() {
                return Err(SoError::InvalidInput(format!(
                    "Pca::fit_with_config: column {j} has zero active norm and cannot be standardized"
                )));
            }
            let e_s = pow2_exponent(max_abs);
            let mut s2 = NeumaierSum::new();
            for (&v, &wt) in act_col.iter().zip(w_eq.iter()) {
                let u = scale_by_pow2_exp(v, -e_s);
                s2.add(wt * u * u);
            }
            let rms_scaled = (s2.sum().max(0.0) / d_var).sqrt();
            let rms = scale_by_pow2_exp(rms_scaled, e_s);
            if !rms_scaled.is_finite() || rms_scaled <= 0.0 || !rms.is_finite() || rms <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Pca::fit_with_config: column {j} has zero active norm and cannot be standardized"
                )));
            }
            scales[j] = rms;
            for (a, (&v, &sw)) in act_col.iter().zip(sqrt_w_over_d.iter()).enumerate() {
                z_tilde[(a, j)] = sw * (scale_by_pow2_exp(v, -e_s) / rms_scaled);
            }
            for r in 0..n_ret {
                let raw_i = kept_opt.map_or(r, |k| k[r]);
                z_all[(r, j)] = pca_center_entry(x[(raw_i, j)], 0.0, 0.0, rms, true);
            }
        } else {
            for (a, (&v, &sw)) in act_col.iter().zip(sqrt_w_over_d.iter()).enumerate() {
                z_tilde[(a, j)] = sw * v;
            }
            for r in 0..n_ret {
                let raw_i = kept_opt.map_or(r, |k| k[r]);
                z_all[(r, j)] = x[(raw_i, j)];
            }
        }
    }

    Ok((z_tilde, z_all, means, mean_lo, scales))
}

impl Pca {
    /// Fit exact thin-SVD PCA retaining `n_components` principal components (centered).
    ///
    /// Delegates to [`Self::fit_with_config`] with `center = true`,
    /// `zero_pad_rank_deficient = false`, `weights = Weights::Uniform`, and
    /// `missing = MissingPolicy::Raise`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::InvalidInput`] if
    /// `n_components == 0`, `n_components > min(n, p)`, or `standardize` encounters a constant
    /// column, or [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn fit(x: MatRef<'_, f64>, n_components: usize, standardize: bool) -> SoResult<Self> {
        Self::fit_with_config(
            x,
            &PcaConfig {
                n_components: Some(n_components),
                center: true,
                standardize,
                zero_pad_rank_deficient: false,
                weights: Weights::Uniform,
                missing: MissingPolicy::Raise,
            },
        )
    }

    /// Fit exact thin-SVD PCA with explicit [`PcaConfig`] options (`center`, `standardize`,
    /// `n_components`, `zero_pad_rank_deficient`, ADR-005 typed `weights`, and `missing`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if non-uniform weights length disagrees with
    /// `x.nrows()`, [`SoError::InsufficientObservations`] if effective/active sample size `< 2`,
    /// [`SoError::InvalidInput`] if `missing` is [`MissingPolicy::Propagate`], `n_components`
    /// is out of bounds, weights violate domain rules, or `standardize` encounters a
    /// zero-dispersion column, [`SoError::NonFiniteInput`] if `x` or `weights` contains `±Inf`
    /// (under all policies) or `NaN` under [`MissingPolicy::Raise`], or
    /// [`SoError::NumericalInstability`] on weight equilibration underflow.
    pub fn fit_with_config(x: MatRef<'_, f64>, config: &PcaConfig) -> SoResult<Self> {
        let n_raw = x.nrows();
        let p = x.ncols();
        let kept_opt = pca_listwise_kept_rows(x, &config.weights, config.missing)?;
        let n_ret = kept_opt.as_ref().map_or(n_raw, Vec::len);

        // Fast unweighted path (preserves exact legacy Uniform numerics).
        if config.weights.is_uniform() {
            if n_ret < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Pca::fit_with_config".to_owned(),
                    required: 2,
                    actual: n_ret,
                });
            }
            let max_k = if config.zero_pad_rank_deficient {
                p
            } else {
                n_ret.min(p)
            };
            let n_components = config.n_components.unwrap_or_else(|| n_ret.min(p));
            if n_components == 0 || n_components > max_k {
                return Err(SoError::InvalidInput(format!(
                    "Pca::fit_with_config: n_components must be in 1..={max_k}, got {n_components}"
                )));
            }

            let x_kept_owned = kept_opt
                .as_ref()
                .map(|kept| Mat::from_fn(kept.len(), p, |r, c| x[(kept[r], c)]));
            let x_ref = match &x_kept_owned {
                Some(m) => m.as_ref(),
                None => x,
            };

            let (z, mean, mean_lo, scale) =
                pca_preprocess_matrix(x_ref, config.center, config.standardize)?;
            let svd = SvdSolver::factor_thin(z.as_ref())?;
            let all_sv = svd.singular_values();
            let denom = (n_ret - 1) as f64;

            let active_rank = if config.zero_pad_rank_deficient {
                let sigma_max = all_sv.first().copied().unwrap_or(0.0);
                if sigma_max == 0.0 {
                    0
                } else {
                    let tol = (n_ret.max(p) as f64) * f64::EPSILON * sigma_max;
                    all_sv.iter().take_while(|&&s| s > tol).count()
                }
            } else {
                all_sv.len()
            };
            let active_k = n_components.min(active_rank);

            let total_variance: f64 = all_sv[..active_rank].iter().map(|&s| (s * s) / denom).sum();

            let u_full = svd.u();
            let v_full = svd.v();
            let mut u_active = Mat::from_fn(n_ret, active_k, |i, j| u_full[(i, j)]);
            let mut v_active = Mat::from_fn(p, active_k, |i, j| v_full[(i, j)]);
            if active_k > 0 {
                deterministic_sign_flip(&mut v_active, Some(&mut u_active));
            }

            let mut singular_values = vec![0.0_f64; n_components];
            let mut explained_variance = vec![0.0_f64; n_components];
            let mut explained_variance_ratio = vec![0.0_f64; n_components];
            for j in 0..active_k {
                let s = all_sv[j];
                let ev = (s * s) / denom;
                singular_values[j] = s;
                explained_variance[j] = ev;
                explained_variance_ratio[j] = if total_variance > 0.0 {
                    ev / total_variance
                } else {
                    0.0
                };
            }

            let components = Mat::from_fn(p, n_components, |i, j| {
                if j < active_k { v_active[(i, j)] } else { 0.0 }
            });
            let scores = Mat::from_fn(n_ret, n_components, |i, j| {
                if j < active_k {
                    u_active[(i, j)] * singular_values[j]
                } else {
                    0.0
                }
            });
            let loadings = Mat::from_fn(p, n_components, |i, j| {
                if j < active_k {
                    v_active[(i, j)] * explained_variance[j].sqrt()
                } else {
                    0.0
                }
            });

            return Ok(Self {
                n_obs: n_ret,
                n_obs_raw: n_raw,
                n_active: n_ret,
                n_eff: n_ret as f64,
                weight_kind: WeightKind::Uniform,
                kept_rows: kept_opt,
                n_features: p,
                n_components,
                center: config.center,
                standardize: config.standardize,
                mean,
                mean_lo,
                scale,
                singular_values,
                explained_variance,
                explained_variance_ratio,
                total_variance,
                components,
                scores,
                loadings,
            });
        }

        // Weighted path (Frequency / Analytic / Sampling) per ADR-005 §1.2D.
        let weights_ret: Cow<'_, Weights> = match &kept_opt {
            None => Cow::Borrowed(&config.weights),
            Some(kept) => Cow::Owned(config.weights.select_rows(kept)?),
        };
        let weight_kind = weights_ret.kind();
        let active_rel = weights_ret.active_indices(n_ret);
        let n_act = active_rel.len();
        let w_eq = weights_ret.equilibrated_active(n_ret)?;
        let (w1, d_var, n_eff) = pca_weighted_denom_d1(weight_kind, n_ret, &w_eq)?;

        let max_k = if config.zero_pad_rank_deficient {
            p
        } else {
            n_act.min(p)
        };
        let n_components = config.n_components.unwrap_or_else(|| n_act.min(p));
        if n_components == 0 || n_components > max_k {
            return Err(SoError::InvalidInput(format!(
                "Pca::fit_with_config: n_components must be in 1..={max_k}, got {n_components}"
            )));
        }

        let (z_tilde, z_all, mean, mean_lo, scale) = pca_preprocess_weighted(
            x,
            kept_opt.as_deref(),
            &active_rel,
            &w_eq,
            w1,
            d_var,
            config.center,
            config.standardize,
        )?;

        let svd = SvdSolver::factor_thin(z_tilde.as_ref())?;
        let all_sv = svd.singular_values();

        let active_rank = if config.zero_pad_rank_deficient {
            let sigma_max = all_sv.first().copied().unwrap_or(0.0);
            if sigma_max == 0.0 {
                0
            } else {
                let tol = (n_act.max(p) as f64) * f64::EPSILON * sigma_max;
                all_sv.iter().take_while(|&&s| s > tol).count()
            }
        } else {
            all_sv.len()
        };
        let active_k = n_components.min(active_rank);

        let total_variance: f64 = all_sv[..active_rank].iter().map(|&s| s * s).sum();

        let v_full = svd.v();
        let mut v_active = Mat::from_fn(p, active_k, |i, j| v_full[(i, j)]);
        if active_k > 0 {
            deterministic_sign_flip(&mut v_active, None);
        }

        let sv_scale = (n_eff - 1.0).sqrt();
        let mut singular_values = vec![0.0_f64; n_components];
        let mut explained_variance = vec![0.0_f64; n_components];
        let mut explained_variance_ratio = vec![0.0_f64; n_components];
        for j in 0..active_k {
            let s = all_sv[j];
            let ev = s * s;
            singular_values[j] = s * sv_scale;
            explained_variance[j] = ev;
            explained_variance_ratio[j] = if total_variance > 0.0 {
                ev / total_variance
            } else {
                0.0
            };
        }

        let components = Mat::from_fn(p, n_components, |i, j| {
            if j < active_k { v_active[(i, j)] } else { 0.0 }
        });
        // Unwhitened projection T = Z V_K so pca.scores == pca.transform(X_retained)
        // for all retained rows (including zero-weight rows) and matches row-expanded Frequency PCA.
        let scores = mat_mul(z_all.as_ref(), components.as_ref())?;
        let loadings = Mat::from_fn(p, n_components, |i, j| {
            if j < active_k {
                v_active[(i, j)] * all_sv[j]
            } else {
                0.0
            }
        });

        Ok(Self {
            n_obs: n_ret,
            n_obs_raw: n_raw,
            n_active: n_act,
            n_eff,
            weight_kind,
            kept_rows: kept_opt,
            n_features: p,
            n_components,
            center: config.center,
            standardize: config.standardize,
            mean,
            mean_lo,
            scale,
            singular_values,
            explained_variance,
            explained_variance_ratio,
            total_variance,
            components,
            scores,
            loadings,
        })
    }

    /// Project new observations $X_{\text{new}} \in \mathbb{R}^{m \times p}$ onto the principal axes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.ncols() != self.n_features` or
    /// [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "Pca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("Pca::transform", x)?;
        let z = Mat::from_fn(x.nrows(), self.n_features, |i, j| {
            let ml = self.mean_lo.get(j).copied().unwrap_or(0.0);
            pca_center_entry(x[(i, j)], self.mean[j], ml, self.scale[j], self.standardize)
        });
        mat_mul(z.as_ref(), self.components.as_ref())
    }

    /// Reconstruct observations in the original feature space from score matrix $T \in \mathbb{R}^{m \times K}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `scores.ncols() != self.n_components` or
    /// [`SoError::NonFiniteInput`] if `scores` contains non-finite values.
    pub fn inverse_transform(&self, scores: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if scores.ncols() != self.n_components {
            return Err(SoError::DimensionMismatch {
                context: "Pca::inverse_transform columns".to_owned(),
                expected: self.n_components,
                actual: scores.ncols(),
            });
        }
        validate_finite_mat("Pca::inverse_transform", scores)?;
        let z_hat = mat_mul_t(scores, self.components.as_ref())?;
        Ok(Mat::from_fn(scores.nrows(), self.n_features, |i, j| {
            z_hat[(i, j)] * self.scale[j] + self.mean[j]
        }))
    }
}

// ============================================================================
// 2. Halko–Martinsson–Tropp Randomized PCA
// ============================================================================

/// Randomized Principal Component Analysis via Halko–Martinsson–Tropp (2011)
/// randomized range finder with QR-stabilized subspace power iterations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomizedPca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Number of retained components $K$.
    pub n_components: usize,
    /// Training feature means $\hat{\mu} \in \mathbb{R}^p$.
    pub mean: Vec<f64>,
    /// Approximate top-$K$ singular values of centered $X_c$.
    pub singular_values: Vec<f64>,
    /// Explained variance $\hat{\lambda}_k = \hat{\sigma}_k^2 / (n - 1)$.
    pub explained_variance: Vec<f64>,
    /// Fraction of total variance explained by each retained component.
    pub explained_variance_ratio: Vec<f64>,
    /// Exact total variance $\|X_c\|_F^2 / (n - 1)$.
    pub total_variance: f64,
    /// Orthonormal principal axes $V_K \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub components: Mat<f64>,
    /// Principal component scores $T = X_c V_K \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// Loadings $L = V_K \operatorname{diag}(\sqrt{\hat{\lambda}_k}) \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub loadings: Mat<f64>,
}

impl RandomizedPca {
    /// Fit randomized PCA using Halko–Martinsson–Tropp Algorithm 4.4.
    ///
    /// Uses Gaussian test matrix of width $l = \min(\min(n, p), K + \text{n\_oversamples})$
    /// and `n_power_iter` stabilized subspace iterations seeded deterministically by `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_components: usize,
        n_oversamples: usize,
        n_power_iter: usize,
        seed: u64,
    ) -> SoResult<Self> {
        Self::fit_impl(x, n_components, n_oversamples, n_power_iter, seed, true)
    }

    fn fit_impl(
        x: MatRef<'_, f64>,
        n_components: usize,
        n_oversamples: usize,
        n_power_iter: usize,
        seed: u64,
        allow_parallel: bool,
    ) -> SoResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        if p < 1 {
            return Err(SoError::InvalidInput(format!(
                "RandomizedPca::fit: need at least 1 column(s), got {p}"
            )));
        }
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RandomizedPca::fit".to_owned(),
                required: 2,
                actual: n,
            });
        }

        // Pass 1: fused layout-aware finiteness check, column sums, and global max-abs.
        let (total_sums, mut max_abs) = rpca_pass1(x, allow_parallel)?;
        let sums_finite = total_sums.iter().all(|v| v.is_finite());
        if !sums_finite {
            // Distinguishes NaN/±Inf (canonical NonFiniteInput) from finite overflow (e.g. 1e306).
            validate_finite_mat("RandomizedPca::fit", x)?;
            max_abs = mat_max_abs(x)?;
        }

        let max_k = n.min(p);
        if n_components == 0 || n_components > max_k {
            return Err(SoError::InvalidInput(format!(
                "RandomizedPca::fit: n_components must be in 1..={max_k}, got {n_components}"
            )));
        }

        if max_abs == 0.0 {
            return zero_rpca_result(n, p, n_components, vec![0.0_f64; p]);
        }

        let nf = n as f64;
        let denom = (n - 1) as f64;
        let (mean, total_sse_scaled, scale_exp, explicit_mat) =
            if !sums_finite || !(RPCA_SAFE_SCALE_LO..=RPCA_SAFE_SCALE_HI).contains(&max_abs) {
                let exp = pow2_exponent(max_abs);
                let (x_c, mean, total_sse, any_nonzero) =
                    rpca_build_scaled_centered(x, exp, allow_parallel)?;
                if !any_nonzero {
                    return zero_rpca_result(n, p, n_components, mean);
                }
                let total_sse = if total_sse == 0.0 {
                    let fnorm = frobenius_norm(x_c.as_ref())?;
                    fnorm * fnorm
                } else {
                    total_sse
                };
                if total_sse == 0.0 {
                    return zero_rpca_result(n, p, n_components, mean);
                }
                (mean, total_sse, exp, Some(x_c))
            } else {
                // Pass 2: shifted residual refinement for two-part (mean_hi, mean_lo) and column SSE.
                let m0: Vec<f64> = total_sums.iter().map(|&s| s / nf).collect();
                let (corr, s2) = rpca_pass2(x, &m0, allow_parallel)?;
                let mut mean = vec![0.0_f64; p];
                let mut mean_lo = vec![0.0_f64; p];
                let mut col_sse = vec![0.0_f64; p];
                for j in 0..p {
                    let (mh, ml) = two_sum(m0[j], corr[j] / nf);
                    mean[j] = mh;
                    mean_lo[j] = ml;
                    col_sse[j] = (s2[j] - (corr[j] * corr[j]) / nf).max(0.0);
                }
                // Implicit centering X_c = X - 1 * mu^T is guaranteed to lose < 0.3 bits by
                // Cauchy-Schwarz whenever mean[j]^2 <= 0.25 * var[j] for every column j.
                let can_implicit = (0..p).all(|j| mean[j] * mean[j] <= 0.25 * (col_sse[j] / nf));
                if can_implicit {
                    let total_sse: f64 = col_sse.iter().sum();
                    if total_sse == 0.0 {
                        return zero_rpca_result(n, p, n_components, mean);
                    }
                    (mean, total_sse, 0_i32, None)
                } else {
                    let (x_c, total_sse) =
                        rpca_build_explicit_centered(x, &mean, &mean_lo, allow_parallel)?;
                    if total_sse == 0.0 {
                        return zero_rpca_result(n, p, n_components, mean);
                    }
                    (mean, total_sse, 0_i32, Some(x_c))
                }
            };

        let op = match explicit_mat {
            Some(mat) => CenteredMatrix::Explicit(mat),
            None => CenteredMatrix::Implicit { x, mean: &mean },
        };

        let l = (n_components.saturating_add(n_oversamples)).min(max_k);
        // Use Gram-accelerated subspace iteration when tall-skinny (n >= 2*p, p <= 1024)
        // and either l == p (full right-space span) or q >= 1 with strictly fewer FLOPs
        // than alternating HMT. Automatically falls back to un-squared Direct HMT whenever
        // the spectrum is ill-conditioned or rank-deficient.
        let use_gram = n >= 2 * p
            && p <= 1024
            && (l == p || (n_power_iter >= 1 && p + 2 * n_components < 4 * (n_power_iter + 1) * l));

        let gram_fit = if use_gram {
            rpca_try_fit_via_gram(&op, n_components, l, n_power_iter, seed, allow_parallel)?
        } else {
            None
        };

        let (sv_scaled, components, mut scores) = match gram_fit {
            Some(res) => res,
            None => {
                rpca_fit_via_direct_hmt(&op, n_components, l, n_power_iter, seed, allow_parallel)?
            }
        };

        let total_var_scaled = total_sse_scaled / denom;
        let ev_scaled: Vec<f64> = sv_scaled.iter().map(|&s| (s * s) / denom).collect();
        let explained_variance_ratio: Vec<f64> = ev_scaled
            .iter()
            .map(|&ev| {
                if total_var_scaled > 0.0 {
                    ev / total_var_scaled
                } else {
                    0.0
                }
            })
            .collect();

        let (singular_values, explained_variance, total_variance, loadings) = if scale_exp == 0 {
            let loadings = Mat::from_fn(p, n_components, |i, j| {
                components[(i, j)] * ev_scaled[j].sqrt()
            });
            (sv_scaled, ev_scaled, total_var_scaled, loadings)
        } else {
            let exp2 = scale_exp.saturating_mul(2);
            let singular_values: Vec<f64> = sv_scaled
                .iter()
                .map(|&s| scale_by_pow2_exp(s, scale_exp))
                .collect();
            let explained_variance: Vec<f64> = ev_scaled
                .iter()
                .map(|&ev| scale_by_pow2_exp(ev, exp2))
                .collect();
            let total_variance = scale_by_pow2_exp(total_var_scaled, exp2);
            let loading_scales: Vec<f64> = ev_scaled
                .iter()
                .map(|&ev| scale_by_pow2_exp(ev.sqrt(), scale_exp))
                .collect();
            let loadings = Mat::from_fn(p, n_components, |i, j| {
                components[(i, j)] * loading_scales[j]
            });
            rpca_scale_mat_pow2_in_place(&mut scores, scale_exp);
            (
                singular_values,
                explained_variance,
                total_variance,
                loadings,
            )
        };

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            mean,
            singular_values,
            explained_variance,
            explained_variance_ratio,
            total_variance,
            components,
            scores,
            loadings,
        })
    }

    /// Project new centered observations onto the learned principal axes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "RandomizedPca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("RandomizedPca::transform", x)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features, |i, j| x[(i, j)] - self.mean[j]);
        mat_mul(xc.as_ref(), self.components.as_ref())
    }

    /// Reconstruct observations from projected scores.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn inverse_transform(&self, scores: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if scores.ncols() != self.n_components {
            return Err(SoError::DimensionMismatch {
                context: "RandomizedPca::inverse_transform columns".to_owned(),
                expected: self.n_components,
                actual: scores.ncols(),
            });
        }
        validate_finite_mat("RandomizedPca::inverse_transform", scores)?;
        let rec = mat_mul_t(scores, self.components.as_ref())?;
        Ok(Mat::from_fn(scores.nrows(), self.n_features, |i, j| {
            rec[(i, j)] + self.mean[j]
        }))
    }
}

// ============================================================================
// 3. Probabilistic PCA (Tipping & Bishop 1999)
// ============================================================================

/// Probabilistic PCA (Tipping & Bishop 1999) closed-form maximum likelihood estimator
/// for $x_i = \mu + W z_i + \varepsilon_i$, $z_i \sim \mathcal{N}(0, I_q)$,
/// $\varepsilon_i \sim \mathcal{N}(0, \sigma^2 I_p)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbabilisticPca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of observed features $p$.
    pub n_features: usize,
    /// Number of latent factors $q < p$.
    pub n_components: usize,
    /// Sample mean $\hat{\mu} \in \mathbb{R}^p$.
    pub mean: Vec<f64>,
    /// MLE loading matrix $\hat{W} = U_q (\Lambda_q - \hat{\sigma}^2 I_q)^{1/2} \in \mathbb{R}^{p \times q}$.
    #[serde(with = "serde_mat")]
    pub w_loadings: Mat<f64>,
    /// MLE isotropic noise variance $\hat{\sigma}^2 = \frac{1}{p - q}\sum_{j=q+1}^p \lambda_j$.
    pub noise_variance: f64,
    /// Exact maximized marginal Gaussian log-likelihood $\ell(\hat{\mu}, \hat{W}, \hat{\sigma}^2)$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion ($\text{AIC} = -2\ell + 2k$).
    pub aic: f64,
    /// Bayesian Information Criterion ($\text{BIC} = -2\ell + k \ln n$).
    pub bic: f64,
    /// Posterior latent expectations $\mathbb{E}[z_i \mid x_i] \in \mathbb{R}^{n \times q}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
}

impl ProbabilisticPca {
    /// Fit Probabilistic PCA via exact Tipping–Bishop (1999) closed-form MLE.
    ///
    /// Requires $n \ge 2$, $p \ge 2$, and $1 \le q < p$ so that at least one trailing
    /// eigenvalue identifies $\hat{\sigma}^2 > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`] if the trailing
    /// residual variance $\hat{\sigma}^2$ is zero.
    pub fn fit(x: MatRef<'_, f64>, n_components: usize) -> SoResult<Self> {
        validate_data_mat("ProbabilisticPca::fit", x, 2, 2)?;
        let n = x.nrows();
        let p = x.ncols();
        if n_components == 0 || n_components >= p {
            return Err(SoError::InvalidInput(format!(
                "ProbabilisticPca::fit: n_components must be in 1..={}, got {n_components}",
                p - 1
            )));
        }

        let (x_c, mean, _) = center_and_scale("ProbabilisticPca::fit", x, false)?;
        let svd = SvdSolver::factor_thin(x_c.as_ref())?;
        let nf = n as f64;
        let sv = svd.singular_values();

        // Full descending eigenvalue spectrum of MLE covariance S_ML = (1/n) X_c^T X_c
        let mut eigvals = vec![0.0_f64; p];
        for (j, &s) in sv.iter().enumerate() {
            eigvals[j] = (s * s) / nf;
        }

        let tail_sum: f64 = eigvals[n_components..].iter().sum();
        let noise_variance = tail_sum / ((p - n_components) as f64);
        if noise_variance <= 1e-15 || !noise_variance.is_finite() {
            return Err(SoError::SingularMatrix(
                "ProbabilisticPca::fit: residual variance sigma^2 is zero (data lies in a lower-dimensional subspace)"
                    .to_owned(),
            ));
        }

        let v_full = svd.v();
        let mut u_q = Mat::from_fn(p, n_components, |i, j| {
            if j < v_full.ncols() {
                v_full[(i, j)]
            } else {
                0.0
            }
        });
        deterministic_sign_flip(&mut u_q, None);

        let w_loadings = Mat::from_fn(p, n_components, |i, j| {
            let diff = (eigvals[j] - noise_variance).max(0.0);
            u_q[(i, j)] * diff.sqrt()
        });

        // Exact marginal log-likelihood:
        // ell = -(n / 2) * (p * ln(2*pi) + ln|C| + tr(C^{-1} S_ML))
        let mut log_det_c = ((p - n_components) as f64) * noise_variance.ln();
        let mut tr_c_inv_s = (p - n_components) as f64;
        for &lam in &eigvals[..n_components] {
            let c_eig = lam.max(noise_variance);
            log_det_c += c_eig.ln();
            tr_c_inv_s += lam / c_eig;
        }
        let log_likelihood = -0.5 * nf * ((p as f64) * (2.0 * PI).ln() + log_det_c + tr_c_inv_s);

        // Effective free parameters: p (mean) + p*q - q*(q-1)/2 (W mod rotation) + 1 (sigma^2)
        let n_params = p + p * n_components - (n_components * (n_components - 1)) / 2 + 1;
        let (aic, bic) = aic_bic(log_likelihood, n_params, n);

        // Posterior latent mean: E[z | x] = M^{-1} W^T (x - mu), M = W^T W + sigma^2 I_q
        let scores = ppca_posterior_mean(x_c.as_ref(), w_loadings.as_ref(), noise_variance)?;

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            mean,
            w_loadings,
            noise_variance,
            log_likelihood,
            aic,
            bic,
            scores,
        })
    }

    /// Zero-copy low-rank-plus-diagonal marginal covariance operator
    /// $\hat{C} = \hat{W}\hat{W}^\top + \hat{\sigma}^2 I_p$.
    ///
    /// # Errors
    /// Returns [`SoError::DimensionMismatch`] for inconsistent loading dimensions or
    /// [`SoError::NonFiniteInput`] if `w_loadings` or `noise_variance` is non-finite.
    pub fn covariance_operator(&self) -> SoResult<LowRankPlusDiag<'_>> {
        let w = self.w_loadings.as_ref();
        for (axis, expected, actual) in [
            ("rows", self.n_features, w.nrows()),
            ("columns", self.n_components, w.ncols()),
        ] {
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("ProbabilisticPca::covariance_operator loading {axis}"),
                    expected,
                    actual,
                });
            }
        }
        LowRankPlusDiag::with_scalar_diag(1.0, w.transpose(), self.noise_variance)
    }

    /// Model-implied marginal covariance $\hat{C} = \hat{W}\hat{W}^\top + \hat{\sigma}^2 I_p$.
    ///
    /// # Errors
    /// Returns [`SoError::DimensionMismatch`] for inconsistent loading dimensions
    /// or a numerical error if the covariance cannot be represented in finite precision.
    pub fn covariance(&self) -> SoResult<Mat<f64>> {
        let w = self.w_loadings.as_ref();
        for (axis, expected, actual) in [
            ("rows", self.n_features, w.nrows()),
            ("columns", self.n_components, w.ncols()),
        ] {
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("ProbabilisticPca::covariance loading {axis}"),
                    expected,
                    actual,
                });
            }
        }
        let diag = vec![self.noise_variance; self.n_features];
        let mut c = Mat::<f64>::zeros(self.n_features, self.n_features);
        let mut ws = Workspace::new();
        syrk_plus_diag_into(c.as_mut(), &diag, 1.0, w.transpose(), &mut ws)?;
        if validate_finite_mat("PPCA covariance", c.as_ref()).is_err() {
            return Err(SoError::NumericalInstability(
                "PPCA covariance outside finite range".to_owned(),
            ));
        }
        Ok(c)
    }

    /// Compute posterior latent mean $\mathbb{E}[z \mid x] = M^{-1} \hat{W}^\top (x - \hat{\mu})$
    /// for new observations `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "ProbabilisticPca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("ProbabilisticPca::transform", x)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features, |i, j| x[(i, j)] - self.mean[j]);
        ppca_posterior_mean(xc.as_ref(), self.w_loadings.as_ref(), self.noise_variance)
    }
}

fn ppca_posterior_mean(
    x_c: MatRef<'_, f64>,
    w: MatRef<'_, f64>,
    noise_var: f64,
) -> SoResult<Mat<f64>> {
    let q = w.ncols();
    let diag = vec![noise_var; q];
    let mut m_mat = Mat::<f64>::zeros(q, q);
    let mut ws = Workspace::new();
    syrk_plus_diag_into(m_mat.as_mut(), &diag, 1.0, w, &mut ws)?;
    let chol = CholeskySolver::factor(m_mat.as_ref())?;
    let xw = mat_mul(x_c, w)?; // n x q
    let sol = chol.solve_mat(xw.as_ref().transpose())?; // q x n
    Ok(sol.as_ref().transpose().to_owned_mat())
}

// ============================================================================
// 4. Sparse PCA (Zou–Hastie–Tibshirani 2006)
// ============================================================================

/// Sparse Principal Component Analysis via Zou–Hastie–Tibshirani (2006) alternating
/// L1-penalized regression (`so_optim::solve_elastic_net_cd`) and Procrustes orthogonal updates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparsePca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Number of sparse components $K$.
    pub n_components: usize,
    /// L1 sparsity penalty strength $\alpha \ge 0$.
    pub alpha: f64,
    /// Training feature means $\hat{\mu} \in \mathbb{R}^p$.
    pub mean: Vec<f64>,
    /// Unit-norm sparse loading vectors $V_K \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub components: Mat<f64>,
    /// Projected scores $T = X_c V_K \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// QR-decorrelated adjusted explained variance (Zou–Hastie–Tibshirani 2006, Section 3.4).
    pub adjusted_explained_variance: Vec<f64>,
    /// Fraction of total variance explained (adjusted) per component.
    pub explained_variance_ratio: Vec<f64>,
    /// Number of alternating iterations completed.
    pub iterations: usize,
    /// Whether the alternating tolerance was met before `max_iter`.
    pub converged: bool,
}

impl SparsePca {
    /// Fit Sparse PCA via alternating ElasticNet coordinate descent and SVD Procrustes updates
    /// using default outer convergence tolerance `1e-6`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_components: usize,
        alpha: f64,
        max_iter: usize,
    ) -> SoResult<Self> {
        Self::fit_with_tol(x, n_components, alpha, max_iter, 1e-6)
    }

    /// Fit Sparse PCA via alternating ElasticNet coordinate descent and SVD Procrustes updates
    /// with an explicit outer relative convergence tolerance `tol`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn fit_with_tol(
        x: MatRef<'_, f64>,
        n_components: usize,
        alpha: f64,
        max_iter: usize,
        tol: f64,
    ) -> SoResult<Self> {
        validate_data_mat("SparsePca::fit", x, 2, 1)?;
        validate_non_negative("SparsePca::alpha", alpha)?;
        validate_positive("SparsePca::tol", tol)?;
        let n = x.nrows();
        let p = x.ncols();
        let max_k = n.min(p);
        if n_components == 0 || n_components > max_k {
            return Err(SoError::InvalidInput(format!(
                "SparsePca::fit: n_components must be in 1..={max_k}, got {n_components}"
            )));
        }
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SparsePca::fit: max_iter must be at least 1".to_owned(),
            ));
        }

        let (x_c, mean, _) = center_and_scale("SparsePca::fit", x, false)?;
        let svd0 = SvdSolver::factor_thin(x_c.as_ref())?;
        let v0 = svd0.v();
        let mut a_mat = Mat::from_fn(p, n_components, |i, j| v0[(i, j)]);
        deterministic_sign_flip(&mut a_mat, None);

        let xtx = gram_xtx(x_c.as_ref())?;
        let mut b_mat = a_mat.clone();

        // ElasticNet formulation in solve_elastic_net_cd:
        // (1/(2n)) ||y - X beta||^2 + lambda * alpha_en * ||beta||_1 + 0.5 * lambda * (1 - alpha_en) * ||beta||_2^2
        let ridge = 1e-6_f64;
        let lambda_cd = alpha + ridge;
        let alpha_en = if lambda_cd > 0.0 {
            (alpha / lambda_cd).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cd_cfg = CoordinateDescentConfig {
            alpha: alpha_en,
            fit_intercept: false,
            non_negative: false,
            max_iter: 2_000,
            tol: (tol * 1e-2).clamp(1e-13, 1e-8),
            penalty_factors: None,
        };

        let mut converged = false;
        let mut iterations = 0usize;
        let mut y_k = vec![0.0_f64; n];
        let mut direction = vec![0.0; p];

        for iter in 0..max_iter {
            iterations = iter + 1;
            let b_prev = b_mat.clone();

            // Step 1: Update each column beta_k via L1+L2 coordinate descent on y_k = X_c a_k
            for k in 0..n_components {
                for (j, value) in direction.iter_mut().enumerate() {
                    *value = a_mat[(j, k)];
                }
                so_linalg::mat_vec_mul_into(x_c.as_ref(), &direction, &mut y_k)?;
                let en = solve_elastic_net_cd(x_c.as_ref(), &y_k, None, lambda_cd, &cd_cfg)?;
                for j in 0..p {
                    b_mat[(j, k)] = en.coef[j];
                }
            }

            // Step 2: Orthogonal Procrustes update for A = U V^T from SVD((X_c^T X_c) B)
            let xtx_b = mat_mul(xtx.as_ref(), b_mat.as_ref())?;
            if frobenius_norm(xtx_b.as_ref())? > 1e-14 {
                let svd_ab = SvdSolver::factor_thin(xtx_b.as_ref())?;
                a_mat = mat_mul_t(svd_ab.u(), svd_ab.v())?;
            }

            // Convergence check on normalized difference
            let prev_norm = frobenius_norm(b_prev.as_ref())?;
            let diff = mat_sub(b_prev.as_ref(), b_mat.as_ref())?;
            if frobenius_norm(diff.as_ref())? <= tol * prev_norm.max(1.0) {
                converged = true;
                break;
            }
        }

        // Normalize columns of B to unit L2 norm with deterministic sign convention
        let mut components = Mat::<f64>::zeros(p, n_components);
        for k in 0..n_components {
            let norm = frobenius_norm(b_mat.as_ref().col(k).map_err(so_linalg::map_error)?)?;
            if norm > 1e-14 {
                for i in 0..p {
                    components[(i, k)] = b_mat[(i, k)] / norm;
                }
            }
        }
        deterministic_sign_flip(&mut components, None);

        let scores = mat_mul(x_c.as_ref(), components.as_ref())?;

        // Zou-Hastie-Tibshirani QR-adjusted explained variance
        let denom = (n - 1) as f64;
        let fnorm = frobenius_norm(x_c.as_ref())?;
        let total_var = (fnorm * fnorm) / denom;
        let q_scores = so_linalg::ordered_q_columns(scores.as_ref(), 0..scores.ncols(), None)?;
        let r_scores = mat_mul(q_scores.as_ref().transpose(), scores.as_ref())?;
        let mut adjusted_explained_variance = vec![0.0_f64; n_components];
        let mut explained_variance_ratio = vec![0.0_f64; n_components];
        for k in 0..n_components {
            let r_kk = if k < r_scores.nrows() {
                r_scores[(k, k)]
            } else {
                0.0
            };
            let var_k = (r_kk * r_kk) / denom;
            adjusted_explained_variance[k] = var_k;
            explained_variance_ratio[k] = if total_var > 0.0 {
                var_k / total_var
            } else {
                0.0
            };
        }

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            alpha,
            mean,
            components,
            scores,
            adjusted_explained_variance,
            explained_variance_ratio,
            iterations,
            converged,
        })
    }

    /// Project new observations onto the sparse components.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "SparsePca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("SparsePca::transform", x)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features, |i, j| x[(i, j)] - self.mean[j]);
        mat_mul(xc.as_ref(), self.components.as_ref())
    }
}

// ============================================================================
// 5. Exploratory Factor Analysis (EFA: ML, PAF, MinRes + Rotations)
// ============================================================================

/// Extraction method for Exploratory Factor Analysis ([`FactorAnalysis`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorMethod {
    /// Jöreskog (1967) profiled Maximum Likelihood with Heywood-case guard.
    #[default]
    Ml,
    /// Principal Axis Factoring (iterative reduced correlation eigendecomposition).
    Paf,
    /// Harman–Jones Minimum Residual (profiled unweighted least squares on off-diagonals).
    MinRes,
}

/// Factor rotation criterion for [`FactorAnalysis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorRotation {
    /// No rotation (canonical extraction orientation).
    None,
    /// Kaiser-normalized orthogonal Varimax rotation.
    #[default]
    Varimax,
    /// Hendrickson–White oblique Promax rotation ($\kappa = 4$).
    Promax,
    /// Jennrich (2002) GPA oblique Direct Quartimin / Oblimin ($\gamma = 0$).
    Oblimin,
}

/// Factor score estimation method for [`FactorAnalysis::scores`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorScoreMethod {
    /// Thomson regression factor scores $Z R^{-1} \Lambda \Phi$.
    #[default]
    Regression,
    /// Bartlett GLS unbiased factor scores $Z \Psi^{-1} \Lambda (\Lambda^\top \Psi^{-1} \Lambda)^{-1}$.
    Bartlett,
}

/// Configuration for Exploratory Factor Analysis ([`FactorAnalysis::fit_with_config`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorAnalysisConfig {
    /// Number of latent factors $m \in [1, p - 1]$.
    pub n_factors: usize,
    /// Extraction algorithm (`Ml`, `Paf`, or `MinRes`).
    pub method: FactorMethod,
    /// Factor rotation criterion (`None`, `Varimax`, `Promax`, or `Oblimin`).
    pub rotation: FactorRotation,
    /// Maximum number of extraction iterations (`>= 1`, default `400`).
    pub max_iter: usize,
    /// Convergence tolerance for ML/MinRes projected gradient or PAF communality change (default `1e-8`).
    pub tol: f64,
}

impl FactorAnalysisConfig {
    /// Create a default configuration extracting `n_factors` via ML with Varimax rotation.
    #[must_use]
    pub fn new(n_factors: usize) -> Self {
        Self {
            n_factors,
            method: FactorMethod::Ml,
            rotation: FactorRotation::Varimax,
            max_iter: 400,
            tol: 1e-8,
        }
    }
}

impl Default for FactorAnalysisConfig {
    fn default() -> Self {
        Self::new(1)
    }
}

/// Exploratory Factor Analysis fit on the standardized correlation matrix $R$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorAnalysis {
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of manifest variables $p$.
    pub n_features: usize,
    /// Number of extracted factors $m$.
    pub n_factors: usize,
    /// Extraction algorithm used.
    pub method: FactorMethod,
    /// Rotation applied to the loadings.
    pub rotation: FactorRotation,
    /// Training column means.
    pub mean: Vec<f64>,
    /// Training column standard deviations (`ddof = 1`).
    pub std_dev: Vec<f64>,
    /// Sample correlation matrix $R \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub corr: Mat<f64>,
    /// Unrotated factor loading matrix $\Lambda_0 \in \mathbb{R}^{p \times m}$.
    #[serde(with = "serde_mat")]
    pub unrotated_loadings: Mat<f64>,
    /// Rotated pattern loading matrix $\Lambda \in \mathbb{R}^{p \times m}$.
    #[serde(with = "serde_mat")]
    pub loadings: Mat<f64>,
    /// Factor correlation matrix $\Phi \in \mathbb{R}^{m \times m}$ ($I_m$ for orthogonal rotations).
    #[serde(with = "serde_mat")]
    pub factor_corr: Mat<f64>,
    /// Communalities $h_i^2 = 1 - \psi_i \in [0, 1]$.
    pub communalities: Vec<f64>,
    /// Specific variances / uniquenesses $\psi_i \in [0.005, 1]$.
    pub uniquenesses: Vec<f64>,
    /// Sum of squared loadings per factor (diagonal of $\Phi \Lambda^\top \Lambda$ for oblique).
    pub ss_loadings: Vec<f64>,
    /// Proportion of total variance ($p$) accounted for by each factor.
    pub proportion_var: Vec<f64>,
    /// Terminal discrepancy objective ($F_{\text{ML}}$ or MinRes/PAF residual SS).
    pub objective: f64,
    /// Bartlett-corrected goodness-of-fit $\chi^2$ statistic (computed for ML when `df > 0`).
    pub chi2: Option<f64>,
    /// Degrees of freedom $\text{df} = \frac{1}{2}((p - m)^2 - p - m)$ (if $> 0$).
    pub df: Option<usize>,
    /// Goodness-of-fit $\chi^2$ p-value (when `chi2` and `df > 0` are available).
    pub p_value: Option<f64>,
    /// Whether the extraction solver converged.
    pub converged: bool,
    /// Number of optimization/PAF iterations performed.
    pub iterations: usize,
}

/// Jöreskog (1967) profiled ML discrepancy objective over uniquenesses $\psi \in [0.005, 1]^p$.
struct EfaMlObjective<'a> {
    corr: MatRef<'a, f64>,
    n_factors: usize,
}

impl EfaMlObjective<'_> {
    fn eval_scaled_eig(&self, psi: &[f64]) -> SoResult<(Vec<f64>, Mat<f64>)> {
        let p = self.corr.nrows();
        let mut inv_sqrt = vec![0.0_f64; p];
        for (i, (&pi, slot)) in psi.iter().zip(inv_sqrt.iter_mut()).enumerate() {
            if !pi.is_finite() || pi <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "EFA ML uniqueness psi[{i}] must be positive, got {pi}"
                )));
            }
            *slot = 1.0 / pi.sqrt();
        }
        let r_star = Mat::from_fn(p, p, |i, j| self.corr[(i, j)] * inv_sqrt[i] * inv_sqrt[j]);
        let eig = SymEigSolver::factor(r_star.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();
        // Reverse into descending order
        let mut desc_vals = vec![0.0_f64; p];
        let mut desc_vecs = Mat::<f64>::zeros(p, p);
        for k in 0..p {
            let src = p - 1 - k;
            desc_vals[k] = vals[src];
            for i in 0..p {
                desc_vecs[(i, k)] = vecs[(i, src)];
            }
        }
        Ok((desc_vals, desc_vecs))
    }
}

impl ScalarObjective for EfaMlObjective<'_> {
    fn value(&self, psi: &[f64]) -> SoResult<f64> {
        let (thetas, _) = self.eval_scaled_eig(psi)?;
        let mut f = 0.0_f64;
        for (j, &th) in thetas.iter().enumerate() {
            if th <= 0.0 {
                return Err(SoError::SingularMatrix(
                    "EFA ML encountered non-positive eigenvalue in scaled correlation matrix"
                        .to_owned(),
                ));
            }
            let th_tilde = if j < self.n_factors { th.max(1.0) } else { 1.0 };
            let ratio = th / th_tilde;
            f += ratio - ratio.ln() - 1.0;
        }
        Ok(f.max(0.0))
    }
}

impl DiffObjective for EfaMlObjective<'_> {
    fn value_and_grad(&self, psi: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let p = self.corr.nrows();
        let (thetas, omega) = self.eval_scaled_eig(psi)?;
        let mut f = 0.0_f64;
        grad.fill(0.0);

        for (j, &th) in thetas.iter().enumerate() {
            if th <= 0.0 {
                return Err(SoError::SingularMatrix(
                    "EFA ML encountered non-positive eigenvalue in scaled correlation matrix"
                        .to_owned(),
                ));
            }
            let th_tilde = if j < self.n_factors { th.max(1.0) } else { 1.0 };
            let ratio = th / th_tilde;
            f += ratio - ratio.ln() - 1.0;
            let coeff = (th_tilde - th) / (th_tilde * th_tilde);
            if coeff != 0.0 {
                for (i, g_slot) in grad.iter_mut().enumerate().take(p) {
                    let w = omega[(i, j)];
                    *g_slot += coeff * w * w;
                }
            }
        }
        for (g, &pi) in grad.iter_mut().zip(psi.iter()) {
            *g /= pi;
        }
        Ok(f.max(0.0))
    }
}

/// Profiled Minimum Residual (MinRes) objective over uniquenesses $\psi \in [0.005, 1]^p$.
struct EfaMinResObjective<'a> {
    corr: MatRef<'a, f64>,
    n_factors: usize,
}

impl EfaMinResObjective<'_> {
    fn eval_reduced_eig(&self, psi: &[f64]) -> SoResult<(Vec<f64>, Mat<f64>)> {
        let p = self.corr.nrows();
        let reduced = Mat::from_fn(p, p, |i, j| {
            if i == j {
                self.corr[(i, j)] - psi[i]
            } else {
                self.corr[(i, j)]
            }
        });
        let eig = SymEigSolver::factor(reduced.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();
        let mut desc_vals = vec![0.0_f64; p];
        let mut desc_vecs = Mat::<f64>::zeros(p, p);
        for k in 0..p {
            let src = p - 1 - k;
            desc_vals[k] = vals[src];
            for i in 0..p {
                desc_vecs[(i, k)] = vecs[(i, src)];
            }
        }
        Ok((desc_vals, desc_vecs))
    }
}

impl ScalarObjective for EfaMinResObjective<'_> {
    fn value(&self, psi: &[f64]) -> SoResult<f64> {
        let (vals, _) = self.eval_reduced_eig(psi)?;
        let mut loss = 0.0_f64;
        for (j, &lam) in vals.iter().enumerate() {
            if j >= self.n_factors || lam < 0.0 {
                loss += 0.5 * lam * lam;
            }
        }
        Ok(loss)
    }
}

impl DiffObjective for EfaMinResObjective<'_> {
    fn value_and_grad(&self, psi: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let p = self.corr.nrows();
        let (vals, vecs) = self.eval_reduced_eig(psi)?;
        let mut loss = 0.0_f64;
        grad.fill(0.0);
        for (j, &lam) in vals.iter().enumerate() {
            if j >= self.n_factors || lam < 0.0 {
                loss += 0.5 * lam * lam;
                for (i, g_slot) in grad.iter_mut().enumerate().take(p) {
                    let u = vecs[(i, j)];
                    *g_slot -= lam * u * u;
                }
            }
        }
        Ok(loss)
    }
}

impl FactorAnalysis {
    /// Fit Exploratory Factor Analysis on observation matrix `x` ($n \times p$) with default
    /// solver iteration limit and convergence tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n \le p$, [`SoError::InvalidInput`]
    /// if `n_factors == 0` or `n_factors >= p` or any column has zero variance,
    /// [`SoError::SingularMatrix`] if the sample correlation matrix is not SPD, or
    /// [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_factors: usize,
        method: FactorMethod,
        rotation: FactorRotation,
    ) -> SoResult<Self> {
        let cfg = FactorAnalysisConfig {
            n_factors,
            method,
            rotation,
            max_iter: if method == FactorMethod::Paf {
                300
            } else {
                400
            },
            tol: 1e-8,
        };
        Self::fit_with_config(x, &cfg)
    }

    /// Fit Exploratory Factor Analysis on observation matrix `x` ($n \times p$) honoring explicit
    /// extraction `max_iter` and `tol` from [`FactorAnalysisConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n \le p$, [`SoError::InvalidInput`]
    /// if `n_factors` is out of range, `max_iter == 0`, `tol <= 0`, or any column has zero variance,
    /// [`SoError::SingularMatrix`] if the sample correlation matrix is not SPD, or
    /// [`SoError::NonFiniteInput`] if `x` or `tol` contains non-finite values.
    pub fn fit_with_config(x: MatRef<'_, f64>, config: &FactorAnalysisConfig) -> SoResult<Self> {
        validate_data_mat("FactorAnalysis::fit", x, 3, 2)?;
        let n = x.nrows();
        let p = x.ncols();
        let n_factors = config.n_factors;
        let method = config.method;
        let rotation = config.rotation;
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "FactorAnalysis::fit (need n > p)".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        if n_factors == 0 || n_factors >= p {
            return Err(SoError::InvalidInput(format!(
                "FactorAnalysis::fit: n_factors must be in 1..={}, got {n_factors}",
                p - 1
            )));
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FactorAnalysis::fit_with_config: max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("FactorAnalysisConfig::tol", config.tol)?;

        let (_, mean, std_dev) = center_and_scale("FactorAnalysis::fit", x, true)?;
        let corr = corr_matrix(x)?;
        let chol_r = CholeskySolver::factor(corr.as_ref())?;
        let r_inv = chol_r.inverse()?;

        // SMC initial uniquenesses: psi_i = max(0.005, 1 / (R^{-1})_{ii})
        let heywood_lo = 0.005_f64;
        let psi_init: Vec<f64> = (0..p)
            .map(|i| {
                let d = r_inv[(i, i)];
                if d.is_finite() && d > 1.0 {
                    (1.0 / d).clamp(heywood_lo, 0.995)
                } else {
                    0.5
                }
            })
            .collect();

        let (unrotated_raw, uniquenesses, objective, converged, iterations) = match method {
            FactorMethod::Ml => extract_efa_ml(
                corr.as_ref(),
                n_factors,
                &psi_init,
                heywood_lo,
                config.max_iter,
                config.tol,
            )?,
            FactorMethod::Paf => extract_efa_paf(
                corr.as_ref(),
                n_factors,
                &psi_init,
                heywood_lo,
                config.max_iter,
                config.tol,
            )?,
            FactorMethod::MinRes => extract_efa_minres(
                corr.as_ref(),
                n_factors,
                &psi_init,
                heywood_lo,
                config.max_iter,
                config.tol,
            )?,
        };

        let mut unrotated_loadings = unrotated_raw;
        deterministic_sign_flip(&mut unrotated_loadings, None);

        let (mut loadings, mut factor_corr) = if n_factors == 1 {
            (unrotated_loadings.clone(), Mat::<f64>::identity(1, 1))
        } else {
            match rotation {
                FactorRotation::None => (
                    unrotated_loadings.clone(),
                    Mat::<f64>::identity(n_factors, n_factors),
                ),
                FactorRotation::Varimax => (
                    varimax_rotate(unrotated_loadings.as_ref())?,
                    Mat::<f64>::identity(n_factors, n_factors),
                ),
                FactorRotation::Promax => promax_rotate(unrotated_loadings.as_ref(), 4.0)?,
                FactorRotation::Oblimin => oblimin_quartimin_rotate(unrotated_loadings.as_ref())?,
            }
        };

        // Order factors by descending variance accounted for, preserving L Phi L^T invariance
        order_and_orient_factors(&mut loadings, &mut factor_corr)?;

        let communalities: Vec<f64> = uniquenesses
            .iter()
            .map(|&u| (1.0 - u).clamp(0.0, 1.0))
            .collect();

        // Variance explained per factor: diagonal of (L^T L) * Phi (for orthogonal Phi = I, sum of squares)
        let ltl = gram_xtx(loadings.as_ref())?;
        let ltl_phi = mat_mul(ltl.as_ref(), factor_corr.as_ref())?;
        let ss_loadings: Vec<f64> = (0..n_factors).map(|k| ltl_phi[(k, k)].max(0.0)).collect();
        let proportion_var: Vec<f64> = ss_loadings.iter().map(|&s| s / (p as f64)).collect();

        // Bartlett-corrected chi-square goodness of fit (exact for ML when df > 0)
        let df_signed =
            ((p as isize - n_factors as isize).pow(2) - p as isize - n_factors as isize) / 2;
        let (df, chi2, p_value) = if df_signed > 0 {
            let df_u = df_signed as usize;
            if method == FactorMethod::Ml {
                let bartlett = (n as f64)
                    - 1.0
                    - (2.0 * (p as f64) + 5.0) / 6.0
                    - 2.0 * (n_factors as f64) / 3.0;
                let stat = (bartlett.max(1.0) * objective).max(0.0);
                let pval = ChiSquared::new(df_u as f64)?.sf(stat);
                (Some(df_u), Some(stat), Some(pval))
            } else {
                (Some(df_u), None, None)
            }
        } else {
            (None, None, None)
        };

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_factors,
            method,
            rotation,
            mean,
            std_dev,
            corr,
            unrotated_loadings,
            loadings,
            factor_corr,
            communalities,
            uniquenesses,
            ss_loadings,
            proportion_var,
            objective,
            chi2,
            df,
            p_value,
            converged,
            iterations,
        })
    }

    /// Estimate factor scores for observations `x` using Regression (Thomson) or Bartlett (GLS) weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn scores(
        &self,
        x: MatRef<'_, f64>,
        score_method: FactorScoreMethod,
    ) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "FactorAnalysis::scores columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("FactorAnalysis::scores", x)?;
        let z = Mat::from_fn(x.nrows(), self.n_features, |i, j| {
            (x[(i, j)] - self.mean[j]) / self.std_dev[j]
        });

        let weights = match score_method {
            FactorScoreMethod::Regression => {
                // W = R^{-1} L Phi
                let chol_r = CholeskySolver::factor(self.corr.as_ref())?;
                let l_phi = mat_mul(self.loadings.as_ref(), self.factor_corr.as_ref())?;
                chol_r.solve_mat(l_phi.as_ref())?
            }
            FactorScoreMethod::Bartlett => {
                // W = Psi^{-1} L (L^T Psi^{-1} L)^{-1}
                let p = self.n_features;
                let m = self.n_factors;
                let psi_inv_l =
                    Mat::from_fn(p, m, |i, j| self.loadings[(i, j)] / self.uniquenesses[i]);
                let gram = mat_mul(self.loadings.as_ref().transpose(), psi_inv_l.as_ref())?;
                let gram_inv = invert_symmetric_safe(gram.as_ref())?;
                mat_mul(psi_inv_l.as_ref(), gram_inv.as_ref())?
            }
        };

        mat_mul(z.as_ref(), weights.as_ref())
    }
}

type EfaExtractOutput = (Mat<f64>, Vec<f64>, f64, bool, usize);

fn extract_efa_ml(
    corr: MatRef<'_, f64>,
    n_factors: usize,
    psi_init: &[f64],
    heywood_lo: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<EfaExtractOutput> {
    let p = corr.nrows();
    let obj = EfaMlObjective { corr, n_factors };
    let bounds = Bounds::uniform(p, Some(heywood_lo), Some(1.0))?;
    let cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: (tol * 1e-5).clamp(1e-15, tol),
            x_tol: (tol * 1e-4).clamp(1e-15, tol),
        },
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs_b(&obj, psi_init, &bounds, &cfg)?;
    let psi = res.x;
    let (thetas, omega) = obj.eval_scaled_eig(&psi)?;
    let loadings = Mat::from_fn(p, n_factors, |i, j| {
        psi[i].sqrt() * omega[(i, j)] * (thetas[j] - 1.0).max(0.0).sqrt()
    });
    Ok((loadings, psi, res.value, res.converged, res.iterations))
}

fn extract_efa_paf(
    corr: MatRef<'_, f64>,
    n_factors: usize,
    psi_init: &[f64],
    heywood_lo: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<EfaExtractOutput> {
    let p = corr.nrows();
    let mut h2: Vec<f64> = psi_init
        .iter()
        .map(|&u| (1.0 - u).clamp(0.0, 1.0 - heywood_lo))
        .collect();
    let mut loadings = Mat::<f64>::zeros(p, n_factors);
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..max_iter {
        iterations = iter + 1;
        let reduced = Mat::from_fn(p, p, |i, j| if i == j { h2[i] } else { corr[(i, j)] });
        let eig = SymEigSolver::factor(reduced.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();

        for k in 0..n_factors {
            let src = p - 1 - k;
            let s = vals[src].max(0.0).sqrt();
            for i in 0..p {
                loadings[(i, k)] = vecs[(i, src)] * s;
            }
        }

        let mut max_diff = 0.0_f64;
        for (i, slot) in h2.iter_mut().enumerate() {
            let rows = loadings.as_ref().transpose();
            let new_h2 = so_linalg::column_dot(rows, i, rows, i)?;
            let clamped = new_h2.clamp(0.0, 1.0 - heywood_lo);
            max_diff = max_diff.max((clamped - *slot).abs());
            *slot = clamped;
        }
        if max_diff < tol {
            converged = true;
            break;
        }
    }

    let psi: Vec<f64> = h2
        .iter()
        .map(|&c| (1.0 - c).clamp(heywood_lo, 1.0))
        .collect();
    let repro = mat_mul_t(loadings.as_ref(), loadings.as_ref())?;
    let mut off_ss = 0.0_f64;
    for j in 0..p {
        for i in (j + 1)..p {
            let d = corr[(i, j)] - repro[(i, j)];
            off_ss += d * d;
        }
    }
    Ok((loadings, psi, off_ss, converged, iterations))
}

fn extract_efa_minres(
    corr: MatRef<'_, f64>,
    n_factors: usize,
    psi_init: &[f64],
    heywood_lo: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<EfaExtractOutput> {
    let p = corr.nrows();
    let obj = EfaMinResObjective { corr, n_factors };
    let bounds = Bounds::uniform(p, Some(heywood_lo), Some(1.0))?;
    let cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: (tol * 1e-5).clamp(1e-15, tol),
            x_tol: (tol * 1e-4).clamp(1e-15, tol),
        },
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs_b(&obj, psi_init, &bounds, &cfg)?;
    let psi = res.x;
    let (vals, vecs) = obj.eval_reduced_eig(&psi)?;
    let loadings = Mat::from_fn(p, n_factors, |i, j| vecs[(i, j)] * vals[j].max(0.0).sqrt());
    Ok((loadings, psi, res.value, res.converged, res.iterations))
}

/// Kaiser-normalized orthogonal Varimax rotation via SVD Procrustes iterations.
fn varimax_rotate(loadings: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let p = loadings.nrows();
    let m = loadings.ncols();
    let mut row_norms = vec![1.0_f64; p];
    for (i, slot) in row_norms.iter_mut().enumerate() {
        let nrm = frobenius_norm(loadings.row(i).map_err(so_linalg::map_error)?)?;
        *slot = if nrm > 1e-12 { nrm } else { 1.0 };
    }

    let a = Mat::from_fn(p, m, |i, j| loadings[(i, j)] / row_norms[i]);
    let mut rot = Mat::<f64>::identity(m, m);
    let mut d_prev = 0.0_f64;

    for _ in 0..500 {
        let b = mat_mul(a.as_ref(), rot.as_ref())?;
        let mut col_mean_sq = vec![0.0_f64; m];
        for (k, slot) in col_mean_sq.iter_mut().enumerate() {
            let acc = so_linalg::column_dot(b.as_ref(), k, b.as_ref(), k)?;
            *slot = acc / (p as f64);
        }
        let g = Mat::from_fn(p, m, |i, k| {
            let v = b[(i, k)];
            v * (v * v - col_mean_sq[k])
        });
        let at_g = mat_mul(a.as_ref().transpose(), g.as_ref())?;
        let Ok(svd) = SvdSolver::factor_thin(at_g.as_ref()) else {
            break;
        };
        rot = mat_mul_t(svd.u(), svd.v())?;
        let d: f64 = svd.singular_values().iter().sum();
        if (d - d_prev).abs() <= 1e-10 * d.max(1.0) {
            break;
        }
        d_prev = d;
    }

    let rotated_norm = mat_mul(a.as_ref(), rot.as_ref())?;
    Ok(Mat::from_fn(p, m, |i, j| {
        rotated_norm[(i, j)] * row_norms[i]
    }))
}

/// Hendrickson–White oblique Promax rotation matching R `stats::promax`.
fn promax_rotate(loadings: MatRef<'_, f64>, power: f64) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let b = varimax_rotate(loadings)?;
    let p = b.nrows();
    let m = b.ncols();

    // Target Q_{ij} = |B_{ij}|^{power - 1} * B_{ij}
    let q = Mat::from_fn(p, m, |i, j| {
        let v = b[(i, j)];
        v * v.abs().powf(power - 1.0)
    });

    // Procrustes regression U = (B^T B)^{-1} B^T Q
    let btb = gram_xtx(b.as_ref())?;
    let btq = mat_mul(b.as_ref().transpose(), q.as_ref())?;
    let btb_inv = invert_symmetric_safe(btb.as_ref())?;
    let u0 = mat_mul(btb_inv.as_ref(), btq.as_ref())?;

    // Normalize columns of U so Phi = (U^T U)^{-1} has unit diagonal
    let utu = gram_xtx(u0.as_ref())?;
    let utu_inv = invert_symmetric_safe(utu.as_ref())?;
    let d_diag: Vec<f64> = (0..m).map(|k| utu_inv[(k, k)].max(1e-12).sqrt()).collect();

    let u = Mat::from_fn(m, m, |i, j| u0[(i, j)] * d_diag[j]);
    let pattern = mat_mul(b.as_ref(), u.as_ref())?;
    let mut phi = Mat::from_fn(m, m, |i, j| {
        if i == j {
            1.0
        } else {
            (utu_inv[(i, j)] / (d_diag[i] * d_diag[j])).clamp(-0.999_999, 0.999_999)
        }
    });
    symmetrize(&mut phi)?;
    Ok((pattern, phi))
}

/// Jennrich (2002) Gradient Projection Algorithm for oblique Direct Quartimin / Oblimin ($\gamma = 0$).
fn oblimin_quartimin_rotate(loadings: MatRef<'_, f64>) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let p = loadings.nrows();
    let m = loadings.ncols();

    let eval_quartimin = |t_mat: MatRef<'_, f64>| -> SoResult<(f64, Mat<f64>, Mat<f64>)> {
        let lu = LuSolver::factor(t_mat)?;
        let t_inv = lu.inverse()?;
        let l = mat_mul_t(loadings, t_inv.as_ref())?; // L = A (T^{-1})^T
        let l2 = Mat::from_fn(p, m, |i, j| l[(i, j)] * l[(i, j)]);
        // (L^2) N where N = 1 1^T - I_m => row_sum(L^2) - L^2_{ik}
        let mut row_sums = vec![0.0_f64; p];
        for (i, slot) in row_sums.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for k in 0..m {
                s += l2[(i, k)];
            }
            *slot = s;
        }
        let mut obj = 0.0_f64;
        let g_l = Mat::from_fn(p, m, |i, k| {
            let other = row_sums[i] - l2[(i, k)];
            obj += 0.25 * l2[(i, k)] * other;
            l[(i, k)] * other
        });
        // G_T = -(L^T G_L T^{-1})^T
        let lt_gl = mat_mul(l.as_ref().transpose(), g_l.as_ref())?;
        let prod = mat_mul(lt_gl.as_ref(), t_inv.as_ref())?;
        let g_t = Mat::from_fn(m, m, |i, j| -prod[(j, i)]);
        Ok((obj, g_t, l))
    };

    let mut t_mat = Mat::<f64>::identity(m, m);
    let (mut f_val, mut g_t, mut l_cur) = eval_quartimin(t_mat.as_ref())?;
    let mut step = 1.0_f64;

    for _ in 0..500 {
        // Tangent-space projection onto oblique manifold (unit-norm columns of T)
        let mut proj = Mat::<f64>::zeros(m, m);
        for j in 0..m {
            let dot_tg = so_linalg::column_dot(t_mat.as_ref(), j, g_t.as_ref(), j)?;
            for i in 0..m {
                proj[(i, j)] = g_t[(i, j)] - dot_tg * t_mat[(i, j)];
            }
        }
        let grad_norm = frobenius_norm(proj.as_ref())?;
        if grad_norm < 1e-7 {
            break;
        }
        let grad_sq = grad_norm * grad_norm;

        let mut alpha = (2.0 * step).min(1.0);
        let mut accepted = false;
        for _ in 0..30 {
            let mut t_try = t_mat.clone();
            mat_axpy_in_place(-alpha, proj.as_ref(), t_try.as_mut())?;
            for j in 0..m {
                let nrm = frobenius_norm(t_try.as_ref().col(j).map_err(map_error)?)?.max(1e-12);
                for i in 0..m {
                    t_try[(i, j)] /= nrm;
                }
            }
            if let Ok((f_try, g_try, l_try)) = eval_quartimin(t_try.as_ref())
                && f_try <= f_val - 1e-4 * alpha * grad_sq
            {
                t_mat = t_try;
                f_val = f_try;
                g_t = g_try;
                l_cur = l_try;
                step = alpha;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let mut phi = gram_xtx(t_mat.as_ref())?;
    for i in 0..m {
        phi[(i, i)] = 1.0;
    }
    symmetrize(&mut phi)?;
    Ok((l_cur, phi))
}

/// Sort factors by descending sum of squared loadings and enforce deterministic column signs,
/// transforming both `loadings` and `factor_corr` consistently so $\Lambda \Phi \Lambda^\top$ is invariant.
fn order_and_orient_factors(loadings: &mut Mat<f64>, factor_corr: &mut Mat<f64>) -> SoResult<()> {
    let p = loadings.nrows();
    let m = loadings.ncols();

    let mut order: Vec<usize> = (0..m).collect();
    let ss: Vec<f64> = (0..m)
        .map(|k| so_linalg::column_dot(loadings.as_ref(), k, loadings.as_ref(), k))
        .collect::<SoResult<_>>()?;
    order.sort_by(|&a, &b| ss[b].total_cmp(&ss[a]).then_with(|| a.cmp(&b)));

    let mut l_sorted = Mat::from_fn(p, m, |i, j| loadings[(i, order[j])]);
    let mut phi_sorted = Mat::from_fn(m, m, |i, j| factor_corr[(order[i], order[j])]);

    let mut signs = vec![1.0_f64; m];
    for (k, slot) in signs.iter_mut().enumerate() {
        let mut max_abs = 0.0_f64;
        let mut s = 1.0_f64;
        for i in 0..p {
            let v = l_sorted[(i, k)];
            if v.abs() > max_abs {
                max_abs = v.abs();
                s = if v < 0.0 { -1.0 } else { 1.0 };
            }
        }
        *slot = s;
        if s < 0.0 {
            for i in 0..p {
                l_sorted[(i, k)] = -l_sorted[(i, k)];
            }
        }
    }
    for j in 0..m {
        for i in 0..m {
            phi_sorted[(i, j)] *= signs[i] * signs[j];
        }
    }
    symmetrize(&mut phi_sorted)?;
    *loadings = l_sorted;
    *factor_corr = phi_sorted;
    Ok(())
}

// ============================================================================
// 6. Regularized Canonical Correlation Analysis (CCA)
// ============================================================================

/// Sequential Wilks' $\Lambda$ Rao $F$-test for canonical dimensions $k \dots m$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalTest {
    /// Zero-based starting canonical dimension $k$.
    pub dimension: usize,
    /// Canonical correlation $r_k \in [0, 1]$ for this dimension.
    pub correlation: f64,
    /// Sequential Wilks' $\Lambda_k = \prod_{j=k}^{m-1} (1 - r_j^2)$.
    pub wilks_lambda: f64,
    /// Rao's approximate $F$ statistic.
    pub f_stat: f64,
    /// Numerator degrees of freedom.
    pub df1: f64,
    /// Denominator degrees of freedom.
    pub df2: f64,
    /// Upper-tail $F$-distribution p-value.
    pub p_value: f64,
}

/// Canonical Correlation Analysis & Regularized CCA via whitened SVD with Wilks' $\Lambda$ Rao $F$-tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cca {
    /// Number of paired observations $n$.
    pub n_obs: usize,
    /// Number of variables $p_x$ in block $X$.
    pub n_features_x: usize,
    /// Number of variables $p_y$ in block $Y$.
    pub n_features_y: usize,
    /// Number of retained canonical components $K$.
    pub n_components: usize,
    /// Ridge regularization added to $S_{xx}$.
    pub reg_x: f64,
    /// Ridge regularization added to $S_{yy}$.
    pub reg_y: f64,
    /// Training means of $X$.
    pub x_mean: Vec<f64>,
    /// Training means of $Y$.
    pub y_mean: Vec<f64>,
    /// Retained canonical correlations $r_1 \ge \dots \ge r_K \ge 0$.
    pub correlations: Vec<f64>,
    /// Full vector of canonical correlations across all $m = \min(p_x, p_y)$ dimensions.
    pub all_correlations: Vec<f64>,
    /// Canonical weight matrix $A \in \mathbb{R}^{p_x \times K}$ satisfying $A^\top S_{xx} A = I_K$.
    #[serde(with = "serde_mat")]
    pub x_weights: Mat<f64>,
    /// Canonical weight matrix $B \in \mathbb{R}^{p_y \times K}$ satisfying $B^\top S_{yy} B = I_K$.
    #[serde(with = "serde_mat")]
    pub y_weights: Mat<f64>,
    /// Canonical variates $U = X_c A \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub x_scores: Mat<f64>,
    /// Canonical variates $V = Y_c B \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub y_scores: Mat<f64>,
    /// Sequential Wilks' $\Lambda$ Rao $F$-tests for $H_0: \rho_k = \dots = \rho_m = 0$.
    pub wilks_tests: Vec<CanonicalTest>,
}

impl Cca {
    /// Fit Canonical Correlation Analysis (or Regularized CCA when `reg_x > 0` or `reg_y > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != y.nrows()`,
    /// [`SoError::InsufficientObservations`] if $n < 3$, [`SoError::InvalidInput`] on
    /// invalid `n_components` or negative regularization, [`SoError::SingularMatrix`] if
    /// $S_{xx} + \text{reg}_x I$ or $S_{yy} + \text{reg}_y I$ is not SPD, or
    /// [`SoError::NonFiniteInput`] on non-finite values.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: MatRef<'_, f64>,
        n_components: usize,
        reg_x: f64,
        reg_y: f64,
    ) -> SoResult<Self> {
        validate_data_mat("Cca::fit x", x, 3, 1)?;
        validate_data_mat("Cca::fit y", y, 3, 1)?;
        if x.nrows() != y.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "Cca::fit row counts".to_owned(),
                expected: x.nrows(),
                actual: y.nrows(),
            });
        }
        validate_non_negative("Cca::reg_x", reg_x)?;
        validate_non_negative("Cca::reg_y", reg_y)?;

        let n = x.nrows();
        let px = x.ncols();
        let py = y.ncols();
        let m = px.min(py);
        if n_components == 0 || n_components > m {
            return Err(SoError::InvalidInput(format!(
                "Cca::fit: n_components must be in 1..={m}, got {n_components}"
            )));
        }

        let (x_c, x_mean, _) = center_and_scale("Cca::fit x", x, false)?;
        let (y_c, y_mean, _) = center_and_scale("Cca::fit y", y, false)?;
        if reg_x == 0.0 && (n - 1 < px || crate::utils::equilibrated_col_rank(x_c.as_ref())? < px) {
            return Err(SoError::SingularMatrix(format!(
                "Cca::fit: centered X is rank-deficient with reg_x = 0 (n - 1 = {}, px = {px})",
                n - 1
            )));
        }
        if reg_y == 0.0 && (n - 1 < py || crate::utils::equilibrated_col_rank(y_c.as_ref())? < py) {
            return Err(SoError::SingularMatrix(format!(
                "Cca::fit: centered Y is rank-deficient with reg_y = 0 (n - 1 = {}, py = {py})",
                n - 1
            )));
        }
        let inv_df = 1.0 / ((n - 1) as f64);

        let mut s_xx = gram_xtx(x_c.as_ref())?;
        let mut s_yy = gram_xtx(y_c.as_ref())?;
        let mut s_xy = mat_mul(x_c.as_ref().transpose(), y_c.as_ref())?;
        mat_scal_in_place(inv_df, s_xx.as_mut())?;
        for j in 0..px {
            s_xx[(j, j)] += reg_x;
        }
        mat_scal_in_place(inv_df, s_yy.as_mut())?;
        for j in 0..py {
            s_yy[(j, j)] += reg_y;
        }
        mat_scal_in_place(inv_df, s_xy.as_mut())?;

        let chol_x = CholeskySolver::factor(s_xx.as_ref())?;
        let chol_y = CholeskySolver::factor(s_yy.as_ref())?;

        // Whitened cross-covariance K = L_x^{-1} S_{xy} L_y^{-T}
        let lx_inv_sxy = chol_x.solve_lower_mat(s_xy.as_ref())?; // px x py
        let k_t = chol_y.solve_lower_mat(lx_inv_sxy.as_ref().transpose())?; // py x px

        let svd = SvdSolver::factor_thin(k_t.as_ref().transpose())?;
        let all_correlations: Vec<f64> = svd
            .singular_values()
            .iter()
            .map(|&s| s.clamp(0.0, 1.0))
            .collect();
        let correlations = all_correlations[..n_components].to_vec();

        let u_k = Mat::from_fn(px, n_components, |i, j| svd.u()[(i, j)]);
        let v_k = Mat::from_fn(py, n_components, |i, j| svd.v()[(i, j)]);

        // Canonical weights: L_x^T A = U_k, L_y^T B = V_k
        let mut x_weights = chol_x.solve_upper_t_mat(u_k.as_ref())?;
        let mut y_weights = chol_y.solve_upper_t_mat(v_k.as_ref())?;
        deterministic_sign_flip(&mut x_weights, Some(&mut y_weights));

        let x_scores = mat_mul(x_c.as_ref(), x_weights.as_ref())?;
        let y_scores = mat_mul(y_c.as_ref(), y_weights.as_ref())?;

        // Sequential Wilks' Lambda Rao F-tests (matching R CCP::p.asym / SAS PROC CANCORR)
        let mut wilks_tests = Vec::with_capacity(m);
        let w_base = (n as f64) - 1.0 - 0.5 * ((px + py + 1) as f64);
        for k in 0..m {
            let mut lambda = 1.0_f64;
            for &r in &all_correlations[k..m] {
                lambda *= (1.0 - r * r).max(0.0);
            }
            let p_k = (px - k) as f64;
            let q_k = (py - k) as f64;
            let df1 = p_k * q_k;
            let s_denom = p_k * p_k + q_k * q_k - 5.0;
            let s = if s_denom > 0.0 {
                ((p_k * p_k * q_k * q_k - 4.0) / s_denom).sqrt()
            } else {
                1.0
            };
            let df2 = w_base * s - 0.5 * df1 + 1.0;
            let (f_stat, df2_out, p_value) = if df2 > 0.0 {
                if lambda <= 1e-300 {
                    (f64::INFINITY, df2, 0.0)
                } else {
                    let lam_root = lambda.powf(1.0 / s);
                    let f_val = ((1.0 - lam_root) / lam_root) * (df2 / df1);
                    let pval = FisherF::new(df1, df2)?.sf(f_val.max(0.0));
                    (f_val.max(0.0), df2, pval)
                }
            } else if lambda <= 1e-300 {
                (f64::INFINITY, 0.0, 0.0)
            } else {
                // Small-n regularized fallback: Bartlett asymptotic chi-squared test (no NaN)
                let bartlett = (-w_base.max(1.0) * lambda.ln()).max(0.0);
                let pval = ChiSquared::new(df1)?.sf(bartlett).clamp(0.0, 1.0);
                (bartlett, 0.0, pval)
            };
            wilks_tests.push(CanonicalTest {
                dimension: k,
                correlation: all_correlations[k],
                wilks_lambda: lambda,
                f_stat,
                df1,
                df2: df2_out,
                p_value,
            });
        }

        Ok(Self {
            n_obs: n,
            n_features_x: px,
            n_features_y: py,
            n_components,
            reg_x,
            reg_y,
            x_mean,
            y_mean,
            correlations,
            all_correlations,
            x_weights,
            y_weights,
            x_scores,
            y_scores,
            wilks_tests,
        })
    }

    /// Transform paired new observations `(x, y)` into canonical variate scores `(U, V)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(
        &self,
        x: MatRef<'_, f64>,
        y: MatRef<'_, f64>,
    ) -> SoResult<(Mat<f64>, Mat<f64>)> {
        if x.nrows() != y.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "Cca::transform rows".to_owned(),
                expected: x.nrows(),
                actual: y.nrows(),
            });
        }
        if x.ncols() != self.n_features_x {
            return Err(SoError::DimensionMismatch {
                context: "Cca::transform x columns".to_owned(),
                expected: self.n_features_x,
                actual: x.ncols(),
            });
        }
        if y.ncols() != self.n_features_y {
            return Err(SoError::DimensionMismatch {
                context: "Cca::transform y columns".to_owned(),
                expected: self.n_features_y,
                actual: y.ncols(),
            });
        }
        validate_finite_mat("Cca::transform x", x)?;
        validate_finite_mat("Cca::transform y", y)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features_x, |i, j| {
            x[(i, j)] - self.x_mean[j]
        });
        let yc = Mat::from_fn(y.nrows(), self.n_features_y, |i, j| {
            y[(i, j)] - self.y_mean[j]
        });
        Ok((
            mat_mul(xc.as_ref(), self.x_weights.as_ref())?,
            mat_mul(yc.as_ref(), self.y_weights.as_ref())?,
        ))
    }
}

// ============================================================================
// Internal RandomizedPca Kernels (Layout-Aware, Deterministic 1T == 4T)
// ============================================================================

/// Fixed row-chunk size matching LinearSpan's `KC = 256` BLIS depth panel for L2 cache
/// residency, balanced 4-thread scheduling, and 0-ULP `1T == 4T` determinism.
const RPCA_CHUNK_ROWS: usize = 256;

/// Exact binary64 powers of two `(2^-150, 2^150)` inside which Gram products and
/// sum-of-squares reductions never overflow or hit subnormal underflow.
const RPCA_SAFE_SCALE_LO: f64 = f64::from_bits(((1023 - 150) as u64) << 52);
const RPCA_SAFE_SCALE_HI: f64 = f64::from_bits(((1023 + 150) as u64) << 52);

#[inline]
fn rpca_should_parallelize(allow_parallel: bool, work: usize, threshold: usize) -> bool {
    if !allow_parallel || work < threshold || rayon::current_thread_index().is_some() {
        return false;
    }
    match so_linalg::get_global_parallelism() {
        Par::Seq | Par::Threads(0 | 1) => false,
        Par::Auto => rayon::current_num_threads() > 1,
        Par::Threads(_) => true,
    }
}

fn zero_rpca_result(
    n: usize,
    p: usize,
    n_components: usize,
    mean: Vec<f64>,
) -> SoResult<RandomizedPca> {
    let scores = Mat::from_row_major_vec(
        vec![0.0_f64; n.saturating_mul(n_components)],
        n,
        n_components,
    )
    .map_err(map_error)?;
    Ok(RandomizedPca {
        n_obs: n,
        n_features: p,
        n_components,
        mean,
        singular_values: vec![0.0_f64; n_components],
        explained_variance: vec![0.0_f64; n_components],
        explained_variance_ratio: vec![0.0_f64; n_components],
        total_variance: 0.0,
        components: Mat::identity(p, n_components),
        scores,
        loadings: Mat::zeros(p, n_components),
    })
}

fn rpca_scale_mat_pow2_in_place(m: &mut Mat<f64>, exp: i32) {
    if exp == 0 || m.is_empty() {
        return;
    }
    if let Some(flat) = m.try_as_row_major_slice_mut() {
        for v in flat {
            *v = scale_by_pow2_exp(*v, exp);
        }
        return;
    }
    if let Some(flat) = m.try_as_col_major_slice_mut() {
        for v in flat {
            *v = scale_by_pow2_exp(*v, exp);
        }
        return;
    }
    let nrows = m.nrows();
    let ncols = m.ncols();
    for j in 0..ncols {
        for i in 0..nrows {
            m[(i, j)] = scale_by_pow2_exp(m[(i, j)], exp);
        }
    }
}

/// Pass 1: fused layout-aware scan accumulating per-column sums and global `max_abs`
/// in fixed `RPCA_CHUNK_ROWS` blocks for 0-ULP `1T == 4T` determinism.
fn rpca_pass1(x: MatRef<'_, f64>, allow_parallel: bool) -> SoResult<(Vec<f64>, f64)> {
    let n = x.nrows();
    let p = x.ncols();
    let num_chunks = n.div_ceil(RPCA_CHUNK_ROWS);
    let work = n.saturating_mul(p);

    let scan_chunk = |c: usize| -> SoResult<(Vec<f64>, f64)> {
        let r0 = c * RPCA_CHUNK_ROWS;
        let len = RPCA_CHUNK_ROWS.min(n - r0);
        let sub = x.subrows(r0, len).map_err(map_error)?;
        let mut sums = vec![0.0_f64; p];
        let mut max_abs = 0.0_f64;
        if let Some((data, row_stride)) = sub.try_strided_row_major() {
            let mut col_max = vec![0.0_f64; p];
            for i in 0..len {
                let row = &data[i * row_stride..i * row_stride + p];
                for j in 0..p {
                    let v = row[j];
                    sums[j] += v;
                    let av = v.abs();
                    if av > col_max[j] {
                        col_max[j] = av;
                    }
                }
            }
            for &cm in &col_max {
                if cm > max_abs {
                    max_abs = cm;
                }
            }
        } else if let Some((data, col_stride)) = sub.try_strided_col_major() {
            for (j, sum_slot) in sums.iter_mut().enumerate() {
                let col = &data[j * col_stride..j * col_stride + len];
                let (chunks, rem) = col.as_chunks::<4>();
                let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                let (mut m0, mut m1, mut m2, mut m3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for &[v0, v1, v2, v3] in chunks {
                    s0 += v0;
                    s1 += v1;
                    s2 += v2;
                    s3 += v3;
                    let a0 = v0.abs();
                    let a1 = v1.abs();
                    let a2 = v2.abs();
                    let a3 = v3.abs();
                    if a0 > m0 {
                        m0 = a0;
                    }
                    if a1 > m1 {
                        m1 = a1;
                    }
                    if a2 > m2 {
                        m2 = a2;
                    }
                    if a3 > m3 {
                        m3 = a3;
                    }
                }
                let mut s_rem = 0.0_f64;
                let mut m_rem = m0.max(m1).max(m2.max(m3));
                for &v in rem {
                    s_rem += v;
                    let av = v.abs();
                    if av > m_rem {
                        m_rem = av;
                    }
                }
                *sum_slot = ((s0 + s1) + (s2 + s3)) + s_rem;
                if m_rem > max_abs {
                    max_abs = m_rem;
                }
            }
        } else {
            for (j, sum_slot) in sums.iter_mut().enumerate() {
                let mut s = 0.0_f64;
                for i in 0..len {
                    let v = sub[(i, j)];
                    s += v;
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                *sum_slot = s;
            }
        }
        Ok((sums, max_abs))
    };

    let partials: Vec<(Vec<f64>, f64)> =
        if num_chunks > 1 && rpca_should_parallelize(allow_parallel, work, 32_768) {
            (0..num_chunks)
                .into_par_iter()
                .map(scan_chunk)
                .collect::<SoResult<Vec<_>>>()?
        } else {
            (0..num_chunks)
                .map(scan_chunk)
                .collect::<SoResult<Vec<_>>>()?
        };

    let mut total_sums = vec![0.0_f64; p];
    let mut max_abs = 0.0_f64;
    for (chunk_sums, chunk_max) in partials {
        for (dst, &src) in total_sums.iter_mut().zip(chunk_sums.iter()) {
            *dst += src;
        }
        if chunk_max > max_abs {
            max_abs = chunk_max;
        }
    }
    Ok((total_sums, max_abs))
}

/// Pass 2: shifted residual refinement `corr[j] = sum_i (x_{ij} - m0[j])` and
/// `s2[j] = sum_i (x_{ij} - m0[j])^2` in fixed `RPCA_CHUNK_ROWS` blocks.
fn rpca_pass2(
    x: MatRef<'_, f64>,
    m0: &[f64],
    allow_parallel: bool,
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let num_chunks = n.div_ceil(RPCA_CHUNK_ROWS);
    let work = n.saturating_mul(p);

    let scan_chunk = |c: usize| -> SoResult<(Vec<f64>, Vec<f64>)> {
        let r0 = c * RPCA_CHUNK_ROWS;
        let len = RPCA_CHUNK_ROWS.min(n - r0);
        let sub = x.subrows(r0, len).map_err(map_error)?;
        let mut corr = vec![0.0_f64; p];
        let mut s2 = vec![0.0_f64; p];
        if let Some((data, row_stride)) = sub.try_strided_row_major() {
            for i in 0..len {
                let row = &data[i * row_stride..i * row_stride + p];
                for j in 0..p {
                    let d = row[j] - m0[j];
                    corr[j] += d;
                    s2[j] += d * d;
                }
            }
        } else if let Some((data, col_stride)) = sub.try_strided_col_major() {
            for j in 0..p {
                let mj = m0[j];
                let col = &data[j * col_stride..j * col_stride + len];
                let (chunks, rem) = col.as_chunks::<4>();
                let (mut c0, mut c1, mut c2, mut c3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                for &[v0, v1, v2, v3] in chunks {
                    let d0 = v0 - mj;
                    let d1 = v1 - mj;
                    let d2 = v2 - mj;
                    let d3 = v3 - mj;
                    c0 += d0;
                    c1 += d1;
                    c2 += d2;
                    c3 += d3;
                    q0 += d0 * d0;
                    q1 += d1 * d1;
                    q2 += d2 * d2;
                    q3 += d3 * d3;
                }
                let mut c_rem = 0.0_f64;
                let mut q_rem = 0.0_f64;
                for &v in rem {
                    let d = v - mj;
                    c_rem += d;
                    q_rem += d * d;
                }
                corr[j] = ((c0 + c1) + (c2 + c3)) + c_rem;
                s2[j] = ((q0 + q1) + (q2 + q3)) + q_rem;
            }
        } else {
            for j in 0..p {
                let mj = m0[j];
                let mut c_acc = 0.0_f64;
                let mut q_acc = 0.0_f64;
                for i in 0..len {
                    let d = sub[(i, j)] - mj;
                    c_acc += d;
                    q_acc += d * d;
                }
                corr[j] = c_acc;
                s2[j] = q_acc;
            }
        }
        Ok((corr, s2))
    };

    let partials: Vec<(Vec<f64>, Vec<f64>)> =
        if num_chunks > 1 && rpca_should_parallelize(allow_parallel, work, 32_768) {
            (0..num_chunks)
                .into_par_iter()
                .map(scan_chunk)
                .collect::<SoResult<Vec<_>>>()?
        } else {
            (0..num_chunks)
                .map(scan_chunk)
                .collect::<SoResult<Vec<_>>>()?
        };

    let mut corr_hi = vec![0.0_f64; p];
    let mut corr_lo = vec![0.0_f64; p];
    let mut s2_hi = vec![0.0_f64; p];
    let mut s2_lo = vec![0.0_f64; p];
    for (c_part, q_part) in partials {
        for j in 0..p {
            let (ch, ce) = two_sum(corr_hi[j], c_part[j]);
            corr_hi[j] = ch;
            corr_lo[j] += ce;
            let (qh, qe) = two_sum(s2_hi[j], q_part[j]);
            s2_hi[j] = qh;
            s2_lo[j] += qe;
        }
    }
    let corr = (0..p).map(|j| corr_hi[j] + corr_lo[j]).collect();
    let s2 = (0..p).map(|j| s2_hi[j] + s2_lo[j]).collect();
    Ok((corr, s2))
}

fn rpca_center_row_chunk(
    x: MatRef<'_, f64>,
    mean_hi: &[f64],
    mean_lo: &[f64],
    p: usize,
    c: usize,
    dst_slice: &mut [f64],
) -> SoResult<(f64, f64)> {
    let r0 = c * RPCA_CHUNK_ROWS;
    let len = dst_slice.len() / p;
    let sub = x.subrows(r0, len).map_err(map_error)?;
    let mut hi = 0.0_f64;
    let mut lo = 0.0_f64;
    if let Some((src_data, row_stride)) = sub.try_strided_row_major() {
        for i in 0..len {
            let src_row = &src_data[i * row_stride..i * row_stride + p];
            let dst_row = &mut dst_slice[i * p..(i + 1) * p];
            for j in 0..p {
                let d = (src_row[j] - mean_hi[j]) - mean_lo[j];
                dst_row[j] = d;
                let (s, e) = two_sum(hi, d * d);
                hi = s;
                lo += e;
            }
        }
    } else {
        for i in 0..len {
            let dst_row = &mut dst_slice[i * p..(i + 1) * p];
            for j in 0..p {
                let d = (sub[(i, j)] - mean_hi[j]) - mean_lo[j];
                dst_row[j] = d;
                let (s, e) = two_sum(hi, d * d);
                hi = s;
                lo += e;
            }
        }
    }
    Ok((hi, lo))
}

fn rpca_center_col_chunk(
    x: MatRef<'_, f64>,
    mean_hi: &[f64],
    mean_lo: &[f64],
    j: usize,
    dst_col: &mut [f64],
) -> SoResult<(f64, f64)> {
    let mh = mean_hi[j];
    let ml = mean_lo[j];
    let col = x.col(j).map_err(map_error)?;
    let mut hi = 0.0_f64;
    let mut lo = 0.0_f64;
    if let Some(src_col) = col.try_as_col_major_slice() {
        for (dst, &v) in dst_col.iter_mut().zip(src_col.iter()) {
            let d = (v - mh) - ml;
            *dst = d;
            let (s, e) = two_sum(hi, d * d);
            hi = s;
            lo += e;
        }
    } else {
        for (i, dst) in dst_col.iter_mut().enumerate() {
            let d = (x[(i, j)] - mh) - ml;
            *dst = d;
            let (s, e) = two_sum(hi, d * d);
            hi = s;
            lo += e;
        }
    }
    Ok((hi, lo))
}

/// Explicitly materialize centered `X_c` using two-part `(mean_hi, mean_lo)` subtraction,
/// preserving the input layout (`RowMajor` stays `RowMajor`, `ColMajor`/strided produces
/// `ColMajor`), and return `(X_c, exact_total_sse)`.
fn rpca_build_explicit_centered(
    x: MatRef<'_, f64>,
    mean_hi: &[f64],
    mean_lo: &[f64],
    allow_parallel: bool,
) -> SoResult<(Mat<f64>, f64)> {
    let n = x.nrows();
    let p = x.ncols();
    let work = n.saturating_mul(p);

    if x.is_row_major() {
        let mut buf = vec![0.0_f64; work];
        let chunk_elems = RPCA_CHUNK_ROWS.saturating_mul(p);
        let num_chunks = n.div_ceil(RPCA_CHUNK_ROWS);

        let chunk_sses: Vec<(f64, f64)> =
            if num_chunks > 1 && rpca_should_parallelize(allow_parallel, work, 32_768) {
                buf.par_chunks_mut(chunk_elems)
                    .enumerate()
                    .map(|(c, dst)| rpca_center_row_chunk(x, mean_hi, mean_lo, p, c, dst))
                    .collect::<SoResult<Vec<_>>>()?
            } else {
                buf.chunks_mut(chunk_elems)
                    .enumerate()
                    .map(|(c, dst)| rpca_center_row_chunk(x, mean_hi, mean_lo, p, c, dst))
                    .collect::<SoResult<Vec<_>>>()?
            };

        let mut total_hi = 0.0_f64;
        let mut total_lo = 0.0_f64;
        for (ch, cl) in chunk_sses {
            let (s, e) = two_sum(total_hi, ch);
            total_hi = s;
            total_lo += e + cl;
        }
        let mat = Mat::from_row_major_vec(buf, n, p).map_err(map_error)?;
        Ok((mat, (total_hi + total_lo).max(0.0)))
    } else {
        let mut buf = vec![0.0_f64; work];
        let col_sses: Vec<(f64, f64)> =
            if p > 1 && rpca_should_parallelize(allow_parallel, work, 32_768) {
                buf.par_chunks_mut(n)
                    .enumerate()
                    .map(|(j, dst)| rpca_center_col_chunk(x, mean_hi, mean_lo, j, dst))
                    .collect::<SoResult<Vec<_>>>()?
            } else {
                buf.chunks_mut(n)
                    .enumerate()
                    .map(|(j, dst)| rpca_center_col_chunk(x, mean_hi, mean_lo, j, dst))
                    .collect::<SoResult<Vec<_>>>()?
            };

        let mut total_hi = 0.0_f64;
        let mut total_lo = 0.0_f64;
        for (ch, cl) in col_sses {
            let (s, e) = two_sum(total_hi, ch);
            total_hi = s;
            total_lo += e + cl;
        }
        let mat = Mat::from_col_major_vec(buf, n, p).map_err(map_error)?;
        Ok((mat, (total_hi + total_lo).max(0.0)))
    }
}

fn rpca_scale_center_col(
    x: MatRef<'_, f64>,
    exp: i32,
    inv_exp: i32,
    j: usize,
    dst_col: &mut [f64],
) -> SoResult<(f64, f64, f64, bool)> {
    let col = x.col(j).map_err(map_error)?;
    if let Some(src_col) = col.try_as_col_major_slice() {
        for (dst, &v) in dst_col.iter_mut().zip(src_col.iter()) {
            *dst = scale_by_pow2_exp(v, inv_exp);
        }
    } else {
        for (i, dst) in dst_col.iter_mut().enumerate() {
            *dst = scale_by_pow2_exp(x[(i, j)], inv_exp);
        }
    }
    let parts = accurate_mean_and_residuals(dst_col)?;
    dst_col.copy_from_slice(&parts.residuals);
    let mu_orig = scale_by_pow2_exp(parts.mean, exp) + scale_by_pow2_exp(parts.mean_lo, exp);
    let mut hi = 0.0_f64;
    let mut lo = 0.0_f64;
    let mut any_nonzero = false;
    for &d in dst_col.iter() {
        if d != 0.0 {
            any_nonzero = true;
        }
        let (s, e) = two_sum(hi, d * d);
        hi = s;
        lo += e;
    }
    Ok((mu_orig, hi, lo, any_nonzero))
}

/// Lossless power-of-two scaled and accurately centered `X_c` for extreme-magnitude inputs
/// (`max_abs < 2^-150` or `max_abs > 2^150`).
fn rpca_build_scaled_centered(
    x: MatRef<'_, f64>,
    exp: i32,
    allow_parallel: bool,
) -> SoResult<(Mat<f64>, Vec<f64>, f64, bool)> {
    let n = x.nrows();
    let p = x.ncols();
    let inv_exp = exp.saturating_neg();
    let work = n.saturating_mul(p);
    let mut buf = vec![0.0_f64; work];

    let col_meta: Vec<(f64, f64, f64, bool)> =
        if p > 1 && rpca_should_parallelize(allow_parallel, work, 32_768) {
            buf.par_chunks_mut(n)
                .enumerate()
                .map(|(j, dst)| rpca_scale_center_col(x, exp, inv_exp, j, dst))
                .collect::<SoResult<Vec<_>>>()?
        } else {
            buf.chunks_mut(n)
                .enumerate()
                .map(|(j, dst)| rpca_scale_center_col(x, exp, inv_exp, j, dst))
                .collect::<SoResult<Vec<_>>>()?
        };

    let mut mean = Vec::with_capacity(p);
    let mut total_hi = 0.0_f64;
    let mut total_lo = 0.0_f64;
    let mut any_nonzero = false;
    for (mu_orig, ch, cl, nz) in col_meta {
        mean.push(mu_orig);
        let (s, e) = two_sum(total_hi, ch);
        total_hi = s;
        total_lo += e + cl;
        any_nonzero |= nz;
    }
    let mat = Mat::from_col_major_vec(buf, n, p).map_err(map_error)?;
    Ok((mat, mean, (total_hi + total_lo).max(0.0), any_nonzero))
}

/// Centered data operator supporting zero-allocation implicit centering (`X - 1 * mu^T`)
/// when well-centered and explicit layout-preserving `X_c` when shifted or scaled.
enum CenteredMatrix<'a> {
    Implicit { x: MatRef<'a, f64>, mean: &'a [f64] },
    Explicit(Mat<f64>),
}

impl CenteredMatrix<'_> {
    #[inline]
    fn nrows(&self) -> usize {
        match self {
            Self::Implicit { x, .. } => x.nrows(),
            Self::Explicit(m) => m.nrows(),
        }
    }

    #[inline]
    fn ncols(&self) -> usize {
        match self {
            Self::Implicit { x, .. } => x.ncols(),
            Self::Explicit(m) => m.ncols(),
        }
    }

    fn gram_xtx(&self, allow_parallel: bool) -> SoResult<Mat<f64>> {
        match self {
            Self::Implicit { x, mean } => {
                let mut g = parallel_gram_xtx(*x, allow_parallel)?;
                let nf = x.nrows() as f64;
                let p = x.ncols();
                for i in 0..p {
                    let n_mi = nf * mean[i];
                    for j in 0..=i {
                        let val = g[(i, j)] - n_mi * mean[j];
                        g[(i, j)] = val;
                        g[(j, i)] = val;
                    }
                    if g[(i, i)] < 0.0 {
                        g[(i, i)] = 0.0;
                    }
                }
                Ok(g)
            }
            Self::Explicit(m) => parallel_gram_xtx(m.as_ref(), allow_parallel),
        }
    }

    fn mul_right(&self, rhs: MatRef<'_, f64>, allow_parallel: bool) -> SoResult<Mat<f64>> {
        match self {
            Self::Implicit { x, mean } => {
                parallel_mat_mul_rows(*x, rhs, Some(mean), allow_parallel)
            }
            Self::Explicit(m) => parallel_mat_mul_rows(m.as_ref(), rhs, None, allow_parallel),
        }
    }

    fn mul_left_t(&self, lhs: MatRef<'_, f64>, allow_parallel: bool) -> SoResult<Mat<f64>> {
        match self {
            Self::Implicit { x, mean } => {
                parallel_mat_t_mul_rows(*x, lhs, Some(mean), allow_parallel)
            }
            Self::Explicit(m) => parallel_mat_t_mul_rows(m.as_ref(), lhs, None, allow_parallel),
        }
    }
}

fn rpca_gram_chunk(
    x: MatRef<'_, f64>,
    zero_diag: &[f64],
    chunk_rows: usize,
    ws: &mut Workspace,
    c: usize,
) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let r0 = c * chunk_rows;
    let len = chunk_rows.min(n - r0);
    let sub = x.subrows(r0, len).map_err(map_error)?;
    let mut partial = Mat::<f64>::try_zeros_row_major(p, p).map_err(map_error)?;
    syrk_plus_diag_into(partial.as_mut(), zero_diag, 1.0, sub, ws)?;
    Ok(partial)
}

/// Deterministic row-chunked parallel Gram matrix `X^T X` (`p x p`) using fixed chunk bounds
/// below LinearSpan's auto-par threshold so `1T == 4T` is 0-ULP bit-identical.
fn parallel_gram_xtx(x: MatRef<'_, f64>, allow_parallel: bool) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if p == 0 {
        return Mat::try_zeros_row_major(0, 0).map_err(map_error);
    }
    let p_sq = p.saturating_mul(p).max(1);
    let chunk_rows = RPCA_CHUNK_ROWS.min((16_000_000_usize / p_sq).max(1));
    let num_chunks = n.div_ceil(chunk_rows);
    let zero_diag = vec![0.0_f64; p];
    let work = n.saturating_mul(p_sq);

    let partials: Vec<Mat<f64>> =
        if num_chunks > 1 && rpca_should_parallelize(allow_parallel, work, 131_072) {
            (0..num_chunks)
                .into_par_iter()
                .map_init(Workspace::new, |ws, c| {
                    rpca_gram_chunk(x, &zero_diag, chunk_rows, ws, c)
                })
                .collect::<SoResult<Vec<_>>>()?
        } else {
            let mut ws = Workspace::new();
            let mut out = Vec::with_capacity(num_chunks);
            for c in 0..num_chunks {
                out.push(rpca_gram_chunk(x, &zero_diag, chunk_rows, &mut ws, c)?);
            }
            out
        };

    let mut iter = partials.into_iter();
    let mut g = iter
        .next()
        .ok_or_else(|| SoError::InvalidInput("parallel_gram_xtx: empty matrix".to_owned()))?;
    for part in iter {
        if let (Some(dst), Some(src)) = (
            g.try_as_row_major_slice_mut(),
            part.try_as_row_major_slice(),
        ) {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        } else {
            mat_axpy_in_place(1.0, part.as_ref(), g.as_mut())?;
        }
    }
    Ok(g)
}

fn rpca_mul_row_chunk(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    offset: Option<&[f64]>,
    r0: usize,
    ws: &mut ProductWorkspace,
    dst: &mut [f64],
) -> SoResult<()> {
    let cols = b.ncols();
    let len = dst.len() / cols;
    let a_sub = a.subrows(r0, len).map_err(map_error)?;
    let c_sub = MatMut::from_row_major_slice_mut(dst, len, cols).map_err(map_error)?;
    ws.mul_into(0.0, c_sub, 1.0, a_sub, b)?;
    if let Some(off) = offset {
        for row in dst.chunks_exact_mut(cols) {
            for (slot, &o) in row.iter_mut().zip(off.iter()) {
                *slot -= o;
            }
        }
    }
    Ok(())
}

/// Deterministic row-chunked parallel matrix product `A * B` (or `A * B - 1 * (mean^T B)`)
/// returning a row-major `Vec`-backed `Mat<f64>` for zero-copy Python interop.
fn parallel_mat_mul_rows(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mean_opt: Option<&[f64]>,
    allow_parallel: bool,
) -> SoResult<Mat<f64>> {
    let m = a.nrows();
    let inner = a.ncols();
    let cols = b.ncols();
    if m == 0 || cols == 0 {
        return Mat::try_zeros_row_major(m, cols).map_err(map_error);
    }
    let offset: Option<Vec<f64>> = mean_opt.map(|mean| {
        let mut off = vec![0.0_f64; cols];
        for (c, slot) in off.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for (j, &mj) in mean.iter().enumerate() {
                s += mj * b[(j, c)];
            }
            *slot = s;
        }
        off
    });
    let inner_cols = inner.saturating_mul(cols).max(1);
    let chunk_rows = if cols < 64 {
        RPCA_CHUNK_ROWS
    } else {
        RPCA_CHUNK_ROWS.min((16_000_000_usize / inner_cols).max(1))
    };
    let chunk_elems = chunk_rows.saturating_mul(cols);
    let num_chunks = m.div_ceil(chunk_rows);
    let mut out_buf = vec![0.0_f64; m.saturating_mul(cols)];
    let work = m.saturating_mul(inner).saturating_mul(cols);

    if num_chunks > 1 && rpca_should_parallelize(allow_parallel, work, 131_072) {
        out_buf
            .par_chunks_mut(chunk_elems)
            .enumerate()
            .try_for_each_init(ProductWorkspace::default, |ws, (c, dst)| {
                rpca_mul_row_chunk(a, b, offset.as_deref(), c * chunk_rows, ws, dst)
            })?;
    } else {
        let mut ws = ProductWorkspace::default();
        for (c, dst) in out_buf.chunks_mut(chunk_elems).enumerate() {
            rpca_mul_row_chunk(a, b, offset.as_deref(), c * chunk_rows, &mut ws, dst)?;
        }
    }
    Mat::from_row_major_vec(out_buf, m, cols).map_err(map_error)
}

fn rpca_mul_t_chunk(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    chunk_rows: usize,
    need_col_sums: bool,
    ws: &mut ProductWorkspace,
    c: usize,
) -> SoResult<(Mat<f64>, Vec<f64>)> {
    let n = a.nrows();
    let p = a.ncols();
    let cols = b.ncols();
    let r0 = c * chunk_rows;
    let len = chunk_rows.min(n - r0);
    let a_sub = a.subrows(r0, len).map_err(map_error)?;
    let b_sub = b.subrows(r0, len).map_err(map_error)?;
    let mut partial = Mat::<f64>::try_zeros(p, cols).map_err(map_error)?;
    ws.mul_into(0.0, partial.as_mut(), 1.0, a_sub.transpose(), b_sub)?;
    let col_sums = if need_col_sums {
        let mut cs = vec![0.0_f64; cols];
        if let Some((data, row_stride)) = b_sub.try_strided_row_major() {
            for i in 0..len {
                let row = &data[i * row_stride..i * row_stride + cols];
                for (slot, &v) in cs.iter_mut().zip(row.iter()) {
                    *slot += v;
                }
            }
        } else if let Some((data, col_stride)) = b_sub.try_strided_col_major() {
            for (col_idx, slot) in cs.iter_mut().enumerate() {
                let col_slice = &data[col_idx * col_stride..col_idx * col_stride + len];
                let mut s = 0.0_f64;
                for &v in col_slice {
                    s += v;
                }
                *slot = s;
            }
        } else {
            for (col_idx, slot) in cs.iter_mut().enumerate() {
                let mut s = 0.0_f64;
                for i in 0..len {
                    s += b_sub[(i, col_idx)];
                }
                *slot = s;
            }
        }
        cs
    } else {
        Vec::new()
    };
    Ok((partial, col_sums))
}

/// Deterministic row-chunked parallel matrix product `A^T * B` (or `(A - 1 * mean^T)^T * B`).
fn parallel_mat_t_mul_rows(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    mean_opt: Option<&[f64]>,
    allow_parallel: bool,
) -> SoResult<Mat<f64>> {
    let n = a.nrows();
    let p = a.ncols();
    let cols = b.ncols();
    if p == 0 || cols == 0 {
        return Mat::try_zeros(p, cols).map_err(map_error);
    }
    let pm = p.saturating_mul(cols).max(1);
    let chunk_rows = if p.min(cols) < 64 {
        RPCA_CHUNK_ROWS
    } else {
        RPCA_CHUNK_ROWS.min((16_000_000_usize / pm).max(1))
    };
    let num_chunks = n.div_ceil(chunk_rows);
    let need_col_sums = mean_opt.is_some();
    let work = n.saturating_mul(p).saturating_mul(cols);

    let partials: Vec<(Mat<f64>, Vec<f64>)> =
        if num_chunks > 1 && rpca_should_parallelize(allow_parallel, work, 131_072) {
            (0..num_chunks)
                .into_par_iter()
                .map_init(ProductWorkspace::default, |ws, c| {
                    rpca_mul_t_chunk(a, b, chunk_rows, need_col_sums, ws, c)
                })
                .collect::<SoResult<Vec<_>>>()?
        } else {
            let mut ws = ProductWorkspace::default();
            let mut out = Vec::with_capacity(num_chunks);
            for c in 0..num_chunks {
                out.push(rpca_mul_t_chunk(
                    a,
                    b,
                    chunk_rows,
                    need_col_sums,
                    &mut ws,
                    c,
                )?);
            }
            out
        };

    let mut iter = partials.into_iter();
    let (mut acc, mut total_col_sums) = iter
        .next()
        .ok_or_else(|| SoError::InvalidInput("parallel_mat_t_mul_rows: empty input".to_owned()))?;
    for (part, cs) in iter {
        if let (Some(dst), Some(src)) = (
            acc.try_as_col_major_slice_mut(),
            part.try_as_col_major_slice(),
        ) {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s;
            }
        } else {
            mat_axpy_in_place(1.0, part.as_ref(), acc.as_mut())?;
        }
        if need_col_sums {
            for (d, &s) in total_col_sums.iter_mut().zip(cs.iter()) {
                *d += s;
            }
        }
    }
    if let Some(mean) = mean_opt {
        for (col_idx, &b_sum) in total_col_sums.iter().enumerate() {
            for (j, &mj) in mean.iter().enumerate() {
                acc[(j, col_idx)] -= mj * b_sum;
            }
        }
    }
    Ok(acc)
}

fn rpca_chunk_col_ssq(slice: &[f64], k: usize) -> Vec<(f64, f64)> {
    let mut hi = vec![0.0_f64; k];
    let mut lo = vec![0.0_f64; k];
    for row in slice.chunks_exact(k) {
        for c in 0..k {
            let v = row[c];
            let (s, e) = two_sum(hi[c], v * v);
            hi[c] = s;
            lo[c] += e;
        }
    }
    hi.into_iter().zip(lo).collect()
}

/// Exact compensated Euclidean column norms of a row-major `n x k` score matrix.
fn column_l2_norms_row_major(scores: &Mat<f64>, allow_parallel: bool) -> Vec<f64> {
    let n = scores.nrows();
    let k = scores.ncols();
    let fallback_col_norm = |c: usize| -> f64 {
        let mut acc = L2NormAccumulator::new();
        for i in 0..n {
            acc.add(scores[(i, c)]);
        }
        acc.finish()
    };
    let Some(flat) = scores.try_as_row_major_slice() else {
        return (0..k).map(fallback_col_norm).collect();
    };
    if n == 0 || k == 0 {
        return vec![0.0_f64; k];
    }

    let chunk_elems = RPCA_CHUNK_ROWS.saturating_mul(k);
    let num_chunks = n.div_ceil(RPCA_CHUNK_ROWS);
    let work = n.saturating_mul(k);

    let partials: Vec<Vec<(f64, f64)>> =
        if num_chunks > 1 && rpca_should_parallelize(allow_parallel, work, 32_768) {
            flat.par_chunks(chunk_elems)
                .map(|slice| rpca_chunk_col_ssq(slice, k))
                .collect()
        } else {
            flat.chunks(chunk_elems)
                .map(|slice| rpca_chunk_col_ssq(slice, k))
                .collect()
        };

    let mut total_hi = vec![0.0_f64; k];
    let mut total_lo = vec![0.0_f64; k];
    for part in partials {
        for (c, (ph, pl)) in part.into_iter().enumerate() {
            let (s, e) = two_sum(total_hi[c], ph);
            total_hi[c] = s;
            total_lo[c] += e + pl;
        }
    }
    (0..k)
        .map(|c| {
            let sum = total_hi[c] + total_lo[c];
            if sum.is_finite() && sum >= 0.0 {
                sum.sqrt()
            } else {
                fallback_col_norm(c)
            }
        })
        .collect()
}

/// Internal `(singular_values, components, scores)` bundle returned by RPCA solvers.
type RpcaFactors = (Vec<f64>, Mat<f64>, Mat<f64>);

/// Gram-accelerated randomized subspace iteration for well-conditioned tall-skinny matrices
/// (`n >= 2 * p, p <= 1024`). Computes `G = X_c^T X_c` once, runs stabilized power iterations
/// on tiny `p x p` `G`, extracts `V_k` via Rayleigh-Ritz on `G`, and computes exact
/// non-squared singular values `||X_c v_j||_2` directly from `scores = X_c V_k`.
///
/// Returns `Ok(None)` to trigger seamless fallback to un-squared Direct HMT whenever the
/// spectrum is rank-deficient or exceeds the `f64::EPSILON^(-1/3)` Gram condition gate.
fn rpca_try_fit_via_gram(
    op: &CenteredMatrix<'_>,
    n_components: usize,
    l: usize,
    n_power_iter: usize,
    seed: u64,
    allow_parallel: bool,
) -> SoResult<Option<RpcaFactors>> {
    let n = op.nrows();
    let p = op.ncols();
    let g = match op.gram_xtx(allow_parallel) {
        Ok(g) => g,
        Err(SoError::NumericalInstability(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let g_finite = g.try_as_row_major_slice().map_or_else(
        || validate_finite_mat("RandomizedPca Gram", g.as_ref()).is_ok(),
        |s| s.iter().all(|v| v.is_finite()),
    );
    if !g_finite {
        return Ok(None);
    }

    let mut trace_g = 0.0_f64;
    for j in 0..p {
        let diag = g[(j, j)];
        if diag > 0.0 {
            trace_g += diag;
        }
    }
    if !trace_g.is_finite() || trace_g <= 0.0 {
        return Ok(None);
    }

    // Derived from IEEE-754 f64::EPSILON: when trace(G) / lambda_k <= eps^(-1/3) (~1.65e5,
    // sigma_1 / sigma_k <= ~406), Gram perturbation keeps subspace error <= ~1e-11 and
    // direct Rayleigh-quotient norms ||X_c v_j||_2 preserve full machine precision.
    let cond_sq_limit = f64::EPSILON.cbrt().recip();

    let mut v_k = if l == p {
        let eig = match SymEigSolver::factor(g.as_ref()) {
            Ok(e) => e,
            Err(SoError::NumericalInstability(_) | SoError::ConvergenceFailure { .. }) => {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let evals = eig.eigenvalues();
        let lambda_1 = evals[p - 1];
        let lambda_k = evals[p - n_components];
        if !lambda_1.is_finite()
            || !lambda_k.is_finite()
            || lambda_k <= 0.0
            || trace_g.max(lambda_1) > lambda_k * cond_sq_limit
        {
            return Ok(None);
        }
        let evecs = eig.eigenvectors();
        Mat::from_fn(p, n_components, |i, c| evecs[(i, p - 1 - c)])
    } else {
        let mut rng = SoRng::seed(seed);
        let omega = Mat::from_fn(p, l, |_, _| rng.standard_normal());
        let mut ws = ProductWorkspace::default();
        let mut z = Mat::<f64>::try_zeros(p, l).map_err(map_error)?;
        ws.mul_into(0.0, z.as_mut(), 1.0, g.as_ref(), omega.as_ref())?;
        let mut q_z = so_linalg::ordered_q_columns(z.as_ref(), 0..l, None)?;
        for _ in 0..n_power_iter {
            ws.mul_into(0.0, z.as_mut(), 1.0, g.as_ref(), q_z.as_ref())?;
            q_z = so_linalg::ordered_q_columns(z.as_ref(), 0..l, None)?;
        }

        // Rayleigh-Ritz projection H = Q_z^T G Q_z (l x l).
        ws.mul_into(0.0, z.as_mut(), 1.0, g.as_ref(), q_z.as_ref())?;
        let mut h = Mat::<f64>::try_zeros(l, l).map_err(map_error)?;
        ws.mul_into(0.0, h.as_mut(), 1.0, q_z.as_ref().transpose(), z.as_ref())?;
        symmetrize(&mut h)?;

        let eig = match SymEigSolver::factor(h.as_ref()) {
            Ok(e) => e,
            Err(SoError::NumericalInstability(_) | SoError::ConvergenceFailure { .. }) => {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        let evals = eig.eigenvalues();
        let lambda_1 = evals[l - 1];
        let lambda_k = evals[l - n_components];
        if !lambda_1.is_finite()
            || !lambda_k.is_finite()
            || lambda_k <= 0.0
            || trace_g.max(lambda_1) > lambda_k * cond_sq_limit
        {
            return Ok(None);
        }
        let evecs = eig.eigenvectors();
        let w_k = Mat::from_fn(l, n_components, |i, c| evecs[(i, l - 1 - c)]);
        let mut v_out = Mat::<f64>::try_zeros(p, n_components).map_err(map_error)?;
        ws.mul_into(0.0, v_out.as_mut(), 1.0, q_z.as_ref(), w_k.as_ref())?;
        v_out
    };

    deterministic_sign_flip(&mut v_k, None);
    let mut scores = op.mul_right(v_k.as_ref(), allow_parallel)?;
    let mut singular_values = column_l2_norms_row_major(&scores, allow_parallel);
    if !singular_values.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }

    // Ensure non-increasing singular value order even for degenerate tied eigenvalues.
    if !singular_values.windows(2).all(|w| w[0] >= w[1]) {
        let mut order: Vec<usize> = (0..n_components).collect();
        order.sort_by(|&a, &b| singular_values[b].total_cmp(&singular_values[a]));
        let sorted_sv: Vec<f64> = order.iter().map(|&idx| singular_values[idx]).collect();
        let sorted_v = Mat::from_fn(p, n_components, |i, c| v_k[(i, order[c])]);
        let mut sorted_scores_buf = vec![0.0_f64; n.saturating_mul(n_components)];
        if let Some(src_flat) = scores.try_as_row_major_slice() {
            for (dst_row, src_row) in sorted_scores_buf
                .chunks_exact_mut(n_components)
                .zip(src_flat.chunks_exact(n_components))
            {
                for (c, &src_c) in order.iter().enumerate() {
                    dst_row[c] = src_row[src_c];
                }
            }
        } else {
            for i in 0..n {
                for (c, &src_c) in order.iter().enumerate() {
                    sorted_scores_buf[i * n_components + c] = scores[(i, src_c)];
                }
            }
        }
        singular_values = sorted_sv;
        v_k = sorted_v;
        scores = Mat::from_row_major_vec(sorted_scores_buf, n, n_components).map_err(map_error)?;
    }

    Ok(Some((singular_values, v_k, scores)))
}

/// Single CholeskyQR pass `Q = Y L^{-T}` for tall-skinny matrices (`n >= 4 * l`).
/// Returns `Ok(None)` if `Y^T Y` is singular or `R`'s diagonal ratio exceeds `eps^(-1/4)`.
fn try_cholesky_qr(y: MatRef<'_, f64>, allow_parallel: bool) -> SoResult<Option<Mat<f64>>> {
    let l = y.ncols();
    let g = match parallel_gram_xtx(y, allow_parallel) {
        Ok(g) => g,
        Err(SoError::NumericalInstability(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let chol = match CholeskySolver::factor(g.as_ref()) {
        Ok(c) => c,
        Err(
            SoError::SingularMatrix(_)
            | SoError::NumericalInstability(_)
            | SoError::NonFiniteInput { .. },
        ) => return Ok(None),
        Err(e) => return Err(e),
    };
    let lower = chol.lower_factor();
    let mut d_min = f64::INFINITY;
    let mut d_max = 0.0_f64;
    for i in 0..l {
        let d = lower[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return Ok(None);
        }
        if d < d_min {
            d_min = d;
        }
        if d > d_max {
            d_max = d;
        }
    }
    // Derived from f64::EPSILON^(-1/4) (~8192): keeps CholeskyQR orthogonality loss <= sqrt(eps).
    let max_diag_ratio = f64::EPSILON.sqrt().sqrt().recip();
    if d_max > d_min * max_diag_ratio {
        return Ok(None);
    }
    let eye = Mat::<f64>::identity(l, l);
    let l_inv = match chol.solve_lower_mat(eye.as_ref()) {
        Ok(m) => m,
        Err(SoError::SingularMatrix(_) | SoError::NumericalInstability(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let q = parallel_mat_mul_rows(y, l_inv.as_ref().transpose(), None, allow_parallel)?;
    Ok(Some(q))
}

/// Stabilize tall-skinny `n x l` basis `Y`: uses fast parallel CholeskyQR (intermediate)
/// and verified CholeskyQR2 (final) with automatic fallback to exact Householder QR.
fn rpca_orthonormalize_tall(
    y: &Mat<f64>,
    final_step: bool,
    allow_parallel: bool,
) -> SoResult<Mat<f64>> {
    let n = y.nrows();
    let l = y.ncols();
    if n >= 4 * l
        && (2..=256).contains(&l)
        && let Some(q1) = try_cholesky_qr(y.as_ref(), allow_parallel)?
    {
        if !final_step {
            return Ok(q1);
        }
        if let Some(q2) = try_cholesky_qr(q1.as_ref(), allow_parallel)? {
            let gram = parallel_gram_xtx(q2.as_ref(), allow_parallel)?;
            let ortho_tol = 64.0 * (l as f64) * f64::EPSILON;
            let mut ok = true;
            for j in 0..l {
                for i in 0..=j {
                    let target = if i == j { 1.0 } else { 0.0 };
                    let err = (gram[(i, j)] - target).abs();
                    if !err.is_finite() || err > ortho_tol {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                return Ok(q2);
            }
        }
    }
    so_linalg::ordered_q_columns(y.as_ref(), 0..l, None)
}

/// Full un-squared Halko–Martinsson–Tropp Algorithm 4.4 with parallel row-chunked BLAS-3
/// products, CholeskyQR/Householder stabilization, and fused `Q * (U_b_k * diag(S_k))` scoring.
fn rpca_fit_via_direct_hmt(
    op: &CenteredMatrix<'_>,
    n_components: usize,
    l: usize,
    n_power_iter: usize,
    seed: u64,
    allow_parallel: bool,
) -> SoResult<RpcaFactors> {
    let p = op.ncols();
    let mut rng = SoRng::seed(seed);
    let omega = Mat::from_fn(p, l, |_, _| rng.standard_normal());

    let y0 = op.mul_right(omega.as_ref(), allow_parallel)?;
    let mut q = rpca_orthonormalize_tall(&y0, n_power_iter == 0, allow_parallel)?;

    for iter in 0..n_power_iter {
        let z = op.mul_left_t(q.as_ref(), allow_parallel)?;
        let q_z = so_linalg::ordered_q_columns(z.as_ref(), 0..l, None)?;
        let y = op.mul_right(q_z.as_ref(), allow_parallel)?;
        q = rpca_orthonormalize_tall(&y, iter + 1 == n_power_iter, allow_parallel)?;
    }

    // B^T = X_c^T * Q (p x l); SVD of B = (B^T)^T (l x p) without copying.
    let b_t = op.mul_left_t(q.as_ref(), allow_parallel)?;
    let svd_b = SvdSolver::factor_thin(b_t.as_ref().transpose())?;
    let sv_all = svd_b.singular_values();
    let u_b = svd_b.u();
    let v_b = svd_b.v();

    let singular_values: Vec<f64> = sv_all[..n_components].to_vec();
    let mut u_b_k = Mat::from_fn(l, n_components, |i, j| u_b[(i, j)]);
    let mut v_k = Mat::from_fn(p, n_components, |i, j| v_b[(i, j)]);
    deterministic_sign_flip(&mut v_k, Some(&mut u_b_k));

    // Fuse singular value scaling into tiny (l x k) factor before multiplying by Q (n x l).
    for (j, &s) in singular_values.iter().enumerate() {
        for i in 0..l {
            u_b_k[(i, j)] *= s;
        }
    }
    let scores = parallel_mat_mul_rows(q.as_ref(), u_b_k.as_ref(), None, allow_parallel)?;
    Ok((singular_values, v_k, scores))
}

#[cfg(test)]
mod rpca_tests {
    use super::*;
    use so_linalg::{mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

    fn make_low_rank_data(
        n: usize,
        p: usize,
        rank: usize,
        noise_sd: f64,
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut rng = SoRng::seed(seed);
        let factors = Mat::from_fn(n, rank, |_, _| rng.standard_normal());
        let loadings = Mat::from_fn(rank, p, |r, _| {
            let scale = 5.0 - 3.5 * (r as f64) / (rank.max(2) as f64);
            scale * rng.standard_normal()
        });
        let mut col_major = vec![0.0_f64; n * p];
        let mut row_major = vec![0.0_f64; n * p];
        for i in 0..n {
            for j in 0..p {
                let mut v = 0.0_f64;
                for r in 0..rank {
                    v += factors[(i, r)] * loadings[(r, j)];
                }
                if noise_sd > 0.0 {
                    v += noise_sd * rng.standard_normal();
                }
                col_major[j * n + i] = v;
                row_major[i * p + j] = v;
            }
        }
        (row_major, col_major)
    }

    fn subspace_projector_err(v1: MatRef<'_, f64>, v2: MatRef<'_, f64>) -> f64 {
        let p1 = mat_mul_t(v1, v1).expect("V1 V1^T");
        let p2 = mat_mul_t(v2, v2).expect("V2 V2^T");
        let diff = mat_sub(p1.as_ref(), p2.as_ref()).expect("projector diff");
        frobenius_norm(diff.as_ref()).expect("projector norm")
    }

    fn ortho_err(v: MatRef<'_, f64>) -> f64 {
        let k = v.ncols();
        let gram = mat_mul(v.transpose(), v).expect("V^T V");
        let eye = Mat::<f64>::identity(k, k);
        let diff = mat_sub(gram.as_ref(), eye.as_ref()).expect("ortho diff");
        frobenius_norm(diff.as_ref()).expect("ortho norm")
    }

    fn assert_matches_exact_pca(
        x: MatRef<'_, f64>,
        rpca: &RandomizedPca,
        exact: &Pca,
        sv_tol: f64,
        subspace_tol: f64,
        label: &str,
    ) {
        let k = exact.n_components;
        assert_eq!(rpca.n_obs, exact.n_obs, "{label}: n_obs");
        assert_eq!(rpca.n_features, exact.n_features, "{label}: n_features");
        assert_eq!(rpca.n_components, k, "{label}: n_components");

        let sv_scale = exact.singular_values[0].max(1.0);
        for j in 0..k {
            let sv_err = (rpca.singular_values[j] - exact.singular_values[j]).abs();
            assert!(
                sv_err <= sv_tol * sv_scale,
                "{label}: sv[{j}] err={sv_err:.3e} (rpca={}, exact={})",
                rpca.singular_values[j],
                exact.singular_values[j]
            );
            let ev_scale = exact.explained_variance[0].max(1.0);
            let ev_err = (rpca.explained_variance[j] - exact.explained_variance[j]).abs();
            assert!(
                ev_err <= sv_tol * ev_scale,
                "{label}: ev[{j}] err={ev_err:.3e}"
            );
            let evr_err =
                (rpca.explained_variance_ratio[j] - exact.explained_variance_ratio[j]).abs();
            assert!(evr_err <= sv_tol, "{label}: evr[{j}] err={evr_err:.3e}");
        }
        let tv_scale = exact.total_variance.max(1.0);
        assert!(
            (rpca.total_variance - exact.total_variance).abs() <= 1e-11 * tv_scale,
            "{label}: total_variance mismatch: {} vs {}",
            rpca.total_variance,
            exact.total_variance
        );

        let o_err = ortho_err(rpca.components.as_ref());
        assert!(o_err < 1e-12, "{label}: V^T V - I error={o_err:.3e}");

        let sub_err = subspace_projector_err(rpca.components.as_ref(), exact.components.as_ref());
        assert!(
            sub_err <= subspace_tol,
            "{label}: subspace projector error={sub_err:.3e} > {subspace_tol:.3e}"
        );

        // Verify exact score identity T == X_c * V_k using exact two-part independent centering.
        let mut xc_direct = Mat::<f64>::zeros(x.nrows(), x.ncols());
        for j in 0..x.ncols() {
            let col_vals: Vec<f64> = (0..x.nrows()).map(|i| x[(i, j)]).collect();
            let parts = accurate_mean_and_residuals(&col_vals).expect("accurate residuals");
            for (i, &r) in parts.residuals.iter().enumerate() {
                xc_direct[(i, j)] = r;
            }
        }
        let scores_direct = mat_mul(xc_direct.as_ref(), rpca.components.as_ref()).expect("Xc V");
        let s_diff = mat_sub(rpca.scores.as_ref(), scores_direct.as_ref()).expect("scores diff");
        let s_norm = frobenius_norm(scores_direct.as_ref())
            .expect("scores norm")
            .max(1.0);
        let s_err = frobenius_norm(s_diff.as_ref()).expect("s_diff norm") / s_norm;
        assert!(s_err < 1e-11, "{label}: scores != X_c V_k, rel={s_err:.3e}");
    }

    #[test]
    fn rpca_matches_exact_pca_dual_layout_and_n_iter() {
        // 1. Exact rank-5 data with n_iter = 0 (exercises Direct HMT + CholeskyQR2 on C & F order).
        let (n, p, k) = (600, 24, 5);
        let (row_exact, col_exact) = make_low_rank_data(n, p, k, 0.0, 101);
        let x_c_exact = mat_ref_row_major(&row_exact, n, p).expect("row view");
        let x_f_exact = mat_ref_col_major(&col_exact, n, p).expect("col view");
        let pca_ref0 = Pca::fit(x_f_exact, k, false).expect("exact PCA rank-5");

        let r0_c = RandomizedPca::fit(x_c_exact, k, 5, 0, 42).expect("rpca q=0 C");
        let r0_f = RandomizedPca::fit(x_f_exact, k, 5, 0, 42).expect("rpca q=0 F");
        assert_matches_exact_pca(x_c_exact, &r0_c, &pca_ref0, 1e-11, 1e-11, "q=0 C-order");
        assert_matches_exact_pca(x_f_exact, &r0_f, &pca_ref0, 1e-11, 1e-11, "q=0 F-order");

        // 2. Well-separated noisy low-rank data across n_iter in {2, 4} (exercises Gram path).
        let (row_noisy, col_noisy) = make_low_rank_data(n, p, k, 0.004, 202);
        let x_c_noisy = mat_ref_row_major(&row_noisy, n, p).expect("row view");
        let x_f_noisy = mat_ref_col_major(&col_noisy, n, p).expect("col view");
        let pca_ref = Pca::fit(x_f_noisy, k, false).expect("exact PCA noisy");

        for n_iter in [2_usize, 4] {
            let rc = RandomizedPca::fit(x_c_noisy, k, 8, n_iter, 42).expect("rpca C");
            let rf = RandomizedPca::fit(x_f_noisy, k, 8, n_iter, 42).expect("rpca F");
            assert_matches_exact_pca(
                x_c_noisy,
                &rc,
                &pca_ref,
                1e-11,
                1e-11,
                &format!("q={n_iter} C-order"),
            );
            assert_matches_exact_pca(
                x_f_noisy,
                &rf,
                &pca_ref,
                1e-11,
                1e-11,
                &format!("q={n_iter} F-order"),
            );
            for j in 0..k {
                assert!(
                    (rc.singular_values[j] - rf.singular_values[j]).abs()
                        <= 1e-12 * pca_ref.singular_values[0],
                    "C vs F sv mismatch at q={n_iter}, j={j}"
                );
            }
        }
    }

    #[test]
    fn rpca_direct_hmt_large_p_and_wide_matrices() {
        // Near-square (n < 2*p): forces Direct HMT path with n_iter=4.
        let (n1, p1, k1) = (120, 80, 4);
        let (row1, col1) = make_low_rank_data(n1, p1, k1, 0.002, 303);
        let xc1 = mat_ref_row_major(&row1, n1, p1).expect("row1");
        let xf1 = mat_ref_col_major(&col1, n1, p1).expect("col1");
        let exact1 = Pca::fit(xf1, k1, false).expect("exact1");
        let rc1 = RandomizedPca::fit(xc1, k1, 6, 4, 19).expect("direct C");
        let rf1 = RandomizedPca::fit(xf1, k1, 6, 4, 19).expect("direct F");
        assert_matches_exact_pca(xc1, &rc1, &exact1, 1e-11, 1e-11, "direct n<2p C");
        assert_matches_exact_pca(xf1, &rf1, &exact1, 1e-11, 1e-11, "direct n<2p F");

        // Wide matrix (n < p): forces Direct HMT path.
        let (n2, p2, k2) = (32, 120, 4);
        let (row2, col2) = make_low_rank_data(n2, p2, k2, 0.002, 404);
        let xc2 = mat_ref_row_major(&row2, n2, p2).expect("row2");
        let xf2 = mat_ref_col_major(&col2, n2, p2).expect("col2");
        let exact2 = Pca::fit(xf2, k2, false).expect("exact2");
        let rc2 = RandomizedPca::fit(xc2, k2, 6, 4, 23).expect("wide C");
        let rf2 = RandomizedPca::fit(xf2, k2, 6, 4, 23).expect("wide F");
        assert_matches_exact_pca(xc2, &rc2, &exact2, 1e-11, 1e-11, "wide C");
        assert_matches_exact_pca(xf2, &rf2, &exact2, 1e-11, 1e-11, "wide F");
    }

    #[test]
    fn rpca_shift_invariance_1e7_dual_layout() {
        let (n, p, k) = (400, 20, 4);
        let (row0, col0) = make_low_rank_data(n, p, k, 0.003, 505);
        let x0 = mat_ref_col_major(&col0, n, p).expect("x0");
        let exact_unshifted = Pca::fit(x0, k, false).expect("exact unshifted");

        let shift = 1.0e7_f64;
        let row_shifted: Vec<f64> = row0
            .iter()
            .enumerate()
            .map(|(idx, &v)| {
                let col = idx % p;
                v + if col % 2 == 0 { shift } else { -shift }
            })
            .collect();
        let col_shifted: Vec<f64> = col0
            .iter()
            .enumerate()
            .map(|(idx, &v)| {
                let col = idx / n;
                v + if col % 2 == 0 { shift } else { -shift }
            })
            .collect();

        let xc = mat_ref_row_major(&row_shifted, n, p).expect("shifted row");
        let xf = mat_ref_col_major(&col_shifted, n, p).expect("shifted col");
        let exact_shifted = Pca::fit(xf, k, false).expect("exact shifted");

        let rc = RandomizedPca::fit(xc, k, 8, 4, 42).expect("rpca shifted C");
        let rf = RandomizedPca::fit(xf, k, 8, 4, 42).expect("rpca shifted F");
        assert_matches_exact_pca(xc, &rc, &exact_shifted, 1e-11, 1e-11, "+1e7 C vs exact");
        assert_matches_exact_pca(xf, &rf, &exact_shifted, 1e-11, 1e-11, "+1e7 F vs exact");

        // Also check shift invariance against the unshifted oracle (bounded by input quantization).
        for j in 0..k {
            let rel_err = (rc.singular_values[j] - exact_unshifted.singular_values[j]).abs()
                / exact_unshifted.singular_values[0];
            assert!(
                rel_err < 1e-7,
                "+1e7 shift drift vs unshifted sv[{j}]: rel={rel_err:.3e}"
            );
        }

        // Exact dyadic +2^48 shift (ulp(2^48) = 0.0625) with exact half-ULP column means
        // (±0.03125 mod 0.0625): single-f64 centering injects ~1e-2 rank-1 bias, while
        // two-part (mean_hi, mean_lo) centering matches the unshifted Pca::fit oracle to < 1e-12.
        let (nd, pd, kd) = (256_usize, 12_usize, 2_usize);
        let dyadic_shift = 2.0_f64.powi(48);
        // f0 has exact mean 0.5 (integer entries), f1 has exact mean 0.0; w0 entries are odd
        // multiples of 0.0625 so every column mean lies exactly halfway between adjacent floats
        // at 2^48 while remaining 0-ULP representable and exactly rank 2.
        let mut f0 = vec![0.0_f64; nd];
        let mut f1 = vec![0.0_f64; nd];
        for i in 0..nd {
            f0[i] = if i % 4 < 2 { 3.0 } else { -2.0 }; // mean = 0.5 exactly
            f1[i] = ((i % 8) as i64 * 2 - 7) as f64; // mean = 0.0 exactly
        }
        let w0: [f64; 12] = [
            1.0, -3.0, 5.0, -7.0, 3.0, -1.0, 7.0, -5.0, 1.0, 3.0, -5.0, 7.0,
        ];
        let w1: [f64; 12] = [
            2.0, 1.0, -2.0, 3.0, -1.0, 2.0, -3.0, 1.0, 2.0, -1.0, 3.0, -2.0,
        ];
        let mut z_col = vec![0.0_f64; nd * pd];
        let mut x248_row = vec![0.0_f64; nd * pd];
        let mut x248_col = vec![0.0_f64; nd * pd];
        for i in 0..nd {
            for j in 0..pd {
                let z = (f0[i] * w0[j] + f1[i] * w1[j]) * 0.0625;
                let shifted = dyadic_shift + z;
                assert_eq!(
                    shifted - dyadic_shift,
                    z,
                    "dyadic shift must be 0-ULP exact"
                );
                z_col[j * nd + i] = z;
                x248_row[i * pd + j] = shifted;
                x248_col[j * nd + i] = shifted;
            }
        }
        let z_view = mat_ref_col_major(&z_col, nd, pd).expect("z_view");
        let exact_z = Pca::fit(z_view, kd, false).expect("exact unshifted dyadic PCA");
        let zc_exact = Mat::from_fn(nd, pd, |i, j| z_view[(i, j)] - exact_z.mean[j]);

        let view_248_c = mat_ref_row_major(&x248_row, nd, pd).expect("2^48 row");
        let view_248_f = mat_ref_col_major(&x248_col, nd, pd).expect("2^48 col");
        for (layout, view) in [("C", view_248_c), ("F", view_248_f)] {
            let fit = RandomizedPca::fit(view, kd, 4, 4, 42).expect("rpca +2^48");
            let sv_scale = exact_z.singular_values[0];
            for j in 0..kd {
                let sv_err = (fit.singular_values[j] - exact_z.singular_values[j]).abs();
                assert!(
                    sv_err < 1e-12 * sv_scale,
                    "+2^48 {layout}: sv[{j}] err={sv_err:.3e}"
                );
                let ev_err = (fit.explained_variance[j] - exact_z.explained_variance[j]).abs();
                assert!(
                    ev_err < 1e-12 * exact_z.explained_variance[0],
                    "+2^48 {layout}: ev[{j}] err={ev_err:.3e}"
                );
                let evr_err =
                    (fit.explained_variance_ratio[j] - exact_z.explained_variance_ratio[j]).abs();
                assert!(
                    evr_err < 1e-12,
                    "+2^48 {layout}: evr[{j}] err={evr_err:.3e}"
                );
            }
            assert!(
                (fit.total_variance - exact_z.total_variance).abs()
                    < 1e-12 * exact_z.total_variance,
                "+2^48 {layout}: total_variance mismatch"
            );
            let sub_err =
                subspace_projector_err(fit.components.as_ref(), exact_z.components.as_ref());
            assert!(
                sub_err < 1e-12,
                "+2^48 {layout}: subspace projector err={sub_err:.3e}"
            );
            assert!(ortho_err(fit.components.as_ref()) < 1e-12);
            let expected_scores =
                mat_mul(zc_exact.as_ref(), fit.components.as_ref()).expect("zc V");
            let s_diff = mat_sub(fit.scores.as_ref(), expected_scores.as_ref()).expect("s diff");
            assert!(
                frobenius_norm(s_diff.as_ref()).expect("s diff norm")
                    < 1e-12 * frobenius_norm(expected_scores.as_ref()).expect("s norm"),
                "+2^48 {layout}: scores diverged from exact unshifted z_c * V_k"
            );
        }
    }

    #[test]
    fn rpca_extreme_scales_1e_8_1e8_1e_140_1e140() {
        let (n, p, k) = (200, 16, 4);
        let (row0, col0) = make_low_rank_data(n, p, k, 0.002, 606);
        let x0 = mat_ref_col_major(&col0, n, p).expect("x0");
        let exact0 = Pca::fit(x0, k, false).expect("exact unscaled");

        for &scale in &[1e-140_f64, 1e-8, 1e8, 1e140] {
            let row_s: Vec<f64> = row0.iter().map(|&v| v * scale).collect();
            let col_s: Vec<f64> = col0.iter().map(|&v| v * scale).collect();
            let xc = mat_ref_row_major(&row_s, n, p).expect("scaled row");
            let xf = mat_ref_col_major(&col_s, n, p).expect("scaled col");

            for (layout, view) in [("C", xc), ("F", xf)] {
                let fit = RandomizedPca::fit(view, k, 6, 4, 42).expect("scaled rpca");
                assert!(
                    fit.total_variance.is_finite() && fit.total_variance > 0.0,
                    "scale={scale:e} {layout}: non-finite total_variance={}",
                    fit.total_variance
                );
                let tv_rel = (fit.total_variance / (scale * scale) - exact0.total_variance).abs()
                    / exact0.total_variance;
                assert!(
                    tv_rel < 1e-11,
                    "scale={scale:e} {layout}: total_variance rel err={tv_rel:.3e}"
                );
                for j in 0..k {
                    let sv_rel = (fit.singular_values[j] / scale - exact0.singular_values[j]).abs()
                        / exact0.singular_values[0];
                    assert!(
                        sv_rel < 1e-11,
                        "scale={scale:e} {layout}: sv[{j}] rel err={sv_rel:.3e}"
                    );
                    let ev_rel = (fit.explained_variance[j] / (scale * scale)
                        - exact0.explained_variance[j])
                        .abs()
                        / exact0.explained_variance[0];
                    assert!(
                        ev_rel < 1e-11,
                        "scale={scale:e} {layout}: ev[{j}] rel err={ev_rel:.3e}"
                    );
                    let evr_err = (fit.explained_variance_ratio[j]
                        - exact0.explained_variance_ratio[j])
                        .abs();
                    assert!(
                        evr_err < 1e-11,
                        "scale={scale:e} {layout}: evr[{j}] err={evr_err:.3e}"
                    );
                }
                let sub_err =
                    subspace_projector_err(fit.components.as_ref(), exact0.components.as_ref());
                assert!(
                    sub_err < 1e-11,
                    "scale={scale:e} {layout}: subspace err={sub_err:.3e}"
                );
                assert!(validate_finite_mat("scaled scores", fit.scores.as_ref()).is_ok());
                assert!(validate_finite_mat("scaled loadings", fit.loadings.as_ref()).is_ok());
            }
        }

        // Subnormal scale 2^-1030: squared variance legitimately underflows to 0.0 in binary64,
        // while power-of-two lifted singular values, EVR, subspace, scores, and loadings remain exact.
        let sub_scale = f64::from_bits(1_u64 << 44); // exact 2^-1030
        let row_sub: Vec<f64> = row0.iter().map(|&v| v * sub_scale).collect();
        let col_sub: Vec<f64> = col0.iter().map(|&v| v * sub_scale).collect();
        let xc_sub = mat_ref_row_major(&row_sub, n, p).expect("subnormal row");
        let xf_sub = mat_ref_col_major(&col_sub, n, p).expect("subnormal col");
        for (layout, view) in [("C", xc_sub), ("F", xf_sub)] {
            let fit = RandomizedPca::fit(view, k, 6, 4, 42).expect("subnormal rpca");
            assert_eq!(fit.total_variance, 0.0, "2^-1030 {layout}: tv underflow");
            for j in 0..k {
                assert!(
                    fit.singular_values[j].is_finite() && fit.singular_values[j] > 0.0,
                    "2^-1030 {layout}: sv[{j}]={}",
                    fit.singular_values[j]
                );
                let sv_unscaled = scale_by_pow2_exp(fit.singular_values[j], 1030);
                let sv_rel =
                    (sv_unscaled - exact0.singular_values[j]).abs() / exact0.singular_values[0];
                assert!(
                    sv_rel < 1e-11,
                    "2^-1030 {layout}: sv[{j}] rel err={sv_rel:.3e}"
                );
                let evr_err =
                    (fit.explained_variance_ratio[j] - exact0.explained_variance_ratio[j]).abs();
                assert!(
                    evr_err < 1e-11,
                    "2^-1030 {layout}: evr[{j}] err={evr_err:.3e}"
                );
            }
            let sub_err =
                subspace_projector_err(fit.components.as_ref(), exact0.components.as_ref());
            assert!(
                sub_err < 1e-11,
                "2^-1030 {layout}: subspace err={sub_err:.3e}"
            );
            assert!(validate_finite_mat("subnormal scores", fit.scores.as_ref()).is_ok());
            assert!(validate_finite_mat("subnormal loadings", fit.loadings.as_ref()).is_ok());
        }
    }

    #[test]
    fn rpca_ill_conditioned_rank_deficient_constant_and_full_k() {
        // 1. Ill-conditioned spectrum (kappa = 1e8): Gram condition gate must fall back to
        // un-squared Direct HMT and preserve small singular value sigma_4 = 1e-8.
        let (n, p, k) = (200, 16, 4);
        let mut rng = SoRng::seed(707);
        let raw_u = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let raw_v = Mat::from_fn(p, p, |_, _| rng.standard_normal());
        let u_orth = so_linalg::ordered_q_columns(raw_u.as_ref(), 0..p, None).expect("U");
        let v_orth = so_linalg::ordered_q_columns(raw_v.as_ref(), 0..p, None).expect("V");
        let sigmas = [
            1.0, 1e-2, 1e-5, 1e-8, 1e-13, 1e-13, 1e-13, 1e-13, 1e-14, 1e-14, 1e-14, 1e-14, 1e-14,
            1e-14, 1e-14, 1e-14,
        ];
        let mut x_ill = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            for j in 0..p {
                let mut acc = 0.0_f64;
                for r in 0..p {
                    acc += u_orth[(i, r)] * sigmas[r] * v_orth[(j, r)];
                }
                x_ill[(i, j)] = acc;
            }
        }
        let exact_ill = Pca::fit(x_ill.as_ref(), k, false).expect("exact ill");
        let rpca_ill = RandomizedPca::fit(x_ill.as_ref(), k, 8, 4, 42).expect("rpca ill");
        for j in 0..k {
            let abs_err = (rpca_ill.singular_values[j] - exact_ill.singular_values[j]).abs();
            assert!(
                abs_err < 1e-11,
                "ill-conditioned sv[{j}] abs err={abs_err:.3e}"
            );
        }
        let s3_rel = (rpca_ill.singular_values[3] - exact_ill.singular_values[3]).abs()
            / exact_ill.singular_values[3];
        assert!(
            s3_rel < 1e-4,
            "ill-conditioned smallest retained sv[3] corrupted (rel={s3_rel:.3e})"
        );

        // 2. Rank-deficient matrix with constant nonzero columns, zero column, and duplicates.
        let mut x_rd = Mat::<f64>::zeros(200, 10);
        for i in 0..200 {
            let f0 = rng.standard_normal();
            let f1 = rng.standard_normal();
            let f2 = rng.standard_normal();
            x_rd[(i, 0)] = 3.0 * f0;
            x_rd[(i, 1)] = 2.0 * f1;
            x_rd[(i, 2)] = 1.5 * f2;
            x_rd[(i, 3)] = 42.0; // constant nonzero
            x_rd[(i, 4)] = -1.0e6; // large negative constant
            x_rd[(i, 5)] = 0.0; // all zero
            x_rd[(i, 6)] = x_rd[(i, 0)] + x_rd[(i, 1)]; // collinear
            x_rd[(i, 7)] = -2.0 * x_rd[(i, 2)]; // collinear
            x_rd[(i, 8)] = 0.5 * x_rd[(i, 0)]; // collinear
            x_rd[(i, 9)] = 7.0; // constant nonzero
        }
        let exact_rd = Pca::fit(x_rd.as_ref(), 6, false).expect("exact rd");
        let rpca_rd = RandomizedPca::fit(x_rd.as_ref(), 6, 4, 4, 42).expect("rpca rd");
        for j in 0..3 {
            assert!(
                (rpca_rd.singular_values[j] - exact_rd.singular_values[j]).abs() < 1e-11,
                "rank-deficient signal sv[{j}] mismatch"
            );
        }
        for j in 3..6 {
            assert!(
                rpca_rd.singular_values[j].abs() < 1e-11,
                "rank-deficient null sv[{j}]={}",
                rpca_rd.singular_values[j]
            );
        }
        assert!(ortho_err(rpca_rd.components.as_ref()) < 1e-12);

        // 3. All-zero and all-constant matrices.
        for &val in &[0.0_f64, 1.0e7] {
            let x_const = Mat::from_fn(20, 5, |_, _| val);
            let fit = RandomizedPca::fit(x_const.as_ref(), 3, 2, 2, 11).expect("const rpca");
            assert_eq!(fit.total_variance, 0.0);
            assert_eq!(fit.singular_values, vec![0.0; 3]);
            assert_eq!(fit.explained_variance_ratio, vec![0.0; 3]);
            assert!(ortho_err(fit.components.as_ref()) < 1e-12);
            for &m in &fit.mean {
                assert!((m - val).abs() <= 1e-12 * val.abs().max(1.0));
            }
        }

        // 4. k == min(n, p) on both tall and wide matrices.
        let (row_t, _) = make_low_rank_data(150, 12, 12, 0.2, 808);
        let xt = mat_ref_row_major(&row_t, 150, 12).expect("tall full-k");
        let exact_t = Pca::fit(xt, 12, false).expect("exact tall full-k");
        let rpca_t = RandomizedPca::fit(xt, 12, 4, 4, 42).expect("rpca tall full-k");
        assert_matches_exact_pca(xt, &rpca_t, &exact_t, 1e-11, 1e-11, "k==min(n,p) tall");
        let ratio_sum: f64 = rpca_t.explained_variance_ratio.iter().sum();
        assert!((ratio_sum - 1.0).abs() < 1e-12);
        let rec = rpca_t
            .inverse_transform(rpca_t.scores.as_ref())
            .expect("recon tall full-k");
        let rec_diff = mat_sub(rec.as_ref(), xt).expect("rec diff");
        assert!(frobenius_norm(rec_diff.as_ref()).expect("rec norm") < 1e-10);

        // For wide centered X_c (12 x 40) with k == min(n, p) == 12, centering constrains
        // rank(X_c) <= n - 1 = 11, so sigma_12 == 0 and the 12th singular vector lies in the
        // 29D nullspace (non-unique); the leading 11D row-space projector is unique.
        let (row_w, _) = make_low_rank_data(12, 40, 12, 0.2, 909);
        let xw = mat_ref_row_major(&row_w, 12, 40).expect("wide full-k");
        let exact_w = Pca::fit(xw, 12, false).expect("exact wide full-k");
        let rpca_w = RandomizedPca::fit(xw, 12, 4, 4, 42).expect("rpca wide full-k");
        let sv_scale_w = exact_w.singular_values[0].max(1.0);
        for j in 0..12 {
            assert!(
                (rpca_w.singular_values[j] - exact_w.singular_values[j]).abs()
                    <= 1e-11 * sv_scale_w,
                "k==min(n,p) wide: sv[{j}] mismatch"
            );
            assert!(
                (rpca_w.explained_variance_ratio[j] - exact_w.explained_variance_ratio[j]).abs()
                    <= 1e-11,
                "k==min(n,p) wide: evr[{j}] mismatch"
            );
        }
        assert!(
            rpca_w.singular_values[11].abs() <= 1e-11 * sv_scale_w,
            "k==min(n,p) wide: 12th sv of centered 12x40 matrix must be zero"
        );
        assert!(ortho_err(rpca_w.components.as_ref()) < 1e-12);
        let sub_err_w = subspace_projector_err(
            rpca_w
                .components
                .as_ref()
                .subcols(0, 11)
                .expect("rpca active cols"),
            exact_w
                .components
                .as_ref()
                .subcols(0, 11)
                .expect("exact active cols"),
        );
        assert!(
            sub_err_w < 1e-11,
            "k==min(n,p) wide active 11D subspace err={sub_err_w:.3e}"
        );
        let ratio_sum_w: f64 = rpca_w.explained_variance_ratio.iter().sum();
        assert!((ratio_sum_w - 1.0).abs() < 1e-12);
        let rec_w = rpca_w
            .inverse_transform(rpca_w.scores.as_ref())
            .expect("recon wide full-k");
        let rec_diff_w = mat_sub(rec_w.as_ref(), xw).expect("rec diff wide");
        assert!(frobenius_norm(rec_diff_w.as_ref()).expect("rec norm wide") < 1e-10);
    }

    fn assert_rpca_bit_identical(a: &RandomizedPca, b: &RandomizedPca, label: &str) {
        assert_eq!(
            a.total_variance.to_bits(),
            b.total_variance.to_bits(),
            "{label}: tv"
        );
        for j in 0..a.n_features {
            assert_eq!(
                a.mean[j].to_bits(),
                b.mean[j].to_bits(),
                "{label}: mean[{j}]"
            );
        }
        for j in 0..a.n_components {
            assert_eq!(
                a.singular_values[j].to_bits(),
                b.singular_values[j].to_bits(),
                "{label}: sv[{j}]"
            );
            assert_eq!(
                a.explained_variance[j].to_bits(),
                b.explained_variance[j].to_bits(),
                "{label}: ev[{j}]"
            );
            assert_eq!(
                a.explained_variance_ratio[j].to_bits(),
                b.explained_variance_ratio[j].to_bits(),
                "{label}: evr[{j}]"
            );
        }
        let ac = mat_to_row_major(a.components.as_ref());
        let bc = mat_to_row_major(b.components.as_ref());
        assert_eq!(
            ac.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: components"
        );
        let as_ = mat_to_row_major(a.scores.as_ref());
        let bs_ = mat_to_row_major(b.scores.as_ref());
        assert_eq!(
            as_.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bs_.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: scores"
        );
        let al = mat_to_row_major(a.loadings.as_ref());
        let bl = mat_to_row_major(b.loadings.as_ref());
        assert_eq!(
            al.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            bl.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: loadings"
        );
    }

    #[test]
    fn rpca_determinism_1t_equals_4t_and_nan_inf_rejection() {
        // Test 0-ULP bit-for-bit equality between sequential (1T) and parallel (4T) paths
        // across Gram C/F-order, Direct HMT (n_iter=0), and shifted explicit-centering paths.
        let (n, p, k) = (1200, 32, 6);
        let (row_data, col_data) = make_low_rank_data(n, p, k, 0.2, 1010);
        let row_shifted: Vec<f64> = row_data.iter().map(|&v| v + 1.0e7).collect();

        let cases: [(&str, MatRef<'_, f64>, usize); 4] = [
            (
                "gram C-order",
                mat_ref_row_major(&row_data, n, p).expect("row"),
                4,
            ),
            (
                "gram F-order",
                mat_ref_col_major(&col_data, n, p).expect("col"),
                4,
            ),
            (
                "direct q=0 C-order",
                mat_ref_row_major(&row_data, n, p).expect("row"),
                0,
            ),
            (
                "shifted explicit C-order",
                mat_ref_row_major(&row_shifted, n, p).expect("shifted"),
                4,
            ),
        ];
        for (label, view, q) in cases {
            let seq = RandomizedPca::fit_impl(view, k, 8, q, 42, false).expect("1T fit");
            let par = RandomizedPca::fit_impl(view, k, 8, q, 42, true).expect("par fit");
            assert_rpca_bit_identical(&seq, &par, label);
        }

        // NaN, +Inf, -Inf rejection on both C-order and F-order layouts (first, middle, last row).
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for pos in [0_usize, 13 * 8 + 3, 29 * 8 + 7] {
                let mut row_bad = vec![1.0_f64; 30 * 8];
                row_bad[pos] = bad;
                let view_c = mat_ref_row_major(&row_bad, 30, 8).expect("bad row");
                assert!(
                    matches!(
                        RandomizedPca::fit(view_c, 3, 2, 2, 42),
                        Err(SoError::NonFiniteInput { .. })
                    ),
                    "C-order failed to reject {bad} at {pos}"
                );
                let mut col_bad = vec![1.0_f64; 30 * 8];
                col_bad[pos] = bad;
                let view_f = mat_ref_col_major(&col_bad, 30, 8).expect("bad col");
                assert!(
                    matches!(
                        RandomizedPca::fit(view_f, 3, 2, 2, 42),
                        Err(SoError::NonFiniteInput { .. })
                    ),
                    "F-order failed to reject {bad} at {pos}"
                );
            }
        }

        // Invalid dimensions and n_components bounds.
        let one_row = Mat::from_fn(1, 4, |_, j| j as f64);
        assert!(matches!(
            RandomizedPca::fit(one_row.as_ref(), 1, 0, 1, 1),
            Err(SoError::InsufficientObservations { .. })
        ));
        let ok = Mat::from_fn(10, 4, |i, j| (i + j) as f64);
        assert!(matches!(
            RandomizedPca::fit(ok.as_ref(), 0, 2, 2, 1),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            RandomizedPca::fit(ok.as_ref(), 5, 2, 2, 1),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn pca_fit_with_config_uncentered_constant_col_zero_pad_and_layouts() {
        // 1. Default config matches Pca::fit identically across RowMajor and ColMajor.
        let n = 10usize;
        let p = 4usize;
        let mut raw = Vec::with_capacity(n * p);
        for i in 0..n {
            let t = i as f64;
            raw.push(1.0 + 0.5 * t);
            raw.push(2.0 - 0.3 * t + 0.1 * (t * t));
            raw.push((0.7 * t).sin() + 3.0);
            raw.push((0.4 * t).cos() - 1.5);
        }
        let x_rm = mat_ref_row_major(&raw, n, p).expect("row major");
        let x_cm = Mat::from_fn(n, p, |i, j| raw[i * p + j]);

        let fit_legacy = Pca::fit(x_cm.as_ref(), 3, false).expect("legacy");
        let fit_cfg_cm = Pca::fit_with_config(
            x_cm.as_ref(),
            &PcaConfig {
                n_components: Some(3),
                ..PcaConfig::default()
            },
        )
        .expect("cfg cm");
        let fit_cfg_rm = Pca::fit_with_config(
            x_rm,
            &PcaConfig {
                n_components: Some(3),
                ..PcaConfig::default()
            },
        )
        .expect("cfg rm");
        assert!(fit_cfg_cm.center);
        assert_eq!(fit_legacy.singular_values, fit_cfg_cm.singular_values);
        for j in 0..3 {
            assert!((fit_cfg_cm.singular_values[j] - fit_cfg_rm.singular_values[j]).abs() < 1e-13);
            for i in 0..p {
                assert!(
                    (fit_cfg_cm.components[(i, j)] - fit_cfg_rm.components[(i, j)]).abs() < 1e-13
                );
            }
        }

        // 2. Uncentered PCA (center = false, standardize = false and true) + exact roundtrip.
        for std_flag in [false, true] {
            let fit_uc = Pca::fit_with_config(
                x_rm,
                &PcaConfig {
                    n_components: None,
                    center: false,
                    standardize: std_flag,
                    zero_pad_rank_deficient: false,
                    ..PcaConfig::default()
                },
            )
            .expect("uncentered");
            assert!(!fit_uc.center);
            assert_eq!(fit_uc.mean, vec![0.0; p]);
            if std_flag {
                assert!((fit_uc.total_variance - (p as f64)).abs() < 1e-12);
            }
            let scores = fit_uc.transform(x_rm).expect("transform");
            let recon = fit_uc.inverse_transform(scores.as_ref()).expect("inv");
            for i in 0..n {
                for j in 0..p {
                    assert!((recon[(i, j)] - x_rm[(i, j)]).abs() < 1e-11);
                }
            }
        }

        // 3. Exact constant-column zeroing: 0.3 repeated must produce exact 0.0 singular value
        //    and zero component entry on the constant feature (no 1e-17 dust).
        let x_const = Mat::from_fn(9, 3, |i, j| match j {
            0 => (i as f64) + 1.0,
            1 => 0.3_f64,
            _ => (i as f64 * 0.5).sin(),
        });
        let fit_c = Pca::fit_with_config(
            x_const.as_ref(),
            &PcaConfig {
                n_components: Some(3),
                center: true,
                standardize: false,
                zero_pad_rank_deficient: true,
                ..PcaConfig::default()
            },
        )
        .expect("const col");
        assert_eq!(fit_c.mean[1], 0.3_f64);
        assert_eq!(fit_c.singular_values[2], 0.0);
        assert_eq!(fit_c.explained_variance[2], 0.0);
        assert_eq!(fit_c.explained_variance_ratio[2], 0.0);
        for r in 0..3 {
            assert_eq!(fit_c.components[(r, 2)], 0.0);
        }
        assert!(fit_c.components[(1, 0)].abs() <= 1e-15);
        assert!(fit_c.components[(1, 1)].abs() <= 1e-15);

        // Standardizing a constant column still returns Err(InvalidInput).
        assert!(matches!(
            Pca::fit_with_config(
                x_const.as_ref(),
                &PcaConfig {
                    n_components: Some(2),
                    center: true,
                    standardize: true,
                    zero_pad_rank_deficient: false,
                    ..PcaConfig::default()
                },
            ),
            Err(SoError::InvalidInput(_))
        ));

        // 4. Wide rank-deficient matrix (n = 3 < p = 5): strict rejects k = 5, zero_pad allows k = 5.
        let x_wide = Mat::from_fn(3, 5, |i, j| {
            ((i + 1) * (j + 2)) as f64 + (i as f64).powi(2) * (j as f64)
        });
        assert!(matches!(
            Pca::fit_with_config(
                x_wide.as_ref(),
                &PcaConfig {
                    n_components: Some(5),
                    center: true,
                    standardize: false,
                    zero_pad_rank_deficient: false,
                    ..PcaConfig::default()
                },
            ),
            Err(SoError::InvalidInput(_))
        ));
        let fit_pad = Pca::fit_with_config(
            x_wide.as_ref(),
            &PcaConfig {
                n_components: Some(5),
                center: true,
                standardize: false,
                zero_pad_rank_deficient: true,
                ..PcaConfig::default()
            },
        )
        .expect("zero pad wide");
        assert_eq!(fit_pad.n_components, 5);
        assert_eq!(fit_pad.components.shape(), (5, 5));
        assert_eq!(fit_pad.scores.shape(), (3, 5));
        // Centered 3x5 has max rank 2, so columns 2, 3, 4 must be exact 0.0.
        for j in 2..5 {
            assert_eq!(fit_pad.singular_values[j], 0.0);
            assert_eq!(fit_pad.explained_variance[j], 0.0);
            assert_eq!(fit_pad.explained_variance_ratio[j], 0.0);
            for r in 0..5 {
                assert_eq!(fit_pad.components[(r, j)], 0.0);
                assert_eq!(fit_pad.loadings[(r, j)], 0.0);
            }
            for r in 0..3 {
                assert_eq!(fit_pad.scores[(r, j)], 0.0);
            }
        }
        let evr_sum: f64 = fit_pad.explained_variance_ratio.iter().sum();
        assert!((evr_sum - 1.0).abs() < 1e-13);

        // 5. All-constant matrix with zero_pad_rank_deficient = true yields all-zero spectra cleanly.
        let x_all_const = Mat::from_fn(4, 3, |_, j| (j as f64) + 0.3);
        let fit_zero = Pca::fit_with_config(
            x_all_const.as_ref(),
            &PcaConfig {
                n_components: Some(3),
                center: true,
                standardize: false,
                zero_pad_rank_deficient: true,
                ..PcaConfig::default()
            },
        )
        .expect("all const");
        assert_eq!(fit_zero.total_variance, 0.0);
        assert_eq!(fit_zero.singular_values, vec![0.0; 3]);
        assert_eq!(fit_zero.explained_variance_ratio, vec![0.0; 3]);
    }

    #[test]
    fn adr005_weighted_pca_frequency_analytic_sampling_omit_layouts_and_refusals() {
        use so_stats::WeightedStatsConfig;

        // Explicit default guard: NEVER inherit MissingPolicy::Propagate.
        let def = PcaConfig::default();
        assert_eq!(def.weights, Weights::Uniform);
        assert_eq!(def.missing, MissingPolicy::Raise);
        let legacy_json = r#"{"n_components":2,"center":true,"standardize":false,"zero_pad_rank_deficient":false}"#;
        let parsed: PcaConfig = serde_json::from_str(legacy_json).expect("legacy PcaConfig JSON");
        assert_eq!(parsed.weights, Weights::Uniform);
        assert_eq!(parsed.missing, MissingPolicy::Raise);

        // 6-row fixture where row 5 has w_5 = 0 with extreme outlier values.
        let n = 6usize;
        let p = 3usize;
        let raw_rm = [
            1.2, 0.4, -0.8, //
            2.1, 1.3, 0.5, //
            2.9, 1.9, -0.2, //
            4.2, 3.1, 1.4, //
            5.1, 3.7, 0.9, //
            -1.0e5, 2.0e5, -3.0e5,
        ];
        let x_rm = mat_ref_row_major(&raw_rm, n, p).expect("rm");
        let x_cm = Mat::from_fn(n, p, |i, j| raw_rm[i * p + j]);
        let fw = [2.0, 1.0, 3.0, 2.0, 1.0, 0.0];
        let aw = [0.5, 1.5, 2.0, 0.8, 1.2, 0.0];
        let pw = [1.5, 0.7, 2.2, 1.1, 0.9, 0.0];

        // 1. Frequency PCA matches expanded Pca::fit(X_expanded) identically (both unstandardized & standardized).
        let mut exp_raw = Vec::new();
        for i in 0..n {
            for _ in 0..(fw[i] as usize) {
                for j in 0..p {
                    exp_raw.push(raw_rm[i * p + j]);
                }
            }
        }
        let n_exp = exp_raw.len() / p;
        let x_exp = mat_ref_row_major(&exp_raw, n_exp, p).expect("exp");

        for std_flag in [false, true] {
            let fit_exp = Pca::fit(x_exp, p, std_flag).expect("expanded pca");
            let fit_fw_rm = Pca::fit_with_config(
                x_rm,
                &PcaConfig {
                    n_components: Some(p),
                    center: true,
                    standardize: std_flag,
                    zero_pad_rank_deficient: false,
                    weights: Weights::frequency(fw.to_vec()).expect("fw"),
                    missing: MissingPolicy::Raise,
                },
            )
            .expect("fw pca rm");
            let fit_fw_cm = Pca::fit_with_config(
                x_cm.as_ref(),
                &PcaConfig {
                    n_components: Some(p),
                    center: true,
                    standardize: std_flag,
                    zero_pad_rank_deficient: false,
                    weights: Weights::frequency(fw.to_vec()).expect("fw"),
                    missing: MissingPolicy::Raise,
                },
            )
            .expect("fw pca cm");

            assert_eq!(fit_fw_rm.n_obs, n);
            assert_eq!(fit_fw_rm.n_obs_raw, n);
            assert_eq!(fit_fw_rm.n_active, 5);
            assert_eq!(fit_fw_rm.n_eff, 9.0);
            assert_eq!(fit_fw_rm.weight_kind, WeightKind::Frequency);
            assert!(fit_fw_rm.kept_rows.is_none());

            for j in 0..p {
                assert!((fit_fw_rm.mean[j] - fit_exp.mean[j]).abs() < 1e-13);
                assert!((fit_fw_rm.scale[j] - fit_exp.scale[j]).abs() < 1e-13);
                assert!(
                    (fit_fw_rm.explained_variance[j] - fit_exp.explained_variance[j]).abs() < 1e-13
                );
                assert!((fit_fw_rm.singular_values[j] - fit_exp.singular_values[j]).abs() < 1e-13);
                assert!(
                    (fit_fw_rm.explained_variance[j] - fit_fw_cm.explained_variance[j]).abs()
                        < 1e-14
                );
                for i in 0..p {
                    assert!(
                        (fit_fw_rm.components[(i, j)] - fit_exp.components[(i, j)]).abs() < 1e-12
                    );
                    assert!((fit_fw_rm.loadings[(i, j)] - fit_exp.loadings[(i, j)]).abs() < 1e-12);
                }
            }

            // Observation scores match transform(X_train) for ALL rows including zero-weight row 5,
            // and active rows match expanded scores identically.
            let tr = fit_fw_rm.transform(x_rm).expect("transform");
            for i in 0..n {
                for j in 0..p {
                    assert!(fit_fw_rm.scores[(i, j)].is_finite());
                    assert!((fit_fw_rm.scores[(i, j)] - tr[(i, j)]).abs() < 1e-11);
                }
            }
            let mut exp_row = 0usize;
            for i in 0..5 {
                for _ in 0..(fw[i] as usize) {
                    for j in 0..p {
                        assert!(
                            (fit_fw_rm.scores[(i, j)] - fit_exp.scores[(exp_row, j)]).abs() < 1e-12
                        );
                    }
                    exp_row += 1;
                }
            }
        }

        // 2. Analytic & Sampling:
        //    - Explained variance matches eigenvalues of WeightedStatsConfig::cov_matrix / corr_matrix
        //    - 0-ULP dyadic (8.0 * w) invariance, < 1e-13 for 7.5 * w and 1e120 * w
        //    - Zero-weight row exclusion invariance vs 5-row active-only fit
        let x_active_5 = mat_ref_row_major(&raw_rm[..5 * p], 5, p).expect("5 rows");
        for is_sampling in [false, true] {
            let w_raw = if is_sampling { &pw } else { &aw };
            let make_w = |scale: f64, len: usize| -> Weights {
                let vals: Vec<f64> = w_raw[..len].iter().map(|&v| v * scale).collect();
                if is_sampling {
                    Weights::sampling(vals).expect("pw")
                } else {
                    Weights::analytic(vals).expect("aw")
                }
            };

            let fit_base = Pca::fit_with_config(
                x_rm,
                &PcaConfig {
                    n_components: Some(p),
                    standardize: false,
                    weights: make_w(1.0, n),
                    ..PcaConfig::default()
                },
            )
            .expect("base weighted pca");

            // Eigenvalues of weighted covariance matrix == explained_variance.
            let wcov = WeightedStatsConfig::new()
                .with_weights(make_w(1.0, n))
                .cov_matrix(x_rm)
                .expect("wcov");
            let eig = SymEigSolver::factor(wcov.as_ref()).expect("symeig");
            let mut evals: Vec<f64> = eig.eigenvalues().to_vec();
            evals.sort_by(|a, b| b.total_cmp(a));
            for j in 0..p {
                assert!((fit_base.explained_variance[j] - evals[j]).abs() < 1e-13);
            }

            // Dead zero-weight outlier row invariance vs 5-row fit.
            let fit_5 = Pca::fit_with_config(
                x_active_5,
                &PcaConfig {
                    n_components: Some(p),
                    standardize: false,
                    weights: make_w(1.0, 5),
                    ..PcaConfig::default()
                },
            )
            .expect("5-row pca");
            for j in 0..p {
                assert_eq!(fit_base.mean[j].to_bits(), fit_5.mean[j].to_bits());
                assert_eq!(
                    fit_base.explained_variance[j].to_bits(),
                    fit_5.explained_variance[j].to_bits()
                );
                for i in 0..p {
                    assert_eq!(
                        fit_base.components[(i, j)].to_bits(),
                        fit_5.components[(i, j)].to_bits()
                    );
                }
            }

            // Scale invariance: 0-ULP for 8.0 * w, < 1e-13 for 7.5 * w and 1e120 * w.
            for &factor in &[8.0_f64, 7.5, 1e120] {
                let fit_sc = Pca::fit_with_config(
                    x_rm,
                    &PcaConfig {
                        n_components: Some(p),
                        standardize: false,
                        weights: make_w(factor, n),
                        ..PcaConfig::default()
                    },
                )
                .expect("scaled pca");
                for j in 0..p {
                    if factor == 8.0 {
                        assert_eq!(
                            fit_sc.explained_variance[j].to_bits(),
                            fit_base.explained_variance[j].to_bits()
                        );
                        assert_eq!(
                            fit_sc.singular_values[j].to_bits(),
                            fit_base.singular_values[j].to_bits()
                        );
                        for i in 0..p {
                            assert_eq!(
                                fit_sc.components[(i, j)].to_bits(),
                                fit_base.components[(i, j)].to_bits()
                            );
                        }
                    } else {
                        assert!(
                            (fit_sc.explained_variance[j] - fit_base.explained_variance[j]).abs()
                                < 1e-13
                        );
                        for i in 0..p {
                            assert!(
                                (fit_sc.components[(i, j)] - fit_base.components[(i, j)]).abs()
                                    < 1e-13
                            );
                        }
                    }
                }
            }
        }

        // 3. MissingPolicy::Omit drops NaN rows in X and weights atomically, matching direct clean fit.
        let mut na_raw = raw_rm.to_vec();
        na_raw[p] = f64::NAN; // drop row 1 via X
        let x_na = mat_ref_row_major(&na_raw, n, p).expect("x_na");
        let w_na = Weights::Analytic(vec![0.5, 1.5, 2.0, f64::NAN, 1.2, 0.0]); // also drop row 3 via w
        let fit_omit = Pca::fit_with_config(
            x_na,
            &PcaConfig {
                n_components: Some(2),
                weights: w_na,
                missing: MissingPolicy::Omit,
                ..PcaConfig::default()
            },
        )
        .expect("omit pca");
        assert_eq!(fit_omit.n_obs_raw, 6);
        assert_eq!(fit_omit.n_obs, 4);
        assert_eq!(fit_omit.n_active, 3);
        assert_eq!(fit_omit.kept_rows.as_deref(), Some(&[0usize, 2, 4, 5][..]));
        let clean_raw: Vec<f64> = [0usize, 2, 4, 5]
            .iter()
            .flat_map(|&r| &raw_rm[r * p..(r + 1) * p])
            .copied()
            .collect();
        let fit_clean = Pca::fit_with_config(
            mat_ref_row_major(&clean_raw, 4, p).expect("clean"),
            &PcaConfig {
                n_components: Some(2),
                weights: Weights::analytic(vec![0.5, 2.0, 1.2, 0.0]).expect("w_clean"),
                ..PcaConfig::default()
            },
        )
        .expect("clean pca");
        for j in 0..2 {
            assert_eq!(
                fit_omit.explained_variance[j].to_bits(),
                fit_clean.explained_variance[j].to_bits()
            );
        }

        // 4. Mandatory refusals:
        //    - MissingPolicy::Propagate -> InvalidInput
        assert!(matches!(
            Pca::fit_with_config(
                x_rm,
                &PcaConfig {
                    missing: MissingPolicy::Propagate,
                    ..PcaConfig::default()
                }
            ),
            Err(SoError::InvalidInput(_))
        ));
        //    - ±Inf in X or weights under ALL policies -> NonFiniteInput
        let mut inf_raw = raw_rm.to_vec();
        inf_raw[2 * p + 1] = f64::INFINITY;
        let x_inf = mat_ref_row_major(&inf_raw, n, p).expect("x_inf");
        let w_inf = Weights::Analytic(vec![1.0, f64::NEG_INFINITY, 1.0, 1.0, 1.0, 1.0]);
        for pol in [
            MissingPolicy::Raise,
            MissingPolicy::Omit,
            MissingPolicy::Propagate,
        ] {
            assert!(matches!(
                Pca::fit_with_config(
                    x_inf,
                    &PcaConfig {
                        missing: pol,
                        ..PcaConfig::default()
                    }
                ),
                Err(SoError::NonFiniteInput { .. })
            ));
            assert!(matches!(
                Pca::fit_with_config(
                    x_rm,
                    &PcaConfig {
                        weights: w_inf.clone(),
                        missing: pol,
                        ..PcaConfig::default()
                    }
                ),
                Err(SoError::NonFiniteInput { name, index: 1 }) if name == "weights"
            ));
        }
        //    - Fractional Frequency -> InvalidInput
        assert!(matches!(
            Pca::fit_with_config(
                x_rm,
                &PcaConfig {
                    weights: Weights::Frequency(vec![1.0, 1.5, 2.0, 1.0, 1.0, 0.0]),
                    ..PcaConfig::default()
                }
            ),
            Err(SoError::InvalidInput(_))
        ));
        //    - All-zero retained weights after Omit -> InvalidInput
        let mut drop_pos = raw_rm.to_vec();
        for r in 0..5 {
            drop_pos[r * p] = f64::NAN;
        }
        assert!(matches!(
            Pca::fit_with_config(
                mat_ref_row_major(&drop_pos, n, p).expect("drop_pos"),
                &PcaConfig {
                    weights: Weights::analytic(aw.to_vec()).expect("aw"),
                    missing: MissingPolicy::Omit,
                    ..PcaConfig::default()
                }
            ),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn adr005_weighted_pca_shift_1e16_extreme_308_and_subnormal_regressions() {
        // 1. S2 counterexample 1: +1e16 shifted Frequency PCA must match expanded Uniform scores
        //    with exact zero weighted score sum and scores == transform(X_train).
        let x_sh_raw = [
            1.0e16,
            1.0, //
            1.0e16 + 2.0,
            2.5, //
            1.0e16 + 6.0,
            1.5, //
            1.0e16 + 8.0,
            4.0,
        ];
        let fw = [1.0, 1.0, 1.0, 2.0];
        let x_sh = mat_ref_row_major(&x_sh_raw, 4, 2).expect("x_sh");
        let mut exp_raw = Vec::new();
        for i in 0..4 {
            for _ in 0..(fw[i] as usize) {
                exp_raw.push(x_sh_raw[2 * i]);
                exp_raw.push(x_sh_raw[2 * i + 1]);
            }
        }
        let x_exp = mat_ref_row_major(&exp_raw, 5, 2).expect("x_exp");

        let fit_exp = Pca::fit(x_exp, 2, false).expect("exp pca");
        let fit_fw = Pca::fit_with_config(
            x_sh,
            &PcaConfig {
                n_components: Some(2),
                weights: Weights::frequency(fw.to_vec()).expect("fw"),
                ..PcaConfig::default()
            },
        )
        .expect("fw pca");
        let tr_fw = fit_fw.transform(x_sh).expect("tr_fw");
        for k in 0..2 {
            assert!((fit_fw.explained_variance[k] - fit_exp.explained_variance[k]).abs() < 1e-13);
            let mut w_score_sum = 0.0_f64;
            for i in 0..4 {
                w_score_sum += fw[i] * fit_fw.scores[(i, k)];
                assert!(
                    (fit_fw.scores[(i, k)] - tr_fw[(i, k)]).abs() < 1e-13,
                    "scores vs transform mismatch at ({i},{k})"
                );
            }
            assert!(
                w_score_sum.abs() < 1e-12,
                "weighted score sum non-zero for k={k}: {w_score_sum}"
            );
            // Match expanded row scores identically (rows 0,1,2,3 -> exp rows 0,1,2,3&4).
            for i in 0..4 {
                assert!(
                    (fit_fw.scores[(i, k)] - fit_exp.scores[(i, k)]).abs() < 1e-12,
                    "Frequency vs expanded score mismatch at ({i},{k}): {} vs {}",
                    fit_fw.scores[(i, k)],
                    fit_exp.scores[(i, k)]
                );
            }
        }

        // 2. S2 counterexample 2: near-f64::MAX standardized PCA [-1.2e308, 1.5e308, 1.5e308]
        //    must produce finite O(1) scores matching downscaled [-1.2, 1.5, 1.5] identically.
        let x_unit_raw = [-1.2_f64, 1.5, 1.5, -1.2, 1.5, 1.5];
        let x_huge_raw: Vec<f64> = x_unit_raw.iter().map(|&v| v * 1.0e308).collect();
        let x_unit = mat_ref_row_major(&x_unit_raw, 3, 2).expect("x_unit");
        let x_huge = mat_ref_row_major(&x_huge_raw, 3, 2).expect("x_huge");

        for w in [
            Weights::Uniform,
            Weights::analytic(vec![1.0, 1.0, 1.0]).expect("aw"),
            Weights::sampling(vec![0.5, 1.5, 2.0]).expect("pw"),
        ] {
            let fit_ref = Pca::fit_with_config(
                x_unit,
                &PcaConfig {
                    n_components: Some(2),
                    center: true,
                    standardize: true,
                    weights: w.clone(),
                    ..PcaConfig::default()
                },
            )
            .expect("unit std pca");
            let fit_big = Pca::fit_with_config(
                x_huge,
                &PcaConfig {
                    n_components: Some(2),
                    center: true,
                    standardize: true,
                    weights: w,
                    ..PcaConfig::default()
                },
            )
            .expect("huge std pca");
            assert!((fit_big.total_variance - 2.0).abs() < 1e-12);
            let tr_big = fit_big.transform(x_huge).expect("tr_big");
            for j in 0..2 {
                assert!(fit_big.explained_variance[j].is_finite());
                assert!(
                    (fit_big.explained_variance[j] - fit_ref.explained_variance[j]).abs() < 1e-12
                );
                // Symmetric 2-feature correlation matrix has |v[0, j]| == |v[1, j]| == 1/sqrt(2),
                // so allow global column sign alignment while enforcing exact scores == transform.
                let col_sign = if (0..3)
                    .map(|i| (fit_big.scores[(i, j)] - fit_ref.scores[(i, j)]).abs())
                    .fold(0.0_f64, f64::max)
                    <= (0..3)
                        .map(|i| (fit_big.scores[(i, j)] + fit_ref.scores[(i, j)]).abs())
                        .fold(0.0_f64, f64::max)
                {
                    1.0
                } else {
                    -1.0
                };
                for i in 0..3 {
                    assert!(fit_big.scores[(i, j)].is_finite());
                    assert!(
                        (fit_big.scores[(i, j)] - col_sign * fit_ref.scores[(i, j)]).abs() < 1e-12
                    );
                    assert!((fit_big.scores[(i, j)] - tr_big[(i, j)]).abs() < 1e-12);
                }
            }
        }

        // 3. S1 counterexamples inside weighted PCA: cancellation mean + subnormal standardized PCA.
        let x_can_raw = [1.0e16, 1.0, -1.0e16, 2.0, 1.0, 4.0, 3.0, 5.0];
        let x_can = mat_ref_row_major(&x_can_raw, 4, 2).expect("x_can");
        let fit_can_fw = Pca::fit_with_config(
            x_can,
            &PcaConfig {
                n_components: Some(2),
                weights: Weights::frequency(vec![1.0; 4]).expect("fw1"),
                ..PcaConfig::default()
            },
        )
        .expect("can fw pca");
        assert_eq!(fit_can_fw.mean[0], 1.0);

        let x_sub_raw = [
            f64::from_bits(20),
            f64::from_bits(30),
            f64::from_bits(40),
            f64::from_bits(90),
            f64::from_bits(100),
            f64::from_bits(60),
        ];
        let x_up_raw: Vec<f64> = x_sub_raw
            .iter()
            .map(|&v| scale_by_pow2_exp(v, 512))
            .collect();
        let w_sub = Weights::analytic(vec![0.3, 0.7, 1.1]).expect("w_sub");
        let fit_sub = Pca::fit_with_config(
            mat_ref_row_major(&x_sub_raw, 3, 2).expect("x_sub"),
            &PcaConfig {
                n_components: Some(2),
                standardize: true,
                weights: w_sub.clone(),
                ..PcaConfig::default()
            },
        )
        .expect("sub pca");
        let fit_up = Pca::fit_with_config(
            mat_ref_row_major(&x_up_raw, 3, 2).expect("x_up"),
            &PcaConfig {
                n_components: Some(2),
                standardize: true,
                weights: w_sub,
                ..PcaConfig::default()
            },
        )
        .expect("up pca");
        for j in 0..2 {
            assert_eq!(
                fit_sub.explained_variance[j].to_bits(),
                fit_up.explained_variance[j].to_bits()
            );
            for i in 0..3 {
                assert_eq!(
                    fit_sub.scores[(i, j)].to_bits(),
                    fit_up.scores[(i, j)].to_bits()
                );
            }
        }
    }
}
