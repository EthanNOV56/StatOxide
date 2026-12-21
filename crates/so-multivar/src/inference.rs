//! Multivariate hypothesis testing, discriminant analysis, Gaussian mixture models,
//! and high-dimensional covariance & sparse precision estimation.
//!
//! Includes:
//! - [`hotelling_t2_1samp`] & [`hotelling_t2_2samp`]: exact Hotelling's $T^2$ tests with $F$-distribution p-values
//! - [`manova`]: one-way MANOVA via exact eigenvalues of $E^{-1} H$ returning Pillai's Trace,
//!   Wilks' $\Lambda$, Hotelling–Lawley Trace, and Roy's Largest Root with $F$-tests
//! - [`box_m_test`]: Box's $M$ test for homogeneity of covariance matrices
//! - [`mardia_normality_test`] & [`henze_zirkler_test`]: multivariate normality tests
//! - [`LdaModel`] & [`QdaModel`]: regularized linear & quadratic discriminant analysis
//! - [`GaussianMixture`]: $k$-means++ seeded multi-start EM with log-space responsibilities,
//!   four covariance structures (`Full`, `Tied`, `Diag`, `Spherical`), AIC, BIC, and ICL
//! - [`ledoit_wolf_cov`], [`oas_cov`], and [`graphical_lasso`]: analytical shrinkage covariances
//!   and Friedman–Hastie–Tibshirani sparse inverse covariance estimation

use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_negative, validate_positive,
    validate_probability,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{
    CholeskySolver, Col, LowRankPlusDiag, Mat, MatMut, MatRef, Par, ProductWorkspace, SymEigSolver,
    column_dot, dd_add_with_err, gram_xtx_with_par, inf_norm, l2_norm, map_error,
    mat_axpy_in_place, mat_max_abs, mat_ref_col_major, mat_ref_row_major, mat_scal_in_place,
    mirror_lower_to_upper_in_place, pow2_exponent, scale_by_pow2_exp, solve_lower_in_place,
    sterbenz_anchor, syr_into, trace, two_sum, validate_finite_mat,
};
use so_special::{NeumaierSum, logsumexp, norm_sf};
use so_stats::cov_matrix;

use crate::utils::{
    HALF_LN_2PI, aic_bic, cholesky_with_jitter, column_means_and_stds, safe_gram_xtx, serde_mat,
    serde_vec_mat, symmetrize, validate_data_mat, validate_square_symmetric,
};

// ============================================================================
// 1. Hotelling's T^2 Tests
// ============================================================================

/// Result of a one-sample or two-sample Hotelling's $T^2$ test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotellingResult {
    /// Hotelling's $T^2$ statistic.
    pub t2_stat: f64,
    /// Exact equivalent $F$-statistic.
    pub f_stat: f64,
    /// Numerator degrees of freedom ($p$).
    pub df1: f64,
    /// Denominator degrees of freedom ($n - p$ or $n_1 + n_2 - p - 1$).
    pub df2: f64,
    /// Exact upper-tail $F$-distribution p-value.
    pub p_value: f64,
    /// Mean difference vector ($\bar{x} - \mu_0$ or $\bar{x}_1 - \bar{x}_2$).
    pub mean_diff: Vec<f64>,
}

/// Per-column Sterbenz-anchored, power-of-two equilibrated statistics for Hotelling's $T^2$.
struct HotellingColEquil {
    e_px: Vec<i32>,
    anchors: Vec<f64>,
    e_shift: Vec<i32>,
    inv_scales: Vec<f64>,
    use_mul_inv: Vec<bool>,
    means_u: Vec<f64>,
    is_const: Vec<bool>,
    const_vals: Vec<f64>,
    simple_fast: bool,
}

impl HotellingColEquil {
    #[inline]
    fn shift_scale_entry(&self, val: f64, j: usize) -> f64 {
        let shifted = if self.e_px[j] == 0 {
            val - self.anchors[j]
        } else {
            val * POW2_NEG_512 - self.anchors[j]
        };
        if self.use_mul_inv[j] {
            shifted * self.inv_scales[j]
        } else {
            scale_by_pow2_exp(shifted, -self.e_shift[j])
        }
    }

    #[inline]
    fn center_scale_entry(&self, val: f64, j: usize) -> f64 {
        if self.is_const[j] {
            return 0.0;
        }
        if self.simple_fast {
            val * self.inv_scales[j] - self.means_u[j]
        } else {
            self.shift_scale_entry(val, j) - self.means_u[j]
        }
    }

    #[inline]
    fn col_exp(&self, j: usize) -> i32 {
        self.e_shift[j] - self.e_px[j]
    }

    #[inline]
    fn mean_u_parts(&self, j: usize, e_pool: i32) -> (f64, f64) {
        if self.is_const[j] {
            (scale_by_pow2_exp(self.const_vals[j], -e_pool), 0.0)
        } else {
            let a_u = scale_by_pow2_exp(self.anchors[j], -self.e_px[j] - e_pool);
            let d_u = scale_by_pow2_exp(self.means_u[j], self.col_exp(j) - e_pool);
            (a_u, d_u)
        }
    }

    #[inline]
    fn fallback_mean(&self, j: usize) -> f64 {
        if self.is_const[j] {
            self.const_vals[j]
        } else {
            let anchor_unscaled = scale_by_pow2_exp(self.anchors[j], -self.e_px[j]);
            let delta_unscaled = scale_by_pow2_exp(self.means_u[j], self.col_exp(j));
            anchor_unscaled + delta_unscaled
        }
    }
}

fn fill_hotelling_native_tile_buf(
    x: MatRef<'_, f64>,
    params: &HotellingColEquil,
    t0: usize,
    t1: usize,
    dst: &mut [f64],
) -> bool {
    let p = x.ncols();
    let t_rows = t1 - t0;

    if let Some((src, row_stride)) = x.try_strided_row_major() {
        if params.simple_fast {
            let inv_scales = &params.inv_scales;
            let means_u = &params.means_u;
            for local_i in 0..t_rows {
                let s_row = &src[(t0 + local_i) * row_stride..(t0 + local_i) * row_stride + p];
                let d_row = &mut dst[local_i * p..(local_i + 1) * p];
                for ((o, &xv), (&inv_s, &mu)) in d_row
                    .iter_mut()
                    .zip(s_row.iter())
                    .zip(inv_scales.iter().zip(means_u.iter()))
                {
                    *o = xv * inv_s - mu;
                }
            }
        } else {
            for local_i in 0..t_rows {
                let s_row = &src[(t0 + local_i) * row_stride..(t0 + local_i) * row_stride + p];
                let d_row = &mut dst[local_i * p..(local_i + 1) * p];
                for (j, (o, &xv)) in d_row.iter_mut().zip(s_row.iter()).enumerate() {
                    *o = params.center_scale_entry(xv, j);
                }
            }
        }
        true
    } else if let Some((src, col_stride)) = x.try_strided_col_major() {
        if params.simple_fast {
            let inv_scales = &params.inv_scales;
            let means_u = &params.means_u;
            for j in 0..p {
                let s_col = &src[j * col_stride + t0..j * col_stride + t1];
                let d_col = &mut dst[j * t_rows..(j + 1) * t_rows];
                let inv_s = inv_scales[j];
                let mu = means_u[j];
                for (o, &xv) in d_col.iter_mut().zip(s_col.iter()) {
                    *o = xv * inv_s - mu;
                }
            }
        } else {
            for j in 0..p {
                let d_col = &mut dst[j * t_rows..(j + 1) * t_rows];
                if params.is_const[j] {
                    d_col.fill(0.0);
                    continue;
                }
                let s_col = &src[j * col_stride + t0..j * col_stride + t1];
                for (o, &xv) in d_col.iter_mut().zip(s_col.iter()) {
                    *o = params.center_scale_entry(xv, j);
                }
            }
        }
        false
    } else {
        for j in 0..p {
            let d_col = &mut dst[j * t_rows..(j + 1) * t_rows];
            if params.is_const[j] {
                d_col.fill(0.0);
                continue;
            }
            for (local_i, o) in d_col.iter_mut().enumerate() {
                *o = params.center_scale_entry(x[(t0 + local_i, j)], j);
            }
        }
        false
    }
}

/// Fused single-validation, layout-aware, per-column equilibrated `(means, SSCP)` helper for
/// Hotelling's one- and two-sample tests (zero full-$n \times p$ centered allocation).
fn compute_hotelling_sample_stats(
    context: &str,
    x: MatRef<'_, f64>,
) -> SoResult<(HotellingColEquil, Mat<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let (col_min, col_max, col_sum) = scan_col_min_max_sum(context, x)?;

    let mut e_px = vec![0_i32; p];
    let mut anchors = vec![0.0_f64; p];
    let mut e_shift = vec![0_i32; p];
    let mut inv_scales = vec![1.0_f64; p];
    let mut use_mul_inv = vec![true; p];
    let mut means_u = vec![0.0_f64; p];
    let mut is_const = vec![false; p];
    let mut const_vals = vec![0.0_f64; p];
    let mut twopass_cols = Vec::new();

    let mut any_non_const = false;
    let mut any_const = false;
    let mut any_px = false;
    let mut any_anchored = false;
    let mut all_use_mul_inv = true;

    for j in 0..p {
        if col_min[j] == col_max[j] {
            is_const[j] = true;
            const_vals[j] = col_min[j];
            any_const = true;
            continue;
        }
        any_non_const = true;
        let max_abs_j = col_min[j].abs().max(col_max[j].abs());
        let px_j = if max_abs_j > 1.0e300 {
            e_px[j] = -512;
            any_px = true;
            POW2_NEG_512
        } else {
            1.0
        };
        let lo = col_min[j] * px_j;
        let hi = col_max[j] * px_j;
        let anchor = sterbenz_anchor(lo, hi);
        anchors[j] = anchor;
        if anchor != 0.0 {
            any_anchored = true;
        }
        let span = (hi - anchor) - (lo - anchor);
        let exp_j = pow2_exponent(span);
        e_shift[j] = exp_j;
        let mul_ok = (-1000..=1000).contains(&exp_j);
        use_mul_inv[j] = mul_ok;
        if mul_ok {
            inv_scales[j] = scale_by_pow2_exp(1.0, -exp_j);
        } else {
            all_use_mul_inv = false;
        }
        let col_abs = lo.abs().max(hi.abs());
        let needs_twopass = e_px[j] != 0
            || anchor != 0.0
            || !mul_ok
            || !col_sum[j].is_finite()
            || col_abs > 16.0 * span;
        if needs_twopass {
            twopass_cols.push(j);
        } else {
            means_u[j] = (col_sum[j] * inv_scales[j]) / nf;
        }
    }

    let simple_fast = !any_const && !any_px && !any_anchored && all_use_mul_inv;
    let mut params = HotellingColEquil {
        e_px,
        anchors,
        e_shift,
        inv_scales,
        use_mul_inv,
        means_u,
        is_const,
        const_vals,
        simple_fast,
    };

    if !any_non_const {
        return Ok((params, Mat::<f64>::zeros(p, p)));
    }

    if !twopass_cols.is_empty() {
        let k_tp = twopass_cols.len();
        if let Some((src, row_stride)) = x.try_strided_row_major() {
            let mut s1: Vec<NeumaierSum> = (0..k_tp).map(|_| NeumaierSum::new()).collect();
            for i in 0..n {
                let row = &src[i * row_stride..i * row_stride + p];
                for (slot, &j) in s1.iter_mut().zip(twopass_cols.iter()) {
                    slot.add(params.shift_scale_entry(row[j], j));
                }
            }
            let m0: Vec<f64> = s1.iter().map(|acc| acc.sum() / nf).collect();
            let mut s2: Vec<NeumaierSum> = (0..k_tp).map(|_| NeumaierSum::new()).collect();
            for i in 0..n {
                let row = &src[i * row_stride..i * row_stride + p];
                for ((slot, &j), &mj) in s2.iter_mut().zip(twopass_cols.iter()).zip(m0.iter()) {
                    slot.add(params.shift_scale_entry(row[j], j) - mj);
                }
            }
            for ((&j, &mj), acc) in twopass_cols.iter().zip(m0.iter()).zip(s2.iter()) {
                params.means_u[j] = mj + acc.sum() / nf;
            }
        } else if let Some((src, col_stride)) = x.try_strided_col_major() {
            for &j in &twopass_cols {
                let col = &src[j * col_stride..j * col_stride + n];
                let mut s1 = NeumaierSum::new();
                for &v in col {
                    s1.add(params.shift_scale_entry(v, j));
                }
                let m0 = s1.sum() / nf;
                let mut s2 = NeumaierSum::new();
                for &v in col {
                    s2.add(params.shift_scale_entry(v, j) - m0);
                }
                params.means_u[j] = m0 + s2.sum() / nf;
            }
        } else {
            for &j in &twopass_cols {
                let mut s1 = NeumaierSum::new();
                for i in 0..n {
                    s1.add(params.shift_scale_entry(x[(i, j)], j));
                }
                let m0 = s1.sum() / nf;
                let mut s2 = NeumaierSum::new();
                for i in 0..n {
                    s2.add(params.shift_scale_entry(x[(i, j)], j) - m0);
                }
                params.means_u[j] = m0 + s2.sum() / nf;
            }
        }
    }

    let sscp_u = if p <= 128 && n >= 512 {
        let n_chunks = if n >= 2048 {
            8
        } else if n >= 1024 {
            4
        } else {
            2
        };
        let tile_base = (16_384 / p.max(1)).clamp(256, 512);
        let buf_cap = tile_base + 255;

        let partials: Vec<SoResult<Mat<f64>>> = (0..n_chunks)
            .into_par_iter()
            .map(|idx| {
                let (c_start, c_end) = chunk_bounds(n, n_chunks, idx);
                let mut tile_buf = vec![0.0_f64; buf_cap * p];
                let mut local_gram = Mat::<f64>::zeros(p, p);
                let mut t0 = c_start;
                while t0 < c_end {
                    let rem = c_end - t0;
                    let t_rows = if rem <= buf_cap { rem } else { tile_base };
                    let t1 = t0 + t_rows;
                    let is_rm = fill_hotelling_native_tile_buf(
                        x,
                        &params,
                        t0,
                        t1,
                        &mut tile_buf[..t_rows * p],
                    );
                    let slice = &tile_buf[..t_rows * p];
                    let tile_ref = if is_rm {
                        mat_ref_row_major(slice, t_rows, p)?
                    } else {
                        mat_ref_col_major(slice, t_rows, p)?
                    };
                    let g_tile = safe_gram_xtx_with_par(tile_ref, Par::Seq)?;
                    mat_axpy_in_place(1.0, g_tile.as_ref(), local_gram.as_mut())?;
                    t0 = t1;
                }
                Ok(local_gram)
            })
            .collect();

        let mut total = Mat::<f64>::zeros(p, p);
        for part in partials {
            let g_part = part?;
            mat_axpy_in_place(1.0, g_part.as_ref(), total.as_mut())?;
        }
        total
    } else {
        let tile_base = if n <= 512 {
            n
        } else {
            (16_384 / p.max(1)).clamp(128, 512)
        };
        let buf_cap = if n <= 512 { n } else { tile_base + 127 };
        let use_seq = p <= 64;
        let mut tile_buf = vec![0.0_f64; buf_cap * p];
        if n <= buf_cap {
            let is_rm = fill_hotelling_native_tile_buf(x, &params, 0, n, &mut tile_buf[..n * p]);
            let slice = &tile_buf[..n * p];
            let tile_ref = if is_rm {
                mat_ref_row_major(slice, n, p)?
            } else {
                mat_ref_col_major(slice, n, p)?
            };
            if use_seq {
                safe_gram_xtx_with_par(tile_ref, Par::Seq)?
            } else {
                safe_gram_xtx(tile_ref)?
            }
        } else {
            let mut total = Mat::<f64>::zeros(p, p);
            let mut t0 = 0usize;
            while t0 < n {
                let rem = n - t0;
                let t_rows = if rem <= buf_cap { rem } else { tile_base };
                let t1 = t0 + t_rows;
                let is_rm =
                    fill_hotelling_native_tile_buf(x, &params, t0, t1, &mut tile_buf[..t_rows * p]);
                let slice = &tile_buf[..t_rows * p];
                let tile_ref = if is_rm {
                    mat_ref_row_major(slice, t_rows, p)?
                } else {
                    mat_ref_col_major(slice, t_rows, p)?
                };
                let g_tile = if use_seq {
                    safe_gram_xtx_with_par(tile_ref, Par::Seq)?
                } else {
                    safe_gram_xtx(tile_ref)?
                };
                mat_axpy_in_place(1.0, g_tile.as_ref(), total.as_mut())?;
                t0 = t1;
            }
            total
        }
    };

    Ok((params, sscp_u))
}

/// Cancellation-free two-limb (106-bit) difference between two means represented in
/// $2^{e_{\text{pool}}}$-normalized coordinates, returning `(diff_unscaled, diff_u)`.
fn hotelling_diff_two_limb(
    a1_u: f64,
    d1_u: f64,
    a2_u: f64,
    d2_u: f64,
    e_pool: i32,
    fallback_m1: f64,
    fallback_m2: f64,
) -> SoResult<(f64, f64)> {
    if a1_u.is_finite()
        && a2_u.is_finite()
        && d1_u.is_finite()
        && d2_u.is_finite()
        && a1_u.abs().max(a2_u.abs()) <= 1.0e300
        && d1_u.abs().max(d2_u.abs()) <= 1.0e300
    {
        let (u1_hi, u1_lo) = two_sum(a1_u, d1_u);
        let (u2_hi, u2_lo) = two_sum(a2_u, d2_u);
        let ((du_hi, du_lo), _) = dd_add_with_err(u1_hi, u1_lo, -u2_hi, -u2_lo)?;
        let diff_u = du_hi + du_lo;
        let diff = scale_by_pow2_exp(diff_u, e_pool);
        if !diff.is_finite() {
            return Err(SoError::NumericalInstability(
                "Hotelling mean difference overflows f64 range".to_owned(),
            ));
        }
        Ok((diff, diff_u))
    } else {
        let diff = fallback_m1 - fallback_m2;
        if !diff.is_finite() {
            return Err(SoError::NumericalInstability(
                "Hotelling mean difference overflows f64 range".to_owned(),
            ));
        }
        let diff_u = scale_by_pow2_exp(diff, -e_pool);
        Ok((diff, diff_u))
    }
}

/// One-sample Hotelling's $T^2$ test of $H_0: \mu = \mu_0$ on an $n \times p$ sample matrix.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n \le p$, [`SoError::DimensionMismatch`]
/// if `mu0.len() != x.ncols()`, [`SoError::SingularMatrix`] if the sample covariance matrix
/// is singular, or [`SoError::NonFiniteInput`] on non-finite values.
pub fn hotelling_t2_1samp(x: MatRef<'_, f64>, mu0: &[f64]) -> SoResult<HotellingResult> {
    if x.ncols() < 1 {
        return Err(SoError::InvalidInput(format!(
            "hotelling_t2_1samp: need at least 1 column(s), got {}",
            x.ncols()
        )));
    }
    if x.nrows() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "hotelling_t2_1samp".to_owned(),
            required: 2,
            actual: x.nrows(),
        });
    }
    let n = x.nrows();
    let p = x.ncols();
    if mu0.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "hotelling_t2_1samp mu0".to_owned(),
            expected: p,
            actual: mu0.len(),
        });
    }
    validate_finite_slice("mu0", mu0)?;
    if n <= p {
        return Err(SoError::InsufficientObservations {
            context: "hotelling_t2_1samp (need n > p)".to_owned(),
            required: p + 1,
            actual: n,
        });
    }

    let (stats, mut s_u) = compute_hotelling_sample_stats("hotelling_t2_1samp", x)?;
    if stats.is_const.iter().any(|&c| c) {
        return Err(SoError::SingularMatrix(
            "hotelling_t2_1samp: sample covariance matrix is singular".to_owned(),
        ));
    }

    let inv_df = 1.0 / ((n - 1) as f64);
    mat_scal_in_place(inv_df, s_u.as_mut())?;
    symmetrize(&mut s_u)?;

    let chol = if p <= 128 {
        CholeskySolver::factor_with_par(s_u.as_ref(), Par::Seq)?
    } else {
        CholeskySolver::factor(s_u.as_ref())?
    };

    let mut diff = Vec::with_capacity(p);
    let mut diff_u = Vec::with_capacity(p);
    for (j, &m0) in mu0.iter().enumerate() {
        let e_col = stats.col_exp(j);
        let (a1_u, d1_u) = stats.mean_u_parts(j, e_col);
        let a2_u = scale_by_pow2_exp(m0, -e_col);
        let (d_unscaled, d_norm) =
            hotelling_diff_two_limb(a1_u, d1_u, a2_u, 0.0, e_col, stats.fallback_mean(j), m0)?;
        diff.push(d_unscaled);
        diff_u.push(d_norm);
    }

    let nf = n as f64;
    let pf = p as f64;
    let df1 = pf;
    let df2 = (n - p) as f64;
    let (t2_stat, f_stat, p_value) = if diff_u.iter().any(|v| !v.is_finite()) {
        (f64::INFINITY, f64::INFINITY, 0.0)
    } else {
        let l = chol.lower_factor();
        solve_lower_in_place(l, &mut diff_u)?;
        let z_norm = l2_norm(&diff_u);
        let quad = z_norm * z_norm;
        let t2 = (nf * quad).max(0.0);
        let f_val = (df2 / (pf * (nf - 1.0))) * t2;
        let p_val = if f_val.is_finite() {
            FisherF::new(df1, df2)?.sf(f_val)
        } else {
            0.0
        };
        (t2, f_val, p_val)
    };

    Ok(HotellingResult {
        t2_stat,
        f_stat,
        df1,
        df2,
        p_value,
        mean_diff: diff,
    })
}

/// Two-sample pooled-covariance Hotelling's $T^2$ test of $H_0: \mu_1 = \mu_2$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if column counts differ,
/// [`SoError::InsufficientObservations`] if $n_1 < 2$, $n_2 < 2$, or $n_1 + n_2 - 2 \le p$,
/// [`SoError::SingularMatrix`] if the pooled covariance matrix is singular, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn hotelling_t2_2samp(x1: MatRef<'_, f64>, x2: MatRef<'_, f64>) -> SoResult<HotellingResult> {
    if x1.ncols() < 1 {
        return Err(SoError::InvalidInput(format!(
            "hotelling_t2_2samp x1: need at least 1 column(s), got {}",
            x1.ncols()
        )));
    }
    if x1.nrows() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "hotelling_t2_2samp x1".to_owned(),
            required: 2,
            actual: x1.nrows(),
        });
    }
    if x2.ncols() < 1 {
        return Err(SoError::InvalidInput(format!(
            "hotelling_t2_2samp x2: need at least 1 column(s), got {}",
            x2.ncols()
        )));
    }
    if x2.nrows() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "hotelling_t2_2samp x2".to_owned(),
            required: 2,
            actual: x2.nrows(),
        });
    }
    let n1 = x1.nrows();
    let n2 = x2.nrows();
    let p = x1.ncols();
    if x2.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "hotelling_t2_2samp columns".to_owned(),
            expected: p,
            actual: x2.ncols(),
        });
    }
    if n1 + n2 <= p + 1 {
        return Err(SoError::InsufficientObservations {
            context: "hotelling_t2_2samp (need n1 + n2 > p + 1)".to_owned(),
            required: p + 2,
            actual: n1 + n2,
        });
    }

    let (s1, sscp1_u) = compute_hotelling_sample_stats("hotelling_t2_2samp x1", x1)?;
    let (s2, sscp2_u) = compute_hotelling_sample_stats("hotelling_t2_2samp x2", x2)?;

    let mut r1 = vec![0.0_f64; p];
    let mut r2 = vec![0.0_f64; p];
    let mut diff = Vec::with_capacity(p);
    let mut diff_u = Vec::with_capacity(p);

    for j in 0..p {
        let e_pool = match (s1.is_const[j], s2.is_const[j]) {
            (false, false) => s1.col_exp(j).max(s2.col_exp(j)),
            (false, true) => s1.col_exp(j),
            (true, false) => s2.col_exp(j),
            (true, true) => {
                return Err(SoError::SingularMatrix(
                    "hotelling_t2_2samp: pooled covariance matrix is singular".to_owned(),
                ));
            }
        };
        if !s1.is_const[j] {
            r1[j] = scale_by_pow2_exp(1.0, s1.col_exp(j) - e_pool);
        }
        if !s2.is_const[j] {
            r2[j] = scale_by_pow2_exp(1.0, s2.col_exp(j) - e_pool);
        }
        let (a1_u, d1_u) = s1.mean_u_parts(j, e_pool);
        let (a2_u, d2_u) = s2.mean_u_parts(j, e_pool);
        let (d_unscaled, d_norm) = hotelling_diff_two_limb(
            a1_u,
            d1_u,
            a2_u,
            d2_u,
            e_pool,
            s1.fallback_mean(j),
            s2.fallback_mean(j),
        )?;
        diff.push(d_unscaled);
        diff_u.push(d_norm);
    }

    let denom = (n1 + n2 - 2) as f64;
    let inv_denom = 1.0 / denom;
    let mut s_pool_u = Mat::<f64>::zeros(p, p);
    for j in 0..p {
        let r1j = r1[j];
        let r2j = r2[j];
        for i in j..p {
            let v = (r1[i] * r1j * sscp1_u[(i, j)] + r2[i] * r2j * sscp2_u[(i, j)]) * inv_denom;
            s_pool_u[(i, j)] = v;
            s_pool_u[(j, i)] = v;
        }
    }

    let chol = if p <= 128 {
        CholeskySolver::factor_with_par(s_pool_u.as_ref(), Par::Seq)?
    } else {
        CholeskySolver::factor(s_pool_u.as_ref())?
    };

    let n1f = n1 as f64;
    let n2f = n2 as f64;
    let pf = p as f64;
    let df1 = pf;
    let df2 = (n1 + n2 - p - 1) as f64;
    let (t2_stat, f_stat, p_value) = if diff_u.iter().any(|v| !v.is_finite()) {
        (f64::INFINITY, f64::INFINITY, 0.0)
    } else {
        let l = chol.lower_factor();
        solve_lower_in_place(l, &mut diff_u)?;
        let z_norm = l2_norm(&diff_u);
        let quad = z_norm * z_norm;
        let t2 = ((n1f * n2f) / (n1f + n2f) * quad).max(0.0);
        let f_val = (df2 / (pf * denom)) * t2;
        let p_val = if f_val.is_finite() {
            FisherF::new(df1, df2)?.sf(f_val)
        } else {
            0.0
        };
        (t2, f_val, p_val)
    };

    Ok(HotellingResult {
        t2_stat,
        f_stat,
        df1,
        df2,
        p_value,
        mean_diff: diff,
    })
}

// ============================================================================
// 2. One-Way MANOVA
// ============================================================================

/// One of the four classical MANOVA multivariate test statistics and its $F$-test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManovaStat {
    /// Multivariate statistic value (Pillai $V$, Wilks $\Lambda$, Hotelling–Lawley $U$, or Roy $\theta$).
    pub value: f64,
    /// Exact or approximate $F$-statistic.
    pub f_stat: f64,
    /// Numerator degrees of freedom.
    pub df1: f64,
    /// Denominator degrees of freedom.
    pub df2: f64,
    /// Upper-tail $F$-distribution p-value.
    pub p_value: f64,
}

/// Complete one-way MANOVA result containing hypothesis/error SSCP matrices, eigenvalues of
/// $E^{-1} H$, and all four classical multivariate tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManovaResult {
    /// Total number of observations $N$.
    pub n_obs: usize,
    /// Number of response variables $p$.
    pub n_vars: usize,
    /// Number of distinct groups $g$.
    pub n_groups: usize,
    /// Hypothesis degrees of freedom $\nu_h = g - 1$.
    pub df_hypothesis: usize,
    /// Residual/error degrees of freedom $\nu_e = N - g$.
    pub df_error: usize,
    /// Non-negative eigenvalues of $E^{-1} H$ in descending order.
    pub eigenvalues: Vec<f64>,
    /// Between-groups hypothesis SSCP matrix $H \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub hypothesis_sscp: Mat<f64>,
    /// Within-groups error SSCP matrix $E \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub error_sscp: Mat<f64>,
    /// Pillai–Bartlett trace $V = \sum_{i=1}^s \frac{\lambda_i}{1 + \lambda_i}$.
    pub pillai: ManovaStat,
    /// Wilks' lambda $\Lambda = \prod_{i=1}^s \frac{1}{1 + \lambda_i}$.
    pub wilks: ManovaStat,
    /// Hotelling–Lawley trace $U = \sum_{i=1}^s \lambda_i$.
    pub hotelling_lawley: ManovaStat,
    /// Roy's largest root $\theta = \lambda_1$ (upper-bound $F$-test).
    pub roy: ManovaStat,
}

/// Perform one-way Multivariate Analysis of Variance (MANOVA) on $N \times p$ response matrix
/// `y_mat` grouped by integer labels `groups`.
///
/// Computes exact real non-negative eigenvalues of $E^{-1} H$ via Cholesky whitening
/// $L_E^{-1} H L_E^{-\top}$ and reports Pillai's Trace, Wilks' Lambda, Hotelling–Lawley Trace,
/// and Roy's Largest Root matching R `summary.manova`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `groups.len() != y_mat.nrows()`,
/// [`SoError::InvalidInput`] if fewer than 2 distinct groups exist,
/// [`SoError::InsufficientObservations`] if $\nu_e = N - g < p$,
/// [`SoError::SingularMatrix`] if $E$ is not SPD, or [`SoError::NonFiniteInput`] on non-finite values.
pub fn manova(y_mat: MatRef<'_, f64>, groups: &[usize]) -> SoResult<ManovaResult> {
    validate_data_mat("manova", y_mat, 3, 1)?;
    let n = y_mat.nrows();
    let p = y_mat.ncols();
    if groups.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "manova groups length".to_owned(),
            expected: n,
            actual: groups.len(),
        });
    }

    let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (row, &g) in groups.iter().enumerate() {
        buckets.entry(g).or_default().push(row);
    }
    let n_groups = buckets.len();
    if n_groups < 2 {
        return Err(SoError::InvalidInput(format!(
            "manova requires at least 2 distinct groups, got {n_groups}"
        )));
    }
    let df_h = n_groups - 1;
    let df_e = n - n_groups;
    if df_e < p {
        return Err(SoError::InsufficientObservations {
            context: "manova error degrees of freedom (need N - g >= p)".to_owned(),
            required: n_groups + p,
            actual: n,
        });
    }

    let (overall_mean, _) = column_means_and_stds(y_mat, 1);
    let mut h_mat = Mat::<f64>::zeros(p, p);
    let mut e_mat = Mat::<f64>::zeros(p, p);

    let mut delta = vec![0.0_f64; p];
    for rows in buckets.values() {
        let nk = rows.len() as f64;
        let mut g_mean = vec![0.0_f64; p];
        for &r in rows {
            for (j, slot) in g_mean.iter_mut().enumerate() {
                *slot += y_mat[(r, j)] / nk;
            }
        }
        // Accumulate H += n_k (mean_k - mean)(mean_k - mean)^T
        for j in 0..p {
            delta[j] = g_mean[j] - overall_mean[j];
        }
        if let Err(err) = syr_into(1.0, h_mat.as_mut(), nk, &delta) {
            if matches!(err, SoError::NumericalInstability(_))
                && nk <= 1e100
                && inf_norm(&delta) <= 1e100
            {
                for j in 0..p {
                    let dj = nk * delta[j];
                    for i in 0..p {
                        h_mat[(i, j)] += delta[i] * dj;
                    }
                }
            } else {
                return Err(err);
            }
        }
        // Accumulate E += sum_{r in k} (y_r - mean_k)(y_r - mean_k)^T
        let group_c = Mat::from_fn(rows.len(), p, |idx, j| y_mat[(rows[idx], j)] - g_mean[j]);
        let e_k = safe_gram_xtx(group_c.as_ref())?;
        mat_axpy_in_place(1.0, e_k.as_ref(), e_mat.as_mut())?;
    }
    symmetrize(&mut h_mat)?;
    symmetrize(&mut e_mat)?;

    let spectrum = so_linalg::generalized_eigenvalues(h_mat.as_ref(), e_mat.as_ref())?;
    let mut eigenvalues: Vec<f64> = spectrum.iter().rev().map(|&v| v.max(0.0)).collect();
    let s_rank = p.min(df_h);
    eigenvalues.truncate(p);

    let pf = p as f64;
    let qf = df_h as f64;
    let ef = df_e as f64;
    let sf = s_rank as f64;
    let m_df = 0.5 * ((pf - qf).abs() - 1.0);
    let n_df = 0.5 * (ef - pf - 1.0);

    let eval_f_pval = |f_val: f64, df1: f64, df2: f64, test_name: &str| -> SoResult<f64> {
        if df1 <= 0.0 || df2 <= 0.0 || !df1.is_finite() || !df2.is_finite() {
            return Err(SoError::InsufficientObservations {
                context: format!(
                    "manova {test_name} F-approximation requires positive degrees of freedom (got df1 = {df1:.2}, df2 = {df2:.2})"
                ),
                required: n_groups + p + 1,
                actual: n,
            });
        }
        if f_val.is_finite() {
            Ok(FisherF::new(df1, df2)?.sf(f_val.max(0.0)))
        } else if f_val.is_infinite() && f_val > 0.0 {
            Ok(0.0)
        } else {
            Err(SoError::NumericalInstability(format!(
                "manova {test_name} produced non-finite F-statistic"
            )))
        }
    };

    // 1. Pillai's Trace
    let pillai_val: f64 = eigenvalues[..s_rank].iter().map(|&l| l / (1.0 + l)).sum();
    let pillai_df1 = sf * (2.0 * m_df + sf + 1.0);
    let pillai_df2 = sf * (2.0 * n_df + sf + 1.0);
    let pillai_f = if (sf - pillai_val) > 1e-15 {
        ((2.0 * n_df + sf + 1.0) / (2.0 * m_df + sf + 1.0)) * (pillai_val / (sf - pillai_val))
    } else {
        f64::INFINITY
    };
    let pillai_p = eval_f_pval(pillai_f, pillai_df1, pillai_df2, "Pillai")?;

    // 2. Wilks' Lambda (Rao's F approximation)
    let wilks_val: f64 = eigenvalues[..s_rank]
        .iter()
        .map(|&l| 1.0 / (1.0 + l))
        .product();
    let wilks_df1 = pf * qf;
    let t_den = pf * pf + qf * qf - 5.0;
    let t_rao = if t_den > 0.0 {
        ((pf * pf * qf * qf - 4.0) / t_den).sqrt()
    } else {
        1.0
    };
    let wilks_df2 = (ef - 0.5 * (pf - qf + 1.0)) * t_rao - 0.5 * (pf * qf - 2.0);
    let wilks_f = if wilks_val > 1e-300 {
        let lam_root = wilks_val.powf(1.0 / t_rao);
        ((1.0 - lam_root) / lam_root) * (wilks_df2 / wilks_df1)
    } else {
        f64::INFINITY
    };
    let wilks_p = eval_f_pval(wilks_f, wilks_df1, wilks_df2, "Wilks")?;

    // 3. Hotelling-Lawley Trace (R stats:::HL)
    let hl_val: f64 = eigenvalues[..s_rank].iter().sum();
    let hl_df1 = sf * (2.0 * m_df + sf + 1.0);
    let hl_df2 = 2.0 * (sf * n_df + 1.0);
    let hl_f = if hl_df2 > 0.0 {
        (hl_df2 * hl_val) / (sf * hl_df1)
    } else {
        return Err(SoError::InsufficientObservations {
            context: format!(
                "manova Hotelling-Lawley F-approximation requires positive denominator df (got df2 = {hl_df2:.2}; need N - g >= p + 1 when min(p, g - 1) >= 2)"
            ),
            required: n_groups + p + 1,
            actual: n,
        });
    };
    let hl_p = eval_f_pval(hl_f, hl_df1, hl_df2, "Hotelling-Lawley")?;

    // 4. Roy's Largest Root (upper-bound F-test matching R summary.manova)
    let roy_val = eigenvalues.first().copied().unwrap_or(0.0);
    let r_max = pf.max(qf);
    let roy_df1 = r_max;
    let roy_df2 = ef - r_max + qf;
    let roy_f = if roy_df2 > 0.0 {
        roy_val * (roy_df2 / roy_df1)
    } else {
        return Err(SoError::InsufficientObservations {
            context: format!(
                "manova Roy F-approximation requires positive denominator df (got df2 = {roy_df2:.2})"
            ),
            required: n_groups + p + 1,
            actual: n,
        });
    };
    let roy_p = eval_f_pval(roy_f, roy_df1, roy_df2, "Roy")?;

    Ok(ManovaResult {
        n_obs: n,
        n_vars: p,
        n_groups,
        df_hypothesis: df_h,
        df_error: df_e,
        eigenvalues,
        hypothesis_sscp: h_mat,
        error_sscp: e_mat,
        pillai: ManovaStat {
            value: pillai_val,
            f_stat: pillai_f,
            df1: pillai_df1,
            df2: pillai_df2,
            p_value: pillai_p,
        },
        wilks: ManovaStat {
            value: wilks_val,
            f_stat: wilks_f,
            df1: wilks_df1,
            df2: wilks_df2,
            p_value: wilks_p,
        },
        hotelling_lawley: ManovaStat {
            value: hl_val,
            f_stat: hl_f,
            df1: hl_df1,
            df2: hl_df2,
            p_value: hl_p,
        },
        roy: ManovaStat {
            value: roy_val,
            f_stat: roy_f,
            df1: roy_df1,
            df2: roy_df2,
            p_value: roy_p,
        },
    })
}

// ============================================================================
// 3. Box's M Test, Mardia's Test & Henze–Zirkler MVN Test
// ============================================================================

/// Result of Box's $M$ test for homogeneity of covariance matrices across $g$ groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxMResult {
    /// Box's $M$ log-determinant ratio statistic.
    pub m_stat: f64,
    /// Box's $\chi^2$-corrected statistic $M (1 - c_1)$.
    pub chi2_stat: f64,
    /// $\chi^2$ degrees of freedom $\frac{p(p+1)(g-1)}{2}$.
    pub df: f64,
    /// Upper-tail $\chi^2$ p-value.
    pub p_value: f64,
    /// Box's $F$-approximation statistic.
    pub f_stat: f64,
    /// $F$-approximation numerator df.
    pub f_df1: f64,
    /// $F$-approximation denominator df.
    pub f_df2: f64,
    /// Upper-tail $F$-approximation p-value.
    pub f_p_value: f64,
}

/// Box's $M$ test of $H_0: \Sigma_1 = \dots = \Sigma_g$ across $g \ge 2$ group data matrices.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if fewer than 2 groups are provided,
/// [`SoError::DimensionMismatch`] if groups have differing column counts,
/// [`SoError::InsufficientObservations`] if any group has $n_k \le p$, or
/// [`SoError::SingularMatrix`] if any group covariance matrix is singular.
pub fn box_m_test(groups: &[MatRef<'_, f64>]) -> SoResult<BoxMResult> {
    if groups.len() < 2 {
        return Err(SoError::InvalidInput(format!(
            "box_m_test requires at least 2 groups, got {}",
            groups.len()
        )));
    }
    let p = groups[0].ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "box_m_test: matrices must have at least 1 column".to_owned(),
        ));
    }

    let g = groups.len();
    let mut s_pool = Mat::<f64>::zeros(p, p);
    let mut sum_log_det = 0.0_f64;
    let mut sum_inv_df = 0.0_f64;
    let mut sum_inv_df2 = 0.0_f64;
    let mut total_df = 0usize;

    for (idx, &mat) in groups.iter().enumerate() {
        validate_finite_mat("box_m_test group", mat)?;
        if mat.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: format!("box_m_test group {idx} columns"),
                expected: p,
                actual: mat.ncols(),
            });
        }
        let nk = mat.nrows();
        if nk <= p {
            return Err(SoError::InsufficientObservations {
                context: format!("box_m_test group {idx} (need n_k > p)"),
                required: p + 1,
                actual: nk,
            });
        }
        let s_k = cov_matrix(mat, 1)?;
        let chol_k = CholeskySolver::factor(s_k.as_ref())?;
        let df_k = (nk - 1) as f64;
        sum_log_det += df_k * chol_k.log_det();
        sum_inv_df += 1.0 / df_k;
        sum_inv_df2 += 1.0 / (df_k * df_k);
        total_df += nk - 1;
        mat_axpy_in_place(df_k, s_k.as_ref(), s_pool.as_mut())?;
    }

    let nu = total_df as f64;
    mat_scal_in_place(1.0 / nu, s_pool.as_mut())?;
    symmetrize(&mut s_pool)?;
    let chol_pool = CholeskySolver::factor(s_pool.as_ref())?;
    let m_stat = (nu * chol_pool.log_det() - sum_log_det).max(0.0);

    let pf = p as f64;
    let gf = g as f64;
    let df = 0.5 * pf * (pf + 1.0) * (gf - 1.0);
    let c1 = ((2.0 * pf * pf + 3.0 * pf - 1.0) / (6.0 * (pf + 1.0) * (gf - 1.0)))
        * (sum_inv_df - 1.0 / nu);
    let c2 = (((pf - 1.0) * (pf + 2.0)) / (6.0 * (gf - 1.0))) * (sum_inv_df2 - 1.0 / (nu * nu));

    let chi2_stat = (m_stat * (1.0 - c1)).max(0.0);
    let p_value = ChiSquared::new(df)?.sf(chi2_stat);

    let (f_stat, f_df1, f_df2, f_p_value) = if (c2 - c1 * c1).abs() > 1e-15 {
        let f_df1 = df;
        if c2 > c1 * c1 {
            let f_df2 = (df + 2.0) / (c2 - c1 * c1);
            let b = df / (1.0 - c1 - df / f_df2);
            let f_val = (m_stat / b).max(0.0);
            let fp = FisherF::new(f_df1, f_df2)?.sf(f_val);
            (f_val, f_df1, f_df2, fp)
        } else {
            let f_df2 = (df + 2.0) / (c1 * c1 - c2);
            let b = f_df2 / (1.0 - c1 + 2.0 / f_df2);
            let f_val = if b > m_stat {
                ((f_df2 * m_stat) / (df * (b - m_stat))).max(0.0)
            } else {
                f64::INFINITY
            };
            let fp = if f_val.is_finite() {
                FisherF::new(f_df1, f_df2)?.sf(f_val)
            } else {
                0.0
            };
            (f_val, f_df1, f_df2, fp)
        }
    } else {
        (chi2_stat / df, df, f64::INFINITY, p_value)
    };

    Ok(BoxMResult {
        m_stat,
        chi2_stat,
        df,
        p_value,
        f_stat,
        f_df1,
        f_df2,
        f_p_value,
    })
}

/// Result of Mardia's (1970) multivariate skewness and kurtosis normality test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MardiaTestResult {
    /// Mardia's multivariate skewness $b_{1,p} = \frac{1}{n^2}\sum_{i,j} g_{ij}^3$.
    pub skewness: f64,
    /// $\chi^2$ test statistic for skewness (with small-sample correction when $n < 20$).
    pub skewness_chi2: f64,
    /// Degrees of freedom $\frac{p(p+1)(p+2)}{6}$.
    pub skewness_df: f64,
    /// Upper-tail $\chi^2$ p-value for multivariate skewness.
    pub skewness_p_value: f64,
    /// Mardia's multivariate kurtosis $b_{2,p} = \frac{1}{n}\sum_i g_{ii}^2$.
    pub kurtosis: f64,
    /// Standardized normal $z$-statistic for kurtosis against $\mathbb{E}[b_{2,p}] = p(p+2)$.
    pub kurtosis_z: f64,
    /// Two-sided normal p-value for multivariate kurtosis.
    pub kurtosis_p_value: f64,
}

/// Whiten rows $z_i = L^{-1}(x_i - \bar{x})$ where $S_{\text{ML}} = L L^\top = \frac{1}{n} X_c^\top X_c$.
fn whiten_rows_ml_transposed(context: &str, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let (means, _) = column_means_and_stds(x, 0);
    let s_ml = cov_matrix(x, 0)?;
    let chol = CholeskySolver::factor(s_ml.as_ref()).map_err(|_| {
        SoError::SingularMatrix(format!(
            "{context}: ML sample covariance matrix is singular"
        ))
    })?;
    // Centered transposed p x n so solve_lower_mat whitens all observations in one call
    let xc_t = Mat::from_fn(p, n, |j, i| x[(i, j)] - means[j]);
    chol.solve_lower_mat(xc_t.as_ref())
}

/// Mardia's (1970) multivariate skewness and kurtosis test for multivariate normality.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n \le p + 1$,
/// [`SoError::SingularMatrix`] if the ML covariance matrix is singular, or
/// [`SoError::NonFiniteInput`] on non-finite entries.
pub fn mardia_normality_test(x: MatRef<'_, f64>) -> SoResult<MardiaTestResult> {
    validate_data_mat("mardia_normality_test", x, 3, 1)?;
    let n = x.nrows();
    let p = x.ncols();
    if n <= p + 1 {
        return Err(SoError::InsufficientObservations {
            context: "mardia_normality_test (need n > p + 1)".to_owned(),
            required: p + 2,
            actual: n,
        });
    }

    let z = whiten_rows_ml_transposed("mardia_normality_test", x)?;
    let mut skew_sum = 0.0_f64;
    let mut kurt_sum = 0.0_f64;

    for i in 0..n {
        let g_ii = so_linalg::column_dot(z.as_ref(), i, z.as_ref(), i)?;
        kurt_sum += g_ii * g_ii;
        skew_sum += g_ii * g_ii * g_ii;
        for j in (i + 1)..n {
            let g_ij = so_linalg::column_dot(z.as_ref(), i, z.as_ref(), j)?;
            skew_sum += 2.0 * g_ij * g_ij * g_ij;
        }
    }

    let nf = n as f64;
    let pf = p as f64;
    let skewness = (skew_sum / (nf * nf)).max(0.0);
    let kurtosis = kurt_sum / nf;

    let skewness_df = pf * (pf + 1.0) * (pf + 2.0) / 6.0;
    let skew_factor = if n < 20 {
        let c = ((pf + 1.0) * (nf + 1.0) * (nf + 3.0)) / (nf * ((nf + 1.0) * (pf + 1.0) - 6.0));
        (nf * c) / 6.0
    } else {
        nf / 6.0
    };
    let skewness_chi2 = (skew_factor * skewness).max(0.0);
    let skewness_p_value = ChiSquared::new(skewness_df)?.sf(skewness_chi2);

    let expected_kurt = pf * (pf + 2.0);
    let var_kurt = (8.0 * pf * (pf + 2.0)) / nf;
    let kurtosis_z = (kurtosis - expected_kurt) / var_kurt.sqrt();
    let kurtosis_p_value = (2.0 * norm_sf(kurtosis_z.abs())).clamp(0.0, 1.0);

    Ok(MardiaTestResult {
        skewness,
        skewness_chi2,
        skewness_df,
        skewness_p_value,
        kurtosis,
        kurtosis_z,
        kurtosis_p_value,
    })
}

/// Result of the Henze–Zirkler (1990) affine-invariant multivariate normality test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HenzeZirklerResult {
    /// Henze–Zirkler test statistic $T_\beta \ge 0$.
    pub statistic: f64,
    /// Optimal smoothing bandwidth $\beta$.
    pub beta: f64,
    /// Log-normal null approximation p-value.
    pub p_value: f64,
    /// Null log-normal location parameter $\mu_{\ln}$.
    pub lognorm_mu: f64,
    /// Null log-normal scale parameter $\sigma_{\ln}$.
    pub lognorm_sigma: f64,
}

/// Henze–Zirkler (1990) affine-invariant characteristic-function test of multivariate normality.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n \le p + 1$,
/// [`SoError::SingularMatrix`] if the ML covariance matrix is singular, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn henze_zirkler_test(x: MatRef<'_, f64>) -> SoResult<HenzeZirklerResult> {
    validate_data_mat("henze_zirkler_test", x, 3, 1)?;
    let n = x.nrows();
    let p = x.ncols();
    if n <= p + 1 {
        return Err(SoError::InsufficientObservations {
            context: "henze_zirkler_test (need n > p + 1)".to_owned(),
            required: p + 2,
            actual: n,
        });
    }

    let z = whiten_rows_ml_transposed("henze_zirkler_test", x)?;
    let nf = n as f64;
    let pf = p as f64;
    let beta = (1.0 / SQRT_2) * ((nf * (2.0 * pf + 1.0)) / 4.0).powf(1.0 / (pf + 4.0));
    let b2 = beta * beta;
    let half_b2 = 0.5 * b2;
    let half_b2_over_1pb2 = 0.5 * b2 / (1.0 + b2);

    let mut term1_sum = nf; // diagonal j == k contributes exp(0) = 1
    let mut term2_sum = 0.0_f64;

    for i in 0..n {
        let norm_sq = so_linalg::column_dot(z.as_ref(), i, z.as_ref(), i)?;
        term2_sum += (-half_b2_over_1pb2 * norm_sq).exp();
        for j in (i + 1)..n {
            let mut dist_sq = 0.0_f64;
            for d in 0..p {
                let diff = z[(d, i)] - z[(d, j)];
                dist_sq += diff * diff;
            }
            term1_sum += 2.0 * (-half_b2 * dist_sq).exp();
        }
    }

    let t_stat = (term1_sum / nf - 2.0 * (1.0 + b2).powf(-0.5 * pf) * term2_sum
        + nf * (1.0 + 2.0 * b2).powf(-0.5 * pf))
    .max(0.0);

    // Henze-Zirkler (1990) Eq. (2.10)-(2.11) lognormal null parameters
    let a = 1.0 + 2.0 * b2;
    let mu_hz = 1.0
        - a.powf(-0.5 * pf) * (1.0 + (pf * b2) / a + (pf * (pf + 2.0) * b2 * b2) / (2.0 * a * a));
    let wb = (1.0 + b2) * (1.0 + 3.0 * b2);
    let b4 = b2 * b2;
    let b8 = b4 * b4;
    let var_hz = (2.0 * (1.0 + 4.0 * b2).powf(-0.5 * pf)
        + 2.0
            * a.powf(-pf)
            * (1.0 + (2.0 * pf * b4) / (a * a) + (3.0 * pf * (pf + 2.0) * b8) / (4.0 * a.powi(4)))
        - 4.0
            * wb.powf(-0.5 * pf)
            * (1.0 + (3.0 * pf * b4) / (2.0 * wb) + (pf * (pf + 2.0) * b8) / (2.0 * wb * wb)))
        .max(1e-30);

    let mu_sq = (mu_hz * mu_hz).max(1e-30);
    let lognorm_mu = (mu_sq / (var_hz + mu_sq).sqrt()).ln();
    let lognorm_sigma = (var_hz / mu_sq).ln_1p().sqrt();
    let p_value = if t_stat <= 0.0 {
        1.0
    } else {
        norm_sf((t_stat.ln() - lognorm_mu) / lognorm_sigma).clamp(0.0, 1.0)
    };

    Ok(HenzeZirklerResult {
        statistic: t_stat,
        beta,
        p_value,
        lognorm_mu,
        lognorm_sigma,
    })
}

// ============================================================================
// 4. Linear & Quadratic Discriminant Analysis (LDA & QDA)
// ============================================================================

/// Regularized Linear Discriminant Analysis (shared covariance with optional Ledoit–Wolf-style
/// diagonal shrinkage $\hat{\Sigma} = (1 - \gamma) S_w + \gamma \frac{\operatorname{tr}(S_w)}{p} I_p$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdaModel {
    /// Sorted unique class labels.
    pub classes: Vec<usize>,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Empirical class prior probabilities $\hat{\pi}_k$.
    pub priors: Vec<f64>,
    /// Class means matrix ($K \times p$, row $k$ is $\hat{\mu}_k$).
    #[serde(with = "serde_mat")]
    pub means: Mat<f64>,
    /// Pooled (optionally shrunk) within-class covariance matrix $\hat{\Sigma} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
    /// Linear discriminant weight matrix $W \in \mathbb{R}^{K \times p}$ (row $k$ is $\hat{\Sigma}^{-1}\hat{\mu}_k$).
    #[serde(with = "serde_mat")]
    pub coef: Mat<f64>,
    /// Linear discriminant intercepts $b_k = -\frac{1}{2}\hat{\mu}_k^\top \hat{\Sigma}^{-1}\hat{\mu}_k + \ln\hat{\pi}_k$.
    pub intercept: Vec<f64>,
    /// Shrinkage intensity $\gamma \in [0, 1]$ applied to the pooled covariance.
    pub shrinkage: f64,
}

impl LdaModel {
    /// Fit LDA on $n \times p$ feature matrix `x` and integer class labels `y`.
    ///
    /// Pass `shrinkage = None` (or `Some(0.0)`) for classical unregularized LDA, or
    /// `Some(gamma)` with $\gamma \in [0, 1]$ to shrink $S_w$ toward $\frac{\operatorname{tr}(S_w)}{p} I_p$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`],
    /// [`SoError::InsufficientObservations`], [`SoError::SingularMatrix`], or [`SoError::NonFiniteInput`].
    pub fn fit(x: MatRef<'_, f64>, y: &[usize], shrinkage: Option<f64>) -> SoResult<Self> {
        validate_data_mat("LdaModel::fit", x, 3, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "LdaModel::fit y length".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        let gamma = shrinkage.unwrap_or(0.0);
        validate_probability("LdaModel::shrinkage", gamma)?;

        let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &label) in y.iter().enumerate() {
            buckets.entry(label).or_default().push(i);
        }
        let k_classes = buckets.len();
        if k_classes < 2 {
            return Err(SoError::InvalidInput(format!(
                "LdaModel::fit requires at least 2 classes, got {k_classes}"
            )));
        }
        if n <= k_classes {
            return Err(SoError::InsufficientObservations {
                context: "LdaModel::fit (need n > n_classes)".to_owned(),
                required: k_classes + 1,
                actual: n,
            });
        }

        let classes: Vec<usize> = buckets.keys().copied().collect();
        let mut priors = Vec::with_capacity(k_classes);
        let mut means = Mat::<f64>::zeros(k_classes, p);
        let mut x_centered = Mat::<f64>::zeros(n, p);
        let nf = n as f64;

        for (c_idx, rows) in buckets.values().enumerate() {
            let nk = rows.len() as f64;
            priors.push(nk / nf);
            for &r in rows {
                for j in 0..p {
                    means[(c_idx, j)] += x[(r, j)] / nk;
                }
            }
            for &r in rows {
                for j in 0..p {
                    x_centered[(r, j)] = x[(r, j)] - means[(c_idx, j)];
                }
            }
        }

        let mut sw = safe_gram_xtx(x_centered.as_ref())?;
        let denom = (n - k_classes) as f64;
        mat_scal_in_place(1.0 / denom, sw.as_mut())?;
        let trace_sw = trace(sw.as_ref())?;
        let mu_iso = trace_sw / (p as f64);
        let mut covariance = Mat::from_fn(p, p, |i, j| {
            if i == j {
                (1.0 - gamma) * sw[(i, i)] + gamma * mu_iso
            } else {
                (1.0 - gamma) * sw[(i, j)]
            }
        });
        symmetrize(&mut covariance)?;

        let chol = CholeskySolver::factor(covariance.as_ref())?;
        let means_t = means.as_ref().transpose();
        let w_mat = chol.solve_mat(means_t)?;
        let coef = w_mat.as_ref().transpose().to_owned_mat();
        let mut intercept = Vec::with_capacity(k_classes);
        for (k, &prior_k) in priors.iter().enumerate() {
            let quad = column_dot(means_t, k, w_mat.as_ref(), k)?;
            intercept.push(-0.5 * quad + prior_k.ln());
        }

        Ok(Self {
            classes,
            n_features: p,
            priors,
            means,
            covariance,
            coef,
            intercept,
            shrinkage: gamma,
        })
    }

    /// Compute posterior class probabilities ($m \times K$) using log-space `logsumexp`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "LdaModel::predict_proba columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("LdaModel::predict_proba", x)?;
        let n = x.nrows();
        let k_classes = self.classes.len();
        let mut probs = so_linalg::mat_mul_t(x, self.coef.as_ref())?;
        let mut logits = vec![0.0_f64; k_classes];

        for i in 0..n {
            for (k, l_slot) in logits.iter_mut().enumerate() {
                *l_slot = self.intercept[k] + probs[(i, k)];
                if !l_slot.is_finite() {
                    return Err(SoError::NumericalInstability("LDA logit overflow".into()));
                }
            }
            let lse = logsumexp(&logits);
            for (k, &lg) in logits.iter().enumerate() {
                probs[(i, k)] = (lg - lse).exp();
            }
        }
        Ok(probs)
    }

    /// Predict the highest-posterior class label for each row of `x`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`LdaModel::predict_proba`].
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let probs = self.predict_proba(x)?;
        let mut out = Vec::with_capacity(x.nrows());
        for i in 0..x.nrows() {
            let mut best_k = 0usize;
            let mut best_p = probs[(i, 0)];
            for k in 1..self.classes.len() {
                if probs[(i, k)] > best_p {
                    best_p = probs[(i, k)];
                    best_k = k;
                }
            }
            out.push(self.classes[best_k]);
        }
        Ok(out)
    }
}

/// Regularized Quadratic Discriminant Analysis with class-specific covariances
/// $\hat{\Sigma}_k = (1 - \gamma) S_k + \gamma \frac{\operatorname{tr}(S_k)}{p} I_p$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QdaModel {
    /// Sorted unique class labels.
    pub classes: Vec<usize>,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Empirical class prior probabilities $\hat{\pi}_k$.
    pub priors: Vec<f64>,
    /// Class means matrix ($K \times p$).
    #[serde(with = "serde_mat")]
    pub means: Mat<f64>,
    /// Class-specific regularized covariance matrices.
    #[serde(with = "serde_vec_mat")]
    pub covariances: Vec<Mat<f64>>,
    /// Regularization parameter $\gamma \in [0, 1]$.
    pub reg_param: f64,
}

impl QdaModel {
    /// Fit QDA on $n \times p$ feature matrix `x` and integer class labels `y`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`],
    /// [`SoError::InsufficientObservations`] if any class has fewer than 2 samples,
    /// [`SoError::SingularMatrix`] if any regularized class covariance is not SPD, or
    /// [`SoError::NonFiniteInput`] on non-finite values.
    pub fn fit(x: MatRef<'_, f64>, y: &[usize], reg_param: f64) -> SoResult<Self> {
        validate_data_mat("QdaModel::fit", x, 4, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "QdaModel::fit y length".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        validate_probability("QdaModel::reg_param", reg_param)?;

        let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &label) in y.iter().enumerate() {
            buckets.entry(label).or_default().push(i);
        }
        let k_classes = buckets.len();
        if k_classes < 2 {
            return Err(SoError::InvalidInput(format!(
                "QdaModel::fit requires at least 2 classes, got {k_classes}"
            )));
        }

        let classes: Vec<usize> = buckets.keys().copied().collect();
        let mut priors = Vec::with_capacity(k_classes);
        let mut means = Mat::<f64>::zeros(k_classes, p);
        let mut covariances = Vec::with_capacity(k_classes);
        let nf = n as f64;

        for (c_idx, (&label, rows)) in buckets.iter().enumerate() {
            let nk = rows.len();
            if nk < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("QdaModel::fit class {label}"),
                    required: 2,
                    actual: nk,
                });
            }
            let nkf = nk as f64;
            priors.push(nkf / nf);
            for &r in rows {
                for j in 0..p {
                    means[(c_idx, j)] += x[(r, j)] / nkf;
                }
            }
            let class_c = Mat::from_fn(nk, p, |idx, j| x[(rows[idx], j)] - means[(c_idx, j)]);
            let mut sk = safe_gram_xtx(class_c.as_ref())?;
            let denom = (nk - 1) as f64;
            mat_scal_in_place(1.0 / denom, sk.as_mut())?;
            let tr = trace(sk.as_ref())?;
            let iso = tr / (p as f64);
            let mut reg_sk = Mat::from_fn(p, p, |i, j| {
                if i == j {
                    (1.0 - reg_param) * sk[(i, i)] + reg_param * iso
                } else {
                    (1.0 - reg_param) * sk[(i, j)]
                }
            });
            symmetrize(&mut reg_sk)?;
            // Verify SPD up front
            let _ = CholeskySolver::factor(reg_sk.as_ref())?;
            covariances.push(reg_sk);
        }

        Ok(Self {
            classes,
            n_features: p,
            priors,
            means,
            covariances,
            reg_param,
        })
    }

    /// Compute posterior class probabilities ($m \times K$) via log-space quadratic discriminants.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "QdaModel::predict_proba columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("QdaModel::predict_proba", x)?;
        let n = x.nrows();
        let p = self.n_features;
        let k_classes = self.classes.len();

        let mut chols = Vec::with_capacity(k_classes);
        let mut log_dets = Vec::with_capacity(k_classes);
        for cov in &self.covariances {
            let chol = CholeskySolver::factor(cov.as_ref())?;
            log_dets.push(chol.log_det());
            chols.push(chol);
        }

        let mut probs = Mat::<f64>::zeros(n, k_classes);
        let mut logits = vec![0.0_f64; k_classes];
        let mut diff = vec![0.0_f64; p];

        for i in 0..n {
            for (k, logit_slot) in logits.iter_mut().enumerate() {
                for (j, d_slot) in diff.iter_mut().enumerate() {
                    *d_slot = x[(i, j)] - self.means[(k, j)];
                }
                solve_lower_in_place(chols[k].lower_factor(), &mut diff)?;
                let z_norm = l2_norm(&diff);
                *logit_slot = self.priors[k].ln() - 0.5 * (log_dets[k] + z_norm * z_norm);
            }
            let lse = logsumexp(&logits);
            for (k, &lg) in logits.iter().enumerate() {
                probs[(i, k)] = (lg - lse).exp();
            }
        }
        Ok(probs)
    }

    /// Predict the highest-posterior class label for each row of `x`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`QdaModel::predict_proba`].
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let probs = self.predict_proba(x)?;
        let mut out = Vec::with_capacity(x.nrows());
        for i in 0..x.nrows() {
            let mut best_k = 0usize;
            let mut best_p = probs[(i, 0)];
            for k in 1..self.classes.len() {
                if probs[(i, k)] > best_p {
                    best_p = probs[(i, k)];
                    best_k = k;
                }
            }
            out.push(self.classes[best_k]);
        }
        Ok(out)
    }
}

// ============================================================================
// 5. Gaussian Mixture Models (k-means++ Seeded Log-Space EM + AIC/BIC/ICL)
// ============================================================================

/// Covariance parameterization for [`GaussianMixture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GmmCovType {
    /// Each component has its own unconstrained full $p \times p$ covariance matrix.
    #[default]
    Full,
    /// All components share one tied $p \times p$ covariance matrix.
    Tied,
    /// Each component has its own diagonal covariance matrix.
    Diag,
    /// Each component has its own isotropic spherical variance $\sigma_k^2 I_p$.
    Spherical,
}

/// Configuration for [`GaussianMixture::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GmmConfig {
    /// Maximum EM iterations per restart (default `200`).
    pub max_iter: usize,
    /// Absolute log-likelihood improvement convergence tolerance (default `1e-6`).
    pub tol: f64,
    /// Non-negative diagonal regularization $\epsilon I_p$ ensuring SPD covariances (default `1e-6`).
    pub reg_covar: f64,
    /// Number of deterministic $k$-means++ restarts evaluated in parallel (default `5`).
    pub n_init: usize,
    /// Deterministic PRNG seed for $k$-means++ initialization (default `42`).
    pub seed: u64,
}

impl Default for GmmConfig {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-6,
            reg_covar: 1e-6,
            n_init: 5,
            seed: 42,
        }
    }
}

/// Fitted Gaussian Mixture Model with exact log-likelihood, AIC, BIC, and Integrated
/// Completed Likelihood (ICL).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaussianMixture {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of features $p$.
    pub n_features: usize,
    /// Number of mixture components $K$.
    pub n_components: usize,
    /// Covariance structure.
    pub cov_type: GmmCovType,
    /// Component mixing weights $\hat{\pi}_1, \dots, \hat{\pi}_K$ summing to `1.0`.
    pub weights: Vec<f64>,
    /// Component means ($K \times p$, row $k$ is $\hat{\mu}_k$).
    #[serde(with = "serde_mat")]
    pub means: Mat<f64>,
    /// Component covariance matrices ($K$ matrices of shape $p \times p$, uniform across types).
    #[serde(with = "serde_vec_mat")]
    pub covariances: Vec<Mat<f64>>,
    /// Maximized marginal log-likelihood $\ell = \sum_{i=1}^n \ln \sum_{k=1}^K \hat{\pi}_k \mathcal{N}(x_i \mid \hat{\mu}_k, \hat{\Sigma}_k)$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion ($\text{AIC} = -2\ell + 2 d$).
    pub aic: f64,
    /// Bayesian Information Criterion ($\text{BIC} = -2\ell + d \ln n$).
    pub bic: f64,
    /// Integrated Completed Likelihood ($\text{ICL} = \text{BIC} - 2 \sum_{i,k} r_{ik} \ln r_{ik} \ge \text{BIC}$).
    pub icl: f64,
    /// Number of EM iterations executed by the winning restart.
    pub iterations: usize,
    /// Whether the winning restart converged within `tol`.
    pub converged: bool,
}

struct GmmRunResult {
    weights: Vec<f64>,
    means: Mat<f64>,
    covariances: Vec<Mat<f64>>,
    resp_row: Vec<f64>,
    sample_ll: Vec<f64>,
    log_likelihood: f64,
    entropy: f64,
    iterations: usize,
    converged: bool,
}

/// Zero-copy row-major view of a matrix when input is already strided row-major,
/// or a single cache-tiled row-major copy for column-major / general strided inputs.
enum RowMajorData<'a> {
    Borrowed { data: &'a [f64], stride: usize },
    Owned { data: Vec<f64>, stride: usize },
}

impl<'a> RowMajorData<'a> {
    fn from_mat_ref(x: MatRef<'a, f64>) -> Self {
        if let Some((data, stride)) = x.try_strided_row_major() {
            return Self::Borrowed { data, stride };
        }
        let n = x.nrows();
        let p = x.ncols();
        let mut data = vec![0.0_f64; n * p];
        if let Some((src, col_stride)) = x.try_strided_col_major() {
            const TILE_R: usize = 64;
            let mut r0 = 0usize;
            while r0 < n {
                let r1 = (r0 + TILE_R).min(n);
                for j in 0..p {
                    let col = &src[j * col_stride + r0..j * col_stride + r1];
                    for (off, &v) in col.iter().enumerate() {
                        data[(r0 + off) * p + j] = v;
                    }
                }
                r0 = r1;
            }
        } else {
            for i in 0..n {
                let row = &mut data[i * p..(i + 1) * p];
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot = x[(i, j)];
                }
            }
        }
        Self::Owned { data, stride: p }
    }

    #[inline]
    fn as_parts(&self) -> (&[f64], usize) {
        match self {
            Self::Borrowed { data, stride } => (data, *stride),
            Self::Owned { data, stride } => (data, *stride),
        }
    }
}

/// Deterministic balanced partition of `0..n` into `n_chunks` contiguous ranges.
#[inline]
fn chunk_bounds(n: usize, n_chunks: usize, idx: usize) -> (usize, usize) {
    let base = n / n_chunks;
    let rem = n % n_chunks;
    let start = idx * base + idx.min(rem);
    let len = base + usize::from(idx < rem);
    (start, start + len)
}

/// Returns `true` when `v` is exact zero or well inside `linearspan`'s fast-path
/// ordinary exponent range (`[2^-260, 2^260)` strictly inside `[2^-280, 2^280)`).
#[inline]
fn is_ordinary_or_zero(v: f64) -> bool {
    const ORDINARY_MIN_BITS: u64 = (1023 - 260) << 52;
    const ORDINARY_MAX_BITS: u64 = (1023 + 260) << 52;
    let bits = v.to_bits() & (u64::MAX >> 1);
    bits == 0 || (ORDINARY_MIN_BITS..ORDINARY_MAX_BITS).contains(&bits)
}

/// Compute $X^\top X$ with an explicit parallelism policy, preserving exact fallback on
/// bounded subnormal underflow (`< 2^-1075`).
fn safe_gram_xtx_with_par(x: MatRef<'_, f64>, par: Par) -> SoResult<Mat<f64>> {
    match gram_xtx_with_par(x, par) {
        Ok(g) => Ok(g),
        Err(SoError::NumericalInstability(_)) if mat_max_abs(x)? <= 1e100 => {
            let n = x.nrows();
            let p = x.ncols();
            let mut g = Mat::<f64>::zeros(p, p);
            let mut col_i = vec![0.0_f64; n];
            let mut col_j = vec![0.0_f64; n];
            for j in 0..p {
                for (r, slot) in col_j.iter_mut().enumerate() {
                    *slot = x[(r, j)];
                }
                let nrm = l2_norm(&col_j);
                g[(j, j)] = nrm * nrm;
                for i in 0..j {
                    for (r, slot) in col_i.iter_mut().enumerate() {
                        *slot = x[(r, i)];
                    }
                    let d = match so_linalg::dot(&col_i, &col_j) {
                        Ok(v) => v,
                        Err(SoError::NumericalInstability(_)) => 0.0,
                        Err(e) => return Err(e),
                    };
                    g[(i, j)] = d;
                    g[(j, i)] = d;
                }
            }
            Ok(g)
        }
        Err(e) => Err(e),
    }
}

/// Reusable per-worker scratch buffers for tiled GMM E-step evaluation (zero per-iter allocs).
struct GmmEstepScratch {
    d_buf: Vec<f64>,
    z_buf: Vec<f64>,
    tile_log_wp: Vec<f64>,
    prod_ws: ProductWorkspace,
}

impl GmmEstepScratch {
    fn new(tile_rows: usize, p: usize, k_comp: usize, needs_mat_bufs: bool) -> Self {
        let mat_len = if needs_mat_bufs { tile_rows * p } else { 0 };
        Self {
            d_buf: vec![0.0_f64; mat_len],
            z_buf: vec![0.0_f64; mat_len],
            tile_log_wp: vec![0.0_f64; tile_rows * k_comp],
            prod_ws: ProductWorkspace::default(),
        }
    }
}

enum GmmCholeskyFactor {
    /// Well-conditioned ordinary $L^{-1}$ enabling cache-blocked BLAS-3 GEMM whitening
    /// $Z = L^{-1} D$, keeping `chol` for automatic fallback on extreme-scale tiles.
    FastInv {
        inv_l: Mat<f64>,
        chol: CholeskySolver,
    },
    /// Direct batched triangular solve $L Z = D$ via [`CholeskySolver::solve_lower_mat`].
    CholFallback(CholeskySolver),
}

impl GmmCholeskyFactor {
    fn build(
        cov: MatRef<'_, f64>,
        eye_p: MatRef<'_, f64>,
        allow_fast_inv: bool,
    ) -> SoResult<(Self, f64)> {
        let chol = cholesky_with_jitter(cov)?;
        let log_det = chol.log_det();
        let p = cov.nrows();
        if allow_fast_inv && p >= 2 {
            let l = chol.lower_factor();
            let mut l_min = f64::INFINITY;
            let mut l_max = 0.0_f64;
            for j in 0..p {
                let d = l[(j, j)];
                if d < l_min {
                    l_min = d;
                }
                if d > l_max {
                    l_max = d;
                }
            }
            if l_min > 0.0
                && l_max <= 1.0e7 * l_min
                && let Ok(inv_l) = chol.solve_lower_mat(eye_p)
            {
                let mut all_ord = true;
                for col in 0..p {
                    for row in col..p {
                        if !is_ordinary_or_zero(inv_l[(row, col)]) {
                            all_ord = false;
                            break;
                        }
                    }
                    if !all_ord {
                        break;
                    }
                }
                if all_ord {
                    return Ok((Self::FastInv { inv_l, chol }, log_det));
                }
            }
        }
        Ok((Self::CholFallback(chol), log_det))
    }

    fn whiten_tile_into(
        &self,
        d_slice: &[f64],
        z_dst: &mut [f64],
        p: usize,
        kb: usize,
        prod_ws: &mut ProductWorkspace,
    ) -> SoResult<()> {
        let d_ref = mat_ref_col_major(d_slice, p, kb)?;
        let chol_fallback = match self {
            Self::FastInv { inv_l, chol } => {
                let z_mut = MatMut::from_col_major_slice_mut(z_dst, p, kb).map_err(map_error)?;
                match prod_ws.mul_into(0.0, z_mut, 1.0, inv_l.as_ref(), d_ref) {
                    Ok(()) => return Ok(()),
                    Err(SoError::NumericalInstability(_)) => chol,
                    Err(e) => return Err(e),
                }
            }
            Self::CholFallback(chol) => chol,
        };
        let z_mat = chol_fallback.solve_lower_mat(d_ref)?;
        if let Some(src) = z_mat.try_as_col_major_slice() {
            z_dst.copy_from_slice(src);
        } else {
            for c in 0..kb {
                let dst_col = &mut z_dst[c * p..(c + 1) * p];
                for (j, slot) in dst_col.iter_mut().enumerate() {
                    *slot = z_mat[(j, c)];
                }
            }
        }
        Ok(())
    }
}

enum GmmPreparedCovs {
    Full {
        factors: Vec<GmmCholeskyFactor>,
        bases: Vec<f64>,
    },
    Tied {
        factor: GmmCholeskyFactor,
        bases: Vec<f64>,
    },
    Diag {
        inv_vars: Vec<Vec<f64>>,
        bases: Vec<f64>,
    },
    Spherical {
        inv_vars: Vec<f64>,
        bases: Vec<f64>,
    },
}

impl GmmPreparedCovs {
    fn prepare(
        weights: &[f64],
        covs: &[Mat<f64>],
        cov_type: GmmCovType,
        p: usize,
        eye_p: Option<MatRef<'_, f64>>,
        allow_fast_inv: bool,
    ) -> SoResult<Self> {
        let k_comp = weights.len();
        if covs.len() != k_comp {
            return Err(SoError::DimensionMismatch {
                context: "GaussianMixture covariances count".to_owned(),
                expected: k_comp,
                actual: covs.len(),
            });
        }
        let const_term = -(p as f64) * HALF_LN_2PI;
        match cov_type {
            GmmCovType::Full => {
                let owned_eye;
                let eye_ref = match eye_p {
                    Some(r) => r,
                    None => {
                        owned_eye = Mat::<f64>::identity(p, p);
                        owned_eye.as_ref()
                    }
                };
                let mut factors = Vec::with_capacity(k_comp);
                let mut bases = Vec::with_capacity(k_comp);
                for (&wk, cov_k) in weights.iter().zip(covs.iter()) {
                    let (fac, log_det) =
                        GmmCholeskyFactor::build(cov_k.as_ref(), eye_ref, allow_fast_inv)?;
                    bases.push(wk.max(1e-300).ln() + const_term - 0.5 * log_det);
                    factors.push(fac);
                }
                Ok(Self::Full { factors, bases })
            }
            GmmCovType::Tied => {
                let cov0 = covs.first().ok_or_else(|| {
                    SoError::InvalidInput("GaussianMixture: missing tied covariance".to_owned())
                })?;
                let owned_eye;
                let eye_ref = match eye_p {
                    Some(r) => r,
                    None => {
                        owned_eye = Mat::<f64>::identity(p, p);
                        owned_eye.as_ref()
                    }
                };
                let (factor, log_det) =
                    GmmCholeskyFactor::build(cov0.as_ref(), eye_ref, allow_fast_inv)?;
                let shared_tail = const_term - 0.5 * log_det;
                let bases = weights
                    .iter()
                    .map(|&wk| wk.max(1e-300).ln() + shared_tail)
                    .collect();
                Ok(Self::Tied { factor, bases })
            }
            GmmCovType::Diag => {
                let mut inv_vars = Vec::with_capacity(k_comp);
                let mut bases = Vec::with_capacity(k_comp);
                for (&wk, cov_k) in weights.iter().zip(covs.iter()) {
                    let mut log_det = 0.0_f64;
                    let mut inv_v = vec![0.0_f64; p];
                    for (j, slot) in inv_v.iter_mut().enumerate() {
                        let v = cov_k[(j, j)].max(f64::MIN_POSITIVE);
                        log_det += v.ln();
                        *slot = 1.0 / v;
                    }
                    bases.push(wk.max(1e-300).ln() + const_term - 0.5 * log_det);
                    inv_vars.push(inv_v);
                }
                Ok(Self::Diag { inv_vars, bases })
            }
            GmmCovType::Spherical => {
                let mut inv_vars = Vec::with_capacity(k_comp);
                let mut bases = Vec::with_capacity(k_comp);
                let pf = p as f64;
                for (&wk, cov_k) in weights.iter().zip(covs.iter()) {
                    let v = cov_k[(0, 0)].max(f64::MIN_POSITIVE);
                    bases.push(wk.max(1e-300).ln() + const_term - 0.5 * pf * v.ln());
                    inv_vars.push(1.0 / v);
                }
                Ok(Self::Spherical { inv_vars, bases })
            }
        }
    }
}

/// Multiple of `NR = 6` keeping L2-resident `p x TILE_ROWS` whitening panels.
const GMM_ESTEP_TILE_ROWS: usize = 192;

#[inline]
fn sq_norm_contiguous(v: &[f64]) -> f64 {
    let mut q0 = 0.0_f64;
    let mut q1 = 0.0_f64;
    let mut q2 = 0.0_f64;
    let mut q3 = 0.0_f64;
    let (chunks, rem) = v.as_chunks::<4>();
    for c in chunks {
        q0 += c[0] * c[0];
        q1 += c[1] * c[1];
        q2 += c[2] * c[2];
        q3 += c[3] * c[3];
    }
    let mut tail = 0.0_f64;
    for &x in rem {
        tail += x * x;
    }
    ((q0 + q1) + (q2 + q3)) + tail
}

struct GmmEstepView<'a> {
    x_data: &'a [f64],
    x_stride: usize,
    p: usize,
    k_comp: usize,
    means_row: &'a [f64],
    prepared: &'a GmmPreparedCovs,
}

fn gmm_e_step_chunk(
    view: &GmmEstepView<'_>,
    chunk_start: usize,
    resp_chunk: &mut [f64],
    sample_ll_chunk: &mut [f64],
    scratch: &mut GmmEstepScratch,
) -> SoResult<(f64, f64)> {
    let p = view.p;
    let k_comp = view.k_comp;
    let x_data = view.x_data;
    let x_stride = view.x_stride;
    let chunk_len = sample_ll_chunk.len();
    let mut chunk_ll = 0.0_f64;
    let mut chunk_ent = 0.0_f64;

    let mut local_r = 0usize;
    while local_r < chunk_len {
        let kb = (chunk_len - local_r).min(GMM_ESTEP_TILE_ROWS);
        let global_r0 = chunk_start + local_r;
        let tile_lw = &mut scratch.tile_log_wp[..kb * k_comp];

        match view.prepared {
            GmmPreparedCovs::Full { factors, bases } => {
                let d_slice = &mut scratch.d_buf[..kb * p];
                let z_slice = &mut scratch.z_buf[..kb * p];
                for (k, (fac, &base_k)) in factors.iter().zip(bases.iter()).enumerate() {
                    let mu_k = &view.means_row[k * p..(k + 1) * p];
                    for c in 0..kb {
                        let x_row =
                            &x_data[(global_r0 + c) * x_stride..(global_r0 + c) * x_stride + p];
                        let d_col = &mut d_slice[c * p..(c + 1) * p];
                        for ((d, &xv), &mv) in d_col.iter_mut().zip(x_row.iter()).zip(mu_k.iter()) {
                            *d = xv - mv;
                        }
                    }
                    fac.whiten_tile_into(d_slice, z_slice, p, kb, &mut scratch.prod_ws)?;
                    for c in 0..kb {
                        let quad = sq_norm_contiguous(&z_slice[c * p..(c + 1) * p]);
                        tile_lw[c * k_comp + k] = base_k - 0.5 * quad;
                    }
                }
            }
            GmmPreparedCovs::Tied { factor, bases } => {
                let d_slice = &mut scratch.d_buf[..kb * p];
                let z_slice = &mut scratch.z_buf[..kb * p];
                for (k, &base_k) in bases.iter().enumerate() {
                    let mu_k = &view.means_row[k * p..(k + 1) * p];
                    for c in 0..kb {
                        let x_row =
                            &x_data[(global_r0 + c) * x_stride..(global_r0 + c) * x_stride + p];
                        let d_col = &mut d_slice[c * p..(c + 1) * p];
                        for ((d, &xv), &mv) in d_col.iter_mut().zip(x_row.iter()).zip(mu_k.iter()) {
                            *d = xv - mv;
                        }
                    }
                    factor.whiten_tile_into(d_slice, z_slice, p, kb, &mut scratch.prod_ws)?;
                    for c in 0..kb {
                        let quad = sq_norm_contiguous(&z_slice[c * p..(c + 1) * p]);
                        tile_lw[c * k_comp + k] = base_k - 0.5 * quad;
                    }
                }
            }
            GmmPreparedCovs::Diag { inv_vars, bases } => {
                for (k, (iv_k, &base_k)) in inv_vars.iter().zip(bases.iter()).enumerate() {
                    let mu_k = &view.means_row[k * p..(k + 1) * p];
                    for c in 0..kb {
                        let x_row =
                            &x_data[(global_r0 + c) * x_stride..(global_r0 + c) * x_stride + p];
                        let mut quad = 0.0_f64;
                        for ((&xv, &mv), &iv) in x_row.iter().zip(mu_k.iter()).zip(iv_k.iter()) {
                            let d = xv - mv;
                            quad += (d * d) * iv;
                        }
                        tile_lw[c * k_comp + k] = base_k - 0.5 * quad;
                    }
                }
            }
            GmmPreparedCovs::Spherical { inv_vars, bases } => {
                for (k, (&iv_k, &base_k)) in inv_vars.iter().zip(bases.iter()).enumerate() {
                    let mu_k = &view.means_row[k * p..(k + 1) * p];
                    for c in 0..kb {
                        let x_row =
                            &x_data[(global_r0 + c) * x_stride..(global_r0 + c) * x_stride + p];
                        let mut sq = 0.0_f64;
                        for (&xv, &mv) in x_row.iter().zip(mu_k.iter()) {
                            let d = xv - mv;
                            sq += d * d;
                        }
                        tile_lw[c * k_comp + k] = base_k - 0.5 * (sq * iv_k);
                    }
                }
            }
        }

        for c in 0..kb {
            let lw_row = &tile_lw[c * k_comp..(c + 1) * k_comp];
            let lse = logsumexp(lw_row);
            sample_ll_chunk[local_r + c] = lse;
            chunk_ll += lse;
            let r_row = &mut resp_chunk[(local_r + c) * k_comp..(local_r + c + 1) * k_comp];
            for (r_slot, &lw) in r_row.iter_mut().zip(lw_row.iter()) {
                let log_r = lw - lse;
                let r = log_r.exp();
                *r_slot = r;
                if r > 1e-300 {
                    chunk_ent -= r * log_r;
                }
            }
        }
        local_r += kb;
    }

    Ok((chunk_ll, chunk_ent))
}

fn gmm_e_step_fused(
    view: &GmmEstepView<'_>,
    resp_row: &mut [f64],
    sample_ll: &mut [f64],
    scratches: &mut [GmmEstepScratch],
    chunk_rows: usize,
) -> SoResult<(f64, f64)> {
    let k_comp = view.k_comp;
    if scratches.len() <= 1 {
        return gmm_e_step_chunk(view, 0, resp_row, sample_ll, &mut scratches[0]);
    }
    let chunk_totals: Vec<SoResult<(f64, f64)>> = resp_row
        .par_chunks_mut(chunk_rows * k_comp)
        .zip(sample_ll.par_chunks_mut(chunk_rows))
        .zip(scratches.par_iter_mut())
        .enumerate()
        .map(|(idx, ((r_ch, ll_ch), scr))| {
            gmm_e_step_chunk(view, idx * chunk_rows, r_ch, ll_ch, scr)
        })
        .collect();
    let mut ll = 0.0_f64;
    let mut ent = 0.0_f64;
    for res in chunk_totals {
        let (c_ll, c_ent) = res?;
        ll += c_ll;
        ent += c_ent;
    }
    Ok((ll, ent))
}

fn kmeans_plus_plus_init_rm(
    x_data: &[f64],
    x_stride: usize,
    n: usize,
    p: usize,
    k: usize,
    rng: &mut SoRng,
) -> Vec<f64> {
    let mut centers = vec![0.0_f64; k * p];

    let first = ((rng.next_f64() * (n as f64)) as usize).min(n - 1);
    centers[..p].copy_from_slice(&x_data[first * x_stride..first * x_stride + p]);

    let mut min_dist_sq = vec![f64::INFINITY; n];
    for c in 1..k {
        let prev_center = &centers[(c - 1) * p..c * p];
        let mut total = 0.0_f64;
        for (i, d_slot) in min_dist_sq.iter_mut().enumerate() {
            let x_row = &x_data[i * x_stride..i * x_stride + p];
            let mut d2 = 0.0_f64;
            for (&xv, &cv) in x_row.iter().zip(prev_center.iter()) {
                let diff = xv - cv;
                d2 += diff * diff;
            }
            if d2 < *d_slot {
                *d_slot = d2;
            }
            total += *d_slot;
        }
        let chosen = if total > 0.0 && total.is_finite() {
            let target = rng.next_f64() * total;
            let mut acc = 0.0_f64;
            let mut idx = n - 1;
            for (i, &d2) in min_dist_sq.iter().enumerate() {
                acc += d2;
                if acc >= target {
                    idx = i;
                    break;
                }
            }
            idx
        } else {
            ((rng.next_f64() * (n as f64)) as usize).min(n - 1)
        };
        centers[c * p..(c + 1) * p]
            .copy_from_slice(&x_data[chosen * x_stride..chosen * x_stride + p]);
    }
    centers
}

struct GmmMstepCtx<'a> {
    x_data: &'a [f64],
    x_stride: usize,
    n: usize,
    p: usize,
    k_comp: usize,
    cov_type: GmmCovType,
    reg: f64,
    max_x_span_sq: f64,
    allow_inner_par: bool,
}

fn gmm_m_step_cov_component(
    ctx: &GmmMstepCtx<'_>,
    k: usize,
    nk: f64,
    mu_k: &[f64],
    resp_row: &[f64],
    y_tile: &mut [f64],
    tile_cap: usize,
) -> SoResult<Mat<f64>> {
    let n = ctx.n;
    let p = ctx.p;
    let k_comp = ctx.k_comp;
    let nf = n as f64;
    let x_data = ctx.x_data;
    let x_stride = ctx.x_stride;

    // Provable 0-ULP skip bound: even if every skipped row had r == r_skip, their combined
    // contribution to every entry of Sigma_k is <= n * (r_skip / nk) * max_x_span_sq <= 1e-20 * reg.
    let r_skip = if ctx.max_x_span_sq.is_finite() && ctx.max_x_span_sq > 0.0 {
        (1e-20 * ctx.reg * nk / (nf * ctx.max_x_span_sq)).min(1e-24 * nk)
    } else {
        0.0
    };
    // Keep sqrt(r) >= 1e-20 >> 2^-280 so BLAS-3 Gram tiles stay inside linearspan's SIMD fast path.
    let r_gemm_min = r_skip.max(1e-40);

    let mut c_acc = Mat::<f64>::zeros(p, p);
    let mut tile_count = 0usize;
    let mut tiny_rows: Vec<usize> = Vec::new();

    for i in 0..n {
        let r = resp_row[i * k_comp + k];
        if r <= r_skip {
            continue;
        }
        if r < r_gemm_min {
            tiny_rows.push(i);
            continue;
        }
        let sw = r.sqrt();
        let x_row = &x_data[i * x_stride..i * x_stride + p];
        let dst = &mut y_tile[tile_count * p..(tile_count + 1) * p];
        for ((d, &xv), &mv) in dst.iter_mut().zip(x_row.iter()).zip(mu_k.iter()) {
            *d = sw * (xv - mv);
        }
        tile_count += 1;
        if tile_count == tile_cap {
            let y_ref = mat_ref_row_major(&y_tile[..tile_count * p], tile_count, p)?;
            let g = safe_gram_xtx_with_par(y_ref, Par::Seq)?;
            mat_axpy_in_place(1.0, g.as_ref(), c_acc.as_mut())?;
            tile_count = 0;
        }
    }
    if tile_count > 0 {
        let y_ref = mat_ref_row_major(&y_tile[..tile_count * p], tile_count, p)?;
        let g = safe_gram_xtx_with_par(y_ref, Par::Seq)?;
        mat_axpy_in_place(1.0, g.as_ref(), c_acc.as_mut())?;
    }
    if !tiny_rows.is_empty() {
        let mut diff = vec![0.0_f64; p];
        for &i in &tiny_rows {
            let r = resp_row[i * k_comp + k];
            let x_row = &x_data[i * x_stride..i * x_stride + p];
            for ((d, &xv), &mv) in diff.iter_mut().zip(x_row.iter()).zip(mu_k.iter()) {
                *d = xv - mv;
            }
            for b in 0..p {
                let rb = r * diff[b];
                for a in b..p {
                    c_acc[(a, b)] += diff[a] * rb;
                }
            }
        }
        mirror_lower_to_upper_in_place(c_acc.as_mut())?;
    }
    Ok(c_acc)
}

fn gmm_m_step_fast(
    ctx: &GmmMstepCtx<'_>,
    resp_row: &[f64],
    weights: &mut [f64],
    means_row: &mut [f64],
    covs: &mut [Mat<f64>],
    m_tile_bufs: &mut [Vec<f64>],
    tile_cap: usize,
) -> SoResult<()> {
    let n = ctx.n;
    let p = ctx.p;
    let k_comp = ctx.k_comp;
    let nf = n as f64;
    let x_data = ctx.x_data;
    let x_stride = ctx.x_stride;
    let par_comp = ctx.allow_inner_par && k_comp > 1 && n.saturating_mul(p) >= 16_384;

    // 1. Weights & means (skipping exact zero responsibilities; never hits exact_gemm cliff)
    let mut nk_vec = vec![0.0_f64; k_comp];
    if par_comp {
        nk_vec
            .par_iter_mut()
            .zip(means_row.par_chunks_exact_mut(p))
            .enumerate()
            .for_each(|(k, (nk_slot, mean_k))| {
                mean_k.fill(0.0);
                let mut sum_r = 0.0_f64;
                for i in 0..n {
                    let r = resp_row[i * k_comp + k];
                    if r > 0.0 {
                        sum_r += r;
                        let x_row = &x_data[i * x_stride..i * x_stride + p];
                        for (m_slot, &xv) in mean_k.iter_mut().zip(x_row.iter()) {
                            *m_slot += r * xv;
                        }
                    }
                }
                let nk = sum_r.max(1e-10);
                *nk_slot = nk;
                let inv_nk = 1.0 / nk;
                for m_slot in mean_k.iter_mut() {
                    *m_slot *= inv_nk;
                }
            });
    } else {
        for (k, (nk_slot, mean_k)) in nk_vec
            .iter_mut()
            .zip(means_row.chunks_exact_mut(p))
            .enumerate()
        {
            mean_k.fill(0.0);
            let mut sum_r = 0.0_f64;
            for i in 0..n {
                let r = resp_row[i * k_comp + k];
                if r > 0.0 {
                    sum_r += r;
                    let x_row = &x_data[i * x_stride..i * x_stride + p];
                    for (m_slot, &xv) in mean_k.iter_mut().zip(x_row.iter()) {
                        *m_slot += r * xv;
                    }
                }
            }
            let nk = sum_r.max(1e-10);
            *nk_slot = nk;
            let inv_nk = 1.0 / nk;
            for m_slot in mean_k.iter_mut() {
                *m_slot *= inv_nk;
            }
        }
    }

    let mut w_sum = 0.0_f64;
    for (w_slot, &nk) in weights.iter_mut().zip(nk_vec.iter()) {
        let w = nk / nf;
        *w_slot = w;
        w_sum += w;
    }
    if w_sum > 0.0 {
        for w in weights.iter_mut() {
            *w /= w_sum;
        }
    }

    // 2. Covariances
    match ctx.cov_type {
        GmmCovType::Full => {
            if par_comp {
                let results: Vec<SoResult<Mat<f64>>> = (0..k_comp)
                    .into_par_iter()
                    .zip(m_tile_bufs.par_iter_mut())
                    .map(|(k, y_tile)| {
                        let nk = nk_vec[k];
                        let mu_k = &means_row[k * p..(k + 1) * p];
                        let mut c =
                            gmm_m_step_cov_component(ctx, k, nk, mu_k, resp_row, y_tile, tile_cap)?;
                        mat_scal_in_place(1.0 / nk, c.as_mut())?;
                        for j in 0..p {
                            c[(j, j)] += ctx.reg;
                        }
                        Ok(c)
                    })
                    .collect();
                for (cov_k, res) in covs.iter_mut().zip(results) {
                    *cov_k = res?;
                }
            } else {
                for (k, (cov_k, y_tile)) in covs.iter_mut().zip(m_tile_bufs.iter_mut()).enumerate()
                {
                    let nk = nk_vec[k];
                    let mu_k = &means_row[k * p..(k + 1) * p];
                    let mut c =
                        gmm_m_step_cov_component(ctx, k, nk, mu_k, resp_row, y_tile, tile_cap)?;
                    mat_scal_in_place(1.0 / nk, c.as_mut())?;
                    for j in 0..p {
                        c[(j, j)] += ctx.reg;
                    }
                    *cov_k = c;
                }
            }
        }
        GmmCovType::Tied => {
            let mut c = Mat::<f64>::zeros(p, p);
            if par_comp {
                let partials: Vec<SoResult<Mat<f64>>> = (0..k_comp)
                    .into_par_iter()
                    .zip(m_tile_bufs.par_iter_mut())
                    .map(|(k, y_tile)| {
                        let nk = nk_vec[k];
                        let mu_k = &means_row[k * p..(k + 1) * p];
                        gmm_m_step_cov_component(ctx, k, nk, mu_k, resp_row, y_tile, tile_cap)
                    })
                    .collect();
                for partial in partials {
                    let c_k = partial?;
                    mat_axpy_in_place(1.0, c_k.as_ref(), c.as_mut())?;
                }
            } else {
                for (k, y_tile) in m_tile_bufs.iter_mut().enumerate() {
                    let nk = nk_vec[k];
                    let mu_k = &means_row[k * p..(k + 1) * p];
                    let c_k =
                        gmm_m_step_cov_component(ctx, k, nk, mu_k, resp_row, y_tile, tile_cap)?;
                    mat_axpy_in_place(1.0, c_k.as_ref(), c.as_mut())?;
                }
            }
            mat_scal_in_place(1.0 / nf, c.as_mut())?;
            for j in 0..p {
                c[(j, j)] += ctx.reg;
            }
            for cov_k in covs.iter_mut() {
                *cov_k = c.clone();
            }
        }
        GmmCovType::Diag => {
            let compute_diag = |k: usize| -> Mat<f64> {
                let nk = nk_vec[k];
                let mu_k = &means_row[k * p..(k + 1) * p];
                let mut var_diag = vec![0.0_f64; p];
                for i in 0..n {
                    let r = resp_row[i * k_comp + k];
                    if r > 0.0 {
                        let x_row = &x_data[i * x_stride..i * x_stride + p];
                        for ((acc, &xv), &mv) in
                            var_diag.iter_mut().zip(x_row.iter()).zip(mu_k.iter())
                        {
                            let d = xv - mv;
                            *acc += r * (d * d);
                        }
                    }
                }
                let mut c = Mat::<f64>::zeros(p, p);
                for (j, &acc) in var_diag.iter().enumerate() {
                    c[(j, j)] = acc / nk + ctx.reg;
                }
                c
            };
            if par_comp {
                covs.par_iter_mut()
                    .enumerate()
                    .for_each(|(k, cov_k)| *cov_k = compute_diag(k));
            } else {
                for (k, cov_k) in covs.iter_mut().enumerate() {
                    *cov_k = compute_diag(k);
                }
            }
        }
        GmmCovType::Spherical => {
            let pf = p as f64;
            let compute_sph = |k: usize| -> Mat<f64> {
                let nk = nk_vec[k];
                let mu_k = &means_row[k * p..(k + 1) * p];
                let mut acc = 0.0_f64;
                for i in 0..n {
                    let r = resp_row[i * k_comp + k];
                    if r > 0.0 {
                        let x_row = &x_data[i * x_stride..i * x_stride + p];
                        let mut d2 = 0.0_f64;
                        for (&xv, &mv) in x_row.iter().zip(mu_k.iter()) {
                            let d = xv - mv;
                            d2 += d * d;
                        }
                        acc += r * d2;
                    }
                }
                let var_k = acc / (nk * pf) + ctx.reg;
                let mut c = Mat::<f64>::zeros(p, p);
                for j in 0..p {
                    c[(j, j)] = var_k;
                }
                c
            };
            if par_comp {
                covs.par_iter_mut()
                    .enumerate()
                    .for_each(|(k, cov_k)| *cov_k = compute_sph(k));
            } else {
                for (k, cov_k) in covs.iter_mut().enumerate() {
                    *cov_k = compute_sph(k);
                }
            }
        }
    }
    Ok(())
}

fn labels_from_resp_row(resp_row: &[f64], n: usize, k_comp: usize) -> Vec<usize> {
    if k_comp == 0 || n == 0 {
        return Vec::new();
    }
    let mut labels = Vec::with_capacity(n);
    for row in resp_row.chunks_exact(k_comp) {
        let mut best_k = 0usize;
        let mut best_p = row[0];
        for (k, &val) in row.iter().enumerate().skip(1) {
            if val > best_p {
                best_p = val;
                best_k = k;
            }
        }
        labels.push(best_k);
    }
    labels
}

fn run_single_gmm_em(
    ctx: &GmmMstepCtx<'_>,
    config: &GmmConfig,
    mut rng: SoRng,
) -> SoResult<GmmRunResult> {
    let n = ctx.n;
    let p = ctx.p;
    let k_comp = ctx.k_comp;
    let x_data = ctx.x_data;
    let x_stride = ctx.x_stride;

    // 1. k-means++ deterministic seeding + nearest-center initial responsibilities
    let mut means_row = kmeans_plus_plus_init_rm(x_data, x_stride, n, p, k_comp, &mut rng);
    let mut resp_row = vec![0.0_f64; n * k_comp];
    let assign_chunk = |chunk_start: usize, r_chunk: &mut [f64]| {
        for (local_i, r_row) in r_chunk.chunks_exact_mut(k_comp).enumerate() {
            let x_row =
                &x_data[(chunk_start + local_i) * x_stride..(chunk_start + local_i) * x_stride + p];
            let mut best_k = 0usize;
            let mut best_d = f64::INFINITY;
            for k in 0..k_comp {
                let c_row = &means_row[k * p..(k + 1) * p];
                let mut d2 = 0.0_f64;
                for (&xv, &cv) in x_row.iter().zip(c_row.iter()) {
                    let diff = xv - cv;
                    d2 += diff * diff;
                }
                if d2 < best_d {
                    best_d = d2;
                    best_k = k;
                }
            }
            r_row[best_k] = 1.0;
        }
    };

    let use_estep_par = ctx.allow_inner_par && n >= 1024 && n.saturating_mul(p) >= 16_384;
    let req_chunks = if use_estep_par { 4 } else { 1 };
    let chunk_rows = n.div_ceil(req_chunks);
    let actual_chunks = n.div_ceil(chunk_rows);

    if actual_chunks > 1 {
        resp_row
            .par_chunks_mut(chunk_rows * k_comp)
            .enumerate()
            .for_each(|(idx, r_ch)| assign_chunk(idx * chunk_rows, r_ch));
    } else {
        assign_chunk(0, &mut resp_row);
    }

    let mut weights = vec![1.0 / (k_comp as f64); k_comp];
    let mut covs = vec![Mat::<f64>::identity(p, p); k_comp];

    // Pre-allocate all reusable EM scratch buffers once (zero per-iter heap allocations).
    let needs_mat_bufs = matches!(ctx.cov_type, GmmCovType::Full | GmmCovType::Tied);
    let mut scratches: Vec<GmmEstepScratch> = (0..actual_chunks)
        .map(|_| GmmEstepScratch::new(GMM_ESTEP_TILE_ROWS, p, k_comp, needs_mat_bufs))
        .collect();
    let eye_p = if needs_mat_bufs {
        Some(Mat::<f64>::identity(p, p))
    } else {
        None
    };
    let tile_cap = if needs_mat_bufs {
        (16_384 / p.max(1)).clamp(256, 512)
    } else {
        0
    };
    let mut m_tile_bufs: Vec<Vec<f64>> = (0..k_comp).map(|_| vec![0.0_f64; tile_cap * p]).collect();
    let allow_fast_inv = (1e-100..=1e100).contains(&ctx.max_x_span_sq);

    // Initial M-step from k-means++ assignment
    gmm_m_step_fast(
        ctx,
        &resp_row,
        &mut weights,
        &mut means_row,
        &mut covs,
        &mut m_tile_bufs,
        tile_cap,
    )?;

    let mut sample_ll = vec![0.0_f64; n];
    let mut prev_ll = f64::NEG_INFINITY;
    let mut log_likelihood = f64::NEG_INFINITY;
    let mut entropy = 0.0_f64;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..config.max_iter {
        iterations = iter + 1;
        let prepared = GmmPreparedCovs::prepare(
            &weights,
            &covs,
            ctx.cov_type,
            p,
            eye_p.as_ref().map(Mat::as_ref),
            allow_fast_inv,
        )?;
        let e_view = GmmEstepView {
            x_data,
            x_stride,
            p,
            k_comp,
            means_row: &means_row,
            prepared: &prepared,
        };
        let (ll, ent) = gmm_e_step_fused(
            &e_view,
            &mut resp_row,
            &mut sample_ll,
            &mut scratches,
            chunk_rows,
        )?;
        log_likelihood = ll;
        entropy = ent;

        if iter > 0 && (ll - prev_ll).abs() <= config.tol {
            converged = true;
            break;
        }
        prev_ll = ll;

        gmm_m_step_fast(
            ctx,
            &resp_row,
            &mut weights,
            &mut means_row,
            &mut covs,
            &mut m_tile_bufs,
            tile_cap,
        )?;
    }

    let means = Mat::from_fn(k_comp, p, |k, j| means_row[k * p + j]);
    Ok(GmmRunResult {
        weights,
        means,
        covariances: covs,
        resp_row,
        sample_ll,
        log_likelihood,
        entropy,
        iterations,
        converged,
    })
}

fn fit_gmm_internal(
    x: MatRef<'_, f64>,
    n_components: usize,
    cov_type: GmmCovType,
    config: &GmmConfig,
) -> SoResult<(GaussianMixture, Vec<f64>, Vec<f64>)> {
    if x.ncols() < 1 {
        return Err(SoError::InvalidInput(format!(
            "GaussianMixture::fit: need at least 1 column(s), got {}",
            x.ncols()
        )));
    }
    if x.nrows() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "GaussianMixture::fit".to_owned(),
            required: 2,
            actual: x.nrows(),
        });
    }
    let n = x.nrows();
    let p = x.ncols();
    if n_components == 0 || n_components > n {
        return Err(SoError::InvalidInput(format!(
            "GaussianMixture::fit: n_components must be in 1..={n}, got {n_components}"
        )));
    }
    if config.max_iter == 0 || config.n_init == 0 {
        return Err(SoError::InvalidInput(
            "GaussianMixture::fit: max_iter and n_init must be at least 1".to_owned(),
        ));
    }
    validate_non_negative("GmmConfig::tol", config.tol)?;
    validate_positive("GmmConfig::reg_covar", config.reg_covar)?;

    let (col_min, col_max, _) = scan_col_min_max_sum("GaussianMixture::fit", x)?;
    let mut max_span = 0.0_f64;
    for (&mn, &mx) in col_min.iter().zip(col_max.iter()) {
        let sp = mx - mn;
        if sp > max_span {
            max_span = sp;
        }
    }
    let max_x_span_sq = max_span * max_span;

    let x_rm = RowMajorData::from_mat_ref(x);
    let (x_data, x_stride) = x_rm.as_parts();
    let streams = SoRng::seed(config.seed).split_streams(config.n_init);

    let win = if streams.len() == 1 {
        let ctx = GmmMstepCtx {
            x_data,
            x_stride,
            n,
            p,
            k_comp: n_components,
            cov_type,
            reg: config.reg_covar,
            max_x_span_sq,
            allow_inner_par: true,
        };
        let mut iter = streams.into_iter();
        let rng = iter.next().ok_or_else(|| {
            SoError::NumericalInstability(
                "GaussianMixture::fit produced no valid EM run".to_owned(),
            )
        })?;
        run_single_gmm_em(&ctx, config, rng)?
    } else {
        let ctx = GmmMstepCtx {
            x_data,
            x_stride,
            n,
            p,
            k_comp: n_components,
            cov_type,
            reg: config.reg_covar,
            max_x_span_sq,
            allow_inner_par: false,
        };
        let runs: Vec<SoResult<GmmRunResult>> = streams
            .into_par_iter()
            .map(|rng| run_single_gmm_em(&ctx, config, rng))
            .collect();
        let mut best: Option<GmmRunResult> = None;
        for run in runs {
            let res = run?;
            let replace = match &best {
                None => true,
                Some(prev) => res.log_likelihood > prev.log_likelihood,
            };
            if replace {
                best = Some(res);
            }
        }
        best.ok_or_else(|| {
            SoError::NumericalInstability(
                "GaussianMixture::fit produced no valid EM run".to_owned(),
            )
        })?
    };

    let cov_params = match cov_type {
        GmmCovType::Full => n_components * (p * (p + 1)) / 2,
        GmmCovType::Tied => (p * (p + 1)) / 2,
        GmmCovType::Diag => n_components * p,
        GmmCovType::Spherical => n_components,
    };
    let n_params = (n_components - 1) + n_components * p + cov_params;
    let (aic, bic) = aic_bic(win.log_likelihood, n_params, n);
    let icl = bic + 2.0 * win.entropy;

    let model = GaussianMixture {
        n_obs: n,
        n_features: p,
        n_components,
        cov_type,
        weights: win.weights,
        means: win.means,
        covariances: win.covariances,
        log_likelihood: win.log_likelihood,
        aic,
        bic,
        icl,
        iterations: win.iterations,
        converged: win.converged,
    };
    Ok((model, win.resp_row, win.sample_ll))
}

/// Result tuple `(model, labels, responsibilities, sample_log_likelihood)` returned by
/// [`GaussianMixture::fit_and_evaluate`].
pub type GmmFitEvaluation = (GaussianMixture, Vec<usize>, Mat<f64>, Vec<f64>);

impl GaussianMixture {
    /// Fit a Gaussian Mixture Model via multi-start $k$-means++ seeded EM.
    ///
    /// Restarts run in parallel via Rayon over independent deterministic streams derived from
    /// `config.seed`, returning bit-reproducible results independent of thread scheduling.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n < K$, [`SoError::InvalidInput`] on
    /// invalid configuration or $K == 0$, or [`SoError::NonFiniteInput`] on non-finite values.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_components: usize,
        cov_type: GmmCovType,
        config: &GmmConfig,
    ) -> SoResult<Self> {
        let (model, _, _) = fit_gmm_internal(x, n_components, cov_type, config)?;
        Ok(model)
    }

    /// Fit a Gaussian Mixture Model and return `(model, labels, responsibilities, sample_log_likelihood)`
    /// without running redundant post-fit E-steps.
    ///
    /// When EM converges (breaking before a trailing M-step), the winning restart's final
    /// responsibilities and per-sample log-likelihoods already match the fitted parameters
    /// exactly and are reused directly. When `max_iter` is reached without converging, one
    /// fused evaluation pass is executed against the final parameters.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GaussianMixture::fit`] and [`GaussianMixture::evaluate`].
    pub fn fit_and_evaluate(
        x: MatRef<'_, f64>,
        n_components: usize,
        cov_type: GmmCovType,
        config: &GmmConfig,
    ) -> SoResult<GmmFitEvaluation> {
        let (model, resp_row, sample_ll) = fit_gmm_internal(x, n_components, cov_type, config)?;
        if model.converged {
            let n = model.n_obs;
            let k_comp = model.n_components;
            let labels = labels_from_resp_row(&resp_row, n, k_comp);
            let resp = Mat::from_row_major_vec(resp_row, n, k_comp).map_err(map_error)?;
            Ok((model, labels, resp, sample_ll))
        } else {
            let (labels, resp, scores) = model.evaluate(x)?;
            Ok((model, labels, resp, scores))
        }
    }

    /// Evaluate component labels, posterior responsibilities $R \in [0, 1]^{m \times K}$,
    /// and per-sample log densities $\ln p(x_i)$ in a single cache-blocked pass.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::SingularMatrix`].
    pub fn evaluate(&self, x: MatRef<'_, f64>) -> SoResult<(Vec<usize>, Mat<f64>, Vec<f64>)> {
        let (resp_row, sample_ll) = self.evaluate_raw("GaussianMixture::evaluate", x)?;
        let n = x.nrows();
        let labels = labels_from_resp_row(&resp_row, n, self.n_components);
        let resp = Mat::from_row_major_vec(resp_row, n, self.n_components).map_err(map_error)?;
        Ok((labels, resp, sample_ll))
    }

    fn evaluate_raw(&self, context: &str, x: MatRef<'_, f64>) -> SoResult<(Vec<f64>, Vec<f64>)> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} columns"),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat(context, x)?;
        let n = x.nrows();
        let p = self.n_features;
        let k_comp = self.n_components;
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let x_rm = RowMajorData::from_mat_ref(x);
        let (x_data, x_stride) = x_rm.as_parts();
        let mut means_row = vec![0.0_f64; k_comp * p];
        for k in 0..k_comp {
            let dst = &mut means_row[k * p..(k + 1) * p];
            for (j, slot) in dst.iter_mut().enumerate() {
                *slot = self.means[(k, j)];
            }
        }
        let needs_mat_bufs = matches!(self.cov_type, GmmCovType::Full | GmmCovType::Tied);
        let prepared = GmmPreparedCovs::prepare(
            &self.weights,
            &self.covariances,
            self.cov_type,
            p,
            None,
            true,
        )?;
        let e_view = GmmEstepView {
            x_data,
            x_stride,
            p,
            k_comp,
            means_row: &means_row,
            prepared: &prepared,
        };

        let req_chunks = if n >= 1024 && n.saturating_mul(p) >= 32_768 {
            4
        } else {
            1
        };
        let chunk_rows = n.div_ceil(req_chunks);
        let actual_chunks = n.div_ceil(chunk_rows);
        let mut scratches: Vec<GmmEstepScratch> = (0..actual_chunks)
            .map(|_| GmmEstepScratch::new(GMM_ESTEP_TILE_ROWS, p, k_comp, needs_mat_bufs))
            .collect();
        let mut resp_row = vec![0.0_f64; n * k_comp];
        let mut sample_ll = vec![0.0_f64; n];
        let _ = gmm_e_step_fused(
            &e_view,
            &mut resp_row,
            &mut sample_ll,
            &mut scratches,
            chunk_rows,
        )?;
        Ok((resp_row, sample_ll))
    }

    /// Compute per-sample log density $\ln p(x_i) = \ln \sum_{k=1}^K \hat{\pi}_k \mathcal{N}(x_i \mid \hat{\mu}_k, \hat{\Sigma}_k)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn score_samples(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let (_, sample_ll) = self.evaluate_raw("GaussianMixture::score_samples", x)?;
        Ok(sample_ll)
    }

    /// Compute posterior responsibility matrix $R \in [0, 1]^{m \times K}$ for observations `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let (resp_row, _) = self.evaluate_raw("GaussianMixture::predict_proba", x)?;
        Mat::from_row_major_vec(resp_row, x.nrows(), self.n_components).map_err(map_error)
    }

    /// Predict the most probable component index `0..K` for each row of `x`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GaussianMixture::predict_proba`].
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let (resp_row, _) = self.evaluate_raw("GaussianMixture::predict_proba", x)?;
        Ok(labels_from_resp_row(
            &resp_row,
            x.nrows(),
            self.n_components,
        ))
    }
}

// ============================================================================
// 6. Ledoit–Wolf, OAS & Graphical Lasso (High-Dimensional Cov & Precision)
// ============================================================================

/// Result of an analytical shrinkage covariance estimator ([`ledoit_wolf_cov`],
/// [`ledoit_wolf_cov_pairwise_nan`], or [`oas_cov`]).
///
/// # Degenerate Isotropy Convention
///
/// When $p = 1$, all columns are constant ($X_c \equiv 0$, $\mu = 0$), or the sample
/// covariance is already isotropic ($S = \mu I_p$, so $d_n^2 = 0$), every shrinkage
/// intensity $\rho \in [0, 1]$ produces the identical matrix $\hat{\Sigma} = \mu I_p$.
/// StatOxide canonically reports `shrinkage = 1.0` across all four shrinkage estimators
/// (including [`ledoit_wolf_cov_low_rank`]):
///
/// - **Continuity:** For any non-constant isotropic sample ($p \ge 2, \mu > 0$),
///   $\bar{b}_n^2 \ge \frac{p - 1}{n}\mu^2 > 0$ while $d_n^2 \to 0^+$, so both the
///   Ledoit–Wolf and OAS formulas satisfy the exact continuous limit
///   $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$.
/// - **Woodbury safety:** For [`LowRankLedoitWolfResult`], `shrinkage = 1.0` guarantees
///   `diag_shift = mu > 0` and `factor = 0` on isotropic SPD matrices instead of a
///   singular `diag_shift = 0.0`.
///
/// Note that `scikit-learn`'s `LedoitWolf` reports `0.0` in this degenerate case (jumping
/// discontinuously from `1.0` to `0.0` at $d_n^2 = 0$); both implementations return the
/// same covariance matrix $\hat{\Sigma} = \mu I_p$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShrinkageCovResult {
    /// Shrunk covariance estimate $\hat{\Sigma} = (1 - \hat{\rho}) S + \hat{\rho} \mu I_p$.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
    /// Optimal shrinkage intensity $\hat{\rho} \in [0, 1]$ (canonically `1.0` when $p = 1$,
    /// all columns are constant, or $S = \mu I_p$ within numerical isotropy tolerance).
    pub shrinkage: f64,
    /// Isotropic target scale $\mu = \operatorname{tr}(S) / p$.
    pub target_scale: f64,
}

pub(crate) use so_linalg::exact_pow2_scale;

/// Exact power-of-two factor $2^{-512}$ for pre-scaling near-`f64::MAX` matrices.
const POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);

/// Exact power-of-two factor $2^{+512}$ inverse to [`POW2_NEG_512`].
const POW2_POS_512: f64 = f64::from_bits(((1023 + 512) as u64) << 52);

/// Single-pass layout-aware scan computing column-wise `(min, max, sum)` while verifying
/// finiteness via the IEEE-754 absorbing-non-finite sum invariant (falling back to
/// `validate_finite_mat` for exact error indexing on any non-finite entry).
fn scan_col_min_max_sum(
    context: &str,
    x: MatRef<'_, f64>,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let n_chunks = if n >= 1024 && n.saturating_mul(p) >= 32_768 {
        (n / 1024).clamp(1, 8)
    } else {
        1
    };

    let scan_chunk = |r0: usize, r1: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut c_min = vec![f64::INFINITY; p];
        let mut c_max = vec![f64::NEG_INFINITY; p];
        let mut c_sum = vec![0.0_f64; p];
        if let Some((data, row_stride)) = x.try_strided_row_major() {
            let first_row = &data[r0 * row_stride..r0 * row_stride + p];
            c_min.copy_from_slice(first_row);
            c_max.copy_from_slice(first_row);
            let mut blk_sum = vec![0.0_f64; p];
            let mut i = r0;
            while i < r1 {
                let b_end = (i + 64).min(r1);
                blk_sum.fill(0.0);
                for row_idx in i..b_end {
                    let row = &data[row_idx * row_stride..row_idx * row_stride + p];
                    for (((mn, mx), bs), &v) in c_min
                        .iter_mut()
                        .zip(c_max.iter_mut())
                        .zip(blk_sum.iter_mut())
                        .zip(row.iter())
                    {
                        if v < *mn {
                            *mn = v;
                        }
                        if v > *mx {
                            *mx = v;
                        }
                        *bs += v;
                    }
                }
                for (cs, &bs) in c_sum.iter_mut().zip(blk_sum.iter()) {
                    *cs += bs;
                }
                i = b_end;
            }
        } else if let Some((data, col_stride)) = x.try_strided_col_major() {
            for j in 0..p {
                let col = &data[j * col_stride + r0..j * col_stride + r1];
                let mut mn = col[0];
                let mut mx = col[0];
                let mut total = 0.0_f64;
                for blk in col.chunks(64) {
                    let mut b_sum = 0.0_f64;
                    for &v in blk {
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                        b_sum += v;
                    }
                    total += b_sum;
                }
                c_min[j] = mn;
                c_max[j] = mx;
                c_sum[j] = total;
            }
        } else {
            for j in 0..p {
                let v0 = x[(r0, j)];
                c_min[j] = v0;
                c_max[j] = v0;
            }
            let mut blk_sum = vec![0.0_f64; p];
            let mut i = r0;
            while i < r1 {
                let b_end = (i + 64).min(r1);
                blk_sum.fill(0.0);
                for row_idx in i..b_end {
                    for j in 0..p {
                        let v = x[(row_idx, j)];
                        if v < c_min[j] {
                            c_min[j] = v;
                        }
                        if v > c_max[j] {
                            c_max[j] = v;
                        }
                        blk_sum[j] += v;
                    }
                }
                for (cs, &bs) in c_sum.iter_mut().zip(blk_sum.iter()) {
                    *cs += bs;
                }
                i = b_end;
            }
        }
        (c_min, c_max, c_sum)
    };

    let (col_min, col_max, col_sum) = if n_chunks == 1 {
        scan_chunk(0, n)
    } else {
        let parts: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_chunks)
            .into_par_iter()
            .map(|idx| {
                let (r0, r1) = chunk_bounds(n, n_chunks, idx);
                scan_chunk(r0, r1)
            })
            .collect();
        let mut iter = parts.into_iter();
        let (mut mn, mut mx, mut sm) = match iter.next() {
            Some(first) => first,
            None => return Ok((vec![0.0; p], vec![0.0; p], vec![0.0; p])),
        };
        for (c_mn, c_mx, c_sm) in iter {
            for (((a_mn, &b_mn), (a_mx, &b_mx)), (a_sm, &b_sm)) in mn
                .iter_mut()
                .zip(c_mn.iter())
                .zip(mx.iter_mut().zip(c_mx.iter()))
                .zip(sm.iter_mut().zip(c_sm.iter()))
            {
                if b_mn < *a_mn {
                    *a_mn = b_mn;
                }
                if b_mx > *a_mx {
                    *a_mx = b_mx;
                }
                *a_sm += b_sm;
            }
        }
        (mn, mx, sm)
    };

    let any_non_finite = col_sum.iter().any(|v| !v.is_finite())
        || col_min.iter().any(|v| !v.is_finite())
        || col_max.iter().any(|v| !v.is_finite());
    if any_non_finite {
        validate_finite_mat(context, x)?;
    }

    Ok((col_min, col_max, col_sum))
}

struct ColCenterEquilParams {
    px: f64,
    scale: f64,
    inv_scale: f64,
    use_mul_inv: bool,
    anchors: Vec<f64>,
    means_u: Vec<f64>,
    is_const: Vec<bool>,
    simple_fast: bool,
}

impl ColCenterEquilParams {
    #[inline]
    fn center_scale_entry(&self, val: f64, j: usize) -> f64 {
        if self.is_const[j] {
            return 0.0;
        }
        if self.simple_fast {
            val * self.inv_scale - self.means_u[j]
        } else {
            let shifted = if self.px == 1.0 {
                val - self.anchors[j]
            } else {
                val * self.px - self.anchors[j]
            };
            let u = if self.use_mul_inv {
                shifted * self.inv_scale
            } else {
                shifted / self.scale
            };
            u - self.means_u[j]
        }
    }
}

/// Compute exact power-of-two equilibration parameters and Sterbenz-anchored column means
/// for `x`. Returns `Ok(None)` if all columns are constant ($X_c \equiv 0$).
fn compute_col_center_equil_params(
    context: &str,
    x: MatRef<'_, f64>,
) -> SoResult<Option<ColCenterEquilParams>> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let (col_min, col_max, col_sum) = scan_col_min_max_sum(context, x)?;

    let mut global_max_abs = 0.0_f64;
    for (&mn, &mx) in col_min.iter().zip(col_max.iter()) {
        let a = mn.abs().max(mx.abs());
        if a > global_max_abs {
            global_max_abs = a;
        }
    }
    let px = if global_max_abs > 1.0e300 {
        POW2_NEG_512
    } else {
        1.0
    };

    let mut anchors = vec![0.0_f64; p];
    let mut is_const = vec![false; p];
    let mut any_const = false;
    let mut any_anchored = false;
    let mut any_needs_twopass = px != 1.0;
    let mut max_span = 0.0_f64;

    for j in 0..p {
        if col_min[j] == col_max[j] {
            is_const[j] = true;
            any_const = true;
            continue;
        }
        let lo = col_min[j] * px;
        let hi = col_max[j] * px;
        let anchor = sterbenz_anchor(lo, hi);
        anchors[j] = anchor;
        if anchor != 0.0 {
            any_anchored = true;
            any_needs_twopass = true;
        }
        let span = (hi - anchor) - (lo - anchor);
        if span > max_span {
            max_span = span;
        }
        let col_abs = lo.abs().max(hi.abs());
        if !col_sum[j].is_finite() || col_abs > 16.0 * span {
            any_needs_twopass = true;
        }
    }

    if max_span == 0.0 {
        return Ok(None);
    }

    let scale = exact_pow2_scale(max_span);
    let inv_scale = 1.0 / scale;
    let use_mul_inv = inv_scale.is_finite();
    if !use_mul_inv {
        any_needs_twopass = true;
    }

    let mut means_u = vec![0.0_f64; p];
    if !any_needs_twopass {
        for j in 0..p {
            if !is_const[j] {
                means_u[j] = (col_sum[j] * inv_scale) / nf;
            }
        }
    } else {
        for j in 0..p {
            if is_const[j] {
                continue;
            }
            let anchor = anchors[j];
            let mut s1 = NeumaierSum::new();
            for i in 0..n {
                let shifted = if px == 1.0 {
                    x[(i, j)] - anchor
                } else {
                    x[(i, j)] * px - anchor
                };
                let u = if use_mul_inv {
                    shifted * inv_scale
                } else {
                    shifted / scale
                };
                s1.add(u);
            }
            let m0 = s1.sum() / nf;
            let mut s2 = NeumaierSum::new();
            for i in 0..n {
                let shifted = if px == 1.0 {
                    x[(i, j)] - anchor
                } else {
                    x[(i, j)] * px - anchor
                };
                let u = if use_mul_inv {
                    shifted * inv_scale
                } else {
                    shifted / scale
                };
                s2.add(u - m0);
            }
            means_u[j] = m0 + s2.sum() / nf;
        }
    }

    let simple_fast = px == 1.0 && use_mul_inv && !any_const && !any_anchored;
    Ok(Some(ColCenterEquilParams {
        px,
        scale,
        inv_scale,
        use_mul_inv,
        anchors,
        means_u,
        is_const,
        simple_fast,
    }))
}

/// Fill row-major centered+equilibrated tile `dst[..t_rows * p]` for rows `t0..t1` of `x`
/// and return $\sum_{i=t_0}^{t_1-1} \|x_{c,i}\|_2^4$ simultaneously in one cache-friendly pass.
fn fill_centered_row_tile_and_norm4(
    x: MatRef<'_, f64>,
    params: &ColCenterEquilParams,
    t0: usize,
    t1: usize,
    dst: &mut [f64],
    r2_scratch: &mut [f64],
) -> f64 {
    let p = x.ncols();
    let t_rows = t1 - t0;
    let mut tile_norm4 = 0.0_f64;

    if let Some((data, row_stride)) = x.try_strided_row_major() {
        if params.simple_fast {
            let inv_scale = params.inv_scale;
            let means_u = &params.means_u;
            for local_i in 0..t_rows {
                let src = &data[(t0 + local_i) * row_stride..(t0 + local_i) * row_stride + p];
                let out_row = &mut dst[local_i * p..(local_i + 1) * p];
                let mut r2 = 0.0_f64;
                for ((o, &xv), &mu) in out_row.iter_mut().zip(src.iter()).zip(means_u.iter()) {
                    let v = xv * inv_scale - mu;
                    *o = v;
                    r2 += v * v;
                }
                tile_norm4 += r2 * r2;
            }
        } else {
            for local_i in 0..t_rows {
                let src = &data[(t0 + local_i) * row_stride..(t0 + local_i) * row_stride + p];
                let out_row = &mut dst[local_i * p..(local_i + 1) * p];
                let mut r2 = 0.0_f64;
                for (j, (o, &xv)) in out_row.iter_mut().zip(src.iter()).enumerate() {
                    let v = params.center_scale_entry(xv, j);
                    *o = v;
                    r2 += v * v;
                }
                tile_norm4 += r2 * r2;
            }
        }
    } else if let Some((data, col_stride)) = x.try_strided_col_major() {
        let r2_slice = &mut r2_scratch[..t_rows];
        r2_slice.fill(0.0);
        if params.simple_fast {
            let inv_scale = params.inv_scale;
            let means_u = &params.means_u;
            for (j, &mu) in means_u.iter().enumerate() {
                let col = &data[j * col_stride + t0..j * col_stride + t1];
                for (local_i, (&xv, r2_slot)) in col.iter().zip(r2_slice.iter_mut()).enumerate() {
                    let v = xv * inv_scale - mu;
                    dst[local_i * p + j] = v;
                    *r2_slot += v * v;
                }
            }
        } else {
            for j in 0..p {
                if params.is_const[j] {
                    for local_i in 0..t_rows {
                        dst[local_i * p + j] = 0.0;
                    }
                    continue;
                }
                let col = &data[j * col_stride + t0..j * col_stride + t1];
                for (local_i, (&xv, r2_slot)) in col.iter().zip(r2_slice.iter_mut()).enumerate() {
                    let v = params.center_scale_entry(xv, j);
                    dst[local_i * p + j] = v;
                    *r2_slot += v * v;
                }
            }
        }
        for &r2 in r2_slice.iter() {
            tile_norm4 += r2 * r2;
        }
    } else {
        for local_i in 0..t_rows {
            let out_row = &mut dst[local_i * p..(local_i + 1) * p];
            let mut r2 = 0.0_f64;
            for (j, o) in out_row.iter_mut().enumerate() {
                let v = params.center_scale_entry(x[(t0 + local_i, j)], j);
                *o = v;
                r2 += v * v;
            }
            tile_norm4 += r2 * r2;
        }
    }

    tile_norm4
}

/// Cancellation-free direct evaluation of $\sum_{i=0}^{n-1} \|x_{c,i} x_{c,i}^\top - S^{(0)}\|_F^2$
/// invoked automatically when $\sum_i \|x_{c,i}\|_2^4$ and $n \|S^{(0)}\|_F^2$ nearly cancel.
fn direct_lw_beta_sum_sq(
    x: MatRef<'_, f64>,
    params: &ColCenterEquilParams,
    s0_tilde: MatRef<'_, f64>,
) -> f64 {
    let n = x.nrows();
    let p = x.ncols();
    let mut row = vec![0.0_f64; p];
    let mut total = 0.0_f64;
    for i in 0..n {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = params.center_scale_entry(x[(i, j)], j);
        }
        let mut row_acc = 0.0_f64;
        for a in 0..p {
            let ra = row[a];
            let d_aa = ra * ra - s0_tilde[(a, a)];
            row_acc += d_aa * d_aa;
            let mut off = 0.0_f64;
            for b in (a + 1)..p {
                let d_ab = ra * row[b] - s0_tilde[(a, b)];
                off += d_ab * d_ab;
            }
            row_acc += 2.0 * off;
        }
        total += row_acc;
    }
    total
}

/// Center `x` column-wise via pre-scaled, Sterbenz-anchored centering and equilibrate $X_c$
/// by an exact power of two $s = 2^k$ with zero mantissa rounding.
///
/// Returns `Ok(None)` if $X_c \equiv 0$ (all columns constant); otherwise returns
/// `Ok(Some((x_c_tilde, scale, prescale)))` such that original centered data equals
/// `x_c_tilde * scale / prescale`.
fn center_and_equilibrate(x: MatRef<'_, f64>) -> SoResult<Option<(Mat<f64>, f64, f64)>> {
    let n = x.nrows();
    let p = x.ncols();
    let Some(params) = compute_col_center_equil_params("center_and_equilibrate", x)? else {
        return Ok(None);
    };
    let mut buf = vec![0.0_f64; n * p];
    let mut r2_scratch = vec![
        0.0_f64;
        if x.try_strided_row_major().is_some() {
            0
        } else {
            n
        }
    ];
    let _ = fill_centered_row_tile_and_norm4(x, &params, 0, n, &mut buf, &mut r2_scratch);
    let x_c = Mat::from_row_major_vec(buf, n, p).map_err(map_error)?;
    Ok(Some((x_c, params.scale, params.px)))
}

/// Exact analytical $O(n p^2)$ Ledoit–Wolf (2004) optimal shrinkage covariance estimator
/// toward the scaled identity target $\mu I_p$ with MLE (`ddof = 0`) denominator.
///
/// Thin wrapper over [`ledoit_wolf_cov_with_ddof`] with `ddof = 0`. Matches `scikit-learn`'s
/// `ledoit_wolf` to machine precision on non-isotropic data. On $p = 1$, exact/numerical
/// isotropy ($S = \mu I_p$), or all-constant inputs ($X_c \equiv 0, \mu = 0$), StatOxide
/// canonically reports `shrinkage = 1.0`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::InvalidInput`] if
/// $p == 0$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::NumericalInstability`] if the rescaled covariance or target scale overflows `f64::MAX`.
pub fn ledoit_wolf_cov(x: MatRef<'_, f64>) -> SoResult<ShrinkageCovResult> {
    ledoit_wolf_cov_with_ddof(x, 0)
}

/// Exact analytical $O(n p^2)$ Ledoit–Wolf (2004) optimal shrinkage covariance estimator
/// toward the scaled identity target $\mu I_p$ with configurable degrees-of-freedom offset
/// `ddof` (`0` for MLE $1/T$, `1` for unbiased $1/(T - 1)$ matching Schäfer–Strimmer 2005 /
/// R `corpcor` and complete-data [`ledoit_wolf_cov_pairwise_nan`]).
///
/// Uses exact power-of-two equilibration on centered data, cache-blocked BLAS-3 Gram tiles,
/// an $O(n p)$ quartic-norm $\beta^2$ identity with automatic cancellation fallback, and a
/// cancellation-free direct anisotropy norm so shrinkage intensity is scale-invariant and
/// covariance estimates are scale-equivariant across $c \in [10^{-140}, 10^{+140}]$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `ddof > 1` or $p == 0$,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on non-finite
/// values, or [`SoError::NumericalInstability`] if rescaling overflows `f64::MAX`.
pub fn ledoit_wolf_cov_with_ddof(x: MatRef<'_, f64>, ddof: usize) -> SoResult<ShrinkageCovResult> {
    if ddof > 1 {
        return Err(SoError::InvalidInput(format!(
            "ledoit_wolf_cov_with_ddof: ddof must be 0 or 1, got {ddof}"
        )));
    }
    if x.ncols() < 1 {
        return Err(SoError::InvalidInput(format!(
            "ledoit_wolf_cov_with_ddof: need at least 1 column(s), got {}",
            x.ncols()
        )));
    }
    if x.nrows() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "ledoit_wolf_cov_with_ddof".to_owned(),
            required: 2,
            actual: x.nrows(),
        });
    }
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let pf = p as f64;
    let dof = (n - ddof) as f64;
    let scale_ratio = nf / dof;

    let Some(params) = compute_col_center_equil_params("ledoit_wolf_cov_with_ddof", x)? else {
        return Ok(ShrinkageCovResult {
            covariance: Mat::<f64>::zeros(p, p),
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    };

    let (mut s0_tilde, sum_norm4) = if p <= 64 && n >= 512 {
        // L2-resident row-tiled streaming: avoids allocating a full n x p centered matrix,
        // fuses sum_i ||x_{c,i}||_2^4 with centering, and hits linearspan's row-major AVX2 Gram.
        let n_chunks = if n >= 2048 {
            8
        } else if n >= 1024 {
            4
        } else {
            2
        };
        let tile_base = (16_384 / p.max(1)).clamp(256, 512);
        let buf_cap = tile_base + 255;
        let needs_r2_buf = x.try_strided_row_major().is_none();

        let partials: Vec<SoResult<(Mat<f64>, f64)>> = (0..n_chunks)
            .into_par_iter()
            .map(|idx| {
                let (c_start, c_end) = chunk_bounds(n, n_chunks, idx);
                let mut tile_buf = vec![0.0_f64; buf_cap * p];
                let mut r2_scratch = vec![0.0_f64; if needs_r2_buf { buf_cap } else { 0 }];
                let mut local_gram = Mat::<f64>::zeros(p, p);
                let mut local_norm4 = 0.0_f64;

                let mut t0 = c_start;
                while t0 < c_end {
                    let rem = c_end - t0;
                    let t_rows = if rem <= buf_cap { rem } else { tile_base };
                    let t1 = t0 + t_rows;
                    let tile_slice = &mut tile_buf[..t_rows * p];
                    local_norm4 += fill_centered_row_tile_and_norm4(
                        x,
                        &params,
                        t0,
                        t1,
                        tile_slice,
                        &mut r2_scratch,
                    );
                    let tile_ref = mat_ref_row_major(tile_slice, t_rows, p)?;
                    let g_tile = safe_gram_xtx_with_par(tile_ref, Par::Seq)?;
                    mat_axpy_in_place(1.0, g_tile.as_ref(), local_gram.as_mut())?;
                    t0 = t1;
                }
                Ok((local_gram, local_norm4))
            })
            .collect();

        let mut total_gram = Mat::<f64>::zeros(p, p);
        let mut total_norm4 = 0.0_f64;
        for part in partials {
            let (g_part, n4_part) = part?;
            mat_axpy_in_place(1.0, g_part.as_ref(), total_gram.as_mut())?;
            total_norm4 += n4_part;
        }
        (total_gram, total_norm4)
    } else {
        let mut x_c_row = vec![0.0_f64; n * p];
        let needs_r2_buf = x.try_strided_row_major().is_none();
        let total_norm4 = if n >= 512 && n.saturating_mul(p) >= 65_536 {
            let req_chunks = 4usize;
            let chunk_rows = n.div_ceil(req_chunks);
            let chunk_n4: Vec<f64> = x_c_row
                .par_chunks_mut(chunk_rows * p)
                .enumerate()
                .map(|(idx, dst)| {
                    let t0 = idx * chunk_rows;
                    let t_rows = dst.len() / p;
                    let mut r2_scratch = vec![0.0_f64; if needs_r2_buf { t_rows } else { 0 }];
                    fill_centered_row_tile_and_norm4(
                        x,
                        &params,
                        t0,
                        t0 + t_rows,
                        dst,
                        &mut r2_scratch,
                    )
                })
                .collect();
            chunk_n4.into_iter().sum()
        } else {
            let mut r2_scratch = vec![0.0_f64; if needs_r2_buf { n } else { 0 }];
            fill_centered_row_tile_and_norm4(x, &params, 0, n, &mut x_c_row, &mut r2_scratch)
        };
        let x_c_ref = mat_ref_row_major(&x_c_row, n, p)?;
        let g = safe_gram_xtx(x_c_ref)?;
        (g, total_norm4)
    };

    mat_scal_in_place(1.0 / nf, s0_tilde.as_mut())?;
    let tr_s0 = trace(s0_tilde.as_ref())?;

    let mu0_tilde = tr_s0 / pf;
    let mut d_aniso0 = 0.0_f64;
    for j in 0..p {
        let dj = s0_tilde[(j, j)] - mu0_tilde;
        d_aniso0 += dj * dj;
        for i in (j + 1)..p {
            let v = s0_tilde[(i, j)];
            d_aniso0 += 2.0 * v * v;
        }
    }
    let s0_frob_sq = d_aniso0 + pf * mu0_tilde * mu0_tilde;
    let delta2_0 = d_aniso0 / pf;
    let tau_iso = (pf * f64::EPSILON * mu0_tilde).powi(2);

    // Exact O(n p) identity: sum_i ||x_i x_i^T - S^(0)||_F^2 = sum_i ||x_i||_2^4 - n ||S^(0)||_F^2,
    // with automatic cancellation-free direct fallback whenever term1 and term2 nearly cancel.
    let term1 = sum_norm4;
    let term2 = nf * s0_frob_sq;
    let raw_diff = term1 - term2;
    let beta_sum_sq = if term1 > 0.0 && raw_diff < 1e-8 * term1 {
        direct_lw_beta_sum_sq(x, &params, s0_tilde.as_ref())
    } else {
        raw_diff.max(0.0)
    };
    let beta_bar2_0 = (beta_sum_sq / (nf * nf * pf)).max(0.0);
    let shrinkage = if p == 1 || delta2_0 <= tau_iso {
        1.0
    } else {
        ((scale_ratio * beta_bar2_0).min(delta2_0) / delta2_0).clamp(0.0, 1.0)
    };

    let mu_tilde = scale_ratio * mu0_tilde;
    let mut covariance = Mat::from_fn(p, p, |i, j| {
        let s_ij = scale_ratio * s0_tilde[(i, j)];
        let v = if i == j {
            (1.0 - shrinkage) * s_ij + shrinkage * mu_tilde
        } else {
            (1.0 - shrinkage) * s_ij
        };
        unscale_cov_entry(v, params.scale, params.px)
    });
    let target_scale = unscale_cov_entry(mu_tilde, params.scale, params.px);
    if !target_scale.is_finite()
        || so_linalg::validate_finite_mat("covariance", covariance.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov_with_ddof: covariance overflows f64 range".to_owned(),
        ));
    }
    symmetrize(&mut covariance)?;

    Ok(ShrinkageCovResult {
        covariance,
        shrinkage,
        target_scale,
    })
}

/// Factorized $O(T^2 N)$ Ledoit–Wolf (2004) shrinkage covariance representation:
/// $\hat{\Sigma} = \texttt{diag\_shift} \cdot I_N + \texttt{factor}^\top \texttt{factor}$,
/// where `diag_shift = shrinkage * target_scale` and `factor` is $T \times N$.
///
/// Reconstructing the dense matrix $\hat{\Sigma}$ is unnecessary for portfolio / ridge /
/// Woodbury solves that consume the low-rank factor directly; whenever formed,
/// `diag_shift * I_N + factor^T * factor` matches [`ledoit_wolf_cov_with_ddof`] to machine precision.
///
/// # Degenerate Isotropy & Woodbury Invariant
///
/// When $N = 1$, all columns are constant ($X_c \equiv 0$, $\mu = 0$), or $S = \mu I_N$
/// within numerical isotropy tolerance, StatOxide canonically reports `shrinkage = 1.0`
/// (matching the continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$, whereas
/// `scikit-learn` reports `0.0`). On non-constant isotropic data ($\mu > 0$), this
/// guarantees `diag_shift = mu > 0` and `factor = 0`, keeping downstream
/// Sherman–Morrison–Woodbury inversions
/// $\hat{\Sigma}^{-1} = d^{-1} I_N - d^{-2} F^\top (I_T + d^{-1} F F^\top)^{-1} F$
/// well-conditioned ($\kappa = 1$) rather than dividing by `diag_shift = 0.0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowRankLedoitWolfResult {
    /// Scaled centered factor $\sqrt{(1 - \hat{\rho}) / (T - \text{ddof})} \, X_c \in \mathbb{R}^{T \times N}$
    /// (identically zero when `shrinkage == 1.0`, including isotropic and $N = 1$ inputs).
    #[serde(with = "serde_mat")]
    pub factor: Mat<f64>,
    /// Isotropic diagonal shift $\hat{\rho} \, \mu$ (equals $\mu > 0$ on isotropic SPD
    /// covariance so Woodbury solvers never invert `diag_shift == 0.0`, and `0.0` on
    /// all-constant zero-variance inputs).
    pub diag_shift: f64,
    /// Optimal shrinkage intensity $\hat{\rho} \in [0, 1]$ (canonically `1.0` when $N = 1$,
    /// all columns are constant, or $S = \mu I_N$ within numerical isotropy tolerance).
    pub shrinkage: f64,
    /// Isotropic target scale $\mu = \operatorname{tr}(S) / N$.
    pub target_scale: f64,
}

impl LowRankLedoitWolfResult {
    /// Zero-copy low-rank-plus-diagonal linear operator
    /// $\hat{\Sigma} = \texttt{factor}^\top \texttt{factor} + \texttt{diag\_shift} \cdot I_N$
    /// backed by [`so_linalg::LowRankPlusDiag`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `factor` or `diag_shift` is non-finite.
    pub fn as_operator(&self) -> SoResult<LowRankPlusDiag<'_>> {
        LowRankPlusDiag::with_scalar_diag(1.0, self.factor.as_ref(), self.diag_shift)
    }

    /// Compute matrix-vector product $\hat{\Sigma} v$ in $O(T N)$ time without materializing $\hat{\Sigma}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn matvec(&self, v: &[f64]) -> SoResult<Col<f64>> {
        match self.as_operator()?.matvec(v) {
            Ok(y) => Ok(y),
            Err(SoError::NumericalInstability(_))
                if mat_max_abs(self.factor.as_ref())? <= 1e90
                    && self.diag_shift.abs() <= 1e180
                    && inf_norm(v) <= 1e90 =>
            {
                let t = self.factor.nrows();
                let n = self.factor.ncols();
                let mut u = vec![0.0_f64; t];
                for (row, u_slot) in u.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (col, &vc) in v.iter().enumerate() {
                        acc += self.factor[(row, col)] * vc;
                    }
                    *u_slot = acc;
                }
                let mut out = Col::<f64>::zeros(n);
                for col in 0..n {
                    let mut acc = self.diag_shift * v[col];
                    for (row, &ur) in u.iter().enumerate() {
                        acc += self.factor[(row, col)] * ur;
                    }
                    out[col] = acc;
                }
                Ok(out)
            }
            Err(e) => Err(e),
        }
    }

    /// Compute quadratic form $v^\top \hat{\Sigma} v$ in $O(T N)$ time without materializing $\hat{\Sigma}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn quad_form(&self, v: &[f64]) -> SoResult<f64> {
        match self.as_operator()?.quad_form(v) {
            Ok(q) => Ok(q),
            Err(SoError::NumericalInstability(_))
                if mat_max_abs(self.factor.as_ref())? <= 1e75
                    && self.diag_shift.abs() <= 1e150
                    && inf_norm(v) <= 1e75 =>
            {
                let t = self.factor.nrows();
                let mut u = vec![0.0_f64; t];
                for (row, u_slot) in u.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (col, &vc) in v.iter().enumerate() {
                        acc += self.factor[(row, col)] * vc;
                    }
                    *u_slot = acc;
                }
                let u_norm = l2_norm(&u);
                let v_norm = l2_norm(v);
                Ok(u_norm * u_norm + self.diag_shift * (v_norm * v_norm))
            }
            Err(e) => Err(e),
        }
    }
}

#[inline]
fn unscale_cov_entry(v: f64, scale: f64, px: f64) -> f64 {
    let s1 = (v * scale) * scale;
    if px == 1.0 {
        s1
    } else {
        (s1 * POW2_POS_512) * POW2_POS_512
    }
}

/// Compact $O(T^2 N)$ Ledoit–Wolf (2004) shrinkage covariance estimator using the dual
/// $T \times T$ Gram matrix $K = X_c X_c^\top$ with MLE (`ddof = 0`) denominator, never
/// allocating an $N \times N$ covariance matrix when $N \ge T$.
///
/// Thin wrapper over [`ledoit_wolf_cov_low_rank_with_ddof`] with `ddof = 0`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $T < 2$, [`SoError::InvalidInput`] if
/// $N == 0$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::NumericalInstability`] if rescaling overflows `f64::MAX`.
pub fn ledoit_wolf_cov_low_rank(x: MatRef<'_, f64>) -> SoResult<LowRankLedoitWolfResult> {
    ledoit_wolf_cov_low_rank_with_ddof(x, 0)
}

/// Compact $O(T^2 N)$ Ledoit–Wolf (2004) shrinkage covariance estimator using the dual
/// $T \times T$ Gram matrix $K = X_c X_c^\top$ with configurable `ddof` (`0` or `1`), never
/// allocating an $N \times N$ covariance matrix when $N \ge T$.
///
/// Returns the factor representation $\hat{\Sigma} = \texttt{diag\_shift} \cdot I_N + \texttt{factor}^\top \texttt{factor}$
/// agreeing with [`ledoit_wolf_cov_with_ddof`] to machine precision for both `ddof = 0` and `ddof = 1`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `ddof > 1` or $N == 0$,
/// [`SoError::InsufficientObservations`] if $T < 2$, [`SoError::NonFiniteInput`] on non-finite
/// values, or [`SoError::NumericalInstability`] if rescaling overflows `f64::MAX`.
pub fn ledoit_wolf_cov_low_rank_with_ddof(
    x: MatRef<'_, f64>,
    ddof: usize,
) -> SoResult<LowRankLedoitWolfResult> {
    if ddof > 1 {
        return Err(SoError::InvalidInput(format!(
            "ledoit_wolf_cov_low_rank_with_ddof: ddof must be 0 or 1, got {ddof}"
        )));
    }
    validate_data_mat("ledoit_wolf_cov_low_rank_with_ddof", x, 2, 1)?;
    let t_obs = x.nrows();
    let n_vars = x.ncols();
    let tf = t_obs as f64;
    let nf = n_vars as f64;
    let dof = (t_obs - ddof) as f64;
    let scale_ratio = tf / dof;

    let Some((mut factor, scale, px)) = center_and_equilibrate(x)? else {
        return Ok(LowRankLedoitWolfResult {
            factor: Mat::<f64>::zeros(t_obs, n_vars),
            diag_shift: 0.0,
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    };

    // Dual T x T Gram matrix K = X_c_tilde * X_c_tilde^T (O(T^2 N) flops, O(T^2) memory).
    let k_mat = safe_gram_xtx(factor.as_ref().transpose())?;
    let mut tr_k = 0.0_f64;
    let mut sum_norm4 = 0.0_f64;
    let mut k_frob_sq = 0.0_f64;
    for t in 0..t_obs {
        let ktt = k_mat[(t, t)];
        tr_k += ktt;
        let ktt2 = ktt * ktt;
        sum_norm4 += ktt2;
        k_frob_sq += ktt2;
        for u in (t + 1)..t_obs {
            let ktu = k_mat[(t, u)];
            k_frob_sq += 2.0 * ktu * ktu;
        }
    }

    let tr_s0 = tr_k / tf;
    let mut s0_frob_sq = k_frob_sq / (tf * tf);
    let mu0_tilde = tr_s0 / nf;
    let mut delta2_0 = (s0_frob_sq / nf - mu0_tilde * mu0_tilde).max(0.0);

    // Near-isotropic small-N cancellation guard (only when N < T, so N x N < T x T).
    if n_vars < t_obs && delta2_0 <= 1e-12 * mu0_tilde * mu0_tilde {
        let s0_tilde = safe_gram_xtx(factor.as_ref())?;
        let mut d_aniso0 = 0.0_f64;
        for j in 0..n_vars {
            let dj = s0_tilde[(j, j)] / tf - mu0_tilde;
            d_aniso0 += dj * dj;
            for i in (j + 1)..n_vars {
                let v = s0_tilde[(i, j)] / tf;
                d_aniso0 += 2.0 * v * v;
            }
        }
        delta2_0 = d_aniso0 / nf;
        s0_frob_sq = d_aniso0 + nf * mu0_tilde * mu0_tilde;
    }

    let tau_iso = (nf * f64::EPSILON * mu0_tilde).powi(2);
    let beta_bar2_0 = ((sum_norm4 - tf * s0_frob_sq) / (tf * tf * nf)).max(0.0);
    let shrinkage = if n_vars == 1 || delta2_0 <= tau_iso {
        1.0
    } else {
        ((scale_ratio * beta_bar2_0).min(delta2_0) / delta2_0).clamp(0.0, 1.0)
    };

    let mu_tilde = scale_ratio * mu0_tilde;
    let coeff = ((1.0 - shrinkage) / dof).sqrt();
    let f_scale = if px == 1.0 {
        scale * coeff
    } else {
        (scale * coeff) * POW2_POS_512
    };
    let target_scale = unscale_cov_entry(mu_tilde, scale, px);
    let diag_shift = shrinkage * target_scale;
    if !f_scale.is_finite() || !target_scale.is_finite() || !diag_shift.is_finite() {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov_low_rank_with_ddof: covariance overflows f64 range".to_owned(),
        ));
    }

    mat_scal_in_place(f_scale, factor.as_mut())?;
    if so_linalg::validate_finite_mat("factor", factor.as_ref()).is_err() {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov_low_rank_with_ddof: scaled factor overflows f64 range".to_owned(),
        ));
    }

    Ok(LowRankLedoitWolfResult {
        factor,
        diag_shift,
        shrinkage,
        target_scale,
    })
}

/// Compute the $O(T N)$ centered sample-covariance factor
/// $B = \frac{1}{\sqrt{T - \texttt{ddof}}} X_c \in \mathbb{R}^{T \times N}$ satisfying
/// $B^\top B = \hat{\Sigma}_{\text{sample}}$, without ever allocating an $N \times N$ matrix.
///
/// Uses Sterbenz-anchored, pre-scaled, two-pass compensated centering (`center_and_equilibrate`)
/// for shift- and scale-invariant precision.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $N == 0$, [`SoError::InsufficientObservations`] if
/// $T == 0$ or $T \le \texttt{ddof}$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::NumericalInstability`] if the scaled factor overflows `f64::MAX`.
pub fn sample_cov_low_rank(x: MatRef<'_, f64>, ddof: usize) -> SoResult<Mat<f64>> {
    let t_obs = x.nrows();
    let n_vars = x.ncols();
    if n_vars == 0 {
        return Err(SoError::InvalidInput(
            "sample_cov_low_rank: matrix must have at least 1 column".to_owned(),
        ));
    }
    let required = ddof.saturating_add(1).max(1);
    if t_obs < required {
        return Err(SoError::InsufficientObservations {
            context: "sample_cov_low_rank".to_owned(),
            required,
            actual: t_obs,
        });
    }
    validate_finite_mat("sample_cov_low_rank", x)?;

    let Some((mut factor, scale, px)) = center_and_equilibrate(x)? else {
        return Ok(Mat::<f64>::zeros(t_obs, n_vars));
    };

    let inv_sqrt_dof = 1.0 / ((t_obs - ddof) as f64).sqrt();
    let f_scale = if px == 1.0 {
        scale * inv_sqrt_dof
    } else {
        (scale * inv_sqrt_dof) * POW2_POS_512
    };
    if !f_scale.is_finite() {
        return Err(SoError::NumericalInstability(
            "sample_cov_low_rank: scaled factor overflows f64 range".to_owned(),
        ));
    }
    mat_scal_in_place(f_scale, factor.as_mut())?;
    if validate_finite_mat("sample_cov_low_rank", factor.as_ref()).is_err() {
        return Err(SoError::NumericalInstability(
            "sample_cov_low_rank: scaled factor overflows f64 range".to_owned(),
        ));
    }
    Ok(factor)
}

/// Policy governing off-diagonal pairs $(i \ne j)$ with fewer than `min_periods` jointly
/// observed rows in [`ledoit_wolf_cov_pairwise_nan_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LowOverlapPolicy {
    /// Return [`SoError::InsufficientObservations`] whenever any pair has fewer than
    /// `min_periods` jointly observed rows (default).
    #[default]
    Error,
    /// Set insufficient-overlap off-diagonal entries $S_{ij} = S_{ji} = 0$ and $\hat{v}_{ij} = 0$
    /// while still rejecting any diagonal column with fewer than `min_periods` finite values.
    ZeroOffDiag,
}

/// Pairwise-complete NaN-masked Ledoit–Wolf shrinkage covariance estimator toward $\mu I_N$
/// with unbiased (`ddof = 1`) denominator, strict pairwise overlap checks
/// (`LowOverlapPolicy::Error`), and exact positive-semidefiniteness floor.
///
/// Thin wrapper over [`ledoit_wolf_cov_pairwise_nan_with_options`] with `ddof = 1` and
/// `LowOverlapPolicy::Error`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $N == 0$ or `min_periods < 2`,
/// [`SoError::InsufficientObservations`] if $T < \texttt{min\_periods}$ or any pair $(i, j)$ has
/// fewer than `min_periods` jointly observed rows, [`SoError::NonFiniteInput`] if any entry is
/// `±Inf`, or [`SoError::NumericalInstability`] on overflow.
pub fn ledoit_wolf_cov_pairwise_nan(
    x: MatRef<'_, f64>,
    min_periods: usize,
) -> SoResult<ShrinkageCovResult> {
    ledoit_wolf_cov_pairwise_nan_with_options(x, min_periods, 1, LowOverlapPolicy::Error)
}

/// Pairwise-complete NaN-masked Ledoit–Wolf shrinkage covariance estimator toward $\mu I_N$
/// with configurable `ddof` (`0` or `1`), explicit off-diagonal [`LowOverlapPolicy`], and exact
/// linear-shrinkage PSD floor.
///
/// Treats **only `NaN`** as missing (rejecting `±Inf` with [`SoError::NonFiniteInput`]).
/// Diagonal columns with fewer than `min_periods` finite observations **always** return
/// [`SoError::InsufficientObservations`] regardless of `low_overlap`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `ddof > 1`, $N == 0$, or `min_periods < 2`;
/// [`SoError::InsufficientObservations`] if $T < \texttt{min\_periods}$, any diagonal column has
/// fewer than `min_periods` observations, or any off-diagonal pair fails `min_periods` under
/// [`LowOverlapPolicy::Error`]; [`SoError::NonFiniteInput`] on `±Inf`; or
/// [`SoError::NumericalInstability`] on overflow.
pub fn ledoit_wolf_cov_pairwise_nan_with_options(
    x: MatRef<'_, f64>,
    min_periods: usize,
    ddof: usize,
    low_overlap: LowOverlapPolicy,
) -> SoResult<ShrinkageCovResult> {
    if ddof > 1 {
        return Err(SoError::InvalidInput(format!(
            "ledoit_wolf_cov_pairwise_nan_with_options: ddof must be 0 or 1, got {ddof}"
        )));
    }
    let t_obs = x.nrows();
    let n_vars = x.ncols();
    if n_vars == 0 {
        return Err(SoError::InvalidInput(
            "ledoit_wolf_cov_pairwise_nan_with_options: matrix must have at least 1 column"
                .to_owned(),
        ));
    }
    if min_periods < 2 {
        return Err(SoError::InvalidInput(format!(
            "ledoit_wolf_cov_pairwise_nan_with_options: min_periods must be at least 2, got {min_periods}"
        )));
    }
    if t_obs < min_periods {
        return Err(SoError::InsufficientObservations {
            context: "ledoit_wolf_cov_pairwise_nan_with_options".to_owned(),
            required: min_periods,
            actual: t_obs,
        });
    }

    let mut global_max_abs = 0.0_f64;
    let mut col_obs_counts = vec![0usize; n_vars];
    for j in 0..n_vars {
        let mut cnt = 0usize;
        for i in 0..t_obs {
            let v = x[(i, j)];
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "ledoit_wolf_cov_pairwise_nan_with_options".to_owned(),
                    index: i * n_vars + j,
                });
            }
            if !v.is_nan() {
                cnt += 1;
                let a = v.abs();
                if a > global_max_abs {
                    global_max_abs = a;
                }
            }
        }
        if cnt < min_periods {
            return Err(SoError::InsufficientObservations {
                context: format!("ledoit_wolf_cov_pairwise_nan_with_options column {j}"),
                required: min_periods,
                actual: cnt,
            });
        }
        col_obs_counts[j] = cnt;
    }

    let px = if global_max_abs > 1.0e300 {
        POW2_NEG_512
    } else {
        1.0
    };

    // Column-wise observed centering removes large offsets while leaving NaNs untouched
    // and leaving every pairwise deviation (x_{t,i} - mean_{i,(ij)}) mathematically invariant.
    let mut x_eq = Mat::<f64>::from_fn(t_obs, n_vars, |_, _| f64::NAN);
    let mut max_dev = 0.0_f64;
    for j in 0..n_vars {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
        }
        if min_v == max_v {
            for i in 0..t_obs {
                if !x[(i, j)].is_nan() {
                    x_eq[(i, j)] = 0.0;
                }
            }
            continue;
        }
        let anchor = sterbenz_anchor(min_v * px, max_v * px);
        let cnt_f = col_obs_counts[j] as f64;
        let mut sum = NeumaierSum::new();
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                sum.add(v * px - anchor);
            }
        }
        let mu0 = sum.sum() / cnt_f;
        let mut resid = NeumaierSum::new();
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                resid.add((v * px - anchor) - mu0);
            }
        }
        let delta = resid.sum() / cnt_f;
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                let d = ((v * px - anchor) - mu0) - delta;
                x_eq[(i, j)] = d;
                let a = d.abs();
                if a > max_dev {
                    max_dev = a;
                }
            }
        }
    }

    if max_dev == 0.0 {
        if low_overlap == LowOverlapPolicy::Error {
            // Still validate pairwise overlap counts for all off-diagonal pairs.
            for i in 0..n_vars {
                for j in 0..i {
                    let mut overlap = 0usize;
                    for t in 0..t_obs {
                        if !x_eq[(t, i)].is_nan() && !x_eq[(t, j)].is_nan() {
                            overlap += 1;
                        }
                    }
                    if overlap < min_periods {
                        return Err(SoError::InsufficientObservations {
                            context: format!(
                                "ledoit_wolf_cov_pairwise_nan_with_options pair ({i}, {j})"
                            ),
                            required: min_periods,
                            actual: overlap,
                        });
                    }
                }
            }
        }
        return Ok(ShrinkageCovResult {
            covariance: Mat::<f64>::zeros(n_vars, n_vars),
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    }

    let scale = exact_pow2_scale(max_dev);
    for j in 0..n_vars {
        for i in 0..t_obs {
            let v = x_eq[(i, j)];
            if !v.is_nan() {
                x_eq[(i, j)] = v / scale;
            }
        }
    }

    let mut s_tilde = Mat::<f64>::zeros(n_vars, n_vars);
    let mut beta_sum = 0.0_f64;
    let mut common_rows = Vec::with_capacity(t_obs);

    for i in 0..n_vars {
        for j in 0..=i {
            common_rows.clear();
            if i == j {
                for t in 0..t_obs {
                    if !x_eq[(t, i)].is_nan() {
                        common_rows.push(t);
                    }
                }
            } else {
                for t in 0..t_obs {
                    if !x_eq[(t, i)].is_nan() && !x_eq[(t, j)].is_nan() {
                        common_rows.push(t);
                    }
                }
            }
            let n_ij = common_rows.len();
            if n_ij < min_periods {
                if i == j || low_overlap == LowOverlapPolicy::Error {
                    return Err(SoError::InsufficientObservations {
                        context: format!(
                            "ledoit_wolf_cov_pairwise_nan_with_options pair ({i}, {j})"
                        ),
                        required: min_periods,
                        actual: n_ij,
                    });
                }
                s_tilde[(i, j)] = 0.0;
                continue;
            }
            let n_ijf = n_ij as f64;
            let dof = (n_ij - ddof) as f64;

            let (mean_i, mean_j) = if i == j {
                let mut s1 = NeumaierSum::new();
                for &t in &common_rows {
                    s1.add(x_eq[(t, i)]);
                }
                let m0 = s1.sum() / n_ijf;
                let mut r1 = NeumaierSum::new();
                for &t in &common_rows {
                    r1.add(x_eq[(t, i)] - m0);
                }
                let m = m0 + r1.sum() / n_ijf;
                (m, m)
            } else {
                let mut si = NeumaierSum::new();
                let mut sj = NeumaierSum::new();
                for &t in &common_rows {
                    si.add(x_eq[(t, i)]);
                    sj.add(x_eq[(t, j)]);
                }
                let mi0 = si.sum() / n_ijf;
                let mj0 = sj.sum() / n_ijf;
                let mut ri = NeumaierSum::new();
                let mut rj = NeumaierSum::new();
                for &t in &common_rows {
                    ri.add(x_eq[(t, i)] - mi0);
                    rj.add(x_eq[(t, j)] - mj0);
                }
                (mi0 + ri.sum() / n_ijf, mj0 + rj.sum() / n_ijf)
            };

            let mut cov_sum = NeumaierSum::new();
            for &t in &common_rows {
                let di = x_eq[(t, i)] - mean_i;
                let dj = if i == j { di } else { x_eq[(t, j)] - mean_j };
                cov_sum.add(di * dj);
            }
            let raw_sum = cov_sum.sum();
            let s_ij = raw_sum / dof;
            s_tilde[(i, j)] = s_ij;

            let c_ij = raw_sum / n_ijf;
            let mut v_sum = NeumaierSum::new();
            for &t in &common_rows {
                let di = x_eq[(t, i)] - mean_i;
                let dj = if i == j { di } else { x_eq[(t, j)] - mean_j };
                let diff = di * dj - c_ij;
                v_sum.add(diff * diff);
            }
            let v_ij = if ddof == 0 {
                v_sum.sum() / (n_ijf * n_ijf)
            } else {
                (n_ijf / (dof * dof * dof)) * v_sum.sum()
            };
            if i == j {
                beta_sum += v_ij;
            } else {
                beta_sum += 2.0 * v_ij;
            }
        }
    }
    mirror_lower_to_upper_in_place(s_tilde.as_mut())?;

    let nf = n_vars as f64;
    let tr_s = trace(s_tilde.as_ref())?;
    let mu_tilde = tr_s / nf;
    let mut d_aniso = 0.0_f64;
    for j in 0..n_vars {
        let dj = s_tilde[(j, j)] - mu_tilde;
        d_aniso += dj * dj;
        for i in (j + 1)..n_vars {
            let v = s_tilde[(i, j)];
            d_aniso += 2.0 * v * v;
        }
    }
    let delta2 = d_aniso / nf;
    let beta_bar2 = (beta_sum / nf).max(0.0);
    let tau_iso = (nf * f64::EPSILON * mu_tilde).powi(2);

    let rho_0 = if n_vars == 1 || delta2 <= tau_iso {
        1.0
    } else {
        (beta_bar2.min(delta2) / delta2).clamp(0.0, 1.0)
    };

    // Exact linear-shrinkage PSD floor when pairwise-complete S is indefinite.
    let eig = SymEigSolver::factor(s_tilde.as_ref())?;
    let lam_min = eig.eigenvalues()[0];
    let shrinkage = if lam_min < 0.0 {
        if mu_tilde > 0.0 {
            let psd_floor = (-lam_min) / (mu_tilde - lam_min);
            rho_0.max(psd_floor).clamp(0.0, 1.0)
        } else {
            1.0
        }
    } else {
        rho_0
    };

    let mut covariance = Mat::from_fn(n_vars, n_vars, |i, j| {
        let v = if i == j {
            (1.0 - shrinkage) * s_tilde[(i, i)] + shrinkage * mu_tilde
        } else {
            (1.0 - shrinkage) * s_tilde[(i, j)]
        };
        unscale_cov_entry(v, scale, px)
    });
    let target_scale = unscale_cov_entry(mu_tilde, scale, px);
    if !target_scale.is_finite()
        || so_linalg::validate_finite_mat("covariance", covariance.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov_pairwise_nan_with_options: covariance overflows f64 range".to_owned(),
        ));
    }
    symmetrize(&mut covariance)?;

    Ok(ShrinkageCovResult {
        covariance,
        shrinkage,
        target_scale,
    })
}

/// Causal exponentially weighted moving-average (EWMA) covariance estimator with unbiased
/// reliability weights and optional variance-preserving diagonal shrinkage.
///
/// With decay factor $\lambda = 2^{-1 / h}$ (`half_life = h > 0`) and weights
/// $w_t = \lambda^{T - 1 - t}$ for $t = 0, \dots, T - 1$, computes
///
/// $$\hat{\Sigma}_{\text{EWMA}} = \frac{1}{W_1 - W_2 / W_1}\sum_{t=0}^{T-1} w_t (x_t - \bar{x}_w)(x_t - \bar{x}_w)^\top$$
///
/// using the cancellation-free reliability denominator
/// $D_{\text{rel}} = \frac{2 S_1 + \max(S_1^2 - S_2, 0)}{1 + S_1}$ ($S_1 = \sum_{k=1}^{T-1}\lambda^k$,
/// $S_2 = \sum_{k=1}^{T-1}\lambda^{2k}$) and power-of-two equilibrated GEMM, matching
/// `pandas.DataFrame.ewm(halflife=h, adjust=True).cov()`.
///
/// When `diag_shrinkage > 0`, off-diagonal covariances are shrunk by `(1.0 - diag_shrinkage)`
/// while diagonal variances remain untouched:
/// $\hat{\Sigma}_{\text{shrunk}} = (1 - \alpha)\hat{\Sigma}_{\text{EWMA}} + \alpha\operatorname{diag}(\hat{\Sigma}_{\text{EWMA}})$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $T < 2$, [`SoError::InvalidInput`] if
/// $N == 0$, `half_life <= 0`, or `diag_shrinkage` is outside `[0.0, 1.0]`,
/// [`SoError::NonFiniteInput`] on non-finite inputs, or [`SoError::NumericalInstability`] if
/// `half_life` underflows the decay factor to zero (effective sample size = 1) or rescaling
/// overflows `f64::MAX`.
pub fn ewma_cov(x: MatRef<'_, f64>, half_life: f64, diag_shrinkage: f64) -> SoResult<Mat<f64>> {
    validate_data_mat("ewma_cov", x, 2, 1)?;
    validate_positive("ewma_cov::half_life", half_life)?;
    if !diag_shrinkage.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "ewma_cov::diag_shrinkage".to_owned(),
            index: 0,
        });
    }
    if !(0.0..=1.0).contains(&diag_shrinkage) {
        return Err(SoError::InvalidInput(format!(
            "ewma_cov: diag_shrinkage must be in [0, 1], got {diag_shrinkage}"
        )));
    }

    let t_obs = x.nrows();
    let n_vars = x.ncols();
    let mut weights = vec![0.0_f64; t_obs];
    weights[t_obs - 1] = 1.0;

    let mut s1_acc = NeumaierSum::new();
    let mut s2_acc = NeumaierSum::new();
    let decay_rate = std::f64::consts::LN_2 / half_life;
    for k in 1..t_obs {
        let wk = (-(k as f64) * decay_rate).exp();
        weights[t_obs - 1 - k] = wk;
        s1_acc.add(wk);
        s2_acc.add(wk * wk);
    }
    let s1 = s1_acc.sum();
    let s2 = s2_acc.sum();
    if s1 <= 0.0 || !s1.is_finite() {
        return Err(SoError::NumericalInstability(
            "ewma_cov: half_life underflowed decay factor to zero (effective sample size = 1)"
                .to_owned(),
        ));
    }

    let w1 = 1.0 + s1;
    let d_rel = (2.0 * s1 + (s1 * s1 - s2).max(0.0)) / w1;
    if d_rel <= 0.0 || !d_rel.is_finite() {
        return Err(SoError::NumericalInstability(
            "ewma_cov: non-positive reliability denominator".to_owned(),
        ));
    }

    let mut global_max_abs = 0.0_f64;
    for t in 0..t_obs {
        if weights[t] == 0.0 {
            continue;
        }
        for j in 0..n_vars {
            let a = x[(t, j)].abs();
            if a > global_max_abs {
                global_max_abs = a;
            }
        }
    }
    let px = if global_max_abs > 1.0e300 {
        POW2_NEG_512
    } else {
        1.0
    };

    // Anchor each column at its most recent observation x_{T-1,j} (weight 1.0) so weighted
    // deviations stay full-precision even under huge offsets and tiny half_life.
    // Rows whose decay weight underflowed to 0.0 contribute identically zero and are skipped
    // so historical outliers cannot pollute `max_dev` / `scale`.
    let mut dev = Mat::<f64>::zeros(t_obs, n_vars);
    let mut max_dev = 0.0_f64;
    for j in 0..n_vars {
        let anchor = x[(t_obs - 1, j)] * px;
        let mut num = NeumaierSum::new();
        for t in 0..(t_obs - 1) {
            let wt = weights[t];
            if wt > 0.0 {
                num.add(wt * (x[(t, j)] * px - anchor));
            }
        }
        let delta0 = num.sum() / w1;
        let mut rnum = NeumaierSum::new();
        for t in 0..(t_obs - 1) {
            let wt = weights[t];
            if wt > 0.0 {
                rnum.add(wt * ((x[(t, j)] * px - anchor) - delta0));
            }
        }
        rnum.add(-delta0);
        let delta_w = delta0 + rnum.sum() / w1;

        for t in 0..(t_obs - 1) {
            if weights[t] == 0.0 {
                continue;
            }
            let d = (x[(t, j)] * px - anchor) - delta_w;
            dev[(t, j)] = d;
            let a = d.abs();
            if a > max_dev {
                max_dev = a;
            }
        }
        let d_last = -delta_w;
        dev[(t_obs - 1, j)] = d_last;
        let a_last = d_last.abs();
        if a_last > max_dev {
            max_dev = a_last;
        }
    }

    if max_dev == 0.0 {
        return Ok(Mat::<f64>::zeros(n_vars, n_vars));
    }

    let scale = exact_pow2_scale(max_dev);
    let sqrt_d_rel = d_rel.sqrt();
    let mut whitened = Mat::<f64>::zeros(t_obs, n_vars);
    for t in 0..t_obs {
        let wt = weights[t];
        if wt <= 0.0 {
            continue;
        }
        let ratio = wt / d_rel;
        if ratio.is_finite() {
            let row_factor = ratio.sqrt();
            if row_factor > 0.0 {
                for j in 0..n_vars {
                    whitened[(t, j)] = row_factor * (dev[(t, j)] / scale);
                }
            }
        } else {
            // Only possible when d_rel is subnormal and wt == 1.0 (t == T - 1), where
            // dev[(t, j)] = O(S_1) cancels sqrt_d_rel = O(sqrt(S_1)) without overflow.
            let sw = wt.sqrt();
            for j in 0..n_vars {
                whitened[(t, j)] = (sw * (dev[(t, j)] / scale)) / sqrt_d_rel;
            }
        }
    }

    let mut cov = safe_gram_xtx(whitened.as_ref())?;
    let off_factor = 1.0 - diag_shrinkage;
    for j in 0..n_vars {
        for i in 0..n_vars {
            let base = unscale_cov_entry(cov[(i, j)], scale, px);
            cov[(i, j)] = if i == j { base } else { base * off_factor };
        }
    }
    if so_linalg::validate_finite_mat("cov", cov.as_ref()).is_err() {
        return Err(SoError::NumericalInstability(
            "ewma_cov: covariance overflows f64 range".to_owned(),
        ));
    }
    symmetrize(&mut cov)?;
    Ok(cov)
}

/// Fill a centered+equilibrated tile for rows `t0..t1` in native input layout (`RowMajor` when
/// `x` is strided row-major; `ColMajor` otherwise) without strided scatter or transpose.
/// Returns `true` if `dst` is populated row-major, `false` if column-major.
fn fill_centered_native_tile_buf(
    x: MatRef<'_, f64>,
    params: &ColCenterEquilParams,
    t0: usize,
    t1: usize,
    dst: &mut [f64],
) -> bool {
    let p = x.ncols();
    let t_rows = t1 - t0;

    if let Some((data, row_stride)) = x.try_strided_row_major() {
        if params.simple_fast {
            let inv_scale = params.inv_scale;
            let means_u = &params.means_u;
            for local_i in 0..t_rows {
                let src = &data[(t0 + local_i) * row_stride..(t0 + local_i) * row_stride + p];
                let out_row = &mut dst[local_i * p..(local_i + 1) * p];
                for ((o, &xv), &mu) in out_row.iter_mut().zip(src.iter()).zip(means_u.iter()) {
                    *o = xv * inv_scale - mu;
                }
            }
        } else {
            for local_i in 0..t_rows {
                let src = &data[(t0 + local_i) * row_stride..(t0 + local_i) * row_stride + p];
                let out_row = &mut dst[local_i * p..(local_i + 1) * p];
                for (j, (o, &xv)) in out_row.iter_mut().zip(src.iter()).enumerate() {
                    *o = params.center_scale_entry(xv, j);
                }
            }
        }
        true
    } else if let Some((data, col_stride)) = x.try_strided_col_major() {
        if params.simple_fast {
            let inv_scale = params.inv_scale;
            let means_u = &params.means_u;
            for (j, &mu) in means_u.iter().enumerate() {
                let src = &data[j * col_stride + t0..j * col_stride + t1];
                let out_col = &mut dst[j * t_rows..(j + 1) * t_rows];
                for (o, &xv) in out_col.iter_mut().zip(src.iter()) {
                    *o = xv * inv_scale - mu;
                }
            }
        } else {
            for j in 0..p {
                let out_col = &mut dst[j * t_rows..(j + 1) * t_rows];
                if params.is_const[j] {
                    out_col.fill(0.0);
                    continue;
                }
                let src = &data[j * col_stride + t0..j * col_stride + t1];
                for (o, &xv) in out_col.iter_mut().zip(src.iter()) {
                    *o = params.center_scale_entry(xv, j);
                }
            }
        }
        false
    } else {
        for j in 0..p {
            let out_col = &mut dst[j * t_rows..(j + 1) * t_rows];
            if params.is_const[j] {
                out_col.fill(0.0);
                continue;
            }
            for (local_i, o) in out_col.iter_mut().enumerate() {
                *o = params.center_scale_entry(x[(t0 + local_i, j)], j);
            }
        }
        false
    }
}

/// Compute $X_{c,\text{tilde}}^\top X_{c,\text{tilde}}$ via L2-resident native-layout tiled
/// streaming with deterministic chunk reduction (zero full-$n \times p$ allocation or transpose).
fn centered_gram_native_tiled(
    x: MatRef<'_, f64>,
    params: &ColCenterEquilParams,
) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();

    if p <= 128 && n >= 512 {
        let n_chunks = if n >= 2048 {
            8
        } else if n >= 1024 {
            4
        } else {
            2
        };
        let tile_base = (16_384 / p.max(1)).clamp(256, 512);
        let buf_cap = tile_base + 255;

        let partials: Vec<SoResult<Mat<f64>>> = (0..n_chunks)
            .into_par_iter()
            .map(|idx| {
                let (c_start, c_end) = chunk_bounds(n, n_chunks, idx);
                let mut tile_buf = vec![0.0_f64; buf_cap * p];
                let mut local_gram = Mat::<f64>::zeros(p, p);
                let mut t0 = c_start;
                while t0 < c_end {
                    let rem = c_end - t0;
                    let t_rows = if rem <= buf_cap { rem } else { tile_base };
                    let t1 = t0 + t_rows;
                    let is_rm = fill_centered_native_tile_buf(
                        x,
                        params,
                        t0,
                        t1,
                        &mut tile_buf[..t_rows * p],
                    );
                    let slice = &tile_buf[..t_rows * p];
                    let tile_ref = if is_rm {
                        mat_ref_row_major(slice, t_rows, p)?
                    } else {
                        mat_ref_col_major(slice, t_rows, p)?
                    };
                    let g_tile = safe_gram_xtx_with_par(tile_ref, Par::Seq)?;
                    mat_axpy_in_place(1.0, g_tile.as_ref(), local_gram.as_mut())?;
                    t0 = t1;
                }
                Ok(local_gram)
            })
            .collect();

        let mut total_gram = Mat::<f64>::zeros(p, p);
        for part in partials {
            let g_part = part?;
            mat_axpy_in_place(1.0, g_part.as_ref(), total_gram.as_mut())?;
        }
        Ok(total_gram)
    } else {
        let tile_base = if n <= 512 {
            n
        } else {
            (16_384 / p.max(1)).clamp(128, 512)
        };
        let buf_cap = if n <= 512 { n } else { tile_base + 127 };
        let use_seq = p <= 64;
        let mut tile_buf = vec![0.0_f64; buf_cap * p];
        if n <= buf_cap {
            let is_rm = fill_centered_native_tile_buf(x, params, 0, n, &mut tile_buf[..n * p]);
            let slice = &tile_buf[..n * p];
            let tile_ref = if is_rm {
                mat_ref_row_major(slice, n, p)?
            } else {
                mat_ref_col_major(slice, n, p)?
            };
            if use_seq {
                safe_gram_xtx_with_par(tile_ref, Par::Seq)
            } else {
                safe_gram_xtx(tile_ref)
            }
        } else {
            let mut total_gram = Mat::<f64>::zeros(p, p);
            let mut t0 = 0usize;
            while t0 < n {
                let rem = n - t0;
                let t_rows = if rem <= buf_cap { rem } else { tile_base };
                let t1 = t0 + t_rows;
                let is_rm =
                    fill_centered_native_tile_buf(x, params, t0, t1, &mut tile_buf[..t_rows * p]);
                let slice = &tile_buf[..t_rows * p];
                let tile_ref = if is_rm {
                    mat_ref_row_major(slice, t_rows, p)?
                } else {
                    mat_ref_col_major(slice, t_rows, p)?
                };
                let g_tile = if use_seq {
                    safe_gram_xtx_with_par(tile_ref, Par::Seq)?
                } else {
                    safe_gram_xtx(tile_ref)?
                };
                mat_axpy_in_place(1.0, g_tile.as_ref(), total_gram.as_mut())?;
                t0 = t1;
            }
            Ok(total_gram)
        }
    }
}

/// Oracle Approximating Shrinkage (OAS — Chen, Wiesel, Eldar & Hero 2010) analytical
/// shrinkage covariance estimator toward $\mu I_p$.
///
/// Implements the exact Chen et al. (2010) Eq. (23) OAS shrinkage formula, including the
/// $(1 - 2/p)\operatorname{tr}(\hat{\Sigma}^2)$ and $(n + 1 - 2/p)$ finite-$p$ terms
/// (note that `scikit-learn`'s `OAS` drops the $2/p$ term). Uses exact power-of-two
/// equilibration, native-layout L2-tiled Gram streaming, and a cancellation-free anisotropy
/// norm for scale equivariance across $c \in [10^{-100}, 10^{+100}]$.
///
/// On $p = 1$, exact/numerical isotropy ($S = \mu I_p$), or all-constant inputs, StatOxide
/// canonically reports `shrinkage = 1.0` — the exact continuous limit
/// $\lim_{d_n^2 \to 0^+} \hat{\rho}_{\text{OAS}} = 1.0$ (with $\hat{\Sigma} = \mu I_p$;
/// note `scikit-learn` reports `0.0` at exact isotropy).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::InvalidInput`] if
/// $p == 0$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::NumericalInstability`] if the rescaled covariance or target scale overflows `f64::MAX`.
pub fn oas_cov(x: MatRef<'_, f64>) -> SoResult<ShrinkageCovResult> {
    if x.ncols() < 1 {
        return Err(SoError::InvalidInput(format!(
            "oas_cov: need at least 1 column(s), got {}",
            x.ncols()
        )));
    }
    if x.nrows() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "oas_cov".to_owned(),
            required: 2,
            actual: x.nrows(),
        });
    }
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let pf = p as f64;

    let Some(params) = compute_col_center_equil_params("oas_cov", x)? else {
        return Ok(ShrinkageCovResult {
            covariance: Mat::<f64>::zeros(p, p),
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    };

    let mut s_tilde = centered_gram_native_tiled(x, &params)?;
    mat_scal_in_place(1.0 / nf, s_tilde.as_mut())?;
    let tr_s = trace(s_tilde.as_ref())?;
    let mu_tilde = tr_s / pf;
    let mut d_aniso = 0.0_f64;
    for j in 0..p {
        let dj = s_tilde[(j, j)] - mu_tilde;
        d_aniso += dj * dj;
        for i in (j + 1)..p {
            let v = s_tilde[(i, j)];
            d_aniso += 2.0 * v * v;
        }
    }
    let tr_s2 = d_aniso + pf * mu_tilde * mu_tilde;
    let tr_s_sq = tr_s * tr_s;
    let tau_iso = (pf * f64::EPSILON * mu_tilde).powi(2);

    let shrinkage = if p == 1 || d_aniso <= pf * tau_iso {
        1.0
    } else {
        let num = (1.0 - 2.0 / pf) * tr_s2 + tr_s_sq;
        let den = (nf + 1.0 - 2.0 / pf) * d_aniso;
        (num / den).clamp(0.0, 1.0)
    };

    let mut covariance = Mat::from_fn(p, p, |i, j| {
        let v = if i == j {
            (1.0 - shrinkage) * s_tilde[(i, i)] + shrinkage * mu_tilde
        } else {
            (1.0 - shrinkage) * s_tilde[(i, j)]
        };
        unscale_cov_entry(v, params.scale, params.px)
    });
    let target_scale = unscale_cov_entry(mu_tilde, params.scale, params.px);
    if !target_scale.is_finite()
        || so_linalg::validate_finite_mat("covariance", covariance.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "oas_cov: covariance overflows f64 range".to_owned(),
        ));
    }
    symmetrize(&mut covariance)?;

    Ok(ShrinkageCovResult {
        covariance,
        shrinkage,
        target_scale,
    })
}

/// Result of Graphical Lasso sparse inverse covariance estimation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphicalLassoResult {
    /// Estimated covariance matrix $\hat{W} = \hat{\Theta}^{-1} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
    /// Estimated sparse precision matrix $\hat{\Theta} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub precision: Mat<f64>,
    /// L1 penalty strength $\alpha \ge 0$ applied to off-diagonal entries of $\Theta$.
    pub alpha: f64,
    /// Primal-dual optimality gap $\operatorname{tr}(S \hat{\Theta}) + \alpha \sum_{i \ne j} |\hat{\Theta}_{ij}| - p$.
    pub dual_gap: f64,
    /// Number of outer block coordinate-descent sweeps completed.
    pub iterations: usize,
    /// Whether the stopping criterion was satisfied before `max_iter`.
    pub converged: bool,
}

#[inline]
fn soft_thresh(z: f64, alpha: f64) -> f64 {
    if z > alpha {
        z - alpha
    } else if z < -alpha {
        z + alpha
    } else {
        0.0
    }
}

/// Graphical Lasso (Friedman, Hastie & Tibshirani 2008) block coordinate descent solving
/// $\min_{\Theta \succ 0} -\ln|\Theta| + \operatorname{tr}(S \Theta) + \alpha \sum_{i \ne j} |\Theta_{ij}|$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `sample_cov` is not square/symmetric, has non-positive
/// diagonal, `alpha < 0`, `tol <= 0`, or `max_iter == 0`; [`SoError::NonFiniteInput`] on
/// non-finite values; or [`SoError::SingularMatrix`] if `alpha == 0` and `sample_cov` is singular.
pub fn graphical_lasso(
    sample_cov: MatRef<'_, f64>,
    alpha: f64,
    tol: f64,
    max_iter: usize,
) -> SoResult<GraphicalLassoResult> {
    validate_square_symmetric("graphical_lasso", sample_cov)?;
    validate_non_negative("graphical_lasso::alpha", alpha)?;
    validate_positive("graphical_lasso::tol", tol)?;
    if max_iter == 0 {
        return Err(SoError::InvalidInput(
            "graphical_lasso: max_iter must be at least 1".to_owned(),
        ));
    }

    let p = sample_cov.nrows();
    let mut max_diag = 0.0_f64;
    for i in 0..p {
        let di = sample_cov[(i, i)];
        if di <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "graphical_lasso: diagonal entry ({i}, {i}) must be strictly positive, got {di}"
            )));
        }
        max_diag = max_diag.max(di);
    }

    if p == 1 {
        let w = sample_cov.to_owned_mat();
        let inv = 1.0 / sample_cov[(0, 0)];
        if !inv.is_finite() {
            return Err(SoError::NumericalInstability(
                "graphical_lasso: precision overflows f64 range".to_owned(),
            ));
        }
        let mut prec = Mat::<f64>::zeros(1, 1);
        prec[(0, 0)] = inv;
        return Ok(GraphicalLassoResult {
            covariance: w,
            precision: prec,
            alpha,
            dual_gap: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    // Power-of-two covariance equilibration: S_tilde = S / s, alpha_tilde = alpha / s
    // keeps max_i S_tilde_{ii} in [1, 2) with 0-ULP mantissa loss so thresholds and
    // precision reconstruction are strictly scale-equivariant across [1e-150, 1e150].
    let scale = crate::utils::exact_pow2_scale(max_diag).max(f64::MIN_POSITIVE);
    let s_tilde = Mat::from_fn(p, p, |i, j| sample_cov[(i, j)] / scale);
    let alpha_tilde = alpha / scale;
    if !alpha_tilde.is_finite() {
        return Err(SoError::NumericalInstability(
            "graphical_lasso: equilibrated regularization overflows f64 range".to_owned(),
        ));
    }

    if alpha == 0.0 {
        let chol = CholeskySolver::factor(s_tilde.as_ref())?;
        let prec_tilde = chol.inverse()?;
        let mut prec = Mat::from_fn(p, p, |i, j| prec_tilde[(i, j)] / scale);
        if validate_finite_mat("graphical_lasso precision", prec.as_ref()).is_err() {
            return Err(SoError::NumericalInstability(
                "graphical_lasso: precision overflows f64 range".to_owned(),
            ));
        }
        symmetrize(&mut prec)?;
        return Ok(GraphicalLassoResult {
            covariance: sample_cov.to_owned_mat(),
            precision: prec,
            alpha: 0.0,
            dual_gap: 0.0,
            iterations: 1,
            converged: true,
        });
    }

    // Initialize W_tilde = diag(S_tilde) + soft-thresholded off-diagonals for SPD start
    let mut w_tilde = Mat::from_fn(p, p, |i, j| {
        if i == j {
            s_tilde[(i, i)]
        } else {
            soft_thresh(s_tilde[(i, j)], alpha_tilde)
        }
    });
    if CholeskySolver::factor(w_tilde.as_ref()).is_err() {
        w_tilde = Mat::from_fn(p, p, |i, j| if i == j { s_tilde[(i, i)] } else { 0.0 });
    }

    let pm1 = p - 1;
    // Warm-started regression coefficients beta^{(j)} of length p - 1 for each held-out column j
    let mut betas = vec![vec![0.0_f64; pm1]; p];
    let mut converged = false;
    let mut iterations = 0usize;

    let mut off_scale = 0.0_f64;
    let mut off_count = 0usize;
    for j in 0..p {
        for i in (j + 1)..p {
            off_scale += s_tilde[(i, j)].abs();
            off_count += 1;
        }
    }
    let avg_off = if off_count > 0 {
        (off_scale / (off_count as f64)).max(1.0)
    } else {
        1.0
    };
    let abs_tol = tol * avg_off;
    let inner_tol = (tol * 1e-3).min(1e-11);

    let mut others = Vec::with_capacity(pm1);
    let mut w11_beta = vec![0.0_f64; pm1];

    for iter in 0..max_iter {
        iterations = iter + 1;
        let mut max_w_diff = 0.0_f64;

        for j in 0..p {
            others.clear();
            for i in 0..p {
                if i != j {
                    others.push(i);
                }
            }

            let beta = &mut betas[j];
            // Precompute current w11 * beta
            for (k, &idx_k) in others.iter().enumerate() {
                let mut acc = 0.0_f64;
                for (l, &idx_l) in others.iter().enumerate() {
                    if beta[l] != 0.0 {
                        acc += w_tilde[(idx_k, idx_l)] * beta[l];
                    }
                }
                w11_beta[k] = acc;
            }

            // Inner coordinate descent on 0.5 * beta^T W11 beta - s12^T beta + alpha_tilde * ||beta||_1
            for _ in 0..500 {
                let mut inner_max = 0.0_f64;
                for (k, &idx_k) in others.iter().enumerate() {
                    let diag_k = w_tilde[(idx_k, idx_k)];
                    let old_bk = beta[k];
                    let r_k = s_tilde[(idx_k, j)] - (w11_beta[k] - diag_k * old_bk);
                    let new_bk = soft_thresh(r_k, alpha_tilde) / diag_k;
                    let delta = new_bk - old_bk;
                    if delta != 0.0 {
                        beta[k] = new_bk;
                        inner_max = inner_max.max(delta.abs());
                        for (l, &idx_l) in others.iter().enumerate() {
                            w11_beta[l] += w_tilde[(idx_l, idx_k)] * delta;
                        }
                    }
                }
                if inner_max <= inner_tol {
                    break;
                }
            }

            // Update column & row j of W_tilde: w12 = W11 * beta
            for (k, &idx_k) in others.iter().enumerate() {
                let new_val = w11_beta[k];
                let diff = (new_val - w_tilde[(idx_k, j)]).abs();
                if diff > max_w_diff {
                    max_w_diff = diff;
                }
                w_tilde[(idx_k, j)] = new_val;
                w_tilde[(j, idx_k)] = new_val;
            }
        }

        if max_w_diff <= abs_tol {
            converged = true;
            break;
        }
    }

    // Reconstruct sparse precision matrix Theta_tilde in O(1) scaled units
    let mut prec_tilde = Mat::<f64>::zeros(p, p);
    for (j, beta) in betas.iter().enumerate() {
        others.clear();
        for i in 0..p {
            if i != j {
                others.push(i);
            }
        }
        let mut dot_wb = 0.0_f64;
        for (k, &idx_k) in others.iter().enumerate() {
            dot_wb += w_tilde[(idx_k, j)] * beta[k];
        }
        let denom = (w_tilde[(j, j)] - dot_wb).max(1e-12);
        let theta_jj = 1.0 / denom;
        prec_tilde[(j, j)] = theta_jj;
        for (k, &idx_k) in others.iter().enumerate() {
            prec_tilde[(idx_k, j)] = -theta_jj * beta[k];
        }
    }
    symmetrize(&mut prec_tilde)?;
    // Clean exact near-zero symmetrization noise in dimensionless O(1) units
    for j in 0..p {
        for i in (j + 1)..p {
            if prec_tilde[(i, j)].abs() < 1e-12 {
                prec_tilde[(i, j)] = 0.0;
                prec_tilde[(j, i)] = 0.0;
            }
        }
    }

    // Exact scale-invariant duality gap: tr(S_tilde Theta_tilde) + alpha_tilde * ||Theta_tilde||_{1,off} - p
    let tr_st = match so_linalg::frobenius_inner(s_tilde.as_ref(), prec_tilde.as_ref()) {
        Ok(v) => v,
        Err(SoError::NumericalInstability(_))
            if mat_max_abs(s_tilde.as_ref())? <= 1e100
                && mat_max_abs(prec_tilde.as_ref())? <= 1e100 =>
        {
            0.0
        }
        Err(e) => return Err(e),
    };
    let mut l1_off = 0.0_f64;
    for j in 0..p {
        for i in 0..p {
            if i != j {
                l1_off += prec_tilde[(i, j)].abs();
            }
        }
    }
    let dual_gap = (tr_st + alpha_tilde * l1_off - (p as f64)).abs();

    // Unscale W = scale * W_tilde and Theta = Theta_tilde / scale
    let w = Mat::from_fn(p, p, |i, j| w_tilde[(i, j)] * scale);
    let precision = Mat::from_fn(p, p, |i, j| prec_tilde[(i, j)] / scale);
    if !dual_gap.is_finite()
        || validate_finite_mat("graphical_lasso covariance", w.as_ref()).is_err()
        || validate_finite_mat("graphical_lasso precision", precision.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "graphical_lasso: covariance, precision, or dual_gap overflowed f64 range".to_owned(),
        ));
    }

    Ok(GraphicalLassoResult {
        covariance: w,
        precision,
        alpha,
        dual_gap,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_ledoit_wolf(x: MatRef<'_, f64>) -> (f64, f64, Mat<f64>) {
        let n = x.nrows();
        let p = x.ncols();
        let nf = n as f64;
        let pf = p as f64;
        let mut means = vec![0.0_f64; p];
        for j in 0..p {
            let mut s = 0.0_f64;
            for i in 0..n {
                s += x[(i, j)];
            }
            means[j] = s / nf;
        }
        let xc = Mat::from_fn(n, p, |i, j| x[(i, j)] - means[j]);
        let mut s = Mat::<f64>::zeros(p, p);
        for i in 0..n {
            for a in 0..p {
                let xa = xc[(i, a)] / nf;
                s[(a, a)] += xa * xc[(i, a)];
                for b in (a + 1)..p {
                    let v = xa * xc[(i, b)];
                    s[(a, b)] += v;
                    s[(b, a)] += v;
                }
            }
        }
        let mu = (0..p).map(|j| s[(j, j)]).sum::<f64>() / pf;
        let mut d2 = 0.0_f64;
        for a in 0..p {
            let da = s[(a, a)] - mu;
            d2 += da * da;
            for b in (a + 1)..p {
                let v = s[(a, b)];
                d2 += 2.0 * v * v;
            }
        }
        let delta2 = d2 / pf;

        let mut b2 = 0.0_f64;
        for i in 0..n {
            for a in 0..p {
                let xa = xc[(i, a)];
                let daa = xa * xa - s[(a, a)];
                b2 += daa * daa;
                for b in (a + 1)..p {
                    let dab = xa * xc[(i, b)] - s[(a, b)];
                    b2 += 2.0 * dab * dab;
                }
            }
        }
        let beta_bar2 = b2 / (nf * nf * pf);
        let shrinkage = if p == 1 || delta2 <= (pf * f64::EPSILON * mu).powi(2) {
            1.0
        } else {
            (beta_bar2.min(delta2) / delta2).clamp(0.0, 1.0)
        };
        let cov = Mat::from_fn(p, p, |a, b| {
            if a == b {
                (1.0 - shrinkage) * s[(a, a)] + shrinkage * mu
            } else {
                (1.0 - shrinkage) * s[(a, b)]
            }
        });
        (shrinkage, mu, cov)
    }

    fn brute_force_gmm_eval(x: MatRef<'_, f64>, model: &GaussianMixture) -> (Vec<f64>, Mat<f64>) {
        let n = x.nrows();
        let p = x.ncols();
        let k_comp = model.n_components;
        let const_term = -(p as f64) * HALF_LN_2PI;
        let mut chols = Vec::with_capacity(k_comp);
        for cov in &model.covariances {
            chols.push(cholesky_with_jitter(cov.as_ref()).unwrap());
        }
        let mut sample_ll = Vec::with_capacity(n);
        let mut resp = Mat::<f64>::zeros(n, k_comp);
        let mut diff = vec![0.0_f64; p];
        let mut lw = vec![0.0_f64; k_comp];
        for i in 0..n {
            for k in 0..k_comp {
                for j in 0..p {
                    diff[j] = x[(i, j)] - model.means[(k, j)];
                }
                solve_lower_in_place(chols[k].lower_factor(), &mut diff).unwrap();
                let z = l2_norm(&diff);
                lw[k] = model.weights[k].max(1e-300).ln() + const_term
                    - 0.5 * chols[k].log_det()
                    - 0.5 * z * z;
            }
            let lse = logsumexp(&lw);
            sample_ll.push(lse);
            for k in 0..k_comp {
                resp[(i, k)] = (lw[k] - lse).exp();
            }
        }
        (sample_ll, resp)
    }

    #[test]
    fn ledoit_wolf_cov_cancellation_fallback_rank1_constant_and_tiled_parity() {
        // 1. Exact antipodal rank-1: x_i = (-1)^i * v => sum ||x_i||^4 == n ||S||_F^2 (100% cancel!)
        let v = [1.5_f64, -2.25, 0.75, 3.0];
        let n_r1 = 16usize;
        let p_r1 = v.len();
        let x_antipodal = Mat::from_fn(n_r1, p_r1, |i, j| if i % 2 == 0 { v[j] } else { -v[j] });
        let lw_r1 = ledoit_wolf_cov(x_antipodal.as_ref()).unwrap();
        assert_eq!(
            lw_r1.shrinkage, 0.0,
            "antipodal rank-1 has zero sample covariance variance (beta^2 == 0)"
        );
        for a in 0..p_r1 {
            for b in 0..p_r1 {
                assert!((lw_r1.covariance[(a, b)] - v[a] * v[b]).abs() < 1e-14);
            }
        }

        // 2. Near-antipodal perturbed rank-1: triggers `raw_diff < 1e-8 * term1` direct fallback!
        let mut rng = SoRng::seed(20_261);
        let x_near_r1 = Mat::from_fn(24, p_r1, |i, j| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let eps = 1e-6 * rng.standard_normal();
            (sign + eps) * v[j]
        });
        let lw_near = ledoit_wolf_cov(x_near_r1.as_ref()).unwrap();
        let (ref_shr, ref_mu, ref_cov) = brute_force_ledoit_wolf(x_near_r1.as_ref());
        assert!(ref_shr > 0.0 && ref_shr < 1e-10);
        let rel_shr = (lw_near.shrinkage - ref_shr).abs() / ref_shr;
        assert!(
            rel_shr < 1e-9,
            "cancellation fallback shrinkage mismatch: got {:e}, ref {:e}, rel={rel_shr:e}",
            lw_near.shrinkage,
            ref_shr
        );
        assert!((lw_near.target_scale - ref_mu).abs() < 1e-13);
        for a in 0..p_r1 {
            for b in 0..p_r1 {
                assert!((lw_near.covariance[(a, b)] - ref_cov[(a, b)]).abs() < 1e-13);
            }
        }

        // 3. All-constant matrix -> canonical shrinkage == 1.0, zero covariance.
        let x_const = Mat::from_fn(600, 6, |_, j| (j as f64 + 1.0) * 0.3);
        let lw_const = ledoit_wolf_cov(x_const.as_ref()).unwrap();
        assert_eq!(lw_const.shrinkage, 1.0);
        assert_eq!(lw_const.target_scale, 0.0);
        for a in 0..6 {
            for b in 0..6 {
                assert_eq!(lw_const.covariance[(a, b)], 0.0);
            }
        }

        // 4. Tiled parallel path (n = 1500, p = 30) matches brute-force exact Ledoit-Wolf.
        let n_big = 1_500usize;
        let p_big = 30usize;
        let mut row_data = vec![0.0_f64; n_big * p_big];
        for i in 0..n_big {
            let f0 = rng.standard_normal();
            let f1 = rng.standard_normal();
            for j in 0..p_big {
                let loading0 = ((j + 1) as f64 * 0.17).sin();
                let loading1 = ((j + 1) as f64 * 0.31).cos();
                row_data[i * p_big + j] =
                    loading0 * f0 + 0.6 * loading1 * f1 + 0.5 * rng.standard_normal();
            }
        }
        let x_rm = mat_ref_row_major(&row_data, n_big, p_big).unwrap();
        let lw_big = ledoit_wolf_cov(x_rm).unwrap();
        let (big_shr, big_mu, big_cov) = brute_force_ledoit_wolf(x_rm);
        assert!(
            (lw_big.shrinkage - big_shr).abs() < 1e-14,
            "tiled shrinkage err={:e}",
            (lw_big.shrinkage - big_shr).abs()
        );
        assert!((lw_big.target_scale - big_mu).abs() < 1e-14);
        for a in 0..p_big {
            for b in 0..p_big {
                assert!(
                    (lw_big.covariance[(a, b)] - big_cov[(a, b)]).abs() < 1e-14,
                    "tiled cov({a},{b}) mismatch"
                );
            }
        }
    }

    #[test]
    fn ledoit_wolf_cov_extreme_scales_and_c_vs_f_order_parity() {
        let mut rng = SoRng::seed(20_262);
        let n = 1_200usize;
        let p = 12usize;
        let mut row_major = vec![0.0_f64; n * p];
        for i in 0..n {
            let common = rng.standard_normal();
            for j in 0..p {
                row_major[i * p + j] =
                    (0.4 + 0.15 * j as f64) * common + 0.7 * rng.standard_normal();
            }
        }
        let mut col_major = vec![0.0_f64; n * p];
        for j in 0..p {
            for i in 0..n {
                col_major[j * n + i] = row_major[i * p + j];
            }
        }

        // Exact C-order vs F-order bit-for-bit parity on tiled parallel path.
        let x_c = mat_ref_row_major(&row_major, n, p).unwrap();
        let x_f = mat_ref_col_major(&col_major, n, p).unwrap();
        let lw_c = ledoit_wolf_cov(x_c).unwrap();
        let lw_f = ledoit_wolf_cov(x_f).unwrap();
        assert_eq!(lw_c.shrinkage.to_bits(), lw_f.shrinkage.to_bits());
        assert_eq!(lw_c.target_scale.to_bits(), lw_f.target_scale.to_bits());
        for a in 0..p {
            for b in 0..p {
                assert_eq!(
                    lw_c.covariance[(a, b)].to_bits(),
                    lw_f.covariance[(a, b)].to_bits()
                );
            }
        }

        // Extreme scale equivariance at 1e-140 and 1e140 (where c^4 = 1e+-560 overflows/underflows).
        for &scale_c in &[1e-140_f64, 1e140_f64] {
            let scaled_rm: Vec<f64> = row_major.iter().map(|&v| v * scale_c).collect();
            let x_s = mat_ref_row_major(&scaled_rm, n, p).unwrap();
            let lw_s = ledoit_wolf_cov(x_s).unwrap();
            assert!(
                (lw_s.shrinkage - lw_c.shrinkage).abs() < 1e-13,
                "scale={scale_c:e} shrinkage drift: {} vs {}",
                lw_s.shrinkage,
                lw_c.shrinkage
            );
            let c2 = scale_c * scale_c;
            let rel_mu =
                (lw_s.target_scale - lw_c.target_scale * c2).abs() / (lw_c.target_scale * c2);
            assert!(rel_mu < 1e-12, "scale={scale_c:e} mu rel err={rel_mu:e}");
            for a in 0..p {
                for b in 0..p {
                    let want = lw_c.covariance[(a, b)] * c2;
                    let rel = (lw_s.covariance[(a, b)] - want).abs() / want.abs().max(1e-300);
                    assert!(
                        rel < 1e-12,
                        "scale={scale_c:e} cov({a},{b}) rel err={rel:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn gmm_all_cov_types_exact_ll_responsibilities_and_fit_and_evaluate_parity() {
        let mut rng = SoRng::seed(20_263);
        let n_per = 600usize;
        let k_comp = 3usize;
        let p = 10usize;
        let n = n_per * k_comp;
        // Strongly separated clusters produce extreme responsibilities (< 2^-280), exercising
        // both the provable 0-ULP skip bound and the BLAS-3 ordinary-range guard.
        let mut row_data = vec![0.0_f64; n * p];
        for c in 0..k_comp {
            for i in 0..n_per {
                let row = c * n_per + i;
                for j in 0..p {
                    let shift = if c == 0 && j < 4 {
                        -6.0
                    } else if c == 1 && j < 4 {
                        6.0
                    } else if c == 2 && (4..8).contains(&j) {
                        6.0
                    } else {
                        0.0
                    };
                    let noise = if c == 1 {
                        1.25 * rng.standard_normal()
                    } else {
                        0.85 * rng.standard_normal()
                    };
                    row_data[row * p + j] = shift + noise;
                }
            }
        }
        let x_rm = mat_ref_row_major(&row_data, n, p).unwrap();
        let x_cm = Mat::from_fn(n, p, |i, j| row_data[i * p + j]);

        for cov_type in [
            GmmCovType::Full,
            GmmCovType::Tied,
            GmmCovType::Diag,
            GmmCovType::Spherical,
        ] {
            let cfg = GmmConfig {
                max_iter: 100,
                tol: 1e-6,
                reg_covar: 1e-6,
                n_init: 1,
                seed: 42,
            };
            let (model_rm, labels_rm, resp_rm, scores_rm) =
                GaussianMixture::fit_and_evaluate(x_rm, k_comp, cov_type, &cfg).unwrap();
            let fit_cm = GaussianMixture::fit(x_cm.as_ref(), k_comp, cov_type, &cfg).unwrap();
            assert!(model_rm.converged);
            assert_eq!(model_rm.iterations, fit_cm.iterations);
            assert_eq!(
                model_rm.log_likelihood.to_bits(),
                fit_cm.log_likelihood.to_bits(),
                "C-order vs F-order bit parity failed for {cov_type:?}"
            );

            // Consistency between fused fit_and_evaluate and standalone predict/predict_proba/score_samples.
            let pred_lbl = model_rm.predict(x_rm).unwrap();
            let pred_resp = model_rm.predict_proba(x_rm).unwrap();
            let pred_scores = model_rm.score_samples(x_rm).unwrap();
            assert_eq!(labels_rm, pred_lbl);
            for i in 0..n {
                assert!((scores_rm[i] - pred_scores[i]).abs() < 1e-14);
                for k in 0..k_comp {
                    assert!((resp_rm[(i, k)] - pred_resp[(i, k)]).abs() < 1e-14);
                }
            }

            // Independent brute-force Cholesky forward-substitution log-likelihood & responsibility check.
            let (bf_ll, bf_resp) = brute_force_gmm_eval(x_rm, &model_rm);
            let sum_bf_ll: f64 = bf_ll.iter().sum();
            assert!(
                (model_rm.log_likelihood - sum_bf_ll).abs() < 1e-10,
                "{cov_type:?}: total LL mismatch {} vs {sum_bf_ll}",
                model_rm.log_likelihood
            );
            for i in 0..n {
                assert!(
                    (scores_rm[i] - bf_ll[i]).abs() < 1e-11,
                    "{cov_type:?}: row {i} LL mismatch"
                );
                for k in 0..k_comp {
                    assert!(
                        (resp_rm[(i, k)] - bf_resp[(i, k)]).abs() < 1e-11,
                        "{cov_type:?}: row {i} comp {k} resp mismatch"
                    );
                }
            }
        }

        // Non-converged (max_iter = 1) fit_and_evaluate must still match final-parameter predict_proba/score_samples.
        let cfg_nc = GmmConfig {
            max_iter: 1,
            tol: 1e-9,
            reg_covar: 1e-6,
            n_init: 1,
            seed: 42,
        };
        let (model_nc, labels_nc, resp_nc, scores_nc) =
            GaussianMixture::fit_and_evaluate(x_rm, k_comp, GmmCovType::Full, &cfg_nc).unwrap();
        assert!(!model_nc.converged);
        assert_eq!(labels_nc, model_nc.predict(x_rm).unwrap());
        let check_resp = model_nc.predict_proba(x_rm).unwrap();
        let check_scores = model_nc.score_samples(x_rm).unwrap();
        for i in 0..n {
            assert!((scores_nc[i] - check_scores[i]).abs() < 1e-14);
            for k in 0..k_comp {
                assert!((resp_nc[(i, k)] - check_resp[(i, k)]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn gmm_small_scale_1e_minus_8_diag_spherical_parity_with_full_tied() {
        let mut rng = SoRng::seed(20_264);
        let n_per = 120usize;
        let k_comp = 3usize;
        let p = 6usize;
        let n = n_per * k_comp;
        let mut base_row = vec![0.0_f64; n * p];
        for c in 0..k_comp {
            for i in 0..n_per {
                let row = c * n_per + i;
                for j in 0..p {
                    let shift = if c == 0 && j < 2 {
                        -5.0
                    } else if c == 1 && j < 2 {
                        5.0
                    } else if c == 2 && (2..4).contains(&j) {
                        5.0
                    } else {
                        0.0
                    };
                    base_row[row * p + j] = shift + 0.8 * rng.standard_normal();
                }
            }
        }
        let scale = 1.0e-8_f64;
        let scaled_row: Vec<f64> = base_row.iter().map(|&v| v * scale).collect();
        let x_base = mat_ref_row_major(&base_row, n, p).unwrap();
        let x_scaled = mat_ref_row_major(&scaled_row, n, p).unwrap();

        let cfg_base = GmmConfig {
            max_iter: 100,
            tol: 1e-7,
            reg_covar: 1e-6,
            n_init: 1,
            seed: 7,
        };
        let cfg_scaled = GmmConfig {
            max_iter: 100,
            tol: 1e-7,
            reg_covar: 1e-6 * scale * scale,
            n_init: 1,
            seed: 7,
        };
        let ll_shift = -((n * p) as f64) * scale.ln();

        // 1. Scale-equivariance at 1e-8 (variances ~6.4e-17 << 1e-12) across all 4 covariance types.
        let mut scaled_models = Vec::new();
        let mut scaled_labels = Vec::new();
        for cov_type in [
            GmmCovType::Full,
            GmmCovType::Tied,
            GmmCovType::Diag,
            GmmCovType::Spherical,
        ] {
            let (m_base, lbl_base, resp_base, _) =
                GaussianMixture::fit_and_evaluate(x_base, k_comp, cov_type, &cfg_base).unwrap();
            let (m_sc, lbl_sc, resp_sc, scores_sc) =
                GaussianMixture::fit_and_evaluate(x_scaled, k_comp, cov_type, &cfg_scaled).unwrap();
            assert!(m_base.converged && m_sc.converged);
            assert_eq!(
                lbl_sc, lbl_base,
                "{cov_type:?} labels drifted at 1e-8 scale"
            );
            assert!(
                ((m_sc.log_likelihood - (m_base.log_likelihood + ll_shift)).abs()) < 1e-8,
                "{cov_type:?} LL scale shift mismatch: got {}, expected {}",
                m_sc.log_likelihood,
                m_base.log_likelihood + ll_shift
            );
            for i in 0..n {
                for k in 0..k_comp {
                    assert!(
                        (resp_sc[(i, k)] - resp_base[(i, k)]).abs() < 1e-10,
                        "{cov_type:?} resp drift at 1e-8 scale (row {i}, comp {k})"
                    );
                }
            }

            // Independent brute-force Cholesky full-covariance verification at 1e-8 scale.
            let (bf_ll, bf_resp) = brute_force_gmm_eval(x_scaled, &m_sc);
            for i in 0..n {
                assert!(
                    (scores_sc[i] - bf_ll[i]).abs() < 1e-11,
                    "{cov_type:?} 1e-8 score vs brute-force mismatch at row {i}"
                );
                for k in 0..k_comp {
                    assert!(
                        (resp_sc[(i, k)] - bf_resp[(i, k)]).abs() < 1e-11,
                        "{cov_type:?} 1e-8 resp vs brute-force mismatch at ({i},{k})"
                    );
                }
            }
            scaled_models.push(m_sc);
            scaled_labels.push(lbl_sc);
        }

        // 2. Direct evaluation parity: Diag vs Full and Spherical vs Tied/Full on identical 1e-16-variance models.
        assert_eq!(scaled_labels[2], scaled_labels[0]);
        assert_eq!(scaled_labels[3], scaled_labels[1]);

        let m_diag = &scaled_models[2];
        let mut m_diag_as_full = m_diag.clone();
        m_diag_as_full.cov_type = GmmCovType::Full;
        let (lbl_d, resp_d, ll_d) = m_diag.evaluate(x_scaled).unwrap();
        let (lbl_df, resp_df, ll_df) = m_diag_as_full.evaluate(x_scaled).unwrap();
        assert_eq!(lbl_d, lbl_df);
        for i in 0..n {
            assert!((ll_d[i] - ll_df[i]).abs() < 1e-11);
            for k in 0..k_comp {
                assert!((resp_d[(i, k)] - resp_df[(i, k)]).abs() < 1e-11);
            }
        }

        let m_sph = &scaled_models[3];
        let mut m_sph_as_full = m_sph.clone();
        m_sph_as_full.cov_type = GmmCovType::Full;
        let (lbl_s, resp_s, ll_s) = m_sph.evaluate(x_scaled).unwrap();
        let (lbl_sf, resp_sf, ll_sf) = m_sph_as_full.evaluate(x_scaled).unwrap();
        assert_eq!(lbl_s, lbl_sf);
        for i in 0..n {
            assert!((ll_s[i] - ll_sf[i]).abs() < 1e-11);
            for k in 0..k_comp {
                assert!((resp_s[(i, k)] - resp_sf[(i, k)]).abs() < 1e-11);
            }
        }

        // Tied spherical covariance evaluated as Spherical vs Tied must agree to machine precision.
        let mut m_tied_iso = m_sph.clone();
        let shared_cov = m_sph.covariances[0].clone();
        m_tied_iso.covariances = vec![shared_cov; k_comp];
        let mut m_tied_ref = m_tied_iso.clone();
        m_tied_ref.cov_type = GmmCovType::Tied;
        let (lbl_ts, resp_ts, ll_ts) = m_tied_iso.evaluate(x_scaled).unwrap();
        let (lbl_tt, resp_tt, ll_tt) = m_tied_ref.evaluate(x_scaled).unwrap();
        assert_eq!(lbl_ts, lbl_tt);
        for i in 0..n {
            assert!((ll_ts[i] - ll_tt[i]).abs() < 1e-11);
            for k in 0..k_comp {
                assert!((resp_ts[(i, k)] - resp_tt[(i, k)]).abs() < 1e-11);
            }
        }
    }

    /// Independent unpruned textbook Chen et al. (2010) Eq. (23) OAS oracle.
    fn textbook_oas_oracle(x: MatRef<'_, f64>) -> (f64, f64, Mat<f64>) {
        let n = x.nrows();
        let p = x.ncols();
        let nf = n as f64;
        let pf = p as f64;
        let mut means = vec![0.0_f64; p];
        for (j, slot) in means.iter_mut().enumerate() {
            let mut s1 = NeumaierSum::new();
            for i in 0..n {
                s1.add(x[(i, j)]);
            }
            let m0 = s1.sum() / nf;
            let mut s2 = NeumaierSum::new();
            for i in 0..n {
                s2.add(x[(i, j)] - m0);
            }
            *slot = m0 + s2.sum() / nf;
        }
        let mut s = Mat::<f64>::zeros(p, p);
        for a in 0..p {
            for b in a..p {
                let mut acc = NeumaierSum::new();
                for i in 0..n {
                    acc.add((x[(i, a)] - means[a]) * (x[(i, b)] - means[b]));
                }
                let v = acc.sum() / nf;
                s[(a, b)] = v;
                s[(b, a)] = v;
            }
        }
        let tr_s: f64 = (0..p).map(|j| s[(j, j)]).sum();
        let mu = tr_s / pf;
        let mut tr_s2 = 0.0_f64;
        for a in 0..p {
            for b in 0..p {
                let v = s[(a, b)];
                tr_s2 += v * v;
            }
        }
        let d_aniso = (tr_s2 - pf * mu * mu).max(0.0);
        let shrinkage = if p == 1 || d_aniso <= (pf * f64::EPSILON * mu).powi(2) * pf {
            1.0
        } else {
            let num = (1.0 - 2.0 / pf) * tr_s2 + tr_s * tr_s;
            let den = (nf + 1.0 - 2.0 / pf) * d_aniso;
            (num / den).clamp(0.0, 1.0)
        };
        let cov = Mat::from_fn(p, p, |a, b| {
            if a == b {
                (1.0 - shrinkage) * s[(a, a)] + shrinkage * mu
            } else {
                (1.0 - shrinkage) * s[(a, b)]
            }
        });
        (shrinkage, mu, cov)
    }

    /// Independent unpruned textbook two-sample Hotelling $T^2$ oracle.
    fn textbook_hotelling_2samp_oracle(
        x1: MatRef<'_, f64>,
        x2: MatRef<'_, f64>,
    ) -> SoResult<(f64, f64, f64, Vec<f64>)> {
        let n1 = x1.nrows();
        let n2 = x2.nrows();
        let p = x1.ncols();
        let n1f = n1 as f64;
        let n2f = n2 as f64;
        let pf = p as f64;
        let denom = (n1 + n2 - 2) as f64;

        let mean_of = |x: MatRef<'_, f64>| -> Vec<f64> {
            let m = x.nrows();
            let mf = m as f64;
            let mut out = vec![0.0_f64; p];
            for (j, slot) in out.iter_mut().enumerate() {
                let mut s1 = NeumaierSum::new();
                for i in 0..m {
                    s1.add(x[(i, j)]);
                }
                let m0 = s1.sum() / mf;
                let mut s2 = NeumaierSum::new();
                for i in 0..m {
                    s2.add(x[(i, j)] - m0);
                }
                *slot = m0 + s2.sum() / mf;
            }
            out
        };

        let m1 = mean_of(x1);
        let m2 = mean_of(x2);
        let diff: Vec<f64> = m1.iter().zip(m2.iter()).map(|(&a, &b)| a - b).collect();

        let mut s_pool = Mat::<f64>::zeros(p, p);
        for a in 0..p {
            for b in a..p {
                let mut acc = NeumaierSum::new();
                for i in 0..n1 {
                    acc.add((x1[(i, a)] - m1[a]) * (x1[(i, b)] - m1[b]));
                }
                for i in 0..n2 {
                    acc.add((x2[(i, a)] - m2[a]) * (x2[(i, b)] - m2[b]));
                }
                let v = acc.sum() / denom;
                s_pool[(a, b)] = v;
                s_pool[(b, a)] = v;
            }
        }
        let chol = CholeskySolver::factor_with_par(s_pool.as_ref(), Par::Seq)?;
        let mut z = diff.clone();
        solve_lower_in_place(chol.lower_factor(), &mut z)?;
        let zn = l2_norm(&z);
        let t2 = ((n1f * n2f) / (n1f + n2f) * (zn * zn)).max(0.0);
        let df2 = (n1 + n2 - p - 1) as f64;
        let f_stat = (df2 / (pf * denom)) * t2;
        let p_val = FisherF::new(pf, df2)?.sf(f_stat);
        Ok((t2, f_stat, p_val, diff))
    }

    #[test]
    fn oas_cov_native_tiled_c_f_parity_shifts_and_extremes() -> SoResult<()> {
        let mut rng = SoRng::seed(20_266);
        let n = 2_400usize;
        let p = 30usize;
        let mut row_major = vec![0.0_f64; n * p];
        for i in 0..n {
            let f0 = rng.standard_normal();
            let f1 = rng.standard_normal();
            for j in 0..p {
                let l0 = ((j + 1) as f64 * 0.19).sin();
                let l1 = ((j + 1) as f64 * 0.29).cos();
                row_major[i * p + j] = l0 * f0 + 0.5 * l1 * f1 + 0.6 * rng.standard_normal();
            }
        }
        let mut col_major = vec![0.0_f64; n * p];
        for j in 0..p {
            for i in 0..n {
                col_major[j * n + i] = row_major[i * p + j];
            }
        }

        let x_c = mat_ref_row_major(&row_major, n, p)?;
        let x_f = mat_ref_col_major(&col_major, n, p)?;
        let oas_c = oas_cov(x_c)?;
        let oas_f = oas_cov(x_f)?;
        let (ref_shr, ref_mu, ref_cov) = textbook_oas_oracle(x_c);

        assert!((oas_c.shrinkage - oas_f.shrinkage).abs() <= 1e-14);
        assert!((oas_c.target_scale - oas_f.target_scale).abs() <= 1e-14);
        assert!((oas_c.shrinkage - ref_shr).abs() <= 1e-14);
        assert!((oas_c.target_scale - ref_mu).abs() <= 1e-14);
        for a in 0..p {
            for b in 0..p {
                assert!(
                    (oas_c.covariance[(a, b)] - oas_f.covariance[(a, b)]).abs() <= 1e-14,
                    "OAS C vs F mismatch at ({a},{b})"
                );
                assert!(
                    (oas_c.covariance[(a, b)] - ref_cov[(a, b)]).abs() <= 1e-14,
                    "OAS vs textbook mismatch at ({a},{b})"
                );
            }
        }

        // +1e9 shift invariance on dyadic-exact base data for BOTH C-order and F-order.
        let n_sh = 1_200usize;
        let p_sh = 8usize;
        let mut base_row = vec![0.0_f64; n_sh * p_sh];
        for i in 0..n_sh {
            for j in 0..p_sh {
                base_row[i * p_sh + j] =
                    (((i * 11 + j * 17 + (i % 7) * (j + 1)) % 29) as f64 - 14.0) * 0.25;
            }
        }
        let sh_row: Vec<f64> = base_row.iter().map(|&v| v + 1.0e9).collect();
        let mut sh_col = vec![0.0_f64; n_sh * p_sh];
        for j in 0..p_sh {
            for i in 0..n_sh {
                sh_col[j * n_sh + i] = sh_row[i * p_sh + j];
            }
        }
        let base_res = oas_cov(mat_ref_row_major(&base_row, n_sh, p_sh)?)?;
        let sh_c = oas_cov(mat_ref_row_major(&sh_row, n_sh, p_sh)?)?;
        let sh_f = oas_cov(mat_ref_col_major(&sh_col, n_sh, p_sh)?)?;
        assert!((sh_c.shrinkage - base_res.shrinkage).abs() <= 1e-13);
        assert!((sh_f.shrinkage - base_res.shrinkage).abs() <= 1e-13);
        for a in 0..p_sh {
            for b in 0..p_sh {
                assert!((sh_c.covariance[(a, b)] - base_res.covariance[(a, b)]).abs() <= 1e-12);
                assert!((sh_f.covariance[(a, b)] - base_res.covariance[(a, b)]).abs() <= 1e-12);
            }
        }

        // Extreme scales (1e-140, 1e140), subnormal 1e-300, constant/isotropic, and NaN/Inf.
        for &sc in &[1e-140_f64, 1e140_f64] {
            let sc_col: Vec<f64> = col_major.iter().map(|&v| v * sc).collect();
            let res = oas_cov(mat_ref_col_major(&sc_col, n, p)?)?;
            assert!((res.shrinkage - oas_f.shrinkage).abs() <= 1e-13);
            let sc2 = sc * sc;
            let rel_mu = (res.target_scale - oas_f.target_scale * sc2).abs()
                / (oas_f.target_scale * sc2).abs();
            assert!(rel_mu <= 1e-12);
        }

        let sub_col: Vec<f64> = (0..18).map(|i| ((i % 5) as f64 - 2.0) * 1e-300).collect();
        let oas_sub = oas_cov(mat_ref_col_major(&sub_col, 6, 3)?)?;
        assert!(oas_sub.shrinkage.is_finite() && oas_sub.target_scale.is_finite());

        let mut bad_col = col_major.clone();
        bad_col[17] = f64::NAN;
        assert!(matches!(
            oas_cov(mat_ref_col_major(&bad_col, n, p)?),
            Err(SoError::NonFiniteInput { .. })
        ));
        bad_col[17] = f64::NEG_INFINITY;
        assert!(matches!(
            oas_cov(mat_ref_col_major(&bad_col, n, p)?),
            Err(SoError::NonFiniteInput { .. })
        ));

        Ok(())
    }

    #[test]
    fn hotelling_t2_tiled_c_f_parity_shifts_extremes_and_negatives() -> SoResult<()> {
        let mut rng = SoRng::seed(20_267);
        let n1 = 2_400usize;
        let n2 = 2_200usize;
        let p = 15usize;
        let mut row1 = vec![0.0_f64; n1 * p];
        let mut row2 = vec![0.0_f64; n2 * p];
        for i in 0..n1 {
            let c = rng.standard_normal();
            for j in 0..p {
                row1[i * p + j] = 0.4 * c + 0.8 * rng.standard_normal();
            }
        }
        for i in 0..n2 {
            let c = rng.standard_normal();
            for j in 0..p {
                row2[i * p + j] = 0.07 * ((j % 3) as f64) + 0.4 * c + 0.8 * rng.standard_normal();
            }
        }
        let mut col1 = vec![0.0_f64; n1 * p];
        let mut col2 = vec![0.0_f64; n2 * p];
        for j in 0..p {
            for i in 0..n1 {
                col1[j * n1 + i] = row1[i * p + j];
            }
            for i in 0..n2 {
                col2[j * n2 + i] = row2[i * p + j];
            }
        }

        let x1_c = mat_ref_row_major(&row1, n1, p)?;
        let x2_c = mat_ref_row_major(&row2, n2, p)?;
        let x1_f = mat_ref_col_major(&col1, n1, p)?;
        let x2_f = mat_ref_col_major(&col2, n2, p)?;

        let h2_c = hotelling_t2_2samp(x1_c, x2_c)?;
        let h2_f = hotelling_t2_2samp(x1_f, x2_f)?;
        let (ref_t2, ref_f, ref_p, ref_diff) = textbook_hotelling_2samp_oracle(x1_c, x2_c)?;

        assert!((h2_c.t2_stat - h2_f.t2_stat).abs() <= 1e-13 * h2_c.t2_stat.max(1.0));
        assert!((h2_c.f_stat - h2_f.f_stat).abs() <= 1e-13 * h2_c.f_stat.max(1.0));
        assert!((h2_c.p_value - h2_f.p_value).abs() <= 1e-14);
        assert!((h2_c.t2_stat - ref_t2).abs() <= 1e-12 * ref_t2.max(1.0));
        assert!((h2_c.f_stat - ref_f).abs() <= 1e-12 * ref_f.max(1.0));
        assert!((h2_c.p_value - ref_p).abs() <= 1e-13);
        for j in 0..p {
            assert!((h2_c.mean_diff[j] - h2_f.mean_diff[j]).abs() <= 1e-14);
            assert!((h2_c.mean_diff[j] - ref_diff[j]).abs() <= 1e-14);
        }

        // One-sample C vs F parity.
        let mu0 = vec![0.05_f64; p];
        let h1_c = hotelling_t2_1samp(x1_c, &mu0)?;
        let h1_f = hotelling_t2_1samp(x1_f, &mu0)?;
        assert!((h1_c.t2_stat - h1_f.t2_stat).abs() <= 1e-13 * h1_c.t2_stat.max(1.0));
        assert!((h1_c.p_value - h1_f.p_value).abs() <= 1e-14);

        // +1e9 constant shift invariance on dyadic-exact base data (both C-order and F-order).
        let ns = 800usize;
        let ps = 5usize;
        let mut b1 = vec![0.0_f64; ns * ps];
        let mut b2 = vec![0.0_f64; ns * ps];
        for i in 0..ns {
            for j in 0..ps {
                b1[i * ps + j] = (((i * 7 + j * 11 + (i % 5) * (j + 2)) % 23) as f64 - 11.0) * 0.25;
                b2[i * ps + j] = (((i * 13 + j * 5 + (i % 7) * (j + 1)) % 23) as f64 - 10.5) * 0.25;
            }
        }
        let s1_row: Vec<f64> = b1.iter().map(|&v| v + 1.0e9).collect();
        let s2_row: Vec<f64> = b2.iter().map(|&v| v + 1.0e9).collect();
        let mut s1_col = vec![0.0_f64; ns * ps];
        let mut s2_col = vec![0.0_f64; ns * ps];
        for j in 0..ps {
            for i in 0..ns {
                s1_col[j * ns + i] = s1_row[i * ps + j];
                s2_col[j * ns + i] = s2_row[i * ps + j];
            }
        }
        let base_h2 = hotelling_t2_2samp(
            mat_ref_row_major(&b1, ns, ps)?,
            mat_ref_row_major(&b2, ns, ps)?,
        )?;
        let sh_h2_c = hotelling_t2_2samp(
            mat_ref_row_major(&s1_row, ns, ps)?,
            mat_ref_row_major(&s2_row, ns, ps)?,
        )?;
        let sh_h2_f = hotelling_t2_2samp(
            mat_ref_col_major(&s1_col, ns, ps)?,
            mat_ref_col_major(&s2_col, ns, ps)?,
        )?;
        assert!((sh_h2_c.t2_stat - base_h2.t2_stat).abs() <= 1e-11 * base_h2.t2_stat.max(1.0));
        assert!((sh_h2_f.t2_stat - base_h2.t2_stat).abs() <= 1e-11 * base_h2.t2_stat.max(1.0));
        assert!((sh_h2_c.p_value - base_h2.p_value).abs() <= 1e-12);
        assert!((sh_h2_f.p_value - base_h2.p_value).abs() <= 1e-12);

        // Extreme scales: 1e-140, 1e140, subnormal 1e-300, and mixed-scale columns.
        for &sc in &[1e-300_f64, 1e-140, 1e140] {
            let sc1: Vec<f64> = b1.iter().map(|&v| v * sc).collect();
            let sc2: Vec<f64> = b2.iter().map(|&v| v * sc).collect();
            let res = hotelling_t2_2samp(
                mat_ref_row_major(&sc1, ns, ps)?,
                mat_ref_row_major(&sc2, ns, ps)?,
            )?;
            let rel = (res.t2_stat - base_h2.t2_stat).abs() / base_h2.t2_stat.max(1.0);
            assert!(rel <= 1e-11, "Hotelling scale={sc:e} rel={rel:e}");
        }

        let col_scales = [1e-140_f64, 1e-70, 1.0, 1e70, 1e140];
        let mut m1_row = vec![0.0_f64; ns * ps];
        let mut m2_row = vec![0.0_f64; ns * ps];
        for i in 0..ns {
            for j in 0..ps {
                m1_row[i * ps + j] = b1[i * ps + j] * col_scales[j];
                m2_row[i * ps + j] = b2[i * ps + j] * col_scales[j];
            }
        }
        let mix_h2 = hotelling_t2_2samp(
            mat_ref_row_major(&m1_row, ns, ps)?,
            mat_ref_row_major(&m2_row, ns, ps)?,
        )?;
        assert!(
            (mix_h2.t2_stat - base_h2.t2_stat).abs() / base_h2.t2_stat.max(1.0) <= 1e-11,
            "mixed-scale Hotelling drift"
        );

        // One sample constant in column 0, other sample non-constant => valid SPD pooled cov!
        let mut c1_const = b1.clone();
        for i in 0..ns {
            c1_const[i * ps] = 2.5;
        }
        let x1_one_const = mat_ref_row_major(&c1_const, ns, ps)?;
        let x2_base = mat_ref_row_major(&b2, ns, ps)?;
        let h2_one_const = hotelling_t2_2samp(x1_one_const, x2_base)?;
        let (ref_oc_t2, _, ref_oc_p, _) = textbook_hotelling_2samp_oracle(x1_one_const, x2_base)?;
        assert!((h2_one_const.t2_stat - ref_oc_t2).abs() <= 1e-11 * ref_oc_t2.max(1.0));
        assert!((h2_one_const.p_value - ref_oc_p).abs() <= 1e-12);

        // Negative tests: singular collinear covariance, both-constant column, and NaN/Inf.
        let mut coll1 = b1.clone();
        let mut coll2 = b2.clone();
        for i in 0..ns {
            coll1[i * ps + 1] = 2.0 * coll1[i * ps];
            coll2[i * ps + 1] = 2.0 * coll2[i * ps];
        }
        assert!(matches!(
            hotelling_t2_2samp(
                mat_ref_row_major(&coll1, ns, ps)?,
                mat_ref_row_major(&coll2, ns, ps)?
            ),
            Err(SoError::SingularMatrix(_))
        ));

        let mut both_const2 = b2.clone();
        for i in 0..ns {
            both_const2[i * ps] = 3.0;
        }
        assert!(matches!(
            hotelling_t2_2samp(x1_one_const, mat_ref_row_major(&both_const2, ns, ps)?),
            Err(SoError::SingularMatrix(_))
        ));

        let mut bad1 = b1.clone();
        bad1[9] = f64::NAN;
        assert!(matches!(
            hotelling_t2_2samp(
                mat_ref_row_major(&bad1, ns, ps)?,
                mat_ref_row_major(&b2, ns, ps)?
            ),
            Err(SoError::NonFiniteInput { .. })
        ));
        bad1[9] = f64::INFINITY;
        assert!(matches!(
            hotelling_t2_1samp(mat_ref_row_major(&bad1, ns, ps)?, &[0.0; 5]),
            Err(SoError::NonFiniteInput { .. })
        ));

        Ok(())
    }
}
