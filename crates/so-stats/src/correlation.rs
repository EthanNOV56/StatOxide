//! Linear, rank, nonlinear, partial, and matrix correlation estimators.
//!
//! Includes Pearson $r$ (exact Student-$t$ p-value & Fisher-$z$ CI), Spearman $\rho$,
//! Knight's $O(n \log n)$ Kendall $\tau_a / \tau_b / \tau_c$ (with exact Mahonian DP
//! for untied small samples and tie-corrected asymptotic variance), Székely–Rizzo
//! distance correlation & unbiased U-centered $\mathcal{R}_n^*$, Hilbert–Schmidt
//! Independence Criterion (HSIC), QR-residualized partial correlation, and SIMD-backed
//! covariance/correlation matrices.

use std::borrow::Cow;
use std::f64::consts::SQRT_2;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, MissingPolicy, SoError, SoResult, WeightKind, Weights,
    validate_finite_slice, validate_positive,
};
use so_dist::{ContinuousDist, Normal, StudentT};
use so_linalg::{
    Mat, MatRef, Par, axpy, col_ref_from_slice, compensated_dot, dd_add_with_err, dot, gram_xtx,
    gram_xtx_with_par, l2_norm, mat_axpy_in_place, mat_max_abs, mat_ref_col_major,
    mat_ref_row_major, mat_vec_mul_into, pow2_exponent, scale_by_pow2_exp, sterbenz_anchor,
    two_prod, two_sum, validate_finite_mat,
};
use so_special::{NeumaierSum, norm_ppf};

use crate::descriptive::{
    TieMethod, WeightedEquil, WeightedStatsConfig, equilibrated_center, quantile_sorted_unchecked,
    rank_data, rank_data_into, symmetric_p_value, validate_same_len_finite,
    weighted_center_1d_impl,
};

/// Variant of Kendall's rank correlation coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KendallVariant {
    /// Unadjusted $\tau_a = (P - Q) / \binom{n}{2}$.
    TauA,
    /// Tie-adjusted $\tau_b = (P - Q) / \sqrt{(n_0 - n_1)(n_0 - n_2)}$ (SciPy / R default).
    #[default]
    TauB,
    /// Stuart's $\tau_c = \frac{2 m (P - Q)}{n^2 (m - 1)}$ for rectangular contingency tables.
    TauC,
}

/// Compute the normalized correlation ratio $c_{xy} / \sqrt{v_x v_y}$ clamped to `[-1, 1]`.
///
/// Short-circuits $v_x == v_y$ directly to `cxy / vx` (eliminating two-sided `sqrt`
/// rounding so identical-variance collinear series return bit-exact `±1.0`), uses a
/// single `(vx * vy).sqrt()` when the product is normal finite (halving worst-case
/// denominator error to $\le 0.75$ ULP and preserving exact square roots), and falls
/// back to `vx.sqrt() * vy.sqrt()` near IEEE-754 overflow/underflow boundaries.
#[inline]
fn corr_ratio(cxy: f64, vx: f64, vy: f64) -> f64 {
    if vx == vy {
        return (cxy / vx).clamp(-1.0, 1.0);
    }
    let prod = vx * vy;
    let denom = if prod >= f64::MIN_POSITIVE && prod.is_finite() {
        prod.sqrt()
    } else {
        vx.sqrt() * vy.sqrt()
    };
    (cxy / denom).clamp(-1.0, 1.0)
}

/// Full power-of-two equilibrated & Sterbenz-anchored Pearson correlation for extreme scales
/// (`1e±300`, `2^±300`) or large-offset cancellation (`1e13 + eps`).
#[cold]
#[inline(never)]
fn pearson_r_raw_equilibrated(x: &[f64], y: &[f64]) -> SoResult<f64> {
    let Some((px, ax, mux, sx)) = equilibrated_center(x) else {
        return Err(SoError::InvalidInput(
            "correlation is undefined when an input slice is constant".to_owned(),
        ));
    };
    let Some((py, ay, muy, sy)) = equilibrated_center(y) else {
        return Err(SoError::InvalidInput(
            "correlation is undefined when an input slice is constant".to_owned(),
        ));
    };
    if x.len() == 2 {
        return Ok(if (x[1] > x[0]) == (y[1] > y[0]) {
            1.0
        } else {
            -1.0
        });
    }

    let nf = x.len() as f64;
    let mut sxx = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    let mut sx1 = NeumaierSum::new();
    let mut sy1 = NeumaierSum::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let ux = ((xi * px - ax) - mux) / sx;
        let uy = ((yi * py - ay) - muy) / sy;
        sxx.add(ux * ux);
        syy.add(uy * uy);
        sxy.add(ux * uy);
        sx1.add(ux);
        sy1.add(uy);
    }
    let rx = sx1.sum();
    let ry = sy1.sum();
    let vx = sxx.sum() - (rx * rx) / nf;
    let vy = syy.sum() - (ry * ry) / nf;
    let cxy = sxy.sum() - (rx * ry) / nf;
    if vx <= 0.0 || vy <= 0.0 {
        return Err(SoError::InvalidInput(
            "correlation is undefined when an input slice is constant".to_owned(),
        ));
    }
    Ok(corr_ratio(cxy, vx, vy))
}

/// Compute scale- and shift-invariant Pearson sample correlation on equal-length slices of length
/// `n >= 2`.
///
/// Uses a single-pass, branchless 4-way unrolled anchored pass (losing at most 1 bit when the
/// variance-to-second-moment ratio exceeds `0.5`) and automatically falls back to
/// [`pearson_r_raw_equilibrated`] on any non-finite value, overflow/underflow, constant slice,
/// or poor anchor placement.
#[inline]
fn pearson_r_core(x: &[f64], y: &[f64], check_finite: bool) -> SoResult<f64> {
    let n = x.len();
    if n == 2 {
        if check_finite {
            validate_same_len_finite("pearson_corr", "x", x, "y", y, 2)?;
        }
        if x[0] == x[1] || y[0] == y[1] {
            return Err(SoError::InvalidInput(
                "correlation is undefined when an input slice is constant".to_owned(),
            ));
        }
        return Ok(if (x[1] > x[0]) == (y[1] > y[0]) {
            1.0
        } else {
            -1.0
        });
    }

    // 4-point pilot anchor (exact x[0] when values are tightly clustered around a huge offset).
    let i1 = n / 3;
    let i2 = (2 * n) / 3;
    let ax = if (x[0] - x[n - 1]).abs() <= 1.0e-6 * x[0].abs() {
        x[0]
    } else {
        0.25 * ((x[0] + x[n - 1]) + (x[i1] + x[i2]))
    };
    let ay = if (y[0] - y[n - 1]).abs() <= 1.0e-6 * y[0].abs() {
        y[0]
    } else {
        0.25 * ((y[0] + y[n - 1]) + (y[i1] + y[i2]))
    };

    if ax.is_finite() && ay.is_finite() {
        let mut sx0 = 0.0_f64;
        let mut sx1 = 0.0_f64;
        let mut sy0 = 0.0_f64;
        let mut sy1 = 0.0_f64;
        let mut sxx0 = 0.0_f64;
        let mut sxx1 = 0.0_f64;
        let mut syy0 = 0.0_f64;
        let mut syy1 = 0.0_f64;
        let mut sxy0 = 0.0_f64;
        let mut sxy1 = 0.0_f64;

        let (cx, rx) = x.as_chunks::<4>();
        let (cy, ry) = y.as_chunks::<4>();
        for (kx, ky) in cx.iter().zip(cy.iter()) {
            let dx0 = kx[0] - ax;
            let dy0 = ky[0] - ay;
            let dx1 = kx[1] - ax;
            let dy1 = ky[1] - ay;
            let dx2 = kx[2] - ax;
            let dy2 = ky[2] - ay;
            let dx3 = kx[3] - ax;
            let dy3 = ky[3] - ay;
            sx0 += dx0 + dx2;
            sx1 += dx1 + dx3;
            sy0 += dy0 + dy2;
            sy1 += dy1 + dy3;
            sxx0 += dx0 * dx0 + dx2 * dx2;
            sxx1 += dx1 * dx1 + dx3 * dx3;
            syy0 += dy0 * dy0 + dy2 * dy2;
            syy1 += dy1 * dy1 + dy3 * dy3;
            sxy0 += dx0 * dy0 + dx2 * dy2;
            sxy1 += dx1 * dy1 + dx3 * dy3;
        }
        for (&xi, &yi) in rx.iter().zip(ry.iter()) {
            let dx = xi - ax;
            let dy = yi - ay;
            sx0 += dx;
            sy0 += dy;
            sxx0 += dx * dx;
            syy0 += dy * dy;
            sxy0 += dx * dy;
        }

        let sum_dx = sx0 + sx1;
        let sum_dy = sy0 + sy1;
        let sxx = sxx0 + sxx1;
        let syy = syy0 + syy1;
        let sxy = sxy0 + sxy1;

        if sxx.is_finite()
            && syy.is_finite()
            && sxy.is_finite()
            && sum_dx.is_finite()
            && sum_dy.is_finite()
            && sxx > 1.0e-280
            && syy > 1.0e-280
        {
            let nf = n as f64;
            let vx = sxx - (sum_dx * sum_dx) / nf;
            let vy = syy - (sum_dy * sum_dy) / nf;
            // Require >= 50% variance retention so shifted subtraction loses at most 1 bit.
            if vx > 0.5 * sxx && vy > 0.5 * syy {
                let cxy = sxy - (sum_dx * sum_dy) / nf;
                return Ok(corr_ratio(cxy, vx, vy));
            }
        }
    }

    if check_finite {
        validate_same_len_finite("pearson_corr", "x", x, "y", y, 2)?;
    }
    pearson_r_raw_equilibrated(x, y)
}

/// Compute scale- and shift-invariant Pearson sample correlation on validated equal-length slices.
pub(crate) fn pearson_r_raw(x: &[f64], y: &[f64]) -> SoResult<f64> {
    pearson_r_core(x, y, false)
}

/// Exact Student-$t$ p-value for a correlation coefficient $r$ with `df` degrees of freedom.
fn correlation_t_p_value(r: f64, df: f64, alt: Alternative) -> SoResult<f64> {
    let one_minus_r2 = (1.0 - r.abs()) * (1.0 + r.abs());
    if one_minus_r2 <= 0.0 {
        let p = match alt {
            Alternative::TwoSided => 0.0,
            Alternative::Greater => {
                if r > 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
            Alternative::Less => {
                if r < 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
        };
        return Ok(p);
    }
    let t_stat = r * (df / one_minus_r2).sqrt();
    let dist = StudentT::new(df)?;
    Ok(symmetric_p_value(
        dist.cdf(t_stat),
        dist.sf(t_stat),
        dist.sf(t_stat.abs()),
        alt,
    ))
}

/// Fisher-$z$ 95% two-sided confidence interval for correlation $r$ when effective $n \ge 4$.
fn fisher_z_ci(r: f64, eff_n_minus_3: f64, alt: Alternative) -> SoResult<Option<ConfInt>> {
    if alt != Alternative::TwoSided || eff_n_minus_3 <= 0.0 || r.abs() >= 1.0 {
        return Ok(None);
    }
    let z = r.atanh();
    let half = norm_ppf(0.975) / eff_n_minus_3.sqrt();
    let lo = (z - half).tanh().clamp(-1.0, 1.0);
    let hi = (z + half).tanh().clamp(-1.0, 1.0);
    Ok(Some(ConfInt::new(lo, hi, 0.95)?))
}

/// Scalar scale- and shift-invariant Pearson product-moment correlation $r \in [-1, 1]$
/// accepting $n \ge 2$ with zero heap allocations.
///
/// Shares the exact power-of-two equilibrated kernel with [`pearson_r`] without computing
/// Student-$t$ p-values, Fisher-$z$ confidence intervals, or allocating a [`HypothesisTest`].
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if either slice is constant.
pub fn pearson_corr(x: &[f64], y: &[f64]) -> SoResult<f64> {
    if x.len() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "pearson_corr".to_owned(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "pearson_corr".to_owned(),
            required: 2,
            actual: x.len(),
        });
    }
    pearson_r_core(x, y, true)
}

/// Sample covariance $\frac{1}{n - \mathrm{ddof}} \sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})$
/// computed with zero heap allocations using independent Sterbenz-anchored, power-of-two
/// equilibrated scales (accurately handling cross-scales such as $x \sim 10^{-300}$,
/// $y \sim 10^{+300}$ without intermediate overflow or underflow).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != y.len()`,
/// [`SoError::InsufficientObservations`] if `x.len() <= ddof`,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if the true covariance overflows `f64::MAX`.
pub fn covariance(x: &[f64], y: &[f64], ddof: usize) -> SoResult<f64> {
    validate_same_len_finite("covariance", "x", x, "y", y, ddof.saturating_add(1))?;
    let Some((px, ax, mux, sx)) = equilibrated_center(x) else {
        return Ok(0.0);
    };
    let Some((py, ay, muy, sy)) = equilibrated_center(y) else {
        return Ok(0.0);
    };

    let n = x.len();
    let nf = n as f64;
    let mut sxy = NeumaierSum::new();
    let mut sx1 = NeumaierSum::new();
    let mut sy1 = NeumaierSum::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let ux = ((xi * px - ax) - mux) / sx;
        let uy = ((yi * py - ay) - muy) / sy;
        sxy.add(ux * uy);
        sx1.add(ux);
        sy1.add(uy);
    }
    let c_tilde = (sxy.sum() - (sx1.sum() * sy1.sum()) / nf) / ((n - ddof) as f64);
    let e_px = if px == 1.0 { 0 } else { -512 };
    let e_py = if py == 1.0 { 0 } else { -512 };
    let exp = (pow2_exponent(sx) - e_px) + (pow2_exponent(sy) - e_py);
    let cov = scale_by_pow2_exp(c_tilde, exp);
    if !cov.is_finite() {
        return Err(SoError::NumericalInstability(
            "covariance overflows f64 range".to_owned(),
        ));
    }
    Ok(cov)
}

/// Summary returned by zero-allocation 1D simple linear regression ([`ols_1d`] and [`wls_1d`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Ols1dResult {
    /// Estimated slope $\hat{\beta}_1$.
    pub slope: f64,
    /// Estimated intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Coefficient of determination $R^2 \in [0, 1]$ (`1.0` when $y$ is constant).
    pub r_squared: f64,
    /// Residual standard error $\sqrt{\mathrm{RSS}_w / (n_{\mathrm{eff}} - 2)}$ (`f64::NAN` at $n_{\mathrm{eff}} == 2$).
    pub residual_se: f64,
    /// Number of active observations ($n$ for OLS; count with $w_i > 0$ for WLS).
    pub n_obs: usize,
}

fn linear_1d_core(
    x: &[f64],
    y: &[f64],
    weights: Option<&[f64]>,
    context: &str,
) -> SoResult<Ols1dResult> {
    let n = x.len();
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} y"),
            expected: n,
            actual: y.len(),
        });
    }
    if let Some(w) = weights
        && w.len() != n
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} weights"),
            expected: n,
            actual: w.len(),
        });
    }
    validate_finite_slice("x", x)?;
    validate_finite_slice("y", y)?;
    if let Some(w) = weights {
        validate_finite_slice("weights", w)?;
    }

    let (n_eff, w_max) = if let Some(w) = weights {
        let mut cnt = 0usize;
        let mut wmax = 0.0_f64;
        for (idx, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: weight at index {idx} must be non-negative, got {wi}"
                )));
            }
            if wi > 0.0 {
                cnt += 1;
                wmax = wmax.max(wi);
            }
        }
        (cnt, wmax)
    } else {
        (n, 1.0)
    };

    if n_eff < 2 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 2,
            actual: n_eff,
        });
    }

    let e_w = if weights.is_some() {
        pow2_exponent(w_max)
    } else {
        0
    };
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_abs_x = 0.0_f64;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_abs_y = 0.0_f64;
    let mut sum_w_acc = NeumaierSum::new();

    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i]);
        if wi > 0.0 {
            sum_w_acc.add(scale_by_pow2_exp(wi, -e_w));
            min_x = min_x.min(xi);
            max_x = max_x.max(xi);
            max_abs_x = max_abs_x.max(xi.abs());
            min_y = min_y.min(yi);
            max_y = max_y.max(yi);
            max_abs_y = max_abs_y.max(yi.abs());
        }
    }
    if min_x == max_x {
        return Err(SoError::SingularMatrix(format!(
            "{context}: predictor x is constant across active observations"
        )));
    }
    if min_y == max_y {
        return Ok(Ols1dResult {
            slope: 0.0,
            intercept: min_y,
            r_squared: 1.0,
            residual_se: if n_eff == 2 { f64::NAN } else { 0.0 },
            n_obs: n_eff,
        });
    }

    let sum_w = sum_w_acc.sum();
    let e_px = if max_abs_x > 1.0e300 { -512 } else { 0 };
    let e_py = if max_abs_y > 1.0e300 { -512 } else { 0 };
    let ax = sterbenz_anchor(
        scale_by_pow2_exp(min_x, e_px),
        scale_by_pow2_exp(max_x, e_px),
    );
    let ay = sterbenz_anchor(
        scale_by_pow2_exp(min_y, e_py),
        scale_by_pow2_exp(max_y, e_py),
    );

    let mut sx0 = NeumaierSum::new();
    let mut sy0 = NeumaierSum::new();
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i]);
        if wi > 0.0 {
            let wt = scale_by_pow2_exp(wi, -e_w);
            sx0.add(wt * (scale_by_pow2_exp(xi, e_px) - ax));
            sy0.add(wt * (scale_by_pow2_exp(yi, e_py) - ay));
        }
    }
    let mux0 = sx0.sum() / sum_w;
    let muy0 = sy0.sum() / sum_w;

    let mut sx_corr = NeumaierSum::new();
    let mut sy_corr = NeumaierSum::new();
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i]);
        if wi > 0.0 {
            let wt = scale_by_pow2_exp(wi, -e_w);
            sx_corr.add(wt * ((scale_by_pow2_exp(xi, e_px) - ax) - mux0));
            sy_corr.add(wt * ((scale_by_pow2_exp(yi, e_py) - ay) - muy0));
        }
    }
    let d_mux = sx_corr.sum() / sum_w;
    let d_muy = sy_corr.sum() / sum_w;

    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i]);
        if wi > 0.0 {
            let dx = ((scale_by_pow2_exp(xi, e_px) - ax) - mux0) - d_mux;
            let dy = ((scale_by_pow2_exp(yi, e_py) - ay) - muy0) - d_muy;
            max_dx = max_dx.max(dx.abs());
            max_dy = max_dy.max(dy.abs());
        }
    }
    if max_dx == 0.0 || !max_dx.is_finite() {
        return Err(SoError::SingularMatrix(format!(
            "{context}: predictor x is constant across active observations"
        )));
    }
    if max_dy == 0.0 {
        return Ok(Ols1dResult {
            slope: 0.0,
            intercept: min_y,
            r_squared: 1.0,
            residual_se: if n_eff == 2 { f64::NAN } else { 0.0 },
            n_obs: n_eff,
        });
    }

    let e_x = pow2_exponent(max_dx);
    let e_y = pow2_exponent(max_dy);

    let mut s_xx_acc = NeumaierSum::new();
    let mut s_yy_acc = NeumaierSum::new();
    let mut s_xy_acc = NeumaierSum::new();
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i]);
        if wi > 0.0 {
            let wt = scale_by_pow2_exp(wi, -e_w);
            let ux = scale_by_pow2_exp(((scale_by_pow2_exp(xi, e_px) - ax) - mux0) - d_mux, -e_x);
            let uy = scale_by_pow2_exp(((scale_by_pow2_exp(yi, e_py) - ay) - muy0) - d_muy, -e_y);
            s_xx_acc.add(wt * ux * ux);
            s_yy_acc.add(wt * uy * uy);
            s_xy_acc.add(wt * ux * uy);
        }
    }
    let s_xx = s_xx_acc.sum();
    let s_yy = s_yy_acc.sum();
    let s_xy = s_xy_acc.sum();
    if s_xx <= 0.0 || !s_xx.is_finite() {
        return Err(SoError::SingularMatrix(format!(
            "{context}: predictor x has zero active variance"
        )));
    }

    let beta1_tilde = s_xy / s_xx;

    // Direct residual pass (never S_yy - beta1 * S_xy) to eliminate R^2 cancellation.
    let mut rss_acc = NeumaierSum::new();
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let wi = weights.map_or(1.0, |w| w[i]);
        if wi > 0.0 {
            let wt = scale_by_pow2_exp(wi, -e_w);
            let ux = scale_by_pow2_exp(((scale_by_pow2_exp(xi, e_px) - ax) - mux0) - d_mux, -e_x);
            let uy = scale_by_pow2_exp(((scale_by_pow2_exp(yi, e_py) - ay) - muy0) - d_muy, -e_y);
            let r = uy - beta1_tilde * ux;
            rss_acc.add(wt * r * r);
        }
    }
    let rss_tilde = rss_acc.sum().max(0.0);

    let r_squared = if s_yy <= 0.0 {
        1.0
    } else if rss_tilde <= 0.5 * s_yy {
        (1.0 - rss_tilde / s_yy).clamp(0.0, 1.0)
    } else {
        ((s_xy / s_xx) * (s_xy / s_yy)).clamp(0.0, 1.0)
    };

    let slope = scale_by_pow2_exp(beta1_tilde, (e_y - e_py) - (e_x - e_px));
    if !slope.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: slope overflows f64 range"
        )));
    }

    // Two-limb (106-bit) compensated intercept y_bar - slope * x_bar.
    let (xs_hi0, xs_lo1) = two_sum(ax, mux0);
    let (xs_hi, xs_lo2) = two_sum(xs_hi0, d_mux);
    let x_hi = scale_by_pow2_exp(xs_hi, -e_px);
    let x_lo = scale_by_pow2_exp(xs_lo1 + xs_lo2, -e_px);

    let (ys_hi0, ys_lo1) = two_sum(ay, muy0);
    let (ys_hi, ys_lo2) = two_sum(ys_hi0, d_muy);
    let y_hi = scale_by_pow2_exp(ys_hi, -e_py);
    let y_lo = scale_by_pow2_exp(ys_lo1 + ys_lo2, -e_py);

    // Scale by 2^-2 before two_prod so |slope * x_bar| up to 2 * f64::MAX never overflows
    // prematurely when the true intercept y_bar - slope * x_bar is finite.
    let q_exp = if x_hi.abs().max(y_hi.abs()) > 1.0e-300 {
        -2
    } else {
        0
    };
    let x_hi_q = scale_by_pow2_exp(x_hi, q_exp);
    let x_lo_q = scale_by_pow2_exp(x_lo, q_exp);
    let y_hi_q = scale_by_pow2_exp(y_hi, q_exp);
    let y_lo_q = scale_by_pow2_exp(y_lo, q_exp);

    let (p_hi, p_lo1) = two_prod(slope, x_hi_q);
    let p_lo = p_lo1 + slope * x_lo_q;
    if !p_hi.is_finite() || !p_lo.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: intercept overflows f64 range"
        )));
    }
    let ((int_hi, int_lo), _) = dd_add_with_err(y_hi_q, y_lo_q, -p_hi, -p_lo)?;
    let intercept = scale_by_pow2_exp(int_hi + int_lo, -q_exp);
    if !intercept.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: intercept overflows f64 range"
        )));
    }

    let residual_se = if n_eff == 2 {
        f64::NAN
    } else {
        let rms_tilde = (rss_tilde / ((n_eff - 2) as f64)).sqrt();
        let half_ew = e_w.div_euclid(2);
        let rms_adj = if e_w.rem_euclid(2) == 1 {
            rms_tilde * SQRT_2
        } else {
            rms_tilde
        };
        let rse = scale_by_pow2_exp(rms_adj, (e_y - e_py) + half_ew);
        if !rse.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{context}: residual_se overflows f64 range"
            )));
        }
        rse
    };

    Ok(Ols1dResult {
        slope,
        intercept,
        r_squared,
        residual_se,
        n_obs: n_eff,
    })
}

/// Zero-allocation scale- and shift-invariant simple 1D ordinary least squares
/// $y_i = \beta_0 + \beta_1 x_i + \varepsilon_i$.
///
/// Uses power-of-two equilibration, direct residual pass for $R^2$ (preserving full accuracy
/// both near $R^2 \approx 1$ and $R^2 \approx 0$), and two-limb double-double intercept
/// recovery.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != y.len()`,
/// [`SoError::InsufficientObservations`] if `x.len() < 2`, [`SoError::NonFiniteInput`] on
/// non-finite entries, [`SoError::SingularMatrix`] if `x` is constant, or
/// [`SoError::NumericalInstability`] if unscaled estimates overflow `f64::MAX`.
pub fn ols_1d(x: &[f64], y: &[f64]) -> SoResult<Ols1dResult> {
    linear_1d_core(x, y, None, "ols_1d")
}

/// Zero-allocation scale- and shift-invariant weighted 1D simple linear regression
/// minimizing $\sum_{i=1}^n w_i (y_i - \beta_0 - \beta_1 x_i)^2$ with non-negative `weights`.
///
/// Zero-weight observations are excluded from the active count `n_obs`; `residual_se` equals
/// $\sqrt{\mathrm{RSS}_w / (n_{\mathrm{eff}} - 2)}$ (matching `so_reg::WlsModel`).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] on length mismatch, [`SoError::NonFiniteInput`] on
/// non-finite entries, [`SoError::InvalidInput`] on negative weights,
/// [`SoError::InsufficientObservations`] if fewer than two observations have `weights[i] > 0`,
/// [`SoError::SingularMatrix`] if active `x` is constant, or
/// [`SoError::NumericalInstability`] on overflow.
pub fn wls_1d(x: &[f64], y: &[f64], weights: &[f64]) -> SoResult<Ols1dResult> {
    linear_1d_core(x, y, Some(weights), "wls_1d")
}

/// Exact-mean Spearman rank correlation on validated equal-length 1-based average-tie
/// rank vectors ($n \ge 2$).
///
/// Exploits the exact half-integer rank mean $\mu = (n + 1)/2$ (0-ULP deviations
/// $d_{x,i} = r_{x,i} - \mu$, $d_{y,i} = r_{y,i} - \mu$), exact quarter-integer unrolled
/// accumulation for $n \le 131{,}072$ (compensated [`NeumaierSum`] for larger $n$), and
/// the cancellation-free Cauchy–Schwarz identities $1 - D_- / (2 S_{xx})$ and
/// $-1 + D_+ / (2 S_{xx})$ when $S_{xx} == S_{yy}$ so strictly monotone inputs return
/// bit-exact `±1.0` while near-monotone single-swap inputs retain full precision `< 1.0`.
fn spearman_ranks_corr(rx: &[f64], ry: &[f64]) -> SoResult<f64> {
    let n = rx.len();
    debug_assert_eq!(n, ry.len());
    let mu = 0.5 * ((n + 1) as f64);

    let (sxx, syy, sxy, d_minus, d_plus) = if n <= 131_072 {
        let mut sxx0 = 0.0_f64;
        let mut sxx1 = 0.0_f64;
        let mut syy0 = 0.0_f64;
        let mut syy1 = 0.0_f64;
        let mut sxy0 = 0.0_f64;
        let mut sxy1 = 0.0_f64;
        let mut dm0 = 0.0_f64;
        let mut dm1 = 0.0_f64;
        let mut dp0 = 0.0_f64;
        let mut dp1 = 0.0_f64;

        let (cx, rem_x) = rx.as_chunks::<4>();
        let (cy, rem_y) = ry.as_chunks::<4>();
        for (kx, ky) in cx.iter().zip(cy.iter()) {
            let dx0 = kx[0] - mu;
            let dy0 = ky[0] - mu;
            let dx1 = kx[1] - mu;
            let dy1 = ky[1] - mu;
            let dx2 = kx[2] - mu;
            let dy2 = ky[2] - mu;
            let dx3 = kx[3] - mu;
            let dy3 = ky[3] - mu;

            let m0 = dx0 - dy0;
            let m1 = dx1 - dy1;
            let m2 = dx2 - dy2;
            let m3 = dx3 - dy3;
            let p0 = dx0 + dy0;
            let p1 = dx1 + dy1;
            let p2 = dx2 + dy2;
            let p3 = dx3 + dy3;

            sxx0 += dx0 * dx0 + dx2 * dx2;
            sxx1 += dx1 * dx1 + dx3 * dx3;
            syy0 += dy0 * dy0 + dy2 * dy2;
            syy1 += dy1 * dy1 + dy3 * dy3;
            sxy0 += dx0 * dy0 + dx2 * dy2;
            sxy1 += dx1 * dy1 + dx3 * dy3;
            dm0 += m0 * m0 + m2 * m2;
            dm1 += m1 * m1 + m3 * m3;
            dp0 += p0 * p0 + p2 * p2;
            dp1 += p1 * p1 + p3 * p3;
        }
        for (&rxi, &ryi) in rem_x.iter().zip(rem_y.iter()) {
            let dx = rxi - mu;
            let dy = ryi - mu;
            let m = dx - dy;
            let p = dx + dy;
            sxx0 += dx * dx;
            syy0 += dy * dy;
            sxy0 += dx * dy;
            dm0 += m * m;
            dp0 += p * p;
        }
        (sxx0 + sxx1, syy0 + syy1, sxy0 + sxy1, dm0 + dm1, dp0 + dp1)
    } else {
        let mut sxx = NeumaierSum::new();
        let mut syy = NeumaierSum::new();
        let mut sxy = NeumaierSum::new();
        let mut dm = NeumaierSum::new();
        let mut dp = NeumaierSum::new();
        for (&rxi, &ryi) in rx.iter().zip(ry.iter()) {
            let dx = rxi - mu;
            let dy = ryi - mu;
            let m = dx - dy;
            let p = dx + dy;
            sxx.add(dx * dx);
            syy.add(dy * dy);
            sxy.add(dx * dy);
            dm.add(m * m);
            dp.add(p * p);
        }
        (sxx.sum(), syy.sum(), sxy.sum(), dm.sum(), dp.sum())
    };

    if !sxx.is_finite() || !syy.is_finite() || !sxy.is_finite() {
        validate_finite_slice("rx", rx)?;
        validate_finite_slice("ry", ry)?;
        return pearson_r_raw(rx, ry);
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return Err(SoError::InvalidInput(
            "correlation is undefined when an input slice is constant".to_owned(),
        ));
    }
    if sxx == syy {
        if d_minus == 0.0 {
            return Ok(1.0);
        }
        if d_plus == 0.0 {
            return Ok(-1.0);
        }
        if sxy > 0.5 * sxx {
            return Ok((1.0 - d_minus / (2.0 * sxx)).clamp(-1.0, 1.0));
        }
        if sxy < -0.5 * sxx {
            return Ok((-1.0 + d_plus / (2.0 * sxx)).clamp(-1.0, 1.0));
        }
        return Ok((sxy / sxx).clamp(-1.0, 1.0));
    }
    Ok(corr_ratio(sxy, sxx, syy))
}

/// Zero-allocation Spearman rank correlation directly from precomputed 1-based average-tie
/// rank vectors `rx` and `ry` (as produced by [`rank_data`] or [`rank_data_into`] with
/// [`TieMethod::Average`]).
///
/// Shares the exact internal half-integer mean and Cauchy–Schwarz kernel with
/// [`spearman_corr`], guaranteeing **`0`-ULP bit-identical** results to `spearman_corr(x, y)`
/// with zero heap allocations.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if either rank slice is constant.
pub fn spearman_corr_from_ranks(rx: &[f64], ry: &[f64]) -> SoResult<f64> {
    if rx.len() != ry.len() {
        return Err(SoError::DimensionMismatch {
            context: "spearman_corr_from_ranks".to_owned(),
            expected: rx.len(),
            actual: ry.len(),
        });
    }
    if rx.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "spearman_corr_from_ranks".to_owned(),
            required: 2,
            actual: rx.len(),
        });
    }
    spearman_ranks_corr(rx, ry)
}

/// Zero-allocation pairwise-finite equilibrated centering parameters for the finite subset
/// `{ i : x[i].is_finite() && y[i].is_finite() }`, matching `equilibrated_center` on the
/// filtered slice bit-for-bit.
#[cold]
#[inline(never)]
fn equilibrated_center_masked(
    vals: &[f64],
    partner: &[f64],
    k: usize,
) -> Option<(f64, f64, f64, f64)> {
    const POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_abs = 0.0_f64;
    for (&v, &p) in vals.iter().zip(partner.iter()) {
        if v.is_finite() && p.is_finite() {
            if v < min_x {
                min_x = v;
            }
            if v > max_x {
                max_x = v;
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if min_x == max_x {
        return None;
    }

    let px = if max_abs > 1.0e300 { POW2_NEG_512 } else { 1.0 };
    let min_s = min_x * px;
    let max_s = max_x * px;
    let anchor = sterbenz_anchor(min_s, max_s);

    let kf = k as f64;
    let mut sum = NeumaierSum::new();
    for (&v, &p) in vals.iter().zip(partner.iter()) {
        if v.is_finite() && p.is_finite() {
            sum.add(v * px - anchor);
        }
    }
    let mu0 = sum.sum() / kf;
    let mut resid = NeumaierSum::new();
    for (&v, &p) in vals.iter().zip(partner.iter()) {
        if v.is_finite() && p.is_finite() {
            resid.add((v * px - anchor) - mu0);
        }
    }
    let mu_t = mu0 + resid.sum() / kf;

    let mut max_d = 0.0_f64;
    for (&v, &p) in vals.iter().zip(partner.iter()) {
        if v.is_finite() && p.is_finite() {
            let d = ((v * px - anchor) - mu_t).abs();
            if d > max_d {
                max_d = d;
            }
        }
    }
    if max_d == 0.0 || !max_d.is_finite() {
        return None;
    }
    let scale = so_linalg::exact_pow2_scale(max_d);
    Some((px, anchor, mu_t, scale))
}

/// Zero-allocation pairwise-finite equilibrated Pearson correlation fallback.
#[cold]
#[inline(never)]
fn pearson_r_nan_equilibrated(x: &[f64], y: &[f64], k: usize) -> SoResult<f64> {
    let Some((px, ax, mux, sx)) = equilibrated_center_masked(x, y, k) else {
        return Err(SoError::InvalidInput(
            "correlation is undefined when an input slice is constant".to_owned(),
        ));
    };
    let Some((py, ay, muy, sy)) = equilibrated_center_masked(y, x, k) else {
        return Err(SoError::InvalidInput(
            "correlation is undefined when an input slice is constant".to_owned(),
        ));
    };
    let kf = k as f64;
    let mut sxx = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    let mut sx1 = NeumaierSum::new();
    let mut sy1 = NeumaierSum::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        if xi.is_finite() && yi.is_finite() {
            let ux = ((xi * px - ax) - mux) / sx;
            let uy = ((yi * py - ay) - muy) / sy;
            sxx.add(ux * ux);
            syy.add(uy * uy);
            sxy.add(ux * uy);
            sx1.add(ux);
            sy1.add(uy);
        }
    }
    let rx = sx1.sum();
    let ry = sy1.sum();
    let vx = sxx.sum() - (rx * rx) / kf;
    let vy = syy.sum() - (ry * ry) / kf;
    let cxy = sxy.sum() - (rx * ry) / kf;
    if vx <= 0.0 || vy <= 0.0 {
        return Err(SoError::InvalidInput(
            "correlation is undefined when an input slice is constant".to_owned(),
        ));
    }
    Ok(corr_ratio(cxy, vx, vy))
}

/// Zero-allocation pairwise-finite Pearson product-moment correlation $r \in [-1, 1]$.
///
/// Considers only index pairs where both `x[i].is_finite()` and `y[i].is_finite()` with
/// zero heap allocations, producing results **bit-identical (`0`-ULP)** to externally
/// filtering pairwise-finite observations and calling [`pearson_corr`].
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != y.len()`,
/// [`SoError::InsufficientObservations`] if fewer than 2 pairwise-finite pairs exist, or
/// [`SoError::InvalidInput`] if either filtered series is constant.
pub fn pearson_corr_nan(x: &[f64], y: &[f64]) -> SoResult<f64> {
    let n = x.len();
    if n != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "pearson_corr_nan".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "pearson_corr_nan".to_owned(),
            required: 2,
            actual: n,
        });
    }

    // Pass 1: count pairwise-finite observations and record first/last valid pairs.
    let mut k = 0usize;
    let mut first_x = 0.0_f64;
    let mut first_y = 0.0_f64;
    let mut last_x = 0.0_f64;
    let mut last_y = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        if xi.is_finite() && yi.is_finite() {
            if k == 0 {
                first_x = xi;
                first_y = yi;
            }
            last_x = xi;
            last_y = yi;
            k += 1;
        }
    }

    // Zero-overhead fast path when inputs contain no non-finite entries.
    if k == n {
        return pearson_r_core(x, y, false);
    }
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "pearson_corr_nan".to_owned(),
            required: 2,
            actual: k,
        });
    }
    if k == 2 {
        if first_x == last_x || first_y == last_y {
            return Err(SoError::InvalidInput(
                "correlation is undefined when an input slice is constant".to_owned(),
            ));
        }
        return Ok(if (last_x > first_x) == (last_y > first_y) {
            1.0
        } else {
            -1.0
        });
    }

    // Locate the exact 4-point pilot anchors (indices 0, k/3, 2k/3, k-1 of the filtered stream)
    // so the 4-way chunked summation tree matches `pearson_r_core` bit-for-bit.
    let need_mid_x = (first_x - last_x).abs() > 1.0e-6 * first_x.abs();
    let need_mid_y = (first_y - last_y).abs() > 1.0e-6 * first_y.abs();
    let (ax, ay) = if !need_mid_x && !need_mid_y {
        (first_x, first_y)
    } else {
        let i1 = k / 3;
        let i2 = (2 * k) / 3;
        let mut mid1_x = first_x;
        let mut mid1_y = first_y;
        let mut mid2_x = last_x;
        let mut mid2_y = last_y;
        let mut seen = 0usize;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi.is_finite() && yi.is_finite() {
                if seen == i1 {
                    mid1_x = xi;
                    mid1_y = yi;
                }
                if seen == i2 {
                    mid2_x = xi;
                    mid2_y = yi;
                    break;
                }
                seen += 1;
            }
        }
        let ax = if !need_mid_x {
            first_x
        } else {
            0.25 * ((first_x + last_x) + (mid1_x + mid2_x))
        };
        let ay = if !need_mid_y {
            first_y
        } else {
            0.25 * ((first_y + last_y) + (mid1_y + mid2_y))
        };
        (ax, ay)
    };

    if ax.is_finite() && ay.is_finite() {
        let mut sx0 = 0.0_f64;
        let mut sx1 = 0.0_f64;
        let mut sy0 = 0.0_f64;
        let mut sy1 = 0.0_f64;
        let mut sxx0 = 0.0_f64;
        let mut sxx1 = 0.0_f64;
        let mut syy0 = 0.0_f64;
        let mut syy1 = 0.0_f64;
        let mut sxy0 = 0.0_f64;
        let mut sxy1 = 0.0_f64;

        let mut bx = [0.0_f64; 4];
        let mut by = [0.0_f64; 4];
        let mut b_len = 0usize;

        for (&xi, &yi) in x.iter().zip(y.iter()) {
            if xi.is_finite() && yi.is_finite() {
                bx[b_len] = xi;
                by[b_len] = yi;
                b_len += 1;
                if b_len == 4 {
                    let dx0 = bx[0] - ax;
                    let dy0 = by[0] - ay;
                    let dx1 = bx[1] - ax;
                    let dy1 = by[1] - ay;
                    let dx2 = bx[2] - ax;
                    let dy2 = by[2] - ay;
                    let dx3 = bx[3] - ax;
                    let dy3 = by[3] - ay;
                    sx0 += dx0 + dx2;
                    sx1 += dx1 + dx3;
                    sy0 += dy0 + dy2;
                    sy1 += dy1 + dy3;
                    sxx0 += dx0 * dx0 + dx2 * dx2;
                    sxx1 += dx1 * dx1 + dx3 * dx3;
                    syy0 += dy0 * dy0 + dy2 * dy2;
                    syy1 += dy1 * dy1 + dy3 * dy3;
                    sxy0 += dx0 * dy0 + dx2 * dy2;
                    sxy1 += dx1 * dy1 + dx3 * dy3;
                    b_len = 0;
                }
            }
        }
        for i in 0..b_len {
            let dx = bx[i] - ax;
            let dy = by[i] - ay;
            sx0 += dx;
            sy0 += dy;
            sxx0 += dx * dx;
            syy0 += dy * dy;
            sxy0 += dx * dy;
        }

        let sum_dx = sx0 + sx1;
        let sum_dy = sy0 + sy1;
        let sxx = sxx0 + sxx1;
        let syy = syy0 + syy1;
        let sxy = sxy0 + sxy1;

        if sxx.is_finite()
            && syy.is_finite()
            && sxy.is_finite()
            && sum_dx.is_finite()
            && sum_dy.is_finite()
            && sxx > 1.0e-280
            && syy > 1.0e-280
        {
            let kf = k as f64;
            let vx = sxx - (sum_dx * sum_dx) / kf;
            let vy = syy - (sum_dy * sum_dy) / kf;
            if vx > 0.5 * sxx && vy > 0.5 * syy {
                let cxy = sxy - (sum_dx * sum_dy) / kf;
                return Ok(corr_ratio(cxy, vx, vy));
            }
        }
    }

    pearson_r_nan_equilibrated(x, y, k)
}

/// Reusable caller-owned workspace for steady-state zero-allocation pairwise-finite
/// Spearman rank correlation ([`spearman_corr_nan_into`]).
#[derive(Debug, Clone, Default)]
pub struct SpearmanNanScratch {
    xf: Vec<f64>,
    yf: Vec<f64>,
    order: Vec<usize>,
    rx: Vec<f64>,
    ry: Vec<f64>,
}

impl SpearmanNanScratch {
    /// Construct an empty workspace (grows on first use and reuses capacity thereafter).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a workspace pre-allocated for slices of length up to `capacity` so steady-state
    /// calls to [`spearman_corr_nan_into`] perform zero heap allocations.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            xf: Vec::with_capacity(capacity),
            yf: Vec::with_capacity(capacity),
            order: Vec::with_capacity(capacity),
            rx: Vec::with_capacity(capacity),
            ry: Vec::with_capacity(capacity),
        }
    }
}

/// Pairwise-finite Spearman rank correlation $\rho \in [-1, 1]$ using caller-owned
/// [`SpearmanNanScratch`] (zero heap allocations in steady state).
///
/// Considers only index pairs where both `x[i].is_finite()` and `y[i].is_finite()`, producing
/// results **bit-identical (`0`-ULP)** to externally filtering pairwise-finite pairs and
/// calling [`spearman_corr`].
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != y.len()`,
/// [`SoError::InsufficientObservations`] if fewer than 2 pairwise-finite pairs exist, or
/// [`SoError::InvalidInput`] if either filtered series is constant.
pub fn spearman_corr_nan_into(
    x: &[f64],
    y: &[f64],
    scratch: &mut SpearmanNanScratch,
) -> SoResult<f64> {
    let n = x.len();
    if n != y.len() {
        return Err(SoError::DimensionMismatch {
            context: "spearman_corr_nan_into".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "spearman_corr_nan_into".to_owned(),
            required: 2,
            actual: n,
        });
    }

    scratch.xf.clear();
    scratch.yf.clear();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        if xi.is_finite() && yi.is_finite() {
            scratch.xf.push(xi);
            scratch.yf.push(yi);
        }
    }
    let k = scratch.xf.len();
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "spearman_corr_nan_into".to_owned(),
            required: 2,
            actual: k,
        });
    }

    scratch.order.resize(k, 0);
    scratch.rx.resize(k, 0.0);
    scratch.ry.resize(k, 0.0);
    rank_data_into(
        &scratch.xf,
        TieMethod::Average,
        true,
        &mut scratch.order,
        &mut scratch.rx,
    )?;
    rank_data_into(
        &scratch.yf,
        TieMethod::Average,
        true,
        &mut scratch.order,
        &mut scratch.ry,
    )?;
    spearman_ranks_corr(&scratch.rx, &scratch.ry)
}

/// Convenience pairwise-finite Spearman rank correlation $\rho \in [-1, 1]$ (allocates a
/// temporary [`SpearmanNanScratch`]; prefer [`spearman_corr_nan_into`] in hot loops).
///
/// # Errors
///
/// Propagates validation and constant-input errors from [`spearman_corr_nan_into`].
pub fn spearman_corr_nan(x: &[f64], y: &[f64]) -> SoResult<f64> {
    let mut scratch = SpearmanNanScratch::with_capacity(x.len());
    spearman_corr_nan_into(x, y, &mut scratch)
}

/// Scalar Spearman rank correlation $\rho \in [-1, 1]$ using average-tie ranks, accepting
/// $n \ge 2$ without [`HypothesisTest`] or confidence-interval overhead.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if either slice is constant.
pub fn spearman_corr(x: &[f64], y: &[f64]) -> SoResult<f64> {
    validate_same_len_finite("spearman_corr", "x", x, "y", y, 2)?;
    let rx = rank_data(x, TieMethod::Average)?;
    let ry = rank_data(y, TieMethod::Average)?;
    spearman_ranks_corr(&rx, &ry)
}

/// Pearson product-moment correlation test with exact Student-$t$ p-value and Fisher-$z$ 95% CI.
///
/// `statistic` and `estimate` both carry the sample correlation $r \in [-1, 1]$
/// (matching `scipy.stats.pearsonr`).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 3$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if either series is constant.
pub fn pearson_r(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_same_len_finite("pearson_r", "x", x, "y", y, 3)?;
    let r = pearson_r_raw(x, y)?;
    let df = (x.len() - 2) as f64;
    let p_value = correlation_t_p_value(r, df, alt)?;
    let conf_int = fisher_z_ci(r, (x.len() as f64) - 3.0, alt)?;

    Ok(HypothesisTest {
        test_name: "Pearson correlation".to_owned(),
        statistic: r,
        p_value,
        df: Some(df),
        alternative: alt,
        estimate: Some(r),
        null_value: Some(0.0),
        conf_int,
    })
}

/// Spearman rank correlation test using average-tie ranks and exact Student-$t$
/// approximation (matching `scipy.stats.spearmanr`).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 3$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if either series is constant.
pub fn spearman_r(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_same_len_finite("spearman_r", "x", x, "y", y, 3)?;
    let rx = rank_data(x, TieMethod::Average)?;
    let ry = rank_data(y, TieMethod::Average)?;
    let rho = spearman_ranks_corr(&rx, &ry)?;
    let df = (x.len() - 2) as f64;
    let p_value = correlation_t_p_value(rho, df, alt)?;

    Ok(HypothesisTest {
        test_name: "Spearman rank correlation".to_owned(),
        statistic: rho,
        p_value,
        df: Some(df),
        alternative: alt,
        estimate: Some(rho),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Bottom-up merge sort counting strict inversions ($a < b$ with `arr[a] > arr[b]`) in $O(n \log n)$.
fn merge_sort_count_inversions(arr: &mut [f64]) -> u128 {
    let n = arr.len();
    if n <= 1 {
        return 0;
    }
    let mut buf = vec![0.0_f64; n];
    let mut swaps = 0u128;
    let mut width = 1usize;

    while width < n {
        let mut left = 0usize;
        while left < n {
            let mid = (left + width).min(n);
            let right = (left + 2 * width).min(n);
            let mut i = left;
            let mut j = mid;
            let mut k = left;
            while i < mid && j < right {
                if arr[i] <= arr[j] {
                    buf[k] = arr[i];
                    i += 1;
                } else {
                    buf[k] = arr[j];
                    swaps += (mid - i) as u128;
                    j += 1;
                }
                k += 1;
            }
            while i < mid {
                buf[k] = arr[i];
                i += 1;
                k += 1;
            }
            while j < right {
                buf[k] = arr[j];
                j += 1;
                k += 1;
            }
            arr[left..right].copy_from_slice(&buf[left..right]);
            left += 2 * width;
        }
        width <<= 1;
    }
    swaps
}

/// Exact Mahonian inversion-count probability distribution for untied Kendall $\tau$.
fn kendall_exact_p_value(n: usize, swaps: usize, alt: Alternative) -> f64 {
    let mut dp = vec![1.0_f64];
    for k in 2..=n {
        let new_len = dp.len() + k - 1;
        let mut next = vec![0.0_f64; new_len];
        let mut running = 0.0_f64;
        let inv_k = 1.0 / (k as f64);
        for (m, slot) in next.iter_mut().enumerate() {
            if m < dp.len() {
                running += dp[m];
            }
            if m >= k {
                running -= dp[m - k];
            }
            *slot = (running * inv_k).max(0.0);
        }
        dp = next;
    }

    // S = n0 - 2 * swaps: larger S (positive tau) corresponds to smaller `swaps`.
    let p_greater: f64 = dp[..=swaps].iter().sum();
    let p_less: f64 = dp[swaps..].iter().sum();
    match alt {
        Alternative::Greater => p_greater.clamp(0.0, 1.0),
        Alternative::Less => p_less.clamp(0.0, 1.0),
        Alternative::TwoSided => (2.0 * p_greater.min(p_less)).clamp(0.0, 1.0),
    }
}

/// Kendall's rank correlation ($\tau_a$, $\tau_b$, or $\tau_c$) via Knight's (1966)
/// $O(n \log n)$ merge-sort inversion counting algorithm.
///
/// Uses the exact Mahonian inversion distribution for untied samples with $n \le 33$,
/// and Kendall's exact tie-corrected asymptotic normal variance otherwise (matching
/// `scipy.stats.kendalltau`).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if `TauB`/`TauC` encounters a
/// constant input vector.
pub fn kendall_tau(
    x: &[f64],
    y: &[f64],
    variant: KendallVariant,
    alt: Alternative,
) -> SoResult<HypothesisTest> {
    validate_same_len_finite("kendall_tau", "x", x, "y", y, 2)?;
    let n = x.len();
    let mut pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    let mut n1 = 0u128; // pairs tied in x
    let mut n3 = 0u128; // pairs tied in both x and y
    let mut unique_x = 0usize;
    let mut vt = 0.0_f64;
    let mut vt1 = 0.0_f64;
    let mut vt2 = 0.0_f64;

    let mut i = 0usize;
    while i < n {
        unique_x += 1;
        let x_val = pairs[i].0;
        let mut j = i + 1;
        while j < n && pairs[j].0 == x_val {
            j += 1;
        }
        let t = (j - i) as u128;
        if t > 1 {
            n1 += t * (t - 1) / 2;
            let tf = t as f64;
            vt += tf * (tf - 1.0) * (2.0 * tf + 5.0);
            vt1 += tf * (tf - 1.0);
            vt2 += tf * (tf - 1.0) * (tf - 2.0);
            // Count joint (x, y) ties inside this x-group (already sorted by y).
            let mut a = i;
            while a < j {
                let y_val = pairs[a].1;
                let mut b = a + 1;
                while b < j && pairs[b].1 == y_val {
                    b += 1;
                }
                let u = (b - a) as u128;
                if u > 1 {
                    n3 += u * (u - 1) / 2;
                }
                a = b;
            }
        }
        i = j;
    }

    let mut y_vals: Vec<f64> = pairs.iter().map(|&(_, yv)| yv).collect();
    let discordant = merge_sort_count_inversions(&mut y_vals);

    let mut n2 = 0u128; // pairs tied in y
    let mut unique_y = 0usize;
    let mut vu = 0.0_f64;
    let mut vu1 = 0.0_f64;
    let mut vu2 = 0.0_f64;

    let mut k = 0usize;
    while k < n {
        unique_y += 1;
        let y_val = y_vals[k];
        let mut l = k + 1;
        while l < n && y_vals[l] == y_val {
            l += 1;
        }
        let s = (l - k) as u128;
        if s > 1 {
            n2 += s * (s - 1) / 2;
            let sf = s as f64;
            vu += sf * (sf - 1.0) * (2.0 * sf + 5.0);
            vu1 += sf * (sf - 1.0);
            vu2 += sf * (sf - 1.0) * (sf - 2.0);
        }
        k = l;
    }

    let nu = n as u128;
    let n0 = nu * (nu - 1) / 2;
    let p_plus_q = n0 - n1 - n2 + n3;
    let score = (p_plus_q as i128) - 2 * (discordant as i128);
    let score_f = score as f64;

    let tau = match variant {
        KendallVariant::TauA => score_f / (n0 as f64),
        KendallVariant::TauB => {
            let denom = (((n0 - n1) as f64) * ((n0 - n2) as f64)).sqrt();
            if denom <= 0.0 {
                return Err(SoError::InvalidInput(
                    "kendall_tau (TauB): undefined when an input slice is constant".to_owned(),
                ));
            }
            (score_f / denom).clamp(-1.0, 1.0)
        }
        KendallVariant::TauC => {
            let m = unique_x.min(unique_y);
            if m < 2 {
                return Err(SoError::InvalidInput(
                    "kendall_tau (TauC): requires at least two distinct values in each variable"
                        .to_owned(),
                ));
            }
            let nf = n as f64;
            let mf = m as f64;
            (2.0 * mf * score_f / (nf * nf * (mf - 1.0))).clamp(-1.0, 1.0)
        }
    };

    let p_value = if n1 == 0 && n2 == 0 && n <= 33 {
        kendall_exact_p_value(n, discordant as usize, alt)
    } else {
        let nf = n as f64;
        let v0 = nf * (nf - 1.0) * (2.0 * nf + 5.0);
        let v1 = (vt1 * vu1) / (2.0 * nf * (nf - 1.0));
        let v2 = if n > 2 {
            (vt2 * vu2) / (9.0 * nf * (nf - 1.0) * (nf - 2.0))
        } else {
            0.0
        };
        let var_s = (v0 - vt - vu) / 18.0 + v1 + v2;
        if var_s <= 0.0 {
            1.0
        } else {
            let z = score_f / var_s.sqrt();
            let norm = Normal::standard();
            symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt)
        }
    };

    let test_name = match variant {
        KendallVariant::TauA => "Kendall tau-a",
        KendallVariant::TauB => "Kendall tau-b",
        KendallVariant::TauC => "Kendall tau-c",
    };

    Ok(HypothesisTest {
        test_name: test_name.to_owned(),
        statistic: tau,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(tau),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Build the doubly centered Euclidean distance matrix $A_{jk} = a_{jk} - \bar{a}_{j\cdot} - \bar{a}_{\cdot k} + \bar{a}_{\cdot\cdot}$.
fn doubly_centered_1d_dist(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let mut row_means = vec![0.0_f64; n];
    let mut grand = 0.0_f64;
    for (i, &xi) in x.iter().enumerate() {
        let mut s = 0.0_f64;
        for &xj in x {
            s += (xi - xj).abs();
        }
        row_means[i] = s / nf;
        grand += row_means[i];
    }
    grand /= nf;

    let mut out = vec![0.0_f64; n * n];
    for (i, &xi) in x.iter().enumerate() {
        let rmi = row_means[i];
        let row_off = i * n;
        for (j, &xj) in x.iter().enumerate() {
            out[row_off + j] = (xi - xj).abs() - rmi - row_means[j] + grand;
        }
    }
    out
}

/// Build the U-centered distance matrix (Székely & Rizzo 2014) with zero diagonal.
fn u_centered_1d_dist(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let nm2 = (n - 2) as f64;
    let nm1_nm2 = ((n - 1) * (n - 2)) as f64;
    let mut row_sums = vec![0.0_f64; n];
    let mut total = 0.0_f64;
    for (i, &xi) in x.iter().enumerate() {
        let mut s = 0.0_f64;
        for &xj in x {
            s += (xi - xj).abs();
        }
        row_sums[i] = s;
        total += s;
    }
    let grand = total / nm1_nm2;

    let mut out = vec![0.0_f64; n * n];
    for (i, &xi) in x.iter().enumerate() {
        let ri = row_sums[i] / nm2;
        let row_off = i * n;
        for (j, &xj) in x.iter().enumerate() {
            if i != j {
                out[row_off + j] = (xi - xj).abs() - ri - row_sums[j] / nm2 + grand;
            }
        }
    }
    out
}

/// Székely, Rizzo & Bakirov (2007) empirical distance correlation $\mathcal{R}_n(X, Y) \in [0, 1]$.
///
/// Equals zero asymptotically if and only if $X$ and $Y$ are statistically independent,
/// capturing arbitrary nonlinear dependencies missed by linear correlation.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 2$, or [`SoError::NonFiniteInput`]
/// on non-finite values.
pub fn distance_correlation(x: &[f64], y: &[f64]) -> SoResult<f64> {
    validate_same_len_finite("distance_correlation", "x", x, "y", y, 2)?;
    let a = doubly_centered_1d_dist(x);
    let b = doubly_centered_1d_dist(y);
    let mut dcov2 = NeumaierSum::new();
    let mut dvar_x = NeumaierSum::new();
    let mut dvar_y = NeumaierSum::new();
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        dcov2.add(ai * bi);
        dvar_x.add(ai * ai);
        dvar_y.add(bi * bi);
    }
    let vx = dvar_x.sum();
    let vy = dvar_y.sum();
    if vx <= 0.0 || vy <= 0.0 {
        return Ok(0.0);
    }
    let r2 = (dcov2.sum() / (vx * vy).sqrt()).clamp(0.0, 1.0);
    Ok(r2.sqrt())
}

/// Székely & Rizzo (2014) unbiased U-centered distance correlation $\mathcal{R}_n^*(X, Y)$
/// (matching R `energy::bcdcor` and `dcor.u_distance_correlation_sqr`).
///
/// Unbiased estimator of squared distance correlation $\mathcal{R}^2(X, Y)$: centered at `0`
/// under independence (so finite-sample realizations may be slightly negative) and equal to
/// `1.0` under exact affine dependence.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 4$, or [`SoError::NonFiniteInput`]
/// on non-finite values.
pub fn distance_correlation_u(x: &[f64], y: &[f64]) -> SoResult<f64> {
    validate_same_len_finite("distance_correlation_u", "x", x, "y", y, 4)?;
    let a = u_centered_1d_dist(x);
    let b = u_centered_1d_dist(y);
    let mut xy = NeumaierSum::new();
    let mut xx = NeumaierSum::new();
    let mut yy = NeumaierSum::new();
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        xy.add(ai * bi);
        xx.add(ai * ai);
        yy.add(bi * bi);
    }
    let vx = xx.sum();
    let vy = yy.sum();
    if vx <= 0.0 || vy <= 0.0 {
        return Ok(0.0);
    }
    Ok((xy.sum() / (vx * vy).sqrt()).clamp(-1.0, 1.0))
}

/// Median pairwise Euclidean distance heuristic for 1D RBF bandwidth selection.
fn rbf_median_bandwidth(x: &[f64]) -> f64 {
    let n = x.len();
    let mut dists = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (x[i] - x[j]).abs();
            if d > 0.0 {
                dists.push(d);
            }
        }
    }
    if dists.is_empty() {
        return 1.0;
    }
    dists.sort_unstable_by(f64::total_cmp);
    quantile_sorted_unchecked(&dists, 0.5, crate::descriptive::QuantileMethod::R7).max(1e-12)
}

/// Doubly centered 1D Gaussian RBF kernel matrix $H K H$.
fn doubly_centered_rbf(x: &[f64], sigma: f64) -> Vec<f64> {
    let n = x.len();
    let nf = n as f64;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut k_mat = vec![0.0_f64; n * n];
    let mut row_means = vec![0.0_f64; n];
    let mut grand = 0.0_f64;

    for (i, &xi) in x.iter().enumerate() {
        let row_off = i * n;
        let mut s = 0.0_f64;
        for (j, &xj) in x.iter().enumerate() {
            let d = xi - xj;
            let val = (-d * d * inv_2s2).exp();
            k_mat[row_off + j] = val;
            s += val;
        }
        row_means[i] = s / nf;
        grand += row_means[i];
    }
    grand /= nf;

    for (i, &rmi) in row_means.iter().enumerate() {
        let row_off = i * n;
        for (j, &rmj) in row_means.iter().enumerate() {
            k_mat[row_off + j] = k_mat[row_off + j] - rmi - rmj + grand;
        }
    }
    k_mat
}

/// Biased Hilbert–Schmidt Independence Criterion (Gretton et al. 2005) with Gaussian RBF kernels:
/// $\operatorname{HSIC}_b(X, Y) = \frac{1}{n^2}\operatorname{tr}(K H L H) \ge 0$.
///
/// When `sigma_x` or `sigma_y` is `None`, selects the bandwidth via the median pairwise
/// distance heuristic.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on
/// non-finite values, or [`SoError::InvalidInput`] if an explicit bandwidth is `<= 0`.
pub fn hsic(x: &[f64], y: &[f64], sigma_x: Option<f64>, sigma_y: Option<f64>) -> SoResult<f64> {
    validate_same_len_finite("hsic", "x", x, "y", y, 2)?;
    let sx = match sigma_x {
        Some(s) => {
            validate_positive("sigma_x", s)?;
            s
        }
        None => rbf_median_bandwidth(x),
    };
    let sy = match sigma_y {
        Some(s) => {
            validate_positive("sigma_y", s)?;
            s
        }
        None => rbf_median_bandwidth(y),
    };

    let kc = doubly_centered_rbf(x, sx);
    let lc = doubly_centered_rbf(y, sy);
    let inner = compensated_dot(&kc, &lc)?;
    let n = x.len() as f64;
    Ok((inner / (n * n)).max(0.0))
}

/// Partial Pearson correlation between `x` and `y` controlling for `controls`,
/// computed via column-pivoted QR residualization (`ColPivQrSolver`) with an
/// automatic intercept column.
///
/// Uses effective residual degrees of freedom $df = n - \operatorname{rank}([\mathbf{1}, Z]) - 1$
/// (equal to $n - k - 2$ when the $k$ control columns and intercept have full rank).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if row counts disagree,
/// [`SoError::InsufficientObservations`] if $df < 1$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if either residual series is zero.
pub fn partial_correlation(
    x: &[f64],
    y: &[f64],
    controls: MatRef<'_, f64>,
    alt: Alternative,
) -> SoResult<HypothesisTest> {
    validate_same_len_finite("partial_correlation", "x", x, "y", y, 3)?;
    let n = x.len();
    if controls.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "partial_correlation controls rows".to_owned(),
            expected: n,
            actual: controls.nrows(),
        });
    }
    validate_finite_mat("controls", controls)?;

    let k = controls.ncols();
    let mut design = Mat::<f64>::zeros(n, k + 1);
    for i in 0..n {
        design[(i, 0)] = 1.0;
    }
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..k {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = controls[(i, j)];
        }
        let parts = so_linalg::accurate_mean_and_residuals(&col_buf)?;
        for (i, &r) in parts.residuals.iter().enumerate() {
            design[(i, j + 1)] = r;
        }
    }

    let (qr, _scales, _, design_eq) =
        so_linalg::factor_equilibrated_qr_mat(design.as_ref(), design.nrows())?;
    let rank = qr.rank();
    if n <= rank + 1 {
        return Err(SoError::InsufficientObservations {
            context: "partial_correlation degrees of freedom".to_owned(),
            required: rank + 2,
            actual: n,
        });
    }

    let bx = qr.solve_ls(col_ref_from_slice(x))?;
    let by = qr.solve_ls(col_ref_from_slice(y))?;

    let mut pred_x = vec![0.0_f64; n];
    let mut pred_y = vec![0.0_f64; n];
    mat_vec_mul_into(design_eq.as_ref(), bx.as_slice(), &mut pred_x)?;
    mat_vec_mul_into(design_eq.as_ref(), by.as_slice(), &mut pred_y)?;
    let mut ex = x.to_vec();
    let mut ey = y.to_vec();
    axpy(-1.0, &pred_x, &mut ex)?;
    axpy(-1.0, &pred_y, &mut ey)?;

    let r = pearson_r_raw(&ex, &ey)?;
    let df = (n - rank - 1) as f64;
    let p_value = correlation_t_p_value(r, df, alt)?;
    let conf_int = fisher_z_ci(r, df - 1.0, alt)?;

    Ok(HypothesisTest {
        test_name: "Partial Pearson correlation".to_owned(),
        statistic: r,
        p_value,
        df: Some(df),
        alternative: alt,
        estimate: Some(r),
        null_value: Some(0.0),
        conf_int,
    })
}

/// Exact power-of-two factor $2^{-512}$ for pre-scaling near-`f64::MAX` columns.
const COV_POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);

/// Deterministic balanced partition of `0..n` into `n_chunks` contiguous ranges.
#[inline]
fn cov_chunk_bounds(n: usize, n_chunks: usize, idx: usize) -> (usize, usize) {
    let base = n / n_chunks;
    let rem = n % n_chunks;
    let start = idx * base + idx.min(rem);
    let len = base + usize::from(idx < rem);
    (start, start + len)
}

/// Single-pass layout-aware scan computing column-wise `(min, max, sum)` while validating
/// finiteness via the IEEE-754 absorbing non-finite sum invariant (falling back to
/// `validate_finite_mat` for exact error indexing on any non-finite entry).
fn scan_cov_min_max_sum(
    context: &str,
    data: MatRef<'_, f64>,
) -> SoResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = data.nrows();
    let p = data.ncols();
    let n_chunks = if n >= 1024 && n.saturating_mul(p) >= 32_768 {
        (n / 1024).clamp(1, 8)
    } else {
        1
    };

    let scan_chunk = |r0: usize, r1: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut c_min = vec![f64::INFINITY; p];
        let mut c_max = vec![f64::NEG_INFINITY; p];
        let mut c_sum = vec![0.0_f64; p];
        if let Some((src, row_stride)) = data.try_strided_row_major() {
            let first_row = &src[r0 * row_stride..r0 * row_stride + p];
            c_min.copy_from_slice(first_row);
            c_max.copy_from_slice(first_row);
            let mut blk_sum = vec![0.0_f64; p];
            let mut i = r0;
            while i < r1 {
                let b_end = (i + 64).min(r1);
                blk_sum.fill(0.0);
                for row_idx in i..b_end {
                    let row = &src[row_idx * row_stride..row_idx * row_stride + p];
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
        } else if let Some((src, col_stride)) = data.try_strided_col_major() {
            for j in 0..p {
                let col = &src[j * col_stride + r0..j * col_stride + r1];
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
                let v0 = data[(r0, j)];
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
                        let v = data[(row_idx, j)];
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
                let (r0, r1) = cov_chunk_bounds(n, n_chunks, idx);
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

    if col_sum.iter().any(|v| !v.is_finite())
        || col_min.iter().any(|v| !v.is_finite())
        || col_max.iter().any(|v| !v.is_finite())
    {
        validate_finite_mat(context, data)?;
    }

    Ok((col_min, col_max, col_sum))
}

struct CovColEquilParams {
    e_px: Vec<i32>,
    anchors: Vec<f64>,
    e_shift: Vec<i32>,
    inv_scales: Vec<f64>,
    use_mul_inv: Vec<bool>,
    means_u: Vec<f64>,
    is_const: Vec<bool>,
    simple_fast: bool,
}

impl CovColEquilParams {
    #[inline]
    fn shift_scale_entry(&self, val: f64, j: usize) -> f64 {
        let shifted = if self.e_px[j] == 0 {
            val - self.anchors[j]
        } else {
            val * COV_POW2_NEG_512 - self.anchors[j]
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
}

/// Compute per-column power-of-two equilibration and Sterbenz-anchored two-pass centered
/// parameters for `data`. Returns `Ok(None)` when every column is constant.
fn compute_cov_col_equil_params(
    context: &str,
    data: MatRef<'_, f64>,
) -> SoResult<Option<CovColEquilParams>> {
    let n = data.nrows();
    let p = data.ncols();
    let nf = n as f64;
    let (col_min, col_max, col_sum) = scan_cov_min_max_sum(context, data)?;

    let mut e_px = vec![0_i32; p];
    let mut anchors = vec![0.0_f64; p];
    let mut e_shift = vec![0_i32; p];
    let mut inv_scales = vec![1.0_f64; p];
    let mut use_mul_inv = vec![true; p];
    let mut means_u = vec![0.0_f64; p];
    let mut is_const = vec![false; p];
    let mut twopass_cols = Vec::new();

    let mut any_non_const = false;
    let mut any_const = false;
    let mut any_px = false;
    let mut any_anchored = false;
    let mut all_use_mul_inv = true;

    for j in 0..p {
        if col_min[j] == col_max[j] {
            is_const[j] = true;
            any_const = true;
            continue;
        }
        any_non_const = true;
        let max_abs_j = col_min[j].abs().max(col_max[j].abs());
        let px_j = if max_abs_j > 1.0e300 {
            e_px[j] = -512;
            any_px = true;
            COV_POW2_NEG_512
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

    if !any_non_const {
        return Ok(None);
    }

    let simple_fast = !any_const && !any_px && !any_anchored && all_use_mul_inv;
    let mut params = CovColEquilParams {
        e_px,
        anchors,
        e_shift,
        inv_scales,
        use_mul_inv,
        means_u,
        is_const,
        simple_fast,
    };

    if !twopass_cols.is_empty() {
        let k_tp = twopass_cols.len();
        if let Some((src, row_stride)) = data.try_strided_row_major() {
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
        } else if let Some((src, col_stride)) = data.try_strided_col_major() {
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
                    s1.add(params.shift_scale_entry(data[(i, j)], j));
                }
                let m0 = s1.sum() / nf;
                let mut s2 = NeumaierSum::new();
                for i in 0..n {
                    s2.add(params.shift_scale_entry(data[(i, j)], j) - m0);
                }
                params.means_u[j] = m0 + s2.sum() / nf;
            }
        }
    }

    Ok(Some(params))
}

/// Fill a centered+equilibrated tile for rows `t0..t1` in native input layout (`RowMajor` when
/// input is strided row-major; `ColMajor` otherwise) without strided scatter.
/// Returns `true` if `dst` is populated in row-major order, `false` if column-major.
fn fill_cov_native_tile_buf(
    data: MatRef<'_, f64>,
    params: &CovColEquilParams,
    t0: usize,
    t1: usize,
    dst: &mut [f64],
) -> bool {
    let p = data.ncols();
    let t_rows = t1 - t0;

    if let Some((src, row_stride)) = data.try_strided_row_major() {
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
    } else if let Some((src, col_stride)) = data.try_strided_col_major() {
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
                *o = params.center_scale_entry(data[(t0 + local_i, j)], j);
            }
        }
        false
    }
}

/// Compute $X^\top X$ with optional explicit parallelism policy and bounded-subnormal fallback.
fn safe_cov_gram_xtx(tile: MatRef<'_, f64>, par: Option<Par>) -> SoResult<Mat<f64>> {
    let res = match par {
        Some(policy) => gram_xtx_with_par(tile, policy),
        None => gram_xtx(tile),
    };
    match res {
        Ok(g) => Ok(g),
        Err(SoError::NumericalInstability(_)) if mat_max_abs(tile)? <= 1e100 => {
            let n = tile.nrows();
            let p = tile.ncols();
            let mut g = Mat::<f64>::zeros(p, p);
            let mut col_i = vec![0.0_f64; n];
            let mut col_j = vec![0.0_f64; n];
            for j in 0..p {
                for (r, slot) in col_j.iter_mut().enumerate() {
                    *slot = tile[(r, j)];
                }
                let nrm = l2_norm(&col_j);
                g[(j, j)] = nrm * nrm;
                for i in 0..j {
                    for (r, slot) in col_i.iter_mut().enumerate() {
                        *slot = tile[(r, i)];
                    }
                    let d = match dot(&col_i, &col_j) {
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

/// Sample covariance matrix ($p \times p$) for an $n \times p$ observation matrix,
/// computed via layout-aware, Sterbenz-anchored, power-of-two equilibrated L2-tiled
/// SIMD Gram accumulation (zero full-$n \times p$ centered matrix allocation).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `data.ncols() == 0`,
/// [`SoError::InsufficientObservations`] if `data.nrows() <= ddof`,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if any rescaled covariance entry overflows `f64::MAX`.
pub fn cov_matrix(data: MatRef<'_, f64>, ddof: usize) -> SoResult<Mat<f64>> {
    let n = data.nrows();
    let p = data.ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "cov_matrix: data must have at least one column".to_owned(),
        ));
    }
    if n <= ddof {
        return Err(SoError::InsufficientObservations {
            context: "cov_matrix".to_owned(),
            required: ddof.saturating_add(1),
            actual: n,
        });
    }

    let Some(params) = compute_cov_col_equil_params("data", data)? else {
        return Ok(Mat::<f64>::zeros(p, p));
    };

    let gram = if p <= 128 && n >= 512 {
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
                let (c_start, c_end) = cov_chunk_bounds(n, n_chunks, idx);
                let mut tile_buf = vec![0.0_f64; buf_cap * p];
                let mut local_gram = Mat::<f64>::zeros(p, p);
                let mut t0 = c_start;
                while t0 < c_end {
                    let rem = c_end - t0;
                    let t_rows = if rem <= buf_cap { rem } else { tile_base };
                    let t1 = t0 + t_rows;
                    let is_rm = fill_cov_native_tile_buf(
                        data,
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
                    let g_tile = safe_cov_gram_xtx(tile_ref, Some(Par::Seq))?;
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
        total_gram
    } else {
        let tile_base = if n <= 512 {
            n
        } else {
            (16_384 / p.max(1)).clamp(128, 512)
        };
        let buf_cap = if n <= 512 { n } else { tile_base + 127 };
        let par_opt = if p > 64 { None } else { Some(Par::Seq) };
        let mut tile_buf = vec![0.0_f64; buf_cap * p];
        if n <= buf_cap {
            let is_rm = fill_cov_native_tile_buf(data, &params, 0, n, &mut tile_buf[..n * p]);
            let slice = &tile_buf[..n * p];
            let tile_ref = if is_rm {
                mat_ref_row_major(slice, n, p)?
            } else {
                mat_ref_col_major(slice, n, p)?
            };
            safe_cov_gram_xtx(tile_ref, par_opt)?
        } else {
            let mut total_gram = Mat::<f64>::zeros(p, p);
            let mut t0 = 0usize;
            while t0 < n {
                let rem = n - t0;
                let t_rows = if rem <= buf_cap { rem } else { tile_base };
                let t1 = t0 + t_rows;
                let is_rm =
                    fill_cov_native_tile_buf(data, &params, t0, t1, &mut tile_buf[..t_rows * p]);
                let slice = &tile_buf[..t_rows * p];
                let tile_ref = if is_rm {
                    mat_ref_row_major(slice, t_rows, p)?
                } else {
                    mat_ref_col_major(slice, t_rows, p)?
                };
                let g_tile = safe_cov_gram_xtx(tile_ref, par_opt)?;
                mat_axpy_in_place(1.0, g_tile.as_ref(), total_gram.as_mut())?;
                t0 = t1;
            }
            total_gram
        }
    };

    let inv_denom = 1.0 / ((n - ddof) as f64);
    let mut cov = Mat::<f64>::zeros(p, p);
    for j in 0..p {
        if params.is_const[j] {
            continue;
        }
        let exp_j = params.e_shift[j] - params.e_px[j];
        for i in j..p {
            if params.is_const[i] {
                continue;
            }
            let exp_i = params.e_shift[i] - params.e_px[i];
            let val = scale_by_pow2_exp(gram[(i, j)] * inv_denom, exp_i + exp_j);
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "cov_matrix: covariance overflows f64 range".to_owned(),
                ));
            }
            cov[(i, j)] = val;
            cov[(j, i)] = val;
        }
    }
    Ok(cov)
}

/// Sample Pearson correlation matrix ($p \times p$) for an $n \times p$ observation matrix.
///
/// Each column is centered and equilibrated independently by an exact power of two before
/// $\ell_2$-normalization and SIMD Gram multiplication, ensuring scale invariance across
/// `1e-300..1e+300` even when columns differ in magnitude by hundreds of orders.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `data.ncols() == 0` or any column has zero variance,
/// [`SoError::InsufficientObservations`] if `data.nrows() < 2`, or
/// [`SoError::NonFiniteInput`] if any entry is non-finite.
pub fn corr_matrix(data: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = data.nrows();
    let p = data.ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "corr_matrix: data must have at least one column".to_owned(),
        ));
    }
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "corr_matrix".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_finite_mat("data", data)?;

    let nf = n as f64;
    let mut z = Mat::<f64>::zeros(n, p);
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..p {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = data[(i, j)];
        }
        let Some((px, anchor, mu_t, s)) = equilibrated_center(&col_buf) else {
            return Err(SoError::InvalidInput(format!(
                "corr_matrix: column {j} has zero variance"
            )));
        };
        let mut sum_u = NeumaierSum::new();
        for slot in &mut col_buf {
            let u = ((*slot * px - anchor) - mu_t) / s;
            *slot = u;
            sum_u.add(u);
        }
        let u_bar = sum_u.sum() / nf;
        for slot in &mut col_buf {
            *slot -= u_bar;
        }
        let norm = l2_norm(&col_buf);
        if norm <= 0.0 || !norm.is_finite() {
            return Err(SoError::InvalidInput(format!(
                "corr_matrix: column {j} has zero variance"
            )));
        }
        let inv_norm = 1.0 / norm;
        for (i, &w) in col_buf.iter().enumerate() {
            z[(i, j)] = w * inv_norm;
        }
    }

    let mut corr = gram_xtx(z.as_ref())?;
    for j in 0..p {
        corr[(j, j)] = 1.0;
        for i in (j + 1)..p {
            let r = corr[(i, j)].clamp(-1.0, 1.0);
            corr[(i, j)] = r;
            corr[(j, i)] = r;
        }
    }
    Ok(corr)
}

/// Sample Spearman rank correlation matrix ($p \times p$) for an $n \times p$ observation matrix.
///
/// Ranks each column **once** via [`rank_data_into`] (using average-tie ranks and exact
/// half-integer mean $\mu = (n + 1) / 2$) before $\ell_2$-normalization and SIMD Gram
/// multiplication (`gram_xtx`), reducing $O(p^2 n \log n)$ pairwise ranking work to
/// $O(p n \log n)$ sorts plus one SIMD Gram product.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `data.ncols() == 0` or any column has zero variance,
/// [`SoError::InsufficientObservations`] if `data.nrows() < 2`, or
/// [`SoError::NonFiniteInput`] if any entry is non-finite.
pub fn spearman_corr_matrix(data: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = data.nrows();
    let p = data.ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "spearman_corr_matrix: data must have at least one column".to_owned(),
        ));
    }
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "spearman_corr_matrix".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_finite_mat("data", data)?;

    let mu = 0.5 * ((n + 1) as f64);

    if p == 1 {
        let mut col_buf = vec![0.0_f64; n];
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = data[(i, 0)];
        }
        let first = col_buf[0];
        if col_buf.iter().all(|&v| v == first) {
            return Err(SoError::InvalidInput(
                "spearman_corr_matrix: column 0 has zero variance".to_owned(),
            ));
        }
        let mut out = Mat::<f64>::zeros(1, 1);
        out[(0, 0)] = 1.0;
        return Ok(out);
    }

    if p == 2 {
        let mut col0 = vec![0.0_f64; n];
        let mut col1 = vec![0.0_f64; n];
        for i in 0..n {
            col0[i] = data[(i, 0)];
            col1[i] = data[(i, 1)];
        }
        let mut order = vec![0usize; n];
        let mut r0 = vec![0.0_f64; n];
        let mut r1 = vec![0.0_f64; n];
        rank_data_into(&col0, TieMethod::Average, true, &mut order, &mut r0)?;
        rank_data_into(&col1, TieMethod::Average, true, &mut order, &mut r1)?;
        let rho = spearman_ranks_corr(&r0, &r1).map_err(|_| {
            let c0 = col0.iter().all(|&v| v == col0[0]);
            let col_idx = if c0 { 0 } else { 1 };
            SoError::InvalidInput(format!(
                "spearman_corr_matrix: column {col_idx} has zero variance"
            ))
        })?;
        let mut out = Mat::<f64>::zeros(2, 2);
        out[(0, 0)] = 1.0;
        out[(1, 1)] = 1.0;
        out[(0, 1)] = rho;
        out[(1, 0)] = rho;
        return Ok(out);
    }

    // Rank each column once into normalized centered rank columns of `z` (column-major).
    let mut z_cols: Vec<f64> = vec![0.0_f64; n * p];
    let use_par = p >= 8 && n.saturating_mul(p) >= 8_192;
    if use_par {
        let res: SoResult<()> =
            z_cols
                .par_chunks_exact_mut(n)
                .enumerate()
                .try_for_each(|(j, z_col)| {
                    let mut col_buf = vec![0.0_f64; n];
                    if let Some((src, col_stride)) = data.try_strided_col_major() {
                        col_buf.copy_from_slice(&src[j * col_stride..j * col_stride + n]);
                    } else {
                        for (i, slot) in col_buf.iter_mut().enumerate() {
                            *slot = data[(i, j)];
                        }
                    }
                    let mut order = vec![0usize; n];
                    rank_data_into(&col_buf, TieMethod::Average, true, &mut order, z_col)?;
                    for slot in z_col.iter_mut() {
                        *slot -= mu;
                    }
                    let norm = l2_norm(z_col);
                    if norm <= 0.0 || !norm.is_finite() {
                        return Err(SoError::InvalidInput(format!(
                            "spearman_corr_matrix: column {j} has zero variance"
                        )));
                    }
                    let inv_norm = 1.0 / norm;
                    for slot in z_col.iter_mut() {
                        *slot *= inv_norm;
                    }
                    Ok(())
                });
        res?;
    } else {
        let mut col_buf = vec![0.0_f64; n];
        let mut order = vec![0usize; n];
        for (j, z_col) in z_cols.chunks_exact_mut(n).enumerate() {
            if let Some((src, col_stride)) = data.try_strided_col_major() {
                col_buf.copy_from_slice(&src[j * col_stride..j * col_stride + n]);
            } else {
                for (i, slot) in col_buf.iter_mut().enumerate() {
                    *slot = data[(i, j)];
                }
            }
            rank_data_into(&col_buf, TieMethod::Average, true, &mut order, z_col)?;
            for slot in z_col.iter_mut() {
                *slot -= mu;
            }
            let norm = l2_norm(z_col);
            if norm <= 0.0 || !norm.is_finite() {
                return Err(SoError::InvalidInput(format!(
                    "spearman_corr_matrix: column {j} has zero variance"
                )));
            }
            let inv_norm = 1.0 / norm;
            for slot in z_col.iter_mut() {
                *slot *= inv_norm;
            }
        }
    }

    let z_ref = mat_ref_col_major(&z_cols, n, p)?;
    let mut corr = gram_xtx(z_ref)?;
    for j in 0..p {
        corr[(j, j)] = 1.0;
        for i in (j + 1)..p {
            let r = corr[(i, j)].clamp(-1.0, 1.0);
            corr[(i, j)] = r;
            corr[(j, i)] = r;
        }
    }
    Ok(corr)
}

type PreparedWeighted2d<'a> = (Cow<'a, [f64]>, Cow<'a, [f64]>, Cow<'a, Weights>);

/// Prepare 2-vector `(x, y, weights)` under `missing` (`Raise` zero-copy fast path; `Omit`
/// listwise slicing; `Propagate` and `±Inf` rejected unconditionally).
fn prepare_weighted_2d<'a>(
    x: &'a [f64],
    y: &'a [f64],
    weights: &'a Weights,
    missing: MissingPolicy,
    context: &str,
) -> SoResult<PreparedWeighted2d<'a>> {
    let n_raw = x.len();
    if y.len() != n_raw {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} y"),
            expected: n_raw,
            actual: y.len(),
        });
    }
    if let Some(w) = weights.as_slice()
        && w.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} weights"),
            expected: n_raw,
            actual: w.len(),
        });
    }
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    for (index, &v) in x.iter().enumerate() {
        if v.is_infinite() {
            return Err(SoError::NonFiniteInput {
                name: "x".to_owned(),
                index,
            });
        }
    }
    for (index, &v) in y.iter().enumerate() {
        if v.is_infinite() {
            return Err(SoError::NonFiniteInput {
                name: "y".to_owned(),
                index,
            });
        }
    }
    if let Some(w) = weights.as_slice() {
        for (index, &v) in w.iter().enumerate() {
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index,
                });
            }
        }
    }
    missing.validate_for_estimation(context)?;

    match missing {
        MissingPolicy::Raise => {
            validate_finite_slice("x", x)?;
            validate_finite_slice("y", y)?;
            weights.validate_len(n_raw)?;
            Ok((Cow::Borrowed(x), Cow::Borrowed(y), Cow::Borrowed(weights)))
        }
        MissingPolicy::Omit => {
            let kept_rows = match weights.as_slice() {
                Some(w) => {
                    missing.listwise_kept_rows(n_raw, &[("x", x), ("y", y), ("weights", w)])?
                }
                None => missing.listwise_kept_rows(n_raw, &[("x", x), ("y", y)])?,
            };
            if kept_rows.len() == n_raw {
                weights.validate_len(n_raw)?;
                Ok((Cow::Borrowed(x), Cow::Borrowed(y), Cow::Borrowed(weights)))
            } else {
                let w_sel = weights.select_rows(&kept_rows)?;
                let x_sel: Vec<f64> = kept_rows.iter().map(|&idx| x[idx]).collect();
                let y_sel: Vec<f64> = kept_rows.iter().map(|&idx| y[idx]).collect();
                Ok((Cow::Owned(x_sel), Cow::Owned(y_sel), Cow::Owned(w_sel)))
            }
        }
        MissingPolicy::Propagate => Err(SoError::InvalidInput(format!(
            "{context} does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
        ))),
    }
}

/// Scan `data` (layout-aware for both `RowMajor` and `ColMajor`) and optional `weights` for
/// `±Inf` (rejected unconditionally under all policies) and build listwise `kept_rows` under
/// `MissingPolicy::{Raise, Omit}`.
fn matrix_listwise_kept_rows(
    data: MatRef<'_, f64>,
    weights: &Weights,
    missing: MissingPolicy,
    context: &str,
) -> SoResult<Option<Vec<usize>>> {
    let n_raw = data.nrows();
    let p = data.ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: data must have at least one column"
        )));
    }
    if let Some(w) = weights.as_slice()
        && w.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} weights"),
            expected: n_raw,
            actual: w.len(),
        });
    }
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // Scan data for ±Inf unconditionally while tracking row NaN validity.
    let mut valid = if missing == MissingPolicy::Omit {
        vec![true; n_raw]
    } else {
        Vec::new()
    };
    let mut first_nan_idx: Option<usize> = None;

    if let Some((src, row_stride)) = data.try_strided_row_major() {
        for i in 0..n_raw {
            let row = &src[i * row_stride..i * row_stride + p];
            for (j, &v) in row.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "data".to_owned(),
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
    } else if let Some((src, col_stride)) = data.try_strided_col_major() {
        for j in 0..p {
            let col = &src[j * col_stride..j * col_stride + n_raw];
            for (i, &v) in col.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "data".to_owned(),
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
                let v = data[(i, j)];
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "data".to_owned(),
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

    missing.validate_for_estimation(context)?;

    match missing {
        MissingPolicy::Raise => {
            if let Some(index) = first_nan_idx {
                return Err(SoError::NonFiniteInput {
                    name: "data".to_owned(),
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
                    context: format!("{context} (all rows dropped by MissingPolicy::Omit)"),
                    required: 1,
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
        MissingPolicy::Propagate => Err(SoError::InvalidInput(format!(
            "{context} does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
        ))),
    }
}

impl WeightedStatsConfig {
    /// Compute the ADR-005 typed weighted scalar covariance
    /// $\hat{\sigma}_{xy,w} = D_{\text{var}}(\text{ddof})^{-1} \sum_{i \in \mathcal{A}} w_i (x_i - \hat{\mu}_{x,w})(y_i - \hat{\mu}_{y,w})$
    /// with zero heap allocations on the [`MissingPolicy::Raise`] path.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or
    /// [`SoError::NumericalInstability`].
    pub fn covariance(&self, x: &[f64], y: &[f64]) -> SoResult<f64> {
        let (x_ret, y_ret, w_ret) = prepare_weighted_2d(
            x,
            y,
            &self.weights,
            self.missing,
            "WeightedStatsConfig::covariance",
        )?;
        if w_ret.is_uniform() {
            if self.ddof > 1 {
                return Err(SoError::InvalidInput(format!(
                    "WeightedStatsConfig::covariance: weighted variance/covariance supports ddof in {{0, 1}}, got {}",
                    self.ddof
                )));
            }
            return covariance(&x_ret, &y_ret, self.ddof);
        }
        let eq =
            WeightedEquil::from_validated(&w_ret, x_ret.len(), "WeightedStatsConfig::covariance")?;
        let denom = eq.variance_denominator(self.ddof, "WeightedStatsConfig::covariance")?;
        let cx = weighted_center_1d_impl(
            &x_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::covariance",
        )?;
        if cx.is_constant {
            return Ok(0.0);
        }
        let cy = weighted_center_1d_impl(
            &y_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::covariance",
        )?;
        if cy.is_constant {
            return Ok(0.0);
        }

        let mut sxy = NeumaierSum::new();
        for (i, (&xi, &yi)) in x_ret.iter().zip(y_ret.iter()).enumerate() {
            let wt = eq.weight_at(&w_ret, i);
            if wt > 0.0 {
                let dx = cx.deviation_prescaled(xi);
                let dy = cy.deviation_prescaled(yi);
                let ux = scale_by_pow2_exp(dx, -cx.e_d);
                let uy = scale_by_pow2_exp(dy, -cy.e_d);
                sxy.add(wt * ux * uy);
            }
        }
        let exp = (cx.e_d - cx.e_px) + (cy.e_d - cy.e_px);
        let cov = scale_by_pow2_exp(sxy.sum() / denom, exp);
        if !cov.is_finite() {
            return Err(SoError::NumericalInstability(
                "WeightedStatsConfig::covariance overflows f64 range".to_owned(),
            ));
        }
        Ok(cov)
    }

    /// Compute the ADR-005 typed weighted covariance matrix ($p \times p$) via `so-linalg`
    /// Gram accumulation (`gram_xtx`) over power-of-two equilibrated active rows, supporting
    /// both `RowMajor` and `ColMajor` zero-copy matrix layouts.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or
    /// [`SoError::NumericalInstability`].
    pub fn cov_matrix(&self, data: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let kept_opt = matrix_listwise_kept_rows(
            data,
            &self.weights,
            self.missing,
            "WeightedStatsConfig::cov_matrix",
        )?;
        let p = data.ncols();
        if self.ddof > 1 {
            return Err(SoError::InvalidInput(format!(
                "WeightedStatsConfig::cov_matrix: weighted variance/covariance supports ddof in {{0, 1}}, got {}",
                self.ddof
            )));
        }

        // Fast path for Uniform weights (delegate directly to tiled SIMD `cov_matrix`).
        if self.weights.is_uniform() {
            return match kept_opt {
                None => cov_matrix(data, self.ddof),
                Some(kept) => {
                    let x_sub = Mat::from_fn(kept.len(), p, |r, c| data[(kept[r], c)]);
                    cov_matrix(x_sub.as_ref(), self.ddof)
                }
            };
        }

        let w_ret: Cow<'_, Weights> = match &kept_opt {
            None => Cow::Borrowed(&self.weights),
            Some(kept) => Cow::Owned(self.weights.select_rows(kept)?),
        };
        let n_ret = kept_opt.as_ref().map_or(data.nrows(), Vec::len);
        let eq = WeightedEquil::from_validated(&w_ret, n_ret, "WeightedStatsConfig::cov_matrix")?;
        let denom = eq.variance_denominator(self.ddof, "WeightedStatsConfig::cov_matrix")?;

        let active_rel = w_ret.active_indices(n_ret);
        let n_act = active_rel.len();
        let active_raw: Vec<usize> = match &kept_opt {
            None => active_rel.clone(),
            Some(kept) => active_rel.iter().map(|&r| kept[r]).collect(),
        };
        let sqrt_w: Vec<f64> = active_rel
            .iter()
            .map(|&r| eq.weight_at(&w_ret, r).sqrt())
            .collect();

        let mut b_mat = Mat::<f64>::zeros(n_act, p);
        let mut is_const = vec![false; p];
        let mut col_exp = vec![0_i32; p];
        let mut col_buf = vec![0.0_f64; n_act];
        let mut any_non_const = false;

        for j in 0..p {
            for (a, &raw_i) in active_raw.iter().enumerate() {
                col_buf[a] = data[(raw_i, j)];
            }
            let c = weighted_center_1d_impl(
                &col_buf,
                eq.w1,
                |a| eq.weight_at(&w_ret, active_rel[a]),
                "WeightedStatsConfig::cov_matrix",
            )?;
            if c.is_constant {
                is_const[j] = true;
                continue;
            }
            any_non_const = true;
            col_exp[j] = c.e_d - c.e_px;
            for (a, (&v, &sw)) in col_buf.iter().zip(sqrt_w.iter()).enumerate() {
                let d = c.deviation_prescaled(v);
                b_mat[(a, j)] = sw * scale_by_pow2_exp(d, -c.e_d);
            }
        }

        if !any_non_const {
            return Ok(Mat::<f64>::zeros(p, p));
        }

        let gram = safe_cov_gram_xtx(b_mat.as_ref(), None)?;
        let inv_denom = 1.0 / denom;
        let mut cov = Mat::<f64>::zeros(p, p);
        for j in 0..p {
            if is_const[j] {
                continue;
            }
            for i in j..p {
                if is_const[i] {
                    continue;
                }
                let val = scale_by_pow2_exp(gram[(i, j)] * inv_denom, col_exp[i] + col_exp[j]);
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "WeightedStatsConfig::cov_matrix: covariance overflows f64 range"
                            .to_owned(),
                    ));
                }
                cov[(i, j)] = val;
                cov[(j, i)] = val;
            }
        }
        Ok(cov)
    }

    /// Compute the ADR-005 typed weighted Pearson correlation matrix ($p \times p$) via
    /// `so-linalg::gram_xtx`, invariant to positive weight scaling (`Analytic`/`Sampling`)
    /// and matching row-expanded `corr_matrix` under `Frequency`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`] (including any zero-variance
    /// active column), or [`SoError::NumericalInstability`].
    pub fn corr_matrix(&self, data: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let kept_opt = matrix_listwise_kept_rows(
            data,
            &self.weights,
            self.missing,
            "WeightedStatsConfig::corr_matrix",
        )?;
        let p = data.ncols();
        if self.weights.is_uniform() {
            return match kept_opt {
                None => corr_matrix(data),
                Some(kept) => {
                    let x_sub = Mat::from_fn(kept.len(), p, |r, c| data[(kept[r], c)]);
                    corr_matrix(x_sub.as_ref())
                }
            };
        }

        let w_ret: Cow<'_, Weights> = match &kept_opt {
            None => Cow::Borrowed(&self.weights),
            Some(kept) => Cow::Owned(self.weights.select_rows(kept)?),
        };
        let n_ret = kept_opt.as_ref().map_or(data.nrows(), Vec::len);
        let eq = WeightedEquil::from_validated(&w_ret, n_ret, "WeightedStatsConfig::corr_matrix")?;
        // Require at least 2 effective observations (and >= 2 active observations for non-trivial corr).
        let _ = eq.variance_denominator(1, "WeightedStatsConfig::corr_matrix")?;

        let active_rel = w_ret.active_indices(n_ret);
        let n_act = active_rel.len();
        let active_raw: Vec<usize> = match &kept_opt {
            None => active_rel.clone(),
            Some(kept) => active_rel.iter().map(|&r| kept[r]).collect(),
        };
        let sqrt_w: Vec<f64> = active_rel
            .iter()
            .map(|&r| eq.weight_at(&w_ret, r).sqrt())
            .collect();

        let mut z = Mat::<f64>::zeros(n_act, p);
        let mut col_buf = vec![0.0_f64; n_act];
        let mut scaled_col = vec![0.0_f64; n_act];
        for j in 0..p {
            for (a, &raw_i) in active_raw.iter().enumerate() {
                col_buf[a] = data[(raw_i, j)];
            }
            let c = weighted_center_1d_impl(
                &col_buf,
                eq.w1,
                |a| eq.weight_at(&w_ret, active_rel[a]),
                "WeightedStatsConfig::corr_matrix",
            )?;
            if c.is_constant {
                return Err(SoError::InvalidInput(format!(
                    "WeightedStatsConfig::corr_matrix: column {j} has zero active variance"
                )));
            }
            for (a, (&v, &sw)) in col_buf.iter().zip(sqrt_w.iter()).enumerate() {
                let d = c.deviation_prescaled(v);
                scaled_col[a] = sw * scale_by_pow2_exp(d, -c.e_d);
            }
            let norm = l2_norm(&scaled_col);
            if norm <= 0.0 || !norm.is_finite() {
                return Err(SoError::InvalidInput(format!(
                    "WeightedStatsConfig::corr_matrix: column {j} has zero active variance"
                )));
            }
            let inv_norm = 1.0 / norm;
            for (a, &val) in scaled_col.iter().enumerate() {
                z[(a, j)] = val * inv_norm;
            }
        }

        let mut corr = gram_xtx(z.as_ref())?;
        for j in 0..p {
            corr[(j, j)] = 1.0;
            for i in (j + 1)..p {
                let r = corr[(i, j)].clamp(-1.0, 1.0);
                corr[(i, j)] = r;
                corr[(j, i)] = r;
            }
        }
        Ok(corr)
    }

    /// Classical weighted Pearson correlation Student-$t$ test supporting `Uniform`,
    /// `Frequency` (exact row-replication DoF $N_f - 2$), and `Analytic` ($\text{df} = n_{\text{act}} - 2$).
    ///
    /// Explicitly refuses [`Weights::Sampling`] with [`SoError::UnsupportedOperation`] per
    /// ADR-005 §1.2D.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if `self.weights` is [`Weights::Sampling`],
    /// or propagates missing-data, validation, and zero-variance errors.
    pub fn pearson_r(&self, x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
        if matches!(self.weights, Weights::Sampling(_)) {
            return Err(SoError::UnsupportedOperation(
                "pearson_r does not support Weights::Sampling (classical Student-t correlation test assumes i.i.d. sampling)"
                    .to_owned(),
            ));
        }
        let (x_ret, y_ret, w_ret) = prepare_weighted_2d(
            x,
            y,
            &self.weights,
            self.missing,
            "WeightedStatsConfig::pearson_r",
        )?;
        if w_ret.is_uniform() {
            return pearson_r(&x_ret, &y_ret, alt);
        }
        let eq =
            WeightedEquil::from_validated(&w_ret, x_ret.len(), "WeightedStatsConfig::pearson_r")?;
        let n_df_base = match eq.kind {
            WeightKind::Uniform => eq.n_ret as f64,
            WeightKind::Frequency => eq.n_eff,
            WeightKind::Analytic => eq.n_act as f64,
            WeightKind::Sampling => {
                return Err(SoError::UnsupportedOperation(
                    "pearson_r does not support Weights::Sampling".to_owned(),
                ));
            }
        };
        if n_df_base < 3.0 {
            return Err(SoError::InsufficientObservations {
                context: "WeightedStatsConfig::pearson_r".to_owned(),
                required: 3,
                actual: n_df_base as usize,
            });
        }
        let cx = weighted_center_1d_impl(
            &x_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::pearson_r",
        )?;
        if cx.is_constant {
            return Err(SoError::InvalidInput(
                "WeightedStatsConfig::pearson_r: correlation is undefined when x is constant across active observations"
                    .to_owned(),
            ));
        }
        let cy = weighted_center_1d_impl(
            &y_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::pearson_r",
        )?;
        if cy.is_constant {
            return Err(SoError::InvalidInput(
                "WeightedStatsConfig::pearson_r: correlation is undefined when y is constant across active observations"
                    .to_owned(),
            ));
        }
        let mut sxx = NeumaierSum::new();
        let mut syy = NeumaierSum::new();
        let mut sxy = NeumaierSum::new();
        for (i, (&xi, &yi)) in x_ret.iter().zip(y_ret.iter()).enumerate() {
            let wt = eq.weight_at(&w_ret, i);
            if wt > 0.0 {
                let dx = cx.deviation_prescaled(xi);
                let dy = cy.deviation_prescaled(yi);
                let ux = scale_by_pow2_exp(dx, -cx.e_d);
                let uy = scale_by_pow2_exp(dy, -cy.e_d);
                sxx.add(wt * ux * ux);
                syy.add(wt * uy * uy);
                sxy.add(wt * ux * uy);
            }
        }
        let vx = sxx.sum();
        let vy = syy.sum();
        if vx <= 0.0 || vy <= 0.0 {
            return Err(SoError::InvalidInput(
                "WeightedStatsConfig::pearson_r: correlation is undefined when an input slice is constant"
                    .to_owned(),
            ));
        }
        let r = corr_ratio(sxy.sum(), vx, vy);
        let df = n_df_base - 2.0;
        let p_value = correlation_t_p_value(r, df, alt)?;
        let conf_int = fisher_z_ci(r, n_df_base - 3.0, alt)?;

        Ok(HypothesisTest {
            test_name: "Pearson correlation".to_owned(),
            statistic: r,
            p_value,
            df: Some(df),
            alternative: alt,
            estimate: Some(r),
            null_value: Some(0.0),
            conf_int,
        })
    }
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;
    use so_linalg::mat_from_row_major;

    use super::*;

    #[test]
    fn pearson_and_spearman_match_known_identities() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y = [2.0, 4.1, 5.9, 8.2, 9.8, 12.1];
        let pr = pearson_r(&x, &y, Alternative::TwoSided).unwrap();
        assert!(pr.statistic > 0.999);
        assert!(pr.p_value < 1e-5);
        assert!(pr.conf_int.unwrap().contains(pr.statistic));

        let sr = spearman_r(&x, &y, Alternative::Greater).unwrap();
        assert!((sr.statistic - 1.0).abs() < 1e-14);
        assert_eq!(sr.p_value, 0.0);
    }

    #[test]
    fn kendall_tau_knight_matches_brute_force_with_and_without_ties() {
        let cases = [
            (
                vec![12.0, 2.0, 1.0, 12.0, 2.0],
                vec![1.0, 4.0, 7.0, 1.0, 0.0],
            ),
            (
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                vec![1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
            ),
            (vec![1.0, 1.0, 2.0, 3.0], vec![1.0, 2.0, 1.0, 2.0]),
        ];
        for (x, y) in cases {
            let n = x.len();
            let mut conc = 0i64;
            let mut disc = 0i64;
            let mut tx = 0i64;
            let mut ty = 0i64;
            for i in 0..n {
                for j in (i + 1)..n {
                    let dx = x[i] - x[j];
                    let dy = y[i] - y[j];
                    if dx == 0.0 && dy == 0.0 {
                        // joint tie
                    } else if dx == 0.0 {
                        tx += 1;
                    } else if dy == 0.0 {
                        ty += 1;
                    } else if dx * dy > 0.0 {
                        conc += 1;
                    } else {
                        disc += 1;
                    }
                }
            }
            let expected_taub =
                ((conc - disc) as f64) / (((conc + disc + tx) * (conc + disc + ty)) as f64).sqrt();
            let res = kendall_tau(&x, &y, KendallVariant::TauB, Alternative::TwoSided).unwrap();
            assert!(
                (res.statistic - expected_taub).abs() < 1e-14,
                "got={}, expected={}",
                res.statistic,
                expected_taub
            );
            assert!((0.0..=1.0).contains(&res.p_value));
        }

        // Exact untied check: perfectly sorted n=4 => P(Q=0) = 1/24, two-sided = 2/24 = 1/12
        let exact = kendall_tau(
            &[1.0, 2.0, 3.0, 4.0],
            &[10.0, 20.0, 30.0, 40.0],
            KendallVariant::TauB,
            Alternative::TwoSided,
        )
        .unwrap();
        assert!((exact.statistic - 1.0).abs() < 1e-15);
        assert!((exact.p_value - 1.0 / 12.0).abs() < 1e-14);
    }

    #[test]
    fn nonlinear_dependence_detected_by_dcor_and_hsic() {
        // Y = X^2 symmetric around 0 => Pearson r = 0, but dCor and HSIC strongly positive
        let x: Vec<f64> = (-20..=20).map(|k| (k as f64) * 0.1).collect();
        let y: Vec<f64> = x.iter().map(|&v| v * v).collect();

        let pr = pearson_r(&x, &y, Alternative::TwoSided).unwrap();
        assert!(pr.statistic.abs() < 1e-14);

        let dcor = distance_correlation(&x, &y).unwrap();
        let dcor_u = distance_correlation_u(&x, &y).unwrap();
        let hsic_val = hsic(&x, &y, None, None).unwrap();
        // Exact verified values for Y = X^2 on 41 grid points: R_n = 0.491908..., R_n^* (squared unbiased) = 0.183875...
        assert!(
            (dcor - 0.491_908_491_790_717_33).abs() < 1e-12,
            "dcor={dcor}"
        );
        assert!(
            (dcor_u - 0.183_875_412_826_828_34).abs() < 1e-12,
            "dcor_u={dcor_u}"
        );
        assert!(hsic_val > 0.02, "hsic={hsic_val}");

        // Exact affine relation => dCor == 1 and unbiased dCor_u == 1
        let y_lin: Vec<f64> = x.iter().map(|&v| 3.0 - 2.5 * v).collect();
        assert!((distance_correlation(&x, &y_lin).unwrap() - 1.0).abs() < 1e-13);
        assert!((distance_correlation_u(&x, &y_lin).unwrap() - 1.0).abs() < 1e-13);
    }

    #[test]
    fn partial_correlation_removes_confounder_and_cov_corr_match() {
        let mut rng = SoRng::seed(123);
        let n = 80;
        let z: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let x: Vec<f64> = z
            .iter()
            .map(|&zi| 2.0 * zi + 0.5 * rng.standard_normal())
            .collect();
        let y: Vec<f64> = z
            .iter()
            .map(|&zi| -1.5 * zi + 0.5 * rng.standard_normal())
            .collect();

        // Raw correlation is strongly negative due to confounder z
        let raw = pearson_r(&x, &y, Alternative::TwoSided).unwrap();
        assert!(raw.statistic < -0.8);

        // Controlling for z removes spurious correlation
        let ctrl = mat_from_row_major(&z, n, 1).unwrap();
        let part = partial_correlation(&x, &y, ctrl.as_ref(), Alternative::TwoSided).unwrap();
        assert!(part.statistic.abs() < 0.3, "partial r={}", part.statistic);
        assert_eq!(part.df, Some((n - 3) as f64));

        // Cov / corr matrix check
        let mat_data = [
            1.0, 2.0, 5.0, //
            2.0, 4.0, 3.0, //
            3.0, 6.0, 1.0, //
            4.0, 8.0, 4.0,
        ];
        let m = mat_from_row_major(&mat_data, 4, 3).unwrap();
        let c = corr_matrix(m.as_ref()).unwrap();
        assert!((c[(0, 0)] - 1.0).abs() < 1e-15);
        assert!((c[(0, 1)] - 1.0).abs() < 1e-14);
        assert!((c[(0, 2)] - c[(2, 0)]).abs() < 1e-15);
    }

    #[test]
    fn pearson_r_and_corr_matrix_are_scale_and_shift_invariant_across_ieee754_range() {
        let x = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
        let y = [1.0_f64, 3.0, 2.0, 5.0, 4.0];
        let exact_r = 0.8_f64;
        let exact_p = 0.104_088_038_661_827_82_f64;

        for &scale in &[1e-300_f64, 1e-160, 1e-100, 1.0, 1e100, 1e160, 1e300] {
            let xs: Vec<f64> = x.iter().map(|v| v * scale).collect();
            let ys: Vec<f64> = y.iter().map(|v| v * scale).collect();
            let res = pearson_r(&xs, &ys, Alternative::TwoSided).unwrap();
            assert!(
                (res.statistic - exact_r).abs() < 1e-14,
                "scale={scale:e}, r={}",
                res.statistic
            );
            assert!(
                (res.p_value - exact_p).abs() < 1e-13,
                "scale={scale:e}, p={}",
                res.p_value
            );
            assert!(res.conf_int.is_some());
        }

        // Cross-scale and +1e13 shift invariance in pearson_r and corr_matrix.
        let x_tiny: Vec<f64> = x.iter().map(|v| v * 1e-300).collect();
        let y_huge: Vec<f64> = y.iter().map(|v| v * 1e300).collect();
        let x_shift: Vec<f64> = x.iter().map(|v| v + 1e13).collect();
        let y_shift: Vec<f64> = y.iter().map(|v| v + 1e13).collect();

        assert!(
            (pearson_r(&x_tiny, &y_huge, Alternative::TwoSided)
                .unwrap()
                .statistic
                - exact_r)
                .abs()
                < 1e-14
        );
        assert!(
            (pearson_r(&x_shift, &y_shift, Alternative::TwoSided)
                .unwrap()
                .statistic
                - exact_r)
                .abs()
                < 1e-14
        );

        let mixed = Mat::from_fn(5, 3, |i, j| match j {
            0 => x_tiny[i],
            1 => y_huge[i],
            _ => x_shift[i],
        });
        let cm = corr_matrix(mixed.as_ref()).unwrap();
        assert_eq!(cm[(0, 0)], 1.0);
        assert_eq!(cm[(1, 1)], 1.0);
        assert_eq!(cm[(2, 2)], 1.0);
        assert!((cm[(0, 1)] - exact_r).abs() < 1e-14);
        assert!((cm[(0, 2)] - 1.0).abs() < 1e-14);
        assert!((cm[(1, 2)] - exact_r).abs() < 1e-14);

        // Constant plateau [0.1; 100] must be rejected cleanly (no fabricated correlation).
        let plateau = [0.1_f64; 100];
        let ramp: Vec<f64> = (0..100).map(|i| i as f64).collect();
        assert!(matches!(
            pearson_r(&plateau, &ramp, Alternative::TwoSided),
            Err(SoError::InvalidInput(_))
        ));

        // n == 2 exact sign in pearson_r_raw.
        assert_eq!(
            pearson_r_raw(&[1e-300, 2e-300], &[1e300, 2e300]).unwrap(),
            1.0
        );
        assert_eq!(
            pearson_r_raw(&[1e-300, 2e-300], &[2e300, 1e300]).unwrap(),
            -1.0
        );
    }

    #[test]
    fn spearman_and_pearson_exact_monotone_unity_inference_and_near_monotone_precision() {
        // 1. Exact Issue #11 reproducer (bit-exact 1.0, zero 2-ULP drift).
        let x4 = [1.0, 2.0, 3.0, 4.0];
        let y4 = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(spearman_corr(&x4, &y4).unwrap(), 1.0);
        assert_eq!(pearson_corr(&x4, &y4).unwrap(), 1.0);

        // 2. Downstream inference exactness at n = 3 (p_value == 0.0) and n = 4 (conf_int == None).
        let x3 = [1.0, 2.0, 3.0];
        let y3 = [10.0, 20.0, 30.0];
        let y3_neg = [30.0, 20.0, 10.0];
        let pr3 = pearson_r(&x3, &x3, Alternative::TwoSided).unwrap();
        assert_eq!(pr3.statistic, 1.0);
        assert_eq!(pr3.p_value, 0.0);
        assert!(pr3.conf_int.is_none());

        let sr3_pos = spearman_r(&x3, &y3, Alternative::TwoSided).unwrap();
        assert_eq!(sr3_pos.statistic, 1.0);
        assert_eq!(sr3_pos.p_value, 0.0);
        assert_eq!(
            spearman_r(&x3, &y3, Alternative::Greater).unwrap().p_value,
            0.0
        );
        assert_eq!(
            spearman_r(&x3, &y3, Alternative::Less).unwrap().p_value,
            1.0
        );

        let sr3_neg = spearman_r(&x3, &y3_neg, Alternative::TwoSided).unwrap();
        assert_eq!(sr3_neg.statistic, -1.0);
        assert_eq!(sr3_neg.p_value, 0.0);

        let pr4_same = pearson_r(&x4, &x4, Alternative::TwoSided).unwrap();
        assert_eq!(pr4_same.statistic, 1.0);
        assert_eq!(pr4_same.p_value, 0.0);
        assert!(pr4_same.conf_int.is_none());

        let pr4_scaled = pearson_r(&x4, &y4, Alternative::TwoSided).unwrap();
        assert_eq!(pr4_scaled.statistic, 1.0);
        assert_eq!(pr4_scaled.p_value, 0.0);
        assert!(pr4_scaled.conf_int.is_none());

        // Dyadic affine invariance y = ±2^k x + c in pearson_corr.
        for &pow in &[-300_i32, 0, 300] {
            let s = 2.0_f64.powi(pow);
            let yp: Vec<f64> = x4.iter().map(|&v| v * s + 3.5 * s).collect();
            let yn: Vec<f64> = x4.iter().map(|&v| -v * s + 3.5 * s).collect();
            assert_eq!(pearson_corr(&x4, &yp).unwrap(), 1.0);
            assert_eq!(pearson_corr(&x4, &yn).unwrap(), -1.0);
        }

        // 3. Strictly increasing & strictly decreasing transforms across
        //    n in {2, 3, 4, 5, 7, 16, 101, 10_000} with shuffled permutations and ties.
        let mut rng = SoRng::seed(2026);
        for &n in &[2usize, 3, 4, 5, 7, 16, 101, 10_000] {
            let mut x_untied: Vec<f64> = (0..n).map(|i| (i as f64) * 0.001 - 2.0).collect();
            for i in (1..n).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                x_untied.swap(i, j);
            }
            let y_inc: Vec<f64> = x_untied.iter().map(|&v| (0.01 * v).exp()).collect();
            let y_dec: Vec<f64> = x_untied.iter().map(|&v| -v * v * v - v).collect();
            assert_eq!(
                spearman_corr(&x_untied, &y_inc).unwrap(),
                1.0,
                "untied inc n={n}"
            );
            assert_eq!(
                spearman_corr(&x_untied, &y_dec).unwrap(),
                -1.0,
                "untied dec n={n}"
            );
            if n >= 3 {
                let sr_i = spearman_r(&x_untied, &y_inc, Alternative::TwoSided).unwrap();
                let sr_d = spearman_r(&x_untied, &y_dec, Alternative::TwoSided).unwrap();
                assert_eq!(sr_i.statistic, 1.0);
                assert_eq!(sr_i.p_value, 0.0);
                assert_eq!(sr_d.statistic, -1.0);
                assert_eq!(sr_d.p_value, 0.0);
            }

            // Tied version (bucketed into <= 5 levels when n >= 4, always >= 2 distinct values).
            let mut x_tied: Vec<f64> = (0..n).map(|i| ((i % 5).min(n - 1)) as f64).collect();
            for i in (1..n).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                x_tied.swap(i, j);
            }
            let y_tied_inc: Vec<f64> = x_tied.iter().map(|&v| (0.25 * v).exp() + 10.0).collect();
            let y_tied_dec: Vec<f64> = x_tied.iter().map(|&v| -v * v * v - v).collect();
            assert_eq!(
                spearman_corr(&x_tied, &y_tied_inc).unwrap(),
                1.0,
                "tied inc n={n}"
            );
            assert_eq!(
                spearman_corr(&x_tied, &y_tied_dec).unwrap(),
                -1.0,
                "tied dec n={n}"
            );
        }

        // 4. Negative test: single adjacent swap across n in {100, 1_000, 10_000, 480_000}
        //    must stay strictly < 1.0 and match exact 1 - 12 / (n*(n^2 - 1)) to 0 ULP.
        for &n in &[100usize, 1_000, 10_000, 480_000] {
            let x_seq: Vec<f64> = (1..=n).map(|i| i as f64).collect();
            let mut y_swap = x_seq.clone();
            y_swap.swap(n - 2, n - 1);
            let rho = spearman_corr(&x_seq, &y_swap).unwrap();
            let denom = (n as u128) * ((n as u128) * (n as u128) - 1);
            let expected = 1.0 - 12.0 / (denom as f64);
            assert!(rho < 1.0, "n={n}: single swap falsely snapped to 1.0");
            assert_eq!(
                rho, expected,
                "n={n}: single swap mismatch {rho:.17} vs {expected:.17}"
            );

            let mut y_rev_swap: Vec<f64> = x_seq.iter().rev().copied().collect();
            y_rev_swap.swap(n - 2, n - 1);
            let rho_neg = spearman_corr(&x_seq, &y_rev_swap).unwrap();
            assert!(
                rho_neg > -1.0,
                "n={n}: reversed single swap snapped to -1.0"
            );
            assert_eq!(rho_neg, -expected, "n={n}: reversed single swap mismatch");
        }

        // 5. Negative test: weakly monotone tie-merging returns exact sqrt(3)/2 < 1.0.
        let r_weak = spearman_corr(&[1.0, 2.0, 3.0], &[10.0, 10.0, 20.0]).unwrap();
        let exact_weak = 3.0_f64.sqrt() / 2.0;
        assert!(r_weak < 1.0);
        assert!((r_weak - exact_weak).abs() <= 1e-15, "r_weak={r_weak:.17}");

        // 6. Negative test: constant tied inputs return InvalidInput.
        assert!(matches!(
            spearman_corr(&[5.0; 6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            spearman_r(&[1.0, 2.0, 3.0, 4.0], &[0.1; 4], Alternative::TwoSided),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn covariance_ols_1d_and_wls_1d_extreme_scales_cancellation_and_negatives() {
        // 1. covariance: matches cov_matrix and survives cross-scale (1e-300, 1e+300) + shift.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [2.5, 4.0, 5.25, 8.75, 9.5];
        let c1 = covariance(&x, &y, 1).unwrap();
        let data = mat_from_row_major(&[1.0, 2.5, 2.0, 4.0, 3.0, 5.25, 4.0, 8.75, 5.0, 9.5], 5, 2)
            .unwrap();
        let cm = cov_matrix(data.as_ref(), 1).unwrap();
        assert!((c1 - cm[(0, 1)]).abs() < 1e-14);
        assert_eq!(covariance(&[3.0; 5], &y, 1).unwrap(), 0.0);

        // Cross-scale 1e-300 * 1e+300 => exact O(1) covariance
        let x_tiny: Vec<f64> = x.iter().map(|&v| v * 1.0e-300).collect();
        let y_huge: Vec<f64> = y.iter().map(|&v| v * 1.0e300).collect();
        assert!(((covariance(&x_tiny, &y_huge, 1).unwrap() - c1) / c1).abs() < 1e-12);

        // +1e12 shift invariance
        let x_sh: Vec<f64> = x.iter().map(|&v| v + 1.0e12).collect();
        let y_sh: Vec<f64> = y.iter().map(|&v| v + 1.0e12).collect();
        assert!(((covariance(&x_sh, &y_sh, 1).unwrap() - c1) / c1).abs() < 1e-11);

        // 2. ols_1d: exact line, near-1 R^2 (1 - R^2 ~ 1e-14), near-0 R^2 (~ 1e-20), n = 2 NaN rse.
        let fit = ols_1d(&x, &y).unwrap();
        assert_eq!(fit.n_obs, 5);
        assert!((fit.slope - c1 / covariance(&x, &x, 1).unwrap()).abs() < 1e-14);
        let x_bar = 3.0;
        let y_bar = y.iter().sum::<f64>() / 5.0;
        assert!((fit.intercept - (y_bar - fit.slope * x_bar)).abs() < 1e-14);
        let r_ref = pearson_corr(&x, &y).unwrap();
        assert!((fit.r_squared - r_ref * r_ref).abs() < 1e-14);
        let rss_ref: f64 = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| (yi - (fit.intercept + fit.slope * xi)).powi(2))
            .sum();
        assert!((fit.residual_se - (rss_ref / 3.0).sqrt()).abs() < 1e-14);

        // 1 - R^2 = 1e-14 precision check
        let x4 = [-2.0, -1.0, 1.0, 2.0];
        let eps = 1.0e-7;
        let y_near1 = [-2.0 + eps, -1.0 - 2.0 * eps, 1.0 + 2.0 * eps, 2.0 - eps];
        let fit_near1 = ols_1d(&x4, &y_near1).unwrap();
        let expected_1mr2 = (10.0 * eps * eps) / (10.0 + 10.0 * eps * eps);
        assert!(
            (fit_near1.r_squared - (1.0 - expected_1mr2)).abs() <= 2.0 * f64::EPSILON,
            "1-R^2={:e} vs {:e}",
            1.0 - fit_near1.r_squared,
            expected_1mr2
        );

        // R^2 ~ 1e-20 (nearly orthogonal) precision check
        let eps_small = 1.0e-10;
        let y_near0 = [
            1.0 - 2.0 * eps_small,
            -2.0 - eps_small,
            2.0 + eps_small,
            -1.0 + 2.0 * eps_small,
        ];
        let fit_near0 = ols_1d(&x4, &y_near0).unwrap();
        assert!(fit_near0.r_squared > 0.0 && fit_near0.r_squared < 1e-18);

        // +1e12 shift cancellation-free intercept
        let x_off: Vec<f64> = x4.iter().map(|&v| v + 1.0e12).collect();
        let y_off: Vec<f64> = x4.iter().map(|&v| 2.0 + 3.0 * v + 3.0e12).collect();
        let fit_off = ols_1d(&x_off, &y_off).unwrap();
        assert!((fit_off.slope - 3.0).abs() < 1e-12);
        assert!((fit_off.intercept - 2.0).abs() < 1e-10);

        // n == 2 gives NaN residual_se
        let fit2 = ols_1d(&[1.0, 3.0], &[2.0, 6.0]).unwrap();
        assert!((fit2.slope - 2.0).abs() < 1e-15);
        assert!(fit2.intercept.abs() < 1e-15);
        assert!(fit2.residual_se.is_nan());

        // 3. wls_1d: zero weights excluded, matches replicated OLS, odd pow2 weight scaling.
        let w = [2.0, 0.0, 4.0, 2.0, 8.0];
        let wfit = wls_1d(&x, &y, &w).unwrap();
        assert_eq!(wfit.n_obs, 4);
        // Scale weights by 2^3 (odd exponent): slope, intercept, r_squared invariant; rse scales by 2^(3/2).
        let w_scaled: Vec<f64> = w.iter().map(|&wi| wi * 8.0).collect();
        let wfit_sc = wls_1d(&x, &y, &w_scaled).unwrap();
        assert!((wfit.slope - wfit_sc.slope).abs() < 1e-14);
        assert!((wfit.intercept - wfit_sc.intercept).abs() < 1e-14);
        assert!((wfit.r_squared - wfit_sc.r_squared).abs() < 1e-14);
        assert!((wfit_sc.residual_se - wfit.residual_se * 8.0_f64.sqrt()).abs() < 1e-13);

        // Phase C Finding #5 regression: finite intercept near f64::MAX when |slope * x_bar| > f64::MAX.
        let fit_huge_int =
            ols_1d(&[0.6e308, 1.0e308, 1.4e308], &[-0.2e308, 0.6e308, 1.4e308]).unwrap();
        assert!((fit_huge_int.slope - 2.0).abs() < 1e-13);
        assert!(
            ((fit_huge_int.intercept - (-1.4e308)) / 1.4e308).abs() < 1e-13,
            "intercept={:e}",
            fit_huge_int.intercept
        );
        assert!((fit_huge_int.r_squared - 1.0).abs() <= 1e-14);
        assert!(fit_huge_int.residual_se <= 1e295);

        // 4. Negative tests: constant x -> SingularMatrix, negative weight -> InvalidInput, NaN -> NonFiniteInput.
        assert!(matches!(
            ols_1d(&[2.0; 4], &[1.0, 2.0, 3.0, 4.0]),
            Err(SoError::SingularMatrix(_))
        ));
        assert!(matches!(
            wls_1d(&x, &y, &[1.0, -1.0, 1.0, 1.0, 1.0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            wls_1d(&x, &y, &[1.0, 0.0, 0.0, 0.0, 0.0]),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            ols_1d(&[1.0, f64::NAN], &[1.0, 2.0]),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    /// Independent unpruned two-pass textbook covariance oracle (zero tiling, zero anchoring).
    fn textbook_cov_oracle(data: MatRef<'_, f64>, ddof: usize) -> Mat<f64> {
        let n = data.nrows();
        let p = data.ncols();
        let nf = n as f64;
        let denom = (n - ddof) as f64;
        let mut means = vec![0.0_f64; p];
        for (j, slot) in means.iter_mut().enumerate() {
            let mut s1 = NeumaierSum::new();
            for i in 0..n {
                s1.add(data[(i, j)]);
            }
            let m0 = s1.sum() / nf;
            let mut s2 = NeumaierSum::new();
            for i in 0..n {
                s2.add(data[(i, j)] - m0);
            }
            *slot = m0 + s2.sum() / nf;
        }
        let mut out = Mat::<f64>::zeros(p, p);
        for a in 0..p {
            for b in a..p {
                let mut acc = NeumaierSum::new();
                for i in 0..n {
                    acc.add((data[(i, a)] - means[a]) * (data[(i, b)] - means[b]));
                }
                let v = acc.sum() / denom;
                out[(a, b)] = v;
                out[(b, a)] = v;
            }
        }
        out
    }

    #[test]
    #[allow(
        clippy::panic_in_result_fn,
        reason = "test uses `?` for fixture setup alongside assertions"
    )]
    fn cov_matrix_tiled_c_f_parity_shifts_and_extreme_scales() -> SoResult<()> {
        let mut rng = SoRng::seed(20_265);
        let n = 2_400usize;
        let p = 16usize;
        let mut row_buf = vec![0.0_f64; n * p];
        for i in 0..n {
            let f0 = rng.standard_normal();
            let f1 = rng.standard_normal();
            for j in 0..p {
                let l0 = ((j + 1) as f64 * 0.21).sin();
                let l1 = ((j + 1) as f64 * 0.37).cos();
                row_buf[i * p + j] = l0 * f0 + 0.7 * l1 * f1 + 0.5 * rng.standard_normal();
            }
        }
        let mut col_buf = vec![0.0_f64; n * p];
        for j in 0..p {
            for i in 0..n {
                col_buf[j * n + i] = row_buf[i * p + j];
            }
        }

        let x_c = mat_ref_row_major(&row_buf, n, p)?;
        let x_f = mat_ref_col_major(&col_buf, n, p)?;

        for ddof in [0usize, 1usize] {
            let cov_c = cov_matrix(x_c, ddof)?;
            let cov_f = cov_matrix(x_f, ddof)?;
            let cov_ref = textbook_cov_oracle(x_c, ddof);
            for a in 0..p {
                for b in 0..p {
                    assert!(
                        (cov_c[(a, b)] - cov_f[(a, b)]).abs() <= 1e-14,
                        "C vs F mismatch at ({a},{b}) ddof={ddof}"
                    );
                    assert!(
                        (cov_c[(a, b)] - cov_ref[(a, b)]).abs() <= 1e-14,
                        "C vs textbook mismatch at ({a},{b}) ddof={ddof}"
                    );
                    assert_eq!(cov_c[(a, b)].to_bits(), cov_c[(b, a)].to_bits());
                    assert_eq!(cov_f[(a, b)].to_bits(), cov_f[(b, a)].to_bits());
                }
            }
        }

        // +1e9 constant shift invariance on dyadic-exact base data (both C-order and F-order).
        let n_sh = 1_200usize;
        let p_sh = 6usize;
        let mut base_row = vec![0.0_f64; n_sh * p_sh];
        for i in 0..n_sh {
            for j in 0..p_sh {
                let raw = (((i * 7 + j * 13 + (i % 5) * (j + 1)) % 31) as f64 - 15.0) * 0.25;
                base_row[i * p_sh + j] = raw;
            }
        }
        let shifted_row: Vec<f64> = base_row.iter().map(|&v| v + 1.0e9).collect();
        let mut shifted_col = vec![0.0_f64; n_sh * p_sh];
        for j in 0..p_sh {
            for i in 0..n_sh {
                shifted_col[j * n_sh + i] = shifted_row[i * p_sh + j];
            }
        }
        let cov_base = cov_matrix(mat_ref_row_major(&base_row, n_sh, p_sh)?, 1)?;
        let cov_sh_c = cov_matrix(mat_ref_row_major(&shifted_row, n_sh, p_sh)?, 1)?;
        let cov_sh_f = cov_matrix(mat_ref_col_major(&shifted_col, n_sh, p_sh)?, 1)?;
        for a in 0..p_sh {
            for b in 0..p_sh {
                assert!(
                    (cov_sh_c[(a, b)] - cov_base[(a, b)]).abs() <= 1e-13,
                    "+1e9 C-order shift drift at ({a},{b})"
                );
                assert!(
                    (cov_sh_f[(a, b)] - cov_base[(a, b)]).abs() <= 1e-13,
                    "+1e9 F-order shift drift at ({a},{b})"
                );
            }
        }

        // Extreme scales: 1e-140, 1e140, mixed [1e-140, 1.0, 1e140], and subnormal 1e-300.
        let small_n = 32usize;
        let small_p = 3usize;
        let mut s_row = vec![0.0_f64; small_n * small_p];
        for i in 0..small_n {
            let t = i as f64;
            s_row[i * small_p] = (t * 0.3).sin() + 0.2 * t;
            s_row[i * small_p + 1] = (t * 0.5).cos() - 0.1 * t;
            s_row[i * small_p + 2] = 0.7 * s_row[i * small_p] - 0.4 * s_row[i * small_p + 1];
        }
        let ref_small = textbook_cov_oracle(mat_ref_row_major(&s_row, small_n, small_p)?, 1);

        for &sc in &[1e-140_f64, 1e140_f64] {
            let scaled: Vec<f64> = s_row.iter().map(|&v| v * sc).collect();
            let got = cov_matrix(mat_ref_row_major(&scaled, small_n, small_p)?, 1)?;
            let sc2 = sc * sc;
            for a in 0..small_p {
                for b in 0..small_p {
                    let want = ref_small[(a, b)] * sc2;
                    let rel = (got[(a, b)] - want).abs() / want.abs().max(1e-300);
                    assert!(rel <= 1e-12, "scale={sc:e} ({a},{b}) rel={rel:e}");
                }
            }
        }

        let scales = [1e-140_f64, 1.0_f64, 1e140_f64];
        let mut mixed_row = vec![0.0_f64; small_n * small_p];
        for i in 0..small_n {
            for j in 0..small_p {
                mixed_row[i * small_p + j] = s_row[i * small_p + j] * scales[j];
            }
        }
        let got_mix = cov_matrix(mat_ref_row_major(&mixed_row, small_n, small_p)?, 1)?;
        for a in 0..small_p {
            for b in 0..small_p {
                let want = ref_small[(a, b)] * scales[a] * scales[b];
                let rel = (got_mix[(a, b)] - want).abs() / want.abs().max(1e-300);
                assert!(rel <= 1e-12, "mixed ({a},{b}) rel={rel:e}");
            }
        }

        // Subnormal (< 1e-290), single-row ddof=0, all-constant, overflow, and NaN/Inf guards.
        let sub_row: Vec<f64> = s_row.iter().map(|&v| v * 1e-300).collect();
        let cov_sub = cov_matrix(mat_ref_row_major(&sub_row, small_n, small_p)?, 1)?;
        for a in 0..small_p {
            for b in 0..small_p {
                assert!(cov_sub[(a, b)].is_finite());
            }
        }

        let one_row = mat_ref_row_major(&[3.0, 4.0], 1, 2)?;
        let cov_one = cov_matrix(one_row, 0)?;
        assert_eq!(cov_one[(0, 0)], 0.0);
        assert_eq!(cov_one[(1, 1)], 0.0);

        let all_const = Mat::from_fn(10, 3, |_, j| (j + 1) as f64);
        let cov_const = cov_matrix(all_const.as_ref(), 1)?;
        assert_eq!(cov_const[(0, 0)], 0.0);
        assert_eq!(cov_const[(2, 2)], 0.0);

        let huge_row: Vec<f64> = s_row.iter().map(|&v| v * 1e200).collect();
        assert!(matches!(
            cov_matrix(mat_ref_row_major(&huge_row, small_n, small_p)?, 1),
            Err(SoError::NumericalInstability(_))
        ));

        let mut bad_row = s_row.clone();
        bad_row[5] = f64::NAN;
        assert!(matches!(
            cov_matrix(mat_ref_row_major(&bad_row, small_n, small_p)?, 1),
            Err(SoError::NonFiniteInput { .. })
        ));
        bad_row[5] = f64::INFINITY;
        assert!(matches!(
            cov_matrix(mat_ref_row_major(&bad_row, small_n, small_p)?, 1),
            Err(SoError::NonFiniteInput { .. })
        ));

        Ok(())
    }

    #[test]
    #[allow(
        clippy::panic_in_result_fn,
        reason = "test uses `?` for fixture setup alongside assertions"
    )]
    fn cov_and_corr_matrix_row_major_col_major_parity() -> SoResult<()> {
        let n = 64usize;
        let p = 5usize;
        let mut row_buf = vec![0.0_f64; n * p];
        for i in 0..n {
            let t = (i as f64) * 0.17;
            row_buf[i * p] = t.sin() + 0.15 * (i as f64);
            row_buf[i * p + 1] = (1.3 * t).cos() - 0.08 * (i as f64);
            row_buf[i * p + 2] = 0.6 * row_buf[i * p] - 0.35 * row_buf[i * p + 1] + (0.7 * t).sin();
            row_buf[i * p + 3] = 1.0e8 + 0.25 * row_buf[i * p + 1] + (0.4 * t).cos();
            row_buf[i * p + 4] = 1.0e-8 * (row_buf[i * p] + 0.5 * (0.9 * t).sin());
        }
        let mut col_buf = vec![0.0_f64; n * p];
        for j in 0..p {
            for i in 0..n {
                col_buf[j * n + i] = row_buf[i * p + j];
            }
        }

        let x_rm = mat_ref_row_major(&row_buf, n, p)?;
        let x_cm = mat_ref_col_major(&col_buf, n, p)?;

        for ddof in [0usize, 1usize] {
            let cov_rm = cov_matrix(x_rm, ddof)?;
            let cov_cm = cov_matrix(x_cm, ddof)?;
            assert_eq!(cov_rm.nrows(), p);
            assert_eq!(cov_rm.ncols(), p);
            for a in 0..p {
                for b in 0..p {
                    let scale = (cov_cm[(a, a)] * cov_cm[(b, b)]).sqrt().max(1e-300);
                    let diff = (cov_rm[(a, b)] - cov_cm[(a, b)]).abs();
                    assert!(
                        diff <= 1e-13 * scale,
                        "cov_matrix RowMajor vs ColMajor mismatch at ({a},{b}) ddof={ddof}: rm={}, cm={}",
                        cov_rm[(a, b)],
                        cov_cm[(a, b)]
                    );
                    assert_eq!(cov_rm[(a, b)].to_bits(), cov_rm[(b, a)].to_bits());
                    assert_eq!(cov_cm[(a, b)].to_bits(), cov_cm[(b, a)].to_bits());
                }
            }
        }

        let corr_rm = corr_matrix(x_rm)?;
        let corr_cm = corr_matrix(x_cm)?;
        assert_eq!(corr_rm.nrows(), p);
        assert_eq!(corr_rm.ncols(), p);
        for a in 0..p {
            assert_eq!(corr_rm[(a, a)], 1.0);
            assert_eq!(corr_cm[(a, a)], 1.0);
            for b in 0..p {
                let diff = (corr_rm[(a, b)] - corr_cm[(a, b)]).abs();
                assert!(
                    diff <= 1e-14,
                    "corr_matrix RowMajor vs ColMajor mismatch at ({a},{b}): rm={}, cm={}",
                    corr_rm[(a, b)],
                    corr_cm[(a, b)]
                );
                assert_eq!(corr_rm[(a, b)].to_bits(), corr_rm[(b, a)].to_bits());
                assert_eq!(corr_cm[(a, b)].to_bits(), corr_cm[(b, a)].to_bits());
            }
        }

        Ok(())
    }

    #[test]
    fn adr005_weighted_covariance_cov_matrix_corr_matrix_and_refusals() {
        // 6-row fixture where row 5 is a dead zero-weight extreme outlier.
        let rows_raw = [
            1.0, 2.5, -0.5, //
            2.0, 4.1, 0.8, //
            3.0, 5.9, 1.2, //
            4.0, 8.2, -1.1, //
            5.0, 9.8, 2.4, //
            999.0, -999.0, 500.0,
        ];
        let n = 6usize;
        let p = 3usize;
        let x_rm = mat_ref_row_major(&rows_raw, n, p).unwrap();
        let mut col_raw = vec![0.0_f64; n * p];
        for j in 0..p {
            for i in 0..n {
                col_raw[j * n + i] = rows_raw[i * p + j];
            }
        }
        let x_cm = mat_ref_col_major(&col_raw, n, p).unwrap();

        let fw = [2.0, 1.0, 3.0, 2.0, 1.0, 0.0];
        let aw = [0.5, 1.5, 2.0, 0.8, 1.2, 0.0];
        let pw = [1.5, 0.7, 2.2, 1.1, 0.9, 0.0];

        // 1. Frequency exact row-replication identity for cov_matrix, corr_matrix, covariance, pearson_r.
        let mut exp_rows = Vec::new();
        for i in 0..n {
            for _ in 0..(fw[i] as usize) {
                for j in 0..p {
                    exp_rows.push(rows_raw[i * p + j]);
                }
            }
        }
        let n_exp = exp_rows.len() / p;
        let x_exp = mat_ref_row_major(&exp_rows, n_exp, p).unwrap();
        for ddof in [0usize, 1] {
            let cfg_f = WeightedStatsConfig::new()
                .with_weights(Weights::frequency(fw.to_vec()).unwrap())
                .with_ddof(ddof);
            let cov_f_rm = cfg_f.cov_matrix(x_rm).unwrap();
            let cov_f_cm = cfg_f.cov_matrix(x_cm).unwrap();
            let cov_exp = cov_matrix(x_exp, ddof).unwrap();
            for a in 0..p {
                for b in 0..p {
                    assert!((cov_f_rm[(a, b)] - cov_exp[(a, b)]).abs() < 1e-13);
                    assert!((cov_f_cm[(a, b)] - cov_exp[(a, b)]).abs() < 1e-13);
                }
            }
            // Scalar covariance matches matrix off-diagonal.
            let c0: Vec<f64> = (0..n).map(|i| x_rm[(i, 0)]).collect();
            let c1: Vec<f64> = (0..n).map(|i| x_rm[(i, 1)]).collect();
            assert!((cfg_f.covariance(&c0, &c1).unwrap() - cov_exp[(0, 1)]).abs() < 1e-13);
        }
        let cfg_f1 =
            WeightedStatsConfig::new().with_weights(Weights::frequency(fw.to_vec()).unwrap());
        let corr_f = cfg_f1.corr_matrix(x_rm).unwrap();
        let corr_exp = corr_matrix(x_exp).unwrap();
        for a in 0..p {
            for b in 0..p {
                assert!((corr_f[(a, b)] - corr_exp[(a, b)]).abs() < 1e-13);
            }
        }
        let c0: Vec<f64> = (0..n).map(|i| x_rm[(i, 0)]).collect();
        let c2: Vec<f64> = (0..n).map(|i| x_rm[(i, 2)]).collect();
        let e0: Vec<f64> = (0..n_exp).map(|i| x_exp[(i, 0)]).collect();
        let e2: Vec<f64> = (0..n_exp).map(|i| x_exp[(i, 2)]).collect();
        let pr_f = cfg_f1.pearson_r(&c0, &c2, Alternative::TwoSided).unwrap();
        let pr_e = pearson_r(&e0, &e2, Alternative::TwoSided).unwrap();
        assert_eq!(pr_f.df, pr_e.df);
        assert!((pr_f.statistic - pr_e.statistic).abs() < 1e-13);
        assert!((pr_f.p_value - pr_e.p_value).abs() < 1e-13);

        // 2. Analytic & Sampling: RowMajor == ColMajor, diagonal == variance, scale invariance.
        for kind_is_sampling in [false, true] {
            let base_w = if kind_is_sampling {
                Weights::sampling(pw.to_vec()).unwrap()
            } else {
                Weights::analytic(aw.to_vec()).unwrap()
            };
            let cfg_base = WeightedStatsConfig::new().with_weights(base_w);
            let cov_rm = cfg_base.cov_matrix(x_rm).unwrap();
            let cov_cm = cfg_base.cov_matrix(x_cm).unwrap();
            for a in 0..p {
                let col_a: Vec<f64> = (0..n).map(|i| x_rm[(i, a)]).collect();
                assert!((cov_rm[(a, a)] - cfg_base.variance(&col_a).unwrap()).abs() < 1e-13);
                for b in 0..p {
                    assert!((cov_rm[(a, b)] - cov_cm[(a, b)]).abs() < 1e-13);
                }
            }

            // 0-ULP dyadic 8.0 * w invariance and < 1e-13 invariance for 7.5 * w, 1e120 * w.
            let w_raw = if kind_is_sampling { &pw } else { &aw };
            for &factor in &[8.0_f64, 7.5, 1e120] {
                let ws: Vec<f64> = w_raw.iter().map(|&v| v * factor).collect();
                let w_sc = if kind_is_sampling {
                    Weights::sampling(ws).unwrap()
                } else {
                    Weights::analytic(ws).unwrap()
                };
                let cov_sc = WeightedStatsConfig::new()
                    .with_weights(w_sc)
                    .cov_matrix(x_rm)
                    .unwrap();
                for a in 0..p {
                    for b in 0..p {
                        if factor == 8.0 {
                            assert_eq!(cov_sc[(a, b)].to_bits(), cov_rm[(a, b)].to_bits());
                        } else {
                            assert!((cov_sc[(a, b)] - cov_rm[(a, b)]).abs() < 1e-13);
                        }
                    }
                }
            }
        }

        // 3. MissingPolicy::Omit drops NaN rows in matrix and weights cleanly.
        let mut na_rows = rows_raw.to_vec();
        na_rows[p + 1] = f64::NAN; // drop row 1
        let x_na = mat_ref_row_major(&na_rows, n, p).unwrap();
        let cov_omit = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(aw.to_vec()).unwrap())
            .with_missing(MissingPolicy::Omit)
            .cov_matrix(x_na)
            .unwrap();
        let clean_rows: Vec<f64> = [0usize, 2, 3, 4, 5]
            .iter()
            .flat_map(|&r| &rows_raw[r * p..(r + 1) * p])
            .copied()
            .collect();
        let clean_aw = vec![aw[0], aw[2], aw[3], aw[4], aw[5]];
        let cov_clean = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(clean_aw).unwrap())
            .cov_matrix(mat_ref_row_major(&clean_rows, 5, p).unwrap())
            .unwrap();
        for a in 0..p {
            for b in 0..p {
                assert_eq!(cov_omit[(a, b)].to_bits(), cov_clean[(a, b)].to_bits());
            }
        }

        // 4. Mandatory refusals:
        //    - Sampling on pearson_r -> UnsupportedOperation
        let cfg_samp =
            WeightedStatsConfig::new().with_weights(Weights::sampling(pw.to_vec()).unwrap());
        assert!(matches!(
            cfg_samp.pearson_r(&c0, &c2, Alternative::TwoSided),
            Err(SoError::UnsupportedOperation(_))
        ));
        //    - ±Inf rejected under Omit and Propagate
        let mut inf_rows = rows_raw.to_vec();
        inf_rows[2 * p] = f64::NEG_INFINITY;
        let x_inf = mat_ref_row_major(&inf_rows, n, p).unwrap();
        for pol in [
            MissingPolicy::Raise,
            MissingPolicy::Omit,
            MissingPolicy::Propagate,
        ] {
            assert!(matches!(
                WeightedStatsConfig::new()
                    .with_weights(Weights::analytic(aw.to_vec()).unwrap())
                    .with_missing(pol)
                    .cov_matrix(x_inf),
                Err(SoError::NonFiniteInput { .. })
            ));
        }
        //    - Propagate rejected with InvalidInput
        assert!(matches!(
            WeightedStatsConfig::new()
                .with_missing(MissingPolicy::Propagate)
                .cov_matrix(x_rm),
            Err(SoError::InvalidInput(_))
        ));

        // 5. Subnormal (< 1e-290) corr_matrix and pearson_r preserve exact lifted correlation (0 distortion).
        let x_sub = [f64::from_bits(20), f64::from_bits(40), f64::from_bits(100)];
        let y_sub = [f64::from_bits(30), f64::from_bits(90), f64::from_bits(60)];
        let w_sub = [0.3, 0.7, 1.1];
        let x_up: Vec<f64> = x_sub.iter().map(|&v| scale_by_pow2_exp(v, 512)).collect();
        let y_up: Vec<f64> = y_sub.iter().map(|&v| scale_by_pow2_exp(v, 512)).collect();
        let cfg_sub =
            WeightedStatsConfig::new().with_weights(Weights::analytic(w_sub.to_vec()).unwrap());
        let r_sub = cfg_sub
            .pearson_r(&x_sub, &y_sub, Alternative::TwoSided)
            .unwrap()
            .statistic;
        let r_up = cfg_sub
            .pearson_r(&x_up, &y_up, Alternative::TwoSided)
            .unwrap()
            .statistic;
        assert_eq!(r_sub.to_bits(), r_up.to_bits());

        let m_sub = Mat::from_fn(3, 2, |i, j| if j == 0 { x_sub[i] } else { y_sub[i] });
        let m_up = Mat::from_fn(3, 2, |i, j| if j == 0 { x_up[i] } else { y_up[i] });
        let cm_sub = cfg_sub.corr_matrix(m_sub.as_ref()).unwrap();
        let cm_up = cfg_sub.corr_matrix(m_up.as_ref()).unwrap();
        assert_eq!(cm_sub[(0, 1)].to_bits(), cm_up[(0, 1)].to_bits());
    }

    #[test]
    fn spearman_corr_from_ranks_0_ulp_parity_and_errors() {
        use so_core::SoRng;

        let mut rng = SoRng::seed(2026_0921);
        for &n in &[2usize, 3, 7, 16, 64, 300, 2500] {
            let x: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
            let y: Vec<f64> = (0..n)
                .map(|i| 0.7 * x[i] + 0.3 * rng.standard_normal())
                .collect();
            let rx = rank_data(&x, TieMethod::Average).unwrap();
            let ry = rank_data(&y, TieMethod::Average).unwrap();
            let rho_direct = spearman_corr(&x, &y).unwrap();
            let rho_ranks = spearman_corr_from_ranks(&rx, &ry).unwrap();
            assert_eq!(rho_direct.to_bits(), rho_ranks.to_bits(), "n={n}");

            // Heavily tied + -0.0
            let xt: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        -0.0
                    } else {
                        ((i * 7) % 5) as f64
                    }
                })
                .collect();
            let yt: Vec<f64> = (0..n).map(|i| ((i * 11) % 4) as f64).collect();
            let rxt = rank_data(&xt, TieMethod::Average).unwrap();
            let ryt = rank_data(&yt, TieMethod::Average).unwrap();
            assert_eq!(
                spearman_corr(&xt, &yt).unwrap().to_bits(),
                spearman_corr_from_ranks(&rxt, &ryt).unwrap().to_bits(),
                "tied n={n}"
            );
        }

        // Exact ±1.0 on strictly monotone ranks and error validation
        assert_eq!(
            spearman_corr_from_ranks(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]).unwrap(),
            1.0
        );
        assert_eq!(
            spearman_corr_from_ranks(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]).unwrap(),
            -1.0
        );
        assert!(matches!(
            spearman_corr_from_ranks(&[1.0, 2.0], &[1.0]),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            spearman_corr_from_ranks(&[1.0], &[1.0]),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            spearman_corr_from_ranks(&[2.0, 2.0, 2.0], &[1.0, 2.0, 3.0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            spearman_corr_from_ranks(&[1.0, f64::NAN, 3.0], &[1.0, 2.0, 3.0]),
            Err(SoError::NonFiniteInput { name, index: 1 }) if name == "rx"
        ));
    }

    #[test]
    fn spearman_corr_matrix_matches_pairwise_spearman_corr() {
        use so_core::SoRng;

        let mut rng = SoRng::seed(2026_0922);
        for &(n, p) in &[(10usize, 1usize), (15, 2), (40, 5), (300, 12)] {
            let mat = Mat::from_fn(n, p, |i, j| {
                if j % 3 == 0 {
                    ((i * (j + 2)) % 7) as f64 // ties (j+2 never divisible by 7 for j in 0,3,6,9)
                } else {
                    rng.standard_normal() + 0.3 * (i as f64) / (n as f64)
                }
            });
            let sm = spearman_corr_matrix(mat.as_ref()).unwrap();
            assert_eq!(sm.nrows(), p);
            assert_eq!(sm.ncols(), p);
            for j in 0..p {
                assert_eq!(sm[(j, j)], 1.0);
                for i in (j + 1)..p {
                    assert_eq!(sm[(i, j)].to_bits(), sm[(j, i)].to_bits());
                    let ci: Vec<f64> = (0..n).map(|r| mat[(r, i)]).collect();
                    let cj: Vec<f64> = (0..n).map(|r| mat[(r, j)]).collect();
                    let ref_rho = spearman_corr(&ci, &cj).unwrap();
                    if p == 2 {
                        assert_eq!(sm[(i, j)].to_bits(), ref_rho.to_bits());
                    } else {
                        assert!(
                            (sm[(i, j)] - ref_rho).abs() < 1.0e-14,
                            "n={n} p={p} ({i},{j}): got={} ref={ref_rho}",
                            sm[(i, j)]
                        );
                    }
                }
            }
        }

        // Error cases: constant column, n < 2, NaN
        let const_mat = Mat::from_fn(5, 3, |i, j| if j == 1 { 7.0 } else { i as f64 });
        assert!(matches!(
            spearman_corr_matrix(const_mat.as_ref()),
            Err(SoError::InvalidInput(_))
        ));
        let tiny = Mat::from_fn(1, 2, |_, j| j as f64);
        assert!(matches!(
            spearman_corr_matrix(tiny.as_ref()),
            Err(SoError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn pearson_and_spearman_corr_nan_0_ulp_parity_with_external_filter() {
        use so_core::SoRng;

        let mut rng = SoRng::seed(2026_0923);
        let mut scratch = SpearmanNanScratch::with_capacity(2500);

        for &n in &[2usize, 5, 17, 128, 300, 2500] {
            for &nan_rate in &[0.0_f64, 0.10, 0.45] {
                let mut x = Vec::with_capacity(n);
                let mut y = Vec::with_capacity(n);
                for i in 0..n {
                    let xv = rng.standard_normal();
                    let yv = 0.6 * xv + 0.8 * rng.standard_normal();
                    let drop_x =
                        nan_rate > 0.0 && ((i * 19 + 3) % 100) < (nan_rate * 100.0) as usize;
                    let drop_y =
                        nan_rate > 0.0 && ((i * 31 + 7) % 100) < (nan_rate * 100.0) as usize;
                    x.push(if drop_x {
                        if i % 2 == 0 { f64::NAN } else { f64::INFINITY }
                    } else {
                        xv
                    });
                    y.push(if drop_y {
                        if i % 2 == 0 {
                            f64::NAN
                        } else {
                            f64::NEG_INFINITY
                        }
                    } else {
                        yv
                    });
                }

                let mut xf = Vec::new();
                let mut yf = Vec::new();
                for (&xi, &yi) in x.iter().zip(y.iter()) {
                    if xi.is_finite() && yi.is_finite() {
                        xf.push(xi);
                        yf.push(yi);
                    }
                }

                let p_nan = pearson_corr_nan(&x, &y);
                let s_nan = spearman_corr_nan_into(&x, &y, &mut scratch);
                let s_conv = spearman_corr_nan(&x, &y);

                if xf.len() < 2 {
                    assert!(matches!(
                        p_nan,
                        Err(SoError::InsufficientObservations { .. })
                    ));
                    assert!(matches!(
                        s_nan,
                        Err(SoError::InsufficientObservations { .. })
                    ));
                } else {
                    let p_ref = pearson_corr(&xf, &yf).unwrap();
                    let s_ref = spearman_corr(&xf, &yf).unwrap();
                    assert_eq!(
                        p_nan.unwrap().to_bits(),
                        p_ref.to_bits(),
                        "pearson_nan n={n}"
                    );
                    assert_eq!(
                        s_nan.unwrap().to_bits(),
                        s_ref.to_bits(),
                        "spearman_nan n={n}"
                    );
                    assert_eq!(s_conv.unwrap().to_bits(), s_ref.to_bits());
                }
            }
        }

        // Large-offset Sterbenz shift (1e13 + eps) & extreme scale (1e305) with NaNs
        let x_shift = [
            f64::NAN,
            1.0e13 + 1.0,
            1.0e13 + 2.0,
            1.0e13 + 3.0,
            1.0e13 + 4.0,
            1.0e13 + 5.0,
        ];
        let y_shift = [0.0, 10.0, f64::NAN, 30.0, 41.0, 50.0];
        let xf = [1.0e13 + 1.0, 1.0e13 + 3.0, 1.0e13 + 4.0, 1.0e13 + 5.0];
        let yf = [10.0, 30.0, 41.0, 50.0];
        assert_eq!(
            pearson_corr_nan(&x_shift, &y_shift).unwrap().to_bits(),
            pearson_corr(&xf, &yf).unwrap().to_bits()
        );

        let x_big = [1.0e305, f64::NAN, 2.0e305, 3.0e305, 4.0e305];
        let y_big = [2.0e-305, 9.0e-305, 4.0e-305, 6.0e-305, 7.5e-305];
        let xf_b = [1.0e305, 2.0e305, 3.0e305, 4.0e305];
        let yf_b = [2.0e-305, 4.0e-305, 6.0e-305, 7.5e-305];
        assert_eq!(
            pearson_corr_nan(&x_big, &y_big).unwrap().to_bits(),
            pearson_corr(&xf_b, &yf_b).unwrap().to_bits()
        );

        // Steady-state capacity never grew beyond initial 2500
        assert_eq!(scratch.xf.capacity(), 2500);
        assert_eq!(scratch.yf.capacity(), 2500);
        assert_eq!(scratch.rx.capacity(), 2500);
        assert_eq!(scratch.ry.capacity(), 2500);
    }
}
