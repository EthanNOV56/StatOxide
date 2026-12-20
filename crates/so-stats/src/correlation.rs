//! Linear, rank, nonlinear, partial, and matrix correlation estimators.
//!
//! Includes Pearson $r$ (exact Student-$t$ p-value & Fisher-$z$ CI), Spearman $\rho$,
//! Knight's $O(n \log n)$ Kendall $\tau_a / \tau_b / \tau_c$ (with exact Mahonian DP
//! for untied small samples and tie-corrected asymptotic variance), Székely–Rizzo
//! distance correlation & unbiased U-centered $\mathcal{R}_n^*$, Hilbert–Schmidt
//! Independence Criterion (HSIC), QR-residualized partial correlation, and SIMD-backed
//! covariance/correlation matrices.

use std::f64::consts::SQRT_2;

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, validate_finite_slice,
    validate_positive,
};
use so_dist::{ContinuousDist, Normal, StudentT};
use so_linalg::{
    Mat, MatRef, axpy, col_ref_from_slice, compensated_dot, dd_add_with_err, gram_xtx, l2_norm,
    mat_scal_in_place, mat_vec_mul_into, pow2_exponent, scale_by_pow2_exp, sterbenz_anchor,
    two_prod, two_sum, validate_finite_mat,
};
use so_special::{NeumaierSum, norm_ppf};

use crate::descriptive::{
    TieMethod, equilibrated_center, mean_unchecked, quantile_sorted_unchecked, rank_data,
    symmetric_p_value, validate_same_len_finite,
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

/// Sample covariance matrix ($p \times p$) for an $n \times p$ observation matrix,
/// computed via centered SIMD Gram multiplication (`so_linalg::gram_xtx`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `data.ncols() == 0`,
/// [`SoError::InsufficientObservations`] if `data.nrows() <= ddof`, or
/// [`SoError::NonFiniteInput`] if any entry is non-finite.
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
    validate_finite_mat("data", data)?;

    let mut centered = Mat::<f64>::zeros(n, p);
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..p {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = data[(i, j)];
        }
        let mu = mean_unchecked(&col_buf);
        for (i, &v) in col_buf.iter().enumerate() {
            centered[(i, j)] = v - mu;
        }
    }

    let mut gram = gram_xtx(centered.as_ref())?;
    let inv_denom = 1.0 / ((n - ddof) as f64);
    mat_scal_in_place(inv_denom, gram.as_mut())?;
    Ok(gram)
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
}
