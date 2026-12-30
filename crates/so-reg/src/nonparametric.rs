//! Nonparametric & semi-parametric regression: Cleveland (1979) LOWESS, Nadaraya–Watson &
//! Local Linear kernel regression with LOO-CV bandwidth selection, Reinsch $O(n)$ cubic
//! smoothing splines with exact Takahashi GCV trace, and re-exports of [`crate::gam`]
//! Generalized Additive Models (`GamModel`, `BamModel`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, validate_finite_slice, validate_non_empty, validate_non_negative,
    validate_positive,
};
use so_linalg::{
    ColPivQrSolver, Mat, Par, accurate_mean_and_residuals, col_ref_from_slice,
    get_global_parallelism, inf_norm, l2_norm, solve_banded_spd, with_simd,
};
use so_optim::brent_min;

use crate::utils::{median_in_place_unchecked, norm_pdf};

pub use crate::gam::{
    BamConfig, BamConfigBuilder, BamFit, BamModel, FittedCyclicCubic, FittedPSpline,
    FittedSmoothBlock, FittedSmoothKind, FittedTensorMarginal, FittedTensorProduct,
    FittedThinPlate, GamConfig, GamConfigBuilder, GamFit, GamFormulaSmooth, GamModel,
    GamSmoothingMethod, GamSpec, GamSpecBuilder, GamTermPrediction, ParsedGamFormula, SmoothBasis,
    SmoothTerm, SmoothTestRow, fit_smooth_block, parse_gam_formula,
};

#[cfg(test)]
pub(crate) use crate::gam::{direct_pirls_gcv_for_test, wood_gcv_value_and_grad_for_test};

// ============================================================================
// 1. Cleveland (1979) LOWESS (Locally Weighted Scatterplot Smoothing)
// ============================================================================

/// Result of Cleveland (1979) locally weighted regression [`lowess`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LowessResult {
    /// Smoothed values aligned with the original input order of `x` and `y`.
    pub fitted: Vec<f64>,
    /// Final Tukey biweight robustness weights aligned with original input order.
    pub robustness_weights: Vec<f64>,
    /// Neighborhood span fraction `frac` $\in (0, 1]$.
    pub frac: f64,
    /// Number of robustness iterations executed.
    pub iters: usize,
    /// Local polynomial degree (`1` = linear, `2` = quadratic).
    pub degree: usize,
}

/// Window specification for a single local polynomial regression point in [`lowess`].
#[derive(Clone, Copy)]
struct LocalWindow {
    left: usize,
    right: usize,
    center: usize,
    x0: f64,
    h: f64,
    inv_h: f64,
}

/// Minimum `n * span` work before dispatching LOWESS window evaluations across Rayon.
const LOWESS_PAR_MIN_WORK: usize = 32_768;

/// Median of three finite scalars in at most 3 comparisons (outlier-resistant window anchor).
#[inline(always)]
fn median3(a: f64, b: f64, c: f64) -> f64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if c < lo {
        lo
    } else if c > hi {
        hi
    } else {
        c
    }
}

/// Cold 2-pass degree-1 fallback using `inv_h` when single-pass anchoring hits extreme scales
/// or strongly skewed residual mass (`|t0_sh| > 0.9375 * abs_t0`).
#[cold]
#[inline(never)]
#[allow(
    clippy::too_many_arguments,
    reason = "cold fallback reuses precomputed window moments (s0, s1, s2, t0_sh) without recomputing pass 1"
)]
fn local_linear_eval_inv_h_fallback(
    xs: &[f64],
    ys: &[f64],
    rob_w: &[f64],
    win: LocalWindow,
    y_a: f64,
    s0: f64,
    s1: f64,
    s2: f64,
    t0_sh: f64,
) -> f64 {
    let LocalWindow {
        left,
        right,
        x0,
        h,
        inv_h,
        ..
    } = win;
    let y_bar = if t0_sh.is_finite() && (y_a + t0_sh / s0).is_finite() {
        y_a + t0_sh / s0
    } else {
        let mut wy = 0.0_f64;
        for idx in left..=right {
            let dx = xs[idx] - x0;
            let dx_abs = dx.abs();
            if dx_abs < h {
                let u_abs = (dx_abs * inv_h).min(1.0);
                let om = 1.0 - u_abs * u_abs * u_abs;
                let w = rob_w[idx] * om * om * om;
                if w > 0.0 {
                    wy += w * ys[idx];
                }
            }
        }
        wy / s0
    };

    let det = s0 * s2 - s1 * s1;
    if det > 64.0 * f64::EPSILON * s0 * s2 && s2 > 0.0 {
        let mut t1_c = 0.0_f64;
        for idx in left..=right {
            let dx = xs[idx] - x0;
            let dx_abs = dx.abs();
            if dx_abs < h {
                let u_s = dx * inv_h;
                let u_abs = (dx_abs * inv_h).min(1.0);
                let om = 1.0 - u_abs * u_abs * u_abs;
                let w = rob_w[idx] * om * om * om;
                if w > 0.0 {
                    t1_c += w * u_s * (ys[idx] - y_bar);
                }
            }
        }
        y_bar - (s1 * t1_c) / det
    } else {
        y_bar
    }
}

/// Degree-1 local linear regression at `win.x0` using precomputed `inv_h`, outlier-resistant
/// median-of-3 anchoring, 8-lane SIMD-friendly single-pass moment accumulation, and cold
/// 2-pass fallback on extreme scales or strong residual skew.
#[inline(always)]
fn local_linear_eval_simd(xs: &[f64], ys: &[f64], rob_w: &[f64], win: LocalWindow) -> f64 {
    let LocalWindow {
        left,
        right,
        center,
        x0,
        h,
        inv_h,
    } = win;

    if h <= 0.0 || !h.is_finite() {
        return local_constant_window_eval(ys, rob_w, left, right);
    }

    if inv_h > 0.0 {
        let q_step = ((right - left) / 4).max(1);
        let i_lo = center.saturating_sub(q_step).max(left);
        let i_hi = (center + q_step).min(right);
        let y_a = median3(ys[i_lo], ys[center], ys[i_hi]);

        let x_win = &xs[left..=right];
        let y_win = &ys[left..=right];
        let r_win = &rob_w[left..=right];
        let (x_chunks, x_rem) = x_win.as_chunks::<8>();
        let (y_chunks, y_rem) = y_win.as_chunks::<8>();
        let (r_chunks, r_rem) = r_win.as_chunks::<8>();

        let mut s0_v = [0.0_f64; 8];
        let mut s1_v = [0.0_f64; 8];
        let mut s2_v = [0.0_f64; 8];
        let mut t0_v = [0.0_f64; 8];
        let mut t1_v = [0.0_f64; 8];
        let mut ab_v = [0.0_f64; 8];

        for ((xc, yc), rc) in x_chunks.iter().zip(y_chunks.iter()).zip(r_chunks.iter()) {
            for l in 0..8 {
                let dx = xc[l] - x0;
                let dx_abs = dx.abs();
                let u_s = dx * inv_h;
                let u_abs = (dx_abs * inv_h).min(1.0);
                let om = 1.0 - u_abs * u_abs * u_abs;
                let w = if dx_abs < h {
                    rc[l] * om * om * om
                } else {
                    0.0
                };
                let dy = yc[l] - y_a;
                let wu = w * u_s;
                s0_v[l] += w;
                s1_v[l] += wu;
                s2_v[l] += wu * u_s;
                t0_v[l] += w * dy;
                t1_v[l] += wu * dy;
                ab_v[l] += w * dy.abs();
            }
        }
        for ((&xv, &yv), &rv) in x_rem.iter().zip(y_rem.iter()).zip(r_rem.iter()) {
            let dx = xv - x0;
            let dx_abs = dx.abs();
            let u_s = dx * inv_h;
            let u_abs = (dx_abs * inv_h).min(1.0);
            let om = 1.0 - u_abs * u_abs * u_abs;
            let w = if dx_abs < h { rv * om * om * om } else { 0.0 };
            let dy = yv - y_a;
            let wu = w * u_s;
            s0_v[0] += w;
            s1_v[0] += wu;
            s2_v[0] += wu * u_s;
            t0_v[0] += w * dy;
            t1_v[0] += wu * dy;
            ab_v[0] += w * dy.abs();
        }

        let s0 = ((s0_v[0] + s0_v[1]) + (s0_v[2] + s0_v[3]))
            + ((s0_v[4] + s0_v[5]) + (s0_v[6] + s0_v[7]));
        let s1 = ((s1_v[0] + s1_v[1]) + (s1_v[2] + s1_v[3]))
            + ((s1_v[4] + s1_v[5]) + (s1_v[6] + s1_v[7]));
        let s2 = ((s2_v[0] + s2_v[1]) + (s2_v[2] + s2_v[3]))
            + ((s2_v[4] + s2_v[5]) + (s2_v[6] + s2_v[7]));
        let t0_sh = ((t0_v[0] + t0_v[1]) + (t0_v[2] + t0_v[3]))
            + ((t0_v[4] + t0_v[5]) + (t0_v[6] + t0_v[7]));
        let t1_sh = ((t1_v[0] + t1_v[1]) + (t1_v[2] + t1_v[3]))
            + ((t1_v[4] + t1_v[5]) + (t1_v[6] + t1_v[7]));
        let abs_t0 = ((ab_v[0] + ab_v[1]) + (ab_v[2] + ab_v[3]))
            + ((ab_v[4] + ab_v[5]) + (ab_v[6] + ab_v[7]));

        if s0.is_finite() {
            if s0 <= 0.0 {
                return ys[left];
            }
            if abs_t0 == 0.0 {
                return y_a;
            }
            let det = s0 * s2 - s1 * s1;
            if t0_sh.is_finite()
                && t1_sh.is_finite()
                && abs_t0.is_finite()
                && t0_sh.abs() <= 0.9375_f64 * abs_t0
            {
                let delta_y = t0_sh / s0;
                let y_bar = y_a + delta_y;
                if y_bar.is_finite() {
                    return if det > 64.0 * f64::EPSILON * s0 * s2 && s2 > 0.0 {
                        let t1_c = t1_sh - s1 * delta_y;
                        y_a + (delta_y - (s1 * t1_c) / det)
                    } else {
                        y_bar
                    };
                }
            }

            return local_linear_eval_inv_h_fallback(xs, ys, rob_w, win, y_a, s0, s1, s2, t0_sh);
        }
    }

    // Subnormal `h` (`inv_h == 0.0`) or non-finite weight fallback: exact 2-pass `(x - x0) / h`.
    local_linear_eval_two_pass(xs, ys, rob_w, left, right, x0, h)
}

/// Cold weighted-mean fallback for degenerate zero-width windows (`h <= 0` or `!h.is_finite()`).
#[cold]
#[inline(never)]
fn local_constant_window_eval(ys: &[f64], rob_w: &[f64], left: usize, right: usize) -> f64 {
    let mut w_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    for idx in left..=right {
        let w = rob_w[idx];
        w_sum += w;
        wy_sum += w * ys[idx];
    }
    if w_sum > 0.0 {
        wy_sum / w_sum
    } else {
        ys[left]
    }
}

/// Exact 2-pass degree-1 local linear regression using direct division `(x - x0) / h`.
#[cold]
#[inline(never)]
fn local_linear_eval_two_pass(
    xs: &[f64],
    ys: &[f64],
    rob_w: &[f64],
    left: usize,
    right: usize,
    x0: f64,
    h: f64,
) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut t0 = 0.0_f64;
    for idx in left..=right {
        let u_s = (xs[idx] - x0) / h;
        let u_abs = u_s.abs().min(1.0);
        let om = 1.0 - u_abs * u_abs * u_abs;
        let w = rob_w[idx] * om * om * om;
        if w <= 0.0 {
            continue;
        }
        s0 += w;
        s1 += w * u_s;
        s2 += w * u_s * u_s;
        t0 += w * ys[idx];
    }
    if s0 <= 0.0 {
        return ys[left];
    }
    let y_bar = t0 / s0;
    let det = s0 * s2 - s1 * s1;
    if det > 64.0 * f64::EPSILON * s0 * s2 && s2 > 0.0 {
        let mut t1_c = 0.0_f64;
        for idx in left..=right {
            let u_s = (xs[idx] - x0) / h;
            let u_abs = u_s.abs().min(1.0);
            let om = 1.0 - u_abs * u_abs * u_abs;
            let w = rob_w[idx] * om * om * om;
            if w > 0.0 {
                t1_c += w * u_s * (ys[idx] - y_bar);
            }
        }
        y_bar - (s1 * t1_c) / det
    } else {
        y_bar
    }
}

/// Evaluate local tricube-weighted quadratic fit (degree 2) at `win.x0`.
fn local_quad_eval(xs: &[f64], ys: &[f64], rob_w: &[f64], win: LocalWindow) -> f64 {
    let LocalWindow {
        left,
        right,
        x0,
        h,
        inv_h,
        ..
    } = win;
    if h <= 0.0 || !h.is_finite() {
        return local_constant_window_eval(ys, rob_w, left, right);
    }

    // Degree 2: local quadratic regression in dimensionless u = (x - x0) / h in [-1, 1].
    let m = right - left + 1;
    let mut a = Mat::<f64>::zeros(m, 3);
    let mut weights = vec![0.0_f64; m];
    let mut total_w = 0.0_f64;
    let mut wy = 0.0_f64;
    for r in 0..m {
        let idx = left + r;
        let dx = xs[idx] - x0;
        let (u_s, w) = if inv_h > 0.0 {
            let dx_abs = dx.abs();
            if dx_abs < h {
                let u_s = dx * inv_h;
                let u_abs = (dx_abs * inv_h).min(1.0);
                let om = 1.0 - u_abs * u_abs * u_abs;
                (u_s, rob_w[idx] * om * om * om)
            } else {
                (dx * inv_h, 0.0)
            }
        } else {
            let u_s = dx / h;
            let u_abs = u_s.abs().min(1.0);
            let om = 1.0 - u_abs * u_abs * u_abs;
            (u_s, rob_w[idx] * om * om * om)
        };
        weights[r] = w;
        total_w += w;
        wy += w * ys[idx];
        let sw = w.max(0.0).sqrt();
        a[(r, 0)] = sw;
        a[(r, 1)] = sw * u_s;
        a[(r, 2)] = sw * u_s * u_s;
    }
    if total_w <= 0.0 {
        return ys[left];
    }
    let y_bar = wy / total_w;
    let mut b = vec![0.0_f64; m];
    for r in 0..m {
        let sw = weights[r].max(0.0).sqrt();
        b[r] = sw * (ys[left + r] - y_bar);
    }
    if let Ok(qr) = ColPivQrSolver::factor(a.as_ref(), None)
        && qr.rank() >= 1
        && let Ok(coef) = qr.solve_ls(col_ref_from_slice(&b))
    {
        y_bar + coef[0]
    } else {
        y_bar
    }
}

/// Evaluate one full LOWESS smoothing pass over `windows` into `y_hat_sorted`, dispatching
/// across contiguous Rayon chunks when `use_par` is enabled while hoisting `with_simd` once
/// per chunk around the tight `#[inline(always)]` degree-1 kernel for 0-ULP `1T == 4T` determinism.
fn lowess_eval_pass(
    xs: &[f64],
    ys: &[f64],
    rob_w: &[f64],
    windows: &[LocalWindow],
    y_hat_sorted: &mut [f64],
    degree: usize,
    use_par: bool,
) {
    if degree == 1 {
        if use_par {
            let n = windows.len();
            let min_chunk = (n / (rayon::current_num_threads().saturating_mul(4)).max(1)).max(16);
            y_hat_sorted
                .par_chunks_mut(min_chunk)
                .zip(windows.par_chunks(min_chunk))
                .for_each(|(out_chunk, win_chunk)| {
                    with_simd(
                        #[inline(always)]
                        || {
                            for (slot, &win) in out_chunk.iter_mut().zip(win_chunk.iter()) {
                                *slot = local_linear_eval_simd(xs, ys, rob_w, win);
                            }
                        },
                    );
                });
        } else {
            with_simd(
                #[inline(always)]
                || {
                    for (slot, &win) in y_hat_sorted.iter_mut().zip(windows.iter()) {
                        *slot = local_linear_eval_simd(xs, ys, rob_w, win);
                    }
                },
            );
        }
    } else if use_par {
        let n = windows.len();
        let min_chunk = (n / (rayon::current_num_threads().saturating_mul(4)).max(1)).max(16);
        y_hat_sorted
            .par_chunks_mut(min_chunk)
            .zip(windows.par_chunks(min_chunk))
            .for_each(|(out_chunk, win_chunk)| {
                for (slot, &win) in out_chunk.iter_mut().zip(win_chunk.iter()) {
                    *slot = local_quad_eval(xs, ys, rob_w, win);
                }
            });
    } else {
        for (slot, &win) in y_hat_sorted.iter_mut().zip(windows.iter()) {
            *slot = local_quad_eval(xs, ys, rob_w, win);
        }
    }
}

/// Cleveland (1979) LOWESS locally weighted polynomial smoother with Tukey biweight robustness.
///
/// Matches `statsmodels.nonparametric.lowess` (linear `degree = 1` or quadratic `degree = 2`,
/// tricube kernel weights, and `iters` Tukey biweight reweighting iterations).
///
/// # Errors
///
/// Returns [`SoError`] if `x`/`y` lengths mismatch, contain non-finite values, `frac` is outside
/// `(0, 1]`, `degree` is not `1` or `2`, or `x.len() <= degree`.
pub fn lowess(
    x: &[f64],
    y: &[f64],
    frac: f64,
    iters: usize,
    degree: usize,
) -> SoResult<LowessResult> {
    validate_non_empty("lowess", x)?;
    let n = x.len();
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "lowess y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_slice("x", x)?;
    validate_finite_slice("y", y)?;
    if !frac.is_finite() || frac <= 0.0 || frac > 1.0 {
        return Err(SoError::InvalidInput(format!(
            "lowess requires frac in (0, 1], got {frac}"
        )));
    }
    if degree != 1 && degree != 2 {
        return Err(SoError::InvalidInput(format!(
            "lowess supports local polynomial degree 1 or 2, got {degree}"
        )));
    }
    if n <= degree {
        return Err(SoError::InsufficientObservations {
            context: "lowess".to_owned(),
            required: degree + 1,
            actual: n,
        });
    }

    // Sort by x while retaining original indices.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let xs: Vec<f64> = order.iter().map(|&i| x[i]).collect();
    let ys: Vec<f64> = order.iter().map(|&i| y[i]).collect();

    let span = (((frac * (n as f64) + 1e-10).floor() as usize).max(degree + 1)).min(n);

    // Precompute O(n) sliding nearest-neighbor window [left_i, right_i] for each sorted x_i.
    let mut windows = Vec::with_capacity(n);
    let mut left = 0usize;
    let mut right = span - 1;
    for (i, &xi) in xs.iter().enumerate() {
        while right + 1 < n && (xs[right + 1] - xi) < (xi - xs[left]) {
            left += 1;
            right += 1;
        }
        let h = (xi - xs[left]).max(xs[right] - xi);
        let inv_h = if h > 0.0 && h.is_finite() {
            let r = 1.0 / h;
            if r.is_finite() && r > 0.0 { r } else { 0.0 }
        } else {
            0.0
        };
        windows.push(LocalWindow {
            left,
            right,
            center: i,
            x0: xi,
            h,
            inv_h,
        });
    }

    let use_par = n >= 64
        && n.saturating_mul(span) >= LOWESS_PAR_MIN_WORK
        && get_global_parallelism() != Par::Seq
        && rayon::current_thread_index().is_none()
        && rayon::current_num_threads() > 1;

    let mut rob_w = vec![1.0_f64; n];
    let mut y_hat_sorted = vec![0.0_f64; n];
    let mut abs_res = if iters > 0 {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };
    let mut med_scratch = if iters > 0 {
        vec![0.0_f64; n]
    } else {
        Vec::new()
    };

    for pass in 0..=iters {
        lowess_eval_pass(
            &xs,
            &ys,
            &rob_w,
            &windows,
            &mut y_hat_sorted,
            degree,
            use_par,
        );

        if pass == iters {
            break;
        }

        for ((&yi, &fi), dst) in ys.iter().zip(y_hat_sorted.iter()).zip(abs_res.iter_mut()) {
            *dst = (yi - fi).abs();
        }
        med_scratch.copy_from_slice(&abs_res);
        let med_res = median_in_place_unchecked(&mut med_scratch);
        if med_res <= 1e-12 {
            break;
        }
        let scale6 = 6.0 * med_res;
        let inv_scale6 = 1.0 / scale6;
        for (&ar, rw) in abs_res.iter().zip(rob_w.iter_mut()) {
            *rw = if ar < scale6 {
                let u = ar * inv_scale6;
                let om = 1.0 - u * u;
                om * om
            } else {
                0.0
            };
        }
    }

    // Map sorted outputs back to original observation order.
    let mut fitted = vec![0.0_f64; n];
    let mut robustness_weights = vec![0.0_f64; n];
    for (s_idx, &orig_idx) in order.iter().enumerate() {
        fitted[orig_idx] = y_hat_sorted[s_idx];
        robustness_weights[orig_idx] = rob_w[s_idx];
    }

    Ok(LowessResult {
        fitted,
        robustness_weights,
        frac,
        iters,
        degree,
    })
}

// ============================================================================
// 2. Kernel Regression (Nadaraya-Watson & Local Linear with LOO-CV Bandwidth)
// ============================================================================

/// Nonparametric kernel regression estimator type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelRegKind {
    /// Nadaraya鈥揥atson local constant estimator.
    NadarayaWatson,
    /// Local linear estimator (automatic boundary bias correction).
    #[default]
    LocalLinear,
}

/// Smoothing kernel function for [`KernelReg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmoothKernel {
    /// Standard Gaussian kernel $\phi(u)$.
    #[default]
    Gaussian,
    /// Epanechnikov optimal compact kernel $\frac{3}{4}(1 - u^2) \mathbf{1}(|u| < 1)$.
    Epanechnikov,
    /// Tricube kernel $\frac{70}{81}(1 - |u|^3)^3 \mathbf{1}(|u| < 1)$.
    Tricube,
}

impl SmoothKernel {
    #[inline]
    fn eval(self, u: f64) -> f64 {
        let au = u.abs();
        match self {
            Self::Gaussian => norm_pdf(u),
            Self::Epanechnikov => {
                if au < 1.0 {
                    0.75 * (1.0 - u * u)
                } else {
                    0.0
                }
            }
            Self::Tricube => {
                if au < 1.0 {
                    let om = 1.0 - au * au * au;
                    (70.0 / 81.0) * om * om * om
                } else {
                    0.0
                }
            }
        }
    }
}

/// Fitted 1D Kernel Regression model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelRegFit {
    /// Estimator type (`NadarayaWatson` or `LocalLinear`).
    pub kind: KernelRegKind,
    /// Smoothing kernel function.
    pub kernel: SmoothKernel,
    /// Selected (or user-provided) bandwidth $h > 0$.
    pub bandwidth: f64,
    /// Exact Leave-One-Out CV MSE at `bandwidth`.
    pub loocv_mse: f64,
    /// In-sample fitted values.
    pub fitted: Vec<f64>,
    /// Training predictor values retained for prediction.
    x_train: Vec<f64>,
    /// Training response values retained for prediction.
    y_train: Vec<f64>,
}

fn kernel_eval_point(
    x_train: &[f64],
    y_train: &[f64],
    x0: f64,
    h: f64,
    kind: KernelRegKind,
    kernel: SmoothKernel,
    exclude_idx: Option<usize>,
) -> Option<f64> {
    let inv_h = 1.0 / h;
    match kind {
        KernelRegKind::NadarayaWatson => {
            let mut w_sum = 0.0_f64;
            let mut wy_sum = 0.0_f64;
            for (i, (&xi, &yi)) in x_train.iter().zip(y_train.iter()).enumerate() {
                if exclude_idx == Some(i) {
                    continue;
                }
                let w = kernel.eval((xi - x0) * inv_h);
                if w > 0.0 {
                    w_sum += w;
                    wy_sum += w * yi;
                }
            }
            if w_sum > 1e-300 {
                Some(wy_sum / w_sum)
            } else {
                None
            }
        }
        KernelRegKind::LocalLinear => {
            // Dimensionless local coordinates u = (x - x0) / h avoid dx^2 overflow/underflow
            // and scale-dependent determinant thresholds.
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut t0 = 0.0_f64;
            for (i, (&xi, &yi)) in x_train.iter().zip(y_train.iter()).enumerate() {
                if exclude_idx == Some(i) {
                    continue;
                }
                let u = (xi - x0) * inv_h;
                let w = kernel.eval(u);
                if w > 0.0 {
                    s0 += w;
                    s1 += w * u;
                    s2 += w * u * u;
                    t0 += w * yi;
                }
            }
            if s0 <= 1e-300 {
                return None;
            }
            let y_bar = t0 / s0;
            let det = s0 * s2 - s1 * s1;
            if det > 64.0 * f64::EPSILON * s0 * s2 && s2 > 0.0 {
                let mut t1_c = 0.0_f64;
                for (i, (&xi, &yi)) in x_train.iter().zip(y_train.iter()).enumerate() {
                    if exclude_idx == Some(i) {
                        continue;
                    }
                    let u = (xi - x0) * inv_h;
                    let w = kernel.eval(u);
                    if w > 0.0 {
                        t1_c += w * u * (yi - y_bar);
                    }
                }
                Some(y_bar - (s1 * t1_c) / det)
            } else {
                Some(y_bar)
            }
        }
    }
}

fn kernel_loocv(x: &[f64], y: &[f64], h: f64, kind: KernelRegKind, kernel: SmoothKernel) -> f64 {
    let n = x.len();
    let mut sse = 0.0_f64;
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).enumerate() {
        let Some(pred) = kernel_eval_point(x, y, xi, h, kind, kernel, Some(i)) else {
            return 1e30;
        };
        let d = yi - pred;
        sse += d * d;
    }
    sse / (n as f64)
}

impl KernelRegFit {
    /// Predict at arbitrary new query points `x_new`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_new` contains non-finite values or a compact kernel has empty
    /// support around a query point.
    pub fn predict(&self, x_new: &[f64]) -> SoResult<Vec<f64>> {
        validate_finite_slice("x_new", x_new)?;
        let mut out = Vec::with_capacity(x_new.len());
        for (i, &xq) in x_new.iter().enumerate() {
            let val = kernel_eval_point(
                &self.x_train,
                &self.y_train,
                xq,
                self.bandwidth,
                self.kind,
                self.kernel,
                None,
            )
            .ok_or_else(|| {
                SoError::NumericalInstability(format!(
                    "KernelRegFit::predict: zero kernel weight support at x_new[{i}] = {xq}"
                ))
            })?;
            out.push(val);
        }
        Ok(out)
    }
}

/// 1D Kernel Regression estimator (Nadaraya鈥揥atson & Local Linear) with exact LOO-CV bandwidth selection.
#[derive(Debug, Clone, Copy, Default)]
pub struct KernelReg;

impl KernelReg {
    /// Fit a 1D kernel regression model with optional explicit `bandwidth` (`None` optimizes
    /// exact LOO-CV via `so_optim::brent_min`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, `x.len() < 3`, or `bandwidth <= 0`.
    pub fn fit(
        x: &[f64],
        y: &[f64],
        kind: KernelRegKind,
        kernel: SmoothKernel,
        bandwidth: Option<f64>,
    ) -> SoResult<KernelRegFit> {
        validate_non_empty("KernelReg::fit", x)?;
        let n = x.len();
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "KernelReg::fit y".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        if n < 3 {
            return Err(SoError::InsufficientObservations {
                context: "KernelReg::fit".to_owned(),
                required: 3,
                actual: n,
            });
        }
        validate_finite_slice("x", x)?;
        validate_finite_slice("y", y)?;

        let nf = n as f64;
        let x_parts = accurate_mean_and_residuals(x)?;
        let max_abs_x = inf_norm(x);
        let x_sd = l2_norm(&x_parts.residuals) / (nf - 1.0).sqrt();
        if !x_sd.is_finite() || x_sd == 0.0 || x_sd <= 64.0 * f64::EPSILON * max_abs_x {
            return Err(SoError::SingularMatrix(
                "KernelReg::fit: predictor x is constant".to_owned(),
            ));
        }

        let h_opt = match bandwidth {
            Some(h) => {
                validate_positive("bandwidth", h)?;
                h
            }
            None => {
                // Silverman baseline + multi-point log-bandwidth scan + Brent refinement.
                let h_silv = 1.06 * x_sd * nf.powf(-0.2);
                let lo = (0.05 * h_silv).ln();
                let hi = (5.0 * x_sd).ln();
                let n_grid = 25usize;
                let mut best_k = 0usize;
                let mut best_cv = f64::INFINITY;
                for k in 0..n_grid {
                    let lh = lo + (hi - lo) * (k as f64) / ((n_grid - 1) as f64);
                    let cv = kernel_loocv(x, y, lh.exp(), kind, kernel);
                    if cv < best_cv {
                        best_cv = cv;
                        best_k = k;
                    }
                }
                let a = if best_k == 0 {
                    lo
                } else {
                    lo + (hi - lo) * ((best_k - 1) as f64) / ((n_grid - 1) as f64)
                };
                let b = if best_k + 1 < n_grid {
                    lo + (hi - lo) * ((best_k + 1) as f64) / ((n_grid - 1) as f64)
                } else {
                    hi
                };
                let (lh_star, _) = brent_min(
                    |lh| kernel_loocv(x, y, lh.exp(), kind, kernel),
                    a,
                    b,
                    1e-6,
                    80,
                )?;
                lh_star.exp()
            }
        };

        let loocv_mse = kernel_loocv(x, y, h_opt, kind, kernel);
        let mut fitted = Vec::with_capacity(n);
        for &xi in x {
            let val = kernel_eval_point(x, y, xi, h_opt, kind, kernel, None).unwrap_or(0.0);
            fitted.push(val);
        }

        Ok(KernelRegFit {
            kind,
            kernel,
            bandwidth: h_opt,
            loocv_mse,
            fitted,
            x_train: x.to_vec(),
            y_train: y.to_vec(),
        })
    }
}

// ============================================================================
// 3. Reinsch O(n) Cubic Smoothing Spline with Exact Takahashi GCV Trace
// ============================================================================

/// Fitted Reinsch $O(n)$ natural cubic smoothing spline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmoothingSplineFit {
    /// Distinct sorted knot locations $x_0 < x_1 < \dots < x_{m-1}$.
    pub knots: Vec<f64>,
    /// Fitted spline values $g(x_i)$ at each distinct knot.
    pub knot_values: Vec<f64>,
    /// Second derivatives $\gamma_i = g''(x_i)$ at each knot ($\gamma_0 = \gamma_{m-1} = 0$).
    pub second_derivs: Vec<f64>,
    /// Selected (or user-provided) smoothing parameter $\lambda \ge 0$.
    pub lambda: f64,
    /// Exact effective degrees of freedom $\operatorname{tr}(S_\lambda)$.
    pub effective_df: f64,
    /// Generalized Cross-Validation score at `lambda`.
    pub gcv: f64,
    /// Fitted values aligned with the original input order of `x`.
    pub fitted: Vec<f64>,
}

struct ReinschWorkspace {
    knots: Vec<f64>,
    y_agg: Vec<f64>,
    weights: Vec<f64>,
    h: Vec<f64>,
    qty: Vec<f64>,
    r0: Vec<f64>,
    r1: Vec<f64>,
    b0: Vec<f64>,
    b1: Vec<f64>,
    b2: Vec<f64>,
    n_orig: usize,
    within_rss: f64,
    orig_to_knot: Vec<usize>,
}

impl ReinschWorkspace {
    fn build(x: &[f64], y: &[f64]) -> SoResult<Self> {
        let n = x.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));

        let x_span = (x[order[n - 1]] - x[order[0]]).abs();
        let merge_tol = 1e-12 * x_span.max(1.0);

        let mut knots = Vec::new();
        let mut y_agg = Vec::new();
        let mut weights = Vec::new();
        let mut orig_to_knot = vec![0usize; n];
        let mut within_rss = 0.0_f64;

        let mut start = 0usize;
        while start < n {
            let x_val = x[order[start]];
            let mut end = start + 1;
            while end < n && (x[order[end]] - x_val).abs() <= merge_tol {
                end += 1;
            }
            let cnt = (end - start) as f64;
            let mean_y: f64 = order[start..end].iter().map(|&i| y[i]).sum::<f64>() / cnt;
            let k_idx = knots.len();
            for &orig_i in &order[start..end] {
                orig_to_knot[orig_i] = k_idx;
                let d = y[orig_i] - mean_y;
                within_rss += d * d;
            }
            knots.push(x_val);
            y_agg.push(mean_y);
            weights.push(cnt);
            start = end;
        }

        let m = knots.len();
        if m < 3 {
            return Err(SoError::InsufficientObservations {
                context: "SmoothingSpline requires at least 3 distinct x values".to_owned(),
                required: 3,
                actual: m,
            });
        }

        let h: Vec<f64> = knots.windows(2).map(|w| w[1] - w[0]).collect();
        let k = m - 2;

        // Tridiagonal R (k x k) and Q^T y (length k).
        let mut r0 = Vec::with_capacity(k);
        let mut r1 = Vec::with_capacity(k.saturating_sub(1));
        let mut qty = Vec::with_capacity(k);
        for j in 0..k {
            r0.push((h[j] + h[j + 1]) / 3.0);
            if j + 1 < k {
                r1.push(h[j + 1] / 6.0);
            }
            let q_val = (y_agg[j + 2] - y_agg[j + 1]) / h[j + 1] - (y_agg[j + 1] - y_agg[j]) / h[j];
            qty.push(q_val);
        }

        // Pentadiagonal B = Q^T W^{-1} Q (k x k).
        let mut b0 = Vec::with_capacity(k);
        let mut b1 = Vec::with_capacity(k.saturating_sub(1));
        let mut b2 = Vec::with_capacity(k.saturating_sub(2));
        for j in 0..k {
            let inv_hj = 1.0 / h[j];
            let inv_hj1 = 1.0 / h[j + 1];
            let s_j = inv_hj + inv_hj1;
            b0.push(
                inv_hj * inv_hj / weights[j]
                    + s_j * s_j / weights[j + 1]
                    + inv_hj1 * inv_hj1 / weights[j + 2],
            );
            if j + 1 < k {
                let inv_hj2 = 1.0 / h[j + 2];
                let s_j1 = inv_hj1 + inv_hj2;
                b1.push(-s_j * inv_hj1 / weights[j + 1] - inv_hj1 * s_j1 / weights[j + 2]);
            }
            if j + 2 < k {
                let inv_hj2 = 1.0 / h[j + 2];
                b2.push(inv_hj1 * inv_hj2 / weights[j + 2]);
            }
        }

        Ok(Self {
            knots,
            y_agg,
            weights,
            h,
            qty,
            r0,
            r1,
            b0,
            b1,
            b2,
            n_orig: n,
            within_rss,
            orig_to_knot,
        })
    }

    /// Solve Reinsch system for a given $\lambda \ge 0$, returning `(g_knots, gamma_full, edf, gcv)`.
    fn solve_lambda(&self, lambda: f64) -> SoResult<(Vec<f64>, Vec<f64>, f64, f64)> {
        let m = self.knots.len();
        let k = m - 2;

        let d0: Vec<f64> = self
            .r0
            .iter()
            .zip(self.b0.iter())
            .map(|(&r, &b)| r + lambda * b)
            .collect();
        let d1: Vec<f64> = self
            .r1
            .iter()
            .zip(self.b1.iter())
            .map(|(&r, &b)| r + lambda * b)
            .collect();
        let d2: Vec<f64> = self.b2.iter().map(|&b| lambda * b).collect();

        let bands: Vec<Vec<f64>> = if k == 1 {
            vec![d0.clone()]
        } else if k == 2 {
            vec![d0.clone(), d1.clone()]
        } else {
            vec![d0.clone(), d1.clone(), d2.clone()]
        };

        let gamma_int = solve_banded_spd(&bands, &self.qty)?;
        let mut gamma_full = vec![0.0_f64; m];
        gamma_full[1..m - 1].copy_from_slice(&gamma_int);

        // g = y - lambda * W^{-1} Q gamma.
        let mut q_gamma = vec![0.0_f64; m];
        for (j, &gj) in gamma_int.iter().enumerate() {
            let inv_hj = 1.0 / self.h[j];
            let inv_hj1 = 1.0 / self.h[j + 1];
            q_gamma[j] += inv_hj * gj;
            q_gamma[j + 1] -= (inv_hj + inv_hj1) * gj;
            q_gamma[j + 2] += inv_hj1 * gj;
        }
        let g_knots: Vec<f64> = self
            .y_agg
            .iter()
            .zip(q_gamma.iter())
            .zip(self.weights.iter())
            .map(|((&yi, &qg), &wi)| yi - lambda * qg / wi)
            .collect();

        let tr_ainv_b = so_linalg::banded_spd_trace_ainv_b(
            &[d0, d1, d2][..k.min(3)],
            &[self.b0.clone(), self.b1.clone(), self.b2.clone()][..k.min(3)],
        )?;
        let edf = ((m as f64) - lambda * tr_ainv_b).clamp(2.0, m as f64);

        let mut rss = self.within_rss;
        for ((&yi, &gi), &wi) in self
            .y_agg
            .iter()
            .zip(g_knots.iter())
            .zip(self.weights.iter())
        {
            let d = yi - gi;
            rss += wi * d * d;
        }
        let nf = self.n_orig as f64;
        let denom = (1.0 - edf / nf).max(1e-12);
        let gcv = (rss / nf) / (denom * denom);
        Ok((g_knots, gamma_full, edf, gcv))
    }
}

impl SmoothingSplineFit {
    /// Evaluate the fitted natural cubic smoothing spline on arbitrary query points `x_new`
    /// with exact linear extrapolation outside `[knots[0], knots[m - 1]]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `x_new` contains non-finite values.
    pub fn predict(&self, x_new: &[f64]) -> SoResult<Vec<f64>> {
        validate_finite_slice("x_new", x_new)?;
        let m = self.knots.len();
        let h0 = self.knots[1] - self.knots[0];
        let slope_left =
            (self.knot_values[1] - self.knot_values[0]) / h0 - (h0 / 6.0) * self.second_derivs[1];
        let hm = self.knots[m - 1] - self.knots[m - 2];
        let slope_right = (self.knot_values[m - 1] - self.knot_values[m - 2]) / hm
            + (hm / 6.0) * self.second_derivs[m - 2];

        let mut out = Vec::with_capacity(x_new.len());
        for &xq in x_new {
            if xq <= self.knots[0] {
                out.push(self.knot_values[0] + slope_left * (xq - self.knots[0]));
            } else if xq >= self.knots[m - 1] {
                out.push(self.knot_values[m - 1] + slope_right * (xq - self.knots[m - 1]));
            } else {
                // Binary search interval knots[i] <= xq < knots[i + 1].
                let idx = match self.knots.binary_search_by(|v| v.total_cmp(&xq)) {
                    Ok(pos) => pos.min(m - 2),
                    Err(pos) => pos.saturating_sub(1).min(m - 2),
                };
                let hi = self.knots[idx + 1] - self.knots[idx];
                let dx_l = xq - self.knots[idx];
                let dx_r = self.knots[idx + 1] - xq;
                let linear = (dx_l * self.knot_values[idx + 1] + dx_r * self.knot_values[idx]) / hi;
                let cubic = -(dx_l * dx_r / 6.0)
                    * ((1.0 + dx_l / hi) * self.second_derivs[idx + 1]
                        + (1.0 + dx_r / hi) * self.second_derivs[idx]);
                out.push(linear + cubic);
            }
        }
        Ok(out)
    }
}

/// Reinsch $O(n)$ natural cubic smoothing spline solved via `so_linalg::solve_banded_spd`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SmoothingSpline;

impl SmoothingSpline {
    /// Fit a natural cubic smoothing spline with fixed `lambda` or automatic GCV selection (`None`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, `lambda < 0`, or fewer than 3 distinct `x` exist.
    pub fn fit(x: &[f64], y: &[f64], lambda: Option<f64>) -> SoResult<SmoothingSplineFit> {
        validate_non_empty("SmoothingSpline::fit", x)?;
        if y.len() != x.len() {
            return Err(SoError::DimensionMismatch {
                context: "SmoothingSpline::fit y".to_owned(),
                expected: x.len(),
                actual: y.len(),
            });
        }
        validate_finite_slice("x", x)?;
        validate_finite_slice("y", y)?;
        if let Some(lam) = lambda {
            validate_non_negative("lambda", lam)?;
        }

        let ws = ReinschWorkspace::build(x, y)?;
        let span = ws.knots[ws.knots.len() - 1] - ws.knots[0];
        let scale_lam = (span * span * span).max(1e-6);

        let lam_opt = match lambda {
            Some(lam) => lam,
            None => {
                // Multi-point log-lambda scan + Brent minimization of exact O(n) GCV.
                let lo = (1e-10 * scale_lam).ln();
                let hi = (1e4 * scale_lam).ln();
                let n_grid = 40usize;
                let mut best_k = 0usize;
                let mut best_gcv = f64::INFINITY;
                for k in 0..n_grid {
                    let ll = lo + (hi - lo) * (k as f64) / ((n_grid - 1) as f64);
                    if let Ok((_, _, _, gcv)) = ws.solve_lambda(ll.exp())
                        && gcv < best_gcv
                    {
                        best_gcv = gcv;
                        best_k = k;
                    }
                }
                let a = if best_k == 0 {
                    lo
                } else {
                    lo + (hi - lo) * ((best_k - 1) as f64) / ((n_grid - 1) as f64)
                };
                let b = if best_k + 1 < n_grid {
                    lo + (hi - lo) * ((best_k + 1) as f64) / ((n_grid - 1) as f64)
                } else {
                    hi
                };
                let (ll_star, _) = brent_min(
                    |ll| {
                        ws.solve_lambda(ll.exp())
                            .map_or(f64::INFINITY, |(_, _, _, g)| g)
                    },
                    a,
                    b,
                    1e-6,
                    80,
                )?;
                ll_star.exp()
            }
        };

        let (knot_values, second_derivs, effective_df, gcv) = ws.solve_lambda(lam_opt)?;
        let fitted: Vec<f64> = ws
            .orig_to_knot
            .iter()
            .map(|&k_idx| knot_values[k_idx])
            .collect();

        Ok(SmoothingSplineFit {
            knots: ws.knots,
            knot_values,
            second_derivs,
            lambda: lam_opt,
            effective_df,
            gcv,
            fitted,
        })
    }
}

#[cfg(test)]
mod lowess_opt_tests {
    use super::*;

    #[test]
    fn lowess_single_pass_matches_two_pass_and_handles_offset_and_outlier() -> SoResult<()> {
        let n = 256_usize;
        let xs: Vec<f64> = (0..n).map(|i| (i as f64) * 0.05).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| (0.8 * x).sin() + 0.15 * (2.3 * x).cos())
            .collect();
        let rob_w = vec![1.0_f64; n];

        let span = (((0.25 * (n as f64) + 1e-10).floor() as usize).max(2)).min(n);
        let mut windows = Vec::with_capacity(n);
        let mut left = 0usize;
        let mut right = span - 1;
        for (i, &xi) in xs.iter().enumerate() {
            while right + 1 < n && (xs[right + 1] - xi) < (xi - xs[left]) {
                left += 1;
                right += 1;
            }
            let h = (xi - xs[left]).max(xs[right] - xi);
            windows.push(LocalWindow {
                left,
                right,
                center: i,
                x0: xi,
                h,
                inv_h: 1.0 / h,
            });
        }

        // Single-pass vs exact 2-pass parity (<= 1e-14).
        for &win in &windows {
            let fast = local_linear_eval_simd(&xs, &ys, &rob_w, win);
            let ref2 =
                local_linear_eval_two_pass(&xs, &ys, &rob_w, win.left, win.right, win.x0, win.h);
            assert!(
                (fast - ref2).abs() <= 1e-14,
                "single-pass {fast} vs 2-pass {ref2} at center {}",
                win.center
            );
        }

        // 1e12 + sin(x) large-offset response invariance: an f64 near 1e12 has
        // ULP(1e12) = 2^-13 鈮?1.22e-4, so fitted values must match within 2 ULP(1e12)
        // (whereas unanchored normal equations would lose all precision).
        let shift = 1.0e12_f64;
        let y_shift: Vec<f64> = ys.iter().map(|&v| shift + v).collect();
        let fit_base = lowess(&xs, &ys, 0.25, 3, 1)?;
        let fit_shift = lowess(&xs, &y_shift, 0.25, 3, 1)?;
        for (&a, &b) in fit_base.fitted.iter().zip(fit_shift.fitted.iter()) {
            assert!(
                ((b - shift) - a).abs() <= 2.5e-4,
                "offset drift: base={a}, shifted={}",
                b - shift
            );
        }
        // Verify anchored single-pass on y_shift matches unshifted single-pass + shift
        // within 2 ULP(1e12) (whereas unanchored sum(w * y) accumulates ~64*ULP drift).
        for &win in &windows {
            let base_pt = local_linear_eval_simd(&xs, &ys, &rob_w, win);
            let shifted_pt = local_linear_eval_simd(&xs, &y_shift, &rob_w, win);
            assert!(
                ((shifted_pt - shift) - base_pt).abs() <= 2.5e-4,
                "shifted single-pass {} vs base {base_pt} at center {}",
                shifted_pt - shift,
                win.center
            );
        }

        // Gross 1e12 outlier at window center on iters = 0 and iters = 3.
        let mut y_out = ys.clone();
        y_out[n / 2] = 1.0e12;
        for iters in [0_usize, 3_usize] {
            let fit_out = lowess(&xs, &y_out, 0.25, iters, 1)?;
            assert!(fit_out.fitted.iter().all(|v| v.is_finite()));
            if iters == 3 {
                assert!(fit_out.robustness_weights[n / 2] == 0.0);
                assert!((fit_out.fitted[n / 2] - fit_base.fitted[n / 2]).abs() < 0.05);
            }
        }
        Ok(())
    }

    #[test]
    fn lowess_parallel_and_sequential_passes_are_bit_identical() -> SoResult<()> {
        let n = 512_usize;
        let xs: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64) * 10.0).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| (1.3 * x).sin() + 0.2 * (3.1 * x).cos() - 0.05 * x)
            .collect();
        let rob_w = vec![1.0_f64; n];

        let span = (((0.25 * (n as f64) + 1e-10).floor() as usize).max(2)).min(n);
        let mut windows = Vec::with_capacity(n);
        let mut left = 0usize;
        let mut right = span - 1;
        for (i, &xi) in xs.iter().enumerate() {
            while right + 1 < n && (xs[right + 1] - xi) < (xi - xs[left]) {
                left += 1;
                right += 1;
            }
            let h = (xi - xs[left]).max(xs[right] - xi);
            windows.push(LocalWindow {
                left,
                right,
                center: i,
                x0: xi,
                h,
                inv_h: 1.0 / h,
            });
        }

        let mut out_seq = vec![0.0_f64; n];
        let mut out_par = vec![0.0_f64; n];
        lowess_eval_pass(&xs, &ys, &rob_w, &windows, &mut out_seq, 1, false);
        lowess_eval_pass(&xs, &ys, &rob_w, &windows, &mut out_par, 1, true);
        for (i, (&s, &p)) in out_seq.iter().zip(out_par.iter()).enumerate() {
            assert_eq!(s.to_bits(), p.to_bits(), "bit mismatch at index {i}");
        }

        let full = lowess(&xs, &ys, 0.25, 0, 1)?;
        for (i, (&f, &s)) in full.fitted.iter().zip(out_seq.iter()).enumerate() {
            assert_eq!(f.to_bits(), s.to_bits(), "lowess bit mismatch at index {i}");
        }
        Ok(())
    }
}
