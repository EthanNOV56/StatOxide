//! Nonparametric & semi-parametric regression: Cleveland (1979) LOWESS, Nadaraya–Watson &
//! Local Linear kernel regression with LOO-CV bandwidth selection, Reinsch $O(n)$ cubic
//! smoothing splines with exact Takahashi GCV trace, and Eilers–Marx P-spline GAMs via PIRLS.

use std::cell::RefCell;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, validate_finite_slice, validate_non_empty, validate_non_negative,
    validate_positive,
};
use so_formula::BSplineBasis;
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, Par, ProductWorkspace, SvdSolver, SymEigSolver,
    accurate_mean_and_residuals, col_ref_from_slice, exact_pow2_scale, get_global_parallelism,
    inf_norm, l2_norm, map_error, mat_mul, mat_vec_mul, mat_vec_mul_into, mat_vec_update,
    solve_banded_spd, solve_lower_in_place, solve_lower_transpose_in_place, two_sum, with_simd,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, WolfeConfig, brent_min,
    minimize_lbfgs_b,
};

use crate::glm::{GlmFamily, GlmLink};
use crate::utils::{median_in_place_unchecked, norm_pdf, quad_form, symmetrize};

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
    /// Nadaraya–Watson local constant estimator.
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

/// 1D Kernel Regression estimator (Nadaraya–Watson & Local Linear) with exact LOO-CV bandwidth selection.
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

// ============================================================================
// 4. P-Spline Generalized Additive Model (GAM) via PIRLS + GCV
// ============================================================================

/// Configuration for [`GamModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamConfig {
    /// Number of B-spline basis functions per smooth term (default `10`, must be `>= degree + 2`).
    pub n_basis: usize,
    /// B-spline polynomial degree (default `3` for cubic P-splines).
    pub degree: usize,
    /// Optional explicit link function (`None` selects the family's canonical/default link).
    pub link: Option<GlmLink>,
    /// Optional explicit per-smooth roughness penalties $\lambda_s \ge 0$ (`None` selects automatically via GCV).
    pub lambdas: Option<Vec<f64>>,
    /// Maximum PIRLS iterations (default `100`).
    pub max_iter: usize,
    /// PIRLS convergence tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for GamConfig {
    fn default() -> Self {
        Self {
            n_basis: 10,
            degree: 3,
            link: None,
            lambdas: None,
            max_iter: 100,
            tol: 1e-8,
        }
    }
}

/// Fitted P-spline Generalized Additive Model (Eilers & Marx 1996).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamFit {
    /// Active GLM family.
    pub family: GlmFamily,
    /// Active link function.
    pub link: GlmLink,
    /// Global intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Estimated B-spline basis coefficients per smooth term.
    pub smooth_coefs: Vec<Vec<f64>>,
    /// Fitted stateful [`BSplineBasis`] per smooth term for out-of-sample prediction.
    pub bases: Vec<BSplineBasis>,
    /// Training column means subtracted from each basis for sum-to-zero identifiability.
    pub basis_col_means: Vec<Vec<f64>>,
    /// Selected (or user-provided) smoothing penalties $\lambda_s$.
    pub lambdas: Vec<f64>,
    /// Total effective degrees of freedom $\operatorname{tr}(H)$.
    pub edf_total: f64,
    /// Effective degrees of freedom per smooth term.
    pub edf_per_smooth: Vec<f64>,
    /// In-sample fitted mean responses $\hat{\mu}$.
    pub fitted: Vec<f64>,
    /// In-sample linear predictor $\hat{\eta}$.
    pub eta: Vec<f64>,
    /// Residual model deviance $D(y, \hat{\mu})$.
    pub deviance: f64,
    /// GCV score at selected smoothing parameters.
    pub gcv: f64,
    /// Whether PIRLS converged cleanly.
    pub converged: bool,
    /// PIRLS iterations executed.
    pub iterations: usize,
}

impl GamFit {
    /// Predict expected response $\hat{\mu}_{\text{new}} = g^{-1}(\hat{\beta}_0 + \sum_s \hat{f}_s(x_{\text{new}}^{(s)}))$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if smooth counts/lengths mismatch or inputs contain non-finite values.
    pub fn predict(&self, x_new_smooths: &[&[f64]]) -> SoResult<Vec<f64>> {
        let s_count = self.bases.len();
        if x_new_smooths.len() != s_count {
            return Err(SoError::DimensionMismatch {
                context: "GamFit::predict smooth term count".to_owned(),
                expected: s_count,
                actual: x_new_smooths.len(),
            });
        }
        let n = x_new_smooths.first().map_or(0, |s| s.len());
        let mut eta = vec![self.intercept; n];
        for (s_idx, &xs) in x_new_smooths.iter().enumerate() {
            if xs.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("GamFit::predict smooth[{s_idx}] length"),
                    expected: n,
                    actual: xs.len(),
                });
            }
            let mut b_mat = self.bases[s_idx].eval(xs)?;
            let means = &self.basis_col_means[s_idx];
            let coefs = &self.smooth_coefs[s_idx];
            let k = coefs.len();
            for (j, &mj) in means.iter().enumerate().take(k) {
                for i in 0..n {
                    b_mat[(i, j)] -= mj;
                }
            }
            mat_vec_update(1.0, &mut eta, 1.0, b_mat.as_ref(), coefs)?;
        }
        Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect())
    }
}

/// Construct the exact orthonormal $k \times (k - 1)$ Householder nullspace basis $Z$
/// satisfying `col_means^T Z = 0` (Wood / `mgcv` sum-to-zero smooth identifiability constraint).
///
/// Projecting each smooth block $B_s \mapsto B_s Z_s$ and penalty $S_s \mapsto Z_s^\top S_s Z_s$
/// removes the constant vector $\mathbf{1}_k$ from the smooth basis span without ridge drift.
fn sum_to_zero_nullspace(col_means: &[f64]) -> Mat<f64> {
    let k = col_means.len();
    let km1 = k.saturating_sub(1);
    let norm = so_linalg::l2_norm(col_means);
    if norm <= 1e-15 || km1 == 0 {
        return Mat::from_fn(k, km1, |i, j| if i == j + 1 { 1.0 } else { 0.0 });
    }
    let mut v = col_means.to_vec();
    let (_, beta) = so_linalg::householder_reflector(&mut v);
    Mat::from_fn(k, km1, |i, j| {
        let col = j + 1;
        let delta = if i == col { 1.0 } else { 0.0 };
        delta - beta * v[i] * v[col]
    })
}

/// Build the $k \times k$ 2nd-order difference roughness penalty $P = D_2^\top D_2$.
fn second_diff_penalty(k: usize) -> Mat<f64> {
    let mut p_mat = Mat::<f64>::zeros(k, k);
    if k < 3 {
        return p_mat;
    }
    for row in 0..(k - 2) {
        let coeffs = [(row, 1.0_f64), (row + 1, -2.0_f64), (row + 2, 1.0_f64)];
        for &(i, ci) in &coeffs {
            for &(j, cj) in &coeffs {
                p_mat[(i, j)] += ci * cj;
            }
        }
    }
    p_mat
}

struct PirlsSolution {
    beta: Vec<f64>,
    eta: Vec<f64>,
    mu: Vec<f64>,
    deviance: f64,
    edf_total: f64,
    edf_per_smooth: Vec<f64>,
    gcv: f64,
    converged: bool,
    iterations: usize,
}

struct GamPirlsProblem<'a> {
    design: MatRef<'a, f64>,
    y: &'a [f64],
    penalties: &'a [Mat<f64>],
    offsets: &'a [usize],
    family: GlmFamily,
    link: GlmLink,
    max_iter: usize,
    tol: f64,
}

/// Reusable workspace for [`solve_gam_pirls`] eliminating per-iteration heap allocations.
struct PirlsScratch {
    p_tot_mat: Mat<f64>,
    w_vec: Vec<f64>,
    wz_vec: Vec<f64>,
    xtwx: Mat<f64>,
    h_mat: Mat<f64>,
    xtwz: Vec<f64>,
    beta_cand: Vec<f64>,
    d_beta: Vec<f64>,
    d_eta: Vec<f64>,
    b_try: Vec<f64>,
    eta_try: Vec<f64>,
    prod_ws: ProductWorkspace,
}

impl PirlsScratch {
    fn new(n: usize, p_tot: usize) -> Self {
        Self {
            p_tot_mat: Mat::<f64>::zeros(p_tot, p_tot),
            w_vec: vec![0.0_f64; n],
            wz_vec: vec![0.0_f64; n],
            xtwx: Mat::<f64>::zeros(p_tot, p_tot),
            h_mat: Mat::<f64>::zeros(p_tot, p_tot),
            xtwz: vec![0.0_f64; p_tot],
            beta_cand: vec![0.0_f64; p_tot],
            d_beta: vec![0.0_f64; p_tot],
            d_eta: vec![0.0_f64; n],
            b_try: vec![0.0_f64; p_tot],
            eta_try: vec![0.0_f64; n],
            prod_ws: ProductWorkspace::default(),
        }
    }
}

/// Plain Euclidean inner product over slices of equal length (no `f64::mul_add`).
#[inline]
fn plain_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc += ai * bi;
    }
    acc
}

/// Plain Frobenius inner product $\operatorname{tr}(A^\top B) = \sum_{i,j} A_{ij} B_{ij}$
/// over column-major matrices of equal shape (no `f64::mul_add`).
#[inline]
fn plain_frobenius_inner(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    if let (Some(sa), Some(sb)) = (a.try_as_col_major_slice(), b.try_as_col_major_slice()) {
        return plain_dot(sa, sb);
    }
    let mut acc = 0.0_f64;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            acc += a[(i, j)] * b[(i, j)];
        }
    }
    acc
}

/// Check whether a Cholesky factor is well-conditioned enough for direct inversion without
/// rank-deficient pivot blow-up ($\min_j L_{jj} > 10^{-7} \max_j L_{jj}$).
#[inline]
fn cholesky_diag_healthy(chol: &CholeskySolver) -> bool {
    let l = chol.lower_factor();
    let p = l.nrows();
    let mut l_min = f64::INFINITY;
    let mut l_max = 0.0_f64;
    for j in 0..p {
        let d = l[(j, j)];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        l_min = l_min.min(d);
        l_max = l_max.max(d);
    }
    l_max > 0.0 && l_min > 1e-7 * l_max
}

/// Factor symmetric PSD matrix `h` using sequential Cholesky when well-conditioned,
/// falling back to symmetric PSD pseudoinverse (`SymEigSolver::psd_pinv_with_rank(1e-12)`)
/// on rank-deficient or near-singular systems.
fn solve_and_invert_psd(
    h: MatRef<'_, f64>,
    rhs: &[f64],
    sol_out: &mut [f64],
) -> SoResult<(Option<CholeskySolver>, Mat<f64>)> {
    if let Ok(chol) = CholeskySolver::factor_with_par(h, Par::Seq)
        && cholesky_diag_healthy(&chol)
    {
        let l = chol.lower_factor();
        sol_out.copy_from_slice(rhs);
        if solve_lower_in_place(l, sol_out).is_ok()
            && solve_lower_transpose_in_place(l, sol_out).is_ok()
            && sol_out.iter().all(|v| v.is_finite())
            && let Ok(h_inv) = chol.inverse()
            && h_inv
                .try_as_col_major_slice()
                .is_none_or(|s| s.iter().all(|v| v.is_finite()))
        {
            return Ok((Some(chol), h_inv));
        }
    }
    let eig = SymEigSolver::factor_with_par(h, Par::Seq)?;
    let (h_inv, _) = eig.psd_pinv_with_rank(1e-12)?;
    mat_vec_mul_into(h_inv.as_ref(), rhs, sol_out)?;
    Ok((None, h_inv))
}

/// Reusable scratch buffers for [`WoodCompressedGam`] ($O(S p^2)$ per evaluation).
struct WoodGcvScratch {
    h: Mat<f64>,
    gamma: Vec<f64>,
    res_f: Vec<f64>,
    sigma_res: Vec<f64>,
    w: Vec<f64>,
    h_inv_sigma: Mat<f64>,
    m_mat: Mat<f64>,
    s_gamma: Vec<f64>,
    lambdas: Vec<f64>,
    prod_ws: ProductWorkspace,
}

impl WoodGcvScratch {
    fn new(p: usize, s_count: usize) -> Self {
        Self {
            h: Mat::<f64>::zeros(p, p),
            gamma: vec![0.0_f64; p],
            res_f: vec![0.0_f64; p],
            sigma_res: vec![0.0_f64; p],
            w: vec![0.0_f64; p],
            h_inv_sigma: Mat::<f64>::zeros(p, p),
            m_mat: Mat::<f64>::zeros(p, p),
            s_gamma: vec![0.0_f64; p],
            lambdas: vec![0.0_f64; s_count],
            prod_ws: ProductWorkspace::default(),
        }
    }
}

/// Exact Wood (2004/2017) thin-SVD compressed Gaussian / working-PIRLS GAM representation.
///
/// Compresses an $N \times p$ ($N \ge p$) weighted or unweighted design matrix $X = U \Sigma V^\top$
/// once in $O(N p^2)$, reducing every GCV evaluation and exact analytic $\nabla_{\ln \lambda} V_{\text{GCV}}$
/// evaluation to $O(S p^2 + p^3)$ independent of $N$.
struct WoodCompressedGam {
    n: usize,
    p: usize,
    s_count: usize,
    u: Mat<f64>,
    v: Mat<f64>,
    sigma: Vec<f64>,
    sigma_sq: Vec<f64>,
    f: Vec<f64>,
    sigma_f: Vec<f64>,
    r_perp_sq: f64,
    s_tildes: Vec<Mat<f64>>,
    y_mean_hi: f64,
    y_mean_lo: f64,
    s_y: f64,
    scratch: RefCell<WoodGcvScratch>,
}

impl WoodCompressedGam {
    fn build(
        design: MatRef<'_, f64>,
        y: &[f64],
        penalties: &[Mat<f64>],
        offsets: &[usize],
        center_y: bool,
    ) -> SoResult<Self> {
        let n = design.nrows();
        let p = design.ncols();
        let s_count = penalties.len();

        let (y_mean_hi, y_mean_lo, y_c_vec) = if center_y {
            let parts = accurate_mean_and_residuals(y)?;
            (parts.mean, parts.mean_lo, parts.residuals)
        } else {
            (0.0, 0.0, y.to_vec())
        };

        let y_c_max = inf_norm(&y_c_vec);
        let s_y = if y_c_max > 0.0 && !(1e-100..=1e100).contains(&y_c_max) {
            exact_pow2_scale(y_c_max)
        } else {
            1.0
        };
        let y_tilde: Vec<f64> = if s_y == 1.0 {
            y_c_vec
        } else {
            y_c_vec.iter().map(|&yi| yi / s_y).collect()
        };

        let svd = SvdSolver::factor_thin(design)?;
        let u_ref = svd.u();
        let v_ref = svd.v();
        let raw_sigma = svd.singular_values();
        let sigma_max = raw_sigma.first().copied().unwrap_or(0.0);
        let thresh = (n.max(p) as f64) * f64::EPSILON * sigma_max;

        let mut sigma = vec![0.0_f64; p];
        let mut sigma_sq = vec![0.0_f64; p];
        for (j, &sj) in raw_sigma.iter().enumerate().take(p) {
            if sigma_max > 0.0 && sj > thresh {
                sigma[j] = sj;
                sigma_sq[j] = sj * sj;
            }
        }

        let f = mat_vec_mul(u_ref.transpose(), &y_tilde)?;
        // Explicit orthogonal residual y_perp = y_tilde - U f avoids catastrophic
        // cancellation in ||y_tilde||^2 - ||f||^2 when R^2 -> 1.
        let mut y_perp = y_tilde;
        mat_vec_update(1.0, &mut y_perp, -1.0, u_ref, &f)?;
        let r_perp_norm = l2_norm(&y_perp);
        let r_perp_sq = r_perp_norm * r_perp_norm;

        let sigma_f: Vec<f64> = sigma
            .iter()
            .zip(f.iter())
            .map(|(&sj, &fj)| sj * fj)
            .collect();

        // Rotate each block-diagonal penalty once: S_tilde_s = sym(V_s^T S_s V_s).
        let mut s_tildes = Vec::with_capacity(s_count);
        for (p_s, &off) in penalties.iter().zip(offsets.iter()) {
            let k_s = p_s.nrows();
            let v_s = v_ref.subrows(off, k_s).map_err(map_error)?;
            let sv = mat_mul(p_s.as_ref(), v_s)?;
            let mut s_tilde = mat_mul(v_s.transpose(), sv.as_ref())?;
            symmetrize(&mut s_tilde)?;
            s_tildes.push(s_tilde);
        }

        Ok(Self {
            n,
            p,
            s_count,
            u: u_ref.to_owned_mat(),
            v: v_ref.to_owned_mat(),
            sigma,
            sigma_sq,
            f,
            sigma_f,
            r_perp_sq,
            s_tildes,
            y_mean_hi,
            y_mean_lo,
            s_y,
            scratch: RefCell::new(WoodGcvScratch::new(p, s_count)),
        })
    }

    /// Assemble $H(\lambda) = \Sigma^2 + \sum_s \lambda_s \tilde{S}_s$ into `h`.
    fn assemble_h(&self, lambdas: &[f64], h: &mut Mat<f64>) {
        let p = self.p;
        if let Some(h_slice) = h.try_as_col_major_slice_mut() {
            h_slice.fill(0.0);
            for j in 0..p {
                h_slice[j * p + j] = self.sigma_sq[j];
            }
            for (s_tilde, &lam) in self.s_tildes.iter().zip(lambdas.iter()) {
                if lam != 0.0
                    && let Some(s_slice) = s_tilde.try_as_col_major_slice()
                {
                    for (dst, &sv) in h_slice.iter_mut().zip(s_slice.iter()) {
                        *dst += lam * sv;
                    }
                }
            }
        } else {
            for j in 0..p {
                for i in 0..p {
                    h[(i, j)] = if i == j { self.sigma_sq[j] } else { 0.0 };
                }
            }
            for (s_tilde, &lam) in self.s_tildes.iter().zip(lambdas.iter()) {
                if lam != 0.0 {
                    for j in 0..p {
                        for i in 0..p {
                            h[(i, j)] += lam * s_tilde[(i, j)];
                        }
                    }
                }
            }
        }
    }

    /// Evaluate scaled GCV $V_{\text{GCV}}(\boldsymbol{\rho})$ and optionally its exact analytic
    /// gradient $\nabla_{\boldsymbol{\rho}} V_{\text{GCV}}(\boldsymbol{\rho})$ in $O(S p^2 + p^3)$.
    fn eval_rho(&self, rho: &[f64], grad_out: Option<&mut [f64]>) -> SoResult<f64> {
        let mut sc = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("WoodCompressedGam scratch re-entrancy error".to_owned())
        })?;
        let p = self.p;
        let nf = self.n as f64;
        for (dst, &r) in sc.lambdas.iter_mut().zip(rho.iter()) {
            *dst = r.exp();
        }
        let WoodGcvScratch {
            h,
            gamma,
            res_f,
            sigma_res,
            w,
            h_inv_sigma,
            m_mat,
            s_gamma,
            lambdas,
            prod_ws,
        } = &mut *sc;

        self.assemble_h(lambdas, h);
        let (chol_opt, h_inv) = solve_and_invert_psd(h.as_ref(), &self.sigma_f, gamma)?;

        let mut d_res_sq = 0.0_f64;
        let mut tau = 0.0_f64;
        for j in 0..p {
            let rf = self.f[j] - self.sigma[j] * gamma[j];
            res_f[j] = rf;
            d_res_sq += rf * rf;
            tau += self.sigma_sq[j] * h_inv[(j, j)];
        }
        let d_val = self.r_perp_sq + d_res_sq;
        let delta_raw = nf - tau;
        let delta = delta_raw.max(1e-6);
        let inv_delta = 1.0 / delta;
        let outer_scale = nf * inv_delta * inv_delta;
        let gcv = d_val * outer_scale;
        if !gcv.is_finite() {
            return Err(SoError::NumericalInstability(
                "WoodCompressedGam::eval_rho produced non-finite GCV".to_owned(),
            ));
        }

        if let Some(grad) = grad_out {
            for ((dst, &sj), &rf) in sigma_res
                .iter_mut()
                .zip(self.sigma.iter())
                .zip(res_f.iter())
            {
                *dst = sj * rf;
            }
            if let Some(ref chol) = chol_opt {
                let l = chol.lower_factor();
                w.copy_from_slice(sigma_res);
                solve_lower_in_place(l, w)?;
                solve_lower_transpose_in_place(l, w)?;
            } else {
                mat_vec_mul_into(h_inv.as_ref(), sigma_res, w)?;
            }

            // Form A = H^{-1} Sigma and M = A A^T = H^{-1} Sigma^2 H^{-1}.
            for j in 0..p {
                let sj = self.sigma[j];
                for i in 0..p {
                    h_inv_sigma[(i, j)] = h_inv[(i, j)] * sj;
                }
            }
            prod_ws.mul_into(
                0.0,
                m_mat.as_mut(),
                1.0,
                h_inv_sigma.as_ref(),
                h_inv_sigma.as_ref().transpose(),
            )?;

            let dtau_mult = if delta_raw > 1e-6 {
                2.0 * d_val * inv_delta
            } else {
                0.0
            };

            for (s_idx, s_tilde) in self.s_tildes.iter().enumerate() {
                let lam = lambdas[s_idx];
                mat_vec_mul_into(s_tilde.as_ref(), gamma, s_gamma)?;
                let d_d = 2.0 * lam * plain_dot(w, s_gamma);
                let tr_sm = plain_frobenius_inner(s_tilde.as_ref(), m_mat.as_ref());
                let d_tau = -lam * tr_sm;
                grad[s_idx] = outer_scale * (d_d + dtau_mult * d_tau);
            }
        }

        Ok(gcv)
    }

    /// Jointly optimize $\boldsymbol{\rho} = \ln \boldsymbol{\lambda} \in [-12, 16]^S$ via
    /// 9-point isotropic warm-start scan + exact analytic-gradient L-BFGS-B.
    fn optimize_gcv(&self, warm_rho: Option<&[f64]>) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let s_count = self.s_count;
        let scan_lo = -8.0_f64;
        let scan_hi = 10.0_f64;
        let n_scan = 9usize;

        let mut best_rho = vec![0.0_f64; s_count];
        let mut best_gcv = f64::INFINITY;
        let mut trial = vec![0.0_f64; s_count];

        if let Some(wr) = warm_rho {
            for (dst, &v) in trial.iter_mut().zip(wr.iter()) {
                *dst = v.clamp(-12.0, 16.0);
            }
            if let Ok(val) = self.eval_rho(&trial, None)
                && val.is_finite()
            {
                best_gcv = val;
                best_rho.copy_from_slice(&trial);
            }
        }

        for k in 0..n_scan {
            let r_val = scan_lo + (scan_hi - scan_lo) * (k as f64) / ((n_scan - 1) as f64);
            trial.fill(r_val);
            if let Ok(val) = self.eval_rho(&trial, None)
                && val.is_finite()
                && (val < best_gcv || (val == 0.0 && best_gcv == 0.0 && r_val > best_rho[0]))
            {
                best_gcv = val;
                best_rho.copy_from_slice(&trial);
            }
        }

        if !best_gcv.is_finite() || best_gcv <= 0.0 {
            let lams = best_rho.iter().map(|&r| r.exp()).collect();
            return Ok((best_rho, lams));
        }

        // Normalize objective by 1 / best_gcv so grad_tol = 1e-7 is scale-invariant across
        // arbitrary signal/noise ratios and y scales.
        let obj = ScaledWoodGcvObj {
            wood: self,
            inv_scale: 1.0 / best_gcv,
        };
        let bounds = Bounds::uniform(s_count, Some(-12.0), Some(16.0))?;
        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 80,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-10,
            },
            memory: 8,
            wolfe: WolfeConfig::default(),
        };

        if let Ok(res) = minimize_lbfgs_b(&obj, &best_rho, &bounds, &lbfgs_cfg)
            && res.x.len() == s_count
            && let Ok(val) = self.eval_rho(&res.x, None)
            && val.is_finite()
            && val <= best_gcv
        {
            best_rho = res.x;
        }

        let lams = best_rho.iter().map(|&r| r.exp()).collect();
        Ok((best_rho, lams))
    }

    /// Solve for coefficients $\hat{\beta} = s_y V \gamma$ (plus uncentered intercept if centered)
    /// at arbitrary non-negative `lambdas`.
    fn solve_beta_only(&self, lambdas: &[f64]) -> SoResult<Vec<f64>> {
        let mut sc = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("WoodCompressedGam scratch re-entrancy error".to_owned())
        })?;
        let WoodGcvScratch { h, gamma, .. } = &mut *sc;
        self.assemble_h(lambdas, h);
        let _ = solve_and_invert_psd(h.as_ref(), &self.sigma_f, gamma)?;
        let mut beta = mat_vec_mul(self.v.as_ref(), gamma)?;
        if self.s_y != 1.0 {
            for b in &mut beta {
                *b *= self.s_y;
            }
        }
        if self.y_mean_hi != 0.0 || self.y_mean_lo != 0.0 {
            let (b0_hi, b0_lo) = two_sum(self.y_mean_hi, beta[0]);
            beta[0] = b0_hi + (b0_lo + self.y_mean_lo);
        }
        Ok(beta)
    }

    /// Recover full [`PirlsSolution`] for Gaussian + Identity at `lambdas` without re-factoring $X$.
    fn recover_gaussian_solution(
        &self,
        lambdas: &[f64],
        penalties: &[Mat<f64>],
        offsets: &[usize],
    ) -> SoResult<PirlsSolution> {
        let p = self.p;
        let nf = self.n as f64;
        let mut sc = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("WoodCompressedGam scratch re-entrancy error".to_owned())
        })?;
        let WoodGcvScratch { h, gamma, .. } = &mut *sc;

        self.assemble_h(lambdas, h);
        let (_, h_inv) = solve_and_invert_psd(h.as_ref(), &self.sigma_f, gamma)?;

        // Scaled residual deviance D = r_perp^2 + ||f - Sigma gamma||^2 and trace tau.
        let mut d_res_sq = 0.0_f64;
        let mut tau = 0.0_f64;
        for j in 0..p {
            let rf = self.f[j] - self.sigma[j] * gamma[j];
            d_res_sq += rf * rf;
            tau += self.sigma_sq[j] * h_inv[(j, j)];
        }
        let d_tilde = self.r_perp_sq + d_res_sq;

        // Recover coefficients beta = s_y V gamma, restoring two-part y_mean into beta[0].
        let mut beta = mat_vec_mul(self.v.as_ref(), gamma)?;
        if self.s_y != 1.0 {
            for b in &mut beta {
                *b *= self.s_y;
            }
        }
        let (b0_hi, b0_lo) = two_sum(self.y_mean_hi, beta[0]);
        beta[0] = b0_hi + (b0_lo + self.y_mean_lo);

        // Recover fitted values eta = mu = y_mean + s_y * U (Sigma gamma) without +1e7 cancellation.
        let sigma_gamma: Vec<f64> = self
            .sigma
            .iter()
            .zip(gamma.iter())
            .map(|(&sj, &gj)| sj * gj)
            .collect();
        let mut eta = mat_vec_mul(self.u.as_ref(), &sigma_gamma)?;
        for slot in &mut eta {
            *slot = (*slot * self.s_y + self.y_mean_lo) + self.y_mean_hi;
        }
        let mu = eta.clone();

        // Recover per-smooth EDF from diag(V H^{-1} Sigma^2 V^T).
        let mut h_inv_s2 = Mat::<f64>::zeros(p, p);
        for b in 0..p {
            let s2 = self.sigma_sq[b];
            for a in 0..p {
                h_inv_s2[(a, b)] = h_inv[(a, b)] * s2;
            }
        }
        let v_h_inv_s2 = mat_mul(self.v.as_ref(), h_inv_s2.as_ref())?;
        let mut diag_hat = vec![0.0_f64; p];
        for (j, slot) in diag_hat.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for c in 0..p {
                acc += v_h_inv_s2[(j, c)] * self.v[(j, c)];
            }
            *slot = acc;
        }

        let edf_total = tau.clamp(1.0, nf - 1e-6);
        let mut edf_per_smooth = Vec::with_capacity(penalties.len());
        for (p_s, &off) in penalties.iter().zip(offsets.iter()) {
            let k = p_s.nrows();
            let edf_s = diag_hat[off..off + k]
                .iter()
                .sum::<f64>()
                .clamp(0.0, k as f64);
            edf_per_smooth.push(edf_s);
        }

        let deviance = (d_tilde * self.s_y) * self.s_y;
        let denom = (nf - edf_total).max(1e-6);
        let gcv = deviance * ((nf / denom) / denom);

        Ok(PirlsSolution {
            beta,
            eta,
            mu,
            deviance,
            edf_total,
            edf_per_smooth,
            gcv,
            converged: true,
            iterations: 1,
        })
    }
}

struct ScaledWoodGcvObj<'a> {
    wood: &'a WoodCompressedGam,
    inv_scale: f64,
}

impl ScalarObjective for ScaledWoodGcvObj<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        Ok(self.wood.eval_rho(x, None)? * self.inv_scale)
    }
}

impl DiffObjective for ScaledWoodGcvObj<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let v = self.wood.eval_rho(x, Some(grad))?;
        for g in grad.iter_mut() {
            *g *= self.inv_scale;
        }
        Ok(v * self.inv_scale)
    }
}

fn fill_block_penalty(
    penalties: &[Mat<f64>],
    offsets: &[usize],
    lambdas: &[f64],
    p_tot_mat: &mut Mat<f64>,
) {
    if let Some(slice) = p_tot_mat.try_as_col_major_slice_mut() {
        slice.fill(0.0);
    } else {
        for j in 0..p_tot_mat.ncols() {
            for i in 0..p_tot_mat.nrows() {
                p_tot_mat[(i, j)] = 0.0;
            }
        }
    }
    for (s_idx, (p_s, &off)) in penalties.iter().zip(offsets.iter()).enumerate() {
        let k = p_s.nrows();
        let lam = lambdas[s_idx];
        if lam == 0.0 {
            continue;
        }
        for j in 0..k {
            for i in 0..k {
                p_tot_mat[(off + i, off + j)] += lam * p_s[(i, j)];
            }
        }
    }
}

fn solve_gam_pirls(
    prob: &GamPirlsProblem<'_>,
    lambdas: &[f64],
    beta_init: Option<&[f64]>,
    scratch: &mut PirlsScratch,
) -> SoResult<PirlsSolution> {
    let design = prob.design;
    let y = prob.y;
    let penalties = prob.penalties;
    let offsets = prob.offsets;
    let family = prob.family;
    let link = prob.link;
    let max_iter = prob.max_iter;
    let tol = prob.tol;
    let n = design.nrows();
    let p_tot = design.ncols();
    let nf = n as f64;

    fill_block_penalty(penalties, offsets, lambdas, &mut scratch.p_tot_mat);

    // Initialize beta from warm start if valid, otherwise constant mean intercept.
    let mut beta = if let Some(b0) = beta_init
        && b0.len() == p_tot
        && b0.iter().all(|v| v.is_finite())
    {
        b0.to_vec()
    } else {
        let mu0_vec = family.initial_mu(y);
        let mu0_mean = mu0_vec.iter().sum::<f64>() / nf;
        let mut b = vec![0.0_f64; p_tot];
        b[0] = link.link(mu0_mean);
        b
    };
    let mut eta = mat_vec_mul(design, &beta)?;
    if !eta.iter().all(|&e| link.is_valid_eta_for(family, e)) {
        let mu0_vec = family.initial_mu(y);
        let mu0_mean = mu0_vec.iter().sum::<f64>() / nf;
        beta.fill(0.0);
        beta[0] = link.link(mu0_mean);
        mat_vec_mul_into(design, &beta, &mut eta)?;
    }

    let eval_pen_dev = |eta_v: &[f64], b_v: &[f64], p_mat: MatRef<'_, f64>| -> SoResult<f64> {
        let mut dev = 0.0_f64;
        for (&ei, &yi) in eta_v.iter().zip(y.iter()) {
            dev += family.unit_deviance(yi, link.inv_link(ei));
        }
        Ok(dev + quad_form(b_v, p_mat)?)
    };

    let mut cur_pen_dev = eval_pen_dev(&eta, &beta, scratch.p_tot_mat.as_ref())?;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut last_chol: Option<CholeskySolver> = None;
    let mut last_h_inv_fallback: Option<Mat<f64>> = None;

    for iter in 0..max_iter {
        iterations = iter + 1;
        for (((&ei, &yi), w_slot), wz_slot) in eta
            .iter()
            .zip(y.iter())
            .zip(scratch.w_vec.iter_mut())
            .zip(scratch.wz_vec.iter_mut())
        {
            let mu = link.inv_link(ei);
            let dmu = link.dmu_deta(ei);
            let var = family.variance(mu).max(1e-15);
            let wi = ((dmu * dmu) / var).max(1e-12);
            let dmu_safe = if dmu.abs() < 1e-12 {
                1e-12_f64.copysign(dmu)
            } else {
                dmu
            };
            let zi = ei + (yi - mu) / dmu_safe;
            *w_slot = wi;
            *wz_slot = wi * zi;
        }

        // Form X^T W X and X^T W z reusing ProductWorkspace and scratch buffers.
        scratch
            .prod_ws
            .weighted_into(&mut scratch.xtwx, design, &scratch.w_vec)?;
        mat_vec_mul_into(design.transpose(), &scratch.wz_vec, &mut scratch.xtwz)?;

        if let (Some(h_s), Some(x_s), Some(p_s)) = (
            scratch.h_mat.try_as_col_major_slice_mut(),
            scratch.xtwx.try_as_col_major_slice(),
            scratch.p_tot_mat.try_as_col_major_slice(),
        ) {
            for ((hd, &xv), &pv) in h_s.iter_mut().zip(x_s.iter()).zip(p_s.iter()) {
                *hd = xv + pv;
            }
        } else {
            for j in 0..p_tot {
                for i in 0..p_tot {
                    scratch.h_mat[(i, j)] = scratch.xtwx[(i, j)] + scratch.p_tot_mat[(i, j)];
                }
            }
        }
        symmetrize(&mut scratch.h_mat)?;

        let mut used_chol = None;
        let mut used_inv = None;
        if let Ok(chol) = CholeskySolver::factor_with_par(scratch.h_mat.as_ref(), Par::Seq)
            && cholesky_diag_healthy(&chol)
        {
            let l = chol.lower_factor();
            scratch.beta_cand.copy_from_slice(&scratch.xtwz);
            if solve_lower_in_place(l, &mut scratch.beta_cand).is_ok()
                && solve_lower_transpose_in_place(l, &mut scratch.beta_cand).is_ok()
                && scratch.beta_cand.iter().all(|v| v.is_finite())
            {
                used_chol = Some(chol);
            }
        }
        if used_chol.is_none() {
            let eig = SymEigSolver::factor_with_par(scratch.h_mat.as_ref(), Par::Seq)?;
            let (h_inv, _) = eig.psd_pinv_with_rank(1e-12)?;
            mat_vec_mul_into(h_inv.as_ref(), &scratch.xtwz, &mut scratch.beta_cand)?;
            used_inv = Some(h_inv);
        }

        last_chol = used_chol;
        last_h_inv_fallback = used_inv;

        // Compute d_eta = design * (beta_cand - beta) once so step-halving costs O(n).
        for ((db, &bc), &bo) in scratch
            .d_beta
            .iter_mut()
            .zip(scratch.beta_cand.iter())
            .zip(beta.iter())
        {
            *db = bc - bo;
        }
        mat_vec_mul_into(design, &scratch.d_beta, &mut scratch.d_eta)?;

        // Step-halving safeguard for non-Gaussian families.
        let mut step = 1.0_f64;
        let mut accepted = None;
        for _ in 0..20 {
            for ((bt, &bo), &db) in scratch
                .b_try
                .iter_mut()
                .zip(beta.iter())
                .zip(scratch.d_beta.iter())
            {
                *bt = bo + step * db;
            }
            let mut valid = true;
            for ((et, &eo), &de) in scratch
                .eta_try
                .iter_mut()
                .zip(eta.iter())
                .zip(scratch.d_eta.iter())
            {
                let e_val = eo + step * de;
                if !link.is_valid_eta_for(family, e_val) {
                    valid = false;
                    break;
                }
                *et = e_val;
            }
            if valid {
                let pd_try = match eval_pen_dev(
                    &scratch.eta_try,
                    &scratch.b_try,
                    scratch.p_tot_mat.as_ref(),
                ) {
                    Ok(pd) => pd,
                    Err(SoError::NumericalInstability(_)) => f64::INFINITY,
                    Err(err) => return Err(err),
                };
                if pd_try.is_finite() && pd_try <= cur_pen_dev + 1e-10 * cur_pen_dev.abs().max(1.0)
                {
                    accepted = Some(pd_try);
                    break;
                }
            }
            step *= 0.5;
        }

        let Some(pd_next) = accepted else {
            break;
        };
        let max_delta = scratch
            .b_try
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let b_scale = scratch
            .b_try
            .iter()
            .fold(1.0_f64, |acc, &v| acc.max(v.abs()));

        beta.copy_from_slice(&scratch.b_try);
        eta.copy_from_slice(&scratch.eta_try);
        cur_pen_dev = pd_next;

        if max_delta <= tol * b_scale {
            converged = true;
            break;
        }
    }

    let mu: Vec<f64> = eta.iter().map(|&e| link.inv_link(e)).collect();
    let deviance: f64 = y
        .iter()
        .zip(mu.iter())
        .map(|(&yi, &mi)| family.unit_deviance(yi, mi))
        .sum();

    // Reuse the last accepted Cholesky factor (or PSD fallback) for EDF without SymEig re-factoring.
    let h_inv = if let Some(chol) = last_chol {
        chol.inverse()?
    } else if let Some(inv) = last_h_inv_fallback {
        inv
    } else {
        let eig = SymEigSolver::factor_with_par(scratch.h_mat.as_ref(), Par::Seq)?;
        eig.psd_pinv_with_rank(1e-12)?.0
    };

    let mut diag_hat = vec![0.0_f64; p_tot];
    for (j, slot) in diag_hat.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for i in 0..p_tot {
            acc += h_inv[(j, i)] * scratch.xtwx[(i, j)];
        }
        *slot = acc;
    }

    let edf_total: f64 = diag_hat.iter().sum::<f64>().clamp(1.0, nf - 1e-6);
    let mut edf_per_smooth = Vec::with_capacity(penalties.len());
    for (p_s, &off) in penalties.iter().zip(offsets.iter()) {
        let k = p_s.nrows();
        let edf_s: f64 = diag_hat[off..off + k]
            .iter()
            .sum::<f64>()
            .clamp(0.0, k as f64);
        edf_per_smooth.push(edf_s);
    }

    let denom = (nf - edf_total).max(1e-6);
    let gcv = deviance * ((nf / denom) / denom);

    Ok(PirlsSolution {
        beta,
        eta,
        mu,
        deviance,
        edf_total,
        edf_per_smooth,
        gcv,
        converged,
        iterations,
    })
}

/// Wood (2004) Performance Iteration for non-Gaussian / non-identity auto-GCV selection.
///
/// Runs 4–6 outer working-PIRLS steps optimizing working GCV on compressed $\sqrt{W} X = U \Sigma V^\top$,
/// returning warm-started `(lambdas, beta)` for final exact deviance-GCV PIRLS polishing.
fn wood_performance_iteration(
    prob: &GamPirlsProblem<'_>,
    scratch: &mut PirlsScratch,
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let design = prob.design;
    let y = prob.y;
    let penalties = prob.penalties;
    let offsets = prob.offsets;
    let family = prob.family;
    let link = prob.link;
    let n = design.nrows();
    let p_tot = design.ncols();
    let s_count = penalties.len();
    let nf = n as f64;

    let mu0_vec = family.initial_mu(y);
    let mu0_mean = mu0_vec.iter().sum::<f64>() / nf;
    let mut beta = vec![0.0_f64; p_tot];
    beta[0] = link.link(mu0_mean);
    let mut eta = mat_vec_mul(design, &beta)?;
    let mut lams = vec![1.0_f64; s_count];
    let mut prev_rho: Option<Vec<f64>> = None;

    let mut sqrt_w = vec![0.0_f64; n];
    let mut wz_sqrt = vec![0.0_f64; n];
    let mut wx = Mat::<f64>::zeros(n, p_tot);

    for outer in 0..6 {
        let mut all_finite = true;
        for (((&ei, &yi), sw_slot), wz_slot) in eta
            .iter()
            .zip(y.iter())
            .zip(sqrt_w.iter_mut())
            .zip(wz_sqrt.iter_mut())
        {
            let mu = link.inv_link(ei);
            let dmu = link.dmu_deta(ei);
            let var = family.variance(mu).max(1e-15);
            let wi = ((dmu * dmu) / var).max(1e-12);
            let dmu_safe = if dmu.abs() < 1e-12 {
                1e-12_f64.copysign(dmu)
            } else {
                dmu
            };
            let sw = wi.sqrt();
            let zi = ei + (yi - mu) / dmu_safe;
            let wz_val = sw * zi;
            if !sw.is_finite() || !wz_val.is_finite() {
                all_finite = false;
                break;
            }
            *sw_slot = sw;
            *wz_slot = wz_val;
        }
        if !all_finite {
            break;
        }

        if let (Some(wx_s), Some(x_s)) = (
            wx.try_as_col_major_slice_mut(),
            design.try_as_col_major_slice(),
        ) {
            for j in 0..p_tot {
                let off = j * n;
                for ((dst, &sw), &xv) in wx_s[off..off + n]
                    .iter_mut()
                    .zip(sqrt_w.iter())
                    .zip(x_s[off..off + n].iter())
                {
                    *dst = sw * xv;
                }
            }
        } else {
            for j in 0..p_tot {
                for i in 0..n {
                    wx[(i, j)] = sqrt_w[i] * design[(i, j)];
                }
            }
        }

        let Ok(wood) = WoodCompressedGam::build(wx.as_ref(), &wz_sqrt, penalties, offsets, false)
        else {
            break;
        };
        let Ok((rho_opt, lams_opt)) = wood.optimize_gcv(prev_rho.as_deref()) else {
            break;
        };
        let Ok(beta_cand) = wood.solve_beta_only(&lams_opt) else {
            break;
        };

        fill_block_penalty(penalties, offsets, &lams_opt, &mut scratch.p_tot_mat);
        let cur_pen_dev = {
            let mut dev = 0.0_f64;
            for (&ei, &yi) in eta.iter().zip(y.iter()) {
                dev += family.unit_deviance(yi, link.inv_link(ei));
            }
            match quad_form(&beta, scratch.p_tot_mat.as_ref()) {
                Ok(q) => dev + q,
                Err(_) => break,
            }
        };

        for ((db, &bc), &bo) in scratch
            .d_beta
            .iter_mut()
            .zip(beta_cand.iter())
            .zip(beta.iter())
        {
            *db = bc - bo;
        }
        mat_vec_mul_into(design, &scratch.d_beta, &mut scratch.d_eta)?;

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            for ((bt, &bo), &db) in scratch
                .b_try
                .iter_mut()
                .zip(beta.iter())
                .zip(scratch.d_beta.iter())
            {
                *bt = bo + step * db;
            }
            let mut valid = true;
            for ((et, &eo), &de) in scratch
                .eta_try
                .iter_mut()
                .zip(eta.iter())
                .zip(scratch.d_eta.iter())
            {
                let e_val = eo + step * de;
                if !link.is_valid_eta_for(family, e_val) {
                    valid = false;
                    break;
                }
                *et = e_val;
            }
            if valid {
                let mut dev = 0.0_f64;
                for (&ei, &yi) in scratch.eta_try.iter().zip(y.iter()) {
                    dev += family.unit_deviance(yi, link.inv_link(ei));
                }
                if let Ok(q) = quad_form(&scratch.b_try, scratch.p_tot_mat.as_ref()) {
                    let pd_try = dev + q;
                    if pd_try.is_finite()
                        && pd_try <= cur_pen_dev + 1e-10 * cur_pen_dev.abs().max(1.0)
                    {
                        accepted = true;
                        break;
                    }
                }
            }
            step *= 0.5;
        }

        if !accepted {
            lams = lams_opt;
            break;
        }

        let max_delta_beta = scratch
            .b_try
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let b_scale = scratch
            .b_try
            .iter()
            .fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        let max_delta_rho = prev_rho.as_ref().map_or(f64::INFINITY, |pr| {
            rho_opt
                .iter()
                .zip(pr.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()))
        });

        beta.copy_from_slice(&scratch.b_try);
        eta.copy_from_slice(&scratch.eta_try);
        lams = lams_opt;
        prev_rho = Some(rho_opt);

        if outer >= 1 && max_delta_beta <= prob.tol * b_scale && max_delta_rho <= 1e-2 {
            break;
        }
    }

    Ok((lams, beta))
}

struct GamDesignBundle {
    bases: Vec<BSplineBasis>,
    basis_col_means: Vec<Vec<f64>>,
    z_bases: Vec<Mat<f64>>,
    penalties: Vec<Mat<f64>>,
    offsets: Vec<usize>,
    design: Mat<f64>,
}

fn build_gam_design(
    x_smooths: &[&[f64]],
    n: usize,
    config: &GamConfig,
) -> SoResult<GamDesignBundle> {
    let s_count = x_smooths.len();
    let nf = n as f64;
    let mut bases = Vec::with_capacity(s_count);
    let mut basis_col_means = Vec::with_capacity(s_count);
    let mut z_bases = Vec::with_capacity(s_count);
    let mut proj_mats = Vec::with_capacity(s_count);
    let mut penalties = Vec::with_capacity(s_count);
    let mut offsets = Vec::with_capacity(s_count);
    let mut p_tot = 1usize;

    for &xs in x_smooths {
        let basis = BSplineBasis::fit(xs, config.n_basis, config.degree, true)?;
        let mat = basis.eval(xs)?;
        let k = basis.df();
        let mut means = vec![0.0_f64; k];
        for (j, slot) in means.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for i in 0..n {
                sum += mat[(i, j)];
            }
            *slot = sum / nf;
        }
        let z_s = sum_to_zero_nullspace(&means);
        let b_proj = mat_mul(mat.as_ref(), z_s.as_ref())?;
        let s_raw = second_diff_penalty(k);
        let sz = mat_mul(s_raw.as_ref(), z_s.as_ref())?;
        let mut s_proj = mat_mul(z_s.as_ref().transpose(), sz.as_ref())?;
        symmetrize(&mut s_proj)?;

        let km1 = z_s.ncols();
        offsets.push(p_tot);
        p_tot += km1;
        penalties.push(s_proj);
        bases.push(basis);
        basis_col_means.push(means);
        z_bases.push(z_s);
        proj_mats.push(b_proj);
    }

    // Assemble full reduced design matrix [1, B_1 Z_1, ..., B_S Z_S].
    let mut design = Mat::<f64>::zeros(n, p_tot);
    if let Some(d_slice) = design.try_as_col_major_slice_mut() {
        d_slice[..n].fill(1.0);
        for (s_idx, b_proj) in proj_mats.iter().enumerate() {
            let off = offsets[s_idx];
            let km1 = b_proj.ncols();
            if let Some(bp_slice) = b_proj.try_as_col_major_slice() {
                d_slice[off * n..(off + km1) * n].copy_from_slice(bp_slice);
            } else {
                for j in 0..km1 {
                    for i in 0..n {
                        d_slice[(off + j) * n + i] = b_proj[(i, j)];
                    }
                }
            }
        }
    } else {
        for i in 0..n {
            design[(i, 0)] = 1.0;
        }
        for (s_idx, b_proj) in proj_mats.iter().enumerate() {
            let off = offsets[s_idx];
            let km1 = b_proj.ncols();
            for j in 0..km1 {
                for i in 0..n {
                    design[(i, off + j)] = b_proj[(i, j)];
                }
            }
        }
    }

    Ok(GamDesignBundle {
        bases,
        basis_col_means,
        z_bases,
        penalties,
        offsets,
        design,
    })
}

/// Test-only helper exposing Wood compressed Gaussian GCV value and exact analytic gradient
/// for finite-difference and direct-PIRLS differential verification.
#[cfg(test)]
pub(crate) fn wood_gcv_value_and_grad_for_test(
    x_smooths: &[&[f64]],
    y: &[f64],
    config: &GamConfig,
    rho: &[f64],
) -> SoResult<(f64, Vec<f64>)> {
    let n = y.len();
    let bundle = build_gam_design(x_smooths, n, config)?;
    let wood = WoodCompressedGam::build(
        bundle.design.as_ref(),
        y,
        &bundle.penalties,
        &bundle.offsets,
        true,
    )?;
    let mut grad = vec![0.0_f64; x_smooths.len()];
    let raw_gcv = wood.eval_rho(rho, Some(&mut grad))?;
    let s2 = wood.s_y * wood.s_y;
    for g in &mut grad {
        *g *= s2;
    }
    Ok((raw_gcv * s2, grad))
}

/// Test-only helper exposing direct uncompressed full-$N$ `solve_gam_pirls` evaluation
/// `(gcv, deviance, edf_total, fitted)` at fixed `lambdas`.
#[cfg(test)]
pub(crate) fn direct_pirls_gcv_for_test(
    x_smooths: &[&[f64]],
    y: &[f64],
    family: GlmFamily,
    config: &GamConfig,
    lambdas: &[f64],
) -> SoResult<(f64, f64, f64, Vec<f64>)> {
    let n = y.len();
    let link = config.link.unwrap_or_else(|| family.default_link());
    let bundle = build_gam_design(x_smooths, n, config)?;
    let prob = GamPirlsProblem {
        design: bundle.design.as_ref(),
        y,
        penalties: &bundle.penalties,
        offsets: &bundle.offsets,
        family,
        link,
        max_iter: config.max_iter,
        tol: config.tol,
    };
    let mut scratch = PirlsScratch::new(n, bundle.design.ncols());
    let sol = solve_gam_pirls(&prob, lambdas, None, &mut scratch)?;
    Ok((sol.gcv, sol.deviance, sol.edf_total, sol.mu))
}

/// Penalized B-spline Generalized Additive Model (Eilers & Marx 1996 P-splines) via PIRLS.
#[derive(Debug, Clone, Copy, Default)]
pub struct GamModel;

impl GamModel {
    /// Fit a P-spline GAM $\eta_i = \beta_0 + \sum_{s=1}^S f_s(x_i^{(s)})$ for any [`GlmFamily`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if smooth slices are empty or mismatched, `n_basis < degree + 2`,
    /// or PIRLS fails.
    pub fn fit(
        x_smooths: &[&[f64]],
        y: &[f64],
        family: GlmFamily,
        config: &GamConfig,
    ) -> SoResult<GamFit> {
        if x_smooths.is_empty() {
            return Err(SoError::InvalidInput(
                "GamModel::fit requires at least one smooth predictor slice".to_owned(),
            ));
        }
        validate_non_empty("GamModel::fit", y)?;
        let n = y.len();
        validate_finite_slice("y", y)?;
        family.validate()?;
        family.validate_response(y)?;
        let link = config.link.unwrap_or_else(|| family.default_link());
        link.validate()?;
        if config.degree == 0 || config.n_basis < config.degree + 2 {
            return Err(SoError::InvalidInput(format!(
                "GamConfig requires degree >= 1 and n_basis >= degree + 2, got degree={}, n_basis={}",
                config.degree, config.n_basis
            )));
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GamConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("GamConfig::tol", config.tol)?;

        let s_count = x_smooths.len();
        for (s_idx, &xs) in x_smooths.iter().enumerate() {
            if xs.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("GamModel::fit x_smooths[{s_idx}]"),
                    expected: n,
                    actual: xs.len(),
                });
            }
            validate_finite_slice("x_smooth", xs)?;
        }

        if let Some(lams) = &config.lambdas {
            if lams.len() != s_count {
                return Err(SoError::DimensionMismatch {
                    context: "GamConfig::lambdas".to_owned(),
                    expected: s_count,
                    actual: lams.len(),
                });
            }
            for &lam in lams {
                validate_non_negative("lambda", lam)?;
            }
        }

        let bundle = build_gam_design(x_smooths, n, config)?;
        let p_tot = bundle.design.ncols();

        // Exact Wood orthogonal thin-SVD compression for Gaussian + Identity when n >= p_tot.
        let (lambdas, sol) = if family == GlmFamily::Gaussian
            && link == GlmLink::Identity
            && n >= p_tot
        {
            let wood = WoodCompressedGam::build(
                bundle.design.as_ref(),
                y,
                &bundle.penalties,
                &bundle.offsets,
                true,
            )?;
            let lams = match &config.lambdas {
                Some(explicit) => explicit.clone(),
                None => wood.optimize_gcv(None)?.1,
            };
            let sol = wood.recover_gaussian_solution(&lams, &bundle.penalties, &bundle.offsets)?;
            (lams, sol)
        } else {
            let pirls_prob = GamPirlsProblem {
                design: bundle.design.as_ref(),
                y,
                penalties: &bundle.penalties,
                offsets: &bundle.offsets,
                family,
                link,
                max_iter: config.max_iter,
                tol: config.tol,
            };
            let mut scratch = PirlsScratch::new(n, p_tot);
            match &config.lambdas {
                Some(explicit) => {
                    let sol = solve_gam_pirls(&pirls_prob, explicit, None, &mut scratch)?;
                    (explicit.clone(), sol)
                }
                None if n >= p_tot => {
                    let (lams, beta_warm) = wood_performance_iteration(&pirls_prob, &mut scratch)?;
                    let warm_sol =
                        solve_gam_pirls(&pirls_prob, &lams, Some(&beta_warm), &mut scratch)?;
                    let sol = if warm_sol.converged {
                        warm_sol
                    } else if let Ok(cold_sol) =
                        solve_gam_pirls(&pirls_prob, &lams, None, &mut scratch)
                        && (cold_sol.converged || cold_sol.gcv < warm_sol.gcv)
                    {
                        cold_sol
                    } else {
                        warm_sol
                    };
                    (lams, sol)
                }
                None => {
                    let mut lams = vec![1.0_f64; s_count];
                    let rounds = if s_count == 1 { 1 } else { 2 };
                    for _ in 0..rounds {
                        for s_idx in 0..s_count {
                            let grid_lo = -6.0_f64;
                            let grid_hi = 10.0_f64;
                            let n_grid = 17usize;
                            let mut best_g = 0usize;
                            let mut best_val = f64::INFINITY;
                            for g in 0..n_grid {
                                let ll = grid_lo
                                    + (grid_hi - grid_lo) * (g as f64) / ((n_grid - 1) as f64);
                                lams[s_idx] = ll.exp();
                                if let Ok(sol) =
                                    solve_gam_pirls(&pirls_prob, &lams, None, &mut scratch)
                                    && sol.gcv < best_val
                                {
                                    best_val = sol.gcv;
                                    best_g = g;
                                }
                            }
                            let a = if best_g == 0 {
                                grid_lo
                            } else {
                                grid_lo
                                    + (grid_hi - grid_lo) * ((best_g - 1) as f64)
                                        / ((n_grid - 1) as f64)
                            };
                            let b = if best_g + 1 < n_grid {
                                grid_lo
                                    + (grid_hi - grid_lo) * ((best_g + 1) as f64)
                                        / ((n_grid - 1) as f64)
                            } else {
                                grid_hi
                            };
                            let mut trial_lams = lams.clone();
                            let (ll_star, _) = brent_min(
                                |ll| {
                                    trial_lams[s_idx] = ll.exp();
                                    solve_gam_pirls(&pirls_prob, &trial_lams, None, &mut scratch)
                                        .map_or(f64::INFINITY, |sol| sol.gcv)
                                },
                                a,
                                b,
                                1e-4,
                                40,
                            )?;
                            lams[s_idx] = ll_star.exp();
                        }
                    }
                    let sol = solve_gam_pirls(&pirls_prob, &lams, None, &mut scratch)?;
                    (lams, sol)
                }
            }
        };

        let intercept = sol.beta[0];
        let mut smooth_coefs = Vec::with_capacity(s_count);
        for (z_s, &off) in bundle.z_bases.iter().zip(bundle.offsets.iter()) {
            let km1 = z_s.ncols();
            let gamma_full = mat_vec_mul(z_s.as_ref(), &sol.beta[off..off + km1])?;
            smooth_coefs.push(gamma_full);
        }

        Ok(GamFit {
            family,
            link,
            intercept,
            smooth_coefs,
            bases: bundle.bases,
            basis_col_means: bundle.basis_col_means,
            lambdas,
            edf_total: sol.edf_total,
            edf_per_smooth: sol.edf_per_smooth,
            fitted: sol.mu,
            eta: sol.eta,
            deviance: sol.deviance,
            gcv: sol.gcv,
            converged: sol.converged,
            iterations: sol.iterations,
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
        // ULP(1e12) = 2^-13 ≈ 1.22e-4, so fitted values must match within 2 ULP(1e12)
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
