//! Nonparametric & semi-parametric regression: Cleveland (1979) LOWESS, Nadaraya–Watson &
//! Local Linear kernel regression with LOO-CV bandwidth selection, Reinsch $O(n)$ cubic
//! smoothing splines with exact Takahashi GCV trace, and Eilers–Marx P-spline GAMs via PIRLS.

use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, validate_finite_slice, validate_non_empty, validate_non_negative,
    validate_positive,
};
use so_formula::BSplineBasis;
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, accurate_mean_and_residuals, col_ref_from_slice,
    col_to_vec, solve_banded_spd,
};
use so_optim::brent_min;

use crate::glm::{GlmFamily, GlmLink};
use crate::utils::{
    exact_pow2_scale, invert_symmetric_matrix, mat_mul, mat_t_mul, mat_vec_mul, median, norm_pdf,
    symmetrize,
};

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
    x0: f64,
    h: f64,
}

/// Evaluate local tricube-weighted polynomial fit of degree `1` or `2` at `win.x0`.
fn local_poly_eval(xs: &[f64], ys: &[f64], rob_w: &[f64], win: LocalWindow, degree: usize) -> f64 {
    let LocalWindow { left, right, x0, h } = win;
    if h <= 0.0 || !h.is_finite() {
        let mut w_sum = 0.0_f64;
        let mut wy_sum = 0.0_f64;
        for idx in left..=right {
            let w = rob_w[idx];
            w_sum += w;
            wy_sum += w * ys[idx];
        }
        return if w_sum > 0.0 {
            wy_sum / w_sum
        } else {
            ys[left]
        };
    }

    if degree == 1 {
        // Evaluate local linear regression in dimensionless coordinates u = (x - x0) / h in [-1, 1]
        // so normal equations never suffer x^2 overflow or offset cancellation.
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
    } else {
        // Degree 2: local quadratic regression in dimensionless u = (x - x0) / h in [-1, 1].
        let m = right - left + 1;
        let mut a = Mat::<f64>::zeros(m, 3);
        let mut weights = vec![0.0_f64; m];
        let mut total_w = 0.0_f64;
        let mut wy = 0.0_f64;
        for r in 0..m {
            let idx = left + r;
            let u_s = (xs[idx] - x0) / h;
            let u_abs = u_s.abs().min(1.0);
            let om = 1.0 - u_abs * u_abs * u_abs;
            let w = rob_w[idx] * om * om * om;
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
    for &xi in &xs {
        while right + 1 < n && (xs[right + 1] - xi) < (xi - xs[left]) {
            left += 1;
            right += 1;
        }
        let h = (xi - xs[left]).max(xs[right] - xi);
        windows.push(LocalWindow {
            left,
            right,
            x0: xi,
            h,
        });
    }

    let mut rob_w = vec![1.0_f64; n];
    let mut y_hat_sorted = vec![0.0_f64; n];

    for pass in 0..=iters {
        for (&win, slot) in windows.iter().zip(y_hat_sorted.iter_mut()) {
            *slot = local_poly_eval(&xs, &ys, &rob_w, win, degree);
        }

        if pass == iters {
            break;
        }

        let abs_res: Vec<f64> = ys
            .iter()
            .zip(y_hat_sorted.iter())
            .map(|(&yi, &fi)| (yi - fi).abs())
            .collect();
        let med_res = median(&abs_res)?;
        if med_res <= 1e-12 {
            break;
        }
        let scale6 = 6.0 * med_res;
        for (&ar, rw) in abs_res.iter().zip(rob_w.iter_mut()) {
            let u = ar / scale6;
            *rw = if u < 1.0 {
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
        let max_abs_x = x.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let max_r = x_parts
            .residuals
            .iter()
            .fold(0.0_f64, |acc, &r| acc.max(r.abs()));
        let x_sd = if max_r > 0.0 && max_r.is_finite() {
            let s = exact_pow2_scale(max_r);
            let ss: f64 = x_parts.residuals.iter().map(|&r| (r / s).powi(2)).sum();
            s * (ss / (nf - 1.0)).sqrt()
        } else {
            0.0
        };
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

/// Exact $O(m)$ banded Cholesky ($b = 2$) + Takahashi (1973) inverse-band recursion for
/// $\operatorname{tr}(A^{-1} B)$ where both $A$ and $B$ are symmetric pentadiagonal ($b = 2$).
fn banded_pentadiag_trace_ainv_b(
    a_bands: &[Vec<f64>; 3],
    b_bands: &[Vec<f64>; 3],
) -> SoResult<f64> {
    let k = a_bands[0].len();
    if k == 0 {
        return Ok(0.0);
    }
    let bw = 2usize.min(k - 1);
    let mut l0 = a_bands[0].clone();
    let mut l1 = a_bands[1].clone();
    let mut l2 = a_bands[2].clone();

    // Pentadiagonal Cholesky A = L L^T in O(k).
    for j in 0..k {
        let mut diag = l0[j];
        if j >= 1 {
            diag -= l1[j - 1] * l1[j - 1];
        }
        if j >= 2 {
            diag -= l2[j - 2] * l2[j - 2];
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(SoError::SingularMatrix(
                "Reinsch smoothing spline banded matrix is not SPD".to_owned(),
            ));
        }
        let ljj = diag.sqrt();
        l0[j] = ljj;

        if j + 1 < k {
            let mut s1 = l1[j];
            if j >= 1 && bw >= 2 {
                s1 -= l2[j - 1] * l1[j - 1];
            }
            l1[j] = s1 / ljj;
        }
        if j + 2 < k {
            l2[j] /= ljj;
        }
    }

    // Takahashi exact inverse-band recursion computing Z[i, i], Z[i+1, i], Z[i+2, i].
    let mut z0 = vec![0.0_f64; k];
    let mut z1 = vec![0.0_f64; k.saturating_sub(1)];
    let mut z2 = vec![0.0_f64; k.saturating_sub(2)];

    for i in (0..k).rev() {
        let inv_lii = 1.0 / l0[i];
        if i + 2 < k {
            // Z[i+2, i] = -(L[i+1, i] * Z[i+2, i+1] + L[i+2, i] * Z[i+2, i+2]) / L[i, i]
            z2[i] = -(l1[i] * z1[i + 1] + l2[i] * z0[i + 2]) * inv_lii;
        }
        if i + 1 < k {
            // Z[i+1, i] = -(L[i+1, i] * Z[i+1, i+1] + L[i+2, i] * Z[i+2, i+1]) / L[i, i]
            let mut sum = l1[i] * z0[i + 1];
            if i + 2 < k {
                sum += l2[i] * z1[i + 1];
            }
            z1[i] = -sum * inv_lii;
        }
        // Z[i, i] = (1 / L[i, i] - L[i+1, i] * Z[i+1, i] - L[i+2, i] * Z[i+2, i]) / L[i, i]
        let mut diag_rhs = inv_lii;
        if i + 1 < k {
            diag_rhs -= l1[i] * z1[i];
        }
        if i + 2 < k {
            diag_rhs -= l2[i] * z2[i];
        }
        z0[i] = diag_rhs * inv_lii;
    }

    // Exact tr(Z * B) = sum z0 * b0 + 2 * sum z1 * b1 + 2 * sum z2 * b2.
    let mut tr = 0.0_f64;
    for (&zv, &bv) in z0.iter().zip(b_bands[0].iter()) {
        tr += zv * bv;
    }
    for (&zv, &bv) in z1.iter().zip(b_bands[1].iter()) {
        tr += 2.0 * zv * bv;
    }
    for (&zv, &bv) in z2.iter().zip(b_bands[2].iter()) {
        tr += 2.0 * zv * bv;
    }
    Ok(tr)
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

        let tr_ainv_b = banded_pentadiag_trace_ainv_b(
            &[d0, d1, d2],
            &[self.b0.clone(), self.b1.clone(), self.b2.clone()],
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
            let b_mat = self.bases[s_idx].eval(xs)?;
            let means = &self.basis_col_means[s_idx];
            let coefs = &self.smooth_coefs[s_idx];
            let k = coefs.len();
            for (i, e_slot) in eta.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for j in 0..k {
                    acc += (b_mat[(i, j)] - means[j]) * coefs[j];
                }
                *e_slot += acc;
            }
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
    let norm = col_means.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-15 || km1 == 0 {
        return Mat::from_fn(k, km1, |i, j| if i == j + 1 { 1.0 } else { 0.0 });
    }
    let mut v = col_means.to_vec();
    v[0] += norm.copysign(col_means[0]);
    let v_norm2: f64 = v.iter().map(|&x| x * x).sum();
    let beta = 2.0 / v_norm2;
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
    design: so_linalg::MatRef<'a, f64>,
    y: &'a [f64],
    penalties: &'a [Mat<f64>],
    offsets: &'a [usize],
    family: GlmFamily,
    link: GlmLink,
    max_iter: usize,
    tol: f64,
}

fn solve_gam_pirls(prob: &GamPirlsProblem<'_>, lambdas: &[f64]) -> SoResult<PirlsSolution> {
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

    // Assemble block-diagonal penalty matrix P_tot = diag(0, lambda_s * Z_s^T S_s Z_s).
    // The exact Householder sum-to-zero projection removes the constant nullspace cleanly
    // without requiring an artificial ridge that would introduce PIRLS drift.
    let mut p_tot_mat = Mat::<f64>::zeros(p_tot, p_tot);
    for (s_idx, (p_s, &off)) in penalties.iter().zip(offsets.iter()).enumerate() {
        let k = p_s.nrows();
        let lam = lambdas[s_idx];
        for i in 0..k {
            for j in 0..k {
                p_tot_mat[(off + i, off + j)] += lam * p_s[(i, j)];
            }
        }
    }

    // Initialize beta with constant mean intercept.
    let mu0_vec = family.initial_mu(y);
    let mu0_mean = mu0_vec.iter().sum::<f64>() / nf;
    let mut beta = vec![0.0_f64; p_tot];
    beta[0] = link.link(mu0_mean);
    let mut eta = mat_vec_mul(design, &beta);

    let eval_pen_dev = |eta_v: &[f64], b_v: &[f64]| -> f64 {
        let mut dev = 0.0_f64;
        for (&ei, &yi) in eta_v.iter().zip(y.iter()) {
            dev += family.unit_deviance(yi, link.inv_link(ei));
        }
        let mut pen = 0.0_f64;
        for j in 0..p_tot {
            let bj = b_v[j];
            if bj != 0.0 {
                let mut col_dot = 0.0_f64;
                for (i, &bi) in b_v.iter().enumerate() {
                    col_dot += bi * p_tot_mat[(i, j)];
                }
                pen += col_dot * bj;
            }
        }
        dev + pen
    };

    let mut cur_pen_dev = eval_pen_dev(&eta, &beta);
    let mut converged = false;
    let mut iterations = 0usize;
    let mut last_xtwx = Mat::<f64>::zeros(p_tot, p_tot);
    let mut last_h_mat = Mat::<f64>::zeros(p_tot, p_tot);

    for iter in 0..max_iter {
        iterations = iter + 1;
        let mut w_vec = Vec::with_capacity(n);
        let mut z_vec = Vec::with_capacity(n);
        for (&ei, &yi) in eta.iter().zip(y.iter()) {
            let mu = link.inv_link(ei);
            let dmu = link.dmu_deta(ei);
            let var = family.variance(mu).max(1e-15);
            let wi = ((dmu * dmu) / var).max(1e-12);
            let dmu_safe = if dmu.abs() < 1e-12 {
                1e-12_f64.copysign(dmu)
            } else {
                dmu
            };
            w_vec.push(wi);
            z_vec.push(ei + (yi - mu) / dmu_safe);
        }

        // Form X^T W X and X^T W z.
        let mut xtwx = Mat::<f64>::zeros(p_tot, p_tot);
        let mut xtwz = vec![0.0_f64; p_tot];
        for i in 0..n {
            let wi = w_vec[i];
            let wz = wi * z_vec[i];
            for c in 0..p_tot {
                let xic = design[(i, c)];
                xtwz[c] += wz * xic;
                let w_xic = wi * xic;
                for r in c..p_tot {
                    let add = w_xic * design[(i, r)];
                    xtwx[(r, c)] += add;
                    if r != c {
                        xtwx[(c, r)] += add;
                    }
                }
            }
        }

        let mut h_mat = Mat::from_fn(p_tot, p_tot, |i, j| xtwx[(i, j)] + p_tot_mat[(i, j)]);
        symmetrize(&mut h_mat);

        let beta_cand = match CholeskySolver::factor(h_mat.as_ref()) {
            Ok(chol) => col_to_vec(chol.solve(col_ref_from_slice(&xtwz))?.as_ref()),
            Err(_) => {
                let inv = invert_symmetric_matrix(h_mat.as_ref())?;
                mat_vec_mul(inv.as_ref(), &xtwz)
            }
        };

        last_xtwx = xtwx;
        last_h_mat = h_mat;

        // Step-halving safeguard for non-Gaussian families.
        let mut step = 1.0_f64;
        let mut accepted = None;
        for _ in 0..20 {
            let b_try: Vec<f64> = beta
                .iter()
                .zip(beta_cand.iter())
                .map(|(&bo, &bc)| bo + step * (bc - bo))
                .collect();
            let eta_try = mat_vec_mul(design, &b_try);
            if eta_try.iter().all(|&e| link.is_valid_eta_for(family, e)) {
                let pd_try = eval_pen_dev(&eta_try, &b_try);
                if pd_try.is_finite() && pd_try <= cur_pen_dev + 1e-10 * cur_pen_dev.abs().max(1.0)
                {
                    accepted = Some((b_try, eta_try, pd_try));
                    break;
                }
            }
            step *= 0.5;
        }

        let Some((b_next, eta_next, pd_next)) = accepted else {
            break;
        };
        let max_delta = b_next
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let b_scale = b_next.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));

        beta = b_next;
        eta = eta_next;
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

    // Compute exact effective degrees of freedom: diag((X^T W X + P)^{-1} X^T W X).
    let h_inv = invert_symmetric_matrix(last_h_mat.as_ref())?;
    let mut diag_hat = vec![0.0_f64; p_tot];
    for (j, slot) in diag_hat.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for k in 0..p_tot {
            acc += h_inv[(j, k)] * last_xtwx[(k, j)];
        }
        *slot = acc.clamp(0.0, 1.0);
    }

    let edf_total: f64 = diag_hat.iter().sum::<f64>().clamp(1.0, nf - 1e-6);
    let mut edf_per_smooth = Vec::with_capacity(penalties.len());
    for (p_s, &off) in penalties.iter().zip(offsets.iter()) {
        let k = p_s.nrows();
        let edf_s: f64 = diag_hat[off..off + k].iter().sum();
        edf_per_smooth.push(edf_s);
    }

    let denom = (nf - edf_total).max(1e-6);
    let gcv = (nf * deviance) / (denom * denom);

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

        // Fit B-spline bases and exact Householder sum-to-zero projected blocks/penalties.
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
            let b_proj = mat_mul(mat.as_ref(), z_s.as_ref());
            let s_raw = second_diff_penalty(k);
            let sz = mat_mul(s_raw.as_ref(), z_s.as_ref());
            let mut s_proj = mat_t_mul(z_s.as_ref(), sz.as_ref());
            symmetrize(&mut s_proj);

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

        let pirls_prob = GamPirlsProblem {
            design: design.as_ref(),
            y,
            penalties: &penalties,
            offsets: &offsets,
            family,
            link,
            max_iter: config.max_iter,
            tol: config.tol,
        };

        // Select smoothing parameters by GCV when `config.lambdas` is `None`.
        let lambdas: Vec<f64> = match &config.lambdas {
            Some(lams) => {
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
                lams.clone()
            }
            None => {
                let mut lams = vec![1.0_f64; s_count];
                // Coordinate GCV search over log(lambda_s) using Brent minimization.
                let rounds = if s_count == 1 { 1 } else { 2 };
                for _ in 0..rounds {
                    for s_idx in 0..s_count {
                        let grid_lo = -6.0_f64;
                        let grid_hi = 10.0_f64;
                        let n_grid = 17usize;
                        let mut best_g = 0usize;
                        let mut best_val = f64::INFINITY;
                        for g in 0..n_grid {
                            let ll =
                                grid_lo + (grid_hi - grid_lo) * (g as f64) / ((n_grid - 1) as f64);
                            lams[s_idx] = ll.exp();
                            if let Ok(sol) = solve_gam_pirls(&pirls_prob, &lams)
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
                                solve_gam_pirls(&pirls_prob, &trial_lams)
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
                lams
            }
        };

        let sol = solve_gam_pirls(&pirls_prob, &lambdas)?;

        let intercept = sol.beta[0];
        let mut smooth_coefs = Vec::with_capacity(s_count);
        for (z_s, &off) in z_bases.iter().zip(offsets.iter()) {
            let km1 = z_s.ncols();
            let gamma_full = mat_vec_mul(z_s.as_ref(), &sol.beta[off..off + km1]);
            smooth_coefs.push(gamma_full);
        }

        Ok(GamFit {
            family,
            link,
            intercept,
            smooth_coefs,
            bases,
            basis_col_means,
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
