//! Strictly convex quadratic-plus-log-barrier solver (Spinu damped Newton + Roncalli CCD).
//!
//! Solves the domain-agnostic positive-orthant log-barrier quadratic program:
//!
//! $$\min_{y \in \mathbb{R}^n_{>0}} \; f(y) = \frac{1}{2} y^\top Q y - \sum_{i=1}^n b_i \ln y_i$$
//!
//! where $Q \in \mathbb{R}^{n \times n}$ is symmetric positive semidefinite with
//! $\ker(Q) \cap \mathbb{R}^n_{\ge 0} = \{0\}$ and $b \in \mathbb{R}^n_{>0}$ are arbitrary
//! strictly positive barrier weights. At the unique global minimizer $y^* \in \mathbb{R}^n_{>0}$,
//! the first-order KKT system $y_i^* (Q y^*)_i = b_i$ holds for every coordinate $i = 1,\dots,n$,
//! and the simplex-normalized vector $w^* = y^* / \sum_{j=1}^n y_j^*$ satisfies
//! $w_i^* (Q w^*)_i / ((w^*)^\top Q w^*) = b_i / \sum_{j=1}^n b_j$.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{
    CholeskySolver, Mat, MatRef, Par, SymEigSolver, axpy, compensated_dot, inf_norm,
    mat_vec_mul_into, neumaier_sum, pow2_exponent, scale_by_pow2_exp, solve_lower_in_place,
    solve_lower_transpose_in_place, validate_finite_mat,
};

use crate::traits::OptimStatus;

/// Configuration for [`solve_log_barrier_qp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogBarrierQpConfig {
    /// Dual-metric KKT optimality tolerance $\varepsilon > 0$ (default `1e-10`).
    pub tol: f64,
    /// Maximum number of Spinu self-concordant damped Newton iterations (default `100`).
    pub max_newton_iter: usize,
    /// Maximum number of Roncalli cyclical coordinate descent (CCD) fallback sweeps
    /// (`0` disables CCD fallback; default `5_000`).
    pub max_ccd_iter: usize,
}

impl Default for LogBarrierQpConfig {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_newton_iter: 100,
            max_ccd_iter: 5_000,
        }
    }
}

impl LogBarrierQpConfig {
    /// Validate configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`].
    pub fn validate(&self) -> SoResult<()> {
        if !self.tol.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "config.tol".to_owned(),
                index: 0,
            });
        }
        if self.tol <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "LogBarrierQpConfig::tol must be strictly positive, got {}",
                self.tol
            )));
        }
        if self.max_newton_iter.saturating_add(self.max_ccd_iter) == 0 {
            return Err(SoError::InvalidInput(
                "LogBarrierQpConfig requires max_newton_iter + max_ccd_iter >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Solution and diagnostics returned by [`solve_log_barrier_qp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogBarrierQpResult {
    /// Raw positive minimizer $y^* \in \mathbb{R}^n_{>0}$ satisfying $y_i^* (Q y^*)_i = b_i$.
    pub y: Vec<f64>,
    /// Normalized simplex vector $w^* = y^* / \sum_{j=1}^n y_j^*$.
    pub weights: Vec<f64>,
    /// Normalized quadratic shares $c_i^* = w_i^* (Q w^*)_i / ((w^*)^\top Q w^*)$.
    pub contributions: Vec<f64>,
    /// Barrier objective value $\frac{1}{2} (y^*)^\top Q y^* - \sum_{i=1}^n b_i \ln y_i^*$.
    pub objective: f64,
    /// Dual-metric + ULP-guarded componentwise KKT error $\max(r_{\text{raw}}, r_{\text{share}}, r_{\text{rel}})$.
    pub max_kkt_error: f64,
    /// Total Newton iterations plus CCD sweeps executed.
    pub iterations: usize,
    /// `true` iff `status == OptimStatus::Converged`.
    pub converged: bool,
    /// `true` if Phase 2 Roncalli CCD fallback was entered.
    pub used_ccd_fallback: bool,
    /// Terminal status (`Converged` or `MaxIterations`).
    pub status: OptimStatus,
}

fn eval_f_hat(y: &[f64], qy: &[f64], b_hat: &[f64], log_buf: &mut [f64]) -> SoResult<f64> {
    let quad = 0.5
        * compensated_dot(y, qy).map_err(|_| {
            SoError::NumericalInstability(
                "solve_log_barrier_qp: equilibrated quadratic form overflowed finite f64"
                    .to_owned(),
            )
        })?;
    for i in 0..y.len() {
        let term = b_hat[i] * y[i].ln();
        if !term.is_finite() {
            return Err(SoError::NumericalInstability(
                "solve_log_barrier_qp: equilibrated objective became non-finite".to_owned(),
            ));
        }
        log_buf[i] = term;
    }
    if !quad.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_log_barrier_qp: equilibrated objective became non-finite".to_owned(),
        ));
    }
    let f = quad - neumaier_sum(log_buf)?;
    if !f.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_log_barrier_qp: equilibrated objective became non-finite".to_owned(),
        ));
    }
    Ok(f)
}

fn eval_kkt(
    q_hat: MatRef<'_, f64>,
    y_hat: &[f64],
    q_hat_y: &[f64],
    b_hat: &[f64],
    b_hat_sum: f64,
) -> SoResult<(f64, f64)> {
    let yqy = compensated_dot(y_hat, q_hat_y)?;
    if !yqy.is_finite() || yqy <= 0.0 {
        return Err(SoError::SingularMatrix(
            "solve_log_barrier_qp: quadratic form vanished on positive orthant".to_owned(),
        ));
    }
    let n = y_hat.len();
    let ulp_coeff = 16.0 * (n as f64) * f64::EPSILON;
    let mut r_raw = 0.0_f64;
    let mut r_share = 0.0_f64;
    let mut r_rel = 0.0_f64;
    for i in 0..n {
        let yqi = y_hat[i] * q_hat_y[i];
        let abs_err = (yqi - b_hat[i]).abs();
        r_raw = r_raw.max(abs_err / b_hat_sum);
        r_share = r_share.max((yqi / yqy - b_hat[i] / b_hat_sum).abs());
        let mut abs_qy = 0.0_f64;
        for j in 0..n {
            abs_qy += q_hat[(i, j)].abs() * y_hat[j];
        }
        let ulp_floor = ulp_coeff * y_hat[i] * abs_qy;
        r_rel = r_rel.max((abs_err - ulp_floor).max(0.0) / b_hat[i]);
    }
    Ok((r_raw.max(r_share).max(r_rel), yqy))
}

#[inline]
fn check_nullspace_recession(
    is_strictly_spd: bool,
    y_hat: &[f64],
    yqy: f64,
    b_hat_sum: f64,
) -> SoResult<()> {
    if is_strictly_spd {
        return Ok(());
    }
    for &yi in y_hat {
        if !yi.is_finite() || yi <= 0.0 {
            return Err(SoError::SingularMatrix(
                "solve_log_barrier_qp: singular PSD matrix Q has a non-negative nullspace ray (unbounded objective)"
                    .to_owned(),
            ));
        }
    }
    let y_inf = inf_norm(y_hat);
    if y_inf > 1e10 && yqy <= 1e-11 * b_hat_sum * y_inf * y_inf {
        return Err(SoError::SingularMatrix(
            "solve_log_barrier_qp: singular PSD matrix Q has a non-negative nullspace ray (unbounded objective)"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Attempt a single Spinu self-concordant damped Newton step into `y_hat` / `q_hat_y`.
/// Returns `Ok(true)` if an Armijo-accepted positive step was taken, `Ok(false)` if Newton
/// could not step cleanly (caller should fall back to CCD).
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation pre-allocated scratch buffers for Newton step"
)]
fn try_damped_newton_step(
    q_hat: MatRef<'_, f64>,
    b_hat: &[f64],
    par: Par,
    y_hat: &mut [f64],
    q_hat_y: &mut [f64],
    grad: &mut [f64],
    step: &mut [f64],
    y_trial: &mut [f64],
    qy_trial: &mut [f64],
    log_buf: &mut [f64],
    h_mat: &mut Mat<f64>,
) -> SoResult<bool> {
    let n = y_hat.len();
    if let (Some(src), Some(dst)) = (
        q_hat.try_as_col_major_slice(),
        h_mat.try_as_col_major_slice_mut(),
    ) {
        dst.copy_from_slice(src);
    } else {
        for j in 0..n {
            for i in 0..n {
                h_mat[(i, j)] = q_hat[(i, j)];
            }
        }
    }

    for i in 0..n {
        let yi = y_hat[i];
        let bi_over_y = b_hat[i] / yi;
        let hess_add = bi_over_y / yi;
        if !bi_over_y.is_finite() || !hess_add.is_finite() {
            return Ok(false);
        }
        grad[i] = q_hat_y[i] - bi_over_y;
        h_mat[(i, i)] += hess_add;
        step[i] = -grad[i];
    }

    let Ok(chol) = CholeskySolver::factor_with_par(h_mat.as_ref(), par) else {
        return Ok(false);
    };
    let l = chol.lower_factor();
    if solve_lower_in_place(l, step).is_err() || solve_lower_transpose_in_place(l, step).is_err() {
        return Ok(false);
    }
    if step.iter().any(|v| !v.is_finite()) {
        return Ok(false);
    }

    let g_dot_d = match compensated_dot(grad, step) {
        Ok(v) if v.is_finite() && v < 0.0 => v,
        _ => return Ok(false),
    };

    let mut alpha_max = 1.0_f64;
    let mut delta_inf = 0.0_f64;
    for i in 0..n {
        let ratio = step[i] / y_hat[i];
        delta_inf = delta_inf.max(ratio.abs());
        if step[i] < 0.0 {
            alpha_max = alpha_max.min(0.99 * (-y_hat[i] / step[i]));
        }
    }
    let alpha_0 = if delta_inf <= 0.25 {
        1.0
    } else {
        alpha_max.min(1.0 / (1.0 + delta_inf))
    };

    let f_curr = eval_f_hat(y_hat, q_hat_y, b_hat, log_buf)?;
    let mut alpha = alpha_0;
    for _ in 0..40 {
        let mut all_pos = true;
        for i in 0..n {
            let yi = y_hat[i] + alpha * step[i];
            if !yi.is_finite() || yi <= 0.0 {
                all_pos = false;
                break;
            }
            y_trial[i] = yi;
        }
        if all_pos {
            mat_vec_mul_into(q_hat, y_trial, qy_trial)?;
            if let Ok(f_trial) = eval_f_hat(y_trial, qy_trial, b_hat, log_buf) {
                let rhs = f_curr
                    + 1e-4 * alpha * g_dot_d
                    + 16.0 * f64::EPSILON * 1.0_f64.max(f_curr.abs());
                if f_trial <= rhs {
                    y_hat.copy_from_slice(y_trial);
                    q_hat_y.copy_from_slice(qy_trial);
                    return Ok(true);
                }
            }
        }
        alpha *= 0.5;
    }
    Ok(false)
}

/// Solve the strictly convex quadratic-plus-log-barrier optimization problem:
///
/// $$\min_{y \in \mathbb{R}^n_{>0}} \; \frac{1}{2} y^\top Q y - \sum_{i=1}^n b_i \ln y_i.$$
///
/// Applies 0-ULP even-exponent dyadic equilibration so inputs spanning `2^±400` solve without
/// underflow or overflow, followed by Spinu (2013) self-concordant damped Cholesky-Newton and
/// Roncalli (2013) cancellation-free cyclical coordinate descent (CCD) fallback.
///
/// Supports both `RowMajor` and `ColMajor` [`MatRef`] inputs for `q`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] for empty/asymmetric `q`, non-positive `b`, or invalid config;
/// [`SoError::DimensionMismatch`] for non-square `q` or mismatched `b`; [`SoError::NonFiniteInput`]
/// for `NaN`/`±Inf` entries; [`SoError::SingularMatrix`] if $Q$ has a non-positive diagonal, is
/// indefinite, or has a non-negative nullspace ray ($\ker(Q) \cap \mathbb{R}^n_{\ge 0} \neq \{0\}$);
/// or [`SoError::NumericalInstability`] if the true unscaled solution or objective exceeds `f64` range.
pub fn solve_log_barrier_qp(
    q: MatRef<'_, f64>,
    b: &[f64],
    config: &LogBarrierQpConfig,
) -> SoResult<LogBarrierQpResult> {
    // ------------------------------------------------------------------------
    // 1. Validation & Scale-Invariant Symmetry Guard
    // ------------------------------------------------------------------------
    let n = q.nrows();
    if n == 0 {
        return Err(SoError::InvalidInput(
            "solve_log_barrier_qp: matrix Q must be non-empty".to_owned(),
        ));
    }
    if q.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_log_barrier_qp Q square".to_owned(),
            expected: n,
            actual: q.ncols(),
        });
    }
    if b.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_log_barrier_qp b length".to_owned(),
            expected: n,
            actual: b.len(),
        });
    }
    validate_finite_mat("q", q)?;
    validate_finite_slice("b", b)?;
    config.validate()?;

    for (i, &bi) in b.iter().enumerate() {
        if bi <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "solve_log_barrier_qp: b[{i}] must be strictly positive, got {bi}"
            )));
        }
    }
    for i in 0..n {
        let qii = q[(i, i)];
        if qii <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "solve_log_barrier_qp: diagonal entry Q[{i},{i}] must be strictly positive, got {qii}"
            )));
        }
    }
    for i in 0..n {
        let sqrt_qii = q[(i, i)].sqrt();
        for j in (i + 1)..n {
            let scale = sqrt_qii * q[(j, j)].sqrt();
            let half_diff = (0.5 * q[(i, j)] - 0.5 * q[(j, i)]).abs();
            if half_diff > 0.5e-10 * scale {
                return Err(SoError::InvalidInput(format!(
                    "solve_log_barrier_qp: matrix Q is not symmetric at ({i}, {j})"
                )));
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Exact Even-Exponent Dyadic Equilibration
    // ------------------------------------------------------------------------
    let b_max = b.iter().copied().fold(0.0_f64, f64::max);
    let m_exp = pow2_exponent(b_max).div_euclid(2);
    let mut b_hat = vec![0.0_f64; n];
    for i in 0..n {
        let bh = scale_by_pow2_exp(b[i], -2 * m_exp);
        if !bh.is_finite() || bh <= 0.0 {
            return Err(SoError::NumericalInstability(
                "solve_log_barrier_qp: dynamic range of `b` exceeds IEEE-754 f64".to_owned(),
            ));
        }
        b_hat[i] = bh;
    }
    let b_hat_sum = neumaier_sum(&b_hat)?;

    let mut kappa = vec![0_i32; n];
    let mut q_hat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        kappa[i] = pow2_exponent(q[(i, i)]).div_euclid(2);
        q_hat[(i, i)] = scale_by_pow2_exp(q[(i, i)], -2 * kappa[i]);
    }
    for i in 0..n {
        let qii_h = q_hat[(i, i)];
        for j in (i + 1)..n {
            let avg = q[(i, j)].midpoint(q[(j, i)]);
            let val = scale_by_pow2_exp(avg, -(kappa[i] + kappa[j]));
            if !val.is_finite() || val.abs() > (qii_h * q_hat[(j, j)]).sqrt() * (1.0 + 1e-11) {
                return Err(SoError::SingularMatrix(
                    "solve_log_barrier_qp: matrix Q is indefinite".to_owned(),
                ));
            }
            q_hat[(i, j)] = val;
            q_hat[(j, i)] = val;
        }
    }

    // ------------------------------------------------------------------------
    // 3. SPD / PSD / Indefinite Spectral Classification on Q_hat
    // ------------------------------------------------------------------------
    let par = if n <= 256 { Par::Seq } else { Par::Auto };
    let is_strictly_spd = match CholeskySolver::factor_with_par(q_hat.as_ref(), par) {
        Ok(_) => true,
        Err(_) => {
            let eig = SymEigSolver::factor(q_hat.as_ref())?;
            let evals = eig.eigenvalues();
            let lmin = evals[0];
            let lmax = evals[n - 1];
            if !lmin.is_finite() || !lmax.is_finite() || lmax <= 0.0 || lmin < -1e-10 * lmax {
                return Err(SoError::SingularMatrix(
                    "solve_log_barrier_qp: matrix Q is indefinite".to_owned(),
                ));
            }
            if lmin < 0.0 {
                q_hat = eig.nearest_psd(0.0)?;
            }
            false
        }
    };

    // ------------------------------------------------------------------------
    // 4. Scale-Optimal Diagonal Initialization
    // ------------------------------------------------------------------------
    let mut u = vec![0.0_f64; n];
    for i in 0..n {
        u[i] = (b_hat[i] / q_hat[(i, i)]).sqrt();
    }
    let mut q_hat_y = vec![0.0_f64; n];
    mat_vec_mul_into(q_hat.as_ref(), &u, &mut q_hat_y)?;
    let u_q_u = compensated_dot(&u, &q_hat_y)?;
    if !u_q_u.is_finite() || u_q_u <= 1e-30 * b_hat_sum {
        return Err(SoError::SingularMatrix(
            "solve_log_barrier_qp: Q vanishes on positive orthant".to_owned(),
        ));
    }
    let init_scale = (b_hat_sum / u_q_u).sqrt();
    let mut y_hat: Vec<f64> = u.iter().map(|&ui| ui * init_scale).collect();
    mat_vec_mul_into(q_hat.as_ref(), &y_hat, &mut q_hat_y)?;

    // Pre-allocated solver scratch buffers (zero hot-loop heap allocations).
    let mut grad = vec![0.0_f64; n];
    let mut step = vec![0.0_f64; n];
    let mut y_trial = vec![0.0_f64; n];
    let mut qy_trial = vec![0.0_f64; n];
    let mut log_buf = vec![0.0_f64; n];
    let mut h_mat = Mat::<f64>::zeros(n, n);

    let (mut max_kkt_error, mut yqy) =
        eval_kkt(q_hat.as_ref(), &y_hat, &q_hat_y, &b_hat, b_hat_sum)?;
    let mut converged = max_kkt_error <= config.tol;
    let mut iterations: usize = 0;
    let mut used_ccd_fallback = false;

    // ------------------------------------------------------------------------
    // 5. Phase 1: Spinu Self-Concordant Damped Newton
    // ------------------------------------------------------------------------
    if !converged {
        for _ in 0..config.max_newton_iter {
            check_nullspace_recession(is_strictly_spd, &y_hat, yqy, b_hat_sum)?;
            let stepped = try_damped_newton_step(
                q_hat.as_ref(),
                &b_hat,
                par,
                &mut y_hat,
                &mut q_hat_y,
                &mut grad,
                &mut step,
                &mut y_trial,
                &mut qy_trial,
                &mut log_buf,
                &mut h_mat,
            )?;
            if !stepped {
                break;
            }
            iterations += 1;
            let (err, new_yqy) = eval_kkt(q_hat.as_ref(), &y_hat, &q_hat_y, &b_hat, b_hat_sum)?;
            max_kkt_error = err;
            yqy = new_yqy;
            check_nullspace_recession(is_strictly_spd, &y_hat, yqy, b_hat_sum)?;
            if max_kkt_error <= config.tol {
                converged = true;
                break;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 6. Phase 2: Roncalli Cancellation-Free CCD Fallback
    // ------------------------------------------------------------------------
    if !converged && config.max_ccd_iter > 0 {
        used_ccd_fallback = true;
        for sweep in 1..=config.max_ccd_iter {
            for i in 0..n {
                let qii = q_hat[(i, i)];
                let s_i = q_hat_y[i] - qii * y_hat[i];
                let disc = s_i.hypot(2.0 * (qii * b_hat[i]).sqrt());
                let y_new = if s_i >= 0.0 {
                    (2.0 * b_hat[i]) / (s_i + disc)
                } else {
                    (-s_i + disc) / (2.0 * qii)
                };
                if !y_new.is_finite() || y_new <= 0.0 {
                    if !is_strictly_spd {
                        return Err(SoError::SingularMatrix(
                            "solve_log_barrier_qp: singular PSD matrix Q has a non-negative nullspace ray (unbounded objective)"
                                .to_owned(),
                        ));
                    }
                    return Err(SoError::NumericalInstability(
                        "solve_log_barrier_qp: CCD update produced non-finite or non-positive iterate"
                            .to_owned(),
                    ));
                }
                let delta = y_new - y_hat[i];
                y_hat[i] = y_new;
                if let Some(col_slice) = q_hat
                    .as_ref()
                    .col(i)
                    .ok()
                    .and_then(|c| c.try_as_col_major_slice())
                {
                    axpy(delta, col_slice, &mut q_hat_y)?;
                } else {
                    for r in 0..n {
                        q_hat_y[r] += delta * q_hat[(r, i)];
                    }
                }
            }
            iterations += 1;

            if sweep.is_multiple_of(10) || sweep == config.max_ccd_iter {
                mat_vec_mul_into(q_hat.as_ref(), &y_hat, &mut q_hat_y)?;
            }

            // Periodic Newton acceleration every 50 CCD sweeps (disabled when max_newton_iter == 0).
            if config.max_newton_iter > 0 && sweep.is_multiple_of(50) {
                let _ = try_damped_newton_step(
                    q_hat.as_ref(),
                    &b_hat,
                    par,
                    &mut y_hat,
                    &mut q_hat_y,
                    &mut grad,
                    &mut step,
                    &mut y_trial,
                    &mut qy_trial,
                    &mut log_buf,
                    &mut h_mat,
                )?;
            }

            let (err, new_yqy) = eval_kkt(q_hat.as_ref(), &y_hat, &q_hat_y, &b_hat, b_hat_sum)?;
            max_kkt_error = err;
            yqy = new_yqy;
            check_nullspace_recession(is_strictly_spd, &y_hat, yqy, b_hat_sum)?;
            if max_kkt_error <= config.tol {
                // Recompute exact Q_hat * y_hat before declaring convergence.
                mat_vec_mul_into(q_hat.as_ref(), &y_hat, &mut q_hat_y)?;
                let (exact_err, _) = eval_kkt(q_hat.as_ref(), &y_hat, &q_hat_y, &b_hat, b_hat_sum)?;
                if exact_err <= config.tol {
                    converged = true;
                    break;
                }
            }
        }
    }

    // Ensure exact Q_hat * y_hat before final unscaling.
    mat_vec_mul_into(q_hat.as_ref(), &y_hat, &mut q_hat_y)?;
    let (final_err, final_yqy) = eval_kkt(q_hat.as_ref(), &y_hat, &q_hat_y, &b_hat, b_hat_sum)?;
    max_kkt_error = final_err;
    yqy = final_yqy;
    check_nullspace_recession(is_strictly_spd, &y_hat, yqy, b_hat_sum)?;

    // ------------------------------------------------------------------------
    // 7. Exact Overflow-Safe Unscaling
    // ------------------------------------------------------------------------
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let yi = scale_by_pow2_exp(y_hat[i], m_exp - kappa[i]);
        if !yi.is_finite() || yi <= 0.0 {
            return Err(SoError::NumericalInstability(
                "solve_log_barrier_qp: unscaled solution y overflowed or underflowed IEEE-754 f64"
                    .to_owned(),
            ));
        }
        y[i] = yi;
    }

    let e_max = y.iter().map(|&v| pow2_exponent(v)).max().unwrap_or(0);
    let y_shifted: Vec<f64> = y.iter().map(|&v| scale_by_pow2_exp(v, -e_max)).collect();
    let sum_shifted = neumaier_sum(&y_shifted)?;
    let weights: Vec<f64> = y_shifted.iter().map(|&v| v / sum_shifted).collect();

    let contributions: Vec<f64> = (0..n).map(|i| (y_hat[i] * q_hat_y[i]) / yqy).collect();

    let quad_term = scale_by_pow2_exp(0.5 * yqy, 2 * m_exp);
    for i in 0..n {
        let term = b[i] * (y_hat[i].ln() + ((m_exp - kappa[i]) as f64) * std::f64::consts::LN_2);
        if !term.is_finite() {
            return Err(SoError::NumericalInstability(
                "solve_log_barrier_qp: objective overflowed IEEE-754 f64".to_owned(),
            ));
        }
        log_buf[i] = term;
    }
    if !quad_term.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_log_barrier_qp: objective overflowed IEEE-754 f64".to_owned(),
        ));
    }
    let objective = quad_term - neumaier_sum(&log_buf)?;
    if !objective.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_log_barrier_qp: objective overflowed IEEE-754 f64".to_owned(),
        ));
    }

    let status = if converged {
        OptimStatus::Converged
    } else {
        OptimStatus::MaxIterations
    };

    Ok(LogBarrierQpResult {
        y,
        weights,
        contributions,
        objective,
        max_kkt_error,
        iterations,
        converged,
        used_ccd_fallback,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_linalg::{mat_from_row_major, mat_ref_row_major, mat_to_row_major};

    #[test]
    fn diagonal_exact_in_zero_iterations() {
        let d = [0.25, 4.0, 9.0, 16.0];
        let b = [1.0, 2.0, 3.0, 4.0];
        let q = Mat::from_fn(4, 4, |i, j| if i == j { d[i] } else { 0.0 });
        let res = solve_log_barrier_qp(q.as_ref(), &b, &LogBarrierQpConfig::default()).unwrap();
        assert!(res.converged);
        assert_eq!(res.iterations, 0);
        assert!(!res.used_ccd_fallback);
        assert!(res.max_kkt_error <= 1e-15);

        let y_exact: Vec<f64> = (0..4).map(|i| (b[i] / d[i]).sqrt()).collect();
        let y_sum: f64 = y_exact.iter().sum();
        let b_sum: f64 = b.iter().sum();
        for i in 0..4 {
            assert!((res.y[i] - y_exact[i]).abs() <= 1e-15);
            assert!((res.weights[i] - y_exact[i] / y_sum).abs() <= 1e-15);
            assert!((res.contributions[i] - b[i] / b_sum).abs() <= 1e-15);
        }
    }

    #[test]
    fn homogeneous_scaling_and_extreme_dyadic_conditioning() {
        let q_base = mat_from_row_major(
            &[
                1.0, 0.8, 0.4, //
                0.8, 1.0, 0.6, //
                0.4, 0.6, 1.0,
            ],
            3,
            3,
        )
        .unwrap();
        let b_base = [0.2, 0.3, 0.5];
        let cfg = LogBarrierQpConfig {
            tol: 1e-12,
            ..LogBarrierQpConfig::default()
        };
        let base = solve_log_barrier_qp(q_base.as_ref(), &b_base, &cfg).unwrap();
        assert!(base.converged);
        assert!(!base.used_ccd_fallback);
        assert!(base.max_kkt_error <= 1e-12);

        // Homogeneous scaling: (alpha = 2^400, beta = 2^-300) and non-dyadic (3.7, 0.19)
        for &(alpha, beta) in &[(2.0_f64.powi(400), 2.0_f64.powi(-300)), (3.7, 0.19)] {
            let q_s = Mat::from_fn(3, 3, |i, j| q_base[(i, j)] * alpha);
            let b_s: Vec<f64> = b_base.iter().map(|&v| v * beta).collect();
            let res = solve_log_barrier_qp(q_s.as_ref(), &b_s, &cfg).unwrap();
            assert!(res.converged);
            let y_ratio = (beta / alpha).sqrt();
            for i in 0..3 {
                assert!((res.weights[i] - base.weights[i]).abs() <= 1e-11);
                let rel_y = (res.y[i] - y_ratio * base.y[i]).abs() / (y_ratio * base.y[i]);
                assert!(rel_y <= 1e-10, "rel_y={rel_y:.3e}");
                assert!((res.contributions[i] - b_base[i]).abs() <= 1e-11);
            }
        }

        // Mixed extreme conditioning: Q = D C D with D = diag(2^-400, 1.0, 2^+400)
        let d_vec = [2.0_f64.powi(-400), 1.0, 2.0_f64.powi(400)];
        let q_mix = Mat::from_fn(3, 3, |i, j| {
            let cij = if i == j { 1.0 } else { 0.8 };
            (d_vec[i] * cij) * d_vec[j]
        });
        let b_mix = [1.0, 2.0, 5.0];
        let b_sum: f64 = b_mix.iter().sum();
        let res_mix = solve_log_barrier_qp(q_mix.as_ref(), &b_mix, &cfg).unwrap();
        assert!(res_mix.converged);
        assert!(res_mix.max_kkt_error <= 1e-11);
        for i in 0..3 {
            assert!((res_mix.contributions[i] - b_mix[i] / b_sum).abs() <= 1e-11);
        }
    }

    #[test]
    fn high_correlation_all_ones_psd_layout_and_permutation_invariance() {
        let cfg = LogBarrierQpConfig {
            tol: 1e-11,
            ..LogBarrierQpConfig::default()
        };
        let b = [0.1, 0.25, 0.15, 0.5];
        for &rho in &[0.99_f64, 0.999, 1.0] {
            let q = Mat::from_fn(4, 4, |i, j| if i == j { 1.0 } else { rho });
            let q_rm_buf = mat_to_row_major(q.as_ref());
            let q_rm = mat_ref_row_major(&q_rm_buf, 4, 4).unwrap();

            let res_cm = solve_log_barrier_qp(q.as_ref(), &b, &cfg).unwrap();
            let res_rm = solve_log_barrier_qp(q_rm, &b, &cfg).unwrap();
            assert!(res_cm.converged, "rho={rho} failed");
            assert!(res_cm.max_kkt_error <= 1e-11);
            for i in 0..4 {
                assert!((res_cm.y[i] - res_rm.y[i]).abs() <= 1e-13);
                assert!((res_cm.weights[i] - res_rm.weights[i]).abs() <= 1e-13);
                assert!((res_cm.contributions[i] - b[i]).abs() <= 1e-11);
            }
            if (rho - 1.0).abs() < 1e-15 {
                // For Q = 1 1^T, w_i = b_i / sum(b) analytically!
                for i in 0..4 {
                    assert!((res_cm.weights[i] - b[i]).abs() <= 1e-11);
                }
            }
        }

        // Coordinate permutation invariance
        let q = mat_from_row_major(
            &[
                2.0, 0.5, -0.2, 0.3, //
                0.5, 1.5, 0.4, -0.1, //
                -0.2, 0.4, 3.0, 0.7, //
                0.3, -0.1, 0.7, 1.2,
            ],
            4,
            4,
        )
        .unwrap();
        let base = solve_log_barrier_qp(q.as_ref(), &b, &cfg).unwrap();
        let perm = [2, 0, 3, 1];
        let q_p = Mat::from_fn(4, 4, |i, j| q[(perm[i], perm[j])]);
        let b_p: Vec<f64> = perm.iter().map(|&p| b[p]).collect();
        let res_p = solve_log_barrier_qp(q_p.as_ref(), &b_p, &cfg).unwrap();
        assert!(res_p.converged);
        for (i, &orig) in perm.iter().enumerate() {
            assert!((res_p.y[i] - base.y[orig]).abs() <= 1e-12);
            assert!((res_p.weights[i] - base.weights[orig]).abs() <= 1e-12);
            assert!((res_p.contributions[i] - base.contributions[orig]).abs() <= 1e-12);
        }
    }

    #[test]
    fn ccd_only_cancellation_free_root_and_negative_traps() {
        // 5(a): Singular PSD with positive nullspace ray [[1, -1], [-1, 1]] MUST return SingularMatrix
        let q_null = mat_from_row_major(&[1.0, -1.0, -1.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            solve_log_barrier_qp(q_null.as_ref(), &[0.5, 0.5], &LogBarrierQpConfig::default()),
            Err(SoError::SingularMatrix(_))
        ));
        // Also asymmetric b = [0.2, 0.8] where initial u^T Q u > 0 must still fail closed!
        assert!(matches!(
            solve_log_barrier_qp(q_null.as_ref(), &[0.2, 0.8], &LogBarrierQpConfig::default()),
            Err(SoError::SingularMatrix(_))
        ));

        // 5(b): CCD-only mode with huge s_i / sqrt(q_ii * b_i) ~ 1e10
        let q_ccd = mat_from_row_major(&[1.0, 0.5, 0.5, 1.0], 2, 2).unwrap();
        let b_ccd = [1e-20_f64, 1.0];
        let cfg_ccd = LogBarrierQpConfig {
            tol: 1e-11,
            max_newton_iter: 0,
            max_ccd_iter: 5_000,
        };
        let res_ccd = solve_log_barrier_qp(q_ccd.as_ref(), &b_ccd, &cfg_ccd).unwrap();
        assert!(res_ccd.converged);
        assert!(res_ccd.used_ccd_fallback);
        assert!(res_ccd.max_kkt_error <= 1e-11);
        let res_newton =
            solve_log_barrier_qp(q_ccd.as_ref(), &b_ccd, &LogBarrierQpConfig::default()).unwrap();
        assert!(res_newton.converged);
        for i in 0..2 {
            let rel = (res_ccd.y[i] - res_newton.y[i]).abs() / res_newton.y[i];
            assert!(rel <= 1e-10, "CCD vs Newton rel diff at {i}: {rel:.3e}");
        }

        // 5(c): Asymmetric, non-positive diagonal, indefinite, non-positive b, NaN/Inf
        let q_asym = mat_from_row_major(&[1.0, 0.5, 0.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            solve_log_barrier_qp(q_asym.as_ref(), &[0.5, 0.5], &LogBarrierQpConfig::default()),
            Err(SoError::InvalidInput(_))
        ));
        let q_neg_diag = mat_from_row_major(&[0.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            solve_log_barrier_qp(
                q_neg_diag.as_ref(),
                &[0.5, 0.5],
                &LogBarrierQpConfig::default()
            ),
            Err(SoError::SingularMatrix(_))
        ));
        let q_indef = mat_from_row_major(&[1.0, 2.0, 2.0, 1.0], 2, 2).unwrap();
        assert!(matches!(
            solve_log_barrier_qp(
                q_indef.as_ref(),
                &[0.5, 0.5],
                &LogBarrierQpConfig::default()
            ),
            Err(SoError::SingularMatrix(_))
        ));
        let q_id = Mat::<f64>::identity(2, 2);
        assert!(matches!(
            solve_log_barrier_qp(q_id.as_ref(), &[0.0, 0.5], &LogBarrierQpConfig::default()),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            solve_log_barrier_qp(
                q_id.as_ref(),
                &[f64::NAN, 0.5],
                &LogBarrierQpConfig::default()
            ),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut q_inf = q_id.clone();
        q_inf[(0, 1)] = f64::INFINITY;
        assert!(matches!(
            solve_log_barrier_qp(q_inf.as_ref(), &[0.5, 0.5], &LogBarrierQpConfig::default()),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn phase_c_regressions_sign_cancellation_and_objective_overflow() {
        // S3: Strictly SPD 3x3 with off-diagonal sign cancellation and tiny b_0 = 1e-28
        // must converge cleanly in Newton without falling back to CCD.
        let q_cancel = mat_from_row_major(
            &[
                1.0, 0.6, -0.6, //
                0.6, 1.0, -0.5, //
                -0.6, -0.5, 1.0,
            ],
            3,
            3,
        )
        .unwrap();
        let b_cancel = [1e-28_f64, 1.0, 1.0 + 1e-8];
        let res =
            solve_log_barrier_qp(q_cancel.as_ref(), &b_cancel, &LogBarrierQpConfig::default())
                .unwrap();
        assert!(res.converged);
        assert!(!res.used_ccd_fallback);
        assert!(res.iterations <= 30, "iterations={}", res.iterations);
        assert!(res.max_kkt_error <= 1e-10);

        // S4: Finite extreme b = [1e308, 1e308] whose true objective overflows f64
        // must return NumericalInstability (not NonFiniteInput).
        let q_id = Mat::<f64>::identity(2, 2);
        assert!(matches!(
            solve_log_barrier_qp(
                q_id.as_ref(),
                &[1e308, 1e308],
                &LogBarrierQpConfig::default()
            ),
            Err(SoError::NumericalInstability(_))
        ));
    }
}
