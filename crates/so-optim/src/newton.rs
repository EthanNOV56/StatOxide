//! Second-order and nonlinear least-squares solvers: Trust-Region Newton-CG
//! (Steihaug–Toint truncated CG handling negative curvature) and Levenberg–Marquardt
//! (Madsen–Nielsen–Tingleff damping with QR-augmented linear solves).

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::{ColPivQrSolver, Mat, col_ref_from_slice, col_to_vec, l2_norm};

use crate::traits::{
    OptimConfig, OptimResult, OptimStatus, TwiceDiffObjective, inf_norm, validate_x0, vec_dot,
};

/// Configuration for Trust-Region Newton-CG (`minimize_trust_region_ncg`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrustRegionConfig {
    /// Outer stopping tolerances and iteration budget.
    pub optim: OptimConfig,
    /// Initial trust-region radius $\Delta_0 > 0$ (default `1.0`).
    pub initial_radius: f64,
    /// Maximum trust-region radius $\Delta_{\max} \ge \Delta_0$ (default `100.0`).
    pub max_radius: f64,
    /// Step acceptance threshold $\eta \in (0, 0.25)$ (default `0.15`).
    pub eta: f64,
    /// Maximum inner Steihaug–Toint CG iterations per outer step (`None` -> `max(2 * dim, 20)`).
    pub cg_max_iter: Option<usize>,
}

impl Default for TrustRegionConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig::default(),
            initial_radius: 1.0,
            max_radius: 100.0,
            eta: 0.15,
            cg_max_iter: None,
        }
    }
}

impl TrustRegionConfig {
    /// Validate trust-region configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        validate_positive("TrustRegionConfig::initial_radius", self.initial_radius)?;
        validate_positive("TrustRegionConfig::max_radius", self.max_radius)?;
        if self.initial_radius > self.max_radius {
            return Err(SoError::InvalidInput(format!(
                "initial_radius ({}) exceeds max_radius ({})",
                self.initial_radius, self.max_radius
            )));
        }
        validate_positive("TrustRegionConfig::eta", self.eta)?;
        if self.eta >= 0.25 {
            return Err(SoError::InvalidInput(format!(
                "TrustRegionConfig::eta must lie in (0, 0.25), got {}",
                self.eta
            )));
        }
        if let Some(cg_max) = self.cg_max_iter
            && cg_max == 0
        {
            return Err(SoError::InvalidInput(
                "TrustRegionConfig::cg_max_iter must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Positive root $\tau \ge 0$ of $\|z + \tau d\|_2^2 = \Delta^2$ using cancellation-free quadratic branches.
fn positive_boundary_step(z: &[f64], d: &[f64], radius: f64) -> f64 {
    let a = vec_dot(d, d);
    if a <= 0.0 {
        return 0.0;
    }
    let b = vec_dot(z, d);
    let c = vec_dot(z, z) - radius * radius;
    let disc = (b * b - a * c).max(0.0).sqrt();
    if b <= 0.0 {
        (-b + disc) / a
    } else if b + disc > 0.0 {
        (-c).max(0.0) / (b + disc)
    } else {
        0.0
    }
}

struct SteihaugResult {
    p: Vec<f64>,
    hp: Vec<f64>,
    hit_boundary: bool,
}

/// Solve $\min_{\|p\|_2 \le \Delta} g^\top p + \frac{1}{2} p^\top H p$ approximately via
/// Steihaug–Toint truncated CG (Nocedal & Wright Algorithm 7.2).
fn steihaug_toint_cg<M>(
    g: &[f64],
    radius: f64,
    cg_max_iter: usize,
    mut apply_h: M,
) -> SoResult<SteihaugResult>
where
    M: FnMut(&[f64], &mut [f64]) -> SoResult<()>,
{
    let n = g.len();
    let g_norm = l2_norm(g);
    let tol = (0.5_f64.min(g_norm.sqrt())) * g_norm;

    let mut z = vec![0.0_f64; n];
    let mut r = g.to_vec();
    let mut d: Vec<f64> = r.iter().map(|&ri| -ri).collect();
    let mut hd = vec![0.0_f64; n];
    let mut hz = vec![0.0_f64; n];

    let mut r_sq = vec_dot(&r, &r);
    if r_sq.sqrt() <= tol {
        return Ok(SteihaugResult {
            p: z,
            hp: hz,
            hit_boundary: false,
        });
    }

    for _ in 0..cg_max_iter {
        apply_h(&d, &mut hd)?;
        let d_hd = vec_dot(&d, &hd);

        // Negative or zero curvature: follow direction directly to trust-region boundary
        if d_hd <= 0.0 {
            let tau = positive_boundary_step(&z, &d, radius);
            for ((zi, &di), (hzi, &hdi)) in
                z.iter_mut().zip(d.iter()).zip(hz.iter_mut().zip(hd.iter()))
            {
                *zi += tau * di;
                *hzi += tau * hdi;
            }
            return Ok(SteihaugResult {
                p: z,
                hp: hz,
                hit_boundary: true,
            });
        }

        let alpha = r_sq / d_hd;

        // Check if z + alpha * d crosses trust-region boundary
        let mut z_next_sq = 0.0_f64;
        for (&zi, &di) in z.iter().zip(d.iter()) {
            let val = zi + alpha * di;
            z_next_sq += val * val;
        }
        if z_next_sq.sqrt() >= radius {
            let tau = positive_boundary_step(&z, &d, radius);
            for ((zi, &di), (hzi, &hdi)) in
                z.iter_mut().zip(d.iter()).zip(hz.iter_mut().zip(hd.iter()))
            {
                *zi += tau * di;
                *hzi += tau * hdi;
            }
            return Ok(SteihaugResult {
                p: z,
                hp: hz,
                hit_boundary: true,
            });
        }

        for (((zi, &di), (hzi, &hdi)), ri) in z
            .iter_mut()
            .zip(d.iter())
            .zip(hz.iter_mut().zip(hd.iter()))
            .zip(r.iter_mut())
        {
            *zi += alpha * di;
            *hzi += alpha * hdi;
            *ri += alpha * hdi;
        }

        let r_next_sq = vec_dot(&r, &r);
        if r_next_sq.sqrt() <= tol {
            return Ok(SteihaugResult {
                p: z,
                hp: hz,
                hit_boundary: false,
            });
        }

        let beta = r_next_sq / r_sq;
        for (di, &ri) in d.iter_mut().zip(r.iter()) {
            *di = -ri + beta * (*di);
        }
        r_sq = r_next_sq;
    }

    Ok(SteihaugResult {
        p: z,
        hp: hz,
        hit_boundary: false,
    })
}

/// Minimize a twice-differentiable objective via Trust-Region Newton-CG (Steihaug–Toint
/// truncated CG subproblem solver).
///
/// Safely handles indefinite Hessians and negative curvature directions without requiring
/// positive definiteness, making it robust for non-convex MLE, survival partial likelihoods,
/// and MAP estimation. Uses `obj.hvp` directly when `obj.has_custom_hvp()` is `true`, and
/// otherwise caches `obj.hessian(x)` once per accepted iterate.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] for invalid `x0` or
/// `config`, or [`SoError::NumericalInstability`] if the initial evaluation is non-finite.
pub fn minimize_trust_region_ncg<F: TwiceDiffObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    config: &TrustRegionConfig,
) -> SoResult<OptimResult> {
    validate_x0(x0)?;
    config.validate()?;

    let n = x0.len();
    let cg_max = config.cg_max_iter.unwrap_or_else(|| (2 * n).max(20));

    let mut x = x0.to_vec();
    let mut g = vec![0.0_f64; n];
    let mut f = obj.value_and_grad(&x, &mut g)?;
    let mut n_evals = 1usize;

    if !f.is_finite() || !g.iter().all(|v| v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "minimize_trust_region_ncg: non-finite value or gradient at x0".to_owned(),
        ));
    }

    let mut radius = config.initial_radius;
    let mut x_trial = vec![0.0_f64; n];
    let mut cached_hess: Option<Mat<f64>> = None;
    let use_custom_hvp = obj.has_custom_hvp();

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;

    for iter in 0..config.optim.max_iter {
        let g_inf = inf_norm(&g);
        if g_inf <= config.optim.grad_tol {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        if !use_custom_hvp && cached_hess.is_none() {
            let h = obj.hessian(&x)?;
            if h.nrows() != n || h.ncols() != n {
                return Err(SoError::DimensionMismatch {
                    context: "minimize_trust_region_ncg hessian".to_owned(),
                    expected: n,
                    actual: if h.nrows() != n { h.nrows() } else { h.ncols() },
                });
            }
            cached_hess = Some(h);
        }

        let sub = if use_custom_hvp {
            steihaug_toint_cg(&g, radius, cg_max, |v, out| obj.hvp(&x, v, out))?
        } else {
            let Some(h_ref) = cached_hess.as_ref() else {
                return Err(SoError::NumericalInstability(
                    "missing cached Hessian in trust-region solver".to_owned(),
                ));
            };
            steihaug_toint_cg(&g, radius, cg_max, |v, out| {
                so_linalg::mat_vec_mul_into(h_ref.as_ref(), v, out)?;
                Ok(())
            })?
        };

        let p_norm = l2_norm(&sub.p);
        let pred = -(vec_dot(&g, &sub.p) + 0.5 * vec_dot(&sub.p, &sub.hp));

        for ((xt, &xi), &pi) in x_trial.iter_mut().zip(x.iter()).zip(sub.p.iter()) {
            *xt = xi + pi;
        }

        n_evals += 1;
        let rho = match obj.value(&x_trial) {
            Ok(f_trial) if f_trial.is_finite() && pred > 0.0 => (f - f_trial) / pred,
            _ => f64::NEG_INFINITY,
        };

        if rho < 0.25 {
            radius = 0.25 * p_norm.min(radius);
        } else if rho > 0.75 && sub.hit_boundary {
            radius = (2.0 * radius).min(config.max_radius);
        }

        if rho > config.eta {
            x.copy_from_slice(&x_trial);
            f = obj.value_and_grad(&x, &mut g)?;
            n_evals += 1;
            cached_hess = None;

            if !f.is_finite() || !g.iter().all(|v| v.is_finite()) {
                return Err(SoError::NumericalInstability(
                    "minimize_trust_region_ncg: non-finite gradient at accepted step".to_owned(),
                ));
            }
            if inf_norm(&g) <= config.optim.grad_tol {
                status = OptimStatus::Converged;
                break;
            }
        } else if radius <= 1e-15 * l2_norm(&x).max(1.0) {
            status = OptimStatus::Stagnated;
            break;
        }
    }

    let grad_norm = inf_norm(&g);
    Ok(OptimResult {
        x,
        value: f,
        grad: Some(g),
        grad_norm,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian: None,
    })
}

// ============================================================================
// Levenberg-Marquardt nonlinear least squares
// ============================================================================

/// Vector-valued residual objective $r: \mathbb{R}^p \to \mathbb{R}^m$ for nonlinear
/// least-squares minimization $\min_x \frac{1}{2} \|r(x)\|_2^2$.
pub trait LeastSquaresObjective {
    /// Number of residual components $m$.
    fn residual_len(&self) -> usize;

    /// Evaluate the residual vector $r(x)$ into `out` (`out.len() == self.residual_len()`).
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] on invalid inputs or domain errors.
    fn residuals(&self, x: &[f64], out: &mut [f64]) -> SoResult<()>;

    /// Evaluate the $m \times p$ Jacobian matrix $J_{ij}(x) = \partial r_i(x) / \partial x_j$.
    ///
    /// The default implementation computes a scale-adaptive central-difference Jacobian
    /// using step $h_j = \varepsilon_{\text{mach}}^{1/3} \max(1, |x_j|)$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`LeastSquaresObjective::residuals`] or returns
    /// [`SoError::NumericalInstability`] if finite differences produce non-finite entries.
    fn jacobian(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        let m = self.residual_len();
        let p = x.len();
        let mut jac = Mat::<f64>::zeros(m, p);
        let mut work = x.to_vec();
        let mut r_plus = vec![0.0_f64; m];
        let mut r_minus = vec![0.0_f64; m];
        let scale = f64::EPSILON.cbrt();

        for j in 0..p {
            let xj = x[j];
            let hj = scale * xj.abs().max(1.0);
            let xp = xj + hj;
            let xm = xj - hj;
            let span = xp - xm;

            work[j] = xp;
            self.residuals(&work, &mut r_plus)?;
            work[j] = xm;
            self.residuals(&work, &mut r_minus)?;
            work[j] = xj;

            for i in 0..m {
                let deriv = (r_plus[i] - r_minus[i]) / span;
                if !deriv.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "finite-difference Jacobian produced non-finite entry at ({i}, {j})"
                    )));
                }
                jac[(i, j)] = deriv;
            }
        }
        Ok(jac)
    }
}

/// Configuration for the Levenberg–Marquardt nonlinear least-squares solver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevenbergMarquardtConfig {
    /// Stopping tolerances and iteration budget.
    pub optim: OptimConfig,
    /// Initial damping scale $\tau > 0$ multiplied by $\max_j (J^\top J)_{jj}$ (default `1e-3`).
    pub initial_damping: f64,
    /// Minimum damping floor $\lambda_{\min} > 0$ (default `1e-12`).
    pub min_damping: f64,
    /// Maximum damping cap $\lambda_{\max}$ (default `1e12`).
    pub max_damping: f64,
}

impl Default for LevenbergMarquardtConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig::default(),
            initial_damping: 1e-3,
            min_damping: 1e-12,
            max_damping: 1e12,
        }
    }
}

impl LevenbergMarquardtConfig {
    /// Validate Levenberg–Marquardt configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        validate_positive(
            "LevenbergMarquardtConfig::initial_damping",
            self.initial_damping,
        )?;
        validate_positive("LevenbergMarquardtConfig::min_damping", self.min_damping)?;
        validate_positive("LevenbergMarquardtConfig::max_damping", self.max_damping)?;
        if self.min_damping > self.max_damping {
            return Err(SoError::InvalidInput(format!(
                "min_damping ({}) exceeds max_damping ({})",
                self.min_damping, self.max_damping
            )));
        }
        Ok(())
    }
}

/// Minimize $\frac{1}{2} \|r(x)\|_2^2$ via Levenberg–Marquardt with Nielsen's smooth
/// damping update and QR-augmented damped Gauss–Newton solves (avoiding normal-equation
/// condition-number squaring).
///
/// Populates [`OptimResult::inv_hessian`] with the Gauss–Newton covariance backbone
/// $(J^\top J)^+$ computed directly via `ColPivQrSolver::xtx_pinv()`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if inputs or config
/// are invalid, [`SoError::DimensionMismatch`] if Jacobian shape does not match `(m, p)`,
/// or [`SoError::NumericalInstability`] on non-finite initial residuals.
pub fn minimize_levenberg_marquardt<F: LeastSquaresObjective + ?Sized>(
    obj: &F,
    x0: &[f64],
    config: &LevenbergMarquardtConfig,
) -> SoResult<OptimResult> {
    validate_x0(x0)?;
    config.validate()?;

    let m = obj.residual_len();
    let p = x0.len();
    if m == 0 {
        return Err(SoError::InvalidInput(
            "LeastSquaresObjective::residual_len must be at least 1".to_owned(),
        ));
    }

    let mut x = x0.to_vec();
    let mut r = vec![0.0_f64; m];
    obj.residuals(&x, &mut r)?;
    validate_finite_slice("residuals(x0)", &r)?;
    let mut n_evals = 1usize;

    let mut f = 0.5 * vec_dot(&r, &r);
    let mut jac = obj.jacobian(&x)?;
    if jac.nrows() != m || jac.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "LeastSquaresObjective::jacobian".to_owned(),
            expected: m,
            actual: if jac.nrows() != m {
                jac.nrows()
            } else {
                jac.ncols()
            },
        });
    }

    let mut g = vec![0.0_f64; p];
    so_linalg::mat_vec_mul_into(jac.as_ref().transpose(), &r, &mut g)?;

    // Initialize lambda = initial_damping * max_j (J^T J)_{jj}
    let mut max_diag = 0.0_f64;
    for j in 0..p {
        let mut col_sq = 0.0_f64;
        for i in 0..m {
            let v = jac[(i, j)];
            col_sq += v * v;
        }
        max_diag = max_diag.max(col_sq);
    }
    let mut lambda =
        (config.initial_damping * max_diag.max(1.0)).clamp(config.min_damping, config.max_damping);
    let mut nu = 2.0_f64;

    let mut aug_a = Mat::<f64>::zeros(m + p, p);
    let mut aug_b = vec![0.0_f64; m + p];
    let mut x_trial = vec![0.0_f64; p];
    let mut r_trial = vec![0.0_f64; m];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;

    for iter in 0..config.optim.max_iter {
        if inf_norm(&g) <= config.optim.grad_tol {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        // Solve [J; sqrt(lambda) I] step = [-r; 0] via ColPivQrSolver
        let sqrt_lam = lambda.sqrt();
        for j in 0..p {
            for i in 0..m {
                aug_a[(i, j)] = jac[(i, j)];
            }
            for i in 0..p {
                aug_a[(m + i, j)] = if i == j { sqrt_lam } else { 0.0 };
            }
        }
        for (slot, &ri) in aug_b[..m].iter_mut().zip(r.iter()) {
            *slot = -ri;
        }
        aug_b[m..].fill(0.0);

        let qr = ColPivQrSolver::factor(aug_a.as_ref(), None)?;
        let step_col = qr.solve_ls(col_ref_from_slice(&aug_b))?;
        let step = col_to_vec(step_col.as_ref());

        let step_norm = l2_norm(&step);
        if step_norm <= config.optim.x_tol * (l2_norm(&x) + config.optim.x_tol) {
            status = OptimStatus::Converged;
            break;
        }

        // Predicted reduction = 0.5 * (lambda * ||p||^2 - g^T p)
        let pred = 0.5 * (lambda * step_norm * step_norm - vec_dot(&g, &step));

        for ((xt, &xi), &si) in x_trial.iter_mut().zip(x.iter()).zip(step.iter()) {
            *xt = xi + si;
        }

        n_evals += 1;
        let trial_ok =
            obj.residuals(&x_trial, &mut r_trial).is_ok() && r_trial.iter().all(|v| v.is_finite());

        let rho = if trial_ok && pred > 0.0 {
            let f_trial = 0.5 * vec_dot(&r_trial, &r_trial);
            if f_trial.is_finite() {
                (f - f_trial) / pred
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NEG_INFINITY
        };

        if rho > 0.0 {
            x.copy_from_slice(&x_trial);
            r.copy_from_slice(&r_trial);
            f = 0.5 * vec_dot(&r, &r);
            jac = obj.jacobian(&x)?;
            so_linalg::mat_vec_mul_into(jac.as_ref().transpose(), &r, &mut g)?;

            // Nielsen smooth damping update
            let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            lambda = (lambda * factor).max(config.min_damping);
            nu = 2.0;

            if inf_norm(&g) <= config.optim.grad_tol {
                status = OptimStatus::Converged;
                break;
            }
        } else {
            lambda = (lambda * nu).min(config.max_damping);
            nu *= 2.0;
            if lambda >= config.max_damping && nu > 1e12 {
                status = OptimStatus::Stagnated;
                break;
            }
        }
    }

    let inv_hessian = ColPivQrSolver::factor(jac.as_ref(), None)
        .ok()
        .and_then(|qr| qr.xtx_pinv().ok());

    let grad_norm = inf_norm(&g);
    Ok(OptimResult {
        x,
        value: f,
        grad: Some(g),
        grad_norm,
        iterations,
        n_evals,
        converged: status == OptimStatus::Converged,
        status,
        inv_hessian,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{DiffObjective, ScalarObjective};

    struct Rosenbrock;

    impl ScalarObjective for Rosenbrock {
        fn value(&self, x: &[f64]) -> SoResult<f64> {
            let mut sum = 0.0;
            for i in 0..(x.len() - 1) {
                let a = 1.0 - x[i];
                let b = x[i + 1] - x[i] * x[i];
                sum += a * a + 100.0 * b * b;
            }
            Ok(sum)
        }
    }

    impl DiffObjective for Rosenbrock {
        fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
            grad.fill(0.0);
            let mut sum = 0.0;
            for i in 0..(x.len() - 1) {
                let a = 1.0 - x[i];
                let b = x[i + 1] - x[i] * x[i];
                sum += a * a + 100.0 * b * b;
                grad[i] += -2.0 * a - 400.0 * x[i] * b;
                grad[i + 1] += 200.0 * b;
            }
            Ok(sum)
        }
    }

    impl TwiceDiffObjective for Rosenbrock {
        fn hessian(&self, x: &[f64]) -> SoResult<Mat<f64>> {
            let n = x.len();
            let mut h = Mat::<f64>::zeros(n, n);
            for i in 0..(n - 1) {
                h[(i, i)] += 2.0 - 400.0 * x[i + 1] + 1200.0 * x[i] * x[i];
                h[(i, i + 1)] += -400.0 * x[i];
                h[(i + 1, i)] += -400.0 * x[i];
                h[(i + 1, i + 1)] += 200.0;
            }
            Ok(h)
        }
    }

    struct ExpDecayNls {
        t: Vec<f64>,
        y: Vec<f64>,
    }

    impl LeastSquaresObjective for ExpDecayNls {
        fn residual_len(&self) -> usize {
            self.t.len()
        }

        fn residuals(&self, params: &[f64], out: &mut [f64]) -> SoResult<()> {
            // Model: a * exp(-b * t) + c
            let (a, b, c) = (params[0], params[1], params[2]);
            for ((slot, &ti), &yi) in out.iter_mut().zip(self.t.iter()).zip(self.y.iter()) {
                *slot = a * (-b * ti).exp() + c - yi;
            }
            Ok(())
        }

        fn jacobian(&self, params: &[f64]) -> SoResult<Mat<f64>> {
            let (a, b) = (params[0], params[1]);
            let m = self.t.len();
            let mut j = Mat::<f64>::zeros(m, 3);
            for (i, &ti) in self.t.iter().enumerate() {
                let e = (-b * ti).exp();
                j[(i, 0)] = e;
                j[(i, 1)] = -a * ti * e;
                j[(i, 2)] = 1.0;
            }
            Ok(j)
        }
    }

    #[test]
    fn trust_region_ncg_solves_2d_and_10d_rosenbrock_and_escapes_saddle() {
        let cfg = TrustRegionConfig {
            optim: OptimConfig {
                max_iter: 500,
                grad_tol: 1e-11,
                f_tol: 1e-15,
                x_tol: 1e-15,
            },
            ..TrustRegionConfig::default()
        };

        let r2 = minimize_trust_region_ncg(&Rosenbrock, &[-1.2, 1.0], &cfg).unwrap();
        assert!(r2.converged, "status={:?}, g={}", r2.status, r2.grad_norm);
        assert!((r2.x[0] - 1.0).abs() < 1e-10);
        assert!((r2.x[1] - 1.0).abs() < 1e-10);

        let x0_10 = vec![-1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0, -1.2, 1.0];
        let r10 = minimize_trust_region_ncg(&Rosenbrock, &x0_10, &cfg).unwrap();
        assert!(
            r10.converged,
            "status={:?}, g={}",
            r10.status, r10.grad_norm
        );
        for &xi in &r10.x {
            assert!((xi - 1.0).abs() < 1e-10, "x={:?}", r10.x);
        }

        // Negative-curvature double-well escape: f(x, y) = 0.25 x^4 - 0.5 x^2 + 0.5 y^2
        struct DoubleWell;
        impl ScalarObjective for DoubleWell {
            fn value(&self, x: &[f64]) -> SoResult<f64> {
                Ok(0.25 * x[0].powi(4) - 0.5 * x[0].powi(2) + 0.5 * x[1].powi(2))
            }
        }
        impl DiffObjective for DoubleWell {
            fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                grad[0] = x[0].powi(3) - x[0];
                grad[1] = x[1];
                self.value(x)
            }
        }
        impl TwiceDiffObjective for DoubleWell {
            fn hessian(&self, x: &[f64]) -> SoResult<Mat<f64>> {
                let mut h = Mat::<f64>::zeros(2, 2);
                h[(0, 0)] = 3.0 * x[0] * x[0] - 1.0;
                h[(1, 1)] = 1.0;
                Ok(h)
            }
        }
        let r_dw = minimize_trust_region_ncg(&DoubleWell, &[1e-5, 1.0], &cfg).unwrap();
        assert!(r_dw.converged);
        assert!((r_dw.x[0].abs() - 1.0).abs() < 1e-10, "x={:?}", r_dw.x);
        assert!(r_dw.x[1].abs() < 1e-10);

        // Logistic MLE with exact analytic Hessian
        struct LogisticTwice {
            x: Vec<[f64; 2]>,
            y: Vec<f64>,
        }
        impl ScalarObjective for LogisticTwice {
            fn value(&self, b: &[f64]) -> SoResult<f64> {
                let mut nll = 0.0;
                for (row, &yi) in self.x.iter().zip(self.y.iter()) {
                    let eta = row[0] * b[0] + row[1] * b[1];
                    let sp = if eta > 0.0 {
                        eta + (-eta).exp().ln_1p()
                    } else {
                        eta.exp().ln_1p()
                    };
                    nll += sp - yi * eta;
                }
                Ok(nll)
            }
        }
        impl DiffObjective for LogisticTwice {
            fn value_and_grad(&self, b: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                grad.fill(0.0);
                for (row, &yi) in self.x.iter().zip(self.y.iter()) {
                    let eta = row[0] * b[0] + row[1] * b[1];
                    let p = 1.0 / (1.0 + (-eta).exp());
                    grad[0] += (p - yi) * row[0];
                    grad[1] += (p - yi) * row[1];
                }
                self.value(b)
            }
        }
        impl TwiceDiffObjective for LogisticTwice {
            fn hessian(&self, b: &[f64]) -> SoResult<Mat<f64>> {
                let mut h = Mat::<f64>::zeros(2, 2);
                for row in &self.x {
                    let eta = row[0] * b[0] + row[1] * b[1];
                    let p = 1.0 / (1.0 + (-eta).exp());
                    let w = p * (1.0 - p);
                    h[(0, 0)] += w * row[0] * row[0];
                    h[(0, 1)] += w * row[0] * row[1];
                    h[(1, 0)] += w * row[1] * row[0];
                    h[(1, 1)] += w * row[1] * row[1];
                }
                Ok(h)
            }
        }
        let logit = LogisticTwice {
            x: vec![
                [1.0, -2.0],
                [1.0, -1.5],
                [1.0, -1.0],
                [1.0, -0.5],
                [1.0, 0.0],
                [1.0, 0.5],
                [1.0, 1.0],
                [1.0, 1.5],
                [1.0, 2.0],
                [1.0, 2.5],
            ],
            y: vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        };
        let r_mle = minimize_trust_region_ncg(&logit, &[0.0, 0.0], &cfg).unwrap();
        assert!(r_mle.converged);
        assert!(r_mle.grad_norm < 1e-11);
    }

    #[test]
    fn levenberg_marquardt_recovers_exponential_decay_parameters() {
        let true_p = [2.5_f64, 0.7_f64, 0.3_f64];
        let t: Vec<f64> = (0..25).map(|i| (i as f64) * 0.25).collect();
        let y: Vec<f64> = t
            .iter()
            .map(|&ti| true_p[0] * (-true_p[1] * ti).exp() + true_p[2])
            .collect();

        let nls = ExpDecayNls { t, y };
        let cfg = LevenbergMarquardtConfig {
            optim: OptimConfig {
                max_iter: 200,
                grad_tol: 1e-12,
                f_tol: 1e-15,
                x_tol: 1e-13,
            },
            ..LevenbergMarquardtConfig::default()
        };

        let res = minimize_levenberg_marquardt(&nls, &[1.0, 0.2, 0.0], &cfg).unwrap();
        assert!(
            res.converged,
            "status={:?}, g={}",
            res.status, res.grad_norm
        );
        for (est, truth) in res.x.iter().zip(true_p.iter()) {
            assert!((est - truth).abs() < 1e-10, "est={:?}", res.x);
        }
        assert!(res.value < 1e-22);
        assert!(res.inv_hessian.is_some());
    }
}
