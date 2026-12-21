//! Generic step-halving Iteratively Reweighted Least Squares (IRLS) engine
//! for Generalized Linear Models (GLM) and quasi-likelihood estimators.
//!
//! Accelerates well-conditioned weighted least-squares subproblems via a condition-guarded,
//! diagonally equilibrated weighted Gram + [`so_linalg::CholeskySolver`] fast path using
//! zero-allocation [`so_linalg::ProductWorkspace::weighted_into`] (no $n \times p$ $\sqrt{W} X$
//! materialization), with exact cancellation-guarded score evaluation and automatic fallback
//! to column-equilibrated [`so_linalg::ColPivQrSolver`] on ill-conditioned, collinear,
//! rank-deficient, underdetermined, or extreme-scale steps.

#[cfg(test)]
use std::cell::Cell;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_non_negative};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, ProductWorkspace, axpy, col_ref_from_slice,
    col_to_vec, compensated_gemv_t_into, dot, mat_vec_mul_into, validate_finite_mat,
};

use crate::traits::{OptimStatus, inf_norm, serde_opt_mat};

#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct IrlsDispatchCounts {
    chol_steps: usize,
    qr_fallbacks: usize,
    compensated_replays: usize,
}

#[cfg(test)]
thread_local! {
    static IRLS_DISPATCH_COUNTS: Cell<IrlsDispatchCounts> = const {
        Cell::new(IrlsDispatchCounts {
            chol_steps: 0,
            qr_fallbacks: 0,
            compensated_replays: 0,
        })
    };
}

#[cfg(test)]
fn reset_irls_dispatch_counts() {
    IRLS_DISPATCH_COUNTS.with(|c| c.set(IrlsDispatchCounts::default()));
}

#[cfg(test)]
fn irls_dispatch_counts() -> IrlsDispatchCounts {
    IRLS_DISPATCH_COUNTS.with(Cell::get)
}

#[cfg(test)]
fn bump_irls_dispatch(f: impl FnOnce(&mut IrlsDispatchCounts)) {
    IRLS_DISPATCH_COUNTS.with(|c| {
        let mut cur = c.get();
        f(&mut cur);
        c.set(cur);
    });
}

/// Model interface for generic IRLS estimation (e.g., Binomial, Poisson, Gamma,
/// Inverse-Gaussian, and Negative-Binomial GLMs).
pub trait IrlsModel {
    /// Given the current linear predictor $\eta = X \beta + \text{offset}$, return
    /// `(working_weights, working_response)` where $w_i \ge 0$ and
    /// $z_i = \eta_i + (y_i - \mu_i) \frac{d\eta_i}{d\mu_i}$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if $\eta$ is invalid or numerical overflow occurs.
    fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)>;

    /// Evaluate the total model deviance $D(\eta) = 2 (\ell_{\text{sat}} - \ell(\eta))$.
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if $\eta$ lies outside the valid link/variance domain.
    fn deviance(&self, eta: &[f64]) -> SoResult<f64>;

    /// Fast domain predicate returning `true` when $\eta$ lies strictly inside the valid
    /// domain of the link and variance functions (e.g., $\mu(\eta) > 0$ for Gamma/Inverse-Gaussian).
    fn is_valid_eta(&self, eta: &[f64]) -> bool;
}

/// Configuration for [`solve_irls`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrlsConfig {
    /// Maximum number of IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Simultaneous relative deviance and relative coefficient-step convergence tolerance (default `1e-10`).
    pub tol: f64,
    /// Maximum number of step-halvings per iteration when deviance increases or $\eta$ exits domain (default `25`).
    pub max_step_halving: usize,
    /// Optional $L_2$ ridge penalty $\lambda \ge 0$ adding $\lambda \sum_j \beta_j^2$ to deviance
    /// (equivalently $\frac{\lambda}{2} \|\beta\|_2^2$ to negative log-likelihood; default `0.0`).
    pub ridge: f64,
    /// Whether the first parameter $\beta_0$ is included in the ridge penalty (default `true`;
    /// set `false` when column `0` is an unpenalized intercept).
    pub penalize_first: bool,
}

impl Default for IrlsConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol: 1e-10,
            max_step_halving: 25,
            ridge: 0.0,
            penalize_first: true,
        }
    }
}

impl IrlsConfig {
    /// Validate IRLS configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "IrlsConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("IrlsConfig::tol", self.tol)?;
        validate_non_negative("IrlsConfig::ridge", self.ridge)?;
        Ok(())
    }
}

/// Solution returned by [`solve_irls`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IrlsResult {
    /// Estimated regression coefficients $\hat{\beta}$.
    pub beta: Vec<f64>,
    /// Converged linear predictor $\hat{\eta} = X \hat{\beta} + \text{offset}$.
    pub eta: Vec<f64>,
    /// Final combined weights (prior weights $\times$ IRLS working weights).
    pub working_weights: Vec<f64>,
    /// Final model deviance $D(\hat{\eta})$ (unpenalized model deviance).
    pub deviance: f64,
    /// Number of IRLS iterations executed.
    pub iterations: usize,
    /// Numerical rank of the final weighted design matrix $\sqrt{W} X$.
    pub rank: usize,
    /// `true` if convergence tolerance was met.
    pub converged: bool,
    /// Detailed termination status.
    pub status: OptimStatus,
    /// Generalized inverse $(X^\top W X + \Lambda)^+$ computed via equilibrated Cholesky
    /// on well-conditioned designs or pivoted QR $R_{11}^{-1} R_{11}^{-\top}$ on fallback.
    #[serde(default, with = "serde_opt_mat")]
    pub xtwx_pinv: Option<Mat<f64>>,
}

/// Condition-guarded, diagonally equilibrated Cholesky factor of a symmetric weighted
/// Gram matrix $G = S^{-1} \tilde{L} \tilde{L}^\top S^{-1}$ ($S = \operatorname{diag}(G_{jj}^{-1/2})$).
///
/// Guarantees $\kappa_2(\tilde{G}) < 10^6$ (equivalently $\kappa_2(\tilde{W}^{1/2} X) < 10^3$)
/// whenever constructed, triggering automatic equilibrated QR fallback otherwise.
struct IrlsEquilibratedChol {
    chol: CholeskySolver,
    inv_scale: Vec<f64>,
    g_eq_inv: Mat<f64>,
    max_row_gain: f64,
}

impl IrlsEquilibratedChol {
    fn try_factor(gram: MatRef<'_, f64>) -> Option<Self> {
        let p = gram.nrows();
        if p == 0 || gram.ncols() != p {
            return None;
        }

        let mut inv_scale = Vec::with_capacity(p);
        for j in 0..p {
            let diag = gram[(j, j)];
            if !diag.is_finite() || diag <= 1e-280 || diag >= 1e280 {
                return None;
            }
            let inv_s = 1.0 / diag.sqrt();
            if !inv_s.is_finite() {
                return None;
            }
            inv_scale.push(inv_s);
        }

        let mut g_eq = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            g_eq[(i, i)] = 1.0;
            let si = inv_scale[i];
            for j in (i + 1)..p {
                let val = gram[(i, j)].midpoint(gram[(j, i)]) * si * inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                g_eq[(i, j)] = val;
                g_eq[(j, i)] = val;
            }
        }

        let mut g_eq_inf_norm = 0.0_f64;
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                row_sum += g_eq[(i, j)].abs();
            }
            g_eq_inf_norm = g_eq_inf_norm.max(row_sum);
        }

        let chol = CholeskySolver::factor(g_eq.as_ref()).ok()?;
        let l_eq = chol.lower_factor();
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let d = l_eq[(j, j)];
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            min_diag = min_diag.min(d);
            max_diag = max_diag.max(d);
        }
        if max_diag <= 0.0 || min_diag / max_diag <= 1e-3 {
            return None;
        }

        let g_eq_inv = chol.inverse().ok()?;
        let mut g_eq_inv_inf_norm = 0.0_f64;
        let mut max_row_gain = 0.0_f64;
        for (i, &si) in inv_scale.iter().enumerate() {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                let v = g_eq_inv[(i, j)];
                if !v.is_finite() {
                    return None;
                }
                row_sum += v.abs();
            }
            g_eq_inv_inf_norm = g_eq_inv_inf_norm.max(row_sum);
            max_row_gain = max_row_gain.max(si * row_sum);
        }

        let cond_sq_bound = g_eq_inf_norm * g_eq_inv_inf_norm;
        if !cond_sq_bound.is_finite() || cond_sq_bound >= 1e6 || !max_row_gain.is_finite() {
            return None;
        }

        Some(Self {
            chol,
            inv_scale,
            g_eq_inv,
            max_row_gain,
        })
    }

    fn solve(&self, rhs: &[f64]) -> Option<Vec<f64>> {
        let p = self.inv_scale.len();
        if rhs.len() != p {
            return None;
        }
        let mut rhs_eq = Vec::with_capacity(p);
        for (&r_j, &s_j) in rhs.iter().zip(self.inv_scale.iter()) {
            let v = r_j * s_j;
            if !v.is_finite() {
                return None;
            }
            rhs_eq.push(v);
        }
        let sol_eq = self.chol.solve(col_ref_from_slice(&rhs_eq)).ok()?;
        let mut sol = Vec::with_capacity(p);
        for (j, &s_j) in self.inv_scale.iter().enumerate() {
            let v = sol_eq[j] * s_j;
            if !v.is_finite() {
                return None;
            }
            sol.push(v);
        }
        Some(sol)
    }

    fn inverse(&self) -> Option<Mat<f64>> {
        let p = self.inv_scale.len();
        let mut inv = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            let si = self.inv_scale[i];
            let diag = self.g_eq_inv[(i, i)] * si * si;
            if !diag.is_finite() {
                return None;
            }
            inv[(i, i)] = diag;
            for j in (i + 1)..p {
                let val =
                    0.5 * (self.g_eq_inv[(i, j)] + self.g_eq_inv[(j, i)]) * si * self.inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                inv[(i, j)] = val;
                inv[(j, i)] = val;
            }
        }
        Some(inv)
    }

    #[inline]
    fn rhs_error_bound(&self, norm_rw: f64, n: usize) -> f64 {
        if !norm_rw.is_finite() || norm_rw == 0.0 {
            return 0.0;
        }
        let gamma = (n as f64).sqrt().max(16.0) * f64::EPSILON;
        gamma * norm_rw * self.max_row_gain
    }
}

fn compute_eta(
    x: MatRef<'_, f64>,
    beta: &[f64],
    offset: Option<&[f64]>,
    out: &mut [f64],
) -> SoResult<()> {
    mat_vec_mul_into(x, beta, out)?;
    if let Some(off) = offset {
        axpy(1.0, off, out)?;
    }
    Ok(())
}

fn ridge_deviance_penalty(beta: &[f64], config: &IrlsConfig) -> SoResult<f64> {
    if config.ridge == 0.0 {
        return Ok(0.0);
    }
    let start = usize::from(!config.penalize_first);
    let tail = &beta[start..];
    Ok(config.ridge * dot(tail, tail)?)
}

fn fill_weighted_qr_system(
    x: MatRef<'_, f64>,
    weights: &[f64],
    z: &[f64],
    offset: Option<&[f64]>,
    config: &IrlsConfig,
    wx: &mut Mat<f64>,
    wz: &mut [f64],
) {
    let n = x.nrows();
    let p = x.ncols();
    if x.is_row_major() {
        for i in 0..n {
            let sw = weights[i].sqrt();
            let off = offset.map_or(0.0, |o| o[i]);
            wz[i] = sw * (z[i] - off);
            for j in 0..p {
                wx[(i, j)] = sw * x[(i, j)];
            }
        }
    } else {
        let mut sqrt_w = Vec::with_capacity(n);
        for i in 0..n {
            let sw = weights[i].sqrt();
            let off = offset.map_or(0.0, |o| o[i]);
            wz[i] = sw * (z[i] - off);
            sqrt_w.push(sw);
        }
        for j in 0..p {
            for (i, &sw) in sqrt_w.iter().enumerate() {
                wx[(i, j)] = sw * x[(i, j)];
            }
        }
    }
    if config.ridge > 0.0 {
        let sr = config.ridge.sqrt();
        let start = usize::from(!config.penalize_first);
        for i in 0..p {
            wz[n + i] = 0.0;
            for j in 0..p {
                wx[(n + i, j)] = if i == j && i >= start { sr } else { 0.0 };
            }
        }
    }
}

/// Reusable scratch buffers for the equilibrated weighted Gram + Cholesky IRLS fast path.
struct CholStepScratch {
    prod_ws: ProductWorkspace,
    gram: Mat<f64>,
    rhs: Vec<f64>,
    score_buf: Vec<f64>,
}

impl CholStepScratch {
    fn new(n: usize, p: usize) -> Self {
        Self {
            prod_ws: ProductWorkspace::default(),
            gram: Mat::<f64>::zeros(p, p),
            rhs: vec![0.0_f64; p],
            score_buf: vec![0.0_f64; n],
        }
    }
}

/// Attempt one IRLS Newton/Fisher step `(X^T W X + Lambda) delta = X^T W (z - eta) - Lambda beta`
/// via zero-allocation weighted Gram accumulation and condition-guarded equilibrated Cholesky.
///
/// Returns `Ok(None)` when the Gram matrix overflows, is non-SPD, or fails the condition guard
/// so the caller seamlessly falls back to column-equilibrated QR.
fn try_cholesky_irls_step(
    x: MatRef<'_, f64>,
    combined_w: &[f64],
    rw_sq: f64,
    beta: &[f64],
    config: &IrlsConfig,
    scratch: &mut CholStepScratch,
) -> SoResult<Option<Vec<f64>>> {
    let n = x.nrows();
    let p = x.ncols();
    match scratch
        .prod_ws
        .weighted_into(&mut scratch.gram, x, combined_w)
    {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => return Ok(None),
        Err(err) => return Err(err),
    }

    let ridge_start = usize::from(!config.penalize_first);
    if config.ridge > 0.0 {
        for j in ridge_start..p {
            scratch.gram[(j, j)] += config.ridge;
        }
    }

    let Some(eq_chol) = IrlsEquilibratedChol::try_factor(scratch.gram.as_ref()) else {
        return Ok(None);
    };

    match mat_vec_mul_into(x.transpose(), &scratch.score_buf, &mut scratch.rhs) {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => return Ok(None),
        Err(err) => return Err(err),
    }
    if config.ridge > 0.0 {
        for (rhs_j, &b_j) in scratch.rhs.iter_mut().zip(beta.iter()).skip(ridge_start) {
            *rhs_j -= config.ridge * b_j;
        }
    }

    let Some(mut delta) = eq_chol.solve(&scratch.rhs) else {
        return Ok(None);
    };

    // Exact a-posteriori cancellation guard: replay X^T s with compensated GEMV whenever
    // orthogonal residual amplification could degrade step accuracy relative to `config.tol`.
    let err_bound = eq_chol.rhs_error_bound(rw_sq.sqrt(), n);
    let s = inf_norm(beta).max(inf_norm(&delta));
    let scale = if s > 0.0 { s } else { 1.0 };
    let threshold = 0.1 * config.tol.max(1e-12) * scale;
    if err_bound > threshold
        && compensated_gemv_t_into(0.0, &mut scratch.rhs, 1.0, x, &scratch.score_buf).is_ok()
    {
        #[cfg(test)]
        bump_irls_dispatch(|c| c.compensated_replays += 1);
        if config.ridge > 0.0 {
            for (rhs_j, &b_j) in scratch.rhs.iter_mut().zip(beta.iter()).skip(ridge_start) {
                *rhs_j -= config.ridge * b_j;
            }
        }
        if let Some(refined) = eq_chol.solve(&scratch.rhs) {
            delta = refined;
        }
    }

    Ok(Some(delta))
}

/// Solve an Iteratively Reweighted Least Squares (IRLS) model using condition-guarded
/// equilibrated weighted Gram + Cholesky with automatic column-equilibrated QR fallback,
/// step-halving, optional offset, prior weights, and $L_2$ ridge penalty.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid inputs/weights/config, or propagates errors
/// from [`IrlsModel`] or [`ColPivQrSolver`].
pub fn solve_irls<M: IrlsModel + ?Sized>(
    model: &M,
    x: MatRef<'_, f64>,
    beta_init: &[f64],
    offset: Option<&[f64]>,
    prior_weights: Option<&[f64]>,
    config: &IrlsConfig,
) -> SoResult<IrlsResult> {
    solve_irls_inner::<false, M>(model, x, beta_init, offset, prior_weights, config)
}

fn solve_irls_inner<const FORCE_QR: bool, M: IrlsModel + ?Sized>(
    model: &M,
    x: MatRef<'_, f64>,
    beta_init: &[f64],
    offset: Option<&[f64]>,
    prior_weights: Option<&[f64]>,
    config: &IrlsConfig,
) -> SoResult<IrlsResult> {
    config.validate()?;
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "solve_irls: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    validate_finite_mat("x", x)?;
    if beta_init.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "solve_irls beta_init".to_owned(),
            expected: p,
            actual: beta_init.len(),
        });
    }
    validate_finite_slice("beta_init", beta_init)?;

    if let Some(off) = offset {
        if off.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "solve_irls offset".to_owned(),
                expected: n,
                actual: off.len(),
            });
        }
        validate_finite_slice("offset", off)?;
    }
    if let Some(pw) = prior_weights {
        if pw.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "solve_irls prior_weights".to_owned(),
                expected: n,
                actual: pw.len(),
            });
        }
        validate_finite_slice("prior_weights", pw)?;
        for (idx, &w) in pw.iter().enumerate() {
            if w < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "solve_irls: prior weight at index {idx} is negative ({w})"
                )));
            }
        }
    }

    let mut beta = beta_init.to_vec();
    let mut eta = vec![0.0_f64; n];
    compute_eta(x, &beta, offset, &mut eta)?;
    if !model.is_valid_eta(&eta) {
        return Err(SoError::InvalidInput(
            "solve_irls: initial beta produces invalid linear predictor eta".to_owned(),
        ));
    }

    let mut dev = model.deviance(&eta)?;
    if !dev.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_irls: initial deviance is non-finite".to_owned(),
        ));
    }
    let mut dev_pen = dev + ridge_deviance_penalty(&beta, config)?;

    let aug_rows = if config.ridge > 0.0 { n + p } else { n };
    let mut qr_wx: Option<Mat<f64>> = None;
    let mut qr_wz: Vec<f64> = Vec::new();
    let mut chol_scratch = CholStepScratch::new(n, p);
    let mut combined_w = vec![0.0_f64; n];
    let mut delta = vec![0.0_f64; p];
    let mut beta_try = vec![0.0_f64; p];
    let mut eta_try = vec![0.0_f64; n];
    let mut actual_step = vec![0.0_f64; p];

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut last_rank = 0usize;

    for iter in 0..config.max_iter {
        iterations = iter + 1;

        let (work_w, z) = model.working_weights_and_response(&eta)?;
        if work_w.len() != n || z.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "IrlsModel::working_weights_and_response".to_owned(),
                expected: n,
                actual: if work_w.len() != n {
                    work_w.len()
                } else {
                    z.len()
                },
            });
        }
        validate_finite_slice("working_weights", &work_w)?;
        validate_finite_slice("working_response", &z)?;

        let mut rw_sq = 0.0_f64;
        for i in 0..n {
            let ww = work_w[i];
            if ww < 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "solve_irls: negative working weight {ww} at index {i}"
                )));
            }
            let pw = prior_weights.map_or(1.0, |v| v[i]);
            let cw = ww * pw;
            let ri = z[i] - eta[i];
            let si = cw * ri;
            combined_w[i] = cw;
            chol_scratch.score_buf[i] = si;
            rw_sq += si * ri;
        }

        let chol_delta = if !FORCE_QR && n >= p {
            try_cholesky_irls_step(x, &combined_w, rw_sq, &beta, config, &mut chol_scratch)?
        } else {
            None
        };

        if let Some(d_chol) = chol_delta {
            #[cfg(test)]
            bump_irls_dispatch(|c| c.chol_steps += 1);
            last_rank = p;
            delta.copy_from_slice(&d_chol);
        } else {
            #[cfg(test)]
            bump_irls_dispatch(|c| c.qr_fallbacks += 1);
            let wx = qr_wx.get_or_insert_with(|| Mat::<f64>::zeros(aug_rows, p));
            if qr_wz.len() != aug_rows {
                qr_wz.resize(aug_rows, 0.0);
            }
            fill_weighted_qr_system(x, &combined_w, &z, offset, config, wx, &mut qr_wz);
            let qr = ColPivQrSolver::factor_equilibrated(wx.as_ref())?;
            last_rank = qr.rank();
            let beta_cand = col_to_vec(qr.solve_ls(col_ref_from_slice(&qr_wz))?.as_ref());
            for ((d, &bc), &bo) in delta.iter_mut().zip(beta_cand.iter()).zip(beta.iter()) {
                *d = bc - bo;
            }
        }

        // Step-halving safeguard when penalized deviance increases or eta leaves valid domain
        let mut step = 1.0_f64;
        let mut accepted: Option<(f64, f64)> = None;
        let wiggle = 1e-12 * dev_pen.abs().max(1.0);

        for _ in 0..=config.max_step_halving {
            for ((bt, &bo), &di) in beta_try.iter_mut().zip(beta.iter()).zip(delta.iter()) {
                *bt = bo + step * di;
            }
            compute_eta(x, &beta_try, offset, &mut eta_try)?;
            if model.is_valid_eta(&eta_try)
                && let Ok(d_try) = model.deviance(&eta_try)
                && d_try.is_finite()
            {
                let d_pen_try = d_try + ridge_deviance_penalty(&beta_try, config)?;
                if d_pen_try <= dev_pen + wiggle {
                    accepted = Some((d_try, d_pen_try));
                    break;
                }
            }
            step *= 0.5;
        }

        let Some((dev_new, dev_pen_new)) = accepted else {
            let rel_delta = inf_norm(&delta) / (inf_norm(&beta) + 1.0);
            status = if rel_delta <= config.tol {
                OptimStatus::Converged
            } else {
                OptimStatus::LineSearchFailed
            };
            break;
        };

        for ((as_i, &bt), &bo) in actual_step.iter_mut().zip(beta_try.iter()).zip(beta.iter()) {
            *as_i = bt - bo;
        }
        let rel_dev = (dev_pen - dev_pen_new).abs() / (dev_pen_new.abs() + 0.1);
        let rel_step = inf_norm(&actual_step) / (inf_norm(&beta_try) + 1.0);

        beta.copy_from_slice(&beta_try);
        std::mem::swap(&mut eta, &mut eta_try);
        dev = dev_new;
        dev_pen = dev_pen_new;

        if rel_dev <= config.tol && rel_step <= config.tol {
            status = OptimStatus::Converged;
            break;
        }
    }

    // Recompute exact working weights and (X^T W X + Lambda)^+ at the terminal eta
    let mut xtwx_pinv = None;
    if let Ok((work_w, z)) = model.working_weights_and_response(&eta)
        && work_w.len() == n
        && z.len() == n
        && work_w.iter().all(|&w| w.is_finite() && w >= 0.0)
        && z.iter().all(|v| v.is_finite())
    {
        for (i, (&ww, slot)) in work_w.iter().zip(combined_w.iter_mut()).enumerate() {
            let pw = prior_weights.map_or(1.0, |v| v[i]);
            *slot = ww * pw;
        }

        let mut resolved = false;
        if !FORCE_QR
            && n >= p
            && chol_scratch
                .prod_ws
                .weighted_into(&mut chol_scratch.gram, x, &combined_w)
                .is_ok()
        {
            if config.ridge > 0.0 {
                let ridge_start = usize::from(!config.penalize_first);
                for j in ridge_start..p {
                    chol_scratch.gram[(j, j)] += config.ridge;
                }
            }
            if let Some(eq_chol) = IrlsEquilibratedChol::try_factor(chol_scratch.gram.as_ref())
                && let Some(inv) = eq_chol.inverse()
            {
                last_rank = p;
                xtwx_pinv = Some(inv);
                resolved = true;
            }
        }

        if !resolved {
            let wx = qr_wx.get_or_insert_with(|| Mat::<f64>::zeros(aug_rows, p));
            if qr_wz.len() != aug_rows {
                qr_wz.resize(aug_rows, 0.0);
            }
            fill_weighted_qr_system(x, &combined_w, &z, offset, config, wx, &mut qr_wz);
            if let Ok(qr) = ColPivQrSolver::factor_equilibrated(wx.as_ref()) {
                last_rank = qr.rank();
                xtwx_pinv = qr.xtx_pinv().ok();
            }
        }
    }

    Ok(IrlsResult {
        beta,
        eta,
        working_weights: combined_w,
        deviance: dev,
        iterations,
        rank: last_rank,
        converged: status == OptimStatus::Converged,
        status,
        xtwx_pinv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_core::SoRng;
    use so_linalg::mat_from_row_major;

    struct LogisticIrls {
        y: Vec<f64>,
    }

    impl IrlsModel for LogisticIrls {
        fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
            let mut w = Vec::with_capacity(eta.len());
            let mut z = Vec::with_capacity(eta.len());
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = (1.0 / (1.0 + (-e).exp())).clamp(1e-15, 1.0 - 1e-15);
                let wi = (mu * (1.0 - mu)).max(1e-15);
                w.push(wi);
                z.push(e + (yi - mu) / wi);
            }
            Ok((w, z))
        }

        fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
            let mut dev = 0.0;
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = (1.0 / (1.0 + (-e).exp())).clamp(1e-15, 1.0 - 1e-15);
                if yi > 0.0 {
                    dev += 2.0 * yi * (yi / mu).ln();
                }
                if yi < 1.0 {
                    dev += 2.0 * (1.0 - yi) * ((1.0 - yi) / (1.0 - mu)).ln();
                }
            }
            Ok(dev)
        }

        fn is_valid_eta(&self, eta: &[f64]) -> bool {
            eta.iter().all(|&e| e.is_finite() && e.abs() < 50.0)
        }
    }

    struct PoissonIrls {
        y: Vec<f64>,
    }

    impl IrlsModel for PoissonIrls {
        fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
            let mut w = Vec::with_capacity(eta.len());
            let mut z = Vec::with_capacity(eta.len());
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = e.exp();
                w.push(mu);
                z.push(e + (yi - mu) / mu);
            }
            Ok((w, z))
        }

        fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
            let mut dev = 0.0;
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = e.exp();
                if yi > 0.0 {
                    dev += 2.0 * (yi * (yi / mu).ln() - (yi - mu));
                } else {
                    dev += 2.0 * mu;
                }
            }
            Ok(dev)
        }

        fn is_valid_eta(&self, eta: &[f64]) -> bool {
            eta.iter().all(|&e| e.is_finite() && e < 30.0 && e > -30.0)
        }
    }

    struct GammaLogIrls {
        y: Vec<f64>,
    }

    impl IrlsModel for GammaLogIrls {
        fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
            let mut w = Vec::with_capacity(eta.len());
            let mut z = Vec::with_capacity(eta.len());
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = e.exp();
                w.push(1.0);
                z.push(e + (yi - mu) / mu);
            }
            Ok((w, z))
        }

        fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
            let mut dev = 0.0;
            for (&e, &yi) in eta.iter().zip(self.y.iter()) {
                let mu = e.exp();
                dev += (2.0 * (-(yi / mu).ln() + (yi - mu) / mu)).max(0.0);
            }
            Ok(dev)
        }

        fn is_valid_eta(&self, eta: &[f64]) -> bool {
            eta.iter().all(|&e| e.is_finite() && e.abs() < 30.0)
        }
    }

    struct GaussianIrls {
        y: Vec<f64>,
    }

    impl IrlsModel for GaussianIrls {
        fn working_weights_and_response(&self, eta: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
            Ok((vec![1.0; eta.len()], self.y.clone()))
        }

        fn deviance(&self, eta: &[f64]) -> SoResult<f64> {
            Ok(eta
                .iter()
                .zip(self.y.iter())
                .map(|(&e, &yi)| (yi - e).powi(2))
                .sum())
        }

        fn is_valid_eta(&self, eta: &[f64]) -> bool {
            eta.iter().all(|e| e.is_finite())
        }
    }

    fn assert_irls_parity(lhs: &IrlsResult, rhs: &IrlsResult, coef_tol: f64, inv_tol: f64) {
        assert_eq!(lhs.converged, rhs.converged);
        assert_eq!(lhs.rank, rhs.rank);
        for (j, (&a, &b)) in lhs.beta.iter().zip(rhs.beta.iter()).enumerate() {
            let err = (a - b).abs();
            let scale = b.abs().max(1.0);
            assert!(
                err <= coef_tol * scale,
                "beta[{j}] mismatch: chol={a:.16e}, qr={b:.16e}, err={err:.3e}"
            );
        }
        let dev_err = (lhs.deviance - rhs.deviance).abs();
        assert!(
            dev_err <= coef_tol * rhs.deviance.abs().max(1.0),
            "deviance mismatch: chol={}, qr={}, err={dev_err:.3e}",
            lhs.deviance,
            rhs.deviance
        );
        let pinv_l = lhs.xtwx_pinv.as_ref().expect("lhs xtwx_pinv");
        let pinv_r = rhs.xtwx_pinv.as_ref().expect("rhs xtwx_pinv");
        for i in 0..pinv_l.nrows() {
            for j in 0..pinv_l.ncols() {
                let a = pinv_l[(i, j)];
                let b = pinv_r[(i, j)];
                let err = (a - b).abs();
                let scale = b.abs().max(1.0);
                assert!(
                    err <= inv_tol * scale,
                    "xtwx_pinv[({i},{j})] mismatch: chol={a:.16e}, qr={b:.16e}, err={err:.3e}"
                );
            }
        }
    }

    #[test]
    fn irls_logistic_and_poisson_satisfy_exact_score_equations() {
        let x_data = [
            1.0, -2.0, 0.5, 1.0, -1.5, -0.3, 1.0, -1.0, 0.8, 1.0, -0.5, -0.4, 1.0, 0.0, 0.1, 1.0,
            0.5, -0.2, 1.0, 1.0, 0.9, 1.0, 1.5, -0.6, 1.0, 2.0, 0.3, 1.0, 2.5, 0.7,
        ];
        let x = mat_from_row_major(&x_data, 10, 3).unwrap();

        // Logistic GLM
        let y_bin = vec![0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let logit = LogisticIrls { y: y_bin.clone() };
        let cfg = IrlsConfig {
            tol: 1e-12,
            ..IrlsConfig::default()
        };
        let res_l = solve_irls(&logit, x.as_ref(), &[0.0, 0.0, 0.0], None, None, &cfg).unwrap();
        assert!(res_l.converged);
        assert_eq!(res_l.rank, 3);
        assert!(res_l.xtwx_pinv.is_some());

        // Check exact score X^T (y - mu) == 0 to < 1e-11
        for j in 0..3 {
            let mut score = 0.0;
            for i in 0..10 {
                let mu = 1.0 / (1.0 + (-res_l.eta[i]).exp());
                score += x[(i, j)] * (y_bin[i] - mu);
            }
            assert!(score.abs() < 1e-11, "logistic score[{j}]={score:.3e}");
        }

        // Poisson GLM with exposure offset
        let y_cnt = vec![1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 5.0, 4.0, 8.0, 12.0];
        let offset = vec![0.1, -0.2, 0.0, 0.3, 0.0, -0.1, 0.2, 0.1, 0.0, 0.4];
        let pois = PoissonIrls { y: y_cnt.clone() };
        let res_p = solve_irls(
            &pois,
            x.as_ref(),
            &[0.0, 0.0, 0.0],
            Some(&offset),
            None,
            &cfg,
        )
        .unwrap();
        assert!(res_p.converged);
        for j in 0..3 {
            let mut score = 0.0;
            for i in 0..10 {
                let mu = res_p.eta[i].exp();
                score += x[(i, j)] * (y_cnt[i] - mu);
            }
            assert!(score.abs() < 1e-11, "poisson score[{j}]={score:.3e}");
        }
    }

    #[test]
    fn irls_cholesky_fast_path_matches_qr_across_families() {
        let mut rng = SoRng::seed(2026_05);
        let n = 200usize;
        let p = 5usize;
        let x = Mat::from_fn(
            n,
            p,
            |_, j| {
                if j == 0 { 1.0 } else { rng.standard_normal() }
            },
        );
        let beta_true = [0.2, -0.4, 0.5, -0.25, 0.3];
        let mut eta_true = vec![0.0; n];
        compute_eta(x.as_ref(), &beta_true, None, &mut eta_true).unwrap();

        let y_bin: Vec<f64> = eta_true
            .iter()
            .map(|&e| {
                let pr = 1.0 / (1.0 + (-e).exp());
                if rng.next_f64() < pr { 1.0 } else { 0.0 }
            })
            .collect();
        let y_pois: Vec<f64> = eta_true
            .iter()
            .map(|&e| ((0.5 + 0.3 * e).exp()).round().max(0.0))
            .collect();
        let y_gam: Vec<f64> = eta_true
            .iter()
            .map(|&e| (0.4 + 0.3 * e + 0.15 * rng.standard_normal()).exp())
            .collect();
        let y_gauss: Vec<f64> = eta_true
            .iter()
            .map(|&e| e + 0.5 * rng.standard_normal())
            .collect();
        let pw: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 4) as f64) * 0.5).collect();
        let offset: Vec<f64> = (0..n).map(|i| 0.05 * ((i % 5) as f64 - 2.0)).collect();

        let cfg = IrlsConfig {
            tol: 1e-12,
            ..IrlsConfig::default()
        };
        let cfg_ridge = IrlsConfig {
            tol: 1e-12,
            ridge: 1.5,
            penalize_first: false,
            ..IrlsConfig::default()
        };
        let b0 = vec![0.0; p];

        let logit = LogisticIrls { y: y_bin };
        reset_irls_dispatch_counts();
        let r_fast = solve_irls(&logit, x.as_ref(), &b0, None, None, &cfg).unwrap();
        let counts = irls_dispatch_counts();
        assert!(counts.chol_steps > 0 && counts.qr_fallbacks == 0);
        let r_qr = solve_irls_inner::<true, _>(&logit, x.as_ref(), &b0, None, None, &cfg).unwrap();
        assert_irls_parity(&r_fast, &r_qr, 1e-13, 1e-12);

        // Ridge-penalized Binomial Logit
        reset_irls_dispatch_counts();
        let r_fast_r = solve_irls(&logit, x.as_ref(), &b0, None, Some(&pw), &cfg_ridge).unwrap();
        let counts_r = irls_dispatch_counts();
        assert!(counts_r.chol_steps > 0 && counts_r.qr_fallbacks == 0);
        let r_qr_r =
            solve_irls_inner::<true, _>(&logit, x.as_ref(), &b0, None, Some(&pw), &cfg_ridge)
                .unwrap();
        assert_irls_parity(&r_fast_r, &r_qr_r, 1e-13, 1e-12);

        // Poisson with offset & prior weights
        let pois = PoissonIrls { y: y_pois };
        reset_irls_dispatch_counts();
        let p_fast = solve_irls(&pois, x.as_ref(), &b0, Some(&offset), Some(&pw), &cfg).unwrap();
        assert!(irls_dispatch_counts().qr_fallbacks == 0);
        let p_qr =
            solve_irls_inner::<true, _>(&pois, x.as_ref(), &b0, Some(&offset), Some(&pw), &cfg)
                .unwrap();
        assert_irls_parity(&p_fast, &p_qr, 1e-13, 1e-12);

        // Gamma log-link
        let gam = GammaLogIrls { y: y_gam };
        reset_irls_dispatch_counts();
        let g_fast = solve_irls(&gam, x.as_ref(), &b0, None, None, &cfg).unwrap();
        assert!(irls_dispatch_counts().qr_fallbacks == 0);
        let g_qr = solve_irls_inner::<true, _>(&gam, x.as_ref(), &b0, None, None, &cfg).unwrap();
        assert_irls_parity(&g_fast, &g_qr, 1e-13, 1e-12);

        // Gaussian identity
        let gauss = GaussianIrls { y: y_gauss };
        reset_irls_dispatch_counts();
        let n_fast = solve_irls(&gauss, x.as_ref(), &b0, None, Some(&pw), &cfg).unwrap();
        assert!(irls_dispatch_counts().qr_fallbacks == 0);
        let n_qr =
            solve_irls_inner::<true, _>(&gauss, x.as_ref(), &b0, None, Some(&pw), &cfg).unwrap();
        assert_irls_parity(&n_fast, &n_qr, 1e-13, 1e-12);
    }

    #[test]
    fn irls_qr_fallback_handles_collinear_rank_deficient_near_separated_and_extreme_scales() {
        let mut rng = SoRng::seed(909_1);
        let n = 120usize;
        let x_base = Mat::from_fn(
            n,
            3,
            |_, j| {
                if j == 0 { 1.0 } else { rng.standard_normal() }
            },
        );
        let y_bin: Vec<f64> = (0..n)
            .map(|i| {
                let lin = 0.1 + 0.7 * x_base[(i, 1)] - 0.5 * x_base[(i, 2)];
                let pr = 1.0 / (1.0 + (-lin).exp());
                if rng.next_f64() < pr { 1.0 } else { 0.0 }
            })
            .collect();
        let logit = LogisticIrls { y: y_bin };
        let cfg = IrlsConfig {
            tol: 1e-12,
            ..IrlsConfig::default()
        };

        // 0. Near-separated (steep logit slopes, large |eta|, guaranteed interior overlap):
        let mut y_near_sep: Vec<f64> = (0..n)
            .map(|i| {
                let lin = 3.0 * x_base[(i, 1)] - 2.5 * x_base[(i, 2)];
                let pr = 1.0 / (1.0 + (-lin).exp());
                if rng.next_f64() < pr { 1.0 } else { 0.0 }
            })
            .collect();
        // Guarantee non-separation by placing an explicit opposite-label pair at moderate eta.
        if let Some(i_pos) = (0..n).find(|&i| 3.0 * x_base[(i, 1)] - 2.5 * x_base[(i, 2)] > 0.5) {
            y_near_sep[i_pos] = 0.0;
        }
        if let Some(i_neg) = (0..n).find(|&i| 3.0 * x_base[(i, 1)] - 2.5 * x_base[(i, 2)] < -0.5) {
            y_near_sep[i_neg] = 1.0;
        }
        let logit_ns = LogisticIrls { y: y_near_sep };
        let r_ns = solve_irls(&logit_ns, x_base.as_ref(), &[0.0; 3], None, None, &cfg).unwrap();
        let r_ns_qr =
            solve_irls_inner::<true, _>(&logit_ns, x_base.as_ref(), &[0.0; 3], None, None, &cfg)
                .unwrap();
        assert!(r_ns.converged);
        assert_irls_parity(&r_ns, &r_ns_qr, 1e-12, 1e-11);

        // 1. Exact collinearity (col 3 = 2 * col 1 - 0.5 * col 0): must trigger QR fallback.
        let x_col = Mat::from_fn(n, 4, |i, j| match j {
            0 => x_base[(i, 0)],
            1 => x_base[(i, 1)],
            2 => x_base[(i, 2)],
            _ => 2.0 * x_base[(i, 1)] - 0.5 * x_base[(i, 0)],
        });
        reset_irls_dispatch_counts();
        let r_col = solve_irls(&logit, x_col.as_ref(), &[0.0; 4], None, None, &cfg).unwrap();
        assert!(
            irls_dispatch_counts().qr_fallbacks > 0,
            "collinear matrix must trigger QR fallback"
        );
        assert_eq!(r_col.rank, 3);
        let r_col_qr =
            solve_irls_inner::<true, _>(&logit, x_col.as_ref(), &[0.0; 4], None, None, &cfg)
                .unwrap();
        assert_irls_parity(&r_col, &r_col_qr, 1e-12, 1e-11);

        // 2. Near-collinear ill-conditioned matrix (kappa ~ 1e5 > 1e3 guard): triggers QR fallback.
        let x_ill = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => x_base[(i, 1)],
            _ => x_base[(i, 1)] + 1e-5 * x_base[(i, 2)],
        });
        reset_irls_dispatch_counts();
        let r_ill = solve_irls(&logit, x_ill.as_ref(), &[0.0; 3], None, None, &cfg).unwrap();
        assert!(
            irls_dispatch_counts().qr_fallbacks > 0,
            "ill-conditioned matrix must trigger QR fallback"
        );
        let r_ill_qr =
            solve_irls_inner::<true, _>(&logit, x_ill.as_ref(), &[0.0; 3], None, None, &cfg)
                .unwrap();
        assert_irls_parity(&r_ill, &r_ill_qr, 1e-12, 1e-10);

        // 3. Underdetermined / rank-deficient (p > n): triggers QR fallback.
        let x_wide = Mat::from_fn(4, 6, |i, j| x_base[(i, j % 3)] * ((j + 1) as f64));
        let y_small = vec![0.0, 1.0, 0.0, 1.0];
        let logit_small = LogisticIrls { y: y_small };
        let cfg_small = IrlsConfig {
            tol: 1e-10,
            ridge: 0.5,
            ..IrlsConfig::default()
        };
        reset_irls_dispatch_counts();
        let r_wide = solve_irls(
            &logit_small,
            x_wide.as_ref(),
            &[0.0; 6],
            None,
            None,
            &cfg_small,
        )
        .unwrap();
        assert!(irls_dispatch_counts().qr_fallbacks > 0);
        let r_wide_qr = solve_irls_inner::<true, _>(
            &logit_small,
            x_wide.as_ref(),
            &[0.0; 6],
            None,
            None,
            &cfg_small,
        )
        .unwrap();
        assert_irls_parity(&r_wide, &r_wide_qr, 1e-12, 1e-11);

        // 4. Extreme mixed scales (1e8 and 1e-8) AND Gram-guard overflow scale (1e150):
        // both must preserve exact coefficients & covariance matching QR.
        let x_scale8 = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => 1e8 * x_base[(i, 1)],
            _ => 1e-8 * x_base[(i, 2)],
        });
        let r_s8 = solve_irls(&logit, x_scale8.as_ref(), &[0.0; 3], None, None, &cfg).unwrap();
        let r_s8_qr =
            solve_irls_inner::<true, _>(&logit, x_scale8.as_ref(), &[0.0; 3], None, None, &cfg)
                .unwrap();
        assert_irls_parity(&r_s8, &r_s8_qr, 1e-12, 1e-11);

        let x_huge = Mat::from_fn(n, 3, |i, j| match j {
            0 => 1.0,
            1 => 1e150 * x_base[(i, 1)],
            _ => x_base[(i, 2)],
        });
        reset_irls_dispatch_counts();
        let r_huge = solve_irls(&logit, x_huge.as_ref(), &[0.0; 3], None, None, &cfg).unwrap();
        assert!(
            irls_dispatch_counts().qr_fallbacks > 0,
            "1e150 scale exceeding Gram diagonal guard must fall back to equilibrated QR"
        );
        let r_huge_qr =
            solve_irls_inner::<true, _>(&logit, x_huge.as_ref(), &[0.0; 3], None, None, &cfg)
                .unwrap();
        assert_irls_parity(&r_huge, &r_huge_qr, 1e-12, 1e-11);
    }

    #[test]
    fn irls_small_beta_scale_aware_compensated_gemv_trigger() {
        // Low-R^2 Gaussian design (kappa ~ 140, ||r|| ~ 2e3 ||X beta||) with tiny beta ~ 1e-8
        // via both `y * 1e-8` and uniform `X * 1e8`: scale-aware threshold must trigger
        // compensated GEMV replay instead of being masked by a `+ 1.0` floor.
        let mut rng = SoRng::seed(2026_77);
        let n = 400usize;
        let p = 4usize;
        let x = Mat::from_fn(n, p, |i, j| match j {
            0 => 1.0,
            1 => rng.standard_normal(),
            2 => ((i as f64) * 0.13).sin() + 1e-2 * rng.standard_normal(),
            _ => ((i as f64) * 0.13).sin() + 5e-3 * rng.standard_normal(),
        });
        let beta_unit = [1.0, -0.5, 0.75, -0.25];
        let mut signal = vec![0.0; n];
        compute_eta(x.as_ref(), &beta_unit, None, &mut signal).unwrap();

        let qr_ref = ColPivQrSolver::factor_equilibrated(x.as_ref()).unwrap();
        let raw_noise: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let noise_proj = qr_ref.solve_ls(col_ref_from_slice(&raw_noise)).unwrap();
        let mut noise_fit = vec![0.0; n];
        compute_eta(x.as_ref(), noise_proj.as_slice(), None, &mut noise_fit).unwrap();
        let mut orth_noise: Vec<f64> = raw_noise
            .iter()
            .zip(noise_fit.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let sig_norm = dot(&signal, &signal).unwrap().sqrt();
        let noise_norm = dot(&orth_noise, &orth_noise).unwrap().sqrt();
        let noise_scale = (2e3 * sig_norm) / noise_norm;
        for v in &mut orth_noise {
            *v *= noise_scale;
        }
        let y_unit: Vec<f64> = signal
            .iter()
            .zip(orth_noise.iter())
            .map(|(&s, &e)| s + e)
            .collect();

        let cfg = IrlsConfig {
            tol: 1e-10,
            ..IrlsConfig::default()
        };

        // 1. Response scaled down by 1e-8 (beta ~ 1e-8).
        let y_tiny: Vec<f64> = y_unit.iter().map(|&v| v * 1e-8).collect();
        let model_tiny = GaussianIrls { y: y_tiny };
        reset_irls_dispatch_counts();
        let res_tiny = solve_irls(&model_tiny, x.as_ref(), &[0.0; 4], None, None, &cfg).unwrap();
        let counts_tiny = irls_dispatch_counts();
        assert!(
            counts_tiny.chol_steps > 0
                && counts_tiny.qr_fallbacks == 0
                && counts_tiny.compensated_replays > 0,
            "y * 1e-8 must run Cholesky with compensated GEMV replay, got {counts_tiny:?}"
        );
        let qr_tiny =
            solve_irls_inner::<true, _>(&model_tiny, x.as_ref(), &[0.0; 4], None, None, &cfg)
                .unwrap();
        for j in 0..p {
            let rel = (res_tiny.beta[j] - qr_tiny.beta[j]).abs() / qr_tiny.beta[j].abs();
            assert!(
                rel <= 1e-8,
                "y * 1e-8 beta[{j}] rel err={rel:.3e}: got={:.16e}, qr={:.16e}",
                res_tiny.beta[j],
                qr_tiny.beta[j]
            );
        }

        // 2. Design uniformly scaled up by 1e8 (beta ~ 1e-8).
        let x_big = Mat::from_fn(n, p, |i, j| x[(i, j)] * 1e8);
        let model_unit = GaussianIrls { y: y_unit };
        reset_irls_dispatch_counts();
        let res_big = solve_irls(&model_unit, x_big.as_ref(), &[0.0; 4], None, None, &cfg).unwrap();
        let counts_big = irls_dispatch_counts();
        assert!(
            counts_big.chol_steps > 0
                && counts_big.qr_fallbacks == 0
                && counts_big.compensated_replays > 0,
            "X * 1e8 must run Cholesky with compensated GEMV replay, got {counts_big:?}"
        );
        let qr_big =
            solve_irls_inner::<true, _>(&model_unit, x_big.as_ref(), &[0.0; 4], None, None, &cfg)
                .unwrap();
        for j in 0..p {
            let rel = (res_big.beta[j] - qr_big.beta[j]).abs() / qr_big.beta[j].abs();
            assert!(
                rel <= 1e-8,
                "X * 1e8 beta[{j}] rel err={rel:.3e}: got={:.16e}, qr={:.16e}",
                res_big.beta[j],
                qr_big.beta[j]
            );
        }
    }
}
