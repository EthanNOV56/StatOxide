//! Deville & Särndal (1992) survey calibration (`post_stratify`, `rake`, `calibrate_greg`)
//! with exact post-calibration Taylor score residualization and replicate-weight re-calibration.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, col_ref_from_slice, mat_mul, mat_vec_mul,
    symmetrize, validate_finite_mat,
};
use so_special::{expit, softplus};

use crate::design::SurveyDesign;
use crate::replicates::ReplicateDesign;

/// Deville & Särndal (1992) calibration distance / link function for [`calibrate_greg`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CalibrationFun {
    /// Linear (GREG) distance $G(g) = \frac{1}{2}(g - 1)^2$, $F(u) = 1 + u$ (1-step QR).
    Linear,
    /// Multiplicative raking (entropy) distance $G(g) = g \ln g - g + 1$, $F(u) = e^u$.
    Raking,
    /// Bounded logit distance on $(L, U)$ with $0 \le L < 1 < U < \infty$ (overflow-free `expit`/`softplus`).
    Logit {
        /// Strict lower weight-ratio bound $0 \le L < 1$.
        lower: f64,
        /// Strict upper weight-ratio bound $1 < U < \infty$.
        upper: f64,
    },
}

impl CalibrationFun {
    /// Validate calibration link parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if [`CalibrationFun::Logit`] bounds violate $0 \le L < 1 < U < \infty$.
    pub fn validate(self) -> SoResult<()> {
        if let Self::Logit { lower, upper } = self {
            if !lower.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "CalibrationFun::Logit::lower".to_owned(),
                    index: 0,
                });
            }
            if !upper.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "CalibrationFun::Logit::upper".to_owned(),
                    index: 0,
                });
            }
            if !(0.0..1.0).contains(&lower) || upper <= 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "CalibrationFun::Logit requires 0 <= lower < 1 < upper < inf, got lower={lower}, upper={upper}"
                )));
            }
        }
        Ok(())
    }
}

/// One raking margin specification pairing zero-based cell codes with target population totals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RakeMargin {
    /// Zero-based margin cell code for each observation (`0..pop_totals.len()`).
    pub strata: Vec<usize>,
    /// Target population total $T_g > 0$ for each cell $g \in 0..\text{pop\_totals.len()}$.
    pub pop_totals: Vec<f64>,
}

impl RakeMargin {
    /// Construct a new [`RakeMargin`] pairing cell codes with target population totals.
    #[must_use]
    pub fn new(strata: Vec<usize>, pop_totals: Vec<f64>) -> Self {
        Self { strata, pop_totals }
    }
}

/// Stored post-calibration projection operator applied in FIFO order by [`SurveyDesign::taylor_vcov`].
#[derive(Debug, Clone)]
pub(crate) enum CalibrationStep {
    /// General Deville–Särndal calibration (`Linear`, `Raking`, `Logit`) using pre-calibration
    /// $D_0 = \operatorname{diag}(d_i)$ inside $\hat{B}$ and post-calibration $w_i$ on the projection.
    Greg {
        qr: Box<ColPivQrSolver>,
        x_cal: Mat<f64>,
        d_pre: Vec<f64>,
        w_post: Vec<f64>,
    },
    /// Exact $O(N k)$ specialization of `Greg` for post-stratification indicators.
    PostStratify {
        strata_post: Vec<usize>,
        n_cells: usize,
        d_pre: Vec<f64>,
        w_post: Vec<f64>,
    },
    /// Iterative Proportional Fitting (R `survey` 10-sweep alternating residualization).
    Rake {
        /// `(strata_codes, n_cells, w_step_m)` captured on the final IPF sweep.
        margins: Vec<(Vec<usize>, usize, Vec<f64>)>,
    },
}

impl CalibrationStep {
    /// Apply post-calibration score residualization in place on `z` (`n_obs x k`).
    pub(crate) fn residualize_in_place(&self, z: &mut Mat<f64>) -> SoResult<()> {
        let n = z.nrows();
        let k = z.ncols();
        match self {
            Self::Greg {
                qr,
                x_cal,
                d_pre,
                w_post,
            } => {
                // Y_{ij} = sqrt(d_i) * (z_{ij} / w_i), solved against M = diag(sqrt(d_i)) X_cal.
                let y_rhs = Mat::from_fn(n, k, |i, j| {
                    let wi = w_post[i];
                    let di = d_pre[i];
                    if wi.abs() > 0.0 && di > 0.0 {
                        di.sqrt() * (z[(i, j)] / wi)
                    } else {
                        0.0
                    }
                });
                let b_hat = qr.solve_ls_mat(y_rhs.as_ref())?;
                let proj = mat_mul(x_cal.as_ref(), b_hat.as_ref())?;
                for i in 0..n {
                    let wi = w_post[i];
                    for j in 0..k {
                        z[(i, j)] -= wi * proj[(i, j)];
                    }
                }
                Ok(())
            }
            Self::PostStratify {
                strata_post,
                n_cells,
                d_pre,
                w_post,
            } => {
                let mut denom = vec![0.0_f64; *n_cells];
                let mut num = vec![0.0_f64; (*n_cells) * k];
                for i in 0..n {
                    let g = strata_post[i];
                    let di = d_pre[i];
                    let wi = w_post[i];
                    denom[g] += di;
                    if wi.abs() > 0.0 && di > 0.0 {
                        let ratio = di / wi;
                        for j in 0..k {
                            num[g * k + j] += z[(i, j)] * ratio;
                        }
                    }
                }
                for i in 0..n {
                    let g = strata_post[i];
                    let d_g = denom[g];
                    if d_g > 0.0 {
                        let wi = w_post[i];
                        for j in 0..k {
                            let b_gj = num[g * k + j] / d_g;
                            z[(i, j)] -= wi * b_gj;
                        }
                    }
                }
                Ok(())
            }
            Self::Rake { margins } => {
                // Match R `survey 3.6-3+` `multistage.R` verbatim: 10 alternating unweighted-mean sweeps.
                for _sweep in 0..10 {
                    for (codes, n_cells, w_step) in margins {
                        let mut counts = vec![0usize; *n_cells];
                        let mut sums = vec![0.0_f64; (*n_cells) * k];
                        for i in 0..n {
                            let g = codes[i];
                            let wi = w_step[i];
                            if wi.abs() > 0.0 {
                                counts[g] += 1;
                                let inv_w = 1.0 / wi;
                                for j in 0..k {
                                    sums[g * k + j] += z[(i, j)] * inv_w;
                                }
                            }
                        }
                        for i in 0..n {
                            let g = codes[i];
                            let cnt = counts[g];
                            if cnt > 0 {
                                let wi = w_step[i];
                                let inv_cnt = 1.0 / (cnt as f64);
                                for j in 0..k {
                                    let mean_u = sums[g * k + j] * inv_cnt;
                                    z[(i, j)] -= wi * mean_u;
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// Validate a post-stratification / raking margin against frame size `n`.
fn validate_margin(
    strata: &[usize],
    pop_totals: &[f64],
    n: usize,
    context: &str,
) -> SoResult<Vec<usize>> {
    if strata.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} strata"),
            expected: n,
            actual: strata.len(),
        });
    }
    if pop_totals.is_empty() {
        return Err(SoError::InvalidInput(format!(
            "{context}: pop_totals must not be empty"
        )));
    }
    validate_finite_slice(&format!("{context} pop_totals"), pop_totals)?;
    let n_cells = pop_totals.len();
    for (g, &t) in pop_totals.iter().enumerate() {
        if t <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: pop_totals[{g}] must be strictly positive, got {t}"
            )));
        }
    }
    let mut cell_counts = vec![0usize; n_cells];
    for (i, &g) in strata.iter().enumerate() {
        if g >= n_cells {
            return Err(SoError::InvalidInput(format!(
                "{context}: strata[{i}] = {g} out of range 0..{n_cells}"
            )));
        }
        cell_counts[g] += 1;
    }
    for (g, &cnt) in cell_counts.iter().enumerate() {
        if cnt == 0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: post-stratum cell {g} has 0 sampled observations"
            )));
        }
    }
    Ok(cell_counts)
}

/// Post-stratify a raw weight vector `d_pre` against `strata_post` and `pop_totals`.
fn post_stratify_weights(
    d_pre: &[f64],
    strata_post: &[usize],
    pop_totals: &[f64],
) -> SoResult<Vec<f64>> {
    let n_cells = pop_totals.len();
    let mut cell_w = vec![0.0_f64; n_cells];
    for (i, &g) in strata_post.iter().enumerate() {
        cell_w[g] += d_pre[i];
    }
    let mut factors = vec![0.0_f64; n_cells];
    for g in 0..n_cells {
        if cell_w[g] <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "post_stratify: post-stratum cell {g} has non-positive weight sum ({})",
                cell_w[g]
            )));
        }
        factors[g] = pop_totals[g] / cell_w[g];
    }
    Ok(d_pre
        .iter()
        .enumerate()
        .map(|(i, &di)| di * factors[strata_post[i]])
        .collect())
}

/// Post-stratify a [`SurveyDesign`] to match known population totals across `strata_post`.
///
/// Updates sampling weights $w_i = d_i (N_{g(i)}^{\text{pop}} / \hat{N}_{g(i),0})$ and records
/// an exact $O(N k)$ post-calibration residualization step on the returned design.
///
/// # Errors
///
/// Returns [`SoError`] if lengths mismatch, any cell code is out of bounds `0..pop_totals.len()`,
/// any population total is non-positive/non-finite, or any cell has zero weight sum.
pub fn post_stratify(
    design: &SurveyDesign,
    strata_post: &[usize],
    pop_totals: &[f64],
) -> SoResult<SurveyDesign> {
    let n = design.n_obs();
    let _ = validate_margin(strata_post, pop_totals, n, "post_stratify")?;
    let d_pre = design.weights().to_vec();
    let w_post = post_stratify_weights(&d_pre, strata_post, pop_totals)?;
    let step = CalibrationStep::PostStratify {
        strata_post: strata_post.to_vec(),
        n_cells: pop_totals.len(),
        d_pre,
        w_post: w_post.clone(),
    };
    Ok(design.with_calibration_step(w_post, step))
}

/// Run IPF raking on a raw weight vector, returning `(final_weights, last_sweep_margin_weights)`.
fn rake_weights(
    d_pre: &[f64],
    margins: &[RakeMargin],
    max_iter: usize,
    tol: f64,
) -> SoResult<(Vec<f64>, Vec<Vec<f64>>)> {
    let mut w = d_pre.to_vec();
    let m_count = margins.len();
    let mut last_sweep_weights: Vec<Vec<f64>> = vec![Vec::new(); m_count];
    let mut converged = false;

    for _iter in 0..max_iter {
        for (m_idx, margin) in margins.iter().enumerate() {
            w = post_stratify_weights(&w, &margin.strata, &margin.pop_totals)?;
            last_sweep_weights[m_idx] = w.clone();
        }
        let mut max_err = 0.0_f64;
        for margin in margins {
            let mut sums = vec![0.0_f64; margin.pop_totals.len()];
            for (i, &g) in margin.strata.iter().enumerate() {
                sums[g] += w[i];
            }
            for (s, &target) in sums.iter().zip(margin.pop_totals.iter()) {
                let err = (s - target).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        if !max_err.is_finite() {
            return Err(SoError::NumericalInstability(
                "rake produced non-finite marginal totals".to_owned(),
            ));
        }
        if max_err <= tol {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(SoError::ConvergenceFailure {
            algorithm: "rake (IPF)".to_owned(),
            iterations: max_iter,
            detail: format!("marginal totals did not converge within tol={tol:.3e}"),
        });
    }

    Ok((w, last_sweep_weights))
}

/// Calibrate a [`SurveyDesign`] to multiple marginal population tables via Iterative Proportional
/// Fitting (raking), storing exact R-compatible 10-sweep alternating residualization.
///
/// # Errors
///
/// Returns [`SoError`] if `margins` is empty, any margin is invalid, `max_iter == 0`,
/// `tol <= 0`, or IPF fails to converge within `max_iter`.
pub fn rake(
    design: &SurveyDesign,
    margins: &[RakeMargin],
    max_iter: usize,
    tol: f64,
) -> SoResult<SurveyDesign> {
    if margins.is_empty() {
        return Err(SoError::InvalidInput(
            "rake requires at least 1 margin".to_owned(),
        ));
    }
    if max_iter == 0 {
        return Err(SoError::InvalidInput(
            "rake requires max_iter >= 1".to_owned(),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "rake requires finite positive tol, got {tol}"
        )));
    }
    let n = design.n_obs();
    for (m_idx, margin) in margins.iter().enumerate() {
        let _ = validate_margin(
            &margin.strata,
            &margin.pop_totals,
            n,
            &format!("rake margin {m_idx}"),
        )?;
    }

    let (w_post, step_weights) = rake_weights(design.weights(), margins, max_iter, tol)?;
    let stored_margins: Vec<(Vec<usize>, usize, Vec<f64>)> = margins
        .iter()
        .zip(step_weights)
        .map(|(m, sw)| (m.strata.clone(), m.pop_totals.len(), sw))
        .collect();

    Ok(design.with_calibration_step(
        w_post,
        CalibrationStep::Rake {
            margins: stored_margins,
        },
    ))
}

/// Solve a linear system $J \Delta\lambda = r$ robustly via strict Cholesky with QR/ridge fallback.
fn solve_calibration_step(j_mat: &Mat<f64>, rhs: &[f64]) -> SoResult<Vec<f64>> {
    let p = rhs.len();
    let r_col = col_ref_from_slice(rhs);
    if let Ok(chol) = EquilibratedCholesky::factor_strict(j_mat.as_ref(), "calibrate_greg")
        && let Ok(sol) = chol.solve(r_col)
    {
        return Ok(sol.as_slice().to_vec());
    }
    // Fallback 1: column-equilibrated QR (handles rank-deficient / saturated Jacobian).
    if let Ok(qr) = ColPivQrSolver::factor_equilibrated(j_mat.as_ref())
        && let Ok(sol) = qr.solve_ls(r_col)
        && sol.as_slice().iter().all(|v| v.is_finite())
    {
        return Ok(sol.as_slice().to_vec());
    }
    // Fallback 2: small diagonal ridge tau = 1e-12 * ||J||_inf.
    let mut max_j = 0.0_f64;
    for a in 0..p {
        for b in 0..p {
            let v = j_mat[(a, b)].abs();
            if v > max_j {
                max_j = v;
            }
        }
    }
    let tau = (1e-12 * max_j).max(1e-15);
    let mut j_reg = j_mat.clone();
    for a in 0..p {
        j_reg[(a, a)] += tau;
    }
    let qr = ColPivQrSolver::factor_equilibrated(j_reg.as_ref())?;
    let sol = qr.solve_ls(r_col)?;
    Ok(sol.as_slice().to_vec())
}

/// Evaluate calibration link $(F(u), F'(u))$ and dual potential term per observation.
#[inline]
fn eval_cal_link(fun: CalibrationFun, u: f64) -> (f64, f64, f64) {
    match fun {
        CalibrationFun::Linear => (1.0 + u, 1.0, u + 0.5 * u * u),
        CalibrationFun::Raking => {
            let eu = u.exp();
            (eu, eu, eu - 1.0)
        }
        CalibrationFun::Logit { lower, upper } => {
            let span = upper - lower;
            let a = span / ((1.0 - lower) * (upper - 1.0));
            let c0 = ((1.0 - lower) / (upper - 1.0)).ln();
            let s = a * u + c0;
            let p = expit(s);
            let f = lower + span * p;
            let fp = span * a * p * (1.0 - p);
            let phi_i = lower * u + (span / a) * softplus(s);
            (f, fp, phi_i)
        }
    }
}

/// Evaluated calibration dual objective, residual, optional Jacobian, and candidate weights.
struct DualEval {
    phi: f64,
    resid: Vec<f64>,
    jacobian: Option<Mat<f64>>,
    weights: Vec<f64>,
}

/// Evaluate dual objective $\Phi(\lambda)$, residual $r(\lambda) = T_X - X^\top w(\lambda)$,
/// and Jacobian $J(\lambda) = \sum_i d_i F'(x_i^\top \lambda) x_i x_i^\top$.
fn eval_dual_and_residual(
    d_pre: &[f64],
    x_aux: MatRef<'_, f64>,
    pop_totals: &[f64],
    fun: CalibrationFun,
    lambda: &[f64],
    need_jacobian: bool,
) -> SoResult<DualEval> {
    let n = d_pre.len();
    let p = pop_totals.len();
    let mut phi = 0.0_f64;
    let mut est_totals = vec![0.0_f64; p];
    let mut w_cur = Vec::with_capacity(n);
    let mut j_mat = if need_jacobian {
        Some(Mat::zeros(p, p))
    } else {
        None
    };

    for i in 0..n {
        let di = d_pre[i];
        let mut u = 0.0_f64;
        for c in 0..p {
            u += x_aux[(i, c)] * lambda[c];
        }
        if matches!(fun, CalibrationFun::Raking) && u > 500.0 {
            return Err(SoError::NumericalInstability(
                "raking exponent overflow during line search".to_owned(),
            ));
        }
        let (f_u, fp_u, phi_i) = eval_cal_link(fun, u);
        let wi = di * f_u;
        w_cur.push(wi);
        phi += di * phi_i;
        for c in 0..p {
            est_totals[c] += wi * x_aux[(i, c)];
        }
        if let Some(ref mut jm) = j_mat {
            let coeff = di * fp_u;
            if coeff > 0.0 {
                for a in 0..p {
                    let xa = x_aux[(i, a)] * coeff;
                    for b in a..p {
                        jm[(a, b)] += xa * x_aux[(i, b)];
                    }
                }
            }
        }
    }

    let mut lt = 0.0_f64;
    let mut resid = Vec::with_capacity(p);
    for c in 0..p {
        lt += lambda[c] * pop_totals[c];
        resid.push(pop_totals[c] - est_totals[c]);
    }
    phi -= lt;

    if let Some(ref mut jm) = j_mat {
        for a in 0..p {
            for b in (a + 1)..p {
                jm[(b, a)] = jm[(a, b)];
            }
        }
        symmetrize(jm)?;
    }

    Ok(DualEval {
        phi,
        resid,
        jacobian: j_mat,
        weights: w_cur,
    })
}

/// Core Deville–Särndal solver returning `(w_post, lambda_hat, qr_d0)`.
fn calibrate_greg_weights(
    d_pre: &[f64],
    x_aux: MatRef<'_, f64>,
    pop_totals: &[f64],
    cal_fun: CalibrationFun,
    max_iter: usize,
    tol: f64,
    lambda_init: Option<&[f64]>,
) -> SoResult<(Vec<f64>, Vec<f64>, ColPivQrSolver)> {
    let n = d_pre.len();
    let p = pop_totals.len();

    // Factor M = diag(sqrt(d_i)) X_aux once using column-equilibrated QR.
    let m_mat = Mat::from_fn(n, p, |i, j| {
        let di = d_pre[i];
        if di > 0.0 {
            di.sqrt() * x_aux[(i, j)]
        } else {
            0.0
        }
    });
    let qr = ColPivQrSolver::factor_equilibrated(m_mat.as_ref())?;

    let target_scale = pop_totals.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));

    match cal_fun {
        CalibrationFun::Linear => {
            // 1-step closed-form equilibrated QR GREG: (X^T D_0 X)^+ (T_X - X^T d).
            let mut delta = vec![0.0_f64; p];
            for c in 0..p {
                let mut cur_sum = 0.0_f64;
                for i in 0..n {
                    cur_sum += d_pre[i] * x_aux[(i, c)];
                }
                delta[c] = pop_totals[c] - cur_sum;
            }
            let xtx_pinv = qr.xtx_pinv()?;
            let lambda = mat_vec_mul(xtx_pinv.as_ref(), &delta)?;
            let mut w_post = Vec::with_capacity(n);
            for i in 0..n {
                let mut u = 0.0_f64;
                for c in 0..p {
                    u += x_aux[(i, c)] * lambda[c];
                }
                w_post.push(d_pre[i] * (1.0 + u));
            }
            // Verify calibration equations hold within tolerance.
            let mut max_err = 0.0_f64;
            for c in 0..p {
                let mut achieved = 0.0_f64;
                for i in 0..n {
                    achieved += w_post[i] * x_aux[(i, c)];
                }
                let err = (achieved - pop_totals[c]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            if !max_err.is_finite() || max_err > tol.max(1e-8) * target_scale {
                return Err(SoError::ConvergenceFailure {
                    algorithm: "calibrate_greg (Linear)".to_owned(),
                    iterations: 1,
                    detail: format!(
                        "linear calibration residual {max_err:.3e} exceeded tolerance (possible rank deficiency or infeasible target)"
                    ),
                });
            }
            Ok((w_post, lambda, qr))
        }
        CalibrationFun::Raking | CalibrationFun::Logit { .. } => {
            let mut lambda = match lambda_init {
                Some(init) if init.len() == p => init.to_vec(),
                _ => vec![0.0_f64; p],
            };
            let mut converged = false;
            let mut w_best = d_pre.to_vec();

            for _iter in 0..max_iter {
                let eval =
                    eval_dual_and_residual(d_pre, x_aux, pop_totals, cal_fun, &lambda, true)?;
                let phi = eval.phi;
                let resid = eval.resid;
                w_best = eval.weights;

                let rel_max = resid
                    .iter()
                    .zip(pop_totals.iter())
                    .map(|(&r, &t)| r.abs() / (1.0 + t.abs()))
                    .fold(0.0_f64, f64::max);
                if !rel_max.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "calibrate_greg encountered non-finite calibration residual".to_owned(),
                    ));
                }
                if rel_max <= tol {
                    converged = true;
                    break;
                }

                let Some(j_mat) = eval.jacobian else {
                    return Err(SoError::NumericalInstability(
                        "calibrate_greg missing Jacobian".to_owned(),
                    ));
                };
                let step = solve_calibration_step(&j_mat, &resid)?;
                let mut r_dot_step = 0.0_f64;
                let mut resid_norm2 = 0.0_f64;
                for c in 0..p {
                    r_dot_step += resid[c] * step[c];
                    resid_norm2 += resid[c] * resid[c];
                }

                let mut alpha = 1.0_f64;
                let mut accepted = false;
                let mut lambda_try = vec![0.0_f64; p];
                for _bt in 0..45 {
                    for c in 0..p {
                        lambda_try[c] = lambda[c] + alpha * step[c];
                    }
                    if let Ok(eval_try) = eval_dual_and_residual(
                        d_pre,
                        x_aux,
                        pop_totals,
                        cal_fun,
                        &lambda_try,
                        false,
                    ) {
                        let r_try_norm2: f64 = eval_try.resid.iter().map(|&v| v * v).sum();
                        let armijo_ok = eval_try.phi.is_finite()
                            && phi.is_finite()
                            && eval_try.phi <= phi - 1e-4 * alpha * r_dot_step.max(0.0);
                        let resid_ok = r_try_norm2.is_finite() && r_try_norm2 < resid_norm2;
                        if armijo_ok || resid_ok {
                            lambda.copy_from_slice(&lambda_try);
                            w_best = eval_try.weights;
                            accepted = true;
                            break;
                        }
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    break;
                }
            }

            if !converged {
                // One final check in case the last accepted step met tolerance.
                let eval_end =
                    eval_dual_and_residual(d_pre, x_aux, pop_totals, cal_fun, &lambda, false)?;
                let rel_max = eval_end
                    .resid
                    .iter()
                    .zip(pop_totals.iter())
                    .map(|(&r, &t)| r.abs() / (1.0 + t.abs()))
                    .fold(0.0_f64, f64::max);
                if rel_max <= tol {
                    return Ok((eval_end.weights, lambda, qr));
                }
                return Err(SoError::ConvergenceFailure {
                    algorithm: format!("calibrate_greg ({cal_fun:?})"),
                    iterations: max_iter,
                    detail: format!(
                        "relative residual {rel_max:.3e} exceeded tol={tol:.3e} (bounds may be infeasible)"
                    ),
                });
            }

            Ok((w_best, lambda, qr))
        }
    }
}

/// Calibrate a [`SurveyDesign`] to auxiliary population totals $T_X$ using Deville & Särndal
/// (1992) generalized calibration (`Linear`, `Raking`, or bounded `Logit`).
///
/// Stores the pre-calibration-weighted equilibrated QR projection on the returned design so
/// all downstream Taylor variances automatically reflect exact post-calibration variance reduction.
///
/// # Errors
///
/// Returns [`SoError`] if dimensions mismatch, inputs are non-finite, `cal_fun` bounds are
/// invalid, `max_iter == 0`, `tol <= 0`, or damped Newton fails to converge.
pub fn calibrate_greg(
    design: &SurveyDesign,
    x_aux: MatRef<'_, f64>,
    pop_totals: &[f64],
    cal_fun: CalibrationFun,
    max_iter: usize,
    tol: f64,
) -> SoResult<SurveyDesign> {
    cal_fun.validate()?;
    let n = design.n_obs();
    let p = pop_totals.len();
    if x_aux.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "calibrate_greg x_aux rows".to_owned(),
            expected: n,
            actual: x_aux.nrows(),
        });
    }
    if p == 0 || x_aux.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "calibrate_greg x_aux columns".to_owned(),
            expected: p,
            actual: x_aux.ncols(),
        });
    }
    validate_finite_mat("x_aux", x_aux)?;
    validate_finite_slice("pop_totals", pop_totals)?;
    if max_iter == 0 {
        return Err(SoError::InvalidInput(
            "calibrate_greg requires max_iter >= 1".to_owned(),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "calibrate_greg requires finite positive tol, got {tol}"
        )));
    }

    let d_pre = design.weights().to_vec();
    let (w_post, _lambda, qr) =
        calibrate_greg_weights(&d_pre, x_aux, pop_totals, cal_fun, max_iter, tol, None)?;

    let step = CalibrationStep::Greg {
        qr: Box::new(qr),
        x_cal: x_aux.to_owned_mat(),
        d_pre,
        w_post: w_post.clone(),
    };
    Ok(design.with_calibration_step(w_post, step))
}

/// Post-stratify a [`ReplicateDesign`], calibrating full-sample weights AND every replicate
/// column independently in parallel against `pop_totals`.
///
/// # Errors
///
/// Returns [`SoError`] if validation fails or any replicate has a zero-weight post-stratum.
pub fn post_stratify_replicates(
    rep: &ReplicateDesign,
    strata_post: &[usize],
    pop_totals: &[f64],
) -> SoResult<ReplicateDesign> {
    let n = rep.n_obs();
    let _ = validate_margin(strata_post, pop_totals, n, "post_stratify_replicates")?;
    let w_full = post_stratify_weights(rep.weights(), strata_post, pop_totals)?;
    let r_count = rep.n_replicates();
    let rep_cols: Vec<Vec<f64>> = (0..r_count)
        .into_par_iter()
        .map(|r| {
            let col = rep.replicate_column(r);
            post_stratify_weights(&col, strata_post, pop_totals)
        })
        .collect::<SoResult<Vec<_>>>()?;

    let new_rep = Mat::from_fn(n, r_count, |i, r| rep_cols[r][i]);
    rep.with_calibrated_weights(w_full, new_rep)
}

/// Rake a [`ReplicateDesign`], calibrating full-sample weights AND every replicate column
/// independently in parallel against `margins`.
///
/// # Errors
///
/// Returns [`SoError`] if validation fails or IPF fails to converge on the full sample or any replicate.
pub fn rake_replicates(
    rep: &ReplicateDesign,
    margins: &[RakeMargin],
    max_iter: usize,
    tol: f64,
) -> SoResult<ReplicateDesign> {
    if margins.is_empty() {
        return Err(SoError::InvalidInput(
            "rake_replicates requires at least 1 margin".to_owned(),
        ));
    }
    if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(SoError::InvalidInput(
            "rake_replicates requires max_iter >= 1 and finite positive tol".to_owned(),
        ));
    }
    let n = rep.n_obs();
    for (m_idx, margin) in margins.iter().enumerate() {
        let _ = validate_margin(
            &margin.strata,
            &margin.pop_totals,
            n,
            &format!("rake_replicates margin {m_idx}"),
        )?;
    }
    let (w_full, _) = rake_weights(rep.weights(), margins, max_iter, tol)?;
    let r_count = rep.n_replicates();
    let rep_cols: Vec<Vec<f64>> = (0..r_count)
        .into_par_iter()
        .map(|r| {
            let col = rep.replicate_column(r);
            rake_weights(&col, margins, max_iter, tol).map(|(w, _)| w)
        })
        .collect::<SoResult<Vec<_>>>()?;

    let new_rep = Mat::from_fn(n, r_count, |i, r| rep_cols[r][i]);
    rep.with_calibrated_weights(w_full, new_rep)
}

/// Calibrate a [`ReplicateDesign`] via Deville–Särndal (`Linear`, `Raking`, or `Logit`),
/// warm-starting every replicate column in parallel from the full-sample Lagrange multipliers.
///
/// # Errors
///
/// Returns [`SoError`] if validation fails or calibration fails to converge on the full sample
/// or any replicate.
pub fn calibrate_greg_replicates(
    rep: &ReplicateDesign,
    x_aux: MatRef<'_, f64>,
    pop_totals: &[f64],
    cal_fun: CalibrationFun,
    max_iter: usize,
    tol: f64,
) -> SoResult<ReplicateDesign> {
    cal_fun.validate()?;
    let n = rep.n_obs();
    let p = pop_totals.len();
    if x_aux.nrows() != n || p == 0 || x_aux.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "calibrate_greg_replicates x_aux".to_owned(),
            expected: n,
            actual: x_aux.nrows(),
        });
    }
    validate_finite_mat("x_aux", x_aux)?;
    validate_finite_slice("pop_totals", pop_totals)?;
    if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(SoError::InvalidInput(
            "calibrate_greg_replicates requires max_iter >= 1 and finite positive tol".to_owned(),
        ));
    }

    let (w_full, lambda_full, _) = calibrate_greg_weights(
        rep.weights(),
        x_aux,
        pop_totals,
        cal_fun,
        max_iter,
        tol,
        None,
    )?;
    let r_count = rep.n_replicates();
    let rep_cols: Vec<Vec<f64>> = (0..r_count)
        .into_par_iter()
        .map(|r| {
            let col = rep.replicate_column(r);
            // Try warm start first; fall back to cold start (0) if warm start doesn't converge.
            calibrate_greg_weights(
                &col,
                x_aux,
                pop_totals,
                cal_fun,
                max_iter,
                tol,
                Some(&lambda_full),
            )
            .or_else(|_| {
                calibrate_greg_weights(&col, x_aux, pop_totals, cal_fun, max_iter, tol, None)
            })
            .map(|(w, _, _)| w)
        })
        .collect::<SoResult<Vec<_>>>()?;

    let new_rep = Mat::from_fn(n, r_count, |i, r| rep_cols[r][i]);
    rep.with_calibrated_weights(w_full, new_rep)
}
