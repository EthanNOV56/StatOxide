//! Mehrotra predictor-corrector primal-dual interior-point methods (IPM) for
//! Linear Programming (LP), Quantile Regression LP (Portnoy–Koenker bounded dual),
//! and Convex Quadratic Programming (QP).

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, LuSolver, Mat, MatRef, SvdSolver, col_ref_from_slice,
    col_to_vec, gram_xtwx, l2_norm, validate_finite_mat,
};

use crate::traits::{OptimStatus, vec_dot};

/// Configuration for Mehrotra primal-dual interior-point LP and QP solvers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IpmConfig {
    /// Maximum number of Mehrotra predictor-corrector iterations (default `200`).
    pub max_iter: usize,
    /// Relative KKT optimality tolerance applied to primal, dual, and gap residuals (default `1e-10`).
    pub tol: f64,
    /// Fraction-to-the-boundary step damping factor $\eta \in (0, 1)$ (default `0.995`).
    pub step_fraction: f64,
}

impl Default for IpmConfig {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-10,
            step_fraction: 0.995,
        }
    }
}

impl IpmConfig {
    /// Validate IPM configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`].
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "IpmConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("IpmConfig::tol", self.tol)?;
        validate_positive("IpmConfig::step_fraction", self.step_fraction)?;
        if self.step_fraction >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "IpmConfig::step_fraction must lie in (0, 1), got {}",
                self.step_fraction
            )));
        }
        Ok(())
    }
}

/// Solution of a standard-form Linear Program $\min c^\top x$ s.t. $A x = b, x \ge 0$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LpResult {
    /// Primal solution $x \ge 0$.
    pub x: Vec<f64>,
    /// Equality dual multipliers $y \in \mathbb{R}^m$.
    pub y: Vec<f64>,
    /// Dual slack multipliers $s \ge 0$ satisfying $A^\top y + s = c$.
    pub s: Vec<f64>,
    /// Primal objective value $c^\top x$.
    pub objective: f64,
    /// Relative primal feasibility residual $\|b - A x\|_2 / (1 + \|b\|_2)$.
    pub primal_residual: f64,
    /// Relative dual feasibility residual $\|c - A^\top y - s\|_2 / (1 + \|c\|_2)$.
    pub dual_residual: f64,
    /// Relative duality gap $|c^\top x - b^\top y| / (1 + |c^\top x| + |b^\top y|)$.
    pub duality_gap: f64,
    /// Mean complementarity $\mu = x^\top s / n$.
    pub complementarity: f64,
    /// Number of Mehrotra iterations executed.
    pub iterations: usize,
    /// `true` if all KKT residuals satisfied `config.tol`.
    pub converged: bool,
    /// Terminal status.
    pub status: OptimStatus,
}

/// Solution of a Quantile Regression problem $\min_\beta \sum_i \rho_\tau(y_i - x_i^\top \beta)$
/// solved via the Portnoy–Koenker bounded-dual LP formulation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileLpResult {
    /// Estimated quantile regression coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coef: Vec<f64>,
    /// Exact check-loss objective $\sum_{i=1}^n \rho_\tau(y_i - x_i^\top \hat{\beta})$.
    pub check_loss: f64,
    /// Number of interior-point iterations executed.
    pub iterations: usize,
    /// `true` if the underlying LP converged within tolerance.
    pub converged: bool,
    /// Full primal-dual LP solution diagnostics.
    pub lp_result: LpResult,
}

/// Solution of a convex Quadratic Program
/// $\min \frac{1}{2} x^\top H x + c^\top x$ s.t. $A x = b,\; G x \le h$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QpResult {
    /// Primal solution $x \in \mathbb{R}^n$.
    pub x: Vec<f64>,
    /// Equality dual multipliers $y \in \mathbb{R}^p$ (empty if no equalities).
    pub y: Vec<f64>,
    /// Inequality dual multipliers $z \ge 0$ (empty if no inequalities).
    pub z: Vec<f64>,
    /// Inequality primal slacks $s = h - G x \ge 0$ (empty if no inequalities).
    pub s: Vec<f64>,
    /// Primal objective value $\frac{1}{2} x^\top H x + c^\top x$.
    pub objective: f64,
    /// Relative primal feasibility residual $\max(\text{eq\_res}, \text{ineq\_res})$.
    pub primal_residual: f64,
    /// Relative dual stationarity residual $\|H x + c + A^\top y + G^\top z\|_2 / (1 + \|c\|_2 + \|H x\|_2)$.
    pub dual_residual: f64,
    /// Relative duality gap $s^\top z / (1 + |p_{\text{obj}}| + |d_{\text{obj}}|)$.
    pub duality_gap: f64,
    /// Mean complementarity $\mu = s^\top z / m$ (`0.0` when $m = 0$).
    pub complementarity: f64,
    /// Number of Mehrotra iterations executed.
    pub iterations: usize,
    /// `true` if all KKT residuals satisfied `config.tol`.
    pub converged: bool,
    /// Terminal status.
    pub status: OptimStatus,
}

// ============================================================================
// Internal regularized Cholesky, Schur-complement KKT & iterative refinement
// ============================================================================

/// Factor a symmetric positive (semi-)definite matrix using diagonal-relative
/// Tikhonov regularization so large active-set weights do not pollute $O(1)$ rows.
fn factor_regularized_spd(m_unreg: MatRef<'_, f64>) -> SoResult<CholeskySolver> {
    let n = m_unreg.nrows();
    let shifts = [0.0, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3];

    let mut work = m_unreg.to_owned_mat();
    for &shift in &shifts {
        if shift > 0.0 {
            for i in 0..n {
                let diag = m_unreg[(i, i)];
                work[(i, i)] = diag + shift * diag.abs().max(1.0);
            }
        }
        if let Ok(chol) = CholeskySolver::factor(work.as_ref()) {
            return Ok(chol);
        }
    }
    Err(SoError::SingularMatrix(
        "IPM normal-equation matrix remained indefinite after diagonal regularization".to_owned(),
    ))
}

fn solve_spd_refined(
    chol: &CholeskySolver,
    m_unreg: MatRef<'_, f64>,
    rhs: &[f64],
) -> SoResult<Vec<f64>> {
    let n = rhs.len();
    let mut x = col_to_vec(chol.solve(col_ref_from_slice(rhs))?.as_ref());
    let rhs_norm = l2_norm(rhs).max(1.0);

    let mut mx = vec![0.0_f64; n];
    let mut res = vec![0.0_f64; n];
    for _ in 0..2 {
        so_linalg::mat_vec_mul_into(m_unreg, &x, &mut mx)?;
        for ((ri, &bi), &mxi) in res.iter_mut().zip(rhs.iter()).zip(mx.iter()) {
            *ri = bi - mxi;
        }
        let res_norm = l2_norm(&res);
        if res_norm <= 1e-13 * rhs_norm {
            break;
        }
        let corr = col_to_vec(chol.solve(col_ref_from_slice(&res))?.as_ref());
        let mut x_cand = x.clone();
        for (xc, &dc) in x_cand.iter_mut().zip(corr.iter()) {
            *xc += dc;
        }
        so_linalg::mat_vec_mul_into(m_unreg, &x_cand, &mut mx)?;
        let mut new_res_sq = 0.0_f64;
        for (&bi, &mxi) in rhs.iter().zip(mx.iter()) {
            let d = bi - mxi;
            new_res_sq += d * d;
        }
        if new_res_sq.sqrt() < res_norm {
            x = x_cand;
        } else {
            break;
        }
    }
    Ok(x)
}

fn max_positive_step(v: &[f64], dv: &[f64]) -> f64 {
    let mut alpha = 1.0_f64;
    for (&vi, &dvi) in v.iter().zip(dv.iter()) {
        if dvi < 0.0 {
            let ratio = -vi / dvi;
            if ratio < alpha {
                alpha = ratio;
            }
        }
    }
    alpha.max(0.0)
}

// ============================================================================
// Standard-form Linear Programming (Mehrotra Predictor-Corrector IPM)
// ============================================================================

struct LpKktStep {
    dx: Vec<f64>,
    dy: Vec<f64>,
    ds: Vec<f64>,
}

struct LpFactorContext<'a> {
    a: MatRef<'a, f64>,
    m_unreg: MatRef<'a, f64>,
    chol: &'a CholeskySolver,
    d: &'a [f64],
    s: &'a [f64],
}

fn solve_lp_kkt(
    ctx: &LpFactorContext<'_>,
    rp: &[f64],
    rd: &[f64],
    rc: &[f64],
) -> SoResult<LpKktStep> {
    let m = ctx.a.nrows();
    let n = ctx.a.ncols();

    // v = D * r_d - S^{-1} * r_c, rhs = r_p + A * v
    let mut v = vec![0.0_f64; n];
    for (((vi, &di), &rdi), (&rci, &si)) in v
        .iter_mut()
        .zip(ctx.d.iter())
        .zip(rd.iter())
        .zip(rc.iter().zip(ctx.s.iter()))
    {
        *vi = di * rdi - rci / si.max(1e-30);
    }

    let mut av = vec![0.0_f64; m];
    so_linalg::mat_vec_mul_into(ctx.a, &v, &mut av)?;
    let rhs: Vec<f64> = rp.iter().zip(av.iter()).map(|(&r, &a)| r + a).collect();

    let dy = solve_spd_refined(ctx.chol, ctx.m_unreg, &rhs)?;

    let mut at_dy = vec![0.0_f64; n];
    so_linalg::mat_vec_mul_into(ctx.a.transpose(), &dy, &mut at_dy)?;

    let mut ds = vec![0.0_f64; n];
    let mut dx = vec![0.0_f64; n];
    for (((dsi, dxi), (&rdi, &at_i)), ((&di, &rci), &si)) in ds
        .iter_mut()
        .zip(dx.iter_mut())
        .zip(rd.iter().zip(at_dy.iter()))
        .zip(ctx.d.iter().zip(rc.iter()).zip(ctx.s.iter()))
    {
        *dsi = rdi - at_i;
        *dxi = di * (at_i - rdi) + rci / si.max(1e-30);
    }

    Ok(LpKktStep { dx, dy, ds })
}

/// Solve a standard-form Linear Program
/// $$\min_{x \in \mathbb{R}^n} c^\top x \quad \text{s.t.} \quad A x = b, \; x \ge 0$$
/// via Mehrotra's predictor-corrector primal-dual interior-point method with
/// regularized Cholesky normal equations $A D A^\top$ and iterative refinement.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid problem dimensions or non-finite data, or
/// [`SoError::SingularMatrix`] if the constraint matrix cannot be regularized.
pub fn solve_lp(
    c: &[f64],
    a: MatRef<'_, f64>,
    b: &[f64],
    config: &IpmConfig,
) -> SoResult<LpResult> {
    config.validate()?;
    let m = a.nrows();
    let n = a.ncols();
    if m == 0 || n == 0 {
        return Err(SoError::InvalidInput(format!(
            "solve_lp: constraint matrix A must be non-empty, got {m}x{n}"
        )));
    }
    validate_finite_mat("a", a)?;
    if c.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_lp cost vector c".to_owned(),
            expected: n,
            actual: c.len(),
        });
    }
    if b.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "solve_lp rhs vector b".to_owned(),
            expected: m,
            actual: b.len(),
        });
    }
    validate_finite_slice("c", c)?;
    validate_finite_slice("b", b)?;

    // Mehrotra (1992) starting point heuristic via A A^T
    let mut aat = Mat::<f64>::zeros(m, m);
    for r1 in 0..m {
        for r2 in r1..m {
            let mut sum = 0.0_f64;
            for j in 0..n {
                sum += a[(r1, j)] * a[(r2, j)];
            }
            aat[(r1, r2)] = sum;
            aat[(r2, r1)] = sum;
        }
    }
    let aat_chol = factor_regularized_spd(aat.as_ref())?;
    let u = solve_spd_refined(&aat_chol, aat.as_ref(), b)?;
    let mut x = vec![0.0_f64; n];
    so_linalg::mat_vec_mul_into(a.transpose(), &u, &mut x)?;

    let mut ac = vec![0.0_f64; m];
    so_linalg::mat_vec_mul_into(a, c, &mut ac)?;
    let mut y = solve_spd_refined(&aat_chol, aat.as_ref(), &ac)?;
    let mut at_y = vec![0.0_f64; n];
    so_linalg::mat_vec_mul_into(a.transpose(), &y, &mut at_y)?;
    let mut s: Vec<f64> = c
        .iter()
        .zip(at_y.iter())
        .map(|(&ci, &ay)| ci - ay)
        .collect();

    let min_x = x.iter().copied().fold(f64::INFINITY, f64::min);
    let min_s = s.iter().copied().fold(f64::INFINITY, f64::min);
    let dx0 = (-1.5 * min_x).max(0.0);
    let ds0 = (-1.5 * min_s).max(0.0);
    for xi in &mut x {
        *xi += dx0;
    }
    for si in &mut s {
        *si += ds0;
    }
    let xs = vec_dot(&x, &s);
    let sum_x: f64 = x.iter().sum();
    let sum_s: f64 = s.iter().sum();
    let dx_hat = if sum_s > 0.0 { 0.5 * xs / sum_s } else { 1.0 };
    let ds_hat = if sum_x > 0.0 { 0.5 * xs / sum_x } else { 1.0 };
    for xi in &mut x {
        *xi = (*xi + dx_hat).max(1e-2);
    }
    for si in &mut s {
        *si = (*si + ds_hat).max(1e-2);
    }

    let b_norm = l2_norm(b);
    let c_norm = l2_norm(c);

    let mut ax = vec![0.0_f64; m];
    let mut rp = vec![0.0_f64; m];
    let mut rd = vec![0.0_f64; n];
    let mut rc = vec![0.0_f64; n];
    let mut d = vec![0.0_f64; n];
    let mut m_mat = Mat::<f64>::zeros(m, m);

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut primal_residual = f64::INFINITY;
    let mut dual_residual = f64::INFINITY;
    let mut duality_gap = f64::INFINITY;
    let mut complementarity = f64::INFINITY;

    for iter in 0..config.max_iter {
        so_linalg::mat_vec_mul_into(a, &x, &mut ax)?;
        so_linalg::mat_vec_mul_into(a.transpose(), &y, &mut at_y)?;
        for ((rpi, &bi), &axi) in rp.iter_mut().zip(b.iter()).zip(ax.iter()) {
            *rpi = bi - axi;
        }
        for (((rdi, &ci), &ay), &si) in rd.iter_mut().zip(c.iter()).zip(at_y.iter()).zip(s.iter()) {
            *rdi = ci - ay - si;
        }

        let p_obj = vec_dot(c, &x);
        let d_obj = vec_dot(b, &y);
        let mu = vec_dot(&x, &s) / (n as f64);

        primal_residual = l2_norm(&rp) / (1.0 + b_norm);
        dual_residual = l2_norm(&rd) / (1.0 + c_norm);
        duality_gap = (p_obj - d_obj).abs() / (1.0 + p_obj.abs() + d_obj.abs());
        complementarity = mu;

        if primal_residual <= config.tol
            && dual_residual <= config.tol
            && duality_gap <= config.tol
            && mu <= config.tol
        {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        if !p_obj.is_finite() || !d_obj.is_finite() || l2_norm(&x) > 1e15 || l2_norm(&y) > 1e15 {
            status = OptimStatus::Stagnated;
            break;
        }

        for ((di, &xi), &si) in d.iter_mut().zip(x.iter()).zip(s.iter()) {
            *di = xi / si.max(1e-30);
        }

        // Form M = A diag(d) A^T (symmetric m x m)
        for r1 in 0..m {
            for r2 in r1..m {
                let mut sum = 0.0_f64;
                for (j, &dj) in d.iter().enumerate() {
                    sum += a[(r1, j)] * dj * a[(r2, j)];
                }
                m_mat[(r1, r2)] = sum;
                m_mat[(r2, r1)] = sum;
            }
        }

        let Ok(chol) = factor_regularized_spd(m_mat.as_ref()) else {
            status = OptimStatus::Stagnated;
            break;
        };
        let ctx = LpFactorContext {
            a,
            m_unreg: m_mat.as_ref(),
            chol: &chol,
            d: &d,
            s: &s,
        };

        // Predictor (affine-scaling) step
        for ((rci, &xi), &si) in rc.iter_mut().zip(x.iter()).zip(s.iter()) {
            *rci = -xi * si;
        }
        let Ok(aff) = solve_lp_kkt(&ctx, &rp, &rd, &rc) else {
            status = OptimStatus::Stagnated;
            break;
        };

        let alpha_p_aff = max_positive_step(&x, &aff.dx);
        let alpha_d_aff = max_positive_step(&s, &aff.ds);

        let mut mu_aff = 0.0_f64;
        for ((&xi, &dxi), (&si, &dsi)) in
            x.iter().zip(aff.dx.iter()).zip(s.iter().zip(aff.ds.iter()))
        {
            mu_aff += (xi + alpha_p_aff * dxi) * (si + alpha_d_aff * dsi);
        }
        mu_aff /= n as f64;
        let sigma = if mu > 0.0 {
            (mu_aff / mu).powi(3).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Corrector + centering step (reusing Cholesky factor)
        for (((rci, (&xi, &si)), &dxi), &dsi) in rc
            .iter_mut()
            .zip(x.iter().zip(s.iter()))
            .zip(aff.dx.iter())
            .zip(aff.ds.iter())
        {
            *rci = -xi * si - dxi * dsi + sigma * mu;
        }
        let Ok(step) = solve_lp_kkt(&ctx, &rp, &rd, &rc) else {
            status = OptimStatus::Stagnated;
            break;
        };

        let eta = config.step_fraction;
        let alpha_p = (eta * max_positive_step(&x, &step.dx)).min(1.0);
        let alpha_d = (eta * max_positive_step(&s, &step.ds)).min(1.0);

        if alpha_p <= 1e-15 && alpha_d <= 1e-15 {
            status = OptimStatus::Stagnated;
            break;
        }

        for ((xi, &dxi), (si, &dsi)) in x
            .iter_mut()
            .zip(step.dx.iter())
            .zip(s.iter_mut().zip(step.ds.iter()))
        {
            *xi = (*xi + alpha_p * dxi).max(1e-30);
            *si = (*si + alpha_d * dsi).max(1e-30);
        }
        for (yi, &dyi) in y.iter_mut().zip(step.dy.iter()) {
            *yi += alpha_d * dyi;
        }
    }

    let objective = vec_dot(c, &x);
    Ok(LpResult {
        x,
        y,
        s,
        objective,
        primal_residual,
        dual_residual,
        duality_gap,
        complementarity,
        iterations,
        converged: status == OptimStatus::Converged,
        status,
    })
}

enum QrNormalFactor {
    Chol(CholeskySolver),
    Svd(SvdSolver),
}

impl QrNormalFactor {
    fn factor(xqx: MatRef<'_, f64>) -> SoResult<Self> {
        if let Ok(chol) = factor_regularized_spd(xqx) {
            return Ok(Self::Chol(chol));
        }
        Ok(Self::Svd(SvdSolver::factor_thin(xqx)?))
    }

    fn solve_into(&self, xqx_unreg: MatRef<'_, f64>, rhs: &[f64], out: &mut [f64]) -> SoResult<()> {
        let sol = match self {
            Self::Chol(chol) => solve_spd_refined(chol, xqx_unreg, rhs)?,
            Self::Svd(svd) => col_to_vec(svd.solve_ls(col_ref_from_slice(rhs), None)?.as_ref()),
        };
        out.copy_from_slice(&sol);
        Ok(())
    }
}

struct QrSchurContext<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    xb: &'a [f64],
    r_b: &'a [f64],
    r_u: &'a [f64],
    d: &'a [f64],
    s: &'a [f64],
    z: &'a [f64],
    w: &'a [f64],
    den: &'a [f64],
    q: &'a [f64],
    xqx: MatRef<'a, f64>,
    factor: &'a QrNormalFactor,
}

struct QrStepBuf {
    db: Vec<f64>,
    dd: Vec<f64>,
    ds: Vec<f64>,
    dz: Vec<f64>,
    dw: Vec<f64>,
    q_xi: Vec<f64>,
    rhs: Vec<f64>,
    xdb: Vec<f64>,
}

impl QrStepBuf {
    fn new(n: usize, p: usize) -> Self {
        Self {
            db: vec![0.0_f64; p],
            dd: vec![0.0_f64; n],
            ds: vec![0.0_f64; n],
            dz: vec![0.0_f64; n],
            dw: vec![0.0_f64; n],
            q_xi: vec![0.0_f64; n],
            rhs: vec![0.0_f64; p],
            xdb: vec![0.0_f64; n],
        }
    }
}

/// Solve one Portnoy–Koenker Frisch–Newton step via the analytical diagonal Schur complement
/// reducing the $(p + n) \times 2 n$ LP KKT system to a $p \times p$ SPD system
/// $(X^\top Q X) \Delta \beta = X^\top (q \circ \xi) - r_b$.
///
/// All back-substitutions divide strictly by $\text{den}_i = z_i s_i + w_i d_i$ (zero
/// division by tiny $d_i$ or $s_i$), preserving full machine precision at active vertices.
fn solve_qr_schur_step(
    ctx: &QrSchurContext<'_>,
    cdz: &[f64],
    csw: &[f64],
    out: &mut QrStepBuf,
) -> SoResult<()> {
    for (((q_xi_i, (&di, &si)), ((&yi, &xbi), (&wi, &rui))), ((&cdz_i, &csw_i), &den_i)) in out
        .q_xi
        .iter_mut()
        .zip(ctx.d.iter().zip(ctx.s.iter()))
        .zip(
            ctx.y
                .iter()
                .zip(ctx.xb.iter())
                .zip(ctx.w.iter().zip(ctx.r_u.iter())),
        )
        .zip(cdz.iter().zip(csw.iter()).zip(ctx.den.iter()))
    {
        *q_xi_i = (di * si * (yi - xbi) + di * wi * rui + si * cdz_i - di * csw_i) / den_i;
    }

    so_linalg::mat_vec_mul_into(ctx.x.transpose(), &out.q_xi, &mut out.rhs)?;
    for (rhs_j, &rb_j) in out.rhs.iter_mut().zip(ctx.r_b.iter()) {
        *rhs_j -= rb_j;
    }

    ctx.factor.solve_into(ctx.xqx, &out.rhs, &mut out.db)?;
    so_linalg::mat_vec_mul_into(ctx.x, &out.db, &mut out.xdb)?;

    for (
        (((dd_i, ds_i), (dz_i, dw_i)), ((&q_xi_i, &qi), (&xdb_i, &rui))),
        (((&yi, &xbi), (&di, &si)), ((&zi, &wi), ((&cdz_i, &csw_i), &den_i))),
    ) in out
        .dd
        .iter_mut()
        .zip(out.ds.iter_mut())
        .zip(out.dz.iter_mut().zip(out.dw.iter_mut()))
        .zip(
            out.q_xi
                .iter()
                .zip(ctx.q.iter())
                .zip(out.xdb.iter().zip(ctx.r_u.iter())),
        )
        .zip(
            ctx.y
                .iter()
                .zip(ctx.xb.iter())
                .zip(ctx.d.iter().zip(ctx.s.iter()))
                .zip(
                    ctx.z
                        .iter()
                        .zip(ctx.w.iter())
                        .zip(cdz.iter().zip(csw.iter()).zip(ctx.den.iter())),
                ),
        )
    {
        let dd_val = q_xi_i - qi * xdb_i;
        *dd_i = dd_val;
        *ds_i = rui - dd_val;

        let psi = yi - xbi - xdb_i;
        let common = wi * cdz_i + zi * csw_i - zi * wi * rui;
        *dz_i = -zi + (common - zi * si * psi) / den_i;
        *dw_i = -wi + (common + wi * di * psi) / den_i;
    }

    Ok(())
}

/// Solve linear Quantile Regression $\min_\beta \sum_{i=1}^n \rho_\tau(y_i - x_i^\top \beta)$
/// for $\tau \in (0, 1)$ via the **Portnoy–Koenker (1997) Frisch–Newton Mehrotra
/// predictor-corrector interior-point solver** on the bounded-dual LP:
///
/// $$\min_{d, s \ge 0} -y^\top d \quad \text{s.t.} \quad X^\top d = (1 - \tau) X^\top \mathbf{1}_n,\; d + s = \mathbf{1}_n.$$
///
/// Eliminating $(d, s, z, w)$ analytically via the diagonal weights
/// $q_i = (z_i / d_i + w_i / s_i)^{-1} = d_i s_i / (z_i s_i + w_i d_i)$ reduces every
/// Mehrotra predictor and corrector step to a single $p \times p$ SPD Cholesky solve on
/// $X^\top Q X$ in $O(n p^2 + p^3)$ time with zero $n \times n$ matrix allocations.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] if `x`, `y`, `tau`, or `config` are invalid.
pub fn solve_quantile_lp(
    x: MatRef<'_, f64>,
    y: &[f64],
    tau: f64,
    config: &IpmConfig,
) -> SoResult<QuantileLpResult> {
    config.validate()?;
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "solve_quantile_lp: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    validate_finite_mat("x", x)?;
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_quantile_lp response y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_slice("y", y)?;
    if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "solve_quantile_lp: quantile tau must lie strictly in (0, 1), got {tau}"
        )));
    }

    // Exact bounded-dual RHS: b_eq = (1 - tau) * X^T * 1_n
    let mut b_eq = vec![0.0_f64; p];
    for (j, b_slot) in b_eq.iter_mut().enumerate() {
        let mut col_sum = 0.0_f64;
        for i in 0..n {
            col_sum += x[(i, j)];
        }
        *b_slot = (1.0 - tau) * col_sum;
    }

    // Primal-feasible starting point: d = 1 - tau, s = tau (r_b = 0, r_u = 0 identically)
    let mut d = vec![1.0 - tau; n];
    let mut s = vec![tau; n];

    // Dual-feasible OLS warm start via rank-revealing ColPivQrSolver (r_y = 0 identically)
    let mut beta =
        match ColPivQrSolver::factor(x, None).and_then(|qr| qr.solve_ls(col_ref_from_slice(y))) {
            Ok(sol) => col_to_vec(sol.as_ref()),
            Err(_) => vec![0.0_f64; p],
        };

    let mut xb = vec![0.0_f64; n];
    so_linalg::mat_vec_mul_into(x, &beta, &mut xb)?;
    let mean_abs_r: f64 = y
        .iter()
        .zip(xb.iter())
        .map(|(&yi, &xbi)| (yi - xbi).abs())
        .sum::<f64>()
        / (n as f64);
    let delta0 = 0.5 * mean_abs_r.max(1.0);
    let mut w: Vec<f64> = y
        .iter()
        .zip(xb.iter())
        .map(|(&yi, &xbi)| (yi - xbi).max(0.0) + delta0)
        .collect();
    let mut z: Vec<f64> = y
        .iter()
        .zip(xb.iter())
        .map(|(&yi, &xbi)| (xbi - yi).max(0.0) + delta0)
        .collect();

    let b_norm = (vec_dot(&b_eq, &b_eq) + (n as f64)).sqrt();
    let c_norm = l2_norm(y);

    let mut xtd = vec![0.0_f64; p];
    let mut r_b = vec![0.0_f64; p];
    let mut r_u = vec![0.0_f64; n];
    let mut r_y = vec![0.0_f64; n];
    let mut den = vec![0.0_f64; n];
    let mut q = vec![0.0_f64; n];
    let zeros = vec![0.0_f64; n];
    let mut cdz = vec![0.0_f64; n];
    let mut csw = vec![0.0_f64; n];
    let mut aff = QrStepBuf::new(n, p);
    let mut step = QrStepBuf::new(n, p);

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut primal_residual = f64::INFINITY;
    let mut dual_residual = f64::INFINITY;
    let mut duality_gap = f64::INFINITY;
    let mut complementarity = f64::INFINITY;

    for iter in 0..config.max_iter {
        so_linalg::mat_vec_mul_into(x, &beta, &mut xb)?;
        so_linalg::mat_vec_mul_into(x.transpose(), &d, &mut xtd)?;

        for ((rb_j, &beq_j), &xtd_j) in r_b.iter_mut().zip(b_eq.iter()).zip(xtd.iter()) {
            *rb_j = beq_j - xtd_j;
        }
        for ((ru_i, &di), &si) in r_u.iter_mut().zip(d.iter()).zip(s.iter()) {
            *ru_i = 1.0 - di - si;
        }
        for ((((ry_i, &yi), &xbi), &wi), &zi) in r_y
            .iter_mut()
            .zip(y.iter())
            .zip(xb.iter())
            .zip(w.iter())
            .zip(z.iter())
        {
            *ry_i = yi - xbi - wi + zi;
        }

        let p_obj = -vec_dot(y, &d);
        let sum_w: f64 = w.iter().sum();
        let d_obj = -vec_dot(&b_eq, &beta) - sum_w;
        let mu = (vec_dot(&d, &z) + vec_dot(&s, &w)) / (2.0 * (n as f64));

        primal_residual = (vec_dot(&r_b, &r_b) + vec_dot(&r_u, &r_u)).sqrt() / (1.0 + b_norm);
        dual_residual = l2_norm(&r_y) / (1.0 + c_norm);
        duality_gap = (p_obj - d_obj).abs() / (1.0 + p_obj.abs() + d_obj.abs());
        complementarity = mu;

        if primal_residual <= config.tol
            && dual_residual <= config.tol
            && duality_gap <= config.tol
            && mu <= config.tol
        {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        if !p_obj.is_finite() || !d_obj.is_finite() || l2_norm(&beta) > 1e15 {
            status = OptimStatus::Stagnated;
            break;
        }

        for ((den_i, q_i), ((&di, &si), (&zi, &wi))) in den
            .iter_mut()
            .zip(q.iter_mut())
            .zip(d.iter().zip(s.iter()).zip(z.iter().zip(w.iter())))
        {
            let denom = (zi * si + wi * di).max(1e-300);
            *den_i = denom;
            *q_i = (di * si) / denom;
        }

        // Form p x p weighted Gram matrix X^T Q X via SIMD GEMM and factor ONCE per iteration
        let Ok(xqx) = gram_xtwx(x, &q) else {
            status = OptimStatus::Stagnated;
            break;
        };
        let Ok(factor) = QrNormalFactor::factor(xqx.as_ref()) else {
            status = OptimStatus::Stagnated;
            break;
        };

        let ctx = QrSchurContext {
            x,
            y,
            xb: &xb,
            r_b: &r_b,
            r_u: &r_u,
            d: &d,
            s: &s,
            z: &z,
            w: &w,
            den: &den,
            q: &q,
            xqx: xqx.as_ref(),
            factor: &factor,
        };

        // 1. Mehrotra affine-scaling predictor step (cdz = 0, csw = 0)
        if solve_qr_schur_step(&ctx, &zeros, &zeros, &mut aff).is_err() {
            status = OptimStatus::Stagnated;
            break;
        }

        let alpha_p_aff = max_positive_step(&d, &aff.dd).min(max_positive_step(&s, &aff.ds));
        let alpha_d_aff = max_positive_step(&z, &aff.dz).min(max_positive_step(&w, &aff.dw));

        let mut mu_aff = 0.0_f64;
        for ((((&di, &ddi), (&zi, &dzi)), (&si, &dsi)), (&wi, &dwi)) in d
            .iter()
            .zip(aff.dd.iter())
            .zip(z.iter().zip(aff.dz.iter()))
            .zip(s.iter().zip(aff.ds.iter()))
            .zip(w.iter().zip(aff.dw.iter()))
        {
            mu_aff += (di + alpha_p_aff * ddi) * (zi + alpha_d_aff * dzi)
                + (si + alpha_p_aff * dsi) * (wi + alpha_d_aff * dwi);
        }
        mu_aff /= 2.0 * (n as f64);
        let sigma = if mu > 0.0 {
            (mu_aff / mu).powi(3).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 2. Mehrotra corrector + centering step (reusing the same p x p Cholesky factor)
        let target_mu = sigma * mu;
        for ((cdz_i, csw_i), ((&ddi, &dzi), (&dsi, &dwi))) in
            cdz.iter_mut().zip(csw.iter_mut()).zip(
                aff.dd
                    .iter()
                    .zip(aff.dz.iter())
                    .zip(aff.ds.iter().zip(aff.dw.iter())),
            )
        {
            *cdz_i = target_mu - ddi * dzi;
            *csw_i = target_mu - dsi * dwi;
        }
        if solve_qr_schur_step(&ctx, &cdz, &csw, &mut step).is_err() {
            status = OptimStatus::Stagnated;
            break;
        }

        let eta = config.step_fraction;
        let alpha_p =
            (eta * max_positive_step(&d, &step.dd).min(max_positive_step(&s, &step.ds))).min(1.0);
        let alpha_d =
            (eta * max_positive_step(&z, &step.dz).min(max_positive_step(&w, &step.dw))).min(1.0);

        if alpha_p <= 1e-15 && alpha_d <= 1e-15 {
            status = OptimStatus::Stagnated;
            break;
        }

        for (bj, &dbj) in beta.iter_mut().zip(step.db.iter()) {
            *bj += alpha_d * dbj;
        }
        for (((di, &ddi), (si, &dsi)), ((zi, &dzi), (wi, &dwi))) in d
            .iter_mut()
            .zip(step.dd.iter())
            .zip(s.iter_mut().zip(step.ds.iter()))
            .zip(
                z.iter_mut()
                    .zip(step.dz.iter())
                    .zip(w.iter_mut().zip(step.dw.iter())),
            )
        {
            *di = (*di + alpha_p * ddi).max(1e-30);
            *si = (*si + alpha_p * dsi).max(1e-30);
            *zi = (*zi + alpha_d * dzi).max(1e-30);
            *wi = (*wi + alpha_d * dwi).max(1e-30);
        }
    }

    so_linalg::mat_vec_mul_into(x, &beta, &mut xb)?;
    let mut check_loss = 0.0_f64;
    for (&yi, &fi) in y.iter().zip(xb.iter()) {
        let r = yi - fi;
        check_loss += if r >= 0.0 { tau * r } else { (tau - 1.0) * r };
    }

    let objective = -vec_dot(y, &d);
    let mut lp_x = Vec::with_capacity(2 * n);
    lp_x.extend_from_slice(&d);
    lp_x.extend_from_slice(&s);

    let mut lp_y = Vec::with_capacity(p + n);
    lp_y.extend(beta.iter().map(|&v| -v));
    lp_y.extend(w.iter().map(|&v| -v));

    let mut lp_s = Vec::with_capacity(2 * n);
    lp_s.extend_from_slice(&z);
    lp_s.extend_from_slice(&w);

    let converged = status == OptimStatus::Converged;
    let lp_result = LpResult {
        x: lp_x,
        y: lp_y,
        s: lp_s,
        objective,
        primal_residual,
        dual_residual,
        duality_gap,
        complementarity,
        iterations,
        converged,
        status,
    };

    Ok(QuantileLpResult {
        coef: beta,
        check_loss,
        iterations,
        converged,
        lp_result,
    })
}

// ============================================================================
// Convex Quadratic Programming (Mehrotra IPM + SPD Schur-Complement KKT)
// ============================================================================

/// Pure-SPD Schur-complement factorization of the QP saddle-point system
/// $\begin{bmatrix} H_{\text{aug}} & A^\top \\ A & 0 \end{bmatrix}$.
///
/// Factoring $H_{\text{aug}}$ and $S = A H_{\text{aug}}^{-1} A^\top$ separately via
/// `CholeskySolver` is invariant to extreme diagonal scaling ($w_i = z_i / s_i \sim 10^{12}$)
/// that can otherwise trigger false singularity rejections in unscaled LU pivoting.
struct QpSchurFactor {
    chol_h: CholeskySolver,
    /// When $p > 0$: `(Y = H_aug^{-1} A^T, chol_s = Cholesky(A Y))`.
    schur: Option<(Mat<f64>, CholeskySolver)>,
    n: usize,
    p: usize,
}

impl QpSchurFactor {
    fn factor(h_aug: MatRef<'_, f64>, eq_a: Option<MatRef<'_, f64>>) -> SoResult<Self> {
        let n = h_aug.nrows();
        let chol_h = factor_regularized_spd(h_aug)?;
        let Some(a) = eq_a.filter(|m| m.nrows() > 0) else {
            return Ok(Self {
                chol_h,
                schur: None,
                n,
                p: 0,
            });
        };

        let p = a.nrows();
        let y_mat = chol_h.solve_mat(a.transpose())?;

        // S = A * Y (symmetric p x p SPD)
        let mut s_mat = Mat::<f64>::zeros(p, p);
        for r1 in 0..p {
            for r2 in r1..p {
                let mut sum = 0.0_f64;
                for j in 0..n {
                    sum += a[(r1, j)] * y_mat[(j, r2)];
                }
                s_mat[(r1, r2)] = sum;
                s_mat[(r2, r1)] = sum;
            }
        }
        let chol_s = factor_regularized_spd(s_mat.as_ref())?;
        Ok(Self {
            chol_h,
            schur: Some((y_mat, chol_s)),
            n,
            p,
        })
    }

    fn solve_once(
        &self,
        eq_a: Option<MatRef<'_, f64>>,
        r1: &[f64],
        r2: &[f64],
    ) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let mut u = col_to_vec(self.chol_h.solve(col_ref_from_slice(r1))?.as_ref());

        let Some((y_mat, chol_s)) = &self.schur else {
            return Ok((u, Vec::new()));
        };
        let Some(a) = eq_a else {
            return Ok((u, Vec::new()));
        };

        // S * dy = A * u - r2
        let mut au = vec![0.0_f64; self.p];
        so_linalg::mat_vec_mul_into(a, &u, &mut au)?;
        let rhs_s: Vec<f64> = au
            .iter()
            .zip(r2.iter())
            .map(|(&aui, &r2i)| aui - r2i)
            .collect();
        let dy = col_to_vec(chol_s.solve(col_ref_from_slice(&rhs_s))?.as_ref());

        // dx = u - Y * dy
        let mut y_dy = vec![0.0_f64; self.n];
        so_linalg::mat_vec_mul_into(y_mat.as_ref(), &dy, &mut y_dy)?;
        for (ui, &yi) in u.iter_mut().zip(y_dy.iter()) {
            *ui -= yi;
        }
        Ok((u, dy))
    }

    fn solve_refined(
        &self,
        h_aug_unreg: MatRef<'_, f64>,
        eq_a: Option<MatRef<'_, f64>>,
        r1: &[f64],
        r2: &[f64],
    ) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let (mut dx, mut dy) = self.solve_once(eq_a, r1, r2)?;
        let rhs_norm = (vec_dot(r1, r1) + vec_dot(r2, r2)).sqrt().max(1.0);

        let mut h_dx = vec![0.0_f64; self.n];
        let mut at_dy = vec![0.0_f64; self.n];
        let mut a_dx = vec![0.0_f64; self.p];
        let mut res1 = vec![0.0_f64; self.n];
        let mut res2 = vec![0.0_f64; self.p];

        for _ in 0..2 {
            so_linalg::mat_vec_mul_into(h_aug_unreg, &dx, &mut h_dx)?;
            if let Some(a) = eq_a.filter(|m| m.nrows() > 0) {
                so_linalg::mat_vec_mul_into(a.transpose(), &dy, &mut at_dy)?;
                so_linalg::mat_vec_mul_into(a, &dx, &mut a_dx)?;
            } else {
                at_dy.fill(0.0);
            }
            for (((e1, &b1), &hd), &ay) in res1
                .iter_mut()
                .zip(r1.iter())
                .zip(h_dx.iter())
                .zip(at_dy.iter())
            {
                *e1 = b1 - hd - ay;
            }
            for ((e2, &b2), &ad) in res2.iter_mut().zip(r2.iter()).zip(a_dx.iter()) {
                *e2 = b2 - ad;
            }
            let res_norm = (vec_dot(&res1, &res1) + vec_dot(&res2, &res2)).sqrt();
            if res_norm <= 1e-13 * rhs_norm {
                break;
            }
            let (cdx, cdy) = self.solve_once(eq_a, &res1, &res2)?;
            let cand_x: Vec<f64> = dx.iter().zip(cdx.iter()).map(|(&a, &b)| a + b).collect();
            let cand_y: Vec<f64> = dy.iter().zip(cdy.iter()).map(|(&a, &b)| a + b).collect();

            so_linalg::mat_vec_mul_into(h_aug_unreg, &cand_x, &mut h_dx)?;
            if let Some(a) = eq_a.filter(|m| m.nrows() > 0) {
                so_linalg::mat_vec_mul_into(a.transpose(), &cand_y, &mut at_dy)?;
                so_linalg::mat_vec_mul_into(a, &cand_x, &mut a_dx)?;
            } else {
                at_dy.fill(0.0);
            }
            let mut new_sq = 0.0_f64;
            for ((&b1, &hd), &ay) in r1.iter().zip(h_dx.iter()).zip(at_dy.iter()) {
                let d = b1 - hd - ay;
                new_sq += d * d;
            }
            for (&b2, &ad) in r2.iter().zip(a_dx.iter()) {
                let d = b2 - ad;
                new_sq += d * d;
            }
            if new_sq.sqrt() < res_norm {
                dx = cand_x;
                dy = cand_y;
            } else {
                break;
            }
        }
        Ok((dx, dy))
    }
}

struct QpStep {
    dx: Vec<f64>,
    dy: Vec<f64>,
    dz: Vec<f64>,
    ds: Vec<f64>,
}

struct QpKktContext<'a> {
    eq_a: Option<MatRef<'a, f64>>,
    g_mat: MatRef<'a, f64>,
    h_aug: MatRef<'a, f64>,
    factor: &'a QpSchurFactor,
    s: &'a [f64],
    z: &'a [f64],
    w_diag: &'a [f64],
}

fn solve_qp_step(
    ctx: &QpKktContext<'_>,
    r_l: &[f64],
    r_a: &[f64],
    r_g: &[f64],
    rc: &[f64],
) -> SoResult<QpStep> {
    let n = ctx.h_aug.nrows();
    let m = ctx.g_mat.nrows();

    let mut term = vec![0.0_f64; m];
    for (((ti, &rci), &si), (&wi, &rgi)) in term
        .iter_mut()
        .zip(rc.iter())
        .zip(ctx.s.iter())
        .zip(ctx.w_diag.iter().zip(r_g.iter()))
    {
        *ti = rci / si.max(1e-30) + wi * rgi;
    }
    let mut gt_term = vec![0.0_f64; n];
    so_linalg::mat_vec_mul_into(ctx.g_mat.transpose(), &term, &mut gt_term)?;

    let r1: Vec<f64> = r_l
        .iter()
        .zip(gt_term.iter())
        .map(|(&rl, &gt)| -rl - gt)
        .collect();
    let r2: Vec<f64> = r_a.iter().map(|&ra| -ra).collect();

    let (dx, dy) = ctx.factor.solve_refined(ctx.h_aug, ctx.eq_a, &r1, &r2)?;

    let mut g_dx = vec![0.0_f64; m];
    so_linalg::mat_vec_mul_into(ctx.g_mat, &dx, &mut g_dx)?;

    let mut ds = vec![0.0_f64; m];
    let mut dz = vec![0.0_f64; m];
    for (((dsi, dzi), (&rgi, &gd)), ((&rci, &zi), &si)) in ds
        .iter_mut()
        .zip(dz.iter_mut())
        .zip(r_g.iter().zip(g_dx.iter()))
        .zip(rc.iter().zip(ctx.z.iter()).zip(ctx.s.iter()))
    {
        let ds_val = -rgi - gd;
        *dsi = ds_val;
        *dzi = (rci - zi * ds_val) / si.max(1e-30);
    }

    Ok(QpStep { dx, dy, dz, ds })
}

/// Solve a convex Quadratic Program
/// $$\min_{x \in \mathbb{R}^n} \frac{1}{2} x^\top H x + c^\top x
///   \quad \text{s.t.} \quad A x = b,\; G x \le h$$
/// supporting unconstrained, equality-only, inequality-only, and mixed equality + inequality
/// constraints via Mehrotra's predictor-corrector primal-dual interior-point method.
///
/// The Hessian $H$ is explicitly symmetrized as $\frac{1}{2}(H + H^\top)$ and may be
/// positive semidefinite (rank-deficient).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid inputs/dimensions, or [`SoError::SingularMatrix`]
/// if the KKT system is structurally singular.
pub fn solve_qp(
    h: MatRef<'_, f64>,
    c: &[f64],
    eq: Option<(MatRef<'_, f64>, &[f64])>,
    ineq: Option<(MatRef<'_, f64>, &[f64])>,
    config: &IpmConfig,
) -> SoResult<QpResult> {
    config.validate()?;
    let n = h.nrows();
    if n == 0 || h.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_qp Hessian H (must be non-empty square)".to_owned(),
            expected: n.max(1),
            actual: h.ncols(),
        });
    }
    validate_finite_mat("h", h)?;
    if c.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_qp linear term c".to_owned(),
            expected: n,
            actual: c.len(),
        });
    }
    validate_finite_slice("c", c)?;

    if let Some((a, b)) = eq {
        if a.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: "solve_qp equality matrix A cols".to_owned(),
                expected: n,
                actual: a.ncols(),
            });
        }
        if b.len() != a.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "solve_qp equality rhs b".to_owned(),
                expected: a.nrows(),
                actual: b.len(),
            });
        }
        if a.nrows() > 0 {
            validate_finite_mat("a", a)?;
            validate_finite_slice("b", b)?;
        }
    }

    if let Some((g_mat, h_vec)) = ineq {
        if g_mat.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: "solve_qp inequality matrix G cols".to_owned(),
                expected: n,
                actual: g_mat.ncols(),
            });
        }
        if h_vec.len() != g_mat.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "solve_qp inequality rhs h".to_owned(),
                expected: g_mat.nrows(),
                actual: h_vec.len(),
            });
        }
        if g_mat.nrows() > 0 {
            validate_finite_mat("g", g_mat)?;
            validate_finite_slice("h_vec", h_vec)?;
        }
    }

    // Symmetrize H
    let mut h_sym = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let avg = 0.5 * (h[(i, j)] + h[(j, i)]);
            h_sym[(i, j)] = avg;
            h_sym[(j, i)] = avg;
        }
    }

    let eq_active = eq.filter(|(a, _)| a.nrows() > 0);
    let ineq_active = ineq.filter(|(g_mat, _)| g_mat.nrows() > 0);

    // Direct solve when there are no inequality constraints (unconstrained or equality-only)
    let Some((g_mat, h_vec)) = ineq_active else {
        return solve_qp_no_ineq(h_sym.as_ref(), c, eq_active, config.tol);
    };

    let p = eq_active.map_or(0, |(a, _)| a.nrows());
    let m = g_mat.nrows();
    let eq_a_ref = eq_active.map(|(a, _)| a);

    // Initialization: solve (H + G^T G + I) x + A^T y = -c + G^T h, A x = b
    let mut h_init = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            let mut gt_g = 0.0_f64;
            for r in 0..m {
                gt_g += g_mat[(r, i)] * g_mat[(r, j)];
            }
            let val = h_sym[(i, j)] + gt_g + if i == j { 1.0 } else { 0.0 };
            h_init[(i, j)] = val;
            h_init[(j, i)] = val;
        }
    }
    let mut gt_h = vec![0.0_f64; n];
    so_linalg::mat_vec_mul_into(g_mat.transpose(), h_vec, &mut gt_h)?;
    let init_r1: Vec<f64> = c
        .iter()
        .zip(gt_h.iter())
        .map(|(&ci, &gh)| -ci + gh)
        .collect();
    let init_r2: Vec<f64> = eq_active.map_or_else(Vec::new, |(_, b)| b.to_vec());

    let init_factor = QpSchurFactor::factor(h_init.as_ref(), eq_a_ref)?;
    let (mut x, mut y) =
        init_factor.solve_refined(h_init.as_ref(), eq_a_ref, &init_r1, &init_r2)?;

    let mut gx = vec![0.0_f64; m];
    so_linalg::mat_vec_mul_into(g_mat, &x, &mut gx)?;
    let mut s_tilde: Vec<f64> = h_vec
        .iter()
        .zip(gx.iter())
        .map(|(&hi, &gxi)| hi - gxi)
        .collect();
    let mut z_tilde: Vec<f64> = s_tilde.iter().map(|&si| -si).collect();

    let shift_s = s_tilde.iter().fold(0.0_f64, |acc, &v| acc.max(-v));
    if shift_s >= 0.0 {
        let delta = 1.0 + shift_s;
        for si in &mut s_tilde {
            *si += delta;
        }
    }
    let shift_z = z_tilde.iter().fold(0.0_f64, |acc, &v| acc.max(-v));
    if shift_z >= 0.0 {
        let delta = 1.0 + shift_z;
        for zi in &mut z_tilde {
            *zi += delta;
        }
    }
    let mut s: Vec<f64> = s_tilde.into_iter().map(|v| v.max(1e-2)).collect();
    let mut z: Vec<f64> = z_tilde.into_iter().map(|v| v.max(1e-2)).collect();

    let c_norm = l2_norm(c);
    let b_norm = eq_active.map_or(0.0, |(_, b)| l2_norm(b));
    let h_norm = l2_norm(h_vec);

    let mut hx = vec![0.0_f64; n];
    let mut at_y = vec![0.0_f64; n];
    let mut gt_z = vec![0.0_f64; n];
    let mut r_l = vec![0.0_f64; n];
    let mut r_a = vec![0.0_f64; p];
    let mut r_g = vec![0.0_f64; m];
    let mut rc = vec![0.0_f64; m];
    let mut w_diag = vec![0.0_f64; m];
    let mut h_aug = Mat::<f64>::zeros(n, n);

    let mut iterations = 0usize;
    let mut status = OptimStatus::MaxIterations;
    let mut primal_residual = f64::INFINITY;
    let mut dual_residual = f64::INFINITY;
    let mut duality_gap = f64::INFINITY;
    let mut complementarity = f64::INFINITY;

    for iter in 0..config.max_iter {
        so_linalg::mat_vec_mul_into(h_sym.as_ref(), &x, &mut hx)?;
        if let Some((a, b)) = eq_active {
            so_linalg::mat_vec_mul_into(a.transpose(), &y, &mut at_y)?;
            so_linalg::mat_vec_mul_into(a, &x, &mut r_a)?;
            for (ra, &bi) in r_a.iter_mut().zip(b.iter()) {
                *ra -= bi;
            }
        } else {
            at_y.fill(0.0);
        }
        so_linalg::mat_vec_mul_into(g_mat.transpose(), &z, &mut gt_z)?;
        so_linalg::mat_vec_mul_into(g_mat, &x, &mut gx)?;

        for ((((rl, &hxi), &ci), &ay), &gz) in r_l
            .iter_mut()
            .zip(hx.iter())
            .zip(c.iter())
            .zip(at_y.iter())
            .zip(gt_z.iter())
        {
            *rl = hxi + ci + ay + gz;
        }
        for (((rg, &gxi), &si), &hi) in r_g
            .iter_mut()
            .zip(gx.iter())
            .zip(s.iter())
            .zip(h_vec.iter())
        {
            *rg = gxi + si - hi;
        }

        let xhx = vec_dot(&x, &hx);
        let p_obj = 0.5 * xhx + vec_dot(c, &x);
        let by = eq_active.map_or(0.0, |(_, b)| vec_dot(b, &y));
        let hz = vec_dot(h_vec, &z);
        let d_obj = -0.5 * xhx - by - hz;
        let sz = vec_dot(&s, &z);
        let mu = sz / (m as f64);

        let eq_res = if p > 0 {
            l2_norm(&r_a) / (1.0 + b_norm)
        } else {
            0.0
        };
        let ineq_res = l2_norm(&r_g) / (1.0 + h_norm);
        primal_residual = eq_res.max(ineq_res);
        dual_residual = l2_norm(&r_l) / (1.0 + c_norm + l2_norm(&hx));
        duality_gap = sz.abs() / (1.0 + p_obj.abs() + d_obj.abs());
        complementarity = mu;

        if primal_residual <= config.tol
            && dual_residual <= config.tol
            && duality_gap <= config.tol
            && mu <= config.tol
        {
            iterations = iter;
            status = OptimStatus::Converged;
            break;
        }
        iterations = iter + 1;

        if !p_obj.is_finite() || l2_norm(&x) > 1e15 || l2_norm(&z) > 1e15 {
            status = OptimStatus::Stagnated;
            break;
        }

        for ((wi, &zi), &si) in w_diag.iter_mut().zip(z.iter()).zip(s.iter()) {
            *wi = zi / si.max(1e-30);
        }

        // Assemble H_aug = H + G^T W G (symmetric n x n)
        for j in 0..n {
            for i in j..n {
                let mut gtwg = 0.0_f64;
                for (r, &wr) in w_diag.iter().enumerate() {
                    gtwg += g_mat[(r, i)] * wr * g_mat[(r, j)];
                }
                let val = h_sym[(i, j)] + gtwg;
                h_aug[(i, j)] = val;
                h_aug[(j, i)] = val;
            }
        }

        let Ok(factor) = QpSchurFactor::factor(h_aug.as_ref(), eq_a_ref) else {
            status = OptimStatus::Stagnated;
            break;
        };
        let ctx = QpKktContext {
            eq_a: eq_a_ref,
            g_mat,
            h_aug: h_aug.as_ref(),
            factor: &factor,
            s: &s,
            z: &z,
            w_diag: &w_diag,
        };

        // Predictor (affine-scaling) step
        for ((rci, &si), &zi) in rc.iter_mut().zip(s.iter()).zip(z.iter()) {
            *rci = -si * zi;
        }
        let Ok(aff) = solve_qp_step(&ctx, &r_l, &r_a, &r_g, &rc) else {
            status = OptimStatus::Stagnated;
            break;
        };

        let alpha_aff = max_positive_step(&s, &aff.ds).min(max_positive_step(&z, &aff.dz));
        let mut mu_aff = 0.0_f64;
        for ((&si, &dsi), (&zi, &dzi)) in
            s.iter().zip(aff.ds.iter()).zip(z.iter().zip(aff.dz.iter()))
        {
            mu_aff += (si + alpha_aff * dsi) * (zi + alpha_aff * dzi);
        }
        mu_aff /= m as f64;
        let sigma = if mu > 0.0 {
            (mu_aff / mu).powi(3).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Corrector + centering step (reusing SPD Schur factorization)
        for (((rci, (&si, &zi)), &dsi), &dzi) in rc
            .iter_mut()
            .zip(s.iter().zip(z.iter()))
            .zip(aff.ds.iter())
            .zip(aff.dz.iter())
        {
            *rci = -si * zi - dsi * dzi + sigma * mu;
        }
        let Ok(step) = solve_qp_step(&ctx, &r_l, &r_a, &r_g, &rc) else {
            status = OptimStatus::Stagnated;
            break;
        };

        // Single coupled step length for QP so stationarity residual scales uniformly by (1 - alpha)
        let alpha_max = max_positive_step(&s, &step.ds).min(max_positive_step(&z, &step.dz));
        let alpha = (config.step_fraction * alpha_max).min(1.0);
        if alpha <= 1e-15 {
            status = OptimStatus::Stagnated;
            break;
        }

        for (xi, &dxi) in x.iter_mut().zip(step.dx.iter()) {
            *xi += alpha * dxi;
        }
        for (yi, &dyi) in y.iter_mut().zip(step.dy.iter()) {
            *yi += alpha * dyi;
        }
        for ((si, &dsi), (zi, &dzi)) in s
            .iter_mut()
            .zip(step.ds.iter())
            .zip(z.iter_mut().zip(step.dz.iter()))
        {
            *si = (*si + alpha * dsi).max(1e-30);
            *zi = (*zi + alpha * dzi).max(1e-30);
        }
    }

    so_linalg::mat_vec_mul_into(h_sym.as_ref(), &x, &mut hx)?;
    let objective = 0.5 * vec_dot(&x, &hx) + vec_dot(c, &x);

    Ok(QpResult {
        x,
        y,
        z,
        s,
        objective,
        primal_residual,
        dual_residual,
        duality_gap,
        complementarity,
        iterations,
        converged: status == OptimStatus::Converged,
        status,
    })
}

fn solve_qp_no_ineq(
    h_sym: MatRef<'_, f64>,
    c: &[f64],
    eq: Option<(MatRef<'_, f64>, &[f64])>,
    tol: f64,
) -> SoResult<QpResult> {
    let n = h_sym.nrows();
    let p = eq.map_or(0, |(a, _)| a.nrows());

    let (x, y) = if let Some((a, b)) = eq {
        let dim = n + p;
        let mut kkt = Mat::<f64>::zeros(dim, dim);
        for j in 0..n {
            for i in 0..n {
                kkt[(i, j)] = h_sym[(i, j)];
            }
        }
        for r in 0..p {
            for j in 0..n {
                let v = a[(r, j)];
                kkt[(n + r, j)] = v;
                kkt[(j, n + r)] = v;
            }
        }
        let mut rhs = Vec::with_capacity(dim);
        rhs.extend(c.iter().map(|&ci| -ci));
        rhs.extend_from_slice(b);
        let lu = LuSolver::factor(kkt.as_ref())?;
        let sol = col_to_vec(lu.solve(col_ref_from_slice(&rhs))?.as_ref());
        (sol[..n].to_vec(), sol[n..].to_vec())
    } else {
        let neg_c: Vec<f64> = c.iter().map(|&ci| -ci).collect();
        let sol = if let Ok(chol) = CholeskySolver::factor(h_sym) {
            col_to_vec(chol.solve(col_ref_from_slice(&neg_c))?.as_ref())
        } else {
            let svd = SvdSolver::factor_thin(h_sym)?;
            col_to_vec(svd.solve_ls(col_ref_from_slice(&neg_c), None)?.as_ref())
        };
        (sol, Vec::new())
    };

    let mut hx = vec![0.0_f64; n];
    so_linalg::mat_vec_mul_into(h_sym, &x, &mut hx)?;
    let mut at_y = vec![0.0_f64; n];
    let mut primal_residual = 0.0_f64;
    if let Some((a, b)) = eq {
        so_linalg::mat_vec_mul_into(a.transpose(), &y, &mut at_y)?;
        let mut ax = vec![0.0_f64; p];
        so_linalg::mat_vec_mul_into(a, &x, &mut ax)?;
        let r_a: Vec<f64> = ax
            .iter()
            .zip(b.iter())
            .map(|(&ax_i, &bi)| ax_i - bi)
            .collect();
        primal_residual = l2_norm(&r_a) / (1.0 + l2_norm(b));
    }
    let r_l: Vec<f64> = hx
        .iter()
        .zip(c.iter())
        .zip(at_y.iter())
        .map(|((&hxi, &ci), &ay)| hxi + ci + ay)
        .collect();
    let dual_residual = l2_norm(&r_l) / (1.0 + l2_norm(c) + l2_norm(&hx));
    let objective = 0.5 * vec_dot(&x, &hx) + vec_dot(c, &x);
    let converged = primal_residual <= tol && dual_residual <= tol;

    Ok(QpResult {
        x,
        y,
        z: Vec::new(),
        s: Vec::new(),
        objective,
        primal_residual,
        dual_residual,
        duality_gap: 0.0,
        complementarity: 0.0,
        iterations: 1,
        converged,
        status: if converged {
            OptimStatus::Converged
        } else {
            OptimStatus::Stagnated
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_linalg::mat_from_row_major;

    #[test]
    fn solve_lp_hits_exact_kkt_on_textbook_problem() {
        // min -3 x0 - 2 x1  s.t.
        //   x0 + x1 + s0 = 4
        // 2 x0 + x1 + s1 = 5
        // x >= 0
        // Unique optimum: x0 = 1, x1 = 3, s0 = 0, s1 = 0, obj = -9.
        let c = [-3.0, -2.0, 0.0, 0.0];
        let a = mat_from_row_major(&[1.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0], 2, 4).unwrap();
        let b = [4.0, 5.0];
        let cfg = IpmConfig {
            tol: 1e-11,
            ..IpmConfig::default()
        };

        let res = solve_lp(&c, a.as_ref(), &b, &cfg).unwrap();
        assert!(res.converged, "status={:?}", res.status);
        assert!(res.primal_residual < 1e-10);
        assert!(res.dual_residual < 1e-10);
        assert!(res.complementarity < 1e-10);
        assert!((res.x[0] - 1.0).abs() < 1e-10, "x={:?}", res.x);
        assert!((res.x[1] - 3.0).abs() < 1e-10, "x={:?}", res.x);
        assert!((res.objective - (-9.0)).abs() < 1e-10);
    }

    #[test]
    fn solve_quantile_lp_recovers_exact_median_and_quantile_regression() {
        let cfg = IpmConfig {
            tol: 1e-11,
            ..IpmConfig::default()
        };

        // 1. Intercept-only median of [1, 2, 10] is exact 2.0
        let x1 = mat_from_row_major(&[1.0, 1.0, 1.0], 3, 1).unwrap();
        let y1 = [1.0, 2.0, 10.0];
        let q1 = solve_quantile_lp(x1.as_ref(), &y1, 0.5, &cfg).unwrap();
        assert!(q1.converged);
        assert!((q1.coef[0] - 2.0).abs() < 1e-10, "median={:?}", q1.coef);
        assert!((q1.check_loss - 4.5).abs() < 1e-10);

        // 2. Linear quantile regression with exact subgradient check (tau = 0.75)
        let x2_data = [
            1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0, 1.0, 6.0, 1.0, 7.0,
        ];
        let x2 = mat_from_row_major(&x2_data, 8, 2).unwrap();
        let y2 = [1.2, 2.8, 4.1, 7.5, 6.9, 9.2, 11.0, 14.3];
        let tau = 0.75;
        let q2 = solve_quantile_lp(x2.as_ref(), &y2, tau, &cfg).unwrap();
        assert!(q2.converged);
        assert!(q2.lp_result.primal_residual < 1e-10);
        assert!(q2.lp_result.dual_residual < 1e-10);
        assert!(q2.lp_result.complementarity < 1e-10);

        // Verify check loss cannot be improved by any local perturbation
        for &eps in &[-1e-5, 1e-5] {
            for j in 0..2 {
                let mut beta_p = q2.coef.clone();
                beta_p[j] += eps;
                let mut loss_p = 0.0;
                for (i, &yi) in y2.iter().enumerate() {
                    let r = yi - (x2[(i, 0)] * beta_p[0] + x2[(i, 1)] * beta_p[1]);
                    loss_p += if r >= 0.0 { tau * r } else { (tau - 1.0) * r };
                }
                assert!(loss_p >= q2.check_loss - 1e-10);
            }
        }

        // 3. Large-scale N=2000, p=10 benchmark across extreme and median quantiles
        //    (verifies O(n p^2 + p^3) Frisch-Newton Schur complement speed & 1e-11 KKT parity)
        let n_big = 2000usize;
        let p_big = 10usize;
        let mut x_big_data = Vec::with_capacity(n_big * p_big);
        let mut y_big = Vec::with_capacity(n_big);
        for i in 0..n_big {
            x_big_data.push(1.0);
            let mut lin = 2.0;
            for j in 1..p_big {
                let v = (((i + 1) * (j + 1)) as f64 * 0.13).sin();
                x_big_data.push(v);
                lin += ((j + 1) as f64) * 0.5 * v;
            }
            y_big.push(lin + ((i as f64) * 0.37).cos() * 0.8);
        }
        let x_big = mat_from_row_major(&x_big_data, n_big, p_big).unwrap();
        for &q_tau in &[0.05, 0.5, 0.95] {
            let qr = solve_quantile_lp(x_big.as_ref(), &y_big, q_tau, &cfg).unwrap();
            assert!(
                qr.converged,
                "tau={q_tau}: status={:?}, p={:.2e}, d={:.2e}, gap={:.2e}, mu={:.2e}",
                qr.lp_result.status,
                qr.lp_result.primal_residual,
                qr.lp_result.dual_residual,
                qr.lp_result.duality_gap,
                qr.lp_result.complementarity
            );
            assert!(qr.lp_result.primal_residual < 1e-10);
            assert!(qr.lp_result.dual_residual < 1e-10);
            assert!(qr.lp_result.duality_gap < 1e-10);
            assert!(qr.lp_result.complementarity < 1e-10);
            assert!(
                qr.iterations < 40,
                "tau={q_tau} took {} iters",
                qr.iterations
            );
        }

        // 4. Rank-deficient design (col 2 = col 0 + col 1) handled cleanly without singularity failure
        let mut x_def_data = Vec::with_capacity(12 * 3);
        let mut y_def = Vec::with_capacity(12);
        for i in 0..12 {
            let xi = i as f64;
            x_def_data.extend_from_slice(&[1.0, xi, 1.0 + xi]);
            y_def.push(1.0 + 2.0 * xi + xi.sin());
        }
        let x_def = mat_from_row_major(&x_def_data, 12, 3).unwrap();
        let qr_def = solve_quantile_lp(x_def.as_ref(), &y_def, 0.5, &cfg).unwrap();
        assert!(qr_def.converged);
        assert!(qr_def.lp_result.primal_residual < 1e-10);
        assert!(qr_def.lp_result.dual_residual < 1e-10);
        assert!(qr_def.lp_result.complementarity < 1e-10);
    }

    #[test]
    fn solve_qp_handles_synthetic_control_simplex_and_equality_only() {
        let cfg = IpmConfig {
            tol: 1e-11,
            ..IpmConfig::default()
        };

        // 1. Strictly complementary Synthetic Control QP:
        //    min ||Y1 - Y0 w||_2^2  s.t. 1^T w = 1, w >= 0
        //    Constructed with residual r = [1, 0, 1, 1] satisfying (col0 - col2)^T r = 0
        //    and col1^T r = col3^T r > col0^T r, yielding exact KKT solution:
        //    w* = [0.7, 0.0, 0.3, 0.0], y* = -16.0, z* = [0.0, 4.0, 0.0, 4.0].
        let y0 = mat_from_row_major(
            &[
                1.0, 5.0, 1.0, 2.0, 2.0, 1.0, 2.0, 4.0, 3.0, 3.0, 1.0, 5.0, 4.0, 2.0, 6.0, 3.0,
            ],
            4,
            4,
        )
        .unwrap();
        let w_true = [0.7, 0.0, 0.3, 0.0];
        let resid = [1.0, 0.0, 1.0, 1.0];
        let mut y1 = [0.0; 4];
        for (i, slot) in y1.iter_mut().enumerate() {
            let mut fit = 0.0;
            for (j, &wj) in w_true.iter().enumerate() {
                fit += y0[(i, j)] * wj;
            }
            *slot = fit - resid[i];
        }

        let mut h = Mat::<f64>::zeros(4, 4);
        let mut c = [0.0; 4];
        for j in 0..4 {
            for k in 0..4 {
                let mut s = 0.0;
                for i in 0..4 {
                    s += y0[(i, j)] * y0[(i, k)];
                }
                h[(j, k)] = 2.0 * s;
            }
            let mut s_y = 0.0;
            for (i, &yi) in y1.iter().enumerate() {
                s_y += y0[(i, j)] * yi;
            }
            c[j] = -2.0 * s_y;
        }

        let a_eq = mat_from_row_major(&[1.0, 1.0, 1.0, 1.0], 1, 4).unwrap();
        let b_eq = [1.0];
        let mut g_in = Mat::<f64>::zeros(4, 4);
        for i in 0..4 {
            g_in[(i, i)] = -1.0;
        }
        let h_in = [0.0; 4];

        let res = solve_qp(
            h.as_ref(),
            &c,
            Some((a_eq.as_ref(), &b_eq)),
            Some((g_in.as_ref(), &h_in)),
            &cfg,
        )
        .unwrap();

        assert!(res.converged, "status={:?}", res.status);
        assert!(res.primal_residual < 1e-10);
        assert!(res.dual_residual < 1e-10);
        assert!(res.complementarity < 1e-10);
        for (j, (&est, &truth)) in res.x.iter().zip(w_true.iter()).enumerate() {
            assert!((est - truth).abs() < 1e-10, "w[{j}]={est} vs true {truth}");
        }
        assert!((res.y[0] - (-16.0)).abs() < 1e-10, "y={:?}", res.y);
        let z_true = [0.0, 4.0, 0.0, 4.0];
        for (j, (&est, &truth)) in res.z.iter().zip(z_true.iter()).enumerate() {
            assert!((est - truth).abs() < 1e-10, "z[{j}]={est} vs true {truth}");
        }
        assert!((res.x.iter().sum::<f64>() - 1.0).abs() < 1e-11);

        // 2. Weakly-active (noiseless boundary) Synthetic Control QP where s_j* = z_j* = 0:
        //    verifies exact < 1e-11 primal/dual/complementarity KKT even without strict complementarity.
        let mut y1_exact = [0.0; 4];
        for (i, slot) in y1_exact.iter_mut().enumerate() {
            for (j, &wj) in w_true.iter().enumerate() {
                *slot += y0[(i, j)] * wj;
            }
        }
        let mut c_exact = [0.0; 4];
        for (j, slot) in c_exact.iter_mut().enumerate() {
            let mut s_y = 0.0;
            for (i, &yi) in y1_exact.iter().enumerate() {
                s_y += y0[(i, j)] * yi;
            }
            *slot = -2.0 * s_y;
        }
        let res_deg = solve_qp(
            h.as_ref(),
            &c_exact,
            Some((a_eq.as_ref(), &b_eq)),
            Some((g_in.as_ref(), &h_in)),
            &cfg,
        )
        .unwrap();
        assert!(res_deg.converged);
        assert!(res_deg.primal_residual < 1e-11);
        assert!(res_deg.dual_residual < 1e-11);
        assert!(res_deg.complementarity <= 1e-11);
        let mut fit_err_sq = 0.0;
        for (i, &yi) in y1_exact.iter().enumerate() {
            let mut fit = 0.0;
            for j in 0..4 {
                fit += y0[(i, j)] * res_deg.x[j];
            }
            fit_err_sq += (fit - yi).powi(2);
        }
        assert!(fit_err_sq < 1e-10, "fit_err_sq={fit_err_sq:.3e}");

        // Pure equality-constrained QP: min 0.5 (x0^2 + x1^2) s.t. x0 + 2 x1 = 5
        // Exact solution: x0 = 1, x1 = 2
        let h_eq = Mat::<f64>::identity(2, 2);
        let c_eq = [0.0, 0.0];
        let a2 = mat_from_row_major(&[1.0, 2.0], 1, 2).unwrap();
        let res_eq = solve_qp(
            h_eq.as_ref(),
            &c_eq,
            Some((a2.as_ref(), &[5.0])),
            None,
            &cfg,
        )
        .unwrap();
        assert!(res_eq.converged);
        assert!((res_eq.x[0] - 1.0).abs() < 1e-12);
        assert!((res_eq.x[1] - 2.0).abs() < 1e-12);

        // Pure inequality-constrained QP: min 0.5 * ((x0 - 2)^2 + (x1 - 2)^2) s.t. x0 + x1 <= 1
        // Exact solution: x0 = 0.5, x1 = 0.5, z = 1.5
        let g_only = mat_from_row_major(&[1.0, 1.0], 1, 2).unwrap();
        let res_in = solve_qp(
            h_eq.as_ref(),
            &[-2.0, -2.0],
            None,
            Some((g_only.as_ref(), &[1.0])),
            &cfg,
        )
        .unwrap();
        assert!(res_in.converged);
        assert!(res_in.primal_residual < 1e-10);
        assert!(res_in.dual_residual < 1e-10);
        assert!(res_in.complementarity < 1e-10);
        assert!((res_in.x[0] - 0.5).abs() < 1e-10);
        assert!((res_in.x[1] - 0.5).abs() < 1e-10);
        assert!((res_in.z[0] - 1.5).abs() < 1e-10);
    }
}
