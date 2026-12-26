//! Over-relaxed Woodbury-ADMM solver for structured composite convex quadratic programs.
//!
//! Solves domain-agnostic composite convex quadratic programs with low-rank-plus-diagonal
//! curvature, separable $L_1$ center regularization, coordinate box bounds, and two-sided
//! linear band constraints:
//!
//! $$\min_{x \in \mathbb{R}^N} \; J(x) = \frac{1}{2} x^\top \bigl(\operatorname{diag}(d_Q) + \gamma B^\top B\bigr) x + c^\top x + \sum_{i=1}^N \lambda_i |x_i - x_{0,i}|$$
//! $$\text{subject to} \quad l_{b,i} \le x_i \le u_{b,i} \;\;(i = 1,\dots,N), \qquad l_{A,r} \le (A x)_r \le u_{A,r} \;\;(r = 1,\dots,M).$$
//!
//! Note on linear-term sign convention: `c` enters as a linear **cost** $+c^\top x$, matching
//! [`crate::solve_qp`] and [`crate::solve_lp`]. To maximize $\mu^\top x - \frac{1}{2} x^\top Q x$,
//! pass `c = -mu`.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{
    CholeskySolver, LowRankWoodbury, Mat, MatRef, Par, Workspace, compensated_dot, inf_norm,
    l2_norm, mat_vec_mul_into, mat_vec_update, neumaier_sum, scale_by_pow2_exp,
    solve_lower_in_place, solve_lower_transpose_in_place, syrk_plus_diag_into, validate_finite_mat,
};

use crate::traits::OptimStatus;

/// Configuration for [`solve_woodbury_admm_qp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmmQpConfig {
    /// Optional fixed initial primal-consensus penalty $\rho_1 > 0$.
    /// When `None`, initialized automatically from the equilibrated diagonal curvature.
    pub rho: Option<f64>,
    /// Over-relaxation factor $\omega \in [1.0, 1.95]$ (default `1.6`).
    pub alpha_relax: f64,
    /// Relative KKT optimality and feasibility tolerance $\varepsilon > 0$ (default `1e-7`).
    pub tol: f64,
    /// Maximum number of ADMM iterations (default `1200`, must be $\ge 1$).
    pub max_iter: usize,
    /// Enable adaptive $\rho$ balancing with strict Fejér freeze after `max_iter / 2`
    /// or `6` refactorizations (default `true`).
    pub adaptive_rho: bool,
    /// Optional coordinate-wise non-negative $L_1$ multipliers $p_i \ge 0$ (default uniform `1.0`).
    /// Effective penalty on coordinate $i$ is $\lambda_i = \text{l1\_weight} \cdot p_i$.
    pub l1_penalty_factors: Option<Vec<f64>>,
}

impl Default for AdmmQpConfig {
    fn default() -> Self {
        Self {
            rho: None,
            alpha_relax: 1.6,
            tol: 1e-7,
            max_iter: 1200,
            adaptive_rho: true,
            l1_penalty_factors: None,
        }
    }
}

impl AdmmQpConfig {
    /// Validate configuration parameters for a problem of dimension `n`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or
    /// [`SoError::DimensionMismatch`].
    pub fn validate(&self, n: usize) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "AdmmQpConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        if !self.tol.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "config.tol".to_owned(),
                index: 0,
            });
        }
        if self.tol <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "AdmmQpConfig::tol must be strictly positive, got {}",
                self.tol
            )));
        }
        if !self.alpha_relax.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "config.alpha_relax".to_owned(),
                index: 0,
            });
        }
        if !(1.0..=1.95).contains(&self.alpha_relax) {
            return Err(SoError::InvalidInput(format!(
                "AdmmQpConfig::alpha_relax must lie in [1.0, 1.95], got {}",
                self.alpha_relax
            )));
        }
        if let Some(rho) = self.rho {
            if !rho.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "config.rho".to_owned(),
                    index: 0,
                });
            }
            if rho <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "AdmmQpConfig::rho must be strictly positive, got {rho}"
                )));
            }
        }
        if let Some(ref pf) = self.l1_penalty_factors {
            if pf.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "config.l1_penalty_factors".to_owned(),
                    expected: n,
                    actual: pf.len(),
                });
            }
            validate_finite_slice("config.l1_penalty_factors", pf)?;
            for (i, &val) in pf.iter().enumerate() {
                if val < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "config.l1_penalty_factors[{i}] must be non-negative, got {val}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Physical (unscaled) primal-dual warm-start state for [`solve_woodbury_admm_qp`].
///
/// Pass [`AdmmWarmStart::default()`] (all vectors empty) on the first solve to populate the
/// warm-start state on exit; pass the populated struct into subsequent solves of the same
/// dimensions $(N, M)$ to accelerate convergence.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AdmmWarmStart {
    /// Unscaled primal iterate $x \in \mathbb{R}^N$.
    pub x: Vec<f64>,
    /// Unscaled box + $L_1$ consensus variable $z_1 \in \mathbb{R}^N$.
    pub z_box: Vec<f64>,
    /// Unscaled linear-band consensus variable $z_2 \in \mathbb{R}^M$.
    pub z_lin: Vec<f64>,
    /// Unscaled KKT dual multiplier $y_1 \in \mathbb{R}^N$ on $x - z_1 = 0$.
    pub y_box: Vec<f64>,
    /// Unscaled KKT dual multiplier $y_2 \in \mathbb{R}^M$ on $A x - z_2 = 0$.
    pub y_lin: Vec<f64>,
}

/// Solution and diagnostics returned by [`solve_woodbury_admm_qp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmmQpResult {
    /// Polished primal solution $\hat{x} \in [l_b, u_b]$.
    pub x: Vec<f64>,
    /// Composite objective value $J(\hat{x})$.
    pub objective: f64,
    /// Unscaled primal consensus residual $\max(\|x - z_1\|_\infty, \|A x - z_2\|_\infty)$.
    pub primal_residual: f64,
    /// Unscaled dual stationarity residual $\|Q x + c + y_1 + A^\top y_2\|_\infty$.
    pub dual_residual: f64,
    /// Maximum unnormalized constraint violation across box bounds and all linear rows.
    pub max_constraint_violation: f64,
    /// Number of ADMM iterations executed.
    pub iterations: usize,
    /// `true` iff `status == OptimStatus::Converged`.
    pub converged: bool,
    /// Detailed termination status (`Converged`, `MaxIterations`, `PrimalInfeasible`, or `DualInfeasible`).
    pub status: OptimStatus,
}

#[inline]
fn soft_threshold(u: f64, kappa: f64) -> f64 {
    if kappa <= 0.0 {
        u
    } else if u > kappa {
        u - kappa
    } else if u < -kappa {
        u + kappa
    } else {
        0.0
    }
}

#[inline]
fn clip_bound(val: f64, lo: f64, hi: f64) -> f64 {
    val.clamp(lo, hi)
}

#[inline]
fn scale_bound(val: f64, exp: i32) -> f64 {
    if val.is_finite() {
        scale_by_pow2_exp(val, exp)
    } else {
        val
    }
}

fn validate_bounds_pair(lo_name: &str, hi_name: &str, lo: &[f64], hi: &[f64]) -> SoResult<()> {
    for (i, (&l, &u)) in lo.iter().zip(hi.iter()).enumerate() {
        if l.is_nan() {
            return Err(SoError::NonFiniteInput {
                name: lo_name.to_owned(),
                index: i,
            });
        }
        if u.is_nan() {
            return Err(SoError::NonFiniteInput {
                name: hi_name.to_owned(),
                index: i,
            });
        }
        if l == f64::INFINITY || u == f64::NEG_INFINITY || l > u {
            return Err(SoError::InvalidInput(format!(
                "invalid bound interval [{l}, {u}] at index {i}"
            )));
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper taking composite QP terms without bundling overhead"
)]
fn evaluate_objective(
    x: &[f64],
    diag_q: &[f64],
    b_eff: Option<MatRef<'_, f64>>,
    gamma: f64,
    c: &[f64],
    lam: &[f64],
    x0: &[f64],
    tmp_k: &mut [f64],
) -> SoResult<f64> {
    let n = x.len();
    let mut terms = Vec::with_capacity(2 * n + 2);
    for i in 0..n {
        terms.push(0.5 * diag_q[i] * x[i] * x[i]);
        terms.push(c[i] * x[i]);
        if lam[i] > 0.0 {
            terms.push(lam[i] * (x[i] - x0[i]).abs());
        }
    }
    if let Some(b) = b_eff
        && b.nrows() > 0
        && gamma > 0.0
    {
        mat_vec_mul_into(b, x, tmp_k)?;
        let bx_sq = compensated_dot(tmp_k, tmp_k).map_err(|_| {
            SoError::NumericalInstability(
                "solve_woodbury_admm_qp: quadratic objective term overflowed finite f64".to_owned(),
            )
        })?;
        terms.push(0.5 * gamma * bx_sq);
    }
    if terms.iter().any(|v| !v.is_finite()) {
        return Err(SoError::NumericalInstability(
            "solve_woodbury_admm_qp: objective evaluation overflowed finite f64".to_owned(),
        ));
    }
    let val = neumaier_sum(&terms)?;
    if !val.is_finite() {
        return Err(SoError::NumericalInstability(
            "solve_woodbury_admm_qp: objective evaluation overflowed finite f64".to_owned(),
        ));
    }
    Ok(val)
}

fn compute_full_violation(
    x: &[f64],
    lb: &[f64],
    ub: &[f64],
    a_mat: Option<MatRef<'_, f64>>,
    a_lo: Option<&[f64]>,
    a_hi: Option<&[f64]>,
    ax_full_buf: &mut [f64],
) -> SoResult<(f64, f64)> {
    let n = x.len();
    let mut v_max = 0.0_f64;
    let mut s_feas = 1.0_f64;
    for i in 0..n {
        s_feas = s_feas.max(x[i].abs());
        if lb[i].is_finite() {
            v_max = v_max.max(lb[i] - x[i]);
        }
        if ub[i].is_finite() {
            v_max = v_max.max(x[i] - ub[i]);
        }
    }
    if let Some(a) = a_mat {
        let m = a.nrows();
        if m > 0 {
            mat_vec_mul_into(a, x, ax_full_buf)?;
            for r in 0..m {
                let axr = ax_full_buf[r];
                s_feas = s_feas.max(axr.abs());
                if let Some(lo_s) = a_lo {
                    let lr = lo_s[r];
                    if lr.is_finite() {
                        s_feas = s_feas.max(lr.abs());
                        v_max = v_max.max(lr - axr);
                    }
                }
                if let Some(hi_s) = a_hi {
                    let ur = hi_s[r];
                    if ur.is_finite() {
                        s_feas = s_feas.max(ur.abs());
                        v_max = v_max.max(axr - ur);
                    }
                }
            }
        }
    }
    Ok((v_max, s_feas))
}

fn compute_q_matvec(
    x: &[f64],
    diag_q: &[f64],
    b_eff: Option<MatRef<'_, f64>>,
    gamma: f64,
    tmp_k: &mut [f64],
    out: &mut [f64],
) -> SoResult<()> {
    for i in 0..x.len() {
        out[i] = diag_q[i] * x[i];
    }
    if let Some(b) = b_eff
        && b.nrows() > 0
        && gamma > 0.0
    {
        mat_vec_mul_into(b, x, tmp_k)?;
        mat_vec_update(1.0, out, gamma, b.transpose(), tmp_k)?;
    }
    Ok(())
}

enum KktFactor {
    Diag {
        inv_d0: Vec<f64>,
    },
    Woodbury {
        factor: Box<LowRankWoodbury>,
        ws: Workspace,
    },
    DenseChol {
        chol: CholeskySolver,
    },
}

struct KktWork {
    d0: Vec<f64>,
    v_mat: Mat<f64>,
    h_mat: Mat<f64>,
    syrk_ws: Workspace,
}

impl KktWork {
    fn new(n: usize, k_eff: usize, m_eff: usize) -> Self {
        let p = k_eff + m_eff;
        let use_dense = p > n / 2 && p > 0;
        Self {
            d0: vec![0.0_f64; n],
            v_mat: if p > 0 {
                Mat::<f64>::zeros(p, n)
            } else {
                Mat::<f64>::zeros(0, 0)
            },
            h_mat: if use_dense {
                Mat::<f64>::zeros(n, n)
            } else {
                Mat::<f64>::zeros(0, 0)
            },
            syrk_ws: Workspace::new(),
        }
    }

    fn factor(
        &mut self,
        d_q_tilde: &[f64],
        b_tilde: Option<MatRef<'_, f64>>,
        gamma: f64,
        a_tilde: Option<MatRef<'_, f64>>,
        rho1: f64,
        rho2: &[f64],
    ) -> SoResult<KktFactor> {
        let n = d_q_tilde.len();
        let k_eff = b_tilde.map_or(0, |b| b.nrows());
        let m_eff = a_tilde.map_or(0, |a| a.nrows());
        let p = k_eff + m_eff;

        for i in 0..n {
            self.d0[i] = d_q_tilde[i] + rho1;
        }
        if p == 0 {
            let inv_d0: Vec<f64> = self.d0.iter().map(|&d| 1.0 / d).collect();
            return Ok(KktFactor::Diag { inv_d0 });
        }

        if let Some(b) = b_tilde
            && k_eff > 0
        {
            let sqrt_g = gamma.sqrt();
            for j in 0..n {
                for k in 0..k_eff {
                    self.v_mat[(k, j)] = sqrt_g * b[(k, j)];
                }
            }
        }
        if let Some(a) = a_tilde
            && m_eff > 0
        {
            for r in 0..m_eff {
                let sqrt_r2 = rho2[r].sqrt();
                let row_idx = k_eff + r;
                for j in 0..n {
                    self.v_mat[(row_idx, j)] = sqrt_r2 * a[(r, j)];
                }
            }
        }

        if p <= n / 2 {
            let factor =
                LowRankWoodbury::factor_low_rank_plus_diag(1.0, self.v_mat.as_ref(), &self.d0)?;
            let ws = Workspace::with_capacity_bytes(factor.workspace_bytes())
                .map_err(so_linalg::map_error)?;
            Ok(KktFactor::Woodbury {
                factor: Box::new(factor),
                ws,
            })
        } else {
            syrk_plus_diag_into(
                self.h_mat.as_mut(),
                &self.d0,
                1.0,
                self.v_mat.as_ref(),
                &mut self.syrk_ws,
            )?;
            let par = if n <= 256 { Par::Seq } else { Par::Auto };
            let chol = CholeskySolver::factor_with_par(self.h_mat.as_ref(), par)?;
            Ok(KktFactor::DenseChol { chol })
        }
    }
}

impl KktFactor {
    fn solve_in_place(&mut self, rhs: &mut [f64]) -> SoResult<()> {
        match self {
            Self::Diag { inv_d0 } => {
                for (r, &inv_d) in rhs.iter_mut().zip(inv_d0.iter()) {
                    *r *= inv_d;
                }
                Ok(())
            }
            Self::Woodbury { factor, ws } => factor.solve_in_place(rhs, ws),
            Self::DenseChol { chol } => {
                let l = chol.lower_factor();
                solve_lower_in_place(l, rhs)?;
                solve_lower_transpose_in_place(l, rhs)
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper writing unscaled primal-dual warm-start state"
)]
fn write_warm_start(
    ws: &mut AdmmWarmStart,
    x_orig: &[f64],
    z1_orig: &[f64],
    y1_orig: &[f64],
    z2_orig: &[f64],
    y2_orig: &[f64],
    orig_rows: &[usize],
    a_mat: Option<MatRef<'_, f64>>,
    m_full: usize,
) -> SoResult<()> {
    ws.x.clear();
    ws.x.extend_from_slice(x_orig);
    ws.z_box.clear();
    ws.z_box.extend_from_slice(z1_orig);
    ws.y_box.clear();
    ws.y_box.extend_from_slice(y1_orig);

    ws.z_lin.clear();
    ws.z_lin.resize(m_full, 0.0);
    ws.y_lin.clear();
    ws.y_lin.resize(m_full, 0.0);
    if let Some(a) = a_mat
        && m_full > 0
    {
        mat_vec_mul_into(a, x_orig, &mut ws.z_lin)?;
    }
    for (eff_idx, &orig_r) in orig_rows.iter().enumerate() {
        ws.z_lin[orig_r] = z2_orig[eff_idx];
        ws.y_lin[orig_r] = y2_orig[eff_idx];
    }
    Ok(())
}

/// Solve a composite convex quadratic program with low-rank-plus-diagonal curvature,
/// separable $L_1$ center regularization, coordinate box bounds, and linear band constraints
/// via over-relaxed Woodbury-ADMM.
///
/// Minimizes:
/// $$J(x) = \frac{1}{2} x^\top \bigl(\operatorname{diag}(d_Q) + \gamma B^\top B\bigr) x + c^\top x + \sum_{i=1}^N \lambda_i |x_i - x_{0,i}|$$
/// subject to $l_b \le x \le u_b$ and $l_A \le A x \le u_A$, where $\lambda_i = \text{l1\_weight} \cdot p_i$
/// ($p_i = 1$ unless `config.l1_penalty_factors` is provided) and $x_0 = 0$ unless `l1_center` is provided.
///
/// Note that `c` uses the standard minimization sign convention $+c^\top x$ (matching [`crate::solve_qp`]
/// and [`crate::solve_lp`]); to maximize $\mu^\top x - \frac{1}{2} x^\top Q x$, pass `c = -mu`.
///
/// Supports both `RowMajor` and `ColMajor` [`MatRef`] inputs for `low_rank_b` and `a_mat`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
/// [`SoError::NonFiniteInput`], or [`SoError::NumericalInstability`] on invalid inputs or
/// numerical overflow. Infeasible or unbounded feasible problems return `Ok` with
/// [`OptimStatus::PrimalInfeasible`] or [`OptimStatus::DualInfeasible`].
#[allow(
    clippy::too_many_arguments,
    reason = "matches canonical composite Woodbury-ADMM QP problem surface"
)]
pub fn solve_woodbury_admm_qp(
    diag_q: &[f64],
    low_rank_b: Option<MatRef<'_, f64>>,
    gamma: f64,
    c: &[f64],
    l1_weight: f64,
    l1_center: Option<&[f64]>,
    lb: &[f64],
    ub: &[f64],
    a_mat: Option<MatRef<'_, f64>>,
    a_lo: Option<&[f64]>,
    a_hi: Option<&[f64]>,
    config: &AdmmQpConfig,
    warm_start: Option<&mut AdmmWarmStart>,
) -> SoResult<AdmmQpResult> {
    // ------------------------------------------------------------------------
    // 1. Input Validation
    // ------------------------------------------------------------------------
    let n = diag_q.len();
    if n == 0 {
        return Err(SoError::InvalidInput(
            "solve_woodbury_admm_qp: `diag_q` must be non-empty".to_owned(),
        ));
    }
    if c.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_woodbury_admm_qp c".to_owned(),
            expected: n,
            actual: c.len(),
        });
    }
    if lb.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_woodbury_admm_qp lb".to_owned(),
            expected: n,
            actual: lb.len(),
        });
    }
    if ub.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_woodbury_admm_qp ub".to_owned(),
            expected: n,
            actual: ub.len(),
        });
    }
    if let Some(x0) = l1_center
        && x0.len() != n
    {
        return Err(SoError::DimensionMismatch {
            context: "solve_woodbury_admm_qp l1_center".to_owned(),
            expected: n,
            actual: x0.len(),
        });
    }
    if let Some(b) = low_rank_b
        && b.ncols() != n
    {
        return Err(SoError::DimensionMismatch {
            context: "solve_woodbury_admm_qp low_rank_b ncols".to_owned(),
            expected: n,
            actual: b.ncols(),
        });
    }

    let m_full = match a_mat {
        Some(a) => {
            if a.ncols() != n {
                return Err(SoError::DimensionMismatch {
                    context: "solve_woodbury_admm_qp a_mat ncols".to_owned(),
                    expected: n,
                    actual: a.ncols(),
                });
            }
            a.nrows()
        }
        None => {
            if a_lo.is_some() || a_hi.is_some() {
                return Err(SoError::InvalidInput(
                    "solve_woodbury_admm_qp: `a_lo`/`a_hi` provided while `a_mat` is None"
                        .to_owned(),
                ));
            }
            0
        }
    };
    if let Some(lo) = a_lo
        && lo.len() != m_full
    {
        return Err(SoError::DimensionMismatch {
            context: "solve_woodbury_admm_qp a_lo".to_owned(),
            expected: m_full,
            actual: lo.len(),
        });
    }
    if let Some(hi) = a_hi
        && hi.len() != m_full
    {
        return Err(SoError::DimensionMismatch {
            context: "solve_woodbury_admm_qp a_hi".to_owned(),
            expected: m_full,
            actual: hi.len(),
        });
    }

    config.validate(n)?;

    validate_finite_slice("diag_q", diag_q)?;
    for (i, &dq) in diag_q.iter().enumerate() {
        if dq < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "solve_woodbury_admm_qp: diag_q[{i}] must be non-negative, got {dq}"
            )));
        }
    }
    if !gamma.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "gamma".to_owned(),
            index: 0,
        });
    }
    if gamma < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "solve_woodbury_admm_qp: gamma must be non-negative, got {gamma}"
        )));
    }
    if let Some(b) = low_rank_b
        && b.nrows() > 0
    {
        validate_finite_mat("low_rank_b", b)?;
    }
    validate_finite_slice("c", c)?;
    if !l1_weight.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "l1_weight".to_owned(),
            index: 0,
        });
    }
    if l1_weight < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "solve_woodbury_admm_qp: l1_weight must be non-negative, got {l1_weight}"
        )));
    }
    if let Some(x0) = l1_center {
        validate_finite_slice("l1_center", x0)?;
    }
    validate_bounds_pair("lb", "ub", lb, ub)?;

    if let Some(a) = a_mat
        && m_full > 0
    {
        validate_finite_mat("a_mat", a)?;
        for r in 0..m_full {
            let lr = a_lo.map_or(f64::NEG_INFINITY, |s| s[r]);
            let ur = a_hi.map_or(f64::INFINITY, |s| s[r]);
            if lr.is_nan() {
                return Err(SoError::NonFiniteInput {
                    name: "a_lo".to_owned(),
                    index: r,
                });
            }
            if ur.is_nan() {
                return Err(SoError::NonFiniteInput {
                    name: "a_hi".to_owned(),
                    index: r,
                });
            }
            if lr == f64::INFINITY || ur == f64::NEG_INFINITY || lr > ur {
                return Err(SoError::InvalidInput(format!(
                    "solve_woodbury_admm_qp: invalid linear bound interval [{lr}, {ur}] at row {r}"
                )));
            }
        }
    }

    let ws_has_data = if let Some(ref ws) = warm_start {
        let all_empty = ws.x.is_empty()
            && ws.z_box.is_empty()
            && ws.z_lin.is_empty()
            && ws.y_box.is_empty()
            && ws.y_lin.is_empty();
        if !all_empty {
            if ws.x.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "warm_start.x".to_owned(),
                    expected: n,
                    actual: ws.x.len(),
                });
            }
            if ws.z_box.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "warm_start.z_box".to_owned(),
                    expected: n,
                    actual: ws.z_box.len(),
                });
            }
            if ws.z_lin.len() != m_full {
                return Err(SoError::DimensionMismatch {
                    context: "warm_start.z_lin".to_owned(),
                    expected: m_full,
                    actual: ws.z_lin.len(),
                });
            }
            if ws.y_box.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "warm_start.y_box".to_owned(),
                    expected: n,
                    actual: ws.y_box.len(),
                });
            }
            if ws.y_lin.len() != m_full {
                return Err(SoError::DimensionMismatch {
                    context: "warm_start.y_lin".to_owned(),
                    expected: m_full,
                    actual: ws.y_lin.len(),
                });
            }
            validate_finite_slice("warm_start.x", &ws.x)?;
            validate_finite_slice("warm_start.z_box", &ws.z_box)?;
            validate_finite_slice("warm_start.z_lin", &ws.z_lin)?;
            validate_finite_slice("warm_start.y_box", &ws.y_box)?;
            validate_finite_slice("warm_start.y_lin", &ws.y_lin)?;
            true
        } else {
            false
        }
    } else {
        false
    };

    // Build effective L1 weights and centers.
    let mut lam = vec![0.0_f64; n];
    if let Some(ref pf) = config.l1_penalty_factors {
        for i in 0..n {
            let v = l1_weight * pf[i];
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(
                    "solve_woodbury_admm_qp: l1_weight * l1_penalty_factors overflowed".to_owned(),
                ));
            }
            lam[i] = v;
        }
    } else {
        lam.fill(l1_weight);
    }
    let x0: Vec<f64> = match l1_center {
        Some(v) => v.to_vec(),
        None => vec![0.0_f64; n],
    };

    // ------------------------------------------------------------------------
    // 2. Presolve: Row Filtering on A and B + Single-Row Interval Farkas Check
    // ------------------------------------------------------------------------
    let mut orig_rows: Vec<usize> = Vec::with_capacity(m_full);
    let mut row_buf = vec![0.0_f64; n];
    let mut ax_full_buf = vec![0.0_f64; m_full];

    if let Some(a) = a_mat {
        for r in 0..m_full {
            let lr = a_lo.map_or(f64::NEG_INFINITY, |s| s[r]);
            let ur = a_hi.map_or(f64::INFINITY, |s| s[r]);
            if lr == f64::NEG_INFINITY && ur == f64::INFINITY {
                continue;
            }
            for j in 0..n {
                row_buf[j] = a[(r, j)];
            }
            let nu_r = l2_norm(&row_buf);
            if nu_r == 0.0 {
                if lr > 0.0 || ur < 0.0 {
                    let x_cand: Vec<f64> = (0..n).map(|i| clip_bound(0.0, lb[i], ub[i])).collect();
                    let mut tmp_k = vec![0.0_f64; low_rank_b.map_or(0, |b| b.nrows())];
                    let obj = evaluate_objective(
                        &x_cand, diag_q, low_rank_b, gamma, c, &lam, &x0, &mut tmp_k,
                    )
                    .unwrap_or(f64::INFINITY);
                    let viol = lr.max(-ur).max(0.0);
                    return Ok(AdmmQpResult {
                        x: x_cand,
                        objective: obj,
                        primal_residual: viol,
                        dual_residual: 0.0,
                        max_constraint_violation: viol,
                        iterations: 0,
                        converged: false,
                        status: OptimStatus::PrimalInfeasible,
                    });
                }
                continue;
            }

            // Single-row interval Farkas precheck (guarding 0.0 * +-inf = 0.0 and inf cancellation).
            let mut s_max = 0.0_f64;
            let mut s_min = 0.0_f64;
            let mut max_is_pos_inf = false;
            let mut min_is_neg_inf = false;
            for j in 0..n {
                let aij = row_buf[j];
                if aij > 0.0 {
                    if ub[j].is_infinite() {
                        max_is_pos_inf = true;
                    } else if !max_is_pos_inf {
                        s_max += aij * ub[j];
                    }
                    if lb[j].is_infinite() {
                        min_is_neg_inf = true;
                    } else if !min_is_neg_inf {
                        s_min += aij * lb[j];
                    }
                } else if aij < 0.0 {
                    if lb[j].is_infinite() {
                        max_is_pos_inf = true;
                    } else if !max_is_pos_inf {
                        s_max += aij * lb[j];
                    }
                    if ub[j].is_infinite() {
                        min_is_neg_inf = true;
                    } else if !min_is_neg_inf {
                        s_min += aij * ub[j];
                    }
                }
            }
            let lo_fin = if lr.is_finite() { lr.abs() } else { 0.0 };
            let hi_fin = if ur.is_finite() { ur.abs() } else { 0.0 };
            let eps_r = config.tol * 1.0_f64.max(lo_fin).max(hi_fin);
            let impossible_lo = !max_is_pos_inf && s_max.is_finite() && s_max < lr - eps_r;
            let impossible_hi = !min_is_neg_inf && s_min.is_finite() && s_min > ur + eps_r;
            if impossible_lo || impossible_hi {
                let x_cand: Vec<f64> = (0..n).map(|i| clip_bound(0.0, lb[i], ub[i])).collect();
                let (v_max, _) =
                    compute_full_violation(&x_cand, lb, ub, a_mat, a_lo, a_hi, &mut ax_full_buf)?;
                let mut tmp_k = vec![0.0_f64; low_rank_b.map_or(0, |b| b.nrows())];
                let obj = evaluate_objective(
                    &x_cand, diag_q, low_rank_b, gamma, c, &lam, &x0, &mut tmp_k,
                )
                .unwrap_or(f64::INFINITY);
                return Ok(AdmmQpResult {
                    x: x_cand,
                    objective: obj,
                    primal_residual: v_max,
                    dual_residual: 0.0,
                    max_constraint_violation: v_max,
                    iterations: 0,
                    converged: false,
                    status: OptimStatus::PrimalInfeasible,
                });
            }
            orig_rows.push(r);
        }
    }
    let m_eff = orig_rows.len();

    // Filter non-zero rows of B when gamma > 0.
    let mut b_eff_rows: Vec<usize> = Vec::new();
    if let Some(b) = low_rank_b
        && gamma > 0.0
    {
        for k in 0..b.nrows() {
            for j in 0..n {
                row_buf[j] = b[(k, j)];
            }
            if l2_norm(&row_buf) > 0.0 {
                b_eff_rows.push(k);
            }
        }
    }
    let k_eff = b_eff_rows.len();

    // ------------------------------------------------------------------------
    // 3. Exact O(N) Closed-Form Fast-Path when K_eff == 0 and M_eff == 0
    // ------------------------------------------------------------------------
    if k_eff == 0 && m_eff == 0 {
        let mut x_star = vec![0.0_f64; n];
        for i in 0..n {
            if diag_q[i] > 0.0 {
                let g0 = -c[i] - diag_q[i] * x0[i];
                let raw = if g0.is_finite() {
                    let num = soft_threshold(g0, lam[i]);
                    if num == 0.0 {
                        x0[i]
                    } else {
                        x0[i] + num / diag_q[i]
                    }
                } else {
                    let u = (-c[i] / diag_q[i]) - x0[i];
                    let kap = lam[i] / diag_q[i];
                    if !u.is_finite() || !kap.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "solve_woodbury_admm_qp: separable closed-form coordinate {i} overflowed"
                        )));
                    }
                    x0[i] + soft_threshold(u, kap)
                };
                let xi = clip_bound(raw, lb[i], ub[i]);
                if !xi.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "solve_woodbury_admm_qp: separable closed-form coordinate {i} overflowed"
                    )));
                }
                x_star[i] = xi;
            } else if c[i] + lam[i] < 0.0 {
                if ub[i].is_infinite() {
                    let x_cand: Vec<f64> = (0..n)
                        .map(|idx| clip_bound(0.0, lb[idx], ub[idx]))
                        .collect();
                    return Ok(AdmmQpResult {
                        x: x_cand,
                        objective: f64::NEG_INFINITY,
                        primal_residual: 0.0,
                        dual_residual: 0.0,
                        max_constraint_violation: 0.0,
                        iterations: 0,
                        converged: false,
                        status: OptimStatus::DualInfeasible,
                    });
                }
                x_star[i] = ub[i];
            } else if c[i] - lam[i] > 0.0 {
                if lb[i].is_infinite() {
                    let x_cand: Vec<f64> = (0..n)
                        .map(|idx| clip_bound(0.0, lb[idx], ub[idx]))
                        .collect();
                    return Ok(AdmmQpResult {
                        x: x_cand,
                        objective: f64::NEG_INFINITY,
                        primal_residual: 0.0,
                        dual_residual: 0.0,
                        max_constraint_violation: 0.0,
                        iterations: 0,
                        converged: false,
                        status: OptimStatus::DualInfeasible,
                    });
                }
                x_star[i] = lb[i];
            } else {
                x_star[i] = clip_bound(x0[i], lb[i], ub[i]);
            }
        }
        let mut empty_k: [f64; 0] = [];
        let obj = evaluate_objective(&x_star, diag_q, None, 0.0, c, &lam, &x0, &mut empty_k)?;
        if let Some(ws) = warm_start {
            let y1_exact: Vec<f64> = (0..n).map(|i| -(diag_q[i] * x_star[i] + c[i])).collect();
            write_warm_start(
                ws,
                &x_star,
                &x_star,
                &y1_exact,
                &[],
                &[],
                &[],
                a_mat,
                m_full,
            )?;
        }
        return Ok(AdmmQpResult {
            x: x_star,
            objective: obj,
            primal_residual: 0.0,
            dual_residual: 0.0,
            max_constraint_violation: 0.0,
            iterations: 0,
            converged: true,
            status: OptimStatus::Converged,
        });
    }

    // Materialize compact effective B_eff (K_eff x N) and A_eff (M_eff x N) in column-major storage.
    let b_eff_mat = if let Some(b) = low_rank_b
        && k_eff > 0
    {
        let mut mat = Mat::<f64>::zeros(k_eff, n);
        for j in 0..n {
            for (k_new, &k_orig) in b_eff_rows.iter().enumerate() {
                mat[(k_new, j)] = b[(k_orig, j)];
            }
        }
        Some(mat)
    } else {
        None
    };

    let mut a_lo_eff = Vec::with_capacity(m_eff);
    let mut a_hi_eff = Vec::with_capacity(m_eff);
    let a_eff_mat = if let Some(a) = a_mat
        && m_eff > 0
    {
        let mut mat = Mat::<f64>::zeros(m_eff, n);
        for (r_new, &r_orig) in orig_rows.iter().enumerate() {
            a_lo_eff.push(a_lo.map_or(f64::NEG_INFINITY, |s| s[r_orig]));
            a_hi_eff.push(a_hi.map_or(f64::INFINITY, |s| s[r_orig]));
            for j in 0..n {
                mat[(r_new, j)] = a[(r_orig, j)];
            }
        }
        Some(mat)
    } else {
        None
    };

    // ------------------------------------------------------------------------
    // 4. 0-ULP Dyadic Ruiz Equilibration
    // ------------------------------------------------------------------------
    let mut q_diag = diag_q.to_vec();
    if let Some(ref b_eff) = b_eff_mat {
        for j in 0..n {
            let mut sum_sq = 0.0_f64;
            for k in 0..k_eff {
                let bkj = b_eff[(k, j)];
                sum_sq += bkj * bkj;
            }
            q_diag[j] += gamma * sum_sq;
        }
    }

    let mut sigma = vec![0_i32; n];
    let mut alpha = vec![0_i32; m_eff];
    let mut beta: i32 = 0;

    // Pre-normalize constraint rows before the first variable/cost pass so
    // extreme row scales (e.g. 1e-6 vs 1e6) never distort initial variable shifts.
    if let Some(ref a_eff) = a_eff_mat {
        for r in 0..m_eff {
            for i in 0..n {
                row_buf[i] = a_eff[(r, i)];
            }
            let nu_r = l2_norm(&row_buf);
            if nu_r > 0.0 && nu_r.is_finite() {
                alpha[r] = (nu_r.log2().round() as i32).clamp(-150, 150);
            }
        }
    }

    for _ in 0..5 {
        // 1. Cost shift
        let mut sum_q = 0.0_f64;
        let mut max_lin = 0.0_f64;
        for i in 0..n {
            let qi = scale_by_pow2_exp(q_diag[i], 2 * beta + 2 * sigma[i]);
            if qi.is_finite() {
                sum_q += qi;
            }
            let li = scale_by_pow2_exp(c[i].abs() + lam[i], 2 * beta + sigma[i]);
            if li.is_finite() {
                max_lin = max_lin.max(li);
            }
        }
        let avg_q = sum_q / (n as f64);
        let gamma_cost = avg_q.max(max_lin);
        if gamma_cost > 0.0 && gamma_cost.is_finite() {
            let delta_beta = (-0.5 * gamma_cost.log2()).round() as i32;
            beta = (beta + delta_beta).clamp(-150, 150);
        }

        // 2. Variable shift
        for i in 0..n {
            let q_term = if q_diag[i] > 0.0 && q_diag[i].is_finite() {
                scale_by_pow2_exp(q_diag[i].sqrt(), beta + sigma[i])
            } else {
                0.0
            };
            let mut a_term = 0.0_f64;
            if let Some(ref a_eff) = a_eff_mat {
                for r in 0..m_eff {
                    let v = scale_by_pow2_exp(a_eff[(r, i)].abs(), -alpha[r] + sigma[i]);
                    if v.is_finite() {
                        a_term = a_term.max(v);
                    }
                }
            }
            let delta_i = q_term.max(a_term);
            if delta_i > 0.0 && delta_i.is_finite() {
                let delta_sigma = -(delta_i.log2().round() as i32);
                sigma[i] = (sigma[i] + delta_sigma).clamp(-150, 150);
            }
        }

        // 3. Constraint row shift
        if let Some(ref a_eff) = a_eff_mat {
            for r in 0..m_eff {
                for i in 0..n {
                    row_buf[i] = scale_by_pow2_exp(a_eff[(r, i)], sigma[i]);
                }
                let nu_r = l2_norm(&row_buf);
                if nu_r > 0.0 && nu_r.is_finite() {
                    alpha[r] = (nu_r.log2().round() as i32).clamp(-150, 150);
                }
            }
        }
    }

    // Apply exact dyadic shifts; fall back to identity scaling if extreme exponents overflow.
    let apply_scaling = |beta_e: i32, sigma_e: &[i32], alpha_e: &[i32]| -> Option<_> {
        let mut d_q_t = vec![0.0_f64; n];
        let mut c_t = vec![0.0_f64; n];
        let mut lam_t = vec![0.0_f64; n];
        let mut x0_t = vec![0.0_f64; n];
        let mut lb_t = vec![0.0_f64; n];
        let mut ub_t = vec![0.0_f64; n];
        for i in 0..n {
            d_q_t[i] = scale_by_pow2_exp(diag_q[i], 2 * beta_e + 2 * sigma_e[i]);
            c_t[i] = scale_by_pow2_exp(c[i], 2 * beta_e + sigma_e[i]);
            lam_t[i] = scale_by_pow2_exp(lam[i], 2 * beta_e + sigma_e[i]);
            x0_t[i] = scale_by_pow2_exp(x0[i], -sigma_e[i]);
            lb_t[i] = scale_bound(lb[i], -sigma_e[i]);
            ub_t[i] = scale_bound(ub[i], -sigma_e[i]);
            if !d_q_t[i].is_finite()
                || !c_t[i].is_finite()
                || !lam_t[i].is_finite()
                || !x0_t[i].is_finite()
                || (lb[i].is_finite() && !lb_t[i].is_finite())
                || (ub[i].is_finite() && !ub_t[i].is_finite())
            {
                return None;
            }
        }
        let b_t = if let Some(ref b_eff) = b_eff_mat {
            let mut m = Mat::<f64>::zeros(k_eff, n);
            for j in 0..n {
                let exp = beta_e + sigma_e[j];
                for k in 0..k_eff {
                    let v = scale_by_pow2_exp(b_eff[(k, j)], exp);
                    if !v.is_finite() {
                        return None;
                    }
                    m[(k, j)] = v;
                }
            }
            Some(m)
        } else {
            None
        };
        let mut a_lo_t = vec![0.0_f64; m_eff];
        let mut a_hi_t = vec![0.0_f64; m_eff];
        let a_t = if let Some(ref a_eff) = a_eff_mat {
            let mut m = Mat::<f64>::zeros(m_eff, n);
            for r in 0..m_eff {
                a_lo_t[r] = scale_bound(a_lo_eff[r], -alpha_e[r]);
                a_hi_t[r] = scale_bound(a_hi_eff[r], -alpha_e[r]);
                if (a_lo_eff[r].is_finite() && !a_lo_t[r].is_finite())
                    || (a_hi_eff[r].is_finite() && !a_hi_t[r].is_finite())
                {
                    return None;
                }
                for j in 0..n {
                    let v = scale_by_pow2_exp(a_eff[(r, j)], -alpha_e[r] + sigma_e[j]);
                    if !v.is_finite() {
                        return None;
                    }
                    m[(r, j)] = v;
                }
            }
            Some(m)
        } else {
            None
        };
        Some((
            d_q_t, b_t, c_t, lam_t, x0_t, lb_t, ub_t, a_t, a_lo_t, a_hi_t,
        ))
    };

    let (
        d_q_tilde,
        b_tilde_mat,
        c_tilde,
        lam_tilde,
        x0_tilde,
        lb_tilde,
        ub_tilde,
        a_tilde_mat,
        a_lo_tilde,
        a_hi_tilde,
    ) = if let Some(scaled) = apply_scaling(beta, &sigma, &alpha) {
        scaled
    } else {
        beta = 0;
        sigma.fill(0);
        alpha.fill(0);
        apply_scaling(beta, &sigma, &alpha).ok_or_else(|| {
            SoError::NumericalInstability(
                "solve_woodbury_admm_qp: problem entries exceed finite range".to_owned(),
            )
        })?
    };

    // ------------------------------------------------------------------------
    // 5. Penalty Initialization & Initial KKT Factorization
    // ------------------------------------------------------------------------
    let mut rho1 = match config.rho {
        Some(r) => r,
        None => {
            let mut pos_curv: Vec<f64> = Vec::with_capacity(n);
            for j in 0..n {
                let mut qj = d_q_tilde[j];
                if let Some(ref bt) = b_tilde_mat {
                    let mut col_sq = 0.0_f64;
                    for k in 0..k_eff {
                        let v = bt[(k, j)];
                        col_sq += v * v;
                    }
                    qj += gamma * col_sq;
                }
                if qj > 1e-12 && qj.is_finite() {
                    pos_curv.push(qj);
                }
            }
            if pos_curv.is_empty() {
                0.1
            } else {
                pos_curv.sort_by(f64::total_cmp);
                let mid = pos_curv.len() / 2;
                let med = if pos_curv.len().is_multiple_of(2) {
                    0.5 * (pos_curv[mid - 1] + pos_curv[mid])
                } else {
                    pos_curv[mid]
                };
                med.clamp(1e-2, 1e4)
            }
        }
    };

    let is_eq_row: Vec<bool> = (0..m_eff)
        .map(|r| a_lo_tilde[r].is_finite() && a_lo_tilde[r] == a_hi_tilde[r])
        .collect();
    let mut rho2: Vec<f64> = (0..m_eff)
        .map(|r| {
            if is_eq_row[r] {
                256.0 * rho1
            } else {
                4.0 * rho1
            }
        })
        .collect();

    let mut kkt_work = KktWork::new(n, k_eff, m_eff);
    let mut kkt = kkt_work.factor(
        &d_q_tilde,
        b_tilde_mat.as_ref().map(Mat::as_ref),
        gamma,
        a_tilde_mat.as_ref().map(Mat::as_ref),
        rho1,
        &rho2,
    )?;

    // ------------------------------------------------------------------------
    // 6. State Initialization & Pre-Allocated Hot-Loop Workspace
    // ------------------------------------------------------------------------
    let mut x_tilde = vec![0.0_f64; n];
    let mut z1_tilde = vec![0.0_f64; n];
    let mut z2_tilde = vec![0.0_f64; m_eff];
    let mut y1_tilde = vec![0.0_f64; n];
    let mut y2_tilde = vec![0.0_f64; m_eff];
    let mut ax_tilde = vec![0.0_f64; m_eff];

    let mut ws_loaded = false;
    if ws_has_data && let Some(ref ws) = warm_start {
        for i in 0..n {
            x_tilde[i] = scale_by_pow2_exp(ws.x[i], -sigma[i]);
            z1_tilde[i] = scale_by_pow2_exp(ws.z_box[i], -sigma[i]);
            y1_tilde[i] = scale_by_pow2_exp(ws.y_box[i], 2 * beta + sigma[i]);
        }
        for (eff_r, &orig_r) in orig_rows.iter().enumerate() {
            z2_tilde[eff_r] = scale_by_pow2_exp(ws.z_lin[orig_r], -alpha[eff_r]);
            y2_tilde[eff_r] = scale_by_pow2_exp(ws.y_lin[orig_r], 2 * beta + alpha[eff_r]);
        }
        let all_scaled_finite = x_tilde.iter().all(|v| v.is_finite())
            && z1_tilde.iter().all(|v| v.is_finite())
            && y1_tilde.iter().all(|v| v.is_finite())
            && z2_tilde.iter().all(|v| v.is_finite())
            && y2_tilde.iter().all(|v| v.is_finite());
        if all_scaled_finite {
            let ax_ok = if let Some(ref at) = a_tilde_mat {
                mat_vec_mul_into(at.as_ref(), &x_tilde, &mut ax_tilde).is_ok()
                    && ax_tilde.iter().all(|v| v.is_finite())
            } else {
                true
            };
            ws_loaded = ax_ok;
        }
    }
    if !ws_loaded {
        y1_tilde.fill(0.0);
        y2_tilde.fill(0.0);
        for i in 0..n {
            let x0i = clip_bound(0.0, lb_tilde[i], ub_tilde[i]);
            x_tilde[i] = if x0i.is_finite() { x0i } else { 0.0 };
            z1_tilde[i] = x_tilde[i];
        }
        if let Some(ref at) = a_tilde_mat {
            mat_vec_mul_into(at.as_ref(), &x_tilde, &mut ax_tilde)?;
            for r in 0..m_eff {
                z2_tilde[r] = clip_bound(ax_tilde[r], a_lo_tilde[r], a_hi_tilde[r]);
            }
        }
    }

    // Pre-allocated scratch buffers (zero heap allocations inside ADMM loop).
    let mut rhs = vec![0.0_f64; n];
    let mut tmp_m = vec![0.0_f64; m_eff];
    let mut tmp_k = vec![0.0_f64; k_eff];
    let mut x_orig = vec![0.0_f64; n];
    let mut z1_orig = vec![0.0_f64; n];
    let mut z2_orig = vec![0.0_f64; m_eff];
    let mut y1_orig = vec![0.0_f64; n];
    let mut y2_orig = vec![0.0_f64; m_eff];
    let mut ax_orig = vec![0.0_f64; m_eff];
    let mut qx_orig = vec![0.0_f64; n];
    let mut at_y2_orig = vec![0.0_f64; n];
    let mut x_polish = vec![0.0_f64; n];

    let mut x_prev_tilde = vec![0.0_f64; n];
    let mut y1_prev_tilde = vec![0.0_f64; n];
    let mut y2_prev_tilde = vec![0.0_f64; m_eff];
    let mut dx_orig = vec![0.0_f64; n];
    let mut q_dx_orig = vec![0.0_f64; n];
    let mut a_dx_orig = vec![0.0_f64; m_eff];
    let mut dy1_orig = vec![0.0_f64; n];
    let mut dy2_orig = vec![0.0_f64; m_eff];
    let mut at_dy2_orig = vec![0.0_f64; n];
    let mut qx_tilde = vec![0.0_f64; n];
    let mut at_y2_tilde = vec![0.0_f64; n];

    let c_inf = inf_norm(c);
    let lam_inf = inf_norm(&lam);
    let c_lam_scale = 1.0_f64.max(c_inf).max(lam_inf);
    let mut b_max = 1.0_f64;
    for i in 0..n {
        if lb[i].is_finite() {
            b_max = b_max.max(lb[i].abs());
        }
        if ub[i].is_finite() {
            b_max = b_max.max(ub[i].abs());
        }
    }
    for r in 0..m_eff {
        if a_lo_eff[r].is_finite() {
            b_max = b_max.max(a_lo_eff[r].abs());
        }
        if a_hi_eff[r].is_finite() {
            b_max = b_max.max(a_hi_eff[r].abs());
        }
    }
    let eps_inf = config.tol.min(1e-7);
    let omega = config.alpha_relax;
    let one_minus_omega = 1.0 - omega;

    // Helper closure-style macro/function to unscale & compute KKT residuals.
    let unscale_and_residuals = |x_t: &[f64],
                                 z1_t: &[f64],
                                 z2_t: &[f64],
                                 y1_t: &[f64],
                                 y2_t: &[f64],
                                 ax_t: &[f64],
                                 x_o: &mut [f64],
                                 z1_o: &mut [f64],
                                 z2_o: &mut [f64],
                                 y1_o: &mut [f64],
                                 y2_o: &mut [f64],
                                 ax_o: &mut [f64],
                                 qx_o: &mut [f64],
                                 at_y2_o: &mut [f64],
                                 x_pol: &mut [f64],
                                 tk: &mut [f64],
                                 ax_full: &mut [f64]|
     -> SoResult<(f64, f64, f64, f64, f64, f64)> {
        let mut r_prim = 0.0_f64;
        let mut s_prim = 1.0_f64;
        for i in 0..n {
            x_o[i] = scale_by_pow2_exp(x_t[i], sigma[i]);
            z1_o[i] = scale_by_pow2_exp(z1_t[i], sigma[i]);
            y1_o[i] = scale_by_pow2_exp(y1_t[i], -2 * beta - sigma[i]);
            x_pol[i] = clip_bound(z1_o[i], lb[i], ub[i]);
            r_prim = r_prim.max((x_o[i] - z1_o[i]).abs());
            s_prim = s_prim.max(x_o[i].abs()).max(z1_o[i].abs());
        }
        for r in 0..m_eff {
            ax_o[r] = scale_by_pow2_exp(ax_t[r], alpha[r]);
            z2_o[r] = scale_by_pow2_exp(z2_t[r], alpha[r]);
            y2_o[r] = scale_by_pow2_exp(y2_t[r], -2 * beta - alpha[r]);
            r_prim = r_prim.max((ax_o[r] - z2_o[r]).abs());
            s_prim = s_prim.max(ax_o[r].abs()).max(z2_o[r].abs());
        }

        compute_q_matvec(
            x_o,
            diag_q,
            b_eff_mat.as_ref().map(Mat::as_ref),
            gamma,
            tk,
            qx_o,
        )?;
        if let Some(ref a_eff) = a_eff_mat {
            mat_vec_mul_into(a_eff.as_ref().transpose(), y2_o, at_y2_o)?;
        } else {
            at_y2_o.fill(0.0);
        }

        let mut r_dual = 0.0_f64;
        let mut s_dual = 1.0_f64.max(c_inf);
        for i in 0..n {
            let rd = qx_o[i] + c[i] + y1_o[i] + at_y2_o[i];
            r_dual = r_dual.max(rd.abs());
            s_dual = s_dual
                .max(qx_o[i].abs())
                .max(y1_o[i].abs())
                .max(at_y2_o[i].abs());
        }

        let (v_max, s_feas) = compute_full_violation(x_pol, lb, ub, a_mat, a_lo, a_hi, ax_full)?;
        Ok((r_prim, s_prim, r_dual, s_dual, v_max, s_feas))
    };

    // Check immediate convergence for user-provided warm start at iter == 0
    // (including subdifferential complementarity verification on (z, y)).
    if ws_loaded {
        let (r_prim, s_prim, r_dual, s_dual, v_max, s_feas) = unscale_and_residuals(
            &x_tilde,
            &z1_tilde,
            &z2_tilde,
            &y1_tilde,
            &y2_tilde,
            &ax_tilde,
            &mut x_orig,
            &mut z1_orig,
            &mut z2_orig,
            &mut y1_orig,
            &mut y2_orig,
            &mut ax_orig,
            &mut qx_orig,
            &mut at_y2_orig,
            &mut x_polish,
            &mut tmp_k,
            &mut ax_full_buf,
        )?;
        let mut subdiff_ok = true;
        for i in 0..n {
            let v = z1_tilde[i] + y1_tilde[i] / rho1;
            let prox = clip_bound(
                x0_tilde[i] + soft_threshold(v - x0_tilde[i], lam_tilde[i] / rho1),
                lb_tilde[i],
                ub_tilde[i],
            );
            let diff_orig = scale_by_pow2_exp((prox - z1_tilde[i]).abs(), sigma[i]);
            if !diff_orig.is_finite() || diff_orig > config.tol * s_prim {
                subdiff_ok = false;
                break;
            }
        }
        if subdiff_ok {
            for r in 0..m_eff {
                let prox = clip_bound(
                    z2_tilde[r] + y2_tilde[r] / rho2[r],
                    a_lo_tilde[r],
                    a_hi_tilde[r],
                );
                let diff_orig = scale_by_pow2_exp((prox - z2_tilde[r]).abs(), alpha[r]);
                if !diff_orig.is_finite() || diff_orig > config.tol * s_prim {
                    subdiff_ok = false;
                    break;
                }
            }
        }
        if subdiff_ok
            && r_prim <= config.tol * s_prim
            && r_dual <= config.tol * s_dual
            && v_max <= config.tol * s_feas
        {
            let obj = evaluate_objective(
                &x_polish,
                diag_q,
                b_eff_mat.as_ref().map(Mat::as_ref),
                gamma,
                c,
                &lam,
                &x0,
                &mut tmp_k,
            )?;
            if let Some(ws) = warm_start {
                write_warm_start(
                    ws, &x_orig, &z1_orig, &y1_orig, &z2_orig, &y2_orig, &orig_rows, a_mat, m_full,
                )?;
            }
            return Ok(AdmmQpResult {
                x: x_polish,
                objective: obj,
                primal_residual: r_prim,
                dual_residual: r_dual,
                max_constraint_violation: v_max,
                iterations: 0,
                converged: true,
                status: OptimStatus::Converged,
            });
        }
    }

    // ------------------------------------------------------------------------
    // 7. Main Over-Relaxed ADMM Loop (Zero Hot-Loop Heap Allocations)
    // ------------------------------------------------------------------------
    let mut n_adapt: usize = 0;
    let mut prim_inf_streak: usize = 0;
    let mut dual_inf_streak: usize = 0;
    let mut last_r_prim = f64::INFINITY;
    let mut last_r_dual = f64::INFINITY;
    let mut last_v_max = f64::INFINITY;
    let mut iters_done: usize = 0;
    let mut status = OptimStatus::MaxIterations;

    for iter in 1..=config.max_iter {
        let do_check = iter.is_multiple_of(5) || iter == config.max_iter;
        let do_inf_check = iter >= 25 && iter.is_multiple_of(5);
        if do_inf_check {
            x_prev_tilde.copy_from_slice(&x_tilde);
            y1_prev_tilde.copy_from_slice(&y1_tilde);
            y2_prev_tilde.copy_from_slice(&y2_tilde);
        }

        // Step 1: Assemble RHS and solve H_rho * x_tilde = rhs.
        for i in 0..n {
            rhs[i] = -c_tilde[i] + rho1 * z1_tilde[i] - y1_tilde[i];
        }
        if let Some(ref at) = a_tilde_mat {
            for r in 0..m_eff {
                tmp_m[r] = rho2[r] * z2_tilde[r] - y2_tilde[r];
            }
            mat_vec_update(1.0, &mut rhs, 1.0, at.as_ref().transpose(), &tmp_m)?;
        }
        kkt.solve_in_place(&mut rhs)?;
        x_tilde.copy_from_slice(&rhs);
        if let Some(ref at) = a_tilde_mat {
            mat_vec_mul_into(at.as_ref(), &x_tilde, &mut ax_tilde)?;
        }

        // Step 2: Over-relaxed fused box + L1 proximal update & dual update.
        let inv_rho1 = 1.0 / rho1;
        for i in 0..n {
            let x_hat = omega * x_tilde[i] + one_minus_omega * z1_tilde[i];
            let v = x_hat + y1_tilde[i] * inv_rho1;
            let z_new = clip_bound(
                x0_tilde[i] + soft_threshold(v - x0_tilde[i], lam_tilde[i] * inv_rho1),
                lb_tilde[i],
                ub_tilde[i],
            );
            z1_tilde[i] = z_new;
            y1_tilde[i] += rho1 * (x_hat - z_new);
        }

        // Step 3: Over-relaxed linear band projection & dual update.
        for r in 0..m_eff {
            let a_hat = omega * ax_tilde[r] + one_minus_omega * z2_tilde[r];
            let z_new = clip_bound(a_hat + y2_tilde[r] / rho2[r], a_lo_tilde[r], a_hi_tilde[r]);
            z2_tilde[r] = z_new;
            y2_tilde[r] += rho2[r] * (a_hat - z_new);
        }

        iters_done = iter;

        if do_check {
            let (r_prim, s_prim, r_dual, s_dual, v_max, s_feas) = unscale_and_residuals(
                &x_tilde,
                &z1_tilde,
                &z2_tilde,
                &y1_tilde,
                &y2_tilde,
                &ax_tilde,
                &mut x_orig,
                &mut z1_orig,
                &mut z2_orig,
                &mut y1_orig,
                &mut y2_orig,
                &mut ax_orig,
                &mut qx_orig,
                &mut at_y2_orig,
                &mut x_polish,
                &mut tmp_k,
                &mut ax_full_buf,
            )?;
            last_r_prim = r_prim;
            last_r_dual = r_dual;
            last_v_max = v_max;

            if !r_prim.is_finite() || !r_dual.is_finite() || !v_max.is_finite() {
                return Err(SoError::NumericalInstability(
                    "solve_woodbury_admm_qp: non-finite iterate encountered".to_owned(),
                ));
            }

            if r_prim <= config.tol * s_prim
                && r_dual <= config.tol * s_dual
                && v_max <= config.tol * s_feas
            {
                status = OptimStatus::Converged;
                break;
            }

            // Dynamic Banjac–Goulart–Stellato–Boyd (2019) infeasibility certificates.
            if do_inf_check {
                // (a) Primal infeasibility (Farkas dual ray certificate)
                let mut norm_dy = 0.0_f64;
                for i in 0..n {
                    dy1_orig[i] =
                        scale_by_pow2_exp(y1_tilde[i] - y1_prev_tilde[i], -2 * beta - sigma[i]);
                    norm_dy = norm_dy.max(dy1_orig[i].abs());
                }
                for r in 0..m_eff {
                    dy2_orig[r] =
                        scale_by_pow2_exp(y2_tilde[r] - y2_prev_tilde[r], -2 * beta - alpha[r]);
                    norm_dy = norm_dy.max(dy2_orig[r].abs());
                }
                let mut is_prim_inf = false;
                if norm_dy > 1e-14 && norm_dy.is_finite() {
                    let tiny_dy = 1e-2 * eps_inf * norm_dy;
                    let mut domain_ok = true;
                    let mut support_val = 0.0_f64;
                    for i in 0..n {
                        let dyi = dy1_orig[i];
                        if dyi > 0.0 {
                            if ub[i].is_finite() {
                                support_val += dyi * ub[i];
                            } else if dyi <= tiny_dy {
                                dy1_orig[i] = 0.0;
                            } else {
                                domain_ok = false;
                                break;
                            }
                        } else if dyi < 0.0 {
                            if lb[i].is_finite() {
                                support_val += dyi * lb[i];
                            } else if -dyi <= tiny_dy {
                                dy1_orig[i] = 0.0;
                            } else {
                                domain_ok = false;
                                break;
                            }
                        }
                    }
                    if domain_ok {
                        for r in 0..m_eff {
                            let dyr = dy2_orig[r];
                            if dyr > 0.0 {
                                if a_hi_eff[r].is_finite() {
                                    support_val += dyr * a_hi_eff[r];
                                } else if dyr <= tiny_dy {
                                    dy2_orig[r] = 0.0;
                                } else {
                                    domain_ok = false;
                                    break;
                                }
                            } else if dyr < 0.0 {
                                if a_lo_eff[r].is_finite() {
                                    support_val += dyr * a_lo_eff[r];
                                } else if -dyr <= tiny_dy {
                                    dy2_orig[r] = 0.0;
                                } else {
                                    domain_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if domain_ok && support_val < -eps_inf * norm_dy {
                        if let Some(ref a_eff) = a_eff_mat {
                            mat_vec_mul_into(
                                a_eff.as_ref().transpose(),
                                &dy2_orig,
                                &mut at_dy2_orig,
                            )?;
                        } else {
                            at_dy2_orig.fill(0.0);
                        }
                        let mut ker_err = 0.0_f64;
                        for i in 0..n {
                            ker_err = ker_err.max((dy1_orig[i] + at_dy2_orig[i]).abs());
                        }
                        if ker_err <= eps_inf * norm_dy
                            && support_val < -eps_inf * norm_dy - (n as f64) * b_max * ker_err
                        {
                            is_prim_inf = true;
                        }
                    }
                }
                if is_prim_inf {
                    prim_inf_streak += 1;
                    if prim_inf_streak >= 3 {
                        status = OptimStatus::PrimalInfeasible;
                        break;
                    }
                } else {
                    prim_inf_streak = 0;
                }

                // (b) Dual infeasibility (L1-aware primal recession certificate)
                let mut norm_dx = 0.0_f64;
                for i in 0..n {
                    dx_orig[i] = scale_by_pow2_exp(x_tilde[i] - x_prev_tilde[i], sigma[i]);
                    norm_dx = norm_dx.max(dx_orig[i].abs());
                }
                let mut is_dual_inf = false;
                if norm_dx > 1e-14 && norm_dx.is_finite() {
                    let ray_tol = eps_inf * norm_dx;
                    let mut box_ok = true;
                    for i in 0..n {
                        if (dx_orig[i] > ray_tol && ub[i].is_finite())
                            || (dx_orig[i] < -ray_tol && lb[i].is_finite())
                        {
                            box_ok = false;
                            break;
                        }
                    }
                    if box_ok {
                        compute_q_matvec(
                            &dx_orig,
                            diag_q,
                            b_eff_mat.as_ref().map(Mat::as_ref),
                            gamma,
                            &mut tmp_k,
                            &mut q_dx_orig,
                        )?;
                        let q_dx_inf = inf_norm(&q_dx_orig);
                        if q_dx_inf <= ray_tol {
                            let mut lin_ok = true;
                            if let Some(ref a_eff) = a_eff_mat {
                                mat_vec_mul_into(a_eff.as_ref(), &dx_orig, &mut a_dx_orig)?;
                                for r in 0..m_eff {
                                    if (a_dx_orig[r] > ray_tol && a_hi_eff[r].is_finite())
                                        || (a_dx_orig[r] < -ray_tol && a_lo_eff[r].is_finite())
                                    {
                                        lin_ok = false;
                                        break;
                                    }
                                }
                            }
                            if lin_ok {
                                let mut slope = 0.0_f64;
                                for i in 0..n {
                                    slope += c[i] * dx_orig[i] + lam[i] * dx_orig[i].abs();
                                }
                                if slope < -eps_inf * norm_dx * c_lam_scale {
                                    is_dual_inf = true;
                                }
                            }
                        }
                    }
                }
                if is_dual_inf {
                    dual_inf_streak += 1;
                    if dual_inf_streak >= 3 {
                        status = OptimStatus::DualInfeasible;
                        break;
                    }
                } else {
                    dual_inf_streak = 0;
                }
            }
        }

        // Adaptive rho balancing with strict Fejer freeze (iter <= max_iter / 2 && n_adapt < 6).
        if config.adaptive_rho
            && iter.is_multiple_of(25)
            && iter <= config.max_iter / 2
            && n_adapt < 6
        {
            let mut rp_t = 0.0_f64;
            let mut sp_t = 1e-12_f64;
            for i in 0..n {
                rp_t = rp_t.max((x_tilde[i] - z1_tilde[i]).abs());
                sp_t = sp_t.max(x_tilde[i].abs()).max(z1_tilde[i].abs());
            }
            for r in 0..m_eff {
                rp_t = rp_t.max((ax_tilde[r] - z2_tilde[r]).abs());
                sp_t = sp_t.max(ax_tilde[r].abs()).max(z2_tilde[r].abs());
            }
            let r_p_bar = rp_t / sp_t;

            compute_q_matvec(
                &x_tilde,
                &d_q_tilde,
                b_tilde_mat.as_ref().map(Mat::as_ref),
                gamma,
                &mut tmp_k,
                &mut qx_tilde,
            )?;
            if let Some(ref at) = a_tilde_mat {
                mat_vec_mul_into(at.as_ref().transpose(), &y2_tilde, &mut at_y2_tilde)?;
            } else {
                at_y2_tilde.fill(0.0);
            }
            let mut rd_t = 0.0_f64;
            let mut sd_t = 1e-12_f64;
            for i in 0..n {
                let rd = qx_tilde[i] + c_tilde[i] + y1_tilde[i] + at_y2_tilde[i];
                rd_t = rd_t.max(rd.abs());
                sd_t = sd_t
                    .max(qx_tilde[i].abs())
                    .max(c_tilde[i].abs())
                    .max(y1_tilde[i].abs())
                    .max(at_y2_tilde[i].abs());
            }
            let r_d_bar = rd_t / sd_t;

            let tau = (r_p_bar / r_d_bar.max(1e-16)).sqrt();
            if tau.is_finite() && (tau > 5.0 || tau < 0.2) {
                let rho1_new = (rho1 * tau.clamp(0.2, 5.0)).clamp(1e-6, 1e6);
                if (rho1_new - rho1).abs() > 1e-12 * rho1 {
                    rho1 = rho1_new;
                    for r in 0..m_eff {
                        rho2[r] = if is_eq_row[r] {
                            256.0 * rho1
                        } else {
                            4.0 * rho1
                        };
                    }
                    kkt = kkt_work.factor(
                        &d_q_tilde,
                        b_tilde_mat.as_ref().map(Mat::as_ref),
                        gamma,
                        a_tilde_mat.as_ref().map(Mat::as_ref),
                        rho1,
                        &rho2,
                    )?;
                    n_adapt += 1;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 8. Final Objective, Warm-Start Update & Result Construction
    // ------------------------------------------------------------------------
    let obj = if status == OptimStatus::DualInfeasible {
        f64::NEG_INFINITY
    } else {
        evaluate_objective(
            &x_polish,
            diag_q,
            b_eff_mat.as_ref().map(Mat::as_ref),
            gamma,
            c,
            &lam,
            &x0,
            &mut tmp_k,
        )?
    };

    if matches!(status, OptimStatus::Converged | OptimStatus::MaxIterations)
        && let Some(ws) = warm_start
    {
        write_warm_start(
            ws, &x_orig, &z1_orig, &y1_orig, &z2_orig, &y2_orig, &orig_rows, a_mat, m_full,
        )?;
    }

    Ok(AdmmQpResult {
        x: x_polish,
        objective: obj,
        primal_residual: last_r_prim,
        dual_residual: last_r_dual,
        max_constraint_violation: last_v_max,
        iterations: iters_done,
        converged: status == OptimStatus::Converged,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipm::{IpmConfig, solve_qp};
    use so_core::SoRng;
    use so_linalg::{mat_from_row_major, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

    /// Independent reference via epigraph-split `so_optim::solve_qp` (Mehrotra IPM).
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors composite QP test parameters for IPM epigraph reference"
    )]
    fn ref_via_ipm(
        diag_q: &[f64],
        b_mat: Option<MatRef<'_, f64>>,
        gamma: f64,
        c: &[f64],
        lam: &[f64],
        x0: &[f64],
        lb: &[f64],
        ub: &[f64],
        a_mat: Option<MatRef<'_, f64>>,
        a_lo: Option<&[f64]>,
        a_hi: Option<&[f64]>,
    ) -> (Vec<f64>, f64) {
        let n = diag_q.len();
        let dim = 3 * n;
        let mut h = Mat::<f64>::zeros(dim, dim);
        for i in 0..n {
            h[(i, i)] = diag_q[i];
        }
        if let Some(b) = b_mat
            && gamma > 0.0
        {
            for k in 0..b.nrows() {
                for i in 0..n {
                    for j in 0..n {
                        h[(i, j)] += gamma * b[(k, i)] * b[(k, j)];
                    }
                }
            }
        }
        let mut c_ext = vec![0.0_f64; dim];
        for i in 0..n {
            c_ext[i] = c[i];
            c_ext[n + i] = lam[i];
            c_ext[2 * n + i] = lam[i];
        }

        // Equalities: x - u^+ + u^- = x0, plus any equality rows in A.
        let mut eq_rows: Vec<Vec<f64>> = Vec::new();
        let mut eq_rhs: Vec<f64> = Vec::new();
        for i in 0..n {
            let mut row = vec![0.0_f64; dim];
            row[i] = 1.0;
            row[n + i] = -1.0;
            row[2 * n + i] = 1.0;
            eq_rows.push(row);
            eq_rhs.push(x0[i]);
        }

        // Inequalities: -u^+ <= 0, -u^- <= 0, box bounds, linear bands.
        let mut ineq_rows: Vec<Vec<f64>> = Vec::new();
        let mut ineq_rhs: Vec<f64> = Vec::new();
        for i in 0..n {
            let mut r1 = vec![0.0_f64; dim];
            r1[n + i] = -1.0;
            ineq_rows.push(r1);
            ineq_rhs.push(0.0);

            let mut r2 = vec![0.0_f64; dim];
            r2[2 * n + i] = -1.0;
            ineq_rows.push(r2);
            ineq_rhs.push(0.0);

            if ub[i].is_finite() {
                let mut ru = vec![0.0_f64; dim];
                ru[i] = 1.0;
                ineq_rows.push(ru);
                ineq_rhs.push(ub[i]);
            }
            if lb[i].is_finite() {
                let mut rl = vec![0.0_f64; dim];
                rl[i] = -1.0;
                ineq_rows.push(rl);
                ineq_rhs.push(-lb[i]);
            }
        }
        if let Some(a) = a_mat {
            for r in 0..a.nrows() {
                let lo = a_lo.map_or(f64::NEG_INFINITY, |s| s[r]);
                let hi = a_hi.map_or(f64::INFINITY, |s| s[r]);
                let mut row = vec![0.0_f64; dim];
                for j in 0..n {
                    row[j] = a[(r, j)];
                }
                if lo.is_finite() && hi.is_finite() && lo == hi {
                    eq_rows.push(row);
                    eq_rhs.push(lo);
                } else {
                    if hi.is_finite() {
                        ineq_rows.push(row.clone());
                        ineq_rhs.push(hi);
                    }
                    if lo.is_finite() {
                        let neg_row: Vec<f64> = row.iter().map(|&v| -v).collect();
                        ineq_rows.push(neg_row);
                        ineq_rhs.push(-lo);
                    }
                }
            }
        }

        let a_eq = Mat::from_fn(eq_rows.len(), dim, |r, j| eq_rows[r][j]);
        let g_ineq = Mat::from_fn(ineq_rows.len(), dim, |r, j| ineq_rows[r][j]);
        let ipm_cfg = IpmConfig {
            tol: 1e-11,
            max_iter: 300,
            ..IpmConfig::default()
        };
        let sol = solve_qp(
            h.as_ref(),
            &c_ext,
            Some((a_eq.as_ref(), &eq_rhs)),
            Some((g_ineq.as_ref(), &ineq_rhs)),
            &ipm_cfg,
        )
        .expect("reference IPM solve_qp");
        assert!(sol.converged, "reference IPM failed to converge");
        let x_star = sol.x[..n].to_vec();
        let mut tmp_k = vec![0.0_f64; b_mat.map_or(0, |b| b.nrows())];
        let obj =
            evaluate_objective(&x_star, diag_q, b_mat, gamma, c, lam, x0, &mut tmp_k).unwrap();
        (x_star, obj)
    }

    #[test]
    fn separable_closed_form_fast_path_and_unbounded_detection() {
        let diag_q = [2.0, 4.0, 0.0, 0.0];
        let c = [-3.0, 5.0, -0.4, -2.0];
        let x0 = [0.5, -0.2, 0.3, 0.0];
        let lb = [0.0, -2.0, -1.0, -1.0];
        let ub = [2.0, 2.0, 1.0, 1.5];
        let cfg = AdmmQpConfig::default();
        let res = solve_woodbury_admm_qp(
            &diag_q,
            None,
            0.0,
            &c,
            0.5,
            Some(&x0),
            &lb,
            &ub,
            None,
            None,
            None,
            &cfg,
            None,
        )
        .unwrap();
        assert!(res.converged);
        assert_eq!(res.iterations, 0);
        assert_eq!(res.status, OptimStatus::Converged);

        let (x_ref, obj_ref) = ref_via_ipm(
            &diag_q, None, 0.0, &c, &[0.5; 4], &x0, &lb, &ub, None, None, None,
        );
        for i in 0..4 {
            assert!(
                (res.x[i] - x_ref[i]).abs() < 1e-7,
                "coord {i}: {} vs {}",
                res.x[i],
                x_ref[i]
            );
        }
        assert!((res.objective - obj_ref).abs() < 1e-8);

        // Trap 5(a): min_{x in R} -0.5 x + 1.0 |x| MUST converge to x* = 0 (not DualInfeasible!).
        let bounded_l1 = solve_woodbury_admm_qp(
            &[0.0],
            None,
            0.0,
            &[-0.5],
            1.0,
            None,
            &[f64::NEG_INFINITY],
            &[f64::INFINITY],
            None,
            None,
            None,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(bounded_l1.status, OptimStatus::Converged);
        assert!((bounded_l1.x[0]).abs() < 1e-14);

        // Trap 5(b): min_{x >= 0} -0.5 x + 0.2 |x| MUST return DualInfeasible.
        let unbounded_l1 = solve_woodbury_admm_qp(
            &[0.0],
            None,
            0.0,
            &[-0.5],
            0.2,
            None,
            &[0.0],
            &[f64::INFINITY],
            None,
            None,
            None,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(unbounded_l1.status, OptimStatus::DualInfeasible);
        assert!(!unbounded_l1.converged);
    }

    #[test]
    fn matches_ipm_across_woodbury_and_dense_crossover_both_layouts() {
        let mut rng = SoRng::seed(202616);
        for &(n, k, m) in &[(12usize, 2usize, 2usize), (6, 3, 3)] {
            // (12, 2, 2): P = 4 <= N/2 = 6 -> LowRankWoodbury
            // (6, 3, 3): P = 6 > N/2 = 3 -> DenseChol
            let diag_q: Vec<f64> = (0..n).map(|i| 0.5 + 0.2 * (i as f64)).collect();
            let b_cm = Mat::from_fn(k, n, |_, _| 0.4 * rng.standard_normal());
            let b_rm_buf = mat_to_row_major(b_cm.as_ref());
            let b_rm = mat_ref_row_major(&b_rm_buf, k, n).unwrap();

            let c: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
            let x0: Vec<f64> = (0..n).map(|i| (i as f64) * 0.05).collect();
            let lb = vec![-0.2_f64; n];
            let ub = vec![0.8_f64; n];

            let mut a_cm = Mat::from_fn(m, n, |r, _| {
                if r == 0 {
                    1.0
                } else {
                    0.5 * rng.standard_normal()
                }
            });
            // Keep equality row 0 = sum(x) = 1.0, others inequality bands.
            for j in 0..n {
                a_cm[(0, j)] = 1.0;
            }
            let a_rm_buf = mat_to_row_major(a_cm.as_ref());
            let a_rm = mat_ref_row_major(&a_rm_buf, m, n).unwrap();

            let mut a_lo = vec![-0.5_f64; m];
            let mut a_hi = vec![0.5_f64; m];
            a_lo[0] = 1.0;
            a_hi[0] = 1.0;

            let pf: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (i as f64)).collect();
            let lam: Vec<f64> = pf.iter().map(|&p| 0.15 * p).collect();
            let cfg = AdmmQpConfig {
                tol: 1e-8,
                max_iter: 2000,
                l1_penalty_factors: Some(pf),
                ..AdmmQpConfig::default()
            };

            let res_cm = solve_woodbury_admm_qp(
                &diag_q,
                Some(b_cm.as_ref()),
                1.5,
                &c,
                0.15,
                Some(&x0),
                &lb,
                &ub,
                Some(a_cm.as_ref()),
                Some(&a_lo),
                Some(&a_hi),
                &cfg,
                None,
            )
            .unwrap();
            let res_rm = solve_woodbury_admm_qp(
                &diag_q,
                Some(b_rm),
                1.5,
                &c,
                0.15,
                Some(&x0),
                &lb,
                &ub,
                Some(a_rm),
                Some(&a_lo),
                Some(&a_hi),
                &cfg,
                None,
            )
            .unwrap();

            assert!(res_cm.converged, "n={n}, k={k}, m={m} did not converge");
            assert!(res_rm.converged);
            assert!(res_cm.max_constraint_violation <= 1e-7);

            for i in 0..n {
                assert!(
                    (res_cm.x[i] - res_rm.x[i]).abs() <= 1e-12,
                    "RowMajor vs ColMajor mismatch at {i}"
                );
            }

            let (x_ref, obj_ref) = ref_via_ipm(
                &diag_q,
                Some(b_cm.as_ref()),
                1.5,
                &c,
                &lam,
                &x0,
                &lb,
                &ub,
                Some(a_cm.as_ref()),
                Some(&a_lo),
                Some(&a_hi),
            );
            let rel_obj = (res_cm.objective - obj_ref).abs() / 1.0_f64.max(obj_ref.abs());
            assert!(rel_obj <= 1e-6, "rel obj gap {rel_obj:.3e}");
            for i in 0..n {
                assert!(
                    (res_cm.x[i] - x_ref[i]).abs() <= 1e-6,
                    "primal diff at {i}: admm={} ref={}",
                    res_cm.x[i],
                    x_ref[i]
                );
            }
        }
    }

    #[test]
    fn scaling_and_permutation_invariances() {
        let n = 6;
        let diag_q = [0.8, 1.2, 0.5, 2.0, 0.9, 1.5];
        let b = mat_from_row_major(
            &[
                0.5, -0.3, 0.2, 0.4, -0.1, 0.6, //
                -0.2, 0.7, -0.4, 0.1, 0.5, -0.3,
            ],
            2,
            n,
        )
        .unwrap();
        let c = [-0.4, 0.2, -0.7, 0.3, -0.1, 0.5];
        let x0 = [0.1, 0.2, 0.1, 0.2, 0.2, 0.2];
        let lb = [0.0; 6];
        let ub = [0.5; 6];
        let a = mat_from_row_major(
            &[
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, //
                1.0, -1.0, 0.5, 0.0, -0.5, 0.25,
            ],
            2,
            n,
        )
        .unwrap();
        let a_lo = [1.0, -0.1];
        let a_hi = [1.0, 0.2];
        let cfg = AdmmQpConfig {
            tol: 1e-8,
            max_iter: 2000,
            ..AdmmQpConfig::default()
        };

        let base = solve_woodbury_admm_qp(
            &diag_q,
            Some(b.as_ref()),
            1.2,
            &c,
            0.05,
            Some(&x0),
            &lb,
            &ub,
            Some(a.as_ref()),
            Some(&a_lo),
            Some(&a_hi),
            &cfg,
            None,
        )
        .unwrap();
        assert!(base.converged);

        // 1. Constraint row scaling by [1e-6, 1e6]
        let row_scales = [1e-6_f64, 1e6_f64];
        let a_scaled = Mat::from_fn(2, n, |r, j| a[(r, j)] * row_scales[r]);
        let a_lo_s = [a_lo[0] * row_scales[0], a_lo[1] * row_scales[1]];
        let a_hi_s = [a_hi[0] * row_scales[0], a_hi[1] * row_scales[1]];
        let res_rs = solve_woodbury_admm_qp(
            &diag_q,
            Some(b.as_ref()),
            1.2,
            &c,
            0.05,
            Some(&x0),
            &lb,
            &ub,
            Some(a_scaled.as_ref()),
            Some(&a_lo_s),
            Some(&a_hi_s),
            &cfg,
            None,
        )
        .unwrap();
        assert!(res_rs.converged);
        for i in 0..n {
            assert!((res_rs.x[i] - base.x[i]).abs() <= 1e-6);
        }

        // 2. Positive objective scaling by kappa in {1e-6, 1e6}
        for &kappa in &[1e-6_f64, 1e6_f64] {
            let dq_k: Vec<f64> = diag_q.iter().map(|&v| v * kappa).collect();
            let c_k: Vec<f64> = c.iter().map(|&v| v * kappa).collect();
            let res_k = solve_woodbury_admm_qp(
                &dq_k,
                Some(b.as_ref()),
                1.2 * kappa,
                &c_k,
                0.05 * kappa,
                Some(&x0),
                &lb,
                &ub,
                Some(a.as_ref()),
                Some(&a_lo),
                Some(&a_hi),
                &cfg,
                None,
            )
            .unwrap();
            assert!(res_k.converged, "kappa={kappa} failed to converge");
            for i in 0..n {
                assert!(
                    (res_k.x[i] - base.x[i]).abs() <= 1e-6,
                    "kappa={kappa} coord {i}: {} vs {}",
                    res_k.x[i],
                    base.x[i]
                );
            }
            let rel_obj = (res_k.objective - kappa * base.objective).abs()
                / (kappa * base.objective.abs()).max(1e-12);
            assert!(rel_obj <= 1e-5, "kappa={kappa} obj rel err {rel_obj:.3e}");
        }

        // 3. Coordinate permutation
        let perm = [3, 0, 5, 2, 1, 4];
        let dq_p: Vec<f64> = perm.iter().map(|&p| diag_q[p]).collect();
        let c_p: Vec<f64> = perm.iter().map(|&p| c[p]).collect();
        let x0_p: Vec<f64> = perm.iter().map(|&p| x0[p]).collect();
        let lb_p: Vec<f64> = perm.iter().map(|&p| lb[p]).collect();
        let ub_p: Vec<f64> = perm.iter().map(|&p| ub[p]).collect();
        let b_p = Mat::from_fn(2, n, |k, j| b[(k, perm[j])]);
        let a_p = Mat::from_fn(2, n, |r, j| a[(r, perm[j])]);
        let res_p = solve_woodbury_admm_qp(
            &dq_p,
            Some(b_p.as_ref()),
            1.2,
            &c_p,
            0.05,
            Some(&x0_p),
            &lb_p,
            &ub_p,
            Some(a_p.as_ref()),
            Some(&a_lo),
            Some(&a_hi),
            &cfg,
            None,
        )
        .unwrap();
        assert!(res_p.converged);
        for (j, &orig) in perm.iter().enumerate() {
            assert!((res_p.x[j] - base.x[orig]).abs() <= 1e-7);
        }
    }

    #[test]
    fn degenerate_regimes_infeasibility_and_warm_start_speedup() {
        let cfg = AdmmQpConfig {
            tol: 1e-7,
            max_iter: 2000,
            ..AdmmQpConfig::default()
        };

        // 1. d_Q == 0 with low-rank B and duplicate rank-deficient rows in A and B.
        let b_dup = mat_from_row_major(
            &[
                1.0, 0.5, -0.5, 0.25, //
                1.0, 0.5, -0.5, 0.25, // exact duplicate row
                0.0, 0.0, 0.0, 0.0, // exact zero row
            ],
            3,
            4,
        )
        .unwrap();
        let a_dup = mat_from_row_major(
            &[
                1.0, 1.0, 1.0, 1.0, //
                1.0, 1.0, 1.0, 1.0, // exact duplicate equality row
                0.0, 0.0, 0.0, 0.0, // benign zero row
                0.2, -0.3, 0.4, 0.1, // vacuous row
            ],
            4,
            4,
        )
        .unwrap();
        let res_dup = solve_woodbury_admm_qp(
            &[0.0; 4],
            Some(b_dup.as_ref()),
            1.0,
            &[-0.2, 0.1, -0.3, 0.05],
            0.02,
            None,
            &[0.0; 4],
            &[0.6; 4],
            Some(a_dup.as_ref()),
            Some(&[1.0, 1.0, -1.0, f64::NEG_INFINITY]),
            Some(&[1.0, 1.0, 1.0, f64::INFINITY]),
            &cfg,
            None,
        )
        .unwrap();
        assert!(res_dup.converged);
        assert!(res_dup.max_constraint_violation <= 1e-6);

        // 2. PrimalInfeasible: x in [0, 1]^2, x1 + x2 >= 2.5 (single-row Farkas)
        let a_inf = mat_from_row_major(&[1.0, 1.0], 1, 2).unwrap();
        let res_inf = solve_woodbury_admm_qp(
            &[1.0, 1.0],
            None,
            0.0,
            &[0.0, 0.0],
            0.0,
            None,
            &[0.0, 0.0],
            &[1.0, 1.0],
            Some(a_inf.as_ref()),
            Some(&[2.5]),
            None,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(res_inf.status, OptimStatus::PrimalInfeasible);
        assert_eq!(res_inf.iterations, 0);

        // 3. PrimalInfeasible: multi-row contradictory system (passes single-row precheck!)
        // x in [-10, 10]^2, x1 + x2 >= 2, -x1 - x2 >= 1 (i.e. x1 + x2 <= -1)
        let a_multi_inf = mat_from_row_major(&[1.0, 1.0, -1.0, -1.0], 2, 2).unwrap();
        let res_multi_inf = solve_woodbury_admm_qp(
            &[1.0, 1.0],
            None,
            0.0,
            &[0.1, -0.2],
            0.0,
            None,
            &[-10.0, -10.0],
            &[10.0, 10.0],
            Some(a_multi_inf.as_ref()),
            Some(&[2.0, 1.0]),
            None,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(res_multi_inf.status, OptimStatus::PrimalInfeasible);
        assert!(!res_multi_inf.converged);

        // 4. Zero row a_r = 0 with [1, 2] -> PrimalInfeasible in 0 iters
        let a_zero = mat_from_row_major(&[0.0, 0.0], 1, 2).unwrap();
        let res_z = solve_woodbury_admm_qp(
            &[1.0, 1.0],
            None,
            0.0,
            &[0.0, 0.0],
            0.0,
            None,
            &[0.0, 0.0],
            &[1.0, 1.0],
            Some(a_zero.as_ref()),
            Some(&[1.0]),
            Some(&[2.0]),
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(res_z.status, OptimStatus::PrimalInfeasible);
        assert_eq!(res_z.iterations, 0);

        // 5. DualInfeasible with linear equality: min_{x >= 0} -x1 - x2 s.t. x1 - x2 = 0
        let a_unb = mat_from_row_major(&[1.0, -1.0], 1, 2).unwrap();
        let res_unb = solve_woodbury_admm_qp(
            &[0.0, 0.0],
            None,
            0.0,
            &[-1.0, -1.0],
            0.1,
            None,
            &[0.0, 0.0],
            &[f64::INFINITY, f64::INFINITY],
            Some(a_unb.as_ref()),
            Some(&[0.0]),
            Some(&[0.0]),
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(res_unb.status, OptimStatus::DualInfeasible);
        assert!(!res_unb.converged);

        // 6. Coercive L1 with linear constraint MUST converge (NOT DualInfeasible):
        // min_{x in R^2} -0.5 x1 - 0.5 x2 + 1.0(|x1| + |x2|) s.t. x1 - x2 = 0 -> x* = (0, 0).
        let res_l1_coercive = solve_woodbury_admm_qp(
            &[0.0, 0.0],
            None,
            0.0,
            &[-0.5, -0.5],
            1.0,
            None,
            &[f64::NEG_INFINITY, f64::NEG_INFINITY],
            &[f64::INFINITY, f64::INFINITY],
            Some(a_unb.as_ref()),
            Some(&[0.0]),
            Some(&[0.0]),
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(res_l1_coercive.status, OptimStatus::Converged);
        assert!(res_l1_coercive.x[0].abs() < 1e-6 && res_l1_coercive.x[1].abs() < 1e-6);

        // 7. Warm-start speedup on a 10-step perturbed sequence (< 0.5x cold-start iterations).
        let n = 40;
        let k = 4;
        let mut rng = SoRng::seed(999);
        let diag_q: Vec<f64> = (0..n).map(|i| 0.02 + 0.005 * (i as f64)).collect();
        let b = Mat::from_fn(k, n, |_, _| 0.5 * rng.standard_normal());
        let a = Mat::from_fn(2, n, |r, j| {
            if r == 0 {
                1.0
            } else {
                (j as f64) / (n as f64) - 0.5
            }
        });
        let a_lo = [1.0, -0.05];
        let a_hi = [1.0, 0.05];
        let lb = vec![0.0_f64; n];
        let ub = vec![0.12_f64; n];
        let mut c: Vec<f64> = (0..n).map(|_| 0.4 * rng.standard_normal()).collect();

        let mut ws = AdmmWarmStart::default();
        let mut total_cold = 0usize;
        let mut total_warm = 0usize;
        for step in 0..10 {
            if step > 0 {
                for ci in &mut c {
                    *ci += 5e-4 * rng.standard_normal();
                }
            }
            let r_cold = solve_woodbury_admm_qp(
                &diag_q,
                Some(b.as_ref()),
                1.0,
                &c,
                0.01,
                None,
                &lb,
                &ub,
                Some(a.as_ref()),
                Some(&a_lo),
                Some(&a_hi),
                &cfg,
                None,
            )
            .unwrap();
            let r_warm = solve_woodbury_admm_qp(
                &diag_q,
                Some(b.as_ref()),
                1.0,
                &c,
                0.01,
                None,
                &lb,
                &ub,
                Some(a.as_ref()),
                Some(&a_lo),
                Some(&a_hi),
                &cfg,
                Some(&mut ws),
            )
            .unwrap();
            assert!(r_cold.converged && r_warm.converged);
            if step > 0 {
                total_cold += r_cold.iterations;
                total_warm += r_warm.iterations;
            }
        }
        assert!(
            total_warm * 2 < total_cold,
            "expected warm-start iters ({total_warm}) < 0.5 * cold-start ({total_cold})"
        );

        // Re-solving identical problem with warm start converges in 0 iterations.
        let r_zero = solve_woodbury_admm_qp(
            &diag_q,
            Some(b.as_ref()),
            1.0,
            &c,
            0.01,
            None,
            &lb,
            &ub,
            Some(a.as_ref()),
            Some(&a_lo),
            Some(&a_hi),
            &cfg,
            Some(&mut ws),
        )
        .unwrap();
        assert!(r_zero.converged);
        assert_eq!(r_zero.iterations, 0);
    }

    #[test]
    fn rejects_invalid_inputs_with_canonical_errors() {
        let cfg = AdmmQpConfig::default();
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[],
                None,
                0.0,
                &[],
                0.0,
                None,
                &[],
                &[],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[-1.0],
                None,
                0.0,
                &[0.0],
                0.0,
                None,
                &[0.0],
                &[1.0],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[1.0],
                None,
                -0.1,
                &[0.0],
                0.0,
                None,
                &[0.0],
                &[1.0],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[1.0],
                None,
                0.0,
                &[0.0],
                -0.1,
                None,
                &[0.0],
                &[1.0],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[1.0],
                None,
                0.0,
                &[0.0],
                0.0,
                None,
                &[2.0],
                &[1.0],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[f64::NAN],
                None,
                0.0,
                &[0.0],
                0.0,
                None,
                &[0.0],
                &[1.0],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[1.0],
                None,
                0.0,
                &[0.0],
                0.0,
                None,
                &[f64::NAN],
                &[1.0],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[1.0],
                None,
                0.0,
                &[0.0],
                0.0,
                None,
                &[0.0],
                &[1.0],
                None,
                Some(&[0.0]),
                None,
                &cfg,
                None
            ),
            Err(SoError::InvalidInput(_))
        ));
        let empty_b = mat_ref_col_major(&[], 0, 2).unwrap();
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[1.0],
                Some(empty_b),
                1.0,
                &[0.0],
                0.0,
                None,
                &[0.0],
                &[1.0],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn phase_c_regressions_subnormal_farkas_and_overflow_guards() {
        let cfg = AdmmQpConfig::default();

        // S1: Subnormal curvature in separable fast-path must clamp to active ub = 1.0 (not 0.0).
        let res_sub = solve_woodbury_admm_qp(
            &[1e-310],
            None,
            0.0,
            &[-10.0],
            1.0,
            None,
            &[0.0],
            &[1.0],
            None,
            None,
            None,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(res_sub.status, OptimStatus::Converged);
        assert!((res_sub.x[0] - 1.0).abs() <= 1e-15);
        assert!((res_sub.objective - (-9.0)).abs() <= 1e-12);

        // S1 unbounded variant: must return NumericalInstability, never silent 0.0.
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[1e-310],
                None,
                0.0,
                &[-10.0],
                1.0,
                None,
                &[0.0],
                &[f64::INFINITY],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::NumericalInstability(_))
        ));

        // S2: Large-norm ill-conditioned FEASIBLE QP must NEVER false-positive PrimalInfeasible.
        let a_ill = mat_from_row_major(&[1.0, 1.0, 1.0 + 1e-8, 1.0], 2, 2).unwrap();
        let res_ill = solve_woodbury_admm_qp(
            &[1.0, 1.0],
            None,
            0.0,
            &[0.0, 0.0],
            0.0,
            None,
            &[0.0, 0.0],
            &[1e9, 1e9],
            Some(a_ill.as_ref()),
            Some(&[1e9, 1e9 + 5.0]),
            Some(&[1e9, 1e9 + 5.0]),
            &cfg,
            None,
        )
        .unwrap();
        assert_ne!(res_ill.status, OptimStatus::PrimalInfeasible);

        // S2 companion: 1e8-offset genuinely infeasible multi-row QP (gap 200 > tol * 2e8 = 20)
        // MUST still certify PrimalInfeasible.
        let a_off_inf = mat_from_row_major(&[1.0, 1.0, -1.0, -1.0], 2, 2).unwrap();
        let res_off_inf = solve_woodbury_admm_qp(
            &[1.0, 1.0],
            None,
            0.0,
            &[0.0, 0.0],
            0.0,
            None,
            &[-1e9, -1e9],
            &[1e9, 1e9],
            Some(a_off_inf.as_ref()),
            Some(&[2e8 + 200.0, -2e8]),
            None,
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(res_off_inf.status, OptimStatus::PrimalInfeasible);

        // S4(1): Incompatible extreme-scale finite warm start falls back to cold start and converges.
        let b_tiny = mat_from_row_major(&[1e-30, 1e-30], 1, 2).unwrap();
        let mut ws_huge = AdmmWarmStart {
            x: vec![1e280, 1e280],
            z_box: vec![1e280, 1e280],
            z_lin: vec![],
            y_box: vec![0.0, 0.0],
            y_lin: vec![],
        };
        let res_ws = solve_woodbury_admm_qp(
            &[1e-60, 1e-60],
            Some(b_tiny.as_ref()),
            1.0,
            &[-1e-60, -1e-60],
            0.0,
            None,
            &[0.0, 0.0],
            &[1.0, 1.0],
            None,
            None,
            None,
            &cfg,
            Some(&mut ws_huge),
        )
        .unwrap();
        assert!(res_ws.converged);

        // S4(2): Objective overflow on finite inputs returns NumericalInstability (not NonFiniteInput).
        assert!(matches!(
            solve_woodbury_admm_qp(
                &[0.0],
                None,
                0.0,
                &[1e200],
                0.0,
                None,
                &[1e200],
                &[1e200],
                None,
                None,
                None,
                &cfg,
                None
            ),
            Err(SoError::NumericalInstability(_))
        ));
    }
}
