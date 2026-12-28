//! TMB-grade Sparse Marginal Laplace approximation over partitioned parameters
//! $x = (\theta, u) \in \mathbb{R}^{d_\theta + d_u}$ (`ADR-008` §3).
//!
//! Computes the Laplace marginal log-likelihood
//! $$\tilde{\ell}_{\text{LA}}(\theta) = \ell(\theta, \hat{u}(\theta)) + \frac{d_u}{2}\ln(2\pi) - \frac{1}{2}\ln\det H_{uu}(\theta, \hat{u}(\theta)),$$
//!
//! where $\hat{u}(\theta) = \arg\max_u \ell(\theta, u)$ and $H_{uu} = -\nabla^2_{uu}\ell$,
//! using:
//! 1. Two-pass reverse-marked Hessian sparsity detection (`so_autodiff::CompiledGraph::hessian_sparsity_subspace`)
//!    and Powell–Toint direct symmetric star coloring ($C \ll d_u$ sweeps),
//! 2. Reusable 3-phase sparse Cholesky (`so_linalg::SymbolicSparseCholesky` /
//!    `SparseCholesky`) with safeguarded Sparse-Newton + Levenberg–Marquardt damping,
//! 3. Exact $O(C \cdot |G|)$ implicit outer gradient $\nabla_\theta \tilde{\ell}_{\text{LA}}(\theta)$
//!    via Takahashi selected inversion (`SparseSelInv`), $C$ colored `Dual2` third-directional
//!    sweeps, 1 sparse adjoint solve, and 1 cross-HVP, and
//! 4. Outer L-BFGS maximization (`so_optim::minimize_lbfgs`) with outer Hessian
//!    $H^{\text{LA}}_{\theta\theta}$, covariance $V_{\theta\theta} = (H^{\text{LA}}_{\theta\theta})^{-1}$,
//!    and marginal latent variances $\operatorname{diag}(H_{uu}^{-1} + J_{u\theta} V_{\theta\theta} J_{u\theta}^\top)$.

use std::cell::RefCell;

use serde::{Deserialize, Serialize};
use so_autodiff::{
    CompiledGraph, EvalWorkspace, SymmetricStarColoring, ThirdDirWorkspace,
    powell_toint_star_coloring,
};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::{
    EquilibratedCholesky, Mat, SparseCholesky, SparseSelInv, SymbolicSparseCholesky, Workspace,
    dot, inf_norm, mat_mul, mat_to_row_major, symmetrize,
};
use so_optim::{DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs};

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

/// Configuration for TMB-grade Sparse Marginal Laplace evaluation and outer optimization
/// ([`eval_marginal_laplace`], [`fit_marginal_laplace`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseLaplaceConfig {
    /// Maximum safeguarded Sparse-Newton iterations for the inner mode solve $\hat{u}(\theta)$ (default `50`).
    pub inner_max_iter: usize,
    /// Inner latent gradient infinity-norm convergence tolerance $\|r_u\|_\infty$ (default `1e-10`).
    pub inner_grad_tol: f64,
    /// Maximum outer L-BFGS iterations over $\theta$ (default `200`).
    pub outer_max_iter: usize,
    /// Outer marginal gradient infinity-norm convergence tolerance (default `1e-6`).
    pub outer_grad_tol: f64,
    /// Optional initial outer parameter vector $\theta_0$ (defaults to zeros).
    pub init_theta: Option<Vec<f64>>,
    /// Optional initial latent vector $u_0$ (defaults to zeros).
    pub init_u: Option<Vec<f64>>,
    /// Whether to compute the outer Hessian $H^{\text{LA}}_{\theta\theta}$, covariance
    /// $V_{\theta\theta}$, and marginal latent variances at $\hat{\theta}$ (default `true`).
    pub compute_outer_hessian: bool,
    /// Relative central finite-difference step for $H^{\text{LA}}_{\theta\theta}$ from exact
    /// $\nabla_\theta \tilde{\ell}_{\text{LA}}(\theta)$ (default `1e-5`).
    pub fd_step: f64,
    /// Maximum Levenberg–Marquardt diagonal damping $\mu$ before refusing an indefinite inner
    /// Hessian with [`SoError::SingularMatrix`] (default `1e12`).
    pub max_lm_damping: f64,
}

impl Default for SparseLaplaceConfig {
    fn default() -> Self {
        Self {
            inner_max_iter: 50,
            inner_grad_tol: 1e-10,
            outer_max_iter: 200,
            outer_grad_tol: 1e-6,
            init_theta: None,
            init_u: None,
            compute_outer_hessian: true,
            fd_step: 1e-5,
            max_lm_damping: 1e12,
        }
    }
}

impl SparseLaplaceConfig {
    fn validate(&self, d_theta: usize, d_u: usize) -> SoResult<()> {
        if self.inner_max_iter == 0 || self.outer_max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SparseLaplaceConfig requires inner_max_iter >= 1 and outer_max_iter >= 1"
                    .to_owned(),
            ));
        }
        validate_positive("inner_grad_tol", self.inner_grad_tol)?;
        validate_positive("outer_grad_tol", self.outer_grad_tol)?;
        validate_positive("fd_step", self.fd_step)?;
        validate_positive("max_lm_damping", self.max_lm_damping)?;
        if let Some(ref th) = self.init_theta {
            if th.len() != d_theta {
                return Err(SoError::DimensionMismatch {
                    context: "SparseLaplaceConfig::init_theta".to_owned(),
                    expected: d_theta,
                    actual: th.len(),
                });
            }
            validate_finite_slice("init_theta", th)?;
        }
        if let Some(ref u) = self.init_u {
            if u.len() != d_u {
                return Err(SoError::DimensionMismatch {
                    context: "SparseLaplaceConfig::init_u".to_owned(),
                    expected: d_u,
                    actual: u.len(),
                });
            }
            validate_finite_slice("init_u", u)?;
        }
        Ok(())
    }
}

/// Result of evaluating the Laplace marginal log-likelihood and exact implicit outer gradient
/// at a single fixed $\theta$ via [`eval_marginal_laplace`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseLaplaceEval {
    /// Outer parameter vector $\theta$ at which the marginal was evaluated.
    pub theta: Vec<f64>,
    /// Conditional latent mode $\hat{u}(\theta) = \arg\max_u \ell(\theta, u)$.
    pub u_hat: Vec<f64>,
    /// Joint log-density at the conditional mode $\ell(\theta, \hat{u})$.
    pub joint_logp: f64,
    /// Log-determinant $\ln\det H_{uu}(\theta, \hat{u})$ of the sparse latent precision.
    pub log_det_h_uu: f64,
    /// Marginal Laplace log-likelihood $\tilde{\ell}_{\text{LA}}(\theta)$.
    pub marginal_logp: f64,
    /// Exact implicit outer gradient $\nabla_\theta \tilde{\ell}_{\text{LA}}(\theta)$.
    pub grad_theta: Vec<f64>,
    /// Final inner latent gradient infinity norm $\|r_u\|_\infty$.
    pub inner_grad_inf_norm: f64,
    /// Number of inner Sparse-Newton iterations executed.
    pub inner_iterations: usize,
    /// Powell–Toint star-coloring chromatic number $C$.
    pub n_colors: usize,
    /// Number of stored lower-triangle entries in $H_{uu}$.
    pub nnz_h_uu_lower: usize,
}

/// Fitted Sparse Marginal Laplace result returned by [`fit_marginal_laplace`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseLaplaceResult {
    /// Maximized outer parameters $\hat{\theta} = \arg\max_\theta \tilde{\ell}_{\text{LA}}(\theta)$.
    pub theta_hat: Vec<f64>,
    /// Conditional latent mode $\hat{u}(\hat{\theta})$.
    pub u_hat: Vec<f64>,
    /// Joint log-density at the optimum $\ell(\hat{\theta}, \hat{u}(\hat{\theta}))$.
    pub joint_logp: f64,
    /// Log-determinant $\ln\det H_{uu}(\hat{\theta}, \hat{u}(\hat{\theta}))$.
    pub log_det_h_uu: f64,
    /// Maximized marginal Laplace log-likelihood $\tilde{\ell}_{\text{LA}}(\hat{\theta})$.
    pub marginal_logp: f64,
    /// Terminal exact outer gradient $\nabla_\theta \tilde{\ell}_{\text{LA}}(\hat{\theta})$.
    pub grad_theta: Vec<f64>,
    /// Outer negative Hessian $H^{\text{LA}}_{\theta\theta} = -\nabla^2_\theta \tilde{\ell}_{\text{LA}}(\hat{\theta})$
    /// in row-major order (`d_theta * d_theta`), when requested.
    pub outer_hessian_row_major: Option<Vec<f64>>,
    /// Outer parameter covariance $V_{\theta\theta} = (H^{\text{LA}}_{\theta\theta})^{-1}$
    /// in row-major order (`d_theta * d_theta`), when $H^{\text{LA}}_{\theta\theta}$ is SPD.
    pub theta_cov_row_major: Option<Vec<f64>>,
    /// Outer parameter standard errors $\sqrt{\operatorname{diag}(V_{\theta\theta})}$.
    pub theta_se: Option<Vec<f64>>,
    /// Conditional latent posterior variances $\operatorname{diag}(H_{uu}^{-1})$ from `SelInv`.
    pub u_conditional_var: Vec<f64>,
    /// Marginal latent posterior variances $\operatorname{diag}(H_{uu}^{-1} + J_{u\theta} V_{\theta\theta} J_{u\theta}^\top)$.
    pub u_marginal_var: Option<Vec<f64>>,
    /// Number of outer L-BFGS iterations executed.
    pub outer_iterations: usize,
    /// Whether outer L-BFGS converged within `outer_grad_tol`.
    pub outer_converged: bool,
    /// Powell–Toint star-coloring chromatic number $C$.
    pub n_colors: usize,
    /// Number of stored lower-triangle entries in $H_{uu}$.
    pub nnz_h_uu_lower: usize,
    /// Number of stored nonzeros in the sparse Cholesky factor $L$ of $H_{uu}$.
    pub nnz_chol_l: usize,
}

fn validate_partition(
    graph: &CompiledGraph,
    theta_indices: &[usize],
    latent_indices: &[usize],
    require_theta: bool,
) -> SoResult<()> {
    let n_params = graph.n_params();
    if latent_indices.is_empty() {
        return Err(SoError::InvalidInput(
            "sparse Laplace requires at least one latent parameter index".to_owned(),
        ));
    }
    if require_theta && theta_indices.is_empty() {
        return Err(SoError::InvalidInput(
            "fit_marginal_laplace requires at least one outer theta parameter index".to_owned(),
        ));
    }
    if theta_indices.len() + latent_indices.len() != n_params {
        return Err(SoError::InvalidInput(format!(
            "theta_indices ({}) + latent_indices ({}) must partition all {} graph parameters",
            theta_indices.len(),
            latent_indices.len(),
            n_params
        )));
    }
    let mut seen = vec![false; n_params];
    for &idx in theta_indices.iter().chain(latent_indices.iter()) {
        if idx >= n_params {
            return Err(SoError::InvalidInput(format!(
                "parameter index {idx} out of range (n_params={n_params})"
            )));
        }
        if seen[idx] {
            return Err(SoError::InvalidInput(format!(
                "duplicate or overlapping parameter index {idx} in (theta, latent) partition"
            )));
        }
        seen[idx] = true;
    }
    Ok(())
}

struct InnerSolveSummary {
    joint_logp: f64,
    log_det_h_uu: f64,
    inner_grad_inf_norm: f64,
    iterations: usize,
}

struct SparseLaplaceEngine<'a> {
    graph: &'a CompiledGraph,
    theta_indices: &'a [usize],
    latent_indices: &'a [usize],
    coloring: SymmetricStarColoring,
    symbolic: SymbolicSparseCholesky,
    diag_csc_pos: Vec<usize>,
    chol: Option<SparseCholesky>,
    selinv: SparseSelInv,
    selinv_valid: bool,
    factor_ws: Workspace,
    selinv_ws: Workspace,
    eval_ws: EvalWorkspace,
    third_ws: ThirdDirWorkspace,
    // Pre-allocated scratch buffers (zero heap allocation inside inner/outer loops)
    h_values: Vec<f64>,
    h_damped: Vec<f64>,
    x_buf: Vec<f64>,
    u_curr: Vec<f64>,
    u_try: Vec<f64>,
    u_warm: Vec<f64>,
    u_default: Vec<f64>,
    r_u: Vec<f64>,
    r_u_try: Vec<f64>,
    delta: Vec<f64>,
    solve_work: Vec<f64>,
    tangent1: Vec<f64>,
    tangent2: Vec<f64>,
    t_theta: Vec<f64>,
    g3_u: Vec<f64>,
    rhs_adj: Vec<f64>,
    v_adj: Vec<f64>,
}

impl<'a> SparseLaplaceEngine<'a> {
    fn new(
        graph: &'a CompiledGraph,
        theta_indices: &'a [usize],
        latent_indices: &'a [usize],
        u_init: Option<&[f64]>,
    ) -> SoResult<Self> {
        let d_theta = theta_indices.len();
        let d_u = latent_indices.len();
        let n_params = graph.n_params();

        let pattern = graph.hessian_sparsity_subspace(latent_indices)?;
        let coloring = powell_toint_star_coloring(&pattern)?;
        let symbolic = SymbolicSparseCholesky::analyze_lower_pattern(
            d_u,
            pattern.lower_col_ptr().to_vec(),
            pattern.lower_row_idx().to_vec(),
        )?;

        let diag_csc_pos: Vec<usize> = (0..d_u).map(|c| symbolic.lower_col_ptr()[c]).collect();
        let lower_nnz = symbolic.lower_nnz();
        let factor_bytes = symbolic.factor_workspace_bytes()?;
        let factor_ws =
            Workspace::with_capacity_bytes(factor_bytes).map_err(so_linalg::map_error)?;
        let selinv = SparseSelInv::from_symbolic(&symbolic)?;

        let u_default = match u_init {
            Some(u0) => {
                if u0.len() != d_u {
                    return Err(SoError::DimensionMismatch {
                        context: "SparseLaplaceEngine u_init".to_owned(),
                        expected: d_u,
                        actual: u0.len(),
                    });
                }
                validate_finite_slice("u_init", u0)?;
                u0.to_vec()
            }
            None => vec![0.0_f64; d_u],
        };

        Ok(Self {
            graph,
            theta_indices,
            latent_indices,
            coloring,
            symbolic,
            diag_csc_pos,
            chol: None,
            selinv,
            selinv_valid: false,
            factor_ws,
            selinv_ws: Workspace::new(),
            eval_ws: graph.new_workspace(),
            third_ws: graph.new_third_dir_workspace(),
            h_values: vec![0.0_f64; lower_nnz],
            h_damped: vec![0.0_f64; lower_nnz],
            x_buf: vec![0.0_f64; n_params],
            u_curr: u_default.clone(),
            u_try: vec![0.0_f64; d_u],
            u_warm: u_default.clone(),
            u_default,
            r_u: vec![0.0_f64; d_u],
            r_u_try: vec![0.0_f64; d_u],
            delta: vec![0.0_f64; d_u],
            solve_work: vec![0.0_f64; d_u],
            tangent1: vec![0.0_f64; n_params],
            tangent2: vec![0.0_f64; n_params],
            t_theta: vec![0.0_f64; d_theta],
            g3_u: vec![0.0_f64; d_u],
            rhs_adj: vec![0.0_f64; d_u],
            v_adj: vec![0.0_f64; d_u],
        })
    }

    fn write_x(&mut self, theta: &[f64], u: &[f64]) {
        for (&p, &v) in self.theta_indices.iter().zip(theta.iter()) {
            self.x_buf[p] = v;
        }
        for (&p, &v) in self.latent_indices.iter().zip(u.iter()) {
            self.x_buf[p] = v;
        }
    }

    fn factor_or_refactor(&mut self, use_damped: bool) -> SoResult<()> {
        self.selinv_valid = false;
        let vals = if use_damped {
            &self.h_damped
        } else {
            &self.h_values
        };
        if let Some(ref mut chol) = self.chol {
            chol.refactor_values_into(vals, &mut self.factor_ws)
        } else {
            let chol = SparseCholesky::factor_values_with_symbolic(
                &self.symbolic,
                vals,
                &mut self.factor_ws,
            )?;
            let selinv_bytes = chol.selinv_workspace_bytes()?;
            self.selinv_ws =
                Workspace::with_capacity_bytes(selinv_bytes).map_err(so_linalg::map_error)?;
            self.chol = Some(chol);
            Ok(())
        }
    }

    fn assemble_neg_hessian(&mut self) -> SoResult<()> {
        self.coloring.eval_lower_hessian_values_into(
            self.graph,
            &self.x_buf,
            self.latent_indices,
            true,
            &mut self.eval_ws,
            &mut self.tangent1,
            &mut self.h_values,
        )
    }

    fn solve_step_damped(&mut self, start_mu: f64, max_lm_damping: f64) -> SoResult<f64> {
        let mut mu = start_mu;
        while mu <= max_lm_damping {
            self.h_damped.copy_from_slice(&self.h_values);
            for &pos in &self.diag_csc_pos {
                self.h_damped[pos] += mu;
            }
            if self.factor_or_refactor(true).is_ok()
                && let Some(ref chol) = self.chol
                && chol
                    .solve_into(&self.r_u, &mut self.delta, &mut self.solve_work)
                    .is_ok()
            {
                let d_dir = dot(&self.r_u, &self.delta).unwrap_or(f64::NAN);
                if d_dir.is_finite() && d_dir > 0.0 && self.delta.iter().all(|v| v.is_finite()) {
                    return Ok(d_dir);
                }
            }
            mu *= 10.0;
        }
        Err(SoError::SingularMatrix(
            "sparse Laplace inner latent Hessian is indefinite or stationary at a non-maximum"
                .to_owned(),
        ))
    }

    fn line_search_armijo(
        &mut self,
        theta: &[f64],
        lp: f64,
        r_inf: f64,
        dir_deriv: f64,
    ) -> Option<(f64, f64)> {
        let d_u = self.latent_indices.len();
        let mut alpha = 1.0_f64;
        for _ in 0..40 {
            for i in 0..d_u {
                self.u_try[i] = self.u_curr[i] + alpha * self.delta[i];
            }
            for (&p, &v) in self.theta_indices.iter().zip(theta.iter()) {
                self.x_buf[p] = v;
            }
            for (&p, &v) in self.latent_indices.iter().zip(self.u_try.iter()) {
                self.x_buf[p] = v;
            }
            if let Ok((lp_try, g_try)) = self
                .graph
                .eval_value_and_grad(&self.x_buf, &mut self.eval_ws)
                && lp_try.is_finite()
                && g_try.iter().all(|v| v.is_finite())
            {
                for (i, &p) in self.latent_indices.iter().enumerate() {
                    self.r_u_try[i] = g_try[p];
                }
                let r_inf_try = inf_norm(&self.r_u_try);
                let armijo_ok = lp_try >= lp + 1e-4 * alpha * dir_deriv;
                let polish_ok =
                    r_inf <= 1e-8 && lp_try >= lp - 1e-13 * lp.abs().max(1.0) && r_inf_try < r_inf;
                if armijo_ok || polish_ok {
                    return Some((lp_try, r_inf_try));
                }
            }
            alpha *= 0.5;
        }
        None
    }

    /// Solve $\hat{u}(\theta) = \arg\max_u \ell(\theta, u)$ via safeguarded Sparse-Newton
    /// with Armijo backtracking, Levenberg–Marquardt diagonal damping, and 1 final polish step.
    ///
    /// Guarantees on `Ok(...)` that `self.chol` holds the valid **undamped** SPD Cholesky
    /// factorization of $H_{uu}(\theta, \hat{u})$ and `self.x_buf` holds $(\theta, \hat{u})$.
    fn solve_inner_mode(
        &mut self,
        theta: &[f64],
        start_from_warm: bool,
        config: &SparseLaplaceConfig,
    ) -> SoResult<InnerSolveSummary> {
        let d_u = self.latent_indices.len();
        if start_from_warm {
            self.u_curr.copy_from_slice(&self.u_warm);
        } else {
            self.u_curr.copy_from_slice(&self.u_default);
        }

        // Write x_buf and evaluate initial (lp, r_u).
        for (&p, &v) in self.theta_indices.iter().zip(theta.iter()) {
            self.x_buf[p] = v;
        }
        for (&p, &v) in self.latent_indices.iter().zip(self.u_curr.iter()) {
            self.x_buf[p] = v;
        }
        let (mut lp, grad_init) = self
            .graph
            .eval_value_and_grad(&self.x_buf, &mut self.eval_ws)?;
        for (i, &p) in self.latent_indices.iter().enumerate() {
            self.r_u[i] = grad_init[p];
        }
        let mut r_inf = inf_norm(&self.r_u);

        let mut converged = false;
        let mut iterations = 0usize;

        for iter in 0..=config.inner_max_iter {
            iterations = iter;
            self.assemble_neg_hessian()?;
            let undamped_spd = self.factor_or_refactor(false).is_ok();

            if undamped_spd && r_inf <= config.inner_grad_tol {
                // 1 final Newton polish step when residual is non-zero.
                if r_inf > 0.0
                    && let Some(ref chol) = self.chol
                    && chol
                        .solve_into(&self.r_u, &mut self.delta, &mut self.solve_work)
                        .is_ok()
                    && self.delta.iter().all(|v| v.is_finite())
                {
                    for i in 0..d_u {
                        self.u_try[i] = self.u_curr[i] + self.delta[i];
                    }
                    for (&p, &v) in self.latent_indices.iter().zip(self.u_try.iter()) {
                        self.x_buf[p] = v;
                    }
                    if let Ok((lp_p, g_p)) = self
                        .graph
                        .eval_value_and_grad(&self.x_buf, &mut self.eval_ws)
                        && lp_p.is_finite()
                        && g_p.iter().all(|v| v.is_finite())
                    {
                        for (i, &p) in self.latent_indices.iter().enumerate() {
                            self.r_u_try[i] = g_p[p];
                        }
                        let r_inf_p = inf_norm(&self.r_u_try);
                        if r_inf_p <= r_inf && lp_p >= lp - 1e-13 * lp.abs().max(1.0) {
                            let saved_u = self.u_curr.clone();
                            let saved_r = self.r_u.clone();
                            let saved_lp = lp;
                            let saved_r_inf = r_inf;

                            self.u_curr.copy_from_slice(&self.u_try);
                            self.r_u.copy_from_slice(&self.r_u_try);
                            lp = lp_p;
                            r_inf = r_inf_p;
                            if self.assemble_neg_hessian().is_err()
                                || self.factor_or_refactor(false).is_err()
                            {
                                // Revert polish if it perturbed away from SPD.
                                self.u_curr.copy_from_slice(&saved_u);
                                self.r_u.copy_from_slice(&saved_r);
                                lp = saved_lp;
                                r_inf = saved_r_inf;
                                for (&p, &v) in self.latent_indices.iter().zip(self.u_curr.iter()) {
                                    self.x_buf[p] = v;
                                }
                                self.assemble_neg_hessian()?;
                                self.factor_or_refactor(false)?;
                            }
                        } else {
                            // Restore x_buf to u_curr.
                            for (&p, &v) in self.latent_indices.iter().zip(self.u_curr.iter()) {
                                self.x_buf[p] = v;
                            }
                        }
                    } else {
                        for (&p, &v) in self.latent_indices.iter().zip(self.u_curr.iter()) {
                            self.x_buf[p] = v;
                        }
                    }
                }
                converged = true;
                break;
            }

            if iter == config.inner_max_iter {
                break;
            }

            let max_diag = self
                .diag_csc_pos
                .iter()
                .map(|&pos| self.h_values[pos].abs())
                .fold(0.0_f64, f64::max);
            let base_mu = (1e-4 * max_diag).max(1e-4);

            let mut used_damped = false;
            let dir_deriv = if undamped_spd
                && let Some(ref chol) = self.chol
                && chol
                    .solve_into(&self.r_u, &mut self.delta, &mut self.solve_work)
                    .is_ok()
            {
                let d_dir = dot(&self.r_u, &self.delta).unwrap_or(f64::NAN);
                if d_dir.is_finite() && d_dir > 0.0 && self.delta.iter().all(|v| v.is_finite()) {
                    d_dir
                } else {
                    used_damped = true;
                    self.solve_step_damped(base_mu, config.max_lm_damping)?
                }
            } else {
                used_damped = true;
                self.solve_step_damped(base_mu, config.max_lm_damping)?
            };

            let accepted = match self.line_search_armijo(theta, lp, r_inf, dir_deriv) {
                Some(pair) => Some(pair),
                None if !used_damped => {
                    // Retry with Levenberg-Marquardt damping if undamped Newton overshot.
                    let d_dir_damp =
                        self.solve_step_damped((1e-3 * max_diag).max(1e-3), config.max_lm_damping)?;
                    self.line_search_armijo(theta, lp, r_inf, d_dir_damp)
                }
                None => None,
            };

            if let Some((lp_next, r_inf_next)) = accepted {
                self.u_curr.copy_from_slice(&self.u_try);
                self.r_u.copy_from_slice(&self.r_u_try);
                lp = lp_next;
                r_inf = r_inf_next;
                for (&p, &v) in self.latent_indices.iter().zip(self.u_curr.iter()) {
                    self.x_buf[p] = v;
                }
            } else {
                // Restore x_buf and fail explicitly.
                for (&p, &v) in self.latent_indices.iter().zip(self.u_curr.iter()) {
                    self.x_buf[p] = v;
                }
                return Err(SoError::ConvergenceFailure {
                    algorithm: "fit_marginal_laplace inner Sparse-Newton".to_owned(),
                    iterations: iter + 1,
                    detail: format!(
                        "inner line search failed to improve log-density (||r_u||_inf = {r_inf:.3e})"
                    ),
                });
            }
        }

        if !converged {
            // Re-run undamped factor check to distinguish indefinite Hessian from slow convergence.
            self.assemble_neg_hessian()?;
            if self.factor_or_refactor(false).is_err() {
                return Err(SoError::SingularMatrix(format!(
                    "inner latent Hessian is not positive definite after {} iterations (||r_u||_inf = {r_inf:.3e})",
                    config.inner_max_iter
                )));
            }
            return Err(SoError::ConvergenceFailure {
                algorithm: "fit_marginal_laplace inner Sparse-Newton".to_owned(),
                iterations: config.inner_max_iter,
                detail: format!(
                    "inner Sparse-Newton did not reach tol={:.3e} (||r_u||_inf = {r_inf:.3e})",
                    config.inner_grad_tol
                ),
            });
        }

        let chol = self.chol.as_ref().ok_or_else(|| {
            SoError::SingularMatrix("missing valid SparseCholesky after inner solve".to_owned())
        })?;
        let log_det_h_uu = chol.log_det()?;

        Ok(InnerSolveSummary {
            joint_logp: lp,
            log_det_h_uu,
            inner_grad_inf_norm: r_inf,
            iterations,
        })
    }

    /// Evaluate $\tilde{\ell}_{\text{LA}}(\theta)$ and exact $\nabla_\theta \tilde{\ell}_{\text{LA}}(\theta)$
    /// in $O(C \cdot |G|)$ sweeps via `SelInv` + `Dual2` + 1 adjoint solve + 1 cross-HVP.
    fn eval_marginal_and_grad(
        &mut self,
        theta: &[f64],
        config: &SparseLaplaceConfig,
        grad_theta_out: &mut [f64],
    ) -> SoResult<(InnerSolveSummary, f64)> {
        let d_theta = self.theta_indices.len();
        let d_u = self.latent_indices.len();
        if theta.len() != d_theta {
            return Err(SoError::DimensionMismatch {
                context: "SparseLaplaceEngine theta".to_owned(),
                expected: d_theta,
                actual: theta.len(),
            });
        }
        if grad_theta_out.len() != d_theta {
            return Err(SoError::DimensionMismatch {
                context: "SparseLaplaceEngine grad_theta_out".to_owned(),
                expected: d_theta,
                actual: grad_theta_out.len(),
            });
        }
        validate_finite_slice("theta", theta)?;

        // Warm-start from last accepted latent mode; if warm start fails, retry once from u_default.
        let inner = match self.solve_inner_mode(theta, true, config) {
            Ok(s) => s,
            Err(_) if self.u_warm != self.u_default => {
                self.solve_inner_mode(theta, false, config)?
            }
            Err(err) => return Err(err),
        };

        let marginal_logp =
            inner.joint_logp + (d_u as f64) * HALF_LN_2PI - 0.5 * inner.log_det_h_uu;
        if !marginal_logp.is_finite() {
            return Err(SoError::NumericalInstability(
                "non-finite marginal Laplace log-likelihood".to_owned(),
            ));
        }

        if d_theta == 0 {
            self.u_warm.copy_from_slice(&self.u_curr);
            return Ok((inner, marginal_logp));
        }

        // Update reusable Takahashi selected inverse (zero heap allocation from iter 0).
        {
            self.selinv_valid = false;
            let chol = self.chol.as_ref().ok_or_else(|| {
                SoError::SingularMatrix("missing valid SparseCholesky for SelInv".to_owned())
            })?;
            chol.selected_inverse_into(&mut self.selinv, &mut self.selinv_ws)?;
            self.selinv_valid = true;
        }

        // Accumulate [t_theta; g3_u] = -sum_{q=0}^{C-1} nabla^3 ell[., e^(q), w^(q)]
        // using ONLY C zero-allocation Dual2 sweeps!
        self.t_theta.fill(0.0);
        self.g3_u.fill(0.0);
        self.tangent1.fill(0.0);
        self.tangent2.fill(0.0);

        let n_colors = self.coloring.n_colors();
        for q in 0..n_colors {
            for &u in self.coloring.vertices_of_color(q) {
                self.tangent1[self.latent_indices[u]] = 1.0;
            }
            for entry in self.coloring.recoveries_of_color(q) {
                let z_ij = self.selinv.get(entry.row, entry.col).ok_or_else(|| {
                    SoError::NumericalInstability(format!(
                        "SelInv missing pattern entry ({}, {})",
                        entry.row, entry.col
                    ))
                })?;
                let w_contrib = if entry.row == entry.col {
                    0.5 * z_ij
                } else {
                    z_ij
                };
                self.tangent2[self.latent_indices[entry.read_row]] += w_contrib;
            }

            let out3 = self.graph.eval_third_dir(
                &self.x_buf,
                &self.tangent1,
                &self.tangent2,
                &mut self.third_ws,
            )?;
            for (k, &p) in self.theta_indices.iter().enumerate() {
                self.t_theta[k] -= out3.third_dir[p];
            }
            for (i, &p) in self.latent_indices.iter().enumerate() {
                self.g3_u[i] -= out3.third_dir[p];
            }

            // Clear only touched slots so next color sweep starts cleanly at zero.
            for &u in self.coloring.vertices_of_color(q) {
                self.tangent1[self.latent_indices[u]] = 0.0;
            }
            for entry in self.coloring.recoveries_of_color(q) {
                self.tangent2[self.latent_indices[entry.read_row]] = 0.0;
            }
        }

        // Single sparse adjoint solve: H_{uu} v = g^{(3)}_u - r_u.
        for i in 0..d_u {
            self.rhs_adj[i] = self.g3_u[i] - self.r_u[i];
        }
        {
            let chol = self.chol.as_ref().ok_or_else(|| {
                SoError::SingularMatrix("missing valid SparseCholesky for adjoint solve".to_owned())
            })?;
            chol.solve_into(&self.rhs_adj, &mut self.v_adj, &mut self.solve_work)?;
        }

        // Single cross-HVP: h_{\theta u} = (nabla^2_{\theta u} ell) v.
        for (i, &p) in self.latent_indices.iter().enumerate() {
            self.tangent1[p] = self.v_adj[i];
        }
        let hvp_res = self
            .graph
            .eval_hvp(&self.x_buf, &self.tangent1, &mut self.eval_ws);
        for &p in self.latent_indices {
            self.tangent1[p] = 0.0;
        }
        let (_, grad_full, hvp_full) = hvp_res?;

        for (k, &p) in self.theta_indices.iter().enumerate() {
            let g = grad_full[p] - self.t_theta[k] - hvp_full[p];
            if !g.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite marginal Laplace outer gradient at theta[{k}]"
                )));
            }
            grad_theta_out[k] = g;
        }

        // Commit warm-start only after complete finite evaluation.
        self.u_warm.copy_from_slice(&self.u_curr);

        Ok((inner, marginal_logp))
    }

    fn conditional_latent_variances(&self) -> SoResult<Vec<f64>> {
        if !self.selinv_valid {
            return Err(SoError::NumericalInstability(
                "missing valid SparseSelInv for conditional variance".to_owned(),
            ));
        }
        let d_u = self.latent_indices.len();
        let mut vars = Vec::with_capacity(d_u);
        for i in 0..d_u {
            let v = self.selinv.get(i, i).ok_or_else(|| {
                SoError::NumericalInstability(format!("SelInv missing diagonal ({i}, {i})"))
            })?;
            vars.push(v);
        }
        Ok(vars)
    }

    /// Compute $H^{\text{LA}}_{\theta\theta} = -\nabla^2_\theta \tilde{\ell}_{\text{LA}}(\hat{\theta})$
    /// via central finite differences of exact $\nabla_\theta \tilde{\ell}_{\text{LA}}(\theta)$,
    /// $V_{\theta\theta} = (H^{\text{LA}}_{\theta\theta})^{-1}$, and marginal latent variances
    /// $\operatorname{diag}(H_{uu}^{-1} + J_{u\theta} V_{\theta\theta} J_{u\theta}^\top)$.
    #[allow(
        clippy::type_complexity,
        reason = "internal helper returning outer Hessian, covariance, SEs, and marginal latent variances"
    )]
    fn compute_outer_uncertainty(
        &mut self,
        theta_hat: &[f64],
        u_hat: &[f64],
        u_cond_var: &[f64],
        config: &SparseLaplaceConfig,
    ) -> SoResult<(
        Vec<f64>,
        Option<Vec<f64>>,
        Option<Vec<f64>>,
        Option<Vec<f64>>,
    )> {
        let d_theta = self.theta_indices.len();
        let d_u = self.latent_indices.len();

        let mut h_theta = Mat::<f64>::zeros(d_theta, d_theta);
        let mut theta_p = theta_hat.to_vec();
        let mut g_plus = vec![0.0_f64; d_theta];
        let mut g_minus = vec![0.0_f64; d_theta];

        for k in 0..d_theta {
            let mut step = config.fd_step * theta_hat[k].abs().max(1.0);
            let mut ok = false;
            for _ in 0..5 {
                self.u_warm.copy_from_slice(u_hat);
                theta_p[k] = theta_hat[k] + step;
                let res_p = self.eval_marginal_and_grad(&theta_p, config, &mut g_plus);
                self.u_warm.copy_from_slice(u_hat);
                theta_p[k] = theta_hat[k] - step;
                let res_m = self.eval_marginal_and_grad(&theta_p, config, &mut g_minus);
                theta_p[k] = theta_hat[k];
                if res_p.is_ok() && res_m.is_ok() {
                    let inv_2h = 0.5 / step;
                    for i in 0..d_theta {
                        h_theta[(i, k)] = -(g_plus[i] - g_minus[i]) * inv_2h;
                    }
                    ok = true;
                    break;
                }
                step *= 0.5;
            }
            if !ok {
                return Err(SoError::NumericalInstability(format!(
                    "failed to evaluate outer Hessian finite difference along theta[{k}]"
                )));
            }
        }
        symmetrize(&mut h_theta)?;
        let outer_hessian_row_major = mat_to_row_major(h_theta.as_ref());

        // Restore exact Cholesky factor at (theta_hat, u_hat) before solving for J_{u theta}.
        self.write_x(theta_hat, u_hat);
        self.assemble_neg_hessian()?;
        self.factor_or_refactor(false)?;

        let Ok(eq_chol) =
            EquilibratedCholesky::factor_strict(h_theta.as_ref(), "fit_marginal_laplace outer")
        else {
            return Ok((outer_hessian_row_major, None, None, None));
        };
        let v_theta = eq_chol.inverse()?;
        let theta_cov_row_major = mat_to_row_major(v_theta.as_ref());
        let theta_se: Vec<f64> = (0..d_theta)
            .map(|k| v_theta[(k, k)].max(0.0).sqrt())
            .collect();

        // Compute J_{u theta} = H_{uu}^{-1} (nabla^2_{u theta} ell) via d_theta HVPs + sparse solves.
        let mut j_mat = Mat::<f64>::zeros(d_u, d_theta);
        self.tangent1.fill(0.0);
        for k in 0..d_theta {
            let p_k = self.theta_indices[k];
            self.tangent1[p_k] = 1.0;
            let hvp_res = self
                .graph
                .eval_hvp(&self.x_buf, &self.tangent1, &mut self.eval_ws);
            self.tangent1[p_k] = 0.0;
            let (_, _, hvp_col) = hvp_res?;
            for (i, &p_u) in self.latent_indices.iter().enumerate() {
                self.rhs_adj[i] = hvp_col[p_u];
            }
            let chol = self.chol.as_ref().ok_or_else(|| {
                SoError::SingularMatrix("missing valid SparseCholesky for J_{u theta}".to_owned())
            })?;
            chol.solve_into(&self.rhs_adj, &mut self.v_adj, &mut self.solve_work)?;
            for i in 0..d_u {
                j_mat[(i, k)] = self.v_adj[i];
            }
        }

        // M = J_{u theta} * V_{theta theta} via so-linalg GEMM; diag(J V J^T)_i = sum_k J_{ik} M_{ik}.
        let m_mat = mat_mul(j_mat.as_ref(), v_theta.as_ref())?;
        let mut u_marginal_var = Vec::with_capacity(d_u);
        for (i, &c_var) in u_cond_var.iter().enumerate() {
            let mut extra = 0.0_f64;
            for k in 0..d_theta {
                extra += j_mat[(i, k)] * m_mat[(i, k)];
            }
            u_marginal_var.push(c_var + extra.max(0.0));
        }

        Ok((
            outer_hessian_row_major,
            Some(theta_cov_row_major),
            Some(theta_se),
            Some(u_marginal_var),
        ))
    }
}

struct NegMarginalLaplaceObj<'a> {
    engine: RefCell<SparseLaplaceEngine<'a>>,
    config: &'a SparseLaplaceConfig,
    d_theta: usize,
}

impl ScalarObjective for NegMarginalLaplaceObj<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let mut grad = vec![0.0_f64; self.d_theta];
        self.value_and_grad(theta, &mut grad)
    }
}

impl DiffObjective for NegMarginalLaplaceObj<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let mut engine = self.engine.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("NegMarginalLaplaceObj borrow conflict".to_owned())
        })?;
        let (_, marginal_logp) = engine.eval_marginal_and_grad(theta, self.config, grad)?;
        for g in grad.iter_mut() {
            *g = -*g;
        }
        Ok(-marginal_logp)
    }
}

/// Evaluate the TMB Sparse Marginal Laplace objective $\tilde{\ell}_{\text{LA}}(\theta)$ and
/// exact implicit outer gradient $\nabla_\theta \tilde{\ell}_{\text{LA}}(\theta)$ at a single
/// outer parameter vector `theta`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] / [`SoError::DimensionMismatch`] / [`SoError::NonFiniteInput`]
/// on invalid partitions or inputs, [`SoError::SingularMatrix`] if the inner latent Hessian
/// $H_{uu}(\theta, \hat{u})$ is indefinite or singular, or [`SoError::ConvergenceFailure`] if
/// inner Sparse-Newton does not converge within `config.inner_max_iter`.
pub fn eval_marginal_laplace(
    graph: &CompiledGraph,
    theta_indices: &[usize],
    latent_indices: &[usize],
    theta: &[f64],
    u_init: Option<&[f64]>,
    config: &SparseLaplaceConfig,
) -> SoResult<SparseLaplaceEval> {
    validate_partition(graph, theta_indices, latent_indices, false)?;
    config.validate(theta_indices.len(), latent_indices.len())?;
    let u0 = u_init.or(config.init_u.as_deref());
    let mut engine = SparseLaplaceEngine::new(graph, theta_indices, latent_indices, u0)?;
    let mut grad_theta = vec![0.0_f64; theta_indices.len()];
    let (inner, marginal_logp) = engine.eval_marginal_and_grad(theta, config, &mut grad_theta)?;
    Ok(SparseLaplaceEval {
        theta: theta.to_vec(),
        u_hat: engine.u_curr,
        joint_logp: inner.joint_logp,
        log_det_h_uu: inner.log_det_h_uu,
        marginal_logp,
        grad_theta,
        inner_grad_inf_norm: inner.inner_grad_inf_norm,
        inner_iterations: inner.iterations,
        n_colors: engine.coloring.n_colors(),
        nnz_h_uu_lower: engine.symbolic.lower_nnz(),
    })
}

/// Fit TMB-grade Sparse Marginal Laplace by maximizing $\tilde{\ell}_{\text{LA}}(\theta)$
/// over `theta_indices` while integrating out `latent_indices` via sparse Laplace approximation.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] / [`SoError::DimensionMismatch`] / [`SoError::NonFiniteInput`]
/// on invalid configuration or partition, [`SoError::SingularMatrix`] if the inner latent Hessian
/// is indefinite or singular, [`SoError::ConvergenceFailure`] if inner Sparse-Newton fails to
/// converge, or [`SoError::NumericalInstability`] on non-finite objective or derivatives.
pub fn fit_marginal_laplace(
    graph: &CompiledGraph,
    theta_indices: &[usize],
    latent_indices: &[usize],
    config: &SparseLaplaceConfig,
) -> SoResult<SparseLaplaceResult> {
    validate_partition(graph, theta_indices, latent_indices, true)?;
    let d_theta = theta_indices.len();
    let d_u = latent_indices.len();
    config.validate(d_theta, d_u)?;

    let theta0 = config
        .init_theta
        .clone()
        .unwrap_or_else(|| vec![0.0_f64; d_theta]);
    let engine = SparseLaplaceEngine::new(
        graph,
        theta_indices,
        latent_indices,
        config.init_u.as_deref(),
    )?;

    let obj = NegMarginalLaplaceObj {
        engine: RefCell::new(engine),
        config,
        d_theta,
    };
    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: config.outer_max_iter,
            grad_tol: config.outer_grad_tol,
            f_tol: 1e-14,
            x_tol: 1e-14,
        },
        ..LbfgsConfig::default()
    };
    let opt = minimize_lbfgs(&obj, &theta0, &lbfgs_cfg)?;
    let theta_hat = opt.x;

    let mut engine = obj.engine.into_inner();
    let mut grad_theta = vec![0.0_f64; d_theta];
    let (inner, marginal_logp) =
        engine.eval_marginal_and_grad(&theta_hat, config, &mut grad_theta)?;

    // Fail loudly if outer L-BFGS did not converge; never emit non-stationary MLE or Wald SEs.
    let g_inf = inf_norm(&grad_theta);
    let outer_converged = g_inf <= config.outer_grad_tol;
    if !outer_converged {
        return Err(SoError::ConvergenceFailure {
            algorithm: "fit_marginal_laplace outer L-BFGS".to_owned(),
            iterations: opt.iterations,
            detail: format!(
                "outer optimization did not converge within outer_max_iter={} (status={:?}, ||grad_theta||_inf={g_inf:.3e} > tol={:.3e})",
                config.outer_max_iter, opt.status, config.outer_grad_tol
            ),
        });
    }

    let u_hat = engine.u_curr.clone();
    let u_conditional_var = engine.conditional_latent_variances()?;
    let nnz_chol_l = engine.chol.as_ref().map_or(0, SparseCholesky::nnz_l);
    let n_colors = engine.coloring.n_colors();
    let nnz_h_uu_lower = engine.symbolic.lower_nnz();

    let (outer_hessian_row_major, theta_cov_row_major, theta_se, u_marginal_var) =
        if config.compute_outer_hessian {
            let (h, v, se, u_mv) =
                engine.compute_outer_uncertainty(&theta_hat, &u_hat, &u_conditional_var, config)?;
            (Some(h), v, se, u_mv)
        } else {
            (None, None, None, None)
        };

    Ok(SparseLaplaceResult {
        theta_hat,
        u_hat,
        joint_logp: inner.joint_logp,
        log_det_h_uu: inner.log_det_h_uu,
        marginal_logp,
        grad_theta,
        outer_hessian_row_major,
        theta_cov_row_major,
        theta_se,
        u_conditional_var,
        u_marginal_var,
        outer_iterations: opt.iterations,
        outer_converged,
        n_colors,
        nnz_h_uu_lower,
        nnz_chol_l,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_autodiff::GraphBuilder;

    fn assert_close(got: f64, expected: f64, tol: f64, ctx: &str) {
        assert!(
            got.is_finite() && expected.is_finite(),
            "{ctx}: non-finite got={got}, expected={expected}"
        );
        let err = (got - expected).abs();
        let scale = expected.abs().max(1.0);
        assert!(
            err <= tol * scale,
            "{ctx}: got={got:.16e}, expected={expected:.16e}, err={err:.3e}, tol={:.3e}",
            tol * scale
        );
    }

    /// Build Fixture F2 (Poisson-Log + AR(1), d_theta=3, d_u=4) with optional latent permutation.
    fn build_fixture_f2(perm: &[usize; 4]) -> (CompiledGraph, Vec<usize>, Vec<usize>) {
        let x_obs = [1.0_f64, 0.5, 1.5, 0.8];
        let y_obs = [3.0_f64, 1.0, 5.0, 2.0];

        let mut gb = GraphBuilder::new();
        let beta0 = gb.param("beta0");
        let log_tau = gb.param("log_tau");
        let atanh_rho = gb.param("atanh_rho");
        let raw_u = gb.params("u", 4);

        // Map logical AR(1) index `t` to permuted parameter `raw_u[perm[t]]`.
        let u = [
            raw_u[perm[0]],
            raw_u[perm[1]],
            raw_u[perm[2]],
            raw_u[perm[3]],
        ];

        let tau = gb.exp(log_tau);
        let tau_sq = gb.square(tau);
        let rho = gb.tanh(atanh_rho);
        let rho_sq = gb.square(rho);
        let c1 = gb.constant(1.0);
        let one_minus_rho2 = gb.sub(c1, rho_sq);
        let ln_1_m_rho2 = gb.ln(one_minus_rho2);

        let c8 = gb.constant(8.0);
        let eight_log_tau = gb.mul(c8, log_tau);

        // Quadratic form: (1 - rho^2) u_0^2 + sum_{t=1}^3 (u_t - rho u_{t-1})^2
        let u0_sq = gb.square(u[0]);
        let mut q_terms = vec![gb.mul(one_minus_rho2, u0_sq)];
        for t in 1..4 {
            let r_prev = gb.mul(rho, u[t - 1]);
            let diff = gb.sub(u[t], r_prev);
            q_terms.push(gb.square(diff));
        }
        let q_sum = gb.sum(&q_terms);
        let tau2_q = gb.mul(tau_sq, q_sum);

        let c_half = gb.constant(0.5);
        let prior_inner = gb.add(eight_log_tau, ln_1_m_rho2);
        let prior_diff = gb.sub(prior_inner, tau2_q);
        let prior = gb.mul(c_half, prior_diff);

        // Poisson-log terms: sum_{i=0}^3 (y_i * (beta0 + x_i u_i) - exp(beta0 + x_i u_i))
        let mut lik_terms = Vec::with_capacity(4);
        for i in 0..4 {
            let xi = gb.constant(x_obs[i]);
            let yi = gb.constant(y_obs[i]);
            let xu = gb.mul(xi, u[i]);
            let eta = gb.add(beta0, xu);
            let y_eta = gb.mul(yi, eta);
            let exp_eta = gb.exp(eta);
            lik_terms.push(gb.sub(y_eta, exp_eta));
        }
        let lik = gb.sum(&lik_terms);
        let out = gb.add(prior, lik);
        let graph = gb.compile(out).unwrap();
        (graph, vec![0, 1, 2], vec![3, 4, 5, 6])
    }

    #[test]
    fn fixture_f2_exact_15_digit_and_latent_permutation_invariance_i4() {
        let theta = [0.4_f64, 0.25, 0.5];
        let expected_u_hat = [
            0.482_276_997_116_190_34_f64,
            0.277_641_755_632_540_82,
            0.715_383_748_876_068_81,
            0.346_184_965_520_176_4,
        ];
        let expected_log_det = 5.727_369_786_538_604_9_f64;
        let expected_tilde_ell = 2.698_411_938_812_176_0_f64;
        let expected_grad = [
            0.294_427_042_158_608_65_f64,
            1.437_044_091_076_674_6,
            -0.391_375_317_300_354_36,
        ];

        let cfg = SparseLaplaceConfig::default();

        // Identity permutation: exact 15-digit Fixture F2 verification (< 1e-11).
        let (graph_id, theta_idx, latent_idx) = build_fixture_f2(&[0, 1, 2, 3]);
        let eval_id =
            eval_marginal_laplace(&graph_id, &theta_idx, &latent_idx, &theta, None, &cfg).unwrap();
        assert_eq!(eval_id.n_colors, 3);
        for t in 0..4 {
            assert_close(
                eval_id.u_hat[t],
                expected_u_hat[t],
                1e-11,
                &format!("F2 u_hat[{t}]"),
            );
        }
        assert_close(
            eval_id.log_det_h_uu,
            expected_log_det,
            1e-11,
            "F2 log_det_H_uu",
        );
        assert_close(
            eval_id.marginal_logp,
            expected_tilde_ell,
            1e-11,
            "F2 tilde_ell_LA",
        );
        for k in 0..3 {
            assert_close(
                eval_id.grad_theta[k],
                expected_grad[k],
                1e-11,
                &format!("F2 grad_theta[{k}]"),
            );
        }

        // Invariance I4: Latent permutation u -> P u leaves log_det_H_uu, tilde_ell_LA,
        // and grad_theta_LA invariant to <= 1e-13!
        for perm in [[3, 0, 2, 1], [2, 3, 1, 0], [1, 3, 0, 2]] {
            let (graph_p, ti, li) = build_fixture_f2(&perm);
            let eval_p = eval_marginal_laplace(&graph_p, &ti, &li, &theta, None, &cfg).unwrap();
            assert_close(
                eval_p.log_det_h_uu,
                eval_id.log_det_h_uu,
                1e-13,
                "I4 log_det_H_uu",
            );
            assert_close(
                eval_p.marginal_logp,
                eval_id.marginal_logp,
                1e-13,
                "I4 tilde_ell_LA",
            );
            for k in 0..3 {
                assert_close(
                    eval_p.grad_theta[k],
                    eval_id.grad_theta[k],
                    1e-13,
                    &format!("I4 grad_theta[{k}]"),
                );
            }
            for t in 0..4 {
                assert_close(
                    eval_p.u_hat[perm[t]],
                    eval_id.u_hat[t],
                    1e-12,
                    &format!("I4 u_hat[{t}]"),
                );
            }
        }

        // Also test full outer fit_marginal_laplace on Fixture F2 (with weakly informative prior on theta
        // so the 4-observation AR(1) likelihood has a well-defined finite interior maximum).
        let (graph_opt, ti, li) = {
            let x_obs = [1.0_f64, 0.5, 1.5, 0.8];
            let y_obs = [3.0_f64, 1.0, 5.0, 2.0];
            let mut gb = GraphBuilder::new();
            let beta0 = gb.param("beta0");
            let log_tau = gb.param("log_tau");
            let atanh_rho = gb.param("atanh_rho");
            let u = gb.params("u", 4);
            let tau = gb.exp(log_tau);
            let tau_sq = gb.square(tau);
            let rho = gb.tanh(atanh_rho);
            let rho_sq = gb.square(rho);
            let c1 = gb.constant(1.0);
            let one_m_r2 = gb.sub(c1, rho_sq);
            let ln_1_m_r2 = gb.ln(one_m_r2);
            let c8 = gb.constant(8.0);
            let eight_lt = gb.mul(c8, log_tau);
            let u0_sq = gb.square(u[0]);
            let mut q_terms = vec![gb.mul(one_m_r2, u0_sq)];
            for t in 1..4 {
                let r_prev = gb.mul(rho, u[t - 1]);
                let d = gb.sub(u[t], r_prev);
                q_terms.push(gb.square(d));
            }
            let q_sum = gb.sum(&q_terms);
            let t2_q = gb.mul(tau_sq, q_sum);
            let p_in = gb.add(eight_lt, ln_1_m_r2);
            let p_d = gb.sub(p_in, t2_q);
            let c_half = gb.constant(0.5);
            let prior_u = gb.mul(c_half, p_d);
            // N(0, 2^2) prior on theta
            let b_sq = gb.square(beta0);
            let lt_sq = gb.square(log_tau);
            let ar_sq = gb.square(atanh_rho);
            let sum_th = gb.sum(&[b_sq, lt_sq, ar_sq]);
            let c_neg = gb.constant(-0.125);
            let prior_th = gb.mul(c_neg, sum_th);
            let mut lik_terms = Vec::with_capacity(4);
            for i in 0..4 {
                let xi = gb.constant(x_obs[i]);
                let yi = gb.constant(y_obs[i]);
                let xu = gb.mul(xi, u[i]);
                let eta = gb.add(beta0, xu);
                let y_eta = gb.mul(yi, eta);
                let exp_eta = gb.exp(eta);
                lik_terms.push(gb.sub(y_eta, exp_eta));
            }
            let lik = gb.sum(&lik_terms);
            let out = gb.sum(&[prior_u, prior_th, lik]);
            (gb.compile(out).unwrap(), vec![0, 1, 2], vec![3, 4, 5, 6])
        };
        let fit = fit_marginal_laplace(&graph_opt, &ti, &li, &cfg).unwrap();
        assert!(fit.outer_converged);
        assert!(inf_norm(&fit.grad_theta) <= 1e-6);
        assert!(fit.theta_se.is_some());
        let u_mv = fit.u_marginal_var.as_ref().unwrap();
        for i in 0..4 {
            assert!(
                u_mv[i] >= fit.u_conditional_var[i],
                "marginal variance must be >= conditional variance"
            );
        }
    }

    /// Build a Poisson `(1 + x | g)` random-effects GLMM under either Centered (CP)
    /// or Non-Centered (NCP) parameterization for Invariance I2.
    fn build_poisson_glmm(non_centered: bool) -> (CompiledGraph, Vec<usize>, Vec<usize>) {
        // 6 groups, 4 obs per group (24 obs total), random intercept + random slope (q = 2).
        let n_groups = 6usize;
        let x_obs: Vec<f64> = (0..24)
            .map(|i| -1.2 + 0.11 * (i as f64) + 0.3 * ((i % 4) as f64 - 1.5))
            .collect();
        let y_obs: Vec<f64> = [
            2.0, 4.0, 5.0, 7.0, 1.0, 2.0, 3.0, 6.0, 3.0, 5.0, 8.0, 11.0, 2.0, 3.0, 4.0, 5.0, 4.0,
            6.0, 9.0, 13.0, 1.0, 3.0, 5.0, 7.0,
        ]
        .to_vec();

        let mut gb = GraphBuilder::new();
        // theta = [beta0, beta1, log_tau0, log_tau1]
        let beta0 = gb.param("beta0");
        let beta1 = gb.param("beta1");
        let log_tau0 = gb.param("log_tau0");
        let log_tau1 = gb.param("log_tau1");
        let tau0 = gb.exp(log_tau0);
        let tau1 = gb.exp(log_tau1);

        // Latent variables: 2 per group (12 total).
        let lat = gb.params("u", 2 * n_groups);
        let c_neg_half = gb.constant(-0.5);
        let c_neg_half_ln_2pi = gb.constant(-HALF_LN_2PI);

        // Weakly informative Gaussian prior on theta so optimum is well-posed.
        let b0_sq = gb.square(beta0);
        let b1_sq = gb.square(beta1);
        let lt0_sq = gb.square(log_tau0);
        let lt1_sq = gb.square(log_tau1);
        let sum_th_sq = gb.sum(&[b0_sq, b1_sq, lt0_sq, lt1_sq]);
        let c_prior = gb.constant(-0.05);
        let mut terms = vec![gb.mul(c_prior, sum_th_sq)];

        let mut u_int = Vec::with_capacity(n_groups);
        let mut u_slp = Vec::with_capacity(n_groups);
        for g in 0..n_groups {
            let z0 = lat[2 * g];
            let z1 = lat[2 * g + 1];
            if non_centered {
                // z ~ N(0, 1), u_0 = tau0 * z0, u_1 = tau1 * z1
                let z0_sq = gb.square(z0);
                let z1_sq = gb.square(z1);
                let q0 = gb.mul(c_neg_half, z0_sq);
                let q1 = gb.mul(c_neg_half, z1_sq);
                let p0 = gb.add(c_neg_half_ln_2pi, q0);
                let p1 = gb.add(c_neg_half_ln_2pi, q1);
                terms.push(p0);
                terms.push(p1);
                u_int.push(gb.mul(tau0, z0));
                u_slp.push(gb.mul(tau1, z1));
            } else {
                // u_0 ~ N(0, tau0^2), u_1 ~ N(0, tau1^2)
                let s0 = gb.div(z0, tau0);
                let s1 = gb.div(z1, tau1);
                let s0_sq = gb.square(s0);
                let s1_sq = gb.square(s1);
                let neg_lt0 = gb.neg(log_tau0);
                let neg_lt1 = gb.neg(log_tau1);
                let q0 = gb.mul(c_neg_half, s0_sq);
                let q1 = gb.mul(c_neg_half, s1_sq);
                let p0 = gb.sum(&[c_neg_half_ln_2pi, neg_lt0, q0]);
                let p1 = gb.sum(&[c_neg_half_ln_2pi, neg_lt1, q1]);
                terms.push(p0);
                terms.push(p1);
                u_int.push(z0);
                u_slp.push(z1);
            }
        }

        for i in 0..24 {
            let g = i / 4;
            let xi = gb.constant(x_obs[i]);
            let yi = gb.constant(y_obs[i]);
            let b1_x = gb.mul(beta1, xi);
            let u1_x = gb.mul(u_slp[g], xi);
            let eta = gb.sum(&[beta0, b1_x, u_int[g], u1_x]);
            let y_eta = gb.mul(yi, eta);
            let exp_eta = gb.exp(eta);
            terms.push(gb.sub(y_eta, exp_eta));
        }

        let out = gb.sum(&terms);
        let graph = gb.compile(out).unwrap();
        let theta_idx = vec![0, 1, 2, 3];
        let latent_idx: Vec<usize> = (4..(4 + 2 * n_groups)).collect();
        (graph, theta_idx, latent_idx)
    }

    #[test]
    fn ncp_equals_cp_marginal_laplace_identity_i2_and_tiny_tau_nonsingularity() {
        let (g_ncp, ti_ncp, li_ncp) = build_poisson_glmm(true);
        let (g_cp, ti_cp, li_cp) = build_poisson_glmm(false);

        let cfg = SparseLaplaceConfig {
            outer_grad_tol: 1e-8,
            ..SparseLaplaceConfig::default()
        };

        // 1. Pointwise marginal equality at a shared interior theta (0-ULP / machine precision!).
        let theta_probe = [0.8, 0.4, -0.5, -0.9];
        let ev_ncp =
            eval_marginal_laplace(&g_ncp, &ti_ncp, &li_ncp, &theta_probe, None, &cfg).unwrap();
        let ev_cp = eval_marginal_laplace(&g_cp, &ti_cp, &li_cp, &theta_probe, None, &cfg).unwrap();
        assert_eq!(ev_ncp.n_colors, 2);
        assert_eq!(ev_cp.n_colors, 2);
        assert_close(
            ev_ncp.marginal_logp,
            ev_cp.marginal_logp,
            1e-12,
            "I2 pointwise tilde_ell",
        );
        for k in 0..4 {
            assert_close(
                ev_ncp.grad_theta[k],
                ev_cp.grad_theta[k],
                1e-11,
                &format!("I2 pointwise grad[{k}]"),
            );
        }

        // 2. Full outer optimization parity: NCP == CP to <= 1e-9!
        let fit_ncp = fit_marginal_laplace(&g_ncp, &ti_ncp, &li_ncp, &cfg).unwrap();
        let fit_cp = fit_marginal_laplace(&g_cp, &ti_cp, &li_cp, &cfg).unwrap();
        assert!(fit_ncp.outer_converged && fit_cp.outer_converged);
        assert_close(
            fit_ncp.marginal_logp,
            fit_cp.marginal_logp,
            1e-9,
            "I2 maximized tilde_ell",
        );
        for k in 0..4 {
            assert_close(
                fit_ncp.theta_hat[k],
                fit_cp.theta_hat[k],
                1e-7,
                &format!("I2 theta_hat[{k}]"),
            );
        }

        // 3. Nonsingularity of NCP at boundary tau = 1e-15 (log_tau = ln(1e-15) ~ -34.5388)!
        let tiny_log_tau = (1e-15_f64).ln();
        let theta_tiny = [0.8, 0.4, tiny_log_tau, tiny_log_tau];
        let ev_tiny =
            eval_marginal_laplace(&g_ncp, &ti_ncp, &li_ncp, &theta_tiny, None, &cfg).unwrap();
        assert!(ev_tiny.marginal_logp.is_finite());
        assert!(ev_tiny.log_det_h_uu.is_finite());
        assert!(ev_tiny.grad_theta.iter().all(|g| g.is_finite()));

        // 4. Logistic `(1 + x | g)` mixed model: NCP == CP marginal identity to <= 1e-9!
        let build_logistic_glmm = |non_centered: bool| -> (CompiledGraph, Vec<usize>, Vec<usize>) {
            let n_groups = 6usize;
            let x_obs: Vec<f64> = (0..24)
                .map(|i| -1.2 + 0.11 * (i as f64) + 0.3 * ((i % 4) as f64 - 1.5))
                .collect();
            let y_obs: Vec<f64> = [
                0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
                1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0,
            ]
            .to_vec();
            let mut gb = GraphBuilder::new();
            let beta0 = gb.param("beta0");
            let beta1 = gb.param("beta1");
            let log_tau0 = gb.param("log_tau0");
            let log_tau1 = gb.param("log_tau1");
            let tau0 = gb.exp(log_tau0);
            let tau1 = gb.exp(log_tau1);
            let lat = gb.params("u", 2 * n_groups);
            let c_neg_half = gb.constant(-0.5);
            let c_neg_half_ln_2pi = gb.constant(-HALF_LN_2PI);
            let b0_sq = gb.square(beta0);
            let b1_sq = gb.square(beta1);
            let lt0_sq = gb.square(log_tau0);
            let lt1_sq = gb.square(log_tau1);
            let sum_th_sq = gb.sum(&[b0_sq, b1_sq, lt0_sq, lt1_sq]);
            let c_prior = gb.constant(-0.1);
            let mut terms = vec![gb.mul(c_prior, sum_th_sq)];
            let mut u_int = Vec::with_capacity(n_groups);
            let mut u_slp = Vec::with_capacity(n_groups);
            for g in 0..n_groups {
                let z0 = lat[2 * g];
                let z1 = lat[2 * g + 1];
                if non_centered {
                    let z0_sq = gb.square(z0);
                    let z1_sq = gb.square(z1);
                    let q0 = gb.mul(c_neg_half, z0_sq);
                    let q1 = gb.mul(c_neg_half, z1_sq);
                    terms.push(gb.add(c_neg_half_ln_2pi, q0));
                    terms.push(gb.add(c_neg_half_ln_2pi, q1));
                    u_int.push(gb.mul(tau0, z0));
                    u_slp.push(gb.mul(tau1, z1));
                } else {
                    let s0 = gb.div(z0, tau0);
                    let s1 = gb.div(z1, tau1);
                    let s0_sq = gb.square(s0);
                    let s1_sq = gb.square(s1);
                    let neg_lt0 = gb.neg(log_tau0);
                    let neg_lt1 = gb.neg(log_tau1);
                    let q0 = gb.mul(c_neg_half, s0_sq);
                    let q1 = gb.mul(c_neg_half, s1_sq);
                    terms.push(gb.sum(&[c_neg_half_ln_2pi, neg_lt0, q0]));
                    terms.push(gb.sum(&[c_neg_half_ln_2pi, neg_lt1, q1]));
                    u_int.push(z0);
                    u_slp.push(z1);
                }
            }
            for i in 0..24 {
                let g = i / 4;
                let xi = gb.constant(x_obs[i]);
                let yi = gb.constant(y_obs[i]);
                let b1_x = gb.mul(beta1, xi);
                let u1_x = gb.mul(u_slp[g], xi);
                let eta = gb.sum(&[beta0, b1_x, u_int[g], u1_x]);
                let y_eta = gb.mul(yi, eta);
                let sp_eta = gb.softplus(eta);
                terms.push(gb.sub(y_eta, sp_eta));
            }
            let out = gb.sum(&terms);
            (
                gb.compile(out).unwrap(),
                vec![0, 1, 2, 3],
                (4..(4 + 2 * n_groups)).collect(),
            )
        };
        let (gl_ncp, til_ncp, lil_ncp) = build_logistic_glmm(true);
        let (gl_cp, til_cp, lil_cp) = build_logistic_glmm(false);
        let fit_l_ncp = fit_marginal_laplace(&gl_ncp, &til_ncp, &lil_ncp, &cfg).unwrap();
        let fit_l_cp = fit_marginal_laplace(&gl_cp, &til_cp, &lil_cp, &cfg).unwrap();
        assert!(fit_l_ncp.outer_converged && fit_l_cp.outer_converged);
        assert_close(
            fit_l_ncp.marginal_logp,
            fit_l_cp.marginal_logp,
            1e-9,
            "I2 logistic maximized tilde_ell",
        );
        let ev_l_tiny =
            eval_marginal_laplace(&gl_ncp, &til_ncp, &lil_ncp, &theta_tiny, None, &cfg).unwrap();
        assert!(ev_l_tiny.marginal_logp.is_finite());
        assert!(ev_l_tiny.grad_theta.iter().all(|g| g.is_finite()));
    }

    #[test]
    fn non_concave_indefinite_hessian_refusal_n3() {
        // Non-concave convex-upward latent objective ell(theta, u) = +0.5 * (u0^2 + u1^2) - 0.5 * theta^2
        // has H_{uu} = -I (strictly negative definite) and stationary point u = 0!
        // Must be refused cleanly with SingularMatrix or ConvergenceFailure (never reading invalid chol).
        let mut gb = GraphBuilder::new();
        let theta = gb.param("theta");
        let u = gb.params("u", 2);
        let u0_sq = gb.square(u[0]);
        let u1_sq = gb.square(u[1]);
        let sum_u = gb.add(u0_sq, u1_sq);
        let c_pos = gb.constant(0.5);
        let pos_quad = gb.mul(c_pos, sum_u);
        let th_sq = gb.square(theta);
        let c_neg = gb.constant(-0.5);
        let neg_th = gb.mul(c_neg, th_sq);
        let out = gb.add(pos_quad, neg_th);
        let graph = gb.compile(out).unwrap();

        let cfg = SparseLaplaceConfig::default();
        let err = fit_marginal_laplace(&graph, &[0], &[1, 2], &cfg).unwrap_err();
        assert!(
            matches!(
                err,
                SoError::SingularMatrix(_) | SoError::ConvergenceFailure { .. }
            ),
            "expected SingularMatrix or ConvergenceFailure for N3, got {err:?}"
        );
    }

    #[test]
    fn outer_non_convergence_refusal_s1_and_zero_theta_fast_path_m2() {
        // S1 regression: outer_max_iter = 1 on Poisson GLMM must return ConvergenceFailure
        // rather than silently returning non-stationary Wald SEs / delta variances.
        let (g_ncp, ti, li) = build_poisson_glmm(true);
        let tight_cfg = SparseLaplaceConfig {
            outer_max_iter: 1,
            outer_grad_tol: 1e-8,
            ..SparseLaplaceConfig::default()
        };
        let err = fit_marginal_laplace(&g_ncp, &ti, &li, &tight_cfg).unwrap_err();
        assert!(
            matches!(err, SoError::ConvergenceFailure { .. }),
            "S1 expected ConvergenceFailure when outer_max_iter=1, got {err:?}"
        );

        // S1 regression 2: unregularized 4-obs Fixture F2 (no finite stationary mode) must
        // refuse non-convergence cleanly rather than emitting non-stationary Wald SEs.
        let (g_f2, ti_f2, li_f2) = build_fixture_f2(&[0, 1, 2, 3]);
        let err_f2 = fit_marginal_laplace(
            &g_f2,
            &ti_f2,
            &li_f2,
            &SparseLaplaceConfig {
                outer_max_iter: 10,
                ..SparseLaplaceConfig::default()
            },
        )
        .unwrap_err();
        assert!(
            matches!(
                err_f2,
                SoError::ConvergenceFailure { .. }
                    | SoError::SingularMatrix(_)
                    | SoError::NumericalInstability(_)
            ),
            "S1 expected explicit failure on unregularized F2, got {err_f2:?}"
        );

        // M2 regression: d_theta == 0 pure marginal log-evidence short-circuits SelInv/Dual2
        // and matches exact closed-form Gaussian integral log Z = 0.
        let mut gb = GraphBuilder::new();
        let u = gb.params("u", 3);
        let c_neg_half = gb.constant(-0.5);
        let c_neg_half_ln_2pi = gb.constant(-HALF_LN_2PI);
        let mut terms = Vec::new();
        for (i, &ui) in u.iter().enumerate() {
            let mu = gb.constant((i as f64) - 1.0);
            let d = gb.sub(ui, mu);
            let d2 = gb.square(d);
            let q = gb.mul(c_neg_half, d2);
            terms.push(gb.add(c_neg_half_ln_2pi, q));
        }
        let out = gb.sum(&terms);
        let g_pure = gb.compile(out).unwrap();
        let ev = eval_marginal_laplace(
            &g_pure,
            &[],
            &[0, 1, 2],
            &[],
            None,
            &SparseLaplaceConfig::default(),
        )
        .unwrap();
        assert!(ev.grad_theta.is_empty());
        assert_close(ev.marginal_logp, 0.0, 1e-14, "M2 pure marginal evidence");
        assert_close(ev.u_hat[0], -1.0, 1e-13, "M2 u_hat[0]");
        assert_close(ev.u_hat[1], 0.0, 1e-13, "M2 u_hat[1]");
        assert_close(ev.u_hat[2], 1.0, 1e-13, "M2 u_hat[2]");
    }

    #[test]
    fn ar1_d1000_sparse_laplace_scalability_smoke() {
        // d_u = 1000 AR(1) Poisson-log random-effects model: verifies C = 3 coloring,
        // exact outer gradient against central FD, and fast sparse scaling!
        let d_u = 1_000usize;
        let mut gb = GraphBuilder::new();
        let beta0 = gb.param("beta0");
        let log_tau = gb.param("log_tau");
        let atanh_rho = gb.param("atanh_rho");
        let u = gb.params("u", d_u);

        let tau = gb.exp(log_tau);
        let tau_sq = gb.square(tau);
        let rho = gb.tanh(atanh_rho);
        let rho_sq = gb.square(rho);
        let c1 = gb.constant(1.0);
        let one_m_r2 = gb.sub(c1, rho_sq);
        let ln_1_m_r2 = gb.ln(one_m_r2);
        let c_2du = gb.constant((2 * d_u) as f64);
        let two_du_lt = gb.mul(c_2du, log_tau);
        let log_det_q = gb.add(two_du_lt, ln_1_m_r2);

        let u0_sq = gb.square(u[0]);
        let mut q_terms = Vec::with_capacity(d_u);
        q_terms.push(gb.mul(one_m_r2, u0_sq));
        for t in 1..d_u {
            let r_prev = gb.mul(rho, u[t - 1]);
            let d = gb.sub(u[t], r_prev);
            q_terms.push(gb.square(d));
        }
        let q_sum = gb.sum(&q_terms);
        let c_half = gb.constant(0.5);
        let tau2_q = gb.mul(tau_sq, q_sum);
        let prior_inner = gb.sub(log_det_q, tau2_q);
        let prior = gb.mul(c_half, prior_inner);

        let mut lik_terms = Vec::with_capacity(d_u);
        for (i, &ui) in u.iter().enumerate() {
            let y_i = ((i * 7 + 3) % 5) as f64;
            let yi = gb.constant(y_i);
            let eta = gb.add(beta0, ui);
            let y_eta = gb.mul(yi, eta);
            let exp_eta = gb.exp(eta);
            let term = gb.sub(y_eta, exp_eta);
            lik_terms.push(term);
        }
        let lik = gb.sum(&lik_terms);
        let out = gb.add(prior, lik);
        let graph = gb.compile(out).unwrap();

        let theta_idx = vec![0, 1, 2];
        let latent_idx: Vec<usize> = (3..(3 + d_u)).collect();
        let theta = [0.2, 0.5, 0.6];
        let cfg = SparseLaplaceConfig::default();

        let eval =
            eval_marginal_laplace(&graph, &theta_idx, &latent_idx, &theta, None, &cfg).unwrap();
        assert_eq!(eval.n_colors, 3);
        assert_eq!(eval.nnz_h_uu_lower, 2 * d_u - 1);
        assert!(eval.marginal_logp.is_finite());

        // Cross-check all 3 components of exact O(C * |G|) outer gradient against central FD!
        let h = 1e-5_f64;
        for k in 0..3 {
            let mut tp = theta;
            let mut tm = theta;
            tp[k] += h;
            tm[k] -= h;
            let lp_p = eval_marginal_laplace(
                &graph,
                &theta_idx,
                &latent_idx,
                &tp,
                Some(&eval.u_hat),
                &cfg,
            )
            .unwrap()
            .marginal_logp;
            let lp_m = eval_marginal_laplace(
                &graph,
                &theta_idx,
                &latent_idx,
                &tm,
                Some(&eval.u_hat),
                &cfg,
            )
            .unwrap()
            .marginal_logp;
            let fd_k = (lp_p - lp_m) / (2.0 * h);
            assert_close(
                eval.grad_theta[k],
                fd_k,
                1e-7,
                &format!("d_u=1000 AR(1) grad[{k}] vs FD"),
            );
        }
    }

    #[test]
    fn selinv_valid_fails_closed_after_factor_or_refactor_until_refreshed() {
        let mut gb = GraphBuilder::new();
        let theta = gb.param("theta");
        let u0 = gb.param("u0");
        let u1 = gb.param("u1");
        let c_half = gb.constant(-0.5);
        let d0 = gb.sub(u0, theta);
        let d1 = gb.sub(u1, theta);
        let sq0 = gb.square(d0);
        let sq1 = gb.square(d1);
        let s01 = gb.add(sq0, sq1);
        let logp = gb.mul(c_half, s01);
        let graph = gb.compile(logp).unwrap();

        let theta_idx = [0_usize];
        let latent_idx = [1_usize, 2_usize];
        let cfg = SparseLaplaceConfig::default();
        let mut engine = SparseLaplaceEngine::new(&graph, &theta_idx, &latent_idx, None).unwrap();

        // 1. Before any selected_inverse_into call, conditional_latent_variances must fail closed.
        assert!(matches!(
            engine.conditional_latent_variances(),
            Err(SoError::NumericalInstability(_))
        ));

        // 2. After eval_marginal_and_grad, selinv is populated and valid.
        let mut grad = [0.0];
        engine
            .eval_marginal_and_grad(&[1.0], &cfg, &mut grad)
            .unwrap();
        let vars = engine.conditional_latent_variances().unwrap();
        assert_eq!(vars.len(), 2);
        assert_close(vars[0], 1.0, 1e-13, "cond var[0]");
        assert_close(vars[1], 1.0, 1e-13, "cond var[1]");

        // 3. Mutating self.chol via factor_or_refactor (or solve_inner_mode) must immediately
        //    invalidate selinv so stale entries can never be read.
        engine.factor_or_refactor(false).unwrap();
        assert!(matches!(
            engine.conditional_latent_variances(),
            Err(SoError::NumericalInstability(_))
        ));

        engine.solve_inner_mode(&[2.0], false, &cfg).unwrap();
        assert!(matches!(
            engine.conditional_latent_variances(),
            Err(SoError::NumericalInstability(_))
        ));

        // 4. Refreshing via eval_marginal_and_grad restores valid SelInv.
        engine
            .eval_marginal_and_grad(&[2.0], &cfg, &mut grad)
            .unwrap();
        let refreshed = engine.conditional_latent_variances().unwrap();
        assert_close(refreshed[0], 1.0, 1e-13, "refreshed var[0]");
        assert_close(refreshed[1], 1.0, 1e-13, "refreshed var[1]");
    }
}
