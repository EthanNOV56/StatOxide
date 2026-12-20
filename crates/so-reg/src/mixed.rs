//! Linear Mixed-Effects Models (`LmmModel`, exact Bates–Mächler–Bolker–Walker `lme4` profiled
//! REML/ML via block-diagonal Woodbury factorization with zero $n \times n$ matrices) and
//! Generalized Linear Mixed Models (`GlmmModel`, Laplace & Adaptive Gauss–Hermite Quadrature).

use std::collections::BTreeMap;
use std::f64::consts::{PI, SQRT_2};

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SummaryTable};
use so_linalg::{
    CholeskySolver, Mat, MatRef, ProductWorkspace, col_ref_from_slice, frobenius_norm, gram_xtx,
    l2_norm, map_error, mat_mul, mat_mul_t, mat_vec_mul, mat_vec_mul_into, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, FiniteDiffObjective, LbfgsConfig, OptimConfig, PowellConfig,
    ScalarObjective, TwiceDiffObjective, brent_min, minimize_lbfgs_b, powell,
};
use so_special::{expit, gauss_hermite_nodes_weights, lgamma, logsumexp, softplus};

use crate::glm::{GlmConfig, GlmFamily, GlmModel};
use crate::utils::{
    CoefTableInput, build_summary_table, factor_equilibrated_qr_mat, invert_symmetric_matrix,
    normal_inference, resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize, t_inference,
    validate_xy,
};

// ============================================================================
// 1. Linear Mixed-Effects Model (lme4 Profiled REML / ML)
// ============================================================================

/// Configuration for [`LmmModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmmConfig {
    /// Estimate variance components by REML (`true`, default) or full ML (`false`).
    pub reml: bool,
    /// Optimizer stopping criteria for multi-dimensional random-effects Cholesky factors ($q \ge 2$).
    pub optim: OptimConfig,
    /// Significance level for fixed-effect confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for LmmConfig {
    fn default() -> Self {
        Self {
            reml: true,
            optim: OptimConfig {
                max_iter: 300,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-12,
            },
            alpha: 0.05,
        }
    }
}

/// Fitted Linear Mixed-Effects Model ($y_g = X_g \beta + Z_g b_g + \varepsilon_g$,
/// $b_g \sim \mathcal{N}(0, G)$, $\varepsilon_g \sim \mathcal{N}(0, \sigma^2 I)$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LmmFit {
    /// Estimated fixed-effect coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Fixed-effect covariance matrix $\hat{\sigma}^2 (X^\top V^{-1} X)^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov_beta: Mat<f64>,
    /// Fixed-effect standard errors.
    pub std_errors: Vec<f64>,
    /// Fixed-effect $t$-statistics.
    pub t_values: Vec<f64>,
    /// Approximate two-sided $p$-values (using residual df `n - p`).
    pub p_values: Vec<f64>,
    /// Confidence intervals for fixed effects.
    pub conf_int: Vec<ConfInt>,
    /// Estimated random-effects covariance matrix $\hat{G} = \hat{\sigma}^2 \hat{\Lambda} \hat{\Lambda}^\top$ ($q \times q$).
    #[serde(with = "serde_mat")]
    pub random_cov: Mat<f64>,
    /// Estimated residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Relative covariance factor Cholesky parameter vector $\hat{\theta}$.
    pub theta: Vec<f64>,
    /// Conditional modes (BLUPs) $\hat{b}_g = E[b_g \mid y]$ of shape `(n_groups, q)`.
    #[serde(with = "serde_mat")]
    pub blups: Mat<f64>,
    /// Sorted unique group identifiers corresponding to the rows of `blups`.
    pub group_ids: Vec<usize>,
    /// Marginal fixed-effect fitted values $X \hat{\beta}$.
    pub fitted_fixed: Vec<f64>,
    /// Conditional fitted values $X \hat{\beta} + Z \hat{b}$.
    pub fitted_conditional: Vec<f64>,
    /// Maximized REML or ML log-likelihood ($\ell = -\frac{1}{2} d$).
    pub log_likelihood: f64,
    /// Minimized REML criterion or ML deviance ($-2 \ell$).
    pub deviance: f64,
    /// Whether REML (`true`) or ML (`false`) was used.
    pub reml: bool,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Intraclass Correlation Coefficient (ICC = $\sigma_r^2 / (\sigma_r^2 + \hat{\sigma}^2)$).
    pub icc: f64,
    /// Nakagawa & Schielzeth (2013) marginal $R^2$ (variance explained by fixed effects alone).
    pub r2_marginal: f64,
    /// Nakagawa & Schielzeth (2013) conditional $R^2$ (variance explained by fixed + random effects).
    pub r2_conditional: f64,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of distinct groups $G$.
    pub n_groups: usize,
    /// Whether variance-component optimization converged.
    pub converged: bool,
    /// Fixed-effect predictor names.
    pub col_names: Vec<String>,
}

impl LmmFit {
    /// Format fixed-effects and variance-component results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let method = if self.reml { "REML" } else { "ML" };
        let metadata = vec![
            ("Method".to_owned(), method.to_owned()),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Groups".to_owned(), format!("{}", self.n_groups)),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            (
                "Residual Var (sigma^2)".to_owned(),
                format!("{:.4}", self.sigma2),
            ),
            ("ICC".to_owned(), format!("{:.4}", self.icc)),
            (
                "Marginal R^2".to_owned(),
                format!("{:.4}", self.r2_marginal),
            ),
            (
                "Conditional R^2".to_owned(),
                format!("{:.4}", self.r2_conditional),
            ),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.beta,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Linear Mixed-Effects Model (LMM) Results",
            metadata,
            &coefs,
            vec![format!(
                "Random-effect dimension q = {}, variance cov G[0,0] = {:.4}",
                self.random_cov.nrows(),
                self.random_cov[(0, 0)]
            )],
        )
    }
}

/// Retain the equilibrated random design in group order. Row indices map
/// group-local predictions and residuals back to the original observations.
struct GroupSufficientStats {
    rows: Vec<usize>,
    z: Mat<f64>,
    ztz: Mat<f64>,
    ztxy: Mat<f64>,
}

impl GroupSufficientStats {
    fn new(rows: Vec<usize>, z: Mat<f64>, x: MatRef<'_, f64>, y: &[f64]) -> SoResult<Self> {
        let xy = Mat::from_fn(rows.len(), x.ncols() + 1, |i, j| {
            if j == x.ncols() {
                y[rows[i]]
            } else {
                x[(rows[i], j)]
            }
        });
        let ztz = gram_xtx(z.as_ref())?;
        let ztxy = mat_mul(z.as_ref().transpose(), xy.as_ref())?;
        Ok(Self { rows, z, ztz, ztxy })
    }
}

/// Stack residuals and random-effect penalties in a bounded panel. Only
/// Xᵀ[X y] is needed. Forming yᵀy here could overflow before fitting beta.
struct ProfileProducts {
    panel: Mat<f64>,
    used: usize,
    cross: Mat<f64>,
    ws: ProductWorkspace,
}

impl ProfileProducts {
    fn new(p: usize, n_aug: usize) -> Self {
        Self {
            panel: Mat::zeros(n_aug.min(128), p + 1),
            used: 0,
            cross: Mat::zeros(p, p + 1),
            ws: ProductWorkspace::default(),
        }
    }

    fn flush(&mut self) -> SoResult<()> {
        if self.used > 0 {
            let xy = self
                .panel
                .as_ref()
                .subrows(0, self.used)
                .map_err(map_error)?;
            let x = xy.subcols(0, self.cross.nrows()).map_err(map_error)?;
            self.ws
                .mul_into(1., self.cross.as_mut(), 1., x.transpose(), xy)?;
            self.used = 0;
        }
        Ok(())
    }

    fn add_group(
        &mut self,
        ctx: &LmmProfileContext<'_>,
        g: &GroupSufficientStats,
        w: MatRef<'_, f64>,
        u: MatRef<'_, f64>,
        mut score: Option<&mut Mat<f64>>,
    ) -> SoResult<()> {
        let p = ctx.x.ncols();
        let mut start = 0;
        while start < g.rows.len() {
            if self.used == self.panel.nrows() {
                self.flush()?;
            }
            let len = (self.panel.nrows() - self.used).min(g.rows.len() - start);
            let rows = &g.rows[start..start + len];
            let z = g.z.as_ref().subrows(start, len).map_err(map_error)?;
            let mut xy = self
                .panel
                .as_mut()
                .subrows_mut(self.used, len)
                .map_err(map_error)?;
            for (r, &i) in rows.iter().enumerate() {
                for c in 0..p {
                    xy[(r, c)] = ctx.x[(i, c)];
                }
                xy[(r, p)] = ctx.y[i];
            }
            self.ws.mul_into(1., xy, -1., z, w)?;
            if let Some(j) = score.as_deref_mut() {
                let xr = self
                    .panel
                    .as_ref()
                    .submatrix(self.used, 0, len, p)
                    .map_err(map_error)?;
                self.ws.mul_into(1., j.as_mut(), 1., z.transpose(), xr)?;
            }
            self.used += len;
            start += len;
        }
        for k in 0..u.nrows() {
            if self.used == self.panel.nrows() {
                self.flush()?;
            }
            for c in 0..=p {
                self.panel[(self.used, c)] = u[(k, c)];
            }
            self.used += 1;
        }
        Ok(())
    }
}

struct LmmProfileEval {
    criterion: f64,
    beta: Vec<f64>,
    sigma2: f64,
    xt_vinv_x_inv: Mat<f64>,
    blups: Mat<f64>,
}

struct LmmProfileContext<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    q: usize,
    reml: bool,
    xtx: Mat<f64>,
    xty: Vec<f64>,
    groups: Vec<GroupSufficientStats>,
}

fn unpack_lower_tri(theta: &[f64], q: usize) -> Mat<f64> {
    let mut lam = Mat::<f64>::zeros(q, q);
    let mut idx = 0usize;
    for i in 0..q {
        for j in 0..=i {
            lam[(i, j)] = theta[idx];
            idx += 1;
        }
    }
    lam
}

/// Scalar Cholesky factor of M_g = 1 + λ (ZᵀZ λ) for a single random effect.
/// Keep both triangular divisions: replacing them by division by M_g changes
/// the rounding of the profile used by the score-based refinement.
struct ScalarGroupFactor {
    lambda: f64,
    lower: f64,
}

impl ScalarGroupFactor {
    fn factor(lambda: f64, ztz: f64) -> SoResult<Self> {
        let lower = (1.0 + lambda * (ztz * lambda)).sqrt();
        if !lower.is_finite() || lower < 1.0 {
            return Err(SoError::NumericalInstability(
                "LMM: invalid scalar group factor".to_owned(),
            ));
        }
        Ok(Self { lambda, lower })
    }

    /// Penalized mode u = M_g⁻¹ λ Zᵀv and random effect b = λu.
    fn mode(&self, ztv: f64) -> SoResult<(f64, f64)> {
        let rhs = self.lambda * ztv;
        let u = (rhs / self.lower) / self.lower;
        let b = self.lambda * u;
        if !b.is_finite() || (ztv != 0.0 && self.lambda != 0.0 && b == 0.0) {
            return Err(SoError::NumericalInstability(
                "LMM: scalar group mode outside binary64 range".to_owned(),
            ));
        }
        Ok((u, b))
    }
}

impl LmmProfileContext<'_> {
    fn evaluate(&self, theta: &[f64], compute_blups: bool) -> SoResult<LmmProfileEval> {
        self.evaluate_core(theta, compute_blups, false)
            .map(|(eval, _)| eval)
    }

    /// Evaluate the profiled REML/ML criterion and, optionally, conditional modes (BLUPs)
    /// and the exact analytical gradient $\nabla_\theta d(\theta)$ via the envelope theorem.
    fn evaluate_core(
        &self,
        theta: &[f64],
        compute_blups: bool,
        compute_grad: bool,
    ) -> SoResult<(LmmProfileEval, Option<Vec<f64>>)> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let q = self.q;
        let lam = unpack_lower_tri(theta, q);

        let mut products =
            ProfileProducts::new(p, n.saturating_add(self.groups.len().saturating_mul(q)));
        let mut log_det_v = 0.0_f64;

        let n_groups = self.groups.len();
        // Only the score needs the dense factor and group derivative matrices.
        let scalar = q == 1 && !compute_grad;
        let mut scalar_factors = Vec::with_capacity(if scalar { n_groups } else { 0 });
        let mut group_chols = Vec::with_capacity(if scalar { 0 } else { n_groups });
        let mut group_a_lams: Vec<Mat<f64>> = if compute_grad {
            Vec::with_capacity(n_groups)
        } else {
            Vec::new()
        };
        let mut group_reml_jk: Vec<(Mat<f64>, Mat<f64>)> = if compute_grad && self.reml {
            Vec::with_capacity(n_groups)
        } else {
            Vec::new()
        };

        let mut projected = vec![0.; q];
        let mut transformed = vec![0.; q];
        let mut u_xy = Mat::zeros(usize::from(scalar), p + 1);
        let mut w_xy = Mat::zeros_row_major(usize::from(scalar), p + 1);
        for g in &self.groups {
            // Cancellation-free penalized-LS identities (Bates et al. 2015):
            //   U_{g,X} = M_g^{-1} Lambda^T (Z_g^T X_g),  W_{g,X} = Lambda U_{g,X},
            //   u_{g,y} = M_g^{-1} Lambda^T (Z_g^T y_g),  w_{g,y} = Lambda u_{g,y},
            //   X_g^T V_g^{-1} X_g = (X_g - Z_g W_{g,X})^T (X_g - Z_g W_{g,X}) + U_{g,X}^T U_{g,X},
            //   X_g^T V_g^{-1} y_g = (X_g - Z_g W_{g,X})^T (y_g - Z_g w_{g,y}) + U_{g,X}^T u_{g,y}.
            if scalar {
                let factor = ScalarGroupFactor::factor(theta[0], g.ztz[(0, 0)])?;
                log_det_v += 2.0 * factor.lower.ln();
                for c in 0..=p {
                    (u_xy[(0, c)], w_xy[(0, c)]) = factor.mode(g.ztxy[(0, c)])?;
                }
                scalar_factors.push(factor);
            } else {
                // M_g = I_q + Lambda^T (Z_g^T Z_g) Lambda (strictly SPD even when Lambda = 0).
                let a_lam = mat_mul(g.ztz.as_ref(), lam.as_ref())?;
                let mut m_g = mat_mul(lam.as_ref().transpose(), a_lam.as_ref())?;
                for k in 0..q {
                    m_g[(k, k)] += 1.0;
                }
                symmetrize(&mut m_g)?;
                let chol_m = CholeskySolver::factor(m_g.as_ref())?;
                log_det_v += chol_m.log_det();

                let lt_b = mat_mul(lam.as_ref().transpose(), g.ztxy.as_ref())?;
                u_xy = chol_m.solve_mat(lt_b.as_ref())?;
                w_xy = mat_mul(lam.as_ref(), u_xy.as_ref())?;
                group_chols.push(chol_m);
                if compute_grad {
                    group_a_lams.push(a_lam);
                }
            }

            let mut score = (compute_grad && self.reml).then(|| Mat::zeros(q, p));
            products.add_group(self, g, w_xy.as_ref(), u_xy.as_ref(), score.as_mut())?;
            if let Some(j_g) = score {
                group_reml_jk.push((j_g, std::mem::replace(&mut u_xy, Mat::zeros(0, 0))));
            }
        }
        products.flush()?;
        let mut xt_vinv_x = products
            .cross
            .as_ref()
            .subcols(0, p)
            .map_err(map_error)?
            .to_owned_mat();
        let xt_vinv_y: Vec<_> = (0..p).map(|i| products.cross[(i, p)]).collect();
        symmetrize(&mut xt_vinv_x)?;

        let chol_x = CholeskySolver::factor(xt_vinv_x.as_ref())?;
        let beta = chol_x.solve(col_ref_from_slice(&xt_vinv_y))?.into_vec();

        // Exact cancellation-free penalized weighted RSS (Bates et al. 2015 eq. 18):
        //   r_g^T V_g^{-1} r_g = ||r_g - Z_g b_hat_g||_2^2 + ||u_hat_g||_2^2 >= 0,
        // where u_hat_g = M_g^{-1} Lambda^T (Z_g^T r_g) and b_hat_g = Lambda u_hat_g.
        let xb = mat_vec_mul(self.x, &beta)?;
        let mut r2_quad = 0.0_f64;
        let mut blups = Mat::<f64>::zeros(if compute_blups { n_groups } else { 0 }, q);
        let mut grad_group_res_u: Vec<(Vec<f64>, Vec<f64>)> = if compute_grad {
            Vec::with_capacity(n_groups)
        } else {
            Vec::new()
        };

        let mut d_g = vec![0.0_f64; q];
        let mut u_hat = vec![0.0; usize::from(scalar)];
        let max_group = self.groups.iter().map(|g| g.rows.len()).max().unwrap_or(0);
        let mut residual = vec![0.; max_group];
        for (g_idx, g) in self.groups.iter().enumerate() {
            let r = &mut residual[..g.rows.len()];
            for (ri, &i) in r.iter_mut().zip(&g.rows) {
                *ri = self.y[i] - xb[i];
            }
            if q == 1
                && let Some(z) = g.z.try_as_col_major_slice()
            {
                d_g[0] = so_linalg::dot(z, r)?;
            } else {
                mat_vec_mul_into(g.z.as_ref().transpose(), r, &mut d_g)?;
            }
            if scalar {
                (u_hat[0], transformed[0]) = scalar_factors[g_idx].mode(d_g[0])?;
            } else {
                so_linalg::mat_vec_mul_into(lam.as_ref().transpose(), &d_g, &mut projected)?;
                let chol_m = &group_chols[g_idx];
                u_hat = chol_m.solve(col_ref_from_slice(&projected))?.into_vec();
                so_linalg::mat_vec_mul_into(lam.as_ref(), &u_hat, &mut transformed)?;
            }
            so_linalg::mat_vec_update(1., r, -1., g.z.as_ref(), &transformed)?;
            r2_quad += so_linalg::dot(r, r)? + so_linalg::dot(&u_hat, &u_hat)?;
            if compute_blups {
                for (k, &bk) in transformed.iter().enumerate() {
                    blups[(g_idx, k)] = bk;
                }
            }
            if compute_grad {
                let d_res_g = mat_vec_mul(g.z.as_ref().transpose(), r)?;
                grad_group_res_u.push((d_res_g, std::mem::take(&mut u_hat)));
            }
        }

        let r2_quad = r2_quad.max(1e-300);
        let nf = n as f64;
        let pf = p as f64;
        let (sigma2, criterion) = if self.reml {
            let dfr = nf - pf;
            let s2 = r2_quad / dfr;
            let crit = log_det_v + chol_x.log_det() + dfr * (1.0 + (2.0 * PI * s2).ln());
            (s2, crit)
        } else {
            let s2 = r2_quad / nf;
            let crit = log_det_v + nf * (1.0 + (2.0 * PI * s2).ln());
            (s2, crit)
        };

        let xt_vinv_x_inv = if compute_blups || (compute_grad && self.reml) {
            let mut inv = chol_x.inverse()?;
            symmetrize(&mut inv)?;
            inv
        } else {
            Mat::<f64>::zeros(0, 0)
        };

        // Exact envelope-theorem gradient (cancellation-free via direct conditional residuals):
        // d(crit)/d(Lambda) = 2 sum_g [ A_g Lambda M_g^{-1}
        //                             - (1/sigma^2) Z_g^T (r_g - Z_g b_hat_g) u_g^T
        //                             - 1_{REML} J_g (X^T V^{-1} X)^{-1} K_g^T ]
        // where K_g = M_g^{-1} Lambda^T B_g and J_g = Z_g^T (X_g - Z_g Lambda K_g).
        let grad_opt = if compute_grad {
            let inv_sigma2 = 1.0 / sigma2.max(1e-300);
            let mut g_lam = Mat::<f64>::zeros(q, q);

            for g_idx in 0..n_groups {
                let chol_m = &group_chols[g_idx];
                let a_lam = &group_a_lams[g_idx];
                let (ref d_res_g, ref u_hat) = grad_group_res_u[g_idx];

                let m_inv = chol_m.inverse()?;
                products
                    .ws
                    .mul_into(1., g_lam.as_mut(), 2., a_lam.as_ref(), m_inv.as_ref())?;
                products.ws.mul_into(
                    1.,
                    g_lam.as_mut(),
                    -2. * inv_sigma2,
                    col_ref_from_slice(d_res_g).as_mat(),
                    col_ref_from_slice(u_hat).as_mat().transpose(),
                )?;
                if self.reml {
                    let (ref j_g, ref k_g) = group_reml_jk[g_idx];
                    let jc = mat_mul(j_g.as_ref(), xt_vinv_x_inv.as_ref())?;
                    products.ws.mul_into(
                        1.,
                        g_lam.as_mut(),
                        -2.,
                        jc.as_ref(),
                        k_g.as_ref().subcols(0, p).map_err(map_error)?.transpose(),
                    )?;
                }
            }

            let mut grad_theta = Vec::with_capacity(theta.len());
            for i in 0..q {
                for j in 0..=i {
                    grad_theta.push(g_lam[(i, j)]);
                }
            }
            Some(grad_theta)
        } else {
            None
        };

        Ok((
            LmmProfileEval {
                criterion,
                beta,
                sigma2,
                xt_vinv_x_inv,
                blups,
            },
            grad_opt,
        ))
    }
}

impl ScalarObjective for LmmProfileContext<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        Ok(self.evaluate(theta, false)?.criterion)
    }
}

/// Scaled log-diagonal Cholesky objective for interior SPD optimization of $\Lambda$.
///
/// Parameterizes row-scaled $\tilde{\Lambda}_{ii} = \exp(\eta_{ii}) > 0$ and
/// $\tilde{\Lambda}_{ij} = \eta_{ij}$ ($i > j$), preventing L-BFGS-B from becoming trapped
/// on the zero-gradient saddle point $\Lambda_{ii} = 0$.
struct LmmLogCholObj<'a> {
    ctx: &'a LmmProfileContext<'a>,
    inv_z_scales: &'a [f64],
}

impl LmmLogCholObj<'_> {
    fn eta_to_theta(&self, eta: &[f64]) -> Vec<f64> {
        let mut theta = Vec::with_capacity(eta.len());
        let mut idx = 0usize;
        for (i, &inv_s) in self.inv_z_scales.iter().enumerate() {
            for j in 0..=i {
                let v = if i == j {
                    eta[idx].clamp(-22.0, 11.0).exp() * inv_s
                } else {
                    eta[idx] * inv_s
                };
                theta.push(v);
                idx += 1;
            }
        }
        theta
    }

    fn eta_to_tilde(&self, eta: &[f64]) -> Vec<f64> {
        let mut tilde = Vec::with_capacity(eta.len());
        let mut idx = 0usize;
        for i in 0..self.ctx.q {
            for j in 0..=i {
                tilde.push(if i == j {
                    eta[idx].clamp(-22.0, 11.0).exp()
                } else {
                    eta[idx]
                });
                idx += 1;
            }
        }
        tilde
    }

    fn tilde_to_eta(&self, tilde: &[f64]) -> Vec<f64> {
        let mut eta = Vec::with_capacity(tilde.len());
        let mut idx = 0usize;
        for i in 0..self.ctx.q {
            for j in 0..=i {
                eta.push(if i == j {
                    tilde[idx].max(1e-7).ln().clamp(-16.0, 9.0)
                } else {
                    tilde[idx]
                });
                idx += 1;
            }
        }
        eta
    }
}

impl ScalarObjective for LmmLogCholObj<'_> {
    fn value(&self, eta: &[f64]) -> SoResult<f64> {
        let theta = self.eta_to_theta(eta);
        let mut val = self.ctx.evaluate(&theta, false)?.criterion;
        // Soft barrier outside [-20, 10] for unconstrained Powell fallback.
        let mut idx = 0usize;
        for i in 0..self.ctx.q {
            for j in 0..=i {
                if i == j {
                    let e = eta[idx];
                    if e > 10.0 {
                        let d = e - 10.0;
                        val += 1e4 * d * d;
                    } else if e < -20.0 {
                        let d = -20.0 - e;
                        val += 1e4 * d * d;
                    }
                }
                idx += 1;
            }
        }
        Ok(val)
    }
}

impl DiffObjective for LmmLogCholObj<'_> {
    fn value_and_grad(&self, eta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let theta = self.eta_to_theta(eta);
        let (eval, grad_opt) = self.ctx.evaluate_core(&theta, false, true)?;
        let grad_theta = grad_opt.ok_or_else(|| {
            SoError::NumericalInstability("LmmLogCholObj: missing analytic gradient".to_owned())
        })?;
        let mut idx = 0usize;
        for (i, &inv_s) in self.inv_z_scales.iter().enumerate() {
            for j in 0..=i {
                grad[idx] = if i == j {
                    grad_theta[idx] * theta[idx]
                } else {
                    grad_theta[idx] * inv_s
                };
                idx += 1;
            }
        }
        Ok(eval.criterion)
    }
}

/// Row-scaled direct lower-triangular $\tilde{\Lambda}$ objective for exact boundary polishing
/// and projected KKT optimality verification.
struct LmmScaledDirectObj<'a> {
    ctx: &'a LmmProfileContext<'a>,
    inv_z_scales: &'a [f64],
}

impl LmmScaledDirectObj<'_> {
    fn tilde_to_theta(&self, tilde: &[f64]) -> Vec<f64> {
        let mut theta = Vec::with_capacity(tilde.len());
        let mut idx = 0usize;
        for (i, &inv_s) in self.inv_z_scales.iter().enumerate() {
            for _j in 0..=i {
                theta.push(tilde[idx] * inv_s);
                idx += 1;
            }
        }
        theta
    }
}

impl ScalarObjective for LmmScaledDirectObj<'_> {
    fn value(&self, tilde: &[f64]) -> SoResult<f64> {
        let theta = self.tilde_to_theta(tilde);
        Ok(self.ctx.evaluate(&theta, false)?.criterion)
    }
}

impl DiffObjective for LmmScaledDirectObj<'_> {
    fn value_and_grad(&self, tilde: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let theta = self.tilde_to_theta(tilde);
        let (eval, grad_opt) = self.ctx.evaluate_core(&theta, false, true)?;
        let grad_theta = grad_opt.ok_or_else(|| {
            SoError::NumericalInstability(
                "LmmScaledDirectObj: missing analytic gradient".to_owned(),
            )
        })?;
        let mut idx = 0usize;
        for (i, &inv_s) in self.inv_z_scales.iter().enumerate() {
            for _j in 0..=i {
                grad[idx] = grad_theta[idx] * inv_s;
                idx += 1;
            }
        }
        Ok(eval.criterion)
    }
}

/// Compute a data-driven Method-of-Moments starting point for scaled lower-triangular $\tilde{\Lambda}$
/// from per-group OLS residuals.
fn lmm_mom_initial_tilde(
    ctx: &LmmProfileContext<'_>,
    z_scales: &[f64],
) -> SoResult<Option<Vec<f64>>> {
    let n = ctx.x.nrows();
    let p = ctx.x.ncols();
    let q = ctx.q;
    let Ok(chol_xtx) = CholeskySolver::factor(ctx.xtx.as_ref()) else {
        return Ok(None);
    };
    let beta_ols = chol_xtx.solve(col_ref_from_slice(&ctx.xty))?.into_vec();
    let xb = mat_vec_mul(ctx.x, &beta_ols)?;
    let resid: Vec<f64> = ctx
        .y
        .iter()
        .zip(xb.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let r_norm = l2_norm(&resid);
    let s2_ols = ((r_norm * r_norm) / ((n - p) as f64)).max(1e-12);

    let mut g_cov = Mat::<f64>::zeros(q, q);
    let mut n_ok = 0usize;
    let mut ws = ProductWorkspace::default();
    for g in &ctx.groups {
        if g.rows.len() < q {
            continue;
        }
        let mut a_reg = g.ztz.clone();
        for (k, &sk) in z_scales.iter().enumerate() {
            a_reg[(k, k)] += 0.01 * sk * sk;
        }
        let Ok(chol_a) = CholeskySolver::factor(a_reg.as_ref()) else {
            continue;
        };
        let errors: Vec<_> = g.rows.iter().map(|&i| resid[i]).collect();
        let zt_e = mat_vec_mul(g.z.as_ref().transpose(), &errors)?;
        let Ok(b_col) = chol_a.solve(col_ref_from_slice(&zt_e)) else {
            continue;
        };
        let mut b_g = b_col.into_vec();
        for (v, &scale) in b_g.iter_mut().zip(z_scales) {
            *v *= scale;
        }
        let b = col_ref_from_slice(&b_g).as_mat();
        ws.mul_into(1., g_cov.as_mut(), 1., b, b.transpose())?;
        n_ok += 1;
    }
    if n_ok < 2 {
        return Ok(None);
    }
    let scale = 1.0 / ((n_ok as f64) * s2_ols);
    for a in 0..q {
        for b in 0..q {
            g_cov[(a, b)] *= scale;
        }
        g_cov[(a, a)] += 0.05;
    }
    symmetrize(&mut g_cov)?;
    let Ok(chol_g) = CholeskySolver::factor(g_cov.as_ref()) else {
        return Ok(None);
    };
    let lower = chol_g.lower_factor();
    let mut tilde = Vec::with_capacity(q * (q + 1) / 2);
    for i in 0..q {
        for j in 0..=i {
            let v = if i == j {
                lower[(i, i)].clamp(0.05, 50.0)
            } else {
                lower[(i, j)].clamp(-50.0, 50.0)
            };
            tilde.push(v);
        }
    }
    Ok(Some(tilde))
}

/// Linear Mixed-Effects Model estimator using exact Bates et al. (`lme4`) profiled REML / ML.
#[derive(Debug, Clone, Copy, Default)]
pub struct LmmModel;

impl LmmModel {
    /// Fit a Linear Mixed-Effects Model with fixed-effect design `x` ($n \times p$),
    /// random-effect design `z` ($n \times q$), and group identifiers `groups` (length $n$).
    ///
    /// For a random-intercept model, pass an $n \times 1$ column of ones as `z`.
    /// For random intercept + random slope, pass `[1, x_slope]` ($n \times 2$) as `z`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch, inputs are non-finite, fewer than 2 groups
    /// exist, or $n \le p$.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        z: MatRef<'_, f64>,
        groups: &[usize],
        config: &LmmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<LmmFit> {
        let (n, p) = validate_xy("LmmModel::fit", x, y)?;
        let q = z.ncols();
        if z.nrows() != n || q == 0 {
            return Err(SoError::DimensionMismatch {
                context: "LmmModel::fit random-effect design Z".to_owned(),
                expected: n,
                actual: z.nrows(),
            });
        }
        validate_finite_mat("z", z)?;
        if groups.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "LmmModel::fit groups".to_owned(),
                expected: n,
                actual: groups.len(),
            });
        }
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "LmmModel::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        config.optim.validate()?;
        let names = resolve_col_names(p, col_names)?;

        // Partition rows deterministically by group id and precompute sufficient cross-products.
        let mut group_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in groups.iter().enumerate() {
            group_map.entry(gid).or_default().push(i);
        }
        let n_groups = group_map.len();
        if n_groups < 2 {
            return Err(SoError::InsufficientObservations {
                context: "LmmModel::fit requires at least 2 groups".to_owned(),
                required: 2,
                actual: n_groups,
            });
        }

        // Power-of-two column equilibration of BOTH X and Z (including q == 1) so
        // cross-products, Cholesky factors, and variance-ratio optimization stay O(1).
        let (qr_x, x_scales, x_zero, x_eq) = factor_equilibrated_qr_mat(x, n)?;
        if qr_x.rank() < p || x_zero.iter().any(|&b| b) {
            return Err(SoError::SingularMatrix(format!(
                "LmmModel::fit: fixed-effects design matrix is rank-deficient (rank {} < {p})",
                qr_x.rank()
            )));
        }
        let mut z_scales = vec![1.0_f64; q];
        let mut z_zero = vec![false; q];
        for k in 0..q {
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                max_abs = max_abs.max(z[(i, k)].abs());
            }
            if max_abs == 0.0 || !max_abs.is_finite() {
                z_zero[k] = true;
            } else {
                z_scales[k] = so_linalg::exact_pow2_scale(max_abs);
            }
        }
        let mut group_ids = Vec::with_capacity(n_groups);
        let mut group_stats = Vec::with_capacity(n_groups);
        for (gid, rows) in group_map {
            let zg = Mat::from_fn(rows.len(), q, |r, k| z[(rows[r], k)] / z_scales[k]);
            group_ids.push(gid);
            group_stats.push(GroupSufficientStats::new(rows, zg, x_eq.as_ref(), y)?);
        }

        let xtx = gram_xtx(x_eq.as_ref())?;
        let xty = mat_vec_mul(x_eq.as_ref().transpose(), y)?;
        let ctx = LmmProfileContext {
            x: x_eq.as_ref(),
            y,
            q,
            reml: config.reml,
            xtx,
            xty,
            groups: group_stats,
        };

        // Optimize profiled deviance over packed lower-triangular Lambda (theta) in equilibrated Z units.
        let (best_theta, converged) = if q == 1 {
            // 1D exact multi-bracket scan (up to 1e8+ for high ICC) + log-space Brent refinement.
            let grid = [
                0.0_f64, 1e-4, 1e-2, 0.05, 0.15, 0.4, 1.0, 2.5, 6.0, 15.0, 40.0, 120.0, 400.0,
                1.5e3, 6e3, 2.5e4, 1e5, 4e5, 2e6, 1e7, 1e8,
            ];
            let mut best_idx = 0usize;
            let mut best_val = f64::INFINITY;
            for (idx, &t) in grid.iter().enumerate() {
                if let Ok(v) = ctx.value(&[t])
                    && v < best_val
                {
                    best_val = v;
                    best_idx = idx;
                }
            }
            let lo = if best_idx == 0 {
                0.0
            } else {
                grid[best_idx - 1]
            };
            let mut hi = if best_idx + 1 < grid.len() {
                grid[best_idx + 1]
            } else {
                grid[best_idx] * 4.0
            };
            if best_idx + 1 == grid.len() {
                while hi < 1e12 {
                    if let Ok(v_hi) = ctx.value(&[hi])
                        && v_hi < best_val
                    {
                        best_val = v_hi;
                        hi *= 4.0;
                    } else {
                        break;
                    }
                }
            }
            let (t_brent, f_brent) = if lo > 0.0 {
                let (u_star, f_star) = brent_min(
                    |u| ctx.value(&[u.exp()]).unwrap_or(f64::INFINITY),
                    lo.ln(),
                    hi.ln(),
                    1e-11,
                    200,
                )?;
                (u_star.exp(), f_star)
            } else {
                brent_min(
                    |t| ctx.value(&[t]).unwrap_or(f64::INFINITY),
                    0.0,
                    hi,
                    1e-12,
                    200,
                )?
            };
            let f_zero = ctx.value(&[0.0])?;
            if f_zero <= f_brent {
                (vec![0.0], true)
            } else {
                // Objective values can round to the same f64 on either side
                // of the optimum. Refine a locally bracketed minimum using
                // the analytic profile score, preserving the selected basin.
                let score = |t| -> SoResult<f64> {
                    let (_, gradient) = ctx.evaluate_core(&[t], false, true)?;
                    gradient.and_then(|g| g.first().copied()).ok_or_else(|| {
                        SoError::NumericalInstability("LMM: missing profile score".to_owned())
                    })
                };
                let left = (t_brent * (1.0 - 1e-5)).max(lo);
                let right = (t_brent * (1.0 + 1e-5)).min(hi);
                let theta = if left < right && score(left)? < 0.0 && score(right)? > 0.0 {
                    so_optim::brent_root_try(score, left, right, 1e-12, 64)?
                } else {
                    t_brent
                };
                (vec![theta], true)
            }
        } else {
            let n_theta = q * (q + 1) / 2;
            let nf_z = n as f64;
            let mut z_inner_scales = Vec::with_capacity(q);
            let mut inv_z_inner_scales = Vec::with_capacity(q);
            let sqrt_n_z = nf_z.sqrt();
            for (k, &z_scale) in z_scales.iter().enumerate().take(q) {
                let col_norm = frobenius_norm(z.col(k).map_err(map_error)?)?;
                let rms = (col_norm / z_scale) / sqrt_n_z;
                let s = if rms > 1e-12 { rms } else { 1.0 };
                z_inner_scales.push(s);
                inv_z_inner_scales.push(1.0 / s);
            }

            let log_obj = LmmLogCholObj {
                ctx: &ctx,
                inv_z_scales: &inv_z_inner_scales,
            };
            let direct_obj = LmmScaledDirectObj {
                ctx: &ctx,
                inv_z_scales: &inv_z_inner_scales,
            };

            let mut log_bound_pairs = Vec::with_capacity(n_theta);
            let mut direct_bound_pairs = Vec::with_capacity(n_theta);
            let mut diag_indices = Vec::with_capacity(q);
            let mut idx = 0usize;
            for i in 0..q {
                for j in 0..=i {
                    if i == j {
                        diag_indices.push(idx);
                        log_bound_pairs.push((Some(-18.0), Some(18.0)));
                        direct_bound_pairs.push((Some(0.0), Some(1e8)));
                    } else {
                        log_bound_pairs.push((Some(-1e8), Some(1e8)));
                        direct_bound_pairs.push((Some(-1e8), Some(1e8)));
                    }
                    idx += 1;
                }
            }
            let log_bounds = Bounds::new(log_bound_pairs)?;
            let direct_bounds = Bounds::new(direct_bound_pairs)?;

            let mut starts: Vec<Vec<f64>> = Vec::with_capacity(4);
            for &diag_val in &[0.5_f64, 1.0_f64, 0.15_f64] {
                let mut t0 = vec![0.0_f64; n_theta];
                for &d_idx in &diag_indices {
                    t0[d_idx] = diag_val;
                }
                starts.push(t0);
            }
            if let Some(mom_t0) = lmm_mom_initial_tilde(&ctx, &z_inner_scales)? {
                starts.push(mom_t0);
            }

            let lbfgs_cfg = LbfgsConfig {
                optim: OptimConfig {
                    max_iter: config.optim.max_iter.max(400),
                    grad_tol: config.optim.grad_tol.min(1e-7),
                    f_tol: config.optim.f_tol.min(1e-13),
                    x_tol: config.optim.x_tol.min(1e-13),
                },
                ..LbfgsConfig::default()
            };

            let mut best_tilde = starts[0].clone();
            let mut best_val = direct_obj.value(&best_tilde).unwrap_or(f64::INFINITY);

            // Phase 1: Multi-start scaled log-diagonal Cholesky optimization with exact gradient.
            for t0 in &starts {
                let eta0 = log_obj.tilde_to_eta(t0);
                if let Ok(res) = minimize_lbfgs_b(&log_obj, &eta0, &log_bounds, &lbfgs_cfg) {
                    let cand_tilde = log_obj.eta_to_tilde(&res.x);
                    if let Ok(val) = direct_obj.value(&cand_tilde)
                        && val < best_val
                    {
                        best_val = val;
                        best_tilde = cand_tilde;
                    }
                }
            }

            // Phase 2: Exact boundary snap & direct scaled L-BFGS-B polish.
            let mut snapped = best_tilde.clone();
            let mut any_snapped = false;
            for &d_idx in &diag_indices {
                if snapped[d_idx] < 1e-5 {
                    snapped[d_idx] = 0.0;
                    any_snapped = true;
                }
            }
            if any_snapped
                && let Ok(val_snap) = direct_obj.value(&snapped)
                && val_snap <= best_val
            {
                best_val = val_snap;
                best_tilde = snapped;
            }

            let mut direct_converged = false;
            if let Ok(res) = minimize_lbfgs_b(&direct_obj, &best_tilde, &direct_bounds, &lbfgs_cfg)
                && res.value <= best_val + 1e-12
            {
                best_val = res.value;
                best_tilde = res.x;
                direct_converged = res.converged;
            }

            // Phase 3: Second-order saddle-point escape check on any active zero diagonal.
            for _ in 0..2 {
                let mut escaped = false;
                for &d_idx in &diag_indices {
                    if best_tilde[d_idx] <= 1e-5 {
                        for &eps in &[0.05_f64, 0.005_f64] {
                            let mut probe = best_tilde.clone();
                            probe[d_idx] = eps;
                            if let Ok(v_probe) = direct_obj.value(&probe)
                                && v_probe < best_val - 1e-10
                            {
                                let eta_p = log_obj.tilde_to_eta(&probe);
                                if let Ok(res) =
                                    minimize_lbfgs_b(&log_obj, &eta_p, &log_bounds, &lbfgs_cfg)
                                {
                                    let cand_t = log_obj.eta_to_tilde(&res.x);
                                    if let Ok(v_c) = direct_obj.value(&cand_t)
                                        && v_c < best_val
                                    {
                                        best_val = v_c;
                                        best_tilde = cand_t;
                                        escaped = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if !escaped {
                    break;
                }
                if let Ok(res) =
                    minimize_lbfgs_b(&direct_obj, &best_tilde, &direct_bounds, &lbfgs_cfg)
                    && res.value <= best_val + 1e-12
                {
                    best_val = res.value;
                    best_tilde = res.x;
                    direct_converged = res.converged;
                }
            }

            // Phase 4: Check exact KKT projected gradient; if not yet tight, run Powell + polish.
            let mut g_tilde = vec![0.0_f64; n_theta];
            let _ = direct_obj.value_and_grad(&best_tilde, &mut g_tilde)?;
            let mut p_gnorm = direct_bounds.projected_grad_norm(&best_tilde, &g_tilde);
            let tol_eff = config.optim.grad_tol.max(1e-6) * (1.0 + best_val.abs().sqrt());

            if p_gnorm > tol_eff {
                let eta_cur = log_obj.tilde_to_eta(&best_tilde);
                let p_cfg = PowellConfig {
                    max_iter: 200,
                    f_tol: 1e-12,
                    x_tol: 1e-10,
                    line_tol: 1e-11,
                };
                if let Ok(p_res) = powell(&log_obj, &eta_cur, &p_cfg) {
                    let cand_t = log_obj.eta_to_tilde(&p_res.x);
                    if let Ok(v_c) = direct_obj.value(&cand_t)
                        && v_c < best_val
                    {
                        best_val = v_c;
                        best_tilde = cand_t;
                    }
                }
                if let Ok(res) =
                    minimize_lbfgs_b(&direct_obj, &best_tilde, &direct_bounds, &lbfgs_cfg)
                    && res.value <= best_val + 1e-12
                {
                    best_tilde = res.x;
                    direct_converged = res.converged;
                }
                let _ = direct_obj.value_and_grad(&best_tilde, &mut g_tilde)?;
                p_gnorm = direct_bounds.projected_grad_norm(&best_tilde, &g_tilde);
            }

            let best_theta = direct_obj.tilde_to_theta(&best_tilde);
            let is_conv = direct_converged || p_gnorm <= tol_eff;
            (best_theta, is_conv)
        };

        let eval = ctx.evaluate(&best_theta, true)?;
        let lam = unpack_lower_tri(&best_theta, q);
        let mut random_cov_eq = mat_mul_t(lam.as_ref(), lam.as_ref())?;
        for j in 0..q {
            for i in 0..q {
                random_cov_eq[(i, j)] *= eval.sigma2;
            }
        }
        symmetrize(&mut random_cov_eq)?;

        let mut random_cov = Mat::from_fn(q, q, |i, j| {
            if z_zero[i] || z_zero[j] {
                0.0
            } else {
                random_cov_eq[(i, j)] / (z_scales[i] * z_scales[j])
            }
        });
        symmetrize(&mut random_cov)?;

        let mut theta_orig = Vec::with_capacity(best_theta.len());
        let mut t_idx = 0usize;
        for i in 0..q {
            for _j in 0..=i {
                theta_orig.push(if z_zero[i] {
                    0.0
                } else {
                    best_theta[t_idx] / z_scales[i]
                });
                t_idx += 1;
            }
        }

        let beta_orig: Vec<f64> = eval
            .beta
            .iter()
            .zip(x_scales.iter())
            .map(|(&b, &s)| b / s)
            .collect();
        let mut vcov_beta = Mat::from_fn(p, p, |i, j| {
            eval.sigma2 * eval.xt_vinv_x_inv[(i, j)] / (x_scales[i] * x_scales[j])
        });
        symmetrize(&mut vcov_beta)?;
        let std_errors = std_errors_from_vcov(vcov_beta.as_ref());
        let df_approx = (n - p) as f64;
        let (t_values, p_values, conf_int) =
            t_inference(&beta_orig, &std_errors, df_approx, config.alpha)?;

        let fitted_fixed = mat_vec_mul(x_eq.as_ref(), &eval.beta)?;
        let mut fitted_conditional = fitted_fixed.clone();
        let mut var_random = 0.;
        let mut effect = vec![0.; q];
        let mut row = vec![0.; q];
        let mut fit = vec![0.; ctx.groups.iter().map(|g| g.rows.len()).max().unwrap_or(0)];
        for (g_idx, g) in ctx.groups.iter().enumerate() {
            for (k, v) in effect.iter_mut().enumerate() {
                *v = eval.blups[(g_idx, k)];
            }
            mat_vec_mul_into(g.z.as_ref(), &effect, &mut fit[..g.rows.len()])?;
            for (r, &i) in g.rows.iter().enumerate() {
                fitted_conditional[i] += fit[r];
                for (k, v) in row.iter_mut().enumerate() {
                    *v = g.z[(r, k)];
                }
                var_random += crate::utils::quad_form(&row, random_cov_eq.as_ref())?.max(0.);
            }
        }
        let blups_orig = Mat::from_fn(n_groups, q, |g_idx, k| {
            if z_zero[k] {
                0.0
            } else {
                eval.blups[(g_idx, k)] / z_scales[k]
            }
        });

        // Nakagawa & Schielzeth (2013) marginal & conditional R^2 and ICC.
        let nf = n as f64;
        let mean_fix = fitted_fixed.iter().sum::<f64>() / nf;
        let var_fixed = fitted_fixed
            .iter()
            .map(|&v| (v - mean_fix).powi(2))
            .sum::<f64>()
            / nf;

        var_random /= nf;

        let total_var = var_fixed + var_random + eval.sigma2;
        let r2_marginal = if total_var > 0.0 {
            (var_fixed / total_var).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let r2_conditional = if total_var > 0.0 {
            ((var_fixed + var_random) / total_var).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let icc = if var_random + eval.sigma2 > 0.0 {
            (var_random / (var_random + eval.sigma2)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Restore exact REML log|X^T V^{-1} X| Jacobian shift when X was column-equilibrated.
        let reml_logdet_shift = if config.reml {
            2.0 * x_scales.iter().map(|&s| s.ln()).sum::<f64>()
        } else {
            0.0
        };
        let criterion_orig = eval.criterion + reml_logdet_shift;
        let log_likelihood = -0.5 * criterion_orig;
        let n_params = (p + theta_orig.len() + 1) as f64;
        let aic = criterion_orig + 2.0 * n_params;
        let bic = criterion_orig + nf.ln() * n_params;

        Ok(LmmFit {
            beta: beta_orig,
            vcov_beta,
            std_errors,
            t_values,
            p_values,
            conf_int,
            random_cov,
            sigma2: eval.sigma2,
            theta: theta_orig,
            blups: blups_orig,
            group_ids,
            fitted_fixed,
            fitted_conditional,
            log_likelihood,
            deviance: criterion_orig,
            reml: config.reml,
            aic,
            bic,
            icc,
            r2_marginal,
            r2_conditional,
            n_obs: n,
            n_groups,
            converged,
            col_names: names,
        })
    }
}

// ============================================================================
// 2. Generalized Linear Mixed Model (Random-Intercept Laplace & AGQ)
// ============================================================================

/// Supported exponential families for random-intercept [`GlmmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmmFamily {
    /// Bernoulli / Binomial logistic GLMM ($\operatorname{logit}(\mu_{gi}) = x_{gi}^\top \beta + b_g$).
    #[default]
    Binomial,
    /// Poisson log-link GLMM ($\ln(\mu_{gi}) = x_{gi}^\top \beta + b_g$).
    Poisson,
}

/// Configuration for [`GlmmModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlmmConfig {
    /// Outer optimization configuration for marginal log-likelihood maximization.
    pub optim: OptimConfig,
    /// Significance level for fixed-effect confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for GlmmConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig {
                max_iter: 200,
                grad_tol: 1e-6,
                f_tol: 1e-11,
                x_tol: 1e-11,
            },
            alpha: 0.05,
        }
    }
}

/// Fitted random-intercept Generalized Linear Mixed Model (Laplace or Adaptive Gauss–Hermite).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmmFit {
    /// Active family (`Binomial` or `Poisson`).
    pub family: GlmmFamily,
    /// Number of Gauss–Hermite quadrature nodes (`1` = Laplace, `>= 3` = AGQ).
    pub n_agq: usize,
    /// Estimated fixed-effect coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Estimated random-intercept standard deviation $\hat{\tau} > 0$.
    pub tau: f64,
    /// Estimated random-intercept variance $\hat{\tau}^2$.
    pub tau2: f64,
    /// Conditional modes (BLUPs) $\hat{b}_g$ for each group.
    pub blups: Vec<f64>,
    /// Sorted unique group identifiers aligned with `blups`.
    pub group_ids: Vec<usize>,
    /// Observed Hessian covariance for $(\hat{\beta}, \ln \hat{\tau})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Asymptotic standard errors for $\hat{\beta}$.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\hat{\beta}$.
    pub conf_int: Vec<ConfInt>,
    /// Maximized marginal log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of groups.
    pub n_groups: usize,
    /// Whether marginal likelihood optimization converged.
    pub converged: bool,
    /// Outer optimizer iterations.
    pub iterations: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl GlmmFit {
    /// Format GLMM estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let quad_label = if self.n_agq == 1 {
            "Laplace (n_agq=1)".to_owned()
        } else {
            format!("Adaptive Gauss-Hermite (n_agq={})", self.n_agq)
        };
        let metadata = vec![
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Quadrature".to_owned(), quad_label),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Groups".to_owned(), format!("{}", self.n_groups)),
            ("Random Intercept SD".to_owned(), format!("{:.4}", self.tau)),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.beta,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Generalized Linear Mixed Model (GLMM) Results",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

struct GlmmObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    groups: Vec<Vec<usize>>,
    family: GlmmFamily,
    gh_z: Vec<f64>,
    gh_log_w: Vec<f64>,
}

impl GlmmObj<'_> {
    fn group_loglik(&self, rows: &[usize], eta_fixed: &[f64], b: f64) -> f64 {
        let mut ll = 0.0_f64;
        for &idx in rows {
            let eta = (eta_fixed[idx] + b).clamp(-30.0, 30.0);
            let yi = self.y[idx];
            match self.family {
                GlmmFamily::Binomial => {
                    ll += yi * eta - softplus(eta);
                }
                GlmmFamily::Poisson => {
                    ll += yi * eta - eta.exp() - lgamma(yi + 1.0);
                }
            }
        }
        ll
    }

    /// Safeguarded 1D Newton–Raphson to locate conditional mode $\hat{b}_g$ and curvature $H_g > 0$.
    fn find_group_mode(&self, rows: &[usize], eta_fixed: &[f64], inv_tau2: f64) -> (f64, f64) {
        let mut b = 0.0_f64;
        let mut curv = inv_tau2;

        for _ in 0..40 {
            let mut g1 = -b * inv_tau2;
            let mut h2 = inv_tau2;
            for &idx in rows {
                let eta = (eta_fixed[idx] + b).clamp(-30.0, 30.0);
                let yi = self.y[idx];
                match self.family {
                    GlmmFamily::Binomial => {
                        let mu = expit(eta);
                        g1 += yi - mu;
                        h2 += mu * (1.0 - mu);
                    }
                    GlmmFamily::Poisson => {
                        let mu = eta.exp();
                        g1 += yi - mu;
                        h2 += mu;
                    }
                }
            }
            curv = h2.max(1e-12);
            let step = (g1 / curv).clamp(-3.0, 3.0);
            b += step;
            if step.abs() <= 1e-12 * (1.0 + b.abs()) {
                break;
            }
        }
        (b, curv)
    }

    fn eval_marginal_nll_and_blups(&self, params: &[f64]) -> SoResult<(f64, Vec<f64>)> {
        let p = self.x.ncols();
        let beta = &params[..p];
        let log_tau = params[p].clamp(-8.0, 6.0);
        let tau = log_tau.exp();
        let tau2 = tau * tau;
        let inv_tau2 = 1.0 / tau2;
        let eta_fixed = mat_vec_mul(self.x, beta)?;

        let n_q = self.gh_z.len();
        let mut total_ll = 0.0_f64;
        let mut blups = Vec::with_capacity(self.groups.len());
        let mut terms = vec![0.0_f64; n_q];

        for rows in &self.groups {
            let (b_hat, h_g) = self.find_group_mode(rows, &eta_fixed, inv_tau2);
            blups.push(b_hat);
            let s_g = h_g.powf(-0.5);

            if n_q == 1 {
                // Exact Laplace approximation.
                let ll_mode = self.group_loglik(rows, &eta_fixed, b_hat);
                let g_ll = ll_mode - 0.5 * b_hat * b_hat * inv_tau2 - log_tau - 0.5 * h_g.ln();
                total_ll += g_ll;
            } else {
                // Adaptive Gauss-Hermite Quadrature in log-space.
                let prefix = s_g.ln() - 0.5 * PI.ln() - log_tau;
                for ((&zk, &lwk), slot) in self
                    .gh_z
                    .iter()
                    .zip(self.gh_log_w.iter())
                    .zip(terms.iter_mut())
                {
                    let b_k = b_hat + SQRT_2 * s_g * zk;
                    let ll_k = self.group_loglik(rows, &eta_fixed, b_k);
                    *slot = lwk + zk * zk + ll_k - 0.5 * b_k * b_k * inv_tau2;
                }
                total_ll += prefix + logsumexp(&terms);
            }
        }
        Ok((-total_ll, blups))
    }
}

impl ScalarObjective for GlmmObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let (nll, _) = self.eval_marginal_nll_and_blups(params)?;
        if !nll.is_finite() {
            return Err(SoError::NumericalInstability(
                "GlmmModel marginal log-likelihood became non-finite".to_owned(),
            ));
        }
        Ok(nll)
    }
}

/// Random-intercept Generalized Linear Mixed Model via Laplace (`n_agq = 1`) or
/// Adaptive Gauss–Hermite Quadrature (`n_agq >= 3`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlmmModel;

impl GlmmModel {
    /// Fit a random-intercept Binomial or Poisson GLMM using `n_agq` quadrature points.
    ///
    /// - `n_agq == 1`: exact Laplace approximation.
    /// - `n_agq >= 3`: Adaptive Gauss–Hermite Quadrature centered and scaled at each group's
    ///   conditional mode $(\hat{b}_g, H_g^{-1/2})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `n_agq == 0`, inputs are invalid, or fewer than 2 groups exist.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[usize],
        family: GlmmFamily,
        n_agq: usize,
        config: &GlmmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<GlmmFit> {
        let (n, p) = validate_xy("GlmmModel::fit", x, y)?;
        if crate::utils::factor_equilibrated_qr_mat(x, n)?.0.rank() < p {
            return Err(SoError::SingularMatrix(
                "GlmmModel::fit: design matrix is rank-deficient".to_owned(),
            ));
        }
        if groups.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GlmmModel::fit groups".to_owned(),
                expected: n,
                actual: groups.len(),
            });
        }
        if n_agq == 0 {
            return Err(SoError::InvalidInput(
                "GlmmModel::fit requires n_agq >= 1 (1 = Laplace, >= 3 = AGQ)".to_owned(),
            ));
        }
        config.optim.validate()?;
        let glm_fam = match family {
            GlmmFamily::Binomial => GlmFamily::Binomial,
            GlmmFamily::Poisson => GlmFamily::Poisson,
        };
        glm_fam.validate_response(y)?;
        let names = resolve_col_names(p, col_names)?;

        let mut group_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in groups.iter().enumerate() {
            group_map.entry(gid).or_default().push(i);
        }
        let n_groups = group_map.len();
        if n_groups < 2 {
            return Err(SoError::InsufficientObservations {
                context: "GlmmModel::fit requires at least 2 groups".to_owned(),
                required: 2,
                actual: n_groups,
            });
        }
        let group_ids: Vec<usize> = group_map.keys().copied().collect();
        let group_rows: Vec<Vec<usize>> = group_map.into_values().collect();

        let (gh_z, gh_w) = if n_agq == 1 {
            (vec![0.0], vec![PI.sqrt()])
        } else {
            gauss_hermite_nodes_weights(n_agq)
        };
        let gh_log_w: Vec<f64> = gh_w.iter().map(|&w| w.max(1e-300).ln()).collect();

        // Standardize predictor columns internally so L-BFGS-B and FiniteDiffObjective
        // operate in dimensionless O(1) coordinates regardless of raw covariate scale.
        let (x_std, jx, _) = crate::utils::standardize_design(x)?;

        // Warm-start beta_std from pooled GLM on standardized X and log_tau = -0.5.
        let glm_init = GlmModel::fit(x_std.as_ref(), y, &GlmConfig::new(glm_fam), None)?;
        let mut x0 = Vec::with_capacity(p + 1);
        x0.extend_from_slice(&glm_init.coefficients);
        x0.push(-0.5_f64);

        let mut bound_pairs = vec![(None, None); p];
        bound_pairs.push((Some(-6.0), Some(4.0)));
        let bounds = Bounds::new(bound_pairs)?;

        let obj = GlmmObj {
            x: x_std.as_ref(),
            y,
            groups: group_rows,
            family,
            gh_z,
            gh_log_w,
        };
        let fd = FiniteDiffObjective::new(&obj);
        let lbfgs_cfg = LbfgsConfig {
            optim: config.optim.clone(),
            ..LbfgsConfig::default()
        };
        let res = minimize_lbfgs_b(&fd, &x0, &bounds, &lbfgs_cfg)?;
        if !res.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "GLMM L-BFGS-B".to_owned(),
                iterations: res.iterations,
                detail: "GLMM marginal likelihood optimizer did not converge".to_owned(),
            });
        }

        let beta_std = &res.x[..p];
        let beta = mat_vec_mul(jx.as_ref(), beta_std)?;
        let tau = res.x[p].exp();
        let tau2 = tau * tau;
        let (nll, blups) = obj.eval_marginal_nll_and_blups(&res.x)?;
        let log_likelihood = -nll;

        let fd_hess = FiniteDiffObjective::new(&obj).with_richardson_hessian(true);
        let hess_std = fd_hess.hessian(&res.x)?;
        let vcov_std = invert_symmetric_matrix(hess_std.as_ref())?;
        let mut j_full = Mat::<f64>::zeros(p + 1, p + 1);
        for i in 0..p {
            for j in 0..p {
                j_full[(i, j)] = jx[(i, j)];
            }
        }
        j_full[(p, p)] = 1.0;
        let vcov = crate::utils::transform_vcov(j_full.as_ref(), vcov_std.as_ref())?;
        let std_errors = std_errors_from_vcov(vcov.as_ref())[..p].to_vec();
        let (z_values, p_values, conf_int) = normal_inference(&beta, &std_errors, config.alpha)?;

        let n_params = (p + 1) as f64;
        let aic = -2.0 * log_likelihood + 2.0 * n_params;
        let bic = -2.0 * log_likelihood + (n as f64).ln() * n_params;

        Ok(GlmmFit {
            family,
            n_agq,
            beta,
            tau,
            tau2,
            blups,
            group_ids,
            vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            log_likelihood,
            aic,
            bic,
            n_obs: n,
            n_groups,
            converged: res.converged,
            iterations: res.iterations,
            col_names: names,
        })
    }
}

#[cfg(test)]
mod profile_tests {
    use super::*;

    #[test]
    fn interleaved_slope_profile_matches_full_covariance_and_score() -> SoResult<()> {
        // The first group crosses the panel boundary. Every 17th row
        // belongs to the other group. Reference V is in observation order.
        let n = 143;
        let group = |i: usize| usize::from(i % 17 == 0);
        let x = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                1.
            } else {
                (i % 11) as f64 / 5. - 1.
            }
        });
        let y: Vec<_> = (0..n)
            .map(|i| 0.3 + x[(i, 1)] * 0.7 + group(i) as f64 + (i % 7) as f64 / 9.)
            .collect();
        let mut groups = Vec::new();
        for id in 0..2 {
            let rows: Vec<_> = (0..n).filter(|&i| group(i) == id).collect();
            let z = Mat::from_fn(rows.len(), 2, |i, j| x[(rows[i], j)]);
            groups.push(GroupSufficientStats::new(rows, z, x.as_ref(), &y)?);
        }
        let mut ctx = LmmProfileContext {
            x: x.as_ref(),
            y: &y,
            q: 2,
            reml: false,
            xtx: gram_xtx(x.as_ref())?,
            xty: mat_vec_mul(x.as_ref().transpose(), &y)?,
            groups,
        };
        let theta = [0.6, 0.1, 0.4];
        let v = Mat::from_fn(n, n, |i, j| {
            if group(i) != group(j) {
                return 0.;
            }
            let a = x[(i, 1)];
            let b = x[(j, 1)];
            f64::from(i == j) + (0.6 + 0.1 * a) * (0.6 + 0.1 * b) + 0.16 * a * b
        });
        let chol = CholeskySolver::factor(v.as_ref())?;
        let vx = chol.solve_mat(x.as_ref())?;
        let info = mat_mul(x.as_ref().transpose(), vx.as_ref())?;
        let fixed = CholeskySolver::factor(info.as_ref())?;
        let rhs = mat_vec_mul(vx.as_ref().transpose(), &y)?;
        let beta = fixed.solve(col_ref_from_slice(&rhs))?;
        let r: Vec<_> = (0..n)
            .map(|i| y[i] - beta[0] - beta[1] * x[(i, 1)])
            .collect();
        let vr = chol.solve(col_ref_from_slice(&r))?;
        let rss = so_linalg::dot(&r, vr.as_slice())?;
        for reml in [false, true] {
            ctx.reml = reml;
            let (fit, grad) = ctx.evaluate_core(&theta, true, true)?;
            let df = if reml { n - 2 } else { n } as f64;
            let expected = chol.log_det()
                + df * (1. + (2. * PI * rss / df).ln())
                + if reml { fixed.log_det() } else { 0. };
            assert!((fit.criterion - expected).abs() < 1e-9);
            for j in 0..2 {
                assert!((fit.beta[j] - beta[j]).abs() < 1e-11);
            }
            let grad = grad.unwrap();
            for j in 0..theta.len() {
                let mut plus = theta;
                let mut minus = theta;
                plus[j] += 1e-5;
                minus[j] -= 1e-5;
                let fd = (ctx.evaluate(&plus, false)?.criterion
                    - ctx.evaluate(&minus, false)?.criterion)
                    / 2e-5;
                assert!(
                    (fd - grad[j]).abs() < 1e-6,
                    "{reml} {j}: {fd} vs {}",
                    grad[j]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn single_effect_profile_matches_dense_score_path() -> SoResult<()> {
        let y = [1.0, -1.5, 4.0, 2.0, 0.0, -0.25];
        let x = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { i as f64 - 2.0 });
        let z = Mat::from_fn(6, 1, |i, _| [0.5, -1.0, 0.75, 0.0, 1.5, -0.5][i]);
        let mut groups = Vec::new();
        for rows in [vec![0, 3], vec![1, 4, 5], vec![2]] {
            let zg = Mat::from_fn(rows.len(), 1, |i, _| z[(rows[i], 0)]);
            groups.push(GroupSufficientStats::new(rows, zg, x.as_ref(), &y)?);
        }
        let mut ctx = LmmProfileContext {
            x: x.as_ref(),
            y: &y,
            q: 1,
            reml: false,
            xtx: gram_xtx(x.as_ref())?,
            xty: mat_vec_mul(x.as_ref().transpose(), &y)?,
            groups,
        };
        for reml in [false, true] {
            ctx.reml = reml;
            for t in [0.0, 0.75, 1e6] {
                let scalar = ctx.evaluate(&[t], true)?;
                let (dense, _) = ctx.evaluate_core(&[t], true, true)?;
                assert_eq!(scalar.criterion, dense.criterion);
                assert_eq!(scalar.beta, dense.beta);
                assert_eq!(scalar.sigma2, dense.sigma2);
                for i in 0..ctx.groups.len() {
                    assert_eq!(scalar.blups[(i, 0)], dense.blups[(i, 0)]);
                }
            }
        }
        assert!(matches!(
            ctx.evaluate(&[f64::MAX], false),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            ctx.evaluate(&[f64::from_bits(1)], false),
            Err(SoError::NumericalInstability(_))
        ));
        Ok(())
    }
}
