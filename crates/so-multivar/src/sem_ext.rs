//! Extended Structural Equation Modeling engines (`lavaan` parity):
//!
//! - **Ordinal `WLSMV`** ([`fit_wlsmv`], [`WlsmvSemFit`]): Polychoric/tetrachoric Step-1/Step-2
//!   estimation with exact joint asymptotic covariance $\hat{\Gamma}$, Delta parameterization
//!   ($\Sigma_{ii}(\theta) \equiv 1$ with exact topological reverse-mode chain rule), robust
//!   sandwich VCOV, and Asparouhov–Muthén (2010) mean-and-variance-adjusted scaled-shifted $\chi^2$.
//! - **Missing-Data `FIML`** ([`fit_fiml`], [`FimlSemFit`]): Missingness-pattern sufficient-statistic
//!   mean-augmented RAM objective with exact analytical gradient (including mean-path chain rule
//!   $G_A \mathrel{+}= u_\mu v_\alpha^\top$), observed Hessian SEs, $O(G p^3)$ pattern-grouped
//!   SQUAREM saturated $H_1$ baseline, closed-form independence $H_0$, and exact FIML CFI/TLI/RMSEA.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_positive};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{
    CholeskySolver, LuSolver, Mat, MatRef, SymEigSolver, mat_mul, mat_mul_t, mat_scal_in_place,
    mat_vec_mul,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs_b,
};
use so_special::{NeumaierSum, norm_sf};

use crate::polychoric::polychoric_matrix_from_mat;
use crate::sem::{
    RamEval, RamLayout, RamMatrixKind, SemConfig, SemEstimator, SemFit, SemFitIndices,
    SemModelSpec, SemParamEstimate, SemSeKind, align_columns, dsigma_entry, eval_ram,
    eval_ram_grad_mats, rmsea_ci_90,
};
use crate::utils::{
    aic_bic, equilibrated_col_rank, exact_pow2_scale, invert_symmetric_spd, mat_sub, serde_mat,
    symmetrize, validate_data_mat,
};

/// Extended result returned by [`crate::sem::SemModel::fit_ordinal`] (`SemEstimator::Wlsmv`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WlsmvSemFit {
    /// Standard [`SemFit`] populated with Delta-parameterized estimates, robust sandwich SEs,
    /// and WLSMV-scaled fit indices (`sb_chi2` = $T_{\text{WLSMV}}$, `sb_scaling_factor` = $1 / a$).
    pub sem_fit: SemFit,
    /// Estimated Step-1 polychoric thresholds $\hat{\tau}_j$ for each observed indicator.
    pub thresholds: Vec<Vec<f64>>,
    /// Observed polychoric correlation matrix $\hat{R}$ ($p \times p$).
    #[serde(with = "serde_mat")]
    pub polychoric_corr: Mat<f64>,
    /// Correlation-block asymptotic covariance $\hat{\Gamma}_{\rho\rho}$ ($p^\circ \times p^\circ$).
    #[serde(with = "serde_mat")]
    pub gamma_corr: Mat<f64>,
    /// Naive unscaled DWLS test statistic $T_{\text{naive}} = N F_{\text{DWLS}}(\hat{\theta})$.
    pub naive_chi2: f64,
    /// Asparouhov–Muthén (2010) scaling parameter $a = \sqrt{d / \operatorname{tr}((U\Gamma)^2)}$.
    pub shift_scale_a: f64,
    /// Asparouhov–Muthén (2010) shift parameter $b = \max(0, d - a \operatorname{tr}(U\Gamma))$.
    pub shift_b: f64,
    /// Asparouhov–Muthén (2010) scaled-shifted test statistic $T_{\text{WLSMV}} = a T_{\text{naive}} + b$.
    pub wlsmv_chi2: f64,
    /// Two-sided $\chi^2_d$ p-value for $T_{\text{WLSMV}}$.
    pub wlsmv_p_value: f64,
    /// Satorra–Bentler fractional-df companion $df^* = t_1^2 / t_2$.
    pub mv_df: f64,
    /// Satorra–Bentler mean-and-variance-adjusted companion $T_{\text{MV}} = (t_1 / t_2) T_{\text{naive}}$.
    pub mv_chi2: f64,
}

/// Extended result returned by [`crate::sem::SemModel::fit_fiml`] (`SemMissing::Fiml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FimlSemFit {
    /// Standard [`SemFit`] populated with FIML parameter estimates, observed-Hessian SEs,
    /// saturated-$H_1$ sample covariance, and exact FIML fit indices.
    pub sem_fit: SemFit,
    /// Estimated observed indicator intercepts $\hat{\alpha}_{\text{obs}}$ (length $p$).
    pub intercepts: Vec<f64>,
    /// Standard errors of `intercepts` (length $p$).
    pub intercept_std_errors: Vec<f64>,
    /// Model-implied mean vector $\hat{\mu}(\hat{\theta})$ (length $p$).
    pub implied_means: Vec<f64>,
    /// Saturated $H_1$ EM mean vector $\hat{\mu}_{H_1}$ (length $p$).
    pub h1_means: Vec<f64>,
    /// Saturated $H_1$ EM covariance matrix $\hat{\Sigma}_{H_1}$ ($p \times p$).
    #[serde(with = "serde_mat")]
    pub h1_cov: Mat<f64>,
    /// Saturated $H_1$ log-likelihood $\ell_{H_1}$.
    pub h1_log_likelihood: f64,
    /// Independence $H_0$ log-likelihood $\ell_{\text{base}}$.
    pub baseline_log_likelihood: f64,
    /// Number of distinct missingness patterns $G$.
    pub n_patterns: usize,
}

// ============================================================================
// WLSMV Ordinal SEM (Delta Parameterization + Asparouhov-Muthen 2010)
// ============================================================================

/// Strictly lower-triangular index pairs $(i, j)$ ($i > j$) in column-major order.
fn strictly_lower_pairs(p: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity((p * (p - 1)) / 2);
    for j in 0..p {
        for i in (j + 1)..p {
            out.push((i, j));
        }
    }
    out
}

/// Extract strictly lower-triangular entries $(i > j)$ of symmetric `m` in column-major order.
fn vech_strict(m: MatRef<'_, f64>) -> Vec<f64> {
    let p = m.nrows();
    let mut out = Vec::with_capacity((p * (p - 1)) / 2);
    for j in 0..p {
        for i in (j + 1)..p {
            out.push(m[(i, j)]);
        }
    }
    out
}

/// Build a Delta-parameterized RAM layout (observed residual variances $S_{ii}$ for $i < p$
/// are dependent parameters enforcing $\Sigma_{ii}(\theta) \equiv 1$) and verify topological
/// acyclicity among observed variables.
fn build_delta_layout(
    spec: &SemModelSpec,
    config: &SemConfig,
) -> SoResult<(RamLayout, Vec<usize>)> {
    let base = RamLayout::build(spec, config)?;
    let p = base.p;

    // Topological sort among observed nodes (edges c -> r where A[r, c] exists for r < p, c < p).
    let mut indeg = vec![0usize; p];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); p];
    for slot in &base.slots {
        if slot.kind == RamMatrixKind::A && slot.row < p && slot.col < p {
            adj[slot.col].push(slot.row);
            indeg[slot.row] += 1;
        }
    }
    let mut queue: Vec<usize> = (0..p).filter(|&i| indeg[i] == 0).collect();
    let mut topo = Vec::with_capacity(p);
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        topo.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }
    if topo.len() != p {
        return Err(SoError::InvalidInput(
            "WLSMV Delta parameterization does not support cyclic directed paths among observed ordinal variables".to_owned(),
        ));
    }

    // Re-index free parameters excluding observed residual variances (S, i, i) for i < p.
    let mut new_slots = Vec::with_capacity(base.slots.len());
    let mut new_is_var = Vec::new();
    let mut n_free = 0usize;
    for mut slot in base.slots {
        if slot.kind == RamMatrixKind::S && slot.row == slot.col && slot.row < p {
            slot.free_idx = None;
            slot.fixed_value = None; // Dependent parameter computed dynamically from Delta constraint
        } else if slot.free_idx.is_some() {
            let idx = n_free;
            n_free += 1;
            slot.free_idx = Some(idx);
            new_is_var.push(slot.kind == RamMatrixKind::S && slot.row == slot.col);
        }
        new_slots.push(slot);
    }

    if n_free == 0 {
        return Err(SoError::InvalidInput(
            "WLSMV model has zero free structural/measurement parameters".to_owned(),
        ));
    }

    let layout = RamLayout {
        p: base.p,
        q: base.q,
        m: base.m,
        var_names: base.var_names,
        slots: new_slots,
        n_free,
        is_variance_param: new_is_var,
        latent_anchor: base.latent_anchor,
    };
    Ok((layout, topo))
}

/// Internal Delta-parameterized RAM evaluation bundle `(eval, A, S, obs_resid_vars)`.
type DeltaRamEval = (RamEval, Mat<f64>, Mat<f64>, Vec<f64>);

/// Evaluate Delta-parameterized RAM matrices with dependent $S_{ii}(\theta) = 1 - \[\Sigma_{S_{ii}=0}\]_{ii}$.
fn eval_ram_delta(layout: &RamLayout, topo_obs: &[usize], theta: &[f64]) -> SoResult<DeltaRamEval> {
    let (a, mut s) = layout.assemble_a_s(theta);
    let m = layout.m;
    let p = layout.p;

    let i_minus_a = Mat::from_fn(
        m,
        m,
        |i, j| if i == j { 1.0 - a[(i, j)] } else { -a[(i, j)] },
    );
    let lu = LuSolver::factor(i_minus_a.as_ref())?;
    let b_mat = lu.inverse()?;

    let mut obs_resid_vars = vec![0.0_f64; p];
    // Compute S_{ii} in topological order so every observed ancestor's S_{kk} is finalized.
    for &i in topo_obs {
        // Compute (B S B^T)_{ii} with current S (where S_{ii} == 0).
        let mut explained = 0.0_f64;
        for c in 0..m {
            let b_ic = b_mat[(i, c)];
            if b_ic == 0.0 {
                continue;
            }
            for r in 0..m {
                let s_rc = s[(r, c)];
                if s_rc != 0.0 {
                    explained += b_mat[(i, r)] * s_rc * b_ic;
                }
            }
        }
        let b_ii = b_mat[(i, i)];
        let s_ii = (1.0 - explained) / (b_ii * b_ii);
        if !s_ii.is_finite() || s_ii < 1e-8 {
            return Err(SoError::NumericalInstability(format!(
                "WLSMV Delta residual variance S[{i},{i}] = {s_ii:.3e} became non-positive"
            )));
        }
        s[(i, i)] = s_ii;
        obs_resid_vars[i] = s_ii;
    }

    let bs = mat_mul(b_mat.as_ref(), s.as_ref())?;
    let mut c_mat = mat_mul_t(bs.as_ref(), b_mat.as_ref())?;
    symmetrize(&mut c_mat)?;
    let mut sigma = Mat::from_fn(p, p, |i, j| c_mat[(i, j)]);
    symmetrize(&mut sigma)?;

    Ok((
        RamEval {
            b_mat,
            c_mat,
            sigma,
        },
        a,
        s,
        obs_resid_vars,
    ))
}

struct WlsmvObjective<'a> {
    layout: &'a RamLayout,
    topo_obs: &'a [usize],
    pairs: &'a [(usize, usize)],
    obs_rho: &'a [f64],
    inv_w_diag: &'a [f64],
}

impl ScalarObjective for WlsmvObjective<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let Ok((eval, _, _, _)) = eval_ram_delta(self.layout, self.topo_obs, theta) else {
            return Ok(1e12);
        };
        let mut f = NeumaierSum::new();
        for (idx, &(i, j)) in self.pairs.iter().enumerate() {
            let d = eval.sigma[(i, j)] - self.obs_rho[idx];
            f.add(self.inv_w_diag[idx] * d * d);
        }
        Ok(f.sum())
    }
}

impl DiffObjective for WlsmvObjective<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let p = self.layout.p;
        let m = self.layout.m;
        let (eval, _, _, _) = match eval_ram_delta(self.layout, self.topo_obs, theta) {
            Ok(v) => v,
            Err(_) => {
                grad.fill(0.0);
                return Ok(1e12);
            }
        };

        let mut f = NeumaierSum::new();
        let mut g_sig = Mat::<f64>::zeros(p, p);
        for (idx, &(i, j)) in self.pairs.iter().enumerate() {
            let d = eval.sigma[(i, j)] - self.obs_rho[idx];
            let wi = self.inv_w_diag[idx];
            f.add(wi * d * d);
            // Since F = sum_{i>j} w_ij (Sigma_ij - rho_ij)^2 and tr(G_Sigma dSigma) = 2 sum_{i>j} G_ij dSigma_ij:
            let g_ij = wi * d;
            g_sig[(i, j)] = g_ij;
            g_sig[(j, i)] = g_ij;
        }

        // Exact reverse-topological adjoint for dependent observed variances S_{ii}(theta).
        for &i in self.topo_obs.iter().rev() {
            // Compute (B^T G_Sigma B)_{ii} where G_Sigma acts on top-left p x p.
            let mut g_sii = 0.0_f64;
            for r in 0..p {
                let b_ri = eval.b_mat[(r, i)];
                if b_ri == 0.0 {
                    continue;
                }
                for c in 0..p {
                    let g_rc = g_sig[(r, c)];
                    if g_rc != 0.0 {
                        g_sii += b_ri * g_rc * eval.b_mat[(c, i)];
                    }
                }
            }
            if g_sii != 0.0 {
                let b_ii = eval.b_mat[(i, i)];
                g_sig[(i, i)] -= g_sii / (b_ii * b_ii);
            }
        }

        let (g_a, g_s) = eval_ram_grad_mats(m, p, &eval, g_sig.as_ref())?;
        grad.fill(0.0);
        for slot in &self.layout.slots {
            let Some(idx) = slot.free_idx else {
                continue;
            };
            grad[idx] = match slot.kind {
                RamMatrixKind::A => g_a[(slot.row, slot.col)],
                RamMatrixKind::S => {
                    if slot.row == slot.col {
                        g_s[(slot.row, slot.row)]
                    } else {
                        2.0 * g_s[(slot.row, slot.col)]
                    }
                }
            };
        }
        Ok(f.sum())
    }
}

/// Compute exact Delta-parameterized Jacobian $J_\rho = \frac{\partial \operatorname{vech}_{i>j}(\Sigma(\theta))}{\partial \theta} \in \mathbb{R}^{p^\circ \times t_{\text{corr}}}$.
fn compute_delta_jacobian(layout: &RamLayout, topo_obs: &[usize], eval: &RamEval) -> Mat<f64> {
    let p = layout.p;
    let p_circ = (p * (p - 1)) / 2;
    let mut jac = Mat::<f64>::zeros(p_circ, layout.n_free);

    for slot in &layout.slots {
        let Some(k) = slot.free_idx else {
            continue;
        };
        let mut dm = dsigma_entry(
            p,
            eval.b_mat.as_ref(),
            eval.c_mat.as_ref(),
            slot.kind,
            slot.row,
            slot.col,
        );
        // Forward topological propagation of dependent dS_{ii} = -dSigma_{ii} / B_{ii}^2.
        for &i in topo_obs {
            let d_diag = dm[(i, i)];
            if d_diag != 0.0 {
                let b_ii = eval.b_mat[(i, i)];
                let ds_ii = -d_diag / (b_ii * b_ii);
                for r in 0..p {
                    let b_ri = eval.b_mat[(r, i)];
                    if b_ri == 0.0 {
                        continue;
                    }
                    for c in 0..p {
                        dm[(r, c)] += ds_ii * b_ri * eval.b_mat[(c, i)];
                    }
                }
            }
        }
        let col = vech_strict(dm.as_ref());
        for (r, &v) in col.iter().enumerate() {
            jac[(r, k)] = v;
        }
    }
    jac
}

/// Fit an ordinal Structural Equation Model via `WLSMV` (Delta parameterization +
/// polychoric correlations + Asparouhov–Muthén 2010 mean-and-variance-adjusted $\chi^2$).
///
/// # Errors
///
/// Returns [`SoError`] on invalid/non-ordinal data, under-identified models, cyclic observed
/// paths under Delta parameterization, or optimization failure.
pub fn fit_wlsmv(
    spec: &SemModelSpec,
    data: MatRef<'_, f64>,
    col_names: &[&str],
    config: &SemConfig,
) -> SoResult<WlsmvSemFit> {
    validate_data_mat("SemModel::fit_ordinal (WLSMV)", data, 4, 2)?;
    if data.ncols() != col_names.len() {
        return Err(SoError::DimensionMismatch {
            context: "SemModel::fit_ordinal col_names".to_owned(),
            expected: data.ncols(),
            actual: col_names.len(),
        });
    }
    if config.max_iter == 0 {
        return Err(SoError::InvalidInput(
            "SemConfig::max_iter must be at least 1".to_owned(),
        ));
    }
    validate_positive("SemConfig::tol", config.tol)?;

    let col_order = align_columns(spec, col_names)?;
    let n = data.nrows();
    let p = col_order.len();
    let aligned = Mat::from_fn(n, p, |i, j| data[(i, col_order[j])]);

    // Step 1 & 2: Polychoric correlation matrix & exact joint asymptotic covariance Gamma.
    // Apply zero_add = 0.5 strictly to 2x2 tables with a zero cell (matching lavaan).
    let poly = polychoric_matrix_from_mat(aligned.as_ref(), Some(0.5))?;
    let pairs = strictly_lower_pairs(p);
    let p_circ = pairs.len();

    let (layout, topo_obs) = build_delta_layout(spec, config)?;
    if layout.n_free > p_circ {
        return Err(SoError::SingularMatrix(format!(
            "WLSMV model is not identified: {} free correlation-space parameters exceed {} unique off-diagonal correlations",
            layout.n_free, p_circ
        )));
    }

    let obs_rho = vech_strict(poly.corr.as_ref());
    let inv_w_diag: Vec<f64> = (0..p_circ)
        .map(|i| 1.0 / poly.gamma_corr[(i, i)].max(1e-8))
        .collect();

    let obj = WlsmvObjective {
        layout: &layout,
        topo_obs: &topo_obs,
        pairs: &pairs,
        obs_rho: &obs_rho,
        inv_w_diag: &inv_w_diag,
    };

    // Build initial theta guaranteeing strictly positive Delta residual variances.
    let mut x0 = layout.initial_theta(poly.corr.as_ref(), config.std_lv);
    for (idx, &is_var) in layout.is_variance_param.iter().enumerate() {
        if is_var {
            x0[idx] = x0[idx].clamp(0.1, 0.5);
        } else {
            x0[idx] = x0[idx].clamp(-0.6, 0.6);
        }
    }
    // Scale down loadings/variances if initial guess violates Delta positivity.
    for _ in 0..8 {
        if eval_ram_delta(&layout, &topo_obs, &x0).is_ok() {
            break;
        }
        for v in &mut x0 {
            *v *= 0.5;
        }
    }

    let bound_pairs: Vec<(Option<f64>, Option<f64>)> = layout
        .is_variance_param
        .iter()
        .map(|&is_var| {
            if is_var {
                (Some(1e-6), None)
            } else {
                (None, None)
            }
        })
        .collect();
    let bounds = Bounds::new(bound_pairs)?;
    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: config.max_iter,
            grad_tol: config.tol,
            f_tol: 1e-14,
            x_tol: 1e-13,
        },
        memory: 15,
        ..LbfgsConfig::default()
    };

    let opt = minimize_lbfgs_b(&obj, &x0, &bounds, &lbfgs_cfg)?;
    let theta_hat = opt.x;
    let (eval, ram_a, ram_s, obs_resid_vars) = eval_ram_delta(&layout, &topo_obs, &theta_hat)?;

    let mut f_dwls = NeumaierSum::new();
    for (idx, &(i, j)) in pairs.iter().enumerate() {
        let d = eval.sigma[(i, j)] - obs_rho[idx];
        f_dwls.add(inv_w_diag[idx] * d * d);
    }
    let discrepancy = f_dwls.sum().max(0.0);

    // Exact Jacobian J_rho and local identification check.
    let jac = compute_delta_jacobian(&layout, &topo_obs, &eval);
    let jac_rank = equilibrated_col_rank(jac.as_ref())?;
    if jac_rank < layout.n_free {
        return Err(SoError::SingularMatrix(format!(
            "WLSMV model is not locally identified: Jacobian rank ({jac_rank}) < {} free parameters",
            layout.n_free
        )));
    }

    // W^{-1} J_rho, bread B_rho = (J^T W^{-1} J)^{-1}, and robust sandwich VCOV.
    let winv_j = Mat::from_fn(p_circ, layout.n_free, |r, c| inv_w_diag[r] * jac[(r, c)]);
    let mut j_winv_j = mat_mul(jac.as_ref().transpose(), winv_j.as_ref())?;
    symmetrize(&mut j_winv_j)?;
    let bread = invert_symmetric_spd(j_winv_j.as_ref(), "WLSMV bread matrix")?;

    let gamma_winv_j = mat_mul(poly.gamma_corr.as_ref(), winv_j.as_ref())?;
    let meat = mat_mul(winv_j.as_ref().transpose(), gamma_winv_j.as_ref())?;
    let tmp = mat_mul(bread.as_ref(), meat.as_ref())?;
    let mut param_vcov = mat_mul(tmp.as_ref(), bread.as_ref())?;
    let nf = n as f64;
    mat_scal_in_place(1.0 / nf, param_vcov.as_mut())?;
    symmetrize(&mut param_vcov)?;

    // Asparouhov-Muthen (2010) scaled-shifted WLSMV test statistic.
    let df = p_circ - layout.n_free;
    let naive_chi2 = (nf * discrepancy).max(0.0);
    let (a_scale, b_shift, wlsmv_chi2, wlsmv_p, mv_df, mv_chi2) = if df > 0 {
        // U_{rho,rho} = W^{-1} - W^{-1} J B J^T W^{-1}
        let wjb = mat_mul(winv_j.as_ref(), bread.as_ref())?;
        let proj = mat_mul_t(wjb.as_ref(), winv_j.as_ref())?;
        let mut u_mat = Mat::from_fn(p_circ, p_circ, |r, c| {
            let w_rc = if r == c { inv_w_diag[r] } else { 0.0 };
            w_rc - proj[(r, c)]
        });
        symmetrize(&mut u_mat)?;
        let m_ug = mat_mul(u_mat.as_ref(), poly.gamma_corr.as_ref())?;
        let mut t1 = 0.0_f64;
        for i in 0..p_circ {
            t1 += m_ug[(i, i)];
        }
        let mut t2 = 0.0_f64;
        for i in 0..p_circ {
            for j in 0..p_circ {
                t2 += m_ug[(i, j)] * m_ug[(j, i)];
            }
        }
        let d_f = df as f64;
        let t1_pos = t1.max(1e-12);
        let t2_pos = t2.max(1e-12);
        let a = (d_f / t2_pos).sqrt();
        // Mandatory clamp against -1e-15 rounding when M_UG has equal eigenvalues.
        let b = (d_f - a * t1_pos).max(0.0);
        let t_wlsmv = (a * naive_chi2 + b).max(0.0);
        let p_wlsmv = ChiSquared::new(d_f)?.sf(t_wlsmv).clamp(0.0, 1.0);
        let df_star = (t1_pos * t1_pos) / t2_pos;
        let t_mv = (t1_pos / t2_pos) * naive_chi2;
        (a, b, t_wlsmv, p_wlsmv, df_star, t_mv)
    } else {
        (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    };

    // Baseline independence model (rho_0 = 0, d_0 = p_circ, U_0 = W^{-1}).
    let baseline_df = p_circ;
    let mut f_base = NeumaierSum::new();
    for (idx, &r_obs) in obs_rho.iter().enumerate() {
        f_base.add(inv_w_diag[idx] * r_obs * r_obs);
    }
    let naive_base_chi2 = (nf * f_base.sum()).max(0.0);
    let baseline_chi2 = if baseline_df > 0 {
        let m0 = Mat::from_fn(p_circ, p_circ, |r, c| {
            inv_w_diag[r] * poly.gamma_corr[(r, c)]
        });
        let mut t1_0 = 0.0_f64;
        let mut t2_0 = 0.0_f64;
        for i in 0..p_circ {
            t1_0 += m0[(i, i)];
            for j in 0..p_circ {
                t2_0 += m0[(i, j)] * m0[(j, i)];
            }
        }
        let d0 = baseline_df as f64;
        let a0 = (d0 / t2_0.max(1e-12)).sqrt();
        let b0 = (d0 - a0 * t1_0.max(1e-12)).max(0.0);
        (a0 * naive_base_chi2 + b0).max(0.0)
    } else {
        0.0
    };

    // WLSMV fit indices (CFI, TLI, RMSEA, SRMR).
    let num_cfi = (wlsmv_chi2 - (df as f64)).max(0.0);
    let den_cfi = (baseline_chi2 - (baseline_df as f64)).max(num_cfi);
    let cfi = if den_cfi > 0.0 {
        (1.0 - num_cfi / den_cfi).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let tli = if df == 0 || baseline_df == 0 {
        1.0
    } else {
        let r0 = baseline_chi2 / (baseline_df as f64);
        let rm = wlsmv_chi2 / (df as f64);
        if (r0 - 1.0).abs() > 1e-12 {
            (r0 - rm) / (r0 - 1.0)
        } else {
            1.0
        }
    };
    let rmsea = if df > 0 {
        (num_cfi / ((df as f64) * nf)).sqrt()
    } else {
        0.0
    };
    let (rmsea_ci_lower, rmsea_ci_upper) = rmsea_ci_90(wlsmv_chi2, df, n);

    let mut srmr_ss = 0.0_f64;
    for &(i, j) in &pairs {
        let e = poly.corr[(i, j)] - eval.sigma[(i, j)];
        srmr_ss += e * e;
    }
    let srmr = if p_circ > 0 {
        (srmr_ss / (p_circ as f64)).sqrt()
    } else {
        0.0
    };

    // Parameter table (including dependent observed residual variances as fixed rows).
    let model_sd: Vec<f64> = (0..layout.m)
        .map(|i| eval.c_mat[(i, i)].max(1e-30).sqrt())
        .collect();
    let mut params = Vec::with_capacity(layout.slots.len());
    for slot in &layout.slots {
        let (estimate, free, std_error, z_value, p_val) = match slot.free_idx {
            Some(idx) => {
                let est = theta_hat[idx];
                let se = param_vcov[(idx, idx)].max(0.0).sqrt();
                let z = if se > 0.0 { est / se } else { 0.0 };
                let pv = if se > 0.0 {
                    (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                (est, true, se, z, pv)
            }
            None => {
                let val = if slot.kind == RamMatrixKind::S && slot.row == slot.col && slot.row < p {
                    obs_resid_vars[slot.row]
                } else {
                    slot.fixed_value.unwrap_or(0.0)
                };
                (val, false, 0.0, 0.0, 1.0)
            }
        };
        let std_all = match slot.kind {
            RamMatrixKind::A => estimate * model_sd[slot.col] / model_sd[slot.row],
            RamMatrixKind::S => estimate / (model_sd[slot.row] * model_sd[slot.col]),
        };
        params.push(SemParamEstimate {
            lhs: slot.lhs.clone(),
            op: slot.op,
            rhs: slot.rhs.clone(),
            free,
            param_index: slot.free_idx,
            estimate,
            std_error,
            z_value,
            p_value: p_val,
            std_all,
        });
    }

    let sem_fit = SemFit {
        n_obs: n,
        n_observed: p,
        n_latent: layout.q,
        n_free_params: layout.n_free,
        estimator: SemEstimator::Wlsmv,
        se_kind: SemSeKind::Robust,
        observed_vars: spec.observed_vars.clone(),
        latent_vars: spec.latent_vars.clone(),
        params,
        free_theta: theta_hat,
        param_vcov,
        sample_cov: poly.corr.clone(),
        implied_cov: eval.sigma,
        ram_a,
        ram_s,
        discrepancy,
        fit_indices: SemFitIndices {
            chi2: naive_chi2,
            df,
            p_value: if df > 0 {
                ChiSquared::new(df as f64)?.sf(naive_chi2).clamp(0.0, 1.0)
            } else {
                1.0
            },
            baseline_chi2,
            baseline_df,
            cfi,
            tli,
            rmsea,
            rmsea_ci_lower,
            rmsea_ci_upper,
            srmr,
            log_likelihood: f64::NAN,
            aic: f64::NAN,
            bic: f64::NAN,
            sb_scaling_factor: Some(1.0 / a_scale.max(1e-12)),
            sb_chi2: Some(wlsmv_chi2),
            sb_p_value: Some(wlsmv_p),
        },
        modification_indices: Vec::new(),
        converged: opt.converged,
        iterations: opt.iterations,
    };

    Ok(WlsmvSemFit {
        sem_fit,
        thresholds: poly.thresholds,
        polychoric_corr: poly.corr,
        gamma_corr: poly.gamma_corr,
        naive_chi2,
        shift_scale_a: a_scale,
        shift_b: b_shift,
        wlsmv_chi2,
        wlsmv_p_value: wlsmv_p,
        mv_df,
        mv_chi2,
    })
}

// ============================================================================
// Missing-Data FIML (Pattern-Sufficient RAM + SQUAREM H1 Saturated Baseline)
// ============================================================================

struct MissingPattern {
    obs_idx: Vec<usize>,
    miss_idx: Vec<usize>,
    n_g: usize,
    weight: f64,
    mean: Vec<f64>,
    cov_ml: Mat<f64>,
}

/// Group rows into exact missingness-pattern sufficient statistics `(n_g, y_bar_g, S_g)`.
fn build_missing_patterns(aligned: MatRef<'_, f64>) -> SoResult<(Vec<MissingPattern>, usize)> {
    let n = aligned.nrows();
    let p = aligned.ncols();
    let mut groups: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();

    for i in 0..n {
        let mut obs = Vec::with_capacity(p);
        for j in 0..p {
            let v = aligned[(i, j)];
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("data column {j}"),
                    index: i,
                });
            }
            if !v.is_nan() {
                obs.push(j);
            }
        }
        if obs.is_empty() {
            return Err(SoError::InvalidInput(format!(
                "SemMissing::Fiml rejected all-NaN observation at row {i}"
            )));
        }
        groups.entry(obs).or_default().push(i);
    }

    let nf = n as f64;
    let mut patterns = Vec::with_capacity(groups.len());
    let mut total_obs_entries = 0usize;

    for (obs_idx, rows) in groups {
        let pg = obs_idx.len();
        let ng = rows.len();
        let ng_f = ng as f64;
        total_obs_entries += ng * pg;

        let mut is_obs = vec![false; p];
        for &j in &obs_idx {
            is_obs[j] = true;
        }
        let miss_idx: Vec<usize> = (0..p).filter(|&j| !is_obs[j]).collect();

        let mut mean = vec![0.0_f64; pg];
        for (a, &col) in obs_idx.iter().enumerate() {
            let mut s = NeumaierSum::new();
            for &r in &rows {
                s.add(aligned[(r, col)]);
            }
            mean[a] = s.sum() / ng_f;
        }

        let mut cov_ml = Mat::<f64>::zeros(pg, pg);
        if ng > 1 {
            for &r in &rows {
                for a in 0..pg {
                    let da = aligned[(r, obs_idx[a])] - mean[a];
                    for b in 0..=a {
                        let db = aligned[(r, obs_idx[b])] - mean[b];
                        cov_ml[(a, b)] += da * db;
                    }
                }
            }
            for a in 0..pg {
                for b in 0..=a {
                    let v = cov_ml[(a, b)] / ng_f;
                    cov_ml[(a, b)] = v;
                    cov_ml[(b, a)] = v;
                }
            }
        }

        patterns.push(MissingPattern {
            obs_idx,
            miss_idx,
            n_g: ng,
            weight: ng_f / nf,
            mean,
            cov_ml,
        });
    }

    Ok((patterns, total_obs_entries))
}

/// Evaluate exact Gaussian FIML log-likelihood for arbitrary `(mu, sigma)` over patterns.
fn eval_fiml_gaussian_ll(
    patterns: &[MissingPattern],
    mu: &[f64],
    sigma: MatRef<'_, f64>,
    n: usize,
    total_obs_entries: usize,
) -> SoResult<f64> {
    let mut f_sum = NeumaierSum::new();
    for pat in patterns {
        let pg = pat.obs_idx.len();
        let sig_oo = Mat::from_fn(pg, pg, |a, b| sigma[(pat.obs_idx[a], pat.obs_idx[b])]);
        let chol = CholeskySolver::factor(sig_oo.as_ref())?;
        let omega = chol.inverse()?;
        let mut d = vec![0.0_f64; pg];
        for (a, &col) in pat.obs_idx.iter().enumerate() {
            d[a] = pat.mean[a] - mu[col];
        }
        let mut tr_term = 0.0_f64;
        for a in 0..pg {
            for b in 0..pg {
                tr_term += omega[(a, b)] * (pat.cov_ml[(a, b)] + d[a] * d[b]);
            }
        }
        f_sum.add(pat.weight * (chol.log_det() + tr_term));
    }
    let nf = n as f64;
    let ll = -0.5 * (nf * f_sum.sum() + (total_obs_entries as f64) * (2.0 * PI).ln());
    Ok(ll)
}

/// Single $O(G p^3)$ EM step for saturated $H_1$ $(\mu, \Sigma)$ under missingness patterns.
fn h1_em_step(
    patterns: &[MissingPattern],
    mu: &[f64],
    sigma: MatRef<'_, f64>,
) -> SoResult<(Vec<f64>, Mat<f64>)> {
    let p = mu.len();
    let mut t1 = vec![0.0_f64; p];
    let mut t2 = Mat::<f64>::zeros(p, p);

    for pat in patterns {
        let pg = pat.obs_idx.len();
        let mg = pat.miss_idx.len();
        let wg = pat.weight;

        let mut y_tilde = vec![0.0_f64; p];
        for (a, &col) in pat.obs_idx.iter().enumerate() {
            y_tilde[col] = pat.mean[a];
        }

        let mut s_tilde = Mat::<f64>::zeros(p, p);
        for (a, &ca) in pat.obs_idx.iter().enumerate() {
            for (b, &cb) in pat.obs_idx.iter().enumerate() {
                s_tilde[(ca, cb)] = pat.cov_ml[(a, b)];
            }
        }

        if mg > 0 {
            let sig_oo = Mat::from_fn(pg, pg, |a, b| sigma[(pat.obs_idx[a], pat.obs_idx[b])]);
            let chol = CholeskySolver::factor(sig_oo.as_ref())?;
            let sig_om = Mat::from_fn(pg, mg, |a, b| sigma[(pat.obs_idx[a], pat.miss_idx[b])]);
            let k_t = chol.solve_mat(sig_om.as_ref())?; // pg x mg = Sigma_OO^{-1} Sigma_OM
            let k_g = k_t.as_ref().transpose(); // mg x pg = Sigma_MO Sigma_OO^{-1}

            let d_o: Vec<f64> = pat
                .obs_idx
                .iter()
                .enumerate()
                .map(|(a, &col)| pat.mean[a] - mu[col])
                .collect();
            let shift = mat_vec_mul(k_g, &d_o)?;
            for (a, &col) in pat.miss_idx.iter().enumerate() {
                y_tilde[col] = mu[col] + shift[a];
            }

            let s_mo = mat_mul(k_g, pat.cov_ml.as_ref())?; // mg x pg
            let k_s_kt = mat_mul(s_mo.as_ref(), k_t.as_ref())?; // mg x mg
            let k_sig_om = mat_mul(k_g, sig_om.as_ref())?; // mg x mg

            for (a, &ma) in pat.miss_idx.iter().enumerate() {
                for (b, &ob) in pat.obs_idx.iter().enumerate() {
                    let v = s_mo[(a, b)];
                    s_tilde[(ma, ob)] = v;
                    s_tilde[(ob, ma)] = v;
                }
                for (b, &mb) in pat.miss_idx.iter().enumerate() {
                    let delta = sigma[(ma, mb)] - k_sig_om[(a, b)];
                    s_tilde[(ma, mb)] = k_s_kt[(a, b)] + delta;
                }
            }
        }

        for i in 0..p {
            t1[i] += wg * y_tilde[i];
            for j in 0..=i {
                t2[(i, j)] += wg * (s_tilde[(i, j)] + y_tilde[i] * y_tilde[j]);
            }
        }
    }

    let mut sigma_new = Mat::<f64>::zeros(p, p);
    for i in 0..p {
        for j in 0..=i {
            let v = t2[(i, j)] - t1[i] * t1[j];
            sigma_new[(i, j)] = v;
            sigma_new[(j, i)] = v;
        }
    }
    symmetrize(&mut sigma_new)?;
    Ok((t1, sigma_new))
}

/// Pack `(mu, lower_triangle(sigma))` into a flat vector for SQUAREM acceleration.
fn pack_h1(mu: &[f64], sigma: MatRef<'_, f64>) -> Vec<f64> {
    let p = mu.len();
    let mut v = Vec::with_capacity(p + (p * (p + 1)) / 2);
    v.extend_from_slice(mu);
    for j in 0..p {
        for i in j..p {
            v.push(sigma[(i, j)]);
        }
    }
    v
}

/// Unpack flat vector into `(mu, sigma)` verifying strict SPD of `sigma`.
fn unpack_h1_checked(v: &[f64], p: usize) -> Option<(Vec<f64>, Mat<f64>)> {
    let mu = v[..p].to_vec();
    let mut sigma = Mat::<f64>::zeros(p, p);
    let mut idx = p;
    for j in 0..p {
        for i in j..p {
            let val = v[idx];
            if !val.is_finite() {
                return None;
            }
            sigma[(i, j)] = val;
            sigma[(j, i)] = val;
            idx += 1;
        }
    }
    if CholeskySolver::factor(sigma.as_ref()).is_err() {
        return None;
    }
    Some((mu, sigma))
}

/// Fit saturated $H_1$ $(\hat{\mu}_{H_1}, \hat{\Sigma}_{H_1})$ via $O(G p^3)$ pattern-grouped
/// SQUAREM EM to $|\Delta \ell_{H_1}| \le 10^{-12}$.
fn fit_saturated_h1_em(
    patterns: &[MissingPattern],
    init_mu: &[f64],
    init_var: &[f64],
    n: usize,
    total_obs_entries: usize,
) -> SoResult<(Vec<f64>, Mat<f64>, f64)> {
    let p = init_mu.len();
    let mut mu = init_mu.to_vec();
    let mut sigma = Mat::<f64>::zeros(p, p);
    for j in 0..p {
        sigma[(j, j)] = init_var[j].max(1e-6);
    }

    let mut cur_ll = eval_fiml_gaussian_ll(patterns, &mu, sigma.as_ref(), n, total_obs_entries)?;

    for _ in 0..500 {
        let (mu1, sig1) = h1_em_step(patterns, &mu, sigma.as_ref())?;
        let (mu2, sig2) = h1_em_step(patterns, &mu1, sig1.as_ref())?;

        let ll2 = eval_fiml_gaussian_ll(patterns, &mu2, sig2.as_ref(), n, total_obs_entries)?;
        let mut next_mu = mu2.clone();
        let mut next_sig = sig2.clone();
        let mut next_ll = ll2;

        // Varadhan-Roland SQUAREM extrapolation with strict SPD & monotone ll_H1 fallback.
        let x0 = pack_h1(&mu, sigma.as_ref());
        let x1 = pack_h1(&mu1, sig1.as_ref());
        let x2 = pack_h1(&mu2, sig2.as_ref());
        let mut r_sq = 0.0_f64;
        let mut v_sq = 0.0_f64;
        let mut r_vec = vec![0.0_f64; x0.len()];
        let mut v_vec = vec![0.0_f64; x0.len()];
        for i in 0..x0.len() {
            let ri = x1[i] - x0[i];
            let vi = (x2[i] - x1[i]) - ri;
            r_vec[i] = ri;
            v_vec[i] = vi;
            r_sq += ri * ri;
            v_sq += vi * vi;
        }
        if v_sq > 1e-24 && r_sq > 1e-24 {
            let alpha_sq = -((r_sq / v_sq).sqrt().clamp(1.0, 25.0));
            let mut x_prop = vec![0.0_f64; x0.len()];
            for i in 0..x0.len() {
                x_prop[i] = x0[i] - 2.0 * alpha_sq * r_vec[i] + alpha_sq * alpha_sq * v_vec[i];
            }
            if let Some((mp, sp)) = unpack_h1_checked(&x_prop, p)
                && let Ok((ms, ss)) = h1_em_step(patterns, &mp, sp.as_ref())
                && let Ok(lls) =
                    eval_fiml_gaussian_ll(patterns, &ms, ss.as_ref(), n, total_obs_entries)
                && lls.is_finite()
                && lls >= ll2 - 1e-12
            {
                next_mu = ms;
                next_sig = ss;
                next_ll = lls;
            }
        }

        let delta = (next_ll - cur_ll).abs();
        mu = next_mu;
        sigma = next_sig;
        cur_ll = next_ll;
        if delta <= 1e-12 * (1.0 + cur_ll.abs()) {
            break;
        }
    }

    Ok((mu, sigma, cur_ll))
}

struct FimlObjective<'a> {
    layout: &'a RamLayout,
    patterns: &'a [MissingPattern],
}

impl FimlObjective<'_> {
    fn eval_f_and_grad(&self, params: &[f64], grad: Option<&mut [f64]>) -> SoResult<f64> {
        let p = self.layout.p;
        let m = self.layout.m;
        let alpha_obs = &params[..p];
        let theta_cov = &params[p..];

        let eval = eval_ram(self.layout, theta_cov)?;
        // v_alpha = B [alpha_obs; 0] in R^m, mu = (v_alpha)_{0..p}.
        let mut v_alpha = vec![0.0_f64; m];
        for r in 0..m {
            let mut s = 0.0_f64;
            for (c, &ac) in alpha_obs.iter().enumerate() {
                s += eval.b_mat[(r, c)] * ac;
            }
            v_alpha[r] = s;
        }
        let mu = &v_alpha[..p];

        let mut f_sum = NeumaierSum::new();
        let need_grad = grad.is_some();
        let mut g_mu = vec![0.0_f64; p];
        let mut g_sig = Mat::<f64>::zeros(p, p);

        for pat in self.patterns {
            let pg = pat.obs_idx.len();
            let sig_oo = Mat::from_fn(pg, pg, |a, b| eval.sigma[(pat.obs_idx[a], pat.obs_idx[b])]);
            let chol = CholeskySolver::factor(sig_oo.as_ref())?;
            let omega = chol.inverse()?;
            let mut d = vec![0.0_f64; pg];
            for (a, &col) in pat.obs_idx.iter().enumerate() {
                d[a] = pat.mean[a] - mu[col];
            }
            let m_g = Mat::from_fn(pg, pg, |a, b| pat.cov_ml[(a, b)] + d[a] * d[b]);
            let mut tr_term = 0.0_f64;
            for a in 0..pg {
                for b in 0..pg {
                    tr_term += omega[(a, b)] * m_g[(a, b)];
                }
            }
            f_sum.add(pat.weight * (chol.log_det() + tr_term));

            if need_grad {
                let omega_d = mat_vec_mul(omega.as_ref(), &d)?;
                for (a, &col) in pat.obs_idx.iter().enumerate() {
                    g_mu[col] += -2.0 * pat.weight * omega_d[a];
                }
                let diff = mat_sub(sig_oo.as_ref(), m_g.as_ref())?;
                let tmp = mat_mul(omega.as_ref(), diff.as_ref())?;
                let g_oo = mat_mul(tmp.as_ref(), omega.as_ref())?;
                for (a, &ca) in pat.obs_idx.iter().enumerate() {
                    for (b, &cb) in pat.obs_idx.iter().enumerate() {
                        g_sig[(ca, cb)] += pat.weight * g_oo[(a, b)];
                    }
                }
            }
        }

        if let Some(g_out) = grad {
            symmetrize(&mut g_sig)?;
            let (mut g_a, g_s) = eval_ram_grad_mats(m, p, &eval, g_sig.as_ref())?;

            // u_mu = B^T F^T g_mu in R^m.
            let mut u_mu = vec![0.0_f64; m];
            for c in 0..m {
                let mut s = 0.0_f64;
                for (r, &gr) in g_mu.iter().enumerate() {
                    s += eval.b_mat[(r, c)] * gr;
                }
                u_mu[c] = s;
            }

            // Mean-path chain rule: G_A[(r, c)] += u_mu[r] * v_alpha[c] (since d mu = F B (dA) v_alpha).
            for r in 0..m {
                let ur = u_mu[r];
                if ur != 0.0 {
                    for (c, &vc) in v_alpha.iter().enumerate() {
                        g_a[(r, c)] += ur * vc;
                    }
                }
            }

            g_out.fill(0.0);
            g_out[..p].copy_from_slice(&u_mu[..p]);
            for slot in &self.layout.slots {
                let Some(idx) = slot.free_idx else {
                    continue;
                };
                g_out[p + idx] = match slot.kind {
                    RamMatrixKind::A => g_a[(slot.row, slot.col)],
                    RamMatrixKind::S => {
                        if slot.row == slot.col {
                            g_s[(slot.row, slot.row)]
                        } else {
                            2.0 * g_s[(slot.row, slot.col)]
                        }
                    }
                };
            }
        }

        Ok(f_sum.sum())
    }
}

impl ScalarObjective for FimlObjective<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        self.eval_f_and_grad(params, None).or(Ok(1e12))
    }
}

impl DiffObjective for FimlObjective<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        match self.eval_f_and_grad(params, Some(grad)) {
            Ok(v) => Ok(v),
            Err(_) => {
                grad.fill(0.0);
                Ok(1e12)
            }
        }
    }
}

/// Fit a Structural Equation Model with missing data (`NaN`) via Full Information Maximum
/// Likelihood (`SemMissing::Fiml`).
///
/// # Errors
///
/// Returns [`SoError`] on all-`NaN` rows, infinite inputs, under-identified models, or
/// optimization failure.
pub fn fit_fiml(
    spec: &SemModelSpec,
    data: MatRef<'_, f64>,
    col_names: &[&str],
    config: &SemConfig,
) -> SoResult<FimlSemFit> {
    if data.nrows() < 3 {
        return Err(SoError::InsufficientObservations {
            context: "SemModel::fit_fiml".to_owned(),
            required: 3,
            actual: data.nrows(),
        });
    }
    if data.ncols() != col_names.len() {
        return Err(SoError::DimensionMismatch {
            context: "SemModel::fit_fiml col_names".to_owned(),
            expected: data.ncols(),
            actual: col_names.len(),
        });
    }
    if config.max_iter == 0 {
        return Err(SoError::InvalidInput(
            "SemConfig::max_iter must be at least 1".to_owned(),
        ));
    }
    validate_positive("SemConfig::tol", config.tol)?;

    let col_order = align_columns(spec, col_names)?;
    let n = data.nrows();
    let p = col_order.len();
    let aligned = Mat::from_fn(n, p, |i, j| data[(i, col_order[j])]);

    let layout = RamLayout::build(spec, config)?;
    let p_star = (p * (p + 1)) / 2;
    if layout.n_free > p_star {
        return Err(SoError::SingularMatrix(format!(
            "FIML SEM model is not identified: {} free covariance parameters exceed {} unique moments",
            layout.n_free, p_star
        )));
    }

    // Column-wise observed means, ML variances, and closed-form independence H_base log-lik.
    let mut col_means = vec![0.0_f64; p];
    let mut col_vars = vec![0.0_f64; p];
    let mut base_ll = NeumaierSum::new();
    for j in 0..p {
        let mut s = NeumaierSum::new();
        let mut cnt = 0usize;
        for i in 0..n {
            let v = aligned[(i, j)];
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: format!("data column {j}"),
                    index: i,
                });
            }
            if !v.is_nan() {
                s.add(v);
                cnt += 1;
            }
        }
        if cnt < 2 {
            return Err(SoError::InsufficientObservations {
                context: format!("SemModel::fit_fiml observed entries in column {j}"),
                required: 2,
                actual: cnt,
            });
        }
        let mu_j = s.sum() / (cnt as f64);
        col_means[j] = mu_j;
        let mut ss = NeumaierSum::new();
        for i in 0..n {
            let v = aligned[(i, j)];
            if !v.is_nan() {
                let d = v - mu_j;
                ss.add(d * d);
            }
        }
        let var_j = ss.sum() / (cnt as f64);
        if !var_j.is_finite() || var_j <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "SemModel::fit_fiml column {j} has zero variance among observed entries"
            )));
        }
        col_vars[j] = var_j;
        base_ll.add(-0.5 * (cnt as f64) * ((2.0 * PI * var_j).ln() + 1.0));
    }
    let baseline_log_likelihood = base_ll.sum();

    // Power-of-two per-indicator equilibration (0-ULP mantissa preservation).
    let mut fixed_nonzero_latent_var = vec![false; layout.m];
    for slot in &layout.slots {
        if slot.kind == RamMatrixKind::S
            && slot.row == slot.col
            && slot.row >= p
            && slot.fixed_value.is_some_and(|v| v != 0.0)
        {
            fixed_nonzero_latent_var[slot.row] = true;
        }
    }
    let mut var_scales = vec![1.0_f64; layout.m];
    let mut sum_ln = 0.0_f64;
    for j in 0..p {
        let sj = exact_pow2_scale(col_vars[j].sqrt());
        var_scales[j] = sj;
        sum_ln += sj.ln();
    }
    let geom_d = exact_pow2_scale((sum_ln / (p as f64)).exp());
    for l in p..layout.m {
        var_scales[l] = if fixed_nonzero_latent_var[l] {
            1.0
        } else if let Some(&obs_idx) = layout.latent_anchor.get(&l) {
            var_scales[obs_idx]
        } else {
            geom_d
        };
    }

    let aligned_eq = Mat::from_fn(n, p, |i, j| {
        let v = aligned[(i, j)];
        if v.is_nan() { v } else { v / var_scales[j] }
    });
    let col_means_eq: Vec<f64> = (0..p).map(|j| col_means[j] / var_scales[j]).collect();
    let col_vars_eq: Vec<f64> = (0..p)
        .map(|j| col_vars[j] / (var_scales[j] * var_scales[j]))
        .collect();

    let (patterns_eq, total_obs_entries) = build_missing_patterns(aligned_eq.as_ref())?;
    let n_patterns = patterns_eq.len();

    // Saturated H_1 EM in equilibrated units.
    let (h1_mu_eq, h1_cov_eq, h1_ll_eq) = fit_saturated_h1_em(
        &patterns_eq,
        &col_means_eq,
        &col_vars_eq,
        n,
        total_obs_entries,
    )?;

    // Build equilibrated RAM layout.
    let mut layout_eq = RamLayout {
        p: layout.p,
        q: layout.q,
        m: layout.m,
        var_names: layout.var_names.clone(),
        slots: layout.slots.clone(),
        n_free: layout.n_free,
        is_variance_param: layout.is_variance_param.clone(),
        latent_anchor: layout.latent_anchor.clone(),
    };
    let mut free_scales = vec![1.0_f64; layout.n_free];
    for slot in &mut layout_eq.slots {
        let sc = match slot.kind {
            RamMatrixKind::A => var_scales[slot.row] / var_scales[slot.col],
            RamMatrixKind::S => var_scales[slot.row] * var_scales[slot.col],
        };
        if let Some(fv) = slot.fixed_value {
            slot.fixed_value = Some(fv / sc);
        }
        if let Some(idx) = slot.free_idx {
            free_scales[idx] = sc;
        }
    }

    let obj = FimlObjective {
        layout: &layout_eq,
        patterns: &patterns_eq,
    };

    // Initial parameters: [alpha_obs_eq, theta_cov_eq].
    let theta_cov_0 = layout_eq.initial_theta(h1_cov_eq.as_ref(), config.std_lv);
    let mut x0 = Vec::with_capacity(p + layout.n_free);
    x0.extend_from_slice(&h1_mu_eq);
    x0.extend_from_slice(&theta_cov_0);

    let min_var_eq = (0..p)
        .map(|i| h1_cov_eq[(i, i)])
        .fold(f64::INFINITY, f64::min)
        .clamp(1e-12, 1.0);
    let var_lb = (1e-8 * min_var_eq).max(1e-15);
    let mut bound_pairs = Vec::with_capacity(p + layout.n_free);
    for _ in 0..p {
        bound_pairs.push((None, None));
    }
    for &is_var in &layout_eq.is_variance_param {
        bound_pairs.push(if is_var {
            (Some(var_lb), None)
        } else {
            (None, None)
        });
    }
    let bounds = Bounds::new(bound_pairs)?;
    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: config.max_iter,
            grad_tol: config.tol,
            f_tol: 1e-14,
            x_tol: 1e-13,
        },
        memory: 15,
        ..LbfgsConfig::default()
    };

    let opt = minimize_lbfgs_b(&obj, &x0, &bounds, &lbfgs_cfg)?;
    let params_eq = opt.x;
    let alpha_obs_eq = &params_eq[..p];
    let theta_eq = &params_eq[p..];

    let f_val = obj.eval_f_and_grad(&params_eq, None)?;
    let nf = n as f64;
    let ll_model_eq = -0.5 * (nf * f_val + (total_obs_entries as f64) * (2.0 * PI).ln());

    // Exact log-Jacobian shift from equilibrated back to original units:
    // sum_{i=1}^N sum_{j in O_i} -ln(var_scales[j]).
    let mut log_jac_shift = 0.0_f64;
    for pat in &patterns_eq {
        let mut s_pat = 0.0_f64;
        for &j in &pat.obs_idx {
            s_pat += var_scales[j].ln();
        }
        log_jac_shift -= (pat.n_g as f64) * s_pat;
    }
    let log_likelihood = ll_model_eq + log_jac_shift;
    let h1_log_likelihood = h1_ll_eq + log_jac_shift;

    // Observed Hessian SEs via central differences of exact analytical gradient.
    let d_all = p + layout.n_free;
    let mut hess = Mat::<f64>::zeros(d_all, d_all);
    let mut work = params_eq.clone();
    let mut g_plus = vec![0.0_f64; d_all];
    let mut g_minus = vec![0.0_f64; d_all];
    for j in 0..d_all {
        let h = 1e-6 * params_eq[j].abs().max(1.0);
        work[j] = params_eq[j] + h;
        let _ = obj.eval_f_and_grad(&work, Some(&mut g_plus))?;
        work[j] = params_eq[j] - h;
        let _ = obj.eval_f_and_grad(&work, Some(&mut g_minus))?;
        work[j] = params_eq[j];
        for i in 0..d_all {
            hess[(i, j)] = (g_plus[i] - g_minus[i]) / (2.0 * h);
        }
    }
    symmetrize(&mut hess)?;
    // I_obs = (N / 2) * nabla^2 F_FIML.
    mat_scal_in_place(0.5 * nf, hess.as_mut())?;
    symmetrize(&mut hess)?;

    let full_vcov_eq = match invert_symmetric_spd(hess.as_ref(), "FIML observed information") {
        Ok(inv) => inv,
        Err(_) => {
            let eig = SymEigSolver::factor(hess.as_ref())?;
            let (pinv, _) = eig.psd_pinv_with_rank((d_all as f64) * 1e-12)?;
            pinv
        }
    };

    // Unscale all quantities back to original units.
    let eval_eq = eval_ram(&layout_eq, theta_eq)?;
    let (ram_a_eq, ram_s_eq) = layout_eq.assemble_a_s(theta_eq);

    let intercepts: Vec<f64> = (0..p).map(|j| alpha_obs_eq[j] * var_scales[j]).collect();
    let intercept_std_errors: Vec<f64> = (0..p)
        .map(|j| full_vcov_eq[(j, j)].max(0.0).sqrt() * var_scales[j])
        .collect();
    let mut implied_means = vec![0.0_f64; p];
    for r in 0..p {
        let mut s = 0.0_f64;
        for (c, &ac) in alpha_obs_eq.iter().enumerate() {
            s += eval_eq.b_mat[(r, c)] * ac;
        }
        implied_means[r] = s * var_scales[r];
    }

    let theta_hat: Vec<f64> = theta_eq
        .iter()
        .zip(free_scales.iter())
        .map(|(&th, &sc)| th * sc)
        .collect();
    let mut param_vcov = Mat::from_fn(layout.n_free, layout.n_free, |i, j| {
        full_vcov_eq[(p + i, p + j)] * free_scales[i] * free_scales[j]
    });
    symmetrize(&mut param_vcov)?;

    let h1_means: Vec<f64> = (0..p).map(|j| h1_mu_eq[j] * var_scales[j]).collect();
    let mut h1_cov = Mat::from_fn(p, p, |i, j| {
        h1_cov_eq[(i, j)] * var_scales[i] * var_scales[j]
    });
    symmetrize(&mut h1_cov)?;
    let mut implied_cov = Mat::from_fn(p, p, |i, j| {
        eval_eq.sigma[(i, j)] * var_scales[i] * var_scales[j]
    });
    symmetrize(&mut implied_cov)?;
    let ram_a = Mat::from_fn(layout.m, layout.m, |r, c| {
        ram_a_eq[(r, c)] * (var_scales[r] / var_scales[c])
    });
    let mut ram_s = Mat::from_fn(layout.m, layout.m, |r, c| {
        ram_s_eq[(r, c)] * (var_scales[r] * var_scales[c])
    });
    symmetrize(&mut ram_s)?;

    // Global FIML fit indices (matching lavaan missing="fiml").
    let df = p_star - layout.n_free;
    let baseline_df = (p * (p - 1)) / 2;
    let chi2 = (2.0 * (h1_log_likelihood - log_likelihood)).max(0.0);
    let baseline_chi2 = (2.0 * (h1_log_likelihood - baseline_log_likelihood)).max(0.0);
    let p_value = if df > 0 {
        ChiSquared::new(df as f64)?.sf(chi2).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let num_cfi = (chi2 - (df as f64)).max(0.0);
    let den_cfi = (baseline_chi2 - (baseline_df as f64)).max(num_cfi);
    let cfi = if den_cfi > 0.0 {
        (1.0 - num_cfi / den_cfi).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let tli = if df == 0 || baseline_df == 0 {
        1.0
    } else {
        let r0 = baseline_chi2 / (baseline_df as f64);
        let rm = chi2 / (df as f64);
        if (r0 - 1.0).abs() > 1e-12 {
            (r0 - rm) / (r0 - 1.0)
        } else {
            1.0
        }
    };
    let rmsea = if df > 0 {
        (num_cfi / ((df as f64) * nf)).sqrt()
    } else {
        0.0
    };
    let (rmsea_ci_lower, rmsea_ci_upper) = rmsea_ci_90(chi2, df, n);

    let h1_sd_eq: Vec<f64> = (0..p)
        .map(|i| h1_cov_eq[(i, i)].max(1e-30).sqrt())
        .collect();
    let mut srmr_ss = 0.0_f64;
    for j in 0..p {
        for i in j..p {
            let e = (h1_cov_eq[(i, j)] - eval_eq.sigma[(i, j)]) / (h1_sd_eq[i] * h1_sd_eq[j]);
            srmr_ss += e * e;
        }
    }
    let srmr = (srmr_ss / (p_star as f64)).sqrt();
    let (aic, bic) = aic_bic(log_likelihood, p + layout.n_free, n);

    // Parameter estimate table with std_all.
    let model_sd_eq: Vec<f64> = (0..layout.m)
        .map(|i| eval_eq.c_mat[(i, i)].max(1e-30).sqrt())
        .collect();
    let mut params = Vec::with_capacity(layout.slots.len());
    for (slot, slot_eq) in layout.slots.iter().zip(layout_eq.slots.iter()) {
        let (estimate, est_eq, free, std_error, z_value, p_val) = match slot.free_idx {
            Some(idx) => {
                let est = theta_hat[idx];
                let est_q = theta_eq[idx];
                let se_q = full_vcov_eq[(p + idx, p + idx)].max(0.0).sqrt();
                let se = se_q * free_scales[idx];
                let z = if se_q > 0.0 { est_q / se_q } else { 0.0 };
                let pv = if se_q > 0.0 {
                    (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                (est, est_q, true, se, z, pv)
            }
            None => (
                slot.fixed_value.unwrap_or(0.0),
                slot_eq.fixed_value.unwrap_or(0.0),
                false,
                0.0,
                0.0,
                1.0,
            ),
        };
        let std_all = match slot.kind {
            RamMatrixKind::A => est_eq * model_sd_eq[slot.col] / model_sd_eq[slot.row],
            RamMatrixKind::S => est_eq / (model_sd_eq[slot.row] * model_sd_eq[slot.col]),
        };
        params.push(SemParamEstimate {
            lhs: slot.lhs.clone(),
            op: slot.op,
            rhs: slot.rhs.clone(),
            free,
            param_index: slot.free_idx,
            estimate,
            std_error,
            z_value,
            p_value: p_val,
            std_all,
        });
    }

    let sem_fit = SemFit {
        n_obs: n,
        n_observed: p,
        n_latent: layout.q,
        n_free_params: layout.n_free,
        estimator: SemEstimator::Ml,
        se_kind: SemSeKind::Observed,
        observed_vars: spec.observed_vars.clone(),
        latent_vars: spec.latent_vars.clone(),
        params,
        free_theta: theta_hat,
        param_vcov,
        sample_cov: h1_cov.clone(),
        implied_cov,
        ram_a,
        ram_s,
        discrepancy: chi2 / nf,
        fit_indices: SemFitIndices {
            chi2,
            df,
            p_value,
            baseline_chi2,
            baseline_df,
            cfi,
            tli,
            rmsea,
            rmsea_ci_lower,
            rmsea_ci_upper,
            srmr,
            log_likelihood,
            aic,
            bic,
            sb_scaling_factor: None,
            sb_chi2: None,
            sb_p_value: None,
        },
        modification_indices: Vec::new(),
        converged: opt.converged,
        iterations: opt.iterations,
    };

    Ok(FimlSemFit {
        sem_fit,
        intercepts,
        intercept_std_errors,
        implied_means,
        h1_means,
        h1_cov,
        h1_log_likelihood,
        baseline_log_likelihood,
        n_patterns,
    })
}
