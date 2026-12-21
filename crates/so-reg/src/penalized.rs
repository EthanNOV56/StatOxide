//! Penalized regression and high-dimensional post-selection inference:
//! SVD closed-form Ridge with $O(np)$ analytic GCV/LOOCV, ElasticNet/Lasso with deterministic
//! K-fold CV (`lambda_min` & `lambda_1se`), Penalized Logistic Regression (IRLS + weighted CD),
//! and Zhang–Zhang / van de Geer et al. (2014) Debiased (Desparsified) Lasso.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, SoError, SoResult, SoRng, SummaryTable, validate_finite_slice, validate_non_negative,
    validate_positive, validate_probability,
};
use so_linalg::{
    CholeskySolver, Mat, MatRef, Par, ProductWorkspace, SvdSolver, SymEigSolver, Workspace,
    accurate_mean, accurate_mean_and_residuals, axpy, dot, exact_pow2_scale, frobenius_norm,
    get_global_parallelism, gram_xtx, gram_xtx_with_par, inf_norm, l2_norm, map_error,
    mat_axpy_in_place, mat_max_abs, mat_mul, mat_mul_t, mat_ref_col_major, mat_ref_row_major,
    mat_scal_in_place, mat_vec_mul, mat_vec_mul_into, mat_vec_update, scal, solve_lower_in_place,
    solve_lower_transpose_in_place, syrk_plus_diag_into, two_sum, validate_finite_mat,
};
use so_optim::{
    CoordinateDescentConfig, ElasticNetPathResult, ElasticNetResult, GramSufficientStats,
    compute_lambda_max, log_lambda_grid, solve_elastic_net_cd, solve_elastic_net_gram_cd,
    solve_elastic_net_gram_path, solve_elastic_net_path, solve_non_negative_gram_ridge_active_set,
};
use so_special::{NeumaierSum, expit, softplus};

use crate::utils::{
    CoefTableInput, build_summary_table, normal_inference, resolve_col_names, serde_mat,
    std_errors_from_vcov, symmetrize, validate_xy,
};

// ============================================================================
// 1. SVD Closed-Form Ridge & O(np) Analytic GCV / LOOCV
// ============================================================================

/// Cross-validation criterion for [`RidgeModel::fit_cv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RidgeCvCriterion {
    /// Generalized Cross-Validation $\text{GCV}(\lambda) = \frac{\text{RSS}(\lambda)/n}{(1 - \text{df}(\lambda)/n)^2}$.
    #[default]
    Gcv,
    /// Exact closed-form Leave-One-Out Cross-Validation $\frac{1}{n}\sum_i (r_i(\lambda)/(1 - h_{ii}(\lambda)))^2$.
    Loocv,
}

/// Fitted Ridge regression model minimizing $\|y - \beta_0 - X \beta\|_2^2 + \lambda \|\beta\|_2^2$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeFit {
    /// Unpenalized intercept $\hat{\beta}_0$ (`0.0` when `fit_intercept == false`).
    pub intercept: f64,
    /// Penalized slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Regularization strength $\lambda \ge 0$.
    pub lambda: f64,
    /// Effective degrees of freedom $\operatorname{tr}(H_\lambda)$.
    pub effective_df: f64,
    /// Exact GCV score at `lambda`.
    pub gcv: f64,
    /// Exact closed-form LOOCV score at `lambda`.
    pub loocv: f64,
    /// Fitted values $\hat{y}$.
    pub fitted: Vec<f64>,
    /// Residuals $y - \hat{y}$.
    pub residuals: Vec<f64>,
}

impl RidgeFit {
    /// Predict on a new design matrix $\hat{\beta}_0 + X_{\text{new}} \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "RidgeFit::predict columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut pred = mat_vec_mul(x_new, &self.coefficients)?;
        for p in &mut pred {
            *p += self.intercept;
        }
        Ok(pred)
    }
}

/// Cross-validated Ridge selection result returned by [`RidgeModel::fit_cv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeCvFit {
    /// Best Ridge fit minimizing the chosen CV criterion.
    pub best_fit: RidgeFit,
    /// Optimal regularization parameter $\hat{\lambda}$.
    pub best_lambda: f64,
    /// Candidate $\lambda$ grid evaluated.
    pub lambdas: Vec<f64>,
    /// CV scores aligned with `lambdas`.
    pub scores: Vec<f64>,
    /// Effective degrees of freedom aligned with `lambdas`.
    pub effective_dfs: Vec<f64>,
    /// Selection criterion used (`Gcv` or `Loocv`).
    pub criterion: RidgeCvCriterion,
}

struct RidgeSvdCache {
    svd: SvdSolver,
    u_t_yc: Vec<f64>,
    x_mean_hi: Vec<f64>,
    x_mean_lo: Vec<f64>,
    y_mean_hi: f64,
    y_mean_lo: f64,
    y_c: Vec<f64>,
    fit_intercept: bool,
}

impl RidgeSvdCache {
    fn build(x: MatRef<'_, f64>, y: &[f64], fit_intercept: bool) -> SoResult<Self> {
        let centered = CenteredXyData::build(x, y, fit_intercept)?;
        let svd = SvdSolver::factor_thin(centered.x_work.as_ref())?;
        let u = svd.u();
        let u_t_yc = mat_vec_mul(u.transpose(), &centered.y_c)?;
        Ok(Self {
            svd,
            u_t_yc,
            x_mean_hi: centered.x_mean_hi,
            x_mean_lo: centered.x_mean_lo,
            y_mean_hi: centered.y_mean_hi,
            y_mean_lo: centered.y_mean_lo,
            y_c: centered.y_c,
            fit_intercept: centered.fit_intercept,
        })
    }

    fn eval_lambda(&self, lambda: f64) -> SoResult<RidgeFit> {
        let n = self.y_c.len();
        let p = self.x_mean_hi.len();
        let nf = n as f64;
        let s = self.svd.singular_values();
        let u = self.svd.u();
        let v = self.svd.v();
        let k = s.len();

        // Filter factors d_c = s_c^2 / (s_c^2 + lambda), coeff factors s_c / (s_c^2 + lambda).
        // Truncate numerical-zero singular values below max(n, p) * eps * s_max for ALL
        // lambda >= 0 so both lambda == 0 (Moore-Penrose limit) and tiny lambda > 0 are
        // smooth and free of roundoff explosion.
        let s_max = s.first().copied().unwrap_or(0.0);
        let thresh = (n.max(p) as f64) * f64::EPSILON * s_max;
        let mut d_fac = Vec::with_capacity(k);
        let mut coef_proj = Vec::with_capacity(k);
        let mut df = if self.fit_intercept { 1.0 } else { 0.0 };
        for (&sc, &uty) in s.iter().zip(self.u_t_yc.iter()) {
            if s_max <= 0.0 || sc <= thresh {
                d_fac.push(0.0);
                coef_proj.push(0.0);
            } else if lambda == 0.0 {
                df += 1.0;
                d_fac.push(1.0);
                coef_proj.push(uty / sc);
            } else {
                let eff = sc + lambda / sc;
                if eff.is_finite() && eff > 0.0 {
                    let d = sc / eff;
                    df += d;
                    d_fac.push(d);
                    coef_proj.push(uty / eff);
                } else {
                    d_fac.push(0.0);
                    coef_proj.push(0.0);
                }
            }
        }

        let coefficients = mat_vec_mul(v, &coef_proj)?;
        let intercept = if self.fit_intercept {
            compensated_intercept(
                self.y_mean_hi,
                self.y_mean_lo,
                &self.x_mean_hi,
                Some(&self.x_mean_lo),
                &coefficients,
            )?
        } else {
            0.0
        };

        // O(n * k) exact residuals and exact hat-matrix diagonal h_ii(lambda).
        // Accumulate h_diag column-by-column over contiguous column-major U slices.
        let d_uty: Vec<f64> = d_fac
            .iter()
            .zip(self.u_t_yc.iter())
            .map(|(&d, &uty)| d * uty)
            .collect();
        let fit_c_vec = mat_vec_mul(u, &d_uty)?;
        let base_h = if self.fit_intercept { 1.0 / nf } else { 0.0 };
        let mut h_diag = vec![base_h; n];
        if let Some(u_flat) = u.try_as_col_major_slice() {
            for (u_col, &dc) in u_flat.chunks_exact(n).zip(d_fac.iter()) {
                if dc != 0.0 {
                    for (h, &uic) in h_diag.iter_mut().zip(u_col.iter()) {
                        *h += dc * uic * uic;
                    }
                }
            }
        } else {
            for (c, &dc) in d_fac.iter().enumerate() {
                if dc != 0.0 {
                    for (i, h) in h_diag.iter_mut().enumerate() {
                        let uic = u[(i, c)];
                        *h += dc * uic * uic;
                    }
                }
            }
        }

        let mut fitted = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut rss = 0.0_f64;
        let mut loocv_sum = 0.0_f64;

        for ((&yci, &fit_c), &hii) in self.y_c.iter().zip(fit_c_vec.iter()).zip(h_diag.iter()) {
            let r = yci - fit_c;
            fitted.push((fit_c + self.y_mean_lo) + self.y_mean_hi);
            residuals.push(r);
            rss += r * r;
            let om_h = (1.0 - hii).max(1e-12);
            let loo_r = r / om_h;
            loocv_sum += loo_r * loo_r;
        }

        let denom_gcv = (1.0 - df / nf).max(1e-12);
        let gcv = (rss / nf) / (denom_gcv * denom_gcv);
        let loocv = loocv_sum / nf;

        Ok(RidgeFit {
            intercept,
            coefficients,
            lambda,
            effective_df: df,
            gcv,
            loocv,
            fitted,
            residuals,
        })
    }

    /// Evaluate `(gcv, effective_df)` in $O(k)$ from the orthogonal residual norm
    /// $r_\perp^2 = \|y_c - U(U^\top y_c)\|_2^2$ without allocating `fitted`/`residuals`.
    fn eval_gcv_fast(&self, lambda: f64, r_perp_sq: f64) -> Option<(f64, f64)> {
        let n = self.y_c.len();
        let p = self.x_mean_hi.len();
        let nf = n as f64;
        let s = self.svd.singular_values();
        let s_max = s.first().copied().unwrap_or(0.0);
        let thresh = (n.max(p) as f64) * f64::EPSILON * s_max;
        let mut df = if self.fit_intercept { 1.0 } else { 0.0 };
        let mut rss = r_perp_sq;
        for (&sc, &uty) in s.iter().zip(self.u_t_yc.iter()) {
            let (d, om_d) = if s_max <= 0.0 || sc <= thresh {
                (0.0, 1.0)
            } else if lambda == 0.0 {
                (1.0, 0.0)
            } else {
                let lam_over_s = lambda / sc;
                let eff = sc + lam_over_s;
                if eff.is_finite() && eff > 0.0 {
                    (sc / eff, lam_over_s / eff)
                } else {
                    (0.0, 1.0)
                }
            };
            df += d;
            let term = om_d * uty;
            rss += term * term;
        }
        if !rss.is_finite() || !df.is_finite() {
            return None;
        }
        let denom_gcv = (1.0 - df / nf).max(1e-12);
        let gcv = (rss / nf) / (denom_gcv * denom_gcv);
        gcv.is_finite().then_some((gcv, df))
    }
}

/// Fitted Ridge regression solution computed directly from $p \times p$ sufficient statistics
/// [`GramSufficientStats`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeGramFit {
    /// Unpenalized intercept $\hat{\beta}_0$ (`0.0` when `gram.x_mean` / `gram.y_mean` are `None`).
    pub intercept: f64,
    /// Penalized slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Unnormalized $L_2$ regularization strength $\lambda \ge 0$.
    pub lambda: f64,
    /// Effective degrees of freedom $\operatorname{tr}((G + \lambda I)^{-1} G)$ (plus `1.0` when
    /// an intercept is recovered; computed on the active set $A = \{j : \hat{\beta}_j > 0\}$ when
    /// `non_negative == true`).
    pub effective_df: f64,
    /// Whether the underlying direct or constrained solver converged.
    pub converged: bool,
    /// Iteration count (`1` for direct Cholesky/spectral solves; coordinate-descent sweeps when
    /// `non_negative == true`).
    pub iterations: usize,
}

fn compensated_intercept(
    y_mean_hi: f64,
    y_mean_lo: f64,
    x_mean_hi: &[f64],
    x_mean_lo: Option<&[f64]>,
    coefficients: &[f64],
) -> SoResult<f64> {
    let mut hi = y_mean_hi;
    let mut lo = NeumaierSum::new();
    lo.add(y_mean_lo);
    for (j, (&xm_hi, &b)) in x_mean_hi.iter().zip(coefficients.iter()).enumerate() {
        let prod_hi = xm_hi * b;
        if !prod_hi.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "compensated_intercept: x_mean[{j}] * coef[{j}] overflowed finite f64"
            )));
        }
        let prod_lo = xm_hi.mul_add(b, -prod_hi);
        let (s, e1) = two_sum(hi, -prod_hi);
        if !s.is_finite() || !e1.is_finite() {
            return Err(SoError::NumericalInstability(
                "compensated_intercept: intercept accumulation overflowed finite f64".to_owned(),
            ));
        }
        hi = s;
        lo.add(e1);
        lo.add(-prod_lo);
        if let Some(xm_lo) = x_mean_lo {
            let term_lo = xm_lo[j] * b;
            if !term_lo.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "compensated_intercept: low-order mean product overflowed at index {j}"
                )));
            }
            lo.add(-term_lo);
        }
    }
    let out = hi + lo.sum();
    if !out.is_finite() {
        return Err(SoError::NumericalInstability(
            "compensated_intercept: recovered intercept overflowed finite f64".to_owned(),
        ));
    }
    Ok(out)
}

fn active_block_eig(g_psd: MatRef<'_, f64>, active: &[usize]) -> SoResult<(Vec<f64>, Mat<f64>)> {
    let k = active.len();
    if k == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }
    let sub = Mat::from_fn(k, k, |r, c| {
        g_psd[(active[r], active[c])].midpoint(g_psd[(active[c], active[r])])
    });
    let eig = SymEigSolver::factor_with_par(sub.as_ref(), Par::Seq)?;
    let evals: Vec<f64> = eig.eigenvalues().iter().map(|&ev| ev.max(0.0)).collect();
    Ok((evals, eig.eigenvectors().to_owned_mat()))
}

fn ridge_effective_df_from_evals(
    evals: &[f64],
    n_obs: usize,
    lambda: f64,
    fit_intercept: bool,
) -> f64 {
    let mut df = if fit_intercept { 1.0 } else { 0.0 };
    let k = evals.len();
    if k == 0 {
        return df;
    }
    let d_max = evals[k - 1];
    if d_max <= 0.0 {
        return df;
    }
    let tau_d = (n_obs.max(k) as f64) * f64::EPSILON * d_max;
    for &dk in evals {
        if dk > tau_d {
            if lambda == 0.0 {
                df += 1.0;
            } else {
                df += dk / (dk + lambda);
            }
        }
    }
    df
}

fn default_ridge_lambdas_from_log_dmax(ln_dmax: f64, n_lambdas: usize) -> SoResult<Vec<f64>> {
    let ln_lo = (ln_dmax + (1e-5_f64).ln()).clamp(-700.0, 700.0);
    let ln_hi = (ln_dmax + (1e2_f64).ln()).clamp(-700.0, 700.0);
    log_lambda_grid(ln_lo.exp(), ln_hi.exp(), n_lambdas)
}

/// Construct the default descending log-spaced Ridge penalty grid spanning
/// $[10^{-5} d_{\max}, 10^{2} d_{\max}]$ clamped to $[\exp(-700), \exp(700)]$.
///
/// Shares [`so_optim::log_lambda_grid`] with [`RidgeModel::fit_cv`] and
/// [`ElasticNetModel::fit_cv`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `d_max < 0` or `n_lambdas == 0`, or
/// [`SoError::NonFiniteInput`] if `d_max` is non-finite.
pub fn default_ridge_lambdas(d_max: f64, n_lambdas: usize) -> SoResult<Vec<f64>> {
    validate_non_negative("d_max", d_max)?;
    let ln_dmax = if d_max > 0.0 {
        d_max.ln().max(1e-290_f64.ln())
    } else {
        0.0
    };
    default_ridge_lambdas_from_log_dmax(ln_dmax, n_lambdas)
}

/// Solve a Ridge regression regularization path across `lambdas` directly from $p \times p$
/// sufficient statistics [`GramSufficientStats`] using a single $O(p^3)$ PSD validation / EVD:
///
/// $$\min_{\beta} \;\frac{1}{2}\beta^\top G \beta - c^\top \beta + \frac{\lambda_m}{2}\|\beta\|_2^2$$
///
/// (with optional non-negativity constraint $\beta \ge 0$).
///
/// - When `non_negative == false`, evaluates every $\lambda_m$ in $O(p^2)$ from the single
///   eigendecomposition of $\bar{G}_{\text{PSD}}$ with rank cutoff
///   $\tau_d = \max(n, p)\varepsilon_{\text{mach}} d_{\max}$, preserving exact input order and
///   bit-exact parity with [`solve_ridge_gram`].
/// - When `non_negative == true`, sorts `lambdas` descending for warm-started equilibrated
///   coordinate descent ([`solve_elastic_net_gram_path`]) and automatically polishes any
///   stalled collinear point via Lawson–Hanson active-set NNLS/QP
///   ([`solve_non_negative_gram_ridge_active_set`]), returning results aligned to the caller's
///   `lambdas` order.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `lambdas` is empty or contains negative values,
/// [`SoError::NonFiniteInput`] if any penalty is non-finite, [`SoError::SingularMatrix`] if
/// `non_negative == true` with $\lambda = 0$ and `xty` outside $\operatorname{range}(G)$,
/// or validation / numerical errors from [`GramSufficientStats::validate_psd`].
pub fn solve_ridge_gram_path(
    gram: &GramSufficientStats<'_>,
    lambdas: &[f64],
    non_negative: bool,
) -> SoResult<Vec<RidgeGramFit>> {
    if lambdas.is_empty() {
        return Err(SoError::InvalidInput(
            "solve_ridge_gram_path: `lambdas` must be non-empty".to_owned(),
        ));
    }
    for &lam in lambdas {
        validate_non_negative("lambda", lam)?;
    }

    let p = gram.xtx.nrows();
    let fit_intercept = gram.x_mean.is_some();
    let validated = gram.validate_psd()?;

    if !non_negative {
        let evals = &validated.eigenvalues;
        let d_max = evals[p - 1];
        let u = &validated.eigenvectors;
        let u_t_c = if d_max > 0.0 {
            mat_vec_mul(u.as_ref().transpose(), gram.xty)?
        } else {
            Vec::new()
        };
        let tau_d = (gram.n.max(p) as f64) * f64::EPSILON * d_max;

        let mut fits = Vec::with_capacity(lambdas.len());
        let mut proj = vec![0.0_f64; p];
        for &lam in lambdas {
            let effective_df = ridge_effective_df_from_evals(evals, gram.n, lam, fit_intercept);
            let coefficients = if d_max <= 0.0 {
                vec![0.0_f64; p]
            } else {
                for ((slot, &dk), &utc) in proj.iter_mut().zip(evals.iter()).zip(u_t_c.iter()) {
                    *slot = if dk > tau_d {
                        let denom = dk + lam;
                        if denom.is_finite() && denom > 0.0 {
                            utc / denom
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                }
                let beta = mat_vec_mul(u.as_ref(), &proj)?;
                if beta.iter().any(|v| !v.is_finite()) {
                    return Err(SoError::NumericalInstability(
                        "solve_ridge_gram_path: coefficients overflowed finite f64".to_owned(),
                    ));
                }
                beta
            };

            let intercept = match (gram.x_mean, gram.y_mean) {
                (Some(xm), Some(ym)) => compensated_intercept(ym, 0.0, xm, None, &coefficients)?,
                _ => 0.0,
            };
            fits.push(RidgeGramFit {
                intercept,
                coefficients,
                lambda: lam,
                effective_df,
                converged: true,
                iterations: 1,
            });
        }
        return Ok(fits);
    }

    // Non-negative path: evaluate warm-started equilibrated CD in descending lambda order,
    // polishing any stalled collinear point with Lawson-Hanson active-set NNLS/QP.
    let m = lambdas.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| lambdas[b].total_cmp(&lambdas[a]));
    let nf = gram.n as f64;
    let scaled_sorted: Vec<f64> = order.iter().map(|&idx| lambdas[idx] / nf).collect();
    let cd_cfg = CoordinateDescentConfig {
        alpha: 0.0,
        fit_intercept,
        non_negative: true,
        penalty_factors: None,
        max_iter: 2_000,
        tol: 1e-12,
    };

    let mut fits: Vec<Option<RidgeGramFit>> = vec![None; m];
    match solve_elastic_net_gram_path(gram, &scaled_sorted, &cd_cfg) {
        Ok(path_res) => {
            for (pos, res) in path_res.into_iter().enumerate() {
                let orig_idx = order[pos];
                let lam = lambdas[orig_idx];
                let (coef, iterations) = if res.converged {
                    (res.coef, res.iterations)
                } else {
                    let polished = solve_non_negative_gram_ridge_active_set(
                        validated.g_psd.as_ref(),
                        gram.xty,
                        gram.n,
                        lam,
                        Some(&res.coef),
                        1e-11,
                    )?;
                    (polished, res.iterations + 1)
                };
                let active: Vec<usize> = coef
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &b)| (b > 0.0).then_some(j))
                    .collect();
                let (evals_aa, _) = active_block_eig(validated.g_psd.as_ref(), &active)?;
                let effective_df =
                    ridge_effective_df_from_evals(&evals_aa, gram.n, lam, fit_intercept);
                let intercept = match (gram.x_mean, gram.y_mean) {
                    (Some(xm), Some(ym)) => compensated_intercept(ym, 0.0, xm, None, &coef)?,
                    _ => 0.0,
                };
                fits[orig_idx] = Some(RidgeGramFit {
                    intercept,
                    coefficients: coef,
                    lambda: lam,
                    effective_df,
                    converged: true,
                    iterations,
                });
            }
        }
        Err(SoError::NumericalInstability(_)) => {
            for &orig_idx in &order {
                let lam = lambdas[orig_idx];
                let coef = solve_non_negative_gram_ridge_active_set(
                    validated.g_psd.as_ref(),
                    gram.xty,
                    gram.n,
                    lam,
                    None,
                    1e-11,
                )?;
                let active: Vec<usize> = coef
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &b)| (b > 0.0).then_some(j))
                    .collect();
                let (evals_aa, _) = active_block_eig(validated.g_psd.as_ref(), &active)?;
                let effective_df =
                    ridge_effective_df_from_evals(&evals_aa, gram.n, lam, fit_intercept);
                let intercept = match (gram.x_mean, gram.y_mean) {
                    (Some(xm), Some(ym)) => compensated_intercept(ym, 0.0, xm, None, &coef)?,
                    _ => 0.0,
                };
                fits[orig_idx] = Some(RidgeGramFit {
                    intercept,
                    coefficients: coef,
                    lambda: lam,
                    effective_df,
                    converged: true,
                    iterations: 1,
                });
            }
        }
        Err(err) => return Err(err),
    }

    fits.into_iter()
        .map(|slot| {
            slot.ok_or_else(|| {
                SoError::NumericalInstability(
                    "solve_ridge_gram_path: missing path entry".to_owned(),
                )
            })
        })
        .collect()
}

/// Solve Ridge regression directly from $p \times p$ sufficient statistics [`GramSufficientStats`]
/// using the unnormalized penalty convention
///
/// $$\min_{\beta} \;\frac{1}{2}\beta^\top G \beta - c^\top \beta + \frac{\lambda}{2}\|\beta\|_2^2$$
///
/// (matching [`RidgeModel::fit`]), with optional non-negativity constraint $\beta \ge 0$.
///
/// Thin single-penalty wrapper over [`solve_ridge_gram_path`] guaranteeing bit-exact
/// single-point vs. path parity and automatic Lawson–Hanson active-set fallback on
/// strongly collinear non-negative problems.
///
/// # Errors
///
/// Returns [`SoError`] on invalid `lambda`, invalid/indefinite `gram`, or unbounded/inconsistent
/// zero-penalty non-negative systems.
pub fn solve_ridge_gram(
    gram: &GramSufficientStats<'_>,
    lambda: f64,
    non_negative: bool,
) -> SoResult<RidgeGramFit> {
    let mut fits = solve_ridge_gram_path(gram, &[lambda], non_negative)?;
    fits.pop().ok_or_else(|| {
        SoError::NumericalInstability("solve_ridge_gram returned empty path".to_owned())
    })
}

struct CenteredXyData {
    x_work: Mat<f64>,
    y_c: Vec<f64>,
    x_mean_hi: Vec<f64>,
    x_mean_lo: Vec<f64>,
    y_mean_hi: f64,
    y_mean_lo: f64,
    fit_intercept: bool,
}

/// Scaled design, Gram matrix, cross-product vector, and the two original scales.
type EquilibratedGram = (Mat<f64>, Mat<f64>, Vec<f64>, f64, f64);

impl CenteredXyData {
    fn build(x: MatRef<'_, f64>, y: &[f64], fit_intercept: bool) -> SoResult<Self> {
        let (n, p) = validate_xy("RidgeModel", x, y)?;
        if fit_intercept {
            let y_parts = accurate_mean_and_residuals(y)?;
            let mut x_mean_hi = vec![0.0_f64; p];
            let mut x_mean_lo = vec![0.0_f64; p];
            let mut x_work = Mat::<f64>::zeros(n, p);
            let mut col_buf = vec![0.0_f64; n];
            for j in 0..p {
                for (i, slot) in col_buf.iter_mut().enumerate() {
                    *slot = x[(i, j)];
                }
                let col_parts = accurate_mean_and_residuals(&col_buf)?;
                x_mean_hi[j] = col_parts.mean;
                x_mean_lo[j] = col_parts.mean_lo;
                for (i, &r) in col_parts.residuals.iter().enumerate() {
                    x_work[(i, j)] = r;
                }
            }
            Ok(Self {
                x_work,
                y_c: y_parts.residuals,
                x_mean_hi,
                x_mean_lo,
                y_mean_hi: y_parts.mean,
                y_mean_lo: y_parts.mean_lo,
                fit_intercept: true,
            })
        } else {
            Ok(Self {
                x_work: x.to_owned_mat(),
                y_c: y.to_vec(),
                x_mean_hi: vec![0.0_f64; p],
                x_mean_lo: vec![0.0_f64; p],
                y_mean_hi: 0.0,
                y_mean_lo: 0.0,
                fit_intercept: false,
            })
        }
    }

    fn build_equilibrated_gram(&self) -> SoResult<EquilibratedGram> {
        let n = self.y_c.len();
        let p = self.x_work.ncols();
        let x_max = mat_max_abs(self.x_work.as_ref())?;
        let sx = if x_max > 0.0 && !(1e-100..=1e100).contains(&x_max) {
            so_linalg::exact_pow2_scale(x_max)
        } else {
            1.0
        };
        let y_max = inf_norm(&self.y_c);
        let sy = if y_max > 0.0 && !(1e-100..=1e100).contains(&y_max) {
            so_linalg::exact_pow2_scale(y_max)
        } else {
            1.0
        };

        let x_tilde = if sx == 1.0 {
            self.x_work.clone()
        } else {
            Mat::from_fn(n, p, |i, j| self.x_work[(i, j)] / sx)
        };
        let g_tilde = gram_xtx(x_tilde.as_ref())?;
        let y_scaled: Vec<f64> = self.y_c.iter().map(|&yi| yi / sy).collect();
        let c_tilde = mat_vec_mul(x_tilde.as_ref().transpose(), &y_scaled)?;
        Ok((x_tilde, g_tilde, c_tilde, sx, sy))
    }

    fn build_non_negative_fit(
        &self,
        x_tilde: MatRef<'_, f64>,
        g_tilde: MatRef<'_, f64>,
        lambda: f64,
        lam_tilde: f64,
        coefficients: Vec<f64>,
    ) -> SoResult<RidgeFit> {
        let n = self.y_c.len();
        let nf = n as f64;
        let intercept = if self.fit_intercept {
            compensated_intercept(
                self.y_mean_hi,
                self.y_mean_lo,
                &self.x_mean_hi,
                Some(&self.x_mean_lo),
                &coefficients,
            )?
        } else {
            0.0
        };

        let active: Vec<usize> = coefficients
            .iter()
            .enumerate()
            .filter_map(|(j, &b)| (b > 0.0).then_some(j))
            .collect();
        let (evals_aa, u_aa) = if lam_tilde.is_finite() {
            active_block_eig(g_tilde, &active)?
        } else {
            (Vec::new(), Mat::zeros(0, 0))
        };
        let effective_df = if lam_tilde.is_finite() {
            ridge_effective_df_from_evals(&evals_aa, n, lam_tilde, self.fit_intercept)
        } else if self.fit_intercept {
            1.0
        } else {
            0.0
        };
        let k_a = active.len();
        let d_max_a = evals_aa.last().copied().unwrap_or(0.0);
        let tau_a = (n.max(k_a) as f64) * f64::EPSILON * d_max_a;

        let fit_c_vec = mat_vec_mul(self.x_work.as_ref(), &coefficients)?;
        let xu_opt = if k_a > 0 && d_max_a > 0.0 && lam_tilde.is_finite() {
            let x_active = Mat::from_fn(n, k_a, |i, pos| x_tilde[(i, active[pos])]);
            Some(mat_mul(x_active.as_ref(), u_aa.as_ref())?)
        } else {
            None
        };

        let base_h = if self.fit_intercept { 1.0 / nf } else { 0.0 };
        let mut fitted = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut rss = 0.0_f64;
        let mut loocv_sum = 0.0_f64;

        for (i, (&yci, &fit_c)) in self.y_c.iter().zip(fit_c_vec.iter()).enumerate() {
            let mut hii = base_h;
            if let Some(ref xu) = xu_opt {
                for (m, &dm) in evals_aa.iter().enumerate() {
                    if dm > tau_a {
                        let denom = dm + lam_tilde;
                        if denom.is_finite() && denom > 0.0 {
                            let proj = xu[(i, m)];
                            hii += (proj * proj) / denom;
                        }
                    }
                }
            }
            let r = yci - fit_c;
            fitted.push((fit_c + self.y_mean_lo) + self.y_mean_hi);
            residuals.push(r);
            rss += r * r;
            let om_h = (1.0 - hii).max(1e-12);
            let loo_r = r / om_h;
            loocv_sum += loo_r * loo_r;
        }

        let denom_gcv = (1.0 - effective_df / nf).max(1e-12);
        let gcv = (rss / nf) / (denom_gcv * denom_gcv);
        let loocv = loocv_sum / nf;

        Ok(RidgeFit {
            intercept,
            coefficients,
            lambda,
            effective_df,
            gcv,
            loocv,
            fitted,
            residuals,
        })
    }
}

/// Cache-friendly tile height for tiled leverage `Z = X * M` GEMM (`256 x p` stays L2-resident
/// and aligns cleanly with LinearSpan's `MR = 8` AVX2 micro-kernel).
const RIDGE_DIAG_TILE_ROWS: usize = 256;

/// Minimum `n * p * p` work volume to dispatch Rayon row-chunk parallelism across chunks.
const RIDGE_PAR_MIN_WORK: usize = 2_000_000;

/// Minimum row count to enable Rayon row-chunk parallelism.
const RIDGE_PAR_MIN_ROWS: usize = 2_048;

#[inline]
fn ridge_chunk_rows(n: usize, p: usize) -> usize {
    // Keep each chunk's x_chunk <= ~256 KiB (L2-resident) and <= 1024 rows so LinearSpan's
    // single-pass checked AVX2+FMA GEMV fast path (CAPACITY = 1024) stays active.
    let target_bytes = 262_144_usize;
    let row_bytes = p.saturating_mul(8).max(8);
    let raw = (target_bytes / row_bytes).clamp(256, 1024);
    let aligned = (raw / 16) * 16;
    let floor = aligned.max(256);
    floor.min(n.max(1))
}

#[inline]
fn ridge_use_par(n: usize, p: usize, chunk_rows: usize) -> bool {
    n >= RIDGE_PAR_MIN_ROWS
        && n > chunk_rows
        && n.saturating_mul(p).saturating_mul(p) >= RIDGE_PAR_MIN_WORK
        && get_global_parallelism() != Par::Seq
        && rayon::current_thread_index().is_none()
        && rayon::current_num_threads() > 1
}

struct FastCenteredY {
    y_c_owned: Option<Vec<f64>>,
    y_mean_hi: f64,
    y_mean_lo: f64,
    y_max: f64,
    y_non_finite: bool,
}

fn scan_and_center_y(y: &[f64], fit_intercept: bool) -> SoResult<FastCenteredY> {
    let n = y.len();
    let mut ys0 = 0.0_f64;
    let mut ys1 = 0.0_f64;
    let mut ys2 = 0.0_f64;
    let mut ys3 = 0.0_f64;
    let mut ym0 = 0.0_f64;
    let mut ym1 = 0.0_f64;
    let mut ym2 = 0.0_f64;
    let mut ym3 = 0.0_f64;
    let (chunks, rem) = y.as_chunks::<4>();
    for ch in chunks {
        ys0 += ch[0];
        ys1 += ch[1];
        ys2 += ch[2];
        ys3 += ch[3];
        let a0 = ch[0].abs();
        let a1 = ch[1].abs();
        let a2 = ch[2].abs();
        let a3 = ch[3].abs();
        if a0 > ym0 {
            ym0 = a0;
        }
        if a1 > ym1 {
            ym1 = a1;
        }
        if a2 > ym2 {
            ym2 = a2;
        }
        if a3 > ym3 {
            ym3 = a3;
        }
    }
    let mut y_sum = (ys0 + ys1) + (ys2 + ys3);
    let mut y_max = ym0.max(ym1).max(ym2.max(ym3));
    for &v in rem {
        y_sum += v;
        let av = v.abs();
        if av > y_max {
            y_max = av;
        }
    }
    let y_non_finite = !y_sum.is_finite();
    if y_non_finite || !fit_intercept || (y_max > 0.0 && !(1e-100..=1e100).contains(&y_max)) {
        return Ok(FastCenteredY {
            y_c_owned: None,
            y_mean_hi: 0.0,
            y_mean_lo: 0.0,
            y_max,
            y_non_finite,
        });
    }

    let nf = n as f64;
    let m0 = y_sum / nf;
    let mut y_c = Vec::with_capacity(n);
    let mut corr = 0.0_f64;
    let mut max_dev = 0.0_f64;
    for &yi in y {
        let d = yi - m0;
        y_c.push(d);
        corr += d;
        let ad = d.abs();
        if ad > max_dev {
            max_dev = ad;
        }
    }
    // Severe shift risk (e.g. y + 1e7 or constant nonzero y): use exact two-part centering.
    if y_max > 0.0 && max_dev <= 1e-3 * y_max {
        let parts = accurate_mean_and_residuals(y)?;
        return Ok(FastCenteredY {
            y_c_owned: Some(parts.residuals),
            y_mean_hi: parts.mean,
            y_mean_lo: parts.mean_lo,
            y_max,
            y_non_finite: false,
        });
    }
    corr /= nf;
    let (y_mean_hi, y_mean_lo) = two_sum(m0, corr);
    for v in &mut y_c {
        *v -= corr;
    }
    Ok(FastCenteredY {
        y_c_owned: Some(y_c),
        y_mean_hi,
        y_mean_lo,
        y_max,
        y_non_finite: false,
    })
}

fn scan_x_chunk(x_chunk: MatRef<'_, f64>, x_sums: &mut [f64]) -> (f64, bool) {
    let len = x_chunk.nrows();
    let p = x_chunk.ncols();
    x_sums.fill(0.0);
    let mut x_max = 0.0_f64;
    let mut non_finite_x = false;

    if let Some((data, col_stride)) = x_chunk.try_strided_col_major() {
        for (j, sum_slot) in x_sums.iter_mut().enumerate() {
            let col = &data[j * col_stride..j * col_stride + len];
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut m0 = 0.0_f64;
            let mut m1 = 0.0_f64;
            let mut m2 = 0.0_f64;
            let mut m3 = 0.0_f64;
            let (chunks, rem) = col.as_chunks::<4>();
            for ch in chunks {
                s0 += ch[0];
                s1 += ch[1];
                s2 += ch[2];
                s3 += ch[3];
                let a0 = ch[0].abs();
                let a1 = ch[1].abs();
                let a2 = ch[2].abs();
                let a3 = ch[3].abs();
                if a0 > m0 {
                    m0 = a0;
                }
                if a1 > m1 {
                    m1 = a1;
                }
                if a2 > m2 {
                    m2 = a2;
                }
                if a3 > m3 {
                    m3 = a3;
                }
            }
            let mut csum = (s0 + s1) + (s2 + s3);
            let mut cmax = m0.max(m1).max(m2.max(m3));
            for &v in rem {
                csum += v;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            if !csum.is_finite() {
                non_finite_x = true;
            }
            *sum_slot = csum;
            if cmax > x_max {
                x_max = cmax;
            }
        }
    } else if let Some((data, row_stride)) = x_chunk.try_strided_row_major() {
        let mut col_max = vec![0.0_f64; p];
        for r in 0..len {
            let row = &data[r * row_stride..r * row_stride + p];
            for ((sum_slot, max_slot), &v) in
                x_sums.iter_mut().zip(col_max.iter_mut()).zip(row.iter())
            {
                *sum_slot += v;
                let av = v.abs();
                if av > *max_slot {
                    *max_slot = av;
                }
            }
        }
        for (&s, &m) in x_sums.iter().zip(col_max.iter()) {
            if !s.is_finite() {
                non_finite_x = true;
            }
            if m > x_max {
                x_max = m;
            }
        }
    } else {
        for (j, sum_slot) in x_sums.iter_mut().enumerate() {
            let mut csum = 0.0_f64;
            let mut cmax = 0.0_f64;
            for i in 0..len {
                let v = x_chunk[(i, j)];
                csum += v;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            if !csum.is_finite() {
                non_finite_x = true;
            }
            *sum_slot = csum;
            if cmax > x_max {
                x_max = cmax;
            }
        }
    }

    (x_max, non_finite_x)
}

enum ChunkGramData {
    Zero,
    Computed { gram: Mat<f64>, xty: Vec<f64> },
    OverflowOrInvalid,
}

struct GramChunkResult {
    x_sums: Vec<f64>,
    x_max: f64,
    non_finite_x: bool,
    data: ChunkGramData,
}

fn eval_gram_chunk(
    x_chunk: MatRef<'_, f64>,
    yc_chunk: &[f64],
    zero_diag: &[f64],
    ws: &mut Workspace,
) -> SoResult<GramChunkResult> {
    let p = x_chunk.ncols();
    let mut x_sums = vec![0.0_f64; p];
    let (x_max, non_finite_x) = scan_x_chunk(x_chunk, &mut x_sums);
    if non_finite_x || x_max > 1e100 {
        return Ok(GramChunkResult {
            x_sums,
            x_max,
            non_finite_x,
            data: ChunkGramData::OverflowOrInvalid,
        });
    }
    if x_max == 0.0 {
        return Ok(GramChunkResult {
            x_sums,
            x_max,
            non_finite_x: false,
            data: ChunkGramData::Zero,
        });
    }
    let mut gram = Mat::<f64>::zeros(p, p);
    match syrk_plus_diag_into(gram.as_mut(), zero_diag, 1.0, x_chunk, ws) {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => {
            return Ok(GramChunkResult {
                x_sums,
                x_max,
                non_finite_x: false,
                data: ChunkGramData::OverflowOrInvalid,
            });
        }
        Err(err) => return Err(err),
    }
    let mut xty = vec![0.0_f64; p];
    match mat_vec_mul_into(x_chunk.transpose(), yc_chunk, &mut xty) {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => {
            return Ok(GramChunkResult {
                x_sums,
                x_max,
                non_finite_x: false,
                data: ChunkGramData::OverflowOrInvalid,
            });
        }
        Err(err) => return Err(err),
    }
    Ok(GramChunkResult {
        x_sums,
        x_max,
        non_finite_x: false,
        data: ChunkGramData::Computed { gram, xty },
    })
}

struct MergedRawGram {
    x_sums: Vec<f64>,
    x_max: f64,
    non_finite_x: bool,
    gram_opt: Option<(Mat<f64>, Vec<f64>)>,
}

fn merge_compensated_gram_and_xty(
    g_hi: &mut Mat<f64>,
    g_lo: &mut [f64],
    c_hi: &mut [f64],
    c_lo: &mut [f64],
    g_part: MatRef<'_, f64>,
    c_part: &[f64],
) {
    let p = c_hi.len();
    for r in 0..p {
        let row_off = r * p;
        for c in 0..=r {
            let (s, e) = two_sum(g_hi[(r, c)], g_part[(r, c)]);
            g_hi[(r, c)] = s;
            g_lo[row_off + c] += e;
        }
    }
    for ((hi, lo), &v) in c_hi.iter_mut().zip(c_lo.iter_mut()).zip(c_part.iter()) {
        let (s, e) = two_sum(*hi, v);
        *hi = s;
        *lo += e;
    }
}

fn finalize_compensated_gram_and_xty(
    mut g_hi: Mat<f64>,
    g_lo: &[f64],
    mut c_hi: Vec<f64>,
    c_lo: &[f64],
) -> Option<(Mat<f64>, Vec<f64>)> {
    let p = c_hi.len();
    for r in 0..p {
        let row_off = r * p;
        for c in 0..=r {
            let val = g_hi[(r, c)] + g_lo[row_off + c];
            if !val.is_finite() {
                return None;
            }
            g_hi[(r, c)] = val;
            g_hi[(c, r)] = val;
        }
    }
    for (hi, &lo) in c_hi.iter_mut().zip(c_lo.iter()) {
        let val = *hi + lo;
        if !val.is_finite() {
            return None;
        }
        *hi = val;
    }
    Some((g_hi, c_hi))
}

fn compute_raw_gram_and_xty(
    x: MatRef<'_, f64>,
    y_c: &[f64],
    chunk_rows: usize,
    use_par: bool,
) -> SoResult<MergedRawGram> {
    let n = x.nrows();
    let p = x.ncols();
    let n_chunks = n.div_ceil(chunk_rows);
    let zero_diag = vec![0.0_f64; p];

    let mut x_sums_hi = vec![0.0_f64; p];
    let mut x_sums_lo = vec![0.0_f64; p];
    let mut g_hi = Mat::<f64>::zeros(p, p);
    let mut g_lo = vec![0.0_f64; p * p];
    let mut c_hi = vec![0.0_f64; p];
    let mut c_lo = vec![0.0_f64; p];
    let mut x_max = 0.0_f64;
    let mut non_finite_x = false;
    let mut any_overflow = false;

    if use_par {
        let partials: Vec<GramChunkResult> = (0..n_chunks)
            .into_par_iter()
            .map_init(Workspace::new, |ws, c_idx| {
                let start = c_idx * chunk_rows;
                let len = (n - start).min(chunk_rows);
                let x_chunk = x.subrows(start, len).map_err(map_error)?;
                let yc_chunk = &y_c[start..start + len];
                eval_gram_chunk(x_chunk, yc_chunk, &zero_diag, ws)
            })
            .collect::<SoResult<Vec<_>>>()?;

        for part in partials {
            non_finite_x |= part.non_finite_x;
            if part.x_max > x_max {
                x_max = part.x_max;
            }
            for ((hi, lo), &v) in x_sums_hi
                .iter_mut()
                .zip(x_sums_lo.iter_mut())
                .zip(part.x_sums.iter())
            {
                let (s, e) = two_sum(*hi, v);
                *hi = s;
                *lo += e;
            }
            match part.data {
                ChunkGramData::Zero => {}
                ChunkGramData::Computed { gram, xty } => {
                    if !any_overflow {
                        merge_compensated_gram_and_xty(
                            &mut g_hi,
                            &mut g_lo,
                            &mut c_hi,
                            &mut c_lo,
                            gram.as_ref(),
                            &xty,
                        );
                    }
                }
                ChunkGramData::OverflowOrInvalid => {
                    any_overflow = true;
                }
            }
        }
    } else {
        let mut ws = Workspace::new();
        let mut x_sums_part = vec![0.0_f64; p];
        let mut g_part = Mat::<f64>::zeros(p, p);
        let mut c_part = vec![0.0_f64; p];

        for c_idx in 0..n_chunks {
            let start = c_idx * chunk_rows;
            let len = (n - start).min(chunk_rows);
            let x_chunk = x.subrows(start, len).map_err(map_error)?;
            let yc_chunk = &y_c[start..start + len];

            let (c_max, c_nf) = scan_x_chunk(x_chunk, &mut x_sums_part);
            non_finite_x |= c_nf;
            if c_max > x_max {
                x_max = c_max;
            }
            for ((hi, lo), &v) in x_sums_hi
                .iter_mut()
                .zip(x_sums_lo.iter_mut())
                .zip(x_sums_part.iter())
            {
                let (s, e) = two_sum(*hi, v);
                *hi = s;
                *lo += e;
            }
            if c_nf || c_max > 1e100 {
                any_overflow = true;
                continue;
            }
            if any_overflow || c_max == 0.0 {
                continue;
            }
            match syrk_plus_diag_into(g_part.as_mut(), &zero_diag, 1.0, x_chunk, &mut ws) {
                Ok(()) => {}
                Err(SoError::NumericalInstability(_)) => {
                    any_overflow = true;
                    continue;
                }
                Err(err) => return Err(err),
            }
            match mat_vec_mul_into(x_chunk.transpose(), yc_chunk, &mut c_part) {
                Ok(()) => {}
                Err(SoError::NumericalInstability(_)) => {
                    any_overflow = true;
                    continue;
                }
                Err(err) => return Err(err),
            }
            merge_compensated_gram_and_xty(
                &mut g_hi,
                &mut g_lo,
                &mut c_hi,
                &mut c_lo,
                g_part.as_ref(),
                &c_part,
            );
        }
    }

    let mut x_sums = Vec::with_capacity(p);
    for (&hi, &lo) in x_sums_hi.iter().zip(x_sums_lo.iter()) {
        let s = hi + lo;
        if !s.is_finite() {
            non_finite_x = true;
        }
        x_sums.push(s);
    }

    let gram_opt = if non_finite_x || any_overflow {
        None
    } else {
        finalize_compensated_gram_and_xty(g_hi, &g_lo, c_hi, &c_lo)
    };

    Ok(MergedRawGram {
        x_sums,
        x_max,
        non_finite_x,
        gram_opt,
    })
}

fn compute_centered_gram_and_xty(
    x_c: MatRef<'_, f64>,
    y_c: &[f64],
    chunk_rows: usize,
    use_par: bool,
) -> SoResult<Option<(Mat<f64>, Vec<f64>)>> {
    let n = x_c.nrows();
    let p = x_c.ncols();
    let n_chunks = n.div_ceil(chunk_rows);
    let zero_diag = vec![0.0_f64; p];

    let mut g_hi = Mat::<f64>::zeros(p, p);
    let mut g_lo = vec![0.0_f64; p * p];
    let mut c_hi = vec![0.0_f64; p];
    let mut c_lo = vec![0.0_f64; p];

    if use_par {
        let partials: Vec<Option<(Mat<f64>, Vec<f64>)>> = (0..n_chunks)
            .into_par_iter()
            .map_init(Workspace::new, |ws, c_idx| {
                let start = c_idx * chunk_rows;
                let len = (n - start).min(chunk_rows);
                let x_chunk = x_c.subrows(start, len).map_err(map_error)?;
                let yc_chunk = &y_c[start..start + len];
                let mut gram = Mat::<f64>::zeros(p, p);
                match syrk_plus_diag_into(gram.as_mut(), &zero_diag, 1.0, x_chunk, ws) {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => return Ok(None),
                    Err(err) => return Err(err),
                }
                let mut xty = vec![0.0_f64; p];
                match mat_vec_mul_into(x_chunk.transpose(), yc_chunk, &mut xty) {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => return Ok(None),
                    Err(err) => return Err(err),
                }
                Ok(Some((gram, xty)))
            })
            .collect::<SoResult<Vec<_>>>()?;

        for part_opt in partials {
            let Some((gram, xty)) = part_opt else {
                return Ok(None);
            };
            merge_compensated_gram_and_xty(
                &mut g_hi,
                &mut g_lo,
                &mut c_hi,
                &mut c_lo,
                gram.as_ref(),
                &xty,
            );
        }
    } else {
        let mut ws = Workspace::new();
        let mut g_part = Mat::<f64>::zeros(p, p);
        let mut c_part = vec![0.0_f64; p];
        for c_idx in 0..n_chunks {
            let start = c_idx * chunk_rows;
            let len = (n - start).min(chunk_rows);
            let x_chunk = x_c.subrows(start, len).map_err(map_error)?;
            let yc_chunk = &y_c[start..start + len];
            match syrk_plus_diag_into(g_part.as_mut(), &zero_diag, 1.0, x_chunk, &mut ws) {
                Ok(()) => {}
                Err(SoError::NumericalInstability(_)) => return Ok(None),
                Err(err) => return Err(err),
            }
            match mat_vec_mul_into(x_chunk.transpose(), yc_chunk, &mut c_part) {
                Ok(()) => {}
                Err(SoError::NumericalInstability(_)) => return Ok(None),
                Err(err) => return Err(err),
            }
            merge_compensated_gram_and_xty(
                &mut g_hi,
                &mut g_lo,
                &mut c_hi,
                &mut c_lo,
                g_part.as_ref(),
                &c_part,
            );
        }
    }

    Ok(finalize_compensated_gram_and_xty(g_hi, &g_lo, c_hi, &c_lo))
}

#[inline]
fn sum_sq_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (ca, cb) in ac.iter().zip(bc.iter()) {
        let d0 = ca[0] - cb[0];
        let d1 = ca[1] - cb[1];
        let d2 = ca[2] - cb[2];
        let d3 = ca[3] - cb[3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut rem = 0.0_f64;
    for (&va, &vb) in ar.iter().zip(br.iter()) {
        let d = va - vb;
        rem += d * d;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

#[inline]
fn sum_sq_slice(a: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let (ac, ar) = a.as_chunks::<4>();
    for ca in ac {
        s0 += ca[0] * ca[0];
        s1 += ca[1] * ca[1];
        s2 += ca[2] * ca[2];
        s3 += ca[3] * ca[3];
    }
    let mut rem = 0.0_f64;
    for &va in ar {
        rem += va * va;
    }
    ((s0 + s1) + (s2 + s3)) + rem
}

#[inline]
fn add_col_sq_diff(h_tile: &mut [f64], col: &[f64], u_j: f64) {
    if u_j == 0.0 {
        for (h, &z) in h_tile.iter_mut().zip(col.iter()) {
            *h += z * z;
        }
    } else {
        for (h, &z) in h_tile.iter_mut().zip(col.iter()) {
            let d = z - u_j;
            *h += d * d;
        }
    }
}

/// Pre-inverted triangular Cholesky leverage operator $M = D^{-1} L^{-\top}$ laid out to hit
/// LinearSpan's zero-packing `DirectColumns` AVX2+FMA GEMM micro-kernel on both row-major and
/// column-major inputs with zero $N \times p$ temporary allocation.
enum LeverageFactor {
    RowMajorSingle {
        m_pad: Mat<f64>,
        u_pad: Vec<f64>,
    },
    RowMajorTwoBand {
        p_mid: usize,
        m_top: Mat<f64>,
        m_bot: Mat<f64>,
        u_top: Vec<f64>,
        u_bot: Vec<f64>,
    },
    ColMajorSingle {
        m_upper: Mat<f64>,
        u: Vec<f64>,
    },
    ColMajorTwoBand {
        p_mid: usize,
        m_left: Mat<f64>,
        m_right: Mat<f64>,
        u: Vec<f64>,
    },
}

impl LeverageFactor {
    fn from_lower_m_t(m_t: MatRef<'_, f64>, u_vec: Vec<f64>, use_row_major_kernel: bool) -> Self {
        let p = m_t.nrows();
        if use_row_major_kernel {
            if p >= 48 {
                let p_mid = ((p / 2) / 8) * 8;
                let bot_active = p - p_mid;
                let p_bot_pad = bot_active.div_ceil(8) * 8;
                let mut m_top = Mat::<f64>::zeros(p_mid, p_mid);
                for k in 0..p_mid {
                    for i in k..p_mid {
                        m_top[(i, k)] = m_t[(i, k)];
                    }
                }
                let mut m_bot = Mat::<f64>::zeros(p_bot_pad, p);
                for i in p_mid..p {
                    for k in 0..=i {
                        m_bot[(i - p_mid, k)] = m_t[(i, k)];
                    }
                }
                let u_top = u_vec[..p_mid].to_vec();
                let mut u_bot = vec![0.0_f64; p_bot_pad];
                u_bot[..bot_active].copy_from_slice(&u_vec[p_mid..p]);
                Self::RowMajorTwoBand {
                    p_mid,
                    m_top,
                    m_bot,
                    u_top,
                    u_bot,
                }
            } else {
                let p_pad = p.div_ceil(8) * 8;
                let mut m_pad = Mat::<f64>::zeros(p_pad, p);
                for k in 0..p {
                    for i in k..p {
                        m_pad[(i, k)] = m_t[(i, k)];
                    }
                }
                let mut u_pad = vec![0.0_f64; p_pad];
                u_pad[..p].copy_from_slice(&u_vec);
                Self::RowMajorSingle { m_pad, u_pad }
            }
        } else if p >= 48 {
            let p_mid = ((p / 2) / 6) * 6;
            let right_cols = p - p_mid;
            let mut m_left = Mat::<f64>::zeros(p_mid, p_mid);
            for j in 0..p_mid {
                for k in 0..=j {
                    m_left[(k, j)] = m_t[(j, k)];
                }
            }
            let mut m_right = Mat::<f64>::zeros(p, right_cols);
            for j in p_mid..p {
                for k in 0..=j {
                    m_right[(k, j - p_mid)] = m_t[(j, k)];
                }
            }
            Self::ColMajorTwoBand {
                p_mid,
                m_left,
                m_right,
                u: u_vec,
            }
        } else {
            let mut m_upper = Mat::<f64>::zeros(p, p);
            for j in 0..p {
                for k in 0..=j {
                    m_upper[(k, j)] = m_t[(j, k)];
                }
            }
            Self::ColMajorSingle { m_upper, u: u_vec }
        }
    }
}

struct DiagScratch {
    prod_ws: ProductWorkspace,
    z_a: Mat<f64>,
    z_b: Mat<f64>,
    h_tile: Vec<f64>,
}

impl DiagScratch {
    fn new(factor: &LeverageFactor, tile_rows: usize) -> Self {
        match factor {
            LeverageFactor::RowMajorSingle { m_pad, .. } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(m_pad.nrows(), tile_rows),
                z_b: Mat::<f64>::zeros(0, 0),
                h_tile: Vec::new(),
            },
            LeverageFactor::RowMajorTwoBand { m_top, m_bot, .. } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(m_top.nrows(), tile_rows),
                z_b: Mat::<f64>::zeros(m_bot.nrows(), tile_rows),
                h_tile: Vec::new(),
            },
            LeverageFactor::ColMajorSingle { m_upper, .. } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(tile_rows, m_upper.ncols()),
                z_b: Mat::<f64>::zeros(0, 0),
                h_tile: vec![0.0_f64; tile_rows],
            },
            LeverageFactor::ColMajorTwoBand { p_mid, m_right, .. } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(tile_rows, (*p_mid).max(m_right.ncols())),
                z_b: Mat::<f64>::zeros(0, 0),
                h_tile: vec![0.0_f64; tile_rows],
            },
        }
    }
}

struct RidgeDiagCtx<'a> {
    x_src: MatRef<'a, f64>,
    coefficients: &'a [f64],
    factor: &'a LeverageFactor,
    mean_shift: f64,
    y_mean_hi: f64,
    y_mean_lo: f64,
    base_h: f64,
    subtract_mean: bool,
    tile_rows: usize,
}

struct DiagChunkAccum {
    df: NeumaierSum,
    rss: NeumaierSum,
    loocv: NeumaierSum,
}

impl DiagChunkAccum {
    fn new() -> Self {
        Self {
            df: NeumaierSum::new(),
            rss: NeumaierSum::new(),
            loocv: NeumaierSum::new(),
        }
    }
}

struct DiagChunkStats {
    df: f64,
    rss: f64,
    loocv: f64,
    non_finite: bool,
}

impl DiagChunkStats {
    fn non_finite() -> Self {
        Self {
            df: 0.0,
            rss: 0.0,
            loocv: 0.0,
            non_finite: true,
        }
    }
}

#[inline]
fn accumulate_diag_row(
    ctx: &RidgeDiagCtx<'_>,
    hci: f64,
    yci: f64,
    fit_slot: &mut f64,
    res_slot: &mut f64,
    acc: &mut DiagChunkAccum,
) -> bool {
    let fit_c = *fit_slot - ctx.mean_shift;
    let resid = yci - fit_c;
    let fitted_val = (fit_c + ctx.y_mean_lo) + ctx.y_mean_hi;
    if !(hci.is_finite() && resid.is_finite() && fitted_val.is_finite()) {
        return false;
    }
    *fit_slot = fitted_val;
    *res_slot = resid;
    acc.df.add(hci);
    acc.rss.add(resid * resid);
    let om_h = (1.0 - (ctx.base_h + hci)).max(1e-12);
    let loo_r = resid / om_h;
    acc.loocv.add(loo_r * loo_r);
    true
}

fn eval_diag_chunk(
    ctx: &RidgeDiagCtx<'_>,
    start: usize,
    fit_chunk: &mut [f64],
    res_chunk: &mut [f64],
    yc_chunk: &[f64],
    scratch: &mut DiagScratch,
) -> SoResult<DiagChunkStats> {
    let len = fit_chunk.len();
    let x_chunk = ctx.x_src.subrows(start, len).map_err(map_error)?;
    match mat_vec_mul_into(x_chunk, ctx.coefficients, fit_chunk) {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => return Ok(DiagChunkStats::non_finite()),
        Err(err) => return Err(err),
    }

    let mut acc = DiagChunkAccum::new();
    let mut t0 = 0_usize;
    while t0 < len {
        let kb = (len - t0).min(ctx.tile_rows);
        let x_tile = x_chunk.subrows(t0, kb).map_err(map_error)?;
        let fit_tile = &mut fit_chunk[t0..t0 + kb];
        let res_tile = &mut res_chunk[t0..t0 + kb];
        let yc_tile = &yc_chunk[t0..t0 + kb];

        match ctx.factor {
            LeverageFactor::RowMajorSingle { m_pad, u_pad } => {
                let xt_tile = x_tile.transpose();
                let z_mut = scratch.z_a.as_mut().subcols_mut(0, kb).map_err(map_error)?;
                match scratch
                    .prod_ws
                    .mul_into(0.0, z_mut, 1.0, m_pad.as_ref(), xt_tile)
                {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => {
                        return Ok(DiagChunkStats::non_finite());
                    }
                    Err(err) => return Err(err),
                }
                let z_ref = scratch.z_a.as_ref().subcols(0, kb).map_err(map_error)?;
                let Some(z_flat) = z_ref.try_as_col_major_slice() else {
                    return Ok(DiagChunkStats::non_finite());
                };
                let p_pad = m_pad.nrows();
                for (((z_col, &yci), fit_slot), res_slot) in z_flat
                    .chunks_exact(p_pad)
                    .zip(yc_tile.iter())
                    .zip(fit_tile.iter_mut())
                    .zip(res_tile.iter_mut())
                {
                    let hci = if ctx.subtract_mean {
                        sum_sq_diff(z_col, u_pad)
                    } else {
                        sum_sq_slice(z_col)
                    };
                    if !accumulate_diag_row(ctx, hci, yci, fit_slot, res_slot, &mut acc) {
                        return Ok(DiagChunkStats::non_finite());
                    }
                }
            }
            LeverageFactor::RowMajorTwoBand {
                p_mid,
                m_top,
                m_bot,
                u_top,
                u_bot,
            } => {
                let xt_tile = x_tile.transpose();
                let xt_top = xt_tile.subrows(0, *p_mid).map_err(map_error)?;
                let z_top_mut = scratch.z_a.as_mut().subcols_mut(0, kb).map_err(map_error)?;
                match scratch
                    .prod_ws
                    .mul_into(0.0, z_top_mut, 1.0, m_top.as_ref(), xt_top)
                {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => {
                        return Ok(DiagChunkStats::non_finite());
                    }
                    Err(err) => return Err(err),
                }
                let z_bot_mut = scratch.z_b.as_mut().subcols_mut(0, kb).map_err(map_error)?;
                match scratch
                    .prod_ws
                    .mul_into(0.0, z_bot_mut, 1.0, m_bot.as_ref(), xt_tile)
                {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => {
                        return Ok(DiagChunkStats::non_finite());
                    }
                    Err(err) => return Err(err),
                }
                let z_top_ref = scratch.z_a.as_ref().subcols(0, kb).map_err(map_error)?;
                let z_bot_ref = scratch.z_b.as_ref().subcols(0, kb).map_err(map_error)?;
                let (Some(zt_flat), Some(zb_flat)) = (
                    z_top_ref.try_as_col_major_slice(),
                    z_bot_ref.try_as_col_major_slice(),
                ) else {
                    return Ok(DiagChunkStats::non_finite());
                };
                let top_rows = m_top.nrows();
                let bot_rows = m_bot.nrows();
                for ((((zt_col, zb_col), &yci), fit_slot), res_slot) in zt_flat
                    .chunks_exact(top_rows)
                    .zip(zb_flat.chunks_exact(bot_rows))
                    .zip(yc_tile.iter())
                    .zip(fit_tile.iter_mut())
                    .zip(res_tile.iter_mut())
                {
                    let hci = if ctx.subtract_mean {
                        sum_sq_diff(zt_col, u_top) + sum_sq_diff(zb_col, u_bot)
                    } else {
                        sum_sq_slice(zt_col) + sum_sq_slice(zb_col)
                    };
                    if !accumulate_diag_row(ctx, hci, yci, fit_slot, res_slot, &mut acc) {
                        return Ok(DiagChunkStats::non_finite());
                    }
                }
            }
            LeverageFactor::ColMajorSingle { m_upper, u } => {
                let p = m_upper.ncols();
                let z_mut = scratch
                    .z_a
                    .as_mut()
                    .submatrix_mut(0, 0, kb, p)
                    .map_err(map_error)?;
                match scratch
                    .prod_ws
                    .mul_into(0.0, z_mut, 1.0, x_tile, m_upper.as_ref())
                {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => {
                        return Ok(DiagChunkStats::non_finite());
                    }
                    Err(err) => return Err(err),
                }
                let z_ref = scratch
                    .z_a
                    .as_ref()
                    .submatrix(0, 0, kb, p)
                    .map_err(map_error)?;
                let Some((z_data, z_stride)) = z_ref.try_strided_col_major() else {
                    return Ok(DiagChunkStats::non_finite());
                };
                let h_slice = &mut scratch.h_tile[..kb];
                h_slice.fill(0.0);
                for (j, &uj) in u.iter().enumerate() {
                    add_col_sq_diff(h_slice, &z_data[j * z_stride..j * z_stride + kb], uj);
                }
                for (((&hci, &yci), fit_slot), res_slot) in h_slice
                    .iter()
                    .zip(yc_tile.iter())
                    .zip(fit_tile.iter_mut())
                    .zip(res_tile.iter_mut())
                {
                    if !accumulate_diag_row(ctx, hci, yci, fit_slot, res_slot, &mut acc) {
                        return Ok(DiagChunkStats::non_finite());
                    }
                }
            }
            LeverageFactor::ColMajorTwoBand {
                p_mid,
                m_left,
                m_right,
                u,
            } => {
                let right_cols = m_right.ncols();
                let h_slice = &mut scratch.h_tile[..kb];
                h_slice.fill(0.0);

                let x_left = x_tile.subcols(0, *p_mid).map_err(map_error)?;
                let z_left_mut = scratch
                    .z_a
                    .as_mut()
                    .submatrix_mut(0, 0, kb, *p_mid)
                    .map_err(map_error)?;
                match scratch
                    .prod_ws
                    .mul_into(0.0, z_left_mut, 1.0, x_left, m_left.as_ref())
                {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => {
                        return Ok(DiagChunkStats::non_finite());
                    }
                    Err(err) => return Err(err),
                }
                let z_left_ref = scratch
                    .z_a
                    .as_ref()
                    .submatrix(0, 0, kb, *p_mid)
                    .map_err(map_error)?;
                let Some((zl_data, zl_stride)) = z_left_ref.try_strided_col_major() else {
                    return Ok(DiagChunkStats::non_finite());
                };
                for (j, &uj) in u[..*p_mid].iter().enumerate() {
                    add_col_sq_diff(h_slice, &zl_data[j * zl_stride..j * zl_stride + kb], uj);
                }

                let z_right_mut = scratch
                    .z_a
                    .as_mut()
                    .submatrix_mut(0, 0, kb, right_cols)
                    .map_err(map_error)?;
                match scratch
                    .prod_ws
                    .mul_into(0.0, z_right_mut, 1.0, x_tile, m_right.as_ref())
                {
                    Ok(()) => {}
                    Err(SoError::NumericalInstability(_)) => {
                        return Ok(DiagChunkStats::non_finite());
                    }
                    Err(err) => return Err(err),
                }
                let z_right_ref = scratch
                    .z_a
                    .as_ref()
                    .submatrix(0, 0, kb, right_cols)
                    .map_err(map_error)?;
                let Some((zr_data, zr_stride)) = z_right_ref.try_strided_col_major() else {
                    return Ok(DiagChunkStats::non_finite());
                };
                for (j, &uj) in u[*p_mid..].iter().enumerate() {
                    add_col_sq_diff(h_slice, &zr_data[j * zr_stride..j * zr_stride + kb], uj);
                }

                for (((&hci, &yci), fit_slot), res_slot) in h_slice
                    .iter()
                    .zip(yc_tile.iter())
                    .zip(fit_tile.iter_mut())
                    .zip(res_tile.iter_mut())
                {
                    if !accumulate_diag_row(ctx, hci, yci, fit_slot, res_slot, &mut acc) {
                        return Ok(DiagChunkStats::non_finite());
                    }
                }
            }
        }
        t0 += kb;
    }

    Ok(DiagChunkStats {
        df: acc.df.sum(),
        rss: acc.rss.sum(),
        loocv: acc.loocv.sum(),
        non_finite: false,
    })
}

/// Equilibrated-Cholesky + tiled BLAS-3 leverage fast path for fixed-$\lambda$ Ridge regression
/// ($\lambda > 0$, $p \le n$).
///
/// Returns `Ok(None)` to trigger exact SVD fallback (`RidgeSvdCache`) whenever $\lambda = 0$,
/// $p > n$, scales risk overflow/underflow, a column lies near SVD's singular-value truncation
/// boundary, Cholesky fails, the equilibrated spectral condition upper bound exceeds $4 \times 10^3$,
/// or the KKT normal-equation residual exceeds $10^{-11}$.
fn try_fit_ridge_cholesky(
    x: MatRef<'_, f64>,
    y: &[f64],
    lambda: f64,
    fit_intercept: bool,
) -> SoResult<Option<RidgeFit>> {
    let n = x.nrows();
    let p = x.ncols();
    let chunk_rows = ridge_chunk_rows(n.max(1), p.max(1));
    let use_par = ridge_use_par(n, p, chunk_rows);
    try_fit_ridge_cholesky_with_par(x, y, lambda, fit_intercept, use_par)
}

fn try_fit_ridge_cholesky_with_par(
    x: MatRef<'_, f64>,
    y: &[f64],
    lambda: f64,
    fit_intercept: bool,
    use_par: bool,
) -> SoResult<Option<RidgeFit>> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "RidgeModel: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "RidgeModel response y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if lambda <= 0.0 || p > n || !(1e-100..=1e100).contains(&lambda) {
        return Ok(None);
    }

    // Phase 0: Scan & center `y`. If `y` is non-finite or outside ordinary scale, validate `x`
    // first (preserving `validate_xy` error precedence) before reporting `y` or falling back to SVD.
    let cy = scan_and_center_y(y, fit_intercept)?;
    if cy.y_non_finite || (cy.y_max > 0.0 && !(1e-100..=1e100).contains(&cy.y_max)) {
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
        return Ok(None);
    }
    let y_c: &[f64] = cy.y_c_owned.as_deref().unwrap_or(y);

    // Phase 1: Fused layout-aware scan + deterministic chunked Gram + X^T y_c.
    let chunk_rows = ridge_chunk_rows(n, p);
    let par_enabled = use_par && n > chunk_rows;
    let raw = compute_raw_gram_and_xty(x, y_c, chunk_rows, par_enabled)?;
    if raw.non_finite_x {
        validate_finite_mat("x", x)?;
        return Ok(None);
    }
    if raw.x_max == 0.0 || !(1e-100..=1e100).contains(&raw.x_max) {
        return Ok(None);
    }
    let Some((g_raw, c_raw)) = raw.gram_opt else {
        return Ok(None);
    };

    // Phase 2: Centering check (zero-copy shift-safe vs explicit 2-pass / two-part exact).
    let nf = n as f64;
    let mut x_mean_hi = vec![0.0_f64; p];
    let mut x_mean_lo = vec![0.0_f64; p];
    let mut x_c_owned: Option<Mat<f64>> = None;

    let (g_c, rhs_c) = if !fit_intercept {
        (g_raw, c_raw)
    } else {
        for (dst, &s) in x_mean_hi.iter_mut().zip(raw.x_sums.iter()) {
            *dst = s / nf;
        }
        let mut needs_explicit_center = false;
        let mut needs_exact_center = false;
        for (j, &xm) in x_mean_hi.iter().enumerate() {
            let g_jj = g_raw[(j, j)];
            if !g_jj.is_finite() || g_jj < 0.0 {
                return Ok(None);
            }
            let mean_term = nf * xm * xm;
            if mean_term > 0.25 * g_jj {
                needs_explicit_center = true;
                if mean_term > 0.999_999 * g_jj {
                    needs_exact_center = true;
                    break;
                }
            }
        }

        if !needs_explicit_center {
            // Zero-copy centered Gram: G_c = X^T X - n * x_mean * x_mean^T (<= 0.5 bit loss).
            let mut g = g_raw;
            for (j, &xmj) in x_mean_hi.iter().enumerate() {
                let n_xmj = nf * xmj;
                for (i, &xmi) in x_mean_hi.iter().enumerate().take(j + 1) {
                    let val = g[(i, j)] - xmi * n_xmj;
                    g[(i, j)] = val;
                    g[(j, i)] = val;
                }
                if g[(j, j)] < 0.0 {
                    g[(j, j)] = 0.0;
                }
            }
            let mut c = c_raw;
            let mut yc_sum = NeumaierSum::new();
            for &yi in y_c {
                yc_sum.add(yi);
            }
            let yc_total = yc_sum.sum();
            if yc_total != 0.0 {
                for (cj, &xmj) in c.iter_mut().zip(x_mean_hi.iter()) {
                    *cj -= xmj * yc_total;
                }
            }
            (g, c)
        } else if !needs_exact_center {
            // Moderately shifted columns (e.g. Uniform(0, 1)): layout-aware fast 2-pass centering.
            let mut x_c = Mat::<f64>::zeros(n, p);
            if let Some(src_col) = x.try_as_col_major_slice()
                && let Some(dst) = x_c.try_as_col_major_slice_mut()
            {
                for (j, (s_col, d_col)) in src_col
                    .chunks_exact(n)
                    .zip(dst.chunks_exact_mut(n))
                    .enumerate()
                {
                    let m0 = x_mean_hi[j];
                    let mut corr = 0.0_f64;
                    for &v in s_col {
                        corr += v - m0;
                    }
                    corr /= nf;
                    let (mh, ml) = two_sum(m0, corr);
                    x_mean_hi[j] = mh;
                    x_mean_lo[j] = ml;
                    for (out_v, &in_v) in d_col.iter_mut().zip(s_col.iter()) {
                        *out_v = (in_v - m0) - corr;
                    }
                }
            } else if let Some(src_row) = x.try_as_row_major_slice() {
                let mut corrs = vec![0.0_f64; p];
                for row in src_row.chunks_exact(p) {
                    for ((corr_slot, &v), &m0) in
                        corrs.iter_mut().zip(row.iter()).zip(x_mean_hi.iter())
                    {
                        *corr_slot += v - m0;
                    }
                }
                let m0_orig = x_mean_hi.clone();
                for (((xmh, xml), corr_slot), &m0) in x_mean_hi
                    .iter_mut()
                    .zip(x_mean_lo.iter_mut())
                    .zip(corrs.iter_mut())
                    .zip(m0_orig.iter())
                {
                    *corr_slot /= nf;
                    let (mh, ml) = two_sum(m0, *corr_slot);
                    *xmh = mh;
                    *xml = ml;
                }
                for (i, row) in src_row.chunks_exact(p).enumerate() {
                    for (j, ((&v, &m0), &corr)) in
                        row.iter().zip(m0_orig.iter()).zip(corrs.iter()).enumerate()
                    {
                        x_c[(i, j)] = (v - m0) - corr;
                    }
                }
            } else {
                for (j, (xmh, xml)) in x_mean_hi.iter_mut().zip(x_mean_lo.iter_mut()).enumerate() {
                    let m0 = *xmh;
                    let mut corr = 0.0_f64;
                    for i in 0..n {
                        corr += x[(i, j)] - m0;
                    }
                    corr /= nf;
                    let (mh, ml) = two_sum(m0, corr);
                    *xmh = mh;
                    *xml = ml;
                    for i in 0..n {
                        x_c[(i, j)] = (x[(i, j)] - m0) - corr;
                    }
                }
            }
            let Some((g, c)) =
                compute_centered_gram_and_xty(x_c.as_ref(), y_c, chunk_rows, par_enabled)?
            else {
                return Ok(None);
            };
            x_c_owned = Some(x_c);
            (g, c)
        } else {
            // Severely shifted or constant columns (+1e7, +2^48): exact two-part centering.
            let mut x_c = Mat::<f64>::zeros(n, p);
            let mut col_buf = vec![0.0_f64; n];
            for (j, (xmh, xml)) in x_mean_hi.iter_mut().zip(x_mean_lo.iter_mut()).enumerate() {
                if let Some(src_col) = x.try_as_col_major_slice() {
                    col_buf.copy_from_slice(&src_col[j * n..(j + 1) * n]);
                } else {
                    for (i, slot) in col_buf.iter_mut().enumerate() {
                        *slot = x[(i, j)];
                    }
                }
                let parts = accurate_mean_and_residuals(&col_buf)?;
                *xmh = parts.mean;
                *xml = parts.mean_lo;
                if let Some(dst) = x_c.try_as_col_major_slice_mut() {
                    dst[j * n..(j + 1) * n].copy_from_slice(&parts.residuals);
                } else {
                    for (i, &r) in parts.residuals.iter().enumerate() {
                        x_c[(i, j)] = r;
                    }
                }
            }
            let Some((g, c)) =
                compute_centered_gram_and_xty(x_c.as_ref(), y_c, chunk_rows, par_enabled)?
            else {
                return Ok(None);
            };
            x_c_owned = Some(x_c);
            (g, c)
        }
    };

    // Guard against zero-variance designs or near-zero columns at SVD's truncation boundary.
    let mut g_max = 0.0_f64;
    for j in 0..p {
        let gjj = g_c[(j, j)];
        if !gjj.is_finite() || gjj < 0.0 {
            return Ok(None);
        }
        if gjj > g_max {
            g_max = gjj;
        }
    }
    if g_max == 0.0 {
        return Ok(None);
    }
    let thresh_ratio = 10.0 * (n.max(p) as f64) * f64::EPSILON;
    let trunc_sq = thresh_ratio * thresh_ratio * (p as f64) * g_max;
    for (j, &cj) in rhs_c.iter().enumerate() {
        let gjj = g_c[(j, j)];
        if gjj <= trunc_sq && (gjj > 0.0 || cj != 0.0) {
            return Ok(None);
        }
    }

    // Unit-diagonal equilibration: A_eq = D^{-1} (G_c + lambda I) D^{-1}.
    let mut inv_d = Vec::with_capacity(p);
    for j in 0..p {
        let a_jj = g_c[(j, j)] + lambda;
        if !a_jj.is_finite() || a_jj <= 0.0 {
            return Ok(None);
        }
        let s = 1.0 / a_jj.sqrt();
        if !s.is_finite() || s == 0.0 {
            return Ok(None);
        }
        inv_d.push(s);
    }

    let mut a_eq = Mat::<f64>::zeros(p, p);
    let mut norm1_a_eq = 0.0_f64;
    for (j, &idj) in inv_d.iter().enumerate() {
        a_eq[(j, j)] = 1.0;
        let mut col_l1 = 1.0_f64;
        for (i, &idi) in inv_d.iter().enumerate() {
            if i != j {
                let sym_ij = g_c[(i, j)].midpoint(g_c[(j, i)]);
                let val = (sym_ij * idi) * idj;
                if !val.is_finite() {
                    return Ok(None);
                }
                a_eq[(i, j)] = val;
                col_l1 += val.abs();
            }
        }
        if col_l1 > norm1_a_eq {
            norm1_a_eq = col_l1;
        }
    }

    let chol = match if !par_enabled || p <= 128 {
        CholeskySolver::factor_with_par(a_eq.as_ref(), Par::Seq)
    } else {
        CholeskySolver::factor(a_eq.as_ref())
    } {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };

    let l = chol.lower_factor();
    for j in 0..p {
        let ljj = l[(j, j)];
        if !ljj.is_finite() || ljj <= 1e-3 {
            return Ok(None);
        }
    }

    // Simultaneously invert L -> L^{-1} for:
    // (a) rigorous spectral condition bound kappa_2(A_eq) <= ||A_eq||_1 * ||L^{-1}||_F^2 <= 4000,
    // (b) lower-triangular scaled leverage factor M^T = L^{-1} D^{-1}.
    let mut frob_l_inv_sq = 0.0_f64;
    let mut m_t = Mat::<f64>::zeros(p, p);
    let mut col_u = vec![0.0_f64; p];
    for (k, &idk) in inv_d.iter().enumerate() {
        let diag_val = 1.0 / l[(k, k)];
        col_u[k] = diag_val;
        let scaled_diag = diag_val * idk;
        if !scaled_diag.is_finite() {
            return Ok(None);
        }
        m_t[(k, k)] = scaled_diag;
        let mut col_sq = diag_val * diag_val;
        for i in (k + 1)..p {
            let mut sum = 0.0_f64;
            for (offset, &um) in col_u[k..i].iter().enumerate() {
                sum += l[(i, k + offset)] * um;
            }
            let ui = -sum / l[(i, i)];
            col_u[i] = ui;
            col_sq += ui * ui;
            let scaled = ui * idk;
            if !scaled.is_finite() {
                return Ok(None);
            }
            m_t[(i, k)] = scaled;
        }
        frob_l_inv_sq += col_sq;
    }
    let cond_upper = norm1_a_eq * frob_l_inv_sq;
    if !cond_upper.is_finite() || cond_upper > 4_000.0 {
        return Ok(None);
    }

    // Solve L L^T z = D^{-1} c in place and unscale beta = D^{-1} z.
    let mut sol = Vec::with_capacity(p);
    for (&cj, &idj) in rhs_c.iter().zip(inv_d.iter()) {
        let v = cj * idj;
        if !v.is_finite() {
            return Ok(None);
        }
        sol.push(v);
    }
    if solve_lower_in_place(l, &mut sol).is_err()
        || solve_lower_transpose_in_place(l, &mut sol).is_err()
    {
        return Ok(None);
    }
    for (bj, &idj) in sol.iter_mut().zip(inv_d.iter()) {
        *bj *= idj;
        if !bj.is_finite() {
            return Ok(None);
        }
    }
    let coefficients = sol;

    // Exact KKT normal-equation residual guard: ||(G_c + lambda I) beta - c||_inf.
    let mut max_res = 0.0_f64;
    let mut max_scale = 0.0_f64;
    for (i, (&ci, &bi)) in rhs_c.iter().zip(coefficients.iter()).enumerate() {
        let mut lhs = lambda * bi;
        let mut abs_lhs = lhs.abs();
        for (j, &bj) in coefficients.iter().enumerate() {
            let term = g_c[(i, j)] * bj;
            lhs += term;
            abs_lhs += term.abs();
        }
        let res = (lhs - ci).abs();
        if !res.is_finite() {
            return Ok(None);
        }
        if res > max_res {
            max_res = res;
        }
        let sc = ci.abs().max(abs_lhs);
        if sc > max_scale {
            max_scale = sc;
        }
    }
    if max_scale > 0.0 && max_res > 1e-11 * max_scale {
        return Ok(None);
    }

    let intercept = if fit_intercept {
        let Ok(b0) = compensated_intercept(
            cy.y_mean_hi,
            cy.y_mean_lo,
            &x_mean_hi,
            Some(&x_mean_lo),
            &coefficients,
        ) else {
            return Ok(None);
        };
        b0
    } else {
        0.0
    };

    // Phase 3: Parallel L2-tiled BLAS-3 exact diagnostics (`fitted`, `residuals`, `effective_df`,
    // `gcv`, `loocv`) with zero N x p temporary allocation.
    let x_src = match x_c_owned {
        Some(ref xc) => xc.as_ref(),
        None => x,
    };
    let subtract_mean = x_c_owned.is_none() && fit_intercept;
    let mean_shift = if subtract_mean {
        match dot(&x_mean_hi, &coefficients) {
            Ok(v) if v.is_finite() => v,
            _ => return Ok(None),
        }
    } else {
        0.0
    };

    let mut u_vec = vec![0.0_f64; p];
    if subtract_mean {
        for (i, u_slot) in u_vec.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (k, &xmk) in x_mean_hi.iter().enumerate().take(i + 1) {
                acc += m_t[(i, k)] * xmk;
            }
            if !acc.is_finite() {
                return Ok(None);
            }
            *u_slot = acc;
        }
    }

    let use_row_major_kernel = x_src.is_row_major() && !x_src.is_col_major();
    let factor = LeverageFactor::from_lower_m_t(m_t.as_ref(), u_vec, use_row_major_kernel);
    let tile_rows = RIDGE_DIAG_TILE_ROWS.min(chunk_rows);
    let base_df = if fit_intercept { 1.0 } else { 0.0 };
    let base_h = if fit_intercept { 1.0 / nf } else { 0.0 };
    let diag_ctx = RidgeDiagCtx {
        x_src,
        coefficients: &coefficients,
        factor: &factor,
        mean_shift,
        y_mean_hi: cy.y_mean_hi,
        y_mean_lo: cy.y_mean_lo,
        base_h,
        subtract_mean,
        tile_rows,
    };

    let mut fitted = vec![0.0_f64; n];
    let mut residuals = vec![0.0_f64; n];

    let chunk_stats: Vec<DiagChunkStats> = if par_enabled {
        fitted
            .par_chunks_mut(chunk_rows)
            .zip(residuals.par_chunks_mut(chunk_rows))
            .zip(y_c.par_chunks(chunk_rows))
            .enumerate()
            .map_init(
                || DiagScratch::new(&factor, tile_rows),
                |scratch, (c_idx, ((fit_chunk, res_chunk), yc_chunk))| {
                    let start = c_idx * chunk_rows;
                    eval_diag_chunk(&diag_ctx, start, fit_chunk, res_chunk, yc_chunk, scratch)
                },
            )
            .collect::<SoResult<Vec<_>>>()?
    } else {
        let mut scratch = DiagScratch::new(&factor, tile_rows);
        let mut out = Vec::with_capacity(n.div_ceil(chunk_rows));
        for (c_idx, ((fit_chunk, res_chunk), yc_chunk)) in fitted
            .chunks_mut(chunk_rows)
            .zip(residuals.chunks_mut(chunk_rows))
            .zip(y_c.chunks(chunk_rows))
            .enumerate()
        {
            let start = c_idx * chunk_rows;
            out.push(eval_diag_chunk(
                &diag_ctx,
                start,
                fit_chunk,
                res_chunk,
                yc_chunk,
                &mut scratch,
            )?);
        }
        out
    };

    let mut df_sum = NeumaierSum::new();
    let mut rss_sum = NeumaierSum::new();
    let mut loocv_sum = NeumaierSum::new();
    for st in chunk_stats {
        if st.non_finite {
            return Ok(None);
        }
        df_sum.add(st.df);
        rss_sum.add(st.rss);
        loocv_sum.add(st.loocv);
    }

    let effective_df = base_df + df_sum.sum();
    let rss = rss_sum.sum();
    let denom_gcv = (1.0 - effective_df / nf).max(1e-12);
    let gcv = (rss / nf) / (denom_gcv * denom_gcv);
    let loocv = loocv_sum.sum() / nf;
    if !effective_df.is_finite() || !gcv.is_finite() || !loocv.is_finite() {
        return Ok(None);
    }

    Ok(Some(RidgeFit {
        intercept,
        coefficients,
        lambda,
        effective_df,
        gcv,
        loocv,
        fitted,
        residuals,
    }))
}

/// SVD closed-form Ridge regression with $O(np)$ analytic GCV and LOOCV, plus non-negative Ridge.
#[derive(Debug, Clone, Copy, Default)]
pub struct RidgeModel;

impl RidgeModel {
    /// Fit Ridge regression at fixed penalty `lambda >= 0`.
    ///
    /// Uses an equilibrated-Cholesky + tiled BLAS-3 leverage fast path for well-conditioned
    /// $\lambda > 0, p \le n$, falling back seamlessly to exact thin SVD (`RidgeSvdCache`)
    /// for $\lambda = 0$, $p > n$, extreme scales, or ill-conditioned designs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or negative `lambda`.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambda: f64,
        fit_intercept: bool,
    ) -> SoResult<RidgeFit> {
        validate_non_negative("lambda", lambda)?;
        if let Some(fast_fit) = try_fit_ridge_cholesky(x, y, lambda, fit_intercept)? {
            return Ok(fast_fit);
        }
        let cache = RidgeSvdCache::build(x, y, fit_intercept)?;
        cache.eval_lambda(lambda)
    }

    /// Fit non-negative Ridge regression ($\beta \ge 0$, unpenalized intercept when
    /// `fit_intercept == true`) at fixed penalty `lambda >= 0`.
    ///
    /// Minimizes $\|y - \beta_0 - X \beta\|_2^2 + \lambda \|\beta\|_2^2$ subject to $\beta \ge 0$,
    /// sharing exact parity with [`solve_ridge_gram`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, negative `lambda`, or solver non-convergence.
    pub fn fit_non_negative(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambda: f64,
        fit_intercept: bool,
    ) -> SoResult<RidgeFit> {
        validate_non_negative("lambda", lambda)?;
        let centered = CenteredXyData::build(x, y, fit_intercept)?;
        let n = centered.y_c.len();
        let p = centered.x_work.ncols();
        let (x_tilde, g_tilde, c_tilde, sx, sy) = centered.build_equilibrated_gram()?;
        let lam_tilde = (lambda / sx) / sx;
        let coefficients = if !lam_tilde.is_finite() {
            vec![0.0_f64; p]
        } else {
            let gram_tilde = GramSufficientStats {
                xtx: g_tilde.as_ref(),
                xty: &c_tilde,
                n,
                x_mean: None,
                y_mean: None,
            };
            let gfit = solve_ridge_gram(&gram_tilde, lam_tilde, true)?;
            let coef: Vec<f64> = gfit.coefficients.iter().map(|&b| (b * sy) / sx).collect();
            if coef.iter().any(|v| !v.is_finite()) {
                return Err(SoError::NumericalInstability(
                    "RidgeModel::fit_non_negative: unscaled coefficients overflowed f64".to_owned(),
                ));
            }
            coef
        };
        centered.build_non_negative_fit(
            x_tilde.as_ref(),
            g_tilde.as_ref(),
            lambda,
            lam_tilde,
            coefficients,
        )
    }

    /// Select optimal Ridge penalty $\hat{\lambda}$ via exact analytic GCV or LOOCV
    /// from a single thin SVD factorization.
    ///
    /// When `lambdas` is `None`, automatically evaluates a 60-point log-spaced grid spanning
    /// $[10^{-5} \sigma_{\max}^2, 10^{2} \sigma_{\max}^2]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, empty `lambdas`, or negative penalty values.
    pub fn fit_cv(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambdas: Option<&[f64]>,
        criterion: RidgeCvCriterion,
        fit_intercept: bool,
    ) -> SoResult<RidgeCvFit> {
        Self::fit_cv_with_options(x, y, lambdas, criterion, fit_intercept, false)
    }

    /// Select optimal Ridge penalty $\hat{\lambda}$ via GCV or LOOCV, with optional
    /// non-negativity constraint $\beta \ge 0$.
    ///
    /// When `non_negative == false`, evaluates the entire grid in $O(np)$ from a single thin SVD.
    /// When `non_negative == true`, forms an equilibrated $p \times p$ centered Gram matrix once
    /// and evaluates a warm-started non-negative coordinate-descent path with active-set analytic
    /// GCV/LOOCV.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, empty `lambdas`, negative penalties, or solver
    /// non-convergence.
    pub fn fit_cv_with_options(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambdas: Option<&[f64]>,
        criterion: RidgeCvCriterion,
        fit_intercept: bool,
        non_negative: bool,
    ) -> SoResult<RidgeCvFit> {
        if !non_negative {
            if let Some([lam]) = lambdas
                && lam.is_finite()
                && *lam > 0.0
            {
                let fit = Self::fit(x, y, *lam, fit_intercept)?;
                let sc = match criterion {
                    RidgeCvCriterion::Gcv => fit.gcv,
                    RidgeCvCriterion::Loocv => fit.loocv,
                };
                let df = fit.effective_df;
                return Ok(RidgeCvFit {
                    best_fit: fit,
                    best_lambda: *lam,
                    lambdas: vec![*lam],
                    scores: vec![sc],
                    effective_dfs: vec![df],
                    criterion,
                });
            }

            let cache = RidgeSvdCache::build(x, y, fit_intercept)?;
            let grid: Vec<f64> = match lambdas {
                Some(lams) => {
                    if lams.is_empty() {
                        return Err(SoError::InvalidInput(
                            "RidgeModel::fit_cv: `lambdas` must be non-empty".to_owned(),
                        ));
                    }
                    for &lam in lams {
                        validate_non_negative("lambda", lam)?;
                    }
                    lams.to_vec()
                }
                None => {
                    let s_max = cache.svd.singular_values().first().copied().unwrap_or(0.0);
                    let ln_s2 = if s_max > 0.0 {
                        (2.0 * s_max.ln()).max(1e-290_f64.ln())
                    } else {
                        0.0
                    };
                    let mut grid = default_ridge_lambdas_from_log_dmax(ln_s2, 60)?;
                    grid.reverse();
                    grid
                }
            };

            let mut scores = Vec::with_capacity(grid.len());
            let mut effective_dfs = Vec::with_capacity(grid.len());

            if criterion == RidgeCvCriterion::Gcv {
                let proj_full = mat_vec_mul(cache.svd.u(), &cache.u_t_yc)?;
                let mut r_perp_sum = NeumaierSum::new();
                for (&yci, &pi) in cache.y_c.iter().zip(proj_full.iter()) {
                    let diff = yci - pi;
                    r_perp_sum.add(diff * diff);
                }
                let r_perp_sq = r_perp_sum.sum();
                if r_perp_sq.is_finite() {
                    let mut best_idx: Option<usize> = None;
                    let mut best_score = f64::INFINITY;
                    let mut fast_ok = true;
                    for (idx, &lam) in grid.iter().enumerate() {
                        if let Some((sc, df)) = cache.eval_gcv_fast(lam, r_perp_sq) {
                            scores.push(sc);
                            effective_dfs.push(df);
                            if sc < best_score {
                                best_score = sc;
                                best_idx = Some(idx);
                            }
                        } else {
                            fast_ok = false;
                            break;
                        }
                    }
                    if fast_ok {
                        let win_idx = best_idx.ok_or_else(|| {
                            SoError::NumericalInstability(
                                "RidgeModel::fit_cv found no finite score".to_owned(),
                            )
                        })?;
                        let best = cache.eval_lambda(grid[win_idx])?;
                        let best_lambda = best.lambda;
                        return Ok(RidgeCvFit {
                            best_fit: best,
                            best_lambda,
                            lambdas: grid,
                            scores,
                            effective_dfs,
                            criterion,
                        });
                    }
                    scores.clear();
                    effective_dfs.clear();
                }
            }

            let mut best_fit: Option<RidgeFit> = None;
            let mut best_score = f64::INFINITY;

            for &lam in &grid {
                let fit = cache.eval_lambda(lam)?;
                let sc = match criterion {
                    RidgeCvCriterion::Gcv => fit.gcv,
                    RidgeCvCriterion::Loocv => fit.loocv,
                };
                scores.push(sc);
                effective_dfs.push(fit.effective_df);
                if sc < best_score {
                    best_score = sc;
                    best_fit = Some(fit);
                }
            }

            let best = best_fit.ok_or_else(|| {
                SoError::NumericalInstability("RidgeModel::fit_cv found no finite score".to_owned())
            })?;
            let best_lambda = best.lambda;
            return Ok(RidgeCvFit {
                best_fit: best,
                best_lambda,
                lambdas: grid,
                scores,
                effective_dfs,
                criterion,
            });
        }

        // Non-negative path via single equilibrated Gram matrix + warm-started coordinate descent.
        let centered = CenteredXyData::build(x, y, fit_intercept)?;
        let n = centered.y_c.len();
        let p = centered.x_work.ncols();
        let (x_tilde, g_tilde, c_tilde, sx, sy) = centered.build_equilibrated_gram()?;
        let gram_tilde = GramSufficientStats {
            xtx: g_tilde.as_ref(),
            xty: &c_tilde,
            n,
            x_mean: None,
            y_mean: None,
        };
        let validated = gram_tilde.validate_psd()?;
        let grid: Vec<f64> = match lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "RidgeModel::fit_cv_with_options: `lambdas` must be non-empty".to_owned(),
                    ));
                }
                for &lam in lams {
                    validate_non_negative("lambda", lam)?;
                }
                lams.to_vec()
            }
            None => {
                let d_max_tilde = validated.eigenvalues.last().copied().unwrap_or(0.0);
                let ln_dmax = if d_max_tilde > 0.0 {
                    (d_max_tilde.ln() + 2.0 * sx.ln()).max(1e-290_f64.ln())
                } else {
                    0.0
                };
                let mut grid = default_ridge_lambdas_from_log_dmax(ln_dmax, 60)?;
                grid.reverse();
                grid
            }
        };

        // Evaluate all finite-lam_tilde points through solve_ridge_gram_path (warm-started CD +
        // Lawson-Hanson active-set fallback on collinear features), then unscale.
        let lam_tildes: Vec<f64> = grid.iter().map(|&lam| (lam / sx) / sx).collect();
        let finite_indices: Vec<usize> = (0..grid.len())
            .filter(|&idx| lam_tildes[idx].is_finite())
            .collect();
        let mut coefs_by_grid: Vec<Vec<f64>> = vec![vec![0.0_f64; p]; grid.len()];
        if !finite_indices.is_empty() {
            let finite_lams: Vec<f64> = finite_indices.iter().map(|&idx| lam_tildes[idx]).collect();
            let path_fits = solve_ridge_gram_path(&gram_tilde, &finite_lams, true)?;
            for (&orig_idx, gfit) in finite_indices.iter().zip(path_fits) {
                let unscaled: Vec<f64> = gfit.coefficients.iter().map(|&b| (b * sy) / sx).collect();
                if unscaled.iter().any(|v| !v.is_finite()) {
                    return Err(SoError::NumericalInstability(
                        "RidgeModel::fit_cv_with_options: unscaled coefficients overflowed f64"
                            .to_owned(),
                    ));
                }
                coefs_by_grid[orig_idx] = unscaled;
            }
        }

        let mut scores = Vec::with_capacity(grid.len());
        let mut effective_dfs = Vec::with_capacity(grid.len());
        let mut best_fit: Option<RidgeFit> = None;
        let mut best_score = f64::INFINITY;

        for (idx, (&lam, coef)) in grid.iter().zip(coefs_by_grid).enumerate() {
            let fit = centered.build_non_negative_fit(
                x_tilde.as_ref(),
                validated.g_psd.as_ref(),
                lam,
                lam_tildes[idx],
                coef,
            )?;
            let sc = match criterion {
                RidgeCvCriterion::Gcv => fit.gcv,
                RidgeCvCriterion::Loocv => fit.loocv,
            };
            scores.push(sc);
            effective_dfs.push(fit.effective_df);
            if sc < best_score {
                best_score = sc;
                best_fit = Some(fit);
            }
        }

        let best = best_fit.ok_or_else(|| {
            SoError::NumericalInstability(
                "RidgeModel::fit_cv_with_options found no finite score".to_owned(),
            )
        })?;
        let best_lambda = best.lambda;
        Ok(RidgeCvFit {
            best_fit: best,
            best_lambda,
            lambdas: grid,
            scores,
            effective_dfs,
            criterion,
        })
    }
}

// ============================================================================
// 2. ElasticNet & Lasso with Deterministic K-Fold CV (lambda_min & lambda_1se)
// ============================================================================

/// Cross-validated ElasticNet / Lasso solution with `lambda_min`, `lambda_1se`, and full path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElasticNetCvFit {
    /// Penalty $\lambda_{\min}$ minimizing mean K-fold CV MSE.
    pub lambda_min: f64,
    /// Largest penalty $\lambda_{1\text{se}} \ge \lambda_{\min}$ within 1 standard error of the minimum CV MSE.
    pub lambda_1se: f64,
    /// Candidate $\lambda$ grid in decreasing order.
    pub lambdas: Vec<f64>,
    /// Mean K-fold CV MSE for each $\lambda$.
    pub cv_mse: Vec<f64>,
    /// Standard error of CV MSE across folds for each $\lambda$.
    pub cv_se: Vec<f64>,
    /// Full-sample fit at `lambda_min`.
    pub fit_min: ElasticNetResult,
    /// Full-sample fit at `lambda_1se`.
    pub fit_1se: ElasticNetResult,
    /// Full-sample warm-started regularization path across `lambdas`.
    pub path: ElasticNetPathResult,
}

/// Generate a decreasing log-spaced `glmnet`-style $\lambda$ path starting at $\lambda_{\max}$.
fn auto_lambda_grid(
    x: MatRef<'_, f64>,
    y: &[f64],
    config: &CoordinateDescentConfig,
    n_lambdas: usize,
) -> SoResult<Vec<f64>> {
    let lam_max = compute_lambda_max(x, y, None, config)?.max(1e-8);
    let min_ratio = if x.nrows() < x.ncols() { 1e-2 } else { 1e-4 };
    log_lambda_grid(lam_max * min_ratio, lam_max, n_lambdas.max(2))
}

/// ElasticNet / Lasso regression backed by `so_optim::solve_elastic_net_cd` and strong-rules paths.
#[derive(Debug, Clone, Copy, Default)]
pub struct ElasticNetModel;

impl ElasticNetModel {
    /// Fit ElasticNet / Lasso at a single penalty `lambda >= 0`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`solve_elastic_net_cd`].
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambda: f64,
        config: &CoordinateDescentConfig,
    ) -> SoResult<ElasticNetResult> {
        solve_elastic_net_cd(x, y, None, lambda, config)
    }

    /// Predict linear responses $\hat{y} = \hat{\beta}_0 + X_{\text{new}} \hat{\beta}$ from
    /// a fitted [`ElasticNetResult`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_new.ncols() != fit.coef.len()`,
    /// [`SoError::NonFiniteInput`] if `x_new`, `fit.intercept`, or `fit.coef` contains
    /// non-finite values, or [`SoError::NumericalInstability`] if predictions overflow.
    pub fn predict(fit: &ElasticNetResult, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != fit.coef.len() {
            return Err(SoError::DimensionMismatch {
                context: "ElasticNetModel::predict x_new columns".to_owned(),
                expected: fit.coef.len(),
                actual: x_new.ncols(),
            });
        }
        if !fit.intercept.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "intercept".to_owned(),
                index: 0,
            });
        }
        validate_finite_slice("coef", &fit.coef)?;
        validate_finite_mat("x_new", x_new)?;
        let mut yhat = vec![fit.intercept; x_new.nrows()];
        if x_new.nrows() > 0 && x_new.ncols() > 0 {
            mat_vec_update(1.0, &mut yhat, 1.0, x_new, &fit.coef)?;
        }
        validate_finite_slice("predicted", &yhat).map_err(|_| {
            SoError::NumericalInstability(
                "ElasticNetModel::predict overflowed finite precision".to_owned(),
            )
        })?;
        Ok(yhat)
    }

    /// Run deterministic Rayon-parallel K-fold cross-validation along a warm-started
    /// ElasticNet regularization path, returning `lambda_min`, `lambda_1se`, and full path.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs, `n_folds < 2`, or `lambdas` are invalid.
    pub fn fit_cv(
        x: MatRef<'_, f64>,
        y: &[f64],
        lambdas: Option<&[f64]>,
        n_folds: usize,
        seed: u64,
        config: &CoordinateDescentConfig,
    ) -> SoResult<ElasticNetCvFit> {
        let (n, p) = validate_xy("ElasticNetModel::fit_cv", x, y)?;
        let mut grid: Vec<f64> = match lambdas {
            Some(lams) => {
                if lams.is_empty() {
                    return Err(SoError::InvalidInput(
                        "ElasticNetModel::fit_cv: `lambdas` must be non-empty".to_owned(),
                    ));
                }
                lams.to_vec()
            }
            None => auto_lambda_grid(x, y, config, 50)?,
        };
        // Sort decreasing for optimal warm-start strong-rule efficiency.
        grid.sort_by(|a, b| b.total_cmp(a));
        let k_lam = grid.len();

        let mut rng = SoRng::seed(seed);
        let folds = rng.kfold_indices(n, n_folds)?;

        let fold_mses: Vec<SoResult<Vec<f64>>> = (0..n_folds)
            .into_par_iter()
            .map(|f_idx| {
                let val_rows = &folds[f_idx];
                let mut is_val = vec![false; n];
                for &idx in val_rows {
                    is_val[idx] = true;
                }
                let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                let n_tr = train_rows.len();
                let x_tr = Mat::from_fn(n_tr, p, |r, j| x[(train_rows[r], j)]);
                let y_tr: Vec<f64> = train_rows.iter().map(|&i| y[i]).collect();

                let path_f = solve_elastic_net_path(x_tr.as_ref(), &y_tr, None, &grid, config)?;
                let mut mse_f = Vec::with_capacity(k_lam);
                let n_val = val_rows.len() as f64;
                for lam_idx in 0..k_lam {
                    let b0 = path_f.intercepts[lam_idx];
                    let coef = &path_f.coefs[lam_idx];
                    let mut sse = 0.0_f64;
                    for &row in val_rows {
                        let mut pred = b0;
                        for (j, &bj) in coef.iter().enumerate() {
                            if bj != 0.0 {
                                pred += x[(row, j)] * bj;
                            }
                        }
                        let diff = y[row] - pred;
                        sse += diff * diff;
                    }
                    mse_f.push(sse / n_val);
                }
                Ok(mse_f)
            })
            .collect();

        let mut per_fold = Vec::with_capacity(n_folds);
        for res in fold_mses {
            per_fold.push(res?);
        }

        let kf = n_folds as f64;
        let mut cv_mse = vec![0.0_f64; k_lam];
        let mut cv_se = vec![0.0_f64; k_lam];
        for (l_idx, (m_slot, se_slot)) in cv_mse.iter_mut().zip(cv_se.iter_mut()).enumerate() {
            let mean: f64 = per_fold.iter().map(|fm| fm[l_idx]).sum::<f64>() / kf;
            let var: f64 = per_fold
                .iter()
                .map(|fm| (fm[l_idx] - mean).powi(2))
                .sum::<f64>()
                / (kf - 1.0).max(1.0);
            *m_slot = mean;
            *se_slot = (var / kf).sqrt();
        }

        let mut min_idx = 0usize;
        let mut min_mse = f64::INFINITY;
        for (idx, &m) in cv_mse.iter().enumerate() {
            if m < min_mse {
                min_mse = m;
                min_idx = idx;
            }
        }
        let thresh_1se = min_mse + cv_se[min_idx];
        // Grid is sorted decreasing: smallest index with cv_mse <= thresh_1se gives largest lambda.
        let idx_1se = (0..=min_idx)
            .find(|&idx| cv_mse[idx] <= thresh_1se)
            .unwrap_or(min_idx);

        let path = solve_elastic_net_path(x, y, None, &grid, config)?;
        let extract = |idx: usize| ElasticNetResult {
            intercept: path.intercepts[idx],
            coef: path.coefs[idx].clone(),
            lambda: path.lambdas[idx],
            objective: path.objectives[idx],
            max_kkt_violation: path.max_kkt_violations[idx],
            iterations: path.iterations[idx],
            converged: path.converged[idx],
        };

        Ok(ElasticNetCvFit {
            lambda_min: grid[min_idx],
            lambda_1se: grid[idx_1se],
            lambdas: grid,
            cv_mse,
            cv_se,
            fit_min: extract(min_idx),
            fit_1se: extract(idx_1se),
            path,
        })
    }
}

// ============================================================================
// 3. Penalized Logistic Regression (Friedman-Hastie-Tibshirani IRLS + Weighted CD)
// ============================================================================

/// Configuration for [`PenalizedLogitModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PenalizedLogitConfig {
    /// Regularization strength $\lambda \ge 0$.
    pub lambda: f64,
    /// L1/L2 mixing ratio $\alpha \in [0, 1]$ (`1.0` = L1 Lasso, `0.0` = L2 Ridge; default `1.0`).
    pub alpha: f64,
    /// Fit an unpenalized intercept $\beta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Maximum outer Newton-IRLS iterations (default `100`).
    pub max_iter: usize,
    /// Outer convergence tolerance on relative coefficient step (default `1e-8`).
    pub tol: f64,
}

impl Default for PenalizedLogitConfig {
    fn default() -> Self {
        Self {
            lambda: 0.05,
            alpha: 1.0,
            fit_intercept: true,
            max_iter: 100,
            tol: 1e-8,
        }
    }
}

/// Fitted L1/L2 Penalized Logistic Regression model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PenalizedLogitFit {
    /// Estimated unpenalized intercept $\hat{\beta}_0$.
    pub intercept: f64,
    /// Estimated penalized feature coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Regularization strength $\lambda$.
    pub lambda: f64,
    /// ElasticNet mixing ratio $\alpha$.
    pub alpha: f64,
    /// Terminal penalized negative log-likelihood objective.
    pub objective: f64,
    /// Unpenalized logistic log-likelihood.
    pub log_likelihood: f64,
    /// Outer Newton-IRLS iterations completed.
    pub iterations: usize,
    /// Whether optimization converged.
    pub converged: bool,
}

impl PenalizedLogitFit {
    /// Predict event probabilities $\hat{P}(Y = 1 \mid X_{\text{new}})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "PenalizedLogitFit::predict_proba columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let eta = mat_vec_mul(x_new, &self.coefficients)?;
        Ok(eta.into_iter().map(|e| expit(self.intercept + e)).collect())
    }
}

/// Layout-aware single-pass per-column `(min, max)` scan and finiteness check over `x`.
///
/// Only falls back to `validate_finite_mat` to report canonical error indices if any column
/// sum or extrema is non-finite.
fn scan_col_min_max_validate(x: MatRef<'_, f64>) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let n = x.nrows();
    let p = x.ncols();
    let mut col_min = vec![f64::INFINITY; p];
    let mut col_max = vec![f64::NEG_INFINITY; p];
    if n == 0 || p == 0 {
        return Ok((col_min, col_max));
    }
    let mut non_finite = false;
    if let Some((src, cs)) = x.try_strided_col_major() {
        for j in 0..p {
            let col = &src[j * cs..j * cs + n];
            let mut mn = col[0];
            let mut mx = mn;
            let mut csum = 0.0_f64;
            for &v in col {
                csum += v;
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            if !csum.is_finite() || !mn.is_finite() || !mx.is_finite() {
                non_finite = true;
            }
            col_min[j] = mn;
            col_max[j] = mx;
        }
    } else if let Some((src, rs)) = x.try_strided_row_major() {
        let mut col_sum = vec![0.0_f64; p];
        let first = &src[..p];
        col_min.copy_from_slice(first);
        col_max.copy_from_slice(first);
        col_sum.copy_from_slice(first);
        for i in 1..n {
            let row = &src[i * rs..i * rs + p];
            for (((mn, mx), cs_slot), &v) in col_min
                .iter_mut()
                .zip(col_max.iter_mut())
                .zip(col_sum.iter_mut())
                .zip(row.iter())
            {
                *cs_slot += v;
                if v < *mn {
                    *mn = v;
                }
                if v > *mx {
                    *mx = v;
                }
            }
        }
        for ((&mn, &mx), &cs_val) in col_min.iter().zip(col_max.iter()).zip(col_sum.iter()) {
            if !cs_val.is_finite() || !mn.is_finite() || !mx.is_finite() {
                non_finite = true;
                break;
            }
        }
    } else {
        for j in 0..p {
            let mut mn = x[(0, j)];
            let mut mx = mn;
            let mut csum = 0.0_f64;
            for i in 0..n {
                let v = x[(i, j)];
                csum += v;
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            if !csum.is_finite() || !mn.is_finite() || !mx.is_finite() {
                non_finite = true;
            }
            col_min[j] = mn;
            col_max[j] = mx;
        }
    }
    if non_finite {
        validate_finite_mat("x", x)?;
    }
    Ok((col_min, col_max))
}

#[inline]
fn logit_chunk_count(n: usize, p: usize) -> usize {
    if p <= 128 && n >= 2048 {
        8
    } else if p <= 128 && n >= 1024 {
        4
    } else {
        1
    }
}

#[inline]
fn logit_chunk_bounds(n: usize, n_chunks: usize, idx: usize) -> (usize, usize) {
    let start = idx * n / n_chunks;
    let end = (idx + 1) * n / n_chunks;
    (start, end)
}

/// Dimensionless dual convergence test requiring both unfloored parameter convergence and
/// log-odds linear-predictor convergence (preventing premature exit on large-scale covariates).
#[inline]
fn logit_step_converged(
    eta_b0_delta: f64,
    max_delta: f64,
    beta: &[f64],
    next_b0: f64,
    eta_xb_delta: f64,
    xb_inf: f64,
    tol: f64,
) -> bool {
    let beta_inf = inf_norm(beta);
    let param_scale = if beta_inf > 0.0 {
        next_b0.abs().max(beta_inf)
    } else {
        next_b0.abs().max(1.0)
    };
    let eta_delta = eta_b0_delta + eta_xb_delta;
    let eta_scale = 1.0 + next_b0.abs() + xb_inf;
    max_delta <= tol * param_scale && eta_delta <= tol * eta_scale
}

struct LogitL2ChunkOut {
    gram: Mat<f64>,
    xtg: Vec<f64>,
    mw: Vec<f64>,
    w_sum: f64,
    g_sum: f64,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal L2-tiled Newton chunk assembler taking validated read-only logit buffers"
)]
fn assemble_logit_l2_chunk(
    x: MatRef<'_, f64>,
    y: &[f64],
    xb: &[f64],
    b0: f64,
    is_zero_xb: bool,
    fit_intercept: bool,
    c_start: usize,
    c_end: usize,
    par_gram: Par,
) -> SoResult<LogitL2ChunkOut> {
    let p = x.ncols();
    let tile_base = (16_384 / p.max(1)).clamp(256, 512);
    let buf_cap = (c_end - c_start).min(tile_base + 255);
    let mut tile_buf = vec![0.0_f64; buf_cap * p];
    let mut w_tile = vec![0.0_f64; buf_cap];
    let mut sw_tile = vec![0.0_f64; buf_cap];
    let mut g_tile = vec![0.0_f64; buf_cap];

    let mut local_gram = Mat::<f64>::zeros(p, p);
    let mut local_xtg = vec![0.0_f64; p];
    let mut local_mw = if fit_intercept {
        vec![0.0_f64; p]
    } else {
        Vec::new()
    };
    let mut w_sum = 0.0_f64;
    let mut g_sum = 0.0_f64;

    let prob0 = if is_zero_xb {
        expit(b0.clamp(-30.0, 30.0))
    } else {
        0.0
    };
    let w0 = if is_zero_xb {
        (prob0 * (1.0 - prob0)).max(1e-6)
    } else {
        0.0
    };
    let sw0 = if is_zero_xb { w0.sqrt() } else { 0.0 };

    let mut prod_ws: Option<ProductWorkspace> = None;
    let mut fallback_gram: Option<Mat<f64>> = None;

    let mut t0 = c_start;
    while t0 < c_end {
        let rem = c_end - t0;
        let t_rows = if rem <= buf_cap { rem } else { tile_base };
        let t1 = t0 + t_rows;

        if is_zero_xb {
            w_sum += (t_rows as f64) * w0;
            for (k, &yi) in y[t0..t1].iter().enumerate() {
                let gi = prob0 - yi;
                w_tile[k] = w0;
                sw_tile[k] = sw0;
                g_tile[k] = gi;
                g_sum += gi;
            }
        } else {
            for (k, (&yi, &xbi)) in y[t0..t1].iter().zip(xb[t0..t1].iter()).enumerate() {
                let eta = (b0 + xbi).clamp(-30.0, 30.0);
                let prob = expit(eta);
                let wi = (prob * (1.0 - prob)).max(1e-6);
                let gi = prob - yi;
                w_tile[k] = wi;
                sw_tile[k] = wi.sqrt();
                g_tile[k] = gi;
                w_sum += wi;
                g_sum += gi;
            }
        }

        let is_rm = if let Some((src, rs)) = x.try_strided_row_major() {
            if fit_intercept {
                for local_i in 0..t_rows {
                    let s_row = &src[(t0 + local_i) * rs..(t0 + local_i) * rs + p];
                    let d_row = &mut tile_buf[local_i * p..(local_i + 1) * p];
                    let sw = sw_tile[local_i];
                    let gi = g_tile[local_i];
                    let wi = w_tile[local_i];
                    for (((dst, &xv), g_acc), w_acc) in d_row
                        .iter_mut()
                        .zip(s_row.iter())
                        .zip(local_xtg.iter_mut())
                        .zip(local_mw.iter_mut())
                    {
                        *dst = sw * xv;
                        *g_acc += gi * xv;
                        *w_acc += wi * xv;
                    }
                }
            } else {
                for local_i in 0..t_rows {
                    let s_row = &src[(t0 + local_i) * rs..(t0 + local_i) * rs + p];
                    let d_row = &mut tile_buf[local_i * p..(local_i + 1) * p];
                    let sw = sw_tile[local_i];
                    let gi = g_tile[local_i];
                    for ((dst, &xv), g_acc) in
                        d_row.iter_mut().zip(s_row.iter()).zip(local_xtg.iter_mut())
                    {
                        *dst = sw * xv;
                        *g_acc += gi * xv;
                    }
                }
            }
            true
        } else if let Some((src, cs)) = x.try_strided_col_major() {
            let sws = &sw_tile[..t_rows];
            let gs = &g_tile[..t_rows];
            let ws = &w_tile[..t_rows];
            for j in 0..p {
                let s_col = &src[j * cs + t0..j * cs + t1];
                let d_col = &mut tile_buf[j * t_rows..(j + 1) * t_rows];
                let mut g0 = 0.0_f64;
                let mut g1 = 0.0_f64;
                let mut g2 = 0.0_f64;
                let mut g3 = 0.0_f64;
                if fit_intercept {
                    let mut w0_acc = 0.0_f64;
                    let mut w1_acc = 0.0_f64;
                    let mut w2_acc = 0.0_f64;
                    let mut w3_acc = 0.0_f64;
                    let (sq, srem) = s_col.as_chunks::<4>();
                    let (dq, drem) = d_col.as_chunks_mut::<4>();
                    let (swq, swrem) = sws.as_chunks::<4>();
                    let (gq, grem) = gs.as_chunks::<4>();
                    let (wq, wrem) = ws.as_chunks::<4>();
                    for ((((sv, dv), swv), gv), wv) in
                        sq.iter().zip(dq.iter_mut()).zip(swq).zip(gq).zip(wq)
                    {
                        dv[0] = swv[0] * sv[0];
                        dv[1] = swv[1] * sv[1];
                        dv[2] = swv[2] * sv[2];
                        dv[3] = swv[3] * sv[3];
                        g0 += gv[0] * sv[0];
                        g1 += gv[1] * sv[1];
                        g2 += gv[2] * sv[2];
                        g3 += gv[3] * sv[3];
                        w0_acc += wv[0] * sv[0];
                        w1_acc += wv[1] * sv[1];
                        w2_acc += wv[2] * sv[2];
                        w3_acc += wv[3] * sv[3];
                    }
                    for ((((&xv, d_slot), &swv), &gv), &wv) in srem
                        .iter()
                        .zip(drem.iter_mut())
                        .zip(swrem)
                        .zip(grem)
                        .zip(wrem)
                    {
                        *d_slot = swv * xv;
                        g0 += gv * xv;
                        w0_acc += wv * xv;
                    }
                    local_xtg[j] += (g0 + g1) + (g2 + g3);
                    local_mw[j] += (w0_acc + w1_acc) + (w2_acc + w3_acc);
                } else {
                    let (sq, srem) = s_col.as_chunks::<4>();
                    let (dq, drem) = d_col.as_chunks_mut::<4>();
                    let (swq, swrem) = sws.as_chunks::<4>();
                    let (gq, grem) = gs.as_chunks::<4>();
                    for (((sv, dv), swv), gv) in sq.iter().zip(dq.iter_mut()).zip(swq).zip(gq) {
                        dv[0] = swv[0] * sv[0];
                        dv[1] = swv[1] * sv[1];
                        dv[2] = swv[2] * sv[2];
                        dv[3] = swv[3] * sv[3];
                        g0 += gv[0] * sv[0];
                        g1 += gv[1] * sv[1];
                        g2 += gv[2] * sv[2];
                        g3 += gv[3] * sv[3];
                    }
                    for (((&xv, d_slot), &swv), &gv) in
                        srem.iter().zip(drem.iter_mut()).zip(swrem).zip(grem)
                    {
                        *d_slot = swv * xv;
                        g0 += gv * xv;
                    }
                    local_xtg[j] += (g0 + g1) + (g2 + g3);
                }
            }
            false
        } else {
            for j in 0..p {
                let d_col = &mut tile_buf[j * t_rows..(j + 1) * t_rows];
                let mut g_acc = 0.0_f64;
                let mut w_acc = 0.0_f64;
                for local_i in 0..t_rows {
                    let xv = x[(t0 + local_i, j)];
                    d_col[local_i] = sw_tile[local_i] * xv;
                    g_acc += g_tile[local_i] * xv;
                    if fit_intercept {
                        w_acc += w_tile[local_i] * xv;
                    }
                }
                local_xtg[j] += g_acc;
                if fit_intercept {
                    local_mw[j] += w_acc;
                }
            }
            false
        };

        let slice = &tile_buf[..t_rows * p];
        let tile_ref = if is_rm {
            mat_ref_row_major(slice, t_rows, p)?
        } else {
            mat_ref_col_major(slice, t_rows, p)?
        };
        match gram_xtx_with_par(tile_ref, par_gram) {
            Ok(g_part) => mat_axpy_in_place(1.0, g_part.as_ref(), local_gram.as_mut())?,
            Err(SoError::NumericalInstability(_)) => {
                let ws = prod_ws.get_or_insert_with(ProductWorkspace::default);
                let fg = fallback_gram.get_or_insert_with(|| Mat::<f64>::zeros(p, p));
                let x_sub = x.subrows(t0, t_rows).map_err(map_error)?;
                ws.weighted_into(fg, x_sub, &w_tile[..t_rows])?;
                mat_axpy_in_place(1.0, fg.as_ref(), local_gram.as_mut())?;
            }
            Err(err) => return Err(err),
        }
        t0 = t1;
    }

    Ok(LogitL2ChunkOut {
        gram: local_gram,
        xtg: local_xtg,
        mw: local_mw,
        w_sum,
        g_sum,
    })
}

/// Assemble `(H = X^T W X, xtg = X^T g, mw = X^T w, w_sum, g_sum)` in a single fused
/// native-layout L2-tiled pass with fixed deterministic `0..n_chunks` reduction (`1T == 4T`).
#[allow(
    clippy::too_many_arguments,
    reason = "fused logit Newton system assembler writing into preallocated caller buffers"
)]
fn assemble_logit_l2_system(
    x: MatRef<'_, f64>,
    y: &[f64],
    xb: &[f64],
    b0: f64,
    is_zero_xb: bool,
    fit_intercept: bool,
    h_mat: &mut Mat<f64>,
    xtg: &mut [f64],
    mw: &mut [f64],
) -> SoResult<(f64, f64)> {
    let n = x.nrows();
    let p = x.ncols();
    let n_chunks = logit_chunk_count(n, p);
    if n_chunks > 1 {
        let partials: Vec<SoResult<LogitL2ChunkOut>> = (0..n_chunks)
            .into_par_iter()
            .map(|idx| {
                let (c_start, c_end) = logit_chunk_bounds(n, n_chunks, idx);
                assemble_logit_l2_chunk(
                    x,
                    y,
                    xb,
                    b0,
                    is_zero_xb,
                    fit_intercept,
                    c_start,
                    c_end,
                    Par::Seq,
                )
            })
            .collect();

        h_mat.as_mut().fill(0.0);
        xtg.fill(0.0);
        if fit_intercept {
            mw.fill(0.0);
        }
        let mut w_sum = 0.0_f64;
        let mut g_sum = 0.0_f64;
        for part_res in partials {
            let part = part_res?;
            mat_axpy_in_place(1.0, part.gram.as_ref(), h_mat.as_mut())?;
            for (dst, &v) in xtg.iter_mut().zip(part.xtg.iter()) {
                *dst += v;
            }
            if fit_intercept {
                for (dst, &v) in mw.iter_mut().zip(part.mw.iter()) {
                    *dst += v;
                }
            }
            w_sum += part.w_sum;
            g_sum += part.g_sum;
        }
        Ok((w_sum, g_sum))
    } else {
        let par_gram = if p > 128 {
            get_global_parallelism()
        } else {
            Par::Seq
        };
        let part =
            assemble_logit_l2_chunk(x, y, xb, b0, is_zero_xb, fit_intercept, 0, n, par_gram)?;
        h_mat
            .as_mut()
            .copy_from(part.gram.as_ref())
            .map_err(map_error)?;
        xtg.copy_from_slice(&part.xtg);
        if fit_intercept {
            mw.copy_from_slice(&part.mw);
        }
        Ok((part.w_sum, part.g_sum))
    }
}

/// Compute `d_xb = X * d_beta`, full-step (`step = 1.0`) log-likelihood at `cand_b0_1`,
/// and `||d_xb||_inf` in a single native-layout chunked pass with deterministic reduction.
#[allow(
    clippy::too_many_arguments,
    reason = "fused GEMV + step-1 log-likelihood + inf-norm pass for Newton logit"
)]
fn compute_logit_dxb_and_trial_ll(
    x: MatRef<'_, f64>,
    y: &[f64],
    xb: &[f64],
    d_beta: &[f64],
    cand_b0_1: f64,
    d_xb: &mut [f64],
) -> SoResult<(f64, f64)> {
    let n = x.nrows();
    let p = x.ncols();
    let n_chunks = logit_chunk_count(n, p);

    let eval_chunk = |start: usize, d_chunk: &mut [f64]| -> SoResult<(f64, f64)> {
        let len = d_chunk.len();
        let end = start + len;
        let y_sub = &y[start..end];
        let xb_sub = &xb[start..end];
        let mut ll_local = 0.0_f64;
        let mut max_dxb = 0.0_f64;

        if let Some((src, rs)) = x.try_strided_row_major() {
            let (bq, brem) = d_beta.as_chunks::<4>();
            for (local_i, ((dst, &yi), &xbi)) in d_chunk
                .iter_mut()
                .zip(y_sub.iter())
                .zip(xb_sub.iter())
                .enumerate()
            {
                let row = &src[(start + local_i) * rs..(start + local_i) * rs + p];
                let (rq, rrem) = row.as_chunks::<4>();
                let mut s0 = 0.0_f64;
                let mut s1 = 0.0_f64;
                let mut s2 = 0.0_f64;
                let mut s3 = 0.0_f64;
                for (rv, bv) in rq.iter().zip(bq.iter()) {
                    s0 += rv[0] * bv[0];
                    s1 += rv[1] * bv[1];
                    s2 += rv[2] * bv[2];
                    s3 += rv[3] * bv[3];
                }
                for (&rv, &bv) in rrem.iter().zip(brem.iter()) {
                    s0 += rv * bv;
                }
                let dxbi = (s0 + s1) + (s2 + s3);
                *dst = dxbi;
                let ad = dxbi.abs();
                if ad > max_dxb {
                    max_dxb = ad;
                }
                let eta = (cand_b0_1 + xbi + dxbi).clamp(-35.0, 35.0);
                ll_local += yi * eta - softplus(eta);
            }
        } else if let Some((src, cs)) = x.try_strided_col_major() {
            d_chunk.fill(0.0);
            for (j, &dbj) in d_beta.iter().enumerate() {
                if dbj == 0.0 {
                    continue;
                }
                let s_col = &src[j * cs + start..j * cs + end];
                for (dst, &xv) in d_chunk.iter_mut().zip(s_col.iter()) {
                    *dst += dbj * xv;
                }
            }
            for ((&dxbi, &yi), &xbi) in d_chunk.iter().zip(y_sub.iter()).zip(xb_sub.iter()) {
                let ad = dxbi.abs();
                if ad > max_dxb {
                    max_dxb = ad;
                }
                let eta = (cand_b0_1 + xbi + dxbi).clamp(-35.0, 35.0);
                ll_local += yi * eta - softplus(eta);
            }
        } else {
            let x_sub = x.subrows(start, len).map_err(map_error)?;
            mat_vec_mul_into(x_sub, d_beta, d_chunk)?;
            for ((&dxbi, &yi), &xbi) in d_chunk.iter().zip(y_sub.iter()).zip(xb_sub.iter()) {
                let ad = dxbi.abs();
                if ad > max_dxb {
                    max_dxb = ad;
                }
                let eta = (cand_b0_1 + xbi + dxbi).clamp(-35.0, 35.0);
                ll_local += yi * eta - softplus(eta);
            }
        }

        Ok((ll_local, max_dxb))
    };

    if n_chunks > 1 {
        let chunk_len = n.div_ceil(n_chunks);
        let partials: Vec<SoResult<(f64, f64)>> = d_xb
            .par_chunks_mut(chunk_len)
            .enumerate()
            .map(|(c, d_chunk)| eval_chunk(c * chunk_len, d_chunk))
            .collect();
        let mut ll_total = 0.0_f64;
        let mut max_dxb = 0.0_f64;
        for part_res in partials {
            let (ll_c, mx_c) = part_res?;
            ll_total += ll_c;
            if mx_c > max_dxb {
                max_dxb = mx_c;
            }
        }
        Ok((ll_total, max_dxb))
    } else {
        eval_chunk(0, d_xb)
    }
}

/// Plain dot product without `f64::mul_add` for small $p$-length Newton vectors.
#[inline]
fn plain_dot_p(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc += ai * bi;
    }
    acc
}

/// Solve symmetric PSD/SPD Newton system $H \, d = \text{rhs}$ using unit-diagonal equilibrated
/// sequential Cholesky with automatic Levenberg–Marquardt diagonal damping fallback when $H$
/// is singular or rank-deficient (e.g. collinear columns at $\lambda = 0$).
fn solve_logit_newton_spd(
    h_mat: MatRef<'_, f64>,
    rhs: &[f64],
    g_eq: &mut Mat<f64>,
    inv_scale: &mut [f64],
    out: &mut [f64],
) -> bool {
    let p = h_mat.nrows();
    let mut max_diag = 0.0_f64;
    for j in 0..p {
        let dj = h_mat[(j, j)].abs();
        if dj.is_finite() && dj > max_diag {
            max_diag = dj;
        }
    }
    let diag_ref = max_diag.max(1.0);
    let jitters = [0.0_f64, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0];

    for &rel_jitter in &jitters {
        let shift = rel_jitter * diag_ref;
        let mut diags_ok = true;
        for j in 0..p {
            let diag = h_mat[(j, j)] + shift;
            if !diag.is_finite() || diag <= 0.0 {
                diags_ok = false;
                break;
            }
            let inv_s = 1.0 / diag.sqrt();
            if !inv_s.is_finite() {
                diags_ok = false;
                break;
            }
            inv_scale[j] = inv_s;
        }
        if !diags_ok {
            continue;
        }

        let mut entries_ok = true;
        for i in 0..p {
            g_eq[(i, i)] = 1.0;
            let si = inv_scale[i];
            for j in (i + 1)..p {
                let v = h_mat[(i, j)].midpoint(h_mat[(j, i)]) * si * inv_scale[j];
                if !v.is_finite() {
                    entries_ok = false;
                    break;
                }
                g_eq[(i, j)] = v;
                g_eq[(j, i)] = v;
            }
            if !entries_ok {
                break;
            }
        }
        if !entries_ok {
            continue;
        }

        let Ok(chol) = CholeskySolver::factor_with_par(g_eq.as_ref(), Par::Seq) else {
            continue;
        };
        let l = chol.lower_factor();
        let mut min_l = f64::INFINITY;
        let mut max_l = 0.0_f64;
        for j in 0..p {
            let d = l[(j, j)];
            if !d.is_finite() || d <= 0.0 {
                min_l = 0.0;
                break;
            }
            min_l = min_l.min(d);
            max_l = max_l.max(d);
        }
        if max_l <= 0.0 || (rel_jitter == 0.0 && min_l <= 1e-6 * max_l) {
            continue;
        }

        let mut rhs_ok = true;
        for ((dst, &rj), &sj) in out.iter_mut().zip(rhs.iter()).zip(inv_scale.iter()) {
            let v = rj * sj;
            if !v.is_finite() {
                rhs_ok = false;
                break;
            }
            *dst = v;
        }
        if !rhs_ok {
            continue;
        }
        if solve_lower_in_place(l, out).is_err() || solve_lower_transpose_in_place(l, out).is_err()
        {
            continue;
        }
        let mut sol_ok = true;
        for (dst, &sj) in out.iter_mut().zip(inv_scale.iter()) {
            *dst *= sj;
            if !dst.is_finite() {
                sol_ok = false;
                break;
            }
        }
        if sol_ok && plain_dot_p(rhs, out) >= 0.0 {
            return true;
        }
    }

    out.fill(0.0);
    false
}

/// ElasticNet-penalized logistic regression solved via exact $p \times p$ Schur-complement
/// damped Newton-Cholesky for pure L2 ($\alpha = 0$) and outer proximal Newton-IRLS +
/// warm-started weighted coordinate descent for L1 / ElasticNet ($\alpha > 0$).
#[derive(Debug, Clone, Copy, Default)]
pub struct PenalizedLogitModel;

impl PenalizedLogitModel {
    /// Fit L1/L2 penalized logistic regression on binary responses $y_i \in [0, 1]$.
    ///
    /// Minimizes
    /// $$-\frac{1}{n}\sum_{i=1}^n \left[y_i \eta_i - \ln(1 + e^{\eta_i})\right] + \lambda \alpha \|\beta\|_1 + \frac{1}{2}\lambda(1-\alpha)\|\beta\|_2^2.$$
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid responses, negative `lambda`, or invalid configuration.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &PenalizedLogitConfig,
    ) -> SoResult<PenalizedLogitFit> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(SoError::InsufficientObservations {
                context: "PenalizedLogitModel::fit".to_owned(),
                required: 1,
                actual: n.min(p),
            });
        }
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "PenalizedLogitModel::fit y".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        validate_finite_slice("y", y)?;
        validate_non_negative("PenalizedLogitConfig::lambda", config.lambda)?;
        validate_probability("PenalizedLogitConfig::alpha", config.alpha)?;
        validate_positive("PenalizedLogitConfig::tol", config.tol)?;
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "PenalizedLogitConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        for (i, &yi) in y.iter().enumerate() {
            if !(0.0..=1.0).contains(&yi) {
                return Err(SoError::InvalidInput(format!(
                    "PenalizedLogitModel requires y in [0, 1], got y[{i}] = {yi}"
                )));
            }
        }

        let nf = n as f64;
        let (col_min, col_max) = scan_col_min_max_validate(x)?;

        // Pre-check shift risk once (e.g. +1e7 constant offset on predictors with fit_intercept):
        // stay 100% zero-copy on standard unshifted designs (both C-order and F-order).
        let mut min_pos_span = f64::INFINITY;
        let mut needs_center = false;
        if config.fit_intercept {
            for (&mn, &mx) in col_min.iter().zip(col_max.iter()) {
                let span = mx - mn;
                if span > 0.0 && span < min_pos_span {
                    min_pos_span = span;
                }
            }
            for (&mn, &mx) in col_min.iter().zip(col_max.iter()) {
                let span = mx - mn;
                let mid = mn.midpoint(mx);
                if (span > 0.0 && mid.abs() > 100.0 * span)
                    || (span == 0.0 && min_pos_span.is_finite() && mid.abs() > 100.0 * min_pos_span)
                {
                    needs_center = true;
                    break;
                }
            }
        }

        let (x_mean_hi, x_mean_lo, x_centered_owned) = if needs_center {
            let mut m_hi = vec![0.0_f64; p];
            let mut m_lo = vec![0.0_f64; p];
            let mut x_c = Mat::<f64>::zeros(n, p);
            let mut col_buf = vec![0.0_f64; n];
            for j in 0..p {
                for (i, slot) in col_buf.iter_mut().enumerate() {
                    *slot = x[(i, j)];
                }
                let parts = accurate_mean_and_residuals(&col_buf)?;
                m_hi[j] = parts.mean;
                m_lo[j] = parts.mean_lo;
                for (i, &r) in parts.residuals.iter().enumerate() {
                    x_c[(i, j)] = r;
                }
            }
            (m_hi, m_lo, Some(x_c))
        } else {
            (Vec::new(), Vec::new(), None)
        };
        let x_after_center = x_centered_owned.as_ref().map_or(x, Mat::as_ref);

        let y_bar = (y.iter().sum::<f64>() / nf).clamp(1e-4, 1.0 - 1e-4);
        let init_b0 = if config.fit_intercept {
            (y_bar / (1.0 - y_bar)).ln()
        } else {
            0.0
        };

        // Fast Path 1: Exact p x p Schur-Complement Damped Newton-Cholesky for Pure L2 (alpha == 0).
        if config.alpha == 0.0 {
            // Check extreme column magnitudes (1e-140 / 1e140) and equilibrate by exact powers of 2
            // ONLY when needed so normal-scale inputs remain zero-copy.
            let mut col_mag = vec![0.0_f64; p];
            for ((dst, &mn), &mx) in col_mag.iter_mut().zip(col_min.iter()).zip(col_max.iter()) {
                let span = mx - mn;
                *dst = if needs_center && span.is_finite() {
                    span.abs()
                } else {
                    mn.abs().max(mx.abs())
                };
            }
            let needs_scale = col_mag
                .iter()
                .any(|&m| m > 0.0 && !(1e-100..=1e100).contains(&m));
            let mut col_scale = vec![1.0_f64; p];
            if needs_scale {
                for (j, &m) in col_mag.iter().enumerate() {
                    if m > 0.0 && !(1e-100..=1e100).contains(&m) {
                        let s_raw = exact_pow2_scale(m);
                        col_scale[j] = if m > 1e100 || config.lambda == 0.0 {
                            s_raw
                        } else {
                            let target = (nf * config.lambda) / (s_raw * s_raw);
                            if target.is_finite() && target <= 1e250 {
                                s_raw
                            } else {
                                let cap = ((nf * config.lambda) / 1e200).sqrt();
                                if cap.is_finite() && cap > 0.0 {
                                    exact_pow2_scale(cap)
                                } else {
                                    1.0
                                }
                            }
                        };
                    }
                }
            }
            let x_scaled_owned = if needs_scale {
                Some(Mat::from_fn(n, p, |i, j| {
                    x_after_center[(i, j)] / col_scale[j]
                }))
            } else {
                None
            };
            let x_work = x_scaled_owned.as_ref().map_or(x_after_center, Mat::as_ref);
            let lam_vec: Vec<f64> = col_scale
                .iter()
                .map(|&sj| (config.lambda / sj) / sj)
                .collect();

            let mut b0 = init_b0;
            let mut beta = vec![0.0_f64; p];
            let mut xb = vec![0.0_f64; n];
            let mut d_xb = vec![0.0_f64; n];
            let mut mw = vec![0.0_f64; p];
            let mut xtg = vec![0.0_f64; p];
            let mut h_mat = Mat::<f64>::zeros(p, p);
            let mut g_eq = Mat::<f64>::zeros(p, p);
            let mut inv_scale = vec![0.0_f64; p];
            let mut rhs = vec![0.0_f64; p];
            let mut d_beta = vec![0.0_f64; p];
            let mut cand_beta = vec![0.0_f64; p];

            let eta0 = b0.clamp(-35.0, 35.0);
            let sp0 = softplus(eta0);
            let mut cur_ll = 0.0_f64;
            for &yi in y {
                cur_ll += yi * eta0 - sp0;
            }
            let mut cur_obj = -cur_ll / nf;

            let mut converged = false;
            let mut iterations = 0usize;

            for iter in 0..config.max_iter {
                iterations = iter + 1;
                let (w_sum, g_sum) = assemble_logit_l2_system(
                    x_work,
                    y,
                    &xb,
                    b0,
                    iter == 0,
                    config.fit_intercept,
                    &mut h_mat,
                    &mut xtg,
                    &mut mw,
                )?;
                if !w_sum.is_finite() || w_sum <= 0.0 {
                    break;
                }

                if config.fit_intercept {
                    scal(1.0 / w_sum, &mut mw);
                    for ((((r_slot, &gj), &mj), &lj), &bj) in rhs
                        .iter_mut()
                        .zip(xtg.iter())
                        .zip(mw.iter())
                        .zip(lam_vec.iter())
                        .zip(beta.iter())
                    {
                        *r_slot = -(gj - g_sum * mj + nf * lj * bj);
                    }
                    for j in 0..p {
                        let w_mj = w_sum * mw[j];
                        for i in 0..p {
                            h_mat[(i, j)] -= mw[i] * w_mj;
                        }
                        h_mat[(j, j)] += nf * lam_vec[j];
                    }
                } else {
                    for j in 0..p {
                        rhs[j] = -(xtg[j] + nf * lam_vec[j] * beta[j]);
                        h_mat[(j, j)] += nf * lam_vec[j];
                    }
                }

                if !solve_logit_newton_spd(
                    h_mat.as_ref(),
                    &rhs,
                    &mut g_eq,
                    &mut inv_scale,
                    &mut d_beta,
                ) {
                    break;
                }
                let d0 = if config.fit_intercept {
                    -(g_sum / w_sum) - plain_dot_p(&mw, &d_beta)
                } else {
                    0.0
                };
                if !d0.is_finite() {
                    break;
                }

                // Fused single-pass X * d_beta + full-step (step = 1.0) log-likelihood + ||d_xb||_inf.
                let cand_b0_1 = b0 + d0;
                let (ll_1, d_xb_inf) =
                    compute_logit_dxb_and_trial_ll(x_work, y, &xb, &d_beta, cand_b0_1, &mut d_xb)?;
                let mut pen_1 = 0.0_f64;
                for (((cb, &bo), &db), &lj) in cand_beta
                    .iter_mut()
                    .zip(beta.iter())
                    .zip(d_beta.iter())
                    .zip(lam_vec.iter())
                {
                    let v = bo + db;
                    *cb = v;
                    pen_1 += 0.5 * lj * v * v;
                }
                let cand_obj_1 = -ll_1 / nf + pen_1;

                let mut accepted = if cand_obj_1.is_finite()
                    && cand_obj_1 <= cur_obj + 1e-12 * cur_obj.abs().max(1.0)
                {
                    Some((cand_b0_1, cand_obj_1, ll_1, 1.0_f64))
                } else {
                    None
                };

                if accepted.is_none() {
                    let mut step = 0.5_f64;
                    for _ in 1..30 {
                        let cand_b0 = b0 + step * d0;
                        let mut pen = 0.0_f64;
                        for (((cb, &bo), &db), &lj) in cand_beta
                            .iter_mut()
                            .zip(beta.iter())
                            .zip(d_beta.iter())
                            .zip(lam_vec.iter())
                        {
                            let v = bo + step * db;
                            *cb = v;
                            pen += 0.5 * lj * v * v;
                        }
                        let mut ll = 0.0_f64;
                        for ((&yi, &xbi), &dxbi) in y.iter().zip(xb.iter()).zip(d_xb.iter()) {
                            let eta = (cand_b0 + xbi + step * dxbi).clamp(-35.0, 35.0);
                            ll += yi * eta - softplus(eta);
                        }
                        let cand_obj = -ll / nf + pen;
                        if cand_obj.is_finite()
                            && cand_obj <= cur_obj + 1e-12 * cur_obj.abs().max(1.0)
                        {
                            accepted = Some((cand_b0, cand_obj, ll, step));
                            break;
                        }
                        step *= 0.5;
                    }
                }

                let Some((next_b0, next_obj, next_ll, acc_step)) = accepted else {
                    let grad_inf = rhs.iter().fold(
                        if config.fit_intercept {
                            g_sum.abs()
                        } else {
                            0.0
                        },
                        |a, &v| a.max(v.abs()),
                    ) / nf;
                    if grad_inf <= config.tol {
                        converged = true;
                    }
                    break;
                };

                let max_delta = (next_b0 - b0).abs().max(
                    cand_beta
                        .iter()
                        .zip(beta.iter())
                        .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs())),
                );

                b0 = next_b0;
                beta.copy_from_slice(&cand_beta);
                let mut xb_inf = 0.0_f64;
                if (iter + 1).is_multiple_of(16) {
                    mat_vec_mul_into(x_work, &beta, &mut xb)?;
                    xb_inf = inf_norm(&xb);
                } else {
                    for (xbi, &dxbi) in xb.iter_mut().zip(d_xb.iter()) {
                        let v = *xbi + acc_step * dxbi;
                        *xbi = v;
                        let av = v.abs();
                        if av > xb_inf {
                            xb_inf = av;
                        }
                    }
                }
                cur_obj = next_obj;
                cur_ll = next_ll;

                if logit_step_converged(
                    (acc_step * d0).abs(),
                    max_delta,
                    &beta,
                    next_b0,
                    acc_step * d_xb_inf,
                    xb_inf,
                    config.tol,
                ) {
                    converged = true;
                    break;
                }
            }

            let coefficients: Vec<f64> = if needs_scale {
                let mut out = Vec::with_capacity(p);
                for (j, (&bj, &sj)) in beta.iter().zip(col_scale.iter()).enumerate() {
                    let v = bj / sj;
                    if !v.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "PenalizedLogitModel::fit: unscaled coefficient[{j}] overflowed finite f64"
                        )));
                    }
                    out.push(v);
                }
                out
            } else {
                beta
            };

            let intercept = if needs_center {
                compensated_intercept(b0, 0.0, &x_mean_hi, Some(&x_mean_lo), &coefficients)?
            } else {
                b0
            };

            return Ok(PenalizedLogitFit {
                intercept,
                coefficients,
                lambda: config.lambda,
                alpha: config.alpha,
                objective: cur_obj,
                log_likelihood: cur_ll,
                iterations,
                converged,
            });
        }

        // Fast Path 2 (alpha > 0.0): Warm-started weighted Gram CD for tall-skinny designs,
        // or single-conversion column-major CD with single-GEMV backtracking line search.
        let mut intercept = init_b0;
        let mut beta = vec![0.0_f64; p];
        let mut xb = vec![0.0_f64; n];
        let mut d_xb = vec![0.0_f64; n];
        let mut d_beta = vec![0.0_f64; p];
        let mut cand_beta = vec![0.0_f64; p];

        let mut cur_ll = 0.0_f64;
        for &yi in y {
            let eta = intercept.clamp(-35.0, 35.0);
            cur_ll += yi * eta - softplus(eta);
        }
        let mut cur_obj = -cur_ll / nf;

        let cd_cfg = CoordinateDescentConfig {
            alpha: config.alpha,
            fit_intercept: config.fit_intercept,
            non_negative: false,
            max_iter: 5000,
            tol: (config.tol * 0.1).min(1e-10),
            penalty_factors: None,
        };

        let normal_mag = col_min.iter().zip(col_max.iter()).all(|(&mn, &mx)| {
            let m = mn.abs().max(mx.abs());
            m == 0.0 || (1e-100..=1e100).contains(&m)
        });
        let try_gram_cd = p <= 256 && n >= 2 * p && (needs_center || normal_mag);

        // Lazily materialize column-major X at most once across all outer iterations if direct CD is needed.
        let mut x_col_owned: Option<Mat<f64>> =
            if !try_gram_cd && x_after_center.try_strided_col_major().is_none() {
                Some(x_after_center.to_owned_mat())
            } else {
                None
            };

        let mut prod_ws = ProductWorkspace::default();
        let mut g_mat = if try_gram_cd {
            Mat::<f64>::zeros(p, p)
        } else {
            Mat::<f64>::zeros(0, 0)
        };
        let mut mw = vec![0.0_f64; if try_gram_cd { p } else { 0 }];
        let mut xtwz = vec![0.0_f64; if try_gram_cd { p } else { 0 }];
        let mut wz = vec![0.0_f64; if try_gram_cd { n } else { 0 }];

        let mut converged = false;
        let mut iterations = 0usize;
        let mut w = vec![0.0_f64; n];
        let mut z = vec![0.0_f64; n];

        for iter in 0..config.max_iter {
            iterations = iter + 1;
            let mut w_sum = 0.0_f64;
            let mut wz_sum = 0.0_f64;
            for (((&yi, &xbi), wi_slot), zi_slot) in
                y.iter().zip(xb.iter()).zip(w.iter_mut()).zip(z.iter_mut())
            {
                let eta = (intercept + xbi).clamp(-30.0, 30.0);
                let prob = expit(eta);
                let wi = (prob * (1.0 - prob)).max(1e-6);
                let zi = eta + (yi - prob) / wi;
                w_sum += wi;
                wz_sum += wi * zi;
                *wi_slot = wi;
                *zi_slot = zi;
            }

            let mut gram_res = None;
            if try_gram_cd {
                for ((slot, &wi), &zi) in wz.iter_mut().zip(w.iter()).zip(z.iter()) {
                    *slot = wi * zi;
                }
                if prod_ws
                    .weighted_into(&mut g_mat, x_after_center, &w)
                    .is_ok()
                    && mat_vec_mul_into(x_after_center.transpose(), &wz, &mut xtwz).is_ok()
                {
                    if config.fit_intercept {
                        if mat_vec_mul_into(x_after_center.transpose(), &w, &mut mw).is_ok() {
                            scal(1.0 / w_sum, &mut mw);
                            let z_bar = wz_sum / w_sum;
                            for j in 0..p {
                                let w_mj = w_sum * mw[j];
                                for i in 0..p {
                                    g_mat[(i, j)] -= mw[i] * w_mj;
                                }
                                xtwz[j] -= wz_sum * mw[j];
                            }
                            if symmetrize(&mut g_mat).is_ok() {
                                let gram = GramSufficientStats {
                                    xtx: g_mat.as_ref(),
                                    xty: &xtwz,
                                    n,
                                    x_mean: Some(&mw),
                                    y_mean: Some(z_bar),
                                };
                                if let Ok(res) = solve_elastic_net_gram_cd(
                                    &gram,
                                    config.lambda,
                                    Some(&beta),
                                    &cd_cfg,
                                ) {
                                    gram_res = Some(res);
                                }
                            }
                        }
                    } else {
                        let gram = GramSufficientStats {
                            xtx: g_mat.as_ref(),
                            xty: &xtwz,
                            n,
                            x_mean: None,
                            y_mean: None,
                        };
                        if let Ok(res) =
                            solve_elastic_net_gram_cd(&gram, config.lambda, Some(&beta), &cd_cfg)
                        {
                            gram_res = Some(res);
                        }
                    }
                }
            }

            let cd_res = match gram_res {
                Some(res) => res,
                None => {
                    let x_cd = if x_after_center.try_strided_col_major().is_some() {
                        x_after_center
                    } else {
                        x_col_owned
                            .get_or_insert_with(|| x_after_center.to_owned_mat())
                            .as_ref()
                    };
                    let eff_lambda = config.lambda * (nf / w_sum);
                    solve_elastic_net_cd(x_cd, &z, Some(&w), eff_lambda, &cd_cfg)?
                }
            };

            let d0 = cd_res.intercept - intercept;
            for ((db, &cn), &co) in d_beta.iter_mut().zip(cd_res.coef.iter()).zip(beta.iter()) {
                *db = cn - co;
            }
            mat_vec_mul_into(x_after_center, &d_beta, &mut d_xb)?;

            let mut step = 1.0_f64;
            let mut accepted = None;
            for _ in 0..25 {
                let cand_b0 = intercept + step * d0;
                let mut pen = 0.0_f64;
                for ((cb, &bo), &db) in cand_beta.iter_mut().zip(beta.iter()).zip(d_beta.iter()) {
                    let v = bo + step * db;
                    *cb = v;
                    pen += config.lambda
                        * (config.alpha * v.abs() + 0.5 * (1.0 - config.alpha) * v * v);
                }
                let mut ll = 0.0_f64;
                for ((&yi, &xbi), &dxbi) in y.iter().zip(xb.iter()).zip(d_xb.iter()) {
                    let eta = (cand_b0 + xbi + step * dxbi).clamp(-35.0, 35.0);
                    ll += yi * eta - softplus(eta);
                }
                let cand_obj = -ll / nf + pen;
                if cand_obj.is_finite() && cand_obj <= cur_obj + 1e-12 * cur_obj.abs().max(1.0) {
                    accepted = Some((cand_b0, cand_obj, ll, step));
                    break;
                }
                step *= 0.5;
            }

            let Some((next_b0, next_obj, next_ll, acc_step)) = accepted else {
                break;
            };
            let max_delta = (next_b0 - intercept).abs().max(
                cand_beta
                    .iter()
                    .zip(beta.iter())
                    .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs())),
            );
            let d_xb_inf = inf_norm(&d_xb);

            intercept = next_b0;
            beta.copy_from_slice(&cand_beta);
            axpy(acc_step, &d_xb, &mut xb)?;
            if (iter + 1).is_multiple_of(16) {
                mat_vec_mul_into(x_after_center, &beta, &mut xb)?;
            }
            let xb_inf = inf_norm(&xb);
            cur_obj = next_obj;
            cur_ll = next_ll;

            if logit_step_converged(
                (acc_step * d0).abs(),
                max_delta,
                &beta,
                next_b0,
                acc_step * d_xb_inf,
                xb_inf,
                config.tol,
            ) {
                converged = true;
                break;
            }
        }

        let final_intercept = if needs_center {
            compensated_intercept(intercept, 0.0, &x_mean_hi, Some(&x_mean_lo), &beta)?
        } else {
            intercept
        };

        Ok(PenalizedLogitFit {
            intercept: final_intercept,
            coefficients: beta,
            lambda: config.lambda,
            alpha: config.alpha,
            objective: cur_obj,
            log_likelihood: cur_ll,
            iterations,
            converged,
        })
    }
}

// ============================================================================
// 4. Debiased (Desparsified) Lasso Post-Selection Inference (Zhang-Zhang / van de Geer)
// ============================================================================

/// Configuration for [`DebiasedLasso::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DebiasedLassoConfig {
    /// Fit an unpenalized intercept by centering `X` and `y` (default `true`).
    pub fit_intercept: bool,
    /// Optional explicit initial Lasso penalty (`None` selects via K-fold CV).
    pub lambda_init: Option<f64>,
    /// Optional explicit nodewise Lasso penalty (`None` selects per-node via CV).
    pub lambda_nodewise: Option<f64>,
    /// Number of CV folds for initial and nodewise Lasso tuning (default `5`).
    pub n_folds: usize,
    /// Deterministic RNG seed for CV splits (default `42`).
    pub seed: u64,
    /// Significance level for post-selection confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for DebiasedLassoConfig {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            lambda_init: None,
            lambda_nodewise: None,
            n_folds: 5,
            seed: 42,
            alpha: 0.05,
        }
    }
}

/// Fitted Zhang–Zhang (2014) / van de Geer et al. (2014) Debiased Lasso model with valid
/// high-dimensional ($p \ge n$) confidence intervals and p-values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebiasedLassoFit {
    /// Estimated intercept $\hat{\beta}_0$ (`0.0` when `fit_intercept == false`).
    pub intercept: f64,
    /// Initial sparse Lasso coefficients $\hat{\beta}_{\text{init}}$.
    pub lasso_coefficients: Vec<f64>,
    /// Debiased (desparsified) coefficients $\hat{\beta}^{\text{db}} = \hat{\beta}_{\text{init}} + \frac{1}{n} \hat{\Theta} X^\top (y - X \hat{\beta}_{\text{init}})$.
    pub coefficients: Vec<f64>,
    /// Asymptotic covariance matrix $\frac{\hat{\sigma}^2}{n} \hat{\Theta} \hat{\Sigma} \hat{\Theta}^\top$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Approximate precision matrix $\hat{\Theta}$ constructed via nodewise Lasso.
    #[serde(with = "serde_mat")]
    pub theta_precision: Mat<f64>,
    /// Valid post-selection standard errors $\hat{\sigma} \sqrt{(\hat{\Theta} \hat{\Sigma} \hat{\Theta}^\top)_{jj} / n}$.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Asymptotically valid `(1 - alpha)` confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Estimated noise standard deviation $\hat{\sigma}$ (Reid–Tibshirani–Friedman df-adjusted).
    pub sigma: f64,
    /// Penalty used for initial Lasso estimation.
    pub lambda_init: f64,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl DebiasedLassoFit {
    /// Format Debiased Lasso inference table as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            (
                "Features (p)".to_owned(),
                format!("{}", self.coefficients.len()),
            ),
            (
                "Initial Lambda".to_owned(),
                format!("{:.4e}", self.lambda_init),
            ),
            ("Sigma (noise)".to_owned(), format!("{:.4}", self.sigma)),
            ("Intercept".to_owned(), format!("{:.4}", self.intercept)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Debiased (Desparsified) Lasso Inference Results",
            metadata,
            &coefs,
            vec!["Valid post-selection inference via nodewise Lasso precision matrix".to_owned()],
        )
    }
}

/// High-dimensional Debiased (Desparsified) Lasso estimator (Zhang & Zhang 2014; van de Geer et al. 2014).
#[derive(Debug, Clone, Copy, Default)]
pub struct DebiasedLasso;

impl DebiasedLasso {
    /// Fit the Debiased Lasso with Rayon-parallel nodewise precision matrix estimation.
    ///
    /// Supports both classical ($p < n$) and high-dimensional ($p \ge n$) regimes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs, fold counts, or regularization parameters are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &DebiasedLassoConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<DebiasedLassoFit> {
        let (n, p) = validate_xy("DebiasedLasso::fit", x, y)?;
        if config.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DebiasedLassoConfig::n_folds must be >= 2, got {}",
                config.n_folds
            )));
        }
        if let Some(lam) = config.lambda_init {
            validate_non_negative("lambda_init", lam)?;
        }
        if let Some(lam) = config.lambda_nodewise {
            validate_non_negative("lambda_nodewise", lam)?;
        }
        let names = resolve_col_names(p, col_names)?;

        // Center X and y when fit_intercept is enabled.
        let nf = n as f64;
        let sqrt_n = nf.sqrt();
        let (x_mean, y_mean, x_c, y_c) = if config.fit_intercept {
            let ym = accurate_mean(y)?;
            let mut xm = vec![0.0_f64; p];
            let mut xc = Mat::<f64>::zeros(n, p);
            let mut col_buf = vec![0.0_f64; n];
            for (j, slot) in xm.iter_mut().enumerate() {
                for (i, c_slot) in col_buf.iter_mut().enumerate() {
                    *c_slot = x[(i, j)];
                }
                let parts = accurate_mean_and_residuals(&col_buf)?;
                *slot = parts.mean;
                for (i, &r) in parts.residuals.iter().enumerate() {
                    xc[(i, j)] = r;
                }
            }
            let yc: Vec<f64> = y.iter().map(|&yi| yi - ym).collect();
            (xm, ym, xc, yc)
        } else {
            (vec![0.0_f64; p], 0.0, x.to_owned_mat(), y.to_vec())
        };

        // Standardize columns internally so Lasso and nodewise penalties are scale-invariant.
        let mut col_sd = vec![1.0_f64; p];
        for (j, slot) in col_sd.iter_mut().enumerate() {
            let sd = frobenius_norm(x_c.as_ref().col(j).map_err(so_linalg::map_error)?)? / sqrt_n;
            *slot = if sd > 1e-12 { sd } else { 1.0 };
        }
        let x_std = Mat::from_fn(n, p, |i, j| x_c[(i, j)] / col_sd[j]);

        // Stage 1: Initial Lasso on standardized design.
        let init_cd_cfg = CoordinateDescentConfig {
            alpha: 1.0,
            fit_intercept: false,
            non_negative: false,
            max_iter: 2_000,
            tol: 1e-7,
            penalty_factors: None,
        };
        let k_folds = config.n_folds.min(n);
        let (beta_init_std, lambda_init) = match config.lambda_init {
            Some(lam) => {
                let res = solve_elastic_net_cd(x_std.as_ref(), &y_c, None, lam, &init_cd_cfg)?;
                (res.coef, lam)
            }
            None => {
                let init_grid = auto_lambda_grid(x_std.as_ref(), &y_c, &init_cd_cfg, 25)?;
                let cv = ElasticNetModel::fit_cv(
                    x_std.as_ref(),
                    &y_c,
                    Some(&init_grid),
                    k_folds,
                    config.seed,
                    &init_cd_cfg,
                )?;
                (cv.fit_min.coef, cv.lambda_min)
            }
        };

        let fit_init = mat_vec_mul(x_std.as_ref(), &beta_init_std)?;
        let resid_init: Vec<f64> = y_c
            .iter()
            .zip(fit_init.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let r_norm = l2_norm(&resid_init);
        let rss_init = r_norm * r_norm;
        let s_hat = beta_init_std.iter().filter(|&&b| b.abs() > 1e-12).count();
        let df_sigma = if n > s_hat + usize::from(config.fit_intercept) {
            (n - s_hat - usize::from(config.fit_intercept)) as f64
        } else {
            nf
        };
        let sigma2 = (rss_init / df_sigma).max(1e-24);
        let sigma = sigma2.sqrt();

        // Stage 2: Rayon-parallel Nodewise Lasso precision matrix Theta in standardized coordinates.
        // Precompute shared K-fold indices once to avoid nested Rayon pools and redundant splits.
        let nodewise_cd_cfg = CoordinateDescentConfig {
            alpha: 1.0,
            fit_intercept: false,
            non_negative: false,
            max_iter: 1_500,
            tol: 1e-6,
            penalty_factors: None,
        };
        let nw_fold_splits: Vec<(Vec<usize>, Vec<usize>)> = if config.lambda_nodewise.is_none() {
            let mut nw_rng = SoRng::seed(config.seed.wrapping_add(17));
            let nw_folds = nw_rng.kfold_indices(n, k_folds)?;
            nw_folds
                .into_iter()
                .map(|val_rows| {
                    let mut is_val = vec![false; n];
                    for &idx in &val_rows {
                        is_val[idx] = true;
                    }
                    let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
                    (train_rows, val_rows)
                })
                .collect()
        } else {
            Vec::new()
        };

        let node_rows: Vec<SoResult<Vec<f64>>> = (0..p)
            .into_par_iter()
            .map(|j| {
                let mut row = vec![0.0_f64; p];
                if p == 1 {
                    let xj_norm =
                        frobenius_norm(x_std.as_ref().col(0).map_err(so_linalg::map_error)?)?;
                    let xj_sq = (xj_norm * xj_norm) / nf;
                    row[0] = if xj_sq > 1e-15 { 1.0 / xj_sq } else { 0.0 };
                    return Ok(row);
                }

                let y_j: Vec<f64> = (0..n).map(|i| x_std[(i, j)]).collect();
                let x_minus_j = Mat::from_fn(n, p - 1, |i, c| {
                    let src = if c < j { c } else { c + 1 };
                    x_std[(i, src)]
                });

                let gamma_j = match config.lambda_nodewise {
                    Some(lam_nw) => {
                        solve_elastic_net_cd(
                            x_minus_j.as_ref(),
                            &y_j,
                            None,
                            lam_nw,
                            &nodewise_cd_cfg,
                        )?
                        .coef
                    }
                    None => {
                        let lam_max =
                            compute_lambda_max(x_minus_j.as_ref(), &y_j, None, &nodewise_cd_cfg)?
                                .max(1e-8);
                        // Avoid saturated near-interpolating lambdas in p >= n where tau_j^2 -> 0.
                        let min_ratio = if n < p { 0.05 } else { 0.01 };
                        let n_grid = 12usize;
                        let grid = log_lambda_grid(lam_max * min_ratio, lam_max, n_grid)?;

                        let mut cv_mse = vec![0.0_f64; n_grid];
                        for (train_rows, val_rows) in &nw_fold_splits {
                            let n_tr = train_rows.len();
                            let x_tr =
                                Mat::from_fn(n_tr, p - 1, |r, c| x_minus_j[(train_rows[r], c)]);
                            let y_tr: Vec<f64> = train_rows.iter().map(|&i| y_j[i]).collect();
                            let path_f = solve_elastic_net_path(
                                x_tr.as_ref(),
                                &y_tr,
                                None,
                                &grid,
                                &nodewise_cd_cfg,
                            )?;
                            let n_val = val_rows.len() as f64;
                            for (mse_slot, coef) in cv_mse.iter_mut().zip(path_f.coefs.iter()) {
                                let mut sse = 0.0_f64;
                                for &row_idx in val_rows {
                                    let mut pred = 0.0_f64;
                                    for (c, &gc) in coef.iter().enumerate() {
                                        if gc != 0.0 {
                                            pred += x_minus_j[(row_idx, c)] * gc;
                                        }
                                    }
                                    let diff = y_j[row_idx] - pred;
                                    sse += diff * diff;
                                }
                                *mse_slot += sse / n_val;
                            }
                        }

                        let mut best_idx = 0usize;
                        let mut best_mse = f64::INFINITY;
                        for (idx, &m) in cv_mse.iter().enumerate() {
                            if m < best_mse {
                                best_mse = m;
                                best_idx = idx;
                            }
                        }
                        let prefix_path = solve_elastic_net_path(
                            x_minus_j.as_ref(),
                            &y_j,
                            None,
                            &grid[..=best_idx],
                            &nodewise_cd_cfg,
                        )?;
                        prefix_path.coefs[best_idx].clone()
                    }
                };

                let pred_j = mat_vec_mul(x_minus_j.as_ref(), &gamma_j)?;
                let resid_j: Vec<f64> = y_j
                    .iter()
                    .zip(pred_j.iter())
                    .map(|(&yi, &pi)| yi - pi)
                    .collect();
                let tau2_j = match dot(&resid_j, &y_j) {
                    Ok(v) => v / nf,
                    Err(SoError::NumericalInstability(_))
                        if inf_norm(&resid_j) <= 1e100 && inf_norm(&y_j) <= 1e100 =>
                    {
                        0.0
                    }
                    Err(err) => return Err(err),
                };
                if !tau2_j.is_finite() || tau2_j <= 1e-12 {
                    return Err(SoError::SingularMatrix(format!(
                        "DebiasedLasso nodewise residual variance vanished for feature {j}"
                    )));
                }

                let inv_tau2 = 1.0 / tau2_j;
                row[j] = inv_tau2;
                for (c, &gc) in gamma_j.iter().enumerate() {
                    let dst = if c < j { c } else { c + 1 };
                    row[dst] = -gc * inv_tau2;
                }
                Ok(row)
            })
            .collect();

        let mut theta_std = Mat::<f64>::zeros(p, p);
        for (j, r_res) in node_rows.into_iter().enumerate() {
            let row = r_res?;
            for (k, &val) in row.iter().enumerate() {
                theta_std[(j, k)] = val;
            }
        }

        // Stage 3: Debiased estimator beta^db = beta_init + (1/n) Theta X^T r in standardized space.
        let mut xtr_over_n = mat_vec_mul(x_std.as_ref().transpose(), &resid_init)?;
        scal(1.0 / nf, &mut xtr_over_n);
        let bias_corr = mat_vec_mul(theta_std.as_ref(), &xtr_over_n)?;
        let beta_db_std: Vec<f64> = beta_init_std
            .iter()
            .zip(bias_corr.iter())
            .map(|(&b, &c)| b + c)
            .collect();

        // Covariance in standardized space: (sigma^2 / n) * Theta * Sigma_hat * Theta^T.
        let mut sigma_hat_std = gram_xtx(x_std.as_ref())?;
        mat_scal_in_place(1.0 / nf, sigma_hat_std.as_mut())?;
        let th_sig = mat_mul(theta_std.as_ref(), sigma_hat_std.as_ref())?;
        let omega_std = mat_mul_t(th_sig.as_ref(), theta_std.as_ref())?;

        // Map coefficients, precision matrix, and covariance back to original feature units.
        let lasso_coefficients: Vec<f64> = beta_init_std
            .iter()
            .zip(col_sd.iter())
            .map(|(&b, &s)| b / s)
            .collect();
        let coefficients: Vec<f64> = beta_db_std
            .iter()
            .zip(col_sd.iter())
            .map(|(&b, &s)| b / s)
            .collect();
        let theta_precision =
            Mat::from_fn(p, p, |i, j| theta_std[(i, j)] / (col_sd[i] * col_sd[j]));
        let mut vcov = Mat::from_fn(p, p, |i, j| {
            (sigma2 / nf) * omega_std[(i, j)] / (col_sd[i] * col_sd[j])
        });
        symmetrize(&mut vcov)?;

        let intercept = if config.fit_intercept {
            compensated_intercept(y_mean, 0.0, &x_mean, None, &coefficients)?
        } else {
            0.0
        };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            normal_inference(&coefficients, &std_errors, config.alpha)?;

        Ok(DebiasedLassoFit {
            intercept,
            lasso_coefficients,
            coefficients,
            vcov,
            theta_precision,
            std_errors,
            z_values,
            p_values,
            conf_int,
            sigma,
            lambda_init,
            n_obs: n,
            col_names: names,
        })
    }
}

#[cfg(test)]
mod ridge_fast_tests {
    use super::*;
    use so_linalg::{mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

    fn forced_svd_fit(x: MatRef<'_, f64>, y: &[f64], lambda: f64, fit_intercept: bool) -> RidgeFit {
        RidgeSvdCache::build(x, y, fit_intercept)
            .unwrap()
            .eval_lambda(lambda)
            .unwrap()
    }

    fn assert_ridge_fit_close(got: &RidgeFit, expected: &RidgeFit, tol: f64, ctx: &str) {
        let int_scale = expected.intercept.abs().max(1.0);
        assert!(
            (got.intercept - expected.intercept).abs() <= tol * int_scale,
            "{ctx}: intercept {} vs {} (scale={int_scale:e})",
            got.intercept,
            expected.intercept
        );
        assert_eq!(got.coefficients.len(), expected.coefficients.len());
        for (j, (&a, &b)) in got
            .coefficients
            .iter()
            .zip(expected.coefficients.iter())
            .enumerate()
        {
            let sc = b.abs().max(1.0);
            assert!(
                (a - b).abs() <= tol * sc,
                "{ctx}: coef[{j}] {a} vs {b} (err={:e})",
                (a - b).abs()
            );
        }
        assert!(
            (got.effective_df - expected.effective_df).abs()
                <= tol * expected.effective_df.abs().max(1.0),
            "{ctx}: effective_df {} vs {}",
            got.effective_df,
            expected.effective_df
        );
        assert!(
            (got.gcv - expected.gcv).abs() <= tol * expected.gcv.abs().max(1.0),
            "{ctx}: gcv {} vs {}",
            got.gcv,
            expected.gcv
        );
        assert!(
            (got.loocv - expected.loocv).abs() <= tol * expected.loocv.abs().max(1.0),
            "{ctx}: loocv {} vs {}",
            got.loocv,
            expected.loocv
        );
        for (i, (&a, &b)) in got.fitted.iter().zip(expected.fitted.iter()).enumerate() {
            let sc = b.abs().max(1.0);
            assert!((a - b).abs() <= tol * sc, "{ctx}: fitted[{i}] {a} vs {b}");
        }
        for (i, (&a, &b)) in got
            .residuals
            .iter()
            .zip(expected.residuals.iter())
            .enumerate()
        {
            let sc = b.abs().max(1.0);
            assert!(
                (a - b).abs() <= tol * sc,
                "{ctx}: residuals[{i}] {a} vs {b}"
            );
        }
    }

    fn make_synthetic_xy(n: usize, p: usize, seed: u64, shift: f64) -> (Mat<f64>, Vec<f64>) {
        let mut rng = SoRng::seed(seed);
        let x = Mat::from_fn(n, p, |_, _| shift + rng.standard_normal());
        let beta: Vec<f64> = (0..p)
            .map(|j| 0.35 * if j.is_multiple_of(2) { 1.0 } else { -1.0 } / ((j % 5 + 1) as f64))
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mut acc = 1.75;
                for (j, &bj) in beta.iter().enumerate() {
                    acc += (x[(i, j)] - shift) * bj;
                }
                acc + 0.5 * rng.standard_normal()
            })
            .collect();
        (x, y)
    }

    #[test]
    fn fast_cholesky_matches_forced_svd_across_layouts_bands_and_intercepts() {
        // Test p=1, p=12 (single-band), p=50 (two-band, benchmark width), and p=64 (two-band,
        // exact multiple of 8) across both C-order (row-major) and F-order (col-major).
        for &(n, p, lam) in &[
            (40, 1, 2.5),
            (120, 12, 3.0),
            (1400, 50, 10.0),
            (800, 64, 7.5),
        ] {
            let (x_col, y) = make_synthetic_xy(n, p, 9001 + (p as u64), 0.0);
            let x_row_data = mat_to_row_major(x_col.as_ref());
            let x_row = mat_ref_row_major(&x_row_data, n, p).unwrap();

            for fit_intercept in [true, false] {
                let svd_ref = forced_svd_fit(x_col.as_ref(), &y, lam, fit_intercept);

                let fast_f = try_fit_ridge_cholesky(x_col.as_ref(), &y, lam, fit_intercept)
                    .unwrap()
                    .expect("well-conditioned F-order Ridge should hit Cholesky fast path");
                let fast_c = try_fit_ridge_cholesky(x_row, &y, lam, fit_intercept)
                    .unwrap()
                    .expect("well-conditioned C-order Ridge should hit Cholesky fast path");

                assert_ridge_fit_close(
                    &fast_f,
                    &svd_ref,
                    1e-12,
                    &format!("F-order n={n} p={p} int={fit_intercept}"),
                );
                assert_ridge_fit_close(
                    &fast_c,
                    &svd_ref,
                    1e-12,
                    &format!("C-order n={n} p={p} int={fit_intercept}"),
                );
                assert_ridge_fit_close(
                    &fast_c,
                    &fast_f,
                    1e-12,
                    &format!("C-vs-F n={n} p={p} int={fit_intercept}"),
                );

                // Public RidgeModel::fit and single-lambda fit_cv must agree identically.
                let pub_c = RidgeModel::fit(x_row, &y, lam, fit_intercept).unwrap();
                assert_ridge_fit_close(&pub_c, &svd_ref, 1e-12, "public fit C-order");
                let cv1 = RidgeModel::fit_cv(
                    x_row,
                    &y,
                    Some(&[lam]),
                    RidgeCvCriterion::Loocv,
                    fit_intercept,
                )
                .unwrap();
                assert_ridge_fit_close(&cv1.best_fit, &svd_ref, 1e-12, "single-lambda fit_cv");
            }
        }
    }

    #[test]
    fn fast_cholesky_is_bit_exact_between_sequential_and_parallel_chunking() {
        let (n, p, lam) = (1500, 50, 10.0);
        let (x_col, y) = make_synthetic_xy(n, p, 2026, 0.0);
        let x_row_data = mat_to_row_major(x_col.as_ref());
        let x_row = mat_ref_row_major(&x_row_data, n, p).unwrap();

        for (label, view) in [("F-order", x_col.as_ref()), ("C-order", x_row)] {
            for fit_intercept in [true, false] {
                let seq = try_fit_ridge_cholesky_with_par(view, &y, lam, fit_intercept, false)
                    .unwrap()
                    .expect("seq fast path");
                let par = try_fit_ridge_cholesky_with_par(view, &y, lam, fit_intercept, true)
                    .unwrap()
                    .expect("par fast path");
                assert_eq!(
                    seq.intercept.to_bits(),
                    par.intercept.to_bits(),
                    "{label} int={fit_intercept} intercept bits"
                );
                assert_eq!(
                    seq.effective_df.to_bits(),
                    par.effective_df.to_bits(),
                    "{label} int={fit_intercept} df bits"
                );
                assert_eq!(
                    seq.gcv.to_bits(),
                    par.gcv.to_bits(),
                    "{label} int={fit_intercept} gcv bits"
                );
                assert_eq!(
                    seq.loocv.to_bits(),
                    par.loocv.to_bits(),
                    "{label} int={fit_intercept} loocv bits"
                );
                for j in 0..p {
                    assert_eq!(
                        seq.coefficients[j].to_bits(),
                        par.coefficients[j].to_bits(),
                        "{label} int={fit_intercept} coef[{j}] bits"
                    );
                }
                for i in 0..n {
                    assert_eq!(seq.fitted[i].to_bits(), par.fitted[i].to_bits());
                    assert_eq!(seq.residuals[i].to_bits(), par.residuals[i].to_bits());
                }
            }
        }
    }

    #[test]
    fn fast_cholesky_matches_literal_leave_one_out_refit_oracle() {
        // Non-homologous textbook oracle: literally drop each row i, refit Ridge via SVD on the
        // remaining n-1 rows, and average squared out-of-sample prediction errors (y_i - yhat_{-i})^2.
        let (n, p, lam) = (28, 6, 4.5);
        let (x_col, y) = make_synthetic_xy(n, p, 7711, 0.0);
        let x_row_data = mat_to_row_major(x_col.as_ref());
        let x_row = mat_ref_row_major(&x_row_data, n, p).unwrap();

        for fit_intercept in [true, false] {
            let mut literal_loo_sum = 0.0_f64;
            for drop_i in 0..n {
                let x_sub = Mat::from_fn(n - 1, p, |r, j| {
                    let src = if r < drop_i { r } else { r + 1 };
                    x_col[(src, j)]
                });
                let y_sub: Vec<f64> = (0..n).filter(|&r| r != drop_i).map(|r| y[r]).collect();
                let sub_fit = forced_svd_fit(x_sub.as_ref(), &y_sub, lam, fit_intercept);
                let mut pred_i = sub_fit.intercept;
                for j in 0..p {
                    pred_i += x_col[(drop_i, j)] * sub_fit.coefficients[j];
                }
                let err = y[drop_i] - pred_i;
                literal_loo_sum += err * err;
            }
            let literal_loocv = literal_loo_sum / (n as f64);

            for view in [x_col.as_ref(), x_row] {
                let fast = try_fit_ridge_cholesky(view, &y, lam, fit_intercept)
                    .unwrap()
                    .expect("literal LOO test should hit fast Cholesky");
                assert!(
                    (fast.loocv - literal_loocv).abs() <= 1e-12 * literal_loocv.max(1.0),
                    "int={fit_intercept}: fast loocv {} vs literal refit {}",
                    fast.loocv,
                    literal_loocv
                );
            }
        }
    }

    #[test]
    fn fast_cholesky_handles_weighted_standardized_and_shifted_designs() {
        let (n, p, lam) = (180, 14, 5.0);
        let (x_base, y_base) = make_synthetic_xy(n, p, 31415, 0.0);
        let mut rng = SoRng::seed(27182);

        // 1. Moderately shifted (+0.8, exercises 2-pass centering) and severely shifted (+1e7 on X and y).
        for &(x_shift, y_shift) in &[(0.8_f64, 0.0_f64), (1e7_f64, 5e6_f64)] {
            let x_sh = Mat::from_fn(n, p, |i, j| x_base[(i, j)] + x_shift);
            let x_sh_row_data = mat_to_row_major(x_sh.as_ref());
            let x_sh_row = mat_ref_row_major(&x_sh_row_data, n, p).unwrap();
            let y_sh: Vec<f64> = y_base.iter().map(|&v| v + y_shift).collect();

            let svd_ref = forced_svd_fit(x_sh.as_ref(), &y_sh, lam, true);
            for view in [x_sh.as_ref(), x_sh_row] {
                let fast = try_fit_ridge_cholesky(view, &y_sh, lam, true)
                    .unwrap()
                    .expect("shifted design should hit fast Cholesky");
                assert_ridge_fit_close(
                    &fast,
                    &svd_ref,
                    1e-11,
                    &format!("shift x={x_shift:e} y={y_shift:e}"),
                );
            }
        }

        // 1b. Exact dyadic +2^48 shift (ulp(2^48) = 0.0625): verify 0-ULP shift invariance against
        // BOTH shifted forced-SVD and the unshifted forced-SVD oracle across C-order and F-order.
        let shift_48 = 2.0_f64.powi(48);
        let x_dyadic = Mat::from_fn(n, p, |_, _| (rng.standard_normal() * 16.0).round() * 0.0625);
        let x_dyadic_sh = Mat::from_fn(n, p, |i, j| x_dyadic[(i, j)] + shift_48);
        let x_dyadic_sh_row_data = mat_to_row_major(x_dyadic_sh.as_ref());
        let x_dyadic_sh_row = mat_ref_row_major(&x_dyadic_sh_row_data, n, p).unwrap();
        let svd_unshifted = forced_svd_fit(x_dyadic.as_ref(), &y_base, lam, true);
        let svd_shifted_48 = forced_svd_fit(x_dyadic_sh.as_ref(), &y_base, lam, true);
        for (label, view) in [
            ("shift +2^48 F-order", x_dyadic_sh.as_ref()),
            ("shift +2^48 C-order", x_dyadic_sh_row),
        ] {
            let fast = try_fit_ridge_cholesky(view, &y_base, lam, true)
                .unwrap()
                .expect("+2^48 dyadic shifted design should hit fast Cholesky");
            assert_ridge_fit_close(&fast, &svd_shifted_48, 1e-12, label);
            for (j, (&got, &exp)) in fast
                .coefficients
                .iter()
                .zip(svd_unshifted.coefficients.iter())
                .enumerate()
            {
                assert!(
                    (got - exp).abs() <= 1e-12 * exp.abs().max(1.0),
                    "{label} vs unshifted coef[{j}]: {got} vs {exp}"
                );
            }
            assert!(
                (fast.effective_df - svd_unshifted.effective_df).abs() <= 1e-12,
                "{label} vs unshifted effective_df: {} vs {}",
                fast.effective_df,
                svd_unshifted.effective_df
            );
            assert!(
                (fast.gcv - svd_unshifted.gcv).abs() <= 1e-12 * svd_unshifted.gcv.max(1.0),
                "{label} vs unshifted gcv: {} vs {}",
                fast.gcv,
                svd_unshifted.gcv
            );
            assert!(
                (fast.loocv - svd_unshifted.loocv).abs() <= 1e-12 * svd_unshifted.loocv.max(1.0),
                "{label} vs unshifted loocv: {} vs {}",
                fast.loocv,
                svd_unshifted.loocv
            );
            for (i, (&got, &exp)) in fast
                .residuals
                .iter()
                .zip(svd_unshifted.residuals.iter())
                .enumerate()
            {
                assert!(
                    (got - exp).abs() <= 1e-12 * exp.abs().max(1.0),
                    "{label} vs unshifted resid[{i}]: {got} vs {exp}"
                );
            }
        }

        // 2. Standardized vs unstandardized designs.
        let mut col_mean = vec![0.0_f64; p];
        let mut col_sd = vec![0.0_f64; p];
        for j in 0..p {
            let m: f64 = (0..n).map(|i| x_base[(i, j)]).sum::<f64>() / (n as f64);
            let sd =
                ((0..n).map(|i| (x_base[(i, j)] - m).powi(2)).sum::<f64>() / (n as f64)).sqrt();
            col_mean[j] = m;
            col_sd[j] = sd;
        }
        let x_std = Mat::from_fn(n, p, |i, j| (x_base[(i, j)] - col_mean[j]) / col_sd[j]);
        let x_unstd = Mat::from_fn(n, p, |i, j| x_base[(i, j)] * (1.0 + 0.5 * (j as f64)));
        for (tag, mat) in [("standardized", &x_std), ("unstandardized", &x_unstd)] {
            let svd_ref = forced_svd_fit(mat.as_ref(), &y_base, lam, true);
            let fast = try_fit_ridge_cholesky(mat.as_ref(), &y_base, lam, true)
                .unwrap()
                .expect(tag);
            assert_ridge_fit_close(&fast, &svd_ref, 1e-12, tag);
        }

        // 3. Weighted Ridge via exact sqrt(w_i) transformation.
        let weights: Vec<f64> = (0..n).map(|_| 0.2 + 3.0 * rng.next_f64()).collect();
        let x_w = Mat::from_fn(n, p, |i, j| weights[i].sqrt() * x_base[(i, j)]);
        let y_w: Vec<f64> = y_base
            .iter()
            .zip(weights.iter())
            .map(|(&yi, &wi)| wi.sqrt() * yi)
            .collect();
        let svd_w = forced_svd_fit(x_w.as_ref(), &y_w, lam, false);
        let fast_w = try_fit_ridge_cholesky(x_w.as_ref(), &y_w, lam, false)
            .unwrap()
            .expect("weighted sqrt(w) Ridge should hit fast Cholesky");
        assert_ridge_fit_close(&fast_w, &svd_w, 1e-12, "weighted");
    }

    #[test]
    fn fast_cholesky_scale_equivariance_collinear_and_svd_fallbacks() {
        let (n, p) = (80, 8);
        let (x_base, y_base) = make_synthetic_xy(n, p, 4242, 0.0);
        let lam_base = 2.0_f64;

        let base_fit = forced_svd_fit(x_base.as_ref(), &y_base, lam_base, true);

        // Extreme scales: 1e-8 and 1e8 hit fast Cholesky; 1e-140 and 1e140 fall back cleanly to SVD.
        for &(scale, expect_fast) in &[
            (1e-8_f64, true),
            (1e8_f64, true),
            (1e-140_f64, false),
            (1e140_f64, false),
        ] {
            let x_s = Mat::from_fn(n, p, |i, j| x_base[(i, j)] * scale);
            let y_s: Vec<f64> = y_base.iter().map(|&v| v * scale).collect();
            let lam_s = lam_base * scale * scale;

            let maybe_fast = try_fit_ridge_cholesky(x_s.as_ref(), &y_s, lam_s, true).unwrap();
            assert_eq!(
                maybe_fast.is_some(),
                expect_fast,
                "scale={scale:e}: expected fast={expect_fast}"
            );
            let fit = RidgeModel::fit(x_s.as_ref(), &y_s, lam_s, true).unwrap();
            let svd_ref = forced_svd_fit(x_s.as_ref(), &y_s, lam_s, true);
            assert_ridge_fit_close(&fit, &svd_ref, 1e-12, &format!("scale={scale:e}"));

            // True scale equivariance against unscaled base_fit (non-vacuous at 1e-140).
            assert!(
                (fit.intercept / scale - base_fit.intercept).abs()
                    <= 1e-11 * base_fit.intercept.abs().max(1.0),
                "scale={scale:e}: intercept/scale mismatch"
            );
            assert!(
                (fit.effective_df - base_fit.effective_df).abs() <= 1e-11,
                "scale={scale:e}: effective_df mismatch"
            );
            for (j, (&got, &exp)) in fit
                .coefficients
                .iter()
                .zip(base_fit.coefficients.iter())
                .enumerate()
            {
                assert!(
                    (got - exp).abs() <= 1e-11 * exp.abs().max(1.0),
                    "scale={scale:e} coef[{j}]: {got} vs {exp}"
                );
            }
        }

        // Perfectly collinear columns: moderate lambda hits Cholesky and matches SVD;
        // lambda = 0 and tiny lambda = 1e-35 fall back to continuous SVD (V13 safeguard).
        let x_coll = Mat::from_fn(n, 4, |i, j| match j {
            0 => x_base[(i, 0)],
            1 => x_base[(i, 1)],
            2 => x_base[(i, 0)] + x_base[(i, 1)],
            3 => 2.0 * x_base[(i, 0)] - x_base[(i, 1)],
            _ => 0.0,
        });
        let fit_coll_mod = try_fit_ridge_cholesky(x_coll.as_ref(), &y_base, 2.0, true)
            .unwrap()
            .expect("moderate lambda on collinear design should succeed via Cholesky");
        let svd_coll_mod = forced_svd_fit(x_coll.as_ref(), &y_base, 2.0, true);
        assert_ridge_fit_close(&fit_coll_mod, &svd_coll_mod, 1e-12, "collinear lam=2.0");

        for &tiny_lam in &[0.0_f64, 1e-35_f64, 1e-300_f64] {
            assert!(
                try_fit_ridge_cholesky(x_coll.as_ref(), &y_base, tiny_lam, true)
                    .unwrap()
                    .is_none(),
                "collinear lam={tiny_lam:e} must fall back to SVD"
            );
            let fit = RidgeModel::fit(x_coll.as_ref(), &y_base, tiny_lam, true).unwrap();
            let svd_ref = forced_svd_fit(x_coll.as_ref(), &y_base, tiny_lam, true);
            assert_ridge_fit_close(
                &fit,
                &svd_ref,
                1e-12,
                &format!("collinear lam={tiny_lam:e}"),
            );
            assert!((fit.effective_df - 3.0).abs() <= 1e-12);
        }

        // High-dimensional p > n must fall back to SVD and match exactly.
        let (x_wide, y_wide) = make_synthetic_xy(15, 25, 5555, 0.0);
        assert!(
            try_fit_ridge_cholesky(x_wide.as_ref(), &y_wide, 1.5, true)
                .unwrap()
                .is_none()
        );
        let fit_wide = RidgeModel::fit(x_wide.as_ref(), &y_wide, 1.5, true).unwrap();
        let svd_wide = forced_svd_fit(x_wide.as_ref(), &y_wide, 1.5, true);
        assert_ridge_fit_close(&fit_wide, &svd_wide, 1e-12, "p > n wide");

        // All-zero design must fall back to SVD cleanly.
        let x_zero = Mat::<f64>::zeros(20, 4);
        assert!(
            try_fit_ridge_cholesky(x_zero.as_ref(), &y_base[..20], 1.0, true)
                .unwrap()
                .is_none()
        );
        let fit_zero = RidgeModel::fit(x_zero.as_ref(), &y_base[..20], 1.0, true).unwrap();
        let svd_zero = forced_svd_fit(x_zero.as_ref(), &y_base[..20], 1.0, true);
        assert_ridge_fit_close(&fit_zero, &svd_zero, 1e-12, "all-zero X");
    }

    #[test]
    fn fast_cholesky_rejects_non_finite_and_invalid_inputs_canonically() {
        let (n, p) = (32, 6);
        let (x_col, y) = make_synthetic_xy(n, p, 8888, 0.0);

        for &bad_val in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // Non-finite in X (F-order and C-order) reports column-major index with name "x".
            let mut x_bad_col = x_col.clone();
            x_bad_col[(7, 3)] = bad_val;
            let expected_idx = 3 * n + 7;
            let err_f = RidgeModel::fit(x_bad_col.as_ref(), &y, 1.0, true).unwrap_err();
            assert!(
                matches!(err_f, SoError::NonFiniteInput { ref name, index } if name == "x" && index == expected_idx),
                "F-order bad_val={bad_val}: got {err_f:?}"
            );

            let x_bad_row_data = mat_to_row_major(x_bad_col.as_ref());
            let x_bad_row = mat_ref_row_major(&x_bad_row_data, n, p).unwrap();
            let err_c = RidgeModel::fit(x_bad_row, &y, 1.0, true).unwrap_err();
            assert!(
                matches!(err_c, SoError::NonFiniteInput { ref name, index } if name == "x" && index == expected_idx),
                "C-order bad_val={bad_val}: got {err_c:?}"
            );

            // Non-finite in y reports index with name "y".
            let mut y_bad = y.clone();
            y_bad[11] = bad_val;
            let err_y = RidgeModel::fit(x_col.as_ref(), &y_bad, 1.0, true).unwrap_err();
            assert!(
                matches!(err_y, SoError::NonFiniteInput { ref name, index } if name == "y" && index == 11),
                "y bad_val={bad_val}: got {err_y:?}"
            );

            // Non-finite in both X and y must report X first (matching validate_xy precedence).
            let err_both = RidgeModel::fit(x_bad_col.as_ref(), &y_bad, 1.0, true).unwrap_err();
            assert!(
                matches!(err_both, SoError::NonFiniteInput { ref name, index } if name == "x" && index == expected_idx),
                "both bad_val={bad_val}: got {err_both:?}"
            );
        }

        // Negative / non-finite lambda, dimension mismatch, and empty inputs.
        assert!(matches!(
            RidgeModel::fit(x_col.as_ref(), &y, -1.0, true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            RidgeModel::fit(x_col.as_ref(), &y, f64::NAN, true),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            RidgeModel::fit(x_col.as_ref(), &y[..n - 1], 1.0, true),
            Err(SoError::DimensionMismatch { .. })
        ));
        let empty = mat_ref_col_major(&[], 0, 0).unwrap();
        assert!(matches!(
            RidgeModel::fit(empty, &[], 1.0, true),
            Err(SoError::InvalidInput(_))
        ));
    }
}
