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
    Mat, MatRef, Par, SvdSolver, SymEigSolver, accurate_mean, accurate_mean_and_residuals, dot,
    frobenius_norm, gram_xtx, inf_norm, l2_norm, mat_max_abs, mat_mul, mat_mul_t,
    mat_scal_in_place, mat_vec_mul, mat_vec_update, scal, two_sum, validate_finite_mat,
};
use so_optim::{
    CoordinateDescentConfig, ElasticNetPathResult, ElasticNetResult, GramSufficientStats,
    compute_lambda_max, log_lambda_grid, solve_elastic_net_cd, solve_elastic_net_gram_path,
    solve_elastic_net_path, solve_non_negative_gram_ridge_active_set,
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
        let d_uty: Vec<f64> = d_fac
            .iter()
            .zip(self.u_t_yc.iter())
            .map(|(&d, &uty)| d * uty)
            .collect();
        let fit_c_vec = mat_vec_mul(u, &d_uty)?;
        let base_h = if self.fit_intercept { 1.0 / nf } else { 0.0 };
        let mut fitted = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut rss = 0.0_f64;
        let mut loocv_sum = 0.0_f64;

        for (i, (&yci, &fit_c)) in self.y_c.iter().zip(fit_c_vec.iter()).enumerate() {
            let mut hii = base_h;
            for (c, &dc) in d_fac.iter().enumerate() {
                let uic = u[(i, c)];
                hii += dc * uic * uic;
            }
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

/// SVD closed-form Ridge regression with $O(np)$ analytic GCV and LOOCV, plus non-negative Ridge.
#[derive(Debug, Clone, Copy, Default)]
pub struct RidgeModel;

impl RidgeModel {
    /// Fit Ridge regression at fixed penalty `lambda >= 0`.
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

/// ElasticNet-penalized logistic regression solved via outer Newton-IRLS + inner weighted
/// coordinate descent (`glmnet` proximal Newton algorithm).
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
        let (n, p) = validate_xy("PenalizedLogitModel::fit", x, y)?;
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
        let mut xb = vec![0.0; n];
        let eval_obj = |b0: f64, beta: &[f64], xb: &mut [f64]| -> SoResult<(f64, f64)> {
            so_linalg::mat_vec_mul_into(x, beta, xb)?;
            let mut ll = 0.0_f64;
            for (&yi, &xbi) in y.iter().zip(xb.iter()) {
                let eta = (b0 + xbi).clamp(-35.0, 35.0);
                ll += yi * eta - softplus(eta);
            }
            let pen: f64 = beta
                .iter()
                .map(|&bj| {
                    config.lambda * (config.alpha * bj.abs() + 0.5 * (1.0 - config.alpha) * bj * bj)
                })
                .sum();
            Ok((-ll / nf + pen, ll))
        };

        let y_bar = (y.iter().sum::<f64>() / nf).clamp(1e-4, 1.0 - 1e-4);
        let mut intercept = if config.fit_intercept {
            (y_bar / (1.0 - y_bar)).ln()
        } else {
            0.0
        };
        let mut beta = vec![0.0_f64; p];
        let (mut cur_obj, mut cur_ll) = eval_obj(intercept, &beta, &mut xb)?;

        let cd_cfg = CoordinateDescentConfig {
            alpha: config.alpha,
            fit_intercept: config.fit_intercept,
            non_negative: false,
            max_iter: 5000,
            tol: (config.tol * 0.1).min(1e-10),
            penalty_factors: None,
        };

        let mut converged = false;
        let mut iterations = 0usize;
        let mut w = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);

        for iter in 0..config.max_iter {
            iterations = iter + 1;
            // The last accepted evaluation left X beta in the shared buffer.
            w.clear();
            z.clear();
            let mut w_sum = 0.0_f64;
            for (&yi, &xbi) in y.iter().zip(xb.iter()) {
                let eta = (intercept + xbi).clamp(-30.0, 30.0);
                let prob = expit(eta);
                let wi = (prob * (1.0 - prob)).max(1e-6);
                w_sum += wi;
                w.push(wi);
                z.push(eta + (yi - prob) / wi);
            }

            // `solve_elastic_net_cd` divides the quadratic loss by sum(w_i), whereas our outer
            // objective divides by n; rescale lambda by n / sum(w_i) so the quadratic subproblem matches exactly!
            let eff_lambda = config.lambda * (nf / w_sum);
            let cd_res = solve_elastic_net_cd(x, &z, Some(&w), eff_lambda, &cd_cfg)?;

            // Backtracking line search along proximal Newton direction to guarantee descent.
            let d0 = cd_res.intercept - intercept;
            let d_beta: Vec<f64> = cd_res
                .coef
                .iter()
                .zip(beta.iter())
                .map(|(&cn, &co)| cn - co)
                .collect();

            let mut step = 1.0_f64;
            let mut accepted = None;
            let mut cand_beta = vec![0.0_f64; p];
            for _ in 0..25 {
                let cand_b0 = intercept + step * d0;
                for ((cb, &bo), &db) in cand_beta.iter_mut().zip(beta.iter()).zip(d_beta.iter()) {
                    *cb = bo + step * db;
                }
                let (cand_obj, cand_ll) = eval_obj(cand_b0, &cand_beta, &mut xb)?;
                if cand_obj <= cur_obj + 1e-12 * cur_obj.abs().max(1.0) {
                    accepted = Some((cand_b0, cand_beta, cand_obj, cand_ll));
                    break;
                }
                step *= 0.5;
            }

            let Some((next_b0, next_beta, next_obj, next_ll)) = accepted else {
                break;
            };
            let max_delta = (next_b0 - intercept).abs().max(
                next_beta
                    .iter()
                    .zip(beta.iter())
                    .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs())),
            );
            let scale = next_b0
                .abs()
                .max(next_beta.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs())));

            intercept = next_b0;
            beta = next_beta;
            cur_obj = next_obj;
            cur_ll = next_ll;

            if max_delta <= config.tol * scale {
                converged = true;
                break;
            }
        }

        Ok(PenalizedLogitFit {
            intercept,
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
