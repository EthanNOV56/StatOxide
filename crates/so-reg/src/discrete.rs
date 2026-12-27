//! Discrete choice, overdispersed/zero-inflated count, censored Tobit, and sample-selection
//! econometric models: Logit, Probit, Multinomial Logit, Ordered Logit/Probit, NB2 Negative
//! Binomial MLE, Zero-Inflated (ZIP/ZINB), Hurdle (Poisson/NegBin), Tobit, and Heckman Two-Step.

use std::cell::RefCell;

use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    ConfInt, HypothesisTest, SoError, SoResult, SummaryTable, VcovKind, WeightKind,
    validate_finite_slice, validate_non_negative,
};
use so_dist::Bijector;
use so_formula::FormulaEncoding;
use so_infer::{HypothesisTarget, PredictScale, SingleIndexPredictor};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, ProductWorkspace, SymEigSolver,
    accurate_mean_and_residuals, axpy, col_ref_from_slice, col_to_vec, dot, gram_xtwx, inf_norm,
    l2_norm, mat_axpy_in_place, mat_mul, mat_mul_t, mat_ref_row_major, mat_scal_in_place,
    mat_vec_mul, mat_vec_mul_into, mat_vec_update, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, FiniteDiffObjective, IrlsConfig, LbfgsConfig, OptimConfig,
    ScalarObjective, TrustRegionConfig, TwiceDiffObjective, minimize_lbfgs, minimize_lbfgs_b,
    minimize_trust_region_ncg,
};
use so_special::{
    NeumaierSum, digamma, expit, lgamma, log_ndtr, log_norm_sf, log1mexp, logaddexp, logit,
    logsumexp, norm_cdf, norm_ppf, softplus, trigamma,
};

use crate::diagnostics::likelihood_ratio_test;
use crate::glm::{GlmConfig, GlmFamily, GlmFit, GlmLink, GlmModel, MarginalEffectsResult};
use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, factor_equilibrated_qr_mat,
    find_constant_column, has_constant_column, inverse_mills_ratio, invert_symmetric_matrix,
    norm_pdf, normal_inference, resolve_col_names, serde_mat, standardize_design,
    std_errors_from_vcov, symmetrize, transform_vcov, two_sided_normal_p, upper_mills_ratio,
    validate_xy,
};

/// Shared optimization and inference configuration for discrete-choice and censored MLEs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscreteConfig {
    /// Core optimizer convergence tolerances and iteration budget.
    pub optim: OptimConfig,
    /// Optional $L_2$ ridge stabilization $\lambda \ge 0$ (default `0.0`).
    pub ridge: f64,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for DiscreteConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig {
                max_iter: 500,
                grad_tol: 1e-8,
                f_tol: 1e-13,
                x_tol: 1e-13,
            },
            ridge: 0.0,
            alpha: 0.05,
        }
    }
}

impl DiscreteConfig {
    fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        validate_non_negative("DiscreteConfig::ridge", self.ridge)?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "DiscreteConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        Ok(())
    }

    fn lbfgs_config(&self) -> LbfgsConfig {
        LbfgsConfig {
            optim: self.optim.clone(),
            ..LbfgsConfig::default()
        }
    }
}

// ============================================================================
// 1. Binary Choice: Logit & Probit
// ============================================================================

/// Fitted binary choice model returned by [`LogitModel`] and [`ProbitModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryChoiceFit {
    /// Underlying binomial GLM fit.
    pub glm: GlmFit,
    /// Maximized log-likelihood $\ell(\hat{\beta})$.
    pub log_likelihood: f64,
    /// Null (intercept-only) log-likelihood $\ell_0$.
    pub ll_null: f64,
    /// McFadden's pseudo-$R^2 = 1 - \ell(\hat{\beta}) / \ell_0$.
    pub mcfadden_r2: f64,
    /// Likelihood-ratio test of all non-intercept coefficients against the null model.
    pub llr_test: HypothesisTest,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
}

impl BinaryChoiceFit {
    /// Predict event probabilities $\hat{P}(Y = 1 \mid X_{\text{new}})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_proba(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.glm.predict_mean(x_new, None)
    }

    /// Compute Average Marginal Effects (AME) with exact Delta-method standard errors.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GlmFit::average_marginal_effects`].
    pub fn average_marginal_effects(&self, x: MatRef<'_, f64>) -> SoResult<MarginalEffectsResult> {
        self.glm.average_marginal_effects(x)
    }

    /// Compute Marginal Effects at Means (MEM) with exact Delta-method standard errors.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GlmFit::marginal_effects_at_means`].
    pub fn marginal_effects_at_means(&self, x: MatRef<'_, f64>) -> SoResult<MarginalEffectsResult> {
        self.glm.marginal_effects_at_means(x)
    }

    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = self.glm.summary();
        tbl.title = match self.glm.link {
            GlmLink::Logit => "Logit Binary Choice Results".to_owned(),
            GlmLink::Probit => "Probit Binary Choice Results".to_owned(),
            _ => "Binary Choice Results".to_owned(),
        };
        tbl.metadata.push((
            "Pseudo R-squ. (McFadden)".to_owned(),
            format!("{:.4}", self.mcfadden_r2),
        ));
        tbl.metadata
            .push(("LL-Null".to_owned(), format!("{:.4}", self.ll_null)));
        tbl.metadata.push((
            "LLR p-value".to_owned(),
            format!("{:.4e}", self.llr_test.p_value),
        ));
        tbl
    }
}

impl HypothesisTarget for BinaryChoiceFit {
    fn param_names(&self) -> &[String] {
        self.glm.param_names()
    }

    fn params(&self) -> &[f64] {
        self.glm.params()
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.glm.vcov()
    }

    fn vcov_kind(&self) -> VcovKind {
        self.glm.vcov_kind()
    }

    fn weight_kind(&self) -> WeightKind {
        self.glm.weight_kind()
    }

    fn residual_df(&self) -> Option<f64> {
        self.glm.residual_df()
    }

    fn is_full_rank(&self) -> bool {
        self.glm.is_full_rank()
    }
}

impl SingleIndexPredictor for BinaryChoiceFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        self.glm.eval_link_hyperdual(eta, scale)
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.glm.formula_encoding()
    }
}

fn fit_binary_choice(
    x: MatRef<'_, f64>,
    y: &[f64],
    link: GlmLink,
    config: &DiscreteConfig,
    col_names: Option<&[String]>,
) -> SoResult<BinaryChoiceFit> {
    config.validate()?;
    let (n, _) = validate_xy("BinaryChoice::fit", x, y)?;
    let mut glm_cfg = GlmConfig::new(GlmFamily::Binomial).with_link(link);
    glm_cfg.alpha = config.alpha;
    glm_cfg.irls = IrlsConfig {
        ridge: config.ridge,
        penalize_first: !has_constant_column(x),
        tol: config.optim.grad_tol.min(1e-10),
        max_iter: config.optim.max_iter.max(100),
        ..IrlsConfig::default()
    };

    let glm = GlmModel::fit(x, y, &glm_cfg, col_names)?;
    let y_bar = (y.iter().sum::<f64>() / (n as f64)).clamp(1e-15, 1.0 - 1e-15);
    let ll_null: f64 = y
        .iter()
        .map(|&yi| yi * y_bar.ln() + (1.0 - yi) * (1.0 - y_bar).ln())
        .sum();
    let ll = glm.log_likelihood;
    let mcfadden_r2 = if ll_null < 0.0 {
        1.0 - ll / ll_null
    } else {
        0.0
    };
    let df_llr = if has_constant_column(x) {
        (glm.rank.saturating_sub(1)).max(1) as f64
    } else {
        glm.rank.max(1) as f64
    };
    let llr_test = likelihood_ratio_test(ll.max(ll_null), ll_null, df_llr)?;

    Ok(BinaryChoiceFit {
        log_likelihood: ll,
        ll_null,
        mcfadden_r2,
        llr_test,
        aic: glm.aic,
        bic: glm.bic,
        glm,
    })
}

/// Logistic binary choice MLE estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct LogitModel;

impl LogitModel {
    /// Fit a binary Logit model on `(x, y)` where $y_i \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or solver failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &DiscreteConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<BinaryChoiceFit> {
        fit_binary_choice(x, y, GlmLink::Logit, config, col_names)
    }
}

/// Probit binary choice MLE estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProbitModel;

impl ProbitModel {
    /// Fit a binary Probit model on `(x, y)` where $y_i \in [0, 1]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or solver failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &DiscreteConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<BinaryChoiceFit> {
        fit_binary_choice(x, y, GlmLink::Probit, config, col_names)
    }
}

// ============================================================================
// 2. Multinomial Logit (Softmax MLE with Exact Block Hessian)
// ============================================================================

/// Shared outcome container for $1/N$-scaled damped Newton solvers.
struct NewtonOut {
    x: Vec<f64>,
    f_scaled: f64,
    hess_scaled: Option<Mat<f64>>,
    converged: bool,
    iterations: usize,
    grad_norm: f64,
}

/// Copy square matrix `src` into `dst` and add `shift` to its diagonal without allocation.
fn copy_mat_with_diag_shift(src: MatRef<'_, f64>, dst: &mut Mat<f64>, shift: f64) {
    let dim = src.nrows();
    for c in 0..dim {
        for r in 0..dim {
            dst[(r, c)] = src[(r, c)];
        }
        dst[(c, c)] += shift;
    }
}

/// Solve `(H + mu * I) d = -g` for a guaranteed finite descent direction `g^T d < 0`.
///
/// Attempts undamped Cholesky (`mu = 0`) first, then optionally an exact minimum-eigenvalue
/// spectral shift (for non-convex Hessians such as NB2/ZIP far from the MLE), and finally a
/// relative Levenberg–Marquardt diagonal damping ladder. Returns `(dir, g_dot_d, undamped)`.
fn solve_spd_newton_step(
    hess: MatRef<'_, f64>,
    grad: &[f64],
    h_try: &mut Mat<f64>,
    use_eig_shift: bool,
) -> SoResult<Option<(Vec<f64>, f64, bool)>> {
    let dim = grad.len();
    let neg_grad: Vec<f64> = grad.iter().map(|&g| -g).collect();

    if let Ok(chol) = CholeskySolver::factor(hess)
        && let Ok(col) = chol.solve(col_ref_from_slice(&neg_grad))
    {
        let dir = col_to_vec(col.as_ref());
        if dir.iter().all(|v| v.is_finite()) {
            let g_dot_d = dot(grad, &dir)?;
            if g_dot_d.is_finite() && g_dot_d < 0.0 {
                return Ok(Some((dir, g_dot_d, true)));
            }
        }
    }

    let mut h_max_diag = 1.0_f64;
    for k in 0..dim {
        let dk = hess[(k, k)].abs();
        if dk.is_finite() && dk > h_max_diag {
            h_max_diag = dk;
        }
    }

    if use_eig_shift
        && dim <= 128
        && let Ok(eig) = SymEigSolver::factor(hess)
    {
        let lmin = eig.eigenvalues()[0];
        if lmin.is_finite() {
            let base_shift = (-lmin).max(0.0) + 1e-6 * h_max_diag;
            for &mult in &[1.0_f64, 10.0, 100.0, 1e4] {
                let damp = base_shift * mult;
                copy_mat_with_diag_shift(hess, h_try, damp);
                if let Ok(chol) = CholeskySolver::factor(h_try.as_ref())
                    && let Ok(col) = chol.solve(col_ref_from_slice(&neg_grad))
                {
                    let dir = col_to_vec(col.as_ref());
                    if dir.iter().all(|v| v.is_finite()) {
                        let g_dot_d = dot(grad, &dir)?;
                        if g_dot_d.is_finite() && g_dot_d < 0.0 {
                            return Ok(Some((dir, g_dot_d, false)));
                        }
                    }
                }
            }
        }
    }

    for &rel_damp in &[1e-10_f64, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0, 1e4] {
        let damp = rel_damp * h_max_diag;
        copy_mat_with_diag_shift(hess, h_try, damp);
        if let Ok(chol) = CholeskySolver::factor(h_try.as_ref())
            && let Ok(col) = chol.solve(col_ref_from_slice(&neg_grad))
        {
            let dir = col_to_vec(col.as_ref());
            if dir.iter().all(|v| v.is_finite()) {
                let g_dot_d = dot(grad, &dir)?;
                if g_dot_d.is_finite() && g_dot_d < 0.0 {
                    return Ok(Some((dir, g_dot_d, false)));
                }
            }
        }
    }

    Ok(None)
}

struct MnLogitWorkspace {
    eta_mat: Mat<f64>,
    diff_mat: Mat<f64>,
    grad_mat: Mat<f64>,
    row_exp: Vec<f64>,
    w_cd: Vec<f64>,
    block: Mat<f64>,
    prod_ws: ProductWorkspace,
}

struct MnLogitObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [usize],
    n_classes: usize,
    ridge: f64,
    ws: RefCell<MnLogitWorkspace>,
}

impl<'a> MnLogitObj<'a> {
    fn new(x: MatRef<'a, f64>, y: &'a [usize], n_classes: usize, ridge: f64) -> Self {
        let n = x.nrows();
        let p = x.ncols();
        let km1 = n_classes - 1;
        Self {
            x,
            y,
            n_classes,
            ridge,
            ws: RefCell::new(MnLogitWorkspace {
                eta_mat: Mat::<f64>::zeros(n, km1),
                diff_mat: Mat::<f64>::zeros(n, km1),
                grad_mat: Mat::<f64>::zeros(km1, p),
                row_exp: vec![0.0_f64; km1],
                w_cd: vec![0.0_f64; n],
                block: Mat::<f64>::zeros(p, p),
                prod_ws: ProductWorkspace::default(),
            }),
        }
    }

    fn eval_scaled_nll_only(&self, theta: &[f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_classes - 1;
        let inv_n = 1.0 / (n as f64);
        let theta_mat = mat_ref_row_major(theta, km1, p)?;
        let mut ws_guard = self.ws.borrow_mut();
        let MnLogitWorkspace {
            eta_mat, prod_ws, ..
        } = &mut *ws_guard;
        prod_ws.mul_into(0.0, eta_mat.as_mut(), 1.0, self.x, theta_mat.transpose())?;

        let mut nll_acc = NeumaierSum::new();
        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut max_idx = 0usize;
            let mut max_val = 0.0_f64;
            for c in 0..km1 {
                let v = eta_mat[(i, c)];
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "MultinomialLogit: non-finite linear predictor".to_owned(),
                    ));
                }
                if v > max_val {
                    max_val = v;
                    max_idx = c + 1;
                }
            }
            let mut rest = if max_idx == 0 {
                0.0_f64
            } else {
                (-max_val).exp()
            };
            for c in 0..km1 {
                if c + 1 != max_idx {
                    rest += (eta_mat[(i, c)] - max_val).exp();
                }
            }
            let logit_y = if yi == 0 { 0.0 } else { eta_mat[(i, yi - 1)] };
            nll_acc.add((max_val - logit_y) + rest.ln_1p());
        }

        let mut val = nll_acc.sum() * inv_n;
        if self.ridge > 0.0 {
            let nrm = l2_norm(theta);
            val += 0.5 * (self.ridge * inv_n) * (nrm * nrm);
        }
        Ok(val)
    }

    fn eval_scaled_nll_grad(
        &self,
        theta: &[f64],
        grad: &mut [f64],
        mut probs_out: Option<&mut Mat<f64>>,
    ) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_classes - 1;
        let inv_n = 1.0 / (n as f64);
        let theta_mat = mat_ref_row_major(theta, km1, p)?;
        let mut ws_guard = self.ws.borrow_mut();
        let MnLogitWorkspace {
            eta_mat,
            diff_mat,
            grad_mat,
            row_exp,
            prod_ws,
            ..
        } = &mut *ws_guard;
        prod_ws.mul_into(0.0, eta_mat.as_mut(), 1.0, self.x, theta_mat.transpose())?;

        let mut nll_acc = NeumaierSum::new();
        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut max_idx = 0usize;
            let mut max_val = 0.0_f64;
            for c in 0..km1 {
                let v = eta_mat[(i, c)];
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "MultinomialLogit: non-finite linear predictor".to_owned(),
                    ));
                }
                if v > max_val {
                    max_val = v;
                    max_idx = c + 1;
                }
            }
            let mut rest = if max_idx == 0 {
                0.0_f64
            } else {
                (-max_val).exp()
            };
            for (c, re) in row_exp.iter_mut().enumerate() {
                if c + 1 == max_idx {
                    *re = 1.0;
                } else {
                    let e = (eta_mat[(i, c)] - max_val).exp();
                    *re = e;
                    rest += e;
                }
            }
            let logit_y = if yi == 0 { 0.0 } else { eta_mat[(i, yi - 1)] };
            nll_acc.add((max_val - logit_y) + rest.ln_1p());

            let inv_z = 1.0 / (1.0 + rest);
            if let Some(pm) = probs_out.as_deref_mut() {
                for (c, &re) in row_exp.iter().enumerate() {
                    let prob = re * inv_z;
                    pm[(i, c)] = prob;
                    diff_mat[(i, c)] = if yi == c + 1 {
                        if c + 1 == max_idx {
                            -rest * inv_z
                        } else {
                            prob - 1.0
                        }
                    } else {
                        prob
                    };
                }
            } else {
                for (c, &re) in row_exp.iter().enumerate() {
                    let prob = re * inv_z;
                    diff_mat[(i, c)] = if yi == c + 1 {
                        if c + 1 == max_idx {
                            -rest * inv_z
                        } else {
                            prob - 1.0
                        }
                    } else {
                        prob
                    };
                }
            }
        }

        prod_ws.mul_into(
            0.0,
            grad_mat.as_mut(),
            inv_n,
            diff_mat.as_ref().transpose(),
            self.x,
        )?;
        for c in 0..km1 {
            let base = c * p;
            for j in 0..p {
                grad[base + j] = grad_mat[(c, j)];
            }
        }

        let mut val = nll_acc.sum() * inv_n;
        if self.ridge > 0.0 {
            let ridge_scaled = self.ridge * inv_n;
            let nrm = l2_norm(theta);
            val += 0.5 * ridge_scaled * (nrm * nrm);
            axpy(ridge_scaled, theta, grad)?;
        }
        Ok(val)
    }

    fn assemble_scaled_hessian_from_probs(
        &self,
        probs: MatRef<'_, f64>,
        hess: &mut Mat<f64>,
    ) -> SoResult<()> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_classes - 1;
        let dim = km1 * p;
        let inv_n = 1.0 / (n as f64);

        let mut ws_guard = self.ws.borrow_mut();
        let MnLogitWorkspace {
            w_cd,
            block,
            prod_ws,
            ..
        } = &mut *ws_guard;

        for c in 0..km1 {
            let row_off = c * p;
            for d in c..km1 {
                let col_off = d * p;
                if c == d {
                    for (i, slot) in w_cd.iter_mut().enumerate().take(n) {
                        let pc = probs[(i, c)];
                        *slot = pc * (1.0 - pc) * inv_n;
                    }
                } else {
                    for (i, slot) in w_cd.iter_mut().enumerate().take(n) {
                        *slot = -probs[(i, c)] * probs[(i, d)] * inv_n;
                    }
                }
                prod_ws.weighted_into(block, self.x, w_cd)?;
                for b in 0..p {
                    for a in 0..p {
                        let val = block[(a, b)];
                        hess[(row_off + a, col_off + b)] = val;
                        if c != d {
                            hess[(col_off + b, row_off + a)] = val;
                        }
                    }
                }
            }
        }
        if self.ridge > 0.0 {
            let ridge_scaled = self.ridge * inv_n;
            for k in 0..dim {
                hess[(k, k)] += ridge_scaled;
            }
        }
        symmetrize(hess)?;
        Ok(())
    }
}

impl ScalarObjective for MnLogitObj<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        self.eval_scaled_nll_only(theta)
    }
}

impl DiffObjective for MnLogitObj<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.eval_scaled_nll_grad(theta, grad, None)
    }
}

impl TwiceDiffObjective for MnLogitObj<'_> {
    fn hessian(&self, theta: &[f64]) -> SoResult<Mat<f64>> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_classes - 1;
        let dim = km1 * p;
        let mut probs = Mat::<f64>::zeros(n, km1);
        let mut grad_tmp = vec![0.0_f64; dim];
        let _ = self.eval_scaled_nll_grad(theta, &mut grad_tmp, Some(&mut probs))?;
        let mut hess = Mat::<f64>::zeros(dim, dim);
        self.assemble_scaled_hessian_from_probs(probs.as_ref(), &mut hess)?;
        Ok(hess)
    }
}

/// Fitted Multinomial Logit (base-category 0 softmax MLE) result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultinomialLogitFit {
    /// Coefficient matrix of shape `(n_classes - 1, p)` (row `c - 1` corresponds to class `c`).
    #[serde(with = "serde_mat")]
    pub coefficients: Mat<f64>,
    /// Standard errors of shape `(n_classes - 1, p)`.
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Asymptotic $z$-statistics of shape `(n_classes - 1, p)`.
    #[serde(with = "serde_mat")]
    pub z_values: Mat<f64>,
    /// Two-sided $p$-values of shape `(n_classes - 1, p)`.
    #[serde(with = "serde_mat")]
    pub p_values: Mat<f64>,
    /// Full parameter covariance matrix of shape `((n_classes - 1)*p, (n_classes - 1)*p)`.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Number of outcome classes $K$.
    pub n_classes: usize,
    /// Maximized log-likelihood.
    pub log_likelihood: f64,
    /// Null (intercept-only) log-likelihood.
    pub ll_null: f64,
    /// McFadden's pseudo-$R^2$.
    pub mcfadden_r2: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Whether optimizer converged cleanly.
    pub converged: bool,
    /// Outer optimization iterations.
    pub iterations: usize,
}

impl MultinomialLogitFit {
    /// Predict class probability matrix of shape `(x_new.nrows(), n_classes)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let p = self.coefficients.ncols();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "MultinomialLogitFit::predict_proba columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let n = x_new.nrows();
        let k = self.n_classes;
        let mut out = Mat::<f64>::zeros(n, k);
        let mut logits = vec![0.0_f64; k];
        let mut row = vec![0.0; p];
        for i in 0..n {
            for (j, v) in row.iter_mut().enumerate() {
                *v = x_new[(i, j)];
            }
            so_linalg::mat_vec_mul_into(self.coefficients.as_ref(), &row, &mut logits[1..])?;
            let lse = logsumexp(&logits);
            for c in 0..k {
                out[(i, c)] = (logits[c] - lse).exp();
            }
        }
        Ok(out)
    }
}

/// Overflow-safe equilibrated population standard deviation of compensated residuals.
#[inline]
fn pop_sd_from_residuals(residuals: &[f64]) -> f64 {
    if residuals.is_empty() {
        return 0.0;
    }
    l2_norm(residuals) / (residuals.len() as f64).sqrt()
}

/// Compute minimum relative eigenvalue of `h_final` whitened by the positive diagonal
/// `h_null_diag`, detecting complete/quasi-complete separation curvature collapse.
fn min_relative_fisher_eig_from_diag(h_null_diag: &[f64], h_final: MatRef<'_, f64>) -> Option<f64> {
    let d = h_null_diag.len();
    if d == 0 || h_final.nrows() != d || h_final.ncols() != d {
        return None;
    }
    let mut inv_sqrt = Vec::with_capacity(d);
    for &dj in h_null_diag {
        if !dj.is_finite() || dj <= 0.0 {
            return None;
        }
        inv_sqrt.push(1.0 / dj.sqrt());
    }
    let rel = Mat::from_fn(d, d, |i, j| {
        h_final[(i, j)].midpoint(h_final[(j, i)]) * inv_sqrt[i] * inv_sqrt[j]
    });
    if validate_finite_mat("rel", rel.as_ref()).is_err() {
        return None;
    }
    SymEigSolver::factor(rel.as_ref())
        .ok()
        .map(|eig| eig.eigenvalues()[0])
}

/// Compute minimum relative eigenvalue of `h_final` whitened by the diagonal of null
/// information `h_null`, detecting complete/quasi-complete separation curvature collapse.
fn min_relative_fisher_eig(h_null: MatRef<'_, f64>, h_final: MatRef<'_, f64>) -> Option<f64> {
    let d = h_null.nrows();
    if d == 0 || h_null.ncols() != d {
        return None;
    }
    let diag: Vec<f64> = (0..d).map(|j| h_null[(j, j)]).collect();
    min_relative_fisher_eig_from_diag(&diag, h_final)
}

/// Apply block-diagonal `(I_{km1} \otimes J1) * theta_std`.
fn apply_block_j1(
    j1: MatRef<'_, f64>,
    theta_std: &[f64],
    km1: usize,
    p: usize,
) -> SoResult<Vec<f64>> {
    let mut out = vec![0.0_f64; km1 * p];
    for c in 0..km1 {
        let off = c * p;
        let mapped = mat_vec_mul(j1, &theta_std[off..off + p])?;
        out[off..off + p].copy_from_slice(&mapped);
    }
    Ok(out)
}

/// Apply block-diagonal congruence `(I_{km1} \otimes J1) * vcov_std * (I_{km1} \otimes J1^T)`.
fn apply_block_j1_vcov(
    j1: MatRef<'_, f64>,
    vcov_std: MatRef<'_, f64>,
    km1: usize,
    p: usize,
) -> SoResult<Mat<f64>> {
    let dim = km1 * p;
    let mut out = Mat::<f64>::zeros(dim, dim);
    for c in 0..km1 {
        let rc = c * p;
        for d in c..km1 {
            let cd = d * p;
            let block = Mat::from_fn(p, p, |a, b| vcov_std[(rc + a, cd + b)]);
            let jb = mat_mul(j1, block.as_ref())?;
            let jbj = mat_mul_t(jb.as_ref(), j1)?;
            for a in 0..p {
                for b in 0..p {
                    let val = jbj[(a, b)];
                    out[(rc + a, cd + b)] = val;
                    if c != d {
                        out[(cd + b, rc + a)] = val;
                    }
                }
            }
        }
    }
    symmetrize(&mut out)?;
    Ok(out)
}

struct MnLogitSolveOut {
    theta: Vec<f64>,
    f_scaled: f64,
    probs: Mat<f64>,
    converged: bool,
    iterations: usize,
}

/// Solve strictly convex $1/N$-scaled Multinomial Logit via fused damped exact Newton–Raphson
/// with ULP-aware polishing and Trust-Region NCG / L-BFGS fallback.
fn solve_mnlogit_objective(
    obj: &MnLogitObj<'_>,
    x0: &[f64],
    config: &DiscreteConfig,
) -> SoResult<MnLogitSolveOut> {
    let n = obj.x.nrows();
    let km1 = obj.n_classes - 1;
    let dim = x0.len();
    let tol_scaled = config
        .optim
        .grad_tol
        .min((config.optim.grad_tol / (n as f64)).max(1e-12));

    let mut theta = x0.to_vec();
    let mut cand = vec![0.0_f64; dim];
    let mut grad = vec![0.0_f64; dim];
    let mut g_try = vec![0.0_f64; dim];
    let mut probs = Mat::<f64>::zeros(n, km1);
    let mut probs_try = Mat::<f64>::zeros(n, km1);
    let mut converged = false;
    let mut iters = 0usize;

    let mut f = obj.eval_scaled_nll_grad(&theta, &mut grad, Some(&mut probs))?;

    if dim <= 250 {
        let mut hess = Mat::<f64>::zeros(dim, dim);
        let mut h_try = Mat::<f64>::zeros(dim, dim);

        for iter in 0..config.optim.max_iter {
            let gnorm = inf_norm(&grad);
            if gnorm <= tol_scaled {
                converged = true;
                iters = iter;
                break;
            }
            iters = iter + 1;

            obj.assemble_scaled_hessian_from_probs(probs.as_ref(), &mut hess)?;
            let Some((dir, g_dot_d, undamped)) =
                solve_spd_newton_step(hess.as_ref(), &grad, &mut h_try, false)?
            else {
                break;
            };

            let theta_inf = inf_norm(&theta).max(1.0);
            let full_step_inf = inf_norm(&dir);
            if undamped
                && full_step_inf <= config.optim.x_tol.max(1e-14) * theta_inf
                && gnorm <= config.optim.grad_tol
            {
                converged = true;
                break;
            }

            let eps_f = 64.0 * f64::EPSILON * f.abs().max(1.0);
            let mut alpha = 1.0_f64;
            let mut accepted = false;

            for ((c_slot, &t), &d) in cand.iter_mut().zip(theta.iter()).zip(dir.iter()) {
                *c_slot = t + d;
            }
            if let Ok(f_try) = obj.eval_scaled_nll_grad(&cand, &mut g_try, Some(&mut probs_try)) {
                let gnorm_try = inf_norm(&g_try);
                if f_try.is_finite()
                    && gnorm_try.is_finite()
                    && f_try <= f + 1e-4 * g_dot_d + eps_f
                    && (f_try < f || (undamped && gnorm_try < gnorm))
                {
                    std::mem::swap(&mut theta, &mut cand);
                    std::mem::swap(&mut grad, &mut g_try);
                    std::mem::swap(&mut probs, &mut probs_try);
                    f = f_try;
                    accepted = true;
                }
            }

            if !accepted {
                alpha = 0.5;
                for _ in 0..30 {
                    for ((c_slot, &t), &d) in cand.iter_mut().zip(theta.iter()).zip(dir.iter()) {
                        *c_slot = t + alpha * d;
                    }
                    if let Ok(f_try) = obj.eval_scaled_nll_only(&cand)
                        && f_try.is_finite()
                        && f_try <= f + 1e-4 * alpha * g_dot_d + eps_f
                        && (f_try < f || (alpha * g_dot_d.abs() <= eps_f && f_try <= f))
                    {
                        let f_prev = f;
                        let f_new =
                            obj.eval_scaled_nll_grad(&cand, &mut g_try, Some(&mut probs_try))?;
                        let gnorm_try = inf_norm(&g_try);
                        if f_new < f_prev || gnorm_try < gnorm {
                            std::mem::swap(&mut theta, &mut cand);
                            std::mem::swap(&mut grad, &mut g_try);
                            std::mem::swap(&mut probs, &mut probs_try);
                            f = f_new;
                            accepted = true;
                        }
                        break;
                    }
                    alpha *= 0.5;
                }
            }
            if !accepted {
                break;
            }

            let step_inf = alpha * full_step_inf;
            let gnorm_new = inf_norm(&grad);
            let theta_inf_new = inf_norm(&theta).max(1.0);
            if gnorm_new <= tol_scaled
                || (undamped
                    && alpha == 1.0
                    && step_inf <= config.optim.x_tol.max(1e-14) * theta_inf_new
                    && gnorm_new <= config.optim.grad_tol)
            {
                converged = true;
                break;
            }
        }
    }

    if converged || iters >= config.optim.max_iter {
        return Ok(MnLogitSolveOut {
            theta,
            f_scaled: f,
            probs,
            converged,
            iterations: iters,
        });
    }

    // Safety fallback from best Newton iterate via Trust-Region NCG then L-BFGS on scaled objective.
    let mut fallback_optim = config.optim.clone();
    fallback_optim.grad_tol = tol_scaled;
    fallback_optim.max_iter = config.optim.max_iter.saturating_sub(iters).max(1);
    let tr_cfg = TrustRegionConfig {
        optim: fallback_optim.clone(),
        ..TrustRegionConfig::default()
    };
    let lbfgs_cfg = LbfgsConfig {
        optim: fallback_optim,
        ..LbfgsConfig::default()
    };
    let res = match minimize_trust_region_ncg(obj, &theta, &tr_cfg) {
        Ok(r) if r.converged => r,
        Ok(r) => {
            let lbfgs = minimize_lbfgs(obj, &r.x, &lbfgs_cfg)?;
            if lbfgs.value <= r.value { lbfgs } else { r }
        }
        Err(_) => minimize_lbfgs(obj, &theta, &lbfgs_cfg)?,
    };
    let f_final = obj.eval_scaled_nll_grad(&res.x, &mut grad, Some(&mut probs))?;
    Ok(MnLogitSolveOut {
        theta: res.x,
        f_scaled: f_final,
        probs,
        converged: res.converged,
        iterations: iters + res.iterations,
    })
}

/// Multinomial Logit (softmax) MLE with base category `0`, analytic gradient, and exact block Hessian.
#[derive(Debug, Clone, Copy, Default)]
pub struct MultinomialLogit;

impl MultinomialLogit {
    /// Fit Multinomial Logit for integer class labels `y_classes` in `0..n_classes`.
    ///
    /// Internally standardizes non-constant columns, solves the convex softmax MLE via exact
    /// damped Newton–Raphson with Trust-Region / L-BFGS fallback, and analytically maps
    /// coefficients and observed Fisher covariance back to the original predictor scale.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `n_classes < 2`, labels are out of range, or dimensions mismatch.
    pub fn fit(
        x: MatRef<'_, f64>,
        y_classes: &[usize],
        n_classes: usize,
        config: &DiscreteConfig,
    ) -> SoResult<MultinomialLogitFit> {
        config.validate()?;
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(SoError::InvalidInput(
                "MultinomialLogit::fit: design matrix must be non-empty".to_owned(),
            ));
        }
        if n_classes < 2 {
            return Err(SoError::InvalidInput(format!(
                "MultinomialLogit::fit requires n_classes >= 2, got {n_classes}"
            )));
        }
        if y_classes.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "MultinomialLogit::fit y_classes".to_owned(),
                expected: n,
                actual: y_classes.len(),
            });
        }
        validate_finite_mat("x", x)?;
        let mut counts = vec![0usize; n_classes];
        for (i, &cls) in y_classes.iter().enumerate() {
            if cls >= n_classes {
                return Err(SoError::InvalidInput(format!(
                    "MultinomialLogit::fit: y_classes[{i}] = {cls} >= n_classes ({n_classes})"
                )));
            }
            counts[cls] += 1;
        }

        let km1 = n_classes - 1;
        let dim = km1 * p;
        let nf = n as f64;

        if config.ridge == 0.0 {
            let (qr_x, _, _, _) = factor_equilibrated_qr_mat(x, n)?;
            if qr_x.rank() < p {
                return Err(SoError::SingularMatrix(format!(
                    "MultinomialLogit::fit: design matrix is rank-deficient (rank {} < {p})",
                    qr_x.rank()
                )));
            }
            for (cls, &cnt) in counts.iter().enumerate() {
                if cnt == 0 {
                    return Err(SoError::NumericalInstability(format!(
                        "MultinomialLogit::fit: class {cls} has zero observations (complete separation)"
                    )));
                }
            }
        }

        // Standardize predictor columns for scale-invariant Newton/TR/L-BFGS conditioning.
        let (x_std, j1, intercept_col) = standardize_design(x)?;
        let mut theta_std0 = vec![0.0_f64; dim];
        if let Some(ic) = intercept_col {
            let base_cnt = counts[0].max(1) as f64;
            for c in 0..km1 {
                let c_cnt = counts[c + 1].max(1) as f64;
                theta_std0[c * p + ic] = (c_cnt / base_cnt).ln();
            }
        }

        let std_obj = MnLogitObj::new(x_std.as_ref(), y_classes, n_classes, 0.0);
        let std_out = solve_mnlogit_objective(&std_obj, &theta_std0, config)?;
        let theta_unstd = apply_block_j1(j1.as_ref(), &std_out.theta, km1, p)?;

        let (theta_final, converged, iterations, vcov, ll) = if config.ridge == 0.0 {
            // Compute null Fisher diagonal directly in O(N * p) without forming dense off-diagonal blocks.
            let mut col_sq = vec![0.0_f64; p];
            for (j, sq) in col_sq.iter_mut().enumerate() {
                let mut acc = NeumaierSum::new();
                for i in 0..n {
                    let v = x_std[(i, j)];
                    acc.add(v * v);
                }
                *sq = acc.sum();
            }
            let mut h_null_diag = Vec::with_capacity(dim);
            for c in 0..km1 {
                let p_c = if intercept_col.is_some() {
                    (counts[c + 1] as f64) / nf
                } else {
                    1.0 / (n_classes as f64)
                };
                let w_c = p_c * (1.0 - p_c);
                for &sq in &col_sq {
                    h_null_diag.push(w_c * sq);
                }
            }

            let mut hess_std = Mat::<f64>::zeros(dim, dim);
            std_obj.assemble_scaled_hessian_from_probs(std_out.probs.as_ref(), &mut hess_std)?;
            mat_scal_in_place(nf, hess_std.as_mut())?;

            let max_abs_theta = inf_norm(&std_out.theta);
            let min_rel = min_relative_fisher_eig_from_diag(&h_null_diag, hess_std.as_ref());
            let sep_collapsed = min_rel.is_none_or(|ev| !ev.is_finite() || ev <= 1e-6)
                && (max_abs_theta >= 10.0 || !std_out.converged);
            if sep_collapsed {
                return Err(SoError::NumericalInstability(
                    "MultinomialLogit::fit: complete or quasi-complete separation detected"
                        .to_owned(),
                ));
            }
            let vcov_std = invert_symmetric_matrix(hess_std.as_ref()).map_err(|err| {
                if max_abs_theta >= 10.0 || !std_out.converged {
                    SoError::NumericalInstability(
                        "MultinomialLogit::fit: complete or quasi-complete separation caused singular Fisher information"
                            .to_owned(),
                    )
                } else {
                    err
                }
            })?;
            if !std_out.converged {
                let mut g_end = vec![0.0_f64; dim];
                let _ = std_obj.eval_scaled_nll_grad(&std_out.theta, &mut g_end, None);
                let gnorm = nf * inf_norm(&g_end);
                return Err(SoError::ConvergenceFailure {
                    algorithm: "MultinomialLogit".to_owned(),
                    iterations: std_out.iterations,
                    detail: format!(
                        "failed to converge within {} iterations (grad_inf = {gnorm:.3e})",
                        config.optim.max_iter
                    ),
                });
            }
            let vcov_orig = apply_block_j1_vcov(j1.as_ref(), vcov_std.as_ref(), km1, p)?;
            let ll_val = -nf * std_out.f_scaled;
            (
                theta_unstd,
                std_out.converged,
                std_out.iterations,
                vcov_orig,
                ll_val,
            )
        } else {
            let pen_obj = MnLogitObj::new(x, y_classes, n_classes, config.ridge);
            let pen_out = solve_mnlogit_objective(&pen_obj, &theta_unstd, config)?;
            if !pen_out.converged {
                let mut g_end = vec![0.0_f64; dim];
                let _ = pen_obj.eval_scaled_nll_grad(&pen_out.theta, &mut g_end, None);
                let gnorm = nf * inf_norm(&g_end);
                return Err(SoError::ConvergenceFailure {
                    algorithm: "MultinomialLogit".to_owned(),
                    iterations: pen_out.iterations,
                    detail: format!(
                        "failed to converge within {} iterations (grad_inf = {gnorm:.3e})",
                        config.optim.max_iter
                    ),
                });
            }
            let mut hess = Mat::<f64>::zeros(dim, dim);
            pen_obj.assemble_scaled_hessian_from_probs(pen_out.probs.as_ref(), &mut hess)?;
            mat_scal_in_place(nf, hess.as_mut())?;
            let vcov_pen = invert_symmetric_matrix(hess.as_ref())?;
            let unpen_obj = MnLogitObj::new(x, y_classes, n_classes, 0.0);
            let ll_val = -nf * unpen_obj.eval_scaled_nll_only(&pen_out.theta)?;
            (
                pen_out.theta,
                pen_out.converged,
                pen_out.iterations,
                vcov_pen,
                ll_val,
            )
        };

        let se_flat = std_errors_from_vcov(vcov.as_ref());
        let (z_flat, p_flat, _) = normal_inference(&theta_final, &se_flat, config.alpha)?;

        let coefficients = Mat::from_fn(km1, p, |c, j| theta_final[c * p + j]);
        let std_errors = Mat::from_fn(km1, p, |c, j| se_flat[c * p + j]);
        let z_values = Mat::from_fn(km1, p, |c, j| z_flat[c * p + j]);
        let p_values = Mat::from_fn(km1, p, |c, j| p_flat[c * p + j]);

        let ll_null: f64 = counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let cf = c as f64;
                cf * (cf / nf).ln()
            })
            .sum();
        let mcfadden_r2 = if ll_null < 0.0 {
            1.0 - ll / ll_null
        } else {
            0.0
        };
        let df = dim as f64;
        let aic = -2.0 * ll + 2.0 * df;
        let bic = -2.0 * ll + nf.ln() * df;

        Ok(MultinomialLogitFit {
            coefficients,
            std_errors,
            z_values,
            p_values,
            vcov,
            n_classes,
            log_likelihood: ll,
            ll_null,
            mcfadden_r2,
            aic,
            bic,
            converged,
            iterations,
        })
    }
}

// ============================================================================
// 3. Ordered Logit & Ordered Probit (Bijector::Ordered Cutpoints)
// ============================================================================

/// Cumulative link function for [`OrderedModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderedLink {
    /// Proportional-odds logistic CDF $F(u) = \operatorname{expit}(u)$.
    #[default]
    Logit,
    /// Ordered probit Gaussian CDF $F(u) = \Phi(u)$.
    Probit,
}

impl OrderedLink {
    #[inline]
    fn cdf(self, u: f64) -> f64 {
        match self {
            Self::Logit => expit(u),
            Self::Probit => norm_cdf(u),
        }
    }

    #[inline]
    fn pdf(self, u: f64) -> f64 {
        match self {
            Self::Logit => {
                let s = expit(u);
                s * (1.0 - s)
            }
            Self::Probit => norm_pdf(u),
        }
    }

    #[inline]
    fn inv_cdf(self, p: f64) -> f64 {
        let pc = p.clamp(1e-6, 1.0 - 1e-6);
        match self {
            Self::Logit => logit(pc),
            Self::Probit => norm_ppf(pc),
        }
    }
}

struct OrderedUnconstrainedObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [usize],
    n_levels: usize,
    link: OrderedLink,
    ridge: f64,
}

impl OrderedUnconstrainedObj<'_> {
    fn eval_from_beta_alpha(
        &self,
        beta: &[f64],
        alpha: &[f64],
    ) -> SoResult<(f64, Vec<f64>, Vec<f64>)> {
        let n = self.x.nrows();
        let km1 = self.n_levels - 1;
        let eta_vec = mat_vec_mul(self.x, beta)?;
        let mut nll = NeumaierSum::new();
        let mut d_eta_vec = Vec::with_capacity(n);
        let mut g_alpha = vec![0.0_f64; km1];

        for (&yi, &eta) in self.y.iter().zip(eta_vec.iter()).take(n) {
            let (f_hi, pdf_hi) = if yi < km1 {
                let u = alpha[yi] - eta;
                (self.link.cdf(u), self.link.pdf(u))
            } else {
                (1.0, 0.0)
            };
            let (f_lo, pdf_lo) = if yi > 0 {
                let l = alpha[yi - 1] - eta;
                (self.link.cdf(l), self.link.pdf(l))
            } else {
                (0.0, 0.0)
            };
            let prob = (f_hi - f_lo).max(1e-300);
            nll.add(-prob.ln());

            d_eta_vec.push((pdf_hi - pdf_lo) / prob);
            if yi < km1 {
                g_alpha[yi] -= pdf_hi / prob;
            }
            if yi > 0 {
                g_alpha[yi - 1] += pdf_lo / prob;
            }
        }
        let mut g_beta = mat_vec_mul(self.x.transpose(), &d_eta_vec)?;

        if self.ridge > 0.0 {
            let nrm = l2_norm(beta);
            nll.add(0.5 * self.ridge * (nrm * nrm));
            axpy(self.ridge, beta, &mut g_beta)?;
        }
        Ok((nll.sum(), g_beta, g_alpha))
    }
}

impl ScalarObjective for OrderedUnconstrainedObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let p = self.x.ncols();
        let beta = &params[..p];
        let z_cut = &params[p..];
        let alpha = Bijector::Ordered.forward(z_cut)?;
        let (nll, _, _) = self.eval_from_beta_alpha(beta, &alpha)?;
        Ok(nll)
    }
}

impl DiffObjective for OrderedUnconstrainedObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let p = self.x.ncols();
        let km1 = self.n_levels - 1;
        let beta = &params[..p];
        let z_cut = &params[p..];
        let alpha = Bijector::Ordered.forward(z_cut)?;
        let (nll, g_beta, g_alpha) = self.eval_from_beta_alpha(beta, &alpha)?;

        grad[..p].copy_from_slice(&g_beta);
        // Chain rule for Ordered bijector: alpha_m = z_0 + sum_{r=1}^m exp(z_r).
        let mut suffix_sum = 0.0_f64;
        for r in (0..km1).rev() {
            suffix_sum += g_alpha[r];
            if r == 0 {
                grad[p] = suffix_sum;
            } else {
                grad[p + r] = z_cut[r].exp() * suffix_sum;
            }
        }
        Ok(nll)
    }
}

/// Direct $(\beta, \alpha)$ negative log-likelihood for observed Fisher Hessian computation.
struct OrderedDirectObj<'a> {
    inner: &'a OrderedUnconstrainedObj<'a>,
}

impl ScalarObjective for OrderedDirectObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let p = self.inner.x.ncols();
        let (nll, _, _) = self
            .inner
            .eval_from_beta_alpha(&params[..p], &params[p..])?;
        Ok(nll)
    }
}

/// Fitted Ordered Logit / Probit proportional-odds model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrderedFit {
    /// Active cumulative link (`Logit` or `Probit`).
    pub link: OrderedLink,
    /// Slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Strictly increasing threshold cutpoints $\hat{\alpha}_0 < \dots < \hat{\alpha}_{K-2}$.
    pub cutpoints: Vec<f64>,
    /// Joint covariance matrix for $(\hat{\beta}, \hat{\alpha})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors for $\hat{\beta}$.
    pub std_errors: Vec<f64>,
    /// Standard errors for $\hat{\alpha}$.
    pub cutpoint_std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\hat{\beta}$.
    pub conf_int: Vec<ConfInt>,
    /// Number of ordered levels $K$.
    pub n_levels: usize,
    /// Maximized log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Whether L-BFGS converged.
    pub converged: bool,
    /// Number of optimization iterations.
    pub iterations: usize,
}

impl OrderedFit {
    /// Predict ordered class probabilities of shape `(x_new.nrows(), n_levels)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "OrderedFit::predict_proba columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let n = x_new.nrows();
        let k = self.n_levels;
        let eta = mat_vec_mul(x_new, &self.coefficients)?;
        let mut out = Mat::<f64>::zeros(n, k);
        for (i, &ei) in eta.iter().enumerate() {
            let mut prev = 0.0_f64;
            for c in 0..(k - 1) {
                let curr = self.link.cdf(self.cutpoints[c] - ei);
                out[(i, c)] = (curr - prev).max(0.0);
                prev = curr;
            }
            out[(i, k - 1)] = (1.0 - prev).max(0.0);
        }
        Ok(out)
    }
}

/// Ordered Logit / Probit proportional-odds MLE using `so_dist::Bijector::Ordered`.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrderedModel;

impl OrderedModel {
    /// Fit an Ordered Logit or Probit model.
    ///
    /// `x` must **not** include a constant intercept column (the monotone cutpoints absorb the intercept).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` includes a constant column, fewer than 2 levels appear, or any level is empty.
    pub fn fit(
        x: MatRef<'_, f64>,
        y_levels: &[usize],
        link: OrderedLink,
        config: &DiscreteConfig,
    ) -> SoResult<OrderedFit> {
        config.validate()?;
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(SoError::InvalidInput(
                "OrderedModel::fit: design matrix must be non-empty".to_owned(),
            ));
        }
        if y_levels.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "OrderedModel::fit y_levels".to_owned(),
                expected: n,
                actual: y_levels.len(),
            });
        }
        validate_finite_mat("x", x)?;
        for j in 0..p {
            let first = x[(0, j)];
            let mut is_const = true;
            for i in 1..n {
                if x[(i, j)] != first {
                    is_const = false;
                    break;
                }
            }
            if is_const {
                return Err(SoError::InvalidInput(
                    "OrderedModel::fit: design matrix must not contain a constant intercept column (absorbed by cutpoints)"
                        .to_owned(),
                ));
            }
        }

        let max_level = y_levels.iter().copied().max().unwrap_or(0);
        let n_levels = max_level + 1;
        if n_levels < 2 {
            return Err(SoError::InvalidInput(
                "OrderedModel::fit requires at least 2 distinct ordered levels".to_owned(),
            ));
        }
        let mut counts = vec![0usize; n_levels];
        for &lv in y_levels {
            counts[lv] += 1;
        }
        for (lv, &cnt) in counts.iter().enumerate() {
            if cnt == 0 {
                return Err(SoError::InvalidInput(format!(
                    "OrderedModel::fit: ordered level {lv} has zero observations"
                )));
            }
        }

        // Standardize predictors (mean-center and unit-SD scale) so cutpoints and slopes
        // are O(1) and collinearity with the implicit intercept is detected directly.
        let nf = n as f64;
        let mut means = vec![0.0_f64; p];
        let mut stds = vec![1.0_f64; p];
        let mut x_std = Mat::<f64>::zeros(n, p);
        for j in 0..p {
            let mut col = Vec::with_capacity(n);
            for i in 0..n {
                col.push(x[(i, j)]);
            }
            let parts = accurate_mean_and_residuals(&col)?;
            let std_j = pop_sd_from_residuals(&parts.residuals);
            if !std_j.is_finite() || std_j == 0.0 {
                return Err(SoError::InvalidInput(
                    "OrderedModel::fit: design matrix must not contain a constant intercept column (absorbed by cutpoints)"
                        .to_owned(),
                ));
            }
            means[j] = parts.mean;
            stds[j] = std_j;
            for (i, &r) in parts.residuals.iter().enumerate() {
                x_std[(i, j)] = r / std_j;
            }
        }
        if config.ridge == 0.0 {
            let (qr_std, _, _, _) = factor_equilibrated_qr_mat(x_std.as_ref(), n)?;
            if qr_std.rank() < p {
                return Err(SoError::SingularMatrix(format!(
                    "OrderedModel::fit: centered design matrix is rank-deficient (rank {} < {p})",
                    qr_std.rank()
                )));
            }
        }

        // Empirical marginal cumulative probabilities give well-conditioned initial cutpoints.
        let km1 = n_levels - 1;
        let mut cum = 0usize;
        let mut alpha_init = Vec::with_capacity(km1);
        for &cnt in counts.iter().take(km1) {
            cum += cnt;
            alpha_init.push(link.inv_cdf((cum as f64) / nf));
        }
        let z_init = Bijector::Ordered.inverse(&alpha_init)?;
        let mut theta0 = vec![0.0_f64; p + km1];
        theta0[p..].copy_from_slice(&z_init);

        let (beta, cutpoints, vcov, converged, iterations) = if config.ridge == 0.0 {
            let std_obj = OrderedUnconstrainedObj {
                x: x_std.as_ref(),
                y: y_levels,
                n_levels,
                link,
                ridge: 0.0,
            };
            let mut res = minimize_lbfgs(&std_obj, &theta0, &config.lbfgs_config())?;
            // A line search can stall when the predicted improvement is below
            // one likelihood ULP. Refine the score in unconstrained coordinates
            // and accept only a verified root within the original budget.
            if !res.converged && res.iterations < config.optim.max_iter {
                let fd = FiniteDiffObjective::new(&std_obj).with_richardson_hessian(true);
                let mut grad = vec![0.0; theta0.len()];
                let value = std_obj.value_and_grad(&res.x, &mut grad)?;
                let hess = fd.hessian(&res.x)?;
                if let Ok(chol) = CholeskySolver::factor(hess.as_ref()) {
                    let step = chol.solve(col_ref_from_slice(&grad))?;
                    let candidate: Vec<_> =
                        res.x.iter().enumerate().map(|(i, x)| x - step[i]).collect();
                    let roundoff = 64.0 * f64::EPSILON * value.abs().max(1.0);
                    if so_linalg::dot(&grad, step.as_slice())? <= roundoff
                        && std_obj.value_and_grad(&candidate, &mut grad)? <= value + roundoff
                        && grad.iter().all(|g| g.abs() <= config.optim.grad_tol)
                    {
                        res.x = candidate;
                        res.converged = true;
                        res.iterations += 1;
                    }
                }
            }
            let beta_std = res.x[..p].to_vec();
            let alpha_std = Bijector::Ordered.forward(&res.x[p..])?;

            let direct_std = OrderedDirectObj { inner: &std_obj };
            let fd = FiniteDiffObjective::new(&direct_std).with_richardson_hessian(true);
            let mut null_direct = vec![0.0_f64; p + km1];
            null_direct[p..].copy_from_slice(&alpha_init);
            let hess_null = fd.hessian(&null_direct)?;

            let mut direct_std_params = Vec::with_capacity(p + km1);
            direct_std_params.extend_from_slice(&beta_std);
            direct_std_params.extend_from_slice(&alpha_std);
            let hess_std = fd.hessian(&direct_std_params)?;

            let max_abs_beta = inf_norm(&beta_std);
            let min_rel = min_relative_fisher_eig(hess_null.as_ref(), hess_std.as_ref());
            if min_rel.is_none_or(|ev| !ev.is_finite() || ev <= 1e-6)
                && (max_abs_beta >= 10.0 || !res.converged)
            {
                return Err(SoError::NumericalInstability(
                    "OrderedModel::fit: complete or quasi-complete separation detected".to_owned(),
                ));
            }
            let vcov_std = invert_symmetric_matrix(hess_std.as_ref()).map_err(|err| {
                if max_abs_beta >= 10.0 || !res.converged {
                    SoError::NumericalInstability(
                        "OrderedModel::fit: complete or quasi-complete separation caused singular Fisher information"
                            .to_owned(),
                    )
                } else {
                    err
                }
            })?;
            if !res.converged {
                return Err(SoError::ConvergenceFailure {
                    algorithm: "OrderedModel".to_owned(),
                    iterations: res.iterations,
                    detail: format!(
                        "failed to converge within {} iterations (grad_norm = {:.3e})",
                        config.optim.max_iter, res.grad_norm
                    ),
                });
            }

            // Map standardized (beta_std, alpha_std) back to original (beta, alpha):
            // beta_j = beta_std_j / std_j, alpha_k = alpha_std_k + sum_j (mean_j / std_j) * beta_std_j.
            let beta: Vec<f64> = beta_std
                .iter()
                .zip(stds.iter())
                .map(|(&b, &s)| b / s)
                .collect();
            let shift = dot(&beta, &means)?;
            let cutpoints: Vec<f64> = alpha_std.iter().map(|&a| a + shift).collect();

            let dim = p + km1;
            let mut j_map = Mat::<f64>::zeros(dim, dim);
            for j in 0..p {
                j_map[(j, j)] = 1.0 / stds[j];
            }
            for k in 0..km1 {
                j_map[(p + k, p + k)] = 1.0;
                for j in 0..p {
                    j_map[(p + k, j)] = means[j] / stds[j];
                }
            }
            let vcov = transform_vcov(j_map.as_ref(), vcov_std.as_ref())?;
            (beta, cutpoints, vcov, res.converged, res.iterations)
        } else {
            let obj = OrderedUnconstrainedObj {
                x,
                y: y_levels,
                n_levels,
                link,
                ridge: config.ridge,
            };
            let res = minimize_lbfgs(&obj, &theta0, &config.lbfgs_config())?;
            if !res.converged {
                return Err(SoError::ConvergenceFailure {
                    algorithm: "OrderedModel".to_owned(),
                    iterations: res.iterations,
                    detail: format!(
                        "failed to converge within {} iterations (grad_norm = {:.3e})",
                        config.optim.max_iter, res.grad_norm
                    ),
                });
            }
            let beta = res.x[..p].to_vec();
            let cutpoints = Bijector::Ordered.forward(&res.x[p..])?;
            let direct_obj = OrderedDirectObj { inner: &obj };
            let fd = FiniteDiffObjective::new(&direct_obj).with_richardson_hessian(true);
            let mut direct_params = Vec::with_capacity(p + km1);
            direct_params.extend_from_slice(&beta);
            direct_params.extend_from_slice(&cutpoints);
            let hess = fd.hessian(&direct_params)?;
            let vcov = invert_symmetric_matrix(hess.as_ref())?;
            (beta, cutpoints, vcov, res.converged, res.iterations)
        };

        let all_se = std_errors_from_vcov(vcov.as_ref());
        let std_errors = all_se[..p].to_vec();
        let cutpoint_std_errors = all_se[p..].to_vec();
        let (z_values, p_values, conf_int) = normal_inference(&beta, &std_errors, config.alpha)?;

        let unpen_obj = OrderedUnconstrainedObj {
            x,
            y: y_levels,
            n_levels,
            link,
            ridge: 0.0,
        };
        let (nll, _, _) = unpen_obj.eval_from_beta_alpha(&beta, &cutpoints)?;
        let ll = -nll;
        let n_params = (p + km1) as f64;
        let aic = -2.0 * ll + 2.0 * n_params;
        let bic = -2.0 * ll + nf.ln() * n_params;

        Ok(OrderedFit {
            link,
            coefficients: beta,
            cutpoints,
            vcov,
            std_errors,
            cutpoint_std_errors,
            z_values,
            p_values,
            conf_int,
            n_levels,
            log_likelihood: ll,
            aic,
            bic,
            converged,
            iterations,
        })
    }
}

// ============================================================================
// 4. NB2 Negative Binomial Joint MLE of (beta, alpha)
// ============================================================================

const NB2_PHI_MIN: f64 = -28.0;
const NB2_PHI_MAX: f64 = 12.0;

/// Horner evaluation of `f_1(u) = (ln(1 + u) - u / (1 + u)) / u^2` for `0 <= u < 1e-3`.
#[inline]
pub(crate) fn nb2_f1_small(u: f64) -> f64 {
    0.5 + u
        * (-2.0 / 3.0
            + u * (0.75
                + u * (-0.8 + u * (5.0 / 6.0 + u * (-6.0 / 7.0 + u * (0.875 + u * (-8.0 / 9.0)))))))
}

/// Horner evaluation of `f_0(u) = (u - ln(1 + u)) / u^2` for `0 <= u < 1e-3`.
#[inline]
pub(crate) fn nb2_f0_small(u: f64) -> f64 {
    0.5 + u
        * (-1.0 / 3.0
            + u * (0.25
                + u * (-0.2 + u * (1.0 / 6.0 + u * (-1.0 / 7.0 + u * (0.125 + u * (-1.0 / 9.0)))))))
}

/// Per-iterate precomputed scalar dispersion terms for cancellation-free NB2 evaluation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Nb2DispCache {
    pub(crate) alpha: f64,
    pub(crate) r: f64,
    pub(crate) lgamma_r: f64,
    pub(crate) ln_r: f64,
    pub(crate) digamma_r: f64,
    pub(crate) trigamma_r: f64,
}

impl Nb2DispCache {
    /// Precompute scalar gamma/digamma/trigamma dispersion terms at overdispersion `alpha > 0`.
    #[inline]
    #[must_use]
    pub(crate) fn new(alpha: f64, need_grad: bool, need_hess: bool) -> Self {
        let r = 1.0 / alpha;
        Self {
            alpha,
            r,
            lgamma_r: lgamma(r),
            ln_r: r.ln(),
            digamma_r: if need_grad { digamma(r) } else { 0.0 },
            trigamma_r: if need_hess { trigamma(r) } else { 0.0 },
        }
    }
}

/// Cancellation-free evaluation of `A(y, alpha) = lgamma(y + r) - lgamma(r) - y * ln(r)`
/// together with `dA/d(phi)` and `d^2A/d(phi)^2` where `phi = ln(alpha)`.
#[inline]
pub(crate) fn nb2_a_terms(
    y: f64,
    cache: &Nb2DispCache,
    need_grad: bool,
    need_hess: bool,
) -> (f64, f64, f64) {
    if y == 0.0 || y == 1.0 {
        return (0.0, 0.0, 0.0);
    }
    let alpha = cache.alpha;
    let is_int = y.fract() == 0.0;
    if is_int && y <= 16.0 {
        let y_int = y as usize;
        let mut a = 0.0_f64;
        let mut da = 0.0_f64;
        let mut d2a = 0.0_f64;
        for k in 1..y_int {
            let ak = alpha * (k as f64);
            a += ak.ln_1p();
            if need_grad {
                let inv = 1.0 / (1.0 + ak);
                let t = ak * inv;
                da += t;
                if need_hess {
                    d2a += t * inv;
                }
            }
        }
        return (a, da, d2a);
    }
    if alpha * y.max(1.0) < 1.2e-2 {
        let p = alpha * y * (y - 1.0);
        let w = alpha * (2.0 * y - 1.0);
        let z = alpha * p;
        let a2 = alpha * alpha;
        let t1 = 0.5 * p;
        let t2 = -(1.0 / 12.0) * p * w;
        let t3 = (1.0 / 12.0) * p * z;
        let t4 = -(1.0 / 120.0) * p * w * (3.0 * z - a2);
        let t5 = (1.0 / 60.0) * p * z * (2.0 * z - a2);
        let t6 = -(1.0 / 252.0) * p * w * (3.0 * z * z - 3.0 * z * a2 + a2 * a2);
        let a = t1 + t2 + t3 + t4 + t5 + t6;
        let da = if need_grad {
            t1 + 2.0 * t2 + 3.0 * t3 + 4.0 * t4 + 5.0 * t5 + 6.0 * t6
        } else {
            0.0
        };
        let d2a = if need_hess {
            t1 + 4.0 * t2 + 9.0 * t3 + 16.0 * t4 + 25.0 * t5 + 36.0 * t6
        } else {
            0.0
        };
        return (a, da, d2a);
    }
    if is_int && y <= 256.0 && alpha * y < 0.1 {
        let y_int = y as usize;
        let mut a = 0.0_f64;
        let mut da = 0.0_f64;
        let mut d2a = 0.0_f64;
        for k in 1..y_int {
            let ak = alpha * (k as f64);
            a += ak.ln_1p();
            if need_grad {
                let inv = 1.0 / (1.0 + ak);
                let t = ak * inv;
                da += t;
                if need_hess {
                    d2a += t * inv;
                }
            }
        }
        return (a, da, d2a);
    }
    let r = cache.r;
    let yr = y + r;
    let a = lgamma(yr) - cache.lgamma_r - y * cache.ln_r;
    if !need_grad {
        return (a, 0.0, 0.0);
    }
    let psi_diff = digamma(yr) - cache.digamma_r;
    let da = y - r * psi_diff;
    let d2a = if need_hess {
        r * psi_diff + (r * r) * (trigamma(yr) - cache.trigamma_r)
    } else {
        0.0
    };
    (a, da, d2a)
}

struct NegBinWorkspace {
    eta: Vec<f64>,
    g_eta: Vec<f64>,
    w_bb: Vec<f64>,
    c_bp: Vec<f64>,
    h_bb: Mat<f64>,
    h_bp: Vec<f64>,
    prod_ws: ProductWorkspace,
}

struct NegBinObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    sum_lgamma_y1: f64,
    ws: RefCell<NegBinWorkspace>,
}

impl<'a> NegBinObj<'a> {
    fn new(x: MatRef<'a, f64>, y: &'a [f64]) -> Self {
        let n = x.nrows();
        let p = x.ncols();
        let mut lgy_acc = NeumaierSum::new();
        for &yi in y.iter().take(n) {
            lgy_acc.add(lgamma(yi + 1.0));
        }
        Self {
            x,
            y,
            sum_lgamma_y1: lgy_acc.sum(),
            ws: RefCell::new(NegBinWorkspace {
                eta: vec![0.0_f64; n],
                g_eta: vec![0.0_f64; n],
                w_bb: vec![0.0_f64; n],
                c_bp: vec![0.0_f64; n],
                h_bb: Mat::<f64>::zeros(p, p),
                h_bp: vec![0.0_f64; p],
                prod_ws: ProductWorkspace::default(),
            }),
        }
    }

    fn eval_scaled_val_only(&self, params: &[f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let inv_n = 1.0 / (n as f64);
        let beta = &params[..p];
        let phi = params[p].clamp(-40.0, 20.0);
        let alpha = phi.exp();
        let cache = Nb2DispCache::new(alpha, false, false);
        let r = cache.r;

        let mut ws_guard = self.ws.borrow_mut();
        let eta = &mut ws_guard.eta;
        mat_vec_mul_into(self.x, beta, eta)?;

        let mut nll_acc = NeumaierSum::new();
        for i in 0..n {
            let yi = self.y[i];
            let raw_eta = eta[i];
            if !raw_eta.is_finite() {
                return Err(SoError::NumericalInstability(
                    "NegBinModel: non-finite linear predictor".to_owned(),
                ));
            }
            let eta_c = raw_eta.clamp(-30.0, 30.0);
            let mu = eta_c.exp();
            let u = alpha * mu;
            let (a_val, _, _) = nb2_a_terms(yi, &cache, false, false);
            let b_val = -(yi + r) * u.ln_1p();
            nll_acc.add(-(yi * eta_c + a_val + b_val));
        }
        Ok((nll_acc.sum() + self.sum_lgamma_y1) * inv_n)
    }

    fn eval_scaled_val_grad_hess(
        &self,
        params: &[f64],
        grad: &mut [f64],
        hess: Option<&mut Mat<f64>>,
    ) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let inv_n = 1.0 / (n as f64);
        let beta = &params[..p];
        let phi = params[p].clamp(-40.0, 20.0);
        let alpha = phi.exp();
        let need_hess = hess.is_some();
        let cache = Nb2DispCache::new(alpha, true, need_hess);
        let r = cache.r;

        let mut ws_guard = self.ws.borrow_mut();
        let NegBinWorkspace {
            eta,
            g_eta,
            w_bb,
            c_bp,
            h_bb,
            h_bp,
            prod_ws,
        } = &mut *ws_guard;
        mat_vec_mul_into(self.x, beta, eta)?;

        let mut nll_acc = NeumaierSum::new();
        let mut g_phi_acc = NeumaierSum::new();
        let mut h_pp_acc = NeumaierSum::new();

        for i in 0..n {
            let yi = self.y[i];
            let raw_eta = eta[i];
            if !raw_eta.is_finite() {
                return Err(SoError::NumericalInstability(
                    "NegBinModel: non-finite linear predictor".to_owned(),
                ));
            }
            let clamped = raw_eta <= -30.0 || raw_eta >= 30.0;
            let eta_c = raw_eta.clamp(-30.0, 30.0);
            let mu = eta_c.exp();
            let u = alpha * mu;
            let ln1p_u = u.ln_1p();
            let inv_1pu = 1.0 / (1.0 + u);

            let (a_val, da_dphi, d2a_dphi2) = nb2_a_terms(yi, &cache, true, need_hess);
            let b_val = -(yi + r) * ln1p_u;
            nll_acc.add(-(yi * eta_c + a_val + b_val));

            let f1_term = if u < 1e-3 {
                (u * mu) * nb2_f1_small(u)
            } else {
                r * (ln1p_u - u * inv_1pu)
            };
            let db_dphi = f1_term - yi * u * inv_1pu;
            g_phi_acc.add(-(da_dphi + db_dphi));

            if clamped {
                g_eta[i] = 0.0;
                if need_hess {
                    w_bb[i] = 0.0;
                    c_bp[i] = 0.0;
                }
            } else {
                g_eta[i] = (mu - yi) * inv_1pu;
                if need_hess {
                    let inv_sq = inv_1pu * inv_1pu;
                    w_bb[i] = mu * (1.0 + alpha * yi) * inv_sq * inv_n;
                    c_bp[i] = (yi - mu) * u * inv_sq;
                }
            }

            if need_hess {
                let d2b_dphi2 = -f1_term + (mu - yi) * u * (inv_1pu * inv_1pu);
                h_pp_acc.add(-(d2a_dphi2 + d2b_dphi2));
            }
        }

        mat_vec_update(0.0, &mut grad[..p], inv_n, self.x.transpose(), g_eta)?;
        grad[p] = g_phi_acc.sum() * inv_n;

        if let Some(h_mat) = hess {
            prod_ws.weighted_into(h_bb, self.x, w_bb)?;
            mat_vec_update(0.0, h_bp, inv_n, self.x.transpose(), c_bp)?;
            for col in 0..p {
                for row in 0..p {
                    h_mat[(row, col)] = h_bb[(row, col)];
                }
                h_mat[(p, col)] = h_bp[col];
                h_mat[(col, p)] = h_bp[col];
            }
            h_mat[(p, p)] = h_pp_acc.sum() * inv_n;
            symmetrize(h_mat)?;
        }

        Ok((nll_acc.sum() + self.sum_lgamma_y1) * inv_n)
    }

    /// Exact cancellation-free log-likelihood excess `ll_NB2(beta, alpha) - ll_Pois(beta)`.
    fn delta_ll_over_pois(&self, params: &[f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let beta = &params[..p];
        let phi = params[p].clamp(-40.0, 20.0);
        let alpha = phi.exp();
        let cache = Nb2DispCache::new(alpha, false, false);
        let r = cache.r;

        let mut ws_guard = self.ws.borrow_mut();
        let eta = &mut ws_guard.eta;
        mat_vec_mul_into(self.x, beta, eta)?;

        let mut acc = NeumaierSum::new();
        for i in 0..n {
            let yi = self.y[i];
            let eta_c = eta[i].clamp(-30.0, 30.0);
            let mu = eta_c.exp();
            let u = alpha * mu;
            let ln1p_u = u.ln_1p();
            let (a_val, _, _) = nb2_a_terms(yi, &cache, false, false);
            let b_plus_mu = if u < 1e-3 {
                -yi * ln1p_u + (u * mu) * nb2_f0_small(u)
            } else {
                -(yi + r) * ln1p_u + mu
            };
            acc.add(a_val + b_plus_mu);
        }
        Ok(acc.sum())
    }
}

impl ScalarObjective for NegBinObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        self.eval_scaled_val_only(params)
    }
}

impl DiffObjective for NegBinObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.eval_scaled_val_grad_hess(params, grad, None)
    }
}

/// Projected infinity-norm gradient for box-constrained NB2 (`phi in [NB2_PHI_MIN, NB2_PHI_MAX]`).
#[inline]
fn nb2_projected_grad_norm(params: &[f64], grad: &[f64], p: usize) -> f64 {
    let g_beta = inf_norm(&grad[..p]);
    let g_phi = if (params[p] <= NB2_PHI_MIN + 1e-12 && grad[p] >= 0.0)
        || (params[p] >= NB2_PHI_MAX - 1e-12 && grad[p] <= 0.0)
    {
        0.0
    } else {
        grad[p].abs()
    };
    g_beta.max(g_phi)
}

/// Check NB2 stationarity while guarding against premature stopping when `g_phi = alpha * dL/d(alpha)`
/// shrinks toward zero solely because `alpha -> 0` on equidispersed/underdispersed data.
#[inline]
fn nb2_is_stationary(params: &[f64], grad: &[f64], p: usize, tol_scaled: f64) -> bool {
    if inf_norm(&grad[..p]) > tol_scaled {
        return false;
    }
    let phi = params[p];
    let gp = grad[p];
    let boundary_active =
        (phi <= NB2_PHI_MIN + 1e-12 && gp >= 0.0) || (phi >= NB2_PHI_MAX - 1e-12 && gp <= 0.0);
    if boundary_active {
        return true;
    }
    if gp.abs() > tol_scaled {
        return false;
    }
    if phi < -5.0 && gp > 0.0 {
        let g_alpha = gp / phi.exp();
        return g_alpha <= tol_scaled * 1e2;
    }
    true
}

/// Solve $1/N$-scaled NB2 MLE via projected damped exact Newton–Raphson with L-BFGS-B fallback.
fn solve_negbin_objective(
    obj: &NegBinObj<'_>,
    x0: &[f64],
    config: &DiscreteConfig,
) -> SoResult<NewtonOut> {
    let n = obj.x.nrows();
    let p = obj.x.ncols();
    let dim = p + 1;
    let tol_scaled = config
        .optim
        .grad_tol
        .min((config.optim.grad_tol / (n as f64)).max(1e-12));

    let mut params = x0.to_vec();
    params[p] = params[p].clamp(NB2_PHI_MIN, NB2_PHI_MAX);
    let mut cand = vec![0.0_f64; dim];
    let mut step_vec = vec![0.0_f64; dim];
    let mut grad = vec![0.0_f64; dim];
    let mut g_try = vec![0.0_f64; dim];
    let mut hess = Mat::<f64>::zeros(dim, dim);
    let mut hess_try = Mat::<f64>::zeros(dim, dim);
    let mut h_try = Mat::<f64>::zeros(dim, dim);
    let mut h_bb = Mat::<f64>::zeros(p, p);
    let mut h_bb_try = Mat::<f64>::zeros(p, p);

    let mut f = if dim <= 250 {
        obj.eval_scaled_val_grad_hess(&params, &mut grad, Some(&mut hess))?
    } else {
        obj.eval_scaled_val_grad_hess(&params, &mut grad, None)?
    };
    let mut converged = false;
    let mut iters = 0usize;

    if dim <= 250 {
        for iter in 0..config.optim.max_iter {
            if nb2_is_stationary(&params, &grad, p, tol_scaled) {
                converged = true;
                iters = iter;
                break;
            }
            iters = iter + 1;

            let phi_boundary_active = (params[p] <= NB2_PHI_MIN + 1e-12 && grad[p] >= 0.0)
                || (params[p] >= NB2_PHI_MAX - 1e-12 && grad[p] <= 0.0);

            let step_res = if phi_boundary_active {
                for c in 0..p {
                    for r in 0..p {
                        h_bb[(r, c)] = hess[(r, c)];
                    }
                }
                solve_spd_newton_step(h_bb.as_ref(), &grad[..p], &mut h_bb_try, false)?.map(
                    |(mut d, gd, u)| {
                        d.push(0.0);
                        (d, gd, u)
                    },
                )
            } else {
                solve_spd_newton_step(hess.as_ref(), &grad, &mut h_try, true)?
            };

            let Some((mut dir, _, mut undamped)) = step_res else {
                break;
            };

            // Prevent off-diagonal coupling from pushing into an already-hit phi bound
            // when grad[p] points inward.
            if !phi_boundary_active
                && ((params[p] <= NB2_PHI_MIN + 1e-12 && dir[p] < 0.0)
                    || (params[p] >= NB2_PHI_MAX - 1e-12 && dir[p] > 0.0))
            {
                for c in 0..p {
                    for r in 0..p {
                        h_bb[(r, c)] = hess[(r, c)];
                    }
                }
                if let Some((d_beta, _, _)) =
                    solve_spd_newton_step(h_bb.as_ref(), &grad[..p], &mut h_bb_try, false)?
                {
                    dir[..p].copy_from_slice(&d_beta);
                } else {
                    dir[..p].fill(0.0);
                }
                let h_pp_scale = hess[(p, p)].abs().max(1.0);
                dir[p] = -grad[p] / h_pp_scale;
                undamped = false;
            }

            // Safeguard extreme early jumps so exp(eta) / exp(phi) remain well-behaved.
            let max_d_beta = inf_norm(&dir[..p]);
            let d_phi_abs = dir[p].abs();
            let mut step_scale = 1.0_f64;
            if max_d_beta > 12.0 {
                step_scale = step_scale.min(12.0 / max_d_beta);
            }
            if d_phi_abs > 8.0 {
                step_scale = step_scale.min(8.0 / d_phi_abs);
            }
            if step_scale < 1.0 {
                for d in &mut dir {
                    *d *= step_scale;
                }
                undamped = false;
            }

            let pg_norm = nb2_projected_grad_norm(&params, &grad, p);
            let theta_inf = inf_norm(&params).max(1.0);
            let full_step_inf = inf_norm(&dir);
            if undamped
                && full_step_inf <= config.optim.x_tol.max(1e-14) * theta_inf
                && pg_norm <= config.optim.grad_tol
                && (params[p] >= -5.0 || grad[p] <= 0.0 || phi_boundary_active)
            {
                converged = true;
                break;
            }

            let eps_f = 64.0 * f64::EPSILON * f.abs().max(1.0);
            let mut alpha = 1.0_f64;
            let mut accepted = false;

            for j in 0..p {
                cand[j] = params[j] + dir[j];
                step_vec[j] = cand[j] - params[j];
            }
            cand[p] = (params[p] + dir[p]).clamp(NB2_PHI_MIN, NB2_PHI_MAX);
            step_vec[p] = cand[p] - params[p];
            let g_dot_s_full = dot(&grad, &step_vec)?;

            if g_dot_s_full.is_finite()
                && g_dot_s_full < 0.0
                && let Ok(f_try) =
                    obj.eval_scaled_val_grad_hess(&cand, &mut g_try, Some(&mut hess_try))
            {
                let pg_try = nb2_projected_grad_norm(&cand, &g_try, p);
                if f_try.is_finite()
                    && pg_try.is_finite()
                    && f_try <= f + 1e-4 * g_dot_s_full + eps_f
                    && (f_try < f || (undamped && pg_try < pg_norm))
                {
                    std::mem::swap(&mut params, &mut cand);
                    std::mem::swap(&mut grad, &mut g_try);
                    std::mem::swap(&mut hess, &mut hess_try);
                    f = f_try;
                    accepted = true;
                }
            }

            if !accepted {
                alpha = 0.5;
                for _ in 0..30 {
                    for j in 0..p {
                        cand[j] = params[j] + alpha * dir[j];
                        step_vec[j] = cand[j] - params[j];
                    }
                    cand[p] = (params[p] + alpha * dir[p]).clamp(NB2_PHI_MIN, NB2_PHI_MAX);
                    step_vec[p] = cand[p] - params[p];
                    let g_dot_s = dot(&grad, &step_vec)?;
                    if g_dot_s.is_finite()
                        && g_dot_s < 0.0
                        && let Ok(f_try) = obj.eval_scaled_val_only(&cand)
                        && f_try.is_finite()
                        && f_try <= f + 1e-4 * g_dot_s + eps_f
                        && (f_try < f || (g_dot_s.abs() <= eps_f && f_try <= f))
                    {
                        let f_prev = f;
                        let f_new =
                            obj.eval_scaled_val_grad_hess(&cand, &mut g_try, Some(&mut hess_try))?;
                        let pg_try = nb2_projected_grad_norm(&cand, &g_try, p);
                        if f_new < f_prev || pg_try < pg_norm {
                            std::mem::swap(&mut params, &mut cand);
                            std::mem::swap(&mut grad, &mut g_try);
                            std::mem::swap(&mut hess, &mut hess_try);
                            f = f_new;
                            accepted = true;
                        }
                        break;
                    }
                    alpha *= 0.5;
                }
            }
            if !accepted {
                break;
            }

            let step_inf = inf_norm(&step_vec);
            let pg_new = nb2_projected_grad_norm(&params, &grad, p);
            let theta_inf_new = inf_norm(&params).max(1.0);
            let phi_bnd_new = (params[p] <= NB2_PHI_MIN + 1e-12 && grad[p] >= 0.0)
                || (params[p] >= NB2_PHI_MAX - 1e-12 && grad[p] <= 0.0);
            if nb2_is_stationary(&params, &grad, p, tol_scaled)
                || (undamped
                    && alpha == 1.0
                    && step_inf <= config.optim.x_tol.max(1e-14) * theta_inf_new
                    && pg_new <= config.optim.grad_tol
                    && (params[p] >= -5.0 || grad[p] <= 0.0 || phi_bnd_new))
            {
                converged = true;
                break;
            }
        }
    }

    if converged || iters >= config.optim.max_iter {
        let gnorm = nb2_projected_grad_norm(&params, &grad, p);
        return Ok(NewtonOut {
            x: params,
            f_scaled: f,
            hess_scaled: (dim <= 250).then_some(hess),
            converged,
            iterations: iters,
            grad_norm: (n as f64) * gnorm,
        });
    }

    // Safety fallback via box-constrained L-BFGS-B on the 1/N-scaled objective.
    let mut bound_pairs = vec![(None, None); p];
    bound_pairs.push((Some(NB2_PHI_MIN), Some(NB2_PHI_MAX)));
    let bounds = Bounds::new(bound_pairs)?;
    let mut fallback_optim = config.optim.clone();
    fallback_optim.grad_tol = tol_scaled;
    fallback_optim.max_iter = config.optim.max_iter.saturating_sub(iters).max(1);
    let lbfgs_cfg = LbfgsConfig {
        optim: fallback_optim,
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs_b(obj, &params, &bounds, &lbfgs_cfg)?;
    Ok(NewtonOut {
        x: res.x,
        f_scaled: res.value,
        hess_scaled: None,
        converged: res.converged,
        iterations: iters + res.iterations,
        grad_norm: (n as f64) * res.grad_norm,
    })
}

/// Fitted NB2 Negative Binomial joint MLE of $(\beta, \alpha)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NegBinFit {
    /// Regression coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Estimated overdispersion parameter $\hat{\alpha} > 0$ ($\operatorname{Var}(Y) = \mu + \alpha \mu^2$).
    pub alpha: f64,
    /// Joint observed Fisher covariance for $(\hat{\beta}, \hat{\alpha})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors for $\hat{\beta}$.
    pub std_errors: Vec<f64>,
    /// Standard error for $\hat{\alpha}$.
    pub alpha_std_error: f64,
    /// Asymptotic $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\hat{\beta}$.
    pub conf_int: Vec<ConfInt>,
    /// Maximized NB2 log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Whether optimizer converged cleanly.
    pub converged: bool,
    /// Number of optimization iterations.
    pub iterations: usize,
}

impl NegBinFit {
    /// Predict expected count $\hat{\mu}_{\text{new}} = \exp(X_{\text{new}} \hat{\beta})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_mean(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "NegBinFit::predict_mean columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        Ok(mat_vec_mul(x_new, &self.coefficients)?
            .into_iter()
            .map(|e| e.clamp(-30.0, 30.0).exp())
            .collect())
    }
}

/// Joint NB2 Negative Binomial MLE estimator via exact analytic damped Newton–Raphson with
/// box-constrained L-BFGS-B fallback (`minimize_lbfgs_b`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NegBinModel;

impl NegBinModel {
    /// Jointly estimate $(\beta, \alpha)$ via NB2 MLE.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if counts are negative or inputs are invalid.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], config: &DiscreteConfig) -> SoResult<NegBinFit> {
        config.validate()?;
        let (n, p) = validate_xy("NegBinModel::fit", x, y)?;
        GlmFamily::Poisson.validate_response(y)?;
        let (qr_x, _, _, _) = factor_equilibrated_qr_mat(x, n)?;
        if qr_x.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "NegBinModel::fit: design matrix is rank-deficient (rank {} < {p})",
                qr_x.rank()
            )));
        }

        // Standardize predictors so Newton/L-BFGS-B and observed Hessian are scale-invariant.
        let (x_std, j1, _) = standardize_design(x)?;

        // Warm-start beta from Poisson GLM and alpha from method of moments.
        let pois = GlmModel::fit(x_std.as_ref(), y, &GlmConfig::new(GlmFamily::Poisson), None)?;
        let mut mom_num = 0.0_f64;
        let mut mom_den = 0.0_f64;
        for (&yi, &mi) in y.iter().zip(pois.mu.iter()) {
            let diff = yi - mi;
            mom_num += diff * diff - mi;
            mom_den += mi * mi;
        }
        let alpha0 = if mom_den > 0.0 {
            (mom_num / mom_den).clamp(0.05, 50.0)
        } else {
            0.5
        };

        let mut x0 = Vec::with_capacity(p + 1);
        x0.extend_from_slice(&pois.coefficients);
        x0.push(alpha0.ln());

        let obj = NegBinObj::new(x_std.as_ref(), y);
        let out = solve_negbin_objective(&obj, &x0, config)?;
        let phi_hat = out.x[p];
        if phi_hat <= -25.0 || (out.converged && obj.delta_ll_over_pois(&out.x)? <= 0.0) {
            return Err(SoError::NumericalInstability(
                "NegBinModel::fit: NB2 overdispersion collapsed to Poisson boundary (alpha -> 0)"
                    .to_owned(),
            ));
        }
        if !out.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "NegBinModel".to_owned(),
                iterations: out.iterations,
                detail: format!(
                    "failed to converge within {} iterations (grad_norm = {:.3e})",
                    config.optim.max_iter, out.grad_norm
                ),
            });
        }
        let beta_std = &out.x[..p];
        let alpha = phi_hat.exp();

        let nf = n as f64;
        let mut hess_std = match out.hess_scaled {
            Some(h) => h,
            None => {
                let mut h = Mat::<f64>::zeros(p + 1, p + 1);
                let mut g_end = vec![0.0_f64; p + 1];
                let _ = obj.eval_scaled_val_grad_hess(&out.x, &mut g_end, Some(&mut h))?;
                h
            }
        };
        mat_scal_in_place(nf, hess_std.as_mut())?;
        let vcov_std = invert_symmetric_matrix(hess_std.as_ref())?;

        let beta = mat_vec_mul(j1.as_ref(), beta_std)?;
        let mut j_full = Mat::<f64>::zeros(p + 1, p + 1);
        for a in 0..p {
            for b in 0..p {
                j_full[(a, b)] = j1[(a, b)];
            }
        }
        j_full[(p, p)] = alpha;
        let vcov = transform_vcov(j_full.as_ref(), vcov_std.as_ref())?;
        let all_se = std_errors_from_vcov(vcov.as_ref());
        let std_errors = all_se[..p].to_vec();
        let alpha_std_error = all_se[p];
        let (z_values, p_values, conf_int) = normal_inference(&beta, &std_errors, config.alpha)?;

        let ll = -nf * out.f_scaled;
        let n_params = (p + 1) as f64;
        let aic = -2.0 * ll + 2.0 * n_params;
        let bic = -2.0 * ll + nf.ln() * n_params;

        Ok(NegBinFit {
            coefficients: beta,
            alpha,
            vcov,
            std_errors,
            alpha_std_error,
            z_values,
            p_values,
            conf_int,
            log_likelihood: ll,
            aic,
            bic,
            converged: out.converged,
            iterations: out.iterations,
        })
    }
}

// ============================================================================
// 5. Zero-Inflated Count Models (ZIP & ZINB) + Vuong Test
// ============================================================================

/// Count component distribution for [`ZeroInflatedModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZeroInflatedKind {
    /// Zero-Inflated Poisson (`ZIP`).
    #[default]
    Zip,
    /// Zero-Inflated Negative Binomial (`ZINB`, NB2 parameterization).
    Zinb,
}

struct ZipWorkspace {
    eta_c: Vec<f64>,
    eta_z: Vec<f64>,
    g_c: Vec<f64>,
    g_z: Vec<f64>,
    w_cc: Vec<f64>,
    w_zz: Vec<f64>,
    w_cz: Vec<f64>,
    h_cc: Mat<f64>,
    h_zz: Mat<f64>,
    h_cz: Mat<f64>,
    wx_z: Mat<f64>,
    prod_ws: ProductWorkspace,
}

/// $1/N$-scaled Zero-Inflated Poisson objective with exact analytic gradient and block Hessian.
struct ZipObj<'a> {
    x_count: MatRef<'a, f64>,
    x_inflate: MatRef<'a, f64>,
    y: &'a [f64],
    lgamma_y1: &'a [f64],
    ridge: f64,
    ws: RefCell<ZipWorkspace>,
}

impl<'a> ZipObj<'a> {
    fn new(
        x_count: MatRef<'a, f64>,
        x_inflate: MatRef<'a, f64>,
        y: &'a [f64],
        lgamma_y1: &'a [f64],
        ridge: f64,
    ) -> Self {
        let n = x_count.nrows();
        let pc = x_count.ncols();
        let pz = x_inflate.ncols();
        Self {
            x_count,
            x_inflate,
            y,
            lgamma_y1,
            ridge,
            ws: RefCell::new(ZipWorkspace {
                eta_c: vec![0.0_f64; n],
                eta_z: vec![0.0_f64; n],
                g_c: vec![0.0_f64; n],
                g_z: vec![0.0_f64; n],
                w_cc: vec![0.0_f64; n],
                w_zz: vec![0.0_f64; n],
                w_cz: vec![0.0_f64; n],
                h_cc: Mat::<f64>::zeros(pc, pc),
                h_zz: Mat::<f64>::zeros(pz, pz),
                h_cz: Mat::<f64>::zeros(pc, pz),
                wx_z: Mat::<f64>::zeros(n, pz),
                prod_ws: ProductWorkspace::default(),
            }),
        }
    }

    fn obs_log_likelihoods(&self, params: &[f64]) -> SoResult<Vec<f64>> {
        let n = self.x_count.nrows();
        let pc = self.x_count.ncols();
        let pz = self.x_inflate.ncols();
        let beta = &params[..pc];
        let gamma = &params[pc..pc + pz];
        let mut ws_guard = self.ws.borrow_mut();
        let ZipWorkspace { eta_c, eta_z, .. } = &mut *ws_guard;
        mat_vec_mul_into(self.x_count, beta, eta_c)?;
        mat_vec_mul_into(self.x_inflate, gamma, eta_z)?;

        let mut lls = Vec::with_capacity(n);
        for i in 0..n {
            let yi = self.y[i];
            let ec = eta_c[i].clamp(-25.0, 25.0);
            let ez = eta_z[i];
            let mu = ec.exp();
            let ln_1m_pi = -softplus(ez);
            let ll_i = if yi == 0.0 {
                logaddexp(-softplus(-ez), ln_1m_pi - mu)
            } else {
                ln_1m_pi + yi * ec - mu - self.lgamma_y1[i]
            };
            lls.push(ll_i);
        }
        Ok(lls)
    }

    fn eval_scaled_val_only(&self, params: &[f64]) -> SoResult<f64> {
        let n = self.x_count.nrows();
        let pc = self.x_count.ncols();
        let pz = self.x_inflate.ncols();
        let inv_n = 1.0 / (n as f64);
        let beta = &params[..pc];
        let gamma = &params[pc..pc + pz];
        let mut ws_guard = self.ws.borrow_mut();
        let ZipWorkspace { eta_c, eta_z, .. } = &mut *ws_guard;
        mat_vec_mul_into(self.x_count, beta, eta_c)?;
        mat_vec_mul_into(self.x_inflate, gamma, eta_z)?;

        let mut nll_acc = NeumaierSum::new();
        for i in 0..n {
            let yi = self.y[i];
            let raw_ec = eta_c[i];
            let ez = eta_z[i];
            if !raw_ec.is_finite() || !ez.is_finite() {
                return Err(SoError::NumericalInstability(
                    "ZeroInflatedModel: non-finite linear predictor".to_owned(),
                ));
            }
            let ec = raw_ec.clamp(-25.0, 25.0);
            let mu = ec.exp();
            let ln_1m_pi = -softplus(ez);
            let ll_i = if yi == 0.0 {
                logaddexp(-softplus(-ez), ln_1m_pi - mu)
            } else {
                ln_1m_pi + yi * ec - mu - self.lgamma_y1[i]
            };
            nll_acc.add(-ll_i);
        }

        let mut val = nll_acc.sum() * inv_n;
        if self.ridge > 0.0 {
            let nrm = l2_norm(params);
            val += 0.5 * (self.ridge * inv_n) * (nrm * nrm);
        }
        Ok(val)
    }

    fn eval_scaled_val_grad_hess(
        &self,
        params: &[f64],
        grad: &mut [f64],
        hess: Option<&mut Mat<f64>>,
    ) -> SoResult<f64> {
        let n = self.x_count.nrows();
        let pc = self.x_count.ncols();
        let pz = self.x_inflate.ncols();
        let inv_n = 1.0 / (n as f64);
        let beta = &params[..pc];
        let gamma = &params[pc..pc + pz];
        let need_hess = hess.is_some();

        let mut ws_guard = self.ws.borrow_mut();
        let ZipWorkspace {
            eta_c,
            eta_z,
            g_c,
            g_z,
            w_cc,
            w_zz,
            w_cz,
            h_cc,
            h_zz,
            h_cz,
            wx_z,
            prod_ws,
        } = &mut *ws_guard;
        mat_vec_mul_into(self.x_count, beta, eta_c)?;
        mat_vec_mul_into(self.x_inflate, gamma, eta_z)?;

        let mut nll_acc = NeumaierSum::new();
        for i in 0..n {
            let yi = self.y[i];
            let raw_ec = eta_c[i];
            let ez = eta_z[i];
            if !raw_ec.is_finite() || !ez.is_finite() {
                return Err(SoError::NumericalInstability(
                    "ZeroInflatedModel: non-finite linear predictor".to_owned(),
                ));
            }
            let ec_clamped = raw_ec <= -25.0 || raw_ec >= 25.0;
            let ec = raw_ec.clamp(-25.0, 25.0);
            let mu = ec.exp();
            let pi = expit(ez);
            let one_minus_pi = expit(-ez);
            let ln_1m_pi = -softplus(ez);

            if yi == 0.0 {
                let ll_i = logaddexp(-softplus(-ez), ln_1m_pi - mu);
                nll_acc.add(-ll_i);

                let s = ez + mu;
                let tau = expit(s);
                let one_minus_tau = expit(-s);
                let gz_i = one_minus_pi * tau * (-mu).exp_m1();
                g_z[i] = gz_i;

                if ec_clamped {
                    g_c[i] = 0.0;
                    if need_hess {
                        w_cc[i] = 0.0;
                        w_cz[i] = 0.0;
                    }
                } else {
                    g_c[i] = one_minus_tau * mu;
                    if need_hess {
                        w_cc[i] = one_minus_tau * mu * (1.0 - tau * mu) * inv_n;
                        w_cz[i] = -tau * one_minus_tau * mu * inv_n;
                    }
                }
                if need_hess {
                    w_zz[i] = -gz_i * (tau - one_minus_pi) * inv_n;
                }
            } else {
                let ll_i = ln_1m_pi + yi * ec - mu - self.lgamma_y1[i];
                nll_acc.add(-ll_i);

                g_z[i] = pi;
                if ec_clamped {
                    g_c[i] = 0.0;
                    if need_hess {
                        w_cc[i] = 0.0;
                    }
                } else {
                    g_c[i] = mu - yi;
                    if need_hess {
                        w_cc[i] = mu * inv_n;
                    }
                }
                if need_hess {
                    w_zz[i] = pi * one_minus_pi * inv_n;
                    w_cz[i] = 0.0;
                }
            }
        }

        mat_vec_update(0.0, &mut grad[..pc], inv_n, self.x_count.transpose(), g_c)?;
        mat_vec_update(
            0.0,
            &mut grad[pc..pc + pz],
            inv_n,
            self.x_inflate.transpose(),
            g_z,
        )?;

        let mut val = nll_acc.sum() * inv_n;
        let ridge_scaled = self.ridge * inv_n;
        if self.ridge > 0.0 {
            let nrm = l2_norm(params);
            val += 0.5 * ridge_scaled * (nrm * nrm);
            axpy(ridge_scaled, params, grad)?;
        }

        if let Some(h_mat) = hess {
            prod_ws.weighted_into(h_cc, self.x_count, w_cc)?;
            prod_ws.weighted_into(h_zz, self.x_inflate, w_zz)?;
            for col in 0..pz {
                for row in 0..n {
                    wx_z[(row, col)] = w_cz[row] * self.x_inflate[(row, col)];
                }
            }
            prod_ws.mul_into(
                0.0,
                h_cz.as_mut(),
                1.0,
                self.x_count.transpose(),
                wx_z.as_ref(),
            )?;

            for col in 0..pc {
                for row in 0..pc {
                    h_mat[(row, col)] = h_cc[(row, col)];
                }
            }
            for col in 0..pz {
                for row in 0..pz {
                    h_mat[(pc + row, pc + col)] = h_zz[(row, col)];
                }
            }
            for col in 0..pz {
                for row in 0..pc {
                    let v = h_cz[(row, col)];
                    h_mat[(row, pc + col)] = v;
                    h_mat[(pc + col, row)] = v;
                }
            }
            if self.ridge > 0.0 {
                for k in 0..(pc + pz) {
                    h_mat[(k, k)] += ridge_scaled;
                }
            }
            symmetrize(h_mat)?;
        }

        Ok(val)
    }
}

impl ScalarObjective for ZipObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        self.eval_scaled_val_only(params)
    }
}

impl DiffObjective for ZipObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.eval_scaled_val_grad_hess(params, grad, None)
    }
}

/// Solve $1/N$-scaled Zero-Inflated Poisson MLE via spectrum-shifted damped Newton–Raphson
/// with ULP-aware polishing and L-BFGS fallback.
fn solve_zip_objective(
    obj: &ZipObj<'_>,
    x0: &[f64],
    config: &DiscreteConfig,
) -> SoResult<NewtonOut> {
    let n = obj.x_count.nrows();
    let dim = x0.len();
    let tol_scaled = config
        .optim
        .grad_tol
        .min((config.optim.grad_tol / (n as f64)).max(1e-12));

    let mut params = x0.to_vec();
    let mut cand = vec![0.0_f64; dim];
    let mut grad = vec![0.0_f64; dim];
    let mut g_try = vec![0.0_f64; dim];
    let mut hess = Mat::<f64>::zeros(dim, dim);
    let mut hess_try = Mat::<f64>::zeros(dim, dim);
    let mut h_try = Mat::<f64>::zeros(dim, dim);

    let mut f = if dim <= 250 {
        obj.eval_scaled_val_grad_hess(&params, &mut grad, Some(&mut hess))?
    } else {
        obj.eval_scaled_val_grad_hess(&params, &mut grad, None)?
    };
    let mut converged = false;
    let mut iters = 0usize;

    if dim <= 250 {
        for iter in 0..config.optim.max_iter {
            let gnorm = inf_norm(&grad);
            if gnorm <= tol_scaled {
                converged = true;
                iters = iter;
                break;
            }
            iters = iter + 1;

            let Some((mut dir, mut g_dot_d, mut undamped)) =
                solve_spd_newton_step(hess.as_ref(), &grad, &mut h_try, true)?
            else {
                break;
            };

            let max_dir = inf_norm(&dir);
            if max_dir > 15.0 {
                let scale = 15.0 / max_dir;
                for d in &mut dir {
                    *d *= scale;
                }
                g_dot_d *= scale;
                undamped = false;
            }

            let theta_inf = inf_norm(&params).max(1.0);
            let full_step_inf = inf_norm(&dir);
            if undamped
                && full_step_inf <= config.optim.x_tol.max(1e-14) * theta_inf
                && gnorm <= config.optim.grad_tol
            {
                converged = true;
                break;
            }

            let eps_f = 64.0 * f64::EPSILON * f.abs().max(1.0);
            let mut alpha = 1.0_f64;
            let mut accepted = false;

            for ((c_slot, &t), &d) in cand.iter_mut().zip(params.iter()).zip(dir.iter()) {
                *c_slot = t + d;
            }
            if let Ok(f_try) = obj.eval_scaled_val_grad_hess(&cand, &mut g_try, Some(&mut hess_try))
            {
                let gnorm_try = inf_norm(&g_try);
                if f_try.is_finite()
                    && gnorm_try.is_finite()
                    && f_try <= f + 1e-4 * g_dot_d + eps_f
                    && (f_try < f || (undamped && gnorm_try < gnorm))
                {
                    std::mem::swap(&mut params, &mut cand);
                    std::mem::swap(&mut grad, &mut g_try);
                    std::mem::swap(&mut hess, &mut hess_try);
                    f = f_try;
                    accepted = true;
                }
            }

            if !accepted {
                alpha = 0.5;
                for _ in 0..30 {
                    for ((c_slot, &t), &d) in cand.iter_mut().zip(params.iter()).zip(dir.iter()) {
                        *c_slot = t + alpha * d;
                    }
                    if let Ok(f_try) = obj.eval_scaled_val_only(&cand)
                        && f_try.is_finite()
                        && f_try <= f + 1e-4 * alpha * g_dot_d + eps_f
                        && (f_try < f || (alpha * g_dot_d.abs() <= eps_f && f_try <= f))
                    {
                        let f_prev = f;
                        let f_new =
                            obj.eval_scaled_val_grad_hess(&cand, &mut g_try, Some(&mut hess_try))?;
                        let gnorm_try = inf_norm(&g_try);
                        if f_new < f_prev || gnorm_try < gnorm {
                            std::mem::swap(&mut params, &mut cand);
                            std::mem::swap(&mut grad, &mut g_try);
                            std::mem::swap(&mut hess, &mut hess_try);
                            f = f_new;
                            accepted = true;
                        }
                        break;
                    }
                    alpha *= 0.5;
                }
            }
            if !accepted {
                break;
            }

            let step_inf = alpha * full_step_inf;
            let gnorm_new = inf_norm(&grad);
            let theta_inf_new = inf_norm(&params).max(1.0);
            if gnorm_new <= tol_scaled
                || (undamped
                    && alpha == 1.0
                    && step_inf <= config.optim.x_tol.max(1e-14) * theta_inf_new
                    && gnorm_new <= config.optim.grad_tol)
            {
                converged = true;
                break;
            }
        }
    }

    if converged || iters >= config.optim.max_iter {
        return Ok(NewtonOut {
            x: params,
            f_scaled: f,
            hess_scaled: (dim <= 250).then_some(hess),
            converged,
            iterations: iters,
            grad_norm: (n as f64) * inf_norm(&grad),
        });
    }

    let mut fallback_optim = config.optim.clone();
    fallback_optim.grad_tol = tol_scaled;
    fallback_optim.max_iter = config.optim.max_iter.saturating_sub(iters).max(1);
    let lbfgs_cfg = LbfgsConfig {
        optim: fallback_optim,
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs(obj, &params, &lbfgs_cfg)?;
    Ok(NewtonOut {
        x: res.x,
        f_scaled: res.value,
        hess_scaled: None,
        converged: res.converged,
        iterations: iters + res.iterations,
        grad_norm: (n as f64) * res.grad_norm,
    })
}

struct ZinbObj<'a> {
    x_count: MatRef<'a, f64>,
    x_inflate: MatRef<'a, f64>,
    y: &'a [f64],
    lgamma_y1: &'a [f64],
    ridge: f64,
}

impl ZinbObj<'_> {
    fn obs_log_likelihoods(&self, params: &[f64]) -> SoResult<Vec<f64>> {
        let n = self.x_count.nrows();
        let pc = self.x_count.ncols();
        let pz = self.x_inflate.ncols();
        let beta = &params[..pc];
        let gamma = &params[pc..pc + pz];
        let alpha = params[pc + pz].clamp(-40.0, 20.0).exp();
        let r = 1.0 / alpha;
        let eta_c_vec = mat_vec_mul(self.x_count, beta)?;
        let eta_z_vec = mat_vec_mul(self.x_inflate, gamma)?;
        let mut lls = Vec::with_capacity(n);

        for i in 0..n {
            let yi = self.y[i];
            let eta_c_clamped = eta_c_vec[i].clamp(-25.0, 25.0);
            let eta_z = eta_z_vec[i];
            let mu = eta_c_clamped.exp();
            let ln_pi = -softplus(-eta_z);
            let ln_1m_pi = -softplus(eta_z);

            let ll_i = if yi == 0.0 {
                let ln_p0 = -r * (alpha * mu).ln_1p();
                logaddexp(ln_pi, ln_1m_pi + ln_p0)
            } else {
                let ln_cnt = nb2_log_pmf_and_ln_p0_with_lgy(
                    yi,
                    self.lgamma_y1[i],
                    eta_c_clamped,
                    mu,
                    alpha,
                    r,
                )
                .0;
                ln_1m_pi + ln_cnt
            };
            lls.push(ll_i);
        }
        Ok(lls)
    }
}

impl ScalarObjective for ZinbObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let lls = self.obs_log_likelihoods(params)?;
        let mut nll = -NeumaierSum::from_slice(&lls).sum();
        if self.ridge > 0.0 {
            let pc = self.x_count.ncols();
            let pz = self.x_inflate.ncols();
            let nrm = l2_norm(&params[..pc + pz]);
            nll += 0.5 * self.ridge * (nrm * nrm);
        }
        Ok(nll)
    }
}

impl DiffObjective for ZinbObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.x_count.nrows();
        let pc = self.x_count.ncols();
        let pz = self.x_inflate.ncols();
        let beta = &params[..pc];
        let gamma = &params[pc..pc + pz];
        let alpha = params[pc + pz].clamp(-40.0, 20.0).exp();
        let r = 1.0 / alpha;
        let eta_c_vec = mat_vec_mul(self.x_count, beta)?;
        let eta_z_vec = mat_vec_mul(self.x_inflate, gamma)?;
        grad.fill(0.0);
        let mut neg_d_ec = Vec::with_capacity(n);
        let mut neg_d_ez = Vec::with_capacity(n);
        let mut nll_acc = NeumaierSum::new();

        for i in 0..n {
            let yi = self.y[i];
            let eta_c_clamped = eta_c_vec[i].clamp(-25.0, 25.0);
            let eta_z = eta_z_vec[i];
            let mu = eta_c_clamped.exp();
            let pi = expit(eta_z);
            let ln_pi = -softplus(-eta_z);
            let ln_1m_pi = -softplus(eta_z);

            if yi == 0.0 {
                let ln_p0 = -r * (alpha * mu).ln_1p();
                let dlnp0_deta_c = -mu / (1.0 + alpha * mu);
                let (_, r2_dlnp0_dr) = nb2_neg_dalpha_terms(0.0, mu, alpha, r);
                let ln_tot = logaddexp(ln_pi, ln_1m_pi + ln_p0);
                nll_acc.add(-ln_tot);

                let w_struct = (ln_pi - ln_tot).exp();
                let w_cnt = (ln_1m_pi + ln_p0 - ln_tot).exp();
                neg_d_ez.push(-(w_struct - pi));
                neg_d_ec.push(-(w_cnt * dlnp0_deta_c));
                grad[pc + pz] += alpha * w_cnt * r2_dlnp0_dr;
            } else {
                let (ln_cnt, _) = nb2_log_pmf_and_ln_p0_with_lgy(
                    yi,
                    self.lgamma_y1[i],
                    eta_c_clamped,
                    mu,
                    alpha,
                    r,
                );
                let d_ec = (yi - mu) / (1.0 + alpha * mu);
                let (r2_g_r, _) = nb2_neg_dalpha_terms(yi, mu, alpha, r);
                nll_acc.add(-(ln_1m_pi + ln_cnt));

                neg_d_ez.push(pi);
                neg_d_ec.push(-d_ec);
                grad[pc + pz] += alpha * r2_g_r;
            }
        }
        mat_vec_mul_into(self.x_count.transpose(), &neg_d_ec, &mut grad[..pc])?;
        mat_vec_mul_into(
            self.x_inflate.transpose(),
            &neg_d_ez,
            &mut grad[pc..pc + pz],
        )?;

        let mut nll = nll_acc.sum();
        if self.ridge > 0.0 {
            let nrm = l2_norm(&params[..pc + pz]);
            nll += 0.5 * self.ridge * (nrm * nrm);
            axpy(self.ridge, &params[..pc + pz], &mut grad[..pc + pz])?;
        }
        Ok(nll)
    }
}

/// Fitted Zero-Inflated Poisson (`ZIP`) or Zero-Inflated Negative Binomial (`ZINB`) model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroInflatedFit {
    /// `Zip` or `Zinb`.
    pub kind: ZeroInflatedKind,
    /// Count-model log-link coefficients $\hat{\beta}$.
    pub count_coefs: Vec<f64>,
    /// Zero-inflation logit coefficients $\hat{\gamma}$.
    pub inflate_coefs: Vec<f64>,
    /// Estimated NB2 overdispersion $\hat{\alpha}$ (`Some` for `Zinb`, `None` for `Zip`).
    pub alpha: Option<f64>,
    /// Standard errors for `count_coefs`.
    pub count_std_errors: Vec<f64>,
    /// Standard errors for `inflate_coefs`.
    pub inflate_std_errors: Vec<f64>,
    /// Joint observed Fisher covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Maximized zero-inflated log-likelihood.
    pub log_likelihood: f64,
    /// Vuong (1989) closeness test statistic ($> 0$ favors zero-inflated over standard count model).
    pub vuong_stat: f64,
    /// Two-sided Vuong test p-value.
    pub vuong_p_value: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Whether optimizer converged cleanly.
    pub converged: bool,
    /// Number of optimization iterations.
    pub iterations: usize,
}

impl ZeroInflatedFit {
    /// Predict expected count $E[Y \mid x, z] = (1 - \hat{\pi}(z)) \hat{\mu}(x)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on shape mismatch or non-finite inputs.
    pub fn predict_mean(
        &self,
        x_count: MatRef<'_, f64>,
        x_inflate: MatRef<'_, f64>,
    ) -> SoResult<Vec<f64>> {
        let n = x_count.nrows();
        if x_inflate.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "ZeroInflatedFit::predict_mean rows".to_owned(),
                expected: n,
                actual: x_inflate.nrows(),
            });
        }
        if x_count.ncols() != self.count_coefs.len()
            || x_inflate.ncols() != self.inflate_coefs.len()
        {
            return Err(SoError::DimensionMismatch {
                context: "ZeroInflatedFit::predict_mean columns".to_owned(),
                expected: self.count_coefs.len(),
                actual: x_count.ncols(),
            });
        }
        validate_finite_mat("x_count", x_count)?;
        validate_finite_mat("x_inflate", x_inflate)?;

        let eta_c = mat_vec_mul(x_count, &self.count_coefs)?;
        let eta_z = mat_vec_mul(x_inflate, &self.inflate_coefs)?;
        Ok(eta_c
            .iter()
            .zip(eta_z.iter())
            .map(|(&ec, &ez)| (1.0 - expit(ez)) * ec.clamp(-25.0, 25.0).exp())
            .collect())
    }
}

/// Zero-Inflated Poisson (`ZIP`) and Zero-Inflated Negative Binomial (`ZINB`) MLE estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroInflatedModel;

impl ZeroInflatedModel {
    /// Fit a Zero-Inflated count model (`Zip` via exact analytic damped Newton–Raphson with L-BFGS
    /// fallback, or `Zinb` via L-BFGS-B with exact analytic gradient) and compute the Vuong (1989)
    /// closeness test against the standard count model.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid shapes, negative counts, or solver failure.
    pub fn fit(
        x_count: MatRef<'_, f64>,
        x_inflate: MatRef<'_, f64>,
        y: &[f64],
        kind: ZeroInflatedKind,
        config: &DiscreteConfig,
    ) -> SoResult<ZeroInflatedFit> {
        config.validate()?;
        let (n, pc) = validate_xy("ZeroInflatedModel::fit", x_count, y)?;
        let pz = x_inflate.ncols();
        if x_inflate.nrows() != n || pz == 0 {
            return Err(SoError::DimensionMismatch {
                context: "ZeroInflatedModel::fit x_inflate".to_owned(),
                expected: n,
                actual: x_inflate.nrows(),
            });
        }
        validate_finite_mat("x_inflate", x_inflate)?;
        GlmFamily::Poisson.validate_response(y)?;

        if config.ridge == 0.0 {
            let (qr_c, _, _, _) = factor_equilibrated_qr_mat(x_count, n)?;
            if qr_c.rank() < pc {
                return Err(SoError::SingularMatrix(format!(
                    "ZeroInflatedModel::fit: x_count is rank-deficient (rank {} < {pc})",
                    qr_c.rank()
                )));
            }
            let (qr_z, _, _, _) = factor_equilibrated_qr_mat(x_inflate, n)?;
            if qr_z.rank() < pz {
                return Err(SoError::SingularMatrix(format!(
                    "ZeroInflatedModel::fit: x_inflate is rank-deficient (rank {} < {pz})",
                    qr_z.rank()
                )));
            }
        }

        let (x_c_opt, jc_opt, ic_c_opt, x_z_opt, jz_opt, ic_z_opt) = if config.ridge == 0.0 {
            let (xc_std, jc, ic_c) = standardize_design(x_count)?;
            let (xz_std, jz, ic_z) = standardize_design(x_inflate)?;
            (
                Some(xc_std),
                Some(jc),
                ic_c.map(|col| (col, 1.0_f64)),
                Some(xz_std),
                Some(jz),
                ic_z.map(|col| (col, 1.0_f64)),
            )
        } else {
            (
                None,
                None,
                find_constant_column(x_count),
                None,
                None,
                find_constant_column(x_inflate),
            )
        };
        let x_c_work = x_c_opt.as_ref().map_or(x_count, Mat::as_ref);
        let x_z_work = x_z_opt.as_ref().map_or(x_inflate, Mat::as_ref);
        let lgamma_y1: Vec<f64> = y.iter().map(|&yi| lgamma(yi + 1.0)).collect();
        let nf = n as f64;
        let dim = pc + pz + usize::from(matches!(kind, ZeroInflatedKind::Zinb));

        struct ZiSolved {
            params_work: Vec<f64>,
            alpha: Option<f64>,
            vcov_work: Mat<f64>,
            zi_obs_ll: Vec<f64>,
            std_obs_ll: Vec<f64>,
            converged: bool,
            iterations: usize,
        }

        let solved = match kind {
            ZeroInflatedKind::Zip => {
                let pois = GlmModel::fit(x_c_work, y, &GlmConfig::new(GlmFamily::Poisson), None)?;
                let std_obs_ll: Vec<f64> = y
                    .iter()
                    .zip(pois.mu.iter())
                    .zip(lgamma_y1.iter())
                    .map(|((&yi, &mi), &lgy)| yi * mi.max(1e-15).ln() - mi - lgy)
                    .collect();

                // Calibrated excess-zero warm start for (beta0, gamma0).
                let mut beta0 = pois.coefficients;
                let mut gamma0 = vec![0.0_f64; pz];
                let n_zero = y.iter().filter(|&&yi| yi == 0.0).count();
                let p_zero_obs = (n_zero as f64) / nf;
                let p_zero_pois = pois.mu.iter().map(|&mi| (-mi).exp()).sum::<f64>() / nf;
                if p_zero_obs > p_zero_pois + 0.01 && p_zero_pois < 1.0 - 1e-6 {
                    let pi_mom =
                        ((p_zero_obs - p_zero_pois) / (1.0 - p_zero_pois)).clamp(0.05, 0.90);
                    if let Some((ic_z, c_val_z)) = ic_z_opt {
                        gamma0[ic_z] = logit(pi_mom) / c_val_z;
                    }
                    if let Some((ic_c, c_val_c)) = ic_c_opt {
                        beta0[ic_c] -= (1.0 - pi_mom).ln() / c_val_c;
                    }
                }

                let mut x0 = Vec::with_capacity(dim);
                x0.extend_from_slice(&beta0);
                x0.extend_from_slice(&gamma0);

                let zip_obj = ZipObj::new(x_c_work, x_z_work, y, &lgamma_y1, config.ridge);
                let out = solve_zip_objective(&zip_obj, &x0, config)?;
                if !out.converged {
                    return Err(SoError::ConvergenceFailure {
                        algorithm: "ZeroInflatedModel".to_owned(),
                        iterations: out.iterations,
                        detail: format!(
                            "failed to converge within {} iterations (grad_norm = {:.3e})",
                            config.optim.max_iter, out.grad_norm
                        ),
                    });
                }

                let mut hess_work = match out.hess_scaled {
                    Some(h) => h,
                    None => {
                        let mut h = Mat::<f64>::zeros(dim, dim);
                        let mut g_end = vec![0.0_f64; dim];
                        let _ =
                            zip_obj.eval_scaled_val_grad_hess(&out.x, &mut g_end, Some(&mut h))?;
                        h
                    }
                };
                mat_scal_in_place(nf, hess_work.as_mut())?;
                let vcov_work = invert_symmetric_matrix(hess_work.as_ref())?;
                let zi_obs_ll = zip_obj.obs_log_likelihoods(&out.x)?;

                ZiSolved {
                    params_work: out.x,
                    alpha: None,
                    vcov_work,
                    zi_obs_ll,
                    std_obs_ll,
                    converged: out.converged,
                    iterations: out.iterations,
                }
            }
            ZeroInflatedKind::Zinb => {
                let (beta0, alpha0, std_obs_ll) =
                    if let Ok(nb) = NegBinModel::fit(x_c_work, y, config) {
                        let eta_nb = mat_vec_mul(x_c_work, &nb.coefficients)?;
                        let a_nb = nb.alpha.max(1e-15);
                        let r = 1.0 / a_nb;
                        let obs_ll: Vec<f64> = y
                            .iter()
                            .zip(eta_nb.iter())
                            .zip(lgamma_y1.iter())
                            .map(|((&yi, &ec), &lgy)| {
                                let ec_c = ec.clamp(-25.0, 25.0);
                                let mi = ec_c.exp();
                                nb2_log_pmf_and_ln_p0_with_lgy(yi, lgy, ec_c, mi, a_nb, r).0
                            })
                            .collect();
                        (nb.coefficients, nb.alpha, obs_ll)
                    } else {
                        let pois =
                            GlmModel::fit(x_c_work, y, &GlmConfig::new(GlmFamily::Poisson), None)?;
                        let obs_ll: Vec<f64> = y
                            .iter()
                            .zip(pois.mu.iter())
                            .zip(lgamma_y1.iter())
                            .map(|((&yi, &mi), &lgy)| yi * mi.max(1e-15).ln() - mi - lgy)
                            .collect();
                        (pois.coefficients, 0.1, obs_ll)
                    };

                let mut x0 = Vec::with_capacity(dim);
                x0.extend_from_slice(&beta0);
                x0.extend(std::iter::repeat_n(0.0_f64, pz));
                x0.push(alpha0.clamp(0.05, 50.0).ln());

                let mut bound_pairs = vec![(None, None); pc + pz];
                bound_pairs.push((Some(NB2_PHI_MIN), Some(NB2_PHI_MAX)));
                let bounds = Bounds::new(bound_pairs)?;

                let obj = ZinbObj {
                    x_count: x_c_work,
                    x_inflate: x_z_work,
                    y,
                    lgamma_y1: &lgamma_y1,
                    ridge: config.ridge,
                };
                let res = minimize_lbfgs_b(&obj, &x0, &bounds, &config.lbfgs_config())?;
                if !res.converged {
                    return Err(SoError::ConvergenceFailure {
                        algorithm: "ZeroInflatedModel".to_owned(),
                        iterations: res.iterations,
                        detail: format!(
                            "failed to converge within {} iterations (grad_norm = {:.3e})",
                            config.optim.max_iter, res.grad_norm
                        ),
                    });
                }

                let phi = res.x[pc + pz];
                if phi <= -25.0 {
                    return Err(SoError::NumericalInstability(
                        "ZeroInflatedModel::fit: NB2 overdispersion collapsed to Poisson boundary (alpha -> 0)"
                            .to_owned(),
                    ));
                }

                let fd = FiniteDiffObjective::new(&obj).with_richardson_hessian(true);
                let hess_work = fd.hessian(&res.x)?;
                let vcov_work = invert_symmetric_matrix(hess_work.as_ref())?;
                let zi_obs_ll = obj.obs_log_likelihoods(&res.x)?;

                ZiSolved {
                    params_work: res.x,
                    alpha: Some(phi.exp()),
                    vcov_work,
                    zi_obs_ll,
                    std_obs_ll,
                    converged: res.converged,
                    iterations: res.iterations,
                }
            }
        };

        let beta_work = &solved.params_work[..pc];
        let gamma_work = &solved.params_work[pc..pc + pz];

        let count_coefs = match &jc_opt {
            Some(jc) => mat_vec_mul(jc.as_ref(), beta_work)?,
            None => beta_work.to_vec(),
        };
        let inflate_coefs = match &jz_opt {
            Some(jz) => mat_vec_mul(jz.as_ref(), gamma_work)?,
            None => gamma_work.to_vec(),
        };

        let mut j_full = Mat::<f64>::zeros(dim, dim);
        match &jc_opt {
            Some(jc) => {
                for a in 0..pc {
                    for b in 0..pc {
                        j_full[(a, b)] = jc[(a, b)];
                    }
                }
            }
            None => {
                for a in 0..pc {
                    j_full[(a, a)] = 1.0;
                }
            }
        }
        match &jz_opt {
            Some(jz) => {
                for a in 0..pz {
                    for b in 0..pz {
                        j_full[(pc + a, pc + b)] = jz[(a, b)];
                    }
                }
            }
            None => {
                for a in 0..pz {
                    j_full[(pc + a, pc + a)] = 1.0;
                }
            }
        }
        if let Some(a_hat) = solved.alpha {
            j_full[(pc + pz, pc + pz)] = a_hat;
        }
        let vcov = transform_vcov(j_full.as_ref(), solved.vcov_work.as_ref())?;
        let all_se = std_errors_from_vcov(vcov.as_ref());
        let count_std_errors = all_se[..pc].to_vec();
        let inflate_std_errors = all_se[pc..pc + pz].to_vec();

        let ll = NeumaierSum::from_slice(&solved.zi_obs_ll).sum();

        // Vuong (1989) closeness test statistic comparing ZI vs standard count model.
        let m_diff: Vec<f64> = solved
            .zi_obs_ll
            .iter()
            .zip(solved.std_obs_ll.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let m_bar = NeumaierSum::from_slice(&m_diff).sum() / nf;
        let m_var = m_diff
            .iter()
            .map(|&d| {
                let dm = d - m_bar;
                dm * dm
            })
            .sum::<f64>()
            / nf;
        let vuong_stat = if m_var > 1e-24 {
            nf.sqrt() * m_bar / m_var.sqrt()
        } else {
            0.0
        };
        let vuong_p_value = two_sided_normal_p(vuong_stat);

        let n_params = dim as f64;
        let aic = -2.0 * ll + 2.0 * n_params;
        let bic = -2.0 * ll + nf.ln() * n_params;

        Ok(ZeroInflatedFit {
            kind,
            count_coefs,
            inflate_coefs,
            alpha: solved.alpha,
            count_std_errors,
            inflate_std_errors,
            vcov,
            log_likelihood: ll,
            vuong_stat,
            vuong_p_value,
            aic,
            bic,
            converged: solved.converged,
            iterations: solved.iterations,
        })
    }
}

// ============================================================================
// 6. Hurdle Count Models (Poisson & NegBin)
// ============================================================================

/// Positive-count truncated component for [`HurdleModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HurdleKind {
    /// Zero-truncated Poisson positive part.
    #[default]
    Poisson,
    /// Zero-truncated NB2 Negative Binomial positive part.
    NegBin,
}

struct TruncCountObj<'a> {
    x_pos: MatRef<'a, f64>,
    y_pos: &'a [f64],
    kind: HurdleKind,
}

/// Cancellation-free NB2 log-PMF and $\ln P(Y = 0)$ using precomputed `lgamma_y1 = lgamma(y + 1)`.
#[inline]
fn nb2_log_pmf_and_ln_p0_with_lgy(
    y: f64,
    lgamma_y1: f64,
    eta: f64,
    mu: f64,
    alpha: f64,
    r: f64,
) -> (f64, f64) {
    let u = alpha * mu;
    let ln1p_u = u.ln_1p();
    let ln_p0 = -r * ln1p_u;
    let ln_cnt = if y.fract() == 0.0 && (0.0..=10_000.0).contains(&y) {
        let y_int = y as usize;
        let mut sum_poch = 0.0_f64;
        for k in 0..y_int {
            sum_poch += (alpha * (k as f64)).ln_1p();
        }
        sum_poch - lgamma_y1 + y * eta - (y + r) * ln1p_u
    } else {
        let ln_mu_over_rp_mu = if mu >= r {
            -(r / mu).ln_1p()
        } else {
            eta - r.ln() - ln1p_u
        };
        lgamma(y + r) - lgamma(r) - lgamma_y1 + ln_p0 + y * ln_mu_over_rp_mu
    };
    (ln_cnt, ln_p0)
}

/// Cancellation-free NB2 log-PMF and $\ln P(Y = 0)$ for positive count $y > 0$,
/// linear predictor $\eta = \ln\mu$, and dispersion $\alpha = 1/r > 0$.
#[inline]
fn nb2_log_pmf_and_ln_p0(y: f64, eta: f64, mu: f64, alpha: f64, r: f64) -> (f64, f64) {
    nb2_log_pmf_and_ln_p0_with_lgy(y, lgamma(y + 1.0), eta, mu, alpha, r)
}

/// Cancellation-free evaluation of $r^2 \partial \ell_{\text{NB}} / \partial r$ and
/// $r^2 \partial \ln p_0 / \partial r$ (equivalently $-\partial/\partial\alpha$),
/// remaining exact down to the Poisson limit $\alpha \to 0^+$.
#[inline]
fn nb2_neg_dalpha_terms(y: f64, mu: f64, alpha: f64, r: f64) -> (f64, f64) {
    let u = alpha * mu;
    let r2_dlnp0_dr = if u < 1e-3 {
        let poly = 0.5
            + u * (-2.0 / 3.0
                + u * (0.75 + u * (-0.8 + u * (5.0 / 6.0 + u * (-6.0 / 7.0 + u * 0.875)))));
        -(mu * mu) * poly
    } else {
        r * r * (-u.ln_1p() + u / (1.0 + u))
    };

    let r2_digamma_diff = if y.fract() == 0.0 && (0.0..=10_000.0).contains(&y) {
        let y_int = y as usize;
        let inv_1pu = 1.0 / (1.0 + u);
        let mut acc = 0.0_f64;
        for k in 0..y_int {
            let kf = k as f64;
            acc += (mu - kf) / (1.0 + alpha * kf);
        }
        acc * inv_1pu
    } else {
        r * r * (digamma(y + r) - digamma(r) - y / (r + mu))
    };

    (r2_digamma_diff + r2_dlnp0_dr, r2_dlnp0_dr)
}

impl ScalarObjective for TruncCountObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let n = self.x_pos.nrows();
        let p = self.x_pos.ncols();
        let beta = &params[..p];
        let alpha = match self.kind {
            HurdleKind::Poisson => 0.0,
            HurdleKind::NegBin => params[p].clamp(-40.0, 20.0).exp(),
        };
        let eta_vec = mat_vec_mul(self.x_pos, beta)?;
        let mut nll = 0.0_f64;

        for (&yi, &eta) in self.y_pos.iter().zip(eta_vec.iter()).take(n) {
            let eta_c = eta.clamp(-25.0, 25.0);
            let mu = eta_c.exp();
            let (ln_cnt, ln_p0) = match self.kind {
                HurdleKind::Poisson => (yi * eta_c - mu - lgamma(yi + 1.0), -mu),
                HurdleKind::NegBin => {
                    let r = 1.0 / alpha;
                    nb2_log_pmf_and_ln_p0(yi, eta_c, mu, alpha, r)
                }
            };
            let ln_om_p0 = log1mexp(ln_p0);
            nll -= ln_cnt - ln_om_p0;
        }
        Ok(nll)
    }
}

impl DiffObjective for TruncCountObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.x_pos.nrows();
        let p = self.x_pos.ncols();
        let beta = &params[..p];
        let alpha = match self.kind {
            HurdleKind::Poisson => 0.0,
            HurdleKind::NegBin => params[p].clamp(-40.0, 20.0).exp(),
        };
        let eta_vec = mat_vec_mul(self.x_pos, beta)?;
        grad.fill(0.0);
        let mut neg_d_eta = Vec::with_capacity(n);
        let mut nll = 0.0_f64;

        for (&yi, &eta) in self.y_pos.iter().zip(eta_vec.iter()).take(n) {
            let eta_c = eta.clamp(-25.0, 25.0);
            let mu = eta_c.exp();

            match self.kind {
                HurdleKind::Poisson => {
                    let ln_cnt = yi * eta_c - mu - lgamma(yi + 1.0);
                    let ln_om_p0 = log1mexp(-mu);
                    nll -= ln_cnt - ln_om_p0;

                    let p0_over_om = mu.exp_m1().recip();
                    let d_eta = (yi - mu) - mu * p0_over_om;
                    neg_d_eta.push(-d_eta);
                }
                HurdleKind::NegBin => {
                    let r = 1.0 / alpha;
                    let (ln_cnt, ln_p0) = nb2_log_pmf_and_ln_p0(yi, eta_c, mu, alpha, r);
                    let ln_om_p0 = log1mexp(ln_p0);
                    nll -= ln_cnt - ln_om_p0;

                    let p0_over_om = (-ln_p0).exp_m1().recip();
                    let inv_1p_amu = 1.0 / (1.0 + alpha * mu);
                    let dl_ec = (yi - mu) * inv_1p_amu;
                    let dlnp0_ec = -mu * inv_1p_amu;
                    let d_eta = dl_ec + p0_over_om * dlnp0_ec;
                    neg_d_eta.push(-d_eta);

                    let (r2_g_r, r2_dlnp0_dr) = nb2_neg_dalpha_terms(yi, mu, alpha, r);
                    grad[p] += alpha * (r2_g_r + p0_over_om * r2_dlnp0_dr);
                }
            }
        }
        mat_vec_mul_into(self.x_pos.transpose(), &neg_d_eta, &mut grad[..p])?;
        Ok(nll)
    }
}

/// Fitted two-part Hurdle count model (binary hurdle logit + zero-truncated count MLE).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HurdleFit {
    /// Positive-count distribution (`Poisson` or `NegBin`).
    pub kind: HurdleKind,
    /// Binary hurdle stage (`P(Y > 0 | x_zero)`).
    pub zero_stage: BinaryChoiceFit,
    /// Positive zero-truncated count coefficients $\hat{\beta}$.
    pub count_coefs: Vec<f64>,
    /// Standard errors for `count_coefs`.
    pub count_std_errors: Vec<f64>,
    /// Overdispersion $\hat{\alpha}$ (`Some` for `NegBin`, `None` for `Poisson`).
    pub alpha: Option<f64>,
    /// Combined two-part log-likelihood $\ell_{\text{zero}} + \ell_{+}$.
    pub log_likelihood: f64,
    /// Combined Akaike Information Criterion.
    pub aic: f64,
    /// Combined Bayesian Information Criterion.
    pub bic: f64,
    /// Whether both stages converged.
    pub converged: bool,
}

impl HurdleFit {
    /// Predict expected count $E[Y \mid x, z] = P(Y > 0 \mid z) \cdot \frac{\mu(x)}{1 - P_{\text{cnt}}(0 \mid \mu(x))}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on shape mismatch or non-finite inputs.
    pub fn predict_mean(
        &self,
        x_count: MatRef<'_, f64>,
        x_zero: MatRef<'_, f64>,
    ) -> SoResult<Vec<f64>> {
        let n = x_count.nrows();
        if x_zero.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: "HurdleFit::predict_mean rows".to_owned(),
                expected: n,
                actual: x_zero.nrows(),
            });
        }
        if x_count.ncols() != self.count_coefs.len() {
            return Err(SoError::DimensionMismatch {
                context: "HurdleFit::predict_mean x_count columns".to_owned(),
                expected: self.count_coefs.len(),
                actual: x_count.ncols(),
            });
        }
        validate_finite_mat("x_count", x_count)?;
        let p_pos = self.zero_stage.predict_proba(x_zero)?;
        let eta_c = mat_vec_mul(x_count, &self.count_coefs)?;

        let mut out = Vec::with_capacity(n);
        for (&pp, &ec) in p_pos.iter().zip(eta_c.iter()) {
            let eta_clamped = ec.clamp(-25.0, 25.0);
            let mu = eta_clamped.exp();
            let ln_p0 = match self.kind {
                HurdleKind::Poisson => -mu,
                HurdleKind::NegBin => {
                    let alpha = self.alpha.unwrap_or(1.0).max(1e-15);
                    -(alpha * mu).ln_1p() / alpha
                }
            };
            let ln_om_p0 = log1mexp(ln_p0);
            out.push(pp * (eta_clamped - ln_om_p0).exp());
        }
        Ok(out)
    }
}

/// Two-part Hurdle count regression estimator (`Poisson` or `NegBin`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HurdleModel;

impl HurdleModel {
    /// Fit a Hurdle count model by separable Logit + zero-truncated count MLE.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if counts are negative, no positive observations exist, or inputs mismatch.
    pub fn fit(
        x_count: MatRef<'_, f64>,
        x_zero: MatRef<'_, f64>,
        y: &[f64],
        kind: HurdleKind,
        config: &DiscreteConfig,
    ) -> SoResult<HurdleFit> {
        config.validate()?;
        let (n, pc) = validate_xy("HurdleModel::fit", x_count, y)?;
        if x_zero.nrows() != n || x_zero.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "HurdleModel::fit x_zero".to_owned(),
                expected: n,
                actual: x_zero.nrows(),
            });
        }
        validate_finite_mat("x_zero", x_zero)?;
        GlmFamily::Poisson.validate_response(y)?;

        let is_pos: Vec<f64> = y
            .iter()
            .map(|&yi| if yi > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let pos_idx: Vec<usize> = y
            .iter()
            .enumerate()
            .filter_map(|(i, &yi)| (yi > 0.0).then_some(i))
            .collect();
        if pos_idx.len() <= pc {
            return Err(SoError::InsufficientObservations {
                context: "HurdleModel::fit positive count stage".to_owned(),
                required: pc + 1,
                actual: pos_idx.len(),
            });
        }

        if config.ridge == 0.0 {
            let (qr_z, _, _, _) = factor_equilibrated_qr_mat(x_zero, n)?;
            if qr_z.rank() < x_zero.ncols() {
                return Err(SoError::SingularMatrix(format!(
                    "HurdleModel::fit: x_zero is rank-deficient (rank {} < {})",
                    qr_z.rank(),
                    x_zero.ncols()
                )));
            }
        }

        let zero_stage = LogitModel::fit(x_zero, &is_pos, config, None)?;

        let n_pos = pos_idx.len();
        let x_pos = Mat::from_fn(n_pos, pc, |r, j| x_count[(pos_idx[r], j)]);
        let y_pos: Vec<f64> = pos_idx.iter().map(|&i| y[i]).collect();

        let (qr_pos, _, _, _) = factor_equilibrated_qr_mat(x_pos.as_ref(), n_pos)?;
        if qr_pos.rank() < pc {
            return Err(SoError::SingularMatrix(format!(
                "HurdleModel::fit: positive-stage x_count is rank-deficient (rank {} < {pc})",
                qr_pos.rank()
            )));
        }

        let (x_pos_std, j_pos, _) = standardize_design(x_pos.as_ref())?;
        let pois_init = GlmModel::fit(
            x_pos_std.as_ref(),
            &y_pos,
            &GlmConfig::new(GlmFamily::Poisson),
            None,
        )?;
        let dim = pc + usize::from(matches!(kind, HurdleKind::NegBin));
        let mut x0 = Vec::with_capacity(dim);
        x0.extend_from_slice(&pois_init.coefficients);
        let mut bound_pairs = vec![(None, None); pc];
        if matches!(kind, HurdleKind::NegBin) {
            x0.push(0.5_f64.ln());
            bound_pairs.push((Some(-28.0), Some(12.0)));
        }
        let bounds = Bounds::new(bound_pairs)?;

        let obj = TruncCountObj {
            x_pos: x_pos_std.as_ref(),
            y_pos: &y_pos,
            kind,
        };
        let res = minimize_lbfgs_b(&obj, &x0, &bounds, &config.lbfgs_config())?;
        if !res.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "HurdleModel".to_owned(),
                iterations: res.iterations,
                detail: format!(
                    "failed to converge within {} iterations (grad_norm = {:.3e})",
                    config.optim.max_iter, res.grad_norm
                ),
            });
        }
        let beta_std = &res.x[..pc];
        let (alpha, phi_opt) = if matches!(kind, HurdleKind::NegBin) {
            let phi = res.x[pc];
            (Some(phi.exp()), Some(phi))
        } else {
            (None, None)
        };
        // The log-dispersion gradient shrinks with alpha, even when the
        // likelihood still increases towards zero. A valid interior fit must
        // beat the nested truncated Poisson model at the same coefficients.
        if let Some(phi) = phi_opt {
            let boundary = TruncCountObj {
                kind: HurdleKind::Poisson,
                ..obj
            }
            .value(beta_std)?;
            if phi <= -25.0 || res.value >= boundary {
                return Err(SoError::NumericalInstability(
                "HurdleModel::fit: NB2 overdispersion collapsed to Poisson boundary (alpha -> 0)"
                    .to_owned(),
            ));
            }
        }
        let fd = FiniteDiffObjective::new(&obj).with_richardson_hessian(true);
        let hess_std = fd.hessian(&res.x)?;
        let vcov_std = invert_symmetric_matrix(hess_std.as_ref())?;
        let count_coefs = mat_vec_mul(j_pos.as_ref(), beta_std)?;
        let mut j_full = Mat::<f64>::zeros(dim, dim);
        for a in 0..pc {
            for b in 0..pc {
                j_full[(a, b)] = j_pos[(a, b)];
            }
        }
        if let Some(a_hat) = alpha {
            j_full[(pc, pc)] = a_hat;
        }
        let vcov_pos = transform_vcov(j_full.as_ref(), vcov_std.as_ref())?;
        let count_std_errors = std_errors_from_vcov(vcov_pos.as_ref())[..pc].to_vec();

        let ll = zero_stage.log_likelihood - res.value;
        let total_params = (zero_stage.glm.rank + dim) as f64;
        let aic = -2.0 * ll + 2.0 * total_params;
        let bic = -2.0 * ll + (n as f64).ln() * total_params;

        Ok(HurdleFit {
            kind,
            converged: zero_stage.glm.converged && res.converged,
            zero_stage,
            count_coefs,
            count_std_errors,
            alpha,
            log_likelihood: ll,
            aic,
            bic,
        })
    }
}

// ============================================================================
// 7. Tobit Censored Normal MLE (Globally Convex Olsen Parameterization)
// ============================================================================

struct TobitOlsenObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    censor_flags: &'a [i8],
    lower: Option<f64>,
    upper: Option<f64>,
}

impl ScalarObjective for TobitOlsenObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let gamma = &params[..p];
        let h = params[p];
        if h <= 0.0 || !h.is_finite() {
            return Err(SoError::InvalidInput(
                "Tobit precision h must be positive".to_owned(),
            ));
        }
        let ln_h = h.ln();
        let xg_vec = mat_vec_mul(self.x, gamma)?;
        let mut nll = 0.0_f64;

        for (i, (&yi, &xg)) in self.y.iter().zip(xg_vec.iter()).enumerate().take(n) {
            if self.censor_flags[i] < 0 {
                let lo = self.lower.unwrap_or(yi);
                nll -= log_ndtr(h * lo - xg);
            } else if self.censor_flags[i] > 0 {
                let hi = self.upper.unwrap_or(yi);
                nll -= log_norm_sf(h * hi - xg);
            } else {
                let z = h * yi - xg;
                nll -= ln_h - HALF_LN_2PI - 0.5 * z * z;
            }
        }
        Ok(nll)
    }
}

impl DiffObjective for TobitOlsenObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let gamma = &params[..p];
        let h = params[p];
        if h <= 0.0 || !h.is_finite() {
            return Err(SoError::InvalidInput(
                "Tobit precision h must be positive".to_owned(),
            ));
        }
        let ln_h = h.ln();
        let inv_h = 1.0 / h;
        let xg_vec = mat_vec_mul(self.x, gamma)?;
        grad.fill(0.0);
        let mut d_xg = Vec::with_capacity(n);
        let mut nll = 0.0_f64;

        for (i, (&yi, &xg)) in self.y.iter().zip(xg_vec.iter()).enumerate().take(n) {
            if self.censor_flags[i] < 0 {
                let lo = self.lower.unwrap_or(yi);
                let a = h * lo - xg;
                nll -= log_ndtr(a);
                let imr = inverse_mills_ratio(a);
                // d(-ln Phi(a))/da = -imr; da/dgamma = -x, da/dh = lo.
                d_xg.push(imr);
                grad[p] -= imr * lo;
            } else if self.censor_flags[i] > 0 {
                let hi = self.upper.unwrap_or(yi);
                let b = h * hi - xg;
                nll -= log_norm_sf(b);
                let umr = upper_mills_ratio(b);
                // d(-ln (1 - Phi(b)))/db = +umr; db/dgamma = -x, db/dh = hi.
                d_xg.push(-umr);
                grad[p] += umr * hi;
            } else {
                let z = h * yi - xg;
                nll -= ln_h - HALF_LN_2PI - 0.5 * z * z;
                // d(0.5 z^2 - ln h)/dgamma = -z x; /dh = z y - 1/h.
                d_xg.push(-z);
                grad[p] += z * yi - inv_h;
            }
        }
        mat_vec_mul_into(self.x.transpose(), &d_xg, &mut grad[..p])?;
        Ok(nll)
    }
}

/// Unconstrained $(\tilde{\beta}, \eta_\sigma = \ln\tilde{\sigma})$ Tobit negative log-likelihood
/// for boundary-free Richardson finite-difference observed Fisher Hessian evaluation.
struct TobitLogSigmaObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    censor_flags: &'a [i8],
    lower: Option<f64>,
    upper: Option<f64>,
}

impl ScalarObjective for TobitLogSigmaObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let p = self.x.ncols();
        let eta_sigma = params[p];
        if !eta_sigma.is_finite() {
            return Err(SoError::InvalidInput(
                "Tobit log-sigma must be finite".to_owned(),
            ));
        }
        let h = (-eta_sigma).exp();
        let mut olsen = Vec::with_capacity(p + 1);
        for &b in &params[..p] {
            olsen.push(b * h);
        }
        olsen.push(h);
        TobitOlsenObj {
            x: self.x,
            y: self.y,
            censor_flags: self.censor_flags,
            lower: self.lower,
            upper: self.upper,
        }
        .value(&olsen)
    }
}

/// Fitted Tobit censored normal regression model (left, right, or two-sided censoring).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TobitFit {
    /// Latent linear index coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Latent error standard deviation $\hat{\sigma} > 0$.
    pub sigma: f64,
    /// Joint observed Hessian covariance for $(\hat{\beta}, \hat{\sigma})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors for $\hat{\beta}$.
    pub std_errors: Vec<f64>,
    /// Standard error for $\hat{\sigma}$.
    pub sigma_std_error: f64,
    /// Asymptotic $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\hat{\beta}$.
    pub conf_int: Vec<ConfInt>,
    /// Count of left-censored observations.
    pub n_left_censored: usize,
    /// Count of uncensored interior observations.
    pub n_uncensored: usize,
    /// Count of right-censored observations.
    pub n_right_censored: usize,
    /// Maximized censored normal log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Whether optimization converged cleanly.
    pub converged: bool,
    /// Optimization iterations.
    pub iterations: usize,
}

impl TobitFit {
    /// Predict latent linear index $E[y^* \mid X_{\text{new}}] = X_{\text{new}} \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_latent(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "TobitFit::predict_latent columns".to_owned(),
                expected: self.coefficients.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        mat_vec_mul(x_new, &self.coefficients)
    }
}

/// Censored normal Tobit MLE estimator solved in Olsen's globally strictly convex coordinates.
#[derive(Debug, Clone, Copy, Default)]
pub struct TobitModel;

impl TobitModel {
    /// Fit a left-, right-, or two-sided censored Tobit model.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if both bounds are `None`, `lower >= upper`, or there are no uncensored rows.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        lower_bound: Option<f64>,
        upper_bound: Option<f64>,
        config: &DiscreteConfig,
    ) -> SoResult<TobitFit> {
        config.validate()?;
        let (n, p) = validate_xy("TobitModel::fit", x, y)?;
        if lower_bound.is_none() && upper_bound.is_none() {
            return Err(SoError::InvalidInput(
                "TobitModel::fit requires at least one of lower_bound or upper_bound".to_owned(),
            ));
        }
        if let Some(lo) = lower_bound
            && !lo.is_finite()
        {
            return Err(SoError::NonFiniteInput {
                name: "lower_bound".to_owned(),
                index: 0,
            });
        }
        if let Some(hi) = upper_bound
            && !hi.is_finite()
        {
            return Err(SoError::NonFiniteInput {
                name: "upper_bound".to_owned(),
                index: 0,
            });
        }
        if let (Some(lo), Some(hi)) = (lower_bound, upper_bound)
            && lo >= hi
        {
            return Err(SoError::InvalidInput(format!(
                "TobitModel::fit requires lower_bound < upper_bound, got [{lo}, {hi}]"
            )));
        }

        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "TobitModel::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        let (qr_x, _, _, _) = factor_equilibrated_qr_mat(x, n)?;
        if qr_x.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "TobitModel::fit: design matrix is rank-deficient (rank {} < {p})",
                qr_x.rank()
            )));
        }

        // Classify censoring on original scale with ULP-relative boundary tolerance so micro-scale
        // responses (e.g. y ~ 1e-14 with lower_bound = 0.0) are never misclassified as censored.
        let mut censor_flags = Vec::with_capacity(n);
        let mut n_left = 0usize;
        let mut n_right = 0usize;
        let mut n_unc = 0usize;
        let mut y_unc = Vec::with_capacity(n);
        for &yi in y {
            if let Some(lo) = lower_bound
                && yi <= lo + 16.0 * f64::EPSILON * lo.abs()
            {
                censor_flags.push(-1i8);
                n_left += 1;
            } else if let Some(hi) = upper_bound
                && yi >= hi - 16.0 * f64::EPSILON * hi.abs()
            {
                censor_flags.push(1i8);
                n_right += 1;
            } else {
                censor_flags.push(0i8);
                n_unc += 1;
                y_unc.push(yi);
            }
        }
        if n_unc == 0 {
            return Err(SoError::InsufficientObservations {
                context: "TobitModel::fit uncensored observations".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Exact power-of-two scaling of y and bounds + predictor standardization for O(1) Olsen MLE.
        let unc_sd = if y_unc.len() >= 2 {
            let parts = accurate_mean_and_residuals(&y_unc)?;
            pop_sd_from_residuals(&parts.residuals)
        } else {
            0.0
        };
        let all_sd = {
            let parts = accurate_mean_and_residuals(y)?;
            pop_sd_from_residuals(&parts.residuals)
        };
        let max_abs_y = inf_norm(y);
        let s_y = if unc_sd > 0.0 && unc_sd.is_finite() {
            so_linalg::exact_pow2_scale(unc_sd)
        } else if all_sd > 0.0 && all_sd.is_finite() {
            so_linalg::exact_pow2_scale(all_sd)
        } else if max_abs_y > 0.0 && max_abs_y.is_finite() {
            so_linalg::exact_pow2_scale(max_abs_y)
        } else {
            1.0
        };
        let y_tilde: Vec<f64> = y.iter().map(|&yi| yi / s_y).collect();
        let lo_tilde = lower_bound.map(|lo| lo / s_y);
        let hi_tilde = upper_bound.map(|hi| hi / s_y);

        let (x_std, j_x, _) = standardize_design(x)?;

        // OLS warm-start in standardized Olsen coordinates (gamma_tilde = beta_tilde / sigma_tilde, h_tilde = 1 / sigma_tilde).
        let qr_std = ColPivQrSolver::factor(x_std.as_ref(), None)?;
        let beta0_tilde = col_to_vec(qr_std.solve_ls(col_ref_from_slice(&y_tilde))?.as_ref());
        let fit0_tilde = mat_vec_mul(x_std.as_ref(), &beta0_tilde)?;
        let rss0: f64 = y_tilde
            .iter()
            .zip(fit0_tilde.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();
        let sigma0_tilde = (rss0 / ((n as f64) - (p as f64)).max(1.0))
            .sqrt()
            .clamp(1e-2, 1e2);
        let h0_tilde = 1.0 / sigma0_tilde;

        let mut x0 = Vec::with_capacity(p + 1);
        for &b in &beta0_tilde {
            x0.push(b * h0_tilde);
        }
        x0.push(h0_tilde);

        let mut bound_pairs = vec![(None, None); p];
        bound_pairs.push((Some(1e-8), None));
        let bounds = Bounds::new(bound_pairs)?;

        let obj = TobitOlsenObj {
            x: x_std.as_ref(),
            y: &y_tilde,
            censor_flags: &censor_flags,
            lower: lo_tilde,
            upper: hi_tilde,
        };
        let res = minimize_lbfgs_b(&obj, &x0, &bounds, &config.lbfgs_config())?;
        if !res.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "TobitModel".to_owned(),
                iterations: res.iterations,
                detail: format!(
                    "failed to converge within {} iterations (grad_norm = {:.3e})",
                    config.optim.max_iter, res.grad_norm
                ),
            });
        }

        let h_tilde = res.x[p];
        let sigma_tilde = 1.0 / h_tilde;
        let beta_tilde: Vec<f64> = res.x[..p].iter().map(|&g| g * sigma_tilde).collect();

        // Observed Hessian in unconstrained standardized (beta_tilde, ln(sigma_tilde)) coordinates.
        let log_sigma_obj = TobitLogSigmaObj {
            x: x_std.as_ref(),
            y: &y_tilde,
            censor_flags: &censor_flags,
            lower: lo_tilde,
            upper: hi_tilde,
        };
        let mut opt_params = Vec::with_capacity(p + 1);
        opt_params.extend_from_slice(&beta_tilde);
        opt_params.push(sigma_tilde.ln());
        let fd = FiniteDiffObjective::new(&log_sigma_obj).with_richardson_hessian(true);
        let hess_opt = fd.hessian(&opt_params)?;
        let vcov_opt = invert_symmetric_matrix(hess_opt.as_ref())?;

        // Map (beta_tilde, ln(sigma_tilde)) back to original (beta, sigma):
        // beta = s_y * J_x * beta_tilde, sigma = s_y * sigma_tilde, d(sigma)/d(ln sigma_tilde) = sigma.
        let sigma = s_y * sigma_tilde;
        let beta_unscaled = mat_vec_mul(j_x.as_ref(), &beta_tilde)?;
        let coefficients: Vec<f64> = beta_unscaled.into_iter().map(|b| s_y * b).collect();

        let mut j_tobit = Mat::<f64>::zeros(p + 1, p + 1);
        for a in 0..p {
            for b in 0..p {
                j_tobit[(a, b)] = s_y * j_x[(a, b)];
            }
        }
        j_tobit[(p, p)] = sigma;
        let vcov = transform_vcov(j_tobit.as_ref(), vcov_opt.as_ref())?;
        let all_se = std_errors_from_vcov(vcov.as_ref());
        let std_errors = all_se[..p].to_vec();
        let sigma_std_error = all_se[p];
        let (z_values, p_values, conf_int) =
            normal_inference(&coefficients, &std_errors, config.alpha)?;

        let ll = -res.value - (n_unc as f64) * s_y.ln();
        let n_params = (p + 1) as f64;
        let aic = -2.0 * ll + 2.0 * n_params;
        let bic = -2.0 * ll + (n as f64).ln() * n_params;

        Ok(TobitFit {
            coefficients,
            sigma,
            vcov,
            std_errors,
            sigma_std_error,
            z_values,
            p_values,
            conf_int,
            n_left_censored: n_left,
            n_uncensored: n_unc,
            n_right_censored: n_right,
            log_likelihood: ll,
            aic,
            bic,
            converged: res.converged,
            iterations: res.iterations,
        })
    }
}

// ============================================================================
// 8. Heckman Two-Step Sample Selection Estimator (Heckman 1979 / Greene 1981)
// ============================================================================

/// Fitted Heckman (1979) two-step sample-selection model with Greene (1981) corrected covariance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeckmanFit {
    /// Outcome-equation slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Coefficient on the Inverse Mills Ratio $\hat{\beta}_\lambda = \hat{\rho} \hat{\sigma}$.
    pub lambda_coef: f64,
    /// Consistent estimate of outcome disturbance standard deviation $\hat{\sigma}_u$.
    pub sigma: f64,
    /// Estimated error correlation $\hat{\rho} = \hat{\beta}_\lambda / \hat{\sigma}_u \in [-1, 1]$.
    pub rho: f64,
    /// First-stage Probit selection coefficients $\hat{\gamma} \in \mathbb{R}^m$.
    pub gamma: Vec<f64>,
    /// Greene (1981) corrected asymptotic covariance matrix for $(\hat{\beta}, \hat{\beta}_\lambda)$
    /// of shape `(p + 1, p + 1)`.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Corrected standard errors for $(\hat{\beta}, \hat{\beta}_\lambda)$.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics for $(\hat{\beta}, \hat{\beta}_\lambda)$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $(\hat{\beta}, \hat{\beta}_\lambda)$.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $(\hat{\beta}, \hat{\beta}_\lambda)$.
    pub conf_int: Vec<ConfInt>,
    /// Inverse Mills Ratio $\hat{\lambda}_i = \phi(\hat{\gamma}^\top z_i) / \Phi(\hat{\gamma}^\top z_i)$
    /// evaluated on selected observations.
    pub inverse_mills_ratio: Vec<f64>,
    /// Total observations $n$.
    pub n_total: usize,
    /// Number of selected (observed-outcome) rows $n_1$.
    pub n_selected: usize,
    /// Parameter names for `beta` plus `"inverse_mills_ratio"`.
    pub col_names: Vec<String>,
}

impl HeckmanFit {
    /// Format Heckman two-step outcome results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut all_est = self.beta.clone();
        all_est.push(self.lambda_coef);
        let metadata = vec![
            ("Total Obs".to_owned(), format!("{}", self.n_total)),
            ("Selected Obs".to_owned(), format!("{}", self.n_selected)),
            ("Sigma".to_owned(), format!("{:.4}", self.sigma)),
            ("Rho".to_owned(), format!("{:.4}", self.rho)),
            (
                "Lambda (IMR)".to_owned(),
                format!("{:.4}", self.lambda_coef),
            ),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &all_est,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Heckman Two-Step Sample Selection Results",
            metadata,
            &coefs,
            vec!["Standard errors: Heckman (1979) / Greene (1981) corrected covariance".to_owned()],
        )
    }
}

/// Heckman (1979) two-step sample-selection estimator with exact Greene (1981) corrected SEs.
#[derive(Debug, Clone, Copy, Default)]
pub struct HeckmanTwoStep;

impl HeckmanTwoStep {
    /// Fit a Heckman two-step selection model.
    ///
    /// - `x_outcome`: $n \times p$ outcome-equation design matrix.
    /// - `z_select`: $n \times m$ selection-equation design matrix (should include exclusion restriction(s)).
    /// - `y_outcome`: length-$n$ outcome vector (entries where `!selected[i]` are ignored).
    /// - `selected`: length-$n$ boolean selection indicator (`true` = outcome observed).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch, selected outcomes contain non-finite values,
    /// or fewer than `p + 2` selected observations exist.
    pub fn fit(
        x_outcome: MatRef<'_, f64>,
        z_select: MatRef<'_, f64>,
        y_outcome: &[f64],
        selected: &[bool],
        col_names: Option<&[String]>,
    ) -> SoResult<HeckmanFit> {
        let n = x_outcome.nrows();
        let p = x_outcome.ncols();
        let m = z_select.ncols();
        if n == 0 || p == 0 || m == 0 {
            return Err(SoError::InvalidInput(
                "HeckmanTwoStep::fit: design matrices must be non-empty".to_owned(),
            ));
        }
        if z_select.nrows() != n || y_outcome.len() != n || selected.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "HeckmanTwoStep::fit row counts".to_owned(),
                expected: n,
                actual: z_select.nrows().min(y_outcome.len()).min(selected.len()),
            });
        }
        validate_finite_mat("x_outcome", x_outcome)?;
        validate_finite_mat("z_select", z_select)?;

        let sel_idx: Vec<usize> = selected
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| s.then_some(i))
            .collect();
        let n1 = sel_idx.len();
        if n1 <= p + 1 || n1 == n {
            return Err(SoError::InsufficientObservations {
                context: "HeckmanTwoStep::fit selected observations (need p + 2 <= n1 < n)"
                    .to_owned(),
                required: p + 2,
                actual: n1,
            });
        }

        let mut y_sel = Vec::with_capacity(n1);
        for &idx in &sel_idx {
            y_sel.push(y_outcome[idx]);
        }
        validate_finite_slice("y_outcome[selected]", &y_sel)?;

        // Stage 1: Probit selection equation.
        let sel_f64: Vec<f64> = selected
            .iter()
            .map(|&s| if s { 1.0 } else { 0.0 })
            .collect();
        let probit = ProbitModel::fit(z_select, &sel_f64, &DiscreteConfig::default(), None)?;
        let gamma = probit.glm.coefficients.clone();
        let v_gamma = probit.glm.vcov;

        // Compute Inverse Mills Ratio lambda_i and delta_i = lambda_i * (lambda_i + z_i' gamma).
        let z_sel = Mat::from_fn(n1, m, |r, j| z_select[(sel_idx[r], j)]);
        let zg_vec = mat_vec_mul(z_sel.as_ref(), &gamma)?;
        let mut imr = Vec::with_capacity(n1);
        let mut delta = Vec::with_capacity(n1);
        for &zg in &zg_vec {
            let lam = inverse_mills_ratio(zg);
            let del = (lam * (lam + zg)).clamp(0.0, 1.0);
            imr.push(lam);
            delta.push(del);
        }

        // Stage 2: OLS on augmented selected design W = [X_sel, imr].
        let w_mat = Mat::from_fn(n1, p + 1, |r, j| {
            if j < p {
                x_outcome[(sel_idx[r], j)]
            } else {
                imr[r]
            }
        });
        let qr_w = ColPivQrSolver::factor(w_mat.as_ref(), None)?;
        let theta_hat = col_to_vec(qr_w.solve_ls(col_ref_from_slice(&y_sel))?.as_ref());
        let wtw_inv = qr_w.xtx_pinv()?;

        let beta = theta_hat[..p].to_vec();
        let lambda_coef = theta_hat[p];

        let fitted_sel = mat_vec_mul(w_mat.as_ref(), &theta_hat)?;
        let rss: f64 = y_sel
            .iter()
            .zip(fitted_sel.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();
        let n1f = n1 as f64;
        let delta_bar = delta.iter().sum::<f64>() / n1f;
        let sigma2 = (rss / n1f + lambda_coef * lambda_coef * delta_bar).max(1e-18);
        let sigma = sigma2.sqrt();
        let rho = (lambda_coef / sigma).clamp(-1.0, 1.0);
        let rho2 = rho * rho;

        // Exact Greene (1981) corrected covariance:
        // V = sigma^2 * (W'W)^{-1} [ W' D W + Q ] (W'W)^{-1}
        // where D = diag(1 - rho^2 * delta_i), Q = rho^2 * (W' Delta Z1) V_gamma (Z1' Delta W).
        let d_weights: Vec<f64> = delta
            .iter()
            .map(|&del_r| (1.0 - rho2 * del_r).max(1e-12))
            .collect();
        let mut inner = gram_xtwx(w_mat.as_ref(), &d_weights)?;

        let delta_z1 = Mat::from_fn(n1, m, |r, j| delta[r] * z_sel[(r, j)]);
        let wt_dz = mat_mul(w_mat.as_ref().transpose(), delta_z1.as_ref())?;
        let wt_dz_vg = mat_mul(wt_dz.as_ref(), v_gamma.as_ref())?;
        let q_mat = mat_mul_t(wt_dz_vg.as_ref(), wt_dz.as_ref())?;

        mat_axpy_in_place(rho2, q_mat.as_ref(), inner.as_mut())?;
        let tmp = mat_mul(wtw_inv.as_ref(), inner.as_ref())?;
        let mut vcov = mat_mul_t(tmp.as_ref(), wtw_inv.as_ref())?;
        mat_scal_in_place(sigma2, vcov.as_mut())?;
        symmetrize(&mut vcov)?;

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&theta_hat, &std_errors, 0.05)?;
        let mut names = resolve_col_names(p, col_names)?;
        names.push("inverse_mills_ratio".to_owned());

        Ok(HeckmanFit {
            beta,
            lambda_coef,
            sigma,
            rho,
            gamma,
            vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            inverse_mills_ratio: imr,
            n_total: n,
            n_selected: n1,
            col_names: names,
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "internal unit tests verify analytic derivatives against independent references"
)]
mod discrete_internal_tests {
    use so_core::SoRng;

    use super::*;

    fn central_fd_grad(f: impl Fn(&[f64]) -> f64, x: &[f64], h: f64) -> Vec<f64> {
        let d = x.len();
        let mut g = vec![0.0_f64; d];
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        for j in 0..d {
            let hj = h * x[j].abs().max(1.0);
            xp[j] = x[j] + hj;
            xm[j] = x[j] - hj;
            g[j] = (f(&xp) - f(&xm)) / (2.0 * hj);
            xp[j] = x[j];
            xm[j] = x[j];
        }
        g
    }

    fn central_fd_hess(f: impl Fn(&[f64]) -> f64, x: &[f64], h: f64) -> Mat<f64> {
        let d = x.len();
        let f0 = f(x);
        let mut hess = Mat::<f64>::zeros(d, d);
        let mut pt = x.to_vec();
        let step: Vec<f64> = x.iter().map(|&v| h * v.abs().max(1.0)).collect();
        for i in 0..d {
            let hi = step[i];
            pt[i] = x[i] + hi;
            let fp = f(&pt);
            pt[i] = x[i] - hi;
            let fm = f(&pt);
            pt[i] = x[i];
            hess[(i, i)] = (fp - 2.0 * f0 + fm) / (hi * hi);
            for j in (i + 1)..d {
                let hj = step[j];
                pt[i] = x[i] + hi;
                pt[j] = x[j] + hj;
                let fpp = f(&pt);
                pt[j] = x[j] - hj;
                let fpm = f(&pt);
                pt[i] = x[i] - hi;
                let fmm = f(&pt);
                pt[j] = x[j] + hj;
                let fmp = f(&pt);
                pt[i] = x[i];
                pt[j] = x[j];
                let hij = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj);
                hess[(i, j)] = hij;
                hess[(j, i)] = hij;
            }
        }
        hess
    }

    #[test]
    fn mnlogit_scaled_analytic_grad_and_hessian_match_independent_textbook_fd() -> SoResult<()> {
        let mut rng = SoRng::seed(9001);
        let n = 40usize;
        let p = 3usize;
        let k = 4usize;
        let km1 = k - 1;
        let dim = km1 * p;
        let x = Mat::from_fn(
            n,
            p,
            |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
        );
        let y: Vec<usize> = (0..n).map(|i| (i * 3 + 1) % k).collect();
        let theta: Vec<f64> = (0..dim).map(|j| 0.35 * ((j as f64) - 4.0) / 4.0).collect();

        for &ridge in &[0.0_f64, 0.45] {
            let obj = MnLogitObj::new(x.as_ref(), &y, k, ridge);
            let mut grad = vec![0.0_f64; dim];
            let mut probs = Mat::<f64>::zeros(n, km1);
            let val = obj.eval_scaled_nll_grad(&theta, &mut grad, Some(&mut probs))?;
            let val_only = obj.eval_scaled_nll_only(&theta)?;
            assert!((val - val_only).abs() <= 1e-15);

            let mut hess = Mat::<f64>::zeros(dim, dim);
            obj.assemble_scaled_hessian_from_probs(probs.as_ref(), &mut hess)?;

            // Independent textbook unpruned softmax reference using logsumexp.
            let textbook = |th: &[f64]| -> f64 {
                let mut total = 0.0_f64;
                for (i, &yi) in y.iter().enumerate() {
                    let mut logits = vec![0.0_f64; k];
                    for c in 0..km1 {
                        let mut s = 0.0_f64;
                        for j in 0..p {
                            s += x[(i, j)] * th[c * p + j];
                        }
                        logits[c + 1] = s;
                    }
                    let lse = logsumexp(&logits);
                    total += lse - logits[yi];
                }
                let pen = 0.5 * ridge * th.iter().map(|v| v * v).sum::<f64>();
                (total + pen) / (n as f64)
            };

            let ref_val = textbook(&theta);
            assert!((val - ref_val).abs() <= 1e-13 * ref_val.abs().max(1.0));
            let fd_g = central_fd_grad(textbook, &theta, 1e-6);
            let fd_h = central_fd_hess(textbook, &theta, 1e-4);

            for j in 0..dim {
                assert!(
                    (grad[j] - fd_g[j]).abs() <= 1e-8 * fd_g[j].abs().max(1.0),
                    "MNLogit grad[{j}] mismatch (ridge={ridge}): got {}, fd {}",
                    grad[j],
                    fd_g[j]
                );
            }
            for r in 0..dim {
                for c in 0..dim {
                    assert!(
                        (hess[(r, c)] - fd_h[(r, c)]).abs() <= 1e-6 * fd_h[(r, c)].abs().max(1.0),
                        "MNLogit hess[({r},{c})] mismatch (ridge={ridge}): got {}, fd {}",
                        hess[(r, c)],
                        fd_h[(r, c)]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn nb2_analytic_grad_hess_and_a_terms_match_independent_reference_across_regimes()
    -> SoResult<()> {
        // 1. Direct verification of nb2_a_terms across all 5 branches vs unpruned exact Pochhammer sum.
        for &alpha in &[1e-10_f64, 1e-6, 1e-4, 0.5, 50.0] {
            let cache = Nb2DispCache::new(alpha, true, true);
            for &y_int in &[0usize, 1, 2, 5, 16, 17, 64, 256, 300, 5000] {
                let y = y_int as f64;
                let (a, da, d2a) = nb2_a_terms(y, &cache, true, true);
                let mut ref_a = NeumaierSum::new();
                let mut ref_da = NeumaierSum::new();
                let mut ref_d2a = NeumaierSum::new();
                for k in 1..y_int {
                    let ak = alpha * (k as f64);
                    let inv = 1.0 / (1.0 + ak);
                    ref_a.add(ak.ln_1p());
                    ref_da.add(ak * inv);
                    ref_d2a.add(ak * inv * inv);
                }
                let ra = ref_a.sum();
                let rda = ref_da.sum();
                let rd2a = ref_d2a.sum();
                assert!(
                    (a - ra).abs() <= 1e-10 * ra.abs().max(1e-12),
                    "A(y={y_int}, alpha={alpha:e}) got={a:.16e}, ref={ra:.16e}"
                );
                assert!(
                    (da - rda).abs() <= 1e-10 * rda.abs().max(1e-12),
                    "dA(y={y_int}, alpha={alpha:e}) got={da:.16e}, ref={rda:.16e}"
                );
                assert!(
                    (d2a - rd2a).abs() <= 1e-10 * rd2a.abs().max(1e-12),
                    "d2A(y={y_int}, alpha={alpha:e}) got={d2a:.16e}, ref={rd2a:.16e}"
                );
            }
        }

        // 2. Full NB2 analytic gradient & observed Hessian vs unpruned textbook central FD
        //    across both moderate counts (including non-integer) and large counts (300, 5000).
        let mut rng = SoRng::seed(9002);
        let p = 3usize;
        let cases: &[(&[f64], [f64; 3], &[f64])] = &[
            (
                &[0.0, 1.0, 2.0, 5.0, 16.0, 17.0, 45.0, 2.5],
                [1.4, 0.25, -0.2],
                &[1e-4, 0.5, 50.0],
            ),
            (
                &[300.0, 5000.0, 1200.0, 450.0],
                [6.5, 0.2, -0.15],
                &[1e-4, 0.5, 50.0],
            ),
        ];

        for &(y_vals, beta_init, alphas) in cases {
            let n = y_vals.len();
            let x = Mat::from_fn(n, p, |_, j| {
                if j == 0 {
                    1.0
                } else {
                    0.35 * rng.standard_normal()
                }
            });
            let obj = NegBinObj::new(x.as_ref(), y_vals);

            for &alpha in alphas {
                let params = [beta_init[0], beta_init[1], beta_init[2], alpha.ln()];
                let mut grad = vec![0.0_f64; p + 1];
                let mut hess = Mat::<f64>::zeros(p + 1, p + 1);
                let val = obj.eval_scaled_val_grad_hess(&params, &mut grad, Some(&mut hess))?;
                let val_only = obj.eval_scaled_val_only(&params)?;
                assert!((val - val_only).abs() <= 1e-14 * val.abs().max(1.0));

                // Independent textbook NB2 log-PMF directly via lgamma.
                let textbook = |th: &[f64]| -> f64 {
                    let a = th[p].exp();
                    let r = 1.0 / a;
                    let mut nll = 0.0_f64;
                    for (i, &yi) in y_vals.iter().enumerate() {
                        let eta = (0..p).map(|j| x[(i, j)] * th[j]).sum::<f64>();
                        let mu = eta.exp();
                        let ll_i = lgamma(yi + r) - lgamma(r) - lgamma(yi + 1.0)
                            + r * (r / (r + mu)).ln()
                            + yi * (mu / (r + mu)).ln();
                        nll -= ll_i;
                    }
                    nll / (n as f64)
                };

                let ref_val = textbook(&params);
                assert!((val - ref_val).abs() <= 1e-11 * ref_val.abs().max(1.0));
                // At small alpha (r=1e4) or large counts (y=5000, lgamma(y+r) ~ 3.8e4),
                // unpruned textbook `lgamma` has ~1e-11 rounding noise, so h_g=1e-4 / h_h=1e-3
                // balances FD cancellation against O(h^2) truncation.
                let large_y = y_vals.iter().any(|&v| v > 100.0);
                let (h_g, tol_g) = if alpha < 1e-2 {
                    (1e-4, 1e-6)
                } else {
                    (1e-6, 1e-7)
                };
                let (h_h, tol_h) = if alpha < 1e-2 || large_y {
                    (5e-4, 5e-5)
                } else {
                    (1e-4, 1e-5)
                };
                let fd_g = central_fd_grad(textbook, &params, h_g);
                let fd_h = central_fd_hess(textbook, &params, h_h);
                for j in 0..=p {
                    assert!(
                        (grad[j] - fd_g[j]).abs() <= tol_g * fd_g[j].abs().max(1.0),
                        "NB2 grad[{j}] mismatch (alpha={alpha:e}): got {}, fd {}",
                        grad[j],
                        fd_g[j]
                    );
                }
                for r in 0..=p {
                    for c in 0..=p {
                        assert!(
                            (hess[(r, c)] - fd_h[(r, c)]).abs()
                                <= tol_h * fd_h[(r, c)].abs().max(1.0),
                            "NB2 hess[({r},{c})] mismatch (alpha={alpha:e}): got {}, fd {}",
                            hess[(r, c)],
                            fd_h[(r, c)]
                        );
                    }
                }
            }
        }

        // 3. Extreme small alpha = 1e-10 (Poisson-limit asymptotic identity): verify
        //    g_phi = -0.5 * alpha * mean((y - mu)^2 - y) + O(alpha^2) and exact Pochhammer value.
        let y_int_only = [0.0_f64, 1.0, 2.0, 5.0, 16.0, 17.0, 45.0, 300.0];
        let n_tiny = y_int_only.len();
        let x_tiny = Mat::from_fn(n_tiny, p, |_, j| {
            if j == 0 {
                1.0
            } else {
                0.25 * rng.standard_normal()
            }
        });
        let obj_int = NegBinObj::new(x_tiny.as_ref(), &y_int_only);
        let alpha_tiny = 1e-10_f64;
        let params_tiny = [2.5, 0.2, -0.15, alpha_tiny.ln()];
        let mut grad_tiny = vec![0.0_f64; p + 1];
        let mut hess_tiny = Mat::<f64>::zeros(p + 1, p + 1);
        let val_tiny = obj_int.eval_scaled_val_grad_hess(
            &params_tiny,
            &mut grad_tiny,
            Some(&mut hess_tiny),
        )?;
        let mut ref_nll_tiny = NeumaierSum::new();
        let mut asym_g_phi = 0.0_f64;
        for (i, &yi) in y_int_only.iter().enumerate() {
            let eta: f64 = (0..p).map(|j| x_tiny[(i, j)] * params_tiny[j]).sum();
            let mu = eta.exp();
            let mut poch = 0.0_f64;
            for k in 1..(yi as usize) {
                poch += (alpha_tiny * (k as f64)).ln_1p();
            }
            let ll_i = poch - lgamma(yi + 1.0) + yi * eta
                - (yi + 1.0 / alpha_tiny) * (alpha_tiny * mu).ln_1p();
            ref_nll_tiny.add(-ll_i);
            asym_g_phi += -0.5 * alpha_tiny * ((yi - mu) * (yi - mu) - yi);
        }
        let ref_val_tiny = ref_nll_tiny.sum() / (n_tiny as f64);
        let asym_g_phi_scaled = asym_g_phi / (n_tiny as f64);
        assert!((val_tiny - ref_val_tiny).abs() <= 1e-12 * ref_val_tiny.abs().max(1.0));
        assert!(
            (grad_tiny[p] - asym_g_phi_scaled).abs() <= 1e-5 * asym_g_phi_scaled.abs().max(1e-15),
            "NB2 tiny-alpha g_phi mismatch: got {:e}, asym {:e}",
            grad_tiny[p],
            asym_g_phi_scaled
        );
        assert!(
            (hess_tiny[(p, p)] - asym_g_phi_scaled).abs()
                <= 1e-4 * asym_g_phi_scaled.abs().max(1e-15),
            "NB2 tiny-alpha h_pp mismatch: got {:e}, asym {:e}",
            hess_tiny[(p, p)],
            asym_g_phi_scaled
        );
        // Delta log-likelihood over Poisson matches +0.5 * alpha * sum((y - mu)^2 - y).
        let delta_pois = obj_int.delta_ll_over_pois(&params_tiny)?;
        let asym_delta = -asym_g_phi;
        assert!(
            (delta_pois - asym_delta).abs() <= 1e-5 * asym_delta.abs().max(1e-15),
            "NB2 tiny-alpha delta_ll_over_pois mismatch: got {:e}, asym {:e}",
            delta_pois,
            asym_delta
        );
        Ok(())
    }

    #[test]
    fn zip_analytic_grad_and_hessian_match_independent_textbook_fd() -> SoResult<()> {
        let mut rng = SoRng::seed(9003);
        let n = 40usize;
        let pc = 3usize;
        let pz = 2usize;
        let dim = pc + pz;
        let x_c = Mat::from_fn(
            n,
            pc,
            |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
        );
        let x_z = Mat::from_fn(
            n,
            pz,
            |_, j| if j == 0 { 1.0 } else { rng.standard_normal() },
        );
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    0.0
                } else {
                    ((i % 7) + 1) as f64
                }
            })
            .collect();
        let lgy: Vec<f64> = y.iter().map(|&yi| lgamma(yi + 1.0)).collect();
        let params = [0.6, 0.3, -0.25, -0.5, 0.4];

        for &ridge in &[0.0_f64, 0.5] {
            let obj = ZipObj::new(x_c.as_ref(), x_z.as_ref(), &y, &lgy, ridge);
            let mut grad = vec![0.0_f64; dim];
            let mut hess = Mat::<f64>::zeros(dim, dim);
            let val = obj.eval_scaled_val_grad_hess(&params, &mut grad, Some(&mut hess))?;
            let val_only = obj.eval_scaled_val_only(&params)?;
            assert!((val - val_only).abs() <= 1e-15);

            // Independent textbook ZIP objective directly in probability space.
            let textbook = |th: &[f64]| -> f64 {
                let mut nll = 0.0_f64;
                for (i, &yi) in y.iter().enumerate() {
                    let ec: f64 = (0..pc).map(|j| x_c[(i, j)] * th[j]).sum();
                    let ez: f64 = (0..pz).map(|j| x_z[(i, j)] * th[pc + j]).sum();
                    let mu = ec.exp();
                    let pi = 1.0 / (1.0 + (-ez).exp());
                    let ll_i = if yi == 0.0 {
                        (pi + (1.0 - pi) * (-mu).exp()).ln()
                    } else {
                        (1.0 - pi).ln() + yi * ec - mu - lgamma(yi + 1.0)
                    };
                    nll -= ll_i;
                }
                let pen = 0.5 * ridge * th.iter().map(|v| v * v).sum::<f64>();
                (nll + pen) / (n as f64)
            };

            let ref_val = textbook(&params);
            assert!((val - ref_val).abs() <= 1e-13 * ref_val.abs().max(1.0));
            let fd_g = central_fd_grad(textbook, &params, 1e-6);
            let fd_h = central_fd_hess(textbook, &params, 1e-4);
            for j in 0..dim {
                assert!(
                    (grad[j] - fd_g[j]).abs() <= 1e-8 * fd_g[j].abs().max(1.0),
                    "ZIP grad[{j}] mismatch (ridge={ridge}): got {}, fd {}",
                    grad[j],
                    fd_g[j]
                );
            }
            for r in 0..dim {
                for c in 0..dim {
                    assert!(
                        (hess[(r, c)] - fd_h[(r, c)]).abs() <= 1e-6 * fd_h[(r, c)].abs().max(1.0),
                        "ZIP hess[({r},{c})] mismatch (ridge={ridge}): got {}, fd {}",
                        hess[(r, c)],
                        fd_h[(r, c)]
                    );
                }
            }
        }
        Ok(())
    }
}
