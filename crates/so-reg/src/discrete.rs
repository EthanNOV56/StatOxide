//! Discrete choice, overdispersed/zero-inflated count, censored Tobit, and sample-selection
//! econometric models: Logit, Probit, Multinomial Logit, Ordered Logit/Probit, NB2 Negative
//! Binomial MLE, Zero-Inflated (ZIP/ZINB), Hurdle (Poisson/NegBin), Tobit, and Heckman Two-Step.

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, HypothesisTest, SoError, SoResult, SummaryTable, validate_finite_slice,
    validate_non_negative,
};
use so_dist::Bijector;
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SymEigSolver, accurate_mean_and_residuals,
    col_ref_from_slice, col_to_vec, mat_mul, mat_mul_t, mat_vec_mul, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, FiniteDiffObjective, IrlsConfig, LbfgsConfig, OptimConfig,
    ScalarObjective, TrustRegionConfig, TwiceDiffObjective, minimize_lbfgs, minimize_lbfgs_b,
    minimize_trust_region_ncg,
};
use so_special::{
    digamma, expit, lgamma, log_ndtr, log_norm_sf, log1mexp, logaddexp, logit, logsumexp, norm_cdf,
    norm_ppf, softplus,
};

use crate::diagnostics::likelihood_ratio_test;
use crate::glm::{GlmConfig, GlmFamily, GlmFit, GlmLink, GlmModel, MarginalEffectsResult};
use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, factor_equilibrated_qr_mat,
    has_constant_column, inverse_mills_ratio, invert_symmetric_matrix, norm_pdf, normal_inference,
    resolve_col_names, serde_mat, standardize_design, std_errors_from_vcov, symmetrize,
    transform_vcov, two_sided_normal_p, upper_mills_ratio, validate_xy,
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

struct MnLogitObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [usize],
    n_classes: usize,
    ridge: f64,
}

impl ScalarObjective for MnLogitObj<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_classes - 1;
        let mut nll = 0.0_f64;
        let mut logits = vec![0.0_f64; self.n_classes];

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            logits[0] = 0.0;
            for c in 0..km1 {
                let mut dot = 0.0_f64;
                let base = c * p;
                for j in 0..p {
                    dot += self.x[(i, j)] * theta[base + j];
                }
                logits[c + 1] = dot;
            }
            let lse = logsumexp(&logits);
            nll += lse - logits[yi];
        }
        if self.ridge > 0.0 {
            let pen: f64 = theta.iter().map(|&v| v * v).sum();
            nll += 0.5 * self.ridge * pen;
        }
        Ok(nll)
    }
}

impl DiffObjective for MnLogitObj<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_classes - 1;
        grad.fill(0.0);

        let mut nll = 0.0_f64;
        let mut logits = vec![0.0_f64; self.n_classes];

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            logits[0] = 0.0;
            for c in 0..km1 {
                let mut dot = 0.0_f64;
                let base = c * p;
                for j in 0..p {
                    dot += self.x[(i, j)] * theta[base + j];
                }
                logits[c + 1] = dot;
            }
            let lse = logsumexp(&logits);
            nll += lse - logits[yi];

            for c in 0..km1 {
                let prob = (logits[c + 1] - lse).exp();
                let target = if yi == c + 1 { 1.0 } else { 0.0 };
                let diff = prob - target;
                let base = c * p;
                for j in 0..p {
                    grad[base + j] += diff * self.x[(i, j)];
                }
            }
        }
        if self.ridge > 0.0 {
            let mut pen = 0.0_f64;
            for (g, &t) in grad.iter_mut().zip(theta.iter()) {
                pen += t * t;
                *g += self.ridge * t;
            }
            nll += 0.5 * self.ridge * pen;
        }
        Ok(nll)
    }
}

impl TwiceDiffObjective for MnLogitObj<'_> {
    fn hessian(&self, theta: &[f64]) -> SoResult<Mat<f64>> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_classes - 1;
        let dim = km1 * p;
        let mut hess = Mat::<f64>::zeros(dim, dim);
        let mut logits = vec![0.0_f64; self.n_classes];
        let mut probs = vec![0.0_f64; km1];

        for i in 0..n {
            logits[0] = 0.0;
            for c in 0..km1 {
                let mut dot = 0.0_f64;
                let base = c * p;
                for j in 0..p {
                    dot += self.x[(i, j)] * theta[base + j];
                }
                logits[c + 1] = dot;
            }
            let lse = logsumexp(&logits);
            for (prob, &lg) in probs.iter_mut().zip(logits[1..].iter()) {
                *prob = (lg - lse).exp();
            }

            for c in 0..km1 {
                let pc = probs[c];
                for (d, &pd) in probs.iter().enumerate().take(km1).skip(c) {
                    let w = if c == d { pc * (1.0 - pc) } else { -pc * pd };
                    let row_off = c * p;
                    let col_off = d * p;
                    for a in 0..p {
                        let wxa = w * self.x[(i, a)];
                        for b in 0..p {
                            let val = wxa * self.x[(i, b)];
                            hess[(row_off + a, col_off + b)] += val;
                            if c != d {
                                hess[(col_off + b, row_off + a)] += val;
                            }
                        }
                    }
                }
            }
        }
        if self.ridge > 0.0 {
            for k in 0..dim {
                hess[(k, k)] += self.ridge;
            }
        }
        symmetrize(&mut hess);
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
        let km1 = k - 1;
        let mut out = Mat::<f64>::zeros(n, k);
        let mut logits = vec![0.0_f64; k];
        for i in 0..n {
            logits[0] = 0.0;
            for c in 0..km1 {
                let mut dot = 0.0_f64;
                for j in 0..p {
                    dot += x_new[(i, j)] * self.coefficients[(c, j)];
                }
                logits[c + 1] = dot;
            }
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
    let max_r = residuals.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
    if max_r == 0.0 || !max_r.is_finite() {
        return 0.0;
    }
    let s = so_linalg::exact_pow2_scale(max_r);
    let ss: f64 = residuals.iter().map(|&r| (r / s).powi(2)).sum();
    s * (ss / (residuals.len() as f64)).sqrt()
}

/// Compute minimum relative eigenvalue of `h_final` whitened by the diagonal of null
/// information `h_null`, detecting complete/quasi-complete separation curvature collapse.
fn min_relative_fisher_eig(h_null: MatRef<'_, f64>, h_final: MatRef<'_, f64>) -> Option<f64> {
    let d = h_null.nrows();
    if d == 0 || h_null.ncols() != d || h_final.nrows() != d || h_final.ncols() != d {
        return None;
    }
    let mut inv_sqrt = Vec::with_capacity(d);
    for j in 0..d {
        let dj = h_null[(j, j)];
        if !dj.is_finite() || dj <= 0.0 {
            return None;
        }
        inv_sqrt.push(1.0 / dj.sqrt());
    }
    let rel = Mat::from_fn(d, d, |i, j| {
        0.5 * (h_final[(i, j)] + h_final[(j, i)]) * inv_sqrt[i] * inv_sqrt[j]
    });
    if so_linalg::validate_finite_mat("rel", rel.as_ref()).is_err() {
        return None;
    }
    SymEigSolver::factor(rel.as_ref())
        .ok()
        .map(|eig| eig.eigenvalues()[0])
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
    symmetrize(&mut out);
    Ok(out)
}

/// Solve strictly convex Multinomial Logit via damped exact Newton–Raphson (with Armijo line
/// search and adaptive Cholesky damping), falling back to Trust-Region NCG / L-BFGS if needed.
fn solve_mnlogit_objective(
    obj: &MnLogitObj<'_>,
    x0: &[f64],
    config: &DiscreteConfig,
) -> SoResult<(Vec<f64>, bool, usize)> {
    let dim = x0.len();
    let mut theta = x0.to_vec();
    let mut grad = vec![0.0_f64; dim];
    let mut converged = false;
    let mut iters = 0usize;

    if dim <= 250 {
        let mut f = obj.value_and_grad(&theta, &mut grad)?;
        for iter in 0..config.optim.max_iter {
            let gnorm = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
            if gnorm <= config.optim.grad_tol {
                converged = true;
                iters = iter;
                break;
            }
            iters = iter + 1;

            let hess = obj.hessian(&theta)?;
            let neg_grad: Vec<f64> = grad.iter().map(|&g| -g).collect();
            let mut step_opt: Option<Vec<f64>> = None;
            for &damp in &[0.0_f64, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0] {
                let mut h_try = hess.clone();
                if damp > 0.0 {
                    for k in 0..dim {
                        h_try[(k, k)] += damp;
                    }
                }
                if let Ok(chol) = CholeskySolver::factor(h_try.as_ref())
                    && let Ok(col) = chol.solve(col_ref_from_slice(&neg_grad))
                {
                    let d = col_to_vec(col.as_ref());
                    if d.iter().all(|v| v.is_finite()) {
                        step_opt = Some(d);
                        break;
                    }
                }
            }
            let Some(dir) = step_opt else {
                break;
            };
            let g_dot_d: f64 = grad.iter().zip(dir.iter()).map(|(&g, &d)| g * d).sum();
            if !g_dot_d.is_finite() || g_dot_d >= 0.0 {
                break;
            }

            let mut alpha = 1.0_f64;
            let mut accepted = None;
            let mut cand = vec![0.0_f64; dim];
            for _ in 0..30 {
                for ((c_slot, &t), &d) in cand.iter_mut().zip(theta.iter()).zip(dir.iter()) {
                    *c_slot = t + alpha * d;
                }
                if let Ok(f_try) = obj.value(&cand)
                    && f_try.is_finite()
                    && f_try <= f + 1e-4 * alpha * g_dot_d
                {
                    accepted = Some(f_try);
                    break;
                }
                alpha *= 0.5;
            }
            if accepted.is_none() {
                break;
            }

            let step_norm = dir
                .iter()
                .fold(0.0_f64, |acc, &d| acc.max((alpha * d).abs()));
            theta.copy_from_slice(&cand);
            f = obj.value_and_grad(&theta, &mut grad)?;
            let gnorm_new = grad.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
            let theta_norm = theta.iter().fold(1.0_f64, |acc, &t| acc.max(t.abs()));
            if gnorm_new <= config.optim.grad_tol
                || (step_norm <= config.optim.x_tol * theta_norm
                    && gnorm_new <= config.optim.grad_tol * 100.0)
            {
                converged = true;
                break;
            }
        }
    }

    if converged {
        return Ok((theta, true, iters));
    }

    // Fallback refinement from best Newton iterate via Trust-Region NCG then L-BFGS.
    let tr_cfg = TrustRegionConfig {
        optim: config.optim.clone(),
        ..TrustRegionConfig::default()
    };
    let res = match minimize_trust_region_ncg(obj, &theta, &tr_cfg) {
        Ok(r) if r.converged => r,
        Ok(r) => {
            let lbfgs = minimize_lbfgs(obj, &r.x, &config.lbfgs_config())?;
            if lbfgs.value <= r.value { lbfgs } else { r }
        }
        Err(_) => minimize_lbfgs(obj, &theta, &config.lbfgs_config())?,
    };
    Ok((res.x, res.converged, iters + res.iterations))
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

        let std_obj = MnLogitObj {
            x: x_std.as_ref(),
            y: y_classes,
            n_classes,
            ridge: 0.0,
        };
        let (theta_std, conv_std, iters_std) =
            solve_mnlogit_objective(&std_obj, &theta_std0, config)?;
        let theta_unstd = apply_block_j1(j1.as_ref(), &theta_std, km1, p)?;

        let (theta_final, converged, iterations, vcov) = if config.ridge == 0.0 {
            let hess_null = std_obj.hessian(&theta_std0)?;
            let hess_std = std_obj.hessian(&theta_std)?;
            let max_abs_theta = theta_std.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let min_rel = min_relative_fisher_eig(hess_null.as_ref(), hess_std.as_ref());
            let sep_collapsed = min_rel.is_none_or(|ev| !ev.is_finite() || ev <= 1e-6)
                && (max_abs_theta >= 10.0 || !conv_std);
            if sep_collapsed {
                return Err(SoError::NumericalInstability(
                    "MultinomialLogit::fit: complete or quasi-complete separation detected"
                        .to_owned(),
                ));
            }
            let vcov_std = invert_symmetric_matrix(hess_std.as_ref()).map_err(|err| {
                if max_abs_theta >= 10.0 || !conv_std {
                    SoError::NumericalInstability(
                        "MultinomialLogit::fit: complete or quasi-complete separation caused singular Fisher information"
                            .to_owned(),
                    )
                } else {
                    err
                }
            })?;
            if !conv_std {
                let mut g_end = vec![0.0_f64; dim];
                let _ = std_obj.value_and_grad(&theta_std, &mut g_end);
                let gnorm = g_end.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
                return Err(SoError::ConvergenceFailure {
                    algorithm: "MultinomialLogit".to_owned(),
                    iterations: iters_std,
                    detail: format!(
                        "failed to converge within {} iterations (grad_inf = {gnorm:.3e})",
                        config.optim.max_iter
                    ),
                });
            }
            let vcov_orig = apply_block_j1_vcov(j1.as_ref(), vcov_std.as_ref(), km1, p)?;
            (theta_unstd, conv_std, iters_std, vcov_orig)
        } else {
            let pen_obj = MnLogitObj {
                x,
                y: y_classes,
                n_classes,
                ridge: config.ridge,
            };
            let (theta_pen, conv_pen, iters_pen) =
                solve_mnlogit_objective(&pen_obj, &theta_unstd, config)?;
            if !conv_pen {
                let mut g_end = vec![0.0_f64; dim];
                let _ = pen_obj.value_and_grad(&theta_pen, &mut g_end);
                let gnorm = g_end.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
                return Err(SoError::ConvergenceFailure {
                    algorithm: "MultinomialLogit".to_owned(),
                    iterations: iters_pen,
                    detail: format!(
                        "failed to converge within {} iterations (grad_inf = {gnorm:.3e})",
                        config.optim.max_iter
                    ),
                });
            }
            let hess = pen_obj.hessian(&theta_pen)?;
            let vcov_pen = invert_symmetric_matrix(hess.as_ref())?;
            (theta_pen, conv_pen, iters_pen, vcov_pen)
        };

        let se_flat = std_errors_from_vcov(vcov.as_ref());
        let (z_flat, p_flat, _) = normal_inference(&theta_final, &se_flat, config.alpha)?;

        let coefficients = Mat::from_fn(km1, p, |c, j| theta_final[c * p + j]);
        let std_errors = Mat::from_fn(km1, p, |c, j| se_flat[c * p + j]);
        let z_values = Mat::from_fn(km1, p, |c, j| z_flat[c * p + j]);
        let p_values = Mat::from_fn(km1, p, |c, j| p_flat[c * p + j]);

        // Unpenalized log-likelihood for AIC/BIC/McFadden R^2.
        let unpen_obj = MnLogitObj {
            x,
            y: y_classes,
            n_classes,
            ridge: 0.0,
        };
        let ll = -unpen_obj.value(&theta_final)?;
        let nf = n as f64;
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
    fn eval_from_beta_alpha(&self, beta: &[f64], alpha: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let km1 = self.n_levels - 1;
        let mut nll = so_special::NeumaierSum::new();
        let mut g_beta = vec![0.0_f64; p];
        let mut g_alpha = vec![0.0_f64; km1];

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut eta = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                eta += self.x[(i, j)] * bj;
            }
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

            let d_eta = (pdf_hi - pdf_lo) / prob;
            for (j, gb) in g_beta.iter_mut().enumerate() {
                *gb += d_eta * self.x[(i, j)];
            }
            if yi < km1 {
                g_alpha[yi] -= pdf_hi / prob;
            }
            if yi > 0 {
                g_alpha[yi - 1] += pdf_lo / prob;
            }
        }

        if self.ridge > 0.0 {
            for (gb, &bj) in g_beta.iter_mut().zip(beta.iter()) {
                nll.add(0.5 * self.ridge * bj * bj);
                *gb += self.ridge * bj;
            }
        }
        (nll.sum(), g_beta, g_alpha)
    }
}

impl ScalarObjective for OrderedUnconstrainedObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let p = self.x.ncols();
        let beta = &params[..p];
        let z_cut = &params[p..];
        let alpha = Bijector::Ordered.forward(z_cut)?;
        let (nll, _, _) = self.eval_from_beta_alpha(beta, &alpha);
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
        let (nll, g_beta, g_alpha) = self.eval_from_beta_alpha(beta, &alpha);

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
        let (nll, _, _) = self.inner.eval_from_beta_alpha(&params[..p], &params[p..]);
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

            let max_abs_beta = beta_std.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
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
            let shift: f64 = beta.iter().zip(means.iter()).map(|(&b, &m)| b * m).sum();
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
        let (nll, _, _) = unpen_obj.eval_from_beta_alpha(&beta, &cutpoints);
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

struct NegBinObj<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
}

impl ScalarObjective for NegBinObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let beta = &params[..p];
        let alpha = params[p].clamp(-40.0, 20.0).exp();
        let r = 1.0 / alpha;
        let mut nll = 0.0_f64;

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut eta = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                eta += self.x[(i, j)] * bj;
            }
            let eta_c = eta.clamp(-30.0, 30.0);
            let mu = eta_c.exp();
            let (ll_i, _) = nb2_log_pmf_and_ln_p0(yi, eta_c, mu, alpha, r);
            nll -= ll_i;
        }
        Ok(nll)
    }
}

impl DiffObjective for NegBinObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let beta = &params[..p];
        let alpha = params[p].clamp(-40.0, 20.0).exp();
        let r = 1.0 / alpha;
        grad.fill(0.0);
        let mut nll = 0.0_f64;

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut eta = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                eta += self.x[(i, j)] * bj;
            }
            let eta_c = eta.clamp(-30.0, 30.0);
            let mu = eta_c.exp();
            let (ll_i, _) = nb2_log_pmf_and_ln_p0(yi, eta_c, mu, alpha, r);
            nll -= ll_i;

            let score_eta = (yi - mu) / (1.0 + alpha * mu);
            for (j, slot) in grad[..p].iter_mut().enumerate() {
                *slot -= score_eta * self.x[(i, j)];
            }
            let (r2_g_r, _) = nb2_neg_dalpha_terms(yi, mu, alpha, r);
            grad[p] += alpha * r2_g_r;
        }
        Ok(nll)
    }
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
    /// Whether L-BFGS-B converged.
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

/// Joint NB2 Negative Binomial MLE estimator via box-constrained L-BFGS-B (`minimize_lbfgs_b`).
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

        // Standardize predictors so L-BFGS-B and observed Hessian are scale-invariant.
        let (x_std, j1, _) = standardize_design(x)?;

        // Warm-start beta from Poisson GLM and alpha from method of moments.
        let pois = GlmModel::fit(x_std.as_ref(), y, &GlmConfig::new(GlmFamily::Poisson), None)?;
        let mut mom_num = 0.0_f64;
        let mut mom_den = 0.0_f64;
        for (&yi, &mi) in y.iter().zip(pois.mu.iter()) {
            mom_num += (yi - mi).powi(2) - mi;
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

        let mut bound_pairs = vec![(None, None); p];
        bound_pairs.push((Some(-28.0), Some(12.0)));
        let bounds = Bounds::new(bound_pairs)?;

        let obj = NegBinObj {
            x: x_std.as_ref(),
            y,
        };
        let res = minimize_lbfgs_b(&obj, &x0, &bounds, &config.lbfgs_config())?;
        if !res.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "NegBinModel".to_owned(),
                iterations: res.iterations,
                detail: format!(
                    "failed to converge within {} iterations (grad_norm = {:.3e})",
                    config.optim.max_iter, res.grad_norm
                ),
            });
        }
        let beta_std = &res.x[..p];
        let phi_hat = res.x[p];
        if phi_hat <= -25.0 {
            return Err(SoError::NumericalInstability(
                "NegBinModel::fit: NB2 overdispersion collapsed to Poisson boundary (alpha -> 0)"
                    .to_owned(),
            ));
        }
        let alpha = phi_hat.exp();

        let fd = FiniteDiffObjective::new(&obj).with_richardson_hessian(true);
        let hess_std = fd.hessian(&res.x)?;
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

        let ll = -res.value;
        let n_params = (p + 1) as f64;
        let aic = -2.0 * ll + 2.0 * n_params;
        let bic = -2.0 * ll + (n as f64).ln() * n_params;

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
            converged: res.converged,
            iterations: res.iterations,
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

struct ZeroInflatedObj<'a> {
    x_count: MatRef<'a, f64>,
    x_inflate: MatRef<'a, f64>,
    y: &'a [f64],
    kind: ZeroInflatedKind,
    ridge: f64,
}

impl ZeroInflatedObj<'_> {
    fn obs_log_likelihoods(&self, params: &[f64]) -> Vec<f64> {
        let n = self.x_count.nrows();
        let pc = self.x_count.ncols();
        let pz = self.x_inflate.ncols();
        let beta = &params[..pc];
        let gamma = &params[pc..pc + pz];
        let alpha = match self.kind {
            ZeroInflatedKind::Zip => 0.0,
            ZeroInflatedKind::Zinb => params[pc + pz].clamp(-40.0, 20.0).exp(),
        };
        let mut lls = Vec::with_capacity(n);

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut eta_c = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                eta_c += self.x_count[(i, j)] * bj;
            }
            let eta_c_clamped = eta_c.clamp(-25.0, 25.0);
            let mu = eta_c_clamped.exp();
            let mut eta_z = 0.0_f64;
            for (j, &gj) in gamma.iter().enumerate() {
                eta_z += self.x_inflate[(i, j)] * gj;
            }
            let ln_pi = -softplus(-eta_z);
            let ln_1m_pi = -softplus(eta_z);

            let ll_i = if yi == 0.0 {
                let ln_p0 = match self.kind {
                    ZeroInflatedKind::Zip => -mu,
                    ZeroInflatedKind::Zinb => {
                        let r = 1.0 / alpha;
                        -r * (alpha * mu).ln_1p()
                    }
                };
                logaddexp(ln_pi, ln_1m_pi + ln_p0)
            } else {
                let ln_cnt = match self.kind {
                    ZeroInflatedKind::Zip => yi * eta_c_clamped - mu - lgamma(yi + 1.0),
                    ZeroInflatedKind::Zinb => {
                        let r = 1.0 / alpha;
                        nb2_log_pmf_and_ln_p0(yi, eta_c_clamped, mu, alpha, r).0
                    }
                };
                ln_1m_pi + ln_cnt
            };
            lls.push(ll_i);
        }
        lls
    }
}

impl ScalarObjective for ZeroInflatedObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let lls = self.obs_log_likelihoods(params);
        let mut nll: f64 = -lls.iter().sum::<f64>();
        if self.ridge > 0.0 {
            let pc = self.x_count.ncols();
            let pz = self.x_inflate.ncols();
            let pen: f64 = params[..pc + pz].iter().map(|&v| v * v).sum();
            nll += 0.5 * self.ridge * pen;
        }
        Ok(nll)
    }
}

impl DiffObjective for ZeroInflatedObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.x_count.nrows();
        let pc = self.x_count.ncols();
        let pz = self.x_inflate.ncols();
        let beta = &params[..pc];
        let gamma = &params[pc..pc + pz];
        let alpha = match self.kind {
            ZeroInflatedKind::Zip => 0.0,
            ZeroInflatedKind::Zinb => params[pc + pz].clamp(-40.0, 20.0).exp(),
        };
        grad.fill(0.0);
        let mut nll = 0.0_f64;

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut eta_c = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                eta_c += self.x_count[(i, j)] * bj;
            }
            let eta_c_clamped = eta_c.clamp(-25.0, 25.0);
            let mu = eta_c_clamped.exp();

            let mut eta_z = 0.0_f64;
            for (j, &gj) in gamma.iter().enumerate() {
                eta_z += self.x_inflate[(i, j)] * gj;
            }
            let pi = expit(eta_z);
            let ln_pi = -softplus(-eta_z);
            let ln_1m_pi = -softplus(eta_z);

            if yi == 0.0 {
                let (ln_p0, dlnp0_deta_c, neg_dlnp0_da) = match self.kind {
                    ZeroInflatedKind::Zip => (-mu, -mu, 0.0),
                    ZeroInflatedKind::Zinb => {
                        let r = 1.0 / alpha;
                        let lp0 = -r * (alpha * mu).ln_1p();
                        let dl_ec = -mu / (1.0 + alpha * mu);
                        let (_, r2_dlnp0_dr) = nb2_neg_dalpha_terms(0.0, mu, alpha, r);
                        (lp0, dl_ec, r2_dlnp0_dr)
                    }
                };
                let ln_tot = logaddexp(ln_pi, ln_1m_pi + ln_p0);
                nll -= ln_tot;

                // Posterior weight on structural zero vs count zero.
                let w_struct = (ln_pi - ln_tot).exp();
                let w_cnt = (ln_1m_pi + ln_p0 - ln_tot).exp();

                // d(ll)/d(eta_z) = w_struct * (1 - pi) - w_cnt * pi = w_struct - pi.
                let d_ez = w_struct - pi;
                for (j, slot) in grad[pc..pc + pz].iter_mut().enumerate() {
                    *slot -= d_ez * self.x_inflate[(i, j)];
                }
                let d_ec = w_cnt * dlnp0_deta_c;
                for (j, slot) in grad[..pc].iter_mut().enumerate() {
                    *slot -= d_ec * self.x_count[(i, j)];
                }
                if matches!(self.kind, ZeroInflatedKind::Zinb) {
                    grad[pc + pz] += alpha * w_cnt * neg_dlnp0_da;
                }
            } else {
                let (ln_cnt, d_ec, neg_d_da) = match self.kind {
                    ZeroInflatedKind::Zip => {
                        (yi * eta_c_clamped - mu - lgamma(yi + 1.0), yi - mu, 0.0)
                    }
                    ZeroInflatedKind::Zinb => {
                        let r = 1.0 / alpha;
                        let (lc, _) = nb2_log_pmf_and_ln_p0(yi, eta_c_clamped, mu, alpha, r);
                        let dec = (yi - mu) / (1.0 + alpha * mu);
                        let (r2_g_r, _) = nb2_neg_dalpha_terms(yi, mu, alpha, r);
                        (lc, dec, r2_g_r)
                    }
                };
                nll -= ln_1m_pi + ln_cnt;

                // d(ln(1 - pi))/d(eta_z) = -pi.
                for (j, slot) in grad[pc..pc + pz].iter_mut().enumerate() {
                    *slot += pi * self.x_inflate[(i, j)];
                }
                for (j, slot) in grad[..pc].iter_mut().enumerate() {
                    *slot -= d_ec * self.x_count[(i, j)];
                }
                if matches!(self.kind, ZeroInflatedKind::Zinb) {
                    grad[pc + pz] += alpha * neg_d_da;
                }
            }
        }

        if self.ridge > 0.0 {
            for (g, &t) in grad[..pc + pz].iter_mut().zip(params[..pc + pz].iter()) {
                nll += 0.5 * self.ridge * t * t;
                *g += self.ridge * t;
            }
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
    /// Whether L-BFGS-B converged.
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
    /// Fit a Zero-Inflated count model (`Zip` or `Zinb`) via L-BFGS-B with exact analytic gradient
    /// and compute the Vuong (1989) closeness test against the standard count model.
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

        let (x_c_opt, jc_opt, x_z_opt, jz_opt) = if config.ridge == 0.0 {
            let (xc_std, jc, _) = standardize_design(x_count)?;
            let (xz_std, jz, _) = standardize_design(x_inflate)?;
            (Some(xc_std), Some(jc), Some(xz_std), Some(jz))
        } else {
            (None, None, None, None)
        };
        let x_c_work = x_c_opt.as_ref().map_or(x_count, Mat::as_ref);
        let x_z_work = x_z_opt.as_ref().map_or(x_inflate, Mat::as_ref);

        // Warm-start count component from standard Poisson/NB2 and inflate component from zero fraction.
        let (beta0, alpha0, std_obs_ll): (Vec<f64>, Option<f64>, Vec<f64>) = match kind {
            ZeroInflatedKind::Zip => {
                let pois = GlmModel::fit(x_c_work, y, &GlmConfig::new(GlmFamily::Poisson), None)?;
                let obs_ll: Vec<f64> = y
                    .iter()
                    .zip(pois.mu.iter())
                    .map(|(&yi, &mi)| yi * mi.max(1e-15).ln() - mi - lgamma(yi + 1.0))
                    .collect();
                (pois.coefficients, None, obs_ll)
            }
            ZeroInflatedKind::Zinb => {
                if let Ok(nb) = NegBinModel::fit(x_c_work, y, config) {
                    let eta_nb = mat_vec_mul(x_c_work, &nb.coefficients)?;
                    let r = 1.0 / nb.alpha.max(1e-15);
                    let obs_ll: Vec<f64> = y
                        .iter()
                        .zip(eta_nb.iter())
                        .map(|(&yi, &ec)| {
                            let ec_c = ec.clamp(-25.0, 25.0);
                            let mi = ec_c.exp();
                            nb2_log_pmf_and_ln_p0(yi, ec_c, mi, nb.alpha.max(1e-15), r).0
                        })
                        .collect();
                    (nb.coefficients, Some(nb.alpha), obs_ll)
                } else {
                    let pois =
                        GlmModel::fit(x_c_work, y, &GlmConfig::new(GlmFamily::Poisson), None)?;
                    let obs_ll: Vec<f64> = y
                        .iter()
                        .zip(pois.mu.iter())
                        .map(|(&yi, &mi)| yi * mi.max(1e-15).ln() - mi - lgamma(yi + 1.0))
                        .collect();
                    (pois.coefficients, Some(0.1), obs_ll)
                }
            }
        };

        let dim = pc + pz + usize::from(matches!(kind, ZeroInflatedKind::Zinb));
        let mut x0 = Vec::with_capacity(dim);
        x0.extend_from_slice(&beta0);
        x0.extend(std::iter::repeat_n(0.0_f64, pz));
        if let Some(a0) = alpha0 {
            x0.push(a0.clamp(0.05, 50.0).ln());
        }

        let mut bound_pairs = vec![(None, None); pc + pz];
        if matches!(kind, ZeroInflatedKind::Zinb) {
            bound_pairs.push((Some(-28.0), Some(12.0)));
        }
        let bounds = Bounds::new(bound_pairs)?;

        let obj = ZeroInflatedObj {
            x_count: x_c_work,
            x_inflate: x_z_work,
            y,
            kind,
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

        let beta_work = &res.x[..pc];
        let gamma_work = &res.x[pc..pc + pz];
        let (alpha, phi_opt) = if matches!(kind, ZeroInflatedKind::Zinb) {
            let phi = res.x[pc + pz];
            (Some(phi.exp()), Some(phi))
        } else {
            (None, None)
        };
        if phi_opt.is_some_and(|phi| phi <= -25.0) {
            return Err(SoError::NumericalInstability(
                "ZeroInflatedModel::fit: NB2 overdispersion collapsed to Poisson boundary (alpha -> 0)"
                    .to_owned(),
            ));
        }

        let fd = FiniteDiffObjective::new(&obj).with_richardson_hessian(true);
        let hess_work = fd.hessian(&res.x)?;
        let vcov_work = invert_symmetric_matrix(hess_work.as_ref())?;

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
        if let Some(a_hat) = alpha {
            j_full[(pc + pz, pc + pz)] = a_hat;
        }
        let vcov = transform_vcov(j_full.as_ref(), vcov_work.as_ref())?;
        let all_se = std_errors_from_vcov(vcov.as_ref());
        let count_std_errors = all_se[..pc].to_vec();
        let inflate_std_errors = all_se[pc..pc + pz].to_vec();

        let zi_obs_ll = obj.obs_log_likelihoods(&res.x);
        let ll: f64 = zi_obs_ll.iter().sum();

        // Vuong (1989) closeness test statistic comparing ZI vs standard count model.
        let m_diff: Vec<f64> = zi_obs_ll
            .iter()
            .zip(std_obs_ll.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let nf = n as f64;
        let m_bar = m_diff.iter().sum::<f64>() / nf;
        let m_var = m_diff.iter().map(|&d| (d - m_bar).powi(2)).sum::<f64>() / nf;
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
            alpha,
            count_std_errors,
            inflate_std_errors,
            vcov,
            log_likelihood: ll,
            vuong_stat,
            vuong_p_value,
            aic,
            bic,
            converged: res.converged,
            iterations: res.iterations,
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

/// Cancellation-free NB2 log-PMF and $\ln P(Y = 0)$ for positive count $y > 0$,
/// linear predictor $\eta = \ln\mu$, and dispersion $\alpha = 1/r > 0$.
#[inline]
fn nb2_log_pmf_and_ln_p0(y: f64, eta: f64, mu: f64, alpha: f64, r: f64) -> (f64, f64) {
    let u = alpha * mu;
    let ln1p_u = u.ln_1p();
    let ln_p0 = -r * ln1p_u;
    let ln_cnt = if y.fract() == 0.0 && (0.0..=10_000.0).contains(&y) {
        let y_int = y as usize;
        let mut sum_poch = 0.0_f64;
        for k in 0..y_int {
            sum_poch += (alpha * (k as f64)).ln_1p();
        }
        sum_poch - lgamma(y + 1.0) + y * eta - (y + r) * ln1p_u
    } else {
        let ln_mu_over_rp_mu = if mu >= r {
            -(r / mu).ln_1p()
        } else {
            eta - r.ln() - ln1p_u
        };
        lgamma(y + r) - lgamma(r) - lgamma(y + 1.0) + ln_p0 + y * ln_mu_over_rp_mu
    };
    (ln_cnt, ln_p0)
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
        let mut nll = 0.0_f64;

        for (i, &yi) in self.y_pos.iter().enumerate().take(n) {
            let mut eta = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                eta += self.x_pos[(i, j)] * bj;
            }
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
        grad.fill(0.0);
        let mut nll = 0.0_f64;

        for (i, &yi) in self.y_pos.iter().enumerate().take(n) {
            let mut eta = 0.0_f64;
            for (j, &bj) in beta.iter().enumerate() {
                eta += self.x_pos[(i, j)] * bj;
            }
            let eta_c = eta.clamp(-25.0, 25.0);
            let mu = eta_c.exp();

            match self.kind {
                HurdleKind::Poisson => {
                    let ln_cnt = yi * eta_c - mu - lgamma(yi + 1.0);
                    let ln_om_p0 = log1mexp(-mu);
                    nll -= ln_cnt - ln_om_p0;

                    let p0_over_om = mu.exp_m1().recip();
                    let d_eta = (yi - mu) - mu * p0_over_om;
                    for (j, slot) in grad[..p].iter_mut().enumerate() {
                        *slot -= d_eta * self.x_pos[(i, j)];
                    }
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
                    for (j, slot) in grad[..p].iter_mut().enumerate() {
                        *slot -= d_eta * self.x_pos[(i, j)];
                    }

                    let (r2_g_r, r2_dlnp0_dr) = nb2_neg_dalpha_terms(yi, mu, alpha, r);
                    grad[p] += alpha * (r2_g_r + p0_over_om * r2_dlnp0_dr);
                }
            }
        }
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
        let mut nll = 0.0_f64;

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut xg = 0.0_f64;
            for (j, &gj) in gamma.iter().enumerate() {
                xg += self.x[(i, j)] * gj;
            }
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
        grad.fill(0.0);
        let mut nll = 0.0_f64;

        for (i, &yi) in self.y.iter().enumerate().take(n) {
            let mut xg = 0.0_f64;
            for (j, &gj) in gamma.iter().enumerate() {
                xg += self.x[(i, j)] * gj;
            }
            if self.censor_flags[i] < 0 {
                let lo = self.lower.unwrap_or(yi);
                let a = h * lo - xg;
                nll -= log_ndtr(a);
                let imr = inverse_mills_ratio(a);
                // d(-ln Phi(a))/da = -imr; da/dgamma = -x, da/dh = lo.
                for (j, slot) in grad[..p].iter_mut().enumerate() {
                    *slot += imr * self.x[(i, j)];
                }
                grad[p] -= imr * lo;
            } else if self.censor_flags[i] > 0 {
                let hi = self.upper.unwrap_or(yi);
                let b = h * hi - xg;
                nll -= log_norm_sf(b);
                let umr = upper_mills_ratio(b);
                // d(-ln (1 - Phi(b)))/db = +umr; db/dgamma = -x, db/dh = hi.
                for (j, slot) in grad[..p].iter_mut().enumerate() {
                    *slot -= umr * self.x[(i, j)];
                }
                grad[p] += umr * hi;
            } else {
                let z = h * yi - xg;
                nll -= ln_h - HALF_LN_2PI - 0.5 * z * z;
                // d(0.5 z^2 - ln h)/dgamma = -z x; /dh = z y - 1/h.
                for (j, slot) in grad[..p].iter_mut().enumerate() {
                    *slot -= z * self.x[(i, j)];
                }
                grad[p] += z * yi - inv_h;
            }
        }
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
        let max_abs_y = y.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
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
        let mut imr = Vec::with_capacity(n1);
        let mut delta = Vec::with_capacity(n1);
        for &idx in &sel_idx {
            let mut zg = 0.0_f64;
            for j in 0..m {
                zg += z_select[(idx, j)] * gamma[j];
            }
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
        let mut w_d_w = Mat::<f64>::zeros(p + 1, p + 1);
        for (r, &del_r) in delta.iter().enumerate() {
            let d_r = (1.0 - rho2 * del_r).max(1e-12);
            for a in 0..(p + 1) {
                let d_wa = d_r * w_mat[(r, a)];
                for b in a..(p + 1) {
                    let val = d_wa * w_mat[(r, b)];
                    w_d_w[(a, b)] += val;
                    if a != b {
                        w_d_w[(b, a)] += val;
                    }
                }
            }
        }

        let delta_z1 = Mat::from_fn(n1, m, |r, j| delta[r] * z_select[(sel_idx[r], j)]);
        let wt_dz = mat_mul(w_mat.as_ref().transpose(), delta_z1.as_ref())?;
        let wt_dz_vg = mat_mul(wt_dz.as_ref(), v_gamma.as_ref())?;
        let q_mat = mat_mul_t(wt_dz_vg.as_ref(), wt_dz.as_ref())?;

        let inner = Mat::from_fn(p + 1, p + 1, |i, j| w_d_w[(i, j)] + rho2 * q_mat[(i, j)]);
        let tmp = mat_mul(wtw_inv.as_ref(), inner.as_ref())?;
        let mut vcov = mat_mul_t(tmp.as_ref(), wtw_inv.as_ref())?;
        for j in 0..(p + 1) {
            for i in 0..(p + 1) {
                vcov[(i, j)] *= sigma2;
            }
        }
        symmetrize(&mut vcov);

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
