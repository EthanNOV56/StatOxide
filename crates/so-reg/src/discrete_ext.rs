//! Extended Discrete Choice Models: Nested Logit (`NestedLogitModel`) and
//! Mixed / Random-Parameters Logit (`MixedLogitModel`) (Train 2009; R `mlogit` parity).
//!
//! - [`NestedLogitModel`]: Exact log-sum-exp inclusive-value MLE with singleton-nest
//!   identifiability guard ($\lambda_k \equiv 1$ whenever $|B_k| = 1$), exact shift-invariant
//!   Shannon-entropy analytical gradients, `#295 #4` $\tau_k = \ln\lambda_k \in \[-6, 6\]$ bounds,
//!   Hessian & Huber–White sandwich VCOVs, RUM consistency diagnostics, per-nest Wald IIA tests,
//!   and LR test against conditional MNL.
//! - [`MixedLogitModel`]: Panel & cross-sectional Train (2009) Simulated Maximum Likelihood
//!   powered by a self-contained prime-base Halton QMC generator (zero `so-stats` dependency),
//!   `Normal` / `LogNormal` / `Triangular` random coefficients (independent or correlated
//!   Cholesky $L$), underflow-proof log-space panel probabilities & exact analytical gradients
//!   parallelized over individuals via Rayon, posterior individual conditional means & SDs, and
//!   exact fixed-price (Delta-method) / random-price (simulated) Willingness-To-Pay (`wtp`).

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, CoefficientRow, ConfInt, ConfigBuilder, FitDiagnostics, HypothesisTest,
    PostEstimable, Predictable, SoError, SoResult, SoRng, SummaryTable, TabularFit, VcovKind,
    WeightKind,
};
use so_dist::{ChiSquared, ContinuousDist};
use so_infer::HypothesisTarget;
use so_linalg::{
    Mat, MatRef, Par, SymEigSolver, mat_mul, mat_mul_t, mat_to_row_major, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs,
    minimize_lbfgs_b,
};
use so_special::{logsumexp, norm_ppf};

use crate::utils::{
    CoefTableInput, build_summary_table, invert_symmetric_matrix, normal_inference, quad_form,
    quantile_type7, resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize,
    two_sided_normal_p,
};

// ============================================================================
// 1. Shared Conditional-MNL Warm-Start & Analytic-Grad Hessian Helpers
// ============================================================================

/// Compute the observed negative Hessian $H = -\nabla^2 \ell(\hat{\theta})$ from an exact
/// analytical gradient of the average negative log-likelihood $f(\theta) = -\frac{1}{N}\ell(\theta)$,
/// multiplying by `n_scale` ($N$) so $H = -\nabla^2 \ell(\hat{\theta})$.
fn numeric_hessian_from_grad<F: DiffObjective + ?Sized>(
    obj: &F,
    theta: &[f64],
    n_scale: f64,
) -> SoResult<Mat<f64>> {
    let d = theta.len();
    let mut h = Mat::<f64>::zeros(d, d);
    let mut work = theta.to_vec();
    let mut g_plus = vec![0.0_f64; d];
    let mut g_minus = vec![0.0_f64; d];
    let eps_step = f64::EPSILON.cbrt();

    for j in 0..d {
        let tj = theta[j];
        let step = eps_step * tj.abs().max(1.0);
        let tp = tj + step;
        let tm = tj - step;
        let span = tp - tm;
        work[j] = tp;
        obj.value_and_grad(&work, &mut g_plus)?;
        work[j] = tm;
        obj.value_and_grad(&work, &mut g_minus)?;
        work[j] = tj;
        for i in 0..d {
            h[(i, j)] = n_scale * (g_plus[i] - g_minus[i]) / span;
        }
    }
    symmetrize(&mut h)?;
    Ok(h)
}

/// Invert a symmetric information matrix with strict SPD check and PSD pseudoinverse fallback.
fn safe_invert_info(h: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if let Ok(inv) = invert_symmetric_matrix(h) {
        return Ok(inv);
    }
    let eig = SymEigSolver::factor_with_par(h, Par::Seq)?;
    let (mut pinv, _) = eig.psd_pinv_with_rank(1e-10)?;
    symmetrize(&mut pinv)?;
    Ok(pinv)
}

/// Conditional MNL objective ($V_{nj} = x_{nj}^\top \beta$, stacked `(N*J) x p` design)
/// returning $-\frac{1}{N} \sum_n \ell_n(\beta)$ for warm-starting Nested & Mixed Logit.
struct CondMnlObj<'a> {
    x_rm: &'a [f64],
    choices: &'a [usize],
    n_obs: usize,
    n_alts: usize,
    p: usize,
}

impl ScalarObjective for CondMnlObj<'_> {
    fn value(&self, beta: &[f64]) -> SoResult<f64> {
        let mut g_dummy = vec![0.0_f64; self.p];
        self.value_and_grad(beta, &mut g_dummy)
    }
}

impl DiffObjective for CondMnlObj<'_> {
    fn value_and_grad(&self, beta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        grad.fill(0.0);
        let j_cnt = self.n_alts;
        let p = self.p;
        let mut v = vec![0.0_f64; j_cnt];
        let mut total_ll = 0.0_f64;

        for n in 0..self.n_obs {
            let base = n * j_cnt;
            for j in 0..j_cnt {
                let row = &self.x_rm[(base + j) * p..(base + j + 1) * p];
                let mut dot_vx = 0.0_f64;
                for k in 0..p {
                    dot_vx += row[k] * beta[k];
                }
                v[j] = dot_vx;
            }
            let lse = logsumexp(&v);
            let y_n = self.choices[n];
            total_ll += v[y_n] - lse;
            let row_y = &self.x_rm[(base + y_n) * p..(base + y_n + 1) * p];
            for k in 0..p {
                grad[k] -= row_y[k];
            }
            for j in 0..j_cnt {
                let prob = (v[j] - lse).exp();
                let row = &self.x_rm[(base + j) * p..(base + j + 1) * p];
                for k in 0..p {
                    grad[k] += prob * row[k];
                }
            }
        }
        let inv_n = 1.0 / (self.n_obs as f64);
        for g in grad.iter_mut() {
            *g *= inv_n;
        }
        Ok(-total_ll * inv_n)
    }
}

// ============================================================================
// 2. NestedLogitModel (McFadden 1978 / Train 2009 Ch. 4)
// ============================================================================

/// Configuration for [`NestedLogitModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NestedLogitConfig {
    /// Constrain all non-singleton nests to share one common dissimilarity parameter $\lambda > 0$
    /// (R `mlogit(..., un.nest.el = TRUE)`; default `false` estimates one $\lambda_k$ per non-singleton nest).
    pub single_lambda: bool,
    /// Optimizer configuration for L-BFGS-B MLE.
    pub optim: OptimConfig,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for NestedLogitConfig {
    fn default() -> Self {
        Self {
            single_lambda: false,
            optim: OptimConfig {
                max_iter: 400,
                grad_tol: 1e-9,
                f_tol: 1e-13,
                x_tol: 1e-13,
            },
            alpha: 0.05,
        }
    }
}

impl NestedLogitConfig {
    /// Create a fluent [`NestedLogitConfigBuilder`].
    #[must_use]
    pub fn builder() -> NestedLogitConfigBuilder {
        NestedLogitConfigBuilder::default()
    }

    /// Validate configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid optimizer settings or `alpha`.
    pub fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NestedLogitConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`NestedLogitConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NestedLogitConfigBuilder {
    config: NestedLogitConfig,
}

impl NestedLogitConfigBuilder {
    /// Share one common dissimilarity parameter $\lambda$ across all non-singleton nests.
    #[must_use]
    pub const fn with_single_lambda(mut self, single_lambda: bool) -> Self {
        self.config.single_lambda = single_lambda;
        self
    }

    /// Override optimizer convergence settings.
    #[must_use]
    pub const fn with_optim(mut self, optim: OptimConfig) -> Self {
        self.config.optim = optim;
        self
    }

    /// Set confidence-interval significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }
}

impl ConfigBuilder for NestedLogitConfigBuilder {
    type Config = NestedLogitConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Per-nest Wald IIA diagnostic testing $H_0: \lambda_k = 1$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NestIiaDiagnostic {
    /// Nest index $k$ (or `0` for shared `single_lambda`).
    pub nest_index: usize,
    /// Parameter label (`"iv_nest_k"` or `"iv_shared"`).
    pub label: String,
    /// Estimated dissimilarity / inclusive-value parameter $\hat{\lambda}_k$.
    pub lambda: f64,
    /// Standard error of $\hat{\lambda}_k$.
    pub std_error: f64,
    /// Wald $z$-statistic $(\hat{\lambda}_k - 1) / \operatorname{SE}(\hat{\lambda}_k)$.
    pub z_stat_vs_one: f64,
    /// Two-sided $p$-value for $H_0: \lambda_k = 1$.
    pub p_value_vs_one: f64,
    /// Whether $0 < \hat{\lambda}_k \le 1$ (consistent with Random Utility Maximization).
    pub rum_consistent: bool,
}

/// Fitted Nested Logit model returned by [`NestedLogitModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NestedLogitFit {
    /// Estimated utility coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Dissimilarity parameters $\hat{\lambda}_k$ for every nest $k = 0..K-1$ (`1.0` for singleton nests).
    pub lambdas: Vec<f64>,
    /// Full estimated free parameter vector $\[\hat{\beta}, \hat{\lambda}_{\text{free}}\]$.
    pub params: Vec<f64>,
    /// Parameter names aligned with `params`.
    pub param_names: Vec<String>,
    /// Inverse observed Hessian covariance matrix $H^{-1}$ for `params`.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Huber–White sandwich covariance matrix $H^{-1} (\sum_n s_n s_n^\top) H^{-1}$ for `params`.
    #[serde(with = "serde_mat")]
    pub vcov_sandwich: Mat<f64>,
    /// Asymptotic standard errors from `vcov`.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at level $1 - \alpha$.
    pub conf_int: Vec<ConfInt>,
    /// Nest partition `nests[k]` listing alternative indices in nest $k$.
    pub nests: Vec<Vec<usize>>,
    /// Number of alternatives $J$.
    pub n_alts: usize,
    /// Number of choice situations $N$.
    pub n_obs: usize,
    /// Maximized Nested Logit log-likelihood $\ell_{\text{NL}}$.
    pub log_likelihood: f64,
    /// Conditional MNL baseline log-likelihood $\ell_{\text{MNL}}$ ($\lambda_k \equiv 1$).
    pub ll_mnl: f64,
    /// Likelihood-ratio test of IIA ($2(\ell_{\text{NL}} - \ell_{\text{MNL}}) \sim \chi^2_{K_{\text{free}}}$).
    pub iia_lr_test: Option<HypothesisTest>,
    /// Per-free-nest Wald IIA diagnostics ($H_0: \lambda_k = 1$).
    pub nest_diagnostics: Vec<NestIiaDiagnostic>,
    /// Global RUM consistency flag (`true` iff $0 < \hat{\lambda}_k \le 1$ for every nest $k$).
    pub rum_consistent: bool,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Optimizer iterations executed.
    pub iterations: usize,
    /// Whether optimization converged.
    pub converged: bool,
    /// Whether `single_lambda` was enabled.
    pub single_lambda: bool,
}

impl NestedLogitFit {
    /// Predict choice probabilities $P_{nj}$ of shape `(N_new, J)` from stacked design `x_new`
    /// of shape `(N_new * J, p)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x_new.nrows()` is not a multiple of `self.n_alts`, `x_new.ncols()`
    /// mismatches `self.beta.len()`, or `x_new` contains non-finite values.
    pub fn predict_proba(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("x_new", x_new)?;
        let p = self.beta.len();
        let j_cnt = self.n_alts;
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "NestedLogitFit::predict_proba x_new cols".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        if x_new.nrows() == 0 || !x_new.nrows().is_multiple_of(j_cnt) {
            return Err(SoError::InvalidInput(format!(
                "NestedLogitFit::predict_proba x_new rows ({}) must be a positive multiple of n_alts ({j_cnt})",
                x_new.nrows()
            )));
        }
        let n_new = x_new.nrows() / j_cnt;
        let k_cnt = self.nests.len();
        let mut probs = Mat::<f64>::zeros(n_new, j_cnt);
        let mut v = vec![0.0_f64; j_cnt];
        let mut inc_val = vec![0.0_f64; k_cnt];
        let mut lam_inc = vec![0.0_f64; k_cnt];
        let mut scaled = Vec::with_capacity(j_cnt);

        for n in 0..n_new {
            let base = n * j_cnt;
            for j in 0..j_cnt {
                let mut acc = 0.0_f64;
                for c in 0..p {
                    acc += x_new[(base + j, c)] * self.beta[c];
                }
                v[j] = acc;
            }
            for (k, nest) in self.nests.iter().enumerate() {
                let lam = self.lambdas[k];
                scaled.clear();
                for &j in nest {
                    scaled.push(v[j] / lam);
                }
                let iv = logsumexp(&scaled);
                inc_val[k] = iv;
                lam_inc[k] = lam * iv;
            }
            let l_n = logsumexp(&lam_inc);
            for (k, nest) in self.nests.iter().enumerate() {
                let lam = self.lambdas[k];
                let ln_p_nest = lam_inc[k] - l_n;
                for &j in nest {
                    let ln_p_cond = v[j] / lam - inc_val[k];
                    probs[(n, j)] = (ln_p_cond + ln_p_nest).exp();
                }
            }
        }
        Ok(probs)
    }

    /// Format estimation and RUM/IIA diagnostics as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut metadata = vec![
            ("Choice Situations".to_owned(), format!("{}", self.n_obs)),
            ("Alternatives".to_owned(), format!("{}", self.n_alts)),
            ("Nests".to_owned(), format!("{}", self.nests.len())),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("MNL Baseline LL".to_owned(), format!("{:.4}", self.ll_mnl)),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            (
                "RUM Consistent".to_owned(),
                format!("{}", self.rum_consistent),
            ),
            ("Converged".to_owned(), format!("{}", self.converged)),
        ];
        if let Some(ref lr) = self.iia_lr_test {
            metadata.push((
                "IIA LR Stat".to_owned(),
                format!("{:.4} (p = {:.4e})", lr.statistic, lr.p_value),
            ));
        }
        let coefs = CoefTableInput {
            names: &self.param_names,
            estimates: &self.params,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table("Nested Logit Model Results", metadata, &coefs, vec![])
    }
}

impl Predictable<MatRef<'_, f64>> for NestedLogitFit {
    type Output = Mat<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        self.predict_proba(*input)
    }
}

impl TabularFit for NestedLogitFit {
    fn model_label(&self) -> String {
        "Nested Logit".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let d = self.params.len();
        (0..d)
            .map(|i| CoefficientRow {
                name: self.param_names[i].clone(),
                estimate: self.params[i],
                std_error: self.std_errors[i],
                statistic: self.z_values[i],
                p_value: self.p_values[i],
                conf_int: self.conf_int[i],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.params.len() as f64,
            df_resid: (self.n_obs.saturating_sub(self.params.len())) as f64,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for NestedLogitFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn param_values(&self) -> &[f64] {
        &self.params
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

impl HypothesisTarget for NestedLogitFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn params(&self) -> &[f64] {
        &self.params
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }
}

struct NestedLogitObj<'a> {
    x_rm: &'a [f64],
    choices: &'a [usize],
    nests: &'a [Vec<usize>],
    alt_to_nest: &'a [usize],
    /// Maps nest index `k` -> `Option<free_tau_slot>` (`None` for singleton nests).
    nest_to_slot: &'a [Option<usize>],
    n_obs: usize,
    n_alts: usize,
    p: usize,
    k_free: usize,
    /// When `true`, parameter vector uses raw $\lambda_{\text{free}}$ (for exact Hessian in $\lambda$-space);
    /// when `false`, uses $\tau_{\text{free}} = \ln \lambda_{\text{free}} \in \[-6, 6\]$ (for L-BFGS-B).
    lambda_space: bool,
}

impl NestedLogitObj<'_> {
    fn eval_core(
        &self,
        params: &[f64],
        grad_out: &mut [f64],
        mut scores_out: Option<&mut Mat<f64>>,
    ) -> SoResult<f64> {
        let p = self.p;
        let k_free = self.k_free;
        let d = p + k_free;
        let j_cnt = self.n_alts;
        let k_cnt = self.nests.len();
        let beta = &params[..p];
        let lam_params = &params[p..d];

        let mut lambdas = vec![1.0_f64; k_cnt];
        for (k, &slot) in self.nest_to_slot.iter().enumerate() {
            if let Some(s) = slot {
                let lam = if self.lambda_space {
                    lam_params[s].max(1e-6)
                } else {
                    lam_params[s].clamp(-6.0, 6.0).exp()
                };
                lambdas[k] = lam;
            }
        }

        grad_out.fill(0.0);
        let mut v = vec![0.0_f64; j_cnt];
        let mut scaled = Vec::with_capacity(j_cnt);
        let mut inc_val = vec![0.0_f64; k_cnt];
        let mut lam_inc = vec![0.0_f64; k_cnt];
        let mut entropy = vec![0.0_f64; k_cnt];
        let mut ln_p_cond = vec![0.0_f64; j_cnt];
        let mut p_cond = vec![0.0_f64; j_cnt];
        let mut p_nest = vec![0.0_f64; k_cnt];
        let mut delta_j = vec![0.0_f64; j_cnt];
        let mut s_n = vec![0.0_f64; d];
        let mut total_ll = 0.0_f64;

        for n in 0..self.n_obs {
            let base = n * j_cnt;
            let y_n = self.choices[n];
            let k_n = self.alt_to_nest[y_n];

            for j in 0..j_cnt {
                let row = &self.x_rm[(base + j) * p..(base + j + 1) * p];
                let mut acc = 0.0_f64;
                for c in 0..p {
                    acc += row[c] * beta[c];
                }
                v[j] = acc;
            }

            for (k, nest) in self.nests.iter().enumerate() {
                let lam = lambdas[k];
                scaled.clear();
                for &j in nest {
                    scaled.push(v[j] / lam);
                }
                let iv = logsumexp(&scaled);
                inc_val[k] = iv;
                lam_inc[k] = lam * iv;
                let mut h_nk = 0.0_f64;
                for &j in nest {
                    let lpc = v[j] / lam - iv;
                    let pc = lpc.exp();
                    ln_p_cond[j] = lpc;
                    p_cond[j] = pc;
                    if pc > 0.0 {
                        h_nk -= pc * lpc;
                    }
                }
                entropy[k] = h_nk.max(0.0);
            }

            let l_n = logsumexp(&lam_inc);
            for k in 0..k_cnt {
                p_nest[k] = (lam_inc[k] - l_n).exp();
            }

            let lam_kn = lambdas[k_n];
            let ll_n = ln_p_cond[y_n] + (lam_inc[k_n] - l_n);
            total_ll += ll_n;

            // Exact gradient wrt beta via delta_{nj}
            for (k, nest) in self.nests.iter().enumerate() {
                if k == k_n {
                    let inv_lam = 1.0 / lam_kn;
                    let one_m_pn = 1.0 - p_nest[k_n];
                    for &j in nest {
                        let ind = if j == y_n { 1.0 } else { 0.0 };
                        delta_j[j] = inv_lam * (ind - p_cond[j]) + one_m_pn * p_cond[j];
                    }
                } else {
                    let pn = p_nest[k];
                    for &j in nest {
                        delta_j[j] = -pn * p_cond[j];
                    }
                }
            }

            s_n.fill(0.0);
            for j in 0..j_cnt {
                let dj = delta_j[j];
                let row = &self.x_rm[(base + j) * p..(base + j + 1) * p];
                for c in 0..p {
                    s_n[c] += dj * row[c];
                }
            }

            // Exact shift-invariant gradient wrt tau_k = ln(lambda_k)
            for (k, &slot) in self.nest_to_slot.iter().enumerate() {
                if let Some(s) = slot {
                    let ind_k = if k == k_n { 1.0 } else { 0.0 };
                    let mut d_tau = (ind_k - p_nest[k]) * lambdas[k] * entropy[k];
                    if k == k_n {
                        d_tau -= ln_p_cond[y_n] + entropy[k];
                    }
                    let contrib = if self.lambda_space {
                        d_tau / lambdas[k]
                    } else {
                        d_tau
                    };
                    s_n[p + s] += contrib;
                }
            }

            for c in 0..d {
                grad_out[c] -= s_n[c];
            }
            if let Some(ref mut smat) = scores_out {
                for c in 0..d {
                    smat[(n, c)] = s_n[c];
                }
            }
        }

        let inv_n = 1.0 / (self.n_obs as f64);
        for g in grad_out.iter_mut() {
            *g *= inv_n;
        }
        Ok(-total_ll * inv_n)
    }
}

impl ScalarObjective for NestedLogitObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let mut g = vec![0.0_f64; self.p + self.k_free];
        self.eval_core(params, &mut g, None)
    }
}

impl DiffObjective for NestedLogitObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.eval_core(params, grad, None)
    }
}

/// Nested Logit discrete-choice estimator (McFadden 1978; Train 2009 Ch. 4; R `mlogit` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct NestedLogitModel;

impl NestedLogitModel {
    /// Fit a Nested Logit model from stacked design `x` (`(N * J) x p`), chosen alternative
    /// indices `choices` (length `N`, entries in `0..J`), and disjoint partition `nests`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `nests` is not a valid partition of `0..J`, dimensions mismatch,
    /// or inputs contain non-finite values.
    pub fn fit(
        x: MatRef<'_, f64>,
        choices: &[usize],
        nests: &[Vec<usize>],
        config: &NestedLogitConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<NestedLogitFit> {
        config.validate()?;
        validate_finite_mat("x", x)?;
        let n_obs = choices.len();
        let p = x.ncols();
        if n_obs == 0 || p == 0 {
            return Err(SoError::InvalidInput(
                "NestedLogitModel::fit requires non-empty observations and predictors".to_owned(),
            ));
        }
        if nests.is_empty() {
            return Err(SoError::InvalidInput(
                "NestedLogitModel::fit requires at least 1 nest".to_owned(),
            ));
        }
        let n_alts: usize = nests.iter().map(Vec::len).sum();
        if n_alts < 2 {
            return Err(SoError::InvalidInput(format!(
                "NestedLogitModel::fit requires at least 2 alternatives, got {n_alts}"
            )));
        }
        if x.nrows() != n_obs * n_alts {
            return Err(SoError::DimensionMismatch {
                context: "NestedLogitModel::fit x rows (must equal N * J)".to_owned(),
                expected: n_obs * n_alts,
                actual: x.nrows(),
            });
        }
        // Validate exact partition of 0..n_alts
        let mut alt_to_nest = vec![usize::MAX; n_alts];
        for (k, nest) in nests.iter().enumerate() {
            if nest.is_empty() {
                return Err(SoError::InvalidInput(format!(
                    "NestedLogitModel::fit: nest {k} is empty"
                )));
            }
            for &alt in nest {
                if alt >= n_alts {
                    return Err(SoError::InvalidInput(format!(
                        "NestedLogitModel::fit: alternative {alt} in nest {k} >= n_alts ({n_alts})"
                    )));
                }
                if alt_to_nest[alt] != usize::MAX {
                    return Err(SoError::InvalidInput(format!(
                        "NestedLogitModel::fit: alternative {alt} appears in multiple nests"
                    )));
                }
                alt_to_nest[alt] = k;
            }
        }
        for (i, &c) in choices.iter().enumerate() {
            if c >= n_alts {
                return Err(SoError::InvalidInput(format!(
                    "NestedLogitModel::fit: choices[{i}] = {c} >= n_alts ({n_alts})"
                )));
            }
        }

        let beta_names = resolve_col_names(p, col_names)?;
        let k_cnt = nests.len();

        // Singleton-nest identifiability guard: fix lambda_k == 1 whenever |B_k| == 1
        let mut nest_to_slot: Vec<Option<usize>> = vec![None; k_cnt];
        let mut free_nest_indices: Vec<usize> = Vec::new();
        let mut lam_names: Vec<String> = Vec::new();
        if config.single_lambda {
            let mut has_non_singleton = false;
            for (k, nest) in nests.iter().enumerate() {
                if nest.len() > 1 {
                    nest_to_slot[k] = Some(0);
                    has_non_singleton = true;
                }
            }
            if has_non_singleton {
                free_nest_indices.push(0);
                lam_names.push("iv_shared".to_owned());
            }
        } else {
            let mut slot = 0usize;
            for (k, nest) in nests.iter().enumerate() {
                if nest.len() > 1 {
                    nest_to_slot[k] = Some(slot);
                    free_nest_indices.push(k);
                    lam_names.push(format!("iv_nest_{k}"));
                    slot += 1;
                }
            }
        }
        let k_free = free_nest_indices.len();
        let x_rm = mat_to_row_major(x);

        // Warm-start from conditional MNL (lambda == 1) and record ll_mnl for IIA LR test
        let mnl_obj = CondMnlObj {
            x_rm: &x_rm,
            choices,
            n_obs,
            n_alts,
            p,
        };
        let lbfgs_cfg = LbfgsConfig {
            optim: config.optim.clone(),
            ..LbfgsConfig::default()
        };
        let mnl_res = minimize_lbfgs(&mnl_obj, &vec![0.0_f64; p], &lbfgs_cfg)?;
        let ll_mnl = -mnl_res.value * (n_obs as f64);

        let obj_tau = NestedLogitObj {
            x_rm: &x_rm,
            choices,
            nests,
            alt_to_nest: &alt_to_nest,
            nest_to_slot: &nest_to_slot,
            n_obs,
            n_alts,
            p,
            k_free,
            lambda_space: false,
        };

        let mut start = Vec::with_capacity(p + k_free);
        start.extend_from_slice(&mnl_res.x);
        start.extend(std::iter::repeat_n(0.0_f64, k_free));

        // #295 #4 mandatory clamp: tau_k = ln(lambda_k) in [-6.0, 6.0]
        let mut bound_pairs = vec![(None, None); p];
        bound_pairs.extend(std::iter::repeat_n((Some(-6.0), Some(6.0)), k_free));
        let bounds = Bounds::new(bound_pairs)?;

        let (best_tau_params, nl_ll, iterations, converged) = if k_free == 0 {
            (mnl_res.x, ll_mnl, mnl_res.iterations, mnl_res.converged)
        } else {
            let res = minimize_lbfgs_b(&obj_tau, &start, &bounds, &lbfgs_cfg)?;
            (
                res.x,
                -res.value * (n_obs as f64),
                res.iterations,
                res.converged,
            )
        };

        let beta = best_tau_params[..p].to_vec();
        let lam_free: Vec<f64> = best_tau_params[p..]
            .iter()
            .map(|&t| t.clamp(-6.0, 6.0).exp())
            .collect();
        let mut lambdas = vec![1.0_f64; k_cnt];
        for (k, &slot) in nest_to_slot.iter().enumerate() {
            if let Some(s) = slot {
                lambdas[k] = lam_free[s];
            }
        }

        let mut params = Vec::with_capacity(p + k_free);
        params.extend_from_slice(&beta);
        params.extend_from_slice(&lam_free);

        let mut param_names = beta_names;
        param_names.extend(lam_names.clone());

        // Exact Hessian & Huber-White sandwich covariance in (beta, lambda_free) space
        let obj_lam = NestedLogitObj {
            x_rm: &x_rm,
            choices,
            nests,
            alt_to_nest: &alt_to_nest,
            nest_to_slot: &nest_to_slot,
            n_obs,
            n_alts,
            p,
            k_free,
            lambda_space: true,
        };
        let d_tot = p + k_free;
        let hess = numeric_hessian_from_grad(&obj_lam, &params, n_obs as f64)?;
        let vcov = safe_invert_info(hess.as_ref())?;

        let mut scores = Mat::<f64>::zeros(n_obs, d_tot);
        let mut g_tmp = vec![0.0_f64; d_tot];
        let _ = obj_lam.eval_core(&params, &mut g_tmp, Some(&mut scores))?;
        let meat = mat_mul(scores.as_ref().transpose(), scores.as_ref())?;
        let tmp = mat_mul(vcov.as_ref(), meat.as_ref())?;
        let mut vcov_sandwich = mat_mul_t(tmp.as_ref(), vcov.as_ref())?;
        symmetrize(&mut vcov_sandwich)?;

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&params, &std_errors, config.alpha)?;

        // Per-free-nest Wald IIA diagnostics (H0: lambda_k = 1)
        let mut nest_diagnostics = Vec::with_capacity(k_free);
        for s in 0..k_free {
            let lam = lam_free[s];
            let se = std_errors[p + s];
            let z = if se > 0.0 && se.is_finite() {
                (lam - 1.0) / se
            } else {
                0.0
            };
            let pv = two_sided_normal_p(z);
            nest_diagnostics.push(NestIiaDiagnostic {
                nest_index: free_nest_indices[s],
                label: lam_names[s].clone(),
                lambda: lam,
                std_error: se,
                z_stat_vs_one: z,
                p_value_vs_one: pv,
                rum_consistent: lam > 0.0 && lam <= 1.0 + 1e-8,
            });
        }
        let rum_consistent = lambdas.iter().all(|&l| l > 0.0 && l <= 1.0 + 1e-8);

        let iia_lr_test = if k_free > 0 {
            let lr_stat = (2.0 * (nl_ll - ll_mnl)).max(0.0);
            let df = k_free as f64;
            let chi2 = ChiSquared::new(df)?;
            let p_val = chi2.sf(lr_stat).clamp(0.0, 1.0);
            Some(HypothesisTest {
                test_name: "Nested Logit vs MNL IIA LR test".to_owned(),
                statistic: lr_stat,
                p_value: p_val,
                df: Some(df),
                alternative: Alternative::Greater,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            })
        } else {
            None
        };

        let k_f = d_tot as f64;
        let aic = -2.0 * nl_ll + 2.0 * k_f;
        let bic = -2.0 * nl_ll + (n_obs as f64).ln() * k_f;

        Ok(NestedLogitFit {
            beta,
            lambdas,
            params,
            param_names,
            vcov,
            vcov_sandwich,
            std_errors,
            z_values,
            p_values,
            conf_int,
            nests: nests.to_vec(),
            n_alts,
            n_obs,
            log_likelihood: nl_ll,
            ll_mnl,
            iia_lr_test,
            nest_diagnostics,
            rum_consistent,
            aic,
            bic,
            iterations,
            converged,
            single_lambda: config.single_lambda,
        })
    }
}

// ============================================================================
// 3. Local Prime-Base Halton QMC Helper (Zero `so-stats` Dependency!)
// ============================================================================

const HALTON_PRIMES: &[u64] = &[
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131,
];

fn prime_for_dim(k: usize) -> u64 {
    if let Some(&p) = HALTON_PRIMES.get(k) {
        return p;
    }
    let mut primes: Vec<u64> = HALTON_PRIMES.to_vec();
    let mut cand = 137u64;
    while primes.len() <= k {
        if primes
            .iter()
            .take_while(|&&p| p * p <= cand)
            .all(|&p| !cand.is_multiple_of(p))
        {
            primes.push(cand);
        }
        cand += 2;
    }
    primes[k]
}

#[inline]
fn radical_inverse(mut index: u64, base: u64) -> f64 {
    let b = base as f64;
    let mut inv_b = 1.0 / b;
    let mut result = 0.0_f64;
    while index > 0 {
        result += ((index % base) as f64) * inv_b;
        index /= base;
        inv_b /= b;
    }
    result
}

/// Generate standardized base draws $\tilde{\eta}_{nr, k}$ of length `n_ind * n_draws * p_r`
/// (layout: `((n * n_draws) + r) * p_r + k`).
fn generate_halton_base_draws(
    n_ind: usize,
    n_draws: usize,
    dists: &[RandomCoefDist],
    drop_init: usize,
    scramble_seed: Option<u64>,
) -> Vec<f64> {
    let p_r = dists.len();
    let primes: Vec<u64> = (0..p_r).map(prime_for_dim).collect();
    let shifts: Vec<f64> = match scramble_seed {
        Some(seed) => {
            let mut rng = SoRng::seed(seed);
            (0..p_r).map(|_| rng.next_f64()).collect()
        }
        None => vec![0.0_f64; p_r],
    };

    let mut out = vec![0.0_f64; n_ind * n_draws * p_r];
    for n in 0..n_ind {
        for r in 0..n_draws {
            let m = (drop_init + 1 + n * n_draws + r) as u64;
            let base_idx = (n * n_draws + r) * p_r;
            for k in 0..p_r {
                let raw = radical_inverse(m, primes[k]);
                let u = if scramble_seed.is_some() {
                    (raw + shifts[k]).fract()
                } else {
                    raw
                }
                .clamp(1e-12, 1.0 - 1e-12);
                out[base_idx + k] = match dists[k] {
                    RandomCoefDist::Normal | RandomCoefDist::LogNormal => norm_ppf(u),
                    RandomCoefDist::Triangular => {
                        if u <= 0.5 {
                            (2.0 * u).sqrt() - 1.0
                        } else {
                            1.0 - (2.0 * (1.0 - u)).sqrt()
                        }
                    }
                };
            }
        }
    }
    out
}

// ============================================================================
// 4. MixedLogitModel (Train 2009 Ch. 6 & 11 Simulated Maximum Likelihood)
// ============================================================================

/// Mixing distribution for a random utility coefficient in [`MixedLogitModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RandomCoefDist {
    /// Normal random taste $\beta_k = z_k \sim \mathcal{N}(\mu_k, \sigma_k^2)$.
    #[default]
    Normal,
    /// Log-Normal strictly positive taste $\beta_k = \exp(z_k)$ with $z_k \sim \mathcal{N}(\mu_k, \sigma_k^2)$.
    LogNormal,
    /// Symmetric triangular taste $\beta_k = \mu_k + \sigma_k \tilde{\eta}_k$ on $\[\mu_k - \sigma_k, \mu_k + \sigma_k\]$.
    Triangular,
}

/// Identifies the price / cost coefficient for [`MixedLogitFit::wtp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "index", rename_all = "snake_case")]
pub enum PriceParam {
    /// Fixed (non-random) price coefficient at index `idx` in `alpha` (`0..p_fixed`).
    Fixed(usize),
    /// Random price coefficient at index `idx` in `mu` (`0..p_rand`).
    Random(usize),
}

/// Population & distribution summary of Willingness-To-Pay for one non-price attribute.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WtpEntry {
    /// Attribute parameter name.
    pub name: String,
    /// Estimated mean population WTP.
    pub mean: f64,
    /// Delta-method standard error (populated for `PriceParam::Fixed`).
    pub std_error: Option<f64>,
    /// Simulated median WTP (populated for `PriceParam::Random`).
    pub median: Option<f64>,
    /// Simulated population SD of WTP (populated for `PriceParam::Random`).
    pub sd: Option<f64>,
    /// Simulated 5th percentile of WTP (populated for `PriceParam::Random`).
    pub q05: Option<f64>,
    /// Simulated 95th percentile of WTP (populated for `PriceParam::Random`).
    pub q95: Option<f64>,
}

/// Willingness-To-Pay report returned by [`MixedLogitFit::wtp`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WtpReport {
    /// Population WTP summaries for all non-price random (and fixed) attributes.
    pub entries: Vec<WtpEntry>,
    /// Individual posterior conditional WTP means of shape `(n_individuals, n_random_non_price)`.
    #[serde(with = "serde_mat")]
    pub individual_wtp: Mat<f64>,
}

/// Configuration for [`MixedLogitModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixedLogitConfig {
    /// Random coefficient distributions (length `p_rand`).
    pub random_dists: Vec<RandomCoefDist>,
    /// Estimate full lower-triangular Cholesky covariance $L$ (`true`) vs independent diagonal
    /// scales (`false`, default).
    pub correlated: bool,
    /// Number of Halton QMC draws per individual $R$ (default `200`).
    pub n_draws: usize,
    /// Burn-in draws dropped at the start of each Halton sequence (default `10`, matching R `mlogit`).
    pub drop_init: usize,
    /// Optional Cranley–Patterson scrambling seed (`None` gives deterministic R `mlogit` Halton draws).
    pub scramble_seed: Option<u64>,
    /// Optimizer configuration for L-BFGS-B simulated MLE.
    pub optim: OptimConfig,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for MixedLogitConfig {
    fn default() -> Self {
        Self {
            random_dists: Vec::new(),
            correlated: false,
            n_draws: 200,
            drop_init: 10,
            scramble_seed: None,
            optim: OptimConfig {
                max_iter: 400,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-12,
            },
            alpha: 0.05,
        }
    }
}

impl MixedLogitConfig {
    /// Create a fluent [`MixedLogitConfigBuilder`] for `random_dists`.
    #[must_use]
    pub fn builder(random_dists: Vec<RandomCoefDist>) -> MixedLogitConfigBuilder {
        MixedLogitConfigBuilder {
            config: Self {
                random_dists,
                ..Self::default()
            },
        }
    }

    /// Validate configuration parameters against `p_rand`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid draw counts, distribution count mismatch, or `alpha`.
    pub fn validate(&self, p_rand: usize) -> SoResult<()> {
        self.optim.validate()?;
        if self.n_draws < 2 {
            return Err(SoError::InvalidInput(format!(
                "MixedLogitConfig::n_draws must be at least 2, got {}",
                self.n_draws
            )));
        }
        if !self.random_dists.is_empty() && self.random_dists.len() != p_rand {
            return Err(SoError::DimensionMismatch {
                context: "MixedLogitConfig::random_dists".to_owned(),
                expected: p_rand,
                actual: self.random_dists.len(),
            });
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "MixedLogitConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`MixedLogitConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MixedLogitConfigBuilder {
    config: MixedLogitConfig,
}

impl MixedLogitConfigBuilder {
    /// Enable or disable correlated random coefficients (full Cholesky $L$).
    #[must_use]
    pub const fn with_correlated(mut self, correlated: bool) -> Self {
        self.config.correlated = correlated;
        self
    }

    /// Set number of Halton draws $R$ per individual.
    #[must_use]
    pub const fn with_n_draws(mut self, n_draws: usize) -> Self {
        self.config.n_draws = n_draws;
        self
    }

    /// Set Halton burn-in drop count (default `10`).
    #[must_use]
    pub const fn with_drop_init(mut self, drop_init: usize) -> Self {
        self.config.drop_init = drop_init;
        self
    }

    /// Enable deterministic Cranley–Patterson scrambling with `seed`.
    #[must_use]
    pub const fn with_scramble_seed(mut self, seed: Option<u64>) -> Self {
        self.config.scramble_seed = seed;
        self
    }

    /// Override optimizer convergence settings.
    #[must_use]
    pub const fn with_optim(mut self, optim: OptimConfig) -> Self {
        self.config.optim = optim;
        self
    }

    /// Set confidence-interval significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }
}

impl ConfigBuilder for MixedLogitConfigBuilder {
    type Config = MixedLogitConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.optim.validate()?;
        if self.config.n_draws < 2 {
            return Err(SoError::InvalidInput(format!(
                "MixedLogitConfig::n_draws must be at least 2, got {}",
                self.config.n_draws
            )));
        }
        if !self.config.alpha.is_finite() || self.config.alpha <= 0.0 || self.config.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "MixedLogitConfig::alpha must lie in (0, 1), got {}",
                self.config.alpha
            )));
        }
        Ok(self.config)
    }
}

/// Fitted Mixed Logit model returned by [`MixedLogitModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixedLogitFit {
    /// Fixed (non-random) taste coefficients $\hat{\alpha} \in \mathbb{R}^{p_f}$.
    pub fixed_coefs: Vec<f64>,
    /// Random-coefficient location parameters $\hat{\mu} \in \mathbb{R}^{p_r}$.
    pub random_means: Vec<f64>,
    /// Lower-triangular Cholesky scale matrix $\hat{L} \in \mathbb{R}^{p_r \times p_r}$
    /// (diagonal when `correlated == false`).
    #[serde(with = "serde_mat")]
    pub cholesky_l: Mat<f64>,
    /// Implied random-coefficient latent covariance $\hat{\Sigma} = \hat{L}\hat{L}^\top$ ($p_r \times p_r$).
    #[serde(with = "serde_mat")]
    pub random_cov: Mat<f64>,
    /// Full stacked parameter vector $\[\hat{\alpha}, \hat{\mu}, \operatorname{vech}(\hat{L})\]$
    /// (or $\[\hat{\alpha}, \hat{\mu}, \operatorname{diag}(\hat{L})\]$ when `!correlated`).
    pub params: Vec<f64>,
    /// Parameter names aligned with `params`.
    pub param_names: Vec<String>,
    /// Inverse observed Hessian covariance matrix $H^{-1}$ for `params`.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Huber–White sandwich covariance matrix $H^{-1}(\sum_n s_n s_n^\top)H^{-1}$ for `params`.
    #[serde(with = "serde_mat")]
    pub vcov_sandwich: Mat<f64>,
    /// Standard errors from `vcov`.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at level $1 - \alpha$.
    pub conf_int: Vec<ConfInt>,
    /// Individual posterior conditional means $\bar{\beta}_n = E\[\beta_n \mid y_n\]$ of shape `(N, p_r)`.
    #[serde(with = "serde_mat")]
    pub individual_means: Mat<f64>,
    /// Individual posterior conditional SDs $\operatorname{SD}(\beta_{n, k} \mid y_n)$ of shape `(N, p_r)`.
    #[serde(with = "serde_mat")]
    pub individual_sds: Mat<f64>,
    /// Sorted unique individual identifiers aligned with rows of `individual_means`.
    pub individual_ids: Vec<usize>,
    /// Mixing distribution for each random coefficient.
    pub random_dists: Vec<RandomCoefDist>,
    /// Whether correlated Cholesky covariance $L$ was estimated.
    pub correlated: bool,
    /// Number of alternatives $J$.
    pub n_alts: usize,
    /// Number of individuals $N$.
    pub n_individuals: usize,
    /// Total choice occasions $M = \sum_n T_n$.
    pub n_occasions: usize,
    /// Number of Halton draws $R$ per individual.
    pub n_draws: usize,
    /// Maximized simulated log-likelihood $\sum_{n=1}^N \check{\ell}_n$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Optimizer iterations executed.
    pub iterations: usize,
    /// Whether L-BFGS-B converged.
    pub converged: bool,
    /// Stored Halton parameters and posterior draw weights for exact random-price WTP.
    drop_init: usize,
    scramble_seed: Option<u64>,
    #[serde(with = "serde_mat")]
    posterior_weights: Mat<f64>,
}

impl MixedLogitFit {
    /// Compute Willingness-To-Pay ratios for all non-price random coefficients relative to
    /// `price_param` (either a fixed price coefficient with exact Delta-method SEs, or a
    /// random price coefficient with simulated population quantiles and posterior individual WTP).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `price_param` index is out of range or a fixed price coefficient is zero.
    pub fn wtp(&self, price_param: PriceParam) -> SoResult<WtpReport> {
        let p_f = self.fixed_coefs.len();
        let p_r = self.random_means.len();
        let n_ind = self.n_individuals;
        let r_cnt = self.n_draws;
        let d_tot = self.params.len();

        match price_param {
            PriceParam::Fixed(p_idx) => {
                if p_idx >= p_f {
                    return Err(SoError::InvalidInput(format!(
                        "PriceParam::Fixed({p_idx}) out of range 0..{p_f}"
                    )));
                }
                let alpha_p = self.fixed_coefs[p_idx];
                if alpha_p.abs() <= 1e-12 {
                    return Err(SoError::NumericalInstability(
                        "MixedLogitFit::wtp: fixed price coefficient is zero".to_owned(),
                    ));
                }

                let mut entries = Vec::with_capacity(p_r);
                let mut ind_wtp = Mat::<f64>::zeros(n_ind, p_r);
                let mut grad_theta = vec![0.0_f64; d_tot];

                for k in 0..p_r {
                    grad_theta.fill(0.0);
                    let e_beta_k = match self.random_dists[k] {
                        RandomCoefDist::Normal | RandomCoefDist::Triangular => {
                            let val = self.random_means[k];
                            grad_theta[p_f + k] = -1.0 / alpha_p;
                            grad_theta[p_idx] = val / (alpha_p * alpha_p);
                            val
                        }
                        RandomCoefDist::LogNormal => {
                            let var_k = self.random_cov[(k, k)];
                            let val = (self.random_means[k] + 0.5 * var_k).exp();
                            grad_theta[p_f + k] = -val / alpha_p;
                            grad_theta[p_idx] = val / (alpha_p * alpha_p);
                            if self.correlated {
                                let row_start = p_f + p_r + k * (k + 1) / 2;
                                for b in 0..=k {
                                    grad_theta[row_start + b] =
                                        -(val * self.cholesky_l[(k, b)]) / alpha_p;
                                }
                            } else {
                                grad_theta[p_f + p_r + k] =
                                    -(val * self.cholesky_l[(k, k)]) / alpha_p;
                            }
                            val
                        }
                    };
                    let mean_wtp = -e_beta_k / alpha_p;
                    let se_wtp = quad_form(&grad_theta, self.vcov.as_ref())?.max(0.0).sqrt();
                    entries.push(WtpEntry {
                        name: self.param_names[p_f + k].clone(),
                        mean: mean_wtp,
                        std_error: Some(se_wtp),
                        median: None,
                        sd: None,
                        q05: None,
                        q95: None,
                    });
                    for n in 0..n_ind {
                        ind_wtp[(n, k)] = -self.individual_means[(n, k)] / alpha_p;
                    }
                }
                Ok(WtpReport {
                    entries,
                    individual_wtp: ind_wtp,
                })
            }
            PriceParam::Random(r_idx) => {
                if r_idx >= p_r {
                    return Err(SoError::InvalidInput(format!(
                        "PriceParam::Random({r_idx}) out of range 0..{p_r}"
                    )));
                }
                let base_draws = generate_halton_base_draws(
                    n_ind,
                    r_cnt,
                    &self.random_dists,
                    self.drop_init,
                    self.scramble_seed,
                );
                let non_price: Vec<usize> = (0..p_r).filter(|&k| k != r_idx).collect();
                let m_out = non_price.len();
                let mut ind_wtp = Mat::<f64>::zeros(n_ind, m_out);
                let mut pop_samples: Vec<Vec<f64>> = (0..m_out)
                    .map(|_| Vec::with_capacity(n_ind * r_cnt))
                    .collect();
                let mut z_vec = vec![0.0_f64; p_r];
                let mut beta_vec = vec![0.0_f64; p_r];

                for n in 0..n_ind {
                    let mut w_sum_valid = vec![0.0_f64; m_out];
                    let mut w_num = vec![0.0_f64; m_out];
                    for r in 0..r_cnt {
                        let eta_slice =
                            &base_draws[(n * r_cnt + r) * p_r..(n * r_cnt + r + 1) * p_r];
                        for a in 0..p_r {
                            let mut za = self.random_means[a];
                            if self.correlated {
                                for b in 0..=a {
                                    za += self.cholesky_l[(a, b)] * eta_slice[b];
                                }
                            } else {
                                za += self.cholesky_l[(a, a)] * eta_slice[a];
                            }
                            z_vec[a] = za;
                            beta_vec[a] = match self.random_dists[a] {
                                RandomCoefDist::Normal | RandomCoefDist::Triangular => za,
                                RandomCoefDist::LogNormal => za.clamp(-30.0, 30.0).exp(),
                            };
                        }
                        let bp = beta_vec[r_idx];
                        if bp.abs() > 1e-12 {
                            let w_nr = self.posterior_weights[(n, r)];
                            for (dst, &k) in non_price.iter().enumerate() {
                                let ratio = -beta_vec[k] / bp;
                                if ratio.is_finite() {
                                    pop_samples[dst].push(ratio);
                                    w_num[dst] += w_nr * ratio;
                                    w_sum_valid[dst] += w_nr;
                                }
                            }
                        }
                    }
                    for dst in 0..m_out {
                        ind_wtp[(n, dst)] = if w_sum_valid[dst] > 0.0 {
                            w_num[dst] / w_sum_valid[dst]
                        } else {
                            0.0
                        };
                    }
                }

                let mut entries = Vec::with_capacity(m_out);
                for (dst, &k) in non_price.iter().enumerate() {
                    let s = &pop_samples[dst];
                    if s.is_empty() {
                        return Err(SoError::NumericalInstability(
                            "MixedLogitFit::wtp: all random price draws were near zero".to_owned(),
                        ));
                    }
                    let nf = s.len() as f64;
                    let mean = s.iter().sum::<f64>() / nf;
                    let var = s.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / nf;
                    let med = quantile_type7(s, 0.5)?;
                    let q05 = quantile_type7(s, 0.05)?;
                    let q95 = quantile_type7(s, 0.95)?;
                    entries.push(WtpEntry {
                        name: self.param_names[p_f + k].clone(),
                        mean,
                        std_error: None,
                        median: Some(med),
                        sd: Some(var.max(0.0).sqrt()),
                        q05: Some(q05),
                        q95: Some(q95),
                    });
                }
                Ok(WtpReport {
                    entries,
                    individual_wtp: ind_wtp,
                })
            }
        }
    }

    /// Predict simulated population choice probabilities of shape `(M_new, J)` on new choice
    /// occasions given `x_fixed_new` and `x_rand_new`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_proba(
        &self,
        x_fixed_new: Option<MatRef<'_, f64>>,
        x_rand_new: MatRef<'_, f64>,
    ) -> SoResult<Mat<f64>> {
        validate_finite_mat("x_rand_new", x_rand_new)?;
        let p_f = self.fixed_coefs.len();
        let p_r = self.random_means.len();
        let j_cnt = self.n_alts;
        if x_rand_new.ncols() != p_r
            || x_rand_new.nrows() == 0
            || !x_rand_new.nrows().is_multiple_of(j_cnt)
        {
            return Err(SoError::InvalidInput(
                "MixedLogitFit::predict_proba: invalid x_rand_new dimensions".to_owned(),
            ));
        }
        let m_new = x_rand_new.nrows() / j_cnt;
        if p_f > 0 {
            let xf = x_fixed_new.ok_or_else(|| {
                SoError::InvalidInput(
                    "MixedLogitFit::predict_proba requires x_fixed_new".to_owned(),
                )
            })?;
            validate_finite_mat("x_fixed_new", xf)?;
            if xf.nrows() != m_new * j_cnt || xf.ncols() != p_f {
                return Err(SoError::DimensionMismatch {
                    context: "MixedLogitFit::predict_proba x_fixed_new".to_owned(),
                    expected: m_new * j_cnt * p_f,
                    actual: xf.nrows() * xf.ncols(),
                });
            }
        }

        let r_cnt = self.n_draws;
        let base_draws = generate_halton_base_draws(
            1,
            r_cnt,
            &self.random_dists,
            self.drop_init,
            self.scramble_seed,
        );
        let mut probs = Mat::<f64>::zeros(m_new, j_cnt);
        let mut v = vec![0.0_f64; j_cnt];
        let mut beta_r = vec![0.0_f64; p_r];
        let inv_r = 1.0 / (r_cnt as f64);

        for r in 0..r_cnt {
            let eta_s = &base_draws[r * p_r..(r + 1) * p_r];
            for a in 0..p_r {
                let mut za = self.random_means[a];
                if self.correlated {
                    for b in 0..=a {
                        za += self.cholesky_l[(a, b)] * eta_s[b];
                    }
                } else {
                    za += self.cholesky_l[(a, a)] * eta_s[a];
                }
                beta_r[a] = match self.random_dists[a] {
                    RandomCoefDist::Normal | RandomCoefDist::Triangular => za,
                    RandomCoefDist::LogNormal => za.clamp(-30.0, 30.0).exp(),
                };
            }
            for t in 0..m_new {
                let base = t * j_cnt;
                for j in 0..j_cnt {
                    let mut util = 0.0_f64;
                    if let Some(xf) = x_fixed_new {
                        for c in 0..p_f {
                            util += xf[(base + j, c)] * self.fixed_coefs[c];
                        }
                    }
                    for k in 0..p_r {
                        util += x_rand_new[(base + j, k)] * beta_r[k];
                    }
                    v[j] = util;
                }
                let lse = logsumexp(&v);
                for j in 0..j_cnt {
                    probs[(t, j)] += inv_r * (v[j] - lse).exp();
                }
            }
        }
        Ok(probs)
    }

    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Individuals".to_owned(), format!("{}", self.n_individuals)),
            ("Occasions".to_owned(), format!("{}", self.n_occasions)),
            ("Alternatives".to_owned(), format!("{}", self.n_alts)),
            ("Halton Draws (R)".to_owned(), format!("{}", self.n_draws)),
            ("Correlated".to_owned(), format!("{}", self.correlated)),
            (
                "Sim Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ("Converged".to_owned(), format!("{}", self.converged)),
        ];
        let coefs = CoefTableInput {
            names: &self.param_names,
            estimates: &self.params,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table("Mixed Logit (SML) Results", metadata, &coefs, vec![])
    }
}

impl TabularFit for MixedLogitFit {
    fn model_label(&self) -> String {
        "Mixed Logit (SML)".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let d = self.params.len();
        (0..d)
            .map(|i| CoefficientRow {
                name: self.param_names[i].clone(),
                estimate: self.params[i],
                std_error: self.std_errors[i],
                statistic: self.z_values[i],
                p_value: self.p_values[i],
                conf_int: self.conf_int[i],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_occasions,
            df_model: self.params.len() as f64,
            df_resid: (self.n_occasions.saturating_sub(self.params.len())) as f64,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_occasions),
            n_active: Some(self.n_occasions),
            n_eff: Some(self.n_occasions as f64),
        }
    }
}

impl PostEstimable for MixedLogitFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn param_values(&self) -> &[f64] {
        &self.params
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

impl HypothesisTarget for MixedLogitFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn params(&self) -> &[f64] {
        &self.params
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }
}

// ============================================================================
// 5. MixedLogit Panel Simulated Log-Likelihood & Analytical Gradient Engine
// ============================================================================

struct MixedLogitObj<'a> {
    x_fixed_rm: &'a [f64],
    x_rand_rm: &'a [f64],
    choices: &'a [usize],
    ind_occasions: &'a [Vec<usize>],
    base_draws: &'a [f64],
    dists: &'a [RandomCoefDist],
    p_f: usize,
    p_r: usize,
    n_alts: usize,
    n_draws: usize,
    correlated: bool,
}

struct IndividualEval {
    ll_n: f64,
    grad_n: Vec<f64>,
    weights_n: Vec<f64>,
    mean_beta_n: Vec<f64>,
    sd_beta_n: Vec<f64>,
}

impl MixedLogitObj<'_> {
    fn n_params(&self) -> usize {
        let n_l = if self.correlated {
            self.p_r * (self.p_r + 1) / 2
        } else {
            self.p_r
        };
        self.p_f + self.p_r + n_l
    }

    fn eval_individual(
        &self,
        ind_idx: usize,
        params: &[f64],
        want_posterior: bool,
    ) -> IndividualEval {
        let p_f = self.p_f;
        let p_r = self.p_r;
        let j_cnt = self.n_alts;
        let r_cnt = self.n_draws;
        let d_tot = self.n_params();

        let alpha = &params[..p_f];
        let mu = &params[p_f..p_f + p_r];
        let l_params = &params[p_f + p_r..d_tot];
        let occasions = &self.ind_occasions[ind_idx];

        let mut ll_r = vec![0.0_f64; r_cnt];
        let mut d_fixed_all = vec![0.0_f64; r_cnt * p_f];
        let mut g_z_all = vec![0.0_f64; r_cnt * p_r];
        let mut beta_all = if want_posterior {
            vec![0.0_f64; r_cnt * p_r]
        } else {
            Vec::new()
        };

        let mut v = vec![0.0_f64; j_cnt];
        let mut probs = vec![0.0_f64; j_cnt];
        let mut beta_nr = vec![0.0_f64; p_r];
        let mut psi_prime = vec![0.0_f64; p_r];
        let mut d_fixed_r = vec![0.0_f64; p_f];
        let mut d_rand_r = vec![0.0_f64; p_r];

        for r in 0..r_cnt {
            let draw_off = (ind_idx * r_cnt + r) * p_r;
            let eta_nr = &self.base_draws[draw_off..draw_off + p_r];

            // Form z_nr = mu + L * eta_nr and beta_nr = psi(z_nr)
            if self.correlated {
                let mut l_idx = 0usize;
                for a in 0..p_r {
                    let mut za = mu[a];
                    for &eta_b in eta_nr.iter().take(a + 1) {
                        za += l_params[l_idx] * eta_b;
                        l_idx += 1;
                    }
                    match self.dists[a] {
                        RandomCoefDist::Normal | RandomCoefDist::Triangular => {
                            beta_nr[a] = za;
                            psi_prime[a] = 1.0;
                        }
                        RandomCoefDist::LogNormal => {
                            let ez = za.clamp(-30.0, 30.0).exp();
                            beta_nr[a] = ez;
                            psi_prime[a] = ez;
                        }
                    }
                }
            } else {
                for a in 0..p_r {
                    let za = mu[a] + l_params[a] * eta_nr[a];
                    match self.dists[a] {
                        RandomCoefDist::Normal | RandomCoefDist::Triangular => {
                            beta_nr[a] = za;
                            psi_prime[a] = 1.0;
                        }
                        RandomCoefDist::LogNormal => {
                            let ez = za.clamp(-30.0, 30.0).exp();
                            beta_nr[a] = ez;
                            psi_prime[a] = ez;
                        }
                    }
                }
            }
            if want_posterior {
                beta_all[r * p_r..(r + 1) * p_r].copy_from_slice(&beta_nr);
            }

            let mut acc_ll = 0.0_f64;
            d_fixed_r.fill(0.0);
            d_rand_r.fill(0.0);

            for &t in occasions {
                let base_alt = t * j_cnt;
                let y_t = self.choices[t];

                for j in 0..j_cnt {
                    let mut util = 0.0_f64;
                    if p_f > 0 {
                        let f_row =
                            &self.x_fixed_rm[(base_alt + j) * p_f..(base_alt + j + 1) * p_f];
                        for c in 0..p_f {
                            util += f_row[c] * alpha[c];
                        }
                    }
                    let r_row = &self.x_rand_rm[(base_alt + j) * p_r..(base_alt + j + 1) * p_r];
                    for k in 0..p_r {
                        util += r_row[k] * beta_nr[k];
                    }
                    v[j] = util;
                }
                let lse = logsumexp(&v);
                acc_ll += v[y_t] - lse;
                for j in 0..j_cnt {
                    probs[j] = (v[j] - lse).exp();
                }

                if p_f > 0 {
                    let fy = &self.x_fixed_rm[(base_alt + y_t) * p_f..(base_alt + y_t + 1) * p_f];
                    for c in 0..p_f {
                        d_fixed_r[c] += fy[c];
                    }
                    for j in 0..j_cnt {
                        let pj = probs[j];
                        let fj = &self.x_fixed_rm[(base_alt + j) * p_f..(base_alt + j + 1) * p_f];
                        for c in 0..p_f {
                            d_fixed_r[c] -= pj * fj[c];
                        }
                    }
                }
                let ry = &self.x_rand_rm[(base_alt + y_t) * p_r..(base_alt + y_t + 1) * p_r];
                for k in 0..p_r {
                    d_rand_r[k] += ry[k];
                }
                for j in 0..j_cnt {
                    let pj = probs[j];
                    let rj = &self.x_rand_rm[(base_alt + j) * p_r..(base_alt + j + 1) * p_r];
                    for k in 0..p_r {
                        d_rand_r[k] -= pj * rj[k];
                    }
                }
            }

            ll_r[r] = acc_ll;
            if p_f > 0 {
                d_fixed_all[r * p_f..(r + 1) * p_f].copy_from_slice(&d_fixed_r);
            }
            for k in 0..p_r {
                g_z_all[r * p_r + k] = d_rand_r[k] * psi_prime[k];
            }
        }

        let max_lse = logsumexp(&ll_r);
        let ll_n = max_lse - (r_cnt as f64).ln();

        let mut grad_n = vec![0.0_f64; d_tot];
        let mut weights_n = if want_posterior {
            vec![0.0_f64; r_cnt]
        } else {
            Vec::new()
        };
        let mut mean_beta_n = if want_posterior {
            vec![0.0_f64; p_r]
        } else {
            Vec::new()
        };
        let mut sd_beta_n = if want_posterior {
            vec![0.0_f64; p_r]
        } else {
            Vec::new()
        };

        for r in 0..r_cnt {
            let w_nr = (ll_r[r] - max_lse).exp();
            if want_posterior {
                weights_n[r] = w_nr;
                for k in 0..p_r {
                    mean_beta_n[k] += w_nr * beta_all[r * p_r + k];
                }
            }
            if p_f > 0 {
                let df = &d_fixed_all[r * p_f..(r + 1) * p_f];
                for c in 0..p_f {
                    grad_n[c] += w_nr * df[c];
                }
            }
            let gz = &g_z_all[r * p_r..(r + 1) * p_r];
            for k in 0..p_r {
                grad_n[p_f + k] += w_nr * gz[k];
            }
            let draw_off = (ind_idx * r_cnt + r) * p_r;
            let eta_nr = &self.base_draws[draw_off..draw_off + p_r];
            if self.correlated {
                let mut l_idx = 0usize;
                for (a, &gz_a) in gz.iter().enumerate() {
                    let gza = w_nr * gz_a;
                    for &eta_b in eta_nr.iter().take(a + 1) {
                        grad_n[p_f + p_r + l_idx] += gza * eta_b;
                        l_idx += 1;
                    }
                }
            } else {
                for a in 0..p_r {
                    grad_n[p_f + p_r + a] += w_nr * gz[a] * eta_nr[a];
                }
            }
        }

        if want_posterior {
            for r in 0..r_cnt {
                let w_nr = weights_n[r];
                for k in 0..p_r {
                    let diff = beta_all[r * p_r + k] - mean_beta_n[k];
                    sd_beta_n[k] += w_nr * diff * diff;
                }
            }
            for s in &mut sd_beta_n {
                *s = (*s).max(0.0).sqrt();
            }
        }

        IndividualEval {
            ll_n,
            grad_n,
            weights_n,
            mean_beta_n,
            sd_beta_n,
        }
    }

    fn eval_all(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n_ind = self.ind_occasions.len();
        let d_tot = self.n_params();
        grad.fill(0.0);

        let (total_ll, total_grad) = if n_ind.saturating_mul(self.n_draws) >= 512 {
            (0..n_ind)
                .into_par_iter()
                .fold(
                    || (0.0_f64, vec![0.0_f64; d_tot]),
                    |(mut acc_ll, mut acc_g), n| {
                        let ev = self.eval_individual(n, params, false);
                        acc_ll += ev.ll_n;
                        for (g, &gn) in acc_g.iter_mut().zip(ev.grad_n.iter()) {
                            *g += gn;
                        }
                        (acc_ll, acc_g)
                    },
                )
                .reduce(
                    || (0.0_f64, vec![0.0_f64; d_tot]),
                    |(ll1, mut g1), (ll2, g2)| {
                        for (a, &b) in g1.iter_mut().zip(g2.iter()) {
                            *a += b;
                        }
                        (ll1 + ll2, g1)
                    },
                )
        } else {
            let mut acc_ll = 0.0_f64;
            let mut acc_g = vec![0.0_f64; d_tot];
            for n in 0..n_ind {
                let ev = self.eval_individual(n, params, false);
                acc_ll += ev.ll_n;
                for (g, &gn) in acc_g.iter_mut().zip(ev.grad_n.iter()) {
                    *g += gn;
                }
            }
            (acc_ll, acc_g)
        };

        let inv_n = 1.0 / (n_ind as f64);
        for (slot, &g) in grad.iter_mut().zip(total_grad.iter()) {
            *slot = -g * inv_n;
        }
        Ok(-total_ll * inv_n)
    }
}

impl ScalarObjective for MixedLogitObj<'_> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let mut g = vec![0.0_f64; self.n_params()];
        self.eval_all(params, &mut g)
    }
}

impl DiffObjective for MixedLogitObj<'_> {
    fn value_and_grad(&self, params: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.eval_all(params, grad)
    }
}

/// Mixed / Random-Parameters Logit estimator (Train 2009 Ch. 6 & 11; R `mlogit` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedLogitModel;

impl MixedLogitModel {
    /// Fit a panel or cross-sectional Mixed Logit model via Halton Simulated Maximum Likelihood.
    ///
    /// - `x_fixed`: optional `(M * J) x p_f` stacked design for fixed (non-random) tastes.
    /// - `x_rand`: `(M * J) x p_r` stacked design for random taste parameters ($p_r \ge 1$).
    /// - `choices`: length `M` chosen alternative indices in `0..J`.
    /// - `n_alts`: number of alternatives $J \ge 2$.
    /// - `individual_ids`: optional length `M` panel individual IDs (`None` treats each occasion
    ///   as a distinct individual).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatches, invalid choice indices, or non-finite inputs.
    #[allow(
        clippy::too_many_arguments,
        reason = "MixedLogit entry point accepts fixed/random designs, choices, alternative count, panel IDs, config, and names"
    )]
    pub fn fit(
        x_fixed: Option<MatRef<'_, f64>>,
        x_rand: MatRef<'_, f64>,
        choices: &[usize],
        n_alts: usize,
        individual_ids: Option<&[usize]>,
        config: &MixedLogitConfig,
        fixed_names: Option<&[String]>,
        rand_names: Option<&[String]>,
    ) -> SoResult<MixedLogitFit> {
        if n_alts < 2 {
            return Err(SoError::InvalidInput(format!(
                "MixedLogitModel::fit requires n_alts >= 2, got {n_alts}"
            )));
        }
        let m_occ = choices.len();
        let p_r = x_rand.ncols();
        if m_occ == 0 || p_r == 0 {
            return Err(SoError::InvalidInput(
                "MixedLogitModel::fit requires non-empty occasions and random predictors"
                    .to_owned(),
            ));
        }
        validate_finite_mat("x_rand", x_rand)?;
        if x_rand.nrows() != m_occ * n_alts {
            return Err(SoError::DimensionMismatch {
                context: "MixedLogitModel::fit x_rand rows (must equal M * J)".to_owned(),
                expected: m_occ * n_alts,
                actual: x_rand.nrows(),
            });
        }
        for (t, &c) in choices.iter().enumerate() {
            if c >= n_alts {
                return Err(SoError::InvalidInput(format!(
                    "MixedLogitModel::fit: choices[{t}] = {c} >= n_alts ({n_alts})"
                )));
            }
        }
        let p_f = if let Some(xf) = x_fixed {
            validate_finite_mat("x_fixed", xf)?;
            if xf.nrows() != m_occ * n_alts {
                return Err(SoError::DimensionMismatch {
                    context: "MixedLogitModel::fit x_fixed rows".to_owned(),
                    expected: m_occ * n_alts,
                    actual: xf.nrows(),
                });
            }
            xf.ncols()
        } else {
            0
        };
        config.validate(p_r)?;

        let dists: Vec<RandomCoefDist> = if config.random_dists.is_empty() {
            vec![RandomCoefDist::Normal; p_r]
        } else {
            config.random_dists.clone()
        };

        // Group occasions by individual ID
        let (ind_ids, ind_occasions): (Vec<usize>, Vec<Vec<usize>>) = match individual_ids {
            Some(ids) => {
                if ids.len() != m_occ {
                    return Err(SoError::DimensionMismatch {
                        context: "MixedLogitModel::fit individual_ids".to_owned(),
                        expected: m_occ,
                        actual: ids.len(),
                    });
                }
                let mut map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (t, &gid) in ids.iter().enumerate() {
                    map.entry(gid).or_default().push(t);
                }
                let keys: Vec<usize> = map.keys().copied().collect();
                let vals: Vec<Vec<usize>> = map.into_values().collect();
                (keys, vals)
            }
            None => ((0..m_occ).collect(), (0..m_occ).map(|t| vec![t]).collect()),
        };
        let n_ind = ind_ids.len();

        let f_names: Vec<String> = if p_f == 0 {
            Vec::new()
        } else {
            match fixed_names {
                Some(nm) => resolve_col_names(p_f, Some(nm))?,
                None => (0..p_f).map(|j| format!("fixed_{j}")).collect(),
            }
        };
        let r_names: Vec<String> = match rand_names {
            Some(nm) => resolve_col_names(p_r, Some(nm))?,
            None => (0..p_r).map(|k| format!("rand_{k}")).collect(),
        };

        let x_fixed_rm = x_fixed.map_or_else(Vec::new, mat_to_row_major);
        let x_rand_rm = mat_to_row_major(x_rand);

        // Warm-start fixed & random means from conditional MNL
        let p_all = p_f + p_r;
        let mut x_joint_rm = Vec::with_capacity(m_occ * n_alts * p_all);
        for row_idx in 0..(m_occ * n_alts) {
            if p_f > 0 {
                x_joint_rm.extend_from_slice(&x_fixed_rm[row_idx * p_f..(row_idx + 1) * p_f]);
            }
            x_joint_rm.extend_from_slice(&x_rand_rm[row_idx * p_r..(row_idx + 1) * p_r]);
        }
        let mnl_obj = CondMnlObj {
            x_rm: &x_joint_rm,
            choices,
            n_obs: m_occ,
            n_alts,
            p: p_all,
        };
        let lbfgs_cfg = LbfgsConfig {
            optim: config.optim.clone(),
            ..LbfgsConfig::default()
        };
        let mnl_beta = minimize_lbfgs(&mnl_obj, &vec![0.0_f64; p_all], &lbfgs_cfg)
            .map_or_else(|_| vec![0.0_f64; p_all], |r| r.x);

        let base_draws = generate_halton_base_draws(
            n_ind,
            config.n_draws,
            &dists,
            config.drop_init,
            config.scramble_seed,
        );

        let obj = MixedLogitObj {
            x_fixed_rm: &x_fixed_rm,
            x_rand_rm: &x_rand_rm,
            choices,
            ind_occasions: &ind_occasions,
            base_draws: &base_draws,
            dists: &dists,
            p_f,
            p_r,
            n_alts,
            n_draws: config.n_draws,
            correlated: config.correlated,
        };
        let d_tot = obj.n_params();

        // Build start vector & box bounds (L_kk >= 0)
        let mut start = Vec::with_capacity(d_tot);
        let mut bound_pairs = Vec::with_capacity(d_tot);
        for &b_val in mnl_beta.iter().take(p_f) {
            start.push(b_val);
            bound_pairs.push((None, None));
        }
        for k in 0..p_r {
            let b_init = mnl_beta[p_f + k];
            let mu_init = match dists[k] {
                RandomCoefDist::Normal | RandomCoefDist::Triangular => b_init,
                RandomCoefDist::LogNormal => b_init.abs().max(0.1).ln(),
            };
            start.push(mu_init);
            bound_pairs.push((None, None));
        }
        let mut scale_names = Vec::new();
        if config.correlated {
            for a in 0..p_r {
                for b in 0..=a {
                    if a == b {
                        start.push(0.25);
                        bound_pairs.push((Some(0.0), None));
                    } else {
                        start.push(0.0);
                        bound_pairs.push((None, None));
                    }
                    scale_names.push(format!("chol_{}_{}", r_names[a], r_names[b]));
                }
            }
        } else {
            for r_name in &r_names {
                start.push(0.25);
                bound_pairs.push((Some(0.0), None));
                scale_names.push(format!("sd_{r_name}"));
            }
        }
        let bounds = Bounds::new(bound_pairs)?;

        let res = minimize_lbfgs_b(&obj, &start, &bounds, &lbfgs_cfg)?;
        let params = res.x;
        let sim_ll = -res.value * (n_ind as f64);

        let fixed_coefs = params[..p_f].to_vec();
        let random_means = params[p_f..p_f + p_r].to_vec();
        let l_params = &params[p_f + p_r..d_tot];
        let mut cholesky_l = Mat::<f64>::zeros(p_r, p_r);
        if config.correlated {
            let mut idx = 0usize;
            for a in 0..p_r {
                for b in 0..=a {
                    cholesky_l[(a, b)] = l_params[idx];
                    idx += 1;
                }
            }
        } else {
            for a in 0..p_r {
                cholesky_l[(a, a)] = l_params[a];
            }
        }
        let mut random_cov = mat_mul_t(cholesky_l.as_ref(), cholesky_l.as_ref())?;
        symmetrize(&mut random_cov)?;

        // Posterior individual conditional means, SDs, weights & per-individual scores
        let ind_evals: Vec<IndividualEval> = if n_ind.saturating_mul(config.n_draws) >= 512 {
            (0..n_ind)
                .into_par_iter()
                .map(|n| obj.eval_individual(n, &params, true))
                .collect()
        } else {
            (0..n_ind)
                .map(|n| obj.eval_individual(n, &params, true))
                .collect()
        };

        let mut individual_means = Mat::<f64>::zeros(n_ind, p_r);
        let mut individual_sds = Mat::<f64>::zeros(n_ind, p_r);
        let mut posterior_weights = Mat::<f64>::zeros(n_ind, config.n_draws);
        let mut scores = Mat::<f64>::zeros(n_ind, d_tot);
        for (n, ev) in ind_evals.into_iter().enumerate() {
            for k in 0..p_r {
                individual_means[(n, k)] = ev.mean_beta_n[k];
                individual_sds[(n, k)] = ev.sd_beta_n[k];
            }
            for (r, &w) in ev.weights_n.iter().enumerate() {
                posterior_weights[(n, r)] = w;
            }
            for (c, &s) in ev.grad_n.iter().enumerate() {
                scores[(n, c)] = s;
            }
        }

        // Exact Hessian & Huber-White sandwich covariance
        let hess = numeric_hessian_from_grad(&obj, &params, n_ind as f64)?;
        let vcov = safe_invert_info(hess.as_ref())?;
        let meat = mat_mul(scores.as_ref().transpose(), scores.as_ref())?;
        let tmp = mat_mul(vcov.as_ref(), meat.as_ref())?;
        let mut vcov_sandwich = mat_mul_t(tmp.as_ref(), vcov.as_ref())?;
        symmetrize(&mut vcov_sandwich)?;

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&params, &std_errors, config.alpha)?;

        let mut param_names = Vec::with_capacity(d_tot);
        param_names.extend(f_names);
        param_names.extend(r_names);
        param_names.extend(scale_names);

        let k_f = d_tot as f64;
        let aic = -2.0 * sim_ll + 2.0 * k_f;
        let bic = -2.0 * sim_ll + (m_occ as f64).ln() * k_f;

        Ok(MixedLogitFit {
            fixed_coefs,
            random_means,
            cholesky_l,
            random_cov,
            params,
            param_names,
            vcov,
            vcov_sandwich,
            std_errors,
            z_values,
            p_values,
            conf_int,
            individual_means,
            individual_sds,
            individual_ids: ind_ids,
            random_dists: dists,
            correlated: config.correlated,
            n_alts,
            n_individuals: n_ind,
            n_occasions: m_occ,
            n_draws: config.n_draws,
            log_likelihood: sim_ll,
            aic,
            bic,
            iterations: res.iterations,
            converged: res.converged,
            drop_init: config.drop_init,
            scramble_seed: config.scramble_seed,
            posterior_weights,
        })
    }
}
