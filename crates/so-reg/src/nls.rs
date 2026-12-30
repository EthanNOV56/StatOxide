//! Nonlinear Least Squares (`NlsModel`) and Nonlinear Mixed-Effects Models (`NlmeModel`).
//!
//! - [`NlsModel`]: Exact Bates & Watts (1988) / R `stats::nls` nonlinear regression powered by
//!   `so_autodiff::Dual` automatic Jacobians ([`AdNlsFunction`]) or user-supplied analytical
//!   Jacobians ([`NlsFunction`]), Levenberg–Marquardt global globalization + Bates–Watts
//!   column-equilibrated QR Gauss–Newton polish with exact relative-offset convergence
//!   $\omega(\theta)$, homoskedastic & sandwich (`HC0`–`HC4`) VCOVs, exact Bates–Watts
//!   profile-$t$ confidence intervals ([`NlsFit::profile_confint`]), Delta-method mean &
//!   prediction intervals, and AutoInfer 2.0 [`NlsFit::to_estimate_vec`].
//! - [`NlmeModel`]: Pinheiro & Bates (2000) / Lindstrom & Bates (1990) alternating PNLS +
//!   linearized LME (delegating the LME step directly to [`crate::mixed::LmmModel::fit_structured`])
//!   and direct profiled Gauss–Newton Laplace marginal likelihood (`NlmeMethod::Laplace`, matching
//!   `lme4::nlmer`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::Dual;
use so_core::{
    CoefficientRow, ConfInt, ConfigBuilder, FitDiagnostics, PostEstimable, Predictable, SoError,
    SoResult, SummaryTable, TabularFit, VcovKind, WeightKind, validate_finite_slice,
    validate_positive,
};
use so_dist::{ContinuousDist, StudentT};
use so_infer::{Estimate, EstimateVec, HypothesisTarget, Rows, Sample};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, col_ref_from_slice,
    col_to_vec, dot, gram_xtx, inf_norm, l2_norm, mat_mul, mat_to_row_major, mat_vec_mul,
    solve_lower_in_place, solve_lower_transpose_in_place, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, FiniteDiffObjective, LbfgsConfig, LeastSquaresObjective,
    LevenbergMarquardtConfig, OptimConfig, PowellConfig, ScalarObjective, brent_root_try,
    minimize_lbfgs_b, minimize_levenberg_marquardt, powell,
};

use crate::mixed::{LmmConfig, LmmModel, LmmSpec, RandomCovStructure};
use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, quad_form, resolve_col_names, serde_mat,
    serde_opt_mat, std_errors_from_vcov, symmetrize, t_inference, validate_xy,
};
use crate::vcov::{VcovRequest, compute_sandwich_vcov};

// ============================================================================
// 1. NlsFunction Trait & Dual AD Adapter
// ============================================================================

/// Nonlinear regression mean function $f(x_i; \theta)$ for [`NlsModel`].
pub trait NlsFunction: Sync {
    /// Evaluate $f(x_i; \theta)$ for every row $i = 0, \dots, n - 1$ of `x` into `f_out`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if evaluation fails or yields non-finite values.
    fn eval(&self, x: MatRef<'_, f64>, theta: &[f64], f_out: &mut [f64]) -> SoResult<()>;

    /// Evaluate the $n \times p$ Jacobian $F_{ij}(\theta) = \partial f(x_i; \theta) / \partial \theta_j$
    /// into `jac_out`.
    ///
    /// The default implementation uses scale-adaptive central finite differences.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if evaluation fails or yields non-finite derivatives.
    fn jacobian(&self, x: MatRef<'_, f64>, theta: &[f64], jac_out: &mut Mat<f64>) -> SoResult<()> {
        let n = x.nrows();
        let p = theta.len();
        if jac_out.nrows() != n || jac_out.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "NlsFunction::jacobian jac_out".to_owned(),
                expected: n * p,
                actual: jac_out.nrows() * jac_out.ncols(),
            });
        }
        let mut work = theta.to_vec();
        let mut f_plus = vec![0.0_f64; n];
        let mut f_minus = vec![0.0_f64; n];
        let scale = f64::EPSILON.cbrt();
        for j in 0..p {
            let tj = theta[j];
            let hj = scale * tj.abs().max(1.0);
            let tp = tj + hj;
            let tm = tj - hj;
            let span = tp - tm;
            work[j] = tp;
            self.eval(x, &work, &mut f_plus)?;
            work[j] = tm;
            self.eval(x, &work, &mut f_minus)?;
            work[j] = tj;
            for i in 0..n {
                let d = (f_plus[i] - f_minus[i]) / span;
                if !d.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "NlsFunction::jacobian non-finite finite-difference entry at ({i}, {j})"
                    )));
                }
                jac_out[(i, j)] = d;
            }
        }
        Ok(())
    }

    /// Jointly evaluate $f(x; \theta)$ and its Jacobian $F(x; \theta)$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::eval`] and [`Self::jacobian`].
    fn eval_and_jacobian(
        &self,
        x: MatRef<'_, f64>,
        theta: &[f64],
        f_out: &mut [f64],
        jac_out: &mut Mat<f64>,
    ) -> SoResult<()> {
        self.eval(x, theta, f_out)?;
        self.jacobian(x, theta, jac_out)
    }

    /// Whether [`Self::eval_and_jacobian`] computes values and derivatives in a single fused pass
    /// cheaper than calling [`Self::eval`] and [`Self::jacobian`] separately.
    #[inline]
    fn has_fused_eval_jac(&self) -> bool {
        false
    }
}

/// Forward-mode [`Dual`] automatic-differentiation adapter implementing [`NlsFunction`]
/// for any row-wise closure `G: Fn(&[f64], &[Dual]) -> Dual + Sync`.
#[derive(Debug, Clone, Copy)]
pub struct AdNlsFunction<G>(pub G);

impl<G> AdNlsFunction<G>
where
    G: Fn(&[f64], &[Dual]) -> Dual + Sync,
{
    /// Wrap a row-wise [`Dual`] closure as an [`NlsFunction`].
    #[must_use]
    pub const fn new(func: G) -> Self {
        Self(func)
    }
}

impl<G> NlsFunction for AdNlsFunction<G>
where
    G: Fn(&[f64], &[Dual]) -> Dual + Sync,
{
    fn eval(&self, x: MatRef<'_, f64>, theta: &[f64], f_out: &mut [f64]) -> SoResult<()> {
        let n = x.nrows();
        let d = x.ncols();
        if f_out.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "AdNlsFunction::eval f_out".to_owned(),
                expected: n,
                actual: f_out.len(),
            });
        }
        let theta_const: Vec<Dual> = theta.iter().map(|&t| Dual::constant(t)).collect();
        if n >= 2048 {
            let x_rm = mat_to_row_major(x);
            let vals: SoResult<Vec<f64>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let row = &x_rm[i * d..(i + 1) * d];
                    let v = (self.0)(row, &theta_const).val;
                    if !v.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "AdNlsFunction::eval produced non-finite value at row {i}"
                        )));
                    }
                    Ok(v)
                })
                .collect();
            let vals = vals?;
            f_out.copy_from_slice(&vals);
        } else {
            let mut row = vec![0.0_f64; d];
            for (i, slot) in f_out.iter_mut().enumerate() {
                for (c, rslot) in row.iter_mut().enumerate() {
                    *rslot = x[(i, c)];
                }
                let v = (self.0)(&row, &theta_const).val;
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "AdNlsFunction::eval produced non-finite value at row {i}"
                    )));
                }
                *slot = v;
            }
        }
        Ok(())
    }

    fn jacobian(&self, x: MatRef<'_, f64>, theta: &[f64], jac_out: &mut Mat<f64>) -> SoResult<()> {
        let mut dummy_f = vec![0.0_f64; x.nrows()];
        self.eval_and_jacobian(x, theta, &mut dummy_f, jac_out)
    }

    #[inline]
    fn has_fused_eval_jac(&self) -> bool {
        true
    }

    fn eval_and_jacobian(
        &self,
        x: MatRef<'_, f64>,
        theta: &[f64],
        f_out: &mut [f64],
        jac_out: &mut Mat<f64>,
    ) -> SoResult<()> {
        let n = x.nrows();
        let d = x.ncols();
        let p = theta.len();
        if f_out.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "AdNlsFunction::eval_and_jacobian f_out".to_owned(),
                expected: n,
                actual: f_out.len(),
            });
        }
        if jac_out.nrows() != n || jac_out.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "AdNlsFunction::eval_and_jacobian jac_out".to_owned(),
                expected: n * p,
                actual: jac_out.nrows() * jac_out.ncols(),
            });
        }
        if p == 0 {
            return self.eval(x, theta, f_out);
        }
        if n.saturating_mul(p) >= 4096 {
            let x_rm = mat_to_row_major(x);
            let rows_res: SoResult<Vec<(f64, Vec<f64>)>> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let row = &x_rm[i * d..(i + 1) * d];
                    let mut td: Vec<Dual> = theta.iter().map(|&t| Dual::constant(t)).collect();
                    let mut jrow = vec![0.0_f64; p];
                    let mut f_val = 0.0_f64;
                    for j in 0..p {
                        td[j] = Dual::variable(theta[j]);
                        let res = (self.0)(row, &td);
                        td[j] = Dual::constant(theta[j]);
                        if !res.val.is_finite() || !res.deriv.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "AdNlsFunction produced non-finite value/derivative at ({i}, {j})"
                            )));
                        }
                        if j == 0 {
                            f_val = res.val;
                        }
                        jrow[j] = res.deriv;
                    }
                    Ok((f_val, jrow))
                })
                .collect();
            let rows_res = rows_res?;
            for (i, (fv, jrow)) in rows_res.into_iter().enumerate() {
                f_out[i] = fv;
                for (j, &dj) in jrow.iter().enumerate() {
                    jac_out[(i, j)] = dj;
                }
            }
        } else {
            let mut row = vec![0.0_f64; d];
            let mut td: Vec<Dual> = theta.iter().map(|&t| Dual::constant(t)).collect();
            for (i, f_slot) in f_out.iter_mut().enumerate() {
                for (c, rslot) in row.iter_mut().enumerate() {
                    *rslot = x[(i, c)];
                }
                for j in 0..p {
                    td[j] = Dual::variable(theta[j]);
                    let res = (self.0)(&row, &td);
                    td[j] = Dual::constant(theta[j]);
                    if !res.val.is_finite() || !res.deriv.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "AdNlsFunction produced non-finite value/derivative at ({i}, {j})"
                        )));
                    }
                    if j == 0 {
                        *f_slot = res.val;
                    }
                    jac_out[(i, j)] = res.deriv;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct StoredNlsFn(Arc<dyn NlsFunction + Send + Sync>);

impl fmt::Debug for StoredNlsFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoredNlsFn(..)")
    }
}

// ============================================================================
// 2. NlsConfig, NlsConfigBuilder, NlsProfileCi, NlsPrediction, NlsFit
// ============================================================================

/// Configuration for [`NlsModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlsConfig {
    /// Optimizer configuration for Stage 1 globalization (Levenberg–Marquardt or L-BFGS-B).
    pub optim: OptimConfig,
    /// Bates & Watts (1988) relative-offset convergence tolerance $\omega(\theta)$ (default `1e-8`).
    pub conv_tol: f64,
    /// Maximum Bates–Watts QR Gauss–Newton polish iterations (default `50`).
    pub max_gn_iter: usize,
    /// Optional strictly positive observation weights $w_i > 0$ (default `None`, uniform `1.0`).
    pub weights: Option<Vec<f64>>,
    /// Covariance estimator kind (`Homoskedastic`, `HC0`–`HC4`; default `Homoskedastic`).
    pub vcov: VcovKind,
    /// Optional per-parameter box constraints.
    pub bounds: Option<Bounds>,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for NlsConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig {
                max_iter: 300,
                grad_tol: 1e-10,
                f_tol: 1e-14,
                x_tol: 1e-14,
            },
            conv_tol: 1e-8,
            max_gn_iter: 50,
            weights: None,
            vcov: VcovKind::Homoskedastic,
            bounds: None,
            alpha: 0.05,
        }
    }
}

impl NlsConfig {
    /// Create a fluent [`NlsConfigBuilder`].
    #[must_use]
    pub fn builder() -> NlsConfigBuilder {
        NlsConfigBuilder::default()
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid tolerances, weights, or significance level.
    pub fn validate(&self, n: usize, p: usize) -> SoResult<()> {
        self.optim.validate()?;
        validate_positive("NlsConfig::conv_tol", self.conv_tol)?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NlsConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "NlsConfig::weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "NlsConfig::weights".to_owned(),
                        index: i,
                    });
                }
                if wi <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "NlsConfig::weights must be strictly positive, got w[{i}] = {wi}"
                    )));
                }
            }
        }
        if let Some(ref b) = self.bounds {
            b.validate(p)?;
        }
        Ok(())
    }
}

/// Fluent builder for [`NlsConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NlsConfigBuilder {
    config: NlsConfig,
}

impl NlsConfigBuilder {
    /// Override Stage 1 optimizer settings.
    #[must_use]
    pub const fn with_optim(mut self, optim: OptimConfig) -> Self {
        self.config.optim = optim;
        self
    }

    /// Set the Bates–Watts relative-offset convergence tolerance $\omega(\theta)$.
    #[must_use]
    pub const fn with_conv_tol(mut self, conv_tol: f64) -> Self {
        self.config.conv_tol = conv_tol;
        self
    }

    /// Set maximum Stage 2 QR Gauss–Newton polish iterations.
    #[must_use]
    pub const fn with_max_gn_iter(mut self, max_gn_iter: usize) -> Self {
        self.config.max_gn_iter = max_gn_iter;
        self
    }

    /// Set strictly positive observation weights $w_i > 0$.
    #[must_use]
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.config.weights = Some(weights);
        self
    }

    /// Set covariance estimator (`Homoskedastic`, `HC0`–`HC4`).
    #[must_use]
    pub const fn with_vcov(mut self, vcov: VcovKind) -> Self {
        self.config.vcov = vcov;
        self
    }

    /// Attach box constraints on $\theta$.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.config.bounds = Some(bounds);
        self
    }

    /// Set confidence-interval significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }
}

impl ConfigBuilder for NlsConfigBuilder {
    type Config = NlsConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.optim.validate()?;
        validate_positive("NlsConfig::conv_tol", self.config.conv_tol)?;
        if !self.config.alpha.is_finite() || self.config.alpha <= 0.0 || self.config.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NlsConfig::alpha must lie in (0, 1), got {}",
                self.config.alpha
            )));
        }
        if let Some(ref w) = self.config.weights {
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "NlsConfig::weights".to_owned(),
                        index: i,
                    });
                }
                if wi <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "NlsConfig::weights must be strictly positive, got w[{i}] = {wi}"
                    )));
                }
            }
        }
        Ok(self.config)
    }
}

/// Bates & Watts (1988) profile-$t$ confidence interval for one NLS parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlsProfileCi {
    /// Parameter name.
    pub param_name: String,
    /// Lower confidence bound (`f64::NEG_INFINITY` if `unbounded_lower` is `true`).
    pub lower: f64,
    /// Upper confidence bound (`f64::INFINITY` if `unbounded_upper` is `true`).
    pub upper: f64,
    /// Nominal coverage level $1 - \alpha$.
    pub level: f64,
    /// `true` if the profile curve flattened below $t_{\text{crit}}$ on the lower side.
    pub unbounded_lower: bool,
    /// `true` if the profile curve flattened below $t_{\text{crit}}$ on the upper side.
    pub unbounded_upper: bool,
}

/// Delta-method predictions and mean / prediction intervals from [`NlsFit::predict_with_se`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlsPrediction {
    /// Point predictions $\hat{y}_{\text{new}, i} = f(x_{\text{new}, i}; \hat{\theta})$.
    pub mean: Vec<f64>,
    /// Delta-method standard errors of the conditional mean $\sqrt{F_{\text{new}, i} \hat{V} F_{\text{new}, i}^\top}$.
    pub se_mean: Vec<f64>,
    /// Prediction standard errors $\sqrt{F_{\text{new}, i} \hat{V} F_{\text{new}, i}^\top + \hat{\sigma}^2 / w_{\text{new}, i}}$.
    pub se_pred: Vec<f64>,
    /// Confidence intervals for the conditional mean $E\[Y \mid x_{\text{new}}\]$.
    pub mean_ci: Vec<ConfInt>,
    /// Prediction intervals for a new observation $Y_{\text{new}}$.
    pub pred_ci: Vec<ConfInt>,
}

/// Fitted Nonlinear Least Squares model returned by [`NlsModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NlsFit {
    /// Estimated parameters $\hat{\theta} \in \mathbb{R}^p$.
    pub params: Vec<f64>,
    /// Parameter covariance matrix $\hat{V} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Unscaled Gauss–Newton bread matrix $B = (\tilde{F}^\top \tilde{F})^{-1}$.
    #[serde(with = "serde_mat")]
    pub bread: Mat<f64>,
    /// Parameter standard errors $\sqrt{\operatorname{diag}(\hat{V})}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics (`df = n - p`).
    pub t_values: Vec<f64>,
    /// Two-sided $p$-values from $t_{n-p}$.
    pub p_values: Vec<f64>,
    /// Wald $t$-confidence intervals at nominal level $1 - \alpha$.
    pub conf_int: Vec<ConfInt>,
    /// Fitted mean values $\hat{y}_i = f(x_i; \hat{\theta})$.
    pub fitted: Vec<f64>,
    /// Raw residuals $e_i = y_i - \hat{y}_i$.
    pub residuals: Vec<f64>,
    /// Weighted residual sum of squares $\operatorname{RSS}(\hat{\theta}) = \sum_i w_i e_i^2$.
    pub rss: f64,
    /// Unbiased residual variance $\hat{\sigma}^2 = \operatorname{RSS}(\hat{\theta}) / (n - p)$.
    pub sigma2: f64,
    /// Residual standard error $\hat{\sigma} = \sqrt{\hat{\sigma}^2}$.
    pub sigma: f64,
    /// Residual degrees of freedom $n - p$.
    pub df_resid: f64,
    /// Bates–Watts relative-offset convergence measure $\omega(\hat{\theta})$.
    pub relative_offset: f64,
    /// Gaussian log-likelihood evaluated at $\hat{\theta}$ and MLE $\hat{\sigma}^2_{\text{ML}} = \operatorname{RSS}/n$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion $-2\ell + 2(p + 1)$.
    pub aic: f64,
    /// Bayesian Information Criterion $-2\ell + \ln(n)(p + 1)$.
    pub bic: f64,
    /// Active covariance estimator kind.
    pub vcov_kind: VcovKind,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Total optimization iterations executed across Stage 1 and Stage 2.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
    /// Parameter names.
    pub param_names: Vec<String>,
    /// Stored observation weights (if non-uniform).
    weights: Option<Vec<f64>>,
    /// $n \times p$ unit-level signed contributions $c_i = B \tilde{f}_i \tilde{e}_i$ for AutoInfer 2.0.
    #[serde(with = "serde_mat")]
    unit_contributions: Mat<f64>,
    /// Optional stored evaluator enabling [`Predictable<MatRef<'_, f64>>`].
    #[serde(skip)]
    evaluator: Option<StoredNlsFn>,
}

impl NlsFit {
    /// Attach an owned [`NlsFunction`] to enable [`Predictable<MatRef<'_, f64>>`].
    #[must_use]
    pub fn with_function<F: NlsFunction + Send + Sync + 'static>(mut self, func: F) -> Self {
        self.evaluator = Some(StoredNlsFn(Arc::new(func)));
        self
    }

    /// Evaluate point predictions $f(x_{\text{new}}; \hat{\theta})$ using an explicit `func`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on non-finite inputs or evaluation failure.
    pub fn predict_values<F: NlsFunction + ?Sized>(
        &self,
        x_new: MatRef<'_, f64>,
        func: &F,
    ) -> SoResult<Vec<f64>> {
        validate_finite_mat("x_new", x_new)?;
        let mut out = vec![0.0_f64; x_new.nrows()];
        func.eval(x_new, &self.params, &mut out)?;
        Ok(out)
    }

    /// Compute Delta-method predictions, standard errors, mean CIs, and prediction intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-positive weights, or evaluation failure.
    pub fn predict_with_se<F: NlsFunction + ?Sized>(
        &self,
        x_new: MatRef<'_, f64>,
        func: &F,
        weights_new: Option<&[f64]>,
        alpha: f64,
    ) -> SoResult<NlsPrediction> {
        validate_finite_mat("x_new", x_new)?;
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NlsFit::predict_with_se alpha must lie in (0, 1), got {alpha}"
            )));
        }
        let m = x_new.nrows();
        let p = self.params.len();
        if let Some(wn) = weights_new {
            if wn.len() != m {
                return Err(SoError::DimensionMismatch {
                    context: "NlsFit::predict_with_se weights_new".to_owned(),
                    expected: m,
                    actual: wn.len(),
                });
            }
            for (i, &wi) in wn.iter().enumerate() {
                if !wi.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "weights_new".to_owned(),
                        index: i,
                    });
                }
                if wi <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "weights_new must be strictly positive, got weights_new[{i}] = {wi}"
                    )));
                }
            }
        }
        let mut mean = vec![0.0_f64; m];
        let mut jac = Mat::<f64>::zeros(m, p);
        func.eval_and_jacobian(x_new, &self.params, &mut mean, &mut jac)?;

        let t_dist = StudentT::new(self.df_resid.max(1.0))?;
        let t_crit = t_dist.ppf(1.0 - 0.5 * alpha);
        let level = 1.0 - alpha;

        let mut se_mean = Vec::with_capacity(m);
        let mut se_pred = Vec::with_capacity(m);
        let mut mean_ci = Vec::with_capacity(m);
        let mut pred_ci = Vec::with_capacity(m);
        let mut f_row = vec![0.0_f64; p];

        for i in 0..m {
            for (j, slot) in f_row.iter_mut().enumerate() {
                *slot = jac[(i, j)];
            }
            let v_mean = quad_form(&f_row, self.vcov.as_ref())?.max(0.0);
            let wi = weights_new.map_or(1.0, |w| w[i]);
            let sm = v_mean.sqrt();
            let sp = (v_mean + self.sigma2 / wi).max(0.0).sqrt();
            se_mean.push(sm);
            se_pred.push(sp);
            mean_ci.push(ConfInt::new(
                mean[i] - t_crit * sm,
                mean[i] + t_crit * sm,
                level,
            )?);
            pred_ci.push(ConfInt::new(
                mean[i] - t_crit * sp,
                mean[i] + t_crit * sp,
                level,
            )?);
        }

        Ok(NlsPrediction {
            mean,
            se_mean,
            se_pred,
            mean_ci,
            pred_ci,
        })
    }

    /// Compute exact Bates & Watts (1988) profile-$t$ confidence intervals for every parameter
    /// (R `MASS::confint.nls` / `profile.nls` parity).
    ///
    /// Holds the full-model residual variance $\hat{\sigma}^2 = \operatorname{RSS}(\hat{\theta})/(n-p)$
    /// fixed and locates the exact roots of $\zeta_j(\tau) = \pm t_{n-p, 1-\alpha/2}$ via
    /// warm-started constrained Levenberg–Marquardt profiling and Brent–Dekker root finding.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `alpha`, dimension mismatch, or evaluation failure.
    pub fn profile_confint<F: NlsFunction + ?Sized>(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        func: &F,
        alpha: f64,
    ) -> SoResult<Vec<NlsProfileCi>> {
        let (n, _) = validate_xy("NlsFit::profile_confint", x, y)?;
        if n != self.n_obs {
            return Err(SoError::DimensionMismatch {
                context: "NlsFit::profile_confint n_obs".to_owned(),
                expected: self.n_obs,
                actual: n,
            });
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NlsFit::profile_confint alpha must lie in (0, 1), got {alpha}"
            )));
        }
        let p = self.params.len();
        let sqrt_w: Vec<f64> = match self.weights {
            Some(ref w) => w.iter().map(|&wi| wi.sqrt()).collect(),
            None => vec![1.0_f64; n],
        };
        let t_dist = StudentT::new(self.df_resid.max(1.0))?;
        let t_crit = t_dist.ppf(1.0 - 0.5 * alpha);
        let level = 1.0 - alpha;
        let sigma2_full = self.sigma2.max(1e-300);

        let mut results = Vec::with_capacity(p);
        for j in 0..p {
            let theta_j_hat = self.params[j];
            let b_jj = self.bread[(j, j)].max(1e-30);
            let se_j = (sigma2_full * b_jj).sqrt().max(1e-12);
            let tangent: Vec<f64> = (0..p)
                .filter(|&k| k != j)
                .map(|k| self.bread[(k, j)] / b_jj)
                .collect();
            let base_minus_j: Vec<f64> =
                (0..p).filter(|&k| k != j).map(|k| self.params[k]).collect();

            let eval_profile = |tau: f64, warm_minus_j: &[f64]| -> SoResult<(f64, Vec<f64>)> {
                let (rss_tau, best_minus) = if p == 1 {
                    let mut f_buf = vec![0.0_f64; n];
                    func.eval(x, &[tau], &mut f_buf)?;
                    let mut rss_acc = 0.0_f64;
                    for i in 0..n {
                        let r = sqrt_w[i] * (y[i] - f_buf[i]);
                        rss_acc += r * r;
                    }
                    (rss_acc, Vec::new())
                } else {
                    let obj = ConstrainedNlsLsObj {
                        x,
                        y,
                        sqrt_w: &sqrt_w,
                        func,
                        fixed_idx: j,
                        fixed_val: tau,
                        p_full: p,
                    };
                    let lm_cfg = LevenbergMarquardtConfig {
                        optim: OptimConfig {
                            max_iter: 150,
                            grad_tol: 1e-9,
                            f_tol: 1e-13,
                            x_tol: 1e-13,
                        },
                        ..LevenbergMarquardtConfig::default()
                    };
                    let res = minimize_levenberg_marquardt(&obj, warm_minus_j, &lm_cfg)?;
                    (2.0 * res.value, res.x)
                };
                let diff = (rss_tau - self.rss).max(0.0);
                let sgn = if tau >= theta_j_hat { 1.0 } else { -1.0 };
                let zeta = sgn * (diff / sigma2_full).sqrt();
                Ok((zeta, best_minus))
            };

            let solve_side = |dir: f64| -> SoResult<(f64, bool)> {
                let mut prev_tau = theta_j_hat;
                let mut prev_minus = base_minus_j.clone();
                let mut bracket: Option<(f64, f64, Vec<f64>)> = None;
                let base_step = 0.5 * t_crit * se_j;

                for k in 0..=20 {
                    let step = base_step * (1u64 << k) as f64;
                    let tau = theta_j_hat + dir * step;
                    let warm: Vec<f64> = if k == 0 {
                        base_minus_j
                            .iter()
                            .zip(tangent.iter())
                            .map(|(&b0, &tk)| b0 + tk * (tau - theta_j_hat))
                            .collect()
                    } else {
                        prev_minus
                            .iter()
                            .zip(tangent.iter())
                            .map(|(&b0, &tk)| b0 + tk * (tau - prev_tau))
                            .collect()
                    };
                    let Ok((zeta, next_minus)) = eval_profile(tau, &warm) else {
                        // Try a finer bracket step if evaluation failed far away
                        break;
                    };
                    if dir * zeta >= t_crit {
                        bracket = Some((prev_tau, tau, prev_minus));
                        break;
                    }
                    prev_tau = tau;
                    prev_minus = next_minus;
                }

                let Some((t0, t1, warm_base)) = bracket else {
                    let inf_val = if dir < 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                    return Ok((inf_val, true));
                };

                let (a, b) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
                let target = dir * t_crit;
                let tol = (1e-9 * se_j).max(1e-12);
                let root = brent_root_try(
                    |tau| {
                        let warm: Vec<f64> = warm_base
                            .iter()
                            .zip(tangent.iter())
                            .map(|(&b0, &tk)| b0 + tk * (tau - t0))
                            .collect();
                        let (zeta, _) = eval_profile(tau, &warm)?;
                        Ok(zeta - target)
                    },
                    a,
                    b,
                    tol,
                    80,
                )?;
                Ok((root, false))
            };

            let (lower, unbounded_lower) = solve_side(-1.0)?;
            let (upper, unbounded_upper) = solve_side(1.0)?;
            results.push(NlsProfileCi {
                param_name: self.param_names[j].clone(),
                lower,
                upper,
                level,
                unbounded_lower,
                unbounded_upper,
            });
        }
        Ok(results)
    }

    /// Convert parameter estimates into a composable [`EstimateVec`] aligned to `sample`.
    ///
    /// Uses exact $1/n$-scaled unit contributions $c_i = B \tilde{f}_i \tilde{e}_i$ satisfying
    /// $\sum_{i=1}^n c_i = 0$ at the FOC and $\sum_{i=1}^n c_i c_i^\top = \hat{V}_{\text{HC0}}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `sample.len() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.to_estimate_vec_rows(&sample.rows())
    }

    /// Convert parameter estimates into a composable [`EstimateVec`] aligned to explicit [`Rows`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `rows.len() != self.n_obs`.
    pub fn to_estimate_vec_rows(&self, rows: &Rows) -> SoResult<EstimateVec> {
        let n = self.unit_contributions.nrows();
        let p = self.params.len();
        if rows.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "NlsFit::to_estimate_vec rows".to_owned(),
                expected: n,
                actual: rows.len(),
            });
        }
        let mut ests = Vec::with_capacity(p);
        let mut col = vec![0.0_f64; n];
        for j in 0..p {
            for (i, slot) in col.iter_mut().enumerate() {
                *slot = self.unit_contributions[(i, j)];
            }
            ests.push(Estimate::from_contributions(
                rows,
                self.params[j],
                &col,
                self.param_names[j].clone(),
            )?);
        }
        EstimateVec::new(ests)?.with_names(self.param_names.clone())
    }

    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("DF Residual".to_owned(), format!("{:.0}", self.df_resid)),
            (
                "Residual SE (sigma)".to_owned(),
                format!("{:.6}", self.sigma),
            ),
            ("RSS".to_owned(), format!("{:.6}", self.rss)),
            (
                "Relative Offset (omega)".to_owned(),
                format!("{:.3e}", self.relative_offset),
            ),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ("VCOV".to_owned(), format!("{:?}", self.vcov_kind)),
            ("Converged".to_owned(), format!("{}", self.converged)),
        ];
        let coefs = CoefTableInput {
            names: &self.param_names,
            estimates: &self.params,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Nonlinear Least Squares (NLS) Results",
            metadata,
            &coefs,
            vec![],
        )
    }
}

impl Predictable<MatRef<'_, f64>> for NlsFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        let func = self.evaluator.as_ref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "NlsFit::predict requires an attached NlsFunction (use NlsModel::fit_with_predictor or NlsFit::with_function, or call predict_values)".to_owned(),
            )
        })?;
        self.predict_values(*input, func.0.as_ref())
    }
}

impl TabularFit for NlsFit {
    fn model_label(&self) -> String {
        "NLS".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let p = self.params.len();
        (0..p)
            .map(|i| CoefficientRow {
                name: self.param_names[i].clone(),
                estimate: self.params[i],
                std_error: self.std_errors[i],
                statistic: self.t_values[i],
                p_value: self.p_values[i],
                conf_int: self.conf_int[i],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        let p = self.params.len();
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: p as f64,
            df_resid: self.df_resid,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: if self.weights.is_some() {
                WeightKind::Analytic
            } else {
                WeightKind::Uniform
            },
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for NlsFit {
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

    fn residual_df(&self) -> Option<f64> {
        Some(self.df_resid)
    }
}

impl HypothesisTarget for NlsFit {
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
        self.vcov_kind
    }

    fn weight_kind(&self) -> WeightKind {
        if self.weights.is_some() {
            WeightKind::Analytic
        } else {
            WeightKind::Uniform
        }
    }

    fn residual_df(&self) -> Option<f64> {
        Some(self.df_resid)
    }
}

// ============================================================================
// 3. Internal NLS Objectives & NlsModel Estimator
// ============================================================================

struct NlsBoundedObj<'a, F: NlsFunction + ?Sized> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    sqrt_w: Option<&'a [f64]>,
    func: &'a F,
}

impl<F: NlsFunction + ?Sized> ScalarObjective for NlsBoundedObj<'_, F> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let n = self.y.len();
        let mut f_buf = vec![0.0_f64; n];
        self.func.eval(self.x, theta, &mut f_buf)?;
        let mut rss = 0.0_f64;
        if let Some(sw) = self.sqrt_w {
            for i in 0..n {
                let r = sw[i] * (f_buf[i] - self.y[i]);
                rss += r * r;
            }
        } else {
            for i in 0..n {
                let r = f_buf[i] - self.y[i];
                rss += r * r;
            }
        }
        Ok(0.5 * rss)
    }
}

impl<F: NlsFunction + ?Sized> DiffObjective for NlsBoundedObj<'_, F> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let n = self.y.len();
        let p = theta.len();
        let mut f_buf = vec![0.0_f64; n];
        let mut jac = Mat::<f64>::zeros(n, p);
        self.func
            .eval_and_jacobian(self.x, theta, &mut f_buf, &mut jac)?;
        let mut r = vec![0.0_f64; n];
        let mut rss = 0.0_f64;
        if let Some(sw) = self.sqrt_w {
            for i in 0..n {
                let ri = sw[i] * (f_buf[i] - self.y[i]);
                r[i] = ri;
                rss += ri * ri;
            }
            for (j, gslot) in grad.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += (sw[i] * jac[(i, j)]) * r[i];
                }
                *gslot = acc;
            }
        } else {
            for i in 0..n {
                let ri = f_buf[i] - self.y[i];
                r[i] = ri;
                rss += ri * ri;
            }
            for (j, gslot) in grad.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += jac[(i, j)] * r[i];
                }
                *gslot = acc;
            }
        }
        Ok(0.5 * rss)
    }
}

struct ConstrainedNlsLsObj<'a, F: NlsFunction + ?Sized> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    sqrt_w: &'a [f64],
    func: &'a F,
    fixed_idx: usize,
    fixed_val: f64,
    p_full: usize,
}

impl<F: NlsFunction + ?Sized> ConstrainedNlsLsObj<'_, F> {
    fn expand(&self, theta_sub: &[f64]) -> Vec<f64> {
        let mut full = Vec::with_capacity(self.p_full);
        let mut src = 0usize;
        for k in 0..self.p_full {
            if k == self.fixed_idx {
                full.push(self.fixed_val);
            } else {
                full.push(theta_sub[src]);
                src += 1;
            }
        }
        full
    }
}

impl<F: NlsFunction + ?Sized> LeastSquaresObjective for ConstrainedNlsLsObj<'_, F> {
    fn residual_len(&self) -> usize {
        self.y.len()
    }

    fn residuals(&self, theta_sub: &[f64], out: &mut [f64]) -> SoResult<()> {
        let full = self.expand(theta_sub);
        self.func.eval(self.x, &full, out)?;
        for i in 0..out.len() {
            out[i] = self.sqrt_w[i] * (out[i] - self.y[i]);
        }
        Ok(())
    }

    fn jacobian(&self, theta_sub: &[f64]) -> SoResult<Mat<f64>> {
        let n = self.y.len();
        let full = self.expand(theta_sub);
        let mut jac_full = Mat::<f64>::zeros(n, self.p_full);
        self.func.jacobian(self.x, &full, &mut jac_full)?;
        let p_sub = self.p_full - 1;
        let mut jac_sub = Mat::<f64>::zeros(n, p_sub);
        let mut dst = 0usize;
        for k in 0..self.p_full {
            if k == self.fixed_idx {
                continue;
            }
            for i in 0..n {
                jac_sub[(i, dst)] = self.sqrt_w[i] * jac_full[(i, k)];
            }
            dst += 1;
        }
        Ok(jac_sub)
    }
}

/// Nonlinear Least Squares (NLS) estimator (Bates & Watts 1988; R `stats::nls` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct NlsModel;

impl NlsModel {
    /// Fit a nonlinear least-squares model $y_i = f(x_i; \theta) + \varepsilon_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, singular Jacobian at the
    /// solution, or evaluation failure.
    pub fn fit<F: NlsFunction + ?Sized>(
        x: MatRef<'_, f64>,
        y: &[f64],
        func: &F,
        theta_init: &[f64],
        config: &NlsConfig,
        param_names: Option<&[String]>,
    ) -> SoResult<NlsFit> {
        let (n, _) = validate_xy("NlsModel::fit", x, y)?;
        let p = theta_init.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "NlsModel::fit requires at least 1 parameter in theta_init".to_owned(),
            ));
        }
        validate_finite_slice("theta_init", theta_init)?;
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "NlsModel::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        config.validate(n, p)?;
        let names = match param_names {
            Some(nm) => resolve_col_names(p, Some(nm))?,
            None => (0..p).map(|j| format!("theta{j}")).collect(),
        };

        let sqrt_w: Option<Vec<f64>> = config
            .weights
            .as_ref()
            .map(|w| w.iter().map(|&wi| wi.sqrt()).collect());
        let wy_norm_sq: f64 = match sqrt_w {
            Some(ref sw) => y
                .iter()
                .zip(sw.iter())
                .map(|(&yi, &swi)| {
                    let v = swi * yi;
                    v * v
                })
                .sum(),
            None => y.iter().map(|&yi| yi * yi).sum(),
        };
        let exact_fit_thresh = 100.0 * f64::EPSILON * f64::EPSILON * (wy_norm_sq + 1.0);

        let has_active_bounds = config.bounds.as_ref().is_some_and(|b| !b.is_unbounded());

        let mut f_buf = vec![0.0_f64; n];
        let mut f_trial = vec![0.0_f64; n];
        let mut e_tilde = vec![0.0_f64; n];
        let mut jac = Mat::<f64>::zeros(n, p);
        let mut jtj = Mat::<f64>::zeros(p, p);
        let mut jte = vec![0.0_f64; p];
        let mut rss: f64;
        let mut rel_offset = f64::INFINITY;
        let mut total_iters = 0usize;
        let mut converged = false;

        let apply_weights_to_jac = |jac_m: &mut Mat<f64>, sw_opt: Option<&[f64]>| {
            if let Some(sw) = sw_opt {
                for j in 0..p {
                    for (i, &swi) in sw.iter().enumerate() {
                        jac_m[(i, j)] *= swi;
                    }
                }
            }
        };

        let compute_e_and_rss = |f_cur: &[f64], e_out: &mut [f64], sw_opt: Option<&[f64]>| -> f64 {
            let mut acc = 0.0_f64;
            if let Some(sw) = sw_opt {
                for ((et, &yi), (&fi, &swi)) in e_out
                    .iter_mut()
                    .zip(y.iter())
                    .zip(f_cur.iter().zip(sw.iter()))
                {
                    let v = swi * (yi - fi);
                    *et = v;
                    acc += v * v;
                }
            } else {
                for ((et, &yi), &fi) in e_out.iter_mut().zip(y.iter()).zip(f_cur.iter()) {
                    let v = yi - fi;
                    *et = v;
                    acc += v * v;
                }
            }
            acc
        };

        let accumulate_normal_eqs =
            |jac_m: MatRef<'_, f64>, e_cur: &[f64], h_out: &mut Mat<f64>, g_out: &mut [f64]| {
                for j in 0..p {
                    let mut gj = 0.0_f64;
                    let mut djj = 0.0_f64;
                    for (i, &ei) in e_cur.iter().enumerate() {
                        let fij = jac_m[(i, j)];
                        gj += fij * ei;
                        djj += fij * fij;
                    }
                    g_out[j] = gj;
                    h_out[(j, j)] = djj;
                    for k in (j + 1)..p {
                        let mut djk = 0.0_f64;
                        for i in 0..n {
                            djk += jac_m[(i, j)] * jac_m[(i, k)];
                        }
                        h_out[(j, k)] = djk;
                        h_out[(k, j)] = djk;
                    }
                }
            };

        let mut theta: Vec<f64>;
        if has_active_bounds {
            let bounds = config.bounds.as_ref().ok_or_else(|| {
                SoError::InvalidInput("missing bounds in bounded NLS branch".to_owned())
            })?;
            let mut x0 = theta_init.to_vec();
            bounds.project(&mut x0);
            let obj = NlsBoundedObj {
                x,
                y,
                sqrt_w: sqrt_w.as_deref(),
                func,
            };
            let lbfgs_cfg = LbfgsConfig {
                optim: config.optim.clone(),
                ..LbfgsConfig::default()
            };
            let res = minimize_lbfgs_b(&obj, &x0, bounds, &lbfgs_cfg)?;
            theta = res.x;
            total_iters = res.iterations;
            converged = res.converged;

            func.eval_and_jacobian(x, &theta, &mut f_buf, &mut jac)?;
            apply_weights_to_jac(&mut jac, sqrt_w.as_deref());
            rss = compute_e_and_rss(&f_buf, &mut e_tilde, sqrt_w.as_deref());
            accumulate_normal_eqs(jac.as_ref(), &e_tilde, &mut jtj, &mut jte);
            if rss <= exact_fit_thresh {
                rel_offset = 0.0;
                converged = true;
            }
        } else {
            // Fused zero-allocation Levenberg-Marquardt + exact Bates-Watts Gauss-Newton loop.
            theta = theta_init.to_vec();
            func.eval_and_jacobian(x, &theta, &mut f_buf, &mut jac)?;
            apply_weights_to_jac(&mut jac, sqrt_w.as_deref());
            rss = compute_e_and_rss(&f_buf, &mut e_tilde, sqrt_w.as_deref());

            let max_total_iter = config.optim.max_iter.saturating_add(config.max_gn_iter);
            let mut jtj_damp = Mat::<f64>::zeros(p, p);
            let mut u1_work = vec![0.0_f64; p];
            let mut diag_scale = vec![0.0_f64; p];
            let mut delta = vec![0.0_f64; p];
            let mut theta_trial = vec![0.0_f64; p];
            let mut lambda_lm = 1e-6_f64;
            let mut nu = 2.0_f64;
            let mut jtj_valid = false;
            let mut stop_after_check = false;

            for _ in 0..max_total_iter {
                if !jtj_valid {
                    accumulate_normal_eqs(jac.as_ref(), &e_tilde, &mut jtj, &mut jte);
                    jtj_valid = true;
                }
                if rss <= exact_fit_thresh {
                    rel_offset = 0.0;
                    converged = true;
                    break;
                }

                let chol_undamped = CholeskySolver::factor(jtj.as_ref()).ok();
                if let Some(ref chol) = chol_undamped {
                    u1_work.copy_from_slice(&jte);
                    if solve_lower_in_place(chol.lower_factor(), &mut u1_work).is_ok() {
                        let u1_sq: f64 = u1_work.iter().map(|&v| v * v).sum();
                        if u1_sq.is_finite() && u1_sq <= rss * (1.0 + 1e-9) {
                            let orth_sq = (rss - u1_sq).max(f64::EPSILON * f64::EPSILON);
                            rel_offset = (((n - p) as f64 / (p as f64)) * (u1_sq / orth_sq)).sqrt();
                            if rel_offset <= config.conv_tol {
                                converged = true;
                                break;
                            }
                        }
                    }
                }
                if stop_after_check {
                    break;
                }

                for (j, d_slot) in diag_scale.iter_mut().enumerate() {
                    *d_slot = (*d_slot).max(jtj[(j, j)]).max(1e-12);
                }

                let mut accepted = false;
                let mut step_stalled = false;
                let mut tiny_progress = false;

                for _ in 0..25 {
                    let solved = if lambda_lm == 0.0 {
                        if let Some(ref chol) = chol_undamped {
                            delta.copy_from_slice(&jte);
                            solve_lower_in_place(chol.lower_factor(), &mut delta).is_ok()
                                && solve_lower_transpose_in_place(chol.lower_factor(), &mut delta)
                                    .is_ok()
                                && delta.iter().all(|v| v.is_finite())
                        } else {
                            false
                        }
                    } else {
                        for c in 0..p {
                            for r in 0..p {
                                jtj_damp[(r, c)] = jtj[(r, c)];
                            }
                            jtj_damp[(c, c)] += lambda_lm * diag_scale[c];
                        }
                        if let Ok(chol_d) = CholeskySolver::factor(jtj_damp.as_ref()) {
                            delta.copy_from_slice(&jte);
                            solve_lower_in_place(chol_d.lower_factor(), &mut delta).is_ok()
                                && solve_lower_transpose_in_place(chol_d.lower_factor(), &mut delta)
                                    .is_ok()
                                && delta.iter().all(|v| v.is_finite())
                        } else {
                            false
                        }
                    };

                    if !solved {
                        if lambda_lm == 0.0 {
                            lambda_lm = 1e-6;
                            nu = 2.0;
                        } else {
                            lambda_lm *= nu;
                            nu = (nu * 2.0).min(1e6);
                        }
                        if lambda_lm > 1e12 {
                            break;
                        }
                        continue;
                    }

                    let step_norm = inf_norm(&delta);
                    let theta_scale = inf_norm(&theta) + 1.0;
                    if step_norm <= config.optim.x_tol * theta_scale
                        && (lambda_lm == 0.0 || lambda_lm > 1e10)
                    {
                        step_stalled = true;
                        break;
                    }

                    for ((tt, &th), &d) in
                        theta_trial.iter_mut().zip(theta.iter()).zip(delta.iter())
                    {
                        *tt = th + d;
                    }

                    let trial_rss = if func.eval(x, &theta_trial, &mut f_trial).is_ok() {
                        let mut acc = 0.0_f64;
                        let mut all_fin = true;
                        if let Some(ref sw) = sqrt_w {
                            for ((&yi, &fi), &swi) in y.iter().zip(f_trial.iter()).zip(sw.iter()) {
                                let et = swi * (yi - fi);
                                if !et.is_finite() {
                                    all_fin = false;
                                    break;
                                }
                                acc += et * et;
                            }
                        } else {
                            for (&yi, &fi) in y.iter().zip(f_trial.iter()) {
                                let et = yi - fi;
                                if !et.is_finite() {
                                    all_fin = false;
                                    break;
                                }
                                acc += et * et;
                            }
                        }
                        if all_fin { Some(acc) } else { None }
                    } else {
                        None
                    };

                    if let Some(rss_t) = trial_rss
                        && rss_t < rss
                    {
                        let mut pred_red = 0.0_f64;
                        for ((&dj, &gj), &sc) in delta.iter().zip(jte.iter()).zip(diag_scale.iter())
                        {
                            pred_red += dj * gj + lambda_lm * sc * dj * dj;
                        }
                        let rho = if pred_red > 0.0 {
                            (rss - rss_t) / pred_red
                        } else {
                            1.0
                        };
                        let prev_rss = rss;
                        theta.copy_from_slice(&theta_trial);
                        std::mem::swap(&mut f_buf, &mut f_trial);
                        rss = compute_e_and_rss(&f_buf, &mut e_tilde, sqrt_w.as_deref());
                        total_iters += 1;

                        if rho > 0.75 && lambda_lm <= 1e-6 {
                            lambda_lm = 0.0;
                        } else if lambda_lm > 0.0 {
                            let fac = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                            lambda_lm = (lambda_lm * fac).max(1e-12);
                        }
                        nu = 2.0;

                        if func.has_fused_eval_jac() {
                            func.eval_and_jacobian(x, &theta, &mut f_trial, &mut jac)?;
                        } else {
                            func.jacobian(x, &theta, &mut jac)?;
                        }
                        apply_weights_to_jac(&mut jac, sqrt_w.as_deref());
                        jtj_valid = false;
                        accepted = true;
                        if (prev_rss - rss) <= config.optim.f_tol * (rss + 1.0)
                            && step_norm <= 1e-12 * theta_scale
                        {
                            tiny_progress = true;
                        }
                        break;
                    }

                    if lambda_lm == 0.0 {
                        lambda_lm = 1e-6;
                        nu = 2.0;
                    } else {
                        lambda_lm *= nu;
                        nu = (nu * 2.0).min(1e6);
                    }
                    if lambda_lm > 1e12 {
                        break;
                    }
                }

                if !accepted || step_stalled {
                    break;
                }
                if tiny_progress {
                    stop_after_check = true;
                }
            }

            if !jtj_valid {
                accumulate_normal_eqs(jac.as_ref(), &e_tilde, &mut jtj, &mut jte);
            }
        }

        let residuals: Vec<f64> = y
            .iter()
            .zip(f_buf.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();

        let mut bread = match EquilibratedCholesky::factor_strict(jtj.as_ref(), "NlsModel::fit") {
            Ok(chol) => chol.inverse()?,
            Err(_) => {
                let qr_final = ColPivQrSolver::factor_equilibrated(jac.as_ref())?;
                if qr_final.rank() < p {
                    return Err(SoError::SingularMatrix(format!(
                        "NlsModel::fit: Jacobian is rank-deficient at solution (rank {} < {p})",
                        qr_final.rank()
                    )));
                }
                if !rel_offset.is_finite() {
                    if rss <= exact_fit_thresh {
                        rel_offset = 0.0;
                    } else {
                        let delta_q =
                            col_to_vec(qr_final.solve_ls(col_ref_from_slice(&e_tilde))?.as_ref());
                        let proj = mat_vec_mul(jac.as_ref(), &delta_q)?;
                        let u1_sq = dot(&proj, &proj)?.max(0.0);
                        let orth_sq = (rss - u1_sq).max(f64::EPSILON * f64::EPSILON);
                        rel_offset = (((n - p) as f64 / (p as f64)) * (u1_sq / orth_sq)).sqrt();
                    }
                }
                qr_final.xtx_pinv()?
            }
        };
        symmetrize(&mut bread)?;

        if !rel_offset.is_finite() {
            if rss <= exact_fit_thresh {
                rel_offset = 0.0;
            } else if let Ok(chol) = CholeskySolver::factor(jtj.as_ref()) {
                let mut u1 = jte.clone();
                if solve_lower_in_place(chol.lower_factor(), &mut u1).is_ok() {
                    let u1_sq: f64 = u1.iter().map(|&v| v * v).sum();
                    let orth_sq = (rss - u1_sq).max(f64::EPSILON * f64::EPSILON);
                    rel_offset = (((n - p) as f64 / (p as f64)) * (u1_sq / orth_sq)).sqrt();
                }
            }
        }
        if !rel_offset.is_finite() {
            let qr_final = ColPivQrSolver::factor_equilibrated(jac.as_ref())?;
            let delta_q = col_to_vec(qr_final.solve_ls(col_ref_from_slice(&e_tilde))?.as_ref());
            let proj = mat_vec_mul(jac.as_ref(), &delta_q)?;
            let u1_sq = dot(&proj, &proj)?.max(0.0);
            let orth_sq = (rss - u1_sq).max(f64::EPSILON * f64::EPSILON);
            rel_offset = (((n - p) as f64 / (p as f64)) * (u1_sq / orth_sq)).sqrt();
        }

        let df_resid = (n - p) as f64;
        let sigma2 = rss / df_resid;
        let sigma = sigma2.max(0.0).sqrt();

        let (vcov, unit_contributions) = if config.vcov == VcovKind::Homoskedastic {
            let vcov = Mat::from_fn(p, p, |r, c| sigma2 * bread[(r, c)]);
            // Unit contributions C = S * B where S_ik = jac_ik * e_tilde_i
            let mut unit_c = Mat::<f64>::zeros(n, p);
            for j in 0..p {
                for k in 0..p {
                    let bkj = bread[(k, j)];
                    for i in 0..n {
                        unit_c[(i, j)] += jac[(i, k)] * bkj;
                    }
                }
                for (i, &ei) in e_tilde.iter().enumerate() {
                    unit_c[(i, j)] *= ei;
                }
            }
            (vcov, unit_c)
        } else {
            let mut scores = Mat::<f64>::zeros(n, p);
            for j in 0..p {
                for (i, &ei) in e_tilde.iter().enumerate() {
                    scores[(i, j)] = jac[(i, j)] * ei;
                }
            }
            let mut hat_diag = vec![0.0_f64; n];
            for j in 0..p {
                let bjj = bread[(j, j)];
                for (i, hi) in hat_diag.iter_mut().enumerate() {
                    let fij = jac[(i, j)];
                    *hi += fij * fij * bjj;
                }
                for k in (j + 1)..p {
                    let two_bjk = 2.0 * bread[(j, k)];
                    for (i, hi) in hat_diag.iter_mut().enumerate() {
                        *hi += jac[(i, j)] * jac[(i, k)] * two_bjk;
                    }
                }
            }
            for hi in &mut hat_diag {
                *hi = hi.clamp(0.0, 1.0 - 1e-12);
            }
            let req = VcovRequest::new(config.vcov, df_resid)
                .with_sigma2(sigma2)
                .with_hat_diag(&hat_diag);
            let vcov = compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &req)?;
            let unit_c = mat_mul(scores.as_ref(), bread.as_ref())?;
            (vcov, unit_c)
        };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&theta, &std_errors, df_resid, config.alpha)?;

        let nf = n as f64;
        let sum_log_w: f64 = match config.weights {
            Some(ref w) => w.iter().map(|&wi| wi.ln()).sum(),
            None => 0.0,
        };
        let sigma2_ml = (rss / nf).max(1e-300);
        let log_likelihood =
            -nf * HALF_LN_2PI - 0.5 * nf * sigma2_ml.ln() - 0.5 * nf + 0.5 * sum_log_w;
        let k_aic = (p + 1) as f64;
        let aic = -2.0 * log_likelihood + 2.0 * k_aic;
        let bic = -2.0 * log_likelihood + nf.ln() * k_aic;

        let converged = converged || rel_offset <= config.conv_tol;

        Ok(NlsFit {
            params: theta,
            vcov,
            bread,
            std_errors,
            t_values,
            p_values,
            conf_int,
            fitted: f_buf,
            residuals,
            rss,
            sigma2,
            sigma,
            df_resid,
            relative_offset: rel_offset,
            log_likelihood,
            aic,
            bic,
            vcov_kind: config.vcov,
            n_obs: n,
            iterations: total_iters,
            converged,
            param_names: names,
            weights: config.weights.clone(),
            unit_contributions,
            evaluator: None,
        })
    }

    /// Fit an NLS model and retain the owned `func` on [`NlsFit`] so [`Predictable<MatRef<'_, f64>>`]
    /// works directly without passing `func` again.
    ///
    /// # Errors
    ///
    /// Propagates all errors from [`Self::fit`].
    pub fn fit_with_predictor<F: NlsFunction + Send + Sync + 'static>(
        x: MatRef<'_, f64>,
        y: &[f64],
        func: F,
        theta_init: &[f64],
        config: &NlsConfig,
        param_names: Option<&[String]>,
    ) -> SoResult<NlsFit> {
        let fit = Self::fit(x, y, &func, theta_init, config, param_names)?;
        Ok(fit.with_function(func))
    }
}

// ============================================================================
// 4. NLME Function Trait, Dual Adapter, Config & Fit
// ============================================================================

/// Nonlinear mixed-effects mean function $f(x_{gj}; \beta, b_g)$ for [`NlmeModel`].
pub trait NlmeFunction: Sync {
    /// Evaluate $f(x_{gj}; \beta, b_g)$ for every row in `x_g` into `f_out`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if evaluation fails or yields non-finite values.
    fn eval(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        f_out: &mut [f64],
    ) -> SoResult<()>;

    /// Evaluate fixed-effect Jacobian $X_g = \partial f / \partial \beta^\top$ ($n_g \times p$)
    /// and random-effect Jacobian $Z_g = \partial f / \partial b_g^\top$ ($n_g \times q$).
    ///
    /// The default implementation uses scale-adaptive central finite differences.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if evaluation fails or yields non-finite derivatives.
    fn jacobians(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        x_jac: &mut Mat<f64>,
        z_jac: &mut Mat<f64>,
    ) -> SoResult<()> {
        let ng = x_g.nrows();
        let p = beta.len();
        let q = b_g.len();
        let scale = f64::EPSILON.cbrt();
        let mut f_plus = vec![0.0_f64; ng];
        let mut f_minus = vec![0.0_f64; ng];

        let mut b_work = beta.to_vec();
        for j in 0..p {
            let bj = beta[j];
            let h = scale * bj.abs().max(1.0);
            let bp = bj + h;
            let bm = bj - h;
            b_work[j] = bp;
            self.eval(x_g, &b_work, b_g, &mut f_plus)?;
            b_work[j] = bm;
            self.eval(x_g, &b_work, b_g, &mut f_minus)?;
            b_work[j] = bj;
            let span = bp - bm;
            for i in 0..ng {
                let d = (f_plus[i] - f_minus[i]) / span;
                if !d.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "NlmeFunction::jacobians non-finite d/dbeta at ({i}, {j})"
                    )));
                }
                x_jac[(i, j)] = d;
            }
        }

        let mut r_work = b_g.to_vec();
        for k in 0..q {
            let rk = b_g[k];
            let h = scale * rk.abs().max(1.0);
            let rp = rk + h;
            let rm = rk - h;
            r_work[k] = rp;
            self.eval(x_g, beta, &r_work, &mut f_plus)?;
            r_work[k] = rm;
            self.eval(x_g, beta, &r_work, &mut f_minus)?;
            r_work[k] = rk;
            let span = rp - rm;
            for i in 0..ng {
                let d = (f_plus[i] - f_minus[i]) / span;
                if !d.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "NlmeFunction::jacobians non-finite d/db at ({i}, {k})"
                    )));
                }
                z_jac[(i, k)] = d;
            }
        }
        Ok(())
    }

    /// Jointly evaluate $f_g$, $X_g$, and $Z_g$ for a group block.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::eval`] and [`Self::jacobians`].
    fn eval_and_jacobians(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        f_out: &mut [f64],
        x_jac: &mut Mat<f64>,
        z_jac: &mut Mat<f64>,
    ) -> SoResult<()> {
        self.eval(x_g, beta, b_g, f_out)?;
        self.jacobians(x_g, beta, b_g, x_jac, z_jac)
    }

    /// Whether [`Self::eval_and_jacobians`] computes values and derivatives in a single fused pass
    /// cheaper than calling [`Self::eval`] and [`Self::jacobians`] separately.
    #[inline]
    fn has_fused_eval_jac(&self) -> bool {
        false
    }
}

/// Forward-mode [`Dual`] adapter implementing [`NlmeFunction`] for any row-wise closure
/// `G: Fn(&[f64], &[Dual], &[Dual]) -> Dual + Sync`.
#[derive(Debug, Clone, Copy)]
pub struct AdNlmeFunction<G>(pub G);

impl<G> AdNlmeFunction<G>
where
    G: Fn(&[f64], &[Dual], &[Dual]) -> Dual + Sync,
{
    /// Wrap a row-wise `(x_row, beta, b_g) -> Dual` closure as an [`NlmeFunction`].
    #[must_use]
    pub const fn new(func: G) -> Self {
        Self(func)
    }
}

impl<G> NlmeFunction for AdNlmeFunction<G>
where
    G: Fn(&[f64], &[Dual], &[Dual]) -> Dual + Sync,
{
    fn eval(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        f_out: &mut [f64],
    ) -> SoResult<()> {
        let ng = x_g.nrows();
        let d = x_g.ncols();
        if f_out.len() != ng {
            return Err(SoError::DimensionMismatch {
                context: "AdNlmeFunction::eval f_out".to_owned(),
                expected: ng,
                actual: f_out.len(),
            });
        }
        let beta_d: Vec<Dual> = beta.iter().map(|&v| Dual::constant(v)).collect();
        let b_d: Vec<Dual> = b_g.iter().map(|&v| Dual::constant(v)).collect();
        let mut row = vec![0.0_f64; d];
        for (i, slot) in f_out.iter_mut().enumerate() {
            for (c, rslot) in row.iter_mut().enumerate() {
                *rslot = x_g[(i, c)];
            }
            let v = (self.0)(&row, &beta_d, &b_d).val;
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "AdNlmeFunction::eval non-finite value at row {i}"
                )));
            }
            *slot = v;
        }
        Ok(())
    }

    fn jacobians(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        x_jac: &mut Mat<f64>,
        z_jac: &mut Mat<f64>,
    ) -> SoResult<()> {
        let mut dummy = vec![0.0_f64; x_g.nrows()];
        self.eval_and_jacobians(x_g, beta, b_g, &mut dummy, x_jac, z_jac)
    }

    #[inline]
    fn has_fused_eval_jac(&self) -> bool {
        true
    }

    fn eval_and_jacobians(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        f_out: &mut [f64],
        x_jac: &mut Mat<f64>,
        z_jac: &mut Mat<f64>,
    ) -> SoResult<()> {
        let d = x_g.ncols();
        let p = beta.len();
        let q = b_g.len();
        let mut beta_d: Vec<Dual> = beta.iter().map(|&v| Dual::constant(v)).collect();
        let mut b_d: Vec<Dual> = b_g.iter().map(|&v| Dual::constant(v)).collect();
        let mut row = vec![0.0_f64; d];

        for (i, f_slot) in f_out.iter_mut().enumerate() {
            for (c, rslot) in row.iter_mut().enumerate() {
                *rslot = x_g[(i, c)];
            }
            for j in 0..p {
                beta_d[j] = Dual::variable(beta[j]);
                let res = (self.0)(&row, &beta_d, &b_d);
                beta_d[j] = Dual::constant(beta[j]);
                if !res.val.is_finite() || !res.deriv.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "AdNlmeFunction non-finite d/dbeta at ({i}, {j})"
                    )));
                }
                if j == 0 {
                    *f_slot = res.val;
                }
                x_jac[(i, j)] = res.deriv;
            }
            for k in 0..q {
                b_d[k] = Dual::variable(b_g[k]);
                let res = (self.0)(&row, &beta_d, &b_d);
                b_d[k] = Dual::constant(b_g[k]);
                if !res.val.is_finite() || !res.deriv.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "AdNlmeFunction non-finite d/db at ({i}, {k})"
                    )));
                }
                if p == 0 && k == 0 {
                    *f_slot = res.val;
                }
                z_jac[(i, k)] = res.deriv;
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct StoredNlmeFn(Arc<dyn NlmeFunction + Send + Sync>);

impl fmt::Debug for StoredNlmeFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoredNlmeFn(..)")
    }
}

/// Estimation method for [`NlmeModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NlmeMethod {
    /// Lindstrom & Bates (1990) alternating PNLS + linearized LME (R `nlme::nlme` parity).
    #[default]
    LindstromBates,
    /// Direct profiled Laplace marginal likelihood using the Gauss–Newton Hessian
    /// $I_d + \tilde{Z}_g(\hat{u}_g)^\top \tilde{Z}_g(\hat{u}_g)$ (exact `lme4::nlmer` /
    /// Pinheiro–Bates Laplace, guaranteed symmetric positive-definite).
    Laplace,
}

/// Configuration for [`NlmeModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlmeConfig {
    /// Estimation algorithm (`LindstromBates` default, or `Laplace`).
    pub method: NlmeMethod,
    /// Use REML (`true`, default) or ML (`false`) during the linearized LME step.
    /// Ignored for `NlmeMethod::Laplace`, which always minimizes the profiled ML Laplace deviance.
    pub reml: bool,
    /// Random-effects covariance structure (default `RandomCovStructure::Unstructured`).
    pub cov_structure: RandomCovStructure,
    /// Optional strictly increasing time coordinates for `RandomCovStructure::OrnsteinUhlenbeck`.
    pub time_coords: Option<Vec<f64>>,
    /// Maximum alternating outer iterations (default `50`).
    pub max_iter: usize,
    /// Maximum inner PNLS iterations per outer step (default `50`).
    pub pnls_max_iter: usize,
    /// Relative parameter/covariance convergence tolerance (default `1e-6`).
    pub tol: f64,
    /// Optimizer configuration passed to LME and Laplace subproblems.
    pub optim: OptimConfig,
    /// Significance level $\alpha \in (0, 1)$ for fixed-effect CIs (default `0.05`).
    pub alpha: f64,
}

impl Default for NlmeConfig {
    fn default() -> Self {
        Self {
            method: NlmeMethod::LindstromBates,
            reml: true,
            cov_structure: RandomCovStructure::Unstructured,
            time_coords: None,
            max_iter: 50,
            pnls_max_iter: 50,
            tol: 1e-6,
            optim: OptimConfig {
                max_iter: 250,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-12,
            },
            alpha: 0.05,
        }
    }
}

impl NlmeConfig {
    /// Create a fluent [`NlmeConfigBuilder`].
    #[must_use]
    pub fn builder() -> NlmeConfigBuilder {
        NlmeConfigBuilder::default()
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid tolerances, iteration counts, or covariance structure.
    pub fn validate(&self, q: usize) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "NlmeConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        if self.pnls_max_iter == 0 {
            return Err(SoError::InvalidInput(
                "NlmeConfig::pnls_max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("NlmeConfig::tol", self.tol)?;
        self.optim.validate()?;
        self.cov_structure
            .validate(q, self.time_coords.as_deref())?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NlmeConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`NlmeConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NlmeConfigBuilder {
    config: NlmeConfig,
}

impl NlmeConfigBuilder {
    /// Select [`NlmeMethod::LindstromBates`] or [`NlmeMethod::Laplace`].
    #[must_use]
    pub const fn with_method(mut self, method: NlmeMethod) -> Self {
        self.config.method = method;
        self
    }

    /// Select REML (`true`) or ML (`false`) for the LME step.
    #[must_use]
    pub const fn with_reml(mut self, reml: bool) -> Self {
        self.config.reml = reml;
        self
    }

    /// Select random-effects covariance structure.
    #[must_use]
    pub const fn with_cov_structure(mut self, cov_structure: RandomCovStructure) -> Self {
        self.config.cov_structure = cov_structure;
        self
    }

    /// Provide time coordinates for `RandomCovStructure::OrnsteinUhlenbeck`.
    #[must_use]
    pub fn with_time_coords(mut self, time_coords: Vec<f64>) -> Self {
        self.config.time_coords = Some(time_coords);
        self
    }

    /// Set maximum outer alternating iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set relative convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.tol = tol;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }
}

impl ConfigBuilder for NlmeConfigBuilder {
    type Config = NlmeConfig;

    fn build(self) -> SoResult<Self::Config> {
        if self.config.max_iter == 0 || self.config.pnls_max_iter == 0 {
            return Err(SoError::InvalidInput(
                "NlmeConfig iteration budgets must be at least 1".to_owned(),
            ));
        }
        validate_positive("NlmeConfig::tol", self.config.tol)?;
        self.config.optim.validate()?;
        if !self.config.alpha.is_finite() || self.config.alpha <= 0.0 || self.config.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "NlmeConfig::alpha must lie in (0, 1), got {}",
                self.config.alpha
            )));
        }
        Ok(self.config)
    }
}

/// Fitted Nonlinear Mixed-Effects Model returned by [`NlmeModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NlmeFit {
    /// Estimated fixed effects $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Fixed-effect covariance matrix $\hat{V}_\beta \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov_beta: Mat<f64>,
    /// Fixed-effect standard errors.
    pub std_errors: Vec<f64>,
    /// Fixed-effect Student-$t$ statistics (`df = n - p`).
    pub t_values: Vec<f64>,
    /// Fixed-effect two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Fixed-effect confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Estimated random-effects covariance $\hat{\Psi} = \hat{\sigma}^2 \hat{\Lambda}\hat{\Lambda}^\top$ ($q \times q$).
    #[serde(with = "serde_mat")]
    pub random_cov: Mat<f64>,
    /// Relative covariance factor $\hat{\Lambda} \in \mathbb{R}^{q \times d}$.
    #[serde(with = "serde_mat")]
    pub lambda_rel: Mat<f64>,
    /// Estimated residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Conditional random-effect modes $\hat{b}_g$ of shape `(n_groups, q)`.
    #[serde(with = "serde_mat")]
    pub random_effects: Mat<f64>,
    /// Sorted unique group identifiers aligned with the rows of `random_effects`.
    pub group_ids: Vec<usize>,
    /// Marginal (population) fitted values $f(x_{gj}; \hat{\beta}, 0)$.
    pub fitted_fixed: Vec<f64>,
    /// Conditional (subject-specific) fitted values $f(x_{gj}; \hat{\beta}, \hat{b}_g)$.
    pub fitted_conditional: Vec<f64>,
    /// Conditional residuals $y_{gj} - f(x_{gj}; \hat{\beta}, \hat{b}_g)$.
    pub residuals: Vec<f64>,
    /// Log-likelihood (linearized REML/ML or Gauss–Newton Laplace marginal ML).
    pub log_likelihood: f64,
    /// Deviance ($-2 \ell$).
    pub deviance: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Estimation method used.
    pub method: NlmeMethod,
    /// Random-effects covariance structure.
    pub cov_structure: RandomCovStructure,
    /// Whether REML was used in the linearized LME step.
    pub reml: bool,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of groups $G$.
    pub n_groups: usize,
    /// Outer iterations completed.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
    /// Fixed-effect parameter names.
    pub param_names: Vec<String>,
    /// Optional $n \times p$ unit-level linearized GLS influence contributions.
    #[serde(with = "serde_opt_mat")]
    unit_influence: Option<Mat<f64>>,
    /// Optional stored evaluator enabling [`Predictable<MatRef<'_, f64>>`].
    #[serde(skip)]
    evaluator: Option<StoredNlmeFn>,
}

impl NlmeFit {
    /// Attach an owned [`NlmeFunction`] to enable [`Predictable<MatRef<'_, f64>>`].
    #[must_use]
    pub fn with_function<F: NlmeFunction + Send + Sync + 'static>(mut self, func: F) -> Self {
        self.evaluator = Some(StoredNlmeFn(Arc::new(func)));
        self
    }

    /// Predict population-level (marginal) response $f(x_{\text{new}}; \hat{\beta}, 0)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on non-finite inputs or evaluation failure.
    pub fn predict_fixed<F: NlmeFunction + ?Sized>(
        &self,
        x_new: MatRef<'_, f64>,
        func: &F,
    ) -> SoResult<Vec<f64>> {
        validate_finite_mat("x_new", x_new)?;
        let q = self.random_cov.nrows();
        let zero_b = vec![0.0_f64; q];
        let mut out = vec![0.0_f64; x_new.nrows()];
        func.eval(x_new, &self.beta, &zero_b, &mut out)?;
        Ok(out)
    }

    /// Predict conditional (group-specific) response $f(x_{\text{new}, i}; \hat{\beta}, \hat{b}_{g_i})$.
    /// Unseen groups fall back to $b_g = 0$ (population level).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, or evaluation failure.
    pub fn predict_conditional<F: NlmeFunction + ?Sized>(
        &self,
        x_new: MatRef<'_, f64>,
        groups_new: &[usize],
        func: &F,
    ) -> SoResult<Vec<f64>> {
        validate_finite_mat("x_new", x_new)?;
        let n = x_new.nrows();
        let d_x = x_new.ncols();
        if groups_new.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "NlmeFit::predict_conditional groups_new".to_owned(),
                expected: n,
                actual: groups_new.len(),
            });
        }
        let q = self.random_cov.nrows();
        let zero_b = vec![0.0_f64; q];
        let mut out = vec![0.0_f64; n];
        let mut group_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in groups_new.iter().enumerate() {
            group_map.entry(gid).or_default().push(i);
        }
        for (gid, rows) in group_map {
            let x_g = Mat::from_fn(rows.len(), d_x, |r, c| x_new[(rows[r], c)]);
            let b_g: Vec<f64> = if let Ok(g_idx) = self.group_ids.binary_search(&gid) {
                (0..q).map(|k| self.random_effects[(g_idx, k)]).collect()
            } else {
                zero_b.clone()
            };
            let mut f_g = vec![0.0_f64; rows.len()];
            func.eval(x_g.as_ref(), &self.beta, &b_g, &mut f_g)?;
            for (r, &orig_idx) in rows.iter().enumerate() {
                out[orig_idx] = f_g[r];
            }
        }
        Ok(out)
    }

    /// Convert fixed-effect estimates into a composable [`EstimateVec`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `sample.len() != self.n_obs` or influence scores are unavailable.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.to_estimate_vec_rows(&sample.rows())
    }

    /// Convert fixed-effect estimates into a composable [`EstimateVec`] aligned to explicit [`Rows`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `rows.len() != self.n_obs` or influence scores are unavailable.
    pub fn to_estimate_vec_rows(&self, rows: &Rows) -> SoResult<EstimateVec> {
        let infl = self.unit_influence.as_ref().ok_or_else(|| {
            SoError::InvalidInput(
                "NlmeFit::to_estimate_vec missing unit influence scores".to_owned(),
            )
        })?;
        let n = infl.nrows();
        let p = self.beta.len();
        if rows.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "NlmeFit::to_estimate_vec rows".to_owned(),
                expected: n,
                actual: rows.len(),
            });
        }
        let mut ests = Vec::with_capacity(p);
        let mut col = vec![0.0_f64; n];
        for j in 0..p {
            for (i, slot) in col.iter_mut().enumerate() {
                *slot = infl[(i, j)];
            }
            ests.push(Estimate::from_contributions(
                rows,
                self.beta[j],
                &col,
                self.param_names[j].clone(),
            )?);
        }
        EstimateVec::new(ests)?.with_names(self.param_names.clone())
    }

    /// Format fixed-effects and variance-component results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Method".to_owned(), format!("{:?}", self.method)),
            (
                "Cov Structure".to_owned(),
                format!("{:?}", self.cov_structure),
            ),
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
                format!("{:.6}", self.sigma2),
            ),
            ("Converged".to_owned(), format!("{}", self.converged)),
        ];
        let coefs = CoefTableInput {
            names: &self.param_names,
            estimates: &self.beta,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Nonlinear Mixed-Effects Model (NLME) Results",
            metadata,
            &coefs,
            vec![format!(
                "Random-effect dim q = {}, Psi[0,0] = {:.6}",
                self.random_cov.nrows(),
                self.random_cov[(0, 0)]
            )],
        )
    }
}

impl Predictable<MatRef<'_, f64>> for NlmeFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        let func = self.evaluator.as_ref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "NlmeFit::predict requires an attached NlmeFunction (use NlmeModel::fit_with_predictor or NlmeFit::with_function, or call predict_fixed)".to_owned(),
            )
        })?;
        self.predict_fixed(*input, func.0.as_ref())
    }
}

impl TabularFit for NlmeFit {
    fn model_label(&self) -> String {
        format!("NLME ({:?})", self.method)
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let p = self.beta.len();
        (0..p)
            .map(|i| CoefficientRow {
                name: self.param_names[i].clone(),
                estimate: self.beta[i],
                std_error: self.std_errors[i],
                statistic: self.t_values[i],
                p_value: self.p_values[i],
                conf_int: self.conf_int[i],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        let p = self.beta.len();
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: p as f64,
            df_resid: (self.n_obs.saturating_sub(p)) as f64,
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

impl PostEstimable for NlmeFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn param_values(&self) -> &[f64] {
        &self.beta
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov_beta.as_ref()))
    }

    fn residual_df(&self) -> Option<f64> {
        Some((self.n_obs.saturating_sub(self.beta.len())).max(1) as f64)
    }
}

impl HypothesisTarget for NlmeFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn params(&self) -> &[f64] {
        &self.beta
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov_beta.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }

    fn residual_df(&self) -> Option<f64> {
        PostEstimable::residual_df(self)
    }
}

// ============================================================================
// 5. Internal NLME Block-Schur PNLS & Gauss-Newton Laplace Engines
// ============================================================================

struct NlmeGroupBlock {
    rows: Vec<usize>,
    x_g: Mat<f64>,
    y_g: Vec<f64>,
}

struct PnlsCache {
    f_all: Vec<Vec<f64>>,
    f_trial_all: Vec<Vec<f64>>,
    x_jacs: Vec<Mat<f64>>,
    z_jacs: Vec<Mat<f64>>,
    b_all: Vec<Vec<f64>>,
    b_trial_all: Vec<Vec<f64>>,
    jacs_fresh: bool,
}

impl PnlsCache {
    fn new(groups: &[NlmeGroupBlock], p: usize, q: usize) -> Self {
        let g_cnt = groups.len();
        let f_all = groups.iter().map(|g| vec![0.0_f64; g.y_g.len()]).collect();
        let f_trial_all = groups.iter().map(|g| vec![0.0_f64; g.y_g.len()]).collect();
        let x_jacs = groups
            .iter()
            .map(|g| Mat::<f64>::zeros(g.y_g.len(), p))
            .collect();
        let z_jacs = groups
            .iter()
            .map(|g| Mat::<f64>::zeros(g.y_g.len(), q))
            .collect();
        let b_all = vec![vec![0.0_f64; q]; g_cnt];
        let b_trial_all = vec![vec![0.0_f64; q]; g_cnt];
        Self {
            f_all,
            f_trial_all,
            x_jacs,
            z_jacs,
            b_all,
            b_trial_all,
            jacs_fresh: false,
        }
    }
}

#[derive(Clone, Copy)]
struct PnlsStepParams {
    max_iter: usize,
    step_tol: f64,
    obj_tol: f64,
}

#[inline]
fn compute_b_from_u(lambda: MatRef<'_, f64>, u_g: &[f64], b_out: &mut [f64]) {
    let q = lambda.nrows();
    let d = lambda.ncols();
    if q == 1 && d == 1 {
        b_out[0] = lambda[(0, 0)] * u_g[0];
        return;
    }
    for (r, b_slot) in b_out.iter_mut().enumerate().take(q) {
        let mut s = 0.0_f64;
        for (c, &uc) in u_g.iter().enumerate().take(d) {
            s += lambda[(r, c)] * uc;
        }
        *b_slot = s;
    }
}

#[inline]
fn eval_pnls_group<F: NlmeFunction + ?Sized>(
    g: &NlmeGroupBlock,
    func: &F,
    beta: &[f64],
    ug: &[f64],
    bg: &[f64],
    fg: &mut [f64],
) -> SoResult<f64> {
    func.eval(g.x_g.as_ref(), beta, bg, fg)?;
    let mut s = 0.0_f64;
    for (&yi, &fi) in g.y_g.iter().zip(fg.iter()) {
        let e = yi - fi;
        s += e * e;
    }
    for &uk in ug {
        s += uk * uk;
    }
    Ok(s)
}

/// Evaluate group predictions into `f_out` and return total PNLS objective
/// $S_{\text{PNLS}}(\beta, u \mid \Lambda)$.
fn eval_pnls_into<F: NlmeFunction + ?Sized>(
    groups: &[NlmeGroupBlock],
    func: &F,
    beta: &[f64],
    u_all: &[Vec<f64>],
    b_all: &[Vec<f64>],
    f_all: &mut [Vec<f64>],
    use_par: bool,
) -> SoResult<f64> {
    if use_par {
        let partials: SoResult<Vec<f64>> = groups
            .par_iter()
            .zip(u_all.par_iter())
            .zip(b_all.par_iter())
            .zip(f_all.par_iter_mut())
            .map(|(((g, ug), bg), fg)| eval_pnls_group(g, func, beta, ug, bg, fg))
            .collect();
        Ok(partials?.into_iter().sum())
    } else {
        let mut total = 0.0_f64;
        for (((g, ug), bg), fg) in groups
            .iter()
            .zip(u_all.iter())
            .zip(b_all.iter())
            .zip(f_all.iter_mut())
        {
            total += eval_pnls_group(g, func, beta, ug, bg, fg)?;
        }
        Ok(total)
    }
}

/// Refresh cached `(x_jacs, z_jacs)` at the current `(beta, b_all)` without redundant `eval`
/// calls when `f_all` is already evaluated and `!func.has_fused_eval_jac()`.
fn refresh_pnls_jacobians<F: NlmeFunction + ?Sized>(
    groups: &[NlmeGroupBlock],
    func: &F,
    beta: &[f64],
    cache: &mut PnlsCache,
    use_par: bool,
) -> SoResult<()> {
    let fused = func.has_fused_eval_jac();
    if use_par {
        let res: SoResult<Vec<()>> = groups
            .par_iter()
            .zip(cache.b_all.par_iter())
            .zip(cache.f_all.par_iter_mut())
            .zip(cache.x_jacs.par_iter_mut())
            .zip(cache.z_jacs.par_iter_mut())
            .map(|((((g, bg), fg), xj), zj)| {
                if fused {
                    func.eval_and_jacobians(g.x_g.as_ref(), beta, bg, fg, xj, zj)
                } else {
                    func.jacobians(g.x_g.as_ref(), beta, bg, xj, zj)
                }
            })
            .collect();
        res?;
    } else {
        for ((((g, bg), fg), xj), zj) in groups
            .iter()
            .zip(cache.b_all.iter())
            .zip(cache.f_all.iter_mut())
            .zip(cache.x_jacs.iter_mut())
            .zip(cache.z_jacs.iter_mut())
        {
            if fused {
                func.eval_and_jacobians(g.x_g.as_ref(), beta, bg, fg, xj, zj)?;
            } else {
                func.jacobians(g.x_g.as_ref(), beta, bg, xj, zj)?;
            }
        }
    }
    cache.jacs_fresh = true;
    Ok(())
}

/// Exact block Schur-complement PNLS step (Pinheiro & Bates 2000 §7.2) holding `lambda` fixed.
///
/// Uses an allocation-free scalar fast path for $d = 1$, strictly SPD $d \times d$ Cholesky
/// Schur elimination for $d \ge 2$, undamped Gauss–Newton first with Levenberg–Marquardt fallback
/// reusing the current Jacobians on step rejection, and leaves `(f_all, x_jacs, z_jacs, b_all)`
/// cached in `cache` for immediate reuse by Step 2 (LME linearization).
fn solve_pnls_step<F: NlmeFunction + ?Sized>(
    groups: &[NlmeGroupBlock],
    func: &F,
    beta: &mut [f64],
    u_all: &mut [Vec<f64>],
    lambda: MatRef<'_, f64>,
    cache: &mut PnlsCache,
    params: PnlsStepParams,
) -> SoResult<f64> {
    let p = beta.len();
    let q = lambda.nrows();
    let d = lambda.ncols();
    let g_cnt = groups.len();
    let n_total: usize = groups.iter().map(|g| g.y_g.len()).sum();
    let use_par = g_cnt >= 64 && n_total.saturating_mul(p + q) >= 4096;

    for (ug, bg) in u_all.iter().zip(cache.b_all.iter_mut()) {
        compute_b_from_u(lambda, ug, bg);
    }
    let mut obj_val = eval_pnls_into(
        groups,
        func,
        beta,
        u_all,
        &cache.b_all,
        &mut cache.f_all,
        use_par,
    )?;
    cache.jacs_fresh = false;

    let max_ng = groups.iter().map(|g| g.y_g.len()).max().unwrap_or(0);
    let mut h_schur = Mat::<f64>::zeros(p, p);
    let mut g_schur = vec![0.0_f64; p];
    let mut beta_trial = vec![0.0_f64; p];
    let mut u_trial: Vec<Vec<f64>> = vec![vec![0.0_f64; d]; g_cnt];
    let mut delta_u: Vec<Vec<f64>> = vec![vec![0.0_f64; d]; g_cnt];

    // Buffers for d == 1 scalar Schur fast path
    let mut zt_1d = vec![0.0_f64; max_ng];
    let mut e_buf = vec![0.0_f64; max_ng];
    let mut c_tmp = vec![0.0_f64; p];
    let mut inv_m_1d = if d == 1 {
        vec![0.0_f64; g_cnt]
    } else {
        Vec::new()
    };
    let mut r_1d = if d == 1 {
        vec![0.0_f64; g_cnt]
    } else {
        Vec::new()
    };
    let mut c_1d = if d == 1 {
        vec![vec![0.0_f64; p]; g_cnt]
    } else {
        Vec::new()
    };

    // Buffers for general d >= 2 Schur path
    let mut m_inv_c: Vec<Mat<f64>> = if d >= 2 {
        (0..g_cnt).map(|_| Mat::<f64>::zeros(d, p)).collect()
    } else {
        Vec::new()
    };
    let mut m_inv_r: Vec<Vec<f64>> = if d >= 2 {
        vec![vec![0.0_f64; d]; g_cnt]
    } else {
        Vec::new()
    };

    let mut mu_lm = 0.0_f64;
    let mut nu = 2.0_f64;

    for _ in 0..params.max_iter {
        if !cache.jacs_fresh {
            refresh_pnls_jacobians(groups, func, beta, cache, use_par)?;
        }

        let mut accepted = false;
        let mut converged_obj = false;

        for _ in 0..20 {
            for c in 0..p {
                for r in 0..p {
                    h_schur[(r, c)] = 0.0;
                }
                h_schur[(c, c)] = mu_lm;
                g_schur[c] = 0.0;
            }

            if d == 1 {
                let lam00 = lambda[(0, 0)];
                for g_idx in 0..g_cnt {
                    let gb = &groups[g_idx];
                    let ng = gb.y_g.len();
                    let fg = &cache.f_all[g_idx];
                    let xj = cache.x_jacs[g_idx].as_ref();
                    let zj = cache.z_jacs[g_idx].as_ref();

                    let mut ztz = 0.0_f64;
                    let mut zte = 0.0_f64;
                    if q == 1 {
                        for i in 0..ng {
                            let ei = gb.y_g[i] - fg[i];
                            let zi = zj[(i, 0)] * lam00;
                            e_buf[i] = ei;
                            zt_1d[i] = zi;
                            ztz += zi * zi;
                            zte += zi * ei;
                        }
                    } else {
                        for i in 0..ng {
                            let ei = gb.y_g[i] - fg[i];
                            let mut zi = 0.0_f64;
                            for k in 0..q {
                                zi += zj[(i, k)] * lambda[(k, 0)];
                            }
                            e_buf[i] = ei;
                            zt_1d[i] = zi;
                            ztz += zi * zi;
                            zte += zi * ei;
                        }
                    }

                    let inv_m = 1.0 / (ztz + 1.0 + mu_lm);
                    let r_g = zte - u_all[g_idx][0];
                    inv_m_1d[g_idx] = inv_m;
                    r_1d[g_idx] = r_g;

                    for j in 0..p {
                        let mut cj = 0.0_f64;
                        let mut xej = 0.0_f64;
                        for i in 0..ng {
                            let xij = xj[(i, j)];
                            cj += zt_1d[i] * xij;
                            xej += xij * e_buf[i];
                        }
                        c_tmp[j] = cj;
                        c_1d[g_idx][j] = cj;
                        g_schur[j] += xej - cj * r_g * inv_m;
                    }
                    for j in 0..p {
                        let cj_inv = c_tmp[j] * inv_m;
                        for k in j..p {
                            let mut xtx = 0.0_f64;
                            for i in 0..ng {
                                xtx += xj[(i, j)] * xj[(i, k)];
                            }
                            let val = xtx - cj_inv * c_tmp[k];
                            h_schur[(j, k)] += val;
                            if k != j {
                                h_schur[(k, j)] += val;
                            }
                        }
                    }
                }
            } else {
                for g_idx in 0..g_cnt {
                    let gb = &groups[g_idx];
                    let ng = gb.y_g.len();
                    let fg = &cache.f_all[g_idx];
                    let xj = cache.x_jacs[g_idx].as_ref();
                    let zj = cache.z_jacs[g_idx].as_ref();

                    let z_tilde = mat_mul(zj, lambda)?;
                    for ((eb, &yi), &fi) in e_buf.iter_mut().zip(gb.y_g.iter()).zip(fg.iter()) {
                        *eb = yi - fi;
                    }

                    let mut m_g = Mat::<f64>::zeros(d, d);
                    for a in 0..d {
                        let mut daa = 1.0 + mu_lm;
                        for i in 0..ng {
                            let zia = z_tilde[(i, a)];
                            daa += zia * zia;
                        }
                        m_g[(a, a)] = daa;
                        for b in (a + 1)..d {
                            let mut dab = 0.0_f64;
                            for i in 0..ng {
                                dab += z_tilde[(i, a)] * z_tilde[(i, b)];
                            }
                            m_g[(a, b)] = dab;
                            m_g[(b, a)] = dab;
                        }
                    }

                    let mut c_g = Mat::<f64>::zeros(d, p);
                    for j in 0..p {
                        for a in 0..d {
                            let mut s = 0.0_f64;
                            for i in 0..ng {
                                s += z_tilde[(i, a)] * xj[(i, j)];
                            }
                            c_g[(a, j)] = s;
                        }
                    }

                    let mut r_g = vec![0.0_f64; d];
                    for (a, ra) in r_g.iter_mut().enumerate() {
                        let mut s = -u_all[g_idx][a];
                        for (i, &ei) in e_buf.iter().enumerate().take(ng) {
                            s += z_tilde[(i, a)] * ei;
                        }
                        *ra = s;
                    }

                    let chol_m = CholeskySolver::factor(m_g.as_ref())?;
                    let mic = chol_m.solve_mat(c_g.as_ref())?;
                    let mir = col_to_vec(chol_m.solve(col_ref_from_slice(&r_g))?.as_ref());

                    for j in 0..p {
                        let mut xej = 0.0_f64;
                        for (i, &ei) in e_buf.iter().enumerate().take(ng) {
                            xej += xj[(i, j)] * ei;
                        }
                        let mut corr_g = 0.0_f64;
                        for (a, &mira) in mir.iter().enumerate() {
                            corr_g += c_g[(a, j)] * mira;
                        }
                        g_schur[j] += xej - corr_g;

                        for k in j..p {
                            let mut xtx = 0.0_f64;
                            for i in 0..ng {
                                xtx += xj[(i, j)] * xj[(i, k)];
                            }
                            let mut corr_h = 0.0_f64;
                            for a in 0..d {
                                corr_h += c_g[(a, j)] * mic[(a, k)];
                            }
                            let val = xtx - corr_h;
                            h_schur[(j, k)] += val;
                            if k != j {
                                h_schur[(k, j)] += val;
                            }
                        }
                    }

                    m_inv_c[g_idx] = mic;
                    m_inv_r[g_idx] = mir;
                }
            }

            let delta_beta = match CholeskySolver::factor(h_schur.as_ref()) {
                Ok(chol_h) => col_to_vec(chol_h.solve(col_ref_from_slice(&g_schur))?.as_ref()),
                Err(_) if mu_lm == 0.0 => {
                    mu_lm = 1e-4;
                    nu = 2.0;
                    continue;
                }
                Err(_) => {
                    let qr_h = ColPivQrSolver::factor_equilibrated(h_schur.as_ref())?;
                    col_to_vec(qr_h.solve_ls(col_ref_from_slice(&g_schur))?.as_ref())
                }
            };

            let mut max_step = inf_norm(&delta_beta);
            if d == 1 {
                for g_idx in 0..g_cnt {
                    let mut dot_cb = 0.0_f64;
                    for (&cj, &dbj) in c_1d[g_idx].iter().zip(delta_beta.iter()) {
                        dot_cb += cj * dbj;
                    }
                    let du0 = inv_m_1d[g_idx] * (r_1d[g_idx] - dot_cb);
                    delta_u[g_idx][0] = du0;
                    max_step = max_step.max(du0.abs());
                }
            } else {
                for g_idx in 0..g_cnt {
                    for k in 0..d {
                        let mut s = m_inv_r[g_idx][k];
                        for (j, &dbj) in delta_beta.iter().enumerate() {
                            s -= m_inv_c[g_idx][(k, j)] * dbj;
                        }
                        delta_u[g_idx][k] = s;
                        max_step = max_step.max(s.abs());
                    }
                }
            }

            let scale_b = inf_norm(beta).max(1.0);
            if max_step <= params.step_tol * scale_b {
                return Ok(obj_val);
            }

            for ((bt, &b), &db) in beta_trial
                .iter_mut()
                .zip(beta.iter())
                .zip(delta_beta.iter())
            {
                *bt = b + db;
            }
            for ((ut, ug), dug) in u_trial.iter_mut().zip(u_all.iter()).zip(delta_u.iter()) {
                for ((utk, &uk), &duk) in ut.iter_mut().zip(ug.iter()).zip(dug.iter()) {
                    *utk = uk + duk;
                }
            }
            for (ut, bt) in u_trial.iter().zip(cache.b_trial_all.iter_mut()) {
                compute_b_from_u(lambda, ut, bt);
            }

            if let Ok(trial_val) = eval_pnls_into(
                groups,
                func,
                &beta_trial,
                &u_trial,
                &cache.b_trial_all,
                &mut cache.f_trial_all,
                use_par,
            ) && trial_val.is_finite()
                && trial_val < obj_val
            {
                let rel_dec = (obj_val - trial_val) / obj_val.abs().max(1.0);
                beta.copy_from_slice(&beta_trial);
                for (ug, ut) in u_all.iter_mut().zip(u_trial.iter()) {
                    ug.copy_from_slice(ut);
                }
                std::mem::swap(&mut cache.f_all, &mut cache.f_trial_all);
                std::mem::swap(&mut cache.b_all, &mut cache.b_trial_all);
                obj_val = trial_val;
                cache.jacs_fresh = false;
                mu_lm = if mu_lm <= 1e-5 {
                    0.0
                } else {
                    (mu_lm * 0.25).max(0.0)
                };
                nu = 2.0;
                accepted = true;
                if rel_dec <= params.obj_tol {
                    converged_obj = true;
                }
                break;
            }

            if mu_lm == 0.0 {
                mu_lm = 1e-4;
                nu = 2.0;
            } else {
                mu_lm = (mu_lm * nu).min(1e10);
                nu = (nu * 2.0).min(1e6);
            }
            if mu_lm >= 1e9 {
                break;
            }
        }

        if !accepted || converged_obj {
            break;
        }
    }

    Ok(obj_val)
}

/// Find per-group mode $\hat{u}_g(\beta, \Lambda) = \arg\min_{u_g} (\|y_g - f_g(\beta, \Lambda u_g)\|_2^2 + \|u_g\|_2^2)$
/// and return `(u_hat, s_g, log_det(I_d + Z_tilde^T Z_tilde))`.
fn solve_group_laplace_mode<F: NlmeFunction + ?Sized>(
    group: &NlmeGroupBlock,
    func: &F,
    beta: &[f64],
    lambda: MatRef<'_, f64>,
    u_init: &[f64],
) -> SoResult<(Vec<f64>, f64, f64)> {
    let ng = group.y_g.len();
    let p = beta.len();
    let q = lambda.nrows();
    let d = lambda.ncols();

    let mut u = u_init.to_vec();
    let mut f_g = vec![0.0_f64; ng];
    let mut x_jac = Mat::<f64>::zeros(ng, p);
    let mut z_jac = Mat::<f64>::zeros(ng, q);

    let eval_s = |u_cand: &[f64], f_buf: &mut [f64]| -> SoResult<f64> {
        let b_g = mat_vec_mul(lambda, u_cand)?;
        func.eval(group.x_g.as_ref(), beta, &b_g, f_buf)?;
        let mut s = 0.0_f64;
        for (&yi, &fi) in group.y_g.iter().zip(f_buf.iter()) {
            let e = yi - fi;
            s += e * e;
        }
        for &uk in u_cand {
            s += uk * uk;
        }
        Ok(s)
    };

    let mut s_val = eval_s(&u, &mut f_g)?;
    let mut damp = 1e-6_f64;

    for _ in 0..40 {
        let b_g = mat_vec_mul(lambda, &u)?;
        func.eval_and_jacobians(
            group.x_g.as_ref(),
            beta,
            &b_g,
            &mut f_g,
            &mut x_jac,
            &mut z_jac,
        )?;
        let z_tilde = mat_mul(z_jac.as_ref(), lambda)?;
        let e_g: Vec<f64> = group
            .y_g
            .iter()
            .zip(f_g.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();

        // Gradient of 0.5 * S_g is u - Z_tilde^T e_g; Gauss-Newton Hessian is I_d + Z_tilde^T Z_tilde
        let zt_e = mat_vec_mul(z_tilde.as_ref().transpose(), &e_g)?;
        let grad: Vec<f64> = u
            .iter()
            .zip(zt_e.iter())
            .map(|(&uk, &gk)| uk - gk)
            .collect();
        if inf_norm(&grad) <= 1e-10 {
            break;
        }
        let mut h = gram_xtx(z_tilde.as_ref())?;
        for k in 0..d {
            h[(k, k)] += 1.0 + damp;
        }
        let chol = CholeskySolver::factor(h.as_ref())?;
        let neg_g: Vec<f64> = grad.iter().map(|&v| -v).collect();
        let step = col_to_vec(chol.solve(col_ref_from_slice(&neg_g))?.as_ref());
        if inf_norm(&step) <= 1e-10 * l2_norm(&u).max(1.0) {
            break;
        }
        let u_trial: Vec<f64> = u
            .iter()
            .zip(step.iter())
            .map(|(&uk, &sk)| uk + sk)
            .collect();
        if let Ok(s_trial) = eval_s(&u_trial, &mut f_g)
            && s_trial.is_finite()
            && s_trial < s_val
        {
            u = u_trial;
            s_val = s_trial;
            damp = (damp * 0.25).max(1e-12);
        } else {
            damp = (damp * 10.0).min(1e8);
            if damp >= 1e7 {
                break;
            }
        }
    }

    // Final Gauss-Newton Hessian H_g = I_d + Z_tilde^T Z_tilde (strictly SPD!)
    let b_g = mat_vec_mul(lambda, &u)?;
    func.eval_and_jacobians(
        group.x_g.as_ref(),
        beta,
        &b_g,
        &mut f_g,
        &mut x_jac,
        &mut z_jac,
    )?;
    let z_tilde = mat_mul(z_jac.as_ref(), lambda)?;
    let mut h_gn = gram_xtx(z_tilde.as_ref())?;
    for k in 0..d {
        h_gn[(k, k)] += 1.0;
    }
    let chol = CholeskySolver::factor(h_gn.as_ref())?;
    Ok((u, s_val, chol.log_det()))
}

struct NlmeLaplaceObj<'a, F: NlmeFunction + ?Sized> {
    groups: &'a [NlmeGroupBlock],
    func: &'a F,
    p: usize,
    q: usize,
    n_obs: usize,
    cov_structure: RandomCovStructure,
    time_coords: Option<&'a [f64]>,
}

impl<F: NlmeFunction + ?Sized> ScalarObjective for NlmeLaplaceObj<'_, F> {
    fn value(&self, params: &[f64]) -> SoResult<f64> {
        let beta = &params[..self.p];
        let theta = &params[self.p..];
        let lam = self
            .cov_structure
            .build_lambda(self.q, theta, self.time_coords)?;
        let d = lam.ncols();
        let u0 = vec![0.0_f64; d];
        let eval_one = |g: &NlmeGroupBlock| -> SoResult<(f64, f64)> {
            let (_, s_g, ld_g) = solve_group_laplace_mode(g, self.func, beta, lam.as_ref(), &u0)?;
            Ok((s_g, ld_g))
        };
        let (s_tot, ld_tot) =
            if self.groups.len() >= 64 && self.n_obs.saturating_mul(self.p + self.q) >= 4096 {
                let res: SoResult<Vec<(f64, f64)>> = self.groups.par_iter().map(eval_one).collect();
                res?.into_iter()
                    .fold((0.0_f64, 0.0_f64), |(sa, la), (s, l)| (sa + s, la + l))
            } else {
                let mut st = 0.0_f64;
                let mut lt = 0.0_f64;
                for g in self.groups {
                    let (s, l) = eval_one(g)?;
                    st += s;
                    lt += l;
                }
                (st, lt)
            };
        let nf = self.n_obs as f64;
        let sigma2_ml = (s_tot / nf).max(1e-300);
        let dev = ld_tot + nf * (1.0 + (2.0 * PI * sigma2_ml).ln());
        if !dev.is_finite() {
            return Ok(f64::INFINITY);
        }
        Ok(dev)
    }
}

/// Nonlinear Mixed-Effects Model estimator (`nlme::nlme` & `lme4::nlmer` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct NlmeModel;

impl NlmeModel {
    /// Fit a Nonlinear Mixed-Effects Model $y_{gj} = f(x_{gj}; \beta, b_g) + \varepsilon_{gj}$.
    ///
    /// - For [`NlmeMethod::LindstromBates`], alternates block-QR Schur-complement PNLS steps with
    ///   linearized LME steps delegating directly to [`LmmModel::fit_structured`].
    /// - For [`NlmeMethod::Laplace`], warm-starts with 3 Lindstrom–Bates iterations and minimizes
    ///   the exact profiled Gauss–Newton Laplace marginal deviance
    ///   $\sum_g \ln|I_d + \tilde{Z}_g(\hat{u}_g)^\top \tilde{Z}_g(\hat{u}_g)| + n\[1 + \ln(2\pi \hat{\sigma}^2_{\text{ML}})\]$
    ///   (guaranteed SPD Hessian, exact `lme4::nlmer` / Pinheiro–Bates Laplace).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, fewer than 2 groups, non-finite data, or
    /// solver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "NLME entry point requires design, response, group IDs, model function, dimensions, init, config, and names"
    )]
    pub fn fit<F: NlmeFunction + ?Sized>(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[usize],
        func: &F,
        beta_init: &[f64],
        q_random: usize,
        config: &NlmeConfig,
        param_names: Option<&[String]>,
    ) -> SoResult<NlmeFit> {
        let (n, d_x) = validate_xy("NlmeModel::fit", x, y)?;
        let p = beta_init.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "NlmeModel::fit requires at least 1 fixed-effect parameter".to_owned(),
            ));
        }
        validate_finite_slice("beta_init", beta_init)?;
        if q_random == 0 {
            return Err(SoError::InvalidInput(
                "NlmeModel::fit requires q_random >= 1".to_owned(),
            ));
        }
        if groups.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "NlmeModel::fit groups".to_owned(),
                expected: n,
                actual: groups.len(),
            });
        }
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "NlmeModel::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        config.validate(q_random)?;
        let names = match param_names {
            Some(nm) => resolve_col_names(p, Some(nm))?,
            None => (0..p).map(|j| format!("beta{j}")).collect(),
        };

        let mut group_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in groups.iter().enumerate() {
            group_map.entry(gid).or_default().push(i);
        }
        let n_groups = group_map.len();
        if n_groups < 2 {
            return Err(SoError::InsufficientObservations {
                context: "NlmeModel::fit requires at least 2 groups".to_owned(),
                required: 2,
                actual: n_groups,
            });
        }

        let mut group_ids = Vec::with_capacity(n_groups);
        let mut group_blocks = Vec::with_capacity(n_groups);
        for (gid, rows) in group_map {
            let x_g = Mat::from_fn(rows.len(), d_x, |r, c| x[(rows[r], c)]);
            let y_g: Vec<f64> = rows.iter().map(|&r| y[r]).collect();
            group_ids.push(gid);
            group_blocks.push(NlmeGroupBlock { rows, x_g, y_g });
        }

        // Initialize beta via lightweight pooled NLS with b_g = 0 (falling back cleanly to beta_init)
        struct PooledNlsAdapter<'a, G: NlmeFunction + ?Sized> {
            func: &'a G,
            zero_b: Vec<f64>,
        }
        impl<G: NlmeFunction + ?Sized> NlsFunction for PooledNlsAdapter<'_, G> {
            fn eval(&self, x_m: MatRef<'_, f64>, theta: &[f64], f_out: &mut [f64]) -> SoResult<()> {
                self.func.eval(x_m, theta, &self.zero_b, f_out)
            }
        }
        let pooled_adapter = PooledNlsAdapter {
            func,
            zero_b: vec![0.0_f64; q_random],
        };
        let pooled_cfg = NlsConfig {
            optim: OptimConfig {
                max_iter: 20,
                grad_tol: 1e-5,
                f_tol: 1e-8,
                x_tol: 1e-8,
            },
            conv_tol: 1e-4,
            max_gn_iter: 5,
            ..NlsConfig::default()
        };
        let mut beta =
            match NlsModel::fit(x, y, &pooled_adapter, beta_init, &pooled_cfg, Some(&names)) {
                Ok(pfit) => pfit.params,
                Err(_) => beta_init.to_vec(),
            };

        let init_theta = config.cov_structure.default_init_theta(q_random);
        let mut lambda = config.cov_structure.build_lambda(
            q_random,
            &init_theta,
            config.time_coords.as_deref(),
        )?;
        let d_lat = lambda.ncols();
        let mut u_all: Vec<Vec<f64>> = vec![vec![0.0_f64; d_lat]; n_groups];
        let mut b_all: Vec<Vec<f64>> = vec![vec![0.0_f64; q_random]; n_groups];
        let mut pnls_cache = PnlsCache::new(&group_blocks, p, q_random);
        let use_par_lin = n_groups >= 64 && n.saturating_mul(p + q_random) >= 4096;

        let lmm_spec = LmmSpec {
            config: LmmConfig {
                reml: config.reml && config.method == NlmeMethod::LindstromBates,
                optim: config.optim.clone(),
                alpha: config.alpha,
            },
            cov_structure: config.cov_structure,
            time_coords: config.time_coords.clone(),
        };

        let lb_iters = match config.method {
            NlmeMethod::LindstromBates => config.max_iter,
            NlmeMethod::Laplace => config.max_iter.min(3),
        };

        let mut last_lmm = None;
        let mut outer_iters = 0usize;
        let mut lb_converged = false;
        let mut prev_outer_rel = f64::INFINITY;
        let mut x_lin = Mat::<f64>::zeros(n, p);
        let mut z_lin = Mat::<f64>::zeros(n, q_random);
        let mut w_resp = vec![0.0_f64; n];

        for iter in 0..lb_iters {
            outer_iters = iter + 1;
            let beta_prev = beta.clone();
            let lam_prev = lambda.clone();

            // Step 1: Exact block Schur-complement PNLS step holding Lambda fixed
            let tight_pnls = prev_outer_rel <= 5e-3;
            let pnls_params = if tight_pnls {
                PnlsStepParams {
                    max_iter: config.pnls_max_iter,
                    step_tol: (config.tol * 0.1).min(1e-6),
                    obj_tol: (config.tol * 0.01).min(1e-8),
                }
            } else {
                PnlsStepParams {
                    max_iter: config.pnls_max_iter.min(8),
                    step_tol: (config.tol * 100.0).clamp(1e-4, 1e-3),
                    obj_tol: (config.tol * 10.0).clamp(1e-5, 1e-4),
                }
            };
            solve_pnls_step(
                &group_blocks,
                func,
                &mut beta,
                &mut u_all,
                lambda.as_ref(),
                &mut pnls_cache,
                pnls_params,
            )?;

            // Step 2: Reuse cached (f_g, X_g, Z_g, b_g) directly (refreshing Jacobians only if stale)
            if !pnls_cache.jacs_fresh {
                refresh_pnls_jacobians(&group_blocks, func, &beta, &mut pnls_cache, use_par_lin)?;
            }

            for (g_idx, gb) in group_blocks.iter().enumerate() {
                let ng = gb.rows.len();
                let fg = &pnls_cache.f_all[g_idx];
                let x_g = pnls_cache.x_jacs[g_idx].as_ref();
                let z_g = pnls_cache.z_jacs[g_idx].as_ref();
                let bg = &pnls_cache.b_all[g_idx];
                for (r, &row_i) in gb.rows.iter().enumerate().take(ng) {
                    let mut xb_r = 0.0_f64;
                    for (j, &bj) in beta.iter().enumerate() {
                        let xrj = x_g[(r, j)];
                        x_lin[(row_i, j)] = xrj;
                        xb_r += xrj * bj;
                    }
                    let mut zb_r = 0.0_f64;
                    for (k, &bk) in bg.iter().enumerate() {
                        let zrk = z_g[(r, k)];
                        z_lin[(row_i, k)] = zrk;
                        zb_r += zrk * bk;
                    }
                    w_resp[row_i] = gb.y_g[r] - fg[r] + xb_r + zb_r;
                }
            }

            let lmm_fit = LmmModel::fit_structured(
                x_lin.as_ref(),
                &w_resp,
                z_lin.as_ref(),
                groups,
                &lmm_spec,
                Some(&names),
            )?;

            beta = lmm_fit.beta.clone();
            lambda = lmm_fit.lambda_rel.clone();
            // Update b_all from LMM BLUPs (aligned by sorted group_ids)
            for (g, bg) in b_all.iter_mut().enumerate() {
                for (k, slot) in bg.iter_mut().enumerate() {
                    *slot = lmm_fit.blups[(g, k)];
                }
            }
            // Refresh u_all by solving Lambda u_g = b_g (keeping u warm)
            if q_random == 1 && lambda.ncols() == 1 {
                let lam00 = lambda[(0, 0)];
                let inv_lam = if lam00.abs() > 1e-15 {
                    1.0 / lam00
                } else {
                    0.0
                };
                for (ug, bg) in u_all.iter_mut().zip(b_all.iter()) {
                    ug.resize(1, 0.0);
                    ug[0] = bg[0] * inv_lam;
                }
            } else if let Ok(qr_lam) = ColPivQrSolver::factor_equilibrated(lambda.as_ref()) {
                for (ug, bg) in u_all.iter_mut().zip(b_all.iter()) {
                    if let Ok(ug_col) = qr_lam.solve_ls(col_ref_from_slice(bg)) {
                        *ug = col_to_vec(ug_col.as_ref());
                    }
                }
            }

            let rel_beta = beta
                .iter()
                .zip(beta_prev.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
                / inf_norm(&beta).max(1.0);
            let mut lam_diff = 0.0_f64;
            let mut lam_scale = 1.0_f64;
            for r in 0..q_random {
                for c in 0..lambda.ncols() {
                    lam_diff = lam_diff.max((lambda[(r, c)] - lam_prev[(r, c)]).abs());
                    lam_scale = lam_scale.max(lambda[(r, c)].abs());
                }
            }
            let rel_lam = lam_diff / lam_scale;
            prev_outer_rel = rel_beta.max(rel_lam);
            last_lmm = Some(lmm_fit);

            if rel_beta <= config.tol && rel_lam <= config.tol && tight_pnls {
                lb_converged = true;
                break;
            }
        }

        let mut lmm_final = last_lmm.ok_or_else(|| SoError::ConvergenceFailure {
            algorithm: "NlmeModel::fit".to_owned(),
            iterations: 0,
            detail: "no LME iteration completed".to_owned(),
        })?;

        let (final_dev, final_ll, final_sigma2, final_random_cov, converged) = match config.method {
            NlmeMethod::LindstromBates => (
                lmm_final.deviance,
                lmm_final.log_likelihood,
                lmm_final.sigma2,
                lmm_final.random_cov.clone(),
                lb_converged && lmm_final.converged,
            ),
            NlmeMethod::Laplace => {
                let obj = NlmeLaplaceObj {
                    groups: &group_blocks,
                    func,
                    p,
                    q: q_random,
                    n_obs: n,
                    cov_structure: config.cov_structure,
                    time_coords: config.time_coords.as_deref(),
                };
                let n_theta = config.cov_structure.n_params(q_random);
                let mut start = Vec::with_capacity(p + n_theta);
                start.extend_from_slice(&beta);
                if lmm_final.theta.len() == n_theta
                    && config.cov_structure != RandomCovStructure::Unstructured
                {
                    start.extend_from_slice(&lmm_final.theta);
                } else {
                    start.extend_from_slice(&config.cov_structure.default_init_theta(q_random));
                }
                let mut bound_pairs = vec![(None, None); p];
                bound_pairs.extend(config.cov_structure.default_bounds(q_random));
                let bounds = Bounds::new(bound_pairs)?;
                bounds.project(&mut start);

                let fd_obj = FiniteDiffObjective::new(&obj);
                let lbfgs_cfg = LbfgsConfig {
                    optim: config.optim.clone(),
                    ..LbfgsConfig::default()
                };
                let mut best_x = start.clone();
                let mut best_val = obj.value(&best_x).unwrap_or(f64::INFINITY);
                let mut lap_conv = false;

                if let Ok(res) = minimize_lbfgs_b(&fd_obj, &start, &bounds, &lbfgs_cfg)
                    && res.value < best_val
                {
                    best_x = res.x;
                    best_val = res.value;
                    lap_conv = res.converged;
                    outer_iters += res.iterations;
                }
                if !lap_conv {
                    let p_cfg = PowellConfig {
                        max_iter: 120,
                        f_tol: 1e-10,
                        x_tol: 1e-8,
                        line_tol: 1e-9,
                    };
                    if let Ok(p_res) = powell(&obj, &best_x, &p_cfg)
                        && p_res.value < best_val
                    {
                        best_x = p_res.x;
                        bounds.project(&mut best_x);
                        lap_conv = p_res.converged;
                        outer_iters += p_res.iterations;
                    }
                }

                beta = best_x[..p].to_vec();
                let theta_hat = &best_x[p..];
                lambda = config.cov_structure.build_lambda(
                    q_random,
                    theta_hat,
                    config.time_coords.as_deref(),
                )?;
                let d_l = lambda.ncols();
                let u0 = vec![0.0_f64; d_l];
                let mut s_tot = 0.0_f64;
                let mut ld_tot = 0.0_f64;
                for g in 0..n_groups {
                    let (ug, sg, ldg) = solve_group_laplace_mode(
                        &group_blocks[g],
                        func,
                        &beta,
                        lambda.as_ref(),
                        &u0,
                    )?;
                    u_all[g] = ug;
                    b_all[g] = mat_vec_mul(lambda.as_ref(), &u_all[g])?;
                    s_tot += sg;
                    ld_tot += ldg;
                }
                let nf = n as f64;
                let sigma2_ml = (s_tot / nf).max(1e-300);
                let dev = ld_tot + nf * (1.0 + (2.0 * PI * sigma2_ml).ln());
                let ll = -0.5 * dev;
                let mut psi = mat_mul(lambda.as_ref(), lambda.as_ref().transpose())?;
                for r in 0..q_random {
                    for c in 0..q_random {
                        psi[(r, c)] *= sigma2_ml;
                    }
                }
                symmetrize(&mut psi)?;

                // Linearize at the Laplace mode to obtain fixed-effect VCOV and unit influence
                let mut x_lin = Mat::<f64>::zeros(n, p);
                let mut z_lin = Mat::<f64>::zeros(n, q_random);
                let mut w_resp = vec![0.0_f64; n];
                for (g_idx, gb) in group_blocks.iter().enumerate() {
                    let ng = gb.rows.len();
                    let mut f_g = vec![0.0_f64; ng];
                    let mut x_g = Mat::<f64>::zeros(ng, p);
                    let mut z_g = Mat::<f64>::zeros(ng, q_random);
                    func.eval_and_jacobians(
                        gb.x_g.as_ref(),
                        &beta,
                        &b_all[g_idx],
                        &mut f_g,
                        &mut x_g,
                        &mut z_g,
                    )?;
                    let xb = mat_vec_mul(x_g.as_ref(), &beta)?;
                    let zb = mat_vec_mul(z_g.as_ref(), &b_all[g_idx])?;
                    for r in 0..ng {
                        let row_i = gb.rows[r];
                        w_resp[row_i] = gb.y_g[r] - f_g[r] + xb[r] + zb[r];
                        for j in 0..p {
                            x_lin[(row_i, j)] = x_g[(r, j)];
                        }
                        for k in 0..q_random {
                            z_lin[(row_i, k)] = z_g[(r, k)];
                        }
                    }
                }
                if let Ok(lin_fit) = LmmModel::fit_structured(
                    x_lin.as_ref(),
                    &w_resp,
                    z_lin.as_ref(),
                    groups,
                    &lmm_spec,
                    Some(&names),
                ) {
                    lmm_final = lin_fit;
                }
                (dev, ll, sigma2_ml, psi, lap_conv)
            }
        };

        // Compute final marginal and conditional predictions & residuals
        let zero_b = vec![0.0_f64; q_random];
        let mut fitted_fixed = vec![0.0_f64; n];
        func.eval(x, &beta, &zero_b, &mut fitted_fixed)?;

        let mut fitted_conditional = vec![0.0_f64; n];
        let mut random_effects = Mat::<f64>::zeros(n_groups, q_random);
        for (g_idx, gb) in group_blocks.iter().enumerate() {
            for k in 0..q_random {
                random_effects[(g_idx, k)] = b_all[g_idx][k];
            }
            let mut f_g = vec![0.0_f64; gb.rows.len()];
            func.eval(gb.x_g.as_ref(), &beta, &b_all[g_idx], &mut f_g)?;
            for (r, &orig_row) in gb.rows.iter().enumerate() {
                fitted_conditional[orig_row] = f_g[r];
            }
        }
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted_conditional.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();

        let vcov_beta = lmm_final.vcov_beta.clone();
        let std_errors = std_errors_from_vcov(vcov_beta.as_ref());
        let df_resid = (n - p) as f64;
        let (t_values, p_values, conf_int) =
            t_inference(&beta, &std_errors, df_resid, config.alpha)?;

        let n_var_params = config.cov_structure.n_params(q_random) + 1;
        let k_tot = (p + n_var_params) as f64;
        let aic = final_dev + 2.0 * k_tot;
        let bic = final_dev + (n as f64).ln() * k_tot;

        Ok(NlmeFit {
            beta,
            vcov_beta,
            std_errors,
            t_values,
            p_values,
            conf_int,
            random_cov: final_random_cov,
            lambda_rel: lambda,
            sigma2: final_sigma2,
            random_effects,
            group_ids,
            fitted_fixed,
            fitted_conditional,
            residuals,
            log_likelihood: final_ll,
            deviance: final_dev,
            aic,
            bic,
            method: config.method,
            cov_structure: config.cov_structure,
            reml: config.reml && config.method == NlmeMethod::LindstromBates,
            n_obs: n,
            n_groups,
            iterations: outer_iters,
            converged,
            param_names: names,
            unit_influence: lmm_final.unit_influence,
            evaluator: None,
        })
    }

    /// Fit an NLME model and attach `func` on [`NlmeFit`] so [`Predictable<MatRef<'_, f64>>`]
    /// works directly.
    ///
    /// # Errors
    ///
    /// Propagates all errors from [`Self::fit`].
    #[allow(
        clippy::too_many_arguments,
        reason = "NLME entry point mirrors NlmeModel::fit"
    )]
    pub fn fit_with_predictor<F: NlmeFunction + Send + Sync + 'static>(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[usize],
        func: F,
        beta_init: &[f64],
        q_random: usize,
        config: &NlmeConfig,
        param_names: Option<&[String]>,
    ) -> SoResult<NlmeFit> {
        let fit = Self::fit(
            x,
            y,
            groups,
            &func,
            beta_init,
            q_random,
            config,
            param_names,
        )?;
        Ok(fit.with_function(func))
    }
}
