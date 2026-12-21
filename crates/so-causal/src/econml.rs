//! EconML-style Heterogeneous Treatment Effects (CATE), CATE validation & heterogeneity
//! tests, and globally optimal doubly-robust Policy Learning:
//! - [`LinearDml`] (HC1/HC3/Clustered linear CATE inference),
//! - [`SparseLinearDml`] (high-dimensional Debiased Lasso CATE inference),
//! - [`NonParamDml`] (weighted Robinson pseudo-outcome R-loss),
//! - [`CausalForestDml`] (cross-fitted orthogonalization + [`so_learners::GrfCausalForest`]),
//! - [`DrLearner`] (Doubly Robust AIPW pseudo-outcome with Linear, GRF Forest, or NonParam final stage),
//! - Meta-learners: [`SLearner`], [`TLearner`], [`XLearner`], [`RLearner`],
//! - Heterogeneity tests: [`blp_test`], [`gates_test`], [`uplift_qini_autoc`] (Yadlowsky et al. 2024 RATE/AUTOC),
//! - Globally optimal depth-1/2/3 Athey–Wager (2021) [`PolicyTree`].

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, VcovKind, validate_finite_slice};
use so_learners::{
    ClassifierFactory, GrfCausalForest, GrfConfig, GrfPrediction, GrfRegressionForest, Predictor,
    ProbPredictor, RegressorFactory,
};
use so_linalg::{Mat, MatRef, validate_finite_mat};
use so_reg::{DebiasedLasso, DebiasedLassoConfig};

use crate::utils::{
    append_col, build_folds, chi2_sf, cross_fit_classifier, cross_fit_regressor,
    cross_fit_subset_regressor, hstack_mats, mean_slice, normal_crit, normal_two_sided_p,
    ols_with_vcov, quad_form, serde_mat, subset_mat, subset_slice, validate_alpha,
    validate_binary_slice, validate_propensity_clip, validate_vec_len, validate_x_and_y,
};

/// Pointwise CATE predictions paired with standard errors and `(1 - alpha)` normal CIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatePrediction {
    /// Pointwise CATE estimates $\hat{\tau}(x_q)$.
    pub estimates: Vec<f64>,
    /// Pointwise standard errors $\widehat{\mathrm{SE}}(\hat{\tau}(x_q))$.
    pub std_errors: Vec<f64>,
    /// Pointwise `(1 - alpha)` confidence intervals.
    pub conf_int: Vec<ConfInt>,
}

struct DmlResidualRequest<'a> {
    context: &'a str,
    y: &'a [f64],
    t: &'a [f64],
    x_het: MatRef<'a, f64>,
    w_controls: Option<MatRef<'a, f64>>,
    n_folds: usize,
    clusters: Option<&'a [usize]>,
    seed: u64,
}

/// Build the nuisance conditioning matrix $Z = [X_{\text{het}}, W_{\text{controls}}]$ and
/// compute cross-fitted Robinson residuals $(\tilde{Y}, \tilde{T})$.
fn cross_fit_dml_residuals(
    req: &DmlResidualRequest<'_>,
    model_y: &dyn RegressorFactory,
    model_t: &dyn RegressorFactory,
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let (n, _) = validate_x_and_y(req.context, req.x_het, req.y)?;
    validate_vec_len(&format!("{} t", req.context), req.t.len(), n)?;
    validate_finite_slice(&format!("{} t", req.context), req.t)?;

    let z_owned: Mat<f64> = match req.w_controls {
        Some(w) => {
            validate_finite_mat(&format!("{} w_controls", req.context), w)?;
            if w.ncols() == 0 {
                req.x_het.to_owned_mat()
            } else {
                hstack_mats(req.x_het, w)?
            }
        }
        None => req.x_het.to_owned_mat(),
    };

    let mut rng = SoRng::seed(req.seed);
    let folds = build_folds(n, req.n_folds, None, req.clusters, &mut rng)?;
    let y_hat = cross_fit_regressor(
        z_owned.as_ref(),
        req.y,
        &folds,
        model_y,
        rng.split_stream(1).seed_value(),
    )?;
    let t_hat = cross_fit_regressor(
        z_owned.as_ref(),
        req.t,
        &folds,
        model_t,
        rng.split_stream(2).seed_value(),
    )?;

    let y_tilde: Vec<f64> = req
        .y
        .iter()
        .zip(y_hat.iter())
        .map(|(&yi, &yh)| yi - yh)
        .collect();
    let t_tilde: Vec<f64> = req
        .t
        .iter()
        .zip(t_hat.iter())
        .map(|(&ti, &th)| ti - th)
        .collect();
    Ok((y_tilde, t_tilde))
}

fn build_interaction_design(
    x_het: MatRef<'_, f64>,
    t_tilde: &[f64],
    fit_intercept: bool,
) -> Mat<f64> {
    let n = x_het.nrows();
    let px = x_het.ncols();
    if fit_intercept {
        Mat::from_fn(n, px + 1, |i, j| {
            if j == 0 {
                t_tilde[i]
            } else {
                t_tilde[i] * x_het[(i, j - 1)]
            }
        })
    } else {
        Mat::from_fn(n, px, |i, j| t_tilde[i] * x_het[(i, j)])
    }
}

fn col_means(x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 {
        return Ok(vec![0.0_f64; p]);
    }
    let mut means = Vec::with_capacity(p);
    let mut col_buf = Vec::new();
    for j in 0..p {
        let col = x.col(j).map_err(so_linalg::map_error)?;
        let mean = if let Some(slice) = col.try_as_col_major_slice() {
            so_linalg::accurate_mean(slice)?
        } else {
            col_buf.clear();
            col_buf.extend((0..n).map(|i| col[(i, 0)]));
            so_linalg::accurate_mean(&col_buf)?
        };
        means.push(mean);
    }
    Ok(means)
}

fn linear_cate_effect(
    context: &str,
    x_test: MatRef<'_, f64>,
    intercept: f64,
    coef: &[f64],
) -> SoResult<Vec<f64>> {
    if x_test.ncols() != coef.len() {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} x_test columns"),
            expected: coef.len(),
            actual: x_test.ncols(),
        });
    }
    validate_finite_mat(&format!("{context} x_test"), x_test)?;
    if x_test.nrows() == 0 {
        return Ok(Vec::new());
    }
    if coef.is_empty() {
        return Ok(vec![intercept; x_test.nrows()]);
    }
    let mut out = so_linalg::mat_vec_mul(x_test, coef)?;
    if intercept != 0.0 {
        for v in &mut out {
            *v += intercept;
        }
    }
    Ok(out)
}

struct LinearCateSpec<'a> {
    intercept: f64,
    coef: &'a [f64],
    vcov: MatRef<'a, f64>,
    fit_intercept: bool,
}

fn linear_cate_interval(
    context: &str,
    x_test: MatRef<'_, f64>,
    spec: &LinearCateSpec<'_>,
    alpha: f64,
) -> SoResult<CatePrediction> {
    validate_alpha(context, alpha)?;
    let estimates = linear_cate_effect(context, x_test, spec.intercept, spec.coef)?;
    let crit = normal_crit(alpha);
    let px = spec.coef.len();
    let d = if spec.fit_intercept { px + 1 } else { px };
    let mut phi = vec![0.0_f64; d];
    let mut std_errors = Vec::with_capacity(x_test.nrows());
    let mut conf_int = Vec::with_capacity(x_test.nrows());

    for (i, &est) in estimates.iter().enumerate() {
        if spec.fit_intercept {
            phi[0] = 1.0;
            for (j, slot) in phi[1..].iter_mut().enumerate() {
                *slot = x_test[(i, j)];
            }
        } else {
            for (j, slot) in phi.iter_mut().enumerate() {
                *slot = x_test[(i, j)];
            }
        }
        let se = quad_form(&phi, spec.vcov)?.max(0.0).sqrt();
        let half = crit * se;
        std_errors.push(se);
        conf_int.push(ConfInt::new(est - half, est + half, 1.0 - alpha)?);
    }
    Ok(CatePrediction {
        estimates,
        std_errors,
        conf_int,
    })
}

fn linear_ate_interval(
    context: &str,
    spec: &LinearCateSpec<'_>,
    x_mean: &[f64],
    train_cate_var: f64,
    n_obs: usize,
    alpha: f64,
) -> SoResult<(f64, f64, ConfInt)> {
    validate_alpha(context, alpha)?;
    let ate = spec.intercept + so_linalg::dot(x_mean, spec.coef)?;
    let px = spec.coef.len();
    let mut phi_bar = Vec::with_capacity(px + usize::from(spec.fit_intercept));
    if spec.fit_intercept {
        phi_bar.push(1.0);
    }
    phi_bar.extend_from_slice(x_mean);
    let param_var = quad_form(&phi_bar, spec.vcov)?.max(0.0);
    let x_var_term = if n_obs > 0 {
        train_cate_var / (n_obs as f64)
    } else {
        0.0
    };
    let se = (param_var + x_var_term).max(0.0).sqrt();
    let half = normal_crit(alpha) * se;
    let ci = ConfInt::new(ate - half, ate + half, 1.0 - alpha)?;
    Ok((ate, se, ci))
}

// ============================================================================
// 1. LinearDml
// ============================================================================

/// Configuration for [`LinearDml::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearDmlConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Include baseline CATE intercept $\theta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Robust covariance kind (`HC1`, `HC3`, `Homoskedastic`, etc.; default `HC3`).
    pub vcov_kind: VcovKind,
    /// Optional cluster IDs enabling cluster-grouped cross-fitting and clustered SEs.
    pub clusters: Option<Vec<usize>>,
    /// Significance level for coefficient CIs (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for LinearDmlConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            fit_intercept: true,
            vcov_kind: VcovKind::HC3,
            clusters: None,
            alpha: 0.05,
            seed: 42,
        }
    }
}

/// Parametric linear CATE Double Machine Learning model $\tau(X) = \theta_0 + X^\top \theta_1$
/// with cross-fitted residualization and HC1/HC3/Clustered pointwise CATE inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearDml {
    /// Estimated baseline CATE intercept $\hat{\theta}_0$ (`0.0` if `fit_intercept == false`).
    pub intercept: f64,
    /// Estimated heterogeneity slope coefficients $\hat{\theta}_1 \in \mathbb{R}^{p_x}$.
    pub coef: Vec<f64>,
    /// Joint covariance matrix $\hat{V}_\theta$ (includes intercept at index 0 when `fit_intercept == true`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Parameter standard errors aligned with `vcov`.
    pub std_errors: Vec<f64>,
    /// Parameter two-sided $p$-values aligned with `vcov`.
    pub p_values: Vec<f64>,
    /// Parameter `(1 - alpha)` confidence intervals aligned with `vcov`.
    pub conf_int: Vec<ConfInt>,
    /// Whether an intercept $\theta_0$ was included.
    pub fit_intercept: bool,
    /// Cross-fitted outcome residuals $\tilde{Y}$.
    pub y_tilde: Vec<f64>,
    /// Cross-fitted treatment residuals $\tilde{T}$.
    pub t_tilde: Vec<f64>,
    /// Number of training observations $n$.
    pub n_obs: usize,
    x_mean: Vec<f64>,
    train_cate_var: f64,
}

impl LinearDml {
    /// Fit a parametric linear CATE DoubleML model on `(y, t, x_het, w_controls)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, collinearity, or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x_het: MatRef<'_, f64>,
        w_controls: Option<MatRef<'_, f64>>,
        model_y: &dyn RegressorFactory,
        model_t: &dyn RegressorFactory,
        config: &LinearDmlConfig,
    ) -> SoResult<Self> {
        let req = DmlResidualRequest {
            context: "LinearDml::fit",
            y,
            t,
            x_het,
            w_controls,
            n_folds: config.n_folds,
            clusters: config.clusters.as_deref(),
            seed: config.seed,
        };
        let (y_tilde, t_tilde) = cross_fit_dml_residuals(&req, model_y, model_t)?;
        let n = x_het.nrows();
        let design = build_interaction_design(x_het, &t_tilde, config.fit_intercept);
        let ols = ols_with_vcov(
            design.as_ref(),
            &y_tilde,
            config.vcov_kind,
            config.clusters.as_deref(),
            config.alpha,
        )?;

        let (intercept, coef) = if config.fit_intercept {
            (ols.coef[0], ols.coef[1..].to_vec())
        } else {
            (0.0, ols.coef)
        };
        let x_mean = col_means(x_het)?;
        let train_cates = linear_cate_effect("LinearDml::fit", x_het, intercept, &coef)?;
        let mean_cate = mean_slice(&train_cates);
        let train_cate_var = if n >= 2 {
            train_cates
                .iter()
                .map(|&v| (v - mean_cate).powi(2))
                .sum::<f64>()
                / ((n - 1) as f64)
        } else {
            0.0
        };

        Ok(Self {
            intercept,
            coef,
            vcov: ols.vcov,
            std_errors: ols.std_errors,
            p_values: ols.p_values,
            conf_int: ols.conf_int,
            fit_intercept: config.fit_intercept,
            y_tilde,
            t_tilde,
            n_obs: n,
            x_mean,
            train_cate_var,
        })
    }

    /// Predict pointwise CATE $\hat{\tau}(x) = \hat{\theta}_0 + x^\top \hat{\theta}_1$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        linear_cate_effect("LinearDml::effect", x_test, self.intercept, &self.coef)
    }

    /// Predict pointwise CATE paired with exact analytical standard errors
    /// $\sqrt{\phi(x)^\top \hat{V}_\theta \phi(x)}$ and `(1 - alpha)` confidence intervals.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `alpha`, column mismatch, or non-finite inputs.
    pub fn effect_interval(&self, x_test: MatRef<'_, f64>, alpha: f64) -> SoResult<CatePrediction> {
        let spec = LinearCateSpec {
            intercept: self.intercept,
            coef: &self.coef,
            vcov: self.vcov.as_ref(),
            fit_intercept: self.fit_intercept,
        };
        linear_cate_interval("LinearDml::effect_interval", x_test, &spec, alpha)
    }

    /// Estimated training-population Average Treatment Effect $\hat{\tau}(\bar{X})$.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.intercept + so_linalg::dot(&self.x_mean, &self.coef).unwrap_or(0.0)
    }

    /// Estimated ATE, standard error, and `(1 - alpha)` confidence interval.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `alpha` is outside `(0, 1)`.
    pub fn ate_interval(&self, alpha: f64) -> SoResult<(f64, f64, ConfInt)> {
        let spec = LinearCateSpec {
            intercept: self.intercept,
            coef: &self.coef,
            vcov: self.vcov.as_ref(),
            fit_intercept: self.fit_intercept,
        };
        linear_ate_interval(
            "LinearDml::ate_interval",
            &spec,
            &self.x_mean,
            self.train_cate_var,
            self.n_obs,
            alpha,
        )
    }
}

// ============================================================================
// 2. SparseLinearDml (High-Dimensional Debiased Lasso CATE)
// ============================================================================

/// Configuration for [`SparseLinearDml::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseLinearDmlConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Include baseline CATE intercept $\theta_0$ (default `true`).
    pub fit_intercept: bool,
    /// Underlying Zhang–Zhang / van de Geer [`DebiasedLassoConfig`].
    pub debiased_config: DebiasedLassoConfig,
    /// Deterministic RNG seed for cross-fitting (default `42`).
    pub seed: u64,
}

impl Default for SparseLinearDmlConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            fit_intercept: true,
            debiased_config: DebiasedLassoConfig {
                fit_intercept: false,
                ..DebiasedLassoConfig::default()
            },
            seed: 42,
        }
    }
}

/// High-dimensional Sparse Linear DML CATE estimator backed by [`so_reg::DebiasedLasso`]
/// over orthogonalized treatment-feature interactions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseLinearDml {
    /// Debiased baseline CATE intercept $\hat{\theta}_0$.
    pub intercept: f64,
    /// Debiased heterogeneity coefficients $\hat{\theta}_1^{\text{db}}$.
    pub coef: Vec<f64>,
    /// Initial sparse Lasso coefficients (including intercept at index 0 if `fit_intercept`).
    pub lasso_coef: Vec<f64>,
    /// Debiased Lasso asymptotic covariance matrix $\hat{V}_{\theta}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Valid post-selection standard errors.
    pub std_errors: Vec<f64>,
    /// Valid post-selection two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Valid post-selection confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Whether an intercept was included.
    pub fit_intercept: bool,
    /// Cross-fitted outcome residuals $\tilde{Y}$.
    pub y_tilde: Vec<f64>,
    /// Cross-fitted treatment residuals $\tilde{T}$.
    pub t_tilde: Vec<f64>,
    /// Sample size $n$.
    pub n_obs: usize,
    x_mean: Vec<f64>,
    train_cate_var: f64,
}

impl SparseLinearDml {
    /// Fit a high-dimensional Debiased Lasso CATE model on `(y, t, x_het, w_controls)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, nuisance failure, or Debiased Lasso failure.
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x_het: MatRef<'_, f64>,
        w_controls: Option<MatRef<'_, f64>>,
        model_y: &dyn RegressorFactory,
        model_t: &dyn RegressorFactory,
        config: &SparseLinearDmlConfig,
    ) -> SoResult<Self> {
        let req = DmlResidualRequest {
            context: "SparseLinearDml::fit",
            y,
            t,
            x_het,
            w_controls,
            n_folds: config.n_folds,
            clusters: None,
            seed: config.seed,
        };
        let (y_tilde, t_tilde) = cross_fit_dml_residuals(&req, model_y, model_t)?;
        let n = x_het.nrows();
        let sqrt_nf = (n as f64).sqrt();
        let rms_t = so_linalg::l2_norm(&t_tilde) / sqrt_nf;
        if !rms_t.is_finite() || rms_t <= 0.0 {
            return Err(SoError::SingularMatrix(
                "SparseLinearDml::fit: residualized treatment has zero variance".to_owned(),
            ));
        }
        let rms_y = so_linalg::l2_norm(&y_tilde) / sqrt_nf;
        let s_t = so_linalg::nearest_pow2_scale(rms_t);
        let s_y = if rms_y.is_finite() && rms_y > 0.0 {
            so_linalg::nearest_pow2_scale(rms_y)
        } else {
            1.0
        };
        let t_tilde_eq: Vec<f64> = t_tilde.iter().map(|&v| v / s_t).collect();
        let y_tilde_eq: Vec<f64> = y_tilde.iter().map(|&v| v / s_y).collect();
        let design = build_interaction_design(x_het, &t_tilde_eq, config.fit_intercept);

        let mut db_cfg = config.debiased_config.clone();
        db_cfg.fit_intercept = false;
        db_cfg.lambda_init = db_cfg.lambda_init.map(|l| l / s_y);
        let db_fit = DebiasedLasso::fit(design.as_ref(), &y_tilde_eq, &db_cfg, None)?;

        let ratio = s_y / s_t;
        let ratio2 = ratio * ratio;
        let coefficients: Vec<f64> = db_fit.coefficients.iter().map(|&v| v * ratio).collect();
        let lasso_coef: Vec<f64> = db_fit
            .lasso_coefficients
            .iter()
            .map(|&v| v * ratio)
            .collect();
        let std_errors: Vec<f64> = db_fit.std_errors.iter().map(|&v| v * ratio).collect();
        let conf_int: Vec<ConfInt> = db_fit
            .conf_int
            .iter()
            .map(|ci| ConfInt::new(ci.lower * ratio, ci.upper * ratio, ci.level))
            .collect::<SoResult<_>>()?;
        let mut vcov = db_fit.vcov;
        so_linalg::mat_scal_in_place(ratio2, vcov.as_mut())?;

        let (intercept, coef) = if config.fit_intercept {
            (coefficients[0], coefficients[1..].to_vec())
        } else {
            (0.0, coefficients)
        };
        let x_mean = col_means(x_het)?;
        let train_cates = linear_cate_effect("SparseLinearDml::fit", x_het, intercept, &coef)?;
        let mean_cate = mean_slice(&train_cates);
        let train_cate_var = if n >= 2 {
            train_cates
                .iter()
                .map(|&v| (v - mean_cate).powi(2))
                .sum::<f64>()
                / ((n - 1) as f64)
        } else {
            0.0
        };

        Ok(Self {
            intercept,
            coef,
            lasso_coef,
            vcov,
            std_errors,
            p_values: db_fit.p_values,
            conf_int,
            fit_intercept: config.fit_intercept,
            y_tilde,
            t_tilde,
            n_obs: n,
            x_mean,
            train_cate_var,
        })
    }

    /// Predict pointwise debiased CATE $\hat{\tau}(x)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        linear_cate_effect(
            "SparseLinearDml::effect",
            x_test,
            self.intercept,
            &self.coef,
        )
    }

    /// Predict pointwise debiased CATE with post-selection standard errors and CIs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `alpha`, column mismatch, or non-finite inputs.
    pub fn effect_interval(&self, x_test: MatRef<'_, f64>, alpha: f64) -> SoResult<CatePrediction> {
        let spec = LinearCateSpec {
            intercept: self.intercept,
            coef: &self.coef,
            vcov: self.vcov.as_ref(),
            fit_intercept: self.fit_intercept,
        };
        linear_cate_interval("SparseLinearDml::effect_interval", x_test, &spec, alpha)
    }

    /// Estimated training-population ATE.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.intercept + so_linalg::dot(&self.x_mean, &self.coef).unwrap_or(0.0)
    }

    /// Estimated ATE, standard error, and `(1 - alpha)` confidence interval.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `alpha` is outside `(0, 1)`.
    pub fn ate_interval(&self, alpha: f64) -> SoResult<(f64, f64, ConfInt)> {
        let spec = LinearCateSpec {
            intercept: self.intercept,
            coef: &self.coef,
            vcov: self.vcov.as_ref(),
            fit_intercept: self.fit_intercept,
        };
        linear_ate_interval(
            "SparseLinearDml::ate_interval",
            &spec,
            &self.x_mean,
            self.train_cate_var,
            self.n_obs,
            alpha,
        )
    }
}

// ============================================================================
// 3. NonParamDml (Weighted Robinson R-Loss)
// ============================================================================

/// Configuration for [`NonParamDml::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NonParamDmlConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Minimum $|\tilde{T}_i|$ threshold to exclude near-zero treatment-residual outliers (default `1e-4`).
    pub min_t_tilde_tol: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for NonParamDmlConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            min_t_tilde_tol: 1e-4,
            seed: 42,
        }
    }
}

/// Nonparametric Double Machine Learning CATE estimator minimizing the exact weighted
/// Robinson R-loss $\sum_i \tilde{T}_i^2 \bigl(\tilde{Y}_i / \tilde{T}_i - \tau(X_i)\bigr)^2$.
pub struct NonParamDml {
    final_model: Box<dyn Predictor>,
    ate: f64,
    y_tilde: Vec<f64>,
    t_tilde: Vec<f64>,
    n_obs: usize,
    n_used: usize,
}

impl NonParamDml {
    /// Fit a Nonparametric DML model with arbitrary final-stage [`RegressorFactory`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, degenerate treatment residuals, or learner failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical EconML NonParamDML signature taking y, t, x_het, w_controls, 3 learners, and config"
    )]
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x_het: MatRef<'_, f64>,
        w_controls: Option<MatRef<'_, f64>>,
        model_y: &dyn RegressorFactory,
        model_t: &dyn RegressorFactory,
        model_final: &dyn RegressorFactory,
        config: &NonParamDmlConfig,
    ) -> SoResult<Self> {
        if !config.min_t_tilde_tol.is_finite() || config.min_t_tilde_tol < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "NonParamDmlConfig::min_t_tilde_tol must be non-negative, got {}",
                config.min_t_tilde_tol
            )));
        }
        let n = x_het.nrows();
        let t_mean = mean_slice(t);
        let t_var = t.iter().map(|&v| (v - t_mean).powi(2)).sum::<f64>() / ((n - 1).max(1) as f64);
        let t_sd = t_var.max(0.0).sqrt();
        let t_max_abs = so_linalg::inf_norm(t);
        if !t_sd.is_finite() || t_sd <= 0.0 || t_sd <= 64.0 * f64::EPSILON * t_max_abs {
            return Err(SoError::InvalidInput(
                "NonParamDml::fit: treatment `t` is constant (zero variance)".to_owned(),
            ));
        }

        let req = DmlResidualRequest {
            context: "NonParamDml::fit",
            y,
            t,
            x_het,
            w_controls,
            n_folds: config.n_folds,
            clusters: None,
            seed: config.seed,
        };
        let (y_tilde, t_tilde) = cross_fit_dml_residuals(&req, model_y, model_t)?;
        let tol = config.min_t_tilde_tol.max(1e-12) * t_sd;

        let mut kept_rows = Vec::with_capacity(n);
        let mut pseudo_y = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for (i, (&yt, &tt)) in y_tilde.iter().zip(t_tilde.iter()).enumerate() {
            if tt.abs() > tol {
                kept_rows.push(i);
                pseudo_y.push(yt / tt);
                weights.push(tt * tt);
            }
        }
        if kept_rows.len() < 4 {
            return Err(SoError::InsufficientObservations {
                context: "NonParamDml non-degenerate treatment residuals".to_owned(),
                required: 4,
                actual: kept_rows.len(),
            });
        }
        // Normalize positive R-loss weights to unit mean so downstream learners see O(1) weights
        // regardless of treatment scale.
        let w_mean = mean_slice(&weights);
        if w_mean > 0.0 && w_mean.is_finite() {
            for wi in &mut weights {
                *wi /= w_mean;
            }
        }

        let x_kept = subset_mat(x_het, &kept_rows);
        let final_seed = SoRng::seed(config.seed).split_stream(99).seed_value();
        let final_model =
            model_final.fit(x_kept.as_ref(), &pseudo_y, Some(&weights), final_seed)?;
        let train_preds = final_model.predict(x_het)?;
        let ate = mean_slice(&train_preds);

        Ok(Self {
            final_model,
            ate,
            y_tilde,
            t_tilde,
            n_obs: n,
            n_used: kept_rows.len(),
        })
    }

    /// Predict heterogeneous CATE $\hat{\tau}(x)$ for every row of `x_test`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.final_model.predict(x_test)
    }

    /// Average predicted CATE over the training covariates.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.ate
    }

    /// Cross-fitted outcome residuals $\tilde{Y}$.
    #[must_use]
    pub fn y_tilde(&self) -> &[f64] {
        &self.y_tilde
    }

    /// Cross-fitted treatment residuals $\tilde{T}$.
    #[must_use]
    pub fn t_tilde(&self) -> &[f64] {
        &self.t_tilde
    }

    /// Total training observations $n$.
    #[must_use]
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Number of training observations passing `|t_tilde| > min_t_tilde_tol`.
    #[must_use]
    pub fn n_used(&self) -> usize {
        self.n_used
    }
}

// ============================================================================
// 4. CausalForestDml (Cross-Fitted Orthogonalization + GRF Causal Forest)
// ============================================================================

/// Configuration for [`CausalForestDml::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalForestDmlConfig {
    /// Number of cross-fitting folds $K \ge 2$ for nuisance orthogonalization (default `5`).
    pub n_folds: usize,
    /// Generalized Random Forest configuration for the final [`GrfCausalForest`].
    pub grf_config: GrfConfig,
    /// Deterministic RNG seed for nuisance cross-fitting (default `42`).
    pub seed: u64,
}

impl Default for CausalForestDmlConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            grf_config: GrfConfig::default(),
            seed: 42,
        }
    }
}

/// Causal Forest DML: cross-fits flexible nuisance learners on `[X_het, W_controls]` and
/// fits an honest [`so_learners::GrfCausalForest`] on `(X_het, Y_tilde, T_tilde)` with
/// Bootstrap-of-Little-Bags (BLB) pointwise CATE standard errors and confidence intervals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CausalForestDml {
    forest: GrfCausalForest,
    y_tilde: Vec<f64>,
    t_tilde: Vec<f64>,
}

impl CausalForestDml {
    /// Fit a Causal Forest DML model on `(y, t, x_het, w_controls)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, nuisance failure, or GRF fitting failure.
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x_het: MatRef<'_, f64>,
        w_controls: Option<MatRef<'_, f64>>,
        model_y: &dyn RegressorFactory,
        model_t: &dyn RegressorFactory,
        config: &CausalForestDmlConfig,
    ) -> SoResult<Self> {
        let req = DmlResidualRequest {
            context: "CausalForestDml::fit",
            y,
            t,
            x_het,
            w_controls,
            n_folds: config.n_folds,
            clusters: None,
            seed: config.seed,
        };
        let (y_tilde, t_tilde) = cross_fit_dml_residuals(&req, model_y, model_t)?;
        let forest =
            GrfCausalForest::fit_orthogonalized(x_het, &y_tilde, &t_tilde, &config.grf_config)?;
        Ok(Self {
            forest,
            y_tilde,
            t_tilde,
        })
    }

    /// Predict heterogeneous CATE $\hat{\tau}(x)$ for every row of `x_test`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.forest.predict(x_test)
    }

    /// Predict heterogeneous CATE paired with honest BLB pointwise standard errors and CIs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `alpha`, column mismatch, or non-finite inputs.
    pub fn effect_interval(&self, x_test: MatRef<'_, f64>, alpha: f64) -> SoResult<GrfPrediction> {
        self.forest.predict_with_se(x_test, alpha)
    }

    /// Global Robinson ATE over the orthogonalized training sample.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.forest.global_ate()
    }

    /// Depth-weighted normalized GRF variable importances across `x_het`.
    #[must_use]
    pub fn variable_importances(&self) -> &[f64] {
        self.forest.variable_importances()
    }

    /// Borrow the underlying [`GrfCausalForest`].
    #[must_use]
    pub fn forest(&self) -> &GrfCausalForest {
        &self.forest
    }

    /// Cross-fitted outcome residuals $\tilde{Y}$.
    #[must_use]
    pub fn y_tilde(&self) -> &[f64] {
        &self.y_tilde
    }

    /// Cross-fitted treatment residuals $\tilde{T}$.
    #[must_use]
    pub fn t_tilde(&self) -> &[f64] {
        &self.t_tilde
    }
}

// ============================================================================
// 5. DrLearner (Kennedy 2023 Doubly Robust CATE Learner)
// ============================================================================

/// Final-stage CATE regression model specification for [`DrLearner`].
pub enum DrFinalKind<'a> {
    /// Linear regression of DR pseudo-outcomes $\hat{\Gamma}_i$ on `x_het` with robust SEs.
    Linear {
        /// Include baseline intercept $\theta_0$.
        fit_intercept: bool,
        /// Sandwich covariance estimator kind (e.g., `VcovKind::HC3`).
        vcov_kind: VcovKind,
    },
    /// Honest [`GrfRegressionForest`] on `(x_het, dr_scores)` with BLB pointwise CIs.
    Forest(GrfConfig),
    /// Arbitrary nonparametric [`RegressorFactory`] on `(x_het, dr_scores)`.
    NonParam(&'a dyn RegressorFactory),
}

/// Configuration for [`DrLearner::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DrLearnerConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Symmetric propensity clipping margin (default `0.01`).
    pub propensity_clip: f64,
    /// Significance level for internal linear-stage summaries (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for DrLearnerConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            propensity_clip: 0.01,
            alpha: 0.05,
            seed: 42,
        }
    }
}

enum DrFinalModel {
    Linear {
        intercept: f64,
        coef: Vec<f64>,
        vcov: Mat<f64>,
        fit_intercept: bool,
    },
    Forest(Box<GrfRegressionForest>),
    NonParam(Box<dyn Predictor>),
}

/// Doubly Robust CATE Learner (Kennedy 2023): cross-fits AIPW pseudo-outcomes $\hat{\Gamma}_i$
/// and regresses them on `x_het` via a Linear, GRF Forest, or Nonparametric final stage.
pub struct DrLearner {
    final_model: DrFinalModel,
    dr_scores: Vec<f64>,
    propensity_scores: Vec<f64>,
    ate: f64,
    ate_se: f64,
}

impl DrLearner {
    /// Fit a Doubly Robust CATE Learner for binary treatment `t` ($0/1$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `t`, or nuisance/final-stage failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical EconML DRLearner signature taking y, t, x_het, w_controls, nuisances, final_kind, and config"
    )]
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x_het: MatRef<'_, f64>,
        w_controls: Option<MatRef<'_, f64>>,
        model_y: &dyn RegressorFactory,
        model_t: &dyn ClassifierFactory,
        final_kind: DrFinalKind<'_>,
        config: &DrLearnerConfig,
    ) -> SoResult<Self> {
        let (n, px) = validate_x_and_y("DrLearner::fit", x_het, y)?;
        validate_vec_len("DrLearner::fit t", t.len(), n)?;
        validate_binary_slice("DrLearner::fit t", t)?;
        validate_propensity_clip("DrLearner::fit", config.propensity_clip)?;
        validate_alpha("DrLearner::fit", config.alpha)?;

        let n_treated = t.iter().filter(|&&d| d >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DrLearner::fit treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let z_owned: Mat<f64> = match w_controls {
            Some(w) => {
                validate_finite_mat("DrLearner::fit w_controls", w)?;
                if w.ncols() == 0 {
                    x_het.to_owned_mat()
                } else {
                    hstack_mats(x_het, w)?
                }
            }
            None => x_het.to_owned_mat(),
        };

        let strata: Vec<i32> = t.iter().map(|&d| i32::from(d >= 0.5)).collect();
        let mask0: Vec<bool> = t.iter().map(|&d| d < 0.5).collect();
        let mask1: Vec<bool> = t.iter().map(|&d| d >= 0.5).collect();

        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(n, config.n_folds, Some(&strata), None, &mut rng)?;

        let prop = cross_fit_classifier(
            z_owned.as_ref(),
            t,
            &folds,
            model_t,
            config.propensity_clip,
            rng.split_stream(1).seed_value(),
        )?;
        let mu0 = cross_fit_subset_regressor(
            z_owned.as_ref(),
            y,
            Some(&mask0),
            &folds,
            model_y,
            rng.split_stream(2).seed_value(),
        )?;
        let mu1 = cross_fit_subset_regressor(
            z_owned.as_ref(),
            y,
            Some(&mask1),
            &folds,
            model_y,
            rng.split_stream(3).seed_value(),
        )?;

        let dr_scores: Vec<f64> = (0..n)
            .map(|i| {
                let di = t[i];
                let ei = prop[i];
                mu1[i] - mu0[i] + di * (y[i] - mu1[i]) / ei
                    - (1.0 - di) * (y[i] - mu0[i]) / (1.0 - ei)
            })
            .collect();

        let ate = mean_slice(&dr_scores);
        let ate_se = (dr_scores.iter().map(|&g| (g - ate).powi(2)).sum::<f64>()
            / ((n * (n - 1)) as f64))
            .max(0.0)
            .sqrt();

        let final_model = match final_kind {
            DrFinalKind::Linear {
                fit_intercept,
                vcov_kind,
            } => {
                let design = if fit_intercept {
                    Mat::from_fn(
                        n,
                        px + 1,
                        |i, j| {
                            if j == 0 { 1.0 } else { x_het[(i, j - 1)] }
                        },
                    )
                } else {
                    x_het.to_owned_mat()
                };
                let ols =
                    ols_with_vcov(design.as_ref(), &dr_scores, vcov_kind, None, config.alpha)?;
                let (intercept, coef) = if fit_intercept {
                    (ols.coef[0], ols.coef[1..].to_vec())
                } else {
                    (0.0, ols.coef)
                };
                DrFinalModel::Linear {
                    intercept,
                    coef,
                    vcov: ols.vcov,
                    fit_intercept,
                }
            }
            DrFinalKind::Forest(grf_cfg) => {
                let forest = GrfRegressionForest::fit(x_het, &dr_scores, &grf_cfg)?;
                DrFinalModel::Forest(Box::new(forest))
            }
            DrFinalKind::NonParam(factory) => {
                let fitted =
                    factory.fit(x_het, &dr_scores, None, rng.split_stream(4).seed_value())?;
                DrFinalModel::NonParam(fitted)
            }
        };

        Ok(Self {
            final_model,
            dr_scores,
            propensity_scores: prop,
            ate,
            ate_se,
        })
    }

    /// Predict heterogeneous CATE $\hat{\tau}(x)$ for every row of `x_test`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        match &self.final_model {
            DrFinalModel::Linear {
                intercept, coef, ..
            } => linear_cate_effect("DrLearner::effect", x_test, *intercept, coef),
            DrFinalModel::Forest(forest) => forest.predict(x_test),
            DrFinalModel::NonParam(model) => model.predict(x_test),
        }
    }

    /// Predict pointwise CATE paired with standard errors and `(1 - alpha)` CIs
    /// (supported for [`DrFinalKind::Linear`] and [`DrFinalKind::Forest`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for [`DrFinalKind::NonParam`], or validation
    /// errors on invalid inputs.
    pub fn effect_interval(&self, x_test: MatRef<'_, f64>, alpha: f64) -> SoResult<CatePrediction> {
        match &self.final_model {
            DrFinalModel::Linear {
                intercept,
                coef,
                vcov,
                fit_intercept,
            } => {
                let spec = LinearCateSpec {
                    intercept: *intercept,
                    coef,
                    vcov: vcov.as_ref(),
                    fit_intercept: *fit_intercept,
                };
                linear_cate_interval("DrLearner::effect_interval", x_test, &spec, alpha)
            }
            DrFinalModel::Forest(forest) => {
                let pred = forest.predict_with_se(x_test, alpha)?;
                Ok(CatePrediction {
                    estimates: pred.estimates,
                    std_errors: pred.std_errors,
                    conf_int: pred.conf_int,
                })
            }
            DrFinalModel::NonParam(_) => Err(SoError::UnsupportedOperation(
                "DrLearner::effect_interval requires DrFinalKind::Linear or DrFinalKind::Forest"
                    .to_owned(),
            )),
        }
    }

    /// Cross-fitted doubly-robust AIPW pseudo-outcomes $\hat{\Gamma}_i$.
    #[must_use]
    pub fn dr_scores(&self) -> &[f64] {
        &self.dr_scores
    }

    /// Cross-fitted clipped propensity scores $\hat{e}(Z_i)$.
    #[must_use]
    pub fn propensity_scores(&self) -> &[f64] {
        &self.propensity_scores
    }

    /// Doubly-robust Average Treatment Effect $\frac{1}{n} \sum_i \hat{\Gamma}_i$.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.ate
    }

    /// Analytical EIF standard error for [`Self::ate`].
    #[must_use]
    pub fn ate_se(&self) -> f64 {
        self.ate_se
    }
}

// ============================================================================
// 6. Meta-Learners: S-Learner, T-Learner, X-Learner, R-Learner
// ============================================================================

/// S-Learner meta-estimator: fits a single regression model $\hat{\mu}(X, T)$ and estimates
/// $\hat{\tau}(x) = \hat{\mu}(x, 1) - \hat{\mu}(x, 0)$.
pub struct SLearner {
    model: Box<dyn Predictor>,
    n_features: usize,
    ate: f64,
}

impl SLearner {
    /// Fit an S-Learner on `(y, t, x)` using `model_overall`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or learner failure.
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x: MatRef<'_, f64>,
        model_overall: &dyn RegressorFactory,
        seed: u64,
    ) -> SoResult<Self> {
        let (n, p) = validate_x_and_y("SLearner::fit", x, y)?;
        validate_vec_len("SLearner::fit t", t.len(), n)?;
        validate_finite_slice("SLearner::fit t", t)?;
        let xt = append_col(x, t);
        let model = model_overall.fit(xt.as_ref(), y, None, seed)?;
        let learner = Self {
            model,
            n_features: p,
            ate: 0.0,
        };
        let train_cates = learner.effect(x)?;
        Ok(Self {
            ate: mean_slice(&train_cates),
            ..learner
        })
    }

    /// Predict pointwise CATE $\hat{\mu}(x, 1) - \hat{\mu}(x, 0)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_test.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "SLearner::effect x_test columns".to_owned(),
                expected: self.n_features,
                actual: x_test.ncols(),
            });
        }
        validate_finite_mat("SLearner::effect x_test", x_test)?;
        let n = x_test.nrows();
        let ones = vec![1.0_f64; n];
        let zeros = vec![0.0_f64; n];
        let x1 = append_col(x_test, &ones);
        let x0 = append_col(x_test, &zeros);
        let y1 = self.model.predict(x1.as_ref())?;
        let y0 = self.model.predict(x0.as_ref())?;
        Ok(y1.into_iter().zip(y0).map(|(a, b)| a - b).collect())
    }

    /// Average predicted CATE across training covariates.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.ate
    }
}

/// T-Learner meta-estimator: fits separate arm outcome models $\hat{\mu}_0(X), \hat{\mu}_1(X)$
/// and estimates $\hat{\tau}(x) = \hat{\mu}_1(x) - \hat{\mu}_0(x)$.
pub struct TLearner {
    model_0: Box<dyn Predictor>,
    model_1: Box<dyn Predictor>,
    n_features: usize,
    ate: f64,
}

impl TLearner {
    /// Fit a T-Learner on binary treatment `t` ($0/1$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `t`, or learner failure.
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x: MatRef<'_, f64>,
        model_0: &dyn RegressorFactory,
        model_1: &dyn RegressorFactory,
        seed: u64,
    ) -> SoResult<Self> {
        let (n, p) = validate_x_and_y("TLearner::fit", x, y)?;
        validate_vec_len("TLearner::fit t", t.len(), n)?;
        validate_binary_slice("TLearner::fit t", t)?;

        let idx0: Vec<usize> = (0..n).filter(|&i| t[i] < 0.5).collect();
        let idx1: Vec<usize> = (0..n).filter(|&i| t[i] >= 0.5).collect();
        if idx0.len() < 2 || idx1.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "TLearner::fit treatment arms".to_owned(),
                required: 2,
                actual: idx0.len().min(idx1.len()),
            });
        }

        let rng = SoRng::seed(seed);
        let x0 = subset_mat(x, &idx0);
        let y0 = subset_slice(y, &idx0);
        let x1 = subset_mat(x, &idx1);
        let y1 = subset_slice(y, &idx1);
        let m0 = model_0.fit(x0.as_ref(), &y0, None, rng.split_stream(1).seed_value())?;
        let m1 = model_1.fit(x1.as_ref(), &y1, None, rng.split_stream(2).seed_value())?;

        let learner = Self {
            model_0: m0,
            model_1: m1,
            n_features: p,
            ate: 0.0,
        };
        let train_cates = learner.effect(x)?;
        Ok(Self {
            ate: mean_slice(&train_cates),
            ..learner
        })
    }

    /// Predict pointwise CATE $\hat{\mu}_1(x) - \hat{\mu}_0(x)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_test.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "TLearner::effect x_test columns".to_owned(),
                expected: self.n_features,
                actual: x_test.ncols(),
            });
        }
        validate_finite_mat("TLearner::effect x_test", x_test)?;
        let y1 = self.model_1.predict(x_test)?;
        let y0 = self.model_0.predict(x_test)?;
        Ok(y1.into_iter().zip(y0).map(|(a, b)| a - b).collect())
    }

    /// Average predicted CATE across training covariates.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.ate
    }
}

/// X-Learner meta-estimator (Künzel et al. 2019, *PNAS*):
/// propensity-weighted combination $\hat{\tau}(x) = \hat{g}(x)\hat{\tau}_0(x) + (1 - \hat{g}(x))\hat{\tau}_1(x)$
/// excelling under unbalanced treatment arms.
pub struct XLearner {
    cate_0: Box<dyn Predictor>,
    cate_1: Box<dyn Predictor>,
    propensity: Box<dyn ProbPredictor>,
    n_features: usize,
    ate: f64,
}

impl XLearner {
    /// Fit a Künzel et al. (2019) X-Learner on binary treatment `t` ($0/1$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `t`, or learner failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical Künzel et al. X-Learner signature taking 2 outcome models, 2 CATE models, and propensity classifier"
    )]
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x: MatRef<'_, f64>,
        model_0: &dyn RegressorFactory,
        model_1: &dyn RegressorFactory,
        cate_0: &dyn RegressorFactory,
        cate_1: &dyn RegressorFactory,
        propensity_model: &dyn ClassifierFactory,
        seed: u64,
    ) -> SoResult<Self> {
        let (n, p) = validate_x_and_y("XLearner::fit", x, y)?;
        validate_vec_len("XLearner::fit t", t.len(), n)?;
        validate_binary_slice("XLearner::fit t", t)?;

        let mut idx0 = Vec::with_capacity(n);
        let mut idx1 = Vec::with_capacity(n);
        for (i, &ti) in t.iter().enumerate() {
            if ti < 0.5 {
                idx0.push(i);
            } else {
                idx1.push(i);
            }
        }
        if idx0.len() < 2 || idx1.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "XLearner::fit treatment arms".to_owned(),
                required: 2,
                actual: idx0.len().min(idx1.len()),
            });
        }

        // Pre-split all 5 deterministic stream seeds upfront so `1T == 4T` determinism is exact.
        let rng = SoRng::seed(seed);
        let s1 = rng.split_stream(1).seed_value();
        let s2 = rng.split_stream(2).seed_value();
        let s3 = rng.split_stream(3).seed_value();
        let s4 = rng.split_stream(4).seed_value();
        let s5 = rng.split_stream(5).seed_value();

        // Execute Stage 3 (propensity) concurrently with the Stage 1 -> Stage 2 outcome/CATE DAG.
        let (cate_res, prop_res) = rayon::join(
            || -> SoResult<(Box<dyn Predictor>, Box<dyn Predictor>)> {
                let ((x0, y0), (x1, y1)) = rayon::join(
                    || (subset_mat(x, &idx0), subset_slice(y, &idx0)),
                    || (subset_mat(x, &idx1), subset_slice(y, &idx1)),
                );

                // Stage 1: arm outcome models in parallel.
                let (m0_res, m1_res) = rayon::join(
                    || model_0.fit(x0.as_ref(), &y0, None, s1),
                    || model_1.fit(x1.as_ref(), &y1, None, s2),
                );
                let m0 = m0_res?;
                let m1 = m1_res?;

                // Stage 2: imputed treatment effects D^1 = Y^1 - mu_0(X^1), D^0 = mu_1(X^0) - Y^0.
                let (tau1_res, tau0_res) = rayon::join(
                    || -> SoResult<Box<dyn Predictor>> {
                        let mu0_on_1 = m0.predict(x1.as_ref())?;
                        let d1: Vec<f64> = y1
                            .iter()
                            .zip(mu0_on_1.iter())
                            .map(|(&yi, &m)| yi - m)
                            .collect();
                        cate_1.fit(x1.as_ref(), &d1, None, s3)
                    },
                    || -> SoResult<Box<dyn Predictor>> {
                        let mu1_on_0 = m1.predict(x0.as_ref())?;
                        let d0: Vec<f64> = mu1_on_0
                            .iter()
                            .zip(y0.iter())
                            .map(|(&m, &yi)| m - yi)
                            .collect();
                        cate_0.fit(x0.as_ref(), &d0, None, s4)
                    },
                );
                let tau1 = tau1_res?;
                let tau0 = tau0_res?;
                Ok((tau0, tau1))
            },
            || propensity_model.fit(x, t, None, s5),
        );

        let (tau0, tau1) = cate_res?;
        let prop = prop_res?;

        let mut learner = Self {
            cate_0: tau0,
            cate_1: tau1,
            propensity: prop,
            n_features: p,
            ate: 0.0,
        };
        let train_cates = learner.effect_validated(x)?;
        learner.ate = so_linalg::accurate_mean(&train_cates)?;
        Ok(learner)
    }

    fn effect_validated(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let (mut t0, t1, g) = if x_test.nrows().saturating_mul(self.n_features) >= 4_096 {
            let ((t0_res, t1_res), g_res) = rayon::join(
                || {
                    rayon::join(
                        || self.cate_0.predict(x_test),
                        || self.cate_1.predict(x_test),
                    )
                },
                || self.propensity.predict_proba(x_test),
            );
            (t0_res?, t1_res?, g_res?)
        } else {
            let t0 = self.cate_0.predict(x_test)?;
            let t1 = self.cate_1.predict(x_test)?;
            let g = self.propensity.predict_proba(x_test)?;
            (t0, t1, g)
        };
        for ((v0, &v1), &gi) in t0.iter_mut().zip(t1.iter()).zip(g.iter()) {
            *v0 = gi * *v0 + (1.0 - gi) * v1;
        }
        Ok(t0)
    }

    /// Predict propensity-weighted CATE $\hat{g}(x)\hat{\tau}_0(x) + (1 - \hat{g}(x))\hat{\tau}_1(x)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x_test.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "XLearner::effect x_test columns".to_owned(),
                expected: self.n_features,
                actual: x_test.ncols(),
            });
        }
        validate_finite_mat("XLearner::effect x_test", x_test)?;
        self.effect_validated(x_test)
    }

    /// Average predicted CATE across training covariates.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.ate
    }
}

/// R-Learner meta-estimator (Nie & Wager 2021, *Biometrika*): cross-fitted Robinson
/// residualization + weighted R-loss final-stage CATE regression.
pub struct RLearner {
    inner: NonParamDml,
}

impl RLearner {
    /// Fit a Nie–Wager (2021) R-Learner on `(y, t, x)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or learner failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical Nie-Wager R-Learner signature taking y, t, x, 3 learners, n_folds, and seed"
    )]
    pub fn fit(
        y: &[f64],
        t: &[f64],
        x: MatRef<'_, f64>,
        model_y: &dyn RegressorFactory,
        model_t: &dyn RegressorFactory,
        model_tau: &dyn RegressorFactory,
        n_folds: usize,
        seed: u64,
    ) -> SoResult<Self> {
        let cfg = NonParamDmlConfig {
            n_folds,
            min_t_tilde_tol: 1e-4,
            seed,
        };
        let inner = NonParamDml::fit(y, t, x, None, model_y, model_t, model_tau, &cfg)?;
        Ok(Self { inner })
    }

    /// Predict heterogeneous CATE $\hat{\tau}(x)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_test: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.inner.effect(x_test)
    }

    /// Average predicted CATE across training covariates.
    #[must_use]
    pub fn ate(&self) -> f64 {
        self.inner.ate()
    }

    /// Cross-fitted outcome residuals $\tilde{Y}$.
    #[must_use]
    pub fn y_tilde(&self) -> &[f64] {
        self.inner.y_tilde()
    }

    /// Cross-fitted treatment residuals $\tilde{T}$.
    #[must_use]
    pub fn t_tilde(&self) -> &[f64] {
        self.inner.t_tilde()
    }
}

// ============================================================================
// 7. CATE Validation & Heterogeneity Tests: BLP, GATES, Uplift / Qini / RATE-AUTOC
// ============================================================================

/// Result of the Best Linear Projection (BLP) calibration & heterogeneity test
/// (Chernozhukov et al. 2018; R `grf::test_calibration`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlpTestResult {
    /// Mean treatment effect coefficient $\hat{\beta}_1$ (ATE calibration).
    pub ate_coef: f64,
    /// HC3 standard error for $\hat{\beta}_1$.
    pub ate_se: f64,
    /// Test statistic for $H_0: \beta_1 = 0$.
    pub ate_t_stat: f64,
    /// Two-sided $p$-value for $H_0: \beta_1 = 0$.
    pub ate_p_value: f64,
    /// `(1 - alpha)` confidence interval for $\beta_1$.
    pub ate_conf_int: ConfInt,
    /// Differential heterogeneity slope $\hat{\beta}_2$ (`1.0` = well-calibrated; `0.0` = no heterogeneity).
    pub het_coef: f64,
    /// HC3 standard error for $\hat{\beta}_2$.
    pub het_se: f64,
    /// Test statistic for $H_0: \beta_2 = 0$ (omnibus test of CATE heterogeneity).
    pub het_t_stat: f64,
    /// Two-sided $p$-value for $H_0: \beta_2 = 0$.
    pub het_p_value: f64,
    /// `(1 - alpha)` confidence interval for $\beta_2$.
    pub het_conf_int: ConfInt,
    /// Sample size $n$.
    pub n_obs: usize,
}

/// Best Linear Projection (BLP) calibration & heterogeneity test regressing
/// $\tilde{Y}_i = \beta_1 \tilde{T}_i + \beta_2 (\hat{\tau}_i - \bar{\tau}) \tilde{T}_i + \varepsilon_i$
/// with HC3 heteroskedasticity-robust standard errors.
///
/// # Errors
///
/// Returns [`SoError`] on mismatched lengths, non-finite inputs, or degenerate `t_tilde`/`cate_hat`.
pub fn blp_test(
    y_tilde: &[f64],
    t_tilde: &[f64],
    cate_hat: &[f64],
    alpha: f64,
) -> SoResult<BlpTestResult> {
    let n = y_tilde.len();
    if n < 4 {
        return Err(SoError::InsufficientObservations {
            context: "blp_test".to_owned(),
            required: 4,
            actual: n,
        });
    }
    validate_vec_len("blp_test t_tilde", t_tilde.len(), n)?;
    validate_vec_len("blp_test cate_hat", cate_hat.len(), n)?;
    validate_finite_slice("blp_test y_tilde", y_tilde)?;
    validate_finite_slice("blp_test t_tilde", t_tilde)?;
    validate_finite_slice("blp_test cate_hat", cate_hat)?;
    validate_alpha("blp_test", alpha)?;

    let tau_bar = mean_slice(cate_hat);
    let design = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            t_tilde[i]
        } else {
            (cate_hat[i] - tau_bar) * t_tilde[i]
        }
    });
    let ols = ols_with_vcov(design.as_ref(), y_tilde, VcovKind::HC3, None, alpha)?;

    Ok(BlpTestResult {
        ate_coef: ols.coef[0],
        ate_se: ols.std_errors[0],
        ate_t_stat: ols.t_stats[0],
        ate_p_value: ols.p_values[0],
        ate_conf_int: ols.conf_int[0],
        het_coef: ols.coef[1],
        het_se: ols.std_errors[1],
        het_t_stat: ols.t_stats[1],
        het_p_value: ols.p_values[1],
        het_conf_int: ols.conf_int[1],
        n_obs: n,
    })
}

/// Sorted Group Average Treatment Effects (GATES) test result (Chernozhukov et al. 2018).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GatesTestResult {
    /// Group-level average DR scores $\hat{\gamma}_1, \dots, \hat{\gamma}_K$ (sorted low to high `cate_hat`).
    pub group_ates: Vec<f64>,
    /// Analytical group standard errors.
    pub group_ses: Vec<f64>,
    /// Group `(1 - alpha)` confidence intervals.
    pub group_conf_ints: Vec<ConfInt>,
    /// Number of observations per quantile group.
    pub group_sizes: Vec<usize>,
    /// Top-group minus bottom-group contrast $\hat{\gamma}_K - \hat{\gamma}_1$.
    pub top_minus_bottom: f64,
    /// Standard error for $\hat{\gamma}_K - \hat{\gamma}_1$.
    pub top_minus_bottom_se: f64,
    /// Two-sided $p$-value for $H_0: \gamma_K = \gamma_1$.
    pub top_minus_bottom_p_value: f64,
    /// `(1 - alpha)` confidence interval for $\gamma_K - \gamma_1$.
    pub top_minus_bottom_conf_int: ConfInt,
    /// Omnibus chi-squared Wald statistic testing $H_0: \gamma_1 = \dots = \gamma_K$ ($\mathrm{df} = K - 1$).
    pub omnibus_wald_stat: f64,
    /// Omnibus heterogeneity test $p$-value.
    pub omnibus_p_value: f64,
}

/// Sorted Group Average Treatment Effects (GATES) across `n_groups` quantiles of `cate_hat`,
/// paired with top-vs-bottom contrast and omnibus $\chi^2_{K - 1}$ heterogeneity Wald test.
///
/// # Errors
///
/// Returns [`SoError`] on invalid `n_groups < 2`, insufficient observations per group, or non-finite inputs.
pub fn gates_test(
    dr_scores: &[f64],
    cate_hat: &[f64],
    n_groups: usize,
    alpha: f64,
) -> SoResult<GatesTestResult> {
    let n = dr_scores.len();
    validate_vec_len("gates_test cate_hat", cate_hat.len(), n)?;
    validate_finite_slice("gates_test dr_scores", dr_scores)?;
    validate_finite_slice("gates_test cate_hat", cate_hat)?;
    validate_alpha("gates_test", alpha)?;
    if n_groups < 2 {
        return Err(SoError::InvalidInput(format!(
            "gates_test requires n_groups >= 2, got {n_groups}"
        )));
    }
    if n < 2 * n_groups {
        return Err(SoError::InsufficientObservations {
            context: "gates_test (at least 2 obs per group)".to_owned(),
            required: 2 * n_groups,
            actual: n,
        });
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cate_hat[a].total_cmp(&cate_hat[b]).then_with(|| a.cmp(&b)));

    let base = n / n_groups;
    let rem = n % n_groups;
    let crit = normal_crit(alpha);

    let mut group_ates = Vec::with_capacity(n_groups);
    let mut group_ses = Vec::with_capacity(n_groups);
    let mut group_conf_ints = Vec::with_capacity(n_groups);
    let mut group_sizes = Vec::with_capacity(n_groups);

    let mut offset = 0usize;
    for g in 0..n_groups {
        let size = base + usize::from(g < rem);
        let slice = &order[offset..(offset + size)];
        offset += size;
        let sf = size as f64;
        let mean = slice.iter().map(|&i| dr_scores[i]).sum::<f64>() / sf;
        let var = slice
            .iter()
            .map(|&i| (dr_scores[i] - mean).powi(2))
            .sum::<f64>()
            / (sf * (sf - 1.0));
        let se = var.max(0.0).sqrt();
        let half = crit * se;
        group_ates.push(mean);
        group_ses.push(se);
        group_conf_ints.push(ConfInt::new(mean - half, mean + half, 1.0 - alpha)?);
        group_sizes.push(size);
    }

    let top_minus_bottom = group_ates[n_groups - 1] - group_ates[0];
    let top_minus_bottom_se = (group_ses[n_groups - 1].powi(2) + group_ses[0].powi(2)).sqrt();
    let tmb_z = if top_minus_bottom_se > 0.0 {
        top_minus_bottom / top_minus_bottom_se
    } else {
        0.0
    };
    let top_minus_bottom_p_value = normal_two_sided_p(tmb_z);
    let half_tmb = crit * top_minus_bottom_se;
    let top_minus_bottom_conf_int = ConfInt::new(
        top_minus_bottom - half_tmb,
        top_minus_bottom + half_tmb,
        1.0 - alpha,
    )?;

    // Inverse-variance weighted omnibus Wald test H0: gamma_1 = ... = gamma_K
    // with scale-relative variance floor so extreme outcome scales never distort weights.
    let overall_mean = mean_slice(dr_scores);
    let overall_dr_var = dr_scores
        .iter()
        .map(|&v| (v - overall_mean).powi(2))
        .sum::<f64>()
        / ((n - 1).max(1) as f64);
    let overall_dr_sd = overall_dr_var.max(0.0).sqrt();

    let (omnibus_wald_stat, omnibus_p_value) = if overall_dr_sd <= 0.0 || !overall_dr_sd.is_finite()
    {
        (0.0, 1.0)
    } else {
        let var_floor = (1e-12 * overall_dr_sd).powi(2);
        let mut w_sum = 0.0_f64;
        let mut wg_sum = 0.0_f64;
        for (&g_ate, &g_se) in group_ates.iter().zip(group_ses.iter()) {
            let w = 1.0 / (g_se * g_se).max(var_floor);
            w_sum += w;
            wg_sum += w * g_ate;
        }
        let grand = wg_sum / w_sum;
        let mut wald = 0.0_f64;
        for (&g_ate, &g_se) in group_ates.iter().zip(group_ses.iter()) {
            let w = 1.0 / (g_se * g_se).max(var_floor);
            wald += w * (g_ate - grand).powi(2);
        }
        let pval = chi2_sf(wald, (n_groups - 1) as f64)?;
        (wald, pval)
    };

    Ok(GatesTestResult {
        group_ates,
        group_ses,
        group_conf_ints,
        group_sizes,
        top_minus_bottom,
        top_minus_bottom_se,
        top_minus_bottom_p_value,
        top_minus_bottom_conf_int,
        omnibus_wald_stat,
        omnibus_p_value,
    })
}

/// Uplift curve, Qini AUC, and Yadlowsky et al. (2024) RATE / AUTOC evaluation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpliftRateResult {
    /// Area Under the Targeting Operator Characteristic (AUTOC / RATE).
    pub autoc: f64,
    /// Analytical influence-function standard error for AUTOC.
    pub autoc_se: f64,
    /// Asymptotic $z$-statistic for $H_0: \mathrm{AUTOC} = 0$.
    pub autoc_z_stat: f64,
    /// Two-sided $p$-value for $H_0: \mathrm{AUTOC} = 0$.
    pub autoc_p_value: f64,
    /// `(1 - alpha)` confidence interval for AUTOC.
    pub autoc_conf_int: ConfInt,
    /// Qini coefficient (area between cumulative uplift curve and random-targeting diagonal).
    pub qini_auc: f64,
    /// Area under the cumulative uplift curve $\int_0^1 U(q)\,dq$.
    pub uplift_auc: f64,
    /// Treated-fraction grid $q_k = k / n \in (0, 1]$ (ascending).
    pub fractions: Vec<f64>,
    /// Cumulative uplift $U(q_k) = \frac{1}{n} \sum_{j=1}^k \hat{\Gamma}_{(j)}$.
    pub uplift_curve: Vec<f64>,
    /// Qini excess gain $Q(q_k) = U(q_k) - q_k \bar{\Gamma}$.
    pub qini_curve: Vec<f64>,
    /// Targeting Operator Characteristic $\mathrm{TOC}(q_k) = \frac{1}{k}\sum_{j=1}^k \hat{\Gamma}_{(j)} - \bar{\Gamma}$.
    pub toc_curve: Vec<f64>,
}

/// Compute the exact Uplift curve, Qini AUC, and Yadlowsky et al. (2024) RATE / AUTOC
/// with analytical harmonic-rank influence-function standard error.
///
/// # Errors
///
/// Returns [`SoError`] on mismatched lengths, fewer than 2 observations, or non-finite inputs.
pub fn uplift_qini_autoc(
    dr_scores: &[f64],
    cate_hat: &[f64],
    alpha: f64,
) -> SoResult<UpliftRateResult> {
    let n = dr_scores.len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "uplift_qini_autoc".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_vec_len("uplift_qini_autoc cate_hat", cate_hat.len(), n)?;
    validate_finite_slice("uplift_qini_autoc dr_scores", dr_scores)?;
    validate_finite_slice("uplift_qini_autoc cate_hat", cate_hat)?;
    validate_alpha("uplift_qini_autoc", alpha)?;

    // Sort observations descending by priority score `cate_hat`.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cate_hat[b].total_cmp(&cate_hat[a]).then_with(|| a.cmp(&b)));

    let nf = n as f64;
    let gamma_bar = mean_slice(dr_scores);

    let mut fractions = Vec::with_capacity(n);
    let mut uplift_curve = Vec::with_capacity(n);
    let mut qini_curve = Vec::with_capacity(n);
    let mut toc_curve = Vec::with_capacity(n);

    let mut cum_gamma = 0.0_f64;
    for (rank0, &idx) in order.iter().enumerate() {
        let k = (rank0 + 1) as f64;
        let q = k / nf;
        cum_gamma += dr_scores[idx];
        let u_q = cum_gamma / nf;
        let qini_q = u_q - q * gamma_bar;
        let toc_q = cum_gamma / k - gamma_bar;
        fractions.push(q);
        uplift_curve.push(u_q);
        qini_curve.push(qini_q);
        toc_curve.push(toc_q);
    }

    // Trapezoidal integrals starting from (q=0, U=0, Q=0).
    let mut uplift_auc = 0.0_f64;
    let mut qini_auc = 0.0_f64;
    let dq = 1.0 / nf;
    let mut prev_u = 0.0_f64;
    let mut prev_q = 0.0_f64;
    for (&u_val, &q_val) in uplift_curve.iter().zip(qini_curve.iter()) {
        uplift_auc += 0.5 * (prev_u + u_val) * dq;
        qini_auc += 0.5 * (prev_q + q_val) * dq;
        prev_u = u_val;
        prev_q = q_val;
    }

    // Exact harmonic tail weights w_j = sum_{k=j}^n (1 / k) so AUTOC = (1/n) sum_j (w_j - 1)(Gamma_(j) - bar_Gamma).
    let mut harm_tail = vec![0.0_f64; n];
    let mut suffix = 0.0_f64;
    for (j, slot) in harm_tail.iter_mut().enumerate().rev() {
        suffix += 1.0 / ((j + 1) as f64);
        *slot = suffix;
    }
    let autoc = toc_curve.iter().sum::<f64>() / nf;
    let var_autoc = order
        .iter()
        .zip(harm_tail.iter())
        .map(|(&idx, &wj)| {
            let psi_j = (wj - 1.0) * (dr_scores[idx] - gamma_bar) - autoc;
            psi_j * psi_j
        })
        .sum::<f64>()
        / (nf * (nf - 1.0));
    let autoc_se = var_autoc.max(0.0).sqrt();
    let autoc_z_stat = if autoc_se > 0.0 {
        autoc / autoc_se
    } else {
        0.0
    };
    let autoc_p_value = normal_two_sided_p(autoc_z_stat);
    let half = normal_crit(alpha) * autoc_se;
    let autoc_conf_int = ConfInt::new(autoc - half, autoc + half, 1.0 - alpha)?;

    Ok(UpliftRateResult {
        autoc,
        autoc_se,
        autoc_z_stat,
        autoc_p_value,
        autoc_conf_int,
        qini_auc,
        uplift_auc,
        fractions,
        uplift_curve,
        qini_curve,
        toc_curve,
    })
}

// ============================================================================
// 8. Globally Optimal Doubly-Robust Policy Tree (Athey & Wager 2021)
// ============================================================================

/// Node of a globally optimal binary-action [`PolicyTree`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PolicyNode {
    /// Terminal policy leaf assigning action `0` (control) or `1` (treat).
    Leaf {
        /// Optimal treatment action (`0` or `1`).
        action: u8,
        /// Number of training observations falling in this leaf.
        n_samples: usize,
        /// Total DR reward $\sum_{i \in L} \hat{\Gamma}_i$ in this leaf.
        sum_gamma: f64,
    },
    /// Internal decision node routing `x[feature] <= threshold` left and `>` right.
    Split {
        /// Splitting feature column index.
        feature: usize,
        /// Split threshold.
        threshold: f64,
        /// Left child (`x[feature] <= threshold`).
        left: Box<PolicyNode>,
        /// Right child (`x[feature] > threshold`).
        right: Box<PolicyNode>,
    },
}

impl PolicyNode {
    fn predict_row(&self, x: MatRef<'_, f64>, row: usize) -> u8 {
        match self {
            Self::Leaf { action, .. } => *action,
            Self::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                if x[(row, *feature)] <= *threshold {
                    left.predict_row(x, row)
                } else {
                    right.predict_row(x, row)
                }
            }
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::Leaf { .. } => 0,
            Self::Split { left, right, .. } => 1 + left.depth().max(right.depth()),
        }
    }
}

/// Out-of-sample (or in-sample) Doubly-Robust policy evaluation diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PolicyEvaluation {
    /// Estimated DR policy value $\hat{V}(\pi) = \frac{1}{m}\sum_i \pi(X_i)\hat{\Gamma}_i$.
    pub policy_value: f64,
    /// Analytical influence-function standard error for $\hat{V}(\pi)$.
    pub std_error: f64,
    /// `(1 - alpha)` normal confidence interval for $\hat{V}(\pi)$.
    pub conf_int: ConfInt,
    /// Fraction of evaluated units assigned to treatment ($\pi(X_i) = 1$).
    pub treat_fraction: f64,
    /// Value of the always-treat baseline ($\bar{\Gamma}$).
    pub always_treat_value: f64,
    /// Value of the never-treat baseline (`0.0`).
    pub never_treat_value: f64,
    /// Policy gain over always-treat ($\hat{V}(\pi) - \bar{\Gamma}$).
    pub gain_over_always_treat: f64,
    /// Paired EIF standard error for gain over always-treat.
    pub gain_over_always_treat_se: f64,
    /// Two-sided $p$-value testing $\hat{V}(\pi) = \bar{\Gamma}$.
    pub gain_over_always_treat_p_value: f64,
    /// Two-sided $p$-value testing $\hat{V}(\pi) = 0$ (gain over never-treat).
    pub gain_over_never_treat_p_value: f64,
}

/// Pre-binned feature representation enabling $O(|I| + B)$ exact depth-1/2/3 PolicyTree DP.
struct BinnedPolicyFeatures {
    /// Column-major bin index per observation (`bins[feat][obs] in 0..n_bins[feat]`).
    bins: Vec<Vec<u16>>,
    /// Candidate split thresholds per feature (length `n_bins[feat] - 1`).
    thresholds: Vec<Vec<f64>>,
    ncols: usize,
}

impl BinnedPolicyFeatures {
    fn build(x: MatRef<'_, f64>, max_thresholds: usize) -> Self {
        let n = x.nrows();
        let p = x.ncols();
        let mut bins = Vec::with_capacity(p);
        let mut thresholds = Vec::with_capacity(p);

        for j in 0..p {
            let mut vals: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
            vals.sort_by(f64::total_cmp);
            let mut unique = Vec::with_capacity(n);
            for v in vals {
                if unique.last().is_none_or(|&prev| v > prev) {
                    unique.push(v);
                }
            }

            let feat_thresh: Vec<f64> = if unique.len() <= 1 {
                Vec::new()
            } else if unique.len() - 1 <= max_thresholds {
                unique.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect()
            } else {
                let mut ts = Vec::with_capacity(max_thresholds);
                let u_len = unique.len();
                for k in 1..=max_thresholds {
                    let pos = ((k * (u_len - 1)) / (max_thresholds + 1)).min(u_len - 2);
                    let mid = 0.5 * (unique[pos] + unique[pos + 1]);
                    if ts.last().is_none_or(|&prev| mid > prev) {
                        ts.push(mid);
                    }
                }
                ts
            };

            let mut col_bins = Vec::with_capacity(n);
            for i in 0..n {
                let v = x[(i, j)];
                let bin = feat_thresh.partition_point(|&t| v > t) as u16;
                col_bins.push(bin);
            }
            bins.push(col_bins);
            thresholds.push(feat_thresh);
        }

        Self {
            bins,
            thresholds,
            ncols: p,
        }
    }
}

struct ExactTreeSolution {
    node: PolicyNode,
    reward: f64,
}

fn solve_policy_depth_0(indices: &[usize], gamma: &[f64]) -> ExactTreeSolution {
    let sum_gamma: f64 = indices.iter().map(|&i| gamma[i]).sum();
    let (action, reward) = if sum_gamma > 0.0 {
        (1u8, sum_gamma)
    } else {
        (0u8, 0.0)
    };
    ExactTreeSolution {
        node: PolicyNode::Leaf {
            action,
            n_samples: indices.len(),
            sum_gamma,
        },
        reward,
    }
}

fn solve_policy_depth_1(
    indices: &[usize],
    feats: &BinnedPolicyFeatures,
    gamma: &[f64],
    min_leaf: usize,
) -> ExactTreeSolution {
    let mut best = solve_policy_depth_0(indices, gamma);
    let n_node = indices.len();
    if n_node < 2 * min_leaf {
        return best;
    }

    let s_tot: f64 = indices.iter().map(|&i| gamma[i]).sum();
    let mut best_split: Option<(usize, f64, usize, f64, usize, f64)> = None;

    for feat in 0..feats.ncols {
        let thresh = &feats.thresholds[feat];
        if thresh.is_empty() {
            continue;
        }
        let n_bins = thresh.len() + 1;
        let mut cnt = vec![0usize; n_bins];
        let mut sum_g = vec![0.0_f64; n_bins];
        let col_bins = &feats.bins[feat];
        for &obs in indices {
            let b = col_bins[obs] as usize;
            cnt[b] += 1;
            sum_g[b] += gamma[obs];
        }

        let mut n_l = 0usize;
        let mut s_l = 0.0_f64;
        for (b, &t_val) in thresh.iter().enumerate() {
            n_l += cnt[b];
            s_l += sum_g[b];
            let n_r = n_node - n_l;
            if n_l < min_leaf || n_r < min_leaf {
                continue;
            }
            let s_r = s_tot - s_l;
            let reward = s_l.max(0.0) + s_r.max(0.0);
            if reward > best.reward + 1e-12 {
                best.reward = reward;
                best_split = Some((feat, t_val, n_l, s_l, n_r, s_r));
            }
        }
    }

    if let Some((feat, threshold, n_l, s_l, n_r, s_r)) = best_split {
        let left = PolicyNode::Leaf {
            action: u8::from(s_l > 0.0),
            n_samples: n_l,
            sum_gamma: s_l,
        };
        let right = PolicyNode::Leaf {
            action: u8::from(s_r > 0.0),
            n_samples: n_r,
            sum_gamma: s_r,
        };
        best.node = PolicyNode::Split {
            feature: feat,
            threshold,
            left: Box::new(left),
            right: Box::new(right),
        };
    }
    best
}

fn upper_bound_reward(indices: &[usize], gamma: &[f64]) -> f64 {
    indices.iter().map(|&i| gamma[i].max(0.0)).sum()
}

fn solve_policy_exact(
    indices: &[usize],
    depth: usize,
    feats: &BinnedPolicyFeatures,
    gamma: &[f64],
    min_leaf: usize,
    parallel_root: bool,
) -> ExactTreeSolution {
    if depth == 0 || indices.len() < 2 * min_leaf {
        return solve_policy_depth_0(indices, gamma);
    }
    if depth == 1 {
        return solve_policy_depth_1(indices, feats, gamma, min_leaf);
    }

    let base_best = solve_policy_depth_1(indices, feats, gamma, min_leaf);
    let node_ub = upper_bound_reward(indices, gamma);
    if node_ub <= base_best.reward + 1e-12 {
        return base_best;
    }

    let eval_feature = |feat: usize, floor_reward: f64| -> Option<ExactTreeSolution> {
        let thresh = &feats.thresholds[feat];
        if thresh.is_empty() {
            return None;
        }
        let col_bins = &feats.bins[feat];
        let n_bins = thresh.len() + 1;
        let mut cnt = vec![0usize; n_bins];
        for &obs in indices {
            cnt[col_bins[obs] as usize] += 1;
        }

        let mut local_best: Option<ExactTreeSolution> = None;
        let mut cur_best_reward = floor_reward;
        let mut n_l = 0usize;
        let mut left_idx = Vec::with_capacity(indices.len());
        let mut right_idx = Vec::with_capacity(indices.len());

        for (b, &threshold) in thresh.iter().enumerate() {
            if cnt[b] == 0 {
                continue;
            }
            n_l += cnt[b];
            let n_r = indices.len() - n_l;
            if n_l < min_leaf || n_r < min_leaf {
                continue;
            }
            left_idx.clear();
            right_idx.clear();
            let b_u16 = b as u16;
            for &obs in indices {
                if col_bins[obs] <= b_u16 {
                    left_idx.push(obs);
                } else {
                    right_idx.push(obs);
                }
            }

            let left_depth = if left_idx.len() < 2 * min_leaf {
                0
            } else {
                depth - 1
            };
            let right_depth = if right_idx.len() < 2 * min_leaf {
                0
            } else {
                depth - 1
            };

            // Solve the smaller child first to maximize admissible upper-bound pruning on the larger child.
            let (left_sol, right_sol) = if left_idx.len() <= right_idx.len() {
                let l_sol =
                    solve_policy_exact(&left_idx, left_depth, feats, gamma, min_leaf, false);
                let r_ub = upper_bound_reward(&right_idx, gamma);
                if l_sol.reward + r_ub <= cur_best_reward + 1e-12 {
                    continue;
                }
                let r_sol =
                    solve_policy_exact(&right_idx, right_depth, feats, gamma, min_leaf, false);
                (l_sol, r_sol)
            } else {
                let r_sol =
                    solve_policy_exact(&right_idx, right_depth, feats, gamma, min_leaf, false);
                let l_ub = upper_bound_reward(&left_idx, gamma);
                if r_sol.reward + l_ub <= cur_best_reward + 1e-12 {
                    continue;
                }
                let l_sol =
                    solve_policy_exact(&left_idx, left_depth, feats, gamma, min_leaf, false);
                (l_sol, r_sol)
            };
            let total_reward = left_sol.reward + right_sol.reward;
            if total_reward > cur_best_reward + 1e-12 {
                cur_best_reward = total_reward;
                local_best = Some(ExactTreeSolution {
                    node: PolicyNode::Split {
                        feature: feat,
                        threshold,
                        left: Box::new(left_sol.node),
                        right: Box::new(right_sol.node),
                    },
                    reward: total_reward,
                });
            }
        }
        local_best
    };

    if parallel_root && feats.ncols > 1 {
        let candidates: Vec<Option<ExactTreeSolution>> = (0..feats.ncols)
            .into_par_iter()
            .map(|feat| eval_feature(feat, base_best.reward))
            .collect();
        let mut best = base_best;
        for cand in candidates.into_iter().flatten() {
            if cand.reward > best.reward + 1e-12 {
                best = cand;
            }
        }
        best
    } else {
        let mut best = base_best;
        for feat in 0..feats.ncols {
            if let Some(cand) = eval_feature(feat, best.reward)
                && cand.reward > best.reward + 1e-12
            {
                best = cand;
            }
        }
        best
    }
}

/// Globally optimal shallow Doubly-Robust Policy Tree (Athey & Wager 2021, *Econometrica*)
/// maximizing $\frac{1}{n}\sum_{i=1}^n \pi(X_i) \cdot \hat{\Gamma}_i$ over exact depth-0/1/2/3 trees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyTree {
    root: PolicyNode,
    n_features: usize,
    in_sample_value: f64,
    always_treat_value: f64,
    max_depth: usize,
    min_leaf_size: usize,
}

impl PolicyTree {
    /// Fit a globally optimal Doubly-Robust Policy Tree up to `max_depth` (`0..=3`) using
    /// a uniform exact/quantile threshold grid resolution (`24` candidate splits per feature)
    /// across all depths so optimal in-sample value is strictly monotonic in `max_depth`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, `max_depth > 3`, or `min_leaf_size == 0`.
    pub fn fit(
        x: MatRef<'_, f64>,
        dr_scores: &[f64],
        max_depth: usize,
        min_leaf_size: usize,
    ) -> SoResult<Self> {
        Self::fit_with_max_thresholds(x, dr_scores, max_depth, min_leaf_size, 24)
    }

    /// Fit a globally optimal Doubly-Robust Policy Tree with explicit candidate threshold
    /// resolution `max_thresholds` per feature.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, `max_depth > 3`, `min_leaf_size == 0`, or
    /// `max_thresholds == 0`.
    pub fn fit_with_max_thresholds(
        x: MatRef<'_, f64>,
        dr_scores: &[f64],
        max_depth: usize,
        min_leaf_size: usize,
        max_thresholds: usize,
    ) -> SoResult<Self> {
        let (n, p) = validate_x_and_y("PolicyTree::fit", x, dr_scores)?;
        if max_depth > 3 {
            return Err(SoError::InvalidInput(format!(
                "PolicyTree supports exact global optimization for max_depth in 0..=3, got {max_depth}"
            )));
        }
        if min_leaf_size == 0 {
            return Err(SoError::InvalidInput(
                "PolicyTree::fit requires min_leaf_size >= 1".to_owned(),
            ));
        }
        if max_thresholds == 0 {
            return Err(SoError::InvalidInput(
                "PolicyTree::fit requires max_thresholds >= 1".to_owned(),
            ));
        }

        let feats = BinnedPolicyFeatures::build(x, max_thresholds);
        let all_rows: Vec<usize> = (0..n).collect();
        let sol = solve_policy_exact(&all_rows, max_depth, &feats, dr_scores, min_leaf_size, true);
        let nf = n as f64;
        let always_treat_value = mean_slice(dr_scores);

        Ok(Self {
            root: sol.node,
            n_features: p,
            in_sample_value: sol.reward / nf,
            always_treat_value,
            max_depth,
            min_leaf_size,
        })
    }

    /// Predict optimal binary action (`0` = do not treat, `1` = treat) for every row of `x_new`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_action(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<u8>> {
        if x_new.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "PolicyTree::predict_action x_new columns".to_owned(),
                expected: self.n_features,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("PolicyTree::predict_action x_new", x_new)?;
        Ok((0..x_new.nrows())
            .map(|r| self.root.predict_row(x_new, r))
            .collect())
    }

    /// Evaluate the learned policy on `(x_eval, dr_scores_eval)` returning the Doubly-Robust
    /// policy value, EIF standard error, `(1 - alpha)` CI, and paired comparisons against
    /// always-treat and never-treat baselines.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, fewer than 2 observations, invalid `alpha`,
    /// or non-finite inputs.
    pub fn evaluate_policy(
        &self,
        x_eval: MatRef<'_, f64>,
        dr_scores_eval: &[f64],
        alpha: f64,
    ) -> SoResult<PolicyEvaluation> {
        let (m, _) = validate_x_and_y("PolicyTree::evaluate_policy", x_eval, dr_scores_eval)?;
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "PolicyTree::evaluate_policy".to_owned(),
                required: 2,
                actual: m,
            });
        }
        validate_alpha("PolicyTree::evaluate_policy", alpha)?;

        let actions = self.predict_action(x_eval)?;
        let mf = m as f64;
        let rewards: Vec<f64> = actions
            .iter()
            .zip(dr_scores_eval.iter())
            .map(|(&a, &g)| f64::from(a) * g)
            .collect();
        let policy_value = mean_slice(&rewards);
        let var = rewards
            .iter()
            .map(|&r| (r - policy_value).powi(2))
            .sum::<f64>()
            / (mf * (mf - 1.0));
        let std_error = var.max(0.0).sqrt();
        let crit = normal_crit(alpha);
        let half = crit * std_error;
        let conf_int = ConfInt::new(policy_value - half, policy_value + half, 1.0 - alpha)?;

        let treat_fraction = actions.iter().filter(|&&a| a == 1).count() as f64 / mf;
        let always_treat_value = mean_slice(dr_scores_eval);
        let gain_over_always_treat = policy_value - always_treat_value;
        let diff_var = actions
            .iter()
            .zip(dr_scores_eval.iter())
            .map(|(&a, &g)| {
                let d_i = (f64::from(a) - 1.0) * g;
                (d_i - gain_over_always_treat).powi(2)
            })
            .sum::<f64>()
            / (mf * (mf - 1.0));
        let gain_over_always_treat_se = diff_var.max(0.0).sqrt();
        let z_always = if gain_over_always_treat_se > 0.0 {
            gain_over_always_treat / gain_over_always_treat_se
        } else {
            0.0
        };
        let z_never = if std_error > 0.0 {
            policy_value / std_error
        } else {
            0.0
        };

        Ok(PolicyEvaluation {
            policy_value,
            std_error,
            conf_int,
            treat_fraction,
            always_treat_value,
            never_treat_value: 0.0,
            gain_over_always_treat,
            gain_over_always_treat_se,
            gain_over_always_treat_p_value: normal_two_sided_p(z_always),
            gain_over_never_treat_p_value: normal_two_sided_p(z_never),
        })
    }

    /// In-sample optimal DR policy value achieved during fitting.
    #[must_use]
    pub fn in_sample_value(&self) -> f64 {
        self.in_sample_value
    }

    /// In-sample always-treat baseline value ($\bar{\Gamma}$).
    #[must_use]
    pub fn always_treat_value(&self) -> f64 {
        self.always_treat_value
    }

    /// Realized tree depth ($\le \text{max\_depth}$).
    #[must_use]
    pub fn depth(&self) -> usize {
        self.root.depth()
    }

    /// Configured maximum tree depth.
    #[must_use]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Configured minimum leaf sample size.
    #[must_use]
    pub fn min_leaf_size(&self) -> usize {
        self.min_leaf_size
    }

    /// Root decision node of the fitted policy tree.
    #[must_use]
    pub fn root(&self) -> &PolicyNode {
        &self.root
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_learners::{
        ForestConfig, PenalizedLogitLearner, RandomForestRegressorFactory, RidgeLearner,
    };
    use so_linalg::{mat_ref_row_major, mat_to_row_major};

    fn assert_close(got: f64, exp: f64, tol: f64, label: &str) {
        let diff = (got - exp).abs();
        let scale = exp.abs().max(1.0);
        assert!(
            diff <= tol * scale,
            "{label}: got={got:.16e}, exp={exp:.16e}, diff={diff:.3e} (tol={:.3e})",
            tol * scale
        );
    }

    #[test]
    fn subset_mat_tiled_matches_naive_across_layouts_and_tile_boundaries() -> SoResult<()> {
        let mut rng = SoRng::seed(202630);
        let n = 195usize;
        for &p in &[1usize, 15, 16, 17, 20, 33] {
            let x_col = Mat::from_fn(n, p, |_, _| rng.standard_normal());
            let x_row_buf = mat_to_row_major(x_col.as_ref());
            let x_row = mat_ref_row_major(&x_row_buf, n, p)?;
            let x_sub_col = x_col
                .as_ref()
                .subrows(5, n - 10)
                .map_err(so_linalg::map_error)?;
            let x_sub_row = x_row.subrows(5, n - 10).map_err(so_linalg::map_error)?;

            let row_sets: [Vec<usize>; 4] = [
                Vec::new(),
                vec![0, 63, 64, 65, 127, 128, 129, 170],
                (0..150).rev().step_by(2).collect(),
                vec![7, 7, 13, 0, 184, 64, 64, 1],
            ];
            for rows in &row_sets {
                for &view in &[x_sub_col, x_sub_row] {
                    let got = subset_mat(view, rows);
                    assert_eq!(got.nrows(), rows.len());
                    assert_eq!(got.ncols(), p);
                    for (i, &r) in rows.iter().enumerate() {
                        for j in 0..p {
                            assert_eq!(got[(i, j)], view[(r, j)]);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Independent textbook Künzel et al. (2019) X-Learner reference (naive row gather,
    /// sequential stages, zero shared DAG or tiled helpers).
    fn independent_x_learner_reference(
        y: &[f64],
        t: &[f64],
        x: MatRef<'_, f64>,
        x_test: MatRef<'_, f64>,
        ridge: &RidgeLearner,
        logit: &PenalizedLogitLearner,
        seed: u64,
    ) -> SoResult<(Vec<f64>, f64)> {
        let n = x.nrows();
        let p = x.ncols();
        let idx0: Vec<usize> = (0..n).filter(|&i| t[i] < 0.5).collect();
        let idx1: Vec<usize> = (0..n).filter(|&i| t[i] >= 0.5).collect();
        let x0 = Mat::from_fn(idx0.len(), p, |i, j| x[(idx0[i], j)]);
        let y0: Vec<f64> = idx0.iter().map(|&i| y[i]).collect();
        let x1 = Mat::from_fn(idx1.len(), p, |i, j| x[(idx1[i], j)]);
        let y1: Vec<f64> = idx1.iter().map(|&i| y[i]).collect();

        let rng = SoRng::seed(seed);
        let m0 = RegressorFactory::fit(
            ridge,
            x0.as_ref(),
            &y0,
            None,
            rng.split_stream(1).seed_value(),
        )?;
        let m1 = RegressorFactory::fit(
            ridge,
            x1.as_ref(),
            &y1,
            None,
            rng.split_stream(2).seed_value(),
        )?;

        let mu0_on_1 = m0.predict(x1.as_ref())?;
        let d1: Vec<f64> = y1
            .iter()
            .zip(mu0_on_1.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let mu1_on_0 = m1.predict(x0.as_ref())?;
        let d0: Vec<f64> = mu1_on_0
            .iter()
            .zip(y0.iter())
            .map(|(&a, &b)| a - b)
            .collect();

        let tau1 = RegressorFactory::fit(
            ridge,
            x1.as_ref(),
            &d1,
            None,
            rng.split_stream(3).seed_value(),
        )?;
        let tau0 = RegressorFactory::fit(
            ridge,
            x0.as_ref(),
            &d0,
            None,
            rng.split_stream(4).seed_value(),
        )?;
        let prop = ClassifierFactory::fit(logit, x, t, None, rng.split_stream(5).seed_value())?;

        let t0_tr = tau0.predict(x)?;
        let t1_tr = tau1.predict(x)?;
        let g_tr = prop.predict_proba(x)?;
        let tr_cates: Vec<f64> = (0..n)
            .map(|i| g_tr[i] * t0_tr[i] + (1.0 - g_tr[i]) * t1_tr[i])
            .collect();
        let ate = so_linalg::accurate_mean(&tr_cates)?;

        let t0_te = tau0.predict(x_test)?;
        let t1_te = tau1.predict(x_test)?;
        let g_te = prop.predict_proba(x_test)?;
        let eff: Vec<f64> = (0..x_test.nrows())
            .map(|i| g_te[i] * t0_te[i] + (1.0 - g_te[i]) * t1_te[i])
            .collect();
        Ok((eff, ate))
    }

    #[test]
    fn x_learner_matches_independent_reference_layouts_and_1t_4t_determinism() -> SoResult<()> {
        let mut rng = SoRng::seed(202631);
        let n = 420usize;
        let p = 12usize;
        let x_col = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let x_row_buf = mat_to_row_major(x_col.as_ref());
        let x_row = mat_ref_row_major(&x_row_buf, n, p)?;
        let x_te_col = Mat::from_fn(400, p, |_, _| rng.standard_normal());
        let x_te_row_buf = mat_to_row_major(x_te_col.as_ref());
        let x_te_row = mat_ref_row_major(&x_te_row_buf, 400, p)?;

        let mut t = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let e = crate::utils::sigmoid(0.5 * x_col[(i, 0)] - 0.4 * x_col[(i, 1)]);
            let ti = if rng.next_f64() < e { 1.0 } else { 0.0 };
            let mu0 = 1.0 + 0.7 * x_col[(i, 0)] - 0.5 * x_col[(i, 2)];
            let tau = 2.0 + 1.2 * x_col[(i, 0)] - 0.8 * x_col[(i, 1)];
            t.push(ti);
            y.push(mu0 + ti * tau + 0.25 * rng.standard_normal());
        }

        let ridge = RidgeLearner {
            lambda: Some(1.0),
            fit_intercept: true,
            ..RidgeLearner::default()
        };
        let logit = PenalizedLogitLearner {
            lambda: Some(1.0 / (n as f64)),
            alpha: 0.0,
            fit_intercept: true,
            tol: 1e-10,
            ..PenalizedLogitLearner::default()
        };

        let (ref_eff, ref_ate) = independent_x_learner_reference(
            &y,
            &t,
            x_col.as_ref(),
            x_te_col.as_ref(),
            &ridge,
            &logit,
            77,
        )?;
        let fit_col = XLearner::fit(
            &y,
            &t,
            x_col.as_ref(),
            &ridge,
            &ridge,
            &ridge,
            &ridge,
            &logit,
            77,
        )?;
        let fit_row = XLearner::fit(&y, &t, x_row, &ridge, &ridge, &ridge, &ridge, &logit, 77)?;
        let eff_col = fit_col.effect(x_te_col.as_ref())?;
        let eff_row = fit_row.effect(x_te_row)?;

        assert_close(fit_col.ate(), ref_ate, 1e-13, "x_learner ate vs ref");
        assert_close(fit_col.ate(), fit_row.ate(), 1e-14, "x_learner C vs F ate");
        for (i, ((&ec, &er), &rf)) in eff_col
            .iter()
            .zip(eff_row.iter())
            .zip(ref_eff.iter())
            .enumerate()
        {
            assert_close(ec, rf, 1e-13, &format!("eff[{i}] vs ref"));
            assert_close(ec, er, 1e-14, &format!("eff[{i}] C vs F"));
        }

        // Strict `1T == 4T` determinism with stochastic RandomForest + PenalizedLogit learners.
        let rf = RandomForestRegressorFactory::new(ForestConfig {
            n_trees: 16,
            max_depth: 5,
            min_samples_leaf: 4,
            seed: 101,
            ..ForestConfig::default()
        });
        let run_in_pool = |threads: usize| -> SoResult<(Vec<f64>, f64)> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| SoError::InvalidInput(format!("thread pool error: {e}")))?;
            pool.install(|| {
                let fitted = XLearner::fit(&y, &t, x_row, &rf, &rf, &ridge, &ridge, &logit, 2026)?;
                let eff = fitted.effect(x_te_row)?;
                Ok((eff, fitted.ate()))
            })
        };
        let (eff_1t, ate_1t) = run_in_pool(1)?;
        let (eff_4t, ate_4t) = run_in_pool(4)?;
        assert_close(ate_1t, ate_4t, 1e-14, "1T vs 4T ate");
        for (i, (&a, &b)) in eff_1t.iter().zip(eff_4t.iter()).enumerate() {
            assert_close(a, b, 1e-14, &format!("1T vs 4T eff[{i}]"));
        }
        Ok(())
    }

    #[test]
    fn x_learner_adversarial_unbalanced_shift_scales_and_nonbinary_rejection() -> SoResult<()> {
        let mut rng = SoRng::seed(202632);
        let n = 220usize;
        let p = 5usize;
        let x_base = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        // Unbalanced 95% control / 5% treated arms (11 treated out of 220).
        let mut t = vec![0.0_f64; n];
        for slot in t.iter_mut().step_by(20) {
            *slot = 1.0;
        }
        let y_base: Vec<f64> = (0..n)
            .map(|i| {
                let mu0 = 0.5 + 1.0 * x_base[(i, 0)] - 0.5 * x_base[(i, 1)];
                let tau = 3.0 + 0.8 * x_base[(i, 0)];
                mu0 + t[i] * tau + 0.1 * rng.standard_normal()
            })
            .collect();

        let ridge = RidgeLearner {
            lambda: Some(0.5),
            fit_intercept: true,
            ..RidgeLearner::default()
        };
        let logit = PenalizedLogitLearner {
            lambda: Some(0.05),
            alpha: 0.0,
            fit_intercept: true,
            tol: 1e-9,
            ..PenalizedLogitLearner::default()
        };

        let base_fit = XLearner::fit(
            &y_base,
            &t,
            x_base.as_ref(),
            &ridge,
            &ridge,
            &ridge,
            &ridge,
            &logit,
            55,
        )?;
        let base_eff = base_fit.effect(x_base.as_ref())?;
        assert!((base_fit.ate() - 3.0).abs() < 0.6, "ate={}", base_fit.ate());

        // 1. +1e7 covariate and outcome shift invariance.
        let shift = 1e7_f64;
        let x_sh = Mat::from_fn(n, p, |i, j| x_base[(i, j)] + shift);
        let y_sh: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
        let sh_fit = XLearner::fit(
            &y_sh,
            &t,
            x_sh.as_ref(),
            &ridge,
            &ridge,
            &ridge,
            &ridge,
            &logit,
            55,
        )?;
        let sh_eff = sh_fit.effect(x_sh.as_ref())?;
        assert_close(sh_fit.ate(), base_fit.ate(), 1e-7, "+1e7 shift ate");
        for (i, (&a, &b)) in sh_eff.iter().zip(base_eff.iter()).enumerate() {
            assert_close(a, b, 1e-7, &format!("+1e7 shift eff[{i}]"));
        }

        // 2. Extreme outcome scales (1e-140 and 1e140) scale CATE and ATE linearly.
        for &scale in &[1e-140_f64, 1e140] {
            let y_sc: Vec<f64> = y_base.iter().map(|&v| v * scale).collect();
            let sc_fit = XLearner::fit(
                &y_sc,
                &t,
                x_base.as_ref(),
                &ridge,
                &ridge,
                &ridge,
                &ridge,
                &logit,
                55,
            )?;
            let sc_eff = sc_fit.effect(x_base.as_ref())?;
            assert_close(
                sc_fit.ate() / scale,
                base_fit.ate(),
                1e-9,
                &format!("scale={scale:e} ate"),
            );
            for (i, (&got, &exp)) in sc_eff.iter().zip(base_eff.iter()).enumerate() {
                assert_close(got / scale, exp, 1e-9, &format!("scale={scale:e} eff[{i}]"));
            }
        }

        // 3. Non-binary `t` and non-finite inputs rejected cleanly.
        let mut t_bad = t.clone();
        t_bad[3] = 0.5;
        assert!(matches!(
            XLearner::fit(
                &y_base,
                &t_bad,
                x_base.as_ref(),
                &ridge,
                &ridge,
                &ridge,
                &ridge,
                &logit,
                55,
            ),
            Err(SoError::InvalidInput(_))
        ));
        let mut x_nan = x_base.clone();
        x_nan[(1, 2)] = f64::NAN;
        assert!(matches!(
            XLearner::fit(
                &y_base,
                &t,
                x_nan.as_ref(),
                &ridge,
                &ridge,
                &ridge,
                &ridge,
                &logit,
                55,
            ),
            Err(SoError::NonFiniteInput { .. })
        ));
        Ok(())
    }
}
