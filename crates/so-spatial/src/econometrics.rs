//! Spatial Econometrics:
//!
//! - [`SlxModel`] (Spatially Lagged X), [`SarModel`] (Spatial Autoregressive Lag ML),
//!   [`SdmModel`] (Spatial Durbin ML), [`SemModel`] (Spatial Error ML), and
//!   [`SararModel`] (SAC / Cliff–Ord ML).
//! - [`SpatialGmModel`] (Kelejian–Prucha 1998/1999/2010 `Lag2Sls`, `ErrorGm`,
//!   `ErrorGmHet`, and `ComboGstsls`).
//! - All 5 Anselin (1996) Lagrange Multiplier specification diagnostics
//!   ([`spatial_lm_tests`]: `lm_error`, `lm_lag`, `rlm_error`, `rlm_lag`, `lm_sarma`).
//! - LeSage–Pace (2009) Direct, Indirect, and Total spatial spillover impacts with
//!   deterministic Monte Carlo standard errors and confidence intervals.
//! - Exact analytical Fisher Information covariance $\mathcal{I}(\hat{\theta})^{-1}$ on all
//!   ML models, plus AutoInfer 2.0 `to_estimate_vec(&Sample)`, [`TabularFit`],
//!   [`PostEstimable`], and [`Predictable`] implementations.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, CoefficientRow, ConfInt, ConfigBuilder, FitDiagnostics, HypothesisTest,
    MissingPolicy, PostEstimable, Predictable, SoError, SoResult, SoRng, SummaryTable, TableView,
    TabularFit, VcovKind, WeightKind, validate_finite_slice, validate_positive,
};
use so_formula::Formula;
use so_infer::{Estimate, EstimateVec, Sample, StageIdentity};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, ColRef, LuSolver, Mat, MatRef, invert_symmetric_spd,
    mat_to_row_major, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, ScalarObjective, brent_min_try, minimize_lbfgs_b,
};

use crate::logdet::{LogDetEngine, LogDetMethod, build_logdet_engine};
use crate::serde_util::{
    SummaryInput, build_summary, chi2_sf, compute_r_squared, detect_constant_columns,
    inference_from_vcov, resolve_names, serde_mat, two_sided_p_value, validate_alpha,
};
use crate::weights::SpatialWeights;

/// Prediction input bundle for spatial econometric models implementing [`Predictable`].
#[derive(Debug, Clone, Copy)]
pub struct SpatialPredictInput<'a> {
    /// Covariate design matrix $X \in \mathbb{R}^{n \times k}$.
    pub x: MatRef<'a, f64>,
    /// Optional spatial weights matrix $W$ (required for reduced-form / lagged predictions).
    pub weights: Option<&'a SpatialWeights>,
}

/// Configuration for spatial maximum likelihood estimators ([`SarModel`], [`SemModel`],
/// [`SdmModel`], [`SararModel`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialMlConfig {
    /// Log-determinant backend strategy (defaults to [`LogDetMethod::Auto`]).
    pub log_det: LogDetMethod,
    /// Optimization convergence tolerance (default `1e-8`).
    pub tol: f64,
    /// Maximum optimizer iterations (default `200`).
    pub max_iter: usize,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Number of deterministic Hutchinson probes for sparse Fisher information $t_2$ when $N > 1500$.
    pub hutchinson_probes: usize,
    /// Deterministic 64-bit RNG seed for Hutchinson probes.
    pub seed: u64,
    /// Optional explicit covariate column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for SpatialMlConfig {
    fn default() -> Self {
        Self {
            log_det: LogDetMethod::Auto,
            tol: 1e-8,
            max_iter: 200,
            alpha: 0.05,
            hutchinson_probes: 64,
            seed: 42,
            col_names: None,
        }
    }
}

impl SpatialMlConfig {
    /// Create a fluent [`SpatialMlConfigBuilder`].
    #[must_use]
    pub fn builder() -> SpatialMlConfigBuilder {
        SpatialMlConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if any option is invalid.
    pub fn validate(&self) -> SoResult<()> {
        validate_positive("tol", self.tol)?;
        validate_alpha(self.alpha)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SpatialMlConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        if self.hutchinson_probes == 0 {
            return Err(SoError::InvalidInput(
                "SpatialMlConfig::hutchinson_probes must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fluent builder for [`SpatialMlConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpatialMlConfigBuilder {
    config: SpatialMlConfig,
}

impl SpatialMlConfigBuilder {
    /// Select the log-determinant backend.
    #[must_use]
    pub const fn with_log_det(mut self, log_det: LogDetMethod) -> Self {
        self.config.log_det = log_det;
        self
    }

    /// Set optimization tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.tol = tol;
        self
    }

    /// Set maximum optimizer iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set number of deterministic Hutchinson probes for sparse Fisher information ($N > 1500$).
    #[must_use]
    pub const fn with_hutchinson_probes(mut self, probes: usize) -> Self {
        self.config.hutchinson_probes = probes;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set explicit covariate column names.
    #[must_use]
    pub fn with_col_names(mut self, names: Vec<String>) -> Self {
        self.config.col_names = Some(names);
        self
    }
}

impl ConfigBuilder for SpatialMlConfigBuilder {
    type Config = SpatialMlConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Kelejian–Prucha (1998/1999/2010) GMM / IV spatial estimator family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialGmMethod {
    /// Spatial 2SLS for SAR lag model using instruments $\[X, W X_{\text{slx}}, W^2 X_{\text{slx}}\]$.
    Lag2Sls,
    /// Homoskedastic Kelejian–Prucha (1999) GM-Error + Cochrane–Orcutt FGLS.
    ErrorGm,
    /// Heteroskedasticity-robust Arraiz–Drukker–KP (2010) 2-step optimal GM-Error + FGLS.
    ErrorGmHet,
    /// Generalized Spatial Two-Stage Least Squares (KP 1998/2010 SARAR combo).
    #[default]
    ComboGstsls,
}

/// Configuration for [`SpatialGmModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialGmConfig {
    /// KP estimator variant (`Lag2Sls`, `ErrorGm`, `ErrorGmHet`, or `ComboGstsls`).
    pub method: SpatialGmMethod,
    /// Use heteroskedasticity-robust White/KP sandwich covariance (and KP 2010 Het error step in `ComboGstsls`).
    pub robust: bool,
    /// Number of spatial lag orders of non-constant covariates in instrument matrix $H$ (`1` or `2`, default `2`).
    pub w_lags: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Optional explicit covariate column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for SpatialGmConfig {
    fn default() -> Self {
        Self {
            method: SpatialGmMethod::ComboGstsls,
            robust: true,
            w_lags: 2,
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl SpatialGmConfig {
    /// Create a fluent [`SpatialGmConfigBuilder`].
    #[must_use]
    pub fn builder() -> SpatialGmConfigBuilder {
        SpatialGmConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if options are invalid.
    pub fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)?;
        if self.w_lags == 0 || self.w_lags > 4 {
            return Err(SoError::InvalidInput(format!(
                "SpatialGmConfig::w_lags must be in 1..=4, got {}",
                self.w_lags
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`SpatialGmConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpatialGmConfigBuilder {
    config: SpatialGmConfig,
}

impl SpatialGmConfigBuilder {
    /// Select the KP estimator variant.
    #[must_use]
    pub const fn with_method(mut self, method: SpatialGmMethod) -> Self {
        self.config.method = method;
        self
    }

    /// Toggle White/KP heteroskedasticity-robust covariance and moment step.
    #[must_use]
    pub const fn with_robust(mut self, robust: bool) -> Self {
        self.config.robust = robust;
        self
    }

    /// Set instrument lag order (`1..=4`, default `2`).
    #[must_use]
    pub const fn with_w_lags(mut self, w_lags: usize) -> Self {
        self.config.w_lags = w_lags;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set explicit covariate column names.
    #[must_use]
    pub fn with_col_names(mut self, names: Vec<String>) -> Self {
        self.config.col_names = Some(names);
        self
    }
}

impl ConfigBuilder for SpatialGmConfigBuilder {
    type Config = SpatialGmConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// All 5 Anselin (1996) Lagrange Multiplier spatial specification diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialLmTests {
    /// Simple LM test for spatial error dependence ($\chi^2_1$).
    pub lm_error: HypothesisTest,
    /// Simple LM test for spatial lag dependence ($\chi^2_1$).
    pub lm_lag: HypothesisTest,
    /// Locally robust LM test for spatial error in presence of lag ($\chi^2_1$).
    pub rlm_error: HypothesisTest,
    /// Locally robust LM test for spatial lag in presence of error ($\chi^2_1$).
    pub rlm_lag: HypothesisTest,
    /// Joint SARMA portmanteau LM test ($\chi^2_2$, equals `lm_error + rlm_lag = lm_lag + rlm_error`).
    pub lm_sarma: HypothesisTest,
}

/// LeSage–Pace (2009) direct, indirect, and total impact summary for one covariate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialImpactRow {
    /// Covariate name.
    pub name: String,
    /// Average direct impact.
    pub direct: f64,
    /// Monte Carlo standard error of the direct impact.
    pub direct_se: f64,
    /// Standardized $z$-statistic for the direct impact.
    pub direct_z: f64,
    /// Two-sided normal p-value for the direct impact.
    pub direct_p: f64,
    /// Confidence interval for the direct impact.
    pub direct_ci: ConfInt,
    /// Average indirect (spillover) impact.
    pub indirect: f64,
    /// Monte Carlo standard error of the indirect impact.
    pub indirect_se: f64,
    /// Standardized $z$-statistic for the indirect impact.
    pub indirect_z: f64,
    /// Two-sided normal p-value for the indirect impact.
    pub indirect_p: f64,
    /// Confidence interval for the indirect impact.
    pub indirect_ci: ConfInt,
    /// Average total impact (`direct + indirect`).
    pub total: f64,
    /// Monte Carlo standard error of the total impact.
    pub total_se: f64,
    /// Standardized $z$-statistic for the total impact.
    pub total_z: f64,
    /// Two-sided normal p-value for the total impact.
    pub total_p: f64,
    /// Confidence interval for the total impact.
    pub total_ci: ConfInt,
}

/// Collection of LeSage–Pace (2009) spillover impacts across all non-intercept covariates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialImpacts {
    /// Per-covariate direct/indirect/total impact rows.
    pub rows: Vec<SpatialImpactRow>,
    /// Number of valid Monte Carlo draws used for simulation SEs.
    pub n_sim: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

// ---------------------------------------------------------------------------
// 1. Anselin (1996) 5 LM / RLM Spatial Specification Diagnostics
// ---------------------------------------------------------------------------

/// Compute all 5 Anselin (1996) Lagrange Multiplier specification diagnostics (`lm_error`,
/// `lm_lag`, `rlm_error`, `rlm_lag`, `lm_sarma`) from OLS residuals on `(y, x, weights)`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`] if $X$ is rank-deficient or
/// $J - T \le 10^{-14} T$ (e.g. intercept-only $X = \mathbf{1}$ with row-standardized $W$).
pub fn spatial_lm_tests(
    y: &[f64],
    x: MatRef<'_, f64>,
    weights: &SpatialWeights,
) -> SoResult<SpatialLmTests> {
    let (n, k) = validate_reg_inputs("spatial_lm_tests", y, x, weights)?;
    let qr = ColPivQrSolver::factor(x, None)?;
    if qr.rank() < k {
        return Err(SoError::SingularMatrix(
            "spatial_lm_tests: design matrix X is rank-deficient".to_owned(),
        ));
    }
    let beta = qr.solve_ls(ColRef::from_slice(y))?;
    let mut xb = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n];
    for i in 0..n {
        let mut pred = 0.0_f64;
        for j in 0..k {
            pred += x[(i, j)] * beta[j];
        }
        xb[i] = pred;
        e[i] = y[i] - pred;
    }

    let n_f = n as f64;
    let rss: f64 = e.iter().map(|&ei| ei * ei).sum();
    let sigma2 = rss / n_f;
    if sigma2 <= 0.0 || !sigma2.is_finite() {
        return Err(SoError::SingularMatrix(
            "spatial_lm_tests: zero OLS residual variance".to_owned(),
        ));
    }

    let wy = weights.lag(y)?;
    let we = weights.lag(&e)?;
    let wxb = weights.lag(&xb)?;
    let h_wxb = qr.solve_ls(ColRef::from_slice(&wxb))?;

    let mut mx_wxb_sq = 0.0_f64;
    for i in 0..n {
        let mut proj = 0.0_f64;
        for j in 0..k {
            proj += x[(i, j)] * h_wxb[j];
        }
        let d = wxb[i] - proj;
        mx_wxb_sq += d * d;
    }

    let d_l = dot_slice(&e, &wy) / sigma2;
    let d_e = dot_slice(&e, &we) / sigma2;
    let t_tr = weights.s1();
    if t_tr <= 0.0 {
        return Err(SoError::SingularMatrix(
            "spatial_lm_tests: weight matrix has T = tr(W^2 + W^T W) <= 0".to_owned(),
        ));
    }
    let j_val = mx_wxb_sq / sigma2 + t_tr;
    let j_minus_t = j_val - t_tr;
    if j_minus_t <= 1e-14 * t_tr {
        return Err(SoError::SingularMatrix(
            "spatial_lm_tests: J - T <= 1e-14 * T (e.g. intercept-only X with row-standardized W); robust LM and SARMA tests are unidentified".to_owned(),
        ));
    }

    let lm_err_stat = (d_e * d_e) / t_tr;
    let lm_lag_stat = (d_l * d_l) / j_val;
    let rlm_err_stat = {
        let num = d_e - (t_tr / j_val) * d_l;
        (num * num) / (t_tr * (1.0 - t_tr / j_val))
    };
    let rlm_lag_stat = ((d_l - d_e) * (d_l - d_e)) / j_minus_t;
    let lm_sarma_stat = lm_err_stat + rlm_lag_stat;

    let mk_test = |name: &str, stat: f64, df: f64| -> SoResult<HypothesisTest> {
        Ok(HypothesisTest {
            test_name: name.to_owned(),
            statistic: stat,
            p_value: chi2_sf(stat, df)?,
            df: Some(df),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        })
    };

    Ok(SpatialLmTests {
        lm_error: mk_test("LM-Error (Anselin 1988)", lm_err_stat, 1.0)?,
        lm_lag: mk_test("LM-Lag (Anselin 1988)", lm_lag_stat, 1.0)?,
        rlm_error: mk_test("RLM-Error (Anselin et al. 1996)", rlm_err_stat, 1.0)?,
        rlm_lag: mk_test("RLM-Lag (Anselin et al. 1996)", rlm_lag_stat, 1.0)?,
        lm_sarma: mk_test("LM-SARMA (Anselin et al. 1996)", lm_sarma_stat, 2.0)?,
    })
}

// ---------------------------------------------------------------------------
// 2. SLX Model (y = X beta + W X_slx theta + eps)
// ---------------------------------------------------------------------------

/// Spatially Lagged X (SLX) linear model estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SlxModel;

/// Fitted SLX model ($y = X\beta + W X_{\text{slx}}\theta + \varepsilon$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlxFit {
    /// Direct slope coefficients $\hat{\beta}$ (length $k_x$).
    pub beta: Vec<f64>,
    /// Spatially lagged covariate coefficients $\hat{\theta}$ (length $k_{\text{slx}}$).
    pub theta: Vec<f64>,
    /// Full parameter vector $\[\hat{\beta}, \hat{\theta}\]$.
    pub coefficients: Vec<f64>,
    /// Parameter names in canonical order.
    pub names: Vec<String>,
    /// Standard errors (classical OLS homoskedastic).
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_stats: Vec<f64>,
    /// Two-sided Student-$t$ p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Full covariance matrix $\hat{\sigma}^2 (Z^\top Z)^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Residuals $\hat{e} = y - Z \hat{\gamma}$.
    pub residuals: Vec<f64>,
    /// Fitted values $\hat{y} = Z \hat{\gamma}$.
    pub fitted_values: Vec<f64>,
    /// Unbiased residual variance $\hat{\sigma}^2 = \mathrm{RSS} / (n - p)$.
    pub sigma2: f64,
    /// Unadjusted $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Residual degrees of freedom.
    pub df_resid: f64,
    /// Column indices of `x` that were spatially lagged (non-constant columns).
    pub lag_col_indices: Vec<usize>,
    /// Significance level $\alpha$.
    pub alpha: f64,
    #[serde(with = "serde_mat")]
    scores: Mat<f64>,
}

impl SlxModel {
    /// Fit an SLX model, automatically stripping any constant/intercept columns from $X$
    /// before constructing $W X_{\text{slx}}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        weights: &SpatialWeights,
        col_names: Option<Vec<String>>,
        alpha: f64,
    ) -> SoResult<SlxFit> {
        validate_alpha(alpha)?;
        let (n, k_x) = validate_reg_inputs("SlxModel::fit", y, x, weights)?;
        let base_names = resolve_names(col_names, k_x, "x")?;

        let (z_mat, names, lag_col_indices) = build_slx_design(x, weights, &base_names)?;
        let p = z_mat.ncols();
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "SlxModel::fit".to_owned(),
                required: p + 1,
                actual: n,
            });
        }

        let qr = ColPivQrSolver::factor(z_mat.as_ref(), None)?;
        if qr.rank() < p {
            return Err(SoError::SingularMatrix(
                "SlxModel::fit: augmented design [X, W X_slx] is rank-deficient".to_owned(),
            ));
        }
        let gamma_col = qr.solve_ls(ColRef::from_slice(y))?;
        let coefficients = gamma_col.as_slice().to_vec();
        let ztz_inv = qr.xtx_pinv()?;

        let mut fitted_values = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut rss = 0.0_f64;
        for i in 0..n {
            let mut yhat = 0.0_f64;
            for j in 0..p {
                yhat += z_mat[(i, j)] * coefficients[j];
            }
            let r = y[i] - yhat;
            fitted_values.push(yhat);
            residuals.push(r);
            rss += r * r;
        }

        let df_resid = (n - p) as f64;
        let sigma2 = rss / df_resid;
        let vcov = Mat::from_fn(p, p, |a, b| sigma2 * ztz_inv[(a, b)]);
        let (std_errors, t_stats, p_values, conf_int) =
            inference_from_vcov(&coefficients, &vcov, Some(df_resid), alpha)?;

        // Exact OLS influence contributions c_i = (Z^T Z)^{-1} z_i e_i (sum_i c_i = 0).
        let mut scores = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            let ei = residuals[i];
            for j in 0..p {
                let mut acc = 0.0_f64;
                for m in 0..p {
                    acc += ztz_inv[(j, m)] * z_mat[(i, m)];
                }
                scores[(i, j)] = acc * ei;
            }
        }

        let n_f = n as f64;
        let sigma2_ml = (rss / n_f).max(1e-300);
        let log_likelihood = -0.5 * n_f * ((2.0 * PI).ln() + 1.0 + sigma2_ml.ln());
        let k_params = (p + 1) as f64;
        let aic = -2.0 * log_likelihood + 2.0 * k_params;
        let bic = -2.0 * log_likelihood + k_params * n_f.ln();
        let r_squared = compute_r_squared(y, &residuals);
        let adj_r_squared = 1.0 - (1.0 - r_squared) * (n_f - 1.0) / df_resid;

        Ok(SlxFit {
            beta: coefficients[..k_x].to_vec(),
            theta: coefficients[k_x..].to_vec(),
            coefficients,
            names,
            std_errors,
            t_stats,
            p_values,
            conf_int,
            vcov,
            residuals,
            fitted_values,
            sigma2,
            r_squared,
            adj_r_squared,
            log_likelihood,
            aic,
            bic,
            n_obs: n,
            df_resid,
            lag_col_indices,
            alpha,
            scores,
        })
    }

    /// Fit an SLX model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        weights: &SpatialWeights,
        missing: MissingPolicy,
        alpha: f64,
    ) -> SoResult<SlxFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError("SlxModel::fit_formula requires a response variable".to_owned())
        })?;
        Self::fit(
            y_col.as_slice(),
            dm.x.as_ref(),
            weights,
            Some(dm.col_names),
            alpha,
        )
    }
}

impl SlxFit {
    /// Variance-covariance matrix of `coefficients`.
    #[inline]
    #[must_use]
    pub fn vcov(&self) -> MatRef<'_, f64> {
        self.vcov.as_ref()
    }

    /// Predict $\hat{y} = X\hat{\beta} + W X_{\text{slx}}\hat{\theta}$ on `(x, weights)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn predict(&self, x: MatRef<'_, f64>, weights: &SpatialWeights) -> SoResult<Vec<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let k_x = self.beta.len();
        if x.ncols() != k_x {
            return Err(SoError::DimensionMismatch {
                context: "SlxFit::predict x cols".to_owned(),
                expected: k_x,
                actual: x.ncols(),
            });
        }
        if weights.n() != n {
            return Err(SoError::DimensionMismatch {
                context: "SlxFit::predict weights".to_owned(),
                expected: n,
                actual: weights.n(),
            });
        }
        let wx = weights.lag_mat(x)?;
        let mut out = vec![0.0_f64; n];
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            let mut pred = 0.0_f64;
            for j in 0..k_x {
                pred += x[(i, j)] * self.beta[j];
            }
            for (pos, &col_idx) in self.lag_col_indices.iter().enumerate() {
                pred += wx[(i, col_idx)] * self.theta[pos];
            }
            *slot = pred;
        }
        Ok(out)
    }

    /// Export all parameters as a composable AutoInfer 2.0 [`EstimateVec`] aligned to `sample`.
    ///
    /// Under `InferenceVcov::Hc0`, this reproduces the exact White heteroskedasticity-robust
    /// sandwich covariance matrix for SLX.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `sample.n_units() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        build_estimate_vec_from_scores(
            sample,
            "SlxModel",
            &self.names,
            &self.coefficients,
            self.scores.as_ref(),
        )
    }

    /// Render a structured [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "SLX Spatial Lag-of-X Regression Results",
            vec![
                ("Observations".to_owned(), self.n_obs.to_string()),
                ("R-squared".to_owned(), format!("{:.4}", self.r_squared)),
                (
                    "Adj. R-squared".to_owned(),
                    format!("{:.4}", self.adj_r_squared),
                ),
                (
                    "Log-Likelihood".to_owned(),
                    format!("{:.4}", self.log_likelihood),
                ),
                ("AIC".to_owned(), format!("{:.4}", self.aic)),
                ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.t_stats,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

impl<'a> Predictable<SpatialPredictInput<'a>> for SlxFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &SpatialPredictInput<'a>) -> SoResult<Self::Output> {
        let w = input.weights.ok_or_else(|| {
            SoError::InvalidInput(
                "SlxFit::predict requires SpatialPredictInput::weights = Some(w)".to_owned(),
            )
        })?;
        SlxFit::predict(self, input.x, w)
    }
}

impl TabularFit for SlxFit {
    fn model_label(&self) -> String {
        "SLX".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        make_coef_rows(
            &self.names,
            &self.coefficients,
            &self.std_errors,
            &self.t_stats,
            &self.p_values,
            &self.conf_int,
        )
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.coefficients.len() as f64,
            df_resid: self.df_resid,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: Some(self.r_squared),
            adj_r_squared: Some(self.adj_r_squared),
            converged: true,
            iterations: 1,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SlxFit {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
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

// ---------------------------------------------------------------------------
// 3. SAR Model (y = rho W y + X beta + eps, Concentrated Profile MLE)
// ---------------------------------------------------------------------------

/// Spatial Autoregressive Lag (SAR) maximum likelihood estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SarModel;

/// Fitted SAR model ($y = \rho W y + X\beta + \varepsilon$) with exact analytical Fisher
/// Information covariance $\mathcal{I}(\hat{\beta}, \hat{\sigma}^2, \hat{\rho})^{-1}$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SarFit {
    /// Covariate slope estimates $\hat{\beta}$ (length $k$).
    pub beta: Vec<f64>,
    /// Spatial autoregressive lag parameter $\hat{\rho}$.
    pub rho: f64,
    /// Full parameter vector $\[\hat{\beta}_0, \dots, \hat{\beta}_{k-1}, \hat{\rho}\]$.
    pub coefficients: Vec<f64>,
    /// Parameter names ($\[\text{x names}..., \text{"rho"}\]$).
    pub names: Vec<String>,
    /// Analytical Fisher Information asymptotic standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic normal $z$-statistics.
    pub z_stats: Vec<f64>,
    /// Two-sided asymptotic normal p-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Analytical Fisher Information covariance matrix for $\[\hat{\beta}, \hat{\rho}\]$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// ML innovation residuals $\hat{\varepsilon} = y - \hat{\rho} W y - X\hat{\beta}$.
    pub residuals: Vec<f64>,
    /// Reduced-form fitted values $\hat{y} = (I - \hat{\rho} W)^{-1} X\hat{\beta}$.
    pub fitted_values: Vec<f64>,
    /// ML residual variance $\hat{\sigma}^2 = \frac{1}{n}\hat{\varepsilon}^\top \hat{\varepsilon}$.
    pub sigma2: f64,
    /// Maximized Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Pseudo-$R^2$ ($\operatorname{Corr}(y, \hat{y})^2$).
    pub pseudo_r_squared: f64,
    /// Open spectral domain $(\rho_{\min}, \rho_{\max})$.
    pub rho_bounds: (f64, f64),
    /// Resolved log-determinant backend used.
    pub log_det_method: LogDetMethod,
    /// Number of observations.
    pub n_obs: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    /// Non-intercept column indices eligible for LeSage–Pace impact summaries.
    pub non_constant_cols: Vec<usize>,
    #[serde(with = "serde_mat")]
    scores: Mat<f64>,
}

impl SarModel {
    /// Fit a SAR model via concentrated profile maximum likelihood and exact analytical
    /// Fisher Information covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::SingularMatrix`], or optimizer errors.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        weights: &SpatialWeights,
        config: &SpatialMlConfig,
    ) -> SoResult<SarFit> {
        config.validate()?;
        let (n, k) = validate_reg_inputs("SarModel::fit", y, x, weights)?;
        if n <= k + 2 {
            return Err(SoError::InsufficientObservations {
                context: "SarModel::fit".to_owned(),
                required: k + 3,
                actual: n,
            });
        }
        let base_names = resolve_names(config.col_names.clone(), k, "x")?;
        let is_const = detect_constant_columns(x);
        let non_constant_cols: Vec<usize> = (0..k).filter(|&j| !is_const[j]).collect();

        let engine = build_logdet_engine(weights, config.log_det)?;
        let (b_lo, b_hi) = engine.safe_rho_bracket();

        let qr = ColPivQrSolver::factor(x, None)?;
        if qr.rank() < k {
            return Err(SoError::SingularMatrix(
                "SarModel::fit: design matrix X is rank-deficient".to_owned(),
            ));
        }
        let xtx_inv = qr.xtx_pinv()?;
        let wy = weights.lag(y)?;
        let beta_0 = qr.solve_ls(ColRef::from_slice(y))?;
        let beta_l = qr.solve_ls(ColRef::from_slice(&wy))?;

        let mut e0 = vec![0.0_f64; n];
        let mut el = vec![0.0_f64; n];
        for i in 0..n {
            let mut p0 = 0.0_f64;
            let mut pl = 0.0_f64;
            for j in 0..k {
                p0 += x[(i, j)] * beta_0[j];
                pl += x[(i, j)] * beta_l[j];
            }
            e0[i] = y[i] - p0;
            el[i] = wy[i] - pl;
        }
        let a00 = dot_slice(&e0, &e0);
        let a0l = dot_slice(&e0, &el);
        let all = dot_slice(&el, &el);
        let n_f = n as f64;
        let const_ll = -0.5 * n_f * ((2.0 * PI).ln() + 1.0);

        let neg_profile_ll = |rho: f64| -> SoResult<f64> {
            let sse = (a00 - 2.0 * rho * a0l + rho * rho * all).max(1e-300);
            let ld = engine.log_det(rho)?;
            let ll = const_ll + ld - 0.5 * n_f * (sse / n_f).ln();
            Ok(-ll)
        };

        let (rho_hat, neg_ll) =
            brent_min_try(neg_profile_ll, b_lo, b_hi, config.tol, config.max_iter)?;
        let log_likelihood = -neg_ll;

        let mut beta = Vec::with_capacity(k);
        for j in 0..k {
            beta.push(beta_0[j] - rho_hat * beta_l[j]);
        }
        let residuals: Vec<f64> = (0..n).map(|i| e0[i] - rho_hat * el[i]).collect();
        let sse = dot_slice(&residuals, &residuals);
        let sigma2 = (sse / n_f).max(1e-300);

        // Reduced-form fitted values u = (I - rho W)^{-1} X beta.
        let mut xb = vec![0.0_f64; n];
        for i in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x[(i, j)] * beta[j];
            }
            xb[i] = acc;
        }
        let fitted_values = engine.solve_a(weights, rho_hat, &xb)?;

        // Exact analytical Fisher Information per #195 §4.1 #1:
        let (t1, t2) = compute_g_traces(
            weights,
            engine.as_ref(),
            rho_hat,
            config.hutchinson_probes,
            config.seed,
        )?;
        let g_vec = weights.lag(&fitted_values)?;
        let h_col = qr.solve_ls(ColRef::from_slice(&g_vec))?;
        let mut mx_g_sq = 0.0_f64;
        for i in 0..n {
            let mut proj = 0.0_f64;
            for j in 0..k {
                proj += x[(i, j)] * h_col[j];
            }
            let d = g_vec[i] - proj;
            mx_g_sq += d * d;
        }
        let info_rho_eff = t2 + mx_g_sq / sigma2 - (2.0 * t1 * t1) / n_f;
        if !info_rho_eff.is_finite() || info_rho_eff <= 0.0 {
            return Err(SoError::SingularMatrix(
                "SarModel::fit: Fisher information matrix is not positive definite".to_owned(),
            ));
        }
        let v_rho = 1.0 / info_rho_eff;

        let p = k + 1;
        let mut vcov = Mat::<f64>::zeros(p, p);
        for a in 0..k {
            for b in 0..k {
                vcov[(a, b)] = sigma2 * xtx_inv[(a, b)] + v_rho * h_col[a] * h_col[b];
            }
            vcov[(a, k)] = -v_rho * h_col[a];
            vcov[(k, a)] = -v_rho * h_col[a];
        }
        vcov[(k, k)] = v_rho;

        let mut coefficients = beta.clone();
        coefficients.push(rho_hat);
        let mut names = base_names;
        names.push("rho".to_owned());

        let (std_errors, z_stats, p_values, conf_int) =
            inference_from_vcov(&coefficients, &vcov, None, config.alpha)?;

        // Zero-sum ML score contributions c_i = [I(theta)^{-1} s_i]_{beta, rho}.
        let g_diag = engine.diag_g(weights, rho_hat)?;
        let inv_s2 = 1.0 / sigma2;
        let mut scores = Mat::<f64>::zeros(n, p);
        // Full (k + 2) block inverse also tracks sigma^2 score coupling:
        // s_{i, beta} = x_i e_i / sigma^2, s_{i, rho} = e_i (W y)_i / sigma^2 - G_{ii},
        // s_{i, sigma^2} = (e_i^2 / sigma^2 - 1) / (2 sigma^2).
        // Exact Schur relation: Cov(rho, sigma^2) = -v_rho * (2 sigma^2 t1 / n),
        // Cov(beta, sigma^2) = -h * Cov(rho, sigma^2).
        let cov_rho_s2 = -v_rho * (2.0 * sigma2 * t1 / n_f);
        for i in 0..n {
            let ei = residuals[i];
            let s_rho = ei * wy[i] * inv_s2 - g_diag[i];
            let s_s2 = 0.5 * inv_s2 * (ei * ei * inv_s2 - 1.0);
            let mut s_beta = vec![0.0_f64; k];
            for j in 0..k {
                s_beta[j] = x[(i, j)] * ei * inv_s2;
            }
            for a in 0..k {
                let mut c_a = vcov[(a, k)] * s_rho + (-h_col[a] * cov_rho_s2) * s_s2;
                for b in 0..k {
                    c_a += vcov[(a, b)] * s_beta[b];
                }
                scores[(i, a)] = c_a;
            }
            let mut c_rho = v_rho * s_rho + cov_rho_s2 * s_s2;
            for b in 0..k {
                c_rho += vcov[(k, b)] * s_beta[b];
            }
            scores[(i, k)] = c_rho;
        }

        let k_params = (k + 2) as f64;
        let aic = -2.0 * log_likelihood + 2.0 * k_params;
        let bic = -2.0 * log_likelihood + k_params * n_f.ln();
        let pseudo_r_squared = squared_corr(y, &fitted_values);

        Ok(SarFit {
            beta,
            rho: rho_hat,
            coefficients,
            names,
            std_errors,
            z_stats,
            p_values,
            conf_int,
            vcov,
            residuals,
            fitted_values,
            sigma2,
            log_likelihood,
            aic,
            bic,
            pseudo_r_squared,
            rho_bounds: engine.rho_bounds(),
            log_det_method: engine.method_used(),
            n_obs: n,
            alpha: config.alpha,
            non_constant_cols,
            scores,
        })
    }

    /// Fit a SAR model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        weights: &SpatialWeights,
        missing: MissingPolicy,
        config: &SpatialMlConfig,
    ) -> SoResult<SarFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError("SarModel::fit_formula requires a response variable".to_owned())
        })?;
        let mut cfg = config.clone();
        if cfg.col_names.is_none() {
            cfg.col_names = Some(dm.col_names);
        }
        Self::fit(y_col.as_slice(), dm.x.as_ref(), weights, &cfg)
    }
}

impl SarFit {
    /// Analytical Fisher Information covariance matrix $\mathcal{I}(\hat{\theta})^{-1}$
    /// for $\[\hat{\beta}, \hat{\rho}\]$.
    #[inline]
    #[must_use]
    pub fn vcov(&self) -> MatRef<'_, f64> {
        self.vcov.as_ref()
    }

    /// Reduced-form prediction $\hat{y} = (I - \hat{\rho} W)^{-1} X \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or solve errors.
    pub fn predict(&self, x: MatRef<'_, f64>, weights: &SpatialWeights) -> SoResult<Vec<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let k = self.beta.len();
        if x.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "SarFit::predict x cols".to_owned(),
                expected: k,
                actual: x.ncols(),
            });
        }
        if weights.n() != n {
            return Err(SoError::DimensionMismatch {
                context: "SarFit::predict weights".to_owned(),
                expected: n,
                actual: weights.n(),
            });
        }
        let mut xb = vec![0.0_f64; n];
        for (i, slot) in xb.iter_mut().enumerate().take(n) {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x[(i, j)] * self.beta[j];
            }
            *slot = acc;
        }
        let engine = build_logdet_engine(weights, self.log_det_method)?;
        engine.solve_a(weights, self.rho, &xb)
    }

    /// Compute LeSage–Pace (2009) Direct, Indirect, and Total impacts with deterministic
    /// Monte Carlo standard errors drawn from the exact analytical Fisher covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::SingularMatrix`] if `n_sim < 2`,
    /// `alpha` is invalid, or covariance Cholesky fails.
    pub fn impacts(
        &self,
        weights: &SpatialWeights,
        n_sim: usize,
        seed: u64,
        alpha: f64,
    ) -> SoResult<SpatialImpacts> {
        let specs: Vec<ImpactSpec> = self
            .non_constant_cols
            .iter()
            .map(|&idx| ImpactSpec {
                name: self.names[idx].clone(),
                beta_idx: idx,
                theta_idx: None,
            })
            .collect();
        compute_lesage_pace_impacts(
            weights,
            self.log_det_method,
            &self.coefficients,
            self.vcov.as_ref(),
            self.beta.len(),
            self.rho_bounds,
            &specs,
            n_sim,
            seed,
            alpha,
        )
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 [`EstimateVec`].
    ///
    /// **Note (Spatial Cross-Unit Dependence):** Spatial ML scores $s_{i,\rho} = e_i (W y)_i / \sigma^2 - G_{ii}$
    /// exhibit cross-unit correlation $\sum_{i \ne j} G_{ij} G_{ji}$; naive `InferenceVcov::Hc0`
    /// underestimates $\mathcal{I}_{\rho\rho}$ on symmetric $W$. Use [`Self::vcov`] for exact
    /// analytical Fisher Information standard errors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `sample.n_units() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        build_estimate_vec_from_scores(
            sample,
            "SarModel",
            &self.names,
            &self.coefficients,
            self.scores.as_ref(),
        )
    }

    /// Render a structured [`SummaryTable`] backed by exact analytical Fisher Information SEs.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "SAR Spatial Autoregressive Lag (ML) Results",
            vec![
                ("Observations".to_owned(), self.n_obs.to_string()),
                ("rho".to_owned(), format!("{:.6}", self.rho)),
                ("sigma^2 (ML)".to_owned(), format!("{:.6}", self.sigma2)),
                (
                    "Log-Likelihood".to_owned(),
                    format!("{:.4}", self.log_likelihood),
                ),
                ("AIC".to_owned(), format!("{:.4}", self.aic)),
                ("BIC".to_owned(), format!("{:.4}", self.bic)),
                (
                    "Pseudo R-squared".to_owned(),
                    format!("{:.4}", self.pseudo_r_squared),
                ),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.z_stats,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            vec!["Standard errors computed from exact analytical Fisher Information.".to_owned()],
        )
    }
}

impl<'a> Predictable<SpatialPredictInput<'a>> for SarFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &SpatialPredictInput<'a>) -> SoResult<Self::Output> {
        let w = input.weights.ok_or_else(|| {
            SoError::InvalidInput(
                "SarFit::predict requires SpatialPredictInput::weights = Some(w)".to_owned(),
            )
        })?;
        SarFit::predict(self, input.x, w)
    }
}

impl TabularFit for SarFit {
    fn model_label(&self) -> String {
        "SAR (ML)".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        make_coef_rows(
            &self.names,
            &self.coefficients,
            &self.std_errors,
            &self.z_stats,
            &self.p_values,
            &self.conf_int,
        )
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.coefficients.len() as f64,
            df_resid: (self.n_obs.saturating_sub(self.coefficients.len() + 1)) as f64,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: Some(self.pseudo_r_squared),
            adj_r_squared: None,
            converged: true,
            iterations: 1,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SarFit {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

// ---------------------------------------------------------------------------
// 4. SDM Model (y = rho W y + X beta + W X_slx theta + eps)
// ---------------------------------------------------------------------------

/// Spatial Durbin Model (SDM) maximum likelihood estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SdmModel;

/// Fitted SDM model ($y = \rho W y + X\beta + W X_{\text{slx}}\theta + \varepsilon$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdmFit {
    /// Direct covariate coefficients $\hat{\beta}$ (length $k_x$).
    pub beta: Vec<f64>,
    /// Spatially lagged covariate coefficients $\hat{\theta}$ (length $k_{\text{slx}}$).
    pub theta: Vec<f64>,
    /// Spatial autoregressive lag parameter $\hat{\rho}$.
    pub rho: f64,
    /// Full parameter vector $\[\hat{\beta}, \hat{\theta}, \hat{\rho}\]$.
    pub coefficients: Vec<f64>,
    /// Parameter names.
    pub names: Vec<String>,
    /// Analytical Fisher Information asymptotic standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic normal $z$-statistics.
    pub z_stats: Vec<f64>,
    /// Two-sided asymptotic normal p-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Analytical Fisher Information covariance matrix for $\[\hat{\beta}, \hat{\theta}, \hat{\rho}\]$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// ML innovation residuals.
    pub residuals: Vec<f64>,
    /// Reduced-form fitted values $(I - \hat{\rho} W)^{-1} (X\hat{\beta} + W X_{\text{slx}}\hat{\theta})$.
    pub fitted_values: Vec<f64>,
    /// ML residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Maximized Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Pseudo-$R^2$.
    pub pseudo_r_squared: f64,
    /// Spectral bounds $(\rho_{\min}, \rho_{\max})$.
    pub rho_bounds: (f64, f64),
    /// Resolved log-determinant backend used.
    pub log_det_method: LogDetMethod,
    /// Column indices of $X$ that were spatially lagged (non-constant columns).
    pub lag_col_indices: Vec<usize>,
    /// Number of observations.
    pub n_obs: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    #[serde(with = "serde_mat")]
    scores: Mat<f64>,
}

impl SdmModel {
    /// Fit an SDM model by augmenting $X$ with $W X_{\text{slx}}$ (stripping constant columns)
    /// and running concentrated profile SAR maximum likelihood.
    ///
    /// # Errors
    ///
    /// Propagates validation, singularity, and optimization errors from [`SarModel::fit`].
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        weights: &SpatialWeights,
        config: &SpatialMlConfig,
    ) -> SoResult<SdmFit> {
        config.validate()?;
        let (_n, k_x) = validate_reg_inputs("SdmModel::fit", y, x, weights)?;
        let base_names = resolve_names(config.col_names.clone(), k_x, "x")?;
        let (z_mat, z_names, lag_col_indices) = build_slx_design(x, weights, &base_names)?;

        let mut sar_cfg = config.clone();
        sar_cfg.col_names = Some(z_names);
        let sar = SarModel::fit(y, z_mat.as_ref(), weights, &sar_cfg)?;

        let beta = sar.beta[..k_x].to_vec();
        let theta = sar.beta[k_x..].to_vec();
        Ok(SdmFit {
            beta,
            theta,
            rho: sar.rho,
            coefficients: sar.coefficients,
            names: sar.names,
            std_errors: sar.std_errors,
            z_stats: sar.z_stats,
            p_values: sar.p_values,
            conf_int: sar.conf_int,
            vcov: sar.vcov,
            residuals: sar.residuals,
            fitted_values: sar.fitted_values,
            sigma2: sar.sigma2,
            log_likelihood: sar.log_likelihood,
            aic: sar.aic,
            bic: sar.bic,
            pseudo_r_squared: sar.pseudo_r_squared,
            rho_bounds: sar.rho_bounds,
            log_det_method: sar.log_det_method,
            lag_col_indices,
            n_obs: sar.n_obs,
            alpha: sar.alpha,
            scores: sar.scores,
        })
    }

    /// Fit an SDM model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        weights: &SpatialWeights,
        missing: MissingPolicy,
        config: &SpatialMlConfig,
    ) -> SoResult<SdmFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError("SdmModel::fit_formula requires a response variable".to_owned())
        })?;
        let mut cfg = config.clone();
        if cfg.col_names.is_none() {
            cfg.col_names = Some(dm.col_names);
        }
        Self::fit(y_col.as_slice(), dm.x.as_ref(), weights, &cfg)
    }
}

impl SdmFit {
    /// Analytical Fisher Information covariance matrix $\mathcal{I}(\hat{\theta})^{-1}$.
    #[inline]
    #[must_use]
    pub fn vcov(&self) -> MatRef<'_, f64> {
        self.vcov.as_ref()
    }

    /// Reduced-form prediction $(I - \hat{\rho} W)^{-1}(X\hat{\beta} + W X_{\text{slx}}\hat{\theta})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or solve errors.
    pub fn predict(&self, x: MatRef<'_, f64>, weights: &SpatialWeights) -> SoResult<Vec<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let k_x = self.beta.len();
        if x.ncols() != k_x {
            return Err(SoError::DimensionMismatch {
                context: "SdmFit::predict x cols".to_owned(),
                expected: k_x,
                actual: x.ncols(),
            });
        }
        if weights.n() != n {
            return Err(SoError::DimensionMismatch {
                context: "SdmFit::predict weights".to_owned(),
                expected: n,
                actual: weights.n(),
            });
        }
        let wx = weights.lag_mat(x)?;
        let mut lin = vec![0.0_f64; n];
        for (i, slot) in lin.iter_mut().enumerate().take(n) {
            let mut acc = 0.0_f64;
            for j in 0..k_x {
                acc += x[(i, j)] * self.beta[j];
            }
            for (pos, &col_idx) in self.lag_col_indices.iter().enumerate() {
                acc += wx[(i, col_idx)] * self.theta[pos];
            }
            *slot = acc;
        }
        let engine = build_logdet_engine(weights, self.log_det_method)?;
        engine.solve_a(weights, self.rho, &lin)
    }

    /// Compute LeSage–Pace (2009) Direct, Indirect, and Total impacts accounting for both
    /// $\hat{\beta}_r$ and $\hat{\theta}_r$ via $S_r(\rho) = (I - \rho W)^{-1}(\beta_r I + \theta_r W)$.
    ///
    /// # Errors
    ///
    /// Propagates validation and Monte Carlo errors.
    pub fn impacts(
        &self,
        weights: &SpatialWeights,
        n_sim: usize,
        seed: u64,
        alpha: f64,
    ) -> SoResult<SpatialImpacts> {
        let k_x = self.beta.len();
        let specs: Vec<ImpactSpec> = self
            .lag_col_indices
            .iter()
            .enumerate()
            .map(|(pos, &col_idx)| ImpactSpec {
                name: self.names[col_idx].clone(),
                beta_idx: col_idx,
                theta_idx: Some(k_x + pos),
            })
            .collect();
        let rho_idx = k_x + self.theta.len();
        compute_lesage_pace_impacts(
            weights,
            self.log_det_method,
            &self.coefficients,
            self.vcov.as_ref(),
            rho_idx,
            self.rho_bounds,
            &specs,
            n_sim,
            seed,
            alpha,
        )
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 [`EstimateVec`].
    ///
    /// See [`SarFit::to_estimate_vec`] regarding cross-unit spatial ML score covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `sample.n_units() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        build_estimate_vec_from_scores(
            sample,
            "SdmModel",
            &self.names,
            &self.coefficients,
            self.scores.as_ref(),
        )
    }

    /// Render a structured [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "SDM Spatial Durbin Model (ML) Results",
            vec![
                ("Observations".to_owned(), self.n_obs.to_string()),
                ("rho".to_owned(), format!("{:.6}", self.rho)),
                ("sigma^2 (ML)".to_owned(), format!("{:.6}", self.sigma2)),
                (
                    "Log-Likelihood".to_owned(),
                    format!("{:.4}", self.log_likelihood),
                ),
                ("AIC".to_owned(), format!("{:.4}", self.aic)),
                ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.z_stats,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            vec!["Standard errors computed from exact analytical Fisher Information.".to_owned()],
        )
    }
}

impl<'a> Predictable<SpatialPredictInput<'a>> for SdmFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &SpatialPredictInput<'a>) -> SoResult<Self::Output> {
        let w = input.weights.ok_or_else(|| {
            SoError::InvalidInput(
                "SdmFit::predict requires SpatialPredictInput::weights = Some(w)".to_owned(),
            )
        })?;
        SdmFit::predict(self, input.x, w)
    }
}

impl TabularFit for SdmFit {
    fn model_label(&self) -> String {
        "SDM (ML)".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        make_coef_rows(
            &self.names,
            &self.coefficients,
            &self.std_errors,
            &self.z_stats,
            &self.p_values,
            &self.conf_int,
        )
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.coefficients.len() as f64,
            df_resid: (self.n_obs.saturating_sub(self.coefficients.len() + 1)) as f64,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: Some(self.pseudo_r_squared),
            adj_r_squared: None,
            converged: true,
            iterations: 1,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SdmFit {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

// ---------------------------------------------------------------------------
// 5. SEM Model (y = X beta + u, u = lambda W u + eps, Concentrated Profile MLE)
// ---------------------------------------------------------------------------

/// Spatial Error Model (SEM) maximum likelihood estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SemModel;

/// Fitted SEM model ($y = X\beta + u$, $u = \lambda W u + \varepsilon$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemFit {
    /// Covariate slope estimates $\hat{\beta}$.
    pub beta: Vec<f64>,
    /// Spatial error autoregressive parameter $\hat{\lambda}$.
    pub lambda: f64,
    /// Full parameter vector $\[\hat{\beta}_0, \dots, \hat{\beta}_{k-1}, \hat{\lambda}\]$.
    pub coefficients: Vec<f64>,
    /// Parameter names ($\[\text{x names}..., \text{"lambda"}\]$).
    pub names: Vec<String>,
    /// Analytical Fisher Information asymptotic standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic normal $z$-statistics.
    pub z_stats: Vec<f64>,
    /// Two-sided asymptotic normal p-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Block-diagonal analytical Fisher Information covariance matrix for $\[\hat{\beta}, \hat{\lambda}\]$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Filtered innovation residuals $\hat{\varepsilon} = (I - \hat{\lambda} W)(y - X\hat{\beta})$.
    pub residuals: Vec<f64>,
    /// Unfiltered disturbance estimates $\hat{u} = y - X\hat{\beta}$.
    pub spatial_errors: Vec<f64>,
    /// Fitted trend values $\hat{y} = X\hat{\beta}$.
    pub fitted_values: Vec<f64>,
    /// ML innovation variance $\hat{\sigma}^2 = \frac{1}{n}\hat{\varepsilon}^\top \hat{\varepsilon}$.
    pub sigma2: f64,
    /// Maximized Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Pseudo-$R^2$.
    pub pseudo_r_squared: f64,
    /// Spectral bounds $(\lambda_{\min}, \lambda_{\max})$.
    pub lambda_bounds: (f64, f64),
    /// Resolved log-determinant backend used.
    pub log_det_method: LogDetMethod,
    /// Number of observations.
    pub n_obs: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    #[serde(with = "serde_mat")]
    scores: Mat<f64>,
}

impl SemModel {
    /// Fit a Spatial Error Model via concentrated profile maximum likelihood and exact
    /// block-diagonal Fisher Information covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::SingularMatrix`], or optimizer errors.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        weights: &SpatialWeights,
        config: &SpatialMlConfig,
    ) -> SoResult<SemFit> {
        config.validate()?;
        let (n, k) = validate_reg_inputs("SemModel::fit", y, x, weights)?;
        if n <= k + 2 {
            return Err(SoError::InsufficientObservations {
                context: "SemModel::fit".to_owned(),
                required: k + 3,
                actual: n,
            });
        }
        let base_names = resolve_names(config.col_names.clone(), k, "x")?;
        let engine = build_logdet_engine(weights, config.log_det)?;
        let (b_lo, b_hi) = engine.safe_rho_bracket();

        let wy = weights.lag(y)?;
        let wx = weights.lag_mat(x)?;
        let n_f = n as f64;
        let const_ll = -0.5 * n_f * ((2.0 * PI).ln() + 1.0);

        // Precompute k x k Gram blocks for O(k^3) profile evaluations inside Brent.
        let gram = SemGramBlocks::compute(x, wx.as_ref(), y, &wy);

        let neg_profile_ll = |lam: f64| -> SoResult<f64> {
            let sse = match gram.eval_sse(lam) {
                Ok(s) if s > 0.0 && s.is_finite() => s,
                _ => {
                    let (_, s) = solve_sem_gls_qr(x, wx.as_ref(), y, &wy, lam)?;
                    s
                }
            };
            let ld = engine.log_det(lam)?;
            let ll = const_ll + ld - 0.5 * n_f * (sse.max(1e-300) / n_f).ln();
            Ok(-ll)
        };

        let (lam_hat, neg_ll) =
            brent_min_try(neg_profile_ll, b_lo, b_hi, config.tol, config.max_iter)?;
        let log_likelihood = -neg_ll;

        // Finalize via ColPivQrSolver on X*(lam_hat) = X - lam_hat * W X for full accuracy.
        let x_star = Mat::from_fn(n, k, |i, j| x[(i, j)] - lam_hat * wx[(i, j)]);
        let y_star: Vec<f64> = (0..n).map(|i| y[i] - lam_hat * wy[i]).collect();
        let qr_star = ColPivQrSolver::factor(x_star.as_ref(), None)?;
        if qr_star.rank() < k {
            return Err(SoError::SingularMatrix(
                "SemModel::fit: filtered design (I - lambda W) X is rank-deficient".to_owned(),
            ));
        }
        let beta_col = qr_star.solve_ls(ColRef::from_slice(&y_star))?;
        let beta = beta_col.as_slice().to_vec();
        let xs_inv = qr_star.xtx_pinv()?;

        let mut fitted_values = Vec::with_capacity(n);
        let mut spatial_errors = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut sse = 0.0_f64;
        for i in 0..n {
            let mut xb = 0.0_f64;
            let mut xsb = 0.0_f64;
            for j in 0..k {
                xb += x[(i, j)] * beta[j];
                xsb += x_star[(i, j)] * beta[j];
            }
            let e_i = y_star[i] - xsb;
            fitted_values.push(xb);
            spatial_errors.push(y[i] - xb);
            residuals.push(e_i);
            sse += e_i * e_i;
        }
        let sigma2 = (sse / n_f).max(1e-300);

        // Block-diagonal exact Fisher Information per #195 §4.1 #2:
        let (t1, t2) = compute_g_traces(
            weights,
            engine.as_ref(),
            lam_hat,
            config.hutchinson_probes,
            config.seed,
        )?;
        let info_lam_eff = t2 - (2.0 * t1 * t1) / n_f;
        if !info_lam_eff.is_finite() || info_lam_eff <= 0.0 {
            return Err(SoError::SingularMatrix(
                "SemModel::fit: Fisher information for lambda is not positive definite".to_owned(),
            ));
        }
        let v_lam = 1.0 / info_lam_eff;

        let p = k + 1;
        let mut vcov = Mat::<f64>::zeros(p, p);
        for a in 0..k {
            for b in 0..k {
                vcov[(a, b)] = sigma2 * xs_inv[(a, b)];
            }
        }
        vcov[(k, k)] = v_lam;

        let mut coefficients = beta.clone();
        coefficients.push(lam_hat);
        let mut names = base_names;
        names.push("lambda".to_owned());

        let (std_errors, z_stats, p_values, conf_int) =
            inference_from_vcov(&coefficients, &vcov, None, config.alpha)?;

        // Zero-sum ML score contributions.
        let wu = weights.lag(&spatial_errors)?;
        let g_diag = engine.diag_g(weights, lam_hat)?;
        let inv_s2 = 1.0 / sigma2;
        let cov_lam_s2 = -v_lam * (2.0 * sigma2 * t1 / n_f);
        let mut scores = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            let ei = residuals[i];
            for a in 0..k {
                let mut acc = 0.0_f64;
                for b in 0..k {
                    acc += xs_inv[(a, b)] * x_star[(i, b)];
                }
                scores[(i, a)] = acc * ei;
            }
            let s_lam = ei * wu[i] * inv_s2 - g_diag[i];
            let s_s2 = 0.5 * inv_s2 * (ei * ei * inv_s2 - 1.0);
            scores[(i, k)] = v_lam * s_lam + cov_lam_s2 * s_s2;
        }

        let k_params = (k + 2) as f64;
        let aic = -2.0 * log_likelihood + 2.0 * k_params;
        let bic = -2.0 * log_likelihood + k_params * n_f.ln();
        let pseudo_r_squared = squared_corr(y, &fitted_values);

        Ok(SemFit {
            beta,
            lambda: lam_hat,
            coefficients,
            names,
            std_errors,
            z_stats,
            p_values,
            conf_int,
            vcov,
            residuals,
            spatial_errors,
            fitted_values,
            sigma2,
            log_likelihood,
            aic,
            bic,
            pseudo_r_squared,
            lambda_bounds: engine.rho_bounds(),
            log_det_method: engine.method_used(),
            n_obs: n,
            alpha: config.alpha,
            scores,
        })
    }

    /// Fit an SEM model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        weights: &SpatialWeights,
        missing: MissingPolicy,
        config: &SpatialMlConfig,
    ) -> SoResult<SemFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError("SemModel::fit_formula requires a response variable".to_owned())
        })?;
        let mut cfg = config.clone();
        if cfg.col_names.is_none() {
            cfg.col_names = Some(dm.col_names);
        }
        Self::fit(y_col.as_slice(), dm.x.as_ref(), weights, &cfg)
    }
}

impl SemFit {
    /// Analytical Fisher Information covariance matrix.
    #[inline]
    #[must_use]
    pub fn vcov(&self) -> MatRef<'_, f64> {
        self.vcov.as_ref()
    }

    /// Predict trend $X \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let k = self.beta.len();
        if x.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "SemFit::predict x cols".to_owned(),
                expected: k,
                actual: x.ncols(),
            });
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x[(i, j)] * self.beta[j];
            }
            out.push(acc);
        }
        Ok(out)
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 [`EstimateVec`].
    ///
    /// See [`SarFit::to_estimate_vec`] regarding cross-unit spatial ML score covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `sample.n_units() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        build_estimate_vec_from_scores(
            sample,
            "SemModel",
            &self.names,
            &self.coefficients,
            self.scores.as_ref(),
        )
    }

    /// Render a structured [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "SEM Spatial Error Model (ML) Results",
            vec![
                ("Observations".to_owned(), self.n_obs.to_string()),
                ("lambda".to_owned(), format!("{:.6}", self.lambda)),
                ("sigma^2 (ML)".to_owned(), format!("{:.6}", self.sigma2)),
                (
                    "Log-Likelihood".to_owned(),
                    format!("{:.4}", self.log_likelihood),
                ),
                ("AIC".to_owned(), format!("{:.4}", self.aic)),
                ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.z_stats,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            vec!["Standard errors computed from exact analytical Fisher Information.".to_owned()],
        )
    }
}

impl<'a> Predictable<SpatialPredictInput<'a>> for SemFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &SpatialPredictInput<'a>) -> SoResult<Self::Output> {
        SemFit::predict(self, input.x)
    }
}

impl TabularFit for SemFit {
    fn model_label(&self) -> String {
        "SEM (ML)".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        make_coef_rows(
            &self.names,
            &self.coefficients,
            &self.std_errors,
            &self.z_stats,
            &self.p_values,
            &self.conf_int,
        )
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.coefficients.len() as f64,
            df_resid: (self.n_obs.saturating_sub(self.coefficients.len() + 1)) as f64,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: Some(self.pseudo_r_squared),
            adj_r_squared: None,
            converged: true,
            iterations: 1,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SemFit {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

// ---------------------------------------------------------------------------
// 6. SARAR / SAC Model (A(rho) y = X beta + B(lambda)^{-1} eps)
// ---------------------------------------------------------------------------

/// Combined Spatial Autoregressive Lag + Error (SARAR / SAC) maximum likelihood estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SararModel;

/// Fitted SARAR / SAC model ($y = \rho W_1 y + X\beta + u$, $u = \lambda W_2 u + \varepsilon$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SararFit {
    /// Covariate slope estimates $\hat{\beta}$.
    pub beta: Vec<f64>,
    /// Spatial lag parameter $\hat{\rho}$.
    pub rho: f64,
    /// Spatial error parameter $\hat{\lambda}$.
    pub lambda: f64,
    /// Full parameter vector $\[\hat{\beta}_0, \dots, \hat{\beta}_{k-1}, \hat{\rho}, \hat{\lambda}\]$.
    pub coefficients: Vec<f64>,
    /// Parameter names.
    pub names: Vec<String>,
    /// Analytical 4-block Fisher Information asymptotic standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic normal $z$-statistics.
    pub z_stats: Vec<f64>,
    /// Two-sided asymptotic normal p-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Exact analytical Fisher Information covariance matrix for $\[\hat{\beta}, \hat{\rho}, \hat{\lambda}\]$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Filtered innovation residuals $\hat{\varepsilon} = B(\hat{\lambda})(A(\hat{\rho}) y - X\hat{\beta})$.
    pub residuals: Vec<f64>,
    /// Reduced-form fitted values $(I - \hat{\rho} W_1)^{-1} X\hat{\beta}$.
    pub fitted_values: Vec<f64>,
    /// ML residual variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Maximized Gaussian log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Pseudo-$R^2$.
    pub pseudo_r_squared: f64,
    /// Spectral bounds for $\rho$.
    pub rho_bounds: (f64, f64),
    /// Spectral bounds for $\lambda$.
    pub lambda_bounds: (f64, f64),
    /// Resolved log-determinant backend used for $W_1$.
    pub log_det_method: LogDetMethod,
    /// Non-intercept column indices eligible for LeSage–Pace impacts.
    pub non_constant_cols: Vec<usize>,
    /// Number of observations.
    pub n_obs: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    #[serde(with = "serde_mat")]
    scores: Mat<f64>,
}

impl SararModel {
    /// Fit a SARAR / SAC model via alternating 1D Brent initialization + 2D box-constrained
    /// L-BFGS-B polishing with exact analytical gradients and full 4-block Fisher Information.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::SingularMatrix`], or optimizer errors.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        w_lag: &SpatialWeights,
        w_err: &SpatialWeights,
        config: &SpatialMlConfig,
    ) -> SoResult<SararFit> {
        config.validate()?;
        let (n, k) = validate_reg_inputs("SararModel::fit", y, x, w_lag)?;
        if w_err.n() != n {
            return Err(SoError::DimensionMismatch {
                context: "SararModel::fit w_err".to_owned(),
                expected: n,
                actual: w_err.n(),
            });
        }
        if n <= k + 3 {
            return Err(SoError::InsufficientObservations {
                context: "SararModel::fit".to_owned(),
                required: k + 4,
                actual: n,
            });
        }
        let base_names = resolve_names(config.col_names.clone(), k, "x")?;
        let is_const = detect_constant_columns(x);
        let non_constant_cols: Vec<usize> = (0..k).filter(|&j| !is_const[j]).collect();

        let eng1 = build_logdet_engine(w_lag, config.log_det)?;
        let eng2 = build_logdet_engine(w_err, config.log_det)?;
        let (r_lo, r_hi) = eng1.safe_rho_bracket();
        let (l_lo, l_hi) = eng2.safe_rho_bracket();

        let w1_y = w_lag.lag(y)?;
        let w2_y = w_err.lag(y)?;
        let w2_w1_y = w_err.lag(&w1_y)?;
        let w2_x = w_err.lag_mat(x)?;
        let n_f = n as f64;
        let const_ll = -0.5 * n_f * ((2.0 * PI).ln() + 1.0);

        let eval_sac = |rho: f64, lam: f64| -> SoResult<SacEvalResult> {
            let x_star = Mat::from_fn(n, k, |i, j| x[(i, j)] - lam * w2_x[(i, j)]);
            let y_star: Vec<f64> = (0..n)
                .map(|i| (y[i] - rho * w1_y[i]) - lam * (w2_y[i] - rho * w2_w1_y[i]))
                .collect();
            let qr = ColPivQrSolver::factor(x_star.as_ref(), None)?;
            if qr.rank() < k {
                return Err(SoError::SingularMatrix(
                    "SararModel: filtered design (I - lambda W_2) X is rank-deficient".to_owned(),
                ));
            }
            let beta_col = qr.solve_ls(ColRef::from_slice(&y_star))?;
            let beta = beta_col.as_slice().to_vec();
            let mut e_star = Vec::with_capacity(n);
            let mut sse = 0.0_f64;
            for i in 0..n {
                let mut xsb = 0.0_f64;
                for j in 0..k {
                    xsb += x_star[(i, j)] * beta[j];
                }
                let ei = y_star[i] - xsb;
                e_star.push(ei);
                sse += ei * ei;
            }
            let s2 = (sse / n_f).max(1e-300);
            let ld1 = eng1.log_det(rho)?;
            let ld2 = eng2.log_det(lam)?;
            let neg_ll = -(const_ll + ld1 + ld2 - 0.5 * n_f * s2.ln());
            Ok(SacEvalResult {
                neg_ll,
                beta,
                residuals: e_star,
                sigma2: s2,
            })
        };

        // Multi-start: (0, 0) and GSTSLS initial guess (if available).
        let mut starts = vec![(0.0_f64, 0.0_f64)];
        if w_lag == w_err {
            let gm_cfg = SpatialGmConfig {
                method: SpatialGmMethod::ComboGstsls,
                robust: true,
                w_lags: 2,
                alpha: config.alpha,
                col_names: None,
            };
            if let Ok(gm) = SpatialGmModel::fit(y, x, w_lag, &gm_cfg)
                && let (Some(r0), Some(l0)) = (gm.rho, gm.lambda)
            {
                let rc = r0.clamp(r_lo + 1e-3, r_hi - 1e-3);
                let lc = l0.clamp(l_lo + 1e-3, l_hi - 1e-3);
                starts.push((rc, lc));
            }
        }

        let mut best_rho = 0.0_f64;
        let mut best_lam = 0.0_f64;
        let mut best_val = f64::INFINITY;

        for (r_init, l_init) in starts {
            let mut r = r_init;
            let mut l = l_init;
            for _ in 0..6 {
                let prev_r = r;
                let prev_l = l;
                if let Ok((r_new, _)) =
                    brent_min_try(|rv| Ok(eval_sac(rv, l)?.neg_ll), r_lo, r_hi, 1e-5, 60)
                {
                    r = r_new;
                }
                if let Ok((l_new, _)) =
                    brent_min_try(|lv| Ok(eval_sac(r, lv)?.neg_ll), l_lo, l_hi, 1e-5, 60)
                {
                    l = l_new;
                }
                if (r - prev_r).abs() + (l - prev_l).abs() < 1e-5 {
                    break;
                }
            }
            if let Ok(ev) = eval_sac(r, l)
                && ev.neg_ll < best_val
            {
                best_val = ev.neg_ll;
                best_rho = r;
                best_lam = l;
            }
        }

        // 2D L-BFGS-B polish with exact analytical gradients.
        struct SacObj<'a> {
            n: usize,
            k: usize,
            y: &'a [f64],
            x: MatRef<'a, f64>,
            w1_y: &'a [f64],
            w2_y: &'a [f64],
            w2_w1_y: &'a [f64],
            w2_x: MatRef<'a, f64>,
            w_err: &'a SpatialWeights,
            eng1: &'a dyn LogDetEngine,
            eng2: &'a dyn LogDetEngine,
            const_ll: f64,
        }

        impl ScalarObjective for SacObj<'_> {
            fn value(&self, theta: &[f64]) -> SoResult<f64> {
                let (rho, lam) = (theta[0], theta[1]);
                let x_star = Mat::from_fn(self.n, self.k, |i, j| {
                    self.x[(i, j)] - lam * self.w2_x[(i, j)]
                });
                let y_star: Vec<f64> = (0..self.n)
                    .map(|i| {
                        (self.y[i] - rho * self.w1_y[i])
                            - lam * (self.w2_y[i] - rho * self.w2_w1_y[i])
                    })
                    .collect();
                let qr = ColPivQrSolver::factor(x_star.as_ref(), None)?;
                let beta = qr.solve_ls(ColRef::from_slice(&y_star))?;
                let mut sse = 0.0_f64;
                for i in 0..self.n {
                    let mut xsb = 0.0_f64;
                    for j in 0..self.k {
                        xsb += x_star[(i, j)] * beta[j];
                    }
                    let d = y_star[i] - xsb;
                    sse += d * d;
                }
                let n_f = self.n as f64;
                let s2 = (sse / n_f).max(1e-300);
                let ld1 = self.eng1.log_det(rho)?;
                let ld2 = self.eng2.log_det(lam)?;
                Ok(-(self.const_ll + ld1 + ld2 - 0.5 * n_f * s2.ln()))
            }
        }

        impl DiffObjective for SacObj<'_> {
            fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
                let (rho, lam) = (theta[0], theta[1]);
                let x_star = Mat::from_fn(self.n, self.k, |i, j| {
                    self.x[(i, j)] - lam * self.w2_x[(i, j)]
                });
                let y_star: Vec<f64> = (0..self.n)
                    .map(|i| {
                        (self.y[i] - rho * self.w1_y[i])
                            - lam * (self.w2_y[i] - rho * self.w2_w1_y[i])
                    })
                    .collect();
                let qr = ColPivQrSolver::factor(x_star.as_ref(), None)?;
                let beta = qr.solve_ls(ColRef::from_slice(&y_star))?;

                let mut e_star = Vec::with_capacity(self.n);
                let mut u = Vec::with_capacity(self.n);
                let mut sse = 0.0_f64;
                for i in 0..self.n {
                    let mut xb = 0.0_f64;
                    let mut xsb = 0.0_f64;
                    for j in 0..self.k {
                        xb += self.x[(i, j)] * beta[j];
                        xsb += x_star[(i, j)] * beta[j];
                    }
                    let ei = y_star[i] - xsb;
                    e_star.push(ei);
                    u.push(self.y[i] - rho * self.w1_y[i] - xb);
                    sse += ei * ei;
                }
                let n_f = self.n as f64;
                let s2 = (sse / n_f).max(1e-300);
                let (ld1, dld1) = self.eng1.log_det_and_deriv(rho)?;
                let (ld2, dld2) = self.eng2.log_det_and_deriv(lam)?;
                let w2_u = self.w_err.lag(&u)?;

                let mut e_b_w1y = 0.0_f64;
                let mut e_w2u = 0.0_f64;
                for i in 0..self.n {
                    e_b_w1y += e_star[i] * (self.w1_y[i] - lam * self.w2_w1_y[i]);
                    e_w2u += e_star[i] * w2_u[i];
                }
                let dll_drho = dld1 + e_b_w1y / s2;
                let dll_dlam = dld2 + e_w2u / s2;
                grad[0] = -dll_drho;
                grad[1] = -dll_dlam;
                Ok(-(self.const_ll + ld1 + ld2 - 0.5 * n_f * s2.ln()))
            }
        }

        let obj = SacObj {
            n,
            k,
            y,
            x,
            w1_y: &w1_y,
            w2_y: &w2_y,
            w2_w1_y: &w2_w1_y,
            w2_x: w2_x.as_ref(),
            w_err,
            eng1: eng1.as_ref(),
            eng2: eng2.as_ref(),
            const_ll,
        };
        let bounds = Bounds::new(vec![(Some(r_lo), Some(r_hi)), (Some(l_lo), Some(l_hi))])?;
        let mut lbfgs_cfg = LbfgsConfig::default();
        lbfgs_cfg.optim.grad_tol = config.tol;
        lbfgs_cfg.optim.max_iter = config.max_iter;

        let (rho_hat, lam_hat) = if let Ok(res) =
            minimize_lbfgs_b(&obj, &[best_rho, best_lam], &bounds, &lbfgs_cfg)
            && res.value.is_finite()
            && res.value <= best_val
        {
            (res.x[0], res.x[1])
        } else {
            (best_rho, best_lam)
        };

        let sac_ev = eval_sac(rho_hat, lam_hat)?;
        let log_likelihood = -sac_ev.neg_ll;
        let beta = sac_ev.beta;
        let residuals = sac_ev.residuals;
        let sigma2 = sac_ev.sigma2;

        let mut xb = vec![0.0_f64; n];
        for i in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x[(i, j)] * beta[j];
            }
            xb[i] = acc;
        }
        let fitted_values = eng1.solve_a(w_lag, rho_hat, &xb)?;
        let w1_fitted = w_lag.lag(&fitted_values)?;
        let w2_w1_fitted = w_err.lag(&w1_fitted)?;
        let g_star: Vec<f64> = (0..n)
            .map(|i| w1_fitted[i] - lam_hat * w2_w1_fitted[i])
            .collect();

        // Exact 4x4-block Fisher Information I(beta, rho, lambda, sigma^2) per #195 §4.1 #3:
        let x_star = Mat::from_fn(n, k, |i, j| x[(i, j)] - lam_hat * w2_x[(i, j)]);
        let traces = compute_sarar_traces(
            w_lag,
            w_err,
            eng1.as_ref(),
            eng2.as_ref(),
            rho_hat,
            lam_hat,
            config.hutchinson_probes,
            config.seed,
        )?;
        let tr_g_rho = traces.t1_rho;
        let tr_g_rho_2 = traces.t2_rho;
        let tr_g_lam = traces.t1_lam;
        let tr_g_lam_2 = traces.t2_lam;
        let tr_cross = traces.cross;

        let dim_full = k + 3; // [beta (0..k), rho (k), lambda (k+1), sigma^2 (k+2)]
        let mut info = Mat::<f64>::zeros(dim_full, dim_full);
        let inv_s2 = 1.0 / sigma2;
        for a in 0..k {
            for b in a..k {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += x_star[(i, a)] * x_star[(i, b)];
                }
                let val = acc * inv_s2;
                info[(a, b)] = val;
                info[(b, a)] = val;
            }
            let mut b_rho = 0.0_f64;
            for i in 0..n {
                b_rho += x_star[(i, a)] * g_star[i];
            }
            info[(a, k)] = b_rho * inv_s2;
            info[(k, a)] = b_rho * inv_s2;
        }
        info[(k, k)] = tr_g_rho_2 + dot_slice(&g_star, &g_star) * inv_s2;
        info[(k + 1, k + 1)] = tr_g_lam_2;
        info[(k, k + 1)] = tr_cross;
        info[(k + 1, k)] = tr_cross;
        info[(k + 2, k + 2)] = 0.5 * n_f * inv_s2 * inv_s2;
        info[(k, k + 2)] = tr_g_rho * inv_s2;
        info[(k + 2, k)] = tr_g_rho * inv_s2;
        info[(k + 1, k + 2)] = tr_g_lam * inv_s2;
        info[(k + 2, k + 1)] = tr_g_lam * inv_s2;

        let info_inv = invert_symmetric_spd(info.as_ref(), "SararModel Fisher Information")?;
        let p = k + 2;
        let vcov = Mat::from_fn(p, p, |a, b| info_inv[(a, b)]);

        let mut coefficients = beta.clone();
        coefficients.push(rho_hat);
        coefficients.push(lam_hat);
        let mut names = base_names;
        names.push("rho".to_owned());
        names.push("lambda".to_owned());

        let (std_errors, z_stats, p_values, conf_int) =
            inference_from_vcov(&coefficients, &vcov, None, config.alpha)?;

        // Zero-sum ML score contributions.
        let g1_diag = eng1.diag_g(w_lag, rho_hat)?;
        let g2_diag = eng2.diag_g(w_err, lam_hat)?;
        let u_vec: Vec<f64> = (0..n).map(|i| y[i] - rho_hat * w1_y[i] - xb[i]).collect();
        let w2_u = w_err.lag(&u_vec)?;
        let mut scores = Mat::<f64>::zeros(n, p);
        let mut s_full = vec![0.0_f64; dim_full];
        for i in 0..n {
            let ei = residuals[i];
            for j in 0..k {
                s_full[j] = x_star[(i, j)] * ei * inv_s2;
            }
            s_full[k] = ei * (w1_y[i] - lam_hat * w2_w1_y[i]) * inv_s2 - g1_diag[i];
            s_full[k + 1] = ei * w2_u[i] * inv_s2 - g2_diag[i];
            s_full[k + 2] = 0.5 * inv_s2 * (ei * ei * inv_s2 - 1.0);
            for a in 0..p {
                let mut acc = 0.0_f64;
                for b in 0..dim_full {
                    acc += info_inv[(a, b)] * s_full[b];
                }
                scores[(i, a)] = acc;
            }
        }

        let k_params = (k + 3) as f64;
        let aic = -2.0 * log_likelihood + 2.0 * k_params;
        let bic = -2.0 * log_likelihood + k_params * n_f.ln();
        let pseudo_r_squared = squared_corr(y, &fitted_values);

        Ok(SararFit {
            beta,
            rho: rho_hat,
            lambda: lam_hat,
            coefficients,
            names,
            std_errors,
            z_stats,
            p_values,
            conf_int,
            vcov,
            residuals,
            fitted_values,
            sigma2,
            log_likelihood,
            aic,
            bic,
            pseudo_r_squared,
            rho_bounds: eng1.rho_bounds(),
            lambda_bounds: eng2.rho_bounds(),
            log_det_method: eng1.method_used(),
            non_constant_cols,
            n_obs: n,
            alpha: config.alpha,
            scores,
        })
    }

    /// Fit a SARAR / SAC model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        w_lag: &SpatialWeights,
        w_err: &SpatialWeights,
        missing: MissingPolicy,
        config: &SpatialMlConfig,
    ) -> SoResult<SararFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError("SararModel::fit_formula requires a response variable".to_owned())
        })?;
        let mut cfg = config.clone();
        if cfg.col_names.is_none() {
            cfg.col_names = Some(dm.col_names);
        }
        Self::fit(y_col.as_slice(), dm.x.as_ref(), w_lag, w_err, &cfg)
    }
}

impl SararFit {
    /// Analytical 4-block Fisher Information covariance matrix for $\[\hat{\beta}, \hat{\rho}, \hat{\lambda}\]$.
    #[inline]
    #[must_use]
    pub fn vcov(&self) -> MatRef<'_, f64> {
        self.vcov.as_ref()
    }

    /// Reduced-form prediction $(I - \hat{\rho} W_1)^{-1} X \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or solve errors.
    pub fn predict(&self, x: MatRef<'_, f64>, w_lag: &SpatialWeights) -> SoResult<Vec<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let k = self.beta.len();
        if x.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "SararFit::predict x cols".to_owned(),
                expected: k,
                actual: x.ncols(),
            });
        }
        if w_lag.n() != n {
            return Err(SoError::DimensionMismatch {
                context: "SararFit::predict w_lag".to_owned(),
                expected: n,
                actual: w_lag.n(),
            });
        }
        let mut xb = vec![0.0_f64; n];
        for (i, slot) in xb.iter_mut().enumerate().take(n) {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x[(i, j)] * self.beta[j];
            }
            *slot = acc;
        }
        let eng = build_logdet_engine(w_lag, self.log_det_method)?;
        eng.solve_a(w_lag, self.rho, &xb)
    }

    /// Compute LeSage–Pace (2009) Direct, Indirect, and Total impacts for `SararFit`.
    ///
    /// # Errors
    ///
    /// Propagates validation and Monte Carlo errors.
    pub fn impacts(
        &self,
        w_lag: &SpatialWeights,
        n_sim: usize,
        seed: u64,
        alpha: f64,
    ) -> SoResult<SpatialImpacts> {
        let k = self.beta.len();
        let specs: Vec<ImpactSpec> = self
            .non_constant_cols
            .iter()
            .map(|&idx| ImpactSpec {
                name: self.names[idx].clone(),
                beta_idx: idx,
                theta_idx: None,
            })
            .collect();
        let sub_vcov = Mat::from_fn(k + 1, k + 1, |a, b| self.vcov[(a, b)]);
        compute_lesage_pace_impacts(
            w_lag,
            self.log_det_method,
            &self.coefficients[..=k],
            sub_vcov.as_ref(),
            k,
            self.rho_bounds,
            &specs,
            n_sim,
            seed,
            alpha,
        )
    }

    /// Export zero-sum ML score contributions as a composable AutoInfer 2.0 [`EstimateVec`].
    ///
    /// See [`SarFit::to_estimate_vec`] regarding cross-unit spatial ML score covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `sample.n_units() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        build_estimate_vec_from_scores(
            sample,
            "SararModel",
            &self.names,
            &self.coefficients,
            self.scores.as_ref(),
        )
    }

    /// Render a structured [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "SARAR / SAC Spatial Autoregressive Lag + Error (ML) Results",
            vec![
                ("Observations".to_owned(), self.n_obs.to_string()),
                ("rho".to_owned(), format!("{:.6}", self.rho)),
                ("lambda".to_owned(), format!("{:.6}", self.lambda)),
                ("sigma^2 (ML)".to_owned(), format!("{:.6}", self.sigma2)),
                (
                    "Log-Likelihood".to_owned(),
                    format!("{:.4}", self.log_likelihood),
                ),
                ("AIC".to_owned(), format!("{:.4}", self.aic)),
                ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.z_stats,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            vec![
                "Standard errors computed from exact 4-block analytical Fisher Information."
                    .to_owned(),
            ],
        )
    }
}

impl<'a> Predictable<SpatialPredictInput<'a>> for SararFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &SpatialPredictInput<'a>) -> SoResult<Self::Output> {
        let w = input.weights.ok_or_else(|| {
            SoError::InvalidInput(
                "SararFit::predict requires SpatialPredictInput::weights = Some(w_lag)".to_owned(),
            )
        })?;
        SararFit::predict(self, input.x, w)
    }
}

impl TabularFit for SararFit {
    fn model_label(&self) -> String {
        "SARAR (ML)".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        make_coef_rows(
            &self.names,
            &self.coefficients,
            &self.std_errors,
            &self.z_stats,
            &self.p_values,
            &self.conf_int,
        )
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.coefficients.len() as f64,
            df_resid: (self.n_obs.saturating_sub(self.coefficients.len() + 1)) as f64,
            log_likelihood: Some(self.log_likelihood),
            aic: Some(self.aic),
            bic: Some(self.bic),
            r_squared: Some(self.pseudo_r_squared),
            adj_r_squared: None,
            converged: true,
            iterations: 1,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SararFit {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

// ---------------------------------------------------------------------------
// 7. Kelejian-Prucha Spatial GM / 2SLS / GSTSLS (SpatialGmModel)
// ---------------------------------------------------------------------------

/// Kelejian–Prucha (1998/1999/2010) Spatial 2SLS, GM-Error, GM-Error-Het, and GSTSLS estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpatialGmModel;

/// Fitted Kelejian–Prucha Spatial GM / 2SLS / GSTSLS model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialGmFit {
    /// Covariate slope estimates $\hat{\beta}$.
    pub beta: Vec<f64>,
    /// Estimated spatial lag parameter $\hat{\rho}$ (`Some` for `Lag2Sls` and `ComboGstsls`).
    pub rho: Option<f64>,
    /// Estimated spatial error parameter $\hat{\lambda}_{\text{GM}}$ (`Some` for `ErrorGm`, `ErrorGmHet`, `ComboGstsls`).
    pub lambda: Option<f64>,
    /// Estimated structural parameter vector ($\[\hat{\beta}\]$ or $\[\hat{\beta}, \hat{\rho}\]$).
    pub coefficients: Vec<f64>,
    /// Parameter names corresponding to `coefficients`.
    pub names: Vec<String>,
    /// Standard errors (White/KP robust when `robust == true`, homoskedastic otherwise).
    pub std_errors: Vec<f64>,
    /// Asymptotic normal $z$-statistics.
    pub z_stats: Vec<f64>,
    /// Two-sided asymptotic normal p-values.
    pub p_values: Vec<f64>,
    /// Asymptotic confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Covariance matrix of `coefficients`.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Innovation residuals $\hat{\varepsilon}$ (spatially filtered when $\hat{\lambda}$ is estimated).
    pub residuals: Vec<f64>,
    /// Fitted values.
    pub fitted_values: Vec<f64>,
    /// Estimated innovation variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Pseudo-$R^2$.
    pub pseudo_r_squared: f64,
    /// Estimator variant executed.
    pub method: SpatialGmMethod,
    /// Whether heteroskedasticity-robust sandwich covariance was used.
    pub robust: bool,
    /// Number of observations.
    pub n_obs: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    #[serde(with = "serde_mat")]
    scores: Mat<f64>,
}

impl SpatialGmModel {
    /// Fit a Kelejian–Prucha spatial IV / GMM model (`Lag2Sls`, `ErrorGm`, `ErrorGmHet`, or `ComboGstsls`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        weights: &SpatialWeights,
        config: &SpatialGmConfig,
    ) -> SoResult<SpatialGmFit> {
        config.validate()?;
        let (n, k) = validate_reg_inputs("SpatialGmModel::fit", y, x, weights)?;
        if n <= k + 2 {
            return Err(SoError::InsufficientObservations {
                context: "SpatialGmModel::fit".to_owned(),
                required: k + 3,
                actual: n,
            });
        }
        let base_names = resolve_names(config.col_names.clone(), k, "x")?;
        let n_f = n as f64;

        match config.method {
            SpatialGmMethod::Lag2Sls => {
                let h_mat = build_kp_instruments(x, weights, config.w_lags)?;
                let wy = weights.lag(y)?;
                let z_mat = Mat::from_fn(n, k + 1, |i, j| if j < k { x[(i, j)] } else { wy[i] });
                let (delta, z_hat, vcov, resid, scores) =
                    solve_2sls(y, z_mat.as_ref(), h_mat.as_ref(), config.robust)?;
                let _ = z_hat;
                let beta = delta[..k].to_vec();
                let rho_hat = delta[k];
                let mut names = base_names;
                names.push("rho".to_owned());
                let (std_errors, z_stats, p_values, conf_int) =
                    inference_from_vcov(&delta, &vcov, None, config.alpha)?;
                let fitted_values: Vec<f64> = (0..n).map(|i| y[i] - resid[i]).collect();
                let sigma2 = dot_slice(&resid, &resid) / n_f;
                let pseudo_r_squared = squared_corr(y, &fitted_values);

                Ok(SpatialGmFit {
                    beta,
                    rho: Some(rho_hat),
                    lambda: None,
                    coefficients: delta,
                    names,
                    std_errors,
                    z_stats,
                    p_values,
                    conf_int,
                    vcov,
                    residuals: resid,
                    fitted_values,
                    sigma2,
                    pseudo_r_squared,
                    method: config.method,
                    robust: config.robust,
                    n_obs: n,
                    alpha: config.alpha,
                    scores,
                })
            }
            SpatialGmMethod::ErrorGm | SpatialGmMethod::ErrorGmHet => {
                // Step 1: OLS residuals.
                let qr_ols = ColPivQrSolver::factor(x, None)?;
                if qr_ols.rank() < k {
                    return Err(SoError::SingularMatrix(
                        "SpatialGmModel: design matrix X is rank-deficient".to_owned(),
                    ));
                }
                let beta_ols = qr_ols.solve_ls(ColRef::from_slice(y))?;
                let mut u_hat = vec![0.0_f64; n];
                for i in 0..n {
                    let mut pred = 0.0_f64;
                    for j in 0..k {
                        pred += x[(i, j)] * beta_ols[j];
                    }
                    u_hat[i] = y[i] - pred;
                }

                // Step 2: KP 1999 or KP 2010 Het GM estimator for lambda.
                let lam_hat = if matches!(config.method, SpatialGmMethod::ErrorGmHet) {
                    kp_2010_het_lambda(&u_hat, weights)?
                } else {
                    kp_1999_hom_lambda(&u_hat, weights)?
                };

                // Step 3: Cochrane-Orcutt FGLS on y* = (I - lam W) y, X* = (I - lam W) X.
                let wy = weights.lag(y)?;
                let wx = weights.lag_mat(x)?;
                let y_star: Vec<f64> = (0..n).map(|i| y[i] - lam_hat * wy[i]).collect();
                let x_star = Mat::from_fn(n, k, |i, j| x[(i, j)] - lam_hat * wx[(i, j)]);
                let qr_fgls = ColPivQrSolver::factor(x_star.as_ref(), None)?;
                if qr_fgls.rank() < k {
                    return Err(SoError::SingularMatrix(
                        "SpatialGmModel: Cochrane-Orcutt design (I - lambda W) X is rank-deficient"
                            .to_owned(),
                    ));
                }
                let beta = qr_fgls
                    .solve_ls(ColRef::from_slice(&y_star))?
                    .as_slice()
                    .to_vec();
                let xtx_inv = qr_fgls.xtx_pinv()?;

                let mut resid = Vec::with_capacity(n);
                let mut fitted_values = Vec::with_capacity(n);
                for i in 0..n {
                    let mut xb = 0.0_f64;
                    let mut xsb = 0.0_f64;
                    for j in 0..k {
                        xb += x[(i, j)] * beta[j];
                        xsb += x_star[(i, j)] * beta[j];
                    }
                    fitted_values.push(xb);
                    resid.push(y_star[i] - xsb);
                }

                let sigma2 = dot_slice(&resid, &resid) / n_f;
                let (vcov, scores) = linear_vcov_and_scores(
                    x_star.as_ref(),
                    &xtx_inv,
                    &resid,
                    sigma2,
                    config.robust,
                );
                let (std_errors, z_stats, p_values, conf_int) =
                    inference_from_vcov(&beta, &vcov, None, config.alpha)?;
                let pseudo_r_squared = squared_corr(y, &fitted_values);

                Ok(SpatialGmFit {
                    beta: beta.clone(),
                    rho: None,
                    lambda: Some(lam_hat),
                    coefficients: beta,
                    names: base_names,
                    std_errors,
                    z_stats,
                    p_values,
                    conf_int,
                    vcov,
                    residuals: resid,
                    fitted_values,
                    sigma2,
                    pseudo_r_squared,
                    method: config.method,
                    robust: config.robust,
                    n_obs: n,
                    alpha: config.alpha,
                    scores,
                })
            }
            SpatialGmMethod::ComboGstsls => {
                // Step 1: 2SLS-Lag to obtain consistent structural residuals u_hat.
                let h_mat = build_kp_instruments(x, weights, config.w_lags)?;
                let wy = weights.lag(y)?;
                let z_mat = Mat::from_fn(n, k + 1, |i, j| if j < k { x[(i, j)] } else { wy[i] });
                let (_, _, _, u_hat, _) =
                    solve_2sls(y, z_mat.as_ref(), h_mat.as_ref(), config.robust)?;

                // Step 2: KP 2010 Het (if robust) or KP 1999 Hom GM estimate of lambda.
                let lam_hat = if config.robust {
                    kp_2010_het_lambda(&u_hat, weights)?
                } else {
                    kp_1999_hom_lambda(&u_hat, weights)?
                };

                // Step 3: Spatially filtered 2SLS on y* = (I - lam W) y, Z* = (I - lam W) [X, W y].
                let y_star: Vec<f64> = (0..n).map(|i| y[i] - lam_hat * wy[i]).collect();
                let wz = weights.lag_mat(z_mat.as_ref())?;
                let z_star = Mat::from_fn(n, k + 1, |i, j| z_mat[(i, j)] - lam_hat * wz[(i, j)]);
                let (delta, _, vcov, resid, scores) =
                    solve_2sls(&y_star, z_star.as_ref(), h_mat.as_ref(), config.robust)?;

                let beta = delta[..k].to_vec();
                let rho_hat = delta[k];
                let mut names = base_names;
                names.push("rho".to_owned());
                let (std_errors, z_stats, p_values, conf_int) =
                    inference_from_vcov(&delta, &vcov, None, config.alpha)?;

                let mut fitted_values = Vec::with_capacity(n);
                for i in 0..n {
                    let mut pred = rho_hat * wy[i];
                    for j in 0..k {
                        pred += x[(i, j)] * beta[j];
                    }
                    fitted_values.push(pred);
                }
                let sigma2 = dot_slice(&resid, &resid) / n_f;
                let pseudo_r_squared = squared_corr(y, &fitted_values);

                Ok(SpatialGmFit {
                    beta,
                    rho: Some(rho_hat),
                    lambda: Some(lam_hat),
                    coefficients: delta,
                    names,
                    std_errors,
                    z_stats,
                    p_values,
                    conf_int,
                    vcov,
                    residuals: resid,
                    fitted_values,
                    sigma2,
                    pseudo_r_squared,
                    method: config.method,
                    robust: config.robust,
                    n_obs: n,
                    alpha: config.alpha,
                    scores,
                })
            }
        }
    }

    /// Fit a Kelejian–Prucha spatial GM model from a Wilkinson–Rogers formula and [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates formula materialization and [`Self::fit`] errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        weights: &SpatialWeights,
        missing: MissingPolicy,
        config: &SpatialGmConfig,
    ) -> SoResult<SpatialGmFit> {
        let dm = Formula::parse(formula)?.materialize(table, missing)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "SpatialGmModel::fit_formula requires a response variable".to_owned(),
            )
        })?;
        let mut cfg = config.clone();
        if cfg.col_names.is_none() {
            cfg.col_names = Some(dm.col_names);
        }
        Self::fit(y_col.as_slice(), dm.x.as_ref(), weights, &cfg)
    }
}

impl SpatialGmFit {
    /// Covariance matrix of `coefficients`.
    #[inline]
    #[must_use]
    pub fn vcov(&self) -> MatRef<'_, f64> {
        self.vcov.as_ref()
    }

    /// Predict responses on `x` (using reduced-form $(I - \hat{\rho} W)^{-1} X\hat{\beta}$
    /// when `rho` is present and `weights` is supplied, or linear predictor $X\hat{\beta}$
    /// for pure error models).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`], or solve errors.
    pub fn predict(
        &self,
        x: MatRef<'_, f64>,
        weights: Option<&SpatialWeights>,
    ) -> SoResult<Vec<f64>> {
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        let k = self.beta.len();
        if x.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "SpatialGmFit::predict x cols".to_owned(),
                expected: k,
                actual: x.ncols(),
            });
        }
        let mut xb = vec![0.0_f64; n];
        for (i, slot) in xb.iter_mut().enumerate().take(n) {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x[(i, j)] * self.beta[j];
            }
            *slot = acc;
        }
        match self.rho {
            Some(rho_val) => {
                let w = weights.ok_or_else(|| {
                    SoError::InvalidInput(
                        "SpatialGmFit::predict requires weights when spatial lag rho is estimated"
                            .to_owned(),
                    )
                })?;
                if w.n() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "SpatialGmFit::predict weights".to_owned(),
                        expected: n,
                        actual: w.n(),
                    });
                }
                let eng = build_logdet_engine(w, LogDetMethod::Auto)?;
                eng.solve_a(w, rho_val, &xb)
            }
            None => Ok(xb),
        }
    }

    /// Export all structural parameters as a composable AutoInfer 2.0 [`EstimateVec`].
    ///
    /// Under `InferenceVcov::Hc0`, this reproduces the exact White / Kelejian–Prucha
    /// heteroskedasticity-robust sandwich covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `sample.n_units() != self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        build_estimate_vec_from_scores(
            sample,
            "SpatialGmModel",
            &self.names,
            &self.coefficients,
            self.scores.as_ref(),
        )
    }

    /// Render a structured [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut meta = vec![
            ("Observations".to_owned(), self.n_obs.to_string()),
            ("Method".to_owned(), format!("{:?}", self.method)),
            ("sigma^2".to_owned(), format!("{:.6}", self.sigma2)),
        ];
        if let Some(r) = self.rho {
            meta.push(("rho".to_owned(), format!("{r:.6}")));
        }
        if let Some(l) = self.lambda {
            meta.push(("lambda (GM)".to_owned(), format!("{l:.6}")));
        }
        build_summary(
            "Spatial GM / 2SLS / GSTSLS Results",
            meta,
            &SummaryInput {
                names: &self.names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.z_stats,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

impl<'a> Predictable<SpatialPredictInput<'a>> for SpatialGmFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &SpatialPredictInput<'a>) -> SoResult<Self::Output> {
        SpatialGmFit::predict(self, input.x, input.weights)
    }
}

impl TabularFit for SpatialGmFit {
    fn model_label(&self) -> String {
        match self.method {
            SpatialGmMethod::Lag2Sls => "Spatial 2SLS".to_owned(),
            SpatialGmMethod::ErrorGm => "GM-Error (KP99)".to_owned(),
            SpatialGmMethod::ErrorGmHet => "GM-Error-Het (KP10)".to_owned(),
            SpatialGmMethod::ComboGstsls => "GSTSLS (KP)".to_owned(),
        }
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        make_coef_rows(
            &self.names,
            &self.coefficients,
            &self.std_errors,
            &self.z_stats,
            &self.p_values,
            &self.conf_int,
        )
    }

    fn vcov_kind(&self) -> VcovKind {
        if self.robust {
            VcovKind::HC0
        } else {
            VcovKind::Homoskedastic
        }
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.coefficients.len() as f64,
            df_resid: (self.n_obs.saturating_sub(self.coefficients.len())) as f64,
            log_likelihood: None,
            aic: None,
            bic: None,
            r_squared: Some(self.pseudo_r_squared),
            adj_r_squared: None,
            converged: true,
            iterations: 1,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_obs),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SpatialGmFit {
    fn param_names(&self) -> &[String] {
        &self.names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }
}

// ---------------------------------------------------------------------------
// Internal helpers: SLX augmentation, KP GM/2SLS, Fisher traces, Impacts, Scores
// ---------------------------------------------------------------------------

fn validate_reg_inputs(
    ctx: &str,
    y: &[f64],
    x: MatRef<'_, f64>,
    weights: &SpatialWeights,
) -> SoResult<(usize, usize)> {
    validate_finite_slice("y", y)?;
    validate_finite_mat("x", x)?;
    let n = weights.n();
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{ctx} y"),
            expected: n,
            actual: y.len(),
        });
    }
    if x.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{ctx} x rows"),
            expected: n,
            actual: x.nrows(),
        });
    }
    let k = x.ncols();
    if k == 0 {
        return Err(SoError::InvalidInput(format!(
            "{ctx} requires at least 1 covariate column"
        )));
    }
    if n <= k + 1 {
        return Err(SoError::InsufficientObservations {
            context: ctx.to_owned(),
            required: k + 2,
            actual: n,
        });
    }
    Ok((n, k))
}

fn build_slx_design(
    x: MatRef<'_, f64>,
    weights: &SpatialWeights,
    base_names: &[String],
) -> SoResult<(Mat<f64>, Vec<String>, Vec<usize>)> {
    let n = x.nrows();
    let k_x = x.ncols();
    let is_const = detect_constant_columns(x);
    let lag_cols: Vec<usize> = (0..k_x).filter(|&j| !is_const[j]).collect();
    if lag_cols.is_empty() {
        return Err(SoError::InvalidInput(
            "SLX / SDM requires at least one non-constant covariate column to spatially lag"
                .to_owned(),
        ));
    }
    let wx = weights.lag_mat(x)?;
    let p = k_x + lag_cols.len();
    let mut z = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        for j in 0..k_x {
            z[(i, j)] = x[(i, j)];
        }
        for (pos, &col_idx) in lag_cols.iter().enumerate() {
            z[(i, k_x + pos)] = wx[(i, col_idx)];
        }
    }
    let mut names = base_names.to_vec();
    for &col_idx in &lag_cols {
        names.push(format!("W_{}", base_names[col_idx]));
    }
    Ok((z, names, lag_cols))
}

fn build_kp_instruments(
    x: MatRef<'_, f64>,
    weights: &SpatialWeights,
    w_lags: usize,
) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let k = x.ncols();
    let is_const = detect_constant_columns(x);
    let non_const: Vec<usize> = (0..k).filter(|&j| !is_const[j]).collect();
    if non_const.is_empty() {
        return Err(SoError::InvalidInput(
            "Spatial 2SLS / GSTSLS requires at least one non-constant covariate for instruments"
                .to_owned(),
        ));
    }
    let m = non_const.len();
    let mut x_nc = Mat::from_fn(n, m, |i, j| x[(i, non_const[j])]);
    let mut lag_blocks: Vec<Mat<f64>> = Vec::with_capacity(w_lags);
    for _ in 0..w_lags {
        x_nc = weights.lag_mat(x_nc.as_ref())?;
        lag_blocks.push(x_nc.clone());
    }
    let total_cols = k + w_lags * m;
    let mut h = Mat::<f64>::zeros(n, total_cols);
    for i in 0..n {
        for j in 0..k {
            h[(i, j)] = x[(i, j)];
        }
        for (b_idx, block) in lag_blocks.iter().enumerate() {
            for j in 0..m {
                h[(i, k + b_idx * m + j)] = block[(i, j)];
            }
        }
    }
    Ok(h)
}

type TwoSlsOutput = (Vec<f64>, Mat<f64>, Mat<f64>, Vec<f64>, Mat<f64>);

fn solve_2sls(
    y: &[f64],
    z: MatRef<'_, f64>,
    h: MatRef<'_, f64>,
    robust: bool,
) -> SoResult<TwoSlsOutput> {
    let n = y.len();
    let p = z.ncols();
    let qr_h = ColPivQrSolver::factor(h, None)?;
    if qr_h.rank() < p {
        return Err(SoError::SingularMatrix(format!(
            "Spatial 2SLS: instrument matrix H has rank {} < {p} regressors",
            qr_h.rank()
        )));
    }
    // Project Z onto span(H): Z_hat = H (H^T H)^+ H^T Z
    let coef_z = qr_h.solve_ls_mat(z)?;
    let mut z_hat = Mat::<f64>::zeros(n, p);
    let q_cols = h.ncols();
    for i in 0..n {
        for c in 0..p {
            let mut acc = 0.0_f64;
            for r in 0..q_cols {
                acc += h[(i, r)] * coef_z[(r, c)];
            }
            z_hat[(i, c)] = acc;
        }
    }
    let qr_zhat = ColPivQrSolver::factor(z_hat.as_ref(), None)?;
    if qr_zhat.rank() < p {
        return Err(SoError::SingularMatrix(
            "Spatial 2SLS: projected regressors Z_hat are rank-deficient".to_owned(),
        ));
    }
    let delta = qr_zhat.solve_ls(ColRef::from_slice(y))?.as_slice().to_vec();
    let ztz_inv = qr_zhat.xtx_pinv()?;

    // Structural residual u = y - Z delta (using ORIGINAL Z, not Z_hat!).
    let mut resid = Vec::with_capacity(n);
    for i in 0..n {
        let mut pred = 0.0_f64;
        for j in 0..p {
            pred += z[(i, j)] * delta[j];
        }
        resid.push(y[i] - pred);
    }
    let sigma2 = dot_slice(&resid, &resid) / (n as f64);
    let (vcov, scores) = linear_vcov_and_scores(z_hat.as_ref(), &ztz_inv, &resid, sigma2, robust);
    Ok((delta, z_hat, vcov, resid, scores))
}

fn linear_vcov_and_scores(
    design: MatRef<'_, f64>,
    xtx_inv: &Mat<f64>,
    resid: &[f64],
    sigma2: f64,
    robust: bool,
) -> (Mat<f64>, Mat<f64>) {
    let n = design.nrows();
    let p = design.ncols();
    let mut scores = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        let ei = resid[i];
        for a in 0..p {
            let mut acc = 0.0_f64;
            for b in 0..p {
                acc += xtx_inv[(a, b)] * design[(i, b)];
            }
            scores[(i, a)] = acc * ei;
        }
    }
    let vcov = if robust {
        let mut v = Mat::<f64>::zeros(p, p);
        for i in 0..n {
            for a in 0..p {
                let sa = scores[(i, a)];
                for b in a..p {
                    v[(a, b)] += sa * scores[(i, b)];
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                v[(a, b)] = v[(b, a)];
            }
        }
        v
    } else {
        Mat::from_fn(p, p, |a, b| sigma2 * xtx_inv[(a, b)])
    };
    (vcov, scores)
}

/// Kelejian & Prucha (1999) homoskedastic 3x3 nonlinear GM estimator for $\lambda$.
fn kp_1999_hom_lambda(u: &[f64], weights: &SpatialWeights) -> SoResult<f64> {
    let n_f = u.len() as f64;
    let wu = weights.lag(u)?;
    let w2u = weights.lag(&wu)?;
    let tw = weights.trace_wtw() / n_f;

    let uu = dot_slice(u, u) / n_f;
    let u_wu = dot_slice(u, &wu) / n_f;
    let wu_wu = dot_slice(&wu, &wu) / n_f;
    let u_w2u = dot_slice(u, &w2u) / n_f;
    let wu_w2u = dot_slice(&wu, &w2u) / n_f;
    let w2u_w2u = dot_slice(&w2u, &w2u) / n_f;

    // G_n [lam, lam^2, sigma^2]^T = g_n
    let g00 = 2.0 * u_wu;
    let g01 = -wu_wu;
    let g10 = 2.0 * wu_w2u;
    let g11 = -w2u_w2u;
    let g20 = u_w2u + wu_wu;
    let g21 = -wu_w2u;

    let denom_s2 = 1.0 + tw * tw;
    let eval_obj = |lam: f64| -> f64 {
        let lam2 = lam * lam;
        let a0 = uu - g00 * lam - g01 * lam2;
        let a1 = wu_wu - g10 * lam - g11 * lam2;
        let r2 = g20 * lam + g21 * lam2 - u_wu;
        // Optimal sigma^2(lam) minimizing (sigma^2 - a0)^2 + (tw * sigma^2 - a1)^2
        let s2 = ((a0 + tw * a1) / denom_s2).max(0.0);
        let r0 = s2 - a0;
        let r1 = tw * s2 - a1;
        r0 * r0 + r1 * r1 + r2 * r2
    };

    minimize_1d_global(eval_obj, -0.999, 0.999)
}

/// Arraiz–Drukker–Kelejian–Prucha (2010) heteroskedasticity-robust 2-step optimal GM estimator.
fn kp_2010_het_lambda(u: &[f64], weights: &SpatialWeights) -> SoResult<f64> {
    let n = u.len();
    let n_f = n as f64;
    let wu = weights.lag(u)?;
    let w2u = weights.lag(&wu)?;

    // d_i^{(2)} = sum_k W_{ki}^2 = column i squared norm of W (row i of W^T).
    let mut d2 = vec![0.0_f64; n];
    for (i, slot) in d2.iter_mut().enumerate().take(n) {
        let (_, vals) = weights.t_row_entries(i);
        *slot = vals.iter().map(|&v| v * v).sum();
    }

    let mut sum_d2_u2 = 0.0_f64;
    let mut sum_d2_u_wu = 0.0_f64;
    let mut sum_d2_wu2 = 0.0_f64;
    for i in 0..n {
        sum_d2_u2 += d2[i] * u[i] * u[i];
        sum_d2_u_wu += d2[i] * u[i] * wu[i];
        sum_d2_wu2 += d2[i] * wu[i] * wu[i];
    }

    let g00 = 2.0 * (dot_slice(&w2u, &wu) - sum_d2_u_wu) / n_f;
    let g01 = -(dot_slice(&w2u, &w2u) - sum_d2_wu2) / n_f;
    let g10 = (dot_slice(u, &w2u) + dot_slice(&wu, &wu)) / n_f;
    let g11 = -dot_slice(&w2u, &wu) / n_f;
    let rhs0 = (dot_slice(&wu, &wu) - sum_d2_u2) / n_f;
    let rhs1 = dot_slice(u, &wu) / n_f;

    let moments = |lam: f64| -> [f64; 2] {
        let l2 = lam * lam;
        [g00 * lam + g01 * l2 - rhs0, g10 * lam + g11 * l2 - rhs1]
    };

    // Step 1a: Unweighted GM estimate.
    let lam1 = minimize_1d_global(
        |lam| {
            let m = moments(lam);
            m[0] * m[0] + m[1] * m[1]
        },
        -0.999,
        0.999,
    )?;

    // Step 1b: Assemble exact 2x2 heteroskedasticity-robust Psi in O(n d_bar^2).
    let eps: Vec<f64> = (0..n).map(|i| u[i] - lam1 * wu[i]).collect();
    let eps2: Vec<f64> = eps.iter().map(|&e| e * e).collect();

    let mut psi00 = 0.0_f64;
    let mut psi01 = 0.0_f64;
    let mut psi11 = 0.0_f64;

    let mut vals_a1 = vec![0.0_f64; n];
    let mut marks_a1 = vec![0_u32; n];
    let mut touched_a1: Vec<usize> = Vec::new();
    let mut vals_a2 = vec![0.0_f64; n];
    let mut marks_a2 = vec![0_u32; n];
    let mut touched_a2: Vec<usize> = Vec::new();
    let mut epoch = 0_u32;

    for i in 0..n {
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            marks_a1.fill(0);
            marks_a2.fill(0);
            epoch = 1;
        }
        touched_a1.clear();
        touched_a2.clear();

        // Row i of (A_1 + A_1^T) = 2 * off_diag(W^T W): sum_k W_{ki} W_{kj} for j != i.
        let (t_cols_i, t_vals_i) = weights.t_row_entries(i);
        for (&k, &w_ki) in t_cols_i.iter().zip(t_vals_i.iter()) {
            let (cols_k, vals_k) = weights.row_entries(k);
            for (&j, &w_kj) in cols_k.iter().zip(vals_k.iter()) {
                if j == i {
                    continue;
                }
                let contrib = 2.0 * w_ki * w_kj;
                if marks_a1[j] != epoch {
                    marks_a1[j] = epoch;
                    vals_a1[j] = contrib;
                    touched_a1.push(j);
                } else {
                    vals_a1[j] += contrib;
                }
            }
        }

        // Row i of (A_2 + A_2^T) = off_diag(W + W^T).
        let (cols_i, vals_i) = weights.row_entries(i);
        for (&j, &w_ij) in cols_i.iter().zip(vals_i.iter()) {
            if j == i {
                continue;
            }
            if marks_a2[j] != epoch {
                marks_a2[j] = epoch;
                vals_a2[j] = w_ij;
                touched_a2.push(j);
            } else {
                vals_a2[j] += w_ij;
            }
        }
        for (&j, &w_ji) in t_cols_i.iter().zip(t_vals_i.iter()) {
            if j == i {
                continue;
            }
            if marks_a2[j] != epoch {
                marks_a2[j] = epoch;
                vals_a2[j] = w_ji;
                touched_a2.push(j);
            } else {
                vals_a2[j] += w_ji;
            }
        }

        let e2_i = eps2[i];
        for &j in &touched_a1 {
            let a1 = vals_a1[j];
            let w_ij = e2_i * eps2[j];
            psi00 += a1 * a1 * w_ij;
            if marks_a2[j] == epoch {
                psi01 += a1 * vals_a2[j] * w_ij;
            }
        }
        for &j in &touched_a2 {
            let a2 = vals_a2[j];
            psi11 += a2 * a2 * e2_i * eps2[j];
        }
    }

    let inv_2n = 1.0 / (2.0 * n_f);
    psi00 *= inv_2n;
    psi01 *= inv_2n;
    psi11 *= inv_2n;

    let det = psi00 * psi11 - psi01 * psi01;
    if det <= 1e-18 * (psi00 * psi11).max(1e-30) || !det.is_finite() {
        return Ok(lam1);
    }
    let w00 = psi11 / det;
    let w01 = -psi01 / det;
    let w11 = psi00 / det;

    minimize_1d_global(
        |lam| {
            let m = moments(lam);
            w00 * m[0] * m[0] + 2.0 * w01 * m[0] * m[1] + w11 * m[1] * m[1]
        },
        -0.999,
        0.999,
    )
}

/// Global 1D minimization on `[lo, hi]` using a coarse grid scan + Brent refinement around
/// every local minimum (guarantees finding the true global minimum of quartic GM objectives).
fn minimize_1d_global<F: Fn(f64) -> f64>(f: F, lo: f64, hi: f64) -> SoResult<f64> {
    let steps = 40usize;
    let h = (hi - lo) / (steps as f64);
    let mut best_x = lo;
    let mut best_f = f(lo);
    let mut grid_vals = Vec::with_capacity(steps + 1);
    for s in 0..=steps {
        let x = lo + (s as f64) * h;
        let v = f(x);
        grid_vals.push((x, v));
        if v < best_f {
            best_f = v;
            best_x = x;
        }
    }

    for s in 1..steps {
        if grid_vals[s].1 <= grid_vals[s - 1].1 && grid_vals[s].1 <= grid_vals[s + 1].1 {
            let a = grid_vals[s - 1].0;
            let b = grid_vals[s + 1].0;
            if let Ok((x_opt, f_opt)) = brent_min_try(|x| Ok(f(x)), a, b, 1e-10, 100)
                && f_opt < best_f
            {
                best_f = f_opt;
                best_x = x_opt;
            }
        }
    }
    Ok(best_x)
}

struct SemGramBlocks {
    k: usize,
    xtx: Mat<f64>,
    xtxl_sym: Mat<f64>,
    xltxl: Mat<f64>,
    xty: Vec<f64>,
    xtyl_plus_xlty: Vec<f64>,
    xltyl: Vec<f64>,
    yty: f64,
    ytyl: f64,
    yltyl: f64,
}

impl SemGramBlocks {
    fn compute(x: MatRef<'_, f64>, wx: MatRef<'_, f64>, y: &[f64], wy: &[f64]) -> Self {
        let n = x.nrows();
        let k = x.ncols();
        let mut xtx = Mat::<f64>::zeros(k, k);
        let mut xtxl_sym = Mat::<f64>::zeros(k, k);
        let mut xltxl = Mat::<f64>::zeros(k, k);
        let mut xty = vec![0.0_f64; k];
        let mut xtyl_plus_xlty = vec![0.0_f64; k];
        let mut xltyl = vec![0.0_f64; k];

        for a in 0..k {
            for b in a..k {
                let mut g0 = 0.0_f64;
                let mut g1 = 0.0_f64;
                let mut g2 = 0.0_f64;
                for i in 0..n {
                    let xa = x[(i, a)];
                    let xb = x[(i, b)];
                    let la = wx[(i, a)];
                    let lb = wx[(i, b)];
                    g0 += xa * xb;
                    g1 += xa * lb + la * xb;
                    g2 += la * lb;
                }
                xtx[(a, b)] = g0;
                xtx[(b, a)] = g0;
                xtxl_sym[(a, b)] = g1;
                xtxl_sym[(b, a)] = g1;
                xltxl[(a, b)] = g2;
                xltxl[(b, a)] = g2;
            }
            let mut b0 = 0.0_f64;
            let mut b1 = 0.0_f64;
            let mut b2 = 0.0_f64;
            for i in 0..n {
                b0 += x[(i, a)] * y[i];
                b1 += x[(i, a)] * wy[i] + wx[(i, a)] * y[i];
                b2 += wx[(i, a)] * wy[i];
            }
            xty[a] = b0;
            xtyl_plus_xlty[a] = b1;
            xltyl[a] = b2;
        }
        Self {
            k,
            xtx,
            xtxl_sym,
            xltxl,
            xty,
            xtyl_plus_xlty,
            xltyl,
            yty: dot_slice(y, y),
            ytyl: dot_slice(y, wy),
            yltyl: dot_slice(wy, wy),
        }
    }

    fn eval_sse(&self, lam: f64) -> SoResult<f64> {
        let lam2 = lam * lam;
        let g = Mat::from_fn(self.k, self.k, |a, b| {
            self.xtx[(a, b)] - lam * self.xtxl_sym[(a, b)] + lam2 * self.xltxl[(a, b)]
        });
        let rhs: Vec<f64> = (0..self.k)
            .map(|a| self.xty[a] - lam * self.xtyl_plus_xlty[a] + lam2 * self.xltyl[a])
            .collect();
        let chol = CholeskySolver::factor(g.as_ref())?;
        let beta = chol.solve(ColRef::from_slice(&rhs))?;
        let ystar_sq = self.yty - 2.0 * lam * self.ytyl + lam2 * self.yltyl;
        let quad = dot_slice(beta.as_slice(), &rhs);
        Ok(ystar_sq - quad)
    }
}

fn solve_sem_gls_qr(
    x: MatRef<'_, f64>,
    wx: MatRef<'_, f64>,
    y: &[f64],
    wy: &[f64],
    lam: f64,
) -> SoResult<(Vec<f64>, f64)> {
    let n = x.nrows();
    let k = x.ncols();
    let x_star = Mat::from_fn(n, k, |i, j| x[(i, j)] - lam * wx[(i, j)]);
    let y_star: Vec<f64> = (0..n).map(|i| y[i] - lam * wy[i]).collect();
    let qr = ColPivQrSolver::factor(x_star.as_ref(), None)?;
    let beta = qr.solve_ls(ColRef::from_slice(&y_star))?;
    let mut sse = 0.0_f64;
    for i in 0..n {
        let mut pred = 0.0_f64;
        for j in 0..k {
            pred += x_star[(i, j)] * beta[j];
        }
        let r = y_star[i] - pred;
        sse += r * r;
    }
    Ok((beta.as_slice().to_vec(), sse))
}

/// Compute $(t_1, t_2) = (\operatorname{tr}(G), \operatorname{tr}(G^2 + G^\top G))$ where
/// $G = (I - \rho W)^{-1} W$. Exact dense when $N \le 1500$, exact $t_1$ + control-variate
/// Hutchinson $t_2$ (bit-exact at $\rho = 0$) when $N > 1500$.
fn compute_g_traces(
    weights: &SpatialWeights,
    engine: &dyn LogDetEngine,
    rho: f64,
    n_probes: usize,
    seed: u64,
) -> SoResult<(f64, f64)> {
    let n = weights.n();
    if n <= 1500 {
        let mut a = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            a[(i, i)] = 1.0;
            let (cols, vals) = weights.row_entries(i);
            for (&j, &wij) in cols.iter().zip(vals.iter()) {
                a[(i, j)] -= rho * wij;
            }
        }
        let w_dense = weights.to_dense()?;
        let g = LuSolver::factor(a.as_ref())?.solve_mat(w_dense.as_ref())?;
        let mut t1 = 0.0_f64;
        let mut t2 = 0.0_f64;
        for i in 0..n {
            t1 += g[(i, i)];
            for j in 0..n {
                let gij = g[(i, j)];
                t2 += gij * g[(j, i)] + gij * gij;
            }
        }
        return Ok((t1, t2));
    }

    // Sparse path (N > 1500): exact t1 from engine, control-variate Hutchinson for t2 on Delta = G - W.
    let (_, dld) = engine.log_det_and_deriv(rho)?;
    let t1 = -dld;
    let base_frob = weights.trace_wtw();
    let base_sq = weights.trace_w2();
    if rho.abs() <= 1e-15 {
        return Ok((t1, base_frob + base_sq));
    }

    let mut rng = SoRng::seed(seed ^ 0x4649_5348_4552);
    let mut sum_frob = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut v = vec![0.0_f64; n];
    for _ in 0..n_probes {
        for slot in &mut v {
            *slot = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
        }
        let wv = weights.lag(&v)?;
        let wtv = weights.lag_transpose(&v)?;
        let w2v = weights.lag(&wv)?;
        // Delta v = rho * A^{-1} W^2 v
        let mut dv = engine.solve_a(weights, rho, &w2v)?;
        for x in &mut dv {
            *x *= rho;
        }
        // Delta^T v = rho * (W^T)^2 (A^T)^{-1} v
        let at_inv_v = engine.solve_a_transpose(weights, rho, &v)?;
        let wt_at = weights.lag_transpose(&at_inv_v)?;
        let mut dtv = weights.lag_transpose(&wt_at)?;
        for x in &mut dtv {
            *x *= rho;
        }
        sum_frob += 2.0 * dot_slice(&wv, &dv) + dot_slice(&dv, &dv);
        sum_sq += dot_slice(&wv, &dtv) + dot_slice(&wtv, &dv) + dot_slice(&dtv, &dv);
    }
    let inv_m = 1.0 / (n_probes as f64);
    let t2 = base_frob + base_sq + (sum_frob + sum_sq) * inv_m;
    Ok((t1, t2))
}

struct SacEvalResult {
    neg_ll: f64,
    beta: Vec<f64>,
    residuals: Vec<f64>,
    sigma2: f64,
}

struct SararTraces {
    t1_rho: f64,
    t2_rho: f64,
    t1_lam: f64,
    t2_lam: f64,
    cross: f64,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal SARAR 4-block Fisher trace evaluator"
)]
fn compute_sarar_traces(
    w1: &SpatialWeights,
    w2: &SpatialWeights,
    eng1: &dyn LogDetEngine,
    eng2: &dyn LogDetEngine,
    rho: f64,
    lam: f64,
    n_probes: usize,
    seed: u64,
) -> SoResult<SararTraces> {
    let n = w1.n();
    if n <= 1500 {
        let mut a = Mat::<f64>::zeros(n, n);
        let mut b = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            a[(i, i)] = 1.0;
            b[(i, i)] = 1.0;
            let (c1, v1) = w1.row_entries(i);
            for (&j, &w) in c1.iter().zip(v1.iter()) {
                a[(i, j)] -= rho * w;
            }
            let (c2, v2) = w2.row_entries(i);
            for (&j, &w) in c2.iter().zip(v2.iter()) {
                b[(i, j)] -= lam * w;
            }
        }
        let w1_d = w1.to_dense()?;
        let w2_d = w2.to_dense()?;
        let lu_a = LuSolver::factor(a.as_ref())?;
        let lu_b = LuSolver::factor(b.as_ref())?;
        let a_inv = lu_a.inverse()?;
        let b_inv = lu_b.inverse()?;

        // G_lam = W2 B^{-1}
        let g_lam = so_linalg::mat_mul(w2_d.as_ref(), b_inv.as_ref())?;
        // G_rho = B W1 A^{-1} B^{-1}
        let w1_ainv = so_linalg::mat_mul(w1_d.as_ref(), a_inv.as_ref())?;
        let g_rho = if w1 == w2 {
            w1_ainv
        } else {
            let bw1a = so_linalg::mat_mul(b.as_ref(), w1_ainv.as_ref())?;
            so_linalg::mat_mul(bw1a.as_ref(), b_inv.as_ref())?
        };

        let mut t1_r = 0.0_f64;
        let mut t2_r = 0.0_f64;
        let mut t1_l = 0.0_f64;
        let mut t2_l = 0.0_f64;
        let mut cross = 0.0_f64;
        for i in 0..n {
            t1_r += g_rho[(i, i)];
            t1_l += g_lam[(i, i)];
            for j in 0..n {
                let gr_ij = g_rho[(i, j)];
                let gl_ij = g_lam[(i, j)];
                t2_r += gr_ij * g_rho[(j, i)] + gr_ij * gr_ij;
                t2_l += gl_ij * g_lam[(j, i)] + gl_ij * gl_ij;
                cross += gl_ij * g_rho[(j, i)] + gr_ij * gl_ij;
            }
        }
        return Ok(SararTraces {
            t1_rho: t1_r,
            t2_rho: t2_r,
            t1_lam: t1_l,
            t2_lam: t2_l,
            cross,
        });
    }

    // Large sparse fallback via Hutchinson probes.
    let (t1_r, t2_r) = compute_g_traces(w1, eng1, rho, n_probes, seed)?;
    let (t1_l, t2_l) = compute_g_traces(w2, eng2, lam, n_probes, seed ^ 0x1111)?;
    let mut rng = SoRng::seed(seed ^ 0xC905_514F);
    let mut cross_sum = 0.0_f64;
    let mut v = vec![0.0_f64; n];
    for _ in 0..n_probes {
        for slot in &mut v {
            *slot = if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 };
        }
        // G_rho v = B W1 A^{-1} B^{-1} v, G_lam v = W2 B^{-1} v
        let binv_v = eng2.solve_a(w2, lam, &v)?;
        let gl_v = w2.lag(&binv_v)?;
        let ainv_binv = eng1.solve_a(w1, rho, &binv_v)?;
        let w1_ab = w1.lag(&ainv_binv)?;
        let w2_w1_ab = w2.lag(&w1_ab)?;
        let gr_v: Vec<f64> = (0..n).map(|i| w1_ab[i] - lam * w2_w1_ab[i]).collect();

        // G_lam^T v = (B^T)^{-1} W2^T v
        let w2t_v = w2.lag_transpose(&v)?;
        let glt_v = eng2.solve_a_transpose(w2, lam, &w2t_v)?;
        // tr(G_lam G_rho + G_rho^T G_lam) = E[(G_lam^T v)^T (G_rho v) + (G_rho v)^T (G_lam v)]
        cross_sum += dot_slice(&glt_v, &gr_v) + dot_slice(&gr_v, &gl_v);
    }
    let cross = cross_sum / (n_probes as f64);
    Ok(SararTraces {
        t1_rho: t1_r,
        t2_rho: t2_r,
        t1_lam: t1_l,
        t2_lam: t2_l,
        cross,
    })
}

struct ImpactSpec {
    name: String,
    beta_idx: usize,
    theta_idx: Option<usize>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared LeSage-Pace exact + MC impact simulator across SAR, SDM, and SARAR"
)]
fn compute_lesage_pace_impacts(
    weights: &SpatialWeights,
    log_det_method: LogDetMethod,
    params: &[f64],
    vcov: MatRef<'_, f64>,
    rho_idx: usize,
    rho_bounds: (f64, f64),
    specs: &[ImpactSpec],
    n_sim: usize,
    seed: u64,
    alpha: f64,
) -> SoResult<SpatialImpacts> {
    validate_alpha(alpha)?;
    if n_sim < 2 {
        return Err(SoError::InvalidInput(format!(
            "impacts requires n_sim >= 2, got {n_sim}"
        )));
    }
    let n = weights.n();
    let n_f = n as f64;
    let rho_hat = params[rho_idx];
    let eng = build_logdet_engine(weights, log_det_method)?;

    // Exact point multipliers tau_dir(rho_hat) = (1/n) tr(A^{-1}), tau_lag(rho_hat) = (1/n) tr(A^{-1} W).
    let (inv_diag, tr_g) = eng.inv_diag_and_trace_g(weights, rho_hat)?;
    let tau_dir_hat = inv_diag.iter().sum::<f64>() / n_f;
    let tau_lag_hat = tr_g / n_f;

    // Exact total multipliers via A^{-1} 1 and A^{-1} (W 1).
    let ones = vec![1.0_f64; n];
    let is_row_stochastic =
        !weights.has_islands() && weights.row_sums().iter().all(|&r| (r - 1.0).abs() < 1e-12);
    let (tot_beta_hat, tot_theta_hat) = if is_row_stochastic {
        let inv = 1.0 / (1.0 - rho_hat);
        (inv, inv)
    } else {
        let a_inv_1 = eng.solve_a(weights, rho_hat, &ones)?;
        let w1 = weights.lag(&ones)?;
        let a_inv_w1 = eng.solve_a(weights, rho_hat, &w1)?;
        (
            a_inv_1.iter().sum::<f64>() / n_f,
            a_inv_w1.iter().sum::<f64>() / n_f,
        )
    };

    // Precompute power-series traces t_k = (1/n) tr(W^k) and row-sum series s_k = (1/n) 1^T W^k 1 for k = 0..=30.
    const K_SERIES: usize = 30;
    let mu4 = weights.exact_power_traces_4();
    let mut t_series = vec![0.0_f64; K_SERIES + 2];
    t_series[0] = 1.0;
    for k in 1..=4 {
        t_series[k] = mu4[k] / n_f;
    }
    if n <= 1500
        && let Some(ord) = weights.ord_similarity()
    {
        let mut wt_dense = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for idx in ord.w_tilde_row_ptr[i]..ord.w_tilde_row_ptr[i + 1] {
                wt_dense[(i, ord.w_tilde_col_idx[idx])] = ord.w_tilde_values[idx];
            }
        }
        let eigs = so_linalg::SymEigSolver::eigenvalues_only(wt_dense.as_ref())?;
        let mut pows = eigs.clone();
        for _ in 1..4 {
            for (p_i, &ev) in pows.iter_mut().zip(eigs.iter()) {
                *p_i *= ev;
            }
        }
        for slot in t_series.iter_mut().take(K_SERIES + 2).skip(5) {
            for (p_i, &ev) in pows.iter_mut().zip(eigs.iter()) {
                *p_i *= ev;
            }
            *slot = pows.iter().sum::<f64>() / n_f;
        }
    } else {
        // Deterministic Hutchinson probes for k = 5..=K_SERIES + 1.
        let m_probes = 64usize;
        let mut rng_tr = SoRng::seed(seed ^ 0x1A9C_7700);
        let mut v = vec![0.0_f64; n];
        let mut wv = vec![0.0_f64; n];
        let mut next = vec![0.0_f64; n];
        for _ in 0..m_probes {
            for slot in &mut v {
                *slot = if (rng_tr.next_u32() & 1) == 0 {
                    1.0
                } else {
                    -1.0
                };
            }
            wv.copy_from_slice(&v);
            for (k, slot) in t_series.iter_mut().enumerate().take(K_SERIES + 2).skip(1) {
                weights.lag_unchecked_into(&wv, &mut next);
                std::mem::swap(&mut wv, &mut next);
                if k >= 5 {
                    *slot += dot_slice(&v, &wv) / (n_f * (m_probes as f64));
                }
            }
        }
    }

    let mut s_series = vec![0.0_f64; K_SERIES + 2];
    s_series[0] = 1.0;
    let mut wk_ones = ones;
    let mut next_ones = vec![0.0_f64; n];
    for slot in s_series.iter_mut().take(K_SERIES + 2).skip(1) {
        weights.lag_unchecked_into(&wk_ones, &mut next_ones);
        std::mem::swap(&mut wk_ones, &mut next_ones);
        *slot = wk_ones.iter().sum::<f64>() / n_f;
    }

    // Cholesky of Fisher vcov for multivariate normal parameter draws.
    let chol_v = CholeskySolver::factor(vcov)?;
    let l_mat = chol_v.lower_factor();
    let d_par = params.len();

    let mut rng = SoRng::seed(seed);
    let n_specs = specs.len();
    let mut sim_dir = vec![Vec::with_capacity(n_sim); n_specs];
    let mut sim_ind = vec![Vec::with_capacity(n_sim); n_specs];
    let mut sim_tot = vec![Vec::with_capacity(n_sim); n_specs];

    let mut z_buf = vec![0.0_f64; d_par];
    let mut draw = vec![0.0_f64; d_par];
    let max_attempts = n_sim.saturating_mul(20).max(100);
    let mut accepted = 0usize;
    let mut attempts = 0usize;

    while accepted < n_sim && attempts < max_attempts {
        attempts += 1;
        for slot in &mut z_buf {
            *slot = rng.standard_normal();
        }
        for i in 0..d_par {
            let mut acc = params[i];
            for j in 0..=i {
                acc += l_mat[(i, j)] * z_buf[j];
            }
            draw[i] = acc;
        }
        let r_b = draw[rho_idx];
        if r_b <= rho_bounds.0 + 1e-6 || r_b >= rho_bounds.1 - 1e-6 {
            continue;
        }
        accepted += 1;

        let mut tau_dir_b = 0.0_f64;
        let mut tau_lag_b = 0.0_f64;
        let mut tot_b_b = 0.0_f64;
        let mut tot_t_b = 0.0_f64;
        let mut r_pow = 1.0_f64;
        for k in 0..=K_SERIES {
            tau_dir_b += r_pow * t_series[k];
            tau_lag_b += r_pow * t_series[k + 1];
            if !is_row_stochastic {
                tot_b_b += r_pow * s_series[k];
                tot_t_b += r_pow * s_series[k + 1];
            }
            r_pow *= r_b;
        }
        if is_row_stochastic {
            let inv = 1.0 / (1.0 - r_b);
            tot_b_b = inv;
            tot_t_b = inv;
        }

        for (s_idx, sp) in specs.iter().enumerate() {
            let b_val = draw[sp.beta_idx];
            let t_val = sp.theta_idx.map_or(0.0, |ti| draw[ti]);
            let d_val = b_val * tau_dir_b + t_val * tau_lag_b;
            let tot_val = b_val * tot_b_b + t_val * tot_t_b;
            sim_dir[s_idx].push(d_val);
            sim_tot[s_idx].push(tot_val);
            sim_ind[s_idx].push(tot_val - d_val);
        }
    }

    if accepted < 2 {
        return Err(SoError::NumericalInstability(
            "LeSage-Pace MC simulation failed to draw >= 2 stationary rho samples".to_owned(),
        ));
    }

    let level = 1.0 - alpha;
    let lo_q = 0.5 * alpha;
    let hi_q = 1.0 - lo_q;
    let mut rows = Vec::with_capacity(n_specs);

    for (s_idx, sp) in specs.iter().enumerate() {
        let b_hat = params[sp.beta_idx];
        let t_hat = sp.theta_idx.map_or(0.0, |ti| params[ti]);
        let direct = b_hat * tau_dir_hat + t_hat * tau_lag_hat;
        let total = b_hat * tot_beta_hat + t_hat * tot_theta_hat;
        let indirect = total - direct;

        let (direct_se, direct_z, direct_p, direct_ci) =
            summarize_mc_impact(direct, &mut sim_dir[s_idx], lo_q, hi_q, level)?;
        let (indirect_se, indirect_z, indirect_p, indirect_ci) =
            summarize_mc_impact(indirect, &mut sim_ind[s_idx], lo_q, hi_q, level)?;
        let (total_se, total_z, total_p, total_ci) =
            summarize_mc_impact(total, &mut sim_tot[s_idx], lo_q, hi_q, level)?;

        rows.push(SpatialImpactRow {
            name: sp.name.clone(),
            direct,
            direct_se,
            direct_z,
            direct_p,
            direct_ci,
            indirect,
            indirect_se,
            indirect_z,
            indirect_p,
            indirect_ci,
            total,
            total_se,
            total_z,
            total_p,
            total_ci,
        });
    }

    Ok(SpatialImpacts {
        rows,
        n_sim: accepted,
        alpha,
    })
}

fn summarize_mc_impact(
    point: f64,
    draws: &mut [f64],
    lo_q: f64,
    hi_q: f64,
    level: f64,
) -> SoResult<(f64, f64, f64, ConfInt)> {
    let m = draws.len();
    let m_f = m as f64;
    let mean = draws.iter().sum::<f64>() / m_f;
    let var = draws.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((m - 1) as f64);
    let se = var.max(0.0).sqrt();
    let z = if se > 0.0 {
        point / se
    } else if point == 0.0 {
        0.0
    } else {
        f64::INFINITY.copysign(point)
    };
    let p = if z.is_finite() {
        two_sided_p_value(z, None)?
    } else {
        0.0
    };
    draws.sort_by(f64::total_cmp);
    let lo_idx = ((lo_q * (m_f - 1.0)).floor() as usize).min(m - 1);
    let hi_idx = ((hi_q * (m_f - 1.0)).ceil() as usize).min(m - 1);
    let ci = ConfInt::new(draws[lo_idx], draws[hi_idx], level)?;
    Ok((se, z, p, ci))
}

fn build_estimate_vec_from_scores(
    sample: &Sample,
    stage_label: &str,
    names: &[String],
    values: &[f64],
    scores: MatRef<'_, f64>,
) -> SoResult<EstimateVec> {
    let n = scores.nrows();
    if sample.n_units() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{stage_label}::to_estimate_vec sample"),
            expected: n,
            actual: sample.n_units(),
        });
    }
    let rows = sample.rows();
    let stage = StageIdentity::new();
    let p = values.len();
    let mut ests = Vec::with_capacity(p);
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..p {
        for (i, slot) in col_buf.iter_mut().enumerate().take(n) {
            *slot = scores[(i, j)];
        }
        ests.push(Estimate::from_stage_contributions_two_part(
            &rows,
            &stage,
            stage_label,
            values[j],
            0.0,
            0.0,
            &col_buf,
            names[j].clone(),
        )?);
    }
    EstimateVec::new(ests)?.with_names(names.to_vec())
}

fn make_coef_rows(
    names: &[String],
    estimates: &[f64],
    std_errors: &[f64],
    statistics: &[f64],
    p_values: &[f64],
    conf_int: &[ConfInt],
) -> Vec<CoefficientRow> {
    (0..names.len())
        .map(|j| CoefficientRow {
            name: names[j].clone(),
            estimate: estimates[j],
            std_error: std_errors[j],
            statistic: statistics[j],
            p_value: p_values[j],
            conf_int: conf_int[j],
        })
        .collect()
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn squared_corr(a: &[f64], b: &[f64]) -> f64 {
    if a.len() < 2 || a.len() != b.len() {
        return 0.0;
    }
    let n_f = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n_f;
    let mb = b.iter().sum::<f64>() / n_f;
    let mut cov = 0.0_f64;
    let mut va = 0.0_f64;
    let mut vb = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        let da = ai - ma;
        let db = bi - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va <= 0.0 || vb <= 0.0 {
        0.0
    } else {
        (cov * cov / (va * vb)).clamp(0.0, 1.0)
    }
}
