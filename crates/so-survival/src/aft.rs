//! Parametric Accelerated Failure Time (AFT) survival models and Royston–Parmar (2002)
//! flexible parametric natural-cubic-spline survival models.
//!
//! Supported parametric AFT families (supporting right-, left-, and interval-censored data):
//! - [`AftFamily::Weibull`]
//! - [`AftFamily::Exponential`]
//! - [`AftFamily::LogNormal`]
//! - [`AftFamily::LogLogistic`]
//! - [`AftFamily::GeneralizedGamma`] (Prentice 1974 smooth parameterization matching R `flexsurv`)
//! - [`AftFamily::PiecewiseExponential`] (arbitrary positive knot intervals)
//!
//! Supported Royston–Parmar spline scales (powered by [`so_formula::NaturalSplineBasis`]):
//! - [`RoystonParmarScale::Hazard`] ($\ln H(t \mid x) = s(\ln t; \gamma) + x^\top \beta$)
//! - [`RoystonParmarScale::Odds`] ($\ln\bigl((1 - S(t \mid x)) / S(t \mid x)\bigr) = s(\ln t; \gamma) + x^\top \beta$)
//! - [`RoystonParmarScale::Normal`] ($\Phi^{-1}(1 - S(t \mid x)) = s(\ln t; \gamma) + x^\top \beta$)

use std::f64::consts::{LN_2, PI};

use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    CoefficientRow, ConfInt, FitDiagnostics, MissingPolicy, SoError, SoResult, SummaryTable,
    TableView, TabularFit, VcovKind, WeightKind, Weights, validate_finite_slice,
    validate_non_negative, validate_positive,
};
use so_dist::{ContinuousDist, Exponential, LogLogistic, LogNormal, Weibull};
use so_formula::{DualDesignEval, Formula, FormulaEncoding, NaturalSplineBasis};
use so_infer::{HypothesisTarget, PredictScale, SingleIndexDesign, SingleIndexPredictor};
use so_linalg::vml::vml_ln_into;
use so_linalg::{
    CholeskySolver, Col, ColPivQrSolver, Mat, MatRef, Par, PrevalidatedMat, ProductWorkspace, axpy,
    col_ref_from_slice, inf_norm, invert_symmetric_spd, l2_norm, mat_mul, mat_mul_t, mat_vec_mul,
    mat_vec_mul_into, mat_vec_update, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_bfgs,
    minimize_lbfgs, minimize_lbfgs_b,
};
use so_special::{
    digamma, expit, gammainc, gammaincc, gammaincinv, lgamma, log_ndtr, log_norm_sf, logsubexp,
    norm_ppf, norm_sf, softplus,
};

use crate::cox::{
    compute_lin_wei_vcov, count_active_clusters, default_survival_missing,
    extract_duration_column_lossless_kept, extract_event_column_kept,
    materialize_raw_survival_design, materialize_raw_survival_dual_design, prepare_typed_weights,
    validate_formula_lossless_i64_excluding,
};
use crate::nonparametric::KaplanMeier;
use crate::utils::{
    HALF_LN_2PI, SummarySpec, build_summary_table, build_wald_inference, check_design_full_rank,
    equilibrate_design, log_norm_cdf_deriv, log_norm_sf_deriv, resolve_col_names, serde_mat,
    std_errors_from_vcov, symmetrize, validate_alpha, validate_design_survival, vcov_is_full_rank,
};

/// Map equilibrated parameters and covariance back to original covariate coordinates via
/// exact affine Jacobian $\theta = J \tilde\theta$, $V = J \tilde V J^\top$.
///
/// `intercept_sign` is `-1.0` when the linear predictor is $\beta_0 + x^\top \beta$
/// (location-scale AFT and Royston–Parmar) and `+1.0` when the log-hazard is
/// $\alpha_m - x^\top \beta$ (`PiecewiseExponential`).
#[allow(
    clippy::too_many_arguments,
    reason = "internal affine unscaling helper takes parameter vector, vcov, layout offsets, sign, and scaling vectors"
)]
fn unscale_affine_params_vcov(
    theta_eq: &[f64],
    vcov_eq: MatRef<'_, f64>,
    intercept_indices: &[usize],
    beta_offset: usize,
    intercept_sign: f64,
    centers: &[f64],
    scales: &[f64],
) -> SoResult<(Vec<f64>, Mat<f64>)> {
    let d = theta_eq.len();
    let p = scales.len();
    let mut jac = Mat::<f64>::identity(d, d);
    for j in 0..p {
        let inv_s = 1.0 / scales[j];
        jac[(beta_offset + j, beta_offset + j)] = inv_s;
        for &idx in intercept_indices {
            jac[(idx, beta_offset + j)] = intercept_sign * centers[j] * inv_s;
        }
    }
    let theta = mat_vec_mul(jac.as_ref(), theta_eq)?;
    let tmp = mat_mul(jac.as_ref(), vcov_eq)?;
    let mut vcov = mat_mul_t(tmp.as_ref(), jac.as_ref())?;
    symmetrize(&mut vcov)?;
    if validate_finite_slice("theta", &theta).is_err()
        || validate_finite_mat("vcov", vcov.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "affine parameter/covariance unscaling overflowed f64".to_owned(),
        ));
    }
    Ok((theta, vcov))
}

/// Parametric Accelerated Failure Time (AFT) distribution family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AftFamily {
    /// Weibull AFT ($\ln T = \mu + \sigma \varepsilon$, $\varepsilon \sim \mathrm{ExtremeValueMin}$,
    /// shape $k = 1/\sigma$, scale $\lambda = e^\mu$).
    Weibull,
    /// Exponential AFT (Weibull with $\sigma \equiv 1$ fixed, rate $\lambda = e^{-\mu}$).
    Exponential,
    /// Log-Normal AFT ($\ln T \sim \mathcal{N}(\mu, \sigma^2)$).
    LogNormal,
    /// Log-Logistic (Fisk) AFT ($\ln T = \mu + \sigma \varepsilon$, $\varepsilon \sim \mathrm{Logistic}(0, 1)$,
    /// shape $\beta = 1/\sigma$, scale $\alpha = e^\mu$).
    LogLogistic,
    /// Generalized Gamma AFT in Prentice's (1974) smooth unconstrained shape parameterization
    /// $(\mu, \sigma > 0, q \in \mathbb{R})$ matching R `flexsurv::flexsurvreg(dist = "gengamma")`.
    /// Smoothly nests Weibull ($q = 1$), Log-Normal ($q = 0$), and Gamma ($q = \sigma$).
    GeneralizedGamma,
    /// Piecewise-Exponential AFT/PH model with constant baseline hazards $\exp(\alpha_m)$ on
    /// intervals partitioned by strictly increasing positive `knots` and acceleration factor
    /// $h(t \mid x) = \exp(\alpha_{m(t)} - x^\top \beta)$.
    PiecewiseExponential {
        /// Strictly increasing positive interval boundaries $0 < \kappa_1 < \dots < \kappa_{M-1}$.
        knots: Vec<f64>,
    },
}

impl AftFamily {
    fn validate(&self) -> SoResult<()> {
        if let Self::PiecewiseExponential { knots } = self {
            validate_finite_slice("PiecewiseExponential::knots", knots)?;
            for (idx, &k) in knots.iter().enumerate() {
                if k <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "PiecewiseExponential knot[{idx}] must be strictly positive, got {k}"
                    )));
                }
                if idx > 0 && k <= knots[idx - 1] {
                    return Err(SoError::InvalidInput(format!(
                        "PiecewiseExponential knots must be strictly increasing, got {} after {}",
                        k,
                        knots[idx - 1]
                    )));
                }
            }
        }
        Ok(())
    }

    fn display_name(&self) -> &'static str {
        match self {
            Self::Weibull => "Weibull AFT",
            Self::Exponential => "Exponential AFT",
            Self::LogNormal => "Log-Normal AFT",
            Self::LogLogistic => "Log-Logistic AFT",
            Self::GeneralizedGamma => "Generalized Gamma AFT (Prentice)",
            Self::PiecewiseExponential { .. } => "Piecewise-Exponential AFT",
        }
    }
}

/// Configuration for [`AftModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AftConfig {
    /// Include an intercept $\beta_0$ in location $\mu_i = \beta_0 + x_i^\top \beta$
    /// (default `true`; ignored by `PiecewiseExponential` whose interval hazards absorb the baseline).
    pub fit_intercept: bool,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`; default `Uniform`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; explicit default `Raise`, refuses `Propagate`).
    #[serde(default = "default_survival_missing")]
    pub missing: MissingPolicy,
    /// Use Huber–White / cluster-robust sandwich SEs as primary SEs (required for `Weights::Sampling`,
    /// automatically `true` when `clusters` is set).
    #[serde(default)]
    pub robust: bool,
    /// Optional cluster identifiers of length `n` for cluster-robust sandwich SEs.
    #[serde(default)]
    pub clusters: Option<Vec<usize>>,
    /// Optional $L_2$ ridge stabilization $\lambda \ge 0$ on covariate slopes $\beta$ (default `0.0`).
    pub ridge: f64,
    /// Continuous optimizer convergence configuration.
    pub optim: OptimConfig,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional covariate column names (length `x.ncols()`).
    pub col_names: Option<Vec<String>>,
}

impl Default for AftConfig {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
            robust: false,
            clusters: None,
            ridge: 0.0,
            optim: OptimConfig {
                max_iter: 500,
                grad_tol: 1e-8,
                f_tol: 1e-13,
                x_tol: 1e-13,
            },
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl AftConfig {
    /// Set whether to include an automatic intercept term.
    #[must_use]
    pub fn with_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    /// Attach typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set the missing-value policy (`MissingPolicy::Raise` or `MissingPolicy::Omit`).
    #[must_use]
    pub fn with_missing(mut self, missing: MissingPolicy) -> Self {
        self.missing = missing;
        self
    }

    /// Enable or disable Huber–White robust sandwich SEs.
    #[must_use]
    pub fn with_robust(mut self, robust: bool) -> Self {
        self.robust = robust;
        self
    }

    /// Attach cluster identifiers (automatically enables cluster-robust sandwich SEs).
    #[must_use]
    pub fn with_clusters(mut self, clusters: &[usize]) -> Self {
        self.clusters = Some(clusters.to_vec());
        self.robust = true;
        self
    }

    /// Set custom covariate column names.
    #[must_use]
    pub fn with_col_names(mut self, col_names: Vec<String>) -> Self {
        self.col_names = Some(col_names);
        self
    }

    /// Set $L_2$ ridge penalty strength $\lambda \ge 0$.
    #[must_use]
    pub fn with_ridge(mut self, ridge: f64) -> Self {
        self.ridge = ridge;
        self
    }

    fn validate_aux_lengths(&self, n: usize) -> SoResult<()> {
        if let Some(ref clusters) = self.clusters
            && clusters.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "AftConfig::clusters".to_owned(),
                expected: n,
                actual: clusters.len(),
            });
        }
        if let Some(w_raw) = self.weights.as_slice()
            && w_raw.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "AftConfig::weights".to_owned(),
                expected: n,
                actual: w_raw.len(),
            });
        }
        Ok(())
    }

    fn validate(&self, n: usize) -> SoResult<()> {
        self.missing.validate_for_estimation("AftConfig")?;
        validate_alpha(self.alpha)?;
        validate_non_negative("AftConfig::ridge", self.ridge)?;
        self.optim.validate()?;
        self.validate_aux_lengths(n)?;
        self.weights.validate_len(n)?;
        Ok(())
    }
}

fn subset_aft_config(config: &AftConfig, kept_rows: &[usize], n_raw: usize) -> SoResult<AftConfig> {
    config.validate_aux_lengths(n_raw)?;
    let mut out = config.clone();
    if let Some(ref clusters) = config.clusters {
        out.clusters = Some(kept_rows.iter().map(|&r| clusters[r]).collect());
    }
    out.weights = config.weights.select_rows(kept_rows)?;
    out.missing = MissingPolicy::Raise;
    Ok(out)
}

/// Internal censoring representation supporting exact, right-, left-, and interval-censored lifetimes.
#[derive(Debug, Clone, Copy)]
enum CensorObs {
    Exact(f64),
    Right(f64),
    Left(f64),
    Interval(f64, f64),
}

/// Fitted parametric Accelerated Failure Time model returned by [`AftModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AftFit {
    /// Parametric AFT family fitted.
    pub family: AftFamily,
    /// Estimated covariate slope coefficients $\hat{\beta} \in \mathbb{R}^p$ (positive = longer survival).
    pub coefficients: Vec<f64>,
    /// Estimated baseline intercept $\hat{\beta}_0$ when `fit_intercept == true` (except `PiecewiseExponential`).
    pub intercept: Option<f64>,
    /// Scale parameter $\hat{\sigma} > 0$ (`1.0` for `Exponential` and `PiecewiseExponential`).
    pub scale: f64,
    /// Log-scale parameter $\ln \hat{\sigma}$.
    pub log_scale: f64,
    /// Prentice (1974) shape parameter $\hat{q} \in \mathbb{R}$ for `GeneralizedGamma` (`None` otherwise).
    pub shape: Option<f64>,
    /// Interval log baseline hazards $\hat{\alpha}_1, \dots, \hat{\alpha}_M$ for `PiecewiseExponential`.
    pub piecewise_log_hazards: Option<Vec<f64>>,
    /// Full parameter covariance matrix $\widehat{\mathrm{Cov}}(\hat{\theta})$ in optimization parameter order:
    /// `[intercept?, beta..., log_sigma?, q?]` (or `[alpha_1..alpha_M, beta...]` for `PiecewiseExponential`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Names of all estimated parameters matching rows/columns of `vcov`.
    pub param_names: Vec<String>,
    /// All estimated parameters matching `param_names`.
    pub params: Vec<f64>,
    /// Standard errors for `params`.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics for `params`.
    pub z_values: Vec<f64>,
    /// Two-sided Wald p-values for `params`.
    pub p_values: Vec<f64>,
    /// Confidence intervals for `params`.
    pub conf_int: Vec<ConfInt>,
    /// Maximized unpenalized log-likelihood $\ell(\hat{\theta})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\mathrm{AIC} = -2 \ell + 2 k$.
    pub aic: f64,
    /// Bayesian Information Criterion $\mathrm{BIC} = -2 \ell + k \ln n$.
    pub bic: f64,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of exact uncensored events (weighted count under `Frequency`, active count otherwise).
    pub n_events: usize,
    /// Whether `vcov` and `std_errors` reflect Huber–White / cluster-robust sandwich SEs.
    #[serde(default)]
    pub robust: bool,
    /// Number of active positive-weight clusters when cluster-robust SEs were requested (`None` if unclustered).
    #[serde(default)]
    pub n_clusters: Option<usize>,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Active positive-weight observation count ($|\{i : w_i > 0\}|$).
    #[serde(default)]
    pub n_active: usize,
    /// Effective degrees-of-freedom sample size ($N_f$ for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Whether the optimizer converged cleanly.
    pub converged: bool,
    /// Number of optimizer iterations completed.
    pub iterations: usize,
    /// Covariate column names (length `p`).
    pub col_names: Vec<String>,
    /// Significance level $\alpha$.
    pub alpha: f64,
    /// Fitted formula encoding when constructed via [`AftModel::fit_formula`].
    #[serde(default)]
    pub encoding: Option<FormulaEncoding>,
}

/// Parametric Accelerated Failure Time survival model namespace.
#[derive(Debug, Clone, Copy, Default)]
pub struct AftModel;

// ============================================================================
// Location-Scale Error Distribution Kernels (Log-PDF, Log-SF, Log-CDF & Exact Gradients)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum LocScaleKind {
    Weibull,
    Exponential,
    LogNormal,
    LogLogistic,
    GeneralizedGamma,
}

/// Compute `(log_f, d/dz log_f)` for standard error variable $\varepsilon$ at standardized residual `z`.
fn std_log_pdf_and_deriv(kind: LocScaleKind, z: f64, q: f64) -> SoResult<(f64, f64)> {
    match kind {
        LocScaleKind::Weibull | LocScaleKind::Exponential => {
            if z > 500.0 {
                return Err(SoError::NumericalInstability(
                    "Weibull standardized residual overflowed exp(z)".to_owned(),
                ));
            }
            let ez = z.exp();
            Ok((z - ez, 1.0 - ez))
        }
        LocScaleKind::LogNormal => Ok((-HALF_LN_2PI - 0.5 * z * z, -z)),
        LocScaleKind::LogLogistic => {
            let lf = -softplus(z) - softplus(-z);
            let gf = 1.0 - 2.0 * expit(z);
            Ok((lf, gf))
        }
        LocScaleKind::GeneralizedGamma => gengamma_log_pdf_and_deriv(z, q),
    }
}

/// Compute `(log_sf, d/dz log_sf)` for standard error variable $\varepsilon$ at `z`.
fn std_log_sf_and_deriv(kind: LocScaleKind, z: f64, q: f64) -> SoResult<(f64, f64)> {
    match kind {
        LocScaleKind::Weibull | LocScaleKind::Exponential => {
            if z > 500.0 {
                return Err(SoError::NumericalInstability(
                    "Weibull survival residual overflowed exp(z)".to_owned(),
                ));
            }
            let ez = z.exp();
            Ok((-ez, -ez))
        }
        LocScaleKind::LogNormal => Ok((log_norm_sf(z), log_norm_sf_deriv(z))),
        LocScaleKind::LogLogistic => Ok((-softplus(z), -expit(z))),
        LocScaleKind::GeneralizedGamma => {
            if q < 0.0 && q * z > 40.0 {
                return Ok((0.0, 0.0));
            }
            let ls = gengamma_log_sf(z, q)?;
            let (lf, _) = gengamma_log_pdf_and_deriv(z, q)?;
            let gs = if (lf - ls) > 500.0 {
                return Err(SoError::NumericalInstability(
                    "GeneralizedGamma hazard ratio overflowed".to_owned(),
                ));
            } else {
                -(lf - ls).exp()
            };
            Ok((ls, gs))
        }
    }
}

/// Compute `(log_cdf, d/dz log_cdf)` for standard error variable $\varepsilon$ at `z`.
fn std_log_cdf_and_deriv(kind: LocScaleKind, z: f64, q: f64) -> SoResult<(f64, f64)> {
    match kind {
        LocScaleKind::Weibull | LocScaleKind::Exponential => {
            if z > 500.0 {
                return Err(SoError::NumericalInstability(
                    "Weibull CDF residual overflowed exp(z)".to_owned(),
                ));
            }
            let ez = z.exp();
            let lc = if z < -30.0 {
                z - 0.5 * ez
            } else if ez > 50.0 {
                0.0
            } else {
                (-(-ez).exp_m1()).ln()
            };
            let gc = if ez < 1e-7 {
                1.0 - 0.5 * ez + (ez * ez) / 12.0
            } else if ez > 50.0 {
                0.0
            } else {
                ez / ez.exp_m1()
            };
            Ok((lc, gc))
        }
        LocScaleKind::LogNormal => Ok((log_ndtr(z), log_norm_cdf_deriv(z))),
        LocScaleKind::LogLogistic => Ok((-softplus(-z), expit(-z))),
        LocScaleKind::GeneralizedGamma => {
            if q > 0.0 && q * z > 40.0 {
                return Ok((0.0, 0.0));
            }
            let lc = gengamma_log_cdf(z, q)?;
            let (lf, _) = gengamma_log_pdf_and_deriv(z, q)?;
            let gc = if (lf - lc) > 500.0 {
                return Err(SoError::NumericalInstability(
                    "GeneralizedGamma reverse hazard overflowed".to_owned(),
                ));
            } else {
                (lf - lc).exp()
            };
            Ok((lc, gc))
        }
    }
}

/// Temme uniform asymptotic polynomials $d_0(\eta) \dots d_4(\eta)$ for smooth
/// Generalized Gamma survival/CDF evaluation across $q \to 0$ (Log-Normal limit).
const GG_TEMME_D0: [f64; 14] = [
    -0.3333333333333333,
    0.08333333333333333,
    -0.014814814814814815,
    0.0011574074074074073,
    0.0003527336860670194,
    -0.0001787551440329218,
    3.919263178522438e-5,
    -2.185448510679992e-6,
    -1.85406221071516e-6,
    8.296711340953087e-7,
    -1.7665952736826078e-7,
    6.707853543401498e-9,
    1.0261809784240309e-8,
    -4.382036018453353e-9,
];
const GG_TEMME_D1: [f64; 12] = [
    -0.02962962962962963,
    0.003472222222222222,
    0.0014109347442680777,
    -0.000893775720164609,
    0.00023515579071134627,
    -1.5298139574759944e-5,
    -1.483249768572128e-5,
    7.467040206857778e-6,
    -1.766595273682608e-6,
    7.378638897741648e-8,
    1.231417174108837e-7,
    -5.696646823989359e-8,
];
const GG_TEMME_D2: [f64; 10] = [
    0.0028218694885361554,
    -0.0026813271604938273,
    0.0009406231628453851,
    -7.649069787379973e-5,
    -8.899498611432768e-5,
    5.226928144800444e-5,
    -1.4132762189460864e-5,
    6.640775007967483e-7,
    1.231417174108837e-6,
    -6.266311506388295e-7,
];
const GG_TEMME_D3: [f64; 8] = [
    0.0018812463256907702,
    -0.00022947209362139917,
    -0.0003559799444573107,
    0.0002613464072400222,
    -8.479657313676519e-5,
    4.6485425055772385e-6,
    9.851337392870696e-6,
    -5.639680355749465e-6,
];
const GG_TEMME_D4: [f64; 6] = [
    -0.0007119598889146215,
    0.0007840392217200666,
    -0.00033918629254706074,
    2.3242712527886193e-5,
    5.9108024357224175e-5,
    -3.947776249024626e-5,
];

/// Evaluate polynomial $\sum_i c_i x^i$ via Horner's scheme.
#[inline]
fn horner_eval(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Cancellation-free Prentice Generalized Gamma log-normalizing constant
/// $\ln C(q) = \ln|q| + k\ln k - k - \ln\Gamma(k)$ ($k = 1/q^2$) and its exact
/// derivative $\frac{d}{dq} \ln C(q)$.
///
/// Uses the exact Bernoulli–Stirling series whenever $k \ge 10$ ($|q| \le 1/\sqrt{10}$)
/// to eliminate catastrophic cancellation as $q \to 0$.
fn gengamma_log_const_and_dq(q: f64) -> (f64, f64) {
    let q2 = q * q;
    // q^2 <= 0.1 <=> k = 1 / q^2 >= 10
    if q2 <= 0.1 {
        let q4 = q2 * q2;
        let stirling = q2
            * (-1.0 / 12.0
                + q4 * (1.0 / 360.0
                    + q4 * (-1.0 / 1260.0
                        + q4 * (1.0 / 1680.0 + q4 * (-1.0 / 1188.0 + q4 * (691.0 / 360_360.0))))));
        let d_stirling = q
            * (-1.0 / 6.0
                + q4 * (1.0 / 60.0
                    + q4 * (-1.0 / 126.0
                        + q4 * (1.0 / 120.0 + q4 * (-1.0 / 66.0 + q4 * (691.0 / 16_380.0))))));
        return (-HALF_LN_2PI + stirling, d_stirling);
    }
    let aq = q.abs();
    let k = 1.0 / q2;
    let ln_k = k.ln();
    if k < 1.0 {
        // Shift recurrence: lgamma(k) = lgamma(k + 1) - ln(k), digamma(k) = digamma(k + 1) - 1/k
        let lc = -aq.ln() + k * ln_k - k - lgamma(k + 1.0);
        let dlc = (-1.0 - 2.0 * k * (ln_k - digamma(k + 1.0))) / q;
        (lc, dlc)
    } else {
        let lc = aq.ln() + k * ln_k - k - lgamma(k);
        let dlc = (1.0 - 2.0 * k * (ln_k - digamma(k))) / q;
        (lc, dlc)
    }
}

/// Smooth Prentice (1974) Generalized Gamma log-density, $z$-derivative, and exact analytic
/// $q$-derivative $(\ln f_\varepsilon, \partial_z \ln f_\varepsilon, \partial_q \ln f_\varepsilon)$
/// across all $q \in [-50, 50]$ including $q = 0$.
fn gengamma_log_pdf_and_derivs(z: f64, q: f64) -> SoResult<(f64, f64, f64)> {
    if !q.is_finite() || q.abs() > 50.0 {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma shape parameter q out of safe range".to_owned(),
        ));
    }
    if !z.is_finite() {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma standardized residual became non-finite".to_owned(),
        ));
    }
    let (log_const, d_log_const) = gengamma_log_const_and_dq(q);
    let x = q * z;
    if !x.is_finite() {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma q*z became non-finite".to_owned(),
        ));
    }

    let (lf, gf, df_dq) = if x.abs() < 0.1 {
        // Cancellation-free Taylor expansions valid smoothly across q = 0:
        //   s1(x) = (e^x - 1) / x = sum_{m>=0} x^m / (m+1)!
        //   s2(x) = (e^x - 1 - x) / x^2 = sum_{m>=0} x^m / (m+2)!
        //   s3(x) = (x (e^x - 1) - 2 (e^x - 1 - x)) / x^3 = sum_{m>=0} (m+1) x^m / (m+3)!
        let mut s1 = 1.0_f64;
        let mut t1 = 1.0_f64;
        let mut s2 = 0.5_f64;
        let mut t2 = 0.5_f64;
        let mut s3 = 1.0 / 6.0;
        let mut t3 = 1.0 / 6.0;
        for m in 1..=12 {
            let mf = m as f64;
            t1 *= x / (mf + 1.0);
            s1 += t1;
            t2 *= x / (mf + 2.0);
            s2 += t2;
            t3 *= x / (mf + 3.0);
            s3 += (mf + 1.0) * t3;
        }
        (
            log_const - z * z * s2,
            -z * s1,
            d_log_const - z * z * z * s3,
        )
    } else {
        if x > 500.0 {
            return Err(SoError::NumericalInstability(
                "GeneralizedGamma q*z exceeded safe range".to_owned(),
            ));
        }
        // For any negative x (including x < -500), x.exp_m1() cleanly evaluates to -1.0 without overflow.
        let k = 1.0 / (q * q);
        let em1 = x.exp_m1();
        let lf_val = log_const - k * (em1 - x);
        let gf_val = -em1 / q;
        let df_dq_val = d_log_const + (2.0 * (em1 - x) - x * em1) / (q * q * q);
        (lf_val, gf_val, df_dq_val)
    };

    if !lf.is_finite() || !gf.is_finite() || !df_dq.is_finite() {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma log-density became non-finite".to_owned(),
        ));
    }
    Ok((lf, gf, df_dq))
}

/// Smooth Prentice (1974) Generalized Gamma log-density and $z$-derivative across all $q \in \mathbb{R}$.
fn gengamma_log_pdf_and_deriv(z: f64, q: f64) -> SoResult<(f64, f64)> {
    let (lf, gf, _) = gengamma_log_pdf_and_derivs(z, q)?;
    Ok((lf, gf))
}

/// $C^\infty$-smooth Temme uniform asymptotic evaluation of $(\ln S_\varepsilon(z; q), \ln F_\varepsilon(z; q))$
/// for small $|q| \le 0.03$ and $|q z| \le 0.25$, eliminating any branch kink across $q = 0$.
fn temme_gg_log_sf_cdf(z: f64, q: f64) -> Option<(f64, f64)> {
    let x = q * z;
    let s2_2 = if x.abs() < 0.1 {
        // 2 * (e^x - 1 - x) / x^2 = sum_{m>=0} 2 x^m / (m+2)!
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        for m in 1..=13 {
            term *= x / ((m + 2) as f64);
            sum += term;
        }
        sum
    } else {
        2.0 * (x.exp_m1() - x) / (x * x)
    };
    if !s2_2.is_finite() || s2_2 <= 0.0 {
        return None;
    }
    let sq = s2_2.sqrt();
    let eta = x * sq;
    let z_t = z * sq;
    let q2 = q * q;
    let q4 = q2 * q2;
    let delta = q2 * (1.0 / 12.0 - q4 * (1.0 / 360.0 - q4 * (1.0 / 1260.0 - q4 / 1680.0)));
    let r = horner_eval(&GG_TEMME_D0, eta)
        + q2 * (horner_eval(&GG_TEMME_D1, eta)
            + q2 * (horner_eval(&GG_TEMME_D2, eta)
                + q2 * (horner_eval(&GG_TEMME_D3, eta) + q2 * horner_eval(&GG_TEMME_D4, eta))));
    let log_phi = -HALF_LN_2PI - 0.5 * z_t * z_t - delta;
    let ls0 = log_norm_sf(z_t);
    let lc0 = log_ndtr(z_t);
    let c_sf = (log_phi - ls0).exp() * q * r;
    let c_cf = -(log_phi - lc0).exp() * q * r;
    if c_sf.is_finite() && c_cf.is_finite() && c_sf > -0.9 && c_cf > -0.9 {
        Some(((ls0 + c_sf.ln_1p()).min(0.0), (lc0 + c_cf.ln_1p()).min(0.0)))
    } else {
        None
    }
}

/// Exact power-series log-incomplete-gamma pair $(\ln P(k, w), \ln Q(k, w))$ when
/// $\ln w = \ln k + x < -30$ (handles arbitrarily negative $x = q z$ without underflow).
fn small_w_log_pq(k: f64, ln_w: f64) -> (f64, f64) {
    let w = if ln_w > -700.0 { ln_w.exp() } else { 0.0 };
    let log_p = (k * ln_w - lgamma(k + 1.0) + (-k * w / (k + 1.0)).ln_1p()).min(0.0);
    let log_q = if log_p >= -1e-15 {
        -700.0
    } else if log_p < -LN_2 {
        if log_p > -700.0 {
            (-log_p.exp()).ln_1p()
        } else {
            0.0
        }
    } else {
        (-log_p.exp_m1()).ln()
    };
    (log_p, log_q)
}

/// Smooth Prentice (1974) Generalized Gamma log-survival function $\ln S_\varepsilon(z; q)$.
fn gengamma_log_sf(z: f64, q: f64) -> SoResult<f64> {
    if !q.is_finite() || q.abs() > 50.0 {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma shape parameter q out of safe range".to_owned(),
        ));
    }
    if !z.is_finite() {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma standardized residual became non-finite".to_owned(),
        ));
    }
    let x = q * z;
    if q.abs() <= 0.03
        && x.abs() <= 0.25
        && let Some((ls, _)) = temme_gg_log_sf_cdf(z, q)
    {
        return Ok(ls);
    }
    if q == 0.0 {
        return Ok(log_norm_sf(z));
    }
    let k = 1.0 / (q * q);
    let ln_w = k.ln() + x;
    if ln_w < -30.0 {
        let (log_p, log_q) = small_w_log_pq(k, ln_w);
        return Ok(if q > 0.0 { log_q } else { log_p });
    }
    if x > 40.0 && q < 0.0 {
        return Ok(0.0);
    }
    if x > 500.0 {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma q*z exceeded safe range".to_owned(),
        ));
    }
    let w = k * x.exp();
    let (s_val, f_val) = if q > 0.0 {
        (gammaincc(k, w), gammainc(k, w))
    } else {
        (gammainc(k, w), gammaincc(k, w))
    };
    if s_val > 0.5 && f_val < 0.5 {
        Ok((-f_val).ln_1p())
    } else if s_val > 1e-300 {
        Ok(s_val.ln())
    } else {
        // Extreme-tail asymptotic log-survival without f64 underflow.
        let (lf, _) = gengamma_log_pdf_and_deriv(z, q)?;
        let tail = if q > 0.0 {
            lf - (q.abs() * w.max(1e-300)).ln()
        } else {
            lf - (q.abs() * k).ln()
        };
        Ok(tail.min(-690.0))
    }
}

/// Smooth Prentice (1974) Generalized Gamma log-CDF $\ln F_\varepsilon(z; q)$.
fn gengamma_log_cdf(z: f64, q: f64) -> SoResult<f64> {
    if !q.is_finite() || q.abs() > 50.0 {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma shape parameter q out of safe range".to_owned(),
        ));
    }
    if !z.is_finite() {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma standardized residual became non-finite".to_owned(),
        ));
    }
    let x = q * z;
    if q.abs() <= 0.03
        && x.abs() <= 0.25
        && let Some((_, lc)) = temme_gg_log_sf_cdf(z, q)
    {
        return Ok(lc);
    }
    if q == 0.0 {
        return Ok(log_ndtr(z));
    }
    let k = 1.0 / (q * q);
    let ln_w = k.ln() + x;
    if ln_w < -30.0 {
        let (log_p, log_q) = small_w_log_pq(k, ln_w);
        return Ok(if q > 0.0 { log_p } else { log_q });
    }
    if x > 40.0 && q > 0.0 {
        return Ok(0.0);
    }
    if x > 500.0 {
        return Err(SoError::NumericalInstability(
            "GeneralizedGamma q*z exceeded safe range".to_owned(),
        ));
    }
    let w = k * x.exp();
    let (f_val, s_val) = if q > 0.0 {
        (gammainc(k, w), gammaincc(k, w))
    } else {
        (gammaincc(k, w), gammainc(k, w))
    };
    if f_val > 0.5 && s_val < 0.5 {
        Ok((-s_val).ln_1p())
    } else if f_val > 1e-300 {
        Ok(f_val.ln())
    } else {
        let (lf, _) = gengamma_log_pdf_and_deriv(z, q)?;
        let tail = if q > 0.0 {
            lf - (q.abs() * k).ln()
        } else {
            lf - (q.abs() * w.max(1e-300)).ln()
        };
        Ok(tail.min(-690.0))
    }
}

/// Compute interval log-probability $\ln(S(z_l) - S(z_u))$ without cancellation.
fn std_interval_log_prob(kind: LocScaleKind, zl: f64, zu: f64, q: f64) -> SoResult<f64> {
    if zl >= 0.0 {
        let (ls_l, _) = std_log_sf_and_deriv(kind, zl, q)?;
        let (ls_u, _) = std_log_sf_and_deriv(kind, zu, q)?;
        let lp = logsubexp(ls_l, ls_u);
        if lp.is_finite() {
            Ok(lp)
        } else {
            Err(SoError::NumericalInstability(
                "interval-censored log-probability degenerated".to_owned(),
            ))
        }
    } else if zu <= 0.0 {
        let (lc_u, _) = std_log_cdf_and_deriv(kind, zu, q)?;
        let (lc_l, _) = std_log_cdf_and_deriv(kind, zl, q)?;
        let lp = logsubexp(lc_u, lc_l);
        if lp.is_finite() {
            Ok(lp)
        } else {
            Err(SoError::NumericalInstability(
                "interval-censored log-probability degenerated".to_owned(),
            ))
        }
    } else {
        let (lc_l, _) = std_log_cdf_and_deriv(kind, zl, q)?;
        let (ls_u, _) = std_log_sf_and_deriv(kind, zu, q)?;
        let tails = lc_l.exp() + ls_u.exp();
        if tails < 0.5 {
            Ok((-tails).ln_1p())
        } else {
            let (ls_l, _) = std_log_sf_and_deriv(kind, zl, q)?;
            let lp = logsubexp(ls_l, ls_u);
            if lp.is_finite() {
                Ok(lp)
            } else {
                Err(SoError::NumericalInstability(
                    "interval-censored log-probability degenerated".to_owned(),
                ))
            }
        }
    }
}

/// Evaluate single-observation `(ll, d_ll/d_mu, d_ll/d_log_sigma)` for a location-scale AFT family.
fn obs_loc_scale_eval(
    kind: LocScaleKind,
    obs: CensorObs,
    mu: f64,
    sigma: f64,
    q: f64,
) -> SoResult<(f64, f64, f64)> {
    let inv_sig = 1.0 / sigma;
    match obs {
        CensorObs::Exact(t) => {
            let y = t.ln();
            let z = (y - mu) * inv_sig;
            let (lf, gf) = std_log_pdf_and_deriv(kind, z, q)?;
            let ll = lf - y - sigma.ln();
            let d_mu = -inv_sig * gf;
            let d_psi = -1.0 - z * gf;
            Ok((ll, d_mu, d_psi))
        }
        CensorObs::Right(t) => {
            let z = (t.ln() - mu) * inv_sig;
            let (ls, gs) = std_log_sf_and_deriv(kind, z, q)?;
            Ok((ls, -inv_sig * gs, -z * gs))
        }
        CensorObs::Left(t) => {
            let z = (t.ln() - mu) * inv_sig;
            let (lc, gc) = std_log_cdf_and_deriv(kind, z, q)?;
            Ok((lc, -inv_sig * gc, -z * gc))
        }
        CensorObs::Interval(lo, hi) => {
            let zl = (lo.ln() - mu) * inv_sig;
            let zu = (hi.ln() - mu) * inv_sig;
            if matches!(kind, LocScaleKind::GeneralizedGamma) {
                if q > 0.0 && q * zu > 40.0 && q * zl <= 40.0 {
                    // S(zu) = 0, f(zu) = 0 to machine precision => P(lo <= T <= hi) = S(zl)
                    let (ls, gs) = std_log_sf_and_deriv(kind, zl, q)?;
                    return Ok((ls, -inv_sig * gs, -zl * gs));
                }
                if q < 0.0 && q * zl > 40.0 && q * zu <= 40.0 {
                    // F(zl) = 0, f(zl) = 0 to machine precision => P(lo <= T <= hi) = F(zu)
                    let (lc, gc) = std_log_cdf_and_deriv(kind, zu, q)?;
                    return Ok((lc, -inv_sig * gc, -zu * gc));
                }
            }
            let lp = std_interval_log_prob(kind, zl, zu, q)?;
            let (lfl, _) = std_log_pdf_and_deriv(kind, zl, q)?;
            let (lfu, _) = std_log_pdf_and_deriv(kind, zu, q)?;
            let rl = (lfl - lp).exp();
            let ru = (lfu - lp).exp();
            let d_mu = inv_sig * (rl - ru);
            let d_psi = zl * rl - zu * ru;
            Ok((lp, d_mu, d_psi))
        }
    }
}

/// Unpack location-scale parameter vector `[intercept?, beta[0..p], log_sigma?, q?]`.
fn unpack_loc_scale_theta(
    kind: LocScaleKind,
    p: usize,
    fit_intercept: bool,
    theta: &[f64],
) -> SoResult<(f64, &[f64], f64, f64)> {
    let beta_offset = usize::from(fit_intercept);
    let intercept = if fit_intercept { theta[0] } else { 0.0 };
    let beta = &theta[beta_offset..(beta_offset + p)];
    let mut cursor = beta_offset + p;
    let sigma = if !matches!(kind, LocScaleKind::Exponential) {
        let psi = theta[cursor];
        if !psi.is_finite() || psi.abs() > 20.0 {
            return Err(SoError::NumericalInstability(
                "AFT log(sigma) exceeded safe bounds".to_owned(),
            ));
        }
        cursor += 1;
        psi.exp()
    } else {
        1.0
    };
    let q = if matches!(kind, LocScaleKind::GeneralizedGamma) {
        theta[cursor]
    } else {
        1.0
    };
    Ok((intercept, beta, sigma, q))
}

/// Exact LogNormal right-censored `(log_sf, d/dz log_sf, -d^2/dz^2 log_sf)` with a
/// cancellation-free 24-term Laplace continued fraction for $z \ge 6$.
#[inline]
fn lognormal_right_eval(z: f64) -> SoResult<(f64, f64, f64)> {
    let ls = log_norm_sf(z);
    if !ls.is_finite() {
        return Err(SoError::NumericalInstability(
            "LogNormal log_norm_sf non-finite".to_owned(),
        ));
    }
    if z >= 6.0 {
        let mut cf = z;
        for k in (2..=24).rev() {
            cf = z + (k as f64) / cf;
        }
        let delta = 1.0 / cf;
        let r = z + delta;
        let c = z * delta + delta * delta;
        Ok((ls, -r, c))
    } else if z < -38.5 {
        Ok((ls, 0.0, 0.0))
    } else {
        let r = (-HALF_LN_2PI - 0.5 * z * z - ls).exp();
        let c = if r == 0.0 { 0.0 } else { r * (r - z) };
        Ok((ls, -r, c))
    }
}

/// Precomputed zero-allocation analytical value/gradient/Hessian evaluator for
/// exact + right-censored `Weibull`, `Exponential`, `LogNormal`, and `LogLogistic` AFT models.
struct FastLocScaleAftObj<'a> {
    kind: LocScaleKind,
    p: usize,
    x_pre: Option<PrevalidatedMat>,
    log_t: &'a [f64],
    is_exact: &'a [bool],
    weights: &'a [f64],
    fit_intercept: bool,
    ridge: f64,
    product_ws: ProductWorkspace,
    mu_vec: Vec<f64>,
    g_mu: Vec<f64>,
    w_mumu: Vec<f64>,
    w_mupsi: Vec<f64>,
    h_bb_buf: Mat<f64>,
    h_int_beta_buf: Vec<f64>,
    h_beta_psi_buf: Vec<f64>,
}

impl<'a> FastLocScaleAftObj<'a> {
    fn new(
        kind: LocScaleKind,
        x: MatRef<'_, f64>,
        log_t: &'a [f64],
        is_exact: &'a [bool],
        weights: &'a [f64],
        fit_intercept: bool,
        ridge: f64,
    ) -> SoResult<Self> {
        let n = log_t.len();
        let p = x.ncols();
        let has_scale = !matches!(kind, LocScaleKind::Exponential);
        let x_pre = if p > 0 && n > 0 {
            Some(PrevalidatedMat::from_mat(x)?)
        } else {
            None
        };
        Ok(Self {
            kind,
            p,
            x_pre,
            log_t,
            is_exact,
            weights,
            fit_intercept,
            ridge,
            product_ws: ProductWorkspace::default(),
            mu_vec: vec![0.0_f64; n],
            g_mu: vec![0.0_f64; n],
            w_mumu: vec![0.0_f64; n],
            w_mupsi: if has_scale {
                vec![0.0_f64; n]
            } else {
                Vec::new()
            },
            h_bb_buf: Mat::<f64>::zeros(p, p),
            h_int_beta_buf: if fit_intercept && p > 0 {
                vec![0.0_f64; p]
            } else {
                Vec::new()
            },
            h_beta_psi_buf: if has_scale && p > 0 {
                vec![0.0_f64; p]
            } else {
                Vec::new()
            },
        })
    }

    fn has_scale_param(&self) -> bool {
        !matches!(self.kind, LocScaleKind::Exponential)
    }

    fn unpack_psi<'b>(&self, theta: &'b [f64]) -> SoResult<(f64, &'b [f64], f64)> {
        let beta_offset = usize::from(self.fit_intercept);
        let intercept = if self.fit_intercept { theta[0] } else { 0.0 };
        let beta = &theta[beta_offset..(beta_offset + self.p)];
        let psi = if self.has_scale_param() {
            let v = theta[beta_offset + self.p];
            if !v.is_finite() || v.abs() > 20.0 {
                return Err(SoError::NumericalInstability(
                    "AFT log(sigma) exceeded safe bounds".to_owned(),
                ));
            }
            v
        } else {
            0.0
        };
        Ok((intercept, beta, psi))
    }

    /// Evaluate penalized negative log-likelihood only (for fast Armijo backtracking steps).
    fn eval_loss_only(&mut self, theta: &[f64]) -> SoResult<f64> {
        let (intercept, beta, psi) = self.unpack_psi(theta)?;
        let n = self.log_t.len();
        self.mu_vec.fill(intercept);
        if let Some(ref x_pre) = self.x_pre
            && n > 0
        {
            x_pre.mat_vec_update(1.0, &mut self.mu_vec, 1.0, beta)?;
        }

        let inv_sig = (-psi).exp();
        let mut ll_acc = 0.0_f64;

        match self.kind {
            LocScaleKind::Weibull => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = (yi - self.mu_vec[i]) * inv_sig;
                    if !zi.is_finite() || zi > 500.0 {
                        return Err(SoError::NumericalInstability(
                            "Weibull standardized residual overflowed exp(z)".to_owned(),
                        ));
                    }
                    let ez = zi.exp();
                    let ell_i = if self.is_exact[i] {
                        zi - ez - yi - psi
                    } else {
                        -ez
                    };
                    ll_acc += wi * ell_i;
                }
            }
            LocScaleKind::Exponential => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = yi - self.mu_vec[i];
                    if !zi.is_finite() || zi > 500.0 {
                        return Err(SoError::NumericalInstability(
                            "Weibull standardized residual overflowed exp(z)".to_owned(),
                        ));
                    }
                    let ez = zi.exp();
                    let ell_i = if self.is_exact[i] { zi - ez - yi } else { -ez };
                    ll_acc += wi * ell_i;
                }
            }
            LocScaleKind::LogLogistic => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = (yi - self.mu_vec[i]) * inv_sig;
                    if !zi.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "LogLogistic standardized residual became non-finite".to_owned(),
                        ));
                    }
                    let ell_i = if self.is_exact[i] {
                        -softplus(zi) - softplus(-zi) - yi - psi
                    } else {
                        -softplus(zi)
                    };
                    ll_acc += wi * ell_i;
                }
            }
            LocScaleKind::LogNormal => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = (yi - self.mu_vec[i]) * inv_sig;
                    if !zi.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "LogNormal standardized residual became non-finite".to_owned(),
                        ));
                    }
                    let ell_i = if self.is_exact[i] {
                        -HALF_LN_2PI - 0.5 * zi * zi - yi - psi
                    } else {
                        let ls = log_norm_sf(zi);
                        if !ls.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "LogNormal log_norm_sf non-finite".to_owned(),
                            ));
                        }
                        ls
                    };
                    ll_acc += wi * ell_i;
                }
            }
            LocScaleKind::GeneralizedGamma => {
                return Err(SoError::UnsupportedOperation(
                    "GeneralizedGamma is not supported by FastLocScaleAftObj".to_owned(),
                ));
            }
        }

        let pen = if self.ridge > 0.0 && self.p > 0 {
            let nrm = l2_norm(beta);
            0.5 * self.ridge * nrm * nrm
        } else {
            0.0
        };
        let loss = -ll_acc + pen;
        if !ll_acc.is_finite() || !loss.is_finite() {
            return Err(SoError::NumericalInstability(
                "AFT objective became non-finite".to_owned(),
            ));
        }
        Ok(loss)
    }

    /// Single-pass analytical evaluation of `(penalized_loss, unpenalized_ll)`, exact gradient,
    /// and exact observed Hessian into caller-owned buffers with zero heap allocations.
    fn value_grad_hess(
        &mut self,
        theta: &[f64],
        grad: &mut [f64],
        hess: &mut Mat<f64>,
    ) -> SoResult<(f64, f64)> {
        let (intercept, beta, psi) = self.unpack_psi(theta)?;
        let n = self.log_t.len();
        let p = self.p;
        let beta_offset = usize::from(self.fit_intercept);
        let has_scale = self.has_scale_param();
        let scale_idx = beta_offset + p;

        grad.fill(0.0);
        self.mu_vec.fill(intercept);
        if let Some(ref x_pre) = self.x_pre
            && n > 0
        {
            x_pre.mat_vec_update(1.0, &mut self.mu_vec, 1.0, beta)?;
        }

        let inv_sig = (-psi).exp();
        let inv_sig2 = inv_sig * inv_sig;

        let mut ll_acc = 0.0_f64;
        let mut g_mu_sum = 0.0_f64;
        let mut w_mumu_sum = 0.0_f64;
        let mut g_psi_sum = 0.0_f64;
        let mut w_mupsi_sum = 0.0_f64;
        let mut h_psipsi_sum = 0.0_f64;

        match self.kind {
            LocScaleKind::Weibull => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        self.g_mu[i] = 0.0;
                        self.w_mumu[i] = 0.0;
                        self.w_mupsi[i] = 0.0;
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = (yi - self.mu_vec[i]) * inv_sig;
                    if !zi.is_finite() || zi > 500.0 {
                        return Err(SoError::NumericalInstability(
                            "Weibull standardized residual overflowed exp(z)".to_owned(),
                        ));
                    }
                    let ez = zi.exp();
                    let (ell_i, g1, delta_i) = if self.is_exact[i] {
                        (zi - ez - yi - psi, 1.0 - ez, 1.0)
                    } else {
                        (-ez, -ez, 0.0)
                    };
                    let c = ez;
                    let zg1 = if g1 == 0.0 { 0.0 } else { zi * g1 };
                    let zc = if c == 0.0 { 0.0 } else { zi * c };
                    let m = zc - g1;
                    let zm = if m == 0.0 { 0.0 } else { zi * m };

                    ll_acc += wi * ell_i;
                    let gm = wi * inv_sig * g1;
                    let wm = wi * inv_sig2 * c;
                    let wmp = wi * inv_sig * m;
                    self.g_mu[i] = gm;
                    self.w_mumu[i] = wm;
                    self.w_mupsi[i] = wmp;
                    g_mu_sum += gm;
                    w_mumu_sum += wm;
                    w_mupsi_sum += wmp;
                    g_psi_sum += wi * (delta_i + zg1);
                    h_psipsi_sum += wi * zm;
                }
            }
            LocScaleKind::Exponential => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        self.g_mu[i] = 0.0;
                        self.w_mumu[i] = 0.0;
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = yi - self.mu_vec[i];
                    if !zi.is_finite() || zi > 500.0 {
                        return Err(SoError::NumericalInstability(
                            "Weibull standardized residual overflowed exp(z)".to_owned(),
                        ));
                    }
                    let ez = zi.exp();
                    let (ell_i, g1) = if self.is_exact[i] {
                        (zi - ez - yi, 1.0 - ez)
                    } else {
                        (-ez, -ez)
                    };
                    let c = ez;
                    ll_acc += wi * ell_i;
                    let gm = wi * g1;
                    let wm = wi * c;
                    self.g_mu[i] = gm;
                    self.w_mumu[i] = wm;
                    g_mu_sum += gm;
                    w_mumu_sum += wm;
                }
            }
            LocScaleKind::LogLogistic => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        self.g_mu[i] = 0.0;
                        self.w_mumu[i] = 0.0;
                        self.w_mupsi[i] = 0.0;
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = (yi - self.mu_vec[i]) * inv_sig;
                    if !zi.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "LogLogistic standardized residual became non-finite".to_owned(),
                        ));
                    }
                    let p_sig = expit(zi);
                    let q_sig = expit(-zi);
                    let pq = p_sig * q_sig;
                    let (ell_i, g1, c, delta_i) = if self.is_exact[i] {
                        (
                            -softplus(zi) - softplus(-zi) - yi - psi,
                            q_sig - p_sig,
                            2.0 * pq,
                            1.0,
                        )
                    } else {
                        (-softplus(zi), -p_sig, pq, 0.0)
                    };
                    let zg1 = if g1 == 0.0 { 0.0 } else { zi * g1 };
                    let zc = if c == 0.0 { 0.0 } else { zi * c };
                    let m = zc - g1;
                    let zm = if m == 0.0 { 0.0 } else { zi * m };

                    ll_acc += wi * ell_i;
                    let gm = wi * inv_sig * g1;
                    let wm = wi * inv_sig2 * c;
                    let wmp = wi * inv_sig * m;
                    self.g_mu[i] = gm;
                    self.w_mumu[i] = wm;
                    self.w_mupsi[i] = wmp;
                    g_mu_sum += gm;
                    w_mumu_sum += wm;
                    w_mupsi_sum += wmp;
                    g_psi_sum += wi * (delta_i + zg1);
                    h_psipsi_sum += wi * zm;
                }
            }
            LocScaleKind::LogNormal => {
                for i in 0..n {
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        self.g_mu[i] = 0.0;
                        self.w_mumu[i] = 0.0;
                        self.w_mupsi[i] = 0.0;
                        continue;
                    }
                    let yi = self.log_t[i];
                    let zi = (yi - self.mu_vec[i]) * inv_sig;
                    if !zi.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "LogNormal standardized residual became non-finite".to_owned(),
                        ));
                    }
                    let (ell_i, g1, c, delta_i) = if self.is_exact[i] {
                        (-HALF_LN_2PI - 0.5 * zi * zi - yi - psi, -zi, 1.0, 1.0)
                    } else {
                        let (ls, g1_r, c_r) = lognormal_right_eval(zi)?;
                        (ls, g1_r, c_r, 0.0)
                    };
                    let zg1 = if g1 == 0.0 { 0.0 } else { zi * g1 };
                    let zc = if c == 0.0 { 0.0 } else { zi * c };
                    let m = zc - g1;
                    let zm = if m == 0.0 { 0.0 } else { zi * m };

                    ll_acc += wi * ell_i;
                    let gm = wi * inv_sig * g1;
                    let wm = wi * inv_sig2 * c;
                    let wmp = wi * inv_sig * m;
                    self.g_mu[i] = gm;
                    self.w_mumu[i] = wm;
                    self.w_mupsi[i] = wmp;
                    g_mu_sum += gm;
                    w_mumu_sum += wm;
                    w_mupsi_sum += wmp;
                    g_psi_sum += wi * (delta_i + zg1);
                    h_psipsi_sum += wi * zm;
                }
            }
            LocScaleKind::GeneralizedGamma => {
                return Err(SoError::UnsupportedOperation(
                    "GeneralizedGamma is not supported by FastLocScaleAftObj".to_owned(),
                ));
            }
        }

        if self.fit_intercept {
            grad[0] = g_mu_sum;
            hess[(0, 0)] = w_mumu_sum;
        }
        if let Some(ref x_pre) = self.x_pre {
            if n > 0 {
                x_pre.mat_vec_t_update(
                    0.0,
                    &mut grad[beta_offset..(beta_offset + p)],
                    1.0,
                    &self.g_mu,
                )?;
                let x_ref = x_pre.as_mat_ref()?;
                self.product_ws
                    .weighted_into(&mut self.h_bb_buf, x_ref, &self.w_mumu)?;
                for c in 0..p {
                    for r in 0..p {
                        hess[(beta_offset + r, beta_offset + c)] = self.h_bb_buf[(r, c)];
                    }
                }
                if self.fit_intercept {
                    x_pre.mat_vec_t_update(0.0, &mut self.h_int_beta_buf, 1.0, &self.w_mumu)?;
                    for (j, &val) in self.h_int_beta_buf.iter().enumerate() {
                        hess[(0, beta_offset + j)] = val;
                        hess[(beta_offset + j, 0)] = val;
                    }
                }
                if has_scale {
                    x_pre.mat_vec_t_update(0.0, &mut self.h_beta_psi_buf, 1.0, &self.w_mupsi)?;
                    for (j, &val) in self.h_beta_psi_buf.iter().enumerate() {
                        hess[(beta_offset + j, scale_idx)] = val;
                        hess[(scale_idx, beta_offset + j)] = val;
                    }
                }
            } else {
                for c in 0..p {
                    for r in 0..p {
                        hess[(beta_offset + r, beta_offset + c)] = 0.0;
                    }
                }
                if self.fit_intercept {
                    for j in 0..p {
                        hess[(0, beta_offset + j)] = 0.0;
                        hess[(beta_offset + j, 0)] = 0.0;
                    }
                }
                if has_scale {
                    for j in 0..p {
                        hess[(beta_offset + j, scale_idx)] = 0.0;
                        hess[(scale_idx, beta_offset + j)] = 0.0;
                    }
                }
            }
        }
        if has_scale {
            grad[scale_idx] = g_psi_sum;
            hess[(scale_idx, scale_idx)] = h_psipsi_sum;
            if self.fit_intercept {
                hess[(0, scale_idx)] = w_mupsi_sum;
                hess[(scale_idx, 0)] = w_mupsi_sum;
            }
        }

        let mut pen = 0.0_f64;
        if self.ridge > 0.0 && p > 0 {
            let nrm = l2_norm(beta);
            pen = 0.5 * self.ridge * nrm * nrm;
            for (j, &bj) in beta.iter().enumerate() {
                grad[beta_offset + j] += self.ridge * bj;
                hess[(beta_offset + j, beta_offset + j)] += self.ridge;
            }
        }

        let loss = -ll_acc + pen;
        if !loss.is_finite()
            || !ll_acc.is_finite()
            || !grad.iter().all(|g| g.is_finite())
            || validate_finite_mat("AFT analytical Hessian", hess.as_ref()).is_err()
        {
            return Err(SoError::NumericalInstability(
                "AFT objective, gradient, or Hessian became non-finite".to_owned(),
            ));
        }
        Ok((loss, ll_acc))
    }

    /// Compute unweighted per-observation score matrix $S \in \mathbb{R}^{n \times d}$ using
    /// precomputed `log_t` and `is_exact` (zero repeated `t.ln()` calls).
    fn unit_scores(&mut self, theta: &[f64]) -> SoResult<Mat<f64>> {
        let (intercept, beta, psi) = self.unpack_psi(theta)?;
        let n = self.log_t.len();
        let p = self.p;
        let d = theta.len();
        let beta_offset = usize::from(self.fit_intercept);
        let has_scale = self.has_scale_param();
        let scale_idx = beta_offset + p;
        let inv_sig = (-psi).exp();

        self.mu_vec.fill(intercept);
        if let Some(ref x_pre) = self.x_pre
            && n > 0
        {
            x_pre.mat_vec_update(1.0, &mut self.mu_vec, 1.0, beta)?;
        }
        let x_ref_opt = match self.x_pre {
            Some(ref xp) => Some(xp.as_mat_ref()?),
            None => None,
        };

        let mut scores = Mat::<f64>::zeros(n, d);
        for i in 0..n {
            if self.weights[i] == 0.0 {
                continue;
            }
            let zi = (self.log_t[i] - self.mu_vec[i]) * inv_sig;
            let (g1, delta_i) = match self.kind {
                LocScaleKind::Weibull | LocScaleKind::Exponential => {
                    if !zi.is_finite() || zi > 500.0 {
                        return Err(SoError::NumericalInstability(
                            "Weibull standardized residual overflowed exp(z)".to_owned(),
                        ));
                    }
                    let ez = zi.exp();
                    if self.is_exact[i] {
                        (1.0 - ez, 1.0)
                    } else {
                        (-ez, 0.0)
                    }
                }
                LocScaleKind::LogLogistic => {
                    if !zi.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "LogLogistic standardized residual became non-finite".to_owned(),
                        ));
                    }
                    let p_sig = expit(zi);
                    if self.is_exact[i] {
                        (expit(-zi) - p_sig, 1.0)
                    } else {
                        (-p_sig, 0.0)
                    }
                }
                LocScaleKind::LogNormal => {
                    if !zi.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "LogNormal standardized residual became non-finite".to_owned(),
                        ));
                    }
                    if self.is_exact[i] {
                        (-zi, 1.0)
                    } else {
                        let (_, g1_r, _) = lognormal_right_eval(zi)?;
                        (g1_r, 0.0)
                    }
                }
                LocScaleKind::GeneralizedGamma => {
                    return Err(SoError::UnsupportedOperation(
                        "GeneralizedGamma is not supported by FastLocScaleAftObj".to_owned(),
                    ));
                }
            };

            let d_mu = -inv_sig * g1;
            if self.fit_intercept {
                scores[(i, 0)] = d_mu;
            }
            if let Some(x_ref) = x_ref_opt {
                for j in 0..p {
                    scores[(i, beta_offset + j)] = d_mu * x_ref[(i, j)];
                }
            }
            if has_scale {
                let zg1 = if g1 == 0.0 { 0.0 } else { zi * g1 };
                scores[(i, scale_idx)] = -delta_i - zg1;
            }
        }
        Ok(scores)
    }
}

/// Negative log-likelihood objective for location-scale AFT families.
struct LocScaleAftObj<'a> {
    kind: LocScaleKind,
    x: MatRef<'a, f64>,
    obs: &'a [CensorObs],
    weights: &'a [f64],
    fit_intercept: bool,
    ridge: f64,
}

impl LocScaleAftObj<'_> {
    fn has_scale_param(&self) -> bool {
        !matches!(self.kind, LocScaleKind::Exponential)
    }

    fn has_shape_param(&self) -> bool {
        matches!(self.kind, LocScaleKind::GeneralizedGamma)
    }

    fn unpack<'a>(&self, theta: &'a [f64]) -> SoResult<(f64, &'a [f64], f64, f64)> {
        unpack_loc_scale_theta(self.kind, self.x.ncols(), self.fit_intercept, theta)
    }

    fn eval_unpenalized_ll(&self, theta: &[f64]) -> SoResult<f64> {
        let (intercept, beta, sigma, q) = self.unpack(theta)?;
        let n = self.x.nrows();
        let p = self.x.ncols();
        let mut mu_vec = vec![intercept; n];
        if p > 0 {
            mat_vec_update(1.0, &mut mu_vec, 1.0, self.x, beta)?;
        }
        let mut ll = 0.0_f64;
        for (i, &mu) in mu_vec.iter().enumerate() {
            let wi = self.weights[i];
            if wi == 0.0 {
                continue;
            }
            let (lli, _, _) = obs_loc_scale_eval(self.kind, self.obs[i], mu, sigma, q)?;
            ll += wi * lli;
        }
        if !ll.is_finite() {
            return Err(SoError::NumericalInstability(
                "AFT log-likelihood became non-finite".to_owned(),
            ));
        }
        Ok(ll)
    }
    fn eval_censored_ll(&self, intercept: f64, beta: &[f64], sigma: f64, q: f64) -> SoResult<f64> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let mut mu_vec = vec![intercept; n];
        if p > 0 {
            mat_vec_update(1.0, &mut mu_vec, 1.0, self.x, beta)?;
        }
        let mut ll = 0.0_f64;
        for (i, &mu) in mu_vec.iter().enumerate() {
            let wi = self.weights[i];
            if wi == 0.0 || matches!(self.obs[i], CensorObs::Exact(_)) {
                continue;
            }
            let (lli, _, _) = obs_loc_scale_eval(self.kind, self.obs[i], mu, sigma, q)?;
            ll += wi * lli;
        }
        if !ll.is_finite() {
            return Err(SoError::NumericalInstability(
                "AFT censored log-likelihood became non-finite".to_owned(),
            ));
        }
        Ok(ll)
    }

    /// Compute unweighted per-observation score matrix $S \in \mathbb{R}^{n \times d}$ where
    /// row $i$ is $\nabla_\theta \ell_i(\theta)$ for Huber–White / cluster-robust sandwich SEs.
    fn unit_scores(&self, theta: &[f64]) -> SoResult<Mat<f64>> {
        let (intercept, beta, sigma, q) = self.unpack(theta)?;
        let n = self.x.nrows();
        let p = self.x.ncols();
        let d = theta.len();
        let beta_offset = usize::from(self.fit_intercept);
        let has_scale = self.has_scale_param();
        let has_shape = self.has_shape_param();
        let scale_idx = beta_offset + p;
        let shape_idx = scale_idx + usize::from(has_scale);
        let inv_sig = 1.0 / sigma;

        let mut mu_vec = vec![intercept; n];
        if p > 0 {
            mat_vec_update(1.0, &mut mu_vec, 1.0, self.x, beta)?;
        }

        let mut scores = Mat::<f64>::zeros(n, d);
        for (i, &mu) in mu_vec.iter().enumerate() {
            if self.weights[i] == 0.0 {
                continue;
            }
            let (d_mu, d_psi, d_q) = if has_shape {
                if let CensorObs::Exact(t) = self.obs[i] {
                    let y = t.ln();
                    let z = (y - mu) * inv_sig;
                    let (_, gf, df_dq) = gengamma_log_pdf_and_derivs(z, q)?;
                    (-inv_sig * gf, -1.0 - z * gf, df_dq)
                } else {
                    let (ll_c, dm, dp) = obs_loc_scale_eval(self.kind, self.obs[i], mu, sigma, q)?;
                    let h = 6e-6 * q.abs().max(1.0);
                    let dq = match (
                        obs_loc_scale_eval(self.kind, self.obs[i], mu, sigma, q + h),
                        obs_loc_scale_eval(self.kind, self.obs[i], mu, sigma, q - h),
                    ) {
                        (Ok((lp, _, _)), Ok((lm, _, _))) => (lp - lm) / (2.0 * h),
                        (Ok((lp, _, _)), Err(_)) => (lp - ll_c) / h,
                        (Err(_), Ok((lm, _, _))) => (ll_c - lm) / h,
                        (Err(e), Err(_)) => return Err(e),
                    };
                    (dm, dp, dq)
                }
            } else {
                let (_, dm, dp) = obs_loc_scale_eval(self.kind, self.obs[i], mu, sigma, q)?;
                (dm, dp, 0.0)
            };

            if self.fit_intercept {
                scores[(i, 0)] = d_mu;
            }
            for j in 0..p {
                scores[(i, beta_offset + j)] = d_mu * self.x[(i, j)];
            }
            if has_scale {
                scores[(i, scale_idx)] = d_psi;
            }
            if has_shape {
                scores[(i, shape_idx)] = d_q;
            }
        }
        Ok(scores)
    }
}

impl ScalarObjective for LocScaleAftObj<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let (_, beta, _, _) = self.unpack(theta)?;
        let ll = self.eval_unpenalized_ll(theta)?;
        let pen = if self.ridge > 0.0 && !beta.is_empty() {
            let nrm = l2_norm(beta);
            0.5 * self.ridge * nrm * nrm
        } else {
            0.0
        };
        Ok(-ll + pen)
    }
}

impl DiffObjective for LocScaleAftObj<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        grad.fill(0.0);
        let (intercept, beta, sigma, q) = self.unpack(theta)?;
        let n = self.x.nrows();
        let p = self.x.ncols();
        let beta_offset = usize::from(self.fit_intercept);
        let has_scale = self.has_scale_param();
        let has_shape = self.has_shape_param();
        let scale_idx = beta_offset + p;
        let shape_idx = scale_idx + usize::from(has_scale);
        let inv_sig = 1.0 / sigma;
        let log_sig = sigma.ln();

        let mut mu_vec = vec![intercept; n];
        if p > 0 {
            mat_vec_update(1.0, &mut mu_vec, 1.0, self.x, beta)?;
        }

        let mut ll = 0.0_f64;
        let mut ll_censored = 0.0_f64;
        let mut has_censored = false;
        for (i, &mu) in mu_vec.iter().enumerate() {
            let wi = self.weights[i];
            if wi == 0.0 {
                continue;
            }
            let (lli, d_mu, d_psi) = if has_shape && let CensorObs::Exact(t) = self.obs[i] {
                let y = t.ln();
                let z = (y - mu) * inv_sig;
                let (lf, gf, df_dq) = gengamma_log_pdf_and_derivs(z, q)?;
                grad[shape_idx] -= wi * df_dq;
                (lf - y - log_sig, -inv_sig * gf, -1.0 - z * gf)
            } else {
                if !matches!(self.obs[i], CensorObs::Exact(_)) {
                    has_censored = true;
                }
                let res = obs_loc_scale_eval(self.kind, self.obs[i], mu, sigma, q)?;
                if !matches!(self.obs[i], CensorObs::Exact(_)) {
                    ll_censored += wi * res.0;
                }
                res
            };
            ll += wi * lli;
            if self.fit_intercept {
                grad[0] -= wi * d_mu;
            }
            for j in 0..p {
                grad[beta_offset + j] -= wi * d_mu * self.x[(i, j)];
            }
            if has_scale {
                grad[scale_idx] -= wi * d_psi;
            }
        }

        // Exact observations already contributed analytic d/dq; apply smooth central difference
        // in q solely to censored observations (with one-sided fallback near domain boundaries).
        if has_shape && has_censored {
            let h = 6e-6 * q.abs().max(1.0);
            let dq_cens = match (
                self.eval_censored_ll(intercept, beta, sigma, q + h),
                self.eval_censored_ll(intercept, beta, sigma, q - h),
            ) {
                (Ok(ll_p), Ok(ll_m)) => (ll_p - ll_m) / (2.0 * h),
                (Ok(ll_p), Err(_)) => (ll_p - ll_censored) / h,
                (Err(_), Ok(ll_m)) => (ll_censored - ll_m) / h,
                (Err(e), Err(_)) => return Err(e),
            };
            grad[shape_idx] -= dq_cens;
        }

        let mut pen = 0.0_f64;
        if self.ridge > 0.0 && !beta.is_empty() {
            let nrm = l2_norm(beta);
            pen = 0.5 * self.ridge * nrm * nrm;
            axpy(self.ridge, beta, &mut grad[beta_offset..(beta_offset + p)])?;
        }

        let val = -ll + pen;
        if !val.is_finite() || !grad.iter().all(|g| g.is_finite()) {
            return Err(SoError::NumericalInstability(
                "AFT objective or gradient became non-finite".to_owned(),
            ));
        }
        Ok(val)
    }
}

// ============================================================================
// Piecewise-Exponential Objective
// ============================================================================

struct PiecewiseExpObj<'a> {
    knots: &'a [f64],
    x: MatRef<'a, f64>,
    obs: &'a [CensorObs],
    weights: &'a [f64],
    ridge: f64,
}

impl PiecewiseExpObj<'_> {
    fn n_intervals(&self) -> usize {
        self.knots.len() + 1
    }

    /// Interval index `m` containing `t > 0`, and exposure vector `e_m` spent in each bin up to `t`.
    fn bin_and_exposures(&self, t: f64) -> (usize, Vec<f64>) {
        let m_bins = self.n_intervals();
        let mut exp_vec = vec![0.0_f64; m_bins];
        let mut prev = 0.0_f64;
        let mut hit_bin = m_bins - 1;
        let mut found = false;
        for (idx, &k) in self.knots.iter().enumerate() {
            if t <= k {
                exp_vec[idx] = (t - prev).max(0.0);
                hit_bin = idx;
                found = true;
                break;
            }
            exp_vec[idx] = k - prev;
            prev = k;
        }
        if !found {
            exp_vec[m_bins - 1] = (t - prev).max(0.0);
        }
        (hit_bin, exp_vec)
    }

    fn eval_core(&self, theta: &[f64], mut grad_opt: Option<&mut [f64]>) -> SoResult<f64> {
        let m_bins = self.n_intervals();
        let p = self.x.ncols();
        let alpha = &theta[..m_bins];
        let beta = &theta[m_bins..(m_bins + p)];

        if let Some(ref mut g) = grad_opt {
            g.fill(0.0);
        }

        let mut lam = Vec::with_capacity(m_bins);
        for &a in alpha {
            if !a.is_finite() || a.abs() > 50.0 {
                return Err(SoError::NumericalInstability(
                    "PiecewiseExponential log-hazard out of safe range".to_owned(),
                ));
            }
            lam.push(a.exp());
        }

        let n = self.x.nrows();
        let mut lin_vec = vec![0.0_f64; n];
        if p > 0 {
            mat_vec_mul_into(self.x, beta, &mut lin_vec)?;
        }
        let mut ll = 0.0_f64;
        for (i, &lin) in lin_vec.iter().enumerate() {
            let wi = self.weights[i];
            if wi == 0.0 {
                continue;
            }
            if !lin.is_finite() || lin.abs() > 50.0 {
                return Err(SoError::NumericalInstability(
                    "PiecewiseExponential linear predictor out of safe range".to_owned(),
                ));
            }
            let mult = (-lin).exp();

            match self.obs[i] {
                CensorObs::Exact(t) => {
                    let (bin, exps) = self.bin_and_exposures(t);
                    let mut h_cum = 0.0_f64;
                    for m in 0..m_bins {
                        h_cum += lam[m] * exps[m] * mult;
                    }
                    ll += wi * (alpha[bin] - lin - h_cum);
                    if let Some(ref mut g) = grad_opt {
                        g[bin] -= wi;
                        for m in 0..m_bins {
                            g[m] += wi * lam[m] * exps[m] * mult;
                        }
                        let d_lin = -1.0 + h_cum;
                        for j in 0..p {
                            g[m_bins + j] -= wi * d_lin * self.x[(i, j)];
                        }
                    }
                }
                CensorObs::Right(t) => {
                    let (_, exps) = self.bin_and_exposures(t);
                    let mut h_cum = 0.0_f64;
                    for m in 0..m_bins {
                        h_cum += lam[m] * exps[m] * mult;
                    }
                    ll += wi * (-h_cum);
                    if let Some(ref mut g) = grad_opt {
                        for m in 0..m_bins {
                            g[m] += wi * lam[m] * exps[m] * mult;
                        }
                        for j in 0..p {
                            g[m_bins + j] -= wi * h_cum * self.x[(i, j)];
                        }
                    }
                }
                CensorObs::Left(t) => {
                    let (_, exps) = self.bin_and_exposures(t);
                    let mut h_cum = 0.0_f64;
                    for m in 0..m_bins {
                        h_cum += lam[m] * exps[m] * mult;
                    }
                    if h_cum <= 0.0 {
                        return Err(SoError::NumericalInstability(
                            "PiecewiseExponential zero cumulative hazard for left-censored obs"
                                .to_owned(),
                        ));
                    }
                    let lcdf = if h_cum > 50.0 {
                        0.0
                    } else {
                        (-(-h_cum).exp_m1()).ln()
                    };
                    ll += wi * lcdf;
                    if let Some(ref mut g) = grad_opt {
                        let ratio = if h_cum > 50.0 {
                            0.0
                        } else if h_cum < 1e-7 {
                            1.0 / h_cum - 0.5
                        } else {
                            1.0 / h_cum.exp_m1()
                        };
                        for m in 0..m_bins {
                            g[m] -= wi * ratio * lam[m] * exps[m] * mult;
                        }
                        for j in 0..p {
                            g[m_bins + j] += wi * ratio * h_cum * self.x[(i, j)];
                        }
                    }
                }
                CensorObs::Interval(lo, hi) => {
                    let (_, exps_l) = self.bin_and_exposures(lo);
                    let (_, exps_u) = self.bin_and_exposures(hi);
                    let mut h_l = 0.0_f64;
                    let mut h_u = 0.0_f64;
                    for m in 0..m_bins {
                        h_l += lam[m] * exps_l[m] * mult;
                        h_u += lam[m] * exps_u[m] * mult;
                    }
                    let dh = (h_u - h_l).max(1e-300);
                    let log_one_minus = if dh > 50.0 {
                        0.0
                    } else {
                        (-(-dh).exp_m1()).ln()
                    };
                    ll += wi * (-h_l + log_one_minus);
                    if let Some(ref mut g) = grad_opt {
                        let ratio = if dh > 50.0 {
                            0.0
                        } else if dh < 1e-7 {
                            1.0 / dh - 0.5
                        } else {
                            1.0 / dh.exp_m1()
                        };
                        for m in 0..m_bins {
                            let d_hl = lam[m] * exps_l[m] * mult;
                            let d_dh = lam[m] * (exps_u[m] - exps_l[m]) * mult;
                            g[m] -= wi * (-d_hl + ratio * d_dh);
                        }
                        let d_lin = h_l - ratio * dh;
                        for j in 0..p {
                            g[m_bins + j] -= wi * d_lin * self.x[(i, j)];
                        }
                    }
                }
            }
        }

        let mut pen = 0.0_f64;
        if self.ridge > 0.0 && !beta.is_empty() {
            let nrm = l2_norm(beta);
            pen = 0.5 * self.ridge * nrm * nrm;
            if let Some(ref mut g) = grad_opt {
                axpy(self.ridge, beta, &mut g[m_bins..(m_bins + p)])?;
            }
        }
        let val = -ll + pen;
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(
                "PiecewiseExponential objective became non-finite".to_owned(),
            ));
        }
        Ok(val)
    }

    /// Compute unweighted per-observation score matrix $S \in \mathbb{R}^{n \times d}$ where
    /// row $i$ is $\nabla_\theta \ell_i(\theta)$ for Huber–White / cluster-robust sandwich SEs.
    fn unit_scores(&self, theta: &[f64]) -> SoResult<Mat<f64>> {
        let m_bins = self.n_intervals();
        let p = self.x.ncols();
        let d = m_bins + p;
        let alpha = &theta[..m_bins];
        let beta = &theta[m_bins..d];

        let mut lam = Vec::with_capacity(m_bins);
        for &a in alpha {
            if !a.is_finite() || a.abs() > 50.0 {
                return Err(SoError::NumericalInstability(
                    "PiecewiseExponential log-hazard out of safe range".to_owned(),
                ));
            }
            lam.push(a.exp());
        }

        let n = self.x.nrows();
        let mut lin_vec = vec![0.0_f64; n];
        if p > 0 {
            mat_vec_mul_into(self.x, beta, &mut lin_vec)?;
        }
        let mut scores = Mat::<f64>::zeros(n, d);
        for (i, &lin) in lin_vec.iter().enumerate() {
            if self.weights[i] == 0.0 {
                continue;
            }
            let mult = (-lin).exp();
            match self.obs[i] {
                CensorObs::Exact(t) => {
                    let (bin, exps) = self.bin_and_exposures(t);
                    let mut h_cum = 0.0_f64;
                    for m in 0..m_bins {
                        let contrib = lam[m] * exps[m] * mult;
                        h_cum += contrib;
                        scores[(i, m)] -= contrib;
                    }
                    scores[(i, bin)] += 1.0;
                    let d_lin = -1.0 + h_cum;
                    for j in 0..p {
                        scores[(i, m_bins + j)] = d_lin * self.x[(i, j)];
                    }
                }
                CensorObs::Right(t) => {
                    let (_, exps) = self.bin_and_exposures(t);
                    let mut h_cum = 0.0_f64;
                    for m in 0..m_bins {
                        let contrib = lam[m] * exps[m] * mult;
                        h_cum += contrib;
                        scores[(i, m)] -= contrib;
                    }
                    for j in 0..p {
                        scores[(i, m_bins + j)] = h_cum * self.x[(i, j)];
                    }
                }
                CensorObs::Left(t) => {
                    let (_, exps) = self.bin_and_exposures(t);
                    let mut h_cum = 0.0_f64;
                    for m in 0..m_bins {
                        h_cum += lam[m] * exps[m] * mult;
                    }
                    let ratio = if h_cum > 50.0 {
                        0.0
                    } else if h_cum < 1e-7 {
                        1.0 / h_cum - 0.5
                    } else {
                        1.0 / h_cum.exp_m1()
                    };
                    for m in 0..m_bins {
                        scores[(i, m)] = ratio * lam[m] * exps[m] * mult;
                    }
                    for j in 0..p {
                        scores[(i, m_bins + j)] = -ratio * h_cum * self.x[(i, j)];
                    }
                }
                CensorObs::Interval(lo, hi) => {
                    let (_, exps_l) = self.bin_and_exposures(lo);
                    let (_, exps_u) = self.bin_and_exposures(hi);
                    let mut h_l = 0.0_f64;
                    let mut h_u = 0.0_f64;
                    for m in 0..m_bins {
                        h_l += lam[m] * exps_l[m] * mult;
                        h_u += lam[m] * exps_u[m] * mult;
                    }
                    let dh = (h_u - h_l).max(1e-300);
                    let ratio = if dh > 50.0 {
                        0.0
                    } else if dh < 1e-7 {
                        1.0 / dh - 0.5
                    } else {
                        1.0 / dh.exp_m1()
                    };
                    for m in 0..m_bins {
                        let d_hl = lam[m] * exps_l[m] * mult;
                        let d_dh = lam[m] * (exps_u[m] - exps_l[m]) * mult;
                        scores[(i, m)] = -d_hl + ratio * d_dh;
                    }
                    let d_lin = h_l - ratio * dh;
                    for j in 0..p {
                        scores[(i, m_bins + j)] = d_lin * self.x[(i, j)];
                    }
                }
            }
        }
        Ok(scores)
    }
}

impl ScalarObjective for PiecewiseExpObj<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        self.eval_core(theta, None)
    }
}

impl DiffObjective for PiecewiseExpObj<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.eval_core(theta, Some(grad))
    }
}

/// Compute the symmetric observed Hessian of a differentiable negative log-likelihood via
/// central finite differences of its exact analytic gradient ($O(d)$ gradient evaluations, $O(\varepsilon^{2/3})$ accuracy),
/// with one-sided fallback if a perturbation crosses a domain boundary.
fn hessian_from_grad<F: DiffObjective>(obj: &F, theta: &[f64]) -> SoResult<Mat<f64>> {
    let d = theta.len();
    let mut h_mat = Mat::<f64>::zeros(d, d);
    let mut work = theta.to_vec();
    let mut g_base = vec![0.0_f64; d];
    let _ = obj.value_and_grad(theta, &mut g_base)?;
    let mut g_plus = vec![0.0_f64; d];
    let mut g_minus = vec![0.0_f64; d];
    let eps = f64::EPSILON.cbrt();

    for j in 0..d {
        let xj = theta[j];
        let step = eps * xj.abs().max(1.0);
        work[j] = xj + step;
        let ok_p = obj.value_and_grad(&work, &mut g_plus);
        work[j] = xj - step;
        let ok_m = obj.value_and_grad(&work, &mut g_minus);
        work[j] = xj;

        match (ok_p, ok_m) {
            (Ok(_), Ok(_)) => {
                let span = 2.0 * step;
                for i in 0..d {
                    h_mat[(i, j)] = (g_plus[i] - g_minus[i]) / span;
                }
            }
            (Ok(_), Err(_)) => {
                for i in 0..d {
                    h_mat[(i, j)] = (g_plus[i] - g_base[i]) / step;
                }
            }
            (Err(_), Ok(_)) => {
                for i in 0..d {
                    h_mat[(i, j)] = (g_base[i] - g_minus[i]) / step;
                }
            }
            (Err(e), Err(_)) => return Err(e),
        }
    }
    symmetrize(&mut h_mat)?;
    Ok(h_mat)
}

/// Converged Levenberg–Marquardt damped Newton–Raphson solution carrying the reused
/// inverse analytical observed Hessian at the MLE.
struct NewtonSuccess {
    theta: Vec<f64>,
    ll_unpen: f64,
    inv_hess: Mat<f64>,
    iterations: usize,
}

/// Levenberg–Marquardt damped Newton–Raphson with scale-invariant diagonal damping,
/// Armijo backtracking line search, and exact analytical observed Hessian reuse at the MLE.
///
/// Returns `None` if Newton cannot certify convergence with a strictly SPD observed Hessian,
/// signaling the caller to fall back cleanly to [`solve_mle`].
fn solve_mle_newton(
    fast: &mut FastLocScaleAftObj<'_>,
    x0: &[f64],
    optim: &OptimConfig,
) -> Option<NewtonSuccess> {
    let d = x0.len();
    if d == 0 {
        return None;
    }

    let mut theta = x0.to_vec();
    let mut theta_trial = vec![0.0_f64; d];
    let mut grad = vec![0.0_f64; d];
    let mut neg_grad = vec![0.0_f64; d];
    let mut step = vec![0.0_f64; d];
    let mut hess = Mat::<f64>::zeros(d, d);
    let mut h_damped = Mat::<f64>::zeros(d, d);
    let mut diag_scale = vec![1.0_f64; d];

    let Ok((mut f, mut ll_unpen)) = fast.value_grad_hess(&theta, &mut grad, &mut hess) else {
        return None;
    };

    let mut tau = 0.0_f64;
    let mut stagnant_steps = 0_usize;

    for iter in 0..optim.max_iter {
        let grad_inf = inf_norm(&grad);
        if grad_inf <= optim.grad_tol
            && let Ok(inv_hess) = invert_symmetric_spd(hess.as_ref(), "AftModel::fit")
        {
            return Some(NewtonSuccess {
                theta,
                ll_unpen,
                inv_hess,
                iterations: iter,
            });
        }

        let grad_l2 = l2_norm(&grad);
        if !grad_l2.is_finite() || grad_l2 == 0.0 {
            return None;
        }
        for j in 0..d {
            neg_grad[j] = -grad[j];
            diag_scale[j] = hess[(j, j)].abs().max(1.0);
        }

        // Scale-invariant Levenberg-Marquardt step: (H + mu_d * D) step = -grad
        let mut mu_d = tau;
        let mut accepted_step = false;
        let mut slope = 0.0_f64;
        for _ in 0..20 {
            for col in 0..d {
                for row in 0..d {
                    h_damped[(row, col)] = hess[(row, col)];
                }
                h_damped[(col, col)] += mu_d * diag_scale[col];
            }
            if let Ok(chol) = CholeskySolver::factor_with_par(h_damped.as_ref(), Par::Seq)
                && let Ok(sol) = chol.solve(col_ref_from_slice(&neg_grad))
            {
                let s_slice = sol.as_slice();
                if s_slice.iter().all(|v| v.is_finite()) {
                    let step_l2 = l2_norm(s_slice);
                    let mut dot_gs = 0.0_f64;
                    for j in 0..d {
                        dot_gs += grad[j] * s_slice[j];
                    }
                    if dot_gs.is_finite() && dot_gs < -1e-12 * step_l2 * grad_l2 {
                        step.copy_from_slice(s_slice);
                        slope = dot_gs;
                        accepted_step = true;
                        break;
                    }
                }
            }
            mu_d = if mu_d == 0.0 { 1e-7 } else { mu_d * 10.0 };
            if mu_d > 1e12 {
                break;
            }
        }

        if !accepted_step {
            let inv_nrm = 1.0 / grad_l2.max(1.0);
            let mut dot_gs = 0.0_f64;
            for j in 0..d {
                let sj = -grad[j] * inv_nrm;
                step[j] = sj;
                dot_gs += grad[j] * sj;
            }
            if !step.iter().all(|v| v.is_finite()) || !dot_gs.is_finite() || dot_gs >= 0.0 {
                return None;
            }
            slope = dot_gs;
        }

        let step_inf_raw = inf_norm(&step);
        if !step_inf_raw.is_finite() || step_inf_raw == 0.0 {
            return None;
        }

        // Armijo backtracking line search with local ULP floor.
        let theta_scale = inf_norm(&theta).max(1.0);
        let f_scale = f.abs().max(1.0);
        let mut alpha = 1.0_f64;
        let mut f_trial = f64::NAN;
        let mut ls_ok = false;
        for _ in 0..45 {
            for j in 0..d {
                theta_trial[j] = theta[j] + alpha * step[j];
            }
            if let Ok(ft) = fast.eval_loss_only(&theta_trial)
                && ft.is_finite()
            {
                let ulp_slack = if alpha * step_inf_raw <= 1e-7 * theta_scale {
                    16.0 * f64::EPSILON * f_scale
                } else {
                    0.0
                };
                if ft <= f + 1e-4 * alpha * slope + ulp_slack {
                    f_trial = ft;
                    ls_ok = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !ls_ok {
            return None;
        }

        let df = (f - f_trial).abs();
        let step_inf = alpha * step_inf_raw;
        theta.copy_from_slice(&theta_trial);

        let Ok((f_new, ll_new)) = fast.value_grad_hess(&theta, &mut grad, &mut hess) else {
            return None;
        };
        f = f_new;
        ll_unpen = ll_new;

        if alpha == 1.0 && mu_d == 0.0 {
            tau = 0.0;
        } else if alpha == 1.0 {
            tau = if mu_d <= 1e-10 {
                0.0
            } else {
                (mu_d * 0.1).min(1e8)
            };
        } else {
            tau = (mu_d.max(1e-7) * 4.0).min(1e8);
        }

        if inf_norm(&grad) <= optim.grad_tol
            && let Ok(inv_hess) = invert_symmetric_spd(hess.as_ref(), "AftModel::fit")
        {
            return Some(NewtonSuccess {
                theta,
                ll_unpen,
                inv_hess,
                iterations: iter + 1,
            });
        }

        if step_inf <= optim.x_tol && df <= optim.f_tol * f_scale {
            stagnant_steps += 1;
            if stagnant_steps >= 3 {
                return None;
            }
        } else {
            stagnant_steps = 0;
        }
    }

    None
}

/// Run L-BFGS with automatic BFGS fallback if L-BFGS terminates early or fails line search.
fn solve_mle<F: DiffObjective>(
    obj: &F,
    x0: &[f64],
    optim: &OptimConfig,
) -> SoResult<so_optim::OptimResult> {
    let lbfgs_cfg = LbfgsConfig {
        optim: optim.clone(),
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs(obj, x0, &lbfgs_cfg)?;
    if res.converged {
        return Ok(res);
    }
    if let Ok(bfgs_res) = minimize_bfgs(obj, &res.x, optim)
        && bfgs_res.value <= res.value
    {
        return Ok(bfgs_res);
    }
    Ok(res)
}

/// Run box-constrained L-BFGS-B for Generalized Gamma MLE, falling back to dense BFGS
/// only when the iterate lies strictly in the interior of the box.
fn solve_mle_bounded<F: DiffObjective>(
    obj: &F,
    x0: &[f64],
    bounds: &Bounds,
    optim: &OptimConfig,
) -> SoResult<so_optim::OptimResult> {
    let lbfgs_cfg = LbfgsConfig {
        optim: optim.clone(),
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs_b(obj, x0, bounds, &lbfgs_cfg)?;
    if res.converged {
        return Ok(res);
    }
    let strictly_interior = res.x.iter().enumerate().all(|(i, &xi)| {
        let lo_ok = bounds.lower(i).is_none_or(|l| xi > l + 1e-2);
        let hi_ok = bounds.upper(i).is_none_or(|u| xi < u - 1e-2);
        lo_ok && hi_ok
    });
    if strictly_interior
        && let Ok(bfgs_res) = minimize_bfgs(obj, &res.x, optim)
        && bfgs_res.x.iter().enumerate().all(|(i, &xi)| {
            let lo_ok = bounds.lower(i).is_none_or(|l| xi >= l);
            let hi_ok = bounds.upper(i).is_none_or(|u| xi <= u);
            lo_ok && hi_ok
        })
        && (bfgs_res.value <= res.value
            || (bfgs_res.converged && bfgs_res.value <= res.value + 1e-8))
    {
        return Ok(bfgs_res);
    }
    Ok(res)
}

/// QR-OLS warm-start on precomputed $\ln(T)$ for location-scale AFT initialization.
fn init_loc_scale_theta_from_log_t(
    x: MatRef<'_, f64>,
    log_t: &[f64],
    is_exact: &[bool],
    fit_intercept: bool,
    has_scale: bool,
    has_shape: bool,
) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let exact_rows: Vec<usize> = is_exact
        .iter()
        .enumerate()
        .filter_map(|(i, &ex)| ex.then_some(i))
        .collect();

    let use_rows: Vec<usize> = if exact_rows.len() >= p + 2 {
        exact_rows
    } else {
        (0..n).collect()
    };
    let m = use_rows.len();
    let d_lin = p + usize::from(fit_intercept);

    let mut coef = vec![0.0_f64; d_lin];
    let mut resid_sd = 1.0_f64;

    if d_lin > 0 && m > 0 {
        let mut x_sub = Mat::<f64>::zeros(m, d_lin);
        let mut y_sub = Col::<f64>::zeros(m);
        for (r_idx, &row) in use_rows.iter().enumerate() {
            y_sub[r_idx] = log_t[row];
            let offset = usize::from(fit_intercept);
            if fit_intercept {
                x_sub[(r_idx, 0)] = 1.0;
            }
            for j in 0..p {
                x_sub[(r_idx, offset + j)] = x[(row, j)];
            }
        }
        if let Ok(qr) = ColPivQrSolver::factor(x_sub.as_ref(), None)
            && let Ok(sol) = qr.solve_ls(y_sub.as_ref())
        {
            for j in 0..d_lin {
                if sol[j].is_finite() {
                    coef[j] = sol[j];
                }
            }
            if let Ok(preds) = mat_vec_mul(x_sub.as_ref(), &coef) {
                let resids: Vec<f64> = (0..m).map(|r_idx| y_sub[r_idx] - preds[r_idx]).collect();
                let norm = l2_norm(&resids);
                let df = (m.saturating_sub(d_lin)).max(1) as f64;
                let sd = norm / df.sqrt();
                if sd.is_finite() && sd > 0.05 {
                    resid_sd = sd.clamp(0.1, 5.0);
                }
            }
        }
    }

    let mut theta = coef;
    if has_scale {
        theta.push(resid_sd.ln());
    }
    if has_shape {
        // Start at q = 0.5 (smooth interior between LogNormal q=0 and Weibull q=1).
        theta.push(0.5);
    }
    theta
}

/// QR-OLS warm-start on $\ln(T)$ for location-scale AFT initialization.
fn init_loc_scale_theta(
    x: MatRef<'_, f64>,
    obs: &[CensorObs],
    fit_intercept: bool,
    has_scale: bool,
    has_shape: bool,
) -> Vec<f64> {
    let n = x.nrows();
    let mut log_t = Vec::with_capacity(n);
    let mut is_exact = Vec::with_capacity(n);
    for &o in obs {
        let (t_rep, ex) = match o {
            CensorObs::Exact(t) => (t, true),
            CensorObs::Right(t) | CensorObs::Left(t) => (t, false),
            CensorObs::Interval(lo, hi) => ((lo * hi).sqrt(), false),
        };
        log_t.push(t_rep.ln());
        is_exact.push(ex);
    }
    init_loc_scale_theta_from_log_t(x, &log_t, &is_exact, fit_intercept, has_scale, has_shape)
}

/// Reject formula clauses unsupported by [`AftModel`] (LHS response when `~` is present,
/// `offset(...)`, absorbed `| fe`, IV `| (endog ~ z)`, and `random_effects`).
fn validate_aft_formula_clauses(formula: &str, parsed: &Formula, caller: &str) -> SoResult<()> {
    if formula.contains('~') && parsed.lhs.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: AFT formulas must be one-sided RHS expressions (`~ x1 + x2` or `x1 + x2`); specify survival time and event via `duration_col` and `event_col`"
        )));
    }
    if !parsed.offsets.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: `offset(...)` formula terms are not supported by AftModel"
        )));
    }
    if !parsed.fe_terms.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: absorbed fixed-effects clauses `| fe` are not supported by AftModel"
        )));
    }
    if parsed.iv.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: IV formula clauses `| (endog ~ z)` are not supported by AftModel"
        )));
    }
    if !parsed.random_effects.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: mixed-effects random_effects `( ... | group )` clauses are not supported by AftModel"
        )));
    }
    Ok(())
}

impl AftModel {
    /// Fit a parametric Accelerated Failure Time model to right-censored survival data.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf` inputs, `Weights::Sampling`
    /// with `robust == false` and no `clusters`, non-positive durations, mismatched dimensions,
    /// invalid configuration, or optimization / Hessian failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        family: AftFamily,
        config: &AftConfig,
    ) -> SoResult<AftFit> {
        config.missing.validate_for_estimation("AftModel::fit")?;
        let n_raw = durations.len();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "AftModel::fit".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if events.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "events".to_owned(),
                expected: n_raw,
                actual: events.len(),
            });
        }
        if x.nrows() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "design matrix rows".to_owned(),
                expected: n_raw,
                actual: x.nrows(),
            });
        }
        let allow_zero =
            config.fit_intercept || matches!(family, AftFamily::PiecewiseExponential { .. });
        let p = x.ncols();
        if !allow_zero && p == 0 {
            return Err(SoError::InvalidInput(
                "design matrix must have at least one covariate column".to_owned(),
            ));
        }
        config.validate_aux_lengths(n_raw)?;

        if config.missing == MissingPolicy::Raise {
            validate_design_survival(x, durations, events, true, allow_zero)?;
            let obs: Vec<CensorObs> = durations
                .iter()
                .zip(events.iter())
                .map(|(&t, &e)| {
                    if e {
                        CensorObs::Exact(t)
                    } else {
                        CensorObs::Right(t)
                    }
                })
                .collect();
            return Self::fit_obs(x, &obs, family, config, n_raw);
        }

        // MissingPolicy::Omit: unconditionally reject ±Inf across durations, X, and weights,
        // and omit NaN rows listwise.
        let x_cols: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
            .collect();
        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 2);
        scan_cols.push(("durations", durations));
        for col in &x_cols {
            scan_cols.push(("x", col.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let cfg_sub = subset_aft_config(config, &kept_rows, n_raw)?;

        if kept_rows.len() == n_raw {
            validate_design_survival(x, durations, events, true, allow_zero)?;
            let obs: Vec<CensorObs> = durations
                .iter()
                .zip(events.iter())
                .map(|(&t, &e)| {
                    if e {
                        CensorObs::Exact(t)
                    } else {
                        CensorObs::Right(t)
                    }
                })
                .collect();
            return Self::fit_obs(x, &obs, family, &cfg_sub, n_raw);
        }

        let n_ret = kept_rows.len();
        let x_sub = Mat::from_fn(n_ret, p, |r, j| x[(kept_rows[r], j)]);
        let dur_sub: Vec<f64> = kept_rows.iter().map(|&i| durations[i]).collect();
        let ev_sub: Vec<bool> = kept_rows.iter().map(|&i| events[i]).collect();
        validate_design_survival(x_sub.as_ref(), &dur_sub, &ev_sub, true, allow_zero)?;
        let obs: Vec<CensorObs> = dur_sub
            .iter()
            .zip(ev_sub.iter())
            .map(|(&t, &e)| {
                if e {
                    CensorObs::Exact(t)
                } else {
                    CensorObs::Right(t)
                }
            })
            .collect();
        Self::fit_obs(x_sub.as_ref(), &obs, family, &cfg_sub, n_raw)
    }

    /// Fit a parametric AFT model from a Wilkinson–Rogers RHS formula string and
    /// a zero-copy [`TableView`].
    ///
    /// Uses [`Formula::materialize_with_aux`] to atomically listwise-align `duration_col`,
    /// `event_col`, `weights`, `clusters`, and formula predictors (excluding `duration_col`
    /// and `event_col` from `~ .` wildcard expansion and rejecting `±Inf` unconditionally).
    ///
    /// For location-scale families (`Weibull`, `Exponential`, `LogNormal`, `LogLogistic`,
    /// `GeneralizedGamma`), an explicit or default formula `(Intercept)` maps onto
    /// `AftConfig::fit_intercept = true` (and `~ 0 + ...` / `~ ... - 1` sets `fit_intercept = false`).
    /// For `PiecewiseExponential`, any formula `(Intercept)` is stripped because interval
    /// baseline log-hazards absorb the baseline level.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `config.missing` is `MissingPolicy::Propagate`, formula parsing,
    /// auxiliary alignment, column extraction, or AFT estimation fails.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        duration_col: &str,
        event_col: &str,
        family: AftFamily,
        config: &AftConfig,
    ) -> SoResult<AftFit> {
        config
            .missing
            .validate_for_estimation("AftModel::fit_formula")?;
        let n_raw = table.nrows();
        config.validate_aux_lengths(n_raw)?;

        let normalized = if formula.contains('~') {
            formula.to_owned()
        } else {
            format!("~ {formula}")
        };
        let parsed = Formula::parse(&normalized)?;
        validate_aft_formula_clauses(formula, &parsed, "AftModel::fit_formula")?;
        let aux_table_cols = [duration_col, event_col];
        validate_formula_lossless_i64_excluding(
            &parsed,
            table,
            &aux_table_cols,
            "AftModel::fit_formula",
        )?;

        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = config.weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        let dm =
            parsed.materialize_with_aux(table, config.missing, &aux_numeric, &aux_table_cols)?;

        let durations = extract_duration_column_lossless_kept(
            table,
            duration_col,
            &dm.kept_rows,
            "AftModel::fit_formula",
        )?;
        let events = extract_event_column_kept(table, event_col, &dm.kept_rows)?;

        let has_int = dm.col_names.first().is_some_and(|c| c == "(Intercept)");
        let (x_mat, col_names) = if has_int {
            let p_eff = dm.ncols().saturating_sub(1);
            let stripped = Mat::from_fn(dm.nrows(), p_eff, |i, j| dm.x[(i, j + 1)]);
            (stripped, dm.col_names[1..].to_vec())
        } else {
            (dm.x.clone(), dm.col_names.clone())
        };

        let mut eff_cfg = subset_aft_config(config, &dm.kept_rows, n_raw)?;
        eff_cfg.col_names = Some(col_names);
        eff_cfg.fit_intercept =
            has_int && !matches!(family, AftFamily::PiecewiseExponential { .. });

        let allow_zero =
            eff_cfg.fit_intercept || matches!(family, AftFamily::PiecewiseExponential { .. });
        validate_design_survival(x_mat.as_ref(), &durations, &events, true, allow_zero)?;
        let obs: Vec<CensorObs> = durations
            .iter()
            .zip(events.iter())
            .map(|(&t, &e)| {
                if e {
                    CensorObs::Exact(t)
                } else {
                    CensorObs::Right(t)
                }
            })
            .collect();
        let mut fit = Self::fit_obs(x_mat.as_ref(), &obs, family, &eff_cfg, n_raw)?;
        fit.encoding = Some(dm.encoding);
        Ok(fit)
    }

    /// Fit a parametric AFT model to arbitrary exact, right-, left-, or interval-censored lifetimes.
    ///
    /// Observation `i` is interpreted via `(lower[i], upper[i])`:
    /// - `lower == upper` (finite, $> 0$): exact event at `lower`.
    /// - `lower > 0`, `upper == +inf`: right-censored at `lower`.
    /// - `lower == 0`, `0 < upper < +inf`: left-censored at `upper`.
    /// - `0 < lower < upper < +inf`: interval-censored on $[l_i, u_i]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid bounds, mismatched dimensions, or optimization failure.
    pub fn fit_interval(
        x: MatRef<'_, f64>,
        lower: &[f64],
        upper: &[f64],
        family: AftFamily,
        config: &AftConfig,
    ) -> SoResult<AftFit> {
        config
            .missing
            .validate_for_estimation("AftModel::fit_interval")?;
        let n_raw = lower.len();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "AftModel::fit_interval".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if upper.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "upper".to_owned(),
                expected: n_raw,
                actual: upper.len(),
            });
        }
        if x.nrows() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "design matrix rows".to_owned(),
                expected: n_raw,
                actual: x.nrows(),
            });
        }
        let allow_zero =
            config.fit_intercept || matches!(family, AftFamily::PiecewiseExponential { .. });
        let p = x.ncols();
        if !allow_zero && p == 0 {
            return Err(SoError::InvalidInput(
                "design matrix must have at least one covariate column".to_owned(),
            ));
        }
        config.validate_aux_lengths(n_raw)?;

        let (x_owned, lo_vec, hi_vec, cfg_eff) = if config.missing == MissingPolicy::Omit {
            let mut valid = vec![true; n_raw];
            for i in 0..n_raw {
                if lower[i].is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "lower".to_owned(),
                        index: i,
                    });
                }
                if upper[i].is_infinite() && upper[i].is_sign_negative() {
                    return Err(SoError::NonFiniteInput {
                        name: "upper".to_owned(),
                        index: i,
                    });
                }
                if lower[i].is_nan() || upper[i].is_nan() {
                    valid[i] = false;
                }
            }
            for j in 0..p {
                for (i, v_slot) in valid.iter_mut().enumerate() {
                    let v = x[(i, j)];
                    if v.is_infinite() {
                        return Err(SoError::NonFiniteInput {
                            name: "x".to_owned(),
                            index: i,
                        });
                    }
                    if v.is_nan() {
                        *v_slot = false;
                    }
                }
            }
            if let Some(w_raw) = config.weights.as_slice() {
                for (i, (&wi, v_slot)) in w_raw.iter().zip(valid.iter_mut()).enumerate() {
                    if wi.is_infinite() {
                        return Err(SoError::NonFiniteInput {
                            name: "weights".to_owned(),
                            index: i,
                        });
                    }
                    if wi.is_nan() {
                        *v_slot = false;
                    }
                }
            }
            let kept: Vec<usize> = valid
                .into_iter()
                .enumerate()
                .filter_map(|(i, ok)| ok.then_some(i))
                .collect();
            if kept.is_empty() {
                return Err(SoError::InsufficientObservations {
                    context: "AftModel::fit_interval (all rows dropped by MissingPolicy::Omit)"
                        .to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            let cfg_sub = subset_aft_config(config, &kept, n_raw)?;
            let x_sub = Mat::from_fn(kept.len(), p, |r, j| x[(kept[r], j)]);
            let lo_sub: Vec<f64> = kept.iter().map(|&i| lower[i]).collect();
            let hi_sub: Vec<f64> = kept.iter().map(|&i| upper[i]).collect();
            (x_sub, lo_sub, hi_sub, cfg_sub)
        } else {
            validate_finite_mat("x", x)?;
            (
                x.to_owned_mat(),
                lower.to_vec(),
                upper.to_vec(),
                config.clone(),
            )
        };

        let n = lo_vec.len();
        let mut obs = Vec::with_capacity(n);
        for i in 0..n {
            let lo = lo_vec[i];
            let hi = hi_vec[i];
            if lo.is_nan() || lo.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "lower".to_owned(),
                    index: i,
                });
            }
            if hi.is_nan() || (hi.is_infinite() && hi.is_sign_negative()) {
                return Err(SoError::NonFiniteInput {
                    name: "upper".to_owned(),
                    index: i,
                });
            }
            if lo < 0.0 || hi <= 0.0 || lo > hi {
                return Err(SoError::InvalidInput(format!(
                    "invalid censoring interval [{lo}, {hi}] at index {i}"
                )));
            }
            if hi.is_infinite() {
                if lo <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "uninformative interval [0, +inf) at index {i}"
                    )));
                }
                obs.push(CensorObs::Right(lo));
            } else if lo == 0.0 {
                obs.push(CensorObs::Left(hi));
            } else if lo == hi {
                obs.push(CensorObs::Exact(lo));
            } else {
                obs.push(CensorObs::Interval(lo, hi));
            }
        }

        Self::fit_obs(x_owned.as_ref(), &obs, family, &cfg_eff, n_raw)
    }

    fn fit_obs(
        x: MatRef<'_, f64>,
        obs: &[CensorObs],
        family: AftFamily,
        config: &AftConfig,
        n_obs_raw: usize,
    ) -> SoResult<AftFit> {
        family.validate()?;
        let n = x.nrows();
        let p = x.ncols();
        config.validate(n)?;

        let use_robust = config.robust || config.clusters.is_some();
        if config.weights.kind() == WeightKind::Sampling && !use_robust {
            return Err(SoError::InvalidInput(
                "AftModel with Weights::Sampling requires Huber-White robust or cluster-robust sandwich SEs (set `robust = true` or supply `clusters`); classical inverse-information SEs are invalid under sampling weights"
                    .to_owned(),
            ));
        }

        let prep_w = prepare_typed_weights(&config.weights, n)?;
        let weights = prep_w.values;
        let weight_kind = prep_w.kind;
        let n_active = prep_w.n_active;
        let n_eff = prep_w.n_eff;
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;

        // Extract strictly active rows (`w_i > 0.0`) so zero-weight dead rows never affect
        // rank checks, column equilibration, OLS warm-start, likelihood, Hessian, or sandwich.
        let active_idx: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
        let x_act = if n_active == n {
            x.to_owned_mat()
        } else {
            Mat::from_fn(n_active, p, |r, j| x[(active_idx[r], j)])
        };
        let obs_act: Vec<CensorObs> = active_idx.iter().map(|&i| obs[i]).collect();
        let w_act: Vec<f64> = active_idx.iter().map(|&i| weights[i]).collect();
        let clusters_act: Option<Vec<usize>> = config
            .clusters
            .as_ref()
            .map(|cl| active_idx.iter().map(|&i| cl[i]).collect());

        let n_events = if weight_kind == WeightKind::Frequency {
            let mut total: u64 = 0;
            for (&o, &wi) in obs_act.iter().zip(w_act.iter()) {
                if matches!(o, CensorObs::Exact(_)) {
                    total = total.saturating_add(wi.round() as u64);
                }
            }
            usize::try_from(total).unwrap_or(usize::MAX)
        } else {
            obs_act
                .iter()
                .filter(|o| matches!(o, CensorObs::Exact(_)))
                .count()
        };

        if let AftFamily::PiecewiseExponential { ref knots } = family {
            return Self::fit_piecewise_exp(
                x_act.as_ref(),
                &obs_act,
                knots,
                &w_act,
                weight_kind,
                clusters_act.as_deref(),
                &col_names,
                config,
                n,
                n_obs_raw,
                n_active,
                n_eff,
                n_events,
                use_robust,
            );
        }

        let kind = match family {
            AftFamily::Weibull => LocScaleKind::Weibull,
            AftFamily::Exponential => LocScaleKind::Exponential,
            AftFamily::LogNormal => LocScaleKind::LogNormal,
            AftFamily::LogLogistic => LocScaleKind::LogLogistic,
            AftFamily::GeneralizedGamma => LocScaleKind::GeneralizedGamma,
            AftFamily::PiecewiseExponential { .. } => {
                return Err(SoError::UnsupportedOperation(
                    "unreachable PiecewiseExponential branch".to_owned(),
                ));
            }
        };

        if config.ridge == 0.0 {
            check_design_full_rank(x_act.as_ref(), config.fit_intercept, "AftModel::fit")?;
        }

        let (x_opt_owned, centers, scales) = if config.ridge == 0.0 && p > 0 {
            equilibrate_design(x_act.as_ref(), config.fit_intercept)?
        } else {
            (x_act, vec![0.0; p], vec![1.0; p])
        };

        let has_scale = !matches!(kind, LocScaleKind::Exponential);
        let has_shape = matches!(kind, LocScaleKind::GeneralizedGamma);
        let can_use_fast_newton = !has_shape
            && obs_act
                .iter()
                .all(|o| matches!(o, CensorObs::Exact(_) | CensorObs::Right(_)));

        let (theta_eq, ll, vcov_eq, converged, iterations) = if can_use_fast_newton {
            let mut t_vals = Vec::with_capacity(n_active);
            let mut is_exact = Vec::with_capacity(n_active);
            for (idx, &o) in obs_act.iter().enumerate() {
                let (t, exact) = match o {
                    CensorObs::Exact(t) => (t, true),
                    CensorObs::Right(t) => (t, false),
                    CensorObs::Left(_) | CensorObs::Interval(_, _) => {
                        return Err(SoError::UnsupportedOperation(
                            "unexpected left/interval observation in exact/right AFT fast path"
                                .to_owned(),
                        ));
                    }
                };
                if !t.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "durations".to_owned(),
                        index: idx,
                    });
                }
                if t <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "AFT durations must be strictly positive, got {t} at index {idx}"
                    )));
                }
                t_vals.push(t);
                is_exact.push(exact);
            }
            let mut log_t = vec![0.0_f64; n_active];
            vml_ln_into(&t_vals, &mut log_t)?;
            validate_finite_slice("log_t", &log_t)?;
            drop(t_vals);

            let x0 = init_loc_scale_theta_from_log_t(
                x_opt_owned.as_ref(),
                &log_t,
                &is_exact,
                config.fit_intercept,
                has_scale,
                false,
            );
            let mut fast = FastLocScaleAftObj::new(
                kind,
                x_opt_owned.as_ref(),
                &log_t,
                &is_exact,
                &w_act,
                config.fit_intercept,
                config.ridge,
            )?;

            let (theta_eq, ll, inv_hess_eq, converged, iterations) =
                if let Some(ns) = solve_mle_newton(&mut fast, &x0, &config.optim) {
                    (ns.theta, ns.ll_unpen, ns.inv_hess, true, ns.iterations)
                } else {
                    let obj = LocScaleAftObj {
                        kind,
                        x: x_opt_owned.as_ref(),
                        obs: &obs_act,
                        weights: &w_act,
                        fit_intercept: config.fit_intercept,
                        ridge: config.ridge,
                    };
                    let opt = solve_mle(&obj, &x0, &config.optim)?;
                    if !opt.converged {
                        return Err(SoError::ConvergenceFailure {
                            algorithm: "AftModel MLE".to_owned(),
                            iterations: opt.iterations,
                            detail: format!(
                                "failed to converge within {} iterations (grad_norm = {:.3e})",
                                config.optim.max_iter, opt.grad_norm
                            ),
                        });
                    }
                    let theta_fb = opt.x;
                    let d_fb = theta_fb.len();
                    let mut grad_fb = vec![0.0_f64; d_fb];
                    let mut hess_fb = Mat::<f64>::zeros(d_fb, d_fb);
                    let (ll_fb, inv_h_fb) = if let Ok((_, ll_an)) =
                        fast.value_grad_hess(&theta_fb, &mut grad_fb, &mut hess_fb)
                        && let Ok(inv_an) = invert_symmetric_spd(hess_fb.as_ref(), "AftModel::fit")
                    {
                        (ll_an, inv_an)
                    } else {
                        let ll_raw = obj.eval_unpenalized_ll(&theta_fb)?;
                        let h_fd = hessian_from_grad(&obj, &theta_fb)?;
                        let inv_fd = invert_symmetric_spd(h_fd.as_ref(), "AftModel::fit")?;
                        (ll_raw, inv_fd)
                    };
                    (theta_fb, ll_fb, inv_h_fb, opt.converged, opt.iterations)
                };

            let vcov_eq = if use_robust {
                let unit_sc = fast.unit_scores(&theta_eq)?;
                compute_lin_wei_vcov(
                    inv_hess_eq.as_ref(),
                    unit_sc.as_ref(),
                    &w_act,
                    weight_kind,
                    clusters_act.as_deref(),
                )?
            } else {
                inv_hess_eq
            };
            (theta_eq, ll, vcov_eq, converged, iterations)
        } else {
            let obj = LocScaleAftObj {
                kind,
                x: x_opt_owned.as_ref(),
                obs: &obs_act,
                weights: &w_act,
                fit_intercept: config.fit_intercept,
                ridge: config.ridge,
            };

            let x0 = init_loc_scale_theta(
                x_opt_owned.as_ref(),
                &obs_act,
                config.fit_intercept,
                has_scale,
                has_shape,
            );
            let opt = if has_shape {
                let d_lin = p + usize::from(config.fit_intercept);
                let mut box_spec = vec![(None, None); d_lin];
                // Bound log(sigma) in [-12, 12] and Prentice shape q in [-20, 20] so small-sample
                // boundary-degenerate likelihoods converge cleanly with exact KKT projected gradient.
                box_spec.push((Some(-12.0), Some(12.0)));
                box_spec.push((Some(-20.0), Some(20.0)));
                let bounds = Bounds::new(box_spec)?;
                solve_mle_bounded(&obj, &x0, &bounds, &config.optim)?
            } else {
                solve_mle(&obj, &x0, &config.optim)?
            };
            if !opt.converged {
                return Err(SoError::ConvergenceFailure {
                    algorithm: "AftModel MLE".to_owned(),
                    iterations: opt.iterations,
                    detail: format!(
                        "failed to converge within {} iterations (grad_norm = {:.3e})",
                        config.optim.max_iter, opt.grad_norm
                    ),
                });
            }
            let theta_eq = opt.x;
            let ll = obj.eval_unpenalized_ll(&theta_eq)?;

            let hess = hessian_from_grad(&obj, &theta_eq)?;
            let inv_hess_eq = invert_symmetric_spd(hess.as_ref(), "AftModel::fit")?;
            let vcov_eq = if use_robust {
                let unit_sc = obj.unit_scores(&theta_eq)?;
                compute_lin_wei_vcov(
                    inv_hess_eq.as_ref(),
                    unit_sc.as_ref(),
                    &w_act,
                    weight_kind,
                    clusters_act.as_deref(),
                )?
            } else {
                inv_hess_eq
            };
            (theta_eq, ll, vcov_eq, opt.converged, opt.iterations)
        };

        let (theta, vcov) = if config.ridge == 0.0 && p > 0 {
            let intercept_idx: &[usize] = if config.fit_intercept { &[0] } else { &[] };
            unscale_affine_params_vcov(
                &theta_eq,
                vcov_eq.as_ref(),
                intercept_idx,
                usize::from(config.fit_intercept),
                -1.0,
                &centers,
                &scales,
            )?
        } else {
            (theta_eq, vcov_eq)
        };

        let mut param_names = Vec::with_capacity(theta.len());
        if config.fit_intercept {
            param_names.push("(Intercept)".to_owned());
        }
        param_names.extend(col_names.iter().cloned());
        if has_scale {
            param_names.push("log(sigma)".to_owned());
        }
        if has_shape {
            param_names.push("q".to_owned());
        }

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            build_wald_inference(&theta, &std_errors, config.alpha)?;

        let (intercept_val, beta_slice, sigma, q_val) =
            unpack_loc_scale_theta(kind, p, config.fit_intercept, &theta)?;
        let k_params = theta.len() as f64;
        let (aic, bic) = if weight_kind == WeightKind::Sampling {
            (f64::NAN, f64::NAN)
        } else {
            (
                -2.0 * ll + 2.0 * k_params,
                -2.0 * ll + k_params * n_eff.ln(),
            )
        };

        Ok(AftFit {
            family,
            coefficients: beta_slice.to_vec(),
            intercept: if config.fit_intercept {
                Some(intercept_val)
            } else {
                None
            },
            scale: sigma,
            log_scale: sigma.ln(),
            shape: if has_shape { Some(q_val) } else { None },
            piecewise_log_hazards: None,
            vcov,
            param_names,
            params: theta,
            std_errors,
            z_values,
            p_values,
            conf_int,
            log_likelihood: ll,
            aic,
            bic,
            n_obs: n,
            n_events,
            robust: use_robust,
            n_clusters: count_active_clusters(&w_act, clusters_act.as_deref()),
            weight_kind,
            n_obs_raw,
            n_active,
            n_eff,
            converged,
            iterations,
            col_names,
            alpha: config.alpha,
            encoding: None,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal piecewise-exponential MLE fit carrying ADR-005 weight and sample-lineage metadata"
    )]
    fn fit_piecewise_exp(
        x: MatRef<'_, f64>,
        obs: &[CensorObs],
        knots: &[f64],
        weights: &[f64],
        weight_kind: WeightKind,
        clusters: Option<&[usize]>,
        col_names: &[String],
        config: &AftConfig,
        n_obs: usize,
        n_obs_raw: usize,
        n_active: usize,
        n_eff: f64,
        n_events: usize,
        use_robust: bool,
    ) -> SoResult<AftFit> {
        let p = x.ncols();
        let m_bins = knots.len() + 1;
        if config.ridge == 0.0 {
            check_design_full_rank(x, true, "AftModel::fit(PiecewiseExponential)")?;
        }
        let (x_opt_owned, centers, scales) = if config.ridge == 0.0 && p > 0 {
            equilibrate_design(x, true)?
        } else {
            (x.to_owned_mat(), vec![0.0; p], vec![1.0; p])
        };
        let obj = PiecewiseExpObj {
            knots,
            x: x_opt_owned.as_ref(),
            obs,
            weights,
            ridge: config.ridge,
        };

        // Nelson-Aalen per-bin warm start for baseline log-hazards alpha_m.
        let mut bin_events = vec![0.0_f64; m_bins];
        let mut bin_exposure = vec![0.0_f64; m_bins];
        for (i, &o) in obs.iter().enumerate() {
            let wi = weights[i];
            match o {
                CensorObs::Exact(t) => {
                    let (b, exps) = obj.bin_and_exposures(t);
                    bin_events[b] += wi;
                    for m in 0..m_bins {
                        bin_exposure[m] += wi * exps[m];
                    }
                }
                CensorObs::Right(t) | CensorObs::Left(t) => {
                    let (_, exps) = obj.bin_and_exposures(t);
                    for m in 0..m_bins {
                        bin_exposure[m] += wi * exps[m];
                    }
                }
                CensorObs::Interval(lo, hi) => {
                    let mid = 0.5 * (lo + hi);
                    let (b, exps) = obj.bin_and_exposures(mid);
                    bin_events[b] += wi;
                    for m in 0..m_bins {
                        bin_exposure[m] += wi * exps[m];
                    }
                }
            }
        }

        if config.ridge == 0.0 {
            for (m, &ev_m) in bin_events.iter().enumerate() {
                if ev_m <= 0.0 {
                    let lo = if m == 0 { 0.0 } else { knots[m - 1] };
                    let hi = if m < knots.len() {
                        knots[m]
                    } else {
                        f64::INFINITY
                    };
                    return Err(SoError::SingularMatrix(format!(
                        "PiecewiseExponential interval {m} [{lo}, {hi}) has zero observed events; baseline hazard alpha_{m} is unidentifiable"
                    )));
                }
            }
        }

        let mut x0 = Vec::with_capacity(m_bins + p);
        for m in 0..m_bins {
            let rate = (bin_events[m] + 0.5) / (bin_exposure[m] + 1e-3);
            x0.push(rate.ln().clamp(-15.0, 15.0));
        }
        x0.resize(m_bins + p, 0.0);

        let opt = solve_mle(&obj, &x0, &config.optim)?;
        if !opt.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "AftModel(PiecewiseExponential) MLE".to_owned(),
                iterations: opt.iterations,
                detail: format!(
                    "failed to converge within {} iterations (grad_norm = {:.3e})",
                    config.optim.max_iter, opt.grad_norm
                ),
            });
        }
        let theta_eq = opt.x;

        // Unpenalized log-likelihood
        let obj_unpen = PiecewiseExpObj {
            knots,
            x: x_opt_owned.as_ref(),
            obs,
            weights,
            ridge: 0.0,
        };
        let ll = -obj_unpen.value(&theta_eq)?;

        let hess = hessian_from_grad(&obj, &theta_eq)?;
        let inv_hess_eq =
            invert_symmetric_spd(hess.as_ref(), "AftModel::fit(PiecewiseExponential)")?;
        let vcov_eq = if use_robust {
            let unit_sc = obj_unpen.unit_scores(&theta_eq)?;
            compute_lin_wei_vcov(
                inv_hess_eq.as_ref(),
                unit_sc.as_ref(),
                weights,
                weight_kind,
                clusters,
            )?
        } else {
            inv_hess_eq
        };

        let (theta, vcov) = if config.ridge == 0.0 && p > 0 {
            let bin_indices: Vec<usize> = (0..m_bins).collect();
            unscale_affine_params_vcov(
                &theta_eq,
                vcov_eq.as_ref(),
                &bin_indices,
                m_bins,
                1.0,
                &centers,
                &scales,
            )?
        } else {
            (theta_eq, vcov_eq)
        };
        let alpha_hat = theta[..m_bins].to_vec();
        let beta_hat = theta[m_bins..].to_vec();

        let mut param_names = Vec::with_capacity(m_bins + p);
        for m in 0..m_bins {
            param_names.push(format!("log_hazard[{m}]"));
        }
        param_names.extend(col_names.iter().cloned());

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            build_wald_inference(&theta, &std_errors, config.alpha)?;

        let k_params = theta.len() as f64;
        let (aic, bic) = if weight_kind == WeightKind::Sampling {
            (f64::NAN, f64::NAN)
        } else {
            (
                -2.0 * ll + 2.0 * k_params,
                -2.0 * ll + k_params * n_eff.ln(),
            )
        };

        Ok(AftFit {
            family: AftFamily::PiecewiseExponential {
                knots: knots.to_vec(),
            },
            coefficients: beta_hat,
            intercept: None,
            scale: 1.0,
            log_scale: 0.0,
            shape: None,
            piecewise_log_hazards: Some(alpha_hat),
            vcov,
            param_names,
            params: theta,
            std_errors,
            z_values,
            p_values,
            conf_int,
            log_likelihood: ll,
            aic,
            bic,
            n_obs,
            n_events,
            robust: use_robust,
            n_clusters: count_active_clusters(weights, clusters),
            weight_kind,
            n_obs_raw,
            n_active,
            n_eff,
            converged: opt.converged,
            iterations: opt.iterations,
            col_names: col_names.to_vec(),
            alpha: config.alpha,
            encoding: None,
        })
    }
}

impl AftFit {
    fn compute_mu(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "AftFit covariate columns".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;
        let base = self.intercept.unwrap_or(0.0);
        let n = x.nrows();
        let mut out = vec![base; n];
        if n > 0 && p > 0 {
            mat_vec_update(1.0, &mut out, 1.0, x, &self.coefficients)?;
        }
        Ok(out)
    }

    /// Predict the conditional median survival time $\operatorname{Median}(T \mid x_i)$ for each row of `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `x` or numerical failure.
    pub fn predict_median(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let mus = self.compute_mu(x)?;
        let mut out = Vec::with_capacity(mus.len());
        match &self.family {
            AftFamily::Weibull => {
                let shape = 1.0 / self.scale;
                for mu in mus {
                    let dist = Weibull::new(shape, mu.exp())?;
                    out.push(dist.ppf(0.5));
                }
            }
            AftFamily::Exponential => {
                for mu in mus {
                    let dist = Exponential::new((-mu).exp())?;
                    out.push(dist.ppf(0.5));
                }
            }
            AftFamily::LogNormal => {
                for mu in mus {
                    let dist = LogNormal::new(mu, self.scale)?;
                    out.push(dist.ppf(0.5));
                }
            }
            AftFamily::LogLogistic => {
                let shape = 1.0 / self.scale;
                for mu in mus {
                    let dist = LogLogistic::new(shape, mu.exp())?;
                    out.push(dist.ppf(0.5));
                }
            }
            AftFamily::GeneralizedGamma => {
                let q = self.shape.unwrap_or(1.0);
                let z_med = if q.abs() < 1e-4 {
                    -(q / 3.0)
                } else {
                    let k = 1.0 / (q * q);
                    let w_med = gammaincinv(k, 0.5);
                    (w_med / k).ln() / q
                };
                for mu in mus {
                    out.push((mu + self.scale * z_med).exp());
                }
            }
            AftFamily::PiecewiseExponential { knots } => {
                let log_haz = self.piecewise_log_hazards.as_deref().ok_or_else(|| {
                    SoError::InvalidInput("missing piecewise log-hazards".to_owned())
                })?;
                let target_h = LN_2;
                for lin in mus {
                    let mut rem = target_h;
                    let mut prev = 0.0_f64;
                    let mut med = None;
                    for (m, &k) in knots.iter().enumerate() {
                        let h_m = (log_haz[m] - lin).exp();
                        let cap = h_m * (k - prev);
                        if rem <= cap {
                            med = Some(prev + rem / h_m);
                            break;
                        }
                        rem -= cap;
                        prev = k;
                    }
                    let val = med.unwrap_or_else(|| {
                        let h_last = (log_haz[knots.len()] - lin).exp();
                        prev + rem / h_last
                    });
                    out.push(val);
                }
            }
        }
        Ok(out)
    }

    /// Predict the conditional expected lifetime $\mathbb{E}[T \mid x_i]$ for each row of `x`.
    ///
    /// Returns `None` entries when the theoretical expectation diverges (e.g., `LogLogistic` with
    /// $\hat{\sigma} \ge 1$, or `GeneralizedGamma` with $\hat{q} < 0$ and $\hat{\sigma} \ge -1/\hat{q}$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `x`.
    pub fn predict_expectation(&self, x: MatRef<'_, f64>) -> SoResult<Vec<Option<f64>>> {
        let mus = self.compute_mu(x)?;
        let mut out = Vec::with_capacity(mus.len());
        match &self.family {
            AftFamily::Weibull => {
                let shape = 1.0 / self.scale;
                for mu in mus {
                    let dist = Weibull::new(shape, mu.exp())?;
                    out.push(dist.mean());
                }
            }
            AftFamily::Exponential => {
                for mu in mus {
                    let dist = Exponential::new((-mu).exp())?;
                    out.push(dist.mean());
                }
            }
            AftFamily::LogNormal => {
                for mu in mus {
                    let dist = LogNormal::new(mu, self.scale)?;
                    out.push(dist.mean());
                }
            }
            AftFamily::LogLogistic => {
                for mu in mus {
                    if self.scale >= 1.0 {
                        out.push(None);
                    } else {
                        let factor = (PI * self.scale) / (PI * self.scale).sin();
                        out.push(Some(mu.exp() * factor));
                    }
                }
            }
            AftFamily::GeneralizedGamma => {
                let q = self.shape.unwrap_or(1.0);
                if q.abs() < 1e-4 {
                    for mu in mus {
                        out.push(Some((mu + 0.5 * self.scale * self.scale).exp()));
                    }
                } else {
                    let k = 1.0 / (q * q);
                    let shift = self.scale / q;
                    if k + shift <= 0.0 {
                        out.resize(mus.len(), None);
                    } else {
                        let log_factor = -shift * k.ln() + lgamma(k + shift) - lgamma(k);
                        for mu in mus {
                            out.push(Some((mu + log_factor).exp()));
                        }
                    }
                }
            }
            AftFamily::PiecewiseExponential { knots } => {
                let log_haz = self.piecewise_log_hazards.as_deref().ok_or_else(|| {
                    SoError::InvalidInput("missing piecewise log-hazards".to_owned())
                })?;
                for lin in mus {
                    let mut mean_acc = 0.0_f64;
                    let mut cum_h = 0.0_f64;
                    let mut prev = 0.0_f64;
                    for (m, &k) in knots.iter().enumerate() {
                        let h_m = (log_haz[m] - lin).exp();
                        let dt = k - prev;
                        let s_prev = (-cum_h).exp();
                        let area = if h_m * dt < 1e-7 {
                            s_prev * dt * (1.0 - 0.5 * h_m * dt)
                        } else {
                            s_prev * (-(-h_m * dt).exp_m1()) / h_m
                        };
                        mean_acc += area;
                        cum_h += h_m * dt;
                        prev = k;
                    }
                    let h_last = (log_haz[knots.len()] - lin).exp();
                    mean_acc += (-cum_h).exp() / h_last;
                    out.push(Some(mean_acc));
                }
            }
        }
        Ok(out)
    }

    /// Predict the conditional survival probability matrix $\hat{S}(t_m \mid x_i)$ of shape
    /// `(x.nrows(), times.len())`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `x` or negative/non-finite `times`.
    pub fn predict_survival_function(
        &self,
        x: MatRef<'_, f64>,
        times: &[f64],
    ) -> SoResult<Mat<f64>> {
        validate_finite_slice("times", times)?;
        for (idx, &t) in times.iter().enumerate() {
            if t < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "times[{idx}] must be non-negative, got {t}"
                )));
            }
        }
        let mus = self.compute_mu(x)?;
        let n = x.nrows();
        let m_t = times.len();
        let mut surv = Mat::<f64>::zeros(n, m_t);

        match &self.family {
            AftFamily::Weibull => {
                let shape = 1.0 / self.scale;
                for (i, &mu) in mus.iter().enumerate() {
                    let dist = Weibull::new(shape, mu.exp())?;
                    for (k, &t) in times.iter().enumerate() {
                        surv[(i, k)] = dist.sf(t).clamp(0.0, 1.0);
                    }
                }
            }
            AftFamily::Exponential => {
                for (i, &mu) in mus.iter().enumerate() {
                    let dist = Exponential::new((-mu).exp())?;
                    for (k, &t) in times.iter().enumerate() {
                        surv[(i, k)] = dist.sf(t).clamp(0.0, 1.0);
                    }
                }
            }
            AftFamily::LogNormal => {
                for (i, &mu) in mus.iter().enumerate() {
                    let dist = LogNormal::new(mu, self.scale)?;
                    for (k, &t) in times.iter().enumerate() {
                        surv[(i, k)] = dist.sf(t).clamp(0.0, 1.0);
                    }
                }
            }
            AftFamily::LogLogistic => {
                let shape = 1.0 / self.scale;
                for (i, &mu) in mus.iter().enumerate() {
                    let dist = LogLogistic::new(shape, mu.exp())?;
                    for (k, &t) in times.iter().enumerate() {
                        surv[(i, k)] = dist.sf(t).clamp(0.0, 1.0);
                    }
                }
            }
            AftFamily::GeneralizedGamma => {
                let q = self.shape.unwrap_or(1.0);
                for (i, &mu) in mus.iter().enumerate() {
                    for (k, &t) in times.iter().enumerate() {
                        surv[(i, k)] = if t <= 0.0 {
                            1.0
                        } else {
                            let z = (t.ln() - mu) / self.scale;
                            gengamma_log_sf(z, q).map_or(0.0, |ls| ls.exp().clamp(0.0, 1.0))
                        };
                    }
                }
            }
            AftFamily::PiecewiseExponential { knots } => {
                let log_haz = self.piecewise_log_hazards.as_deref().ok_or_else(|| {
                    SoError::InvalidInput("missing piecewise log-hazards".to_owned())
                })?;
                for (i, &lin) in mus.iter().enumerate() {
                    let h_bins: Vec<f64> = log_haz.iter().map(|&a| (a - lin).exp()).collect();
                    for (k_idx, &t) in times.iter().enumerate() {
                        if t <= 0.0 {
                            surv[(i, k_idx)] = 1.0;
                            continue;
                        }
                        let mut h_cum = 0.0_f64;
                        let mut prev = 0.0_f64;
                        let mut done = false;
                        for (m, &kn) in knots.iter().enumerate() {
                            if t <= kn {
                                h_cum += h_bins[m] * (t - prev);
                                done = true;
                                break;
                            }
                            h_cum += h_bins[m] * (kn - prev);
                            prev = kn;
                        }
                        if !done {
                            h_cum += h_bins[knots.len()] * (t - prev);
                        }
                        surv[(i, k_idx)] = (-h_cum).exp().clamp(0.0, 1.0);
                    }
                }
            }
        }
        Ok(surv)
    }

    /// Return standardized [`FitDiagnostics`] including ADR-005 weight semantics and sample counts.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        let has_ll = self.weight_kind != WeightKind::Sampling && self.log_likelihood.is_finite();
        let df_model = self.params.len() as f64;
        let n_eff = if self.n_eff > 0.0 {
            self.n_eff
        } else {
            self.n_obs as f64
        };
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model,
            df_resid: (n_eff - df_model).max(0.0),
            log_likelihood: has_ll.then_some(self.log_likelihood),
            aic: (has_ll && self.aic.is_finite()).then_some(self.aic),
            bic: (has_ll && self.bic.is_finite()).then_some(self.bic),
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: self.weight_kind,
            n_raw: Some(if self.n_obs_raw > 0 {
                self.n_obs_raw
            } else {
                self.n_obs
            }),
            n_active: Some(if self.n_active > 0 {
                self.n_active
            } else {
                self.n_obs
            }),
            n_eff: Some(n_eff),
        }
    }

    /// Build a formatted [`SummaryTable`] of fitted AFT parameters and diagnostics.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut metadata = vec![
            ("Family".to_owned(), self.family.display_name().to_owned()),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Events".to_owned(), format!("{}", self.n_events)),
        ];
        if self.weight_kind != WeightKind::Uniform {
            metadata.push(("Weights".to_owned(), format!("{}", self.weight_kind)));
            metadata.push(("Active obs".to_owned(), format!("{}", self.n_active)));
            metadata.push(("Effective N".to_owned(), format!("{:.2}", self.n_eff)));
        }
        if self.weight_kind != WeightKind::Sampling {
            metadata.push((
                "Log-likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ));
            metadata.push(("AIC".to_owned(), format!("{:.4}", self.aic)));
            metadata.push(("BIC".to_owned(), format!("{:.4}", self.bic)));
        }
        metadata.push(("Scale (sigma)".to_owned(), format!("{:.4}", self.scale)));
        if let Some(q) = self.shape {
            metadata.push(("Shape (q)".to_owned(), format!("{q:.4}")));
        }
        let mut notes = vec![format!(
            "Converged: {} ({} iterations)",
            self.converged, self.iterations
        )];
        if self.robust {
            notes.push("Standard errors: Huber-White / cluster-robust sandwich".to_owned());
        } else {
            notes.push("Standard errors: inverse observed information".to_owned());
        }
        if self.weight_kind == WeightKind::Sampling {
            notes.push("Sampling weights: pseudo-likelihood; AIC/BIC omitted".to_owned());
        }
        build_summary_table(&SummarySpec {
            title: "Parametric AFT Survival Results",
            metadata,
            col_names: &self.param_names,
            estimates: &self.params,
            std_errors: &self.std_errors,
            z_values: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
            notes,
        })
    }
}

impl TabularFit for AftFit {
    fn model_label(&self) -> String {
        format!("AFT ({})", self.family.display_name())
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let k = self.params.len();
        (0..k)
            .map(|j| CoefficientRow {
                name: self.param_names[j].clone(),
                estimate: self.params[j],
                std_error: self.std_errors[j],
                statistic: self.z_values[j],
                p_value: self.p_values[j],
                conf_int: self.conf_int[j],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        if let Some(groups) = self.n_clusters {
            VcovKind::Clustered {
                groups,
                small_sample_correction: false,
            }
        } else if self.robust {
            VcovKind::HC0
        } else {
            VcovKind::Homoskedastic
        }
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.diagnostics()
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        let mut metrics = vec![("Events".to_owned(), self.n_events as f64)];
        if self.scale.is_finite() {
            metrics.push(("Scale".to_owned(), self.scale));
        }
        metrics
    }
}

impl AftFit {
    /// Return the active covariance estimator tag (`Clustered`, `HC0`, or `Homoskedastic`).
    #[must_use]
    pub fn vcov_kind(&self) -> VcovKind {
        if let Some(groups) = self.n_clusters {
            VcovKind::Clustered {
                groups,
                small_sample_correction: false,
            }
        } else if self.robust {
            VcovKind::HC0
        } else {
            VcovKind::Homoskedastic
        }
    }

    /// Column index where covariate slope parameters `beta` begin inside `self.params`.
    fn beta_param_offset(&self) -> usize {
        if let Some(ref haz) = self.piecewise_log_hazards {
            haz.len()
        } else if self.intercept.is_some() {
            1
        } else {
            0
        }
    }

    /// Embed covariate matrix `x_cov` (shape `n x p_cov`) into full AFT parameter coordinates
    /// matching `self.params` (`[intercept?, beta..., nuisance...]`), filling nuisance parameters
    /// (`log(sigma)`, `q`, piecewise baseline log-hazards) with `0.0`.
    fn embed_aft_design(&self, x_cov: MatRef<'_, f64>, include_intercept_ones: bool) -> Mat<f64> {
        let n = x_cov.nrows();
        let k = self.params.len();
        let p_cov = self.coefficients.len();
        let beta_off = self.beta_param_offset();
        let mut full = Mat::<f64>::zeros(n, k);
        if include_intercept_ones && self.intercept.is_some() && k > 0 {
            for i in 0..n {
                full[(i, 0)] = 1.0;
            }
        }
        for j in 0..p_cov {
            let dst_j = beta_off + j;
            if dst_j < k {
                for i in 0..n {
                    full[(i, dst_j)] = x_cov[(i, j)];
                }
            }
        }
        full
    }
}

impl HypothesisTarget for AftFit {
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
        Self::vcov_kind(self)
    }

    fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        None
    }

    fn is_full_rank(&self) -> bool {
        vcov_is_full_rank(self.vcov.as_ref(), self.params.len())
    }
}

impl SingleIndexPredictor for AftFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Link => Ok(eta),
            PredictScale::Response => {
                let hd = eta.exp();
                if !hd.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "AftFit location exp(eta) overflowed at eta = {}",
                        eta.val
                    )));
                }
                Ok(hd)
            }
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }

    fn raw_predictor_names(&self) -> &[String] {
        &self.col_names
    }

    fn materialize_design(
        &self,
        newdata: &TableView<'_>,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<SingleIndexDesign> {
        missing.validate_for_estimation("AftFit::materialize_design")?;
        let n_raw = newdata.nrows();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "AftFit::materialize_design".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if let Some(off) = offset_override {
            if off.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "offset override".to_owned(),
                    expected: n_raw,
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
        }

        let (x_cov, offset, kept_rows) = if let Some(enc) = &self.encoding {
            let pred_enc = enc.predictor_only(false, offset_override.is_none());
            let dm = pred_enc.transform_with_policy(newdata, missing)?;
            let has_int = dm.col_names.first().is_some_and(|c| c == "(Intercept)");
            let cov = if has_int {
                let p_eff = dm.x.ncols().saturating_sub(1);
                Mat::from_fn(dm.x.nrows(), p_eff, |i, j| dm.x[(i, j + 1)])
            } else {
                dm.x
            };
            let off = match offset_override {
                Some(o) => Some(dm.kept_rows.iter().map(|&r| o[r]).collect()),
                None => dm.offset,
            };
            (cov, off, dm.kept_rows)
        } else {
            materialize_raw_survival_design(&self.col_names, newdata, missing, offset_override)?
        };

        let x_full = self.embed_aft_design(x_cov.as_ref(), true);
        Ok((x_full, offset, kept_rows))
    }

    fn materialize_dual_design(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<DualDesignEval> {
        missing.validate_for_estimation("AftFit::materialize_dual_design")?;
        let n_raw = newdata.nrows();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "AftFit::materialize_dual_design".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if let Some(off) = offset_override {
            if off.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "offset override".to_owned(),
                    expected: n_raw,
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
        }

        let (x_cov, dx_cov, offset, doffset, kept_rows) = if let Some(enc) = &self.encoding {
            let pred_enc = enc.predictor_only(false, offset_override.is_none());
            let eval = pred_enc.transform_dual_wrt(newdata, var_name, missing)?;
            let has_int = eval.col_names.first().is_some_and(|c| c == "(Intercept)");
            let (xc, dxc) = if has_int {
                let n = eval.x.nrows();
                let p_eff = eval.x.ncols().saturating_sub(1);
                (
                    Mat::from_fn(n, p_eff, |i, j| eval.x[(i, j + 1)]),
                    Mat::from_fn(n, p_eff, |i, j| eval.dx[(i, j + 1)]),
                )
            } else {
                (eval.x, eval.dx)
            };
            let (off, doff) = match offset_override {
                Some(o) => (
                    Some(eval.kept_rows.iter().map(|&r| o[r]).collect()),
                    Some(vec![0.0; eval.kept_rows.len()]),
                ),
                None => (eval.offset, eval.doffset),
            };
            (xc, dxc, off, doff, eval.kept_rows)
        } else {
            let eval = materialize_raw_survival_dual_design(
                &self.col_names,
                newdata,
                var_name,
                missing,
                offset_override,
            )?;
            (eval.x, eval.dx, eval.offset, eval.doffset, eval.kept_rows)
        };

        let x_full = self.embed_aft_design(x_cov.as_ref(), true);
        let dx_full = self.embed_aft_design(dx_cov.as_ref(), false);
        Ok(DualDesignEval {
            x: x_full,
            dx: dx_full,
            col_names: self.param_names.clone(),
            iv_endog: None,
            offset,
            doffset,
            kept_rows,
        })
    }
}

// ============================================================================
// Royston–Parmar (2002) Flexible Parametric Natural-Cubic-Spline Survival Model
// ============================================================================

/// Link scale $g(S(t \mid x)) = s(\ln t; \gamma) + x^\top \beta$ for [`RoystonParmarModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoystonParmarScale {
    /// Proportional Hazards scale: $\ln(-\ln S(t \mid x)) = \ln H(t \mid x) = s(\ln t; \gamma) + x^\top \beta$.
    #[default]
    Hazard,
    /// Proportional Odds scale: $\ln\bigl((1 - S(t \mid x)) / S(t \mid x)\bigr) = s(\ln t; \gamma) + x^\top \beta$.
    Odds,
    /// Generalized Probit / Normal scale: $\Phi^{-1}(1 - S(t \mid x)) = s(\ln t; \gamma) + x^\top \beta$.
    Normal,
}

/// Configuration for [`RoystonParmarModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoystonParmarConfig {
    /// Continuous optimizer configuration.
    pub optim: OptimConfig,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional covariate column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for RoystonParmarConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig {
                max_iter: 500,
                grad_tol: 1e-8,
                f_tol: 1e-13,
                x_tol: 1e-13,
            },
            alpha: 0.05,
            col_names: None,
        }
    }
}

/// Fitted Royston–Parmar flexible parametric spline survival model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoystonParmarFit {
    /// Link scale used (`Hazard`, `Odds`, or `Normal`).
    pub scale: RoystonParmarScale,
    /// Spline degrees of freedom `df >= 1`.
    pub df: usize,
    /// Fitted natural cubic spline basis on $\ln t$ (without intercept column).
    pub spline_basis: NaturalSplineBasis,
    /// Baseline spline intercept $\hat{\gamma}_0$.
    pub gamma_intercept: f64,
    /// Spline basis coefficients $\hat{\gamma}_1, \dots, \hat{\gamma}_{\mathrm{df}}$.
    pub gamma: Vec<f64>,
    /// Covariate regression coefficients $\hat{\beta} \in \mathbb{R}^p$ (positive = higher hazard/odds/probit).
    pub coefficients: Vec<f64>,
    /// Full parameter covariance matrix over `[\gamma_0, \gamma_1..\gamma_df, \beta_0..\beta_{p-1}]`.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Parameter names matching `vcov`.
    pub param_names: Vec<String>,
    /// Full parameter vector matching `param_names`.
    pub params: Vec<f64>,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided Wald p-values.
    pub p_values: Vec<f64>,
    /// Parameter confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Maximized log-likelihood $\ell(\hat{\gamma}, \hat{\beta})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of uncensored events.
    pub n_events: usize,
    /// Whether the optimizer converged cleanly.
    pub converged: bool,
    /// Number of optimizer iterations completed.
    pub iterations: usize,
    /// Covariate column names.
    pub col_names: Vec<String>,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

/// Royston–Parmar (2002) flexible parametric spline survival model namespace.
#[derive(Debug, Clone, Copy, Default)]
pub struct RoystonParmarModel;

/// Evaluate a [`NaturalSplineBasis`] and its exact machine-precision analytic first derivative
/// $B'(u)$ using the exact cubic-polynomial Taylor identity on each knot span:
/// - Right-sided inside $[k_r, k_{r+1}]$: $B'(u) = \frac{B(u+h) - B(u)}{h} - \frac{h}{6}(2 B''(u) + B''(u+h))$
/// - Left-sided inside $[k_r, k_{r+1}]$:  $B'(u) = \frac{B(u) - B(u-h)}{h} + \frac{h}{6}(2 B''(u) + B''(u-h))$
fn eval_natural_spline_and_deriv(
    basis: &NaturalSplineBasis,
    u: &[f64],
) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let [b0, b1] = basis.boundary_knots();
    let mut knots = Vec::with_capacity(basis.interior_knots().len() + 2);
    knots.push(b0);
    knots.extend_from_slice(basis.interior_knots());
    knots.push(b1);
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-14 * a.abs().max(1.0));

    let n = u.len();
    let df = basis.df();
    let mut probe = Vec::with_capacity(n);
    let mut steps = Vec::with_capacity(n);
    let mut is_left = Vec::with_capacity(n);

    let last_idx = knots.len() - 1;
    for &ui in u {
        if ui <= knots[0] {
            let h = 1.0;
            probe.push(ui - h);
            steps.push(h);
            is_left.push(true);
        } else if ui >= knots[last_idx] {
            let h = 1.0;
            probe.push(ui + h);
            steps.push(h);
            is_left.push(false);
        } else {
            // Find span [knots[r], knots[r + 1]] containing ui.
            let pos = knots.partition_point(|&k| k <= ui).saturating_sub(1);
            let r = pos.min(last_idx - 1);
            let left_dist = ui - knots[r];
            let right_dist = knots[r + 1] - ui;
            if left_dist >= right_dist {
                let h = 0.5 * left_dist;
                probe.push(ui - h);
                steps.push(h);
                is_left.push(true);
            } else {
                let h = 0.5 * right_dist;
                probe.push(ui + h);
                steps.push(h);
                is_left.push(false);
            }
        }
    }

    let b_u = basis.eval(u)?;
    let b_p = basis.eval(&probe)?;
    let d2_u = basis.eval_second_deriv(u)?;
    let d2_p = basis.eval_second_deriv(&probe)?;

    let mut b_prime = Mat::<f64>::zeros(n, df);
    for i in 0..n {
        let h = steps[i];
        let left = is_left[i];
        for j in 0..df {
            let deriv = if left {
                (b_u[(i, j)] - b_p[(i, j)]) / h + (h / 6.0) * (2.0 * d2_u[(i, j)] + d2_p[(i, j)])
            } else {
                (b_p[(i, j)] - b_u[(i, j)]) / h - (h / 6.0) * (2.0 * d2_u[(i, j)] + d2_p[(i, j)])
            };
            b_prime[(i, j)] = deriv;
        }
    }

    Ok((b_u, b_prime))
}

struct RoystonParmarObj<'a> {
    scale: RoystonParmarScale,
    b_mat: MatRef<'a, f64>,
    b_prime: MatRef<'a, f64>,
    x: MatRef<'a, f64>,
    log_t: &'a [f64],
    events: &'a [bool],
}

impl RoystonParmarObj<'_> {
    fn eval_core(&self, theta: &[f64], mut grad_opt: Option<&mut [f64]>) -> SoResult<f64> {
        let n = self.log_t.len();
        let df = self.b_mat.ncols();
        let p = self.x.ncols();
        let g0 = theta[0];
        let gamma = &theta[1..(1 + df)];
        let beta = &theta[(1 + df)..(1 + df + p)];

        if let Some(ref mut g) = grad_opt {
            g.fill(0.0);
        }

        let mut eta_vec = vec![g0; n];
        mat_vec_update(1.0, &mut eta_vec, 1.0, self.b_mat, gamma)?;
        if p > 0 {
            mat_vec_update(1.0, &mut eta_vec, 1.0, self.x, beta)?;
        }
        let eta_p_vec = mat_vec_mul(self.b_prime, gamma)?;

        let mut ll = 0.0_f64;
        for i in 0..n {
            let eta = eta_vec[i];
            let eta_p = eta_p_vec[i];
            if !eta.is_finite() || eta.abs() > 500.0 {
                return Err(SoError::NumericalInstability(
                    "Royston-Parmar linear predictor out of safe range".to_owned(),
                ));
            }

            let is_ev = self.events[i];
            if is_ev && (!eta_p.is_finite() || eta_p <= 1e-12) {
                return Err(SoError::NumericalInstability(
                    "Royston-Parmar spline derivative became non-positive at an event time"
                        .to_owned(),
                ));
            }

            let (lli, d_eta, d_etap) = match self.scale {
                RoystonParmarScale::Hazard => {
                    let e_eta = eta.exp();
                    if is_ev {
                        (
                            -self.log_t[i] + eta_p.ln() + eta - e_eta,
                            1.0 - e_eta,
                            1.0 / eta_p,
                        )
                    } else {
                        (-e_eta, -e_eta, 0.0)
                    }
                }
                RoystonParmarScale::Odds => {
                    let p_sig = expit(eta);
                    if is_ev {
                        (
                            -self.log_t[i] + eta_p.ln() - softplus(eta) - softplus(-eta),
                            1.0 - 2.0 * p_sig,
                            1.0 / eta_p,
                        )
                    } else {
                        (-softplus(eta), -p_sig, 0.0)
                    }
                }
                RoystonParmarScale::Normal => {
                    if is_ev {
                        (
                            -self.log_t[i] + eta_p.ln() - HALF_LN_2PI - 0.5 * eta * eta,
                            -eta,
                            1.0 / eta_p,
                        )
                    } else {
                        (log_norm_sf(eta), log_norm_sf_deriv(eta), 0.0)
                    }
                }
            };

            ll += lli;
            if let Some(ref mut g) = grad_opt {
                g[0] -= d_eta;
                for k in 0..df {
                    g[1 + k] -= d_eta * self.b_mat[(i, k)] + d_etap * self.b_prime[(i, k)];
                }
                for j in 0..p {
                    g[1 + df + j] -= d_eta * self.x[(i, j)];
                }
            }
        }

        if !ll.is_finite() {
            return Err(SoError::NumericalInstability(
                "Royston-Parmar log-likelihood became non-finite".to_owned(),
            ));
        }
        Ok(-ll)
    }
}

impl ScalarObjective for RoystonParmarObj<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        self.eval_core(theta, None)
    }
}

impl DiffObjective for RoystonParmarObj<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        self.eval_core(theta, Some(grad))
    }
}

/// Project a linear increasing function $a + b u$ ($b > 0$) onto `[1, B(u)]` to obtain a
/// guaranteed strictly monotonic initial spline vector $\gamma^{(0)}$ with $B'(u)^\top \gamma^{(0)} > 0$.
fn init_royston_parmar_theta(
    scale: RoystonParmarScale,
    b_mat: MatRef<'_, f64>,
    b_prime: MatRef<'_, f64>,
    durations: &[f64],
    log_t: &[f64],
    events: &[bool],
    p: usize,
) -> SoResult<Vec<f64>> {
    let n = durations.len();
    let df = b_mat.ncols();
    let km = KaplanMeier::fit(durations, events, None, 0.05)?;
    let eps = 0.5 / ((n as f64) + 1.0);

    let ev_indices: Vec<usize> = (0..n).filter(|&i| events[i]).collect();
    let m = ev_indices.len();

    let mut y_ev = Col::<f64>::zeros(m);
    let mut u_ev = Vec::with_capacity(m);
    for (idx, &i) in ev_indices.iter().enumerate() {
        let s = km.survival_at(durations[i]).clamp(eps, 1.0 - eps);
        let g_s = match scale {
            RoystonParmarScale::Hazard => (-s.ln()).ln(),
            RoystonParmarScale::Odds => ((1.0 - s) / s).ln(),
            RoystonParmarScale::Normal => norm_ppf(1.0 - s),
        };
        y_ev[idx] = g_s;
        u_ev.push(log_t[i]);
    }

    // Attempt direct spline regression on empirical g(S_KM(t_i)); if non-monotone, fall back to
    // exact projection of a positive-slope linear fit a + b * log(t) onto the spline space.
    let mut design = Mat::<f64>::zeros(m, 1 + df);
    for (idx, &i) in ev_indices.iter().enumerate() {
        design[(idx, 0)] = 1.0;
        for k in 0..df {
            design[(idx, 1 + k)] = b_mat[(i, k)];
        }
    }

    let mut gamma_full = vec![0.0_f64; 1 + df];
    let mut direct_ok = false;
    if m > 1 + df
        && let Ok(qr) = ColPivQrSolver::factor(design.as_ref(), None)
        && let Ok(sol) = qr.solve_ls(y_ev.as_ref())
        && let Ok(ep_all) = mat_vec_mul(b_prime, &sol.as_slice()[1..(1 + df)])
    {
        let min_deriv = ev_indices
            .iter()
            .map(|&i| ep_all[i])
            .fold(f64::INFINITY, f64::min);
        if min_deriv > 1e-4 && sol.iter().all(|v| v.is_finite()) {
            for j in 0..(1 + df) {
                gamma_full[j] = sol[j];
            }
            direct_ok = true;
        }
    }

    if !direct_ok {
        // Fit simple linear regression y_ev ~ a + b * u_ev with b clamped >= 0.25, then project
        // onto [1, B(u)] (exact because natural cubic splines span all affine functions!).
        let u_mean = u_ev.iter().sum::<f64>() / (m as f64);
        let y_mean = y_ev.iter().sum::<f64>() / (m as f64);
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;
        for (idx, &ui) in u_ev.iter().enumerate() {
            let du = ui - u_mean;
            sxx += du * du;
            sxy += du * (y_ev[idx] - y_mean);
        }
        let slope = if sxx > 0.0 {
            (sxy / sxx).clamp(0.25, 10.0)
        } else {
            1.0
        };
        let intercept = y_mean - slope * u_mean;

        // Project onto full sample [1, B(u)] to avoid rank deficiency when m == 1 + df.
        let mut full_design = Mat::<f64>::zeros(n, 1 + df);
        let full_y = Col::from_fn(n, |i| intercept + slope * log_t[i]);
        for i in 0..n {
            full_design[(i, 0)] = 1.0;
            for k in 0..df {
                full_design[(i, 1 + k)] = b_mat[(i, k)];
            }
        }
        let qr = ColPivQrSolver::factor(full_design.as_ref(), None)?;
        let sol = qr.solve_ls(full_y.as_ref())?;
        for j in 0..(1 + df) {
            gamma_full[j] = sol[j];
        }
    }

    let mut theta = gamma_full;
    theta.resize(1 + df + p, 0.0);
    Ok(theta)
}

impl RoystonParmarModel {
    /// Fit a Royston–Parmar (2002) flexible parametric spline survival model with `df >= 1`
    /// natural cubic spline degrees of freedom on $\ln t$ and link `scale`.
    ///
    /// Knots are placed at boundary and interior quantiles of uncensored event log-times
    /// (matching R `flexsurv::flexsurvspline` and Stata `stpm2`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, `df == 0`, too few distinct event times,
    /// or optimization failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        df: usize,
        scale: RoystonParmarScale,
        config: &RoystonParmarConfig,
    ) -> SoResult<RoystonParmarFit> {
        validate_design_survival(x, durations, events, true, true)?;
        validate_alpha(config.alpha)?;
        config.optim.validate()?;
        if df == 0 {
            return Err(SoError::InvalidInput(
                "RoystonParmarModel requires spline df >= 1".to_owned(),
            ));
        }

        let n = durations.len();
        let p = x.ncols();
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;
        let log_t: Vec<f64> = durations.iter().map(|&t| t.ln()).collect();
        let ev_log_t: Vec<f64> = log_t
            .iter()
            .zip(events.iter())
            .filter_map(|(&u, &e)| if e { Some(u) } else { None })
            .collect();
        let n_events = ev_log_t.len();
        if n_events < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RoystonParmarModel::fit (uncensored events)".to_owned(),
                required: 2,
                actual: n_events,
            });
        }

        check_design_full_rank(x, true, "RoystonParmarModel::fit")?;
        let (x_eq, centers, scales) = if p > 0 {
            equilibrate_design(x, true)?
        } else {
            (x.to_owned_mat(), Vec::new(), Vec::new())
        };

        let spline_basis = NaturalSplineBasis::fit(&ev_log_t, df, false)?;
        let (b_mat, b_prime) = eval_natural_spline_and_deriv(&spline_basis, &log_t)?;

        let x0 = init_royston_parmar_theta(
            scale,
            b_mat.as_ref(),
            b_prime.as_ref(),
            durations,
            &log_t,
            events,
            p,
        )?;
        let obj = RoystonParmarObj {
            scale,
            b_mat: b_mat.as_ref(),
            b_prime: b_prime.as_ref(),
            x: x_eq.as_ref(),
            log_t: &log_t,
            events,
        };

        let opt = solve_mle(&obj, &x0, &config.optim)?;
        if !opt.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "RoystonParmarModel MLE".to_owned(),
                iterations: opt.iterations,
                detail: format!(
                    "failed to converge within {} iterations (grad_norm = {:.3e})",
                    config.optim.max_iter, opt.grad_norm
                ),
            });
        }
        let theta_eq = opt.x;
        let ll = -opt.value;

        let hess = hessian_from_grad(&obj, &theta_eq)?;
        let vcov_eq = invert_symmetric_spd(hess.as_ref(), "RoystonParmarModel::fit")?;
        let (theta, vcov) = if p > 0 {
            unscale_affine_params_vcov(
                &theta_eq,
                vcov_eq.as_ref(),
                &[0],
                1 + df,
                -1.0,
                &centers,
                &scales,
            )?
        } else {
            (theta_eq, vcov_eq)
        };

        let mut param_names = Vec::with_capacity(1 + df + p);
        param_names.push("gamma0".to_owned());
        for k in 1..=df {
            param_names.push(format!("gamma{k}"));
        }
        param_names.extend(col_names.iter().cloned());

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            build_wald_inference(&theta, &std_errors, config.alpha)?;

        let k_params = theta.len() as f64;
        let aic = -2.0 * ll + 2.0 * k_params;
        let bic = -2.0 * ll + k_params * (n as f64).ln();

        Ok(RoystonParmarFit {
            scale,
            df,
            spline_basis,
            gamma_intercept: theta[0],
            gamma: theta[1..(1 + df)].to_vec(),
            coefficients: theta[(1 + df)..].to_vec(),
            vcov,
            param_names,
            params: theta,
            std_errors,
            z_values,
            p_values,
            conf_int,
            log_likelihood: ll,
            aic,
            bic,
            n_obs: n,
            n_events,
            converged: opt.converged,
            iterations: opt.iterations,
            col_names,
            alpha: config.alpha,
        })
    }
}

impl RoystonParmarFit {
    /// Predict the conditional survival probability matrix $\hat{S}(t_m \mid x_i)$ of shape
    /// `(x.nrows(), times.len())`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched dimensions or non-positive/non-finite `times`.
    pub fn predict_survival_function(
        &self,
        x: MatRef<'_, f64>,
        times: &[f64],
    ) -> SoResult<Mat<f64>> {
        let p = self.coefficients.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "RoystonParmarFit::predict_survival_function columns".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("times", times)?;
        for (idx, &t) in times.iter().enumerate() {
            validate_positive(&format!("times[{idx}]"), t)?;
        }

        let log_times: Vec<f64> = times.iter().map(|&t| t.ln()).collect();
        let b_t = self.spline_basis.eval(&log_times)?;
        let m_t = times.len();
        let mut s_u = vec![self.gamma_intercept; m_t];
        if m_t > 0 {
            mat_vec_update(1.0, &mut s_u, 1.0, b_t.as_ref(), &self.gamma)?;
        }

        let n = x.nrows();
        let xb_vec = if n > 0 && p > 0 {
            mat_vec_mul(x, &self.coefficients)?
        } else {
            vec![0.0_f64; n]
        };
        let mut surv = Mat::<f64>::zeros(n, m_t);
        for (i, &xb) in xb_vec.iter().enumerate() {
            for (k, &su_k) in s_u.iter().enumerate() {
                let eta = su_k + xb;
                let s = match self.scale {
                    RoystonParmarScale::Hazard => (-eta.exp()).exp(),
                    RoystonParmarScale::Odds => expit(-eta),
                    RoystonParmarScale::Normal => norm_sf(eta),
                };
                surv[(i, k)] = s.clamp(0.0, 1.0);
            }
        }
        Ok(surv)
    }

    /// Predict the conditional hazard rate $\hat{h}(t_m \mid x_i)$ of shape `(x.nrows(), times.len())`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on mismatched dimensions or non-positive/non-finite `times`.
    pub fn predict_hazard_function(&self, x: MatRef<'_, f64>, times: &[f64]) -> SoResult<Mat<f64>> {
        let p = self.coefficients.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "RoystonParmarFit::predict_hazard_function columns".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;
        validate_finite_slice("times", times)?;
        for (idx, &t) in times.iter().enumerate() {
            validate_positive(&format!("times[{idx}]"), t)?;
        }

        let log_times: Vec<f64> = times.iter().map(|&t| t.ln()).collect();
        let (b_t, b_tp) = eval_natural_spline_and_deriv(&self.spline_basis, &log_times)?;
        let m_t = times.len();
        let mut s_u = vec![self.gamma_intercept; m_t];
        let sp_u = if m_t > 0 {
            mat_vec_update(1.0, &mut s_u, 1.0, b_t.as_ref(), &self.gamma)?;
            mat_vec_mul(b_tp.as_ref(), &self.gamma)?
        } else {
            Vec::new()
        };

        let n = x.nrows();
        let xb_vec = if n > 0 && p > 0 {
            mat_vec_mul(x, &self.coefficients)?
        } else {
            vec![0.0_f64; n]
        };
        let mut haz = Mat::<f64>::zeros(n, m_t);
        for (i, &xb) in xb_vec.iter().enumerate() {
            for k in 0..m_t {
                let eta = s_u[k] + xb;
                let eta_p = sp_u[k].max(0.0);
                let h = match self.scale {
                    RoystonParmarScale::Hazard => (eta_p / times[k]) * eta.exp(),
                    RoystonParmarScale::Odds => (eta_p / times[k]) * expit(eta),
                    RoystonParmarScale::Normal => {
                        let mills = -log_norm_sf_deriv(eta);
                        (eta_p / times[k]) * mills
                    }
                };
                haz[(i, k)] = h.max(0.0);
            }
        }
        Ok(haz)
    }

    /// Build a formatted [`SummaryTable`] of fitted Royston–Parmar spline and covariate parameters.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Scale".to_owned(), format!("{:?}", self.scale)),
            ("Spline df".to_owned(), format!("{}", self.df)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Events".to_owned(), format!("{}", self.n_events)),
            (
                "Log-likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
        ];
        build_summary_table(&SummarySpec {
            title: "Royston-Parmar Flexible Parametric Survival Results",
            metadata,
            col_names: &self.param_names,
            estimates: &self.params,
            std_errors: &self.std_errors,
            z_values: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
            notes: vec![format!(
                "Converged: {} ({} iterations)",
                self.converged, self.iterations
            )],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_slope_cannot_mask_unrepresentable_affine_jacobian() {
        // All inputs are finite. Taking the reciprocal of the smallest
        // subnormal scale overflows even if the slope and variance vanish.
        let vcov = Mat::zeros(2, 2);
        let result = unscale_affine_params_vcov(
            &[1.0, -0.0],
            vcov.as_ref(),
            &[0],
            1,
            -1.0,
            &[1.0],
            &[f64::from_bits(1)],
        );
        assert!(matches!(result, Err(SoError::NonFiniteInput { .. })));
    }

    #[test]
    fn aft_tabular_fit_reports_active_clustered_vcov_kind() -> SoResult<()> {
        let durations = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
        let events = [true, true, false, true, true, true, false, true, true, true];
        let x = Mat::from_fn(10, 1, |i, _| (i as f64) * 0.25 - 1.0);
        // 4 clusters (0,1,2,3), where cluster 3 has strictly zero weights -> 3 active clusters.
        let clusters = [0usize, 0, 1, 1, 1, 2, 2, 2, 3, 3];
        let weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let cfg = AftConfig::default()
            .with_weights(Weights::analytic(weights.to_vec())?)
            .with_clusters(&clusters);
        let fit = AftModel::fit(x.as_ref(), &durations, &events, AftFamily::Weibull, &cfg)?;
        assert_eq!(fit.n_clusters, Some(3));
        assert_eq!(
            fit.vcov_kind(),
            VcovKind::Clustered {
                groups: 3,
                small_sample_correction: false,
            }
        );

        let fit_pw = AftModel::fit(
            x.as_ref(),
            &durations,
            &events,
            AftFamily::PiecewiseExponential { knots: vec![5.0] },
            &cfg,
        )?;
        assert_eq!(fit_pw.n_clusters, Some(3));
        assert_eq!(
            fit_pw.vcov_kind(),
            VcovKind::Clustered {
                groups: 3,
                small_sample_correction: false,
            }
        );
        Ok(())
    }

    fn make_synthetic_aft_data(
        n: usize,
        p: usize,
        heavy_censor: bool,
    ) -> (Mat<f64>, Vec<f64>, Vec<bool>, Vec<f64>) {
        let x = Mat::from_fn(n, p, |i, j| {
            let phase = ((i + 1) as f64) * (0.37 * ((j + 1) as f64));
            phase.sin() + 0.15 * ((i as f64) / (n as f64) - 0.5) * ((j + 1) as f64)
        });
        let mut durations = Vec::with_capacity(n);
        let mut events = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for i in 0..n {
            let mut eta = 1.25;
            for j in 0..p {
                let b = if j.is_multiple_of(2) { 0.45 } else { -0.35 };
                eta += b * x[(i, j)];
            }
            let u = (((i * 17 + 5) % 29) as f64 + 0.5) / 30.0;
            let eps = (u / (1.0 - u)).ln() * 0.45;
            let t = (eta + eps).exp().clamp(0.05, 500.0);
            durations.push(t);
            let is_ev = if heavy_censor {
                i.is_multiple_of(3)
            } else {
                !i.is_multiple_of(4)
            };
            events.push(is_ev);
            weights.push(0.5 + ((i % 5) as f64) * 0.4);
        }
        (x, durations, events, weights)
    }

    #[test]
    fn analytical_hessian_matches_central_fd_across_families() -> SoResult<()> {
        let (x, durations, events, mut weights) = make_synthetic_aft_data(48, 3, false);
        // Include an explicit zero-weight row to verify FastLocScaleAftObj skips it cleanly.
        weights[7] = 0.0;
        let obs: Vec<CensorObs> = durations
            .iter()
            .zip(events.iter())
            .map(|(&t, &e)| {
                if e {
                    CensorObs::Exact(t)
                } else {
                    CensorObs::Right(t)
                }
            })
            .collect();
        let log_t: Vec<f64> = durations.iter().map(|&t| t.ln()).collect();

        let kinds = [
            LocScaleKind::Weibull,
            LocScaleKind::Exponential,
            LocScaleKind::LogLogistic,
            LocScaleKind::LogNormal,
        ];
        let configs = [
            (true, 0.0, false),
            (false, 0.0, false),
            (true, 0.75, true),
            (false, 0.25, true),
        ];

        for kind in kinds {
            for &(fit_intercept, ridge, weighted) in &configs {
                let w_use = if weighted {
                    weights.clone()
                } else {
                    vec![1.0; durations.len()]
                };
                let obj = LocScaleAftObj {
                    kind,
                    x: x.as_ref(),
                    obs: &obs,
                    weights: &w_use,
                    fit_intercept,
                    ridge,
                };
                let mut fast = FastLocScaleAftObj::new(
                    kind,
                    x.as_ref(),
                    &log_t,
                    &events,
                    &w_use,
                    fit_intercept,
                    ridge,
                )?;

                let mut theta = Vec::new();
                if fit_intercept {
                    theta.push(1.1);
                }
                theta.extend_from_slice(&[0.35, -0.25, 0.15]);
                if !matches!(kind, LocScaleKind::Exponential) {
                    theta.push(-0.35);
                }
                let d = theta.len();

                let mut grad_an = vec![0.0; d];
                let mut hess_an = Mat::zeros(d, d);
                let (loss_an, ll_an) = fast.value_grad_hess(&theta, &mut grad_an, &mut hess_an)?;
                let loss_only = fast.eval_loss_only(&theta)?;
                assert!((loss_an - loss_only).abs() <= 1e-12 * loss_an.abs().max(1.0));

                let mut grad_ref = vec![0.0; d];
                let loss_ref = obj.value_and_grad(&theta, &mut grad_ref)?;
                let ll_ref = obj.eval_unpenalized_ll(&theta)?;
                let hess_fd = hessian_from_grad(&obj, &theta)?;

                assert!((loss_an - loss_ref).abs() <= 1e-11 * loss_ref.abs().max(1.0));
                assert!((ll_an - ll_ref).abs() <= 1e-11 * ll_ref.abs().max(1.0));
                for j in 0..d {
                    let g_diff = (grad_an[j] - grad_ref[j]).abs();
                    assert!(
                        g_diff <= 1e-10 * grad_ref[j].abs().max(1.0),
                        "grad mismatch for {kind:?} idx={j}: diff={g_diff:.3e}"
                    );
                }
                let mut max_h_diff = 0.0_f64;
                for r in 0..d {
                    for c in 0..d {
                        let scale = hess_fd[(r, c)].abs().max(1.0);
                        let diff = (hess_an[(r, c)] - hess_fd[(r, c)]).abs() / scale;
                        max_h_diff = max_h_diff.max(diff);
                    }
                }
                assert!(
                    max_h_diff <= 1e-7,
                    "Hessian mismatch for {kind:?} (int={fit_intercept}, ridge={ridge}, w={weighted}): rel_diff={max_h_diff:.3e}"
                );
            }
        }

        // Intercept-only (p == 0) check across all 4 families.
        let x_empty = Mat::<f64>::zeros(durations.len(), 0);
        let w_ones = vec![1.0; durations.len()];
        for kind in kinds {
            let obj = LocScaleAftObj {
                kind,
                x: x_empty.as_ref(),
                obs: &obs,
                weights: &w_ones,
                fit_intercept: true,
                ridge: 0.0,
            };
            let mut fast = FastLocScaleAftObj::new(
                kind,
                x_empty.as_ref(),
                &log_t,
                &events,
                &w_ones,
                true,
                0.0,
            )?;
            let theta = if matches!(kind, LocScaleKind::Exponential) {
                vec![1.2]
            } else {
                vec![1.2, -0.2]
            };
            let d = theta.len();
            let mut grad_an = vec![0.0; d];
            let mut hess_an = Mat::zeros(d, d);
            let _ = fast.value_grad_hess(&theta, &mut grad_an, &mut hess_an)?;
            let hess_fd = hessian_from_grad(&obj, &theta)?;
            for r in 0..d {
                for c in 0..d {
                    let diff = (hess_an[(r, c)] - hess_fd[(r, c)]).abs();
                    assert!(
                        diff <= 1e-7 * hess_fd[(r, c)].abs().max(1.0),
                        "p=0 Hessian mismatch for {kind:?}: diff={diff:.3e}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn lognormal_right_tail_mills_ratio_no_cancellation() -> SoResult<()> {
        for &z in &[6.0, 8.0, 15.0, 30.0, 50.0] {
            let (ls, g1, c) = lognormal_right_eval(z)?;
            assert!(ls.is_finite() && g1.is_finite() && c.is_finite());
            // Asymptotic expansion: r(z) = z + 1/z - 2/z^3 + ..., r'(z) = 1 - 1/z^2 + 6/z^4 - ...
            assert!(g1 < -z && g1 > -(z + 1.0 / z));
            assert!(c > 0.0 && c < 1.0);
            let h = 1e-4;
            let (_, g1_p, _) = lognormal_right_eval(z + h)?;
            let (_, g1_m, _) = lognormal_right_eval(z - h)?;
            let c_fd = -(g1_p - g1_m) / (2.0 * h);
            assert!(
                (c - c_fd).abs() <= 1e-8,
                "LogNormal tail curvature mismatch at z={z}: c={c}, c_fd={c_fd}"
            );
        }
        // Extreme negative z underflows cleanly to (0, 0, 0).
        let (ls_neg, g1_neg, c_neg) = lognormal_right_eval(-50.0)?;
        assert_eq!(ls_neg, 0.0);
        assert_eq!(g1_neg, 0.0);
        assert_eq!(c_neg, 0.0);
        Ok(())
    }

    #[test]
    fn newton_matches_lbfgs_across_families_and_configs() -> SoResult<()> {
        let families = [
            (AftFamily::Weibull, LocScaleKind::Weibull),
            (AftFamily::Exponential, LocScaleKind::Exponential),
            (AftFamily::LogLogistic, LocScaleKind::LogLogistic),
            (AftFamily::LogNormal, LocScaleKind::LogNormal),
        ];

        for heavy_censor in [false, true] {
            let (x, durations, events, weights) = make_synthetic_aft_data(120, 3, heavy_censor);
            let obs: Vec<CensorObs> = durations
                .iter()
                .zip(events.iter())
                .map(|(&t, &e)| {
                    if e {
                        CensorObs::Exact(t)
                    } else {
                        CensorObs::Right(t)
                    }
                })
                .collect();

            let cases: Vec<(bool, f64, bool, bool)> = vec![
                (true, 0.0, false, false),
                (false, 0.0, false, false),
                (true, 0.5, false, false),
                (true, 0.0, true, true),
            ];

            for (family, kind) in &families {
                for &(fit_intercept, ridge, weighted, robust) in &cases {
                    let mut cfg = AftConfig::default()
                        .with_intercept(fit_intercept)
                        .with_ridge(ridge)
                        .with_robust(robust);
                    if weighted {
                        cfg = cfg.with_weights(Weights::analytic(weights.clone())?);
                    }

                    // Newton fast path through AftModel::fit
                    let fit = AftModel::fit(x.as_ref(), &durations, &events, family.clone(), &cfg)?;
                    assert!(fit.converged);

                    // Reference L-BFGS + FD Hessian path directly on the same equilibrated problem
                    let prep_w = prepare_typed_weights(&cfg.weights, durations.len())?;
                    let w_act = prep_w.values;
                    let (x_opt, centers, scales) = if ridge == 0.0 {
                        equilibrate_design(x.as_ref(), fit_intercept)?
                    } else {
                        (x.clone(), vec![0.0; x.ncols()], vec![1.0; x.ncols()])
                    };
                    let obj = LocScaleAftObj {
                        kind: *kind,
                        x: x_opt.as_ref(),
                        obs: &obs,
                        weights: &w_act,
                        fit_intercept,
                        ridge,
                    };
                    let x0 = init_loc_scale_theta(
                        x_opt.as_ref(),
                        &obs,
                        fit_intercept,
                        obj.has_scale_param(),
                        false,
                    );
                    let opt_ref = solve_mle(&obj, &x0, &cfg.optim)?;
                    assert!(opt_ref.converged);
                    let ll_ref = obj.eval_unpenalized_ll(&opt_ref.x)?;
                    let h_fd = hessian_from_grad(&obj, &opt_ref.x)?;
                    let inv_h_ref = invert_symmetric_spd(h_fd.as_ref(), "ref")?;
                    let vcov_eq_ref = if robust {
                        let sc = obj.unit_scores(&opt_ref.x)?;
                        compute_lin_wei_vcov(
                            inv_h_ref.as_ref(),
                            sc.as_ref(),
                            &w_act,
                            prep_w.kind,
                            None,
                        )?
                    } else {
                        inv_h_ref
                    };
                    let (theta_ref, vcov_ref) = if ridge == 0.0 {
                        let intercept_idx: &[usize] = if fit_intercept { &[0] } else { &[] };
                        unscale_affine_params_vcov(
                            &opt_ref.x,
                            vcov_eq_ref.as_ref(),
                            intercept_idx,
                            usize::from(fit_intercept),
                            -1.0,
                            &centers,
                            &scales,
                        )?
                    } else {
                        (opt_ref.x, vcov_eq_ref)
                    };

                    let d = fit.params.len();
                    let mut max_d_theta = 0.0_f64;
                    for j in 0..d {
                        max_d_theta = max_d_theta.max((fit.params[j] - theta_ref[j]).abs());
                    }
                    let mut max_d_vcov = 0.0_f64;
                    for r in 0..d {
                        for c in 0..d {
                            max_d_vcov =
                                max_d_vcov.max((fit.vcov[(r, c)] - vcov_ref[(r, c)]).abs());
                        }
                    }
                    let d_ll = (fit.log_likelihood - ll_ref).abs();

                    assert!(
                        max_d_theta <= 1e-8,
                        "{family:?} heavy={heavy_censor} int={fit_intercept} ridge={ridge} w={weighted}: max_d_theta={max_d_theta:.3e}"
                    );
                    assert!(
                        max_d_vcov <= 1e-6,
                        "{family:?} heavy={heavy_censor} int={fit_intercept} ridge={ridge} w={weighted}: max_d_vcov={max_d_vcov:.3e}"
                    );
                    assert!(
                        d_ll <= 1e-10,
                        "{family:?} heavy={heavy_censor} int={fit_intercept} ridge={ridge} w={weighted}: d_ll={d_ll:.3e}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn interval_left_and_gengamma_fallback_converge_cleanly() -> SoResult<()> {
        let (x, durations, events, _) = make_synthetic_aft_data(60, 2, false);
        let mut lower = Vec::with_capacity(60);
        let mut upper = Vec::with_capacity(60);
        for (i, &t) in durations.iter().enumerate() {
            match i % 5 {
                0 => {
                    // Left-censored [0, t]
                    lower.push(0.0);
                    upper.push(t);
                }
                1 => {
                    // Interval-censored [0.7*t, 1.4*t]
                    lower.push(0.7 * t);
                    upper.push(1.4 * t);
                }
                2 => {
                    // Right-censored [t, +inf)
                    lower.push(t);
                    upper.push(f64::INFINITY);
                }
                _ => {
                    // Exact
                    lower.push(t);
                    upper.push(t);
                }
            }
        }
        let cfg = AftConfig::default();
        for family in [
            AftFamily::Weibull,
            AftFamily::Exponential,
            AftFamily::LogLogistic,
            AftFamily::LogNormal,
            AftFamily::GeneralizedGamma,
        ] {
            let fit = AftModel::fit_interval(x.as_ref(), &lower, &upper, family.clone(), &cfg)?;
            assert!(fit.converged, "interval fit failed for {family:?}");
            assert!(fit.log_likelihood.is_finite());
            assert!(fit.std_errors.iter().all(|s| s.is_finite() && *s > 0.0));
        }

        // Right-censored GeneralizedGamma must also remain on bounded L-BFGS-B fallback.
        let fit_gg = AftModel::fit(
            x.as_ref(),
            &durations,
            &events,
            AftFamily::GeneralizedGamma,
            &cfg,
        )?;
        assert!(fit_gg.converged);
        assert!(fit_gg.shape.is_some());
        assert!(fit_gg.log_likelihood.is_finite());
        Ok(())
    }
}
