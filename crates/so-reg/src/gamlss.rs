//! Generalized Additive Models for Location, Scale, and Shape (`GamlssModel`,
//! Rigby & Stasinopoulos 2005; R `gamlss` parity).
//!
//! Simultaneously models all distributional parameters $(\mu, \sigma, \nu, \tau)$ with
//! parametric designs and penalized additive smooths (reusing `crate::gam::basis::fit_smooth_block`
//! and `crate::gam::reml::optimize_gaussian_smoothing` for zero-duplication REML/GCV smoothing
//! selection), supporting both Rigby–Stasinopoulos (`Rs`) and Cole–Green (`Cg`) cross-derivative
//! backfitting algorithms, exact GAIC, and Dunn–Smyth randomized quantile residuals.

use serde::{Deserialize, Serialize};
use so_core::{
    CoefficientRow, ConfInt, ConfigBuilder, FitDiagnostics, Predictable, SoError, SoResult, SoRng,
    SummaryTable, TabularFit, VcovKind, WeightKind, validate_finite_slice, validate_positive,
};
use so_linalg::{
    CholeskyJitterPolicy, ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, Par, SymEigSolver,
    cholesky_with_jitter, col_ref_from_slice, col_to_vec, mat_vec_mul, solve_lower_in_place,
    validate_finite_mat,
};
use so_special::{betainc, digamma, gammainc, lgamma, norm_cdf, norm_ppf, student_t_cdf, trigamma};

use crate::discrete::{Nb2DispCache, nb2_a_terms, nb2_f1_small};
use crate::gam::{
    FittedSmoothBlock, GamSmoothingMethod, SmoothTerm, fit_smooth_block,
    reml::{
        GaussianSufficientStats, PenaltyBlock, assemble_full_penalty, assemble_u_plus,
        optimize_gaussian_smoothing,
    },
};
use crate::glm::GlmLink;
use crate::utils::{
    HALF_LN_2PI, mad_zero_centered, median, normal_inference, quad_form, serde_mat,
    std_errors_from_vcov, symmetrize,
};

// ============================================================================
// 1. GamlssFamily, GamlssAlgorithm, Specs, Config & Fit Structs
// ============================================================================

/// Supported GAMLSS distributional families (`gamlss.dist` exact parameterizations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GamlssFamily {
    /// Gaussian `NO`: $Y \sim \mathcal{N}(\mu, \sigma^2)$ (2 params: $\mu, \sigma$).
    #[default]
    Normal,
    /// Log-Normal `LOGNO`: $\ln Y \sim \mathcal{N}(\mu, \sigma^2)$, $Y > 0$ (2 params: $\mu, \sigma$).
    LogNormal,
    /// Gamma `GA` (CV parameterization): $\operatorname{Var}(Y) = \sigma^2 \mu^2$, shape $k = \sigma^{-2}$,
    /// $Y > 0$ (2 params: $\mu, \sigma$).
    Gamma,
    /// Beta `BE`: $\operatorname{Var}(Y) = \sigma^2 \mu(1-\mu)$, $\sigma \in (0, 1)$,
    /// $\phi = (1-\sigma^2)/\sigma^2$, $Y \in (0, 1)$ (2 params: $\mu, \sigma$).
    Beta,
    /// Negative Binomial Type II `NBI`: $\operatorname{Var}(Y) = \mu + \sigma \mu^2$, $Y \in \mathbb{Z}_{\ge 0}$
    /// (2 params: $\mu, \sigma$).
    NegBin2,
    /// Student-$t$ `TF`: location $\mu$, scale $\sigma > 0$, degrees of freedom $\nu > 0$ (3 params: $\mu, \sigma, \nu$).
    StudentT,
}

impl GamlssFamily {
    /// Number of distributional parameters $K$ modeled by this family.
    #[must_use]
    pub const fn n_params(self) -> usize {
        match self {
            Self::Normal | Self::LogNormal | Self::Gamma | Self::Beta | Self::NegBin2 => 2,
            Self::StudentT => 3,
        }
    }

    /// Canonical parameter labels (`["mu", "sigma"]` or `["mu", "sigma", "nu"]`).
    #[must_use]
    pub const fn param_labels(self) -> &'static [&'static str] {
        match self {
            Self::Normal | Self::LogNormal | Self::Gamma | Self::Beta | Self::NegBin2 => {
                &["mu", "sigma"]
            }
            Self::StudentT => &["mu", "sigma", "nu"],
        }
    }

    /// Default link functions per distributional parameter matching R `gamlss.dist`.
    #[must_use]
    pub fn default_links(self) -> Vec<GlmLink> {
        match self {
            Self::Normal | Self::LogNormal => vec![GlmLink::Identity, GlmLink::Log],
            Self::Gamma | Self::NegBin2 => vec![GlmLink::Log, GlmLink::Log],
            Self::Beta => vec![GlmLink::Logit, GlmLink::Logit],
            Self::StudentT => vec![GlmLink::Identity, GlmLink::Log, GlmLink::Log],
        }
    }

    /// Validate that all response values lie inside the family's support.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any $y_i$ violates support constraints.
    pub fn validate_response(self, y: &[f64]) -> SoResult<()> {
        for (i, &yi) in y.iter().enumerate() {
            match self {
                Self::Normal | Self::StudentT => {}
                Self::LogNormal | Self::Gamma => {
                    if yi <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GamlssFamily::{self:?} requires strictly positive y, got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::Beta => {
                    if yi <= 0.0 || yi >= 1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GamlssFamily::Beta requires y strictly in (0, 1), got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::NegBin2 => {
                    if yi < 0.0 || yi.fract() != 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GamlssFamily::NegBin2 requires non-negative integer counts, got y[{i}] = {yi}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Outer backfitting algorithm for [`GamlssModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GamlssAlgorithm {
    /// Rigby & Stasinopoulos (2005) RS algorithm (sequential parameter-wise backfitting; default).
    #[default]
    Rs,
    /// Cole & Green (1992) CG algorithm using exact cross-derivative expected Fisher terms $f_{jk}$.
    Cg,
}

/// Model specification for a single distributional parameter $\theta_k$ ($\mu, \sigma, \nu, \tau$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamlssParamSpec {
    /// Link function $g_k(\theta_k) = \eta_k$ (`None` selects the family default link).
    pub link: Option<GlmLink>,
    /// Include an intercept column in the linear predictor (default `true`).
    pub include_intercept: bool,
    /// Additive smooth terms (P-spline, TPRS, cyclic cubic, etc.) for this parameter.
    pub smooths: Vec<SmoothTerm>,
    /// Smoothing-parameter selection criterion (`Reml`, `Ml`, `Gcv`, `Ubre`, or `Fixed`; default `Reml`).
    pub smoothing_method: GamSmoothingMethod,
    /// Optional fixed smoothing parameters $\lambda$ when `smoothing_method == Fixed`.
    pub fixed_lambdas: Option<Vec<f64>>,
}

impl Default for GamlssParamSpec {
    fn default() -> Self {
        Self {
            link: None,
            include_intercept: true,
            smooths: Vec::new(),
            smoothing_method: GamSmoothingMethod::Reml,
            fixed_lambdas: None,
        }
    }
}

impl GamlssParamSpec {
    /// Construct an intercept-only parameter specification with the family default link.
    #[must_use]
    pub fn intercept_only() -> Self {
        Self::default()
    }

    /// Override the link function for this distributional parameter.
    #[must_use]
    pub const fn with_link(mut self, link: GlmLink) -> Self {
        self.link = Some(link);
        self
    }

    /// Control whether an intercept column is prepended.
    #[must_use]
    pub const fn with_include_intercept(mut self, include_intercept: bool) -> Self {
        self.include_intercept = include_intercept;
        self
    }

    /// Attach additive smooth terms to this distributional parameter.
    #[must_use]
    pub fn with_smooths(mut self, smooths: Vec<SmoothTerm>) -> Self {
        self.smooths = smooths;
        self
    }

    /// Set smoothing-parameter selection method (`Reml`, `Ml`, `Gcv`, `Ubre`, `Fixed`).
    #[must_use]
    pub const fn with_smoothing_method(mut self, method: GamSmoothingMethod) -> Self {
        self.smoothing_method = method;
        self
    }

    /// Set fixed smoothing parameters (implies `GamSmoothingMethod::Fixed`).
    #[must_use]
    pub fn with_fixed_lambdas(mut self, lambdas: Vec<f64>) -> Self {
        self.smoothing_method = GamSmoothingMethod::Fixed;
        self.fixed_lambdas = Some(lambdas);
        self
    }
}

/// Borrowed design inputs for a single distributional parameter $\theta_k$.
#[derive(Debug, Clone, Copy, Default)]
pub struct GamlssParamDesign<'a> {
    /// Optional parametric covariate matrix ($n \times p_{0, k}$).
    pub x_param: Option<MatRef<'a, f64>>,
    /// Optional smooth covariate matrix ($n \times d_{s, k}$) indexed by `GamlssParamSpec::smooths`.
    pub x_smooth: Option<MatRef<'a, f64>>,
    /// Optional parametric column names.
    pub param_names: Option<&'a [String]>,
}

impl<'a> GamlssParamDesign<'a> {
    /// Intercept-only design (no external parametric or smooth covariates).
    #[must_use]
    pub const fn intercept_only() -> Self {
        Self {
            x_param: None,
            x_smooth: None,
            param_names: None,
        }
    }

    /// Parametric-only design from matrix `x_param`.
    #[must_use]
    pub const fn parametric(x_param: MatRef<'a, f64>) -> Self {
        Self {
            x_param: Some(x_param),
            x_smooth: None,
            param_names: None,
        }
    }

    /// Smooth-only design from covariate matrix `x_smooth`.
    #[must_use]
    pub const fn smooth(x_smooth: MatRef<'a, f64>) -> Self {
        Self {
            x_param: None,
            x_smooth: Some(x_smooth),
            param_names: None,
        }
    }

    /// Joint parametric + smooth design.
    #[must_use]
    pub const fn parametric_and_smooth(
        x_param: MatRef<'a, f64>,
        x_smooth: MatRef<'a, f64>,
    ) -> Self {
        Self {
            x_param: Some(x_param),
            x_smooth: Some(x_smooth),
            param_names: None,
        }
    }
}

/// Configuration for [`GamlssModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamlssConfig {
    /// Distributional family (default [`GamlssFamily::Normal`]).
    pub family: GamlssFamily,
    /// Outer backfitting algorithm (`Rs` default, or `Cg`).
    pub algorithm: GamlssAlgorithm,
    /// Per-parameter specifications (`len == 0` defaults to intercept-only for every parameter).
    pub param_specs: Vec<GamlssParamSpec>,
    /// Maximum outer backfitting cycles (default `100`).
    pub max_outer_iter: usize,
    /// Maximum inner RS iterations per parameter (default `25`).
    pub max_inner_iter: usize,
    /// Relative global-deviance convergence tolerance (default `1e-6`).
    pub tol: f64,
    /// Optional strictly positive prior weights $\omega_i > 0$.
    pub weights: Option<Vec<f64>>,
    /// Significance level $\alpha \in (0, 1)$ for coefficient confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for GamlssConfig {
    fn default() -> Self {
        Self {
            family: GamlssFamily::Normal,
            algorithm: GamlssAlgorithm::Rs,
            param_specs: Vec::new(),
            max_outer_iter: 100,
            max_inner_iter: 25,
            tol: 1e-6,
            weights: None,
            alpha: 0.05,
        }
    }
}

impl GamlssConfig {
    /// Create a fluent [`GamlssConfigBuilder`] for `family`.
    #[must_use]
    pub fn builder(family: GamlssFamily) -> GamlssConfigBuilder {
        GamlssConfigBuilder {
            config: Self {
                family,
                ..Self::default()
            },
        }
    }

    /// Validate configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid tolerances, weights, or parameter spec count.
    pub fn validate(&self, n: usize) -> SoResult<()> {
        if self.max_outer_iter == 0 || self.max_inner_iter == 0 {
            return Err(SoError::InvalidInput(
                "GamlssConfig iteration budgets must be at least 1".to_owned(),
            ));
        }
        validate_positive("GamlssConfig::tol", self.tol)?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "GamlssConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        let k_fam = self.family.n_params();
        if !self.param_specs.is_empty() && self.param_specs.len() != k_fam {
            return Err(SoError::DimensionMismatch {
                context: format!("GamlssConfig::param_specs for {:?}", self.family),
                expected: k_fam,
                actual: self.param_specs.len(),
            });
        }
        for spec in &self.param_specs {
            if let Some(link) = spec.link {
                link.validate()?;
            }
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GamlssConfig::weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "GamlssConfig::weights".to_owned(),
                        index: i,
                    });
                }
                if wi <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "GamlssConfig::weights must be strictly positive, got w[{i}] = {wi}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Fluent builder for [`GamlssConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GamlssConfigBuilder {
    config: GamlssConfig,
}

impl GamlssConfigBuilder {
    /// Select distributional family.
    #[must_use]
    pub const fn with_family(mut self, family: GamlssFamily) -> Self {
        self.config.family = family;
        self
    }

    /// Select backfitting algorithm (`Rs` or `Cg`).
    #[must_use]
    pub const fn with_algorithm(mut self, algorithm: GamlssAlgorithm) -> Self {
        self.config.algorithm = algorithm;
        self
    }

    /// Provide per-parameter model specifications (length $K$).
    #[must_use]
    pub fn with_param_specs(mut self, param_specs: Vec<GamlssParamSpec>) -> Self {
        self.config.param_specs = param_specs;
        self
    }

    /// Set maximum outer backfitting iterations.
    #[must_use]
    pub const fn with_max_outer_iter(mut self, max_outer_iter: usize) -> Self {
        self.config.max_outer_iter = max_outer_iter;
        self
    }

    /// Set maximum inner RS iterations.
    #[must_use]
    pub const fn with_max_inner_iter(mut self, max_inner_iter: usize) -> Self {
        self.config.max_inner_iter = max_inner_iter;
        self
    }

    /// Set relative global-deviance convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.tol = tol;
        self
    }

    /// Attach strictly positive prior weights $\omega_i > 0$.
    #[must_use]
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.config.weights = Some(weights);
        self
    }

    /// Set confidence-interval significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }
}

impl ConfigBuilder for GamlssConfigBuilder {
    type Config = GamlssConfig;

    fn build(self) -> SoResult<Self::Config> {
        if self.config.max_outer_iter == 0 || self.config.max_inner_iter == 0 {
            return Err(SoError::InvalidInput(
                "GamlssConfig iteration budgets must be at least 1".to_owned(),
            ));
        }
        validate_positive("GamlssConfig::tol", self.config.tol)?;
        if !self.config.alpha.is_finite() || self.config.alpha <= 0.0 || self.config.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "GamlssConfig::alpha must lie in (0, 1), got {}",
                self.config.alpha
            )));
        }
        let k_fam = self.config.family.n_params();
        if !self.config.param_specs.is_empty() && self.config.param_specs.len() != k_fam {
            return Err(SoError::DimensionMismatch {
                context: format!("GamlssConfig::param_specs for {:?}", self.config.family),
                expected: k_fam,
                actual: self.config.param_specs.len(),
            });
        }
        Ok(self.config)
    }
}

/// Fitted submodel for a single GAMLSS distributional parameter ($\mu$, $\sigma$, or $\nu$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamlssParamFit {
    /// Distributional parameter label (`"mu"`, `"sigma"`, or `"nu"`).
    pub param_label: String,
    /// Link function used for this parameter.
    pub link: GlmLink,
    /// Whether an intercept was prepended.
    pub has_intercept: bool,
    /// Number of external parametric covariates (excluding intercept).
    pub n_param_external: usize,
    /// Estimated basis + parametric coefficients $\hat{\delta}_k$.
    pub coefficients: Vec<f64>,
    /// Approximate standard errors $\sqrt{\operatorname{diag}(H_k^{-1})}$.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at level $1 - \alpha$.
    pub conf_int: Vec<ConfInt>,
    /// Parameter covariance matrix $H_k^{-1} = (D_k^\top W_{kk} D_k + S_{\lambda, k})^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Parameter names aligned with `coefficients`.
    pub param_names: Vec<String>,
    /// Selected smoothing penalties $\lambda_{k, s}$.
    pub lambdas: Vec<f64>,
    /// Effective degrees of freedom $\operatorname{tr}(H_k^{-1} D_k^\top W_{kk} D_k)$.
    pub edf: f64,
    /// In-sample linear predictor $\hat{\eta}_k$.
    pub fitted_eta: Vec<f64>,
    /// In-sample distributional parameter $\hat{\theta}_k = g_k^{-1}(\hat{\eta}_k)$.
    pub fitted_theta: Vec<f64>,
    /// Stateful fitted smooth blocks for out-of-sample prediction.
    pub smooth_blocks: Vec<FittedSmoothBlock>,
    /// Starting column offset of each smooth block inside `coefficients`.
    pub smooth_offsets: Vec<usize>,
}

impl GamlssParamFit {
    /// Predict linear predictor $\hat{\eta}_k$ and parameter scale $\hat{\theta}_k$ on new data.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_design(
        &self,
        design: &GamlssParamDesign<'_>,
        n_rows: usize,
    ) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let mut eta = vec![0.0_f64; n_rows];
        let mut col_off = 0usize;
        if self.has_intercept {
            let b0 = self.coefficients[0];
            eta.fill(b0);
            col_off = 1;
        }
        if self.n_param_external > 0 {
            let xp = design.x_param.ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "GamlssParamFit({}): x_param required ({} columns)",
                    self.param_label, self.n_param_external
                ))
            })?;
            validate_finite_mat("x_param", xp)?;
            if xp.nrows() != n_rows || xp.ncols() != self.n_param_external {
                return Err(SoError::DimensionMismatch {
                    context: format!("GamlssParamFit({}) x_param", self.param_label),
                    expected: self.n_param_external,
                    actual: xp.ncols(),
                });
            }
            for j in 0..self.n_param_external {
                let bj = self.coefficients[col_off + j];
                for (i, slot) in eta.iter_mut().enumerate() {
                    *slot += xp[(i, j)] * bj;
                }
            }
        }
        if !self.smooth_blocks.is_empty() {
            let xs = design.x_smooth.ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "GamlssParamFit({}): x_smooth required for {} smooth block(s)",
                    self.param_label,
                    self.smooth_blocks.len()
                ))
            })?;
            validate_finite_mat("x_smooth", xs)?;
            if xs.nrows() != n_rows {
                return Err(SoError::DimensionMismatch {
                    context: format!("GamlssParamFit({}) x_smooth rows", self.param_label),
                    expected: n_rows,
                    actual: xs.nrows(),
                });
            }
            for (blk, &off) in self.smooth_blocks.iter().zip(self.smooth_offsets.iter()) {
                let x_sub = gather_cov_cols(xs, &blk.col_indices)?;
                let b_new = blk.kind.eval(x_sub.as_ref())?;
                let coef_slice = &self.coefficients[off..off + blk.n_cols];
                let contrib = mat_vec_mul(b_new.as_ref(), coef_slice)?;
                for (e_slot, &c) in eta.iter_mut().zip(contrib.iter()) {
                    *e_slot += c;
                }
            }
        }
        let theta: Vec<f64> = eta.iter().map(|&e| self.link.inv_link(e)).collect();
        Ok((eta, theta))
    }
}

/// Multi-parameter out-of-sample predictions from [`GamlssFit::predict_params`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamlssPrediction {
    /// Predicted location parameter $\hat{\mu}$.
    pub mu: Vec<f64>,
    /// Predicted scale / dispersion parameter $\hat{\sigma}$.
    pub sigma: Vec<f64>,
    /// Predicted shape parameter $\hat{\nu}$ (`Some` for 3-parameter families such as `StudentT`).
    pub nu: Option<Vec<f64>>,
    /// Linear predictors $\hat{\eta}_k$ per distributional parameter ($k = 0..K-1$).
    pub eta: Vec<Vec<f64>>,
}

/// Fitted GAMLSS model returned by [`GamlssModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamlssFit {
    /// Active distributional family.
    pub family: GamlssFamily,
    /// Outer backfitting algorithm used (`Rs` or `Cg`).
    pub algorithm: GamlssAlgorithm,
    /// Fitted parameter submodels (`[mu, sigma]` or `[mu, sigma, nu]`).
    pub params: Vec<GamlssParamFit>,
    /// Maximized weighted log-likelihood $\sum_i \omega_i \ell_i$.
    pub log_likelihood: f64,
    /// Global deviance $\operatorname{GD} = -2\sum_i \omega_i \ell_i$.
    pub global_deviance: f64,
    /// Total effective degrees of freedom $\sum_{k=1}^K \operatorname{edf}_k$.
    pub edf_total: f64,
    /// Generalized AIC with penalty $\kappa = 2$.
    pub aic: f64,
    /// Generalized AIC with penalty $\kappa = \ln n$ (BIC / SBC).
    pub bic: f64,
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Outer backfitting iterations completed.
    pub iterations: usize,
    /// Whether global deviance converged within tolerance.
    pub converged: bool,
}

impl GamlssFit {
    /// Generalized Akaike Information Criterion $\operatorname{GAIC}(\kappa) = \operatorname{GD} + \kappa \cdot \operatorname{edf}_{\text{total}}$.
    #[must_use]
    pub fn gaic(&self, penalty_k: f64) -> f64 {
        self.global_deviance + penalty_k * self.edf_total
    }

    /// Predict all distributional parameters $(\hat{\mu}, \hat{\sigma}, \hat{\nu})$ on new designs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on design count/dimension mismatch or non-finite inputs.
    pub fn predict_params(&self, designs: &[GamlssParamDesign<'_>]) -> SoResult<GamlssPrediction> {
        let k_fam = self.params.len();
        if designs.len() != k_fam {
            return Err(SoError::DimensionMismatch {
                context: "GamlssFit::predict_params designs".to_owned(),
                expected: k_fam,
                actual: designs.len(),
            });
        }
        let n_rows = designs
            .iter()
            .find_map(|d| {
                d.x_param
                    .map(|m| m.nrows())
                    .or_else(|| d.x_smooth.map(|m| m.nrows()))
            })
            .unwrap_or(1);

        let mut etas = Vec::with_capacity(k_fam);
        let mut thetas = Vec::with_capacity(k_fam);
        for (k, (pfit, des)) in self.params.iter().zip(designs.iter()).enumerate() {
            let (e_k, mut t_k) = pfit.predict_design(des, n_rows)?;
            for v in &mut t_k {
                *v = clamp_param(self.family, k, *v);
            }
            etas.push(e_k);
            thetas.push(t_k);
        }
        let mu = thetas[0].clone();
        let sigma = thetas[1].clone();
        let nu = thetas.get(2).cloned();
        Ok(GamlssPrediction {
            mu,
            sigma,
            nu,
            eta: etas,
        })
    }

    /// Compute Dunn & Smyth (1996) randomized quantile residuals $r_{q, i} = \Phi^{-1}(u_i)$.
    ///
    /// For continuous families, $u_i = F(y_i; \hat{\theta}_i)$. For discrete `NegBin2`, draws
    /// $u_i \sim \operatorname{Uniform}(F_{\text{NB}}(y_i - 1), F_{\text{NB}}(y_i)]$ via `rng`
    /// (or takes the deterministic interval midpoint when `rng` is `None`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `y.len() != self.n_obs` or `y` violates family support.
    pub fn rq_residuals(&self, y: &[f64], mut rng: Option<&mut SoRng>) -> SoResult<Vec<f64>> {
        if y.len() != self.n_obs {
            return Err(SoError::DimensionMismatch {
                context: "GamlssFit::rq_residuals y".to_owned(),
                expected: self.n_obs,
                actual: y.len(),
            });
        }
        validate_finite_slice("y", y)?;
        self.family.validate_response(y)?;

        let mu = &self.params[0].fitted_theta;
        let sigma = &self.params[1].fitted_theta;
        let nu = self.params.get(2).map(|p| p.fitted_theta.as_slice());

        let mut out = Vec::with_capacity(self.n_obs);
        for i in 0..self.n_obs {
            let u = match self.family {
                GamlssFamily::Normal => norm_cdf((y[i] - mu[i]) / sigma[i]),
                GamlssFamily::LogNormal => norm_cdf((y[i].ln() - mu[i]) / sigma[i]),
                GamlssFamily::Gamma => {
                    let k = 1.0 / (sigma[i] * sigma[i]);
                    gammainc(k, k * y[i] / mu[i])
                }
                GamlssFamily::Beta => {
                    let m = clamp_param(GamlssFamily::Beta, 0, mu[i]);
                    let s = clamp_param(GamlssFamily::Beta, 1, sigma[i]);
                    let phi = (1.0 - s * s) / (s * s);
                    betainc(m * phi, (1.0 - m) * phi, y[i])
                }
                GamlssFamily::NegBin2 => {
                    let r = 1.0 / sigma[i].max(1e-8);
                    let p_nb = 1.0 / (1.0 + sigma[i] * mu[i]);
                    let b = betainc(r, y[i] + 1.0, p_nb);
                    let a = if y[i] >= 1.0 {
                        betainc(r, y[i], p_nb)
                    } else {
                        0.0
                    };
                    let frac = match rng.as_deref_mut() {
                        Some(rgen) => rgen.next_f64(),
                        None => 0.5,
                    };
                    a + frac * (b - a).max(0.0)
                }
                GamlssFamily::StudentT => {
                    let df = nu.map_or(10.0, |v| v[i]);
                    student_t_cdf((y[i] - mu[i]) / sigma[i], df)
                }
            };
            out.push(norm_ppf(u.clamp(1e-15, 1.0 - 1e-15)));
        }
        Ok(out)
    }

    /// Format all distributional parameter estimates as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("GAMLSS Results");
        tbl.metadata = vec![
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Algorithm".to_owned(), format!("{:?}", self.algorithm)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            (
                "Global Deviance".to_owned(),
                format!("{:.4}", self.global_deviance),
            ),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("Total EDF".to_owned(), format!("{:.3}", self.edf_total)),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            ("Converged".to_owned(), format!("{}", self.converged)),
        ];
        tbl.rows = self.coefficient_rows();
        tbl
    }
}

impl Predictable<MatRef<'_, f64>> for GamlssFit {
    type Output = Vec<f64>;

    /// Predict the location parameter $\hat{\mu}$ from a single covariate matrix `input`.
    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        let mu_fit = &self.params[0];
        let des = GamlssParamDesign {
            x_param: if mu_fit.n_param_external > 0 {
                Some(*input)
            } else {
                None
            },
            x_smooth: if !mu_fit.smooth_blocks.is_empty() {
                Some(*input)
            } else {
                None
            },
            param_names: None,
        };
        let (_, mut mu) = mu_fit.predict_design(&des, input.nrows())?;
        for v in &mut mu {
            *v = clamp_param(self.family, 0, *v);
        }
        Ok(mu)
    }
}

impl TabularFit for GamlssFit {
    fn model_label(&self) -> String {
        format!("GAMLSS ({:?}, {:?})", self.family, self.algorithm)
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let mut rows = Vec::new();
        for pfit in &self.params {
            for i in 0..pfit.coefficients.len() {
                rows.push(CoefficientRow {
                    name: format!("{}:{}", pfit.param_label, pfit.param_names[i]),
                    estimate: pfit.coefficients[i],
                    std_error: pfit.std_errors[i],
                    statistic: pfit.z_values[i],
                    p_value: pfit.p_values[i],
                    conf_int: pfit.conf_int[i],
                });
            }
        }
        rows
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.edf_total,
            df_resid: (self.n_obs as f64 - self.edf_total).max(0.0),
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

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        vec![
            ("Global Deviance".to_owned(), self.global_deviance),
            ("Total EDF".to_owned(), self.edf_total),
        ]
    }
}

// ============================================================================
// 2. Family Log-Likelihoods, Scores & Expected Fisher Information
// ============================================================================

/// Clamp distributional parameter $\theta_k$ into its numerically safe interior domain.
///
/// Applies `#295 #4` mandatory bounds for `Beta`: $\mu \in \[10^{-8}, 1 - 10^{-8}\]$ and
/// $\sigma \in \[10^{-6}, 1 - 10^{-6}\]$.
#[inline]
fn clamp_param(family: GamlssFamily, k: usize, val: f64) -> f64 {
    match (family, k) {
        (GamlssFamily::Normal | GamlssFamily::LogNormal, 0) => val,
        (GamlssFamily::Normal | GamlssFamily::LogNormal, _) => val.clamp(1e-6, 1e8),
        (GamlssFamily::Gamma, 0) => val.clamp(1e-8, 1e12),
        (GamlssFamily::Gamma, _) => val.clamp(1e-6, 1e3),
        (GamlssFamily::Beta, 0) => val.clamp(1e-8, 1.0 - 1e-8),
        (GamlssFamily::Beta, _) => val.clamp(1e-6, 1.0 - 1e-6),
        (GamlssFamily::NegBin2, 0) => val.clamp(1e-8, 1e12),
        (GamlssFamily::NegBin2, _) => val.clamp(1e-8, 1e4),
        (GamlssFamily::StudentT, 0) => val,
        (GamlssFamily::StudentT, 1) => val.clamp(1e-6, 1e8),
        (GamlssFamily::StudentT, _) => val.clamp(0.5, 1e5),
    }
}

/// Evaluate $\ell_i$, first scores `u[0..K]`, diagonal expected Fisher `f_diag[0..K]`,
/// and symmetric cross Fisher `f_cross[j][k]` ($j \ne k$) at observation `y_i`.
struct ObsDerivs {
    ll: f64,
    u: [f64; 3],
    f_diag: [f64; 3],
    f_cross: [[f64; 3]; 3],
}

#[inline]
fn eval_obs_derivs(family: GamlssFamily, y: f64, theta: &[f64]) -> ObsDerivs {
    let mut u = [0.0_f64; 3];
    let mut f_diag = [1e-12_f64; 3];
    let mut f_cross = [[0.0_f64; 3]; 3];

    let ll = match family {
        GamlssFamily::Normal => {
            let mu = theta[0];
            let s = clamp_param(family, 1, theta[1]);
            let s2 = s * s;
            let r = y - mu;
            let r2 = r * r;
            u[0] = r / s2;
            u[1] = (r2 - s2) / (s2 * s);
            f_diag[0] = 1.0 / s2;
            f_diag[1] = 2.0 / s2;
            -HALF_LN_2PI - s.ln() - 0.5 * r2 / s2
        }
        GamlssFamily::LogNormal => {
            let z = y.ln();
            let mu = theta[0];
            let s = clamp_param(family, 1, theta[1]);
            let s2 = s * s;
            let r = z - mu;
            let r2 = r * r;
            u[0] = r / s2;
            u[1] = (r2 - s2) / (s2 * s);
            f_diag[0] = 1.0 / s2;
            f_diag[1] = 2.0 / s2;
            -HALF_LN_2PI - s.ln() - z - 0.5 * r2 / s2
        }
        GamlssFamily::Gamma => {
            let mu = clamp_param(family, 0, theta[0]);
            let s = clamp_param(family, 1, theta[1]);
            let s2 = s * s;
            let k = 1.0 / s2;
            let ratio = y / mu;
            let ln_ratio = ratio.ln();
            let ln_k = k.ln();
            u[0] = (y - mu) / (s2 * mu * mu);
            u[1] = (2.0 / (s2 * s)) * (ratio - ln_ratio - ln_k + digamma(k) - 1.0);
            f_diag[0] = 1.0 / (s2 * mu * mu);
            let delta1 = if k > 1e4 {
                let inv_k = 1.0 / k;
                let inv_k2 = inv_k * inv_k;
                0.5 * inv_k2 + (1.0 / 6.0) * inv_k2 * inv_k - (1.0 / 30.0) * inv_k2 * inv_k2 * inv_k
            } else {
                (trigamma(k) - 1.0 / k).max(1e-18)
            };
            f_diag[1] = (4.0 * k * k * k * delta1).max(1e-12);
            k * (ln_k + ln_ratio) - k * ratio - y.ln() - lgamma(k)
        }
        GamlssFamily::Beta => {
            let mu = clamp_param(family, 0, theta[0]);
            let s = clamp_param(family, 1, theta[1]);
            let s2 = s * s;
            let phi = (1.0 - s2) / s2;
            let a = (mu * phi).max(1e-10);
            let b = ((1.0 - mu) * phi).max(1e-10);
            let ln_y = y.ln();
            let ln_1my = (1.0 - y).ln();
            let psi_a = digamma(a);
            let psi_b = digamma(b);
            let psi_phi = digamma(phi);
            let tri_a = trigamma(a);
            let tri_b = trigamma(b);
            let tri_phi = trigamma(phi);
            let two_over_s3 = 2.0 / (s2 * s);

            u[0] = phi * (ln_y - ln_1my - psi_a + psi_b);
            u[1] = -two_over_s3 * (mu * (ln_y - psi_a) + (1.0 - mu) * (ln_1my - psi_b) + psi_phi);
            f_diag[0] = (phi * phi * (tri_a + tri_b)).max(1e-12);
            let f_ss_raw = (4.0 / (s2 * s2 * s2))
                * (mu * mu * tri_a + (1.0 - mu) * (1.0 - mu) * tri_b - tri_phi);
            f_diag[1] = f_ss_raw.max(1e-12);
            let f_ms = -two_over_s3 * phi * (mu * tri_a - (1.0 - mu) * tri_b);
            f_cross[0][1] = f_ms;
            f_cross[1][0] = f_ms;

            lgamma(phi) - lgamma(a) - lgamma(b) + (a - 1.0) * ln_y + (b - 1.0) * ln_1my
        }
        GamlssFamily::NegBin2 => {
            let mu = clamp_param(family, 0, theta[0]);
            let s = clamp_param(family, 1, theta[1]);
            let r = 1.0 / s;
            let sm = s * mu;
            let op_sm = 1.0 + sm;
            let cache = Nb2DispCache::new(s, true, mu > 150.0);
            let (a_term, da_dphi, d2a_dphi2) = nb2_a_terms(y, &cache, true, mu > 150.0);

            let ll_val = a_term - lgamma(y + 1.0) + if y > 0.0 { y * mu.ln() } else { 0.0 }
                - (y + r) * sm.ln_1p();

            let f1_val = if sm < 1e-3 {
                nb2_f1_small(sm)
            } else {
                (sm.ln_1p() - sm / op_sm) / (sm * sm)
            };
            let dl_dphi = da_dphi + s * mu * mu * f1_val - y * sm / op_sm;
            u[0] = (y - mu) / (mu * op_sm);
            u[1] = dl_dphi / s;
            f_diag[0] = (1.0 / (mu * op_sm)).max(1e-12);

            // Lawless (1987) expected Fisher f_{sigma, sigma}
            let f_ss = if mu <= 150.0 {
                let p0_log = -r * sm.ln_1p();
                if p0_log > -700.0 {
                    let q_prob = sm / op_sm;
                    let mut p_k = p0_log.exp();
                    let mut surv = (1.0 - p_k).max(0.0);
                    let mut tail_sum = 0.0_f64;
                    for k_int in 0..2000usize {
                        if surv < 1e-14 {
                            break;
                        }
                        let kr = (k_int as f64) + r;
                        tail_sum += surv / (kr * kr);
                        p_k *= (kr * q_prob) / ((k_int + 1) as f64);
                        surv = (surv - p_k).max(0.0);
                    }
                    let inv_s2 = r * r;
                    (inv_s2 * inv_s2 * tail_sum - mu * inv_s2 / op_sm).max(1e-6 * inv_s2)
                } else {
                    let d2l_dphi2 =
                        d2a_dphi2 - s * mu * mu * f1_val + (r * sm * sm - y * sm) / (op_sm * op_sm);
                    let obs_neg_h = -(d2l_dphi2 - dl_dphi) / (s * s);
                    obs_neg_h.max(1e-6 / (s * s))
                }
            } else {
                let d2l_dphi2 =
                    d2a_dphi2 - s * mu * mu * f1_val + (r * sm * sm - y * sm) / (op_sm * op_sm);
                let obs_neg_h = -(d2l_dphi2 - dl_dphi) / (s * s);
                obs_neg_h.max(1e-6 / (s * s))
            };
            f_diag[1] = f_ss.max(1e-12);
            ll_val
        }
        GamlssFamily::StudentT => {
            let mu = theta[0];
            let s = clamp_param(family, 1, theta[1]);
            let nu = clamp_param(family, 2, theta[2]);
            let s2 = s * s;
            let r = y - mu;
            let z2 = (r * r) / s2;
            let nu_p_z2 = nu + z2;
            let half_nu = 0.5 * nu;
            let half_nup1 = 0.5 * (nu + 1.0);
            let z2_over_nu = z2 / nu;

            u[0] = ((nu + 1.0) / nu_p_z2) * (r / s2);
            u[1] = (nu / s) * ((z2 - 1.0) / nu_p_z2);
            u[2] = 0.5
                * (digamma(half_nup1) - digamma(half_nu) - 1.0 / nu - z2_over_nu.ln_1p()
                    + ((nu + 1.0) * z2) / (nu * nu_p_z2));

            f_diag[0] = ((nu + 1.0) / ((nu + 3.0) * s2)).max(1e-12);
            f_diag[1] = ((2.0 * nu) / ((nu + 3.0) * s2)).max(1e-12);
            let f_nn = if nu > 50.0 {
                // Cancellation-free Legendre-duplication series (#292 §4.6)
                let rv = 1.0 / nu;
                let r2 = rv * rv;
                let r4 = r2 * r2;
                let r5 = r4 * rv;
                let r7 = r5 * r2;
                let r9 = r7 * r2;
                0.25 * ((2.0 * r4 * (7.0 + 3.0 * rv)) / ((1.0 + rv) * (1.0 + 3.0 * rv)) - 2.0 * r5
                    + 6.0 * r7
                    - 34.0 * r9)
            } else {
                0.25 * (trigamma(half_nu)
                    - trigamma(half_nup1)
                    - (2.0 * (nu + 5.0)) / (nu * (nu + 1.0) * (nu + 3.0)))
            };
            f_diag[2] = f_nn.max(1e-14);
            let f_sn = -2.0 / (s * (nu + 1.0) * (nu + 3.0));
            f_cross[1][2] = f_sn;
            f_cross[2][1] = f_sn;

            lgamma(half_nup1)
                - lgamma(half_nu)
                - 0.5 * (std::f64::consts::PI * nu).ln()
                - s.ln()
                - half_nup1 * z2_over_nu.ln_1p()
        }
    };

    ObsDerivs {
        ll,
        u,
        f_diag,
        f_cross,
    }
}

/// Evaluate total weighted log-likelihood $\sum_i \omega_i \ell_i$ across all observations.
fn eval_total_loglik(family: GamlssFamily, y: &[f64], prior_w: &[f64], thetas: &[Vec<f64>]) -> f64 {
    let n = y.len();
    let k_fam = family.n_params();
    let mut th_i = [0.0_f64; 3];
    let mut total = 0.0_f64;
    for i in 0..n {
        for k in 0..k_fam {
            th_i[k] = thetas[k][i];
        }
        let d = eval_obs_derivs(family, y[i], &th_i[..k_fam]);
        if !d.ll.is_finite() {
            return f64::NEG_INFINITY;
        }
        total += prior_w[i] * d.ll;
    }
    total
}

// ============================================================================
// 3. Internal Design Builder & Penalized WLS / REML Step
// ============================================================================

fn gather_cov_cols(x: MatRef<'_, f64>, col_indices: &[usize]) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let d = col_indices.len();
    for &c in col_indices {
        if c >= x.ncols() {
            return Err(SoError::InvalidInput(format!(
                "smooth col_index {c} out of bounds for x_smooth with {} cols",
                x.ncols()
            )));
        }
    }
    Ok(Mat::from_fn(n, d, |i, j| x[(i, col_indices[j])]))
}

struct ParamWorkspace {
    label: String,
    link: GlmLink,
    has_intercept: bool,
    n_param_external: usize,
    design: Mat<f64>,
    param_names: Vec<String>,
    smooth_blocks: Vec<FittedSmoothBlock>,
    smooth_offsets: Vec<usize>,
    penalty_blocks: Vec<PenaltyBlock>,
    u_plus: Mat<f64>,
    m0: usize,
    m_pen: usize,
    smoothing_method: GamSmoothingMethod,
    rho: Vec<f64>,
    coef: Vec<f64>,
    eta: Vec<f64>,
    theta: Vec<f64>,
    h_inv: Mat<f64>,
    edf: f64,
}

impl ParamWorkspace {
    fn penalty_quad(&self, coef: &[f64]) -> SoResult<f64> {
        if self.m_pen == 0 {
            return Ok(0.0);
        }
        let p = self.design.ncols();
        let lambdas: Vec<f64> = self.rho.iter().map(|&r| r.exp()).collect();
        let mut s_lam = Mat::<f64>::zeros(p, p);
        assemble_full_penalty(p, &self.penalty_blocks, &lambdas, &mut s_lam);
        Ok(quad_form(coef, s_lam.as_ref())?.max(0.0))
    }
}

fn build_param_workspace(
    n: usize,
    spec: &GamlssParamSpec,
    design_in: &GamlssParamDesign<'_>,
    init_theta_const: f64,
    family: GamlssFamily,
    k_idx: usize,
) -> SoResult<ParamWorkspace> {
    let label = family.param_labels()[k_idx];
    let default_link = family.default_links()[k_idx];
    let link = spec.link.unwrap_or(default_link);
    link.validate()?;
    let mut cols: Vec<Vec<f64>> = Vec::new();
    let mut names: Vec<String> = Vec::new();

    if spec.include_intercept {
        cols.push(vec![1.0_f64; n]);
        names.push("(Intercept)".to_owned());
    }

    let n_param_external = if let Some(xp) = design_in.x_param {
        validate_finite_mat("x_param", xp)?;
        if xp.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("GamlssModel({label}) x_param rows"),
                expected: n,
                actual: xp.nrows(),
            });
        }
        let p0 = xp.ncols();
        for j in 0..p0 {
            cols.push((0..n).map(|i| xp[(i, j)]).collect());
            let nm = design_in
                .param_names
                .and_then(|arr| arr.get(j).cloned())
                .unwrap_or_else(|| format!("x{j}"));
            names.push(nm);
        }
        p0
    } else {
        0
    };

    let mut smooth_blocks = Vec::new();
    let mut smooth_offsets = Vec::new();
    let mut penalty_blocks = Vec::new();
    let mut next_pen_idx = 0usize;

    if !spec.smooths.is_empty() {
        let xs = design_in.x_smooth.ok_or_else(|| {
            SoError::InvalidInput(format!(
                "GamlssModel({label}): x_smooth required when smooths are specified"
            ))
        })?;
        validate_finite_mat("x_smooth", xs)?;
        if xs.nrows() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("GamlssModel({label}) x_smooth rows"),
                expected: n,
                actual: xs.nrows(),
            });
        }
        for st in &spec.smooths {
            let x_cov = gather_cov_cols(xs, &st.col_indices)?;
            let (b_mat, fitted_blk) = fit_smooth_block(
                &st.label,
                &st.basis,
                &st.col_indices,
                x_cov.as_ref(),
                st.scale_penalty,
            )?;
            let off = cols.len();
            let width = fitted_blk.n_cols;
            for j in 0..width {
                cols.push((0..n).map(|i| b_mat[(i, j)]).collect());
                names.push(format!("{}.{j}", st.label));
            }
            let n_p_loc = fitted_blk.penalties.len();
            let pen_indices: Vec<usize> = (next_pen_idx..next_pen_idx + n_p_loc).collect();
            next_pen_idx += n_p_loc;
            let pblk = PenaltyBlock::new(off, width, pen_indices, fitted_blk.penalties.clone())?;
            penalty_blocks.push(pblk);
            smooth_offsets.push(off);
            smooth_blocks.push(fitted_blk);
        }
    }

    let p = cols.len();
    if p == 0 {
        return Err(SoError::InvalidInput(format!(
            "GamlssModel({label}) design has 0 columns (enable include_intercept or pass covariates)"
        )));
    }
    let design = Mat::from_fn(n, p, |i, j| cols[j][i]);
    let (u_plus, m0) = assemble_u_plus(p, &penalty_blocks);
    let m_pen = next_pen_idx;

    let rho = if m_pen == 0 {
        Vec::new()
    } else if let Some(ref fl) = spec.fixed_lambdas {
        if fl.len() != m_pen {
            return Err(SoError::DimensionMismatch {
                context: format!("GamlssModel({label}) fixed_lambdas"),
                expected: m_pen,
                actual: fl.len(),
            });
        }
        fl.iter().map(|&l| l.max(1e-12).ln()).collect()
    } else {
        vec![0.0_f64; m_pen]
    };

    let init_eta_val = link.link(clamp_param(family, k_idx, init_theta_const));
    let mut coef = vec![0.0_f64; p];
    if spec.include_intercept {
        coef[0] = init_eta_val;
    } else {
        let rhs = vec![init_eta_val; n];
        if let Ok(qr) = ColPivQrSolver::factor_equilibrated(design.as_ref()) {
            coef = col_to_vec(qr.solve_ls(col_ref_from_slice(&rhs))?.as_ref());
        }
    }
    let eta = mat_vec_mul(design.as_ref(), &coef)?;
    let theta: Vec<f64> = eta
        .iter()
        .map(|&e| clamp_param(family, k_idx, link.inv_link(e)))
        .collect();

    Ok(ParamWorkspace {
        label: label.to_owned(),
        link,
        has_intercept: spec.include_intercept,
        n_param_external,
        design,
        param_names: names,
        smooth_blocks,
        smooth_offsets,
        penalty_blocks,
        u_plus,
        m0,
        m_pen,
        smoothing_method: spec.smoothing_method,
        rho,
        coef,
        eta,
        theta,
        h_inv: Mat::<f64>::identity(p, p),
        edf: p as f64,
    })
}

/// Build `GaussianSufficientStats` from weighted design `D`, weights `w`, and working response `z`.
fn build_weighted_gaussian_stats(
    design: MatRef<'_, f64>,
    w: &[f64],
    z: &[f64],
) -> SoResult<GaussianSufficientStats> {
    let n = design.nrows();
    let p = design.ncols();
    let mut xtwx = Mat::<f64>::zeros(p, p);
    let mut xtwz = vec![0.0_f64; p];
    let mut ztwz = 0.0_f64;
    let mut sum_log_w = 0.0_f64;

    for i in 0..n {
        let wi = w[i].max(1e-12);
        let zi = z[i];
        ztwz += wi * zi * zi;
        sum_log_w += wi.ln();
        for c in 0..p {
            let xic = design[(i, c)];
            let w_xic = wi * xic;
            xtwz[c] += w_xic * zi;
            for r in 0..=c {
                xtwx[(r, c)] += design[(i, r)] * w_xic;
            }
        }
    }
    for c in 0..p {
        for r in 0..c {
            xtwx[(c, r)] = xtwx[(r, c)];
        }
    }

    let (r_mat, f_vec) = match cholesky_with_jitter(xtwx.as_ref(), 0.0) {
        Ok(chol) => {
            let l = chol.lower_factor();
            let mut f = xtwz.clone();
            solve_lower_in_place(l, &mut f)?;
            (l.transpose().to_owned_mat(), f)
        }
        Err(_) => {
            let eig = SymEigSolver::factor_with_par(xtwx.as_ref(), Par::Seq)?;
            let vals = eig.eigenvalues();
            let vecs = eig.eigenvectors();
            let max_ev = vals.last().copied().unwrap_or(0.0);
            let floor = (p as f64) * 1e-12 * max_ev;
            let mut r = Mat::<f64>::zeros(p, p);
            let mut f = vec![0.0_f64; p];
            let vt_rhs = mat_vec_mul(vecs.transpose(), &xtwz)?;
            for k in 0..p {
                if vals[k] > floor {
                    let s = vals[k].sqrt();
                    f[k] = vt_rhs[k] / s;
                    for j in 0..p {
                        r[(k, j)] = s * vecs[(j, k)];
                    }
                }
            }
            (r, f)
        }
    };
    let f_sq: f64 = f_vec.iter().map(|&v| v * v).sum();
    let rho_perp_sq = (ztwz - f_sq).max(0.0);

    Ok(GaussianSufficientStats {
        n,
        p,
        xtx: xtwx,
        xty: xtwz,
        f_vec,
        r_mat,
        rho_perp_sq,
        sum_log_w0: sum_log_w,
    })
}

type ParamPwlsStep = (Vec<f64>, Vec<f64>, Mat<f64>, f64);

/// Solve one penalized WLS update for parameter `ws` given working weights `w` and working response `z`.
/// Returns `(coef_cand, rho_cand, h_inv, edf)`.
fn solve_param_pwls(ws: &ParamWorkspace, w: &[f64], z: &[f64]) -> SoResult<ParamPwlsStep> {
    let n = ws.design.nrows();
    let p = ws.design.ncols();

    if ws.m_pen == 0 {
        let mut sw_d = Mat::<f64>::zeros(n, p);
        let mut sw_z = vec![0.0_f64; n];
        for i in 0..n {
            let sw = w[i].max(1e-12).sqrt();
            sw_z[i] = sw * z[i];
            for j in 0..p {
                sw_d[(i, j)] = sw * ws.design[(i, j)];
            }
        }
        let qr = ColPivQrSolver::factor_equilibrated(sw_d.as_ref())?;
        let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&sw_z))?.as_ref());
        let mut h_inv = qr.xtx_pinv()?;
        symmetrize(&mut h_inv)?;
        let edf = qr.rank() as f64;
        return Ok((beta, Vec::new(), h_inv, edf));
    }

    let stats = build_weighted_gaussian_stats(ws.design.as_ref(), w, z)?;
    let (rho_new, eval) = optimize_gaussian_smoothing(
        &stats,
        &ws.penalty_blocks,
        ws.u_plus.as_ref(),
        ws.m0,
        ws.m_pen,
        ws.smoothing_method,
        Some(&ws.rho),
    )?;
    // edf = tr(H^{-1} D^T W D)
    let mut edf = 0.0_f64;
    for r in 0..p {
        for c in 0..p {
            edf += eval.h_inv[(r, c)] * stats.xtx[(c, r)];
        }
    }
    let edf_clamped = edf.clamp(1.0, p as f64);
    Ok((eval.beta, rho_new, eval.h_inv, edf_clamped))
}

/// Compute initial constant parameter guesses from sample moments of `y`.
fn initial_family_params(family: GamlssFamily, y: &[f64]) -> SoResult<Vec<f64>> {
    let n = y.len() as f64;
    let y_mean: f64 = y.iter().sum::<f64>() / n;
    let y_var: f64 = y.iter().map(|&v| (v - y_mean) * (v - y_mean)).sum::<f64>() / n.max(1.0);
    let y_sd = y_var.sqrt().max(1e-3);

    match family {
        GamlssFamily::Normal => Ok(vec![y_mean, y_sd.max(0.05)]),
        GamlssFamily::LogNormal => {
            let z: Vec<f64> = y.iter().map(|&v| v.ln()).collect();
            let zm = z.iter().sum::<f64>() / n;
            let zv = z.iter().map(|&v| (v - zm) * (v - zm)).sum::<f64>() / n.max(1.0);
            Ok(vec![zm, zv.sqrt().max(0.05)])
        }
        GamlssFamily::Gamma => {
            let mu0 = y_mean.max(1e-3);
            let s0 = (y_sd / mu0).clamp(0.05, 2.0);
            Ok(vec![mu0, s0])
        }
        GamlssFamily::Beta => {
            let mu0 = y_mean.clamp(0.05, 0.95);
            let denom = (mu0 * (1.0 - mu0)).sqrt().max(1e-3);
            let s0 = (y_sd / denom).clamp(0.05, 0.85);
            Ok(vec![mu0, s0])
        }
        GamlssFamily::NegBin2 => {
            let mu0 = y_mean.max(0.1);
            let s0 = ((y_var - mu0) / (mu0 * mu0)).clamp(0.05, 5.0);
            Ok(vec![mu0, s0])
        }
        GamlssFamily::StudentT => {
            let med = median(y)?;
            let centered: Vec<f64> = y.iter().map(|&v| v - med).collect();
            let mad = mad_zero_centered(&centered).unwrap_or(y_sd).max(0.05);
            Ok(vec![med, mad, 8.0])
        }
    }
}

// ============================================================================
// 4. GamlssModel Estimator (RS & CG Backfitting)
// ============================================================================

/// Generalized Additive Model for Location, Scale, and Shape estimator
/// (Rigby & Stasinopoulos 2005; R `gamlss` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct GamlssModel;

impl GamlssModel {
    /// Fit a GAMLSS model across all distributional parameters of `config.family`.
    ///
    /// `designs` must have length `config.family.n_params()` (`[mu, sigma]` for 2-parameter
    /// families or `[mu, sigma, nu]` for `StudentT`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on response domain violations, dimension mismatches, non-finite inputs,
    /// or solver failure.
    pub fn fit(
        y: &[f64],
        designs: &[GamlssParamDesign<'_>],
        config: &GamlssConfig,
    ) -> SoResult<GamlssFit> {
        let n = y.len();
        if n < 3 {
            return Err(SoError::InsufficientObservations {
                context: "GamlssModel::fit".to_owned(),
                required: 3,
                actual: n,
            });
        }
        validate_finite_slice("y", y)?;
        config.family.validate_response(y)?;
        config.validate(n)?;

        let k_fam = config.family.n_params();
        if designs.len() != k_fam {
            return Err(SoError::DimensionMismatch {
                context: format!("GamlssModel::fit designs for {:?}", config.family),
                expected: k_fam,
                actual: designs.len(),
            });
        }

        let prior_w: Vec<f64> = match config.weights {
            Some(ref w) => w.clone(),
            None => vec![1.0_f64; n],
        };

        let init_vals = initial_family_params(config.family, y)?;

        let default_spec = GamlssParamSpec::default();
        let mut params_ws: Vec<ParamWorkspace> = Vec::with_capacity(k_fam);
        for k in 0..k_fam {
            let spec = config.param_specs.get(k).unwrap_or(&default_spec);
            let ws = build_param_workspace(n, spec, &designs[k], init_vals[k], config.family, k)?;
            params_ws.push(ws);
        }

        let eval_pen_ll = |workspaces: &[ParamWorkspace]| -> SoResult<(f64, f64)> {
            let thetas: Vec<Vec<f64>> = workspaces.iter().map(|w| w.theta.clone()).collect();
            let ll = eval_total_loglik(config.family, y, &prior_w, &thetas);
            let mut pen = 0.0_f64;
            for ws in workspaces {
                pen += ws.penalty_quad(&ws.coef)?;
            }
            Ok((ll, ll - 0.5 * pen))
        };

        let (mut cur_ll, mut cur_pen_ll) = eval_pen_ll(&params_ws)?;
        let mut prev_gd = -2.0 * cur_ll;
        let mut converged = false;
        let mut outer_iters = 0usize;

        match config.algorithm {
            GamlssAlgorithm::Rs => {
                let mut w_work = vec![0.0_f64; n];
                let mut z_work = vec![0.0_f64; n];
                let mut th_i = [0.0_f64; 3];

                for outer in 0..config.max_outer_iter {
                    outer_iters = outer + 1;

                    for k in 0..k_fam {
                        let mut prev_inner_pen = cur_pen_ll;
                        for _inner in 0..config.max_inner_iter {
                            let link_k = params_ws[k].link;
                            for i in 0..n {
                                for m in 0..k_fam {
                                    th_i[m] = params_ws[m].theta[i];
                                }
                                let d = eval_obs_derivs(config.family, y[i], &th_i[..k_fam]);
                                let d_k = link_k.dmu_deta_with_mean(
                                    params_ws[k].eta[i],
                                    Some(params_ws[k].theta[i]),
                                );
                                let w_i = (prior_w[i] * d.f_diag[k] * d_k * d_k).max(1e-12);
                                let score_eta = prior_w[i] * d.u[k] * d_k;
                                w_work[i] = w_i;
                                z_work[i] = params_ws[k].eta[i] + score_eta / w_i;
                            }

                            let Ok((coef_cand, rho_cand, h_inv_cand, edf_cand)) =
                                solve_param_pwls(&params_ws[k], &w_work, &z_work)
                            else {
                                break;
                            };
                            let eta_cand = mat_vec_mul(params_ws[k].design.as_ref(), &coef_cand)?;

                            // Step-halving on parameter k enforcing non-decreasing penalized LL
                            let old_coef = params_ws[k].coef.clone();
                            let old_eta = params_ws[k].eta.clone();
                            let old_theta = params_ws[k].theta.clone();
                            let old_rho = params_ws[k].rho.clone();
                            params_ws[k].rho = rho_cand;

                            let mut step = 1.0_f64;
                            let mut accepted = false;
                            for _ in 0..14 {
                                for j in 0..old_coef.len() {
                                    params_ws[k].coef[j] =
                                        (1.0 - step) * old_coef[j] + step * coef_cand[j];
                                }
                                for i in 0..n {
                                    let ei = (1.0 - step) * old_eta[i] + step * eta_cand[i];
                                    params_ws[k].eta[i] = ei;
                                    params_ws[k].theta[i] =
                                        clamp_param(config.family, k, link_k.inv_link(ei));
                                }
                                let (ll_try, pen_try) = eval_pen_ll(&params_ws)?;
                                if ll_try.is_finite()
                                    && pen_try.is_finite()
                                    && pen_try >= cur_pen_ll - 1e-9 * cur_pen_ll.abs().max(1.0)
                                {
                                    cur_ll = ll_try;
                                    cur_pen_ll = pen_try;
                                    params_ws[k].h_inv = h_inv_cand;
                                    params_ws[k].edf = edf_cand;
                                    accepted = true;
                                    break;
                                }
                                step *= 0.5;
                            }
                            if !accepted {
                                params_ws[k].coef = old_coef;
                                params_ws[k].eta = old_eta;
                                params_ws[k].theta = old_theta;
                                params_ws[k].rho = old_rho;
                                break;
                            }
                            let inner_diff = (cur_pen_ll - prev_inner_pen).abs();
                            prev_inner_pen = cur_pen_ll;
                            if inner_diff <= 1e-8 * cur_pen_ll.abs().max(1.0) {
                                break;
                            }
                        }
                    }

                    let cur_gd = -2.0 * cur_ll;
                    let rel_gd = (cur_gd - prev_gd).abs() / cur_gd.abs().max(1.0);
                    prev_gd = cur_gd;
                    if rel_gd <= config.tol {
                        converged = true;
                        break;
                    }
                }
            }
            GamlssAlgorithm::Cg => {
                // Cole-Green (1992) backfitting with exact cross-derivative working variate
                let mut scores_eta = vec![vec![0.0_f64; n]; k_fam];
                let mut w_diag = vec![vec![0.0_f64; n]; k_fam];
                let mut w_cross = vec![vec![vec![0.0_f64; n]; k_fam]; k_fam];
                let mut z_work = vec![0.0_f64; n];
                let mut th_i = [0.0_f64; 3];
                let mut d_eta = [0.0_f64; 3];

                for outer in 0..config.max_outer_iter {
                    outer_iters = outer + 1;
                    let old_coefs: Vec<Vec<f64>> =
                        params_ws.iter().map(|w| w.coef.clone()).collect();
                    let old_etas: Vec<Vec<f64>> = params_ws.iter().map(|w| w.eta.clone()).collect();
                    let old_thetas: Vec<Vec<f64>> =
                        params_ws.iter().map(|w| w.theta.clone()).collect();
                    let old_rhos: Vec<Vec<f64>> = params_ws.iter().map(|w| w.rho.clone()).collect();

                    // Evaluate exact scores, diagonal weights, and cross-weights at eta^old
                    for i in 0..n {
                        for k in 0..k_fam {
                            th_i[k] = old_thetas[k][i];
                            d_eta[k] = params_ws[k]
                                .link
                                .dmu_deta_with_mean(old_etas[k][i], Some(old_thetas[k][i]));
                        }
                        let d = eval_obs_derivs(config.family, y[i], &th_i[..k_fam]);
                        for k in 0..k_fam {
                            scores_eta[k][i] = prior_w[i] * d.u[k] * d_eta[k];
                            w_diag[k][i] =
                                (prior_w[i] * d.f_diag[k] * d_eta[k] * d_eta[k]).max(1e-12);
                            for j in 0..k_fam {
                                if j != k {
                                    w_cross[k][j][i] =
                                        prior_w[i] * d.f_cross[k][j] * d_eta[k] * d_eta[j];
                                }
                            }
                        }
                    }

                    // Sweep k = 0..K-1 using current eta_j^cur for cross-derivative adjustment
                    let mut cur_etas = old_etas.clone();
                    let mut cand_coefs = old_coefs.clone();
                    let mut cand_rhos = old_rhos.clone();
                    let mut cand_hinvs: Vec<Mat<f64>> =
                        params_ws.iter().map(|w| w.h_inv.clone()).collect();
                    let mut cand_edfs: Vec<f64> = params_ws.iter().map(|w| w.edf).collect();

                    for k in 0..k_fam {
                        for i in 0..n {
                            let mut cross_adj = 0.0_f64;
                            for j in 0..k_fam {
                                if j != k {
                                    cross_adj +=
                                        w_cross[k][j][i] * (cur_etas[j][i] - old_etas[j][i]);
                                }
                            }
                            z_work[i] =
                                old_etas[k][i] + (scores_eta[k][i] - cross_adj) / w_diag[k][i];
                        }
                        if let Ok((c_k, r_k, h_k, e_k)) =
                            solve_param_pwls(&params_ws[k], &w_diag[k], &z_work)
                        {
                            cur_etas[k] = mat_vec_mul(params_ws[k].design.as_ref(), &c_k)?;
                            cand_coefs[k] = c_k;
                            cand_rhos[k] = r_k;
                            cand_hinvs[k] = h_k;
                            cand_edfs[k] = e_k;
                        }
                    }

                    // Outer step-halving across all K parameters jointly
                    for k in 0..k_fam {
                        params_ws[k].rho = cand_rhos[k].clone();
                    }
                    let mut step = 1.0_f64;
                    let mut accepted = false;
                    for _ in 0..14 {
                        for k in 0..k_fam {
                            let link_k = params_ws[k].link;
                            for j in 0..old_coefs[k].len() {
                                params_ws[k].coef[j] =
                                    (1.0 - step) * old_coefs[k][j] + step * cand_coefs[k][j];
                            }
                            for i in 0..n {
                                let ei = (1.0 - step) * old_etas[k][i] + step * cur_etas[k][i];
                                params_ws[k].eta[i] = ei;
                                params_ws[k].theta[i] =
                                    clamp_param(config.family, k, link_k.inv_link(ei));
                            }
                        }
                        let (ll_try, pen_try) = eval_pen_ll(&params_ws)?;
                        if ll_try.is_finite()
                            && pen_try.is_finite()
                            && pen_try >= cur_pen_ll - 1e-9 * cur_pen_ll.abs().max(1.0)
                        {
                            cur_ll = ll_try;
                            cur_pen_ll = pen_try;
                            for k in 0..k_fam {
                                params_ws[k].h_inv = cand_hinvs[k].clone();
                                params_ws[k].edf = cand_edfs[k];
                            }
                            accepted = true;
                            break;
                        }
                        step *= 0.5;
                    }
                    if !accepted {
                        for k in 0..k_fam {
                            params_ws[k].coef = old_coefs[k].clone();
                            params_ws[k].eta = old_etas[k].clone();
                            params_ws[k].theta = old_thetas[k].clone();
                            params_ws[k].rho = old_rhos[k].clone();
                        }
                        break;
                    }

                    let cur_gd = -2.0 * cur_ll;
                    let rel_gd = (cur_gd - prev_gd).abs() / cur_gd.abs().max(1.0);
                    prev_gd = cur_gd;
                    if rel_gd <= config.tol {
                        converged = true;
                        break;
                    }
                }
            }
        }

        // Finalize per-parameter Hessian inverses, EDFs, and Wald inference at converged fit
        let mut th_i = [0.0_f64; 3];
        let mut final_params = Vec::with_capacity(k_fam);
        let mut edf_total = 0.0_f64;

        for k in 0..k_fam {
            let p_k = params_ws[k].design.ncols();
            let link_k = params_ws[k].link;
            let mut w_k = vec![0.0_f64; n];
            for i in 0..n {
                for m in 0..k_fam {
                    th_i[m] = params_ws[m].theta[i];
                }
                let d = eval_obs_derivs(config.family, y[i], &th_i[..k_fam]);
                let d_k =
                    link_k.dmu_deta_with_mean(params_ws[k].eta[i], Some(params_ws[k].theta[i]));
                w_k[i] = (prior_w[i] * d.f_diag[k] * d_k * d_k).max(1e-12);
            }

            let mut xtwx = Mat::<f64>::zeros(p_k, p_k);
            for i in 0..n {
                let wi = w_k[i];
                for c in 0..p_k {
                    let wxc = wi * params_ws[k].design[(i, c)];
                    for r in 0..=c {
                        xtwx[(r, c)] += params_ws[k].design[(i, r)] * wxc;
                    }
                }
            }
            for c in 0..p_k {
                for r in 0..c {
                    xtwx[(c, r)] = xtwx[(r, c)];
                }
            }

            let lambdas: Vec<f64> = params_ws[k].rho.iter().map(|&r| r.exp()).collect();
            let mut s_lam = Mat::<f64>::zeros(p_k, p_k);
            if params_ws[k].m_pen > 0 {
                assemble_full_penalty(p_k, &params_ws[k].penalty_blocks, &lambdas, &mut s_lam);
            }
            let mut h_mat = Mat::from_fn(p_k, p_k, |r, c| xtwx[(r, c)] + s_lam[(r, c)]);
            symmetrize(&mut h_mat)?;
            let h_inv = match EquilibratedCholesky::factor_with_policy(
                h_mat.as_ref(),
                CholeskyJitterPolicy::Strict,
            ) {
                Ok(chol) => chol.inverse()?,
                Err(_) => {
                    let eig = SymEigSolver::factor_with_par(h_mat.as_ref(), Par::Seq)?;
                    eig.psd_pinv_with_rank(1e-12)?.0
                }
            };
            let mut edf_k = 0.0_f64;
            for r in 0..p_k {
                for c in 0..p_k {
                    edf_k += h_inv[(r, c)] * xtwx[(c, r)];
                }
            }
            let edf_k = edf_k.clamp(1.0, p_k as f64);
            edf_total += edf_k;

            let std_errors = std_errors_from_vcov(h_inv.as_ref());
            let (z_values, p_values, conf_int) =
                normal_inference(&params_ws[k].coef, &std_errors, config.alpha)?;

            final_params.push(GamlssParamFit {
                param_label: params_ws[k].label.clone(),
                link: params_ws[k].link,
                has_intercept: params_ws[k].has_intercept,
                n_param_external: params_ws[k].n_param_external,
                coefficients: params_ws[k].coef.clone(),
                std_errors,
                z_values,
                p_values,
                conf_int,
                vcov: h_inv,
                param_names: params_ws[k].param_names.clone(),
                lambdas,
                edf: edf_k,
                fitted_eta: params_ws[k].eta.clone(),
                fitted_theta: params_ws[k].theta.clone(),
                smooth_blocks: params_ws[k].smooth_blocks.clone(),
                smooth_offsets: params_ws[k].smooth_offsets.clone(),
            });
        }

        let global_deviance = -2.0 * cur_ll;
        let aic = global_deviance + 2.0 * edf_total;
        let bic = global_deviance + (n as f64).ln() * edf_total;

        Ok(GamlssFit {
            family: config.family,
            algorithm: config.algorithm,
            params: final_params,
            log_likelihood: cur_ll,
            global_deviance,
            edf_total,
            aic,
            bic,
            n_obs: n,
            iterations: outer_iters,
            converged,
        })
    }
}
