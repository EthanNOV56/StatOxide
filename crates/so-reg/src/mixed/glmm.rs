//! Generalized Linear Mixed Models (`GlmmModel`) with `glmmTMB` / `MixedModels.jl` parity:
//! - All 7 families (`Gaussian`, `Binomial`, `Poisson`, `NegBin2`, `NegBin1`, `Gamma`, `Beta`)
//! - Exact closed-form 1st, 2nd, and 3rd log-likelihood derivatives + cancellation-free `ziformula`
//!   zero-inflation & `dispformula` log-dispersion submodels
//! - Exact 1-solve whitened-mode Laplace & Adaptive Gauss–Hermite Quadrature (`AGHQ`) analytic
//!   gradients (zero `FiniteDiffObjective`!), parallelized via Rayon across single-grouping blocks
//!   and powered by `SparseCholesky` + Takahashi `SparseSelInv` for crossed/nested random effects
//! - All 7 [`RandomCovStructure`] variants, `rePCA`, and full AutoInfer 2.0 ergonomics.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, SQRT_2};
use std::sync::{Mutex, PoisonError};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    CoefficientRow, ConfInt, ConfigBuilder, FitDiagnostics, PostEstimable, Predictable, SoError,
    SoResult, SummaryTable, TabularFit, VcovKind, WeightKind, validate_finite_slice,
    validate_positive,
};
use so_infer::{
    Estimate, EstimateVec, HypothesisTarget, PredictScale, Rows, Sample, SingleIndexPredictor,
};
use so_linalg::{
    CholeskySolver, Mat, MatRef, Par, SparseCholesky, SparseCsc, SparseSelInv, SymEigSolver,
    SymbolicSparseCholesky, Workspace, col_ref_from_slice, get_global_parallelism, map_error,
    mat_mul, mat_mul_t, mat_to_row_major, mat_vec_mul, mat_vec_update, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs_b,
};
use so_special::{
    digamma, expit, gauss_hermite_nodes_weights, lgamma, logsumexp, polygamma, softplus, trigamma,
};

use crate::discrete::{Nb2DispCache, nb2_a_terms};
use crate::glm::{GlmConfig, GlmFamily, GlmLink, GlmModel};
use crate::mixed::cov::RandomCovStructure;
use crate::mixed::repca::{DEFAULT_REPCA_TOL, RePcaReport, compute_re_pca};
use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, invert_symmetric_matrix, normal_inference,
    resolve_col_names, serde_mat, serde_opt_mat, std_errors_from_vcov, symmetrize, validate_xy,
};

// ============================================================================
// 1. Public Enums, Configs, Builders, and Specifications
// ============================================================================

/// Supported conditional observation families for [`GlmmModel`] (`glmmTMB` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlmmFamily {
    /// Gaussian linear family ($\mu = \eta$, residual SD $\sigma = e^{\eta_d}$).
    Gaussian,
    /// Bernoulli / Binomial logistic GLMM ($\mu = \operatorname{expit}(\eta)$).
    #[default]
    Binomial,
    /// Poisson log-link GLMM ($\mu = e^\eta$).
    Poisson,
    /// Quadratic Negative Binomial (`nbinom2`, $\operatorname{Var}(Y) = \mu + \mu^2 / r$, $r = e^{\eta_d}$).
    NegBin2,
    /// Linear Negative Binomial (`nbinom1`, $\operatorname{Var}(Y) = \mu (1 + \varphi)$, $\varphi = e^{\eta_d}$).
    NegBin1,
    /// Gamma log-link GLMM ($\mu = e^\eta$, shape $k = e^{-2 \eta_d}$ matching `glmmTMB`).
    Gamma,
    /// Beta logit-link GLMM ($\mu = \operatorname{expit}(\eta) \in (0, 1)$, precision $\phi = e^{\eta_d}$).
    Beta,
}

impl GlmmFamily {
    /// Default canonical/glmmTMB link function for this family.
    #[must_use]
    pub const fn default_link(self) -> GlmLink {
        match self {
            Self::Gaussian => GlmLink::Identity,
            Self::Binomial | Self::Beta => GlmLink::Logit,
            Self::Poisson | Self::NegBin2 | Self::NegBin1 | Self::Gamma => GlmLink::Log,
        }
    }

    /// Whether this family includes an estimated log-dispersion parameter $\eta_d$.
    #[must_use]
    pub const fn has_dispersion(self) -> bool {
        matches!(
            self,
            Self::Gaussian | Self::NegBin2 | Self::NegBin1 | Self::Gamma | Self::Beta
        )
    }

    /// Validate that every response value `y[i]` lies in the valid support of `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on out-of-support observations.
    pub fn validate_response(self, y: &[f64]) -> SoResult<()> {
        for (i, &yi) in y.iter().enumerate() {
            match self {
                Self::Gaussian => {}
                Self::Binomial => {
                    if !(0.0..=1.0).contains(&yi) {
                        return Err(SoError::InvalidInput(format!(
                            "GlmmFamily::Binomial response must lie in [0, 1], got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::Poisson | Self::NegBin2 | Self::NegBin1 => {
                    if yi < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GlmmFamily::{self:?} count response must be >= 0, got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::Gamma => {
                    if yi <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GlmmFamily::Gamma response must be strictly positive, got y[{i}] = {yi}"
                        )));
                    }
                }
                Self::Beta => {
                    if yi <= 0.0 || yi >= 1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "GlmmFamily::Beta response must lie strictly in (0, 1), got y[{i}] = {yi}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Marginal likelihood numerical integration method for [`GlmmModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum GlmmApprox {
    /// Whitened Laplace approximation (supports arbitrary $q \ge 1$ and crossed/nested REs).
    #[default]
    Laplace,
    /// Adaptive Gauss–Hermite Quadrature with `n_agq >= 1` nodes (single-grouping $q = 1$).
    Aghq {
        /// Number of Gauss–Hermite quadrature nodes (`1` reduces identically to `Laplace`).
        n_agq: usize,
    },
}

impl GlmmApprox {
    /// Validate approximation parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_agq == 0`.
    pub fn validate(self) -> SoResult<()> {
        if let Self::Aghq { n_agq } = self
            && n_agq == 0
        {
            return Err(SoError::InvalidInput(
                "GlmmApprox::Aghq requires n_agq >= 1".to_owned(),
            ));
        }
        Ok(())
    }

    /// Equivalent `n_agq` integer (`1` for `Laplace`).
    #[must_use]
    pub const fn n_agq(self) -> usize {
        match self {
            Self::Laplace => 1,
            Self::Aghq { n_agq } => n_agq,
        }
    }
}

/// Configuration for legacy [`GlmmModel::fit`] (100% 0.8.1 backwards-compatible).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlmmConfig {
    /// Outer optimization configuration for marginal log-likelihood maximization.
    pub optim: OptimConfig,
    /// Significance level for fixed-effect confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for GlmmConfig {
    fn default() -> Self {
        Self {
            optim: OptimConfig {
                max_iter: 200,
                grad_tol: 1e-6,
                f_tol: 1e-11,
                x_tol: 1e-11,
            },
            alpha: 0.05,
        }
    }
}

impl GlmmConfig {
    /// Create a fluent [`GlmmConfigBuilder`] starting from defaults.
    #[must_use]
    pub fn builder() -> GlmmConfigBuilder {
        GlmmConfigBuilder::default()
    }

    /// Validate all fields of this [`GlmmConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid optimizer tolerances or `alpha`.
    pub fn validate(&self) -> SoResult<()> {
        self.optim.validate()?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "GlmmConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`GlmmConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GlmmConfigBuilder {
    config: GlmmConfig,
}

impl GlmmConfigBuilder {
    /// Set outer optimization stopping criteria.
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

impl ConfigBuilder for GlmmConfigBuilder {
    type Config = GlmmConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Borrowed specification of one grouping random-effect term in [`GlmmModel::fit_spec`].
#[derive(Debug, Clone, Copy)]
pub struct GlmmRandomTerm<'a> {
    /// Random-effect design matrix $Z_r \in \mathbb{R}^{n \times q_r}$.
    pub z: MatRef<'a, f64>,
    /// Group identifiers of length $n$ for this grouping factor.
    pub groups: &'a [usize],
    /// Covariance structure for this grouping factor.
    pub cov_structure: RandomCovStructure,
    /// Optional strictly increasing time coordinates $t_0 < \dots < t_{q_r - 1}$ for `OrnsteinUhlenbeck`.
    pub time_coords: Option<&'a [f64]>,
}

/// Full `glmmTMB`-grade specification for [`GlmmModel::fit_spec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlmmSpec {
    /// Conditional observation family.
    pub family: GlmmFamily,
    /// Marginal likelihood approximation (`Laplace` or `Aghq { n_agq }`).
    pub approx: GlmmApprox,
    /// Base optimization & CI configuration.
    pub config: GlmmConfig,
    /// Optional fixed-effect column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for GlmmSpec {
    fn default() -> Self {
        Self {
            family: GlmmFamily::Binomial,
            approx: GlmmApprox::Laplace,
            config: GlmmConfig::default(),
            col_names: None,
        }
    }
}

impl GlmmSpec {
    /// Create a fluent [`GlmmSpecBuilder`].
    #[must_use]
    pub fn builder() -> GlmmSpecBuilder {
        GlmmSpecBuilder::default()
    }

    /// Validate all fields of this [`GlmmSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid approximation or optimization settings.
    pub fn validate(&self) -> SoResult<()> {
        self.approx.validate()?;
        self.config.validate()?;
        Ok(())
    }
}

/// Fluent builder for [`GlmmSpec`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GlmmSpecBuilder {
    spec: GlmmSpec,
}

impl GlmmSpecBuilder {
    /// Select conditional family.
    #[must_use]
    pub const fn with_family(mut self, family: GlmmFamily) -> Self {
        self.spec.family = family;
        self
    }

    /// Select marginal integration method (`Laplace` or `Aghq { n_agq }`).
    #[must_use]
    pub const fn with_approx(mut self, approx: GlmmApprox) -> Self {
        self.spec.approx = approx;
        self
    }

    /// Set optimizer configuration.
    #[must_use]
    pub const fn with_optim(mut self, optim: OptimConfig) -> Self {
        self.spec.config.optim = optim;
        self
    }

    /// Set confidence-interval significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.spec.config.alpha = alpha;
        self
    }

    /// Set fixed-effect predictor column names.
    #[must_use]
    pub fn with_col_names(mut self, names: Vec<String>) -> Self {
        self.spec.col_names = Some(names);
        self
    }
}

impl ConfigBuilder for GlmmSpecBuilder {
    type Config = GlmmSpec;

    fn build(self) -> SoResult<Self::Config> {
        self.spec.validate()?;
        Ok(self.spec)
    }
}

// ============================================================================
// 2. GlmmFit (100% 0.8.1 Backwards-Compatible + Full glmmTMB & AutoInfer 2.0)
// ============================================================================

/// Fitted Generalized Linear Mixed Model (Laplace or Adaptive Gauss–Hermite Quadrature).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlmmFit {
    /// Active conditional family.
    pub family: GlmmFamily,
    /// Number of Gauss–Hermite quadrature nodes (`1` = Laplace, `>= 3` = AGQ).
    pub n_agq: usize,
    /// Estimated fixed-effect coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub beta: Vec<f64>,
    /// Estimated leading random-effect standard deviation $\hat{\tau} = \sqrt{\hat{\Sigma}_{0,0}}$.
    pub tau: f64,
    /// Estimated leading random-effect variance $\hat{\tau}^2 = \hat{\Sigma}_{0,0}$.
    pub tau2: f64,
    /// Conditional modes (BLUPs) $\hat{b}_{g, 0}$ for the leading random effect of term 0.
    pub blups: Vec<f64>,
    /// Sorted unique group identifiers aligned with `blups` (term 0).
    pub group_ids: Vec<usize>,
    /// Observed Hessian covariance for all outer parameters $(\hat{\beta}, \hat{\theta}, \hat{\gamma}_{\text{zi}}, \hat{\delta}_{\text{disp}})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Asymptotic standard errors for $\hat{\beta}$.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\hat{\beta}$.
    pub conf_int: Vec<ConfInt>,
    /// Maximized marginal log-likelihood.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of groups in term 0 (or total groups across all terms for multi-term models).
    pub n_groups: usize,
    /// Whether marginal likelihood optimization converged.
    pub converged: bool,
    /// Outer optimizer iterations.
    pub iterations: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
    // ---- Wave B1 glmmTMB / MixedModels.jl / AutoInfer 2.0 extensions ----
    /// Marginal integration method used.
    pub approx: GlmmApprox,
    /// Link function used for the conditional mean submodel.
    pub link: GlmLink,
    /// Random-effects covariance structure for term 0.
    pub cov_structure: RandomCovStructure,
    /// Estimated random-effects covariance matrix $\hat{\Sigma}_0 = \Lambda_0 \Lambda_0^\top$ for term 0.
    #[serde(with = "serde_mat")]
    pub random_cov: Mat<f64>,
    /// Estimated covariance Cholesky/loading factor $\Lambda_0 \in \mathbb{R}^{q_0 \times d_0}$ for term 0.
    #[serde(with = "serde_mat")]
    pub random_cov_factor: Mat<f64>,
    /// All estimated covariance matrices $\{\hat{\Sigma}_r\}_{r=0}^{R-1}$ across grouping terms.
    pub term_random_covs: Vec<Vec<f64>>,
    /// Unconstrained covariance parameter vector $\hat{\theta}$ across all random terms.
    pub theta: Vec<f64>,
    /// Conditional modes (BLUPs) matrix $\hat{B}_0 \in \mathbb{R}^{G_0 \times q_0}$ for term 0.
    #[serde(with = "serde_mat")]
    pub blups_mat: Mat<f64>,
    /// Estimated zero-inflation logit coefficients $\hat{\gamma}_{\text{zi}}$ (`None` if no `ziformula`).
    pub zi_beta: Option<Vec<f64>>,
    /// Estimated log-dispersion coefficients $\hat{\delta}_{\text{disp}}$ (`None` for unit-dispersion families).
    pub disp_beta: Option<Vec<f64>>,
    /// Marginal fixed-effect fitted means $g^{-1}(X \hat{\beta} + o)$.
    pub fitted_fixed: Vec<f64>,
    /// Conditional fitted means $g^{-1}(X \hat{\beta} + Z \hat{b} + o)$ (scaled by $(1 - \hat{\pi}_i)$ if ZI).
    pub fitted_conditional: Vec<f64>,
    /// Optional $n \times p$ unit-level score influence contributions for [`Self::to_estimate_vec`].
    #[serde(with = "serde_opt_mat")]
    pub(crate) unit_influence: Option<Mat<f64>>,
}

impl GlmmFit {
    /// Compute random-effects PCA (`rePCA`) singularity diagnostics on term 0's covariance factor
    /// using the default `lme4::isSingular` threshold (`1e-4`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`compute_re_pca`].
    pub fn re_pca(&self) -> SoResult<RePcaReport> {
        self.re_pca_with_tol(DEFAULT_REPCA_TOL)
    }

    /// Compute random-effects PCA (`rePCA`) singularity diagnostics with a custom threshold `tol`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`compute_re_pca`].
    pub fn re_pca_with_tol(&self, tol: f64) -> SoResult<RePcaReport> {
        compute_re_pca(self.random_cov_factor.as_ref(), tol)
    }

    /// Predict marginal fixed-effect response $g^{-1}(X_{\text{new}} \hat{\beta} + o_{\text{new}})$
    /// (`response_scale = true`) or linear predictor (`response_scale = false`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_fixed(
        &self,
        x_new: MatRef<'_, f64>,
        offset_new: Option<&[f64]>,
        response_scale: bool,
    ) -> SoResult<Vec<f64>> {
        if x_new.ncols() != self.beta.len() {
            return Err(SoError::DimensionMismatch {
                context: "GlmmFit::predict_fixed x_new cols".to_owned(),
                expected: self.beta.len(),
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let n = x_new.nrows();
        let mut eta = match offset_new {
            Some(o) => {
                if o.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "GlmmFit::predict_fixed offset_new".to_owned(),
                        expected: n,
                        actual: o.len(),
                    });
                }
                validate_finite_slice("offset_new", o)?;
                o.to_vec()
            }
            None => vec![0.0_f64; n],
        };
        mat_vec_update(1.0, &mut eta, 1.0, x_new, &self.beta)?;
        if response_scale {
            Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect())
        } else {
            Ok(eta)
        }
    }

    /// Predict conditional response $g^{-1}(X_{\text{new}} \hat{\beta} + Z_{\text{new}} \hat{b}_g + o_{\text{new}})$
    /// (with unseen groups defaulting to $\hat{b} = 0$, and optionally multiplying by $(1 - \hat{\pi}_i)$
    /// when `zi_x_new` is supplied on a zero-inflated model).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_conditional(
        &self,
        x_new: MatRef<'_, f64>,
        z_new: MatRef<'_, f64>,
        groups_new: &[usize],
        offset_new: Option<&[f64]>,
        zi_x_new: Option<MatRef<'_, f64>>,
        response_scale: bool,
    ) -> SoResult<Vec<f64>> {
        let mut eta = self.predict_fixed(x_new, offset_new, false)?;
        let n = x_new.nrows();
        let q = self.random_cov.nrows();
        if z_new.nrows() != n || z_new.ncols() != q {
            return Err(SoError::DimensionMismatch {
                context: "GlmmFit::predict_conditional z_new".to_owned(),
                expected: n * q,
                actual: z_new.nrows() * z_new.ncols(),
            });
        }
        validate_finite_mat("z_new", z_new)?;
        if groups_new.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GlmmFit::predict_conditional groups_new".to_owned(),
                expected: n,
                actual: groups_new.len(),
            });
        }
        for (i, &gid) in groups_new.iter().enumerate() {
            if let Ok(g_idx) = self.group_ids.binary_search(&gid) {
                let mut zb = 0.0_f64;
                for k in 0..q {
                    zb += z_new[(i, k)] * self.blups_mat[(g_idx, k)];
                }
                eta[i] += zb;
            }
        }
        if !response_scale {
            return Ok(eta);
        }
        let mut mu: Vec<f64> = eta.into_iter().map(|e| self.link.inv_link(e)).collect();
        if let (Some(zi_b), Some(zx)) = (&self.zi_beta, zi_x_new) {
            if zx.nrows() != n || zx.ncols() != zi_b.len() {
                return Err(SoError::DimensionMismatch {
                    context: "GlmmFit::predict_conditional zi_x_new".to_owned(),
                    expected: n * zi_b.len(),
                    actual: zx.nrows() * zx.ncols(),
                });
            }
            validate_finite_mat("zi_x_new", zx)?;
            let eta_z = mat_vec_mul(zx, zi_b)?;
            for (m, &ez) in mu.iter_mut().zip(eta_z.iter()) {
                *m *= expit(-ez);
            }
        }
        Ok(mu)
    }

    /// Convert fixed-effect estimates into a composable [`EstimateVec`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if sample length mismatches `self.n_obs`.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.to_estimate_vec_rows(&sample.rows())
    }

    /// Convert fixed-effect estimates into a composable [`EstimateVec`] aligned to explicit [`Rows`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if row count mismatches `self.n_obs` or influence scores are absent.
    pub fn to_estimate_vec_rows(&self, rows: &Rows) -> SoResult<EstimateVec> {
        let infl = self.unit_influence.as_ref().ok_or_else(|| {
            SoError::InvalidInput(
                "GlmmFit::to_estimate_vec missing unit influence scores".to_owned(),
            )
        })?;
        if rows.len() != infl.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "GlmmFit::to_estimate_vec rows".to_owned(),
                expected: infl.nrows(),
                actual: rows.len(),
            });
        }
        let p = self.beta.len();
        let n = infl.nrows();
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
                self.col_names[j].clone(),
            )?);
        }
        EstimateVec::new(ests)?.with_names(self.col_names.clone())
    }

    /// Format GLMM estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let quad_label = match self.approx {
            GlmmApprox::Laplace => "Laplace".to_owned(),
            GlmmApprox::Aghq { n_agq: 1 } => "Laplace (n_agq=1)".to_owned(),
            GlmmApprox::Aghq { n_agq } => format!("Adaptive Gauss-Hermite (n_agq={n_agq})"),
        };
        let mut metadata = vec![
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Link".to_owned(), format!("{:?}", self.link)),
            ("Quadrature".to_owned(), quad_label),
            (
                "Cov Structure".to_owned(),
                format!("{:?}", self.cov_structure),
            ),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Groups".to_owned(), format!("{}", self.n_groups)),
            ("Random Effect SD[0]".to_owned(), format!("{:.4}", self.tau)),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
        ];
        if let Some(ref zi) = self.zi_beta {
            metadata.push(("Zero-Inflation Params".to_owned(), format!("{}", zi.len())));
        }
        if let Some(ref disp) = self.disp_beta {
            metadata.push(("Dispersion Params".to_owned(), format!("{}", disp.len())));
        }
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.beta,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Generalized Linear Mixed Model (GLMM) Results",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

impl Predictable<MatRef<'_, f64>> for GlmmFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        self.predict_fixed(*input, None, true)
    }
}

impl TabularFit for GlmmFit {
    fn model_label(&self) -> String {
        format!("GLMM ({:?}, {:?})", self.family, self.cov_structure)
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let p = self.beta.len();
        let mut rows = Vec::with_capacity(p);
        for i in 0..p {
            rows.push(CoefficientRow {
                name: self.col_names[i].clone(),
                estimate: self.beta[i],
                std_error: self.std_errors[i],
                statistic: self.z_values[i],
                p_value: self.p_values[i],
                conf_int: self.conf_int[i],
            });
        }
        rows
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

impl PostEstimable for GlmmFit {
    fn param_names(&self) -> &[String] {
        &self.col_names
    }

    fn param_values(&self) -> &[f64] {
        &self.beta
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        let p = self.beta.len();
        let sub = self
            .vcov
            .as_ref()
            .submatrix(0, 0, p, p)
            .map_err(map_error)?;
        Ok(mat_to_row_major(sub))
    }
}

impl HypothesisTarget for GlmmFit {
    fn param_names(&self) -> &[String] {
        &self.col_names
    }

    fn params(&self) -> &[f64] {
        &self.beta
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        let p = self.beta.len();
        self.vcov.as_ref().submatrix(0, 0, p, p).map_err(map_error)
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }
}

impl SingleIndexPredictor for GlmmFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Link => Ok(eta),
            PredictScale::Response => self.link.inv_link_hyperdual(eta),
        }
    }
}

// ============================================================================
// 3. Exact Closed-Form 1st, 2nd, and 3rd Derivatives across ALL 7 Families + ZI
// ============================================================================

/// Exact observation-level negative log-likelihood $\ell_i = -\ln p(y_i \mid \eta_i, \eta_{z,i}, \eta_{d,i})$
/// and its 1st, 2nd, 3rd, and mixed derivatives (`#131 §4.3`, `#133 #1`).
#[derive(Debug, Clone, Copy, Default)]
struct ObsLikDerivs {
    nll: f64,
    g: f64,
    w: f64,
    t: f64,
    g_d: f64,
    w_ed: f64,
    t_eed: f64,
    g_z: f64,
    w_ez: f64,
    t_eez: f64,
}

/// Cancellation-free evaluation of $\ln(1 + u) - \frac{u}{1 + u}$ for $u \ge 0$.
#[inline]
fn ln1p_minus_u_over_1pu(u: f64) -> f64 {
    if u < 1e-4 {
        let u2 = u * u;
        u2 * (0.5 - u * ((2.0 / 3.0) - u * (0.75 - u * (0.8 - u * (5.0 / 6.0)))))
    } else {
        u.ln_1p() - u / (1.0 + u)
    }
}

/// Evaluate base (non-ZI) negative log-likelihood and exact derivatives for all 7 families.
#[inline]
fn eval_base_obs_derivs(
    family: GlmmFamily,
    y: f64,
    trial: f64,
    eta_raw: f64,
    eta_d_raw: f64,
    need_third: bool,
    need_disp: bool,
) -> ObsLikDerivs {
    match family {
        GlmmFamily::Gaussian => {
            let eta_d = eta_d_raw.clamp(-14.0, 14.0);
            let tau = (-2.0 * eta_d).exp();
            let diff = eta_raw - y;
            let diff2 = diff * diff;
            ObsLikDerivs {
                nll: HALF_LN_2PI + eta_d + 0.5 * tau * diff2,
                g: tau * diff,
                w: tau,
                t: 0.0,
                g_d: if need_disp { 1.0 - tau * diff2 } else { 0.0 },
                w_ed: if need_disp { -2.0 * tau * diff } else { 0.0 },
                t_eed: if need_disp && need_third {
                    -2.0 * tau
                } else {
                    0.0
                },
                ..ObsLikDerivs::default()
            }
        }
        GlmmFamily::Binomial => {
            let eta = eta_raw.clamp(-35.0, 35.0);
            let p = expit(eta);
            let q = expit(-eta);
            let m = trial;
            let comb = if (m - 1.0).abs() <= 1e-12 && (y == 0.0 || y == 1.0) {
                0.0
            } else {
                let ym = m * y;
                lgamma(m + 1.0) - lgamma(ym + 1.0) - lgamma(m - ym + 1.0)
            };
            let nll = -comb + m * (-y * eta + softplus(eta));
            let pq = p * q;
            ObsLikDerivs {
                nll,
                g: m * (p - y),
                w: m * pq,
                t: if need_third {
                    m * pq * (1.0 - 2.0 * p)
                } else {
                    0.0
                },
                ..ObsLikDerivs::default()
            }
        }
        GlmmFamily::Poisson => {
            let eta = eta_raw.clamp(-30.0, 30.0);
            let mu = eta.exp();
            let nll = mu - y * eta + lgamma(y + 1.0);
            ObsLikDerivs {
                nll,
                g: mu - y,
                w: mu,
                t: if need_third { mu } else { 0.0 },
                ..ObsLikDerivs::default()
            }
        }
        GlmmFamily::NegBin2 => {
            let eta = eta_raw.clamp(-30.0, 30.0);
            let eta_d = eta_d_raw.clamp(-14.0, 14.0);
            let mu = eta.exp();
            let r = eta_d.exp();
            let alpha = (-eta_d).exp();
            let u = alpha * mu;
            let c = 1.0 / (1.0 + u);
            let c2 = c * c;
            let c3 = c2 * c;

            // Reuse crate::discrete::nb2_a_terms for cancellation-free A(y, alpha) and dA/d(ln alpha).
            let cache = Nb2DispCache::new(alpha, need_disp, false);
            let (a_val, da_dlog_alpha, _) = nb2_a_terms(y, &cache, need_disp, false);

            let nll = -a_val + lgamma(y + 1.0) - y * eta + (y + r) * u.ln_1p();
            let g = (mu - y) * c;
            let one_p_ay = 1.0 + alpha * y;
            let w = mu * one_p_ay * c2;
            let t = if need_third {
                mu * one_p_ay * (1.0 - u) * c3
            } else {
                0.0
            };

            // Catch #133 #1: exact g_d = r[psi(r) - psi(y+r) + ln(1+u)] + (y - mu) * c
            // Equivalently cancellation-free: da_dlog_alpha + r*(ln(1+u) - u/(1+u)) - y*u*c.
            let g_d = if need_disp {
                da_dlog_alpha + r * ln1p_minus_u_over_1pu(u) - y * u * c
            } else {
                0.0
            };
            let w_ed = if need_disp { (mu - y) * u * c2 } else { 0.0 };
            let t_eed = if need_disp && need_third {
                mu * c3 * (2.0 * u - alpha * y * (1.0 - u))
            } else {
                0.0
            };
            ObsLikDerivs {
                nll,
                g,
                w,
                t,
                g_d,
                w_ed,
                t_eed,
                ..ObsLikDerivs::default()
            }
        }
        GlmmFamily::NegBin1 => {
            let eta = eta_raw.clamp(-25.0, 25.0);
            let eta_d = eta_d_raw.clamp(-12.0, 12.0);
            let phi = eta_d.exp();
            let r = (eta - eta_d).clamp(-25.0, 25.0).exp();
            let kappa = phi.ln_1p();
            let s = phi / (1.0 + phi);
            let one_m_s = 1.0 / (1.0 + phi);

            let (dpsi0, dpsi1, dpsi2, lg_diff) = if y.fract() == 0.0 && y <= 32.0 && r > 1e4 {
                let yi = y as usize;
                let mut lg_d = 0.0_f64;
                let mut p0 = 0.0_f64;
                let mut p1 = 0.0_f64;
                let mut p2 = 0.0_f64;
                for j in 0..yi {
                    let rj = r + (j as f64);
                    let inv = 1.0 / rj;
                    let inv2 = inv * inv;
                    lg_d += rj.ln();
                    p0 += inv;
                    p1 -= inv2;
                    if need_third {
                        p2 += 2.0 * inv2 * inv;
                    }
                }
                (p0, p1, p2, lg_d)
            } else {
                let yr = y + r;
                let lg_d = lgamma(yr) - lgamma(r);
                let p0 = digamma(yr) - digamma(r);
                let p1 = trigamma(yr) - trigamma(r);
                let p2 = if need_third {
                    polygamma(2, yr) - polygamma(2, r)
                } else {
                    0.0
                };
                (p0, p1, p2, lg_d)
            };

            let nll =
                -lg_diff + lgamma(y + 1.0) + r * kappa - if y > 0.0 { y * s.ln() } else { 0.0 };
            let r2 = r * r;
            let g = r * (kappa - dpsi0);
            let w = g - r2 * dpsi1;
            let t = if need_third {
                g - 3.0 * r2 * dpsi1 - r2 * r * dpsi2
            } else {
                0.0
            };
            let rs = r * s;
            let g_d = if need_disp {
                -g + rs - y * one_m_s
            } else {
                0.0
            };
            let w_ed = if need_disp { -w + rs } else { 0.0 };
            let t_eed = if need_disp && need_third {
                -t + rs
            } else {
                0.0
            };
            ObsLikDerivs {
                nll,
                g,
                w,
                t,
                g_d,
                w_ed,
                t_eed,
                ..ObsLikDerivs::default()
            }
        }
        GlmmFamily::Gamma => {
            let eta = eta_raw.clamp(-30.0, 30.0);
            let eta_d = eta_d_raw.clamp(-10.0, 10.0);
            let k = (-2.0 * eta_d).exp();
            let q = y * (-eta).exp();
            let ln_y = y.ln();
            let nll = lgamma(k) - k * k.ln() + k * eta + (1.0 - k) * ln_y + k * q;
            let g = k * (1.0 - q);
            let w = k * q;
            let t = if need_third { -k * q } else { 0.0 };
            let g_d = if need_disp {
                -2.0 * k * (digamma(k) - k.ln() - 1.0 + eta - ln_y + q)
            } else {
                0.0
            };
            let w_ed = if need_disp { -2.0 * g } else { 0.0 };
            let t_eed = if need_disp && need_third {
                -2.0 * w
            } else {
                0.0
            };
            ObsLikDerivs {
                nll,
                g,
                w,
                t,
                g_d,
                w_ed,
                t_eed,
                ..ObsLikDerivs::default()
            }
        }
        GlmmFamily::Beta => {
            let eta = eta_raw.clamp(-20.0, 20.0);
            let eta_d = eta_d_raw.clamp(-10.0, 10.0);
            let mu = expit(eta).clamp(1e-12, 1.0 - 1e-12);
            let one_m_mu = 1.0 - mu;
            let phi = eta_d.exp();
            let a = (mu * phi).max(1e-12);
            let b = (one_m_mu * phi).max(1e-12);
            let ln_y = y.ln();
            let ln_1my = (1.0 - y).ln();
            let y_star = ln_y - ln_1my;

            let nll = -lgamma(phi) + lgamma(a) + lgamma(b) - (a - 1.0) * ln_y - (b - 1.0) * ln_1my;
            let psi_a = digamma(a);
            let psi_b = digamma(b);
            let psi1_a = trigamma(a);
            let psi1_b = trigamma(b);

            let l_mu = phi * (psi_a - psi_b - y_star);
            let phi2 = phi * phi;
            let l_mumu = phi2 * (psi1_a + psi1_b);
            let mu1 = mu * one_m_mu;
            let mu2 = mu1 * (1.0 - 2.0 * mu);
            let mu3 = mu1 * (1.0 - 6.0 * mu1);

            let g = l_mu * mu1;
            let w = l_mumu * mu1 * mu1 + l_mu * mu2;
            let (psi2_a, psi2_b) = if need_third {
                (polygamma(2, a), polygamma(2, b))
            } else {
                (0.0, 0.0)
            };
            let phi3 = phi2 * phi;
            let t = if need_third {
                let l_mumumu = phi3 * (psi2_a - psi2_b);
                l_mumumu * mu1 * mu1 * mu1 + 3.0 * l_mumu * mu1 * mu2 + l_mu * mu3
            } else {
                0.0
            };

            let (g_d, w_ed, t_eed) = if need_disp {
                let gd =
                    phi * (-digamma(phi) + mu * psi_a + one_m_mu * psi_b - mu * y_star - ln_1my);
                let l_mu_d = l_mu + phi2 * (mu * psi1_a - one_m_mu * psi1_b);
                let wed = l_mu_d * mu1;
                let teed = if need_third {
                    let l_mumu_d = 2.0 * l_mumu + phi3 * (mu * psi2_a + one_m_mu * psi2_b);
                    l_mumu_d * mu1 * mu1 + l_mu_d * mu2
                } else {
                    0.0
                };
                (gd, wed, teed)
            } else {
                (0.0, 0.0, 0.0)
            };

            ObsLikDerivs {
                nll,
                g,
                w,
                t,
                g_d,
                w_ed,
                t_eed,
                ..ObsLikDerivs::default()
            }
        }
    }
}

/// Evaluate exact observation NLL & derivatives with optional cancellation-free zero-inflation
/// (`ziformula`, `#131 §4.3` #8).
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "observation likelihood derivative evaluation"
)]
fn eval_obs_derivs(
    family: GlmmFamily,
    y: f64,
    trial: f64,
    eta: f64,
    eta_d: f64,
    eta_z_opt: Option<f64>,
    need_third: bool,
    need_disp: bool,
) -> ObsLikDerivs {
    let base = eval_base_obs_derivs(family, y, trial, eta, eta_d, need_third, need_disp);
    let Some(ez_raw) = eta_z_opt else {
        return base;
    };
    let ez = ez_raw.clamp(-30.0, 30.0);
    if y > 0.0 {
        ObsLikDerivs {
            nll: softplus(ez) + base.nll,
            g: base.g,
            w: base.w,
            t: base.t,
            g_d: base.g_d,
            w_ed: base.w_ed,
            t_eed: base.t_eed,
            g_z: expit(ez),
            w_ez: 0.0,
            t_eez: 0.0,
        }
    } else {
        // Exact cancellation-free log-space identity at y == 0:
        // nll = softplus(-ez) - softplus(s), where s = -ez - l_0.
        let s = -ez - base.nll;
        let omega = expit(s);
        let omega1 = omega * expit(-s);
        let omega2 = omega1 * (1.0 - 2.0 * omega);

        let nll = softplus(-ez) - softplus(s);
        let g = omega * base.g;
        let g0_sq = base.g * base.g;
        let w = omega * base.w - omega1 * g0_sq;
        let t = if need_third {
            omega * base.t - 3.0 * omega1 * base.g * base.w + omega2 * g0_sq * base.g
        } else {
            0.0
        };
        let g_z = omega - expit(-ez);
        let w_ez = -omega1 * base.g;
        let t_eez = if need_third {
            -omega1 * base.w + omega2 * g0_sq
        } else {
            0.0
        };
        let (g_d, w_ed, t_eed) = if need_disp {
            let gd = omega * base.g_d;
            let wed = omega * base.w_ed - omega1 * base.g * base.g_d;
            let teed = if need_third {
                omega * base.t_eed - omega1 * (2.0 * base.g * base.w_ed + base.w * base.g_d)
                    + omega2 * g0_sq * base.g_d
            } else {
                0.0
            };
            (gd, wed, teed)
        } else {
            (0.0, 0.0, 0.0)
        };
        ObsLikDerivs {
            nll,
            g,
            w,
            t,
            g_d,
            w_ed,
            t_eed,
            g_z,
            w_ez,
            t_eez,
        }
    }
}

// ============================================================================
// 4. Prepared Random-Effects Structure (Single-Group Block-Diag OR Sparse Crossed)
// ============================================================================

struct PreparedRandomTerm {
    q: usize,
    d: usize,
    cov_structure: RandomCovStructure,
    time_coords: Option<Vec<f64>>,
    group_ids: Vec<usize>,
    /// Row indices per group `0..G_r`.
    group_rows: Vec<Vec<usize>>,
    /// Per-observation group index `0..G_r` (length `n`).
    obs_group: Vec<usize>,
    /// Full $n \times q_r$ random design matrix $Z_r$.
    z_full: Mat<f64>,
    /// Starting offset of this term's parameters in $\theta$.
    theta_offset: usize,
    /// Number of covariance parameters $d_{\theta, r}$.
    theta_len: usize,
    /// Starting offset of this term's whitened variables $u$ in global $u \in \mathbb{R}^m$.
    u_offset: usize,
}

/// Pre-analyzed sparse Cholesky pattern & Takahashi selective inverse for crossed/nested REs.
struct SparseCrossedPattern {
    m: usize,
    sym: SymbolicSparseCholesky,
    lower_row_idx: Vec<usize>,
    /// Per-observation active global $u$ column indices $\mathcal{C}_i$.
    obs_cols: Vec<Vec<usize>>,
    /// Lookup map from `(row, col)` (`row >= col`) into flat `lower_values` slot for zero-alloc scatter.
    entry_slot: BTreeMap<(usize, usize), usize>,
}

impl SparseCrossedPattern {
    fn build(n: usize, terms: &[PreparedRandomTerm]) -> SoResult<Self> {
        let m: usize = terms.iter().map(|t| t.group_ids.len() * t.d).sum();
        let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

        // Include every group's full d_r x d_r lower triangle (ensures diagonal & within-group clique).
        for term in terms {
            for g in 0..term.group_ids.len() {
                let base = term.u_offset + g * term.d;
                for col in 0..term.d {
                    for row in col..term.d {
                        pairs.insert((base + row, base + col));
                    }
                }
            }
        }

        // Include every observation's active clique C_i x C_i (lower triangle row >= col).
        let mut obs_cols = Vec::with_capacity(n);
        for i in 0..n {
            let mut cols_i = Vec::new();
            for term in terms {
                let base = term.u_offset + term.obs_group[i] * term.d;
                for c in 0..term.d {
                    cols_i.push(base + c);
                }
            }
            cols_i.sort_unstable();
            cols_i.dedup();
            for (idx_a, &a) in cols_i.iter().enumerate() {
                for &b in &cols_i[idx_a..] {
                    // b >= a => lower triangle is (b, a).
                    pairs.insert((b, a));
                }
            }
            obs_cols.push(cols_i);
        }

        let triplets: Vec<(usize, usize, f64)> = pairs
            .iter()
            .map(|&(r, c)| (r, c, if r == c { 1.0 } else { 0.0 }))
            .collect();
        let csc = SparseCsc::from_triplets(m, m, &triplets)?;
        let sym = SymbolicSparseCholesky::analyze(&csc)?;
        let lower_col_ptr = sym.lower_col_ptr().to_vec();
        let lower_row_idx = sym.lower_row_idx().to_vec();
        let mut entry_slot = BTreeMap::new();
        for col in 0..m {
            let start = lower_col_ptr[col];
            let end = lower_col_ptr[col + 1];
            for (offset, &row) in lower_row_idx[start..end].iter().enumerate() {
                entry_slot.insert((row, col), start + offset);
            }
        }

        Ok(Self {
            m,
            sym,
            lower_row_idx,
            obs_cols,
            entry_slot,
        })
    }

    fn lower_nnz(&self) -> usize {
        self.lower_row_idx.len()
    }
}

/// Complete internal whitened-mode GLMM evaluation problem.
struct GlmmProblem<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    trials: Vec<f64>,
    offset: Vec<f64>,
    zi_x: Option<MatRef<'a, f64>>,
    disp_x: Option<Mat<f64>>,
    family: GlmmFamily,
    approx: GlmmApprox,
    terms: Vec<PreparedRandomTerm>,
    sparse_pattern: Option<SparseCrossedPattern>,
    gh_z: Vec<f64>,
    gh_log_w: Vec<f64>,
    p_fixed: usize,
    p_theta: usize,
    p_zi: usize,
    p_disp: usize,
    warm_u: Mutex<Vec<f64>>,
}

/// Fixed-effect, optional zero-inflation, and dispersion linear predictors.
type FixedAuxLinearPredictors = (Vec<f64>, Option<Vec<f64>>, Vec<f64>);

struct GlmmEvalOutput {
    nll: f64,
    grad: Vec<f64>,
    u_hat: Vec<f64>,
    /// Per-observation exact fixed-effect score `r_mod[i]` for influence contributions.
    obs_beta_grad: Vec<f64>,
}

impl<'a> GlmmProblem<'a> {
    #[allow(
        clippy::too_many_arguments,
        reason = "constructs validated GLMM problem"
    )]
    fn build(
        x: MatRef<'a, f64>,
        y: &'a [f64],
        random_terms: &[GlmmRandomTerm<'_>],
        family: GlmmFamily,
        approx: GlmmApprox,
        trials: Option<&[f64]>,
        offset: Option<&[f64]>,
        zi_x: Option<MatRef<'a, f64>>,
        disp_x: Option<MatRef<'a, f64>>,
    ) -> SoResult<Self> {
        let n = x.nrows();
        let p_fixed = x.ncols();
        if random_terms.is_empty() {
            return Err(SoError::InvalidInput(
                "GlmmModel requires at least one random-effects term".to_owned(),
            ));
        }
        approx.validate()?;
        family.validate_response(y)?;

        let trials_vec = match trials {
            Some(tr) => {
                if tr.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "GlmmModel trials".to_owned(),
                        expected: n,
                        actual: tr.len(),
                    });
                }
                for &ti in tr {
                    validate_positive("trials", ti)?;
                }
                tr.to_vec()
            }
            None => vec![1.0_f64; n],
        };
        let offset_vec = match offset {
            Some(o) => {
                if o.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "GlmmModel offset".to_owned(),
                        expected: n,
                        actual: o.len(),
                    });
                }
                validate_finite_slice("offset", o)?;
                o.to_vec()
            }
            None => vec![0.0_f64; n],
        };

        let p_zi = match zi_x {
            Some(zx) => {
                if zx.nrows() != n || zx.ncols() == 0 {
                    return Err(SoError::DimensionMismatch {
                        context: "GlmmModel zi_x".to_owned(),
                        expected: n,
                        actual: zx.nrows(),
                    });
                }
                validate_finite_mat("zi_x", zx)?;
                zx.ncols()
            }
            None => 0,
        };

        let disp_mat: Option<Mat<f64>> = if family.has_dispersion() {
            match disp_x {
                Some(dx) => {
                    if dx.nrows() != n || dx.ncols() == 0 {
                        return Err(SoError::DimensionMismatch {
                            context: "GlmmModel disp_x".to_owned(),
                            expected: n,
                            actual: dx.nrows(),
                        });
                    }
                    validate_finite_mat("disp_x", dx)?;
                    Some(dx.to_owned_mat())
                }
                None => Some(Mat::from_fn(n, 1, |_, _| 1.0)),
            }
        } else {
            if disp_x.is_some() {
                return Err(SoError::InvalidInput(format!(
                    "GlmmFamily::{family:?} has unit dispersion and does not accept disp_x"
                )));
            }
            None
        };
        let p_disp = disp_mat.as_ref().map_or(0, Mat::ncols);

        let mut prepared = Vec::with_capacity(random_terms.len());
        let mut theta_off = 0usize;
        let mut u_off = 0usize;
        for (r, term) in random_terms.iter().enumerate() {
            let q = term.z.ncols();
            if term.z.nrows() != n || q == 0 {
                return Err(SoError::DimensionMismatch {
                    context: format!("GlmmRandomTerm[{r}] Z"),
                    expected: n,
                    actual: term.z.nrows(),
                });
            }
            validate_finite_mat("z", term.z)?;
            if term.groups.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("GlmmRandomTerm[{r}] groups"),
                    expected: n,
                    actual: term.groups.len(),
                });
            }
            term.cov_structure.validate(q, term.time_coords)?;

            let mut gmap: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (i, &gid) in term.groups.iter().enumerate() {
                gmap.entry(gid).or_default().push(i);
            }
            let n_g = gmap.len();
            if n_g < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("GlmmRandomTerm[{r}] requires at least 2 groups"),
                    required: 2,
                    actual: n_g,
                });
            }
            let group_ids: Vec<usize> = gmap.keys().copied().collect();
            let group_rows: Vec<Vec<usize>> = gmap.into_values().collect();
            let mut obs_group = vec![0usize; n];
            for (g_idx, rows) in group_rows.iter().enumerate() {
                for &i in rows {
                    obs_group[i] = g_idx;
                }
            }
            let d = term.cov_structure.factor_cols(q);
            let t_len = term.cov_structure.n_params(q);
            prepared.push(PreparedRandomTerm {
                q,
                d,
                cov_structure: term.cov_structure,
                time_coords: term.time_coords.map(ToOwned::to_owned),
                group_ids,
                group_rows,
                obs_group,
                z_full: term.z.to_owned_mat(),
                theta_offset: theta_off,
                theta_len: t_len,
                u_offset: u_off,
            });
            theta_off += t_len;
            u_off += n_g * d;
        }

        if let GlmmApprox::Aghq { n_agq } = approx
            && n_agq > 1
            && (prepared.len() != 1 || prepared[0].q != 1 || prepared[0].d != 1)
        {
            return Err(SoError::InvalidInput(
                "GlmmApprox::Aghq with n_agq > 1 currently supports a single 1D random-effect term (q = 1)".to_owned(),
            ));
        }

        let sparse_pattern = if prepared.len() > 1 {
            Some(SparseCrossedPattern::build(n, &prepared)?)
        } else {
            None
        };

        let n_q = approx.n_agq();
        let (gh_z, gh_w) = if n_q == 1 {
            (vec![0.0], vec![PI.sqrt()])
        } else {
            gauss_hermite_nodes_weights(n_q)
        };
        let gh_log_w: Vec<f64> = gh_w.iter().map(|&w| w.max(1e-300).ln()).collect();

        Ok(Self {
            x,
            y,
            trials: trials_vec,
            offset: offset_vec,
            zi_x,
            disp_x: disp_mat,
            family,
            approx,
            terms: prepared,
            sparse_pattern,
            gh_z,
            gh_log_w,
            p_fixed,
            p_theta: theta_off,
            p_zi,
            p_disp,
            warm_u: Mutex::new(vec![0.0_f64; u_off]),
        })
    }

    fn total_params(&self) -> usize {
        self.p_fixed + self.p_theta + self.p_zi + self.p_disp
    }

    fn slice_params<'b>(&self, psi: &'b [f64]) -> (&'b [f64], &'b [f64], &'b [f64], &'b [f64]) {
        let a = self.p_fixed;
        let b = a + self.p_theta;
        let c = b + self.p_zi;
        (&psi[..a], &psi[a..b], &psi[b..c], &psi[c..])
    }

    fn eval_fixed_aux(
        &self,
        beta: &[f64],
        gamma_zi: &[f64],
        delta_disp: &[f64],
    ) -> SoResult<FixedAuxLinearPredictors> {
        let n = self.x.nrows();
        let mut eta_fix = self.offset.clone();
        mat_vec_update(1.0, &mut eta_fix, 1.0, self.x, beta)?;
        let eta_z = match self.zi_x {
            Some(zx) => Some(mat_vec_mul(zx, gamma_zi)?),
            None => None,
        };
        let eta_d = match &self.disp_x {
            Some(dx) => mat_vec_mul(dx.as_ref(), delta_disp)?,
            None => vec![0.0_f64; n],
        };
        Ok((eta_fix, eta_z, eta_d))
    }

    /// Evaluate exact whitened marginal NLL and exact analytic gradient $\nabla_\psi \mathcal{J}$.
    fn eval(&self, psi: &[f64], need_grad: bool) -> SoResult<GlmmEvalOutput> {
        if self.terms.len() == 1 {
            if self.approx.n_agq() > 1 {
                self.eval_single_group_aghq(psi, need_grad)
            } else {
                self.eval_single_group_laplace(psi, need_grad)
            }
        } else {
            self.eval_sparse_crossed_laplace(psi, need_grad)
        }
    }

    /// Single-grouping block-diagonal Laplace evaluation & exact 1-solve analytic gradient
    /// (parallelized across groups via Rayon, `#131 §4.1-4.2`).
    fn eval_single_group_laplace(&self, psi: &[f64], need_grad: bool) -> SoResult<GlmmEvalOutput> {
        let n = self.x.nrows();
        let (beta, theta, gamma_zi, delta_disp) = self.slice_params(psi);
        let (eta_fix, eta_z_opt, eta_d) = self.eval_fixed_aux(beta, gamma_zi, delta_disp)?;

        let term = &self.terms[0];
        let q = term.q;
        let d = term.d;
        let n_g = term.group_ids.len();
        let lam = term
            .cov_structure
            .build_lambda(q, theta, term.time_coords.as_deref())?;
        let need_disp = self.p_disp > 0 && need_grad;
        let need_zi = self.p_zi > 0 && need_grad;

        let warm_snapshot = self
            .warm_u
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();

        struct GroupLaplaceOut {
            g_idx: usize,
            nll: f64,
            u_hat: Vec<f64>,
            r_mod: Vec<f64>,
            zi_mod: Vec<f64>,
            disp_mod: Vec<f64>,
            g_lam: Option<Mat<f64>>,
        }

        let eval_group = |g_idx: usize| -> SoResult<GroupLaplaceOut> {
            let rows = &term.group_rows[g_idx];
            let m_g = rows.len();
            // Build Z_g (m_g x q) and Z_tilde_g = Z_g * Lambda (m_g x d).
            let z_g = Mat::from_fn(m_g, q, |r, c| term.z_full[(rows[r], c)]);
            let zt_g = mat_mul(z_g.as_ref(), lam.as_ref())?;

            // Warm-start inner mode u_g in R^d.
            let mut u_g = warm_snapshot[g_idx * d..(g_idx + 1) * d].to_vec();
            let mut zu = mat_vec_mul(zt_g.as_ref(), &u_g)?;

            let eval_f_group = |u_v: &[f64], zu_v: &[f64]| -> f64 {
                let mut f_val = 0.5 * u_v.iter().map(|&v| v * v).sum::<f64>();
                for (r, &i) in rows.iter().enumerate() {
                    let ez = eta_z_opt.as_ref().map(|v| v[i]);
                    let d_obs = eval_obs_derivs(
                        self.family,
                        self.y[i],
                        self.trials[i],
                        eta_fix[i] + zu_v[r],
                        eta_d[i],
                        ez,
                        false,
                        false,
                    );
                    f_val += d_obs.nll;
                }
                f_val
            };

            let mut cur_f = eval_f_group(&u_g, &zu);
            if !cur_f.is_finite() {
                u_g.fill(0.0);
                zu.fill(0.0);
                cur_f = eval_f_group(&u_g, &zu);
            }

            let mut g_obs = vec![0.0_f64; m_g];
            let mut w_obs = vec![0.0_f64; m_g];
            let mut grad_u = vec![0.0_f64; d];
            let mut h_g = Mat::zeros(d, d);
            let mut u_try = vec![0.0_f64; d];
            let mut zu_try = vec![0.0_f64; m_g];

            // Safeguarded inner Newton to ||grad_u||_inf <= 1e-11 (#131 §4.1).
            for _iter in 0..60 {
                for (r, &i) in rows.iter().enumerate() {
                    let ez = eta_z_opt.as_ref().map(|v| v[i]);
                    let d_obs = eval_obs_derivs(
                        self.family,
                        self.y[i],
                        self.trials[i],
                        eta_fix[i] + zu[r],
                        eta_d[i],
                        ez,
                        false,
                        false,
                    );
                    g_obs[r] = d_obs.g;
                    w_obs[r] = d_obs.w;
                }
                let ztg = mat_vec_mul(zt_g.as_ref().transpose(), &g_obs)?;
                let mut g_inf = 0.0_f64;
                for k in 0..d {
                    let gv = u_g[k] + ztg[k];
                    grad_u[k] = gv;
                    g_inf = g_inf.max(gv.abs());
                }
                if g_inf <= 1e-13 {
                    break;
                }

                // Assemble H_step = I_d + Z_tilde_g^T diag(w_step) Z_tilde_g.
                let use_floor = g_inf > 1e-4;
                for col in 0..d {
                    for row in 0..d {
                        let mut acc = if row == col { 1.0 } else { 0.0 };
                        for r in 0..m_g {
                            let ws = if use_floor {
                                w_obs[r].max(1e-8)
                            } else {
                                w_obs[r]
                            };
                            acc += ws * zt_g[(r, row)] * zt_g[(r, col)];
                        }
                        h_g[(row, col)] = acc;
                    }
                }
                symmetrize(&mut h_g)?;

                let neg_g: Vec<f64> = grad_u.iter().map(|&v| -v).collect();
                let mut step_u = if let Ok(chol) =
                    CholeskySolver::factor_with_par(h_g.as_ref(), Par::Seq)
                {
                    chol.solve(col_ref_from_slice(&neg_g))?.into_vec()
                } else {
                    // LM shift fallback if observed Hessian is not yet SPD away from mode.
                    let mut h_lm = h_g.clone();
                    let mut solved = None;
                    for &shift in &[1e-4_f64, 1e-2, 1.0, 1e2] {
                        for k in 0..d {
                            h_lm[(k, k)] = h_g[(k, k)].abs() + shift;
                        }
                        if let Ok(chol) = CholeskySolver::factor_with_par(h_lm.as_ref(), Par::Seq) {
                            solved = Some(chol.solve(col_ref_from_slice(&neg_g))?.into_vec());
                            break;
                        }
                    }
                    solved.unwrap_or_else(|| neg_g.clone())
                };

                // Clamp step norm to avoid exp overflow in Poisson/NB/Gamma.
                let step_max = step_u.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
                if step_max > 5.0 {
                    let s = 5.0 / step_max;
                    for v in &mut step_u {
                        *v *= s;
                    }
                }

                let slope: f64 = grad_u.iter().zip(step_u.iter()).map(|(&g, &s)| g * s).sum();
                let mut alpha = 1.0_f64;
                let mut accepted = false;
                for _ in 0..25 {
                    for k in 0..d {
                        u_try[k] = u_g[k] + alpha * step_u[k];
                    }
                    so_linalg::mat_vec_mul_into(zt_g.as_ref(), &u_try, &mut zu_try)?;
                    let f_try = eval_f_group(&u_try, &zu_try);
                    if f_try.is_finite()
                        && f_try
                            <= cur_f + 1e-4 * alpha * slope.min(0.0) + 1e-13 * cur_f.abs().max(1.0)
                    {
                        u_g.copy_from_slice(&u_try);
                        zu.copy_from_slice(&zu_try);
                        cur_f = f_try;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    break;
                }
            }

            // Final exact derivatives at converged mode u_hat.
            let mut obs_d = Vec::with_capacity(m_g);
            for (r, &i) in rows.iter().enumerate() {
                let ez = eta_z_opt.as_ref().map(|v| v[i]);
                obs_d.push(eval_obs_derivs(
                    self.family,
                    self.y[i],
                    self.trials[i],
                    eta_fix[i] + zu[r],
                    eta_d[i],
                    ez,
                    need_grad,
                    need_disp,
                ));
            }

            // Exact mode Hessian H_g = I_d + Z_tilde_g^T diag(w) Z_tilde_g.
            for col in 0..d {
                for row in 0..d {
                    let mut acc = if row == col { 1.0 } else { 0.0 };
                    for r in 0..m_g {
                        acc += obs_d[r].w * zt_g[(r, row)] * zt_g[(r, col)];
                    }
                    h_g[(row, col)] = acc;
                }
            }
            symmetrize(&mut h_g)?;
            let chol_h = CholeskySolver::factor_with_par(h_g.as_ref(), Par::Seq).map_err(|_| {
                SoError::NumericalInstability(format!(
                    "GLMM Laplace Hessian non-SPD at group {g_idx}"
                ))
            })?;

            let mut f_mode = 0.5 * u_g.iter().map(|&v| v * v).sum::<f64>();
            for d_o in &obs_d {
                f_mode += d_o.nll;
            }
            let nll_g = f_mode + 0.5 * chol_h.log_det();

            if !need_grad {
                return Ok(GroupLaplaceOut {
                    g_idx,
                    nll: nll_g,
                    u_hat: u_g,
                    r_mod: Vec::new(),
                    zi_mod: Vec::new(),
                    disp_mod: Vec::new(),
                    g_lam: None,
                });
            }

            // Exact 1-solve reverse-mode implicit differentiation (#131 §4.2):
            // 1. h_obs_g[r] = (Z_tilde_g H_g^{-1} Z_tilde_g^T)_{rr}.
            let mut h_obs_g = vec![0.0_f64; m_g];
            let mut ws = Workspace::new();
            chol_h.row_quad_form_inv_into(zt_g.as_ref(), &mut h_obs_g, &mut ws)?;

            // 2. ONE adjoint solve: H_g s_adj = 0.5 * Z_tilde_g^T (h_obs o t), zeta = Z_tilde_g s_adj.
            let ht_half: Vec<f64> = h_obs_g
                .iter()
                .zip(obs_d.iter())
                .map(|(&h, d_o)| 0.5 * h * d_o.t)
                .collect();
            let v_g = mat_vec_mul(zt_g.as_ref().transpose(), &ht_half)?;
            let s_adj = chol_h.solve(col_ref_from_slice(&v_g))?.into_vec();
            let zeta = mat_vec_mul(zt_g.as_ref(), &s_adj)?;

            // 3. Modified observation scores.
            let mut r_mod = Vec::with_capacity(m_g);
            let mut zi_mod = Vec::with_capacity(if need_zi { m_g } else { 0 });
            let mut disp_mod = Vec::with_capacity(if need_disp { m_g } else { 0 });
            let mut g_vec = Vec::with_capacity(m_g);
            for r in 0..m_g {
                let d_o = &obs_d[r];
                g_vec.push(d_o.g);
                r_mod.push(d_o.g + 0.5 * h_obs_g[r] * d_o.t - d_o.w * zeta[r]);
                if need_zi {
                    zi_mod.push(d_o.g_z + 0.5 * h_obs_g[r] * d_o.t_eez - d_o.w_ez * zeta[r]);
                }
                if need_disp {
                    disp_mod.push(d_o.g_d + 0.5 * h_obs_g[r] * d_o.t_eed - d_o.w_ed * zeta[r]);
                }
            }

            // 4. G_Lambda_g = (Z_g^T r_mod) u_hat^T - (Z_g^T g) s_adj^T + (Z_g^T diag(w) Z_tilde_g) H_g^{-1}.
            let zt_rmod = mat_vec_mul(z_g.as_ref().transpose(), &r_mod)?;
            let zt_gvec = mat_vec_mul(z_g.as_ref().transpose(), &g_vec)?;
            let w_zt = Mat::from_fn(m_g, d, |r, c| obs_d[r].w * zt_g[(r, c)]);
            let z_w_zt = mat_mul(z_g.as_ref().transpose(), w_zt.as_ref())?;
            let h_inv = chol_h.inverse()?;
            let tr_term = mat_mul(z_w_zt.as_ref(), h_inv.as_ref())?;

            let mut g_lam_g = Mat::zeros(q, d);
            for c in 0..d {
                for r in 0..q {
                    g_lam_g[(r, c)] = zt_rmod[r] * u_g[c] - zt_gvec[r] * s_adj[c] + tr_term[(r, c)];
                }
            }

            Ok(GroupLaplaceOut {
                g_idx,
                nll: nll_g,
                u_hat: u_g,
                r_mod,
                zi_mod,
                disp_mod,
                g_lam: Some(g_lam_g),
            })
        };

        let use_par = n_g >= 8
            && get_global_parallelism() != Par::Seq
            && rayon::current_thread_index().is_none();
        let group_outs: Vec<GroupLaplaceOut> = if use_par {
            (0..n_g)
                .into_par_iter()
                .map(eval_group)
                .collect::<SoResult<Vec<_>>>()?
        } else {
            (0..n_g).map(eval_group).collect::<SoResult<Vec<_>>>()?
        };

        let mut total_nll = 0.0_f64;
        let mut u_all = vec![0.0_f64; n_g * d];
        let mut r_mod_all = vec![0.0_f64; if need_grad { n } else { 0 }];
        let mut zi_mod_all = vec![0.0_f64; if need_zi { n } else { 0 }];
        let mut disp_mod_all = vec![0.0_f64; if need_disp { n } else { 0 }];
        let mut g_lam_tot = Mat::zeros(q, d);

        for out in &group_outs {
            total_nll += out.nll;
            let g_idx = out.g_idx;
            u_all[g_idx * d..(g_idx + 1) * d].copy_from_slice(&out.u_hat);
            if need_grad {
                let rows = &term.group_rows[g_idx];
                for (r, &i) in rows.iter().enumerate() {
                    r_mod_all[i] = out.r_mod[r];
                    if need_zi {
                        zi_mod_all[i] = out.zi_mod[r];
                    }
                    if need_disp {
                        disp_mod_all[i] = out.disp_mod[r];
                    }
                }
                if let Some(ref gl) = out.g_lam {
                    for c in 0..d {
                        for r in 0..q {
                            g_lam_tot[(r, c)] += gl[(r, c)];
                        }
                    }
                }
            }
        }

        if total_nll.is_finite() {
            *self.warm_u.lock().unwrap_or_else(PoisonError::into_inner) = u_all.clone();
        }

        let mut grad = vec![0.0_f64; self.total_params()];
        if need_grad {
            let g_beta = mat_vec_mul(self.x.transpose(), &r_mod_all)?;
            grad[..self.p_fixed].copy_from_slice(&g_beta);

            let g_theta = term.cov_structure.contract_grad(
                q,
                theta,
                term.time_coords.as_deref(),
                g_lam_tot.as_ref(),
            )?;
            grad[self.p_fixed..self.p_fixed + self.p_theta].copy_from_slice(&g_theta);

            if let Some(zx) = self.zi_x {
                let g_zi = mat_vec_mul(zx.transpose(), &zi_mod_all)?;
                let off = self.p_fixed + self.p_theta;
                grad[off..off + self.p_zi].copy_from_slice(&g_zi);
            }
            if let Some(ref dx) = self.disp_x {
                let g_disp = mat_vec_mul(dx.as_ref().transpose(), &disp_mod_all)?;
                let off = self.p_fixed + self.p_theta + self.p_zi;
                grad[off..off + self.p_disp].copy_from_slice(&g_disp);
            }
        }

        Ok(GlmmEvalOutput {
            nll: total_nll,
            grad,
            u_hat: u_all,
            obs_beta_grad: r_mod_all,
        })
    }

    /// Single-grouping 1D Adaptive Gauss–Hermite Quadrature (`q = 1`, `n_agq >= 2`) with exact
    /// finite-$Q$ analytic gradient including $(\hat{u}_g(\psi), H_g(\psi))$ chain rule (`#131 §4.4`).
    fn eval_single_group_aghq(&self, psi: &[f64], need_grad: bool) -> SoResult<GlmmEvalOutput> {
        let n = self.x.nrows();
        let (beta, theta, gamma_zi, delta_disp) = self.slice_params(psi);
        let (eta_fix, eta_z_opt, eta_d) = self.eval_fixed_aux(beta, gamma_zi, delta_disp)?;

        let term = &self.terms[0];
        let n_g = term.group_ids.len();
        let sigma_u = theta[0].exp();
        let n_q = self.gh_z.len();
        let need_disp = self.p_disp > 0 && need_grad;
        let need_zi = self.p_zi > 0 && need_grad;
        let warm_snapshot = self
            .warm_u
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();

        struct GroupAghqOut {
            g_idx: usize,
            nll: f64,
            u_hat: f64,
            r_beta: Vec<f64>,
            r_zi: Vec<f64>,
            r_disp: Vec<f64>,
            g_theta0: f64,
        }

        let eval_group = |g_idx: usize| -> SoResult<GroupAghqOut> {
            let rows = &term.group_rows[g_idx];
            let m_g = rows.len();
            let z_g: Vec<f64> = rows.iter().map(|&i| term.z_full[(i, 0)]).collect();
            let zt_g: Vec<f64> = z_g.iter().map(|&z| z * sigma_u).collect();

            // 1. Locate exact whitened mode u_hat via safeguarded 1D Newton (||f'|| <= 1e-12).
            let mut u = warm_snapshot[g_idx];
            let eval_f1 = |u_val: f64| -> (f64, f64, f64) {
                let mut f = 0.5 * u_val * u_val;
                let mut fp = u_val;
                let mut fpp = 1.0;
                for (r, &i) in rows.iter().enumerate() {
                    let ez = eta_z_opt.as_ref().map(|v| v[i]);
                    let d_o = eval_obs_derivs(
                        self.family,
                        self.y[i],
                        self.trials[i],
                        eta_fix[i] + zt_g[r] * u_val,
                        eta_d[i],
                        ez,
                        false,
                        false,
                    );
                    f += d_o.nll;
                    fp += zt_g[r] * d_o.g;
                    fpp += zt_g[r] * zt_g[r] * d_o.w;
                }
                (f, fp, fpp)
            };

            let (mut f_cur, mut fp_cur, mut fpp_cur) = eval_f1(u);
            if !f_cur.is_finite() {
                u = 0.0;
                (f_cur, fp_cur, fpp_cur) = eval_f1(u);
            }
            for _ in 0..60 {
                if fp_cur.abs() <= 1e-12 {
                    break;
                }
                let curv = if fp_cur.abs() > 1e-4 {
                    fpp_cur.max(1e-6)
                } else {
                    fpp_cur.max(1e-12)
                };
                let step = (-fp_cur / curv).clamp(-5.0, 5.0);
                let mut alpha = 1.0_f64;
                let mut accepted = false;
                for _ in 0..25 {
                    let u_try = u + alpha * step;
                    let (f_try, fp_try, fpp_try) = eval_f1(u_try);
                    if f_try.is_finite() && f_try <= f_cur + 1e-13 * f_cur.abs().max(1.0) {
                        u = u_try;
                        f_cur = f_try;
                        fp_cur = fp_try;
                        fpp_cur = fpp_try;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    break;
                }
            }

            let u_hat = u;
            // Exact curvature H_g and dH_g/du at mode.
            let mut h_g = 1.0_f64;
            let mut dh_du = 0.0_f64;
            let mut mode_obs = Vec::with_capacity(m_g);
            for (r, &i) in rows.iter().enumerate() {
                let ez = eta_z_opt.as_ref().map(|v| v[i]);
                let d_o = eval_obs_derivs(
                    self.family,
                    self.y[i],
                    self.trials[i],
                    eta_fix[i] + zt_g[r] * u_hat,
                    eta_d[i],
                    ez,
                    need_grad,
                    need_disp,
                );
                let z2 = zt_g[r] * zt_g[r];
                h_g += z2 * d_o.w;
                if need_grad {
                    dh_du += z2 * zt_g[r] * d_o.t;
                }
                mode_obs.push(d_o);
            }
            if !h_g.is_finite() || h_g <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "GLMM AGHQ curvature non-positive at group {g_idx}"
                )));
            }
            let s_g = h_g.powf(-0.5);

            // 2. Evaluate quadrature nodes u_{g,k} and log-weights a_{g,k}.
            let mut u_nodes = Vec::with_capacity(n_q);
            let mut a_log = Vec::with_capacity(n_q);
            let mut df_du_nodes = Vec::with_capacity(n_q);
            let mut node_obs: Vec<Vec<ObsLikDerivs>> = if need_grad {
                Vec::with_capacity(n_q)
            } else {
                Vec::new()
            };

            for k in 0..n_q {
                let zk = self.gh_z[k];
                let uk = u_hat + SQRT_2 * s_g * zk;
                u_nodes.push(uk);
                let mut f_k = 0.5 * uk * uk;
                let mut df_du_k = uk;
                let mut obs_k = if need_grad {
                    Vec::with_capacity(m_g)
                } else {
                    Vec::new()
                };
                for (r, &i) in rows.iter().enumerate() {
                    let ez = eta_z_opt.as_ref().map(|v| v[i]);
                    let d_o = eval_obs_derivs(
                        self.family,
                        self.y[i],
                        self.trials[i],
                        eta_fix[i] + zt_g[r] * uk,
                        eta_d[i],
                        ez,
                        false,
                        need_disp,
                    );
                    f_k += d_o.nll;
                    if need_grad {
                        df_du_k += zt_g[r] * d_o.g;
                        obs_k.push(d_o);
                    }
                }
                a_log.push(self.gh_log_w[k] + zk * zk - f_k);
                df_du_nodes.push(df_du_k);
                if need_grad {
                    node_obs.push(obs_k);
                }
            }

            let big_a = logsumexp(&a_log);
            let nll_g = 0.5 * PI.ln() + 0.5 * h_g.ln() - big_a;

            if !need_grad {
                return Ok(GroupAghqOut {
                    g_idx,
                    nll: nll_g,
                    u_hat,
                    r_beta: Vec::new(),
                    r_zi: Vec::new(),
                    r_disp: Vec::new(),
                    g_theta0: 0.0,
                });
            }

            // 3. Exact finite-Q AGHQ analytic gradient (#131 §4.4):
            let p_k: Vec<f64> = a_log.iter().map(|&ak| (ak - big_a).exp()).collect();
            let mut c_u = 0.0_f64;
            let mut sum_du_fp = 0.0_f64;
            for k in 0..n_q {
                c_u += p_k[k] * df_du_nodes[k];
                sum_du_fp += p_k[k] * (u_nodes[k] - u_hat) * df_du_nodes[k];
            }
            let c_h = (1.0 - sum_du_fp) / (2.0 * h_g);
            let s_adj = (c_u + c_h * dh_du) / h_g;

            let mut r_beta = vec![0.0_f64; m_g];
            let mut r_zi = vec![0.0_f64; if need_zi { m_g } else { 0 }];
            let mut r_disp = vec![0.0_f64; if need_disp { m_g } else { 0 }];
            let mut g_theta0 = 0.0_f64;

            for r in 0..m_g {
                let zt = zt_g[r];
                let zt2 = zt * zt;
                let mut sum_p_g = 0.0_f64;
                let mut sum_p_gz = 0.0_f64;
                let mut sum_p_gd = 0.0_f64;
                let mut sum_p_uk_g = 0.0_f64;
                for k in 0..n_q {
                    let pk = p_k[k];
                    let d_k = &node_obs[k][r];
                    sum_p_g += pk * d_k.g;
                    sum_p_uk_g += pk * u_nodes[k] * d_k.g;
                    if need_zi {
                        sum_p_gz += pk * d_k.g_z;
                    }
                    if need_disp {
                        sum_p_gd += pk * d_k.g_d;
                    }
                }
                let dm = &mode_obs[r];
                // wrt beta (through eta_i):
                // df_k / d(eta_i) = g(u_k); dH_g / d(eta_i) = zt^2 * t(u_hat); d(df/du) / d(eta_i) = zt * w(u_hat).
                r_beta[r] = sum_p_g + c_h * zt2 * dm.t - s_adj * zt * dm.w;

                // wrt theta_0 = ln(sigma_u) (d(zt)/d(theta_0) = zt):
                // df_k / d(theta_0) = zt * u_k * g(u_k);
                // dH_g / d(theta_0) = 2 * zt^2 * w(u_hat) + zt^3 * u_hat * t(u_hat);
                // d(df/du) / d(theta_0) = zt * g(u_hat) + zt^2 * u_hat * w(u_hat).
                let df_dth = zt * sum_p_uk_g;
                let dh_dth = 2.0 * zt2 * dm.w + zt2 * zt * u_hat * dm.t;
                let dgrad_dth = zt * dm.g + zt2 * u_hat * dm.w;
                g_theta0 += df_dth + c_h * dh_dth - s_adj * dgrad_dth;

                if need_zi {
                    r_zi[r] = sum_p_gz + c_h * zt2 * dm.t_eez - s_adj * zt * dm.w_ez;
                }
                if need_disp {
                    r_disp[r] = sum_p_gd + c_h * zt2 * dm.t_eed - s_adj * zt * dm.w_ed;
                }
            }

            Ok(GroupAghqOut {
                g_idx,
                nll: nll_g,
                u_hat,
                r_beta,
                r_zi,
                r_disp,
                g_theta0,
            })
        };

        let use_par = n_g >= 8
            && get_global_parallelism() != Par::Seq
            && rayon::current_thread_index().is_none();
        let group_outs: Vec<GroupAghqOut> = if use_par {
            (0..n_g)
                .into_par_iter()
                .map(eval_group)
                .collect::<SoResult<Vec<_>>>()?
        } else {
            (0..n_g).map(eval_group).collect::<SoResult<Vec<_>>>()?
        };

        let mut total_nll = 0.0_f64;
        let mut u_all = vec![0.0_f64; n_g];
        let mut r_beta_all = vec![0.0_f64; if need_grad { n } else { 0 }];
        let mut r_zi_all = vec![0.0_f64; if need_zi { n } else { 0 }];
        let mut r_disp_all = vec![0.0_f64; if need_disp { n } else { 0 }];
        let mut g_theta0_tot = 0.0_f64;

        for out in &group_outs {
            total_nll += out.nll;
            u_all[out.g_idx] = out.u_hat;
            if need_grad {
                g_theta0_tot += out.g_theta0;
                for (r, &i) in term.group_rows[out.g_idx].iter().enumerate() {
                    r_beta_all[i] = out.r_beta[r];
                    if need_zi {
                        r_zi_all[i] = out.r_zi[r];
                    }
                    if need_disp {
                        r_disp_all[i] = out.r_disp[r];
                    }
                }
            }
        }
        if total_nll.is_finite() {
            *self.warm_u.lock().unwrap_or_else(PoisonError::into_inner) = u_all.clone();
        }

        let mut grad = vec![0.0_f64; self.total_params()];
        if need_grad {
            let g_beta = mat_vec_mul(self.x.transpose(), &r_beta_all)?;
            grad[..self.p_fixed].copy_from_slice(&g_beta);
            grad[self.p_fixed] = g_theta0_tot;
            if let Some(zx) = self.zi_x {
                let g_zi = mat_vec_mul(zx.transpose(), &r_zi_all)?;
                let off = self.p_fixed + self.p_theta;
                grad[off..off + self.p_zi].copy_from_slice(&g_zi);
            }
            if let Some(ref dx) = self.disp_x {
                let g_disp = mat_vec_mul(dx.as_ref().transpose(), &r_disp_all)?;
                let off = self.p_fixed + self.p_theta + self.p_zi;
                grad[off..off + self.p_disp].copy_from_slice(&g_disp);
            }
        }

        Ok(GlmmEvalOutput {
            nll: total_nll,
            grad,
            u_hat: u_all,
            obs_beta_grad: r_beta_all,
        })
    }

    /// Multi-grouping crossed/nested RE Laplace evaluation & exact 1-solve analytic gradient
    /// powered by `SymbolicSparseCholesky` + `SparseCholesky::refactor_values_into` +
    /// Takahashi `SparseSelInv` (`#131 §4.2`).
    fn eval_sparse_crossed_laplace(
        &self,
        psi: &[f64],
        need_grad: bool,
    ) -> SoResult<GlmmEvalOutput> {
        let pat = self.sparse_pattern.as_ref().ok_or_else(|| {
            SoError::InvalidInput("missing sparse pattern for multi-term GLMM".to_owned())
        })?;
        let n = self.x.nrows();
        let m = pat.m;
        let (beta, theta, gamma_zi, delta_disp) = self.slice_params(psi);
        let (eta_fix, eta_z_opt, eta_d) = self.eval_fixed_aux(beta, gamma_zi, delta_disp)?;
        let need_disp = self.p_disp > 0 && need_grad;
        let need_zi = self.p_zi > 0 && need_grad;

        // Build Lambda_r and Z_tilde_r = Z_r * Lambda_r (n x d_r) for every term r.
        let mut lams: Vec<Mat<f64>> = Vec::with_capacity(self.terms.len());
        let mut zt_terms: Vec<Mat<f64>> = Vec::with_capacity(self.terms.len());
        for term in &self.terms {
            let th_r = &theta[term.theta_offset..term.theta_offset + term.theta_len];
            let lam_r =
                term.cov_structure
                    .build_lambda(term.q, th_r, term.time_coords.as_deref())?;
            let zt_r = mat_mul(term.z_full.as_ref(), lam_r.as_ref())?;
            lams.push(lam_r);
            zt_terms.push(zt_r);
        }

        let compute_zu = |u_v: &[f64], out: &mut [f64]| {
            out.fill(0.0);
            for (r, term) in self.terms.iter().enumerate() {
                let zt = &zt_terms[r];
                let d_r = term.d;
                for (i, slot) in out.iter_mut().enumerate() {
                    let base = term.u_offset + term.obs_group[i] * d_r;
                    let mut acc = 0.0_f64;
                    for c in 0..d_r {
                        acc += zt[(i, c)] * u_v[base + c];
                    }
                    *slot += acc;
                }
            }
        };

        let eval_f = |u_v: &[f64], zu_v: &[f64]| -> f64 {
            let mut f = 0.5 * u_v.iter().map(|&v| v * v).sum::<f64>();
            for i in 0..n {
                let ez = eta_z_opt.as_ref().map(|v| v[i]);
                let d_o = eval_obs_derivs(
                    self.family,
                    self.y[i],
                    self.trials[i],
                    eta_fix[i] + zu_v[i],
                    eta_d[i],
                    ez,
                    false,
                    false,
                );
                f += d_o.nll;
            }
            f
        };

        let scatter_hess = |w_vals: &[f64], shift: f64, lower_vals: &mut [f64]| -> SoResult<()> {
            lower_vals.fill(0.0);
            for col in 0..m {
                if let Some(&slot) = pat.entry_slot.get(&(col, col)) {
                    lower_vals[slot] = 1.0 + shift;
                }
            }
            // Accumulate Z_tilde^T diag(w) Z_tilde on lower triangle (row >= col).
            let mut obs_vals: Vec<(usize, f64)> = Vec::new();
            for (i, &wi) in w_vals.iter().enumerate() {
                if wi == 0.0 {
                    continue;
                }
                obs_vals.clear();
                for (r, term) in self.terms.iter().enumerate() {
                    let zt = &zt_terms[r];
                    let base = term.u_offset + term.obs_group[i] * term.d;
                    for c in 0..term.d {
                        obs_vals.push((base + c, zt[(i, c)]));
                    }
                }
                for (a_idx, &(col_a, va)) in obs_vals.iter().enumerate() {
                    let w_va = wi * va;
                    for &(col_b, vb) in &obs_vals[a_idx..] {
                        let (row, col) = if col_b >= col_a {
                            (col_b, col_a)
                        } else {
                            (col_a, col_b)
                        };
                        if let Some(&slot) = pat.entry_slot.get(&(row, col)) {
                            lower_vals[slot] += w_va * vb;
                        }
                    }
                }
            }
            Ok(())
        };

        let mut u = self
            .warm_u
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let mut zu = vec![0.0_f64; n];
        compute_zu(&u, &mut zu);
        let mut cur_f = eval_f(&u, &zu);
        if !cur_f.is_finite() {
            u.fill(0.0);
            zu.fill(0.0);
            cur_f = eval_f(&u, &zu);
        }

        let mut lower_vals = vec![0.0_f64; pat.lower_nnz()];
        // Initialize reusable SparseCholesky + workspaces from identity matrix once.
        scatter_hess(&vec![0.0_f64; n], 0.0, &mut lower_vals)?;
        let mut factor_ws = Workspace::new();
        let mut chol =
            SparseCholesky::factor_values_with_symbolic(&pat.sym, &lower_vals, &mut factor_ws)?;
        let refact_bytes = chol.refactor_workspace_bytes()?;
        let selinv_bytes = chol.selinv_workspace_bytes()?;
        let mut factor_ws = Workspace::with_capacity_bytes(refact_bytes).map_err(map_error)?;
        let mut selinv_ws = Workspace::with_capacity_bytes(selinv_bytes).map_err(map_error)?;
        let mut selinv = SparseSelInv::from_symbolic(&pat.sym)?;

        let mut g_obs = vec![0.0_f64; n];
        let mut w_obs = vec![0.0_f64; n];
        let mut w_step = vec![0.0_f64; n];
        let mut grad_u = vec![0.0_f64; m];
        let mut neg_grad = vec![0.0_f64; m];
        let mut step_u = vec![0.0_f64; m];
        let mut solve_work = vec![0.0_f64; m];
        let mut u_try = vec![0.0_f64; m];
        let mut zu_try = vec![0.0_f64; n];

        for _iter in 0..60 {
            for i in 0..n {
                let ez = eta_z_opt.as_ref().map(|v| v[i]);
                let d_o = eval_obs_derivs(
                    self.family,
                    self.y[i],
                    self.trials[i],
                    eta_fix[i] + zu[i],
                    eta_d[i],
                    ez,
                    false,
                    false,
                );
                g_obs[i] = d_o.g;
                w_obs[i] = d_o.w;
            }
            grad_u.copy_from_slice(&u);
            for (r, term) in self.terms.iter().enumerate() {
                let zt = &zt_terms[r];
                for (i, &gi) in g_obs.iter().enumerate() {
                    let base = term.u_offset + term.obs_group[i] * term.d;
                    for c in 0..term.d {
                        grad_u[base + c] += zt[(i, c)] * gi;
                    }
                }
            }
            let g_inf = grad_u.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
            if g_inf <= 1e-13 {
                break;
            }
            let use_floor = g_inf > 1e-4;
            for i in 0..n {
                w_step[i] = if use_floor {
                    w_obs[i].max(1e-8)
                } else {
                    w_obs[i]
                };
            }
            for k in 0..m {
                neg_grad[k] = -grad_u[k];
            }

            let mut factored = false;
            for &shift in &[0.0_f64, 1e-4, 1e-2, 1.0, 1e2] {
                scatter_hess(&w_step, shift, &mut lower_vals)?;
                if chol
                    .refactor_values_into(&lower_vals, &mut factor_ws)
                    .is_ok()
                {
                    chol.solve_into(&neg_grad, &mut step_u, &mut solve_work)?;
                    factored = true;
                    break;
                }
            }
            if !factored {
                step_u.copy_from_slice(&neg_grad);
            }
            let step_max = step_u.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
            if step_max > 5.0 {
                let sc = 5.0 / step_max;
                for v in &mut step_u {
                    *v *= sc;
                }
            }
            let slope: f64 = grad_u.iter().zip(step_u.iter()).map(|(&g, &s)| g * s).sum();
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ in 0..25 {
                for k in 0..m {
                    u_try[k] = u[k] + alpha * step_u[k];
                }
                compute_zu(&u_try, &mut zu_try);
                let f_try = eval_f(&u_try, &zu_try);
                if f_try.is_finite()
                    && f_try <= cur_f + 1e-4 * alpha * slope.min(0.0) + 1e-13 * cur_f.abs().max(1.0)
                {
                    u.copy_from_slice(&u_try);
                    zu.copy_from_slice(&zu_try);
                    cur_f = f_try;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        // Evaluate final exact derivatives and refactor exact sparse H at converged mode.
        let mut obs_d = Vec::with_capacity(n);
        for i in 0..n {
            let ez = eta_z_opt.as_ref().map(|v| v[i]);
            let d_o = eval_obs_derivs(
                self.family,
                self.y[i],
                self.trials[i],
                eta_fix[i] + zu[i],
                eta_d[i],
                ez,
                need_grad,
                need_disp,
            );
            w_obs[i] = d_o.w;
            obs_d.push(d_o);
        }
        scatter_hess(&w_obs, 0.0, &mut lower_vals)?;
        chol.refactor_values_into(&lower_vals, &mut factor_ws)?;

        let mut f_mode = 0.5 * u.iter().map(|&v| v * v).sum::<f64>();
        for d_o in &obs_d {
            f_mode += d_o.nll;
        }
        let total_nll = f_mode + 0.5 * chol.log_det()?;
        if total_nll.is_finite() {
            *self.warm_u.lock().unwrap_or_else(PoisonError::into_inner) = u.clone();
        }

        if !need_grad {
            return Ok(GlmmEvalOutput {
                nll: total_nll,
                grad: vec![0.0_f64; self.total_params()],
                u_hat: u,
                obs_beta_grad: Vec::new(),
            });
        }

        // Takahashi selective inverse on filled Cholesky pattern (#131 §4.2).
        chol.selected_inverse_into(&mut selinv, &mut selinv_ws)?;

        // Compute exact observation leverage h_obs[i] = sum_{a,b in C_i} Zt_{i,a} (H^{-1})_{a,b} Zt_{i,b}.
        let mut h_obs = vec![0.0_f64; n];
        let mut obs_active: Vec<(usize, f64)> = Vec::new();
        for i in 0..n {
            obs_active.clear();
            for (r, term) in self.terms.iter().enumerate() {
                let zt = &zt_terms[r];
                let base = term.u_offset + term.obs_group[i] * term.d;
                for c in 0..term.d {
                    obs_active.push((base + c, zt[(i, c)]));
                }
            }
            let mut h_i = 0.0_f64;
            for &(a, va) in &obs_active {
                for &(b, vb) in &obs_active {
                    let hinv_ab = selinv.get(a, b).ok_or_else(|| {
                        SoError::NumericalInstability(format!(
                            "SparseSelInv missing clique entry ({a}, {b}) at obs {i}"
                        ))
                    })?;
                    h_i += va * hinv_ab * vb;
                }
            }
            h_obs[i] = h_i;
        }
        let _ = &pat.obs_cols;

        // ONE sparse adjoint solve: H s_adj = 0.5 * Z_tilde^T (h_obs o t), zeta = Z_tilde s_adj.
        let mut v_rhs = vec![0.0_f64; m];
        for (r, term) in self.terms.iter().enumerate() {
            let zt = &zt_terms[r];
            for i in 0..n {
                let hti = 0.5 * h_obs[i] * obs_d[i].t;
                let base = term.u_offset + term.obs_group[i] * term.d;
                for c in 0..term.d {
                    v_rhs[base + c] += zt[(i, c)] * hti;
                }
            }
        }
        let mut s_adj = vec![0.0_f64; m];
        chol.solve_into(&v_rhs, &mut s_adj, &mut solve_work)?;
        let mut zeta = vec![0.0_f64; n];
        compute_zu(&s_adj, &mut zeta);

        // Modified observation scores.
        let mut r_mod = Vec::with_capacity(n);
        let mut zi_mod = Vec::with_capacity(if need_zi { n } else { 0 });
        let mut disp_mod = Vec::with_capacity(if need_disp { n } else { 0 });
        for i in 0..n {
            let d_o = &obs_d[i];
            r_mod.push(d_o.g + 0.5 * h_obs[i] * d_o.t - d_o.w * zeta[i]);
            if need_zi {
                zi_mod.push(d_o.g_z + 0.5 * h_obs[i] * d_o.t_eez - d_o.w_ez * zeta[i]);
            }
            if need_disp {
                disp_mod.push(d_o.g_d + 0.5 * h_obs[i] * d_o.t_eed - d_o.w_ed * zeta[i]);
            }
        }

        let mut grad = vec![0.0_f64; self.total_params()];
        let g_beta = mat_vec_mul(self.x.transpose(), &r_mod)?;
        grad[..self.p_fixed].copy_from_slice(&g_beta);

        // Exact G_{Lambda, r} for every crossed/nested random term r using selinv clique entries!
        for term in &self.terms {
            let q_r = term.q;
            let d_r = term.d;
            let mut g_lam_r = Mat::zeros(q_r, d_r);
            for i in 0..n {
                let g_id = term.obs_group[i];
                let base_r = term.u_offset + g_id * d_r;
                let rm = r_mod[i];
                let gi = obs_d[i].g;
                let wi = obs_d[i].w;

                // Precompute row vector sum_{c in C_i} Zt_{i,c} (H^{-1})_{c, base_r + b} for b in 0..d_r.
                obs_active.clear();
                for (r2, term2) in self.terms.iter().enumerate() {
                    let zt2 = &zt_terms[r2];
                    let base2 = term2.u_offset + term2.obs_group[i] * term2.d;
                    for c2 in 0..term2.d {
                        obs_active.push((base2 + c2, zt2[(i, c2)]));
                    }
                }
                for b in 0..d_r {
                    let col_b = base_r + b;
                    let mut tr_b = 0.0_f64;
                    for &(col_c, vc) in &obs_active {
                        if let Some(hinv_cb) = selinv.get(col_c, col_b) {
                            tr_b += vc * hinv_cb;
                        }
                    }
                    let u_b = u[col_b];
                    let s_b = s_adj[col_b];
                    for a in 0..q_r {
                        let z_ia = term.z_full[(i, a)];
                        g_lam_r[(a, b)] += z_ia * (rm * u_b - gi * s_b + wi * tr_b);
                    }
                }
            }
            let th_r = &theta[term.theta_offset..term.theta_offset + term.theta_len];
            let g_th_r = term.cov_structure.contract_grad(
                q_r,
                th_r,
                term.time_coords.as_deref(),
                g_lam_r.as_ref(),
            )?;
            let off = self.p_fixed + term.theta_offset;
            grad[off..off + term.theta_len].copy_from_slice(&g_th_r);
        }

        if let Some(zx) = self.zi_x {
            let g_zi = mat_vec_mul(zx.transpose(), &zi_mod)?;
            let off = self.p_fixed + self.p_theta;
            grad[off..off + self.p_zi].copy_from_slice(&g_zi);
        }
        if let Some(ref dx) = self.disp_x {
            let g_disp = mat_vec_mul(dx.as_ref().transpose(), &disp_mod)?;
            let off = self.p_fixed + self.p_theta + self.p_zi;
            grad[off..off + self.p_disp].copy_from_slice(&g_disp);
        }

        Ok(GlmmEvalOutput {
            nll: total_nll,
            grad,
            u_hat: u,
            obs_beta_grad: r_mod,
        })
    }
}

impl ScalarObjective for GlmmProblem<'_> {
    fn value(&self, psi: &[f64]) -> SoResult<f64> {
        let out = self.eval(psi, false)?;
        if !out.nll.is_finite() {
            return Err(SoError::NumericalInstability(
                "GlmmModel marginal NLL became non-finite".to_owned(),
            ));
        }
        Ok(out.nll)
    }
}

impl DiffObjective for GlmmProblem<'_> {
    fn value_and_grad(&self, psi: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let out = self.eval(psi, true)?;
        if !out.nll.is_finite() || out.grad.iter().any(|g| !g.is_finite()) {
            return Err(SoError::NumericalInstability(
                "GlmmModel marginal NLL or analytic gradient became non-finite".to_owned(),
            ));
        }
        grad.copy_from_slice(&out.grad);
        Ok(out.nll)
    }
}

/// Compute outer Hessian at `psi` via central finite differences of the **exact analytic gradient**
/// (requires only `2 * d_psi` gradient evaluations instead of `O(d_psi^2)` scalar evaluations).
fn outer_hessian_from_analytic_grad(prob: &GlmmProblem<'_>, psi: &[f64]) -> SoResult<Mat<f64>> {
    let k = psi.len();
    let h = 1e-5_f64;
    let mut hess = Mat::zeros(k, k);
    let mut trial = psi.to_vec();
    let mut g_plus = vec![0.0_f64; k];
    let mut g_minus = vec![0.0_f64; k];

    for j in 0..k {
        let step = h * (1.0 + psi[j].abs());
        let orig = trial[j];
        trial[j] = orig + step;
        let _ = prob.value_and_grad(&trial, &mut g_plus)?;
        trial[j] = orig - step;
        let _ = prob.value_and_grad(&trial, &mut g_minus)?;
        trial[j] = orig;
        let inv_2h = 0.5 / step;
        for i in 0..k {
            hess[(i, j)] = (g_plus[i] - g_minus[i]) * inv_2h;
        }
    }
    symmetrize(&mut hess)?;
    Ok(hess)
}

/// Build sensible warm-start parameters $(\beta_0, \theta_0, \gamma_{\text{zi}, 0}, \delta_{\text{disp}, 0})$
/// in standardized fixed-effect coordinates.
fn build_glmm_warm_start(prob: &GlmmProblem<'_>, x_std: MatRef<'_, f64>, y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let p = prob.p_fixed;
    let mut psi0 = Vec::with_capacity(prob.total_params());

    // 1. Fixed effects warm start via pooled GLM (where available) or intercept mean.
    let beta0 = match prob.family {
        GlmmFamily::Gaussian => GlmModel::fit(x_std, y, &GlmConfig::new(GlmFamily::Gaussian), None)
            .map(|f| f.coefficients)
            .ok(),
        GlmmFamily::Binomial => GlmModel::fit(x_std, y, &GlmConfig::new(GlmFamily::Binomial), None)
            .map(|f| f.coefficients)
            .ok(),
        GlmmFamily::Poisson | GlmmFamily::NegBin2 | GlmmFamily::NegBin1 => {
            GlmModel::fit(x_std, y, &GlmConfig::new(GlmFamily::Poisson), None)
                .map(|f| f.coefficients)
                .ok()
        }
        GlmmFamily::Gamma => GlmModel::fit(
            x_std,
            y,
            &GlmConfig::new(GlmFamily::Gamma).with_link(GlmLink::Log),
            None,
        )
        .map(|f| f.coefficients)
        .ok(),
        GlmmFamily::Beta => {
            let y_logit: Vec<f64> = y
                .iter()
                .map(|&yi| {
                    let yc = yi.clamp(1e-6, 1.0 - 1e-6);
                    (yc / (1.0 - yc)).ln()
                })
                .collect();
            GlmModel::fit(x_std, &y_logit, &GlmConfig::new(GlmFamily::Gaussian), None)
                .map(|f| f.coefficients)
                .ok()
        }
    };
    if let Some(b) = beta0 {
        psi0.extend_from_slice(&b);
    } else {
        psi0.extend(std::iter::repeat_n(0.0, p));
    }

    // 2. Covariance parameters.
    for term in &prob.terms {
        psi0.extend(term.cov_structure.default_init_theta(term.q));
    }

    // 3. Zero-inflation parameters (mild negative intercept logit(-1.5) ~ 0.18).
    for j in 0..prob.p_zi {
        psi0.push(if j == 0 { -1.5 } else { 0.0 });
    }

    // 4. Dispersion parameters.
    if prob.p_disp > 0 {
        let init_d0 = match prob.family {
            GlmmFamily::Gaussian => {
                let mean = y.iter().sum::<f64>() / (n as f64);
                let var = y.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n.max(1) as f64);
                (var.sqrt().max(1e-2)).ln().clamp(-4.0, 4.0)
            }
            GlmmFamily::NegBin2 => 0.5_f64,
            GlmmFamily::NegBin1 => 0.0_f64,
            GlmmFamily::Gamma => -0.5_f64,
            GlmmFamily::Beta => 1.5_f64,
            _ => 0.0_f64,
        };
        for j in 0..prob.p_disp {
            psi0.push(if j == 0 { init_d0 } else { 0.0 });
        }
    }

    psi0
}

fn build_glmm_bounds(prob: &GlmmProblem<'_>) -> SoResult<Bounds> {
    let mut pairs = vec![(None, None); prob.p_fixed];
    for term in &prob.terms {
        pairs.extend(term.cov_structure.default_bounds(term.q));
    }
    for _ in 0..prob.p_zi {
        pairs.push((Some(-15.0), Some(15.0)));
    }
    for _ in 0..prob.p_disp {
        pairs.push((Some(-10.0), Some(10.0)));
    }
    Bounds::new(pairs)
}

// ============================================================================
// 5. GlmmModel Public API (`fit`, `fit_spec`, `eval_nll_and_grad_spec`)
// ============================================================================

/// Generalized Linear Mixed Model estimator (`glmmTMB` / `MixedModels.jl` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlmmModel;

impl GlmmModel {
    /// Fit a random-intercept GLMM using `n_agq` quadrature points (100% 0.8.1 backwards-compatible,
    /// now powered by exact whitened-mode analytic Laplace/AGHQ gradients).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `n_agq == 0`, inputs are invalid, or fewer than 2 groups exist.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[usize],
        family: GlmmFamily,
        n_agq: usize,
        config: &GlmmConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<GlmmFit> {
        if n_agq == 0 {
            return Err(SoError::InvalidInput(
                "GlmmModel::fit requires n_agq >= 1 (1 = Laplace, >= 3 = AGQ)".to_owned(),
            ));
        }
        let n = x.nrows();
        let z_ones = Mat::from_fn(n, 1, |_, _| 1.0);
        let term = GlmmRandomTerm {
            z: z_ones.as_ref(),
            groups,
            cov_structure: RandomCovStructure::Unstructured,
            time_coords: None,
        };
        let approx = if n_agq == 1 {
            GlmmApprox::Laplace
        } else {
            GlmmApprox::Aghq { n_agq }
        };
        let spec = GlmmSpec {
            family,
            approx,
            config: config.clone(),
            col_names: col_names.map(ToOwned::to_owned),
        };
        Self::fit_spec(x, y, &[term], None, None, None, None, &spec)
    }

    /// Fit a full `glmmTMB`-grade GLMM with arbitrary single or crossed/nested [`GlmmRandomTerm`]s,
    /// structured covariances, optional Binomial `trials`, `offset`, `zi_x` (`ziformula`),
    /// `disp_x` (`dispformula`), and exact analytic Laplace or AGHQ gradients.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid specs, dimension mismatch, non-finite inputs, or optimization failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "full glmmTMB specification surface"
    )]
    pub fn fit_spec(
        x: MatRef<'_, f64>,
        y: &[f64],
        random_terms: &[GlmmRandomTerm<'_>],
        trials: Option<&[f64]>,
        offset: Option<&[f64]>,
        zi_x: Option<MatRef<'_, f64>>,
        disp_x: Option<MatRef<'_, f64>>,
        spec: &GlmmSpec,
    ) -> SoResult<GlmmFit> {
        let (n, p) = validate_xy("GlmmModel::fit_spec", x, y)?;
        if crate::utils::factor_equilibrated_qr_mat(x, n)?.0.rank() < p {
            return Err(SoError::SingularMatrix(
                "GlmmModel::fit_spec: design matrix is rank-deficient".to_owned(),
            ));
        }
        spec.validate()?;
        let names = resolve_col_names(p, spec.col_names.as_deref())?;

        // Standardize fixed-effect columns internally for O(1) L-BFGS-B conditioning.
        let (x_std, jx, _) = crate::utils::standardize_design(x)?;
        let prob = GlmmProblem::build(
            x_std.as_ref(),
            y,
            random_terms,
            spec.family,
            spec.approx,
            trials,
            offset,
            zi_x,
            disp_x,
        )?;
        let x0 = build_glmm_warm_start(&prob, x_std.as_ref(), y);
        let bounds = build_glmm_bounds(&prob)?;
        let lbfgs_cfg = LbfgsConfig {
            optim: spec.config.optim.clone(),
            ..LbfgsConfig::default()
        };

        let res = minimize_lbfgs_b(&prob, &x0, &bounds, &lbfgs_cfg)?;
        let best_x = res.x;
        let eval_final = prob.eval(&best_x, true)?;
        let log_likelihood = -eval_final.nll;
        let (beta_std, theta_hat, zi_hat, disp_hat) = prob.slice_params(&best_x);
        let beta = mat_vec_mul(jx.as_ref(), beta_std)?;

        // Outer Hessian via exact analytic gradient central differences -> vcov in original units.
        let k_tot = prob.total_params();
        let hess_std = outer_hessian_from_analytic_grad(&prob, &best_x)?;
        let vcov_std = match invert_symmetric_matrix(hess_std.as_ref()) {
            Ok(v) => v,
            Err(_) => {
                // Boundary variance component fallback: PSD pseudoinverse of Hessian.
                let eig = SymEigSolver::factor_with_par(hess_std.as_ref(), Par::Seq)?;
                let (mut pinv, _) = eig.psd_pinv_with_rank(1e-10)?;
                symmetrize(&mut pinv)?;
                pinv
            }
        };

        let mut j_full = Mat::zeros(k_tot, k_tot);
        for i in 0..p {
            for j in 0..p {
                j_full[(i, j)] = jx[(i, j)];
            }
        }
        for i in p..k_tot {
            j_full[(i, i)] = 1.0;
        }
        let vcov = crate::utils::transform_vcov(j_full.as_ref(), vcov_std.as_ref())?;
        let std_errors = std_errors_from_vcov(vcov.as_ref())[..p].to_vec();
        let (z_values, p_values, conf_int) =
            normal_inference(&beta, &std_errors, spec.config.alpha)?;

        // Extract term-0 random covariance, factor, BLUPs, and all-term covariances.
        let term0 = &prob.terms[0];
        let th0 = &theta_hat[term0.theta_offset..term0.theta_offset + term0.theta_len];
        let lam0 = term0
            .cov_structure
            .build_lambda(term0.q, th0, term0.time_coords.as_deref())?;
        let mut random_cov = mat_mul_t(lam0.as_ref(), lam0.as_ref())?;
        symmetrize(&mut random_cov)?;
        let tau2 = random_cov[(0, 0)].max(0.0);
        let tau = tau2.sqrt();

        let mut term_random_covs = Vec::with_capacity(prob.terms.len());
        let mut eta_re = vec![0.0_f64; n];
        let mut blups_mat = Mat::zeros(term0.group_ids.len(), term0.q);
        let mut blups_lead = Vec::with_capacity(term0.group_ids.len());

        for (r, term) in prob.terms.iter().enumerate() {
            let th_r = &theta_hat[term.theta_offset..term.theta_offset + term.theta_len];
            let lam_r =
                term.cov_structure
                    .build_lambda(term.q, th_r, term.time_coords.as_deref())?;
            let cov_r = term
                .cov_structure
                .build_cov(term.q, th_r, term.time_coords.as_deref())?;
            term_random_covs.push(mat_to_row_major(cov_r.as_ref()));

            for (g_idx, rows) in term.group_rows.iter().enumerate() {
                let u_slice = &eval_final.u_hat
                    [term.u_offset + g_idx * term.d..term.u_offset + (g_idx + 1) * term.d];
                let b_g = mat_vec_mul(lam_r.as_ref(), u_slice)?;
                if r == 0 {
                    blups_lead.push(b_g[0]);
                    for k in 0..term.q {
                        blups_mat[(g_idx, k)] = b_g[k];
                    }
                }
                for &i in rows {
                    let mut zb = 0.0_f64;
                    for k in 0..term.q {
                        zb += term.z_full[(i, k)] * b_g[k];
                    }
                    eta_re[i] += zb;
                }
            }
        }

        let link = spec.family.default_link();
        let mut eta_fix = prob.offset.clone();
        mat_vec_update(1.0, &mut eta_fix, 1.0, x, &beta)?;
        let fitted_fixed: Vec<f64> = eta_fix.iter().map(|&e| link.inv_link(e)).collect();
        let mut fitted_conditional: Vec<f64> = eta_fix
            .iter()
            .zip(eta_re.iter())
            .map(|(&ef, &er)| link.inv_link(ef + er))
            .collect();
        if let Some(zx) = zi_x {
            let eta_z = mat_vec_mul(zx, zi_hat)?;
            for (m, &ez) in fitted_conditional.iter_mut().zip(eta_z.iter()) {
                *m *= expit(-ez);
            }
        }

        // Unit-level score influence contributions -vcov_beta * (x_i * r_mod_i) for to_estimate_vec.
        let vcov_beta = vcov.as_ref().submatrix(0, 0, p, p).map_err(map_error)?;
        let x_vcov = mat_mul(x, vcov_beta)?;
        let unit_influence = Some(Mat::from_fn(n, p, |i, j| {
            -x_vcov[(i, j)] * eval_final.obs_beta_grad[i]
        }));

        let n_params = k_tot as f64;
        let aic = -2.0 * log_likelihood + 2.0 * n_params;
        let bic = -2.0 * log_likelihood + (n as f64).ln() * n_params;

        Ok(GlmmFit {
            family: spec.family,
            n_agq: spec.approx.n_agq(),
            beta,
            tau,
            tau2,
            blups: blups_lead,
            group_ids: term0.group_ids.clone(),
            vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            log_likelihood,
            aic,
            bic,
            n_obs: n,
            n_groups: term0.group_ids.len(),
            converged: res.converged,
            iterations: res.iterations,
            col_names: names,
            approx: spec.approx,
            link,
            cov_structure: term0.cov_structure,
            random_cov,
            random_cov_factor: lam0,
            term_random_covs,
            theta: theta_hat.to_vec(),
            blups_mat,
            zi_beta: (!zi_hat.is_empty()).then(|| zi_hat.to_vec()),
            disp_beta: (!disp_hat.is_empty()).then(|| disp_hat.to_vec()),
            fitted_fixed,
            fitted_conditional,
            unit_influence,
        })
    }

    /// Evaluate the exact whitened marginal negative log-likelihood and exact analytic gradient
    /// $\nabla_\psi \mathcal{J}(\psi)$ at an arbitrary parameter vector `psi = [beta, theta, zi, disp]`
    /// (for exact finite-difference verification and custom optimization workflows).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or dimension mismatch.
    #[allow(
        clippy::too_many_arguments,
        reason = "diagnostic evaluation of exact GLMM marginal NLL and gradient"
    )]
    pub fn eval_nll_and_grad_spec(
        x: MatRef<'_, f64>,
        y: &[f64],
        random_terms: &[GlmmRandomTerm<'_>],
        family: GlmmFamily,
        approx: GlmmApprox,
        trials: Option<&[f64]>,
        offset: Option<&[f64]>,
        zi_x: Option<MatRef<'_, f64>>,
        disp_x: Option<MatRef<'_, f64>>,
        psi: &[f64],
    ) -> SoResult<(f64, Vec<f64>)> {
        let prob = GlmmProblem::build(
            x,
            y,
            random_terms,
            family,
            approx,
            trials,
            offset,
            zi_x,
            disp_x,
        )?;
        if psi.len() != prob.total_params() {
            return Err(SoError::DimensionMismatch {
                context: "GlmmModel::eval_nll_and_grad_spec psi".to_owned(),
                expected: prob.total_params(),
                actual: psi.len(),
            });
        }
        validate_finite_slice("psi", psi)?;
        let out = prob.eval(psi, true)?;
        Ok((out.nll, out.grad))
    }
}
