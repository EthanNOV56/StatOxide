//! High-Dimensional Fixed-Effects Generalized Linear Models (`FeGlmModel`),
//! Poisson Pseudo-Maximum Likelihood (`FePoissonModel`), and Negative Binomial NB2
//! (`FeNegBinModel`) with two-stage Correia–Guimarães–Zylkin (2020) separation detection.
//!
//! Implements ADR-007 §1:
//! - Full ADR-005 typed `Weights` (`Uniform`, `Frequency`, `Analytic`, `Sampling`) and
//!   `MissingPolicy` (`Raise`, `Omit`; refusing `Propagate` and unconditional `±Inf`).
//! - Stage 1 $O(N G + \sum_g K_g)$ boundary-FE + unified `(rem_count, xor_row)` 2-core XOR
//!   singleton cascade coupled with Stage 2 CGZ (2020) iterative ReLU linear-cone separation
//!   detection (`SeparationCheck::{None, FeOnly, FeAndReLu}`) using zero external LP crates.
//! - Subspace-consistent $t = 0$ initialization and concentrated FWL IRLS using
//!   [`HdfeResult::demean_active_with_weights`] (zero inner $\alpha$ solve, zero per-iteration
//!   re-hashing or re-peeling), condition-guarded equilibrated Cholesky with column-equilibrated
//!   `ColPivQrSolver` fallback, monotone deviance step-halving, and triple stopping criterion.
//! - Exact Expected Fisher Information (EIM) bread and sandwich covariance via
//!   `compute_panel_vcov_weighted` (`Homoskedastic`, `HC0`, `HC1`, `OneWayCluster`,
//!   `MultiWayCluster`, `DriscollKraay`, `Hac`) with all ADR-007 §1.1 mandatory refusals,
//!   refit-free `.recompute_vcov()` / `.with_vcov()`, and [`TabularFit`] integration.
//! - `FeNegBinModel` Step-0 overdispersion boundary score test ($S_0 \le 0 \implies$ clean
//!   Poisson boundary), alternating profile MLE reusing `so_reg::nb2_loglik_and_derivs`,
//!   and Lawless (1987) Fisher-orthogonal covariance.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    CoefficientRow, ConfInt, FitDiagnostics, HypothesisTest, MissingPolicy, SoError, SoResult,
    SummaryTable, TableView, TabularFit, VcovKind, WeightKind, Weights, validate_finite_slice,
    validate_positive,
};
use so_formula::{DualDesignEval, Factor, Formula, FormulaEncoding};
use so_infer::{HypothesisTarget, PredictScale, SingleIndexDesign, SingleIndexPredictor};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, HdfeResult, HdfeSlopeSpec, HdfeSpec, L2NormAccumulator,
    Mat, MatRef, SvdSolver, col_ref_from_slice, col_to_vec, gram_xtx, mat_vec_mul,
    validate_finite_mat,
};
use so_reg::{GlmFamily, GlmLink, ScaleMethod, nb2_loglik_and_derivs};

use crate::panel::{DefaultSingleIndexProxy, PanelVcovSpec, reject_absorbed_fe_slope_var};
use crate::utils::{
    CoefTableInput, SandwichInputs, build_summary_table, compute_panel_vcov_weighted,
    equilibrate_active_weights_for_panel, exact_pow2_scale, normal_inference, resolve_col_names,
    serde_mat, std_errors_from_vcov, symmetrize, t_inference, validate_alpha,
    validate_panel_vcov_for_absorbed_fe, validate_panel_vcov_for_weights, wald_linear_test,
};

const DEFAULT_FEGLM_TOL: f64 = 1e-9;
const DEFAULT_FEGLM_MAX_ITER: usize = 50;
const DEFAULT_FEGLM_HDFE_TOL: f64 = 1e-11;
const DEFAULT_FEGLM_HDFE_MAX_ITER: usize = 10_000;
const CGZ_EPS_SEP: f64 = 1e-5;
const CGZ_PENALTY_K: f64 = 1e10;
const CGZ_MAX_ITER: usize = 100;
const CGZ_HDFE_TOL: f64 = 1e-12;
const NB2_PHI_MIN: f64 = -28.0;
const NB2_PHI_MAX: f64 = 12.0;
const SLOPE_SEP_ETA_THRESHOLD: f64 = 30.0;
const SLOPE_SEP_SIGMA_RATIO_THRESHOLD: f64 = 1e-3;
const FE_ABSORBED_COL_NORM_TOL: f64 = 1e-9;
const MAX_DIRECT_LUT_SPAN: usize = 2_097_152;

const fn default_feglm_missing() -> MissingPolicy {
    MissingPolicy::Raise
}

/// Separation detection strategy for nonlinear HDFE GLM estimators (ADR-007 §1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SeparationCheck {
    /// Disable separation detection (still applies 2-core singleton pruning if enabled).
    None,
    /// Stage 1 exact boundary-FE peeling coupled with 2-core XOR singleton pruning.
    FeOnly,
    /// Stage 1 boundary-FE peeling plus Stage 2 Correia–Guimarães–Zylkin (2020) iterative
    /// ReLU linear-cone separation detection for log-link count models (default).
    #[default]
    FeAndReLu,
}

/// Configuration for [`FeGlmModel`], [`FePoissonModel`], and [`FeNegBinModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeGlmConfig {
    /// Exponential-dispersion or quasi-likelihood GLM family (default `GlmFamily::Poisson`).
    pub family: GlmFamily,
    /// Optional link function (`None` selects `family.default_link()`).
    pub link: Option<GlmLink>,
    /// Optional fixed offset vector $o_i$ added to the linear predictor $\eta_i = X_i \beta + (D\alpha)_i + o_i$.
    pub offset: Option<Vec<f64>>,
    /// Dispersion scale estimation rule (default `ScaleMethod::Auto`).
    pub scale_method: ScaleMethod,
    /// Covariance estimator specification (default `PanelVcovSpec::Homoskedastic`).
    pub vcov: PanelVcovSpec,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; refuses `Propagate`).
    #[serde(default = "default_feglm_missing")]
    pub missing: MissingPolicy,
    /// Iteratively prune singleton fixed-effect observations via 2-core XOR peeling (default `true`).
    pub drop_singletons: bool,
    /// Separation detection strategy (default `SeparationCheck::FeAndReLu`).
    pub separation_check: SeparationCheck,
    /// Exclude fixed effects strictly nested inside clustering dimensions from cluster SSC DoF (default `true`).
    pub nested_fe_dof_adjust: bool,
    /// IRLS / profile-MLE convergence tolerance (default `1e-9`).
    pub tol: f64,
    /// Maximum IRLS (and outer NB2 profile) iterations (default `50`).
    pub max_iter: usize,
    /// Upper bound on inner HDFE CG tolerance (`min(hdfe_tol, 1e-11, 0.01 * tol)`; default `1e-11`).
    pub hdfe_tol: f64,
    /// Maximum inner HDFE CG iterations per column (default `10_000`).
    pub hdfe_max_iter: usize,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional explicit predictor column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for FeGlmConfig {
    fn default() -> Self {
        Self {
            family: GlmFamily::Poisson,
            link: None,
            offset: None,
            scale_method: ScaleMethod::Auto,
            vcov: PanelVcovSpec::Homoskedastic,
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
            drop_singletons: true,
            separation_check: SeparationCheck::FeAndReLu,
            nested_fe_dof_adjust: true,
            tol: DEFAULT_FEGLM_TOL,
            max_iter: DEFAULT_FEGLM_MAX_ITER,
            hdfe_tol: DEFAULT_FEGLM_HDFE_TOL,
            hdfe_max_iter: DEFAULT_FEGLM_HDFE_MAX_ITER,
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl FeGlmConfig {
    /// Create a default configuration for the given [`GlmFamily`].
    #[must_use]
    pub fn new(family: GlmFamily) -> Self {
        Self {
            family,
            ..Self::default()
        }
    }

    /// Set an explicit link function.
    #[must_use]
    pub fn with_link(mut self, link: GlmLink) -> Self {
        self.link = Some(link);
        self
    }

    /// Attach a fixed linear-predictor offset vector.
    #[must_use]
    pub fn with_offset(mut self, offset: Vec<f64>) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Set the dispersion scale method.
    #[must_use]
    pub fn with_scale_method(mut self, scale_method: ScaleMethod) -> Self {
        self.scale_method = scale_method;
        self
    }

    /// Set the covariance estimator specification.
    #[must_use]
    pub fn with_vcov(mut self, vcov: PanelVcovSpec) -> Self {
        self.vcov = vcov;
        self
    }

    /// Set typed observation weights.
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set missing-data handling policy (`Raise` or `Omit`).
    #[must_use]
    pub fn with_missing(mut self, missing: MissingPolicy) -> Self {
        self.missing = missing;
        self
    }

    /// Enable or disable 2-core singleton pruning.
    #[must_use]
    pub fn with_drop_singletons(mut self, drop_singletons: bool) -> Self {
        self.drop_singletons = drop_singletons;
        self
    }

    /// Set separation detection strategy.
    #[must_use]
    pub fn with_separation_check(mut self, separation_check: SeparationCheck) -> Self {
        self.separation_check = separation_check;
        self
    }

    /// Configure nested-FE cluster DoF adjustment.
    #[must_use]
    pub fn with_nested_fe_dof_adjust(mut self, nested_fe_dof_adjust: bool) -> Self {
        self.nested_fe_dof_adjust = nested_fe_dof_adjust;
        self
    }

    /// Set IRLS convergence tolerance.
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Set maximum IRLS iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set confidence-interval significance level `alpha`.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set explicit predictor column names.
    #[must_use]
    pub fn with_col_names(mut self, col_names: Vec<String>) -> Self {
        self.col_names = Some(col_names);
        self
    }

    fn resolve_link(&self) -> GlmLink {
        self.link.unwrap_or_else(|| self.family.default_link())
    }

    fn is_fixed_dispersion(&self) -> bool {
        match self.scale_method {
            ScaleMethod::Auto => self.family.has_unit_dispersion(),
            ScaleMethod::Fixed(_) => true,
            ScaleMethod::Pearson | ScaleMethod::Deviance => false,
        }
    }

    fn inner_cg_tol(&self) -> f64 {
        self.hdfe_tol.min(1e-12).min(1e-3 * self.tol)
    }

    fn validate_core(&self, context: &str) -> SoResult<GlmLink> {
        self.missing.validate_for_estimation(context)?;
        self.family.validate()?;
        let link = self.resolve_link();
        link.validate()?;
        if let ScaleMethod::Fixed(s) = self.scale_method {
            validate_positive("ScaleMethod::Fixed", s)?;
        }
        validate_positive("FeGlmConfig::tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FeGlmConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("FeGlmConfig::hdfe_tol", self.hdfe_tol)?;
        if self.hdfe_max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FeGlmConfig::hdfe_max_iter must be at least 1".to_owned(),
            ));
        }
        validate_alpha(self.alpha)?;
        Ok(link)
    }
}

/// Retained converged EIM state enabling refit-free [`FeGlmFit::recompute_vcov`] and
/// [`FeGlmFit::with_vcov`].
#[derive(Debug, Clone)]
struct FeGlmVcovState {
    bread: Mat<f64>,
    scores: Mat<f64>,
    hat_diag: Option<Vec<f64>>,
    active_weights_norm: Option<Vec<f64>>,
    weight_kind: WeightKind,
    scale_eq: f64,
    is_fixed_dispersion: bool,
    has_zero_weight: bool,
    has_interior_drop_for_hac: bool,
    n_eff: f64,
    rank: usize,
    absorbed_dof: usize,
    df_resid: f64,
    nested_fe_dof_adjust: bool,
    hdfe: Option<HdfeResult>,
}

impl FeGlmVcovState {
    fn compute_vcov(&self, active_vcov: &PanelVcovSpec) -> SoResult<(Mat<f64>, Option<f64>)> {
        validate_feglm_vcov_contract(
            active_vcov,
            self.weight_kind,
            self.is_fixed_dispersion,
            self.absorbed_dof,
            self.has_interior_drop_for_hac,
            self.has_zero_weight,
        )?;
        let p = self.bread.nrows();
        if matches!(active_vcov, PanelVcovSpec::Homoskedastic) {
            if !self.scale_eq.is_finite() || self.scale_eq < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Homoskedastic dispersion scale must be finite and non-negative, got {}",
                    self.scale_eq
                )));
            }
            let mut out = Mat::from_fn(p, p, |i, j| self.scale_eq * self.bread[(i, j)]);
            symmetrize(&mut out)?;
            let df_t = if self.is_fixed_dispersion {
                None
            } else {
                Some(self.df_resid)
            };
            return Ok((out, df_t));
        }

        let df_resid_vcov = compute_feglm_vcov_df_resid(
            self.n_eff,
            self.rank,
            self.absorbed_dof,
            self.hdfe.as_ref(),
            active_vcov,
            self.nested_fe_dof_adjust,
        )?;
        let (vcov, df_t_opt) = compute_panel_vcov_weighted(
            &SandwichInputs {
                bread: self.bread.as_ref(),
                scores: self.scores.as_ref(),
                spec: active_vcov,
                df_resid: df_resid_vcov,
                sigma2: Some(self.scale_eq),
                hat_diag: self.hat_diag.as_deref(),
            },
            self.weight_kind,
            self.active_weights_norm.as_deref(),
            self.has_interior_drop_for_hac,
        )?;
        let df_t = if self.is_fixed_dispersion {
            None
        } else {
            Some(df_t_opt.unwrap_or(self.df_resid))
        };
        Ok((vcov, df_t))
    }
}

/// Fitted High-Dimensional Fixed-Effects GLM / PPML result returned by [`FeGlmModel`] and
/// [`FePoissonModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeGlmFit {
    /// Active GLM family.
    pub family: GlmFamily,
    /// Active link function.
    pub link: GlmLink,
    /// Estimated slope coefficients $\hat{\beta} \in \mathbb{R}^p$ (`0.0` for aliased columns).
    pub coefficients: Vec<f64>,
    /// Per-column collinearity mask (`true` when pivoted out with `coef = 0.0`, `se = 0.0`).
    pub aliased: Vec<bool>,
    /// Parameter covariance matrix $\widehat{\operatorname{Cov}}(\hat{\beta}) \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Covariance estimator tag.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$ (`0.0` for aliased columns).
    pub std_errors: Vec<f64>,
    /// Test statistics ($z$-statistics under fixed dispersion, Student-$t$ under estimated dispersion).
    pub statistics: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at coverage `1 - alpha`.
    pub conf_int: Vec<ConfInt>,
    /// Active-sample fitted means $\hat{\mu} = g^{-1}(\hat{\eta})$.
    pub mu: Vec<f64>,
    /// Active-sample fitted linear predictor $\hat{\eta} = X \hat{\beta} + \widehat{D\alpha} + o$.
    pub eta: Vec<f64>,
    /// Active-sample absorbed fixed-effect contribution $\widehat{D\alpha}_i = \hat{\eta}_i - o_i - (X\hat{\beta})_i$.
    pub fe_fitted: Vec<f64>,
    /// Model deviance $D(y_{\mathcal{A}}, \hat{\mu}_{\mathcal{A}})$.
    pub deviance: f64,
    /// Intercept-only null deviance on $\mathcal{A}$ ($\eta_{0,i} = \alpha_0 + o_i$).
    pub null_deviance: f64,
    /// Fixed-effects-only ($p = 0$) null deviance on $\mathcal{A}$.
    pub fe_null_deviance: f64,
    /// Maximized log-likelihood (`NaN` under `Weights::Sampling`).
    pub log_likelihood: f64,
    /// Intercept-only null log-likelihood on $\mathcal{A}$ (`NaN` under `Weights::Sampling`).
    pub ll_null: f64,
    /// Fixed-effects-only ($p = 0$) null log-likelihood on $\mathcal{A}$ (`NaN` under `Weights::Sampling`).
    pub ll_fe_null: f64,
    /// McFadden pseudo-$R^2 = 1 - \ell / \ell_{\text{null}}$.
    pub mcfadden_r2: f64,
    /// Within pseudo-$R^2 = 1 - \ell / \ell_{\text{fe,null}}$.
    pub within_pseudo_r2: f64,
    /// Weighted squared correlation $\operatorname{Cor}_w(y_{\mathcal{A}}, \hat{\mu}_{\mathcal{A}})^2$.
    pub squared_cor: f64,
    /// Pearson chi-squared statistic $\sum_{i \in \mathcal{A}} w_i (y_i - \hat{\mu}_i)^2 / V(\hat{\mu}_i)$.
    pub pearson_chi2: f64,
    /// Dispersion scale $\hat{\phi}$ (`1.0` for fixed unit-dispersion families under `Auto`).
    pub scale: f64,
    /// Whether dispersion scale is fixed ($z$-inference) or estimated (Student-$t$ inference).
    pub is_fixed_dispersion: bool,
    /// Akaike Information Criterion (`NaN` under `Weights::Sampling`).
    pub aic: f64,
    /// Bayesian Information Criterion (`NaN` under `Weights::Sampling`).
    pub bic: f64,
    /// Active-sample signed deviance residuals.
    pub deviance_residuals: Vec<f64>,
    /// Active-sample Pearson residuals.
    pub pearson_residuals: Vec<f64>,
    /// Active-sample working residuals $(y_i - \hat{\mu}_i) / \mu'_i$.
    pub working_residuals: Vec<f64>,
    /// Whether IRLS converged within tolerance.
    pub converged: bool,
    /// Number of IRLS iterations executed.
    pub iterations: usize,
    /// Original input observation count prior to missingness, zero-weight, separation, and singleton pruning.
    pub n_obs_input: usize,
    /// Observation count retained after `MissingPolicy::Omit` (before zero-weight, separation, and singleton pruning).
    pub n_obs_retained: usize,
    /// Final active observation count $n_{\text{act}} = |\mathcal{A}|$.
    pub n_obs: usize,
    /// Effective sample size (`u64`-checked $\sum w_i$ for `Frequency`, `n_obs` otherwise).
    pub n_eff: f64,
    /// Number of observations dropped by Stage 1 / Stage 2 separation detection.
    pub n_separated_dropped: usize,
    /// Sorted original input row indices dropped due to separation.
    pub separated_rows: Vec<usize>,
    /// Number of singleton observations dropped by 2-core XOR peeling.
    pub n_singletons_dropped: usize,
    /// Boolean mask of length `n_obs_input` marking final active rows in $\mathcal{A}$.
    pub active_mask: Vec<bool>,
    /// Numerical rank $r$ of the final concentrated weighted design $(\tilde{W}^\star)^{1/2} \tilde{X}^\star$.
    pub rank: usize,
    /// Absorbed fixed-effect degrees of freedom $K_{\text{fe}} = \operatorname{rank}(D_{\mathcal{A}})$.
    pub absorbed_dof: usize,
    /// Number of distinct active levels per absorbed fixed-effect dimension.
    pub fe_group_counts: Vec<usize>,
    /// Connected components of the primary bipartite FE graph.
    pub connected_components: usize,
    /// Residual degrees of freedom `n_eff - rank - absorbed_dof`.
    pub df_resid: f64,
    /// Degrees of freedom used for Student-$t$ inference (`None` under fixed-dispersion $z$-inference).
    pub df_t: Option<f64>,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Whether interior rows were omitted by `MissingPolicy::Omit`.
    #[serde(default)]
    pub has_interior_omission: bool,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via `fit_formula`.
    pub encoding: Option<FormulaEncoding>,
    /// Retained EIM state for refit-free covariance recomputation.
    #[serde(skip)]
    vcov_state: Option<Arc<FeGlmVcovState>>,
}

impl FeGlmFit {
    fn resolve_active_vcov(&self, vcov: &PanelVcovSpec) -> SoResult<PanelVcovSpec> {
        let len_matches_active = match vcov {
            PanelVcovSpec::OneWayCluster { clusters, .. } => clusters.len() == self.n_obs,
            PanelVcovSpec::MultiWayCluster { clusters, .. } => {
                !clusters.is_empty() && clusters.iter().all(|c| c.len() == self.n_obs)
            }
            PanelVcovSpec::DriscollKraay { time_ids, .. } => time_ids.len() == self.n_obs,
            _ => false,
        };
        if self.n_obs != self.n_obs_input && len_matches_active {
            Ok(vcov.clone())
        } else {
            let active_indices: Vec<usize> = self
                .active_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &keep)| keep.then_some(i))
                .collect();
            vcov.subset(&active_indices, self.n_obs_input)
        }
    }

    fn recompute_vcov_inner(
        &self,
        vcov: &PanelVcovSpec,
    ) -> SoResult<(Mat<f64>, Option<f64>, VcovKind)> {
        if self.has_interior_omission && matches!(vcov, PanelVcovSpec::Hac { .. }) {
            return Err(SoError::InvalidInput(
                "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                    .to_owned(),
            ));
        }
        let state = self.vcov_state.as_deref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "FeGlmFit::recompute_vcov requires retained EIM covariance state".to_owned(),
            )
        })?;
        let active_vcov = self.resolve_active_vcov(vcov)?;
        let (mat, df_t) = state.compute_vcov(&active_vcov)?;
        Ok((mat, df_t, active_vcov.to_vcov_kind()))
    }

    /// Recompute parameter covariance and optional Student-$t$ degrees of freedom `(vcov, df_t)`
    /// under an alternative [`PanelVcovSpec`] without refitting HDFE-IRLS.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if retained state is unavailable, dimensions mismatch, or the
    /// requested `Weights × PanelVcovSpec` / absorbed-FE combination is refused.
    pub fn recompute_vcov(&self, vcov: &PanelVcovSpec) -> SoResult<(Mat<f64>, Option<f64>)> {
        let (mat, df_t, _) = self.recompute_vcov_inner(vcov)?;
        Ok((mat, df_t))
    }

    /// Return a new [`FeGlmFit`] with covariance, standard errors, test statistics, $p$-values,
    /// and confidence intervals recomputed under an alternative [`PanelVcovSpec`] without refitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if retained state is unavailable, dimensions mismatch, or the
    /// requested `Weights × PanelVcovSpec` / absorbed-FE combination is refused.
    pub fn with_vcov(&self, vcov: &PanelVcovSpec) -> SoResult<Self> {
        let (mat, df_t, vcov_kind) = self.recompute_vcov_inner(vcov)?;
        let alpha = self
            .conf_int
            .first()
            .map_or(0.05, |ci| (1.0 - ci.level).clamp(1e-12, 1.0 - 1e-12));
        let mut std_errors = std_errors_from_vcov(mat.as_ref());
        for (se, &is_aliased) in std_errors.iter_mut().zip(self.aliased.iter()) {
            if is_aliased {
                *se = 0.0;
            }
        }
        let (statistics, p_values, conf_int) = match df_t {
            Some(df) => t_inference(&self.coefficients, &std_errors, df, alpha)?,
            None => normal_inference(&self.coefficients, &std_errors, alpha)?,
        };
        let mut updated = self.clone();
        updated.vcov = mat;
        updated.vcov_kind = vcov_kind;
        updated.std_errors = std_errors;
        updated.statistics = statistics;
        updated.p_values = p_values;
        updated.conf_int = conf_int;
        updated.df_t = df_t;
        Ok(updated)
    }

    /// Return standardized [`FitDiagnostics`] including ADR-005 weight and sample lineage.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        let has_ll = self.weight_kind != WeightKind::Sampling && self.log_likelihood.is_finite();
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.rank as f64,
            df_resid: self.df_resid,
            log_likelihood: has_ll.then_some(self.log_likelihood),
            aic: (has_ll && self.aic.is_finite()).then_some(self.aic),
            bic: (has_ll && self.bic.is_finite()).then_some(self.bic),
            r_squared: Some(self.within_pseudo_r2),
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: self.weight_kind,
            n_raw: Some(self.n_obs_input),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_eff),
        }
    }

    /// Linear Wald test of $H_0: R \beta = q$ using the fitted EIM / sandwich covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, or singular restriction block.
    pub fn wald_test(&self, r_mat: MatRef<'_, f64>, q_vec: &[f64]) -> SoResult<HypothesisTest> {
        wald_linear_test(
            &self.coefficients,
            self.vcov.as_ref(),
            r_mat,
            q_vec,
            self.df_t,
        )
    }

    /// Format a structured [`SummaryTable`] of parameter estimates and diagnostics.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut metadata = vec![
            ("Model".to_owned(), self.model_label()),
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Link".to_owned(), format!("{:?}", self.link)),
            (
                "Active Obs".to_owned(),
                format!("{} (input {})", self.n_obs, self.n_obs_input),
            ),
            ("Absorbed FE DoF".to_owned(), self.absorbed_dof.to_string()),
            ("Deviance".to_owned(), format!("{:.4}", self.deviance)),
            (
                "Within Pseudo R2".to_owned(),
                format!("{:.4}", self.within_pseudo_r2),
            ),
            ("Squared Cor".to_owned(), format!("{:.4}", self.squared_cor)),
            ("Covariance".to_owned(), format!("{}", self.vcov_kind)),
        ];
        if self.n_separated_dropped > 0 {
            metadata.push((
                "Separated Dropped".to_owned(),
                self.n_separated_dropped.to_string(),
            ));
        }
        if self.n_singletons_dropped > 0 {
            metadata.push((
                "Singletons Dropped".to_owned(),
                self.n_singletons_dropped.to_string(),
            ));
        }
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.statistics,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let notes = vec![format!(
            "df_resid = {:.1}, iterations = {}, scale = {:.4}",
            self.df_resid, self.iterations, self.scale
        )];
        build_summary_table("HDFE Panel GLM Results", metadata, &coefs, notes)
    }
}

impl TabularFit for FeGlmFit {
    fn model_label(&self) -> String {
        let prefix = if self.absorbed_dof > 0 || !self.fe_group_counts.is_empty() {
            "FE-"
        } else {
            ""
        };
        match (self.family, self.link) {
            (GlmFamily::Poisson, GlmLink::Log) => format!("{prefix}Poisson"),
            (GlmFamily::Binomial, GlmLink::Logit) => format!("{prefix}Logit"),
            (GlmFamily::Binomial, GlmLink::Probit) => format!("{prefix}Probit"),
            (GlmFamily::NegativeBinomial { .. }, GlmLink::Log) => format!("{prefix}NegBin"),
            (GlmFamily::QuasiPoisson, _) => format!("{prefix}Quasi-Poisson"),
            (GlmFamily::QuasiBinomial, _) => format!("{prefix}Quasi-Binomial"),
            _ => format!("{prefix}GLM ({:?})", self.family),
        }
    }

    fn outcome_name(&self) -> Option<String> {
        self.encoding
            .as_ref()
            .and_then(|enc| enc.lhs.as_ref())
            .map(Factor::canonical_name)
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let p = self.coefficients.len();
        (0..p)
            .map(|j| CoefficientRow {
                name: self.col_names[j].clone(),
                estimate: self.coefficients[j],
                std_error: self.std_errors[j],
                statistic: self.statistics[j],
                p_value: self.p_values[j],
                conf_int: self.conf_int[j],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.diagnostics()
    }

    fn absorbed_fixed_effects(&self) -> Vec<(String, usize)> {
        if self.fe_group_counts.is_empty() {
            return Vec::new();
        }
        if let Some(ref enc) = self.encoding
            && enc.fe_specs.len() == self.fe_group_counts.len()
        {
            return enc
                .fe_specs
                .iter()
                .zip(self.fe_group_counts.iter())
                .map(|(fe, &cnt)| (fe.name.clone(), cnt))
                .collect();
        }
        self.fe_group_counts
            .iter()
            .enumerate()
            .map(|(idx, &cnt)| (format!("FE {}", idx + 1), cnt))
            .collect()
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        vec![
            ("Within Pseudo R2".to_owned(), self.within_pseudo_r2),
            ("McFadden R2".to_owned(), self.mcfadden_r2),
            ("Squared Cor".to_owned(), self.squared_cor),
        ]
    }
}

fn validate_feglm_mean_support(family: GlmFamily, mu: f64, eta: f64) -> SoResult<()> {
    match family {
        GlmFamily::Gaussian => Ok(()),
        GlmFamily::Binomial | GlmFamily::QuasiBinomial => {
            if (0.0..=1.0).contains(&mu) {
                Ok(())
            } else {
                Err(SoError::InvalidInput(format!(
                    "FeGlmFit {family:?} response prediction mu = {mu} (at eta = {eta}) lies outside valid probability support [0, 1]"
                )))
            }
        }
        GlmFamily::Gamma
        | GlmFamily::InverseGaussian
        | GlmFamily::Poisson
        | GlmFamily::QuasiPoisson
        | GlmFamily::NegativeBinomial { .. } => {
            if mu > 0.0 {
                Ok(())
            } else {
                Err(SoError::InvalidInput(format!(
                    "FeGlmFit {family:?} response prediction mu = {mu} (at eta = {eta}) lies outside valid positive mean support (0, +inf)"
                )))
            }
        }
        GlmFamily::Tweedie { var_power } => {
            if var_power < 1.0 || mu > 0.0 {
                Ok(())
            } else {
                Err(SoError::InvalidInput(format!(
                    "FeGlmFit Tweedie(var_power={var_power}) response prediction mu = {mu} (at eta = {eta}) lies outside valid positive mean support (0, +inf)"
                )))
            }
        }
    }
}

impl HypothesisTarget for FeGlmFit {
    fn param_names(&self) -> &[String] {
        &self.col_names
    }

    fn params(&self) -> &[f64] {
        &self.coefficients
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }

    fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        self.df_t.filter(|df| df.is_finite() && *df > 0.0)
    }

    fn is_full_rank(&self) -> bool {
        self.rank == self.coefficients.len()
    }
}

impl SingleIndexPredictor for FeGlmFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Response if self.absorbed_dof > 0 => Err(SoError::UnsupportedOperation(
                "FeGlmFit with absorbed fixed effects (absorbed_dof > 0) does not define level predictions on PredictScale::Response because absorbed fixed-effect intercepts are not identified; use PredictScale::Link for within linear-predictor predictions, comparisons, and slopes"
                    .to_owned(),
            )),
            PredictScale::Link => Ok(eta),
            PredictScale::Response => {
                let hd = self.link.inv_link_hyperdual(eta)?;
                validate_feglm_mean_support(self.family, hd.val, eta.val)?;
                Ok(hd)
            }
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }

    fn materialize_dual_design(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<DualDesignEval> {
        reject_absorbed_fe_slope_var(
            "FeGlmFit",
            self.absorbed_dof,
            self.encoding.as_ref(),
            var_name,
        )?;
        DefaultSingleIndexProxy(self).materialize_dual_design(
            newdata,
            var_name,
            missing,
            offset_override,
        )
    }

    fn validate_focal_variable(&self, var_name: &str) -> SoResult<()> {
        reject_absorbed_fe_slope_var(
            "FeGlmFit",
            self.absorbed_dof,
            self.encoding.as_ref(),
            var_name,
        )
    }
}

/// Fitted High-Dimensional Fixed-Effects Negative Binomial (NB2) result returned by
/// [`FeNegBinModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeNegBinFit {
    /// Underlying converged HDFE-GLM fit at the profiled dispersion $\hat{\alpha}$ (or Poisson limit).
    pub glm: FeGlmFit,
    /// Estimated overdispersion parameter $\hat{\alpha} \ge 0$ (`0.0` when `poisson_boundary == true`).
    pub alpha: f64,
    /// Estimated inverse-dispersion parameter $\hat{\theta} = 1 / \hat{\alpha}$ (`f64::INFINITY` at boundary).
    pub theta: f64,
    /// Standard error of $\hat{\theta}$ under Lawless (1987) Fisher orthogonality (`None` at
    /// the Poisson boundary or under `Analytic`/`Sampling` weights).
    pub theta_std_error: Option<f64>,
    /// `true` when the Step-0 overdispersion score $S_0 \le 0$ or profile MLE hit the Poisson limit.
    pub poisson_boundary: bool,
    /// Number of outer alternating profile-MLE iterations executed (`0` on Step-0 boundary exit).
    pub outer_iterations: usize,
}

impl FeNegBinFit {
    /// Recompute slope covariance `(vcov, df_t)` under an alternative [`PanelVcovSpec`] without refitting.
    ///
    /// # Errors
    ///
    /// Propagates any validation or state error from [`FeGlmFit::recompute_vcov`].
    pub fn recompute_vcov(&self, vcov: &PanelVcovSpec) -> SoResult<(Mat<f64>, Option<f64>)> {
        self.glm.recompute_vcov(vcov)
    }

    /// Return a new [`FeNegBinFit`] with updated covariance and inference under `vcov`.
    ///
    /// # Errors
    ///
    /// Propagates any validation or state error from [`FeGlmFit::with_vcov`].
    pub fn with_vcov(&self, vcov: &PanelVcovSpec) -> SoResult<Self> {
        let mut updated = self.clone();
        updated.glm = self.glm.with_vcov(vcov)?;
        Ok(updated)
    }

    /// Return standardized [`FitDiagnostics`].
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        self.glm.diagnostics()
    }

    /// Linear Wald test of $H_0: R \beta = q$ using the fitted Lawless-orthogonal covariance.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`FeGlmFit::wald_test`].
    pub fn wald_test(&self, r_mat: MatRef<'_, f64>, q_vec: &[f64]) -> SoResult<HypothesisTest> {
        self.glm.wald_test(r_mat, q_vec)
    }

    /// Format a structured [`SummaryTable`] including estimated $\hat{\theta}$ / boundary status.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = self.glm.summary();
        tbl.title = "HDFE Panel Negative Binomial (NB2) Results".to_owned();
        if self.poisson_boundary {
            tbl.metadata.push((
                "Overdispersion".to_owned(),
                "Poisson boundary (alpha = 0)".to_owned(),
            ));
        } else {
            tbl.metadata
                .push(("Theta (1/alpha)".to_owned(), format!("{:.6}", self.theta)));
            if let Some(se) = self.theta_std_error {
                tbl.metadata
                    .push(("SE(Theta)".to_owned(), format!("{se:.6}")));
            }
        }
        tbl
    }
}

impl TabularFit for FeNegBinFit {
    fn model_label(&self) -> String {
        if self.glm.absorbed_dof > 0 || !self.glm.fe_group_counts.is_empty() {
            "FE-NegBin".to_owned()
        } else {
            "NegBin".to_owned()
        }
    }

    fn outcome_name(&self) -> Option<String> {
        self.glm.outcome_name()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        self.glm.coefficient_rows()
    }

    fn vcov_kind(&self) -> VcovKind {
        self.glm.vcov_kind
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.glm.fit_diagnostics()
    }

    fn absorbed_fixed_effects(&self) -> Vec<(String, usize)> {
        self.glm.absorbed_fixed_effects()
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        let mut m = self.glm.extra_gof_metrics();
        if !self.poisson_boundary && self.theta.is_finite() {
            m.push(("Theta".to_owned(), self.theta));
        }
        m
    }
}

impl HypothesisTarget for FeNegBinFit {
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
        self.glm.vcov_kind
    }

    fn weight_kind(&self) -> WeightKind {
        self.glm.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        self.glm.residual_df()
    }

    fn is_full_rank(&self) -> bool {
        self.glm.is_full_rank()
    }
}

impl SingleIndexPredictor for FeNegBinFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        if matches!(scale, PredictScale::Response) && self.glm.absorbed_dof > 0 {
            return Err(SoError::UnsupportedOperation(
                "FeNegBinFit with absorbed fixed effects (absorbed_dof > 0) does not define level predictions on PredictScale::Response because absorbed fixed-effect intercepts are not identified; use PredictScale::Link for within linear-predictor predictions, comparisons, and slopes"
                    .to_owned(),
            ));
        }
        self.glm.eval_link_hyperdual(eta, scale)
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.glm.formula_encoding()
    }

    fn materialize_design(
        &self,
        newdata: &TableView<'_>,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<SingleIndexDesign> {
        self.glm
            .materialize_design(newdata, missing, offset_override)
    }

    fn materialize_dual_design(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<DualDesignEval> {
        reject_absorbed_fe_slope_var(
            "FeNegBinFit",
            self.glm.absorbed_dof,
            self.glm.encoding.as_ref(),
            var_name,
        )?;
        DefaultSingleIndexProxy(&self.glm).materialize_dual_design(
            newdata,
            var_name,
            missing,
            offset_override,
        )
    }

    fn validate_focal_variable(&self, var_name: &str) -> SoResult<()> {
        reject_absorbed_fe_slope_var(
            "FeNegBinFit",
            self.glm.absorbed_dof,
            self.glm.encoding.as_ref(),
            var_name,
        )
    }
}

/// Multi-way High-Dimensional Fixed-Effects Generalized Linear Model estimator (`fixest::feglm`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FeGlmModel;

/// Multi-way High-Dimensional Fixed-Effects Poisson / PPML estimator (`fixest::fepois`,
/// Silva & Tenreyro 2006). Accepts arbitrary non-negative real responses $y_i \ge 0$.
#[derive(Debug, Clone, Copy, Default)]
pub struct FePoissonModel;

/// Multi-way High-Dimensional Fixed-Effects Negative Binomial (NB2) profile-MLE estimator
/// (`fixest::fenegbin` / `MASS::glm.nb` with absorbed fixed effects).
#[derive(Debug, Clone, Copy, Default)]
pub struct FeNegBinModel;

impl FeGlmModel {
    /// Fit a multi-way HDFE GLM on response `y`, design matrix `x` (`RowMajor` or `ColMajor`),
    /// and absorbed fixed-effect dimensions `fe_groups`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-finite values (`±Inf`, or `NaN` under `Raise`),
    /// refused `Weights × PanelVcovSpec` / absorbed-FE `HC2..HC4` combinations, slope separation,
    /// rank-0 design, non-positive residual DoF, or IRLS non-convergence.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeGlmConfig,
    ) -> SoResult<FeGlmFit> {
        fit_feglm_entry("FeGlmModel::fit", y, x, fe_groups, config, None)
    }

    /// Fit a multi-way HDFE GLM from a Wilkinson–Rogers formula with fixed effects
    /// (e.g. `"y ~ x1 + x2 | firm + year"`, optional `offset(...)`) against a zero-copy [`TableView`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on formula errors, unsupported clauses (IV/random effects), missing
    /// data policy violations, or estimation failures.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        config: &FeGlmConfig,
    ) -> SoResult<FeGlmFit> {
        fit_feglm_formula_entry("FeGlmModel::fit_formula", formula, table, config)
    }
}

impl FePoissonModel {
    /// Fit a multi-way HDFE Poisson / PPML model (log link, accepting non-negative real $y_i \ge 0$
    /// and rejecting $y_i < 0$).
    ///
    /// # Errors
    ///
    /// Propagates any validation, separation, covariance-refusal, or convergence error.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeGlmConfig,
    ) -> SoResult<FeGlmFit> {
        let mut cfg = config.clone();
        cfg.family = GlmFamily::Poisson;
        cfg.link = Some(GlmLink::Log);
        fit_feglm_entry("FePoissonModel::fit", y, x, fe_groups, &cfg, None)
    }

    /// Fit a multi-way HDFE Poisson / PPML model from a Wilkinson–Rogers formula against a [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates any formula, validation, or estimation error.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        config: &FeGlmConfig,
    ) -> SoResult<FeGlmFit> {
        let mut cfg = config.clone();
        cfg.family = GlmFamily::Poisson;
        cfg.link = Some(GlmLink::Log);
        fit_feglm_formula_entry("FePoissonModel::fit_formula", formula, table, &cfg)
    }
}

impl FeNegBinModel {
    /// Fit a multi-way HDFE Negative Binomial (NB2) model via Step-0 overdispersion boundary
    /// test and alternating profile MLE with Lawless (1987) Fisher-orthogonal covariance.
    ///
    /// # Errors
    ///
    /// Propagates any validation, covariance-refusal, or convergence error.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeGlmConfig,
    ) -> SoResult<FeNegBinFit> {
        fit_fenegbin_entry("FeNegBinModel::fit", y, x, fe_groups, config, None)
    }

    /// Fit a multi-way HDFE Negative Binomial (NB2) model from a Wilkinson–Rogers formula against a [`TableView`].
    ///
    /// # Errors
    ///
    /// Propagates any formula, validation, or estimation error.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        config: &FeGlmConfig,
    ) -> SoResult<FeNegBinFit> {
        fit_fenegbin_formula_entry("FeNegBinModel::fit_formula", formula, table, config)
    }
}

// ============================================================================
// Validation & Sample Lineage Pipeline
// ============================================================================

fn validate_feglm_formula_clauses(parsed: &Formula, caller: &str) -> SoResult<()> {
    if parsed.iv.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: IV formula clauses `| (endog ~ z)` are not supported by HDFE GLM models"
        )));
    }
    if !parsed.random_effects.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: mixed-effects random_effects `( ... | group )` clauses are not supported by HDFE GLM models"
        )));
    }
    Ok(())
}

/// Enforce all ADR-007 §1.1 mandatory `Weights × PanelVcovSpec` and absorbed-FE refusals.
fn validate_feglm_vcov_contract(
    spec: &PanelVcovSpec,
    weight_kind: WeightKind,
    is_fixed_dispersion: bool,
    absorbed_dof: usize,
    has_interior_drop_for_hac: bool,
    has_zero_weight: bool,
) -> SoResult<()> {
    if weight_kind == WeightKind::Analytic
        && is_fixed_dispersion
        && matches!(spec, PanelVcovSpec::Homoskedastic)
    {
        return Err(SoError::InvalidInput(
            "HDFE GLM with Weights::Analytic and fixed dispersion (Binomial/Poisson/NegativeBinomial with ScaleMethod::Auto, or ScaleMethod::Fixed) does not support Homoskedastic covariance because analytic weights are only defined up to a positive scale; use Weights::Frequency for replicate counts, Quasi*/ScaleMethod::Pearson for estimated dispersion, or a sandwich covariance (HC0, HC1, Clustered, DriscollKraay)"
                .to_owned(),
        ));
    }
    validate_panel_vcov_for_weights(
        spec,
        weight_kind,
        has_interior_drop_for_hac,
        has_zero_weight,
    )?;
    validate_panel_vcov_for_absorbed_fe(spec, absorbed_dof)?;
    Ok(())
}

struct PreparedSample {
    n_obs_input: usize,
    n_obs_retained: usize,
    /// Active original row indices (length `n_act`, sorted ascending).
    active_orig_indices: Vec<usize>,
    active_mask: Vec<bool>,
    separated_rows: Vec<usize>,
    n_separated_dropped: usize,
    n_singletons_dropped: usize,
    y_act: Vec<f64>,
    x_act_cols: Vec<Vec<f64>>,
    x_act_mat: Mat<f64>,
    offset_act: Option<Vec<f64>>,
    active_weights_norm: Option<Vec<f64>>,
    weight_scale: f64,
    weight_kind: WeightKind,
    has_zero_weight: bool,
    has_interior_omission: bool,
    has_interior_drop_for_hac: bool,
    n_eff: f64,
    active_vcov: PanelVcovSpec,
    hdfe: Option<HdfeResult>,
    col_names: Vec<String>,
}

fn is_log_count_model(family: GlmFamily, link: GlmLink) -> bool {
    matches!(
        family,
        GlmFamily::Poisson | GlmFamily::QuasiPoisson | GlmFamily::NegativeBinomial { .. }
    ) && matches!(link, GlmLink::Log)
}

fn is_binary_family(family: GlmFamily) -> bool {
    matches!(family, GlmFamily::Binomial | GlmFamily::QuasiBinomial)
}

/// Compact raw FE labels on `n_rows` into contiguous `0..k_init[g]` indices.
fn compact_fe_labels(fe_groups: &[&[usize]], n_rows: usize) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n_dims = fe_groups.len();
    let mut dense = Vec::with_capacity(n_dims);
    let mut counts = Vec::with_capacity(n_dims);
    let lut_cap = n_rows.saturating_mul(2).clamp(65_536, MAX_DIRECT_LUT_SPAN);
    let fits_u32 = u32::try_from(n_rows).is_ok_and(|n| n < u32::MAX);

    for grp in fe_groups {
        let mut min_raw = usize::MAX;
        let mut max_raw = 0usize;
        for &raw in *grp {
            min_raw = min_raw.min(raw);
            max_raw = max_raw.max(raw);
        }
        let span = max_raw.saturating_sub(min_raw);
        let mut ids = Vec::with_capacity(n_rows);
        if fits_u32 && span < lut_cap {
            let mut lut = vec![u32::MAX; span + 1];
            let mut next_id = 0u32;
            for &raw in *grp {
                let slot = &mut lut[raw - min_raw];
                let id = if *slot == u32::MAX {
                    let assigned = next_id;
                    *slot = assigned;
                    next_id += 1;
                    assigned
                } else {
                    *slot
                };
                ids.push(id as usize);
            }
            counts.push(next_id as usize);
        } else {
            let mut map: HashMap<usize, usize> = HashMap::new();
            for &raw in *grp {
                let next_id = map.len();
                let id = *map.entry(raw).or_insert(next_id);
                ids.push(id);
            }
            counts.push(map.len());
        }
        dense.push(ids);
    }
    (dense, counts)
}

/// Subset varying-slope specifications to `indices`.
fn subset_hdfe_slopes(slopes: &[HdfeSlopeSpec], indices: &[usize]) -> Vec<HdfeSlopeSpec> {
    slopes
        .iter()
        .map(|s| HdfeSlopeSpec {
            dim: s.dim,
            include_intercept: s.include_intercept,
            slopes: s
                .slopes
                .iter()
                .map(|col| indices.iter().map(|&i| col[i]).collect())
                .collect(),
        })
        .collect()
}

/// Stage 1 exact boundary-FE + unified `(rem_count, xor_row)` 2-core XOR singleton peeling
/// in $O(N G + \sum_g K_g)$ time.
#[allow(
    clippy::too_many_arguments,
    reason = "coupled monotone Stage-1 boundary-FE and 2-core XOR peeling kernel"
)]
fn run_stage1_boundary_and_singleton_peeling(
    y: &[f64],
    dense_fe: &[Vec<usize>],
    k_counts: &[usize],
    fe_slopes: &[HdfeSlopeSpec],
    freq_weights: Option<&[f64]>,
    active_mask: &mut [bool],
    family: GlmFamily,
    link: GlmLink,
    do_boundary_fe: bool,
    drop_singletons: bool,
    separated_local: &mut Vec<usize>,
    n_singletons_dropped: &mut usize,
) -> SoResult<()> {
    let n = y.len();
    let n_dims = dense_fe.len();
    if n_dims == 0 {
        return Ok(());
    }
    let mut dim_has_intercept = vec![true; n_dims];
    let mut dim_slope_spec: Vec<Option<&HdfeSlopeSpec>> = vec![None; n_dims];
    for s in fe_slopes {
        if s.dim < n_dims {
            dim_has_intercept[s.dim] = s.include_intercept;
            dim_slope_spec[s.dim] = Some(s);
        }
    }
    let row_has_nonzero_slope = |g: usize, row: usize| -> bool {
        if dim_has_intercept[g] {
            return true;
        }
        dim_slope_spec[g].is_some_and(|spec| spec.slopes.iter().any(|col| col[row].abs() > 0.0))
    };

    let check_log_zero = do_boundary_fe && is_log_count_model(family, link);
    let check_binary = do_boundary_fe && is_binary_family(family);
    let check_boundary = check_log_zero || check_binary;
    if !check_boundary && !drop_singletons {
        return Ok(());
    }

    let mut rem_count: Vec<Vec<u64>> = k_counts.iter().map(|&k| vec![0u64; k]).collect();
    let mut xor_row: Vec<Vec<usize>> = k_counts.iter().map(|&k| vec![0usize; k]).collect();
    let mut pos_count: Vec<Vec<usize>> = if check_boundary {
        k_counts.iter().map(|&k| vec![0usize; k]).collect()
    } else {
        Vec::new()
    };
    let mut below_one_count: Vec<Vec<usize>> = if check_binary {
        k_counts.iter().map(|&k| vec![0usize; k]).collect()
    } else {
        Vec::new()
    };

    // Intrusive singly-linked bucket lists for O(1)-amortized boundary-FE level draining.
    let mut head: Vec<Vec<usize>> = if check_boundary {
        k_counts.iter().map(|&k| vec![usize::MAX; k]).collect()
    } else {
        Vec::new()
    };
    let mut next: Vec<Vec<usize>> = if check_boundary {
        vec![vec![usize::MAX; n]; n_dims]
    } else {
        Vec::new()
    };

    for (i, &is_act) in active_mask.iter().enumerate() {
        if !is_act {
            continue;
        }
        let m_i = freq_weights.map_or(1u64, |fw| fw[i] as u64);
        let yi = y[i];
        let is_pos = yi > 0.0;
        let is_below_one = yi < 1.0;
        for g in 0..n_dims {
            let k = dense_fe[g][i];
            rem_count[g][k] = rem_count[g][k].checked_add(m_i).ok_or_else(|| {
                SoError::InvalidInput(
                    "HDFE frequency weight sum overflowed u64 precision".to_owned(),
                )
            })?;
            xor_row[g][k] ^= i;
            if check_boundary {
                if is_pos {
                    pos_count[g][k] += 1;
                }
                if check_binary && is_below_one {
                    below_one_count[g][k] += 1;
                }
                next[g][i] = head[g][k];
                head[g][k] = i;
            }
        }
    }

    let is_level_boundary =
        |g: usize, k: usize, rem: &[Vec<u64>], pos: &[Vec<usize>], b1: &[Vec<usize>]| -> bool {
            if !check_boundary || !dim_has_intercept[g] || rem[g][k] == 0 {
                return false;
            }
            if check_log_zero {
                pos[g][k] == 0
            } else {
                pos[g][k] == 0 || b1[g][k] == 0
            }
        };

    let mut boundary_queue: Vec<(usize, usize)> = Vec::new();
    let mut singleton_queue: Vec<(usize, usize)> = Vec::new();
    let mut boundary_queued: Vec<Vec<bool>> = if check_boundary {
        k_counts.iter().map(|&k| vec![false; k]).collect()
    } else {
        Vec::new()
    };

    for g in 0..n_dims {
        for k in 0..k_counts[g] {
            if is_level_boundary(g, k, &rem_count, &pos_count, &below_one_count) {
                boundary_queued[g][k] = true;
                boundary_queue.push((g, k));
            } else if drop_singletons && rem_count[g][k] == 1 {
                singleton_queue.push((g, k));
            }
        }
    }

    // Drain boundary-FE levels before singletons so boundary-separated rows are consistently
    // attributed to separation while any newly exposed non-boundary singletons cascade cleanly.
    while !boundary_queue.is_empty() || !singleton_queue.is_empty() {
        if let Some((g, k)) = boundary_queue.pop() {
            if rem_count[g][k] == 0 {
                continue;
            }
            let mut cur = head[g][k];
            while cur != usize::MAX {
                let nxt = next[g][cur];
                if active_mask[cur] {
                    active_mask[cur] = false;
                    separated_local.push(cur);
                    let m_i = freq_weights.map_or(1u64, |fw| fw[cur] as u64);
                    let is_pos = y[cur] > 0.0;
                    let is_below_one = y[cur] < 1.0;
                    for h in 0..n_dims {
                        let kh = dense_fe[h][cur];
                        rem_count[h][kh] -= m_i;
                        xor_row[h][kh] ^= cur;
                        if is_pos {
                            pos_count[h][kh] -= 1;
                        }
                        if check_binary && is_below_one {
                            below_one_count[h][kh] -= 1;
                        }
                        if rem_count[h][kh] > 0 {
                            if !boundary_queued[h][kh]
                                && is_level_boundary(
                                    h,
                                    kh,
                                    &rem_count,
                                    &pos_count,
                                    &below_one_count,
                                )
                            {
                                boundary_queued[h][kh] = true;
                                boundary_queue.push((h, kh));
                            } else if drop_singletons && rem_count[h][kh] == 1 {
                                singleton_queue.push((h, kh));
                            }
                        }
                    }
                }
                cur = nxt;
            }
            continue;
        }

        if let Some((g, k)) = singleton_queue.pop() {
            if rem_count[g][k] != 1 {
                continue;
            }
            let i_star = xor_row[g][k];
            if !active_mask[i_star] || !row_has_nonzero_slope(g, i_star) {
                continue;
            }
            active_mask[i_star] = false;
            *n_singletons_dropped += 1;
            let m_i = freq_weights.map_or(1u64, |fw| fw[i_star] as u64);
            let is_pos = y[i_star] > 0.0;
            let is_below_one = y[i_star] < 1.0;
            for h in 0..n_dims {
                let kh = dense_fe[h][i_star];
                rem_count[h][kh] -= m_i;
                xor_row[h][kh] ^= i_star;
                if check_boundary {
                    if is_pos {
                        pos_count[h][kh] -= 1;
                    }
                    if check_binary && is_below_one {
                        below_one_count[h][kh] -= 1;
                    }
                }
                if rem_count[h][kh] > 0 {
                    if check_boundary
                        && !boundary_queued[h][kh]
                        && is_level_boundary(h, kh, &rem_count, &pos_count, &below_one_count)
                    {
                        boundary_queued[h][kh] = true;
                        boundary_queue.push((h, kh));
                    } else if drop_singletons && rem_count[h][kh] == 1 {
                        singleton_queue.push((h, kh));
                    }
                }
            }
        }
    }

    Ok(())
}

/// Stage 2 Correia–Guimarães–Zylkin (2020) iterative ReLU linear-cone separation detector
/// for log-link count models (zero external LP dependency).
#[allow(
    clippy::too_many_arguments,
    reason = "Stage-2 CGZ iterative ReLU linear-cone projection kernel"
)]
fn run_stage2_cgz_relu(
    y: &[f64],
    x: MatRef<'_, f64>,
    fe_groups: &[&[usize]],
    fe_slopes: &[HdfeSlopeSpec],
    active_mask: &mut [bool],
    hdfe_max_iter: usize,
    separated_local: &mut Vec<usize>,
) -> SoResult<bool> {
    let p = x.ncols();
    let act_idx: Vec<usize> = active_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| a.then_some(i))
        .collect();
    let n_act = act_idx.len();
    if n_act == 0 {
        return Ok(false);
    }

    let mut has_zero = false;
    let mut has_pos = false;
    for &i in &act_idx {
        if y[i] == 0.0 {
            has_zero = true;
        } else {
            has_pos = true;
        }
    }
    if !has_zero {
        return Ok(false);
    }
    if !has_pos {
        for &i in &act_idx {
            active_mask[i] = false;
            separated_local.push(i);
        }
        return Ok(true);
    }

    // Support-geometry CGZ penalty weights (ADR-007 §1.2): zero-weight dead rows are already
    // excluded, so pure {K_pen, 1.0} weights keep the penalty ratio strictly invariant under
    // arbitrary heterogeneous positive observation weights.
    let w_ir: Vec<f64> = act_idx
        .iter()
        .map(|&orig_i| if y[orig_i] > 0.0 { CGZ_PENALTY_K } else { 1.0 })
        .collect();

    let x_act_cols: Vec<Vec<f64>> = (0..p)
        .map(|j| act_idx.iter().map(|&i| x[(i, j)]).collect())
        .collect();
    let x_col_refs: Vec<&[f64]> = x_act_cols.iter().map(Vec::as_slice).collect();

    let (hdfe_ir, x_tilde_cols) = if !fe_groups.is_empty() {
        let fe_act: Vec<Vec<usize>> = fe_groups
            .iter()
            .map(|g| act_idx.iter().map(|&i| g[i]).collect())
            .collect();
        let fe_act_refs: Vec<&[usize]> = fe_act.iter().map(Vec::as_slice).collect();
        let mut spec = HdfeSpec::new(&fe_act_refs)?
            .with_weights(&w_ir)?
            .with_tol(CGZ_HDFE_TOL)?
            .with_max_iter(hdfe_max_iter)?
            .with_drop_singletons(false);
        if !fe_slopes.is_empty() {
            spec = spec.with_slopes(subset_hdfe_slopes(fe_slopes, &act_idx))?;
        }
        let hdfe = spec.prepare()?;
        let (demeaned_x, _, _) = hdfe.demean_active_slices(&x_col_refs)?;
        (Some(hdfe), demeaned_x)
    } else {
        (None, x_act_cols.clone())
    };

    // Pre-demeaned weighted column scaling + CG residual noise zeroing (S1).
    let sqrt_w_ir: Vec<f64> = w_ir.iter().map(|&w| w.sqrt()).collect();
    let (x_qr_ir, scales_ir) = build_scaled_weighted_design(&x_act_cols, &x_tilde_cols, &sqrt_w_ir);
    let x_tilde_ir_mat = Mat::from_fn(n_act, p, |i, j| x_tilde_cols[j][i]);
    let qr_ir = ColPivQrSolver::factor(x_qr_ir.as_ref(), Some(1e-10))?;
    let rank_ir = qr_ir.rank();

    let mut u_bar: Vec<f64> = act_idx
        .iter()
        .map(|&i| if y[i] == 0.0 { 1.0 } else { 0.0 })
        .collect();
    let mut u_hat = vec![0.0_f64; n_act];
    let mut rhs_w = vec![0.0_f64; n_act];

    for _iter in 1..=CGZ_MAX_ITER {
        let u_tilde: Vec<f64> = if let Some(ref hdfe) = hdfe_ir {
            let (mut d, _, _) = hdfe.demean_active_slices(&[&u_bar])?;
            d.remove(0)
        } else {
            u_bar.clone()
        };

        if rank_ir > 0 {
            for ((slot, &ut), &sw) in rhs_w.iter_mut().zip(u_tilde.iter()).zip(sqrt_w_ir.iter()) {
                *slot = sw * ut;
            }
            let gamma_eq = col_to_vec(qr_ir.solve_ls(col_ref_from_slice(&rhs_w))?.as_ref());
            let gamma: Vec<f64> = gamma_eq
                .into_iter()
                .zip(scales_ir.iter())
                .map(|(g, &s)| g / s)
                .collect();
            let x_gamma = mat_vec_mul(x_tilde_ir_mat.as_ref(), &gamma)?;
            for i in 0..n_act {
                u_hat[i] = u_bar[i] - (u_tilde[i] - x_gamma[i]);
            }
        } else {
            for i in 0..n_act {
                u_hat[i] = u_bar[i] - u_tilde[i];
            }
        }

        let mut max_a0 = f64::NEG_INFINITY;
        let mut min_a0 = f64::INFINITY;
        let mut max_abs_ap = 0.0_f64;
        for (pos, &orig_i) in act_idx.iter().enumerate() {
            let v = u_hat[pos];
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(
                    "CGZ ReLU separation detector encountered non-finite projection".to_owned(),
                ));
            }
            if y[orig_i] == 0.0 {
                max_a0 = max_a0.max(v);
                min_a0 = min_a0.min(v);
            } else {
                max_abs_ap = max_abs_ap.max(v.abs());
            }
        }

        if max_a0 < CGZ_EPS_SEP {
            return Ok(false);
        }
        if max_abs_ap <= CGZ_EPS_SEP && min_a0 >= -CGZ_EPS_SEP {
            let mut dropped_any = false;
            for (pos, &orig_i) in act_idx.iter().enumerate() {
                if y[orig_i] == 0.0 && u_hat[pos] >= CGZ_EPS_SEP {
                    active_mask[orig_i] = false;
                    separated_local.push(orig_i);
                    dropped_any = true;
                }
            }
            return Ok(dropped_any);
        }

        for (pos, &orig_i) in act_idx.iter().enumerate() {
            u_bar[pos] = if y[orig_i] > 0.0 {
                0.0
            } else {
                u_hat[pos].max(0.0)
            };
        }
    }

    Ok(false)
}

#[allow(
    clippy::too_many_arguments,
    reason = "unified ADR-005 + ADR-007 §1.1/§1.2 sample preparation pipeline"
)]
fn prepare_feglm_sample(
    caller: &str,
    y: &[f64],
    x: MatRef<'_, f64>,
    fe_groups: &[&[usize]],
    fe_slopes: &[HdfeSlopeSpec],
    config: &FeGlmConfig,
    link: GlmLink,
    override_n_input: Option<usize>,
    override_kept_rows: Option<&[usize]>,
    override_has_interior: bool,
) -> SoResult<PreparedSample> {
    let n_raw = x.nrows();
    let p = x.ncols();
    if n_raw == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{caller}: design matrix must be non-empty, got {n_raw}x{p}"
        )));
    }
    if y.len() != n_raw {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} response y"),
            expected: n_raw,
            actual: y.len(),
        });
    }
    for (dim, grp) in fe_groups.iter().enumerate() {
        if grp.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: format!("{caller} fixed-effect dimension {dim}"),
                expected: n_raw,
                actual: grp.len(),
            });
        }
    }
    if let Some(ref off) = config.offset
        && off.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} offset"),
            expected: n_raw,
            actual: off.len(),
        });
    }
    if let Some(w_raw) = config.weights.as_slice()
        && w_raw.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} weights"),
            expected: n_raw,
            actual: w_raw.len(),
        });
    }
    let col_names = resolve_col_names(p, config.col_names.as_deref())?;

    // Validate cluster/time vector lengths against n_raw before omitting rows.
    let all_idx: Vec<usize> = (0..n_raw).collect();
    let _ = config.vcov.subset(&all_idx, n_raw)?;

    // Step 1: MissingPolicy handling (reject ±Inf unconditionally even under Omit).
    let (
        kept_local,
        y_ret_storage,
        x_ret_storage,
        fe_ret_storage,
        off_ret_storage,
        weights_ret,
        has_interior_omission,
    ) = if config.missing == MissingPolicy::Raise {
        validate_finite_slice("y", y)?;
        validate_finite_mat("x", x)?;
        if let Some(ref off) = config.offset {
            validate_finite_slice("offset", off)?;
        }
        config.weights.validate_len(n_raw)?;
        (
            all_idx,
            None,
            None,
            None,
            config.offset.clone(),
            config.weights.clone(),
            override_has_interior,
        )
    } else {
        let x_cols_scan: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
            .collect();
        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 3);
        scan_cols.push(("y", y));
        for col in &x_cols_scan {
            scan_cols.push(("x", col.as_slice()));
        }
        if let Some(ref off) = config.offset {
            scan_cols.push(("offset", off.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        let kept = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let has_int = override_has_interior || MissingPolicy::has_interior_omission(&kept);
        let weights_k = config.weights.select_rows(&kept)?;
        if kept.len() == n_raw {
            (
                kept,
                None,
                None,
                None,
                config.offset.clone(),
                weights_k,
                has_int,
            )
        } else {
            let n_sub = kept.len();
            let y_sub: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
            let x_sub = Mat::from_fn(n_sub, p, |r, c| x[(kept[r], c)]);
            let fe_sub: Vec<Vec<usize>> = fe_groups
                .iter()
                .map(|g| kept.iter().map(|&i| g[i]).collect())
                .collect();
            let off_sub = config
                .offset
                .as_ref()
                .map(|off| kept.iter().map(|&i| off[i]).collect());
            (
                kept,
                Some(y_sub),
                Some(x_sub),
                Some(fe_sub),
                off_sub,
                weights_k,
                has_int,
            )
        }
    };

    let y_ret: &[f64] = y_ret_storage.as_deref().unwrap_or(y);
    let x_ret: MatRef<'_, f64> = x_ret_storage.as_ref().map_or(x, Mat::as_ref);
    let fe_ret_refs_storage: Vec<&[usize]>;
    let fe_ret: &[&[usize]] = if let Some(ref fes) = fe_ret_storage {
        fe_ret_refs_storage = fes.iter().map(Vec::as_slice).collect();
        &fe_ret_refs_storage
    } else {
        fe_groups
    };
    let n_ret = y_ret.len();
    let vcov_ret = config.vcov.subset(&kept_local, n_raw)?;

    // Validate response support on retained observations.
    config.family.validate_response(y_ret)?;

    let weight_kind = weights_ret.kind();
    let has_zero_weight = weights_ret.as_slice().is_some_and(|w| w.contains(&0.0));
    let is_fixed_dispersion = config.is_fixed_dispersion();

    // Early ADR-007 §1.1 refusals that do not require absorbed_dof.
    validate_feglm_vcov_contract(
        &vcov_ret,
        weight_kind,
        is_fixed_dispersion,
        0,
        has_interior_omission,
        has_zero_weight,
    )?;

    // Step 2: Zero-weight dead-row exclusion.
    let mut ret_active_mask: Vec<bool> = match weights_ret.as_slice() {
        Some(w) => w.iter().map(|&wi| wi > 0.0).collect(),
        None => vec![true; n_ret],
    };
    if !ret_active_mask.iter().any(|&a| a) {
        return Err(SoError::InsufficientObservations {
            context: format!("{caller} active sample"),
            required: 1,
            actual: 0,
        });
    }

    // Step 3: Stage 1 boundary-FE + 2-core XOR singleton peeling & Stage 2 CGZ ReLU detection.
    let mut separated_local: Vec<usize> = Vec::new();
    let mut n_singletons_dropped = 0usize;
    let freq_weights = if weight_kind == WeightKind::Frequency {
        weights_ret.as_slice()
    } else {
        None
    };

    let (dense_fe, k_counts) = if !fe_ret.is_empty() {
        compact_fe_labels(fe_ret, n_ret)
    } else {
        (Vec::new(), Vec::new())
    };

    let fe_slopes_ret_storage: Option<Vec<HdfeSlopeSpec>> =
        if fe_slopes.is_empty() || kept_local.len() == n_raw {
            None
        } else {
            Some(subset_hdfe_slopes(fe_slopes, &kept_local))
        };
    let fe_slopes_ret: &[HdfeSlopeSpec] = fe_slopes_ret_storage.as_deref().unwrap_or(fe_slopes);

    let do_stage1_boundary = config.separation_check != SeparationCheck::None;
    if !fe_ret.is_empty() {
        run_stage1_boundary_and_singleton_peeling(
            y_ret,
            &dense_fe,
            &k_counts,
            fe_slopes_ret,
            freq_weights,
            &mut ret_active_mask,
            config.family,
            link,
            do_stage1_boundary,
            config.drop_singletons,
            &mut separated_local,
            &mut n_singletons_dropped,
        )?;
    }

    if config.separation_check == SeparationCheck::FeAndReLu
        && is_log_count_model(config.family, link)
    {
        let stage2_dropped = run_stage2_cgz_relu(
            y_ret,
            x_ret,
            fe_ret,
            fe_slopes_ret,
            &mut ret_active_mask,
            config.hdfe_max_iter,
            &mut separated_local,
        )?;
        if stage2_dropped && !fe_ret.is_empty() {
            run_stage1_boundary_and_singleton_peeling(
                y_ret,
                &dense_fe,
                &k_counts,
                fe_slopes_ret,
                freq_weights,
                &mut ret_active_mask,
                config.family,
                link,
                true,
                config.drop_singletons,
                &mut separated_local,
                &mut n_singletons_dropped,
            )?;
        }
    }

    let act_ret_indices: Vec<usize> = ret_active_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| a.then_some(i))
        .collect();
    let n_act = act_ret_indices.len();
    if n_act == 0 {
        return Err(SoError::InsufficientObservations {
            context: format!("{caller} active sample after separation/singleton pruning"),
            required: 1,
            actual: 0,
        });
    }

    // Map active indices and separated rows back to original input row indices.
    let map_to_orig = |ret_i: usize| -> usize {
        let local_i = kept_local[ret_i];
        override_kept_rows.map_or(local_i, |outer| outer[local_i])
    };
    let n_obs_input = override_n_input.unwrap_or(n_raw);
    let active_orig_indices: Vec<usize> = act_ret_indices.iter().map(|&r| map_to_orig(r)).collect();
    let mut active_mask = vec![false; n_obs_input];
    for &orig_i in &active_orig_indices {
        active_mask[orig_i] = true;
    }
    let mut separated_rows: Vec<usize> = separated_local.iter().map(|&r| map_to_orig(r)).collect();
    separated_rows.sort_unstable();
    separated_rows.dedup();
    let n_separated_dropped = separated_rows.len();

    let has_interior_drop_for_hac =
        has_interior_omission || MissingPolicy::has_interior_omission(&active_orig_indices);

    // Step 4: Active weights, active HDFE structure, and final VCOV contract checks.
    let (active_weights_norm, weight_scale, n_eff) =
        equilibrate_active_weights_for_panel(&weights_ret, &act_ret_indices, n_ret)?;

    let hdfe = if !fe_ret.is_empty() {
        let fe_act: Vec<Vec<usize>> = fe_ret
            .iter()
            .map(|g| act_ret_indices.iter().map(|&i| g[i]).collect())
            .collect();
        let fe_act_refs: Vec<&[usize]> = fe_act.iter().map(Vec::as_slice).collect();
        let mut spec = HdfeSpec::new(&fe_act_refs)?
            .with_tol(config.inner_cg_tol())?
            .with_max_iter(config.hdfe_max_iter)?
            .with_drop_singletons(false);
        if !fe_slopes_ret.is_empty() {
            spec = spec.with_slopes(subset_hdfe_slopes(fe_slopes_ret, &act_ret_indices))?;
        }
        if let Some(ref w_norm) = active_weights_norm {
            spec = spec.with_weights(w_norm)?;
        }
        Some(spec.prepare()?)
    } else {
        None
    };

    let absorbed_dof = hdfe.as_ref().map_or(0, |h| h.absorbed_dof);
    let active_vcov = vcov_ret.subset(&act_ret_indices, n_ret)?;
    validate_feglm_vcov_contract(
        &active_vcov,
        weight_kind,
        is_fixed_dispersion,
        absorbed_dof,
        has_interior_drop_for_hac,
        has_zero_weight,
    )?;

    let y_act: Vec<f64> = act_ret_indices.iter().map(|&i| y_ret[i]).collect();
    let x_act_cols: Vec<Vec<f64>> = (0..p)
        .map(|j| act_ret_indices.iter().map(|&i| x_ret[(i, j)]).collect())
        .collect();
    let x_act_mat = Mat::from_fn(n_act, p, |i, j| x_act_cols[j][i]);
    let offset_act = off_ret_storage
        .as_ref()
        .map(|off| act_ret_indices.iter().map(|&i| off[i]).collect());

    Ok(PreparedSample {
        n_obs_input,
        n_obs_retained: n_ret,
        active_orig_indices,
        active_mask,
        separated_rows,
        n_separated_dropped,
        n_singletons_dropped,
        y_act,
        x_act_cols,
        x_act_mat,
        offset_act,
        active_weights_norm,
        weight_scale,
        weight_kind,
        has_zero_weight,
        has_interior_omission,
        has_interior_drop_for_hac,
        n_eff,
        active_vcov,
        hdfe,
        col_names,
    })
}

// ============================================================================
// Concentrated FWL HDFE-IRLS Engine
// ============================================================================

#[derive(Debug, Clone)]
struct IrlsOutcome {
    beta: Vec<f64>,
    eta: Vec<f64>,
    mu: Vec<f64>,
    deviance_eq: f64,
    iterations: usize,
    converged: bool,
}

fn weighted_mean(y: &[f64], w: Option<&[f64]>) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &yi) in y.iter().enumerate() {
        let wi = w.map_or(1.0, |ws| ws[i]);
        num += wi * yi;
        den += wi;
    }
    if den > 0.0 { num / den } else { 0.0 }
}

fn weighted_initial_mu(family: GlmFamily, y: &[f64], w: Option<&[f64]>) -> Vec<f64> {
    let y_bar = weighted_mean(y, w);
    match family {
        GlmFamily::Gaussian => y.to_vec(),
        GlmFamily::Binomial | GlmFamily::QuasiBinomial => y
            .iter()
            .map(|&yi| ((yi + 0.5) * 0.5).clamp(0.05, 0.95))
            .collect(),
        GlmFamily::Poisson | GlmFamily::QuasiPoisson | GlmFamily::NegativeBinomial { .. } => {
            let floor = if y_bar > 0.0 {
                (0.1 * y_bar).max(1e-12)
            } else {
                1e-2
            };
            y.iter()
                .map(|&yi| (0.5 * (yi + y_bar)).max(floor))
                .collect()
        }
        GlmFamily::Gamma | GlmFamily::InverseGaussian => {
            let floor = if y_bar > 0.0 {
                (0.1 * y_bar).max(1e-12)
            } else {
                1e-2
            };
            y.iter().map(|&yi| yi.max(floor)).collect()
        }
        GlmFamily::Tweedie { var_power } => {
            if var_power == 0.0 {
                y.to_vec()
            } else {
                let floor = if y_bar.abs() > 0.0 {
                    (0.1 * y_bar.abs()).max(1e-12)
                } else {
                    1e-2
                };
                y.iter().map(|&yi| yi.max(floor)).collect()
            }
        }
    }
}

/// Safe fallback constant mean strictly inside link domain for $t = 0$ initialization only.
fn safe_const_mu(family: GlmFamily, y_bar: f64) -> f64 {
    match family {
        GlmFamily::Gaussian => y_bar,
        GlmFamily::Binomial | GlmFamily::QuasiBinomial => y_bar.clamp(1e-4, 1.0 - 1e-4),
        GlmFamily::Poisson
        | GlmFamily::QuasiPoisson
        | GlmFamily::NegativeBinomial { .. }
        | GlmFamily::Gamma
        | GlmFamily::InverseGaussian => {
            if y_bar > 0.0 {
                y_bar.max(1e-12)
            } else {
                1e-4
            }
        }
        GlmFamily::Tweedie { var_power } => {
            if var_power == 0.0 {
                y_bar
            } else if y_bar > 0.0 {
                y_bar.max(1e-12)
            } else {
                1e-4
            }
        }
    }
}

/// Exact closed-form null-model MLE mean clamped only at machine support boundaries.
fn exact_null_mu(family: GlmFamily, y_bar: f64) -> f64 {
    match family {
        GlmFamily::Gaussian => y_bar,
        GlmFamily::Binomial | GlmFamily::QuasiBinomial => y_bar.clamp(1e-15, 1.0 - 1e-15),
        GlmFamily::Poisson
        | GlmFamily::QuasiPoisson
        | GlmFamily::NegativeBinomial { .. }
        | GlmFamily::Gamma
        | GlmFamily::InverseGaussian => y_bar.max(1e-15),
        GlmFamily::Tweedie { var_power } => {
            if var_power == 0.0 {
                y_bar
            } else {
                y_bar.max(1e-15)
            }
        }
    }
}

fn compute_deviance(family: GlmFamily, y: &[f64], mu: &[f64], w: Option<&[f64]>) -> f64 {
    let mut dev = 0.0_f64;
    for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
        let wi = w.map_or(1.0, |ws| ws[i]);
        dev += wi * family.unit_deviance(yi, mi);
    }
    dev
}

/// Compute pre-demeaned weighted column 2-norm scales $s_j = \text{pow2}(\|\tilde{W}^{1/2} X_j\|_2)$.
fn pre_demeaned_col_scales(x_act_cols: &[Vec<f64>], sqrt_w: &[f64]) -> Vec<f64> {
    let mut scales = Vec::with_capacity(x_act_cols.len());
    for col in x_act_cols {
        let mut acc = L2NormAccumulator::new();
        for (&v, &sw) in col.iter().zip(sqrt_w.iter()) {
            acc.add(sw * v);
        }
        let norm = acc.finish();
        scales.push(if norm.is_finite() && norm > 0.0 {
            exact_pow2_scale(norm)
        } else {
            1.0
        });
    }
    scales
}

/// Build the pre-demeaned-scaled weighted design matrix $X_w$ (`n_act x p`), explicitly zeroing
/// out any column whose post-demeaned scaled weighted 2-norm is $\le 10^{-9}$ so 2+ way HDFE CG
/// residual noise (~$10^{-12}$) is never inverted as a nonzero rank direction (S1).
fn build_scaled_weighted_design(
    x_act_cols: &[Vec<f64>],
    x_tilde_cols: &[Vec<f64>],
    sqrt_w: &[f64],
) -> (Mat<f64>, Vec<f64>) {
    let n_act = sqrt_w.len();
    let p = x_act_cols.len();
    let scales = pre_demeaned_col_scales(x_act_cols, sqrt_w);
    let mut x_w = Mat::<f64>::zeros(n_act, p);
    for j in 0..p {
        let inv_s = 1.0 / scales[j];
        let mut acc = L2NormAccumulator::new();
        for i in 0..n_act {
            acc.add(sqrt_w[i] * x_tilde_cols[j][i] * inv_s);
        }
        let post_norm = acc.finish();
        if post_norm.is_finite() && post_norm > FE_ABSORBED_COL_NORM_TOL {
            for i in 0..n_act {
                x_w[(i, j)] = sqrt_w[i] * x_tilde_cols[j][i] * inv_s;
            }
        }
    }
    (x_w, scales)
}

/// Solve $\min_\beta \|\tilde{W}^{1/2}(\tilde{\nu} - \tilde{X}\beta)\|_2^2$ via condition-guarded
/// equilibrated Cholesky on the $p \times p$ Gram system, falling back automatically to
/// column-equilibrated `ColPivQrSolver` on ill-conditioned or rank-deficient steps.
fn solve_weighted_ls_step(
    x_act_cols: &[Vec<f64>],
    x_tilde_cols: &[Vec<f64>],
    nu_tilde: &[f64],
    sqrt_w: &[f64],
) -> SoResult<Vec<f64>> {
    let p = x_act_cols.len();
    let (x_w, scales) = build_scaled_weighted_design(x_act_cols, x_tilde_cols, sqrt_w);
    let b_w: Vec<f64> = nu_tilde
        .iter()
        .zip(sqrt_w.iter())
        .map(|(&v, &sw)| sw * v)
        .collect();

    // Fast path: equilibrated Cholesky on p x p Gram matrix when strictly well-conditioned.
    if let Ok(gram) = gram_xtx(x_w.as_ref()) {
        let all_diag_healthy = (0..p).all(|j| gram[(j, j)].is_finite() && gram[(j, j)] > 1e-12);
        if all_diag_healthy
            && let Ok(chol) = EquilibratedCholesky::factor_strict(gram.as_ref(), "feglm_irls")
            && let Ok(rhs) = mat_vec_mul(x_w.as_ref().transpose(), &b_w)
            && let Ok(sol_eq) = chol.solve(col_ref_from_slice(&rhs))
        {
            let sol_vec = col_to_vec(sol_eq.as_ref());
            if sol_vec.iter().all(|v| v.is_finite()) {
                return Ok(sol_vec
                    .into_iter()
                    .zip(scales.iter())
                    .map(|(b, &s)| b / s)
                    .collect());
            }
        }
    }

    // Exact column-equilibrated QR fallback (handles collinearity and high condition numbers).
    let qr = ColPivQrSolver::factor(x_w.as_ref(), Some(1e-10))?;
    if qr.rank() == 0 {
        return Err(SoError::SingularMatrix(
            "FeGlmModel: concentrated weighted design matrix has numerical rank 0".to_owned(),
        ));
    }
    let sol_eq = col_to_vec(qr.solve_ls(col_ref_from_slice(&b_w))?.as_ref());
    Ok(sol_eq
        .into_iter()
        .zip(scales.iter())
        .map(|(b, &s)| b / s)
        .collect())
}

/// Initial $t = 0$ independent-column Fisher reference for the slope-subspace separation guard.
struct SlopeSepRef {
    s0_cols: Vec<usize>,
    scales0: Vec<f64>,
    sigma_min_0: f64,
}

/// Whether `family`/`link` admits boundary slope separation and whether `eta - offset` crosses
/// the boundary-separation trigger threshold (`|eta - o| > 30` for Binomial/QuasiBinomial;
/// `eta - o < -30` for log-link count models). Interior-support families never trigger.
fn exceeds_slope_separation_eta_trigger(
    family: GlmFamily,
    link: GlmLink,
    eta: &[f64],
    offset: Option<&[f64]>,
) -> bool {
    if is_binary_family(family) {
        eta.iter()
            .enumerate()
            .any(|(i, &ei)| (ei - offset.map_or(0.0, |o| o[i])).abs() > SLOPE_SEP_ETA_THRESHOLD)
    } else if is_log_count_model(family, link) {
        eta.iter()
            .enumerate()
            .any(|(i, &ei)| (ei - offset.map_or(0.0, |o| o[i])) < -SLOPE_SEP_ETA_THRESHOLD)
    } else {
        false
    }
}

/// True unfloored square-root Fisher working weight $\sqrt{w_i^{\text{obs}} (\mu'_i)^2 / V(\mu_i)}$
/// without `.max(1e-14)` clamping, evaluated stably in the tails (`|eta| > 30`) so separated
/// directions exhibit true Fisher singular-value collapse.
fn true_unfloored_fisher_sqrt_w(family: GlmFamily, link: GlmLink, eta: f64, w_obs: f64) -> f64 {
    let unit_w = match (family, link) {
        (GlmFamily::Binomial | GlmFamily::QuasiBinomial, GlmLink::Logit) => {
            let a = eta.abs();
            if a > 700.0 {
                0.0
            } else {
                let em = (-a).exp();
                em / ((1.0 + em) * (1.0 + em))
            }
        }
        (GlmFamily::Binomial | GlmFamily::QuasiBinomial, GlmLink::Probit) => {
            let a = eta.abs();
            if a > 37.0 {
                0.0
            } else if a > 8.0 {
                // Mills ratio asymptotic: phi(a)^2 / (Phi(a) * Phi(-a)) ~ a * phi(a) * (1 + 1/a^2).
                let inv_sqrt_2pi =
                    std::f64::consts::FRAC_2_SQRT_PI * (0.5 * std::f64::consts::FRAC_1_SQRT_2);
                let phi_a = inv_sqrt_2pi * (-0.5 * a * a).exp();
                a * phi_a * (1.0 + 1.0 / (a * a))
            } else {
                let m = link.inv_link(eta);
                let dmu = link.dmu_deta_with_mean(eta, Some(m));
                (dmu * dmu) / (m * (1.0 - m)).max(1e-300)
            }
        }
        (GlmFamily::Binomial | GlmFamily::QuasiBinomial, GlmLink::CLogLog) => {
            if !(-700.0..=35.0).contains(&eta) {
                0.0
            } else if eta < -20.0 {
                eta.exp()
            } else if eta > 3.5 {
                let ex = eta.exp();
                let neg_ex = (-ex).exp();
                ex * ex * neg_ex
            } else {
                let ex = eta.exp();
                let m = -(-ex).exp_m1();
                let dmu = ex * (-ex).exp();
                (dmu * dmu) / (m * (1.0 - m)).max(1e-300)
            }
        }
        (GlmFamily::Poisson | GlmFamily::QuasiPoisson, GlmLink::Log) => {
            if eta < -700.0 {
                0.0
            } else {
                eta.min(300.0).exp()
            }
        }
        (GlmFamily::NegativeBinomial { alpha }, GlmLink::Log) => {
            if eta < -700.0 {
                0.0
            } else {
                let m = eta.min(300.0).exp();
                m / (1.0 + alpha * m)
            }
        }
        _ => {
            let m = link.inv_link(eta);
            let dmu = link.dmu_deta_with_mean(eta, Some(m));
            (dmu * dmu) / family.variance(m).max(1e-300)
        }
    };
    (w_obs * unit_w).max(0.0).sqrt()
}

/// Check ADR-007 §1.2 item 3 slope-subspace separation guard restricted to boundary-capable
/// families and the initial independent pivot basis $S_0$ with unfloored Fisher weights:
/// $\sigma_{r_0}(W_{\text{true}}^{\star 1/2} \tilde{X}^\star_{S_0} D_{\text{scale}, S_0}^{-1}) \le 10^{-3} \sigma_{\min}^{(0)}$
/// (equivalent to relative Fisher eigenvalue $\le 10^{-6}$).
fn check_slope_separation_guard(
    family: GlmFamily,
    link: GlmLink,
    eta: &[f64],
    offset: Option<&[f64]>,
    w_obs_vec: &[f64],
    x_tilde_cols: &[Vec<f64>],
    sep_ref: &SlopeSepRef,
) -> SoResult<()> {
    if !exceeds_slope_separation_eta_trigger(family, link, eta, offset) {
        return Ok(());
    }
    let r0 = sep_ref.s0_cols.len();
    if r0 == 0 || !sep_ref.sigma_min_0.is_finite() || sep_ref.sigma_min_0 <= 0.0 {
        return Ok(());
    }
    let n_act = eta.len();
    let sqrt_w_true: Vec<f64> = (0..n_act)
        .map(|i| true_unfloored_fisher_sqrt_w(family, link, eta[i], w_obs_vec[i]))
        .collect();

    let x_star_sub = Mat::from_fn(n_act, r0, |i, a| {
        let j = sep_ref.s0_cols[a];
        sqrt_w_true[i] * (x_tilde_cols[j][i] / sep_ref.scales0[j])
    });
    let svd = SvdSolver::factor_thin(x_star_sub.as_ref())?;
    let sigma_min_star = svd.singular_values().get(r0 - 1).copied().unwrap_or(0.0);
    if !sigma_min_star.is_finite()
        || sigma_min_star <= SLOPE_SEP_SIGMA_RATIO_THRESHOLD * sep_ref.sigma_min_0
    {
        return Err(SoError::NumericalInstability(
            "complete or quasi-complete separation in slope regressors".to_owned(),
        ));
    }
    Ok(())
}

/// Core concentrated FWL HDFE-IRLS solver (ADR-007 §1.1).
#[allow(
    clippy::too_many_arguments,
    reason = "core concentrated FWL HDFE-IRLS solver shared by FeGlmModel, FePoissonModel, and FeNegBinModel"
)]
fn run_concentrated_fwl_irls(
    y_act: &[f64],
    x_act_cols: &[Vec<f64>],
    offset_act: Option<&[f64]>,
    w_obs_opt: Option<&[f64]>,
    hdfe: Option<&mut HdfeResult>,
    family: GlmFamily,
    link: GlmLink,
    tol: f64,
    max_iter: usize,
    inner_cg_tol: f64,
    warm_start: Option<(&[f64], &[f64])>,
) -> SoResult<IrlsOutcome> {
    let n_act = y_act.len();
    let p = x_act_cols.len();
    let x_col_refs: Vec<&[f64]> = x_act_cols.iter().map(Vec::as_slice).collect();
    let w_obs_vec: Vec<f64> = match w_obs_opt {
        Some(w) => w.to_vec(),
        None => vec![1.0_f64; n_act],
    };

    // Subspace-consistent t = 0 initialization (ADR-007 §1.1).
    let mut hdfe_opt = hdfe;
    let (mut beta, mut eta) = if let Some((b0, e0)) = warm_start
        && b0.len() == p
        && e0.len() == n_act
        && e0.iter().all(|&ei| link.is_valid_eta_for(family, ei))
    {
        (b0.to_vec(), e0.to_vec())
    } else {
        let mu_raw = weighted_initial_mu(family, y_act, w_obs_opt);
        let g_no_off: Vec<f64> = (0..n_act)
            .map(|i| {
                let oi = offset_act.map_or(0.0, |o| o[i]);
                link.link(mu_raw[i]) - oi
            })
            .collect();
        let y_bar_w = weighted_mean(y_act, w_obs_opt);
        let fallback_eta = || -> Vec<f64> {
            let g_const = link.link(safe_const_mu(family, y_bar_w));
            (0..n_act)
                .map(|i| offset_act.map_or(0.0, |o| o[i]) + g_const)
                .collect()
        };

        if let Some(ref mut h) = hdfe_opt {
            let (g_tilde_vec, _, _) = h.demean_active_with_weights(
                &[g_no_off.as_slice()],
                &w_obs_vec,
                Some(inner_cg_tol),
            )?;
            let g_tilde = &g_tilde_vec[0];
            let eta_proj: Vec<f64> = (0..n_act)
                .map(|i| {
                    let oi = offset_act.map_or(0.0, |o| o[i]);
                    oi + (g_no_off[i] - g_tilde[i])
                })
                .collect();
            if eta_proj.iter().all(|&ei| link.is_valid_eta_for(family, ei)) {
                (vec![0.0_f64; p], eta_proj)
            } else {
                (vec![0.0_f64; p], fallback_eta())
            }
        } else {
            let sqrt_w0: Vec<f64> = w_obs_vec.iter().map(|&w| w.sqrt()).collect();
            if let Ok(b_init) = solve_weighted_ls_step(x_act_cols, x_act_cols, &g_no_off, &sqrt_w0)
            {
                let x_mat = Mat::from_fn(n_act, p, |i, j| x_act_cols[j][i]);
                if let Ok(xb) = mat_vec_mul(x_mat.as_ref(), &b_init) {
                    let eta_proj: Vec<f64> = (0..n_act)
                        .map(|i| offset_act.map_or(0.0, |o| o[i]) + xb[i])
                        .collect();
                    if eta_proj.iter().all(|&ei| link.is_valid_eta_for(family, ei)) {
                        (b_init, eta_proj)
                    } else {
                        (vec![0.0_f64; p], fallback_eta())
                    }
                } else {
                    (vec![0.0_f64; p], fallback_eta())
                }
            } else {
                (vec![0.0_f64; p], fallback_eta())
            }
        }
    };

    let mut mu: Vec<f64> = eta.iter().map(|&ei| link.inv_link(ei)).collect();
    let mut dev = compute_deviance(family, y_act, &mu, w_obs_opt);

    let mut w_tilde = vec![0.0_f64; n_act];
    let mut sqrt_w_tilde = vec![0.0_f64; n_act];
    let mut nu = vec![0.0_f64; n_act];
    let mut eta_cand = vec![0.0_f64; n_act];
    let mut delta_eta = vec![0.0_f64; n_act];
    let mut eta_try = vec![0.0_f64; n_act];
    let mut mu_try = vec![0.0_f64; n_act];
    let mut beta_try = vec![0.0_f64; p];

    // Initial (t = 0) independent-column Fisher singular-value reference for boundary-capable families.
    let mut sep_ref: Option<SlopeSepRef> = None;
    let boundary_capable = is_binary_family(family) || is_log_count_model(family, link);

    for iter in 1..=max_iter {
        for i in 0..n_act {
            let ei = eta[i];
            let mi = mu[i];
            let dmu = link.dmu_deta_with_mean(ei, Some(mi));
            if !dmu.is_finite() || dmu.abs() <= 1e-300 {
                return Err(SoError::NumericalInstability(
                    "FeGlmModel: link derivative vanished or became non-finite during IRLS"
                        .to_owned(),
                ));
            }
            let oi = offset_act.map_or(0.0, |o| o[i]);
            let (wt, nui) = if let (GlmFamily::NegativeBinomial { alpha }, GlmLink::Log) =
                (family, link)
                && alpha > 0.0
            {
                // Exact strictly-positive observed-information Newton step for NB2 log-link:
                // achieves quadratic convergence to the identical NB2 score fixed point.
                let one_plus_am = 1.0 + alpha * mi;
                let one_plus_ay = 1.0 + alpha * y_act[i];
                let h_unit = (mi * one_plus_ay) / (one_plus_am * one_plus_am);
                let wt_i = w_obs_vec[i] * h_unit.max(1e-14);
                let step_i = (y_act[i] - mi) / (one_plus_am * h_unit.max(1e-14));
                (wt_i, (ei - oi) + step_i)
            } else {
                let var = family.variance(mi).max(1e-300);
                let wt_i = w_obs_vec[i] * ((dmu * dmu) / var).max(1e-14);
                let nu_i = (ei - oi) + (y_act[i] - mi) / dmu;
                (wt_i, nu_i)
            };
            if !wt.is_finite() || wt <= 0.0 || !nui.is_finite() {
                return Err(SoError::NumericalInstability(
                    "FeGlmModel: non-finite working weight or response during IRLS".to_owned(),
                ));
            }
            w_tilde[i] = wt;
            sqrt_w_tilde[i] = wt.sqrt();
            nu[i] = nui;
        }

        // Concentrate out fixed effects using in-place active weight update (zero re-hashing).
        let (x_tilde_cols, nu_tilde): (Vec<Vec<f64>>, Vec<f64>) = if let Some(ref mut h) = hdfe_opt
        {
            let mut cols: Vec<&[f64]> = Vec::with_capacity(p + 1);
            cols.extend_from_slice(&x_col_refs);
            cols.push(&nu);
            let (mut demeaned, _, _) =
                h.demean_active_with_weights(&cols, &w_tilde, Some(inner_cg_tol))?;
            let nu_t = demeaned.pop().ok_or_else(|| {
                SoError::NumericalInstability("HDFE demean returned empty column set".to_owned())
            })?;
            (demeaned, nu_t)
        } else {
            (x_act_cols.to_vec(), nu.clone())
        };

        // Record initial independent pivot basis S_0 and sigma_min^(0) on iteration 1.
        if boundary_capable && sep_ref.is_none() {
            let sqrt_w0_true: Vec<f64> = (0..n_act)
                .map(|i| true_unfloored_fisher_sqrt_w(family, link, eta[i], w_obs_vec[i]))
                .collect();
            let (x_w0, scales0) =
                build_scaled_weighted_design(x_act_cols, &x_tilde_cols, &sqrt_w0_true);
            let qr0 = ColPivQrSolver::factor(x_w0.as_ref(), Some(1e-10))?;
            let s0_cols = qr0.independent_columns();
            let r0 = s0_cols.len();
            let sigma_min_0 = if r0 > 0 {
                let x_w0_sub = Mat::from_fn(n_act, r0, |i, a| x_w0[(i, s0_cols[a])]);
                let svd0 = SvdSolver::factor_thin(x_w0_sub.as_ref())?;
                svd0.singular_values().get(r0 - 1).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            sep_ref = Some(SlopeSepRef {
                s0_cols,
                scales0,
                sigma_min_0,
            });
        }

        if let Some(ref sref) = sep_ref {
            check_slope_separation_guard(
                family,
                link,
                &eta,
                offset_act,
                &w_obs_vec,
                &x_tilde_cols,
                sref,
            )?;
        }

        let beta_cand =
            solve_weighted_ls_step(x_act_cols, &x_tilde_cols, &nu_tilde, &sqrt_w_tilde)?;
        let x_tilde_mat = Mat::from_fn(n_act, p, |i, j| x_tilde_cols[j][i]);
        let x_tilde_beta = mat_vec_mul(x_tilde_mat.as_ref(), &beta_cand)?;

        // Exact FWL linear-predictor update (zero inner alpha solve).
        for i in 0..n_act {
            let oi = offset_act.map_or(0.0, |o| o[i]);
            let ec = oi + nu[i] - (nu_tilde[i] - x_tilde_beta[i]);
            eta_cand[i] = ec;
            delta_eta[i] = ec - eta[i];
        }

        // Monotone deviance step-halving along lambda = 2^{-m}, m = 0..=25.
        let mut accepted = false;
        let mut dev_new = dev;
        let mut lam = 1.0_f64;
        for _m in 0..=25 {
            let mut domain_ok = true;
            for i in 0..n_act {
                let et = eta[i] + lam * delta_eta[i];
                if !link.is_valid_eta_for(family, et) {
                    domain_ok = false;
                    break;
                }
                eta_try[i] = et;
            }
            if domain_ok {
                for i in 0..n_act {
                    mu_try[i] = link.inv_link(eta_try[i]);
                }
                let dt = compute_deviance(family, y_act, &mu_try, w_obs_opt);
                if dt.is_finite() && dt <= dev + 1e-12 * dev.abs().max(1.0) {
                    for j in 0..p {
                        beta_try[j] = (1.0 - lam) * beta[j] + lam * beta_cand[j];
                    }
                    dev_new = dt;
                    accepted = true;
                    break;
                }
            }
            lam *= 0.5;
        }

        if !accepted {
            if let Some(ref sref) = sep_ref {
                check_slope_separation_guard(
                    family,
                    link,
                    &eta_cand,
                    offset_act,
                    &w_obs_vec,
                    &x_tilde_cols,
                    sref,
                )?;
            }
            return Err(SoError::ConvergenceFailure {
                algorithm: "HDFE-GLM concentrated FWL IRLS".to_owned(),
                iterations: iter,
                detail: "step-halving could not find a valid deviance-reducing step".to_owned(),
            });
        }

        // Triple stop rule (ADR-007 §1.1).
        let rel_dev = (dev - dev_new).abs() / (dev_new.abs() + 0.1);
        let max_dbeta = beta
            .iter()
            .zip(beta_try.iter())
            .map(|(&a, &b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        let max_beta = beta_try.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let rel_beta = max_dbeta / (max_beta + 1.0);

        let max_deta = eta
            .iter()
            .zip(eta_try.iter())
            .map(|(&a, &b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        let max_eta = eta_try.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let rel_eta = max_deta / (max_eta + 1.0);

        beta.copy_from_slice(&beta_try);
        eta.copy_from_slice(&eta_try);
        mu.copy_from_slice(&mu_try);
        dev = dev_new;

        if rel_dev <= tol && rel_beta <= tol && rel_eta <= tol {
            // Re-check slope separation guard at the final converged iterate before accepting.
            if let Some(ref sref) = sep_ref
                && exceeds_slope_separation_eta_trigger(family, link, &eta, offset_act)
            {
                let mut w_final = vec![0.0_f64; n_act];
                for i in 0..n_act {
                    let dmu = link.dmu_deta_with_mean(eta[i], Some(mu[i]));
                    let var = family.variance(mu[i]).max(1e-300);
                    w_final[i] = w_obs_vec[i] * ((dmu * dmu) / var).max(1e-14);
                }
                let x_t_final = if let Some(ref mut h) = hdfe_opt {
                    h.demean_active_with_weights(&x_col_refs, &w_final, Some(inner_cg_tol))?
                        .0
                } else {
                    x_act_cols.to_vec()
                };
                check_slope_separation_guard(
                    family, link, &eta, offset_act, &w_obs_vec, &x_t_final, sref,
                )?;
            }
            return Ok(IrlsOutcome {
                beta,
                eta,
                mu,
                deviance_eq: dev,
                iterations: iter,
                converged: true,
            });
        }
    }

    // Check if non-convergence was caused by slope separation on boundary-capable families.
    if let Some(ref sref) = sep_ref
        && exceeds_slope_separation_eta_trigger(family, link, &eta, offset_act)
    {
        let mut w_final = vec![0.0_f64; n_act];
        for i in 0..n_act {
            let dmu = link.dmu_deta_with_mean(eta[i], Some(mu[i]));
            let var = family.variance(mu[i]).max(1e-300);
            w_final[i] = w_obs_vec[i] * ((dmu * dmu) / var).max(1e-14);
        }
        let x_t_final = if let Some(ref mut h) = hdfe_opt {
            h.demean_active_with_weights(&x_col_refs, &w_final, Some(inner_cg_tol))?
                .0
        } else {
            x_act_cols.to_vec()
        };
        check_slope_separation_guard(family, link, &eta, offset_act, &w_obs_vec, &x_t_final, sref)?;
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "HDFE-GLM concentrated FWL IRLS".to_owned(),
        iterations: max_iter,
        detail: format!("failed to converge within {max_iter} iterations (tol={tol:.3e})"),
    })
}

/// Fit intercept-only null model $\eta_{0,i} = \alpha_0 + o_i$ on $\mathcal{A}$ returning $\mu_0$.
fn fit_intercept_null_mu(
    y_act: &[f64],
    offset_act: Option<&[f64]>,
    w_obs_opt: Option<&[f64]>,
    family: GlmFamily,
    link: GlmLink,
) -> Vec<f64> {
    let n_act = y_act.len();
    let y_bar = weighted_mean(y_act, w_obs_opt);
    let Some(off) = offset_act else {
        let m0 = exact_null_mu(family, y_bar);
        return vec![m0; n_act];
    };

    // Scalar 1D IRLS with backtracking for intercept + offset.
    let mut alpha0 = link.link(safe_const_mu(family, y_bar)) - weighted_mean(off, w_obs_opt);
    if !off
        .iter()
        .all(|&oi| link.is_valid_eta_for(family, alpha0 + oi))
    {
        alpha0 = 0.0;
    }
    let mut mu: Vec<f64> = off.iter().map(|&oi| link.inv_link(alpha0 + oi)).collect();
    let mut dev = compute_deviance(family, y_act, &mu, w_obs_opt);

    for _ in 0..50 {
        let mut h = 0.0_f64;
        let mut g = 0.0_f64;
        for i in 0..n_act {
            let wi = w_obs_opt.map_or(1.0, |w| w[i]);
            let ei = alpha0 + off[i];
            let mi = mu[i];
            let dmu = link.dmu_deta_with_mean(ei, Some(mi));
            let var = family.variance(mi).max(1e-300);
            let wt = wi * ((dmu * dmu) / var).max(1e-14);
            h += wt;
            g += wi * (y_act[i] - mi) * (dmu / var);
        }
        if h <= 0.0 || !h.is_finite() || !g.is_finite() {
            break;
        }
        let step = g / h;
        let mut lam = 1.0_f64;
        let mut accepted = false;
        for _ in 0..=20 {
            let a_try = alpha0 + lam * step;
            if off
                .iter()
                .all(|&oi| link.is_valid_eta_for(family, a_try + oi))
            {
                let mu_try: Vec<f64> = off.iter().map(|&oi| link.inv_link(a_try + oi)).collect();
                let d_try = compute_deviance(family, y_act, &mu_try, w_obs_opt);
                if d_try.is_finite() && d_try <= dev + 1e-12 * dev.abs().max(1.0) {
                    alpha0 = a_try;
                    mu = mu_try;
                    dev = d_try;
                    accepted = true;
                    break;
                }
            }
            lam *= 0.5;
        }
        if !accepted || (lam * step).abs() <= 1e-12 * (alpha0.abs() + 1.0) {
            break;
        }
    }
    mu
}

/// Fit FE-only ($p = 0$) null model $\eta_{\text{fe},i} = o_i + (D\alpha)_i$ on $\mathcal{A}$ returning $\mu_{\text{fe}}$.
fn fit_fe_only_null_mu(
    y_act: &[f64],
    offset_act: Option<&[f64]>,
    w_obs_opt: Option<&[f64]>,
    hdfe_opt: Option<&mut HdfeResult>,
    family: GlmFamily,
    link: GlmLink,
    config: &FeGlmConfig,
) -> SoResult<Vec<f64>> {
    let tol = config.tol;
    let max_iter = config.max_iter;
    let inner_cg_tol = config.inner_cg_tol();
    let Some(hdfe) = hdfe_opt else {
        return Ok(fit_intercept_null_mu(
            y_act, offset_act, w_obs_opt, family, link,
        ));
    };
    let n_act = y_act.len();
    let w_obs_vec: Vec<f64> = match w_obs_opt {
        Some(w) => w.to_vec(),
        None => vec![1.0_f64; n_act],
    };

    // Exact O(n) fast path for 1-way intercept-only FE with no offset.
    if hdfe.n_fe_dims == 1
        && !hdfe.has_slopes()
        && offset_act.is_none()
        && let Some(compact) = hdfe.compact_group_ids(0)
    {
        let k_g = hdfe.group_counts[0];
        let mut wy_sum = vec![0.0_f64; k_g];
        let mut w_sum = vec![0.0_f64; k_g];
        for i in 0..n_act {
            let g = compact[i] as usize;
            let wi = w_obs_vec[i];
            wy_sum[g] += wi * y_act[i];
            w_sum[g] += wi;
        }
        let mu_grp: Vec<f64> = wy_sum
            .iter()
            .zip(w_sum.iter())
            .map(|(&s, &ws)| exact_null_mu(family, if ws > 0.0 { s / ws } else { 0.0 }))
            .collect();
        return Ok(compact.iter().map(|&g| mu_grp[g as usize]).collect());
    }

    // General multi-way FE-only concentrated IRLS (p = 0, single-column HDFE demean per step).
    let mu_raw = weighted_initial_mu(family, y_act, w_obs_opt);
    let g_no_off: Vec<f64> = (0..n_act)
        .map(|i| {
            let oi = offset_act.map_or(0.0, |o| o[i]);
            link.link(mu_raw[i]) - oi
        })
        .collect();
    let (g_tilde, _, _) =
        hdfe.demean_active_with_weights(&[g_no_off.as_slice()], &w_obs_vec, Some(inner_cg_tol))?;
    let mut eta: Vec<f64> = (0..n_act)
        .map(|i| offset_act.map_or(0.0, |o| o[i]) + (g_no_off[i] - g_tilde[0][i]))
        .collect();
    if !eta.iter().all(|&ei| link.is_valid_eta_for(family, ei)) {
        let y_bar = weighted_mean(y_act, w_obs_opt);
        let g_c = link.link(safe_const_mu(family, y_bar));
        eta = (0..n_act)
            .map(|i| offset_act.map_or(0.0, |o| o[i]) + g_c)
            .collect();
    }
    let mut mu: Vec<f64> = eta.iter().map(|&ei| link.inv_link(ei)).collect();
    let mut dev = compute_deviance(family, y_act, &mu, w_obs_opt);
    let mut w_tilde = vec![0.0_f64; n_act];
    let mut nu = vec![0.0_f64; n_act];
    let mut delta_eta = vec![0.0_f64; n_act];
    let mut eta_try = vec![0.0_f64; n_act];
    let mut mu_try = vec![0.0_f64; n_act];

    for _iter in 1..=max_iter {
        for i in 0..n_act {
            let ei = eta[i];
            let mi = mu[i];
            let dmu = link.dmu_deta_with_mean(ei, Some(mi));
            if !dmu.is_finite() || dmu.abs() <= 1e-300 {
                break;
            }
            let oi = offset_act.map_or(0.0, |o| o[i]);
            if let (GlmFamily::NegativeBinomial { alpha }, GlmLink::Log) = (family, link)
                && alpha > 0.0
            {
                let one_plus_am = 1.0 + alpha * mi;
                let one_plus_ay = 1.0 + alpha * y_act[i];
                let h_unit = (mi * one_plus_ay) / (one_plus_am * one_plus_am);
                w_tilde[i] = w_obs_vec[i] * h_unit.max(1e-14);
                nu[i] = (ei - oi) + (y_act[i] - mi) / (one_plus_am * h_unit.max(1e-14));
            } else {
                let var = family.variance(mi).max(1e-300);
                w_tilde[i] = w_obs_vec[i] * ((dmu * dmu) / var).max(1e-14);
                nu[i] = (ei - oi) + (y_act[i] - mi) / dmu;
            }
        }
        let (nu_tilde_vec, _, _) =
            hdfe.demean_active_with_weights(&[nu.as_slice()], &w_tilde, Some(inner_cg_tol))?;
        let nu_tilde = &nu_tilde_vec[0];
        for i in 0..n_act {
            let oi = offset_act.map_or(0.0, |o| o[i]);
            delta_eta[i] = (oi + nu[i] - nu_tilde[i]) - eta[i];
        }
        let mut lam = 1.0_f64;
        let mut accepted = false;
        let mut dev_new = dev;
        for _ in 0..=25 {
            let mut ok = true;
            for i in 0..n_act {
                let et = eta[i] + lam * delta_eta[i];
                if !link.is_valid_eta_for(family, et) {
                    ok = false;
                    break;
                }
                eta_try[i] = et;
            }
            if ok {
                for i in 0..n_act {
                    mu_try[i] = link.inv_link(eta_try[i]);
                }
                let dt = compute_deviance(family, y_act, &mu_try, w_obs_opt);
                if dt.is_finite() && dt <= dev + 1e-12 * dev.abs().max(1.0) {
                    dev_new = dt;
                    accepted = true;
                    break;
                }
            }
            lam *= 0.5;
        }
        if !accepted {
            break;
        }
        let rel_dev = (dev - dev_new).abs() / (dev_new.abs() + 0.1);
        let max_deta = eta
            .iter()
            .zip(eta_try.iter())
            .map(|(&a, &b)| (b - a).abs())
            .fold(0.0_f64, f64::max);
        let max_eta = eta_try.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        eta.copy_from_slice(&eta_try);
        mu.copy_from_slice(&mu_try);
        dev = dev_new;
        if rel_dev <= tol && max_deta / (max_eta + 1.0) <= tol {
            break;
        }
    }

    Ok(mu)
}

fn compute_weighted_squared_cor(y: &[f64], mu: &[f64], w: Option<&[f64]>) -> f64 {
    let y_bar = weighted_mean(y, w);
    let mu_bar = weighted_mean(mu, w);
    let mut s_yy = 0.0_f64;
    let mut s_mm = 0.0_f64;
    let mut s_ym = 0.0_f64;
    for (i, (&yi, &mi)) in y.iter().zip(mu.iter()).enumerate() {
        let wi = w.map_or(1.0, |ws| ws[i]);
        let dy = yi - y_bar;
        let dm = mi - mu_bar;
        s_yy += wi * dy * dy;
        s_mm += wi * dm * dm;
        s_ym += wi * dy * dm;
    }
    let den = s_yy * s_mm;
    if den > 0.0 && den.is_finite() {
        ((s_ym * s_ym) / den).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Check in $O(n_{\text{act}})$ whether compact `0..k_g` FE group IDs are strictly nested within `cluster`.
fn is_compact_fe_nested_in_cluster(fe_compact: &[u32], k_g: usize, cluster: &[usize]) -> bool {
    if fe_compact.len() != cluster.len() || fe_compact.is_empty() {
        return false;
    }
    let mut mapped: Vec<Option<usize>> = vec![None; k_g];
    for (&f, &c) in fe_compact.iter().zip(cluster.iter()) {
        let slot = &mut mapped[f as usize];
        match *slot {
            Some(prev) if prev != c => return false,
            Some(_) => {}
            None => *slot = Some(c),
        }
    }
    true
}

/// Compute `df_resid` for cluster SSC excluding fixed effects strictly nested in cluster dimensions.
fn compute_feglm_vcov_df_resid(
    n_eff: f64,
    rank: usize,
    absorbed_dof: usize,
    hdfe_opt: Option<&HdfeResult>,
    active_vcov: &PanelVcovSpec,
    nested_fe_dof_adjust: bool,
) -> SoResult<f64> {
    let base_df = n_eff - (rank as f64) - (absorbed_dof as f64);
    let Some(hdfe) = hdfe_opt else {
        return Ok(base_df);
    };
    if !nested_fe_dof_adjust {
        return Ok(base_df);
    }
    let cluster_slices = active_vcov.cluster_slices();
    if cluster_slices.is_empty() {
        return Ok(base_df);
    }

    let mut non_nested_intercept_dims = Vec::new();
    for dim in 0..hdfe.n_fe_dims {
        if !hdfe.dim_has_intercept(dim) {
            continue;
        }
        let Some(fe_compact) = hdfe.compact_group_ids(dim) else {
            continue;
        };
        let k_g = hdfe.group_counts[dim];
        let nested = cluster_slices
            .iter()
            .any(|cl| is_compact_fe_nested_in_cluster(fe_compact, k_g, cl));
        if !nested {
            non_nested_intercept_dims.push(dim);
        }
    }
    let eff_fe_dof = hdfe.non_nested_absorbed_dof(&non_nested_intercept_dims)?;
    Ok((n_eff - (rank as f64) - (eff_fe_dof as f64)).max(1.0))
}

/// Assemble a complete [`FeGlmFit`] from a converged IRLS outcome and prepared sample.
#[allow(
    clippy::too_many_arguments,
    reason = "shared post-IRLS assembly for FeGlmModel, FePoissonModel, and FeNegBinModel"
)]
fn assemble_feglm_fit(
    mut sample: PreparedSample,
    irls: IrlsOutcome,
    family: GlmFamily,
    link: GlmLink,
    config: &FeGlmConfig,
    encoding: Option<FormulaEncoding>,
    extra_param_for_ic: usize,
) -> SoResult<FeGlmFit> {
    let n_act = sample.y_act.len();
    let p = sample.x_act_cols.len();
    let inner_cg_tol = config.inner_cg_tol();
    let w_obs_vec: Vec<f64> = match sample.active_weights_norm {
        Some(ref w) => w.clone(),
        None => vec![1.0_f64; n_act],
    };

    // Final working weights and concentrated X_tilde^* at converged (eta, mu).
    let mut w_tilde_star = Vec::with_capacity(n_act);
    let mut sqrt_w_star = Vec::with_capacity(n_act);
    for i in 0..n_act {
        let dmu = link.dmu_deta_with_mean(irls.eta[i], Some(irls.mu[i]));
        let var = family.variance(irls.mu[i]).max(1e-300);
        let wt = w_obs_vec[i] * ((dmu * dmu) / var).max(1e-14);
        w_tilde_star.push(wt);
        sqrt_w_star.push(wt.sqrt());
    }

    let x_col_refs: Vec<&[f64]> = sample.x_act_cols.iter().map(Vec::as_slice).collect();
    let x_tilde_star_cols: Vec<Vec<f64>> = if let Some(ref mut h) = sample.hdfe {
        h.demean_active_with_weights(&x_col_refs, &w_tilde_star, Some(inner_cg_tol))?
            .0
    } else {
        sample.x_act_cols.clone()
    };

    // Final column-equilibrated QR factorization (with S1 CG-noise column zeroing)
    // for exact rank, aliasing, and EIM bread.
    let (x_qr_star, col_scales) =
        build_scaled_weighted_design(&sample.x_act_cols, &x_tilde_star_cols, &sqrt_w_star);
    let qr_star = ColPivQrSolver::factor(x_qr_star.as_ref(), Some(1e-10))?;
    let rank = qr_star.rank();
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "FeGlmModel: final concentrated design matrix has numerical rank 0".to_owned(),
        ));
    }

    let mut aliased = vec![true; p];
    for col in qr_star.independent_columns() {
        aliased[col] = false;
    }
    let mut coefficients = irls.beta;
    for (c, &is_al) in coefficients.iter_mut().zip(aliased.iter()) {
        if is_al {
            *c = 0.0;
        }
    }

    let absorbed_dof = sample.hdfe.as_ref().map_or(0, |h| h.absorbed_dof);
    let fe_group_counts = sample
        .hdfe
        .as_ref()
        .map_or_else(Vec::new, |h| h.group_counts.clone());
    let connected_components = sample.hdfe.as_ref().map_or(0, |h| h.connected_components);

    let df_resid = sample.n_eff - (rank as f64) - (absorbed_dof as f64);
    if df_resid <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "FeGlmModel residual degrees of freedom".to_owned(),
            required: rank + absorbed_dof + 1,
            actual: sample.n_eff as usize,
        });
    }

    let bread_eq = qr_star.xtx_pinv()?;
    let mut bread = Mat::from_fn(p, p, |i, j| {
        if aliased[i] || aliased[j] {
            0.0
        } else {
            (bread_eq[(i, j)] / col_scales[i]) / col_scales[j]
        }
    });
    symmetrize(&mut bread)?;

    // Exact fe_fitted = eta - offset - X * beta.
    let xb = mat_vec_mul(sample.x_act_mat.as_ref(), &coefficients)?;
    let fe_fitted: Vec<f64> = (0..n_act)
        .map(|i| irls.eta[i] - sample.offset_act.as_deref().map_or(0.0, |o| o[i]) - xb[i])
        .collect();

    // Residuals & dispersion scale.
    let mut pearson_chi2_eq = 0.0_f64;
    let mut deviance_residuals = Vec::with_capacity(n_act);
    let mut pearson_residuals = Vec::with_capacity(n_act);
    let mut working_residuals = Vec::with_capacity(n_act);

    for i in 0..n_act {
        let yi = sample.y_act[i];
        let mi = irls.mu[i];
        let ei = irls.eta[i];
        let wi_eq = w_obs_vec[i];
        let wi_raw = wi_eq * sample.weight_scale;
        let var = family.variance(mi).max(1e-300);
        let dmu = link.dmu_deta_with_mean(ei, Some(mi));
        let resid = yi - mi;
        pearson_chi2_eq += wi_eq * (resid * resid) / var;
        let udev = family.unit_deviance(yi, mi);
        deviance_residuals.push(resid.signum() * (wi_raw * udev).max(0.0).sqrt());
        pearson_residuals.push(wi_raw.sqrt() * resid / var.sqrt());
        working_residuals.push(resid / dmu);
    }

    let is_fixed_dispersion = match config.scale_method {
        ScaleMethod::Auto => family.has_unit_dispersion(),
        ScaleMethod::Fixed(_) => true,
        ScaleMethod::Pearson | ScaleMethod::Deviance => false,
    };
    let scale_eq = match config.scale_method {
        ScaleMethod::Auto => {
            if family.has_unit_dispersion() {
                1.0
            } else {
                pearson_chi2_eq / df_resid
            }
        }
        ScaleMethod::Pearson => pearson_chi2_eq / df_resid,
        ScaleMethod::Deviance => irls.deviance_eq / df_resid,
        ScaleMethod::Fixed(s) => s / sample.weight_scale,
    };
    let scale = match config.scale_method {
        ScaleMethod::Auto if family.has_unit_dispersion() => 1.0,
        ScaleMethod::Fixed(s) => s,
        _ => scale_eq * sample.weight_scale,
    };
    let deviance = irls.deviance_eq * sample.weight_scale;
    let pearson_chi2 = pearson_chi2_eq * sample.weight_scale;

    // Concentrated active EIM scores: s_i = w_i^{obs} * x_tilde_i^* * (y_i - mu_i) * mu'_i / V(mu_i).
    let scores = Mat::from_fn(n_act, p, |i, j| {
        if aliased[j] {
            return 0.0;
        }
        let yi = sample.y_act[i];
        let mi = irls.mu[i];
        let dmu = link.dmu_deta_with_mean(irls.eta[i], Some(mi));
        let var = family.variance(mi).max(1e-300);
        w_obs_vec[i] * x_tilde_star_cols[j][i] * ((yi - mi) * dmu / var)
    });

    // Leverage diagonal only needed for unabsorbed (absorbed_dof == 0) HC2..HC4.
    let hat_diag = if absorbed_dof == 0 && sample.weight_kind != WeightKind::Sampling {
        let mut h = qr_star.hat_diag()?;
        if sample.weight_kind == WeightKind::Frequency {
            for (hi, &wi) in h.iter_mut().zip(w_obs_vec.iter()) {
                *hi /= wi;
            }
        }
        Some(h)
    } else {
        None
    };

    // Null models (intercept-only and FE-only p = 0) on A.
    let mu_null = fit_intercept_null_mu(
        &sample.y_act,
        sample.offset_act.as_deref(),
        sample.active_weights_norm.as_deref(),
        family,
        link,
    );
    let null_deviance_eq = compute_deviance(
        family,
        &sample.y_act,
        &mu_null,
        sample.active_weights_norm.as_deref(),
    );
    let null_deviance = null_deviance_eq * sample.weight_scale;

    let mu_fe_null = fit_fe_only_null_mu(
        &sample.y_act,
        sample.offset_act.as_deref(),
        sample.active_weights_norm.as_deref(),
        sample.hdfe.as_mut(),
        family,
        link,
        config,
    )?;
    let fe_null_deviance_eq = compute_deviance(
        family,
        &sample.y_act,
        &mu_fe_null,
        sample.active_weights_norm.as_deref(),
    );
    let fe_null_deviance = fe_null_deviance_eq * sample.weight_scale;

    // Mean-1 normalized weights for scale-invariant pseudo-R^2 under Analytic / Sampling weights.
    let w_mean1: Option<Vec<f64>> = if matches!(
        sample.weight_kind,
        WeightKind::Analytic | WeightKind::Sampling
    ) {
        let sum_w: f64 = w_obs_vec.iter().sum();
        let factor = (n_act as f64) / sum_w;
        Some(w_obs_vec.iter().map(|&wi| wi * factor).collect())
    } else {
        None
    };
    let ll_weights_for_r2 = match sample.weight_kind {
        WeightKind::Uniform => None,
        WeightKind::Frequency => sample.active_weights_norm.as_deref(),
        WeightKind::Analytic | WeightKind::Sampling => w_mean1.as_deref(),
    };
    let scale_for_r2 = match sample.weight_kind {
        WeightKind::Analytic | WeightKind::Sampling if !is_fixed_dispersion => {
            let sum_w: f64 = w_obs_vec.iter().sum();
            scale_eq * ((n_act as f64) / sum_w)
        }
        _ => scale,
    };

    let eval_ll = |mu_slice: &[f64], w_slice: Option<&[f64]>, sc: f64| -> SoResult<f64> {
        if let GlmFamily::NegativeBinomial { alpha } = family
            && alpha > 0.0
        {
            return Ok(
                nb2_loglik_and_derivs(&sample.y_act, mu_slice, w_slice, alpha.ln(), false)?
                    .log_likelihood,
            );
        }
        Ok(family.log_likelihood_typed(&sample.y_act, mu_slice, w_slice, sample.weight_kind, sc))
    };

    let ll_for_r2 = eval_ll(&irls.mu, ll_weights_for_r2, scale_for_r2)?;
    let ll_null_for_r2 = eval_ll(&mu_null, ll_weights_for_r2, scale_for_r2)?;
    let ll_fe_null_for_r2 = eval_ll(&mu_fe_null, ll_weights_for_r2, scale_for_r2)?;

    let mcfadden_r2 = if ll_null_for_r2.is_finite() && ll_null_for_r2.abs() > 1e-300 {
        1.0 - ll_for_r2 / ll_null_for_r2
    } else if null_deviance_eq > 0.0 {
        1.0 - irls.deviance_eq / null_deviance_eq
    } else {
        0.0
    };
    let within_pseudo_r2 = if ll_fe_null_for_r2.is_finite() && ll_fe_null_for_r2.abs() > 1e-300 {
        1.0 - ll_for_r2 / ll_fe_null_for_r2
    } else if fe_null_deviance_eq > 0.0 {
        1.0 - irls.deviance_eq / fe_null_deviance_eq
    } else {
        0.0
    };
    let squared_cor = compute_weighted_squared_cor(
        &sample.y_act,
        &irls.mu,
        sample.active_weights_norm.as_deref(),
    );

    let (log_likelihood, ll_null, ll_fe_null, aic, bic) =
        if sample.weight_kind == WeightKind::Sampling {
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
        } else {
            let k_ic = (rank + absorbed_dof + extra_param_for_ic) as f64;
            let aic_v = -2.0 * ll_for_r2 + 2.0 * k_ic;
            let bic_v = -2.0 * ll_for_r2 + sample.n_eff.ln() * k_ic;
            (ll_for_r2, ll_null_for_r2, ll_fe_null_for_r2, aic_v, bic_v)
        };

    let vcov_state = Arc::new(FeGlmVcovState {
        bread,
        scores,
        hat_diag,
        active_weights_norm: sample.active_weights_norm,
        weight_kind: sample.weight_kind,
        scale_eq,
        is_fixed_dispersion,
        has_zero_weight: sample.has_zero_weight,
        has_interior_drop_for_hac: sample.has_interior_drop_for_hac,
        n_eff: sample.n_eff,
        rank,
        absorbed_dof,
        df_resid,
        nested_fe_dof_adjust: config.nested_fe_dof_adjust,
        hdfe: sample.hdfe,
    });

    let (vcov, df_t) = vcov_state.compute_vcov(&sample.active_vcov)?;
    let mut std_errors = std_errors_from_vcov(vcov.as_ref());
    for (se, &is_al) in std_errors.iter_mut().zip(aliased.iter()) {
        if is_al {
            *se = 0.0;
        }
    }
    let (statistics, p_values, conf_int) = match df_t {
        Some(df) => t_inference(&coefficients, &std_errors, df, config.alpha)?,
        None => normal_inference(&coefficients, &std_errors, config.alpha)?,
    };

    let _ = sample.active_orig_indices;

    Ok(FeGlmFit {
        family,
        link,
        coefficients,
        aliased,
        vcov,
        vcov_kind: sample.active_vcov.to_vcov_kind(),
        std_errors,
        statistics,
        p_values,
        conf_int,
        mu: irls.mu,
        eta: irls.eta,
        fe_fitted,
        deviance,
        null_deviance,
        fe_null_deviance,
        log_likelihood,
        ll_null,
        ll_fe_null,
        mcfadden_r2,
        within_pseudo_r2,
        squared_cor,
        pearson_chi2,
        scale,
        is_fixed_dispersion,
        aic,
        bic,
        deviance_residuals,
        pearson_residuals,
        working_residuals,
        converged: irls.converged,
        iterations: irls.iterations,
        n_obs_input: sample.n_obs_input,
        n_obs_retained: sample.n_obs_retained,
        n_obs: n_act,
        n_eff: sample.n_eff,
        n_separated_dropped: sample.n_separated_dropped,
        separated_rows: sample.separated_rows,
        n_singletons_dropped: sample.n_singletons_dropped,
        active_mask: sample.active_mask,
        rank,
        absorbed_dof,
        fe_group_counts,
        connected_components,
        df_resid,
        df_t,
        weight_kind: sample.weight_kind,
        has_interior_omission: sample.has_interior_omission,
        col_names: sample.col_names,
        encoding,
        vcov_state: Some(vcov_state),
    })
}

fn fit_feglm_entry(
    caller: &str,
    y: &[f64],
    x: MatRef<'_, f64>,
    fe_groups: &[&[usize]],
    config: &FeGlmConfig,
    encoding: Option<FormulaEncoding>,
) -> SoResult<FeGlmFit> {
    let link = config.validate_core(caller)?;
    let mut sample = prepare_feglm_sample(
        caller,
        y,
        x,
        fe_groups,
        &[],
        config,
        link,
        None,
        None,
        false,
    )?;
    let irls = run_concentrated_fwl_irls(
        &sample.y_act,
        &sample.x_act_cols,
        sample.offset_act.as_deref(),
        sample.active_weights_norm.as_deref(),
        sample.hdfe.as_mut(),
        config.family,
        link,
        config.tol,
        config.max_iter,
        config.inner_cg_tol(),
        None,
    )?;
    assemble_feglm_fit(sample, irls, config.family, link, config, encoding, 0)
}

fn fit_feglm_formula_entry(
    caller: &str,
    formula: &str,
    table: &TableView<'_>,
    config: &FeGlmConfig,
) -> SoResult<FeGlmFit> {
    let parsed = Formula::parse(formula)?;
    fit_feglm_parsed_formula(caller, &parsed, table, config, false)
}

pub(crate) fn fit_feglm_parsed_formula(
    caller: &str,
    parsed: &Formula,
    table: &TableView<'_>,
    config: &FeGlmConfig,
    split_has_interior: bool,
) -> SoResult<FeGlmFit> {
    let link = config.validate_core(caller)?;
    let orig_nrows = table.nrows();
    if let Some(ref off) = config.offset
        && off.len() != orig_nrows
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} offset"),
            expected: orig_nrows,
            actual: off.len(),
        });
    }
    if let Some(w_raw) = config.weights.as_slice()
        && w_raw.len() != orig_nrows
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} weights"),
            expected: orig_nrows,
            actual: w_raw.len(),
        });
    }
    validate_feglm_formula_clauses(parsed, caller)?;
    parsed.validate_lossless_numeric_i64(caller, table)?;

    let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
    if let Some(ref off) = config.offset {
        aux_numeric.push(("offset", off.as_slice()));
    }
    if let Some(w_raw) = config.weights.as_slice() {
        aux_numeric.push(("weights", w_raw));
    }
    let dm = parsed.materialize_with_aux(table, config.missing, &aux_numeric, &[])?;
    let Some(ref y_col) = dm.y else {
        return Err(SoError::FormulaError(format!(
            "{caller} requires a two-sided formula with a response LHS"
        )));
    };
    if config.offset.is_some() && dm.offset.is_some() {
        return Err(SoError::InvalidInput(format!(
            "{caller}: offset cannot be specified in both the formula and FeGlmConfig::offset"
        )));
    }
    if dm.sunab.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: `sunab(...)` interaction-weighted event studies are only supported by FeOlsModel::fit_formula / feols_multi"
        )));
    }
    let y_vec = col_to_vec(y_col.as_ref());
    let fe_refs: Vec<&[usize]> = dm.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
    let has_interior = split_has_interior || dm.has_interior_omission();
    let weights_kept = config.weights.select_rows(&dm.kept_rows)?;

    let mut cfg = config.clone();
    cfg.col_names = Some(dm.col_names.clone());
    cfg.weights = weights_kept;
    cfg.missing = MissingPolicy::Raise;
    cfg.vcov = config.vcov.subset(&dm.kept_rows, orig_nrows)?;
    cfg.offset = if let Some(ref off) = config.offset {
        Some(dm.kept_rows.iter().map(|&i| off[i]).collect())
    } else {
        dm.offset
    };

    let mut sample = prepare_feglm_sample(
        caller,
        &y_vec,
        dm.x.as_ref(),
        &fe_refs,
        &dm.fe_slopes,
        &cfg,
        link,
        Some(orig_nrows),
        Some(&dm.kept_rows),
        has_interior,
    )?;
    let irls = run_concentrated_fwl_irls(
        &sample.y_act,
        &sample.x_act_cols,
        sample.offset_act.as_deref(),
        sample.active_weights_norm.as_deref(),
        sample.hdfe.as_mut(),
        cfg.family,
        link,
        cfg.tol,
        cfg.max_iter,
        cfg.inner_cg_tol(),
        None,
    )?;
    assemble_feglm_fit(sample, irls, cfg.family, link, &cfg, Some(dm.encoding), 0)
}

// ============================================================================
// FeNegBinModel: Step-0 Overdispersion Boundary & Alternating Profile MLE
// ============================================================================

/// Maximize 1D NB2 profile log-likelihood over $\phi = \ln \alpha \in [\text{NB2\_PHI\_MIN}, \text{NB2\_PHI\_MAX}]$
/// at fixed $\hat{\mu}$ via damped Newton with bracketed safeguard.
fn maximize_nb2_phi_1d(
    y_act: &[f64],
    mu: &[f64],
    w_obs_opt: Option<&[f64]>,
    phi_init: f64,
) -> SoResult<(f64, so_reg::Nb2LogLikEval)> {
    let w_sum: f64 = match w_obs_opt {
        Some(w) => w.iter().sum(),
        None => y_act.len() as f64,
    };
    let mut phi = phi_init.clamp(NB2_PHI_MIN, NB2_PHI_MAX);
    let mut ev = nb2_loglik_and_derivs(y_act, mu, w_obs_opt, phi, true)?;

    // Track bracket around the maximizer if a sign change in d_ll/d_phi is observed.
    let mut lo_bracket: Option<f64> = None;
    let mut hi_bracket: Option<f64> = None;

    for _ in 0..50 {
        let g = ev.d_ll_dphi;
        let h = ev.d2_ll_dphi2;
        if !g.is_finite() || !h.is_finite() {
            break;
        }
        if g > 0.0 {
            lo_bracket = Some(lo_bracket.map_or(phi, |b| b.max(phi)));
        } else if g < 0.0 {
            hi_bracket = Some(hi_bracket.map_or(phi, |b| b.min(phi)));
        }

        let at_lo_boundary = phi <= NB2_PHI_MIN + 1e-12 && g <= 0.0;
        let at_hi_boundary = phi >= NB2_PHI_MAX - 1e-12 && g >= 0.0;
        if at_lo_boundary || at_hi_boundary || g.abs() <= 1e-12 * (w_sum + 1.0) {
            break;
        }

        let mut step = if h < -1e-15 {
            (-g / h).clamp(-3.0, 3.0)
        } else {
            g.signum() * 1.0
        };
        if step * g <= 0.0 {
            step = g.signum() * 0.5;
        }

        // Keep trial strictly inside any known sign-change bracket.
        if let (Some(lo), Some(hi)) = (lo_bracket, hi_bracket)
            && hi > lo
        {
            let target = phi + step;
            if target <= lo || target >= hi {
                step = 0.5 * (lo + hi) - phi;
            }
        }

        let mut lam = 1.0_f64;
        let mut accepted = false;
        for _ in 0..=25 {
            let phi_try = (phi + lam * step).clamp(NB2_PHI_MIN, NB2_PHI_MAX);
            let ev_try = nb2_loglik_and_derivs(y_act, mu, w_obs_opt, phi_try, false)?;
            if ev_try.delta_ll.is_finite()
                && ev_try.delta_ll >= ev.delta_ll - 1e-13 * (ev.delta_ll.abs() + 1.0)
            {
                let moved = (phi_try - phi).abs();
                phi = phi_try;
                ev = nb2_loglik_and_derivs(y_act, mu, w_obs_opt, phi, true)?;
                accepted = true;
                if moved <= 1e-12 {
                    return Ok((phi, ev));
                }
                break;
            }
            lam *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    Ok((phi, ev))
}

fn fit_fenegbin_core(
    mut sample: PreparedSample,
    config: &FeGlmConfig,
    encoding: Option<FormulaEncoding>,
) -> SoResult<FeNegBinFit> {
    let n_act = sample.y_act.len();
    let inner_cg_tol = config.inner_cg_tol();
    let w_obs_opt = sample.active_weights_norm.as_deref();

    // Step 0: Fit FePoissonModel on A to obtain PPML (beta^(0), eta^(0), mu^(0)).
    let pois_irls = run_concentrated_fwl_irls(
        &sample.y_act,
        &sample.x_act_cols,
        sample.offset_act.as_deref(),
        w_obs_opt,
        sample.hdfe.as_mut(),
        GlmFamily::Poisson,
        GlmLink::Log,
        config.tol,
        config.max_iter,
        inner_cg_tol,
        None,
    )?;

    // Exact boundary score S_0 = 0.5 * sum_i w_i * ((y_i - mu_i)^2 - y_i).
    let mut s0 = 0.0_f64;
    let mut mom_num = 0.0_f64;
    let mut mom_den = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for i in 0..n_act {
        let wi = w_obs_opt.map_or(1.0, |w| w[i]);
        let yi = sample.y_act[i];
        let mi = pois_irls.mu[i];
        let diff_sq = (yi - mi) * (yi - mi);
        s0 += wi * (diff_sq - yi);
        mom_num += wi * (diff_sq - mi);
        mom_den += wi * mi * mi;
        w_sum += wi;
    }
    s0 *= 0.5;

    if !s0.is_finite() || s0 <= 0.0 {
        let glm = assemble_feglm_fit(
            sample,
            pois_irls,
            GlmFamily::Poisson,
            GlmLink::Log,
            config,
            encoding,
            0,
        )?;
        return Ok(FeNegBinFit {
            glm,
            alpha: 0.0,
            theta: f64::INFINITY,
            theta_std_error: None,
            poisson_boundary: true,
            outer_iterations: 0,
        });
    }

    // Method-of-moments initialization clamped to [0.05, 50.0].
    let alpha_init = if mom_den > 0.0 && mom_num.is_finite() {
        (mom_num / mom_den).clamp(0.05, 50.0)
    } else {
        0.5
    };
    let mut phi = alpha_init.ln();
    let mut beta = pois_irls.beta.clone();
    let mut eta = pois_irls.eta.clone();
    let mut mu = pois_irls.mu.clone();

    let ev_init = nb2_loglik_and_derivs(&sample.y_act, &mu, w_obs_opt, phi, false)?;
    let mut ll_prev = ev_init.log_likelihood;
    let outer_max = config.max_iter.max(60);
    let mut last_irls = pois_irls.clone();
    let mut outer_iters = 0usize;
    let mut converged_outer = false;
    let mut hit_boundary = false;

    for outer in 1..=outer_max {
        outer_iters = outer;
        let phi_prev = phi;
        let beta_prev = beta.clone();

        let (phi_new, ev_phi) = maximize_nb2_phi_1d(&sample.y_act, &mu, w_obs_opt, phi)?;
        phi = phi_new;

        if phi <= NB2_PHI_MIN + 1e-9 && ev_phi.delta_ll <= 1e-10 * w_sum {
            hit_boundary = true;
            break;
        }

        let alpha_cur = phi.exp();
        let nb_family = GlmFamily::NegativeBinomial { alpha: alpha_cur };
        let irls = run_concentrated_fwl_irls(
            &sample.y_act,
            &sample.x_act_cols,
            sample.offset_act.as_deref(),
            w_obs_opt,
            sample.hdfe.as_mut(),
            nb_family,
            GlmLink::Log,
            config.tol,
            config.max_iter,
            inner_cg_tol,
            Some((&beta, &eta)),
        )?;

        beta.clone_from(&irls.beta);
        eta.clone_from(&irls.eta);
        mu.clone_from(&irls.mu);
        last_irls = irls;

        let ev_after = nb2_loglik_and_derivs(&sample.y_act, &mu, w_obs_opt, phi, true)?;
        let ll_cur = ev_after.log_likelihood;
        let rel_ll = (ll_cur - ll_prev).abs() / (ll_cur.abs() + 0.1);
        let d_phi = (phi - phi_prev).abs();
        let max_dbeta = beta
            .iter()
            .zip(beta_prev.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let max_beta = beta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let rel_beta = max_dbeta / (max_beta + 1.0);
        ll_prev = ll_cur;

        if rel_ll <= config.tol
            && d_phi <= config.tol
            && rel_beta <= config.tol
            && ev_after.d_ll_dphi.abs() <= 1e-7 * (w_sum + 1.0)
        {
            // One final exact 1D phi polish at the converged mu.
            let (phi_pol, ev_pol) = maximize_nb2_phi_1d(&sample.y_act, &mu, w_obs_opt, phi)?;
            if phi_pol <= NB2_PHI_MIN + 1e-9 && ev_pol.delta_ll <= 1e-10 * w_sum {
                hit_boundary = true;
            } else {
                phi = phi_pol;
            }
            converged_outer = true;
            break;
        }
    }

    if hit_boundary {
        let glm = assemble_feglm_fit(
            sample,
            pois_irls,
            GlmFamily::Poisson,
            GlmLink::Log,
            config,
            encoding,
            0,
        )?;
        return Ok(FeNegBinFit {
            glm,
            alpha: 0.0,
            theta: f64::INFINITY,
            theta_std_error: None,
            poisson_boundary: true,
            outer_iterations: outer_iters,
        });
    }

    if !converged_outer {
        return Err(SoError::ConvergenceFailure {
            algorithm: "HDFE-NB2 alternating profile MLE".to_owned(),
            iterations: outer_iters,
            detail: format!("failed to converge within {outer_max} outer profile iterations"),
        });
    }

    let alpha_hat = phi.exp();
    let theta_hat = 1.0 / alpha_hat;

    // Lawless (1987) Fisher-orthogonal theta SE: None for Analytic / Sampling (preserves w -> c*w).
    let theta_std_error = if matches!(
        sample.weight_kind,
        WeightKind::Analytic | WeightKind::Sampling
    ) {
        None
    } else {
        let ev_se = nb2_loglik_and_derivs(
            &sample.y_act,
            &last_irls.mu,
            sample.active_weights_norm.as_deref(),
            phi,
            true,
        )?;
        if ev_se.d2_ll_dphi2.is_finite() && ev_se.d2_ll_dphi2 < 0.0 {
            Some(theta_hat * (-ev_se.d2_ll_dphi2).powf(-0.5))
        } else {
            None
        }
    };

    let nb_family = GlmFamily::NegativeBinomial { alpha: alpha_hat };
    let glm = assemble_feglm_fit(
        sample,
        last_irls,
        nb_family,
        GlmLink::Log,
        config,
        encoding,
        1,
    )?;

    Ok(FeNegBinFit {
        glm,
        alpha: alpha_hat,
        theta: theta_hat,
        theta_std_error,
        poisson_boundary: false,
        outer_iterations: outer_iters,
    })
}

fn fit_fenegbin_entry(
    caller: &str,
    y: &[f64],
    x: MatRef<'_, f64>,
    fe_groups: &[&[usize]],
    config: &FeGlmConfig,
    encoding: Option<FormulaEncoding>,
) -> SoResult<FeNegBinFit> {
    let mut cfg = config.clone();
    cfg.family = GlmFamily::NegativeBinomial { alpha: 1.0 };
    cfg.link = Some(GlmLink::Log);
    let link = cfg.validate_core(caller)?;
    let sample = prepare_feglm_sample(caller, y, x, fe_groups, &[], &cfg, link, None, None, false)?;
    fit_fenegbin_core(sample, &cfg, encoding)
}

fn fit_fenegbin_formula_entry(
    caller: &str,
    formula: &str,
    table: &TableView<'_>,
    config: &FeGlmConfig,
) -> SoResult<FeNegBinFit> {
    let parsed = Formula::parse(formula)?;
    fit_fenegbin_parsed_formula(caller, &parsed, table, config, false)
}

pub(crate) fn fit_fenegbin_parsed_formula(
    caller: &str,
    parsed: &Formula,
    table: &TableView<'_>,
    config: &FeGlmConfig,
    split_has_interior: bool,
) -> SoResult<FeNegBinFit> {
    let mut cfg_in = config.clone();
    cfg_in.family = GlmFamily::NegativeBinomial { alpha: 1.0 };
    cfg_in.link = Some(GlmLink::Log);
    let link = cfg_in.validate_core(caller)?;

    let orig_nrows = table.nrows();
    if let Some(ref off) = cfg_in.offset
        && off.len() != orig_nrows
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} offset"),
            expected: orig_nrows,
            actual: off.len(),
        });
    }
    if let Some(w_raw) = cfg_in.weights.as_slice()
        && w_raw.len() != orig_nrows
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{caller} weights"),
            expected: orig_nrows,
            actual: w_raw.len(),
        });
    }
    validate_feglm_formula_clauses(parsed, caller)?;
    parsed.validate_lossless_numeric_i64(caller, table)?;

    let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
    if let Some(ref off) = cfg_in.offset {
        aux_numeric.push(("offset", off.as_slice()));
    }
    if let Some(w_raw) = cfg_in.weights.as_slice() {
        aux_numeric.push(("weights", w_raw));
    }
    let dm = parsed.materialize_with_aux(table, cfg_in.missing, &aux_numeric, &[])?;
    let Some(ref y_col) = dm.y else {
        return Err(SoError::FormulaError(format!(
            "{caller} requires a two-sided formula with a response LHS"
        )));
    };
    if cfg_in.offset.is_some() && dm.offset.is_some() {
        return Err(SoError::InvalidInput(format!(
            "{caller}: offset cannot be specified in both the formula and FeGlmConfig::offset"
        )));
    }
    if dm.sunab.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: `sunab(...)` interaction-weighted event studies are only supported by FeOlsModel::fit_formula / feols_multi"
        )));
    }
    let y_vec = col_to_vec(y_col.as_ref());
    let fe_refs: Vec<&[usize]> = dm.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
    let has_interior = split_has_interior || dm.has_interior_omission();
    let weights_kept = cfg_in.weights.select_rows(&dm.kept_rows)?;

    let mut cfg = cfg_in.clone();
    cfg.col_names = Some(dm.col_names.clone());
    cfg.weights = weights_kept;
    cfg.missing = MissingPolicy::Raise;
    cfg.vcov = cfg_in.vcov.subset(&dm.kept_rows, orig_nrows)?;
    cfg.offset = if let Some(ref off) = cfg_in.offset {
        Some(dm.kept_rows.iter().map(|&i| off[i]).collect())
    } else {
        dm.offset
    };

    let sample = prepare_feglm_sample(
        caller,
        &y_vec,
        dm.x.as_ref(),
        &fe_refs,
        &dm.fe_slopes,
        &cfg,
        link,
        Some(orig_nrows),
        Some(&dm.kept_rows),
        has_interior,
    )?;
    fit_fenegbin_core(sample, &cfg, Some(dm.encoding))
}
