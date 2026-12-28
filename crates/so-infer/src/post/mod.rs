//! Model-agnostic, exact automatic-differentiation post-estimation engine
//! (`predictions`, `comparisons`, `slopes`, `hypotheses` + Schuirmann TOST, `datagrid`)
//! with composable `so-infer` influence-function, resampling, and posterior coupling.
//!
//! Implements the architectural specification in ADR-006:
//! - Exact forward-mode [`so_autodiff::Dual`] and [`so_autodiff::HyperDual`] derivatives
//!   (zero finite-difference step-size fragility or tail-clamping kinks).
//! - Single-index $O(Np)$ zero-$N \times p$-Jacobian-allocation fast paths via
//!   [`SingleIndexPredictor`] and BLAS-2/3 `so-linalg` primitives.
//! - Predictor-only [`so_formula::FormulaEncoding`] evaluation with `ADR-005` active-set
//!   ($w_i > 0$) power-of-two equilibrated weights and unconditional `±Inf` refusal.
//! - First-order [`Estimate`] composition under both [`VarianceScope::Conditional`] (default,
//!   matching R `marginaleffects` and `statsmodels`) and [`VarianceScope::Unconditional`]
//!   (superpopulation expectation matching Stata `vce(unconditional)`), plus paired
//!   [`crate::ResamplingPlan`] and Bayesian [`crate::PosteriorDrawPlan`] adapters.

pub mod datagrid;
pub mod eval;
pub mod hypotheses;

#[cfg(test)]
mod tests;

use std::f64::consts::FRAC_1_SQRT_2;
use std::fmt;
use std::sync::Arc;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use so_autodiff::{Dual, HyperDual};
use so_core::{
    ColumnView, ConfInt, MissingPolicy, SoError, SoResult, Table, TableView, VcovKind, WeightKind,
    Weights, validate_finite_slice,
};
use so_dist::{ContinuousDist, StudentT};
use so_formula::{DualDesignEval, FormulaEncoding};
use so_linalg::{
    Mat, MatRef, SymEigSolver, mat_mul, mat_vec_mul, max_asymmetry, pow2_exponent, quad_form,
    scale_by_pow2_exp, symmetrize, validate_finite_mat,
};
use so_special::{NeumaierSum, erfc, norm_isf, norm_sf};

use crate::estimate::Estimate;
use crate::sample::Rows;
use crate::stage::StageIdentity;

pub use datagrid::{DataGridOptions, DataGridResult, GridValue, datagrid, datagrid_for_model};
pub use eval::{
    avg_comparisons, avg_comparisons_bootstrap, avg_comparisons_estimates,
    avg_comparisons_posterior, avg_predictions, avg_predictions_bootstrap,
    avg_predictions_estimates, avg_predictions_posterior, avg_slopes, avg_slopes_bootstrap,
    avg_slopes_estimates, avg_slopes_posterior, comparisons, predictions, slopes,
};
pub use hypotheses::{
    HypothesisOptions, HypothesisResult, HypothesisRow, JointWaldTest, hypotheses,
    hypotheses_posterior,
};

/// Scale on which model predictions, comparisons, and slopes are evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictScale {
    /// Expected outcome / response scale $\mu_i = g^{-1}(\eta_i)$ (default).
    #[default]
    Response,
    /// Linear predictor / link scale $\eta_i = x_i^\top \beta + o_i$.
    Link,
}

impl fmt::Display for PredictScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Response => f.write_str("response"),
            Self::Link => f.write_str("link"),
        }
    }
}

/// Variance scope for post-estimation uncertainty quantification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarianceScope {
    /// Treat covariates $X_G$ as fixed design points (default; matches R `marginaleffects`,
    /// `statsmodels`, and Stata `margins` default).
    #[default]
    Conditional,
    /// Include superpopulation covariate sampling variance $\frac{1}{n}(\psi_i - \bar{\psi})$
    /// via [`Estimate::weighted_mean`] + [`ComposablePostStage::pullback_param_gradient`]
    /// (matches Stata `vce(unconditional)`).
    Unconditional,
}

impl fmt::Display for VarianceScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Conditional => f.write_str("conditional"),
            Self::Unconditional => f.write_str("unconditional"),
        }
    }
}

/// Reference distribution used for Wald p-values, confidence intervals, and TOST tests.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", content = "df", rename_all = "snake_case")]
pub enum InferenceDist {
    /// Asymptotic standard normal distribution ($z$-statistics; default).
    #[default]
    Normal,
    /// Student-$t$ distribution with positive finite degrees of freedom $\nu > 0$.
    StudentT(f64),
}

impl InferenceDist {
    /// Validate that `StudentT` degrees of freedom are finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] for invalid `df`.
    pub fn validate(self) -> SoResult<()> {
        if let Self::StudentT(df) = self {
            if !df.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "student_t df".to_owned(),
                    index: 0,
                });
            }
            if df <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "StudentT degrees of freedom must be strictly positive, got {df}"
                )));
            }
        }
        Ok(())
    }

    /// Tail-safe upper survival probability $P(T > x)$.
    pub(crate) fn sf(self, x: f64) -> SoResult<f64> {
        match self {
            Self::Normal => Ok(norm_sf(x)),
            Self::StudentT(df) => Ok(StudentT::new(df)?.sf(x)),
        }
    }

    /// Exact two-sided p-value $2 P(T > |stat|)$ using tail-safe survival functions.
    pub(crate) fn two_sided_p(self, stat: f64) -> SoResult<f64> {
        if !stat.is_finite() {
            return Err(SoError::NumericalInstability(
                "test statistic is non-finite".to_owned(),
            ));
        }
        match self {
            Self::Normal => Ok(erfc(stat.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0)),
            Self::StudentT(df) => {
                let p = 2.0 * StudentT::new(df)?.sf(stat.abs());
                Ok(p.clamp(0.0, 1.0))
            }
        }
    }

    /// Positive two-sided critical value $c$ such that $P(|T| \le c) = \texttt{conf\_level}$.
    pub(crate) fn two_sided_crit(self, conf_level: f64) -> SoResult<f64> {
        if !conf_level.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "conf_level".to_owned(),
                index: 0,
            });
        }
        if conf_level <= 0.0 || conf_level >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "conf_level must lie strictly in (0, 1), got {conf_level}"
            )));
        }
        let half_alpha = 0.5 * (1.0 - conf_level);
        match self {
            Self::Normal => Ok(norm_isf(half_alpha)),
            Self::StudentT(df) => Ok(StudentT::new(df)?.isf(half_alpha)),
        }
    }
}

/// Contrast transformation applied to counterfactual predictions $(p_1, p_0)$.
#[derive(Clone, Default)]
pub enum ContrastKind {
    /// Additive difference $p_1 - p_0$ (unit-average and marginal coincide).
    #[default]
    Difference,
    /// Unit-level ratio $p_1 / p_0$ (averaged across active units in `avg_comparisons`).
    Ratio,
    /// Marginal ratio of averages $\bar{p}_1 / \bar{p}_0$ (g-computation).
    RatioAvg,
    /// Unit-level log-ratio $\ln(p_1 / p_0)$.
    LnRatio,
    /// Marginal log-ratio of averages $\ln(\bar{p}_1 / \bar{p}_0)$.
    LnRatioAvg,
    /// Unit-level relative lift $(p_1 - p_0) / p_0$.
    Lift,
    /// Marginal relative lift of averages $(\bar{p}_1 - \bar{p}_0) / \bar{p}_0$.
    LiftAvg,
    /// Unit-level odds ratio $\exp(\operatorname{logit}(p_1) - \operatorname{logit}(p_0))$.
    OddsRatio,
    /// Marginal odds ratio of averages $\exp(\operatorname{logit}(\bar{p}_1) - \operatorname{logit}(\bar{p}_0))$.
    OddsRatioAvg,
    /// Unit-level log-odds ratio $\operatorname{logit}(p_1) - \operatorname{logit}(p_0)$.
    LnOddsRatio,
    /// Marginal log-odds ratio of averages $\operatorname{logit}(\bar{p}_1) - \operatorname{logit}(\bar{p}_0)$.
    LnOddsRatioAvg,
    /// Custom smooth dual transformation $h(p_1, p_0)$ applied unit-wise.
    Custom(Arc<dyn Fn(Dual, Dual) -> SoResult<Dual> + Send + Sync>),
}

impl ContrastKind {
    /// Wrap a smooth dual contrast closure into [`ContrastKind::Custom`].
    pub fn custom<F>(f: F) -> Self
    where
        F: Fn(Dual, Dual) -> SoResult<Dual> + Send + Sync + 'static,
    {
        Self::Custom(Arc::new(f))
    }

    /// Return `true` when this contrast applies $h(\bar{p}_1, \bar{p}_0)$ to group averages
    /// rather than averaging unit contrasts $h(p_{1i}, p_{0i})$.
    #[inline]
    #[must_use]
    pub const fn is_marginal_avg(&self) -> bool {
        matches!(
            self,
            Self::RatioAvg
                | Self::LnRatioAvg
                | Self::LiftAvg
                | Self::OddsRatioAvg
                | Self::LnOddsRatioAvg
        )
    }

    /// Return a short canonical identifier for this contrast kind.
    #[inline]
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Difference => "difference",
            Self::Ratio => "ratio",
            Self::RatioAvg => "ratio_avg",
            Self::LnRatio => "ln_ratio",
            Self::LnRatioAvg => "ln_ratio_avg",
            Self::Lift => "lift",
            Self::LiftAvg => "lift_avg",
            Self::OddsRatio => "odds_ratio",
            Self::OddsRatioAvg => "odds_ratio_avg",
            Self::LnOddsRatio => "ln_odds_ratio",
            Self::LnOddsRatioAvg => "ln_odds_ratio_avg",
            Self::Custom(_) => "custom",
        }
    }
}

impl fmt::Debug for ContrastKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Custom(_) => f.write_str("ContrastKind::Custom(<fn>)"),
            other => write!(f, "ContrastKind::{}", other.as_str()),
        }
    }
}

impl fmt::Display for ContrastKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Derivative / elasticity estimand computed by [`slopes`] and [`avg_slopes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlopeKind {
    /// Partial derivative $\partial y / \partial x$ (default).
    #[default]
    DyDx,
    /// Full elasticity $\partial \ln |y| / \partial \ln |x| = (x / y) \, (\partial y / \partial x)$.
    EyEx,
    /// Semi-elasticity $\partial \ln |y| / \partial x = (1 / y) \, (\partial y / \partial x)$.
    EyDx,
    /// Semi-elasticity $\partial y / \partial \ln |x| = x \, (\partial y / \partial x)$.
    DyEx,
}

impl SlopeKind {
    /// Canonical lowercase label matching R `marginaleffects` and `statsmodels`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DyDx => "dydx",
            Self::EyEx => "eyex",
            Self::EyDx => "eydx",
            Self::DyEx => "dyex",
        }
    }
}

impl fmt::Display for SlopeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Strategy used by [`datagrid()`] to fill non-overridden columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridMode {
    /// Hold unspecified numeric columns at active weighted means and categorical/boolean columns
    /// at active weighted modes (default).
    #[default]
    MeanOrMode,
    /// Form the Cartesian product of all observed categorical/boolean predictor levels plus user
    /// overrides, holding continuous numeric predictors at active weighted means.
    Balanced,
    /// Kronecker-replicate the retained observed sample for each grid combination, overriding
    /// only the specified columns and carrying replicated observation weights.
    Counterfactual,
}

/// Counterfactual shift or contrast pair specification for [`comparisons`] / [`avg_comparisons`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariableShift {
    /// Unit forward step $x_i + 1$ vs $x_i$ (default for continuous numeric predictors).
    #[default]
    Unit,
    /// Forward step $x_i + \delta$ vs $x_i$ (requires finite $\delta \ne 0$).
    Step(f64),
    /// Centered one-SD shift $x_i + s_x / 2$ vs $x_i - s_x / 2$.
    Sd,
    /// Interquartile counterfactual $Q_{0.75}$ vs $Q_{0.25}$.
    Iqr,
    /// Observed active range counterfactual $\max(x)$ vs $\min(x)$.
    MinMax,
    /// Explicit numeric counterfactual pair `(low, high)` comparing $f(\text{high})$ vs $f(\text{low})$.
    Values(f64, f64),
    /// Explicit categorical level pair `(reference, target)` comparing $f(\text{target})$ vs $f(\text{reference})$.
    Levels(String, String),
    /// Compare every non-baseline observed level against the first/reference level.
    FactorReference,
    /// Compare all unordered observed level pairs `(level[i], level[j])` with `i < j`.
    FactorPairwise,
    /// Compare consecutive observed levels `(level[k - 1], level[k])`.
    FactorSequential,
}

/// Schuirmann Two One-Sided Tests (TOST) equivalence result for bounds `(low, high)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TostResult {
    /// Lower equivalence margin $\delta_{\text{low}}$.
    pub low: f64,
    /// Upper equivalence margin $\delta_{\text{high}}$ (`low < high`).
    pub high: f64,
    /// Non-inferiority test statistic $(\hat{\delta} - \delta_{\text{low}}) / \mathrm{SE}$.
    pub stat_non_inf: f64,
    /// Non-inferiority p-value $S_{\text{ref}}(t_{\text{inf}})$.
    pub p_non_inf: f64,
    /// Non-superiority test statistic $(\hat{\delta} - \delta_{\text{high}}) / \mathrm{SE}$.
    pub stat_non_sup: f64,
    /// Non-superiority p-value $S_{\text{ref}}(-t_{\text{sup}})$.
    pub p_non_sup: f64,
    /// Overall TOST equivalence p-value $\max(p_{\text{non\_inf}}, p_{\text{non\_sup}})$.
    pub p_equiv: f64,
}

/// Configuration options for [`predictions`], [`comparisons`], [`slopes`], and `avg_*` queries.
#[derive(Debug, Clone, PartialEq)]
pub struct PostOptions {
    /// Evaluation scale (`Response` default, or `Link`).
    pub scale: PredictScale,
    /// Missing-value policy (`MissingPolicy::Raise` default on explicit `newdata`/`datagrid`).
    pub missing: MissingPolicy,
    /// Observation weights used for `avg_*` aggregation and `Sd`/`Iqr`/`MinMax` shifts.
    pub weights: Weights,
    /// Optional subgrouping columns for `avg_*` queries (sorted lexicographically).
    pub by: Vec<String>,
    /// Confidence interval coverage level in `(0, 1)` (default `0.95`).
    pub conf_level: f64,
    /// Reference distribution (`None` defaults to [`InferenceDist::Normal`]).
    pub dist: Option<InferenceDist>,
    /// Null hypothesis value for two-sided Wald tests (default `0.0`).
    pub null_value: f64,
    /// Optional Schuirmann TOST equivalence bounds `(low, high)` (`low < high`).
    pub equivalence: Option<(f64, f64)>,
    /// Optional explicit per-row offset override aligned with `newdata`.
    pub offset: Option<Vec<f64>>,
    /// Control whether to materialize the full covariance matrix for unit-level queries.
    /// `None` materializes for `<= 256` rows and streams SEs only above that threshold.
    pub compute_vcov: Option<bool>,
}

impl Default for PostOptions {
    fn default() -> Self {
        Self {
            scale: PredictScale::Response,
            missing: MissingPolicy::Raise,
            weights: Weights::Uniform,
            by: Vec::new(),
            conf_level: 0.95,
            dist: None,
            null_value: 0.0,
            equivalence: None,
            offset: None,
            compute_vcov: None,
        }
    }
}

impl PostOptions {
    /// Create default [`PostOptions`] (`Response`, `MissingPolicy::Raise`, `Weights::Uniform`, `conf_level = 0.95`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set evaluation scale (`Response` or `Link`).
    #[must_use]
    pub fn with_scale(mut self, scale: PredictScale) -> Self {
        self.scale = scale;
        self
    }

    /// Set missing-value policy (`Raise` or `Omit`; `Propagate` is rejected).
    #[must_use]
    pub fn with_missing(mut self, missing: MissingPolicy) -> Self {
        self.missing = missing;
        self
    }

    /// Set `ADR-005` observation weights.
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set subgrouping columns for `avg_*` summaries.
    #[must_use]
    pub fn with_by<S: Into<String>>(mut self, by: impl IntoIterator<Item = S>) -> Self {
        self.by = by.into_iter().map(Into::into).collect();
        self
    }

    /// Set confidence level in `(0, 1)`.
    #[must_use]
    pub fn with_conf_level(mut self, conf_level: f64) -> Self {
        self.conf_level = conf_level;
        self
    }

    /// Set reference distribution (`Normal` or `StudentT(df)`).
    #[must_use]
    pub fn with_dist(mut self, dist: InferenceDist) -> Self {
        self.dist = Some(dist);
        self
    }

    /// Set null hypothesis value for two-sided Wald tests.
    #[must_use]
    pub fn with_null_value(mut self, null_value: f64) -> Self {
        self.null_value = null_value;
        self
    }

    /// Set Schuirmann TOST equivalence bounds `(low, high)`.
    #[must_use]
    pub fn with_equivalence(mut self, low: f64, high: f64) -> Self {
        self.equivalence = Some((low, high));
        self
    }

    /// Supply an explicit per-row offset override aligned with `newdata`.
    #[must_use]
    pub fn with_offset(mut self, offset: Vec<f64>) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Explicitly enable or disable full covariance matrix materialization on unit-level queries.
    #[must_use]
    pub fn with_compute_vcov(mut self, compute_vcov: bool) -> Self {
        self.compute_vcov = Some(compute_vcov);
        self
    }
}

/// Single output row of a [`PostResult`] table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostRow {
    /// Retained row index (`Some` for unit-level queries, `None` for `avg_*` summaries).
    pub row_id: Option<usize>,
    /// Focal predictor name (for `comparisons`/`slopes`) or `None` (for `predictions`).
    pub term: Option<String>,
    /// Contrast or slope description (e.g. `"0 -> 1"`, `"dydx"`, `"eyex"`).
    pub contrast: Option<String>,
    /// Subgroup `(column_name, formatted_value)` pairs in requested `by` order.
    pub by_values: Vec<(String, String)>,
    /// Point estimate.
    pub estimate: f64,
    /// Delta-method standard error.
    pub std_error: f64,
    /// Test statistic (`z` or `t`).
    pub statistic: f64,
    /// Two-sided p-value against `null_value`.
    pub p_value: f64,
    /// Confidence interval at `conf_level`.
    pub conf_int: ConfInt,
    /// Optional Schuirmann TOST equivalence test result.
    pub equivalence: Option<TostResult>,
}

/// Structured result returned by [`predictions`], [`comparisons`], [`slopes`], and `avg_*`.
///
/// Implements [`HypothesisTarget`] whenever [`Self::vcov`] is materialized, allowing direct
/// follow-up calls such as `hypotheses(&avg_preds, "b1 = b2", ...)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostResult {
    /// Result rows.
    pub rows: Vec<PostRow>,
    /// Canonical row labels aligned with `rows` and `vcov` (used by [`HypothesisTarget`]).
    pub row_names: Vec<String>,
    /// Parameter-vector cache aligned with `rows` (`rows[i].estimate`), backing [`HypothesisTarget`].
    pub estimates: Vec<f64>,
    /// Materialized delta-method covariance matrix $\hat{V}_{\text{post}} = J_\theta \hat{V}_\theta J_\theta^\top$,
    /// or `None` for large unit-level streaming queries.
    pub vcov: Option<Mat<f64>>,
    /// Scale on which the estimand was evaluated.
    pub scale: PredictScale,
    /// Variance scope (`Conditional` or `Unconditional`).
    pub variance_scope: VarianceScope,
    /// Reference distribution used for inference.
    pub dist: InferenceDist,
    /// Underlying model VCOV kind.
    pub vcov_kind: VcovKind,
    /// Active observation weight semantics.
    pub weight_kind: WeightKind,
    /// Number of retained rows evaluated.
    pub n_obs: usize,
    /// Number of strictly positive active rows (`w_i > 0`).
    pub n_active: usize,
}

impl PostResult {
    /// Number of result rows.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Return `true` if the result contains zero rows.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Point estimates slice aligned with `rows`.
    #[inline]
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.estimates
    }

    /// Collect standard errors aligned with `rows`.
    #[must_use]
    pub fn std_errors(&self) -> Vec<f64> {
        self.rows.iter().map(|r| r.std_error).collect()
    }
}

impl fmt::Display for PostResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "PostResult (n_rows={}, scale={}, scope={}, vcov={})",
            self.rows.len(),
            self.scale,
            self.variance_scope,
            self.vcov_kind
        )?;
        for (name, row) in self.row_names.iter().zip(self.rows.iter()) {
            writeln!(
                f,
                "  {name}: est={:.6}, se={:.6}, stat={:.4}, p={:.4e}, CI=[{:.6}, {:.6}]",
                row.estimate,
                row.std_error,
                row.statistic,
                row.p_value,
                row.conf_int.lower,
                row.conf_int.upper
            )?;
        }
        Ok(())
    }
}

/// Narrow contract exposing a parameter vector and covariance matrix for [`hypotheses()`].
///
/// Implemented by all [`DifferentiablePredictor`] models and by [`PostResult`].
pub trait HypothesisTarget {
    /// Canonical parameter names of length `p`.
    fn param_names(&self) -> &[String];

    /// Parameter estimate vector $\hat{\theta} \in \mathbb{R}^p$.
    fn params(&self) -> &[f64];

    /// Symmetric positive-semidefinite parameter covariance $\hat{V}_\theta \in \mathbb{R}^{p \times p}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if the target does not carry a materialized covariance matrix.
    fn vcov(&self) -> SoResult<MatRef<'_, f64>>;

    /// Active VCOV estimator kind.
    fn vcov_kind(&self) -> VcovKind;

    /// Observation weight semantics used in estimation.
    fn weight_kind(&self) -> WeightKind;

    /// Optional residual degrees of freedom $\nu$ for Student-$t$ / $F$ inference.
    fn residual_df(&self) -> Option<f64> {
        None
    }

    /// Whether the underlying parameter fit is full rank (`rank == p`).
    ///
    /// Returning `false` causes post-estimation and [`hypotheses()`] to fail explicitly with
    /// [`SoError::SingularMatrix`] rather than emitting invalid zero standard errors.
    fn is_full_rank(&self) -> bool {
        true
    }
}

impl HypothesisTarget for PostResult {
    fn param_names(&self) -> &[String] {
        &self.row_names
    }

    fn params(&self) -> &[f64] {
        &self.estimates
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.vcov.as_ref().map(Mat::as_ref).ok_or_else(|| {
            SoError::InvalidInput(
                "PostResult does not carry a materialized covariance matrix; set PostOptions::with_compute_vcov(true) or use avg_* summaries"
                    .to_owned(),
            )
        })
    }

    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }

    fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        match self.dist {
            InferenceDist::Normal => None,
            InferenceDist::StudentT(df) => Some(df),
        }
    }

    fn is_full_rank(&self) -> bool {
        true
    }
}

/// Materialized predictor design matrix, optional offset vector, and retained row indices.
pub type SingleIndexDesign = (Mat<f64>, Option<Vec<f64>>, Vec<usize>);

/// Chunked unit-level values, standard errors, and retained row indices.
pub type UnitChunkedEval = (Vec<f64>, Vec<f64>, Vec<usize>);

/// Active group `(local_indices, weights)` pairs built dynamically from `kept_rows`.
pub type ActiveGroupWeights = Vec<(Vec<usize>, Vec<f64>)>;

/// Unit-level predictions and optional exact parameter Jacobian returned by [`DifferentiablePredictor`].
#[derive(Debug, Clone)]
pub struct PredictionEval {
    /// Predictions $\psi_i(\hat{\theta})$ aligned with `kept_rows`.
    pub values: Vec<f64>,
    /// Exact parameter Jacobian $\partial \psi_i / \partial \theta$ of shape `(kept_rows.len(), p)`.
    pub jacobian: Option<Mat<f64>>,
    /// Zero-based retained row indices from the input [`TableView`].
    pub kept_rows: Vec<usize>,
}

/// Weighted-average post-estimation quantity and its exact parameter gradient.
#[derive(Debug, Clone)]
pub struct AvgPredictionEval {
    /// Weighted average point estimate $\bar{\psi}_G(\hat{\theta})$.
    pub value: f64,
    /// Exact parameter gradient $\nabla_\theta \bar{\psi}_G(\hat{\theta}) \in \mathbb{R}^p$.
    pub grad: Vec<f64>,
}

/// Unit-level predictions, exact covariate slopes, and optional parameter Jacobians.
#[derive(Debug, Clone)]
pub struct SlopeEval {
    /// Predictions $y_i(\hat{\theta}) = f(\hat{\theta}; x_i, o_i)$.
    pub predictions: Vec<f64>,
    /// Exact covariate partial derivatives $s_{ik}(\hat{\theta}) = \partial f / \partial x_{ik}$.
    pub slopes: Vec<f64>,
    /// Exact parameter Jacobian $\partial y_i / \partial \theta$ of shape `(kept_rows.len(), p)`.
    pub pred_jacobian: Option<Mat<f64>>,
    /// Exact parameter Jacobian $\partial s_{ik} / \partial \theta$ of shape `(kept_rows.len(), p)`.
    pub slope_jacobian: Option<Mat<f64>>,
    /// Zero-based retained row indices from the input [`TableView`].
    pub kept_rows: Vec<usize>,
}

/// General model-agnostic contract for exact automatic-differentiation post-estimation.
///
/// Models whose predictions depend on parameters through a single linear index
/// $\eta_i = \phi(x_i)^\top \beta + o_i$ should implement [`SingleIndexPredictor`] instead,
/// which automatically supplies this trait with the $O(Np)$ zero-$N\times p$-Jacobian-allocation
/// `HyperDual` fast path.
pub trait DifferentiablePredictor: HypothesisTarget {
    /// Optional fitted [`FormulaEncoding`] enabling formula-aware predictor-only evaluation,
    /// [`datagrid()`] construction, and [`FormulaEncoding::transform_dual_wrt`] covariate slopes.
    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        None
    }

    /// Whether `iv_endog` columns participate in the predictor design (`true` for `IvFit`).
    fn include_iv_endog_in_predictors(&self) -> bool {
        false
    }

    /// Raw predictor column names used when `formula_encoding()` is `None`.
    ///
    /// Defaults to `self.param_names()`. Models whose `params()` include non-covariate
    /// nuisance parameters (e.g., `AftFit` with `log(sigma)`, `q`, or piecewise baseline
    /// `log_hazard[m]`) override this to return only covariate column names so
    /// [`datagrid_for_model`] ignores unrelated columns matching nuisance names.
    fn raw_predictor_names(&self) -> &[String] {
        self.param_names()
    }

    /// Evaluate predictions $\psi_i(\hat{\theta})$ and optionally the exact parameter Jacobian
    /// $J_\theta \in \mathbb{R}^{n_{\text{ret}} \times p}$ on `newdata`.
    ///
    /// # Errors
    ///
    /// Propagates formula, missing-data, non-finite, or unsupported-scale errors.
    fn eval_predictions_and_grad(
        &self,
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        need_grad: bool,
    ) -> SoResult<PredictionEval>;

    /// Evaluate predictions $\psi_i(\theta)$ at an arbitrary parameter vector `theta` of length `p`.
    ///
    /// Used by [`crate::ResamplingPlan`] and [`crate::PosteriorDrawPlan`] post-estimation adapters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `theta.len() != self.params().len()` or propagates
    /// evaluation errors.
    fn eval_predictions_at_params(
        &self,
        theta: &[f64],
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<(Vec<f64>, Vec<usize>)>;

    /// Evaluate weighted averages and exact parameter gradients across one or more row groups
    /// (`groups[g] = (local_indices_in_kept_rows, weights)`), returning
    /// `(group_results, unit_predictions, kept_rows)`.
    ///
    /// Note that `weights` may be any finite signed weights (e.g., normalized group weights
    /// $\tilde{w}_i$ for `avg_predictions`, or chain-rule adjoints $\tilde{w}_i h_1(p_{1i}, p_{0i})$
    /// for `avg_comparisons`).
    ///
    /// # Errors
    ///
    /// Propagates evaluation or linear-algebra errors.
    fn eval_grouped_weighted_predictions_and_grad(
        &self,
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        groups: &[(&[usize], &[f64])],
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let eval =
            self.eval_predictions_and_grad(newdata, scale, missing, offset_override, true)?;
        let p = self.params().len();
        let jac = eval.jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput("DifferentiablePredictor did not return Jacobian".to_owned())
        })?;
        let mut out = Vec::with_capacity(groups.len());
        validate_group_slices(
            groups,
            eval.values.len(),
            "eval_grouped_weighted_predictions_and_grad",
        )?;
        for &(indices, weights) in groups {
            let mut val_sum = NeumaierSum::new();
            let mut w_full = vec![0.0_f64; eval.values.len()];
            for (&idx, &w) in indices.iter().zip(weights.iter()) {
                val_sum.add(w * eval.values[idx]);
                w_full[idx] += w;
            }
            let val = val_sum.sum();
            let grad = mat_vec_mul(jac.as_ref().transpose(), &w_full)?;
            if !val.is_finite() || grad.len() != p || grad.iter().any(|g| !g.is_finite()) {
                return Err(SoError::NumericalInstability(
                    "non-finite grouped weighted prediction or gradient".to_owned(),
                ));
            }
            out.push(AvgPredictionEval { value: val, grad });
        }
        Ok((out, eval.values, eval.kept_rows))
    }

    /// Single-pass variant of [`Self::eval_grouped_weighted_predictions_and_grad`] that invokes
    /// `build_groups(&kept_rows)` once `kept_rows` is known, avoiding redundant design-matrix
    /// materialization and inverse-link evaluation.
    ///
    /// # Errors
    ///
    /// Propagates evaluation, grouping, or linear-algebra errors.
    fn eval_grouped_weighted_predictions_with_builder(
        &self,
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        build_groups: &mut dyn FnMut(&[usize]) -> SoResult<ActiveGroupWeights>,
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let eval =
            self.eval_predictions_and_grad(newdata, scale, missing, offset_override, true)?;
        let p = self.params().len();
        let jac = eval.jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput("DifferentiablePredictor did not return Jacobian".to_owned())
        })?;
        let groups = build_groups(&eval.kept_rows)?;
        let group_slices: Vec<(&[usize], &[f64])> = groups
            .iter()
            .map(|(idx, w)| (idx.as_slice(), w.as_slice()))
            .collect();
        validate_group_slices(
            &group_slices,
            eval.values.len(),
            "eval_grouped_weighted_predictions_with_builder",
        )?;
        let mut out = Vec::with_capacity(groups.len());
        for (indices, weights) in &groups {
            let mut val_sum = NeumaierSum::new();
            let mut w_full = vec![0.0_f64; eval.values.len()];
            for (&idx, &w) in indices.iter().zip(weights.iter()) {
                val_sum.add(w * eval.values[idx]);
                w_full[idx] += w;
            }
            let val = val_sum.sum();
            let grad = mat_vec_mul(jac.as_ref().transpose(), &w_full)?;
            if !val.is_finite() || grad.len() != p || grad.iter().any(|g| !g.is_finite()) {
                return Err(SoError::NumericalInstability(
                    "non-finite grouped weighted prediction or gradient".to_owned(),
                ));
            }
            out.push(AvgPredictionEval { value: val, grad });
        }
        Ok((out, eval.values, eval.kept_rows))
    }

    /// Evaluate predictions $y_i$, exact covariate slopes $s_{ik} = \partial y_i / \partial x_{ik}$,
    /// and optionally their exact parameter Jacobians on `newdata`.
    ///
    /// # Errors
    ///
    /// Refuses categorical/boolean variables and non-differentiable kinks with [`SoError::InvalidInput`].
    fn eval_slopes_and_grad(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        need_grad: bool,
    ) -> SoResult<SlopeEval>;

    /// Evaluate predictions $y_i(\theta)$ and covariate slopes $s_{ik}(\theta)$ at an arbitrary
    /// parameter vector `theta` of length `p`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `theta.len() != self.params().len()` or propagates
    /// evaluation errors.
    fn eval_slopes_at_params(
        &self,
        theta: &[f64],
        newdata: &TableView<'_>,
        var_name: &str,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<(Vec<f64>, Vec<f64>, Vec<usize>)>;

    /// Evaluate weighted-average slopes/elasticities (`SlopeKind`) and exact parameter gradients
    /// across active groups (`groups[g] = (local_indices_in_kept_rows, normalized_weights)`),
    /// returning `(group_results, unit_psi_on_kept_rows, kept_rows)`.
    ///
    /// Domain guards (`x_i == 0` for `EyEx`/`DyEx`, `y_i == 0` for `EyEx`/`EyDx`) are checked
    /// **strictly** on rows belonging to `groups` (excluding dead `w_i = 0` rows).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on zero denominators on active rows, categorical variables,
    /// or kinks, or [`SoError::NumericalInstability`] on overflow.
    #[allow(
        clippy::too_many_arguments,
        reason = "grouped slope evaluation needs model inputs, target variable, slope kind, scale, policy, offsets, and active groups"
    )]
    fn eval_grouped_avg_slopes_and_grad(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        kind: SlopeKind,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        groups: &[(&[usize], &[f64])],
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let eval =
            self.eval_slopes_and_grad(newdata, var_name, scale, missing, offset_override, true)?;
        let n_kept = eval.kept_rows.len();
        let p = self.params().len();
        let pred_jac = eval.pred_jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput("DifferentiablePredictor did not return pred_jacobian".to_owned())
        })?;
        let slope_jac = eval.slope_jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput(
                "DifferentiablePredictor did not return slope_jacobian".to_owned(),
            )
        })?;
        let x_raw = if matches!(kind, SlopeKind::DyDx) {
            None
        } else {
            Some(extract_numeric_column_on_rows(
                newdata,
                var_name,
                &eval.kept_rows,
            )?)
        };

        validate_group_slices(groups, n_kept, "eval_grouped_avg_slopes_and_grad")?;
        let mut unit_psi = vec![0.0_f64; n_kept];
        let mut out = Vec::with_capacity(groups.len());

        for &(indices, weights) in groups {
            let mut val_sum = NeumaierSum::new();
            let mut u_pred = vec![0.0_f64; n_kept];
            let mut v_slope = vec![0.0_f64; n_kept];

            for (&idx, &w) in indices.iter().zip(weights.iter()) {
                let yi = eval.predictions[idx];
                let si = eval.slopes[idx];
                let xi = x_raw.as_ref().map_or(0.0, |v| v[idx]);
                let (psi_i, du_i, dv_i) =
                    slope_kind_value_and_chain_weights(kind, xi, yi, si, eval.kept_rows[idx])?;
                unit_psi[idx] = psi_i;
                val_sum.add(w * psi_i);
                u_pred[idx] += w * du_i;
                v_slope[idx] += w * dv_i;
            }

            let val = val_sum.sum();
            let g_pred = mat_vec_mul(pred_jac.as_ref().transpose(), &u_pred)?;
            let g_slope = mat_vec_mul(slope_jac.as_ref().transpose(), &v_slope)?;
            let mut grad = Vec::with_capacity(p);
            for j in 0..p {
                let gj = g_pred[j] + g_slope[j];
                if !gj.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "non-finite grouped average slope gradient".to_owned(),
                    ));
                }
                grad.push(gj);
            }
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "non-finite grouped average slope".to_owned(),
                ));
            }
            out.push(AvgPredictionEval { value: val, grad });
        }

        Ok((out, unit_psi, eval.kept_rows))
    }

    /// Single-pass variant of [`Self::eval_grouped_avg_slopes_and_grad`] that invokes
    /// `build_groups(&kept_rows)` once `kept_rows` is known, avoiding redundant dual-design
    /// materialization and `HyperDual` evaluation.
    ///
    /// # Errors
    ///
    /// Propagates evaluation, grouping, domain, or numerical errors.
    #[allow(
        clippy::too_many_arguments,
        reason = "single-pass grouped slope evaluation needs model inputs, target variable, slope kind, scale, policy, offsets, and group builder"
    )]
    fn eval_grouped_avg_slopes_with_builder(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        kind: SlopeKind,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        build_groups: &mut dyn FnMut(&[usize]) -> SoResult<ActiveGroupWeights>,
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let eval =
            self.eval_slopes_and_grad(newdata, var_name, scale, missing, offset_override, true)?;
        let n_kept = eval.kept_rows.len();
        let p = self.params().len();
        let pred_jac = eval.pred_jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput("DifferentiablePredictor did not return pred_jacobian".to_owned())
        })?;
        let slope_jac = eval.slope_jacobian.as_ref().ok_or_else(|| {
            SoError::InvalidInput(
                "DifferentiablePredictor did not return slope_jacobian".to_owned(),
            )
        })?;
        let groups = build_groups(&eval.kept_rows)?;
        let group_slices: Vec<(&[usize], &[f64])> = groups
            .iter()
            .map(|(idx, w)| (idx.as_slice(), w.as_slice()))
            .collect();
        validate_group_slices(
            &group_slices,
            n_kept,
            "eval_grouped_avg_slopes_with_builder",
        )?;
        let x_raw = if matches!(kind, SlopeKind::DyDx) {
            None
        } else {
            Some(extract_numeric_column_on_rows(
                newdata,
                var_name,
                &eval.kept_rows,
            )?)
        };

        let mut unit_psi = vec![0.0_f64; n_kept];
        let mut out = Vec::with_capacity(groups.len());

        for (indices, weights) in &groups {
            let mut val_sum = NeumaierSum::new();
            let mut u_pred = vec![0.0_f64; n_kept];
            let mut v_slope = vec![0.0_f64; n_kept];

            for (&idx, &w) in indices.iter().zip(weights.iter()) {
                let yi = eval.predictions[idx];
                let si = eval.slopes[idx];
                let xi = x_raw.as_ref().map_or(0.0, |v| v[idx]);
                let (psi_i, du_i, dv_i) =
                    slope_kind_value_and_chain_weights(kind, xi, yi, si, eval.kept_rows[idx])?;
                unit_psi[idx] = psi_i;
                val_sum.add(w * psi_i);
                u_pred[idx] += w * du_i;
                v_slope[idx] += w * dv_i;
            }

            let val = val_sum.sum();
            let g_pred = mat_vec_mul(pred_jac.as_ref().transpose(), &u_pred)?;
            let g_slope = mat_vec_mul(slope_jac.as_ref().transpose(), &v_slope)?;
            let mut grad = Vec::with_capacity(p);
            for j in 0..p {
                let gj = g_pred[j] + g_slope[j];
                if !gj.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "non-finite grouped average slope gradient".to_owned(),
                    ));
                }
                grad.push(gj);
            }
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "non-finite grouped average slope".to_owned(),
                ));
            }
            out.push(AvgPredictionEval { value: val, grad });
        }

        Ok((out, unit_psi, eval.kept_rows))
    }

    /// Optional $O(N p^2)$ streaming fast path for unit-level predictions and standard errors
    /// in L2-sized chunks ($\le 1024$ rows) without allocating an $N \times p$ Jacobian matrix.
    ///
    /// # Errors
    ///
    /// Propagates evaluation or numerical errors.
    fn eval_unit_predictions_and_se_chunked(
        &self,
        _newdata: &TableView<'_>,
        _scale: PredictScale,
        _missing: MissingPolicy,
        _offset_override: Option<&[f64]>,
    ) -> SoResult<Option<UnitChunkedEval>> {
        Ok(None)
    }

    /// Optional $O(N p^2)$ streaming fast path for unit-level slopes/elasticities and standard
    /// errors in L2-sized chunks ($\le 1024$ rows) without allocating $N \times p$ Jacobians.
    ///
    /// # Errors
    ///
    /// Propagates evaluation, domain, or numerical errors.
    fn eval_unit_slopes_and_se_chunked(
        &self,
        _newdata: &TableView<'_>,
        _var_name: &str,
        _kind: SlopeKind,
        _scale: PredictScale,
        _missing: MissingPolicy,
        _offset_override: Option<&[f64]>,
    ) -> SoResult<Option<UnitChunkedEval>> {
        Ok(None)
    }

    /// Validate whether counterfactual comparisons or slopes with respect to `var_name` are
    /// identified for this model (default: `Ok(())`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] when `var_name` enters an unidentified
    /// absorbed fixed-effect or varying-slope specification.
    fn validate_focal_variable(&self, _var_name: &str) -> SoResult<()> {
        Ok(())
    }
}

/// Fast-path trait for single-index statistical models $\mu_i = g^{-1}(x_i^\top \beta + o_i)$.
///
/// Implementing [`SingleIndexPredictor`] automatically provides [`DifferentiablePredictor`]
/// using exact [`HyperDual`] inverse-link evaluation and zero-$N\times p$-Jacobian-allocation
/// BLAS-2/3 `so-linalg` GEMV/GEMM contractions ($O(Np)$ time, $O(N)$ scratch).
pub trait SingleIndexPredictor: HypothesisTarget {
    /// Evaluate the exact **unclamped** inverse-link map $\mu(\eta)$ (on `Response`) or
    /// identity $\eta$ (on `Link`) as a [`HyperDual`].
    ///
    /// Models without a well-defined response prediction (e.g., absorbed fixed-effects `FeOlsFit`
    /// with `absorbed_dof > 0`) should return [`SoError::UnsupportedOperation`] on
    /// [`PredictScale::Response`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for unsupported scales or
    /// [`SoError::NumericalInstability`] if link evaluation overflows.
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual>;

    /// Optional fitted [`FormulaEncoding`].
    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        None
    }

    /// Whether `iv_endog` columns participate in the predictor design (`true` for `IvFit`).
    fn include_iv_endog_in_predictors(&self) -> bool {
        false
    }

    /// Raw predictor column names used when `formula_encoding()` is `None`.
    ///
    /// Defaults to `self.param_names()`. Override on models whose `params()` include
    /// nuisance parameters (e.g., `AftFit`).
    fn raw_predictor_names(&self) -> &[String] {
        self.param_names()
    }

    /// Materialize the predictor design matrix `(X, offset, kept_rows)` aligned with `params()`.
    ///
    /// Default implementation uses `formula_encoding().predictor_only(...)` when present, or
    /// extracts raw columns matching `param_names()` (treating `"(Intercept)"` as `1.0`).
    ///
    /// # Errors
    ///
    /// Propagates formula, missing-data, dimension, or non-finite errors.
    fn materialize_design(
        &self,
        newdata: &TableView<'_>,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<SingleIndexDesign> {
        default_materialize_single_index_design(
            self.formula_encoding(),
            self.param_names(),
            self.include_iv_endog_in_predictors(),
            newdata,
            missing,
            offset_override,
        )
    }

    /// Materialize the design matrix and exact partial derivative `(X, dX, offset, doffset, kept_rows)`
    /// with respect to continuous predictor `var_name`.
    ///
    /// # Errors
    ///
    /// Refuses categorical/boolean variables and non-differentiable kinks with [`SoError::InvalidInput`].
    fn materialize_dual_design(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<DualDesignEval> {
        default_materialize_single_index_dual_design(
            self.formula_encoding(),
            self.param_names(),
            self.include_iv_endog_in_predictors(),
            newdata,
            var_name,
            missing,
            offset_override,
        )
    }

    /// Validate whether counterfactual comparisons or slopes with respect to `var_name` are
    /// identified for this single-index model (default: `Ok(())`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] when `var_name` enters an unidentified
    /// absorbed fixed-effect or varying-slope specification.
    fn validate_focal_variable(&self, _var_name: &str) -> SoResult<()> {
        Ok(())
    }
}

/// Narrow capability trait connecting a `Sample`-backed fitted model stage to `so-infer`'s
/// composable [`Estimate`] and [`crate::UpstreamPullback`] influence-function algebra.
pub trait ComposablePostStage: DifferentiablePredictor {
    /// Shared [`StageIdentity`] token for deduplicating stage provenance in [`crate::EvidenceReport`].
    fn stage_identity(&self) -> &StageIdentity;

    /// Training [`Rows`] on the root [`crate::Sample`] used to fit this stage.
    fn training_rows(&self) -> &Rows;

    /// Pull back a post-estimation parameter gradient $J_\theta \in \mathbb{R}^p$ into a
    /// zero-value root-aligned upstream contribution [`Estimate`] carrying signed unit
    /// contributions $c_r = J_\theta \iota_r^{(\theta)}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `j_theta.len() != self.params().len()` or
    /// propagates numerical errors.
    fn pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate>;
}

/// Blanket [`DifferentiablePredictor`] implementation for every [`SingleIndexPredictor`]
/// delivering exact [`HyperDual`] derivatives and $O(Np)$ zero-$N\times p$-Jacobian-allocation
/// BLAS-2/3 fast paths.
impl<T: SingleIndexPredictor> DifferentiablePredictor for T {
    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        SingleIndexPredictor::formula_encoding(self)
    }

    fn include_iv_endog_in_predictors(&self) -> bool {
        SingleIndexPredictor::include_iv_endog_in_predictors(self)
    }

    fn raw_predictor_names(&self) -> &[String] {
        SingleIndexPredictor::raw_predictor_names(self)
    }

    fn validate_focal_variable(&self, var_name: &str) -> SoResult<()> {
        SingleIndexPredictor::validate_focal_variable(self, var_name)
    }

    fn eval_predictions_and_grad(
        &self,
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        need_grad: bool,
    ) -> SoResult<PredictionEval> {
        let (x, offset, kept_rows) = self.materialize_design(newdata, missing, offset_override)?;
        let beta = self.params();
        let n = x.nrows();
        let p = beta.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SingleIndexPredictor design columns vs params".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        let mut eta = mat_vec_mul(x.as_ref(), beta)?;
        if let Some(off) = &offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        let mut values = Vec::with_capacity(n);
        let mut mu_prime = if need_grad {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        for (i, &ei) in eta.iter().enumerate() {
            if !ei.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite linear predictor at retained row {i}"
                )));
            }
            let hd = self.eval_link_hyperdual(HyperDual::new(ei, 1.0, 0.0, 0.0), scale)?;
            if !hd.val.is_finite() || (need_grad && !hd.d1.is_finite()) {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite inverse-link evaluation at retained row {i}"
                )));
            }
            values.push(hd.val);
            if need_grad {
                mu_prime.push(hd.d1);
            }
        }
        let jacobian = if need_grad {
            let mut jac = Mat::<f64>::zeros(n, p);
            for j in 0..p {
                for i in 0..n {
                    let g = mu_prime[i] * x[(i, j)];
                    if !g.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "non-finite prediction Jacobian at ({i}, {j})"
                        )));
                    }
                    jac[(i, j)] = g;
                }
            }
            Some(jac)
        } else {
            None
        };
        Ok(PredictionEval {
            values,
            jacobian,
            kept_rows,
        })
    }

    fn eval_predictions_at_params(
        &self,
        theta: &[f64],
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<(Vec<f64>, Vec<usize>)> {
        let p = self.params().len();
        if theta.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "eval_predictions_at_params theta".to_owned(),
                expected: p,
                actual: theta.len(),
            });
        }
        validate_finite_slice("theta", theta)?;
        let (x, offset, kept_rows) = self.materialize_design(newdata, missing, offset_override)?;
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SingleIndexPredictor design columns vs theta".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        let mut eta = mat_vec_mul(x.as_ref(), theta)?;
        if let Some(off) = &offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        let mut values = Vec::with_capacity(eta.len());
        for (i, &ei) in eta.iter().enumerate() {
            if !ei.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite linear predictor at retained row {i}"
                )));
            }
            let hd = self.eval_link_hyperdual(HyperDual::constant(ei), scale)?;
            if !hd.val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite inverse-link evaluation at retained row {i}"
                )));
            }
            values.push(hd.val);
        }
        Ok((values, kept_rows))
    }

    fn eval_grouped_weighted_predictions_and_grad(
        &self,
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        groups: &[(&[usize], &[f64])],
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let (x, values, mu_prime, kept_rows) =
            eval_single_index_values_and_d1(self, newdata, scale, missing, offset_override)?;
        let out = contract_single_index_grouped_predictions(
            x.as_ref(),
            &values,
            &mu_prime,
            self.params().len(),
            groups,
        )?;
        Ok((out, values, kept_rows))
    }

    fn eval_grouped_weighted_predictions_with_builder(
        &self,
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        build_groups: &mut dyn FnMut(&[usize]) -> SoResult<ActiveGroupWeights>,
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let (x, values, mu_prime, kept_rows) =
            eval_single_index_values_and_d1(self, newdata, scale, missing, offset_override)?;
        let owned_groups = build_groups(&kept_rows)?;
        let group_slices: Vec<(&[usize], &[f64])> = owned_groups
            .iter()
            .map(|(idx, w)| (idx.as_slice(), w.as_slice()))
            .collect();
        let out = contract_single_index_grouped_predictions(
            x.as_ref(),
            &values,
            &mu_prime,
            self.params().len(),
            &group_slices,
        )?;
        Ok((out, values, kept_rows))
    }

    fn eval_slopes_and_grad(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        need_grad: bool,
    ) -> SoResult<SlopeEval> {
        let dual_eval =
            self.materialize_dual_design(newdata, var_name, missing, offset_override)?;
        let (x, dx, offset, doffset, kept_rows) = combine_dual_design_blocks(dual_eval)?;
        let beta = self.params();
        let n = x.nrows();
        let p = beta.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SingleIndexPredictor dual design columns vs params".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        let mut eta = mat_vec_mul(x.as_ref(), beta)?;
        let mut deta = mat_vec_mul(dx.as_ref(), beta)?;
        if let Some(off) = &offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        if let Some(doff) = &doffset {
            for (de, &do_i) in deta.iter_mut().zip(doff.iter()) {
                *de += do_i;
            }
        }

        let mut predictions = Vec::with_capacity(n);
        let mut slopes = Vec::with_capacity(n);
        let mut mu1 = if need_grad {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut mu2 = if need_grad {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };

        for i in 0..n {
            if !eta[i].is_finite() || !deta[i].is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite linear predictor or slope at retained row {i}"
                )));
            }
            let hd = self.eval_link_hyperdual(HyperDual::new(eta[i], 1.0, 1.0, 0.0), scale)?;
            let s_i = hd.d1 * deta[i];
            if !hd.val.is_finite()
                || !s_i.is_finite()
                || (need_grad && (!hd.d1.is_finite() || !hd.d12.is_finite()))
            {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite HyperDual link derivative at retained row {i}"
                )));
            }
            predictions.push(hd.val);
            slopes.push(s_i);
            if need_grad {
                mu1.push(hd.d1);
                mu2.push(hd.d12);
            }
        }

        let (pred_jacobian, slope_jacobian) = if need_grad {
            let mut pj = Mat::<f64>::zeros(n, p);
            let mut sj = Mat::<f64>::zeros(n, p);
            for j in 0..p {
                for i in 0..n {
                    let xij = x[(i, j)];
                    let dxij = dx[(i, j)];
                    let p_g = mu1[i] * xij;
                    let s_g = mu2[i] * deta[i] * xij + mu1[i] * dxij;
                    if !p_g.is_finite() || !s_g.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "non-finite slope Jacobian at ({i}, {j})"
                        )));
                    }
                    pj[(i, j)] = p_g;
                    sj[(i, j)] = s_g;
                }
            }
            (Some(pj), Some(sj))
        } else {
            (None, None)
        };

        Ok(SlopeEval {
            predictions,
            slopes,
            pred_jacobian,
            slope_jacobian,
            kept_rows,
        })
    }

    fn eval_slopes_at_params(
        &self,
        theta: &[f64],
        newdata: &TableView<'_>,
        var_name: &str,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<(Vec<f64>, Vec<f64>, Vec<usize>)> {
        let p = self.params().len();
        if theta.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "eval_slopes_at_params theta".to_owned(),
                expected: p,
                actual: theta.len(),
            });
        }
        validate_finite_slice("theta", theta)?;
        let dual_eval =
            self.materialize_dual_design(newdata, var_name, missing, offset_override)?;
        let (x, dx, offset, doffset, kept_rows) = combine_dual_design_blocks(dual_eval)?;
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SingleIndexPredictor dual design columns vs theta".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        let mut eta = mat_vec_mul(x.as_ref(), theta)?;
        let mut deta = mat_vec_mul(dx.as_ref(), theta)?;
        if let Some(off) = &offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        if let Some(doff) = &doffset {
            for (de, &do_i) in deta.iter_mut().zip(doff.iter()) {
                *de += do_i;
            }
        }
        let n = eta.len();
        let mut predictions = Vec::with_capacity(n);
        let mut slopes = Vec::with_capacity(n);
        for i in 0..n {
            if !eta[i].is_finite() || !deta[i].is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite linear predictor or slope at retained row {i}"
                )));
            }
            let hd = self.eval_link_hyperdual(HyperDual::new(eta[i], 1.0, 0.0, 0.0), scale)?;
            let s_i = hd.d1 * deta[i];
            if !hd.val.is_finite() || !s_i.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite slope evaluation at retained row {i}"
                )));
            }
            predictions.push(hd.val);
            slopes.push(s_i);
        }
        Ok((predictions, slopes, kept_rows))
    }

    fn eval_grouped_avg_slopes_and_grad(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        kind: SlopeKind,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        groups: &[(&[usize], &[f64])],
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let prepared = eval_single_index_slopes_hyperdual(
            self,
            newdata,
            var_name,
            scale,
            missing,
            offset_override,
        )?;
        let x_raw = if matches!(kind, SlopeKind::DyDx) {
            None
        } else {
            Some(extract_numeric_column_on_rows(
                newdata,
                var_name,
                &prepared.kept_rows,
            )?)
        };
        let (out, unit_psi) = contract_single_index_grouped_slopes(
            &prepared,
            x_raw.as_deref(),
            kind,
            self.params().len(),
            groups,
        )?;
        Ok((out, unit_psi, prepared.kept_rows))
    }

    fn eval_grouped_avg_slopes_with_builder(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        kind: SlopeKind,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
        build_groups: &mut dyn FnMut(&[usize]) -> SoResult<ActiveGroupWeights>,
    ) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>, Vec<usize>)> {
        let prepared = eval_single_index_slopes_hyperdual(
            self,
            newdata,
            var_name,
            scale,
            missing,
            offset_override,
        )?;
        let owned_groups = build_groups(&prepared.kept_rows)?;
        let group_slices: Vec<(&[usize], &[f64])> = owned_groups
            .iter()
            .map(|(idx, w)| (idx.as_slice(), w.as_slice()))
            .collect();
        let x_raw = if matches!(kind, SlopeKind::DyDx) {
            None
        } else {
            Some(extract_numeric_column_on_rows(
                newdata,
                var_name,
                &prepared.kept_rows,
            )?)
        };
        let (out, unit_psi) = contract_single_index_grouped_slopes(
            &prepared,
            x_raw.as_deref(),
            kind,
            self.params().len(),
            &group_slices,
        )?;
        Ok((out, unit_psi, prepared.kept_rows))
    }

    fn eval_unit_predictions_and_se_chunked(
        &self,
        newdata: &TableView<'_>,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<Option<UnitChunkedEval>> {
        let vcov = self.vcov()?;
        let (x, offset, kept_rows) = self.materialize_design(newdata, missing, offset_override)?;
        let beta = self.params();
        let n = x.nrows();
        let p = beta.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SingleIndexPredictor design columns vs params".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        let mut eta = mat_vec_mul(x.as_ref(), beta)?;
        if let Some(off) = &offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }

        const CHUNK: usize = 1024;
        let diag_sqrt = vcov_diag_sqrt(vcov);
        let mut values = Vec::with_capacity(n);
        let mut ses = Vec::with_capacity(n);
        let mut j_chunk = Mat::<f64>::zeros(CHUNK.min(n), p);

        let mut start = 0;
        while start < n {
            let end = (start + CHUNK).min(n);
            let len = end - start;
            if j_chunk.nrows() != len {
                j_chunk = Mat::<f64>::zeros(len, p);
            }
            for local_i in 0..len {
                let row = start + local_i;
                let ei = eta[row];
                if !ei.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "non-finite linear predictor at retained row {row}"
                    )));
                }
                let hd = self.eval_link_hyperdual(HyperDual::new(ei, 1.0, 0.0, 0.0), scale)?;
                if !hd.val.is_finite() || !hd.d1.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "non-finite inverse-link evaluation at retained row {row}"
                    )));
                }
                values.push(hd.val);
                for j in 0..p {
                    j_chunk[(local_i, j)] = hd.d1 * x[(row, j)];
                }
            }
            let jv = mat_mul(j_chunk.as_ref(), vcov)?;
            for local_i in 0..len {
                let mut var_sum = NeumaierSum::new();
                let mut abs_jv_j = 0.0_f64;
                let mut diag_s = 0.0_f64;
                for j in 0..p {
                    let prod = jv[(local_i, j)] * j_chunk[(local_i, j)];
                    var_sum.add(prod);
                    abs_jv_j += prod.abs();
                    diag_s += j_chunk[(local_i, j)].abs() * diag_sqrt[j];
                }
                let scale_ref = (diag_s * diag_s).max(abs_jv_j);
                ses.push(variance_to_se(
                    var_sum.sum(),
                    scale_ref,
                    "unit prediction SE",
                )?);
            }
            start = end;
        }
        Ok(Some((values, ses, kept_rows)))
    }

    fn eval_unit_slopes_and_se_chunked(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        kind: SlopeKind,
        scale: PredictScale,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<Option<UnitChunkedEval>> {
        let vcov = self.vcov()?;
        let dual_eval =
            self.materialize_dual_design(newdata, var_name, missing, offset_override)?;
        let (x, dx, offset, doffset, kept_rows) = combine_dual_design_blocks(dual_eval)?;
        let beta = self.params();
        let n = x.nrows();
        let p = beta.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SingleIndexPredictor dual design columns vs params".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        let mut eta = mat_vec_mul(x.as_ref(), beta)?;
        let mut deta = mat_vec_mul(dx.as_ref(), beta)?;
        if let Some(off) = &offset {
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        if let Some(doff) = &doffset {
            for (de, &do_i) in deta.iter_mut().zip(doff.iter()) {
                *de += do_i;
            }
        }
        let x_raw = if matches!(kind, SlopeKind::DyDx) {
            None
        } else {
            Some(extract_numeric_column_on_rows(
                newdata, var_name, &kept_rows,
            )?)
        };

        const CHUNK: usize = 1024;
        let diag_sqrt = vcov_diag_sqrt(vcov);
        let mut values = Vec::with_capacity(n);
        let mut ses = Vec::with_capacity(n);
        let mut j_chunk = Mat::<f64>::zeros(CHUNK.min(n), p);

        let mut start = 0;
        while start < n {
            let end = (start + CHUNK).min(n);
            let len = end - start;
            if j_chunk.nrows() != len {
                j_chunk = Mat::<f64>::zeros(len, p);
            }
            for local_i in 0..len {
                let row = start + local_i;
                if !eta[row].is_finite() || !deta[row].is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "non-finite linear predictor or slope at retained row {row}"
                    )));
                }
                let hd =
                    self.eval_link_hyperdual(HyperDual::new(eta[row], 1.0, 1.0, 0.0), scale)?;
                if !hd.val.is_finite() || !hd.d1.is_finite() || !hd.d12.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "non-finite HyperDual link derivative at retained row {row}"
                    )));
                }
                let si = hd.d1 * deta[row];
                let xi = x_raw.as_ref().map_or(0.0, |v| v[row]);
                let (psi_i, du_y, dv_s) =
                    slope_kind_value_and_chain_weights(kind, xi, hd.val, si, kept_rows[row])?;
                values.push(psi_i);
                let cx = dv_s * hd.d12 * deta[row] + du_y * hd.d1;
                let cdx = dv_s * hd.d1;
                for j in 0..p {
                    let g = cx * x[(row, j)] + cdx * dx[(row, j)];
                    if !g.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "non-finite unit slope Jacobian at ({row}, {j})"
                        )));
                    }
                    j_chunk[(local_i, j)] = g;
                }
            }
            let jv = mat_mul(j_chunk.as_ref(), vcov)?;
            for local_i in 0..len {
                let mut var_sum = NeumaierSum::new();
                let mut abs_jv_j = 0.0_f64;
                let mut diag_s = 0.0_f64;
                for j in 0..p {
                    let prod = jv[(local_i, j)] * j_chunk[(local_i, j)];
                    var_sum.add(prod);
                    abs_jv_j += prod.abs();
                    diag_s += j_chunk[(local_i, j)].abs() * diag_sqrt[j];
                }
                let scale_ref = (diag_s * diag_s).max(abs_jv_j);
                ses.push(variance_to_se(var_sum.sum(), scale_ref, "unit slope SE")?);
            }
            start = end;
        }
        Ok(Some((values, ses, kept_rows)))
    }
}

struct PreparedSingleIndexSlopes {
    x: Mat<f64>,
    dx: Mat<f64>,
    deta: Vec<f64>,
    y_vals: Vec<f64>,
    mu1: Vec<f64>,
    mu2: Vec<f64>,
    kept_rows: Vec<usize>,
}

type SingleIndexValuesD1 = (Mat<f64>, Vec<f64>, Vec<f64>, Vec<usize>);

fn eval_single_index_values_and_d1<T: SingleIndexPredictor>(
    model: &T,
    newdata: &TableView<'_>,
    scale: PredictScale,
    missing: MissingPolicy,
    offset_override: Option<&[f64]>,
) -> SoResult<SingleIndexValuesD1> {
    let (x, offset, kept_rows) = model.materialize_design(newdata, missing, offset_override)?;
    let beta = model.params();
    let n = x.nrows();
    let p = beta.len();
    if x.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "SingleIndexPredictor design columns vs params".to_owned(),
            expected: p,
            actual: x.ncols(),
        });
    }
    let mut eta = mat_vec_mul(x.as_ref(), beta)?;
    if let Some(off) = &offset {
        for (e, &o) in eta.iter_mut().zip(off.iter()) {
            *e += o;
        }
    }
    let mut values = Vec::with_capacity(n);
    let mut mu_prime = Vec::with_capacity(n);
    for (i, &ei) in eta.iter().enumerate() {
        if !ei.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "non-finite linear predictor at retained row {i}"
            )));
        }
        let hd = model.eval_link_hyperdual(HyperDual::new(ei, 1.0, 0.0, 0.0), scale)?;
        if !hd.val.is_finite() || !hd.d1.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "non-finite inverse-link evaluation at retained row {i}"
            )));
        }
        values.push(hd.val);
        mu_prime.push(hd.d1);
    }
    Ok((x, values, mu_prime, kept_rows))
}

fn validate_group_slices(groups: &[(&[usize], &[f64])], n: usize, context: &str) -> SoResult<()> {
    for &(indices, weights) in groups {
        if indices.len() != weights.len() {
            return Err(SoError::DimensionMismatch {
                context: format!("{context} group indices vs weights"),
                expected: indices.len(),
                actual: weights.len(),
            });
        }
        for &idx in indices {
            if idx >= n {
                return Err(SoError::InvalidInput(format!(
                    "{context}: group index {idx} out of bounds for {n} retained row(s)"
                )));
            }
        }
    }
    Ok(())
}

fn contract_single_index_grouped_predictions(
    x: MatRef<'_, f64>,
    values: &[f64],
    mu_prime: &[f64],
    p: usize,
    groups: &[(&[usize], &[f64])],
) -> SoResult<Vec<AvgPredictionEval>> {
    // Zero N x p Jacobian allocation: contract X^T u directly via BLAS-2 GEMV / BLAS-3 GEMM!
    let n = x.nrows();
    validate_group_slices(groups, n, "contract_single_index_grouped_predictions")?;
    let k_groups = groups.len();
    let mut out = Vec::with_capacity(k_groups);

    if k_groups == 1 {
        let (indices, weights) = groups[0];
        let mut val_sum = NeumaierSum::new();
        let mut u = vec![0.0_f64; n];
        for (&idx, &w) in indices.iter().zip(weights.iter()) {
            val_sum.add(w * values[idx]);
            u[idx] += w * mu_prime[idx];
        }
        let val = val_sum.sum();
        let grad = mat_vec_mul(x.transpose(), &u)?;
        if !val.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Err(SoError::NumericalInstability(
                "non-finite average prediction or gradient".to_owned(),
            ));
        }
        out.push(AvgPredictionEval { value: val, grad });
    } else if k_groups > 1 {
        let mut group_vals = Vec::with_capacity(k_groups);
        let mut u_mat = Mat::<f64>::zeros(n, k_groups);
        for (g, &(indices, weights)) in groups.iter().enumerate() {
            let mut val_sum = NeumaierSum::new();
            for (&idx, &w) in indices.iter().zip(weights.iter()) {
                val_sum.add(w * values[idx]);
                u_mat[(idx, g)] += w * mu_prime[idx];
            }
            group_vals.push(val_sum.sum());
        }
        let grads = mat_mul(x.transpose(), u_mat.as_ref())?;
        for (g, &val) in group_vals.iter().enumerate() {
            let mut grad = Vec::with_capacity(p);
            for j in 0..p {
                let gj = grads[(j, g)];
                if !gj.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "non-finite grouped average prediction gradient".to_owned(),
                    ));
                }
                grad.push(gj);
            }
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "non-finite grouped average prediction".to_owned(),
                ));
            }
            out.push(AvgPredictionEval { value: val, grad });
        }
    }
    Ok(out)
}

fn eval_single_index_slopes_hyperdual<T: SingleIndexPredictor>(
    model: &T,
    newdata: &TableView<'_>,
    var_name: &str,
    scale: PredictScale,
    missing: MissingPolicy,
    offset_override: Option<&[f64]>,
) -> SoResult<PreparedSingleIndexSlopes> {
    let dual_eval = model.materialize_dual_design(newdata, var_name, missing, offset_override)?;
    let (x, dx, offset, doffset, kept_rows) = combine_dual_design_blocks(dual_eval)?;
    let beta = model.params();
    let n = x.nrows();
    let p = beta.len();
    if x.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "SingleIndexPredictor dual design columns vs params".to_owned(),
            expected: p,
            actual: x.ncols(),
        });
    }
    let mut eta = mat_vec_mul(x.as_ref(), beta)?;
    let mut deta = mat_vec_mul(dx.as_ref(), beta)?;
    if let Some(off) = &offset {
        for (e, &o) in eta.iter_mut().zip(off.iter()) {
            *e += o;
        }
    }
    if let Some(doff) = &doffset {
        for (de, &do_i) in deta.iter_mut().zip(doff.iter()) {
            *de += do_i;
        }
    }
    let mut y_vals = Vec::with_capacity(n);
    let mut mu1 = Vec::with_capacity(n);
    let mut mu2 = Vec::with_capacity(n);
    for i in 0..n {
        if !eta[i].is_finite() || !deta[i].is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "non-finite linear predictor or slope at retained row {i}"
            )));
        }
        let hd = model.eval_link_hyperdual(HyperDual::new(eta[i], 1.0, 1.0, 0.0), scale)?;
        if !hd.val.is_finite() || !hd.d1.is_finite() || !hd.d12.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "non-finite HyperDual link derivative at retained row {i}"
            )));
        }
        y_vals.push(hd.val);
        mu1.push(hd.d1);
        mu2.push(hd.d12);
    }
    Ok(PreparedSingleIndexSlopes {
        x,
        dx,
        deta,
        y_vals,
        mu1,
        mu2,
        kept_rows,
    })
}

fn contract_single_index_grouped_slopes(
    prepared: &PreparedSingleIndexSlopes,
    x_raw: Option<&[f64]>,
    kind: SlopeKind,
    p: usize,
    groups: &[(&[usize], &[f64])],
) -> SoResult<(Vec<AvgPredictionEval>, Vec<f64>)> {
    // Exact HyperDual O(Np) zero-N×p-Jacobian-allocation fast path:
    // J_{beta, G} = X^T u + (dX)^T v (two BLAS-2 GEMVs or two BLAS-3 GEMMs).
    let n = prepared.x.nrows();
    validate_group_slices(groups, n, "contract_single_index_grouped_slopes")?;
    let k_groups = groups.len();
    let mut unit_psi = vec![0.0_f64; n];
    let mut out = Vec::with_capacity(k_groups);

    if k_groups == 1 {
        let (indices, weights) = groups[0];
        let mut val_sum = NeumaierSum::new();
        let mut u = vec![0.0_f64; n];
        let mut v = vec![0.0_f64; n];
        for (&idx, &w) in indices.iter().zip(weights.iter()) {
            let si = prepared.mu1[idx] * prepared.deta[idx];
            let xi = x_raw.map_or(0.0, |slice| slice[idx]);
            let (psi_i, du_y, dv_s) = slope_kind_value_and_chain_weights(
                kind,
                xi,
                prepared.y_vals[idx],
                si,
                prepared.kept_rows[idx],
            )?;
            unit_psi[idx] = psi_i;
            val_sum.add(w * psi_i);
            let u_i =
                w * (dv_s * prepared.mu2[idx] * prepared.deta[idx] + du_y * prepared.mu1[idx]);
            let v_i = w * dv_s * prepared.mu1[idx];
            if !u_i.is_finite() || !v_i.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite HyperDual slope weight at row {}",
                    prepared.kept_rows[idx]
                )));
            }
            u[idx] += u_i;
            v[idx] += v_i;
        }
        let val = val_sum.sum();
        let g_x = mat_vec_mul(prepared.x.as_ref().transpose(), &u)?;
        let g_dx = mat_vec_mul(prepared.dx.as_ref().transpose(), &v)?;
        let mut grad = Vec::with_capacity(p);
        for j in 0..p {
            let gj = g_x[j] + g_dx[j];
            if !gj.is_finite() {
                return Err(SoError::NumericalInstability(
                    "non-finite HyperDual average slope gradient".to_owned(),
                ));
            }
            grad.push(gj);
        }
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(
                "non-finite average slope".to_owned(),
            ));
        }
        out.push(AvgPredictionEval { value: val, grad });
    } else if k_groups > 1 {
        let mut group_vals = Vec::with_capacity(k_groups);
        let mut u_mat = Mat::<f64>::zeros(n, k_groups);
        let mut v_mat = Mat::<f64>::zeros(n, k_groups);
        for (g, &(indices, weights)) in groups.iter().enumerate() {
            let mut val_sum = NeumaierSum::new();
            for (&idx, &w) in indices.iter().zip(weights.iter()) {
                let si = prepared.mu1[idx] * prepared.deta[idx];
                let xi = x_raw.map_or(0.0, |slice| slice[idx]);
                let (psi_i, du_y, dv_s) = slope_kind_value_and_chain_weights(
                    kind,
                    xi,
                    prepared.y_vals[idx],
                    si,
                    prepared.kept_rows[idx],
                )?;
                unit_psi[idx] = psi_i;
                val_sum.add(w * psi_i);
                let u_i =
                    w * (dv_s * prepared.mu2[idx] * prepared.deta[idx] + du_y * prepared.mu1[idx]);
                let v_i = w * dv_s * prepared.mu1[idx];
                if !u_i.is_finite() || !v_i.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "non-finite HyperDual slope weight at row {}",
                        prepared.kept_rows[idx]
                    )));
                }
                u_mat[(idx, g)] += u_i;
                v_mat[(idx, g)] += v_i;
            }
            group_vals.push(val_sum.sum());
        }
        let gx = mat_mul(prepared.x.as_ref().transpose(), u_mat.as_ref())?;
        let gdx = mat_mul(prepared.dx.as_ref().transpose(), v_mat.as_ref())?;
        for (g, &val) in group_vals.iter().enumerate() {
            let mut grad = Vec::with_capacity(p);
            for j in 0..p {
                let gj = gx[(j, g)] + gdx[(j, g)];
                if !gj.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "non-finite grouped HyperDual average slope gradient".to_owned(),
                    ));
                }
                grad.push(gj);
            }
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "non-finite grouped average slope".to_owned(),
                ));
            }
            out.push(AvgPredictionEval { value: val, grad });
        }
    }

    Ok((out, unit_psi))
}

/// Validate a [`HypothesisTarget`]'s parameter names, finiteness, full-rank status,
/// `Sampling + Homoskedastic` exclusion, and covariance matrix symmetry / PSD condition.
pub(crate) fn validate_hypothesis_target<'a, T: HypothesisTarget + ?Sized>(
    target: &'a T,
    context: &str,
) -> SoResult<MatRef<'a, f64>> {
    let params = target.params();
    let names = target.param_names();
    let p = params.len();
    if p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: model has zero parameters"
        )));
    }
    if names.len() != p {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} param_names"),
            expected: p,
            actual: names.len(),
        });
    }
    validate_finite_slice("params", params)?;

    if !target.is_full_rank() {
        return Err(SoError::SingularMatrix(format!(
            "{context}: cannot perform post-estimation on a rank-deficient model (rank < {p})"
        )));
    }

    if target.weight_kind() == WeightKind::Sampling && target.vcov_kind() == VcovKind::Homoskedastic
    {
        return Err(SoError::InvalidInput(format!(
            "{context}: Weights::Sampling is incompatible with VcovKind::Homoskedastic; use a sandwich (HC0/HC1/Clustered) covariance estimator"
        )));
    }

    let vcov = target.vcov()?;
    if vcov.nrows() != p || vcov.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} vcov"),
            expected: p,
            actual: if vcov.nrows() != p {
                vcov.nrows()
            } else {
                vcov.ncols()
            },
        });
    }
    validate_finite_mat("vcov", vcov)?;

    let mut max_abs = 0.0_f64;
    for j in 0..p {
        for i in 0..p {
            max_abs = max_abs.max(vcov[(i, j)].abs());
        }
    }
    if max_abs == 0.0 {
        return Ok(vcov);
    }

    let asym = max_asymmetry(vcov)?;
    if asym > 1e-8 * max_abs {
        return Err(SoError::InvalidInput(format!(
            "{context}: covariance matrix is not symmetric (max asymmetry = {asym:.3e}, max_abs = {max_abs:.3e})"
        )));
    }
    for j in 0..p {
        if vcov[(j, j)] < -1e-12 * max_abs {
            return Err(SoError::InvalidInput(format!(
                "{context}: covariance matrix has negative diagonal entry {} at index {j}",
                vcov[(j, j)]
            )));
        }
    }

    // Power-of-two equilibrate into [1.0, 2.0) before eigendecomposition so extreme covariance
    // scales (e.g. 1e±280) never overflow or underflow and PSD checks remain scale-invariant.
    let exp = pow2_exponent(max_abs);
    let mut v_eq = Mat::<f64>::zeros(p, p);
    for j in 0..p {
        for i in 0..p {
            v_eq[(i, j)] = scale_by_pow2_exp(vcov[(i, j)], -exp);
        }
    }
    symmetrize(&mut v_eq)?;
    let eigs = SymEigSolver::eigenvalues_only(v_eq.as_ref())?;
    let max_eig = eigs.iter().copied().fold(0.0_f64, f64::max);
    let min_eig = eigs.iter().copied().fold(f64::INFINITY, f64::min);
    if min_eig < -1e-9 * max_eig.max(1.0) {
        return Err(SoError::InvalidInput(format!(
            "{context}: covariance matrix is not positive semidefinite (scaled min eigenvalue = {min_eig:.3e})"
        )));
    }

    Ok(vcov)
}

/// Precompute `sqrt(|V_{kk}|)` for each diagonal entry of a covariance matrix.
pub(crate) fn vcov_diag_sqrt(vcov: MatRef<'_, f64>) -> Vec<f64> {
    let p = vcov.nrows();
    (0..p).map(|k| vcov[(k, k)].abs().sqrt()).collect()
}

/// Convert a quadratic-form variance scalar to standard error using a scale-relative roundoff
/// tolerance derived from the unsigned magnitude upper bound `scale_ref`.
pub(crate) fn variance_to_se(var: f64, scale_ref: f64, context: &str) -> SoResult<f64> {
    if !var.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: variance is non-finite ({var})"
        )));
    }
    let tol = if scale_ref.is_finite() {
        1e-9 * scale_ref.abs()
    } else {
        1e-9 * f64::MAX
    };
    if var < -tol || (scale_ref == 0.0 && var < 0.0) {
        return Err(SoError::InvalidInput(format!(
            "{context}: negative variance {var:.3e} exceeds scale tolerance {tol:.3e}"
        )));
    }
    Ok(var.max(0.0).sqrt())
}

/// Compute scalar delta-method SE $\sqrt{j^\top V j}$ via `so_linalg::quad_form` with a
/// scale-relative roundoff bound.
pub(crate) fn delta_se_from_grad(grad: &[f64], vcov: MatRef<'_, f64>, ctx: &str) -> SoResult<f64> {
    let var = quad_form(grad, vcov)?;
    let diag_s: f64 = grad
        .iter()
        .enumerate()
        .map(|(k, &gk)| gk.abs() * vcov[(k, k)].abs().sqrt())
        .sum();
    let diag_bound = diag_s * diag_s;
    let scale_ref = if diag_bound > 0.0 {
        diag_bound
    } else {
        let mut abs_sum = 0.0_f64;
        for (j, &gj) in grad.iter().enumerate() {
            for (i, &gi) in grad.iter().enumerate() {
                abs_sum += (gi * vcov[(i, j)] * gj).abs();
            }
        }
        abs_sum
    };
    variance_to_se(var, scale_ref, ctx)
}

/// Compute Schuirmann TOST equivalence test using strictly tail-safe survival functions.
pub(crate) fn compute_tost(
    estimate: f64,
    std_error: f64,
    low: f64,
    high: f64,
    dist: InferenceDist,
) -> SoResult<TostResult> {
    if !low.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "equivalence.low".to_owned(),
            index: 0,
        });
    }
    if !high.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "equivalence.high".to_owned(),
            index: 0,
        });
    }
    if low >= high {
        return Err(SoError::InvalidInput(format!(
            "equivalence bounds require low < high, got ({low}, {high})"
        )));
    }
    if !std_error.is_finite() || std_error <= 0.0 {
        return Err(SoError::SingularMatrix(
            "cannot compute Schuirmann TOST with non-positive standard error".to_owned(),
        ));
    }
    let stat_non_inf = (estimate - low) / std_error;
    let stat_non_sup = (estimate - high) / std_error;
    if !stat_non_inf.is_finite() || !stat_non_sup.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite Schuirmann TOST test statistic".to_owned(),
        ));
    }
    let p_non_inf = dist.sf(stat_non_inf)?.clamp(0.0, 1.0);
    let p_non_sup = dist.sf(-stat_non_sup)?.clamp(0.0, 1.0);
    let p_equiv = p_non_inf.max(p_non_sup);
    Ok(TostResult {
        low,
        high,
        stat_non_inf,
        p_non_inf,
        stat_non_sup,
        p_non_sup,
        p_equiv,
    })
}

/// Build Wald statistic, two-sided p-value, confidence interval, and optional TOST result
/// using a pre-validated `dist` and precomputed two-sided critical value `crit`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal Wald inference helper hoisting critical value across rows"
)]
pub(crate) fn compute_wald_inference_with_crit(
    estimate: f64,
    std_error: f64,
    null_value: f64,
    conf_level: f64,
    crit: f64,
    dist: InferenceDist,
    equivalence: Option<(f64, f64)>,
) -> SoResult<(f64, f64, ConfInt, Option<TostResult>)> {
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite point estimate".to_owned(),
        ));
    }
    if !null_value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "null_value".to_owned(),
            index: 0,
        });
    }
    let (statistic, p_value) = if std_error == 0.0 {
        if (estimate - null_value).abs() == 0.0 {
            (0.0, 1.0)
        } else {
            let sgn = if estimate > null_value {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
            (sgn, 0.0)
        }
    } else {
        let stat = (estimate - null_value) / std_error;
        let p = dist.two_sided_p(stat)?;
        (stat, p)
    };
    let half_w = crit * std_error;
    let conf_int = ConfInt::new(estimate - half_w, estimate + half_w, conf_level)?;
    let tost = match equivalence {
        Some((low, high)) => Some(compute_tost(estimate, std_error, low, high, dist)?),
        None => None,
    };
    Ok((statistic, p_value, conf_int, tost))
}

/// Build Wald statistic, two-sided p-value, confidence interval, and optional TOST result.
pub(crate) fn compute_wald_inference(
    estimate: f64,
    std_error: f64,
    null_value: f64,
    conf_level: f64,
    dist: InferenceDist,
    equivalence: Option<(f64, f64)>,
) -> SoResult<(f64, f64, ConfInt, Option<TostResult>)> {
    dist.validate()?;
    let crit = dist.two_sided_crit(conf_level)?;
    compute_wald_inference_with_crit(
        estimate,
        std_error,
        null_value,
        conf_level,
        crit,
        dist,
        equivalence,
    )
}

/// Return `(psi_i, dpsi/dy, dpsi/ds)` for a single observation under `kind`, enforcing exact
/// zero-denominator domain guards (`x_i == 0` for `EyEx`/`DyEx`, `y_i == 0` for `EyEx`/`EyDx`).
pub(crate) fn slope_kind_value_and_chain_weights(
    kind: SlopeKind,
    x_val: f64,
    y_val: f64,
    slope_val: f64,
    raw_row_idx: usize,
) -> SoResult<(f64, f64, f64)> {
    if !x_val.is_finite() || !y_val.is_finite() || !slope_val.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "non-finite slope inputs at row {raw_row_idx}"
        )));
    }
    match kind {
        SlopeKind::DyDx => Ok((slope_val, 0.0, 1.0)),
        SlopeKind::DyEx => {
            if x_val == 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "SlopeKind::DyEx is undefined at x == 0.0 (row {raw_row_idx})"
                )));
            }
            let psi = x_val * slope_val;
            if !psi.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "SlopeKind::DyEx overflowed at row {raw_row_idx}"
                )));
            }
            Ok((psi, 0.0, x_val))
        }
        SlopeKind::EyDx => {
            if y_val == 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "SlopeKind::EyDx is undefined when predicted y == 0.0 (row {raw_row_idx})"
                )));
            }
            let psi = slope_val / y_val;
            let du_y = -psi / y_val;
            let dv_s = 1.0 / y_val;
            if !psi.is_finite() || !du_y.is_finite() || !dv_s.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "SlopeKind::EyDx overflowed at row {raw_row_idx}"
                )));
            }
            Ok((psi, du_y, dv_s))
        }
        SlopeKind::EyEx => {
            if x_val == 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "SlopeKind::EyEx is undefined at x == 0.0 (row {raw_row_idx})"
                )));
            }
            if y_val == 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "SlopeKind::EyEx is undefined when predicted y == 0.0 (row {raw_row_idx})"
                )));
            }
            let s_over_y = slope_val / y_val;
            let psi = x_val * s_over_y;
            let du_y = -psi / y_val;
            let dv_s = x_val / y_val;
            if !s_over_y.is_finite() || !psi.is_finite() || !du_y.is_finite() || !dv_s.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "SlopeKind::EyEx overflowed at row {raw_row_idx}"
                )));
            }
            Ok((psi, du_y, dv_s))
        }
    }
}

/// Extract numeric column values (`F64` or lossless `I64`) on `kept_rows`.
pub(crate) fn extract_numeric_column_on_rows(
    table: &TableView<'_>,
    var_name: &str,
    kept_rows: &[usize],
) -> SoResult<Vec<f64>> {
    let col = table.column(var_name)?;
    let mut out = Vec::with_capacity(kept_rows.len());
    match col {
        ColumnView::F64(slice) => {
            for &r in kept_rows {
                let v = slice[r];
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: var_name.to_owned(),
                        index: r,
                    });
                }
                out.push(v);
            }
        }
        ColumnView::I64(slice) => {
            const MAX_EXACT_I64: i64 = 1_i64 << 53;
            for &r in kept_rows {
                let v = slice[r];
                if v.unsigned_abs() > MAX_EXACT_I64 as u64 {
                    return Err(SoError::InvalidInput(format!(
                        "integer value {v} in column `{var_name}` at row {r} exceeds exact f64 precision (2^53)"
                    )));
                }
                out.push(v as f64);
            }
        }
        ColumnView::Bool(_) | ColumnView::Categorical { .. } => {
            return Err(SoError::InvalidInput(format!(
                "variable `{var_name}` has non-numeric dtype `{}`; use comparisons() instead",
                col.dtype_name()
            )));
        }
    }
    Ok(out)
}

/// Compute power-of-two equilibrated normalized weights summing to `1.0` over a subset of
/// strictly positive active local indices `group_indices` inside `weights_ret`.
pub(crate) fn normalized_group_weights(
    weights_ret: &Weights,
    group_indices: &[usize],
) -> SoResult<Vec<f64>> {
    if group_indices.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "normalized_group_weights".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    match weights_ret {
        Weights::Uniform => {
            let inv = 1.0 / (group_indices.len() as f64);
            Ok(vec![inv; group_indices.len()])
        }
        Weights::Frequency(w) => {
            let mut sum = NeumaierSum::new();
            let mut vals = Vec::with_capacity(group_indices.len());
            for &idx in group_indices {
                let wi = w[idx];
                if wi <= 0.0 || !wi.is_finite() {
                    return Err(SoError::InvalidInput(format!(
                        "expected strictly positive active weight at index {idx}, got {wi}"
                    )));
                }
                vals.push(wi);
                sum.add(wi);
            }
            let total = sum.sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "group frequency weight sum is not strictly positive finite".to_owned(),
                ));
            }
            Ok(vals.into_iter().map(|wi| wi / total).collect())
        }
        Weights::Analytic(w) | Weights::Sampling(w) => {
            let mut sub = Vec::with_capacity(group_indices.len());
            for &idx in group_indices {
                let wi = w[idx];
                if wi <= 0.0 || !wi.is_finite() {
                    return Err(SoError::InvalidInput(format!(
                        "expected strictly positive active weight at index {idx}, got {wi}"
                    )));
                }
                sub.push(wi);
            }
            let w_sub = Weights::analytic(sub)?;
            let eq = w_sub.equilibrated_active(group_indices.len())?;
            let mut sum = NeumaierSum::new();
            for &v in &eq {
                sum.add(v);
            }
            let total = sum.sum();
            if !total.is_finite() || total <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "equilibrated group weight sum is not strictly positive finite".to_owned(),
                ));
            }
            Ok(eq.into_iter().map(|v| v / total).collect())
        }
    }
}

/// Combine main and optional `iv_endog` matrices from a [`DualDesignEval`] into
/// `(X, dX, offset, doffset, kept_rows)` by value, avoiding cloning `X` and `dX` when `iv_endog`
/// is `None`.
type CombinedDualDesign = (
    Mat<f64>,
    Mat<f64>,
    Option<Vec<f64>>,
    Option<Vec<f64>>,
    Vec<usize>,
);

pub(crate) fn combine_dual_design_blocks(eval: DualDesignEval) -> SoResult<CombinedDualDesign> {
    match eval.iv_endog {
        None => Ok((eval.x, eval.dx, eval.offset, eval.doffset, eval.kept_rows)),
        Some((x_endog, dx_endog, _)) => {
            let n = eval.x.nrows();
            let p1 = eval.x.ncols();
            let p2 = x_endog.ncols();
            let mut x = Mat::<f64>::zeros(n, p1 + p2);
            let mut dx = Mat::<f64>::zeros(n, p1 + p2);
            for j in 0..p1 {
                for i in 0..n {
                    x[(i, j)] = eval.x[(i, j)];
                    dx[(i, j)] = eval.dx[(i, j)];
                }
            }
            for j in 0..p2 {
                for i in 0..n {
                    x[(i, p1 + j)] = x_endog[(i, j)];
                    dx[(i, p1 + j)] = dx_endog[(i, j)];
                }
            }
            Ok((x, dx, eval.offset, eval.doffset, eval.kept_rows))
        }
    }
}

/// Default design matrix materializer for [`SingleIndexPredictor`].
pub(crate) fn default_materialize_single_index_design(
    encoding: Option<&FormulaEncoding>,
    param_names: &[String],
    include_iv_endog: bool,
    newdata: &TableView<'_>,
    missing: MissingPolicy,
    offset_override: Option<&[f64]>,
) -> SoResult<SingleIndexDesign> {
    missing.validate_for_estimation("SingleIndexPredictor::materialize_design")?;
    let n_raw = newdata.nrows();
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: "SingleIndexPredictor::materialize_design".to_owned(),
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

    if let Some(enc) = encoding {
        let pred_enc = enc.predictor_only(include_iv_endog, offset_override.is_none());
        let dm = pred_enc.transform_with_policy(newdata, missing)?;
        let x = match dm.iv_endog {
            None => dm.x,
            Some((x_endog, _)) => {
                let n = dm.x.nrows();
                let p1 = dm.x.ncols();
                let p2 = x_endog.ncols();
                let mut combined = Mat::<f64>::zeros(n, p1 + p2);
                for j in 0..p1 {
                    for i in 0..n {
                        combined[(i, j)] = dm.x[(i, j)];
                    }
                }
                for j in 0..p2 {
                    for i in 0..n {
                        combined[(i, p1 + j)] = x_endog[(i, j)];
                    }
                }
                combined
            }
        };
        let offset = match offset_override {
            Some(off) => Some(dm.kept_rows.iter().map(|&r| off[r]).collect()),
            None => dm.offset,
        };
        return Ok((x, offset, dm.kept_rows));
    }

    // Raw-column fallback when no FormulaEncoding is attached.
    let mut owned_cols: IndexMap<String, Vec<f64>> = IndexMap::new();
    for name in param_names {
        if name == "(Intercept)" || owned_cols.contains_key(name) {
            continue;
        }
        let col = newdata.column(name)?;
        let vals = raw_column_to_f64_allow_nan(name, col)?;
        owned_cols.insert(name.clone(), vals);
    }

    let numeric_pairs: Vec<(&str, &[f64])> = owned_cols
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    let kept_rows = if numeric_pairs.is_empty() {
        (0..n_raw).collect()
    } else {
        missing.listwise_kept_rows(n_raw, &numeric_pairs)?
    };
    let n_kept = kept_rows.len();
    let p = param_names.len();
    let mut x = Mat::<f64>::zeros(n_kept, p);
    for (j, name) in param_names.iter().enumerate() {
        if name == "(Intercept)" {
            for i in 0..n_kept {
                x[(i, j)] = 1.0;
            }
        } else if let Some(col_vals) = owned_cols.get(name) {
            for (i, &r) in kept_rows.iter().enumerate() {
                x[(i, j)] = col_vals[r];
            }
        }
    }
    let offset = offset_override.map(|off| kept_rows.iter().map(|&r| off[r]).collect());
    Ok((x, offset, kept_rows))
}

/// Default dual design matrix materializer for [`SingleIndexPredictor`].
pub(crate) fn default_materialize_single_index_dual_design(
    encoding: Option<&FormulaEncoding>,
    param_names: &[String],
    include_iv_endog: bool,
    newdata: &TableView<'_>,
    var_name: &str,
    missing: MissingPolicy,
    offset_override: Option<&[f64]>,
) -> SoResult<DualDesignEval> {
    missing.validate_for_estimation("SingleIndexPredictor::materialize_dual_design")?;
    let n_raw = newdata.nrows();
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: "SingleIndexPredictor::materialize_dual_design".to_owned(),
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

    if let Some(enc) = encoding {
        let pred_enc = enc.predictor_only(include_iv_endog, offset_override.is_none());
        let mut eval = pred_enc.transform_dual_wrt(newdata, var_name, missing)?;
        if let Some(off) = offset_override {
            eval.offset = Some(eval.kept_rows.iter().map(|&r| off[r]).collect());
            eval.doffset = Some(vec![0.0; eval.kept_rows.len()]);
        }
        return Ok(eval);
    }

    // Raw-column fallback when no FormulaEncoding is attached.
    let target_col = newdata.column(var_name)?;
    if matches!(
        target_col,
        ColumnView::Categorical { .. } | ColumnView::Bool(_)
    ) {
        return Err(SoError::InvalidInput(format!(
            "cannot compute slopes with respect to non-continuous column `{var_name}` (dtype `{}`); use comparisons() instead",
            target_col.dtype_name()
        )));
    }
    if !param_names.iter().any(|n| n == var_name) {
        return Err(SoError::InvalidInput(format!(
            "variable `{var_name}` is not present in model parameters"
        )));
    }
    let (x, offset, kept_rows) = default_materialize_single_index_design(
        None,
        param_names,
        false,
        newdata,
        missing,
        offset_override,
    )?;
    let n_kept = kept_rows.len();
    let p = param_names.len();
    let mut dx = Mat::<f64>::zeros(n_kept, p);
    for (j, name) in param_names.iter().enumerate() {
        if name == var_name {
            for i in 0..n_kept {
                dx[(i, j)] = 1.0;
            }
        }
    }
    let doffset = offset.as_ref().map(|_| vec![0.0; n_kept]);
    Ok(DualDesignEval {
        x,
        dx,
        col_names: param_names.to_vec(),
        iv_endog: None,
        offset,
        doffset,
        kept_rows,
    })
}

fn raw_column_to_f64_allow_nan(name: &str, col: ColumnView<'_>) -> SoResult<Vec<f64>> {
    match col {
        ColumnView::F64(s) => Ok(s.to_vec()),
        ColumnView::I64(s) => {
            const MAX_EXACT: u64 = 1_u64 << 53;
            let mut out = Vec::with_capacity(s.len());
            for (idx, &v) in s.iter().enumerate() {
                if v.unsigned_abs() > MAX_EXACT {
                    return Err(SoError::InvalidInput(format!(
                        "integer value {v} in column `{name}` at row {idx} exceeds exact f64 precision (2^53)"
                    )));
                }
                out.push(v as f64);
            }
            Ok(out)
        }
        ColumnView::Bool(_) | ColumnView::Categorical { .. } => {
            Err(SoError::InvalidInput(format!(
                "raw-column predictor `{name}` has non-numeric dtype `{}`; attach a FormulaEncoding for categorical predictors",
                col.dtype_name()
            )))
        }
    }
}

/// Re-export [`Table`] for callers constructing [`DataGridResult`] inputs.
pub(crate) type OwnedDataTable = Table;
