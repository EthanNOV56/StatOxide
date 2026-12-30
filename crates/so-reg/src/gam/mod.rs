//! `mgcv`-grade Generalized Additive Models (`GamModel`, `BamModel`) with P-spline (`ps`),
//! Thin-Plate (`tp`), Cyclic Cubic (`cc`), Tensor Product (`te`), Tensor Interaction (`ti`),
//! and Adaptive (`ad`) smooth bases, Wood (2011) outer REML/ML smoothness selection,
//! Bayesian/Marra–Wood covariances, Wood (2013) smooth tests, out-of-core chunked QR &
//! covariate discretization (`BamModel`), and full AutoInfer 2.0 ergonomics.

pub mod bam;
pub mod basis;
pub mod reml;

use std::cell::RefCell;

use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    CoefficientRow, ConfigBuilder, FitDiagnostics, PostEstimable, Predictable, SoError, SoResult,
    SummaryTable, TabularFit, VcovKind, WeightKind, validate_finite_slice, validate_non_empty,
    validate_non_negative, validate_positive,
};
use so_formula::BSplineBasis;
use so_infer::{
    Estimate, EstimateVec, HypothesisTarget, PredictScale, Rows, Sample, SingleIndexPredictor,
};
use so_linalg::{
    CholeskySolver, Mat, MatRef, Par, ProductWorkspace, SvdSolver, SymEigSolver,
    accurate_mean_and_residuals, exact_pow2_scale, gram_xtx, inf_norm, l2_norm, map_error, mat_mul,
    mat_to_row_major, mat_vec_mul, mat_vec_mul_into, mat_vec_update, solve_lower_in_place,
    solve_lower_transpose_in_place, two_sum, validate_finite_mat,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, WolfeConfig, brent_min,
    minimize_lbfgs_b,
};

use crate::glm::{GlmFamily, GlmLink};
use crate::utils::{
    CoefTableInput, build_summary_table, normal_inference, quad_form, serde_mat,
    std_errors_from_vcov, symmetrize, t_inference,
};

pub use bam::{BamConfig, BamConfigBuilder, BamFit, BamModel};
pub use basis::{
    FittedCyclicCubic, FittedPSpline, FittedSmoothBlock, FittedSmoothKind, FittedTensorMarginal,
    FittedTensorProduct, FittedThinPlate, GamFormulaSmooth, ParsedGamFormula, SmoothBasis,
    SmoothTerm, fit_smooth_block, parse_gam_formula,
};
pub use reml::{GamSmoothingMethod, SmoothTestRow};

use basis::{diff_penalty, sum_to_zero_nullspace};
use reml::{
    GaussianSufficientStats, PenaltyBlock, assemble_u_plus, compute_post_fit_stats,
    eval_gaussian_criterion, eval_nongauss_laplace_reml_ml, optimize_gaussian_smoothing,
    optimize_nongauss_reml_ml, plain_dot, plain_frob_inner, r_factor_from_gram,
    solve_pirls_general,
};

// ============================================================================
// 1. Legacy 0.8.1 GamConfig + GamConfigBuilder + Full GamSpec / GamSpecBuilder
// ============================================================================

/// Configuration for legacy [`GamModel::fit`] (100% 0.8.1 backwards-compatible).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamConfig {
    /// Number of B-spline basis functions per smooth term (default `10`, must be `>= degree + 2`).
    pub n_basis: usize,
    /// B-spline polynomial degree (default `3` for cubic P-splines).
    pub degree: usize,
    /// Optional explicit link function (`None` selects the family's canonical/default link).
    pub link: Option<GlmLink>,
    /// Optional explicit per-smooth roughness penalties $\lambda_s \ge 0$ (`None` selects automatically via GCV).
    pub lambdas: Option<Vec<f64>>,
    /// Maximum PIRLS iterations (default `100`).
    pub max_iter: usize,
    /// PIRLS convergence tolerance (default `1e-8`).
    pub tol: f64,
}

impl Default for GamConfig {
    fn default() -> Self {
        Self {
            n_basis: 10,
            degree: 3,
            link: None,
            lambdas: None,
            max_iter: 100,
            tol: 1e-8,
        }
    }
}

impl GamConfig {
    /// Create a fluent [`GamConfigBuilder`] starting from defaults.
    #[must_use]
    pub fn builder() -> GamConfigBuilder {
        GamConfigBuilder::default()
    }

    /// Validate all fields of this [`GamConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if hyperparameters are invalid.
    pub fn validate(&self) -> SoResult<()> {
        if self.degree == 0 || self.n_basis < self.degree + 2 {
            return Err(SoError::InvalidInput(format!(
                "GamConfig requires degree >= 1 and n_basis >= degree + 2, got degree={}, n_basis={}",
                self.degree, self.n_basis
            )));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GamConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("GamConfig::tol", self.tol)?;
        if let Some(link) = self.link {
            link.validate()?;
        }
        if let Some(lams) = &self.lambdas {
            for &l in lams {
                validate_non_negative("GamConfig::lambdas", l)?;
            }
        }
        Ok(())
    }
}

/// Fluent builder for [`GamConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GamConfigBuilder {
    config: GamConfig,
}

impl GamConfigBuilder {
    /// Set the number of B-spline basis functions per smooth.
    #[must_use]
    pub const fn with_n_basis(mut self, n_basis: usize) -> Self {
        self.config.n_basis = n_basis;
        self
    }

    /// Set the B-spline polynomial degree.
    #[must_use]
    pub const fn with_degree(mut self, degree: usize) -> Self {
        self.config.degree = degree;
        self
    }

    /// Override the link function.
    #[must_use]
    pub const fn with_link(mut self, link: GlmLink) -> Self {
        self.config.link = Some(link);
        self
    }

    /// Supply fixed per-smooth roughness penalties $\lambda_s \ge 0$.
    #[must_use]
    pub fn with_lambdas(mut self, lambdas: Vec<f64>) -> Self {
        self.config.lambdas = Some(lambdas);
        self
    }

    /// Set maximum PIRLS iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.max_iter = max_iter;
        self
    }

    /// Set PIRLS convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.tol = tol;
        self
    }
}

impl ConfigBuilder for GamConfigBuilder {
    type Config = GamConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Full `mgcv`-grade GAM specification for [`GamModel::fit_spec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamSpec {
    /// Smoothing-parameter selection method (`Reml` default, `Ml`, `Gcv`, `Ubre`, or `Fixed`).
    pub method: GamSmoothingMethod,
    /// Optional explicit link function (`None` uses the family's canonical/default link).
    pub link: Option<GlmLink>,
    /// Optional explicit smoothing parameters $\lambda_j \ge 0$ (required when `method == Fixed`;
    /// used as warm start or fixed override when provided).
    pub lambdas: Option<Vec<f64>>,
    /// Whether to prepend a global intercept column to the design matrix (default `true`).
    pub include_intercept: bool,
    /// Maximum PIRLS iterations (default `100`).
    pub max_iter: usize,
    /// PIRLS convergence tolerance (default `1e-9`).
    pub tol: f64,
    /// Significance level for parametric confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional names for external parametric columns (excluding the auto-prepended intercept).
    pub param_names: Option<Vec<String>>,
}

impl Default for GamSpec {
    fn default() -> Self {
        Self {
            method: GamSmoothingMethod::Reml,
            link: None,
            lambdas: None,
            include_intercept: true,
            max_iter: 100,
            tol: 1e-9,
            alpha: 0.05,
            param_names: None,
        }
    }
}

impl GamSpec {
    /// Create a fluent [`GamSpecBuilder`] starting from defaults (`method = Reml`).
    #[must_use]
    pub fn builder() -> GamSpecBuilder {
        GamSpecBuilder::default()
    }

    /// Validate all fields of this [`GamSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on invalid hyperparameters.
    pub fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GamSpec::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("GamSpec::tol", self.tol)?;
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "GamSpec::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        if let Some(link) = self.link {
            link.validate()?;
        }
        if let Some(lams) = &self.lambdas {
            for &l in lams {
                validate_non_negative("GamSpec::lambdas", l)?;
            }
        }
        Ok(())
    }
}

/// Fluent builder for [`GamSpec`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GamSpecBuilder {
    spec: GamSpec,
}

impl GamSpecBuilder {
    /// Select smoothing criterion (`Reml`, `Ml`, `Gcv`, `Ubre`, or `Fixed`).
    #[must_use]
    pub const fn with_method(mut self, method: GamSmoothingMethod) -> Self {
        self.spec.method = method;
        self
    }

    /// Override the link function.
    #[must_use]
    pub const fn with_link(mut self, link: GlmLink) -> Self {
        self.spec.link = Some(link);
        self
    }

    /// Supply explicit smoothing parameters $\lambda_j \ge 0$.
    #[must_use]
    pub fn with_lambdas(mut self, lambdas: Vec<f64>) -> Self {
        self.spec.lambdas = Some(lambdas);
        self
    }

    /// Control whether a global intercept is automatically prepended.
    #[must_use]
    pub const fn with_include_intercept(mut self, include: bool) -> Self {
        self.spec.include_intercept = include;
        self
    }

    /// Set maximum PIRLS iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.spec.max_iter = max_iter;
        self
    }

    /// Set PIRLS convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.spec.tol = tol;
        self
    }

    /// Set confidence-interval significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.spec.alpha = alpha;
        self
    }

    /// Set names for external parametric columns.
    #[must_use]
    pub fn with_param_names(mut self, names: Vec<String>) -> Self {
        self.spec.param_names = Some(names);
        self
    }
}

impl ConfigBuilder for GamSpecBuilder {
    type Config = GamSpec;

    fn build(self) -> SoResult<Self::Config> {
        self.spec.validate()?;
        Ok(self.spec)
    }
}

/// Per-smooth term prediction and pointwise Bayesian standard errors returned by `predict_terms`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GamTermPrediction {
    /// Smooth term label.
    pub term_label: String,
    /// Predicted smooth contribution $\hat{f}_s(x_{\text{new}}) = X_{s,\text{new}} \hat{\beta}_s$.
    pub fit: Vec<f64>,
    /// Pointwise Bayesian standard errors $\sqrt{(X_{s,\text{new}} V_{\beta, s} X_{s,\text{new}}^\top)_{ii}}$.
    pub std_errors: Vec<f64>,
}

// ============================================================================
// 2. GamFit (100% 0.8.1 Backwards-Compatible + Full mgcv & AutoInfer 2.0)
// ============================================================================

/// Fitted Generalized Additive Model supporting P-spline, Thin-Plate (`tp`), Cyclic Cubic (`cc`),
/// Tensor Product (`te`), Tensor Interaction (`ti`), and Adaptive (`ad`) smooths.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GamFit {
    /// Active GLM family.
    pub family: GlmFamily,
    /// Active link function.
    pub link: GlmLink,
    /// Global intercept $\hat{\beta}_0$ (`0.0` when fitted without intercept).
    pub intercept: f64,
    /// Estimated basis coefficients per smooth term (unconstrained B-spline space for legacy `fit`,
    /// constrained basis space for `fit_spec`).
    pub smooth_coefs: Vec<Vec<f64>>,
    /// Fitted stateful [`BSplineBasis`] per smooth term (populated for P-spline smooths).
    pub bases: Vec<BSplineBasis>,
    /// Training column means subtracted from each legacy P-spline basis.
    pub basis_col_means: Vec<Vec<f64>>,
    /// Selected (or user-provided) smoothing penalties $\lambda_j$.
    pub lambdas: Vec<f64>,
    /// Total effective degrees of freedom $\operatorname{tr}(F)$.
    pub edf_total: f64,
    /// Effective degrees of freedom per smooth term.
    pub edf_per_smooth: Vec<f64>,
    /// In-sample fitted mean responses $\hat{\mu}$.
    pub fitted: Vec<f64>,
    /// In-sample linear predictor $\hat{\eta}$.
    pub eta: Vec<f64>,
    /// Residual model deviance $D(y, \hat{\mu})$.
    pub deviance: f64,
    /// GCV score at selected smoothing parameters.
    pub gcv: f64,
    /// Whether PIRLS converged cleanly.
    pub converged: bool,
    /// PIRLS iterations executed.
    pub iterations: usize,
    // ---- Wave B1 mgcv & AutoInfer 2.0 extensions ----
    /// Smoothing selection method used.
    pub method: GamSmoothingMethod,
    /// Estimated or fixed dispersion scale $\hat{\phi}$.
    pub scale: f64,
    /// Wood (2011) REML criterion value (when `method == Reml`).
    pub reml_score: Option<f64>,
    /// Wood (2011) Laplace-ML criterion value (when `method == Ml`).
    pub ml_score: Option<f64>,
    /// UBRE / Mallows' $C_p$ score.
    pub ubre: f64,
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Total parametric columns (including intercept if present).
    pub n_param: usize,
    /// Number of external parametric columns (excluding auto-prepended intercept).
    pub n_param_external: usize,
    /// Whether an intercept was auto-prepended.
    pub has_intercept: bool,
    /// Full parameter vector $\hat{\beta} \in \mathbb{R}^p$ in model design order.
    pub coefficients: Vec<f64>,
    /// Parameter names aligned 1-to-1 with `coefficients`.
    pub param_names: Vec<String>,
    /// Bayesian standard errors $\sqrt{\operatorname{diag}(V_\beta)}$ aligned with `coefficients`.
    pub std_errors: Vec<f64>,
    /// Bayesian posterior covariance $V_\beta = \hat{\phi} H^{-1}$.
    #[serde(with = "serde_mat")]
    pub vcov_beta: Mat<f64>,
    /// Marra–Wood (2012) frequentist covariance $V_f = F V_\beta$.
    #[serde(with = "serde_mat")]
    pub vcov_freq: Mat<f64>,
    /// Stateful fitted smooth blocks for general out-of-sample prediction.
    pub smooth_blocks: Vec<FittedSmoothBlock>,
    /// Starting column offset of each smooth block inside `coefficients`.
    pub smooth_offsets: Vec<usize>,
    /// Alternative effective degrees of freedom $\mathrm{edf1}_s = \operatorname{tr}((2F - F^2)_s)$.
    pub edf1_per_smooth: Vec<f64>,
    /// Wood (2013) per-smooth hypothesis test rows (`edf`, `ref_df`, `stat`, `p_value`).
    pub smooth_tests: Vec<SmoothTestRow>,
    /// Working / response residuals $y_i - \hat{\mu}_i$.
    pub residuals: Vec<f64>,
    /// Significance level $\alpha$ used for parametric CIs in [`Self::summary`].
    pub alpha: f64,
    /// Optional $n \times p$ unit-level linearized score contributions for `to_estimate_vec`.
    #[serde(with = "crate::utils::serde_opt_mat")]
    pub(crate) unit_influence: Option<Mat<f64>>,
}

impl GamFit {
    /// Predict expected response $\hat{\mu}_{\text{new}} = g^{-1}(\hat{\beta}_0 + \sum_s \hat{f}_s(x_{\text{new}}^{(s)}))$
    /// for 1D smooth slices (100% 0.8.1 backwards-compatible).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if smooth counts/lengths mismatch or inputs contain non-finite values.
    pub fn predict(&self, x_new_smooths: &[&[f64]]) -> SoResult<Vec<f64>> {
        if !self.bases.is_empty()
            && self.bases.len() == x_new_smooths.len()
            && self.n_param_external == 0
        {
            let n = x_new_smooths.first().map_or(0, |s| s.len());
            let mut eta = vec![self.intercept; n];
            for (s_idx, &xs) in x_new_smooths.iter().enumerate() {
                if xs.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: format!("GamFit::predict smooth[{s_idx}] length"),
                        expected: n,
                        actual: xs.len(),
                    });
                }
                let mut b_mat = self.bases[s_idx].eval(xs)?;
                let means = &self.basis_col_means[s_idx];
                let coefs = &self.smooth_coefs[s_idx];
                let k = coefs.len();
                for (j, &mj) in means.iter().enumerate().take(k) {
                    for i in 0..n {
                        b_mat[(i, j)] -= mj;
                    }
                }
                mat_vec_update(1.0, &mut eta, 1.0, b_mat.as_ref(), coefs)?;
            }
            return Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect());
        }

        // General path via smooth_blocks for 1D smooth slices.
        if x_new_smooths.is_empty() {
            return Err(SoError::InvalidInput(
                "GamFit::predict requires at least one smooth covariate slice".to_owned(),
            ));
        }
        let n = x_new_smooths[0].len();
        let d_cov = x_new_smooths.len();
        for (j, &s) in x_new_smooths.iter().enumerate() {
            if s.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("GamFit::predict smooth[{j}] length"),
                    expected: n,
                    actual: s.len(),
                });
            }
        }
        let x_mat = Mat::from_fn(n, d_cov, |i, j| x_new_smooths[j][i]);
        self.predict_spec(None, Some(x_mat.as_ref()), None, true)
    }

    /// Predict linear predictor (`response_scale = false`) or expected mean (`response_scale = true`)
    /// from general parametric and smooth covariate matrices.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_spec(
        &self,
        x_param_new: Option<MatRef<'_, f64>>,
        x_smooth_new: Option<MatRef<'_, f64>>,
        offset_new: Option<&[f64]>,
        response_scale: bool,
    ) -> SoResult<Vec<f64>> {
        let n = if let Some(xp) = x_param_new {
            validate_finite_mat("x_param_new", xp)?;
            xp.nrows()
        } else if let Some(xs) = x_smooth_new {
            validate_finite_mat("x_smooth_new", xs)?;
            xs.nrows()
        } else {
            return Err(SoError::InvalidInput(
                "GamFit::predict_spec requires at least one of x_param_new or x_smooth_new"
                    .to_owned(),
            ));
        };
        if let Some(xp) = x_param_new {
            if xp.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GamFit::predict_spec x_param_new rows".to_owned(),
                    expected: n,
                    actual: xp.nrows(),
                });
            }
            if xp.ncols() != self.n_param_external {
                return Err(SoError::DimensionMismatch {
                    context: "GamFit::predict_spec x_param_new cols".to_owned(),
                    expected: self.n_param_external,
                    actual: xp.ncols(),
                });
            }
        } else if self.n_param_external > 0 {
            return Err(SoError::InvalidInput(format!(
                "GamFit::predict_spec requires x_param_new with {} columns",
                self.n_param_external
            )));
        }
        if let Some(xs) = x_smooth_new {
            validate_finite_mat("x_smooth_new", xs)?;
            if xs.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GamFit::predict_spec x_smooth_new rows".to_owned(),
                    expected: n,
                    actual: xs.nrows(),
                });
            }
        } else if !self.smooth_blocks.is_empty() {
            return Err(SoError::InvalidInput(
                "GamFit::predict_spec requires x_smooth_new for fitted smooth blocks".to_owned(),
            ));
        }

        let mut eta = match offset_new {
            Some(off) => {
                if off.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "GamFit::predict_spec offset_new".to_owned(),
                        expected: n,
                        actual: off.len(),
                    });
                }
                validate_finite_slice("offset_new", off)?;
                off.to_vec()
            }
            None => vec![0.0_f64; n],
        };

        let mut p_off = 0usize;
        if self.has_intercept {
            for e in &mut eta {
                *e += self.coefficients[0];
            }
            p_off = 1;
        }
        if let Some(xp) = x_param_new
            && self.n_param_external > 0
        {
            let b_ext = &self.coefficients[p_off..p_off + self.n_param_external];
            mat_vec_update(1.0, &mut eta, 1.0, xp, b_ext)?;
        }
        if let Some(xs) = x_smooth_new {
            for (blk, &off) in self.smooth_blocks.iter().zip(self.smooth_offsets.iter()) {
                let x_sub = gather_columns(xs, &blk.col_indices)?;
                let b_eval = blk.kind.eval(x_sub.as_ref())?;
                let b_coef = &self.coefficients[off..off + blk.n_cols];
                mat_vec_update(1.0, &mut eta, 1.0, b_eval.as_ref(), b_coef)?;
            }
        }

        if response_scale {
            Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect())
        } else {
            Ok(eta)
        }
    }

    /// Evaluate per-smooth additive contributions $\hat{f}_s(x_{\text{new}})$ and exact Bayesian
    /// pointwise standard errors $\sqrt{(X_{s,\text{new}} V_{\beta, s} X_{s,\text{new}}^\top)_{ii}}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite covariates.
    pub fn predict_terms(&self, x_smooth_new: MatRef<'_, f64>) -> SoResult<Vec<GamTermPrediction>> {
        validate_finite_mat("x_smooth_new", x_smooth_new)?;
        let n = x_smooth_new.nrows();
        let mut out = Vec::with_capacity(self.smooth_blocks.len());
        for (blk, &off) in self.smooth_blocks.iter().zip(self.smooth_offsets.iter()) {
            let x_sub = gather_columns(x_smooth_new, &blk.col_indices)?;
            let x_eval = blk.kind.eval(x_sub.as_ref())?;
            let w = blk.n_cols;
            let b_s = &self.coefficients[off..off + w];
            let fit = mat_vec_mul(x_eval.as_ref(), b_s)?;
            let v_s = self
                .vcov_beta
                .as_ref()
                .submatrix(off, off, w, w)
                .map_err(map_error)?;
            let xv = mat_mul(x_eval.as_ref(), v_s)?;
            let mut se = Vec::with_capacity(n);
            for i in 0..n {
                let mut q = 0.0_f64;
                for j in 0..w {
                    q += xv[(i, j)] * x_eval[(i, j)];
                }
                se.push(q.max(0.0).sqrt());
            }
            out.push(GamTermPrediction {
                term_label: blk.label.clone(),
                fit,
                std_errors: se,
            });
        }
        Ok(out)
    }

    /// Convert fitted GAM parameters into a composable [`EstimateVec`] aligned to `sample`
    /// carrying root-aligned linearized unit influence contributions.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if sample size mismatches `self.n_obs` or unit scores are unavailable.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.to_estimate_vec_rows(&sample.rows())
    }

    /// Convert fitted GAM parameters into a composable [`EstimateVec`] aligned to explicit [`Rows`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if row count mismatches `self.n_obs` or unit scores are unavailable.
    pub fn to_estimate_vec_rows(&self, rows: &Rows) -> SoResult<EstimateVec> {
        let infl = self.unit_influence.as_ref().ok_or_else(|| {
            SoError::InvalidInput(
                "GamFit::to_estimate_vec requires unit influence contributions (fit via GamModel::fit or fit_spec)".to_owned(),
            )
        })?;
        if rows.len() != infl.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "GamFit::to_estimate_vec rows".to_owned(),
                expected: infl.nrows(),
                actual: rows.len(),
            });
        }
        let p = self.coefficients.len();
        let n = infl.nrows();
        let mut ests = Vec::with_capacity(p);
        let mut col = vec![0.0_f64; n];
        for j in 0..p {
            for (i, slot) in col.iter_mut().enumerate() {
                *slot = infl[(i, j)];
            }
            ests.push(Estimate::from_contributions(
                rows,
                self.coefficients[j],
                &col,
                self.param_names[j].clone(),
            )?);
        }
        EstimateVec::new(ests)?.with_names(self.param_names.clone())
    }

    /// Format parametric coefficients and Wood (2013) smooth-term significance tests as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let est_disp = !self.family.has_unit_dispersion();
        let d_res = ((self.n_obs as f64) - self.edf_total).max(1.0);
        let p_show = self.n_param.max(1).min(self.coefficients.len());
        let p_names = &self.param_names[..p_show];
        let p_est = &self.coefficients[..p_show];
        let p_se = &self.std_errors[..p_show];

        let (stats, p_vals, cis) = if est_disp {
            t_inference(p_est, p_se, d_res, self.alpha)
                .or_else(|_| normal_inference(p_est, p_se, 0.05))
                .unwrap_or_else(|_| (vec![0.0; p_show], vec![1.0; p_show], Vec::new()))
        } else {
            normal_inference(p_est, p_se, self.alpha)
                .or_else(|_| normal_inference(p_est, p_se, 0.05))
                .unwrap_or_else(|_| (vec![0.0; p_show], vec![1.0; p_show], Vec::new()))
        };

        let mut metadata = vec![
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Link".to_owned(), format!("{:?}", self.link)),
            ("Method".to_owned(), format!("{:?}", self.method)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Total EDF".to_owned(), format!("{:.4}", self.edf_total)),
            ("Scale (phi)".to_owned(), format!("{:.4}", self.scale)),
            ("Deviance".to_owned(), format!("{:.4}", self.deviance)),
            ("GCV".to_owned(), format!("{:.4}", self.gcv)),
        ];
        if let Some(reml) = self.reml_score {
            metadata.push(("REML".to_owned(), format!("{reml:.4}")));
        }
        if let Some(ml) = self.ml_score {
            metadata.push(("ML".to_owned(), format!("{ml:.4}")));
        }

        let mut notes = Vec::with_capacity(self.smooth_tests.len());
        for row in &self.smooth_tests {
            let kind = if row.is_f_test { "F" } else { "Chi.sq" };
            notes.push(format!(
                "Smooth {}: edf={:.3}, Ref.df={:.3}, {kind}={:.3}, p={:.4e}",
                row.term_label, row.edf, row.ref_df, row.stat, row.p_value
            ));
        }

        let coefs = CoefTableInput {
            names: p_names,
            estimates: p_est,
            std_errors: p_se,
            statistics: &stats,
            p_values: &p_vals,
            conf_int: &cis,
        };
        build_summary_table(
            "Generalized Additive Model (GAM) Results",
            metadata,
            &coefs,
            notes,
        )
    }

    fn expected_smooth_cov_cols(&self) -> usize {
        self.smooth_blocks
            .iter()
            .flat_map(|b| b.col_indices.iter().copied())
            .max()
            .map_or(0, |m| m + 1)
    }
}

impl Predictable<MatRef<'_, f64>> for GamFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        let x = *input;
        validate_finite_mat("input", x)?;
        let n_raw = self.n_param_external + self.expected_smooth_cov_cols();
        if n_raw > 0 && x.ncols() == n_raw {
            let xp = if self.n_param_external > 0 {
                Some(x.subcols(0, self.n_param_external).map_err(map_error)?)
            } else {
                None
            };
            let xs = if n_raw > self.n_param_external {
                Some(
                    x.subcols(self.n_param_external, n_raw - self.n_param_external)
                        .map_err(map_error)?,
                )
            } else {
                None
            };
            return self.predict_spec(xp, xs, None, true);
        }
        if x.ncols() == self.coefficients.len() {
            let eta = mat_vec_mul(x, &self.coefficients)?;
            return Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect());
        }
        Err(SoError::DimensionMismatch {
            context: "GamFit Predictable::predict input columns".to_owned(),
            expected: n_raw,
            actual: x.ncols(),
        })
    }
}

impl TabularFit for GamFit {
    fn model_label(&self) -> String {
        format!("GAM ({:?}, {:?})", self.family, self.method)
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let est_disp = !self.family.has_unit_dispersion();
        let d_res = ((self.n_obs as f64) - self.edf_total).max(1.0);
        let p = self.coefficients.len();
        let (stats, p_vals, cis) = if est_disp {
            t_inference(&self.coefficients, &self.std_errors, d_res, self.alpha)
                .or_else(|_| normal_inference(&self.coefficients, &self.std_errors, 0.05))
                .unwrap_or_else(|_| (vec![0.0; p], vec![1.0; p], Vec::new()))
        } else {
            normal_inference(&self.coefficients, &self.std_errors, self.alpha)
                .or_else(|_| normal_inference(&self.coefficients, &self.std_errors, 0.05))
                .unwrap_or_else(|_| (vec![0.0; p], vec![1.0; p], Vec::new()))
        };
        let mut rows = Vec::with_capacity(p);
        for i in 0..p {
            rows.push(CoefficientRow {
                name: self.param_names[i].clone(),
                estimate: self.coefficients[i],
                std_error: self.std_errors[i],
                statistic: stats[i],
                p_value: p_vals[i],
                conf_int: cis[i],
            });
        }
        rows
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::Homoskedastic
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        let d_res = ((self.n_obs as f64) - self.edf_total).max(0.0);
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.edf_total,
            df_resid: d_res,
            log_likelihood: self.reml_score.or(self.ml_score).map(|v| -v),
            aic: Some(self.deviance + 2.0 * self.edf_total),
            bic: Some(self.deviance + (self.n_obs as f64).ln() * self.edf_total),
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

impl PostEstimable for GamFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov_beta.as_ref()))
    }

    fn residual_df(&self) -> Option<f64> {
        if self.family.has_unit_dispersion() {
            None
        } else {
            Some(((self.n_obs as f64) - self.edf_total).max(1.0))
        }
    }
}

impl HypothesisTarget for GamFit {
    fn param_names(&self) -> &[String] {
        &self.param_names
    }

    fn params(&self) -> &[f64] {
        &self.coefficients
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

impl SingleIndexPredictor for GamFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Link => Ok(eta),
            PredictScale::Response => self.link.inv_link_hyperdual(eta),
        }
    }
}

// ============================================================================
// 3. Shared Helpers: Column Gather, Unit Influence, Legacy WoodCompressedGam
// ============================================================================

pub(crate) fn gather_columns(x: MatRef<'_, f64>, col_indices: &[usize]) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let d = col_indices.len();
    for &c in col_indices {
        if c >= x.ncols() {
            return Err(SoError::InvalidInput(format!(
                "smooth column index {c} out of bounds for matrix with {} columns",
                x.ncols()
            )));
        }
    }
    Ok(Mat::from_fn(n, d, |i, j| x[(i, col_indices[j])]))
}

#[allow(
    clippy::too_many_arguments,
    reason = "unit influence calculation requires model fit and design inputs"
)]
pub(crate) fn compute_gam_unit_influence(
    design: MatRef<'_, f64>,
    y: &[f64],
    mu: &[f64],
    eta: &[f64],
    w0: &[f64],
    family: GlmFamily,
    link: GlmLink,
    h_inv: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    let n = design.nrows();
    let p = design.ncols();
    let mut score_scale = vec![0.0_f64; n];
    for i in 0..n {
        let dmu = link.dmu_deta(eta[i]);
        let var = family.variance(mu[i]).max(1e-15);
        score_scale[i] = w0[i] * (y[i] - mu[i]) * (dmu / var);
    }
    // infl = diag(score_scale) * X * H^{-1} (n x p), so sum_i c_i = H^{-1} X^T score.
    let x_hinv = mat_mul(design, h_inv)?;
    Ok(Mat::from_fn(n, p, |i, j| score_scale[i] * x_hinv[(i, j)]))
}

/// Check whether a Cholesky factor is well-conditioned enough for direct inversion.
#[inline]
fn cholesky_diag_healthy(chol: &CholeskySolver) -> bool {
    let l = chol.lower_factor();
    let p = l.nrows();
    let mut l_min = f64::INFINITY;
    let mut l_max = 0.0_f64;
    for j in 0..p {
        let d = l[(j, j)];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        l_min = l_min.min(d);
        l_max = l_max.max(d);
    }
    l_max > 0.0 && l_min > 1e-7 * l_max
}

fn solve_and_invert_psd(
    h: MatRef<'_, f64>,
    rhs: &[f64],
    sol_out: &mut [f64],
) -> SoResult<(Option<CholeskySolver>, Mat<f64>)> {
    if let Ok(chol) = CholeskySolver::factor_with_par(h, Par::Seq)
        && cholesky_diag_healthy(&chol)
    {
        let l = chol.lower_factor();
        sol_out.copy_from_slice(rhs);
        if solve_lower_in_place(l, sol_out).is_ok()
            && solve_lower_transpose_in_place(l, sol_out).is_ok()
            && sol_out.iter().all(|v| v.is_finite())
            && let Ok(h_inv) = chol.inverse()
            && h_inv
                .try_as_col_major_slice()
                .is_none_or(|s| s.iter().all(|v| v.is_finite()))
        {
            return Ok((Some(chol), h_inv));
        }
    }
    let eig = SymEigSolver::factor_with_par(h, Par::Seq)?;
    let (h_inv, _) = eig.psd_pinv_with_rank(1e-12)?;
    mat_vec_mul_into(h_inv.as_ref(), rhs, sol_out)?;
    Ok((None, h_inv))
}

struct PirlsSolution {
    beta: Vec<f64>,
    eta: Vec<f64>,
    mu: Vec<f64>,
    deviance: f64,
    edf_total: f64,
    edf_per_smooth: Vec<f64>,
    gcv: f64,
    converged: bool,
    iterations: usize,
    xtwx: Mat<f64>,
    h_inv: Mat<f64>,
}

struct GamPirlsProblem<'a> {
    design: MatRef<'a, f64>,
    y: &'a [f64],
    penalties: &'a [Mat<f64>],
    offsets: &'a [usize],
    family: GlmFamily,
    link: GlmLink,
    max_iter: usize,
    tol: f64,
}

struct PirlsScratch {
    p_tot_mat: Mat<f64>,
    w_vec: Vec<f64>,
    wz_vec: Vec<f64>,
    xtwx: Mat<f64>,
    h_mat: Mat<f64>,
    xtwz: Vec<f64>,
    beta_cand: Vec<f64>,
    d_beta: Vec<f64>,
    d_eta: Vec<f64>,
    b_try: Vec<f64>,
    eta_try: Vec<f64>,
    prod_ws: ProductWorkspace,
}

impl PirlsScratch {
    fn new(n: usize, p_tot: usize) -> Self {
        Self {
            p_tot_mat: Mat::<f64>::zeros(p_tot, p_tot),
            w_vec: vec![0.0_f64; n],
            wz_vec: vec![0.0_f64; n],
            xtwx: Mat::<f64>::zeros(p_tot, p_tot),
            h_mat: Mat::<f64>::zeros(p_tot, p_tot),
            xtwz: vec![0.0_f64; p_tot],
            beta_cand: vec![0.0_f64; p_tot],
            d_beta: vec![0.0_f64; p_tot],
            d_eta: vec![0.0_f64; n],
            b_try: vec![0.0_f64; p_tot],
            eta_try: vec![0.0_f64; n],
            prod_ws: ProductWorkspace::default(),
        }
    }
}

struct WoodGcvScratch {
    h: Mat<f64>,
    gamma: Vec<f64>,
    res_f: Vec<f64>,
    sigma_res: Vec<f64>,
    w: Vec<f64>,
    h_inv_sigma: Mat<f64>,
    m_mat: Mat<f64>,
    s_gamma: Vec<f64>,
    lambdas: Vec<f64>,
    prod_ws: ProductWorkspace,
}

impl WoodGcvScratch {
    fn new(p: usize, s_count: usize) -> Self {
        Self {
            h: Mat::<f64>::zeros(p, p),
            gamma: vec![0.0_f64; p],
            res_f: vec![0.0_f64; p],
            sigma_res: vec![0.0_f64; p],
            w: vec![0.0_f64; p],
            h_inv_sigma: Mat::<f64>::zeros(p, p),
            m_mat: Mat::<f64>::zeros(p, p),
            s_gamma: vec![0.0_f64; p],
            lambdas: vec![0.0_f64; s_count],
            prod_ws: ProductWorkspace::default(),
        }
    }
}

struct WoodCompressedGam {
    n: usize,
    p: usize,
    s_count: usize,
    u: Mat<f64>,
    v: Mat<f64>,
    sigma: Vec<f64>,
    sigma_sq: Vec<f64>,
    f: Vec<f64>,
    sigma_f: Vec<f64>,
    r_perp_sq: f64,
    s_tildes: Vec<Mat<f64>>,
    y_mean_hi: f64,
    y_mean_lo: f64,
    s_y: f64,
    scratch: RefCell<WoodGcvScratch>,
}

impl WoodCompressedGam {
    fn build(
        design: MatRef<'_, f64>,
        y: &[f64],
        penalties: &[Mat<f64>],
        offsets: &[usize],
        center_y: bool,
    ) -> SoResult<Self> {
        let n = design.nrows();
        let p = design.ncols();
        let s_count = penalties.len();

        let (y_mean_hi, y_mean_lo, y_c_vec) = if center_y {
            let parts = accurate_mean_and_residuals(y)?;
            (parts.mean, parts.mean_lo, parts.residuals)
        } else {
            (0.0, 0.0, y.to_vec())
        };

        let y_c_max = inf_norm(&y_c_vec);
        let s_y = if y_c_max > 0.0 && !(1e-100..=1e100).contains(&y_c_max) {
            exact_pow2_scale(y_c_max)
        } else {
            1.0
        };
        let y_tilde: Vec<f64> = if s_y == 1.0 {
            y_c_vec
        } else {
            y_c_vec.iter().map(|&yi| yi / s_y).collect()
        };

        let svd = SvdSolver::factor_thin(design)?;
        let u_ref = svd.u();
        let v_ref = svd.v();
        let raw_sigma = svd.singular_values();
        let sigma_max = raw_sigma.first().copied().unwrap_or(0.0);
        let thresh = (n.max(p) as f64) * f64::EPSILON * sigma_max;

        let mut sigma = vec![0.0_f64; p];
        let mut sigma_sq = vec![0.0_f64; p];
        for (j, &sj) in raw_sigma.iter().enumerate().take(p) {
            if sigma_max > 0.0 && sj > thresh {
                sigma[j] = sj;
                sigma_sq[j] = sj * sj;
            }
        }

        let f = mat_vec_mul(u_ref.transpose(), &y_tilde)?;
        let mut y_perp = y_tilde;
        mat_vec_update(1.0, &mut y_perp, -1.0, u_ref, &f)?;
        let r_perp_norm = l2_norm(&y_perp);
        let r_perp_sq = r_perp_norm * r_perp_norm;

        let sigma_f: Vec<f64> = sigma
            .iter()
            .zip(f.iter())
            .map(|(&sj, &fj)| sj * fj)
            .collect();

        let mut s_tildes = Vec::with_capacity(s_count);
        for (p_s, &off) in penalties.iter().zip(offsets.iter()) {
            let k_s = p_s.nrows();
            let v_s = v_ref.subrows(off, k_s).map_err(map_error)?;
            let sv = mat_mul(p_s.as_ref(), v_s)?;
            let mut s_tilde = mat_mul(v_s.transpose(), sv.as_ref())?;
            symmetrize(&mut s_tilde)?;
            s_tildes.push(s_tilde);
        }

        Ok(Self {
            n,
            p,
            s_count,
            u: u_ref.to_owned_mat(),
            v: v_ref.to_owned_mat(),
            sigma,
            sigma_sq,
            f,
            sigma_f,
            r_perp_sq,
            s_tildes,
            y_mean_hi,
            y_mean_lo,
            s_y,
            scratch: RefCell::new(WoodGcvScratch::new(p, s_count)),
        })
    }

    fn assemble_h(&self, lambdas: &[f64], h: &mut Mat<f64>) {
        let p = self.p;
        if let Some(h_slice) = h.try_as_col_major_slice_mut() {
            h_slice.fill(0.0);
            for j in 0..p {
                h_slice[j * p + j] = self.sigma_sq[j];
            }
            for (s_tilde, &lam) in self.s_tildes.iter().zip(lambdas.iter()) {
                if lam != 0.0
                    && let Some(s_slice) = s_tilde.try_as_col_major_slice()
                {
                    for (dst, &sv) in h_slice.iter_mut().zip(s_slice.iter()) {
                        *dst += lam * sv;
                    }
                }
            }
        } else {
            for j in 0..p {
                for i in 0..p {
                    h[(i, j)] = if i == j { self.sigma_sq[j] } else { 0.0 };
                }
            }
            for (s_tilde, &lam) in self.s_tildes.iter().zip(lambdas.iter()) {
                if lam != 0.0 {
                    for j in 0..p {
                        for i in 0..p {
                            h[(i, j)] += lam * s_tilde[(i, j)];
                        }
                    }
                }
            }
        }
    }

    fn eval_rho(&self, rho: &[f64], grad_out: Option<&mut [f64]>) -> SoResult<f64> {
        let mut sc = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("WoodCompressedGam scratch re-entrancy error".to_owned())
        })?;
        let p = self.p;
        let nf = self.n as f64;
        for (dst, &r) in sc.lambdas.iter_mut().zip(rho.iter()) {
            *dst = r.exp();
        }
        let WoodGcvScratch {
            h,
            gamma,
            res_f,
            sigma_res,
            w,
            h_inv_sigma,
            m_mat,
            s_gamma,
            lambdas,
            prod_ws,
        } = &mut *sc;

        self.assemble_h(lambdas, h);
        let (chol_opt, h_inv) = solve_and_invert_psd(h.as_ref(), &self.sigma_f, gamma)?;

        let mut d_res_sq = 0.0_f64;
        let mut tau = 0.0_f64;
        for j in 0..p {
            let rf = self.f[j] - self.sigma[j] * gamma[j];
            res_f[j] = rf;
            d_res_sq += rf * rf;
            tau += self.sigma_sq[j] * h_inv[(j, j)];
        }
        let d_val = self.r_perp_sq + d_res_sq;
        let delta_raw = nf - tau;
        let delta = delta_raw.max(1e-6);
        let inv_delta = 1.0 / delta;
        let outer_scale = nf * inv_delta * inv_delta;
        let gcv = d_val * outer_scale;
        if !gcv.is_finite() {
            return Err(SoError::NumericalInstability(
                "WoodCompressedGam::eval_rho produced non-finite GCV".to_owned(),
            ));
        }

        if let Some(grad) = grad_out {
            for ((dst, &sj), &rf) in sigma_res
                .iter_mut()
                .zip(self.sigma.iter())
                .zip(res_f.iter())
            {
                *dst = sj * rf;
            }
            if let Some(ref chol) = chol_opt {
                let l = chol.lower_factor();
                w.copy_from_slice(sigma_res);
                solve_lower_in_place(l, w)?;
                solve_lower_transpose_in_place(l, w)?;
            } else {
                mat_vec_mul_into(h_inv.as_ref(), sigma_res, w)?;
            }
            for j in 0..p {
                let sj = self.sigma[j];
                for i in 0..p {
                    h_inv_sigma[(i, j)] = h_inv[(i, j)] * sj;
                }
            }
            prod_ws.mul_into(
                0.0,
                m_mat.as_mut(),
                1.0,
                h_inv_sigma.as_ref(),
                h_inv_sigma.as_ref().transpose(),
            )?;

            let dtau_mult = if delta_raw > 1e-6 {
                2.0 * d_val * inv_delta
            } else {
                0.0
            };

            for (s_idx, s_tilde) in self.s_tildes.iter().enumerate() {
                let lam = lambdas[s_idx];
                mat_vec_mul_into(s_tilde.as_ref(), gamma, s_gamma)?;
                let d_d = 2.0 * lam * plain_dot(w, s_gamma);
                let tr_sm = plain_frob_inner(s_tilde.as_ref(), m_mat.as_ref());
                let d_tau = -lam * tr_sm;
                grad[s_idx] = outer_scale * (d_d + dtau_mult * d_tau);
            }
        }
        Ok(gcv)
    }

    fn optimize_gcv(&self, warm_rho: Option<&[f64]>) -> SoResult<(Vec<f64>, Vec<f64>)> {
        let s_count = self.s_count;
        let scan_lo = -8.0_f64;
        let scan_hi = 10.0_f64;
        let n_scan = 9usize;

        let mut best_rho = vec![0.0_f64; s_count];
        let mut best_gcv = f64::INFINITY;
        let mut trial = vec![0.0_f64; s_count];

        if let Some(wr) = warm_rho {
            for (dst, &v) in trial.iter_mut().zip(wr.iter()) {
                *dst = v.clamp(-12.0, 16.0);
            }
            if let Ok(val) = self.eval_rho(&trial, None)
                && val.is_finite()
            {
                best_gcv = val;
                best_rho.copy_from_slice(&trial);
            }
        }

        for k in 0..n_scan {
            let r_val = scan_lo + (scan_hi - scan_lo) * (k as f64) / ((n_scan - 1) as f64);
            trial.fill(r_val);
            if let Ok(val) = self.eval_rho(&trial, None)
                && val.is_finite()
                && (val < best_gcv || (val == 0.0 && best_gcv == 0.0 && r_val > best_rho[0]))
            {
                best_gcv = val;
                best_rho.copy_from_slice(&trial);
            }
        }

        if !best_gcv.is_finite() || best_gcv <= 0.0 {
            let lams = best_rho.iter().map(|&r| r.exp()).collect();
            return Ok((best_rho, lams));
        }

        let obj = ScaledWoodGcvObj {
            wood: self,
            inv_scale: 1.0 / best_gcv,
        };
        let bounds = Bounds::uniform(s_count, Some(-12.0), Some(16.0))?;
        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 80,
                grad_tol: 1e-7,
                f_tol: 1e-12,
                x_tol: 1e-10,
            },
            memory: 8,
            wolfe: WolfeConfig::default(),
        };

        if let Ok(res) = minimize_lbfgs_b(&obj, &best_rho, &bounds, &lbfgs_cfg)
            && res.x.len() == s_count
            && let Ok(val) = self.eval_rho(&res.x, None)
            && val.is_finite()
            && val <= best_gcv
        {
            best_rho = res.x;
        }

        let lams = best_rho.iter().map(|&r| r.exp()).collect();
        Ok((best_rho, lams))
    }

    fn solve_beta_only(&self, lambdas: &[f64]) -> SoResult<Vec<f64>> {
        let mut sc = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("WoodCompressedGam scratch re-entrancy error".to_owned())
        })?;
        let WoodGcvScratch { h, gamma, .. } = &mut *sc;
        self.assemble_h(lambdas, h);
        let _ = solve_and_invert_psd(h.as_ref(), &self.sigma_f, gamma)?;
        let mut beta = mat_vec_mul(self.v.as_ref(), gamma)?;
        if self.s_y != 1.0 {
            for b in &mut beta {
                *b *= self.s_y;
            }
        }
        if self.y_mean_hi != 0.0 || self.y_mean_lo != 0.0 {
            let (b0_hi, b0_lo) = two_sum(self.y_mean_hi, beta[0]);
            beta[0] = b0_hi + (b0_lo + self.y_mean_lo);
        }
        Ok(beta)
    }

    fn recover_gaussian_solution(
        &self,
        lambdas: &[f64],
        penalties: &[Mat<f64>],
        offsets: &[usize],
    ) -> SoResult<PirlsSolution> {
        let p = self.p;
        let nf = self.n as f64;
        let mut sc = self.scratch.try_borrow_mut().map_err(|_| {
            SoError::NumericalInstability("WoodCompressedGam scratch re-entrancy error".to_owned())
        })?;
        let WoodGcvScratch { h, gamma, .. } = &mut *sc;

        self.assemble_h(lambdas, h);
        let (_, h_inv_rot) = solve_and_invert_psd(h.as_ref(), &self.sigma_f, gamma)?;

        let mut d_res_sq = 0.0_f64;
        let mut tau = 0.0_f64;
        for j in 0..p {
            let rf = self.f[j] - self.sigma[j] * gamma[j];
            d_res_sq += rf * rf;
            tau += self.sigma_sq[j] * h_inv_rot[(j, j)];
        }
        let d_tilde = self.r_perp_sq + d_res_sq;

        let mut beta = mat_vec_mul(self.v.as_ref(), gamma)?;
        if self.s_y != 1.0 {
            for b in &mut beta {
                *b *= self.s_y;
            }
        }
        let (b0_hi, b0_lo) = two_sum(self.y_mean_hi, beta[0]);
        beta[0] = b0_hi + (b0_lo + self.y_mean_lo);

        let sigma_gamma: Vec<f64> = self
            .sigma
            .iter()
            .zip(gamma.iter())
            .map(|(&sj, &gj)| sj * gj)
            .collect();
        let mut eta = mat_vec_mul(self.u.as_ref(), &sigma_gamma)?;
        for slot in &mut eta {
            *slot = (*slot * self.s_y + self.y_mean_lo) + self.y_mean_hi;
        }
        let mu = eta.clone();

        // Recover full original-space H^{-1} = V H_rot^{-1} V^T and X^T X = V Sigma^2 V^T.
        let vh = mat_mul(self.v.as_ref(), h_inv_rot.as_ref())?;
        let mut h_inv = mat_mul(vh.as_ref(), self.v.as_ref().transpose())?;
        symmetrize(&mut h_inv)?;

        let vs2 = Mat::from_fn(p, p, |i, j| self.v[(i, j)] * self.sigma_sq[j]);
        let mut xtwx = mat_mul(vs2.as_ref(), self.v.as_ref().transpose())?;
        symmetrize(&mut xtwx)?;

        let mut h_inv_s2 = Mat::<f64>::zeros(p, p);
        for b in 0..p {
            let s2 = self.sigma_sq[b];
            for a in 0..p {
                h_inv_s2[(a, b)] = h_inv_rot[(a, b)] * s2;
            }
        }
        let v_h_inv_s2 = mat_mul(self.v.as_ref(), h_inv_s2.as_ref())?;
        let mut diag_hat = vec![0.0_f64; p];
        for (j, slot) in diag_hat.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for c in 0..p {
                acc += v_h_inv_s2[(j, c)] * self.v[(j, c)];
            }
            *slot = acc;
        }

        let edf_total = tau.clamp(1.0, nf - 1e-6);
        let mut edf_per_smooth = Vec::with_capacity(penalties.len());
        for (p_s, &off) in penalties.iter().zip(offsets.iter()) {
            let k = p_s.nrows();
            let edf_s = diag_hat[off..off + k]
                .iter()
                .sum::<f64>()
                .clamp(0.0, k as f64);
            edf_per_smooth.push(edf_s);
        }

        let deviance = (d_tilde * self.s_y) * self.s_y;
        let denom = (nf - edf_total).max(1e-6);
        let gcv = deviance * ((nf / denom) / denom);

        Ok(PirlsSolution {
            beta,
            eta,
            mu,
            deviance,
            edf_total,
            edf_per_smooth,
            gcv,
            converged: true,
            iterations: 1,
            xtwx,
            h_inv,
        })
    }
}

struct ScaledWoodGcvObj<'a> {
    wood: &'a WoodCompressedGam,
    inv_scale: f64,
}

impl ScalarObjective for ScaledWoodGcvObj<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        Ok(self.wood.eval_rho(x, None)? * self.inv_scale)
    }
}

impl DiffObjective for ScaledWoodGcvObj<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let v = self.wood.eval_rho(x, Some(grad))?;
        for g in grad.iter_mut() {
            *g *= self.inv_scale;
        }
        Ok(v * self.inv_scale)
    }
}

fn fill_block_penalty(
    penalties: &[Mat<f64>],
    offsets: &[usize],
    lambdas: &[f64],
    p_tot_mat: &mut Mat<f64>,
) {
    if let Some(slice) = p_tot_mat.try_as_col_major_slice_mut() {
        slice.fill(0.0);
    } else {
        for j in 0..p_tot_mat.ncols() {
            for i in 0..p_tot_mat.nrows() {
                p_tot_mat[(i, j)] = 0.0;
            }
        }
    }
    for (s_idx, (p_s, &off)) in penalties.iter().zip(offsets.iter()).enumerate() {
        let k = p_s.nrows();
        let lam = lambdas[s_idx];
        if lam == 0.0 {
            continue;
        }
        for j in 0..k {
            for i in 0..k {
                p_tot_mat[(off + i, off + j)] += lam * p_s[(i, j)];
            }
        }
    }
}

fn solve_gam_pirls(
    prob: &GamPirlsProblem<'_>,
    lambdas: &[f64],
    beta_init: Option<&[f64]>,
    scratch: &mut PirlsScratch,
) -> SoResult<PirlsSolution> {
    let design = prob.design;
    let y = prob.y;
    let penalties = prob.penalties;
    let offsets = prob.offsets;
    let family = prob.family;
    let link = prob.link;
    let max_iter = prob.max_iter;
    let tol = prob.tol;
    let n = design.nrows();
    let p_tot = design.ncols();
    let nf = n as f64;

    fill_block_penalty(penalties, offsets, lambdas, &mut scratch.p_tot_mat);

    let mut beta = if let Some(b0) = beta_init
        && b0.len() == p_tot
        && b0.iter().all(|v| v.is_finite())
    {
        b0.to_vec()
    } else {
        let mu0_vec = family.initial_mu(y);
        let mu0_mean = mu0_vec.iter().sum::<f64>() / nf;
        let mut b = vec![0.0_f64; p_tot];
        b[0] = link.link(mu0_mean);
        b
    };
    let mut eta = mat_vec_mul(design, &beta)?;
    if !eta.iter().all(|&e| link.is_valid_eta_for(family, e)) {
        let mu0_vec = family.initial_mu(y);
        let mu0_mean = mu0_vec.iter().sum::<f64>() / nf;
        beta.fill(0.0);
        beta[0] = link.link(mu0_mean);
        mat_vec_mul_into(design, &beta, &mut eta)?;
    }

    let eval_pen_dev = |eta_v: &[f64], b_v: &[f64], p_mat: MatRef<'_, f64>| -> SoResult<f64> {
        let mut dev = 0.0_f64;
        for (&ei, &yi) in eta_v.iter().zip(y.iter()) {
            dev += family.unit_deviance(yi, link.inv_link(ei));
        }
        Ok(dev + quad_form(b_v, p_mat)?)
    };

    let mut cur_pen_dev = eval_pen_dev(&eta, &beta, scratch.p_tot_mat.as_ref())?;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut last_chol: Option<CholeskySolver> = None;
    let mut last_h_inv_fallback: Option<Mat<f64>> = None;

    for iter in 0..max_iter {
        iterations = iter + 1;
        for (((&ei, &yi), w_slot), wz_slot) in eta
            .iter()
            .zip(y.iter())
            .zip(scratch.w_vec.iter_mut())
            .zip(scratch.wz_vec.iter_mut())
        {
            let mu = link.inv_link(ei);
            let dmu = link.dmu_deta(ei);
            let var = family.variance(mu).max(1e-15);
            let wi = ((dmu * dmu) / var).max(1e-12);
            let dmu_safe = if dmu.abs() < 1e-12 {
                1e-12_f64.copysign(dmu)
            } else {
                dmu
            };
            let zi = ei + (yi - mu) / dmu_safe;
            *w_slot = wi;
            *wz_slot = wi * zi;
        }

        scratch
            .prod_ws
            .weighted_into(&mut scratch.xtwx, design, &scratch.w_vec)?;
        mat_vec_mul_into(design.transpose(), &scratch.wz_vec, &mut scratch.xtwz)?;

        for j in 0..p_tot {
            for i in 0..p_tot {
                scratch.h_mat[(i, j)] = scratch.xtwx[(i, j)] + scratch.p_tot_mat[(i, j)];
            }
        }
        symmetrize(&mut scratch.h_mat)?;

        let mut used_chol = None;
        let mut used_inv = None;
        if let Ok(chol) = CholeskySolver::factor_with_par(scratch.h_mat.as_ref(), Par::Seq)
            && cholesky_diag_healthy(&chol)
        {
            let l = chol.lower_factor();
            scratch.beta_cand.copy_from_slice(&scratch.xtwz);
            if solve_lower_in_place(l, &mut scratch.beta_cand).is_ok()
                && solve_lower_transpose_in_place(l, &mut scratch.beta_cand).is_ok()
                && scratch.beta_cand.iter().all(|v| v.is_finite())
            {
                used_chol = Some(chol);
            }
        }
        if used_chol.is_none() {
            let eig = SymEigSolver::factor_with_par(scratch.h_mat.as_ref(), Par::Seq)?;
            let (h_inv, _) = eig.psd_pinv_with_rank(1e-12)?;
            mat_vec_mul_into(h_inv.as_ref(), &scratch.xtwz, &mut scratch.beta_cand)?;
            used_inv = Some(h_inv);
        }

        last_chol = used_chol;
        last_h_inv_fallback = used_inv;

        for ((db, &bc), &bo) in scratch
            .d_beta
            .iter_mut()
            .zip(scratch.beta_cand.iter())
            .zip(beta.iter())
        {
            *db = bc - bo;
        }
        mat_vec_mul_into(design, &scratch.d_beta, &mut scratch.d_eta)?;

        let mut step = 1.0_f64;
        let mut accepted = None;
        for _ in 0..20 {
            for ((bt, &bo), &db) in scratch
                .b_try
                .iter_mut()
                .zip(beta.iter())
                .zip(scratch.d_beta.iter())
            {
                *bt = bo + step * db;
            }
            let mut valid = true;
            for ((et, &eo), &de) in scratch
                .eta_try
                .iter_mut()
                .zip(eta.iter())
                .zip(scratch.d_eta.iter())
            {
                let e_val = eo + step * de;
                if !link.is_valid_eta_for(family, e_val) {
                    valid = false;
                    break;
                }
                *et = e_val;
            }
            if valid {
                let pd_try = match eval_pen_dev(
                    &scratch.eta_try,
                    &scratch.b_try,
                    scratch.p_tot_mat.as_ref(),
                ) {
                    Ok(pd) => pd,
                    Err(SoError::NumericalInstability(_)) => f64::INFINITY,
                    Err(err) => return Err(err),
                };
                if pd_try.is_finite() && pd_try <= cur_pen_dev + 1e-10 * cur_pen_dev.abs().max(1.0)
                {
                    accepted = Some(pd_try);
                    break;
                }
            }
            step *= 0.5;
        }

        let Some(pd_next) = accepted else {
            break;
        };
        let max_delta = scratch
            .b_try
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let b_scale = scratch
            .b_try
            .iter()
            .fold(1.0_f64, |acc, &v| acc.max(v.abs()));

        beta.copy_from_slice(&scratch.b_try);
        eta.copy_from_slice(&scratch.eta_try);
        cur_pen_dev = pd_next;

        if max_delta <= tol * b_scale {
            converged = true;
            break;
        }
    }

    let mu: Vec<f64> = eta.iter().map(|&e| link.inv_link(e)).collect();
    let deviance: f64 = y
        .iter()
        .zip(mu.iter())
        .map(|(&yi, &mi)| family.unit_deviance(yi, mi))
        .sum();

    let h_inv = if let Some(chol) = last_chol {
        chol.inverse()?
    } else if let Some(inv) = last_h_inv_fallback {
        inv
    } else {
        let eig = SymEigSolver::factor_with_par(scratch.h_mat.as_ref(), Par::Seq)?;
        eig.psd_pinv_with_rank(1e-12)?.0
    };

    let mut diag_hat = vec![0.0_f64; p_tot];
    for (j, slot) in diag_hat.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for i in 0..p_tot {
            acc += h_inv[(j, i)] * scratch.xtwx[(i, j)];
        }
        *slot = acc;
    }

    let edf_total: f64 = diag_hat.iter().sum::<f64>().clamp(1.0, nf - 1e-6);
    let mut edf_per_smooth = Vec::with_capacity(penalties.len());
    for (p_s, &off) in penalties.iter().zip(offsets.iter()) {
        let k = p_s.nrows();
        let edf_s: f64 = diag_hat[off..off + k]
            .iter()
            .sum::<f64>()
            .clamp(0.0, k as f64);
        edf_per_smooth.push(edf_s);
    }

    let denom = (nf - edf_total).max(1e-6);
    let gcv = deviance * ((nf / denom) / denom);

    Ok(PirlsSolution {
        beta,
        eta,
        mu,
        deviance,
        edf_total,
        edf_per_smooth,
        gcv,
        converged,
        iterations,
        xtwx: scratch.xtwx.clone(),
        h_inv,
    })
}

fn wood_performance_iteration(
    prob: &GamPirlsProblem<'_>,
    scratch: &mut PirlsScratch,
) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let design = prob.design;
    let y = prob.y;
    let penalties = prob.penalties;
    let offsets = prob.offsets;
    let family = prob.family;
    let link = prob.link;
    let n = design.nrows();
    let p_tot = design.ncols();
    let s_count = penalties.len();
    let nf = n as f64;

    let mu0_vec = family.initial_mu(y);
    let mu0_mean = mu0_vec.iter().sum::<f64>() / nf;
    let mut beta = vec![0.0_f64; p_tot];
    beta[0] = link.link(mu0_mean);
    let mut eta = mat_vec_mul(design, &beta)?;
    let mut lams = vec![1.0_f64; s_count];
    let mut prev_rho: Option<Vec<f64>> = None;

    let mut sqrt_w = vec![0.0_f64; n];
    let mut wz_sqrt = vec![0.0_f64; n];
    let mut wx = Mat::<f64>::zeros(n, p_tot);

    for outer in 0..6 {
        let mut all_finite = true;
        for (((&ei, &yi), sw_slot), wz_slot) in eta
            .iter()
            .zip(y.iter())
            .zip(sqrt_w.iter_mut())
            .zip(wz_sqrt.iter_mut())
        {
            let mu = link.inv_link(ei);
            let dmu = link.dmu_deta(ei);
            let var = family.variance(mu).max(1e-15);
            let wi = ((dmu * dmu) / var).max(1e-12);
            let dmu_safe = if dmu.abs() < 1e-12 {
                1e-12_f64.copysign(dmu)
            } else {
                dmu
            };
            let sw = wi.sqrt();
            let zi = ei + (yi - mu) / dmu_safe;
            let wz_val = sw * zi;
            if !sw.is_finite() || !wz_val.is_finite() {
                all_finite = false;
                break;
            }
            *sw_slot = sw;
            *wz_slot = wz_val;
        }
        if !all_finite {
            break;
        }

        for j in 0..p_tot {
            for i in 0..n {
                wx[(i, j)] = sqrt_w[i] * design[(i, j)];
            }
        }

        let Ok(wood) = WoodCompressedGam::build(wx.as_ref(), &wz_sqrt, penalties, offsets, false)
        else {
            break;
        };
        let Ok((rho_opt, lams_opt)) = wood.optimize_gcv(prev_rho.as_deref()) else {
            break;
        };
        let Ok(beta_cand) = wood.solve_beta_only(&lams_opt) else {
            break;
        };

        fill_block_penalty(penalties, offsets, &lams_opt, &mut scratch.p_tot_mat);
        let cur_pen_dev = {
            let mut dev = 0.0_f64;
            for (&ei, &yi) in eta.iter().zip(y.iter()) {
                dev += family.unit_deviance(yi, link.inv_link(ei));
            }
            match quad_form(&beta, scratch.p_tot_mat.as_ref()) {
                Ok(q) => dev + q,
                Err(_) => break,
            }
        };

        for ((db, &bc), &bo) in scratch
            .d_beta
            .iter_mut()
            .zip(beta_cand.iter())
            .zip(beta.iter())
        {
            *db = bc - bo;
        }
        mat_vec_mul_into(design, &scratch.d_beta, &mut scratch.d_eta)?;

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _ in 0..20 {
            for ((bt, &bo), &db) in scratch
                .b_try
                .iter_mut()
                .zip(beta.iter())
                .zip(scratch.d_beta.iter())
            {
                *bt = bo + step * db;
            }
            let mut valid = true;
            for ((et, &eo), &de) in scratch
                .eta_try
                .iter_mut()
                .zip(eta.iter())
                .zip(scratch.d_eta.iter())
            {
                let e_val = eo + step * de;
                if !link.is_valid_eta_for(family, e_val) {
                    valid = false;
                    break;
                }
                *et = e_val;
            }
            if valid {
                let mut dev = 0.0_f64;
                for (&ei, &yi) in scratch.eta_try.iter().zip(y.iter()) {
                    dev += family.unit_deviance(yi, link.inv_link(ei));
                }
                if let Ok(q) = quad_form(&scratch.b_try, scratch.p_tot_mat.as_ref()) {
                    let pd_try = dev + q;
                    if pd_try.is_finite()
                        && pd_try <= cur_pen_dev + 1e-10 * cur_pen_dev.abs().max(1.0)
                    {
                        accepted = true;
                        break;
                    }
                }
            }
            step *= 0.5;
        }

        if !accepted {
            lams = lams_opt;
            break;
        }

        let max_delta_beta = scratch
            .b_try
            .iter()
            .zip(beta.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        let b_scale = scratch
            .b_try
            .iter()
            .fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        let max_delta_rho = prev_rho.as_ref().map_or(f64::INFINITY, |pr| {
            rho_opt
                .iter()
                .zip(pr.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()))
        });

        beta.copy_from_slice(&scratch.b_try);
        eta.copy_from_slice(&scratch.eta_try);
        lams = lams_opt;
        prev_rho = Some(rho_opt);

        if outer >= 1 && max_delta_beta <= prob.tol * b_scale && max_delta_rho <= 1e-2 {
            break;
        }
    }

    Ok((lams, beta))
}

struct LegacyGamDesignBundle {
    bases: Vec<BSplineBasis>,
    basis_col_means: Vec<Vec<f64>>,
    z_bases: Vec<Mat<f64>>,
    penalties: Vec<Mat<f64>>,
    offsets: Vec<usize>,
    design: Mat<f64>,
    smooth_blocks: Vec<FittedSmoothBlock>,
}

fn build_legacy_gam_design(
    x_smooths: &[&[f64]],
    n: usize,
    config: &GamConfig,
) -> SoResult<LegacyGamDesignBundle> {
    let s_count = x_smooths.len();
    let nf = n as f64;
    let mut bases = Vec::with_capacity(s_count);
    let mut basis_col_means = Vec::with_capacity(s_count);
    let mut z_bases = Vec::with_capacity(s_count);
    let mut proj_mats = Vec::with_capacity(s_count);
    let mut penalties = Vec::with_capacity(s_count);
    let mut offsets = Vec::with_capacity(s_count);
    let mut smooth_blocks = Vec::with_capacity(s_count);
    let mut p_tot = 1usize;

    for (s_idx, &xs) in x_smooths.iter().enumerate() {
        let basis = BSplineBasis::fit(xs, config.n_basis, config.degree, true)?;
        let mat = basis.eval(xs)?;
        let k = basis.df();
        let mut means = vec![0.0_f64; k];
        for (j, slot) in means.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for i in 0..n {
                sum += mat[(i, j)];
            }
            *slot = sum / nf;
        }
        let z_s = sum_to_zero_nullspace(&means);
        let b_proj = mat_mul(mat.as_ref(), z_s.as_ref())?;
        let s_raw = diff_penalty(k, 2)?;
        let sz = mat_mul(s_raw.as_ref(), z_s.as_ref())?;
        let mut s_proj = mat_mul(z_s.as_ref().transpose(), sz.as_ref())?;
        symmetrize(&mut s_proj)?;

        let km1 = z_s.ncols();
        offsets.push(p_tot);
        p_tot += km1;
        smooth_blocks.push(FittedSmoothBlock {
            label: format!("s(x{s_idx})"),
            spec: SmoothBasis::PSpline {
                n_basis: config.n_basis,
                degree: config.degree,
                pen_order: 2,
            },
            col_indices: vec![s_idx],
            kind: FittedSmoothKind::PSpline(FittedPSpline {
                bspline: basis.clone(),
                col_means: means.clone(),
                z_constraint: Some(z_s.clone()),
                pen_order: 2,
            }),
            n_cols: km1,
            penalties: vec![s_proj.clone()],
            penalty_rank: k.saturating_sub(2),
        });
        penalties.push(s_proj);
        bases.push(basis);
        basis_col_means.push(means);
        z_bases.push(z_s);
        proj_mats.push(b_proj);
    }

    let mut design = Mat::<f64>::zeros(n, p_tot);
    for i in 0..n {
        design[(i, 0)] = 1.0;
    }
    for (s_idx, b_proj) in proj_mats.iter().enumerate() {
        let off = offsets[s_idx];
        let km1 = b_proj.ncols();
        for j in 0..km1 {
            for i in 0..n {
                design[(i, off + j)] = b_proj[(i, j)];
            }
        }
    }

    Ok(LegacyGamDesignBundle {
        bases,
        basis_col_means,
        z_bases,
        penalties,
        offsets,
        design,
        smooth_blocks,
    })
}

/// Test-only helper exposing Wood compressed Gaussian GCV value and exact analytic gradient.
#[cfg(test)]
pub(crate) fn wood_gcv_value_and_grad_for_test(
    x_smooths: &[&[f64]],
    y: &[f64],
    config: &GamConfig,
    rho: &[f64],
) -> SoResult<(f64, Vec<f64>)> {
    let n = y.len();
    let bundle = build_legacy_gam_design(x_smooths, n, config)?;
    let wood = WoodCompressedGam::build(
        bundle.design.as_ref(),
        y,
        &bundle.penalties,
        &bundle.offsets,
        true,
    )?;
    let mut grad = vec![0.0_f64; x_smooths.len()];
    let raw_gcv = wood.eval_rho(rho, Some(&mut grad))?;
    let s2 = wood.s_y * wood.s_y;
    for g in &mut grad {
        *g *= s2;
    }
    Ok((raw_gcv * s2, grad))
}

/// Test-only helper exposing direct uncompressed full-$N$ `solve_gam_pirls` evaluation.
#[cfg(test)]
pub(crate) fn direct_pirls_gcv_for_test(
    x_smooths: &[&[f64]],
    y: &[f64],
    family: GlmFamily,
    config: &GamConfig,
    lambdas: &[f64],
) -> SoResult<(f64, f64, f64, Vec<f64>)> {
    let n = y.len();
    let link = config.link.unwrap_or_else(|| family.default_link());
    let bundle = build_legacy_gam_design(x_smooths, n, config)?;
    let prob = GamPirlsProblem {
        design: bundle.design.as_ref(),
        y,
        penalties: &bundle.penalties,
        offsets: &bundle.offsets,
        family,
        link,
        max_iter: config.max_iter,
        tol: config.tol,
    };
    let mut scratch = PirlsScratch::new(n, bundle.design.ncols());
    let sol = solve_gam_pirls(&prob, lambdas, None, &mut scratch)?;
    Ok((sol.gcv, sol.deviance, sol.edf_total, sol.mu))
}

// ============================================================================
// 4. GamModel::fit (0.8.1 Compatible) & GamModel::fit_spec (Full mgcv Parity)
// ============================================================================

/// Generalized Additive Model estimator (`mgcv`-grade REML/ML/GCV/UBRE + `ps`/`tp`/`cc`/`te`/`ti`/`ad`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GamModel;

impl GamModel {
    /// Fit a P-spline GAM $\eta_i = \beta_0 + \sum_{s=1}^S f_s(x_i^{(s)})$ for any [`GlmFamily`]
    /// (100% 0.8.1 backwards-compatible).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if smooth slices are empty or mismatched, `n_basis < degree + 2`,
    /// or PIRLS fails.
    pub fn fit(
        x_smooths: &[&[f64]],
        y: &[f64],
        family: GlmFamily,
        config: &GamConfig,
    ) -> SoResult<GamFit> {
        if x_smooths.is_empty() {
            return Err(SoError::InvalidInput(
                "GamModel::fit requires at least one smooth predictor slice".to_owned(),
            ));
        }
        validate_non_empty("GamModel::fit", y)?;
        let n = y.len();
        validate_finite_slice("y", y)?;
        family.validate()?;
        family.validate_response(y)?;
        let link = config.link.unwrap_or_else(|| family.default_link());
        link.validate()?;
        config.validate()?;

        let s_count = x_smooths.len();
        for (s_idx, &xs) in x_smooths.iter().enumerate() {
            if xs.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("GamModel::fit x_smooths[{s_idx}]"),
                    expected: n,
                    actual: xs.len(),
                });
            }
            validate_finite_slice("x_smooth", xs)?;
        }

        if let Some(lams) = &config.lambdas {
            if lams.len() != s_count {
                return Err(SoError::DimensionMismatch {
                    context: "GamConfig::lambdas".to_owned(),
                    expected: s_count,
                    actual: lams.len(),
                });
            }
            for &lam in lams {
                validate_non_negative("lambda", lam)?;
            }
        }

        let bundle = build_legacy_gam_design(x_smooths, n, config)?;
        let p_tot = bundle.design.ncols();

        let (lambdas, sol) = if family == GlmFamily::Gaussian
            && link == GlmLink::Identity
            && n >= p_tot
        {
            let wood = WoodCompressedGam::build(
                bundle.design.as_ref(),
                y,
                &bundle.penalties,
                &bundle.offsets,
                true,
            )?;
            let lams = match &config.lambdas {
                Some(explicit) => explicit.clone(),
                None => wood.optimize_gcv(None)?.1,
            };
            let sol = wood.recover_gaussian_solution(&lams, &bundle.penalties, &bundle.offsets)?;
            (lams, sol)
        } else {
            let pirls_prob = GamPirlsProblem {
                design: bundle.design.as_ref(),
                y,
                penalties: &bundle.penalties,
                offsets: &bundle.offsets,
                family,
                link,
                max_iter: config.max_iter,
                tol: config.tol,
            };
            let mut scratch = PirlsScratch::new(n, p_tot);
            match &config.lambdas {
                Some(explicit) => {
                    let sol = solve_gam_pirls(&pirls_prob, explicit, None, &mut scratch)?;
                    (explicit.clone(), sol)
                }
                None if n >= p_tot => {
                    let (lams, beta_warm) = wood_performance_iteration(&pirls_prob, &mut scratch)?;
                    let warm_sol =
                        solve_gam_pirls(&pirls_prob, &lams, Some(&beta_warm), &mut scratch)?;
                    let sol = if warm_sol.converged {
                        warm_sol
                    } else if let Ok(cold_sol) =
                        solve_gam_pirls(&pirls_prob, &lams, None, &mut scratch)
                        && (cold_sol.converged || cold_sol.gcv < warm_sol.gcv)
                    {
                        cold_sol
                    } else {
                        warm_sol
                    };
                    (lams, sol)
                }
                None => {
                    let mut lams = vec![1.0_f64; s_count];
                    let rounds = if s_count == 1 { 1 } else { 2 };
                    for _ in 0..rounds {
                        for s_idx in 0..s_count {
                            let grid_lo = -6.0_f64;
                            let grid_hi = 10.0_f64;
                            let n_grid = 17usize;
                            let mut best_g = 0usize;
                            let mut best_val = f64::INFINITY;
                            for g in 0..n_grid {
                                let ll = grid_lo
                                    + (grid_hi - grid_lo) * (g as f64) / ((n_grid - 1) as f64);
                                lams[s_idx] = ll.exp();
                                if let Ok(s_ev) =
                                    solve_gam_pirls(&pirls_prob, &lams, None, &mut scratch)
                                    && s_ev.gcv < best_val
                                {
                                    best_val = s_ev.gcv;
                                    best_g = g;
                                }
                            }
                            let a = if best_g == 0 {
                                grid_lo
                            } else {
                                grid_lo
                                    + (grid_hi - grid_lo) * ((best_g - 1) as f64)
                                        / ((n_grid - 1) as f64)
                            };
                            let b = if best_g + 1 < n_grid {
                                grid_lo
                                    + (grid_hi - grid_lo) * ((best_g + 1) as f64)
                                        / ((n_grid - 1) as f64)
                            } else {
                                grid_hi
                            };
                            let mut trial_lams = lams.clone();
                            let (ll_star, _) = brent_min(
                                |ll| {
                                    trial_lams[s_idx] = ll.exp();
                                    solve_gam_pirls(&pirls_prob, &trial_lams, None, &mut scratch)
                                        .map_or(f64::INFINITY, |s_ev| s_ev.gcv)
                                },
                                a,
                                b,
                                1e-4,
                                40,
                            )?;
                            lams[s_idx] = ll_star.exp();
                        }
                    }
                    let sol = solve_gam_pirls(&pirls_prob, &lams, None, &mut scratch)?;
                    (lams, sol)
                }
            }
        };

        let intercept = sol.beta[0];
        let mut smooth_coefs = Vec::with_capacity(s_count);
        for (z_s, &off) in bundle.z_bases.iter().zip(bundle.offsets.iter()) {
            let km1 = z_s.ncols();
            let gamma_full = mat_vec_mul(z_s.as_ref(), &sol.beta[off..off + km1])?;
            smooth_coefs.push(gamma_full);
        }

        let w0 = vec![1.0_f64; n];
        let smooth_labels: Vec<String> = bundle
            .smooth_blocks
            .iter()
            .map(|b| b.label.clone())
            .collect();
        let smooth_widths: Vec<usize> = bundle.smooth_blocks.iter().map(|b| b.n_cols).collect();
        let mut smooth_r_factors = Vec::with_capacity(s_count);
        for (&off, &w) in bundle.offsets.iter().zip(smooth_widths.iter()) {
            let x_s = bundle.design.as_ref().subcols(off, w).map_err(map_error)?;
            let g_s = gram_xtx(x_s)?;
            smooth_r_factors.push(r_factor_from_gram(g_s.as_ref())?);
        }
        let post = compute_post_fit_stats(
            n,
            y,
            &sol.mu,
            &w0,
            &sol.beta,
            sol.xtwx.as_ref(),
            sol.h_inv.as_ref(),
            family,
            &smooth_labels,
            &bundle.offsets,
            &smooth_widths,
            &smooth_r_factors,
        )?;
        let mut param_names = Vec::with_capacity(p_tot);
        param_names.push("(Intercept)".to_owned());
        for blk in &bundle.smooth_blocks {
            for c in 0..blk.n_cols {
                param_names.push(format!("{}.{c}", blk.label));
            }
        }
        let std_errors = std_errors_from_vcov(post.vcov_beta.as_ref());
        let residuals: Vec<f64> = y
            .iter()
            .zip(sol.mu.iter())
            .map(|(&yi, &mi)| yi - mi)
            .collect();
        let unit_influence = compute_gam_unit_influence(
            bundle.design.as_ref(),
            y,
            &sol.mu,
            &sol.eta,
            &w0,
            family,
            link,
            sol.h_inv.as_ref(),
        )
        .ok();
        let nf = n as f64;
        let ubre = sol.deviance / nf + 2.0 * sol.edf_total / nf - 1.0;

        Ok(GamFit {
            family,
            link,
            intercept,
            smooth_coefs,
            bases: bundle.bases,
            basis_col_means: bundle.basis_col_means,
            lambdas,
            edf_total: sol.edf_total,
            edf_per_smooth: sol.edf_per_smooth,
            fitted: sol.mu,
            eta: sol.eta,
            deviance: sol.deviance,
            gcv: sol.gcv,
            converged: sol.converged,
            iterations: sol.iterations,
            method: if config.lambdas.is_some() {
                GamSmoothingMethod::Fixed
            } else {
                GamSmoothingMethod::Gcv
            },
            scale: post.scale,
            reml_score: None,
            ml_score: None,
            ubre,
            n_obs: n,
            n_param: 1,
            n_param_external: 0,
            has_intercept: true,
            coefficients: sol.beta,
            param_names,
            std_errors,
            vcov_beta: post.vcov_beta,
            vcov_freq: post.vcov_freq,
            smooth_blocks: bundle.smooth_blocks,
            smooth_offsets: bundle.offsets,
            edf1_per_smooth: post.edf1_per_smooth,
            smooth_tests: post.smooth_tests,
            residuals,
            alpha: 0.05,
            unit_influence,
        })
    }

    /// Fit a full `mgcv`-grade GAM with optional parametric design `x_param`, arbitrary
    /// [`SmoothTerm`]s (`ps`, `tp`, `cc`, `te`, `ti`, `ad`), prior `weights`, `offset`, and
    /// Wood (2011) `REML`/`ML`/`GCV`/`UBRE`/`Fixed` smoothness selection.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid specs, dimension mismatches, non-finite data, or
    /// numerical failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches blueprint 2A GamModel::fit_spec signature"
    )]
    pub fn fit_spec(
        x_param: Option<MatRef<'_, f64>>,
        x_smooth_mat: Option<MatRef<'_, f64>>,
        smooth_terms: &[SmoothTerm],
        y: &[f64],
        family: GlmFamily,
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        spec: &GamSpec,
    ) -> SoResult<GamFit> {
        validate_non_empty("GamModel::fit_spec", y)?;
        let n = y.len();
        validate_finite_slice("y", y)?;
        family.validate()?;
        family.validate_response(y)?;
        spec.validate()?;
        let link = spec.link.unwrap_or_else(|| family.default_link());
        link.validate()?;

        if x_param.is_none() && smooth_terms.is_empty() && !spec.include_intercept {
            return Err(SoError::InvalidInput(
                "GamModel::fit_spec requires at least an intercept, parametric design, or smooth term".to_owned(),
            ));
        }
        if let Some(xp) = x_param {
            validate_finite_mat("x_param", xp)?;
            if xp.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GamModel::fit_spec x_param rows".to_owned(),
                    expected: n,
                    actual: xp.nrows(),
                });
            }
        }
        if !smooth_terms.is_empty() {
            let Some(xs) = x_smooth_mat else {
                return Err(SoError::InvalidInput(
                    "GamModel::fit_spec requires x_smooth_mat when smooth_terms is non-empty"
                        .to_owned(),
                ));
            };
            validate_finite_mat("x_smooth_mat", xs)?;
            if xs.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "GamModel::fit_spec x_smooth_mat rows".to_owned(),
                    expected: n,
                    actual: xs.nrows(),
                });
            }
        }

        let w0: Vec<f64> = match weights {
            Some(w) => {
                if w.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "GamModel::fit_spec weights".to_owned(),
                        expected: n,
                        actual: w.len(),
                    });
                }
                for &wi in w {
                    validate_positive("weights", wi)?;
                }
                w.to_vec()
            }
            None => vec![1.0_f64; n],
        };
        let off_vec: Vec<f64> = match offset {
            Some(o) => {
                if o.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "GamModel::fit_spec offset".to_owned(),
                        expected: n,
                        actual: o.len(),
                    });
                }
                validate_finite_slice("offset", o)?;
                o.to_vec()
            }
            None => vec![0.0_f64; n],
        };

        // 1. Build parametric block names & dimensions.
        let n_param_ext = x_param.map_or(0, |xp| xp.ncols());
        let n_param = n_param_ext + usize::from(spec.include_intercept);
        let mut param_names = Vec::new();
        if spec.include_intercept {
            param_names.push("(Intercept)".to_owned());
        }
        if let Some(ref pnames) = spec.param_names {
            if pnames.len() != n_param_ext {
                return Err(SoError::DimensionMismatch {
                    context: "GamSpec::param_names".to_owned(),
                    expected: n_param_ext,
                    actual: pnames.len(),
                });
            }
            param_names.extend(pnames.iter().cloned());
        } else {
            for j in 0..n_param_ext {
                param_names.push(format!("x{j}"));
            }
        }

        // 2. Fit all smooth basis blocks and collect penalties.
        let mut smooth_design_mats: Vec<Mat<f64>> = Vec::with_capacity(smooth_terms.len());
        let mut smooth_blocks: Vec<FittedSmoothBlock> = Vec::with_capacity(smooth_terms.len());
        let mut smooth_offsets: Vec<usize> = Vec::with_capacity(smooth_terms.len());
        let mut penalty_blocks: Vec<PenaltyBlock> = Vec::with_capacity(smooth_terms.len());
        let mut p_tot = n_param;
        let mut m_pen = 0usize;

        if let Some(xs_mat) = x_smooth_mat {
            for term in smooth_terms {
                let x_sub = gather_columns(xs_mat, &term.col_indices)?;
                let (x_s, blk) = fit_smooth_block(
                    &term.label,
                    &term.basis,
                    &term.col_indices,
                    x_sub.as_ref(),
                    term.scale_penalty,
                )?;
                let w = blk.n_cols;
                let pen_indices: Vec<usize> = (m_pen..m_pen + blk.penalties.len()).collect();
                m_pen += blk.penalties.len();
                let p_blk = PenaltyBlock::new(p_tot, w, pen_indices, blk.penalties.clone())?;
                for c in 0..w {
                    param_names.push(format!("{}.{c}", blk.label));
                }
                smooth_offsets.push(p_tot);
                p_tot += w;
                smooth_design_mats.push(x_s);
                smooth_blocks.push(blk);
                penalty_blocks.push(p_blk);
            }
        }

        if let Some(ref lams) = spec.lambdas
            && lams.len() != m_pen
        {
            return Err(SoError::DimensionMismatch {
                context: "GamSpec::lambdas".to_owned(),
                expected: m_pen,
                actual: lams.len(),
            });
        }
        if spec.method == GamSmoothingMethod::Fixed && m_pen > 0 && spec.lambdas.is_none() {
            return Err(SoError::InvalidInput(
                "GamSmoothingMethod::Fixed requires explicit GamSpec::lambdas".to_owned(),
            ));
        }

        // 3. Assemble full n x p_tot design matrix.
        let mut design = Mat::zeros(n, p_tot);
        let mut col_cur = 0usize;
        if spec.include_intercept {
            for i in 0..n {
                design[(i, 0)] = 1.0;
            }
            col_cur = 1;
        }
        if let Some(xp) = x_param {
            for j in 0..n_param_ext {
                for i in 0..n {
                    design[(i, col_cur + j)] = xp[(i, j)];
                }
            }
            col_cur += n_param_ext;
        }
        for (s_mat, &off) in smooth_design_mats.iter().zip(smooth_offsets.iter()) {
            debug_assert_eq!(off, col_cur);
            for j in 0..s_mat.ncols() {
                for i in 0..n {
                    design[(i, off + j)] = s_mat[(i, j)];
                }
            }
            col_cur += s_mat.ncols();
        }

        let (u_plus, m0) = assemble_u_plus(p_tot, &penalty_blocks);
        let warm_rho: Option<Vec<f64>> = spec
            .lambdas
            .as_ref()
            .map(|lams| lams.iter().map(|&l| l.max(1e-16).ln()).collect());

        let is_gauss_id = family == GlmFamily::Gaussian && link == GlmLink::Identity;

        let (
            lambdas,
            beta,
            eta,
            mu,
            deviance,
            xtwx,
            h_inv,
            reml_score,
            ml_score,
            converged,
            iterations,
        ) = if is_gauss_id {
            // Compute exact weighted QR sufficient statistics once via augmented panel.
            let mut aug = Mat::zeros(n, p_tot + 1);
            let mut sum_log_w0 = 0.0_f64;
            for i in 0..n {
                let sw = w0[i].sqrt();
                sum_log_w0 += w0[i].ln();
                for j in 0..p_tot {
                    aug[(i, j)] = sw * design[(i, j)];
                }
                aug[(i, p_tot)] = sw * (y[i] - off_vec[i]);
            }
            let mut r_aug = Mat::zeros(p_tot + 1, p_tot + 1);
            let ws_bytes =
                so_linalg::triangular_qr_panel_workspace_bytes(n, p_tot + 1).map_err(map_error)?;
            let mut ws = so_linalg::Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
            so_linalg::update_triangular_qr_panel_in_place(r_aug.as_mut(), aug.as_ref(), &mut ws)
                .map_err(map_error)?;
            let r_mat = r_aug
                .as_ref()
                .submatrix(0, 0, p_tot, p_tot)
                .map_err(map_error)?
                .to_owned_mat();
            let f_vec: Vec<f64> = (0..p_tot).map(|i| r_aug[(i, p_tot)]).collect();
            let rho_perp = r_aug[(p_tot, p_tot)];
            let mut xtx = mat_mul(r_mat.as_ref().transpose(), r_mat.as_ref())?;
            symmetrize(&mut xtx)?;
            let xty = mat_vec_mul(r_mat.as_ref().transpose(), &f_vec)?;
            let stats = GaussianSufficientStats {
                n,
                p: p_tot,
                xtx: xtx.clone(),
                xty,
                f_vec,
                r_mat,
                rho_perp_sq: rho_perp * rho_perp,
                sum_log_w0,
            };
            let (opt_rho, ev) = optimize_gaussian_smoothing(
                &stats,
                &penalty_blocks,
                u_plus.as_ref(),
                m0,
                m_pen,
                spec.method,
                warm_rho.as_deref(),
            )?;
            let lams: Vec<f64> = if spec.method == GamSmoothingMethod::Fixed {
                spec.lambdas.clone().unwrap_or_default()
            } else {
                opt_rho.iter().map(|&r| r.exp()).collect()
            };
            let mut eta_v = off_vec.clone();
            mat_vec_update(1.0, &mut eta_v, 1.0, design.as_ref(), &ev.beta)?;
            let mu_v = eta_v.clone();
            let reml_sc = (spec.method == GamSmoothingMethod::Reml).then_some(ev.score);
            let ml_sc = (spec.method == GamSmoothingMethod::Ml).then_some(ev.score);
            (
                lams, ev.beta, eta_v, mu_v, ev.d_res, xtx, ev.h_inv, reml_sc, ml_sc, true, 1usize,
            )
        } else {
            // Non-Gaussian family: outer REML/ML via exact reverse-mode L-BFGS-B, or Fixed/GCV/UBRE.
            let (lams, pirls, reml_sc, ml_sc) = match spec.method {
                GamSmoothingMethod::Fixed => {
                    let lams = spec.lambdas.clone().unwrap_or_default();
                    let pr = solve_pirls_general(
                        design.as_ref(),
                        y,
                        &w0,
                        &off_vec,
                        &penalty_blocks,
                        &lams,
                        family,
                        link,
                        None,
                        spec.max_iter,
                        spec.tol,
                    )?;
                    (lams, pr, None, None)
                }
                GamSmoothingMethod::Reml | GamSmoothingMethod::Ml if m_pen > 0 => {
                    let is_reml = spec.method == GamSmoothingMethod::Reml;
                    let (opt_rho, opt_sc, pr, _) = optimize_nongauss_reml_ml(
                        design.as_ref(),
                        y,
                        &w0,
                        &off_vec,
                        &penalty_blocks,
                        u_plus.as_ref(),
                        m0,
                        m_pen,
                        family,
                        link,
                        is_reml,
                        spec.max_iter,
                    )?;
                    let lams: Vec<f64> = opt_rho.iter().map(|&r| r.exp()).collect();
                    (
                        lams,
                        pr,
                        is_reml.then_some(opt_sc),
                        (!is_reml).then_some(opt_sc),
                    )
                }
                GamSmoothingMethod::Gcv | GamSmoothingMethod::Ubre if m_pen > 0 => {
                    // Performance-iteration outer GCV/UBRE over working Gaussian sufficient stats.
                    let mut lams = vec![1.0_f64; m_pen];
                    let mut warm_b: Option<Vec<f64>> = None;
                    let mut cur_rho: Option<Vec<f64>> = warm_rho.clone();
                    for _outer in 0..8 {
                        let pr = solve_pirls_general(
                            design.as_ref(),
                            y,
                            &w0,
                            &off_vec,
                            &penalty_blocks,
                            &lams,
                            family,
                            link,
                            warm_b.as_deref(),
                            spec.max_iter,
                            spec.tol,
                        )?;
                        warm_b = Some(pr.beta.clone());
                        let mut aug = Mat::zeros(n, p_tot + 1);
                        let mut sum_log_w = 0.0_f64;
                        for i in 0..n {
                            let ei = pr.eta[i];
                            let mi = pr.mu[i];
                            let dmu = link.dmu_deta(ei);
                            let var = family.variance(mi).max(1e-15);
                            let wi = (w0[i] * (dmu * dmu) / var).max(1e-12);
                            let sw = wi.sqrt();
                            let dmu_safe = if dmu.abs() < 1e-12 {
                                1e-12_f64.copysign(dmu)
                            } else {
                                dmu
                            };
                            let zi = (ei - off_vec[i]) + (y[i] - mi) / dmu_safe;
                            sum_log_w += wi.ln();
                            for j in 0..p_tot {
                                aug[(i, j)] = sw * design[(i, j)];
                            }
                            aug[(i, p_tot)] = sw * zi;
                        }
                        let mut r_aug = Mat::zeros(p_tot + 1, p_tot + 1);
                        let ws_bytes = so_linalg::triangular_qr_panel_workspace_bytes(n, p_tot + 1)
                            .map_err(map_error)?;
                        let mut ws = so_linalg::Workspace::with_capacity_bytes(ws_bytes)
                            .map_err(map_error)?;
                        so_linalg::update_triangular_qr_panel_in_place(
                            r_aug.as_mut(),
                            aug.as_ref(),
                            &mut ws,
                        )
                        .map_err(map_error)?;
                        let r_mat = r_aug
                            .as_ref()
                            .submatrix(0, 0, p_tot, p_tot)
                            .map_err(map_error)?
                            .to_owned_mat();
                        let f_vec: Vec<f64> = (0..p_tot).map(|i| r_aug[(i, p_tot)]).collect();
                        let rho_perp = r_aug[(p_tot, p_tot)];
                        let mut xtx = mat_mul(r_mat.as_ref().transpose(), r_mat.as_ref())?;
                        symmetrize(&mut xtx)?;
                        let xty = mat_vec_mul(r_mat.as_ref().transpose(), &f_vec)?;
                        let stats = GaussianSufficientStats {
                            n,
                            p: p_tot,
                            xtx,
                            xty,
                            f_vec,
                            r_mat,
                            rho_perp_sq: rho_perp * rho_perp,
                            sum_log_w0: sum_log_w,
                        };
                        let (next_rho, _) = optimize_gaussian_smoothing(
                            &stats,
                            &penalty_blocks,
                            u_plus.as_ref(),
                            m0,
                            m_pen,
                            spec.method,
                            cur_rho.as_deref(),
                        )?;
                        let max_dr = cur_rho.as_ref().map_or(f64::INFINITY, |prev| {
                            next_rho
                                .iter()
                                .zip(prev.iter())
                                .fold(0.0_f64, |a, (&x, &y)| a.max((x - y).abs()))
                        });
                        lams = next_rho.iter().map(|&r| r.exp()).collect();
                        cur_rho = Some(next_rho);
                        if max_dr <= 1e-3 {
                            break;
                        }
                    }
                    let pr = solve_pirls_general(
                        design.as_ref(),
                        y,
                        &w0,
                        &off_vec,
                        &penalty_blocks,
                        &lams,
                        family,
                        link,
                        warm_b.as_deref(),
                        spec.max_iter,
                        spec.tol,
                    )?;
                    (lams, pr, None, None)
                }
                _ => {
                    let pr = solve_pirls_general(
                        design.as_ref(),
                        y,
                        &w0,
                        &off_vec,
                        &penalty_blocks,
                        &[],
                        family,
                        link,
                        None,
                        spec.max_iter,
                        spec.tol,
                    )?;
                    (Vec::new(), pr, None, None)
                }
            };

            let h_inv = match CholeskySolver::factor_with_par(pirls.h_mat.as_ref(), Par::Seq) {
                Ok(c) => c.inverse()?,
                Err(_) => {
                    let eig = SymEigSolver::factor_with_par(pirls.h_mat.as_ref(), Par::Seq)?;
                    eig.psd_pinv_with_rank(1e-12)?.0
                }
            };
            (
                lams,
                pirls.beta,
                pirls.eta,
                pirls.mu,
                pirls.deviance,
                pirls.xtwx,
                h_inv,
                reml_sc,
                ml_sc,
                pirls.converged,
                pirls.iterations,
            )
        };

        // 4. Post-fit covariances, EDF/EDF1, Wood (2013) smooth tests, and unit influence.
        let smooth_labels: Vec<String> = smooth_blocks.iter().map(|b| b.label.clone()).collect();
        let smooth_widths: Vec<usize> = smooth_blocks.iter().map(|b| b.n_cols).collect();
        let mut smooth_r_factors = Vec::with_capacity(smooth_blocks.len());
        for s_mat in &smooth_design_mats {
            let g_s = gram_xtx(s_mat.as_ref())?;
            smooth_r_factors.push(r_factor_from_gram(g_s.as_ref())?);
        }
        let post = compute_post_fit_stats(
            n,
            y,
            &mu,
            &w0,
            &beta,
            xtwx.as_ref(),
            h_inv.as_ref(),
            family,
            &smooth_labels,
            &smooth_offsets,
            &smooth_widths,
            &smooth_r_factors,
        )?;

        let nf = n as f64;
        let denom = (nf - post.edf_total).max(1e-6);
        let gcv = deviance * ((nf / denom) / denom);
        let ubre = deviance / nf + 2.0 * post.edf_total / nf - 1.0;
        let intercept = if spec.include_intercept && !beta.is_empty() {
            beta[0]
        } else {
            0.0
        };
        let mut smooth_coefs = Vec::with_capacity(smooth_blocks.len());
        for (blk, &off) in smooth_blocks.iter().zip(smooth_offsets.iter()) {
            smooth_coefs.push(beta[off..off + blk.n_cols].to_vec());
        }
        let std_errors = std_errors_from_vcov(post.vcov_beta.as_ref());
        let residuals: Vec<f64> = y.iter().zip(mu.iter()).map(|(&yi, &mi)| yi - mi).collect();
        let unit_influence = compute_gam_unit_influence(
            design.as_ref(),
            y,
            &mu,
            &eta,
            &w0,
            family,
            link,
            h_inv.as_ref(),
        )
        .ok();

        Ok(GamFit {
            family,
            link,
            intercept,
            smooth_coefs,
            bases: Vec::new(),
            basis_col_means: Vec::new(),
            lambdas,
            edf_total: post.edf_total,
            edf_per_smooth: post.edf_per_smooth,
            fitted: mu,
            eta,
            deviance,
            gcv,
            converged,
            iterations,
            method: spec.method,
            scale: post.scale,
            reml_score,
            ml_score,
            ubre,
            n_obs: n,
            n_param,
            n_param_external: n_param_ext,
            has_intercept: spec.include_intercept,
            coefficients: beta,
            param_names,
            std_errors,
            vcov_beta: post.vcov_beta,
            vcov_freq: post.vcov_freq,
            smooth_blocks,
            smooth_offsets,
            edf1_per_smooth: post.edf1_per_smooth,
            smooth_tests: post.smooth_tests,
            residuals,
            alpha: spec.alpha,
            unit_influence,
        })
    }

    /// Evaluate exact outer REML/ML criterion and analytic gradient at `rho = ln(lambda)` for a
    /// general GAM specification (for numerical gradient verification and diagnostics).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or solver failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "diagnostic evaluation of outer GAM criterion"
    )]
    pub fn eval_outer_criterion_and_grad(
        x_param: Option<MatRef<'_, f64>>,
        x_smooth_mat: Option<MatRef<'_, f64>>,
        smooth_terms: &[SmoothTerm],
        y: &[f64],
        family: GlmFamily,
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        spec: &GamSpec,
        rho: &[f64],
    ) -> SoResult<(f64, Vec<f64>)> {
        let n = y.len();
        let link = spec.link.unwrap_or_else(|| family.default_link());
        let w0: Vec<f64> = weights.map_or_else(|| vec![1.0; n], ToOwned::to_owned);
        let off_vec: Vec<f64> = offset.map_or_else(|| vec![0.0; n], ToOwned::to_owned);
        let n_param_ext = x_param.map_or(0, |xp| xp.ncols());
        let n_param = n_param_ext + usize::from(spec.include_intercept);

        let mut smooth_design_mats = Vec::with_capacity(smooth_terms.len());
        let mut smooth_offsets = Vec::with_capacity(smooth_terms.len());
        let mut penalty_blocks = Vec::with_capacity(smooth_terms.len());
        let mut p_tot = n_param;
        let mut m_pen = 0usize;

        if let Some(xs_mat) = x_smooth_mat {
            for term in smooth_terms {
                let x_sub = gather_columns(xs_mat, &term.col_indices)?;
                let (x_s, blk) = fit_smooth_block(
                    &term.label,
                    &term.basis,
                    &term.col_indices,
                    x_sub.as_ref(),
                    term.scale_penalty,
                )?;
                let w = blk.n_cols;
                let pen_indices: Vec<usize> = (m_pen..m_pen + blk.penalties.len()).collect();
                m_pen += blk.penalties.len();
                let p_blk = PenaltyBlock::new(p_tot, w, pen_indices, blk.penalties)?;
                smooth_offsets.push(p_tot);
                p_tot += w;
                smooth_design_mats.push(x_s);
                penalty_blocks.push(p_blk);
            }
        }
        if rho.len() != m_pen {
            return Err(SoError::DimensionMismatch {
                context: "eval_outer_criterion_and_grad rho".to_owned(),
                expected: m_pen,
                actual: rho.len(),
            });
        }

        let mut design = Mat::zeros(n, p_tot);
        let mut col_cur = 0usize;
        if spec.include_intercept {
            for i in 0..n {
                design[(i, 0)] = 1.0;
            }
            col_cur = 1;
        }
        if let Some(xp) = x_param {
            for j in 0..n_param_ext {
                for i in 0..n {
                    design[(i, col_cur + j)] = xp[(i, j)];
                }
            }
        }
        for (s_mat, &off) in smooth_design_mats.iter().zip(smooth_offsets.iter()) {
            for j in 0..s_mat.ncols() {
                for i in 0..n {
                    design[(i, off + j)] = s_mat[(i, j)];
                }
            }
        }

        let (u_plus, m0) = assemble_u_plus(p_tot, &penalty_blocks);
        if family == GlmFamily::Gaussian && link == GlmLink::Identity {
            let mut aug = Mat::zeros(n, p_tot + 1);
            let mut sum_log_w0 = 0.0_f64;
            for i in 0..n {
                let sw = w0[i].sqrt();
                sum_log_w0 += w0[i].ln();
                for j in 0..p_tot {
                    aug[(i, j)] = sw * design[(i, j)];
                }
                aug[(i, p_tot)] = sw * (y[i] - off_vec[i]);
            }
            let mut r_aug = Mat::zeros(p_tot + 1, p_tot + 1);
            let ws_bytes =
                so_linalg::triangular_qr_panel_workspace_bytes(n, p_tot + 1).map_err(map_error)?;
            let mut ws = so_linalg::Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
            so_linalg::update_triangular_qr_panel_in_place(r_aug.as_mut(), aug.as_ref(), &mut ws)
                .map_err(map_error)?;
            let r_mat = r_aug
                .as_ref()
                .submatrix(0, 0, p_tot, p_tot)
                .map_err(map_error)?
                .to_owned_mat();
            let f_vec: Vec<f64> = (0..p_tot).map(|i| r_aug[(i, p_tot)]).collect();
            let rho_perp = r_aug[(p_tot, p_tot)];
            let mut xtx = mat_mul(r_mat.as_ref().transpose(), r_mat.as_ref())?;
            symmetrize(&mut xtx)?;
            let xty = mat_vec_mul(r_mat.as_ref().transpose(), &f_vec)?;
            let stats = GaussianSufficientStats {
                n,
                p: p_tot,
                xtx,
                xty,
                f_vec,
                r_mat,
                rho_perp_sq: rho_perp * rho_perp,
                sum_log_w0,
            };
            let ev = eval_gaussian_criterion(
                &stats,
                &penalty_blocks,
                u_plus.as_ref(),
                m0,
                rho,
                spec.method,
                true,
                false,
            )?;
            Ok((ev.score, ev.grad))
        } else {
            let is_reml = spec.method != GamSmoothingMethod::Ml;
            let (sc, g, _, _) = eval_nongauss_laplace_reml_ml(
                design.as_ref(),
                y,
                &w0,
                &off_vec,
                &penalty_blocks,
                u_plus.as_ref(),
                m0,
                rho,
                family,
                link,
                is_reml,
                None,
                spec.max_iter,
                true,
            )?;
            Ok((sc, g))
        }
    }
}
