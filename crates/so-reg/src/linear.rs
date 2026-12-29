//! Rank-revealing linear regression models: OLS, WLS, GLS, GLSAR (Prais–Winsten /
//! Cochrane–Orcutt), Restricted Least Squares, Rolling OLS, and Recursive Least Squares
//! (Brown–Durbin–Evans CUSUM).
//!
//! All estimators preserve full rank-revealing accuracy via [`so_linalg::ColPivQrSolver`] on
//! ill-conditioned or rank-deficient designs (achieving 10–12 digit parity on NIST StRD Longley,
//! Wampler, and Filip), while accelerating well-conditioned tall-skinny problems ($n \ge 4 p$)
//! through a strictly condition-guarded, diagonally equilibrated Cholesky fast path with
//! iterative refinement.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    CoefficientRow, ColumnView, ConfInt, FitDiagnostics, HypothesisTest, MissingPolicy, SoError,
    SoResult, SummaryTable, TableView, TabularFit, VcovKind, WeightKind, Weights,
    validate_finite_slice, validate_positive,
};
use so_dist::{ContinuousDist, FisherF, StudentT};
use so_formula::{Factor, Formula, FormulaEncoding};
use so_infer::{
    BootstrapEstimate, BootstrapJointEstimate, Estimate, HypothesisTarget, PredictScale,
    ResamplingPlan, ResamplingScheme, Rows, SingleIndexPredictor, collect_bootstrap_outcomes,
};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, Par, ProductWorkspace, SvdSolver, SymEigSolver,
    Workspace, accurate_mean_and_residuals, cholesky_packed_lower_in_place, col_ref_from_slice,
    col_to_vec, compensated_gemv_into, compensated_gemv_t_into, dd_add_with_err, dot,
    frobenius_norm, get_global_parallelism, givens_qr_merge_in_place,
    givens_qr_update_row_in_place, gram_xtx, inf_norm, l2_norm, map_error, mat_mul, mat_mul_t,
    mat_ref_col_major, mat_ref_row_major, mat_vec_mul, mat_vec_mul_into, mat_vec_update,
    mean_estimate_parts, pow2_exponent, scale_by_pow2_exp, scale_upper_col_pow2_in_place,
    solve_lower_in_place, solve_lower_tri_mat, syrk_plus_diag_into, trsv_packed_lower_in_place,
    trsv_packed_lower_t_in_place, two_sum, validate_finite_mat,
};
use so_special::norm_isf;

use crate::utils::{
    CoefTableInput, HALF_LN_2PI, build_summary_table, factor_equilibrated_qr_mat,
    has_constant_column, quad_form, resolve_col_names, serde_mat, serde_opt_mat,
    std_errors_from_vcov, symmetrize, t_inference, validate_xy, wald_linear_test,
};
use crate::vcov::{
    ClusterSpec, VcovRequest, compute_sandwich_vcov, equilibrate_full_weights,
    leverage_adjusted_scores,
};

/// Point predictions paired with $(1 - \alpha)$ mean confidence intervals and
/// new-observation prediction intervals, returned by [`LinearFit::predict_with_intervals`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearPrediction {
    /// Point predictions $\hat{y}_{\text{new}} = X_{\text{new}} \hat{\beta}$.
    pub mean: Vec<f64>,
    /// Standard errors of the conditional mean $\sqrt{x_i^\top \hat{V} x_i}$.
    pub se_mean: Vec<f64>,
    /// Lower $(1 - \alpha)$ confidence bounds for the conditional mean.
    pub ci_lower: Vec<f64>,
    /// Upper $(1 - \alpha)$ confidence bounds for the conditional mean.
    pub ci_upper: Vec<f64>,
    /// Standard errors for a new observation $\sqrt{\hat{\sigma}^2 + x_i^\top \hat{V} x_i}$.
    pub se_obs: Vec<f64>,
    /// Lower $(1 - \alpha)$ prediction bounds for a new observation.
    pub pi_lower: Vec<f64>,
    /// Upper $(1 - \alpha)$ prediction bounds for a new observation.
    pub pi_upper: Vec<f64>,
}

/// Fitted linear regression result returned by [`OlsModel`], [`WlsModel`], and [`GlsModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearFit {
    /// Estimated regression coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix $\widehat{\operatorname{Cov}}(\hat{\beta}) \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Active covariance estimator specification.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics $\hat{\beta}_j / \widehat{\operatorname{SE}}_j$.
    pub t_values: Vec<f64>,
    /// Two-sided $t$-test p-values with `df_resid` degrees of freedom.
    pub p_values: Vec<f64>,
    /// Confidence intervals at the configured significance level (default 95%).
    pub conf_int: Vec<ConfInt>,
    /// In-sample fitted values $\hat{y} = X \hat{\beta}$.
    pub fitted: Vec<f64>,
    /// In-sample residuals $e = y - \hat{y}$.
    pub residuals: Vec<f64>,
    /// Leverage diagonal $h_{ii}$ of the (weighted/whitened) projection hat matrix.
    pub hat_diag: Vec<f64>,
    /// Cook's distance influence measure $D_i$ for each observation.
    pub cooks_distance: Vec<f64>,
    /// Belsley–Kuh–Welsch DFFITS influence statistic for each observation.
    pub dffits: Vec<f64>,
    /// Externally studentized (deleted) residuals $t_i^*$.
    pub studentized_residuals: Vec<f64>,
    /// Variance Inflation Factors (VIF) per predictor (`1.0` for constant intercept column).
    pub vif: Vec<f64>,
    /// Residual sum of squares (weighted for WLS, whitened for GLS).
    pub rss: f64,
    /// Total sum of squares (centered if intercept present, uncentered otherwise).
    pub tss: f64,
    /// Explained sum of squares $\text{TSS} - \text{RSS}$.
    pub ess: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Overall model $F$-statistic.
    pub f_statistic: f64,
    /// Overall model $F$-test p-value.
    pub f_p_value: f64,
    /// Profile Gaussian log-likelihood (matching `statsmodels` convention).
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\text{AIC} = -2 \ell + 2 r$.
    pub aic: f64,
    /// Bayesian Information Criterion $\text{BIC} = -2 \ell + r \ln n$.
    pub bic: f64,
    /// Residual standard error $\hat{\sigma} = \sqrt{\text{RSS} / \text{df\_resid}}$.
    pub sigma: f64,
    /// Model degrees of freedom (`rank - 1` with intercept, `rank` without intercept).
    pub df_model: f64,
    /// Residual degrees of freedom `n_obs - rank`.
    pub df_resid: f64,
    /// Numerical rank of the design matrix detected by column-pivoted QR.
    pub rank: usize,
    /// Number of observations $n$ retained after missing-value omission.
    pub n_obs: usize,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Number of strictly positive active observations (`w_i > 0`).
    #[serde(default)]
    pub n_active: usize,
    /// Effective degrees-of-freedom sample size (`N_f` for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Whether interior rows were omitted by [`MissingPolicy::Omit`] (disallows 1D `HAC`).
    #[serde(default)]
    pub has_interior_omission: bool,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via `fit_formula`.
    pub encoding: Option<FormulaEncoding>,
    /// Bread matrix $(X^\top X)^+$ or $(X^\top W_{\text{eq}} X)^+$ retained for instant `with_vcov`.
    #[serde(with = "serde_mat")]
    xtx_pinv: Mat<f64>,
    /// Optional equilibrated observation weights retained for `with_vcov` and influence diagnostics.
    weights: Option<Vec<f64>>,
    /// Exact power-of-two weight scale factor applied for `Analytic`/`Sampling` equilibration (`1.0` otherwise).
    #[serde(default = "default_unit_scale")]
    weight_scale: f64,
    /// Residual sum of squares in equilibrated weight coordinates (matches `xtx_pinv` and `weights`).
    #[serde(default)]
    rss_eq: f64,
    /// Residual variance $\hat{\sigma}^2_{\text{eq}} = \text{rss\_eq} / \text{df\_resid}$ in equilibrated coordinates.
    #[serde(default)]
    sigma2_eq: f64,
    /// Precomputed whitened score matrix $X_w \odot e_w$ retained for GLS / GLSAR so
    /// `with_vcov` evaluates exact whitened sandwich covariances matching `statsmodels.GLS`.
    #[serde(default, with = "serde_opt_mat")]
    whitened_scores: Option<Mat<f64>>,
    /// Significance level for confidence intervals (default `0.05`).
    alpha: f64,
}

const fn default_unit_scale() -> f64 {
    1.0
}

impl LinearFit {
    /// Recompute covariance matrix, standard errors, $t$-values, $p$-values, and confidence
    /// intervals using an alternative robust/HAC/cluster covariance request without refitting.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` dimensions mismatch or covariance computation fails.
    pub fn with_vcov(&self, x: MatRef<'_, f64>, req: &VcovRequest<'_>) -> SoResult<Self> {
        let n = x.nrows();
        let p = x.ncols();
        if n != self.n_obs || p != self.coefficients.len() {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::with_vcov design matrix".to_owned(),
                expected: self.n_obs,
                actual: n,
            });
        }
        validate_finite_mat("x", x)?;

        let mut req_eff = req.clone();
        if req_eff.hat_diag.is_none() {
            req_eff.hat_diag = Some(&self.hat_diag);
        }
        let default_sigma2 = if self.sigma2_eq > 0.0 || self.rss_eq == 0.0 {
            self.sigma2_eq
        } else {
            self.sigma * self.sigma
        };
        if req_eff.sigma2.is_none() {
            req_eff.sigma2 = Some(default_sigma2);
        }
        if req_eff.df_resid <= 0.0 {
            req_eff.df_resid = self.df_resid;
        }
        if self.weight_kind != WeightKind::Uniform {
            req_eff.weight_kind = self.weight_kind;
            req_eff.weights = self.weights.as_deref();
        }
        req_eff.has_interior_omission = req_eff.has_interior_omission || self.has_interior_omission;

        let scores_storage;
        let scores_ref = if let Some(ws) = &self.whitened_scores {
            ws.as_ref()
        } else if self.weights.is_none()
            && self.weight_kind == WeightKind::Uniform
            && matches!(req.kind, VcovKind::HC2 | VcovKind::HC3 | VcovKind::HC4)
        {
            if self.residuals.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "LinearFit::with_vcov residuals".to_owned(),
                    expected: n,
                    actual: self.residuals.len(),
                });
            }
            scores_storage =
                leverage_adjusted_scores(n, p, &req_eff, |i, j| x[(i, j)] * self.residuals[i])?;
            // Already adjusted for leverage. HC0 contracts these scores as supplied.
            req_eff.kind = VcovKind::HC0;
            scores_storage.as_ref()
        } else {
            scores_storage = Mat::from_fn(n, p, |i, j| {
                let wi = self.weights.as_ref().map_or(1.0, |w| w[i]);
                wi * x[(i, j)] * self.residuals[i]
            });
            scores_storage.as_ref()
        };

        let vcov = compute_sandwich_vcov(self.xtx_pinv.as_ref(), scores_ref, &req_eff)?;
        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&self.coefficients, &std_errors, self.df_resid, self.alpha)?;

        let mut updated = self.clone();
        updated.vcov = vcov;
        updated.vcov_kind = req.kind;
        updated.std_errors = std_errors;
        updated.t_values = t_values;
        updated.p_values = p_values;
        updated.conf_int = conf_int;
        Ok(updated)
    }

    /// Predict responses $\hat{y}_{\text{new}} = X_{\text{new}} \hat{\beta}$ on a new design matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x_new` is invalid.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::predict columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        mat_vec_mul(x_new, &self.coefficients)
    }

    /// Predict responses along with $(1 - \alpha)$ mean confidence intervals and new-observation
    /// prediction intervals (matching `statsmodels` `get_prediction().summary_frame(alpha)` and
    /// R `predict.lm(..., interval = "confidence" | "prediction")`).
    ///
    /// Under [`WeightKind::Analytic`], defaults to the mean active training weight $\bar{w}_{\mathcal{A}}$
    /// so prediction intervals remain strictly invariant under positive weight rescaling $w \mapsto c w$.
    /// Use [`Self::predict_with_intervals_weighted`] to specify per-row `new_weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_new.ncols() != p`,
    /// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
    /// `alpha` is outside `(0, 1)`.
    pub fn predict_with_intervals(
        &self,
        x_new: MatRef<'_, f64>,
        alpha: f64,
    ) -> SoResult<LinearPrediction> {
        self.predict_with_intervals_weighted(x_new, alpha, None)
    }

    /// Predict responses with confidence and prediction intervals, optionally supplying
    /// strictly positive observation precision weights `new_weights` for analytic WLS fits.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InvalidInput`] if `x_new`, `alpha`, or `new_weights` are invalid.
    pub fn predict_with_intervals_weighted(
        &self,
        x_new: MatRef<'_, f64>,
        alpha: f64,
        new_weights: Option<&[f64]>,
    ) -> SoResult<LinearPrediction> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "LinearFit::predict_with_intervals columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "LinearFit::predict_with_intervals requires alpha in (0, 1), got {alpha}"
            )));
        }

        let m = x_new.nrows();
        if let Some(nw) = new_weights {
            if self.weight_kind != WeightKind::Analytic {
                return Err(SoError::InvalidInput(format!(
                    "LinearFit::predict_with_intervals_weighted: `new_weights` is only supported for WeightKind::Analytic fits (got {:?})",
                    self.weight_kind
                )));
            }
            if nw.len() != m {
                return Err(SoError::DimensionMismatch {
                    context: "LinearFit::predict_with_intervals new_weights".to_owned(),
                    expected: m,
                    actual: nw.len(),
                });
            }
            validate_finite_slice("new_weights", nw)?;
            for (i, &w) in nw.iter().enumerate() {
                if w <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "LinearFit::predict_with_intervals new_weights[{i}] must be strictly positive, got {w}"
                    )));
                }
            }
        }

        let mean = mat_vec_mul(x_new, &self.coefficients)?;
        let crit = if self.df_resid.is_finite() && self.df_resid > 0.0 {
            StudentT::new(self.df_resid)?.isf(0.5 * alpha)
        } else {
            norm_isf(0.5 * alpha)
        };

        let default_obs_var = if self.weight_kind == WeightKind::Analytic {
            if let Some(ref w_eq) = self.weights {
                let mut sum_w = 0.0_f64;
                let mut cnt = 0usize;
                for &wi in w_eq {
                    if wi > 0.0 {
                        sum_w += wi;
                        cnt += 1;
                    }
                }
                let mean_w_eq = if cnt > 0 { sum_w / (cnt as f64) } else { 1.0 };
                let s2_eq = if self.sigma2_eq > 0.0 || self.rss_eq == 0.0 {
                    self.sigma2_eq
                } else {
                    self.sigma * self.sigma / self.weight_scale
                };
                s2_eq / mean_w_eq
            } else {
                self.sigma * self.sigma
            }
        } else {
            self.sigma * self.sigma
        };

        let mut se_mean = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);
        let mut se_obs = Vec::with_capacity(m);
        let mut pi_lower = Vec::with_capacity(m);
        let mut pi_upper = Vec::with_capacity(m);
        let mut row = vec![0.0_f64; p];

        for (i, &mu_i) in mean.iter().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = x_new[(i, j)];
            }
            let var_m = quad_form(&row, self.vcov.as_ref())?.max(0.0);
            let obs_var = match new_weights {
                Some(nw) if self.weight_kind == WeightKind::Analytic => {
                    let s2_eq = if self.sigma2_eq > 0.0 || self.rss_eq == 0.0 {
                        self.sigma2_eq
                    } else {
                        self.sigma * self.sigma / self.weight_scale
                    };
                    s2_eq / (nw[i] / self.weight_scale)
                }
                Some(nw) => (self.sigma * self.sigma) / nw[i],
                None => default_obs_var,
            };
            let sm = var_m.sqrt();
            let so = (obs_var + var_m).max(0.0).sqrt();
            se_mean.push(sm);
            ci_lower.push(mu_i - crit * sm);
            ci_upper.push(mu_i + crit * sm);
            se_obs.push(so);
            pi_lower.push(mu_i - crit * so);
            pi_upper.push(mu_i + crit * so);
        }

        Ok(LinearPrediction {
            mean,
            se_mean,
            ci_lower,
            ci_upper,
            se_obs,
            pi_lower,
            pi_upper,
        })
    }

    /// Borrow the stored bread matrix $(X^\top X)^+$ (or $(X^\top W_{\text{eq}} X)^+$) for internal diagnostics.
    pub(crate) fn xtx_pinv(&self) -> MatRef<'_, f64> {
        self.xtx_pinv.as_ref()
    }

    /// Borrow optional equilibrated observation weights for internal influence diagnostics.
    pub(crate) fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// Return RSS in equilibrated weight coordinates matching `xtx_pinv` and `weights`.
    pub(crate) fn rss_equilibrated(&self) -> f64 {
        if self.rss_eq > 0.0 || self.rss == 0.0 {
            self.rss_eq
        } else {
            self.rss
        }
    }

    /// Return residual standard error in equilibrated weight coordinates matching `xtx_pinv` and `weights`.
    pub(crate) fn sigma_equilibrated(&self) -> f64 {
        if self.sigma2_eq > 0.0 || self.rss == 0.0 {
            self.sigma2_eq.sqrt()
        } else {
            self.sigma
        }
    }

    /// Return the exact power-of-two weight equilibration scale factor (`1.0` for `Uniform`/`Frequency`).
    pub(crate) fn weight_scale(&self) -> f64 {
        self.weight_scale
    }

    /// Return standardized [`FitDiagnostics`] including ADR-005 weight semantics and sample-size counts.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        let has_ll = self.weight_kind != WeightKind::Sampling && self.log_likelihood.is_finite();
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.df_model,
            df_resid: self.df_resid,
            log_likelihood: has_ll.then_some(self.log_likelihood),
            aic: (has_ll && self.aic.is_finite()).then_some(self.aic),
            bic: (has_ll && self.bic.is_finite()).then_some(self.bic),
            r_squared: Some(self.r_squared),
            adj_r_squared: Some(self.adj_r_squared),
            converged: true,
            iterations: 1,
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
            n_eff: Some(if self.n_eff > 0.0 {
                self.n_eff
            } else {
                self.n_obs as f64
            }),
        }
    }

    /// Predict responses on a new [`TableView`] using the stored [`FormulaEncoding`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if this model was not fit via a formula, or
    /// propagates encoding/prediction errors.
    pub fn predict_table(&self, table: &TableView<'_>) -> SoResult<Vec<f64>> {
        let enc = self.encoding.as_ref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "LinearFit::predict_table requires a model fit via `fit_formula`".to_owned(),
            )
        })?;
        let mut pred_enc = enc.clone();
        pred_enc.lhs = None;
        pred_enc.fe_specs.clear();
        pred_enc.iv_endog = None;
        pred_enc.iv_instruments = None;
        pred_enc.random_effects.clear();
        let dm = pred_enc.transform_with_policy(table, MissingPolicy::Raise)?;
        self.predict(dm.x.as_ref())
    }

    /// Perform a linear Wald $F$-test for $H_0: R \beta = q$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch or $R V R^\top$ is singular.
    pub fn wald_test(&self, r: MatRef<'_, f64>, q: &[f64]) -> SoResult<HypothesisTest> {
        wald_linear_test(
            &self.coefficients,
            self.vcov.as_ref(),
            r,
            q,
            Some(self.df_resid),
        )
    }

    /// Construct a formatted, serializable [`SummaryTable`] of estimation results.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Rank".to_owned(), format!("{}", self.rank)),
            ("Df Residuals".to_owned(), format!("{:.0}", self.df_resid)),
            ("R-squared".to_owned(), format!("{:.4}", self.r_squared)),
            (
                "Adj. R-squared".to_owned(),
                format!("{:.4}", self.adj_r_squared),
            ),
            ("F-statistic".to_owned(), format!("{:.4}", self.f_statistic)),
            (
                "Prob (F-stat)".to_owned(),
                format!("{:.4e}", self.f_p_value),
            ),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            (
                "Residual Std. Err.".to_owned(),
                format!("{:.4}", self.sigma),
            ),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let mut notes = vec![format!("Covariance estimator: {}", self.vcov_kind)];
        if self.rank < self.coefficients.len() {
            notes.push(format!(
                "Design matrix is rank-deficient (rank {} < {} columns); aliased coefficients set to 0.",
                self.rank,
                self.coefficients.len()
            ));
        }
        build_summary_table("Linear Regression Results", metadata, &coefs, notes)
    }
}

impl TabularFit for LinearFit {
    fn model_label(&self) -> String {
        if self.whitened_scores.is_some() {
            "GLS".to_owned()
        } else if self.weight_kind != WeightKind::Uniform {
            "WLS".to_owned()
        } else {
            "OLS".to_owned()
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
                statistic: self.t_values[j],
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
}

impl HypothesisTarget for LinearFit {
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
        (self.df_resid.is_finite() && self.df_resid > 0.0).then_some(self.df_resid)
    }

    fn is_full_rank(&self) -> bool {
        self.rank == self.coefficients.len()
    }
}

impl SingleIndexPredictor for LinearFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, _scale: PredictScale) -> SoResult<HyperDual> {
        Ok(eta)
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }
}

/// Precomputed per-column variance statistics shared between Pass 1 and `compute_vif`
/// for scale-invariant $O(p)$ VIF calculation without hardcoded absolute thresholds.
struct PrecomputedColVifStats {
    tss: Vec<f64>,
    is_const: Vec<bool>,
    col_max: Vec<f64>,
}

/// Scale-invariant constant-column check: column `j` is treated as constant iff every entry
/// equals row 0 or its centered sum-of-squares lies within floating-point rounding noise
/// $n \cdot (4 \varepsilon_{\text{mach}} \max_i |x_{ij}|)^2$.
#[inline]
fn is_effectively_constant_col(n: usize, tss_j: f64, is_const: bool, col_max: f64) -> bool {
    if is_const || tss_j <= 0.0 {
        return true;
    }
    let tol = 4.0 * f64::EPSILON * col_max;
    tss_j <= (n as f64) * (tol * tol)
}

/// Exact per-column QR fallback for rank-deficient / collinear design matrices so that
/// every column participating in a linear dependence receives `f64::INFINITY` while
/// orthogonal independent columns retain exact finite VIFs across arbitrary predictor scales.
fn compute_vif_collinear_qr(
    x: MatRef<'_, f64>,
    tss: &[f64],
    is_const: &[bool],
    col_max: &[f64],
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut vifs = Vec::with_capacity(p);
    for (target, ((&tss_t, &const_t), &max_t)) in tss
        .iter()
        .zip(is_const.iter())
        .zip(col_max.iter())
        .enumerate()
    {
        if is_effectively_constant_col(n, tss_t, const_t, max_t) {
            vifs.push(1.0);
            continue;
        }
        let x_other = Mat::from_fn(n, p - 1, |i, j| {
            let src = if j < target { j } else { j + 1 };
            x[(i, src)]
        });
        let y_t: Vec<f64> = (0..n).map(|i| x[(i, target)]).collect();
        let r2 =
            match factor_equilibrated_qr(x_other.as_ref(), n).and_then(|(qr, scales, is_zero)| {
                solve_equilibrated_qr_rhs(&qr, &scales, &is_zero, &y_t)
            }) {
                Ok(b_vec) => {
                    let fit_t = mat_vec_mul(x_other.as_ref(), &b_vec)?;
                    let rss_t: f64 = y_t
                        .iter()
                        .zip(fit_t.iter())
                        .map(|(&yi, &fi)| {
                            let d = yi - fi;
                            d * d
                        })
                        .sum();
                    (1.0 - rss_t / tss_t).clamp(0.0, 1.0)
                }
                Err(_) => 1.0,
            };
        let om_r2 = 1.0 - r2;
        if om_r2 <= 1e-15 {
            vifs.push(f64::INFINITY);
        } else {
            vifs.push(1.0 / om_r2);
        }
    }
    Ok(vifs)
}

/// Convert a raw `TSS_j / RSS_j` ratio into a sanitized VIF value matching `1 / (1 - R_j^2)`.
#[inline]
fn finalize_vif_ratio(ratio: f64) -> f64 {
    if !ratio.is_finite() || ratio >= 1e15 {
        f64::INFINITY
    } else {
        ratio.max(1.0)
    }
}

/// Layout-aware pass computing column means, centered sums of squares $S_{jj}$, exact
/// constant-column flags, and per-column max magnitudes without column-stride cache misses
/// on row-major design matrices.
fn compute_col_means_and_tss(x: MatRef<'_, f64>) -> (Vec<f64>, PrecomputedColVifStats) {
    let n = x.nrows();
    let p = x.ncols();
    let mut means = vec![0.0_f64; p];
    let mut tss = vec![0.0_f64; p];
    let mut is_const = vec![true; p];
    let mut col_max = vec![0.0_f64; p];
    if n == 0 || p == 0 {
        return (
            means,
            PrecomputedColVifStats {
                tss,
                is_const,
                col_max,
            },
        );
    }
    let nf = n as f64;
    if let Some((src, cs)) = x.try_strided_col_major() {
        for (j, (((mean_slot, tss_slot), const_slot), max_slot)) in means
            .iter_mut()
            .zip(tss.iter_mut())
            .zip(is_const.iter_mut())
            .zip(col_max.iter_mut())
            .enumerate()
        {
            let col = &src[j * cs..j * cs + n];
            let first = col[0];
            let mut all_eq = true;
            let (chunks, rem) = col.as_chunks::<4>();
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut m0, mut m1, mut m2, mut m3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for ch in chunks {
                if ch[0] != first || ch[1] != first || ch[2] != first || ch[3] != first {
                    all_eq = false;
                }
                s0 += ch[0];
                s1 += ch[1];
                s2 += ch[2];
                s3 += ch[3];
                let a0 = ch[0].abs();
                let a1 = ch[1].abs();
                let a2 = ch[2].abs();
                let a3 = ch[3].abs();
                if a0 > m0 {
                    m0 = a0;
                }
                if a1 > m1 {
                    m1 = a1;
                }
                if a2 > m2 {
                    m2 = a2;
                }
                if a3 > m3 {
                    m3 = a3;
                }
            }
            let mut s = (s0 + s1) + (s2 + s3);
            let mut cmax = m0.max(m1).max(m2.max(m3));
            for &v in rem {
                if v != first {
                    all_eq = false;
                }
                s += v;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            *const_slot = all_eq;
            *max_slot = cmax;
            if all_eq {
                *mean_slot = first;
                *tss_slot = 0.0;
                continue;
            }
            let m = s / nf;
            *mean_slot = m;
            let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for ch in chunks {
                let d0 = ch[0] - m;
                let d1 = ch[1] - m;
                let d2 = ch[2] - m;
                let d3 = ch[3] - m;
                q0 += d0 * d0;
                q1 += d1 * d1;
                q2 += d2 * d2;
                q3 += d3 * d3;
            }
            let mut ss = (q0 + q1) + (q2 + q3);
            for &v in rem {
                let d = v - m;
                ss += d * d;
            }
            *tss_slot = ss;
        }
    } else if let Some((src, rs)) = x.try_strided_row_major() {
        let first_row = &src[..p];
        for i in 0..n {
            let row = &src[i * rs..i * rs + p];
            for ((((sum_slot, max_slot), const_slot), &first), &v) in means
                .iter_mut()
                .zip(col_max.iter_mut())
                .zip(is_const.iter_mut())
                .zip(first_row.iter())
                .zip(row.iter())
            {
                *sum_slot += v;
                let av = v.abs();
                if av > *max_slot {
                    *max_slot = av;
                }
                if v != first {
                    *const_slot = false;
                }
            }
        }
        for ((slot, &c), &first) in means.iter_mut().zip(is_const.iter()).zip(first_row.iter()) {
            *slot = if c { first } else { *slot / nf };
        }
        for i in 0..n {
            let row = &src[i * rs..i * rs + p];
            for (((tss_slot, &m), &c), &v) in tss
                .iter_mut()
                .zip(means.iter())
                .zip(is_const.iter())
                .zip(row.iter())
            {
                if !c {
                    let d = v - m;
                    *tss_slot += d * d;
                }
            }
        }
    } else {
        for (j, (((mean_slot, tss_slot), const_slot), max_slot)) in means
            .iter_mut()
            .zip(tss.iter_mut())
            .zip(is_const.iter_mut())
            .zip(col_max.iter_mut())
            .enumerate()
        {
            let first = x[(0, j)];
            let mut all_eq = true;
            let mut s = 0.0_f64;
            let mut cmax = 0.0_f64;
            for i in 0..n {
                let v = x[(i, j)];
                if v != first {
                    all_eq = false;
                }
                s += v;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            *const_slot = all_eq;
            *max_slot = cmax;
            if all_eq {
                *mean_slot = first;
                *tss_slot = 0.0;
                continue;
            }
            let m = s / nf;
            *mean_slot = m;
            let mut ss = 0.0_f64;
            for i in 0..n {
                let d = x[(i, j)] - m;
                ss += d * d;
            }
            *tss_slot = ss;
        }
    }
    (
        means,
        PrecomputedColVifStats {
            tss,
            is_const,
            col_max,
        },
    )
}

/// Compute Variance Inflation Factors (VIF) for every column of `x`.
///
/// - **Fast $O(p)$ / $O(n p)$ path (full-rank OLS):** When `xtx_inv_full_rank` is supplied
///   ($(X^\top X)^{-1}$ already obtained from $R^{-1} R^{-\top}$ or equilibrated Cholesky),
///   the exact Schur-complement identity gives
///   $\operatorname{RSS}(x_j \sim X_{-j}) = 1 / (X^\top X)^{-1}_{jj}$,
///   so $\operatorname{VIF}_j = S_{jj} \cdot (X^\top X)^{-1}_{jj}$ for every non-constant column
///   with zero extra matrix factorizations (and $O(p)$ time when `precomputed_stats` is supplied).
/// - **Fast $O(n p^2 + p^3)$ Gram/Correlation path (WLS/GLS/GLSAR):** Computes a single
///   scale-invariant Gram matrix (`gram_xtx`) plus one $p \times p$ Cholesky inverse.
/// - **Collinear fallback:** Falls back to exact per-column equilibrated QR when the
///   predictor matrix is rank-deficient.
fn compute_vif(
    x: MatRef<'_, f64>,
    xtx_inv_full_rank: Option<MatRef<'_, f64>>,
    has_intercept: bool,
    precomputed_stats: Option<&PrecomputedColVifStats>,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if p <= 1 {
        return Ok(vec![1.0; p]);
    }

    // Path 0: O(p) reuse of precomputed centered column sums-of-squares + (X^T X)^{-1}.
    if let (Some(xtx_inv), Some(stats)) = (xtx_inv_full_rank, precomputed_stats)
        && stats.tss.len() == p
        && stats.is_const.len() == p
        && stats.col_max.len() == p
    {
        let mut vifs = Vec::with_capacity(p);
        for (j, ((&tss_j, &const_j), &max_j)) in stats
            .tss
            .iter()
            .zip(stats.is_const.iter())
            .zip(stats.col_max.iter())
            .enumerate()
        {
            if is_effectively_constant_col(n, tss_j, const_j, max_j) {
                vifs.push(1.0);
            } else {
                vifs.push(finalize_vif_ratio(tss_j * xtx_inv[(j, j)]));
            }
        }
        return Ok(vifs);
    }

    let (means, stats) = compute_col_means_and_tss(x);
    let tss = &stats.tss;
    let is_const = &stats.is_const;
    let col_max = &stats.col_max;

    // Path 1: O(n p) exact Schur-complement reuse of QR-derived (X^T X)^{-1}.
    if let Some(xtx_inv) = xtx_inv_full_rank {
        let mut vifs = Vec::with_capacity(p);
        for (j, ((&tss_j, &const_j), &max_j)) in tss
            .iter()
            .zip(is_const.iter())
            .zip(col_max.iter())
            .enumerate()
        {
            if is_effectively_constant_col(n, tss_j, const_j, max_j) {
                vifs.push(1.0);
            } else {
                vifs.push(finalize_vif_ratio(tss_j * xtx_inv[(j, j)]));
            }
        }
        return Ok(vifs);
    }

    // Path 2: O(n p^2 + p^3) single scale-invariant Gram matrix + Cholesky inverse.
    if has_intercept {
        let nonconst: Vec<usize> = (0..p)
            .filter(|&j| !is_effectively_constant_col(n, tss[j], is_const[j], col_max[j]))
            .collect();
        let q = nonconst.len();
        if q <= 1 {
            return Ok(vec![1.0; p]);
        }
        let inv_sds: Vec<f64> = nonconst.iter().map(|&j| 1.0 / tss[j].sqrt()).collect();
        let z_std = Mat::from_fn(n, q, |i, c| {
            let j = nonconst[c];
            (x[(i, j)] - means[j]) * inv_sds[c]
        });
        let r_xx = gram_xtx(z_std.as_ref())?;
        if let Ok(chol) = CholeskySolver::factor(r_xx.as_ref()) {
            let r_inv = chol.inverse()?;
            let mut vifs = vec![1.0; p];
            for (c, &j) in nonconst.iter().enumerate() {
                vifs[j] = finalize_vif_ratio(r_inv[(c, c)]);
            }
            return Ok(vifs);
        }
    } else {
        let mut col_norms = vec![0.0_f64; p];
        let mut all_nonzero = true;
        for (j, slot) in col_norms.iter_mut().enumerate() {
            let norm = frobenius_norm(x.col(j).map_err(so_linalg::map_error)?)?;
            if norm == 0.0 {
                all_nonzero = false;
                break;
            }
            *slot = norm;
        }
        if all_nonzero {
            let x_norm = Mat::from_fn(n, p, |i, j| x[(i, j)] / col_norms[j]);
            let g_norm = gram_xtx(x_norm.as_ref())?;
            if let Ok(chol) = CholeskySolver::factor(g_norm.as_ref()) {
                let g_inv = chol.inverse()?;
                let mut vifs = Vec::with_capacity(p);
                for (j, (((&tss_j, &const_j), &max_j), &norm_j)) in tss
                    .iter()
                    .zip(is_const.iter())
                    .zip(col_max.iter())
                    .zip(col_norms.iter())
                    .enumerate()
                {
                    if is_effectively_constant_col(n, tss_j, const_j, max_j) {
                        vifs.push(1.0);
                    } else {
                        let s_over_norm = tss_j.sqrt() / norm_j;
                        let ratio = (s_over_norm * s_over_norm) * g_inv[(j, j)];
                        vifs.push(finalize_vif_ratio(ratio));
                    }
                }
                return Ok(vifs);
            }
        }
    }

    // Path 3: Rank-deficient / collinear fallback.
    compute_vif_collinear_qr(x, tss, is_const, col_max)
}

/// Compute weighted Variance Inflation Factors (VIF) strictly over active rows (`w[i] > 0`).
///
/// - Zero-weight dead rows (`w[i] == 0`) are excluded identically.
/// - Under `Frequency`, matches expanded unweighted VIF to machine precision.
/// - Under `Analytic`/`Sampling`, invariant under $w \mapsto c w$ for any $c > 0$.
fn compute_vif_weighted(
    x: MatRef<'_, f64>,
    w_eq: &[f64],
    xtx_inv_full_rank: Option<MatRef<'_, f64>>,
    has_intercept: bool,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if p <= 1 {
        return Ok(vec![1.0; p]);
    }
    let active: Vec<usize> = (0..n).filter(|&i| w_eq[i] > 0.0).collect();
    let n_act = active.len();
    if n_act == 0 {
        return Ok(vec![1.0; p]);
    }
    let w_sum: f64 = active.iter().map(|&i| w_eq[i]).sum();
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Ok(vec![1.0; p]);
    }

    let mut means = vec![0.0_f64; p];
    let mut tss = vec![0.0_f64; p];
    let mut is_const = vec![true; p];
    let mut col_max = vec![0.0_f64; p];
    let mut w_norms = vec![0.0_f64; p];
    let first_idx = active[0];
    for j in 0..p {
        let first = x[(first_idx, j)];
        let mut all_eq = true;
        let mut s_wx = 0.0_f64;
        let mut s_wx2 = 0.0_f64;
        let mut cmax = 0.0_f64;
        for &i in &active {
            let v = x[(i, j)];
            let wi = w_eq[i];
            if v != first {
                all_eq = false;
            }
            s_wx += wi * v;
            s_wx2 += wi * v * v;
            let av = v.abs();
            if av > cmax {
                cmax = av;
            }
        }
        is_const[j] = all_eq;
        col_max[j] = cmax;
        w_norms[j] = s_wx2.sqrt();
        if all_eq {
            means[j] = first;
            tss[j] = 0.0;
        } else {
            let m = s_wx / w_sum;
            means[j] = m;
            let mut ss = 0.0_f64;
            for &i in &active {
                let d = x[(i, j)] - m;
                ss += w_eq[i] * d * d;
            }
            tss[j] = ss;
        }
    }

    let is_const_w = |j: usize| -> bool {
        if is_const[j] || tss[j] <= 0.0 {
            return true;
        }
        let scale = w_sum * col_max[j] * col_max[j];
        tss[j] <= 1e-24 * scale.max(1e-300)
    };

    // Path 1: O(p) exact weighted Schur-complement reuse when full-rank with intercept.
    if has_intercept && let Some(xtx_inv) = xtx_inv_full_rank {
        let mut vifs = Vec::with_capacity(p);
        for j in 0..p {
            if is_const_w(j) {
                vifs.push(1.0);
            } else {
                vifs.push(finalize_vif_ratio(tss[j] * xtx_inv[(j, j)]));
            }
        }
        return Ok(vifs);
    }

    // Path 2: Single weighted Gram matrix + Cholesky inverse on active rows.
    if has_intercept {
        let nonconst: Vec<usize> = (0..p).filter(|&j| !is_const_w(j)).collect();
        let q = nonconst.len();
        if q <= 1 {
            return Ok(vec![1.0; p]);
        }
        let inv_sds: Vec<f64> = nonconst.iter().map(|&j| 1.0 / tss[j].sqrt()).collect();
        let z_std = Mat::from_fn(n_act, q, |r, c| {
            let i = active[r];
            let j = nonconst[c];
            w_eq[i].sqrt() * (x[(i, j)] - means[j]) * inv_sds[c]
        });
        let r_xx = gram_xtx(z_std.as_ref())?;
        if let Ok(chol) = CholeskySolver::factor(r_xx.as_ref()) {
            let r_inv = chol.inverse()?;
            let mut vifs = vec![1.0; p];
            for (c, &j) in nonconst.iter().enumerate() {
                vifs[j] = finalize_vif_ratio(r_inv[(c, c)]);
            }
            return Ok(vifs);
        }
    } else if w_norms.iter().all(|&nm| nm > 0.0) {
        let x_norm = Mat::from_fn(n_act, p, |r, j| {
            let i = active[r];
            w_eq[i].sqrt() * x[(i, j)] / w_norms[j]
        });
        let g_norm = gram_xtx(x_norm.as_ref())?;
        if let Ok(chol) = CholeskySolver::factor(g_norm.as_ref()) {
            let g_inv = chol.inverse()?;
            let mut vifs = Vec::with_capacity(p);
            for j in 0..p {
                if is_const_w(j) {
                    vifs.push(1.0);
                } else {
                    let s_over_norm = tss[j].sqrt() / w_norms[j];
                    let ratio = (s_over_norm * s_over_norm) * g_inv[(j, j)];
                    vifs.push(finalize_vif_ratio(ratio));
                }
            }
            return Ok(vifs);
        }
    }

    // Path 3: Rank-deficient / collinear active-row weighted QR fallback.
    let x_act_w = Mat::from_fn(n_act, p, |r, j| {
        let i = active[r];
        w_eq[i].sqrt() * x[(i, j)]
    });
    let mut vifs = Vec::with_capacity(p);
    for j in 0..p {
        if is_const_w(j) {
            vifs.push(1.0);
            continue;
        }
        let x_other = Mat::from_fn(n_act, p - 1, |r, c| {
            let col = if c < j { c } else { c + 1 };
            x_act_w[(r, col)]
        });
        let target: Vec<f64> = (0..n_act).map(|r| x_act_w[(r, j)]).collect();
        let (qr, scales, is_zero) = factor_equilibrated_qr(x_other.as_ref(), n_act)?;
        let coef = solve_equilibrated_qr_rhs(&qr, &scales, &is_zero, &target)?;
        let fitted = mat_vec_mul(x_other.as_ref(), &coef)?;
        let rss_j: f64 = target
            .iter()
            .zip(fitted.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        if rss_j <= 1e-24 * tss[j].max(1e-300) {
            vifs.push(f64::INFINITY);
        } else {
            vifs.push(finalize_vif_ratio(tss[j] / rss_j));
        }
    }
    Ok(vifs)
}

/// Cache-friendly tile height for tiled leverage `Z = X * M` GEMM (`256 x p` stays L2-resident
/// and aligns cleanly with LinearSpan's micro-kernels).
const OLS_DIAG_TILE_ROWS: usize = 256;

/// Minimum `n * p * p` work volume to dispatch Rayon row-chunk parallelism across chunks.
const OLS_PAR_MIN_WORK: usize = 2_000_000;

/// Minimum row count to enable Rayon row-chunk parallelism.
const OLS_PAR_MIN_ROWS: usize = 2_048;

/// Minimum row count to parallelize $O(n)$ influence diagnostics.
const OLS_INFLUENCE_PAR_MIN_ROWS: usize = 16_384;

#[inline]
fn ols_chunk_rows(n: usize, p: usize) -> usize {
    // Keep each chunk's x_chunk <= ~256 KiB (L2-resident) and <= 1024 rows so LinearSpan's
    // single-pass checked GEMV fast path stays active, aligned to 64 rows for tile cleanliness.
    let target_bytes = 262_144_usize;
    let row_bytes = p.saturating_mul(8).max(8);
    let raw = (target_bytes / row_bytes).clamp(256, 1024);
    let aligned = (raw / 64) * 64;
    let floor = aligned.max(256);
    floor.min(n.max(1))
}

#[inline]
fn ols_use_par(n: usize, p: usize, chunk_rows: usize) -> bool {
    n >= OLS_PAR_MIN_ROWS
        && n > chunk_rows
        && n.saturating_mul(p).saturating_mul(p) >= OLS_PAR_MIN_WORK
        && get_global_parallelism() != Par::Seq
        && rayon::current_num_threads() > 1
}

#[inline]
fn trsm_panel_rows(p: usize, max_rows: usize) -> usize {
    let base = if (8..=128).contains(&p) { 256 } else { 64 };
    base.min(max_rows.max(1))
}

/// 4-way unrolled sum of squares without `f64::mul_add` so portable builds auto-vectorize cleanly.
#[inline]
fn sum_sq_slice(xs: &[f64]) -> f64 {
    let (chunks, rem) = xs.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for ch in chunks {
        s0 += ch[0] * ch[0];
        s1 += ch[1] * ch[1];
        s2 += ch[2] * ch[2];
        s3 += ch[3] * ch[3];
    }
    let mut tail = 0.0_f64;
    for &v in rem {
        tail += v * v;
    }
    ((s0 + s1) + (s2 + s3)) + tail
}

/// Accumulate `acc[i] += col[i] * col[i]` in 4-way unrolled unit-stride chunks without `f64::mul_add`.
#[inline]
fn add_col_sq(acc: &mut [f64], col: &[f64]) {
    let (aq, arem) = acc.as_chunks_mut::<4>();
    let (cq, crem) = col.as_chunks::<4>();
    for (a, c) in aq.iter_mut().zip(cq.iter()) {
        a[0] += c[0] * c[0];
        a[1] += c[1] * c[1];
        a[2] += c[2] * c[2];
        a[3] += c[3] * c[3];
    }
    for (a, &c) in arem.iter_mut().zip(crem.iter()) {
        *a += c * c;
    }
}

/// Pre-packed lower-triangular leverage factor $M^\top = \tilde{L}^{-1} S$ (or its upper-triangular
/// transpose $M = S \tilde{L}^{-\top}$) for zero-copy BLAS-3 tiled leverage evaluation
/// $h_i = \|M^\top x_i\|_2^2$ on well-conditioned designs ($\kappa_2(\tilde{L}) \le 10$).
///
/// Exploits triangular sparsity via two-band splitting for $p \ge 48$ ($\frac{3}{4} N p^2$ FMAs)
/// and preserves native layout access for both C-order (row-major) and F-order (column-major) inputs.
enum OlsLeverageFactor {
    RowMajorSingle {
        m_pad: Mat<f64>,
    },
    RowMajorTwoBand {
        p_mid: usize,
        m_top: Mat<f64>,
        m_bot: Mat<f64>,
    },
    ColMajorSingle {
        m_upper: Mat<f64>,
    },
    ColMajorTwoBand {
        p_mid: usize,
        m_left: Mat<f64>,
        m_right: Mat<f64>,
    },
}

impl OlsLeverageFactor {
    fn from_lower_m_t(m_t: MatRef<'_, f64>, use_row_major_kernel: bool) -> Self {
        let p = m_t.nrows();
        if use_row_major_kernel {
            if p >= 48 {
                let p_mid = ((p / 2) / 8) * 8;
                let bot_active = p - p_mid;
                let p_bot_pad = bot_active.div_ceil(8) * 8;
                let mut m_top = Mat::<f64>::zeros(p_mid, p_mid);
                for k in 0..p_mid {
                    for i in k..p_mid {
                        m_top[(i, k)] = m_t[(i, k)];
                    }
                }
                let mut m_bot = Mat::<f64>::zeros(p_bot_pad, p);
                for i in p_mid..p {
                    for k in 0..=i {
                        m_bot[(i - p_mid, k)] = m_t[(i, k)];
                    }
                }
                Self::RowMajorTwoBand {
                    p_mid,
                    m_top,
                    m_bot,
                }
            } else {
                let p_pad = p.div_ceil(8) * 8;
                let mut m_pad = Mat::<f64>::zeros(p_pad, p);
                for k in 0..p {
                    for i in k..p {
                        m_pad[(i, k)] = m_t[(i, k)];
                    }
                }
                Self::RowMajorSingle { m_pad }
            }
        } else if p >= 48 {
            let p_mid = ((p / 2) / 6) * 6;
            let right_cols = p - p_mid;
            let mut m_left = Mat::<f64>::zeros(p_mid, p_mid);
            for j in 0..p_mid {
                for k in 0..=j {
                    m_left[(k, j)] = m_t[(j, k)];
                }
            }
            let mut m_right = Mat::<f64>::zeros(p, right_cols);
            for j in p_mid..p {
                for k in 0..=j {
                    m_right[(k, j - p_mid)] = m_t[(j, k)];
                }
            }
            Self::ColMajorTwoBand {
                p_mid,
                m_left,
                m_right,
            }
        } else {
            let mut m_upper = Mat::<f64>::zeros(p, p);
            for j in 0..p {
                for k in 0..=j {
                    m_upper[(k, j)] = m_t[(j, k)];
                }
            }
            Self::ColMajorSingle { m_upper }
        }
    }
}

struct OlsLeverageScratch {
    prod_ws: ProductWorkspace,
    z_a: Mat<f64>,
    z_b: Mat<f64>,
}

impl OlsLeverageScratch {
    fn new(factor: &OlsLeverageFactor, tile_rows: usize) -> Self {
        match factor {
            OlsLeverageFactor::RowMajorSingle { m_pad } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(m_pad.nrows(), tile_rows),
                z_b: Mat::<f64>::zeros(0, 0),
            },
            OlsLeverageFactor::RowMajorTwoBand { m_top, m_bot, .. } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(m_top.nrows(), tile_rows),
                z_b: Mat::<f64>::zeros(m_bot.nrows(), tile_rows),
            },
            OlsLeverageFactor::ColMajorSingle { m_upper } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(tile_rows, m_upper.ncols()),
                z_b: Mat::<f64>::zeros(0, 0),
            },
            OlsLeverageFactor::ColMajorTwoBand { p_mid, m_right, .. } => Self {
                prod_ws: ProductWorkspace::default(),
                z_a: Mat::<f64>::zeros(tile_rows, (*p_mid).max(m_right.ncols())),
                z_b: Mat::<f64>::zeros(0, 0),
            },
        }
    }
}

fn eval_leverage_tile(
    factor: &OlsLeverageFactor,
    a_tile: MatRef<'_, f64>,
    hat_tile: &mut [f64],
    scratch: &mut OlsLeverageScratch,
) -> bool {
    let kb = a_tile.nrows();
    if kb == 0 {
        return true;
    }
    match factor {
        OlsLeverageFactor::RowMajorSingle { m_pad } => {
            let at_tile = a_tile.transpose();
            let Ok(z_mut) = scratch.z_a.as_mut().subcols_mut(0, kb) else {
                return false;
            };
            if scratch
                .prod_ws
                .mul_into(0.0, z_mut, 1.0, m_pad.as_ref(), at_tile)
                .is_err()
            {
                return false;
            }
            let Ok(z_ref) = scratch.z_a.as_ref().subcols(0, kb) else {
                return false;
            };
            let Some((z_data, z_ld)) = z_ref.try_strided_col_major() else {
                return false;
            };
            let m_rows = m_pad.nrows();
            for (r, slot) in hat_tile.iter_mut().enumerate() {
                let h = sum_sq_slice(&z_data[r * z_ld..r * z_ld + m_rows]);
                if !h.is_finite() {
                    return false;
                }
                *slot = h;
            }
        }
        OlsLeverageFactor::RowMajorTwoBand {
            p_mid,
            m_top,
            m_bot,
        } => {
            let at_tile = a_tile.transpose();
            let Ok(at_top) = at_tile.subrows(0, *p_mid) else {
                return false;
            };
            let Ok(z_top_mut) = scratch.z_a.as_mut().subcols_mut(0, kb) else {
                return false;
            };
            if scratch
                .prod_ws
                .mul_into(0.0, z_top_mut, 1.0, m_top.as_ref(), at_top)
                .is_err()
            {
                return false;
            }
            let Ok(z_bot_mut) = scratch.z_b.as_mut().subcols_mut(0, kb) else {
                return false;
            };
            if scratch
                .prod_ws
                .mul_into(0.0, z_bot_mut, 1.0, m_bot.as_ref(), at_tile)
                .is_err()
            {
                return false;
            }
            let Ok(z_top_ref) = scratch.z_a.as_ref().subcols(0, kb) else {
                return false;
            };
            let Ok(z_bot_ref) = scratch.z_b.as_ref().subcols(0, kb) else {
                return false;
            };
            let (Some((zt_data, zt_ld)), Some((zb_data, zb_ld))) = (
                z_top_ref.try_strided_col_major(),
                z_bot_ref.try_strided_col_major(),
            ) else {
                return false;
            };
            let top_rows = m_top.nrows();
            let bot_rows = m_bot.nrows();
            for (r, slot) in hat_tile.iter_mut().enumerate() {
                let h = sum_sq_slice(&zt_data[r * zt_ld..r * zt_ld + top_rows])
                    + sum_sq_slice(&zb_data[r * zb_ld..r * zb_ld + bot_rows]);
                if !h.is_finite() {
                    return false;
                }
                *slot = h;
            }
        }
        OlsLeverageFactor::ColMajorSingle { m_upper } => {
            let p = m_upper.ncols();
            let Ok(z_mut) = scratch.z_a.as_mut().submatrix_mut(0, 0, kb, p) else {
                return false;
            };
            if scratch
                .prod_ws
                .mul_into(0.0, z_mut, 1.0, a_tile, m_upper.as_ref())
                .is_err()
            {
                return false;
            }
            let Ok(z_ref) = scratch.z_a.as_ref().submatrix(0, 0, kb, p) else {
                return false;
            };
            let Some((z_data, z_ld)) = z_ref.try_strided_col_major() else {
                return false;
            };
            hat_tile.fill(0.0);
            for j in 0..p {
                add_col_sq(hat_tile, &z_data[j * z_ld..j * z_ld + kb]);
            }
            if !hat_tile.iter().all(|v| v.is_finite()) {
                return false;
            }
        }
        OlsLeverageFactor::ColMajorTwoBand {
            p_mid,
            m_left,
            m_right,
        } => {
            let right_cols = m_right.ncols();
            hat_tile.fill(0.0);

            let Ok(a_left) = a_tile.subcols(0, *p_mid) else {
                return false;
            };
            let Ok(z_left_mut) = scratch.z_a.as_mut().submatrix_mut(0, 0, kb, *p_mid) else {
                return false;
            };
            if scratch
                .prod_ws
                .mul_into(0.0, z_left_mut, 1.0, a_left, m_left.as_ref())
                .is_err()
            {
                return false;
            }
            let Ok(z_left_ref) = scratch.z_a.as_ref().submatrix(0, 0, kb, *p_mid) else {
                return false;
            };
            let Some((zl_data, zl_ld)) = z_left_ref.try_strided_col_major() else {
                return false;
            };
            for j in 0..*p_mid {
                add_col_sq(hat_tile, &zl_data[j * zl_ld..j * zl_ld + kb]);
            }

            let Ok(z_right_mut) = scratch.z_a.as_mut().submatrix_mut(0, 0, kb, right_cols) else {
                return false;
            };
            if scratch
                .prod_ws
                .mul_into(0.0, z_right_mut, 1.0, a_tile, m_right.as_ref())
                .is_err()
            {
                return false;
            }
            let Ok(z_right_ref) = scratch.z_a.as_ref().submatrix(0, 0, kb, right_cols) else {
                return false;
            };
            let Some((zr_data, zr_ld)) = z_right_ref.try_strided_col_major() else {
                return false;
            };
            for j in 0..right_cols {
                add_col_sq(hat_tile, &zr_data[j * zr_ld..j * zr_ld + kb]);
            }
            if !hat_tile.iter().all(|v| v.is_finite()) {
                return false;
            }
        }
    }
    true
}

struct TrsmHatScratch {
    panel_buf: Vec<f64>,
    ws: Workspace,
}

impl TrsmHatScratch {
    fn new(panel_rows: usize, p: usize) -> Self {
        Self {
            panel_buf: vec![0.0_f64; panel_rows * p],
            ws: Workspace::new(),
        }
    }
}

struct FusedOlsPass2 {
    hat_diag: Vec<f64>,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
    rss: f64,
}

/// Finalize `residuals = y_solve - fitted_shifted`, restore `fitted += shift`, and accumulate
/// chunk RSS in 4-way unrolled scalar/vector arithmetic without `f64::mul_add`.
fn finalize_chunk_residuals(
    fit_chunk: &mut [f64],
    res_chunk: &mut [f64],
    y_chunk: &[f64],
    shift: f64,
) -> Option<f64> {
    let mut rss0 = 0.0_f64;
    let mut rss1 = 0.0_f64;
    let mut rss2 = 0.0_f64;
    let mut rss3 = 0.0_f64;
    let (fq, frem) = fit_chunk.as_chunks_mut::<4>();
    let (rq, rrem) = res_chunk.as_chunks_mut::<4>();
    let (yq, yrem) = y_chunk.as_chunks::<4>();
    if shift == 0.0 {
        for ((f, r), y) in fq.iter_mut().zip(rq.iter_mut()).zip(yq.iter()) {
            let e0 = y[0] - f[0];
            let e1 = y[1] - f[1];
            let e2 = y[2] - f[2];
            let e3 = y[3] - f[3];
            r[0] = e0;
            r[1] = e1;
            r[2] = e2;
            r[3] = e3;
            rss0 += e0 * e0;
            rss1 += e1 * e1;
            rss2 += e2 * e2;
            rss3 += e3 * e3;
        }
        for ((f, r), &y) in frem.iter_mut().zip(rrem.iter_mut()).zip(yrem.iter()) {
            let e = y - *f;
            *r = e;
            rss0 += e * e;
        }
    } else {
        for ((f, r), y) in fq.iter_mut().zip(rq.iter_mut()).zip(yq.iter()) {
            let e0 = y[0] - f[0];
            let e1 = y[1] - f[1];
            let e2 = y[2] - f[2];
            let e3 = y[3] - f[3];
            f[0] += shift;
            f[1] += shift;
            f[2] += shift;
            f[3] += shift;
            r[0] = e0;
            r[1] = e1;
            r[2] = e2;
            r[3] = e3;
            rss0 += e0 * e0;
            rss1 += e1 * e1;
            rss2 += e2 * e2;
            rss3 += e3 * e3;
        }
        for ((f, r), &y) in frem.iter_mut().zip(rrem.iter_mut()).zip(yrem.iter()) {
            let e = y - *f;
            *f += shift;
            *r = e;
            rss0 += e * e;
        }
        if !fit_chunk.iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    let rss_chunk = (rss0 + rss1) + (rss2 + rss3);
    rss_chunk.is_finite().then_some(rss_chunk)
}

/// Condition-guarded, diagonally equilibrated Cholesky factor of a symmetric positive
/// definite Gram matrix $G = S^{-1} \tilde{L} \tilde{L}^\top S^{-1}$ where
/// $S = \operatorname{diag}(G_{jj}^{-1/2})$.
///
/// Guarantees $\kappa_2(\tilde{A}) < 10^3$ whenever constructed, preventing normal-equation
/// precision loss on ill-conditioned or rank-deficient designs (falling back to
/// [`ColPivQrSolver`] whenever any guard triggers).
pub(crate) struct EquilibratedChol {
    chol: CholeskySolver,
    inv_scale: Vec<f64>,
    g_eq_inv: Mat<f64>,
    g_eq_inv_inf_norm: f64,
    cond_sq_bound: f64,
}

impl EquilibratedChol {
    /// Attempt equilibrated Cholesky factorization of symmetric Gram matrix `gram` ($p \times p$).
    ///
    /// Returns `None` if `gram` is not strictly SPD, has extreme/non-positive diagonal entries,
    /// fails the equilibrated Cholesky diagonal-ratio guard ($\min_j \tilde{L}_{jj} / \max_j \tilde{L}_{jj} \le 10^{-3}$),
    /// or fails the operator-norm condition bound $\|\tilde{G}\|_\infty \|\tilde{G}^{-1}\|_\infty \ge 10^6$.
    pub(crate) fn try_factor(gram: MatRef<'_, f64>) -> Option<Self> {
        let p = gram.nrows();
        if p < 2 || gram.ncols() != p {
            return None;
        }

        let mut inv_scale = Vec::with_capacity(p);
        for j in 0..p {
            let diag = gram[(j, j)];
            if !diag.is_finite() || diag <= 1e-280 || diag >= 1e280 {
                return None;
            }
            let inv_s = 1.0 / diag.sqrt();
            if !inv_s.is_finite() {
                return None;
            }
            inv_scale.push(inv_s);
        }

        let mut g_eq = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            g_eq[(i, i)] = 1.0;
            let si = inv_scale[i];
            for j in (i + 1)..p {
                let val = gram[(i, j)].midpoint(gram[(j, i)]) * si * inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                g_eq[(i, j)] = val;
                g_eq[(j, i)] = val;
            }
        }

        let mut g_eq_inf_norm = 0.0_f64;
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                row_sum += g_eq[(i, j)].abs();
            }
            g_eq_inf_norm = g_eq_inf_norm.max(row_sum);
        }

        let chol = CholeskySolver::factor(g_eq.as_ref()).ok()?;
        let l_eq = chol.lower_factor();
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        for j in 0..p {
            let d = l_eq[(j, j)];
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            min_diag = min_diag.min(d);
            max_diag = max_diag.max(d);
        }
        if max_diag <= 0.0 || min_diag / max_diag <= 1e-3 {
            return None;
        }

        let g_eq_inv = chol.inverse().ok()?;
        let mut g_eq_inv_inf_norm = 0.0_f64;
        for i in 0..p {
            let mut row_sum = 0.0_f64;
            for j in 0..p {
                let v = g_eq_inv[(i, j)];
                if !v.is_finite() {
                    return None;
                }
                row_sum += v.abs();
            }
            g_eq_inv_inf_norm = g_eq_inv_inf_norm.max(row_sum);
        }

        // Exact spectral bound: kappa_2(A_eq)^2 = kappa_2(G_eq) <= ||G_eq||_inf * ||G_eq^{-1}||_inf.
        // Requiring < 1e6 guarantees kappa_2(A_eq) < 1e3 (>= 12-13 digits precision before refinement).
        let cond_sq_bound = g_eq_inf_norm * g_eq_inv_inf_norm;
        if !cond_sq_bound.is_finite() || cond_sq_bound >= 1e6 {
            return None;
        }

        Some(Self {
            chol,
            inv_scale,
            g_eq_inv,
            g_eq_inv_inf_norm,
            cond_sq_bound,
        })
    }

    /// Solve $G x = b$ via the equilibrated Cholesky factor.
    pub(crate) fn solve(&self, rhs: &[f64]) -> Option<Vec<f64>> {
        let p = self.inv_scale.len();
        if rhs.len() != p {
            return None;
        }
        let mut rhs_eq = Vec::with_capacity(p);
        for (&r_j, &s_j) in rhs.iter().zip(self.inv_scale.iter()) {
            let v = r_j * s_j;
            if !v.is_finite() {
                return None;
            }
            rhs_eq.push(v);
        }
        let sol_eq = self.chol.solve(col_ref_from_slice(&rhs_eq)).ok()?;
        let mut sol = Vec::with_capacity(p);
        for (j, &s_j) in self.inv_scale.iter().enumerate() {
            let v = sol_eq[j] * s_j;
            if !v.is_finite() {
                return None;
            }
            sol.push(v);
        }
        Some(sol)
    }

    /// Reconstruct the symmetric inverse $G^{-1} = S \tilde{G}^{-1} S$.
    pub(crate) fn inverse(&self) -> Option<Mat<f64>> {
        let p = self.inv_scale.len();
        let mut inv = Mat::<f64>::zeros(p, p);
        for i in 0..p {
            let si = self.inv_scale[i];
            let diag = self.g_eq_inv[(i, i)] * si * si;
            if !diag.is_finite() {
                return None;
            }
            inv[(i, i)] = diag;
            for j in (i + 1)..p {
                let val =
                    0.5 * (self.g_eq_inv[(i, j)] + self.g_eq_inv[(j, i)]) * si * self.inv_scale[j];
                if !val.is_finite() {
                    return None;
                }
                inv[(i, j)] = val;
                inv[(j, i)] = val;
            }
        }
        Some(inv)
    }

    /// Build a zero-copy BLAS-3 leverage factor $M^\top = \tilde{L}^{-1} S$ when $\kappa_2(\tilde{L}) \le 10$
    /// and all scaling and factor entries lie safely inside LinearSpan's ordinary fast range.
    fn try_leverage_factor(&self, use_row_major_kernel: bool) -> Option<OlsLeverageFactor> {
        const GEMM_COND_SQ_MAX: f64 = 100.0;
        const ORDINARY_MIN: f64 = 1e-40;
        const ORDINARY_MAX: f64 = 1e40;
        const FACTOR_MIN: f64 = 1e-60;
        const FACTOR_MAX: f64 = 1e60;

        if self.cond_sq_bound > GEMM_COND_SQ_MAX {
            return None;
        }
        if self
            .inv_scale
            .iter()
            .any(|&s| !s.is_finite() || s < ORDINARY_MIN || s > ORDINARY_MAX)
        {
            return None;
        }
        let p = self.inv_scale.len();
        let mut s_diag = Mat::<f64>::zeros(p, p);
        for (j, &sj) in self.inv_scale.iter().enumerate() {
            s_diag[(j, j)] = sj;
        }
        let m_t = self.chol.solve_lower_mat(s_diag.as_ref()).ok()?;
        for i in 0..p {
            for k in 0..=i {
                let v = m_t[(i, k)];
                if !v.is_finite() {
                    return None;
                }
                let av = v.abs();
                if av > FACTOR_MAX || (av > 0.0 && av < FACTOR_MIN) {
                    return None;
                }
            }
        }
        Some(OlsLeverageFactor::from_lower_m_t(
            m_t.as_ref(),
            use_row_major_kernel,
        ))
    }

    /// Direct equilibrated triangular solve for $h_i = \|\tilde{L}^{-1}(S a_i)\|_2^2$ on a single
    /// row chunk using native-layout tile loading (zero column-stride cache misses on C-order).
    fn eval_hat_diag_trsm_chunk(
        &self,
        a_chunk: MatRef<'_, f64>,
        hat_chunk: &mut [f64],
        scratch: &mut TrsmHatScratch,
    ) -> bool {
        let len = a_chunk.nrows();
        let p = self.inv_scale.len();
        if len == 0 {
            return true;
        }
        if (8..=128).contains(&p) {
            const TRSM_PANEL_ROWS: usize = 256;
            let l = self.chol.lower_factor();
            let rm = a_chunk.try_strided_row_major();
            let cm = a_chunk.try_strided_col_major();
            let mut r0 = 0usize;
            while r0 < len {
                let kb = (len - r0).min(TRSM_PANEL_ROWS);
                let panel = &mut scratch.panel_buf[..kb * p];
                if let Some((src, rs)) = rm {
                    for r in 0..kb {
                        let src_row = &src[(r0 + r) * rs..(r0 + r) * rs + p];
                        let dst_col = &mut panel[r * p..(r + 1) * p];
                        for ((dst, &av), &sj) in dst_col
                            .iter_mut()
                            .zip(src_row.iter())
                            .zip(self.inv_scale.iter())
                        {
                            *dst = av * sj;
                        }
                    }
                } else if let Some((src, cs)) = cm {
                    let mut j = 0usize;
                    while j + 4 <= p {
                        let s0 = self.inv_scale[j];
                        let s1 = self.inv_scale[j + 1];
                        let s2 = self.inv_scale[j + 2];
                        let s3 = self.inv_scale[j + 3];
                        let c0 = &src[j * cs + r0..j * cs + r0 + kb];
                        let c1 = &src[(j + 1) * cs + r0..(j + 1) * cs + r0 + kb];
                        let c2 = &src[(j + 2) * cs + r0..(j + 2) * cs + r0 + kb];
                        let c3 = &src[(j + 3) * cs + r0..(j + 3) * cs + r0 + kb];
                        for r in 0..kb {
                            let base = r * p + j;
                            panel[base] = c0[r] * s0;
                            panel[base + 1] = c1[r] * s1;
                            panel[base + 2] = c2[r] * s2;
                            panel[base + 3] = c3[r] * s3;
                        }
                        j += 4;
                    }
                    while j < p {
                        let sj = self.inv_scale[j];
                        let cj = &src[j * cs + r0..j * cs + r0 + kb];
                        for r in 0..kb {
                            panel[r * p + j] = cj[r] * sj;
                        }
                        j += 1;
                    }
                } else {
                    for r in 0..kb {
                        let dst_col = &mut panel[r * p..(r + 1) * p];
                        for (j, (dst, &sj)) in
                            dst_col.iter_mut().zip(self.inv_scale.iter()).enumerate()
                        {
                            *dst = a_chunk[(r0 + r, j)] * sj;
                        }
                    }
                }
                if !panel.iter().all(|v| v.is_finite()) {
                    return false;
                }
                if kb == 1 {
                    if solve_lower_in_place(l, panel).is_err() {
                        return false;
                    }
                    let h = sum_sq_slice(panel);
                    if !h.is_finite() {
                        return false;
                    }
                    hat_chunk[r0] = h;
                } else {
                    let Ok(panel_ref) = mat_ref_col_major(panel, p, kb) else {
                        return false;
                    };
                    let Ok(solved) = solve_lower_tri_mat(l, panel_ref) else {
                        return false;
                    };
                    let Some((z_data, z_ld)) = solved.as_ref().try_strided_col_major() else {
                        return false;
                    };
                    for (r, slot) in hat_chunk[r0..r0 + kb].iter_mut().enumerate() {
                        let h = sum_sq_slice(&z_data[r * z_ld..r * z_ld + p]);
                        if !h.is_finite() {
                            return false;
                        }
                        *slot = h;
                    }
                }
                r0 += kb;
            }
            return true;
        }

        const QUAD_PANEL_ROWS: usize = 64;
        let rm = a_chunk.try_strided_row_major();
        let cm = a_chunk.try_strided_col_major();
        let mut r0 = 0usize;
        while r0 < len {
            let kb = (len - r0).min(QUAD_PANEL_ROWS);
            let panel = &mut scratch.panel_buf[..kb * p];
            let panel_view = if let Some((src, rs)) = rm {
                for r in 0..kb {
                    let src_row = &src[(r0 + r) * rs..(r0 + r) * rs + p];
                    let dst_row = &mut panel[r * p..(r + 1) * p];
                    for ((dst, &av), &sj) in dst_row
                        .iter_mut()
                        .zip(src_row.iter())
                        .zip(self.inv_scale.iter())
                    {
                        *dst = av * sj;
                    }
                }
                let Ok(v) = mat_ref_row_major(panel, kb, p) else {
                    return false;
                };
                v
            } else if let Some((src, cs)) = cm {
                for (j, &sj) in self.inv_scale.iter().enumerate() {
                    let src_col = &src[j * cs + r0..j * cs + r0 + kb];
                    let dst_col = &mut panel[j * kb..(j + 1) * kb];
                    for (dst, &av) in dst_col.iter_mut().zip(src_col.iter()) {
                        *dst = av * sj;
                    }
                }
                let Ok(v) = mat_ref_col_major(panel, kb, p) else {
                    return false;
                };
                v
            } else {
                for r in 0..kb {
                    let dst_row = &mut panel[r * p..(r + 1) * p];
                    for (j, (dst, &sj)) in dst_row.iter_mut().zip(self.inv_scale.iter()).enumerate()
                    {
                        *dst = a_chunk[(r0 + r, j)] * sj;
                    }
                }
                let Ok(v) = mat_ref_row_major(panel, kb, p) else {
                    return false;
                };
                v
            };
            if self
                .chol
                .row_quad_form_inv_into(panel_view, &mut hat_chunk[r0..r0 + kb], &mut scratch.ws)
                .is_err()
            {
                return false;
            }
            r0 += kb;
        }
        true
    }

    /// Compute the leverage diagonal $h_i = a_i^\top G^{-1} a_i = \|\tilde{L}^{-1}(S a_i)\|_2^2$
    /// in deterministic layout-aware row chunks (parallelized with Rayon on large designs),
    /// returning `None` if scaling or triangular solves fail so callers fall back to QR.
    pub(crate) fn hat_diag(&self, a: MatRef<'_, f64>) -> Option<Vec<f64>> {
        let n = a.nrows();
        let p = self.inv_scale.len();
        if a.ncols() != p {
            return None;
        }
        let mut hat_diag = vec![0.0_f64; n];
        if n == 0 || p == 0 {
            return Some(hat_diag);
        }

        let chunk_rows = ols_chunk_rows(n, p);
        let use_par = ols_use_par(n, p, chunk_rows);
        let use_row_major_kernel = a.is_row_major() && !a.is_col_major();

        if let Some(factor) = self.try_leverage_factor(use_row_major_kernel) {
            let tile_rows = OLS_DIAG_TILE_ROWS.min(chunk_rows);
            let eval_chunk = |c_idx: usize,
                              hat_chunk: &mut [f64],
                              scratch: &mut OlsLeverageScratch|
             -> bool {
                let start = c_idx * chunk_rows;
                let len = hat_chunk.len();
                let Ok(a_chunk) = a.subrows(start, len) else {
                    return false;
                };
                let mut t0 = 0usize;
                while t0 < len {
                    let kb = (len - t0).min(tile_rows);
                    let Ok(a_tile) = a_chunk.subrows(t0, kb) else {
                        return false;
                    };
                    if !eval_leverage_tile(&factor, a_tile, &mut hat_chunk[t0..t0 + kb], scratch) {
                        return false;
                    }
                    t0 += kb;
                }
                true
            };

            let ok = if use_par {
                hat_diag
                    .par_chunks_mut(chunk_rows)
                    .enumerate()
                    .map_init(
                        || OlsLeverageScratch::new(&factor, tile_rows),
                        |scratch, (c_idx, hat_chunk)| eval_chunk(c_idx, hat_chunk, scratch),
                    )
                    .reduce(|| true, |lhs, rhs| lhs && rhs)
            } else {
                let mut scratch = OlsLeverageScratch::new(&factor, tile_rows);
                let mut all_ok = true;
                for (c_idx, hat_chunk) in hat_diag.chunks_mut(chunk_rows).enumerate() {
                    if !eval_chunk(c_idx, hat_chunk, &mut scratch) {
                        all_ok = false;
                        break;
                    }
                }
                all_ok
            };
            return ok.then_some(hat_diag);
        }

        let panel_rows = trsm_panel_rows(p, chunk_rows);
        let ok = if use_par {
            hat_diag
                .par_chunks_mut(chunk_rows)
                .enumerate()
                .map_init(
                    || TrsmHatScratch::new(panel_rows, p),
                    |scratch, (c_idx, hat_chunk)| {
                        let start = c_idx * chunk_rows;
                        let Ok(a_chunk) = a.subrows(start, hat_chunk.len()) else {
                            return false;
                        };
                        self.eval_hat_diag_trsm_chunk(a_chunk, hat_chunk, scratch)
                    },
                )
                .reduce(|| true, |lhs, rhs| lhs && rhs)
        } else {
            let mut scratch = TrsmHatScratch::new(panel_rows, p);
            let mut all_ok = true;
            for (c_idx, hat_chunk) in hat_diag.chunks_mut(chunk_rows).enumerate() {
                let start = c_idx * chunk_rows;
                let Ok(a_chunk) = a.subrows(start, hat_chunk.len()) else {
                    all_ok = false;
                    break;
                };
                if !self.eval_hat_diag_trsm_chunk(a_chunk, hat_chunk, &mut scratch) {
                    all_ok = false;
                    break;
                }
            }
            all_ok
        };
        ok.then_some(hat_diag)
    }

    /// Fused Pass 2 for unweighted OLS: computes `hat_diag`, `fitted`, `residuals`, and
    /// compensated `rss` in a single L2-resident deterministic parallel pass over `a`.
    fn hat_diag_and_fitted_residuals(
        &self,
        a: MatRef<'_, f64>,
        y_solve: &[f64],
        beta: &[f64],
        shift: f64,
    ) -> Option<FusedOlsPass2> {
        let n = a.nrows();
        let p = self.inv_scale.len();
        if a.ncols() != p || y_solve.len() != n || beta.len() != p {
            return None;
        }
        let mut hat_diag = vec![0.0_f64; n];
        let mut fitted = vec![0.0_f64; n];
        let mut residuals = vec![0.0_f64; n];
        if n == 0 || p == 0 {
            return Some(FusedOlsPass2 {
                hat_diag,
                fitted,
                residuals,
                rss: 0.0,
            });
        }

        let chunk_rows = ols_chunk_rows(n, p);
        let use_par = ols_use_par(n, p, chunk_rows);
        let use_row_major_kernel = a.is_row_major() && !a.is_col_major();

        let chunk_rss: Option<Vec<f64>> = if let Some(factor) =
            self.try_leverage_factor(use_row_major_kernel)
        {
            let tile_rows = OLS_DIAG_TILE_ROWS.min(chunk_rows);
            let eval_chunk = |c_idx: usize,
                              hat_chunk: &mut [f64],
                              fit_chunk: &mut [f64],
                              res_chunk: &mut [f64],
                              y_chunk: &[f64],
                              scratch: &mut OlsLeverageScratch|
             -> Option<f64> {
                let start = c_idx * chunk_rows;
                let len = hat_chunk.len();
                let a_chunk = a.subrows(start, len).ok()?;
                mat_vec_mul_into(a_chunk, beta, fit_chunk).ok()?;
                let mut t0 = 0usize;
                while t0 < len {
                    let kb = (len - t0).min(tile_rows);
                    let a_tile = a_chunk.subrows(t0, kb).ok()?;
                    if !eval_leverage_tile(&factor, a_tile, &mut hat_chunk[t0..t0 + kb], scratch) {
                        return None;
                    }
                    t0 += kb;
                }
                finalize_chunk_residuals(fit_chunk, res_chunk, y_chunk, shift)
            };

            if use_par {
                hat_diag
                    .par_chunks_mut(chunk_rows)
                    .zip(fitted.par_chunks_mut(chunk_rows))
                    .zip(residuals.par_chunks_mut(chunk_rows))
                    .zip(y_solve.par_chunks(chunk_rows))
                    .enumerate()
                    .map_init(
                        || OlsLeverageScratch::new(&factor, tile_rows),
                        |scratch, (c_idx, (((hat_c, fit_c), res_c), y_c))| {
                            eval_chunk(c_idx, hat_c, fit_c, res_c, y_c, scratch)
                        },
                    )
                    .collect::<Option<Vec<f64>>>()
            } else {
                let mut scratch = OlsLeverageScratch::new(&factor, tile_rows);
                hat_diag
                    .chunks_mut(chunk_rows)
                    .zip(fitted.chunks_mut(chunk_rows))
                    .zip(residuals.chunks_mut(chunk_rows))
                    .zip(y_solve.chunks(chunk_rows))
                    .enumerate()
                    .map(|(c_idx, (((hat_c, fit_c), res_c), y_c))| {
                        eval_chunk(c_idx, hat_c, fit_c, res_c, y_c, &mut scratch)
                    })
                    .collect::<Option<Vec<f64>>>()
            }
        } else {
            let panel_rows = trsm_panel_rows(p, chunk_rows);
            let eval_chunk = |c_idx: usize,
                              hat_chunk: &mut [f64],
                              fit_chunk: &mut [f64],
                              res_chunk: &mut [f64],
                              y_chunk: &[f64],
                              scratch: &mut TrsmHatScratch|
             -> Option<f64> {
                let start = c_idx * chunk_rows;
                let len = hat_chunk.len();
                let a_chunk = a.subrows(start, len).ok()?;
                mat_vec_mul_into(a_chunk, beta, fit_chunk).ok()?;
                if !self.eval_hat_diag_trsm_chunk(a_chunk, hat_chunk, scratch) {
                    return None;
                }
                finalize_chunk_residuals(fit_chunk, res_chunk, y_chunk, shift)
            };

            if use_par {
                hat_diag
                    .par_chunks_mut(chunk_rows)
                    .zip(fitted.par_chunks_mut(chunk_rows))
                    .zip(residuals.par_chunks_mut(chunk_rows))
                    .zip(y_solve.par_chunks(chunk_rows))
                    .enumerate()
                    .map_init(
                        || TrsmHatScratch::new(panel_rows, p),
                        |scratch, (c_idx, (((hat_c, fit_c), res_c), y_c))| {
                            eval_chunk(c_idx, hat_c, fit_c, res_c, y_c, scratch)
                        },
                    )
                    .collect::<Option<Vec<f64>>>()
            } else {
                let mut scratch = TrsmHatScratch::new(panel_rows, p);
                hat_diag
                    .chunks_mut(chunk_rows)
                    .zip(fitted.chunks_mut(chunk_rows))
                    .zip(residuals.chunks_mut(chunk_rows))
                    .zip(y_solve.chunks(chunk_rows))
                    .enumerate()
                    .map(|(c_idx, (((hat_c, fit_c), res_c), y_c))| {
                        eval_chunk(c_idx, hat_c, fit_c, res_c, y_c, &mut scratch)
                    })
                    .collect::<Option<Vec<f64>>>()
            }
        };

        let rss_parts = chunk_rss?;
        let mut rss_hi = 0.0_f64;
        let mut rss_lo = 0.0_f64;
        for rss_c in rss_parts {
            let (s, e) = two_sum(rss_hi, rss_c);
            rss_hi = s;
            rss_lo += e;
        }
        let rss = rss_hi + rss_lo;
        if !rss.is_finite() {
            return None;
        }
        Some(FusedOlsPass2 {
            hat_diag,
            fitted,
            residuals,
            rss,
        })
    }
}

struct OlsChunkColStats {
    len: usize,
    col_mean: Vec<f64>,
    col_m2: Vec<f64>,
    col_first: Vec<f64>,
    col_const: Vec<bool>,
    m2_overflow: bool,
}

enum OlsChunkGramData {
    Zero,
    Computed { gram: Mat<f64>, xty: Vec<f64> },
    OverflowOrInvalid,
}

struct OlsPass1Chunk {
    col_max: Vec<f64>,
    non_finite_x: bool,
    stats: Option<OlsChunkColStats>,
    data: OlsChunkGramData,
}

struct OlsPass1Result {
    gram_and_xty: Option<(Mat<f64>, Vec<f64>)>,
    col_vif_stats: Option<PrecomputedColVifStats>,
    has_intercept: bool,
}

fn scan_ols_x_chunk_bounds(x_chunk: MatRef<'_, f64>, col_max: &mut [f64]) -> (f64, bool) {
    let len = x_chunk.nrows();
    let p = x_chunk.ncols();
    col_max.fill(0.0);
    let mut x_max = 0.0_f64;
    let mut non_finite_x = false;

    if let Some((src, cs)) = x_chunk.try_strided_col_major() {
        for (j, max_slot) in col_max.iter_mut().enumerate() {
            let col = &src[j * cs..j * cs + len];
            let mut s0 = 0.0_f64;
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut s3 = 0.0_f64;
            let mut m0 = 0.0_f64;
            let mut m1 = 0.0_f64;
            let mut m2 = 0.0_f64;
            let mut m3 = 0.0_f64;
            let (chunks, rem) = col.as_chunks::<4>();
            for ch in chunks {
                s0 += ch[0];
                s1 += ch[1];
                s2 += ch[2];
                s3 += ch[3];
                let a0 = ch[0].abs();
                let a1 = ch[1].abs();
                let a2 = ch[2].abs();
                let a3 = ch[3].abs();
                if a0 > m0 {
                    m0 = a0;
                }
                if a1 > m1 {
                    m1 = a1;
                }
                if a2 > m2 {
                    m2 = a2;
                }
                if a3 > m3 {
                    m3 = a3;
                }
            }
            let mut csum = (s0 + s1) + (s2 + s3);
            let mut cmax = m0.max(m1).max(m2.max(m3));
            for &v in rem {
                csum += v;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            if !csum.is_finite() || !cmax.is_finite() {
                non_finite_x = true;
            }
            *max_slot = cmax;
            if cmax > x_max {
                x_max = cmax;
            }
        }
    } else if let Some((src, rs)) = x_chunk.try_strided_row_major() {
        let mut col_sum = vec![0.0_f64; p];
        for r in 0..len {
            let row = &src[r * rs..r * rs + p];
            for ((sum_slot, max_slot), &v) in
                col_sum.iter_mut().zip(col_max.iter_mut()).zip(row.iter())
            {
                *sum_slot += v;
                let av = v.abs();
                if av > *max_slot {
                    *max_slot = av;
                }
            }
        }
        for (&s, &m) in col_sum.iter().zip(col_max.iter()) {
            if !s.is_finite() || !m.is_finite() {
                non_finite_x = true;
            }
            if m > x_max {
                x_max = m;
            }
        }
    } else {
        for (j, max_slot) in col_max.iter_mut().enumerate() {
            let mut csum = 0.0_f64;
            let mut cmax = 0.0_f64;
            for i in 0..len {
                let v = x_chunk[(i, j)];
                csum += v;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            if !csum.is_finite() || !cmax.is_finite() {
                non_finite_x = true;
            }
            *max_slot = cmax;
            if cmax > x_max {
                x_max = cmax;
            }
        }
    }

    (x_max, non_finite_x)
}

/// Single-pass native-layout chunk scan computing per-column `col_max`, exact constant flags,
/// finiteness detection, and anchored-at-row-0 Chan `(mean, M2)` with automatic 2-pass exact
/// replay whenever a row-0 outlier threatens cancellation.
fn scan_ols_x_chunk_stats(
    x_chunk: MatRef<'_, f64>,
    col_max: &mut [f64],
) -> (f64, bool, OlsChunkColStats) {
    let len = x_chunk.nrows();
    let p = x_chunk.ncols();
    let len_f = len as f64;
    col_max.fill(0.0);
    let mut col_mean = vec![0.0_f64; p];
    let mut col_m2 = vec![0.0_f64; p];
    let mut col_first = vec![0.0_f64; p];
    let mut col_const = vec![true; p];
    let mut x_max = 0.0_f64;
    let mut non_finite_x = false;
    let mut m2_overflow = false;

    if let Some((src, cs)) = x_chunk.try_strided_col_major() {
        for j in 0..p {
            let col = &src[j * cs..j * cs + len];
            let first = col[0];
            col_first[j] = first;
            if !first.is_finite() {
                non_finite_x = true;
                col_const[j] = false;
                continue;
            }
            let mut d0_sum = 0.0_f64;
            let mut d1_sum = 0.0_f64;
            let mut d2_sum = 0.0_f64;
            let mut d3_sum = 0.0_f64;
            let mut q0_sum = 0.0_f64;
            let mut q1_sum = 0.0_f64;
            let mut q2_sum = 0.0_f64;
            let mut q3_sum = 0.0_f64;
            let mut m0 = 0.0_f64;
            let mut m1 = 0.0_f64;
            let mut m2 = 0.0_f64;
            let mut m3 = 0.0_f64;
            let mut is_const = true;
            let (chunks, rem) = col.as_chunks::<4>();
            for ch in chunks {
                let v0 = ch[0];
                let v1 = ch[1];
                let v2 = ch[2];
                let v3 = ch[3];
                if v0 != first || v1 != first || v2 != first || v3 != first {
                    is_const = false;
                }
                let d0 = v0 - first;
                let d1 = v1 - first;
                let d2 = v2 - first;
                let d3 = v3 - first;
                d0_sum += d0;
                d1_sum += d1;
                d2_sum += d2;
                d3_sum += d3;
                q0_sum += d0 * d0;
                q1_sum += d1 * d1;
                q2_sum += d2 * d2;
                q3_sum += d3 * d3;
                let a0 = v0.abs();
                let a1 = v1.abs();
                let a2 = v2.abs();
                let a3 = v3.abs();
                if a0 > m0 {
                    m0 = a0;
                }
                if a1 > m1 {
                    m1 = a1;
                }
                if a2 > m2 {
                    m2 = a2;
                }
                if a3 > m3 {
                    m3 = a3;
                }
            }
            let mut s1 = (d0_sum + d1_sum) + (d2_sum + d3_sum);
            let mut s2 = (q0_sum + q1_sum) + (q2_sum + q3_sum);
            let mut cmax = m0.max(m1).max(m2.max(m3));
            for &v in rem {
                if v != first {
                    is_const = false;
                }
                let d = v - first;
                s1 += d;
                s2 += d * d;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            col_const[j] = is_const;
            col_max[j] = cmax;
            if cmax > x_max {
                x_max = cmax;
            }
            if !s1.is_finite() || !cmax.is_finite() {
                non_finite_x = true;
            } else if is_const {
                col_mean[j] = first;
                col_m2[j] = 0.0;
            } else {
                let shift = s1 / len_f;
                let mean = first + shift;
                col_mean[j] = mean;
                let m2_raw = s2 - s1 * shift;
                if !s2.is_finite() || !m2_raw.is_finite() {
                    m2_overflow = true;
                } else if s2 > 0.0 && m2_raw <= 1e-4 * s2 {
                    let mut ss = 0.0_f64;
                    for &v in col {
                        let d = v - mean;
                        ss += d * d;
                    }
                    if ss.is_finite() {
                        col_m2[j] = ss;
                    } else {
                        m2_overflow = true;
                    }
                } else {
                    col_m2[j] = m2_raw.max(0.0);
                }
            }
        }
    } else if let Some((src, rs)) = x_chunk.try_strided_row_major() {
        let first_row = &src[..p];
        col_first.copy_from_slice(first_row);
        for (max_slot, &v) in col_max.iter_mut().zip(first_row.iter()) {
            if !v.is_finite() {
                non_finite_x = true;
            }
            *max_slot = v.abs();
        }
        let mut col_s1 = vec![0.0_f64; p];
        let mut col_s2 = vec![0.0_f64; p];
        for r in 1..len {
            let row = &src[r * rs..r * rs + p];
            for (((((s1_slot, s2_slot), max_slot), const_slot), &first), &v) in col_s1
                .iter_mut()
                .zip(col_s2.iter_mut())
                .zip(col_max.iter_mut())
                .zip(col_const.iter_mut())
                .zip(col_first.iter())
                .zip(row.iter())
            {
                let d = v - first;
                *s1_slot += d;
                *s2_slot += d * d;
                let av = v.abs();
                if av > *max_slot {
                    *max_slot = av;
                }
                if v != first {
                    *const_slot = false;
                }
            }
        }
        let mut repass_cols = Vec::new();
        for j in 0..p {
            let cmax = col_max[j];
            if cmax > x_max {
                x_max = cmax;
            }
            if !col_first[j].is_finite() || !col_s1[j].is_finite() || !cmax.is_finite() {
                non_finite_x = true;
            } else if col_const[j] {
                col_mean[j] = col_first[j];
                col_m2[j] = 0.0;
            } else {
                let shift = col_s1[j] / len_f;
                let mean = col_first[j] + shift;
                col_mean[j] = mean;
                let m2_raw = col_s2[j] - col_s1[j] * shift;
                if !col_s2[j].is_finite() || !m2_raw.is_finite() {
                    m2_overflow = true;
                } else if col_s2[j] > 0.0 && m2_raw <= 1e-4 * col_s2[j] {
                    repass_cols.push(j);
                } else {
                    col_m2[j] = m2_raw.max(0.0);
                }
            }
        }
        if !repass_cols.is_empty() {
            for r in 0..len {
                let row = &src[r * rs..r * rs + p];
                for &j in &repass_cols {
                    let d = row[j] - col_mean[j];
                    col_m2[j] += d * d;
                }
            }
            for &j in &repass_cols {
                if !col_m2[j].is_finite() {
                    m2_overflow = true;
                    col_m2[j] = 0.0;
                }
            }
        }
    } else {
        for j in 0..p {
            let first = x_chunk[(0, j)];
            col_first[j] = first;
            if !first.is_finite() {
                non_finite_x = true;
                col_const[j] = false;
                continue;
            }
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut cmax = first.abs();
            let mut is_const = true;
            for r in 1..len {
                let v = x_chunk[(r, j)];
                if v != first {
                    is_const = false;
                }
                let d = v - first;
                s1 += d;
                s2 += d * d;
                let av = v.abs();
                if av > cmax {
                    cmax = av;
                }
            }
            col_const[j] = is_const;
            col_max[j] = cmax;
            if cmax > x_max {
                x_max = cmax;
            }
            if !s1.is_finite() || !cmax.is_finite() {
                non_finite_x = true;
            } else if is_const {
                col_mean[j] = first;
                col_m2[j] = 0.0;
            } else {
                let shift = s1 / len_f;
                let mean = first + shift;
                col_mean[j] = mean;
                let m2_raw = s2 - s1 * shift;
                if !s2.is_finite() || !m2_raw.is_finite() {
                    m2_overflow = true;
                } else if s2 > 0.0 && m2_raw <= 1e-4 * s2 {
                    let mut ss = 0.0_f64;
                    for r in 0..len {
                        let d = x_chunk[(r, j)] - mean;
                        ss += d * d;
                    }
                    if ss.is_finite() {
                        col_m2[j] = ss;
                    } else {
                        m2_overflow = true;
                    }
                } else {
                    col_m2[j] = m2_raw.max(0.0);
                }
            }
        }
    }

    (
        x_max,
        non_finite_x,
        OlsChunkColStats {
            len,
            col_mean,
            col_m2,
            col_first,
            col_const,
            m2_overflow,
        },
    )
}

fn eval_ols_pass1_chunk(
    x_chunk: MatRef<'_, f64>,
    y_chunk: &[f64],
    zero_diag: &[f64],
    want_stats: bool,
    skip_gram: bool,
    ws: &mut Workspace,
) -> SoResult<OlsPass1Chunk> {
    let p = x_chunk.ncols();
    let mut col_max = vec![0.0_f64; p];
    let (x_max, non_finite_x, stats) = if want_stats {
        let (xm, nf, st) = scan_ols_x_chunk_stats(x_chunk, &mut col_max);
        (xm, nf, Some(st))
    } else {
        let (xm, nf) = scan_ols_x_chunk_bounds(x_chunk, &mut col_max);
        (xm, nf, None)
    };

    if skip_gram || non_finite_x || x_max > 1e130 {
        return Ok(OlsPass1Chunk {
            col_max,
            non_finite_x,
            stats,
            data: OlsChunkGramData::OverflowOrInvalid,
        });
    }
    if x_max == 0.0 {
        return Ok(OlsPass1Chunk {
            col_max,
            non_finite_x: false,
            stats,
            data: OlsChunkGramData::Zero,
        });
    }
    let mut gram = Mat::<f64>::zeros(p, p);
    match syrk_plus_diag_into(gram.as_mut(), zero_diag, 1.0, x_chunk, ws) {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => {
            return Ok(OlsPass1Chunk {
                col_max,
                non_finite_x: false,
                stats,
                data: OlsChunkGramData::OverflowOrInvalid,
            });
        }
        Err(err) => return Err(err),
    }
    let mut xty = vec![0.0_f64; p];
    match mat_vec_mul_into(x_chunk.transpose(), y_chunk, &mut xty) {
        Ok(()) => {}
        Err(SoError::NumericalInstability(_)) => {
            return Ok(OlsPass1Chunk {
                col_max,
                non_finite_x: false,
                stats,
                data: OlsChunkGramData::OverflowOrInvalid,
            });
        }
        Err(err) => return Err(err),
    }
    Ok(OlsPass1Chunk {
        col_max,
        non_finite_x: false,
        stats,
        data: OlsChunkGramData::Computed { gram, xty },
    })
}

fn merge_ols_gram_and_xty(
    g_hi: &mut Mat<f64>,
    g_lo: &mut [f64],
    c_hi: &mut [f64],
    c_lo: &mut [f64],
    g_part: MatRef<'_, f64>,
    c_part: &[f64],
) {
    let p = c_hi.len();
    for r in 0..p {
        let row_off = r * p;
        for c in 0..=r {
            let (s, e) = two_sum(g_hi[(r, c)], g_part[(r, c)]);
            g_hi[(r, c)] = s;
            g_lo[row_off + c] += e;
        }
    }
    for ((hi, lo), &v) in c_hi.iter_mut().zip(c_lo.iter_mut()).zip(c_part.iter()) {
        let (s, e) = two_sum(*hi, v);
        *hi = s;
        *lo += e;
    }
}

fn finalize_ols_gram_and_xty(
    mut g_hi: Mat<f64>,
    g_lo: &[f64],
    mut c_hi: Vec<f64>,
    c_lo: &[f64],
) -> Option<(Mat<f64>, Vec<f64>)> {
    let p = c_hi.len();
    for r in 0..p {
        let row_off = r * p;
        for c in 0..=r {
            let val = g_hi[(r, c)] + g_lo[row_off + c];
            if !val.is_finite() {
                return None;
            }
            g_hi[(r, c)] = val;
            g_hi[(c, r)] = val;
        }
    }
    for (hi, &lo) in c_hi.iter_mut().zip(c_lo.iter()) {
        let val = *hi + lo;
        if !val.is_finite() {
            return None;
        }
        *hi = val;
    }
    Some((g_hi, c_hi))
}

/// Fused deterministic parallel Pass 1: computes $(X^\top X, X^\top y)$ via L2-resident
/// `syrk_plus_diag_into` + `mat_vec_mul_into` with error-free `two_sum` chunk reduction,
/// optionally fused with finiteness validation, exact constant-column detection, and Chan
/// column centered sums-of-squares for $O(p)$ VIF.
fn run_ols_pass1(a: MatRef<'_, f64>, b: &[f64], want_stats: bool) -> SoResult<OlsPass1Result> {
    let n = a.nrows();
    let p = a.ncols();

    let (y_chunks, y_rem) = b.as_chunks::<4>();
    let (mut ys0, mut ys1, mut ys2, mut ys3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut ym0, mut ym1, mut ym2, mut ym3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ch in y_chunks {
        ys0 += ch[0];
        ys1 += ch[1];
        ys2 += ch[2];
        ys3 += ch[3];
        let a0 = ch[0].abs();
        let a1 = ch[1].abs();
        let a2 = ch[2].abs();
        let a3 = ch[3].abs();
        if a0 > ym0 {
            ym0 = a0;
        }
        if a1 > ym1 {
            ym1 = a1;
        }
        if a2 > ym2 {
            ym2 = a2;
        }
        if a3 > ym3 {
            ym3 = a3;
        }
    }
    let mut y_sum = (ys0 + ys1) + (ys2 + ys3);
    let mut y_max = ym0.max(ym1).max(ym2.max(ym3));
    for &v in y_rem {
        y_sum += v;
        let av = v.abs();
        if av > y_max {
            y_max = av;
        }
    }
    if !y_sum.is_finite() || !y_max.is_finite() {
        validate_finite_mat("x", a)?;
        validate_finite_slice("y", b)?;
    }
    let y_scale_unsafe = y_max > 1e130 || (y_max > 0.0 && y_max < 1e-120);
    if y_scale_unsafe && !want_stats {
        return Ok(OlsPass1Result {
            gram_and_xty: None,
            col_vif_stats: None,
            has_intercept: false,
        });
    }

    let chunk_rows = ols_chunk_rows(n, p);
    let n_chunks = n.div_ceil(chunk_rows);
    let use_par = ols_use_par(n, p, chunk_rows);
    let zero_diag = vec![0.0_f64; p];

    let partials: Vec<OlsPass1Chunk> = if use_par {
        (0..n_chunks)
            .into_par_iter()
            .map_init(Workspace::new, |ws, c_idx| {
                let start = c_idx * chunk_rows;
                let len = (n - start).min(chunk_rows);
                let x_chunk = a.subrows(start, len).map_err(map_error)?;
                let y_chunk = &b[start..start + len];
                eval_ols_pass1_chunk(x_chunk, y_chunk, &zero_diag, want_stats, y_scale_unsafe, ws)
            })
            .collect::<SoResult<Vec<_>>>()?
    } else {
        let mut ws = Workspace::new();
        let mut out = Vec::with_capacity(n_chunks);
        for c_idx in 0..n_chunks {
            let start = c_idx * chunk_rows;
            let len = (n - start).min(chunk_rows);
            let x_chunk = a.subrows(start, len).map_err(map_error)?;
            let y_chunk = &b[start..start + len];
            out.push(eval_ols_pass1_chunk(
                x_chunk,
                y_chunk,
                &zero_diag,
                want_stats,
                y_scale_unsafe,
                &mut ws,
            )?);
        }
        out
    };

    let mut g_hi = Mat::<f64>::zeros(p, p);
    let mut g_lo = vec![0.0_f64; p * p];
    let mut c_hi = vec![0.0_f64; p];
    let mut c_lo = vec![0.0_f64; p];
    let mut global_col_max = vec![0.0_f64; p];
    let mut non_finite_x = false;
    let mut any_overflow = y_scale_unsafe;

    let mut n_acc = 0.0_f64;
    let mut mean_acc = if want_stats {
        vec![0.0_f64; p]
    } else {
        Vec::new()
    };
    let mut m2_acc = if want_stats {
        vec![0.0_f64; p]
    } else {
        Vec::new()
    };
    let mut const_val = if want_stats {
        vec![0.0_f64; p]
    } else {
        Vec::new()
    };
    let mut is_const = if want_stats {
        vec![true; p]
    } else {
        Vec::new()
    };
    let mut m2_overflow = false;

    for (idx, part) in partials.into_iter().enumerate() {
        non_finite_x |= part.non_finite_x;
        for (gm, &cm) in global_col_max.iter_mut().zip(part.col_max.iter()) {
            if cm > *gm {
                *gm = cm;
            }
        }
        if let Some(st) = part.stats {
            m2_overflow |= st.m2_overflow;
            let n_b = st.len as f64;
            if idx == 0 {
                n_acc = n_b;
                mean_acc.copy_from_slice(&st.col_mean);
                m2_acc.copy_from_slice(&st.col_m2);
                const_val.copy_from_slice(&st.col_first);
                is_const.copy_from_slice(&st.col_const);
            } else {
                let n_new = n_acc + n_b;
                let w_b = n_b / n_new;
                let w_ab = n_acc * w_b;
                for (((((c_slot, m_slot), m2_slot), &c_val), &st_c), (&st_f, (&st_m, &st_m2))) in
                    is_const
                        .iter_mut()
                        .zip(mean_acc.iter_mut())
                        .zip(m2_acc.iter_mut())
                        .zip(const_val.iter())
                        .zip(st.col_const.iter())
                        .zip(
                            st.col_first
                                .iter()
                                .zip(st.col_mean.iter().zip(st.col_m2.iter())),
                        )
                {
                    let c_ok = *c_slot && st_c && st_f == c_val;
                    *c_slot = c_ok;
                    if c_ok {
                        *m_slot = c_val;
                        *m2_slot = 0.0;
                    } else if !m2_overflow {
                        let delta = st_m - *m_slot;
                        *m_slot += delta * w_b;
                        *m2_slot += st_m2 + delta * delta * w_ab;
                    }
                }
                n_acc = n_new;
            }
        }
        match part.data {
            OlsChunkGramData::Zero => {}
            OlsChunkGramData::Computed { gram, xty } => {
                if !any_overflow {
                    merge_ols_gram_and_xty(
                        &mut g_hi,
                        &mut g_lo,
                        &mut c_hi,
                        &mut c_lo,
                        gram.as_ref(),
                        &xty,
                    );
                }
            }
            OlsChunkGramData::OverflowOrInvalid => {
                any_overflow = true;
            }
        }
    }

    if non_finite_x {
        validate_finite_mat("x", a)?;
        any_overflow = true;
    }
    let col_scale_unsafe = global_col_max
        .iter()
        .any(|&m| !m.is_finite() || m > 1e130 || (m > 0.0 && m < 1e-120));
    if col_scale_unsafe {
        any_overflow = true;
    }

    let gram_and_xty = if any_overflow {
        None
    } else {
        finalize_ols_gram_and_xty(g_hi, &g_lo, c_hi, &c_lo)
    };

    let has_intercept = want_stats
        && is_const
            .iter()
            .zip(const_val.iter())
            .any(|(&c, &v)| c && v != 0.0 && v.is_finite());

    let col_vif_stats =
        if want_stats && !non_finite_x && !m2_overflow && m2_acc.iter().all(|v| v.is_finite()) {
            Some(PrecomputedColVifStats {
                tss: m2_acc,
                is_const,
                col_max: global_col_max,
            })
        } else {
            None
        };

    Ok(OlsPass1Result {
        gram_and_xty,
        col_vif_stats,
        has_intercept,
    })
}

/// Decide whether normal-equation coefficients from `eq_chol` require double-double
/// observation-space iterative refinement (`r = b - A beta`, `d = G^{-1} A^T r`).
///
/// Escalates conservatively whenever:
/// 1. Equilibrated $\kappa_2(\tilde{A}) > 8$ (`cond_sq_bound > 64`),
/// 2. Response mean shift exceeds $16\times$ centered spread (`+1e7` shifts),
/// 3. High-$R^2$ / small-residual regime where $\|b\|_2^2 - \hat{\beta}^\top (A^\top b) \le 10^{-3} \|b\|_2^2$
///    ($R^2 \ge 0.999$, covering near-noiseless fits, NIST Norris, and multi-scale designs where
///    normal-equation cross-coupling could otherwise corrupt small slopes or RSS/SE), or
/// 4. Low-$R^2$ residual/RHS amplification $\|\tilde{G}^{-1}\|_\infty \|b\|_2 > 64 \|\tilde{\beta}\|_\infty$.
fn needs_compensated_refinement(
    eq_chol: &EquilibratedChol,
    coefficients: &[f64],
    projected: &[f64],
    b: &[f64],
) -> bool {
    const COND_SQ_FAST_MAX: f64 = 64.0;
    const RHS_AMP_FAST_MAX: f64 = 64.0;
    const SHIFT_RATIO_MAX: f64 = 16.0;
    const HIGH_R2_RESID_FRAC: f64 = 1e-3;

    if eq_chol.cond_sq_bound > COND_SQ_FAST_MAX {
        return true;
    }

    let n = b.len();
    if n == 0 {
        return false;
    }
    let (chunks, rem) = b.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ch in chunks {
        s0 += ch[0];
        s1 += ch[1];
        s2 += ch[2];
        s3 += ch[3];
        q0 += ch[0] * ch[0];
        q1 += ch[1] * ch[1];
        q2 += ch[2] * ch[2];
        q3 += ch[3] * ch[3];
    }
    let mut sum_b = (s0 + s1) + (s2 + s3);
    let mut sum_sq_b = (q0 + q1) + (q2 + q3);
    for &v in rem {
        sum_b += v;
        sum_sq_b += v * v;
    }
    if !sum_b.is_finite() || !sum_sq_b.is_finite() {
        return true;
    }
    if sum_sq_b == 0.0 {
        // Exact all-zero response needs no refinement; subnormal-square nonzero response does.
        return !b.iter().all(|&v| v == 0.0);
    }

    let nf = n as f64;
    let mean_b = sum_b / nf;
    let mean_sq_energy = nf * mean_b * mean_b;
    let shift_sq = SHIFT_RATIO_MAX * SHIFT_RATIO_MAX;
    if (shift_sq + 1.0) * mean_sq_energy > shift_sq * sum_sq_b {
        return true;
    }

    // O(p) high-R^2 / multi-scale RSS-sensitivity guard: ||r||_2^2 = ||b||_2^2 - beta^T (A^T b).
    // When ||r||_2^2 <= 1e-3 * ||b||_2^2 (R^2 >= 0.999), normal-equation perturbation on
    // high-signal / multi-scale designs can exceed residual scale, so escalate to DD refinement.
    let y_hat_sq: f64 = coefficients
        .iter()
        .zip(projected.iter())
        .map(|(&c, &rhs)| c * rhs)
        .sum();
    let rss_est = sum_sq_b - y_hat_sq;
    if !y_hat_sq.is_finite() || !rss_est.is_finite() || rss_est <= HIGH_R2_RESID_FRAC * sum_sq_b {
        return true;
    }

    let norm_b = sum_sq_b.sqrt();
    let mut norm_beta_eq_inf = 0.0_f64;
    for (&c, &inv_s) in coefficients.iter().zip(eq_chol.inv_scale.iter()) {
        let v = (c / inv_s).abs();
        if !v.is_finite() {
            return true;
        }
        if v > norm_beta_eq_inf {
            norm_beta_eq_inf = v;
        }
    }
    if norm_beta_eq_inf == 0.0 {
        return true;
    }
    eq_chol.g_eq_inv_inf_norm * norm_b > RHS_AMP_FAST_MAX * norm_beta_eq_inf
}

/// Apply one step of double-double observation-space iterative refinement (`r = b - A beta`,
/// `delta = G^{-1} A^T r`) to remove normal-equation rounding error in moderate-$\kappa$,
/// low-$R^2$, or shifted-response regimes.
fn refine_equilibrated_cholesky_ls(
    eq_chol: &EquilibratedChol,
    a: MatRef<'_, f64>,
    b: &[f64],
    coefficients: &mut Vec<f64>,
) -> SoResult<Option<()>> {
    let p = coefficients.len();
    let mut residual = b.to_vec();
    let Some(()) = cholesky_candidate(compensated_gemv_into(
        1.0,
        &mut residual,
        -1.0,
        a,
        coefficients,
    ))?
    else {
        return Ok(None);
    };
    let mut projected = vec![0.0_f64; p];
    let Some(()) = cholesky_candidate(compensated_gemv_t_into(
        0.0,
        &mut projected,
        1.0,
        a,
        &residual,
    ))?
    else {
        return Ok(None);
    };
    if let Some(delta) = eq_chol.solve(&projected) {
        let mut refined = Vec::with_capacity(p);
        let mut all_finite = true;
        for (&c, &d) in coefficients.iter().zip(delta.iter()) {
            let v = c + d;
            if !v.is_finite() {
                all_finite = false;
                break;
            }
            refined.push(v);
        }
        if all_finite {
            *coefficients = refined;
        }
    }
    Ok(Some(()))
}

type CholLsSolution = (Vec<f64>, Mat<f64>, Option<Vec<f64>>);

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct OlsSolverCounts {
    pub(crate) scalar_solves: usize,
    pub(crate) stage_fits: usize,
    pub(crate) full_fits: usize,
    pub(crate) cholesky_attempts: usize,
    pub(crate) qr_fallbacks: usize,
}

#[cfg(test)]
std::thread_local! {
    static OLS_SOLVER_COUNTS: std::cell::Cell<OlsSolverCounts> =
        const { std::cell::Cell::new(OlsSolverCounts {
            scalar_solves: 0,
            stage_fits: 0,
            full_fits: 0,
            cholesky_attempts: 0,
            qr_fallbacks: 0,
        }) };
}

#[cfg(test)]
pub(crate) fn reset_ols_solver_counts() {
    OLS_SOLVER_COUNTS.with(|c| c.set(OlsSolverCounts::default()));
}

#[cfg(test)]
pub(crate) fn ols_solver_counts() -> OlsSolverCounts {
    OLS_SOLVER_COUNTS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn bump_solver_count(f: impl FnOnce(&mut OlsSolverCounts)) {
    OLS_SOLVER_COUNTS.with(|cell| {
        let mut counts = cell.get();
        f(&mut counts);
        cell.set(counts);
    });
}

// Overflow in the normal equations does not imply that the equilibrated QR
// solution is unrepresentable. Invalid inputs and shape errors still propagate.
fn cholesky_candidate<T>(step: SoResult<T>) -> SoResult<Option<T>> {
    match step {
        Ok(value) => Ok(Some(value)),
        Err(SoError::NumericalInstability(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

/// Attempt tall-skinny well-conditioned least-squares solve via equilibrated Cholesky
/// with conditional observation-space iterative refinement.
///
/// Only activates when $p \ge 2$ and $n \ge 4 p$; returns `None` on any condition or
/// numerical guard failure so callers seamlessly fall back to [`ColPivQrSolver`].
pub(crate) fn try_equilibrated_cholesky_ls(
    a: MatRef<'_, f64>,
    b: &[f64],
    compute_hat: bool,
) -> SoResult<Option<CholLsSolution>> {
    #[cfg(test)]
    bump_solver_count(|c| c.cholesky_attempts += 1);
    let n = a.nrows();
    let p = a.ncols();
    if p < 2 || n < 4 * p {
        return Ok(None);
    }

    // Exact power-of-two response scaling preserves 0-ULP mantissas and keeps
    // extreme-scale responses (subnormal or > 1e130) on the Cholesky fast path
    // instead of prematurely falling back to QR.
    let y_max = inf_norm(b);
    let y_exp = if y_max.is_finite() && y_max > 0.0 && (y_max < 1e-120 || y_max > 1e130) {
        pow2_exponent(y_max)
    } else {
        0
    };
    let b_scaled_buf: Vec<f64>;
    let b_work: &[f64] = if y_exp != 0 {
        b_scaled_buf = b.iter().map(|&v| scale_by_pow2_exp(v, -y_exp)).collect();
        &b_scaled_buf
    } else {
        b
    };

    let pass1 = run_ols_pass1(a, b_work, false)?;
    let Some((gram, projected)) = pass1.gram_and_xty else {
        return Ok(None);
    };
    let Some(eq_chol) = EquilibratedChol::try_factor(gram.as_ref()) else {
        return Ok(None);
    };
    let Some(mut coefficients) = eq_chol.solve(&projected) else {
        return Ok(None);
    };

    if (y_exp != 0 || needs_compensated_refinement(&eq_chol, &coefficients, &projected, b_work))
        && refine_equilibrated_cholesky_ls(&eq_chol, a, b_work, &mut coefficients)?.is_none()
    {
        return Ok(None);
    }

    if y_exp != 0 {
        for c in &mut coefficients {
            let significant = c.abs() > 1e-12;
            let rescaled = scale_by_pow2_exp(*c, y_exp);
            if !rescaled.is_finite() || (significant && rescaled == 0.0) {
                return Ok(None);
            }
            *c = rescaled;
        }
    }

    let Some(xtx_pinv) = eq_chol.inverse() else {
        return Ok(None);
    };
    let hat_diag = if compute_hat {
        let Some(h) = eq_chol.hat_diag(a) else {
            return Ok(None);
        };
        Some(h)
    } else {
        None
    };

    Ok(Some((coefficients, xtx_pinv, hat_diag)))
}

/// Core diagnostic assembly for OLS / WLS / GLS after solving the whitened linear system.
struct LinearFitComponents<'a> {
    x_orig: MatRef<'a, f64>,
    y_orig: &'a [f64],
    x_eff: MatRef<'a, f64>,
    y_eff: &'a [f64],
    is_unweighted: bool,
    col_names: Vec<String>,
    weights: Option<Vec<f64>>,
    weight_kind: WeightKind,
    weight_scale: f64,
    n_obs_raw: usize,
    n_eff: f64,
    has_interior_omission: bool,
    vcov_request: Option<&'a VcovRequest<'a>>,
    log_lik_adjust: f64,
    encoding: Option<FormulaEncoding>,
}

/// Return the index of the first exact all-ones column (`x[(i, j)] == 1.0` for all rows),
/// or `None` when no exact unit intercept column exists.
pub(crate) fn exact_unit_intercept_column(x: MatRef<'_, f64>) -> Option<usize> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return None;
    }
    if let Some((src, cs)) = x.try_strided_col_major() {
        return (0..p).find(|&j| src[j * cs..j * cs + n].iter().all(|&v| v == 1.0));
    }
    if let Some((src, rs)) = x.try_strided_row_major() {
        let first_row = &src[..p];
        let mut candidates: Vec<usize> = first_row
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| (v == 1.0).then_some(j))
            .collect();
        if candidates.is_empty() {
            return None;
        }
        for i in 1..n {
            let row = &src[i * rs..i * rs + p];
            candidates.retain(|&j| row[j] == 1.0);
            if candidates.is_empty() {
                return None;
            }
        }
        return candidates.first().copied();
    }
    (0..p).find(|&j| (0..n).all(|i| x[(i, j)] == 1.0))
}

/// Select an error-free common response shift `a = y[0]` when subtracting `a` loses zero
/// low-order bits on every observation (`two_sum(y_i, -a).1 == 0.0`) and strictly reduces
/// the maximum response magnitude.
///
/// Mixed-sign or widely separated inputs where subtracting `y[0]` would round away low bits
/// return `None` so no information is discarded.
pub(crate) fn select_exact_response_shift(y: &[f64]) -> Option<(f64, Vec<f64>)> {
    let &shift = y.first()?;
    if !shift.is_finite() || shift == 0.0 {
        return None;
    }
    let mut max_orig = 0.0_f64;
    let mut max_shifted = 0.0_f64;
    let mut shifted = Vec::with_capacity(y.len());
    for &yi in y {
        max_orig = max_orig.max(yi.abs());
        let (hi, lo) = two_sum(yi, -shift);
        if !hi.is_finite() || lo != 0.0 {
            return None;
        }
        max_shifted = max_shifted.max(hi.abs());
        shifted.push(hi);
    }
    if max_shifted < max_orig {
        Some((shift, shifted))
    } else {
        None
    }
}

/// Extract the exact power-of-two floor $2^{\lfloor \log_2 v \rfloor}$ for normal positive `f64`
/// (returning `v` unchanged for subnormal positives). Dividing by a power of two shifts only the
/// IEEE-754 exponent with zero mantissa rounding error.
#[inline]
fn pow2_floor(v: f64) -> f64 {
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        v
    }
}

/// Compute overflow/underflow-safe exact power-of-two column equilibration scales `d_j`
/// and zero-column flags for `a` so every nonzero column of `a * diag(1 / d)` has 2-norm
/// in `[1.0, 4.0)` with 0-ULP mantissa shift.
fn compute_pow2_col_scales_into(a: MatRef<'_, f64>, scales: &mut [f64], is_zero: &mut [bool]) {
    let m = a.nrows();
    let p = a.ncols();
    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for i in 0..m {
            max_abs = max_abs.max(a[(i, j)].abs());
        }
        if max_abs == 0.0 || !max_abs.is_finite() {
            scales[j] = 1.0;
            is_zero[j] = true;
            continue;
        }
        let mut sum_sq_rel = 0.0_f64;
        for i in 0..m {
            let r = a[(i, j)] / max_abs;
            sum_sq_rel += r * r;
        }
        let norm_rel = sum_sq_rel.sqrt();
        let s_max = pow2_floor(max_abs);
        let s_rel = pow2_floor(norm_rel.max(1.0));
        let prod = s_max * s_rel;
        scales[j] = if prod.is_finite() && prod > 0.0 {
            prod
        } else {
            s_max
        };
        is_zero[j] = false;
    }
}

/// Safely unscale an equilibrated regression coefficient `beta_eq * y_scale / col_scale`
/// without spurious intermediate overflow or underflow.
#[inline]
fn unscale_coef(beta_eq: f64, col_scale: f64, y_scale: f64) -> SoResult<f64> {
    if beta_eq == 0.0 {
        return Ok(0.0);
    }
    let val = if y_scale == 1.0 {
        beta_eq / col_scale
    } else {
        let ratio = y_scale / col_scale;
        if ratio.is_finite() && ratio != 0.0 {
            beta_eq * ratio
        } else {
            (beta_eq / col_scale) * y_scale
        }
    };
    if !val.is_finite() {
        return Err(SoError::NumericalInstability(
            "equilibrated QR coefficient unscaling overflowed finite precision".to_owned(),
        ));
    }
    Ok(val)
}

/// Factor a column-equilibrated matrix via `ColPivQrSolver`, returning `(qr, scales, is_zero)`.
fn factor_equilibrated_qr(
    a: MatRef<'_, f64>,
    rel_tol_rows: usize,
) -> SoResult<(ColPivQrSolver, Vec<f64>, Vec<bool>)> {
    let m = a.nrows();
    let p = a.ncols();
    let mut scales = vec![1.0_f64; p];
    let mut is_zero = vec![false; p];
    compute_pow2_col_scales_into(a, &mut scales, &mut is_zero);

    let a_eq = Mat::from_fn(m, p, |i, j| {
        if is_zero[j] {
            0.0
        } else {
            a[(i, j)] / scales[j]
        }
    });
    let rel_tol = (rel_tol_rows.max(p) as f64) * f64::EPSILON;
    let qr = ColPivQrSolver::factor(a_eq.as_ref(), Some(rel_tol))?;
    Ok((qr, scales, is_zero))
}

/// Solve an already-factored column-equilibrated QR system against `rhs`, returning
/// `(beta_unscaled, beta_eq, y_scale)` where `beta_eq` solves `A_eq beta_eq ~= rhs / y_scale`.
fn solve_equilibrated_qr_rhs_parts(
    qr: &ColPivQrSolver,
    scales: &[f64],
    is_zero: &[bool],
    rhs: &[f64],
) -> SoResult<(Vec<f64>, Vec<f64>, f64)> {
    let p = scales.len();
    let y_max = inf_norm(rhs);
    if y_max == 0.0 {
        return Ok((vec![0.0_f64; p], vec![0.0_f64; p], 1.0));
    }
    let (y_scale, beta_eq) = if !(1e-100..=1e100).contains(&y_max) {
        let s_y = pow2_floor(y_max);
        let rhs_scaled: Vec<f64> = rhs.iter().map(|&v| v / s_y).collect();
        let sol = col_to_vec(qr.solve_ls(col_ref_from_slice(&rhs_scaled))?.as_ref());
        (s_y, sol)
    } else {
        let sol = col_to_vec(qr.solve_ls(col_ref_from_slice(rhs))?.as_ref());
        (1.0, sol)
    };

    let mut beta = vec![0.0_f64; p];
    for j in 0..p {
        if !is_zero[j] {
            beta[j] = unscale_coef(beta_eq[j], scales[j], y_scale)?;
        }
    }
    Ok((beta, beta_eq, y_scale))
}

/// Solve an already-factored column-equilibrated QR system against `rhs`, rescaling extreme
/// response magnitudes (`max_abs` outside `[1e-100, 1e100]`) by an exact power of two.
fn solve_equilibrated_qr_rhs(
    qr: &ColPivQrSolver,
    scales: &[f64],
    is_zero: &[bool],
    rhs: &[f64],
) -> SoResult<Vec<f64>> {
    solve_equilibrated_qr_rhs_parts(qr, scales, is_zero, rhs).map(|(beta, _, _)| beta)
}

struct PrecomputedOlsPass1 {
    exact_shift: Option<(usize, f64, Vec<f64>)>,
    gram_and_xty: Option<(Mat<f64>, Vec<f64>)>,
    col_vif_stats: Option<PrecomputedColVifStats>,
    has_intercept: bool,
}

fn prepare_ols_pass1(x: MatRef<'_, f64>, y: &[f64]) -> SoResult<PrecomputedOlsPass1> {
    if !y.iter().all(|v| v.is_finite()) {
        validate_finite_mat("x", x)?;
        validate_finite_slice("y", y)?;
    }
    let exact_shift = select_exact_response_shift(y)
        .and_then(|(s, ys)| exact_unit_intercept_column(x).map(|j0| (j0, s, ys)));
    let y_solve = exact_shift.as_ref().map_or(y, |(_, _, ys)| ys.as_slice());
    let pass1 = run_ols_pass1(x, y_solve, true)?;
    Ok(PrecomputedOlsPass1 {
        exact_shift,
        gram_and_xty: pass1.gram_and_xty,
        col_vif_stats: pass1.col_vif_stats,
        has_intercept: pass1.has_intercept,
    })
}

struct InfluenceCtx {
    rf_sigma2: f64,
    sigma2: f64,
    sigma: f64,
    rss: f64,
    df_resid: f64,
    df_m1: f64,
}

fn fill_influence_unweighted(
    ctx: &InfluenceCtx,
    hat_s: &[f64],
    res_s: &[f64],
    cook_s: &mut [f64],
    stud_s: &mut [f64],
    dff_s: &mut [f64],
) {
    if ctx.sigma2 <= 0.0 {
        return;
    }
    for ((((&hi, &ei), cook_slot), stud_slot), dff_slot) in hat_s
        .iter()
        .zip(res_s.iter())
        .zip(cook_s.iter_mut())
        .zip(stud_s.iter_mut())
        .zip(dff_s.iter_mut())
    {
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 {
            continue;
        }
        let ei2 = ei * ei;
        *cook_slot = (ei2 / ctx.rf_sigma2) * (hi / (om_h * om_h));

        let stud = if ctx.df_resid > 1.0 {
            let rss_del = (ctx.rss - ei2 / om_h).max(0.0);
            let s_del = (rss_del / ctx.df_m1).sqrt();
            if s_del > 0.0 {
                ei / (s_del * om_h.sqrt())
            } else {
                0.0
            }
        } else {
            ei / (ctx.sigma * om_h.sqrt())
        };
        *stud_slot = stud;
        *dff_slot = stud * (hi / om_h).sqrt();
    }
}

fn fill_influence_weighted(
    ctx: &InfluenceCtx,
    hat_s: &mut [f64],
    res_s: &[f64],
    w_s: &[f64],
    cook_s: &mut [f64],
    stud_s: &mut [f64],
    dff_s: &mut [f64],
) {
    for (((((hat_slot, &ei), &wi), cook_slot), stud_slot), dff_slot) in hat_s
        .iter_mut()
        .zip(res_s.iter())
        .zip(w_s.iter())
        .zip(cook_s.iter_mut())
        .zip(stud_s.iter_mut())
        .zip(dff_s.iter_mut())
    {
        if wi == 0.0 {
            *hat_slot = 0.0;
            continue;
        }
        let hi = *hat_slot;
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 || ctx.sigma2 <= 0.0 {
            continue;
        }
        let ei2 = ei * ei;
        *cook_slot = (ei2 / ctx.rf_sigma2) * (hi / (om_h * om_h));

        let stud = if ctx.df_resid > 1.0 {
            let rss_del = (ctx.rss - ei2 / om_h).max(0.0);
            let s_del = (rss_del / ctx.df_m1).sqrt();
            if s_del > 0.0 {
                ei / (s_del * om_h.sqrt())
            } else {
                0.0
            }
        } else {
            ei / (ctx.sigma * om_h.sqrt())
        };
        *stud_slot = stud;
        *dff_slot = stud * (hi / om_h).sqrt();
    }
}

/// 4-way unrolled centered total sum of squares $\sum (y_i - \bar{y})^2$.
fn centered_tss_slice(y: &[f64], nf: f64) -> f64 {
    let (chunks, rem) = y.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ch in chunks {
        s0 += ch[0];
        s1 += ch[1];
        s2 += ch[2];
        s3 += ch[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for &v in rem {
        sum += v;
    }
    let y_bar = sum / nf;
    let (mut q0, mut q1, mut q2, mut q3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for ch in chunks {
        let d0 = ch[0] - y_bar;
        let d1 = ch[1] - y_bar;
        let d2 = ch[2] - y_bar;
        let d3 = ch[3] - y_bar;
        q0 += d0 * d0;
        q1 += d1 * d1;
        q2 += d2 * d2;
        q3 += d3 * d3;
    }
    let mut tss = (q0 + q1) + (q2 + q3);
    for &v in rem {
        let d = v - y_bar;
        tss += d * d;
    }
    tss
}

struct LinearCoreSolution {
    rank: usize,
    coefficients: Vec<f64>,
    xtx_pinv: Mat<f64>,
    hat_diag: Vec<f64>,
    shift_applied: bool,
}

fn solve_linear_fit_qr_fallback(
    x_eff: MatRef<'_, f64>,
    y_eff: &[f64],
    y_solve_candidate: &[f64],
    has_exact_shift: bool,
) -> SoResult<LinearCoreSolution> {
    let n = x_eff.nrows();
    let p = x_eff.ncols();
    let (qr, scales, is_zero) = factor_equilibrated_qr(x_eff, n)?;
    let rank = qr.rank();
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "design matrix has numerical rank 0".to_owned(),
        ));
    }

    // Only apply the exact response shift to full-column-rank OLS designs.
    let use_shift = has_exact_shift && rank == p;
    let rhs = if use_shift { y_solve_candidate } else { y_eff };
    let coefficients = solve_equilibrated_qr_rhs(&qr, &scales, &is_zero, rhs)?;
    let xtx_pinv_eq = qr.xtx_pinv()?;
    let mut xtx_pinv = Mat::<f64>::zeros(p, p);
    for j in 0..p {
        if is_zero[j] {
            continue;
        }
        let dj = scales[j];
        for i in 0..p {
            if is_zero[i] {
                continue;
            }
            let val = (xtx_pinv_eq[(i, j)] / scales[i]) / dj;
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "equilibrated QR (X'X)^+ unscaling overflowed finite precision".to_owned(),
                ));
            }
            xtx_pinv[(i, j)] = val;
        }
    }
    symmetrize(&mut xtx_pinv)?;
    let hat_diag = qr.hat_diag()?;
    Ok(LinearCoreSolution {
        rank,
        coefficients,
        xtx_pinv,
        hat_diag,
        shift_applied: use_shift,
    })
}

type FinalizedResiduals = (Vec<f64>, Vec<f64>, Option<Vec<f64>>);

fn finalize_fitted_and_residuals(
    x_orig: MatRef<'_, f64>,
    y_orig: &[f64],
    coefficients: &mut [f64],
    shift_applied: bool,
    exact_shift: Option<(usize, f64, Vec<f64>)>,
) -> SoResult<FinalizedResiduals> {
    if shift_applied && let Some((j0, shift, y_shifted)) = exact_shift {
        let fitted_shifted = mat_vec_mul(x_orig, coefficients)?;
        let residuals: Vec<f64> = y_shifted
            .iter()
            .zip(fitted_shifted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        coefficients[j0] += shift;
        let fitted: Vec<f64> = fitted_shifted.iter().map(|&fi| fi + shift).collect();
        Ok((fitted, residuals, Some(y_shifted)))
    } else {
        let fitted = mat_vec_mul(x_orig, coefficients)?;
        let residuals: Vec<f64> = y_orig
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        Ok((fitted, residuals, None))
    }
}

fn assemble_linear_fit(comp: LinearFitComponents<'_>) -> SoResult<LinearFit> {
    assemble_linear_fit_with_pass1(comp, None)
}

fn assemble_linear_fit_with_pass1(
    comp: LinearFitComponents<'_>,
    precomputed: Option<PrecomputedOlsPass1>,
) -> SoResult<LinearFit> {
    #[cfg(test)]
    bump_solver_count(|c| c.full_fits += 1);
    let n = comp.x_orig.nrows();
    let p = comp.x_orig.ncols();

    let mut has_intercept_pre: Option<bool> = None;
    let mut col_vif_pre: Option<PrecomputedColVifStats> = None;
    let mut precomputed_rss: Option<f64> = None;
    let mut intercept_only_p1 = false;

    let (rank, coefficients, xtx_pinv, hat_diag, fitted, residuals, shift_y_for_tss) =
        if let Some(p1) = precomputed {
            has_intercept_pre = Some(p1.has_intercept);
            col_vif_pre = p1.col_vif_stats;
            let exact_shift = p1.exact_shift;
            let y_solve_candidate = exact_shift
                .as_ref()
                .map_or(comp.y_eff, |(_, _, ys)| ys.as_slice());
            let shift_val = exact_shift.as_ref().map_or(0.0, |(_, s, _)| *s);

            #[cfg(test)]
            bump_solver_count(|c| c.cholesky_attempts += 1);

            let mut fast_solution: Option<(Vec<f64>, Mat<f64>, FusedOlsPass2)> = None;
            if let Some((gram, projected)) = p1.gram_and_xty
                && let Some(eq_chol) = EquilibratedChol::try_factor(gram.as_ref())
                && let Some(mut coeffs) = eq_chol.solve(&projected)
                && let Some(xtx_inv) = eq_chol.inverse()
            {
                let refined_ok = if needs_compensated_refinement(
                    &eq_chol,
                    &coeffs,
                    &projected,
                    y_solve_candidate,
                ) {
                    refine_equilibrated_cholesky_ls(
                        &eq_chol,
                        comp.x_eff,
                        y_solve_candidate,
                        &mut coeffs,
                    )?
                    .is_some()
                } else {
                    true
                };
                if refined_ok
                    && let Some(pass2) = eq_chol.hat_diag_and_fitted_residuals(
                        comp.x_orig,
                        y_solve_candidate,
                        &coeffs,
                        shift_val,
                    )
                {
                    fast_solution = Some((coeffs, xtx_inv, pass2));
                }
            }

            if let Some((mut coeffs, xtx_inv, pass2)) = fast_solution {
                let shift_y_for_tss = if let Some((j0, shift, y_shifted)) = exact_shift {
                    coeffs[j0] += shift;
                    Some(y_shifted)
                } else {
                    None
                };
                precomputed_rss = Some(pass2.rss);
                (
                    p,
                    coeffs,
                    xtx_inv,
                    pass2.hat_diag,
                    pass2.fitted,
                    pass2.residuals,
                    shift_y_for_tss,
                )
            } else {
                let mut core = solve_linear_fit_qr_fallback(
                    comp.x_eff,
                    comp.y_eff,
                    y_solve_candidate,
                    exact_shift.is_some(),
                )?;
                let (fitted, residuals, shift_y_for_tss) = finalize_fitted_and_residuals(
                    comp.x_orig,
                    comp.y_orig,
                    &mut core.coefficients,
                    core.shift_applied,
                    exact_shift,
                )?;
                (
                    core.rank,
                    core.coefficients,
                    core.xtx_pinv,
                    core.hat_diag,
                    fitted,
                    residuals,
                    shift_y_for_tss,
                )
            }
        } else {
            let intercept_col = comp
                .is_unweighted
                .then(|| exact_unit_intercept_column(comp.x_orig))
                .flatten();

            // Unweighted intercept-only OLS (`X = [1, ..., 1]^T`): reuse exact TwoSum mean & residuals
            // so constant vectors (e.g. `[1, 1, 1]`) never emit spurious ~1e-16 QR residuals.
            if comp.is_unweighted && p == 1 && intercept_col == Some(0) {
                intercept_only_p1 = true;
                if n <= 1 {
                    return Err(SoError::InsufficientObservations {
                        context: "linear regression residual degrees of freedom".to_owned(),
                        required: 2,
                        actual: n,
                    });
                }
                let parts = accurate_mean_and_residuals(comp.y_orig)?;
                let mu = parts.mean;
                let residuals = parts.residuals;
                let inv_n = 1.0 / (n as f64);
                let xtx_pinv = Mat::from_fn(1, 1, |_, _| inv_n);
                let hat_diag = vec![inv_n; n];
                let fitted = vec![mu; n];
                (
                    1usize,
                    vec![mu],
                    xtx_pinv,
                    hat_diag,
                    fitted,
                    residuals,
                    None,
                )
            } else {
                let exact_shift = intercept_col.and_then(|j0| {
                    select_exact_response_shift(comp.y_orig).map(|(s, ys)| (j0, s, ys))
                });
                let y_solve_candidate = exact_shift
                    .as_ref()
                    .map_or(comp.y_eff, |(_, _, ys)| ys.as_slice());

                let mut core = if let Some((coeffs, xtx_inv, Some(hat))) =
                    try_equilibrated_cholesky_ls(comp.x_eff, y_solve_candidate, true)?
                {
                    LinearCoreSolution {
                        rank: p,
                        coefficients: coeffs,
                        xtx_pinv: xtx_inv,
                        hat_diag: hat,
                        shift_applied: exact_shift.is_some(),
                    }
                } else {
                    solve_linear_fit_qr_fallback(
                        comp.x_eff,
                        comp.y_eff,
                        y_solve_candidate,
                        exact_shift.is_some(),
                    )?
                };

                let (fitted, residuals, shift_y_for_tss) = finalize_fitted_and_residuals(
                    comp.x_orig,
                    comp.y_orig,
                    &mut core.coefficients,
                    core.shift_applied,
                    exact_shift,
                )?;

                (
                    core.rank,
                    core.coefficients,
                    core.xtx_pinv,
                    core.hat_diag,
                    fitted,
                    residuals,
                    shift_y_for_tss,
                )
            }
        };

    let n_active = comp
        .weights
        .as_ref()
        .map_or(n, |w| w.iter().filter(|&&wi| wi > 0.0).count());
    let nf = comp.n_eff;
    let rf = rank as f64;
    if nf <= rf {
        return Err(SoError::InsufficientObservations {
            context: "linear regression residual degrees of freedom".to_owned(),
            required: rank + 1,
            actual: nf as usize,
        });
    }

    let resid_eff_storage = if comp.is_unweighted {
        None
    } else {
        let fitted_eff = mat_vec_mul(comp.x_eff, &coefficients)?;
        Some(
            comp.y_eff
                .iter()
                .zip(fitted_eff.iter())
                .map(|(&yi, &fi)| yi - fi)
                .collect::<Vec<f64>>(),
        )
    };
    let resid_eff: &[f64] = resid_eff_storage.as_deref().unwrap_or(&residuals);
    let rss_eq: f64 = if let Some(r) = precomputed_rss {
        r
    } else {
        sum_sq_slice(resid_eff)
    };
    if !rss_eq.is_finite() {
        return Err(SoError::NumericalInstability(
            "linear regression residual sum of squares overflowed finite precision".to_owned(),
        ));
    }

    let has_intercept = if let Some(h) = has_intercept_pre {
        h
    } else if let Some(w) = &comp.weights {
        crate::utils::has_constant_column_active(comp.x_orig, w)
    } else {
        has_constant_column(comp.x_orig)
    };
    let df_resid = nf - rf;
    let df_model = if has_intercept {
        (rf - 1.0).max(0.0)
    } else {
        rf
    };

    let tss_eq: f64 = if has_intercept {
        if let Some(w) = &comp.weights {
            let w_sum: f64 = w.iter().sum();
            let y_bar: f64 = w
                .iter()
                .zip(comp.y_orig.iter())
                .map(|(&wi, &yi)| wi * yi)
                .sum::<f64>()
                / w_sum;
            w.iter()
                .zip(comp.y_orig.iter())
                .map(|(&wi, &yi)| wi * (yi - y_bar).powi(2))
                .sum()
        } else if intercept_only_p1 {
            rss_eq
        } else {
            let y_tss = shift_y_for_tss.as_deref().unwrap_or(comp.y_eff);
            centered_tss_slice(y_tss, nf)
        }
    } else {
        sum_sq_slice(comp.y_eff)
    };

    if !tss_eq.is_finite() {
        return Err(SoError::NumericalInstability(
            "linear regression total sum of squares overflowed finite precision".to_owned(),
        ));
    }

    let ess_eq = (tss_eq - rss_eq).max(0.0_f64);
    let r_squared = if tss_eq > 0.0 {
        (1.0 - rss_eq / tss_eq).clamp(0.0, 1.0)
    } else if rss_eq == 0.0 {
        1.0
    } else {
        0.0
    };
    let adj_r_squared = if has_intercept {
        if df_resid > 0.0 && nf > 1.0 {
            1.0 - (1.0 - r_squared) * ((nf - 1.0) / df_resid)
        } else {
            r_squared
        }
    } else if df_resid > 0.0 {
        1.0 - (1.0 - r_squared) * (nf / df_resid)
    } else {
        r_squared
    };

    let sigma2_eq = rss_eq / df_resid;
    let sigma_eq = sigma2_eq.sqrt();

    let (f_statistic, f_p_value) = if df_model > 0.0 && sigma2_eq > 0.0 {
        let f_stat = (ess_eq / df_model) / sigma2_eq;
        let p_val = FisherF::new(df_model, df_resid)?.sf(f_stat).clamp(0.0, 1.0);
        (f_stat, p_val)
    } else if df_model > 0.0 && ess_eq > 0.0 {
        (f64::INFINITY, 0.0)
    } else {
        (0.0, 1.0)
    };

    // Scale RSS / TSS / sigma according to ADR-005 weight semantics.
    let (rss, tss, ess, sigma) = match comp.weight_kind {
        WeightKind::Uniform | WeightKind::Frequency => (rss_eq, tss_eq, ess_eq, sigma_eq),
        WeightKind::Analytic => {
            let rss_raw = rss_eq * comp.weight_scale;
            let tss_raw = tss_eq * comp.weight_scale;
            let ess_raw = (tss_raw - rss_raw).max(0.0);
            let sig_raw = sigma_eq * comp.weight_scale.sqrt();
            (rss_raw, tss_raw, ess_raw, sig_raw)
        }
        WeightKind::Sampling => {
            // Horvitz-Thompson / Hajek normalized superpopulation variance: w_tilde_i = w_i * n_act / W_1.
            let w_sum: f64 = comp.weights.as_ref().map_or(nf, |w| w.iter().sum::<f64>());
            let norm_factor = nf / w_sum;
            let rss_pw = rss_eq * norm_factor;
            let tss_pw = tss_eq * norm_factor;
            let ess_pw = (tss_pw - rss_pw).max(0.0);
            let sig_pw = (rss_pw / df_resid).max(0.0).sqrt();
            (rss_pw, tss_pw, ess_pw, sig_pw)
        }
    };

    // Convert aggregated leverage to unit leverage for Frequency weights and zero inactive rows.
    let mut hat_diag = hat_diag;
    if let Some(w) = comp.weights.as_deref() {
        for (h, &wi) in hat_diag.iter_mut().zip(w.iter()) {
            if wi == 0.0 {
                *h = 0.0;
            } else if comp.weight_kind == WeightKind::Frequency {
                *h /= wi;
            }
        }
    }

    // Compute covariance (enforcing Sampling refusal on Homoskedastic and full ADR-005 matrix).
    let (vcov, vcov_kind) = if let Some(req) = comp.vcov_request {
        let mut req_eff = req.clone();
        if req_eff.hat_diag.is_none() {
            req_eff.hat_diag = Some(&hat_diag);
        }
        if req_eff.sigma2.is_none() {
            req_eff.sigma2 = Some(sigma2_eq);
        }
        if req_eff.df_resid <= 0.0 {
            req_eff.df_resid = df_resid;
        }
        req_eff.weight_kind = comp.weight_kind;
        req_eff.weights = comp.weights.as_deref();
        req_eff.has_interior_omission = req_eff.has_interior_omission || comp.has_interior_omission;

        let scores = Mat::from_fn(n, p, |i, j| {
            let wi = comp.weights.as_ref().map_or(1.0, |w| w[i]);
            wi * comp.x_orig[(i, j)] * residuals[i]
        });
        let v = compute_sandwich_vcov(xtx_pinv.as_ref(), scores.as_ref(), &req_eff)?;
        (v, req.kind)
    } else {
        if comp.weight_kind == WeightKind::Sampling {
            return Err(SoError::InvalidInput(
                "Weights::Sampling (pweight) does not support VcovKind::Homoskedastic; specify a sandwich covariance estimator (HC0, HC1, Clustered, DriscollKraay, or Bootstrap)"
                    .to_owned(),
            ));
        }
        let mut v = Mat::from_fn(p, p, |i, j| sigma2_eq * xtx_pinv[(i, j)]);
        symmetrize(&mut v)?;
        (v, VcovKind::Homoskedastic)
    };

    let std_errors = std_errors_from_vcov(vcov.as_ref());
    let alpha = 0.05;
    let (t_values, p_values, conf_int) = t_inference(&coefficients, &std_errors, df_resid, alpha)?;

    // Influence diagnostics: Cook's distance, externally studentized residuals, DFFITS.
    let mut cooks_distance = vec![0.0_f64; n];
    let mut studentized_residuals = vec![0.0_f64; n];
    let mut dffits = vec![0.0_f64; n];

    let influence_ctx = InfluenceCtx {
        rf_sigma2: rf * sigma2_eq,
        sigma2: sigma2_eq,
        sigma: sigma_eq,
        rss: rss_eq,
        df_resid,
        df_m1: df_resid - 1.0,
    };
    // Under Frequency weights, deleting one replicated unit observation uses unit residual e_i
    // and unit leverage h_{i,unit}; under Analytic/Sampling, weighted residual sqrt(w_i) e_i.
    let inf_resid: &[f64] = if comp.weight_kind == WeightKind::Frequency {
        &residuals
    } else {
        resid_eff
    };
    let par_influence = n >= OLS_INFLUENCE_PAR_MIN_ROWS
        && get_global_parallelism() != Par::Seq
        && rayon::current_num_threads() > 1;
    if let Some(w) = comp.weights.as_deref() {
        if par_influence {
            const INF_CHUNK: usize = 4_096;
            hat_diag
                .par_chunks_mut(INF_CHUNK)
                .zip(inf_resid.par_chunks(INF_CHUNK))
                .zip(w.par_chunks(INF_CHUNK))
                .zip(cooks_distance.par_chunks_mut(INF_CHUNK))
                .zip(studentized_residuals.par_chunks_mut(INF_CHUNK))
                .zip(dffits.par_chunks_mut(INF_CHUNK))
                .for_each(|(((((hs, rs), ws), cs), ss), ds)| {
                    fill_influence_weighted(&influence_ctx, hs, rs, ws, cs, ss, ds);
                });
        } else {
            fill_influence_weighted(
                &influence_ctx,
                &mut hat_diag,
                inf_resid,
                w,
                &mut cooks_distance,
                &mut studentized_residuals,
                &mut dffits,
            );
        }
    } else if par_influence {
        const INF_CHUNK: usize = 4_096;
        hat_diag
            .par_chunks(INF_CHUNK)
            .zip(inf_resid.par_chunks(INF_CHUNK))
            .zip(cooks_distance.par_chunks_mut(INF_CHUNK))
            .zip(studentized_residuals.par_chunks_mut(INF_CHUNK))
            .zip(dffits.par_chunks_mut(INF_CHUNK))
            .for_each(|((((hs, rs), cs), ss), ds)| {
                fill_influence_unweighted(&influence_ctx, hs, rs, cs, ss, ds);
            });
    } else {
        fill_influence_unweighted(
            &influence_ctx,
            &hat_diag,
            inf_resid,
            &mut cooks_distance,
            &mut studentized_residuals,
            &mut dffits,
        );
    }

    let vif = if let Some(w_eq) = comp.weights.as_deref() {
        let xtx_inv_opt = (rank == p).then_some(xtx_pinv.as_ref());
        compute_vif_weighted(comp.x_orig, w_eq, xtx_inv_opt, has_intercept)?
    } else {
        let xtx_inv_opt = (comp.is_unweighted && rank == p).then_some(xtx_pinv.as_ref());
        compute_vif(
            comp.x_orig,
            xtx_inv_opt,
            has_intercept,
            col_vif_pre.as_ref(),
        )?
    };

    let (log_likelihood, aic, bic) = match comp.weight_kind {
        WeightKind::Sampling => (f64::NAN, f64::NAN, f64::NAN),
        WeightKind::Frequency => {
            let rss_per_n = (rss_eq / nf).max(1e-300);
            let ll = -nf * HALF_LN_2PI - 0.5 * nf * (1.0 + rss_per_n.ln());
            (ll, -2.0 * ll + 2.0 * rf, -2.0 * ll + nf.ln() * rf)
        }
        WeightKind::Analytic | WeightKind::Uniform => {
            let rss_per_n = (rss_eq / nf).max(1e-300);
            let ll = -nf * HALF_LN_2PI - 0.5 * nf * (1.0 + rss_per_n.ln()) + comp.log_lik_adjust;
            (ll, -2.0 * ll + 2.0 * rf, -2.0 * ll + nf.ln() * rf)
        }
    };

    let whitened_scores = if !comp.is_unweighted && comp.weights.is_none() {
        Some(Mat::from_fn(n, p, |i, j| comp.x_eff[(i, j)] * resid_eff[i]))
    } else {
        None
    };

    Ok(LinearFit {
        coefficients,
        vcov,
        vcov_kind,
        std_errors,
        t_values,
        p_values,
        conf_int,
        fitted,
        residuals,
        hat_diag,
        cooks_distance,
        dffits,
        studentized_residuals,
        vif,
        rss,
        tss,
        ess,
        r_squared,
        adj_r_squared,
        f_statistic,
        f_p_value,
        log_likelihood,
        aic,
        bic,
        sigma,
        df_model,
        df_resid,
        rank,
        n_obs: n,
        n_obs_raw: comp.n_obs_raw,
        n_active,
        n_eff: nf,
        weight_kind: comp.weight_kind,
        has_interior_omission: comp.has_interior_omission,
        col_names: comp.col_names,
        encoding: comp.encoding,
        xtx_pinv,
        weights: comp.weights,
        weight_scale: comp.weight_scale,
        rss_eq,
        sigma2_eq,
        whitened_scores,
        alpha,
    })
}

/// Ordinary Least Squares (OLS) estimator backed by column-pivoted QR (`ColPivQrSolver`).
#[derive(Debug, Clone, Copy, Default)]
pub struct OlsModel;

impl OlsModel {
    /// Fit OLS on design matrix `x` ($n \times p$) and response vector `y` (length $n$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero-rank design, or
    /// insufficient observations ($n \le \operatorname{rank}(X)$).
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], col_names: Option<&[String]>) -> SoResult<LinearFit> {
        let n = x.nrows();
        let p = x.ncols();
        if n == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::fit: design matrix must be non-empty, got {n}x{p}"
            )));
        }
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::fit response y".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        if p < 2 || n < 4 * p {
            validate_finite_mat("x", x)?;
            validate_finite_slice("y", y)?;
            let names = resolve_col_names(p, col_names)?;
            return assemble_linear_fit(LinearFitComponents {
                x_orig: x,
                y_orig: y,
                x_eff: x,
                y_eff: y,
                is_unweighted: true,
                col_names: names,
                weights: None,
                weight_kind: WeightKind::Uniform,
                weight_scale: 1.0,
                n_obs_raw: n,
                n_eff: n as f64,
                has_interior_omission: false,
                vcov_request: None,
                log_lik_adjust: 0.0,
                encoding: None,
            });
        }
        let pass1 = prepare_ols_pass1(x, y)?;
        let names = resolve_col_names(p, col_names)?;
        assemble_linear_fit_with_pass1(
            LinearFitComponents {
                x_orig: x,
                y_orig: y,
                x_eff: x,
                y_eff: y,
                is_unweighted: true,
                col_names: names,
                weights: None,
                weight_kind: WeightKind::Uniform,
                weight_scale: 1.0,
                n_obs_raw: n,
                n_eff: n as f64,
                has_interior_omission: false,
                vcov_request: None,
                log_lik_adjust: 0.0,
                encoding: None,
            },
            Some(pass1),
        )
    }

    /// Fit linear regression with typed observation [`Weights`], explicit [`MissingPolicy`]
    /// (`Raise` or `Omit`; `Propagate` is rejected), and optional covariance request [`VcovRequest`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf` under any policy, invalid weights,
    /// incompatible `Weights × VcovKind` combinations (e.g., `Sampling + Homoskedastic`), or
    /// insufficient residual degrees of freedom.
    pub fn fit_with_options(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: &Weights,
        missing: MissingPolicy,
        vcov: Option<&VcovRequest<'_>>,
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        missing.validate_for_estimation("OlsModel::fit_with_options")?;
        let n_raw = x.nrows();
        let p = x.ncols();
        if n_raw == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::fit_with_options: design matrix must be non-empty, got {n_raw}x{p}"
            )));
        }
        if y.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::fit_with_options response y".to_owned(),
                expected: n_raw,
                actual: y.len(),
            });
        }
        if let Some(w_raw) = weights.as_slice()
            && w_raw.len() != n_raw
        {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::fit_with_options weights".to_owned(),
                expected: n_raw,
                actual: w_raw.len(),
            });
        }
        validate_vcov_cluster_len(vcov, n_raw)?;
        let names = resolve_col_names(p, col_names)?;

        if missing == MissingPolicy::Raise {
            validate_finite_mat("x", x)?;
            validate_finite_slice("y", y)?;
            return fit_weighted_retained(x, y, weights, n_raw, false, vcov, names, None);
        }

        // MissingPolicy::Omit: scan y, all columns of X, and weights unconditionally for ±Inf
        // and omit NaN rows listwise before re-validating weights and fitting.
        let x_cols: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
            .collect();
        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 2);
        scan_cols.push(("y", y));
        for col in &x_cols {
            scan_cols.push(("x", col.as_slice()));
        }
        if let Some(w_raw) = weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        let kept_rows = missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let has_interior = MissingPolicy::has_interior_omission(&kept_rows);
        let weights_kept = weights.select_rows(&kept_rows)?;

        if kept_rows.len() == n_raw {
            return fit_weighted_retained(x, y, &weights_kept, n_raw, false, vcov, names, None);
        }

        let n_ret = kept_rows.len();
        let x_sub = Mat::from_fn(n_ret, p, |r, j| x[(kept_rows[r], j)]);
        let y_sub: Vec<f64> = kept_rows.iter().map(|&i| y[i]).collect();
        fit_weighted_retained_with_sliced_vcov(
            x_sub.as_ref(),
            &y_sub,
            &weights_kept,
            n_raw,
            has_interior,
            &kept_rows,
            vcov,
            names,
            None,
        )
    }

    /// Parse a Wilkinson–Rogers `formula`, materialize it against `table`, and fit OLS.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, formula syntax/materialization errors,
    /// missing LHS response, or regression estimation errors.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        missing: MissingPolicy,
    ) -> SoResult<LinearFit> {
        Self::fit_formula_weighted(formula, table, &Weights::Uniform, missing, None)
    }

    /// Parse a Wilkinson–Rogers `formula`, atomically listwise-align formula terms and typed
    /// `weights` via [`Formula::materialize_with_aux`], and fit linear regression.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf` in formula or weights,
    /// invalid/all-zero retained weights, incompatible `Weights × VcovKind`, or estimation errors.
    pub fn fit_formula_weighted(
        formula: &str,
        table: &TableView<'_>,
        weights: &Weights,
        missing: MissingPolicy,
        vcov: Option<&VcovRequest<'_>>,
    ) -> SoResult<LinearFit> {
        missing.validate_for_estimation("OlsModel::fit_formula")?;
        let n_raw = table.nrows();
        if let Some(w_raw) = weights.as_slice()
            && w_raw.len() != n_raw
        {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::fit_formula weights".to_owned(),
                expected: n_raw,
                actual: w_raw.len(),
            });
        }
        validate_vcov_cluster_len(vcov, n_raw)?;

        let parsed = Formula::parse(formula)?;
        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        let dm = parsed.materialize_with_aux(table, missing, &aux_numeric, &[])?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::fit_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let y = col_to_vec(y_col.as_ref());
        let has_interior = dm.has_interior_omission();
        let weights_kept = weights.select_rows(&dm.kept_rows)?;

        if dm.kept_rows.len() == n_raw {
            fit_weighted_retained(
                dm.x.as_ref(),
                &y,
                &weights_kept,
                n_raw,
                has_interior,
                vcov,
                dm.col_names,
                Some(dm.encoding),
            )
        } else {
            fit_weighted_retained_with_sliced_vcov(
                dm.x.as_ref(),
                &y,
                &weights_kept,
                n_raw,
                has_interior,
                &dm.kept_rows,
                vcov,
                dm.col_names,
                Some(dm.encoding),
            )
        }
    }

    /// Estimate a single full-column-rank OLS coefficient and its root-aligned signed
    /// unit contributions $c_i = e_j^\top (X^\top X)^{-1} x_i e_i$ as an [`Estimate`].
    ///
    /// Uses a single factorization (condition-guarded equilibrated Cholesky with automatic
    /// [`ColPivQrSolver`] fallback), requires full column rank ($r = p$) and $m > p$,
    /// and checks target-specific leave-one-cluster-out estimability when `rows` carries
    /// cluster labels (deferring any CR0 restriction until CR0 inference is requested so
    /// point estimates and HC0 remain valid).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != rows.len()` or
    /// `y.len() != x.nrows()`, [`SoError::InvalidInput`] if `column_index >= x.ncols()`,
    /// [`SoError::InsufficientObservations`] if `x.nrows() <= x.ncols()`,
    /// [`SoError::SingularMatrix`] if `x` is rank-deficient, [`SoError::NonFiniteInput`]
    /// on non-finite entries, or [`SoError::NumericalInstability`] on overflow, nonzero
    /// contribution underflow, or unrepresentable intercept point precision.
    ///
    /// Leave-one-cluster-out CR0 estimability failures (whether structural single-cluster
    /// dependence or numerical rank ambiguity) are deferred onto leaf provenance and reported
    /// only when CR0 inference or explanation is requested, keeping point values and HC0 intact.
    pub fn estimate(
        rows: &Rows,
        x: MatRef<'_, f64>,
        y: &[f64],
        column_index: usize,
    ) -> SoResult<Estimate> {
        let label = format!("ols[{column_index}]");
        solve_ols_estimate(rows, x, y, column_index, &label)
    }

    /// Materialize a raw-numeric Wilkinson–Rogers `formula` once against `table` under
    /// [`MissingPolicy::Raise`], compose `kept_rows` onto `rows`, and return the selected
    /// `term` coefficient as an [`Estimate`].
    ///
    /// The first slice supports only two-sided raw numeric predictor formulas with optional
    /// intercept (no absorbed fixed effects, IV blocks, random effects, offsets, `.` wildcards,
    /// interactions, categorical predictors, or formula transforms). Callers carrying an
    /// explicit unit-ID column should validate row alignment with [`Rows::verify_table_ids`]
    /// before invoking this method.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `table.nrows() != rows.len()`,
    /// [`SoError::FormulaError`] on syntax errors or missing LHS response,
    /// [`SoError::UnsupportedOperation`] on formula features outside the first raw-numeric
    /// slice, [`SoError::InvalidInput`] if `term` does not uniquely match a design column,
    /// or propagates estimation errors from [`OlsModel::estimate`].
    pub fn estimate_formula(
        rows: &Rows,
        table: &TableView<'_>,
        formula: &str,
        term: &str,
    ) -> SoResult<Estimate> {
        if table.nrows() != rows.len() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::estimate_formula table rows".to_owned(),
                expected: rows.len(),
                actual: table.nrows(),
            });
        }

        let parsed = Formula::parse(formula)?;
        validate_raw_numeric_ols_formula("OlsModel::estimate_formula", &parsed, table)?;

        let dm = parsed.materialize(table, MissingPolicy::Raise)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::estimate_formula requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        let kept_rows = rows.select_local_indices(&dm.kept_rows)?;

        let mut matched_idx = None;
        for (idx, col_name) in dm.col_names.iter().enumerate() {
            if col_name == term {
                if matched_idx.is_some() {
                    return Err(SoError::InvalidInput(format!(
                        "OlsModel::estimate_formula: term `{term}` matched multiple design columns"
                    )));
                }
                matched_idx = Some(idx);
            }
        }
        let Some(column_index) = matched_idx else {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::estimate_formula: term `{term}` not found in design columns {:?}",
                dm.col_names
            )));
        };

        let y = col_to_vec(y_col.as_ref());
        let label = format!("ols[{term}]");
        solve_ols_estimate(&kept_rows, dm.x.as_ref(), &y, column_index, &label)
    }

    /// Fit a Rayon-parallel paired pairs/cluster-pairs/block bootstrap over all $p$ OLS
    /// coefficients bound to `plan`, returning a [`BootstrapJointEstimate`].
    ///
    /// - Across all four [`ResamplingScheme`] variants (`IidUnits`, `OneWayCluster`, `TimeBlock`,
    ///   and `PanelTimeBlock`), each replicate uses normalized frequency-multiplicity WLS
    ///   ($\widetilde{X}_{k,j} = \sqrt{m_{i_k} / M^{*(b)}} X_{i_k,j}$,
    ///   $\widetilde{y}_k = \sqrt{m_{i_k} / M^{*(b)}} y_{i_k}$) solved via exact power-of-two
    ///   column-equilibrated [`ColPivQrSolver`] with extreme-response rescaling and exact
    ///   response shifting when an all-ones intercept column is present, guaranteeing algebraic
    ///   equivalence to expanded-row OLS, panel row-permutation invariance, overflow immunity
    ///   near `f64::MAX`, and exact location-shift equivariance under unbalanced clusters/panels
    ///   while keeping per-replicate cost bounded by $O(n_{\text{active}} p^2) \le O(m p^2)$.
    /// - Computes exact $O(m p^2)$ centered Sherman–Morrison LOO jackknife deltas (with direct
    ///   high-leverage fallback) for `IidUnits` and parallel centered LOCO jackknife deltas for
    ///   `OneWayCluster` ($G \ge 3$), preventing large-offset absorption and enabling paired
    ///   BCa composition via `.component(j)` and `.contrast(&c)`.
    /// - Never silently drops singular or rank-deficient replicates: fails deterministically
    ///   with total failed count and smallest failing replicate index $b_{\min}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != plan.n_units()` or
    /// `y.len() != x.nrows()`, [`SoError::InsufficientObservations`] if `x.nrows() <= x.ncols()`,
    /// [`SoError::NonFiniteInput`] on non-finite inputs, [`SoError::SingularMatrix`] if the
    /// full-sample design or any bootstrap replicate is rank-deficient, or
    /// [`SoError::NumericalInstability`] on non-finite coefficients.
    pub fn bootstrap_with_plan(
        x: MatRef<'_, f64>,
        y: &[f64],
        plan: &ResamplingPlan,
    ) -> SoResult<BootstrapJointEstimate> {
        let (m, p) = validate_xy("OlsModel::bootstrap_with_plan", x, y)?;
        if m != plan.n_units() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::bootstrap_with_plan rows".to_owned(),
                expected: plan.n_units(),
                actual: m,
            });
        }
        if m <= p {
            return Err(SoError::InsufficientObservations {
                context: "OlsModel::bootstrap_with_plan residual degrees of freedom".to_owned(),
                required: p + 1,
                actual: m,
            });
        }

        // Exact 0-ULP response shift when an exact all-ones intercept column is present:
        // solves full sample, replicates, and LOO/LOCO deltas in shifted O(1) response space
        // so large location offsets (e.g. 1e13 + noise) never degrade conditioning or absorb deltas.
        let shift_info = exact_unit_intercept_column(x).and_then(|j0| {
            select_exact_response_shift(y).map(|(shift, y_shifted)| (j0, shift, y_shifted))
        });
        let (y_work, shift_restore): (&[f64], Option<(usize, f64)>) = match &shift_info {
            Some((j0, shift, y_shifted)) => (y_shifted.as_slice(), Some((*j0, *shift))),
            None => (y, None),
        };

        // Factor full-sample design once via exact power-of-two equilibrated ColPivQrSolver.
        let full_factor = solve_ols_full_rank_equilibrated_parts(
            x,
            y_work,
            m,
            "OlsModel::bootstrap_with_plan full sample",
        )?;
        let mut estimates = full_factor.beta.clone();
        if let Some((j0, shift)) = shift_restore {
            let restored = estimates[j0] + shift;
            if !restored.is_finite() {
                return Err(SoError::NumericalInstability(
                    "OlsModel::bootstrap_with_plan: restored shifted intercept overflowed"
                        .to_owned(),
                ));
            }
            estimates[j0] = restored;
        }

        let n_boot = plan.n_replicates();
        let scheme = plan.scheme();

        let cluster_gram = if scheme == ResamplingScheme::OneWayCluster
            && let Some(g) = plan.n_clusters()
            && g.saturating_mul(p) < m
            && g.saturating_mul(p).saturating_mul(p) <= 2_000_000
        {
            try_build_cluster_gram(x, y_work, plan, g, &full_factor.scales)?
        } else {
            None
        };

        let reps_flat = if let Some(ref cg) = cluster_gram {
            bootstrap_with_plan_cluster_gram_replicates(
                x,
                y_work,
                plan,
                cg,
                &full_factor.scales,
                shift_restore,
            )?
        } else {
            bootstrap_with_plan_qr_replicates(x, y_work, plan, n_boot, shift_restore)?
        };

        // Exact centered LOO (IidUnits) or LOCO (OneWayCluster, G >= 3) jackknife deltas
        // computed in working (shifted) space so constant shifts cancel identically.
        let jackknife_deltas = match scheme {
            ResamplingScheme::IidUnits => compute_ols_loo_jackknife_deltas(x, y_work, &full_factor),
            ResamplingScheme::OneWayCluster => {
                if let Some(g) = plan.jackknife_units() {
                    if let Some(ref cg) = cluster_gram {
                        compute_ols_loco_jackknife_deltas_gram(x, y_work, plan, g, cg, &full_factor)
                    } else {
                        compute_ols_loco_jackknife_deltas(x, y_work, plan, g, &full_factor.beta)
                    }
                } else {
                    None
                }
            }
            ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
        };

        BootstrapJointEstimate::from_replicates_with_deltas(
            plan.clone(),
            estimates,
            reps_flat,
            jackknife_deltas,
            None,
        )
    }

    /// Fit a paired pairs/cluster-pairs/block bootstrap for a single raw-numeric OLS formula
    /// coefficient `term` bound to `plan`, returning a [`BootstrapEstimate`].
    ///
    /// Enforces the exact same raw-numeric OLS formula contract as
    /// [`OlsModel::estimate_formula`] (explicitly rejecting `offset(...)`, absorbed fixed
    /// effects, IV, random effects, interactions, categorical predictors, `.` wildcards, and
    /// formula transforms such as `scale`, `center`, `poly`, `bs`, `ns` whose sample-dependent
    /// preprocessing would otherwise freeze full-sample statistics across bootstrap worlds).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `table.nrows() != plan.n_units()` or
    /// materialized rows do not match `plan.n_units()`, [`SoError::FormulaError`] on syntax
    /// errors or missing LHS response, [`SoError::UnsupportedOperation`] on formula features
    /// outside the raw-numeric OLS subset, [`SoError::InvalidInput`] if `term` does not
    /// uniquely match a design column, or propagates estimation errors from
    /// [`OlsModel::bootstrap_with_plan`].
    pub fn bootstrap_formula_with_plan(
        table: &TableView<'_>,
        formula: &str,
        term: &str,
        plan: &ResamplingPlan,
    ) -> SoResult<BootstrapEstimate> {
        if table.nrows() != plan.n_units() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::bootstrap_formula_with_plan table rows".to_owned(),
                expected: plan.n_units(),
                actual: table.nrows(),
            });
        }

        let parsed = Formula::parse(formula)?;
        validate_raw_numeric_ols_formula("OlsModel::bootstrap_formula_with_plan", &parsed, table)?;

        let dm = parsed.materialize(table, MissingPolicy::Raise)?;
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::FormulaError(
                "OlsModel::bootstrap_formula_with_plan requires a two-sided formula with a response variable"
                    .to_owned(),
            )
        })?;
        if dm.kept_rows.len() != plan.n_units() {
            return Err(SoError::DimensionMismatch {
                context: "OlsModel::bootstrap_formula_with_plan materialized rows".to_owned(),
                expected: plan.n_units(),
                actual: dm.kept_rows.len(),
            });
        }

        let mut matched_idx = None;
        for (idx, col_name) in dm.col_names.iter().enumerate() {
            if col_name == term {
                if matched_idx.is_some() {
                    return Err(SoError::InvalidInput(format!(
                        "OlsModel::bootstrap_formula_with_plan: term `{term}` matched multiple design columns"
                    )));
                }
                matched_idx = Some(idx);
            }
        }
        let Some(column_index) = matched_idx else {
            return Err(SoError::InvalidInput(format!(
                "OlsModel::bootstrap_formula_with_plan: term `{term}` not found in design columns {:?}",
                dm.col_names
            )));
        };

        let y = col_to_vec(y_col.as_ref());
        let joint = Self::bootstrap_with_plan(dm.x.as_ref(), &y, plan)?;
        joint.component(column_index)
    }
}

struct EquilibratedOlsFactor {
    qr: ColPivQrSolver,
    scales: Vec<f64>,
    beta: Vec<f64>,
    beta_eq: Vec<f64>,
    y_scale: f64,
}

/// Precomputed power-of-two equilibrated per-cluster Gram sufficient statistics
/// $(X_c^\top X_c, X_c^\top y_c)$ in row-major packed lower-triangular layout.
struct ClusterGramPrecomp {
    g: usize,
    p: usize,
    p_sym: usize,
    y_max: f64,
    y_gram_scale: f64,
    cluster_grams: Vec<f64>,
    cluster_xty: Vec<f64>,
    s_xx_packed: Vec<f64>,
    s_xy: Vec<f64>,
}

/// Precompute power-of-two equilibrated per-cluster sufficient statistics and gate on
/// full-sample spectral condition number ($\kappa_2(\tilde{X}) \le 10^5$).
fn try_build_cluster_gram(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    g: usize,
    scales: &[f64],
) -> SoResult<Option<ClusterGramPrecomp>> {
    let p = x.ncols();
    let p_sym = p * (p + 1) / 2;
    let y_max = inf_norm(y_work);
    let y_gram_scale = if y_max == 0.0 { 1.0 } else { pow2_floor(y_max) };
    if !y_gram_scale.is_finite() || y_gram_scale <= 0.0 {
        return Ok(None);
    }

    let mut cluster_grams = vec![0.0_f64; g * p_sym];
    let mut cluster_xty = vec![0.0_f64; g * p];
    let mut s_xx_packed = vec![0.0_f64; p_sym];
    let mut s_xy = vec![0.0_f64; p];
    let mut x_row = vec![0.0_f64; p];

    for c in 0..g {
        let Some(members) = plan.cluster_members(c) else {
            return Ok(None);
        };
        let g_slice = &mut cluster_grams[c * p_sym..(c + 1) * p_sym];
        let xty_slice = &mut cluster_xty[c * p..(c + 1) * p];
        for &row in members {
            for j in 0..p {
                x_row[j] = x[(row, j)] / scales[j];
            }
            let yi = y_work[row] / y_gram_scale;
            let mut idx = 0usize;
            for r in 0..p {
                let xr = x_row[r];
                xty_slice[r] += xr * yi;
                for &x_col in &x_row[..=r] {
                    g_slice[idx] += xr * x_col;
                    idx += 1;
                }
            }
        }
        for idx in 0..p_sym {
            s_xx_packed[idx] += g_slice[idx];
        }
        for r in 0..p {
            s_xy[r] += xty_slice[r];
        }
    }

    let mut s_xx_mat = Mat::<f64>::zeros(p, p);
    let mut idx = 0usize;
    for r in 0..p {
        for col in 0..=r {
            let v = s_xx_packed[idx];
            if !v.is_finite() {
                return Ok(None);
            }
            s_xx_mat[(r, col)] = v;
            s_xx_mat[(col, r)] = v;
            idx += 1;
        }
    }
    if !s_xy.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }

    let Ok(evs) = SymEigSolver::eigenvalues_only(s_xx_mat.as_ref()) else {
        return Ok(None);
    };
    if evs.len() != p
        || !evs[0].is_finite()
        || !evs[p - 1].is_finite()
        || evs[p - 1] <= 0.0
        || evs[0] < 1.0e-10 * evs[p - 1]
    {
        return Ok(None);
    }

    Ok(Some(ClusterGramPrecomp {
        g,
        p,
        p_sym,
        y_max,
        y_gram_scale,
        cluster_grams,
        cluster_xty,
        s_xx_packed,
        s_xy,
    }))
}

/// Check that a packed lower-triangular Cholesky factor `chol_packed` has strictly positive
/// finite diagonal entries with condition bound `l_min >= 1e-5 * l_max`.
#[inline]
fn packed_chol_is_well_conditioned(p: usize, chol_packed: &[f64]) -> bool {
    let mut l_min = f64::INFINITY;
    let mut l_max = 0.0_f64;
    for j in 0..p {
        let diag = chol_packed[j * (j + 1) / 2 + j];
        if !diag.is_finite() || diag <= 0.0 {
            return false;
        }
        if diag < l_min {
            l_min = diag;
        }
        if diag > l_max {
            l_max = diag;
        }
    }
    l_min.is_finite() && l_max.is_finite() && l_min > 0.0 && l_min >= 1.0e-5 * l_max
}

/// Exact QR fallback for a single `OneWayCluster` bootstrap replicate draw when its
/// packed Gram Cholesky is singular or ill-conditioned.
fn solve_ols_cluster_replicate_qr(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    cluster_counts: &[u32],
    total_obs: usize,
    n_active_rows: usize,
    shift_restore: Option<(usize, f64)>,
) -> SoResult<Vec<f64>> {
    let p = x.ncols();
    let total_obs_f = total_obs as f64;
    let mut x_w = Mat::<f64>::zeros(n_active_rows, p);
    let mut y_w = Vec::with_capacity(n_active_rows);
    let mut row_out = 0usize;
    for (c, &kc) in cluster_counts.iter().enumerate() {
        if kc == 0 {
            continue;
        }
        let Some(members) = plan.cluster_members(c) else {
            return Err(SoError::InvalidInput(
                "OlsModel::bootstrap_with_plan: invalid cluster index during QR fallback"
                    .to_owned(),
            ));
        };
        let sw = (f64::from(kc) / total_obs_f).sqrt();
        for &row_i in members {
            y_w.push(sw * y_work[row_i]);
            for j in 0..p {
                x_w[(row_out, j)] = sw * x[(row_i, j)];
            }
            row_out += 1;
        }
    }
    let mut beta = solve_ols_full_rank_equilibrated(
        x_w.as_ref(),
        &y_w,
        total_obs,
        "OlsModel::bootstrap_with_plan replicate",
    )?;
    if let Some((j0, shift)) = shift_restore {
        let restored = beta[j0] + shift;
        if !restored.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::bootstrap_with_plan: restored replicate intercept overflowed".to_owned(),
            ));
        }
        beta[j0] = restored;
    }
    Ok(beta)
}

/// Solve a single `OneWayCluster` bootstrap replicate `b` into `beta_out` (length `p`) using
/// precomputed cluster Grams, falling back to exact equilibrated QR on any singular or
/// ill-conditioned draw.
#[allow(
    clippy::too_many_arguments,
    reason = "reuses caller-owned scratch buffers across replicates for zero per-replicate allocations"
)]
fn eval_cluster_gram_replicate_into(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    cg: &ClusterGramPrecomp,
    scales: &[f64],
    shift_restore: Option<(usize, f64)>,
    b: usize,
    cluster_counts: &mut [u32],
    gram_b: &mut [f64],
    rhs_b: &mut [f64],
    beta_out: &mut [f64],
) -> SoResult<()> {
    let p = cg.p;
    let p_sym = cg.p_sym;
    let (total_obs, n_active_rows, _) =
        plan.draw_replicate_cluster_multiplicities(b, cluster_counts)?;
    if total_obs < p || n_active_rows < p {
        return Err(SoError::SingularMatrix(format!(
            "OlsModel::bootstrap_with_plan: resampled design has {n_active_rows} active row(s) < {p} predictor(s)"
        )));
    }

    gram_b.fill(0.0);
    rhs_b.fill(0.0);
    for (c, &kc) in cluster_counts.iter().enumerate() {
        if kc == 0 {
            continue;
        }
        let w_c = f64::from(kc);
        let g_slice = &cg.cluster_grams[c * p_sym..(c + 1) * p_sym];
        for (dst, &src) in gram_b.iter_mut().zip(g_slice.iter()) {
            *dst += w_c * src;
        }
        let xty_slice = &cg.cluster_xty[c * p..(c + 1) * p];
        for (dst, &src) in rhs_b.iter_mut().zip(xty_slice.iter()) {
            *dst += w_c * src;
        }
    }

    let chol_ok = cholesky_packed_lower_in_place(p, gram_b).is_ok()
        && packed_chol_is_well_conditioned(p, gram_b);
    if chol_ok
        && trsv_packed_lower_in_place(p, gram_b, rhs_b).is_ok()
        && trsv_packed_lower_t_in_place(p, gram_b, rhs_b).is_ok()
    {
        let mut unscale_ok = true;
        for j in 0..p {
            match unscale_coef(rhs_b[j], scales[j], cg.y_gram_scale) {
                Ok(v) => beta_out[j] = v,
                Err(_) => {
                    unscale_ok = false;
                    break;
                }
            }
        }
        if unscale_ok {
            if let Some((j0, shift)) = shift_restore {
                let restored = beta_out[j0] + shift;
                if !restored.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "OlsModel::bootstrap_with_plan: restored replicate intercept overflowed"
                            .to_owned(),
                    ));
                }
                beta_out[j0] = restored;
            }
            return Ok(());
        }
    }

    // Per-replicate exact QR fallback guarantees identical SingularMatrix detection and parity.
    let beta_qr = solve_ols_cluster_replicate_qr(
        x,
        y_work,
        plan,
        cluster_counts,
        total_obs,
        n_active_rows,
        shift_restore,
    )?;
    beta_out.copy_from_slice(&beta_qr);
    Ok(())
}

/// Format bootstrap replicate failure identically to `so_infer::collect_bootstrap_outcomes`.
fn wrap_bootstrap_failure(
    context: &str,
    total: usize,
    failed_count: usize,
    b_min: usize,
    first_err: SoError,
) -> SoError {
    let detail = format!(
        "{context}: {failed_count} of {total} bootstrap replicates failed (first at replicate {b_min}: {first_err})"
    );
    match first_err {
        SoError::SingularMatrix(_) => SoError::SingularMatrix(detail),
        SoError::InvalidInput(_) => SoError::InvalidInput(detail),
        SoError::UnsupportedOperation(_) => SoError::UnsupportedOperation(detail),
        SoError::InsufficientObservations {
            required, actual, ..
        } => SoError::InsufficientObservations {
            context: detail,
            required,
            actual,
        },
        _ => SoError::NumericalInstability(detail),
    }
}

/// Execute all `n_boot` `OneWayCluster` bootstrap replicates via Cluster-Gram sufficient
/// statistics, using a sequential zero-allocation loop below the Rayon dispatch threshold.
fn bootstrap_with_plan_cluster_gram_replicates(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    cg: &ClusterGramPrecomp,
    scales: &[f64],
    shift_restore: Option<(usize, f64)>,
) -> SoResult<Vec<f64>> {
    let n_boot = plan.n_replicates();
    let p = cg.p;
    let p_sym = cg.p_sym;
    let g = cg.g;
    let gram_work = n_boot.saturating_mul(g).saturating_mul(p_sym + p);
    let use_par = gram_work >= 250_000
        && get_global_parallelism() != Par::Seq
        && rayon::current_num_threads() > 1;

    if !use_par {
        let mut reps_flat = vec![0.0_f64; n_boot * p];
        let mut cluster_counts = vec![0_u32; g];
        let mut gram_b = vec![0.0_f64; p_sym];
        let mut rhs_b = vec![0.0_f64; p];
        let mut failed_count = 0usize;
        let mut first_failure: Option<(usize, SoError)> = None;

        for b in 0..n_boot {
            let slot = &mut reps_flat[b * p..(b + 1) * p];
            if let Err(err) = eval_cluster_gram_replicate_into(
                x,
                y_work,
                plan,
                cg,
                scales,
                shift_restore,
                b,
                &mut cluster_counts,
                &mut gram_b,
                &mut rhs_b,
                slot,
            ) {
                failed_count += 1;
                if first_failure.is_none() {
                    first_failure = Some((b, err));
                }
            }
        }
        if let Some((b_min, first_err)) = first_failure {
            return Err(wrap_bootstrap_failure(
                "OlsModel::bootstrap_with_plan",
                n_boot,
                failed_count,
                b_min,
                first_err,
            ));
        }
        return Ok(reps_flat);
    }

    let outcomes: Vec<SoResult<Vec<f64>>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || (vec![0_u32; g], vec![0.0_f64; p_sym], vec![0.0_f64; p]),
            |(cluster_counts, gram_b, rhs_b), b| {
                let mut beta = vec![0.0_f64; p];
                eval_cluster_gram_replicate_into(
                    x,
                    y_work,
                    plan,
                    cg,
                    scales,
                    shift_restore,
                    b,
                    cluster_counts,
                    gram_b,
                    rhs_b,
                    &mut beta,
                )?;
                Ok(beta)
            },
        )
        .collect();

    let beta_reps = collect_bootstrap_outcomes("OlsModel::bootstrap_with_plan", outcomes)?;
    let mut reps_flat = Vec::with_capacity(n_boot * p);
    for beta_b in beta_reps {
        reps_flat.extend_from_slice(&beta_b);
    }
    Ok(reps_flat)
}

/// Exact row-weighted equilibrated QR replicate loop used for IID/block resampling and
/// ill-conditioned designs.
fn bootstrap_with_plan_qr_replicates(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    n_boot: usize,
    shift_restore: Option<(usize, f64)>,
) -> SoResult<Vec<f64>> {
    let m = x.nrows();
    let p = x.ncols();
    let outcomes: Vec<SoResult<Vec<f64>>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || vec![0_u32; m],
            |counts, b| {
                let total_obs = plan.draw_replicate_multiplicities(b, counts)?;
                let n_active = counts.iter().filter(|&&c| c > 0).count();
                if total_obs < p || n_active < p {
                    return Err(SoError::SingularMatrix(format!(
                        "OlsModel::bootstrap_with_plan: resampled design has {n_active} active row(s) < {p} predictor(s)"
                    )));
                }
                let total_obs_f = total_obs as f64;
                let mut x_w = Mat::<f64>::zeros(n_active, p);
                let mut y_w = Vec::with_capacity(n_active);
                let mut row_out = 0usize;
                for (row_i, &c) in counts.iter().enumerate() {
                    if c == 0 {
                        continue;
                    }
                    // Normalized multiplicity root in (0, 1] is algebraically invariant
                    // for WLS and bounds |sw * x| <= |x|, |sw * y| <= |y|.
                    let sw = (f64::from(c) / total_obs_f).sqrt();
                    y_w.push(sw * y_work[row_i]);
                    for j in 0..p {
                        x_w[(row_out, j)] = sw * x[(row_i, j)];
                    }
                    row_out += 1;
                }
                let mut beta = solve_ols_full_rank_equilibrated(
                    x_w.as_ref(),
                    &y_w,
                    total_obs,
                    "OlsModel::bootstrap_with_plan replicate",
                )?;
                if let Some((j0, shift)) = shift_restore {
                    let restored = beta[j0] + shift;
                    if !restored.is_finite() {
                        return Err(SoError::NumericalInstability(
                            "OlsModel::bootstrap_with_plan: restored replicate intercept overflowed"
                                .to_owned(),
                        ));
                    }
                    beta[j0] = restored;
                }
                Ok(beta)
            },
        )
        .collect();

    let beta_reps = collect_bootstrap_outcomes("OlsModel::bootstrap_with_plan", outcomes)?;
    let mut reps_flat = Vec::with_capacity(n_boot * p);
    for beta_b in beta_reps {
        reps_flat.extend_from_slice(&beta_b);
    }
    Ok(reps_flat)
}

/// Full-rank column-equilibrated QR OLS solve built directly on `factor_equilibrated_qr`
/// and `solve_equilibrated_qr_rhs_parts` (0-ULP power-of-two column equilibration +
/// extreme-response rescaling).
fn solve_ols_full_rank_equilibrated_parts(
    x: MatRef<'_, f64>,
    y: &[f64],
    rel_tol_rows: usize,
    context: &str,
) -> SoResult<EquilibratedOlsFactor> {
    let n = x.nrows();
    let p = x.ncols();
    if n < p {
        return Err(SoError::SingularMatrix(format!(
            "{context}: need at least {p} active row(s), got {n}"
        )));
    }
    let (qr, scales, is_zero) = factor_equilibrated_qr(x, rel_tol_rows)?;
    if let Some(j) = is_zero.iter().position(|&z| z) {
        return Err(SoError::SingularMatrix(format!(
            "{context}: predictor column {j} has zero or non-finite norm"
        )));
    }
    if qr.rank() < p {
        return Err(SoError::SingularMatrix(format!(
            "{context}: design matrix is rank-deficient (rank {} < {p})",
            qr.rank()
        )));
    }
    let (beta, beta_eq, y_scale) = solve_equilibrated_qr_rhs_parts(&qr, &scales, &is_zero, y)?;
    Ok(EquilibratedOlsFactor {
        qr,
        scales,
        beta,
        beta_eq,
        y_scale,
    })
}

fn solve_ols_full_rank_equilibrated(
    x: MatRef<'_, f64>,
    y: &[f64],
    rel_tol_rows: usize,
    context: &str,
) -> SoResult<Vec<f64>> {
    solve_ols_full_rank_equilibrated_parts(x, y, rel_tol_rows, context).map(|f| f.beta)
}

/// Exact $O(m p^2)$ centered leave-one-out OLS jackknife deltas via Sherman–Morrison
/// over equilibrated/rescaled QR, falling back to direct refit on any high-leverage
/// ($h_{ii} > 0.99$) or non-finite row.
fn compute_ols_loo_jackknife_deltas(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    factor: &EquilibratedOlsFactor,
) -> Option<Vec<f64>> {
    let m = x.nrows();
    let p = x.ncols();
    if m <= p {
        return None;
    }
    let hat = factor.qr.hat_diag().ok()?;
    let eye = Mat::from_fn(p, p, |r, c| if r == c { 1.0 } else { 0.0 });
    let mut proj = Mat::<f64>::zeros(m, p);
    factor
        .qr
        .solve_x_xtx_inv_contrasts(eye.as_ref(), proj.as_mut())
        .ok()?;

    let x_eq = Mat::from_fn(m, p, |i, j| x[(i, j)] / factor.scales[j]);
    let mut yhat_scaled = vec![0.0_f64; m];
    compensated_gemv_into(0.0, &mut yhat_scaled, 1.0, x_eq.as_ref(), &factor.beta_eq).ok()?;

    let mut deltas = Vec::with_capacity(m * p);
    let mut row_deltas = Vec::with_capacity(p);
    for i in 0..m {
        let y_scaled_i = y_work[i] / factor.y_scale;
        let ei_scaled = y_scaled_i - yhat_scaled[i];
        let hii = hat[i];
        let one_minus_h = 1.0 - hii;

        let mut need_direct =
            !ei_scaled.is_finite() || !hii.is_finite() || hii > 0.99 || one_minus_h <= 0.0;
        row_deltas.clear();
        if !need_direct {
            let factor_scaled = ei_scaled / one_minus_h;
            if !factor_scaled.is_finite() {
                need_direct = true;
            } else {
                for j in 0..p {
                    let delta_eq = -(factor_scaled * proj[(i, j)]);
                    if !delta_eq.is_finite() {
                        need_direct = true;
                        break;
                    }
                    match unscale_coef(delta_eq, factor.scales[j], factor.y_scale) {
                        Ok(d) => row_deltas.push(d),
                        Err(_) => {
                            need_direct = true;
                            break;
                        }
                    }
                }
            }
        }

        if need_direct {
            let mut x_sub = Mat::<f64>::zeros(m - 1, p);
            let mut y_sub = Vec::with_capacity(m - 1);
            let mut dst = 0usize;
            for src in 0..m {
                if src == i {
                    continue;
                }
                y_sub.push(y_work[src]);
                for j in 0..p {
                    x_sub[(dst, j)] = x[(src, j)];
                }
                dst += 1;
            }
            let Ok(direct_beta) = solve_ols_full_rank_equilibrated(
                x_sub.as_ref(),
                &y_sub,
                m - 1,
                "OlsModel LOO jackknife",
            ) else {
                return None;
            };
            for j in 0..p {
                let d = direct_beta[j] - factor.beta[j];
                if !d.is_finite() {
                    return None;
                }
                deltas.push(d);
            }
        } else {
            deltas.extend_from_slice(&row_deltas);
        }
    }
    Some(deltas)
}

/// Direct exact equilibrated-QR LOCO delta for a single omitted cluster `drop_g`.
fn compute_single_loco_delta_qr(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    members: &[usize],
    beta_work: &[f64],
) -> Option<Vec<f64>> {
    let m = x.nrows();
    let p = x.ncols();
    let n_kept = m.checked_sub(members.len())?;
    if n_kept < p {
        return None;
    }
    let mut dropped = vec![false; m];
    for &idx in members {
        dropped[idx] = true;
    }
    let mut x_sub = Mat::<f64>::zeros(n_kept, p);
    let mut y_sub = Vec::with_capacity(n_kept);
    let mut dst = 0usize;
    for src in 0..m {
        if dropped[src] {
            continue;
        }
        y_sub.push(y_work[src]);
        for j in 0..p {
            x_sub[(dst, j)] = x[(src, j)];
        }
        dst += 1;
    }
    let beta =
        solve_ols_full_rank_equilibrated(x_sub.as_ref(), &y_sub, n_kept, "OlsModel LOCO jackknife")
            .ok()?;
    let mut delta = Vec::with_capacity(p);
    for j in 0..p {
        let d = beta[j] - beta_work[j];
        if !d.is_finite() {
            return None;
        }
        delta.push(d);
    }
    Some(delta)
}

/// $O(G p^3)$ centered leave-one-cluster-out (LOCO) OLS jackknife deltas using precomputed
/// cluster Gram sufficient statistics, falling back per cluster to exact equilibrated QR
/// whenever the leave-one-cluster-out Gram is singular or ill-conditioned.
fn compute_ols_loco_jackknife_deltas_gram(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    g: usize,
    cg: &ClusterGramPrecomp,
    full_factor: &EquilibratedOlsFactor,
) -> Option<Vec<f64>> {
    let m = x.nrows();
    let p = cg.p;
    let p_sym = cg.p_sym;

    let mut beta_eq_gram = vec![0.0_f64; p];
    if cg.y_max != 0.0 {
        if full_factor.y_scale == cg.y_gram_scale {
            beta_eq_gram.copy_from_slice(&full_factor.beta_eq);
        } else {
            let ratio = full_factor.y_scale / cg.y_gram_scale;
            if !ratio.is_finite() {
                return compute_ols_loco_jackknife_deltas(x, y_work, plan, g, &full_factor.beta);
            }
            for j in 0..p {
                let v = full_factor.beta_eq[j] * ratio;
                if !v.is_finite() {
                    return compute_ols_loco_jackknife_deltas(
                        x,
                        y_work,
                        plan,
                        g,
                        &full_factor.beta,
                    );
                }
                beta_eq_gram[j] = v;
            }
        }
    }

    let mut flat = vec![0.0_f64; g * p];
    let mut gram_loco = vec![0.0_f64; p_sym];
    let mut s_xy_loco = vec![0.0_f64; p];
    let mut rhs_delta = vec![0.0_f64; p];

    for drop_g in 0..g {
        let members = plan.cluster_members(drop_g)?;
        let n_kept = m.checked_sub(members.len())?;
        if n_kept < p {
            return None;
        }

        let drop_gram = &cg.cluster_grams[drop_g * p_sym..(drop_g + 1) * p_sym];
        for idx in 0..p_sym {
            gram_loco[idx] = cg.s_xx_packed[idx] - drop_gram[idx];
        }
        // Guard against catastrophic downdate cancellation when cluster `drop_g` carries >75%
        // of any column's energy by directly summing `c != drop_g` (still O(G p^2)).
        let heavy_downdate = (0..p).any(|j| {
            let diag = j * (j + 1) / 2 + j;
            gram_loco[diag] < 0.25 * cg.s_xx_packed[diag]
        });
        if heavy_downdate {
            gram_loco.fill(0.0);
            s_xy_loco.fill(0.0);
            for c in 0..g {
                if c == drop_g {
                    continue;
                }
                let g_slice = &cg.cluster_grams[c * p_sym..(c + 1) * p_sym];
                for (dst, &src) in gram_loco.iter_mut().zip(g_slice.iter()) {
                    *dst += src;
                }
                let xty_slice = &cg.cluster_xty[c * p..(c + 1) * p];
                for (dst, &src) in s_xy_loco.iter_mut().zip(xty_slice.iter()) {
                    *dst += src;
                }
            }
        } else {
            let drop_xty = &cg.cluster_xty[drop_g * p..(drop_g + 1) * p];
            for r in 0..p {
                s_xy_loco[r] = cg.s_xy[r] - drop_xty[r];
            }
        }

        for r in 0..p {
            let mut g_beta = 0.0_f64;
            for (col, &b_col) in beta_eq_gram.iter().enumerate() {
                let idx = if r >= col {
                    r * (r + 1) / 2 + col
                } else {
                    col * (col + 1) / 2 + r
                };
                g_beta += gram_loco[idx] * b_col;
            }
            rhs_delta[r] = s_xy_loco[r] - g_beta;
        }

        let slot = &mut flat[drop_g * p..(drop_g + 1) * p];
        let mut solved_fast = false;
        if cholesky_packed_lower_in_place(p, &mut gram_loco).is_ok()
            && packed_chol_is_well_conditioned(p, &gram_loco)
            && trsv_packed_lower_in_place(p, &gram_loco, &mut rhs_delta).is_ok()
            && trsv_packed_lower_t_in_place(p, &gram_loco, &mut rhs_delta).is_ok()
        {
            solved_fast = true;
            for j in 0..p {
                match unscale_coef(rhs_delta[j], full_factor.scales[j], cg.y_gram_scale) {
                    Ok(d) => slot[j] = d,
                    Err(_) => {
                        solved_fast = false;
                        break;
                    }
                }
            }
        }

        if !solved_fast {
            let direct = compute_single_loco_delta_qr(x, y_work, members, &full_factor.beta)?;
            slot.copy_from_slice(&direct);
        }
    }

    Some(flat)
}

/// Parallel centered leave-one-cluster-out (LOCO) OLS jackknife deltas for
/// `OneWayCluster` ($G \ge 3$).
fn compute_ols_loco_jackknife_deltas(
    x: MatRef<'_, f64>,
    y_work: &[f64],
    plan: &ResamplingPlan,
    g: usize,
    beta_work: &[f64],
) -> Option<Vec<f64>> {
    let per_cluster: Vec<Option<Vec<f64>>> = (0..g)
        .into_par_iter()
        .map(|drop_g| {
            let members = plan.cluster_members(drop_g)?;
            compute_single_loco_delta_qr(x, y_work, members, beta_work)
        })
        .collect();

    let mut flat = Vec::with_capacity(g * p_from_beta(beta_work));
    for maybe_delta in per_cluster {
        let delta = maybe_delta?;
        flat.extend_from_slice(&delta);
    }
    Some(flat)
}

#[inline]
fn p_from_beta(beta_work: &[f64]) -> usize {
    beta_work.len()
}

/// Validate that `parsed` stays strictly within the first-slice raw-numeric OLS subset
/// (two-sided variable LHS, optional intercept, and single raw numeric column RHS terms).
pub(crate) fn validate_raw_numeric_ols_formula(
    caller: &str,
    parsed: &Formula,
    table: &TableView<'_>,
) -> SoResult<()> {
    match &parsed.lhs {
        None => {
            return Err(SoError::FormulaError(format!(
                "{caller} requires a two-sided formula with a response variable"
            )));
        }
        Some(Factor::Var(lhs_name)) => {
            if matches!(table.column(lhs_name), Ok(ColumnView::Categorical { .. })) {
                return Err(SoError::UnsupportedOperation(format!(
                    "{caller} does not support categorical response `{lhs_name}`"
                )));
            }
        }
        Some(other) => {
            return Err(SoError::UnsupportedOperation(format!(
                "{caller} does not yet support transformed response `{}`",
                other.canonical_name()
            )));
        }
    }

    if !parsed.fe_terms.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support absorbed fixed effects"
        )));
    }
    if parsed.iv.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support instrumental variables"
        )));
    }
    if !parsed.random_effects.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support random effects"
        )));
    }
    if !parsed.offsets.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support offset terms"
        )));
    }
    if parsed.contains_dot() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller} does not yet support `.` wildcard expansion"
        )));
    }

    for term in &parsed.terms {
        if term.factors.len() != 1 {
            return Err(SoError::UnsupportedOperation(format!(
                "{caller} does not yet support interaction term `{}`",
                term.name()
            )));
        }
        match &term.factors[0] {
            Factor::Var(col_name) => {
                if matches!(table.column(col_name), Ok(ColumnView::Categorical { .. })) {
                    return Err(SoError::UnsupportedOperation(format!(
                        "{caller} does not yet support categorical predictor `{col_name}`"
                    )));
                }
            }
            other => {
                return Err(SoError::UnsupportedOperation(format!(
                    "{caller} does not yet support formula transform `{}`",
                    other.canonical_name()
                )));
            }
        }
    }

    Ok(())
}

/// Outcome of target-specific leave-one-cluster-out estimability analysis for CR0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cr0Estimability {
    /// Target contrast remained unambiguously estimable across every candidate cluster drop.
    Estimable,
    /// Target contrast is structurally unidentifiable without at least one cluster.
    StructuralDependence(String),
    /// At least one candidate cluster drop was numerically ambiguous or had conflicting
    /// scale/rank evidence, with no definite structural dependence found on any cluster.
    NumericalUncertainty(String),
}

impl Cr0Estimability {
    /// Merge two leave-one-cluster-out outcomes under the strict priority lattice:
    /// `StructuralDependence > NumericalUncertainty > Estimable`.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (dep @ Self::StructuralDependence(_), _) | (_, dep @ Self::StructuralDependence(_)) => {
                dep
            }
            (unc @ Self::NumericalUncertainty(_), _) | (_, unc @ Self::NumericalUncertainty(_)) => {
                unc
            }
            (Self::Estimable, Self::Estimable) => Self::Estimable,
        }
    }
}

/// Stage-2 OLS quantities retained solely when computing generated-column row adjoints
/// $\alpha_i = h_k e_i - \hat{\gamma}_k z_{W,i}$ without refitting or extra factorization.
pub(crate) struct Stage2AdjointContext {
    pub(crate) coefficients: Vec<f64>,
    pub(crate) residuals: Vec<f64>,
    pub(crate) proj_target: Vec<f64>,
    pub(crate) h_entries: Vec<(usize, f64)>,
    pub(crate) h_diag_entries: Vec<(usize, f64)>,
}

/// Raw single-fit OLS outputs returned prior to [`Estimate`] assembly so Stage-2 generated-column
/// callers can fold predictor quantization error bounds into `value_err_bound`.
pub(crate) struct OlsLocalParts {
    pub(crate) beta_hi: f64,
    pub(crate) beta_lo: f64,
    pub(crate) beta_err: f64,
    pub(crate) signed: Vec<f64>,
    pub(crate) cr0: Cr0Estimability,
    pub(crate) ctx: Option<Stage2AdjointContext>,
}

/// Pre-screened candidate-cluster state shared by single-stage OLS and multi-stage CR0 checks.
pub(crate) struct Cr0PreScreen {
    pub(crate) cluster_counts: Vec<usize>,
    pub(crate) candidates: Vec<usize>,
    pub(crate) col_max_abs: Vec<f64>,
    pub(crate) col_rms_scale: Vec<f64>,
    pub(crate) base_uncertainty: Option<String>,
}

/// Detect unweighted binary-treatment OLS (`p == 2`, one exact all-ones column and the
/// other column `j1` strictly in `{0.0, 1.0}`), returning `Some(j1)`.
pub(crate) fn detect_binary_treatment_design(
    x: MatRef<'_, f64>,
    intercept_col: Option<usize>,
) -> Option<usize> {
    if x.ncols() != 2 {
        return None;
    }
    let j0 = intercept_col?;
    let j1 = 1 - j0;
    let m = x.nrows();
    for i in 0..m {
        let v = x[(i, j1)];
        if v != 0.0 && v != 1.0 {
            return None;
        }
    }
    Some(j1)
}

/// Analytical two-arm OLS producer for exact `[1, t]` / `[t, 1]` binary-treatment designs.
///
/// Computes arm means and centered residuals in exact-shifted coordinates via the shared
/// TwoSum mean kernel so swapping control/treated row order within paired clusters preserves
/// bit-exact slope contributions `-(y_i - ybar_0) / n_0` (control) and `(y_i - ybar_1) / n_1`
/// (treated), avoiding spurious QR/Cholesky rounding noise on degenerate CR0 designs.
fn solve_binary_treatment_ols_estimate(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    j1: usize,
    column_index: usize,
    gen_col_indices: &[usize],
    need_h_diag: bool,
) -> SoResult<OlsLocalParts> {
    let m = y.len();
    let j0 = 1 - j1;
    let exact_shift = select_exact_response_shift(y);
    let y_work = exact_shift.as_ref().map_or(y, |(_, ys)| ys.as_slice());

    let mut y0 = Vec::new();
    let mut y1 = Vec::new();
    for (i, &yi) in y_work.iter().enumerate() {
        if x[(i, j1)] == 0.0 {
            y0.push(yi);
        } else {
            y1.push(yi);
        }
    }
    if y0.is_empty() || y1.is_empty() {
        return Err(SoError::SingularMatrix(
            "OlsModel::estimate requires a full-column-rank design matrix (rank 1 < 2 columns)"
                .to_owned(),
        ));
    }

    let m0 = accurate_mean_and_residuals(&y0)?;
    let m1 = accurate_mean_and_residuals(&y1)?;
    let n0_f = y0.len() as f64;
    let n1_f = y1.len() as f64;
    let need_ctx = !gen_col_indices.is_empty();
    let mut residuals_all = if need_ctx {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };
    let mut proj_target = if need_ctx {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };

    let (beta_hi, beta_lo, beta_err, signed) = if column_index == j1 {
        let ((b_hi, b_lo), step_err) = dd_add_with_err(m1.mean, m1.mean_lo, -m0.mean, -m0.mean_lo)?;
        let err = m0.err_bound + m1.err_bound + step_err;
        if !err.is_finite() {
            return Err(SoError::NumericalInstability(
                "OlsModel::estimate: binary-treatment slope error bound overflowed".to_owned(),
            ));
        }
        let mut signed = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for i in 0..m {
            let (r, z, c) = if x[(i, j1)] == 0.0 {
                let r0 = m0.residuals[k0];
                k0 += 1;
                let c0 = if r0 == 0.0 { 0.0 } else { -r0 / n0_f };
                (r0, -1.0 / n0_f, c0)
            } else {
                let r1 = m1.residuals[k1];
                k1 += 1;
                let c1 = if r1 == 0.0 { 0.0 } else { r1 / n1_f };
                (r1, 1.0 / n1_f, c1)
            };
            if !c.is_finite() || (r != 0.0 && c == 0.0) {
                return Err(SoError::NumericalInstability(format!(
                    "OlsModel::estimate: nonzero contribution not representable at local index {i}"
                )));
            }
            signed.push(c);
            if need_ctx {
                residuals_all.push(r);
                proj_target.push(z);
            }
        }
        (b_hi, b_lo, err, signed)
    } else {
        let (b_hi, b_lo, err) = if let Some((shift, _)) = exact_shift {
            let ((hi, lo), step_err) = dd_add_with_err(shift, 0.0, m0.mean, m0.mean_lo)?;
            let total_err = m0.err_bound + step_err;
            if !total_err.is_finite() {
                return Err(SoError::NumericalInstability(
                    "OlsModel::estimate: binary-treatment intercept error bound overflowed"
                        .to_owned(),
                ));
            }
            (hi, lo, total_err)
        } else {
            (m0.mean, m0.mean_lo, m0.err_bound)
        };
        let mut signed = Vec::with_capacity(m);
        let mut k0 = 0usize;
        let mut k1 = 0usize;
        for i in 0..m {
            if x[(i, j1)] == 0.0 {
                let r0 = m0.residuals[k0];
                k0 += 1;
                let c0 = if r0 == 0.0 { 0.0 } else { r0 / n0_f };
                if !c0.is_finite() || (r0 != 0.0 && c0 == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "OlsModel::estimate: nonzero contribution not representable at local index {i}"
                    )));
                }
                signed.push(c0);
                if need_ctx {
                    residuals_all.push(r0);
                    proj_target.push(1.0 / n0_f);
                }
            } else {
                signed.push(0.0);
                if need_ctx {
                    let r1 = m1.residuals[k1];
                    k1 += 1;
                    residuals_all.push(r1);
                    proj_target.push(0.0);
                }
            }
        }
        (b_hi, b_lo, err, signed)
    };

    let ctx = if need_ctx {
        let intercept_val = if let Some((shift, _)) = exact_shift {
            shift + m0.mean
        } else {
            m0.mean
        };
        let slope_val = m1.mean - m0.mean;
        let mut coeffs = vec![0.0_f64; 2];
        coeffs[j0] = intercept_val;
        coeffs[j1] = slope_val;
        let h_entries = gen_col_indices
            .iter()
            .map(|&k| {
                let h = if k == j0 && column_index == j0 {
                    1.0 / n0_f
                } else if k == j1 && column_index == j1 {
                    1.0 / n0_f + 1.0 / n1_f
                } else {
                    -1.0 / n0_f
                };
                (k, h)
            })
            .collect();
        let h_diag_entries = if need_h_diag {
            gen_col_indices
                .iter()
                .map(|&k| {
                    let h_kk = if k == j0 {
                        1.0 / n0_f
                    } else {
                        1.0 / n0_f + 1.0 / n1_f
                    };
                    (k, h_kk)
                })
                .collect()
        } else {
            Vec::new()
        };
        Some(Stage2AdjointContext {
            coefficients: coeffs,
            residuals: residuals_all,
            proj_target,
            h_entries,
            h_diag_entries,
        })
    } else {
        None
    };

    let cr0 = if let (Some(root_n_clusters), Some(cluster_codes)) =
        (rows.root_n_clusters(), rows.cluster_codes())
    {
        let inv_n0 = 1.0 / n0_f;
        let inv_n1 = 1.0 / n1_f;
        let hat_diag: Vec<f64> = (0..m)
            .map(|i| if x[(i, j1)] == 0.0 { inv_n0 } else { inv_n1 })
            .collect();
        check_ols_cr0_estimability(
            x,
            &hat_diag,
            root_n_clusters,
            cluster_codes,
            column_index,
            false,
        )?
    } else {
        Cr0Estimability::Estimable
    };

    Ok(OlsLocalParts {
        beta_hi,
        beta_lo,
        beta_err,
        signed,
        cr0,
        ctx,
    })
}

/// Residuals in the exact-shifted coordinates used by the OLS solve.
/// Near collinearity can leave only a few bits after cancellation in Xβ.
/// On QR fallback, round y − Xβ once, so power-of-two rescaling cannot
/// change the accumulation path or discard small coefficients.
pub(crate) fn ols_work_residuals(
    x: MatRef<'_, f64>,
    y: &[f64],
    beta: &[f64],
    used_qr_fallback: bool,
    caller: &str,
) -> SoResult<Vec<f64>> {
    if used_qr_fallback {
        return y
            .iter()
            .enumerate()
            .map(|(i, &yi)| {
                let terms = beta.iter().enumerate().map(|(j, &b)| [-x[(i, j)], b, 1.0]);
                so_linalg::sum_triple_products(std::iter::once([yi, 1.0, 1.0]).chain(terms))
                    .map_err(|err| match err {
                        SoError::NumericalInstability(detail) => SoError::NumericalInstability(
                            format!("{caller}: residual at local index {i}: {detail}"),
                        ),
                        other => other,
                    })
            })
            .collect();
    }

    let mut residuals = mat_vec_mul(x, beta)?;
    for (i, (r, &yi)) in residuals.iter_mut().zip(y).enumerate() {
        *r = yi - *r;
        if !r.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{caller}: non-finite residual at local index {i}"
            )));
        }
    }
    Ok(residuals)
}

/// Core single-fit OLS producer shared by [`OlsModel::estimate`] and [`OlsModel::estimate_formula`].
fn solve_ols_estimate(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    column_index: usize,
    label: &str,
) -> SoResult<Estimate> {
    let parts = solve_ols_local_parts(rows, x, y, column_index, &[], false)?;
    let mut est = Estimate::from_contributions_two_part(
        rows,
        parts.beta_hi,
        parts.beta_lo,
        parts.beta_err,
        &parts.signed,
        label,
    )?;
    match parts.cr0 {
        Cr0Estimability::Estimable => {}
        Cr0Estimability::StructuralDependence(reason) => {
            est = est.with_cr0_restriction(reason, 1)?;
        }
        Cr0Estimability::NumericalUncertainty(reason) => {
            est = est.with_cr0_numerical_uncertainty(reason)?;
        }
    }
    Ok(est)
}

/// Core single-fit OLS producer returning raw local estimate parts plus optional
/// [`Stage2AdjointContext`] for generated regressor column indices `gen_col_indices`
/// without refitting or duplicating the factorization.
pub(crate) fn solve_ols_local_parts(
    rows: &Rows,
    x: MatRef<'_, f64>,
    y: &[f64],
    column_index: usize,
    gen_col_indices: &[usize],
    need_h_diag: bool,
) -> SoResult<OlsLocalParts> {
    #[cfg(test)]
    bump_solver_count(|c| c.scalar_solves += 1);
    let (m, p) = validate_xy("OlsModel::estimate", x, y)?;
    if m != rows.len() {
        return Err(SoError::DimensionMismatch {
            context: "OlsModel::estimate rows".to_owned(),
            expected: rows.len(),
            actual: m,
        });
    }
    if column_index >= p {
        return Err(SoError::InvalidInput(format!(
            "OlsModel::estimate: column_index {column_index} out of bounds for {p} column(s)"
        )));
    }
    if m <= p {
        return Err(SoError::InsufficientObservations {
            context: "OlsModel::estimate residual degrees of freedom".to_owned(),
            required: p + 1,
            actual: m,
        });
    }

    let need_ctx = !gen_col_indices.is_empty();
    let intercept_col = exact_unit_intercept_column(x);

    // Single exact unit-intercept column (`X = [1, ..., 1]^T`): reuse the shared accurate
    // TwoSum mean & contribution path directly so constant/paired designs retain exact zeros
    // and two-part scalar precision.
    if p == 1 && intercept_col == Some(0) {
        let parts = mean_estimate_parts(y)?;
        let ctx = if need_ctx {
            let residuals: Vec<f64> = parts
                .contributions
                .iter()
                .map(|&c| c * (m as f64))
                .collect();
            let inv_m = 1.0 / (m as f64);
            let h_diag_entries = if need_h_diag {
                gen_col_indices.iter().map(|&k| (k, inv_m)).collect()
            } else {
                Vec::new()
            };
            Some(Stage2AdjointContext {
                coefficients: vec![parts.mean],
                residuals,
                proj_target: vec![inv_m; m],
                h_entries: gen_col_indices.iter().map(|&k| (k, inv_m)).collect(),
                h_diag_entries,
            })
        } else {
            None
        };
        return Ok(OlsLocalParts {
            beta_hi: parts.mean,
            beta_lo: parts.mean_lo,
            beta_err: parts.err_bound,
            signed: parts.contributions,
            cr0: Cr0Estimability::Estimable,
            ctx,
        });
    }

    // Exact binary-treatment design (`[1, t]` or `[t, 1]` with `t in {0, 1}`): use analytical
    // two-arm means and residuals in exact-shifted coordinates so within-cluster row swaps
    // preserve exact CR0 cancellation without QR/Cholesky residual drift.
    if let Some(j1) = detect_binary_treatment_design(x, intercept_col) {
        return solve_binary_treatment_ols_estimate(
            rows,
            x,
            y,
            j1,
            column_index,
            gen_col_indices,
            need_h_diag,
        );
    }

    let has_clusters = rows.root_n_clusters().is_some();
    let exact_shift =
        intercept_col.and_then(|j0| select_exact_response_shift(y).map(|(s, ys)| (j0, s, ys)));
    let y_work = exact_shift.as_ref().map_or(y, |(_, _, ys)| ys.as_slice());

    let mut chol_result = None;
    if let Some((coeffs, xtx_inv, hat_opt)) = try_equilibrated_cholesky_ls(x, y_work, has_clusters)?
    {
        let dir: Vec<f64> = (0..p).map(|k| xtx_inv[(k, column_index)]).collect();
        let proj = cholesky_candidate(mat_vec_mul(x, &dir))?;
        let h_entries: Vec<(usize, f64)> = gen_col_indices
            .iter()
            .map(|&k| (k, xtx_inv[(k, column_index)]))
            .collect();
        let h_diag_entries: Vec<(usize, f64)> = if need_h_diag {
            gen_col_indices
                .iter()
                .map(|&k| (k, xtx_inv[(k, k)]))
                .collect()
        } else {
            Vec::new()
        };
        if let Some(proj) = proj
            && coeffs.iter().all(|v| v.is_finite())
            && h_entries.iter().all(|(_, h)| h.is_finite())
            && h_diag_entries.iter().all(|(_, h)| h.is_finite())
            && hat_opt
                .as_ref()
                .is_none_or(|hat| hat.iter().all(|v| v.is_finite()))
        {
            chol_result = Some((coeffs, proj, hat_opt, h_entries, h_diag_entries));
        }
    }

    let (coefficients, proj, hat_diag, h_entries, h_diag_entries, used_qr_fallback) = if let Some(
        (coeffs, proj, hat_opt, h_entries, h_diag_entries),
    ) =
        chol_result
    {
        (coeffs, proj, hat_opt, h_entries, h_diag_entries, false)
    } else {
        #[cfg(test)]
        bump_solver_count(|c| c.qr_fallbacks += 1);
        let (qr, scales, is_zero, _x_eq) = factor_equilibrated_qr_mat(x, m)?;
        if qr.rank() < p || is_zero.iter().any(|&z| z) {
            return Err(SoError::SingularMatrix(format!(
                "OlsModel::estimate requires a full-column-rank design matrix (rank {} < {p} columns)",
                qr.rank()
            )));
        }
        let coeffs_eq = col_to_vec(qr.solve_ls(col_ref_from_slice(y_work))?.as_ref());
        let mut coefficients = Vec::with_capacity(p);
        for (&b, &s) in coeffs_eq.iter().zip(scales.iter()) {
            let unscaled = b / s;
            if !unscaled.is_finite() || (b != 0.0 && unscaled == 0.0) {
                return Err(SoError::NumericalInstability(
                    "OlsModel::estimate: unscaled coefficient overflowed or underflowed binary64"
                        .to_owned(),
                ));
            }
            coefficients.push(unscaled);
        }
        let mut e_j = vec![0.0_f64; p];
        e_j[column_index] = 1.0;
        let s_col = scales[column_index];
        let mut proj = qr.solve_x_xtx_inv_contrast(&e_j)?;
        for slot in &mut proj {
            let orig = *slot;
            *slot = orig / s_col;
            if !slot.is_finite() || (orig != 0.0 && *slot == 0.0) {
                return Err(SoError::NumericalInstability(
                    "OlsModel::estimate: projection vector overflowed or underflowed binary64"
                        .to_owned(),
                ));
            }
        }
        let mut h_entries = Vec::with_capacity(gen_col_indices.len());
        let mut h_diag_entries = if need_h_diag {
            Vec::with_capacity(gen_col_indices.len())
        } else {
            Vec::new()
        };
        for &k in gen_col_indices {
            let mut e_k = vec![0.0_f64; p];
            e_k[k] = 1.0;
            let h_k_eq = qr.solve_xtx_inv_bilinear(&e_k, &e_j)?;
            let h_k = (h_k_eq / scales[k]) / s_col;
            if !h_k.is_finite() || (h_k_eq != 0.0 && h_k == 0.0) {
                return Err(SoError::NumericalInstability(format!(
                    "OlsModel::estimate: inverse Gram entry ({k}, {column_index}) overflowed or underflowed binary64"
                )));
            }
            h_entries.push((k, h_k));
            if need_h_diag {
                let h_kk = if k == column_index {
                    h_k
                } else {
                    let h_kk_eq = qr.solve_xtx_inv_bilinear(&e_k, &e_k)?;
                    let val = (h_kk_eq / scales[k]) / scales[k];
                    if !val.is_finite() || (h_kk_eq != 0.0 && val == 0.0) {
                        return Err(SoError::NumericalInstability(format!(
                            "OlsModel::estimate: inverse Gram diagonal ({k}, {k}) overflowed or underflowed binary64"
                        )));
                    }
                    val
                };
                h_diag_entries.push((k, h_kk));
            }
        }
        let hat_diag = has_clusters.then(|| qr.hat_diag()).transpose()?;
        (
            coefficients,
            proj,
            hat_diag,
            h_entries,
            h_diag_entries,
            true,
        )
    };

    let residuals = ols_work_residuals(
        x,
        y_work,
        &coefficients,
        used_qr_fallback,
        "OlsModel::estimate",
    )?;
    let mut signed = Vec::with_capacity(m);
    for (i, (&ei, &zi)) in residuals.iter().zip(proj.iter()).enumerate() {
        let ci = zi * ei;
        if !ci.is_finite() || (zi != 0.0 && ei != 0.0 && ci == 0.0) {
            return Err(SoError::NumericalInstability(format!(
                "OlsModel::estimate: nonzero contribution not representable at local index {i}"
            )));
        }
        signed.push(ci);
    }

    let (beta_hi, beta_lo) = match &exact_shift {
        Some((j0, shift, _)) if *j0 == column_index => two_sum(*shift, coefficients[column_index]),
        _ => (coefficients[column_index], 0.0),
    };
    if !beta_hi.is_finite() || !beta_lo.is_finite() {
        return Err(SoError::NumericalInstability(
            "OlsModel::estimate: target coefficient is non-finite".to_owned(),
        ));
    }

    let ctx = if need_ctx {
        let mut unshifted = coefficients;
        if let Some((j0, shift, _)) = &exact_shift {
            unshifted[*j0] += *shift;
        }
        Some(Stage2AdjointContext {
            coefficients: unshifted,
            residuals,
            proj_target: proj,
            h_entries,
            h_diag_entries,
        })
    } else {
        None
    };

    let cr0 = if let (Some(hat), Some(root_n_clusters), Some(cluster_codes)) = (
        hat_diag.as_deref(),
        rows.root_n_clusters(),
        rows.cluster_codes(),
    ) {
        check_ols_cr0_estimability(
            x,
            hat,
            root_n_clusters,
            cluster_codes,
            column_index,
            used_qr_fallback,
        )?
    } else {
        Cr0Estimability::Estimable
    };

    Ok(OlsLocalParts {
        beta_hi,
        beta_lo,
        beta_err: 0.0,
        signed,
        cr0,
        ctx,
    })
}

/// Compute $\|P_{\operatorname{null}} u\|_2$ from thin SVD right singular vectors $V$
/// at numerical rank `rank` for any unit direction vector `dir_unit` without catastrophic
/// cancellation near $1$.
pub(crate) fn target_null_distance_dir(v: MatRef<'_, f64>, rank: usize, dir_unit: &[f64]) -> f64 {
    let p = v.nrows();
    let k = v.ncols();
    if rank == 0 || dir_unit.len() != p {
        return 1.0;
    }
    if k == p {
        if rank >= p {
            return 0.0;
        }
        let Ok(v_tail) = v.subcols(rank, p - rank) else {
            return 1.0;
        };
        let Ok(tail) = mat_vec_mul(v_tail.transpose(), dir_unit) else {
            return 1.0;
        };
        return l2_norm(&tail);
    }
    let Ok(v_lead) = v.subcols(0, rank) else {
        return 1.0;
    };
    let Ok(coeffs) = mat_vec_mul(v_lead.transpose(), dir_unit) else {
        return 1.0;
    };
    let mut residual = dir_unit.to_vec();
    if mat_vec_update(1.0, &mut residual, -1.0, v_lead, &coeffs).is_err() {
        return 1.0;
    }
    l2_norm(&residual)
}

/// Compute $\|P_{\operatorname{null}} e_j\|_2$ from thin SVD right singular vectors $V$
/// at numerical rank `rank` without catastrophic cancellation near $1$.
fn target_null_distance(v: MatRef<'_, f64>, rank: usize, column_index: usize) -> f64 {
    let mut e_j = vec![0.0_f64; v.nrows()];
    e_j[column_index] = 1.0;
    target_null_distance_dir(v, rank, &e_j)
}

/// Complementary unit-column-norm rank-drop check on the exact nonzero columns of $X_{-g}$.
///
/// When $X_{-g}$ drops rank under full-sample scaling yet $\|P_{\operatorname{null}} e_j\|_2$
/// looks small (e.g., because another column is tiny nonzero $2^{-36}$ rather than exact zero),
/// unit-normalizing each exact nonzero column tests the equivalent condition
/// $\operatorname{rank}(A) - \operatorname{rank}(A_{\setminus j}) = 1$ (target column outside
/// the span of the remaining nonzero columns). Returns `Ok(true)` only when both rank-drop
/// and unit-scaled null distance unambiguously confirm estimability; otherwise returns
/// `Ok(false)` (evidence conflict → deferred CR0 numerical uncertainty).
fn confirm_estimable_unit_scaled_complement(
    x: MatRef<'_, f64>,
    codes: &[usize],
    dropped_cluster: usize,
    remaining: usize,
    column_index: usize,
    dist_in_row_max: f64,
) -> Result<bool, String> {
    let m = x.nrows();
    let p = x.ncols();

    let mut nonzero_cols = Vec::with_capacity(p);
    let mut nz_max_abs = Vec::with_capacity(p);
    let mut nz_scaled_norm = Vec::with_capacity(p);
    let mut col_buf = vec![0.0_f64; remaining];

    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for (i, &code) in codes.iter().enumerate() {
            if code != dropped_cluster {
                max_abs = max_abs.max(x[(i, j)].abs());
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        if !max_abs.is_finite() {
            return Err("non-finite entry in leave-one-cluster-out submatrix".to_owned());
        }
        let mut dst = 0usize;
        for (i, &code) in codes.iter().enumerate() {
            if code != dropped_cluster {
                col_buf[dst] = x[(i, j)] / max_abs;
                dst += 1;
            }
        }
        let snorm = l2_norm(&col_buf);
        if !snorm.is_finite() || snorm == 0.0 {
            return Err("degenerate nonzero column norm in leave-one-cluster-out check".to_owned());
        }
        nonzero_cols.push(j);
        nz_max_abs.push(max_abs);
        nz_scaled_norm.push(snorm);
    }

    let Some(target_pos) = nonzero_cols.iter().position(|&c| c == column_index) else {
        return Ok(false);
    };
    let k_nz = nonzero_cols.len();
    if k_nz == 1 {
        // Every other column vanished identically to exact zero on X_{-g}.
        return Ok(true);
    }

    let mut a_unit = Mat::<f64>::zeros(remaining, k_nz);
    let mut a_drop = Mat::<f64>::zeros(remaining, k_nz - 1);
    let mut dst = 0usize;
    for (i, &code) in codes.iter().enumerate() {
        if code == dropped_cluster {
            continue;
        }
        let mut dcol = 0usize;
        for (pos, &orig_j) in nonzero_cols.iter().enumerate() {
            let val = (x[(i, orig_j)] / nz_max_abs[pos]) / nz_scaled_norm[pos];
            a_unit[(dst, pos)] = val;
            if pos != target_pos {
                a_drop[(dst, dcol)] = val;
                dcol += 1;
            }
        }
        dst += 1;
    }

    let svd_u = SvdSolver::factor_thin(a_unit.as_ref())
        .map_err(|err| format!("unit-scaled leave-one-cluster-out SVD failed: {err}"))?;
    let svd_d = SvdSolver::factor_thin(a_drop.as_ref())
        .map_err(|err| format!("unit-scaled complement SVD failed: {err}"))?;

    let s_u = svd_u.singular_values();
    let s_d = svd_d.singular_values();
    let s_max_u = s_u.first().copied().unwrap_or(0.0);
    if s_max_u <= 0.0 || !s_max_u.is_finite() {
        return Ok(false);
    }

    let base_rel = (m.max(k_nz) as f64) * f64::EPSILON;
    let s_ref = s_max_u.max(1.0);
    let tol_lo = base_rel * s_ref;
    let tol_hi = (1e3 * base_rel) * s_ref;

    let r_u_lo = s_u.iter().filter(|&&sv| sv > tol_lo).count();
    let r_u_hi = s_u.iter().filter(|&&sv| sv > tol_hi).count();
    let r_d_lo = s_d.iter().filter(|&&sv| sv > tol_lo).count();
    let r_d_hi = s_d.iter().filter(|&&sv| sv > tol_hi).count();

    let dr_lo = r_u_lo.saturating_sub(r_d_lo);
    let dr_hi = r_u_hi.saturating_sub(r_d_hi);
    if dr_lo != 1 || dr_hi != 1 {
        return Ok(false);
    }

    let u_dist_lo = target_null_distance(svd_u.v(), r_u_lo, target_pos);
    let u_dist_hi = target_null_distance(svd_u.v(), r_u_hi, target_pos);
    Ok(u_dist_lo <= dist_in_row_max && u_dist_hi <= dist_in_row_max)
}

/// Pre-screen candidate clusters for leave-one-cluster-out CR0 estimability.
///
/// On well-conditioned branches (`InterceptOnly`, `BinaryTreatment`, `EquilibratedChol`,
/// where $\kappa_2(\tilde{X}) < 10^3$), uses the certified fixed threshold
/// $\ell_g \ge 1 - 10^{-6}$ with zero column-scaling or SVD overhead when no high-leverage
/// cluster exists. On the `ColPivQrSolver` fallback branch, computes $\sigma_{\min}(\tilde{X})$
/// of the column-RMS-equilibrated full design and tightens the threshold dynamically to
/// $\tau(\tilde{X}) = \max(0,\, 1 - \max(10^{-6},\, 4 m p (\text{tol\_hi}/\sigma_{\min}(\tilde{X}))^2))$,
/// guaranteeing both $|\hat{\ell}_g - \ell_g| \ll 1 - \tau$ and $\sigma_{\min}(\tilde{X}_{-g}) > \text{tol\_hi}$
/// for every skipped cluster (or recording a fallback `base_uncertainty` when $\tilde{X}$ lies
/// inside the rank-ambiguity band).
pub(crate) fn prescreen_cr0_clusters(
    context: &str,
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    codes: &[usize],
    used_qr_fallback: bool,
) -> SoResult<Option<Cr0PreScreen>> {
    const LEVERAGE_MARGIN: f64 = 1.0 - 1e-6;
    const DYNAMIC_FLOOR: f64 = 0.1;

    let m = x.nrows();
    let p = x.ncols();
    if codes.len() != m || hat_diag.len() != m {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} cluster leverage alignment"),
            expected: m,
            actual: codes.len().min(hat_diag.len()),
        });
    }

    let mut cluster_counts = vec![0usize; root_n_clusters];
    let mut cluster_leverage = vec![0.0_f64; root_n_clusters];
    for (&g, &h_i) in codes.iter().zip(hat_diag.iter()) {
        if !h_i.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{context}: non-finite leverage diagonal"
            )));
        }
        let Some(count_slot) = cluster_counts.get_mut(g) else {
            return Err(SoError::InvalidInput(format!(
                "{context}: cluster code {g} out of bounds for {root_n_clusters} root cluster(s)"
            )));
        };
        *count_slot += 1;
        cluster_leverage[g] += h_i;
    }

    let active_clusters = cluster_counts.iter().filter(|&&c| c > 0).count();
    if active_clusters < 2 {
        // Fewer than 2 active clusters is already rejected by `so-infer` on CR0 requests.
        return Ok(None);
    }

    let compute_col_scales = || -> SoResult<(Vec<f64>, Vec<f64>)> {
        let sqrt_m = (m as f64).sqrt();
        let mut col_max_abs = vec![0.0_f64; p];
        let mut col_rms_scale = vec![0.0_f64; p];
        let mut col_buf = vec![0.0_f64; m];
        for j in 0..p {
            let mut max_abs = 0.0_f64;
            for i in 0..m {
                max_abs = max_abs.max(x[(i, j)].abs());
            }
            if !max_abs.is_finite() || max_abs == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "{context}: design column {j} is identically zero"
                )));
            }
            for (i, slot) in col_buf.iter_mut().enumerate() {
                *slot = x[(i, j)] / max_abs;
            }
            let scaled_norm = l2_norm(&col_buf);
            if !scaled_norm.is_finite() || scaled_norm == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: non-finite column norm at column {j}"
                )));
            }
            col_max_abs[j] = max_abs;
            col_rms_scale[j] = sqrt_m / scaled_norm;
        }
        Ok((col_max_abs, col_rms_scale))
    };

    if !used_qr_fallback {
        let candidates: Vec<usize> = (0..root_n_clusters)
            .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= LEVERAGE_MARGIN)
            .collect();
        if candidates.is_empty() {
            return Ok(None);
        }
        let (col_max_abs, col_rms_scale) = compute_col_scales()?;
        return Ok(Some(Cr0PreScreen {
            cluster_counts,
            candidates,
            col_max_abs,
            col_rms_scale,
            base_uncertainty: None,
        }));
    }

    // ColPivQrSolver fallback branch: guard against Householder QR subspace rotation and
    // condition-number amplification depressing `hat_diag` below `1 - 1e-6`.
    let (col_max_abs, col_rms_scale) = compute_col_scales()?;
    let inv_sqrt_m = 1.0 / (m as f64).sqrt();
    let mut x_tilde = Mat::<f64>::zeros(m, p);
    for j in 0..p {
        let inv_norm = col_rms_scale[j] * inv_sqrt_m;
        for i in 0..m {
            x_tilde[(i, j)] = (x[(i, j)] / col_max_abs[j]) * inv_norm;
        }
    }

    let select_all_or_top = |counts: &[usize], lev: &[f64]| -> Vec<usize> {
        if active_clusters <= 10 * p {
            (0..root_n_clusters).filter(|&g| counts[g] > 0).collect()
        } else {
            (0..root_n_clusters)
                .filter(|&g| counts[g] > 0 && lev[g] >= DYNAMIC_FLOOR)
                .collect()
        }
    };

    let (candidates, base_uncertainty) = match SvdSolver::factor_thin(x_tilde.as_ref()) {
        Err(err) => (
            select_all_or_top(&cluster_counts, &cluster_leverage),
            Some(format!(
                "{context}: full-sample equilibrated SVD failed during CR0 pre-screen: {err}"
            )),
        ),
        Ok(svd) => {
            let s = svd.singular_values();
            let s_max = s.first().copied().unwrap_or(0.0);
            let s_min = if s.len() == p { s[p - 1] } else { 0.0 };
            let base_rel = (m.max(p) as f64) * f64::EPSILON;
            let s_ref = s_max.max(1.0);
            let tol_hi = (1e3 * base_rel) * s_ref;

            if !s_min.is_finite() || !s_max.is_finite() || s_min <= tol_hi {
                (
                    select_all_or_top(&cluster_counts, &cluster_leverage),
                    Some(format!(
                        "{context}: ill-conditioned design sits inside the CR0 rank-ambiguity band (sigma_min={s_min:.3e} <= tol_hi={tol_hi:.3e})"
                    )),
                )
            } else {
                let ratio = tol_hi / s_min;
                let slack = (1e-6_f64).max(4.0 * (m as f64) * (p as f64) * ratio * ratio);
                let tau = (1.0 - slack).max(0.0);
                if tau >= DYNAMIC_FLOOR {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= tau)
                        .collect();
                    if cands.is_empty() {
                        return Ok(None);
                    }
                    (cands, None)
                } else if active_clusters <= 10 * p {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0)
                        .collect();
                    (cands, None)
                } else {
                    let cands: Vec<usize> = (0..root_n_clusters)
                        .filter(|&g| cluster_counts[g] > 0 && cluster_leverage[g] >= DYNAMIC_FLOOR)
                        .collect();
                    (
                        cands,
                        Some(format!(
                            "{context}: ill-conditioned design (sigma_min={s_min:.3e}, dynamic CR0 margin {tau:.3e}) cannot certify all {active_clusters} clusters"
                        )),
                    )
                }
            }
        }
    };

    if candidates.is_empty() && base_uncertainty.is_none() {
        return Ok(None);
    }

    Ok(Some(Cr0PreScreen {
        cluster_counts,
        candidates,
        col_max_abs,
        col_rms_scale,
        base_uncertainty,
    }))
}

/// Target-specific leave-one-cluster-out CR0 estimability check across one or more target
/// columns of a full-rank whitened design matrix `x` ($m \times p$) with leverage diagonal
/// `hat_diag` and dense root cluster codes `cluster_codes` (`< root_n_clusters`).
///
/// Shares candidate-cluster leverage pre-screening and per-cluster thin SVDs across all
/// `target_cols`, merging evidence across candidate clusters under the order-independent
/// priority lattice `StructuralDependence > NumericalUncertainty > Estimable`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if any target index is `>= x.ncols()` or any cluster code
/// exceeds `root_n_clusters`, [`SoError::DimensionMismatch`] on shape mismatch, or
/// [`SoError::SingularMatrix`] / [`SoError::NumericalInstability`] if `x` or `hat_diag` is
/// degenerate or non-finite.
pub fn check_design_cr0_estimability(
    context: &str,
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    cluster_codes: &[usize],
    target_cols: &[usize],
    used_qr_fallback: bool,
) -> SoResult<Vec<Cr0Estimability>> {
    const DIST_IN_ROW_MAX: f64 = 1e-10;
    const DIST_OUT_ROW_MIN: f64 = 1e-6;

    let m = x.nrows();
    let p = x.ncols();
    for &col in target_cols {
        if col >= p {
            return Err(SoError::InvalidInput(format!(
                "{context}: target column {col} out of bounds for design with {p} column(s)"
            )));
        }
    }
    if target_cols.is_empty() {
        return Ok(Vec::new());
    }

    let Some(prescreen) = prescreen_cr0_clusters(
        context,
        x,
        hat_diag,
        root_n_clusters,
        cluster_codes,
        used_qr_fallback,
    )?
    else {
        return Ok(vec![Cr0Estimability::Estimable; target_cols.len()]);
    };

    let base_rel = (m.max(p) as f64) * f64::EPSILON;
    let n_targets = target_cols.len();
    let mut structural: Vec<Option<String>> = vec![None; n_targets];
    let mut first_uncertainty: Vec<Option<String>> = vec![prescreen.base_uncertainty; n_targets];

    for g in prescreen.candidates {
        if structural.iter().all(Option::is_some) {
            break;
        }
        let remaining = m.saturating_sub(prescreen.cluster_counts[g]);
        if remaining == 0 {
            for slot in &mut structural {
                slot.get_or_insert_with(|| {
                    format!(
                        "{context}: target coefficient depends on a single cluster (no observations remain without that cluster)"
                    )
                });
            }
            break;
        }

        // Exact-zero target column on X_{-g} is immediate structural dependence.
        let mut need_svd = false;
        for (t_idx, &column_index) in target_cols.iter().enumerate() {
            if structural[t_idx].is_some() {
                continue;
            }
            let target_nonzero = cluster_codes
                .iter()
                .enumerate()
                .any(|(i, &code)| code != g && x[(i, column_index)] != 0.0);
            if !target_nonzero {
                structural[t_idx] = Some(format!(
                    "{context}: target coefficient (column {column_index}) is not estimable when one cluster is removed (target column vanishes outside that cluster)"
                ));
            } else {
                need_svd = true;
            }
        }
        if !need_svd {
            continue;
        }

        let inv_sqrt_rem = 1.0 / (remaining as f64).sqrt();
        let mut x_minus_g = Mat::<f64>::zeros(remaining, p);
        let mut dst = 0usize;
        for (i, &code) in cluster_codes.iter().enumerate() {
            if code == g {
                continue;
            }
            for j in 0..p {
                x_minus_g[(dst, j)] = (x[(i, j)] / prescreen.col_max_abs[j])
                    * prescreen.col_rms_scale[j]
                    * inv_sqrt_rem;
            }
            dst += 1;
        }

        let svd = match SvdSolver::factor_thin(x_minus_g.as_ref()) {
            Ok(s) => s,
            Err(err) => {
                for (t_idx, &column_index) in target_cols.iter().enumerate() {
                    if structural[t_idx].is_none() {
                        first_uncertainty[t_idx].get_or_insert_with(|| {
                            format!(
                                "leave-one-cluster-out SVD failed for column {column_index}: {err}"
                            )
                        });
                    }
                }
                continue;
            }
        };
        let s = svd.singular_values();
        let s_max = s.first().copied().unwrap_or(0.0);
        let s_ref = s_max.max(1.0);
        let tol_lo = base_rel * s_ref;
        let tol_hi = (1e3 * base_rel) * s_ref;

        let rank_lo = if s_max > 0.0 {
            s.iter().filter(|&&sv| sv > tol_lo).count()
        } else {
            0
        };
        let rank_hi = if s_max > 0.0 {
            s.iter().filter(|&&sv| sv > tol_hi).count()
        } else {
            0
        };

        for (t_idx, &column_index) in target_cols.iter().enumerate() {
            if structural[t_idx].is_some() {
                continue;
            }
            let dist_lo = target_null_distance(svd.v(), rank_lo, column_index);
            let dist_hi = target_null_distance(svd.v(), rank_hi, column_index);

            if dist_lo >= DIST_OUT_ROW_MIN && dist_hi >= DIST_OUT_ROW_MIN {
                structural[t_idx] = Some(format!(
                    "{context}: target coefficient (column {column_index}) is not estimable when one cluster is removed (single-cluster structural dependence)"
                ));
                continue;
            }

            if dist_lo <= DIST_IN_ROW_MAX && dist_hi <= DIST_IN_ROW_MAX {
                if rank_lo == p && rank_hi == p {
                    continue;
                }
                // Deleted design dropped rank (or sits near full-rank cutoff): cross-check
                // unit-norm-balanced nonzero columns via rank(A) - rank(A_{\j}) == 1 so a tiny
                // nonzero link (e.g. 2^-36) cannot mask single-cluster dependence.
                match confirm_estimable_unit_scaled_complement(
                    x,
                    cluster_codes,
                    g,
                    remaining,
                    column_index,
                    DIST_IN_ROW_MAX,
                ) {
                    Ok(true) => continue,
                    Ok(false) => {
                        first_uncertainty[t_idx].get_or_insert_with(|| {
                            format!(
                                "leave-one-cluster-out estimability for column {column_index} has conflicting full-sample vs unit-column rank-drop evidence (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                            )
                        });
                    }
                    Err(msg) => {
                        first_uncertainty[t_idx].get_or_insert(msg);
                    }
                }
                continue;
            }

            first_uncertainty[t_idx].get_or_insert_with(|| {
                format!(
                    "leave-one-cluster-out estimability for column {column_index} is numerically ambiguous near the rank tolerance (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                )
            });
        }
    }

    Ok(structural
        .into_iter()
        .zip(first_uncertainty)
        .map(|(dep, unc)| {
            if let Some(reason) = dep {
                Cr0Estimability::StructuralDependence(reason)
            } else if let Some(reason) = unc {
                Cr0Estimability::NumericalUncertainty(reason)
            } else {
                Cr0Estimability::Estimable
            }
        })
        .collect())
}

/// Target-specific leave-one-cluster-out estimability check for CR0 inference.
pub(crate) fn check_ols_cr0_estimability(
    x: MatRef<'_, f64>,
    hat_diag: &[f64],
    root_n_clusters: usize,
    cluster_codes: impl ExactSizeIterator<Item = usize>,
    column_index: usize,
    used_qr_fallback: bool,
) -> SoResult<Cr0Estimability> {
    let codes: Vec<usize> = cluster_codes.collect();
    let mut outcomes = check_design_cr0_estimability(
        "OlsModel::estimate",
        x,
        hat_diag,
        root_n_clusters,
        &codes,
        &[column_index],
        used_qr_fallback,
    )?;
    Ok(outcomes.pop().unwrap_or(Cr0Estimability::Estimable))
}

/// Weighted Least Squares (WLS) estimator solving $\min_\beta \sum_i w_i (y_i - x_i^\top \beta)^2$
/// via column-pivoted QR on $(\sqrt{W} X, \sqrt{W} y)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct WlsModel;

impl WlsModel {
    /// Fit WLS with non-negative analytic precision weights `weights` (length $n$, positive sum).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, any weight is negative, or weights sum to zero.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: &[f64],
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        let (n, _) = validate_xy("WlsModel::fit", x, y)?;
        if weights.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "WlsModel::fit weights".to_owned(),
                expected: n,
                actual: weights.len(),
            });
        }
        let typed = Weights::analytic(weights.to_vec())?;
        Self::fit_weighted(x, y, &typed, MissingPolicy::Raise, None, col_names)
    }

    /// Fit WLS with typed observation [`Weights`] (`Uniform`, `Frequency`, `Analytic`, `Sampling`),
    /// explicit [`MissingPolicy`] (`Raise` or `Omit`), and optional covariance request [`VcovRequest`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs/weights, `MissingPolicy::Propagate`, or
    /// incompatible `Weights × VcovKind` combinations (e.g., `Sampling + Homoskedastic`).
    pub fn fit_weighted(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: &Weights,
        missing: MissingPolicy,
        vcov: Option<&VcovRequest<'_>>,
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        OlsModel::fit_with_options(x, y, weights, missing, vcov, col_names)
    }
}

fn validate_vcov_cluster_len(vcov: Option<&VcovRequest<'_>>, n_raw: usize) -> SoResult<()> {
    let Some(req) = vcov else {
        return Ok(());
    };
    if let Some(ref spec) = req.cluster {
        match spec {
            ClusterSpec::OneWay(c) => {
                if c.len() != n_raw {
                    return Err(SoError::DimensionMismatch {
                        context: "OneWay cluster".to_owned(),
                        expected: n_raw,
                        actual: c.len(),
                    });
                }
            }
            ClusterSpec::MultiWay(ways) => {
                for (dim_idx, w) in ways.iter().enumerate() {
                    if w.len() != n_raw {
                        return Err(SoError::DimensionMismatch {
                            context: format!("MultiWay cluster dimension {dim_idx}"),
                            expected: n_raw,
                            actual: w.len(),
                        });
                    }
                }
            }
            ClusterSpec::DriscollKraay { time_ids, .. } => {
                if time_ids.len() != n_raw {
                    return Err(SoError::DimensionMismatch {
                        context: "DriscollKraay time_ids".to_owned(),
                        expected: n_raw,
                        actual: time_ids.len(),
                    });
                }
            }
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper assembling retained weighted linear regression with equilibrated weights"
)]
fn fit_weighted_retained(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: &Weights,
    n_obs_raw: usize,
    has_interior_omission: bool,
    vcov: Option<&VcovRequest<'_>>,
    col_names: Vec<String>,
    encoding: Option<FormulaEncoding>,
) -> SoResult<LinearFit> {
    let n = x.nrows();
    let p = x.ncols();
    let n_eff = weights.n_eff(n)?;
    let (w_eq_opt, weight_scale) = equilibrate_full_weights(weights, n)?;

    if w_eq_opt.is_none() {
        let precomputed = if p >= 2 && n >= 4 * p {
            Some(prepare_ols_pass1(x, y)?)
        } else {
            None
        };
        return assemble_linear_fit_with_pass1(
            LinearFitComponents {
                x_orig: x,
                y_orig: y,
                x_eff: x,
                y_eff: y,
                is_unweighted: true,
                col_names,
                weights: None,
                weight_kind: WeightKind::Uniform,
                weight_scale: 1.0,
                n_obs_raw,
                n_eff,
                has_interior_omission,
                vcov_request: vcov,
                log_lik_adjust: 0.0,
                encoding,
            },
            precomputed,
        );
    }

    let w_eq = w_eq_opt.unwrap_or_default();
    let mut sqrt_w = Vec::with_capacity(n);
    let mut log_w_eq_sum = 0.0_f64;
    for &wi in &w_eq {
        if wi > 0.0 {
            log_w_eq_sum += wi.ln();
        }
        sqrt_w.push(wi.sqrt());
    }
    let x_w = Mat::from_fn(n, p, |i, j| sqrt_w[i] * x[(i, j)]);
    let y_w: Vec<f64> = y
        .iter()
        .zip(sqrt_w.iter())
        .map(|(&yi, &sw)| sw * yi)
        .collect();
    let log_lik_adjust = if weights.kind() == WeightKind::Analytic {
        0.5 * log_w_eq_sum
    } else {
        0.0
    };

    assemble_linear_fit(LinearFitComponents {
        x_orig: x,
        y_orig: y,
        x_eff: x_w.as_ref(),
        y_eff: &y_w,
        is_unweighted: false,
        col_names,
        weights: Some(w_eq),
        weight_kind: weights.kind(),
        weight_scale,
        n_obs_raw,
        n_eff,
        has_interior_omission,
        vcov_request: vcov,
        log_lik_adjust,
        encoding,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper slicing VcovRequest cluster/time_ids to listwise kept_rows"
)]
fn fit_weighted_retained_with_sliced_vcov(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: &Weights,
    n_obs_raw: usize,
    has_interior_omission: bool,
    kept_rows: &[usize],
    vcov: Option<&VcovRequest<'_>>,
    col_names: Vec<String>,
    encoding: Option<FormulaEncoding>,
) -> SoResult<LinearFit> {
    let Some(req) = vcov else {
        return fit_weighted_retained(
            x,
            y,
            weights,
            n_obs_raw,
            has_interior_omission,
            None,
            col_names,
            encoding,
        );
    };
    let mut c1_buf: Vec<usize> = Vec::new();
    let mut cm_buf: Vec<Vec<usize>> = Vec::new();
    let mut tid_buf: Vec<usize> = Vec::new();
    let mut dk_lags: Option<usize> = None;
    let tag = match &req.cluster {
        Some(ClusterSpec::OneWay(c)) => {
            c1_buf = kept_rows.iter().map(|&i| c[i]).collect();
            1u8
        }
        Some(ClusterSpec::MultiWay(ways)) => {
            cm_buf = ways
                .iter()
                .map(|w| kept_rows.iter().map(|&i| w[i]).collect())
                .collect();
            2u8
        }
        Some(ClusterSpec::DriscollKraay { time_ids, lags }) => {
            tid_buf = kept_rows.iter().map(|&i| time_ids[i]).collect();
            dk_lags = *lags;
            3u8
        }
        None => 0u8,
    };
    let cm_refs: Vec<&[usize]> = cm_buf.iter().map(Vec::as_slice).collect();
    let mut sliced_req = req.clone();
    sliced_req.cluster = match tag {
        1 => Some(ClusterSpec::OneWay(&c1_buf)),
        2 => Some(ClusterSpec::MultiWay(cm_refs)),
        3 => Some(ClusterSpec::DriscollKraay {
            time_ids: &tid_buf,
            lags: dk_lags,
        }),
        _ => None,
    };
    sliced_req.hat_diag = None;
    sliced_req.weights = None;
    fit_weighted_retained(
        x,
        y,
        weights,
        n_obs_raw,
        has_interior_omission,
        Some(&sliced_req),
        col_names,
        encoding,
    )
}

/// Generalized Least Squares (GLS) estimator with known SPD error covariance $\Sigma = L L^\top$
/// via exact Cholesky whitening $(L^{-1} X, L^{-1} y)$ followed by column-pivoted QR.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlsModel;

impl GlsModel {
    /// Fit GLS given SPD error covariance matrix `sigma_cov` ($n \times n$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `sigma_cov` is not $n \times n$ SPD or inputs are invalid.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        sigma_cov: MatRef<'_, f64>,
        col_names: Option<&[String]>,
    ) -> SoResult<LinearFit> {
        let (n, p) = validate_xy("GlsModel::fit", x, y)?;
        if sigma_cov.nrows() != n || sigma_cov.ncols() != n {
            return Err(SoError::DimensionMismatch {
                context: "GlsModel::fit sigma_cov".to_owned(),
                expected: n,
                actual: if sigma_cov.nrows() != n {
                    sigma_cov.nrows()
                } else {
                    sigma_cov.ncols()
                },
            });
        }
        let chol = CholeskySolver::factor(sigma_cov)?;
        let x_white = chol.solve_lower_mat(x)?;
        let y_white = col_to_vec(chol.solve_lower(col_ref_from_slice(y))?.as_ref());
        let names = resolve_col_names(p, col_names)?;

        assemble_linear_fit(LinearFitComponents {
            x_orig: x,
            y_orig: y,
            x_eff: x_white.as_ref(),
            y_eff: &y_white,
            is_unweighted: false,
            col_names: names,
            weights: None,
            weight_kind: WeightKind::Uniform,
            weight_scale: 1.0,
            n_obs_raw: n,
            n_eff: n as f64,
            has_interior_omission: false,
            vcov_request: None,
            log_lik_adjust: -0.5 * chol.log_det(),
            encoding: None,
        })
    }
}

/// Fitted GLSAR (iterated Prais–Winsten / Cochrane–Orcutt AR($p$) GLS) result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlsarFit {
    /// Underlying GLS linear regression fit evaluated at the terminal $\hat{\rho}$.
    pub fit: LinearFit,
    /// Estimated autoregressive error coefficients $\hat{\rho} = (\hat{\rho}_1, \dots, \hat{\rho}_p)$.
    pub rho: Vec<f64>,
    /// Number of feasible-GLS iterations completed.
    pub iterations: usize,
    /// Whether $\|\hat{\rho}^{(t)} - \hat{\rho}^{(t-1)}\|_\infty \le \text{tol}$ was achieved.
    pub converged: bool,
}

/// Exact Schur–Cohn / reverse Levinson–Durbin causal stationarity check for AR($p$)
/// polynomial $1 - \sum_{k=1}^p \rho_k z^k$, requiring all reflection coefficients $|\kappa_m| < 0.999$.
fn is_stationary_ar(rho: &[f64]) -> bool {
    let p = rho.len();
    if p == 0 || !rho.iter().all(|v| v.is_finite()) {
        return false;
    }
    let mut a = rho.to_vec();
    for m in (1..=p).rev() {
        let kappa = a[m - 1];
        if !kappa.is_finite() || kappa.abs() >= 0.999 {
            return false;
        }
        if m > 1 {
            let denom = 1.0 - kappa * kappa;
            let mut prev = vec![0.0_f64; m - 1];
            for k in 0..(m - 1) {
                prev[k] = (a[k] + kappa * a[m - 2 - k]) / denom;
            }
            a = prev;
        }
    }
    true
}

/// Burg's maximum-entropy AR($p$) estimator guaranteed to produce causally stationary
/// reflection coefficients $|\kappa_m| \le 0.999 < 1$ for every order $p \ge 1$.
fn burg_stationary_ar(resid: &[f64], order: usize) -> Vec<f64> {
    let n = resid.len();
    let mut ef = resid.to_vec();
    let mut eb = resid.to_vec();
    let mut a = Vec::with_capacity(order);

    for m in 1..=order {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for t in m..n {
            num += ef[t] * eb[t - 1];
            den += ef[t] * ef[t] + eb[t - 1] * eb[t - 1];
        }
        let kappa = if den > 0.0 && den.is_finite() {
            (2.0 * num / den).clamp(-0.999, 0.999)
        } else {
            0.0
        };
        let mut a_new = vec![0.0_f64; m];
        for k in 0..(m - 1) {
            a_new[k] = a[k] - kappa * a[m - 2 - k];
        }
        a_new[m - 1] = kappa;
        a = a_new;

        for t in (m..n).rev() {
            let ef_prev = ef[t];
            let eb_prev = eb[t - 1];
            ef[t] = ef_prev - kappa * eb_prev;
            eb[t] = eb_prev - kappa * ef_prev;
        }
    }
    a
}

/// Generalized Least Squares with AR($p$) errors via iterated Prais–Winsten ($p = 1$) or
/// Cochrane–Orcutt ($p \ge 2$).
#[derive(Debug, Clone, Copy, Default)]
pub struct GlsarModel;

impl GlsarModel {
    /// Fit GLS with AR(`rho_order`) disturbances iteratively.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `rho_order == 0`, `max_iter == 0`, `tol <= 0`, or sample size is
    /// insufficient.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        rho_order: usize,
        max_iter: usize,
        tol: f64,
    ) -> SoResult<GlsarFit> {
        let (n, p) = validate_xy("GlsarModel::fit", x, y)?;
        if rho_order == 0 {
            return Err(SoError::InvalidInput(
                "GlsarModel::fit requires rho_order >= 1".to_owned(),
            ));
        }
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GlsarModel::fit requires max_iter >= 1".to_owned(),
            ));
        }
        validate_positive("tol", tol)?;
        let min_obs = p + rho_order + 2;
        if n < min_obs {
            return Err(SoError::InsufficientObservations {
                context: "GlsarModel::fit".to_owned(),
                required: min_obs,
                actual: n,
            });
        }

        let initial = OlsModel::fit(x, y, None)?;
        let mut resid = initial.residuals;
        let mut rho = vec![0.0_f64; rho_order];
        let mut converged = false;
        let mut iterations = 0usize;
        let names = resolve_col_names(p, None)?;

        let mut last_fit = None;
        for iter in 0..max_iter {
            iterations = iter + 1;

            // Estimate AR(rho_order) on current residuals via equilibrated QR, falling back to
            // Burg's strictly stationary AR(p) estimator whenever raw lag OLS leaves the causal
            // stationary region (|kappa_m| >= 0.999).
            let m = n - rho_order;
            let lag_x = Mat::from_fn(m, rho_order, |t, k| resid[t + rho_order - 1 - k]);
            let lag_y = &resid[rho_order..];
            let (ar_qr, ar_scales, ar_zero, _) = factor_equilibrated_qr_mat(lag_x.as_ref(), m)?;
            let mut rho_new = if ar_qr.rank() == rho_order && !ar_zero.iter().any(|&z| z) {
                let raw_eq = col_to_vec(ar_qr.solve_ls(col_ref_from_slice(lag_y))?.as_ref());
                raw_eq
                    .into_iter()
                    .zip(ar_scales.iter())
                    .map(|(v, &s)| v / s)
                    .collect::<Vec<f64>>()
            } else {
                burg_stationary_ar(&resid, rho_order)
            };
            if rho_order == 1 {
                rho_new[0] = rho_new[0].clamp(-0.999, 0.999);
            } else if !is_stationary_ar(&rho_new) {
                rho_new = burg_stationary_ar(&resid, rho_order);
            }

            let diff = rho_new
                .iter()
                .zip(rho.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            rho = rho_new;

            // Apply Prais-Winsten (order 1, exact full sample) or Cochrane-Orcutt (order >= 2).
            let (fit_now, new_resid) = if rho_order == 1 {
                let r1 = rho[0];
                let scale0 = (1.0 - r1 * r1).sqrt();
                let x_star = Mat::from_fn(n, p, |t, j| {
                    if t == 0 {
                        scale0 * x[(0, j)]
                    } else {
                        x[(t, j)] - r1 * x[(t - 1, j)]
                    }
                });
                let mut y_star = Vec::with_capacity(n);
                y_star.push(scale0 * y[0]);
                for t in 1..n {
                    y_star.push(y[t] - r1 * y[t - 1]);
                }
                let fit = assemble_linear_fit(LinearFitComponents {
                    x_orig: x,
                    y_orig: y,
                    x_eff: x_star.as_ref(),
                    y_eff: &y_star,
                    is_unweighted: false,
                    col_names: names.clone(),
                    weights: None,
                    weight_kind: WeightKind::Uniform,
                    weight_scale: 1.0,
                    n_obs_raw: n,
                    n_eff: n as f64,
                    has_interior_omission: false,
                    vcov_request: None,
                    log_lik_adjust: 0.5 * (1.0 - r1 * r1).ln(),
                    encoding: None,
                })?;
                let res = fit.residuals.clone();
                (fit, res)
            } else {
                let x_sub = Mat::from_fn(m, p, |t, j| x[(t + rho_order, j)]);
                let y_sub = &y[rho_order..];
                let x_star = Mat::from_fn(m, p, |t, j| {
                    let idx = t + rho_order;
                    let mut val = x[(idx, j)];
                    for (k, &rk) in rho.iter().enumerate() {
                        val -= rk * x[(idx - 1 - k, j)];
                    }
                    val
                });
                let mut y_star = Vec::with_capacity(m);
                for t in 0..m {
                    let idx = t + rho_order;
                    let mut val = y[idx];
                    for (k, &rk) in rho.iter().enumerate() {
                        val -= rk * y[idx - 1 - k];
                    }
                    y_star.push(val);
                }
                let fit = assemble_linear_fit(LinearFitComponents {
                    x_orig: x_sub.as_ref(),
                    y_orig: y_sub,
                    x_eff: x_star.as_ref(),
                    y_eff: &y_star,
                    is_unweighted: false,
                    col_names: names.clone(),
                    weights: None,
                    weight_kind: WeightKind::Uniform,
                    weight_scale: 1.0,
                    n_obs_raw: m,
                    n_eff: m as f64,
                    has_interior_omission: false,
                    vcov_request: None,
                    log_lik_adjust: 0.0,
                    encoding: None,
                })?;
                let full_fitted = mat_vec_mul(x, &fit.coefficients)?;
                let res: Vec<f64> = y
                    .iter()
                    .zip(full_fitted.iter())
                    .map(|(&yi, &fi)| yi - fi)
                    .collect();
                (fit, res)
            };

            resid = new_resid;
            last_fit = Some(fit_now);
            if diff <= tol {
                converged = true;
                break;
            }
        }

        let fit = last_fit.ok_or_else(|| {
            SoError::NumericalInstability("GlsarModel failed to produce a fit".to_owned())
        })?;
        Ok(GlsarFit {
            fit,
            rho,
            iterations,
            converged,
        })
    }
}

/// Fitted equality-constrained Restricted Least Squares ($\min \|y - X \beta\|_2^2$ s.t. $R \beta = q$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestrictedLsFit {
    /// Constrained parameter estimates $\hat{\beta}_R$.
    pub coefficients: Vec<f64>,
    /// Lagrange multipliers $\hat{\lambda}$ for the $m$ linear constraints.
    pub lagrange_multipliers: Vec<f64>,
    /// Asymptotic covariance matrix $\hat{\sigma}_R^2 (B - B R^\top (R B R^\top)^{-1} R B)$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors of $\hat{\beta}_R$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// 95% confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Restricted fitted values $X \hat{\beta}_R$.
    pub fitted: Vec<f64>,
    /// Restricted residuals $y - X \hat{\beta}_R$.
    pub residuals: Vec<f64>,
    /// Restricted residual sum of squares.
    pub rss: f64,
    /// Restricted residual standard error $\hat{\sigma}_R$.
    pub sigma: f64,
    /// Restricted residual degrees of freedom `n - rank + n_restrictions`.
    pub df_resid: f64,
    /// Exact $F$-test comparing the restricted fit against unrestricted OLS.
    pub restriction_test: HypothesisTest,
}

/// Equality-constrained Restricted Least Squares solver ($R \beta = q$).
#[derive(Debug, Clone, Copy, Default)]
pub struct RestrictedLsModel;

impl RestrictedLsModel {
    /// Fit OLS subject to exact linear equality constraints $R \beta = q$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are invalid, $R$ has incompatible dimensions, or
    /// $R (X^\top X)^+ R^\top$ is singular.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        r_mat: MatRef<'_, f64>,
        q_vec: &[f64],
    ) -> SoResult<RestrictedLsFit> {
        let (n, p) = validate_xy("RestrictedLsModel::fit", x, y)?;
        let m = r_mat.nrows();
        if m == 0 {
            return Err(SoError::InvalidInput(
                "RestrictedLsModel::fit requires at least one constraint row".to_owned(),
            ));
        }
        if r_mat.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "RestrictedLsModel::fit R columns".to_owned(),
                expected: p,
                actual: r_mat.ncols(),
            });
        }
        if q_vec.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "RestrictedLsModel::fit q length".to_owned(),
                expected: m,
                actual: q_vec.len(),
            });
        }
        validate_finite_mat("r_mat", r_mat)?;
        validate_finite_slice("q_vec", q_vec)?;

        // Column-equilibrate X by exact powers of two and transform constraints R_tilde = R D_X^{-1},
        // then row-equilibrate R_tilde so X_eq, R_eq, and M_eq = R_eq B_eq R_eq^T stay O(1).
        let (qr_x, x_scales, x_zero, x_eq) = factor_equilibrated_qr_mat(x, n)?;
        let rank = qr_x.rank();
        if rank < p || x_zero.iter().any(|&z| z) {
            return Err(SoError::SingularMatrix(format!(
                "RestrictedLsModel::fit requires full-column-rank X (rank {rank} < {p})"
            )));
        }
        let df_unres = (n as f64) - (rank as f64);
        if df_unres <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "RestrictedLsModel::fit unrestricted baseline".to_owned(),
                required: rank + 1,
                actual: n,
            });
        }

        let mut r_row_scales = Vec::with_capacity(m);
        let mut r_eq = Mat::<f64>::zeros(m, p);
        let mut q_eq = Vec::with_capacity(m);
        for k in 0..m {
            let mut row_max = 0.0_f64;
            for j in 0..p {
                let v = (r_mat[(k, j)] / x_scales[j]).abs();
                row_max = row_max.max(v);
            }
            if row_max == 0.0 || !row_max.is_finite() {
                return Err(SoError::SingularMatrix(format!(
                    "RestrictedLsModel::fit: constraint row {k} is identically zero"
                )));
            }
            let rs = so_linalg::exact_pow2_scale(row_max);
            r_row_scales.push(rs);
            for j in 0..p {
                r_eq[(k, j)] = (r_mat[(k, j)] / x_scales[j]) / rs;
            }
            q_eq.push(q_vec[k] / rs);
        }
        let qr_r = ColPivQrSolver::factor(
            r_eq.as_ref().transpose(),
            Some((p.max(m) as f64) * f64::EPSILON),
        )?;
        if qr_r.rank() < m {
            return Err(SoError::SingularMatrix(format!(
                "RestrictedLsModel::fit: constraint matrix R is rank-deficient (rank {} < {m})",
                qr_r.rank()
            )));
        }

        let beta_ols_eq = col_to_vec(qr_x.solve_ls(col_ref_from_slice(y))?.as_ref());
        let bread_eq = qr_x.xtx_pinv()?;

        // M_eq = R_eq B_eq R_eq^T (m x m SPD).
        let rb_eq = mat_mul(r_eq.as_ref(), bread_eq.as_ref())?;
        let mut m_eq = mat_mul_t(rb_eq.as_ref(), r_eq.as_ref())?;
        symmetrize(&mut m_eq)?;
        let chol_m = CholeskySolver::factor(m_eq.as_ref())?;

        let r_beta_eq = mat_vec_mul(r_eq.as_ref(), &beta_ols_eq)?;
        let gap_eq: Vec<f64> = r_beta_eq
            .iter()
            .zip(q_eq.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let lambda_eq = col_to_vec(chol_m.solve(col_ref_from_slice(&gap_eq))?.as_ref());

        // beta_R_eq = beta_OLS_eq - (R_eq B_eq)^T lambda_eq.
        let mut beta_r_eq = beta_ols_eq.clone();
        mat_vec_update(
            1.0,
            &mut beta_r_eq,
            -1.0,
            rb_eq.as_ref().transpose(),
            &lambda_eq,
        )?;
        let coefficients: Vec<f64> = beta_r_eq
            .iter()
            .zip(x_scales.iter())
            .map(|(&b, &s)| b / s)
            .collect();
        let lagrange_multipliers: Vec<f64> = lambda_eq
            .iter()
            .zip(r_row_scales.iter())
            .map(|(&l, &rs)| l / rs)
            .collect();

        let fitted_u = mat_vec_mul(x_eq.as_ref(), &beta_ols_eq)?;
        let rss_u: f64 = y
            .iter()
            .zip(fitted_u.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();

        let fitted = mat_vec_mul(x_eq.as_ref(), &beta_r_eq)?;
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let rss: f64 = residuals.iter().map(|&r| r * r).sum();

        let df_resid = df_unres + (m as f64);
        let sigma2 = rss / df_resid;
        let sigma = sigma2.sqrt();

        // Exact restricted covariance in equilibrated coordinates, then unscaled via D_X^{-1} V_eq D_X^{-1}.
        let m_inv_rb = chol_m.solve_mat(rb_eq.as_ref())?;
        let mut vcov = mat_mul(rb_eq.as_ref().transpose(), m_inv_rb.as_ref())?;
        for i in 0..p {
            for j in i..p {
                let proj = vcov[(i, j)];
                let val = (sigma2 * (bread_eq[(i, j)] - proj)) / (x_scales[i] * x_scales[j]);
                vcov[(i, j)] = val;
                vcov[(j, i)] = val;
            }
        }
        symmetrize(&mut vcov)?;

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&coefficients, &std_errors, df_resid, 0.05)?;

        let mf = m as f64;
        let f_stat = if rss_u > 0.0 {
            ((rss - rss_u).max(0.0) / mf) / (rss_u / df_unres)
        } else if rss > 1e-24 {
            f64::INFINITY
        } else {
            0.0
        };
        let f_p = FisherF::new(mf, df_unres)?.sf(f_stat).clamp(0.0, 1.0);
        let restriction_test = HypothesisTest {
            test_name: "Linear restriction F-test".to_owned(),
            statistic: f_stat,
            p_value: f_p,
            df: Some(mf),
            alternative: so_core::Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };

        Ok(RestrictedLsFit {
            coefficients,
            lagrange_multipliers,
            vcov,
            std_errors,
            t_values,
            p_values,
            conf_int,
            fitted,
            residuals,
            rss,
            sigma,
            df_resid,
            restriction_test,
        })
    }
}

/// Configuration for [`RollingOls::fit_with_config`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RollingOlsConfig {
    /// Missing-value policy (`MissingPolicy::Raise` default).
    ///
    /// Under `MissingPolicy::Omit`, any row with a `NaN` in `x` or `y` is omitted from
    /// windows containing it while `±Inf` still raises [`SoError::NonFiniteInput`].
    /// `MissingPolicy::Propagate` is rejected with [`SoError::InvalidInput`].
    pub missing_policy: MissingPolicy,
    /// Optional non-negative observation weights of length `n` (`w_t == 0.0` omits row `t`).
    pub weights: Option<Vec<f64>>,
    /// Minimum active observations required per window to emit finite estimates
    /// (defaults to `None`, meaning `p + 1`). Windows with fewer active rows or with
    /// `n_eff <= rank` or `rank == 0` emit `NaN` rows with exact `n_obs` and `rank`.
    pub min_n_obs: Option<usize>,
}

impl Default for RollingOlsConfig {
    fn default() -> Self {
        Self {
            missing_policy: MissingPolicy::Raise,
            weights: None,
            min_n_obs: None,
        }
    }
}

/// Rolling-window OLS / WLS estimation results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RollingOlsResult {
    /// Rolling coefficient estimates of shape `(n - window + 1, p)`.
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Rolling homoskedastic standard errors of shape `(n - window + 1, p)`.
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Rolling $R^2$ per window.
    pub r_squared: Vec<f64>,
    /// Rolling residual standard error $\hat{\sigma}$ per window.
    pub sigma: Vec<f64>,
    /// Per-window numerical rank $r_w \in \{0, \dots, p\}$ of the active design matrix.
    pub rank: Vec<usize>,
    /// Per-window active observation count $n_{\text{eff}, w} \in \{0, \dots, W\}$.
    pub n_obs: Vec<usize>,
    /// Rolling window length.
    pub window: usize,
}

/// Hybrid dispatch crossover $W^*(p) = \max(20, 2 p)$ (empirically calibrated in `--release`
/// across $p \in \{2, 3, 8, 16\}$): windows $W \le W^*(p)$ use zero-copy lean column-equilibrated
/// QR (`DirectLeanQr`), while $W > W^*(p)$ use subtraction-free Anchored Two-Stack Augmented
/// Orthogonal QR (`TwoStackQr`) in $O(T p^3)$ amortized time independent of $W$.
#[inline]
const fn rolling_twostack_threshold(p: usize) -> usize {
    let thresh = 2 * p;
    if thresh > 20 { thresh } else { 20 }
}

/// Reusable zero-allocation scratch buffers for [`WindowQrNode`] streaming QR updates/merges.
struct TwoStackQrScratch {
    row_buf: Vec<f64>,
    v_scratch: Vec<f64>,
    r_tmp: Mat<f64>,
}

impl TwoStackQrScratch {
    fn new(d: usize) -> Self {
        Self {
            row_buf: vec![0.0_f64; d],
            v_scratch: vec![0.0_f64; d],
            r_tmp: Mat::<f64>::zeros(d, d),
        }
    }
}

#[inline]
fn zero_mat(m: &mut Mat<f64>) {
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            m[(i, j)] = 0.0;
        }
    }
}

#[inline]
fn copy_mat(dst: &mut Mat<f64>, src: MatRef<'_, f64>) {
    for j in 0..src.ncols() {
        for i in 0..src.nrows() {
            dst[(i, j)] = src[(i, j)];
        }
    }
}

#[inline]
fn map_streaming_qr_err(err: SoError, context: &str) -> SoError {
    match err {
        SoError::NonFiniteInput { .. } => SoError::NumericalInstability(format!(
            "{context} triangular QR accumulation overflowed finite precision"
        )),
        other => other,
    }
}

/// Associative, subtraction-free block summary node for Anchored `TwoStackQr`.
#[derive(Clone)]
struct WindowQrNode {
    /// Upper-triangular `(p + 1) x (p + 1)` QR factor of
    /// `[W^{1/2} X, W^{1/2} (y - y_anchor * x_{anchor_col})]`.
    r_aug: Mat<f64>,
    n_eff: usize,
    w_sum: f64,
    /// Active exact constant anchor `(column_index, constant_column_value)`.
    anchor: Option<(usize, f64)>,
    y_anchor: f64,
    y_mean_rel: f64,
    /// Overflow/underflow-safe $\sqrt{M_{2, y}} = \sqrt{\sum w_i (y_i - \bar y_w)^2}$.
    y_m2_sqrt: f64,
    /// Overflow/underflow-safe $\sqrt{\sum w_i y_i^2}$ for uncentered $R^2$.
    y_ss_sqrt: f64,
    col_min: Vec<f64>,
    col_max: Vec<f64>,
    col_first: Vec<f64>,
}

impl WindowQrNode {
    fn new_identity(p: usize) -> Self {
        let d = p + 1;
        Self {
            r_aug: Mat::<f64>::zeros(d, d),
            n_eff: 0,
            w_sum: 0.0,
            anchor: None,
            y_anchor: 0.0,
            y_mean_rel: 0.0,
            y_m2_sqrt: 0.0,
            y_ss_sqrt: 0.0,
            col_min: vec![f64::INFINITY; p],
            col_max: vec![f64::NEG_INFINITY; p],
            col_first: vec![0.0_f64; p],
        }
    }

    fn reset_identity(&mut self) {
        zero_mat(&mut self.r_aug);
        self.n_eff = 0;
        self.w_sum = 0.0;
        self.anchor = None;
        self.y_anchor = 0.0;
        self.y_mean_rel = 0.0;
        self.y_m2_sqrt = 0.0;
        self.y_ss_sqrt = 0.0;
        self.col_min.fill(f64::INFINITY);
        self.col_max.fill(f64::NEG_INFINITY);
        self.col_first.fill(0.0);
    }

    fn copy_from(&mut self, other: &Self) {
        copy_mat(&mut self.r_aug, other.r_aug.as_ref());
        self.n_eff = other.n_eff;
        self.w_sum = other.w_sum;
        self.anchor = other.anchor;
        self.y_anchor = other.y_anchor;
        self.y_mean_rel = other.y_mean_rel;
        self.y_m2_sqrt = other.y_m2_sqrt;
        self.y_ss_sqrt = other.y_ss_sqrt;
        self.col_min.copy_from_slice(&other.col_min);
        self.col_max.copy_from_slice(&other.col_max);
        self.col_first.copy_from_slice(&other.col_first);
    }

    fn init_from_row(
        &mut self,
        x_row: &[f64],
        y_val: f64,
        weight: f64,
        valid: bool,
        global_anchor: Option<(usize, f64)>,
        qr_scratch: &mut TwoStackQrScratch,
    ) -> SoResult<()> {
        let p = x_row.len();
        if !valid {
            self.reset_identity();
            return Ok(());
        }
        let sw = weight.sqrt();
        let anchor = global_anchor.or_else(|| (0..p).find(|&j| x_row[j] == 1.0).map(|j| (j, 1.0)));
        let (y_anchor, y_rel) = match anchor {
            Some((_, 1.0)) => (y_val, 0.0),
            Some((_, cx)) => {
                let a = y_val / cx;
                (a, (-a).mul_add(cx, y_val))
            }
            None => (0.0, y_val),
        };

        zero_mat(&mut self.r_aug);
        for j in 0..p {
            qr_scratch.row_buf[j] = sw * x_row[j];
        }
        qr_scratch.row_buf[p] = sw * y_rel;
        givens_qr_update_row_in_place(
            self.r_aug.as_mut(),
            &qr_scratch.row_buf,
            &mut qr_scratch.v_scratch,
        )
        .map_err(|e| map_streaming_qr_err(e, "RollingOls"))?;

        self.n_eff = 1;
        self.w_sum = weight;
        self.anchor = anchor;
        self.y_anchor = y_anchor;
        self.y_mean_rel = y_rel;
        self.y_m2_sqrt = 0.0;
        self.y_ss_sqrt = sw * y_val.abs();
        self.col_min.copy_from_slice(x_row);
        self.col_max.copy_from_slice(x_row);
        self.col_first.copy_from_slice(x_row);
        Ok(())
    }

    fn has_constant_column(&self) -> bool {
        if self.n_eff == 0 {
            return false;
        }
        for j in 0..self.col_first.len() {
            let first = self.col_first[j];
            if first.abs() <= 1e-12 {
                continue;
            }
            let tol = 1e-12 * first.abs().max(1.0);
            let max_dev = (self.col_max[j] - first)
                .abs()
                .max((self.col_min[j] - first).abs());
            if max_dev <= tol {
                return true;
            }
        }
        false
    }
}

/// Exact subtraction-free associative merge `out = left (+) right` with outlier-shielded
/// intercept re-anchoring and overflow/underflow-safe weighted Chan–Golub–LeVeque moments.
fn merge_nodes_into(
    left: &WindowQrNode,
    right: &WindowQrNode,
    out: &mut WindowQrNode,
    qr_scratch: &mut TwoStackQrScratch,
) -> SoResult<()> {
    if left.n_eff == 0 {
        out.copy_from(right);
        return Ok(());
    }
    if right.n_eff == 0 {
        out.copy_from(left);
        return Ok(());
    }

    let p = left.col_first.len();

    for j in 0..p {
        out.col_min[j] = left.col_min[j].min(right.col_min[j]);
        out.col_max[j] = left.col_max[j].max(right.col_max[j]);
        out.col_first[j] = left.col_first[j];
    }

    let common_anchor = match (left.anchor, right.anchor) {
        (Some((al, cl)), Some((ar, cr)))
            if al == ar && cl == cr && out.col_min[al] == cl && out.col_max[al] == cl =>
        {
            Some((al, cl))
        }
        _ => None,
    };

    let (
        c_new,
        left_anchor_shift_col,
        left_diff,
        right_anchor_shift_col,
        right_diff,
        mean_l,
        mean_r,
    ) = if let Some((ac, cx)) = common_anchor {
        // Outlier-shielded anchor selection: pick the smaller-magnitude anchor so a
        // transient 1e8 response spike never inflates O(1) blocks.
        let c_new = if left.y_anchor.abs() <= right.y_anchor.abs() {
            left.y_anchor
        } else {
            right.y_anchor
        };
        let ld = left.y_anchor - c_new;
        let rd = right.y_anchor - c_new;
        (
            c_new,
            Some(ac),
            ld,
            Some(ac),
            rd,
            left.y_mean_rel + ld * cx,
            right.y_mean_rel + rd * cx,
        )
    } else {
        let ml = left.y_mean_rel + left.anchor.map_or(0.0, |(_, cx)| left.y_anchor * cx);
        let mr = right.y_mean_rel + right.anchor.map_or(0.0, |(_, cx)| right.y_anchor * cx);
        (
            0.0,
            left.anchor.map(|(ac, _)| ac),
            left.y_anchor,
            right.anchor.map(|(ac, _)| ac),
            right.y_anchor,
            ml,
            mr,
        )
    };

    // Copy left R_aug into `out` and apply p-flop rank-1 re-anchoring in place.
    copy_mat(&mut out.r_aug, left.r_aug.as_ref());
    if left_diff != 0.0
        && let Some(ac) = left_anchor_shift_col
    {
        for k in 0..=ac {
            out.r_aug[(k, p)] += left_diff * out.r_aug[(k, ac)];
        }
    }

    // Preserve exact rank-1 response re-anchoring shift on right column `p` before merging.
    if right_diff != 0.0
        && let Some(ac) = right_anchor_shift_col
    {
        copy_mat(&mut qr_scratch.r_tmp, right.r_aug.as_ref());
        for r in 0..=ac {
            qr_scratch.r_tmp[(r, p)] += right_diff * qr_scratch.r_tmp[(r, ac)];
        }
        givens_qr_merge_in_place(
            out.r_aug.as_mut(),
            qr_scratch.r_tmp.as_ref(),
            &mut qr_scratch.v_scratch,
        )
        .map_err(|e| map_streaming_qr_err(e, "RollingOls"))?;
    } else {
        givens_qr_merge_in_place(
            out.r_aug.as_mut(),
            right.r_aug.as_ref(),
            &mut qr_scratch.v_scratch,
        )
        .map_err(|e| map_streaming_qr_err(e, "RollingOls"))?;
    }

    let w_tot = left.w_sum + right.w_sum;
    let delta = mean_r - mean_l;
    out.n_eff = left.n_eff + right.n_eff;
    out.w_sum = w_tot;
    out.anchor = common_anchor;
    out.y_anchor = c_new;
    out.y_mean_rel = mean_l + delta * (right.w_sum / w_tot);
    let base_m2 = left.y_m2_sqrt.hypot(right.y_m2_sqrt);
    out.y_m2_sqrt = if delta == 0.0 {
        base_m2
    } else {
        let cross = delta.abs() * (left.w_sum / w_tot).sqrt() * right.w_sum.sqrt();
        base_m2.hypot(cross)
    };
    out.y_ss_sqrt = left.y_ss_sqrt.hypot(right.y_ss_sqrt);
    Ok(())
}

/// Reusable scratch buffers for lean column-equilibrated QR window solves.
struct RollingWindowScratch {
    scales: Vec<f64>,
    is_zero: Vec<bool>,
    x_eq: Mat<f64>,
    x_raw: Mat<f64>,
    x_eff: Mat<f64>,
    y_raw: Vec<f64>,
    y_eff: Vec<f64>,
    w_act: Vec<f64>,
    resid_buf: Vec<f64>,
}

impl RollingWindowScratch {
    fn new(max_rows: usize, p: usize) -> Self {
        Self {
            scales: vec![1.0_f64; p],
            is_zero: vec![false; p],
            x_eq: Mat::<f64>::zeros(max_rows, p),
            x_raw: Mat::<f64>::zeros(max_rows, p),
            x_eff: Mat::<f64>::zeros(max_rows, p),
            y_raw: Vec::with_capacity(max_rows),
            y_eff: Vec::with_capacity(max_rows),
            w_act: Vec::with_capacity(max_rows),
            resid_buf: Vec::with_capacity(max_rows),
        }
    }
}

struct WindowSolveOutput {
    beta: Vec<f64>,
    beta_eq: Vec<f64>,
    y_scale_win: f64,
    se_factor: Vec<f64>,
    res_norm: f64,
    rank: usize,
    indep_cols: Vec<usize>,
}

/// Solve a compressed (`p x p` in `TwoStackQr`) or full (`m_eff x p` in `DirectLeanQr`)
/// window least-squares problem via column-equilibrated pivoted QR without materializing
/// unscaled `(X'X)^+` or squaring residuals (preventing overflow/underflow on extreme scales).
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation scratch-reusing rolling QR kernel shared by DirectLeanQr and TwoStackQr"
)]
fn solve_rolling_qr_block(
    a: MatRef<'_, f64>,
    b: &[f64],
    n_obs_window: usize,
    extra_rho: f64,
    scales: &mut [f64],
    is_zero: &mut [bool],
    a_eq_buf: &mut Mat<f64>,
    resid_buf: &mut Vec<f64>,
) -> SoResult<Option<WindowSolveOutput>> {
    let m_rows = a.nrows();
    let p = a.ncols();
    compute_pow2_col_scales_into(a, scales, is_zero);
    if is_zero.iter().all(|&z| z) {
        return Ok(None);
    }

    for j in 0..p {
        if is_zero[j] {
            for i in 0..m_rows {
                a_eq_buf[(i, j)] = 0.0;
            }
        } else {
            let inv = scales[j];
            for i in 0..m_rows {
                a_eq_buf[(i, j)] = a[(i, j)] / inv;
            }
        }
    }

    let rel_tol = (n_obs_window.max(p) as f64) * f64::EPSILON;
    let qr = ColPivQrSolver::factor(
        a_eq_buf
            .as_ref()
            .subrows(0, m_rows)
            .map_err(so_linalg::map_error)?,
        Some(rel_tol),
    )?;
    let rank = qr.rank();
    if rank == 0 {
        return Ok(None);
    }
    if n_obs_window <= rank {
        return Ok(Some(WindowSolveOutput {
            beta: Vec::new(),
            beta_eq: Vec::new(),
            y_scale_win: 1.0,
            se_factor: Vec::new(),
            res_norm: f64::NAN,
            rank,
            indep_cols: Vec::new(),
        }));
    }

    let (beta, beta_eq, y_scale_win) = solve_equilibrated_qr_rhs_parts(&qr, scales, is_zero, b)?;
    let xtx_pinv_eq = qr.xtx_pinv()?;
    let mut se_factor = vec![0.0_f64; p];
    for j in 0..p {
        if !is_zero[j] {
            let f = xtx_pinv_eq[(j, j)].max(0.0).sqrt() / scales[j];
            if !f.is_finite() {
                return Err(SoError::NumericalInstability(
                    "RollingOls SE unscaling overflowed finite precision".to_owned(),
                ));
            }
            se_factor[j] = f;
        }
    }

    // Evaluate residuals in equilibrated O(1) coordinates so opposite-scale columns/responses
    // (e.g. a ~ 1e200, b ~ 1e-115 => subnormal beta ~ 1e-315) retain full 53-bit precision.
    let a_eq_view = a_eq_buf
        .as_ref()
        .subrows(0, m_rows)
        .map_err(so_linalg::map_error)?;
    let pred_eq = mat_vec_mul(a_eq_view, &beta_eq)?;
    resid_buf.clear();
    for (&bi, &pi) in b.iter().zip(pred_eq.iter()) {
        let bi_scaled = if y_scale_win == 1.0 {
            bi
        } else {
            bi / y_scale_win
        };
        resid_buf.push(bi_scaled - pi);
    }
    let res_norm = (l2_norm(resid_buf) * y_scale_win).hypot(extra_rho);

    Ok(Some(WindowSolveOutput {
        beta,
        beta_eq,
        y_scale_win,
        se_factor,
        res_norm,
        rank,
        indep_cols: qr.independent_columns(),
    }))
}

/// Safely scale residual standard error `sig_work * y_scale * w_scale_sqrt` without spurious
/// intermediate overflow or underflow.
#[inline]
fn scale_sigma(sig_work: f64, y_scale: f64, w_scale_sqrt: f64) -> SoResult<f64> {
    if sig_work == 0.0 {
        return Ok(0.0);
    }
    let combined = y_scale * w_scale_sqrt;
    let sig_out = if combined.is_finite() && combined != 0.0 {
        sig_work * combined
    } else {
        (sig_work * y_scale) * w_scale_sqrt
    };
    if !sig_out.is_finite() {
        return Err(SoError::NumericalInstability(
            "RollingOls residual standard error overflowed finite precision".to_owned(),
        ));
    }
    Ok(sig_out)
}

/// Pre-allocated output buffers for `RollingOls` engines.
struct RollingOutputBuffers {
    params: Mat<f64>,
    std_errors: Mat<f64>,
    r_squared: Vec<f64>,
    sigma: Vec<f64>,
    ranks: Vec<usize>,
    n_obs: Vec<usize>,
}

impl RollingOutputBuffers {
    fn new(n_win: usize, p: usize) -> Self {
        Self {
            params: Mat::<f64>::zeros(n_win, p),
            std_errors: Mat::<f64>::zeros(n_win, p),
            r_squared: vec![f64::NAN; n_win],
            sigma: vec![f64::NAN; n_win],
            ranks: vec![0usize; n_win],
            n_obs: vec![0usize; n_win],
        }
    }

    fn write_nan(&mut self, start: usize, n_eff: usize, rank: usize) {
        let p = self.params.ncols();
        for j in 0..p {
            self.params[(start, j)] = f64::NAN;
            self.std_errors[(start, j)] = f64::NAN;
        }
        self.r_squared[start] = f64::NAN;
        self.sigma[start] = f64::NAN;
        self.ranks[start] = rank;
        self.n_obs[start] = n_eff;
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "direct unscaled write into RollingOutputBuffers without temporary allocations"
    )]
    fn write_valid(
        &mut self,
        start: usize,
        n_eff: usize,
        rank: usize,
        beta: &[f64],
        se_factor: &[f64],
        res_norm: f64,
        tss_norm: f64,
        x_scales: &[f64],
        y_scale: f64,
        w_scale_sqrt: f64,
    ) -> SoResult<()> {
        let p = beta.len();
        let df_resid = (n_eff - rank) as f64;
        let sig_work = res_norm / df_resid.sqrt();
        let r2 = if tss_norm > 0.0 {
            let ratio = res_norm / tss_norm;
            if ratio >= 1.0 {
                0.0
            } else {
                (1.0 - ratio * ratio).clamp(0.0, 1.0)
            }
        } else if res_norm == 0.0 {
            1.0
        } else {
            0.0
        };

        for j in 0..p {
            self.params[(start, j)] = unscale_coef(beta[j], x_scales[j], y_scale)?;
            let se_work = sig_work * se_factor[j];
            self.std_errors[(start, j)] = unscale_coef(se_work, x_scales[j], y_scale)?;
        }
        self.r_squared[start] = r2;
        self.sigma[start] = scale_sigma(sig_work, y_scale, w_scale_sqrt)?;
        self.ranks[start] = rank;
        self.n_obs[start] = n_eff;
        Ok(())
    }

    fn into_result(self, window: usize) -> RollingOlsResult {
        RollingOlsResult {
            params: self.params,
            std_errors: self.std_errors,
            r_squared: self.r_squared,
            sigma: self.sigma,
            rank: self.ranks,
            n_obs: self.n_obs,
            window,
        }
    }
}

struct PreparedRollingInputs {
    x_scaled: Option<Mat<f64>>,
    y_scaled: Option<Vec<f64>>,
    w_norm: Option<Vec<f64>>,
    valid_row: Vec<bool>,
    x_scales: Vec<f64>,
    y_scale: f64,
    w_scale_sqrt: f64,
    min_n_obs: usize,
    global_anchor: Option<(usize, f64)>,
}

/// Validate inputs & configuration for `RollingOls`, normalize extreme column/response/weight
/// scales by exact powers of two (0-ULP mantissa shift, zero allocation on ordinary inputs),
/// and precompute per-row validity masks.
fn prepare_rolling_inputs(
    x: MatRef<'_, f64>,
    y: &[f64],
    window: usize,
    config: &RollingOlsConfig,
) -> SoResult<PreparedRollingInputs> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "RollingOls::fit: design matrix must be non-empty, got {n}x{p}"
        )));
    }
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "RollingOls::fit response y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if window <= p {
        return Err(SoError::InvalidInput(format!(
            "RollingOls::fit requires window > n_features ({p}), got {window}"
        )));
    }
    if window > n {
        return Err(SoError::InsufficientObservations {
            context: "RollingOls::fit".to_owned(),
            required: window,
            actual: n,
        });
    }
    let min_n_obs = config.min_n_obs.unwrap_or(p + 1);
    if min_n_obs < 2 || min_n_obs > window {
        return Err(SoError::InvalidInput(format!(
            "RollingOlsConfig::min_n_obs must lie in [2, {window}], got {min_n_obs}"
        )));
    }

    if let Some(ref w) = config.weights {
        if w.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "RollingOls weights".to_owned(),
                expected: n,
                actual: w.len(),
            });
        }
        validate_finite_slice("weights", w)?;
        for (i, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "RollingOls weight at index {i} must be non-negative, got {wi}"
                )));
            }
        }
    }

    let mut valid_row = vec![true; n];
    match config.missing_policy {
        MissingPolicy::Propagate => {
            return Err(SoError::InvalidInput(
                "RollingOls does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
                    .to_owned(),
            ));
        }
        MissingPolicy::Raise => {
            validate_finite_mat("x", x)?;
            validate_finite_slice("y", y)?;
            if let Some(ref w) = config.weights {
                for (i, &wi) in w.iter().enumerate() {
                    if wi == 0.0 {
                        valid_row[i] = false;
                    }
                }
            }
        }
        MissingPolicy::Omit => {
            for (i, slot) in valid_row.iter_mut().enumerate() {
                let yi = y[i];
                if yi.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "y".to_owned(),
                        index: i,
                    });
                }
                let mut ok = !yi.is_nan();
                for j in 0..p {
                    let xij = x[(i, j)];
                    if xij.is_infinite() {
                        return Err(SoError::NonFiniteInput {
                            name: format!("x[:, {j}]"),
                            index: i,
                        });
                    }
                    if xij.is_nan() {
                        ok = false;
                    }
                }
                if let Some(ref w) = config.weights
                    && w[i] == 0.0
                {
                    ok = false;
                }
                *slot = ok;
            }
        }
    }

    // Power-of-two weight normalization when w_max lies outside [2^-20, 2^20] AND every
    // positive valid weight remains strictly normal after scaling (zero denormalization).
    let (w_norm, w_scale_sqrt) = if let Some(ref w) = config.weights {
        let mut w_max = 0.0_f64;
        let mut w_min_nz = f64::INFINITY;
        for (i, &wi) in w.iter().enumerate() {
            if valid_row[i] {
                w_max = w_max.max(wi);
                if wi > 0.0 {
                    w_min_nz = w_min_nz.min(wi);
                }
            }
        }
        let lo = 2.0_f64.powi(-20);
        let hi = 2.0_f64.powi(20);
        if w_max > 0.0 && !(lo..=hi).contains(&w_max) {
            let s_w = pow2_floor(w_max);
            let safe = s_w.is_finite()
                && s_w > 0.0
                && (w_max / s_w).is_finite()
                && (w_min_nz / s_w) >= f64::MIN_POSITIVE;
            if safe {
                let norm: Vec<f64> = w
                    .iter()
                    .enumerate()
                    .map(|(i, &wi)| if valid_row[i] { wi / s_w } else { 0.0 })
                    .collect();
                (Some(norm), s_w.sqrt())
            } else {
                (Some(w.clone()), 1.0)
            }
        } else {
            (Some(w.clone()), 1.0)
        }
    } else {
        (None, 1.0)
    };

    // Power-of-two global rescaling ONLY for uniformly extreme series outside [1e-100, 1e100]
    // where EVERY nonzero valid entry remains strictly normal (`>= f64::MIN_POSITIVE`) after
    // scaling. Extreme isolated spikes (e.g. `1e300` alongside `1e-25` rows) keep global scale
    // `1.0` so post-exit windows lose zero mantissa bits while window-local equilibration and
    // `hypot` handle both in-spike and post-exit windows cleanly.
    let mut x_scales = vec![1.0_f64; p];
    let mut need_x_scale = false;
    for (j, scale_slot) in x_scales.iter_mut().enumerate() {
        let mut cmax = 0.0_f64;
        let mut cmin_nz = f64::INFINITY;
        for (i, &ok) in valid_row.iter().enumerate() {
            if ok {
                let a = x[(i, j)].abs();
                cmax = cmax.max(a);
                if a > 0.0 {
                    cmin_nz = cmin_nz.min(a);
                }
            }
        }
        if cmax > 0.0 && !(1e-100..=1e100).contains(&cmax) {
            let sx = pow2_floor(cmax);
            if sx.is_finite()
                && sx > 0.0
                && (cmax / sx).is_finite()
                && (cmin_nz / sx) >= f64::MIN_POSITIVE
            {
                *scale_slot = sx;
                need_x_scale = true;
            }
        }
    }
    let x_scaled = need_x_scale.then(|| {
        Mat::from_fn(n, p, |i, j| {
            if valid_row[i] {
                x[(i, j)] / x_scales[j]
            } else {
                0.0
            }
        })
    });

    let mut y_max = 0.0_f64;
    let mut y_min_nz = f64::INFINITY;
    for (i, &ok) in valid_row.iter().enumerate() {
        if ok {
            let a = y[i].abs();
            y_max = y_max.max(a);
            if a > 0.0 {
                y_min_nz = y_min_nz.min(a);
            }
        }
    }
    let (y_scale, y_scaled) = if y_max > 0.0 && !(1e-100..=1e100).contains(&y_max) {
        let sy = pow2_floor(y_max);
        if sy.is_finite()
            && sy > 0.0
            && (y_max / sy).is_finite()
            && (y_min_nz / sy) >= f64::MIN_POSITIVE
        {
            let ys: Vec<f64> = (0..n)
                .map(|i| if valid_row[i] { y[i] / sy } else { 0.0 })
                .collect();
            (sy, Some(ys))
        } else {
            (1.0, None)
        }
    } else {
        (1.0, None)
    };

    let x_work = x_scaled.as_ref().map_or(x, Mat::as_ref);
    let first_valid = valid_row.iter().position(|&v| v);
    let global_anchor = first_valid.and_then(|i0| {
        // Prefer an exact unit intercept column (`1.0`), else fall back to any exact nonzero
        // constant column across all valid rows.
        let unit = (0..p).find(|&j| {
            valid_row
                .iter()
                .enumerate()
                .all(|(i, &ok)| !ok || x_work[(i, j)] == 1.0)
        });
        if let Some(j0) = unit {
            return Some((j0, 1.0));
        }
        (0..p).find_map(|j| {
            let cx = x_work[(i0, j)];
            if cx == 0.0 || !cx.is_finite() {
                return None;
            }
            valid_row
                .iter()
                .enumerate()
                .all(|(i, &ok)| !ok || x_work[(i, j)] == cx)
                .then_some((j, cx))
        })
    });

    Ok(PreparedRollingInputs {
        x_scaled,
        y_scaled,
        w_norm,
        valid_row,
        x_scales,
        y_scale,
        w_scale_sqrt,
        min_n_obs,
        global_anchor,
    })
}

/// Solve a single contiguous window `[start, start + window)` directly via lean
/// column-equilibrated pivoted QR (`DirectLeanQr`), writing into pre-allocated outputs.
#[allow(
    clippy::too_many_arguments,
    reason = "zero-allocation per-window direct QR solver shared by DirectLeanQr and TwoStackQr fallback"
)]
fn solve_direct_single_window(
    x_work: MatRef<'_, f64>,
    y_work: &[f64],
    w_work: Option<&[f64]>,
    valid_row: &[bool],
    start: usize,
    window: usize,
    min_n_obs: usize,
    x_scales: &[f64],
    y_scale: f64,
    w_scale_sqrt: f64,
    scratch: &mut RollingWindowScratch,
    out: &mut RollingOutputBuffers,
) -> SoResult<()> {
    let p = x_work.ncols();
    let all_valid = valid_row[start..(start + window)].iter().all(|&v| v);
    let (m_eff, x_act, y_raw_slice, w_act_slice): (usize, MatRef<'_, f64>, &[f64], Option<&[f64]>) =
        if all_valid {
            (
                window,
                x_work
                    .subrows(start, window)
                    .map_err(so_linalg::map_error)?,
                &y_work[start..(start + window)],
                w_work.map(|w| &w[start..(start + window)]),
            )
        } else {
            scratch.y_raw.clear();
            scratch.w_act.clear();
            let mut m = 0usize;
            for offset in 0..window {
                let t = start + offset;
                if !valid_row[t] {
                    continue;
                }
                for j in 0..p {
                    scratch.x_raw[(m, j)] = x_work[(t, j)];
                }
                scratch.y_raw.push(y_work[t]);
                if let Some(w) = w_work {
                    scratch.w_act.push(w[t]);
                }
                m += 1;
            }
            (
                m,
                scratch
                    .x_raw
                    .as_ref()
                    .subrows(0, m)
                    .map_err(so_linalg::map_error)?,
                &scratch.y_raw,
                w_work.is_some().then_some(scratch.w_act.as_slice()),
            )
        };

    if m_eff < min_n_obs {
        out.write_nan(start, m_eff, 0);
        return Ok(());
    }

    let const_anchor = (0..p)
        .find(|&j| (0..m_eff).all(|i| x_act[(i, j)] == 1.0))
        .map(|j| (j, 1.0))
        .or_else(|| {
            (0..p).find_map(|j| {
                let cx = x_act[(0, j)];
                if cx == 0.0 || !cx.is_finite() {
                    return None;
                }
                (1..m_eff).all(|i| x_act[(i, j)] == cx).then_some((j, cx))
            })
        });

    // Outlier-shielded anchor shift along an exact constant nonzero column: eliminates
    // 2^52-style response offset cancellation for both unweighted and WLS windows.
    let anchor = const_anchor.map(|(j0, cx)| {
        let mut y_min = y_raw_slice[0];
        for &yi in &y_raw_slice[1..] {
            if yi.abs() < y_min.abs() {
                y_min = yi;
            }
        }
        let a_coef = if cx == 1.0 { y_min } else { y_min / cx };
        (j0, cx, a_coef)
    });

    let shift_y = |yi: f64| match anchor {
        Some((_, 1.0, a)) => yi - a,
        Some((_, cx, a)) => (-a).mul_add(cx, yi),
        None => yi,
    };

    scratch.y_eff.clear();
    let x_solve = if let Some(wa) = w_act_slice {
        for i in 0..m_eff {
            let sw = wa[i].sqrt();
            for j in 0..p {
                scratch.x_eff[(i, j)] = sw * x_act[(i, j)];
            }
            scratch.y_eff.push(sw * shift_y(y_raw_slice[i]));
        }
        scratch
            .x_eff
            .as_ref()
            .subrows(0, m_eff)
            .map_err(so_linalg::map_error)?
    } else {
        for &yi in y_raw_slice {
            scratch.y_eff.push(shift_y(yi));
        }
        x_act
    };

    let Some(mut solved) = solve_rolling_qr_block(
        x_solve,
        &scratch.y_eff,
        m_eff,
        0.0,
        &mut scratch.scales,
        &mut scratch.is_zero,
        &mut scratch.x_eq,
        &mut scratch.resid_buf,
    )?
    else {
        out.write_nan(start, m_eff, 0);
        return Ok(());
    };

    if m_eff <= solved.rank {
        out.write_nan(start, m_eff, solved.rank);
        return Ok(());
    }

    if let Some((j0, cx, a_coef)) = anchor
        && a_coef != 0.0
    {
        let target_basic_const = if solved.indep_cols.contains(&j0) {
            Some((j0, cx))
        } else {
            solved.indep_cols.iter().copied().find_map(|j_alt| {
                let c_alt = x_act[(0, j_alt)];
                if c_alt != 0.0
                    && c_alt.is_finite()
                    && (1..m_eff).all(|i| x_act[(i, j_alt)] == c_alt)
                {
                    Some((j_alt, c_alt))
                } else {
                    None
                }
            })
        };
        if let Some((j_t, c_t)) = target_basic_const {
            let add_coef = if c_t == cx {
                a_coef
            } else {
                (a_coef * cx) / c_t
            };
            solved.beta[j_t] += add_coef;
        } else {
            // No constant column was selected as basic; re-solve unshifted
            // to match the basic pivoted rank-deficient convention strictly.
            scratch.y_eff.clear();
            if let Some(wa) = w_act_slice {
                for i in 0..m_eff {
                    scratch.y_eff.push(wa[i].sqrt() * y_raw_slice[i]);
                }
            } else {
                scratch.y_eff.extend_from_slice(y_raw_slice);
            }
            let Some(unshifted) = solve_rolling_qr_block(
                x_solve,
                &scratch.y_eff,
                m_eff,
                0.0,
                &mut scratch.scales,
                &mut scratch.is_zero,
                &mut scratch.x_eq,
                &mut scratch.resid_buf,
            )?
            else {
                out.write_nan(start, m_eff, 0);
                return Ok(());
            };
            solved = unshifted;
        }
    }

    let has_int = has_constant_column(x_act);
    scratch.resid_buf.clear();
    if has_int {
        if let Some(wa) = w_act_slice {
            let w_max_win = wa.iter().fold(0.0_f64, |acc, &wi| acc.max(wi));
            let mut w_sum_rel = 0.0_f64;
            for &wi in wa {
                w_sum_rel += wi / w_max_win;
            }
            let mut mean_rel = 0.0_f64;
            for i in 0..m_eff {
                let wt_frac = (wa[i] / w_max_win) / w_sum_rel;
                mean_rel += wt_frac * shift_y(y_raw_slice[i]);
            }
            for i in 0..m_eff {
                let d = shift_y(y_raw_slice[i]) - mean_rel;
                scratch.resid_buf.push(wa[i].sqrt() * d);
            }
        } else {
            let inv_m = 1.0 / (m_eff as f64);
            let mut mean_rel = 0.0_f64;
            for &yi in y_raw_slice {
                mean_rel += shift_y(yi) * inv_m;
            }
            for &yi in y_raw_slice {
                scratch.resid_buf.push(shift_y(yi) - mean_rel);
            }
        }
    } else if let Some(wa) = w_act_slice {
        for i in 0..m_eff {
            scratch.resid_buf.push(wa[i].sqrt() * y_raw_slice[i]);
        }
    } else {
        scratch.resid_buf.extend_from_slice(y_raw_slice);
    }
    let tss_norm = l2_norm(&scratch.resid_buf);

    out.write_valid(
        start,
        m_eff,
        solved.rank,
        &solved.beta,
        &solved.se_factor,
        solved.res_norm,
        tss_norm,
        x_scales,
        y_scale,
        w_scale_sqrt,
    )
}

/// Candidate A: Zero-copy lean per-window column-equilibrated QR (`O(T W p^2)`).
pub(crate) fn direct_lean_rolling_ols(
    x: MatRef<'_, f64>,
    y: &[f64],
    window: usize,
    config: &RollingOlsConfig,
) -> SoResult<RollingOlsResult> {
    let prep = prepare_rolling_inputs(x, y, window, config)?;
    let n = x.nrows();
    let p = x.ncols();
    let n_win = n - window + 1;
    let x_work = prep.x_scaled.as_ref().map_or(x, Mat::as_ref);
    let y_work = prep.y_scaled.as_deref().unwrap_or(y);
    let w_work = prep.w_norm.as_deref();

    let mut out = RollingOutputBuffers::new(n_win, p);
    let mut scratch = RollingWindowScratch::new(window, p);

    for start in 0..n_win {
        solve_direct_single_window(
            x_work,
            y_work,
            w_work,
            &prep.valid_row,
            start,
            window,
            prep.min_n_obs,
            &prep.x_scales,
            prep.y_scale,
            prep.w_scale_sqrt,
            &mut scratch,
            &mut out,
        )?;
    }

    Ok(out.into_result(window))
}

/// Candidate B: Anchored Two-Stack (Okasaki / SWAG) Augmented Orthogonal QR (`O(T p^3)`,
/// zero downdating, zero subtraction, zero per-step heap allocations).
pub(crate) fn two_stack_rolling_ols(
    x: MatRef<'_, f64>,
    y: &[f64],
    window: usize,
    config: &RollingOlsConfig,
) -> SoResult<RollingOlsResult> {
    let prep = prepare_rolling_inputs(x, y, window, config)?;
    let n = x.nrows();
    let p = x.ncols();
    let d = p + 1;
    let n_win = n - window + 1;
    let x_work = prep.x_scaled.as_ref().map_or(x, Mat::as_ref);
    let y_work = prep.y_scaled.as_deref().unwrap_or(y);
    let w_work = prep.w_norm.as_deref();

    let mut out = RollingOutputBuffers::new(n_win, p);

    // Pre-allocated zero-churn Two-Stack pools (fixed capacity `window`).
    let mut front_agg: Vec<WindowQrNode> =
        (0..window).map(|_| WindowQrNode::new_identity(p)).collect();
    let mut back_items: Vec<WindowQrNode> =
        (0..window).map(|_| WindowQrNode::new_identity(p)).collect();
    let mut front_len = 0usize;
    let mut back_len = 0usize;
    let mut back_agg = WindowQrNode::new_identity(p);
    let mut tmp_agg = WindowQrNode::new_identity(p);
    let mut win_node = WindowQrNode::new_identity(p);

    let mut qr_scratch = TwoStackQrScratch::new(d);
    let mut x_row_buf = vec![0.0_f64; p];
    let mut rx_mat = Mat::<f64>::zeros(p, p);
    let mut rx_eq = Mat::<f64>::zeros(p, p);
    let mut z_vec = vec![0.0_f64; p];
    let mut scales = vec![1.0_f64; p];
    let mut is_zero = vec![false; p];
    let mut resid_buf = Vec::with_capacity(window.max(p));
    let mut direct_fallback_scratch: Option<RollingWindowScratch> = None;

    let push_idx = |t: usize,
                    back_items: &mut [WindowQrNode],
                    back_len: &mut usize,
                    back_agg: &mut WindowQrNode,
                    tmp_agg: &mut WindowQrNode,
                    qr_scratch: &mut TwoStackQrScratch,
                    x_row_buf: &mut [f64]|
     -> SoResult<()> {
        let ok = prep.valid_row[t];
        if ok {
            for (j, slot) in x_row_buf.iter_mut().enumerate() {
                *slot = x_work[(t, j)];
            }
        }
        let wt = w_work.map_or(1.0, |w| w[t]);
        back_items[*back_len].init_from_row(
            x_row_buf,
            y_work[t],
            wt,
            ok,
            prep.global_anchor,
            qr_scratch,
        )?;
        merge_nodes_into(back_agg, &back_items[*back_len], tmp_agg, qr_scratch)?;
        std::mem::swap(back_agg, tmp_agg);
        *back_len += 1;
        Ok(())
    };

    for t in 0..(window - 1) {
        push_idx(
            t,
            &mut back_items,
            &mut back_len,
            &mut back_agg,
            &mut tmp_agg,
            &mut qr_scratch,
            &mut x_row_buf,
        )?;
    }

    for start in 0..n_win {
        push_idx(
            start + window - 1,
            &mut back_items,
            &mut back_len,
            &mut back_agg,
            &mut tmp_agg,
            &mut qr_scratch,
            &mut x_row_buf,
        )?;

        if front_len > 0 {
            merge_nodes_into(
                &front_agg[front_len - 1],
                &back_agg,
                &mut win_node,
                &mut qr_scratch,
            )?;
        } else {
            win_node.copy_from(&back_agg);
        }

        let m_eff = win_node.n_eff;
        if m_eff < prep.min_n_obs {
            out.write_nan(start, m_eff, 0);
        } else {
            if validate_finite_mat("r_aug", win_node.r_aug.as_ref()).is_err()
                || !win_node.y_m2_sqrt.is_finite()
                || !win_node.y_ss_sqrt.is_finite()
            {
                return Err(SoError::NumericalInstability(
                    "RollingOls triangular QR accumulation overflowed finite precision".to_owned(),
                ));
            }
            // Extract upper-triangular R_X (p x p), z_rel (p), and orthogonal residual rho_w.
            for c in 0..p {
                for r in 0..=c {
                    rx_mat[(r, c)] = win_node.r_aug[(r, c)];
                }
                for r in (c + 1)..p {
                    rx_mat[(r, c)] = 0.0;
                }
            }
            for (r, slot) in z_vec.iter_mut().enumerate() {
                *slot = win_node.r_aug[(r, p)];
            }
            let rho_w = win_node.r_aug[(p, p)];
            let mut y_rel_norm = l2_norm(&z_vec).hypot(rho_w);

            let solved_opt = solve_rolling_qr_block(
                rx_mat.as_ref(),
                &z_vec,
                m_eff,
                rho_w,
                &mut scales,
                &mut is_zero,
                &mut rx_eq,
                &mut resid_buf,
            )?;

            match solved_opt {
                None => {
                    out.write_nan(start, m_eff, 0);
                }
                Some(solved) if m_eff <= solved.rank => {
                    out.write_nan(start, m_eff, solved.rank);
                }
                Some(mut solved) => {
                    let mut anchor_applied = false;
                    let mut anchor_used: Option<(usize, f64, f64)> = None;

                    if let Some((ac, cx)) = win_node.anchor
                        && win_node.y_anchor != 0.0
                    {
                        let target_basic_const = if solved.indep_cols.contains(&ac) {
                            Some((ac, cx))
                        } else {
                            solved.indep_cols.iter().copied().find_map(|j_alt| {
                                let c_alt = win_node.col_first[j_alt];
                                if c_alt != 0.0
                                    && c_alt.is_finite()
                                    && win_node.col_min[j_alt] == c_alt
                                    && win_node.col_max[j_alt] == c_alt
                                {
                                    Some((j_alt, c_alt))
                                } else {
                                    None
                                }
                            })
                        };
                        if let Some((j_t, c_t)) = target_basic_const {
                            // `solved.beta_eq` stays strictly in anchor-relative equilibrated
                            // coordinates while `solved.beta[j_t]` adds the anchor offset.
                            let add_coef = if c_t == cx {
                                win_node.y_anchor
                            } else {
                                (win_node.y_anchor * cx) / c_t
                            };
                            solved.beta[j_t] += add_coef;
                            anchor_applied = true;
                            anchor_used = Some((j_t, c_t, add_coef));
                        } else {
                            // No constant column is basic: unshift `z_vec` in <= p flops and re-solve.
                            for k in 0..=ac {
                                z_vec[k] += win_node.y_anchor * rx_mat[(k, ac)];
                            }
                            y_rel_norm = l2_norm(&z_vec).hypot(rho_w);
                            if let Some(unshifted) = solve_rolling_qr_block(
                                rx_mat.as_ref(),
                                &z_vec,
                                m_eff,
                                rho_w,
                                &mut scales,
                                &mut is_zero,
                                &mut rx_eq,
                                &mut resid_buf,
                            )? {
                                solved = unshifted;
                            }
                        }
                    }

                    let rho_hat = solved.res_norm;
                    let near_zero_floor = 64.0 * (m_eff as f64).sqrt() * f64::EPSILON * y_rel_norm;

                    if y_rel_norm > 0.0 && rho_hat <= near_zero_floor {
                        if anchor_applied && let Some((_, cx, a_coef)) = anchor_used {
                            // Beta is already anchor-accurate; certify exact residual norm in
                            // equilibrated O(1) coordinates so opposite-scale columns/responses
                            // never suffer subnormal precision loss.
                            let y_sw = solved.y_scale_win;
                            resid_buf.clear();
                            for offset in 0..window {
                                let t = start + offset;
                                if !prep.valid_row[t] {
                                    continue;
                                }
                                let sw = w_work.map_or(1.0, |w| w[t].sqrt());
                                let mut pred_eq = 0.0_f64;
                                for j in 0..p {
                                    if !is_zero[j] {
                                        let x_eq = (x_work[(t, j)] / scales[j]) * sw;
                                        pred_eq += x_eq * solved.beta_eq[j];
                                    }
                                }
                                let y_rel_t = if cx == 1.0 {
                                    y_work[t] - a_coef
                                } else {
                                    (-a_coef).mul_add(cx, y_work[t])
                                };
                                let y_rel_eq = if y_sw == 1.0 {
                                    sw * y_rel_t
                                } else {
                                    (y_rel_t / y_sw) * sw
                                };
                                resid_buf.push(y_rel_eq - pred_eq);
                            }
                            let res_norm_exact = l2_norm(&resid_buf) * y_sw;
                            let has_int = win_node.has_constant_column();
                            let tss_norm = if has_int {
                                win_node.y_m2_sqrt
                            } else {
                                win_node.y_ss_sqrt
                            };
                            out.write_valid(
                                start,
                                m_eff,
                                solved.rank,
                                &solved.beta,
                                &solved.se_factor,
                                res_norm_exact,
                                tss_norm,
                                &prep.x_scales,
                                prep.y_scale,
                                prep.w_scale_sqrt,
                            )?;
                        } else {
                            // Unanchored near-zero residual or huge unanchored offset: certify via direct QR.
                            let fb = direct_fallback_scratch
                                .get_or_insert_with(|| RollingWindowScratch::new(window, p));
                            solve_direct_single_window(
                                x_work,
                                y_work,
                                w_work,
                                &prep.valid_row,
                                start,
                                window,
                                prep.min_n_obs,
                                &prep.x_scales,
                                prep.y_scale,
                                prep.w_scale_sqrt,
                                fb,
                                &mut out,
                            )?;
                        }
                    } else {
                        let has_int = win_node.has_constant_column();
                        let tss_norm = if has_int {
                            win_node.y_m2_sqrt
                        } else {
                            win_node.y_ss_sqrt
                        };
                        out.write_valid(
                            start,
                            m_eff,
                            solved.rank,
                            &solved.beta,
                            &solved.se_factor,
                            solved.res_norm,
                            tss_norm,
                            &prep.x_scales,
                            prep.y_scale,
                            prep.w_scale_sqrt,
                        )?;
                    }
                }
            }
        }

        // Pop oldest observation from the Two-Stack queue.
        if front_len == 0 {
            front_agg[0].copy_from(&back_items[back_len - 1]);
            front_len = 1;
            for k in (0..(back_len - 1)).rev() {
                let (lo, hi) = front_agg.split_at_mut(front_len);
                merge_nodes_into(
                    &back_items[k],
                    &lo[front_len - 1],
                    &mut hi[0],
                    &mut qr_scratch,
                )?;
                front_len += 1;
            }
            back_len = 0;
            back_agg.reset_identity();
        }
        front_len -= 1;
    }

    Ok(out.into_result(window))
}

/// Sliding-window Ordinary / Weighted Least Squares estimator backed by a hybrid
/// column-equilibrated `DirectLeanQr` ($W \le W^*(p)$) + subtraction-free Anchored
/// `TwoStackQr` ($W > W^*(p)$) engine.
#[derive(Debug, Clone, Copy, Default)]
pub struct RollingOls;

impl RollingOls {
    /// Fit OLS across every contiguous window of length `window` under default strict
    /// (`MissingPolicy::Raise`, unweighted) settings.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x` or `y` is empty/mismatched/non-finite, `window <= p`,
    /// or `window > n`. Rank-deficient or all-zero windows emit `NaN` rows with exact
    /// `rank` and `n_obs` metadata rather than aborting the series.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64], window: usize) -> SoResult<RollingOlsResult> {
        Self::fit_with_config(x, y, window, &RollingOlsConfig::default())
    }

    /// Fit rolling OLS / WLS across every contiguous window of length `window` with explicit
    /// missingness policy, optional observation weights, and minimum active window size.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, `window <= p`, `window > n`, unsupported
    /// [`MissingPolicy::Propagate`], non-finite weights or `±Inf` values, negative weights,
    /// or `NaN` values under [`MissingPolicy::Raise`].
    pub fn fit_with_config(
        x: MatRef<'_, f64>,
        y: &[f64],
        window: usize,
        config: &RollingOlsConfig,
    ) -> SoResult<RollingOlsResult> {
        let p = x.ncols();
        if window <= rolling_twostack_threshold(p) {
            direct_lean_rolling_ols(x, y, window, config)
        } else {
            two_stack_rolling_ols(x, y, window, config)
        }
    }
}

/// Exact Recursive Least Squares (RLS) and Brown–Durbin–Evans (1975) CUSUM diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecursiveLsResult {
    /// Index $t_0 \ge p$ of the first recursive prediction step.
    pub start_index: usize,
    /// Recursive parameter estimates of shape `(n - start_index + 1, p)` (row 0 = initial fit).
    #[serde(with = "serde_mat")]
    pub params: Mat<f64>,
    /// Standardized recursive residuals $w_t = (y_t - x_t^\top \hat{\beta}_{t-1}) / \sqrt{1 + \|R_{t-1}^{-\top} x_t\|_2^2}$
    /// for $t = t_0, \dots, n - 1$.
    pub recursive_residuals: Vec<f64>,
    /// Brown–Durbin–Evans cumulative sum statistic $W_t = \hat{\sigma}_w^{-1} \sum_{j=t_0}^t w_j$.
    pub cusum: Vec<f64>,
    /// Upper 5% Brown–Durbin–Evans significance boundary $+0.948 \sqrt{T}(1 + 2 (t - t_0)/T)$.
    pub cusum_upper_5pct: Vec<f64>,
    /// Lower 5% Brown–Durbin–Evans significance boundary $-0.948 \sqrt{T}(1 + 2 (t - t_0)/T)$.
    pub cusum_lower_5pct: Vec<f64>,
    /// Cumulative sum of squares $S_t = \frac{\sum_{j=t_0}^t w_j^2}{\sum_{j=t_0}^{n-1} w_j^2}$.
    pub cusum_squares: Vec<f64>,
    /// Whether `cusum` ever breaches the 5% stability band.
    pub cusum_rejects_5pct: bool,
}

/// Solve lower-triangular forward system $R^\top u = x$ where $R$ is stored in the top-left
/// `p x p` block of `(p + 1) x (p + 1)` `r_aug` ($\frac{1}{2} p^2$ flops).
fn solve_upper_tri_transpose(
    r_aug: MatRef<'_, f64>,
    p: usize,
    x: &[f64],
    u: &mut [f64],
) -> SoResult<()> {
    let r = r_aug.submatrix(0, 0, p, p).map_err(so_linalg::map_error)?;
    u.copy_from_slice(x);
    so_linalg::solve_upper_transpose_in_place(r, u)
}

/// Solve upper-triangular backward system $R \beta = z$ where `[R, z]` sits in the top `p` rows
/// of `(p + 1) x (p + 1)` `r_aug` ($\frac{1}{2} p^2$ flops).
fn solve_upper_tri(r_aug: MatRef<'_, f64>, p: usize, beta: &mut [f64]) -> SoResult<()> {
    for (i, v) in beta.iter_mut().enumerate() {
        *v = r_aug[(i, p)];
    }
    so_linalg::solve_upper_in_place(
        r_aug.submatrix(0, 0, p, p).map_err(so_linalg::map_error)?,
        beta,
    )
}

/// Causally update column `j`'s power-of-two exponent `col_exp[j]` when absorbing a new
/// observation `val`, preserving upper-triangularity and orthogonal `Q` via $j + 1$ exact
/// exponent scalings (`Q^T (A Lambda) = R Lambda`).
fn rls_ensure_col_scale(
    j: usize,
    val: f64,
    r_aug: &mut Mat<f64>,
    col_exp: &mut [i32],
    col_seen: &mut [bool],
) -> SoResult<()> {
    if val == 0.0 {
        return Ok(());
    }
    let ev = pow2_exponent(val);
    if !col_seen[j] {
        col_seen[j] = true;
        col_exp[j] = ev;
    } else if ev - col_exp[j] > 30 {
        let diff = col_exp[j] - ev;
        if scale_upper_col_pow2_in_place(r_aug.as_mut(), j, diff).is_err() {
            for r in 0..=j {
                r_aug[(r, j)] = scale_by_pow2_exp(r_aug[(r, j)], diff);
            }
        }
        col_exp[j] = ev;
    }
    Ok(())
}

/// Causally update the response power-of-two exponent `y_exp` when absorbing response `val`,
/// preserving upper-triangularity via `p + 1` exact exponent scalings on column `p`.
fn rls_ensure_y_scale(
    val: f64,
    r_aug: &mut Mat<f64>,
    y_exp: &mut i32,
    y_seen: &mut bool,
) -> SoResult<()> {
    if val == 0.0 {
        return Ok(());
    }
    let p = r_aug.ncols() - 1;
    let ev = pow2_exponent(val);
    if !*y_seen {
        *y_seen = true;
        *y_exp = ev;
    } else if ev - *y_exp > 30 {
        let diff = *y_exp - ev;
        if scale_upper_col_pow2_in_place(r_aug.as_mut(), p, diff).is_err() {
            for r in 0..=p {
                r_aug[(r, p)] = scale_by_pow2_exp(r_aug[(r, p)], diff);
            }
        }
        *y_exp = ev;
    }
    Ok(())
}

/// Strictly causal state for $O(p^2)$-per-step Givens-QR Recursive Least Squares.
struct CausalRlsState {
    p: usize,
    r_aug: Mat<f64>,
    aug_row: Vec<f64>,
    v_scratch: Vec<f64>,
    col_exp: Vec<i32>,
    col_seen: Vec<bool>,
    y_exp: i32,
    y_seen: bool,
    active_shift: Option<(usize, f64)>,
}

impl CausalRlsState {
    fn new(p: usize) -> Self {
        let d = p + 1;
        Self {
            p,
            r_aug: Mat::<f64>::zeros(d, d),
            aug_row: vec![0.0_f64; d],
            v_scratch: vec![0.0_f64; d],
            col_exp: vec![0_i32; p],
            col_seen: vec![false; p],
            y_exp: 0,
            y_seen: false,
            active_shift: None,
        }
    }

    fn absorb_row(&mut self, x: MatRef<'_, f64>, y: &[f64], t: usize) -> SoResult<()> {
        if t == 0 && y[0] != 0.0 {
            self.active_shift = (0..self.p).find(|&j| x[(0, j)] == 1.0).map(|j0| (j0, y[0]));
        }

        if let Some((j0, shift)) = self.active_shift
            && (x[(t, j0)] != 1.0 || two_sum(y[t], -shift).1 != 0.0)
        {
            rls_ensure_y_scale(shift, &mut self.r_aug, &mut self.y_exp, &mut self.y_seen)?;
            let coeff = scale_by_pow2_exp(shift, self.col_exp[j0] - self.y_exp);
            for r in 0..=j0 {
                self.r_aug[(r, self.p)] += coeff * self.r_aug[(r, j0)];
            }
            self.active_shift = None;
        }

        let y_t_val = match self.active_shift {
            Some((_, shift)) => y[t] - shift,
            None => y[t],
        };

        for j in 0..self.p {
            rls_ensure_col_scale(
                j,
                x[(t, j)],
                &mut self.r_aug,
                &mut self.col_exp,
                &mut self.col_seen,
            )?;
        }
        rls_ensure_y_scale(y_t_val, &mut self.r_aug, &mut self.y_exp, &mut self.y_seen)?;

        for j in 0..self.p {
            self.aug_row[j] = scale_by_pow2_exp(x[(t, j)], -self.col_exp[j]);
        }
        self.aug_row[self.p] = scale_by_pow2_exp(y_t_val, -self.y_exp);
        givens_qr_update_row_in_place(self.r_aug.as_mut(), &self.aug_row, &mut self.v_scratch)
            .map_err(|e| map_streaming_qr_err(e, "RecursiveLs::fit"))?;

        if validate_finite_mat("r_aug", self.r_aug.as_ref()).is_err() {
            return Err(SoError::NumericalInstability(format!(
                "RecursiveLs::fit triangular QR factor overflowed finite precision at step {t}"
            )));
        }
        Ok(())
    }

    fn write_params_row(
        &self,
        row_idx: usize,
        beta_eq: &[f64],
        params: &mut Mat<f64>,
    ) -> SoResult<()> {
        for j in 0..self.p {
            let mut val = scale_by_pow2_exp(beta_eq[j], self.y_exp - self.col_exp[j]);
            if let Some((j0, shift)) = self.active_shift
                && j == j0
            {
                val += shift;
            }
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "RecursiveLs::fit parameter overflowed finite precision".to_owned(),
                ));
            }
            params[(row_idx, j)] = val;
        }
        Ok(())
    }
}

/// Exact Brown–Durbin–Evans (1975) Recursive Least Squares estimator via strictly causal
/// $O(p^2)$-per-step orthogonal Givens-QR updates (zero inverse-Gram subtraction; forecast
/// variance factor $f_t = 1 + \|R_{t-1}^{-\top} x_t\|_2^2 \ge 1$ identically).
#[derive(Debug, Clone, Copy, Default)]
pub struct RecursiveLs;

impl RecursiveLs {
    /// Run exact expanding-window Recursive Least Squares and CUSUM / CUSUM-SQ tests.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if $n \le p + 1$, inputs are non-finite/mismatched, or no prefix
    /// reaches full column rank $p$.
    pub fn fit(x: MatRef<'_, f64>, y: &[f64]) -> SoResult<RecursiveLsResult> {
        let (n, p) = validate_xy("RecursiveLs::fit", x, y)?;
        if n <= p + 1 {
            return Err(SoError::InsufficientObservations {
                context: "RecursiveLs::fit".to_owned(),
                required: p + 2,
                actual: n,
            });
        }

        let mut state = CausalRlsState::new(p);

        // Strictly causal accumulation of rows 0..p-1.
        for t in 0..(p - 1) {
            state.absorb_row(x, y, t)?;
        }

        // Advance t0 = p..n causally until prefix R_{0..t0} achieves full column rank p under
        // prefix-local column-equilibrated pivoted QR (`O(p^3)` per candidate step).
        let mut start_index_opt = None;
        let mut rx_check = Mat::<f64>::zeros(p, p);
        for t0 in p..n {
            state.absorb_row(x, y, t0 - 1)?;

            let all_diag_nz = (0..p).all(|j| state.r_aug[(j, j)] != 0.0);
            if !all_diag_nz {
                continue;
            }
            for c in 0..p {
                for r in 0..=c {
                    rx_check[(r, c)] = state.r_aug[(r, c)];
                }
                for r in (c + 1)..p {
                    rx_check[(r, c)] = 0.0;
                }
            }
            let (qr0, _, _) = factor_equilibrated_qr(rx_check.as_ref(), t0)?;
            if qr0.rank() == p {
                start_index_opt = Some(t0);
                break;
            }
        }

        let start_index = start_index_opt.ok_or_else(|| {
            SoError::SingularMatrix(
                "RecursiveLs::fit: no prefix of design matrix achieved full column rank".to_owned(),
            )
        })?;

        let n_steps = n - start_index;
        let mut params = Mat::<f64>::zeros(n_steps + 1, p);
        let mut beta_eq = vec![0.0_f64; p];
        solve_upper_tri(state.r_aug.as_ref(), p, &mut beta_eq)?;
        state.write_params_row(0, &beta_eq, &mut params)?;

        let mut recursive_residuals = Vec::with_capacity(n_steps);
        let mut xt_eq = vec![0.0_f64; p];
        let mut u_t = vec![0.0_f64; p];

        for step in 0..n_steps {
            let t = start_index + step;

            // Step A (Strictly F_{t-1}-measurable 1-step-ahead forecast):
            // Choose non-negative power-of-two row scale `row_e >= 0` when `x_t / 2^{col_exp}`
            // would exceed 2^332 so `x_t` shocks (e.g. `1e300` after `1e-25` history) never
            // overflow numerator or leverage denominator while preserving exact ratio `w_t`.
            let mut e_x_max: Option<i32> = None;
            for j in 0..p {
                let xtj = x[(t, j)];
                if xtj != 0.0 {
                    let ex = pow2_exponent(xtj);
                    let rel_e = ex - state.col_exp[j];
                    e_x_max = Some(e_x_max.map_or(rel_e, |cur| cur.max(rel_e)));
                }
            }
            let row_e = e_x_max.map_or(0, |e| if e > 332 { e } else { 0 });
            for j in 0..p {
                xt_eq[j] = scale_by_pow2_exp(x[(t, j)], -(state.col_exp[j] + row_e));
            }

            // Solve R_{t-1}^T u_t = x_{scaled, t} => sqrt(f_t) = 2^{row_e} * hypot(2^{-row_e}, ||u_t||_2).
            solve_upper_tri_transpose(state.r_aug.as_ref(), p, &xt_eq, &mut u_t)?;
            let denom_scaled = scale_by_pow2_exp(1.0, -row_e).hypot(l2_norm(&u_t));
            if !denom_scaled.is_finite() || denom_scaled <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "RecursiveLs::fit encountered invalid forecast scale {denom_scaled} at step {t}"
                )));
            }

            let pred_eq = dot(&xt_eq, &beta_eq)?;
            let y_adj_scaled = if let Some((j0, shift)) = state.active_shift {
                let xj0 = x[(t, j0)];
                if xj0 == 1.0 && two_sum(y[t], -shift).1 == 0.0 {
                    scale_by_pow2_exp(y[t] - shift, -row_e)
                } else {
                    let y_adj = (-shift).mul_add(xj0, y[t]);
                    if y_adj.is_finite() {
                        scale_by_pow2_exp(y_adj, -row_e)
                    } else {
                        scale_by_pow2_exp(y[t], -row_e) - scale_by_pow2_exp(xj0, -row_e) * shift
                    }
                }
            } else {
                scale_by_pow2_exp(y[t], -row_e)
            };
            let pred_scaled = scale_by_pow2_exp(pred_eq, state.y_exp);
            let wt = (y_adj_scaled - pred_scaled) / denom_scaled;
            if !wt.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "RecursiveLs::fit recursive residual overflowed at step {t}"
                )));
            }
            recursive_residuals.push(wt);

            // Step B (Absorb row t causally via O(p^2) planar Givens rotations & back-substitute).
            state.absorb_row(x, y, t)?;
            solve_upper_tri(state.r_aug.as_ref(), p, &mut beta_eq)?;
            state.write_params_row(step + 1, &beta_eq, &mut params)?;
        }

        // Compute scale-invariant CUSUM and CUSUM-SQ directly from `recursive_residuals` using
        // overflow/underflow-safe `l2_norm` normalization prior to accumulation.
        let w_norm = l2_norm(&recursive_residuals);
        let sqrt_t = (n_steps as f64).sqrt();

        let mut cusum = Vec::with_capacity(n_steps);
        let mut cusum_upper_5pct = Vec::with_capacity(n_steps);
        let mut cusum_lower_5pct = Vec::with_capacity(n_steps);
        let mut cusum_squares = Vec::with_capacity(n_steps);
        let mut acc_w_unit = 0.0_f64;
        let mut acc_w2_unit = 0.0_f64;
        let mut cusum_rejects_5pct = false;

        for (idx, &wt) in recursive_residuals.iter().enumerate() {
            let bound = 0.948 * sqrt_t * (1.0 + 2.0 * ((idx + 1) as f64) / (n_steps as f64));
            if w_norm > 0.0 {
                let ratio = wt / w_norm;
                acc_w_unit += ratio;
                acc_w2_unit += ratio * ratio;
                let c = acc_w_unit * sqrt_t;
                if c.abs() > bound {
                    cusum_rejects_5pct = true;
                }
                cusum.push(c);
                cusum_squares.push(acc_w2_unit.min(1.0));
            } else {
                cusum.push(0.0);
                cusum_squares.push(0.0);
            }
            cusum_upper_5pct.push(bound);
            cusum_lower_5pct.push(-bound);
        }

        Ok(RecursiveLsResult {
            start_index,
            params,
            recursive_residuals,
            cusum,
            cusum_upper_5pct,
            cusum_lower_5pct,
            cusum_squares,
            cusum_rejects_5pct,
        })
    }
}

#[cfg(test)]
mod residual_tests {
    use super::*;

    #[test]
    fn fused_ols_hc_scores_match_materialized_scores_and_errors() -> SoResult<()> {
        let x = Mat::from_fn(
            8,
            2,
            |i, j| if j == 0 { 1.0 } else { (i as f64 - 3.0) / 7.0 },
        );
        let fit = OlsModel::fit(x.as_ref(), &[0.5, 2., -1., 4., 0., 3., 3.5, -2.], None)?;
        // Hold the fit fixed while exercising both materialized-score branches.
        let mut weighted = fit.clone();
        weighted.weights = Some(vec![1.0; 8]);
        let mut whitened = fit.clone();
        whitened.whitened_scores = Some(Mat::from_fn(8, 2, |i, j| x[(i, j)] * fit.residuals[i]));
        let custom = [0.01, 0.25, 0.75, 0.4, 0.15, 0.1, 0.5, 0.3];
        for kind in [VcovKind::HC2, VcovKind::HC3, VcovKind::HC4] {
            let req = VcovRequest::new(kind, fit.df_resid);
            for request in [&req, &req.clone().with_hat_diag(&custom)] {
                let fused = fit.with_vcov(x.as_ref(), request)?;
                assert_eq!(fused.vcov_kind, kind);
                for reference in [&weighted, &whitened] {
                    let slow = reference.with_vcov(x.as_ref(), request)?;
                    assert_eq!(fused.std_errors, slow.std_errors);
                    assert_eq!(fused.t_values, slow.t_values);
                    assert_eq!(fused.p_values, slow.p_values);
                    for j in 0..2 {
                        for i in 0..2 {
                            assert_eq!(fused.vcov[(i, j)].to_bits(), slow.vcov[(i, j)].to_bits());
                        }
                    }
                }
            }
            for invalid in [
                req.clone().with_hat_diag(&custom[..7]),
                req.clone().with_hat_diag(&[1.0; 8]),
                req.clone().with_hat_diag(&[f64::NAN; 8]),
                req.clone().with_weights(&[1.0; 7]),
            ] {
                let err = fit.with_vcov(x.as_ref(), &invalid).err();
                assert!(err.is_some());
                assert_eq!(err, weighted.with_vcov(x.as_ref(), &invalid).err());
            }
        }
        Ok(())
    }

    #[test]
    fn qr_residual_preserves_subnormal_after_cancellation() -> SoResult<()> {
        let tiny = f64::from_bits(1);
        let x = Mat::from_fn(1, 3, |_, _| 1.0);
        let beta = [f64::MAX, tiny, -f64::MAX];
        let r = ols_work_residuals(x.as_ref(), &[0.0], &beta, true, "test")?;
        assert_eq!(r, [-tiny]);
        let x = Mat::from_fn(1, 3, |_, j| if j == 1 { 0.5 } else { 1.0 });
        let err = ols_work_residuals(x.as_ref(), &[0.0], &beta, true, "test");
        assert!(matches!(err, Err(SoError::NumericalInstability(detail))
            if detail.contains("test: residual at local index 0")));
        Ok(())
    }

    #[test]
    fn predict_table_rejects_predictor_nan_and_ignores_unused_y_nan() -> SoResult<()> {
        use so_core::{OwnedColumn, Table};

        let y = vec![1.0, 3.1, 4.9, 7.2, 8.8, 11.1];
        let x1 = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let train = Table::from_columns(vec![
            ("y".to_owned(), OwnedColumn::F64(y)),
            ("x1".to_owned(), OwnedColumn::F64(x1)),
        ])?;
        let fit = OlsModel::fit_formula("y ~ x1", &train.as_view(), MissingPolicy::Omit)?;

        // Holdout table with NaN in unused response column `y` must NOT drop rows or fail.
        let holdout_y_nan = Table::from_columns(vec![
            ("y".to_owned(), OwnedColumn::F64(vec![f64::NAN, f64::NAN])),
            ("x1".to_owned(), OwnedColumn::F64(vec![1.5, 3.5])),
        ])?;
        let preds = fit.predict_table(&holdout_y_nan.as_view())?;
        assert_eq!(preds.len(), 2);
        assert!(preds.iter().all(|v| v.is_finite()));

        // Predictor column with NaN must fail loudly instead of silently dropping row 1.
        let bad_x = Table::from_columns(vec![(
            "x1".to_owned(),
            OwnedColumn::F64(vec![1.5, f64::NAN]),
        )])?;
        assert!(fit.predict_table(&bad_x.as_view()).is_err());
        Ok(())
    }

    #[test]
    fn cluster_gram_bootstrap_matches_qr_across_v6_invariants() -> SoResult<()> {
        use so_infer::{BootstrapCiMethod, Sample};

        // Helper running forced-QR bootstrap_with_plan for exact parity checking.
        let run_qr_only = |x: MatRef<'_, f64>,
                           y: &[f64],
                           plan: &ResamplingPlan|
         -> SoResult<BootstrapJointEstimate> {
            let m = x.nrows();
            let shift_info = exact_unit_intercept_column(x).and_then(|j0| {
                select_exact_response_shift(y).map(|(shift, y_shifted)| (j0, shift, y_shifted))
            });
            let (y_work, shift_restore): (&[f64], Option<(usize, f64)>) = match &shift_info {
                Some((j0, shift, y_shifted)) => (y_shifted.as_slice(), Some((*j0, *shift))),
                None => (y, None),
            };
            let full_factor = solve_ols_full_rank_equilibrated_parts(
                x,
                y_work,
                m,
                "OlsModel::bootstrap_with_plan full sample",
            )?;
            let mut estimates = full_factor.beta.clone();
            if let Some((j0, shift)) = shift_restore {
                estimates[j0] += shift;
            }
            let reps_flat = bootstrap_with_plan_qr_replicates(
                x,
                y_work,
                plan,
                plan.n_replicates(),
                shift_restore,
            )?;
            let g = plan.jackknife_units().unwrap_or(0);
            let jk = compute_ols_loco_jackknife_deltas(x, y_work, plan, g, &full_factor.beta);
            BootstrapJointEstimate::from_replicates_with_deltas(
                plan.clone(),
                estimates,
                reps_flat,
                jk,
                None,
            )
        };

        // 1. Unbalanced clusters (variable M*) + BCa LOCO CI parity (<= 1e-11).
        let g = 18_usize;
        let p = 4_usize;
        let mut ids = Vec::new();
        let mut clusters = Vec::new();
        let mut rows_x = Vec::new();
        let mut y_base = Vec::new();
        let mut next_id = 1_i64;
        for c in 0..g {
            let sz = 10 + (c % 5) * 4;
            for k in 0..sz {
                let t = (next_id as f64) * 0.13;
                let x1 = t.sin() + 0.2 * (c as f64);
                let x2 = (0.7 * t).cos() - 0.15 * (k as f64);
                let x3 = (1.3 * t + 0.5).sin();
                ids.push(next_id);
                clusters.push(c as i64);
                rows_x.push([1.0, x1, x2, x3]);
                y_base.push(2.5 + 1.1 * x1 - 0.8 * x2 + 0.4 * x3 + 0.25 * (2.1 * t).sin());
                next_id += 1;
            }
        }
        let m = ids.len();
        let x = Mat::from_fn(m, p, |i, j| rows_x[i][j]);
        let sample = Sample::new(&ids, Some(&clusters))?;
        let plan = ResamplingPlan::one_way_cluster(&sample.rows(), 64, 2026)?;

        let fast = OlsModel::bootstrap_with_plan(x.as_ref(), &y_base, &plan)?;
        let qr = run_qr_only(x.as_ref(), &y_base, &plan)?;
        for j in 0..p {
            let cf = fast.component(j)?;
            let cq = qr.component(j)?;
            assert!((cf.estimate() - cq.estimate()).abs() <= 1e-12);
            for (&a, &b) in cf.replicates().iter().zip(cq.replicates().iter()) {
                assert!((a - b).abs() <= 1e-11, "rep drift at col {j}: {a} vs {b}");
            }
            let ci_f = cf.ci(BootstrapCiMethod::Bca, 0.95)?;
            let ci_q = cq.ci(BootstrapCiMethod::Bca, 0.95)?;
            if let (Some(cf_ci), Some(cq_ci)) = (ci_f, ci_q) {
                assert!((cf_ci.lower - cq_ci.lower).abs() <= 1e-11);
                assert!((cf_ci.upper - cq_ci.upper).abs() <= 1e-11);
            }
        }

        // 2. 1e15 response offset equivariance.
        let shift = 1.0e15_f64;
        let y_shift: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
        let fast_sh = OlsModel::bootstrap_with_plan(x.as_ref(), &y_shift, &plan)?;
        let qr_sh = run_qr_only(x.as_ref(), &y_shift, &plan)?;
        for j in 0..p {
            let cf = fast_sh.component(j)?;
            let cq = qr_sh.component(j)?;
            for (&a, &b) in cf.replicates().iter().zip(cq.replicates().iter()) {
                let scale = a.abs().max(b.abs()).max(1.0);
                assert!((a - b).abs() <= 1e-11 * scale);
            }
        }

        // 3a. Extreme response scale: near-f64::MAX response (2^1015) with O(1) design.
        let y_huge: Vec<f64> = y_base.iter().map(|&v| scale_by_pow2_exp(v, 1015)).collect();
        let fast_huge = OlsModel::bootstrap_with_plan(x.as_ref(), &y_huge, &plan)?;
        let qr_huge = run_qr_only(x.as_ref(), &y_huge, &plan)?;
        for j in 0..p {
            let cf = fast_huge.component(j)?;
            let cq = qr_huge.component(j)?;
            for (&a, &b) in cf.replicates().iter().zip(cq.replicates().iter()) {
                let denom = a.abs().max(b.abs()).max(1.0);
                assert!((a - b).abs() / denom <= 1e-11);
            }
        }

        // 3b. Opposite extreme column scales (1e80 and 1e-80) with O(1) response.
        let x_ext = Mat::from_fn(m, p, |i, j| match j {
            0 => 1.0,
            1 => rows_x[i][1] * 1.0e80,
            2 => rows_x[i][2] * 1.0e-80,
            _ => rows_x[i][3],
        });
        let fast_ext = OlsModel::bootstrap_with_plan(x_ext.as_ref(), &y_base, &plan)?;
        let qr_ext = run_qr_only(x_ext.as_ref(), &y_base, &plan)?;
        for j in 0..p {
            let cf = fast_ext.component(j)?;
            let cq = qr_ext.component(j)?;
            for (&a, &b) in cf.replicates().iter().zip(cq.replicates().iter()) {
                let denom = a.abs().max(b.abs()).max(1.0e-90);
                assert!((a - b).abs() / denom <= 1e-11);
            }
        }

        // 4. Rare-cluster singular draws: identical SingularMatrix (failed_count, b_min) vs QR.
        let x_rare = Mat::from_fn(m, 3, |i, j| match j {
            0 => 1.0,
            1 => rows_x[i][1],
            _ => {
                if clusters[i] == 0 {
                    1.0
                } else {
                    0.0
                }
            }
        });
        let err_fast = OlsModel::bootstrap_with_plan(x_rare.as_ref(), &y_base, &plan).err();
        let err_qr = run_qr_only(x_rare.as_ref(), &y_base, &plan).err();
        assert!(matches!(err_fast, Some(SoError::SingularMatrix(_))));
        assert_eq!(
            err_fast.as_ref().map(ToString::to_string),
            err_qr.as_ref().map(ToString::to_string)
        );
        Ok(())
    }
}
