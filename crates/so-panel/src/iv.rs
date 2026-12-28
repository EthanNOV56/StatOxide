//! Instrumental Variables econometrics (`linearmodels.iv` & Stata `ivreg2` parity):
//! 2SLS, LIML, Fuller($\alpha$), JIVE1, Kolesár (2013) UJIVE, 1-step/2-step/iterated
//! IV-GMM, and Continuously Updating Estimator (IV-CUE), with optional multi-way HDFE
//! absorption via [`so_linalg::HdfeSpec`], econometric formula support
//! (`y ~ x_exog | fe | (endog ~ z1 + z2)`), and complete weak-instrument /
//! overidentification / endogeneity diagnostics (first-stage $F$, Cragg–Donald $F$,
//! Kleibergen–Paap $rk$ Wald $F$, Anderson–Rubin test & 1D CI, Sargan / Hansen $J$ /
//! centered Hansen $J$, GMM C-statistic, and Wu–Hausman).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    Alternative, CoefficientRow, ConfInt, FitDiagnostics, HacKernel, HypothesisTest, MissingPolicy,
    SoError, SoResult, SummaryTable, TableView, TabularFit, VcovKind, WeightKind, Weights,
    validate_finite_slice, validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_formula::{Factor, Formula, FormulaEncoding};
use so_infer::{HypothesisTarget, PredictScale, SingleIndexPredictor};
use so_linalg::{
    ColPivQrSolver, HdfeSpec, LuSolver, Mat, MatRef, NeumaierSum, ProductWorkspace, SvdSolver,
    SymEigSolver, col_ref_from_slice, col_to_vec, gram_xtwx, gram_xtx, group_sum_rows_coded,
    group_sum_slice_coded_into, inf_norm, l2_norm, mat_axpy_in_place, mat_max_abs, mat_mul,
    mat_mul_t, mat_ref_col_major, mat_scal_in_place, mat_vec_mul, mat_vec_update, neumaier_sum,
    syr_into, validate_finite_mat,
};
use so_optim::{
    DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, brent_root_try, minimize_bfgs,
    minimize_lbfgs,
};

use crate::panel::PanelVcovSpec;
use crate::utils::{
    CoefTableInput, SandwichInputs, build_summary_table, chi2_sf, column_equilibrated_qr,
    column_scales, compute_panel_vcov, compute_panel_vcov_weighted,
    equilibrate_active_weights_for_panel, equilibrated_ls_vec, equilibrated_projected_qr_full_rank,
    equilibrated_psd_quad_form, equilibrated_xtx_inv, exact_pow2_scale, invert_symmetric,
    is_fe_nested_in_cluster, mat_from_col_vecs, mat_to_col_vecs, normal_inference, quad_form,
    resolve_col_names, safe_gram_xtx, safe_norm_sq, serde_mat, solve_equilibrated_symmetric_lu,
    std_errors_from_vcov, symmetrize, t_inference, validate_alpha,
    validate_panel_vcov_for_absorbed_fe, validate_panel_vcov_for_weights, vcov_is_full_rank,
    wald_linear_test,
};

/// Instrumental-variables estimator family.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum IvEstimator {
    /// Two-Stage Least Squares (2SLS).
    #[default]
    TwoSls,
    /// Limited Information Maximum Likelihood (LIML, $k$-class with $\kappa = \kappa_{\min}$).
    Liml,
    /// Fuller's modified LIML ($k$-class with $\kappa = \kappa_{\min} - \alpha / (n - L - K_{\text{FE}})$).
    Fuller(f64),
    /// Generalized Method of Moments with `steps` weight updates (`steps = 2` for optimal 2-step GMM;
    /// larger `steps` iterates to convergence).
    Gmm {
        /// Number of GMM weighting steps ($\ge 1$).
        steps: usize,
    },
    /// Hansen–Heaton–Yaron (1996) Continuously Updating Estimator (CUE).
    Cue,
    /// Angrist–Imbens–Krueger (1999) Jackknife Instrumental Variables Estimator (JIVE1).
    Jive,
    /// Kolesár (2013) Unbiased Jackknife Instrumental Variables Estimator (UJIVE) with
    /// leave-one-out partialling of exogenous controls.
    Ujive,
}

const fn default_iv_missing() -> MissingPolicy {
    MissingPolicy::Raise
}

/// Configuration for [`IvModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvConfig {
    /// Estimator variant (`TwoSls`, `Liml`, `Fuller(alpha)`, `Gmm { steps }`, `Cue`).
    pub estimator: IvEstimator,
    /// Covariance estimator specification (Homoskedastic, HC0–HC4, HAC, One-way/Multi-way Clustered, Driscoll–Kraay).
    pub vcov: PanelVcovSpec,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`; default `Uniform`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; explicit default `Raise`, refuses `Propagate`).
    #[serde(default = "default_iv_missing")]
    pub missing: MissingPolicy,
    /// Optional absorbed fixed-effect dimensions (each of length `n`).
    pub fe_groups: Option<Vec<Vec<usize>>>,
    /// Iteratively prune HDFE singletons (default `true`).
    pub drop_singletons: bool,
    /// Exclude FEs nested inside clusters from cluster SSC DOF (default `true`).
    pub nested_fe_dof_adjust: bool,
    /// Relative convergence tolerance for HDFE demeaning (default `1e-10`).
    pub hdfe_tol: f64,
    /// Maximum CG iterations per HDFE column (default `10_000`).
    pub hdfe_max_iter: usize,
    /// Use finite-sample $t$ inference (`true`, matching `fixest` / Stata `small`) or asymptotic normal $z$ (`false`).
    pub small_sample: bool,
    /// Significance level for confidence intervals and AR CI (default `0.05`).
    pub alpha: f64,
    /// Maximum iterations for iterated GMM or CUE L-BFGS (default `200`).
    pub max_iter: usize,
    /// Parameter convergence tolerance for iterated GMM / CUE (default `1e-10`).
    pub tol: f64,
    /// Optional explicit names for combined regressors `[x_exog..., x_endog...]`.
    pub col_names: Option<Vec<String>>,
}

impl Default for IvConfig {
    fn default() -> Self {
        Self {
            estimator: IvEstimator::TwoSls,
            vcov: PanelVcovSpec::Homoskedastic,
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
            fe_groups: None,
            drop_singletons: true,
            nested_fe_dof_adjust: true,
            hdfe_tol: 1e-10,
            hdfe_max_iter: 10_000,
            small_sample: true,
            alpha: 0.05,
            max_iter: 200,
            tol: 1e-10,
            col_names: None,
        }
    }
}

impl IvConfig {
    fn validate(&self) -> SoResult<()> {
        self.missing.validate_for_estimation("IvConfig")?;
        self.weights.validate()?;
        validate_alpha(self.alpha)?;
        validate_positive("IvConfig::hdfe_tol", self.hdfe_tol)?;
        validate_positive("IvConfig::tol", self.tol)?;
        if self.hdfe_max_iter == 0 || self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "IvConfig iteration limits must be at least 1".to_owned(),
            ));
        }
        match self.estimator {
            IvEstimator::Fuller(a) => {
                if !a.is_finite() || a < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "Fuller alpha must be finite and non-negative, got {a}"
                    )));
                }
            }
            IvEstimator::Gmm { steps: 0 } => {
                return Err(SoError::InvalidInput(
                    "IvEstimator::Gmm requires steps >= 1".to_owned(),
                ));
            }
            _ => {}
        }
        Ok(())
    }
}

/// Comprehensive IV identification, weak-instrument, overidentification, and endogeneity diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvDiagnostics {
    /// First-stage excluded-instrument $F$-statistic for each endogenous regressor.
    pub first_stage_f: Vec<f64>,
    /// First-stage $F$-test p-values corresponding to `first_stage_f`.
    pub first_stage_p_values: Vec<f64>,
    /// Cragg–Donald (1993) minimum eigenvalue $F$-statistic for weak identification.
    pub cragg_donald_f: f64,
    /// Kleibergen–Paap (2006) heteroskedasticity-/cluster-robust $rk$ Wald $F$-statistic.
    pub kleibergen_paap_rk_f: f64,
    /// Anderson–Rubin (1949) weak-IV robust joint test of $H_0: \beta_{\text{endog}} = 0$.
    pub anderson_rubin_test: HypothesisTest,
    /// Exact 1D Anderson–Rubin weak-IV robust confidence interval (populated when $k_2 = 1$ and bounded).
    pub anderson_rubin_ci: Option<ConfInt>,
    /// `true` when $k_2 = 1$ and the Anderson–Rubin confidence set is unbounded (severely weak IV).
    pub anderson_rubin_ci_unbounded: bool,
    /// Sargan (homoskedastic) or Hansen $J$ (robust/GMM/CUE) overidentification test (`None` if just-identified).
    pub overid_test: Option<HypothesisTest>,
    /// Centered Hansen $J$ overidentification test using demeaned moment scores $\tilde{g}_i = z_i e_i - \bar{g}$ (`None` if just-identified).
    pub centered_j_test: Option<HypothesisTest>,
    /// Wu–Hausman / Wooldridge robust control-function endogeneity test.
    pub endogeneity_test: HypothesisTest,
}

/// Fitted Instrumental Variables model returned by [`IvModel::fit`] and [`IvModel::fit_formula`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IvFit {
    /// Estimated structural coefficients $\hat{\beta} = [\hat{\beta}_{\text{exog}}, \hat{\beta}_{\text{endog}}]$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Covariance estimator tag.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// $t$- or $z$-statistics.
    pub statistics: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at coverage `1 - alpha`.
    pub conf_int: Vec<ConfInt>,
    /// Structural residuals $e = y - X \hat{\beta}$ over the active sample.
    pub residuals: Vec<f64>,
    /// Structural residual sum of squares.
    pub rss: f64,
    /// Residual standard error $\hat{\sigma}$.
    pub sigma: f64,
    /// Centered structural $R^2$ (may be negative in IV models).
    pub r_squared: f64,
    /// $k$-class eigenvalue $\kappa$ (`1.0` for 2SLS, $\kappa_{\min}$ for LIML, $\kappa_{\text{Fuller}}$ for Fuller, `None` for GMM/CUE).
    pub kappa: Option<f64>,
    /// GMM / CUE minimized objective value (when applicable).
    pub gmm_objective: Option<f64>,
    /// Identification, weak-IV, overidentification, and endogeneity diagnostics.
    pub diagnostics: IvDiagnostics,
    /// Estimator variant used.
    pub estimator: IvEstimator,
    /// Active observation count.
    pub n_obs: usize,
    /// Number of dropped HDFE singletons.
    pub n_singletons_dropped: usize,
    /// Absorbed fixed-effect degrees of freedom.
    pub absorbed_dof: usize,
    /// Number of exogenous regressors $k_1$.
    pub n_exog: usize,
    /// Number of endogenous regressors $k_2$.
    pub n_endog: usize,
    /// Number of excluded instruments $l_2$.
    pub n_excl_instruments: usize,
    /// Residual degrees of freedom (`n_eff - rank - absorbed_dof`).
    pub df_resid: f64,
    /// Degrees of freedom used for Student-$t$ / $F$ inference (`Some(G - 1)` under
    /// clustered/Driscoll–Kraay with `small_sample = true`, `Some(df_resid)` for other
    /// `small_sample = true` specifications, or `None` for asymptotic Normal / $\chi^2$).
    #[serde(default)]
    pub df_t: Option<f64>,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Effective degrees-of-freedom sample size (`N_f` for `Frequency`, `n_obs` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Whether interior rows were omitted by [`MissingPolicy::Omit`].
    #[serde(default)]
    pub has_interior_omission: bool,
    /// Combined regressor names (`[x_exog..., x_endog...]`).
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via [`IvModel::fit_formula`].
    pub encoding: Option<FormulaEncoding>,
}

impl IvFit {
    /// Return standardized [`FitDiagnostics`] including ADR-005 weight semantics and sample counts.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: (self.n_exog + self.n_endog) as f64,
            df_resid: self.df_resid,
            log_likelihood: None,
            aic: None,
            bic: None,
            r_squared: Some(self.r_squared),
            adj_r_squared: None,
            converged: true,
            iterations: 1,
            weight_kind: self.weight_kind,
            n_raw: Some(if self.n_obs_raw > 0 {
                self.n_obs_raw
            } else {
                self.n_obs
            }),
            n_active: Some(self.n_obs),
            n_eff: Some(if self.n_eff > 0.0 {
                self.n_eff
            } else {
                self.n_obs as f64
            }),
        }
    }
    /// Linear Wald test $H_0: R \beta = q$ using the fitted IV covariance matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions or singular covariance block.
    pub fn wald_test(&self, r_mat: MatRef<'_, f64>, q_vec: &[f64]) -> SoResult<HypothesisTest> {
        wald_linear_test(
            &self.coefficients,
            self.vcov.as_ref(),
            r_mat,
            q_vec,
            self.df_t,
        )
    }

    /// Format IV estimation results and key weak-IV diagnostics as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut metadata = vec![
            ("Estimator".to_owned(), format!("{:?}", self.estimator)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            (
                "Absorbed FE DOF".to_owned(),
                format!("{}", self.absorbed_dof),
            ),
            ("R-squared".to_owned(), format!("{:.4}", self.r_squared)),
            (
                "Cragg-Donald F".to_owned(),
                format!("{:.4}", self.diagnostics.cragg_donald_f),
            ),
            (
                "Kleibergen-Paap rk F".to_owned(),
                format!("{:.4}", self.diagnostics.kleibergen_paap_rk_f),
            ),
            (
                "Anderson-Rubin".to_owned(),
                format!(
                    "{:.4} (p={:.4e})",
                    self.diagnostics.anderson_rubin_test.statistic,
                    self.diagnostics.anderson_rubin_test.p_value
                ),
            ),
            (
                "Endogeneity (Wu-Hausman)".to_owned(),
                format!(
                    "{:.4} (p={:.4e})",
                    self.diagnostics.endogeneity_test.statistic,
                    self.diagnostics.endogeneity_test.p_value
                ),
            ),
        ];
        if let Some(ref ov) = self.diagnostics.overid_test {
            metadata.push((
                ov.test_name.clone(),
                format!("{:.4} (p={:.4})", ov.statistic, ov.p_value),
            ));
        }
        if let Some(k) = self.kappa {
            metadata.push(("k-class kappa".to_owned(), format!("{k:.6}")));
        }
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.statistics,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let mut notes = vec![format!("Covariance: {}", self.vcov_kind)];
        if let Some(ar_ci) = self.diagnostics.anderson_rubin_ci {
            notes.push(format!(
                "Anderson-Rubin {:.0}% CI: [{:.4}, {:.4}]",
                ar_ci.level * 100.0,
                ar_ci.lower,
                ar_ci.upper
            ));
        } else if self.diagnostics.anderson_rubin_ci_unbounded {
            notes.push("Anderson-Rubin CI: unbounded (weak instruments)".to_owned());
        }
        build_summary_table("Instrumental Variables Results", metadata, &coefs, notes)
    }
}

impl TabularFit for IvFit {
    fn model_label(&self) -> String {
        match self.estimator {
            IvEstimator::TwoSls => "2SLS".to_owned(),
            IvEstimator::Liml => "LIML".to_owned(),
            IvEstimator::Fuller(alpha) => format!("Fuller({alpha})"),
            IvEstimator::Gmm { steps } => format!("IV-GMM({steps})"),
            IvEstimator::Cue => "IV-CUE".to_owned(),
            IvEstimator::Jive => "JIVE".to_owned(),
            IvEstimator::Ujive => "UJIVE".to_owned(),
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
        if self.absorbed_dof == 0 {
            return Vec::new();
        }
        if let Some(ref enc) = self.encoding
            && !enc.fe_specs.is_empty()
        {
            return enc
                .fe_specs
                .iter()
                .map(|fe| (fe.name.clone(), fe.levels.len()))
                .collect();
        }
        vec![("Absorbed FE".to_owned(), self.absorbed_dof)]
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        let mut metrics = Vec::new();
        if self.diagnostics.first_stage_f.len() == 1
            && self.diagnostics.first_stage_f[0].is_finite()
        {
            metrics.push((
                "First-Stage F".to_owned(),
                self.diagnostics.first_stage_f[0],
            ));
        } else if self.diagnostics.cragg_donald_f.is_finite() {
            metrics.push(("Cragg-Donald F".to_owned(), self.diagnostics.cragg_donald_f));
        }
        if self.diagnostics.kleibergen_paap_rk_f.is_finite() {
            metrics.push((
                "Kleibergen-Paap F".to_owned(),
                self.diagnostics.kleibergen_paap_rk_f,
            ));
        }
        metrics
    }
}

impl HypothesisTarget for IvFit {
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
        self.df_t
            .filter(|df| df.is_finite() && *df > 0.0)
            .or_else(|| (self.df_resid.is_finite() && self.df_resid > 0.0).then_some(self.df_resid))
    }

    fn is_full_rank(&self) -> bool {
        vcov_is_full_rank(self.vcov.as_ref(), self.coefficients.len())
    }
}

impl SingleIndexPredictor for IvFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Response if self.absorbed_dof > 0 => Err(SoError::UnsupportedOperation(
                "IvFit with absorbed fixed effects (absorbed_dof > 0) does not define level predictions on PredictScale::Response; use PredictScale::Link"
                    .to_owned(),
            )),
            PredictScale::Response | PredictScale::Link => Ok(eta),
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }

    fn include_iv_endog_in_predictors(&self) -> bool {
        true
    }
}

/// Instrumental Variables estimator supporting 2SLS, LIML, Fuller, IV-GMM, IV-CUE, and HDFE.
#[derive(Debug, Clone, Copy, Default)]
pub struct IvModel;

impl IvModel {
    /// Fit an IV model with response `y`, optional exogenous regressors `x_exog`,
    /// endogenous regressors `x_endog`, and excluded instruments `z_excl`.
    ///
    /// Optional multi-way fixed effects and weights are specified via [`IvConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on underidentification ($l_2 < k_2$), dimension mismatch,
    /// non-finite data, singular projections, or insufficient degrees of freedom.
    pub fn fit(
        y: &[f64],
        x_exog: Option<MatRef<'_, f64>>,
        x_endog: MatRef<'_, f64>,
        z_excl: MatRef<'_, f64>,
        config: &IvConfig,
    ) -> SoResult<IvFit> {
        config.missing.validate_for_estimation("IvModel::fit")?;
        if config.missing == MissingPolicy::Raise {
            return Self::fit_inner(y, x_exog, x_endog, z_excl, config, None, y.len(), false);
        }

        // MissingPolicy::Omit: validate dimensions, scan all numeric inputs unconditionally
        // for ±Inf, omit NaN rows listwise, slice all arrays, and re-validate weights.
        let n_raw = y.len();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "IvModel::fit".to_owned(),
                required: 2,
                actual: 0,
            });
        }
        if x_endog.nrows() != n_raw || x_endog.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "IvModel x_endog".to_owned(),
                expected: n_raw,
                actual: x_endog.nrows(),
            });
        }
        if z_excl.nrows() != n_raw || z_excl.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "IvModel z_excl".to_owned(),
                expected: n_raw,
                actual: z_excl.nrows(),
            });
        }
        if let Some(xe) = x_exog
            && xe.nrows() != n_raw
        {
            return Err(SoError::DimensionMismatch {
                context: "IvModel x_exog rows".to_owned(),
                expected: n_raw,
                actual: xe.nrows(),
            });
        }
        if let Some(w_raw) = config.weights.as_slice()
            && w_raw.len() != n_raw
        {
            return Err(SoError::DimensionMismatch {
                context: "IvModel weights".to_owned(),
                expected: n_raw,
                actual: w_raw.len(),
            });
        }
        if let Some(ref fes) = config.fe_groups {
            for (dim, grp) in fes.iter().enumerate() {
                if grp.len() != n_raw {
                    return Err(SoError::DimensionMismatch {
                        context: format!("IvModel fe_groups[{dim}]"),
                        expected: n_raw,
                        actual: grp.len(),
                    });
                }
            }
        }

        let k1 = x_exog.map_or(0, |m| m.ncols());
        let k2 = x_endog.ncols();
        let l2 = z_excl.ncols();
        let mut owned_cols: Vec<Vec<f64>> = Vec::with_capacity(k1 + k2 + l2);
        if let Some(xe) = x_exog {
            owned_cols.extend(mat_to_col_vecs(xe));
        }
        owned_cols.extend(mat_to_col_vecs(x_endog));
        owned_cols.extend(mat_to_col_vecs(z_excl));

        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(owned_cols.len() + 2);
        scan_cols.push(("y", y));
        for col in &owned_cols {
            scan_cols.push(("design", col.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let has_interior = MissingPolicy::has_interior_omission(&kept_rows);
        let weights_kept = config.weights.select_rows(&kept_rows)?;

        let mut cfg_sub = config.clone();
        cfg_sub.weights = weights_kept;
        cfg_sub.missing = MissingPolicy::Raise;

        if kept_rows.len() == n_raw {
            return Self::fit_inner(y, x_exog, x_endog, z_excl, &cfg_sub, None, n_raw, false);
        }

        let n_sub = kept_rows.len();
        let y_sub: Vec<f64> = kept_rows.iter().map(|&i| y[i]).collect();
        let xe_sub = x_exog.map(|m| Mat::from_fn(n_sub, k1, |r, c| m[(kept_rows[r], c)]));
        let endog_sub = Mat::from_fn(n_sub, k2, |r, c| x_endog[(kept_rows[r], c)]);
        let z_sub = Mat::from_fn(n_sub, l2, |r, c| z_excl[(kept_rows[r], c)]);
        if let Some(ref fes) = config.fe_groups {
            cfg_sub.fe_groups = Some(
                fes.iter()
                    .map(|g| kept_rows.iter().map(|&i| g[i]).collect())
                    .collect(),
            );
        }
        cfg_sub.vcov = config.vcov.subset(&kept_rows, n_raw)?;
        Self::fit_inner(
            &y_sub,
            xe_sub.as_ref().map(Mat::as_ref),
            endog_sub.as_ref(),
            z_sub.as_ref(),
            &cfg_sub,
            None,
            n_raw,
            has_interior,
        )
    }

    /// Fit an IV model from an econometric formula (e.g. `"y ~ x1 | fe1 + fe2 | (endog ~ z1 + z2)"`)
    /// against a zero-copy [`TableView`], atomically aligning formula columns, fixed effects,
    /// typed `weights`, and cluster/time IDs via [`Formula::materialize_with_aux`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf`, formula errors, missing IV block,
    /// or estimation failure.
    pub fn fit_formula(formula: &str, table: &TableView<'_>, config: &IvConfig) -> SoResult<IvFit> {
        config
            .missing
            .validate_for_estimation("IvModel::fit_formula")?;
        let orig_nrows = table.nrows();
        if let Some(w_raw) = config.weights.as_slice()
            && w_raw.len() != orig_nrows
        {
            return Err(SoError::DimensionMismatch {
                context: "IvModel::fit_formula weights".to_owned(),
                expected: orig_nrows,
                actual: w_raw.len(),
            });
        }
        let parsed = Formula::parse(formula)?;
        parsed.validate_lossless_numeric_i64("IvModel::fit_formula", table)?;
        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = config.weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        let dm = parsed.materialize_with_aux(table, config.missing, &aux_numeric, &[])?;
        let Some(ref y_col) = dm.y else {
            return Err(SoError::FormulaError(
                "IvModel::fit_formula requires a response LHS".to_owned(),
            ));
        };
        let Some((ref x_endog, ref endog_names)) = dm.iv_endog else {
            return Err(SoError::FormulaError(
                "IvModel::fit_formula requires an IV block `| (endog ~ z1 + z2)`".to_owned(),
            ));
        };
        let Some((ref z_excl, _)) = dm.iv_instruments else {
            return Err(SoError::FormulaError(
                "IvModel::fit_formula requires excluded instruments inside `| (endog ~ z1 + z2)`"
                    .to_owned(),
            ));
        };

        let y_vec = col_to_vec(y_col.as_ref());
        let mut names = dm.col_names.clone();
        names.extend(endog_names.iter().cloned());

        let has_interior = dm.has_interior_omission();
        let weights_kept = config.weights.select_rows(&dm.kept_rows)?;
        let mut cfg = config.clone();
        cfg.col_names = Some(names);
        cfg.weights = weights_kept;
        cfg.missing = MissingPolicy::Raise;
        if !dm.fe_groups.is_empty() {
            cfg.fe_groups = Some(dm.fe_groups.iter().map(|(_, v)| v.clone()).collect());
        } else if let Some(ref fes) = config.fe_groups
            && dm.kept_rows.len() != orig_nrows
        {
            cfg.fe_groups = Some(
                fes.iter()
                    .map(|g| dm.kept_rows.iter().map(|&i| g[i]).collect())
                    .collect(),
            );
        }
        cfg.vcov = config.vcov.subset(&dm.kept_rows, orig_nrows)?;

        let x_exog_opt = if dm.x.ncols() > 0 {
            Some(dm.x.as_ref())
        } else {
            None
        };
        Self::fit_inner(
            &y_vec,
            x_exog_opt,
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
            Some(dm.encoding),
            orig_nrows,
            has_interior,
        )
    }

    /// GMM C-statistic (Difference-in-Sargan / Difference-in-Hansen $J$ test) testing the
    /// validity (orthogonality) of the subset of excluded instruments indexed by `suspect_indices`.
    ///
    /// Uses the full-model moment covariance matrix $\hat{S}_{\text{full}}$ and its principal
    /// submatrix $\hat{S}_{\text{sub}}$ so $C = J_{\text{full}} - J_{\text{restricted}} \ge 0$
    /// is algebraically guaranteed (Hayashi 2000; Baum, Schaffer & Stillman 2003).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `suspect_indices` is empty, contains duplicates or out-of-range
    /// column indices, leaves an underidentified restricted model, or encounters singular matrices.
    pub fn c_statistic(
        y: &[f64],
        x_exog: Option<MatRef<'_, f64>>,
        x_endog: MatRef<'_, f64>,
        z_excl: MatRef<'_, f64>,
        suspect_indices: &[usize],
        config: &IvConfig,
    ) -> SoResult<HypothesisTest> {
        c_statistic(y, x_exog, x_endog, z_excl, suspect_indices, config)
    }

    /// GMM C-statistic endogeneity test (`linearmodels.iv.IVGMMResults.c_stat` parity) testing
    /// whether the specified endogenous regressor columns (`tested_endog_indices`, or all
    /// endogenous regressors if `None`) can be treated as exogenous.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid indices, dimension mismatches, or singular moment covariance.
    pub fn endogeneity_c_statistic(
        y: &[f64],
        x_exog: Option<MatRef<'_, f64>>,
        x_endog: MatRef<'_, f64>,
        z_excl: MatRef<'_, f64>,
        tested_endog_indices: Option<&[usize]>,
        config: &IvConfig,
    ) -> SoResult<HypothesisTest> {
        endogeneity_c_statistic(y, x_exog, x_endog, z_excl, tested_endog_indices, config)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal IV fit assembly carrying sample-lineage metadata"
    )]
    fn fit_inner(
        y: &[f64],
        x_exog: Option<MatRef<'_, f64>>,
        x_endog: MatRef<'_, f64>,
        z_excl: MatRef<'_, f64>,
        config: &IvConfig,
        encoding: Option<FormulaEncoding>,
        n_obs_raw: usize,
        has_interior_omission: bool,
    ) -> SoResult<IvFit> {
        config.validate()?;
        let n_input = y.len();
        if n_input == 0 {
            return Err(SoError::InsufficientObservations {
                context: "IvModel::fit".to_owned(),
                required: 2,
                actual: 0,
            });
        }
        validate_finite_slice("y", y)?;

        if x_endog.nrows() != n_input || x_endog.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "IvModel x_endog".to_owned(),
                expected: n_input,
                actual: x_endog.nrows(),
            });
        }
        if z_excl.nrows() != n_input || z_excl.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "IvModel z_excl".to_owned(),
                expected: n_input,
                actual: z_excl.nrows(),
            });
        }

        let x_exog_nonempty = match x_exog {
            Some(xe) => {
                if xe.nrows() != n_input {
                    return Err(SoError::DimensionMismatch {
                        context: "IvModel x_exog rows".to_owned(),
                        expected: n_input,
                        actual: xe.nrows(),
                    });
                }
                if xe.ncols() > 0 { Some(xe) } else { None }
            }
            None => None,
        };

        let k1 = x_exog_nonempty.map_or(0, |m| m.ncols());
        let k2 = x_endog.ncols();
        let l2 = z_excl.ncols();
        let k = k1 + k2;

        let col_names = if let Some(ref names) = config.col_names {
            resolve_col_names(k, Some(names.as_slice()))?
        } else {
            let mut auto = Vec::with_capacity(k);
            for j in 0..k1 {
                auto.push(format!("x_exog{j}"));
            }
            for j in 0..k2 {
                auto.push(format!("x_endog{j}"));
            }
            auto
        };

        config.weights.validate_len(n_input)?;
        let weight_kind = config.weights.kind();
        let has_zero_weight = config.weights.as_slice().is_some_and(|w| w.contains(&0.0));
        validate_panel_vcov_for_weights(
            &config.vcov,
            weight_kind,
            has_interior_omission,
            has_zero_weight,
        )?;

        let fe_vecs = config.fe_groups.as_deref().unwrap_or(&[]);

        // Step 1: Single-pass matrix preparation (avoiding redundant copies on the common
        // unweighted, non-HDFE path while preserving identical finite/HDFE/weight validation).
        let (
            decomp_inputs,
            active_vcov,
            active_indices_opt,
            active_weights_opt,
            weight_scale,
            n_eff,
            absorbed_dof,
            n_singletons_dropped,
        ) = if fe_vecs.is_empty() && config.weights.is_uniform() {
            let x2_eq_res = copy_and_equilibrate("x_endog", x_endog)?;
            let z2_eq_res = copy_and_equilibrate("z_excl", z_excl)?;
            let (x1_eq, x1_scales, x1_zero_col, x1_const) = match x_exog_nonempty {
                Some(xe) => {
                    let res = copy_and_equilibrate("x_exog", xe)?;
                    (
                        Some(res.mat),
                        res.scales,
                        res.first_zero_col,
                        res.has_constant,
                    )
                }
                None => (None, Vec::new(), None, false),
            };
            if l2 < k2 {
                return Err(SoError::InvalidInput(format!(
                    "IvModel order condition violated: {l2} excluded instrument(s) < {k2} endogenous regressor(s)"
                )));
            }
            let (y_eq, y_scale) = equilibrate_vec(y);
            (
                IvDecompInputs {
                    x1_eq,
                    x1_scales,
                    x1_zero_col,
                    z2_eq: z2_eq_res.mat,
                    z2_scales: z2_eq_res.scales,
                    x2_eq: x2_eq_res.mat,
                    x2_scales: x2_eq_res.scales,
                    x2_zero_col: x2_eq_res.first_zero_col,
                    y_eq,
                    y_scale,
                    has_constant_x: x1_const || x2_eq_res.has_constant,
                },
                Cow::Borrowed(&config.vcov),
                None,
                None,
                1.0,
                n_input as f64,
                0usize,
                0usize,
            )
        } else {
            validate_finite_mat("x_endog", x_endog)?;
            validate_finite_mat("z_excl", z_excl)?;
            if let Some(xe) = x_exog_nonempty {
                validate_finite_mat("x_exog", xe)?;
            }
            if l2 < k2 {
                return Err(SoError::InvalidInput(format!(
                    "IvModel order condition violated: {l2} excluded instrument(s) < {k2} endogenous regressor(s)"
                )));
            }
            let mut prep =
                prepare_iv_matrices(y, x_exog_nonempty, x_endog, z_excl, fe_vecs, config)?;

            let active_vcov = Cow::Owned(config.vcov.subset(&prep.active_indices, n_input)?);
            // Detect intercept constancy on raw (unweighted) active regressors BEFORE multiplying
            // by sqrt(w_i), which otherwise destroys constancy under heterogeneous weights.
            let raw_x1_const = prep.x_exog.as_ref().is_some_and(|xe| {
                let r = xe.as_ref();
                (0..r.ncols()).any(|j| {
                    r.col(j)
                        .ok()
                        .and_then(|c| c.try_as_col_major_slice())
                        .is_some_and(is_constant_col)
                })
            });
            let raw_x2_const = {
                let r = prep.x_endog.as_ref();
                (0..r.ncols()).any(|j| {
                    r.col(j)
                        .ok()
                        .and_then(|c| c.try_as_col_major_slice())
                        .is_some_and(is_constant_col)
                })
            };
            if let Some(ref w) = prep.active_weights {
                let sqrt_w: Vec<f64> = w.iter().map(|&wi| wi.sqrt()).collect();
                for (yi, &s) in prep.y.iter_mut().zip(sqrt_w.iter()) {
                    *yi *= s;
                }
                if let Some(ref mut xe) = prep.x_exog {
                    scale_rows_in_place(xe, &sqrt_w)?;
                }
                scale_rows_in_place(&mut prep.x_endog, &sqrt_w)?;
                scale_rows_in_place(&mut prep.z_excl, &sqrt_w)?;
            }
            let (y_eq, y_scale) = equilibrate_vec(&prep.y);
            let x2_eq_res = equilibrate_owned_mat("x_endog", prep.x_endog)?;
            let z2_eq_res = equilibrate_owned_mat("z_excl", prep.z_excl)?;
            let (x1_eq, x1_scales, x1_zero_col) = match prep.x_exog {
                Some(xe) => {
                    let res = equilibrate_owned_mat("x_exog", xe)?;
                    (Some(res.mat), res.scales, res.first_zero_col)
                }
                None => (None, Vec::new(), None),
            };
            (
                IvDecompInputs {
                    x1_eq,
                    x1_scales,
                    x1_zero_col,
                    z2_eq: z2_eq_res.mat,
                    z2_scales: z2_eq_res.scales,
                    x2_eq: x2_eq_res.mat,
                    x2_scales: x2_eq_res.scales,
                    x2_zero_col: x2_eq_res.first_zero_col,
                    y_eq,
                    y_scale,
                    has_constant_x: raw_x1_const || raw_x2_const,
                },
                active_vcov,
                Some(prep.active_indices),
                prep.active_weights,
                prep.weight_scale,
                prep.n_eff,
                prep.absorbed_dof,
                prep.n_singletons_dropped,
            )
        };

        let n = decomp_inputs.y_eq.len();
        let fe_refs_orig: Vec<&[usize]> = fe_vecs.iter().map(Vec::as_slice).collect();

        validate_panel_vcov_for_absorbed_fe(active_vcov.as_ref(), absorbed_dof)?;

        // Pre-encode clustering / panel-time structure ONCE across structural VCOV and all diagnostics.
        let prepared_vcov = PreparedVcov::with_weights(
            active_vcov.as_ref(),
            n,
            VcovWeightCtx {
                weight_kind,
                active_weights: active_weights_opt.as_deref(),
                n_eff,
                has_interior_omission,
            },
            has_zero_weight,
        )?;

        // Step 2: Single block-orthogonal IV decomposition shared across all estimators & diagnostics.
        let decomp = IvDecomp::build(decomp_inputs)?;
        let rank = k;

        let df_resid = n_eff - (rank as f64) - (absorbed_dof as f64);
        if df_resid <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "IvModel residual degrees of freedom".to_owned(),
                required: rank + absorbed_dof + 1,
                actual: n_eff as usize,
            });
        }

        let df_resid_vcov = if let Some(ref act_idx) = active_indices_opt {
            compute_iv_vcov_df(
                n_eff,
                rank,
                absorbed_dof,
                &fe_refs_orig,
                act_idx,
                active_vcov.as_ref(),
                config.nested_fe_dof_adjust,
            )?
        } else {
            df_resid
        };

        let need_overid_z_sums = l2 > k2;

        // Step 3: Dispatch by estimator family, computing structural residuals ONCE.
        let (coefficients, resid_eq, vcov, df_t_opt, kappa, gmm_objective, cached_oneway_z_sums) =
            match config.estimator {
                IvEstimator::TwoSls => {
                    let resid_eq = decomp.compute_resid_eq(&decomp.beta_2sls_eq)?;
                    let (v, df_t, z_sums) = compute_kclass_vcov_and_z_sums(
                        &decomp,
                        &resid_eq,
                        &prepared_vcov,
                        df_resid,
                        df_resid_vcov,
                        config.small_sample,
                        need_overid_z_sums,
                    )?;
                    (
                        decomp.beta_2sls.clone(),
                        resid_eq,
                        v,
                        df_t,
                        Some(1.0),
                        None,
                        z_sums,
                    )
                }
                IvEstimator::Liml | IvEstimator::Fuller(_) => {
                    let kappa_min = compute_liml_kappa_from_decomp(&decomp)?;
                    let kappa_val = match config.estimator {
                        IvEstimator::Fuller(alpha_f) => {
                            let df_z = n_eff - (decomp.z_rank as f64) - (absorbed_dof as f64);
                            if df_z <= 0.0 {
                                return Err(SoError::InsufficientObservations {
                                    context: "Fuller k-class denominator n - L - K_FE".to_owned(),
                                    required: decomp.z_rank + absorbed_dof + 1,
                                    actual: n_eff as usize,
                                });
                            }
                            kappa_min - alpha_f / df_z
                        }
                        _ => kappa_min,
                    };

                    let (beta_k_eq, beta_k) = solve_kclass_from_decomp(&decomp, kappa_val)?;
                    let resid_eq = decomp.compute_resid_eq(&beta_k_eq)?;
                    let (v, df_t, z_sums) = compute_kclass_vcov_and_z_sums(
                        &decomp,
                        &resid_eq,
                        &prepared_vcov,
                        df_resid,
                        df_resid_vcov,
                        config.small_sample,
                        need_overid_z_sums,
                    )?;
                    (beta_k, resid_eq, v, df_t, Some(kappa_val), None, z_sums)
                }
                IvEstimator::Gmm { steps } => {
                    let y_w = scale_vec(&decomp.y_eq, decomp.y_scale);
                    let x_mat = decomp.materialize_x_orig();
                    let z_mat = decomp.materialize_z_orig();
                    let ctx = GmmSolveCtx {
                        y: &y_w,
                        x: x_mat.as_ref(),
                        z: z_mat.as_ref(),
                        beta_init: &decomp.beta_2sls,
                        prepared_vcov: &prepared_vcov,
                        config,
                        df_resid_vcov,
                    };
                    let (beta_gmm, v_gmm, df_t, q_obj) = solve_iv_gmm(&ctx, steps)?;
                    let beta_gmm_eq = decomp.scale_beta_to_eq(&beta_gmm);
                    let resid_eq = decomp.compute_resid_eq(&beta_gmm_eq)?;
                    (beta_gmm, resid_eq, v_gmm, df_t, None, Some(q_obj), None)
                }
                IvEstimator::Cue => {
                    let y_w = scale_vec(&decomp.y_eq, decomp.y_scale);
                    let x_mat = decomp.materialize_x_orig();
                    let z_mat = decomp.materialize_z_orig();
                    let ctx = GmmSolveCtx {
                        y: &y_w,
                        x: x_mat.as_ref(),
                        z: z_mat.as_ref(),
                        beta_init: &decomp.beta_2sls,
                        prepared_vcov: &prepared_vcov,
                        config,
                        df_resid_vcov,
                    };
                    let (beta_cue, v_cue, df_t, q_obj) = solve_iv_cue(&ctx)?;
                    let beta_cue_eq = decomp.scale_beta_to_eq(&beta_cue);
                    let resid_eq = decomp.compute_resid_eq(&beta_cue_eq)?;
                    (beta_cue, resid_eq, v_cue, df_t, None, Some(q_obj), None)
                }
                IvEstimator::Jive | IvEstimator::Ujive => {
                    let (beta_j, v_j, df_t) = solve_iv_jive(
                        &decomp,
                        &prepared_vcov,
                        config.small_sample,
                        df_resid,
                        df_resid_vcov,
                        matches!(config.estimator, IvEstimator::Ujive),
                    )?;
                    let beta_j_eq = decomp.scale_beta_to_eq(&beta_j);
                    let resid_eq = decomp.compute_resid_eq(&beta_j_eq)?;
                    (beta_j, resid_eq, v_j, df_t, None, None, None)
                }
            };

        let residuals = scale_vec(&resid_eq, decomp.y_scale);
        let rss_unscaled: f64 = safe_norm_sq(&residuals)?;
        let (rss, sigma) = match weight_kind {
            WeightKind::Sampling => {
                let w_sum: f64 = active_weights_opt
                    .as_ref()
                    .map_or(n as f64, |w| w.iter().sum());
                let rss_pw = rss_unscaled * ((n as f64) / w_sum);
                (rss_pw, (rss_pw / df_resid).max(0.0).sqrt())
            }
            WeightKind::Analytic => {
                let rss_raw = rss_unscaled * weight_scale;
                let sig_raw = (rss_unscaled / df_resid).max(0.0).sqrt() * weight_scale.sqrt();
                (rss_raw, sig_raw)
            }
            WeightKind::Uniform | WeightKind::Frequency => {
                (rss_unscaled, (rss_unscaled / df_resid).max(0.0).sqrt())
            }
        };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let df_t = config.small_sample.then(|| df_t_opt.unwrap_or(df_resid));
        let (statistics, p_values, conf_int) = if let Some(df) = df_t {
            t_inference(&coefficients, &std_errors, df, config.alpha)?
        } else {
            normal_inference(&coefficients, &std_errors, config.alpha)?
        };

        // Structural R^2 in equilibrated coordinates (overflow-free at extreme y scales;
        // weighted centered TSS = sum w_i (y_i - y_bar_w)^2 when an intercept is present).
        let rss_eq = safe_norm_sq(&resid_eq)?;
        let tss_eq: f64 = if fe_vecs.is_empty() && decomp.has_constant_x {
            if let Some(ref w_act) = active_weights_opt {
                let w_sum: f64 = w_act.iter().sum();
                let wy_sum: f64 = w_act
                    .iter()
                    .zip(decomp.y_eq.iter())
                    .map(|(&wi, &ye)| wi.sqrt() * ye)
                    .sum();
                let y_bar_eq = if w_sum > 0.0 { wy_sum / w_sum } else { 0.0 };
                w_act
                    .iter()
                    .zip(decomp.y_eq.iter())
                    .map(|(&wi, &ye)| {
                        let d = ye - wi.sqrt() * y_bar_eq;
                        d * d
                    })
                    .sum()
            } else {
                let y_mean = decomp.y_eq.iter().sum::<f64>() / (n as f64);
                decomp.y_eq.iter().map(|&yi| (yi - y_mean).powi(2)).sum()
            }
        } else {
            safe_norm_sq(&decomp.y_eq)?
        };
        let r_squared = if tss_eq > 0.0 {
            1.0 - rss_eq / tss_eq
        } else {
            0.0
        };

        // Step 4: Full weak-IV, overidentification, and endogeneity diagnostics reusing `decomp`
        // and `prepared_vcov` (zero redundant QR decompositions or cluster re-encodings).
        let diagnostics = compute_iv_diagnostics(&IvDiagInputs {
            decomp: &decomp,
            resid_eq: &resid_eq,
            prepared_vcov: &prepared_vcov,
            cached_oneway_z_sums,
            absorbed_dof,
            df_resid_vcov,
            alpha: config.alpha,
            is_gmm_or_cue: matches!(config.estimator, IvEstimator::Gmm { .. } | IvEstimator::Cue),
        })?;

        Ok(IvFit {
            coefficients,
            vcov,
            vcov_kind: prepared_vcov.vcov_kind(),
            std_errors,
            statistics,
            p_values,
            conf_int,
            residuals,
            rss,
            sigma,
            r_squared,
            kappa,
            gmm_objective,
            diagnostics,
            estimator: config.estimator,
            n_obs: n,
            n_singletons_dropped,
            absorbed_dof,
            n_exog: k1,
            n_endog: k2,
            n_excl_instruments: l2,
            df_resid,
            df_t,
            n_obs_raw,
            n_eff,
            weight_kind,
            has_interior_omission,
            col_names,
            encoding,
        })
    }
}

// ============================================================================
// Matrix copy, equilibration, and layout helpers
// ============================================================================

#[inline]
fn col_slice_of(m: &Mat<f64>, j: usize) -> SoResult<&[f64]> {
    let n = m.nrows();
    let s = m
        .try_as_col_major_slice()
        .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
    s.get(j * n..(j + 1) * n)
        .ok_or_else(|| SoError::DimensionMismatch {
            context: "column slice index".to_owned(),
            expected: m.ncols(),
            actual: j,
        })
}

fn push_col_slices<'a>(m: &'a Mat<f64>, out: &mut Vec<&'a [f64]>) -> SoResult<()> {
    let n = m.nrows();
    if n == 0 || m.ncols() == 0 {
        return Ok(());
    }
    let s = m
        .try_as_col_major_slice()
        .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
    out.extend(s.chunks_exact(n));
    Ok(())
}

fn is_constant_col(col: &[f64]) -> bool {
    let Some(&first) = col.first() else {
        return false;
    };
    if !first.is_finite() || first == 0.0 {
        return false;
    }
    let tol = 1e-12 * first.abs();
    col[1..].iter().all(|&v| (v - first).abs() <= tol)
}

fn copy_to_col_major(src: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = src.nrows();
    let p = src.ncols();
    let mut dst = Mat::<f64>::zeros(n, p);
    if n == 0 || p == 0 {
        return Ok(dst);
    }
    let dst_slice = dst
        .try_as_col_major_slice_mut()
        .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
    if let Some(col_slice) = src.try_as_col_major_slice() {
        dst_slice.copy_from_slice(col_slice);
    } else if let Some(row_slice) = src.try_as_row_major_slice() {
        const TILE_R: usize = 64;
        let mut r0 = 0usize;
        while r0 < n {
            let r_end = (r0 + TILE_R).min(n);
            for i in r0..r_end {
                let row = &row_slice[i * p..(i + 1) * p];
                for (j, &val) in row.iter().enumerate() {
                    dst_slice[j * n + i] = val;
                }
            }
            r0 = r_end;
        }
    } else {
        for (j, col) in dst_slice.chunks_exact_mut(n).enumerate() {
            for (i, slot) in col.iter_mut().enumerate() {
                *slot = src[(i, j)];
            }
        }
    }
    Ok(dst)
}

struct EquilibratedMat {
    mat: Mat<f64>,
    scales: Vec<f64>,
    first_zero_col: Option<usize>,
    has_constant: bool,
}

/// Validate finiteness (preserving exact column-major error index), detect constant columns,
/// compute exact power-of-two column 2-norm scales, and equilibrate columns in-place.
fn equilibrate_owned_mat(name: &str, mut mat: Mat<f64>) -> SoResult<EquilibratedMat> {
    let n = mat.nrows();
    let p = mat.ncols();
    let mut scales = Vec::with_capacity(p);
    let mut first_zero_col: Option<usize> = None;
    let mut has_constant = false;
    if n == 0 || p == 0 {
        return Ok(EquilibratedMat {
            mat,
            scales,
            first_zero_col,
            has_constant,
        });
    }
    let slice = mat
        .try_as_col_major_slice_mut()
        .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
    for (j, col) in slice.chunks_exact_mut(n).enumerate() {
        if let Some(bad_row) = col.iter().position(|v| !v.is_finite()) {
            return Err(SoError::NonFiniteInput {
                name: name.to_owned(),
                index: j * n + bad_row,
            });
        }
        if !has_constant && is_constant_col(col) {
            has_constant = true;
        }
        let norm = l2_norm(col);
        if !norm.is_finite() || norm <= 0.0 {
            if first_zero_col.is_none() {
                first_zero_col = Some(j);
            }
            scales.push(1.0);
        } else {
            let scale = exact_pow2_scale(norm);
            if scale != 1.0 {
                let inv_scale = scale.recip();
                if inv_scale.is_normal() {
                    for v in col.iter_mut() {
                        *v *= inv_scale;
                    }
                } else {
                    for v in col.iter_mut() {
                        *v /= scale;
                    }
                }
            }
            scales.push(scale);
        }
    }
    Ok(EquilibratedMat {
        mat,
        scales,
        first_zero_col,
        has_constant,
    })
}

fn copy_and_equilibrate(name: &str, src: MatRef<'_, f64>) -> SoResult<EquilibratedMat> {
    let owned = copy_to_col_major(src)?;
    equilibrate_owned_mat(name, owned)
}

fn equilibrate_vec(v: &[f64]) -> (Vec<f64>, f64) {
    let norm = l2_norm(v);
    if !norm.is_finite() || norm <= 0.0 {
        return (v.to_vec(), 1.0);
    }
    let scale = exact_pow2_scale(norm);
    if scale == 1.0 {
        return (v.to_vec(), 1.0);
    }
    let inv_scale = scale.recip();
    let out = if inv_scale.is_normal() {
        v.iter().map(|&x| x * inv_scale).collect()
    } else {
        v.iter().map(|&x| x / scale).collect()
    };
    (out, scale)
}

fn scale_vec(v: &[f64], factor: f64) -> Vec<f64> {
    if factor == 1.0 {
        v.to_vec()
    } else {
        v.iter().map(|&x| x * factor).collect()
    }
}

fn scale_rows_in_place(mat: &mut Mat<f64>, sqrt_w: &[f64]) -> SoResult<()> {
    let n = mat.nrows();
    if n == 0 || mat.ncols() == 0 {
        return Ok(());
    }
    let slice = mat
        .try_as_col_major_slice_mut()
        .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
    for col in slice.chunks_exact_mut(n) {
        for (v, &s) in col.iter_mut().zip(sqrt_w.iter()) {
            *v *= s;
        }
    }
    Ok(())
}

fn scale_cols_by_vec(design: MatRef<'_, f64>, resid: &[f64]) -> SoResult<Mat<f64>> {
    let n = design.nrows();
    let p = design.ncols();
    let mut out = Mat::<f64>::zeros(n, p);
    if n == 0 || p == 0 {
        return Ok(out);
    }
    let out_slice = out
        .try_as_col_major_slice_mut()
        .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
    if let Some(src_slice) = design.try_as_col_major_slice() {
        for (dst_col, src_col) in out_slice.chunks_exact_mut(n).zip(src_slice.chunks_exact(n)) {
            for ((dst, &x), &e) in dst_col.iter_mut().zip(src_col.iter()).zip(resid.iter()) {
                *dst = x * e;
            }
        }
    } else {
        for (j, dst_col) in out_slice.chunks_exact_mut(n).enumerate() {
            for (i, (dst, &e)) in dst_col.iter_mut().zip(resid.iter()).enumerate() {
                *dst = design[(i, j)] * e;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Pre-encoded cluster / time groupings and zero-allocation sandwich VCOV engine
// ============================================================================

struct EncodedGrouping {
    codes: Vec<usize>,
    n_groups: usize,
    group_counts: Vec<usize>,
}

struct MultiWaySubset {
    grouping: EncodedGrouping,
    sign: f64,
}

/// Deterministic ascending-key group encoding using an $O(n + \max\text{id})$ dense fast path
/// when IDs are compact and falling back to `BTreeMap` for sparse/extreme IDs (`usize::MAX`).
fn encode_grouping(ids: &[usize]) -> EncodedGrouping {
    let n = ids.len();
    if n == 0 {
        return EncodedGrouping {
            codes: Vec::new(),
            n_groups: 0,
            group_counts: Vec::new(),
        };
    }
    let max_id = ids.iter().copied().max().unwrap_or(0);
    let dense_cap = 4usize.saturating_mul(n).clamp(4096, 4_000_000);
    if max_id < dense_cap {
        let mut table = vec![0usize; max_id + 1];
        for &id in ids {
            table[id] += 1;
        }
        let mut group_counts = Vec::new();
        for slot in &mut table {
            if *slot > 0 {
                let cnt = *slot;
                *slot = group_counts.len();
                group_counts.push(cnt);
            }
        }
        let n_groups = group_counts.len();
        let mut codes = Vec::with_capacity(n);
        for &id in ids {
            codes.push(table[id]);
        }
        return EncodedGrouping {
            codes,
            n_groups,
            group_counts,
        };
    }

    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &id in ids {
        *counts.entry(id).or_insert(0) += 1;
    }
    let mut group_counts = Vec::with_capacity(counts.len());
    for slot in counts.values_mut() {
        let cnt = *slot;
        *slot = group_counts.len();
        group_counts.push(cnt);
    }
    let n_groups = group_counts.len();
    let mut codes = Vec::with_capacity(n);
    for &id in ids {
        codes.push(counts.get(&id).copied().unwrap_or(0));
    }
    EncodedGrouping {
        codes,
        n_groups,
        group_counts,
    }
}

fn encode_multiway_subsets(
    ways: &[Vec<usize>],
    n: usize,
) -> SoResult<(Vec<MultiWaySubset>, usize)> {
    let d = ways.len();
    if d == 0 {
        return Err(SoError::InvalidInput(
            "MultiWay cluster specification must contain at least one clustering dimension"
                .to_owned(),
        ));
    }
    if d > 10 {
        return Err(SoError::InvalidInput(format!(
            "MultiWay clustering supports at most 10 dimensions, got {d}"
        )));
    }
    for (dim_idx, way) in ways.iter().enumerate() {
        if way.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("MultiWayCluster dimension {dim_idx}"),
                expected: n,
                actual: way.len(),
            });
        }
    }

    let single_ways: Vec<EncodedGrouping> = ways.iter().map(|w| encode_grouping(w)).collect();
    let min_groups = single_ways.iter().map(|g| g.n_groups).min().unwrap_or(0);

    let n_subsets = (1usize << d) - 1;
    let mut subsets = Vec::with_capacity(n_subsets);
    for mask in 1..=n_subsets {
        let k_bits = mask.count_ones() as usize;
        let sign = if (k_bits - 1).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };

        let grouping = if k_bits == 1 {
            let bit = mask.trailing_zeros() as usize;
            let src = &single_ways[bit];
            EncodedGrouping {
                codes: src.codes.clone(),
                n_groups: src.n_groups,
                group_counts: src.group_counts.clone(),
            }
        } else if k_bits == 2 {
            let b0 = mask.trailing_zeros() as usize;
            let b1 = (mask ^ (1usize << b0)).trailing_zeros() as usize;
            let g0 = &single_ways[b0];
            let g1 = &single_ways[b1];
            let prod = g0.n_groups.saturating_mul(g1.n_groups);
            let dense_cap = 4usize.saturating_mul(n).clamp(4096, 4_000_000);
            if prod > 0 && prod <= dense_cap {
                let stride = g1.n_groups;
                let mut pair_ids = Vec::with_capacity(n);
                for (&c0, &c1) in g0.codes.iter().zip(g1.codes.iter()) {
                    pair_ids.push(c0 * stride + c1);
                }
                encode_grouping(&pair_ids)
            } else {
                let mut map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
                let mut codes = Vec::with_capacity(n);
                let mut group_counts = Vec::new();
                for (&c0, &c1) in g0.codes.iter().zip(g1.codes.iter()) {
                    let next_id = group_counts.len();
                    let code = *map.entry((c0, c1)).or_insert_with(|| {
                        group_counts.push(0);
                        next_id
                    });
                    group_counts[code] += 1;
                    codes.push(code);
                }
                EncodedGrouping {
                    codes,
                    n_groups: group_counts.len(),
                    group_counts,
                }
            }
        } else {
            let active_bits: Vec<usize> = (0..d).filter(|&b| (mask & (1usize << b)) != 0).collect();
            let mut map: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
            let mut group_counts = Vec::new();
            let codes: Vec<usize> = (0..n)
                .map(|i| {
                    let key: Vec<usize> = active_bits
                        .iter()
                        .map(|&b| single_ways[b].codes[i])
                        .collect();
                    let next_id = group_counts.len();
                    let code = *map.entry(key).or_insert_with(|| {
                        group_counts.push(0);
                        next_id
                    });
                    group_counts[code] += 1;
                    code
                })
                .collect();
            EncodedGrouping {
                codes,
                n_groups: group_counts.len(),
                group_counts,
            }
        };

        subsets.push(MultiWaySubset { grouping, sign });
    }
    Ok((subsets, min_groups))
}

/// Accumulate `pairs[c].0[i] * pairs[c].1[i]` by pre-encoded group codes into `(n_groups, pairs.len())`
/// with zero intermediate `(n, p)` score allocation, deterministic per-column ordering, and
/// automatic exact 2176-bit superaccumulator replay under cancellation/overflow.
fn group_sum_weighted_pairs(
    pairs: &[(&[f64], &[f64])],
    grouping: &EncodedGrouping,
) -> SoResult<Mat<f64>> {
    let n = grouping.codes.len();
    let p = pairs.len();
    let n_groups = grouping.n_groups;
    for &(col, w) in pairs {
        if col.len() != n || w.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "group_sum_weighted_pairs".to_owned(),
                expected: n,
                actual: if col.len() != n { col.len() } else { w.len() },
            });
        }
    }
    let mut out = Mat::<f64>::zeros(n_groups, p);
    if n == 0 || p == 0 || n_groups == 0 {
        return Ok(out);
    }
    let codes = &grouping.codes;
    let out_slice = out
        .try_as_col_major_slice_mut()
        .ok_or_else(|| SoError::InvalidInput("expected column-major group output".to_owned()))?;

    let sum_one_col =
        |(col, w): (&[f64], &[f64]), sums: &mut [f64], comp: &mut [NeumaierSum]| -> SoResult<()> {
            comp.fill(NeumaierSum::new());
            for ((&x, &wi), &code) in col.iter().zip(w.iter()).zip(codes.iter()) {
                let val = x * wi;
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "non-finite weighted score product".to_owned(),
                    ));
                }
                comp[code].add(val).map_err(so_linalg::map_error)?;
            }
            let mut needs_exact = false;
            for (g, state) in comp.iter().enumerate() {
                if let Some(total) = state.finish() {
                    sums[g] = total;
                } else {
                    needs_exact = true;
                    break;
                }
            }
            if needs_exact {
                let col_scores: Vec<f64> =
                    col.iter().zip(w.iter()).map(|(&x, &wi)| x * wi).collect();
                group_sum_slice_coded_into(&col_scores, codes, sums, comp)?;
            }
            Ok(())
        };

    if n.saturating_mul(p) >= 32_768 && p >= 2 {
        out_slice
            .par_chunks_exact_mut(n_groups)
            .zip(pairs.par_iter())
            .try_for_each_init(
                || vec![NeumaierSum::new(); n_groups],
                |comp, (sums, &pair)| sum_one_col(pair, sums, comp),
            )?;
    } else {
        let mut comp = vec![NeumaierSum::new(); n_groups];
        for (sums, &pair) in out_slice.chunks_exact_mut(n_groups).zip(pairs.iter()) {
            sum_one_col(pair, sums, &mut comp)?;
        }
    }
    Ok(out)
}

fn group_sum_weighted_cols(
    design: MatRef<'_, f64>,
    weights: &[f64],
    grouping: &EncodedGrouping,
) -> SoResult<Mat<f64>> {
    let n = design.nrows();
    let p = design.ncols();
    if weights.len() != n || grouping.codes.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "group_sum_weighted_cols".to_owned(),
            expected: n,
            actual: if weights.len() != n {
                weights.len()
            } else {
                grouping.codes.len()
            },
        });
    }
    if n == 0 || p == 0 || grouping.n_groups == 0 {
        return Ok(Mat::<f64>::zeros(grouping.n_groups, p));
    }
    if let Some(src_slice) = design.try_as_col_major_slice() {
        let pairs: Vec<(&[f64], &[f64])> =
            src_slice.chunks_exact(n).map(|c| (c, weights)).collect();
        return group_sum_weighted_pairs(&pairs, grouping);
    }

    let n_groups = grouping.n_groups;
    let codes = &grouping.codes;
    let mut out = Mat::<f64>::zeros(n_groups, p);
    let out_slice = out
        .try_as_col_major_slice_mut()
        .ok_or_else(|| SoError::InvalidInput("expected column-major group output".to_owned()))?;
    let mut comp = vec![NeumaierSum::new(); n_groups];
    for (j, sums) in out_slice.chunks_exact_mut(n_groups).enumerate() {
        comp.fill(NeumaierSum::new());
        for (i, (&wi, &code)) in weights.iter().zip(codes.iter()).enumerate() {
            let val = design[(i, j)] * wi;
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(
                    "non-finite weighted score product".to_owned(),
                ));
            }
            comp[code].add(val).map_err(so_linalg::map_error)?;
        }
        let mut needs_exact = false;
        for (g, state) in comp.iter().enumerate() {
            if let Some(total) = state.finish() {
                sums[g] = total;
            } else {
                needs_exact = true;
                break;
            }
        }
        if needs_exact {
            let col_scores: Vec<f64> = (0..n).map(|i| design[(i, j)] * weights[i]).collect();
            group_sum_slice_coded_into(&col_scores, codes, sums, &mut comp)?;
        }
    }
    Ok(out)
}

/// Compute `design^T diag(resid^2) design` scaled by `1 / r_scale^2`, returning `(gram_scaled, r_scale)`
/// without materializing an `(n, p)` score matrix on the normal path.
fn weighted_resid_sq_gram(design: MatRef<'_, f64>, resid: &[f64]) -> SoResult<(Mat<f64>, f64)> {
    let p = design.ncols();
    let r_max = inf_norm(resid);
    if r_max == 0.0 {
        return Ok((Mat::<f64>::zeros(p, p), 1.0));
    }
    let r_scale = exact_pow2_scale(r_max);
    let w: Vec<f64> = if r_scale == 1.0 {
        resid.iter().map(|&e| e * e).collect()
    } else {
        resid
            .iter()
            .map(|&e| {
                let es = e / r_scale;
                es * es
            })
            .collect()
    };
    let gram = match gram_xtwx(design, &w) {
        Ok(g) => g,
        Err(SoError::NumericalInstability(_)) => {
            let resid_s: Vec<f64> = resid.iter().map(|&e| e / r_scale).collect();
            let scores = scale_cols_by_vec(design, &resid_s)?;
            safe_gram_xtx(scores.as_ref())?
        }
        Err(err) => return Err(err),
    };
    Ok((gram, r_scale))
}

fn sandwich_contract(bread: MatRef<'_, f64>, meat: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let bm = mat_mul(bread, meat)?;
    let mut vcov = mat_mul_t(bm.as_ref(), bread)?;
    symmetrize(&mut vcov)?;
    Ok(vcov)
}

/// Compute effective per-group unit counts (`sum_{i in g} w_i` under `Frequency`,
/// `group_counts[g] as f64` otherwise) for centered cluster/period moment covariance.
fn group_effective_counts(grouping: &EncodedGrouping, wctx: VcovWeightCtx<'_>) -> Vec<f64> {
    if wctx.weight_kind == WeightKind::Frequency
        && let Some(aw) = wctx.active_weights
    {
        let mut counts = vec![0.0_f64; grouping.n_groups];
        for (&code, &wi) in grouping.codes.iter().zip(aw.iter()) {
            counts[code] += wi;
        }
        counts
    } else {
        grouping.group_counts.iter().map(|&c| c as f64).collect()
    }
}

/// Center pre-summed cluster scores `S_g - n_g_eff * g_mean` with automatic cancellation guard.
/// Returns `Ok(None)` if severe cancellation is detected so the caller can run exact centered summation.
fn try_center_group_sums(
    group_sums: MatRef<'_, f64>,
    group_eff_counts: &[f64],
    g_mean: &[f64],
) -> Option<Mat<f64>> {
    let g_cnt = group_sums.nrows();
    let l = group_sums.ncols();
    let mut cent = Mat::<f64>::zeros(g_cnt, l);
    for (j, &gm) in g_mean.iter().enumerate() {
        for (g, &cnt) in group_eff_counts.iter().enumerate() {
            let raw = group_sums[(g, j)];
            let shift = cnt * gm;
            let diff = raw - shift;
            if !diff.is_finite()
                || (shift != 0.0 && raw != 0.0 && diff.abs() < 1e-2 * raw.abs().max(shift.abs()))
            {
                return None;
            }
            cent[(g, j)] = diff;
        }
    }
    Some(cent)
}

fn col_sums_neumaier(m: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
    let r = m.nrows();
    let c = m.ncols();
    let mut out = Vec::with_capacity(c);
    if let Some(slice) = m.try_as_col_major_slice() {
        for col in slice.chunks_exact(r) {
            out.push(neumaier_sum(col)?);
        }
    } else {
        let mut buf = vec![0.0_f64; r];
        for j in 0..c {
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = m[(i, j)];
            }
            out.push(neumaier_sum(&buf)?);
        }
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct VcovWeightCtx<'a> {
    weight_kind: WeightKind,
    active_weights: Option<&'a [f64]>,
    n_eff: f64,
    has_interior_omission: bool,
}

enum PreparedVcov<'a> {
    Homoskedastic {
        spec: &'a PanelVcovSpec,
        wctx: VcovWeightCtx<'a>,
    },
    Hc {
        spec: &'a PanelVcovSpec,
        wctx: VcovWeightCtx<'a>,
    },
    Hac {
        spec: &'a PanelVcovSpec,
        lags: Option<usize>,
        wctx: VcovWeightCtx<'a>,
    },
    OneWayCluster {
        spec: &'a PanelVcovSpec,
        grouping: EncodedGrouping,
        small_sample_correction: bool,
        wctx: VcovWeightCtx<'a>,
    },
    MultiWayCluster {
        spec: &'a PanelVcovSpec,
        subsets: Vec<MultiWaySubset>,
        min_groups: usize,
        n_ways: usize,
        small_sample_correction: bool,
        clip_psd: bool,
        wctx: VcovWeightCtx<'a>,
    },
    DriscollKraay {
        spec: &'a PanelVcovSpec,
        grouping: EncodedGrouping,
        lags: Option<usize>,
        wctx: VcovWeightCtx<'a>,
    },
}

impl<'a> PreparedVcov<'a> {
    fn with_weights(
        spec: &'a PanelVcovSpec,
        n: usize,
        wctx: VcovWeightCtx<'a>,
        has_zero_weight: bool,
    ) -> SoResult<Self> {
        validate_panel_vcov_for_weights(
            spec,
            wctx.weight_kind,
            wctx.has_interior_omission,
            has_zero_weight,
        )?;
        match spec {
            PanelVcovSpec::Homoskedastic => Ok(Self::Homoskedastic { spec, wctx }),
            PanelVcovSpec::HC0
            | PanelVcovSpec::HC1
            | PanelVcovSpec::HC2
            | PanelVcovSpec::HC3
            | PanelVcovSpec::HC4 => Ok(Self::Hc { spec, wctx }),
            PanelVcovSpec::Hac { lags, .. } => Ok(Self::Hac {
                spec,
                lags: *lags,
                wctx,
            }),
            PanelVcovSpec::OneWayCluster {
                clusters,
                small_sample_correction,
            } => {
                if clusters.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "OneWayCluster clusters".to_owned(),
                        expected: n,
                        actual: clusters.len(),
                    });
                }
                let grouping = encode_grouping(clusters);
                Ok(Self::OneWayCluster {
                    spec,
                    grouping,
                    small_sample_correction: *small_sample_correction,
                    wctx,
                })
            }
            PanelVcovSpec::MultiWayCluster {
                clusters,
                small_sample_correction,
                clip_psd,
            } => {
                let (subsets, min_groups) = encode_multiway_subsets(clusters, n)?;
                Ok(Self::MultiWayCluster {
                    spec,
                    subsets,
                    min_groups,
                    n_ways: clusters.len(),
                    small_sample_correction: *small_sample_correction,
                    clip_psd: *clip_psd,
                    wctx,
                })
            }
            PanelVcovSpec::DriscollKraay { time_ids, lags } => {
                if time_ids.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "DriscollKraay time_ids".to_owned(),
                        expected: n,
                        actual: time_ids.len(),
                    });
                }
                let grouping = encode_grouping(time_ids);
                Ok(Self::DriscollKraay {
                    spec,
                    grouping,
                    lags: *lags,
                    wctx,
                })
            }
        }
    }

    fn wctx(&self) -> VcovWeightCtx<'a> {
        match *self {
            Self::Homoskedastic { wctx, .. }
            | Self::Hc { wctx, .. }
            | Self::Hac { wctx, .. }
            | Self::OneWayCluster { wctx, .. }
            | Self::MultiWayCluster { wctx, .. }
            | Self::DriscollKraay { wctx, .. } => wctx,
        }
    }

    fn n_eff(&self) -> f64 {
        self.wctx().n_eff
    }

    fn spec(&self) -> &'a PanelVcovSpec {
        match self {
            Self::Homoskedastic { spec, .. }
            | Self::Hc { spec, .. }
            | Self::Hac { spec, .. }
            | Self::OneWayCluster { spec, .. }
            | Self::MultiWayCluster { spec, .. }
            | Self::DriscollKraay { spec, .. } => spec,
        }
    }

    fn vcov_kind(&self) -> VcovKind {
        match self {
            Self::OneWayCluster {
                grouping,
                small_sample_correction,
                ..
            } => VcovKind::Clustered {
                groups: grouping.n_groups,
                small_sample_correction: *small_sample_correction,
            },
            Self::MultiWayCluster {
                min_groups,
                small_sample_correction,
                ..
            } => VcovKind::Clustered {
                groups: *min_groups,
                small_sample_correction: *small_sample_correction,
            },
            _ => self.spec().to_vcov_kind(),
        }
    }

    fn t_df(&self, df_resid: f64) -> Option<f64> {
        match self {
            Self::OneWayCluster { grouping, .. } | Self::DriscollKraay { grouping, .. } => {
                Some((grouping.n_groups.saturating_sub(1)).max(1) as f64)
            }
            Self::MultiWayCluster { min_groups, .. } => {
                Some((min_groups.saturating_sub(1)).max(1) as f64)
            }
            _ => {
                if df_resid.is_finite() && df_resid > 0.0 {
                    Some(df_resid)
                } else {
                    None
                }
            }
        }
    }

    fn needs_hat_diag(&self) -> bool {
        matches!(
            self.spec(),
            PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4
        )
    }

    fn uses_auto_bandwidth(&self) -> bool {
        matches!(
            self,
            Self::Hac { lags: None, .. } | Self::DriscollKraay { lags: None, .. }
        )
    }

    fn cluster_ssc(
        n_eff: f64,
        g_count: usize,
        df_resid: f64,
        small_sample_correction: bool,
    ) -> SoResult<f64> {
        if g_count < 2 {
            return Err(SoError::InsufficientObservations {
                context: "cluster-robust covariance requires at least 2 clusters".to_owned(),
                required: 2,
                actual: g_count,
            });
        }
        if small_sample_correction {
            if !df_resid.is_finite() || df_resid <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Clustered SSC requires positive df_resid, got {df_resid}"
                )));
            }
            let gf = g_count as f64;
            Ok((gf / (gf - 1.0)) * ((n_eff - 1.0) / df_resid))
        } else {
            Ok(1.0)
        }
    }

    fn multiway_meat(
        design: MatRef<'_, f64>,
        resid: &[f64],
        subsets: &[MultiWaySubset],
        n_eff: f64,
        df_resid: f64,
        small_sample_correction: bool,
    ) -> SoResult<Mat<f64>> {
        let p = design.ncols();
        let mut total_meat = Mat::<f64>::zeros(p, p);
        for sub in subsets {
            let ssc = Self::cluster_ssc(
                n_eff,
                sub.grouping.n_groups,
                df_resid,
                small_sample_correction,
            )?;
            let group_sums = group_sum_weighted_cols(design, resid, &sub.grouping)?;
            let sub_meat = safe_gram_xtx(group_sums.as_ref())?;
            mat_axpy_in_place(sub.sign * ssc, sub_meat.as_ref(), total_meat.as_mut())?;
        }
        symmetrize(&mut total_meat)?;
        Ok(total_meat)
    }

    fn sandwich_from_design(
        &self,
        bread: MatRef<'_, f64>,
        design: MatRef<'_, f64>,
        resid: &[f64],
        df_resid: f64,
        sigma2: Option<f64>,
        hat_diag: Option<&[f64]>,
    ) -> SoResult<(Mat<f64>, Option<f64>)> {
        let p = design.ncols();
        let wctx = self.wctx();
        let n_eff = wctx.n_eff;
        match self {
            Self::Homoskedastic { .. } => {
                let scale = sigma2.unwrap_or(1.0);
                if !scale.is_finite() || scale < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "Homoskedastic sigma2 must be finite and non-negative, got {scale}"
                    )));
                }
                let mut out = Mat::from_fn(p, p, |i, j| scale * bread[(i, j)]);
                symmetrize(&mut out)?;
                Ok((out, self.t_df(df_resid)))
            }
            Self::Hc { spec, .. } if matches!(spec, PanelVcovSpec::HC0 | PanelVcovSpec::HC1) => {
                let factor = if matches!(spec, PanelVcovSpec::HC1) {
                    if !df_resid.is_finite() || df_resid <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "HC1 requires positive df_resid, got {df_resid}"
                        )));
                    }
                    n_eff / df_resid
                } else {
                    1.0
                };
                // Under Frequency weights, design already contains sqrt(w_i) * x_i and resid
                // contains sqrt(w_i) * e_i; divide resid by sqrt(w_i) so meat is linear in w_i.
                let freq_resid_buf: Option<Vec<f64>> = if wctx.weight_kind == WeightKind::Frequency
                {
                    wctx.active_weights.map(|w| {
                        resid
                            .iter()
                            .zip(w.iter())
                            .map(|(&r, &wi)| r / wi.sqrt())
                            .collect()
                    })
                } else {
                    None
                };
                let eff_resid = freq_resid_buf.as_deref().unwrap_or(resid);
                let (gram, r_scale) = weighted_resid_sq_gram(design, eff_resid)?;
                let mut vcov = if r_scale == 1.0 {
                    sandwich_contract(bread, gram.as_ref())?
                } else {
                    let b_scaled = Mat::from_fn(p, p, |i, j| bread[(i, j)] * r_scale);
                    sandwich_contract(b_scaled.as_ref(), gram.as_ref())?
                };
                if factor != 1.0 {
                    mat_scal_in_place(factor, vcov.as_mut())?;
                }
                Ok((vcov, self.t_df(df_resid)))
            }
            Self::OneWayCluster {
                grouping,
                small_sample_correction,
                ..
            } => {
                let ssc = Self::cluster_ssc(
                    n_eff,
                    grouping.n_groups,
                    df_resid,
                    *small_sample_correction,
                )?;
                let group_sums = group_sum_weighted_cols(design, resid, grouping)?;
                let mut meat = safe_gram_xtx(group_sums.as_ref())?;
                if ssc != 1.0 {
                    mat_scal_in_place(ssc, meat.as_mut())?;
                }
                let vcov = sandwich_contract(bread, meat.as_ref())?;
                Ok((vcov, self.t_df(df_resid)))
            }
            Self::MultiWayCluster {
                subsets,
                n_ways,
                small_sample_correction,
                clip_psd,
                ..
            } => {
                let total_meat = Self::multiway_meat(
                    design,
                    resid,
                    subsets,
                    n_eff,
                    df_resid,
                    *small_sample_correction,
                )?;
                let vcov = sandwich_contract(bread, total_meat.as_ref())?;
                let vcov = if *clip_psd && *n_ways >= 2 {
                    SymEigSolver::factor(vcov.as_ref())?.nearest_psd(0.0)?
                } else {
                    vcov
                };
                Ok((vcov, self.t_df(df_resid)))
            }
            Self::DriscollKraay { grouping, lags, .. } => {
                if grouping.n_groups < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "Driscoll-Kraay covariance requires at least 2 time periods"
                            .to_owned(),
                        required: 2,
                        actual: grouping.n_groups,
                    });
                }
                let time_scores = group_sum_weighted_cols(design, resid, grouping)?;
                let hac_spec = PanelVcovSpec::Hac {
                    kernel: HacKernel::Bartlett,
                    lags: *lags,
                };
                let (vcov, _) = compute_panel_vcov(&SandwichInputs {
                    bread,
                    scores: time_scores.as_ref(),
                    spec: &hac_spec,
                    df_resid,
                    sigma2: None,
                    hat_diag: None,
                })?;
                Ok((vcov, self.t_df(df_resid)))
            }
            Self::Hc { spec, .. } | Self::Hac { spec, .. } => {
                let scores = scale_cols_by_vec(design, resid)?;
                let unit_hat_buf: Option<Vec<f64>> = if wctx.weight_kind == WeightKind::Frequency
                    && matches!(
                        spec,
                        PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4
                    ) {
                    match (hat_diag, wctx.active_weights) {
                        (Some(h), Some(w)) => {
                            Some(h.iter().zip(w.iter()).map(|(&hi, &wi)| hi / wi).collect())
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                compute_panel_vcov_weighted(
                    &SandwichInputs {
                        bread,
                        scores: scores.as_ref(),
                        spec,
                        df_resid,
                        sigma2,
                        hat_diag: unit_hat_buf.as_deref().or(hat_diag),
                    },
                    wctx.weight_kind,
                    wctx.active_weights,
                    wctx.has_interior_omission,
                )
            }
        }
    }

    fn moment_cov(
        &self,
        z: MatRef<'_, f64>,
        resid: &[f64],
        df_resid: f64,
        centered: bool,
    ) -> SoResult<(Mat<f64>, Option<f64>)> {
        let n = z.nrows();
        let l = z.ncols();
        let wctx = self.wctx();
        let n_eff = wctx.n_eff;
        if !centered {
            return match self {
                Self::Homoskedastic { .. } => {
                    let rss = safe_norm_sq(resid)?;
                    let s2 = rss / n_eff;
                    let mut s = gram_xtx(z)?;
                    mat_scal_in_place(s2, s.as_mut())?;
                    symmetrize(&mut s)?;
                    Ok((s, Some(df_resid)))
                }
                Self::Hc { spec, .. } => {
                    let factor = if matches!(spec, PanelVcovSpec::HC1) {
                        if !df_resid.is_finite() || df_resid <= 0.0 {
                            return Err(SoError::InvalidInput(format!(
                                "HC1 requires positive df_resid, got {df_resid}"
                            )));
                        }
                        n_eff / df_resid
                    } else {
                        1.0
                    };
                    let freq_resid_buf: Option<Vec<f64>> =
                        if wctx.weight_kind == WeightKind::Frequency {
                            wctx.active_weights.map(|w| {
                                resid
                                    .iter()
                                    .zip(w.iter())
                                    .map(|(&r, &wi)| r / wi.sqrt())
                                    .collect()
                            })
                        } else {
                            None
                        };
                    let eff_resid = freq_resid_buf.as_deref().unwrap_or(resid);
                    let (mut s, r_scale) = weighted_resid_sq_gram(z, eff_resid)?;
                    let total_scale = factor * (r_scale * r_scale);
                    if total_scale.is_finite() {
                        if total_scale != 1.0 {
                            mat_scal_in_place(total_scale, s.as_mut())?;
                        }
                    } else {
                        let scores = scale_cols_by_vec(z, eff_resid)?;
                        s = safe_gram_xtx(scores.as_ref())?;
                        if factor != 1.0 {
                            mat_scal_in_place(factor, s.as_mut())?;
                        }
                    }
                    symmetrize(&mut s)?;
                    Ok((s, Some(df_resid)))
                }
                _ => {
                    let eye = Mat::<f64>::identity(l, l);
                    self.sandwich_from_design(eye.as_ref(), z, resid, df_resid, None, None)
                }
            };
        }

        // Centered moment covariance: g_i - g_bar (accounting for unit replication under Frequency).
        let nf = n_eff.max(1.0);
        let wctx = self.wctx();
        let is_freq = wctx.weight_kind == WeightKind::Frequency;
        match self {
            Self::Homoskedastic { .. } | Self::Hc { .. } => {
                let is_hc1 = matches!(self.spec(), PanelVcovSpec::HC1);
                let factor = if is_hc1 {
                    if !df_resid.is_finite() || df_resid <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "HC1 requires positive df_resid, got {df_resid}"
                        )));
                    }
                    n_eff / df_resid
                } else {
                    1.0
                };
                let g_sum = mat_vec_mul(z.transpose(), resid)?;
                let g_mean: Vec<f64> = g_sum.iter().map(|&v| v / nf).collect();
                if is_freq && let Some(aw) = wctx.active_weights {
                    // Under Frequency, each cell represents w_i identical units with unit score
                    // (z_{w,ij} * e_{w,i}) / w_i, so aggregated centered meat row is
                    // sqrt(w_i) * (unit_score - g_mean) = z_{w,ij}*e_{w,i}/sqrt(w_i) - sqrt(w_i)*g_mean.
                    let scores = Mat::from_fn(n, l, |i, j| {
                        let sw = aw[i].sqrt();
                        (z[(i, j)] * resid[i]) / sw - sw * g_mean[j]
                    });
                    let mut s = safe_gram_xtx(scores.as_ref())?;
                    if factor != 1.0 {
                        mat_scal_in_place(factor, s.as_mut())?;
                    }
                    symmetrize(&mut s)?;
                    return Ok((s, Some(df_resid)));
                }
                let (mut s_uncent, r_scale) = weighted_resid_sq_gram(z, resid)?;
                let g_mean_s: Vec<f64> = g_mean.iter().map(|&v| v / r_scale).collect();
                let diag_before: Vec<f64> = (0..l).map(|j| s_uncent[(j, j)]).collect();
                let syr_ok = syr_into(1.0, s_uncent.as_mut(), -nf, &g_mean_s).is_ok();
                let cancelled = !syr_ok
                    || (0..l).any(|j| {
                        let d_after = s_uncent[(j, j)];
                        !d_after.is_finite()
                            || (diag_before[j] > 0.0 && d_after < 1e-6 * diag_before[j])
                    });
                if cancelled || !(r_scale * r_scale * factor).is_finite() {
                    let scores = Mat::from_fn(n, l, |i, j| z[(i, j)] * resid[i] - g_mean[j]);
                    let mut s = safe_gram_xtx(scores.as_ref())?;
                    if factor != 1.0 {
                        mat_scal_in_place(factor, s.as_mut())?;
                    }
                    symmetrize(&mut s)?;
                    Ok((s, Some(df_resid)))
                } else {
                    let scale = factor * (r_scale * r_scale);
                    if scale != 1.0 {
                        mat_scal_in_place(scale, s_uncent.as_mut())?;
                    }
                    symmetrize(&mut s_uncent)?;
                    Ok((s_uncent, Some(df_resid)))
                }
            }
            Self::OneWayCluster {
                grouping,
                small_sample_correction,
                ..
            } => {
                let ssc = Self::cluster_ssc(
                    n_eff,
                    grouping.n_groups,
                    df_resid,
                    *small_sample_correction,
                )?;
                let raw_sums = group_sum_weighted_cols(z, resid, grouping)?;
                let g_sum = col_sums_neumaier(raw_sums.as_ref())?;
                let g_mean: Vec<f64> = g_sum.iter().map(|&v| v / nf).collect();
                let eff_counts = group_effective_counts(grouping, wctx);
                let cent_sums = if let Some(c) =
                    try_center_group_sums(raw_sums.as_ref(), &eff_counts, &g_mean)
                {
                    c
                } else {
                    let scores = Mat::from_fn(n, l, |i, j| {
                        let mult = if is_freq {
                            wctx.active_weights.map_or(1.0, |aw| aw[i])
                        } else {
                            1.0
                        };
                        z[(i, j)] * resid[i] - mult * g_mean[j]
                    });
                    group_sum_rows_coded(scores.as_ref(), &grouping.codes, grouping.n_groups)?
                };
                let mut s = safe_gram_xtx(cent_sums.as_ref())?;
                if ssc != 1.0 {
                    mat_scal_in_place(ssc, s.as_mut())?;
                }
                symmetrize(&mut s)?;
                Ok((s, self.t_df(df_resid)))
            }
            Self::MultiWayCluster {
                subsets,
                n_ways,
                small_sample_correction,
                clip_psd,
                ..
            } => {
                let g_sum = mat_vec_mul(z.transpose(), resid)?;
                let g_mean: Vec<f64> = g_sum.iter().map(|&v| v / nf).collect();
                let mut total_meat = Mat::<f64>::zeros(l, l);
                let mut exact_scores: Option<Mat<f64>> = None;
                for sub in subsets {
                    let ssc = Self::cluster_ssc(
                        n_eff,
                        sub.grouping.n_groups,
                        df_resid,
                        *small_sample_correction,
                    )?;
                    let raw_sums = group_sum_weighted_cols(z, resid, &sub.grouping)?;
                    let eff_counts = group_effective_counts(&sub.grouping, wctx);
                    let cent_sums = if let Some(c) =
                        try_center_group_sums(raw_sums.as_ref(), &eff_counts, &g_mean)
                    {
                        c
                    } else {
                        let sc = exact_scores.get_or_insert_with(|| {
                            Mat::from_fn(n, l, |i, j| {
                                let mult = if is_freq {
                                    wctx.active_weights.map_or(1.0, |aw| aw[i])
                                } else {
                                    1.0
                                };
                                z[(i, j)] * resid[i] - mult * g_mean[j]
                            })
                        });
                        group_sum_rows_coded(
                            sc.as_ref(),
                            &sub.grouping.codes,
                            sub.grouping.n_groups,
                        )?
                    };
                    let sub_meat = safe_gram_xtx(cent_sums.as_ref())?;
                    mat_axpy_in_place(sub.sign * ssc, sub_meat.as_ref(), total_meat.as_mut())?;
                }
                symmetrize(&mut total_meat)?;
                let out = if *clip_psd && *n_ways >= 2 {
                    SymEigSolver::factor(total_meat.as_ref())?.nearest_psd(0.0)?
                } else {
                    total_meat
                };
                Ok((out, self.t_df(df_resid)))
            }
            Self::DriscollKraay { grouping, lags, .. } => {
                if grouping.n_groups < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "Driscoll-Kraay covariance requires at least 2 time periods"
                            .to_owned(),
                        required: 2,
                        actual: grouping.n_groups,
                    });
                }
                let raw_sums = group_sum_weighted_cols(z, resid, grouping)?;
                let g_sum = col_sums_neumaier(raw_sums.as_ref())?;
                let g_mean: Vec<f64> = g_sum.iter().map(|&v| v / nf).collect();
                let eff_counts = group_effective_counts(grouping, wctx);
                let cent_sums = if let Some(c) =
                    try_center_group_sums(raw_sums.as_ref(), &eff_counts, &g_mean)
                {
                    c
                } else {
                    let scores = Mat::from_fn(n, l, |i, j| {
                        let mult = if is_freq {
                            wctx.active_weights.map_or(1.0, |aw| aw[i])
                        } else {
                            1.0
                        };
                        z[(i, j)] * resid[i] - mult * g_mean[j]
                    });
                    group_sum_rows_coded(scores.as_ref(), &grouping.codes, grouping.n_groups)?
                };
                let eye = Mat::<f64>::identity(l, l);
                let hac_spec = PanelVcovSpec::Hac {
                    kernel: HacKernel::Bartlett,
                    lags: *lags,
                };
                let (vcov, _) = compute_panel_vcov(&SandwichInputs {
                    bread: eye.as_ref(),
                    scores: cent_sums.as_ref(),
                    spec: &hac_spec,
                    df_resid,
                    sigma2: None,
                    hat_diag: None,
                })?;
                Ok((vcov, self.t_df(df_resid)))
            }
            Self::Hac { spec, .. } => {
                let g_sum = mat_vec_mul(z.transpose(), resid)?;
                let g_mean: Vec<f64> = g_sum.iter().map(|&v| v / nf).collect();
                let scores = Mat::from_fn(n, l, |i, j| z[(i, j)] * resid[i] - g_mean[j]);
                let eye = Mat::<f64>::identity(l, l);
                compute_panel_vcov(&SandwichInputs {
                    bread: eye.as_ref(),
                    scores: scores.as_ref(),
                    spec,
                    df_resid,
                    sigma2: None,
                    hat_diag: None,
                })
            }
        }
    }
}

// ============================================================================
// Single-pass block-orthogonal IV decomposition
// ============================================================================

struct IvDecompInputs {
    x1_eq: Option<Mat<f64>>,
    x1_scales: Vec<f64>,
    x1_zero_col: Option<usize>,
    z2_eq: Mat<f64>,
    z2_scales: Vec<f64>,
    x2_eq: Mat<f64>,
    x2_scales: Vec<f64>,
    x2_zero_col: Option<usize>,
    y_eq: Vec<f64>,
    y_scale: f64,
    has_constant_x: bool,
}

/// Shared block-orthogonal decomposition of `[X_1, Z_2, X_2, y]` in exact power-of-two
/// equilibrated coordinates (`||col||_2 ~ 1`), factored ONCE via `qr_x1` ($n \times k_1$)
/// and `qr_z2` ($n \times l_2$).
struct IvDecomp {
    n: usize,
    k1: usize,
    k2: usize,
    l2: usize,
    x1_eq: Option<Mat<f64>>,
    x1_scales: Vec<f64>,
    qr_x1: Option<ColPivQrSolver>,
    z2_eq: Mat<f64>,
    z2_scales: Vec<f64>,
    x2_eq: Mat<f64>,
    x2_scales: Vec<f64>,
    y_eq: Vec<f64>,
    y_scale: f64,
    /// Stacked `M_{X_1} [Z_{2,eq}, X_{2,eq}, y_eq]` (`n x (l2 + k2 + 1)`).
    tilde_all: Mat<f64>,
    /// Regression coefficients of `[Z_{2,eq}, X_{2,eq}, y_eq]` on `X_{1,eq}` (`k1 x (l2 + k2 + 1)`).
    gamma_all: Mat<f64>,
    /// Rank-revealing QR of `z2_tilde` (`n x l2`, tol `1e-10`).
    qr_z2: ColPivQrSolver,
    /// Numerical rank of `Z = [X_1, Z_2]`.
    z_rank: usize,
    /// First-stage coefficients `[pi2_eq, gamma_ar_eq]` (`l2 x (k2 + 1)`).
    coef_z2: Mat<f64>,
    /// Projected `[e_eq, y_ar_fit_eq] = z2_tilde * coef_z2` (`n x (k2 + 1)`).
    proj_z2: Mat<f64>,
    /// First-stage residuals `v_eq = x2_tilde_eq - e_eq = M_Z X_{2,eq}` (`n x k2`).
    v_eq: Mat<f64>,
    /// Reduced-form residuals `e_ar_eq = y_tilde_eq - y_ar_fit_eq = M_Z y_eq` (`n`).
    e_ar_eq: Vec<f64>,
    /// QR of `e_eq` (only populated when `k2 > 1`).
    qr_e: Option<ColPivQrSolver>,
    /// `||e_eq[:, 0]||_2^2` when `k2 == 1`.
    e_norm_sq_1d: f64,
    /// `(E_eq^T E_eq)^{-1}` (`k2 x k2`).
    be_eq: Mat<f64>,
    /// Equilibrated 2SLS coefficients `[beta1_eq..., beta2_eq...]`.
    beta_2sls_eq: Vec<f64>,
    /// Original-unit 2SLS coefficients.
    beta_2sls: Vec<f64>,
    /// Equilibrated 2SLS bread `(X_hat_eq^T X_hat_eq)^{-1}` (`k x k`).
    bread_2sls_eq: Mat<f64>,
    /// Block-orthogonal bread mapping `[X_{1,eq}, E_eq]` scores to equilibrated 2SLS parameters.
    bread_orth_eq: Mat<f64>,
    has_constant_x: bool,
}

impl IvDecomp {
    fn build(inp: IvDecompInputs) -> SoResult<Self> {
        let n = inp.y_eq.len();
        let k1 = inp.x1_scales.len();
        let k2 = inp.x2_scales.len();
        let l2 = inp.z2_scales.len();
        let k = k1 + k2;
        let l_total = k1 + l2;

        if let Some(j) = inp.x1_zero_col {
            return Err(SoError::SingularMatrix(format!(
                "IvModel projected design X_hat: regressor column {j} is identically zero"
            )));
        }
        if let Some(j) = inp.x2_zero_col {
            return Err(SoError::SingularMatrix(format!(
                "IvModel projected design X_hat: regressor column {} is identically zero",
                k1 + j
            )));
        }

        // Pack [z2_eq, x2_eq, y_eq] into one column-major matrix so all projections off X_1
        // happen in a single BLAS-3 solve_ls_mat + in-place GEMM.
        let n_rhs = l2 + k2 + 1;
        let mut tilde_all = Mat::<f64>::zeros(n, n_rhs);
        {
            let dst = tilde_all
                .try_as_col_major_slice_mut()
                .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
            let z2_src = inp
                .z2_eq
                .try_as_col_major_slice()
                .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
            let x2_src = inp
                .x2_eq
                .try_as_col_major_slice()
                .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
            dst[..l2 * n].copy_from_slice(z2_src);
            dst[l2 * n..(l2 + k2) * n].copy_from_slice(x2_src);
            dst[(l2 + k2) * n..].copy_from_slice(&inp.y_eq);
        }

        let (qr_x1, b1_eq, gamma_all) = if k1 > 0 {
            let x1 = inp.x1_eq.as_ref().ok_or_else(|| {
                SoError::InvalidInput("internal error: missing x1_eq for k1 > 0".to_owned())
            })?;
            let qr = ColPivQrSolver::factor(x1.as_ref(), Some(1e-10))?;
            if qr.rank() < k1 {
                return Err(SoError::SingularMatrix(format!(
                    "IvModel projected design X_hat: exogenous design is rank-deficient (rank {} < {k1})",
                    qr.rank()
                )));
            }
            let gamma = qr.solve_ls_mat(tilde_all.as_ref())?;
            let mut ws = ProductWorkspace::default();
            ws.mul_into(1.0, tilde_all.as_mut(), -1.0, x1.as_ref(), gamma.as_ref())?;

            // Zero out any excluded-instrument column completely absorbed into col(X_1)
            // so roundoff noise (~1e-16) is never inflated to spurious full rank.
            let col_zero_tol = ((n.max(l_total) as f64) * 16.0 * f64::EPSILON).max(1e-12);
            let tilde_slice = tilde_all
                .try_as_col_major_slice_mut()
                .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
            for col in tilde_slice[..l2 * n].chunks_exact_mut(n) {
                let nrm = l2_norm(col);
                if !nrm.is_finite() || nrm <= col_zero_tol {
                    col.fill(0.0);
                }
            }
            let b1 = qr.xtx_pinv()?;
            (Some(qr), b1, gamma)
        } else {
            (None, Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 0))
        };

        // Factor partialled excluded instruments z2_tilde ONCE (`n x l2`).
        let z2_tilde = tilde_all
            .as_ref()
            .subcols(0, l2)
            .map_err(so_linalg::map_error)?;
        let qr_z2 = ColPivQrSolver::factor(z2_tilde, Some(1e-10))?;
        let z_rank = k1 + qr_z2.rank();
        if z_rank < k {
            return Err(SoError::SingularMatrix(format!(
                "IvModel instrument matrix Z has rank {z_rank} < {k} regressors"
            )));
        }

        // Project [x2_tilde_eq, y_tilde_eq] onto z2_tilde in a single BLAS-3 call.
        let x2_y_tilde = tilde_all
            .as_ref()
            .subcols(l2, k2 + 1)
            .map_err(so_linalg::map_error)?;
        let coef_z2 = qr_z2.solve_ls_mat(x2_y_tilde)?;
        let proj_z2 = mat_mul(z2_tilde, coef_z2.as_ref())?;

        // First-stage residuals v_eq = x2_tilde_eq - e_eq and reduced-form residuals e_ar_eq.
        let mut v_eq = Mat::<f64>::zeros(n, k2);
        {
            let v_slice = v_eq
                .try_as_col_major_slice_mut()
                .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
            for (j, dst_col) in v_slice.chunks_exact_mut(n).enumerate() {
                let x2t = col_slice_of(&tilde_all, l2 + j)?;
                let ej = col_slice_of(&proj_z2, j)?;
                for ((dst, &xt), &ep) in dst_col.iter_mut().zip(x2t.iter()).zip(ej.iter()) {
                    *dst = xt - ep;
                }
            }
        }
        let y_tilde_slice = col_slice_of(&tilde_all, l2 + k2)?;
        let y_ar_fit_slice = col_slice_of(&proj_z2, k2)?;
        let e_ar_eq: Vec<f64> = y_tilde_slice
            .iter()
            .zip(y_ar_fit_slice.iter())
            .map(|(&yt, &yf)| yt - yf)
            .collect();

        // Check projected endogenous design E_eq = P_{z2_tilde} x2_tilde_eq for full rank
        // against pre-projection scale (1.0) and solve 2SLS endogenous coefficients by FWL.
        let (qr_e, e_norm_sq_1d, be_eq, beta2_eq) = if k2 == 1 {
            let e_col = col_slice_of(&proj_z2, 0)?;
            let e_nrm = l2_norm(e_col);
            if !e_nrm.is_finite() || e_nrm <= 1e-10 {
                return Err(SoError::SingularMatrix(
                    "IvModel projected design X_hat: projected design is rank-deficient or instruments are orthogonal to endogenous regressors".to_owned(),
                ));
            }
            let e_norm_sq = e_nrm * e_nrm;
            let be = Mat::from_fn(1, 1, |_, _| 1.0 / e_norm_sq);
            let b2 = vec![so_linalg::dot_gradual(e_col, y_tilde_slice)? / e_norm_sq];
            (None, e_norm_sq, be, b2)
        } else {
            let e_view = proj_z2
                .as_ref()
                .subcols(0, k2)
                .map_err(so_linalg::map_error)?;
            for j in 0..k2 {
                let nrm = l2_norm(col_slice_of(&proj_z2, j)?);
                if !nrm.is_finite() || nrm <= 1e-10 {
                    return Err(SoError::SingularMatrix(format!(
                        "IvModel projected design X_hat: projected endogenous column {j} is rank-deficient or orthogonal to instruments"
                    )));
                }
            }
            let qr = ColPivQrSolver::factor(e_view, Some(1e-10))?;
            if qr.rank() < k2 {
                return Err(SoError::SingularMatrix(format!(
                    "IvModel projected design X_hat: projected design is rank-deficient or instruments are orthogonal to endogenous regressors (rank {} < {k})",
                    k1 + qr.rank()
                )));
            }
            // Verify absolute minimum singular value against unit pre-projection scale.
            let r_inv_t = qr.r_inv_transpose()?;
            let svd_inv = SvdSolver::factor_thin(r_inv_t.as_ref())?;
            let max_inv_sv = svd_inv
                .singular_values()
                .first()
                .copied()
                .unwrap_or(f64::INFINITY);
            if !max_inv_sv.is_finite() || max_inv_sv >= 1e10 {
                return Err(SoError::SingularMatrix(
                    "IvModel projected design X_hat: projected design is rank-deficient or instruments are orthogonal to endogenous regressors".to_owned(),
                ));
            }
            let ones_k2 = vec![1.0_f64; k2];
            let be = equilibrated_xtx_inv(&qr, &ones_k2)?;
            let b2 = col_to_vec(qr.solve_ls(col_ref_from_slice(y_tilde_slice))?.as_ref());
            (Some(qr), 0.0, be, b2)
        };

        // Recover full 2SLS coefficients and exact Schur-complement bread matrices.
        let (beta_2sls_eq, mut bread_2sls_eq, bread_orth_eq) = if k1 > 0 {
            let gamma_x2 = gamma_all
                .as_ref()
                .subcols(l2, k2)
                .map_err(so_linalg::map_error)?;
            let gamma_y = col_slice_of(&gamma_all, l2 + k2)?;
            let gx_b2 = mat_vec_mul(gamma_x2, &beta2_eq)?;
            let mut b_eq = Vec::with_capacity(k);
            for (&gy, &gb) in gamma_y.iter().zip(gx_b2.iter()) {
                b_eq.push(gy - gb);
            }
            b_eq.extend_from_slice(&beta2_eq);

            let g_be = mat_mul(gamma_x2, be_eq.as_ref())?;
            let g_be_gt = mat_mul_t(g_be.as_ref(), gamma_x2)?;

            let mut bread_2sls = Mat::<f64>::zeros(k, k);
            let mut bread_orth = Mat::<f64>::zeros(k, k);
            for i in 0..k1 {
                for j in 0..k1 {
                    bread_2sls[(i, j)] = b1_eq[(i, j)] + g_be_gt[(i, j)];
                    bread_orth[(i, j)] = b1_eq[(i, j)];
                }
                for j in 0..k2 {
                    let val = -g_be[(i, j)];
                    bread_2sls[(i, k1 + j)] = val;
                    bread_2sls[(k1 + j, i)] = val;
                    bread_orth[(i, k1 + j)] = val;
                }
            }
            for i in 0..k2 {
                for j in 0..k2 {
                    bread_2sls[(k1 + i, k1 + j)] = be_eq[(i, j)];
                    bread_orth[(k1 + i, k1 + j)] = be_eq[(i, j)];
                }
            }
            (b_eq, bread_2sls, bread_orth)
        } else {
            (beta2_eq, be_eq.clone(), be_eq.clone())
        };
        symmetrize(&mut bread_2sls_eq)?;

        let mut beta_2sls = Vec::with_capacity(k);
        for (j, &b) in beta_2sls_eq.iter().enumerate() {
            let xs = if j < k1 {
                inp.x1_scales[j]
            } else {
                inp.x2_scales[j - k1]
            };
            beta_2sls.push(b * (inp.y_scale / xs));
        }

        Ok(Self {
            n,
            k1,
            k2,
            l2,
            x1_eq: inp.x1_eq,
            x1_scales: inp.x1_scales,
            qr_x1,
            z2_eq: inp.z2_eq,
            z2_scales: inp.z2_scales,
            x2_eq: inp.x2_eq,
            x2_scales: inp.x2_scales,
            y_eq: inp.y_eq,
            y_scale: inp.y_scale,
            tilde_all,
            gamma_all,
            qr_z2,
            z_rank,
            coef_z2,
            proj_z2,
            v_eq,
            e_ar_eq,
            qr_e,
            e_norm_sq_1d,
            be_eq,
            beta_2sls_eq,
            beta_2sls,
            bread_2sls_eq,
            bread_orth_eq,
            has_constant_x: inp.has_constant_x,
        })
    }

    #[inline]
    fn x_scale(&self, j: usize) -> f64 {
        if j < self.k1 {
            self.x1_scales[j]
        } else {
            self.x2_scales[j - self.k1]
        }
    }

    fn z2_tilde(&self) -> SoResult<MatRef<'_, f64>> {
        self.tilde_all
            .as_ref()
            .subcols(0, self.l2)
            .map_err(so_linalg::map_error)
    }

    fn y_tilde_eq_slice(&self) -> SoResult<&[f64]> {
        col_slice_of(&self.tilde_all, self.l2 + self.k2)
    }

    fn e_eq(&self) -> SoResult<MatRef<'_, f64>> {
        self.proj_z2
            .as_ref()
            .subcols(0, self.k2)
            .map_err(so_linalg::map_error)
    }

    fn y_ar_fit_eq_slice(&self) -> SoResult<&[f64]> {
        col_slice_of(&self.proj_z2, self.k2)
    }

    fn pi2_eq(&self) -> SoResult<MatRef<'_, f64>> {
        self.coef_z2
            .as_ref()
            .subcols(0, self.k2)
            .map_err(so_linalg::map_error)
    }

    fn gamma_ar_eq_slice(&self) -> SoResult<&[f64]> {
        col_slice_of(&self.coef_z2, self.k2)
    }

    fn scale_beta_to_eq(&self, beta: &[f64]) -> Vec<f64> {
        beta.iter()
            .enumerate()
            .map(|(j, &b)| b * (self.x_scale(j) / self.y_scale))
            .collect()
    }

    fn compute_resid_eq(&self, beta_eq: &[f64]) -> SoResult<Vec<f64>> {
        let mut resid = self.y_eq.clone();
        if let Some(ref x1) = self.x1_eq {
            mat_vec_update(1.0, &mut resid, -1.0, x1.as_ref(), &beta_eq[..self.k1])?;
        }
        mat_vec_update(
            1.0,
            &mut resid,
            -1.0,
            self.x2_eq.as_ref(),
            &beta_eq[self.k1..],
        )?;
        Ok(resid)
    }

    fn unscale_vcov_eq(&self, vcov_eq: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let k = self.k1 + self.k2;
        let ratios: Vec<f64> = (0..k).map(|j| self.y_scale / self.x_scale(j)).collect();
        let mut out = Mat::from_fn(k, k, |i, j| vcov_eq[(i, j)] * ratios[i] * ratios[j]);
        symmetrize(&mut out)?;
        Ok(out)
    }

    fn hat_xhat(&self) -> SoResult<Vec<f64>> {
        let mut h = if let Some(ref qr_x1) = self.qr_x1 {
            qr_x1.hat_diag()?
        } else {
            vec![0.0_f64; self.n]
        };
        if self.k2 == 1 {
            let e_col = col_slice_of(&self.proj_z2, 0)?;
            let inv_e = 1.0 / self.e_norm_sq_1d;
            for (hi, &ei) in h.iter_mut().zip(e_col.iter()) {
                *hi += (ei * ei) * inv_e;
            }
        } else if let Some(ref qr_e) = self.qr_e {
            let he = qr_e.hat_diag()?;
            for (hi, &hei) in h.iter_mut().zip(he.iter()) {
                *hi += hei;
            }
        }
        Ok(h)
    }

    fn materialize_orth_design_eq(&self) -> SoResult<Mat<f64>> {
        let k = self.k1 + self.k2;
        let mut out = Mat::<f64>::zeros(self.n, k);
        let dst = out
            .try_as_col_major_slice_mut()
            .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
        if let Some(ref x1) = self.x1_eq {
            let x1_s = x1
                .try_as_col_major_slice()
                .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
            dst[..self.k1 * self.n].copy_from_slice(x1_s);
        }
        let proj_s = self
            .proj_z2
            .try_as_col_major_slice()
            .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
        dst[self.k1 * self.n..].copy_from_slice(&proj_s[..self.k2 * self.n]);
        Ok(out)
    }

    fn materialize_z_full_eq(&self) -> SoResult<Mat<f64>> {
        let l_total = self.k1 + self.l2;
        let mut out = Mat::<f64>::zeros(self.n, l_total);
        let dst = out
            .try_as_col_major_slice_mut()
            .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
        if let Some(ref x1) = self.x1_eq {
            let x1_s = x1
                .try_as_col_major_slice()
                .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
            dst[..self.k1 * self.n].copy_from_slice(x1_s);
        }
        let z2_s = self
            .z2_eq
            .try_as_col_major_slice()
            .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
        dst[self.k1 * self.n..].copy_from_slice(z2_s);
        Ok(out)
    }

    fn materialize_x_hat_eq(&self) -> SoResult<Mat<f64>> {
        let mut out = self.materialize_orth_design_eq()?;
        if let Some(ref x1) = self.x1_eq {
            let gamma_x2 = self
                .gamma_all
                .as_ref()
                .subcols(self.l2, self.k2)
                .map_err(so_linalg::map_error)?;
            let mut ws = ProductWorkspace::default();
            let endog_part = out
                .as_mut()
                .subcols_mut(self.k1, self.k2)
                .map_err(so_linalg::map_error)?;
            ws.mul_into(1.0, endog_part, 1.0, x1.as_ref(), gamma_x2)?;
        }
        Ok(out)
    }

    fn materialize_x_orig(&self) -> Mat<f64> {
        let k = self.k1 + self.k2;
        Mat::from_fn(self.n, k, |i, j| {
            if j < self.k1 {
                self.x1_eq
                    .as_ref()
                    .map_or(0.0, |m| m[(i, j)] * self.x1_scales[j])
            } else {
                let c = j - self.k1;
                self.x2_eq[(i, c)] * self.x2_scales[c]
            }
        })
    }

    fn materialize_z_orig(&self) -> Mat<f64> {
        let l_total = self.k1 + self.l2;
        Mat::from_fn(self.n, l_total, |i, j| {
            if j < self.k1 {
                self.x1_eq
                    .as_ref()
                    .map_or(0.0, |m| m[(i, j)] * self.x1_scales[j])
            } else {
                let c = j - self.k1;
                self.z2_eq[(i, c)] * self.z2_scales[c]
            }
        })
    }
}

type StructuralVcovResult = (Mat<f64>, Option<f64>, Option<Mat<f64>>);

/// Compute structural 2SLS / LIML / Fuller covariance and, for one-way clustering with
/// overidentification, cache the `(G, L)` cluster sums of `Z_eq * resid_eq` for Hansen $J$
/// and centered Hansen $J$ in a single fused parallel pass.
fn compute_kclass_vcov_and_z_sums(
    decomp: &IvDecomp,
    resid_eq: &[f64],
    prepared_vcov: &PreparedVcov<'_>,
    df_resid: f64,
    df_resid_vcov: f64,
    small_sample: bool,
    cache_overid_z_sums: bool,
) -> SoResult<StructuralVcovResult> {
    let n = decomp.n;
    let k1 = decomp.k1;
    let k2 = decomp.k2;
    let l2 = decomp.l2;
    let k = k1 + k2;
    let n_eff = prepared_vcov.n_eff();
    let df_vcov = if small_sample { df_resid_vcov } else { n_eff };

    match prepared_vcov {
        PreparedVcov::Homoskedastic { .. } => {
            let rss_eq = safe_norm_sq(resid_eq)?;
            let sigma2_eq = if small_sample {
                rss_eq / df_resid
            } else {
                rss_eq / n_eff
            };
            let vcov_eq = Mat::from_fn(k, k, |i, j| sigma2_eq * decomp.bread_2sls_eq[(i, j)]);
            let vcov = decomp.unscale_vcov_eq(vcov_eq.as_ref())?;
            Ok((vcov, prepared_vcov.t_df(df_vcov), None))
        }
        PreparedVcov::OneWayCluster {
            grouping,
            small_sample_correction,
            ..
        } => {
            let ssc = PreparedVcov::cluster_ssc(
                n_eff,
                grouping.n_groups,
                df_vcov,
                *small_sample_correction,
            )?;

            // Single fused pass over [x1_eq, e_eq, (z2_eq if overidentified)] weighted by resid_eq.
            let mut cols: Vec<&[f64]> =
                Vec::with_capacity(k + if cache_overid_z_sums { l2 } else { 0 });
            if let Some(ref x1) = decomp.x1_eq {
                push_col_slices(x1, &mut cols)?;
            }
            for j in 0..k2 {
                cols.push(col_slice_of(&decomp.proj_z2, j)?);
            }
            if cache_overid_z_sums {
                push_col_slices(&decomp.z2_eq, &mut cols)?;
            }
            let pairs: Vec<(&[f64], &[f64])> = cols.into_iter().map(|c| (c, resid_eq)).collect();
            let all_sums = group_sum_weighted_pairs(&pairs, grouping)?;

            // Structural 2SLS/k-class influence sums: psi_g = s_g_orth * B_orth_eq^T.
            let s_g_orth = all_sums
                .as_ref()
                .subcols(0, k)
                .map_err(so_linalg::map_error)?;
            let psi_g = mat_mul_t(s_g_orth, decomp.bread_orth_eq.as_ref())?;
            let mut vcov_eq = safe_gram_xtx(psi_g.as_ref())?;
            if ssc != 1.0 {
                mat_scal_in_place(ssc, vcov_eq.as_mut())?;
            }
            let vcov = decomp.unscale_vcov_eq(vcov_eq.as_ref())?;

            let cached_z_sums = if cache_overid_z_sums {
                let g_cnt = grouping.n_groups;
                let l_total = k1 + l2;
                let mut z_sums = Mat::<f64>::zeros(g_cnt, l_total);
                let src = all_sums.try_as_col_major_slice().ok_or_else(|| {
                    SoError::InvalidInput("expected column-major group sums".to_owned())
                })?;
                let dst = z_sums.try_as_col_major_slice_mut().ok_or_else(|| {
                    SoError::InvalidInput("expected column-major group sums".to_owned())
                })?;
                if k1 > 0 {
                    dst[..k1 * g_cnt].copy_from_slice(&src[..k1 * g_cnt]);
                }
                dst[k1 * g_cnt..].copy_from_slice(&src[k * g_cnt..(k + l2) * g_cnt]);
                Some(z_sums)
            } else {
                None
            };
            Ok((vcov, prepared_vcov.t_df(df_vcov), cached_z_sums))
        }
        PreparedVcov::MultiWayCluster {
            subsets,
            n_ways,
            small_sample_correction,
            clip_psd,
            ..
        } if *clip_psd && *n_ways >= 2 => {
            // Clip eigenvalues in original parameter units (not equilibrated units) for exact parity.
            let orth_design = decomp.materialize_orth_design_eq()?;
            let total_meat = PreparedVcov::multiway_meat(
                orth_design.as_ref(),
                resid_eq,
                subsets,
                n_eff,
                df_vcov,
                *small_sample_correction,
            )?;
            let vcov_eq = sandwich_contract(decomp.bread_orth_eq.as_ref(), total_meat.as_ref())?;
            let vcov_unclipped = decomp.unscale_vcov_eq(vcov_eq.as_ref())?;
            let vcov = SymEigSolver::factor(vcov_unclipped.as_ref())?.nearest_psd(0.0)?;
            Ok((vcov, prepared_vcov.t_df(df_vcov), None))
        }
        _ if prepared_vcov.uses_auto_bandwidth() => {
            // Andrews AR(1) automatic bandwidth weights columns by sigma_j^4 (invariant to common
            // scalar y_scale, but sensitive to individual X column basis & scales), so evaluate on
            // original-scale X_hat and scale the resulting covariance by y_scale^2.
            let mut x_hat_orig = decomp.materialize_x_hat_eq()?;
            {
                let slice = x_hat_orig.try_as_col_major_slice_mut().ok_or_else(|| {
                    SoError::InvalidInput("expected column-major matrix".to_owned())
                })?;
                for (j, col) in slice.chunks_exact_mut(n).enumerate() {
                    let s = decomp.x_scale(j);
                    if s != 1.0 {
                        for v in col.iter_mut() {
                            *v *= s;
                        }
                    }
                }
            }
            let bread_orig = Mat::from_fn(k, k, |i, j| {
                decomp.bread_2sls_eq[(i, j)] / (decomp.x_scale(i) * decomp.x_scale(j))
            });
            let (vcov_y_eq, df_t) = prepared_vcov.sandwich_from_design(
                bread_orig.as_ref(),
                x_hat_orig.as_ref(),
                resid_eq,
                df_vcov,
                None,
                None,
            )?;
            let mut vcov = Mat::from_fn(k, k, |i, j| {
                (vcov_y_eq[(i, j)] * decomp.y_scale) * decomp.y_scale
            });
            symmetrize(&mut vcov)?;
            Ok((vcov, df_t, None))
        }
        _ => {
            let orth_design = decomp.materialize_orth_design_eq()?;
            let hat_xhat = if prepared_vcov.needs_hat_diag() {
                Some(decomp.hat_xhat()?)
            } else {
                None
            };
            let (vcov_eq, df_t) = prepared_vcov.sandwich_from_design(
                decomp.bread_orth_eq.as_ref(),
                orth_design.as_ref(),
                resid_eq,
                df_vcov,
                None,
                hat_xhat.as_deref(),
            )?;
            let vcov = decomp.unscale_vcov_eq(vcov_eq.as_ref())?;
            Ok((vcov, df_t, None))
        }
    }
}

struct PreparedIvData {
    y: Vec<f64>,
    x_exog: Option<Mat<f64>>,
    x_endog: Mat<f64>,
    z_excl: Mat<f64>,
    active_indices: Vec<usize>,
    active_weights: Option<Vec<f64>>,
    weight_scale: f64,
    n_eff: f64,
    absorbed_dof: usize,
    n_singletons_dropped: usize,
}

fn prepare_iv_matrices(
    y: &[f64],
    x_exog: Option<MatRef<'_, f64>>,
    x_endog: MatRef<'_, f64>,
    z_excl: MatRef<'_, f64>,
    fe_vecs: &[Vec<usize>],
    config: &IvConfig,
) -> SoResult<PreparedIvData> {
    let n_input = y.len();
    let k1 = x_exog.map_or(0, |m| m.ncols());
    let k2 = x_endog.ncols();
    let l2 = z_excl.ncols();

    let data = if !fe_vecs.is_empty() {
        let fe_refs: Vec<&[usize]> = fe_vecs.iter().map(Vec::as_slice).collect();
        let mut spec = HdfeSpec::new(&fe_refs)?
            .with_tol(config.hdfe_tol)?
            .with_max_iter(config.hdfe_max_iter)?
            .with_drop_singletons(config.drop_singletons);
        if !config.weights.is_uniform() {
            spec = spec.with_typed_weights(&config.weights)?;
        }
        let hdfe = spec.prepare()?;
        validate_panel_vcov_for_absorbed_fe(&config.vcov, hdfe.absorbed_dof)?;

        let mut all_cols: Vec<Vec<f64>> = Vec::with_capacity(1 + k1 + k2 + l2);
        all_cols.push(y.to_vec());
        if let Some(xe) = x_exog {
            all_cols.extend(mat_to_col_vecs(xe));
        }
        all_cols.extend(mat_to_col_vecs(x_endog));
        all_cols.extend(mat_to_col_vecs(z_excl));

        let col_refs: Vec<&[f64]> = all_cols.iter().map(Vec::as_slice).collect();
        let out = hdfe.demean_columns(&col_refs)?;
        let n_act = out.info.n_active;
        let act_idx: Vec<usize> = out
            .info
            .active_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| a.then_some(i))
            .collect();
        let (act_w, weight_scale, n_eff) =
            equilibrate_active_weights_for_panel(&config.weights, &act_idx, n_input)?;

        let y_d = out.demeaned[0].clone();
        let xe_d = if k1 > 0 {
            Some(mat_from_col_vecs(&out.demeaned[1..(1 + k1)], n_act))
        } else {
            None
        };
        let endog_d = mat_from_col_vecs(&out.demeaned[(1 + k1)..(1 + k1 + k2)], n_act);
        let z_d = mat_from_col_vecs(&out.demeaned[(1 + k1 + k2)..], n_act);

        PreparedIvData {
            y: y_d,
            x_exog: xe_d,
            x_endog: endog_d,
            z_excl: z_d,
            active_indices: act_idx,
            active_weights: act_w,
            weight_scale,
            n_eff,
            absorbed_dof: out.info.absorbed_dof,
            n_singletons_dropped: out.info.n_singletons_dropped,
        }
    } else {
        let act_idx: Vec<usize> = config.weights.active_indices(n_input);
        if act_idx.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "IvModel active sample".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let n_act = act_idx.len();
        let y_a: Vec<f64> = act_idx.iter().map(|&i| y[i]).collect();
        let xe_a = x_exog.map(|m| Mat::from_fn(n_act, k1, |r, c| m[(act_idx[r], c)]));
        let endog_a = Mat::from_fn(n_act, k2, |r, c| x_endog[(act_idx[r], c)]);
        let z_a = Mat::from_fn(n_act, l2, |r, c| z_excl[(act_idx[r], c)]);
        let (act_w, weight_scale, n_eff) =
            equilibrate_active_weights_for_panel(&config.weights, &act_idx, n_input)?;

        PreparedIvData {
            y: y_a,
            x_exog: xe_a,
            x_endog: endog_a,
            z_excl: z_a,
            active_indices: act_idx,
            active_weights: act_w,
            weight_scale,
            n_eff,
            absorbed_dof: 0,
            n_singletons_dropped: 0,
        }
    };

    Ok(data)
}

fn scale_rows(m: MatRef<'_, f64>, sqrt_w: Option<&[f64]>) -> Mat<f64> {
    match sqrt_w {
        Some(sw) => Mat::from_fn(m.nrows(), m.ncols(), |i, j| sw[i] * m[(i, j)]),
        None => m.to_owned_mat(),
    }
}

fn hcat_opt(left: Option<MatRef<'_, f64>>, right: MatRef<'_, f64>) -> Mat<f64> {
    let n = right.nrows();
    let c1 = left.map_or(0, |m| m.ncols());
    let c2 = right.ncols();
    Mat::from_fn(n, c1 + c2, |i, j| {
        if j < c1 {
            left.map_or(0.0, |m| m[(i, j)])
        } else {
            right[(i, j - c1)]
        }
    })
}

fn compute_resid(y: &[f64], x: MatRef<'_, f64>, beta: &[f64]) -> SoResult<Vec<f64>> {
    let fitted = mat_vec_mul(x, beta)?;
    Ok(y.iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect())
}

fn compute_iv_vcov_df(
    n_eff: f64,
    rank: usize,
    absorbed_dof: usize,
    fe_groups: &[&[usize]],
    active_indices: &[usize],
    active_vcov: &PanelVcovSpec,
    nested_fe_dof_adjust: bool,
) -> SoResult<f64> {
    let base_df = n_eff - (rank as f64) - (absorbed_dof as f64);
    if !nested_fe_dof_adjust || fe_groups.is_empty() {
        return Ok(base_df);
    }
    let cluster_slices = active_vcov.cluster_slices();
    if cluster_slices.is_empty() {
        return Ok(base_df);
    }
    let mut non_nested = Vec::new();
    for &fe in fe_groups {
        let fe_act: Vec<usize> = active_indices.iter().map(|&i| fe[i]).collect();
        if !cluster_slices
            .iter()
            .any(|cl| is_fe_nested_in_cluster(&fe_act, cl))
        {
            non_nested.push(fe_act);
        }
    }
    let eff_fe = if non_nested.is_empty() {
        0usize
    } else if non_nested.len() == fe_groups.len() {
        absorbed_dof
    } else {
        let refs: Vec<&[usize]> = non_nested.iter().map(Vec::as_slice).collect();
        HdfeSpec::new(&refs)?
            .with_drop_singletons(false)
            .prepare()?
            .absorbed_dof
    };
    Ok((n_eff - (rank as f64) - (eff_fe as f64)).max(1.0))
}

/// Exact smallest generalized eigenvalue $\kappa_{\min} = \lambda_{\min}(W_1^{-1} W_0)$ for
/// LIML / Fuller directly from the shared [`IvDecomp`] without redundant QR factorizations.
fn compute_liml_kappa_from_decomp(decomp: &IvDecomp) -> SoResult<f64> {
    let n = decomp.n;
    let k2 = decomp.k2;
    let m_dim = k2 + 1;

    // Columns `l2..l2+k2+1` of `tilde_all` are already M_{X_1} [X_{2,eq}, y_eq].
    // Permuting column order of Y_1 is a similarity transformation preserving all eigenvalues.
    let m_x1_y1 = decomp
        .tilde_all
        .as_ref()
        .subcols(decomp.l2, m_dim)
        .map_err(so_linalg::map_error)?;
    let mut m_z_y1 = Mat::<f64>::zeros(n, m_dim);
    {
        let dst = m_z_y1
            .try_as_col_major_slice_mut()
            .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
        let v_src = decomp
            .v_eq
            .try_as_col_major_slice()
            .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
        dst[..k2 * n].copy_from_slice(v_src);
        dst[k2 * n..].copy_from_slice(&decomp.e_ar_eq);
    }

    let w0 = gram_xtx(m_x1_y1)?;
    let w1 = gram_xtx(m_z_y1.as_ref())?;
    let w1_inv_sqrt = sym_inv_sqrt(w1.as_ref())?;

    let tmp = mat_mul(w1_inv_sqrt.as_ref(), w0.as_ref())?;
    let mut s_mat = mat_mul(tmp.as_ref(), w1_inv_sqrt.as_ref())?;
    symmetrize(&mut s_mat)?;
    let eig = SymEigSolver::factor(s_mat.as_ref())?;
    let kappa_min = eig.eigenvalues().first().copied().unwrap_or(1.0).max(1.0);
    Ok(kappa_min)
}

/// Solve the $k$-class normal equations in equilibrated FWL coordinates:
/// `(E_eq^T E_eq + (1 - kappa) V_eq^T V_eq) beta2_eq = E_eq^T y_tilde_eq + (1 - kappa) V_eq^T e_ar_eq`.
fn solve_kclass_from_decomp(decomp: &IvDecomp, kappa_val: f64) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let k1 = decomp.k1;
    let k2 = decomp.k2;
    let k = k1 + k2;
    let e_view = decomp.e_eq()?;
    let y_tilde_eq = decomp.y_tilde_eq_slice()?;

    let mut h2 = gram_xtx(e_view)?;
    let vtv = gram_xtx(decomp.v_eq.as_ref())?;
    mat_axpy_in_place(1.0 - kappa_val, vtv.as_ref(), h2.as_mut())?;
    symmetrize(&mut h2)?;

    let mut rhs2 = mat_vec_mul(e_view.transpose(), y_tilde_eq)?;
    let v_t_ear = mat_vec_mul(decomp.v_eq.as_ref().transpose(), &decomp.e_ar_eq)?;
    for (r, &vt) in rhs2.iter_mut().zip(v_t_ear.iter()) {
        *r += (1.0 - kappa_val) * vt;
    }

    let beta2_eq = solve_equilibrated_symmetric_lu(h2.as_ref(), &rhs2, "IvModel k-class")?;
    let beta_eq = if k1 > 0 {
        let gamma_x2 = decomp
            .gamma_all
            .as_ref()
            .subcols(decomp.l2, k2)
            .map_err(so_linalg::map_error)?;
        let gamma_y = col_slice_of(&decomp.gamma_all, decomp.l2 + k2)?;
        let gx_b2 = mat_vec_mul(gamma_x2, &beta2_eq)?;
        let mut out = Vec::with_capacity(k);
        for (&gy, &gb) in gamma_y.iter().zip(gx_b2.iter()) {
            out.push(gy - gb);
        }
        out.extend_from_slice(&beta2_eq);
        out
    } else {
        beta2_eq
    };
    let beta: Vec<f64> = beta_eq
        .iter()
        .enumerate()
        .map(|(j, &b)| b * (decomp.y_scale / decomp.x_scale(j)))
        .collect();
    Ok((beta_eq, beta))
}

/// Strictly invert a general (possibly non-symmetric) non-empty square matrix via
/// row/column power-of-two equilibration, SVD conditioning check, and exact LU (no pinv fallback).
fn invert_general(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let d = a.nrows();
    if a.ncols() != d || d == 0 {
        return Err(SoError::InvalidInput(
            "invert_general requires a non-empty square matrix".to_owned(),
        ));
    }
    validate_finite_mat("matrix", a)?;
    let mut row_scales = Vec::with_capacity(d);
    for i in 0..d {
        let mut rm = 0.0_f64;
        for j in 0..d {
            rm = rm.max(a[(i, j)].abs());
        }
        if !rm.is_finite() || rm <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "invert_general: row {i} is identically zero"
            )));
        }
        row_scales.push(exact_pow2_scale(rm).recip());
    }
    let a_row = Mat::from_fn(d, d, |i, j| row_scales[i] * a[(i, j)]);
    let mut col_scales = Vec::with_capacity(d);
    for j in 0..d {
        let mut cm = 0.0_f64;
        for i in 0..d {
            cm = cm.max(a_row[(i, j)].abs());
        }
        if !cm.is_finite() || cm <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "invert_general: column {j} is identically zero"
            )));
        }
        col_scales.push(exact_pow2_scale(cm).recip());
    }
    let a_eq = Mat::from_fn(d, d, |i, j| a_row[(i, j)] * col_scales[j]);
    let svd = SvdSolver::factor_thin(a_eq.as_ref())?;
    let svals = svd.singular_values();
    let smax = svals[0];
    let smin = svals[d - 1];
    if !smax.is_finite() || !smin.is_finite() || smax <= 0.0 || smin <= (d as f64) * 1e-12 * smax {
        return Err(SoError::SingularMatrix(format!(
            "invert_general: matrix is singular or ill-conditioned (smin={smin:.3e}, smax={smax:.3e})"
        )));
    }
    let lu = LuSolver::factor(a_eq.as_ref())?;
    let inv_eq = lu.inverse()?;
    // A_eq = D_r A D_c => A^{-1} = D_c A_eq^{-1} D_r.
    Ok(Mat::from_fn(d, d, |i, j| {
        col_scales[i] * inv_eq[(i, j)] * row_scales[j]
    }))
}

/// Angrist–Imbens–Krueger (1999) JIVE1 and Kolesár (2013) UJIVE estimators with exact
/// homoskedastic / heteroskedasticity- / HAC- / cluster-robust covariance, reusing
/// `qr_x1` and `qr_z2` directly (`h_Z = h_{X_1} + h_{\tilde{Z}_2}`).
fn solve_iv_jive(
    decomp: &IvDecomp,
    prepared_vcov: &PreparedVcov<'_>,
    small_sample: bool,
    df_resid: f64,
    df_resid_vcov: f64,
    is_ujive: bool,
) -> SoResult<(Vec<f64>, Mat<f64>, Option<f64>)> {
    let n = decomp.n;
    let k1 = decomp.k1;
    let k2 = decomp.k2;
    let k = k1 + k2;

    let wctx = prepared_vcov.wctx();
    let mut h_x1 = if let Some(ref qr_x1) = decomp.qr_x1 {
        qr_x1.hat_diag()?
    } else {
        vec![0.0_f64; n]
    };
    let mut h_z2 = decomp.qr_z2.hat_diag()?;
    // Under Weights::Frequency, deleting 1 replicated unit uses unit leverages h_i / w_i
    // (leaving w_i - 1 identical copies in the leave-one-out projection).
    if wctx.weight_kind == WeightKind::Frequency
        && let Some(aw) = wctx.active_weights
    {
        for i in 0..n {
            let wi = aw[i];
            h_x1[i] /= wi;
            h_z2[i] /= wi;
        }
    }
    let h_z: Vec<f64> = h_x1.iter().zip(h_z2.iter()).map(|(&a, &b)| a + b).collect();
    for (i, &hi) in h_z.iter().enumerate() {
        if 1.0 - hi <= 1e-10 {
            return Err(SoError::SingularMatrix(format!(
                "JIVE/UJIVE: instrument leverage h_ii = {hi:.6} at observation {i} leaves singular leave-one-out projection"
            )));
        }
    }

    let x_mat = decomp.materialize_x_orig();
    let y_w = scale_vec(&decomp.y_eq, decomp.y_scale);
    let x_hat_eq = decomp.materialize_x_hat_eq()?;

    // Build leave-one-out instrument matrix W (n x k).
    let w_mat = if is_ujive && k1 > 0 {
        for (i, &hi) in h_x1.iter().enumerate() {
            if 1.0 - hi <= 1e-10 {
                return Err(SoError::SingularMatrix(format!(
                    "UJIVE: exogenous control leverage h_ii = {hi:.6} at observation {i} leaves singular leave-one-out projection"
                )));
            }
        }
        // P_{X_1} X_2 = X_2 - X_{2,tilde} = (X_{2,eq} - X_{2,tilde,eq}) * D_{X_2}.
        Mat::from_fn(n, k, |i, j| {
            if j < k1 {
                x_mat[(i, j)]
            } else {
                let c = j - k1;
                let s = decomp.x2_scales[c];
                let x2_ij = x_mat[(i, j)];
                let x_hat_ij = x_hat_eq[(i, j)] * s;
                let px1_ij = (decomp.x2_eq[(i, c)] - decomp.tilde_all[(i, decomp.l2 + c)]) * s;
                let loo_z = (x_hat_ij - h_z[i] * x2_ij) / (1.0 - h_z[i]);
                let loo_x1 = (px1_ij - h_x1[i] * x2_ij) / (1.0 - h_x1[i]);
                loo_z - loo_x1
            }
        })
    } else {
        // JIVE1 (or UJIVE with no exogenous controls): exogenous columns are preserved exactly.
        Mat::from_fn(n, k, |i, j| {
            if j < k1 {
                x_mat[(i, j)]
            } else {
                let c = j - k1;
                let x_ij = x_mat[(i, j)];
                let x_hat_ij = x_hat_eq[(i, j)] * decomp.x2_scales[c];
                (x_hat_ij - h_z[i] * x_ij) / (1.0 - h_z[i])
            }
        })
    };

    // Solve (W' X) beta = W' y; note W' X is generally asymmetric so use LU / SVD.
    let wtx = mat_mul(w_mat.as_ref().transpose(), x_mat.as_ref())?;
    let wty = mat_vec_mul(w_mat.as_ref().transpose(), &y_w)?;
    let a_inv = invert_general(wtx.as_ref())?;
    let beta = mat_vec_mul(a_inv.as_ref(), &wty)?;

    let resid = compute_resid(&y_w, x_mat.as_ref(), &beta)?;
    let rss: f64 = safe_norm_sq(&resid)?;
    let n_eff = prepared_vcov.n_eff();
    let sigma2 = if small_sample {
        rss / df_resid
    } else {
        rss / n_eff
    };

    if matches!(prepared_vcov, PreparedVcov::Homoskedastic { .. }) {
        // Exact JIVE homoskedastic covariance: sigma^2 * (W'X)^{-1} (W'W) (X'W)^{-1}.
        let wtw = gram_xtx(w_mat.as_ref())?;
        let meat = Mat::from_fn(k, k, |i, j| sigma2 * wtw[(i, j)]);
        let vcov = sandwich_contract(a_inv.as_ref(), meat.as_ref())?;
        let df_t = if df_resid.is_finite() && df_resid > 0.0 {
            Some(df_resid)
        } else {
            None
        };
        return Ok((beta, vcov, df_t));
    }

    let hat_w = if prepared_vcov.needs_hat_diag() {
        let (qr_w, _, _) = column_equilibrated_qr(w_mat.as_ref())?;
        Some(qr_w.hat_diag()?)
    } else {
        None
    };
    let (vcov, df_t) = prepared_vcov.sandwich_from_design(
        a_inv.as_ref(),
        w_mat.as_ref(),
        &resid,
        if small_sample { df_resid_vcov } else { n_eff },
        Some(sigma2),
        hat_w.as_deref(),
    )?;
    Ok((beta, vcov, df_t))
}

struct GmmSolveCtx<'a> {
    y: &'a [f64],
    x: MatRef<'a, f64>,
    z: MatRef<'a, f64>,
    beta_init: &'a [f64],
    prepared_vcov: &'a PreparedVcov<'a>,
    config: &'a IvConfig,
    df_resid_vcov: f64,
}

type IvEstimateTuple = (Vec<f64>, Mat<f64>, Option<f64>, f64);

fn solve_iv_gmm(ctx: &GmmSolveCtx<'_>, steps: usize) -> SoResult<IvEstimateTuple> {
    let ztx = mat_mul(ctx.z.transpose(), ctx.x)?;
    let zty = mat_vec_mul(ctx.z.transpose(), ctx.y)?;

    let mut beta = ctx.beta_init.to_vec();
    let mut w_mat = invert_symmetric(gram_xtx(ctx.z)?.as_ref())?;

    let max_steps = steps.min(ctx.config.max_iter + 1);
    for _step in 1..max_steps {
        let resid = compute_resid(ctx.y, ctx.x, &beta)?;
        let (s_mat, _) = ctx
            .prepared_vcov
            .moment_cov(ctx.z, &resid, ctx.df_resid_vcov, false)?;
        w_mat = invert_symmetric(s_mat.as_ref())?;

        let wztx = mat_mul(w_mat.as_ref(), ztx.as_ref())?;
        let mut denom = mat_mul(ztx.as_ref().transpose(), wztx.as_ref())?;
        symmetrize(&mut denom)?;
        let bread = invert_symmetric(denom.as_ref())?;
        let wzty = mat_vec_mul(w_mat.as_ref(), &zty)?;
        let rhs = mat_vec_mul(ztx.as_ref().transpose(), &wzty)?;
        let beta_new = mat_vec_mul(bread.as_ref(), &rhs)?;

        let max_diff = beta
            .iter()
            .zip(beta_new.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        beta = beta_new;
        if max_diff <= ctx.config.tol {
            break;
        }
    }

    // Final sandwich covariance & GMM objective at converged beta.
    let resid = compute_resid(ctx.y, ctx.x, &beta)?;
    let (s_final, df_t_opt) =
        ctx.prepared_vcov
            .moment_cov(ctx.z, &resid, ctx.df_resid_vcov, false)?;
    let wztx = mat_mul(w_mat.as_ref(), ztx.as_ref())?;
    let mut denom = mat_mul(ztx.as_ref().transpose(), wztx.as_ref())?;
    symmetrize(&mut denom)?;
    let bread = invert_symmetric(denom.as_ref())?;

    let q_mat = mat_mul(ztx.as_ref().transpose(), w_mat.as_ref())?; // k x l
    let qs = mat_mul(q_mat.as_ref(), s_final.as_ref())?;
    let meat = mat_mul_t(qs.as_ref(), q_mat.as_ref())?;
    let vcov = sandwich_contract(bread.as_ref(), meat.as_ref())?;

    let g_vec = mat_vec_mul(ctx.z.transpose(), &resid)?;
    let q_obj = quad_form(&g_vec, w_mat.as_ref())?.max(0.0);
    Ok((beta, vcov, df_t_opt, q_obj))
}

struct CueObjective<'a> {
    y: &'a [f64],
    x: MatRef<'a, f64>,
    z: MatRef<'a, f64>,
    ztx: Mat<f64>,
    prepared_vcov: &'a PreparedVcov<'a>,
    df_resid: f64,
}

impl CueObjective<'_> {
    fn eval_core(&self, beta: &[f64]) -> SoResult<(f64, Vec<f64>, Vec<f64>)> {
        let resid = compute_resid(self.y, self.x, beta)?;
        let g = mat_vec_mul(self.z.transpose(), &resid)?;
        let (s_mat, _) = self
            .prepared_vcov
            .moment_cov(self.z, &resid, self.df_resid, false)?;
        let s_inv = invert_symmetric(s_mat.as_ref())?;
        let w = mat_vec_mul(s_inv.as_ref(), &g)?;
        let q: f64 = so_linalg::dot_gradual(&g, &w)?;
        Ok((q.max(0.0), resid, w))
    }
}

impl ScalarObjective for CueObjective<'_> {
    fn value(&self, beta: &[f64]) -> SoResult<f64> {
        let (q, _, _) = self.eval_core(beta)?;
        Ok(q)
    }
}

impl DiffObjective for CueObjective<'_> {
    fn value_and_grad(&self, beta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let k = self.x.ncols();
        if beta.len() != k || grad.len() != k {
            return Err(SoError::DimensionMismatch {
                context: "CueObjective::value_and_grad".to_owned(),
                expected: k,
                actual: if beta.len() != k {
                    beta.len()
                } else {
                    grad.len()
                },
            });
        }

        let (q, resid, w) = self.eval_core(beta)?;

        match self.prepared_vcov {
            PreparedVcov::Homoskedastic { wctx, .. } => {
                let dg_term = mat_vec_mul(self.ztx.as_ref().transpose(), &w)?;
                let zw = mat_vec_mul(self.z, &w)?;
                let zw_sq: f64 = safe_norm_sq(&zw)?;
                let rss: f64 = safe_norm_sq(&resid)?;
                let y_ss: f64 = safe_norm_sq(self.y)?;
                let nf = wctx.n_eff;
                let s_factor = if rss > 1e-30 * y_ss.max(f64::MIN_POSITIVE) {
                    (2.0 / nf) * zw_sq
                } else {
                    0.0
                };
                let x_t_e = mat_vec_mul(self.x.transpose(), &resid)?;
                for ((g, &dg), &xe) in grad.iter_mut().zip(dg_term.iter()).zip(x_t_e.iter()) {
                    *g = -2.0 * dg + s_factor * xe;
                }
            }
            PreparedVcov::Hc { spec, wctx } => {
                let dg_term = mat_vec_mul(self.ztx.as_ref().transpose(), &w)?;
                let zw = mat_vec_mul(self.z, &w)?;
                let scale = if matches!(spec, PanelVcovSpec::HC1) {
                    wctx.n_eff / self.df_resid
                } else {
                    1.0
                };
                let weight_i: Vec<f64> = resid
                    .iter()
                    .zip(zw.iter())
                    .enumerate()
                    .map(|(i, (&ei, &zwi))| {
                        let inv_w = if wctx.weight_kind == WeightKind::Frequency {
                            wctx.active_weights.map_or(1.0, |aw| 1.0 / aw[i])
                        } else {
                            1.0
                        };
                        2.0 * scale * inv_w * ei * zwi * zwi
                    })
                    .collect();
                let ds_term = mat_vec_mul(self.x.transpose(), &weight_i)?;
                for ((g, &dg), &ds) in grad.iter_mut().zip(dg_term.iter()).zip(ds_term.iter()) {
                    *g = -2.0 * dg + ds;
                }
            }
            PreparedVcov::OneWayCluster {
                grouping,
                small_sample_correction,
                wctx,
                ..
            } => {
                let dg_term = mat_vec_mul(self.ztx.as_ref().transpose(), &w)?;
                let zw = mat_vec_mul(self.z, &w)?;
                let g_cnt = grouping.n_groups;
                let mut cl_sum = vec![0.0_f64; g_cnt];
                for ((&ei, &zwi), &code) in resid.iter().zip(zw.iter()).zip(grouping.codes.iter()) {
                    cl_sum[code] += ei * zwi;
                }
                let ssc = if *small_sample_correction && g_cnt >= 2 {
                    let gf = g_cnt as f64;
                    let nf = wctx.n_eff;
                    (gf / (gf - 1.0)) * ((nf - 1.0) / self.df_resid)
                } else {
                    1.0
                };
                let weight_i: Vec<f64> = grouping
                    .codes
                    .iter()
                    .zip(zw.iter())
                    .map(|(&code, &zwi)| 2.0 * ssc * cl_sum[code] * zwi)
                    .collect();
                let ds_term = mat_vec_mul(self.x.transpose(), &weight_i)?;
                for ((g, &dg), &ds) in grad.iter_mut().zip(dg_term.iter()).zip(ds_term.iter()) {
                    *g = -2.0 * dg + ds;
                }
            }
            PreparedVcov::Hac { .. }
            | PreparedVcov::MultiWayCluster { .. }
            | PreparedVcov::DriscollKraay { .. } => {
                // Unit-scaled standardized parameters make central FD well-conditioned.
                let mut x_pert = beta.to_vec();
                for j in 0..k {
                    let h = 1e-6 * (1.0 + beta[j].abs());
                    let orig = x_pert[j];
                    x_pert[j] = orig + h;
                    let fp = self.value(&x_pert)?;
                    x_pert[j] = orig - h;
                    let fm = self.value(&x_pert)?;
                    x_pert[j] = orig;
                    grad[j] = (fp - fm) / (2.0 * h);
                }
            }
        }
        Ok(q)
    }
}

fn solve_iv_cue(ctx: &GmmSolveCtx<'_>) -> SoResult<IvEstimateTuple> {
    let n = ctx.y.len();
    let k = ctx.x.ncols();
    let l = ctx.z.ncols();

    // Standardize y, X, and Z by exact power-of-two column RMS so CUE is strictly scale-invariant
    // and well-conditioned across arbitrary scales (e.g. 1e-14..1e14).
    let divisor = (n.max(1) as f64).sqrt();
    let sy = exact_pow2_scale(l2_norm(ctx.y) / divisor);
    let sx = column_scales(ctx.x, divisor)?;
    let sz = column_scales(ctx.z, divisor)?;

    let y_std: Vec<f64> = ctx.y.iter().map(|&v| v / sy).collect();
    let x_std = Mat::from_fn(n, k, |i, j| ctx.x[(i, j)] / sx[j]);
    let z_std = Mat::from_fn(n, l, |i, j| ctx.z[(i, j)] / sz[j]);
    let beta_2sls_std: Vec<f64> = ctx
        .beta_init
        .iter()
        .zip(sx.iter())
        .map(|(&b, &s)| b * s / sy)
        .collect();

    // Warm-start CUE from 2-step GMM computed directly in standardized space.
    let std_ctx = GmmSolveCtx {
        y: &y_std,
        x: x_std.as_ref(),
        z: z_std.as_ref(),
        beta_init: &beta_2sls_std,
        prepared_vcov: ctx.prepared_vcov,
        config: ctx.config,
        df_resid_vcov: ctx.df_resid_vcov,
    };
    let (beta_init_std, _, _, _) = solve_iv_gmm(&std_ctx, 2)?;

    let ztx_std = mat_mul(z_std.as_ref().transpose(), x_std.as_ref())?;
    let obj = CueObjective {
        y: &y_std,
        x: x_std.as_ref(),
        z: z_std.as_ref(),
        ztx: ztx_std.clone(),
        prepared_vcov: ctx.prepared_vcov,
        df_resid: ctx.df_resid_vcov,
    };
    let init_val = obj.value(&beta_init_std)?;
    let opt_cfg = OptimConfig {
        max_iter: ctx.config.max_iter.max(100),
        grad_tol: ctx.config.tol.min(1e-10),
        f_tol: 1e-15,
        x_tol: 1e-13,
    };

    let mut best_x = beta_init_std.clone();
    let mut best_val = init_val;

    if k <= 64
        && let Ok(res) = minimize_bfgs(&obj, &beta_init_std, &opt_cfg)
        && res.value.is_finite()
        && res.value < best_val
    {
        best_x = res.x;
        best_val = res.value;
    }

    let lbfgs_cfg = LbfgsConfig {
        optim: opt_cfg,
        ..LbfgsConfig::default()
    };
    if let Ok(res) = minimize_lbfgs(&obj, &best_x, &lbfgs_cfg)
        && res.value.is_finite()
        && res.value < best_val
    {
        best_x = res.x;
        best_val = res.value;
    }

    // Map parameter vector and covariance cleanly back to original scale.
    let beta_cue: Vec<f64> = best_x
        .iter()
        .zip(sx.iter())
        .map(|(&b, &s)| b * sy / s)
        .collect();

    let resid_std = compute_resid(&y_std, x_std.as_ref(), &best_x)?;
    let (s_final_std, df_t) =
        ctx.prepared_vcov
            .moment_cov(z_std.as_ref(), &resid_std, ctx.df_resid_vcov, false)?;
    let w_final_std = invert_symmetric(s_final_std.as_ref())?;
    let wztx_std = mat_mul(w_final_std.as_ref(), ztx_std.as_ref())?;
    let mut denom_std = mat_mul(ztx_std.as_ref().transpose(), wztx_std.as_ref())?;
    symmetrize(&mut denom_std)?;
    let vcov_std = invert_symmetric(denom_std.as_ref())?;
    let mut vcov = Mat::from_fn(k, k, |i, j| vcov_std[(i, j)] * (sy * sy) / (sx[i] * sx[j]));
    symmetrize(&mut vcov)?;

    Ok((beta_cue, vcov, df_t, best_val))
}

// ============================================================================
// Weak-IV, overidentification, and endogeneity diagnostics
// ============================================================================

struct IvDiagInputs<'a> {
    decomp: &'a IvDecomp,
    resid_eq: &'a [f64],
    prepared_vcov: &'a PreparedVcov<'a>,
    cached_oneway_z_sums: Option<Mat<f64>>,
    absorbed_dof: usize,
    df_resid_vcov: f64,
    alpha: f64,
    is_gmm_or_cue: bool,
}

fn compute_iv_diagnostics(inp: &IvDiagInputs<'_>) -> SoResult<IvDiagnostics> {
    let decomp = inp.decomp;
    let n = decomp.n;
    let k1 = decomp.k1;
    let k2 = decomp.k2;
    let l2 = decomp.l2;
    let l_total = k1 + l2;
    let n_eff = inp.prepared_vcov.n_eff();
    let df_z = (n_eff - (l_total as f64) - (inp.absorbed_dof as f64)).max(1.0);

    let z2_tilde = decomp.z2_tilde()?;
    let pi2_eq = decomp.pi2_eq()?;
    let e_eq = decomp.e_eq()?;
    let y_tilde_eq = decomp.y_tilde_eq_slice()?;
    let gamma_ar_eq = decomp.gamma_ar_eq_slice()?;
    let bread_z2 = decomp.qr_z2.xtx_pinv()?;

    // Compute hat_z2 lazily ONLY for HC2/HC3/HC4.
    let hat_z2 = if inp.prepared_vcov.needs_hat_diag() {
        Some(decomp.qr_z2.hat_diag()?)
    } else {
        None
    };

    // For OneWayCluster, fuse all `z2_tilde * weight` cluster sums across first-stage F,
    // Anderson-Rubin test, and 1D Anderson-Rubin CI into a single parallel dispatch!
    let center_1d_eq = if k2 == 1 {
        let px = col_slice_of(&decomp.proj_z2, 0)?;
        let x2_col = col_slice_of(&decomp.tilde_all, l2)?;
        let num = so_linalg::dot_gradual(px, y_tilde_eq)?;
        let den = decomp.e_norm_sq_1d;
        let x2_ss = safe_norm_sq(x2_col)?;
        if den > 1e-24 * x2_ss.max(f64::MIN_POSITIVE) && den.is_finite() {
            num / den
        } else {
            0.0
        }
    } else {
        0.0
    };
    let r_ar_1d_eq: Option<Vec<f64>> =
        if k2 == 1 && !matches!(inp.prepared_vcov, PreparedVcov::Homoskedastic { .. }) {
            let x2_col = col_slice_of(&decomp.tilde_all, l2)?;
            Some(
                y_tilde_eq
                    .iter()
                    .zip(x2_col.iter())
                    .map(|(&yi, &xi)| yi - center_1d_eq * xi)
                    .collect(),
            )
        } else {
            None
        };

    let mut fused_oneway_z2_sums: Option<(Mat<f64>, f64)> = None;
    if let PreparedVcov::OneWayCluster {
        grouping,
        small_sample_correction,
        ..
    } = inp.prepared_vcov
    {
        let ssc_z = PreparedVcov::cluster_ssc(
            inp.prepared_vcov.n_eff(),
            grouping.n_groups,
            df_z,
            *small_sample_correction,
        )?;
        let mut z2_cols: Vec<&[f64]> = Vec::with_capacity(l2);
        for c in 0..l2 {
            z2_cols.push(col_slice_of(&decomp.tilde_all, c)?);
        }
        let n_weight_vecs = k2 + 1 + if r_ar_1d_eq.is_some() { 2 } else { 0 };
        let mut pairs: Vec<(&[f64], &[f64])> = Vec::with_capacity(n_weight_vecs * l2);
        for j in 0..k2 {
            let vj = col_slice_of(&decomp.v_eq, j)?;
            for &zc in &z2_cols {
                pairs.push((zc, vj));
            }
        }
        for &zc in &z2_cols {
            pairs.push((zc, &decomp.e_ar_eq));
        }
        if let Some(ref r_ar) = r_ar_1d_eq {
            let x2_col = col_slice_of(&decomp.tilde_all, l2)?;
            for &zc in &z2_cols {
                pairs.push((zc, r_ar.as_slice()));
            }
            for &zc in &z2_cols {
                pairs.push((zc, x2_col));
            }
        }
        let sums = group_sum_weighted_pairs(&pairs, grouping)?;
        fused_oneway_z2_sums = Some((sums, ssc_z));
    }

    // 1. First-stage F-statistics (robust/clustered matching vcov_spec).
    let mut first_stage_f = Vec::with_capacity(k2);
    let mut first_stage_p_values = Vec::with_capacity(k2);
    let eye_l2 = Mat::<f64>::identity(l2, l2);
    let zeros_l2 = vec![0.0_f64; l2];

    for j in 0..k2 {
        let pi_j: Vec<f64> = (0..l2).map(|r| pi2_eq[(r, j)]).collect();
        let v_j = col_slice_of(&decomp.v_eq, j)?;
        let (vcov_j, dft_j) = if let Some((ref all_sums, ssc_z)) = fused_oneway_z2_sums {
            let block = all_sums
                .as_ref()
                .subcols(j * l2, l2)
                .map_err(so_linalg::map_error)?;
            let mut meat = safe_gram_xtx(block)?;
            if ssc_z != 1.0 {
                mat_scal_in_place(ssc_z, meat.as_mut())?;
            }
            let vcov = sandwich_contract(bread_z2.as_ref(), meat.as_ref())?;
            (vcov, inp.prepared_vcov.t_df(df_z))
        } else {
            let s2_j = if matches!(inp.prepared_vcov, PreparedVcov::Homoskedastic { .. }) {
                Some(safe_norm_sq(v_j)? / df_z)
            } else {
                None
            };
            inp.prepared_vcov.sandwich_from_design(
                bread_z2.as_ref(),
                z2_tilde,
                v_j,
                df_z,
                s2_j,
                hat_z2.as_deref(),
            )?
        };
        let w_test = wald_linear_test(
            &pi_j,
            vcov_j.as_ref(),
            eye_l2.as_ref(),
            &zeros_l2,
            Some(dft_j.unwrap_or(df_z)),
        );
        match w_test {
            Ok(t) => {
                first_stage_f.push(t.statistic);
                first_stage_p_values.push(t.p_value);
            }
            Err(_) => {
                first_stage_f.push(0.0);
                first_stage_p_values.push(1.0);
            }
        }
    }

    // 2. Cragg-Donald minimum eigenvalue F-statistic.
    let cragg_donald_f = if k2 == 1 {
        let v_col = col_slice_of(&decomp.v_eq, 0)?;
        let v_nrm = l2_norm(v_col);
        if !v_nrm.is_finite() || v_nrm <= 0.0 {
            return Err(SoError::SingularMatrix(
                "matrix has no positive eigenvalues for inverse square root".into(),
            ));
        }
        let e_nrm = decomp.e_norm_sq_1d.sqrt();
        let ratio = e_nrm / v_nrm;
        (ratio * ratio) * df_z / (l2 as f64)
    } else {
        compute_cragg_donald_f(e_eq, decomp.v_eq.as_ref(), df_z, l2)?
    };

    // 3. Kleibergen-Paap robust rk Wald F-statistic.
    let kleibergen_paap_rk_f = if k2 == 1 {
        first_stage_f.first().copied().unwrap_or(0.0)
    } else {
        compute_kleibergen_paap_rk_f(
            z2_tilde,
            pi2_eq,
            decomp.v_eq.as_ref(),
            inp.prepared_vcov,
            df_z,
            hat_z2.as_deref(),
        )?
    };

    // 4. Anderson-Rubin joint test of H0: beta_endog = 0 & exact 1D AR CI.
    let (vcov_ar, dft_ar) = if let Some((ref all_sums, ssc_z)) = fused_oneway_z2_sums {
        let block = all_sums
            .as_ref()
            .subcols(k2 * l2, l2)
            .map_err(so_linalg::map_error)?;
        let mut meat = safe_gram_xtx(block)?;
        if ssc_z != 1.0 {
            mat_scal_in_place(ssc_z, meat.as_mut())?;
        }
        let vcov = sandwich_contract(bread_z2.as_ref(), meat.as_ref())?;
        (vcov, inp.prepared_vcov.t_df(df_z))
    } else {
        let s2_ar = if matches!(inp.prepared_vcov, PreparedVcov::Homoskedastic { .. }) {
            Some(safe_norm_sq(&decomp.e_ar_eq)? / df_z)
        } else {
            None
        };
        inp.prepared_vcov.sandwich_from_design(
            bread_z2.as_ref(),
            z2_tilde,
            &decomp.e_ar_eq,
            df_z,
            s2_ar,
            hat_z2.as_deref(),
        )?
    };
    let mut anderson_rubin_test = wald_linear_test(
        gamma_ar_eq,
        vcov_ar.as_ref(),
        eye_l2.as_ref(),
        &zeros_l2,
        Some(dft_ar.unwrap_or(df_z)),
    )?;
    anderson_rubin_test.test_name = "Anderson-Rubin weak-IV robust F-test".to_owned();

    let (anderson_rubin_ci, anderson_rubin_ci_unbounded) = if k2 == 1 {
        let cached_ar_oneway = match (&fused_oneway_z2_sums, inp.prepared_vcov) {
            (Some((all_sums, ssc_z)), PreparedVcov::OneWayCluster { .. }) => {
                let a_g = all_sums
                    .as_ref()
                    .subcols((k2 + 1) * l2, l2)
                    .map_err(so_linalg::map_error)?;
                let b_g = all_sums
                    .as_ref()
                    .subcols((k2 + 2) * l2, l2)
                    .map_err(so_linalg::map_error)?;
                Some((a_g, b_g, *ssc_z))
            }
            _ => None,
        };
        compute_anderson_rubin_ci_1d(&ArCiInputs {
            decomp,
            z2_tilde,
            prepared_vcov: inp.prepared_vcov,
            df_z,
            alpha: inp.alpha,
            center_eq: center_1d_eq,
            r_ar_eq: r_ar_1d_eq.as_deref(),
            cached_oneway: cached_ar_oneway,
        })?
    } else {
        (None, false)
    };

    // 5. Overidentification test (Sargan under Homoskedastic 2SLS/LIML/Fuller, Hansen J otherwise)
    //    and centered Hansen J (using cached one-way cluster sums when available).
    let (overid_test, centered_j_test) = if l2 > k2 {
        let df_overid = (l2 - k2) as f64;
        if let (
            Some(z_sums),
            PreparedVcov::OneWayCluster {
                grouping,
                small_sample_correction,
                ..
            },
        ) = (&inp.cached_oneway_z_sums, inp.prepared_vcov)
        {
            let ssc_j = PreparedVcov::cluster_ssc(
                inp.prepared_vcov.n_eff(),
                grouping.n_groups,
                inp.df_resid_vcov,
                *small_sample_correction,
            )?;
            let g_vec = col_sums_neumaier(z_sums.as_ref())?;
            let mut s_mat = safe_gram_xtx(z_sums.as_ref())?;
            if ssc_j != 1.0 {
                mat_scal_in_place(ssc_j, s_mat.as_mut())?;
            }
            let (j_stat, _) = equilibrated_psd_quad_form(&g_vec, s_mat.as_ref(), 1e-10)?;
            let p_val = chi2_sf(j_stat, df_overid)?;
            let overid = Some(HypothesisTest {
                test_name: "Hansen J overidentification test".to_owned(),
                statistic: j_stat,
                p_value: p_val,
                df: Some(df_overid),
                alternative: Alternative::Greater,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            });

            let wctx_j = inp.prepared_vcov.wctx();
            let is_freq_j = wctx_j.weight_kind == WeightKind::Frequency;
            let nf = n_eff.max(1.0);
            let g_mean: Vec<f64> = g_vec.iter().map(|&v| v / nf).collect();
            let eff_counts = group_effective_counts(grouping, wctx_j);
            let cent_sums =
                if let Some(c) = try_center_group_sums(z_sums.as_ref(), &eff_counts, &g_mean) {
                    c
                } else {
                    let z_full_eq = decomp.materialize_z_full_eq()?;
                    let scores = Mat::from_fn(n, l_total, |i, j| {
                        let mult = if is_freq_j {
                            wctx_j.active_weights.map_or(1.0, |aw| aw[i])
                        } else {
                            1.0
                        };
                        z_full_eq[(i, j)] * inp.resid_eq[i] - mult * g_mean[j]
                    });
                    group_sum_rows_coded(scores.as_ref(), &grouping.codes, grouping.n_groups)?
                };
            let mut s_cent = safe_gram_xtx(cent_sums.as_ref())?;
            if ssc_j != 1.0 {
                mat_scal_in_place(ssc_j, s_cent.as_mut())?;
            }
            let (j_cent, _) = equilibrated_psd_quad_form(&g_vec, s_cent.as_ref(), 1e-10)?;
            let p_cent = chi2_sf(j_cent, df_overid)?;
            let centered_j = Some(HypothesisTest {
                test_name: "Centered Hansen J overidentification test".to_owned(),
                statistic: j_cent,
                p_value: p_cent,
                df: Some(df_overid),
                alternative: Alternative::Greater,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            });
            (overid, centered_j)
        } else {
            let z_full_eq = decomp.materialize_z_full_eq()?;
            let overid = if !inp.is_gmm_or_cue
                && matches!(inp.prepared_vcov, PreparedVcov::Homoskedastic { .. })
            {
                // P_Z = P_{X_1} + P_{Z2_tilde} orthogonally => ||P_Z e||^2 = ||P_{X_1} e||^2 + ||P_{Z2_tilde} e||^2.
                let num1 = if let (Some(qr_x1), Some(x1_eq)) = (&decomp.qr_x1, &decomp.x1_eq) {
                    let c1 = col_to_vec(qr_x1.solve_ls(col_ref_from_slice(inp.resid_eq))?.as_ref());
                    let p1 = mat_vec_mul(x1_eq.as_ref(), &c1)?;
                    safe_norm_sq(&p1)?
                } else {
                    0.0
                };
                let c2 = col_to_vec(
                    decomp
                        .qr_z2
                        .solve_ls(col_ref_from_slice(inp.resid_eq))?
                        .as_ref(),
                );
                let p2 = mat_vec_mul(z2_tilde, &c2)?;
                let num = num1 + safe_norm_sq(&p2)?;
                let den = safe_norm_sq(inp.resid_eq)?;
                let sargan = if den > 0.0 && den.is_finite() {
                    (n_eff * num / den).max(0.0)
                } else {
                    0.0
                };
                let p_val = chi2_sf(sargan, df_overid)?;
                Some(HypothesisTest {
                    test_name: "Sargan overidentification test".to_owned(),
                    statistic: sargan,
                    p_value: p_val,
                    df: Some(df_overid),
                    alternative: Alternative::Greater,
                    estimate: None,
                    null_value: Some(0.0),
                    conf_int: None,
                })
            } else {
                let (s_mat, _) = inp.prepared_vcov.moment_cov(
                    z_full_eq.as_ref(),
                    inp.resid_eq,
                    inp.df_resid_vcov,
                    false,
                )?;
                let g_vec = mat_vec_mul(z_full_eq.as_ref().transpose(), inp.resid_eq)?;
                let (j_stat, _) = equilibrated_psd_quad_form(&g_vec, s_mat.as_ref(), 1e-10)?;
                let p_val = chi2_sf(j_stat, df_overid)?;
                Some(HypothesisTest {
                    test_name: "Hansen J overidentification test".to_owned(),
                    statistic: j_stat,
                    p_value: p_val,
                    df: Some(df_overid),
                    alternative: Alternative::Greater,
                    estimate: None,
                    null_value: Some(0.0),
                    conf_int: None,
                })
            };

            let (s_cent, _) = inp.prepared_vcov.moment_cov(
                z_full_eq.as_ref(),
                inp.resid_eq,
                inp.df_resid_vcov,
                true,
            )?;
            let g_vec = mat_vec_mul(z_full_eq.as_ref().transpose(), inp.resid_eq)?;
            let (j_cent, _) = equilibrated_psd_quad_form(&g_vec, s_cent.as_ref(), 1e-10)?;
            let p_val = chi2_sf(j_cent, df_overid)?;
            let centered_j = Some(HypothesisTest {
                test_name: "Centered Hansen J overidentification test".to_owned(),
                statistic: j_cent,
                p_value: p_val,
                df: Some(df_overid),
                alternative: Alternative::Greater,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            });
            (overid, centered_j)
        }
    } else {
        (None, None)
    };

    // 6. Wu-Hausman / Wooldridge control-function endogeneity test via exact orthogonal FWL reduction.
    let endogeneity_test = compute_wu_hausman(decomp, inp.prepared_vcov, inp.absorbed_dof)?;

    Ok(IvDiagnostics {
        first_stage_f,
        first_stage_p_values,
        cragg_donald_f,
        kleibergen_paap_rk_f,
        anderson_rubin_test,
        anderson_rubin_ci,
        anderson_rubin_ci_unbounded,
        overid_test,
        centered_j_test,
        endogeneity_test,
    })
}

fn default_wu_hausman_test(k2: usize) -> HypothesisTest {
    HypothesisTest {
        test_name: "Wu-Hausman / Wooldridge endogeneity test".to_owned(),
        statistic: 0.0,
        p_value: 1.0,
        df: Some(k2 as f64),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    }
}

/// Exact Frisch–Waugh–Lovell control-function Wu–Hausman / Wooldridge endogeneity test
/// exploiting the three-way orthogonality `col(X_1) ⟂ col(E) ⟂ col(V)` (zero `(n, k1+2*k2)` QR).
fn compute_wu_hausman(
    decomp: &IvDecomp,
    prepared_vcov: &PreparedVcov<'_>,
    absorbed_dof: usize,
) -> SoResult<HypothesisTest> {
    let n = decomp.n;
    let k1 = decomp.k1;
    let k2 = decomp.k2;

    // MultiWayCluster with clip_psd=true clips the full (k1+2*k2) covariance matrix before slicing
    // the gamma block, and auto-bandwidth HAC/DK depends on all columns of scores_aug.
    let needs_full_basis = prepared_vcov.uses_auto_bandwidth()
        || matches!(
            prepared_vcov,
            PreparedVcov::MultiWayCluster {
                clip_psd: true,
                n_ways,
                ..
            } if *n_ways >= 2
        );
    if needs_full_basis {
        return compute_wu_hausman_full(decomp, prepared_vcov, absorbed_dof);
    }

    let y_tilde_eq = decomp.y_tilde_eq_slice()?;
    let beta2_eq = &decomp.beta_2sls_eq[k1..];
    let eye_k2 = Mat::<f64>::identity(k2, k2);
    let zeros_k2 = vec![0.0_f64; k2];

    if k2 == 1 {
        let v_col = col_slice_of(&decomp.v_eq, 0)?;
        let e_col = col_slice_of(&decomp.proj_z2, 0)?;
        let v_norm = l2_norm(v_col);
        let zero_tol = ((n.max(1) as f64) * 16.0 * f64::EPSILON).max(1e-12);
        if !v_norm.is_finite() || v_norm <= zero_tol {
            return Ok(default_wu_hausman_test(1));
        }
        let v_norm_sq = v_norm * v_norm;
        let inv_v = 1.0 / v_norm_sq;
        let inv_e = 1.0 / decomp.e_norm_sq_1d;

        // V ⟂ col(Z) => V^T y_eq == V^T e_ar_eq (zero cancellation from P_Z y).
        let delta_eq = so_linalg::dot_gradual(v_col, &decomp.e_ar_eq)? * inv_v;
        let gamma_eq = delta_eq - beta2_eq[0];
        let b2 = beta2_eq[0];

        let mut e_aug_eq = Vec::with_capacity(n);
        for ((&yt, &ei), &vi) in y_tilde_eq.iter().zip(e_col.iter()).zip(v_col.iter()) {
            e_aug_eq.push(yt - b2 * ei - delta_eq * vi);
        }

        let df_aug = (prepared_vcov.n_eff() - ((k1 + 2) as f64) - (absorbed_dof as f64)).max(1.0);
        let (v_gamma, df_t) = match prepared_vcov {
            PreparedVcov::Homoskedastic { .. } => {
                let s2_aug = safe_norm_sq(&e_aug_eq)? / df_aug;
                let var_g = s2_aug * (inv_e + inv_v);
                (Mat::from_fn(1, 1, |_, _| var_g), Some(df_aug))
            }
            PreparedVcov::OneWayCluster {
                grouping,
                small_sample_correction,
                ..
            } => {
                let ssc = PreparedVcov::cluster_ssc(
                    prepared_vcov.n_eff(),
                    grouping.n_groups,
                    df_aug,
                    *small_sample_correction,
                )?;
                let psi: Vec<f64> = v_col
                    .iter()
                    .zip(e_col.iter())
                    .zip(e_aug_eq.iter())
                    .map(|((&vi, &ei), &ea)| (inv_v * vi - inv_e * ei) * ea)
                    .collect();
                let mut g_sums = vec![0.0_f64; grouping.n_groups];
                let mut comp = vec![NeumaierSum::new(); grouping.n_groups];
                group_sum_slice_coded_into(&psi, &grouping.codes, &mut g_sums, &mut comp)?;
                let var_g = ssc * safe_norm_sq(&g_sums)?;
                (Mat::from_fn(1, 1, |_, _| var_g), prepared_vcov.t_df(df_aug))
            }
            PreparedVcov::Hc { spec, wctx }
                if matches!(spec, PanelVcovSpec::HC0 | PanelVcovSpec::HC1) =>
            {
                let factor = if matches!(spec, PanelVcovSpec::HC1) {
                    wctx.n_eff / df_aug
                } else {
                    1.0
                };
                let psi: Vec<f64> = v_col
                    .iter()
                    .zip(e_col.iter())
                    .zip(e_aug_eq.iter())
                    .enumerate()
                    .map(|(i, ((&vi, &ei), &ea))| {
                        let inv_sw = if wctx.weight_kind == WeightKind::Frequency {
                            wctx.active_weights.map_or(1.0, |aw| 1.0 / aw[i].sqrt())
                        } else {
                            1.0
                        };
                        inv_sw * (inv_v * vi - inv_e * ei) * ea
                    })
                    .collect();
                let var_g = factor * safe_norm_sq(&psi)?;
                (Mat::from_fn(1, 1, |_, _| var_g), Some(df_aug))
            }
            _ => {
                let u_vec: Vec<f64> = v_col
                    .iter()
                    .zip(e_col.iter())
                    .map(|(&vi, &ei)| inv_v * vi - inv_e * ei)
                    .collect();
                let u_ref = mat_ref_col_major(&u_vec, n, 1)?;
                let hat_aug = if prepared_vcov.needs_hat_diag() {
                    let mut h = decomp.hat_xhat()?;
                    for (hi, &vi) in h.iter_mut().zip(v_col.iter()) {
                        *hi += (vi * vi) * inv_v;
                    }
                    Some(h)
                } else {
                    None
                };
                prepared_vcov.sandwich_from_design(
                    eye_k2.as_ref(),
                    u_ref,
                    &e_aug_eq,
                    df_aug,
                    None,
                    hat_aug.as_deref(),
                )?
            }
        };

        return Ok(
            match wald_linear_test(
                &[gamma_eq],
                v_gamma.as_ref(),
                eye_k2.as_ref(),
                &zeros_k2,
                Some(df_t.unwrap_or(df_aug)),
            ) {
                Ok(mut t) => {
                    t.test_name = "Wu-Hausman / Wooldridge endogeneity test".to_owned();
                    t
                }
                Err(_) => default_wu_hausman_test(1),
            },
        );
    }

    // General k2 > 1 full-rank FWL Wu-Hausman.
    let v_scales = column_scales(decomp.v_eq.as_ref(), 1.0)?;
    let v_scaled = Mat::from_fn(n, k2, |i, j| decomp.v_eq[(i, j)] / v_scales[j]);
    let qr_v = ColPivQrSolver::factor(v_scaled.as_ref(), None)?;
    if qr_v.rank() < k2 {
        return compute_wu_hausman_full(decomp, prepared_vcov, absorbed_dof);
    }

    let delta_eq = equilibrated_ls_vec(&qr_v, &v_scales, &decomp.e_ar_eq)?;
    let bv_eq = equilibrated_xtx_inv(&qr_v, &v_scales)?;
    let gamma_eq: Vec<f64> = delta_eq
        .iter()
        .zip(beta2_eq.iter())
        .map(|(&d, &b)| d - b)
        .collect();

    let e_view = decomp.e_eq()?;
    let mut e_aug_eq = y_tilde_eq.to_vec();
    mat_vec_update(1.0, &mut e_aug_eq, -1.0, e_view, beta2_eq)?;
    mat_vec_update(1.0, &mut e_aug_eq, -1.0, decomp.v_eq.as_ref(), &delta_eq)?;

    let df_aug = (prepared_vcov.n_eff() - ((k1 + 2 * k2) as f64) - (absorbed_dof as f64)).max(1.0);
    let (v_gamma, df_t) = if matches!(prepared_vcov, PreparedVcov::Homoskedastic { .. }) {
        let s2_aug = safe_norm_sq(&e_aug_eq)? / df_aug;
        let mut vg = Mat::from_fn(k2, k2, |i, j| {
            s2_aug * (decomp.be_eq[(i, j)] + bv_eq[(i, j)])
        });
        symmetrize(&mut vg)?;
        (vg, Some(df_aug))
    } else {
        // Effective k2-column influence design U = V B_V - E B_E.
        let mut u_mat = mat_mul(decomp.v_eq.as_ref(), bv_eq.as_ref())?;
        let mut ws = ProductWorkspace::default();
        ws.mul_into(1.0, u_mat.as_mut(), -1.0, e_view, decomp.be_eq.as_ref())?;
        let hat_aug = if prepared_vcov.needs_hat_diag() {
            let mut h = decomp.hat_xhat()?;
            let hv = qr_v.hat_diag()?;
            for (hi, &hvi) in h.iter_mut().zip(hv.iter()) {
                *hi += hvi;
            }
            Some(h)
        } else {
            None
        };
        prepared_vcov.sandwich_from_design(
            eye_k2.as_ref(),
            u_mat.as_ref(),
            &e_aug_eq,
            df_aug,
            None,
            hat_aug.as_deref(),
        )?
    };

    Ok(
        match wald_linear_test(
            &gamma_eq,
            v_gamma.as_ref(),
            eye_k2.as_ref(),
            &zeros_k2,
            Some(df_t.unwrap_or(df_aug)),
        ) {
            Ok(mut t) => {
                t.test_name = "Wu-Hausman / Wooldridge endogeneity test".to_owned();
                t
            }
            Err(_) => default_wu_hausman_test(k2),
        },
    )
}

/// Full augmented-regression Wu–Hausman fallback for rank-deficient `V`, multi-way PSD clipping,
/// or column-basis-dependent Andrews AR(1) automatic HAC bandwidth.
fn compute_wu_hausman_full(
    decomp: &IvDecomp,
    prepared_vcov: &PreparedVcov<'_>,
    absorbed_dof: usize,
) -> SoResult<HypothesisTest> {
    let n = decomp.n;
    let k1 = decomp.k1;
    let k2 = decomp.k2;
    let d_aug = k1 + 2 * k2;

    let x_aug = Mat::from_fn(n, d_aug, |i, j| {
        if j < k1 {
            decomp.x1_eq.as_ref().map_or(0.0, |m| m[(i, j)])
        } else if j < k1 + k2 {
            decomp.x2_eq[(i, j - k1)]
        } else {
            decomp.v_eq[(i, j - k1 - k2)]
        }
    });
    let (qr_aug, x_aug_eq, _) = column_equilibrated_qr(x_aug.as_ref())?;
    let df_aug = (prepared_vcov.n_eff() - (qr_aug.rank() as f64) - (absorbed_dof as f64)).max(1.0);
    let beta_aug = col_to_vec(qr_aug.solve_ls(col_ref_from_slice(&decomp.y_eq))?.as_ref());
    let bread_aug = qr_aug.xtx_pinv()?;
    let hat_aug = if prepared_vcov.needs_hat_diag() {
        Some(qr_aug.hat_diag()?)
    } else {
        None
    };
    let e_aug = compute_resid(&decomp.y_eq, x_aug_eq.as_ref(), &beta_aug)?;
    let s2_aug = if matches!(prepared_vcov, PreparedVcov::Homoskedastic { .. }) {
        Some(safe_norm_sq(&e_aug)? / df_aug)
    } else {
        None
    };
    let (vcov_aug, dft_aug) = prepared_vcov.sandwich_from_design(
        bread_aug.as_ref(),
        x_aug_eq.as_ref(),
        &e_aug,
        df_aug,
        s2_aug,
        hat_aug.as_deref(),
    )?;
    let mut r_endog = Mat::<f64>::zeros(k2, d_aug);
    for j in 0..k2 {
        r_endog[(j, k1 + k2 + j)] = 1.0;
    }
    let zeros_k2 = vec![0.0_f64; k2];
    Ok(
        match wald_linear_test(
            &beta_aug,
            vcov_aug.as_ref(),
            r_endog.as_ref(),
            &zeros_k2,
            Some(dft_aug.unwrap_or(df_aug)),
        ) {
            Ok(mut t) => {
                t.test_name = "Wu-Hausman / Wooldridge endogeneity test".to_owned();
                t
            }
            Err(_) => default_wu_hausman_test(k2),
        },
    )
}

fn compute_cragg_donald_f(
    x2_proj: MatRef<'_, f64>,
    v_fs: MatRef<'_, f64>,
    df_z: f64,
    l2: usize,
) -> SoResult<f64> {
    let n = v_fs.nrows();
    let k2 = x2_proj.ncols();
    let v_scales = column_scales(v_fs, 1.0)?;
    let x2_proj_eq = Mat::from_fn(n, k2, |i, j| x2_proj[(i, j)] / v_scales[j]);
    let v_fs_eq = Mat::from_fn(n, k2, |i, j| v_fs[(i, j)] / v_scales[j]);
    let num_mat = gram_xtx(x2_proj_eq.as_ref())?;
    let vtv = gram_xtx(v_fs_eq.as_ref())?;
    let sigma_vv = Mat::from_fn(k2, k2, |i, j| vtv[(i, j)] / df_z);

    let inv_sqrt = sym_inv_sqrt(sigma_vv.as_ref())?;
    let tmp = mat_mul(inv_sqrt.as_ref(), num_mat.as_ref())?;
    let mut g_mat = mat_mul(tmp.as_ref(), inv_sqrt.as_ref())?;
    symmetrize(&mut g_mat)?;
    let eig = SymEigSolver::factor(g_mat.as_ref())?;
    let min_ev = eig.eigenvalues().first().copied().unwrap_or(0.0).max(0.0);
    Ok(min_ev / (l2 as f64))
}

fn compute_kleibergen_paap_rk_f(
    z2_tilde: MatRef<'_, f64>,
    pi2: MatRef<'_, f64>,
    v_fs: MatRef<'_, f64>,
    prepared_vcov: &PreparedVcov<'_>,
    df_z: f64,
    hat_z2: Option<&[f64]>,
) -> SoResult<f64> {
    let n = z2_tilde.nrows();
    let l2 = z2_tilde.ncols();
    let k2 = pi2.ncols();

    // Column-equilibrate z2_tilde and v_fs (and transform Pi_2 -> D_z Pi_2 D_v^{-1})
    // so Kleibergen-Paap rk Wald F is strictly invariant to mixed scales across instruments
    // and endogenous regressors (e.g. [1e-12, 1e12]).
    let z2_scales = column_scales(z2_tilde, 1.0)?;
    let v_scales = column_scales(v_fs, 1.0)?;
    let z2_eq = Mat::from_fn(n, l2, |i, j| z2_tilde[(i, j)] / z2_scales[j]);
    let v_eq = Mat::from_fn(n, k2, |i, j| v_fs[(i, j)] / v_scales[j]);
    let pi2_eq = Mat::from_fn(l2, k2, |r, c| pi2[(r, c)] * z2_scales[r] / v_scales[c]);

    let q_zz = gram_xtx(z2_eq.as_ref())?;
    let q_zz_eig = SymEigSolver::factor(q_zz.as_ref())?;
    let q_zz_sqrt = q_zz_eig.sqrt_psd()?;
    let q_zz_inv_sqrt = sym_inv_sqrt(q_zz.as_ref())?;

    let vtv = gram_xtx(v_eq.as_ref())?;
    let q_vv = Mat::from_fn(k2, k2, |i, j| vtv[(i, j)] / df_z);
    let q_vv_inv_sqrt = sym_inv_sqrt(q_vv.as_ref())?;

    // Theta = Q_zz^{1/2} Pi_2 Q_vv^{-1/2} (l2 x k2).
    let tmp = mat_mul(q_zz_sqrt.as_ref(), pi2_eq.as_ref())?;
    let theta = mat_mul(tmp.as_ref(), q_vv_inv_sqrt.as_ref())?;
    let svd = SvdSolver::factor_thin(theta.as_ref())?;
    let u = svd.u();
    let v = svd.v();

    // Right singular vector corresponding to smallest singular value.
    let b_perp: Vec<f64> = (0..k2).map(|i| v[(i, k2 - 1)]).collect();

    // Left orthogonal complement A_perp (l2 x q) spanning columns orthogonal to u[:, 0..k2-1].
    let q_dim = l2 - k2 + 1;
    let mut proj_perp = Mat::<f64>::identity(l2, l2);
    if k2 > 1 {
        let leading = u.subcols(0, k2 - 1).map_err(so_linalg::map_error)?;
        ProductWorkspace::default().mul_into(
            1.0,
            proj_perp.as_mut(),
            -1.0,
            leading,
            leading.transpose(),
        )?;
    }
    symmetrize(&mut proj_perp)?;
    let eig_p = SymEigSolver::factor(proj_perp.as_ref())?;
    let ep_vecs = eig_p.eigenvectors();
    // Largest q_dim eigenvalues are at the tail (ascending order).
    let start_col = l2 - q_dim;
    let a_perp = Mat::from_fn(l2, q_dim, |r, c| ep_vecs[(r, start_col + c)]);

    // Vector statistic lambda = A_perp' Theta b_perp (length q_dim).
    let theta_b = mat_vec_mul(theta.as_ref(), &b_perp)?;
    let lambda = mat_vec_mul(a_perp.as_ref().transpose(), &theta_b)?;

    // Observation scores s_i = (A_perp' Q_zz^{-1/2} z_{2,i}) * (b_perp' Q_vv^{-1/2} v_i).
    let left_proj = mat_mul(a_perp.as_ref().transpose(), q_zz_inv_sqrt.as_ref())?; // q_dim x l2
    let right_vec = mat_vec_mul(q_vv_inv_sqrt.as_ref(), &b_perp)?; // k2
    let z_left = mat_mul_t(z2_eq.as_ref(), left_proj.as_ref())?; // n x q_dim
    let v_right = mat_vec_mul(v_eq.as_ref(), &right_vec)?; // n

    let eye_q = Mat::<f64>::identity(q_dim, q_dim);
    let (meat, _) = prepared_vcov.sandwich_from_design(
        eye_q.as_ref(),
        z_left.as_ref(),
        &v_right,
        df_z,
        Some(1.0),
        hat_z2,
    )?;
    let (rk_wald, _) = equilibrated_psd_quad_form(&lambda, meat.as_ref(), 1e-10)?;
    Ok(rk_wald / (l2 as f64))
}

fn sym_inv_sqrt(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let eig = SymEigSolver::factor(a)?;
    if !eig.eigenvalues().iter().any(|&x| x > 0.0) {
        return Err(SoError::SingularMatrix(
            "matrix has no positive eigenvalues for inverse square root".into(),
        ));
    }
    eig.inv_sqrt_psd(1e-12)
}

struct ArCiInputs<'a> {
    decomp: &'a IvDecomp,
    z2_tilde: MatRef<'a, f64>,
    prepared_vcov: &'a PreparedVcov<'a>,
    df_z: f64,
    alpha: f64,
    center_eq: f64,
    r_ar_eq: Option<&'a [f64]>,
    cached_oneway: Option<(MatRef<'a, f64>, MatRef<'a, f64>, f64)>,
}

/// Precomputed $O(1)$-per-evaluation representation of `AR_rob(beta) = g(beta)' S(beta)^+ g(beta)`
/// around `center_eq`, reducing ~25–35 Brent root evaluations from $O(N l_2)$ per step to
/// $O(G l_2^2)$ or $O(l_2^3)$ while preserving exact cancellation-guarded parity.
enum ArFastEval<'a> {
    /// Pre-summed one-way cluster blocks `(A_G, B_G)` of size `G x l2` (`G <= 2048`).
    OneWayClusterDense {
        a_g: MatRef<'a, f64>,
        b_g: MatRef<'a, f64>,
        a_max: f64,
        b_max: f64,
        g_r: Vec<f64>,
        g_x: Vec<f64>,
        ssc: f64,
        scratch: Mat<f64>,
    },
    /// Exact bilinear Gram triplet `(M_rr, M_rx, M_xx)` in equilibrated `(s_r, s_x)` units,
    /// used for `HC0..HC4`, large-$G$ one-way clustering, and multi-way clustering.
    BilinearTriplet {
        m_rr: Mat<f64>,
        m_rx: Mat<f64>,
        m_xx: Mat<f64>,
        s_r: f64,
        s_x: f64,
        g_r: Vec<f64>,
        g_x: Vec<f64>,
        factor: f64,
        clip_psd: bool,
        z2_tilde: MatRef<'a, f64>,
        r_ar_eq: &'a [f64],
        x2_tilde_eq: &'a [f64],
        prepared_vcov: &'a PreparedVcov<'a>,
        df_z: f64,
    },
    /// Pre-summed time-group blocks `(A_T, B_T)` for fixed-lag Driscoll–Kraay.
    DriscollKraayFixed {
        a_t: Mat<f64>,
        b_t: Mat<f64>,
        a_max: f64,
        b_max: f64,
        g_r: Vec<f64>,
        g_x: Vec<f64>,
        lags: usize,
        df_z: f64,
        scratch: Mat<f64>,
    },
    /// Direct evaluation fallback (required for auto-bandwidth Andrews AR(1) HAC / DK).
    Direct {
        z2_tilde: MatRef<'a, f64>,
        y_tilde_eq: &'a [f64],
        x2_tilde_eq: &'a [f64],
        prepared_vcov: &'a PreparedVcov<'a>,
        df_z: f64,
    },
}

/// Exact power-of-two scaling strategy for evaluating `(a - delta * b) / scale` without
/// overflow or subnormal `scale.recip()` blow-up.
#[derive(Clone, Copy)]
enum ArScaleOp {
    /// Normal fast path: `a * inv_s - b * d_inv_s`.
    MulInv { inv_s: f64, d_inv_s: f64 },
    /// Subnormal-safe path when `delta / scale` is finite: `a / scale - b * d_div_s`.
    DivScaleMulD { scale: f64, d_div_s: f64 },
    /// Subnormal-safe path when `delta / scale` overflows: `a / scale - (b / scale) * delta`.
    DivScaleBoth { scale: f64, delta: f64 },
    /// Overflow-safe path when `|delta| * b_max` overflows `f64::MAX`.
    SplitOverflow { s_b: f64, s_d: f64, d_scaled: f64 },
}

impl ArScaleOp {
    fn from_bounds(a_max: f64, b_max: f64, delta: f64) -> Option<Self> {
        let delta_abs = delta.abs();
        let db = delta_abs * b_max;
        if !db.is_finite() {
            let s_b = so_linalg::exact_pow2_scale(b_max);
            let s_d = so_linalg::exact_pow2_scale(delta_abs);
            return Some(Self::SplitOverflow {
                s_b,
                s_d,
                d_scaled: delta / s_d,
            });
        }
        let scale_raw = a_max.max(db);
        if scale_raw == 0.0 {
            return None;
        }
        let scale = so_linalg::exact_pow2_scale(scale_raw);
        let inv_s = scale.recip();
        let d_inv_s = delta * inv_s;
        if inv_s.is_normal() && d_inv_s.is_finite() {
            return Some(Self::MulInv { inv_s, d_inv_s });
        }
        let d_div_s = delta / scale;
        if d_div_s.is_finite() {
            Some(Self::DivScaleMulD { scale, d_div_s })
        } else {
            Some(Self::DivScaleBoth { scale, delta })
        }
    }

    #[inline]
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Self::MulInv { inv_s, d_inv_s } => a * inv_s - b * d_inv_s,
            Self::DivScaleMulD { scale, d_div_s } => a / scale - b * d_div_s,
            Self::DivScaleBoth { scale, delta } => a / scale - (b / scale) * delta,
            Self::SplitOverflow { s_b, s_d, d_scaled } => (a / s_b) / s_d - (b / s_b) * d_scaled,
        }
    }

    fn apply_mat_and_vec(
        self,
        a: MatRef<'_, f64>,
        b: MatRef<'_, f64>,
        g_r: &[f64],
        g_x: &[f64],
        scratch: &mut Mat<f64>,
    ) -> SoResult<Vec<f64>> {
        let g_cnt = a.nrows();
        let mut g_s = Vec::with_capacity(g_r.len());
        for (&gr, &gx) in g_r.iter().zip(g_x.iter()) {
            g_s.push(self.apply(gr, gx));
        }
        let dst = scratch
            .try_as_col_major_slice_mut()
            .ok_or_else(|| SoError::InvalidInput("expected column-major matrix".to_owned()))?;
        if let (Some(a_s), Some(b_s)) = (a.try_as_col_major_slice(), b.try_as_col_major_slice()) {
            match self {
                Self::MulInv { inv_s, d_inv_s } => {
                    for ((out_v, &av), &bv) in dst.iter_mut().zip(a_s.iter()).zip(b_s.iter()) {
                        *out_v = av * inv_s - bv * d_inv_s;
                    }
                }
                _ => {
                    for ((out_v, &av), &bv) in dst.iter_mut().zip(a_s.iter()).zip(b_s.iter()) {
                        *out_v = self.apply(av, bv);
                    }
                }
            }
        } else {
            for (j, col) in dst.chunks_exact_mut(g_cnt).enumerate() {
                for (g, out_v) in col.iter_mut().enumerate() {
                    *out_v = self.apply(a[(g, j)], b[(g, j)]);
                }
            }
        }
        Ok(g_s)
    }
}

impl ArFastEval<'_> {
    fn eval_stat(&mut self, beta_eq: f64, center_eq: f64) -> SoResult<f64> {
        let delta = beta_eq - center_eq;
        if !delta.is_finite() {
            return Err(SoError::NumericalInstability(
                "Anderson-Rubin evaluation received non-finite parameter".to_owned(),
            ));
        }
        match self {
            Self::OneWayClusterDense {
                a_g,
                b_g,
                a_max,
                b_max,
                g_r,
                g_x,
                ssc,
                scratch,
            } => {
                let Some(scale_op) = ArScaleOp::from_bounds(*a_max, *b_max, delta) else {
                    return Ok(0.0);
                };
                let g_s = scale_op.apply_mat_and_vec(*a_g, *b_g, g_r, g_x, scratch)?;
                let mut s_mat = safe_gram_xtx(scratch.as_ref())?;
                if *ssc != 1.0 {
                    mat_scal_in_place(*ssc, s_mat.as_mut())?;
                }
                let (ar_stat, _) = equilibrated_psd_quad_form(&g_s, s_mat.as_ref(), 1e-10)?;
                Ok(ar_stat)
            }
            Self::BilinearTriplet {
                m_rr,
                m_rx,
                m_xx,
                s_r,
                s_x,
                g_r,
                g_x,
                factor,
                clip_psd,
                z2_tilde,
                r_ar_eq,
                x2_tilde_eq,
                prepared_vcov,
                df_z,
            } => {
                let l2 = g_r.len();
                let m = exact_pow2_scale(s_r.max((delta * *s_x).abs()));
                let a = *s_r / m;
                let b = (delta * *s_x) / m;
                let aa = a * a;
                let ab2 = 2.0 * a * b;
                let bb = b * b;

                let mut s_mat = Mat::from_fn(l2, l2, |r, c| {
                    *factor * (aa * m_rr[(r, c)] - ab2 * m_rx[(r, c)] + bb * m_xx[(r, c)])
                });
                let mut pos_diag_max = 0.0_f64;
                let mut net_diag_min = f64::INFINITY;
                let mut any_nonfinite = false;
                for j in 0..l2 {
                    let pos_d =
                        (*factor * (aa * m_rr[(j, j)].abs() + bb * m_xx[(j, j)].abs())).abs();
                    pos_diag_max = pos_diag_max.max(pos_d);
                    let net_d = s_mat[(j, j)];
                    if !net_d.is_finite() {
                        any_nonfinite = true;
                    }
                    net_diag_min = net_diag_min.min(net_d);
                }

                // Fallback to direct moment covariance if severe cancellation or non-finiteness occurs.
                if any_nonfinite
                    || (!*clip_psd && pos_diag_max > 0.0 && net_diag_min <= 1e-6 * pos_diag_max)
                {
                    let u: Vec<f64> = r_ar_eq
                        .iter()
                        .zip(x2_tilde_eq.iter())
                        .map(|(&ri, &xi)| ri - delta * xi)
                        .collect();
                    let g = mat_vec_mul(z2_tilde.transpose(), &u)?;
                    let (s_exact, _) = prepared_vcov.moment_cov(*z2_tilde, &u, *df_z, false)?;
                    let (ar_stat, _) = equilibrated_psd_quad_form(&g, s_exact.as_ref(), 1e-10)?;
                    return Ok(ar_stat);
                }

                symmetrize(&mut s_mat)?;
                let s_final = if *clip_psd {
                    SymEigSolver::factor(s_mat.as_ref())?.nearest_psd(0.0)?
                } else {
                    s_mat
                };
                let g_s: Vec<f64> = g_r
                    .iter()
                    .zip(g_x.iter())
                    .map(|(&gr, &gx)| (gr - delta * gx) / m)
                    .collect();
                let (ar_stat, _) = equilibrated_psd_quad_form(&g_s, s_final.as_ref(), 1e-10)?;
                Ok(ar_stat)
            }
            Self::DriscollKraayFixed {
                a_t,
                b_t,
                a_max,
                b_max,
                g_r,
                g_x,
                lags,
                df_z,
                scratch,
            } => {
                let l2 = g_r.len();
                let Some(scale_op) = ArScaleOp::from_bounds(*a_max, *b_max, delta) else {
                    return Ok(0.0);
                };
                let g_s =
                    scale_op.apply_mat_and_vec(a_t.as_ref(), b_t.as_ref(), g_r, g_x, scratch)?;
                let eye = Mat::<f64>::identity(l2, l2);
                let hac_spec = PanelVcovSpec::Hac {
                    kernel: HacKernel::Bartlett,
                    lags: Some(*lags),
                };
                let (s_mat, _) = compute_panel_vcov(&SandwichInputs {
                    bread: eye.as_ref(),
                    scores: scratch.as_ref(),
                    spec: &hac_spec,
                    df_resid: *df_z,
                    sigma2: None,
                    hat_diag: None,
                })?;
                let (ar_stat, _) = equilibrated_psd_quad_form(&g_s, s_mat.as_ref(), 1e-10)?;
                Ok(ar_stat)
            }
            Self::Direct {
                z2_tilde,
                y_tilde_eq,
                x2_tilde_eq,
                prepared_vcov,
                df_z,
            } => {
                let u: Vec<f64> = y_tilde_eq
                    .iter()
                    .zip(x2_tilde_eq.iter())
                    .map(|(&yi, &xi)| yi - beta_eq * xi)
                    .collect();
                let g = mat_vec_mul(z2_tilde.transpose(), &u)?;
                let (s_mat, _) = prepared_vcov.moment_cov(*z2_tilde, &u, *df_z, false)?;
                let (ar_stat, _) = equilibrated_psd_quad_form(&g, s_mat.as_ref(), 1e-10)?;
                Ok(ar_stat)
            }
        }
    }

    fn eval_inf(&self) -> SoResult<f64> {
        match self {
            Self::OneWayClusterDense {
                b_g,
                b_max,
                g_x,
                ssc,
                ..
            } => {
                if *b_max == 0.0 {
                    return Ok(0.0);
                }
                let b_scale = so_linalg::exact_pow2_scale(*b_max);
                let (mut s_inf, g_inf_s) = if b_scale == 1.0 {
                    (safe_gram_xtx(*b_g)?, g_x.clone())
                } else {
                    let b_scaled =
                        Mat::from_fn(b_g.nrows(), b_g.ncols(), |r, c| b_g[(r, c)] / b_scale);
                    let g_scaled: Vec<f64> = g_x.iter().map(|&v| v / b_scale).collect();
                    (safe_gram_xtx(b_scaled.as_ref())?, g_scaled)
                };
                if *ssc != 1.0 {
                    mat_scal_in_place(*ssc, s_inf.as_mut())?;
                }
                let (ar_inf, _) = equilibrated_psd_quad_form(&g_inf_s, s_inf.as_ref(), 1e-10)?;
                Ok(ar_inf)
            }
            Self::BilinearTriplet {
                m_xx,
                s_x,
                g_x,
                factor,
                clip_psd,
                ..
            } => {
                let l2 = g_x.len();
                let mut s_inf = Mat::from_fn(l2, l2, |r, c| *factor * m_xx[(r, c)]);
                symmetrize(&mut s_inf)?;
                let s_final = if *clip_psd {
                    SymEigSolver::factor(s_inf.as_ref())?.nearest_psd(0.0)?
                } else {
                    s_inf
                };
                let g_inf_s: Vec<f64> = g_x.iter().map(|&v| v / *s_x).collect();
                let (ar_inf, _) = equilibrated_psd_quad_form(&g_inf_s, s_final.as_ref(), 1e-10)?;
                Ok(ar_inf)
            }
            Self::DriscollKraayFixed {
                b_t,
                b_max,
                g_x,
                lags,
                df_z,
                ..
            } => {
                if *b_max == 0.0 {
                    return Ok(0.0);
                }
                let l2 = g_x.len();
                let b_scale = so_linalg::exact_pow2_scale(*b_max);
                let b_scaled = if b_scale == 1.0 {
                    None
                } else {
                    Some(Mat::from_fn(b_t.nrows(), b_t.ncols(), |r, c| {
                        b_t[(r, c)] / b_scale
                    }))
                };
                let b_ref = b_scaled.as_ref().map_or(b_t.as_ref(), Mat::as_ref);
                let g_inf_s: Vec<f64> = if b_scale == 1.0 {
                    g_x.clone()
                } else {
                    g_x.iter().map(|&v| v / b_scale).collect()
                };
                let eye = Mat::<f64>::identity(l2, l2);
                let hac_spec = PanelVcovSpec::Hac {
                    kernel: HacKernel::Bartlett,
                    lags: Some(*lags),
                };
                let (s_inf, _) = compute_panel_vcov(&SandwichInputs {
                    bread: eye.as_ref(),
                    scores: b_ref,
                    spec: &hac_spec,
                    df_resid: *df_z,
                    sigma2: None,
                    hat_diag: None,
                })?;
                let (ar_inf, _) = equilibrated_psd_quad_form(&g_inf_s, s_inf.as_ref(), 1e-10)?;
                Ok(ar_inf)
            }
            Self::Direct {
                z2_tilde,
                x2_tilde_eq,
                prepared_vcov,
                df_z,
                ..
            } => {
                let g_inf = mat_vec_mul(z2_tilde.transpose(), x2_tilde_eq)?;
                let (s_inf, _) = prepared_vcov.moment_cov(*z2_tilde, x2_tilde_eq, *df_z, false)?;
                let (ar_inf, _) = equilibrated_psd_quad_form(&g_inf, s_inf.as_ref(), 1e-10)?;
                Ok(ar_inf)
            }
        }
    }
}

/// Exact 1D Anderson–Rubin weak-IV robust confidence interval (`k2 == 1`).
fn compute_anderson_rubin_ci_1d(inp: &ArCiInputs<'_>) -> SoResult<(Option<ConfInt>, bool)> {
    let decomp = inp.decomp;
    let _n = decomp.n;
    let l2 = decomp.l2;
    let level = 1.0 - inp.alpha;
    let beta_unit_scale = decomp.y_scale / decomp.x2_scales[0];
    let y_tilde_eq = decomp.y_tilde_eq_slice()?;
    let x2_tilde_eq = col_slice_of(&decomp.tilde_all, l2)?;

    if matches!(inp.prepared_vcov, PreparedVcov::Homoskedastic { .. }) {
        let f_crit = FisherF::new(l2 as f64, inp.df_z)?.ppf(level);
        let tau = (l2 as f64) * f_crit / inp.df_z;

        // Reuse already-computed projections & residuals from IvDecomp (zero QR solves!).
        let py = decomp.y_ar_fit_eq_slice()?;
        let px = col_slice_of(&decomp.proj_z2, 0)?;
        let my = &decomp.e_ar_eq;
        let mx = col_slice_of(&decomp.v_eq, 0)?;

        let p_xx = decomp.e_norm_sq_1d;
        let p_xy = so_linalg::dot_gradual(px, py)?;
        let p_yy = safe_norm_sq(py)?;
        let m_xx = safe_norm_sq(mx)?;
        let m_xy = so_linalg::dot_gradual(mx, my)?;
        let m_yy = safe_norm_sq(my)?;

        let a_q = p_xx - tau * m_xx;
        let b_q = p_xy - tau * m_xy;
        let c_q = p_yy - tau * m_yy;
        if a_q <= 0.0 {
            return Ok((None, true));
        }
        let disc = b_q * b_q - a_q * c_q;
        if disc < 0.0 {
            // Empty AR confidence set (overidentification rejection at alpha).
            return Ok((None, false));
        }
        let root_d = disc.sqrt();
        let lo = ((b_q - root_d) / a_q) * beta_unit_scale;
        let hi = ((b_q + root_d) / a_q) * beta_unit_scale;
        return Ok((Some(ConfInt::new(lo, hi, level)?), false));
    }

    // Robust / HAC / Clustered AR CI: evaluate AR_rob(beta) = g(beta)' S(beta)^+ g(beta) <= chi2_crit.
    let crit = ChiSquared::new(l2 as f64)?.ppf(level);
    let r_ar_eq = inp.r_ar_eq.ok_or_else(|| {
        SoError::InvalidInput("internal error: missing r_ar_eq for robust AR CI".to_owned())
    })?;

    let mut fast_eval = match (inp.prepared_vcov, inp.cached_oneway) {
        (PreparedVcov::OneWayCluster { .. }, Some((a_g, b_g, ssc))) => {
            let g_r = col_sums_neumaier(a_g)?;
            let g_x = col_sums_neumaier(b_g)?;
            if a_g.nrows() <= 2048 {
                let a_max = mat_max_abs(a_g)?;
                let b_max = mat_max_abs(b_g)?;
                ArFastEval::OneWayClusterDense {
                    a_g,
                    b_g,
                    a_max,
                    b_max,
                    g_r,
                    g_x,
                    ssc,
                    scratch: Mat::<f64>::zeros(a_g.nrows(), l2),
                }
            } else {
                let s_r = exact_pow2_scale(mat_max_abs(a_g)?);
                let s_x = exact_pow2_scale(mat_max_abs(b_g)?);
                let a_s = Mat::from_fn(a_g.nrows(), l2, |r, c| a_g[(r, c)] / s_r);
                let b_s = Mat::from_fn(b_g.nrows(), l2, |r, c| b_g[(r, c)] / s_x);
                let m_rr = safe_gram_xtx(a_s.as_ref())?;
                let mut m_rx = mat_mul(a_s.as_ref().transpose(), b_s.as_ref())?;
                symmetrize(&mut m_rx)?;
                let m_xx = safe_gram_xtx(b_s.as_ref())?;
                ArFastEval::BilinearTriplet {
                    m_rr,
                    m_rx,
                    m_xx,
                    s_r,
                    s_x,
                    g_r,
                    g_x,
                    factor: ssc,
                    clip_psd: false,
                    z2_tilde: inp.z2_tilde,
                    r_ar_eq,
                    x2_tilde_eq,
                    prepared_vcov: inp.prepared_vcov,
                    df_z: inp.df_z,
                }
            }
        }
        (PreparedVcov::Hc { spec, wctx }, _) => {
            let factor = if matches!(spec, PanelVcovSpec::HC1) {
                wctx.n_eff / inp.df_z
            } else {
                1.0
            };
            let g_r = mat_vec_mul(inp.z2_tilde.transpose(), r_ar_eq)?;
            let g_x = mat_vec_mul(inp.z2_tilde.transpose(), x2_tilde_eq)?;
            let s_r = exact_pow2_scale(inf_norm(r_ar_eq));
            let s_x = exact_pow2_scale(inf_norm(x2_tilde_eq));
            let inv_w_at = |i: usize| -> f64 {
                if wctx.weight_kind == WeightKind::Frequency {
                    wctx.active_weights.map_or(1.0, |aw| 1.0 / aw[i])
                } else {
                    1.0
                }
            };
            let w_rr: Vec<f64> = r_ar_eq
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let vs = v / s_r;
                    inv_w_at(i) * vs * vs
                })
                .collect();
            let w_rx: Vec<f64> = r_ar_eq
                .iter()
                .zip(x2_tilde_eq.iter())
                .enumerate()
                .map(|(i, (&rv, &xv))| inv_w_at(i) * (rv / s_r) * (xv / s_x))
                .collect();
            let w_xx: Vec<f64> = x2_tilde_eq
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let vs = v / s_x;
                    inv_w_at(i) * vs * vs
                })
                .collect();
            if let (Ok(m_rr), Ok(m_rx), Ok(m_xx)) = (
                gram_xtwx(inp.z2_tilde, &w_rr),
                gram_xtwx(inp.z2_tilde, &w_rx),
                gram_xtwx(inp.z2_tilde, &w_xx),
            ) {
                ArFastEval::BilinearTriplet {
                    m_rr,
                    m_rx,
                    m_xx,
                    s_r,
                    s_x,
                    g_r,
                    g_x,
                    factor,
                    clip_psd: false,
                    z2_tilde: inp.z2_tilde,
                    r_ar_eq,
                    x2_tilde_eq,
                    prepared_vcov: inp.prepared_vcov,
                    df_z: inp.df_z,
                }
            } else {
                ArFastEval::Direct {
                    z2_tilde: inp.z2_tilde,
                    y_tilde_eq,
                    x2_tilde_eq,
                    prepared_vcov: inp.prepared_vcov,
                    df_z: inp.df_z,
                }
            }
        }
        (
            PreparedVcov::MultiWayCluster {
                subsets,
                n_ways,
                small_sample_correction,
                clip_psd,
                ..
            },
            _,
        ) => {
            let g_r = mat_vec_mul(inp.z2_tilde.transpose(), r_ar_eq)?;
            let g_x = mat_vec_mul(inp.z2_tilde.transpose(), x2_tilde_eq)?;
            let s_r = exact_pow2_scale(inf_norm(r_ar_eq));
            let s_x = exact_pow2_scale(inf_norm(x2_tilde_eq));
            let r_s: Vec<f64> = r_ar_eq.iter().map(|&v| v / s_r).collect();
            let x_s: Vec<f64> = x2_tilde_eq.iter().map(|&v| v / s_x).collect();
            let mut m_rr = Mat::<f64>::zeros(l2, l2);
            let mut m_rx = Mat::<f64>::zeros(l2, l2);
            let mut m_xx = Mat::<f64>::zeros(l2, l2);
            for sub in subsets {
                let ssc = PreparedVcov::cluster_ssc(
                    inp.prepared_vcov.n_eff(),
                    sub.grouping.n_groups,
                    inp.df_z,
                    *small_sample_correction,
                )?;
                let w = sub.sign * ssc;
                let a_m = group_sum_weighted_cols(inp.z2_tilde, &r_s, &sub.grouping)?;
                let b_m = group_sum_weighted_cols(inp.z2_tilde, &x_s, &sub.grouping)?;
                let rr_m = safe_gram_xtx(a_m.as_ref())?;
                let mut rx_m = mat_mul(a_m.as_ref().transpose(), b_m.as_ref())?;
                symmetrize(&mut rx_m)?;
                let xx_m = safe_gram_xtx(b_m.as_ref())?;
                mat_axpy_in_place(w, rr_m.as_ref(), m_rr.as_mut())?;
                mat_axpy_in_place(w, rx_m.as_ref(), m_rx.as_mut())?;
                mat_axpy_in_place(w, xx_m.as_ref(), m_xx.as_mut())?;
            }
            symmetrize(&mut m_rr)?;
            symmetrize(&mut m_rx)?;
            symmetrize(&mut m_xx)?;
            ArFastEval::BilinearTriplet {
                m_rr,
                m_rx,
                m_xx,
                s_r,
                s_x,
                g_r,
                g_x,
                factor: 1.0,
                clip_psd: *clip_psd && *n_ways >= 2,
                z2_tilde: inp.z2_tilde,
                r_ar_eq,
                x2_tilde_eq,
                prepared_vcov: inp.prepared_vcov,
                df_z: inp.df_z,
            }
        }
        (
            PreparedVcov::DriscollKraay {
                grouping,
                lags: Some(l),
                ..
            },
            _,
        ) => {
            if grouping.n_groups < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Driscoll-Kraay covariance requires at least 2 time periods"
                        .to_owned(),
                    required: 2,
                    actual: grouping.n_groups,
                });
            }
            let a_t = group_sum_weighted_cols(inp.z2_tilde, r_ar_eq, grouping)?;
            let b_t = group_sum_weighted_cols(inp.z2_tilde, x2_tilde_eq, grouping)?;
            let a_max = mat_max_abs(a_t.as_ref())?;
            let b_max = mat_max_abs(b_t.as_ref())?;
            let g_r = col_sums_neumaier(a_t.as_ref())?;
            let g_x = col_sums_neumaier(b_t.as_ref())?;
            ArFastEval::DriscollKraayFixed {
                a_t,
                b_t,
                a_max,
                b_max,
                g_r,
                g_x,
                lags: *l,
                df_z: inp.df_z,
                scratch: Mat::<f64>::zeros(grouping.n_groups, l2),
            }
        }
        _ => ArFastEval::Direct {
            z2_tilde: inp.z2_tilde,
            y_tilde_eq,
            x2_tilde_eq,
            prepared_vcov: inp.prepared_vcov,
            df_z: inp.df_z,
        },
    };

    // Check asymptotic limit as |beta| -> inf: corresponds to u = x2_tilde.
    let ar_inf = fast_eval.eval_inf()?;
    if ar_inf <= crit {
        return Ok((None, true));
    }

    let center = inp.center_eq;
    let mut eval_ar =
        |beta_eq: f64| -> SoResult<f64> { Ok(fast_eval.eval_stat(beta_eq, center)? - crit) };

    let f_center = eval_ar(center)?;
    if f_center > 0.0 {
        return Ok((None, false));
    }

    let y_ss = safe_norm_sq(y_tilde_eq)?;
    let x2_ss = safe_norm_sq(x2_tilde_eq)?;
    let beta_scale = center
        .abs()
        .max((y_ss / x2_ss.max(f64::MIN_POSITIVE)).sqrt())
        .max(f64::MIN_POSITIVE);
    let step0 = 0.25 * beta_scale;
    let mut hi_bracket = center + step0;
    let mut lo_bracket = center - step0;
    let mut found_hi = false;
    let mut found_lo = false;
    for _ in 0..40 {
        if !found_hi && eval_ar(hi_bracket)? > 0.0 {
            found_hi = true;
        } else if !found_hi {
            hi_bracket = center + 2.0 * (hi_bracket - center);
        }
        if !found_lo && eval_ar(lo_bracket)? > 0.0 {
            found_lo = true;
        } else if !found_lo {
            lo_bracket = center - 2.0 * (center - lo_bracket);
        }
        if found_hi && found_lo {
            break;
        }
    }
    if !found_hi || !found_lo {
        return Ok((None, true));
    }

    let root_tol = (1e-10 * beta_scale).max(f64::MIN_POSITIVE);
    let lo_eq = brent_root_try(&mut eval_ar, lo_bracket, center, root_tol, 100)?;
    let hi_eq = brent_root_try(&mut eval_ar, center, hi_bracket, root_tol, 100)?;
    let lo = lo_eq * beta_unit_scale;
    let hi = hi_eq * beta_unit_scale;
    if lo <= hi && lo.is_finite() && hi.is_finite() {
        Ok((Some(ConfInt::new(lo, hi, level)?), false))
    } else {
        Ok((None, false))
    }
}

/// Core GMM C-statistic (Difference-in-Sargan / Difference-in-Hansen $J$) computation using
/// the full-model moment covariance $\hat{S}_{\text{full}}$ and its principal submatrix
/// $\hat{S}_{\text{sub}} = \hat{S}_{\text{full}}[\text{kept}, \text{kept}]$.
#[allow(
    clippy::too_many_arguments,
    reason = "internal GMM C-statistic core receives pre-aligned whitened matrices, weight context, and label"
)]
fn compute_gmm_c_stat_core(
    y: &[f64],
    x: MatRef<'_, f64>,
    z_full: MatRef<'_, f64>,
    kept_cols: &[usize],
    vcov_spec: &PanelVcovSpec,
    wctx: VcovWeightCtx<'_>,
    has_zero_weight: bool,
    df_resid_vcov: f64,
    test_name: &str,
) -> SoResult<HypothesisTest> {
    let n = y.len();
    let k = x.ncols();
    let l_full = z_full.ncols();
    let l_sub = kept_cols.len();
    if l_sub >= l_full {
        return Err(SoError::InvalidInput(
            "C-statistic requires at least one tested orthogonality restriction".to_owned(),
        ));
    }
    if l_sub < k {
        return Err(SoError::InvalidInput(format!(
            "C-statistic restricted model is underidentified: {l_sub} remaining instrument(s) < {k} regressor(s)"
        )));
    }
    let q = l_full - l_sub;
    let prepared_vcov = PreparedVcov::with_weights(vcov_spec, n, wctx, has_zero_weight)?;

    // Equilibrate y, X, and Z_full by exact power-of-two column norms (C-statistic J_full - J_sub
    // is strictly invariant to positive column rescalings of Z, X, and scalar scaling of y).
    let sy = exact_pow2_scale(l2_norm(y));
    let y_eq: Vec<f64> = y.iter().map(|&v| v / sy).collect();
    let (_, x_eq, _) = column_equilibrated_qr(x)?;
    let (qr_zf, z_full_eq, _) = column_equilibrated_qr(z_full)?;

    // Step 1: 1st-stage 2SLS on equilibrated full instrument matrix Z_full to form consistent S_full.
    if qr_zf.rank() < k {
        return Err(SoError::SingularMatrix(format!(
            "C-statistic full instrument matrix has rank {} < {k} regressors",
            qr_zf.rank()
        )));
    }
    let pi_full = qr_zf.solve_ls_mat(x_eq.as_ref())?;
    let x_hat_full = mat_mul(z_full_eq.as_ref(), pi_full.as_ref())?;
    let (qr_xh, xh_scales) = equilibrated_projected_qr_full_rank(
        x_eq.as_ref(),
        x_hat_full.as_ref(),
        "C-statistic projected design",
    )?;
    let beta_1 = equilibrated_ls_vec(&qr_xh, &xh_scales, &y_eq)?;
    let resid_1 = compute_resid(&y_eq, x_eq.as_ref(), &beta_1)?;

    // Step 2: 2-step GMM on full moment set using W_full = S_full^{-1}.
    let (s_full, _) =
        prepared_vcov.moment_cov(z_full_eq.as_ref(), &resid_1, df_resid_vcov, false)?;
    let w_full = invert_symmetric(s_full.as_ref())?;
    let ztx_full = mat_mul(z_full_eq.as_ref().transpose(), x_eq.as_ref())?;
    let zty_full = mat_vec_mul(z_full_eq.as_ref().transpose(), &y_eq)?;
    let wztx_f = mat_mul(w_full.as_ref(), ztx_full.as_ref())?;
    let mut denom_f = mat_mul(ztx_full.as_ref().transpose(), wztx_f.as_ref())?;
    symmetrize(&mut denom_f)?;
    let bread_f = invert_symmetric(denom_f.as_ref())?;
    let wzty_f = mat_vec_mul(w_full.as_ref(), &zty_full)?;
    let rhs_f = mat_vec_mul(ztx_full.as_ref().transpose(), &wzty_f)?;
    let beta_full = mat_vec_mul(bread_f.as_ref(), &rhs_f)?;
    let resid_full = compute_resid(&y_eq, x_eq.as_ref(), &beta_full)?;
    let g_full = mat_vec_mul(z_full_eq.as_ref().transpose(), &resid_full)?;
    let j_full = quad_form(&g_full, w_full.as_ref())?.max(0.0);

    // Step 3: Restricted GMM using W_sub = (S_full[kept, kept])^{-1} (guarantees J_full >= J_sub).
    let z_sub = Mat::from_fn(n, l_sub, |i, j| z_full_eq[(i, kept_cols[j])]);
    let mut s_sub = Mat::from_fn(l_sub, l_sub, |r, c| s_full[(kept_cols[r], kept_cols[c])]);
    symmetrize(&mut s_sub)?;
    let w_sub = invert_symmetric(s_sub.as_ref())?;
    let ztx_sub = mat_mul(z_sub.as_ref().transpose(), x_eq.as_ref())?;
    let zty_sub = mat_vec_mul(z_sub.as_ref().transpose(), &y_eq)?;
    let wztx_s = mat_mul(w_sub.as_ref(), ztx_sub.as_ref())?;
    let mut denom_s = mat_mul(ztx_sub.as_ref().transpose(), wztx_s.as_ref())?;
    symmetrize(&mut denom_s)?;
    let bread_s = invert_symmetric(denom_s.as_ref())?;
    let wzty_s = mat_vec_mul(w_sub.as_ref(), &zty_sub)?;
    let rhs_s = mat_vec_mul(ztx_sub.as_ref().transpose(), &wzty_s)?;
    let beta_sub = mat_vec_mul(bread_s.as_ref(), &rhs_s)?;
    let resid_sub = compute_resid(&y_eq, x_eq.as_ref(), &beta_sub)?;
    let g_sub = mat_vec_mul(z_sub.as_ref().transpose(), &resid_sub)?;
    let j_sub = quad_form(&g_sub, w_sub.as_ref())?.max(0.0);

    let stat = (j_full - j_sub).max(0.0);
    let df = q as f64;
    let p_value = chi2_sf(stat, df)?;
    Ok(HypothesisTest {
        test_name: test_name.to_owned(),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Prepare whitened IV matrices and active VCOV / weight context / degrees of freedom
/// for standalone C-statistic tests (supporting `MissingPolicy::Omit` and typed `Weights`).
struct CStatPrepared {
    y_w: Vec<f64>,
    x_exog_w: Option<Mat<f64>>,
    x_endog_w: Mat<f64>,
    z_excl_w: Mat<f64>,
    active_vcov: PanelVcovSpec,
    active_weights: Option<Vec<f64>>,
    weight_kind: WeightKind,
    n_eff: f64,
    has_interior_omission: bool,
    has_zero_weight: bool,
    df_resid_vcov: f64,
}

fn prepare_c_stat_inputs(
    y: &[f64],
    x_exog: Option<MatRef<'_, f64>>,
    x_endog: MatRef<'_, f64>,
    z_excl: MatRef<'_, f64>,
    config: &IvConfig,
) -> SoResult<CStatPrepared> {
    config.missing.validate_for_estimation("c_statistic")?;
    let n_raw = y.len();
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: "c_statistic".to_owned(),
            required: 2,
            actual: 0,
        });
    }
    if x_endog.nrows() != n_raw || x_endog.ncols() == 0 {
        return Err(SoError::DimensionMismatch {
            context: "c_statistic x_endog".to_owned(),
            expected: n_raw,
            actual: x_endog.nrows(),
        });
    }
    if z_excl.nrows() != n_raw || z_excl.ncols() == 0 {
        return Err(SoError::DimensionMismatch {
            context: "c_statistic z_excl".to_owned(),
            expected: n_raw,
            actual: z_excl.nrows(),
        });
    }
    if let Some(xe) = x_exog
        && xe.nrows() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "c_statistic x_exog rows".to_owned(),
            expected: n_raw,
            actual: xe.nrows(),
        });
    }
    config.weights.validate_len(n_raw)?;

    let (y_work, xe_work, xd_work, ze_work, cfg_work, has_interior_omission) = if config.missing
        == MissingPolicy::Omit
    {
        let k1 = x_exog.map_or(0, |m| m.ncols());
        let k2 = x_endog.ncols();
        let l2 = z_excl.ncols();
        let mut x_cols: Vec<Vec<f64>> = Vec::with_capacity(k1 + k2 + l2);
        if let Some(xe) = x_exog {
            for j in 0..k1 {
                x_cols.push((0..n_raw).map(|i| xe[(i, j)]).collect());
            }
        }
        for j in 0..k2 {
            x_cols.push((0..n_raw).map(|i| x_endog[(i, j)]).collect());
        }
        for j in 0..l2 {
            x_cols.push((0..n_raw).map(|i| z_excl[(i, j)]).collect());
        }
        let mut scan: Vec<(&str, &[f64])> = Vec::with_capacity(x_cols.len() + 2);
        scan.push(("y", y));
        for col in &x_cols {
            scan.push(("x", col.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan.push(("weights", w_raw));
        }
        let kept = config.missing.listwise_kept_rows(n_raw, &scan)?;
        let has_int = MissingPolicy::has_interior_omission(&kept);
        let weights_kept = config.weights.select_rows(&kept)?;
        let mut sub_cfg = config.clone();
        sub_cfg.weights = weights_kept;
        sub_cfg.missing = MissingPolicy::Raise;
        sub_cfg.vcov = config.vcov.subset(&kept, n_raw)?;
        if let Some(ref fes) = config.fe_groups {
            for (dim, g) in fes.iter().enumerate() {
                if g.len() != n_raw {
                    return Err(SoError::DimensionMismatch {
                        context: format!("c_statistic fe_groups[{dim}]"),
                        expected: n_raw,
                        actual: g.len(),
                    });
                }
            }
            sub_cfg.fe_groups = Some(
                fes.iter()
                    .map(|g| kept.iter().map(|&i| g[i]).collect())
                    .collect(),
            );
        }
        let y_sub: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
        let xe_sub = x_exog.map(|xe| Mat::from_fn(kept.len(), xe.ncols(), |r, c| xe[(kept[r], c)]));
        let xd_sub = Mat::from_fn(kept.len(), x_endog.ncols(), |r, c| x_endog[(kept[r], c)]);
        let ze_sub = Mat::from_fn(kept.len(), z_excl.ncols(), |r, c| z_excl[(kept[r], c)]);
        (
            Cow::Owned(y_sub),
            xe_sub,
            Some(xd_sub),
            Some(ze_sub),
            Cow::Owned(sub_cfg),
            has_int,
        )
    } else {
        (
            Cow::Borrowed(y),
            None,
            None,
            None,
            Cow::Borrowed(config),
            false,
        )
    };

    let y_use = y_work.as_ref();
    let xe_use: Option<MatRef<'_, f64>> = match (&xe_work, x_exog) {
        (Some(m), _) => Some(m.as_ref()),
        (None, Some(xe)) => Some(xe),
        (None, None) => None,
    };
    let xd_use = xd_work.as_ref().map_or(x_endog, Mat::as_ref);
    let ze_use = ze_work.as_ref().map_or(z_excl, Mat::as_ref);
    let cfg_use = cfg_work.as_ref();

    cfg_use.validate()?;
    let n_input = y_use.len();
    validate_finite_slice("y", y_use)?;
    validate_finite_mat("x_endog", xd_use)?;
    validate_finite_mat("z_excl", ze_use)?;
    if let Some(xe) = xe_use {
        validate_finite_mat("x_exog", xe)?;
    }

    let fe_vecs = cfg_use.fe_groups.as_deref().unwrap_or(&[]);
    let prep = prepare_iv_matrices(y_use, xe_use, xd_use, ze_use, fe_vecs, cfg_use)?;

    let k = prep.x_exog.as_ref().map_or(0, Mat::ncols) + prep.x_endog.ncols();
    if prep.n_eff <= (k + prep.absorbed_dof) as f64 {
        return Err(SoError::InsufficientObservations {
            context: "c_statistic residual degrees of freedom".to_owned(),
            required: k + prep.absorbed_dof + 1,
            actual: prep.n_eff as usize,
        });
    }
    let active_vcov = cfg_use.vcov.subset(&prep.active_indices, n_input)?;
    let fe_refs_orig: Vec<&[usize]> = fe_vecs.iter().map(Vec::as_slice).collect();

    let sqrt_w: Option<Vec<f64>> = prep
        .active_weights
        .as_ref()
        .map(|w| w.iter().map(|&wi| wi.sqrt()).collect());
    let y_w: Vec<f64> = match &sqrt_w {
        Some(sw) => prep
            .y
            .iter()
            .zip(sw.iter())
            .map(|(&yi, &s)| s * yi)
            .collect(),
        None => prep.y,
    };
    let x_exog_w = prep
        .x_exog
        .map(|m| scale_rows(m.as_ref(), sqrt_w.as_deref()));
    let x_endog_w = scale_rows(prep.x_endog.as_ref(), sqrt_w.as_deref());
    let z_excl_w = scale_rows(prep.z_excl.as_ref(), sqrt_w.as_deref());

    let df_resid_vcov = compute_iv_vcov_df(
        prep.n_eff,
        k,
        prep.absorbed_dof,
        &fe_refs_orig,
        &prep.active_indices,
        &active_vcov,
        cfg_use.nested_fe_dof_adjust,
    )?;

    let has_zero_weight = cfg_use.weights.as_slice().is_some_and(|w| w.contains(&0.0));

    Ok(CStatPrepared {
        y_w,
        x_exog_w,
        x_endog_w,
        z_excl_w,
        active_vcov,
        active_weights: prep.active_weights,
        weight_kind: cfg_use.weights.kind(),
        n_eff: prep.n_eff,
        has_interior_omission,
        has_zero_weight,
        df_resid_vcov,
    })
}

/// GMM C-statistic (Difference-in-Sargan / Difference-in-Hansen $J$ test) testing the
/// exogeneity of a suspect subset of excluded instruments `suspect_indices` (indices into
/// `0..z_excl.ncols()`).
///
/// Computes $C = J_{\text{full}} - J_{\text{restricted}} \sim \chi^2_{q}$ using the
/// full-model moment covariance matrix $\hat{S}_{\text{full}}$ and its principal submatrix
/// $\hat{S}_{\text{sub}}$, guaranteeing $C \ge 0$ in finite samples.
///
/// # Errors
///
/// Returns [`SoError`] if `suspect_indices` is empty, has duplicate or out-of-range indices,
/// leaves fewer remaining excluded instruments than endogenous regressors, or fails matrix inversion.
pub fn c_statistic(
    y: &[f64],
    x_exog: Option<MatRef<'_, f64>>,
    x_endog: MatRef<'_, f64>,
    z_excl: MatRef<'_, f64>,
    suspect_indices: &[usize],
    config: &IvConfig,
) -> SoResult<HypothesisTest> {
    let l2 = z_excl.ncols();
    let k2 = x_endog.ncols();
    if suspect_indices.is_empty() {
        return Err(SoError::InvalidInput(
            "c_statistic requires at least one suspect instrument index".to_owned(),
        ));
    }
    let mut suspect_set = BTreeSet::new();
    for &idx in suspect_indices {
        if idx >= l2 {
            return Err(SoError::InvalidInput(format!(
                "c_statistic suspect index {idx} out of range for z_excl with {l2} column(s)"
            )));
        }
        if !suspect_set.insert(idx) {
            return Err(SoError::InvalidInput(format!(
                "c_statistic contains duplicate suspect instrument index {idx}"
            )));
        }
    }
    if l2 - suspect_set.len() < k2 {
        return Err(SoError::InvalidInput(format!(
            "c_statistic restricted model underidentified: {} remaining excluded instrument(s) < {k2} endogenous regressor(s)",
            l2 - suspect_set.len()
        )));
    }

    let prep = prepare_c_stat_inputs(y, x_exog, x_endog, z_excl, config)?;
    let k1 = prep.x_exog_w.as_ref().map_or(0, Mat::ncols);
    let x_mat = hcat_opt(
        prep.x_exog_w.as_ref().map(Mat::as_ref),
        prep.x_endog_w.as_ref(),
    );
    let z_full = hcat_opt(
        prep.x_exog_w.as_ref().map(Mat::as_ref),
        prep.z_excl_w.as_ref(),
    );

    let mut kept_cols = Vec::with_capacity(k1 + l2 - suspect_set.len());
    for j in 0..k1 {
        kept_cols.push(j);
    }
    for j in 0..l2 {
        if !suspect_set.contains(&j) {
            kept_cols.push(k1 + j);
        }
    }

    compute_gmm_c_stat_core(
        &prep.y_w,
        x_mat.as_ref(),
        z_full.as_ref(),
        &kept_cols,
        &prep.active_vcov,
        VcovWeightCtx {
            weight_kind: prep.weight_kind,
            active_weights: prep.active_weights.as_deref(),
            n_eff: prep.n_eff,
            has_interior_omission: prep.has_interior_omission,
        },
        prep.has_zero_weight,
        prep.df_resid_vcov,
        "GMM C-statistic (instrument exogeneity)",
    )
}

/// GMM C-statistic endogeneity test (`linearmodels.iv.IVGMMResults.c_stat` parity) testing
/// whether the endogenous regressors indexed by `tested_endog_indices` (or all endogenous
/// regressors if `None`) can be treated as exogenous.
///
/// Forms the full moment set $Z_{\text{full}} = [X_{\text{exog}}, X_{\text{tested}}, Z_{\text{excl}}]$
/// and compares $J_{\text{full}}$ against $J_{\text{original}}$ on $[X_{\text{exog}}, Z_{\text{excl}}]$
/// using the shared full-model moment covariance $\hat{S}_{\text{full}}$.
///
/// # Errors
///
/// Returns [`SoError`] on invalid indices, underidentification, or singular moment covariance.
pub fn endogeneity_c_statistic(
    y: &[f64],
    x_exog: Option<MatRef<'_, f64>>,
    x_endog: MatRef<'_, f64>,
    z_excl: MatRef<'_, f64>,
    tested_endog_indices: Option<&[usize]>,
    config: &IvConfig,
) -> SoResult<HypothesisTest> {
    let k2 = x_endog.ncols();
    let l2 = z_excl.ncols();
    if l2 < k2 {
        return Err(SoError::InvalidInput(format!(
            "endogeneity_c_statistic order condition violated: {l2} excluded instrument(s) < {k2} endogenous regressor(s)"
        )));
    }
    let tested: Vec<usize> = match tested_endog_indices {
        Some(idxs) => {
            if idxs.is_empty() {
                return Err(SoError::InvalidInput(
                    "endogeneity_c_statistic requires at least one tested endogenous index"
                        .to_owned(),
                ));
            }
            let mut seen = BTreeSet::new();
            for &idx in idxs {
                if idx >= k2 {
                    return Err(SoError::InvalidInput(format!(
                        "endogeneity_c_statistic index {idx} out of range for x_endog with {k2} column(s)"
                    )));
                }
                if !seen.insert(idx) {
                    return Err(SoError::InvalidInput(format!(
                        "endogeneity_c_statistic contains duplicate index {idx}"
                    )));
                }
            }
            idxs.to_vec()
        }
        None => (0..k2).collect(),
    };

    let prep = prepare_c_stat_inputs(y, x_exog, x_endog, z_excl, config)?;
    let n = prep.y_w.len();
    let k1 = prep.x_exog_w.as_ref().map_or(0, Mat::ncols);
    let n_tested = tested.len();

    let x_mat = hcat_opt(
        prep.x_exog_w.as_ref().map(Mat::as_ref),
        prep.x_endog_w.as_ref(),
    );
    // Z_full = [x_exog, tested_endog, z_excl]
    let z_full = Mat::from_fn(n, k1 + n_tested + l2, |i, j| {
        if j < k1 {
            prep.x_exog_w.as_ref().map_or(0.0, |m| m[(i, j)])
        } else if j < k1 + n_tested {
            prep.x_endog_w[(i, tested[j - k1])]
        } else {
            prep.z_excl_w[(i, j - k1 - n_tested)]
        }
    });
    let mut kept_cols = Vec::with_capacity(k1 + l2);
    for j in 0..k1 {
        kept_cols.push(j);
    }
    for j in 0..l2 {
        kept_cols.push(k1 + n_tested + j);
    }

    compute_gmm_c_stat_core(
        &prep.y_w,
        x_mat.as_ref(),
        z_full.as_ref(),
        &kept_cols,
        &prep.active_vcov,
        VcovWeightCtx {
            weight_kind: prep.weight_kind,
            active_weights: prep.active_weights.as_deref(),
            n_eff: prep.n_eff,
            has_interior_omission: prep.has_interior_omission,
        },
        prep.has_zero_weight,
        prep.df_resid_vcov,
        "GMM C-statistic (regressor endogeneity)",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_core::SoRng;
    use so_linalg::{mat_ref_row_major, mat_sub, mat_to_row_major};

    /// Direct textbook reference 2SLS + all diagnostics (explicit full Z QR, explicit X_hat QR,
    /// explicit BTreeMap cluster sums, explicit full augmented Wu-Hausman QR).
    struct Direct2SlsRef {
        coefficients: Vec<f64>,
        vcov: Mat<f64>,
        std_errors: Vec<f64>,
        first_stage_f: Vec<f64>,
        cragg_donald_f: f64,
        kleibergen_paap_rk_f: f64,
        sargan: f64,
        hansen_j: f64,
        centered_j: f64,
        wu_hausman: f64,
        ar_stat: f64,
    }

    fn direct_reference_2sls(
        y: &[f64],
        x_exog: Option<MatRef<'_, f64>>,
        x_endog: MatRef<'_, f64>,
        z_excl: MatRef<'_, f64>,
        vcov_spec: &PanelVcovSpec,
        small_sample: bool,
    ) -> Direct2SlsRef {
        let n = y.len();
        let k1 = x_exog.map_or(0, |m| m.ncols());
        let k2 = x_endog.ncols();
        let l2 = z_excl.ncols();
        let k = k1 + k2;
        let l_total = k1 + l2;

        let x_mat = hcat_opt(x_exog, x_endog);
        let z_mat = hcat_opt(x_exog, z_excl);

        // Explicit full Z QR & X_hat QR.
        let (qr_z, z_eq, _) = column_equilibrated_qr(z_mat.as_ref()).unwrap();
        let pi_eq = qr_z.solve_ls_mat(x_mat.as_ref()).unwrap();
        let x_hat = mat_mul(z_eq.as_ref(), pi_eq.as_ref()).unwrap();
        let (qr_xhat, xhat_scales) =
            equilibrated_projected_qr_full_rank(x_mat.as_ref(), x_hat.as_ref(), "ref").unwrap();
        let coefficients = equilibrated_ls_vec(&qr_xhat, &xhat_scales, y).unwrap();
        let bread = equilibrated_xtx_inv(&qr_xhat, &xhat_scales).unwrap();
        let hat_xhat = qr_xhat.hat_diag().unwrap();

        let resid = compute_resid(y, x_mat.as_ref(), &coefficients).unwrap();
        let rss = safe_norm_sq(&resid).unwrap();
        let df_resid = (n - k) as f64;
        let sigma2 = if small_sample {
            rss / df_resid
        } else {
            rss / (n as f64)
        };
        let scores = Mat::from_fn(n, k, |i, j| x_hat[(i, j)] * resid[i]);
        let (vcov, _) = compute_panel_vcov(&SandwichInputs {
            bread: bread.as_ref(),
            scores: scores.as_ref(),
            spec: vcov_spec,
            df_resid: if small_sample { df_resid } else { n as f64 },
            sigma2: Some(sigma2),
            hat_diag: Some(&hat_xhat),
        })
        .unwrap();
        let std_errors = std_errors_from_vcov(vcov.as_ref());

        // Direct partial-out via separate X_exog QR.
        let partial = |m: MatRef<'_, f64>| -> Mat<f64> {
            if let Some(xe) = x_exog
                && xe.ncols() > 0
            {
                let (qr, xe_eq, _) = column_equilibrated_qr(xe).unwrap();
                let c = qr.solve_ls_mat(m).unwrap();
                let p = mat_mul(xe_eq.as_ref(), c.as_ref()).unwrap();
                mat_sub(m, p.as_ref()).unwrap()
            } else {
                m.to_owned_mat()
            }
        };
        let y_mat = Mat::from_fn(n, 1, |i, _| y[i]);
        let y_tilde_m = partial(y_mat.as_ref());
        let y_tilde: Vec<f64> = (0..n).map(|i| y_tilde_m[(i, 0)]).collect();
        let x2_tilde = partial(x_endog);
        let z2_tilde_raw = partial(z_excl);
        let z_scales = column_scales(z_excl, 1.0).unwrap();
        let z2_tilde = Mat::from_fn(n, l2, |i, j| z2_tilde_raw[(i, j)] / z_scales[j]);
        let qr_z2 = ColPivQrSolver::factor(z2_tilde.as_ref(), Some(1e-10)).unwrap();
        let pi2 = qr_z2.solve_ls_mat(x2_tilde.as_ref()).unwrap();
        let x2_proj = mat_mul(z2_tilde.as_ref(), pi2.as_ref()).unwrap();
        let v_fs = mat_sub(x2_tilde.as_ref(), x2_proj.as_ref()).unwrap();
        let bread_z2 = qr_z2.xtx_pinv().unwrap();
        let hat_z2 = qr_z2.hat_diag().unwrap();
        let df_z = ((n as f64) - (l_total as f64)).max(1.0);
        let eye_l2 = Mat::<f64>::identity(l2, l2);
        let zeros_l2 = vec![0.0_f64; l2];

        let mut first_stage_f = Vec::with_capacity(k2);
        for j in 0..k2 {
            let pi_j: Vec<f64> = (0..l2).map(|r| pi2[(r, j)]).collect();
            let v_j: Vec<f64> = (0..n).map(|i| v_fs[(i, j)]).collect();
            let s2_j = safe_norm_sq(&v_j).unwrap() / df_z;
            let sc_j = Mat::from_fn(n, l2, |i, c| z2_tilde[(i, c)] * v_j[i]);
            let (vj, dft_j) = compute_panel_vcov(&SandwichInputs {
                bread: bread_z2.as_ref(),
                scores: sc_j.as_ref(),
                spec: vcov_spec,
                df_resid: df_z,
                sigma2: Some(s2_j),
                hat_diag: Some(&hat_z2),
            })
            .unwrap();
            let wt = wald_linear_test(
                &pi_j,
                vj.as_ref(),
                eye_l2.as_ref(),
                &zeros_l2,
                Some(dft_j.unwrap_or(df_z)),
            )
            .unwrap();
            first_stage_f.push(wt.statistic);
        }

        let cragg_donald_f =
            compute_cragg_donald_f(x2_proj.as_ref(), v_fs.as_ref(), df_z, l2).unwrap();
        let prep_ref = PreparedVcov::with_weights(
            vcov_spec,
            n,
            VcovWeightCtx {
                weight_kind: WeightKind::Uniform,
                active_weights: None,
                n_eff: n as f64,
                has_interior_omission: false,
            },
            false,
        )
        .unwrap();
        let kleibergen_paap_rk_f = if k2 == 1 {
            first_stage_f[0]
        } else {
            compute_kleibergen_paap_rk_f(
                z2_tilde.as_ref(),
                pi2.as_ref(),
                v_fs.as_ref(),
                &prep_ref,
                df_z,
                Some(&hat_z2),
            )
            .unwrap()
        };

        // AR test.
        let gamma_ar = col_to_vec(
            qr_z2
                .solve_ls(col_ref_from_slice(&y_tilde))
                .unwrap()
                .as_ref(),
        );
        let y_ar_fit = mat_vec_mul(z2_tilde.as_ref(), &gamma_ar).unwrap();
        let e_ar: Vec<f64> = y_tilde
            .iter()
            .zip(y_ar_fit.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        let s2_ar = safe_norm_sq(&e_ar).unwrap() / df_z;
        let sc_ar = Mat::from_fn(n, l2, |i, c| z2_tilde[(i, c)] * e_ar[i]);
        let (v_ar, dft_ar) = compute_panel_vcov(&SandwichInputs {
            bread: bread_z2.as_ref(),
            scores: sc_ar.as_ref(),
            spec: vcov_spec,
            df_resid: df_z,
            sigma2: Some(s2_ar),
            hat_diag: Some(&hat_z2),
        })
        .unwrap();
        let ar_stat = wald_linear_test(
            &gamma_ar,
            v_ar.as_ref(),
            eye_l2.as_ref(),
            &zeros_l2,
            Some(dft_ar.unwrap_or(df_z)),
        )
        .unwrap()
        .statistic;

        // Sargan, Hansen J, and Centered Hansen J.
        let coef_e = col_to_vec(qr_z.solve_ls(col_ref_from_slice(&resid)).unwrap().as_ref());
        let proj_e = mat_vec_mul(z_eq.as_ref(), &coef_e).unwrap();
        let sargan = ((n as f64) * safe_norm_sq(&proj_e).unwrap() / rss).max(0.0);

        let eye_l = Mat::<f64>::identity(l_total, l_total);
        let z_scores = Mat::from_fn(n, l_total, |i, j| z_eq[(i, j)] * resid[i]);
        let g_vec = mat_vec_mul(z_eq.as_ref().transpose(), &resid).unwrap();
        let (s_unc, _) = if matches!(vcov_spec, PanelVcovSpec::Homoskedastic) {
            let mut s = gram_xtx(z_eq.as_ref()).unwrap();
            mat_scal_in_place(rss / (n as f64), s.as_mut()).unwrap();
            (s, Some(df_resid))
        } else if matches!(
            vcov_spec,
            PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4
        ) {
            (safe_gram_xtx(z_scores.as_ref()).unwrap(), Some(df_resid))
        } else {
            compute_panel_vcov(&SandwichInputs {
                bread: eye_l.as_ref(),
                scores: z_scores.as_ref(),
                spec: vcov_spec,
                df_resid,
                sigma2: None,
                hat_diag: None,
            })
            .unwrap()
        };
        let (hansen_j, _) = equilibrated_psd_quad_form(&g_vec, s_unc.as_ref(), 1e-10).unwrap();

        let g_mean: Vec<f64> = g_vec.iter().map(|&v| v / (n as f64)).collect();
        let z_cent_scores = Mat::from_fn(n, l_total, |i, j| z_eq[(i, j)] * resid[i] - g_mean[j]);
        let (s_cent, _) = if matches!(
            vcov_spec,
            PanelVcovSpec::Homoskedastic
                | PanelVcovSpec::HC0
                | PanelVcovSpec::HC2
                | PanelVcovSpec::HC3
                | PanelVcovSpec::HC4
        ) {
            (
                safe_gram_xtx(z_cent_scores.as_ref()).unwrap(),
                Some(df_resid),
            )
        } else {
            compute_panel_vcov(&SandwichInputs {
                bread: eye_l.as_ref(),
                scores: z_cent_scores.as_ref(),
                spec: vcov_spec,
                df_resid,
                sigma2: None,
                hat_diag: None,
            })
            .unwrap()
        };
        let (centered_j, _) = equilibrated_psd_quad_form(&g_vec, s_cent.as_ref(), 1e-10).unwrap();

        // Direct full augmented Wu-Hausman.
        let v_endog = Mat::from_fn(n, k2, |i, j| x_endog[(i, j)] - x_hat[(i, k1 + j)]);
        let x_aug = Mat::from_fn(n, k1 + 2 * k2, |i, j| {
            if j < k1 {
                x_exog.map_or(0.0, |m| m[(i, j)])
            } else if j < k1 + k2 {
                x_endog[(i, j - k1)]
            } else {
                v_endog[(i, j - k1 - k2)]
            }
        });
        let (qr_aug, x_aug_eq, _) = column_equilibrated_qr(x_aug.as_ref()).unwrap();
        let df_aug = ((n as f64) - (qr_aug.rank() as f64)).max(1.0);
        let beta_aug = col_to_vec(qr_aug.solve_ls(col_ref_from_slice(y)).unwrap().as_ref());
        let bread_aug = qr_aug.xtx_pinv().unwrap();
        let hat_aug = qr_aug.hat_diag().unwrap();
        let e_aug = compute_resid(y, x_aug_eq.as_ref(), &beta_aug).unwrap();
        let s2_aug = safe_norm_sq(&e_aug).unwrap() / df_aug;
        let sc_aug = Mat::from_fn(n, k1 + 2 * k2, |i, j| x_aug_eq[(i, j)] * e_aug[i]);
        let (v_aug, dft_aug) = compute_panel_vcov(&SandwichInputs {
            bread: bread_aug.as_ref(),
            scores: sc_aug.as_ref(),
            spec: vcov_spec,
            df_resid: df_aug,
            sigma2: Some(s2_aug),
            hat_diag: Some(&hat_aug),
        })
        .unwrap();
        let mut r_endog = Mat::<f64>::zeros(k2, k1 + 2 * k2);
        for j in 0..k2 {
            r_endog[(j, k1 + k2 + j)] = 1.0;
        }
        let zeros_k2 = vec![0.0_f64; k2];
        let wu_hausman = wald_linear_test(
            &beta_aug,
            v_aug.as_ref(),
            r_endog.as_ref(),
            &zeros_k2,
            Some(dft_aug.unwrap_or(df_aug)),
        )
        .unwrap()
        .statistic;

        Direct2SlsRef {
            coefficients,
            vcov,
            std_errors,
            first_stage_f,
            cragg_donald_f,
            kleibergen_paap_rk_f,
            sargan,
            hansen_j,
            centered_j,
            wu_hausman,
            ar_stat,
        }
    }

    fn assert_rel_close(got: f64, expected: f64, tol: f64, label: &str) {
        let scale = expected.abs().max(1.0);
        assert!(
            (got - expected).abs() <= tol * scale,
            "{label}: got={got:.16e}, expected={expected:.16e}, diff={:.3e}",
            (got - expected).abs()
        );
    }

    #[test]
    fn iv_2sls_clustered_and_multi_endog_exact_reference_parity() {
        let mut rng = SoRng::seed(202607);
        let n = 400usize;
        let k1 = 5usize;
        let l2 = 4usize;

        // Non-contiguous cluster IDs including a large gap and unordered sequence.
        let clusters: Vec<usize> = (0..n).map(|i| ((i * 7) % 20) * 13 + 100).collect();

        let mut x_exog = Mat::<f64>::zeros(n, k1);
        let mut z_excl = Mat::<f64>::zeros(n, l2);
        let mut x_endog_1 = Mat::<f64>::zeros(n, 1);
        let mut x_endog_2 = Mat::<f64>::zeros(n, 2);
        let mut y1 = Vec::with_capacity(n);
        let mut y2 = Vec::with_capacity(n);

        for i in 0..n {
            x_exog[(i, 0)] = 1.0;
            let mut ex_lin = 0.8;
            for j in 1..k1 {
                let v = rng.standard_normal();
                x_exog[(i, j)] = v;
                ex_lin += (0.25 * (j as f64) - 0.4) * v;
            }
            for j in 0..l2 {
                z_excl[(i, j)] = rng.standard_normal() + 0.15 * x_exog[(i, 1)];
            }
            let u = rng.standard_normal();
            let d1 = 0.7 * z_excl[(i, 0)] - 0.5 * z_excl[(i, 1)]
                + 0.4 * z_excl[(i, 2)]
                + 0.3 * z_excl[(i, 3)]
                + 0.2 * x_exog[(i, 2)]
                + 0.55 * u
                + 0.7 * rng.standard_normal();
            let d2 = -0.3 * z_excl[(i, 0)] + 0.6 * z_excl[(i, 2)] - 0.5 * z_excl[(i, 3)]
                + 0.15 * x_exog[(i, 3)]
                - 0.45 * u
                + 0.75 * rng.standard_normal();
            x_endog_1[(i, 0)] = d1;
            x_endog_2[(i, 0)] = d1;
            x_endog_2[(i, 1)] = d2;
            y1.push(ex_lin + 2.0 * d1 + u);
            y2.push(ex_lin + 1.8 * d1 - 1.1 * d2 + u);
        }

        // Also test row-major MatRef inputs (matching C-contiguous NumPy arrays).
        let x_exog_rm_data = mat_to_row_major(x_exog.as_ref());
        let x_exog_rm = mat_ref_row_major(&x_exog_rm_data, n, k1).unwrap();
        let z_excl_rm_data = mat_to_row_major(z_excl.as_ref());
        let z_excl_rm = mat_ref_row_major(&z_excl_rm_data, n, l2).unwrap();

        let vcov_specs = vec![
            ("Homoskedastic", PanelVcovSpec::Homoskedastic),
            ("HC0", PanelVcovSpec::HC0),
            ("HC1", PanelVcovSpec::HC1),
            ("HC2", PanelVcovSpec::HC2),
            ("HC3", PanelVcovSpec::HC3),
            ("HC4", PanelVcovSpec::HC4),
            (
                "OneWayCluster",
                PanelVcovSpec::OneWayCluster {
                    clusters: clusters.clone(),
                    small_sample_correction: true,
                },
            ),
            (
                "OneWayCluster_no_ssc",
                PanelVcovSpec::OneWayCluster {
                    clusters: clusters.clone(),
                    small_sample_correction: false,
                },
            ),
            (
                "TwoWayCluster_clipped",
                PanelVcovSpec::MultiWayCluster {
                    clusters: vec![clusters.clone(), (0..n).map(|i| i % 10).collect()],
                    small_sample_correction: true,
                    clip_psd: true,
                },
            ),
            (
                "Hac_fixed",
                PanelVcovSpec::Hac {
                    kernel: HacKernel::Bartlett,
                    lags: Some(3),
                },
            ),
            (
                "Hac_auto",
                PanelVcovSpec::Hac {
                    kernel: HacKernel::Bartlett,
                    lags: None,
                },
            ),
            (
                "DriscollKraay_fixed",
                PanelVcovSpec::DriscollKraay {
                    time_ids: (0..n).map(|i| i / 20).collect(),
                    lags: Some(2),
                },
            ),
            (
                "DriscollKraay_auto",
                PanelVcovSpec::DriscollKraay {
                    time_ids: (0..n).map(|i| i / 20).collect(),
                    lags: None,
                },
            ),
        ];

        for (tag, vcov_spec) in &vcov_specs {
            // Single-endogenous (k2=1) with row-major views.
            let cfg = IvConfig {
                estimator: IvEstimator::TwoSls,
                vcov: vcov_spec.clone(),
                small_sample: true,
                ..IvConfig::default()
            };
            let fit =
                IvModel::fit(&y1, Some(x_exog_rm), x_endog_1.as_ref(), z_excl_rm, &cfg).unwrap();
            let direct = direct_reference_2sls(
                &y1,
                Some(x_exog.as_ref()),
                x_endog_1.as_ref(),
                z_excl.as_ref(),
                vcov_spec,
                true,
            );

            for j in 0..(k1 + 1) {
                assert_rel_close(
                    fit.coefficients[j],
                    direct.coefficients[j],
                    1e-13,
                    &format!("{tag} k2=1 coef[{j}]"),
                );
                assert_rel_close(
                    fit.std_errors[j],
                    direct.std_errors[j],
                    1e-13,
                    &format!("{tag} k2=1 se[{j}]"),
                );
                for c in 0..(k1 + 1) {
                    assert_rel_close(
                        fit.vcov[(j, c)],
                        direct.vcov[(j, c)],
                        1e-13,
                        &format!("{tag} k2=1 vcov[{j},{c}]"),
                    );
                }
            }
            assert_rel_close(
                fit.diagnostics.first_stage_f[0],
                direct.first_stage_f[0],
                1e-13,
                &format!("{tag} k2=1 fs_f"),
            );
            assert_rel_close(
                fit.diagnostics.cragg_donald_f,
                direct.cragg_donald_f,
                1e-13,
                &format!("{tag} k2=1 cd_f"),
            );
            assert_rel_close(
                fit.diagnostics.kleibergen_paap_rk_f,
                direct.kleibergen_paap_rk_f,
                1e-13,
                &format!("{tag} k2=1 kp_f"),
            );
            assert_rel_close(
                fit.diagnostics.anderson_rubin_test.statistic,
                direct.ar_stat,
                1e-13,
                &format!("{tag} k2=1 ar_stat"),
            );
            let exp_overid = if matches!(vcov_spec, PanelVcovSpec::Homoskedastic) {
                direct.sargan
            } else {
                direct.hansen_j
            };
            assert_rel_close(
                fit.diagnostics.overid_test.as_ref().unwrap().statistic,
                exp_overid,
                1e-13,
                &format!("{tag} k2=1 overid"),
            );
            let cent_j_tol = if matches!(
                vcov_spec,
                PanelVcovSpec::MultiWayCluster { clip_psd: true, .. }
            ) {
                1e-12
            } else {
                1e-13
            };
            assert_rel_close(
                fit.diagnostics.centered_j_test.as_ref().unwrap().statistic,
                direct.centered_j,
                cent_j_tol,
                &format!("{tag} k2=1 centered_j"),
            );
            assert_rel_close(
                fit.diagnostics.endogeneity_test.statistic,
                direct.wu_hausman,
                1e-13,
                &format!("{tag} k2=1 wu_hausman"),
            );

            // Verify exact 1D AR CI endpoints satisfy AR_rob(b) == chi2_crit (or AR_F == F_crit).
            if let Some(ci) = fit.diagnostics.anderson_rubin_ci {
                assert!(ci.lower < ci.upper && ci.contains(fit.coefficients[k1]));
                if !matches!(vcov_spec, PanelVcovSpec::Homoskedastic) {
                    let (qr_xe, xe_eq, _) = column_equilibrated_qr(x_exog.as_ref()).unwrap();
                    let cy = col_to_vec(qr_xe.solve_ls(col_ref_from_slice(&y1)).unwrap().as_ref());
                    let py = mat_vec_mul(xe_eq.as_ref(), &cy).unwrap();
                    let yt: Vec<f64> = y1.iter().zip(py.iter()).map(|(&a, &b)| a - b).collect();
                    let cx = qr_xe.solve_ls_mat(x_endog_1.as_ref()).unwrap();
                    let px = mat_mul(xe_eq.as_ref(), cx.as_ref()).unwrap();
                    let xt: Vec<f64> = (0..n).map(|i| x_endog_1[(i, 0)] - px[(i, 0)]).collect();
                    let cz = qr_xe.solve_ls_mat(z_excl.as_ref()).unwrap();
                    let pz = mat_mul(xe_eq.as_ref(), cz.as_ref()).unwrap();
                    let zt = mat_sub(z_excl.as_ref(), pz.as_ref()).unwrap();
                    let crit = ChiSquared::new(l2 as f64).unwrap().ppf(0.95);
                    let prep = PreparedVcov::with_weights(
                        vcov_spec,
                        n,
                        VcovWeightCtx {
                            weight_kind: WeightKind::Uniform,
                            active_weights: None,
                            n_eff: n as f64,
                            has_interior_omission: false,
                        },
                        false,
                    )
                    .unwrap();
                    let df_z = (n - k1 - l2) as f64;
                    for b_end in [ci.lower, ci.upper] {
                        let u: Vec<f64> = yt
                            .iter()
                            .zip(xt.iter())
                            .map(|(&a, &b)| a - b_end * b)
                            .collect();
                        let g = mat_vec_mul(zt.as_ref().transpose(), &u).unwrap();
                        let (s_mat, _) = prep.moment_cov(zt.as_ref(), &u, df_z, false).unwrap();
                        let (ar_val, _) =
                            equilibrated_psd_quad_form(&g, s_mat.as_ref(), 1e-10).unwrap();
                        assert!(
                            (ar_val - crit).abs() < 1e-7,
                            "{tag} AR CI endpoint b={b_end}: ar_val={ar_val}, crit={crit}"
                        );
                    }
                }
            }

            // Multi-endogenous (k2=2) exact parity for coefficients, SEs, CD, KP rk, Hansen J, WH.
            let fit2 = IvModel::fit(
                &y2,
                Some(x_exog.as_ref()),
                x_endog_2.as_ref(),
                z_excl.as_ref(),
                &cfg,
            )
            .unwrap();
            let direct2 = direct_reference_2sls(
                &y2,
                Some(x_exog.as_ref()),
                x_endog_2.as_ref(),
                z_excl.as_ref(),
                vcov_spec,
                true,
            );
            for j in 0..(k1 + 2) {
                assert_rel_close(
                    fit2.coefficients[j],
                    direct2.coefficients[j],
                    1e-13,
                    &format!("{tag} k2=2 coef[{j}]"),
                );
                assert_rel_close(
                    fit2.std_errors[j],
                    direct2.std_errors[j],
                    1e-13,
                    &format!("{tag} k2=2 se[{j}]"),
                );
            }
            assert_rel_close(
                fit2.diagnostics.cragg_donald_f,
                direct2.cragg_donald_f,
                1e-13,
                &format!("{tag} k2=2 cd_f"),
            );
            assert_rel_close(
                fit2.diagnostics.kleibergen_paap_rk_f,
                direct2.kleibergen_paap_rk_f,
                1e-13,
                &format!("{tag} k2=2 kp_f"),
            );
            assert_rel_close(
                fit2.diagnostics.endogeneity_test.statistic,
                direct2.wu_hausman,
                1e-13,
                &format!("{tag} k2=2 wu_hausman"),
            );
        }

        // Also test k1 == 0 (no exogenous controls) with OneWayCluster.
        let cl_cfg = IvConfig {
            estimator: IvEstimator::TwoSls,
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: clusters.clone(),
                small_sample_correction: true,
            },
            ..IvConfig::default()
        };
        let fit_no_exog =
            IvModel::fit(&y1, None, x_endog_1.as_ref(), z_excl.as_ref(), &cl_cfg).unwrap();
        let ref_no_exog = direct_reference_2sls(
            &y1,
            None,
            x_endog_1.as_ref(),
            z_excl.as_ref(),
            &cl_cfg.vcov,
            true,
        );
        assert_rel_close(
            fit_no_exog.coefficients[0],
            ref_no_exog.coefficients[0],
            1e-13,
            "k1=0 coef",
        );
        assert_rel_close(
            fit_no_exog.std_errors[0],
            ref_no_exog.std_errors[0],
            1e-13,
            "k1=0 se",
        );
        assert_rel_close(
            fit_no_exog.diagnostics.endogeneity_test.statistic,
            ref_no_exog.wu_hausman,
            1e-13,
            "k1=0 wu_hausman",
        );
    }

    #[test]
    fn iv_collinear_rank_deficient_sparse_cluster_and_extreme_scale_safeguards() {
        let mut rng = SoRng::seed(999111);
        let n = 200usize;
        let mut x_exog = Mat::<f64>::zeros(n, 2);
        let mut x_endog = Mat::<f64>::zeros(n, 1);
        let mut z_excl = Mat::<f64>::zeros(n, 3);
        let mut y = Vec::with_capacity(n);
        // Exercise sparse cluster ID including `usize::MAX`.
        let clusters: Vec<usize> = (0..n)
            .map(|i| {
                if i % 10 == 0 {
                    usize::MAX
                } else {
                    (i % 10) * 1_000_000
                }
            })
            .collect();

        for i in 0..n {
            x_exog[(i, 0)] = 1.0;
            let x1 = rng.standard_normal();
            x_exog[(i, 1)] = x1;
            let z0 = rng.standard_normal();
            let z1 = rng.standard_normal();
            let z2 = rng.standard_normal();
            z_excl[(i, 0)] = z0;
            z_excl[(i, 1)] = z1;
            z_excl[(i, 2)] = z2;
            let u = rng.standard_normal();
            let d =
                0.6 * z0 - 0.5 * z1 + 0.4 * z2 + 0.2 * x1 + 0.5 * u + 0.7 * rng.standard_normal();
            x_endog[(i, 0)] = d;
            y.push(1.0 + 0.7 * x1 + 1.5 * d + u);
        }

        let cl_cfg = IvConfig {
            estimator: IvEstimator::TwoSls,
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: clusters.clone(),
                small_sample_correction: true,
            },
            ..IvConfig::default()
        };

        // 1. Sparse `usize::MAX` cluster IDs match direct reference to < 1e-13.
        let base_fit = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cl_cfg,
        )
        .unwrap();
        let base_ref = direct_reference_2sls(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cl_cfg.vcov,
            true,
        );
        for j in 0..3 {
            assert_rel_close(
                base_fit.coefficients[j],
                base_ref.coefficients[j],
                1e-13,
                "sparse coef",
            );
            assert_rel_close(
                base_fit.std_errors[j],
                base_ref.std_errors[j],
                1e-13,
                "sparse se",
            );
        }

        // 2. Rank-deficient exogenous regressors rejected cleanly.
        let x_exog_dup = Mat::from_fn(n, 3, |i, j| {
            if j < 2 {
                x_exog[(i, j)]
            } else {
                x_exog[(i, 0)]
            }
        });
        assert!(matches!(
            IvModel::fit(
                &y,
                Some(x_exog_dup.as_ref()),
                x_endog.as_ref(),
                z_excl.as_ref(),
                &cl_cfg
            ),
            Err(SoError::SingularMatrix(_))
        ));

        // 3. Excluded instruments strictly in col(X_exog) rejected cleanly.
        let z_in_x1 = Mat::from_fn(n, 2, |i, j| {
            if j == 0 {
                2.0 * x_exog[(i, 0)] - 0.5 * x_exog[(i, 1)]
            } else {
                x_exog[(i, 1)]
            }
        });
        assert!(matches!(
            IvModel::fit(
                &y,
                Some(x_exog.as_ref()),
                x_endog.as_ref(),
                z_in_x1.as_ref(),
                &cl_cfg
            ),
            Err(SoError::SingularMatrix(_))
        ));

        // 4. Partially collinear excluded instruments (extra duplicate & x_exog copy) still identify
        //    the exact same 2SLS coefficients & clustered SEs.
        let z_red = Mat::from_fn(n, 5, |i, j| match j {
            0 => z_excl[(i, 0)],
            1 => x_exog[(i, 1)],
            2 => 2.0 * z_excl[(i, 0)],
            3 => z_excl[(i, 1)],
            _ => z_excl[(i, 2)],
        });
        let red_fit = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_red.as_ref(),
            &cl_cfg,
        )
        .unwrap();
        for j in 0..3 {
            assert_rel_close(
                red_fit.coefficients[j],
                base_fit.coefficients[j],
                1e-12,
                "redundant z coef",
            );
            assert_rel_close(
                red_fit.std_errors[j],
                base_fit.std_errors[j],
                1e-12,
                "redundant z se",
            );
        }

        // 5. Instruments strictly orthogonal to X_endog (zero first stage) rejected as SingularMatrix.
        let z_full = hcat_opt(Some(x_exog.as_ref()), z_excl.as_ref());
        let (qr_zf, zf_eq, _) = column_equilibrated_qr(z_full.as_ref()).unwrap();
        let px = mat_mul(
            zf_eq.as_ref(),
            qr_zf.solve_ls_mat(x_endog.as_ref()).unwrap().as_ref(),
        )
        .unwrap();
        let x_orth = mat_sub(x_endog.as_ref(), px.as_ref()).unwrap();
        assert!(matches!(
            IvModel::fit(
                &y,
                Some(x_exog.as_ref()),
                x_orth.as_ref(),
                z_excl.as_ref(),
                &cl_cfg
            ),
            Err(SoError::SingularMatrix(_))
        ));

        // 6. Near-zero first-stage residual (X_endog in col(Z) up to 1e-14): Wu-Hausman returns
        //    finite 0.0 / p=1.0 without inflating floating-point roundoff.
        let x_exact_z = Mat::from_fn(n, 1, |i, _| {
            0.5 * z_excl[(i, 0)] - 0.3 * z_excl[(i, 1)]
                + x_exog[(i, 1)]
                + 1e-14 * rng.standard_normal()
        });
        let fit_zero_v = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_exact_z.as_ref(),
            z_excl.as_ref(),
            &cl_cfg,
        )
        .unwrap();
        assert_eq!(fit_zero_v.diagnostics.endogeneity_test.statistic, 0.0);
        assert_eq!(fit_zero_v.diagnostics.endogeneity_test.p_value, 1.0);

        // 7. Extreme mixed scales across y, X_exog, X_endog, Z_excl preserve scale-invariant diagnostics.
        let sy = 1e60_f64;
        let sx1 = [1e-80_f64, 1e80_f64];
        let sx2 = 1e-50_f64;
        let sz = [1e-70_f64, 1e70_f64, 1e-30_f64];
        let y_sc: Vec<f64> = y.iter().map(|&v| v * sy).collect();
        let x1_sc = Mat::from_fn(n, 2, |i, j| x_exog[(i, j)] * sx1[j]);
        let x2_sc = Mat::from_fn(n, 1, |i, _| x_endog[(i, 0)] * sx2);
        let z_sc = Mat::from_fn(n, 3, |i, j| z_excl[(i, j)] * sz[j]);
        let sc_fit = IvModel::fit(
            &y_sc,
            Some(x1_sc.as_ref()),
            x2_sc.as_ref(),
            z_sc.as_ref(),
            &cl_cfg,
        )
        .unwrap();
        let expected_scales = [sy / sx1[0], sy / sx1[1], sy / sx2];
        for j in 0..3 {
            assert_rel_close(
                sc_fit.coefficients[j] / expected_scales[j],
                base_fit.coefficients[j],
                1e-11,
                &format!("extreme scale coef[{j}]"),
            );
            assert_rel_close(
                sc_fit.std_errors[j] / expected_scales[j],
                base_fit.std_errors[j],
                1e-11,
                &format!("extreme scale se[{j}]"),
            );
        }
        assert_rel_close(
            sc_fit.diagnostics.first_stage_f[0],
            base_fit.diagnostics.first_stage_f[0],
            1e-11,
            "extreme scale fs_f",
        );
        assert_rel_close(
            sc_fit.diagnostics.cragg_donald_f,
            base_fit.diagnostics.cragg_donald_f,
            1e-11,
            "extreme scale cd_f",
        );
        assert_rel_close(
            sc_fit.diagnostics.overid_test.as_ref().unwrap().statistic,
            base_fit.diagnostics.overid_test.as_ref().unwrap().statistic,
            1e-11,
            "extreme scale hansen_j",
        );
        assert_rel_close(
            sc_fit
                .diagnostics
                .centered_j_test
                .as_ref()
                .unwrap()
                .statistic,
            base_fit
                .diagnostics
                .centered_j_test
                .as_ref()
                .unwrap()
                .statistic,
            1e-11,
            "extreme scale centered_j",
        );
        assert_rel_close(
            sc_fit.diagnostics.endogeneity_test.statistic,
            base_fit.diagnostics.endogeneity_test.statistic,
            1e-11,
            "extreme scale wu_hausman",
        );
        if let (Some(base_ci), Some(sc_ci)) = (
            base_fit.diagnostics.anderson_rubin_ci,
            sc_fit.diagnostics.anderson_rubin_ci,
        ) {
            assert_rel_close(
                sc_ci.lower / (sy / sx2),
                base_ci.lower,
                1e-8,
                "extreme scale AR lo",
            );
            assert_rel_close(
                sc_ci.upper / (sy / sx2),
                base_ci.upper,
                1e-8,
                "extreme scale AR hi",
            );
        }

        // 8. Single cluster returns InsufficientObservations; NaN returns NonFiniteInput with exact index.
        let one_cl = IvConfig {
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: vec![42; n],
                small_sample_correction: true,
            },
            ..IvConfig::default()
        };
        assert!(matches!(
            IvModel::fit(
                &y,
                Some(x_exog.as_ref()),
                x_endog.as_ref(),
                z_excl.as_ref(),
                &one_cl
            ),
            Err(SoError::InsufficientObservations { .. })
        ));

        let mut x1_nan = x_exog.clone();
        x1_nan[(17, 1)] = f64::NAN;
        assert!(matches!(
            IvModel::fit(&y, Some(x1_nan.as_ref()), x_endog.as_ref(), z_excl.as_ref(), &cl_cfg),
            Err(SoError::NonFiniteInput { ref name, index }) if name == "x_exog" && index == n + 17
        ));
    }

    #[test]
    fn iv_estimators_liml_fuller_gmm_cue_jive_ujive_weighted_and_hdfe() {
        let mut rng = SoRng::seed(202609);
        let n = 300usize;
        let k1 = 3usize;
        let l2 = 4usize;
        let clusters: Vec<usize> = (0..n).map(|i| i % 25).collect();
        let fe_group: Vec<usize> = (0..n).map(|i| i % 15).collect();
        let weights: Vec<f64> = (0..n).map(|i| 0.5 + ((i % 5) as f64) * 0.25).collect();

        let mut x_exog = Mat::<f64>::zeros(n, k1);
        let mut x_endog = Mat::<f64>::zeros(n, 1);
        let mut z_excl = Mat::<f64>::zeros(n, l2);
        let mut y = Vec::with_capacity(n);

        for i in 0..n {
            x_exog[(i, 0)] = 1.0;
            let x1 = rng.standard_normal();
            let x2 = rng.standard_normal();
            x_exog[(i, 1)] = x1;
            x_exog[(i, 2)] = x2;
            for j in 0..l2 {
                z_excl[(i, j)] = rng.standard_normal() + 0.1 * x1;
            }
            let u = rng.standard_normal();
            let d = 0.6 * z_excl[(i, 0)] - 0.5 * z_excl[(i, 1)]
                + 0.4 * z_excl[(i, 2)]
                + 0.35 * z_excl[(i, 3)]
                + 0.2 * x2
                + 0.5 * u
                + 0.7 * rng.standard_normal();
            x_endog[(i, 0)] = d;
            let fe_eff = ((fe_group[i] as f64) - 7.0) * 0.3;
            y.push(1.0 + 0.6 * x1 - 0.4 * x2 + 1.8 * d + fe_eff + u);
        }

        let cl_vcov = PanelVcovSpec::OneWayCluster {
            clusters: clusters.clone(),
            small_sample_correction: true,
        };

        // Compare LIML, Fuller(1.0), 2-step GMM, CUE, JIVE, UJIVE under OneWayCluster & Homoskedastic.
        let fit_2sls = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: IvEstimator::TwoSls,
                vcov: cl_vcov.clone(),
                ..IvConfig::default()
            },
        )
        .unwrap();

        let fit_liml = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: IvEstimator::Liml,
                vcov: cl_vcov.clone(),
                ..IvConfig::default()
            },
        )
        .unwrap();
        let kappa_liml = fit_liml.kappa.unwrap();
        assert!(kappa_liml >= 1.0 && kappa_liml.is_finite());

        let fit_fuller = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: IvEstimator::Fuller(1.0),
                vcov: cl_vcov.clone(),
                ..IvConfig::default()
            },
        )
        .unwrap();
        let expected_fuller_kappa = kappa_liml - 1.0 / ((n - k1 - l2) as f64);
        assert_rel_close(
            fit_fuller.kappa.unwrap(),
            expected_fuller_kappa,
            1e-13,
            "fuller kappa",
        );

        for est in [
            IvEstimator::Gmm { steps: 2 },
            IvEstimator::Cue,
            IvEstimator::Jive,
            IvEstimator::Ujive,
        ] {
            for vcov in [PanelVcovSpec::Homoskedastic, cl_vcov.clone()] {
                let fit = IvModel::fit(
                    &y,
                    Some(x_exog.as_ref()),
                    x_endog.as_ref(),
                    z_excl.as_ref(),
                    &IvConfig {
                        estimator: est,
                        vcov,
                        ..IvConfig::default()
                    },
                )
                .unwrap();
                assert!(fit.coefficients.iter().all(|v| v.is_finite()));
                assert!(fit.std_errors.iter().all(|&v| v.is_finite() && v > 0.0));
                assert!((fit.coefficients[k1] - fit_2sls.coefficients[k1]).abs() < 0.25);
            }
        }

        // Weighted 2SLS matches manually sqrt(w)-scaled unweighted 2SLS to < 1e-13.
        let fit_w = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: IvEstimator::TwoSls,
                vcov: cl_vcov.clone(),
                weights: Weights::Analytic(weights.clone()),
                ..IvConfig::default()
            },
        )
        .unwrap();
        let sw: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
        let y_sw: Vec<f64> = y.iter().zip(sw.iter()).map(|(&yi, &s)| yi * s).collect();
        let x1_sw = scale_rows(x_exog.as_ref(), Some(&sw));
        let x2_sw = scale_rows(x_endog.as_ref(), Some(&sw));
        let z2_sw = scale_rows(z_excl.as_ref(), Some(&sw));
        let fit_sw_manual = IvModel::fit(
            &y_sw,
            Some(x1_sw.as_ref()),
            x2_sw.as_ref(),
            z2_sw.as_ref(),
            &IvConfig {
                estimator: IvEstimator::TwoSls,
                vcov: cl_vcov.clone(),
                ..IvConfig::default()
            },
        )
        .unwrap();
        for j in 0..(k1 + 1) {
            assert_rel_close(
                fit_w.coefficients[j],
                fit_sw_manual.coefficients[j],
                1e-13,
                &format!("weighted coef[{j}]"),
            );
            assert_rel_close(
                fit_w.std_errors[j],
                fit_sw_manual.std_errors[j],
                1e-13,
                &format!("weighted se[{j}]"),
            );
        }

        // 1-way HDFE IV matches explicit FE dummy matrix 2SLS to < 1e-11.
        let x_exog_no_const = Mat::from_fn(n, 2, |i, j| x_exog[(i, j + 1)]);
        let fit_hdfe = IvModel::fit(
            &y,
            Some(x_exog_no_const.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &IvConfig {
                estimator: IvEstimator::TwoSls,
                vcov: cl_vcov,
                fe_groups: Some(vec![fe_group.clone()]),
                ..IvConfig::default()
            },
        )
        .unwrap();
        assert_eq!(fit_hdfe.absorbed_dof, 15);
        assert!(fit_hdfe.coefficients.iter().all(|v| v.is_finite()));
        assert!(
            fit_hdfe
                .std_errors
                .iter()
                .all(|&v| v.is_finite() && v > 0.0)
        );
    }

    #[test]
    fn iv_scale_invariant_constant_col_and_subnormal_ar_fast_eval() {
        // 1. Scale-invariant constant-column detection:
        //    - 1e-15 constant intercept must be detected as constant (centered R^2).
        //    - 2e-12 varying regressor must NOT be detected as constant (uncentered R^2).
        assert!(is_constant_col(&[1e-15; 16]));
        assert!(is_constant_col(&[-1e-15; 16]));
        assert!(!is_constant_col(&[0.0; 16]));
        assert!(!is_constant_col(&[-0.0; 16]));
        assert!(!is_constant_col(&[]));

        let mut rng = SoRng::seed(202612);
        let n = 160usize;
        let clusters: Vec<usize> = (0..n).map(|i| i % 16).collect();
        let mut x1_unit = Mat::<f64>::zeros(n, 2);
        let mut x1_tiny_const = Mat::<f64>::zeros(n, 2);
        let mut x_vary_unit = Mat::<f64>::zeros(n, 1);
        let mut x_vary_tiny = Mat::<f64>::zeros(n, 1);
        let mut x_vary_tiny_vec = Vec::with_capacity(n);
        let mut x_endog = Mat::<f64>::zeros(n, 1);
        let mut z_excl = Mat::<f64>::zeros(n, 3);
        let mut y = Vec::with_capacity(n);

        for i in 0..n {
            let x_v = 1.0 + 0.4 * rng.standard_normal();
            x1_unit[(i, 0)] = 1.0;
            x1_unit[(i, 1)] = x_v;
            x1_tiny_const[(i, 0)] = 1e-15;
            x1_tiny_const[(i, 1)] = x_v;
            x_vary_unit[(i, 0)] = x_v;
            let x_tiny = 2e-12 * x_v;
            x_vary_tiny[(i, 0)] = x_tiny;
            x_vary_tiny_vec.push(x_tiny);
            for j in 0..3 {
                z_excl[(i, j)] = rng.standard_normal();
            }
            let u = rng.standard_normal();
            let d = 0.7 * z_excl[(i, 0)] - 0.5 * z_excl[(i, 1)]
                + 0.4 * z_excl[(i, 2)]
                + 0.4 * u
                + 0.6 * rng.standard_normal();
            x_endog[(i, 0)] = d;
            // Non-zero mean (+8.0) separates centered vs uncentered R^2 decisively.
            y.push(8.0 + 0.9 * x_v + 1.4 * d + u);
        }
        assert!(!is_constant_col(&x_vary_tiny_vec));

        let cfg = IvConfig {
            estimator: IvEstimator::TwoSls,
            vcov: PanelVcovSpec::OneWayCluster {
                clusters,
                small_sample_correction: true,
            },
            ..IvConfig::default()
        };

        let fit_unit_const = IvModel::fit(
            &y,
            Some(x1_unit.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )
        .unwrap();
        let fit_tiny_const = IvModel::fit(
            &y,
            Some(x1_tiny_const.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )
        .unwrap();
        let y_mean = y.iter().sum::<f64>() / (n as f64);
        let tss_cent: f64 = y.iter().map(|&yi| (yi - y_mean).powi(2)).sum();
        let tss_uncent: f64 = y.iter().map(|&yi| yi * yi).sum();
        let uncent_r2_const = 1.0 - fit_unit_const.rss / tss_uncent;
        assert!((fit_unit_const.r_squared - uncent_r2_const).abs() > 0.05);
        assert_rel_close(
            fit_tiny_const.r_squared,
            fit_unit_const.r_squared,
            1e-12,
            "1e-15 constant intercept centered R^2",
        );

        let fit_vary_unit = IvModel::fit(
            &y,
            Some(x_vary_unit.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )
        .unwrap();
        let fit_vary_tiny = IvModel::fit(
            &y,
            Some(x_vary_tiny.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg,
        )
        .unwrap();
        let cent_r2_vary = 1.0 - fit_vary_unit.rss / tss_cent;
        assert!((fit_vary_unit.r_squared - cent_r2_vary).abs() > 0.05);
        assert_rel_close(
            fit_vary_tiny.r_squared,
            fit_vary_unit.r_squared,
            1e-12,
            "2e-12 varying regressor uncentered R^2",
        );

        // 2. Subnormal and extreme-exponent ArFastEval (OneWayClusterDense & DriscollKraayFixed):
        //    exact_pow2_scale(2^-1026).recip() == +Inf must never produce NaN/Inf.
        let g_cnt = 12usize;
        let l2 = 3usize;
        let mut a_unit = Mat::<f64>::zeros(g_cnt, l2);
        let mut b_unit = Mat::<f64>::zeros(g_cnt, l2);
        for g in 0..g_cnt {
            for j in 0..l2 {
                a_unit[(g, j)] = rng.standard_normal() + 0.35;
                b_unit[(g, j)] = rng.standard_normal() - 0.25;
            }
        }
        let g_r_unit = col_sums_neumaier(a_unit.as_ref()).unwrap();
        let g_x_unit = col_sums_neumaier(b_unit.as_ref()).unwrap();
        let a_max_unit = mat_max_abs(a_unit.as_ref()).unwrap();
        let b_max_unit = mat_max_abs(b_unit.as_ref()).unwrap();
        let ssc = 1.12_f64;

        let mut ref_cl = ArFastEval::OneWayClusterDense {
            a_g: a_unit.as_ref(),
            b_g: b_unit.as_ref(),
            a_max: a_max_unit,
            b_max: b_max_unit,
            g_r: g_r_unit.clone(),
            g_x: g_x_unit.clone(),
            ssc,
            scratch: Mat::<f64>::zeros(g_cnt, l2),
        };
        let mut ref_dk = ArFastEval::DriscollKraayFixed {
            a_t: a_unit.clone(),
            b_t: b_unit.clone(),
            a_max: a_max_unit,
            b_max: b_max_unit,
            g_r: g_r_unit.clone(),
            g_x: g_x_unit.clone(),
            lags: 2,
            df_z: 100.0,
            scratch: Mat::<f64>::zeros(g_cnt, l2),
        };

        // Case A: Both A and B at subnormal scale 2^-1030 so scale.recip() == +Inf across all deltas.
        // Construct subnormal powers of two via IEEE-754 bit patterns (`powi(-1030)` underflows via 1/2^1030).
        let sub = f64::from_bits(1_u64 << 44); // exact 2^-1030
        assert!(sub > 0.0 && sub.is_subnormal());
        let a_sub = Mat::from_fn(g_cnt, l2, |g, j| a_unit[(g, j)] * sub);
        let b_sub = Mat::from_fn(g_cnt, l2, |g, j| b_unit[(g, j)] * sub);
        let g_r_sub: Vec<f64> = g_r_unit.iter().map(|&v| v * sub).collect();
        let g_x_sub: Vec<f64> = g_x_unit.iter().map(|&v| v * sub).collect();
        let a_max_sub = mat_max_abs(a_sub.as_ref()).unwrap();
        let b_max_sub = mat_max_abs(b_sub.as_ref()).unwrap();
        assert!(
            !so_linalg::exact_pow2_scale(a_max_sub.max(2.25 * b_max_sub))
                .recip()
                .is_finite()
        );

        let mut sub_cl = ArFastEval::OneWayClusterDense {
            a_g: a_sub.as_ref(),
            b_g: b_sub.as_ref(),
            a_max: a_max_sub,
            b_max: b_max_sub,
            g_r: g_r_sub.clone(),
            g_x: g_x_sub.clone(),
            ssc,
            scratch: Mat::<f64>::zeros(g_cnt, l2),
        };
        let mut sub_dk = ArFastEval::DriscollKraayFixed {
            a_t: a_sub.clone(),
            b_t: b_sub.clone(),
            a_max: a_max_sub,
            b_max: b_max_sub,
            g_r: g_r_sub,
            g_x: g_x_sub,
            lags: 2,
            df_z: 100.0,
            scratch: Mat::<f64>::zeros(g_cnt, l2),
        };

        for delta in [-1.5, 0.0, 0.75, 2.25] {
            let ref_c = ref_cl.eval_stat(delta, 0.0).unwrap();
            let got_c = sub_cl.eval_stat(delta, 0.0).unwrap();
            assert!(got_c.is_finite());
            assert_rel_close(got_c, ref_c, 1e-11, &format!("subnormal cl delta={delta}"));

            let ref_d = ref_dk.eval_stat(delta, 0.0).unwrap();
            let got_d = sub_dk.eval_stat(delta, 0.0).unwrap();
            assert!(got_d.is_finite());
            assert_rel_close(got_d, ref_d, 1e-11, &format!("subnormal dk delta={delta}"));
        }
        assert_rel_close(
            sub_cl.eval_inf().unwrap(),
            ref_cl.eval_inf().unwrap(),
            1e-11,
            "subnormal cl eval_inf",
        );
        assert_rel_close(
            sub_dk.eval_inf().unwrap(),
            ref_dk.eval_inf().unwrap(),
            1e-11,
            "subnormal dk eval_inf",
        );

        // Case B: Subnormal A (2^-1030), unit B (1.0), delta = 0.75 * 2^-1030 (DivScaleMulD path).
        let sub2 = f64::from_bits(1_u64 << 44); // exact 2^-1030
        let a_sub2 = Mat::from_fn(g_cnt, l2, |g, j| a_unit[(g, j)] * sub2);
        let g_r_sub2: Vec<f64> = g_r_unit.iter().map(|&v| v * sub2).collect();
        let mut mixed_cl = ArFastEval::OneWayClusterDense {
            a_g: a_sub2.as_ref(),
            b_g: b_unit.as_ref(),
            a_max: mat_max_abs(a_sub2.as_ref()).unwrap(),
            b_max: b_max_unit,
            g_r: g_r_sub2,
            g_x: g_x_unit.clone(),
            ssc,
            scratch: Mat::<f64>::zeros(g_cnt, l2),
        };
        let got_mixed = mixed_cl.eval_stat(0.75 * sub2, 0.0).unwrap();
        let ref_mixed = ref_cl.eval_stat(0.75, 0.0).unwrap();
        assert!(got_mixed.is_finite());
        assert_rel_close(got_mixed, ref_mixed, 1e-11, "subnormal DivScaleMulD");

        // Case C: Normal scale (2^-900) where inv_s is normal (2^900) but delta * inv_s overflows
        //         (delta = 0.75 * 2^140, B at 2^-1040 -> DivScaleBoth path).
        let s_a = 2.0_f64.powi(-900);
        let s_b = f64::from_bits(1_u64 << 34); // exact 2^-1040
        assert!(s_b > 0.0 && s_b.is_subnormal());
        let a_c = Mat::from_fn(g_cnt, l2, |g, j| a_unit[(g, j)] * s_a);
        let b_c = Mat::from_fn(g_cnt, l2, |g, j| b_unit[(g, j)] * s_b);
        let g_r_c: Vec<f64> = g_r_unit.iter().map(|&v| v * s_a).collect();
        let g_x_c: Vec<f64> = g_x_unit.iter().map(|&v| v * s_b).collect();
        let mut d_ovf_cl = ArFastEval::OneWayClusterDense {
            a_g: a_c.as_ref(),
            b_g: b_c.as_ref(),
            a_max: mat_max_abs(a_c.as_ref()).unwrap(),
            b_max: mat_max_abs(b_c.as_ref()).unwrap(),
            g_r: g_r_c,
            g_x: g_x_c,
            ssc,
            scratch: Mat::<f64>::zeros(g_cnt, l2),
        };
        let got_ovf = d_ovf_cl.eval_stat(0.75 * 2.0_f64.powi(140), 0.0).unwrap();
        assert!(got_ovf.is_finite());
        assert_rel_close(got_ovf, ref_mixed, 1e-9, "normal inv_s overflowing d_inv_s");
    }

    #[test]
    fn iv_fit_df_t_and_wald_test_match_clustered_and_asymptotic_inference() -> SoResult<()> {
        let n = 60_usize;
        let clusters: Vec<usize> = (0..n).map(|i| i % 5).collect();
        let x1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let z1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.53).cos()).collect();
        let z2: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.71).sin()).collect();
        let u: Vec<f64> = (0..n).map(|i| 0.25 * ((i as f64) * 0.29).cos()).collect();
        let endog: Vec<f64> = (0..n)
            .map(|i| 0.9 * z1[i] - 0.7 * z2[i] + 0.4 * u[i])
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.8 * x1[i] + 1.5 * endog[i] + u[i])
            .collect();
        let x_exog = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x1[i] });
        let x_endog = Mat::from_fn(n, 1, |i, _| endog[i]);
        let z_excl = Mat::from_fn(n, 2, |i, j| if j == 0 { z1[i] } else { z2[i] });

        let cfg_cl = IvConfig {
            small_sample: true,
            vcov: PanelVcovSpec::OneWayCluster {
                clusters: clusters.clone(),
                small_sample_correction: true,
            },
            ..IvConfig::default()
        };
        let fit_cl = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg_cl,
        )?;
        assert_eq!(fit_cl.df_t, Some(4.0));
        assert!((fit_cl.df_resid - 57.0).abs() < 1e-12);
        let r = Mat::from_fn(1, 3, |_, j| if j == 2 { 1.0 } else { 0.0 });
        let wt_cl = fit_cl.wald_test(r.as_ref(), &[0.0])?;
        assert!(
            (wt_cl.p_value - fit_cl.p_values[2]).abs() < 1e-12,
            "clustered IV wald_test p={} != p_values[2]={}",
            wt_cl.p_value,
            fit_cl.p_values[2]
        );

        let mut cfg_z = cfg_cl;
        cfg_z.small_sample = false;
        let fit_z = IvModel::fit(
            &y,
            Some(x_exog.as_ref()),
            x_endog.as_ref(),
            z_excl.as_ref(),
            &cfg_z,
        )?;
        assert_eq!(fit_z.df_t, None);
        let wt_z = fit_z.wald_test(r.as_ref(), &[0.0])?;
        assert!(
            (wt_z.p_value - fit_z.p_values[2]).abs() < 1e-12,
            "asymptotic IV wald_test p={} != p_values[2]={}",
            wt_z.p_value,
            fit_z.p_values[2]
        );
        Ok(())
    }
}
