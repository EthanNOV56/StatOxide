//! Instrumental Variables econometrics (`linearmodels.iv` & Stata `ivreg2` parity):
//! 2SLS, LIML, Fuller($\alpha$), JIVE1, Kolesár (2013) UJIVE, 1-step/2-step/iterated
//! IV-GMM, and Continuously Updating Estimator (IV-CUE), with optional multi-way HDFE
//! absorption via [`so_linalg::HdfeSpec`], econometric formula support
//! (`y ~ x_exog | fe | (endog ~ z1 + z2)`), and complete weak-instrument /
//! overidentification / endogeneity diagnostics (first-stage $F$, Cragg–Donald $F$,
//! Kleibergen–Paap $rk$ Wald $F$, Anderson–Rubin test & 1D CI, Sargan / Hansen $J$ /
//! centered Hansen $J$, GMM C-statistic, and Wu–Hausman).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, MissingPolicy, SoError, SoResult, SummaryTable,
    TableView, VcovKind, validate_finite_slice, validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_formula::{Formula, FormulaEncoding};
use so_linalg::{
    ColPivQrSolver, HdfeSpec, LuSolver, Mat, MatRef, SvdSolver, SymEigSolver, col_ref_from_slice,
    col_to_vec, gram_xtx, mat_mul, mat_mul_t, mat_vec_mul, validate_finite_mat,
};
use so_optim::{
    DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, brent_root_try, minimize_bfgs,
    minimize_lbfgs,
};

use crate::panel::PanelVcovSpec;
use crate::utils::{
    CoefTableInput, SandwichInputs, build_summary_table, chi2_sf, column_equilibrated_qr,
    compute_panel_vcov, equilibrated_ls_vec, equilibrated_projected_qr_full_rank,
    equilibrated_xtx_inv, exact_pow2_scale, has_constant_column, invert_symmetric,
    is_fe_nested_in_cluster, mat_from_col_vecs, mat_to_col_vecs, normal_inference,
    psd_pinv_with_rank, quad_form, resolve_col_names, serde_mat, solve_equilibrated_symmetric_lu,
    std_errors_from_vcov, symmetrize, t_inference, validate_alpha, wald_linear_test,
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

/// Configuration for [`IvModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvConfig {
    /// Estimator variant (`TwoSls`, `Liml`, `Fuller(alpha)`, `Gmm { steps }`, `Cue`).
    pub estimator: IvEstimator,
    /// Covariance estimator specification (Homoskedastic, HC0–HC4, HAC, One-way/Multi-way Clustered, Driscoll–Kraay).
    pub vcov: PanelVcovSpec,
    /// Optional non-negative analytic observation weights.
    pub weights: Option<Vec<f64>>,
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
            weights: None,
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
    /// Residual degrees of freedom (`n_obs - rank - absorbed_dof`).
    pub df_resid: f64,
    /// Combined regressor names (`[x_exog..., x_endog...]`).
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via [`IvModel::fit_formula`].
    pub encoding: Option<FormulaEncoding>,
}

impl IvFit {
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
            Some(self.df_resid),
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
        Self::fit_inner(y, x_exog, x_endog, z_excl, config, None)
    }

    /// Fit an IV model from an econometric formula (e.g. `"y ~ x1 | fe1 + fe2 | (endog ~ z1 + z2)"`)
    /// against a zero-copy [`TableView`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on formula errors, missing IV block, or estimation failure.
    pub fn fit_formula(formula: &str, table: &TableView<'_>, config: &IvConfig) -> SoResult<IvFit> {
        let parsed = Formula::parse(formula)?;
        let dm = parsed.materialize(table, MissingPolicy::Omit)?;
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

        let mut cfg = config.clone();
        cfg.col_names = Some(names);
        if !dm.fe_groups.is_empty() {
            cfg.fe_groups = Some(dm.fe_groups.iter().map(|(_, v)| v.clone()).collect());
        }
        let orig_nrows = table.nrows();
        if dm.kept_rows.len() != orig_nrows {
            if let Some(ref w) = config.weights
                && w.len() == orig_nrows
            {
                cfg.weights = Some(dm.kept_rows.iter().map(|&i| w[i]).collect());
            }
            cfg.vcov = config.vcov.subset(&dm.kept_rows, orig_nrows)?;
        }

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

    fn fit_inner(
        y: &[f64],
        x_exog: Option<MatRef<'_, f64>>,
        x_endog: MatRef<'_, f64>,
        z_excl: MatRef<'_, f64>,
        config: &IvConfig,
        encoding: Option<FormulaEncoding>,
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
        validate_finite_mat("x_endog", x_endog)?;
        validate_finite_mat("z_excl", z_excl)?;

        let k1 = if let Some(xe) = x_exog {
            if xe.nrows() != n_input {
                return Err(SoError::DimensionMismatch {
                    context: "IvModel x_exog rows".to_owned(),
                    expected: n_input,
                    actual: xe.nrows(),
                });
            }
            validate_finite_mat("x_exog", xe)?;
            xe.ncols()
        } else {
            0usize
        };
        let k2 = x_endog.ncols();
        let l2 = z_excl.ncols();
        if l2 < k2 {
            return Err(SoError::InvalidInput(format!(
                "IvModel order condition violated: {l2} excluded instrument(s) < {k2} endogenous regressor(s)"
            )));
        }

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

        if let Some(ref w) = config.weights {
            if w.len() != n_input {
                return Err(SoError::DimensionMismatch {
                    context: "IvModel weights".to_owned(),
                    expected: n_input,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            for (i, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "IvModel weight at index {i} must be non-negative, got {wi}"
                    )));
                }
            }
        }

        // Step 1: Optional multi-way HDFE absorption across [y, x_exog, x_endog, z_excl].
        let fe_vecs = config.fe_groups.as_deref().unwrap_or(&[]);
        let (
            y_act,
            x_exog_act,
            x_endog_act,
            z_excl_act,
            active_indices,
            active_weights,
            absorbed_dof,
            n_singletons_dropped,
        ) = prepare_iv_matrices(y, x_exog, x_endog, z_excl, fe_vecs, config)?;

        let n = y_act.len();
        let active_vcov = config.vcov.subset(&active_indices, n_input)?;
        let fe_refs_orig: Vec<&[usize]> = fe_vecs.iter().map(Vec::as_slice).collect();

        // Whiten by sqrt(w) when analytic weights are provided.
        let sqrt_w: Option<Vec<f64>> = active_weights
            .as_ref()
            .map(|w| w.iter().map(|&wi| wi.sqrt()).collect());
        let y_w: Vec<f64> = match &sqrt_w {
            Some(sw) => y_act
                .iter()
                .zip(sw.iter())
                .map(|(&yi, &s)| s * yi)
                .collect(),
            None => y_act.clone(),
        };
        let x_exog_w = x_exog_act
            .as_ref()
            .map(|m| scale_rows(m.as_ref(), sqrt_w.as_deref()));
        let x_endog_w = scale_rows(x_endog_act.as_ref(), sqrt_w.as_deref());
        let z_excl_w = scale_rows(z_excl_act.as_ref(), sqrt_w.as_deref());

        // Assemble X = [X_exog, X_endog] (n x k) and Z = [X_exog, Z_excl] (n x L).
        let x_mat = hcat_opt(x_exog_w.as_ref().map(Mat::as_ref), x_endog_w.as_ref());
        let z_mat = hcat_opt(x_exog_w.as_ref().map(Mat::as_ref), z_excl_w.as_ref());

        // First-stage projection via column-equilibrated rank-revealing QR of Z.
        let l_z = z_mat.ncols();
        let mut z_scales = Vec::with_capacity(l_z);
        for j in 0..l_z {
            let mut ss = 0.0_f64;
            for i in 0..n {
                let v = z_mat[(i, j)];
                ss += v * v;
            }
            z_scales.push(exact_pow2_scale(ss.sqrt()));
        }
        let z_eq = Mat::from_fn(n, l_z, |i, j| z_mat[(i, j)] / z_scales[j]);
        let qr_z = ColPivQrSolver::factor(z_eq.as_ref(), None)?;
        let z_rank = qr_z.rank();
        if z_rank < k {
            return Err(SoError::SingularMatrix(format!(
                "IvModel instrument matrix Z has rank {z_rank} < {k} regressors"
            )));
        }
        let pi_eq = qr_z.solve_ls_mat(x_mat.as_ref())?;
        let x_hat = mat_mul(z_eq.as_ref(), pi_eq.as_ref())?;

        let (qr_xhat, xhat_scales) = equilibrated_projected_qr_full_rank(
            x_mat.as_ref(),
            x_hat.as_ref(),
            "IvModel projected design X_hat",
        )?;
        let rank = qr_xhat.rank();

        let df_resid = (n as f64) - (rank as f64) - (absorbed_dof as f64);
        if df_resid <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "IvModel residual degrees of freedom".to_owned(),
                required: rank + absorbed_dof + 1,
                actual: n,
            });
        }

        let df_resid_vcov = compute_iv_vcov_df(
            n,
            rank,
            absorbed_dof,
            &fe_refs_orig,
            &active_indices,
            &active_vcov,
            config.nested_fe_dof_adjust,
        )?;

        let beta_2sls = equilibrated_ls_vec(&qr_xhat, &xhat_scales, &y_w)?;
        let bread_2sls = equilibrated_xtx_inv(&qr_xhat, &xhat_scales)?;
        let hat_xhat = qr_xhat.hat_diag()?;

        // Dispatch by estimator family.
        let (coefficients, vcov, df_t_opt, kappa, gmm_objective) = match config.estimator {
            IvEstimator::TwoSls => {
                let resid = compute_resid(&y_w, x_mat.as_ref(), &beta_2sls)?;
                let rss: f64 = resid.iter().map(|&e| e * e).sum();
                let sigma2 = if config.small_sample {
                    rss / df_resid
                } else {
                    rss / (n as f64)
                };
                let scores = Mat::from_fn(n, k, |i, j| x_hat[(i, j)] * resid[i]);
                let (v, df_t) = compute_panel_vcov(&SandwichInputs {
                    bread: bread_2sls.as_ref(),
                    scores: scores.as_ref(),
                    spec: &active_vcov,
                    df_resid: if config.small_sample {
                        df_resid_vcov
                    } else {
                        n as f64
                    },
                    sigma2: Some(sigma2),
                    hat_diag: Some(&hat_xhat),
                })?;
                (beta_2sls, v, df_t, Some(1.0), None)
            }
            IvEstimator::Liml | IvEstimator::Fuller(_) => {
                let kappa_min = compute_liml_kappa(
                    &y_w,
                    x_exog_w.as_ref().map(Mat::as_ref),
                    x_endog_w.as_ref(),
                    z_eq.as_ref(),
                    &qr_z,
                )?;
                let kappa_val = match config.estimator {
                    IvEstimator::Fuller(alpha_f) => {
                        let df_z = (n as f64) - (z_rank as f64) - (absorbed_dof as f64);
                        if df_z <= 0.0 {
                            return Err(SoError::InsufficientObservations {
                                context: "Fuller k-class denominator n - L - K_FE".to_owned(),
                                required: z_rank + absorbed_dof + 1,
                                actual: n,
                            });
                        }
                        kappa_min - alpha_f / df_z
                    }
                    _ => kappa_min,
                };

                let xtx = gram_xtx(x_mat.as_ref())?;
                let xhat_t_xhat = gram_xtx(x_hat.as_ref())?;
                let mut h_k = Mat::from_fn(k, k, |i, j| {
                    (1.0 - kappa_val) * xtx[(i, j)] + kappa_val * xhat_t_xhat[(i, j)]
                });
                symmetrize(&mut h_k);
                let xty = mat_vec_mul(x_mat.as_ref().transpose(), &y_w)?;
                let xhat_ty = mat_vec_mul(x_hat.as_ref().transpose(), &y_w)?;
                let rhs_k: Vec<f64> = xty
                    .iter()
                    .zip(xhat_ty.iter())
                    .map(|(&a, &b)| (1.0 - kappa_val) * a + kappa_val * b)
                    .collect();
                let beta_k =
                    solve_equilibrated_symmetric_lu(h_k.as_ref(), &rhs_k, "IvModel k-class")?;

                let resid = compute_resid(&y_w, x_mat.as_ref(), &beta_k)?;
                let rss: f64 = resid.iter().map(|&e| e * e).sum();
                let sigma2 = if config.small_sample {
                    rss / df_resid
                } else {
                    rss / (n as f64)
                };
                let scores = Mat::from_fn(n, k, |i, j| x_hat[(i, j)] * resid[i]);
                let (v, df_t) = compute_panel_vcov(&SandwichInputs {
                    bread: bread_2sls.as_ref(),
                    scores: scores.as_ref(),
                    spec: &active_vcov,
                    df_resid: if config.small_sample {
                        df_resid_vcov
                    } else {
                        n as f64
                    },
                    sigma2: Some(sigma2),
                    hat_diag: Some(&hat_xhat),
                })?;
                (beta_k, v, df_t, Some(kappa_val), None)
            }
            IvEstimator::Gmm { steps } => {
                let ctx = GmmSolveCtx {
                    y: &y_w,
                    x: x_mat.as_ref(),
                    z: z_mat.as_ref(),
                    beta_init: &beta_2sls,
                    vcov_spec: &active_vcov,
                    config,
                    df_resid_vcov,
                };
                let (beta_gmm, v_gmm, df_t, q_obj) = solve_iv_gmm(&ctx, steps)?;
                (beta_gmm, v_gmm, df_t, None, Some(q_obj))
            }
            IvEstimator::Cue => {
                let ctx = GmmSolveCtx {
                    y: &y_w,
                    x: x_mat.as_ref(),
                    z: z_mat.as_ref(),
                    beta_init: &beta_2sls,
                    vcov_spec: &active_vcov,
                    config,
                    df_resid_vcov,
                };
                let (beta_cue, v_cue, df_t, q_obj) = solve_iv_cue(&ctx)?;
                (beta_cue, v_cue, df_t, None, Some(q_obj))
            }
            IvEstimator::Jive | IvEstimator::Ujive => {
                let (beta_j, v_j, df_t) = solve_iv_jive(&JiveSolveCtx {
                    y: &y_w,
                    x: x_mat.as_ref(),
                    x_exog: x_exog_w.as_ref().map(Mat::as_ref),
                    x_endog: x_endog_w.as_ref(),
                    x_hat: x_hat.as_ref(),
                    qr_z: &qr_z,
                    vcov_spec: &active_vcov,
                    small_sample: config.small_sample,
                    df_resid,
                    df_resid_vcov,
                    is_ujive: matches!(config.estimator, IvEstimator::Ujive),
                })?;
                (beta_j, v_j, df_t, None, None)
            }
        };

        let residuals = compute_resid(&y_w, x_mat.as_ref(), &coefficients)?;
        let rss: f64 = residuals.iter().map(|&e| e * e).sum();
        let sigma = (rss / df_resid).max(0.0).sqrt();

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (statistics, p_values, conf_int) = if config.small_sample {
            let df_t = df_t_opt.unwrap_or(df_resid);
            t_inference(&coefficients, &std_errors, df_t, config.alpha)?
        } else {
            normal_inference(&coefficients, &std_errors, config.alpha)?
        };

        // Structural R^2 (centered around mean if intercept present or FEs absent).
        let tss: f64 = if fe_vecs.is_empty() && has_constant_column(x_mat.as_ref()) {
            let y_mean = y_w.iter().sum::<f64>() / (n as f64);
            y_w.iter().map(|&yi| (yi - y_mean).powi(2)).sum()
        } else {
            y_w.iter().map(|&yi| yi * yi).sum()
        };
        let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };

        // Full weak-IV, overidentification, and endogeneity diagnostics.
        let diagnostics = compute_iv_diagnostics(&IvDiagInputs {
            y: &y_w,
            x_exog: x_exog_w.as_ref().map(Mat::as_ref),
            x_endog: x_endog_w.as_ref(),
            z_excl: z_excl_w.as_ref(),
            z_full: z_mat.as_ref(),
            x_hat: x_hat.as_ref(),
            resid: &residuals,
            vcov_spec: &active_vcov,
            absorbed_dof,
            df_resid_vcov,
            alpha: config.alpha,
            is_gmm_or_cue: matches!(config.estimator, IvEstimator::Gmm { .. } | IvEstimator::Cue),
        })?;

        Ok(IvFit {
            coefficients,
            vcov,
            vcov_kind: active_vcov.to_vcov_kind(),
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
            col_names,
            encoding,
        })
    }
}

struct PreparedIvData {
    y: Vec<f64>,
    x_exog: Option<Mat<f64>>,
    x_endog: Mat<f64>,
    z_excl: Mat<f64>,
    active_indices: Vec<usize>,
    active_weights: Option<Vec<f64>>,
    absorbed_dof: usize,
    n_singletons_dropped: usize,
}

type PreparedIvTuple = (
    Vec<f64>,
    Option<Mat<f64>>,
    Mat<f64>,
    Mat<f64>,
    Vec<usize>,
    Option<Vec<f64>>,
    usize,
    usize,
);

fn prepare_iv_matrices(
    y: &[f64],
    x_exog: Option<MatRef<'_, f64>>,
    x_endog: MatRef<'_, f64>,
    z_excl: MatRef<'_, f64>,
    fe_vecs: &[Vec<usize>],
    config: &IvConfig,
) -> SoResult<PreparedIvTuple> {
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
        if let Some(ref w) = config.weights {
            spec = spec.with_weights(w)?;
        }

        let mut all_cols: Vec<Vec<f64>> = Vec::with_capacity(1 + k1 + k2 + l2);
        all_cols.push(y.to_vec());
        if let Some(xe) = x_exog {
            all_cols.extend(mat_to_col_vecs(xe));
        }
        all_cols.extend(mat_to_col_vecs(x_endog));
        all_cols.extend(mat_to_col_vecs(z_excl));

        let col_refs: Vec<&[f64]> = all_cols.iter().map(Vec::as_slice).collect();
        let out = spec.demean_columns(&col_refs)?;
        let n_act = out.info.n_active;
        let act_idx: Vec<usize> = out
            .info
            .active_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| a.then_some(i))
            .collect();
        let act_w = config
            .weights
            .as_ref()
            .map(|w| act_idx.iter().map(|&i| w[i]).collect::<Vec<f64>>());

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
            absorbed_dof: out.info.absorbed_dof,
            n_singletons_dropped: out.info.n_singletons_dropped,
        }
    } else {
        let act_idx: Vec<usize> = match &config.weights {
            Some(w) => w
                .iter()
                .enumerate()
                .filter_map(|(i, &wi)| (wi > 0.0).then_some(i))
                .collect(),
            None => (0..n_input).collect(),
        };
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
        let act_w = config
            .weights
            .as_ref()
            .map(|w| act_idx.iter().map(|&i| w[i]).collect::<Vec<f64>>());

        PreparedIvData {
            y: y_a,
            x_exog: xe_a,
            x_endog: endog_a,
            z_excl: z_a,
            active_indices: act_idx,
            active_weights: act_w,
            absorbed_dof: 0,
            n_singletons_dropped: 0,
        }
    };

    Ok((
        data.y,
        data.x_exog,
        data.x_endog,
        data.z_excl,
        data.active_indices,
        data.active_weights,
        data.absorbed_dof,
        data.n_singletons_dropped,
    ))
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
    n_active: usize,
    rank: usize,
    absorbed_dof: usize,
    fe_groups: &[&[usize]],
    active_indices: &[usize],
    active_vcov: &PanelVcovSpec,
    nested_fe_dof_adjust: bool,
) -> SoResult<f64> {
    let base_df = (n_active as f64) - (rank as f64) - (absorbed_dof as f64);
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
    Ok(((n_active as f64) - (rank as f64) - (eff_fe as f64)).max(1.0))
}

/// Exact smallest generalized eigenvalue $\kappa_{\min} = \lambda_{\min}(W_1^{-1} W_0)$ for LIML / Fuller.
fn compute_liml_kappa(
    y: &[f64],
    x_exog: Option<MatRef<'_, f64>>,
    x_endog: MatRef<'_, f64>,
    z_mat: MatRef<'_, f64>,
    qr_z: &ColPivQrSolver,
) -> SoResult<f64> {
    let n = y.len();
    let k2 = x_endog.ncols();
    let m_dim = 1 + k2;
    let y1_raw = Mat::from_fn(
        n,
        m_dim,
        |i, j| if j == 0 { y[i] } else { x_endog[(i, j - 1)] },
    );
    // Column-equilibrate Y_1 = [y, X_endog] (eigenvalues of W_1^{-1} W_0 are strictly invariant).
    let mut y1_scales = Vec::with_capacity(m_dim);
    for j in 0..m_dim {
        let mut ss = 0.0_f64;
        for i in 0..n {
            let v = y1_raw[(i, j)];
            ss += v * v;
        }
        let norm = ss.sqrt();
        y1_scales.push(if norm.is_finite() && norm > 0.0 {
            exact_pow2_scale(norm)
        } else {
            1.0
        });
    }
    let y1 = Mat::from_fn(n, m_dim, |i, j| y1_raw[(i, j)] / y1_scales[j]);

    let m_x1_y1 = partial_out_exog(y1.as_ref(), x_exog)?;
    let coef_z = qr_z.solve_ls_mat(y1.as_ref())?;
    let proj_z = mat_mul(z_mat, coef_z.as_ref())?;
    let m_z_y1 = Mat::from_fn(n, m_dim, |i, j| y1[(i, j)] - proj_z[(i, j)]);

    let w0 = gram_xtx(m_x1_y1.as_ref())?;
    let w1 = gram_xtx(m_z_y1.as_ref())?;
    let w1_inv_sqrt = sym_inv_sqrt(w1.as_ref())?;

    let tmp = mat_mul(w1_inv_sqrt.as_ref(), w0.as_ref())?;
    let mut s_mat = mat_mul(tmp.as_ref(), w1_inv_sqrt.as_ref())?;
    symmetrize(&mut s_mat);
    let eig = SymEigSolver::factor(s_mat.as_ref())?;
    let kappa_min = eig.eigenvalues().first().copied().unwrap_or(1.0).max(1.0);
    Ok(kappa_min)
}

/// Compute moment covariance matrix $\hat{S} \in \mathbb{R}^{L \times L}$ for GMM / CUE / Hansen $J$.
fn compute_moment_cov(
    z: MatRef<'_, f64>,
    resid: &[f64],
    spec: &PanelVcovSpec,
    df_resid: f64,
) -> SoResult<(Mat<f64>, Option<f64>)> {
    compute_moment_cov_ext(z, resid, spec, df_resid, false)
}

/// Compute uncentered (`centered == false`) or centered (`centered == true`) moment covariance
/// matrix $\hat{S} \in \mathbb{R}^{L \times L}$ using scores $g_i = z_i e_i$ (or $g_i - \bar{g}$).
fn compute_moment_cov_ext(
    z: MatRef<'_, f64>,
    resid: &[f64],
    spec: &PanelVcovSpec,
    df_resid: f64,
    centered: bool,
) -> SoResult<(Mat<f64>, Option<f64>)> {
    let n = z.nrows();
    let l = z.ncols();
    let eye = Mat::<f64>::identity(l, l);

    if centered {
        let nf = n.max(1) as f64;
        let g_sum = mat_vec_mul(z.transpose(), resid)?;
        let g_mean: Vec<f64> = g_sum.iter().map(|&v| v / nf).collect();
        let scores = Mat::from_fn(n, l, |i, j| z[(i, j)] * resid[i] - g_mean[j]);
        return match spec {
            PanelVcovSpec::Homoskedastic
            | PanelVcovSpec::HC0
            | PanelVcovSpec::HC2
            | PanelVcovSpec::HC3
            | PanelVcovSpec::HC4 => {
                let mut s = gram_xtx(scores.as_ref())?;
                symmetrize(&mut s);
                Ok((s, Some(df_resid)))
            }
            _ => compute_panel_vcov(&SandwichInputs {
                bread: eye.as_ref(),
                scores: scores.as_ref(),
                spec,
                df_resid,
                sigma2: None,
                hat_diag: None,
            }),
        };
    }

    match spec {
        PanelVcovSpec::Homoskedastic => {
            let rss: f64 = resid.iter().map(|&e| e * e).sum();
            let s2 = rss / (n as f64);
            let ztz = gram_xtx(z)?;
            let mut s = Mat::from_fn(l, l, |i, j| s2 * ztz[(i, j)]);
            symmetrize(&mut s);
            Ok((s, Some(df_resid)))
        }
        PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4 => {
            // Use HC0 on instrument moments (leverage of Z may equal 1 on dummies).
            let scores = Mat::from_fn(n, l, |i, j| z[(i, j)] * resid[i]);
            let mut s = gram_xtx(scores.as_ref())?;
            symmetrize(&mut s);
            Ok((s, Some(df_resid)))
        }
        _ => {
            let scores = Mat::from_fn(n, l, |i, j| z[(i, j)] * resid[i]);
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

struct JiveSolveCtx<'a> {
    y: &'a [f64],
    x: MatRef<'a, f64>,
    x_exog: Option<MatRef<'a, f64>>,
    x_endog: MatRef<'a, f64>,
    x_hat: MatRef<'a, f64>,
    qr_z: &'a ColPivQrSolver,
    vcov_spec: &'a PanelVcovSpec,
    small_sample: bool,
    df_resid: f64,
    df_resid_vcov: f64,
    is_ujive: bool,
}

/// Angrist–Imbens–Krueger (1999) JIVE1 and Kolesár (2013) UJIVE estimators with exact
/// homoskedastic / heteroskedasticity- / HAC- / cluster-robust covariance.
fn solve_iv_jive(ctx: &JiveSolveCtx<'_>) -> SoResult<(Vec<f64>, Mat<f64>, Option<f64>)> {
    let n = ctx.y.len();
    let k = ctx.x.ncols();
    let k1 = ctx.x_exog.map_or(0, |m| m.ncols());

    let h_z = ctx.qr_z.hat_diag()?;
    for (i, &hi) in h_z.iter().enumerate() {
        if 1.0 - hi <= 1e-10 {
            return Err(SoError::SingularMatrix(format!(
                "JIVE/UJIVE: instrument leverage h_ii = {hi:.6} at observation {i} leaves singular leave-one-out projection"
            )));
        }
    }

    // Build leave-one-out instrument matrix W (n x k).
    let w_mat = if ctx.is_ujive
        && let Some(xe) = ctx.x_exog
        && k1 > 0
    {
        let (qr_x1, xe_eq, _) = column_equilibrated_qr(xe)?;
        let h_x1 = qr_x1.hat_diag()?;
        for (i, &hi) in h_x1.iter().enumerate() {
            if 1.0 - hi <= 1e-10 {
                return Err(SoError::SingularMatrix(format!(
                    "UJIVE: exogenous control leverage h_ii = {hi:.6} at observation {i} leaves singular leave-one-out projection"
                )));
            }
        }
        let coef_x1 = qr_x1.solve_ls_mat(ctx.x_endog)?;
        let px1_x2 = mat_mul(xe_eq.as_ref(), coef_x1.as_ref())?;

        Mat::from_fn(n, k, |i, j| {
            if j < k1 {
                ctx.x[(i, j)]
            } else {
                let c = j - k1;
                let x2_ij = ctx.x_endog[(i, c)];
                let loo_z = (ctx.x_hat[(i, j)] - h_z[i] * x2_ij) / (1.0 - h_z[i]);
                let loo_x1 = (px1_x2[(i, c)] - h_x1[i] * x2_ij) / (1.0 - h_x1[i]);
                loo_z - loo_x1
            }
        })
    } else {
        // JIVE1 (or UJIVE with no exogenous controls): exogenous columns are preserved exactly.
        Mat::from_fn(n, k, |i, j| {
            if j < k1 {
                ctx.x[(i, j)]
            } else {
                let x_ij = ctx.x[(i, j)];
                (ctx.x_hat[(i, j)] - h_z[i] * x_ij) / (1.0 - h_z[i])
            }
        })
    };

    // Solve (W' X) beta = W' y; note W' X is generally asymmetric so use LU / SVD.
    let wtx = mat_mul(w_mat.as_ref().transpose(), ctx.x)?;
    let wty = mat_vec_mul(w_mat.as_ref().transpose(), ctx.y)?;
    let a_inv = invert_general(wtx.as_ref())?;
    let beta = mat_vec_mul(a_inv.as_ref(), &wty)?;

    let resid = compute_resid(ctx.y, ctx.x, &beta)?;
    let rss: f64 = resid.iter().map(|&e| e * e).sum();
    let sigma2 = if ctx.small_sample {
        rss / ctx.df_resid
    } else {
        rss / (n as f64)
    };

    if matches!(ctx.vcov_spec, PanelVcovSpec::Homoskedastic) {
        // Exact JIVE homoskedastic covariance: sigma^2 * (W'X)^{-1} (W'W) (X'W)^{-1}.
        let wtw = gram_xtx(w_mat.as_ref())?;
        let meat = Mat::from_fn(k, k, |i, j| sigma2 * wtw[(i, j)]);
        let am = mat_mul(a_inv.as_ref(), meat.as_ref())?;
        let mut vcov = mat_mul_t(am.as_ref(), a_inv.as_ref())?;
        symmetrize(&mut vcov);
        let df_t = if ctx.df_resid.is_finite() && ctx.df_resid > 0.0 {
            Some(ctx.df_resid)
        } else {
            None
        };
        return Ok((beta, vcov, df_t));
    }

    let scores = Mat::from_fn(n, k, |i, j| w_mat[(i, j)] * resid[i]);
    let hat_w = if matches!(
        ctx.vcov_spec,
        PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4
    ) {
        let (qr_w, _, _) = column_equilibrated_qr(w_mat.as_ref())?;
        Some(qr_w.hat_diag()?)
    } else {
        None
    };
    let (vcov, df_t) = compute_panel_vcov(&SandwichInputs {
        bread: a_inv.as_ref(),
        scores: scores.as_ref(),
        spec: ctx.vcov_spec,
        df_resid: if ctx.small_sample {
            ctx.df_resid_vcov
        } else {
            n as f64
        },
        sigma2: Some(sigma2),
        hat_diag: hat_w.as_deref(),
    })?;
    Ok((beta, vcov, df_t))
}

struct GmmSolveCtx<'a> {
    y: &'a [f64],
    x: MatRef<'a, f64>,
    z: MatRef<'a, f64>,
    beta_init: &'a [f64],
    vcov_spec: &'a PanelVcovSpec,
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
        let (s_mat, _) = compute_moment_cov(ctx.z, &resid, ctx.vcov_spec, ctx.df_resid_vcov)?;
        w_mat = invert_symmetric(s_mat.as_ref())?;

        let wztx = mat_mul(w_mat.as_ref(), ztx.as_ref())?;
        let mut denom = mat_mul(ztx.as_ref().transpose(), wztx.as_ref())?;
        symmetrize(&mut denom);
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
    let (s_final, df_t_opt) = compute_moment_cov(ctx.z, &resid, ctx.vcov_spec, ctx.df_resid_vcov)?;
    let wztx = mat_mul(w_mat.as_ref(), ztx.as_ref())?;
    let mut denom = mat_mul(ztx.as_ref().transpose(), wztx.as_ref())?;
    symmetrize(&mut denom);
    let bread = invert_symmetric(denom.as_ref())?;

    let q_mat = mat_mul(ztx.as_ref().transpose(), w_mat.as_ref())?; // k x l
    let qs = mat_mul(q_mat.as_ref(), s_final.as_ref())?;
    let meat = mat_mul_t(qs.as_ref(), q_mat.as_ref())?;
    let bm = mat_mul(bread.as_ref(), meat.as_ref())?;
    let mut vcov = mat_mul_t(bm.as_ref(), bread.as_ref())?;
    symmetrize(&mut vcov);

    let g_vec = mat_vec_mul(ctx.z.transpose(), &resid)?;
    let q_obj = quad_form(&g_vec, w_mat.as_ref()).max(0.0);
    Ok((beta, vcov, df_t_opt, q_obj))
}

struct CueObjective<'a> {
    y: &'a [f64],
    x: MatRef<'a, f64>,
    z: MatRef<'a, f64>,
    ztx: Mat<f64>,
    vcov_spec: &'a PanelVcovSpec,
    df_resid: f64,
}

impl CueObjective<'_> {
    fn eval_core(&self, beta: &[f64]) -> SoResult<(f64, Vec<f64>, Vec<f64>)> {
        let resid = compute_resid(self.y, self.x, beta)?;
        let g = mat_vec_mul(self.z.transpose(), &resid)?;
        let (s_mat, _) = compute_moment_cov(self.z, &resid, self.vcov_spec, self.df_resid)?;
        let s_inv = invert_symmetric(s_mat.as_ref())?;
        let w = mat_vec_mul(s_inv.as_ref(), &g)?;
        let q: f64 = g.iter().zip(w.iter()).map(|(&gi, &wi)| gi * wi).sum();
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
        let n = self.y.len();

        match self.vcov_spec {
            PanelVcovSpec::Homoskedastic => {
                let dg_term = mat_vec_mul(self.ztx.as_ref().transpose(), &w)?;
                let zw = mat_vec_mul(self.z, &w)?;
                let zw_sq: f64 = zw.iter().map(|&v| v * v).sum();
                let rss: f64 = resid.iter().map(|&e| e * e).sum();
                let y_ss: f64 = self.y.iter().map(|&v| v * v).sum();
                let nf = n as f64;
                let s_factor = if rss > 1e-30 * y_ss.max(f64::MIN_POSITIVE) {
                    (2.0 / nf) * zw_sq
                } else {
                    0.0
                };
                let x_t_e = mat_vec_mul(self.x.transpose(), &resid)?;
                for j in 0..k {
                    grad[j] = -2.0 * dg_term[j] + s_factor * x_t_e[j];
                }
            }
            PanelVcovSpec::HC0
            | PanelVcovSpec::HC1
            | PanelVcovSpec::HC2
            | PanelVcovSpec::HC3
            | PanelVcovSpec::HC4 => {
                let dg_term = mat_vec_mul(self.ztx.as_ref().transpose(), &w)?;
                let zw = mat_vec_mul(self.z, &w)?;
                let scale = if matches!(self.vcov_spec, PanelVcovSpec::HC1) {
                    (n as f64) / self.df_resid
                } else {
                    1.0
                };
                let weight_i: Vec<f64> = resid
                    .iter()
                    .zip(zw.iter())
                    .map(|(&ei, &zwi)| 2.0 * scale * ei * zwi * zwi)
                    .collect();
                let ds_term = mat_vec_mul(self.x.transpose(), &weight_i)?;
                for j in 0..k {
                    grad[j] = -2.0 * dg_term[j] + ds_term[j];
                }
            }
            PanelVcovSpec::OneWayCluster {
                clusters,
                small_sample_correction,
            } => {
                let dg_term = mat_vec_mul(self.ztx.as_ref().transpose(), &w)?;
                let zw = mat_vec_mul(self.z, &w)?;
                let mut cl_sum: BTreeMap<usize, f64> = BTreeMap::new();
                for (i, &cid) in clusters.iter().enumerate() {
                    *cl_sum.entry(cid).or_insert(0.0) += resid[i] * zw[i];
                }
                let g_cnt = cl_sum.len();
                let ssc = if *small_sample_correction && g_cnt >= 2 {
                    let gf = g_cnt as f64;
                    let nf = n as f64;
                    (gf / (gf - 1.0)) * ((nf - 1.0) / self.df_resid)
                } else {
                    1.0
                };
                let weight_i: Vec<f64> = clusters
                    .iter()
                    .enumerate()
                    .map(|(i, &cid)| {
                        let ac = cl_sum.get(&cid).copied().unwrap_or(0.0);
                        2.0 * ssc * ac * zw[i]
                    })
                    .collect();
                let ds_term = mat_vec_mul(self.x.transpose(), &weight_i)?;
                for j in 0..k {
                    grad[j] = -2.0 * dg_term[j] + ds_term[j];
                }
            }
            PanelVcovSpec::Hac { .. }
            | PanelVcovSpec::MultiWayCluster { .. }
            | PanelVcovSpec::DriscollKraay { .. } => {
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

/// Exact power-of-two column RMS scaling factors for a matrix (`1.0` fallback on zero columns).
fn col_rms_scales(m: MatRef<'_, f64>) -> Vec<f64> {
    let n = m.nrows().max(1) as f64;
    let p = m.ncols();
    let mut scales = Vec::with_capacity(p);
    for j in 0..p {
        let mut ss = 0.0_f64;
        for i in 0..m.nrows() {
            let v = m[(i, j)];
            ss += v * v;
        }
        let rms = (ss / n).sqrt();
        scales.push(if rms > 0.0 && rms.is_finite() {
            exact_pow2_scale(rms)
        } else {
            1.0
        });
    }
    scales
}

fn solve_iv_cue(ctx: &GmmSolveCtx<'_>) -> SoResult<IvEstimateTuple> {
    let n = ctx.y.len();
    let k = ctx.x.ncols();
    let l = ctx.z.ncols();

    // Standardize y, X, and Z by exact power-of-two column RMS so CUE is strictly scale-invariant
    // and well-conditioned across arbitrary scales (e.g. 1e-14..1e14).
    let sy_rms = (ctx.y.iter().map(|&v| v * v).sum::<f64>() / (n.max(1) as f64)).sqrt();
    let sy = if sy_rms > 0.0 && sy_rms.is_finite() {
        exact_pow2_scale(sy_rms)
    } else {
        1.0
    };
    let sx = col_rms_scales(ctx.x);
    let sz = col_rms_scales(ctx.z);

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
        vcov_spec: ctx.vcov_spec,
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
        vcov_spec: ctx.vcov_spec,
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
        compute_moment_cov(z_std.as_ref(), &resid_std, ctx.vcov_spec, ctx.df_resid_vcov)?;
    let w_final_std = invert_symmetric(s_final_std.as_ref())?;
    let wztx_std = mat_mul(w_final_std.as_ref(), ztx_std.as_ref())?;
    let mut denom_std = mat_mul(ztx_std.as_ref().transpose(), wztx_std.as_ref())?;
    symmetrize(&mut denom_std);
    let vcov_std = invert_symmetric(denom_std.as_ref())?;
    let mut vcov = Mat::from_fn(k, k, |i, j| vcov_std[(i, j)] * (sy * sy) / (sx[i] * sx[j]));
    symmetrize(&mut vcov);

    Ok((beta_cue, vcov, df_t, best_val))
}

struct IvDiagInputs<'a> {
    y: &'a [f64],
    x_exog: Option<MatRef<'a, f64>>,
    x_endog: MatRef<'a, f64>,
    z_excl: MatRef<'a, f64>,
    z_full: MatRef<'a, f64>,
    x_hat: MatRef<'a, f64>,
    resid: &'a [f64],
    vcov_spec: &'a PanelVcovSpec,
    absorbed_dof: usize,
    df_resid_vcov: f64,
    alpha: f64,
    is_gmm_or_cue: bool,
}

fn partial_out_exog(m: MatRef<'_, f64>, x_exog: Option<MatRef<'_, f64>>) -> SoResult<Mat<f64>> {
    if let Some(xe) = x_exog
        && xe.ncols() > 0
    {
        let (qr, xe_eq, _) = column_equilibrated_qr(xe)?;
        let coef = qr.solve_ls_mat(m)?;
        let proj = mat_mul(xe_eq.as_ref(), coef.as_ref())?;
        Ok(Mat::from_fn(m.nrows(), m.ncols(), |i, j| {
            m[(i, j)] - proj[(i, j)]
        }))
    } else {
        Ok(m.to_owned_mat())
    }
}

fn partial_out_exog_vec(v: &[f64], x_exog: Option<MatRef<'_, f64>>) -> SoResult<Vec<f64>> {
    if let Some(xe) = x_exog
        && xe.ncols() > 0
    {
        let (qr, xe_eq, _) = column_equilibrated_qr(xe)?;
        let coef = col_to_vec(qr.solve_ls(col_ref_from_slice(v))?.as_ref());
        let proj = mat_vec_mul(xe_eq.as_ref(), &coef)?;
        Ok(v.iter().zip(proj.iter()).map(|(&a, &b)| a - b).collect())
    } else {
        Ok(v.to_vec())
    }
}

fn compute_iv_diagnostics(inp: &IvDiagInputs<'_>) -> SoResult<IvDiagnostics> {
    let n = inp.y.len();
    let k1 = inp.x_exog.map_or(0, |m| m.ncols());
    let k2 = inp.x_endog.ncols();
    let l2 = inp.z_excl.ncols();
    let l_total = inp.z_full.ncols();
    let df_z = ((n as f64) - (l_total as f64) - (inp.absorbed_dof as f64)).max(1.0);

    // Partial out X_exog from y, X_endog, and Z_excl.
    let y_tilde = partial_out_exog_vec(inp.y, inp.x_exog)?;
    let x2_tilde = partial_out_exog(inp.x_endog, inp.x_exog)?;
    let z2_tilde_raw = partial_out_exog(inp.z_excl, inp.x_exog)?;

    // Equilibrate partialled excluded instruments using pre-partialled Z_excl column norms
    // so mixed-scale instruments stay full rank while redundant instruments stay near-zero.
    let mut z_excl_scales = Vec::with_capacity(l2);
    for j in 0..l2 {
        let mut ss = 0.0_f64;
        for i in 0..n {
            let v = inp.z_excl[(i, j)];
            ss += v * v;
        }
        let norm = ss.sqrt();
        z_excl_scales.push(if norm.is_finite() && norm > 0.0 {
            exact_pow2_scale(norm)
        } else {
            1.0
        });
    }
    let z2_tilde = Mat::from_fn(n, l2, |i, j| z2_tilde_raw[(i, j)] / z_excl_scales[j]);

    let qr_z2 = ColPivQrSolver::factor(z2_tilde.as_ref(), Some(1e-10))?;
    let pi2 = qr_z2.solve_ls_mat(x2_tilde.as_ref())?;
    let x2_proj = mat_mul(z2_tilde.as_ref(), pi2.as_ref())?;
    let v_fs = Mat::from_fn(n, k2, |i, j| x2_tilde[(i, j)] - x2_proj[(i, j)]);
    let bread_z2 = qr_z2.xtx_pinv()?;
    let hat_z2 = qr_z2.hat_diag()?;

    // 1. First-stage F-statistics (robust/clustered matching vcov_spec).
    let mut first_stage_f = Vec::with_capacity(k2);
    let mut first_stage_p_values = Vec::with_capacity(k2);
    let eye_l2 = Mat::<f64>::identity(l2, l2);
    let zeros_l2 = vec![0.0_f64; l2];

    for j in 0..k2 {
        let pi_j: Vec<f64> = (0..l2).map(|r| pi2[(r, j)]).collect();
        let v_j: Vec<f64> = (0..n).map(|i| v_fs[(i, j)]).collect();
        let rss_j: f64 = v_j.iter().map(|&e| e * e).sum();
        let s2_j = rss_j / df_z;
        let scores_j = Mat::from_fn(n, l2, |i, c| z2_tilde[(i, c)] * v_j[i]);
        let (vcov_j, dft_j) = compute_panel_vcov(&SandwichInputs {
            bread: bread_z2.as_ref(),
            scores: scores_j.as_ref(),
            spec: inp.vcov_spec,
            df_resid: df_z,
            sigma2: Some(s2_j),
            hat_diag: Some(&hat_z2),
        })?;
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
    let cragg_donald_f = compute_cragg_donald_f(x2_proj.as_ref(), v_fs.as_ref(), df_z, l2)?;

    // 3. Kleibergen-Paap robust rk Wald F-statistic.
    let kleibergen_paap_rk_f = if k2 == 1 {
        first_stage_f.first().copied().unwrap_or(0.0)
    } else {
        compute_kleibergen_paap_rk_f(
            z2_tilde.as_ref(),
            pi2.as_ref(),
            v_fs.as_ref(),
            inp.vcov_spec,
            df_z,
        )?
    };

    // 4. Anderson-Rubin joint test of H0: beta_endog = 0 & exact 1D AR CI.
    let gamma_ar = col_to_vec(qr_z2.solve_ls(col_ref_from_slice(&y_tilde))?.as_ref());
    let y_ar_fit = mat_vec_mul(z2_tilde.as_ref(), &gamma_ar)?;
    let e_ar: Vec<f64> = y_tilde
        .iter()
        .zip(y_ar_fit.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let rss_ar: f64 = e_ar.iter().map(|&e| e * e).sum();
    let s2_ar = rss_ar / df_z;
    let scores_ar = Mat::from_fn(n, l2, |i, c| z2_tilde[(i, c)] * e_ar[i]);
    let (vcov_ar, dft_ar) = compute_panel_vcov(&SandwichInputs {
        bread: bread_z2.as_ref(),
        scores: scores_ar.as_ref(),
        spec: inp.vcov_spec,
        df_resid: df_z,
        sigma2: Some(s2_ar),
        hat_diag: Some(&hat_z2),
    })?;
    let mut anderson_rubin_test = wald_linear_test(
        &gamma_ar,
        vcov_ar.as_ref(),
        eye_l2.as_ref(),
        &zeros_l2,
        Some(dft_ar.unwrap_or(df_z)),
    )?;
    anderson_rubin_test.test_name = "Anderson-Rubin weak-IV robust F-test".to_owned();

    let (anderson_rubin_ci, anderson_rubin_ci_unbounded) = if k2 == 1 {
        let x2_col: Vec<f64> = (0..n).map(|i| x2_tilde[(i, 0)]).collect();
        compute_anderson_rubin_ci_1d(
            &y_tilde,
            &x2_col,
            z2_tilde.as_ref(),
            &qr_z2,
            inp.vcov_spec,
            df_z,
            inp.alpha,
        )?
    } else {
        (None, false)
    };

    // 5. Overidentification test (Sargan under Homoskedastic 2SLS/LIML/Fuller, Hansen J otherwise).
    let (overid_test, centered_j_test) = if l2 > k2 {
        let df_overid = (l2 - k2) as f64;
        let (qr_zfull, zfull_eq, _) = column_equilibrated_qr(inp.z_full)?;
        let overid = if !inp.is_gmm_or_cue && matches!(inp.vcov_spec, PanelVcovSpec::Homoskedastic)
        {
            let coef_e = col_to_vec(qr_zfull.solve_ls(col_ref_from_slice(inp.resid))?.as_ref());
            let proj_e = mat_vec_mul(zfull_eq.as_ref(), &coef_e)?;
            let num: f64 = proj_e.iter().map(|&v| v * v).sum();
            let den: f64 = inp.resid.iter().map(|&v| v * v).sum();
            let sargan = if den > 0.0 && den.is_finite() {
                ((n as f64) * num / den).max(0.0)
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
            let (s_mat, _) = compute_moment_cov(
                zfull_eq.as_ref(),
                inp.resid,
                inp.vcov_spec,
                inp.df_resid_vcov,
            )?;
            let (s_pinv, _) = psd_pinv_with_rank(s_mat.as_ref(), 1e-10)?;
            let g_vec = mat_vec_mul(zfull_eq.as_ref().transpose(), inp.resid)?;
            let j_stat = quad_form(&g_vec, s_pinv.as_ref()).max(0.0);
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

        // 5b. Centered Hansen J overidentification test using demeaned moment scores g_i - g_bar.
        let (s_cent, _) = compute_moment_cov_ext(
            zfull_eq.as_ref(),
            inp.resid,
            inp.vcov_spec,
            inp.df_resid_vcov,
            true,
        )?;
        let (s_cent_pinv, _) = psd_pinv_with_rank(s_cent.as_ref(), 1e-10)?;
        let g_vec = mat_vec_mul(zfull_eq.as_ref().transpose(), inp.resid)?;
        let j_cent = quad_form(&g_vec, s_cent_pinv.as_ref()).max(0.0);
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
    } else {
        (None, None)
    };

    // 6. Wu-Hausman / Wooldridge control-function endogeneity test.
    // Regress y on [x_exog, x_endog, v_hat] where v_hat = x_endog - x_hat_endog.
    let v_endog = Mat::from_fn(n, k2, |i, j| inp.x_endog[(i, j)] - inp.x_hat[(i, k1 + j)]);
    let x_aug = Mat::from_fn(n, k1 + 2 * k2, |i, j| {
        if j < k1 {
            inp.x_exog.map_or(0.0, |m| m[(i, j)])
        } else if j < k1 + k2 {
            inp.x_endog[(i, j - k1)]
        } else {
            v_endog[(i, j - k1 - k2)]
        }
    });
    let (qr_aug, x_aug_eq, _) = column_equilibrated_qr(x_aug.as_ref())?;
    let df_aug = ((n as f64) - (qr_aug.rank() as f64) - (inp.absorbed_dof as f64)).max(1.0);
    let beta_aug = col_to_vec(qr_aug.solve_ls(col_ref_from_slice(inp.y))?.as_ref());
    let bread_aug = qr_aug.xtx_pinv()?;
    let hat_aug = qr_aug.hat_diag()?;
    let e_aug = compute_resid(inp.y, x_aug_eq.as_ref(), &beta_aug)?;
    let s2_aug = e_aug.iter().map(|&e| e * e).sum::<f64>() / df_aug;
    let scores_aug = Mat::from_fn(n, k1 + 2 * k2, |i, j| x_aug_eq[(i, j)] * e_aug[i]);
    let (vcov_aug, dft_aug) = compute_panel_vcov(&SandwichInputs {
        bread: bread_aug.as_ref(),
        scores: scores_aug.as_ref(),
        spec: inp.vcov_spec,
        df_resid: df_aug,
        sigma2: Some(s2_aug),
        hat_diag: Some(&hat_aug),
    })?;
    let mut r_endog = Mat::<f64>::zeros(k2, k1 + 2 * k2);
    for j in 0..k2 {
        r_endog[(j, k1 + k2 + j)] = 1.0;
    }
    let zeros_k2 = vec![0.0_f64; k2];
    let endogeneity_test = match wald_linear_test(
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
        Err(_) => HypothesisTest {
            test_name: "Wu-Hausman / Wooldridge endogeneity test".to_owned(),
            statistic: 0.0,
            p_value: 1.0,
            df: Some(k2 as f64),
            alternative: Alternative::Greater,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        },
    };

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

fn compute_cragg_donald_f(
    x2_proj: MatRef<'_, f64>,
    v_fs: MatRef<'_, f64>,
    df_z: f64,
    l2: usize,
) -> SoResult<f64> {
    let n = v_fs.nrows();
    let k2 = x2_proj.ncols();
    let mut v_scales = Vec::with_capacity(k2);
    for j in 0..k2 {
        let mut ss = 0.0_f64;
        for i in 0..n {
            let v = v_fs[(i, j)];
            ss += v * v;
        }
        let norm = ss.sqrt();
        v_scales.push(if norm.is_finite() && norm > 0.0 {
            exact_pow2_scale(norm)
        } else {
            1.0
        });
    }
    let x2_proj_eq = Mat::from_fn(n, k2, |i, j| x2_proj[(i, j)] / v_scales[j]);
    let v_fs_eq = Mat::from_fn(n, k2, |i, j| v_fs[(i, j)] / v_scales[j]);
    let num_mat = gram_xtx(x2_proj_eq.as_ref())?;
    let vtv = gram_xtx(v_fs_eq.as_ref())?;
    let sigma_vv = Mat::from_fn(k2, k2, |i, j| vtv[(i, j)] / df_z);

    let inv_sqrt = sym_inv_sqrt(sigma_vv.as_ref())?;
    let tmp = mat_mul(inv_sqrt.as_ref(), num_mat.as_ref())?;
    let mut g_mat = mat_mul(tmp.as_ref(), inv_sqrt.as_ref())?;
    symmetrize(&mut g_mat);
    let eig = SymEigSolver::factor(g_mat.as_ref())?;
    let min_ev = eig.eigenvalues().first().copied().unwrap_or(0.0).max(0.0);
    Ok(min_ev / (l2 as f64))
}

fn compute_kleibergen_paap_rk_f(
    z2_tilde: MatRef<'_, f64>,
    pi2: MatRef<'_, f64>,
    v_fs: MatRef<'_, f64>,
    vcov_spec: &PanelVcovSpec,
    df_z: f64,
) -> SoResult<f64> {
    let n = z2_tilde.nrows();
    let l2 = z2_tilde.ncols();
    let k2 = pi2.ncols();

    // Column-equilibrate z2_tilde and v_fs (and transform Pi_2 -> D_z Pi_2 D_v^{-1})
    // so Kleibergen-Paap rk Wald F is strictly invariant to mixed scales across instruments
    // and endogenous regressors (e.g. [1e-12, 1e12]).
    let mut z2_scales = Vec::with_capacity(l2);
    for j in 0..l2 {
        let mut ss = 0.0_f64;
        for i in 0..n {
            let v = z2_tilde[(i, j)];
            ss += v * v;
        }
        let norm = ss.sqrt();
        z2_scales.push(if norm.is_finite() && norm > 0.0 {
            exact_pow2_scale(norm)
        } else {
            1.0
        });
    }
    let mut v_scales = Vec::with_capacity(k2);
    for j in 0..k2 {
        let mut ss = 0.0_f64;
        for i in 0..n {
            let v = v_fs[(i, j)];
            ss += v * v;
        }
        let norm = ss.sqrt();
        v_scales.push(if norm.is_finite() && norm > 0.0 {
            exact_pow2_scale(norm)
        } else {
            1.0
        });
    }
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
    for col in 0..(k2 - 1) {
        for c in 0..l2 {
            for r in 0..l2 {
                proj_perp[(r, c)] -= u[(r, col)] * u[(c, col)];
            }
        }
    }
    symmetrize(&mut proj_perp);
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
    let scores = Mat::from_fn(n, q_dim, |i, j| z_left[(i, j)] * v_right[i]);

    let eye_q = Mat::<f64>::identity(q_dim, q_dim);
    let (meat, _) = compute_panel_vcov(&SandwichInputs {
        bread: eye_q.as_ref(),
        scores: scores.as_ref(),
        spec: vcov_spec,
        df_resid: df_z,
        sigma2: Some(1.0),
        hat_diag: None,
    })?;
    let (meat_pinv, _) = psd_pinv_with_rank(meat.as_ref(), 1e-10)?;
    let rk_wald = quad_form(&lambda, meat_pinv.as_ref()).max(0.0);
    Ok(rk_wald / (l2 as f64))
}

fn sym_inv_sqrt(a: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let d = a.nrows();
    let eig = SymEigSolver::factor(a)?;
    let evals = eig.eigenvalues();
    let evecs = eig.eigenvectors();
    let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
    if max_ev <= 0.0 || !max_ev.is_finite() {
        return Err(SoError::SingularMatrix(
            "matrix has no positive eigenvalues for inverse square root".to_owned(),
        ));
    }
    let tol = 1e-12 * max_ev;
    let mut out = Mat::<f64>::zeros(d, d);
    for (k, &ev) in evals.iter().enumerate() {
        if ev > tol {
            let inv_s = 1.0 / ev.sqrt();
            for c in 0..d {
                let uck = evecs[(c, k)] * inv_s;
                for r in c..d {
                    let prod = evecs[(r, k)] * uck;
                    out[(r, c)] += prod;
                    if r != c {
                        out[(c, r)] += prod;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Exact 1D Anderson–Rubin weak-IV robust confidence interval (`k2 == 1`).
fn compute_anderson_rubin_ci_1d(
    y_tilde: &[f64],
    x2_tilde: &[f64],
    z2_tilde: MatRef<'_, f64>,
    qr_z2: &ColPivQrSolver,
    vcov_spec: &PanelVcovSpec,
    df_z: f64,
    alpha: f64,
) -> SoResult<(Option<ConfInt>, bool)> {
    let l2 = z2_tilde.ncols();
    let level = 1.0 - alpha;

    if matches!(vcov_spec, PanelVcovSpec::Homoskedastic) {
        let f_crit = FisherF::new(l2 as f64, df_z)?.ppf(level);
        let tau = (l2 as f64) * f_crit / df_z;

        let py_coef = col_to_vec(qr_z2.solve_ls(col_ref_from_slice(y_tilde))?.as_ref());
        let px_coef = col_to_vec(qr_z2.solve_ls(col_ref_from_slice(x2_tilde))?.as_ref());
        let py = mat_vec_mul(z2_tilde, &py_coef)?;
        let px = mat_vec_mul(z2_tilde, &px_coef)?;

        let mut p_xx = 0.0_f64;
        let mut p_xy = 0.0_f64;
        let mut p_yy = 0.0_f64;
        let mut m_xx = 0.0_f64;
        let mut m_xy = 0.0_f64;
        let mut m_yy = 0.0_f64;
        for (((&yi, &xi), &pyi), &pxi) in y_tilde
            .iter()
            .zip(x2_tilde.iter())
            .zip(py.iter())
            .zip(px.iter())
        {
            let myi = yi - pyi;
            let mxi = xi - pxi;
            p_xx += pxi * pxi;
            p_xy += pxi * pyi;
            p_yy += pyi * pyi;
            m_xx += mxi * mxi;
            m_xy += mxi * myi;
            m_yy += myi * myi;
        }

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
        let lo = (b_q - root_d) / a_q;
        let hi = (b_q + root_d) / a_q;
        return Ok((Some(ConfInt::new(lo, hi, level)?), false));
    }

    // Robust / HAC / Clustered AR CI: evaluate AR_rob(beta) = g(beta)' S(beta)^+ g(beta) <= chi2_crit.
    let crit = ChiSquared::new(l2 as f64)?.ppf(level);
    let eval_ar = |beta: f64| -> SoResult<f64> {
        let u: Vec<f64> = y_tilde
            .iter()
            .zip(x2_tilde.iter())
            .map(|(&yi, &xi)| yi - beta * xi)
            .collect();
        let g = mat_vec_mul(z2_tilde.transpose(), &u)?;
        let (s_mat, _) = compute_moment_cov(z2_tilde, &u, vcov_spec, df_z)?;
        let (s_pinv, _) = psd_pinv_with_rank(s_mat.as_ref(), 1e-10)?;
        Ok(quad_form(&g, s_pinv.as_ref()).max(0.0) - crit)
    };

    // Check asymptotic limit as |beta| -> inf: corresponds to u = x2_tilde.
    let g_inf = mat_vec_mul(z2_tilde.transpose(), x2_tilde)?;
    let (s_inf, _) = compute_moment_cov(z2_tilde, x2_tilde, vcov_spec, df_z)?;
    let (s_inf_pinv, _) = psd_pinv_with_rank(s_inf.as_ref(), 1e-10)?;
    let ar_inf = quad_form(&g_inf, s_inf_pinv.as_ref()).max(0.0);
    if ar_inf <= crit {
        return Ok((None, true));
    }

    // Center search at the 2SLS slope of y_tilde on x2_tilde using z2_tilde.
    let px_coef = col_to_vec(qr_z2.solve_ls(col_ref_from_slice(x2_tilde))?.as_ref());
    let px = mat_vec_mul(z2_tilde, &px_coef)?;
    let num: f64 = px.iter().zip(y_tilde.iter()).map(|(&a, &b)| a * b).sum();
    let den: f64 = px.iter().map(|&a| a * a).sum();
    let x2_ss: f64 = x2_tilde.iter().map(|&v| v * v).sum();
    let center = if den > 1e-24 * x2_ss.max(f64::MIN_POSITIVE) && den.is_finite() {
        num / den
    } else {
        0.0
    };

    let f_center = eval_ar(center)?;
    if f_center > 0.0 {
        return Ok((None, false));
    }

    let y_ss: f64 = y_tilde.iter().map(|&v| v * v).sum();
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
    let lo = brent_root_try(&eval_ar, lo_bracket, center, root_tol, 100)?;
    let hi = brent_root_try(&eval_ar, center, hi_bracket, root_tol, 100)?;
    if lo <= hi && lo.is_finite() && hi.is_finite() {
        Ok((Some(ConfInt::new(lo, hi, level)?), false))
    } else {
        Ok((None, false))
    }
}

/// Core GMM C-statistic (Difference-in-Sargan / Difference-in-Hansen $J$) computation using
/// the full-model moment covariance $\hat{S}_{\text{full}}$ and its principal submatrix
/// $\hat{S}_{\text{sub}} = \hat{S}_{\text{full}}[\text{kept}, \text{kept}]$.
fn compute_gmm_c_stat_core(
    y: &[f64],
    x: MatRef<'_, f64>,
    z_full: MatRef<'_, f64>,
    kept_cols: &[usize],
    vcov_spec: &PanelVcovSpec,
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

    // Equilibrate y, X, and Z_full by exact power-of-two column norms (C-statistic J_full - J_sub
    // is strictly invariant to positive column rescalings of Z, X, and scalar scaling of y).
    let y_norm = y.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let sy = if y_norm.is_finite() && y_norm > 0.0 {
        exact_pow2_scale(y_norm)
    } else {
        1.0
    };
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
    let (s_full, _) = compute_moment_cov(z_full_eq.as_ref(), &resid_1, vcov_spec, df_resid_vcov)?;
    let w_full = invert_symmetric(s_full.as_ref())?;
    let ztx_full = mat_mul(z_full_eq.as_ref().transpose(), x_eq.as_ref())?;
    let zty_full = mat_vec_mul(z_full_eq.as_ref().transpose(), &y_eq)?;
    let wztx_f = mat_mul(w_full.as_ref(), ztx_full.as_ref())?;
    let mut denom_f = mat_mul(ztx_full.as_ref().transpose(), wztx_f.as_ref())?;
    symmetrize(&mut denom_f);
    let bread_f = invert_symmetric(denom_f.as_ref())?;
    let wzty_f = mat_vec_mul(w_full.as_ref(), &zty_full)?;
    let rhs_f = mat_vec_mul(ztx_full.as_ref().transpose(), &wzty_f)?;
    let beta_full = mat_vec_mul(bread_f.as_ref(), &rhs_f)?;
    let resid_full = compute_resid(&y_eq, x_eq.as_ref(), &beta_full)?;
    let g_full = mat_vec_mul(z_full_eq.as_ref().transpose(), &resid_full)?;
    let j_full = quad_form(&g_full, w_full.as_ref()).max(0.0);

    // Step 3: Restricted GMM using W_sub = (S_full[kept, kept])^{-1} (guarantees J_full >= J_sub).
    let z_sub = Mat::from_fn(n, l_sub, |i, j| z_full_eq[(i, kept_cols[j])]);
    let mut s_sub = Mat::from_fn(l_sub, l_sub, |r, c| s_full[(kept_cols[r], kept_cols[c])]);
    symmetrize(&mut s_sub);
    let w_sub = invert_symmetric(s_sub.as_ref())?;
    let ztx_sub = mat_mul(z_sub.as_ref().transpose(), x_eq.as_ref())?;
    let zty_sub = mat_vec_mul(z_sub.as_ref().transpose(), &y_eq)?;
    let wztx_s = mat_mul(w_sub.as_ref(), ztx_sub.as_ref())?;
    let mut denom_s = mat_mul(ztx_sub.as_ref().transpose(), wztx_s.as_ref())?;
    symmetrize(&mut denom_s);
    let bread_s = invert_symmetric(denom_s.as_ref())?;
    let wzty_s = mat_vec_mul(w_sub.as_ref(), &zty_sub)?;
    let rhs_s = mat_vec_mul(ztx_sub.as_ref().transpose(), &wzty_s)?;
    let beta_sub = mat_vec_mul(bread_s.as_ref(), &rhs_s)?;
    let resid_sub = compute_resid(&y_eq, x_eq.as_ref(), &beta_sub)?;
    let g_sub = mat_vec_mul(z_sub.as_ref().transpose(), &resid_sub)?;
    let j_sub = quad_form(&g_sub, w_sub.as_ref()).max(0.0);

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

/// Prepare whitened IV matrices and active VCOV / degrees of freedom for standalone C-statistic tests.
type CStatPrepared = (
    Vec<f64>,
    Option<Mat<f64>>,
    Mat<f64>,
    Mat<f64>,
    PanelVcovSpec,
    f64,
);

fn prepare_c_stat_inputs(
    y: &[f64],
    x_exog: Option<MatRef<'_, f64>>,
    x_endog: MatRef<'_, f64>,
    z_excl: MatRef<'_, f64>,
    config: &IvConfig,
) -> SoResult<CStatPrepared> {
    config.validate()?;
    let n_input = y.len();
    if n_input == 0 {
        return Err(SoError::InsufficientObservations {
            context: "c_statistic".to_owned(),
            required: 2,
            actual: 0,
        });
    }
    validate_finite_slice("y", y)?;
    if x_endog.nrows() != n_input || x_endog.ncols() == 0 {
        return Err(SoError::DimensionMismatch {
            context: "c_statistic x_endog".to_owned(),
            expected: n_input,
            actual: x_endog.nrows(),
        });
    }
    if z_excl.nrows() != n_input || z_excl.ncols() == 0 {
        return Err(SoError::DimensionMismatch {
            context: "c_statistic z_excl".to_owned(),
            expected: n_input,
            actual: z_excl.nrows(),
        });
    }
    validate_finite_mat("x_endog", x_endog)?;
    validate_finite_mat("z_excl", z_excl)?;
    if let Some(xe) = x_exog {
        if xe.nrows() != n_input {
            return Err(SoError::DimensionMismatch {
                context: "c_statistic x_exog rows".to_owned(),
                expected: n_input,
                actual: xe.nrows(),
            });
        }
        validate_finite_mat("x_exog", xe)?;
    }
    if let Some(ref w) = config.weights {
        if w.len() != n_input {
            return Err(SoError::DimensionMismatch {
                context: "c_statistic weights".to_owned(),
                expected: n_input,
                actual: w.len(),
            });
        }
        validate_finite_slice("weights", w)?;
        for (i, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "c_statistic weight at index {i} must be non-negative, got {wi}"
                )));
            }
        }
    }

    let fe_vecs = config.fe_groups.as_deref().unwrap_or(&[]);
    let (
        y_act,
        x_exog_act,
        x_endog_act,
        z_excl_act,
        active_indices,
        active_weights,
        absorbed_dof,
        _,
    ) = prepare_iv_matrices(y, x_exog, x_endog, z_excl, fe_vecs, config)?;

    let n = y_act.len();
    let k = x_exog_act.as_ref().map_or(0, Mat::ncols) + x_endog_act.ncols();
    if n <= k + absorbed_dof {
        return Err(SoError::InsufficientObservations {
            context: "c_statistic residual degrees of freedom".to_owned(),
            required: k + absorbed_dof + 1,
            actual: n,
        });
    }
    let active_vcov = config.vcov.subset(&active_indices, n_input)?;
    let fe_refs_orig: Vec<&[usize]> = fe_vecs.iter().map(Vec::as_slice).collect();

    let sqrt_w: Option<Vec<f64>> = active_weights
        .as_ref()
        .map(|w| w.iter().map(|&wi| wi.sqrt()).collect());
    let y_w: Vec<f64> = match &sqrt_w {
        Some(sw) => y_act
            .iter()
            .zip(sw.iter())
            .map(|(&yi, &s)| s * yi)
            .collect(),
        None => y_act,
    };
    let x_exog_w = x_exog_act.map(|m| scale_rows(m.as_ref(), sqrt_w.as_deref()));
    let x_endog_w = scale_rows(x_endog_act.as_ref(), sqrt_w.as_deref());
    let z_excl_w = scale_rows(z_excl_act.as_ref(), sqrt_w.as_deref());

    let df_resid_vcov = compute_iv_vcov_df(
        n,
        k,
        absorbed_dof,
        &fe_refs_orig,
        &active_indices,
        &active_vcov,
        config.nested_fe_dof_adjust,
    )?;

    Ok((
        y_w,
        x_exog_w,
        x_endog_w,
        z_excl_w,
        active_vcov,
        df_resid_vcov,
    ))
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

    let (y_w, x_exog_w, x_endog_w, z_excl_w, active_vcov, df_resid_vcov) =
        prepare_c_stat_inputs(y, x_exog, x_endog, z_excl, config)?;
    let k1 = x_exog_w.as_ref().map_or(0, Mat::ncols);
    let x_mat = hcat_opt(x_exog_w.as_ref().map(Mat::as_ref), x_endog_w.as_ref());
    let z_full = hcat_opt(x_exog_w.as_ref().map(Mat::as_ref), z_excl_w.as_ref());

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
        &y_w,
        x_mat.as_ref(),
        z_full.as_ref(),
        &kept_cols,
        &active_vcov,
        df_resid_vcov,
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

    let (y_w, x_exog_w, x_endog_w, z_excl_w, active_vcov, df_resid_vcov) =
        prepare_c_stat_inputs(y, x_exog, x_endog, z_excl, config)?;
    let n = y_w.len();
    let k1 = x_exog_w.as_ref().map_or(0, Mat::ncols);
    let n_tested = tested.len();

    let x_mat = hcat_opt(x_exog_w.as_ref().map(Mat::as_ref), x_endog_w.as_ref());
    // Z_full = [x_exog, tested_endog, z_excl]
    let z_full = Mat::from_fn(n, k1 + n_tested + l2, |i, j| {
        if j < k1 {
            x_exog_w.as_ref().map_or(0.0, |m| m[(i, j)])
        } else if j < k1 + n_tested {
            x_endog_w[(i, tested[j - k1])]
        } else {
            z_excl_w[(i, j - k1 - n_tested)]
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
        &y_w,
        x_mat.as_ref(),
        z_full.as_ref(),
        &kept_cols,
        &active_vcov,
        df_resid_vcov,
        "GMM C-statistic (regressor endogeneity)",
    )
}
