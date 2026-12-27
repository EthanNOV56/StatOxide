//! Panel econometrics: multi-way High-Dimensional Fixed Effects (`FeOlsModel`),
//! Random Effects (`RandomEffectsModel` — Swamy–Arora, Wallace–Hussain, Nerlove),
//! First Difference (`FirstDifferenceModel`), Between (`BetweenModel`), Pooled OLS
//! (`PooledOlsModel`), Hausman & Pesaran CD diagnostics, and Dynamic Panel GMM
//! (`DynamicPanelGmm` — Arellano–Bond Difference GMM & Blundell–Bond System GMM
//! with Windmeijer finite-sample covariance correction, Hansen $J$, and AR(1)/AR(2) tests).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    Alternative, CoefficientRow, ConfInt, FitDiagnostics, HacKernel, HypothesisTest, MissingPolicy,
    SoError, SoResult, SummaryTable, TableView, TabularFit, VcovKind, WeightKind, Weights,
    validate_finite_slice, validate_positive,
};
use so_formula::{DualDesignEval, Factor, Formula, FormulaEncoding, SunAbMetadata};
use so_infer::{
    CheckOutcome, ComposablePostStage, Estimate, HypothesisTarget, PredictScale, Rows,
    SingleIndexDesign, SingleIndexPredictor, StageIdentity, UnverifiedAssumption, VerifiedCheck,
};
use so_linalg::{
    ColPivQrSolver, HdfeResult, HdfeSlopeSpec, HdfeSpec, L2NormAccumulator, Mat, MatRef,
    ProductWorkspace, SvdSolver, col_ref_from_slice, col_to_vec, dot, frobenius_norm, l2_norm,
    mat_axpy_in_place, mat_mul, mat_mul_t, mat_sub, mat_vec_mul, mat_vec_mul_into, mat_vec_update,
    syr2_into, validate_finite_mat, weighted_l2_norm,
};
use so_reg::{Cr0Estimability, check_design_cr0_estimability};

use crate::utils::{
    CoefTableInput, SandwichInputs, build_summary_table, chi2_sf, column_scales,
    compute_panel_vcov, compute_panel_vcov_weighted, count_distinct,
    equilibrate_active_weights_for_panel, equilibrated_qr_full_rank, exact_pow2_scale, f_sf,
    has_constant_column, invert_symmetric, mat_from_col_vecs, mat_to_col_vecs, normal_inference,
    normal_two_sided_p, psd_pinv_with_rank, quad_form, resolve_col_names, safe_gram_xtx, serde_mat,
    std_errors_from_vcov, symmetrize, t_inference, validate_alpha,
    validate_panel_vcov_for_absorbed_fe, validate_panel_vcov_for_weights, validate_xy,
    wald_linear_test,
};

/// Covariance estimator specification shared across panel, IV, and event-study models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub enum PanelVcovSpec {
    /// Classical homoskedastic covariance $\hat{\sigma}^2 B$.
    #[default]
    Homoskedastic,
    /// White HC0 heteroskedasticity-consistent covariance.
    HC0,
    /// MacKinnon–White HC1 covariance with `n / df_resid` scaling.
    HC1,
    /// Leverage-adjusted HC2 covariance.
    HC2,
    /// Jackknife-approximating HC3 covariance.
    HC3,
    /// Cribari-Neto HC4 covariance.
    HC4,
    /// Newey–West / Andrews heteroskedasticity- and autocorrelation-consistent covariance.
    Hac {
        /// Lag kernel function (`Bartlett`, `Parzen`, or `QuadraticSpectral`).
        kernel: HacKernel,
        /// Optional lag truncation bandwidth (`None` selects Andrews AR(1) automatic bandwidth).
        lags: Option<usize>,
    },
    /// One-way cluster-robust covariance.
    OneWayCluster {
        /// Cluster identifiers of length `n`.
        clusters: Vec<usize>,
        /// Apply finite-sample cluster adjustment $\frac{G}{G-1}\frac{n-1}{\text{df\_resid}}$.
        small_sample_correction: bool,
    },
    /// Multi-way (Cameron–Gelbach–Miller inclusion-exclusion) cluster-robust covariance.
    MultiWayCluster {
        /// Cluster identifier vectors per clustering dimension, each of length `n`.
        clusters: Vec<Vec<usize>>,
        /// Apply per-subset finite-sample cluster adjustment.
        small_sample_correction: bool,
        /// Project multi-way cluster covariance onto the PSD cone.
        clip_psd: bool,
    },
    /// Driscoll–Kraay panel spatial/temporal dependence covariance.
    DriscollKraay {
        /// Time period identifiers of length `n`.
        time_ids: Vec<usize>,
        /// Optional Bartlett lag truncation bandwidth (`None` selects automatically).
        lags: Option<usize>,
    },
}

impl PanelVcovSpec {
    fn matches_len(&self, n: usize) -> bool {
        match self {
            Self::OneWayCluster { clusters, .. } => clusters.len() == n,
            Self::MultiWayCluster { clusters, .. } => {
                !clusters.is_empty() && clusters.iter().all(|way| way.len() == n)
            }
            Self::DriscollKraay { time_ids, .. } => time_ids.len() == n,
            Self::Homoskedastic
            | Self::HC0
            | Self::HC1
            | Self::HC2
            | Self::HC3
            | Self::HC4
            | Self::Hac { .. } => false,
        }
    }

    /// Subset observation-indexed clustering or time identifiers by `kept_indices`.
    pub(crate) fn subset(&self, kept_indices: &[usize], expected_len: usize) -> SoResult<Self> {
        match self {
            Self::Homoskedastic
            | Self::HC0
            | Self::HC1
            | Self::HC2
            | Self::HC3
            | Self::HC4
            | Self::Hac { .. } => Ok(self.clone()),
            Self::OneWayCluster {
                clusters,
                small_sample_correction,
            } => {
                if clusters.len() != expected_len {
                    return Err(SoError::DimensionMismatch {
                        context: "OneWayCluster clusters".to_owned(),
                        expected: expected_len,
                        actual: clusters.len(),
                    });
                }
                let sub = kept_indices.iter().map(|&i| clusters[i]).collect();
                Ok(Self::OneWayCluster {
                    clusters: sub,
                    small_sample_correction: *small_sample_correction,
                })
            }
            Self::MultiWayCluster {
                clusters,
                small_sample_correction,
                clip_psd,
            } => {
                let mut sub_ways = Vec::with_capacity(clusters.len());
                for (dim, way) in clusters.iter().enumerate() {
                    if way.len() != expected_len {
                        return Err(SoError::DimensionMismatch {
                            context: format!("MultiWayCluster dimension {dim}"),
                            expected: expected_len,
                            actual: way.len(),
                        });
                    }
                    sub_ways.push(kept_indices.iter().map(|&i| way[i]).collect());
                }
                Ok(Self::MultiWayCluster {
                    clusters: sub_ways,
                    small_sample_correction: *small_sample_correction,
                    clip_psd: *clip_psd,
                })
            }
            Self::DriscollKraay { time_ids, lags } => {
                if time_ids.len() != expected_len {
                    return Err(SoError::DimensionMismatch {
                        context: "DriscollKraay time_ids".to_owned(),
                        expected: expected_len,
                        actual: time_ids.len(),
                    });
                }
                let sub = kept_indices.iter().map(|&i| time_ids[i]).collect();
                Ok(Self::DriscollKraay {
                    time_ids: sub,
                    lags: *lags,
                })
            }
        }
    }

    /// Return the clustering identifier slices when this spec uses one-way or multi-way clustering.
    pub(crate) fn cluster_slices(&self) -> Vec<&[usize]> {
        match self {
            Self::OneWayCluster { clusters, .. } => vec![clusters.as_slice()],
            Self::MultiWayCluster { clusters, .. } => clusters.iter().map(Vec::as_slice).collect(),
            _ => Vec::new(),
        }
    }

    /// Convert to the corresponding [`VcovKind`] metadata tag.
    pub(crate) fn to_vcov_kind(&self) -> VcovKind {
        match self {
            Self::Homoskedastic => VcovKind::Homoskedastic,
            Self::HC0 => VcovKind::HC0,
            Self::HC1 => VcovKind::HC1,
            Self::HC2 => VcovKind::HC2,
            Self::HC3 => VcovKind::HC3,
            Self::HC4 => VcovKind::HC4,
            Self::Hac { kernel, lags } => VcovKind::HAC {
                kernel: *kernel,
                lags: *lags,
                small_sample_correction: false,
            },
            Self::OneWayCluster {
                clusters,
                small_sample_correction,
            } => VcovKind::Clustered {
                groups: count_distinct(clusters),
                small_sample_correction: *small_sample_correction,
            },
            Self::MultiWayCluster {
                clusters,
                small_sample_correction,
                ..
            } => {
                let min_g = clusters
                    .iter()
                    .map(|c| count_distinct(c))
                    .min()
                    .unwrap_or(0);
                VcovKind::Clustered {
                    groups: min_g,
                    small_sample_correction: *small_sample_correction,
                }
            }
            Self::DriscollKraay { lags, .. } => VcovKind::DriscollKraay { lags: *lags },
        }
    }
}

// ============================================================================
// 1. Multi-Way HDFE Panel OLS / WLS (`FeOlsModel`)
// ============================================================================

const fn default_panel_missing() -> MissingPolicy {
    MissingPolicy::Raise
}

/// Configuration for [`FeOlsModel`] (multi-way HDFE Panel OLS / WLS).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeOlsConfig {
    /// Covariance estimator specification (default `Homoskedastic`).
    pub vcov: PanelVcovSpec,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`; default `Uniform`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; explicit default `Raise`, refuses `Propagate`).
    #[serde(default = "default_panel_missing")]
    pub missing: MissingPolicy,
    /// Iteratively prune singleton fixed-effect observations (Correia 2015; default `true`).
    pub drop_singletons: bool,
    /// Exclude fixed effects strictly nested inside clustering dimensions from cluster SSC DOF
    /// (matches `fixest` / `reghdfe` / `linearmodels`; default `true`).
    pub nested_fe_dof_adjust: bool,
    /// Relative convergence tolerance for HDFE CG alternating projections (default `1e-10`).
    pub hdfe_tol: f64,
    /// Maximum CG iterations per demeaned column (default `10_000`).
    pub hdfe_max_iter: usize,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional explicit predictor column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for FeOlsConfig {
    fn default() -> Self {
        Self {
            vcov: PanelVcovSpec::Homoskedastic,
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
            drop_singletons: true,
            nested_fe_dof_adjust: true,
            hdfe_tol: 1e-10,
            hdfe_max_iter: 10_000,
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl FeOlsConfig {
    pub(crate) fn validate(&self) -> SoResult<()> {
        self.missing.validate_for_estimation("FeOlsConfig")?;
        self.weights.validate()?;
        validate_positive("FeOlsConfig::hdfe_tol", self.hdfe_tol)?;
        if self.hdfe_max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FeOlsConfig::hdfe_max_iter must be at least 1".to_owned(),
            ));
        }
        validate_alpha(self.alpha)?;
        Ok(())
    }
}

/// Sparse linear cohort-share aggregation map $M_{\text{IW}}$ stored on [`FeOlsFit`] for
/// `sunab(...)` models so `.recompute_vcov()` and `.with_vcov()` apply $M_{\text{IW}} V_1 M_{\text{IW}}^\top$
/// refit-free.
#[derive(Debug, Clone)]
struct SunAbAggregation {
    rows: Vec<Vec<(usize, f64)>>,
    stage1_full_rank: bool,
}

impl SunAbAggregation {
    fn transform_coef(&self, beta1: &[f64]) -> Vec<f64> {
        self.rows
            .iter()
            .map(|row| row.iter().map(|&(j, w)| w * beta1[j]).sum())
            .collect()
    }

    fn transform_vcov(&self, v1: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let m = self.rows.len();
        let mut out = Mat::<f64>::zeros(m, m);
        for a in 0..m {
            for b in a..m {
                let mut sum = 0.0_f64;
                for &(j, wj) in &self.rows[a] {
                    for &(k, wk) in &self.rows[b] {
                        sum += wj * wk * v1[(j, k)];
                    }
                }
                out[(a, b)] = sum;
                out[(b, a)] = sum;
            }
        }
        symmetrize(&mut out)?;
        Ok(out)
    }
}

/// Fitted multi-way High-Dimensional Fixed-Effects panel model returned by [`FeOlsModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeOlsFit {
    /// Estimated slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix $\widehat{\operatorname{Cov}}(\hat{\beta}) \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Covariance estimator tag.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics $\hat{\beta}_j / \widehat{\operatorname{SE}}_j$.
    pub t_values: Vec<f64>,
    /// Two-sided $t$-test p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals at coverage `1 - alpha`.
    pub conf_int: Vec<ConfInt>,
    /// Active-sample within residuals $\tilde{e}_i = \tilde{y}_i - \tilde{x}_i^\top \hat{\beta}$.
    pub residuals: Vec<f64>,
    /// Weighted/unweighted residual sum of squares.
    pub rss: f64,
    /// Residual standard error $\hat{\sigma} = \sqrt{\text{RSS} / \text{df\_resid}}$.
    pub sigma: f64,
    /// Within $R^2$ (fraction of demeaned $y$ variance explained by demeaned $X$).
    pub within_r2: f64,
    /// Adjusted within $R^2$ accounting for slope rank and absorbed fixed effects.
    pub adj_within_r2: f64,
    /// Overall $R^2 = 1 - \text{RSS} / \text{TSS}_{\text{total}}$ (including absorbed FEs).
    pub overall_r2: f64,
    /// Overall within $F$-statistic testing $H_0: \beta_{\text{slopes}} = 0$.
    pub f_statistic: f64,
    /// Overall within $F$-test p-value.
    pub f_p_value: f64,
    /// Original input observation count.
    pub n_obs_input: usize,
    /// Active observations retained after zero-weight and singleton pruning.
    pub n_obs: usize,
    /// Number of singleton observations iteratively dropped.
    pub n_singletons_dropped: usize,
    /// Boolean mask of length `n_obs_input` marking retained active rows.
    pub active_mask: Vec<bool>,
    /// Numerical rank of the demeaned design matrix $\tilde{X}$.
    pub rank: usize,
    /// Absorbed fixed-effect degrees of freedom ($\sum_g K_g - \text{redundant}$).
    pub absorbed_dof: usize,
    /// Number of distinct active levels per absorbed fixed-effect dimension.
    pub fe_group_counts: Vec<usize>,
    /// Connected components of the primary bipartite FE graph.
    pub connected_components: usize,
    /// Residual degrees of freedom (`n_eff - rank - absorbed_dof`).
    pub df_resid: f64,
    /// Degrees of freedom used for Student-$t$ inference (`G - 1` when clustered, else `df_resid`).
    pub df_t: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Effective degrees-of-freedom sample size (`N_f` for `Frequency`, `n_obs` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Whether interior rows were omitted by [`MissingPolicy::Omit`].
    #[serde(default)]
    pub has_interior_omission: bool,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Fitted formula encoding when constructed via [`FeOlsModel::fit_formula`].
    pub encoding: Option<FormulaEncoding>,
    /// Shared prepared HDFE state enabling refit-free covariance recomputation.
    #[serde(skip)]
    prepared: Option<std::sync::Arc<PreparedFeOls>>,
    /// Optional sparse Sun–Abraham IW cohort-share map $M_{\text{IW}}$ for refit-free `.with_vcov()`.
    #[serde(skip)]
    sunab_agg: Option<SunAbAggregation>,
}

impl FeOlsFit {
    /// Attach a shared [`PreparedFeOls`] handle to enable refit-free covariance recomputation.
    pub fn attach_prepared(&mut self, prepared: std::sync::Arc<PreparedFeOls>) {
        self.prepared = Some(prepared);
    }

    fn recompute_vcov_inner(&self, vcov: &PanelVcovSpec) -> SoResult<(Mat<f64>, f64, VcovKind)> {
        if self.has_interior_omission && matches!(vcov, PanelVcovSpec::Hac { .. }) {
            return Err(SoError::InvalidInput(
                "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                    .to_owned(),
            ));
        }
        let prepared = self.prepared.as_deref().ok_or_else(|| {
            SoError::UnsupportedOperation(
                "FeOlsFit::recompute_vcov requires retained prepared HDFE state".to_owned(),
            )
        })?;
        let active_vcov = if self.n_obs != self.n_obs_input && vcov.matches_len(self.n_obs) {
            vcov.clone()
        } else {
            let active_indices: Vec<usize> = self
                .active_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &keep)| keep.then_some(i))
                .collect();
            vcov.subset(&active_indices, self.n_obs_input)?
        };
        let (mut mat, df_t) = prepared.recompute_vcov_active(self, &active_vcov)?;
        if let Some(ref agg) = self.sunab_agg {
            mat = agg.transform_vcov(mat.as_ref())?;
        }
        Ok((mat, df_t, active_vcov.to_vcov_kind()))
    }

    /// Recompute parameter covariance and $t$-inference degrees of freedom `(vcov, df_t)` under
    /// an alternative [`PanelVcovSpec`] without re-running HDFE demeaning or QR factorization.
    ///
    /// Accepts cluster/time vectors aligned either to the original input rows (`self.n_obs_input`)
    /// or directly to the active sample (`self.n_obs`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if prepared state is unavailable (e.g. after deserialization), dimensions
    /// mismatch, or the requested `Weights × PanelVcovSpec` combination is invalid.
    pub fn recompute_vcov(&self, vcov: &PanelVcovSpec) -> SoResult<(Mat<f64>, f64)> {
        let (mat, df_t, _) = self.recompute_vcov_inner(vcov)?;
        Ok((mat, df_t))
    }

    /// Return a new [`FeOlsFit`] with covariance matrix, standard errors, $t$-statistics,
    /// $p$-values, and confidence intervals recomputed under an alternative [`PanelVcovSpec`]
    /// without re-running HDFE demeaning or QR factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if prepared state is unavailable (e.g. after deserialization), dimensions
    /// mismatch, or the requested `Weights × PanelVcovSpec` combination is invalid.
    pub fn with_vcov(&self, vcov: &PanelVcovSpec) -> SoResult<Self> {
        let (mat, df_t, vcov_kind) = self.recompute_vcov_inner(vcov)?;
        let alpha = self
            .conf_int
            .first()
            .map_or(0.05, |ci| (1.0 - ci.level).clamp(1e-12, 1.0 - 1e-12));
        let std_errors = std_errors_from_vcov(mat.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&self.coefficients, &std_errors, df_t, alpha)?;
        let mut updated = self.clone();
        updated.vcov = mat;
        updated.vcov_kind = vcov_kind;
        updated.df_t = df_t;
        updated.std_errors = std_errors;
        updated.t_values = t_values;
        updated.p_values = p_values;
        updated.conf_int = conf_int;
        Ok(updated)
    }
    /// Return standardized [`FitDiagnostics`] including ADR-005 weight semantics and sample counts.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.rank as f64,
            df_resid: self.df_resid,
            log_likelihood: None,
            aic: None,
            bic: None,
            r_squared: Some(self.within_r2),
            adj_r_squared: Some(self.adj_within_r2),
            converged: true,
            iterations: 1,
            weight_kind: self.weight_kind,
            n_raw: Some(self.n_obs_input),
            n_active: Some(self.n_obs),
            n_eff: Some(if self.n_eff > 0.0 {
                self.n_eff
            } else {
                self.n_obs as f64
            }),
        }
    }
    /// Linear Wald test of $H_0: R \beta = q$ using the fitted covariance matrix.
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
            Some(self.df_t),
        )
    }

    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            (
                "Singletons dropped".to_owned(),
                format!("{}", self.n_singletons_dropped),
            ),
            (
                "Absorbed FE DOF".to_owned(),
                format!("{}", self.absorbed_dof),
            ),
            (
                "Within R-squared".to_owned(),
                format!("{:.4}", self.within_r2),
            ),
            (
                "Adj. Within R-squared".to_owned(),
                format!("{:.4}", self.adj_within_r2),
            ),
            (
                "Overall R-squared".to_owned(),
                format!("{:.4}", self.overall_r2),
            ),
            (
                "F-statistic".to_owned(),
                format!("{:.4} (p={:.4e})", self.f_statistic, self.f_p_value),
            ),
            ("Covariance".to_owned(), format!("{}", self.vcov_kind)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let notes = vec![format!(
            "df_resid = {:.1}, df_t = {:.1}, connected_components = {}",
            self.df_resid, self.df_t, self.connected_components
        )];
        build_summary_table("HDFE Panel OLS Results", metadata, &coefs, notes)
    }
}

impl TabularFit for FeOlsFit {
    fn model_label(&self) -> String {
        if self.absorbed_dof == 0 && self.fe_group_counts.is_empty() {
            if self.weight_kind != WeightKind::Uniform {
                "WLS".to_owned()
            } else {
                "OLS".to_owned()
            }
        } else {
            "FE-OLS".to_owned()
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
        let mut diag = self.diagnostics();
        if self.absorbed_dof > 0 {
            diag.r_squared = Some(self.overall_r2);
            diag.adj_r_squared = None;
        }
        diag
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
        if self.absorbed_dof > 0 {
            vec![
                ("Within R2".to_owned(), self.within_r2),
                ("Adj. Within R2".to_owned(), self.adj_within_r2),
            ]
        } else {
            Vec::new()
        }
    }
}

impl HypothesisTarget for FeOlsFit {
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
        (self.df_t.is_finite() && self.df_t > 0.0).then_some(self.df_t)
    }

    fn is_full_rank(&self) -> bool {
        if let Some(ref agg) = self.sunab_agg {
            agg.stage1_full_rank
        } else {
            self.rank == self.coefficients.len()
        }
    }
}

/// Refuse counterfactual `comparisons()` / `slopes()` with respect to any variable entering
/// an absorbed fixed-effect dimension (`fe` or `fe[z]`/`fe[[z]]`), whose group-specific
/// parameters are not identified.
pub(crate) fn reject_absorbed_fe_slope_var(
    model_name: &str,
    absorbed_dof: usize,
    encoding: Option<&FormulaEncoding>,
    var_name: &str,
) -> SoResult<()> {
    if absorbed_dof > 0
        && let Some(enc) = encoding
    {
        for fe in &enc.fe_specs {
            if fe.slope_vars.iter().any(|v| v == var_name) || fe.vars.iter().any(|v| v == var_name)
            {
                return Err(SoError::UnsupportedOperation(format!(
                    "{model_name} with absorbed fixed effects cannot compute comparisons or slopes with respect to `{var_name}` because `{var_name}` enters absorbed fixed-effect specification `{}` whose group-specific parameters are not identified",
                    fe.name
                )));
            }
        }
    }
    Ok(())
}

/// Zero-cost delegation wrapper invoking `so-infer`'s default [`SingleIndexPredictor`]
/// design materializers after model-specific guard checks.
pub(crate) struct DefaultSingleIndexProxy<'a, T>(pub(crate) &'a T);

impl<T: HypothesisTarget> HypothesisTarget for DefaultSingleIndexProxy<'_, T> {
    fn param_names(&self) -> &[String] {
        self.0.param_names()
    }

    fn params(&self) -> &[f64] {
        self.0.params()
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.0.vcov()
    }

    fn vcov_kind(&self) -> VcovKind {
        self.0.vcov_kind()
    }

    fn weight_kind(&self) -> WeightKind {
        self.0.weight_kind()
    }

    fn residual_df(&self) -> Option<f64> {
        self.0.residual_df()
    }

    fn is_full_rank(&self) -> bool {
        self.0.is_full_rank()
    }
}

impl<T: SingleIndexPredictor> SingleIndexPredictor for DefaultSingleIndexProxy<'_, T> {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        self.0.eval_link_hyperdual(eta, scale)
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.0.formula_encoding()
    }

    fn include_iv_endog_in_predictors(&self) -> bool {
        self.0.include_iv_endog_in_predictors()
    }

    fn raw_predictor_names(&self) -> &[String] {
        self.0.raw_predictor_names()
    }

    fn validate_focal_variable(&self, var_name: &str) -> SoResult<()> {
        self.0.validate_focal_variable(var_name)
    }
}

impl SingleIndexPredictor for FeOlsFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        if self.sunab_agg.is_some() {
            return Err(SoError::UnsupportedOperation(
                "FeOlsFit with `sunab(...)` two-stage IW aggregation does not support single-index predictions, comparisons, or slopes; use hypotheses() on the aggregated event-time coefficients"
                    .to_owned(),
            ));
        }
        match scale {
            PredictScale::Response if self.absorbed_dof > 0 => Err(SoError::UnsupportedOperation(
                "FeOlsFit with absorbed fixed effects (absorbed_dof > 0) does not define level predictions on PredictScale::Response because absorbed fixed-effect intercepts are not identified; use PredictScale::Link for within linear-predictor predictions, comparisons, and slopes"
                    .to_owned(),
            )),
            PredictScale::Response | PredictScale::Link => Ok(eta),
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        if self.sunab_agg.is_some() {
            None
        } else {
            self.encoding.as_ref()
        }
    }

    fn materialize_design(
        &self,
        newdata: &TableView<'_>,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<SingleIndexDesign> {
        if self.sunab_agg.is_some() {
            return Err(SoError::UnsupportedOperation(
                "FeOlsFit with `sunab(...)` two-stage IW aggregation does not support single-index predictions, comparisons, or slopes; use hypotheses() on the aggregated event-time coefficients"
                    .to_owned(),
            ));
        }
        DefaultSingleIndexProxy(self).materialize_design(newdata, missing, offset_override)
    }

    fn materialize_dual_design(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<DualDesignEval> {
        if self.sunab_agg.is_some() {
            return Err(SoError::UnsupportedOperation(
                "FeOlsFit with `sunab(...)` two-stage IW aggregation does not support single-index slopes; use hypotheses() on the aggregated event-time coefficients"
                    .to_owned(),
            ));
        }
        reject_absorbed_fe_slope_var(
            "FeOlsFit",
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
        if self.sunab_agg.is_some() {
            return Err(SoError::UnsupportedOperation(
                "FeOlsFit with `sunab(...)` two-stage IW aggregation does not support single-index predictions, comparisons, or slopes; use hypotheses() on the aggregated event-time coefficients"
                    .to_owned(),
            ));
        }
        reject_absorbed_fe_slope_var(
            "FeOlsFit",
            self.absorbed_dof,
            self.encoding.as_ref(),
            var_name,
        )
    }
}

/// Fitted `Sample`-backed HDFE panel regression stage returned by [`PreparedFeOls::fit_stage`],
/// implementing [`ComposablePostStage`] for first-order `Conditional` and `Unconditional`
/// post-estimation inference via `so-infer::post`.
#[derive(Debug, Clone)]
pub struct FeOlsStage {
    stage_id: StageIdentity,
    active_rows: Rows,
    coefficients: Vec<f64>,
    vcov: Mat<f64>,
    col_names: Vec<String>,
    encoding: Option<FormulaEncoding>,
    e_w: Vec<f64>,
    prepared: PreparedFeOls,
}

impl FeOlsStage {
    /// Attach a fitted [`FormulaEncoding`] for formula-aware post-estimation queries.
    #[must_use]
    pub fn with_encoding(mut self, encoding: FormulaEncoding) -> Self {
        self.encoding = Some(encoding);
        self
    }

    /// Return the active training [`Rows`] aligned to the root [`so_infer::Sample`].
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.active_rows
    }

    /// Return the fitted slope coefficients $\hat{\beta} \in \mathbb{R}^p$.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
}

impl HypothesisTarget for FeOlsStage {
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
        VcovKind::HC0
    }

    fn weight_kind(&self) -> WeightKind {
        self.prepared.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        (self.prepared.df_resid.is_finite() && self.prepared.df_resid > 0.0)
            .then_some(self.prepared.df_resid)
    }

    fn is_full_rank(&self) -> bool {
        self.prepared.is_full_rank()
    }
}

impl SingleIndexPredictor for FeOlsStage {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Response if self.prepared.absorbed_dof() > 0 => {
                Err(SoError::UnsupportedOperation(
                    "FeOlsStage with absorbed fixed effects (absorbed_dof > 0) does not define level predictions on PredictScale::Response; use PredictScale::Link"
                        .to_owned(),
                ))
            }
            PredictScale::Response | PredictScale::Link => Ok(eta),
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }
}

impl ComposablePostStage for FeOlsStage {
    fn stage_identity(&self) -> &StageIdentity {
        &self.stage_id
    }

    fn training_rows(&self) -> &Rows {
        &self.active_rows
    }

    fn pullback_param_gradient(&self, j_theta: &[f64]) -> SoResult<Estimate> {
        if self.prepared.weight_kind == WeightKind::Frequency {
            return Err(SoError::UnsupportedOperation(
                "FeOlsStage does not support compressed Weights::Frequency in composable post-estimation; expand to unit rows or use Uniform/Analytic/Sampling weights"
                    .to_owned(),
            ));
        }
        let p = self.prepared.n_features;
        if j_theta.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "FeOlsStage::pullback_param_gradient".to_owned(),
                expected: p,
                actual: j_theta.len(),
            });
        }
        validate_finite_slice("j_theta", j_theta)?;

        let contrast: Vec<f64> = j_theta
            .iter()
            .zip(self.prepared.col_scales.iter())
            .map(|(&g, &s)| g / s)
            .collect();
        let q_vec = self.prepared.qr.solve_x_xtx_inv_contrast(&contrast)?;
        let n_active = self.e_w.len();
        let mut c_active = Vec::with_capacity(n_active);
        for (r, (&qr, &er)) in q_vec.iter().zip(self.e_w.iter()).enumerate() {
            let ci = qr * er;
            if !ci.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "FeOlsStage::pullback_param_gradient: non-finite contribution at active row {r}"
                )));
            }
            c_active.push(ci);
        }
        Estimate::from_upstream_pullback(&self.active_rows, &self.stage_id, &c_active, "fe_ols")
    }
}

#[derive(Debug, Clone)]
enum PreparedFeState {
    Absorbed(Box<HdfeResult>),
    Unabsorbed {
        active_mask: Vec<bool>,
        active_indices: Vec<usize>,
        norm_inv_weight_sum: f64,
    },
}

impl PreparedFeState {
    fn has_fe(&self) -> bool {
        matches!(self, Self::Absorbed(_))
    }

    fn active_mask(&self) -> &[bool] {
        match self {
            Self::Absorbed(h) => &h.active_mask,
            Self::Unabsorbed { active_mask, .. } => active_mask,
        }
    }

    fn active_indices(&self) -> &[usize] {
        match self {
            Self::Absorbed(h) => h.active_indices(),
            Self::Unabsorbed { active_indices, .. } => active_indices,
        }
    }

    fn n_active(&self) -> usize {
        match self {
            Self::Absorbed(h) => h.n_active,
            Self::Unabsorbed { active_indices, .. } => active_indices.len(),
        }
    }

    fn n_singletons_dropped(&self) -> usize {
        match self {
            Self::Absorbed(h) => h.n_singletons_dropped,
            Self::Unabsorbed { .. } => 0,
        }
    }

    fn absorbed_dof(&self) -> usize {
        match self {
            Self::Absorbed(h) => h.absorbed_dof,
            Self::Unabsorbed { .. } => 0,
        }
    }

    fn fe_group_counts(&self) -> &[usize] {
        match self {
            Self::Absorbed(h) => &h.group_counts,
            Self::Unabsorbed { .. } => &[],
        }
    }

    fn connected_components(&self) -> usize {
        match self {
            Self::Absorbed(h) => h.connected_components,
            Self::Unabsorbed { .. } => 1,
        }
    }
}

/// Prepared multi-way HDFE design structure for exact multi-outcome panel regressions.
///
/// Constructed via [`FeOlsModel::prepare`], `PreparedFeOls` caches the prepared
/// [`HdfeResult`] (Correia singleton pruning, connected-component degrees of freedom,
/// compact `u32` group indices), demeaned regressors $\tilde{X} = M_D X$, the weighted
/// rank-revealing QR factorization of $W_{\mathcal{A}}^{1/2}\tilde{X}$, the covariance
/// bread $(X^\top W M_D X)^+$, and precomputed nested-FE cluster degrees of freedom for
/// the prepared `PanelVcovSpec`.
///
/// # Shared-State Preconditions (P1)–(P5)
///
/// Reusing `PreparedFeOls` across outcomes $Y_1, \dots, Y_K$ is mathematically identical
/// to fresh [`FeOlsModel::fit`] calls if and only if:
/// - **(P1)** Each outcome $Y_k$ has length [`Self::n_obs_input`] and contains no `NaN`/`Inf`
///   entries (missing rows are never silently dropped or sliced out of $\tilde{X}$).
/// - **(P2)** Fixed-effect group assignments and `drop_singletons` are unchanged.
/// - **(P3)** Observation weights are proportional to the prepared weights ($w_B = c\,w_A$,
///   $c > 0$) with identical zero-weight support.
/// - **(P4)** The regressor matrix $X$ is unchanged on the prepared domain.
/// - **(P5)** Any queried `hdfe_tol` satisfies `hdfe_tol >= self.hdfe_tol()`.
#[derive(Debug, Clone)]
pub struct PreparedFeOls {
    n_obs_input: usize,
    n_features: usize,
    fe_state: PreparedFeState,
    x_tilde: Mat<f64>,
    qr: ColPivQrSolver,
    col_scales: Vec<f64>,
    bread: Mat<f64>,
    hat_diag: OnceLock<SoResult<Vec<f64>>>,
    rank: usize,
    df_resid: f64,
    n_eff: f64,
    weight_kind: WeightKind,
    has_zero_weight: bool,
    has_interior_omission: bool,
    has_constant_x: bool,
    input_weights: Weights,
    active_weights_norm: Option<Vec<f64>>,
    base_weight_scale: f64,
    drop_singletons: bool,
    hdfe_tol: f64,
    default_alpha: f64,
    default_col_names: Vec<String>,
    default_active_vcov: PanelVcovSpec,
    default_nested_fe_dof_adjust: bool,
    default_df_resid_vcov: f64,
    x_demean_iterations: Vec<usize>,
}

impl PreparedFeOls {
    /// Original input observation count prior to zero-weight and singleton pruning.
    #[must_use]
    pub fn n_obs_input(&self) -> usize {
        self.n_obs_input
    }

    /// Active observations retained after zero-weight and singleton pruning.
    #[must_use]
    pub fn n_obs(&self) -> usize {
        self.fe_state.n_active()
    }

    /// Number of slope regressors $p$.
    #[must_use]
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// Number of singleton observations iteratively pruned.
    #[must_use]
    pub fn n_singletons_dropped(&self) -> usize {
        self.fe_state.n_singletons_dropped()
    }

    /// Boolean mask of length `n_obs_input` marking retained active rows.
    #[must_use]
    pub fn active_mask(&self) -> &[bool] {
        self.fe_state.active_mask()
    }

    /// Numerical rank of the weighted demeaned design matrix $W_{\mathcal{A}}^{1/2}\tilde{X}$.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Whether the prepared weighted demeaned design matrix has full column rank (`rank == n_features`).
    pub(crate) fn is_full_rank(&self) -> bool {
        self.rank == self.n_features
    }

    /// Absorbed fixed-effect degrees of freedom ($\sum_g K_g - \text{redundant}$).
    #[must_use]
    pub fn absorbed_dof(&self) -> usize {
        self.fe_state.absorbed_dof()
    }

    /// Connected components of the primary bipartite FE graph (`1` when unabsorbed or 1-way).
    #[must_use]
    pub fn connected_components(&self) -> usize {
        self.fe_state.connected_components()
    }

    /// HDFE CG convergence tolerance certified by this prepared design.
    #[must_use]
    pub fn hdfe_tol(&self) -> f64 {
        self.hdfe_tol
    }

    /// CG iterations executed per regressor column during [`FeOlsModel::prepare`].
    #[must_use]
    pub fn x_demean_iterations(&self) -> &[usize] {
        &self.x_demean_iterations
    }

    fn active_weights(&self) -> Option<&[f64]> {
        self.active_weights_norm
            .as_deref()
            .or_else(|| self.input_weights.as_slice())
    }

    fn hat_diag(&self) -> SoResult<&[f64]> {
        self.hat_diag
            .get_or_init(|| self.qr.hat_diag())
            .as_deref()
            .map_err(Clone::clone)
    }

    fn resolve_vcov<'a>(
        &'a self,
        vcov_override: Option<&PanelVcovSpec>,
        nested_fe_dof_adjust: bool,
    ) -> SoResult<(std::borrow::Cow<'a, PanelVcovSpec>, f64)> {
        if vcov_override.is_none() && nested_fe_dof_adjust == self.default_nested_fe_dof_adjust {
            return Ok((
                std::borrow::Cow::Borrowed(&self.default_active_vcov),
                self.default_df_resid_vcov,
            ));
        }
        let active_vcov = match vcov_override {
            Some(spec) => spec.subset(self.fe_state.active_indices(), self.n_obs_input)?,
            None => self.default_active_vcov.clone(),
        };
        validate_panel_vcov_for_absorbed_fe(&active_vcov, self.fe_state.absorbed_dof())?;
        let df_resid_vcov = compute_vcov_df_resid(
            self.n_eff,
            self.rank,
            &self.fe_state,
            &active_vcov,
            nested_fe_dof_adjust,
        )?;
        Ok((std::borrow::Cow::Owned(active_vcov), df_resid_vcov))
    }

    fn validate_outcome_slice(&self, name: &str, y: &[f64]) -> SoResult<()> {
        if y.len() != self.n_obs_input {
            return Err(SoError::DimensionMismatch {
                context: format!("PreparedFeOls outcome {name}"),
                expected: self.n_obs_input,
                actual: y.len(),
            });
        }
        validate_finite_slice(name, y)
    }

    fn demean_outcomes(&self, ys: &[&[f64]]) -> SoResult<Vec<Vec<f64>>> {
        match &self.fe_state {
            PreparedFeState::Absorbed(hdfe) => {
                let (demeaned, _, _) = hdfe.demean_slices(ys)?;
                Ok(demeaned)
            }
            PreparedFeState::Unabsorbed { active_indices, .. } => Ok(ys
                .iter()
                .map(|y| active_indices.iter().map(|&i| y[i]).collect())
                .collect()),
        }
    }

    fn compute_vcov_from_residuals(
        &self,
        residuals: &[f64],
        sigma2_unscaled: f64,
        active_vcov: &PanelVcovSpec,
        df_resid_vcov: f64,
        has_interior_omission: bool,
    ) -> SoResult<(Mat<f64>, Option<f64>)> {
        let n_active = self.fe_state.n_active();
        let p = self.n_features;
        let active_weights = self.active_weights();

        validate_panel_vcov_for_weights(
            active_vcov,
            self.weight_kind,
            has_interior_omission,
            self.has_zero_weight,
        )?;
        validate_panel_vcov_for_absorbed_fe(active_vcov, self.fe_state.absorbed_dof())?;

        if matches!(active_vcov, PanelVcovSpec::Homoskedastic) {
            if !sigma2_unscaled.is_finite() || sigma2_unscaled < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Homoskedastic sigma2 must be finite and non-negative, got {sigma2_unscaled}"
                )));
            }
            let mut out = Mat::from_fn(p, p, |i, j| sigma2_unscaled * self.bread[(i, j)]);
            symmetrize(&mut out)?;
            return Ok((out, Some(self.df_resid)));
        }

        // Scores for sandwich covariance: s_i = w_i * x_tilde_i * e_i.
        let scores = Mat::from_fn(n_active, p, |i, j| {
            let wi = active_weights.map_or(1.0, |w| w[i]);
            wi * self.x_tilde[(i, j)] * residuals[i]
        });
        let unit_hat_buf: Option<Vec<f64>>;
        let hat_diag = if matches!(
            active_vcov,
            PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4
        ) {
            let raw_hat = self.hat_diag()?;
            if self.weight_kind == WeightKind::Frequency {
                let w_act = active_weights.ok_or_else(|| {
                    SoError::InvalidInput(
                        "Frequency HC2/HC3/HC4 requires frequency weights".to_owned(),
                    )
                })?;
                unit_hat_buf = Some(
                    raw_hat
                        .iter()
                        .zip(w_act.iter())
                        .map(|(&h, &wi)| h / wi)
                        .collect(),
                );
                unit_hat_buf.as_deref()
            } else {
                Some(raw_hat)
            }
        } else {
            None
        };
        compute_panel_vcov_weighted(
            &SandwichInputs {
                bread: self.bread.as_ref(),
                scores: scores.as_ref(),
                spec: active_vcov,
                df_resid: df_resid_vcov,
                sigma2: Some(sigma2_unscaled),
                hat_diag,
            },
            self.weight_kind,
            active_weights,
            has_interior_omission,
        )
    }

    fn recompute_vcov_active(
        &self,
        fit: &FeOlsFit,
        active_vcov: &PanelVcovSpec,
    ) -> SoResult<(Mat<f64>, f64)> {
        let n_active = self.fe_state.n_active();
        if fit.residuals.len() != n_active {
            return Err(SoError::DimensionMismatch {
                context: "PreparedFeOls::recompute_vcov_active residuals".to_owned(),
                expected: n_active,
                actual: fit.residuals.len(),
            });
        }
        let df_resid_vcov = compute_vcov_df_resid(
            self.n_eff,
            self.rank,
            &self.fe_state,
            active_vcov,
            self.default_nested_fe_dof_adjust,
        )?;
        let rss_unscaled = if let Some(w) = self.active_weights() {
            weighted_l2_norm(&fit.residuals, w)?.powi(2)
        } else {
            l2_norm(&fit.residuals).powi(2)
        };
        let sigma2_unscaled = rss_unscaled / self.df_resid;
        let (mat, df_t_opt) = self.compute_vcov_from_residuals(
            &fit.residuals,
            sigma2_unscaled,
            active_vcov,
            df_resid_vcov,
            self.has_interior_omission || fit.has_interior_omission,
        )?;
        Ok((mat, df_t_opt.unwrap_or(self.df_resid)))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared internal outcome assembly unifying fit_outcome, fit_outcome_with_config, and fit_outcomes"
    )]
    fn assemble_outcome_fit(
        &self,
        y_full: &[f64],
        y_tilde: &[f64],
        coefficients: Vec<f64>,
        active_vcov: &PanelVcovSpec,
        df_resid_vcov: f64,
        alpha: f64,
        col_names: Vec<String>,
        total_weight_scale: f64,
    ) -> SoResult<FeOlsFit> {
        let n_active = self.fe_state.n_active();
        let active_weights = self.active_weights();

        validate_panel_vcov_for_weights(
            active_vcov,
            self.weight_kind,
            self.has_interior_omission,
            self.has_zero_weight,
        )?;

        let fitted_tilde = mat_vec_mul(self.x_tilde.as_ref(), &coefficients)?;
        let residuals: Vec<f64> = y_tilde
            .iter()
            .zip(fitted_tilde.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();

        let rss_unscaled: f64 = if let Some(w) = active_weights {
            weighted_l2_norm(&residuals, w)?.powi(2)
        } else {
            l2_norm(&residuals).powi(2)
        };
        if !rss_unscaled.is_finite() {
            return Err(SoError::NumericalInstability(
                "FeOlsModel: residual sum of squares overflowed finite precision".to_owned(),
            ));
        }

        if !total_weight_scale.is_finite() || total_weight_scale <= 0.0 {
            return Err(SoError::NumericalInstability(
                "FeOlsModel: effective weight scale overflowed or underflowed finite precision"
                    .to_owned(),
            ));
        }

        let sigma2_unscaled = rss_unscaled / self.df_resid;
        let (rss, sigma) = if self.weight_kind == WeightKind::Sampling {
            let w_sum: f64 = active_weights.map_or(n_active as f64, |w| w.iter().sum());
            let norm_factor = (n_active as f64) / w_sum;
            let rss_pw = rss_unscaled * norm_factor;
            let sig_pw = (rss_pw / self.df_resid).max(0.0).sqrt();
            (rss_pw, sig_pw)
        } else {
            let rss_raw = rss_unscaled * total_weight_scale;
            if !rss_raw.is_finite() {
                return Err(SoError::NumericalInstability(
                    "FeOlsModel: weighted residual sum of squares overflowed finite precision"
                        .to_owned(),
                ));
            }
            let sig_raw = sigma2_unscaled.max(0.0).sqrt() * total_weight_scale.sqrt();
            if !sig_raw.is_finite() {
                return Err(SoError::NumericalInstability(
                    "FeOlsModel: residual standard error overflowed finite precision".to_owned(),
                ));
            }
            (rss_raw, sig_raw)
        };

        let (vcov, df_t_opt) = self.compute_vcov_from_residuals(
            &residuals,
            sigma2_unscaled,
            active_vcov,
            df_resid_vcov,
            self.has_interior_omission,
        )?;

        let df_t = df_t_opt.unwrap_or(self.df_resid);
        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) = t_inference(&coefficients, &std_errors, df_t, alpha)?;

        let absorbed_dof = self.fe_state.absorbed_dof();
        let has_fe = self.fe_state.has_fe();
        let (tss_overall, tss_within) = compute_panel_tss(
            y_full,
            y_tilde,
            self.fe_state.active_indices(),
            active_weights,
            !has_fe,
            self.has_constant_x,
        );

        let within_r2 = if tss_within > 0.0 {
            1.0 - rss_unscaled / tss_within
        } else {
            0.0
        };
        let within_den_df = if has_fe {
            self.n_eff - (absorbed_dof as f64)
        } else if self.has_constant_x {
            self.n_eff - 1.0
        } else {
            self.n_eff
        };
        let adj_within_r2 = if tss_within > 0.0 && within_den_df > 0.0 {
            1.0 - (rss_unscaled / self.df_resid) / (tss_within / within_den_df)
        } else {
            within_r2
        };
        let overall_r2 = if tss_overall > 0.0 {
            1.0 - rss_unscaled / tss_overall
        } else {
            0.0
        };

        let df_model = if !has_fe && self.has_constant_x {
            (self.rank.saturating_sub(1)) as f64
        } else {
            self.rank as f64
        };
        let (f_statistic, f_p_value) =
            if df_model > 0.0 && rss_unscaled > 0.0 && tss_within >= rss_unscaled {
                let ess_within = (tss_within - rss_unscaled).max(0.0);
                let f_val = (ess_within / df_model) / (rss_unscaled / self.df_resid);
                let fp = f_sf(f_val, df_model, self.df_resid)?;
                (f_val, fp)
            } else {
                (0.0, 1.0)
            };

        Ok(FeOlsFit {
            coefficients,
            vcov,
            vcov_kind: active_vcov.to_vcov_kind(),
            std_errors,
            t_values,
            p_values,
            conf_int,
            residuals,
            rss,
            sigma,
            within_r2,
            adj_within_r2,
            overall_r2,
            f_statistic,
            f_p_value,
            n_obs_input: self.n_obs_input,
            n_obs: n_active,
            n_singletons_dropped: self.fe_state.n_singletons_dropped(),
            active_mask: self.fe_state.active_mask().to_vec(),
            rank: self.rank,
            absorbed_dof,
            fe_group_counts: self.fe_state.fe_group_counts().to_vec(),
            connected_components: self.fe_state.connected_components(),
            df_resid: self.df_resid,
            df_t,
            weight_kind: self.weight_kind,
            n_eff: self.n_eff,
            has_interior_omission: self.has_interior_omission,
            col_names,
            encoding: None,
            prepared: None,
            sunab_agg: None,
        })
    }

    pub(crate) fn fit_outcome_from_demeaned_y(
        &self,
        y_full: &[f64],
        y_tilde: &[f64],
    ) -> SoResult<FeOlsFit> {
        let sol_eq = if let Some(w) = self.active_weights() {
            let y_solve: Vec<f64> = y_tilde
                .iter()
                .zip(w.iter())
                .map(|(&yi, &wi)| wi.sqrt() * yi)
                .collect();
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(&y_solve))?.as_ref())
        } else {
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(y_tilde))?.as_ref())
        };
        let coefficients: Vec<f64> = sol_eq
            .into_iter()
            .zip(self.col_scales.iter())
            .map(|(b, &s)| b / s)
            .collect();

        self.assemble_outcome_fit(
            y_full,
            y_tilde,
            coefficients,
            &self.default_active_vcov,
            self.default_df_resid_vcov,
            self.default_alpha,
            self.default_col_names.clone(),
            self.base_weight_scale,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared single-outcome solver backing fit_outcome and fit_outcome_with_config"
    )]
    fn solve_single_outcome(
        &self,
        y: &[f64],
        active_vcov: &PanelVcovSpec,
        df_resid_vcov: f64,
        alpha: f64,
        col_names: Vec<String>,
        weight_scale: f64,
    ) -> SoResult<FeOlsFit> {
        let demeaned = self.demean_outcomes(&[y])?;
        let y_tilde = &demeaned[0];

        let sol_eq = if let Some(w) = self.active_weights() {
            let y_solve: Vec<f64> = y_tilde
                .iter()
                .zip(w.iter())
                .map(|(&yi, &wi)| wi.sqrt() * yi)
                .collect();
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(&y_solve))?.as_ref())
        } else {
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(y_tilde))?.as_ref())
        };
        let coefficients: Vec<f64> = sol_eq
            .into_iter()
            .zip(self.col_scales.iter())
            .map(|(b, &s)| b / s)
            .collect();

        self.assemble_outcome_fit(
            y,
            y_tilde,
            coefficients,
            active_vcov,
            df_resid_vcov,
            alpha,
            col_names,
            weight_scale,
        )
    }

    /// Fit a single complete outcome `y` against the prepared design and fixed effects.
    ///
    /// Pass `vcov = None` to reuse the prepared [`PanelVcovSpec`] and its precomputed
    /// nested-FE cluster degrees of freedom, or `Some(spec)` to evaluate a different
    /// covariance estimator without recomputing HDFE projections or the QR factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `y.len() != self.n_obs_input()`,
    /// [`SoError::NonFiniteInput`] if `y` contains any `NaN` or `±Inf` (precondition P1 —
    /// pre-demeaned $\tilde{X}$ is never sliced across differing missing-value masks), or
    /// [`SoError`] on HDFE CG or covariance failure.
    pub fn fit_outcome(&self, y: &[f64], vcov: Option<&PanelVcovSpec>) -> SoResult<FeOlsFit> {
        self.validate_outcome_slice("y", y)?;
        let (active_vcov, df_resid_vcov) =
            self.resolve_vcov(vcov, self.default_nested_fe_dof_adjust)?;
        self.solve_single_outcome(
            y,
            active_vcov.as_ref(),
            df_resid_vcov,
            self.default_alpha,
            self.default_col_names.clone(),
            self.base_weight_scale,
        )
    }

    /// Fit a single complete outcome `y` while explicitly validating all shared-state
    /// preconditions `(P1)–(P5)` against `config`.
    ///
    /// Enforces:
    /// - **(P1)** `y` has length `n_obs_input` and is strictly finite;
    /// - **(P2)** `config.drop_singletons == prepared.drop_singletons`;
    /// - **(P3)** `config.weights` are proportional to the prepared weights ($w_B = c\,w_A$,
    ///   $c > 0$) with identical zero-weight support and finite reciprocal group weight sums;
    /// - **(P5)** `config.hdfe_tol >= self.hdfe_tol()` (monotone tolerance certificate).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::NumericalInstability`] if any precondition
    /// fails.
    pub fn fit_outcome_with_config(&self, y: &[f64], config: &FeOlsConfig) -> SoResult<FeOlsFit> {
        config.validate()?;
        self.validate_outcome_slice("y", y)?;
        if config.drop_singletons != self.drop_singletons {
            return Err(SoError::InvalidInput(format!(
                "PreparedFeOls: drop_singletons ({}) does not match prepared specification ({}); re-prepare with matching config",
                config.drop_singletons, self.drop_singletons
            )));
        }
        if config.hdfe_tol < self.hdfe_tol {
            return Err(SoError::InvalidInput(format!(
                "PreparedFeOls: requested hdfe_tol ({:.3e}) is tighter than prepared hdfe_tol ({:.3e}); re-prepare with tighter tolerance",
                config.hdfe_tol, self.hdfe_tol
            )));
        }
        let compatible_kind = config.weights.kind() == self.weight_kind
            || matches!(
                (self.weight_kind, config.weights.kind()),
                (WeightKind::Uniform, WeightKind::Analytic)
                    | (WeightKind::Analytic, WeightKind::Uniform)
            );
        if !compatible_kind {
            return Err(SoError::InvalidInput(format!(
                "PreparedFeOls: weight kind ({}) does not match prepared specification ({}); re-prepare with matching Weights",
                config.weights.kind(),
                self.weight_kind
            )));
        }
        let total_weight_scale = verify_proportional_weights(
            self.input_weights.as_slice(),
            self.base_weight_scale,
            config.weights.as_slice(),
            self.n_obs_input,
        )?;
        if self.weight_kind == WeightKind::Frequency && (total_weight_scale - 1.0).abs() > 1e-12 {
            return Err(SoError::InvalidInput(
                "PreparedFeOls: frequency weights cannot be rescaled across calls (frequency weights are not scale-invariant); re-prepare with matching Weights::Frequency"
                    .to_owned(),
            ));
        }
        match &self.fe_state {
            PreparedFeState::Absorbed(hdfe) => {
                if let Some((raw_min_inv, raw_max_inv)) = hdfe.group_inv_weight_bounds() {
                    let norm_min_inv = raw_min_inv * self.base_weight_scale;
                    let norm_max_inv = raw_max_inv * self.base_weight_scale;
                    if !(total_weight_scale / norm_min_inv).is_finite() {
                        return Err(SoError::NumericalInstability(
                            "HDFE group weight sum overflowed finite precision".to_owned(),
                        ));
                    }
                    if !(norm_max_inv / total_weight_scale).is_finite() {
                        return Err(SoError::NumericalInstability(
                            "HDFE group weight sum underflowed reciprocal precision".to_owned(),
                        ));
                    }
                }
            }
            PreparedFeState::Unabsorbed {
                norm_inv_weight_sum,
                ..
            } => {
                if !(total_weight_scale / *norm_inv_weight_sum).is_finite() {
                    return Err(SoError::NumericalInstability(
                        "FeOlsModel: active weight sum overflowed finite precision".to_owned(),
                    ));
                }
                if !(*norm_inv_weight_sum / total_weight_scale).is_finite() {
                    return Err(SoError::NumericalInstability(
                        "FeOlsModel: active weight sum underflowed reciprocal precision".to_owned(),
                    ));
                }
            }
        }

        let col_names = resolve_col_names(self.n_features, config.col_names.as_deref())?;
        let (active_vcov, df_resid_vcov) =
            self.resolve_vcov(Some(&config.vcov), config.nested_fe_dof_adjust)?;
        self.solve_single_outcome(
            y,
            active_vcov.as_ref(),
            df_resid_vcov,
            config.alpha,
            col_names,
            total_weight_scale,
        )
    }

    /// Fit a batch of complete outcomes `ys` against the prepared design while sharing
    /// one HDFE CG scratch allocation and streaming each demeaned outcome directly into
    /// the cached QR solver (zero $N \times K$ intermediate matrix copies).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `ys` is empty, [`SoError::DimensionMismatch`] or
    /// [`SoError::NonFiniteInput`] if any outcome violates precondition (P1), or [`SoError`]
    /// on HDFE CG or covariance failure.
    pub fn fit_outcomes(
        &self,
        ys: &[&[f64]],
        vcov: Option<&PanelVcovSpec>,
    ) -> SoResult<Vec<FeOlsFit>> {
        if ys.is_empty() {
            return Err(SoError::InvalidInput(
                "PreparedFeOls::fit_outcomes requires at least one outcome".to_owned(),
            ));
        }
        for (k, y) in ys.iter().enumerate() {
            self.validate_outcome_slice(&format!("y[{k}]"), y)?;
        }
        let (active_vcov, df_resid_vcov) =
            self.resolve_vcov(vcov, self.default_nested_fe_dof_adjust)?;
        let sqrt_w: Option<Vec<f64>> = self
            .active_weights()
            .map(|w| w.iter().map(|&wi| wi.sqrt()).collect());
        let mut y_solve_buf: Vec<f64> = if sqrt_w.is_some() {
            vec![0.0_f64; self.fe_state.n_active()]
        } else {
            Vec::new()
        };

        let mut fits = Vec::with_capacity(ys.len());
        let mut solve_and_push = |col_idx: usize, y_tilde: &[f64]| -> SoResult<()> {
            let sol_eq = if let Some(ref sw) = sqrt_w {
                for ((slot, &yi), &s) in y_solve_buf.iter_mut().zip(y_tilde.iter()).zip(sw.iter()) {
                    *slot = s * yi;
                }
                col_to_vec(self.qr.solve_ls(col_ref_from_slice(&y_solve_buf))?.as_ref())
            } else {
                col_to_vec(self.qr.solve_ls(col_ref_from_slice(y_tilde))?.as_ref())
            };
            let coefficients: Vec<f64> = sol_eq
                .into_iter()
                .zip(self.col_scales.iter())
                .map(|(b, &s)| b / s)
                .collect();
            fits.push(self.assemble_outcome_fit(
                ys[col_idx],
                y_tilde,
                coefficients,
                active_vcov.as_ref(),
                df_resid_vcov,
                self.default_alpha,
                self.default_col_names.clone(),
                self.base_weight_scale,
            )?);
            Ok(())
        };

        match &self.fe_state {
            PreparedFeState::Absorbed(hdfe) => {
                hdfe.for_each_demeaned_slice(ys, |col_idx, y_tilde, _, _| {
                    solve_and_push(col_idx, &y_tilde)
                })?;
            }
            PreparedFeState::Unabsorbed { active_indices, .. } => {
                let mut y_act = Vec::with_capacity(active_indices.len());
                for (col_idx, y) in ys.iter().enumerate() {
                    y_act.clear();
                    for &i in active_indices {
                        y_act.push(y[i]);
                    }
                    solve_and_push(col_idx, &y_act)?;
                }
            }
        }
        Ok(fits)
    }

    /// Leave-one-cluster-out `CR0` identifiability check that is strictly invariant to
    /// $X \mapsto X + F \Gamma$ (absorbed fixed-effect shifts) and runs in $O(n_{\mathcal{A}} p^2)$
    /// on the common well-identified path.
    ///
    /// For unabsorbed or nested-only FE designs ($F_{(-g)}^\top W_{(-g)} \tilde{X}_{(-g)} \equiv 0$),
    /// delegates directly to `so_reg::check_design_cr0_estimability`. When at least one non-nested
    /// (crossed) FE dimension is present, computes the exact crossed-FE cell-recentered generalized
    /// leverage trace $\ell_g^{\text{raw}} + \sum_{c \notin \mathcal{R}_{\text{nested}}} \text{extra}_g^{(c)}$
    /// directly from equilibrated $\tilde{X}_{\text{eq}}$ and `self.qr.r_inv_transpose()`, then
    /// verifies every flagged candidate cluster (plus the global argmax cluster when
    /// `n_fe_dims >= 2 && n_crossed >= 1 && G <= 64`) on the exact LOCO complement
    /// $W_{(-g)}^{1/2} M_{F_{(-g)}} \tilde{X}_{(-g)}$.
    fn check_loco_cr0(
        &self,
        active_rows: &Rows,
        target_cols: &[usize],
    ) -> SoResult<Vec<Cr0Estimability>> {
        const DIST_IN_ROW_MAX: f64 = 1e-10;
        const DIST_OUT_ROW_MIN: f64 = 1e-6;
        const LEVERAGE_MARGIN: f64 = 1.0 - 1e-6;

        let Some(root_n_clusters) = active_rows.root_n_clusters() else {
            return Ok(vec![Cr0Estimability::Estimable; target_cols.len()]);
        };
        let Some(code_iter) = active_rows.cluster_codes() else {
            return Ok(vec![Cr0Estimability::Estimable; target_cols.len()]);
        };
        let codes: Vec<usize> = code_iter.collect();
        let mut uniq = codes.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let g_active = uniq.len();
        if g_active < 2 {
            // Fewer than 2 active clusters is already rejected by `so-infer` on CR0 requests.
            return Ok(vec![Cr0Estimability::Estimable; target_cols.len()]);
        }

        let n_active = self.fe_state.n_active();
        let p = self.n_features;
        let active_weights = self.active_weights();
        let sqrt_w: Option<Vec<f64>> =
            active_weights.map(|w| w.iter().map(|&wi| wi.sqrt()).collect());

        // Partition FE dimensions into nested (constant within cluster) vs crossed.
        let mut crossed_dims: Vec<usize> = Vec::new();
        let hdfe_opt = match &self.fe_state {
            PreparedFeState::Absorbed(hdfe) => {
                for dim in 0..hdfe.n_fe_dims {
                    let is_nested = hdfe.compact_group_ids(dim).is_some_and(|compact| {
                        is_compact_fe_nested_in_cluster(compact, hdfe.group_counts[dim], &codes)
                    });
                    if !is_nested {
                        crossed_dims.push(dim);
                    }
                }
                Some(hdfe)
            }
            PreparedFeState::Unabsorbed { .. } => None,
        };

        // Fast path: when there are no crossed FEs (unabsorbed or all FEs nested in clusters),
        // F_{(-g)}^T W_{(-g)} X_tilde_{(-g)} == 0 holds identically on every complement, so
        // `so_reg::check_design_cr0_estimability` gives exact LOCO verification (including its
        // dynamic ill-conditioned QR leverage margin).
        if crossed_dims.is_empty() {
            let x_w = Mat::from_fn(n_active, p, |i, j| {
                let v = self.x_tilde[(i, j)];
                sqrt_w.as_ref().map_or(v, |sw| sw[i] * v)
            });
            return check_design_cr0_estimability(
                "PreparedFeOls::estimate_outcome",
                x_w.as_ref(),
                self.hat_diag()?,
                root_n_clusters,
                &codes,
                target_cols,
                true,
            );
        }

        let Some(hdfe) = hdfe_opt else {
            return Ok(vec![Cr0Estimability::Estimable; target_cols.len()]);
        };

        // Dense local active cluster codes in `0..g_active` (order-independent sorted mapping).
        let mut root_to_local = vec![usize::MAX; root_n_clusters];
        for (loc, &root_code) in uniq.iter().enumerate() {
            if root_code >= root_n_clusters {
                return Err(SoError::InvalidInput(format!(
                    "PreparedFeOls::estimate_outcome: cluster code {root_code} out of bounds for {root_n_clusters} root cluster(s)"
                )));
            }
            root_to_local[root_code] = loc;
        }
        let local_cl: Vec<u32> = codes.iter().map(|&c| root_to_local[c] as u32).collect();

        // Full-sample post-demeaned whitened 2-norms ||W^{1/2} X_tilde[:, j]||_2 (strictly
        // X -> X + F*Gamma invariant; computed with dlassq scaling to avoid overflow/underflow).
        let mut tilde_col_norms = Vec::with_capacity(p);
        for j in 0..p {
            let mut acc = L2NormAccumulator::new();
            for i in 0..n_active {
                let v = self.x_tilde[(i, j)];
                acc.add(sqrt_w.as_ref().map_or(v, |sw| sw[i] * v));
            }
            let norm = acc.finish();
            if !norm.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "PreparedFeOls::estimate_outcome: non-finite demeaned column norm at column {j}"
                )));
            }
            if norm == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "PreparedFeOls::estimate_outcome: demeaned regressor column {j} is identically zero"
                )));
            }
            tilde_col_norms.push(norm);
        }

        // Step 1: Raw cluster leverage sum_{r in C_g} h_{rr} from equilibrated QR.
        let hat_diag = self.hat_diag()?;
        let mut raw_lev = vec![0.0_f64; g_active];
        for (&g, &h_r) in local_cl.iter().zip(hat_diag.iter()) {
            if !h_r.is_finite() {
                return Err(SoError::NumericalInstability(
                    "PreparedFeOls::estimate_outcome: non-finite leverage diagonal".to_owned(),
                ));
            }
            raw_lev[g as usize] += h_r;
        }

        // Step 2: Exact crossed-FE cell-recentered generalized leverage trace directly on
        // equilibrated demeaned X_eq without squaring kappa(X_eq).
        let m_inv_t = self.qr.r_inv_transpose()?;
        let mut extra_lev = vec![0.0_f64; g_active];
        let mut force_candidate = vec![false; g_active];
        let mut pairs: Vec<(u32, u32, u32)> = Vec::with_capacity(n_active);
        let mut s_t = vec![0.0_f64; p];
        let mut s_tg = vec![0.0_f64; p];
        let mut s_rem = vec![0.0_f64; p];
        let mut u_buf = vec![0.0_f64; p];

        let crossed_has_slopes = crossed_dims.iter().any(|&dim| hdfe.dim_has_slopes(dim));

        if !crossed_has_slopes {
            for &dim in &crossed_dims {
                let compact = hdfe.compact_group_ids(dim).ok_or_else(|| {
                    SoError::InvalidInput(
                        "PreparedFeOls: missing compact group IDs for crossed FE dimension"
                            .to_owned(),
                    )
                })?;
                pairs.clear();
                for r in 0..n_active {
                    pairs.push((compact[r], local_cl[r], r as u32));
                }
                pairs.sort_unstable_by_key(|&(t, g, _)| (t, g));

                let mut cell_start = 0usize;
                while cell_start < n_active {
                    let cell_id = pairs[cell_start].0;
                    let mut cell_end = cell_start + 1;
                    while cell_end < n_active && pairs[cell_end].0 == cell_id {
                        cell_end += 1;
                    }
                    let cell_len = cell_end - cell_start;

                    let mut w_t = 0.0_f64;
                    s_t.fill(0.0);
                    for &(_, _, r_u32) in &pairs[cell_start..cell_end] {
                        let r = r_u32 as usize;
                        let w_r = active_weights.map_or(1.0, |w| w[r]);
                        w_t += w_r;
                        for j in 0..p {
                            s_t[j] += w_r * (self.x_tilde[(r, j)] / self.col_scales[j]);
                        }
                    }

                    let mut sub_start = cell_start;
                    while sub_start < cell_end {
                        let g = pairs[sub_start].1 as usize;
                        let mut sub_end = sub_start + 1;
                        while sub_end < cell_end && pairs[sub_end].1 as usize == g {
                            sub_end += 1;
                        }
                        // If cluster g owns every row of cell `cell_id`, removing g leaves 0 rows
                        // in that cell, so re-centering adds 0 leverage.
                        if sub_end - sub_start == cell_len {
                            sub_start = sub_end;
                            continue;
                        }

                        let mut w_tg = 0.0_f64;
                        s_tg.fill(0.0);
                        for &(_, _, r_u32) in &pairs[sub_start..sub_end] {
                            let r = r_u32 as usize;
                            let w_r = active_weights.map_or(1.0, |w| w[r]);
                            w_tg += w_r;
                            for j in 0..p {
                                s_tg[j] += w_r * (self.x_tilde[(r, j)] / self.col_scales[j]);
                            }
                        }

                        let rem_w = w_t - w_tg;
                        if !rem_w.is_finite() || rem_w <= 1e-12 * w_t {
                            force_candidate[g] = true;
                            sub_start = sub_end;
                            continue;
                        }

                        for j in 0..p {
                            s_rem[j] = s_t[j] - s_tg[j];
                        }
                        if mat_vec_mul_into(m_inv_t.as_ref(), &s_rem, &mut u_buf).is_err() {
                            force_candidate[g] = true;
                        } else {
                            let u_norm = l2_norm(&u_buf);
                            extra_lev[g] += (u_norm * u_norm) / rem_w;
                        }

                        sub_start = sub_end;
                    }

                    cell_start = cell_end;
                }
            }
        }

        // Step 3: Collect candidate clusters.
        let mut total_score = vec![0.0_f64; g_active];
        let mut is_candidate = vec![false; g_active];
        if crossed_has_slopes {
            is_candidate.fill(true);
        } else {
            for g in 0..g_active {
                let total = raw_lev[g] + extra_lev[g];
                total_score[g] = total;
                if force_candidate[g] || !total.is_finite() || total >= LEVERAGE_MARGIN {
                    is_candidate[g] = true;
                }
            }
        }
        // For multi-way crossed-FE designs with G <= 64, also verify the global argmax cluster
        // to cover multi-bridge unbalanced bipartite cycles.
        if hdfe.n_fe_dims >= 2 && g_active <= 64 {
            let max_score = total_score
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            if max_score.is_finite() {
                let tie_tol = 1e-12 * max_score.abs().max(1.0);
                let tied: Vec<usize> = (0..g_active)
                    .filter(|&g| {
                        total_score[g].is_finite() && max_score - total_score[g] <= tie_tol
                    })
                    .collect();
                if tied.len() <= 2 {
                    for g in tied {
                        is_candidate[g] = true;
                    }
                } else if let Some(&first_max) = tied.first() {
                    is_candidate[first_max] = true;
                }
            }
        }

        let candidates: Vec<usize> = (0..g_active).filter(|&g| is_candidate[g]).collect();
        if candidates.is_empty() {
            return Ok(vec![Cr0Estimability::Estimable; target_cols.len()]);
        }

        // Step 4: Exact LOCO complement verification on each candidate cluster.
        let n_targets = target_cols.len();
        let mut structural: Vec<Option<String>> = vec![None; n_targets];
        let mut first_uncertainty: Vec<Option<String>> = vec![None; n_targets];
        let base_rel = (n_active.max(p) as f64) * f64::EPSILON;

        for g in candidates {
            if structural.iter().all(Option::is_some) {
                break;
            }
            let keep_act: Vec<usize> = (0..n_active)
                .filter(|&r| local_cl[r] as usize != g)
                .collect();
            if keep_act.is_empty() {
                for slot in &mut structural {
                    slot.get_or_insert_with(|| {
                        "PreparedFeOls::estimate_outcome: target coefficient depends on a single cluster (no observations remain without that cluster)".to_owned()
                    });
                }
                break;
            }

            // Form normalized LOCO whitened demeaned design X_loco_norm = W_{(-g)}^{1/2} M_{F_{(-g)}} (X_tilde_{(-g)} D^{-1})
            // where D = diag(tilde_col_norms) is full-sample post-demeaned 2-norm scaling.
            let (x_loco_norm, svd_tol_floor) = if hdfe.n_fe_dims == 1 && !hdfe.has_slopes() {
                let compact = hdfe.compact_group_ids(0).ok_or_else(|| {
                    SoError::InvalidInput(
                        "PreparedFeOls: missing compact group IDs for 1-way crossed FE".to_owned(),
                    )
                })?;
                let k_g = hdfe.group_counts[0];
                let n_rem = keep_act.len();
                let mut cell_count = vec![0usize; k_g];
                let mut cell_w = vec![0.0_f64; k_g];
                for &r in &keep_act {
                    let c = compact[r] as usize;
                    cell_count[c] += 1;
                    cell_w[c] += active_weights.map_or(1.0, |w| w[r]);
                }
                let mut out = Mat::<f64>::zeros(n_rem, p);
                let mut cell_wx = vec![0.0_f64; k_g];
                for j in 0..p {
                    let inv_norm = 1.0 / tilde_col_norms[j];
                    cell_wx.fill(0.0);
                    for &r in &keep_act {
                        let c = compact[r] as usize;
                        if cell_count[c] > 1 {
                            let w_r = active_weights.map_or(1.0, |w| w[r]);
                            cell_wx[c] += w_r * (self.x_tilde[(r, j)] * inv_norm);
                        }
                    }
                    for (pos, &r) in keep_act.iter().enumerate() {
                        let c = compact[r] as usize;
                        if cell_count[c] <= 1 || cell_w[c] <= 0.0 {
                            out[(pos, j)] = 0.0;
                        } else {
                            let mean_c = cell_wx[c] / cell_w[c];
                            let d = self.x_tilde[(r, j)] * inv_norm - mean_c;
                            out[(pos, j)] = sqrt_w.as_ref().map_or(d, |sw| sw[r] * d);
                        }
                    }
                }
                (out, 0.0_f64)
            } else {
                let fe_sub: Vec<Vec<usize>> = (0..hdfe.n_fe_dims)
                    .map(|dim| {
                        let compact = hdfe.compact_group_ids(dim).ok_or_else(|| {
                            SoError::InvalidInput(
                                "PreparedFeOls: missing compact group IDs for LOCO HDFE".to_owned(),
                            )
                        })?;
                        Ok(keep_act.iter().map(|&r| compact[r] as usize).collect())
                    })
                    .collect::<SoResult<Vec<_>>>()?;
                let fe_sub_refs: Vec<&[usize]> = fe_sub.iter().map(Vec::as_slice).collect();
                let loco_tol = self.hdfe_tol.min(1e-12);
                let w_sub: Option<Vec<f64>> =
                    active_weights.map(|w| keep_act.iter().map(|&r| w[r]).collect());
                let mut spec = HdfeSpec::new(&fe_sub_refs)?
                    .with_tol(loco_tol)?
                    .with_max_iter(10_000)?
                    .with_drop_singletons(true);
                if hdfe.has_slopes() {
                    spec = spec.with_slopes(hdfe.active_slope_specs_subset(&keep_act)?)?;
                }
                if let Some(ref ws) = w_sub {
                    spec = spec.with_weights(ws)?;
                }
                let loco_hdfe = match spec.prepare() {
                    Ok(h) => h,
                    Err(SoError::InsufficientObservations { .. }) => {
                        for (t_idx, &col) in target_cols.iter().enumerate() {
                            structural[t_idx].get_or_insert_with(|| {
                                format!(
                                    "PreparedFeOls::estimate_outcome: target coefficient (column {col}) is not estimable when one cluster is removed (all remaining rows are absorbed as singletons)"
                                )
                            });
                        }
                        continue;
                    }
                    Err(err) => {
                        for (t_idx, &col) in target_cols.iter().enumerate() {
                            if structural[t_idx].is_none() {
                                first_uncertainty[t_idx].get_or_insert_with(|| {
                                    format!(
                                        "leave-one-cluster-out HDFE prepare failed for column {col}: {err}"
                                    )
                                });
                            }
                        }
                        continue;
                    }
                };
                // Warm-started input: already-demeaned X_tilde_{(-g)} scaled to unit full-sample norm.
                let warm_cols: Vec<Vec<f64>> = (0..p)
                    .map(|j| {
                        let inv_norm = 1.0 / tilde_col_norms[j];
                        keep_act
                            .iter()
                            .map(|&r| self.x_tilde[(r, j)] * inv_norm)
                            .collect()
                    })
                    .collect();
                let warm_refs: Vec<&[f64]> = warm_cols.iter().map(Vec::as_slice).collect();
                let demeaned = match loco_hdfe.demean_slices(&warm_refs) {
                    Ok((cols, _, _)) => cols,
                    Err(err) => {
                        for (t_idx, &col) in target_cols.iter().enumerate() {
                            if structural[t_idx].is_none() {
                                first_uncertainty[t_idx].get_or_insert_with(|| {
                                    format!(
                                        "leave-one-cluster-out HDFE demean failed for column {col}: {err}"
                                    )
                                });
                            }
                        }
                        continue;
                    }
                };
                let n_loco_act = loco_hdfe.n_active;
                let loco_act_idx = loco_hdfe.active_indices();
                let out = Mat::from_fn(n_loco_act, p, |pos, j| {
                    let v = demeaned[j][pos];
                    match &sqrt_w {
                        Some(sw) => sw[keep_act[loco_act_idx[pos]]] * v,
                        None => v,
                    }
                });
                (out, 10.0 * loco_tol)
            };

            let m_rem = x_loco_norm.nrows();
            if m_rem == 0 {
                for (t_idx, &col) in target_cols.iter().enumerate() {
                    structural[t_idx].get_or_insert_with(|| {
                        format!(
                            "PreparedFeOls::estimate_outcome: target coefficient (column {col}) is not estimable when one cluster is removed (zero active complement rows)"
                        )
                    });
                }
                continue;
            }

            // Column 2-norms on the LOCO complement (relative to unit full-sample norm).
            let mut col_norms = Vec::with_capacity(p);
            for j in 0..p {
                col_norms.push(frobenius_norm(
                    x_loco_norm.as_ref().col(j).map_err(so_linalg::map_error)?,
                )?);
            }

            let svd = match SvdSolver::factor_thin(x_loco_norm.as_ref()) {
                Ok(s) => s,
                Err(err) => {
                    for (t_idx, &col) in target_cols.iter().enumerate() {
                        if structural[t_idx].is_none() {
                            first_uncertainty[t_idx].get_or_insert_with(|| {
                                format!("leave-one-cluster-out SVD failed for column {col}: {err}")
                            });
                        }
                    }
                    continue;
                }
            };
            let s = svd.singular_values();
            let s_max = s.first().copied().unwrap_or(0.0);
            let s_ref = s_max.max(1.0);
            let tol_lo = (base_rel * s_ref).max(svd_tol_floor);
            let tol_hi = ((1e3 * base_rel) * s_ref).max(100.0 * svd_tol_floor);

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

            let v_mat = svd.v();
            for (t_idx, &col) in target_cols.iter().enumerate() {
                if structural[t_idx].is_some() {
                    continue;
                }
                if col_norms[col] <= tol_lo {
                    structural[t_idx] = Some(format!(
                        "PreparedFeOls::estimate_outcome: target coefficient (column {col}) is not estimable when one cluster is removed (collinear with fixed effects outside that cluster)"
                    ));
                    continue;
                }
                let dist_lo = svd_col_null_distance(v_mat, rank_lo, col);
                let dist_hi = svd_col_null_distance(v_mat, rank_hi, col);

                if dist_lo >= DIST_OUT_ROW_MIN && dist_hi >= DIST_OUT_ROW_MIN {
                    structural[t_idx] = Some(format!(
                        "PreparedFeOls::estimate_outcome: target coefficient (column {col}) is not estimable when one cluster is removed (single-cluster structural dependence)"
                    ));
                    continue;
                }

                if dist_lo <= DIST_IN_ROW_MAX && dist_hi <= DIST_IN_ROW_MAX {
                    if rank_lo == p && rank_hi == p {
                        continue;
                    }
                    match confirm_loco_col_unit_scaled(
                        x_loco_norm.as_ref(),
                        &col_norms,
                        col,
                        tol_hi,
                        DIST_IN_ROW_MAX,
                    ) {
                        Ok(true) => continue,
                        Ok(false) => {
                            first_uncertainty[t_idx].get_or_insert_with(|| {
                                format!(
                                    "leave-one-cluster-out estimability for column {col} has conflicting full-sample vs unit-column rank-drop evidence (null distances {dist_lo:.3e}, {dist_hi:.3e})"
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
                        "leave-one-cluster-out estimability for column {col} is numerically ambiguous near the rank tolerance (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                    )
                });
            }
        }

        Ok(structural
            .into_iter()
            .zip(first_uncertainty)
            .map(|(struct_err, unc_err)| {
                if let Some(msg) = struct_err {
                    Cr0Estimability::StructuralDependence(msg)
                } else if let Some(msg) = unc_err {
                    Cr0Estimability::NumericalUncertainty(msg)
                } else {
                    Cr0Estimability::Estimable
                }
            })
            .collect())
    }

    fn estimate_outcome_cols(
        &self,
        rows: &Rows,
        y: &[f64],
        weights: Option<&[f64]>,
        target_cols: &[usize],
    ) -> SoResult<Vec<Estimate>> {
        if rows.len() != self.n_obs_input {
            return Err(SoError::DimensionMismatch {
                context: "PreparedFeOls::estimate_outcome rows".to_owned(),
                expected: self.n_obs_input,
                actual: rows.len(),
            });
        }
        if self.weight_kind == WeightKind::Frequency {
            return Err(SoError::InvalidInput(
                "PreparedFeOls::estimate_outcome does not support compressed Weights::Frequency (fweight) in so-infer because HC0/IidUnits resampling requires unit-level rows; use FeOlsModel::fit for compressed frequency weights or expand to unit rows for so-infer"
                    .to_owned(),
            ));
        }
        let p = self.n_features;
        for &col in target_cols {
            if col >= p {
                return Err(SoError::InvalidInput(format!(
                    "PreparedFeOls::estimate_outcome: target_col {col} out of bounds for {p} regressor(s)"
                )));
            }
        }
        self.validate_outcome_slice("y", y)?;
        if let Some(w_req) = weights {
            verify_proportional_weights(
                self.input_weights.as_slice(),
                self.base_weight_scale,
                Some(w_req),
                self.n_obs_input,
            )?;
        }
        if !self.is_full_rank() || self.qr.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "PreparedFeOls: demeaned design matrix is rank-deficient after FE absorption (rank {} < {p})",
                self.rank
            )));
        }
        let n_active = self.fe_state.n_active();
        if n_active < 2 {
            return Err(SoError::InsufficientObservations {
                context: "PreparedFeOls::estimate_outcome active rows".to_owned(),
                required: 2,
                actual: n_active,
            });
        }
        if self.df_resid <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "PreparedFeOls::estimate_outcome residual degrees of freedom".to_owned(),
                required: p + self.fe_state.absorbed_dof() + 1,
                actual: n_active,
            });
        }

        let active_rows = rows.select_local_indices(self.fe_state.active_indices())?;
        let demeaned = self.demean_outcomes(&[y])?;
        let y_tilde = &demeaned[0];
        let active_weights = self.active_weights();
        let sqrt_w: Option<Vec<f64>> =
            active_weights.map(|w| w.iter().map(|&wi| wi.sqrt()).collect());

        let sol_eq = if let Some(ref sw) = sqrt_w {
            let y_solve: Vec<f64> = y_tilde
                .iter()
                .zip(sw.iter())
                .map(|(&yi, &s)| s * yi)
                .collect();
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(&y_solve))?.as_ref())
        } else {
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(y_tilde))?.as_ref())
        };
        let coefficients: Vec<f64> = sol_eq
            .into_iter()
            .zip(self.col_scales.iter())
            .map(|(b, &s)| b / s)
            .collect();
        let fitted_tilde = mat_vec_mul(self.x_tilde.as_ref(), &coefficients)?;
        let e_w: Vec<f64> = match &sqrt_w {
            Some(sw) => y_tilde
                .iter()
                .zip(fitted_tilde.iter())
                .zip(sw.iter())
                .map(|((&yi, &fi), &s)| s * (yi - fi))
                .collect(),
            None => y_tilde
                .iter()
                .zip(fitted_tilde.iter())
                .map(|(&yi, &fi)| yi - fi)
                .collect(),
        };

        let cr0_outcomes = self.check_loco_cr0(&active_rows, target_cols)?;

        let n_ways = match &self.fe_state {
            PreparedFeState::Absorbed(hdfe) => hdfe.n_fe_dims,
            PreparedFeState::Unabsorbed { .. } => 0,
        };
        let checks = vec![VerifiedCheck {
            code: "hdfe_projection_and_full_rank".to_owned(),
            outcome: CheckOutcome::Passed,
            detail: format!(
                "verified full-rank FWL demeaned design (rank={p}, fe_ways={n_ways}, absorbed_dof={}, active_rows={n_active}/{}, dropped_singletons={})",
                self.fe_state.absorbed_dof(),
                self.n_obs_input,
                self.fe_state.n_singletons_dropped()
            ),
        }];
        let assumptions = vec![
            UnverifiedAssumption {
                code: "hdfe_conditional_exogeneity".to_owned(),
                domain_scope: "panel_fixed_effects".to_owned(),
                statement: "Regressors are conditionally exogenous given the absorbed fixed effects (E[tilde_x_it * eps_it] = 0; under multi-period within-unit demeaning, strict exogeneity across periods is required for consistency at fixed T).".to_owned(),
            },
            UnverifiedAssumption {
                code: "hdfe_asymptotic_incidental_parameter_regime".to_owned(),
                domain_scope: "panel_asymptotics".to_owned(),
                statement: "First-order FWL asymptotic variance treats absorbed fixed effects via exact linear projection without small-sample degrees-of-freedom inflation (raw asymptotic HC0 / CR0 / Driscoll-Kraay).".to_owned(),
            },
        ];

        let stage = StageIdentity::new();
        let mut out = Vec::with_capacity(target_cols.len());
        let mut contrast = vec![0.0_f64; p];
        for (&col, cr0_outcome) in target_cols.iter().zip(cr0_outcomes) {
            contrast.fill(0.0);
            contrast[col] = 1.0 / self.col_scales[col];
            let q_col = self.qr.solve_x_xtx_inv_contrast(&contrast)?;
            let mut c_active = Vec::with_capacity(n_active);
            for (r, (&qr, &er)) in q_col.iter().zip(e_w.iter()).enumerate() {
                let ci = qr * er;
                if !ci.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "PreparedFeOls::estimate_outcome: non-finite signed contribution at active row {r}, column {col}"
                    )));
                }
                c_active.push(ci);
            }
            let est_label = format!("fe_ols[{}]", self.default_col_names[col]);
            let mut est = Estimate::from_stage_contributions_two_part(
                &active_rows,
                &stage,
                "fe_ols",
                coefficients[col],
                0.0,
                0.0,
                &c_active,
                est_label,
            )?;
            match cr0_outcome {
                Cr0Estimability::Estimable => {}
                Cr0Estimability::StructuralDependence(reason) => {
                    est = est.with_cr0_restriction(reason, 1)?;
                }
                Cr0Estimability::NumericalUncertainty(reason) => {
                    est = est.with_cr0_numerical_uncertainty(reason)?;
                }
            }
            est = est.with_evidence_disclosures(checks.clone(), assumptions.clone())?;
            out.push(est);
        }

        Ok(out)
    }

    /// Estimate a single outcome `y` against this prepared HDFE design and return composable
    /// [`Estimate`] handles for all $p$ slope coefficients sharing one [`StageIdentity`].
    ///
    /// Zero-weight and pruned singleton rows are excluded from the declared `Support` and
    /// receive exact `0.0` contributions on the root [`so_infer::Sample`]. Pass `weights = None`
    /// to reuse the prepared weights, or `Some(w)` to validate proportionality (precondition P3).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::SingularMatrix`] if the demeaned design is rank-deficient after FE
    /// absorption (`rank < n_features`), [`SoError::DimensionMismatch`] or
    /// [`SoError::InvalidInput`] on misaligned `rows`, `y`, or non-proportional `weights`, or
    /// [`SoError`] on HDFE CG or numerical failure.
    pub fn estimate_outcome_all(
        &self,
        rows: &Rows,
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> SoResult<Vec<Estimate>> {
        let all_cols: Vec<usize> = (0..self.n_features).collect();
        self.estimate_outcome_cols(rows, y, weights, &all_cols)
    }

    /// Estimate a single outcome `y` against this prepared HDFE design and return the composable
    /// [`Estimate`] for slope coefficient `target_col` (`0..self.n_features()`).
    ///
    /// Multiple outcomes can reuse the same [`PreparedFeOls`] with zero re-demeaning or
    /// re-factorization of $X$, propagating exact cross-outcome SUR covariance under `HC0`,
    /// `CR0`, and `DriscollKraay`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `target_col >= self.n_features()`, or any error from
    /// [`PreparedFeOls::estimate_outcome_all`].
    pub fn estimate_outcome(
        &self,
        rows: &Rows,
        y: &[f64],
        weights: Option<&[f64]>,
        target_col: usize,
    ) -> SoResult<Estimate> {
        let mut out = self.estimate_outcome_cols(rows, y, weights, &[target_col])?;
        Ok(out.remove(0))
    }

    /// Fit an outcome `y` aligned to `rows` against this prepared HDFE design and return a
    /// [`FeOlsStage`] implementing [`ComposablePostStage`] for first-order `so-infer::post`
    /// post-estimation inference.
    ///
    /// Refuses compressed [`Weights::Frequency`] with [`SoError::UnsupportedOperation`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] on compressed `Weights::Frequency`,
    /// [`SoError::SingularMatrix`] on rank deficiency, [`SoError::DimensionMismatch`] or
    /// [`SoError::InvalidInput`] on misaligned inputs, or propagates HDFE/numerical errors.
    pub fn fit_stage(
        &self,
        rows: &Rows,
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> SoResult<FeOlsStage> {
        if rows.len() != self.n_obs_input {
            return Err(SoError::DimensionMismatch {
                context: "PreparedFeOls::fit_stage rows".to_owned(),
                expected: self.n_obs_input,
                actual: rows.len(),
            });
        }
        if self.weight_kind == WeightKind::Frequency {
            return Err(SoError::UnsupportedOperation(
                "PreparedFeOls::fit_stage does not support compressed Weights::Frequency (fweight) in composable post-estimation; expand to unit rows or use Uniform/Analytic/Sampling weights"
                    .to_owned(),
            ));
        }
        self.validate_outcome_slice("y", y)?;
        if let Some(w_req) = weights {
            verify_proportional_weights(
                self.input_weights.as_slice(),
                self.base_weight_scale,
                Some(w_req),
                self.n_obs_input,
            )?;
        }
        let p = self.n_features;
        if !self.is_full_rank() || self.qr.rank() < p {
            return Err(SoError::SingularMatrix(format!(
                "PreparedFeOls::fit_stage: demeaned design matrix is rank-deficient after FE absorption (rank {} < {p})",
                self.rank
            )));
        }
        let n_active = self.fe_state.n_active();
        if n_active < 2 {
            return Err(SoError::InsufficientObservations {
                context: "PreparedFeOls::fit_stage active rows".to_owned(),
                required: 2,
                actual: n_active,
            });
        }
        if self.df_resid <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "PreparedFeOls::fit_stage residual degrees of freedom".to_owned(),
                required: p + self.fe_state.absorbed_dof() + 1,
                actual: n_active,
            });
        }

        let active_rows = rows.select_local_indices(self.fe_state.active_indices())?;
        let demeaned = self.demean_outcomes(&[y])?;
        let y_tilde = &demeaned[0];
        let sqrt_w: Option<Vec<f64>> = self
            .active_weights()
            .map(|w| w.iter().map(|&wi| wi.sqrt()).collect());

        let sol_eq = if let Some(ref sw) = sqrt_w {
            let y_solve: Vec<f64> = y_tilde
                .iter()
                .zip(sw.iter())
                .map(|(&yi, &s)| s * yi)
                .collect();
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(&y_solve))?.as_ref())
        } else {
            col_to_vec(self.qr.solve_ls(col_ref_from_slice(y_tilde))?.as_ref())
        };
        let coefficients: Vec<f64> = sol_eq
            .into_iter()
            .zip(self.col_scales.iter())
            .map(|(b, &s)| b / s)
            .collect();
        let fitted_tilde = mat_vec_mul(self.x_tilde.as_ref(), &coefficients)?;
        let e_w: Vec<f64> = match &sqrt_w {
            Some(sw) => y_tilde
                .iter()
                .zip(fitted_tilde.iter())
                .zip(sw.iter())
                .map(|((&yi, &fi), &s)| s * (yi - fi))
                .collect(),
            None => y_tilde
                .iter()
                .zip(fitted_tilde.iter())
                .map(|(&yi, &fi)| yi - fi)
                .collect(),
        };

        // Exact HC0 covariance V_theta = U^T U aligned with Estimate signed unit contributions.
        let mut contrib_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
        let mut contrast = vec![0.0_f64; p];
        for j in 0..p {
            contrast.fill(0.0);
            contrast[j] = 1.0 / self.col_scales[j];
            let q_col = self.qr.solve_x_xtx_inv_contrast(&contrast)?;
            let mut c_col = Vec::with_capacity(n_active);
            for (r, (&qr, &er)) in q_col.iter().zip(e_w.iter()).enumerate() {
                let ci = qr * er;
                if !ci.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "PreparedFeOls::fit_stage: non-finite contribution at active row {r}, col {j}"
                    )));
                }
                c_col.push(ci);
            }
            contrib_cols.push(c_col);
        }
        let mut vcov = Mat::<f64>::zeros(p, p);
        for j in 0..p {
            for k in j..p {
                let v = dot(&contrib_cols[j], &contrib_cols[k])?;
                vcov[(j, k)] = v;
                vcov[(k, j)] = v;
            }
        }
        symmetrize(&mut vcov)?;

        Ok(FeOlsStage {
            stage_id: StageIdentity::new(),
            active_rows,
            coefficients,
            vcov,
            col_names: self.default_col_names.clone(),
            encoding: None,
            e_w,
            prepared: self.clone(),
        })
    }
}

/// Multi-way High-Dimensional Fixed-Effects panel estimator (`fixest::feols` / `linearmodels.PanelOLS`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FeOlsModel;

impl FeOlsModel {
    /// Prepare a reusable HDFE design structure for fitting one or many outcomes on the
    /// exact same regressors `x`, fixed effects `fe_groups`, weights, and `config`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid configuration, empty or non-finite `x`, invalid weights
    /// or fixed-effect dimensions, zero rank after FE absorption, non-positive residual DOF,
    /// or HDFE CG non-convergence.
    pub fn prepare(
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeOlsConfig,
    ) -> SoResult<PreparedFeOls> {
        Self::prepare_inner(x, fe_groups, config, false)
    }

    fn prepare_inner(
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeOlsConfig,
        has_interior_omission: bool,
    ) -> SoResult<PreparedFeOls> {
        Self::prepare_inner_with_slopes(x, fe_groups, &[], config, has_interior_omission)
    }

    pub(crate) fn prepare_inner_with_slopes(
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        fe_slopes: &[HdfeSlopeSpec],
        config: &FeOlsConfig,
        has_interior_omission: bool,
    ) -> SoResult<PreparedFeOls> {
        config.validate()?;
        let n_input = x.nrows();
        let p = x.ncols();
        if n_input == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "FeOlsModel::prepare: design matrix must be non-empty, got {n_input}x{p}"
            )));
        }
        validate_finite_mat("x", x)?;
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;
        config.weights.validate_len(n_input)?;

        let weight_kind = config.weights.kind();
        let has_zero_weight = config.weights.as_slice().is_some_and(|w| w.contains(&0.0));
        validate_panel_vcov_for_weights(
            &config.vcov,
            weight_kind,
            has_interior_omission,
            has_zero_weight,
        )?;

        let (fe_state, x_tilde, x_demean_iterations) = if !fe_groups.is_empty() {
            let mut spec = HdfeSpec::new(fe_groups)?
                .with_tol(config.hdfe_tol)?
                .with_max_iter(config.hdfe_max_iter)?
                .with_drop_singletons(config.drop_singletons);
            if !fe_slopes.is_empty() {
                spec = spec.with_slopes(fe_slopes.to_vec())?;
            }
            if !config.weights.is_uniform() {
                spec = spec.with_typed_weights(&config.weights)?;
            }
            let hdfe = spec.prepare()?;
            validate_panel_vcov_for_absorbed_fe(&config.vcov, hdfe.absorbed_dof)?;

            // Zero-copy column views for column-major matrices; fallback copy for strided views.
            let contiguous_x_refs: Option<Vec<&[f64]>> =
                x.try_strided_col_major().map(|(data, stride)| {
                    (0..p)
                        .map(|j| &data[j * stride..j * stride + x.nrows()])
                        .collect()
                });
            let owned_x_cols: Vec<Vec<f64>>;
            let x_col_refs: Vec<&[f64]> = if let Some(refs) = contiguous_x_refs {
                refs
            } else {
                owned_x_cols = mat_to_col_vecs(x);
                owned_x_cols.iter().map(Vec::as_slice).collect()
            };

            let (demeaned_x, iters_x, _) = hdfe.demean_slices(&x_col_refs)?;
            let n_act = hdfe.n_active;
            let x_t = mat_from_col_vecs(&demeaned_x, n_act);
            (PreparedFeState::Absorbed(Box::new(hdfe)), x_t, iters_x)
        } else {
            let mask: Vec<bool> = match config.weights.as_slice() {
                Some(w) => w.iter().map(|&wi| wi > 0.0).collect(),
                None => vec![true; n_input],
            };
            let act_idx: Vec<usize> = mask
                .iter()
                .enumerate()
                .filter_map(|(i, &a)| a.then_some(i))
                .collect();
            if act_idx.is_empty() {
                return Err(SoError::InsufficientObservations {
                    context: "FeOlsModel active sample".to_owned(),
                    required: 1,
                    actual: 0,
                });
            }
            let n_act = act_idx.len();
            let norm_inv_weight_sum = if let Some(w) = config.weights.as_slice() {
                let sum_w: f64 = act_idx.iter().map(|&i| w[i]).sum();
                if !sum_w.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "FeOlsModel: active weight sum overflowed finite precision".to_owned(),
                    ));
                }
                let inv_sum = 1.0 / sum_w;
                if !inv_sum.is_finite() || inv_sum <= 0.0 {
                    return Err(SoError::NumericalInstability(
                        "FeOlsModel: active weight sum underflowed reciprocal precision".to_owned(),
                    ));
                }
                inv_sum
            } else {
                1.0 / (n_act as f64)
            };
            let x_t = Mat::from_fn(n_act, p, |r, c| x[(act_idx[r], c)]);
            (
                PreparedFeState::Unabsorbed {
                    active_mask: mask,
                    active_indices: act_idx,
                    norm_inv_weight_sum,
                },
                x_t,
                vec![0usize; p],
            )
        };

        Self::finalize_prepared(
            x,
            fe_state,
            x_tilde,
            x_demean_iterations,
            col_names,
            config,
            has_interior_omission,
        )
    }

    pub(crate) fn prepare_from_pre_demeaned_hdfe(
        x: MatRef<'_, f64>,
        hdfe: HdfeResult,
        x_tilde: Mat<f64>,
        x_demean_iterations: Vec<usize>,
        config: &FeOlsConfig,
        has_interior_omission: bool,
    ) -> SoResult<PreparedFeOls> {
        config.validate()?;
        let n_input = x.nrows();
        let p = x.ncols();
        if n_input == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "FeOlsModel::prepare: design matrix must be non-empty, got {n_input}x{p}"
            )));
        }
        validate_finite_mat("x", x)?;
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;
        config.weights.validate_len(n_input)?;
        let weight_kind = config.weights.kind();
        let has_zero_weight = config.weights.as_slice().is_some_and(|w| w.contains(&0.0));
        validate_panel_vcov_for_weights(
            &config.vcov,
            weight_kind,
            has_interior_omission,
            has_zero_weight,
        )?;
        validate_panel_vcov_for_absorbed_fe(&config.vcov, hdfe.absorbed_dof)?;
        Self::finalize_prepared(
            x,
            PreparedFeState::Absorbed(Box::new(hdfe)),
            x_tilde,
            x_demean_iterations,
            col_names,
            config,
            has_interior_omission,
        )
    }

    fn finalize_prepared(
        x: MatRef<'_, f64>,
        fe_state: PreparedFeState,
        x_tilde: Mat<f64>,
        x_demean_iterations: Vec<usize>,
        col_names: Vec<String>,
        config: &FeOlsConfig,
        has_interior_omission: bool,
    ) -> SoResult<PreparedFeOls> {
        let n_input = x.nrows();
        let p = x.ncols();
        let weight_kind = config.weights.kind();
        let has_zero_weight = config.weights.as_slice().is_some_and(|w| w.contains(&0.0));

        let n_active = fe_state.n_active();
        let (active_weights_norm, base_weight_scale, n_eff) = equilibrate_active_weights_for_panel(
            &config.weights,
            fe_state.active_indices(),
            n_input,
        )?;
        let fe_state = match fe_state {
            PreparedFeState::Unabsorbed {
                active_mask,
                active_indices,
                ..
            } => {
                let norm_inv_weight_sum = match &active_weights_norm {
                    Some(w) => 1.0 / w.iter().sum::<f64>(),
                    None => 1.0 / (n_active as f64),
                };
                PreparedFeState::Unabsorbed {
                    active_mask,
                    active_indices,
                    norm_inv_weight_sum,
                }
            }
            other => other,
        };
        let active_indices = fe_state.active_indices();
        let input_weights = config.weights.clone();
        let active_weights = active_weights_norm.as_deref();

        // Pre-demeaned weighted active column 2-norm scales preserve FE-absorbed / collinear
        // column dropping (`rank < p`) while keeping mixed-scale full-rank designs (e.g. [1e-10, 1e10])
        // at O(1) inside ColPivQrSolver.
        let mut col_scales = Vec::with_capacity(p);
        for j in 0..p {
            let mut acc = L2NormAccumulator::new();
            for (pos, &orig_i) in active_indices.iter().enumerate() {
                let v = x[(orig_i, j)];
                acc.add(active_weights.map_or(v, |w| w[pos].sqrt() * v));
            }
            let norm = acc.finish();
            col_scales.push(if norm.is_finite() && norm > 0.0 {
                exact_pow2_scale(norm)
            } else {
                1.0
            });
        }

        let x_qr = Mat::from_fn(n_active, p, |i, j| {
            let v = x_tilde[(i, j)] / col_scales[j];
            active_weights.map_or(v, |w| w[i].sqrt() * v)
        });
        let qr = ColPivQrSolver::factor(x_qr.as_ref(), None)?;
        let rank = qr.rank();
        if rank == 0 {
            return Err(SoError::SingularMatrix(
                "FeOlsModel: demeaned design matrix has numerical rank 0 (all regressors absorbed by fixed effects)".to_owned(),
            ));
        }

        let absorbed_dof = fe_state.absorbed_dof();
        let df_resid = n_eff - (rank as f64) - (absorbed_dof as f64);
        if df_resid <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "FeOlsModel residual degrees of freedom".to_owned(),
                required: rank + absorbed_dof + 1,
                actual: n_eff as usize,
            });
        }

        let bread_eq = qr.xtx_pinv()?;
        let mut bread = Mat::from_fn(p, p, |i, j| {
            (bread_eq[(i, j)] / col_scales[i]) / col_scales[j]
        });
        symmetrize(&mut bread)?;
        let default_active_vcov = config.vcov.subset(active_indices, n_input)?;
        let default_df_resid_vcov = compute_vcov_df_resid(
            n_eff,
            rank,
            &fe_state,
            &default_active_vcov,
            config.nested_fe_dof_adjust,
        )?;
        let hdfe_tol = match &fe_state {
            PreparedFeState::Absorbed(h) => h.tol(),
            PreparedFeState::Unabsorbed { .. } => config.hdfe_tol,
        };
        let has_constant_x = if fe_state.has_fe() {
            false
        } else {
            has_constant_column(x_tilde.as_ref())
        };

        Ok(PreparedFeOls {
            n_obs_input: n_input,
            n_features: p,
            fe_state,
            x_tilde,
            qr,
            col_scales,
            bread,
            hat_diag: OnceLock::new(),
            rank,
            df_resid,
            n_eff,
            weight_kind,
            has_zero_weight,
            has_interior_omission,
            has_constant_x,
            input_weights,
            active_weights_norm,
            base_weight_scale,
            drop_singletons: config.drop_singletons,
            hdfe_tol,
            default_alpha: config.alpha,
            default_col_names: col_names,
            default_active_vcov,
            default_nested_fe_dof_adjust: config.nested_fe_dof_adjust,
            default_df_resid_vcov,
            x_demean_iterations,
        })
    }

    /// Fit a multi-way HDFE OLS / WLS model absorbing arbitrary fixed-effect dimensions `fe_groups`.
    ///
    /// Supports [`MissingPolicy::Raise`] and [`MissingPolicy::Omit`] via `config.missing`
    /// (rejecting [`MissingPolicy::Propagate`]), and typed observation [`Weights`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite data, negative/invalid weights,
    /// insufficient residual degrees of freedom, or HDFE CG non-convergence.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeOlsConfig,
    ) -> SoResult<FeOlsFit> {
        config.missing.validate_for_estimation("FeOlsModel::fit")?;
        if config.missing == MissingPolicy::Raise {
            return Self::fit_with_encoding(y, x, fe_groups, config, None, false);
        }

        // MissingPolicy::Omit: validate dimensions, scan y, X, weights unconditionally for ±Inf,
        // listwise-omit NaN rows, slice all arrays, and remap active_mask back to n_raw.
        let n_raw = x.nrows();
        let p = x.ncols();
        if n_raw == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "FeOlsModel::fit: design matrix must be non-empty, got {n_raw}x{p}"
            )));
        }
        if y.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "FeOlsModel::fit response y".to_owned(),
                expected: n_raw,
                actual: y.len(),
            });
        }
        for (dim, grp) in fe_groups.iter().enumerate() {
            if grp.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: format!("FeOlsModel::fit fixed-effect dimension {dim}"),
                    expected: n_raw,
                    actual: grp.len(),
                });
            }
        }
        if let Some(w_raw) = config.weights.as_slice()
            && w_raw.len() != n_raw
        {
            return Err(SoError::DimensionMismatch {
                context: "FeOlsModel weights".to_owned(),
                expected: n_raw,
                actual: w_raw.len(),
            });
        }
        let x_cols: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
            .collect();
        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 2);
        scan_cols.push(("y", y));
        for col in &x_cols {
            scan_cols.push(("x", col.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let has_interior = MissingPolicy::has_interior_omission(&kept_rows);
        let weights_kept = config.weights.select_rows(&kept_rows)?;

        if kept_rows.len() == n_raw {
            let mut cfg_sub = config.clone();
            cfg_sub.weights = weights_kept;
            cfg_sub.missing = MissingPolicy::Raise;
            return Self::fit_with_encoding(y, x, fe_groups, &cfg_sub, None, false);
        }

        let n_sub = kept_rows.len();
        let y_sub: Vec<f64> = kept_rows.iter().map(|&i| y[i]).collect();
        let x_sub = Mat::from_fn(n_sub, p, |r, c| x[(kept_rows[r], c)]);
        let fe_sub: Vec<Vec<usize>> = fe_groups
            .iter()
            .map(|g| kept_rows.iter().map(|&i| g[i]).collect())
            .collect();
        let fe_sub_refs: Vec<&[usize]> = fe_sub.iter().map(Vec::as_slice).collect();
        let mut cfg_sub = config.clone();
        cfg_sub.weights = weights_kept;
        cfg_sub.missing = MissingPolicy::Raise;
        cfg_sub.vcov = config.vcov.subset(&kept_rows, n_raw)?;

        let mut fit = Self::fit_with_encoding(
            &y_sub,
            x_sub.as_ref(),
            &fe_sub_refs,
            &cfg_sub,
            None,
            has_interior,
        )?;
        let mut full_mask = vec![false; n_raw];
        for (&orig_i, &is_act) in kept_rows.iter().zip(fit.active_mask.iter()) {
            full_mask[orig_i] = is_act;
        }
        fit.n_obs_input = n_raw;
        fit.active_mask = full_mask;
        Ok(fit)
    }

    /// Fit multiple outcomes `ys` on a shared regressor matrix `x` and fixed effects `fe_groups`.
    ///
    /// - [`MissingPolicy::Raise`]: requires all entries of `x`, `weights`, and every `ys[k]`
    ///   to be finite; prepares once and streams all outcomes through one shared HDFE CG scratch
    ///   allocation into the cached QR factorization (zero $N \times K$ intermediate copies).
    /// - [`MissingPolicy::Omit`]: forms the exact joint common-sample non-missing row mask $S$
    ///   across `(x, ys[0], ..., ys[K-1])` (dropping rows with any `NaN` while still rejecting
    ///   `±Inf` with [`SoError::NonFiniteInput`]), subsets `x`, `ys`, `fe_groups`, `weights`,
    ///   and `config.vcov` to $S$ **before** singleton pruning and HDFE demeaning, fits all
    ///   outcomes on $S$, and remaps `n_obs_input` / `active_mask` back to original length.
    /// - [`MissingPolicy::Propagate`]: rejected with [`SoError::InvalidInput`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty `ys`, unsupported missing policy, dimension mismatch,
    /// non-finite data (`±Inf`, or `NaN` under `MissingPolicy::Raise`), insufficient common
    /// observations, or estimation failure.
    pub fn fit_multi(
        ys: &[&[f64]],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeOlsConfig,
        missing: MissingPolicy,
    ) -> SoResult<Vec<FeOlsFit>> {
        if ys.is_empty() {
            return Err(SoError::InvalidInput(
                "FeOlsModel::fit_multi requires at least one outcome".to_owned(),
            ));
        }
        if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "FeOlsConfig alpha must be in (0, 1), got {}",
                config.alpha
            )));
        }
        if !config.hdfe_tol.is_finite() || config.hdfe_tol <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "FeOlsConfig hdfe_tol must be finite and positive, got {}",
                config.hdfe_tol
            )));
        }
        if config.hdfe_max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FeOlsConfig hdfe_max_iter must be >= 1".to_owned(),
            ));
        }
        let n_input = x.nrows();
        let p = x.ncols();
        if n_input == 0 || p == 0 {
            return Err(SoError::InvalidInput(format!(
                "FeOlsModel::fit_multi: design matrix must be non-empty, got {n_input}x{p}"
            )));
        }
        for (k, y) in ys.iter().enumerate() {
            if y.len() != n_input {
                return Err(SoError::DimensionMismatch {
                    context: format!("FeOlsModel::fit_multi outcome y[{k}]"),
                    expected: n_input,
                    actual: y.len(),
                });
            }
        }
        for (dim, grp) in fe_groups.iter().enumerate() {
            if grp.len() != n_input {
                return Err(SoError::DimensionMismatch {
                    context: format!("FeOlsModel::fit_multi fixed-effect dimension {dim}"),
                    expected: n_input,
                    actual: grp.len(),
                });
            }
        }

        match missing {
            MissingPolicy::Propagate => Err(SoError::InvalidInput(
                "FeOlsModel::fit_multi does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
                    .to_owned(),
            )),
            MissingPolicy::Raise => {
                for (k, y) in ys.iter().enumerate() {
                    validate_finite_slice(&format!("y[{k}]"), y)?;
                }
                let prepared = std::sync::Arc::new(Self::prepare(x, fe_groups, config)?);
                let mut fits = prepared.fit_outcomes(ys, None)?;
                for fit in &mut fits {
                    fit.prepared = Some(std::sync::Arc::clone(&prepared));
                }
                Ok(fits)
            }
            MissingPolicy::Omit => {
                if let Some(w_raw) = config.weights.as_slice()
                    && w_raw.len() != n_input
                {
                    return Err(SoError::DimensionMismatch {
                        context: "FeOlsModel weights".to_owned(),
                        expected: n_input,
                        actual: w_raw.len(),
                    });
                }

                let mut kept_rows = Vec::with_capacity(n_input);
                for i in 0..n_input {
                    let mut row_ok = true;
                    for j in 0..p {
                        let v = x[(i, j)];
                        if v.is_infinite() {
                            return Err(SoError::NonFiniteInput {
                                name: format!("x[:, {j}]"),
                                index: i,
                            });
                        }
                        if v.is_nan() {
                            row_ok = false;
                        }
                    }
                    for (k, y) in ys.iter().enumerate() {
                        let v = y[i];
                        if v.is_infinite() {
                            return Err(SoError::NonFiniteInput {
                                name: format!("y[{k}]"),
                                index: i,
                            });
                        }
                        if v.is_nan() {
                            row_ok = false;
                        }
                    }
                    if let Some(w_raw) = config.weights.as_slice() {
                        let wi = w_raw[i];
                        if wi.is_infinite() {
                            return Err(SoError::NonFiniteInput {
                                name: "weights".to_owned(),
                                index: i,
                            });
                        }
                        if wi.is_nan() {
                            row_ok = false;
                        }
                    }
                    if row_ok {
                        kept_rows.push(i);
                    }
                }

                if kept_rows.is_empty() {
                    return Err(SoError::InsufficientObservations {
                        context: "FeOlsModel::fit_multi common sample".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                let has_interior = MissingPolicy::has_interior_omission(&kept_rows);
                let weights_kept = config.weights.select_rows(&kept_rows)?;

                if kept_rows.len() == n_input {
                    let mut cfg_ok = config.clone();
                    cfg_ok.weights = weights_kept;
                    cfg_ok.missing = MissingPolicy::Raise;
                    let prepared =
                        std::sync::Arc::new(Self::prepare_inner(x, fe_groups, &cfg_ok, false)?);
                    let mut fits = prepared.fit_outcomes(ys, None)?;
                    for fit in &mut fits {
                        fit.prepared = Some(std::sync::Arc::clone(&prepared));
                    }
                    return Ok(fits);
                }

                let n_sub = kept_rows.len();
                let x_sub = Mat::from_fn(n_sub, p, |r, c| x[(kept_rows[r], c)]);
                let ys_sub: Vec<Vec<f64>> = ys
                    .iter()
                    .map(|y| kept_rows.iter().map(|&i| y[i]).collect())
                    .collect();
                let ys_sub_refs: Vec<&[f64]> = ys_sub.iter().map(Vec::as_slice).collect();
                let fe_sub: Vec<Vec<usize>> = fe_groups
                    .iter()
                    .map(|g| kept_rows.iter().map(|&i| g[i]).collect())
                    .collect();
                let fe_sub_refs: Vec<&[usize]> = fe_sub.iter().map(Vec::as_slice).collect();

                let mut cfg_sub = config.clone();
                cfg_sub.weights = weights_kept;
                cfg_sub.missing = MissingPolicy::Raise;
                cfg_sub.vcov = config.vcov.subset(&kept_rows, n_input)?;

                let prepared = std::sync::Arc::new(Self::prepare_inner(
                    x_sub.as_ref(),
                    &fe_sub_refs,
                    &cfg_sub,
                    has_interior,
                )?);
                let mut fits = prepared.fit_outcomes(&ys_sub_refs, None)?;
                let mut full_mask = vec![false; n_input];
                if let Some(first) = fits.first() {
                    for (&orig_i, &is_act) in kept_rows.iter().zip(first.active_mask.iter()) {
                        full_mask[orig_i] = is_act;
                    }
                }
                for fit in &mut fits {
                    fit.n_obs_input = n_input;
                    fit.active_mask = full_mask.clone();
                    fit.prepared = Some(std::sync::Arc::clone(&prepared));
                }
                Ok(fits)
            }
        }
    }

    /// Fit a multi-way HDFE panel model from an econometric Wilkinson–Rogers formula
    /// (e.g. `"y ~ x1 + x2 | firm + year"`) against a zero-copy [`TableView`].
    ///
    /// Atomically aligns formula terms, fixed effects, typed `weights`, and cluster/time IDs
    /// via [`Formula::materialize_with_aux`] under `config.missing`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf`, formula parse/materialization
    /// errors, or estimation failures.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        config: &FeOlsConfig,
    ) -> SoResult<FeOlsFit> {
        config
            .missing
            .validate_for_estimation("FeOlsModel::fit_formula")?;
        let orig_nrows = table.nrows();
        if let Some(w_raw) = config.weights.as_slice()
            && w_raw.len() != orig_nrows
        {
            return Err(SoError::DimensionMismatch {
                context: "FeOlsModel::fit_formula weights".to_owned(),
                expected: orig_nrows,
                actual: w_raw.len(),
            });
        }
        let parsed = Formula::parse(formula)?;
        validate_fe_ols_formula_clauses(&parsed, "FeOlsModel::fit_formula")?;
        parsed.validate_lossless_numeric_i64("FeOlsModel::fit_formula", table)?;

        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = config.weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        let dm = parsed.materialize_with_aux(table, config.missing, &aux_numeric, &[])?;
        let Some(ref y_col) = dm.y else {
            return Err(SoError::FormulaError(
                "FeOlsModel::fit_formula requires a two-sided formula with a response LHS"
                    .to_owned(),
            ));
        };
        let y_vec = col_to_vec(y_col.as_ref());
        let fe_refs: Vec<&[usize]> = dm.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();

        let has_interior = dm.has_interior_omission();
        let weights_kept = config.weights.select_rows(&dm.kept_rows)?;
        let mut cfg = config.clone();
        cfg.col_names = Some(dm.col_names.clone());
        cfg.weights = weights_kept;
        cfg.missing = MissingPolicy::Raise;
        cfg.vcov = config.vcov.subset(&dm.kept_rows, orig_nrows)?;

        let mut fit = Self::fit_with_encoding_and_slopes(
            &y_vec,
            dm.x.as_ref(),
            &fe_refs,
            &dm.fe_slopes,
            &cfg,
            Some(dm.encoding),
            has_interior,
        )?;
        if let Some(ref sunab_meta) = dm.sunab {
            apply_sunab_to_feols_fit(&mut fit, sunab_meta, &cfg.weights, cfg.alpha)?;
        }
        if dm.kept_rows.len() != orig_nrows {
            let mut full_mask = vec![false; orig_nrows];
            for (&orig_i, &is_act) in dm.kept_rows.iter().zip(fit.active_mask.iter()) {
                full_mask[orig_i] = is_act;
            }
            fit.n_obs_input = orig_nrows;
            fit.active_mask = full_mask;
        }
        Ok(fit)
    }

    fn fit_with_encoding(
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &FeOlsConfig,
        encoding: Option<FormulaEncoding>,
        has_interior_omission: bool,
    ) -> SoResult<FeOlsFit> {
        Self::fit_with_encoding_and_slopes(
            y,
            x,
            fe_groups,
            &[],
            config,
            encoding,
            has_interior_omission,
        )
    }

    fn fit_with_encoding_and_slopes(
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        fe_slopes: &[HdfeSlopeSpec],
        config: &FeOlsConfig,
        encoding: Option<FormulaEncoding>,
        has_interior_omission: bool,
    ) -> SoResult<FeOlsFit> {
        config.validate()?;
        validate_xy("FeOlsModel::fit", x, y)?;
        let prepared = std::sync::Arc::new(Self::prepare_inner_with_slopes(
            x,
            fe_groups,
            fe_slopes,
            config,
            has_interior_omission,
        )?);
        let mut fit = prepared.fit_outcome(y, None)?;
        fit.encoding = encoding;
        fit.prepared = Some(prepared);
        Ok(fit)
    }

    /// Fit a multi-way HDFE panel OLS / WLS model aligned to `rows` and return a composable
    /// [`Estimate`] for slope regressor `target_col` (`0..x.ncols()`).
    ///
    /// Delegates to [`FeOlsModel::prepare`] + [`PreparedFeOls::estimate_outcome`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, rank deficiency after FE absorption, insufficient
    /// active observations, or HDFE CG failure.
    pub fn estimate(
        rows: &Rows,
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        target_col: usize,
        config: &FeOlsConfig,
    ) -> SoResult<Estimate> {
        config.validate()?;
        validate_xy("FeOlsModel::estimate", x, y)?;
        if rows.len() != x.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "FeOlsModel::estimate rows".to_owned(),
                expected: x.nrows(),
                actual: rows.len(),
            });
        }
        if target_col >= x.ncols() {
            return Err(SoError::InvalidInput(format!(
                "FeOlsModel::estimate: target_col {target_col} out of bounds for {} regressor(s)",
                x.ncols()
            )));
        }
        let mut cfg = config.clone();
        cfg.vcov = PanelVcovSpec::HC0;
        let prepared = Self::prepare(x, fe_groups, &cfg)?;
        prepared.estimate_outcome(rows, y, None, target_col)
    }

    /// Fit a multi-way HDFE panel model from an econometric Wilkinson–Rogers formula
    /// (e.g. `"y ~ x1 + x2 | firm + year"`) against a zero-copy [`TableView`], verifying
    /// `unit_col` alignment against `rows` and returning a composable [`Estimate`] for `term`.
    ///
    /// Rows omitted by formula missingness, zero weights, or iterative singleton pruning are
    /// mapped cleanly via [`Rows::select_local_indices`] onto the root [`so_infer::Sample`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `unit_col` ID mismatch, missing or ambiguous `term`, rank
    /// deficiency after FE absorption, or HDFE estimation failure.
    pub fn estimate_formula(
        rows: &Rows,
        formula_fe: &str,
        table: &TableView<'_>,
        unit_col: &str,
        term: &str,
        config: &FeOlsConfig,
    ) -> SoResult<Estimate> {
        rows.verify_table_ids(table, unit_col)?;
        config.validate()?;

        let orig_nrows = table.nrows();
        if let Some(w_raw) = config.weights.as_slice()
            && w_raw.len() != orig_nrows
        {
            return Err(SoError::DimensionMismatch {
                context: "FeOlsModel::estimate_formula weights".to_owned(),
                expected: orig_nrows,
                actual: w_raw.len(),
            });
        }

        let parsed = Formula::parse(formula_fe)?;
        validate_fe_ols_formula_clauses(&parsed, "FeOlsModel::estimate_formula")?;
        // Heed ADR-005 / #100: when formula uses `.` wildcard, exclude auxiliary `unit_col`
        // from numeric I64 lossless validation so arbitrary 64-bit unit IDs never falsely fail.
        if parsed.contains_dot() {
            let mut filtered_cols = Vec::with_capacity(table.ncols());
            for name in table.column_names() {
                if name != unit_col
                    && let Ok(col) = table.column(name)
                {
                    filtered_cols.push((name, col));
                }
            }
            let filtered_view = TableView::from_columns(filtered_cols)?;
            parsed.validate_lossless_numeric_i64("FeOlsModel::estimate_formula", &filtered_view)?;
        } else {
            parsed.validate_lossless_numeric_i64("FeOlsModel::estimate_formula", table)?;
        }
        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = config.weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        let dm =
            parsed.materialize_with_aux(table, MissingPolicy::Omit, &aux_numeric, &[unit_col])?;
        if dm.sunab.is_some() {
            return Err(SoError::UnsupportedOperation(
                "FeOlsModel::estimate_formula does not support `sunab(...)` two-stage IW aggregation; use FeOlsModel::fit_formula".to_owned(),
            ));
        }
        let Some(ref y_col) = dm.y else {
            return Err(SoError::FormulaError(
                "FeOlsModel::estimate_formula requires a two-sided formula with a response LHS"
                    .to_owned(),
            ));
        };

        let mut matched: Option<usize> = None;
        for (idx, name) in dm.col_names.iter().enumerate() {
            if name == term {
                if matched.is_some() {
                    return Err(SoError::InvalidInput(format!(
                        "FeOlsModel::estimate_formula: term `{term}` matched multiple design columns"
                    )));
                }
                matched = Some(idx);
            }
        }
        let target_col = matched.ok_or_else(|| {
            SoError::InvalidInput(format!(
                "FeOlsModel::estimate_formula: term `{term}` not found in design columns {:?}",
                dm.col_names
            ))
        })?;

        let y_vec = col_to_vec(y_col.as_ref());
        let fe_refs: Vec<&[usize]> = dm.fe_groups.iter().map(|(_, v)| v.as_slice()).collect();
        let rows_kept = rows.select_local_indices(&dm.kept_rows)?;

        let mut cfg = config.clone();
        cfg.col_names = Some(dm.col_names.clone());
        cfg.vcov = PanelVcovSpec::HC0;
        cfg.weights = config.weights.select_rows(&dm.kept_rows)?;
        cfg.missing = MissingPolicy::Raise;

        let prepared = Self::prepare_inner_with_slopes(
            dm.x.as_ref(),
            &fe_refs,
            &dm.fe_slopes,
            &cfg,
            dm.has_interior_omission(),
        )?;
        prepared.estimate_outcome(&rows_kept, &y_vec, None, target_col)
    }
}

/// Apply Sun–Abraham (2021) stage-2 interaction-weighted (IW) cohort-share aggregation `M_IW`
/// in-place onto a stage-1 [`FeOlsFit`], storing `M_IW` on `fit.sunab_agg` so refit-free
/// `.recompute_vcov()` and `.with_vcov()` preserve exact IW covariance.
pub(crate) fn apply_sunab_to_feols_fit(
    fit: &mut FeOlsFit,
    meta: &SunAbMetadata,
    kept_weights: &Weights,
    alpha: f64,
) -> SoResult<()> {
    let n_kept = meta.row_cohort_event.len();
    if fit.active_mask.len() != n_kept {
        return Err(SoError::DimensionMismatch {
            context: "sunab active_mask alignment".to_owned(),
            expected: n_kept,
            actual: fit.active_mask.len(),
        });
    }
    let row_weights: Vec<f64> = (0..n_kept)
        .map(|r| {
            if !fit.active_mask[r] {
                0.0
            } else if let Some(w) = kept_weights.as_slice() {
                w[r]
            } else {
                1.0
            }
        })
        .collect();
    let targets = meta.compute_targets(Some(&row_weights))?;
    let prepared = fit.prepared.as_deref().ok_or_else(|| {
        SoError::InvalidInput(
            "apply_sunab_to_feols_fit requires an attached PreparedFeOls factorization".to_owned(),
        )
    })?;
    let indep_cols: BTreeSet<usize> = prepared.qr.independent_columns().into_iter().collect();
    let stage1_full_rank = indep_cols.len() == fit.coefficients.len();
    for target in &targets {
        for &(col_idx, w) in &target.weights {
            if w > 0.0 && !indep_cols.contains(&col_idx) {
                let cell_name = fit
                    .col_names
                    .get(col_idx)
                    .map_or("<unknown>", String::as_str);
                return Err(SoError::SingularMatrix(format!(
                    "sunab(...) target `{}` aggregates unidentified/collinear stage-1 cell `{cell_name}` (column {col_idx}) with positive cohort-share weight {w:.6}",
                    target.label
                )));
            }
        }
    }

    let sunab_cols: BTreeSet<usize> = meta.cells.iter().map(|c| c.design_col_idx).collect();
    let mut out_names =
        Vec::with_capacity(fit.col_names.len().saturating_sub(sunab_cols.len()) + targets.len());
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(out_names.capacity());
    let mut emitted_sunab = false;

    for (j, name) in fit.col_names.iter().enumerate() {
        if sunab_cols.contains(&j) {
            if !emitted_sunab {
                for target in &targets {
                    out_names.push(target.label.clone());
                    rows.push(target.weights.clone());
                }
                emitted_sunab = true;
            }
        } else {
            out_names.push(name.clone());
            rows.push(vec![(j, 1.0)]);
        }
    }
    if !emitted_sunab {
        for target in &targets {
            out_names.push(target.label.clone());
            rows.push(target.weights.clone());
        }
    }

    let agg = SunAbAggregation {
        rows,
        stage1_full_rank,
    };
    let beta_iw = agg.transform_coef(&fit.coefficients);
    let vcov_iw = agg.transform_vcov(fit.vcov.as_ref())?;
    let std_errors = std_errors_from_vcov(vcov_iw.as_ref());
    let (t_values, p_values, conf_int) = t_inference(&beta_iw, &std_errors, fit.df_t, alpha)?;

    fit.coefficients = beta_iw;
    fit.vcov = vcov_iw;
    fit.std_errors = std_errors;
    fit.t_values = t_values;
    fit.p_values = p_values;
    fit.conf_int = conf_int;
    fit.col_names = out_names;
    fit.sunab_agg = Some(agg);
    Ok(())
}

/// Reject formula clauses unsupported by [`FeOlsModel`] (`offset(...)`, IV `| (endog ~ z)`,
/// and mixed-effects `random_effects`) explicitly rather than silently ignoring them.
pub(crate) fn validate_fe_ols_formula_clauses(parsed: &Formula, caller: &str) -> SoResult<()> {
    if !parsed.offsets.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: `offset(...)` formula terms are not supported by FeOlsModel"
        )));
    }
    if parsed.iv.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: IV formula clauses `| (endog ~ z)` are not supported by FeOlsModel; use Iv2SlsModel"
        )));
    }
    if !parsed.random_effects.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: mixed-effects random_effects `( ... | group )` clauses are not supported by FeOlsModel"
        )));
    }
    Ok(())
}

/// Euclidean distance from unit coordinate vector $e_{\text{col}}$ to the numerical row space
/// spanned by the first `rank` right singular vectors in `v` ($p \times k$).
fn svd_col_null_distance(v: MatRef<'_, f64>, rank: usize, col: usize) -> f64 {
    let k = v.ncols();
    let mut row_sq = 0.0_f64;
    for j in 0..rank.min(k) {
        let entry = v[(col, j)];
        row_sq += entry * entry;
    }
    if k == v.nrows() {
        let mut null_sq = 0.0_f64;
        for j in rank..k {
            let entry = v[(col, j)];
            null_sq += entry * entry;
        }
        null_sq.sqrt()
    } else {
        (1.0 - row_sq).max(0.0).sqrt()
    }
}

/// Cross-check a candidate column on a rank-dropped LOCO complement matrix using unit-norm
/// scaling over all nonzero columns (`norm > zero_tol`) via `rank(A_nz) - rank(A_{nz \ col}) == 1`.
fn confirm_loco_col_unit_scaled(
    x_loco: MatRef<'_, f64>,
    col_norms: &[f64],
    target_col: usize,
    zero_tol: f64,
    dist_in_row_max: f64,
) -> Result<bool, String> {
    let m = x_loco.nrows();
    let p = x_loco.ncols();
    let mut nz_cols: Vec<usize> = Vec::with_capacity(p);
    for (j, &norm) in col_norms.iter().enumerate() {
        if norm > zero_tol && norm.is_finite() {
            nz_cols.push(j);
        }
    }
    let Some(target_pos) = nz_cols.iter().position(|&c| c == target_col) else {
        return Ok(false);
    };
    let k_nz = nz_cols.len();
    if k_nz == 1 {
        return Ok(true);
    }

    let mut a_unit = Mat::<f64>::zeros(m, k_nz);
    let mut a_drop = Mat::<f64>::zeros(m, k_nz - 1);
    for i in 0..m {
        let mut dcol = 0usize;
        for (pos, &orig_j) in nz_cols.iter().enumerate() {
            let val = x_loco[(i, orig_j)] / col_norms[orig_j];
            a_unit[(i, pos)] = val;
            if pos != target_pos {
                a_drop[(i, dcol)] = val;
                dcol += 1;
            }
        }
    }

    let svd_u = SvdSolver::factor_thin(a_unit.as_ref())
        .map_err(|err| format!("unit-scaled LOCO SVD failed: {err}"))?;
    let svd_d = SvdSolver::factor_thin(a_drop.as_ref())
        .map_err(|err| format!("unit-scaled LOCO complement SVD failed: {err}"))?;

    let s_u = svd_u.singular_values();
    let s_d = svd_d.singular_values();
    let s_max_u = s_u.first().copied().unwrap_or(0.0);
    if s_max_u <= 0.0 || !s_max_u.is_finite() {
        return Ok(false);
    }

    let base_rel = (m.max(k_nz) as f64) * f64::EPSILON;
    let s_ref = s_max_u.max(1.0);
    let tol_lo = (base_rel * s_ref).max(zero_tol);
    let tol_hi = ((1e3 * base_rel) * s_ref).max(10.0 * zero_tol);

    let r_u_lo = s_u.iter().filter(|&&sv| sv > tol_lo).count();
    let r_u_hi = s_u.iter().filter(|&&sv| sv > tol_hi).count();
    let r_d_lo = s_d.iter().filter(|&&sv| sv > tol_lo).count();
    let r_d_hi = s_d.iter().filter(|&&sv| sv > tol_hi).count();

    if r_u_lo.saturating_sub(r_d_lo) != 1 || r_u_hi.saturating_sub(r_d_hi) != 1 {
        return Ok(false);
    }
    let u_dist_lo = svd_col_null_distance(svd_u.v(), r_u_lo, target_pos);
    let u_dist_hi = svd_col_null_distance(svd_u.v(), r_u_hi, target_pos);
    Ok(u_dist_lo <= dist_in_row_max && u_dist_hi <= dist_in_row_max)
}

/// Verify precondition (P3): `requested_weights` equals `c * prepared_weights` for a single
/// strictly positive scalar `c > 0` across all `n_obs_input` rows, with identical zero-weight
/// support. Returns the total effective weight scale `total_scale = c * base_weight_scale`
/// relative to the internally normalized weights `prepared_weights / base_weight_scale`.
fn verify_proportional_weights(
    prepared_weights: Option<&[f64]>,
    base_weight_scale: f64,
    requested_weights: Option<&[f64]>,
    n_obs_input: usize,
) -> SoResult<f64> {
    if prepared_weights.is_none() && requested_weights.is_none() {
        return Ok(base_weight_scale);
    }
    if let Some(wb) = requested_weights {
        if wb.len() != n_obs_input {
            return Err(SoError::DimensionMismatch {
                context: "FeOlsModel weights".to_owned(),
                expected: n_obs_input,
                actual: wb.len(),
            });
        }
        validate_finite_slice("weights", wb)?;
        for (i, &wi) in wb.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "FeOlsModel weight at index {i} must be non-negative, got {wi}"
                )));
            }
        }
    }

    let mut total_scale: Option<f64> = None;
    for i in 0..n_obs_input {
        let wa_i = prepared_weights.map_or(1.0, |w| w[i]);
        let wb_i = requested_weights.map_or(1.0, |w| w[i]);
        if (wa_i == 0.0) != (wb_i == 0.0) {
            return Err(SoError::InvalidInput(
                "PreparedFeOls: zero-weight support differs from prepared weights; re-prepare with matching weights"
                    .to_owned(),
            ));
        }
        if wa_i > 0.0 {
            let wa_norm_i = wa_i / base_weight_scale;
            if !wa_norm_i.is_finite() || wa_norm_i <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "PreparedFeOls: prepared weight normalization underflowed or overflowed"
                        .to_owned(),
                ));
            }
            let ratio = wb_i / wa_norm_i;
            if !ratio.is_finite() || ratio <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "PreparedFeOls: weight proportionality ratio overflowed or underflowed"
                        .to_owned(),
                ));
            }
            if let Some(c) = total_scale {
                let expected = c * wa_norm_i;
                if !expected.is_finite()
                    || (wb_i - expected).abs() > 1e-12 * wb_i.max(expected)
                    || (ratio - c).abs() > 1e-12 * c.max(ratio)
                {
                    return Err(SoError::InvalidInput(
                        "PreparedFeOls: weights are not proportional to prepared weights; re-prepare with matching weights"
                            .to_owned(),
                    ));
                }
            } else {
                total_scale = Some(ratio);
            }
        }
    }

    total_scale.ok_or_else(|| {
        SoError::InvalidInput(
            "FeOlsModel weights must contain at least one strictly positive value".to_owned(),
        )
    })
}

/// Check in $O(n_{\text{active}})$ whether compact `0..k_g` FE group IDs are strictly nested
/// within cluster labels (every FE level maps to a unique cluster label).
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

/// Compute `df_resid` for covariance finite-sample correction accounting for nested FEs
/// under one-way or multi-way clustering (matching `fixest` / `reghdfe` / `linearmodels`).
fn compute_vcov_df_resid(
    n_eff: f64,
    rank: usize,
    fe_state: &PreparedFeState,
    active_vcov: &PanelVcovSpec,
    nested_fe_dof_adjust: bool,
) -> SoResult<f64> {
    let absorbed_dof = fe_state.absorbed_dof();
    let base_df = n_eff - (rank as f64) - (absorbed_dof as f64);
    let PreparedFeState::Absorbed(hdfe) = fe_state else {
        return Ok(base_df);
    };
    if !nested_fe_dof_adjust {
        return Ok(base_df);
    }
    let cluster_slices = active_vcov.cluster_slices();
    if cluster_slices.is_empty() {
        return Ok(base_df);
    }

    let mut non_nested_intercept_dims: Vec<usize> = Vec::new();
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

    let df_adj = n_eff - (rank as f64) - (eff_fe_dof as f64);
    Ok(df_adj.max(1.0))
}

fn compute_panel_tss(
    y_full: &[f64],
    y_tilde: &[f64],
    active_indices: &[usize],
    active_weights: Option<&[f64]>,
    no_fe: bool,
    has_intercept: bool,
) -> (f64, f64) {
    let sum_w: f64 = match active_weights {
        Some(w) => w.iter().sum(),
        None => active_indices.len() as f64,
    };
    let y_bar: f64 = match active_weights {
        Some(w) => {
            let num: f64 = active_indices
                .iter()
                .zip(w.iter())
                .map(|(&idx, &wi)| wi * y_full[idx])
                .sum();
            num / sum_w
        }
        None => {
            let num: f64 = active_indices.iter().map(|&idx| y_full[idx]).sum();
            num / sum_w
        }
    };

    let tss_overall: f64 = match active_weights {
        Some(w) => active_indices
            .iter()
            .zip(w.iter())
            .map(|(&idx, &wi)| {
                let d = y_full[idx] - y_bar;
                wi * d * d
            })
            .sum(),
        None => active_indices
            .iter()
            .map(|&idx| {
                let d = y_full[idx] - y_bar;
                d * d
            })
            .sum(),
    };

    let tss_within = if !no_fe {
        match active_weights {
            Some(w) => y_tilde
                .iter()
                .zip(w.iter())
                .map(|(&yi, &wi)| wi * yi * yi)
                .sum(),
            None => y_tilde.iter().map(|&yi| yi * yi).sum(),
        }
    } else if has_intercept {
        tss_overall
    } else {
        match active_weights {
            Some(w) => y_tilde
                .iter()
                .zip(w.iter())
                .map(|(&yi, &wi)| wi * yi * yi)
                .sum(),
            None => y_tilde.iter().map(|&yi| yi * yi).sum(),
        }
    };

    (tss_overall, tss_within)
}

// ============================================================================
// 2. Random Effects Panel GLS (`RandomEffectsModel`)
// ============================================================================

/// Variance-component estimation method for [`RandomEffectsModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ReVarianceMethod {
    /// Swamy–Arora (1972) variance components from Within & Between regressions (default, matching `linearmodels`).
    #[default]
    SwamyArora,
    /// Wallace–Hussain (1969) variance components from Pooled OLS residuals.
    WallaceHussain,
    /// Nerlove (1971) variance components from Within regression fixed effects.
    Nerlove,
}

/// Configuration for [`RandomEffectsModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomEffectsConfig {
    /// Variance component estimator (default `SwamyArora`).
    pub method: ReVarianceMethod,
    /// Covariance estimator for GLS standard errors (default `Homoskedastic`).
    pub vcov: PanelVcovSpec,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional explicit predictor column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for RandomEffectsConfig {
    fn default() -> Self {
        Self {
            method: ReVarianceMethod::SwamyArora,
            vcov: PanelVcovSpec::Homoskedastic,
            alpha: 0.05,
            col_names: None,
        }
    }
}

/// Fitted Random Effects GLS model returned by [`RandomEffectsModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomEffectsFit {
    /// Estimated GLS coefficients $\hat{\beta}_{\text{RE}} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Covariance estimator tag.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Estimated idiosyncratic residual variance $\hat{\sigma}_u^2$.
    pub sigma_u2: f64,
    /// Estimated entity random-effect variance $\hat{\sigma}_\alpha^2$.
    pub sigma_alpha2: f64,
    /// Intraclass correlation / variance share $\rho = \hat{\sigma}_\alpha^2 / (\hat{\sigma}_\alpha^2 + \hat{\sigma}_u^2)$.
    pub rho: f64,
    /// Mean quasi-demeaning weight $\bar{\theta}$ across entities.
    pub theta_mean: f64,
    /// Minimum quasi-demeaning weight $\min_i \theta_i$.
    pub theta_min: f64,
    /// Maximum quasi-demeaning weight $\max_i \theta_i$.
    pub theta_max: f64,
    /// Overall $R^2$ on untransformed data.
    pub r2_overall: f64,
    /// Within $R^2$ evaluated at $\hat{\beta}_{\text{RE}}$.
    pub r2_within: f64,
    /// Between $R^2$ evaluated at $\hat{\beta}_{\text{RE}}$.
    pub r2_between: f64,
    /// GLS $R^2$ on quasi-demeaned data.
    pub r2_gls: f64,
    /// Untransformed composite residuals $y - X \hat{\beta}_{\text{RE}}$.
    pub residuals: Vec<f64>,
    /// Quasi-demeaned GLS residuals $y^* - X^* \hat{\beta}_{\text{RE}}$.
    pub gls_residuals: Vec<f64>,
    /// Total observation count $n$.
    pub n_obs: usize,
    /// Number of distinct panel entities $N$.
    pub n_entities: usize,
    /// Residual degrees of freedom `n_obs - rank`.
    pub df_resid: f64,
    /// Numerical rank of $X^*$.
    pub rank: usize,
    /// Variance component estimation method used.
    pub method: ReVarianceMethod,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl RandomEffectsFit {
    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Entities".to_owned(), format!("{}", self.n_entities)),
            ("Method".to_owned(), format!("{:?}", self.method)),
            (
                "sigma_u / sigma_alpha".to_owned(),
                format!(
                    "{:.4} / {:.4} (rho={:.4})",
                    self.sigma_u2.sqrt(),
                    self.sigma_alpha2.sqrt(),
                    self.rho
                ),
            ),
            (
                "theta (mean/min/max)".to_owned(),
                format!(
                    "{:.4} / {:.4} / {:.4}",
                    self.theta_mean, self.theta_min, self.theta_max
                ),
            ),
            ("R2 (overall)".to_owned(), format!("{:.4}", self.r2_overall)),
            ("R2 (within)".to_owned(), format!("{:.4}", self.r2_within)),
            ("R2 (between)".to_owned(), format!("{:.4}", self.r2_between)),
            ("R2 (GLS)".to_owned(), format!("{:.4}", self.r2_gls)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Random Effects Panel GLS Results",
            metadata,
            &coefs,
            vec![format!("Covariance: {}", self.vcov_kind)],
        )
    }
}

/// One-way Random Effects Panel GLS estimator supporting unbalanced panels.
#[derive(Debug, Clone, Copy, Default)]
pub struct RandomEffectsModel;

impl RandomEffectsModel {
    /// Fit a Random Effects GLS panel model with exact unbalanced quasi-demeaning.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs are non-finite, dimensions mismatch, fewer than 2 entities
    /// exist, or variance component degrees of freedom are non-positive.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        entity_ids: &[usize],
        config: &RandomEffectsConfig,
    ) -> SoResult<RandomEffectsFit> {
        validate_alpha(config.alpha)?;
        let (n, p) = validate_xy("RandomEffectsModel::fit", x, y)?;
        if entity_ids.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "RandomEffectsModel entity_ids".to_owned(),
                expected: n,
                actual: entity_ids.len(),
            });
        }
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;

        let mut entity_rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &eid) in entity_ids.iter().enumerate() {
            entity_rows.entry(eid).or_default().push(i);
        }
        let n_entities = entity_rows.len();
        if n_entities < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RandomEffectsModel entities".to_owned(),
                required: 2,
                actual: n_entities,
            });
        }

        // Entity means (y_bar_i, x_bar_i) and entity counts T_i.
        let mut entity_list: Vec<(usize, Vec<usize>, f64, Vec<f64>)> =
            Vec::with_capacity(n_entities);
        let mut row_entity_idx = vec![0usize; n];
        for (e_idx, (eid, rows)) in entity_rows.into_iter().enumerate() {
            let ti = rows.len() as f64;
            let mut y_mean = 0.0_f64;
            let mut x_mean = vec![0.0_f64; p];
            for &r in &rows {
                row_entity_idx[r] = e_idx;
                y_mean += y[r];
                for (j, slot) in x_mean.iter_mut().enumerate() {
                    *slot += x[(r, j)];
                }
            }
            y_mean /= ti;
            for slot in &mut x_mean {
                *slot /= ti;
            }
            entity_list.push((eid, rows, y_mean, x_mean));
        }

        // Within-demeaned arrays.
        let y_within: Vec<f64> = (0..n)
            .map(|r| y[r] - entity_list[row_entity_idx[r]].2)
            .collect();
        let x_within = Mat::from_fn(n, p, |r, j| x[(r, j)] - entity_list[row_entity_idx[r]].3[j]);

        // Between arrays (N x p).
        let y_between: Vec<f64> = entity_list.iter().map(|e| e.2).collect();
        let x_between = Mat::from_fn(n_entities, p, |i, j| entity_list[i].3[j]);

        // Harmonic mean T_bar_h = N / sum(1 / T_i).
        let sum_inv_t: f64 = entity_list.iter().map(|e| 1.0 / (e.1.len() as f64)).sum();
        let t_harmonic = (n_entities as f64) / sum_inv_t;

        // Pre-demeaned input column scales so variance-component QR stages handle mixed-scale
        // regressors (e.g. [1, 1e-10, 1e10]) without dropping valid small-scale columns while
        // still dropping time-invariant columns (e.g. intercept) in within-demeaned regressions.
        let x_scales = column_scales(x, 1.0)?;

        let (sigma_u2, sigma_alpha2) = match config.method {
            ReVarianceMethod::SwamyArora => {
                let (rss_w, k_w) =
                    solve_rss_and_rank(x_within.as_ref(), &y_within, &x_scales, Some(1e-10))?;
                let df_w = (n as f64) - (n_entities as f64) - (k_w as f64);
                if df_w <= 0.0 {
                    return Err(SoError::InsufficientObservations {
                        context: "RandomEffects Swamy-Arora within DOF".to_owned(),
                        required: n_entities + k_w + 1,
                        actual: n,
                    });
                }
                let s2_u = (rss_w / df_w).max(0.0);

                let (rss_b, k_b) =
                    solve_rss_and_rank(x_between.as_ref(), &y_between, &x_scales, None)?;
                let df_b = (n_entities as f64) - (k_b as f64);
                if df_b <= 0.0 {
                    return Err(SoError::InsufficientObservations {
                        context: "RandomEffects Swamy-Arora between DOF".to_owned(),
                        required: k_b + 1,
                        actual: n_entities,
                    });
                }
                let s2_b = (rss_b / df_b).max(0.0);
                let s2_a = (s2_b - s2_u / t_harmonic).max(0.0);
                (s2_u, s2_a)
            }
            ReVarianceMethod::WallaceHussain => {
                let x_eq = Mat::from_fn(n, p, |i, j| x[(i, j)] / x_scales[j]);
                let qr_pool = ColPivQrSolver::factor(x_eq.as_ref(), None)?;
                let beta_pool_eq = col_to_vec(qr_pool.solve_ls(col_ref_from_slice(y))?.as_ref());
                let fit_pool = mat_vec_mul(x_eq.as_ref(), &beta_pool_eq)?;
                let resid_pool: Vec<f64> = y
                    .iter()
                    .zip(fit_pool.iter())
                    .map(|(&yi, &fi)| yi - fi)
                    .collect();

                let mut rss_w = 0.0_f64;
                let mut rss_b = 0.0_f64;
                for (_, rows, _, _) in &entity_list {
                    let e_bar =
                        rows.iter().map(|&r| resid_pool[r]).sum::<f64>() / (rows.len() as f64);
                    rss_b += e_bar * e_bar;
                    for &r in rows {
                        let d = resid_pool[r] - e_bar;
                        rss_w += d * d;
                    }
                }
                let df_w = (n.saturating_sub(n_entities)).max(1) as f64;
                let s2_u = (rss_w / df_w).max(0.0);
                let s2_b = (rss_b / (n_entities as f64)).max(0.0);
                let s2_a = (s2_b - s2_u / t_harmonic).max(0.0);
                (s2_u, s2_a)
            }
            ReVarianceMethod::Nerlove => {
                let x_w_eq = Mat::from_fn(n, p, |i, j| x_within[(i, j)] / x_scales[j]);
                let qr_w = ColPivQrSolver::factor(x_w_eq.as_ref(), Some(1e-10))?;
                let beta_w_eq = if qr_w.rank() > 0 {
                    col_to_vec(qr_w.solve_ls(col_ref_from_slice(&y_within))?.as_ref())
                } else {
                    vec![0.0_f64; p]
                };
                let beta_w: Vec<f64> = beta_w_eq
                    .iter()
                    .zip(x_scales.iter())
                    .map(|(&b, &s)| b / s)
                    .collect();
                let fit_w = mat_vec_mul(x_w_eq.as_ref(), &beta_w_eq)?;
                let rss_w: f64 = y_within
                    .iter()
                    .zip(fit_w.iter())
                    .map(|(&yi, &fi)| (yi - fi).powi(2))
                    .sum();
                let s2_u = (rss_w / (n as f64)).max(0.0);

                // Fixed effects alpha_i = y_bar_i - x_bar_i' beta_w.
                let mut alphas = Vec::with_capacity(n_entities);
                for (_, _, y_bar, x_bar) in &entity_list {
                    let xb = dot(x_bar, &beta_w)?;
                    alphas.push(y_bar - xb);
                }
                let mean_a = alphas.iter().sum::<f64>() / (n_entities as f64);
                let s2_a = alphas.iter().map(|&a| (a - mean_a).powi(2)).sum::<f64>()
                    / ((n_entities - 1) as f64);
                (s2_u, s2_a.max(0.0))
            }
        };

        // Unbalanced exact quasi-demeaning theta_i = 1 - sqrt(sigma_u2 / (sigma_u2 + T_i * sigma_alpha2)).
        let mut thetas = Vec::with_capacity(n_entities);
        let mut theta_min = f64::INFINITY;
        let mut theta_max = f64::NEG_INFINITY;
        let mut theta_sum = 0.0_f64;
        for (_, rows, _, _) in &entity_list {
            let ti = rows.len() as f64;
            let th = if sigma_alpha2 <= 0.0 {
                0.0
            } else if sigma_u2 <= 0.0 {
                1.0
            } else {
                1.0 - (sigma_u2 / (sigma_u2 + ti * sigma_alpha2)).sqrt()
            };
            thetas.push(th);
            theta_min = theta_min.min(th);
            theta_max = theta_max.max(th);
            theta_sum += th;
        }
        let theta_mean = theta_sum / (n_entities as f64);

        let y_star: Vec<f64> = (0..n)
            .map(|r| {
                let ei = row_entity_idx[r];
                y[r] - thetas[ei] * entity_list[ei].2
            })
            .collect();
        let x_star = Mat::from_fn(n, p, |r, j| {
            let ei = row_entity_idx[r];
            x[(r, j)] - thetas[ei] * entity_list[ei].3[j]
        });

        let qr_gls = equilibrated_qr_full_rank(x_star.as_ref(), "RandomEffectsModel")?;
        let rank = qr_gls.rank();
        let df_resid = (n as f64) - (rank as f64);
        if df_resid <= 0.0 {
            return Err(SoError::InsufficientObservations {
                context: "RandomEffectsModel residual degrees of freedom".to_owned(),
                required: rank + 1,
                actual: n,
            });
        }

        let coefficients = so_linalg::col_to_vec(
            qr_gls
                .solve_ls(so_linalg::col_ref_from_slice(&y_star))?
                .as_ref(),
        );
        let bread = qr_gls.xtx_pinv()?;
        let hat_diag = qr_gls.hat_diag()?;

        let fitted_gls = mat_vec_mul(x_star.as_ref(), &coefficients)?;
        let gls_residuals: Vec<f64> = y_star
            .iter()
            .zip(fitted_gls.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let rss_gls: f64 = gls_residuals.iter().map(|&e| e * e).sum();
        let sigma2_gls = rss_gls / df_resid;

        let fitted_orig = mat_vec_mul(x, &coefficients)?;
        let residuals: Vec<f64> = y
            .iter()
            .zip(fitted_orig.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();

        let scores = Mat::from_fn(n, p, |i, j| x_star[(i, j)] * gls_residuals[i]);
        let (vcov, df_t_opt) = compute_panel_vcov(&SandwichInputs {
            bread: bread.as_ref(),
            scores: scores.as_ref(),
            spec: &config.vcov,
            df_resid,
            sigma2: Some(sigma2_gls),
            hat_diag: Some(&hat_diag),
        })?;
        let df_t = df_t_opt.unwrap_or(df_resid);
        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (t_values, p_values, conf_int) =
            t_inference(&coefficients, &std_errors, df_t, config.alpha)?;

        // Overall, Within, Between, and GLS R^2 evaluated at beta_RE.
        let y_mean_all = y.iter().sum::<f64>() / (n as f64);
        let tss_overall: f64 = y.iter().map(|&yi| (yi - y_mean_all).powi(2)).sum();
        let rss_overall: f64 = residuals.iter().map(|&e| e * e).sum();
        let r2_overall = if tss_overall > 0.0 {
            1.0 - rss_overall / tss_overall
        } else {
            0.0
        };

        let fit_w_re = mat_vec_mul(x_within.as_ref(), &coefficients)?;
        let rss_w_re: f64 = y_within
            .iter()
            .zip(fit_w_re.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();
        let tss_w: f64 = y_within.iter().map(|&yi| yi * yi).sum();
        let r2_within = if tss_w > 0.0 {
            1.0 - rss_w_re / tss_w
        } else {
            0.0
        };

        let fit_b_re = mat_vec_mul(x_between.as_ref(), &coefficients)?;
        let y_b_mean = y_between.iter().sum::<f64>() / (n_entities as f64);
        let tss_b: f64 = y_between.iter().map(|&yi| (yi - y_b_mean).powi(2)).sum();
        let rss_b_re: f64 = y_between
            .iter()
            .zip(fit_b_re.iter())
            .map(|(&yi, &fi)| (yi - fi).powi(2))
            .sum();
        let r2_between = if tss_b > 0.0 {
            1.0 - rss_b_re / tss_b
        } else {
            0.0
        };

        let y_star_mean = y_star.iter().sum::<f64>() / (n as f64);
        let tss_gls: f64 = if has_constant_column(x) {
            y_star.iter().map(|&yi| (yi - y_star_mean).powi(2)).sum()
        } else {
            y_star.iter().map(|&yi| yi * yi).sum()
        };
        let r2_gls = if tss_gls > 0.0 {
            1.0 - rss_gls / tss_gls
        } else {
            0.0
        };

        let total_var = sigma_alpha2 + sigma_u2;
        let rho = if total_var > 0.0 {
            sigma_alpha2 / total_var
        } else {
            0.0
        };

        Ok(RandomEffectsFit {
            coefficients,
            vcov,
            vcov_kind: config.vcov.to_vcov_kind(),
            std_errors,
            t_values,
            p_values,
            conf_int,
            sigma_u2,
            sigma_alpha2,
            rho,
            theta_mean,
            theta_min,
            theta_max,
            r2_overall,
            r2_within,
            r2_between,
            r2_gls,
            residuals,
            gls_residuals,
            n_obs: n,
            n_entities,
            df_resid,
            rank,
            method: config.method,
            col_names,
        })
    }
}

fn solve_rss_and_rank(
    x: MatRef<'_, f64>,
    y: &[f64],
    scales: &[f64],
    tol: Option<f64>,
) -> SoResult<(f64, usize)> {
    let x_eq = Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)] / scales[j]);
    let qr = ColPivQrSolver::factor(x_eq.as_ref(), tol)?;
    let rank = qr.rank();
    if rank == 0 {
        let rss: f64 = y.iter().map(|&yi| yi * yi).sum();
        return Ok((rss, 0));
    }
    let beta_eq = col_to_vec(qr.solve_ls(col_ref_from_slice(y))?.as_ref());
    let fitted = mat_vec_mul(x_eq.as_ref(), &beta_eq)?;
    let rss: f64 = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();
    Ok((rss, rank))
}

// ============================================================================
// 3. Pooled OLS, Between OLS, and First-Difference Panel Models
// ============================================================================

/// Shared configuration for [`PooledOlsModel`], [`BetweenModel`], and [`FirstDifferenceModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelLinearConfig {
    /// Covariance estimator specification (default `Homoskedastic`).
    pub vcov: PanelVcovSpec,
    /// Require strictly consecutive time periods (`t_curr == t_prev + 1`) in [`FirstDifferenceModel`] (default `false`).
    pub require_consecutive: bool,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional explicit predictor column names.
    pub col_names: Option<Vec<String>>,
}

impl Default for PanelLinearConfig {
    fn default() -> Self {
        Self {
            vcov: PanelVcovSpec::Homoskedastic,
            require_consecutive: false,
            alpha: 0.05,
            col_names: None,
        }
    }
}

/// Fitted linear panel model returned by [`PooledOlsModel`], [`BetweenModel`], and [`FirstDifferenceModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PanelLinearFit {
    /// Estimator label (`"Pooled OLS"`, `"Between OLS"`, or `"First Difference"`).
    pub estimator_name: String,
    /// Estimated coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Parameter covariance matrix.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Covariance estimator tag.
    pub vcov_kind: VcovKind,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Regression residuals on the transformed estimation sample.
    pub residuals: Vec<f64>,
    /// Residual sum of squares.
    pub rss: f64,
    /// Residual standard error $\hat{\sigma}$.
    pub sigma: f64,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Estimation sample size.
    pub n_obs: usize,
    /// Numerical rank of the design matrix.
    pub rank: usize,
    /// Residual degrees of freedom.
    pub df_resid: f64,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl PanelLinearFit {
    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("R-squared".to_owned(), format!("{:.4}", self.r_squared)),
            (
                "Adj. R-squared".to_owned(),
                format!("{:.4}", self.adj_r_squared),
            ),
            ("Residual SE".to_owned(), format!("{:.4}", self.sigma)),
            ("Covariance".to_owned(), format!("{}", self.vcov_kind)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.t_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            &format!("{} Results", self.estimator_name),
            metadata,
            &coefs,
            vec![format!("df_resid = {:.1}", self.df_resid)],
        )
    }
}

fn fit_panel_linear_core(
    estimator_name: &str,
    y: &[f64],
    x: MatRef<'_, f64>,
    vcov_spec: &PanelVcovSpec,
    alpha: f64,
    col_names: Vec<String>,
) -> SoResult<PanelLinearFit> {
    let n = x.nrows();
    let p = x.ncols();
    let qr = equilibrated_qr_full_rank(x, estimator_name)?;
    let rank = qr.rank();
    let df_resid = (n as f64) - (rank as f64);
    if df_resid <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: format!("{estimator_name} residual degrees of freedom"),
            required: rank + 1,
            actual: n,
        });
    }

    let coefficients =
        so_linalg::col_to_vec(qr.solve_ls(so_linalg::col_ref_from_slice(y))?.as_ref());
    let bread = qr.xtx_pinv()?;
    let hat_diag = qr.hat_diag()?;
    let fitted = mat_vec_mul(x, &coefficients)?;
    let residuals: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let rss: f64 = residuals.iter().map(|&e| e * e).sum();
    let sigma2 = rss / df_resid;
    let sigma = sigma2.max(0.0).sqrt();

    let scores = Mat::from_fn(n, p, |i, j| x[(i, j)] * residuals[i]);
    let (vcov, df_t_opt) = compute_panel_vcov(&SandwichInputs {
        bread: bread.as_ref(),
        scores: scores.as_ref(),
        spec: vcov_spec,
        df_resid,
        sigma2: Some(sigma2),
        hat_diag: Some(&hat_diag),
    })?;
    let df_t = df_t_opt.unwrap_or(df_resid);
    let std_errors = std_errors_from_vcov(vcov.as_ref());
    let (t_values, p_values, conf_int) = t_inference(&coefficients, &std_errors, df_t, alpha)?;

    let has_int = has_constant_column(x);
    let tss: f64 = if has_int {
        let y_mean = y.iter().sum::<f64>() / (n as f64);
        y.iter().map(|&yi| (yi - y_mean).powi(2)).sum()
    } else {
        y.iter().map(|&yi| yi * yi).sum()
    };
    let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };
    let df_tot = if has_int { (n - 1) as f64 } else { n as f64 };
    let adj_r_squared = if tss > 0.0 && df_tot > 0.0 {
        1.0 - (rss / df_resid) / (tss / df_tot)
    } else {
        r_squared
    };

    Ok(PanelLinearFit {
        estimator_name: estimator_name.to_owned(),
        coefficients,
        vcov,
        vcov_kind: vcov_spec.to_vcov_kind(),
        std_errors,
        t_values,
        p_values,
        conf_int,
        residuals,
        rss,
        sigma,
        r_squared,
        adj_r_squared,
        n_obs: n,
        rank,
        df_resid,
        col_names,
    })
}

/// Pooled OLS panel estimator with panel-robust covariance options.
#[derive(Debug, Clone, Copy, Default)]
pub struct PooledOlsModel;

impl PooledOlsModel {
    /// Fit a Pooled OLS panel regression.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or insufficient degrees of freedom.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        config: &PanelLinearConfig,
    ) -> SoResult<PanelLinearFit> {
        validate_alpha(config.alpha)?;
        let (_, p) = validate_xy("PooledOlsModel::fit", x, y)?;
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;
        fit_panel_linear_core("Pooled OLS", y, x, &config.vcov, config.alpha, col_names)
    }
}

/// Between-effects panel estimator regressing entity means $\bar{y}_i$ on $\bar{x}_i$.
#[derive(Debug, Clone, Copy, Default)]
pub struct BetweenModel;

impl BetweenModel {
    /// Fit a Between-effects panel regression across entity means.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or too few entities.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        entity_ids: &[usize],
        config: &PanelLinearConfig,
    ) -> SoResult<PanelLinearFit> {
        validate_alpha(config.alpha)?;
        let (n, p) = validate_xy("BetweenModel::fit", x, y)?;
        if entity_ids.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "BetweenModel entity_ids".to_owned(),
                expected: n,
                actual: entity_ids.len(),
            });
        }
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;

        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &eid) in entity_ids.iter().enumerate() {
            groups.entry(eid).or_default().push(i);
        }
        let n_entities = groups.len();
        if n_entities <= p {
            return Err(SoError::InsufficientObservations {
                context: "BetweenModel entities".to_owned(),
                required: p + 1,
                actual: n_entities,
            });
        }

        let mut y_b = Vec::with_capacity(n_entities);
        let mut x_b = Mat::<f64>::zeros(n_entities, p);
        for (row_idx, rows) in groups.values().enumerate() {
            let ti = rows.len() as f64;
            y_b.push(rows.iter().map(|&r| y[r]).sum::<f64>() / ti);
            for j in 0..p {
                let s: f64 = rows.iter().map(|&r| x[(r, j)]).sum();
                x_b[(row_idx, j)] = s / ti;
            }
        }

        fit_panel_linear_core(
            "Between OLS",
            &y_b,
            x_b.as_ref(),
            &config.vcov,
            config.alpha,
            col_names,
        )
    }
}

/// First-Difference panel estimator regressing $\Delta y_{it}$ on $\Delta x_{it}$.
#[derive(Debug, Clone, Copy, Default)]
pub struct FirstDifferenceModel;

impl FirstDifferenceModel {
    /// Fit a First-Difference panel regression $\Delta y_{it} = \Delta x_{it}^\top \beta + \Delta u_{it}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, duplicate `(entity, time)` keys, or too few differenced rows.
    pub fn fit(
        y: &[f64],
        x: MatRef<'_, f64>,
        entity_ids: &[usize],
        time_ids: &[usize],
        config: &PanelLinearConfig,
    ) -> SoResult<PanelLinearFit> {
        validate_alpha(config.alpha)?;
        let (n, p) = validate_xy("FirstDifferenceModel::fit", x, y)?;
        if entity_ids.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "FirstDifferenceModel entity_ids".to_owned(),
                expected: n,
                actual: entity_ids.len(),
            });
        }
        if time_ids.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "FirstDifferenceModel time_ids".to_owned(),
                expected: n,
                actual: time_ids.len(),
            });
        }
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;

        let mut groups: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (i, (&eid, &tid)) in entity_ids.iter().zip(time_ids.iter()).enumerate() {
            groups.entry(eid).or_default().push((tid, i));
        }

        let mut dy_vec = Vec::new();
        let mut dx_rows: Vec<Vec<f64>> = Vec::new();
        let mut kept_curr_rows = Vec::new();

        for (eid, mut obs) in groups {
            obs.sort_by_key(|&(t, _)| t);
            for w in obs.windows(2) {
                let (t_prev, r_prev) = w[0];
                let (t_curr, r_curr) = w[1];
                if t_curr == t_prev {
                    return Err(SoError::InvalidInput(format!(
                        "FirstDifferenceModel: duplicate (entity={eid}, time={t_curr}) observation"
                    )));
                }
                if config.require_consecutive && t_curr != t_prev + 1 {
                    continue;
                }
                dy_vec.push(y[r_curr] - y[r_prev]);
                let mut row = Vec::with_capacity(p);
                for j in 0..p {
                    row.push(x[(r_curr, j)] - x[(r_prev, j)]);
                }
                dx_rows.push(row);
                kept_curr_rows.push(r_curr);
            }
        }

        let n_diff = dy_vec.len();
        if n_diff == 0 {
            return Err(SoError::InsufficientObservations {
                context: "FirstDifferenceModel differenced observations".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let dx = Mat::from_fn(n_diff, p, |i, j| dx_rows[i][j]);
        let vcov_sub = config.vcov.subset(&kept_curr_rows, n)?;

        fit_panel_linear_core(
            "First Difference",
            &dy_vec,
            dx.as_ref(),
            &vcov_sub,
            config.alpha,
            col_names,
        )
    }
}

// ============================================================================
// 4. Panel Specification Diagnostics (Hausman FE vs RE & Pesaran CD)
// ============================================================================

/// Exact Hausman (1978) specification test comparing Fixed Effects (`fe_beta`, `fe_vcov`)
/// against Random Effects (`re_beta`, `re_vcov`):
///
/// $$H = (\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}})^\top
///       (V_{\text{FE}} - V_{\text{RE}})^+
///       (\hat{\beta}_{\text{FE}} - \hat{\beta}_{\text{RE}}) \sim \chi^2_r.$$
///
/// Uses symmetric positive-eigenvalue Moore–Penrose pseudoinversion on $V_{\text{FE}} - V_{\text{RE}}$
/// so rank-deficient or slightly indefinite finite-sample covariance differences remain numerically
/// well-behaved while coinciding identically with Cholesky inversion whenever $V_{\text{FE}} - V_{\text{RE}} \succ 0$.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite inputs, or if $V_{\text{FE}} - V_{\text{RE}}$
/// has no positive eigenvalues.
pub fn hausman_test(
    fe_beta: &[f64],
    fe_vcov: MatRef<'_, f64>,
    re_beta: &[f64],
    re_vcov: MatRef<'_, f64>,
) -> SoResult<HypothesisTest> {
    let k = fe_beta.len();
    if k == 0 {
        return Err(SoError::InvalidInput(
            "hausman_test requires at least one shared coefficient".to_owned(),
        ));
    }
    if re_beta.len() != k {
        return Err(SoError::DimensionMismatch {
            context: "hausman_test re_beta".to_owned(),
            expected: k,
            actual: re_beta.len(),
        });
    }
    if fe_vcov.nrows() != k || fe_vcov.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "hausman_test fe_vcov".to_owned(),
            expected: k,
            actual: fe_vcov.nrows(),
        });
    }
    if re_vcov.nrows() != k || re_vcov.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "hausman_test re_vcov".to_owned(),
            expected: k,
            actual: re_vcov.nrows(),
        });
    }
    validate_finite_slice("fe_beta", fe_beta)?;
    validate_finite_slice("re_beta", re_beta)?;
    validate_finite_mat("fe_vcov", fe_vcov)?;
    validate_finite_mat("re_vcov", re_vcov)?;

    let diff: Vec<f64> = fe_beta
        .iter()
        .zip(re_beta.iter())
        .map(|(&f, &r)| f - r)
        .collect();
    if diff.iter().any(|value| !value.is_finite()) {
        return Err(SoError::NumericalInstability(
            "hausman_test: coefficient difference overflow".to_owned(),
        ));
    }
    let mut v_diff = mat_sub(fe_vcov, re_vcov)?;
    symmetrize(&mut v_diff)?;

    // Diagonal equilibration preserves the inverse quadratic form in the
    // full-rank SPD case, but changes the positive eigenspace otherwise.
    let (pinv, equilibrated_rank) = psd_pinv_with_rank(v_diff.as_ref(), 1e-10)?;
    let (stat, rank) = if equilibrated_rank == k {
        (quad_form(&diff, pinv.as_ref())?, k)
    } else {
        let eig = so_linalg::SymEigSolver::factor(v_diff.as_ref())?;
        let projected = so_linalg::mat_vec_mul(eig.eigenvectors().transpose(), &diff)?;
        let cutoff = 1e-10 * eig.eigenvalues()[k - 1].max(0.0);
        let mut rank = 0;
        let mut stat = 0.0;
        for (&lambda, coordinate) in eig.eigenvalues().iter().zip(projected) {
            if lambda > cutoff {
                rank += 1;
                stat += (coordinate / lambda.sqrt()).powi(2);
            }
        }
        (stat, rank)
    };
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "hausman_test: covariance difference (V_FE - V_RE) has no positive eigenvalues"
                .to_owned(),
        ));
    }

    if !stat.is_finite() || stat < 0.0 {
        return Err(SoError::NumericalInstability(
            "hausman_test: invalid quadratic form".to_owned(),
        ));
    }
    let df = rank as f64;
    let p_value = chi2_sf(stat, df)?;

    Ok(HypothesisTest {
        test_name: "Hausman specification test (FE vs RE)".to_owned(),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Pesaran (2004, 2015) Cross-Sectional Dependence (CD) test for balanced or unbalanced panels:
///
/// $$\text{CD} = \sqrt{\frac{1}{P}} \sum_{1 \le i < j \le N} \sqrt{T_{ij}} \, \hat{\rho}_{ij}
///   \xrightarrow{d} \mathcal{N}(0, 1)$$
///
/// where $P$ is the number of entity pairs sharing at least 2 common time periods ($P = N(N-1)/2$
/// for balanced panels) and $\hat{\rho}_{ij}$ is the pairwise residual correlation over overlapping periods.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite residuals, duplicate `(entity, time)` keys,
/// or no entity pairs with $\ge 2$ overlapping periods.
pub fn pesaran_cd_test(
    residuals: &[f64],
    entity_ids: &[usize],
    time_ids: &[usize],
) -> SoResult<HypothesisTest> {
    let n = residuals.len();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "pesaran_cd_test".to_owned(),
            required: 4,
            actual: 0,
        });
    }
    if entity_ids.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "pesaran_cd_test entity_ids".to_owned(),
            expected: n,
            actual: entity_ids.len(),
        });
    }
    if time_ids.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "pesaran_cd_test time_ids".to_owned(),
            expected: n,
            actual: time_ids.len(),
        });
    }
    validate_finite_slice("residuals", residuals)?;

    let mut entity_map: BTreeMap<usize, BTreeMap<usize, f64>> = BTreeMap::new();
    for ((&eid, &tid), &res) in entity_ids.iter().zip(time_ids.iter()).zip(residuals.iter()) {
        let entry = entity_map.entry(eid).or_default();
        if entry.insert(tid, res).is_some() {
            return Err(SoError::InvalidInput(format!(
                "pesaran_cd_test: duplicate (entity={eid}, time={tid}) observation"
            )));
        }
    }

    let entities: Vec<Vec<(usize, f64)>> = entity_map
        .into_values()
        .map(|m| m.into_iter().collect())
        .collect();
    let n_entities = entities.len();
    if n_entities < 2 {
        return Err(SoError::InsufficientObservations {
            context: "pesaran_cd_test entities".to_owned(),
            required: 2,
            actual: n_entities,
        });
    }

    let mut weighted_rho_sum = 0.0_f64;
    let mut n_valid_pairs = 0usize;
    let mut sum_rho = 0.0_f64;

    for i in 0..n_entities {
        let ei = &entities[i];
        for ej in entities.iter().skip(i + 1) {
            // Merge-join sorted time vectors in O(T_i + T_j).
            let mut a = 0usize;
            let mut b = 0usize;
            let mut vals_i = Vec::new();
            let mut vals_j = Vec::new();
            while a < ei.len() && b < ej.len() {
                match ei[a].0.cmp(&ej[b].0) {
                    std::cmp::Ordering::Equal => {
                        vals_i.push(ei[a].1);
                        vals_j.push(ej[b].1);
                        a += 1;
                        b += 1;
                    }
                    std::cmp::Ordering::Less => a += 1,
                    std::cmp::Ordering::Greater => b += 1,
                }
            }
            let t_ij = vals_i.len();
            if t_ij < 2 {
                continue;
            }
            let mean_i = vals_i.iter().sum::<f64>() / (t_ij as f64);
            let mean_j = vals_j.iter().sum::<f64>() / (t_ij as f64);
            let mut cov = 0.0_f64;
            let mut var_i = 0.0_f64;
            let mut var_j = 0.0_f64;
            for (&vi, &vj) in vals_i.iter().zip(vals_j.iter()) {
                let di = vi - mean_i;
                let dj = vj - mean_j;
                cov += di * dj;
                var_i += di * di;
                var_j += dj * dj;
            }
            let denom = (var_i * var_j).sqrt();
            if denom > 1e-24 {
                let rho_ij = (cov / denom).clamp(-1.0, 1.0);
                weighted_rho_sum += (t_ij as f64).sqrt() * rho_ij;
                sum_rho += rho_ij;
                n_valid_pairs += 1;
            }
        }
    }

    if n_valid_pairs == 0 {
        return Err(SoError::InsufficientObservations {
            context: "pesaran_cd_test overlapping entity pairs".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let cd_stat = weighted_rho_sum / (n_valid_pairs as f64).sqrt();
    let p_value = normal_two_sided_p(cd_stat);
    let avg_rho = sum_rho / (n_valid_pairs as f64);

    Ok(HypothesisTest {
        test_name: "Pesaran CD cross-sectional dependence test".to_owned(),
        statistic: cd_stat,
        p_value,
        df: None,
        alternative: Alternative::TwoSided,
        estimate: Some(avg_rho),
        null_value: Some(0.0),
        conf_int: None,
    })
}

// ============================================================================
// 5. Dynamic Panel GMM (Arellano–Bond Difference & Blundell–Bond System GMM)
// ============================================================================

/// Dynamic panel GMM estimator variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DynamicPanelMethod {
    /// Arellano–Bond (1991) First-Difference GMM using lagged level instruments $y_{i,t-s}$ ($s \ge 2$).
    #[default]
    Difference,
    /// Blundell–Bond (1998) System GMM combining difference and level equations.
    System,
}

/// Configuration for [`DynamicPanelGmm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicPanelConfig {
    /// Estimator variant (`Difference` = Arellano–Bond, `System` = Blundell–Bond).
    pub method: DynamicPanelMethod,
    /// Number of autoregressive lags of $y$ included as regressors (default `1`).
    pub lags_y: usize,
    /// Run efficient two-step GMM (default `true`; `false` returns one-step robust GMM).
    pub two_step: bool,
    /// Apply Windmeijer (2005) finite-sample covariance correction to two-step GMM (default `true`).
    pub windmeijer: bool,
    /// Collapse the GMM lag-instrument matrix across time (Roodman 2009; default `false`).
    pub collapse: bool,
    /// Optional cap on the number of GMM lag depths used as instruments (`None` uses all valid lags).
    pub max_iv_lags: Option<usize>,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional exogenous regressor names (lag names `L1.y`, ... are prepended automatically).
    pub exog_names: Option<Vec<String>>,
}

impl Default for DynamicPanelConfig {
    fn default() -> Self {
        Self {
            method: DynamicPanelMethod::Difference,
            lags_y: 1,
            two_step: true,
            windmeijer: true,
            collapse: false,
            max_iv_lags: None,
            alpha: 0.05,
            exog_names: None,
        }
    }
}

/// Fitted Dynamic Panel GMM result returned by [`DynamicPanelGmm::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicPanelGmmFit {
    /// Estimated parameters (`[L1.y, ..., Lp.y, exog..., (Intercept in System)]`).
    pub coefficients: Vec<f64>,
    /// One-step GMM parameter estimates (retained for diagnostics).
    pub step1_coefficients: Vec<f64>,
    /// Active covariance matrix (Windmeijer-corrected 2-step, naive 2-step, or 1-step robust).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Naive asymptotic 2-step covariance $B_2$ (when `two_step == true`), else equal to `vcov`.
    #[serde(with = "serde_mat")]
    pub vcov_naive: Mat<f64>,
    /// Parameter standard errors.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Hansen $J$ test of overidentifying restrictions (`None` if just-identified).
    pub hansen_j: Option<HypothesisTest>,
    /// Arellano–Bond AR(1) test on first-differenced residuals (`None` if $T$ too short).
    pub ar1_test: Option<HypothesisTest>,
    /// Arellano–Bond AR(2) test on first-differenced residuals (`None` if $T$ too short).
    pub ar2_test: Option<HypothesisTest>,
    /// Number of panel entities contributing at least one equation.
    pub n_entities: usize,
    /// Total number of differenced equation rows across all entities.
    pub n_diff_obs: usize,
    /// Total number of stacked GMM equation rows (`n_diff_obs` for Difference, diff+level for System).
    pub n_total_obs: usize,
    /// Total number of instrument columns $L$.
    pub n_instruments: usize,
    /// Dynamic panel method used (`Difference` or `System`).
    pub method: DynamicPanelMethod,
    /// Whether two-step estimation was executed.
    pub two_step: bool,
    /// Whether Windmeijer (2005) covariance correction was applied.
    pub windmeijer_applied: bool,
    /// Parameter names.
    pub col_names: Vec<String>,
}

impl DynamicPanelGmmFit {
    /// Format estimation results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut metadata = vec![
            ("Method".to_owned(), format!("{:?} GMM", self.method)),
            (
                "Steps".to_owned(),
                if self.two_step {
                    if self.windmeijer_applied {
                        "2-step (Windmeijer)".to_owned()
                    } else {
                        "2-step".to_owned()
                    }
                } else {
                    "1-step (robust)".to_owned()
                },
            ),
            ("Entities".to_owned(), format!("{}", self.n_entities)),
            ("Diff. obs".to_owned(), format!("{}", self.n_diff_obs)),
            ("Instruments".to_owned(), format!("{}", self.n_instruments)),
        ];
        if let Some(ref j) = self.hansen_j {
            metadata.push((
                "Hansen J".to_owned(),
                format!("{:.4} (p={:.4})", j.statistic, j.p_value),
            ));
        }
        if let Some(ref ar1) = self.ar1_test {
            metadata.push((
                "AB AR(1)".to_owned(),
                format!("z={:.3} (p={:.4})", ar1.statistic, ar1.p_value),
            ));
        }
        if let Some(ref ar2) = self.ar2_test {
            metadata.push((
                "AB AR(2)".to_owned(),
                format!("z={:.3} (p={:.4})", ar2.statistic, ar2.p_value),
            ));
        }
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table("Dynamic Panel GMM Results", metadata, &coefs, Vec::new())
    }
}

struct EntityGmmBlock {
    y: Vec<f64>,
    w: Mat<f64>,
    z: Mat<f64>,
    h: Mat<f64>,
    diff_times: Vec<usize>,
    n_diff: usize,
}

/// Arellano–Bond Difference GMM & Blundell–Bond System GMM dynamic panel estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicPanelGmm;

impl DynamicPanelGmm {
    /// Fit a Dynamic Panel GMM model on panel observations `(y, x_exog, entity_ids, time_ids)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, insufficient periods for lag instruments,
    /// underidentification ($L < k$), or singular moment matrices.
    pub fn fit(
        y: &[f64],
        x_exog: Option<MatRef<'_, f64>>,
        entity_ids: &[usize],
        time_ids: &[usize],
        config: &DynamicPanelConfig,
    ) -> SoResult<DynamicPanelGmmFit> {
        validate_alpha(config.alpha)?;
        if config.lags_y == 0 {
            return Err(SoError::InvalidInput(
                "DynamicPanelConfig::lags_y must be at least 1".to_owned(),
            ));
        }
        if let Some(max_l) = config.max_iv_lags
            && max_l == 0
        {
            return Err(SoError::InvalidInput(
                "DynamicPanelConfig::max_iv_lags must be at least 1 when specified".to_owned(),
            ));
        }

        let n = y.len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "DynamicPanelGmm::fit".to_owned(),
                required: 4,
                actual: 0,
            });
        }
        validate_finite_slice("y", y)?;
        if entity_ids.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "DynamicPanelGmm entity_ids".to_owned(),
                expected: n,
                actual: entity_ids.len(),
            });
        }
        if time_ids.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "DynamicPanelGmm time_ids".to_owned(),
                expected: n,
                actual: time_ids.len(),
            });
        }
        let k_exog = if let Some(x) = x_exog {
            if x.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "DynamicPanelGmm x_exog rows".to_owned(),
                    expected: n,
                    actual: x.nrows(),
                });
            }
            validate_finite_mat("x_exog", x)?;
            x.ncols()
        } else {
            0usize
        };

        let is_system = config.method == DynamicPanelMethod::System;
        let lags_y = config.lags_y;
        let k_params = lags_y + k_exog + usize::from(is_system);

        let mut col_names = Vec::with_capacity(k_params);
        for l in 1..=lags_y {
            col_names.push(format!("L{l}.y"));
        }
        if k_exog > 0 {
            let exog_n = resolve_col_names(k_exog, config.exog_names.as_deref())?;
            col_names.extend(exog_n);
        }
        if is_system {
            col_names.push("(Intercept)".to_owned());
        }

        // Map unique sorted time IDs to 0..T.
        let unique_times: Vec<usize> = time_ids
            .iter()
            .copied()
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();
        let t_total = unique_times.len();
        if t_total < lags_y + 2 {
            return Err(SoError::InsufficientObservations {
                context: "DynamicPanelGmm time periods".to_owned(),
                required: lags_y + 2,
                actual: t_total,
            });
        }
        let time_to_idx: BTreeMap<usize, usize> = unique_times
            .iter()
            .enumerate()
            .map(|(idx, &t)| (t, idx))
            .collect();

        // Group observations by entity.
        let mut by_entity: BTreeMap<usize, Vec<Option<usize>>> = BTreeMap::new();
        for (i, (&eid, &tid)) in entity_ids.iter().zip(time_ids.iter()).enumerate() {
            let t_idx = time_to_idx[&tid];
            let slots = by_entity.entry(eid).or_insert_with(|| vec![None; t_total]);
            if slots[t_idx].is_some() {
                return Err(SoError::InvalidInput(format!(
                    "DynamicPanelGmm: duplicate (entity={eid}, time={tid}) observation"
                )));
            }
            slots[t_idx] = Some(i);
        }

        // Determine instrument column layout deterministically across all entities.
        let max_depth = config.max_iv_lags.unwrap_or(t_total);
        // Difference GMM y-lag instrument offsets per period t in (lags_y + 1)..t_total.
        let mut diff_iv_col_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut n_diff_gmm_cols = 0usize;
        if config.collapse {
            let max_s = (t_total - 1).min(max_depth + 1);
            for s in 2..=max_s {
                diff_iv_col_map.insert((0, s), n_diff_gmm_cols);
                n_diff_gmm_cols += 1;
            }
        } else {
            for t in (lags_y + 1)..t_total {
                let s_max = t.min(max_depth + 1);
                for s in 2..=s_max {
                    diff_iv_col_map.insert((t, s), n_diff_gmm_cols);
                    n_diff_gmm_cols += 1;
                }
            }
        }

        // Level GMM instrument columns for System GMM: Delta y_{i, t-1}.
        let mut level_iv_col_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut n_level_gmm_cols = 0usize;
        if is_system {
            if config.collapse {
                level_iv_col_map.insert(0, n_diff_gmm_cols);
                n_level_gmm_cols = 1;
            } else {
                for t in (lags_y + 1)..t_total {
                    level_iv_col_map.insert(t, n_diff_gmm_cols + n_level_gmm_cols);
                    n_level_gmm_cols += 1;
                }
            }
        }

        let exog_iv_start = n_diff_gmm_cols + n_level_gmm_cols;
        let intercept_iv_col = exog_iv_start + k_exog;
        let n_instruments = exog_iv_start + k_exog + usize::from(is_system);

        if n_instruments < k_params {
            return Err(SoError::InvalidInput(format!(
                "DynamicPanelGmm is underidentified: {n_instruments} instrument(s) for {k_params} parameter(s)"
            )));
        }

        // Assemble entity GMM blocks.
        let mut blocks: Vec<EntityGmmBlock> = Vec::new();
        let mut n_diff_obs = 0usize;
        let mut n_total_obs = 0usize;

        for slots in by_entity.values() {
            let mut diff_t_list = Vec::new();
            for t in (lags_y + 1)..t_total {
                let all_present = (0..=(lags_y + 1)).all(|back| slots[t - back].is_some());
                if all_present {
                    diff_t_list.push(t);
                }
            }
            let nd = diff_t_list.len();
            if nd == 0 {
                continue;
            }
            let level_t_list: Vec<usize> = if is_system {
                diff_t_list.clone()
            } else {
                Vec::new()
            };
            let nl = level_t_list.len();
            let m_i = nd + nl;

            let mut y_i = vec![0.0_f64; m_i];
            let mut w_i = Mat::<f64>::zeros(m_i, k_params);
            let mut z_i = Mat::<f64>::zeros(m_i, n_instruments);

            // Populate difference equations.
            for (r, &t) in diff_t_list.iter().enumerate() {
                let (Some(idx_t), Some(idx_tm1)) = (slots[t], slots[t - 1]) else {
                    continue;
                };
                y_i[r] = y[idx_t] - y[idx_tm1];
                for lag in 1..=lags_y {
                    if let (Some(a), Some(b)) = (slots[t - lag], slots[t - lag - 1]) {
                        w_i[(r, lag - 1)] = y[a] - y[b];
                    }
                }
                if let Some(x) = x_exog {
                    for j in 0..k_exog {
                        let dx = x[(idx_t, j)] - x[(idx_tm1, j)];
                        w_i[(r, lags_y + j)] = dx;
                        z_i[(r, exog_iv_start + j)] = dx;
                    }
                }
                let s_max = t.min(max_depth + 1);
                for s in 2..=s_max {
                    if let Some(idx_lag) = slots[t - s] {
                        let key = if config.collapse { (0, s) } else { (t, s) };
                        if let Some(&col_idx) = diff_iv_col_map.get(&key) {
                            z_i[(r, col_idx)] = y[idx_lag];
                        }
                    }
                }
            }

            // Populate level equations (System GMM).
            for (r_off, &t) in level_t_list.iter().enumerate() {
                let r = nd + r_off;
                let Some(idx_t) = slots[t] else {
                    continue;
                };
                y_i[r] = y[idx_t];
                for lag in 1..=lags_y {
                    if let Some(a) = slots[t - lag] {
                        w_i[(r, lag - 1)] = y[a];
                    }
                }
                if let Some(x) = x_exog {
                    for j in 0..k_exog {
                        let xv = x[(idx_t, j)];
                        w_i[(r, lags_y + j)] = xv;
                        z_i[(r, exog_iv_start + j)] = xv;
                    }
                }
                w_i[(r, lags_y + k_exog)] = 1.0;
                z_i[(r, intercept_iv_col)] = 1.0;

                if let (Some(a), Some(b)) = (slots[t - 1], slots[t - 2]) {
                    let key = if config.collapse { 0 } else { t };
                    if let Some(&col_idx) = level_iv_col_map.get(&key) {
                        z_i[(r, col_idx)] = y[a] - y[b];
                    }
                }
            }

            // Construct H_i weighting block (MA(1) tridiagonal for diff, I for level).
            let mut h_i = Mat::<f64>::zeros(m_i, m_i);
            for r in 0..nd {
                h_i[(r, r)] = 2.0;
                if r + 1 < nd && diff_t_list[r + 1] == diff_t_list[r] + 1 {
                    h_i[(r, r + 1)] = -1.0;
                    h_i[(r + 1, r)] = -1.0;
                }
            }
            for r in nd..m_i {
                h_i[(r, r)] = 1.0;
            }

            n_diff_obs += nd;
            n_total_obs += m_i;
            blocks.push(EntityGmmBlock {
                y: y_i,
                w: w_i,
                z: z_i,
                h: h_i,
                diff_times: diff_t_list,
                n_diff: nd,
            });
        }

        let n_entities = blocks.len();
        if n_entities < 2 {
            return Err(SoError::InsufficientObservations {
                context: "DynamicPanelGmm active entities".to_owned(),
                required: 2,
                actual: n_entities,
            });
        }

        // Aggregate sufficient cross-products: Z'W (L x k), Z'y (L), and A1 = sum Z_i' H_i Z_i (L x L).
        let mut ztw = Mat::<f64>::zeros(n_instruments, k_params);
        let mut zty = vec![0.0_f64; n_instruments];
        let mut a1 = Mat::<f64>::zeros(n_instruments, n_instruments);
        let mut prod_ws = ProductWorkspace::default();

        for blk in &blocks {
            let zt = blk.z.as_ref().transpose();
            prod_ws.mul_into(1.0, ztw.as_mut(), 1.0, zt, blk.w.as_ref())?;
            mat_vec_update(1.0, &mut zty, 1.0, zt, &blk.y)?;
            let hz_i = mat_mul(blk.h.as_ref(), blk.z.as_ref())?;
            prod_ws.mul_into(1.0, a1.as_mut(), 1.0, zt, hz_i.as_ref())?;
        }
        symmetrize(&mut a1)?;

        let (w1, _) = psd_pinv_with_rank(a1.as_ref(), 1e-10)?;
        let (theta1, b1) = solve_gmm_step(ztw.as_ref(), &zty, w1.as_ref())?;

        // 1-step residuals and cluster-robust moment meat S1 = sum g_{1,i} g_{1,i}'.
        let e1_list = compute_entity_residuals(&blocks, &theta1)?;
        let s1 = compute_moment_meat(&blocks, &e1_list, n_instruments)?;
        let vcov_step1 = gmm_sandwich(b1.as_ref(), ztw.as_ref(), w1.as_ref(), s1.as_ref())?;

        let (
            coefficients,
            vcov,
            vcov_naive,
            active_b,
            active_w,
            active_e,
            windmeijer_applied,
            w_rank,
        ) = if config.two_step {
            let (w2, w2_rank) = psd_pinv_with_rank(s1.as_ref(), 1e-10)?;
            let (theta2, b2) = solve_gmm_step(ztw.as_ref(), &zty, w2.as_ref())?;
            let e2_list = compute_entity_residuals(&blocks, &theta2)?;
            let vcov_final = if config.windmeijer {
                windmeijer_vcov(
                    &blocks,
                    &e1_list,
                    &e2_list,
                    ztw.as_ref(),
                    w2.as_ref(),
                    b2.as_ref(),
                    vcov_step1.as_ref(),
                )?
            } else {
                b2.clone()
            };
            (
                theta2,
                vcov_final,
                b2.clone(),
                b2,
                w2,
                e2_list,
                config.windmeijer,
                w2_rank,
            )
        } else {
            let (_, s1_rank) = psd_pinv_with_rank(s1.as_ref(), 1e-10)?;
            (
                theta1.clone(),
                vcov_step1.clone(),
                vcov_step1,
                b1,
                w1,
                e1_list,
                false,
                s1_rank,
            )
        };

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let (z_values, p_values, conf_int) =
            normal_inference(&coefficients, &std_errors, config.alpha)?;

        // Hansen J overidentification test: g' W_opt g ~ chi2(rank(W_opt) - k_params).
        let hansen_j = if w_rank > k_params {
            let mut g_sum = vec![0.0_f64; n_instruments];
            for (blk, e_i) in blocks.iter().zip(active_e.iter()) {
                mat_vec_update(1.0, &mut g_sum, 1.0, blk.z.as_ref().transpose(), e_i)?;
            }
            let w_opt = if config.two_step {
                active_w.clone()
            } else {
                let (s_inv, _) = psd_pinv_with_rank(s1.as_ref(), 1e-10)?;
                s_inv
            };
            let j_stat = quad_form(&g_sum, w_opt.as_ref())?.max(0.0);
            let df_j = (w_rank - k_params) as f64;
            let p_j = chi2_sf(j_stat, df_j)?;
            Some(HypothesisTest {
                test_name: "Hansen J test of overidentifying restrictions".to_owned(),
                statistic: j_stat,
                p_value: p_j,
                df: Some(df_j),
                alternative: Alternative::Greater,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            })
        } else {
            None
        };

        // Arellano-Bond AR(1) and AR(2) autocorrelation tests on differenced residuals.
        let ar1_test = arellano_bond_ar_test(
            &blocks,
            &active_e,
            ztw.as_ref(),
            active_w.as_ref(),
            active_b.as_ref(),
            vcov.as_ref(),
            1,
        )?;
        let ar2_test = arellano_bond_ar_test(
            &blocks,
            &active_e,
            ztw.as_ref(),
            active_w.as_ref(),
            active_b.as_ref(),
            vcov.as_ref(),
            2,
        )?;

        Ok(DynamicPanelGmmFit {
            coefficients,
            step1_coefficients: theta1,
            vcov,
            vcov_naive,
            std_errors,
            z_values,
            p_values,
            conf_int,
            hansen_j,
            ar1_test,
            ar2_test,
            n_entities,
            n_diff_obs,
            n_total_obs,
            n_instruments,
            method: config.method,
            two_step: config.two_step,
            windmeijer_applied,
            col_names,
        })
    }
}

fn solve_gmm_step(
    ztw: MatRef<'_, f64>,
    zty: &[f64],
    w_mat: MatRef<'_, f64>,
) -> SoResult<(Vec<f64>, Mat<f64>)> {
    let wztw = mat_mul(w_mat, ztw)?;
    let mut denom = mat_mul(ztw.transpose(), wztw.as_ref())?;
    symmetrize(&mut denom)?;
    let bread = invert_symmetric(denom.as_ref())?;
    let wzty = mat_vec_mul(w_mat, zty)?;
    let rhs = mat_vec_mul(ztw.transpose(), &wzty)?;
    let theta = mat_vec_mul(bread.as_ref(), &rhs)?;
    Ok((theta, bread))
}

fn compute_entity_residuals(blocks: &[EntityGmmBlock], theta: &[f64]) -> SoResult<Vec<Vec<f64>>> {
    blocks
        .iter()
        .map(|blk| {
            let pred = mat_vec_mul(blk.w.as_ref(), theta)?;
            Ok(blk
                .y
                .iter()
                .zip(pred.iter())
                .map(|(&yi, &pi)| yi - pi)
                .collect())
        })
        .collect()
}

fn compute_moment_meat(
    blocks: &[EntityGmmBlock],
    resids: &[Vec<f64>],
    n_inst: usize,
) -> SoResult<Mat<f64>> {
    let mut g_mat = Mat::<f64>::zeros(blocks.len(), n_inst);
    let mut gi = vec![0.0_f64; n_inst];
    for (row, (blk, e_i)) in blocks.iter().zip(resids.iter()).enumerate() {
        mat_vec_mul_into(blk.z.as_ref().transpose(), e_i, &mut gi)?;
        for (col, &val) in gi.iter().enumerate() {
            g_mat[(row, col)] = val;
        }
    }
    safe_gram_xtx(g_mat.as_ref())
}

fn gmm_sandwich(
    bread: MatRef<'_, f64>,
    ztw: MatRef<'_, f64>,
    w_mat: MatRef<'_, f64>,
    s_mat: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    // B * (W'Z W S W Z'W) * B
    let q = mat_mul(ztw.transpose(), w_mat)?;
    let qs = mat_mul(q.as_ref(), s_mat)?;
    let meat = mat_mul_t(qs.as_ref(), q.as_ref())?;
    let bm = mat_mul(bread, meat.as_ref())?;
    let mut v = mat_mul_t(bm.as_ref(), bread)?;
    symmetrize(&mut v)?;
    Ok(v)
}

/// Exact Windmeijer (2005) finite-sample two-step GMM covariance correction.
fn windmeijer_vcov(
    blocks: &[EntityGmmBlock],
    e1_list: &[Vec<f64>],
    e2_list: &[Vec<f64>],
    ztw: MatRef<'_, f64>,
    w2: MatRef<'_, f64>,
    b2: MatRef<'_, f64>,
    v1: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    let l = ztw.nrows();
    let k = ztw.ncols();

    let mut g2_sum = vec![0.0_f64; l];
    for (blk, e2) in blocks.iter().zip(e2_list.iter()) {
        mat_vec_update(1.0, &mut g2_sum, 1.0, blk.z.as_ref().transpose(), e2)?;
    }
    let w2_g2 = mat_vec_mul(w2, &g2_sum)?;
    let pre = mat_mul(b2, mat_mul(ztw.transpose(), w2)?.as_ref())?; // k x l

    let z_e_list: Vec<Vec<f64>> = blocks
        .iter()
        .zip(e1_list.iter())
        .map(|(blk, e1)| mat_vec_mul(blk.z.as_ref().transpose(), e1))
        .collect::<SoResult<Vec<_>>>()?;

    let mut d_mat = Mat::<f64>::zeros(k, k);
    for j in 0..k {
        let mut ds_j = Mat::<f64>::zeros(l, l);
        for (blk, z_e) in blocks.iter().zip(z_e_list.iter()) {
            let m_i = blk.y.len();
            let w_col_j: Vec<f64> = (0..m_i).map(|r| blk.w[(r, j)]).collect();
            let z_w = mat_vec_mul(blk.z.as_ref().transpose(), &w_col_j)?;
            syr2_into(1.0, ds_j.as_mut(), -1.0, &z_w, z_e)?;
        }
        let ds_vec = mat_vec_mul(ds_j.as_ref(), &w2_g2)?;
        let d_col = mat_vec_mul(pre.as_ref(), &ds_vec)?;
        for r in 0..k {
            d_mat[(r, j)] = -d_col[r];
        }
    }

    // V_W = B2 + D B2 + B2 D' + D V1 D'
    let db2 = mat_mul(d_mat.as_ref(), b2)?;
    let dv1 = mat_mul(d_mat.as_ref(), v1)?;
    let mut vw = mat_mul_t(dv1.as_ref(), d_mat.as_ref())?;
    mat_axpy_in_place(1.0, b2, vw.as_mut())?;
    mat_axpy_in_place(1.0, db2.as_ref(), vw.as_mut())?;
    mat_axpy_in_place(1.0, db2.as_ref().transpose(), vw.as_mut())?;
    symmetrize(&mut vw)?;
    Ok(vw)
}

/// Exact Arellano–Bond (1991) m-th order residual autocorrelation test on differenced residuals.
fn arellano_bond_ar_test(
    blocks: &[EntityGmmBlock],
    resids: &[Vec<f64>],
    ztw: MatRef<'_, f64>,
    w_mat: MatRef<'_, f64>,
    bread: MatRef<'_, f64>,
    vcov: MatRef<'_, f64>,
    order: usize,
) -> SoResult<Option<HypothesisTest>> {
    let l = ztw.nrows();
    let k = ztw.ncols();

    // Scale residuals by an exact power of two of their RMS so quartic variance terms
    // never underflow/overflow at extreme outcome scales.
    let mut e_norm_acc = L2NormAccumulator::new();
    let mut cnt_e = 0usize;
    for (blk, e_i) in blocks.iter().zip(resids.iter()) {
        let slice = &e_i[..blk.n_diff.min(e_i.len())];
        e_norm_acc.add_slice(slice);
        cnt_e += slice.len();
    }
    let e_l2 = e_norm_acc.finish();
    if cnt_e == 0 || !e_l2.is_finite() || e_l2 <= 0.0 {
        return Ok(None);
    }
    let r_scale = exact_pow2_scale(e_l2 / (cnt_e as f64).sqrt());
    let inv_r = 1.0 / r_scale;

    let mut w_stat_norm = 0.0_f64;
    let mut d0_norm = 0.0_f64;
    let mut q_norm = vec![0.0_f64; k];
    let mut c_norm = vec![0.0_f64; l];
    let mut pair_count = 0usize;

    for (blk, e_i) in blocks.iter().zip(resids.iter()) {
        let nd = blk.n_diff;
        let mut e_lag = vec![0.0_f64; nd];
        let mut time_to_row: BTreeMap<usize, usize> = BTreeMap::new();
        for (r, &t) in blk.diff_times.iter().enumerate() {
            time_to_row.insert(t, r);
        }
        let mut has_pair = false;
        for (r, &t) in blk.diff_times.iter().enumerate() {
            if t >= order
                && let Some(&r_prev) = time_to_row.get(&(t - order))
            {
                e_lag[r] = e_i[r_prev] * inv_r;
                has_pair = true;
                pair_count += 1;
            }
        }
        if !has_pair {
            continue;
        }
        let e_norm: Vec<f64> = e_i.iter().map(|&v| v * inv_r).collect();
        let prod_i = dot(&e_lag, &e_norm[..nd])?;
        w_stat_norm += prod_i;
        d0_norm += prod_i * prod_i;

        let w_diff_t = blk
            .w
            .as_ref()
            .subrows(0, nd)
            .map_err(so_linalg::map_error)?
            .transpose();
        mat_vec_update(1.0, &mut q_norm, 1.0, w_diff_t, &e_lag)?;
        mat_vec_update(
            1.0,
            &mut c_norm,
            prod_i,
            blk.z.as_ref().transpose(),
            &e_norm,
        )?;
    }

    if pair_count < 2 {
        return Ok(None);
    }

    // d2_norm = -2 * q_norm' B (W'Z) W c_norm = d2 / r_scale^4,
    // d3_norm = q_norm' (V / r_scale^2) q_norm = d3 / r_scale^4.
    let wc = mat_vec_mul(w_mat, &c_norm)?;
    let ztw_wc = mat_vec_mul(ztw.transpose(), &wc)?;
    let b_ztw_wc = mat_vec_mul(bread, &ztw_wc)?;
    let d2_norm = -2.0 * dot(&q_norm, &b_ztw_wc)?;
    let vcov_norm = Mat::from_fn(k, k, |i, j| (vcov[(i, j)] * inv_r) * inv_r);
    let d3_norm = quad_form(&q_norm, vcov_norm.as_ref())?;
    let var_norm = d0_norm + d2_norm + d3_norm;
    let var_tol = 64.0 * f64::EPSILON * d0_norm;
    let denom_norm = if var_norm > var_tol && var_norm.is_finite() {
        var_norm.sqrt()
    } else if d0_norm > 0.0 && d0_norm.is_finite() {
        d0_norm.sqrt()
    } else {
        return Ok(None);
    };
    let z = w_stat_norm / denom_norm;
    let p_value = normal_two_sided_p(z);
    let w_stat = (w_stat_norm * r_scale) * r_scale;

    Ok(Some(HypothesisTest {
        test_name: format!("Arellano-Bond AR({order}) test"),
        statistic: z,
        p_value,
        df: None,
        alternative: Alternative::TwoSided,
        estimate: Some(w_stat),
        null_value: Some(0.0),
        conf_int: None,
    }))
}
