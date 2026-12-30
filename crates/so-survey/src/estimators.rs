//! Complex survey point and regression estimators: [`svy_mean`], [`svy_total`], [`svy_ratio`],
//! [`svy_quantile`] (Woodruff & Korn–Graubard Beta-Wald), and [`svy_glm`] / [`svy_glm_formula`]
//! (Binder 1983 pseudo-MLE + Kuonen saddlepoint / Satterthwaite Rao–Scott tests).

use serde::{Deserialize, Serialize};
use so_core::{
    CoefficientRow, ConfInt, FitDiagnostics, MissingPolicy, PostEstimable, Predictable, SoError,
    SoResult, SummaryTable, TableView, TabularFit, VcovKind, WeightKind, validate_finite_slice,
};
use so_dist::{ContinuousDist, FisherF, StudentT};
use so_formula::{Formula, FormulaEncoding};
use so_infer::{Estimate, EstimateVec, Sample};
use so_linalg::{
    ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, SymEigSolver, mat_mul, mat_to_row_major,
    mat_vec_mul, symmetrize, validate_finite_mat,
};
use so_optim::IrlsConfig;
use so_reg::{GlmFamily, GlmLink, GlmModel};
use so_special::{betaincc, betaincinv, gammaincc, norm_sf};

use crate::design::SurveyDesign;
use crate::serde_util::{
    SummaryInput, build_summary, inference_from_vcov, resolve_names, serde_mat, validate_alpha,
};

/// Result of [`svy_mean`], [`svy_total`], or [`svy_ratio`] with Taylor covariance,
/// design effects (`deff`), Kish effective sample size, and AutoInfer 2.0 score bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyEstimateResult {
    /// Estimator label (`"svy_mean"`, `"svy_total"`, or `"svy_ratio"`).
    pub estimator: String,
    /// Variable / ratio names (length $k$).
    pub names: Vec<String>,
    /// Point estimates $\hat{\theta} \in \mathbb{R}^k$.
    pub estimates: Vec<f64>,
    /// Complex-survey Taylor covariance matrix $\widehat{V}_{\text{svy}} \in \mathbb{R}^{k \times k}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors $\sqrt{\widehat{V}_{jj}}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Design effects (`f64::NAN` where SRS variance or WOR factor is undefined/non-positive).
    pub deff: Vec<f64>,
    /// Kish effective sample size over active in-domain units.
    pub kish_n_eff: f64,
    /// Exact design degrees of freedom `design.degf()`.
    pub df: usize,
    /// Active in-domain observation count $|\mathcal{D}|$.
    pub n_obs: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Root-aligned linearized score matrix $Z \in \mathbb{R}^{N \times k}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
}

impl SurveyEstimateResult {
    /// Export coordinate `index` as a composable [`so_infer::Estimate`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `index` is out of bounds or `sample.n_units()` mismatches root rows.
    pub fn to_estimate(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        if index >= self.estimates.len() {
            return Err(SoError::InvalidInput(format!(
                "SurveyEstimateResult::to_estimate: index {index} out of bounds for len {}",
                self.estimates.len()
            )));
        }
        let n = self.scores.nrows();
        if sample.n_units() != n {
            return Err(SoError::DimensionMismatch {
                context: "SurveyEstimateResult::to_estimate sample".to_owned(),
                expected: n,
                actual: sample.n_units(),
            });
        }
        let col: Vec<f64> = (0..n).map(|i| self.scores[(i, index)]).collect();
        Estimate::from_contributions(
            &sample.rows(),
            self.estimates[index],
            &col,
            self.names[index].clone(),
        )
    }

    /// Export all $k$ coordinates as a composable [`so_infer::EstimateVec`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::to_estimate`] or [`EstimateVec::new`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        let mut ests = Vec::with_capacity(self.estimates.len());
        for j in 0..self.estimates.len() {
            ests.push(self.to_estimate(sample, j)?);
        }
        EstimateVec::new(ests)?.with_names(self.names.clone())
    }

    /// Format this survey estimate result as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            &format!("Survey Estimator ({})", self.estimator),
            vec![
                ("Active N".to_owned(), self.n_obs.to_string()),
                ("Design df".to_owned(), self.df.to_string()),
                ("Kish n_eff".to_owned(), format!("{:.2}", self.kish_n_eff)),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.estimates,
                std_errors: &self.std_errors,
                statistics: &self.t_values,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

/// Weighted quantile interpolation rule for [`svy_quantile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantileRule {
    /// R 4.1+ `survey::newsvyquantile` default (`qrule = "math"`): smallest value whose
    /// cumulative weight reaches $p \hat{N}$.
    #[default]
    Math,
    /// Weighted Hyndman–Fan Type 7 (`qrule = "hf7"`), reducing exactly to R7 for equal weights.
    Hf7,
}

/// Confidence interval inversion method for [`svy_quantile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantileCiMethod {
    /// Woodruff (1952) symmetric Student-$t$ inversion (`interval.type = "mean"`, R default).
    #[default]
    Woodruff,
    /// Korn & Graubard (1998) Beta-Wald inversion (`interval.type = "beta"`).
    BetaWald,
}

/// Result of [`svy_quantile`] across one or more probability levels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyQuantileResult {
    /// Requested quantile probabilities $p \in [0, 1]$.
    pub probs: Vec<f64>,
    /// Weighted quantile point estimates $\hat{q}(p)$.
    pub quantiles: Vec<f64>,
    /// Implied standard errors $(q_U - q_L) / (2 t_{1 - \alpha/2, \text{df}})$.
    pub std_errors: Vec<f64>,
    /// Inverted $(1 - \alpha)$ confidence intervals $[q_L, q_U]$.
    pub conf_int: Vec<ConfInt>,
    /// Quantile interpolation rule used.
    pub rule: QuantileRule,
    /// Confidence interval inversion method used.
    pub ci_method: QuantileCiMethod,
    /// Exact design degrees of freedom `design.degf()`.
    pub df: usize,
    /// Active in-domain observation count $|\mathcal{D}|$.
    pub n_obs: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
}

impl SurveyQuantileResult {
    /// Format survey quantiles as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let names: Vec<String> = self.probs.iter().map(|p| format!("q({p:.3})")).collect();
        let stats: Vec<f64> = self
            .quantiles
            .iter()
            .zip(self.std_errors.iter())
            .map(|(&q, &se)| if se > 0.0 { q / se } else { f64::NAN })
            .collect();
        let p_vals = vec![f64::NAN; self.probs.len()];
        build_summary(
            "Survey Quantile Estimates",
            vec![
                ("Active N".to_owned(), self.n_obs.to_string()),
                ("Design df".to_owned(), self.df.to_string()),
                ("Rule".to_owned(), format!("{:?}", self.rule)),
                ("CI method".to_owned(), format!("{:?}", self.ci_method)),
            ],
            &SummaryInput {
                names: &names,
                estimates: &self.quantiles,
                std_errors: &self.std_errors,
                statistics: &stats,
                p_values: &p_vals,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

/// Configuration for [`svy_glm`] and [`svy_glm_formula`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurveyGlmConfig {
    /// Exponential-dispersion or quasi-likelihood GLM family.
    pub family: GlmFamily,
    /// Link function (`None` selects the family's canonical link).
    pub link: Option<GlmLink>,
    /// Optional fixed offset vector (length `design.n_obs()`).
    pub offset: Option<Vec<f64>>,
    /// Underlying IRLS solver configuration.
    pub irls: IrlsConfig,
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional predictor column names (length $p$).
    pub col_names: Option<Vec<String>>,
}

impl SurveyGlmConfig {
    /// Construct a default survey GLM configuration for `family`.
    #[must_use]
    pub fn new(family: GlmFamily) -> Self {
        Self {
            family,
            link: None,
            offset: None,
            irls: IrlsConfig::default(),
            alpha: 0.05,
            col_names: None,
        }
    }

    /// Override the GLM link function.
    #[must_use]
    pub fn with_link(mut self, link: GlmLink) -> Self {
        self.link = Some(link);
        self
    }

    /// Attach a fixed offset vector of length `design.n_obs()`.
    #[must_use]
    pub fn with_offset(mut self, offset: Vec<f64>) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Override the underlying IRLS convergence configuration.
    #[must_use]
    pub fn with_irls(mut self, irls: IrlsConfig) -> Self {
        self.irls = irls;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set predictor column names.
    #[must_use]
    pub fn with_col_names(mut self, names: Vec<String>) -> Self {
        self.col_names = Some(names);
        self
    }
}

/// Rao–Scott working-likelihood or working-Wald test statistic method (`regTermTest`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RaoScottTestMethod {
    /// Rao–Scott working-Wald statistic $T = \hat{\beta}_{\mathcal{T}}^\top V_0^{-1} \hat{\beta}_{\mathcal{T}}$.
    #[default]
    WorkingWald,
    /// Rao–Scott working-deviance likelihood-ratio statistic $T = D_0 - D_1$.
    WorkingLrt,
}

/// Result of [`SurveyGlmFit::rao_scott_test`] (`regTermTest` / `pFsum` parity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RaoScottTestResult {
    /// Statistic formulation (`WorkingWald` or `WorkingLrt`).
    pub method: RaoScottTestMethod,
    /// Tested coefficient indices $\mathcal{T}$.
    pub term_indices: Vec<usize>,
    /// Working test statistic $T \ge 0$.
    pub statistic: f64,
    /// Upper-tail $p$-value in $[0, 1]$.
    pub p_value: f64,
    /// Satterthwaite effective numerator degrees of freedom $d_{\text{eff}} = (\sum \lambda)^2 / \sum \lambda^2$.
    pub df_num: f64,
    /// Denominator residual degrees of freedom $\nu = \text{df}_{\text{resid}}$.
    pub df_denom: f64,
    /// Generalized eigenvalues $\lambda_1, \dots, \lambda_q \ge 0$ of $V_0^{-1} V$.
    pub eigenvalues: Vec<f64>,
    /// `true` if Kuonen (1999) Lugannani–Rice saddlepoint was used (`false` for exact $F(1,\nu)$ or Satterthwaite).
    pub used_saddlepoint: bool,
}

/// Fitted complex-survey Generalized Linear Model ([`svy_glm`] / [`svy_glm_formula`]) with
/// Binder (1983) Taylor sandwich covariance, [`Predictable`], [`TabularFit`], [`PostEstimable`],
/// and AutoInfer 2.0 score bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyGlmFit {
    /// Active GLM family.
    pub family: GlmFamily,
    /// Active link function.
    pub link: GlmLink,
    /// Estimated regression coefficients $\hat{\beta}$.
    pub coefficients: Vec<f64>,
    /// Complex-survey Binder Taylor sandwich covariance $\widehat{V}_{\text{svy}}(\hat{\beta})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Working inverse Fisher information $A_{\bar{w}}^{-1}$ (without $\hat{\phi}$), retained for Rao–Scott tests.
    #[serde(with = "serde_mat")]
    pub bread_inv: Mat<f64>,
    /// Complex-survey standard errors.
    pub std_errors: Vec<f64>,
    /// Student-$t$ statistics.
    pub t_values: Vec<f64>,
    /// Two-sided $p$-values under $t_{\text{df\_resid}}$.
    pub p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Fitted mean responses $\hat{\mu}$ across all $N$ root rows.
    pub mu: Vec<f64>,
    /// Fitted linear predictor $\hat{\eta}$ across all $N$ root rows.
    pub eta: Vec<f64>,
    /// Weighted working model deviance over active domain rows.
    pub deviance: f64,
    /// Weighted intercept-only null deviance over active domain rows.
    pub null_deviance: f64,
    /// Estimated Pearson dispersion scale $\hat{\phi}$.
    pub dispersion: f64,
    /// Whether IRLS converged within tolerance.
    pub converged: bool,
    /// Number of IRLS iterations executed.
    pub iterations: usize,
    /// Numerical rank of the weighted design matrix.
    pub rank: usize,
    /// Exact survey GLM residual degrees of freedom `design.degf() + 1 - rank`.
    pub df_resid: f64,
    /// Active in-domain observation count $|\mathcal{D}|$.
    pub n_obs: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Optional formula encoding when fitted via [`svy_glm_formula`].
    pub encoding: Option<FormulaEncoding>,
    /// Optional fitted offset vector retained for Rao–Scott LRT refits.
    pub offset: Option<Vec<f64>>,
    /// Root-aligned linearized `dfbeta` unit scores $Z \in \mathbb{R}^{N \times p}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
}

/// Estimate complex-survey means $\hat{\mu}_j = \frac{\sum_{i \in \mathcal{D}} w_i y_{ij}}{\sum_{i \in \mathcal{D}} w_i}$
/// with multi-stage Taylor covariance, design effects (`deff`), and Kish $n_{\text{eff}}$.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero active weight sum,
/// invalid `alpha`, or lonely-PSU failure.
pub fn svy_mean(
    design: &SurveyDesign,
    y: MatRef<'_, f64>,
    names: Option<Vec<String>>,
    deff_wor: bool,
    alpha: f64,
) -> SoResult<SurveyEstimateResult> {
    let n = design.n_obs();
    let k = y.ncols();
    if y.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "svy_mean y rows".to_owned(),
            expected: n,
            actual: y.nrows(),
        });
    }
    if k == 0 {
        return Err(SoError::InvalidInput(
            "svy_mean requires at least 1 variable column".to_owned(),
        ));
    }
    validate_finite_mat("y", y)?;
    let resolved_names = resolve_names(names, k, "y_")?;

    let w = design.weights();
    let mask = design.domain_mask();
    let mut n_hat = 0.0_f64;
    let mut n_obs = 0usize;
    let mut wy = vec![0.0_f64; k];
    for i in 0..n {
        if mask[i] && w[i] > 0.0 {
            let wi = w[i];
            n_obs += 1;
            n_hat += wi;
            for j in 0..k {
                wy[j] += wi * y[(i, j)];
            }
        }
    }
    if n_obs == 0 || n_hat <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_mean requires at least 1 active in-domain observation".to_owned(),
            required: 1,
            actual: n_obs,
        });
    }

    let means: Vec<f64> = wy.iter().map(|&s| s / n_hat).collect();
    let inv_n_hat = 1.0 / n_hat;
    let scores = Mat::from_fn(n, k, |i, j| {
        if mask[i] && w[i] > 0.0 {
            w[i] * (y[(i, j)] - means[j]) * inv_n_hat
        } else {
            0.0
        }
    });

    let vcov = design.taylor_vcov(scores.as_ref())?;
    let df = design.degf();
    let df_opt = if df > 0 { Some(df as f64) } else { None };
    let (std_errors, t_values, p_values, conf_int) =
        inference_from_vcov(&means, &vcov, df_opt, alpha)?;

    // Exact R `svyvar` + `svymean` DEFF with Kish n_obs / (n_obs - 1) factor and WOR guard.
    let mut deff = vec![f64::NAN; k];
    if n_obs >= 2 {
        let nf = n_obs as f64;
        let kish_factor = nf / (nf - 1.0);
        let wor_ok = !deff_wor || n_hat > nf;
        let wor_mult = if deff_wor { (n_hat - nf) / n_hat } else { 1.0 };
        if wor_ok {
            for j in 0..k {
                let mut wss = 0.0_f64;
                for i in 0..n {
                    if mask[i] && w[i] > 0.0 {
                        let d = y[(i, j)] - means[j];
                        wss += w[i] * d * d;
                    }
                }
                let s2_y = kish_factor * (wss * inv_n_hat);
                let v_srs = (s2_y / nf) * wor_mult;
                if v_srs.is_finite() && v_srs > 0.0 {
                    deff[j] = vcov[(j, j)] / v_srs;
                }
            }
        }
    }

    Ok(SurveyEstimateResult {
        estimator: "svy_mean".to_owned(),
        names: resolved_names,
        estimates: means,
        vcov,
        std_errors,
        t_values,
        p_values,
        conf_int,
        deff,
        kish_n_eff: design.kish_n_eff(),
        df,
        n_obs,
        alpha,
        scores,
    })
}

/// Estimate complex-survey totals $\hat{Y}_j = \sum_{i \in \mathcal{D}} w_i y_{ij}$
/// with multi-stage Taylor covariance, design effects (`deff`), and Kish $n_{\text{eff}}$.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero active observations,
/// invalid `alpha`, or lonely-PSU failure.
pub fn svy_total(
    design: &SurveyDesign,
    y: MatRef<'_, f64>,
    names: Option<Vec<String>>,
    deff_wor: bool,
    alpha: f64,
) -> SoResult<SurveyEstimateResult> {
    let n = design.n_obs();
    let k = y.ncols();
    if y.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "svy_total y rows".to_owned(),
            expected: n,
            actual: y.nrows(),
        });
    }
    if k == 0 {
        return Err(SoError::InvalidInput(
            "svy_total requires at least 1 variable column".to_owned(),
        ));
    }
    validate_finite_mat("y", y)?;
    let resolved_names = resolve_names(names, k, "y_")?;

    let w = design.weights();
    let mask = design.domain_mask();
    let mut n_hat = 0.0_f64;
    let mut n_obs = 0usize;
    let mut totals = vec![0.0_f64; k];
    for i in 0..n {
        if mask[i] && w[i] > 0.0 {
            let wi = w[i];
            n_obs += 1;
            n_hat += wi;
            for j in 0..k {
                totals[j] += wi * y[(i, j)];
            }
        }
    }
    if n_obs == 0 || n_hat <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_total requires at least 1 active in-domain observation".to_owned(),
            required: 1,
            actual: n_obs,
        });
    }

    let scores = Mat::from_fn(n, k, |i, j| {
        if mask[i] && w[i] > 0.0 {
            w[i] * y[(i, j)]
        } else {
            0.0
        }
    });

    let vcov = design.taylor_vcov(scores.as_ref())?;
    let df = design.degf();
    let df_opt = if df > 0 { Some(df as f64) } else { None };
    let (std_errors, t_values, p_values, conf_int) =
        inference_from_vcov(&totals, &vcov, df_opt, alpha)?;

    // Exact R `svytotal` DEFF with WOR guard.
    let mut deff = vec![f64::NAN; k];
    if n_obs >= 2 {
        let nf = n_obs as f64;
        let kish_factor = nf / (nf - 1.0);
        let wor_ok = !deff_wor || n_hat > nf;
        let wor_mult = if deff_wor { (n_hat - nf) / n_hat } else { 1.0 };
        let inv_n_hat = 1.0 / n_hat;
        if wor_ok {
            for j in 0..k {
                let mu_j = totals[j] * inv_n_hat;
                let mut wss = 0.0_f64;
                for i in 0..n {
                    if mask[i] && w[i] > 0.0 {
                        let d = y[(i, j)] - mu_j;
                        wss += w[i] * d * d;
                    }
                }
                let s2_y = kish_factor * (wss * inv_n_hat);
                let v_srs = (n_hat * n_hat) * (s2_y / nf) * wor_mult;
                if v_srs.is_finite() && v_srs > 0.0 {
                    deff[j] = vcov[(j, j)] / v_srs;
                }
            }
        }
    }

    Ok(SurveyEstimateResult {
        estimator: "svy_total".to_owned(),
        names: resolved_names,
        estimates: totals,
        vcov,
        std_errors,
        t_values,
        p_values,
        conf_int,
        deff,
        kish_n_eff: design.kish_n_eff(),
        df,
        n_obs,
        alpha,
        scores,
    })
}

/// Estimate complex-survey ratios $\hat{R}_j = \hat{Y}_j / \hat{X}_j$ with Taylor linearization.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite inputs, zero active observations,
/// zero denominator total, invalid `alpha`, or lonely-PSU failure.
pub fn svy_ratio(
    design: &SurveyDesign,
    numerator: MatRef<'_, f64>,
    denominator: MatRef<'_, f64>,
    names: Option<Vec<String>>,
    alpha: f64,
) -> SoResult<SurveyEstimateResult> {
    let n = design.n_obs();
    let k = numerator.ncols();
    if numerator.nrows() != n || denominator.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "svy_ratio rows".to_owned(),
            expected: n,
            actual: numerator.nrows(),
        });
    }
    if k == 0 || denominator.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "svy_ratio columns".to_owned(),
            expected: k,
            actual: denominator.ncols(),
        });
    }
    validate_finite_mat("numerator", numerator)?;
    validate_finite_mat("denominator", denominator)?;
    let resolved_names = resolve_names(names, k, "ratio_")?;

    let w = design.weights();
    let mask = design.domain_mask();
    let mut n_obs = 0usize;
    let mut wy = vec![0.0_f64; k];
    let mut wx = vec![0.0_f64; k];
    for i in 0..n {
        if mask[i] && w[i] > 0.0 {
            let wi = w[i];
            n_obs += 1;
            for j in 0..k {
                wy[j] += wi * numerator[(i, j)];
                wx[j] += wi * denominator[(i, j)];
            }
        }
    }
    if n_obs == 0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_ratio requires at least 1 active in-domain observation".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let mut ratios = Vec::with_capacity(k);
    for j in 0..k {
        if wx[j] == 0.0 || !wx[j].is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "svy_ratio denominator total is zero or non-finite at column {j}"
            )));
        }
        ratios.push(wy[j] / wx[j]);
    }

    let scores = Mat::from_fn(n, k, |i, j| {
        if mask[i] && w[i] > 0.0 {
            w[i] * (numerator[(i, j)] - ratios[j] * denominator[(i, j)]) / wx[j]
        } else {
            0.0
        }
    });

    let vcov = design.taylor_vcov(scores.as_ref())?;
    let df = design.degf();
    let df_opt = if df > 0 { Some(df as f64) } else { None };
    let (std_errors, t_values, p_values, conf_int) =
        inference_from_vcov(&ratios, &vcov, df_opt, alpha)?;

    Ok(SurveyEstimateResult {
        estimator: "svy_ratio".to_owned(),
        names: resolved_names,
        estimates: ratios,
        vcov,
        std_errors,
        t_values,
        p_values,
        conf_int,
        deff: vec![f64::NAN; k],
        kish_n_eff: design.kish_n_eff(),
        df,
        n_obs,
        alpha,
        scores,
    })
}

/// Evaluate weighted quantile rule (`Math` or `Hf7`) on stably sorted `(y, w)` pairs.
fn eval_weighted_quantile(
    sorted_y: &[f64],
    cum_w: &[f64],
    collapsed_vals: &[f64],
    collapsed_cum_w: &[f64],
    p: f64,
    rule: QuantileRule,
) -> f64 {
    let n_obs = sorted_y.len();
    let p_clamped = p.clamp(0.0, 1.0);
    if n_obs == 1 {
        return sorted_y[0];
    }
    match rule {
        QuantileRule::Math => {
            if p_clamped <= 0.0 {
                return collapsed_vals[0];
            }
            let total_w = cum_w[n_obs - 1];
            let target = p_clamped * total_w;
            // Smallest distinct value v_m whose cumulative weight C_m >= p * N_hat.
            let idx = collapsed_cum_w.partition_point(|&cw| cw < target);
            let m = idx.min(collapsed_vals.len() - 1);
            collapsed_vals[m]
        }
        QuantileRule::Hf7 => {
            if p_clamped <= 0.0 {
                return sorted_y[0];
            }
            if p_clamped >= 1.0 {
                return sorted_y[n_obs - 1];
            }
            let denom = cum_w[n_obs - 2];
            if denom <= 0.0 {
                return sorted_y[0];
            }
            // Knot probabilities p_k = C_{k-1} / C_{n-2} (p_0 = 0, p_{n-1} = 1).
            let target_w = p_clamped * denom;
            // Find smallest k in 1..n_obs with cum_w[k - 1] >= target_w.
            let k_hi = cum_w[..n_obs - 1].partition_point(|&cw| cw < target_w) + 1;
            let k_hi = k_hi.min(n_obs - 1);
            let k_lo = k_hi - 1;
            let w_lo = if k_lo == 0 { 0.0 } else { cum_w[k_lo - 1] };
            let w_hi = cum_w[k_hi - 1];
            let span = w_hi - w_lo;
            if span <= 0.0 {
                sorted_y[k_hi]
            } else {
                let frac = ((target_w - w_lo) / span).clamp(0.0, 1.0);
                sorted_y[k_lo] + frac * (sorted_y[k_hi] - sorted_y[k_lo])
            }
        }
    }
}

/// Estimate complex-survey quantiles with Woodruff (`interval.type = "mean"`) or
/// Korn–Graubard (`interval.type = "beta"`) CI inversion (R 4.1+ `newsvyquantile` parity).
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite inputs, `probs` outside `[0, 1]`,
/// `design.degf() == 0` (`InsufficientObservations`), or lonely-PSU failure.
pub fn svy_quantile(
    design: &SurveyDesign,
    y: &[f64],
    probs: &[f64],
    rule: QuantileRule,
    ci_method: QuantileCiMethod,
    alpha: f64,
) -> SoResult<SurveyQuantileResult> {
    let n = design.n_obs();
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "svy_quantile y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if probs.is_empty() {
        return Err(SoError::InvalidInput(
            "svy_quantile requires at least 1 probability".to_owned(),
        ));
    }
    validate_finite_slice("y", y)?;
    validate_finite_slice("probs", probs)?;
    for (idx, &p) in probs.iter().enumerate() {
        if !(0.0..=1.0).contains(&p) {
            return Err(SoError::InvalidInput(format!(
                "svy_quantile probs must lie in [0, 1], got probs[{idx}] = {p}"
            )));
        }
    }
    validate_alpha(alpha)?;

    // Guard df == 0 per #136 #3!
    let df = design.degf();
    if df == 0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_quantile requires positive design degrees of freedom (df >= 1)"
                .to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if ci_method == QuantileCiMethod::BetaWald && n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "svy_quantile BetaWald requires design.n_obs() >= 2".to_owned(),
            required: 2,
            actual: n,
        });
    }

    let w = design.weights();
    let mask = design.domain_mask();
    let mut active_pairs: Vec<(f64, f64, usize)> = Vec::new();
    for i in 0..n {
        if mask[i] && w[i] > 0.0 {
            active_pairs.push((y[i], w[i], i));
        }
    }
    let n_obs = active_pairs.len();
    if n_obs == 0 {
        return Err(SoError::InsufficientObservations {
            context: "svy_quantile requires at least 1 active in-domain observation".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // Stable sort by (y_i, original_index).
    active_pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    let mut sorted_y = Vec::with_capacity(n_obs);
    let mut cum_w = Vec::with_capacity(n_obs);
    let mut running = 0.0_f64;
    for &(yi, wi, _) in &active_pairs {
        sorted_y.push(yi);
        running += wi;
        cum_w.push(running);
    }
    let total_w = running;

    // Collapsed distinct values for exact tie-safe `Math` rule.
    let mut collapsed_vals: Vec<f64> = Vec::new();
    let mut collapsed_cum_w: Vec<f64> = Vec::new();
    for idx in 0..n_obs {
        let v = sorted_y[idx];
        let cw = cum_w[idx];
        if let Some(&last_v) = collapsed_vals.last()
            && last_v == v
        {
            if let Some(last_cw) = collapsed_cum_w.last_mut() {
                *last_cw = cw;
            }
        } else {
            collapsed_vals.push(v);
            collapsed_cum_w.push(cw);
        }
    }

    let t_crit = StudentT::new(df as f64)?.ppf(1.0 - 0.5 * alpha);
    let t_n = if ci_method == QuantileCiMethod::BetaWald {
        StudentT::new((n - 1) as f64)?.ppf(1.0 - 0.5 * alpha)
    } else {
        t_crit
    };

    let m = probs.len();
    let mut quantiles = Vec::with_capacity(m);
    let mut p_hats = Vec::with_capacity(m);
    for &p in probs {
        let q_hat = eval_weighted_quantile(
            &sorted_y,
            &cum_w,
            &collapsed_vals,
            &collapsed_cum_w,
            p,
            rule,
        );
        quantiles.push(q_hat);
        let mut w_le = 0.0_f64;
        for i in 0..n {
            if mask[i] && w[i] > 0.0 && y[i] <= q_hat {
                w_le += w[i];
            }
        }
        p_hats.push((w_le / total_w).clamp(0.0, 1.0));
    }

    // Batch all m indicator score columns in one `taylor_var_diag` call.
    let inv_total_w = 1.0 / total_w;
    let z_ind = Mat::from_fn(n, m, |i, j| {
        if mask[i] && w[i] > 0.0 {
            let b_ij = if y[i] <= quantiles[j] { 1.0 } else { 0.0 };
            w[i] * (b_ij - p_hats[j]) * inv_total_w
        } else {
            0.0
        }
    });
    let v_p_vec = design.taylor_var_diag(z_ind.as_ref())?;

    let mut std_errors = Vec::with_capacity(m);
    let mut conf_int = Vec::with_capacity(m);
    let level = 1.0 - alpha;

    for j in 0..m {
        let p_hat = p_hats[j];
        let v_p = v_p_vec[j].max(0.0);
        let (p_l, p_u) = match ci_method {
            QuantileCiMethod::Woodruff => {
                let half = t_crit * v_p.sqrt();
                (
                    (p_hat - half).clamp(0.0, 1.0),
                    (p_hat + half).clamp(0.0, 1.0),
                )
            }
            QuantileCiMethod::BetaWald => {
                if v_p <= 0.0 || p_hat <= 0.0 || p_hat >= 1.0 {
                    (p_hat, p_hat)
                } else {
                    let ratio_t = t_n / t_crit;
                    let n_eff_kg = (p_hat * (1.0 - p_hat) / v_p) * ratio_t * ratio_t;
                    let a_l = n_eff_kg * p_hat;
                    let b_l = n_eff_kg * (1.0 - p_hat) + 1.0;
                    let a_u = n_eff_kg * p_hat + 1.0;
                    let b_u = n_eff_kg * (1.0 - p_hat);
                    let pl = if a_l > 0.0 && b_l > 0.0 && a_l.is_finite() && b_l.is_finite() {
                        betaincinv(a_l, b_l, 0.5 * alpha).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let pu = if a_u > 0.0 && b_u > 0.0 && a_u.is_finite() && b_u.is_finite() {
                        betaincinv(a_u, b_u, 1.0 - 0.5 * alpha).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    (pl.min(pu), pu.max(pl))
                }
            }
        };

        let q_l = eval_weighted_quantile(
            &sorted_y,
            &cum_w,
            &collapsed_vals,
            &collapsed_cum_w,
            p_l,
            rule,
        );
        let q_u = eval_weighted_quantile(
            &sorted_y,
            &cum_w,
            &collapsed_vals,
            &collapsed_cum_w,
            p_u,
            rule,
        );
        let (lo, hi) = if q_l <= q_u { (q_l, q_u) } else { (q_u, q_l) };
        let se = (hi - lo) / (2.0 * t_crit);
        std_errors.push(se);
        conf_int.push(ConfInt::new(lo, hi, level)?);
    }

    Ok(SurveyQuantileResult {
        probs: probs.to_vec(),
        quantiles,
        std_errors,
        conf_int,
        rule,
        ci_method,
        df,
        n_obs,
        alpha,
    })
}

/// Fit a complex-survey Generalized Linear Model (Binder 1983 pseudo-MLE) with exact
/// multi-stage Taylor sandwich covariance across all [`so_reg::GlmFamily`] and [`so_reg::GlmLink`].
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite or out-of-domain inputs, insufficient
/// active rows, IRLS failure, or lonely-PSU error.
pub fn svy_glm(
    design: &SurveyDesign,
    x: MatRef<'_, f64>,
    y: &[f64],
    config: &SurveyGlmConfig,
) -> SoResult<SurveyGlmFit> {
    svy_glm_inner(design, x, y, config, None)
}

/// Fit a complex-survey GLM from a Wilkinson–Rogers formula and [`TableView`].
///
/// # Errors
///
/// Returns [`SoError`] on formula parse/materialization failure, missing data under
/// [`MissingPolicy::Raise`], or any error from [`svy_glm`].
pub fn svy_glm_formula(
    design: &SurveyDesign,
    formula: &str,
    table: &TableView<'_>,
    config: &SurveyGlmConfig,
    missing: MissingPolicy,
) -> SoResult<SurveyGlmFit> {
    if table.nrows() != design.n_obs() {
        return Err(SoError::DimensionMismatch {
            context: "svy_glm_formula table rows".to_owned(),
            expected: design.n_obs(),
            actual: table.nrows(),
        });
    }
    let parsed = Formula::parse(formula)?;
    let dm = parsed.materialize(table, missing)?;
    if dm.nrows() != design.n_obs() {
        return Err(SoError::DimensionMismatch {
            context: "svy_glm_formula materialized rows (missing rows must not be dropped from a SurveyDesign; use subset_domain)".to_owned(),
            expected: design.n_obs(),
            actual: dm.nrows(),
        });
    }
    let Some(y_col) = dm.y.as_ref() else {
        return Err(SoError::FormulaError(
            "svy_glm_formula requires a response variable on the left-hand side of `~`".to_owned(),
        ));
    };
    let y_vec: Vec<f64> = y_col.iter().copied().collect();
    let mut cfg = config.clone();
    if cfg.col_names.is_none() {
        cfg.col_names = Some(dm.col_names.clone());
    }
    if cfg.offset.is_none()
        && let Some(off_vec) = dm.offset.as_ref()
    {
        cfg.offset = Some(off_vec.clone());
    }
    svy_glm_inner(design, dm.x.as_ref(), &y_vec, &cfg, Some(dm.encoding))
}

fn svy_glm_inner(
    design: &SurveyDesign,
    x: MatRef<'_, f64>,
    y: &[f64],
    config: &SurveyGlmConfig,
    encoding: Option<FormulaEncoding>,
) -> SoResult<SurveyGlmFit> {
    let n = design.n_obs();
    let p = x.ncols();
    if x.nrows() != n || y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "svy_glm design/response rows".to_owned(),
            expected: n,
            actual: x.nrows().min(y.len()),
        });
    }
    if p == 0 {
        return Err(SoError::InvalidInput(
            "svy_glm requires at least 1 predictor column".to_owned(),
        ));
    }
    validate_finite_mat("x", x)?;
    validate_finite_slice("y", y)?;
    config.family.validate()?;
    let link = config.link.unwrap_or_else(|| config.family.default_link());
    link.validate()?;
    validate_alpha(config.alpha)?;

    if let Some(ref off) = config.offset {
        if off.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "svy_glm offset".to_owned(),
                expected: n,
                actual: off.len(),
            });
        }
        validate_finite_slice("offset", off)?;
    }

    let col_names = resolve_names(config.col_names.clone(), p, "x")?;
    let w = design.weights();
    let mask = design.domain_mask();

    let active: Vec<usize> = (0..n).filter(|&i| mask[i] && w[i] > 0.0).collect();
    let n_act = active.len();
    if n_act < p {
        return Err(SoError::InsufficientObservations {
            context: "svy_glm active domain observations".to_owned(),
            required: p,
            actual: n_act,
        });
    }

    let w_sum: f64 = active.iter().map(|&i| w[i]).sum();
    let w_scale = (n_act as f64) / w_sum;

    let x_act = Mat::from_fn(n_act, p, |r, c| x[(active[r], c)]);
    let y_act: Vec<f64> = active.iter().map(|&i| y[i]).collect();
    let w_bar_act: Vec<f64> = active.iter().map(|&i| w[i] * w_scale).collect();
    let off_act: Option<Vec<f64>> = config
        .offset
        .as_ref()
        .map(|o| active.iter().map(|&i| o[i]).collect());

    let mut glm_cfg = so_reg::GlmConfig::new(config.family)
        .with_link(link)
        .with_prior_weights(w_bar_act.clone())
        .with_vcov_kind(VcovKind::HC0);
    glm_cfg.irls = config.irls.clone();
    if let Some(oa) = off_act {
        glm_cfg = glm_cfg.with_offset(oa);
    }

    let fit = GlmModel::fit(x_act.as_ref(), &y_act, &glm_cfg, Some(col_names.as_slice()))?;
    let beta = fit.coefficients.clone();

    // Full-frame linear predictor and fitted means.
    let mut eta = mat_vec_mul(x, &beta)?;
    if let Some(ref off) = config.offset {
        for i in 0..n {
            eta[i] += off[i];
        }
    }
    let mu: Vec<f64> = eta.iter().map(|&e| link.inv_link(e)).collect();

    // Working Fisher bread A_{w_bar} = sum_{i in D} w_bar_i * (dmu/deta)^2 / V(mu) * x_i x_i^T
    // computed via column-equilibrated QR on M = diag(sqrt(w_work)) X_act (never squaring kappa).
    let mut sqrt_ww = Vec::with_capacity(n_act);
    let mut score_scale_act = Vec::with_capacity(n_act);
    let mut pearson_sum = 0.0_f64;
    for (r, &i) in active.iter().enumerate() {
        let wi_bar = w_bar_act[r];
        let mi = mu[i];
        let dmu = link.dmu_deta_with_mean(eta[i], Some(mi));
        let var_i = config.family.variance(mi).max(1e-15);
        let ww = (wi_bar * dmu * dmu / var_i).max(0.0);
        sqrt_ww.push(ww.sqrt());
        score_scale_act.push(wi_bar * (y[i] - mi) * dmu / var_i);
        let resid = y[i] - mi;
        pearson_sum += wi_bar * resid * resid / var_i;
    }

    let m_mat = Mat::from_fn(n_act, p, |r, c| sqrt_ww[r] * x_act[(r, c)]);
    let qr = ColPivQrSolver::factor_equilibrated(m_mat.as_ref())?;
    let rank = qr.rank();
    let mut bread_inv = qr.xtx_pinv()?;
    symmetrize(&mut bread_inv)?;

    // Exact survey GLM residual df matching R `svyglm`: degf(design) + 1 - rank.
    let df_resid = (design.degf() as f64) + 1.0 - (rank as f64);
    let dispersion = if config.family.has_unit_dispersion() {
        1.0
    } else if n_act > rank {
        pearson_sum / ((n_act - rank) as f64)
    } else {
        1.0
    };

    // Root-aligned linearized dfbeta scores: z_i = score_scale_i * (A_inv * x_i) for i in D.
    let x_a_inv = mat_mul(x_act.as_ref(), bread_inv.as_ref())?;
    let mut scores = Mat::zeros(n, p);
    for (r, &i) in active.iter().enumerate() {
        let sc = score_scale_act[r];
        for c in 0..p {
            scores[(i, c)] = sc * x_a_inv[(r, c)];
        }
    }

    let vcov = design.taylor_vcov(scores.as_ref())?;
    let df_opt = if df_resid > 0.0 { Some(df_resid) } else { None };
    let (std_errors, t_values, p_values, conf_int) =
        inference_from_vcov(&beta, &vcov, df_opt, config.alpha)?;

    Ok(SurveyGlmFit {
        family: config.family,
        link,
        coefficients: beta,
        vcov,
        bread_inv,
        std_errors,
        t_values,
        p_values,
        conf_int,
        mu,
        eta,
        deviance: fit.deviance,
        null_deviance: fit.null_deviance,
        dispersion,
        converged: fit.converged,
        iterations: fit.iterations,
        rank,
        df_resid,
        n_obs: n_act,
        alpha: config.alpha,
        col_names,
        encoding,
        offset: config.offset.clone(),
        scores,
    })
}

/// Evaluate upper-tail probability $P(\sum_{j=1}^q \lambda_j \chi^2_{1,j} > T \cdot \chi^2_\nu / \nu)$
/// via exact $F(1, \nu)$ for $q = 1$, or Kuonen (1999) Lugannani–Rice saddlepoint with
/// Satterthwaite $F(d_{\text{eff}}, \nu)$ fallback (matching R `survey 4.5::pFsum` verbatim!).
fn eval_pfsum(stat: f64, eigenvalues: &[f64], nu: f64) -> SoResult<(f64, f64, bool)> {
    let pos_lams: Vec<f64> = eigenvalues
        .iter()
        .copied()
        .filter(|&l| l.is_finite() && l > 1e-15)
        .collect();
    if pos_lams.is_empty() {
        return Ok((1.0, 0.0, false));
    }
    let sum_lam: f64 = pos_lams.iter().sum();
    let sum_lam2: f64 = pos_lams.iter().map(|&l| l * l).sum();
    let d_eff = if sum_lam2 > 0.0 {
        (sum_lam * sum_lam) / sum_lam2
    } else {
        1.0
    };

    // Guard T <= 0 -> p = 1.0 (#136 #2).
    if stat <= 0.0 {
        return Ok((1.0, d_eff, false));
    }

    // Exact F(1, nu) when q == 1 (#136 #2).
    if pos_lams.len() == 1 {
        let f_stat = stat / pos_lams[0];
        let p = if nu.is_finite() && nu > 0.0 {
            betaincc(0.5, 0.5 * nu, f_stat / (nu + f_stat))
        } else {
            gammaincc(0.5, 0.5 * f_stat)
        };
        return Ok((p.clamp(0.0, 1.0), 1.0, false));
    }

    // Satterthwaite fallback: denominator df MUST be `nu` (NOT `d_eff * nu`) per #136 #2!
    let f_rs = stat / sum_lam;
    let p_satt = if nu.is_finite() && nu > 0.0 {
        FisherF::new(d_eff, nu)?.sf(f_rs).clamp(0.0, 1.0)
    } else {
        let scale = sum_lam2 / sum_lam;
        gammaincc(0.5 * d_eff, 0.5 * stat / scale).clamp(0.0, 1.0)
    };

    // Near the mean T == sum(lambda), saddlepoint t_hat -> 0: use Satterthwaite directly.
    if (stat - sum_lam).abs() <= 1e-10 * sum_lam || !nu.is_finite() || nu <= 0.0 {
        return Ok((p_satt, d_eff, false));
    }

    let lam_max = pos_lams.iter().copied().fold(0.0_f64, f64::max);
    let t_min = -nu / (2.0 * stat);
    let t_max = 1.0 / (2.0 * lam_max);

    let eval_k = |t: f64| -> (f64, f64, f64) {
        let mut k0 = 0.0_f64;
        let mut k1 = 0.0_f64;
        let mut k2 = 0.0_f64;
        for &lam in &pos_lams {
            let denom = 1.0 - 2.0 * lam * t;
            k0 -= 0.5 * denom.ln();
            let ratio = lam / denom;
            k1 += ratio;
            k2 += 2.0 * ratio * ratio;
        }
        let d_nu = 1.0 + (2.0 * stat / nu) * t;
        k0 -= 0.5 * nu * d_nu.ln();
        let r_nu = stat / d_nu;
        k1 -= r_nu;
        k2 += (2.0 / nu) * r_nu * r_nu;
        (k0, k1, k2)
    };

    // Bracket root of strictly increasing K'(t) = 0.
    let (mut lo, mut hi) = if stat > sum_lam {
        // K'(0) = sum_lam - stat < 0 => root in (0, t_max).
        let mut hi_cand = 0.5 * t_max;
        for _ in 0..60 {
            let (_, k1, _) = eval_k(hi_cand);
            if k1 > 0.0 {
                break;
            }
            hi_cand = 0.5 * (hi_cand + t_max);
        }
        (0.0_f64, hi_cand)
    } else {
        // K'(0) = sum_lam - stat > 0 => root in (t_min, 0).
        let mut lo_cand = 0.5 * t_min;
        for _ in 0..60 {
            let (_, k1, _) = eval_k(lo_cand);
            if k1 < 0.0 {
                break;
            }
            lo_cand = 0.5 * (lo_cand + t_min);
        }
        (lo_cand, 0.0_f64)
    };

    let mut t = 0.5 * (lo + hi);
    let tol_k1 = 1e-13 * (stat + sum_lam);
    for _ in 0..100 {
        let (_, k1, k2) = eval_k(t);
        if !k1.is_finite() || !k2.is_finite() || k2 <= 0.0 {
            return Ok((p_satt, d_eff, false));
        }
        if k1 < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        if k1.abs() <= tol_k1 || (hi - lo) <= 1e-14 * (1.0 + t.abs()) {
            break;
        }
        let t_newt = t - k1 / k2;
        if t_newt > lo && t_newt < hi {
            t = t_newt;
        } else {
            t = 0.5 * (lo + hi);
        }
    }

    let (k0, _, k2) = eval_k(t);
    let neg_2k = -2.0 * k0;
    if !neg_2k.is_finite() || neg_2k <= 0.0 || !k2.is_finite() || k2 <= 0.0 {
        return Ok((p_satt, d_eff, false));
    }
    let w_hat = neg_2k.sqrt().copysign(t);
    let u_hat = t * k2.sqrt();
    if w_hat.abs() < 1e-5 || u_hat.abs() < 1e-12 || !w_hat.is_finite() || !u_hat.is_finite() {
        return Ok((p_satt, d_eff, false));
    }
    let ratio = u_hat / w_hat;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Ok((p_satt, d_eff, false));
    }
    // Barndorff-Nielsen / Kuonen (1999) r* formula matching R `survey:::saddle` verbatim:
    // p = norm_sf(w + ln(u / w) / w).
    let r_star = w_hat + ratio.ln() / w_hat;
    if !r_star.is_finite() {
        return Ok((p_satt, d_eff, false));
    }
    let p_bn = norm_sf(r_star);
    if !p_bn.is_finite() {
        return Ok((p_satt, d_eff, false));
    }
    Ok((p_bn.clamp(0.0, 1.0), d_eff, true))
}

impl SurveyGlmFit {
    /// Predict linear predictor $\hat{\eta}_{\text{new}} = X_{\text{new}} \hat{\beta} + \text{offset}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_linear(
        &self,
        x_new: MatRef<'_, f64>,
        offset: Option<&[f64]>,
    ) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "SurveyGlmFit::predict_linear columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let mut eta = mat_vec_mul(x_new, &self.coefficients)?;
        if let Some(off) = offset {
            if off.len() != x_new.nrows() {
                return Err(SoError::DimensionMismatch {
                    context: "SurveyGlmFit::predict_linear offset".to_owned(),
                    expected: x_new.nrows(),
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
            for (e, &o) in eta.iter_mut().zip(off.iter()) {
                *e += o;
            }
        }
        Ok(eta)
    }

    /// Predict mean response $\hat{\mu}_{\text{new}} = g^{-1}(X_{\text{new}} \hat{\beta} + \text{offset})$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::predict_linear`].
    pub fn predict_mean(
        &self,
        x_new: MatRef<'_, f64>,
        offset: Option<&[f64]>,
    ) -> SoResult<Vec<f64>> {
        let eta = self.predict_linear(x_new, offset)?;
        Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect())
    }

    /// Export coefficient `index` as a composable [`so_infer::Estimate`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `index` is out of bounds or `sample` length mismatches root rows.
    pub fn to_estimate(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        if index >= self.coefficients.len() {
            return Err(SoError::InvalidInput(format!(
                "SurveyGlmFit::to_estimate: index {index} out of bounds for len {}",
                self.coefficients.len()
            )));
        }
        let n = self.scores.nrows();
        if sample.n_units() != n {
            return Err(SoError::DimensionMismatch {
                context: "SurveyGlmFit::to_estimate sample".to_owned(),
                expected: n,
                actual: sample.n_units(),
            });
        }
        let col: Vec<f64> = (0..n).map(|i| self.scores[(i, index)]).collect();
        Estimate::from_contributions(
            &sample.rows(),
            self.coefficients[index],
            &col,
            self.col_names[index].clone(),
        )
    }

    /// Export all $p$ coefficients as a composable [`so_infer::EstimateVec`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::to_estimate`] or [`EstimateVec::new`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        let mut ests = Vec::with_capacity(self.coefficients.len());
        for j in 0..self.coefficients.len() {
            ests.push(self.to_estimate(sample, j)?);
        }
        EstimateVec::new(ests)?.with_names(self.col_names.clone())
    }

    /// Execute an exact Rao–Scott working-Wald or working-LRT test for $H_0: \beta_{\mathcal{T}} = 0$
    /// (matching R `survey::regTermTest` + `pFsum`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `term_indices` is empty, contains duplicates or out-of-bounds indices,
    /// `V_0` is singular, or null-model refitting fails for [`RaoScottTestMethod::WorkingLrt`].
    pub fn rao_scott_test(
        &self,
        design: &SurveyDesign,
        x: MatRef<'_, f64>,
        y: &[f64],
        term_indices: &[usize],
        method: RaoScottTestMethod,
    ) -> SoResult<RaoScottTestResult> {
        let p = self.coefficients.len();
        let q = term_indices.len();
        if q == 0 {
            return Err(SoError::InvalidInput(
                "rao_scott_test requires at least 1 term index".to_owned(),
            ));
        }
        let mut seen = vec![false; p];
        for &idx in term_indices {
            if idx >= p {
                return Err(SoError::InvalidInput(format!(
                    "rao_scott_test term index {idx} out of bounds for p={p}"
                )));
            }
            if seen[idx] {
                return Err(SoError::InvalidInput(format!(
                    "rao_scott_test duplicate term index {idx}"
                )));
            }
            seen[idx] = true;
        }

        // Sub-blocks V = (V_svy)_{TT} and V_0 = (A_{w_bar}^{-1})_{TT}.
        let v_sub = Mat::from_fn(q, q, |a, b| self.vcov[(term_indices[a], term_indices[b])]);
        let v0_sub = Mat::from_fn(q, q, |a, b| {
            self.bread_inv[(term_indices[a], term_indices[b])]
        });

        let chol0 = EquilibratedCholesky::factor_strict(v0_sub.as_ref(), "rao_scott V0")?;
        // Compute generalized eigenvalues of V_0^{-1} V via L_0^{-1} V L_0^{-T}.
        let tmp = chol0.solve_lower_mat(v_sub.as_ref())?;
        let tmp_t = Mat::from_fn(q, q, |a, b| tmp[(b, a)]);
        let mut sym_mat = chol0.solve_lower_mat(tmp_t.as_ref())?;
        symmetrize(&mut sym_mat)?;
        let raw_eigs = SymEigSolver::eigenvalues_only(sym_mat.as_ref())?;
        let eigenvalues: Vec<f64> = raw_eigs.into_iter().map(|l| l.max(0.0)).collect();

        let stat = match method {
            RaoScottTestMethod::WorkingWald => {
                let beta_t: Vec<f64> = term_indices
                    .iter()
                    .map(|&idx| self.coefficients[idx])
                    .collect();
                let sol = chol0.solve(so_linalg::col_ref_from_slice(&beta_t))?;
                let mut t_val = 0.0_f64;
                for j in 0..q {
                    t_val += beta_t[j] * sol[j];
                }
                t_val.max(0.0)
            }
            RaoScottTestMethod::WorkingLrt => {
                let n = design.n_obs();
                if x.nrows() != n || x.ncols() != p || y.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "rao_scott_test WorkingLrt x/y".to_owned(),
                        expected: n,
                        actual: x.nrows(),
                    });
                }
                let w = design.weights();
                let mask = design.domain_mask();
                let active: Vec<usize> = (0..n).filter(|&i| mask[i] && w[i] > 0.0).collect();
                let n_act = active.len();
                let w_sum: f64 = active.iter().map(|&i| w[i]).sum();
                let w_scale = (n_act as f64) / w_sum;
                let w_bar_act: Vec<f64> = active.iter().map(|&i| w[i] * w_scale).collect();
                let y_act: Vec<f64> = active.iter().map(|&i| y[i]).collect();

                let kept_cols: Vec<usize> = (0..p).filter(|&c| !seen[c]).collect();
                let dev_null = if kept_cols.is_empty() {
                    let mut d0 = 0.0_f64;
                    for (r, &i) in active.iter().enumerate() {
                        let eta0 = self.offset.as_ref().map_or(0.0, |o| o[i]);
                        let mu0 = self.link.inv_link(eta0);
                        d0 += w_bar_act[r] * self.family.unit_deviance(y_act[r], mu0);
                    }
                    d0
                } else {
                    let x_null =
                        Mat::from_fn(n_act, kept_cols.len(), |r, c| x[(active[r], kept_cols[c])]);
                    let mut null_cfg = so_reg::GlmConfig::new(self.family)
                        .with_link(self.link)
                        .with_prior_weights(w_bar_act)
                        .with_vcov_kind(VcovKind::HC0);
                    if let Some(ref off) = self.offset {
                        null_cfg = null_cfg.with_offset(active.iter().map(|&i| off[i]).collect());
                    }
                    let null_fit = GlmModel::fit(x_null.as_ref(), &y_act, &null_cfg, None)?;
                    null_fit.deviance
                };
                (dev_null - self.deviance).max(0.0)
            }
        };

        let (p_value, df_num, used_saddlepoint) = eval_pfsum(stat, &eigenvalues, self.df_resid)?;

        Ok(RaoScottTestResult {
            method,
            term_indices: term_indices.to_vec(),
            statistic: stat,
            p_value,
            df_num,
            df_denom: self.df_resid,
            eigenvalues,
            used_saddlepoint,
        })
    }

    /// Format this survey GLM fit as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "Survey Generalized Linear Model (Binder Taylor)",
            vec![
                ("Family".to_owned(), format!("{:?}", self.family)),
                ("Link".to_owned(), format!("{:?}", self.link)),
                ("Active N".to_owned(), self.n_obs.to_string()),
                ("Residual df".to_owned(), format!("{:.1}", self.df_resid)),
                ("Deviance".to_owned(), format!("{:.4}", self.deviance)),
                ("Dispersion".to_owned(), format!("{:.4}", self.dispersion)),
            ],
            &SummaryInput {
                names: &self.col_names,
                estimates: &self.coefficients,
                std_errors: &self.std_errors,
                statistics: &self.t_values,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

impl Predictable<MatRef<'_, f64>> for SurveyGlmFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        self.predict_mean(*input, None)
    }
}

impl TabularFit for SurveyGlmFit {
    fn model_label(&self) -> String {
        format!("SurveyGLM({:?})", self.family)
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        (0..self.coefficients.len())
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
        VcovKind::HC0
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model: self.rank as f64,
            df_resid: self.df_resid,
            log_likelihood: None,
            aic: None,
            bic: None,
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: WeightKind::Sampling,
            n_raw: Some(self.scores.nrows()),
            n_active: Some(self.n_obs),
            n_eff: Some(self.n_obs as f64),
        }
    }
}

impl PostEstimable for SurveyGlmFit {
    fn param_names(&self) -> &[String] {
        &self.col_names
    }

    fn param_values(&self) -> &[f64] {
        &self.coefficients
    }

    fn param_std_errors(&self) -> &[f64] {
        &self.std_errors
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.vcov.as_ref()))
    }

    fn residual_df(&self) -> Option<f64> {
        if self.df_resid > 0.0 {
            Some(self.df_resid)
        } else {
            None
        }
    }

    fn is_full_rank(&self) -> bool {
        self.rank == self.coefficients.len()
    }
}
