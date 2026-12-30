//! Multiple-imputation pooling via Rubin's (1987) rules, cancellation-free Barnard–Rubin
//! (1999) small-sample degrees of freedom, and multivariate $D_1$ / $D_2$ pooled Wald tests.
//!
//! [`RubinPool`] supports both raw scalar/multivariate imputation outputs and direct
//! composition over StatOxide [`Estimate`] / [`EstimateVec`] handles, with JSON-finite
//! serialization (infinite degrees of freedom and RIV ratios encoded as `Option<f64> = None`
//! paired with `.df()` / `.riv()` accessors) and [`EvidenceReport`] v1 audit export.

use std::f64::consts::FRAC_1_SQRT_2;

use serde::{Deserialize, Serialize};
use so_core::{
    CoefficientRow, ConfInt, ConfigBuilder, SoError, SoResult, SummaryTable, validate_finite_slice,
    validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF, StudentT};
use so_linalg::{
    Col, ColPivQrSolver, EquilibratedCholesky, Mat, MatRef, col_ref_from_slice, col_to_vec, dot,
    mat_mul, mat_mul_t, symmetrize, trace, validate_finite_mat,
};
use so_special::{NeumaierSum, erfc, norm_isf};

use crate::estimate::Estimate;
use crate::evidence::{
    CheckOutcome, EVIDENCE_SCHEMA_VERSION, EvidenceParadigm, EvidenceReport, MethodEvidence,
    UnverifiedAssumption, VerifiedCheck,
};
use crate::infer::{InferenceRequest, InferenceStatus, InferenceVcov, TwoWayPsdPolicy};
use crate::joint::EstimateVec;

/// Configuration for Rubin multiple-imputation pooling ([`RubinPool`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RubinConfig {
    /// Two-sided significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Scalar null hypothesis value $Q_0$ (default `0.0`).
    pub null: f64,
    /// Optional finite complete-data degrees of freedom $\nu_{\text{com}} > 0$ for
    /// Barnard–Rubin (1999) small-sample adjustment (`None` uses large-sample $\nu_{\text{old}}$).
    pub df_com: Option<f64>,
}

impl Default for RubinConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            null: 0.0,
            df_com: None,
        }
    }
}

impl RubinConfig {
    /// Construct a default configuration (`alpha = 0.05`, `null = 0.0`, `df_com = None`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            alpha: 0.05,
            null: 0.0,
            df_com: None,
        }
    }

    /// Start a fluent [`RubinConfigBuilder`].
    #[inline]
    #[must_use]
    pub fn builder() -> RubinConfigBuilder {
        RubinConfigBuilder::default()
    }

    /// Set the two-sided significance level $\alpha \in (0, 1)$.
    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the scalar null hypothesis value $Q_0$.
    #[inline]
    #[must_use]
    pub const fn with_null(mut self, null: f64) -> Self {
        self.null = null;
        self
    }

    /// Set the finite complete-data degrees of freedom $\nu_{\text{com}} > 0$.
    #[inline]
    #[must_use]
    pub const fn with_df_com(mut self, df_com: Option<f64>) -> Self {
        self.df_com = df_com;
        self
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `alpha`, `null`,
    /// or `df_com` is out of domain.
    pub fn validate(&self) -> SoResult<()> {
        if !self.alpha.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "alpha".to_owned(),
                index: 0,
            });
        }
        if self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "RubinConfig::alpha must lie strictly in (0, 1), got {}",
                self.alpha
            )));
        }
        if !self.null.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "null".to_owned(),
                index: 0,
            });
        }
        if let Some(df_com) = self.df_com {
            validate_positive("df_com", df_com)?;
        }
        Ok(())
    }
}

/// Fluent builder for [`RubinConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RubinConfigBuilder {
    config: RubinConfig,
}

impl RubinConfigBuilder {
    /// Set the two-sided significance level $\alpha \in (0, 1)$.
    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set the scalar null hypothesis value $Q_0$.
    #[inline]
    #[must_use]
    pub const fn with_null(mut self, null: f64) -> Self {
        self.config.null = null;
        self
    }

    /// Set the finite complete-data degrees of freedom $\nu_{\text{com}} > 0$.
    #[inline]
    #[must_use]
    pub const fn with_df_com(mut self, df_com: Option<f64>) -> Self {
        self.config.df_com = df_com;
        self
    }
}

impl ConfigBuilder for RubinConfigBuilder {
    type Config = RubinConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Scalar multiple-imputation pooling summary returned by [`RubinPool::pool_scalar`] and
/// [`RubinPool::pool_estimates`].
///
/// Infinite limits ($\nu = \infty$ or $r = \infty$) are stored as `Option<f64> = None` to
/// guarantee lossless `serde_json` finiteness; use [`Self::df`] and [`Self::riv`] to inspect
/// the extended real value (`f64::INFINITY` when applicable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubinScalarResult {
    /// Number of imputations $m \ge 2$.
    pub m: usize,
    /// Pooled point estimate $\bar{Q} = \frac{1}{m}\sum_{l=1}^m \hat{Q}_l$.
    pub pooled_estimate: f64,
    /// Within-imputation variance $\bar{U}$ (`None` when withheld under `UnstableDenominator`).
    pub within_var: Option<f64>,
    /// Between-imputation variance $B$ (`None` when withheld under `UnstableDenominator`).
    pub between_var: Option<f64>,
    /// Total pooled variance $T = \bar{U} + (1 + m^{-1}) B$.
    pub total_var: Option<f64>,
    /// Pooled standard error $\sqrt{T}$ (`Some(0.0)` when `Degenerate`, `None` when withheld).
    pub std_error: Option<f64>,
    /// Proportion of total variance attributable to missingness $\lambda = B_m / T \in \[0, 1\]$.
    pub lambda: Option<f64>,
    /// Finite relative increase in variance $r = B_m / \bar{U}$ (`None` encodes $+\infty$ when
    /// `status == Ok` and $\bar{U} = 0, B > 0$, or unavailable when non-`Ok`).
    pub riv: Option<f64>,
    /// Fraction of missing information $\gamma \in \[0, 1\]$.
    pub fmi: Option<f64>,
    /// Large-sample Rubin (1987) degrees of freedom $\nu_{\text{old}}$ (`None` encodes $+\infty$
    /// when `status == Ok` and $\lambda = 0$).
    pub df_old: Option<f64>,
    /// Applied degrees of freedom ($\nu_{\text{adj}}$ under Barnard–Rubin when `df_com` is set,
    /// else $\nu_{\text{old}}$; `None` encodes $+\infty$ when `status == Ok` and $\lambda = 0$).
    pub df: Option<f64>,
    /// Complete-data degrees of freedom $\nu_{\text{com}}$ supplied in [`RubinConfig`].
    pub df_com: Option<f64>,
    /// Pooled test statistic $t = (\bar{Q} - Q_0) / \mathrm{SE}$ when `status == Ok`.
    pub statistic: Option<f64>,
    /// Two-sided $p$-value from $t_{\nu}$ (or $\mathcal{N}(0, 1)$ when $\nu = \infty$).
    pub p_value: Option<f64>,
    /// Two-sided $(1 - \alpha)$ confidence interval when `status == Ok`.
    pub conf_int: Option<ConfInt>,
    /// Configured significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Configured scalar null value $Q_0$.
    pub null: f64,
    /// Regularity / denominator stability status.
    pub status: InferenceStatus,
    /// Optional descriptive label for this estimand.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

impl RubinScalarResult {
    /// Applied degrees of freedom as an extended `f64` (`f64::INFINITY` when `status == Ok`
    /// and `self.df` is `None`; `f64::NAN` when withheld or degenerate).
    #[inline]
    #[must_use]
    pub fn df(&self) -> f64 {
        match (self.status, self.df) {
            (_, Some(v)) => v,
            (InferenceStatus::Ok, None) => f64::INFINITY,
            _ => f64::NAN,
        }
    }

    /// Relative increase in variance $r$ as an extended `f64` (`f64::INFINITY` when
    /// `status == Ok` and `self.riv` is `None`; `f64::NAN` when withheld or degenerate).
    #[inline]
    #[must_use]
    pub fn riv(&self) -> f64 {
        match (self.status, self.riv) {
            (_, Some(v)) => v,
            (InferenceStatus::Ok, None) => f64::INFINITY,
            _ => f64::NAN,
        }
    }

    /// Export a structured, JSON-finite [`EvidenceReport`] (`schema_version = 1`) with
    /// strictly disjoint verified checks and unverified scientific assumptions.
    #[must_use]
    pub fn to_evidence_report(&self, label: impl Into<String>) -> EvidenceReport {
        let raw_label = label.into();
        let report_label = if raw_label.trim().is_empty() {
            self.label
                .clone()
                .unwrap_or_else(|| "rubin_pooled_estimate".to_owned())
        } else {
            raw_label
        };

        let mut verified_checks = Vec::with_capacity(3);
        verified_checks.push(VerifiedCheck {
            code: "rubin_imputation_count".to_owned(),
            outcome: if self.m >= 5 {
                CheckOutcome::Passed
            } else {
                CheckOutcome::Warning
            },
            detail: format!("pooled across m={} completed imputations (m >= 2)", self.m),
        });

        let (var_outcome, var_detail) = match self.status {
            InferenceStatus::Ok => (
                CheckOutcome::Passed,
                format!(
                    "positive pooled total variance T={:.6e} (U_bar={:.6e}, B={:.6e})",
                    self.total_var.unwrap_or(0.0),
                    self.within_var.unwrap_or(0.0),
                    self.between_var.unwrap_or(0.0),
                ),
            ),
            InferenceStatus::Degenerate => (
                CheckOutcome::Withheld,
                "zero pooled total variance (T == 0); test statistic and interval withheld"
                    .to_owned(),
            ),
            InferenceStatus::UnstableDenominator => (
                CheckOutcome::Withheld,
                "at least one imputation had an unstable denominator; pooled variance and interval withheld"
                    .to_owned(),
            ),
        };
        verified_checks.push(VerifiedCheck {
            code: "rubin_variance_positivity".to_owned(),
            outcome: var_outcome,
            detail: var_detail,
        });

        let (fmi_outcome, fmi_detail) = match self.fmi {
            Some(gamma) if gamma <= 0.5 => (
                CheckOutcome::Passed,
                format!("fraction of missing information gamma={gamma:.4} <= 0.50"),
            ),
            Some(gamma) => (
                CheckOutcome::Warning,
                format!(
                    "high fraction of missing information gamma={gamma:.4} > 0.50; consider increasing m"
                ),
            ),
            None => (
                CheckOutcome::Withheld,
                "fraction of missing information unavailable due to withheld or degenerate variance"
                    .to_owned(),
            ),
        };
        verified_checks.push(VerifiedCheck {
            code: "rubin_fmi_regime".to_owned(),
            outcome: fmi_outcome,
            detail: fmi_detail,
        });

        let unverified_assumptions = vec![
            UnverifiedAssumption {
                code: "missing_at_random_mar".to_owned(),
                domain_scope: "multiple_imputation_rubin".to_owned(),
                statement: "Missingness mechanism is Missing At Random (MAR) conditional on variables included in the imputation model.".to_owned(),
            },
            UnverifiedAssumption {
                code: "proper_imputation_congeniality".to_owned(),
                domain_scope: "multiple_imputation_rubin".to_owned(),
                statement: "Imputations are proper (incorporating parameter uncertainty) and congenial with the downstream analysis model.".to_owned(),
            },
            UnverifiedAssumption {
                code: "complete_data_asymptotic_normality".to_owned(),
                domain_scope: "multiple_imputation_rubin".to_owned(),
                statement: "Complete-data estimator is approximately normal (or Student-t with df_com) with unbiased within-imputation variance estimates.".to_owned(),
            },
        ];

        let reference_law = match self.df {
            Some(nu) => format!("Rubin Student-t (df={nu:.4})"),
            None => "Rubin asymptotic normal (df=inf)".to_owned(),
        };
        let correction_policy = match self.df_com {
            Some(nu_com) => format!("Barnard-Rubin (1999) small-sample df (df_com={nu_com:.4})"),
            None => "Rubin (1987) large-sample df".to_owned(),
        };

        let mut diagnostics = Vec::new();
        if self.status == InferenceStatus::UnstableDenominator {
            diagnostics.push(
                "one or more imputation estimates reported UnstableDenominator; pooled SE and CI withheld"
                    .to_owned(),
            );
        } else if self.status == InferenceStatus::Degenerate {
            diagnostics.push(
                "within- and between-imputation variances are both identically zero; CI and test withheld"
                    .to_owned(),
            );
        }

        EvidenceReport {
            schema_version: EVIDENCE_SCHEMA_VERSION,
            label: report_label,
            paradigm: EvidenceParadigm::FirstOrderAsymptotic,
            estimate: self.pooled_estimate,
            std_error_or_sd: self.std_error,
            interval: self.conf_int,
            method: MethodEvidence::FirstOrder {
                vcov: InferenceVcov::Hc0,
                status: self.status,
                n_root: self.m,
                union_support_len: self.m,
                excluded_root_units: 0,
                union_active_clusters: None,
                union_active_second_clusters: None,
                union_active_intersections: None,
                two_way_psd_clipped: None,
                time_periods: None,
                resolved_hac_bandwidth: None,
                resolved_hac_max_lag: None,
                correction_policy,
                reference_law,
                leaves: Vec::new(),
                denominator_checks: Vec::new(),
            },
            verified_checks,
            unverified_assumptions,
            diagnostics,
        }
    }
}

/// Pooled multivariate Wald test result ($D_1$ or $D_2$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RubinWaldResult {
    /// Pooled Wald method identifier (`"D1"` or `"D2"`).
    pub method: String,
    /// Pooled $F$-like test statistic ($D_1$ or $D_2$).
    pub statistic: f64,
    /// Numerator degrees of freedom $k$.
    pub df1: f64,
    /// Finite denominator degrees of freedom ($w_1$ or $w_2$), or `None` encoding $+\infty$.
    pub df2: Option<f64>,
    /// Upper-tail $p$-value in `\[0, 1\]`.
    pub p_value: f64,
    /// Average relative increase in variance ($\bar{r}_1$ or $r_2$).
    pub riv: f64,
    /// Number of imputations $m \ge 2$.
    pub m: usize,
}

impl RubinWaldResult {
    /// Denominator degrees of freedom as an extended `f64` (`f64::INFINITY` when `None`).
    #[inline]
    #[must_use]
    pub fn df2(&self) -> f64 {
        self.df2.unwrap_or(f64::INFINITY)
    }
}

/// Multivariate multiple-imputation pooling summary returned by [`RubinPool::pool_multivar`]
/// and [`RubinPool::pool_estimate_vecs`].
#[derive(Debug, Clone, PartialEq)]
pub struct RubinMultivarResult {
    /// Number of imputations $m \ge 2$.
    pub m: usize,
    /// Parameter vector dimension $k \ge 1$.
    pub dim: usize,
    /// Parameter names (length $k$).
    pub names: Vec<String>,
    /// Pooled parameter estimate vector $\bar{Q} \in \mathbb{R}^k$.
    pub pooled_estimate: Col<f64>,
    /// Average within-imputation covariance $\bar{U} \in \mathbb{R}^{k \times k}$.
    pub within_cov: Mat<f64>,
    /// Between-imputation covariance $B \in \mathbb{R}^{k \times k}$.
    pub between_cov: Mat<f64>,
    /// Total pooled covariance $T = \bar{U} + (1 + m^{-1}) B \in \mathbb{R}^{k \times k}$.
    pub total_cov: Mat<f64>,
    /// Coordinate-wise scalar Rubin summaries (length $k$).
    pub coords: Vec<RubinScalarResult>,
    /// Configured significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Configured finite complete-data degrees of freedom $\nu_{\text{com}}$, if any.
    pub df_com: Option<f64>,
}

impl RubinMultivarResult {
    /// Render coordinate-wise pooled estimates as a publication [`SummaryTable`].
    #[must_use]
    pub fn summary_table(&self) -> SummaryTable {
        let mut tbl = SummaryTable::new("Rubin Multiple-Imputation Pooled Estimates");
        tbl.metadata
            .push(("Imputations (m)".to_owned(), self.m.to_string()));
        tbl.metadata
            .push(("Parameters (k)".to_owned(), self.dim.to_string()));
        if let Some(df_com) = self.df_com {
            tbl.metadata
                .push(("Complete-data df".to_owned(), format!("{df_com:.2}")));
        }
        for (name, c) in self.names.iter().zip(self.coords.iter()) {
            let ci = c.conf_int.unwrap_or(ConfInt {
                lower: c.pooled_estimate,
                upper: c.pooled_estimate,
                level: 1.0 - self.alpha,
            });
            tbl.rows.push(CoefficientRow {
                name: name.clone(),
                estimate: c.pooled_estimate,
                std_error: c.std_error.unwrap_or(f64::NAN),
                statistic: c.statistic.unwrap_or(f64::NAN),
                p_value: c.p_value.unwrap_or(f64::NAN),
                conf_int: ci,
            });
        }
        tbl
    }

    /// Multivariate Li–Raghunathan–Rubin (1991) $D_1$ Wald test of $H_0: Q = \text{null}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `null.len() != self.dim`,
    /// [`SoError::NonFiniteInput`] on non-finite `null`, or [`SoError::SingularMatrix`] if
    /// $\bar{U}$ is singular.
    pub fn test_d1(&self, null: &[f64]) -> SoResult<RubinWaldResult> {
        if null.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "RubinMultivarResult::test_d1 null".to_owned(),
                expected: self.dim,
                actual: null.len(),
            });
        }
        validate_finite_slice("null", null)?;
        let q_diff: Vec<f64> = (0..self.dim)
            .map(|i| self.pooled_estimate[i] - null[i])
            .collect();
        compute_d1_from_parts(
            &q_diff,
            self.within_cov.as_ref(),
            self.between_cov.as_ref(),
            self.m,
            self.df_com,
        )
    }

    /// Multivariate $D_1$ linear-contrast test of $H_0: C Q = c_0$ via
    /// $\tilde{Q} = C\bar{Q} - c_0$, $\tilde{U} = C\bar{U}C^\top$, $\tilde{B} = C B C^\top$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `c_mat` has zero rows,
    /// [`SoError::DimensionMismatch`] if `c_mat.ncols() != self.dim` or `c0.len() != c_mat.nrows()`,
    /// [`SoError::NonFiniteInput`] on non-finite inputs, or [`SoError::SingularMatrix`] if
    /// $C \bar{U} C^\top$ is singular.
    pub fn test_d1_contrast(
        &self,
        c_mat: MatRef<'_, f64>,
        c0: &[f64],
    ) -> SoResult<RubinWaldResult> {
        let r = c_mat.nrows();
        let p = c_mat.ncols();
        if r == 0 {
            return Err(SoError::InvalidInput(
                "test_d1_contrast requires at least one contrast row".to_owned(),
            ));
        }
        if p != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "test_d1_contrast c_mat cols".to_owned(),
                expected: self.dim,
                actual: p,
            });
        }
        if c0.len() != r {
            return Err(SoError::DimensionMismatch {
                context: "test_d1_contrast c0".to_owned(),
                expected: r,
                actual: c0.len(),
            });
        }
        validate_finite_mat("c_mat", c_mat)?;
        validate_finite_slice("c0", c0)?;

        let mut q_diff = Vec::with_capacity(r);
        for i in 0..r {
            let mut acc = NeumaierSum::new();
            for j in 0..p {
                acc.add(c_mat[(i, j)] * self.pooled_estimate[j]);
            }
            q_diff.push(acc.sum() - c0[i]);
        }

        let cu = mat_mul(c_mat, self.within_cov.as_ref())?;
        let mut u_tilde = mat_mul_t(cu.as_ref(), c_mat)?;
        symmetrize(&mut u_tilde)?;

        let cb = mat_mul(c_mat, self.between_cov.as_ref())?;
        let mut b_tilde = mat_mul_t(cb.as_ref(), c_mat)?;
        symmetrize(&mut b_tilde)?;

        compute_d1_from_parts(
            &q_diff,
            u_tilde.as_ref(),
            b_tilde.as_ref(),
            self.m,
            self.df_com,
        )
    }
}

/// Core Li–Raghunathan–Rubin (1991) $D_1$ calculation with optional Reiter (2007)
/// small-sample `df_com` adjustment.
fn compute_d1_from_parts(
    q_diff: &[f64],
    u_bar: MatRef<'_, f64>,
    b_mat: MatRef<'_, f64>,
    m: usize,
    df_com: Option<f64>,
) -> SoResult<RubinWaldResult> {
    let k = q_diff.len();
    if k == 0 {
        return Err(SoError::InvalidInput(
            "D1 test requires dimension k >= 1".to_owned(),
        ));
    }
    let mf = m as f64;
    let kf = k as f64;

    let (u_inv_q, u_inv_b) = match EquilibratedCholesky::factor_strict(u_bar, "RubinPool::D1") {
        Ok(chol) => {
            let vq = col_to_vec(chol.solve(col_ref_from_slice(q_diff))?.as_ref());
            let vb = chol.solve_mat(b_mat)?;
            (vq, vb)
        }
        Err(_) => {
            let qr = ColPivQrSolver::factor_equilibrated(u_bar)?;
            if qr.rank() < k {
                return Err(SoError::SingularMatrix(
                    "RubinPool::D1 within-imputation covariance U_bar is singular".to_owned(),
                ));
            }
            let vq = col_to_vec(qr.solve_ls(col_ref_from_slice(q_diff))?.as_ref());
            let vb = qr.solve_ls_mat(b_mat)?;
            (vq, vb)
        }
    };

    let tr_b_uinv = trace(u_inv_b.as_ref())?;
    let r1 = ((1.0 + 1.0 / mf) * tr_b_uinv / kf).max(0.0);
    let quad = dot(q_diff, &u_inv_q)?.max(0.0);
    let d1 = quad / (kf * (1.0 + r1));
    if !d1.is_finite() || !r1.is_finite() {
        return Err(SoError::NumericalInstability(
            "RubinPool::D1 statistic or RIV overflowed".to_owned(),
        ));
    }

    let t = kf * (mf - 1.0);
    let w1_old = if r1 == 0.0 {
        None
    } else if t > 4.0 {
        let ratio = (1.0 - 2.0 / t) / r1;
        let term = 1.0 + ratio;
        Some(4.0 + (t - 4.0) * term * term)
    } else {
        let term = 1.0 + 1.0 / r1;
        Some(0.5 * t * (1.0 + 1.0 / kf) * term * term)
    };

    let w1 = match df_com {
        Some(nu_com) => {
            let one_minus_lam1 = 1.0 / (1.0 + r1);
            let w1_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * one_minus_lam1;
            let val = match w1_old {
                None => w1_obs,
                Some(wo) => w1_obs / (1.0 + w1_obs / wo),
            };
            Some(val)
        }
        None => w1_old,
    };

    let p_value = match w1 {
        Some(df2) => FisherF::new(kf, df2)?.sf(d1).clamp(0.0, 1.0),
        None => ChiSquared::new(kf)?.sf(kf * d1).clamp(0.0, 1.0),
    };

    Ok(RubinWaldResult {
        method: "D1".to_owned(),
        statistic: d1,
        df1: kf,
        df2: w1,
        p_value,
        riv: r1,
        m,
    })
}

/// Internal scalar pooling kernel with optional label.
fn pool_scalar_labeled(
    q: &[f64],
    u: &[f64],
    cfg: &RubinConfig,
    label: Option<String>,
) -> SoResult<RubinScalarResult> {
    cfg.validate()?;
    let m = q.len();
    if m < 2 {
        return Err(SoError::InsufficientObservations {
            context: "RubinPool::pool_scalar".to_owned(),
            required: 2,
            actual: m,
        });
    }
    if u.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "RubinPool::pool_scalar variances".to_owned(),
            expected: m,
            actual: u.len(),
        });
    }
    validate_finite_slice("q", q)?;
    validate_finite_slice("u", u)?;
    for (idx, &ui) in u.iter().enumerate() {
        if ui < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "RubinPool::pool_scalar requires non-negative variances u[l] >= 0, got {ui} at index {idx}"
            )));
        }
    }

    let mf = m as f64;
    let bar_q = NeumaierSum::from_slice(q).sum() / mf;
    let bar_u = NeumaierSum::from_slice(u).sum() / mf;
    let mut b_sum = NeumaierSum::new();
    for &ql in q {
        let d = ql - bar_q;
        b_sum.add(d * d);
    }
    let b_var = b_sum.sum() / (mf - 1.0);
    let b_m = (1.0 + 1.0 / mf) * b_var;
    let t_var = bar_u + b_m;

    if !bar_q.is_finite() || !bar_u.is_finite() || !b_var.is_finite() || !t_var.is_finite() {
        return Err(SoError::NumericalInstability(
            "RubinPool::pool_scalar variance calculation overflowed".to_owned(),
        ));
    }

    if t_var == 0.0 {
        return Ok(RubinScalarResult {
            m,
            pooled_estimate: bar_q,
            within_var: Some(0.0),
            between_var: Some(0.0),
            total_var: Some(0.0),
            std_error: Some(0.0),
            lambda: Some(0.0),
            riv: Some(0.0),
            fmi: Some(0.0),
            df_old: None,
            df: None,
            df_com: cfg.df_com,
            statistic: None,
            p_value: None,
            conf_int: None,
            alpha: cfg.alpha,
            null: cfg.null,
            status: InferenceStatus::Degenerate,
            label,
        });
    }

    let lambda = (b_m / t_var).clamp(0.0, 1.0);
    let one_minus_lambda = (bar_u / t_var).clamp(0.0, 1.0);
    let riv = if b_var == 0.0 {
        Some(0.0)
    } else if bar_u > 0.0 {
        let r = b_m / bar_u;
        r.is_finite().then_some(r)
    } else {
        None
    };

    let df_old = if lambda == 0.0 {
        None
    } else {
        let val = (mf - 1.0) / (lambda * lambda);
        val.is_finite().then_some(val)
    };

    let df = match cfg.df_com {
        Some(nu_com) => {
            if bar_u > 0.0 {
                let nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * one_minus_lambda;
                let nu_adj = nu_obs / (1.0 + lambda * lambda * nu_obs / (mf - 1.0));
                Some(nu_adj)
            } else {
                Some((mf - 1.0).min(nu_com))
            }
        }
        None => df_old,
    };

    let fmi = match df {
        None => lambda,
        Some(nu) => (lambda + (2.0 * one_minus_lambda) / (nu + 3.0)).clamp(0.0, 1.0),
    };

    let se = t_var.sqrt();
    let t_stat = (bar_q - cfg.null) / se;
    let (crit, p_val) = match df {
        Some(nu) => {
            let dist = StudentT::new(nu)?;
            let c = dist.isf(0.5 * cfg.alpha);
            let p = (2.0 * dist.sf(t_stat.abs())).clamp(0.0, 1.0);
            (c, p)
        }
        None => {
            let c = norm_isf(0.5 * cfg.alpha);
            let p = erfc(t_stat.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0);
            (c, p)
        }
    };
    let half_w = crit * se;
    let conf_int = ConfInt::new(bar_q - half_w, bar_q + half_w, 1.0 - cfg.alpha)?;

    Ok(RubinScalarResult {
        m,
        pooled_estimate: bar_q,
        within_var: Some(bar_u),
        between_var: Some(b_var),
        total_var: Some(t_var),
        std_error: Some(se),
        lambda: Some(lambda),
        riv,
        fmi: Some(fmi),
        df_old,
        df,
        df_com: cfg.df_com,
        statistic: Some(t_stat),
        p_value: Some(p_val),
        conf_int: Some(conf_int),
        alpha: cfg.alpha,
        null: cfg.null,
        status: InferenceStatus::Ok,
        label,
    })
}

/// Namespace for Rubin (1987), Barnard–Rubin (1999), and $D_1$ / $D_2$ multiple-imputation
/// pooling rules.
#[derive(Debug, Clone, Copy, Default)]
pub struct RubinPool;

impl RubinPool {
    /// Pool $m \ge 2$ scalar point estimates `q` and within-imputation variances `u`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `q.len() < 2`,
    /// [`SoError::DimensionMismatch`] if `u.len() != q.len()`,
    /// [`SoError::NonFiniteInput`] on non-finite inputs, or [`SoError::InvalidInput`] on
    /// negative variances or invalid `cfg`.
    pub fn pool_scalar(q: &[f64], u: &[f64], cfg: &RubinConfig) -> SoResult<RubinScalarResult> {
        pool_scalar_labeled(q, u, cfg, None)
    }

    /// Pool $m \ge 2$ composable [`Estimate`] handles evaluated under `request`.
    ///
    /// If any imputation reports [`InferenceStatus::UnstableDenominator`], variance,
    /// confidence interval, and test fields are withheld (`None`) while preserving the
    /// pooled point estimate $\bar{Q}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `estimates.len() < 2`, or
    /// propagates validation and design errors from [`Estimate::infer`].
    pub fn pool_estimates(
        estimates: &[Estimate],
        request: &InferenceRequest,
        cfg: &RubinConfig,
    ) -> SoResult<RubinScalarResult> {
        cfg.validate()?;
        let m = estimates.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RubinPool::pool_estimates".to_owned(),
                required: 2,
                actual: m,
            });
        }
        let label = Some(estimates[0].label().to_owned());
        let mut qs = Vec::with_capacity(m);
        let mut us = Vec::with_capacity(m);
        let mut any_unstable = false;

        for est in estimates {
            let inf = est.infer(request)?;
            qs.push(inf.estimate);
            match inf.std_error {
                Some(se) if inf.status != InferenceStatus::UnstableDenominator => {
                    us.push(se * se);
                }
                _ => {
                    any_unstable = true;
                }
            }
        }

        if any_unstable {
            let bar_q = NeumaierSum::from_slice(&qs).sum() / (m as f64);
            return Ok(RubinScalarResult {
                m,
                pooled_estimate: bar_q,
                within_var: None,
                between_var: None,
                total_var: None,
                std_error: None,
                lambda: None,
                riv: None,
                fmi: None,
                df_old: None,
                df: None,
                df_com: cfg.df_com,
                statistic: None,
                p_value: None,
                conf_int: None,
                alpha: cfg.alpha,
                null: cfg.null,
                status: InferenceStatus::UnstableDenominator,
                label,
            });
        }

        pool_scalar_labeled(&qs, &us, cfg, label)
    }

    /// Pool $m \ge 2$ parameter vectors `q` and within-imputation covariance matrices `u`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `q.len() < 2`,
    /// [`SoError::DimensionMismatch`] on mismatched lengths or dimensions,
    /// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] on
    /// invalid `cfg`, empty dimension, or negative diagonal variances.
    pub fn pool_multivar(
        q: &[Col<f64>],
        u: &[Mat<f64>],
        names: Option<&[String]>,
        cfg: &RubinConfig,
    ) -> SoResult<RubinMultivarResult> {
        cfg.validate()?;
        let m = q.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RubinPool::pool_multivar".to_owned(),
                required: 2,
                actual: m,
            });
        }
        if u.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "RubinPool::pool_multivar covariances".to_owned(),
                expected: m,
                actual: u.len(),
            });
        }
        let k = q[0].len();
        if k == 0 {
            return Err(SoError::InvalidInput(
                "RubinPool::pool_multivar requires parameter dimension k >= 1".to_owned(),
            ));
        }
        for (l, (ql, ul)) in q.iter().zip(u.iter()).enumerate() {
            if ql.len() != k {
                return Err(SoError::DimensionMismatch {
                    context: format!("RubinPool::pool_multivar q[{l}]"),
                    expected: k,
                    actual: ql.len(),
                });
            }
            if ul.nrows() != k || ul.ncols() != k {
                return Err(SoError::DimensionMismatch {
                    context: format!("RubinPool::pool_multivar u[{l}]"),
                    expected: k,
                    actual: if ul.nrows() != k {
                        ul.nrows()
                    } else {
                        ul.ncols()
                    },
                });
            }
            validate_finite_slice("q", ql.as_slice())?;
            validate_finite_mat("u", ul.as_ref())?;
        }

        let resolved_names: Vec<String> = match names {
            Some(ns) => {
                if ns.len() != k {
                    return Err(SoError::DimensionMismatch {
                        context: "RubinPool::pool_multivar names".to_owned(),
                        expected: k,
                        actual: ns.len(),
                    });
                }
                ns.to_vec()
            }
            None => (0..k).map(|j| format!("param_{j}")).collect(),
        };

        let mf = m as f64;
        let mut q_bar_vec = vec![0.0_f64; k];
        for (j, slot) in q_bar_vec.iter_mut().enumerate() {
            let mut sum = NeumaierSum::new();
            for ql in q {
                sum.add(ql[j]);
            }
            *slot = sum.sum() / mf;
        }
        let pooled_estimate = Col::from_fn(k, |i| q_bar_vec[i]);

        let mut within_cov = Mat::<f64>::zeros(k, k);
        for i in 0..k {
            for j in i..k {
                let mut sum = NeumaierSum::new();
                for ul in u {
                    sum.add(ul[(i, j)].midpoint(ul[(j, i)]));
                }
                let val = sum.sum() / mf;
                within_cov[(i, j)] = val;
                within_cov[(j, i)] = val;
            }
        }
        symmetrize(&mut within_cov)?;

        let mut between_cov = Mat::<f64>::zeros(k, k);
        for i in 0..k {
            for j in i..k {
                let mut sum = NeumaierSum::new();
                for ql in q {
                    sum.add((ql[i] - q_bar_vec[i]) * (ql[j] - q_bar_vec[j]));
                }
                let val = sum.sum() / (mf - 1.0);
                between_cov[(i, j)] = val;
                between_cov[(j, i)] = val;
            }
        }
        symmetrize(&mut between_cov)?;

        let b_scale = 1.0 + 1.0 / mf;
        let mut total_cov = Mat::<f64>::zeros(k, k);
        for i in 0..k {
            for j in i..k {
                let val = within_cov[(i, j)] + b_scale * between_cov[(i, j)];
                total_cov[(i, j)] = val;
                total_cov[(j, i)] = val;
            }
        }
        symmetrize(&mut total_cov)?;

        let mut coords = Vec::with_capacity(k);
        let mut q_j = vec![0.0_f64; m];
        let mut u_j = vec![0.0_f64; m];
        for j in 0..k {
            for (l, (ql, ul)) in q.iter().zip(u.iter()).enumerate() {
                q_j[l] = ql[j];
                u_j[l] = ul[(j, j)];
            }
            coords.push(pool_scalar_labeled(
                &q_j,
                &u_j,
                cfg,
                Some(resolved_names[j].clone()),
            )?);
        }

        Ok(RubinMultivarResult {
            m,
            dim: k,
            names: resolved_names,
            pooled_estimate,
            within_cov,
            between_cov,
            total_cov,
            coords,
            alpha: cfg.alpha,
            df_com: cfg.df_com,
        })
    }

    /// Pool $m \ge 2$ composable [`EstimateVec`] handles using the requested variance design
    /// and two-way PSD policy.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `estimates.len() < 2`,
    /// [`SoError::DimensionMismatch`] if parameter counts differ across imputations, or
    /// propagates errors from [`EstimateVec::vcov_with_policy`] and [`Self::pool_multivar`].
    pub fn pool_estimate_vecs(
        estimates: &[EstimateVec],
        vcov: InferenceVcov,
        psd_policy: TwoWayPsdPolicy,
        cfg: &RubinConfig,
    ) -> SoResult<RubinMultivarResult> {
        let m = estimates.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RubinPool::pool_estimate_vecs".to_owned(),
                required: 2,
                actual: m,
            });
        }
        let k = estimates[0].len();
        let names = estimates[0].names().to_vec();
        let mut qs = Vec::with_capacity(m);
        let mut us = Vec::with_capacity(m);

        for (l, ev) in estimates.iter().enumerate() {
            if ev.len() != k {
                return Err(SoError::DimensionMismatch {
                    context: format!("RubinPool::pool_estimate_vecs[{l}]"),
                    expected: k,
                    actual: ev.len(),
                });
            }
            let vals = ev.values();
            qs.push(Col::from_fn(k, |i| vals[i]));
            let rep = ev.vcov_with_policy(vcov, psd_policy)?;
            us.push(rep.vcov);
        }

        Self::pool_multivar(&qs, &us, Some(&names), cfg)
    }

    /// Direct multivariate $D_1$ pooled Wald test of $H_0: Q = \text{null}$ across $m \ge 2$
    /// imputation vectors and within-imputation covariance matrices.
    ///
    /// # Errors
    ///
    /// Propagates validation and linear-algebra errors from [`Self::pool_multivar`] and
    /// [`RubinMultivarResult::test_d1`].
    pub fn pool_d1(
        q: &[Col<f64>],
        u: &[Mat<f64>],
        null: &[f64],
        cfg: &RubinConfig,
    ) -> SoResult<RubinWaldResult> {
        let pooled = Self::pool_multivar(q, u, None, cfg)?;
        pooled.test_d1(null)
    }

    /// Li–Meng–Raghunathan–Rubin (1991) $D_2$ pooled test combining $m \ge 2$ scalar
    /// $\chi^2_k$ Wald statistics `d_stats` across imputations.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `d_stats.len() < 2`,
    /// [`SoError::InvalidInput`] if `k == 0` or any `d_stats[l] < 0`, or
    /// [`SoError::NonFiniteInput`] on non-finite statistics.
    pub fn pool_d2(d_stats: &[f64], k: usize) -> SoResult<RubinWaldResult> {
        let m = d_stats.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RubinPool::pool_d2".to_owned(),
                required: 2,
                actual: m,
            });
        }
        if k == 0 {
            return Err(SoError::InvalidInput(
                "RubinPool::pool_d2 requires df k >= 1".to_owned(),
            ));
        }
        validate_finite_slice("d_stats", d_stats)?;
        for (idx, &d) in d_stats.iter().enumerate() {
            if d < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "RubinPool::pool_d2 requires non-negative Wald statistics, got {d} at index {idx}"
                )));
            }
        }

        let mf = m as f64;
        let kf = k as f64;
        let s: Vec<f64> = d_stats.iter().map(|&d| d.sqrt()).collect();
        let s_bar = NeumaierSum::from_slice(&s).sum() / mf;
        let d_bar = NeumaierSum::from_slice(d_stats).sum() / mf;

        let mut s_ss = NeumaierSum::new();
        for &sl in &s {
            let diff = sl - s_bar;
            s_ss.add(diff * diff);
        }
        let r2 = (1.0 + 1.0 / mf) * s_ss.sum() / (mf - 1.0);
        let d2 = ((d_bar / kf - ((mf + 1.0) / (mf - 1.0)) * r2) / (1.0 + r2)).max(0.0);
        let w2 = if r2 == 0.0 {
            None
        } else {
            let term = 1.0 + 1.0 / r2;
            let val = kf.powf(-3.0 / mf) * (mf - 1.0) * term * term;
            val.is_finite().then_some(val)
        };

        let p_value = if d2 <= 0.0 {
            1.0
        } else {
            match w2 {
                Some(df2) => FisherF::new(kf, df2)?.sf(d2).clamp(0.0, 1.0),
                None => ChiSquared::new(kf)?.sf(kf * d2).clamp(0.0, 1.0),
            }
        };

        Ok(RubinWaldResult {
            method: "D2".to_owned(),
            statistic: d2,
            df1: kf,
            df2: w2,
            p_value,
            riv: r2,
            m,
        })
    }

    /// Pool joint Wald $\chi^2_k$ statistics from $m \ge 2$ [`EstimateVec`] handles via $D_2$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `estimates.len() < 2`,
    /// [`SoError::NumericalInstability`] if any imputation has an unstable denominator,
    /// or propagates errors from [`EstimateVec::joint_wald`] and [`Self::pool_d2`].
    pub fn pool_d2_estimate_vecs(
        estimates: &[EstimateVec],
        null: &[f64],
        vcov: InferenceVcov,
        alpha: f64,
    ) -> SoResult<RubinWaldResult> {
        let m = estimates.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "RubinPool::pool_d2_estimate_vecs".to_owned(),
                required: 2,
                actual: m,
            });
        }
        let k = estimates[0].len();
        let req = InferenceRequest::new(vcov).with_alpha(alpha);
        let mut d_stats = Vec::with_capacity(m);
        for (l, ev) in estimates.iter().enumerate() {
            let wald = ev.joint_wald(&req, Some(null))?;
            let stat = wald.statistic.ok_or_else(|| {
                SoError::NumericalInstability(format!(
                    "RubinPool::pool_d2_estimate_vecs: imputation {l} returned non-Ok Wald status ({:?})",
                    wald.status
                ))
            })?;
            d_stats.push(stat);
        }
        Self::pool_d2(&d_stats, k)
    }
}
