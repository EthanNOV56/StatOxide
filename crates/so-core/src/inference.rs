//! Unified statistical inference result contracts shared across all StatOxide domains.
//!
//! Hypothesis tests, regression estimators, panel/econometric models, time-series models,
//! survival estimators, causal estimators, and Bayesian summaries expose a consistent,
//! serializable set of core inference types defined here.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::data::WeightKind;
use crate::error::{SoError, SoResult};

/// Alternative hypothesis direction for statistical significance tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Alternative {
    /// Two-sided alternative (`H1: theta != theta_0`).
    #[default]
    TwoSided,
    /// Left-tailed alternative (`H1: theta < theta_0`).
    Less,
    /// Right-tailed alternative (`H1: theta > theta_0`).
    Greater,
}

impl fmt::Display for Alternative {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TwoSided => f.write_str("two-sided"),
            Self::Less => f.write_str("less"),
            Self::Greater => f.write_str("greater"),
        }
    }
}

/// Confidence or credible interval with explicit coverage level.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConfInt {
    /// Lower interval endpoint.
    pub lower: f64,
    /// Upper interval endpoint.
    pub upper: f64,
    /// Nominal coverage level in `(0, 1)` (e.g. `0.95` for a 95% interval).
    pub level: f64,
}

impl ConfInt {
    /// Construct a validated confidence interval.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `lower`, `upper`, or `level` is non-finite,
    /// or [`SoError::InvalidInput`] if `lower > upper` or `level` is not in `(0, 1)`.
    pub fn new(lower: f64, upper: f64, level: f64) -> SoResult<Self> {
        if !lower.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "lower".to_owned(),
                index: 0,
            });
        }
        if !upper.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "upper".to_owned(),
                index: 0,
            });
        }
        if !level.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "level".to_owned(),
                index: 0,
            });
        }
        if lower > upper {
            return Err(SoError::InvalidInput(format!(
                "confidence interval requires lower <= upper, got [{lower}, {upper}]"
            )));
        }
        if level <= 0.0 || level >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "confidence level must lie strictly in (0, 1), got {level}"
            )));
        }
        Ok(Self {
            lower,
            upper,
            level,
        })
    }

    /// Return `true` if `x` is finite and lies inside `[lower, upper]`.
    #[inline]
    pub fn contains(&self, x: f64) -> bool {
        x.is_finite() && (self.lower..=self.upper).contains(&x)
    }

    /// Return the interval width `upper - lower`.
    #[inline]
    pub fn width(&self) -> f64 {
        self.upper - self.lower
    }
}

/// Standardized result of a statistical hypothesis test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HypothesisTest {
    /// Human-readable name of the test (e.g. `"Welch two-sample t-test"`).
    pub test_name: String,
    /// Observed test statistic.
    pub statistic: f64,
    /// Computed p-value in `[0, 1]`.
    pub p_value: f64,
    /// Degrees of freedom, when applicable (may be fractional, e.g. Welch-Satterthwaite).
    pub df: Option<f64>,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
    /// Optional point estimate associated with the test.
    pub estimate: Option<f64>,
    /// Optional hypothesized null value.
    pub null_value: Option<f64>,
    /// Optional confidence interval for the target estimand.
    pub conf_int: Option<ConfInt>,
}

impl HypothesisTest {
    /// Return `true` if the null hypothesis is rejected at significance level `alpha` (`p < alpha`).
    ///
    /// Returns `false` if `p_value` or `alpha` is non-finite or `alpha` is outside `(0, 1]`.
    #[inline]
    pub fn rejects_at(&self, alpha: f64) -> bool {
        self.p_value.is_finite()
            && alpha.is_finite()
            && alpha > 0.0
            && alpha <= 1.0
            && self.p_value < alpha
    }
}

impl fmt::Display for HypothesisTest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: statistic = {:.4}, p-value = {}",
            self.test_name,
            self.statistic,
            format_p_value(self.p_value)
        )?;
        if let Some(df) = self.df {
            write!(f, ", df = {df:.4}")?;
        }
        write!(f, " ({})", self.alternative)?;
        if let Some(ci) = self.conf_int {
            write!(
                f,
                ", {:.1}% CI = [{:.4}, {:.4}]",
                ci.level * 100.0,
                ci.lower,
                ci.upper
            )?;
        }
        Ok(())
    }
}

/// Lag kernel used by heteroskedasticity- and autocorrelation-consistent (HAC) estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HacKernel {
    /// Bartlett / Newey-West triangular kernel.
    #[default]
    Bartlett,
    /// Parzen piecewise-cubic kernel.
    Parzen,
    /// Andrews quadratic spectral kernel.
    QuadraticSpectral,
}

impl fmt::Display for HacKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bartlett => f.write_str("Bartlett"),
            Self::Parzen => f.write_str("Parzen"),
            Self::QuadraticSpectral => f.write_str("Quadratic Spectral"),
        }
    }
}

/// Covariance matrix estimator specification shared across regression, panel, and causal models.
#[allow(
    clippy::upper_case_acronyms,
    reason = "Preserve standard econometric acronyms (HC0–HC4, HAC) in the public API"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VcovKind {
    /// Classical spherical / homoskedastic covariance estimator.
    #[default]
    Homoskedastic,
    /// White (1980) heteroskedasticity-consistent covariance estimator (`HC0`).
    HC0,
    /// Degree-of-freedom adjusted `HC1` covariance estimator.
    HC1,
    /// Leverage-adjusted `HC2` covariance estimator.
    HC2,
    /// MacKinnon-White jackknife-like `HC3` covariance estimator.
    HC3,
    /// Cribari-Neto high-leverage `HC4` covariance estimator.
    HC4,
    /// Heteroskedasticity- and autocorrelation-consistent (Newey-West / Andrews) estimator.
    HAC {
        /// Lag weighting kernel.
        kernel: HacKernel,
        /// Explicit lag truncation bandwidth, or `None` for automatic plug-in selection.
        lags: Option<usize>,
        /// Apply finite-sample `n / df_resid` degrees-of-freedom correction (default `false`).
        #[serde(default)]
        small_sample_correction: bool,
    },
    /// Cluster-robust sandwich covariance estimator.
    Clustered {
        /// Number of clusters (`G`).
        groups: usize,
        /// Apply finite-sample `G / (G - 1)` degrees-of-freedom correction.
        small_sample_correction: bool,
    },
    /// Driscoll-Kraay panel covariance robust to cross-sectional and serial dependence.
    DriscollKraay {
        /// Explicit lag truncation bandwidth, or `None` for automatic selection.
        lags: Option<usize>,
    },
    /// Deterministic bootstrap covariance estimator.
    Bootstrap {
        /// Number of bootstrap replications.
        n_boot: usize,
        /// Deterministic 64-bit RNG seed.
        seed: u64,
    },
}

impl VcovKind {
    /// Construct an unadjusted HAC covariance specification (`small_sample_correction = false`).
    #[inline]
    #[must_use]
    pub const fn hac(kernel: HacKernel, lags: Option<usize>) -> Self {
        Self::HAC {
            kernel,
            lags,
            small_sample_correction: false,
        }
    }

    /// Construct a HAC covariance specification with explicit finite-sample `n / df_resid` scaling.
    #[inline]
    #[must_use]
    pub const fn hac_with_correction(
        kernel: HacKernel,
        lags: Option<usize>,
        small_sample_correction: bool,
    ) -> Self {
        Self::HAC {
            kernel,
            lags,
            small_sample_correction,
        }
    }
}

impl fmt::Display for VcovKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Homoskedastic => f.write_str("Homoskedastic"),
            Self::HC0 => f.write_str("HC0"),
            Self::HC1 => f.write_str("HC1"),
            Self::HC2 => f.write_str("HC2"),
            Self::HC3 => f.write_str("HC3"),
            Self::HC4 => f.write_str("HC4"),
            Self::HAC {
                kernel,
                lags,
                small_sample_correction,
            } => match (lags, small_sample_correction) {
                (Some(l), false) => write!(f, "HAC ({kernel}, lags={l})"),
                (Some(l), true) => write!(f, "HAC ({kernel}, lags={l}, ssc=true)"),
                (None, false) => write!(f, "HAC ({kernel}, auto lags)"),
                (None, true) => write!(f, "HAC ({kernel}, auto lags, ssc=true)"),
            },
            Self::Clustered {
                groups,
                small_sample_correction,
            } => write!(
                f,
                "Clustered (groups={groups}, ssc={small_sample_correction})"
            ),
            Self::DriscollKraay { lags } => match lags {
                Some(l) => write!(f, "Driscoll-Kraay (lags={l})"),
                None => f.write_str("Driscoll-Kraay (auto lags)"),
            },
            Self::Bootstrap { n_boot, seed } => {
                write!(f, "Bootstrap (B={n_boot}, seed={seed})")
            }
        }
    }
}

/// Single estimated parameter row in a model summary table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoefficientRow {
    /// Term or parameter name (e.g. `"(Intercept)"`, `"x1"`).
    pub name: String,
    /// Point estimate.
    pub estimate: f64,
    /// Estimated standard error.
    pub std_error: f64,
    /// Test statistic (`t` or `z`).
    pub statistic: f64,
    /// Two-sided or model-specified p-value.
    pub p_value: f64,
    /// Confidence interval for the parameter.
    pub conf_int: ConfInt,
}

/// Common model-fit diagnostics and information criteria.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FitDiagnostics {
    /// Number of observations used in estimation.
    pub n_obs: usize,
    /// Model degrees of freedom (effective number of estimated parameters excluding intercept where standard).
    pub df_model: f64,
    /// Residual degrees of freedom.
    pub df_resid: f64,
    /// Maximized log-likelihood, when defined.
    pub log_likelihood: Option<f64>,
    /// Akaike Information Criterion (`AIC`), when defined.
    pub aic: Option<f64>,
    /// Bayesian Information Criterion (`BIC`), when defined.
    pub bic: Option<f64>,
    /// Coefficient of determination (`R^2`), when defined.
    pub r_squared: Option<f64>,
    /// Adjusted coefficient of determination, when defined.
    pub adj_r_squared: Option<f64>,
    /// Whether the estimator converged cleanly (`true` for closed-form solvers).
    pub converged: bool,
    /// Number of solver iterations executed (`0` or `1` for direct solvers).
    pub iterations: usize,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Raw input observation count prior to [`crate::MissingPolicy::Omit`], when recorded.
    #[serde(default)]
    pub n_raw: Option<usize>,
    /// Active observation count (`w_i > 0` after omission/singleton pruning), when recorded.
    #[serde(default)]
    pub n_active: Option<usize>,
    /// Effective degrees-of-freedom sample size (`N_f` for frequency weights, `n_active` otherwise), when recorded.
    #[serde(default)]
    pub n_eff: Option<f64>,
}

/// Structured, printable, and serializable model estimation summary table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummaryTable {
    /// Table heading (e.g. `"OLS Regression Results"`).
    pub title: String,
    /// Ordered key-value model metadata pairs (e.g. `("Observations", "250")`).
    pub metadata: Vec<(String, String)>,
    /// Estimated parameter rows.
    pub rows: Vec<CoefficientRow>,
    /// Footnotes (covariance type, convergence notes, dropped collinear terms).
    pub notes: Vec<String>,
}

impl SummaryTable {
    /// Create an empty summary table with the given title.
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            metadata: Vec::new(),
            rows: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// Render the summary table as GitHub-Flavored Markdown without writing to stdout.
    pub fn to_markdown(&self) -> String {
        let mut lines = vec![format!("### {}", self.title)];

        if !self.metadata.is_empty() {
            lines.push(String::new());
            lines.push("| Metric | Value |".to_owned());
            lines.push("| :--- | :--- |".to_owned());
            for (key, value) in &self.metadata {
                lines.push(format!(
                    "| {} | {} |",
                    escape_md_cell(key),
                    escape_md_cell(value)
                ));
            }
        }

        if !self.rows.is_empty() {
            let (ci_lo_hdr, ci_hi_hdr) = ci_headers(&self.rows);
            lines.push(String::new());
            lines.push(format!(
                "| Term | Estimate | Std. Error | Statistic | p-value | {ci_lo_hdr} | {ci_hi_hdr} |"
            ));
            lines.push("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |".to_owned());
            for row in &self.rows {
                lines.push(format!(
                    "| {} | {:.4} | {:.4} | {:.4} | {} | {:.4} | {:.4} |",
                    escape_md_cell(&row.name),
                    row.estimate,
                    row.std_error,
                    row.statistic,
                    format_p_value(row.p_value),
                    row.conf_int.lower,
                    row.conf_int.upper,
                ));
            }
        }

        if !self.notes.is_empty() {
            lines.push(String::new());
            lines.push("Notes:".to_owned());
            for note in &self.notes {
                lines.push(format!("- {note}"));
            }
        }

        lines.join("\n")
    }
}

impl fmt::Display for SummaryTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (ci_lo_hdr, ci_hi_hdr) = ci_headers(&self.rows);
        let headers = [
            "Term",
            "Estimate",
            "Std. Error",
            "Statistic",
            "p-value",
            ci_lo_hdr.as_str(),
            ci_hi_hdr.as_str(),
        ];

        let formatted_rows: Vec<[String; 7]> = self
            .rows
            .iter()
            .map(|r| {
                [
                    r.name.clone(),
                    format!("{:.4}", r.estimate),
                    format!("{:.4}", r.std_error),
                    format!("{:.4}", r.statistic),
                    format_p_value(r.p_value),
                    format!("{:.4}", r.conf_int.lower),
                    format!("{:.4}", r.conf_int.upper),
                ]
            })
            .collect();

        let mut widths = headers.map(str::len);
        for row in &formatted_rows {
            for (col, cell) in row.iter().enumerate() {
                widths[col] = widths[col].max(cell.len());
            }
        }

        let table_width = widths.iter().sum::<usize>() + 2 * (widths.len() - 1);
        let rule_width = table_width.max(self.title.len()).max(40);
        let heavy_rule = "=".repeat(rule_width);
        let light_rule = "-".repeat(rule_width);

        writeln!(f, "{}", self.title)?;
        writeln!(f, "{heavy_rule}")?;

        if !self.metadata.is_empty() {
            let key_w = self
                .metadata
                .iter()
                .map(|(k, _)| k.len())
                .max()
                .unwrap_or(0);
            for (k, v) in &self.metadata {
                writeln!(f, "{k:<key_w$}: {v}")?;
            }
            writeln!(f, "{light_rule}")?;
        }

        if !formatted_rows.is_empty() {
            writeln!(
                f,
                "{:<w0$}  {:>w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {:>w6$}",
                headers[0],
                headers[1],
                headers[2],
                headers[3],
                headers[4],
                headers[5],
                headers[6],
                w0 = widths[0],
                w1 = widths[1],
                w2 = widths[2],
                w3 = widths[3],
                w4 = widths[4],
                w5 = widths[5],
                w6 = widths[6],
            )?;
            writeln!(f, "{light_rule}")?;
            for row in &formatted_rows {
                writeln!(
                    f,
                    "{:<w0$}  {:>w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {:>w6$}",
                    row[0],
                    row[1],
                    row[2],
                    row[3],
                    row[4],
                    row[5],
                    row[6],
                    w0 = widths[0],
                    w1 = widths[1],
                    w2 = widths[2],
                    w3 = widths[3],
                    w4 = widths[4],
                    w5 = widths[5],
                    w6 = widths[6],
                )?;
            }
        }

        write!(f, "{heavy_rule}")?;
        if !self.notes.is_empty() {
            writeln!(f)?;
            writeln!(f, "Notes:")?;
            for (idx, note) in self.notes.iter().enumerate() {
                if idx + 1 == self.notes.len() {
                    write!(f, "  - {note}")?;
                } else {
                    writeln!(f, "  - {note}")?;
                }
            }
        }
        Ok(())
    }
}

fn format_p_value(p: f64) -> String {
    if !p.is_finite() {
        format!("{p}")
    } else if p > 0.0 && p < 1e-4 {
        format!("{p:.3e}")
    } else {
        format!("{p:.4}")
    }
}

fn ci_headers(rows: &[CoefficientRow]) -> (String, String) {
    match rows.first() {
        Some(row)
            if row.conf_int.level.is_finite()
                && row.conf_int.level > 0.0
                && row.conf_int.level < 1.0 =>
        {
            let alpha = 1.0 - row.conf_int.level;
            let lo = alpha * 0.5;
            let hi = 1.0 - lo;
            (format!("[{lo:.3}"), format!("{hi:.3}]"))
        }
        _ => ("CI Lower".to_owned(), "CI Upper".to_owned()),
    }
}

fn escape_md_cell(text: &str) -> String {
    text.replace('|', "\\|")
}
