//! Multi-model publication tables ([`ModelTable`] / [`etable`]) and the narrow [`TabularFit`]
//! extraction trait for StatOxide.
//!
//! Designed around zero workspace dependencies inside `so-core`, [`ModelTable`] aligns parameter
//! rows across heterogeneous fitted models by canonical parameter name, formats point estimates,
//! significance stars, uncertainty sub-rows, absorbed fixed-effects indicators, and
//! [`FitDiagnostics`] footer metrics, and renders deterministic, properly escaped output in five
//! formats: [`TableFormat::Console`], [`TableFormat::Markdown`], [`TableFormat::Latex`],
//! [`TableFormat::Html`], and [`TableFormat::Typst`].

use std::fmt::{self, Write as _};

use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};

use crate::error::{SoError, SoResult};
use crate::inference::{CoefficientRow, FitDiagnostics, VcovKind};

/// Maximum decimal digits permitted in [`ModelTable::with_digits`].
const MAX_TABLE_DIGITS: usize = 15;

/// Narrow caller-first extraction trait implemented by fitted models for multi-model comparison
/// tables ([`ModelTable`] / [`etable`]).
pub trait TabularFit {
    /// Short model column header label (e.g. `"OLS"`, `"FE-OLS"`, `"Logit"`).
    fn model_label(&self) -> String;

    /// Optional dependent variable / outcome name shown above the model column.
    fn outcome_name(&self) -> Option<String> {
        None
    }

    /// Canonical estimated parameter rows (`name`, `estimate`, `std_error`, `statistic`, `p_value`,
    /// `conf_int`).
    fn coefficient_rows(&self) -> Vec<CoefficientRow>;

    /// Covariance estimator backing the reported standard errors and test statistics.
    fn vcov_kind(&self) -> VcovKind;

    /// Canonical model-fit diagnostics and sample counts.
    fn fit_diagnostics(&self) -> FitDiagnostics;

    /// Absorbed high-dimensional fixed effects as `(dimension_name, n_groups)` pairs.
    fn absorbed_fixed_effects(&self) -> Vec<(String, usize)> {
        Vec::new()
    }

    /// Additional domain-specific goodness-of-fit metrics (e.g. `"Within R2"`, `"Pseudo R2"`,
    /// `"First-Stage F"`, `"Concordance"`).
    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        Vec::new()
    }
}

/// Owned, serializable snapshot of a single fitted model column inside [`ModelTable`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelColumn {
    /// Column header label (e.g. `"(1)"` or `"OLS"`).
    pub label: String,
    /// Optional outcome / response variable name.
    pub outcome_name: Option<String>,
    /// Parameter estimate rows in model order.
    pub coefficients: Vec<CoefficientRow>,
    /// Active covariance estimator.
    pub vcov_kind: VcovKind,
    /// Fit diagnostics and sample-size metadata.
    pub diagnostics: FitDiagnostics,
    /// Absorbed fixed-effects dimensions as `(name, n_groups)`.
    #[serde(default)]
    pub absorbed_fixed_effects: Vec<(String, usize)>,
    /// Additional domain goodness-of-fit metrics as `(label, value)`.
    #[serde(default)]
    pub extra_gof_metrics: Vec<(String, f64)>,
}

impl ModelColumn {
    /// Snapshot any [`TabularFit`] implementation into an owned [`ModelColumn`].
    pub fn from_fit<M: TabularFit + ?Sized>(fit: &M) -> Self {
        Self {
            label: fit.model_label(),
            outcome_name: fit.outcome_name(),
            coefficients: fit.coefficient_rows(),
            vcov_kind: fit.vcov_kind(),
            diagnostics: fit.fit_diagnostics(),
            absorbed_fixed_effects: fit.absorbed_fixed_effects(),
            extra_gof_metrics: fit.extra_gof_metrics(),
        }
    }

    /// Override the display header label for this model column.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }
}

impl TabularFit for ModelColumn {
    fn model_label(&self) -> String {
        self.label.clone()
    }

    fn outcome_name(&self) -> Option<String> {
        self.outcome_name.clone()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        self.coefficients.clone()
    }

    fn vcov_kind(&self) -> VcovKind {
        self.vcov_kind
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.diagnostics.clone()
    }

    fn absorbed_fixed_effects(&self) -> Vec<(String, usize)> {
        self.absorbed_fixed_effects.clone()
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        self.extra_gof_metrics.clone()
    }
}

/// Output format for [`ModelTable::render`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TableFormat {
    /// Plain-text aligned terminal table with `=` / `-` rules.
    #[default]
    Console,
    /// GitHub-Flavored Markdown pipe table with escaped cell content.
    Markdown,
    /// LaTeX `booktabs` table (`\toprule`, `\midrule`, `\bottomrule`) with full TeX escaping.
    Latex,
    /// Semantic XSS-safe HTML `<table>` without inline scripts.
    Html,
    /// Typst `#table(...)` markup with escaped content blocks.
    Typst,
}

/// Significance star threshold preset for [`ModelTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StarPreset {
    /// R `stats` convention: `***` `< 0.001`, `**` `< 0.01`, `*` `< 0.05`, `.` `< 0.10`.
    #[default]
    RStats,
    /// Econometrics convention (`fixest` / Stata): `***` `< 0.01`, `**` `< 0.05`, `*` `< 0.10`.
    Econometrics,
    /// Do not append significance stars or a star legend.
    None,
}

impl StarPreset {
    /// Return the significance marker for `p_value` (empty string for non-finite or negative inputs).
    #[inline]
    #[must_use]
    pub fn stars_for(self, p_value: f64) -> &'static str {
        if !p_value.is_finite() || p_value < 0.0 {
            return "";
        }
        match self {
            Self::RStats => {
                if p_value < 0.001 {
                    "***"
                } else if p_value < 0.01 {
                    "**"
                } else if p_value < 0.05 {
                    "*"
                } else if p_value < 0.10 {
                    "."
                } else {
                    ""
                }
            }
            Self::Econometrics => {
                if p_value < 0.01 {
                    "***"
                } else if p_value < 0.05 {
                    "**"
                } else if p_value < 0.10 {
                    "*"
                } else {
                    ""
                }
            }
            Self::None => "",
        }
    }

    /// Plain-text significance legend for table footnotes, or `None` for [`StarPreset::None`].
    #[inline]
    #[must_use]
    pub fn legend(self) -> Option<&'static str> {
        match self {
            Self::RStats => {
                Some("Signif. codes: *** p < 0.001, ** p < 0.01, * p < 0.05, . p < 0.10")
            }
            Self::Econometrics => Some("Signif. codes: *** p < 0.01, ** p < 0.05, * p < 0.10"),
            Self::None => None,
        }
    }

    /// GFM-safe significance legend wrapping star tokens in inline code spans so asterisks never
    /// trigger Markdown emphasis.
    #[inline]
    #[must_use]
    fn markdown_legend(self) -> Option<&'static str> {
        match self {
            Self::RStats => {
                Some("Signif. codes: `***` p < 0.001, `**` p < 0.01, `*` p < 0.05, `.` p < 0.10")
            }
            Self::Econometrics => {
                Some("Signif. codes: `***` p < 0.01, `**` p < 0.05, `*` p < 0.10")
            }
            Self::None => None,
        }
    }
}

/// Uncertainty metric displayed on the sub-row beneath each point estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UncertaintyDisplay {
    /// Standard error in parentheses: `(0.1234)`.
    #[default]
    StdError,
    /// Test statistic (`t` or `z`) in square brackets: `[2.3456]`.
    Statistic,
    /// Confidence interval in square brackets: `[0.1234, 0.5678]`.
    ConfInt,
    /// p-value in parentheses: `(p=0.0123)`.
    PValue,
}

impl UncertaintyDisplay {
    /// Short human-readable footnote explaining the uncertainty sub-row format.
    #[inline]
    #[must_use]
    pub fn legend(self) -> &'static str {
        match self {
            Self::StdError => "Standard errors in parentheses.",
            Self::Statistic => "Test statistics in square brackets.",
            Self::ConfInt => "Confidence intervals in square brackets.",
            Self::PValue => "p-values in parentheses.",
        }
    }
}

/// Ordering rule for intercept terms (`"(Intercept)"` / `"Intercept"`) in aligned tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterceptPosition {
    /// Place intercept row(s) first (default).
    #[default]
    First,
    /// Place intercept row(s) last.
    Last,
    /// Preserve first-seen order across input models.
    AsSeen,
}

/// Display style for absorbed fixed-effects rows in [`ModelTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixedEffectsDisplay {
    /// Show `"Yes"` / `"No"` indicators (default).
    #[default]
    Check,
    /// Show `"Yes (G)"` with group count when absorbed, `"No"` otherwise.
    Count,
}

/// Side-by-side multi-model publication table (`etable`) aligning coefficients, absorbed fixed
/// effects, and [`FitDiagnostics`] across one or more models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelTable {
    title: Option<String>,
    columns: Vec<ModelColumn>,
    digits: usize,
    stars: StarPreset,
    uncertainty: UncertaintyDisplay,
    intercept_position: InterceptPosition,
    fe_display: FixedEffectsDisplay,
    keep: Vec<String>,
    drop: Vec<String>,
    rename: IndexMap<String, String>,
    notes: Vec<String>,
}

/// Convenience constructor for [`ModelTable::from_fits`], matching `fixest::etable`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `models` is empty.
pub fn etable(models: &[&dyn TabularFit]) -> SoResult<ModelTable> {
    ModelTable::from_fits(models)
}

impl ModelTable {
    /// Construct a [`ModelTable`] from one or more [`TabularFit`] model references.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `models` is empty.
    pub fn from_fits(models: &[&dyn TabularFit]) -> SoResult<Self> {
        if models.is_empty() {
            return Err(SoError::InvalidInput(
                "ModelTable requires at least one fitted model".to_owned(),
            ));
        }
        let columns = models.iter().map(|&m| ModelColumn::from_fit(m)).collect();
        Self::from_columns(columns)
    }

    /// Construct a [`ModelTable`] from one or more owned [`ModelColumn`] snapshots.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `columns` is empty.
    pub fn from_columns(columns: Vec<ModelColumn>) -> SoResult<Self> {
        if columns.is_empty() {
            return Err(SoError::InvalidInput(
                "ModelTable requires at least one model column".to_owned(),
            ));
        }
        Ok(Self {
            title: None,
            columns,
            digits: 4,
            stars: StarPreset::default(),
            uncertainty: UncertaintyDisplay::default(),
            intercept_position: InterceptPosition::default(),
            fe_display: FixedEffectsDisplay::default(),
            keep: Vec::new(),
            drop: Vec::new(),
            rename: IndexMap::new(),
            notes: Vec::new(),
        })
    }

    /// Set an optional table title / caption.
    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Override display header names for every model column.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `names.len() != self.columns.len()`.
    pub fn with_model_names(mut self, names: &[&str]) -> SoResult<Self> {
        if names.len() != self.columns.len() {
            return Err(SoError::DimensionMismatch {
                context: "ModelTable::with_model_names".to_owned(),
                expected: self.columns.len(),
                actual: names.len(),
            });
        }
        for (col, &name) in self.columns.iter_mut().zip(names.iter()) {
            col.label = name.to_owned();
        }
        Ok(self)
    }

    /// Set the number of decimal digits for formatted floating-point numbers (`0..=15`, default `4`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `digits > 15`.
    pub fn with_digits(mut self, digits: usize) -> SoResult<Self> {
        if digits > MAX_TABLE_DIGITS {
            return Err(SoError::InvalidInput(format!(
                "ModelTable digits must be <= {MAX_TABLE_DIGITS}, got {digits}"
            )));
        }
        self.digits = digits;
        Ok(self)
    }

    /// Configure the significance-star threshold preset.
    #[must_use]
    pub fn with_stars(mut self, stars: StarPreset) -> Self {
        self.stars = stars;
        self
    }

    /// Configure the uncertainty sub-row display style.
    #[must_use]
    pub fn with_uncertainty(mut self, uncertainty: UncertaintyDisplay) -> Self {
        self.uncertainty = uncertainty;
        self
    }

    /// Configure where intercept rows appear in the aligned coefficient block.
    #[must_use]
    pub fn with_intercept_position(mut self, position: InterceptPosition) -> Self {
        self.intercept_position = position;
        self
    }

    /// Configure how absorbed fixed effects are displayed (`"Yes"` vs `"Yes (G)"`).
    #[must_use]
    pub fn with_fe_display(mut self, display: FixedEffectsDisplay) -> Self {
        self.fe_display = display;
        self
    }

    /// Restrict displayed coefficient rows to canonical names in `names`.
    #[must_use]
    pub fn with_keep<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.keep = names.into_iter().map(Into::into).collect();
        self
    }

    /// Exclude coefficient rows whose canonical names appear in `names`.
    #[must_use]
    pub fn with_drop<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.drop = names.into_iter().map(Into::into).collect();
        self
    }

    /// Supply display-label renames mapping canonical parameter names to presentation labels.
    #[must_use]
    pub fn with_rename<K: Into<String>, V: Into<String>>(
        mut self,
        renames: impl IntoIterator<Item = (K, V)>,
    ) -> Self {
        self.rename = renames
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        self
    }

    /// Append a custom footnote rendered below the table.
    #[must_use]
    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    /// Borrow the underlying model columns in table order.
    #[must_use]
    pub fn columns(&self) -> &[ModelColumn] {
        &self.columns
    }

    /// Compute the deterministically ordered canonical parameter names after applying
    /// `keep`, `drop`, and `intercept_position`.
    #[must_use]
    pub fn aligned_param_names(&self) -> Vec<String> {
        let mut union: IndexSet<String> = IndexSet::new();
        for col in &self.columns {
            for row in &col.coefficients {
                union.insert(row.name.clone());
            }
        }

        let keep_set: IndexSet<&str> = self.keep.iter().map(String::as_str).collect();
        let drop_set: IndexSet<&str> = self.drop.iter().map(String::as_str).collect();

        let filtered: Vec<String> = union
            .into_iter()
            .filter(|name| {
                (keep_set.is_empty() || keep_set.contains(name.as_str()))
                    && !drop_set.contains(name.as_str())
            })
            .collect();

        match self.intercept_position {
            InterceptPosition::AsSeen => filtered,
            InterceptPosition::First => {
                let mut intercepts = Vec::new();
                let mut others = Vec::new();
                for name in filtered {
                    if is_intercept_name(&name) {
                        intercepts.push(name);
                    } else {
                        others.push(name);
                    }
                }
                intercepts.extend(others);
                intercepts
            }
            InterceptPosition::Last => {
                let mut intercepts = Vec::new();
                let mut others = Vec::new();
                for name in filtered {
                    if is_intercept_name(&name) {
                        intercepts.push(name);
                    } else {
                        others.push(name);
                    }
                }
                others.extend(intercepts);
                others
            }
        }
    }

    /// Render the table in the requested [`TableFormat`].
    #[must_use]
    pub fn render(&self, format: TableFormat) -> String {
        let layout = self.build_layout();
        match format {
            TableFormat::Console => render_console(&layout),
            TableFormat::Markdown => render_markdown(&layout),
            TableFormat::Latex => render_latex(&layout),
            TableFormat::Html => render_html(&layout),
            TableFormat::Typst => render_typst(&layout),
        }
    }

    /// Render as an aligned terminal table ([`TableFormat::Console`]).
    #[must_use]
    pub fn to_console(&self) -> String {
        self.render(TableFormat::Console)
    }

    /// Render as a GitHub-Flavored Markdown table ([`TableFormat::Markdown`]).
    #[must_use]
    pub fn to_markdown(&self) -> String {
        self.render(TableFormat::Markdown)
    }

    /// Render as a LaTeX `booktabs` table ([`TableFormat::Latex`]).
    #[must_use]
    pub fn to_latex(&self) -> String {
        self.render(TableFormat::Latex)
    }

    /// Render as an XSS-safe HTML `<table>` ([`TableFormat::Html`]).
    #[must_use]
    pub fn to_html(&self) -> String {
        self.render(TableFormat::Html)
    }

    /// Render as a Typst `#table(...)` ([`TableFormat::Typst`]).
    #[must_use]
    pub fn to_typst(&self) -> String {
        self.render(TableFormat::Typst)
    }

    fn build_layout(&self) -> TableLayout {
        let n_models = self.columns.len();
        let headers: Vec<String> = self
            .columns
            .iter()
            .enumerate()
            .map(|(idx, col)| {
                if col.label.trim().is_empty() {
                    format!("({})", idx + 1)
                } else {
                    col.label.clone()
                }
            })
            .collect();

        let has_outcomes = self.columns.iter().any(|c| c.outcome_name.is_some());
        let outcomes = has_outcomes.then(|| {
            self.columns
                .iter()
                .map(|c| c.outcome_name.clone().unwrap_or_default())
                .collect()
        });

        // Build per-column lookup maps (preserving first occurrence on duplicate names).
        let coef_maps: Vec<IndexMap<&str, &CoefficientRow>> = self
            .columns
            .iter()
            .map(|col| {
                let mut map = IndexMap::with_capacity(col.coefficients.len());
                for row in &col.coefficients {
                    map.entry(row.name.as_str()).or_insert(row);
                }
                map
            })
            .collect();

        let aligned_names = self.aligned_param_names();
        let mut coef_rows = Vec::with_capacity(aligned_names.len() * 2);
        for canonical in &aligned_names {
            let label = self
                .rename
                .get(canonical)
                .cloned()
                .unwrap_or_else(|| canonical.clone());
            let mut est_cells = Vec::with_capacity(n_models);
            let mut unc_cells = Vec::with_capacity(n_models);

            for map in &coef_maps {
                if let Some(&row) = map.get(canonical.as_str()) {
                    let stars = self.stars.stars_for(row.p_value);
                    est_cells.push(Cell::NumericWithStars {
                        number: format_float(row.estimate, self.digits),
                        stars,
                    });
                    unc_cells.push(Cell::Text(format_uncertainty(
                        row,
                        self.uncertainty,
                        self.digits,
                    )));
                } else {
                    est_cells.push(Cell::Empty);
                    unc_cells.push(Cell::Empty);
                }
            }

            coef_rows.push(TableRow {
                label,
                cells: est_cells,
            });
            coef_rows.push(TableRow {
                label: String::new(),
                cells: unc_cells,
            });
        }

        // Fixed-effects block.
        let mut fe_names: IndexSet<String> = IndexSet::new();
        for col in &self.columns {
            for (name, _) in &col.absorbed_fixed_effects {
                fe_names.insert(name.clone());
            }
        }
        let mut fe_rows = Vec::with_capacity(fe_names.len());
        for fe_name in fe_names {
            let mut cells = Vec::with_capacity(n_models);
            for col in &self.columns {
                if let Some((_, count)) = col
                    .absorbed_fixed_effects
                    .iter()
                    .find(|(n, _)| *n == fe_name)
                {
                    let text = match self.fe_display {
                        FixedEffectsDisplay::Check => "Yes".to_owned(),
                        FixedEffectsDisplay::Count => format!("Yes ({count})"),
                    };
                    cells.push(Cell::Text(text));
                } else {
                    cells.push(Cell::Text("No".to_owned()));
                }
            }
            fe_rows.push(TableRow {
                label: format!("FE: {fe_name}"),
                cells,
            });
        }

        // FitDiagnostics & extra GOF block.
        let mut diag_rows = Vec::new();

        diag_rows.push(TableRow {
            label: "Std. Errors".to_owned(),
            cells: self
                .columns
                .iter()
                .map(|c| Cell::Text(c.vcov_kind.to_string()))
                .collect(),
        });

        diag_rows.push(TableRow {
            label: "Observations".to_owned(),
            cells: self
                .columns
                .iter()
                .map(|c| Cell::Text(c.diagnostics.n_obs.to_string()))
                .collect(),
        });

        if self.columns.iter().any(|c| c.diagnostics.n_eff.is_some()) {
            diag_rows.push(TableRow {
                label: "Effective N".to_owned(),
                cells: self
                    .columns
                    .iter()
                    .map(|c| match c.diagnostics.n_eff {
                        Some(v) => Cell::Text(format_eff_n(v, self.digits)),
                        None => Cell::Empty,
                    })
                    .collect(),
            });
        }

        diag_rows.push(TableRow {
            label: "Weights".to_owned(),
            cells: self
                .columns
                .iter()
                .map(|c| Cell::Text(c.diagnostics.weight_kind.to_string()))
                .collect(),
        });

        if self
            .columns
            .iter()
            .any(|c| c.diagnostics.r_squared.is_some())
        {
            diag_rows.push(TableRow {
                label: "R2".to_owned(),
                cells: self
                    .columns
                    .iter()
                    .map(|c| opt_float_cell(c.diagnostics.r_squared, self.digits))
                    .collect(),
            });
        }

        if self
            .columns
            .iter()
            .any(|c| c.diagnostics.adj_r_squared.is_some())
        {
            diag_rows.push(TableRow {
                label: "Adj. R2".to_owned(),
                cells: self
                    .columns
                    .iter()
                    .map(|c| opt_float_cell(c.diagnostics.adj_r_squared, self.digits))
                    .collect(),
            });
        }

        let mut extra_gof_names: IndexSet<String> = IndexSet::new();
        for col in &self.columns {
            for (name, _) in &col.extra_gof_metrics {
                extra_gof_names.insert(name.clone());
            }
        }
        for metric_name in extra_gof_names {
            let cells = self
                .columns
                .iter()
                .map(|col| {
                    let val = col
                        .extra_gof_metrics
                        .iter()
                        .find(|(n, _)| *n == metric_name)
                        .map(|&(_, v)| v);
                    opt_float_cell(val, self.digits)
                })
                .collect();
            diag_rows.push(TableRow {
                label: metric_name,
                cells,
            });
        }

        if self
            .columns
            .iter()
            .any(|c| c.diagnostics.log_likelihood.is_some())
        {
            diag_rows.push(TableRow {
                label: "Log-Likelihood".to_owned(),
                cells: self
                    .columns
                    .iter()
                    .map(|c| opt_float_cell(c.diagnostics.log_likelihood, self.digits))
                    .collect(),
            });
        }

        if self.columns.iter().any(|c| c.diagnostics.aic.is_some()) {
            diag_rows.push(TableRow {
                label: "AIC".to_owned(),
                cells: self
                    .columns
                    .iter()
                    .map(|c| opt_float_cell(c.diagnostics.aic, self.digits))
                    .collect(),
            });
        }

        if self.columns.iter().any(|c| c.diagnostics.bic.is_some()) {
            diag_rows.push(TableRow {
                label: "BIC".to_owned(),
                cells: self
                    .columns
                    .iter()
                    .map(|c| opt_float_cell(c.diagnostics.bic, self.digits))
                    .collect(),
            });
        }

        if self.columns.iter().any(|c| !c.diagnostics.converged) {
            diag_rows.push(TableRow {
                label: "Converged".to_owned(),
                cells: self
                    .columns
                    .iter()
                    .map(|c| {
                        Cell::Text(if c.diagnostics.converged {
                            "Yes".to_owned()
                        } else {
                            "No".to_owned()
                        })
                    })
                    .collect(),
            });
        }

        TableLayout {
            title: self.title.clone(),
            headers,
            outcomes,
            coef_rows,
            fe_rows,
            diag_rows,
            uncertainty_legend: self.uncertainty.legend(),
            star_preset: self.stars,
            custom_notes: self.notes.clone(),
        }
    }
}

impl fmt::Display for ModelTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render(TableFormat::Console))
    }
}

// ---------------------------------------------------------------------------
// Internal normalized table layout & cell formatting
// ---------------------------------------------------------------------------

enum Cell {
    Empty,
    Text(String),
    NumericWithStars { number: String, stars: &'static str },
}

struct TableRow {
    label: String,
    cells: Vec<Cell>,
}

struct TableLayout {
    title: Option<String>,
    headers: Vec<String>,
    outcomes: Option<Vec<String>>,
    coef_rows: Vec<TableRow>,
    fe_rows: Vec<TableRow>,
    diag_rows: Vec<TableRow>,
    uncertainty_legend: &'static str,
    star_preset: StarPreset,
    custom_notes: Vec<String>,
}

fn is_intercept_name(name: &str) -> bool {
    name == "(Intercept)" || name == "Intercept"
}

fn format_float(val: f64, digits: usize) -> String {
    if !val.is_finite() {
        return format!("{val}");
    }
    let clean = if val == 0.0 { 0.0 } else { val };
    format!("{clean:.digits$}")
}

/// Maximum integer exactly representable in IEEE-754 `f64` (`2^53 = 9_007_199_254_740_992`).
const MAX_EXACT_F64_INT: f64 = (1_u64 << 53) as f64;

fn format_eff_n(val: f64, digits: usize) -> String {
    if val.is_finite() && val.fract() == 0.0 && val.abs() <= MAX_EXACT_F64_INT {
        format!("{}", val as i64)
    } else {
        format_float(val, digits)
    }
}

fn opt_float_cell(val: Option<f64>, digits: usize) -> Cell {
    match val {
        Some(v) => Cell::Text(format_float(v, digits)),
        None => Cell::Empty,
    }
}

fn format_uncertainty(row: &CoefficientRow, kind: UncertaintyDisplay, digits: usize) -> String {
    match kind {
        UncertaintyDisplay::StdError => format!("({})", format_float(row.std_error, digits)),
        UncertaintyDisplay::Statistic => format!("[{}]", format_float(row.statistic, digits)),
        UncertaintyDisplay::ConfInt => format!(
            "[{}, {}]",
            format_float(row.conf_int.lower, digits),
            format_float(row.conf_int.upper, digits)
        ),
        UncertaintyDisplay::PValue => {
            if !row.p_value.is_finite() {
                format!("(p={})", row.p_value)
            } else if row.p_value > 0.0 && row.p_value < 1e-4 {
                format!("(p={:.3e})", row.p_value)
            } else {
                format!("(p={})", format_float(row.p_value, digits))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Escaping helpers for all 5 renderers
// ---------------------------------------------------------------------------

fn sanitize_console(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\n' | '\r' | '\t' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

fn escape_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '|' => out.push_str("\\|"),
            '`' => out.push_str("\\`"),
            '*' => out.push_str("\\*"),
            '_' => out.push_str("\\_"),
            '<' => out.push_str("\\<"),
            '>' => out.push_str("\\>"),
            '[' => out.push_str("\\["),
            ']' => out.push_str("\\]"),
            '\n' | '\r' | '\t' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn escape_latex(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\textbackslash{}"),
            '&' => out.push_str("\\&"),
            '%' => out.push_str("\\%"),
            '$' => out.push_str("\\$"),
            '#' => out.push_str("\\#"),
            '_' => out.push_str("\\_"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            '[' => out.push_str("{[}"),
            ']' => out.push_str("{]}"),
            '\n' | '\r' | '\t' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn escape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

fn escape_typst(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '#' => out.push_str("\\#"),
            '*' => out.push_str("\\*"),
            '_' => out.push_str("\\_"),
            '`' => out.push_str("\\`"),
            '$' => out.push_str("\\$"),
            '@' => out.push_str("\\@"),
            '<' => out.push_str("\\<"),
            '>' => out.push_str("\\>"),
            '[' => out.push_str("\\["),
            ']' => out.push_str("\\]"),
            '/' => out.push_str("\\/"),
            '~' => out.push_str("\\~"),
            '\n' | '\r' | '\t' => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Console renderer (Unicode-char-width aligned)
// ---------------------------------------------------------------------------

fn console_cell(cell: &Cell) -> String {
    match cell {
        Cell::Empty => String::new(),
        Cell::Text(t) => sanitize_console(t),
        Cell::NumericWithStars { number, stars } => format!("{number}{stars}"),
    }
}

fn pad_left(s: &str, width: usize) -> String {
    let len = s.chars().count();
    if len >= width {
        s.to_owned()
    } else {
        let mut out = String::with_capacity(s.len() + (width - len));
        for _ in 0..(width - len) {
            out.push(' ');
        }
        out.push_str(s);
        out
    }
}

fn pad_right(s: &str, width: usize) -> String {
    let len = s.chars().count();
    if len >= width {
        s.to_owned()
    } else {
        let mut out = String::with_capacity(s.len() + (width - len));
        out.push_str(s);
        for _ in 0..(width - len) {
            out.push(' ');
        }
        out
    }
}

fn render_console(layout: &TableLayout) -> String {
    let n_models = layout.headers.len();
    let headers: Vec<String> = layout.headers.iter().map(|h| sanitize_console(h)).collect();
    let outcomes: Option<Vec<String>> = layout
        .outcomes
        .as_ref()
        .map(|v| v.iter().map(|s| sanitize_console(s)).collect());

    let to_grid = |rows: &[TableRow]| -> Vec<(String, Vec<String>)> {
        rows.iter()
            .map(|r| {
                (
                    sanitize_console(&r.label),
                    r.cells.iter().map(console_cell).collect(),
                )
            })
            .collect()
    };

    let coef_grid = to_grid(&layout.coef_rows);
    let fe_grid = to_grid(&layout.fe_rows);
    let diag_grid = to_grid(&layout.diag_rows);

    let mut label_w = if outcomes.is_some() {
        "Dependent Var.".chars().count()
    } else {
        4
    };
    let mut col_w: Vec<usize> = headers.iter().map(|h| h.chars().count().max(6)).collect();

    if let Some(ref out_row) = outcomes {
        for (j, cell) in out_row.iter().enumerate() {
            col_w[j] = col_w[j].max(cell.chars().count());
        }
    }
    for grid in [&coef_grid, &fe_grid, &diag_grid] {
        for (label, cells) in grid {
            label_w = label_w.max(label.chars().count());
            for (j, cell) in cells.iter().enumerate() {
                col_w[j] = col_w[j].max(cell.chars().count());
            }
        }
    }

    let table_w = label_w + col_w.iter().sum::<usize>() + 2 * n_models;
    let title_clean = layout.title.as_deref().map(sanitize_console);
    let title_w = title_clean.as_deref().map_or(0, |t| t.chars().count());
    let rule_w = table_w.max(title_w).max(40);
    let heavy = "=".repeat(rule_w);
    let light = "-".repeat(rule_w);

    let mut out = String::new();
    if let Some(ref title) = title_clean {
        let _ = writeln!(out, "{title}");
    }
    let _ = writeln!(out, "{heavy}");

    // Header row
    out.push_str(&pad_right("", label_w));
    for (j, h) in headers.iter().enumerate() {
        out.push_str("  ");
        out.push_str(&pad_left(h, col_w[j]));
    }
    out.push('\n');

    if let Some(ref out_row) = outcomes {
        out.push_str(&pad_right("Dependent Var.", label_w));
        for (j, cell) in out_row.iter().enumerate() {
            out.push_str("  ");
            out.push_str(&pad_left(cell, col_w[j]));
        }
        out.push('\n');
    }
    let _ = writeln!(out, "{light}");

    let write_section = |buf: &mut String, rows: &[(String, Vec<String>)]| {
        for (label, cells) in rows {
            buf.push_str(&pad_right(label, label_w));
            for (j, cell) in cells.iter().enumerate() {
                buf.push_str("  ");
                buf.push_str(&pad_left(cell, col_w[j]));
            }
            buf.push('\n');
        }
    };

    if !coef_grid.is_empty() {
        write_section(&mut out, &coef_grid);
        let _ = writeln!(out, "{light}");
    }
    if !fe_grid.is_empty() {
        write_section(&mut out, &fe_grid);
        let _ = writeln!(out, "{light}");
    }
    write_section(&mut out, &diag_grid);
    out.push_str(&heavy);

    // Footnotes
    let mut notes = vec![layout.uncertainty_legend.to_owned()];
    if let Some(legend) = layout.star_preset.legend() {
        notes.push(legend.to_owned());
    }
    for note in &layout.custom_notes {
        notes.push(sanitize_console(note));
    }
    for note in notes {
        let _ = write!(out, "\n{note}");
    }
    out
}

// ---------------------------------------------------------------------------
// 2. Markdown renderer (GFM)
// ---------------------------------------------------------------------------

fn markdown_cell(cell: &Cell) -> String {
    match cell {
        Cell::Empty => String::new(),
        Cell::Text(t) => escape_markdown(t),
        Cell::NumericWithStars { number, stars } => format!("{number}{stars}"),
    }
}

fn render_markdown(layout: &TableLayout) -> String {
    let n_models = layout.headers.len();
    let mut lines = Vec::new();

    if let Some(ref title) = layout.title {
        lines.push(format!("### {}", escape_markdown(title)));
        lines.push(String::new());
    }

    let mut hdr = String::from("| |");
    let mut sep = String::from("| :--- |");
    for h in &layout.headers {
        let _ = write!(hdr, " {} |", escape_markdown(h));
        sep.push_str(" ---: |");
    }
    lines.push(hdr);
    lines.push(sep);

    if let Some(ref outcomes) = layout.outcomes {
        let mut line = String::from("| Dependent Var. |");
        for o in outcomes {
            let _ = write!(line, " {} |", escape_markdown(o));
        }
        lines.push(line);
    }

    let push_rows = |dst: &mut Vec<String>, rows: &[TableRow]| {
        for row in rows {
            let mut line = format!("| {} |", escape_markdown(&row.label));
            for cell in &row.cells {
                let rendered = markdown_cell(cell);
                if rendered.is_empty() {
                    line.push_str(" |");
                } else {
                    let _ = write!(line, " {rendered} |");
                }
            }
            dst.push(line);
        }
    };

    push_rows(&mut lines, &layout.coef_rows);
    push_rows(&mut lines, &layout.fe_rows);
    push_rows(&mut lines, &layout.diag_rows);

    let _ = n_models;
    lines.push(String::new());
    lines.push(format!("- {}", layout.uncertainty_legend));
    if let Some(legend) = layout.star_preset.markdown_legend() {
        lines.push(format!("- {legend}"));
    }
    for note in &layout.custom_notes {
        lines.push(format!("- {}", escape_markdown(note)));
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// 3. LaTeX renderer (`booktabs`)
// ---------------------------------------------------------------------------

fn latex_cell(cell: &Cell) -> String {
    match cell {
        Cell::Empty => String::new(),
        Cell::Text(t) => escape_latex(t),
        Cell::NumericWithStars { number, stars } => format!("{number}{stars}"),
    }
}

fn render_latex(layout: &TableLayout) -> String {
    let n_models = layout.headers.len();
    let col_spec = format!("l{}", "c".repeat(n_models));
    let mut lines = Vec::new();
    lines.push("\\begin{table}[htbp]".to_owned());
    lines.push("\\centering".to_owned());
    if let Some(ref title) = layout.title {
        lines.push(format!("\\caption{{{}}}", escape_latex(title)));
    }
    lines.push(format!("\\begin{{tabular}}{{{col_spec}}}"));
    lines.push("\\toprule".to_owned());

    let mut hdr = String::new();
    for h in &layout.headers {
        let _ = write!(hdr, " & {}", escape_latex(h));
    }
    hdr.push_str(" \\\\");
    lines.push(hdr);

    if let Some(ref outcomes) = layout.outcomes {
        let mut line = String::from("Dependent Var.");
        for o in outcomes {
            let _ = write!(line, " & {}", escape_latex(o));
        }
        line.push_str(" \\\\");
        lines.push(line);
    }
    lines.push("\\midrule".to_owned());

    let push_rows = |dst: &mut Vec<String>, rows: &[TableRow]| {
        for row in rows {
            let mut line = escape_latex(&row.label);
            for cell in &row.cells {
                let _ = write!(line, " & {}", latex_cell(cell));
            }
            line.push_str(" \\\\");
            dst.push(line);
        }
    };

    if !layout.coef_rows.is_empty() {
        push_rows(&mut lines, &layout.coef_rows);
        lines.push("\\midrule".to_owned());
    }
    if !layout.fe_rows.is_empty() {
        push_rows(&mut lines, &layout.fe_rows);
        lines.push("\\midrule".to_owned());
    }
    push_rows(&mut lines, &layout.diag_rows);

    lines.push("\\bottomrule".to_owned());

    let mut footnotes = vec![escape_latex(layout.uncertainty_legend)];
    if let Some(legend) = layout.star_preset.legend() {
        footnotes.push(escape_latex(legend));
    }
    for note in &layout.custom_notes {
        footnotes.push(escape_latex(note));
    }
    let total_cols = n_models + 1;
    for note in footnotes {
        lines.push(format!(
            "\\multicolumn{{{total_cols}}}{{l}}{{\\footnotesize {note}}} \\\\"
        ));
    }

    lines.push("\\end{tabular}".to_owned());
    lines.push("\\end{table}".to_owned());
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// 4. HTML renderer (semantic, XSS-safe)
// ---------------------------------------------------------------------------

fn html_cell(cell: &Cell) -> String {
    match cell {
        Cell::Empty => String::new(),
        Cell::Text(t) => escape_html(t),
        Cell::NumericWithStars { number, stars } => format!("{number}{stars}"),
    }
}

fn render_html(layout: &TableLayout) -> String {
    let total_cols = layout.headers.len() + 1;
    let mut lines = Vec::new();
    lines.push("<table>".to_owned());
    if let Some(ref title) = layout.title {
        lines.push(format!("  <caption>{}</caption>", escape_html(title)));
    }

    lines.push("  <thead>".to_owned());
    let mut hdr = String::from("    <tr><th></th>");
    for h in &layout.headers {
        let _ = write!(hdr, "<th scope=\"col\">{}</th>", escape_html(h));
    }
    hdr.push_str("</tr>");
    lines.push(hdr);

    if let Some(ref outcomes) = layout.outcomes {
        let mut line = String::from("    <tr><th scope=\"row\">Dependent Var.</th>");
        for o in outcomes {
            let _ = write!(line, "<td>{}</td>", escape_html(o));
        }
        line.push_str("</tr>");
        lines.push(line);
    }
    lines.push("  </thead>".to_owned());

    let push_tbody = |dst: &mut Vec<String>, class_name: &str, rows: &[TableRow]| {
        if rows.is_empty() {
            return;
        }
        dst.push(format!("  <tbody class=\"{class_name}\">"));
        for row in rows {
            let mut line = format!("    <tr><th scope=\"row\">{}</th>", escape_html(&row.label));
            for cell in &row.cells {
                let _ = write!(line, "<td>{}</td>", html_cell(cell));
            }
            line.push_str("</tr>");
            dst.push(line);
        }
        dst.push("  </tbody>".to_owned());
    };

    push_tbody(&mut lines, "coefficients", &layout.coef_rows);
    push_tbody(&mut lines, "fixed-effects", &layout.fe_rows);
    push_tbody(&mut lines, "diagnostics", &layout.diag_rows);

    lines.push("  <tfoot>".to_owned());
    let mut footnotes = vec![escape_html(layout.uncertainty_legend)];
    if let Some(legend) = layout.star_preset.legend() {
        footnotes.push(escape_html(legend));
    }
    for note in &layout.custom_notes {
        footnotes.push(escape_html(note));
    }
    for note in footnotes {
        lines.push(format!(
            "    <tr><td colspan=\"{total_cols}\">{note}</td></tr>"
        ));
    }
    lines.push("  </tfoot>".to_owned());
    lines.push("</table>".to_owned());
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// 5. Typst renderer (`#table(...)`)
// ---------------------------------------------------------------------------

fn typst_cell(cell: &Cell) -> String {
    match cell {
        Cell::Empty => String::new(),
        Cell::Text(t) => escape_typst(t),
        Cell::NumericWithStars { number, stars } => {
            format!("{}{}", escape_typst(number), escape_typst(stars))
        }
    }
}

fn render_typst(layout: &TableLayout) -> String {
    let n_models = layout.headers.len();
    let total_cols = n_models + 1;
    let aligns: Vec<&str> = std::iter::once("left")
        .chain(std::iter::repeat_n("right", n_models))
        .collect();

    let mut lines = Vec::new();
    if let Some(ref title) = layout.title {
        lines.push(format!("#strong[{}]", escape_typst(title)));
    }
    lines.push("#table(".to_owned());
    lines.push(format!("  columns: {total_cols},"));
    lines.push(format!("  align: ({}),", aligns.join(", ")));
    lines.push("  stroke: none,".to_owned());
    lines.push("  table.hline(stroke: 1pt),".to_owned());

    let mut hdr_cells = vec!["[]".to_owned()];
    for h in &layout.headers {
        hdr_cells.push(format!("[{}]", escape_typst(h)));
    }
    lines.push(format!("  table.header({}),", hdr_cells.join(", ")));

    if let Some(ref outcomes) = layout.outcomes {
        let mut cells = vec!["[Dependent Var.]".to_owned()];
        for o in outcomes {
            cells.push(format!("[{}]", escape_typst(o)));
        }
        lines.push(format!("  {},", cells.join(", ")));
    }
    lines.push("  table.hline(stroke: 0.5pt),".to_owned());

    let push_rows = |dst: &mut Vec<String>, rows: &[TableRow]| {
        for row in rows {
            let mut cells = Vec::with_capacity(total_cols);
            cells.push(format!("[{}]", escape_typst(&row.label)));
            for cell in &row.cells {
                cells.push(format!("[{}]", typst_cell(cell)));
            }
            dst.push(format!("  {},", cells.join(", ")));
        }
    };

    if !layout.coef_rows.is_empty() {
        push_rows(&mut lines, &layout.coef_rows);
        lines.push("  table.hline(stroke: 0.5pt),".to_owned());
    }
    if !layout.fe_rows.is_empty() {
        push_rows(&mut lines, &layout.fe_rows);
        lines.push("  table.hline(stroke: 0.5pt),".to_owned());
    }
    push_rows(&mut lines, &layout.diag_rows);
    lines.push("  table.hline(stroke: 1pt),".to_owned());

    let mut footnotes = vec![escape_typst(layout.uncertainty_legend)];
    if let Some(legend) = layout.star_preset.legend() {
        footnotes.push(escape_typst(legend));
    }
    for note in &layout.custom_notes {
        footnotes.push(escape_typst(note));
    }
    for note in footnotes {
        lines.push(format!(
            "  table.cell(colspan: {total_cols}, align: left)[#text(size: 0.85em)[{note}]],"
        ));
    }
    lines.push(")".to_owned());
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::WeightKind;
    use crate::inference::{ConfInt, HacKernel};

    fn make_coef(name: &str, est: f64, se: f64, p: f64) -> CoefficientRow {
        let stat = est / se;
        CoefficientRow {
            name: name.to_owned(),
            estimate: est,
            std_error: se,
            statistic: stat,
            p_value: p,
            conf_int: ConfInt::new(est - 1.96 * se, est + 1.96 * se, 0.95).unwrap(),
        }
    }

    fn sample_ols_col() -> ModelColumn {
        ModelColumn {
            label: "(1) OLS".to_owned(),
            outcome_name: Some("wage".to_owned()),
            coefficients: vec![
                make_coef("x1", 1.2500, 0.2500, 0.0002),
                make_coef("(Intercept)", 0.5000, 0.1000, 0.00001),
            ],
            vcov_kind: VcovKind::HC1,
            diagnostics: FitDiagnostics {
                n_obs: 100,
                df_model: 1.0,
                df_resid: 98.0,
                log_likelihood: Some(-120.5),
                aic: Some(245.0),
                bic: Some(250.2),
                r_squared: Some(0.6123),
                adj_r_squared: Some(0.6083),
                converged: true,
                iterations: 1,
                weight_kind: WeightKind::Uniform,
                n_raw: Some(100),
                n_active: Some(100),
                n_eff: Some(100.0),
            },
            absorbed_fixed_effects: Vec::new(),
            extra_gof_metrics: Vec::new(),
        }
    }

    fn sample_fe_col() -> ModelColumn {
        ModelColumn {
            label: "(2) FE-OLS".to_owned(),
            outcome_name: Some("wage".to_owned()),
            coefficients: vec![
                make_coef("x1", 0.9800, 0.3000, 0.012),
                make_coef("x2", -0.4200, 0.2200, 0.065),
            ],
            vcov_kind: VcovKind::Clustered {
                groups: 25,
                small_sample_correction: true,
            },
            diagnostics: FitDiagnostics {
                n_obs: 100,
                df_model: 2.0,
                df_resid: 73.0,
                log_likelihood: None,
                aic: None,
                bic: None,
                r_squared: Some(0.8410),
                adj_r_squared: Some(0.8105),
                converged: true,
                iterations: 1,
                weight_kind: WeightKind::Analytic,
                n_raw: Some(105),
                n_active: Some(98),
                n_eff: Some(98.0),
            },
            absorbed_fixed_effects: vec![("firm".to_owned(), 25), ("year".to_owned(), 4)],
            extra_gof_metrics: vec![("Within R2".to_owned(), 0.3125)],
        }
    }

    #[test]
    fn empty_models_rejected() {
        let empty: [&dyn TabularFit; 0] = [];
        assert!(matches!(etable(&empty), Err(SoError::InvalidInput(_))));
        assert!(matches!(
            ModelTable::from_columns(Vec::new()),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn parameter_alignment_keep_drop_rename_and_intercept_position() {
        let c1 = sample_ols_col();
        let c2 = sample_fe_col();
        let models: [&dyn TabularFit; 2] = [&c1, &c2];

        let t_first = etable(&models).unwrap();
        assert_eq!(
            t_first.aligned_param_names(),
            vec!["(Intercept)", "x1", "x2"]
        );

        let t_last = etable(&models)
            .unwrap()
            .with_intercept_position(InterceptPosition::Last);
        assert_eq!(
            t_last.aligned_param_names(),
            vec!["x1", "x2", "(Intercept)"]
        );

        let t_seen = etable(&models)
            .unwrap()
            .with_intercept_position(InterceptPosition::AsSeen);
        assert_eq!(
            t_seen.aligned_param_names(),
            vec!["x1", "(Intercept)", "x2"]
        );

        let t_filtered = etable(&models)
            .unwrap()
            .with_keep(["x1", "x2", "(Intercept)"])
            .with_drop(["(Intercept)"])
            .with_rename([("x1", "Experience"), ("x2", "Tenure")]);
        assert_eq!(t_filtered.aligned_param_names(), vec!["x1", "x2"]);
        let console = t_filtered.to_console();
        assert!(console.contains("Experience"));
        assert!(console.contains("Tenure"));
        assert!(!console.contains("(Intercept)"));
    }

    #[test]
    fn stars_thresholds_uncertainty_modes_and_diagnostics_rows() {
        // Verify exact StarPreset thresholds
        assert_eq!(StarPreset::RStats.stars_for(0.0005), "***");
        assert_eq!(StarPreset::RStats.stars_for(0.005), "**");
        assert_eq!(StarPreset::RStats.stars_for(0.04), "*");
        assert_eq!(StarPreset::RStats.stars_for(0.08), ".");
        assert_eq!(StarPreset::RStats.stars_for(0.15), "");
        assert_eq!(StarPreset::RStats.stars_for(f64::NAN), "");

        assert_eq!(StarPreset::Econometrics.stars_for(0.005), "***");
        assert_eq!(StarPreset::Econometrics.stars_for(0.04), "**");
        assert_eq!(StarPreset::Econometrics.stars_for(0.08), "*");
        assert_eq!(StarPreset::Econometrics.stars_for(0.15), "");

        assert_eq!(StarPreset::None.stars_for(1e-12), "");
        assert_eq!(StarPreset::None.legend(), None);

        let c1 = sample_ols_col();
        let mut c2 = sample_fe_col();
        c2.diagnostics.converged = false;
        let models: [&dyn TabularFit; 2] = [&c1, &c2];

        let tbl = etable(&models)
            .unwrap()
            .with_title("Wage Regressions")
            .with_digits(3)
            .unwrap()
            .with_stars(StarPreset::Econometrics)
            .with_fe_display(FixedEffectsDisplay::Count)
            .with_note("Clustered at firm level.");

        let console = tbl.to_console();
        assert!(console.contains("Wage Regressions"));
        assert!(console.contains("Dependent Var."));
        assert!(console.contains("1.250***")); // p = 0.0002 < 0.01
        assert!(console.contains("0.980**")); // p = 0.012 < 0.05
        assert!(console.contains("-0.420*")); // p = 0.065 < 0.10
        assert!(console.contains("FE: firm"));
        assert!(console.contains("Yes (25)"));
        assert!(console.contains("No"));
        assert!(console.contains("Std. Errors"));
        assert!(console.contains("Observations"));
        assert!(console.contains("Effective N"));
        assert!(console.contains("Weights"));
        assert!(console.contains("analytic"));
        assert!(console.contains("Within R2"));
        assert!(console.contains("0.312"));
        assert!(console.contains("Log-Likelihood"));
        assert!(console.contains("AIC"));
        assert!(console.contains("BIC"));
        assert!(console.contains("Converged"));
        assert!(console.contains("Signif. codes: *** p < 0.01"));

        // Exercise every UncertaintyDisplay mode
        let stat_out = tbl
            .clone()
            .with_uncertainty(UncertaintyDisplay::Statistic)
            .to_console();
        assert!(stat_out.contains("[5.000]"));
        assert!(stat_out.contains("Test statistics in square brackets."));

        let ci_out = tbl
            .clone()
            .with_uncertainty(UncertaintyDisplay::ConfInt)
            .to_console();
        assert!(ci_out.contains("[0.760, 1.740]"));
        assert!(ci_out.contains("Confidence intervals in square brackets."));

        let pval_out = tbl
            .clone()
            .with_uncertainty(UncertaintyDisplay::PValue)
            .to_console();
        assert!(pval_out.contains("(p=0.012)"));
        assert!(pval_out.contains("(p=1.000e-5)"));

        // Validation guards
        assert!(matches!(
            tbl.clone().with_digits(16),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            tbl.clone().with_model_names(&["only_one"]),
            Err(SoError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn exhaustive_escaping_across_all_five_renderers() {
        let special_param = r#"a_b%c&d$e#f<g>h*i|j\k{l}m~n^o`p@q[r]"s't"#;
        let special_title = r#"Title <script>alert("x")</script> & 100% $a_b#c\d{e}~^|*"#;
        let special_note = r#"Note: <tag> & "q" 's' _ % $ # \ { } * | ` @ [ ]"#;

        let col = ModelColumn {
            label: "M_1 & <2> [a]".to_owned(),
            outcome_name: Some("y_100%".to_owned()),
            coefficients: vec![make_coef(special_param, 2.5, 0.5, 0.0001)],
            vcov_kind: VcovKind::hac(HacKernel::Bartlett, Some(3)),
            diagnostics: FitDiagnostics {
                n_obs: 50,
                df_model: 1.0,
                df_resid: 48.0,
                log_likelihood: Some(-42.0),
                aic: Some(88.0),
                bic: Some(91.8),
                r_squared: Some(0.5),
                adj_r_squared: Some(0.49),
                converged: true,
                iterations: 1,
                weight_kind: WeightKind::Uniform,
                n_raw: None,
                n_active: None,
                n_eff: None,
            },
            absorbed_fixed_effects: vec![("fe_a&b".to_owned(), 10)],
            extra_gof_metrics: vec![("Pseudo_R^2".to_owned(), 0.25)],
        };

        let tbl = ModelTable::from_columns(vec![col])
            .unwrap()
            .with_title(special_title)
            .with_note(special_note);

        // 1. Console
        let console = tbl.to_console();
        assert!(console.contains("===="));
        assert!(console.contains("----"));
        assert!(console.contains("2.5000***"));
        assert_eq!(tbl.to_string(), console);

        // 2. Markdown
        let md = tbl.to_markdown();
        assert!(md.contains(r"a\_b%c&d$e#f\<g\>h\*i\|j\\k{l}m~n^o\`p@q\[r\]"));
        assert!(md.contains(r"M\_1 & \<2\> \[a\]"));
        assert!(md.contains("`***` p < 0.001"));
        assert!(md.contains(r"\<tag\>"));

        // 3. LaTeX (all 10 TeX specials + `[` / `]` escaped)
        let tex = tbl.to_latex();
        assert!(tex.contains("\\toprule"));
        assert!(tex.contains("\\midrule"));
        assert!(tex.contains("\\bottomrule"));
        assert!(tex.contains(
            r"a\_b\%c\&d\$e\#f<g>h*i|j\textbackslash{}k\{l\}m\textasciitilde{}n\textasciicircum{}o`p@q{[}r{]}"
        ));
        assert!(tex.contains(r"fe\_a\&b"));
        assert!(tex.contains(r"Pseudo\_R\textasciicircum{}2"));
        // Verify no unescaped & or [ ] inside cell labels
        assert!(tex.contains(r"M\_1 \& <2> {[}a{]}"));

        // 4. HTML (XSS-safe)
        let html = tbl.to_html();
        assert!(html.starts_with("<table>"));
        assert!(html.ends_with("</table>"));
        assert!(!html.contains("<script>"));
        assert!(html.contains("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"));
        assert!(html.contains("&amp;"));
        assert!(html.contains("&#39;"));
        assert!(html.contains("&lt;tag&gt;"));

        // 5. Typst (all Typst content specials escaped, including `*`, `/`, `~`)
        let typ = tbl.to_typst();
        assert!(typ.contains("#table("));
        assert!(typ.contains("table.header("));
        assert!(typ.contains(r"a\_b%c&d\$e\#f\<g\>h\*i|j\\k{l}m\~n^o\`p\@q\[r\]"));
        assert!(typ.contains(r"[2.5000\*\*\*]"));
        assert!(typ.contains(r"\[a\]"));
    }

    #[test]
    fn round2_escaping_injection_and_exact_frequency_eff_n_regressions() {
        let mut col = sample_ols_col();
        col.coefficients = vec![
            make_coef("[18, 25]", 1.5, 0.25, 0.001),
            make_coef("cat[T.b](ref: a)\tcol", -0.75, 0.2, 0.01),
        ];
        col.diagnostics.weight_kind = WeightKind::Frequency;
        col.diagnostics.n_eff = Some((1_u64 << 53) as f64); // 9007199254740992
        col.extra_gof_metrics = vec![("[F-stat]".to_owned(), 12.34)];

        let tbl = ModelTable::from_columns(vec![col])
            .unwrap()
            .with_title("OLS: y ~ x1")
            .with_note("Source: https://example.org /* comment */");

        // S3.1 LaTeX: leading `[` after `\\` must be wrapped as `{[}` so tabular never parses
        // `[18, 25]` or `[F-stat]` as an optional vertical-spacing `<dimen>` argument.
        let tex = tbl.to_latex();
        assert!(tex.contains("{[}18, 25{]}"));
        assert!(tex.contains("{[}F-stat{]}"));
        assert!(!tex.contains("\n[18, 25]"));
        assert!(!tex.contains("\n[F-stat]"));

        // S3.2 Typst: `//`, `/*`, and `~` must be escaped so URLs/comments never break delimiters
        // and formula tildes are preserved literally.
        let typ = tbl.to_typst();
        assert!(typ.contains(r"#strong[OLS: y \~ x1]"));
        assert!(typ.contains(r"https:\/\/example.org \/\* comment \*\/"));
        assert!(!typ.contains("https://"));
        assert!(!typ.contains("/*"));

        // S3.3 Markdown: `[` and `]` escaped and `\t` normalized to space so `cat[T.b](ref: a)`
        // never parses as a Markdown hyperlink.
        let md = tbl.to_markdown();
        assert!(md.contains(r"cat\[T.b\](ref: a) col"));
        assert!(!md.contains("[T.b](ref: a)"));
        assert!(!md.contains('\t'));

        // M1: exact ADR-005 Frequency `n_eff` up to 2^53 renders as exact integer without `.0000`.
        let console = tbl.to_console();
        assert!(console.contains("9007199254740992"));
        assert!(!console.contains("9007199254740992.0000"));
    }

    #[test]
    fn model_table_serde_roundtrip() {
        let tbl = ModelTable::from_columns(vec![sample_ols_col(), sample_fe_col()])
            .unwrap()
            .with_title("Serde Test")
            .with_digits(3)
            .unwrap()
            .with_stars(StarPreset::Econometrics);
        let json = serde_json::to_string(&tbl).unwrap();
        let back: ModelTable = serde_json::from_str(&json).unwrap();
        assert_eq!(tbl, back);
        assert_eq!(tbl.to_latex(), back.to_latex());
    }
}
