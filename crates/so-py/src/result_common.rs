//! Shared rich result infrastructure for frozen Python model handles (`statoxide`).
//!
//! Provides:
//! - [`PySummaryTable`]: frozen Python wrapper over [`so_core::SummaryTable`] with
//!   `.title`, `.metadata`, `.rows`, `.notes`, `__str__`, `__repr__`, `.to_markdown()`,
//!   `.to_dict()`, and zero-`unsafe` lazy `.to_polars()` / `.to_pandas()`.
//! - [`PyRichFit`]: crate-private trait deduplicating `.summary()`, `.tidy()`, `.glance()`,
//!   `.to_polars()`, and `.to_pandas()` across frozen model result classes (`LinearResult`,
//!   `GlmResult`, `FeOlsResult`, `IvResult`).
//! - [`compute_confint_matrix`]: shared `(p, 2)` Student-$t$ / Normal confidence-interval builder.

use numpy::PyArray1;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use so_core::{FitDiagnostics, SoError, SoResult, SummaryTable, WeightKind};
use so_dist::{ContinuousDist, StudentT};
use so_formula::FormulaEncoding;
use so_linalg::Mat;
use so_special::norm_isf;

use crate::numpy_bridge::vec_f64_to_pyarray1;
use crate::so_err_to_py;

/// Convert a [`WeightKind`] discriminant into its canonical lowercase Python label.
pub(crate) fn weight_kind_label(kind: WeightKind) -> &'static str {
    match kind {
        WeightKind::Uniform => "uniform",
        WeightKind::Frequency => "frequency",
        WeightKind::Analytic => "analytic",
        WeightKind::Sampling => "sampling",
    }
}

/// Clone a [`FormulaEncoding`] stripped down to prediction-relevant columns so holdout tables
/// containing unused `y`, absorbed FE columns, excluded IV instruments, or random-effect group
/// columns never drop rows or fail on unseen non-predictor levels.
pub(crate) fn predictor_only_encoding(
    enc: &FormulaEncoding,
    keep_iv_endog: bool,
    clear_offsets: bool,
) -> FormulaEncoding {
    let mut pred_enc = enc.clone();
    pred_enc.lhs = None;
    pred_enc.fe_specs.clear();
    pred_enc.iv_instruments = None;
    pred_enc.random_effects.clear();
    if !keep_iv_endog {
        pred_enc.iv_endog = None;
    }
    if clear_offsets {
        pred_enc.offsets.clear();
    }
    pred_enc
}

fn is_py_or_np_bool(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyBool>()
        || obj
            .get_type()
            .name()
            .is_ok_and(|n| n == "bool" || n == "bool_")
}

/// Extract an optional `usize` parameter while strictly rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_opt_usize_no_bool(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<usize>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if is_py_or_np_bool(val) {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a non-negative integer, not bool"
        )));
    }
    Ok(Some(val.extract::<usize>()?))
}

/// Extract an optional `u64` parameter while strictly rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_opt_u64_no_bool(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<u64>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if is_py_or_np_bool(val) {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a non-negative integer, not bool"
        )));
    }
    Ok(Some(val.extract::<u64>()?))
}

/// Lazily construct a `polars.DataFrame` from a Python column dict (zero `unsafe`).
/// Raises `ImportError` (`ModuleNotFoundError`) if `polars` is not installed.
pub(crate) fn dict_to_polars<'py>(
    py: Python<'py>,
    col_dict: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let pl = py.import("polars")?;
    pl.getattr("DataFrame")?.call1((col_dict,))
}

/// Lazily construct a `pandas.DataFrame` from a Python column dict (zero `unsafe`).
/// Raises `ImportError` (`ModuleNotFoundError`) if `pandas` is not installed.
pub(crate) fn dict_to_pandas<'py>(
    py: Python<'py>,
    col_dict: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let pd = py.import("pandas")?;
    pd.getattr("DataFrame")?.call1((col_dict,))
}

/// Compute a `(p, 2)` confidence-interval matrix `[lower, upper]` at coverage `level in (0, 1)`.
///
/// Uses Student-$t$ critical values when `df_t` is `Some(df)` with `df > 0` and finite,
/// and standard Normal critical values otherwise.
pub(crate) fn compute_confint_matrix(
    coefficients: &[f64],
    std_errors: &[f64],
    df_t: Option<f64>,
    level: f64,
) -> SoResult<Mat<f64>> {
    if !level.is_finite() || level <= 0.0 || level >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "confidence level must lie strictly in (0, 1), got {level}"
        )));
    }
    if coefficients.len() != std_errors.len() {
        return Err(SoError::DimensionMismatch {
            context: "confint std_errors".to_owned(),
            expected: coefficients.len(),
            actual: std_errors.len(),
        });
    }
    let half_alpha = 0.5 * (1.0 - level);
    let crit = match df_t {
        Some(df) if df.is_finite() && df > 0.0 => StudentT::new(df)?.isf(half_alpha),
        _ => norm_isf(half_alpha),
    };
    let p = coefficients.len();
    Ok(Mat::from_fn(p, 2, |j, col| {
        let margin = crit * std_errors[j];
        if col == 0 {
            coefficients[j] - margin
        } else {
            coefficients[j] + margin
        }
    }))
}

/// Frozen Python summary table backed by [`so_core::SummaryTable`].
#[pyclass(frozen, name = "SummaryTable", module = "statoxide")]
pub(crate) struct PySummaryTable {
    inner: SummaryTable,
}

impl PySummaryTable {
    /// Wrap a native [`SummaryTable`] into a frozen Python handle.
    pub(crate) fn new(inner: SummaryTable) -> Self {
        Self { inner }
    }

    fn rows_column_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.inner.rows.len();
        let mut terms = Vec::with_capacity(n);
        let mut estimates = Vec::with_capacity(n);
        let mut std_errors = Vec::with_capacity(n);
        let mut statistics = Vec::with_capacity(n);
        let mut p_values = Vec::with_capacity(n);
        let mut conf_low = Vec::with_capacity(n);
        let mut conf_high = Vec::with_capacity(n);
        for row in &self.inner.rows {
            terms.push(row.name.clone());
            estimates.push(row.estimate);
            std_errors.push(row.std_error);
            statistics.push(row.statistic);
            p_values.push(row.p_value);
            conf_low.push(row.conf_int.lower);
            conf_high.push(row.conf_int.upper);
        }
        let out = PyDict::new(py);
        out.set_item("term", terms)?;
        out.set_item("estimate", vec_f64_to_pyarray1(py, estimates))?;
        out.set_item("std_error", vec_f64_to_pyarray1(py, std_errors))?;
        out.set_item("statistic", vec_f64_to_pyarray1(py, statistics))?;
        out.set_item("p_value", vec_f64_to_pyarray1(py, p_values))?;
        out.set_item("conf_low", vec_f64_to_pyarray1(py, conf_low))?;
        out.set_item("conf_high", vec_f64_to_pyarray1(py, conf_high))?;
        Ok(out)
    }

    fn rows_pylist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for row in &self.inner.rows {
            let d = PyDict::new(py);
            d.set_item("term", &row.name)?;
            d.set_item("estimate", row.estimate)?;
            d.set_item("std_error", row.std_error)?;
            d.set_item("statistic", row.statistic)?;
            d.set_item("p_value", row.p_value)?;
            d.set_item("conf_low", row.conf_int.lower)?;
            d.set_item("conf_high", row.conf_int.upper)?;
            d.set_item("conf_level", row.conf_int.level)?;
            list.append(d)?;
        }
        Ok(list)
    }
}

#[pymethods]
impl PySummaryTable {
    /// Table heading (e.g. `"Linear Regression Results"`).
    #[getter]
    fn title(&self) -> &str {
        &self.inner.title
    }

    /// Ordered `(metric, value)` model metadata pairs.
    #[getter]
    fn metadata(&self) -> Vec<(String, String)> {
        self.inner.metadata.clone()
    }

    /// Estimated parameter rows as a list of dicts.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.rows_pylist(py)
    }

    /// Footnotes attached to the summary table.
    #[getter]
    fn notes(&self) -> Vec<String> {
        self.inner.notes.clone()
    }

    /// Render the summary table as GitHub-Flavored Markdown.
    fn to_markdown(&self) -> String {
        self.inner.to_markdown()
    }

    /// Convert the summary table to a plain Python dict (`title`, `metadata`, `rows`, `notes`).
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("title", &self.inner.title)?;
        out.set_item("metadata", self.inner.metadata.clone())?;
        out.set_item("rows", self.rows_pylist(py)?)?;
        out.set_item("notes", self.inner.notes.clone())?;
        Ok(out)
    }

    /// Export coefficient rows as a `polars.DataFrame` (lazy import; zero `unsafe`).
    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.rows_column_dict(py)?;
        dict_to_polars(py, &cols)
    }

    /// Export coefficient rows as a `pandas.DataFrame` (lazy import; zero `unsafe`).
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.rows_column_dict(py)?;
        dict_to_pandas(py, &cols)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SummaryTable(title={:?}, n_rows={})",
            self.inner.title,
            self.inner.rows.len()
        )
    }
}

/// Crate-private trait deduplicating `.summary()`, `.tidy()`, `.glance()`, `.to_polars()`,
/// and `.to_pandas()` across frozen model result classes (`LinearResult`, `GlmResult`,
/// `FeOlsResult`, `IvResult`).
pub(crate) trait PyRichFit {
    fn summary_table(&self) -> SummaryTable;
    fn fit_diagnostics(&self) -> FitDiagnostics;
    fn term_names(&self) -> &[String];
    fn coefficients_slice(&self) -> &[f64];
    fn std_errors_slice(&self) -> &[f64];
    fn statistics_slice(&self) -> &[f64];
    fn p_values_slice(&self) -> &[f64];
    fn inference_df(&self) -> Option<f64>;

    fn extra_glance_fields<'py>(
        &self,
        _py: Python<'py>,
        _out: &Bound<'py, PyDict>,
    ) -> PyResult<()> {
        Ok(())
    }

    fn build_summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.summary_table())
    }

    fn build_tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("term", self.term_names().to_vec())?;
        out.set_item(
            "estimate",
            PyArray1::from_slice(py, self.coefficients_slice()),
        )?;
        out.set_item(
            "std_error",
            PyArray1::from_slice(py, self.std_errors_slice()),
        )?;
        out.set_item(
            "statistic",
            PyArray1::from_slice(py, self.statistics_slice()),
        )?;
        out.set_item("p_value", PyArray1::from_slice(py, self.p_values_slice()))?;
        if conf_int {
            let ci = compute_confint_matrix(
                self.coefficients_slice(),
                self.std_errors_slice(),
                self.inference_df(),
                level,
            )
            .map_err(so_err_to_py)?;
            let p = ci.nrows();
            let lo: Vec<f64> = (0..p).map(|j| ci[(j, 0)]).collect();
            let hi: Vec<f64> = (0..p).map(|j| ci[(j, 1)]).collect();
            out.set_item("conf_low", vec_f64_to_pyarray1(py, lo))?;
            out.set_item("conf_high", vec_f64_to_pyarray1(py, hi))?;
        }
        Ok(out)
    }

    fn build_glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = self.fit_diagnostics();
        let out = PyDict::new(py);
        out.set_item("n_obs", d.n_obs)?;
        out.set_item("df_model", d.df_model)?;
        out.set_item("df_resid", d.df_resid)?;
        out.set_item("log_likelihood", d.log_likelihood)?;
        out.set_item("aic", d.aic)?;
        out.set_item("bic", d.bic)?;
        out.set_item("r_squared", d.r_squared)?;
        out.set_item("adj_r_squared", d.adj_r_squared)?;
        out.set_item("converged", d.converged)?;
        out.set_item("iterations", d.iterations)?;
        out.set_item("weight_kind", weight_kind_label(d.weight_kind))?;
        out.set_item("n_raw", d.n_raw)?;
        out.set_item("n_active", d.n_active)?;
        out.set_item("n_eff", d.n_eff)?;
        self.extra_glance_fields(py, &out)?;
        Ok(out)
    }

    fn build_to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy(py, true, 0.95)?;
        dict_to_polars(py, &cols)
    }

    fn build_to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy(py, true, 0.95)?;
        dict_to_pandas(py, &cols)
    }
}
