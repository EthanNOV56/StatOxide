//! Shared rich result infrastructure for frozen Python model handles (`statoxide`).
//!
//! Provides:
//! - [`PySummaryTable`]: frozen Python wrapper over [`so_core::SummaryTable`] with
//!   `.title`, `.metadata`, `.rows`, `.notes`, `__str__`, `__repr__`, `.to_markdown()`,
//!   `.to_dict()`, and zero-`unsafe` lazy `.to_polars()` / `.to_pandas()`.
//! - [`PyRichFit`]: crate-private trait deduplicating `.summary()`, `.tidy()`, `.glance()`,
//!   `.to_polars()`, and `.to_pandas()` across frozen model result classes (`LinearResult`,
//!   `GlmResult`, `FeOlsResult`, `IvResult`, `CoxPhResult`, `AftResult`).
//! - [`compute_confint_matrix`]: shared `(p, 2)` Student-$t$ / Normal confidence-interval builder.

use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyAttributeError, PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyIterator, PyList, PyString};
use so_core::{
    CoefficientRow, ConfInt, FitDiagnostics, FixedEffectsDisplay, HypothesisTest,
    InterceptPosition, MissingPolicy, ModelColumn, SoError, SoResult, StarPreset, SummaryTable,
    TableFormat, TabularFit, UncertaintyDisplay, WeightKind, etable as core_etable,
};
use so_dist::{ContinuousDist, StudentT};
use so_formula::FormulaEncoding;
use so_linalg::Mat;
use so_special::norm_isf;

use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_design_2d, reject_numpy_masked, vec_f64_to_pyarray1,
};
use crate::panel::{
    PyFeGlmResult, PyFeNegBinResult, PyFeOlsResult, PyFixestMultiResult, PyIvResult,
};
use crate::reg::{PyGlmResult, PyLinearResult};
use crate::so_err_to_py;
use crate::survival::{PyAftResult, PyCoxPhResult};

/// Parse a missing-value policy string (`"omit"`, `"raise"`, or `"propagate"`).
pub(crate) fn parse_missing_policy(name: &str) -> PyResult<MissingPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "omit" | "drop" => Ok(MissingPolicy::Omit),
        "raise" => Ok(MissingPolicy::Raise),
        "propagate" => Ok(MissingPolicy::Propagate),
        other => Err(PyValueError::new_err(format!(
            "invalid missing policy `{other}` (expected 'omit', 'raise', or 'propagate')"
        ))),
    }
}

/// Parse an optional missing-value policy string with an explicit default.
pub(crate) fn parse_opt_missing_policy(
    name: Option<&str>,
    default: MissingPolicy,
) -> PyResult<MissingPolicy> {
    match name {
        Some(s) => parse_missing_policy(s),
        None => Ok(default),
    }
}

/// Build a [`SummaryTable`] using asymptotic Normal 95% confidence intervals for models whose
/// Rust fit struct does not already provide a `.summary()` builder (e.g., ARIMA, GARCH, SEM).
#[allow(
    clippy::too_many_arguments,
    reason = "shared summary-table builder for ARIMA/GARCH/SEM rich Python result handles"
)]
pub(crate) fn build_normal_summary_table(
    title: impl Into<String>,
    metadata: Vec<(String, String)>,
    names: &[String],
    estimates: &[f64],
    std_errors: &[f64],
    statistics: &[f64],
    p_values: &[f64],
    notes: Vec<String>,
) -> SummaryTable {
    let z = norm_isf(0.025);
    let mut table = SummaryTable::new(title);
    table.metadata = metadata;
    table.notes = notes;
    let n = names
        .len()
        .min(estimates.len())
        .min(std_errors.len())
        .min(statistics.len())
        .min(p_values.len());
    table.rows = (0..n)
        .map(|i| {
            let est = estimates[i];
            let se = std_errors[i];
            let margin = if se.is_finite() { z * se } else { f64::NAN };
            CoefficientRow {
                name: names[i].clone(),
                estimate: est,
                std_error: se,
                statistic: statistics[i],
                p_value: p_values[i],
                conf_int: ConfInt {
                    lower: est - margin,
                    upper: est + margin,
                    level: 0.95,
                },
            }
        })
        .collect();
    table
}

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

pub(crate) fn is_py_or_np_bool(obj: &Bound<'_, PyAny>) -> bool {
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

/// Reject masked arrays, scalar `bool`/`np.bool_`, and 1D/2D/3D boolean NumPy arrays.
pub(crate) fn reject_bool_sequence(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    reject_numpy_masked(obj, name)?;
    if is_py_or_np_bool(obj)
        || obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok()
        || obj.extract::<PyReadonlyArray2<'_, bool>>().is_ok()
        || obj.extract::<PyReadonlyArray3<'_, bool>>().is_ok()
    {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be numeric, not bool"
        )));
    }
    Ok(())
}

/// Extract a 1D `Vec<f64>` while strictly rejecting scalars, `bool`/`np.bool_`, `ndarray[bool]`,
/// masked arrays, and Python sequences containing any boolean element.
pub(crate) fn extract_f64_vec_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    reject_bool_sequence(obj, name)?;
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a numeric 1D array or sequence, not str/bytes"
        )));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&v| f64::from(v)).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| f64::from(v)).collect());
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("`{name}` must be a 1D numeric array or sequence"))
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        out.push(extract_f64_no_bool_py(&elem)?);
    }
    Ok(out)
}

/// Extract a 1D `Vec<usize>` while strictly rejecting scalars, `bool`/`np.bool_`, `ndarray[bool]`,
/// masked arrays, negative integers, floats, and Python sequences containing any boolean element.
pub(crate) fn extract_usize_vec_no_bool(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<usize>> {
    reject_bool_sequence(obj, name)?;
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a 1D sequence of non-negative integers, not str/bytes"
        )));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, usize>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            let u = usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("`{name}` requires non-negative integers, got {v}"))
            })?;
            out.push(u);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            let u = usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("`{name}` requires non-negative integers, got {v}"))
            })?;
            out.push(u);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            let u = usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("`{name}` integer {v} exceeds usize::MAX"))
            })?;
            out.push(u);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u32>>() {
        return Ok(arr.as_array().iter().map(|&v| v as usize).collect());
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "`{name}` must be a 1D sequence of non-negative integers"
        ))
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        out.push(extract_usize_no_bool_py(&elem)?);
    }
    Ok(out)
}

/// PyO3 `from_py_with` extractor for `usize` rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_usize_no_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(
            "expected a non-negative integer, not bool",
        ));
    }
    obj.extract::<usize>()
}

/// PyO3 `from_py_with` extractor for `Option<usize>` rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_opt_usize_no_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if obj.is_none() {
        return Ok(None);
    }
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(
            "expected a non-negative integer or None, not bool",
        ));
    }
    Ok(Some(obj.extract::<usize>()?))
}

/// PyO3 `from_py_with` extractor for `u64` rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_u64_no_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<u64> {
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(
            "expected a non-negative integer, not bool",
        ));
    }
    obj.extract::<u64>()
}

/// PyO3 `from_py_with` extractor for `f64` rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_f64_no_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err("expected a float, not bool"));
    }
    obj.extract::<f64>()
}

/// PyO3 `from_py_with` extractor for `Option<f64>` rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_opt_f64_no_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if obj.is_none() {
        return Ok(None);
    }
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err("expected a float or None, not bool"));
    }
    Ok(Some(obj.extract::<f64>()?))
}

/// PyO3 `from_py_with` extractor for strict `bool` (accepts only Python `bool` / `np.bool_`).
pub(crate) fn extract_strict_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err("expected a bool"));
    }
    obj.extract::<bool>()
}

/// PyO3 `from_py_with` extractor for `Option<bool>` (accepts only `bool` / `np.bool_` / `None`).
pub(crate) fn extract_opt_strict_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    if obj.is_none() {
        return Ok(None);
    }
    if !is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err("expected a bool or None"));
    }
    Ok(Some(obj.extract::<bool>()?))
}

/// Reject 1D `bool` / `np.bool_` arrays or Python sequences containing booleans before extracting
/// an [`Array1F64`] (zero-copy on contiguous `float64` NumPy arrays).
pub(crate) fn extract_array1_f64_no_bool<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Array1F64<'py>> {
    reject_numpy_masked(obj, name)?;
    if obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok() || is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a 1D numeric float64 array or sequence, not bool"
        )));
    }
    if obj.extract::<PyReadonlyArray1<'_, f64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i32>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, f32>>().is_err()
        && let Ok(iter) = obj.try_iter()
    {
        for item in iter {
            let elem = item?;
            if is_py_or_np_bool(&elem) {
                return Err(PyTypeError::new_err(format!(
                    "`{name}` elements must be numeric, not bool"
                )));
            }
        }
    }
    Array1F64::extract(obj)
}

/// Reject 2D `bool` / `np.bool_` arrays or nested Python sequences containing booleans before
/// extracting an [`Array2F64`] (zero-copy on C/F-contiguous `float64` 2D NumPy arrays).
pub(crate) fn extract_design_2d_no_bool<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Array2F64<'py>> {
    reject_numpy_masked(obj, name)?;
    if obj.extract::<PyReadonlyArray2<'_, bool>>().is_ok()
        || obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok()
        || is_py_or_np_bool(obj)
    {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a numeric 2D matrix, not bool"
        )));
    }
    if obj.extract::<PyReadonlyArray2<'_, f64>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, i32>>().is_err()
        && obj.extract::<PyReadonlyArray2<'_, f32>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, f64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i64>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, i32>>().is_err()
        && obj.extract::<PyReadonlyArray1<'_, f32>>().is_err()
        && let Ok(iter) = obj.try_iter()
    {
        for item in iter {
            let row = item?;
            if is_py_or_np_bool(&row) {
                return Err(PyTypeError::new_err(format!(
                    "`{name}` elements must be numeric, not bool"
                )));
            }
            if let Ok(inner) = row.try_iter() {
                for cell in inner {
                    let c = cell?;
                    if is_py_or_np_bool(&c) {
                        return Err(PyTypeError::new_err(format!(
                            "`{name}` elements must be numeric, not bool"
                        )));
                    }
                }
            }
        }
    }
    extract_design_2d(obj)
}

/// PyO3 `from_py_with` extractor for `(usize, usize, usize)` rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_usize_tuple3_no_bool_py(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize, usize)> {
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("expected a 3-tuple of non-negative integers"))?
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "expected a 3-tuple of non-negative integers, got length {}",
            items.len()
        )));
    }
    Ok((
        extract_usize_no_bool_py(&items[0])?,
        extract_usize_no_bool_py(&items[1])?,
        extract_usize_no_bool_py(&items[2])?,
    ))
}

/// PyO3 `from_py_with` extractor for `(usize, usize, usize, usize)` rejecting Python `bool` / `np.bool_`.
pub(crate) fn extract_usize_tuple4_no_bool_py(
    obj: &Bound<'_, PyAny>,
) -> PyResult<(usize, usize, usize, usize)> {
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("expected a 4-tuple of non-negative integers"))?
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "expected a 4-tuple of non-negative integers, got length {}",
            items.len()
        )));
    }
    Ok((
        extract_usize_no_bool_py(&items[0])?,
        extract_usize_no_bool_py(&items[1])?,
        extract_usize_no_bool_py(&items[2])?,
        extract_usize_no_bool_py(&items[3])?,
    ))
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

/// Shared read-only `Mapping`-compatibility contract for frozen Python rich result handles.
///
/// Implementing this trait lets a `#[pyclass(frozen, mapping, ...)]` handle expose exact
/// Python read-only `dict` semantics (`__getitem__`, `__contains__`, `__len__`, `__iter__`,
/// `keys`, `values`, `items`, `get`) alongside `.to_dict()` without requiring
/// `pyo3/multiple-pymethods`.
pub(crate) trait PyReadonlyMapping {
    /// Materialize a fresh plain Python `dict` copy of this handle's public fields.
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>;

    /// Optional static key list so `__len__`, `__contains__`, `__iter__`, and `keys()`
    /// execute in O(1) without materializing NumPy arrays.
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        None
    }
}

/// Shared `__getitem__` helper for [`PyReadonlyMapping`] handles.
pub(crate) fn mapping_getitem<'py, T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'py>,
    key: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(keys) = handle.mapping_keys() {
        let _ = key.hash()?;
        let present = key.extract::<&str>().is_ok_and(|s| keys.contains(&s));
        if !present {
            return Err(PyKeyError::new_err((key.clone().unbind(),)));
        }
    }
    let dict = handle.mapping_dict(py)?;
    match dict.get_item(key)? {
        Some(val) => Ok(val),
        None => Err(PyKeyError::new_err((key.clone().unbind(),))),
    }
}

/// Shared `__contains__` helper for [`PyReadonlyMapping`] handles.
pub(crate) fn mapping_contains<T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'_>,
    key: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    if let Some(keys) = handle.mapping_keys() {
        let _ = key.hash()?;
        return Ok(key.extract::<&str>().is_ok_and(|s| keys.contains(&s)));
    }
    handle.mapping_dict(py)?.contains(key)
}

/// Shared `__len__` helper for [`PyReadonlyMapping`] handles.
pub(crate) fn mapping_len<T: PyReadonlyMapping>(handle: &T, py: Python<'_>) -> PyResult<usize> {
    if let Some(keys) = handle.mapping_keys() {
        return Ok(keys.len());
    }
    Ok(handle.mapping_dict(py)?.len())
}

/// Shared `keys()` helper for [`PyReadonlyMapping`] handles.
pub(crate) fn mapping_keys<'py, T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyList>> {
    if let Some(keys) = handle.mapping_keys() {
        return PyList::new(py, keys);
    }
    Ok(handle.mapping_dict(py)?.keys())
}

/// Shared `__iter__` helper for [`PyReadonlyMapping`] handles (iterates over string keys).
pub(crate) fn mapping_iter<'py, T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyIterator>> {
    mapping_keys(handle, py)?.try_iter()
}

/// Shared `values()` helper for [`PyReadonlyMapping`] handles.
pub(crate) fn mapping_values<'py, T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyList>> {
    Ok(handle.mapping_dict(py)?.values())
}

/// Shared `items()` helper for [`PyReadonlyMapping`] handles.
pub(crate) fn mapping_items<'py, T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyList>> {
    Ok(handle.mapping_dict(py)?.items())
}

/// Shared `get(key, default=None)` helper for [`PyReadonlyMapping`] handles.
pub(crate) fn mapping_get<'py, T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'py>,
    key: &Bound<'py, PyAny>,
    default: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(keys) = handle.mapping_keys() {
        let _ = key.hash()?;
        let present = key.extract::<&str>().is_ok_and(|s| keys.contains(&s));
        if !present {
            return Ok(match default {
                Some(d) => d.clone(),
                None => py.None().into_bound(py),
            });
        }
    }
    let dict = handle.mapping_dict(py)?;
    match dict.get_item(key)? {
        Some(val) => Ok(val),
        None => Ok(match default {
            Some(d) => d.clone(),
            None => py.None().into_bound(py),
        }),
    }
}

/// Invoke a custom `__repr__` formatter closure or function pointer without triggering
/// `clippy::redundant_closure_call` inside macro expansions.
pub(crate) fn format_repr_with<T>(val: &T, f: impl FnOnce(&T) -> String) -> String {
    f(val)
}

/// Default deterministic `__repr__` for [`PyReadonlyMapping`] handles when no custom
/// formatter is specified.
#[allow(
    dead_code,
    reason = "Track 5C Step 0 helper used by impl_readonly_mapping_pymethods! default-name arm"
)]
pub(crate) fn mapping_default_repr<T: PyReadonlyMapping>(
    handle: &T,
    py: Python<'_>,
    py_name: &str,
) -> PyResult<String> {
    let keys = mapping_keys(handle, py)?;
    let mut names = Vec::with_capacity(keys.len());
    for item in keys.iter() {
        names.push(item.str()?.to_str()?.to_owned());
    }
    Ok(format!("{py_name}(keys=[{}])", names.join(", ")))
}

/// Python attribute lookup helper for immutable dict-backed frozen handles.
///
/// Supports direct key access (`res.statistic`) and trailing-underscore fallback for
/// Python keywords or `Mapping` method names (`res.lambda_` -> `"lambda"`, `res.values_` -> `"values"`).
#[allow(
    dead_code,
    reason = "Track 5C Step 0 helper used by define_frozen_mapping_handle! across 5C-1..5C-4 batches"
)]
pub(crate) fn frozen_dict_getattr<'py>(
    dict: &Bound<'py, PyDict>,
    py_name: &str,
    attr: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if attr.starts_with("__") && attr.ends_with("__") {
        return Err(PyAttributeError::new_err(format!(
            "'{py_name}' object has no attribute '{attr}'"
        )));
    }
    if let Some(val) = dict.get_item(attr)? {
        return Ok(val);
    }
    if let Some(stripped) = attr.strip_suffix('_')
        && !stripped.is_empty()
        && let Some(val) = dict.get_item(stripped)?
    {
        return Ok(val);
    }
    Err(PyAttributeError::new_err(format!(
        "'{py_name}' object has no attribute '{attr}'"
    )))
}

/// Return sorted Python attribute names (mapping methods + public dict keys) for `__dir__`.
#[allow(
    dead_code,
    reason = "Track 5C Step 0 helper used by define_frozen_mapping_handle! across 5C-1..5C-4 batches"
)]
pub(crate) fn frozen_dict_dir<'py>(
    py: Python<'py>,
    dict: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyList>> {
    const MAPPING_ATTRS: &[&str] = &["get", "items", "keys", "to_dict", "values"];
    const PY_KEYWORDS: &[&str] = &[
        "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
        "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is",
        "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with",
        "yield",
    ];
    let mut names: Vec<String> = MAPPING_ATTRS.iter().map(|&s| s.to_owned()).collect();
    for k in dict.keys().iter() {
        if let Ok(ks) = k.extract::<String>() {
            if PY_KEYWORDS.contains(&ks.as_str()) || MAPPING_ATTRS.contains(&ks.as_str()) {
                names.push(format!("{ks}_"));
            } else {
                names.push(ks);
            }
        }
    }
    names.sort();
    names.dedup();
    PyList::new(py, names)
}

/// Deterministic `__repr__` formatter for immutable dict-backed frozen handles.
#[allow(
    dead_code,
    reason = "Track 5C Step 0 helper used by define_frozen_mapping_handle! across 5C-1..5C-4 batches"
)]
pub(crate) fn frozen_dict_repr(py_name: &str, dict: &Bound<'_, PyDict>) -> String {
    let mut names = Vec::with_capacity(dict.len());
    for k in dict.keys().iter() {
        if let Ok(s) = k.extract::<String>() {
            names.push(s);
        }
    }
    format!("{py_name}(keys=[{}])", names.join(", "))
}

/// Outer-wrapping declarative macro emitting ONE `#[pyo3::pymethods]` block containing the
/// full read-only `Mapping` surface (`to_dict`, `__getitem__`, `__contains__`, `__len__`,
/// `__iter__`, `keys`, `values`, `items`, `get`) plus `__repr__` and any custom `#[getter]`s
/// or methods.
///
/// Required because `so-py` compiles under PyO3 `0.28.3` + `abi3-py311` without the
/// `multiple-pymethods` feature.
macro_rules! impl_readonly_mapping_pymethods {
    (
        $ty:ty,
        repr = $repr_fn:expr
        $(, { $($extra:tt)* })?
        $(,)?
    ) => {
        #[::pyo3::pymethods]
        impl $ty {
            $($($extra)*)?

            fn to_dict<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyDict>> {
                crate::result_common::PyReadonlyMapping::mapping_dict(self, py)
            }

            fn __getitem__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
                key: &::pyo3::Bound<'py, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                crate::result_common::mapping_getitem(self, py, key)
            }

            fn __contains__(
                &self,
                py: ::pyo3::Python<'_>,
                key: &::pyo3::Bound<'_, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<bool> {
                crate::result_common::mapping_contains(self, py, key)
            }

            fn __len__(&self, py: ::pyo3::Python<'_>) -> ::pyo3::PyResult<usize> {
                crate::result_common::mapping_len(self, py)
            }

            fn __iter__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyIterator>> {
                crate::result_common::mapping_iter(self, py)
            }

            fn keys<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyList>> {
                crate::result_common::mapping_keys(self, py)
            }

            fn values<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyList>> {
                crate::result_common::mapping_values(self, py)
            }

            fn items<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyList>> {
                crate::result_common::mapping_items(self, py)
            }

            #[pyo3(signature = (key, default = None))]
            fn get<'py>(
                &self,
                py: ::pyo3::Python<'py>,
                key: &::pyo3::Bound<'py, ::pyo3::PyAny>,
                default: ::core::option::Option<&::pyo3::Bound<'py, ::pyo3::PyAny>>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                crate::result_common::mapping_get(self, py, key, default)
            }

            fn __repr__(&self) -> ::std::string::String {
                crate::result_common::format_repr_with(self, $repr_fn)
            }
        }
    };
    (
        $ty:ty,
        name = $py_name:literal
        $(, { $($extra:tt)* })?
        $(,)?
    ) => {
        #[::pyo3::pymethods]
        impl $ty {
            $($($extra)*)?

            fn to_dict<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyDict>> {
                crate::result_common::PyReadonlyMapping::mapping_dict(self, py)
            }

            fn __getitem__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
                key: &::pyo3::Bound<'py, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                crate::result_common::mapping_getitem(self, py, key)
            }

            fn __contains__(
                &self,
                py: ::pyo3::Python<'_>,
                key: &::pyo3::Bound<'_, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<bool> {
                crate::result_common::mapping_contains(self, py, key)
            }

            fn __len__(&self, py: ::pyo3::Python<'_>) -> ::pyo3::PyResult<usize> {
                crate::result_common::mapping_len(self, py)
            }

            fn __iter__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyIterator>> {
                crate::result_common::mapping_iter(self, py)
            }

            fn keys<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyList>> {
                crate::result_common::mapping_keys(self, py)
            }

            fn values<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyList>> {
                crate::result_common::mapping_values(self, py)
            }

            fn items<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyList>> {
                crate::result_common::mapping_items(self, py)
            }

            #[pyo3(signature = (key, default = None))]
            fn get<'py>(
                &self,
                py: ::pyo3::Python<'py>,
                key: &::pyo3::Bound<'py, ::pyo3::PyAny>,
                default: ::core::option::Option<&::pyo3::Bound<'py, ::pyo3::PyAny>>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                crate::result_common::mapping_get(self, py, key, default)
            }

            fn __repr__(&self, py: ::pyo3::Python<'_>) -> ::pyo3::PyResult<::std::string::String> {
                crate::result_common::mapping_default_repr(self, py, $py_name)
            }
        }
    };
}

#[allow(
    unused_imports,
    reason = "Track 5C Step 0 macro exported for rich mapping handles"
)]
pub(crate) use impl_readonly_mapping_pymethods;

/// Define a frozen, read-only `Mapping`-compatible Python rich handle backed by an immutable
/// `Py<PyDict>` with automatic attribute access (`res.<field>`, with trailing-`_` fallback for
/// Python keywords / `Mapping` methods), `__dir__`, deterministic `__repr__`, and copy-safe
/// `to_dict()`.
#[allow(
    unused_macros,
    reason = "Track 5C Step 0 macro exported for 5C-1..5C-4 legacy PyDict handle renovation"
)]
macro_rules! define_frozen_mapping_handle {
    (
        $rust_ty:ident,
        name = $py_name:literal,
        module = $py_mod:literal,
        doc = $doc:literal
        $(, { $($extra:tt)* })?
        $(,)?
    ) => {
        #[doc = $doc]
        #[::pyo3::pyclass(frozen, mapping, name = $py_name, module = $py_mod)]
        pub(crate) struct $rust_ty {
            data: ::pyo3::Py<::pyo3::types::PyDict>,
        }

        impl $rust_ty {
            #[inline]
            pub(crate) fn from_dict(dict: ::pyo3::Bound<'_, ::pyo3::types::PyDict>) -> Self {
                Self {
                    data: dict.unbind(),
                }
            }
        }

        impl crate::result_common::PyReadonlyMapping for $rust_ty {
            fn mapping_dict<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyDict>> {
                self.data.bind(py).copy()
            }
        }

        #[::pyo3::pymethods]
        impl $rust_ty {
            $($($extra)*)?

            fn to_dict<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyDict>> {
                self.data.bind(py).copy()
            }

            fn __getitem__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
                key: &::pyo3::Bound<'py, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                match self.data.bind(py).get_item(key)? {
                    ::core::option::Option::Some(val) => ::core::result::Result::Ok(val),
                    ::core::option::Option::None => {
                        ::core::result::Result::Err(::pyo3::exceptions::PyKeyError::new_err((
                            key.clone().unbind(),
                        )))
                    }
                }
            }

            fn __contains__(
                &self,
                py: ::pyo3::Python<'_>,
                key: &::pyo3::Bound<'_, ::pyo3::PyAny>,
            ) -> ::pyo3::PyResult<bool> {
                self.data.bind(py).contains(key)
            }

            fn __len__(&self, py: ::pyo3::Python<'_>) -> usize {
                self.data.bind(py).len()
            }

            fn __iter__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyIterator>> {
                self.data.bind(py).keys().try_iter()
            }

            fn keys<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::Bound<'py, ::pyo3::types::PyList> {
                self.data.bind(py).keys()
            }

            fn values<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::Bound<'py, ::pyo3::types::PyList> {
                self.data.bind(py).values()
            }

            fn items<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::Bound<'py, ::pyo3::types::PyList> {
                self.data.bind(py).items()
            }

            #[pyo3(signature = (key, default = None))]
            fn get<'py>(
                &self,
                py: ::pyo3::Python<'py>,
                key: &::pyo3::Bound<'py, ::pyo3::PyAny>,
                default: ::core::option::Option<&::pyo3::Bound<'py, ::pyo3::PyAny>>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                match self.data.bind(py).get_item(key)? {
                    ::core::option::Option::Some(val) => ::core::result::Result::Ok(val),
                    ::core::option::Option::None => ::core::result::Result::Ok(match default {
                        ::core::option::Option::Some(d) => d.clone(),
                        ::core::option::Option::None => py.None().into_bound(py),
                    }),
                }
            }

            fn __getattr__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
                name: &str,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::PyAny>> {
                crate::result_common::frozen_dict_getattr(self.data.bind(py), $py_name, name)
            }

            fn __dir__<'py>(
                &self,
                py: ::pyo3::Python<'py>,
            ) -> ::pyo3::PyResult<::pyo3::Bound<'py, ::pyo3::types::PyList>> {
                crate::result_common::frozen_dict_dir(py, self.data.bind(py))
            }

            fn __repr__(&self, py: ::pyo3::Python<'_>) -> ::std::string::String {
                crate::result_common::frozen_dict_repr($py_name, self.data.bind(py))
            }
        }
    };
}

#[allow(
    unused_imports,
    reason = "Track 5C Step 0 macro exported for 5C-1..5C-4 legacy PyDict handle renovation"
)]
pub(crate) use define_frozen_mapping_handle;

/// Canonical frozen rich result handle wrapping [`so_core::HypothesisTest`].
///
/// Provides typed Python attributes (`test_name`, `statistic`, `p_value`, `df`, `alternative`,
/// `estimate`, `null_value`, `conf_int`) and `.reject(alpha=0.05)` alongside 100% verbatim
/// read-only `Mapping` compatibility with legacy `hypothesis_test_to_dict`.
#[derive(Clone)]
#[pyclass(
    frozen,
    mapping,
    skip_from_py_object,
    name = "HypothesisTestResult",
    module = "statoxide"
)]
pub(crate) struct PyHypothesisTestResult {
    inner: HypothesisTest,
}

impl PyHypothesisTestResult {
    /// Wrap a native [`HypothesisTest`] into a frozen read-only mapping handle.
    #[allow(
        dead_code,
        reason = "Track 5C Step 0 constructor consumed by 5C-1..5C-4 batches"
    )]
    pub(crate) fn new(inner: HypothesisTest) -> Self {
        Self { inner }
    }

    /// Borrow the underlying native [`HypothesisTest`].
    #[allow(
        dead_code,
        reason = "Track 5C Step 0 accessor available for downstream Rust helpers"
    )]
    pub(crate) fn inner(&self) -> &HypothesisTest {
        &self.inner
    }
}

impl PyReadonlyMapping for PyHypothesisTestResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        crate::hypothesis_test_to_dict(py, self.inner.clone())
    }

    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(&[
            "test_name",
            "statistic",
            "p_value",
            "df",
            "alternative",
            "estimate",
            "null_value",
            "conf_int",
        ])
    }
}

impl_readonly_mapping_pymethods!(
    PyHypothesisTestResult,
    repr = |s: &Self| format!(
        "HypothesisTestResult(test_name={:?}, statistic={:.6}, p_value={:.6})",
        s.inner.test_name, s.inner.statistic, s.inner.p_value,
    ),
    {
        #[getter]
        fn test_name(&self) -> &str {
            &self.inner.test_name
        }

        #[getter]
        fn statistic(&self) -> f64 {
            self.inner.statistic
        }

        #[getter]
        fn p_value(&self) -> f64 {
            self.inner.p_value
        }

        #[getter]
        fn df(&self) -> Option<f64> {
            self.inner.df
        }

        #[getter]
        fn alternative(&self) -> String {
            self.inner.alternative.to_string()
        }

        #[getter]
        fn estimate(&self) -> Option<f64> {
            self.inner.estimate
        }

        #[getter]
        fn null_value(&self) -> Option<f64> {
            self.inner.null_value
        }

        #[getter]
        fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
            self.inner
                .conf_int
                .map(|ci| crate::conf_int_to_dict(py, ci))
                .transpose()
        }

        /// Return `True` if `p_value < alpha` (default `alpha = 0.05`).
        #[pyo3(signature = (alpha = 0.05))]
        fn reject(&self, alpha: f64) -> PyResult<bool> {
            if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
                return Err(PyValueError::new_err(format!(
                    "alpha must lie strictly in (0, 1), got {alpha}"
                )));
            }
            Ok(self.inner.p_value < alpha)
        }

        fn __str__(&self) -> String {
            format!(
                "{}: statistic = {:.6}, p-value = {:.6}",
                self.inner.test_name, self.inner.statistic, self.inner.p_value
            )
        }
    }
);

/// Parsed refit-free covariance override passed to `statoxide.etable(..., vcov=...)`.
#[derive(Clone)]
pub(crate) struct ParsedVcovOverride<'py> {
    pub(crate) vcov_kind: String,
    pub(crate) clusters: Option<Bound<'py, PyAny>>,
    pub(crate) max_lags: Option<usize>,
    pub(crate) kernel: String,
    pub(crate) small_sample_correction: Option<bool>,
    pub(crate) time_ids: Option<Bound<'py, PyAny>>,
    pub(crate) clip_psd: bool,
    pub(crate) n_boot: Option<usize>,
    pub(crate) seed: Option<u64>,
}

fn extract_strict_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    if !is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(format!("`{name}` must be a bool")));
    }
    obj.extract::<bool>()
}

fn parse_vcov_override<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Option<ParsedVcovOverride<'py>>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(kind) = obj.extract::<String>() {
        if kind.trim().is_empty() {
            return Err(PyValueError::new_err("vcov kind string must not be empty"));
        }
        return Ok(Some(ParsedVcovOverride {
            vcov_kind: kind,
            clusters: None,
            max_lags: None,
            kernel: "bartlett".to_owned(),
            small_sample_correction: None,
            time_ids: None,
            clip_psd: true,
            n_boot: None,
            seed: None,
        }));
    }
    let Ok(dict) = obj.cast::<PyDict>() else {
        return Err(PyTypeError::new_err(
            "vcov override must be None, a string (e.g. 'hc3'), or a dict of vcov options",
        ));
    };

    let mut vcov_kind: Option<String> = None;
    let mut clusters: Option<Bound<'py, PyAny>> = None;
    let mut max_lags: Option<usize> = None;
    let mut max_lags_set = false;
    let mut kernel: Option<String> = None;
    let mut small_sample_correction: Option<bool> = None;
    let mut ssc_set = false;
    let mut time_ids: Option<Bound<'py, PyAny>> = None;
    let mut clip_psd = true;
    let mut n_boot: Option<usize> = None;
    let mut seed: Option<u64> = None;

    for (k_obj, v_obj) in dict.iter() {
        let key = k_obj
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err("vcov override dict keys must be strings"))?;
        match key.as_str() {
            "vcov_kind" | "kind" | "vcov" => {
                if vcov_kind.is_some() {
                    return Err(PyValueError::new_err(
                        "vcov override dict specifies duplicate kind key ('vcov_kind'/'kind'/'vcov')",
                    ));
                }
                let s = v_obj.extract::<String>().map_err(|_| {
                    PyTypeError::new_err(format!("vcov override `{key}` must be a string"))
                })?;
                if s.trim().is_empty() {
                    return Err(PyValueError::new_err(format!(
                        "vcov override `{key}` must not be empty"
                    )));
                }
                vcov_kind = Some(s);
            }
            "clusters" => {
                if !v_obj.is_none() {
                    clusters = Some(v_obj);
                }
            }
            "max_lags" | "hac_lags" | "lags" => {
                if max_lags_set {
                    return Err(PyValueError::new_err(
                        "vcov override dict specifies duplicate lags key ('max_lags'/'hac_lags'/'lags')",
                    ));
                }
                max_lags_set = true;
                max_lags = extract_opt_usize_no_bool(Some(&v_obj), &key)?;
            }
            "kernel" | "hac_kernel" => {
                if kernel.is_some() {
                    return Err(PyValueError::new_err(
                        "vcov override dict specifies duplicate kernel key ('kernel'/'hac_kernel')",
                    ));
                }
                if !v_obj.is_none() {
                    kernel = Some(v_obj.extract::<String>().map_err(|_| {
                        PyTypeError::new_err(format!("vcov override `{key}` must be a string"))
                    })?);
                }
            }
            "small_sample_correction" | "ssc" => {
                if ssc_set {
                    return Err(PyValueError::new_err(
                        "vcov override dict specifies duplicate small_sample_correction/'ssc' key",
                    ));
                }
                ssc_set = true;
                if !v_obj.is_none() {
                    small_sample_correction = Some(extract_strict_bool(&v_obj, &key)?);
                }
            }
            "time_ids" => {
                if !v_obj.is_none() {
                    time_ids = Some(v_obj);
                }
            }
            "clip_psd" => {
                clip_psd = extract_strict_bool(&v_obj, "clip_psd")?;
            }
            "n_boot" => {
                n_boot = extract_opt_usize_no_bool(Some(&v_obj), "n_boot")?;
            }
            "seed" => {
                seed = extract_opt_u64_no_bool(Some(&v_obj), "seed")?;
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown vcov override key `{other}` (expected 'vcov_kind', 'clusters', 'max_lags', 'kernel', 'small_sample_correction', 'time_ids', 'clip_psd', 'n_boot', or 'seed')"
                )));
            }
        }
    }

    let Some(vcov_kind) = vcov_kind else {
        return Err(PyValueError::new_err(
            "vcov override dict requires `'vcov_kind'` (or `'kind'` / `'vcov'`)",
        ));
    };

    Ok(Some(ParsedVcovOverride {
        vcov_kind,
        clusters,
        max_lags,
        kernel: kernel.unwrap_or_else(|| "bartlett".to_owned()),
        small_sample_correction,
        time_ids,
        clip_psd,
        n_boot,
        seed,
    }))
}

fn resolve_per_model_vcov<'py>(
    vcov: Option<&Bound<'py, PyAny>>,
    n_models: usize,
) -> PyResult<Vec<Option<ParsedVcovOverride<'py>>>> {
    let Some(v_obj) = vcov else {
        return Ok(vec![None; n_models]);
    };
    if v_obj.is_none() {
        return Ok(vec![None; n_models]);
    }
    if v_obj.is_instance_of::<PyString>() || v_obj.is_instance_of::<PyDict>() {
        let parsed = parse_vcov_override(v_obj)?;
        return Ok(vec![parsed; n_models]);
    }
    if v_obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "vcov must be None, str, dict, or a sequence of per-model vcov specs, not bytes",
        ));
    }
    let iter = v_obj.try_iter().map_err(|_| {
        PyTypeError::new_err("vcov must be None, str, dict, or a sequence of per-model vcov specs")
    })?;
    let mut specs = Vec::with_capacity(n_models);
    for item in iter {
        let elem = item?;
        specs.push(parse_vcov_override(&elem)?);
    }
    if specs.len() != n_models {
        return Err(PyValueError::new_err(format!(
            "per-model `vcov` sequence length ({}) must match number of models ({n_models})",
            specs.len()
        )));
    }
    Ok(specs)
}

#[derive(FromPyObject)]
pub(crate) enum StarsArg {
    Bool(bool),
    Str(String),
}

impl Default for StarsArg {
    fn default() -> Self {
        Self::Str("default".to_owned())
    }
}

fn parse_table_format(name: &str) -> PyResult<TableFormat> {
    match name.to_ascii_lowercase().as_str() {
        "console" | "text" | "plain" => Ok(TableFormat::Console),
        "markdown" | "md" | "gfm" => Ok(TableFormat::Markdown),
        "latex" | "tex" => Ok(TableFormat::Latex),
        "html" => Ok(TableFormat::Html),
        "typst" | "typ" => Ok(TableFormat::Typst),
        other => Err(PyValueError::new_err(format!(
            "invalid table format `{other}` (expected 'console', 'markdown', 'latex', 'html', or 'typst')"
        ))),
    }
}

fn parse_star_preset(arg: Option<StarsArg>) -> PyResult<StarPreset> {
    match arg {
        None | Some(StarsArg::Bool(false)) => Ok(StarPreset::None),
        Some(StarsArg::Bool(true)) => Ok(StarPreset::RStats),
        Some(StarsArg::Str(s)) => match s.to_ascii_lowercase().as_str() {
            "default" | "r" | "r_stats" | "rstats" => Ok(StarPreset::RStats),
            "econometrics" | "econ" | "fixest" | "stata" => Ok(StarPreset::Econometrics),
            "none" | "off" | "false" => Ok(StarPreset::None),
            other => Err(PyValueError::new_err(format!(
                "invalid stars preset `{other}` (expected 'default', 'econometrics', 'none', bool, or None)"
            ))),
        },
    }
}

fn parse_uncertainty_display(name: &str) -> PyResult<UncertaintyDisplay> {
    match name.to_ascii_lowercase().as_str() {
        "se" | "std_error" | "std_errors" | "stderr" => Ok(UncertaintyDisplay::StdError),
        "stat" | "statistic" | "t" | "z" | "tstat" => Ok(UncertaintyDisplay::Statistic),
        "ci" | "conf_int" | "confint" => Ok(UncertaintyDisplay::ConfInt),
        "p" | "p_value" | "pvalue" | "pval" => Ok(UncertaintyDisplay::PValue),
        other => Err(PyValueError::new_err(format!(
            "invalid uncertainty display `{other}` (expected 'se', 'statistic', 'ci', or 'p_value')"
        ))),
    }
}

fn parse_intercept_position(name: &str) -> PyResult<InterceptPosition> {
    match name.to_ascii_lowercase().as_str() {
        "first" | "top" => Ok(InterceptPosition::First),
        "last" | "bottom" => Ok(InterceptPosition::Last),
        "as_seen" | "as-seen" | "preserve" | "none" => Ok(InterceptPosition::AsSeen),
        other => Err(PyValueError::new_err(format!(
            "invalid intercept_pos `{other}` (expected 'first', 'last', or 'as_seen')"
        ))),
    }
}

fn parse_fe_display(name: &str) -> PyResult<FixedEffectsDisplay> {
    match name.to_ascii_lowercase().as_str() {
        "checkmark" | "check" | "yes_no" | "yesno" => Ok(FixedEffectsDisplay::Check),
        "count" | "groups" | "n_groups" => Ok(FixedEffectsDisplay::Count),
        other => Err(PyValueError::new_err(format!(
            "invalid fe_display `{other}` (expected 'checkmark' or 'count')"
        ))),
    }
}

fn is_supported_model_handle(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyLinearResult>()
        || obj.is_instance_of::<PyGlmResult>()
        || obj.is_instance_of::<PyFeOlsResult>()
        || obj.is_instance_of::<PyFeGlmResult>()
        || obj.is_instance_of::<PyFeNegBinResult>()
        || obj.is_instance_of::<PyIvResult>()
        || obj.is_instance_of::<PyCoxPhResult>()
        || obj.is_instance_of::<PyAftResult>()
}

fn extract_model_handles<'py>(
    py: Python<'py>,
    models: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if let Ok(multi) = models.extract::<PyRef<'py, PyFixestMultiResult>>() {
        return multi.model_handles_bound(py);
    }
    if is_supported_model_handle(models) {
        return Ok(vec![models.clone()]);
    }
    if models.is_instance_of::<PyString>()
        || models.is_instance_of::<PyBytes>()
        || models.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "`models` must be a fitted model result, FixestMultiResult, or a sequence of fitted model results (LinearResult, GlmResult, FeOlsResult, FeGlmResult, FeNegBinResult, IvResult, CoxPhResult, AftResult)",
        ));
    }
    let iter = models.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`models` must be a fitted model result, FixestMultiResult, or a sequence of fitted model results (LinearResult, GlmResult, FeOlsResult, FeGlmResult, FeNegBinResult, IvResult, CoxPhResult, AftResult)",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        out.push(item?);
    }
    Ok(out)
}

fn extract_notes_arg(notes: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let Some(obj) = notes else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(single) = obj.extract::<String>() {
        return Ok(vec![single]);
    }
    if obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyDict>() {
        return Err(PyTypeError::new_err(
            "`notes` must be a string or a sequence of strings",
        ));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("`notes` must be a string or a sequence of strings"))?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let s = elem
            .extract::<String>()
            .map_err(|_| PyTypeError::new_err("each element in `notes` must be a string"))?;
        out.push(s);
    }
    Ok(out)
}

fn model_to_column(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    vcov_override: Option<&ParsedVcovOverride<'_>>,
) -> PyResult<ModelColumn> {
    if let Ok(lin) = obj.extract::<PyRef<'_, PyLinearResult>>() {
        return lin.to_model_column(py, vcov_override);
    }
    if let Ok(glm) = obj.extract::<PyRef<'_, PyGlmResult>>() {
        return glm.to_model_column(py, vcov_override);
    }
    if let Ok(fe) = obj.extract::<PyRef<'_, PyFeOlsResult>>() {
        return fe.to_model_column(py, vcov_override);
    }
    if let Ok(feg) = obj.extract::<PyRef<'_, PyFeGlmResult>>() {
        return feg.to_model_column(py, vcov_override);
    }
    if let Ok(fenb) = obj.extract::<PyRef<'_, PyFeNegBinResult>>() {
        return fenb.to_model_column(py, vcov_override);
    }
    if let Ok(iv) = obj.extract::<PyRef<'_, PyIvResult>>() {
        return iv.to_model_column(py, vcov_override);
    }
    if let Ok(cox) = obj.extract::<PyRef<'_, PyCoxPhResult>>() {
        return cox.to_model_column(vcov_override);
    }
    if let Ok(aft) = obj.extract::<PyRef<'_, PyAftResult>>() {
        return aft.to_model_column(vcov_override);
    }
    let ty = obj
        .get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_owned());
    Err(PyTypeError::new_err(format!(
        "etable() expected LinearResult, GlmResult, FeOlsResult, FeGlmResult, FeNegBinResult, IvResult, CoxPhResult, or AftResult, got `{ty}`"
    )))
}

/// Render a side-by-side multi-model publication table (`etable`) across one or more fitted
/// models (`LinearResult`, `GlmResult`, `FeOlsResult`, `IvResult`, `CoxPhResult`, `AftResult`)
/// in console, Markdown, LaTeX, HTML, or Typst format, with optional refit-free covariance switching.
#[pyfunction]
#[pyo3(signature = (
    models,
    *,
    names = None,
    title = None,
    fmt = "console",
    stars = Some(StarsArg::default()),
    uncertainty = "se",
    digits = None,
    vcov = None,
    keep = None,
    drop = None,
    rename = None,
    notes = None,
    intercept_pos = "first",
    fe_display = "checkmark",
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches public statoxide.etable publication-table keyword API"
)]
pub(crate) fn etable<'py>(
    py: Python<'py>,
    models: &Bound<'py, PyAny>,
    names: Option<Vec<String>>,
    title: Option<String>,
    fmt: &str,
    stars: Option<StarsArg>,
    uncertainty: &str,
    digits: Option<&Bound<'py, PyAny>>,
    vcov: Option<&Bound<'py, PyAny>>,
    keep: Option<Vec<String>>,
    drop: Option<Vec<String>>,
    rename: Option<&Bound<'py, PyDict>>,
    notes: Option<&Bound<'py, PyAny>>,
    intercept_pos: &str,
    fe_display: &str,
) -> PyResult<String> {
    let table_fmt = parse_table_format(fmt)?;
    let star_preset = parse_star_preset(stars)?;
    let unc_display = parse_uncertainty_display(uncertainty)?;
    let digits_val = extract_opt_usize_no_bool(digits, "digits")?.unwrap_or(4);
    let intercept_position = parse_intercept_position(intercept_pos)?;
    let fe_style = parse_fe_display(fe_display)?;
    let note_list = extract_notes_arg(notes)?;

    let rename_pairs: Vec<(String, String)> = match rename {
        Some(dict) => {
            let mut pairs = Vec::with_capacity(dict.len());
            for (k, v) in dict.iter() {
                let ks = k
                    .extract::<String>()
                    .map_err(|_| PyTypeError::new_err("`rename` keys must be strings"))?;
                let vs = v
                    .extract::<String>()
                    .map_err(|_| PyTypeError::new_err("`rename` values must be strings"))?;
                pairs.push((ks, vs));
            }
            pairs
        }
        None => Vec::new(),
    };

    let default_multi_names: Option<Vec<String>> = if names.is_none() {
        models
            .extract::<PyRef<'_, PyFixestMultiResult>>()
            .ok()
            .map(|m| m.model_names_vec())
    } else {
        None
    };
    let effective_names = names.or(default_multi_names);

    let handles = extract_model_handles(py, models)?;
    if handles.is_empty() {
        let _ = core_etable(&[]).map_err(so_err_to_py)?;
    }

    let vcov_overrides = resolve_per_model_vcov(vcov, handles.len())?;
    let mut columns = Vec::with_capacity(handles.len());
    for (handle, ov) in handles.iter().zip(vcov_overrides.iter()) {
        columns.push(model_to_column(py, handle, ov.as_ref())?);
    }

    let col_refs: Vec<&dyn TabularFit> = columns.iter().map(|c| c as &dyn TabularFit).collect();
    let mut table = core_etable(&col_refs).map_err(so_err_to_py)?;
    table = table
        .with_digits(digits_val)
        .map_err(so_err_to_py)?
        .with_stars(star_preset)
        .with_uncertainty(unc_display)
        .with_intercept_position(intercept_position)
        .with_fe_display(fe_style);

    if let Some(ref model_names) = effective_names {
        let refs: Vec<&str> = model_names.iter().map(String::as_str).collect();
        table = table.with_model_names(&refs).map_err(so_err_to_py)?;
    }
    if let Some(t) = title {
        table = table.with_title(t);
    }
    if let Some(k) = keep {
        table = table.with_keep(k);
    }
    if let Some(d) = drop {
        table = table.with_drop(d);
    }
    if !rename_pairs.is_empty() {
        table = table.with_rename(rename_pairs);
    }
    for note in note_list {
        table = table.with_note(note);
    }

    Ok(py.detach(|| table.render(table_fmt)))
}
