//! Thin PyO3 Python extension surface (`statoxide._core`) for StatOxide.
//!
//! Contains zero statistical algorithms: only audited Arrow C Data/Stream PyCapsule
//! ingestion (`arrow_bridge`), zero-copy NumPy <-> `LinearSpan` marshaling (`numpy_bridge`),
//! GIL release around native Rust compute, and submodule registrations for
//! `special`, `dist`, `linalg`, `formula`, `optim`, `infer`, `post`, `stats`, `reg`, `panel`,
//! `tsa`, `learners`, `causal`, `survival`, `multivar`, `bayes`, `survey`, and `spatial`.

#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod arrow_bridge;
mod bayes;
mod causal;
mod dist;
mod formula;
mod infer;
mod learners;
mod linalg;
mod multivar;
mod numpy_bridge;
mod optim;
mod panel;
mod post;
mod reg;
mod result_common;
mod spatial;
mod special;
mod stats;
mod survey;
mod survival;
mod tsa;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyNotImplemented};
use so_core::{ColumnView, ConfInt, HacKernel, HypothesisTest, SoError};

/// Emit `from_dict`, [`result_common::PyReadonlyMapping`], and the single `#[pymethods]`
/// read-only `Mapping` + attribute-access (`__getattr__`, `__dir__`, `__repr__`) block for a
/// `#[pyclass(frozen, mapping, ...)]` struct holding `data: Py<PyDict>`.
///
/// Keeping the `#[pyclass(frozen, mapping, name = "...", module = "...")]` struct declaration
/// outside the macro preserves literal source visibility for surface-sync checks.
macro_rules! impl_frozen_dict_handle {
    (
        $rust_ty:ident,
        $py_name:literal
        $(, { $($extra:tt)* })?
        $(,)?
    ) => {
        impl $rust_ty {
            #[inline]
            fn from_dict(dict: ::pyo3::Bound<'_, ::pyo3::types::PyDict>) -> Self {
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

pub(crate) use impl_frozen_dict_handle;

pyo3::create_exception!(
    statoxide,
    StatOxideError,
    PyRuntimeError,
    "Base exception raised by StatOxide native kernels."
);

/// Convert a native [`SoError`] into a Python [`StatOxideError`].
pub(crate) fn so_err_to_py(err: SoError) -> PyErr {
    StatOxideError::new_err(err.to_string())
}

/// Convert a [`ConfInt`] into a Python dict `{lower, upper, level}`.
pub(crate) fn conf_int_to_dict<'py>(py: Python<'py>, ci: ConfInt) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("lower", ci.lower)?;
    out.set_item("upper", ci.upper)?;
    out.set_item("level", ci.level)?;
    Ok(out)
}

/// Convert a slice of [`ConfInt`] into a Python list of dicts.
pub(crate) fn conf_ints_to_pylist<'py>(
    py: Python<'py>,
    cis: &[ConfInt],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for &ci in cis {
        list.append(conf_int_to_dict(py, ci)?)?;
    }
    Ok(list)
}

/// Parse a HAC kernel name string into [`HacKernel`].
pub(crate) fn parse_hac_kernel(name: &str) -> PyResult<HacKernel> {
    match name.to_ascii_lowercase().as_str() {
        "bartlett" | "newey_west" | "newey-west" => Ok(HacKernel::Bartlett),
        "parzen" => Ok(HacKernel::Parzen),
        "quadratic_spectral" | "quadratic-spectral" | "qs" => Ok(HacKernel::QuadraticSpectral),
        other => Err(PyValueError::new_err(format!(
            "invalid HAC kernel `{other}` (expected 'bartlett', 'parzen', or 'quadratic_spectral')"
        ))),
    }
}

/// Parse optional `weights` values and optional `weight_type` string into typed [`so_core::Weights`].
///
/// - When `weights` is `None` and `weight_type` is `None` or `"uniform"`, returns `Weights::Uniform`.
/// - When `weights` is `Some(w)` and `weight_type` is `None`, defaults to `Weights::Analytic(w)`.
/// - Supports all four ADR-005 variants: `"uniform"`, `"analytic"` (`"aweight"`),
///   `"frequency"` (`"fweight"`), and `"sampling"` (`"pweight"`).
pub(crate) fn parse_typed_weights(
    weights: Option<Vec<f64>>,
    weight_type: Option<&str>,
) -> PyResult<so_core::Weights> {
    match (weights, weight_type.map(str::to_ascii_lowercase)) {
        (None, None) => Ok(so_core::Weights::Uniform),
        (None, Some(ref wt)) if matches!(wt.as_str(), "uniform" | "none") => {
            Ok(so_core::Weights::Uniform)
        }
        (None, Some(wt)) => Err(PyValueError::new_err(format!(
            "weight_type='{wt}' requires `weights` to be provided"
        ))),
        (Some(w), None) => Ok(so_core::Weights::Analytic(w)),
        (Some(w), Some(wt)) => match wt.as_str() {
            "uniform" => {
                if !w.is_empty() && w.iter().all(|&v| v == 1.0) {
                    Ok(so_core::Weights::Uniform)
                } else {
                    Err(PyValueError::new_err(
                        "weight_type='uniform' requires omitting `weights` or passing all-1.0 unit weights; use weight_type='analytic', 'frequency', or 'sampling'",
                    ))
                }
            }
            "analytic" | "aweight" | "precision" => Ok(so_core::Weights::Analytic(w)),
            "frequency" | "fweight" | "freq" => Ok(so_core::Weights::Frequency(w)),
            "sampling" | "pweight" | "survey" => Ok(so_core::Weights::Sampling(w)),
            other => Err(PyValueError::new_err(format!(
                "invalid weight_type `{other}` (expected 'uniform', 'analytic', 'frequency', or 'sampling')"
            ))),
        },
    }
}

/// Deferred cluster ID source for formula endpoints so table-named columns are included in
/// `Formula::materialize_with_aux` (`aux_table_cols`) BEFORE extracting integer codes on retained rows.
pub(crate) enum DeferredClusters {
    ColumnNames(Vec<String>),
    RawArrays(Vec<Vec<usize>>),
}

impl DeferredClusters {
    pub(crate) fn table_col_names(&self) -> &[String] {
        match self {
            Self::ColumnNames(names) => names.as_slice(),
            Self::RawArrays(_) => &[],
        }
    }

    pub(crate) fn resolve_on_rows(
        &self,
        view: &so_core::TableView<'_>,
        kept_rows: &[usize],
        orig_nrows: usize,
    ) -> so_core::SoResult<Vec<Vec<usize>>> {
        match self {
            Self::ColumnNames(names) => names
                .iter()
                .map(|name| extract_table_id_col_rows(view, name, kept_rows))
                .collect(),
            Self::RawArrays(ways) => {
                for (dim, w) in ways.iter().enumerate() {
                    if w.len() != orig_nrows {
                        return Err(SoError::DimensionMismatch {
                            context: format!("clusters dimension {dim}"),
                            expected: orig_nrows,
                            actual: w.len(),
                        });
                    }
                }
                if kept_rows.len() == orig_nrows {
                    Ok(ways.clone())
                } else {
                    Ok(ways
                        .iter()
                        .map(|w| kept_rows.iter().map(|&r| w[r]).collect())
                        .collect())
                }
            }
        }
    }
}

/// Deferred time ID source for formula endpoints (`DriscollKraay`).
pub(crate) enum DeferredTimeIds {
    ColumnName(String),
    RawArray(Vec<usize>),
}

impl DeferredTimeIds {
    pub(crate) fn table_col_name(&self) -> Option<&str> {
        match self {
            Self::ColumnName(name) => Some(name.as_str()),
            Self::RawArray(_) => None,
        }
    }

    pub(crate) fn resolve_on_rows(
        &self,
        view: &so_core::TableView<'_>,
        kept_rows: &[usize],
        orig_nrows: usize,
    ) -> so_core::SoResult<Vec<usize>> {
        match self {
            Self::ColumnName(name) => extract_table_id_col_rows(view, name, kept_rows),
            Self::RawArray(tids) => {
                if tids.len() != orig_nrows {
                    return Err(SoError::DimensionMismatch {
                        context: "time_ids".to_owned(),
                        expected: orig_nrows,
                        actual: tids.len(),
                    });
                }
                if kept_rows.len() == orig_nrows {
                    Ok(tids.clone())
                } else {
                    Ok(kept_rows.iter().map(|&r| tids[r]).collect())
                }
            }
        }
    }
}

/// Parse `clusters` as either table column name(s) (deferred until post-omission row alignment)
/// or raw integer array(s).
pub(crate) fn parse_deferred_clusters(
    obj: &Bound<'_, PyAny>,
    table: &so_core::Table,
    extract_arrays: fn(&Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>>,
) -> PyResult<DeferredClusters> {
    if let Ok(name) = obj.extract::<String>() {
        let _ = table.as_view().column(&name).map_err(so_err_to_py)?;
        return Ok(DeferredClusters::ColumnNames(vec![name]));
    }
    if let Ok(names) = obj.extract::<Vec<String>>() {
        if names.is_empty() {
            return Err(PyValueError::new_err(
                "clusters column name list must not be empty",
            ));
        }
        let view = table.as_view();
        for name in &names {
            let _ = view.column(name).map_err(so_err_to_py)?;
        }
        return Ok(DeferredClusters::ColumnNames(names));
    }
    Ok(DeferredClusters::RawArrays(extract_arrays(obj)?))
}

/// Parse `time_ids` as either a table column name (deferred until post-omission row alignment)
/// or a raw integer array.
pub(crate) fn parse_deferred_time_ids(
    obj: &Bound<'_, PyAny>,
    table: &so_core::Table,
    extract_array: fn(&Bound<'_, PyAny>) -> PyResult<Vec<usize>>,
) -> PyResult<DeferredTimeIds> {
    if let Ok(name) = obj.extract::<String>() {
        let _ = table.as_view().column(&name).map_err(so_err_to_py)?;
        return Ok(DeferredTimeIds::ColumnName(name));
    }
    Ok(DeferredTimeIds::RawArray(extract_array(obj)?))
}

/// Extract non-negative integer group codes from table column `col_name` strictly on `kept_rows`.
pub(crate) fn extract_table_id_col_rows(
    view: &so_core::TableView<'_>,
    col_name: &str,
    kept_rows: &[usize],
) -> so_core::SoResult<Vec<usize>> {
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53
    let col = view.column(col_name)?;
    let mut out = Vec::with_capacity(kept_rows.len());
    match col {
        ColumnView::I64(vals) => {
            for &r in kept_rows {
                let v = vals[r];
                let u = usize::try_from(v).map_err(|_| {
                    SoError::InvalidInput(format!(
                        "id column `{col_name}` must contain non-negative integers, got {v}"
                    ))
                })?;
                out.push(u);
            }
        }
        ColumnView::Categorical { codes, .. } => {
            for &r in kept_rows {
                let c = codes[r];
                let u = usize::try_from(c).map_err(|_| {
                    SoError::InvalidInput(format!(
                        "categorical id column `{col_name}` contains missing code {c}"
                    ))
                })?;
                out.push(u);
            }
        }
        ColumnView::F64(vals) => {
            for &r in kept_rows {
                let v = vals[r];
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: col_name.to_owned(),
                        index: r,
                    });
                }
                if !v.is_finite() || v < 0.0 || v.fract() != 0.0 || v > MAX_EXACT_F64_INT {
                    return Err(SoError::InvalidInput(format!(
                        "id column `{col_name}` must contain non-negative integer values, got {v}"
                    )));
                }
                out.push(v as usize);
            }
        }
        ColumnView::Bool(vals) => {
            for &r in kept_rows {
                out.push(usize::from(vals[r]));
            }
        }
    }
    Ok(out)
}

/// Run `Formula::validate_lossless_numeric_i64` while excluding auxiliary cluster/time table
/// columns from `.` wildcard expansion so auxiliary `I64` IDs never trigger spurious numeric checks.
pub(crate) fn validate_lossless_i64_excluding(
    parsed: &so_formula::Formula,
    context: &str,
    view: &so_core::TableView<'_>,
    aux_table_cols: &[&str],
) -> so_core::SoResult<()> {
    if parsed.contains_dot() && !aux_table_cols.is_empty() {
        let lhs_var = match &parsed.lhs {
            Some(so_formula::Factor::Var(v)) => Some(v.as_str()),
            _ => None,
        };
        let mut filtered_cols = Vec::new();
        for (name, col) in view.iter() {
            if !aux_table_cols.contains(&name) || lhs_var == Some(name) {
                filtered_cols.push((name, col));
            }
        }
        let filtered_view = so_core::TableView::from_columns(filtered_cols)?;
        parsed.validate_lossless_numeric_i64(context, &filtered_view)
    } else {
        parsed.validate_lossless_numeric_i64(context, view)
    }
}

/// Convert a [`HypothesisTest`] into a standardized Python dict.
pub(crate) fn hypothesis_test_to_dict<'py>(
    py: Python<'py>,
    ht: HypothesisTest,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("test_name", ht.test_name)?;
    out.set_item("statistic", ht.statistic)?;
    out.set_item("p_value", ht.p_value)?;
    out.set_item("df", ht.df)?;
    out.set_item("alternative", ht.alternative.to_string())?;
    out.set_item("estimate", ht.estimate)?;
    out.set_item("null_value", ht.null_value)?;
    match ht.conf_int {
        Some(ci) => out.set_item("conf_int", conf_int_to_dict(py, ci)?)?,
        None => out.set_item("conf_int", py.None())?,
    }
    Ok(out)
}

/// Return the StatOxide native core version string.
#[pyfunction]
fn version() -> &'static str {
    so_core::VERSION
}

/// Frozen rich result handle returned by `ingest_table_summary`.
#[pyclass(frozen, mapping, name = "TableSummaryResult", module = "statoxide")]
struct PyTableSummaryResult {
    data: Py<PyDict>,
}

impl_frozen_dict_handle!(PyTableSummaryResult, "TableSummaryResult", {
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other_handle) = other.cast::<Self>() {
            let eq = self
                .data
                .bind(py)
                .as_any()
                .eq(other_handle.get().data.bind(py))?;
            return Ok(PyBool::new(py, eq).to_owned().into_any().unbind());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }
});

/// Ingest any supported tabular object (Polars/PyArrow/Pandas DataFrame via Arrow PyCapsule
/// or Python dict of NumPy arrays/sequences) and return a diagnostic summary handle.
///
/// Keys: `nrows`, `ncols`, `columns`, `dtypes`, `null_counts`, `categories`.
#[pyfunction]
fn ingest_table_summary<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<PyTableSummaryResult> {
    let table = arrow_bridge::extract_table(py, data)?;
    let view = table.as_view();

    let columns: Vec<&str> = view.column_names();
    let dtypes = PyDict::new(py);
    let null_counts = PyDict::new(py);
    let categories = PyDict::new(py);

    for (name, col) in view.iter() {
        dtypes.set_item(name, col.dtype_name())?;
        let nulls = match col {
            ColumnView::F64(s) => s.iter().filter(|v| v.is_nan()).count(),
            ColumnView::I64(_) | ColumnView::Bool(_) => 0,
            ColumnView::Categorical { codes, levels } => {
                categories.set_item(name, levels.to_vec())?;
                codes.iter().filter(|&&c| c < 0).count()
            }
        };
        null_counts.set_item(name, nulls)?;
    }

    let out = PyDict::new(py);
    out.set_item("nrows", view.nrows())?;
    out.set_item("ncols", view.ncols())?;
    out.set_item("columns", columns)?;
    out.set_item("dtypes", dtypes)?;
    out.set_item("null_counts", null_counts)?;
    out.set_item("categories", categories)?;
    Ok(PyTableSummaryResult::from_dict(out))
}

/// Python extension module: `statoxide._core`.
#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", so_core::VERSION)?;
    m.add("StatOxideError", py.get_type::<StatOxideError>())?;
    m.add_class::<result_common::PySummaryTable>()?;
    m.add_class::<result_common::PyHypothesisTestResult>()?;
    m.add_class::<PyTableSummaryResult>()?;
    m.add_function(wrap_pyfunction!(result_common::etable, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(ingest_table_summary, m)?)?;
    special::register(py, m)?;
    dist::register(py, m)?;
    linalg::register(py, m)?;
    formula::register(py, m)?;
    optim::register(py, m)?;
    infer::register(py, m)?;
    post::register(py, m)?;
    stats::register(py, m)?;
    reg::register(py, m)?;
    panel::register(py, m)?;
    tsa::register(py, m)?;
    learners::register(py, m)?;
    causal::register(py, m)?;
    survival::register(py, m)?;
    multivar::register(py, m)?;
    bayes::register(py, m)?;
    survey::register(py, m)?;
    spatial::register(py, m)?;
    Ok(())
}
