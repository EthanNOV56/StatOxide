//! Thin PyO3 Python extension surface (`statoxide._core`) for StatOxide.
//!
//! Contains zero statistical algorithms: only audited Arrow C Data/Stream PyCapsule
//! ingestion (`arrow_bridge`), zero-copy NumPy <-> `LinearSpan` marshaling (`numpy_bridge`),
//! GIL release around native Rust compute, and submodule registrations for
//! `special`, `dist`, `linalg`, `formula`, `optim`, `infer`, `stats`, `reg`, `panel`,
//! `tsa`, `learners`, `causal`, `survival`, `multivar`, and `bayes`.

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
mod reg;
mod special;
mod stats;
mod survival;
mod tsa;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use so_core::{ColumnView, ConfInt, HacKernel, HypothesisTest, SoError};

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

/// Ingest any supported tabular object (Polars/PyArrow/Pandas DataFrame via Arrow PyCapsule
/// or Python dict of NumPy arrays/sequences) and return a diagnostic summary dict.
///
/// Keys: `nrows`, `ncols`, `columns`, `dtypes`, `null_counts`, `categories`.
#[pyfunction]
fn ingest_table_summary<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Python extension module: `statoxide._core`.
#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", so_core::VERSION)?;
    m.add("StatOxideError", py.get_type::<StatOxideError>())?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(ingest_table_summary, m)?)?;
    special::register(py, m)?;
    dist::register(py, m)?;
    linalg::register(py, m)?;
    formula::register(py, m)?;
    optim::register(py, m)?;
    infer::register(py, m)?;
    stats::register(py, m)?;
    reg::register(py, m)?;
    panel::register(py, m)?;
    tsa::register(py, m)?;
    learners::register(py, m)?;
    causal::register(py, m)?;
    survival::register(py, m)?;
    multivar::register(py, m)?;
    bayes::register(py, m)?;
    Ok(())
}
