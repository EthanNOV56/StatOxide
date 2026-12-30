//! Python bindings (`statoxide.formula`) for `so-formula`.
//!
//! Materializes Wilkinson-Rogers / econometric FE / IV / mixed-effects formulas directly
//! from Arrow PyCapsule tables (Polars, PyArrow, Pandas) or NumPy dicts, exposes stateful
//! out-of-sample `FormulaEncoding`, `BSplineBasis`, `NaturalSplineBasis`, and `PolyState`
//! encoders, plus standalone basis and categorical contrast matrix constructors.

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use so_core::MissingPolicy;
use so_formula::{
    BSplineBasis, ContrastKind, Formula, FormulaEncoding, NaturalSplineBasis, PolyState,
    contrast_column_names,
};
use so_linalg::col_to_vec;

use crate::arrow_bridge::extract_table;
use crate::numpy_bridge::{Array1F64, mat_to_pyarray2, vec_f64_to_pyarray1, vec_i64_to_pyarray1};
use crate::so_err_to_py;

fn parse_missing_policy(name: &str) -> PyResult<MissingPolicy> {
    match name {
        "omit" | "drop" => Ok(MissingPolicy::Omit),
        "raise" => Ok(MissingPolicy::Raise),
        "propagate" => Ok(MissingPolicy::Propagate),
        other => Err(PyValueError::new_err(format!(
            "invalid missing policy `{other}` (expected 'omit', 'raise', or 'propagate')"
        ))),
    }
}

fn fe_groups_to_pydict<'py>(
    py: Python<'py>,
    fe_groups: Vec<(String, Vec<usize>)>,
) -> PyResult<Bound<'py, PyDict>> {
    let fe_dict = PyDict::new(py);
    for (name, codes) in fe_groups {
        let codes_i64: Vec<i64> = codes
            .into_iter()
            .map(|c| {
                i64::try_from(c)
                    .map_err(|_| PyValueError::new_err("fixed-effect group code exceeded i64::MAX"))
            })
            .collect::<PyResult<Vec<i64>>>()?;
        fe_dict.set_item(name, vec_i64_to_pyarray1(py, codes_i64))?;
    }
    Ok(fe_dict)
}

fn parse_contrast_kind(kind: &str, ref_level: usize) -> PyResult<ContrastKind> {
    match kind.to_ascii_lowercase().as_str() {
        "treatment" | "dummy" => Ok(ContrastKind::Treatment {
            reference: ref_level,
        }),
        "sum" | "deviation" => Ok(ContrastKind::Sum),
        "helmert" => Ok(ContrastKind::Helmert),
        "poly" | "polynomial" => Ok(ContrastKind::Poly),
        other => Err(PyValueError::new_err(format!(
            "invalid contrast kind `{other}` (expected 'treatment', 'sum', 'helmert', or 'poly')"
        ))),
    }
}

/// Fitted stateful formula encoding for leak-free out-of-sample design-matrix transformation.
#[pyclass(frozen, name = "FormulaEncoding", module = "statoxide.formula")]
struct PyFormulaEncoding {
    inner: FormulaEncoding,
}

#[pymethods]
impl PyFormulaEncoding {
    /// Fit a stateful `FormulaEncoding` against a Polars/Pandas/PyArrow table or dict.
    #[staticmethod]
    #[pyo3(signature = (formula, data, missing = "omit"))]
    fn fit(
        py: Python<'_>,
        formula: &str,
        data: &Bound<'_, PyAny>,
        missing: &str,
    ) -> PyResult<Self> {
        let policy = parse_missing_policy(missing)?;
        let table = extract_table(py, data)?;
        let dm = py
            .detach(|| {
                let parsed = Formula::parse(formula)?;
                parsed.materialize(&table.as_view(), policy)
            })
            .map_err(so_err_to_py)?;
        Ok(Self { inner: dm.encoding })
    }

    /// Transform new data into an aligned design matrix dict
    /// `{"y", "x", "col_names", "fe_groups", "kept_rows"}`.
    #[pyo3(signature = (data, missing = "omit"))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        missing: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let policy = parse_missing_policy(missing)?;
        let table = extract_table(py, data)?;
        let dm = py
            .detach(|| self.inner.transform_with_policy(&table.as_view(), policy))
            .map_err(so_err_to_py)?;

        let out = PyDict::new(py);
        match dm.y {
            Some(col) => out.set_item("y", vec_f64_to_pyarray1(py, col_to_vec(col.as_ref())))?,
            None => out.set_item("y", py.None())?,
        }
        out.set_item("x", mat_to_pyarray2(py, dm.x.as_ref())?)?;
        out.set_item("col_names", dm.col_names)?;
        out.set_item("fe_groups", fe_groups_to_pydict(py, dm.fe_groups)?)?;
        out.set_item("kept_rows", dm.kept_rows)?;
        Ok(out)
    }

    /// Ordered column names of the main design matrix `X`.
    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.inner.col_names().to_vec()
    }

    /// Whether the main design matrix includes an `(Intercept)` column.
    #[getter]
    fn has_intercept(&self) -> bool {
        self.inner.main.has_intercept
    }

    /// Number of columns in the main design matrix `X`.
    #[getter]
    fn n_cols(&self) -> usize {
        self.inner.col_names().len()
    }

    /// Original formula source string.
    #[getter]
    fn raw(&self) -> String {
        self.inner.raw.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "FormulaEncoding(formula={:?}, n_cols={}, has_intercept={})",
            self.inner.raw,
            self.inner.col_names().len(),
            self.inner.main.has_intercept
        )
    }
}

/// Stateful fitted B-spline regression basis matching R `splines::bs`.
#[pyclass(frozen, name = "BSplineBasis", module = "statoxide.formula")]
struct PyBSplineBasis {
    inner: BSplineBasis,
}

#[pymethods]
impl PyBSplineBasis {
    /// Fit a stateful B-spline basis on `x`.
    #[staticmethod]
    #[pyo3(signature = (x, df, degree = 3, include_intercept = false))]
    fn fit(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        df: usize,
        degree: usize,
        include_intercept: bool,
    ) -> PyResult<Self> {
        let x_holder = Array1F64::extract(x)?;
        let x_slice = x_holder.as_slice()?;
        let basis = py
            .detach(|| BSplineBasis::fit(x_slice, df, degree, include_intercept))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: basis })
    }

    /// Evaluate the fitted B-spline basis on `x_new`.
    fn eval<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x_holder = Array1F64::extract(x_new)?;
        let x_slice = x_holder.as_slice()?;
        let mat = py
            .detach(|| self.inner.eval(x_slice))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df()
    }

    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree()
    }

    #[getter]
    fn include_intercept(&self) -> bool {
        self.inner.include_intercept()
    }

    #[getter]
    fn boundary_knots(&self) -> (f64, f64) {
        let [lo, hi] = self.inner.boundary_knots();
        (lo, hi)
    }

    #[getter]
    fn interior_knots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.interior_knots().to_vec())
    }

    #[getter]
    fn knots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.knots().to_vec())
    }

    fn __repr__(&self) -> String {
        format!(
            "BSplineBasis(df={}, degree={}, include_intercept={})",
            self.inner.df(),
            self.inner.degree(),
            self.inner.include_intercept()
        )
    }
}

/// Stateful fitted natural cubic spline basis matching R `splines::ns`.
#[pyclass(frozen, name = "NaturalSplineBasis", module = "statoxide.formula")]
struct PyNaturalSplineBasis {
    inner: NaturalSplineBasis,
}

#[pymethods]
impl PyNaturalSplineBasis {
    /// Fit a stateful natural cubic spline basis on `x`.
    #[staticmethod]
    #[pyo3(signature = (x, df, include_intercept = false))]
    fn fit(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        df: usize,
        include_intercept: bool,
    ) -> PyResult<Self> {
        let x_holder = Array1F64::extract(x)?;
        let x_slice = x_holder.as_slice()?;
        let basis = py
            .detach(|| NaturalSplineBasis::fit(x_slice, df, include_intercept))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: basis })
    }

    /// Evaluate the fitted natural cubic spline basis on `x_new`.
    fn eval<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x_holder = Array1F64::extract(x_new)?;
        let x_slice = x_holder.as_slice()?;
        let mat = py
            .detach(|| self.inner.eval(x_slice))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Evaluate exact analytic second derivatives of every natural spline basis function on `x_new`.
    fn eval_second_deriv<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x_holder = Array1F64::extract(x_new)?;
        let x_slice = x_holder.as_slice()?;
        let mat = py
            .detach(|| self.inner.eval_second_deriv(x_slice))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df()
    }

    #[getter]
    fn include_intercept(&self) -> bool {
        self.inner.include_intercept()
    }

    #[getter]
    fn boundary_knots(&self) -> (f64, f64) {
        let [lo, hi] = self.inner.boundary_knots();
        (lo, hi)
    }

    #[getter]
    fn interior_knots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.interior_knots().to_vec())
    }

    fn __repr__(&self) -> String {
        format!(
            "NaturalSplineBasis(df={}, include_intercept={})",
            self.inner.df(),
            self.inner.include_intercept()
        )
    }
}

/// Stateful fitted orthogonal (or raw) polynomial basis matching R `stats::poly`.
#[pyclass(frozen, name = "PolyState", module = "statoxide.formula")]
struct PyPolyState {
    inner: PolyState,
}

#[pymethods]
impl PyPolyState {
    /// Fit a stateful orthogonal (or raw) polynomial basis on `x`.
    #[staticmethod]
    #[pyo3(signature = (x, degree, raw = false))]
    fn fit(py: Python<'_>, x: &Bound<'_, PyAny>, degree: usize, raw: bool) -> PyResult<Self> {
        let x_holder = Array1F64::extract(x)?;
        let x_slice = x_holder.as_slice()?;
        let state = py
            .detach(|| PolyState::fit(x_slice, degree, raw))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: state })
    }

    /// Evaluate the fitted polynomial basis on `x_new`.
    fn eval<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x_holder = Array1F64::extract(x_new)?;
        let x_slice = x_holder.as_slice()?;
        let mat = py
            .detach(|| self.inner.eval(x_slice))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree
    }

    #[getter]
    fn raw(&self) -> bool {
        self.inner.raw
    }

    fn __repr__(&self) -> String {
        format!(
            "PolyState(degree={}, raw={})",
            self.inner.degree, self.inner.raw
        )
    }
}

type MaterializeOutput<'py> = (
    Option<Bound<'py, PyArray1<f64>>>,
    Bound<'py, PyArray2<f64>>,
    Vec<String>,
    Bound<'py, PyDict>,
    Vec<usize>,
);

/// Parse and materialize a statistical formula against a Polars/Pandas/PyArrow table or dict.
///
/// Returns `(y, x, col_names, fe_groups, kept_rows)` where:
/// - `y`: 1D float64 NumPy array (or `None` for one-sided formulas)
/// - `x`: 2D C-contiguous float64 NumPy array of shape `(len(kept_rows), len(col_names))`
/// - `col_names`: ordered list of design matrix column names
/// - `fe_groups`: dict mapping fixed-effect dimension name to 1D int64 group codes
/// - `kept_rows`: list of original zero-based row indices retained after missing handling
#[pyfunction]
#[pyo3(signature = (formula, data, missing = "omit"))]
fn materialize_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    missing: &str,
) -> PyResult<MaterializeOutput<'py>> {
    let policy = parse_missing_policy(missing)?;
    let table = extract_table(py, data)?;
    let dm = py
        .detach(|| {
            let parsed = Formula::parse(formula)?;
            parsed.materialize(&table.as_view(), policy)
        })
        .map_err(so_err_to_py)?;

    let y_out =
        dm.y.map(|col| vec_f64_to_pyarray1(py, col_to_vec(col.as_ref())));
    let x_out = mat_to_pyarray2(py, dm.x.as_ref())?;
    let fe_dict = fe_groups_to_pydict(py, dm.fe_groups)?;
    Ok((y_out, x_out, dm.col_names, fe_dict, dm.kept_rows))
}

/// Fit a stateful `FormulaEncoding` against a Polars/Pandas/PyArrow table or dict.
#[pyfunction]
#[pyo3(signature = (formula, data, missing = "omit"))]
fn fit_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    missing: &str,
) -> PyResult<PyFormulaEncoding> {
    PyFormulaEncoding::fit(py, formula, data, missing)
}

/// Evaluate a B-spline regression basis matching R `splines::bs`.
#[pyfunction]
#[pyo3(signature = (x, df, degree = 3, include_intercept = false))]
fn bspline_basis<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: usize,
    degree: usize,
    include_intercept: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let mat = py
        .detach(|| {
            let basis = BSplineBasis::fit(x_slice, df, degree, include_intercept)?;
            basis.eval(x_slice)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Evaluate a natural cubic spline basis matching R `splines::ns`.
#[pyfunction]
#[pyo3(signature = (x, df, include_intercept = false))]
fn natural_spline_basis<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    df: usize,
    include_intercept: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let mat = py
        .detach(|| {
            let basis = NaturalSplineBasis::fit(x_slice, df, include_intercept)?;
            basis.eval(x_slice)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Evaluate an orthogonal (or raw) polynomial basis matching R `stats::poly`.
#[pyfunction]
#[pyo3(signature = (x, degree, raw = false))]
fn poly_basis<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    degree: usize,
    raw: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let mat = py
        .detach(|| {
            let state = PolyState::fit(x_slice, degree, raw)?;
            state.eval(x_slice)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Fit a stateful `BSplineBasis` encoder on `x` for consistent out-of-sample evaluation.
#[pyfunction]
#[pyo3(signature = (x, df, degree = 3, include_intercept = false))]
fn fit_bspline_basis(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    df: usize,
    degree: usize,
    include_intercept: bool,
) -> PyResult<PyBSplineBasis> {
    PyBSplineBasis::fit(py, x, df, degree, include_intercept)
}

/// Fit a stateful `NaturalSplineBasis` encoder on `x` for consistent out-of-sample evaluation.
#[pyfunction]
#[pyo3(signature = (x, df, include_intercept = false))]
fn fit_natural_spline_basis(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    df: usize,
    include_intercept: bool,
) -> PyResult<PyNaturalSplineBasis> {
    PyNaturalSplineBasis::fit(py, x, df, include_intercept)
}

/// Fit a stateful `PolyState` encoder on `x` for consistent out-of-sample evaluation.
#[pyfunction]
#[pyo3(signature = (x, degree, raw = false))]
fn fit_poly_basis(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    degree: usize,
    raw: bool,
) -> PyResult<PyPolyState> {
    PyPolyState::fit(py, x, degree, raw)
}

/// Frozen rich result handle returned by `contrast_matrix`.
#[pyclass(
    frozen,
    mapping,
    name = "ContrastMatrixResult",
    module = "statoxide.formula"
)]
struct PyContrastMatrixResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyContrastMatrixResult, "ContrastMatrixResult");

/// Frozen rich result handle returned by `parse_multi`.
#[pyclass(
    frozen,
    mapping,
    name = "MultiFormulaResult",
    module = "statoxide.formula"
)]
struct PyMultiFormulaResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyMultiFormulaResult, "MultiFormulaResult");

/// Generate a categorical contrast matrix (`treatment`, `sum`, `helmert`, or `poly`)
/// returning a frozen `ContrastMatrixResult` (`matrix`, `names`).
#[pyfunction]
#[pyo3(signature = (kind, n_levels, ref_level = 0, full_rank = false))]
fn contrast_matrix<'py>(
    py: Python<'py>,
    kind: &str,
    n_levels: usize,
    ref_level: usize,
    full_rank: bool,
) -> PyResult<PyContrastMatrixResult> {
    let ck = parse_contrast_kind(kind, ref_level)?;
    let (mat, names) = py
        .detach(|| {
            let m = so_formula::contrast_matrix(ck, n_levels, full_rank)?;
            let levels: Vec<String> = (0..n_levels).map(|i| i.to_string()).collect();
            let col_names = contrast_column_names("C", &levels, ck, full_rank)?;
            Ok((m, col_names))
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("matrix", mat_to_pyarray2(py, mat.as_ref())?)?;
    out.set_item("names", names)?;
    Ok(PyContrastMatrixResult::from_dict(out))
}

/// Parse and expand a `fixest`-style multi-estimation formula (`y1 + y2 ~ x1 + sw0(x2, x3) | csw0(f1, f2)`),
/// returning a frozen `MultiFormulaResult` (`raw`, `lhs_labels`, `rhs_step_labels`, `fe_step_labels`,
/// `formulas`, `specs`).
#[pyfunction]
fn parse_multi<'py>(py: Python<'py>, formula: &str) -> PyResult<PyMultiFormulaResult> {
    let multi = py
        .detach(|| Formula::parse_multi(formula))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("raw", multi.raw)?;
    out.set_item("lhs_labels", multi.lhs_labels)?;
    out.set_item("rhs_step_labels", multi.rhs_step_labels)?;
    out.set_item("fe_step_labels", multi.fe_step_labels)?;
    let formulas: Vec<String> = multi.specs.iter().map(|s| s.formula.raw.clone()).collect();
    out.set_item("formulas", formulas)?;
    let specs_list = pyo3::types::PyList::empty(py);
    for spec in multi.specs {
        let d = PyDict::new(py);
        d.set_item("formula", spec.formula.raw)?;
        d.set_item("lhs_label", spec.lhs_label)?;
        d.set_item("rhs_step_label", spec.rhs_step_label)?;
        d.set_item("fe_step_label", spec.fe_step_label)?;
        d.set_item("fe_branch_idx", spec.fe_branch_idx)?;
        d.set_item("lhs_idx", spec.lhs_idx)?;
        d.set_item("rhs_branch_idx", spec.rhs_branch_idx)?;
        specs_list.append(d)?;
    }
    out.set_item("specs", specs_list)?;
    Ok(PyMultiFormulaResult::from_dict(out))
}

/// Register the `formula` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "formula")?;
    sub.add_class::<PyFormulaEncoding>()?;
    sub.add_class::<PyBSplineBasis>()?;
    sub.add_class::<PyNaturalSplineBasis>()?;
    sub.add_class::<PyPolyState>()?;
    sub.add_class::<PyContrastMatrixResult>()?;
    sub.add_class::<PyMultiFormulaResult>()?;
    sub.add_function(wrap_pyfunction!(materialize_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(parse_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bspline_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_bspline_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(natural_spline_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_natural_spline_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(poly_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_poly_basis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(contrast_matrix, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.formula", &sub)?;
    Ok(())
}
