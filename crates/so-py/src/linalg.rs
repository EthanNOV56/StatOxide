//! Python bindings (`statoxide.linalg`) for `so-linalg`.
//!
//! Exposes zero-copy NumPy wrappers over `ColPivQrSolver`, `LuSolver`, `SvdSolver`,
//! `CholeskySolver`, `SymEigSolver`, matrix products/updates (`kronecker`, `khatri_rao`,
//! `woodbury_update`), discrete Lyapunov/Sylvester equations, banded & sparse CSC SPD
//! solvers, and `HdfeSpec`.

use std::collections::HashMap;

use numpy::{Complex64 as NpComplex64, PyArray1, PyArray2, PyArrayMethods, npyffi::NPY_ORDER};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use so_linalg::{
    CholeskyJitterPolicy, CholeskySolver, ColPivQrSolver, EquilibratedCholesky, EquilibratedLu,
    GenSymEig, HdfeSpec, LowRankPlusDiag, LuSolver, Mat, MatMut, SparseCholesky, SparseCsc,
    SvdSolver, SymEigSolver, Workspace, col_ref_from_slice, col_to_vec,
    sparse_spd_trace_ainv_b_with_workspace,
};

use crate::numpy_bridge::{
    Array1F64, Array2F64, ScalarOrArray1, ScalarOrSlice, extract_i64_vec, extract_usize_vec,
    mat_to_pyarray2, vec_bool_to_pyarray1, vec_f64_to_pyarray1,
};
use crate::result_common::{
    extract_f64_vec_no_bool, extract_usize_no_bool_py, extract_usize_vec_no_bool,
};
use crate::so_err_to_py;

/// Frozen rich result handle returned by `col_piv_qr_ls`.
#[pyclass(frozen, mapping, name = "QrLsResult", module = "statoxide.linalg")]
struct PyQrLsResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyQrLsResult, "QrLsResult");

/// Frozen rich result handle returned by `factor_equilibrated_qr_mat`.
#[pyclass(
    frozen,
    mapping,
    name = "EquilibratedQrResult",
    module = "statoxide.linalg"
)]
struct PyEquilibratedQrResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyEquilibratedQrResult, "EquilibratedQrResult");

/// Frozen rich result handle returned by `cholesky_with_jitter`.
#[pyclass(
    frozen,
    mapping,
    name = "CholeskyJitterResult",
    module = "statoxide.linalg"
)]
struct PyCholeskyJitterResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyCholeskyJitterResult, "CholeskyJitterResult");

/// Frozen rich result handle returned by `svd`.
#[pyclass(frozen, mapping, name = "SvdResult", module = "statoxide.linalg")]
struct PySvdResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PySvdResult, "SvdResult");

/// Frozen rich result handle returned by `hdfe_demean`.
#[pyclass(
    frozen,
    mapping,
    name = "HdfeDemeanResult",
    module = "statoxide.linalg"
)]
struct PyHdfeDemeanResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyHdfeDemeanResult, "HdfeDemeanResult");

/// Column-pivoted QR least-squares solve returning `beta`, `rank`, `hat_diag`,
/// `xtx_pinv`, and `pivot_order`.
#[pyfunction]
#[pyo3(signature = (x, y, tol = None))]
fn col_piv_qr_ls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    tol: Option<f64>,
) -> PyResult<PyQrLsResult> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;

    let (beta, rank, hat_diag, xtx_pinv, pivot_order) = py
        .detach(|| {
            let qr = ColPivQrSolver::factor(x_ref, tol)?;
            let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(y_slice))?.as_ref());
            let rank = qr.rank();
            let hat_diag = qr.hat_diag()?;
            let xtx_pinv = qr.xtx_pinv()?;
            let pivot_order = qr.pivot_order();
            Ok((beta, rank, hat_diag, xtx_pinv, pivot_order))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("beta", vec_f64_to_pyarray1(py, beta))?;
    out.set_item("rank", rank)?;
    out.set_item("hat_diag", vec_f64_to_pyarray1(py, hat_diag))?;
    out.set_item("xtx_pinv", mat_to_pyarray2(py, xtx_pinv.as_ref())?)?;
    out.set_item("pivot_order", pivot_order)?;
    Ok(PyQrLsResult::from_dict(out))
}

/// Moore-Penrose pseudoinverse via thin SVD.
#[pyfunction]
#[pyo3(signature = (x, tol = None))]
fn svd_pinv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    tol: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array2F64::extract(x)?;
    let x_ref = x_holder.as_mat_ref()?;
    let pinv = py
        .detach(|| {
            let svd = SvdSolver::factor_thin(x_ref)?;
            svd.pinv(tol)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, pinv.as_ref())
}

/// Overflow-free log-determinant of a symmetric positive definite matrix via Cholesky.
#[pyfunction]
fn cholesky_logdet(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    py.detach(|| {
        let chol = CholeskySolver::factor(a_ref)?;
        Ok(chol.log_det())
    })
    .map_err(so_err_to_py)
}

type SymEigOutput<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// Symmetric eigendecomposition returning `(eigenvalues, eigenvectors)` in ascending order.
#[pyfunction]
fn sym_eig<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<SymEigOutput<'py>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let evd = py
        .detach(|| SymEigSolver::factor(a_ref))
        .map_err(so_err_to_py)?;
    Ok((
        vec_f64_to_pyarray1(py, evd.eigenvalues().to_vec()),
        mat_to_pyarray2(py, evd.eigenvectors())?,
    ))
}

/// Solve the discrete-time Lyapunov equation $X = A X A^\top + Q$.
#[pyfunction]
fn solve_discrete_lyapunov<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let q_holder = Array2F64::extract(q)?;
    let a_ref = a_holder.as_mat_ref()?;
    let q_ref = q_holder.as_mat_ref()?;
    let x = py
        .detach(|| so_linalg::solve_discrete_lyapunov(a_ref, q_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, x.as_ref())
}

fn extract_lower_bands(lower_bands: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(mat_holder) = Array2F64::extract(lower_bands) {
        let m = mat_holder.as_mat_ref()?;
        Ok((0..m.nrows())
            .map(|r| (0..m.ncols()).map(|c| m[(r, c)]).collect())
            .collect())
    } else {
        let mut out = Vec::new();
        for item in lower_bands.try_iter()? {
            let item = item?;
            let arr = Array1F64::extract(&item)?;
            out.push(arr.as_slice()?.to_vec());
        }
        Ok(out)
    }
}

/// Solve a banded symmetric positive definite system $A x = b$ via $O(n b^2)$ banded Cholesky.
///
/// Accepts `lower_bands` either as a 2D array `(bw + 1, n)` (SciPy `cholesky_banded` layout)
/// or a sequence of 1D arrays `[main_diag, subdiag_1, ...]`.
#[pyfunction]
fn solve_banded_spd<'py>(
    py: Python<'py>,
    lower_bands: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let bands = extract_lower_bands(lower_bands)?;
    let b_holder = Array1F64::extract(b)?;
    let b_slice = b_holder.as_slice()?;
    let sol = py
        .detach(|| so_linalg::solve_banded_spd(&bands, b_slice))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, sol))
}

/// Exact trace $\operatorname{tr}(A^{-1} B)$ for symmetric banded matrices in lower-band storage
/// ($A$ strictly positive definite).
#[pyfunction]
fn banded_spd_trace_ainv_b(
    py: Python<'_>,
    a_lower_bands: &Bound<'_, PyAny>,
    b_lower_bands: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let a_bands = extract_lower_bands(a_lower_bands)?;
    let b_bands = extract_lower_bands(b_lower_bands)?;
    py.detach(|| so_linalg::banded_spd_trace_ainv_b(&a_bands, &b_bands))
        .map_err(so_err_to_py)
}

/// Multi-way High-Dimensional Fixed-Effects (HDFE) demeaning with optional weights
/// and iterative Correia (2015) singleton pruning.
///
/// `cols` may be either a 2D array `(n, k)` or a list of 1D arrays each of length `n`.
/// `fe_groups` is a list of 1D integer group-code arrays each of length `n`.
#[pyfunction]
#[pyo3(signature = (cols, fe_groups, weights = None, drop_singletons = true, tol = 1e-10, max_iter = 10_000))]
fn hdfe_demean<'py>(
    py: Python<'py>,
    cols: &Bound<'py, PyAny>,
    fe_groups: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    drop_singletons: bool,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyHdfeDemeanResult> {
    let col_vecs: Vec<Vec<f64>> =
        if cols.is_instance_of::<PyList>() || cols.is_instance_of::<PyTuple>() {
            let mut list = Vec::new();
            for item in cols.try_iter()? {
                let item = item?;
                let arr = Array1F64::extract(&item)?;
                list.push(arr.as_slice()?.to_vec());
            }
            list
        } else if let Ok(mat_holder) = Array2F64::extract(cols) {
            let m = mat_holder.as_mat_ref()?;
            (0..m.ncols())
                .map(|j| (0..m.nrows()).map(|i| m[(i, j)]).collect())
                .collect()
        } else {
            let mut list = Vec::new();
            for item in cols.try_iter()? {
                let item = item?;
                let arr = Array1F64::extract(&item)?;
                list.push(arr.as_slice()?.to_vec());
            }
            list
        };
    if col_vecs.is_empty() {
        return Err(PyValueError::new_err(
            "hdfe_demean requires at least one column to demean",
        ));
    }

    let mut fe_vecs: Vec<Vec<usize>> = Vec::new();
    for grp_any in fe_groups.try_iter()? {
        let grp_any = grp_any?;
        let raw = extract_i64_vec(&grp_any)?;
        let mut map: HashMap<i64, usize> = HashMap::new();
        let mut mapped = Vec::with_capacity(raw.len());
        for label in raw {
            let next_id = map.len();
            let id = *map.entry(label).or_insert(next_id);
            mapped.push(id);
        }
        fe_vecs.push(mapped);
    }

    let weight_holder = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let weight_slice = match &weight_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let result = py
        .detach(|| {
            let fe_refs: Vec<&[usize]> = fe_vecs.iter().map(Vec::as_slice).collect();
            let mut spec = HdfeSpec::new(&fe_refs)?
                .with_tol(tol)?
                .with_max_iter(max_iter)?
                .with_drop_singletons(drop_singletons);
            if let Some(w) = weight_slice {
                spec = spec.with_weights(w)?;
            }
            let col_refs: Vec<&[f64]> = col_vecs.iter().map(Vec::as_slice).collect();
            spec.demean_columns(&col_refs)
        })
        .map_err(so_err_to_py)?;

    let n_active = result.info.n_active;
    let ncols = result.demeaned.len();
    let demeaned_mat = Mat::from_fn(n_active, ncols, |i, j| result.demeaned[j][i]);

    let out = PyDict::new(py);
    out.set_item("demeaned", mat_to_pyarray2(py, demeaned_mat.as_ref())?)?;
    out.set_item(
        "active_mask",
        vec_bool_to_pyarray1(py, result.info.active_mask),
    )?;
    out.set_item("n_obs", result.info.n_obs)?;
    out.set_item("n_active", result.info.n_active)?;
    out.set_item("n_singletons_dropped", result.info.n_singletons_dropped)?;
    out.set_item("absorbed_dof", result.info.absorbed_dof)?;
    out.set_item("connected_components", result.info.connected_components)?;
    out.set_item("redundant_fe", result.info.redundant_fe)?;
    out.set_item("group_counts", result.info.group_counts)?;
    out.set_item("iterations", result.iterations)?;
    out.set_item("max_residual", result.max_residual)?;
    Ok(PyHdfeDemeanResult::from_dict(out))
}

/// Solve a square linear system $A x = b$ (1D or 2D RHS) via partial-pivoting LU factorization.
#[pyfunction]
fn lu_solve<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    if let Ok(b_mat) = Array2F64::extract(b) {
        let b_ref = b_mat.as_mat_ref()?;
        let sol = py
            .detach(|| LuSolver::factor(a_ref)?.solve_mat(b_ref))
            .map_err(so_err_to_py)?;
        Ok(mat_to_pyarray2(py, sol.as_ref())?.into_any())
    } else {
        let b_vec = Array1F64::extract(b)?;
        let b_slice = b_vec.as_slice()?;
        let sol = py
            .detach(|| {
                let x = LuSolver::factor(a_ref)?.solve(col_ref_from_slice(b_slice))?;
                Ok(col_to_vec(x.as_ref()))
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, sol).into_any())
    }
}

/// Matrix inverse $A^{-1}$ via partial-pivoting LU factorization.
#[pyfunction]
fn lu_inverse<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let inv = py
        .detach(|| LuSolver::factor(a_ref)?.inverse())
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, inv.as_ref())
}

/// Determinant $\det(A)$ via partial-pivoting LU factorization.
#[pyfunction]
fn lu_det(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    py.detach(|| Ok(LuSolver::factor(a_ref)?.det()))
        .map_err(so_err_to_py)
}

/// Overflow-safe sign and log absolute determinant `(sign, ln |det(A)|)` via LU factorization.
#[pyfunction]
fn lu_log_abs_det(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    py.detach(|| Ok(LuSolver::factor(a_ref)?.log_abs_det()))
        .map_err(so_err_to_py)
}

/// Solve an SPD linear system $A x = b$ (1D or 2D RHS) via Cholesky factorization.
#[pyfunction]
fn cholesky_solve<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    if let Ok(b_mat) = Array2F64::extract(b) {
        let b_ref = b_mat.as_mat_ref()?;
        let sol = py
            .detach(|| CholeskySolver::factor(a_ref)?.solve_mat(b_ref))
            .map_err(so_err_to_py)?;
        Ok(mat_to_pyarray2(py, sol.as_ref())?.into_any())
    } else {
        let b_vec = Array1F64::extract(b)?;
        let b_slice = b_vec.as_slice()?;
        let sol = py
            .detach(|| {
                let x = CholeskySolver::factor(a_ref)?.solve(col_ref_from_slice(b_slice))?;
                Ok(col_to_vec(x.as_ref()))
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, sol).into_any())
    }
}

/// Symmetric inverse $A^{-1}$ of an SPD matrix via Cholesky factorization.
#[pyfunction]
fn cholesky_inverse<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let inv = py
        .detach(|| CholeskySolver::factor(a_ref)?.inverse())
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, inv.as_ref())
}

/// Thin Singular Value Decomposition returning a frozen `SvdResult` (`u`, `s`, `vt`).
#[pyfunction]
fn svd<'py>(py: Python<'py>, a: &Bound<'py, PyAny>) -> PyResult<PySvdResult> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let factor = py
        .detach(|| SvdSolver::factor_thin(a_ref))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("u", mat_to_pyarray2(py, factor.u())?)?;
    out.set_item(
        "s",
        vec_f64_to_pyarray1(py, factor.singular_values().to_vec()),
    )?;
    out.set_item("vt", mat_to_pyarray2(py, factor.v().transpose())?)?;
    Ok(PySvdResult::from_dict(out))
}

/// Minimum-norm least-squares solution $x = A^+ b$ via thin SVD.
#[pyfunction]
#[pyo3(signature = (a, b, tol = None))]
fn svd_solve_ls<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    tol: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array1F64::extract(b)?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_slice = b_holder.as_slice()?;
    let sol = py
        .detach(|| {
            let factor = SvdSolver::factor_thin(a_ref)?;
            let x = factor.solve_ls(col_ref_from_slice(b_slice), tol)?;
            Ok(col_to_vec(x.as_ref()))
        })
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, sol))
}

/// Spectral 2-norm condition number $\kappa_2(A) = \sigma_{\max} / \sigma_{\min}$ via thin SVD.
#[pyfunction]
fn svd_cond(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    py.detach(|| Ok(SvdSolver::factor_thin(a_ref)?.condition_number()))
        .map_err(so_err_to_py)
}

/// Numerical rank via thin SVD counting singular values exceeding `tol * sigma_max`.
#[pyfunction]
#[pyo3(signature = (a, tol = None))]
fn svd_rank(py: Python<'_>, a: &Bound<'_, PyAny>, tol: Option<f64>) -> PyResult<usize> {
    if let Some(t) = tol
        && (!t.is_finite() || t < 0.0)
    {
        return Err(PyValueError::new_err(format!(
            "svd_rank: `tol` must be finite and non-negative, got {t}"
        )));
    }
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    py.detach(|| SvdSolver::factor_thin(a_ref)?.rank(tol))
        .map_err(so_err_to_py)
}

/// Symmetric positive-semidefinite matrix square root $A^{1/2}$ via symmetric eigendecomposition.
#[pyfunction]
fn sym_eig_sqrt_psd<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let root = py
        .detach(|| SymEigSolver::factor(a_ref)?.sqrt_psd())
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, root.as_ref())
}

/// Solve the discrete-time Sylvester equation $X - A X B = Q$.
#[pyfunction]
fn solve_discrete_sylvester<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array2F64::extract(b)?;
    let q_holder = Array2F64::extract(q)?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_ref = b_holder.as_mat_ref()?;
    let q_ref = q_holder.as_mat_ref()?;
    let x = py
        .detach(|| so_linalg::solve_discrete_sylvester(a_ref, b_ref, q_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, x.as_ref())
}

/// Compute the Kronecker product $A \otimes B$.
#[pyfunction]
fn kronecker<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array2F64::extract(b)?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_ref = b_holder.as_mat_ref()?;
    let out = py
        .detach(|| so_linalg::kronecker(a_ref, b_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, out.as_ref())
}

/// Compute the column-wise Kronecker (Khatri–Rao) product $A \odot B$.
#[pyfunction]
fn khatri_rao<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array2F64::extract(b)?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_ref = b_holder.as_mat_ref()?;
    let out = py
        .detach(|| so_linalg::khatri_rao(a_ref, b_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, out.as_ref())
}

/// Compute $(A + U C V)^{-1}$ via the Sherman–Morrison–Woodbury identity.
#[pyfunction]
fn woodbury_update<'py>(
    py: Python<'py>,
    a_inv: &Bound<'py, PyAny>,
    u: &Bound<'py, PyAny>,
    c_inv: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_inv_holder = Array2F64::extract(a_inv)?;
    let u_holder = Array2F64::extract(u)?;
    let c_inv_holder = Array2F64::extract(c_inv)?;
    let v_holder = Array2F64::extract(v)?;
    let a_inv_ref = a_inv_holder.as_mat_ref()?;
    let u_ref = u_holder.as_mat_ref()?;
    let c_inv_ref = c_inv_holder.as_mat_ref()?;
    let v_ref = v_holder.as_mat_ref()?;
    let out = py
        .detach(|| so_linalg::woodbury_update(a_inv_ref, u_ref, c_inv_ref, v_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, out.as_ref())
}

fn csc_to_triplets(
    ncols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
) -> PyResult<Vec<(usize, usize, f64)>> {
    if col_ptr.len() != ncols + 1 {
        return Err(PyValueError::new_err(format!(
            "CSC col_ptr length mismatch: expected {} (ncols + 1), got {}",
            ncols + 1,
            col_ptr.len()
        )));
    }
    if row_idx.len() != values.len() {
        return Err(PyValueError::new_err(format!(
            "CSC row_idx ({}) and values ({}) lengths must match",
            row_idx.len(),
            values.len()
        )));
    }
    if col_ptr[0] != 0 || col_ptr[ncols] != values.len() {
        return Err(PyValueError::new_err(format!(
            "invalid CSC col_ptr endpoints: start={} (expected 0), end={} (expected {})",
            col_ptr[0],
            col_ptr[ncols],
            values.len()
        )));
    }
    let mut triplets = Vec::with_capacity(values.len());
    for (col, window) in col_ptr.windows(2).enumerate() {
        let start = window[0];
        let end = window[1];
        if end < start || end > values.len() {
            return Err(PyValueError::new_err(format!(
                "non-monotonic or out-of-bounds CSC col_ptr at column {col}: [{start}, {end})"
            )));
        }
        for (&row, &val) in row_idx[start..end].iter().zip(&values[start..end]) {
            triplets.push((row, col, val));
        }
    }
    Ok(triplets)
}

/// Solve a sparse CSC SPD system $A x = b$ via Jacobi-preconditioned Conjugate Gradient.
#[pyfunction]
#[pyo3(signature = (nrows, ncols, col_ptr, row_idx, values, b, tol = 1e-10, max_iter = 1000))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches CSC sparse linear system signature (nrows, ncols, col_ptr, row_idx, values, b, tol, max_iter)"
)]
fn sparse_csc_solve_spd_cg<'py>(
    py: Python<'py>,
    nrows: usize,
    ncols: usize,
    col_ptr: &Bound<'py, PyAny>,
    row_idx: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let col_ptr_vec = extract_usize_vec(col_ptr)?;
    let row_idx_vec = extract_usize_vec(row_idx)?;
    let val_holder = Array1F64::extract(values)?;
    let val_slice = val_holder.as_slice()?;
    let b_holder = Array1F64::extract(b)?;
    let b_slice = b_holder.as_slice()?;
    let triplets = csc_to_triplets(ncols, &col_ptr_vec, &row_idx_vec, val_slice)?;
    let sol = py
        .detach(|| {
            let sp = SparseCsc::from_triplets(nrows, ncols, &triplets)?;
            sp.solve_spd_cg(b_slice, tol, max_iter)
        })
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, sol))
}

/// Solve a sparse CSC SPD system $A x = b$ via exact sparse Cholesky factorization.
#[pyfunction]
fn sparse_csc_solve_spd_cholesky<'py>(
    py: Python<'py>,
    nrows: usize,
    ncols: usize,
    col_ptr: &Bound<'py, PyAny>,
    row_idx: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let col_ptr_vec = extract_usize_vec(col_ptr)?;
    let row_idx_vec = extract_usize_vec(row_idx)?;
    let val_holder = Array1F64::extract(values)?;
    let val_slice = val_holder.as_slice()?;
    let b_holder = Array1F64::extract(b)?;
    let b_slice = b_holder.as_slice()?;
    let triplets = csc_to_triplets(ncols, &col_ptr_vec, &row_idx_vec, val_slice)?;
    let sol = py
        .detach(|| {
            let sp = SparseCsc::from_triplets(nrows, ncols, &triplets)?;
            sp.solve_spd_cholesky(b_slice)
        })
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, sol))
}

/// Compute the sparse CSC matrix-vector product $y = A x$.
#[pyfunction]
fn sparse_csc_spmv<'py>(
    py: Python<'py>,
    nrows: usize,
    ncols: usize,
    col_ptr: &Bound<'py, PyAny>,
    row_idx: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let col_ptr_vec = extract_usize_vec(col_ptr)?;
    let row_idx_vec = extract_usize_vec(row_idx)?;
    let val_holder = Array1F64::extract(values)?;
    let val_slice = val_holder.as_slice()?;
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let triplets = csc_to_triplets(ncols, &col_ptr_vec, &row_idx_vec, val_slice)?;
    let out = py
        .detach(|| {
            let sp = SparseCsc::from_triplets(nrows, ncols, &triplets)?;
            sp.spmv(x_slice)
        })
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Compute exact trace $\operatorname{tr}(A^{-1} B)$ for sparse symmetric CSC matrices
/// $A \succ 0$ and symmetric $B$ via sparse Cholesky + Takahashi selected inverse (`SelInv`).
#[pyfunction]
#[pyo3(signature = (n, a_col_ptr, a_row_idx, a_values, b_col_ptr, b_row_idx, b_values))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches CSC sparse matrix pair signature (n, a_col_ptr, a_row_idx, a_values, b_col_ptr, b_row_idx, b_values)"
)]
fn sparse_spd_trace_ainv_b(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    a_col_ptr: &Bound<'_, PyAny>,
    a_row_idx: &Bound<'_, PyAny>,
    a_values: &Bound<'_, PyAny>,
    b_col_ptr: &Bound<'_, PyAny>,
    b_row_idx: &Bound<'_, PyAny>,
    b_values: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let a_cp = extract_usize_vec_no_bool(a_col_ptr, "a_col_ptr")?;
    let a_ri = extract_usize_vec_no_bool(a_row_idx, "a_row_idx")?;
    let a_val = extract_f64_vec_no_bool(a_values, "a_values")?;
    let b_cp = extract_usize_vec_no_bool(b_col_ptr, "b_col_ptr")?;
    let b_ri = extract_usize_vec_no_bool(b_row_idx, "b_row_idx")?;
    let b_val = extract_f64_vec_no_bool(b_values, "b_values")?;
    let a_triplets = csc_to_triplets(n, &a_cp, &a_ri, &a_val)?;
    let b_triplets = csc_to_triplets(n, &b_cp, &b_ri, &b_val)?;
    py.detach(|| {
        let a = SparseCsc::from_triplets(n, n, &a_triplets)?;
        let b = SparseCsc::from_triplets(n, n, &b_triplets)?;
        let chol = SparseCholesky::factor(&a)?;
        let ws_bytes = chol.selinv_workspace_bytes()?;
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(so_linalg::map_error)?;
        sparse_spd_trace_ainv_b_with_workspace(&chol, &b, &mut ws)
    })
    .map_err(so_err_to_py)
}

/// Solve an SPD linear system $A x = b$ (1D or 2D RHS) via diagonally equilibrated Cholesky
/// factorization ($A = D^{-1} L_C L_C^\top D^{-1}$).
///
/// When `adaptive_jitter=False` (default), enforces strict positive-definiteness via
/// `EquilibratedCholesky::factor_strict`; when `adaptive_jitter=True`, uses
/// `CholeskyJitterPolicy::default_adaptive()`.
#[pyfunction]
#[pyo3(signature = (a, b, adaptive_jitter = false))]
fn equilibrated_cholesky_solve<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    adaptive_jitter: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    if let Ok(b_mat) = Array2F64::extract(b) {
        let b_ref = b_mat.as_mat_ref()?;
        let sol = py
            .detach(|| {
                let chol = if adaptive_jitter {
                    EquilibratedCholesky::factor_with_policy(
                        a_ref,
                        CholeskyJitterPolicy::default_adaptive(),
                    )?
                } else {
                    EquilibratedCholesky::factor_strict(a_ref, "equilibrated_cholesky_solve")?
                };
                chol.solve_mat(b_ref)
            })
            .map_err(so_err_to_py)?;
        Ok(mat_to_pyarray2(py, sol.as_ref())?.into_any())
    } else {
        let b_vec = Array1F64::extract(b)?;
        let b_slice = b_vec.as_slice()?;
        let sol = py
            .detach(|| {
                let chol = if adaptive_jitter {
                    EquilibratedCholesky::factor_with_policy(
                        a_ref,
                        CholeskyJitterPolicy::default_adaptive(),
                    )?
                } else {
                    EquilibratedCholesky::factor_strict(a_ref, "equilibrated_cholesky_solve")?
                };
                let x = chol.solve(col_ref_from_slice(b_slice))?;
                Ok(col_to_vec(x.as_ref()))
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, sol).into_any())
    }
}

/// Solve a square linear system $A x = b$ (1D or 2D RHS) via row- and column-equilibrated LU
/// factorization, returning solutions in original units.
#[pyfunction]
fn equilibrated_lu_solve<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    if let Ok(b_mat) = Array2F64::extract(b) {
        let b_ref = b_mat.as_mat_ref()?;
        let sol = py
            .detach(|| EquilibratedLu::factor(a_ref)?.solve_mat(b_ref))
            .map_err(so_err_to_py)?;
        Ok(mat_to_pyarray2(py, sol.as_ref())?.into_any())
    } else {
        let b_vec = Array1F64::extract(b)?;
        let b_slice = b_vec.as_slice()?;
        let sol = py
            .detach(|| {
                let b_col = so_linalg::mat_ref_col_major(b_slice, b_slice.len(), 1)?;
                let x = EquilibratedLu::factor(a_ref)?.solve_mat(b_col)?;
                Ok((0..x.nrows()).map(|i| x[(i, 0)]).collect::<Vec<f64>>())
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, sol).into_any())
    }
}

/// Generalized symmetric-definite eigendecomposition for $A v = \lambda B v$ ($B$ SPD),
/// returning `(eigenvalues, eigenvectors)` in ascending order with $V^\top B V = I$.
#[pyfunction]
fn gen_sym_eig<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<SymEigOutput<'py>> {
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array2F64::extract(b)?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_ref = b_holder.as_mat_ref()?;
    let geig = py
        .detach(|| GenSymEig::factor(a_ref, b_ref))
        .map_err(so_err_to_py)?;
    Ok((
        vec_f64_to_pyarray1(py, geig.eigenvalues().to_vec()),
        mat_to_pyarray2(py, geig.eigenvectors())?,
    ))
}

/// Generalized eigenvalues in ascending order for $A v = \lambda B v$ ($B$ SPD).
#[pyfunction]
fn generalized_eigenvalues<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array2F64::extract(b)?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_ref = b_holder.as_mat_ref()?;
    let eigs = py
        .detach(|| so_linalg::generalized_eigenvalues(a_ref, b_ref))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, eigs))
}

/// Eigenvalues of a general real square matrix (including complex conjugate pairs).
#[pyfunction]
fn real_eigenvalues<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<NpComplex64>>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let roots = py
        .detach(|| so_linalg::real_eigenvalues(a_ref))
        .map_err(so_err_to_py)?;
    let out: Vec<NpComplex64> = roots
        .into_iter()
        .map(|z| NpComplex64::new(z.re, z.im))
        .collect();
    Ok(PyArray1::from_vec(py, out))
}

/// Evaluate $(\alpha B^\top B + \operatorname{diag}(d)) v$ using `LowRankPlusDiag` without
/// materializing $B^\top B$. `diag` may be either a scalar float or a 1D float64 array of length $N$.
#[pyfunction]
fn low_rank_plus_diag_matvec<'py>(
    py: Python<'py>,
    alpha: f64,
    b: &Bound<'py, PyAny>,
    diag: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let b_holder = Array2F64::extract(b)?;
    let d_holder = ScalarOrArray1::extract(diag)?;
    let v_holder = Array1F64::extract(v)?;
    let b_ref = b_holder.as_mat_ref()?;
    let d_view = match &d_holder {
        ScalarOrArray1::Scalar(s) => ScalarOrSlice::Scalar(*s),
        ScalarOrArray1::Array(a) => ScalarOrSlice::Slice(a.as_slice()?),
    };
    let v_slice = v_holder.as_slice()?;
    let y = py
        .detach(|| {
            let op = match d_view {
                ScalarOrSlice::Scalar(d) => LowRankPlusDiag::with_scalar_diag(alpha, b_ref, d)?,
                ScalarOrSlice::Slice(ds) => LowRankPlusDiag::with_diag(alpha, b_ref, ds)?,
            };
            Ok(col_to_vec(op.matvec(v_slice)?.as_ref()))
        })
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, y))
}

/// Evaluate the quadratic form $v^\top (\alpha B^\top B + \operatorname{diag}(d)) v$ using
/// `LowRankPlusDiag` without materializing $B^\top B$. `diag` may be either a scalar float
/// or a 1D float64 array of length $N$.
#[pyfunction]
fn low_rank_plus_diag_quad_form(
    py: Python<'_>,
    alpha: f64,
    b: &Bound<'_, PyAny>,
    diag: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let b_holder = Array2F64::extract(b)?;
    let d_holder = ScalarOrArray1::extract(diag)?;
    let v_holder = Array1F64::extract(v)?;
    let b_ref = b_holder.as_mat_ref()?;
    let d_view = match &d_holder {
        ScalarOrArray1::Scalar(s) => ScalarOrSlice::Scalar(*s),
        ScalarOrArray1::Array(a) => ScalarOrSlice::Slice(a.as_slice()?),
    };
    let v_slice = v_holder.as_slice()?;
    py.detach(|| {
        let op = match d_view {
            ScalarOrSlice::Scalar(d) => LowRankPlusDiag::with_scalar_diag(alpha, b_ref, d)?,
            ScalarOrSlice::Slice(ds) => LowRankPlusDiag::with_diag(alpha, b_ref, ds)?,
        };
        op.quad_form(v_slice)
    })
    .map_err(so_err_to_py)
}

/// Cholesky factorization with adaptive diagonal jitter (`1e-12` through `1e-6` of the max
/// diagonal, floored by `scale_floor`), returning a frozen `CholeskyJitterResult` (`lower`, `log_det`).
#[pyfunction]
#[pyo3(signature = (a, scale_floor = 0.0))]
fn cholesky_with_jitter<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    scale_floor: f64,
) -> PyResult<PyCholeskyJitterResult> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let chol = py
        .detach(|| so_linalg::cholesky_with_jitter(a_ref, scale_floor))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("lower", mat_to_pyarray2(py, chol.lower_factor())?)?;
    out.set_item("log_det", chol.log_det())?;
    Ok(PyCholeskyJitterResult::from_dict(out))
}

/// Column-equilibrated QR factorization returning `rank`, `pivot_order`, power-of-two
/// `scales`, `is_zero` mask, and `a_equilibrated`.
#[pyfunction]
#[pyo3(signature = (a, rel_tol_rows = None))]
fn factor_equilibrated_qr_mat<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    rel_tol_rows: Option<usize>,
) -> PyResult<PyEquilibratedQrResult> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let tol_rows = rel_tol_rows.unwrap_or_else(|| a_ref.nrows());
    let (qr, scales, is_zero, a_eq) = py
        .detach(|| so_linalg::factor_equilibrated_qr_mat(a_ref, tol_rows))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("rank", qr.rank())?;
    out.set_item("pivot_order", qr.pivot_order())?;
    out.set_item("scales", vec_f64_to_pyarray1(py, scales))?;
    out.set_item("is_zero", vec_bool_to_pyarray1(py, is_zero))?;
    out.set_item("a_equilibrated", mat_to_pyarray2(py, a_eq.as_ref())?)?;
    Ok(PyEquilibratedQrResult::from_dict(out))
}

/// Compute the symmetric Gram matrix $X^\top X$.
#[pyfunction]
fn gram_xtx<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array2F64::extract(x)?;
    let x_ref = x_holder.as_mat_ref()?;
    let g = py
        .detach(|| so_linalg::gram_xtx(x_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, g.as_ref())
}

/// Compute the symmetric weighted Gram matrix $X^\top \operatorname{diag}(w) X$.
#[pyfunction]
fn gram_xtwx<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    w: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x_holder = Array2F64::extract(x)?;
    let w_holder = Array1F64::extract(w)?;
    let x_ref = x_holder.as_mat_ref()?;
    let w_slice = w_holder.as_slice()?;
    let g = py
        .detach(|| so_linalg::gram_xtwx(x_ref, w_slice))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, g.as_ref())
}

/// Solve an $n \times n$ symmetric positive-definite Toeplitz system $T x = b$ via Levinson–Durbin.
#[pyfunction]
fn solve_symmetric_toeplitz<'py>(
    py: Python<'py>,
    first_col: &Bound<'py, PyAny>,
    rhs: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let fc_holder = Array1F64::extract(first_col)?;
    let rhs_holder = Array1F64::extract(rhs)?;
    let fc_slice = fc_holder.as_slice()?;
    let rhs_slice = rhs_holder.as_slice()?;
    let sol = py
        .detach(|| {
            let mut out = vec![0.0_f64; fc_slice.len()];
            let mut ws = Workspace::new();
            so_linalg::solve_symmetric_toeplitz_into(fc_slice, rhs_slice, &mut out, &mut ws)?;
            Ok(out)
        })
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, sol))
}

/// Invert a symmetric matrix using Cholesky for SPD, LU for nonsingular indefinite, and
/// relative-cutoff (`1e-10`) SVD pseudoinverse for singular matrices.
#[pyfunction]
fn symmetric_inverse_or_pinv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let inv = py
        .detach(|| so_linalg::symmetric_inverse_or_pinv(a_ref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, inv.as_ref())
}

/// Symmetric PSD inverse square root $A^{-1/2}$ on the retained positive eigenspace
/// ($\lambda_i > \text{rel\_tol} \cdot \lambda_{\max}$).
#[pyfunction]
#[pyo3(signature = (a, rel_tol = 1e-12))]
fn inv_sqrt_psd<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    rel_tol: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let out = py
        .detach(|| SymEigSolver::factor(a_ref)?.inv_sqrt_psd(rel_tol))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, out.as_ref())
}

/// Nearest symmetric positive-semidefinite matrix projection clipping eigenvalues to at least
/// `max(min_eig, rel_floor * max(lambda_max, 0))` (defaults: `min_eig = 0.0`, `rel_floor = 0.0`).
#[pyfunction]
#[pyo3(signature = (a, min_eig = 0.0, rel_floor = 0.0))]
fn nearest_psd<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    min_eig: f64,
    rel_floor: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let out = py
        .detach(|| {
            if rel_floor == 0.0 {
                SymEigSolver::factor(a_ref)?.nearest_psd(min_eig)
            } else {
                SymEigSolver::nearest_psd_with_rel_floor(a_ref, min_eig, rel_floor)
            }
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, out.as_ref())
}

/// Effective number of active positive eigenvalues (inverse participation ratio)
/// $(\sum_{\lambda_i > 0} \lambda_i)^2 / \sum_{\lambda_i > 0} \lambda_i^2$ of a symmetric matrix.
#[pyfunction]
fn sym_eig_participation_ratio(py: Python<'_>, a: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    py.detach(|| SymEigSolver::participation_ratio_from_matrix(a_ref))
        .map_err(so_err_to_py)
}

/// Shrink off-diagonal entries of a square matrix by `(1.0 - shrinkage)` while preserving
/// every diagonal entry bit-for-bit.
#[pyfunction]
fn shrink_off_diagonal<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    shrinkage: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    match Array2F64::extract(a)? {
        Array2F64::RowMajor { arr, nrows, ncols } => {
            if nrows != ncols {
                return Err(so_err_to_py(so_core::SoError::DimensionMismatch {
                    context: "shrink_off_diagonal_in_place (must be square)".to_owned(),
                    expected: nrows,
                    actual: ncols,
                }));
            }
            let slice = arr.as_slice().map_err(|e| {
                PyValueError::new_err(format!("non-contiguous row-major 2D array: {e}"))
            })?;
            let buf = py
                .detach(|| {
                    let mut buf = slice.to_vec();
                    let mat_mut = MatMut::from_row_major_slice_mut(&mut buf, nrows, ncols)
                        .map_err(so_linalg::map_error)?;
                    so_linalg::shrink_off_diagonal_in_place(mat_mut, shrinkage)?;
                    Ok(buf)
                })
                .map_err(so_err_to_py)?;
            PyArray1::from_vec(py, buf).reshape([nrows, ncols])
        }
        Array2F64::ColMajor { arr, nrows, ncols } => {
            if nrows != ncols {
                return Err(so_err_to_py(so_core::SoError::DimensionMismatch {
                    context: "shrink_off_diagonal_in_place (must be square)".to_owned(),
                    expected: nrows,
                    actual: ncols,
                }));
            }
            let slice = arr
                .as_array()
                .reversed_axes()
                .to_slice()
                .ok_or_else(|| PyValueError::new_err("non-contiguous column-major 2D array"))?;
            let buf = py
                .detach(|| {
                    let mut buf = slice.to_vec();
                    let mat_mut = MatMut::from_col_major_slice_mut(&mut buf, nrows, ncols)
                        .map_err(so_linalg::map_error)?;
                    so_linalg::shrink_off_diagonal_in_place(mat_mut, shrinkage)?;
                    Ok(buf)
                })
                .map_err(so_err_to_py)?;
            PyArray1::from_vec(py, buf)
                .reshape_with_order([nrows, ncols], NPY_ORDER::NPY_FORTRANORDER)
        }
        Array2F64::Owned(mut mat) => {
            let mat = py
                .detach(|| {
                    so_linalg::shrink_off_diagonal_in_place(mat.as_mut(), shrinkage)?;
                    Ok(mat)
                })
                .map_err(so_err_to_py)?;
            mat_to_pyarray2(py, mat.as_ref())
        }
    }
}

type PsdPinvOutput<'py> = (Bound<'py, PyArray2<f64>>, usize);

/// Symmetric PSD pseudoinverse $A^+$ on the retained positive eigenspace, returning `(pinv, rank)`.
#[pyfunction]
#[pyo3(signature = (a, rel_tol = 1e-12))]
fn psd_pinv<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    rel_tol: f64,
) -> PyResult<PsdPinvOutput<'py>> {
    let a_holder = Array2F64::extract(a)?;
    let a_ref = a_holder.as_mat_ref()?;
    let (pinv, rank) = py
        .detach(|| SymEigSolver::factor(a_ref)?.psd_pinv_with_rank(rel_tol))
        .map_err(so_err_to_py)?;
    Ok((mat_to_pyarray2(py, pinv.as_ref())?, rank))
}

/// Register the `linalg` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "linalg")?;
    sub.add_class::<PyQrLsResult>()?;
    sub.add_class::<PyEquilibratedQrResult>()?;
    sub.add_class::<PyCholeskyJitterResult>()?;
    sub.add_class::<PySvdResult>()?;
    sub.add_class::<PyHdfeDemeanResult>()?;
    sub.add_function(wrap_pyfunction!(col_piv_qr_ls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(factor_equilibrated_qr_mat, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lu_solve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lu_inverse, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lu_det, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lu_log_abs_det, &sub)?)?;
    sub.add_function(wrap_pyfunction!(equilibrated_lu_solve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cholesky_logdet, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cholesky_solve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cholesky_inverse, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cholesky_with_jitter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(equilibrated_cholesky_solve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(symmetric_inverse_or_pinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svd_pinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svd_solve_ls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svd_cond, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svd_rank, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sym_eig, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sym_eig_participation_ratio, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sym_eig_sqrt_psd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(inv_sqrt_psd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nearest_psd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(psd_pinv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(shrink_off_diagonal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gen_sym_eig, &sub)?)?;
    sub.add_function(wrap_pyfunction!(generalized_eigenvalues, &sub)?)?;
    sub.add_function(wrap_pyfunction!(real_eigenvalues, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gram_xtx, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gram_xtwx, &sub)?)?;
    sub.add_function(wrap_pyfunction!(low_rank_plus_diag_matvec, &sub)?)?;
    sub.add_function(wrap_pyfunction!(low_rank_plus_diag_quad_form, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_discrete_lyapunov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_discrete_sylvester, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_symmetric_toeplitz, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kronecker, &sub)?)?;
    sub.add_function(wrap_pyfunction!(khatri_rao, &sub)?)?;
    sub.add_function(wrap_pyfunction!(woodbury_update, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_banded_spd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(banded_spd_trace_ainv_b, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sparse_csc_solve_spd_cg, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sparse_csc_solve_spd_cholesky, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sparse_csc_spmv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sparse_spd_trace_ainv_b, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hdfe_demean, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.linalg", &sub)?;
    Ok(())
}
