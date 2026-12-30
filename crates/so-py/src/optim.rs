//! Python bindings (`statoxide.optim`) for `so-optim`.
//!
//! Exposes zero-copy NumPy wrappers over 1D root/minimization (`brent_root`, `brent_min`,
//! `golden_section_min`), derivative-free optimization (`nelder_mead`, `powell`),
//! smooth quasi-Newton and second-order solvers (`minimize_bfgs`, `minimize_lbfgs`,
//! `minimize_lbfgs_b`, `minimize_trust_region_ncg`, `minimize_levenberg_marquardt`),
//! proximal/sparse solvers (`project_simplex`, `compute_lambda_max`,
//! `solve_elastic_net_cd`, `solve_elastic_net_path`, `minimize_fista`), and
//! Mehrotra IPM conic solvers (`solve_lp`, `solve_quantile_lp`, `solve_qp`).

use std::cell::RefCell;

use numpy::PyArray1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use so_core::{SoError, SoResult};
use so_linalg::Mat;
use so_optim::{
    AdmmQpConfig, AdmmWarmStart, Bounds, CoordinateDescentConfig, DiffObjective,
    FiniteDiffObjective, FistaConfig, GramSufficientStats, IpmConfig, LbfgsConfig,
    LeastSquaresObjective, LevenbergMarquardtConfig, LogBarrierQpConfig, NelderMeadConfig,
    OptimConfig, OptimResult, OptimStatus, PowellConfig, ScalarObjective, TrustRegionConfig,
    TwiceDiffObjective,
};

use crate::numpy_bridge::{
    Array1F64, Array2F64, mat_to_pyarray2, reject_numpy_masked, vec_bool_to_pyarray1,
    vec_f64_to_pyarray1, vec_usize_to_pyarray1, vec_vec_f64_to_pyarray2,
};
use crate::so_err_to_py;

fn require_callable(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if !obj.is_callable() {
        return Err(PyTypeError::new_err(format!("`{name}` must be callable")));
    }
    Ok(())
}

fn store_py_err(slot: &RefCell<Option<PyErr>>, err: PyErr, ctx: &str) -> SoError {
    let msg = format!("{ctx}: {err}");
    let mut guard = slot.borrow_mut();
    if guard.is_none() {
        *guard = Some(err);
    }
    SoError::InvalidInput(msg)
}

fn call_py_scalar_1d(
    func: &Bound<'_, PyAny>,
    x: f64,
    slot: &RefCell<Option<PyErr>>,
    ctx: &str,
) -> SoResult<f64> {
    if slot.borrow().is_some() {
        return Err(SoError::InvalidInput(format!(
            "{ctx}: aborted after Python error"
        )));
    }
    func.call1((x,))
        .and_then(|v| v.extract::<f64>())
        .map_err(|e| store_py_err(slot, e, ctx))
}

fn call_py_scalar_vec<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    x: &[f64],
    slot: &RefCell<Option<PyErr>>,
    ctx: &str,
) -> SoResult<f64> {
    if slot.borrow().is_some() {
        return Err(SoError::InvalidInput(format!(
            "{ctx}: aborted after Python error"
        )));
    }
    let x_arr = PyArray1::from_slice(py, x);
    func.call1((x_arr,))
        .and_then(|v| v.extract::<f64>())
        .map_err(|e| store_py_err(slot, e, ctx))
}

fn call_py_vec_into<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    x: &[f64],
    out: &mut [f64],
    slot: &RefCell<Option<PyErr>>,
    ctx: &str,
) -> SoResult<()> {
    if slot.borrow().is_some() {
        return Err(SoError::InvalidInput(format!(
            "{ctx}: aborted after Python error"
        )));
    }
    let x_arr = PyArray1::from_slice(py, x);
    let py_res = func
        .call1((x_arr,))
        .map_err(|e| store_py_err(slot, e, ctx))?;
    let vec_holder = Array1F64::extract(&py_res).map_err(|e| store_py_err(slot, e, ctx))?;
    let slice = vec_holder
        .as_slice()
        .map_err(|e| store_py_err(slot, e, ctx))?;
    if slice.len() != out.len() {
        return Err(SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: out.len(),
            actual: slice.len(),
        });
    }
    out.copy_from_slice(slice);
    Ok(())
}

struct PyScalarObj<'a, 'py> {
    py: Python<'py>,
    func: &'a Bound<'py, PyAny>,
    err: RefCell<Option<PyErr>>,
}

impl<'a, 'py> PyScalarObj<'a, 'py> {
    fn new(py: Python<'py>, func: &'a Bound<'py, PyAny>) -> Self {
        Self {
            py,
            func,
            err: RefCell::new(None),
        }
    }
}

impl ScalarObjective for PyScalarObj<'_, '_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        call_py_scalar_vec(self.py, self.func, x, &self.err, "objective")
    }
}

struct PyDiffObj<'a, 'py> {
    py: Python<'py>,
    func: &'a Bound<'py, PyAny>,
    grad: &'a Bound<'py, PyAny>,
    err: RefCell<Option<PyErr>>,
}

impl<'a, 'py> PyDiffObj<'a, 'py> {
    fn new(py: Python<'py>, func: &'a Bound<'py, PyAny>, grad: &'a Bound<'py, PyAny>) -> Self {
        Self {
            py,
            func,
            grad,
            err: RefCell::new(None),
        }
    }
}

impl ScalarObjective for PyDiffObj<'_, '_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        call_py_scalar_vec(self.py, self.func, x, &self.err, "objective")
    }
}

impl DiffObjective for PyDiffObj<'_, '_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let val = call_py_scalar_vec(self.py, self.func, x, &self.err, "objective")?;
        call_py_vec_into(self.py, self.grad, x, grad, &self.err, "gradient")?;
        Ok(val)
    }
}

struct PyTwiceDiffHvpObj<'a, 'py> {
    py: Python<'py>,
    func: &'a Bound<'py, PyAny>,
    grad: &'a Bound<'py, PyAny>,
    hvp: &'a Bound<'py, PyAny>,
    err: RefCell<Option<PyErr>>,
}

impl<'a, 'py> PyTwiceDiffHvpObj<'a, 'py> {
    fn new(
        py: Python<'py>,
        func: &'a Bound<'py, PyAny>,
        grad: &'a Bound<'py, PyAny>,
        hvp: &'a Bound<'py, PyAny>,
    ) -> Self {
        Self {
            py,
            func,
            grad,
            hvp,
            err: RefCell::new(None),
        }
    }
}

impl ScalarObjective for PyTwiceDiffHvpObj<'_, '_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        call_py_scalar_vec(self.py, self.func, x, &self.err, "objective")
    }
}

impl DiffObjective for PyTwiceDiffHvpObj<'_, '_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let val = call_py_scalar_vec(self.py, self.func, x, &self.err, "objective")?;
        call_py_vec_into(self.py, self.grad, x, grad, &self.err, "gradient")?;
        Ok(val)
    }
}

impl TwiceDiffObjective for PyTwiceDiffHvpObj<'_, '_> {
    fn hessian(&self, _x: &[f64]) -> SoResult<Mat<f64>> {
        Err(SoError::UnsupportedOperation(
            "dense Hessian is not provided when using custom HVP".to_owned(),
        ))
    }

    fn has_custom_hvp(&self) -> bool {
        true
    }

    fn hvp(&self, x: &[f64], v: &[f64], out: &mut [f64]) -> SoResult<()> {
        if self.err.borrow().is_some() {
            return Err(SoError::InvalidInput(
                "hvp: aborted after Python error".to_owned(),
            ));
        }
        let x_arr = PyArray1::from_slice(self.py, x);
        let v_arr = PyArray1::from_slice(self.py, v);
        let py_res = self
            .hvp
            .call1((x_arr, v_arr))
            .map_err(|e| store_py_err(&self.err, e, "hvp"))?;
        let vec_holder =
            Array1F64::extract(&py_res).map_err(|e| store_py_err(&self.err, e, "hvp"))?;
        let slice = vec_holder
            .as_slice()
            .map_err(|e| store_py_err(&self.err, e, "hvp"))?;
        if slice.len() != out.len() {
            return Err(SoError::DimensionMismatch {
                context: "hvp output".to_owned(),
                expected: out.len(),
                actual: slice.len(),
            });
        }
        out.copy_from_slice(slice);
        Ok(())
    }
}

struct PyLsFdObj<'a, 'py> {
    py: Python<'py>,
    residuals: &'a Bound<'py, PyAny>,
    m: usize,
    err: RefCell<Option<PyErr>>,
}

impl LeastSquaresObjective for PyLsFdObj<'_, '_> {
    fn residual_len(&self) -> usize {
        self.m
    }

    fn residuals(&self, x: &[f64], out: &mut [f64]) -> SoResult<()> {
        call_py_vec_into(self.py, self.residuals, x, out, &self.err, "residuals")
    }
}

struct PyLsJacObj<'a, 'py> {
    py: Python<'py>,
    residuals: &'a Bound<'py, PyAny>,
    jacobian: &'a Bound<'py, PyAny>,
    m: usize,
    err: RefCell<Option<PyErr>>,
}

impl LeastSquaresObjective for PyLsJacObj<'_, '_> {
    fn residual_len(&self) -> usize {
        self.m
    }

    fn residuals(&self, x: &[f64], out: &mut [f64]) -> SoResult<()> {
        call_py_vec_into(self.py, self.residuals, x, out, &self.err, "residuals")
    }

    fn jacobian(&self, x: &[f64]) -> SoResult<Mat<f64>> {
        if self.err.borrow().is_some() {
            return Err(SoError::InvalidInput(
                "jacobian: aborted after Python error".to_owned(),
            ));
        }
        let x_arr = PyArray1::from_slice(self.py, x);
        let py_res = self
            .jacobian
            .call1((x_arr,))
            .map_err(|e| store_py_err(&self.err, e, "jacobian"))?;
        let mat_holder =
            Array2F64::extract(&py_res).map_err(|e| store_py_err(&self.err, e, "jacobian"))?;
        let mat_ref = mat_holder
            .as_mat_ref()
            .map_err(|e| store_py_err(&self.err, e, "jacobian"))?;
        Ok(mat_ref.to_owned_mat())
    }
}

fn optim_status_str(status: OptimStatus) -> &'static str {
    match status {
        OptimStatus::Converged => "converged",
        OptimStatus::MaxIterations => "max_iterations",
        OptimStatus::LineSearchFailed => "line_search_failed",
        OptimStatus::Stagnated => "stagnated",
        OptimStatus::PrimalInfeasible => "primal_infeasible",
        OptimStatus::DualInfeasible => "dual_infeasible",
    }
}

fn make_optim_config(tol: f64, max_iter: usize) -> OptimConfig {
    let sub_tol = if tol.is_finite() && tol >= 0.0 {
        tol.min(1e-12)
    } else {
        1e-12
    };
    OptimConfig {
        max_iter,
        grad_tol: tol,
        f_tol: sub_tol,
        x_tol: sub_tol,
    }
}

/// Frozen rich result handle returned by smooth, derivative-free, and proximal minimizers.
#[pyclass(frozen, mapping, name = "OptimResult", module = "statoxide.optim")]
struct PyOptimResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyOptimResult, "OptimResult");

/// Frozen rich result handle returned by `solve_lp`.
#[pyclass(frozen, mapping, name = "LpResult", module = "statoxide.optim")]
struct PyLpResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyLpResult, "LpResult");

/// Frozen rich result handle returned by `solve_quantile_lp`.
#[pyclass(frozen, mapping, name = "QuantileLpResult", module = "statoxide.optim")]
struct PyQuantileLpResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyQuantileLpResult, "QuantileLpResult");

/// Frozen rich result handle returned by `solve_qp`.
#[pyclass(frozen, mapping, name = "QpResult", module = "statoxide.optim")]
struct PyQpResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyQpResult, "QpResult");

/// Frozen rich result handle returned by `solve_elastic_net_cd` and `solve_elastic_net_gram_cd`.
#[pyclass(
    frozen,
    mapping,
    name = "ElasticNetCdResult",
    module = "statoxide.optim"
)]
struct PyElasticNetCdResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyElasticNetCdResult, "ElasticNetCdResult");

/// Frozen rich result handle returned by `solve_elastic_net_path` and `solve_elastic_net_gram_path`.
#[pyclass(
    frozen,
    mapping,
    name = "ElasticNetPathResult",
    module = "statoxide.optim"
)]
struct PyElasticNetPathResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyElasticNetPathResult, "ElasticNetPathResult");

/// Frozen rich result handle returned by `solve_woodbury_admm_qp`.
#[pyclass(
    frozen,
    mapping,
    name = "WoodburyAdmmQpResult",
    module = "statoxide.optim"
)]
struct PyWoodburyAdmmQpResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyWoodburyAdmmQpResult, "WoodburyAdmmQpResult");

/// Frozen rich result handle returned by `solve_log_barrier_qp`.
#[pyclass(
    frozen,
    mapping,
    name = "LogBarrierQpResult",
    module = "statoxide.optim"
)]
struct PyLogBarrierQpResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyLogBarrierQpResult, "LogBarrierQpResult");

fn optim_result_to_handle(py: Python<'_>, res: OptimResult) -> PyResult<PyOptimResult> {
    let out = PyDict::new(py);
    out.set_item("x", vec_f64_to_pyarray1(py, res.x))?;
    out.set_item("value", res.value)?;
    match res.grad {
        Some(g) => out.set_item("grad", vec_f64_to_pyarray1(py, g))?,
        None => out.set_item("grad", py.None())?,
    }
    out.set_item("grad_norm", res.grad_norm)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("n_evals", res.n_evals)?;
    out.set_item("converged", res.converged)?;
    out.set_item("status", optim_status_str(res.status))?;
    match res.inv_hessian {
        Some(h) => out.set_item("inv_hessian", mat_to_pyarray2(py, h.as_ref())?)?,
        None => out.set_item("inv_hessian", py.None())?,
    }
    Ok(PyOptimResult::from_dict(out))
}

fn opt_bound_value(v: f64, is_lower: bool) -> Option<f64> {
    if (is_lower && v == f64::NEG_INFINITY) || (!is_lower && v == f64::INFINITY) {
        None
    } else {
        Some(v)
    }
}

fn extract_opt_bound_vec(
    obj: Option<&Bound<'_, PyAny>>,
    dim: usize,
    is_lower: bool,
) -> PyResult<Vec<Option<f64>>> {
    let Some(bound) = obj else {
        return Ok(vec![None; dim]);
    };
    if let Ok(scalar) = bound.extract::<f64>() {
        return Ok(vec![opt_bound_value(scalar, is_lower); dim]);
    }
    if let Ok(arr) = Array1F64::extract(bound) {
        let slice = arr.as_slice()?;
        if slice.len() != dim {
            return Err(PyValueError::new_err(format!(
                "bounds length mismatch: expected {dim}, got {}",
                slice.len()
            )));
        }
        return Ok(slice
            .iter()
            .map(|&v| opt_bound_value(v, is_lower))
            .collect());
    }
    let iter = bound.try_iter().map_err(|_| {
        PyTypeError::new_err("bounds must be None, a scalar float, or a 1D sequence of float/None")
    })?;
    let mut out = Vec::with_capacity(dim);
    for item in iter {
        let elem = item?;
        if elem.is_none() {
            out.push(None);
        } else {
            let v = elem.extract::<f64>()?;
            out.push(opt_bound_value(v, is_lower));
        }
    }
    if out.len() != dim {
        return Err(PyValueError::new_err(format!(
            "bounds length mismatch: expected {dim}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

/// Solve a standard-form linear program: $\min c^\top x$ s.t. $A x = b, x \ge 0$.
#[pyfunction]
#[pyo3(signature = (c, a, b, tol = 1e-10, max_iter = 200))]
fn solve_lp<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyLpResult> {
    let c_holder = Array1F64::extract(c)?;
    let a_holder = Array2F64::extract(a)?;
    let b_holder = Array1F64::extract(b)?;
    let c_slice = c_holder.as_slice()?;
    let a_ref = a_holder.as_mat_ref()?;
    let b_slice = b_holder.as_slice()?;
    let cfg = IpmConfig {
        max_iter,
        tol,
        ..IpmConfig::default()
    };

    let res = py
        .detach(|| so_optim::solve_lp(c_slice, a_ref, b_slice, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("x", vec_f64_to_pyarray1(py, res.x))?;
    out.set_item("y", vec_f64_to_pyarray1(py, res.y))?;
    out.set_item("s", vec_f64_to_pyarray1(py, res.s))?;
    out.set_item("objective", res.objective)?;
    out.set_item("primal_residual", res.primal_residual)?;
    out.set_item("dual_residual", res.dual_residual)?;
    out.set_item("duality_gap", res.duality_gap)?;
    out.set_item("complementarity", res.complementarity)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(PyLpResult::from_dict(out))
}

/// Solve linear quantile regression $\min_\beta \sum_i \rho_\tau(y_i - x_i^\top \beta)$.
#[pyfunction]
#[pyo3(signature = (x, y, tau, tol = 1e-10, max_iter = 200))]
fn solve_quantile_lp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    tau: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyQuantileLpResult> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;
    let cfg = IpmConfig {
        max_iter,
        tol,
        ..IpmConfig::default()
    };

    let res = py
        .detach(|| so_optim::solve_quantile_lp(x_ref, y_slice, tau, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("coef", vec_f64_to_pyarray1(py, res.coef))?;
    out.set_item("check_loss", res.check_loss)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    out.set_item("primal_residual", res.lp_result.primal_residual)?;
    out.set_item("dual_residual", res.lp_result.dual_residual)?;
    out.set_item("duality_gap", res.lp_result.duality_gap)?;
    Ok(PyQuantileLpResult::from_dict(out))
}

/// Solve a convex quadratic program:
/// $\min \frac{1}{2} x^\top H x + c^\top x$ s.t. $A_{\text{eq}} x = b_{\text{eq}}, G_{\text{ineq}} x \le h_{\text{ineq}}$.
#[pyfunction]
#[pyo3(signature = (h, c, a_eq = None, b_eq = None, g_ineq = None, h_ineq = None, tol = 1e-10, max_iter = 200))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches standard convex QP signature (H, c, A_eq, b_eq, G_ineq, h_ineq, tol, max_iter)"
)]
fn solve_qp<'py>(
    py: Python<'py>,
    h: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    a_eq: Option<&Bound<'py, PyAny>>,
    b_eq: Option<&Bound<'py, PyAny>>,
    g_ineq: Option<&Bound<'py, PyAny>>,
    h_ineq: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyQpResult> {
    let h_holder = Array2F64::extract(h)?;
    let c_holder = Array1F64::extract(c)?;
    let eq_holders = match (a_eq, b_eq) {
        (Some(a), Some(b)) => Some((Array2F64::extract(a)?, Array1F64::extract(b)?)),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "solve_qp requires both `a_eq` and `b_eq` when specifying equality constraints",
            ));
        }
    };
    let ineq_holders = match (g_ineq, h_ineq) {
        (Some(g), Some(hv)) => Some((Array2F64::extract(g)?, Array1F64::extract(hv)?)),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "solve_qp requires both `g_ineq` and `h_ineq` when specifying inequality constraints",
            ));
        }
    };

    let h_ref = h_holder.as_mat_ref()?;
    let c_slice = c_holder.as_slice()?;
    let eq_pair = match &eq_holders {
        Some((a, b)) => Some((a.as_mat_ref()?, b.as_slice()?)),
        None => None,
    };
    let ineq_pair = match &ineq_holders {
        Some((g, hv)) => Some((g.as_mat_ref()?, hv.as_slice()?)),
        None => None,
    };
    let cfg = IpmConfig {
        max_iter,
        tol,
        ..IpmConfig::default()
    };

    let res = py
        .detach(|| so_optim::solve_qp(h_ref, c_slice, eq_pair, ineq_pair, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("x", vec_f64_to_pyarray1(py, res.x))?;
    out.set_item("y", vec_f64_to_pyarray1(py, res.y))?;
    out.set_item("z", vec_f64_to_pyarray1(py, res.z))?;
    out.set_item("s", vec_f64_to_pyarray1(py, res.s))?;
    out.set_item("objective", res.objective)?;
    out.set_item("primal_residual", res.primal_residual)?;
    out.set_item("dual_residual", res.dual_residual)?;
    out.set_item("duality_gap", res.duality_gap)?;
    out.set_item("complementarity", res.complementarity)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(PyQpResult::from_dict(out))
}

/// Solve weighted ElasticNet ($L_1 + L_2$) penalized least squares via active-set coordinate descent.
///
/// Note: Python reserves `lambda`, so the regularization strength parameter is named `lam`.
/// When `standardize=True`, columns are scaled to unit population standard deviation before
/// solving and mapped back to the original feature scale (matching `glmnet`).
#[pyfunction]
#[pyo3(signature = (x, y, lam, alpha = 1.0, standardize = false, fit_intercept = true, non_negative = false, weights = None, tol = 1e-10, max_iter = 10_000))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ElasticNet coordinate descent configuration surface"
)]
fn solve_elastic_net_cd<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lam: f64,
    alpha: f64,
    standardize: bool,
    fit_intercept: bool,
    non_negative: bool,
    weights: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyElasticNetCdResult> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let w_holder = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };

    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;
    let w_slice = match &w_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        non_negative,
        max_iter,
        tol,
        penalty_factors: None,
    };

    let res = py
        .detach(|| {
            if !standardize || x_ref.nrows() == 0 || x_ref.ncols() == 0 {
                return so_optim::solve_elastic_net_cd(x_ref, y_slice, w_slice, lam, &cfg);
            }
            let std_cols = so_optim::standardize_columns(x_ref, w_slice, fit_intercept)?;
            let mut solved =
                so_optim::solve_elastic_net_cd(std_cols.x.as_ref(), y_slice, w_slice, lam, &cfg)?;
            so_optim::unscale_elastic_net(
                &mut solved.coef,
                &mut solved.intercept,
                &std_cols.means,
                &std_cols.stds,
                fit_intercept,
            )?;
            Ok(solved)
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("intercept", res.intercept)?;
    out.set_item("coef", vec_f64_to_pyarray1(py, res.coef))?;
    out.set_item("lam", res.lambda)?;
    out.set_item("objective", res.objective)?;
    out.set_item("max_kkt_violation", res.max_kkt_violation)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(PyElasticNetCdResult::from_dict(out))
}

/// Find a root $x^* \in [a, b]$ satisfying $f(x^*) = 0$ via the Brent–Dekker algorithm.
#[pyfunction]
#[pyo3(signature = (func, a, b, tol = 1e-12, max_iter = 200))]
fn brent_root(func: &Bound<'_, PyAny>, a: f64, b: f64, tol: f64, max_iter: usize) -> PyResult<f64> {
    require_callable(func, "func")?;
    let py_err: RefCell<Option<PyErr>> = RefCell::new(None);
    let res = so_optim::brent_root_try(
        |x| call_py_scalar_1d(func, x, &py_err, "brent_root"),
        a,
        b,
        tol,
        max_iter,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    res.map_err(so_err_to_py)
}

/// Minimize a 1D unimodal objective on $[a, b]$ via Brent's method, returning `(x_min, f_min)`.
#[pyfunction]
#[pyo3(signature = (func, a, b, tol = 1e-12, max_iter = 200))]
fn brent_min(
    func: &Bound<'_, PyAny>,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<(f64, f64)> {
    require_callable(func, "func")?;
    let py_err: RefCell<Option<PyErr>> = RefCell::new(None);
    let res = so_optim::brent_min_try(
        |x| call_py_scalar_1d(func, x, &py_err, "brent_min"),
        a,
        b,
        tol,
        max_iter,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    res.map_err(so_err_to_py)
}

/// Minimize a 1D unimodal objective on $[a, b]$ via golden-section search, returning `(x_min, f_min)`.
#[pyfunction]
#[pyo3(signature = (func, a, b, tol = 1e-12, max_iter = 200))]
fn golden_section_min(
    func: &Bound<'_, PyAny>,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<(f64, f64)> {
    require_callable(func, "func")?;
    let py_err: RefCell<Option<PyErr>> = RefCell::new(None);
    let res = so_optim::golden_section_min_try(
        |x| call_py_scalar_1d(func, x, &py_err, "golden_section_min"),
        a,
        b,
        tol,
        max_iter,
    );
    if let Some(e) = py_err.into_inner() {
        return Err(e);
    }
    res.map_err(so_err_to_py)
}

/// Derivative-free Nelder–Mead simplex minimization with Gao–Han (2012) adaptive parameters.
#[pyfunction]
#[pyo3(signature = (func, x0, tol = 1e-8, max_iter = 2000))]
fn nelder_mead<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(func, "func")?;
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    let cfg = NelderMeadConfig {
        max_iter: Some(max_iter),
        f_tol: tol,
        x_tol: tol,
        ..NelderMeadConfig::default()
    };
    let obj = PyScalarObj::new(py, func);
    let res = so_optim::nelder_mead(&obj, x0_slice, &cfg);
    if let Some(e) = obj.err.into_inner() {
        return Err(e);
    }
    optim_result_to_handle(py, res.map_err(so_err_to_py)?)
}

/// Derivative-free Powell conjugate direction-set minimization.
#[pyfunction]
#[pyo3(signature = (func, x0, tol = 1e-8, max_iter = 2000))]
fn powell<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(func, "func")?;
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    let line_tol = if tol.is_finite() && tol > 0.0 {
        (tol * 0.1).clamp(1e-14, 1e-8)
    } else {
        1e-12
    };
    let cfg = PowellConfig {
        max_iter,
        f_tol: tol,
        x_tol: tol,
        line_tol,
    };
    let obj = PyScalarObj::new(py, func);
    let res = so_optim::powell(&obj, x0_slice, &cfg);
    if let Some(e) = obj.err.into_inner() {
        return Err(e);
    }
    optim_result_to_handle(py, res.map_err(so_err_to_py)?)
}

/// Dense BFGS quasi-Newton minimization with Strong Wolfe line search.
///
/// When `grad` is `None`, central finite differences (`FiniteDiffObjective`) are used.
#[pyfunction]
#[pyo3(signature = (func, x0, grad = None, tol = 1e-8, max_iter = 500))]
fn minimize_bfgs<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    grad: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(func, "func")?;
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    let cfg = make_optim_config(tol, max_iter);

    let solved = if let Some(grad_fn) = grad {
        require_callable(grad_fn, "grad")?;
        let obj = PyDiffObj::new(py, func, grad_fn);
        let res = so_optim::minimize_bfgs(&obj, x0_slice, &cfg);
        if let Some(e) = obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    } else {
        let scalar_obj = PyScalarObj::new(py, func);
        let res = {
            let fd = FiniteDiffObjective::new(&scalar_obj);
            so_optim::minimize_bfgs(&fd, x0_slice, &cfg)
        };
        if let Some(e) = scalar_obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    };
    optim_result_to_handle(py, solved)
}

/// Limited-memory L-BFGS minimization with Strong Wolfe line search.
///
/// When `grad` is `None`, central finite differences (`FiniteDiffObjective`) are used.
#[pyfunction]
#[pyo3(signature = (func, x0, grad = None, m = 10, tol = 1e-8, max_iter = 500))]
fn minimize_lbfgs<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    grad: Option<&Bound<'py, PyAny>>,
    m: usize,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(func, "func")?;
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    let cfg = LbfgsConfig {
        optim: make_optim_config(tol, max_iter),
        memory: m,
        ..LbfgsConfig::default()
    };

    let solved = if let Some(grad_fn) = grad {
        require_callable(grad_fn, "grad")?;
        let obj = PyDiffObj::new(py, func, grad_fn);
        let res = so_optim::minimize_lbfgs(&obj, x0_slice, &cfg);
        if let Some(e) = obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    } else {
        let scalar_obj = PyScalarObj::new(py, func);
        let res = {
            let fd = FiniteDiffObjective::new(&scalar_obj);
            so_optim::minimize_lbfgs(&fd, x0_slice, &cfg)
        };
        if let Some(e) = scalar_obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    };
    optim_result_to_handle(py, solved)
}

/// Box-constrained L-BFGS-B minimization (Byrd–Lu–Nocedal–Zhu).
///
/// `lower` and `upper` may be `None`, a scalar float, a 1D float array (`-inf`/`+inf`
/// treated as unbounded), or a sequence of `float | None`. When `grad` is `None`,
/// central finite differences (`FiniteDiffObjective`) are used.
#[pyfunction]
#[pyo3(signature = (func, x0, lower = None, upper = None, grad = None, m = 10, tol = 1e-8, max_iter = 500))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches L-BFGS-B solver signature with box bounds and optional gradient"
)]
fn minimize_lbfgs_b<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    lower: Option<&Bound<'py, PyAny>>,
    upper: Option<&Bound<'py, PyAny>>,
    grad: Option<&Bound<'py, PyAny>>,
    m: usize,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(func, "func")?;
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    let dim = x0_slice.len();
    let lowers = extract_opt_bound_vec(lower, dim, true)?;
    let uppers = extract_opt_bound_vec(upper, dim, false)?;
    let bounds = Bounds::new(lowers.into_iter().zip(uppers).collect()).map_err(so_err_to_py)?;
    let cfg = LbfgsConfig {
        optim: make_optim_config(tol, max_iter),
        memory: m,
        ..LbfgsConfig::default()
    };

    let solved = if let Some(grad_fn) = grad {
        require_callable(grad_fn, "grad")?;
        let obj = PyDiffObj::new(py, func, grad_fn);
        let res = so_optim::minimize_lbfgs_b(&obj, x0_slice, &bounds, &cfg);
        if let Some(e) = obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    } else {
        let scalar_obj = PyScalarObj::new(py, func);
        let res = {
            let fd = FiniteDiffObjective::new(&scalar_obj);
            so_optim::minimize_lbfgs_b(&fd, x0_slice, &bounds, &cfg)
        };
        if let Some(e) = scalar_obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    };
    optim_result_to_handle(py, solved)
}

/// Trust-Region Newton-CG minimization (Steihaug–Toint truncated CG) using exact
/// Hessian-vector products `hvp(x, v)`.
#[pyfunction]
#[pyo3(signature = (func, grad, hvp, x0, tol = 1e-8, max_iter = 500))]
fn minimize_trust_region_ncg<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    grad: &Bound<'py, PyAny>,
    hvp: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(func, "func")?;
    require_callable(grad, "grad")?;
    require_callable(hvp, "hvp")?;
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    let cfg = TrustRegionConfig {
        optim: make_optim_config(tol, max_iter),
        ..TrustRegionConfig::default()
    };
    let obj = PyTwiceDiffHvpObj::new(py, func, grad, hvp);
    let res = so_optim::minimize_trust_region_ncg(&obj, x0_slice, &cfg);
    if let Some(e) = obj.err.into_inner() {
        return Err(e);
    }
    optim_result_to_handle(py, res.map_err(so_err_to_py)?)
}

/// Levenberg–Marquardt nonlinear least-squares solver minimizing $\frac{1}{2} \|r(x)\|_2^2$.
///
/// When `jacobian` is `None`, central-difference Jacobians are computed automatically.
#[pyfunction]
#[pyo3(signature = (residuals, x0, jacobian = None, tol = 1e-10, max_iter = 500))]
fn minimize_levenberg_marquardt<'py>(
    py: Python<'py>,
    residuals: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    jacobian: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(residuals, "residuals")?;
    if let Some(jac_fn) = jacobian {
        require_callable(jac_fn, "jacobian")?;
    }
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    if x0_slice.is_empty() {
        return Err(so_err_to_py(SoError::InvalidInput(
            "initial parameter vector `x0` must be non-empty".to_owned(),
        )));
    }
    let probe = residuals.call1((PyArray1::from_slice(py, x0_slice),))?;
    let probe_arr = Array1F64::extract(&probe)?;
    let m = probe_arr.as_slice()?.len();
    let cfg = LevenbergMarquardtConfig {
        optim: make_optim_config(tol, max_iter),
        ..LevenbergMarquardtConfig::default()
    };

    let solved = if let Some(jac_fn) = jacobian {
        let obj = PyLsJacObj {
            py,
            residuals,
            jacobian: jac_fn,
            m,
            err: RefCell::new(None),
        };
        let res = so_optim::minimize_levenberg_marquardt(&obj, x0_slice, &cfg);
        if let Some(e) = obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    } else {
        let obj = PyLsFdObj {
            py,
            residuals,
            m,
            err: RefCell::new(None),
        };
        let res = so_optim::minimize_levenberg_marquardt(&obj, x0_slice, &cfg);
        if let Some(e) = obj.err.into_inner() {
            return Err(e);
        }
        res.map_err(so_err_to_py)?
    };
    optim_result_to_handle(py, solved)
}

fn extract_box_bound_array<'py>(obj: &Bound<'py, PyAny>, dim: usize) -> PyResult<Array1F64<'py>> {
    reject_numpy_masked(obj, "bound")?;
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "expected a scalar float or 1D float64 NumPy array / numeric sequence for box bound (not bool)",
        ));
    }
    if let Ok(arr) = Array1F64::extract(obj) {
        return Ok(arr);
    }
    if let Ok(scalar) = obj.extract::<f64>() {
        return Ok(Array1F64::Owned(vec![scalar; dim]));
    }
    Err(PyTypeError::new_err(
        "expected a scalar float or 1D float64 NumPy array / numeric sequence for box bound",
    ))
}

/// Exact Euclidean projection of `v` onto the probability simplex $\Delta_r$ (default $r = 1$).
#[pyfunction]
#[pyo3(signature = (v, radius = 1.0))]
fn project_simplex<'py>(
    py: Python<'py>,
    v: &Bound<'py, PyAny>,
    radius: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v_holder = Array1F64::extract(v)?;
    let v_slice = v_holder.as_slice()?;
    let proj = py
        .detach(|| so_optim::project_simplex(v_slice, radius))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, proj))
}

/// Exact Euclidean projection of `v` onto the box-constrained simplex hyperplane
/// $\{x \in \mathbb{R}^p : \ell_i \le x_i \le u_i,\; \sum_i x_i = \text{target\_sum}\}$.
///
/// Supports infinite one-sided or two-sided bounds (`-inf`, `+inf`) and scalar or 1D array
/// `lb` / `ub`.
#[pyfunction]
#[pyo3(signature = (v, lb, ub, target_sum = 1.0))]
fn project_box_simplex<'py>(
    py: Python<'py>,
    v: &Bound<'py, PyAny>,
    lb: &Bound<'py, PyAny>,
    ub: &Bound<'py, PyAny>,
    target_sum: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v_holder = Array1F64::extract(v)?;
    let v_slice = v_holder.as_slice()?;
    let lb_holder = extract_box_bound_array(lb, v_slice.len())?;
    let ub_holder = extract_box_bound_array(ub, v_slice.len())?;
    let lb_slice = lb_holder.as_slice()?;
    let ub_slice = ub_holder.as_slice()?;
    let proj = py
        .detach(|| so_optim::project_box_simplex(v_slice, lb_slice, ub_slice, target_sum))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, proj))
}

/// Compute the smallest ElasticNet penalty $\lambda_{\max}$ at which $\hat{\beta} = 0$.
#[pyfunction]
#[pyo3(signature = (x, y, alpha = 1.0, standardize = false, fit_intercept = true, weights = None))]
fn compute_lambda_max(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alpha: f64,
    standardize: bool,
    fit_intercept: bool,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let w_holder = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;
    let w_slice = match &w_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        ..CoordinateDescentConfig::default()
    };
    py.detach(|| {
        if !standardize || x_ref.nrows() == 0 || x_ref.ncols() == 0 {
            return so_optim::compute_lambda_max(x_ref, y_slice, w_slice, &cfg);
        }
        let std_cols = so_optim::standardize_columns(x_ref, w_slice, fit_intercept)?;
        so_optim::compute_lambda_max(std_cols.x.as_ref(), y_slice, w_slice, &cfg)
    })
    .map_err(so_err_to_py)
}

/// Solve a warm-started ElasticNet regularization path across `lambdas` via active-set
/// coordinate descent with Tibshirani sequential strong rules.
#[pyfunction]
#[pyo3(signature = (x, y, lambdas, alpha = 1.0, standardize = false, fit_intercept = true, non_negative = false, weights = None, tol = 1e-8, max_iter = 10_000))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ElasticNet regularization path configuration surface"
)]
fn solve_elastic_net_path<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambdas: &Bound<'py, PyAny>,
    alpha: f64,
    standardize: bool,
    fit_intercept: bool,
    non_negative: bool,
    weights: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyElasticNetPathResult> {
    let x_holder = Array2F64::extract(x)?;
    let y_holder = Array1F64::extract(y)?;
    let lam_holder = Array1F64::extract(lambdas)?;
    let w_holder = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };

    let x_ref = x_holder.as_mat_ref()?;
    let y_slice = y_holder.as_slice()?;
    let lam_slice = lam_holder.as_slice()?;
    let w_slice = match &w_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        non_negative,
        max_iter,
        tol,
        penalty_factors: None,
    };

    let res = py
        .detach(|| {
            if !standardize || x_ref.nrows() == 0 || x_ref.ncols() == 0 {
                return so_optim::solve_elastic_net_path(x_ref, y_slice, w_slice, lam_slice, &cfg);
            }
            let std_cols = so_optim::standardize_columns(x_ref, w_slice, fit_intercept)?;
            let mut path = so_optim::solve_elastic_net_path(
                std_cols.x.as_ref(),
                y_slice,
                w_slice,
                lam_slice,
                &cfg,
            )?;
            for (coef, intercept) in path.coefs.iter_mut().zip(path.intercepts.iter_mut()) {
                so_optim::unscale_elastic_net(
                    coef,
                    intercept,
                    &std_cols.means,
                    &std_cols.stds,
                    fit_intercept,
                )?;
            }
            Ok(path)
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("lambdas", vec_f64_to_pyarray1(py, res.lambdas))?;
    out.set_item("intercepts", vec_f64_to_pyarray1(py, res.intercepts))?;
    out.set_item("coefs", vec_vec_f64_to_pyarray2(py, &res.coefs)?)?;
    out.set_item("objectives", vec_f64_to_pyarray1(py, res.objectives))?;
    out.set_item(
        "max_kkt_violations",
        vec_f64_to_pyarray1(py, res.max_kkt_violations),
    )?;
    out.set_item("iterations", vec_usize_to_pyarray1(py, res.iterations)?)?;
    out.set_item("converged", vec_bool_to_pyarray1(py, res.converged))?;
    Ok(PyElasticNetPathResult::from_dict(out))
}

fn call_py_prox_into<'py>(
    py: Python<'py>,
    prox: &Bound<'py, PyAny>,
    v: &[f64],
    step: f64,
    out: &mut [f64],
    slot: &RefCell<Option<PyErr>>,
) -> SoResult<()> {
    if slot.borrow().is_some() {
        return Err(SoError::InvalidInput(
            "prox: aborted after Python error".to_owned(),
        ));
    }
    let v_arr = PyArray1::from_slice(py, v);
    let py_res = prox
        .call1((v_arr, step))
        .map_err(|e| store_py_err(slot, e, "prox"))?;
    let vec_holder = Array1F64::extract(&py_res).map_err(|e| store_py_err(slot, e, "prox"))?;
    let slice = vec_holder
        .as_slice()
        .map_err(|e| store_py_err(slot, e, "prox"))?;
    if slice.len() != out.len() {
        return Err(SoError::DimensionMismatch {
            context: "prox output".to_owned(),
            expected: out.len(),
            actual: slice.len(),
        });
    }
    out.copy_from_slice(slice);
    Ok(())
}

/// Minimize a composite convex objective $f(x) + g(x)$ via Beck–Teboulle FISTA with
/// adaptive Lipschitz backtracking and O'Donoghue–Candès gradient restart.
///
/// `prox(v, step)` must return $\operatorname{prox}_{\text{step} \cdot g}(v)$ as a 1D array.
/// If `grad` is `None`, central finite differences (`FiniteDiffObjective`) are used.
#[pyfunction]
#[pyo3(signature = (func, grad, prox, x0, step_size = 1.0, tol = 1e-8, max_iter = 1000))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches FISTA composite optimization signature (func, grad, prox, x0, step_size, tol, max_iter)"
)]
fn minimize_fista<'py>(
    py: Python<'py>,
    func: &Bound<'py, PyAny>,
    grad: Option<&Bound<'py, PyAny>>,
    prox: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    step_size: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyOptimResult> {
    require_callable(func, "func")?;
    require_callable(prox, "prox")?;
    if !step_size.is_finite() || step_size <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "minimize_fista: `step_size` must be finite and strictly positive, got {step_size}"
        )));
    }
    let x0_holder = Array1F64::extract(x0)?;
    let x0_slice = x0_holder.as_slice()?;
    let cfg = FistaConfig {
        optim: make_optim_config(tol, max_iter),
        initial_lipschitz: 1.0 / step_size,
        ..FistaConfig::default()
    };

    let prox_err: RefCell<Option<PyErr>> = RefCell::new(None);
    let (res, smooth_err) = if let Some(grad_fn) = grad {
        require_callable(grad_fn, "grad")?;
        let obj = PyDiffObj::new(py, func, grad_fn);
        let res = so_optim::minimize_fista(
            &obj,
            |v, step, out| call_py_prox_into(py, prox, v, step, out, &prox_err),
            x0_slice,
            &cfg,
        );
        (res, obj.err.into_inner())
    } else {
        let scalar_obj = PyScalarObj::new(py, func);
        let res = {
            let fd = FiniteDiffObjective::new(&scalar_obj);
            so_optim::minimize_fista(
                &fd,
                |v, step, out| call_py_prox_into(py, prox, v, step, out, &prox_err),
                x0_slice,
                &cfg,
            )
        };
        (res, scalar_obj.err.into_inner())
    };
    if let Some(e) = smooth_err {
        return Err(e);
    }
    if let Some(e) = prox_err.into_inner() {
        return Err(e);
    }
    optim_result_to_handle(py, res.map_err(so_err_to_py)?)
}

/// Solve weighted ElasticNet ($L_1 + L_2$) directly from $p \times p$ sufficient statistics
/// $(X^\top X, X^\top y, n)$ via $O(p^2)$ active-set coordinate descent.
///
/// When `x_mean` and `y_mean` are supplied, `xtx` and `xty` represent centered sufficient
/// statistics ($G_c = X_c^\top X_c$, $c_c = X_c^\top y_c$) and `fit_intercept` defaults to
/// `True`; otherwise `fit_intercept` defaults to `False`.
#[pyfunction]
#[pyo3(signature = (
    xtx,
    xty,
    n,
    lam,
    alpha = 1.0,
    fit_intercept = None,
    non_negative = false,
    x_mean = None,
    y_mean = None,
    warm_start = None,
    penalty_factors = None,
    tol = 1e-10,
    max_iter = 10_000,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Gram ElasticNet coordinate descent configuration surface"
)]
fn solve_elastic_net_gram_cd<'py>(
    py: Python<'py>,
    xtx: &Bound<'py, PyAny>,
    xty: &Bound<'py, PyAny>,
    n: usize,
    lam: f64,
    alpha: f64,
    fit_intercept: Option<bool>,
    non_negative: bool,
    x_mean: Option<&Bound<'py, PyAny>>,
    y_mean: Option<f64>,
    warm_start: Option<&Bound<'py, PyAny>>,
    penalty_factors: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyElasticNetCdResult> {
    let xtx_holder = Array2F64::extract(xtx)?;
    let xty_holder = Array1F64::extract(xty)?;
    let x_mean_holder = match x_mean {
        Some(xm) => Some(Array1F64::extract(xm)?),
        None => None,
    };
    let ws_holder = match warm_start {
        Some(ws) => Some(Array1F64::extract(ws)?),
        None => None,
    };
    let pf_vec = match penalty_factors {
        Some(pf) => Some(Array1F64::extract(pf)?.as_slice()?.to_vec()),
        None => None,
    };

    let xtx_ref = xtx_holder.as_mat_ref()?;
    let xty_slice = xty_holder.as_slice()?;
    let x_mean_slice = match &x_mean_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let ws_slice = match &ws_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let fit_int = fit_intercept.unwrap_or(x_mean_slice.is_some() || y_mean.is_some());
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept: fit_int,
        non_negative,
        max_iter,
        tol,
        penalty_factors: pf_vec,
    };
    let gram = GramSufficientStats {
        xtx: xtx_ref,
        xty: xty_slice,
        n,
        x_mean: x_mean_slice,
        y_mean,
    };

    let res = py
        .detach(|| so_optim::solve_elastic_net_gram_cd(&gram, lam, ws_slice, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("intercept", res.intercept)?;
    out.set_item("coef", vec_f64_to_pyarray1(py, res.coef))?;
    out.set_item("lam", res.lambda)?;
    out.set_item("objective", res.objective)?;
    out.set_item("max_kkt_violation", res.max_kkt_violation)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(PyElasticNetCdResult::from_dict(out))
}

/// Solve a warm-started ElasticNet regularization path across `lambdas` directly from
/// $p \times p$ sufficient statistics $(X^\top X, X^\top y, n)$.
#[pyfunction]
#[pyo3(signature = (
    xtx,
    xty,
    n,
    lambdas,
    alpha = 1.0,
    fit_intercept = None,
    non_negative = false,
    x_mean = None,
    y_mean = None,
    penalty_factors = None,
    tol = 1e-8,
    max_iter = 10_000,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Gram ElasticNet regularization path configuration surface"
)]
fn solve_elastic_net_gram_path<'py>(
    py: Python<'py>,
    xtx: &Bound<'py, PyAny>,
    xty: &Bound<'py, PyAny>,
    n: usize,
    lambdas: &Bound<'py, PyAny>,
    alpha: f64,
    fit_intercept: Option<bool>,
    non_negative: bool,
    x_mean: Option<&Bound<'py, PyAny>>,
    y_mean: Option<f64>,
    penalty_factors: Option<&Bound<'py, PyAny>>,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyElasticNetPathResult> {
    let xtx_holder = Array2F64::extract(xtx)?;
    let xty_holder = Array1F64::extract(xty)?;
    let lam_holder = Array1F64::extract(lambdas)?;
    let x_mean_holder = match x_mean {
        Some(xm) => Some(Array1F64::extract(xm)?),
        None => None,
    };
    let pf_vec = match penalty_factors {
        Some(pf) => Some(Array1F64::extract(pf)?.as_slice()?.to_vec()),
        None => None,
    };

    let xtx_ref = xtx_holder.as_mat_ref()?;
    let xty_slice = xty_holder.as_slice()?;
    let lam_slice = lam_holder.as_slice()?;
    let x_mean_slice = match &x_mean_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let fit_int = fit_intercept.unwrap_or(x_mean_slice.is_some() || y_mean.is_some());
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept: fit_int,
        non_negative,
        max_iter,
        tol,
        penalty_factors: pf_vec,
    };
    let gram = GramSufficientStats {
        xtx: xtx_ref,
        xty: xty_slice,
        n,
        x_mean: x_mean_slice,
        y_mean,
    };

    let res = py
        .detach(|| so_optim::solve_elastic_net_gram_path(&gram, lam_slice, &cfg))
        .map_err(so_err_to_py)?;

    let k = res.len();
    let mut lambdas_out = Vec::with_capacity(k);
    let mut intercepts = Vec::with_capacity(k);
    let mut coefs = Vec::with_capacity(k);
    let mut objectives = Vec::with_capacity(k);
    let mut max_kkt_violations = Vec::with_capacity(k);
    let mut iterations = Vec::with_capacity(k);
    let mut converged = Vec::with_capacity(k);
    for item in res {
        lambdas_out.push(item.lambda);
        intercepts.push(item.intercept);
        coefs.push(item.coef);
        objectives.push(item.objective);
        max_kkt_violations.push(item.max_kkt_violation);
        iterations.push(item.iterations);
        converged.push(item.converged);
    }

    let out = PyDict::new(py);
    out.set_item("lambdas", vec_f64_to_pyarray1(py, lambdas_out))?;
    out.set_item("intercepts", vec_f64_to_pyarray1(py, intercepts))?;
    out.set_item("coefs", vec_vec_f64_to_pyarray2(py, &coefs)?)?;
    out.set_item("objectives", vec_f64_to_pyarray1(py, objectives))?;
    out.set_item(
        "max_kkt_violations",
        vec_f64_to_pyarray1(py, max_kkt_violations),
    )?;
    out.set_item("iterations", vec_usize_to_pyarray1(py, iterations)?)?;
    out.set_item("converged", vec_bool_to_pyarray1(py, converged))?;
    Ok(PyElasticNetPathResult::from_dict(out))
}

/// Solve the non-negative Gram-matrix Ridge quadratic program
/// $\min_{\beta \ge 0} \frac{1}{2}\beta^\top (G_{\text{PSD}} + \lambda I_p) \beta - c^\top \beta$
/// via Lawson–Hanson active-set pivoting.
#[pyfunction]
#[pyo3(signature = (g_psd, xty, n, lam, init_coef = None, tol = 1e-12))]
fn solve_non_negative_gram_ridge_active_set<'py>(
    py: Python<'py>,
    g_psd: &Bound<'py, PyAny>,
    xty: &Bound<'py, PyAny>,
    n: usize,
    lam: f64,
    init_coef: Option<&Bound<'py, PyAny>>,
    tol: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let g_holder = Array2F64::extract(g_psd)?;
    let xty_holder = Array1F64::extract(xty)?;
    let init_holder = match init_coef {
        Some(init) => Some(Array1F64::extract(init)?),
        None => None,
    };
    let g_ref = g_holder.as_mat_ref()?;
    let xty_slice = xty_holder.as_slice()?;
    let init_slice = match &init_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let coef = py
        .detach(|| {
            so_optim::solve_non_negative_gram_ridge_active_set(
                g_ref, xty_slice, n, lam, init_slice, tol,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, coef))
}

fn extract_admm_warm_start(obj: &Bound<'_, PyAny>) -> PyResult<AdmmWarmStart> {
    let owned_dict;
    let dict = if let Ok(d) = obj.cast::<PyDict>() {
        d
    } else if obj.hasattr("to_dict")? {
        owned_dict = obj.call_method0("to_dict")?.cast_into::<PyDict>().map_err(|_| {
            PyTypeError::new_err(
                "`warm_start` must be a dict with keys 'x', 'z_box', 'z_lin', 'y_box', 'y_lin' (or empty dict)",
            )
        })?;
        &owned_dict
    } else {
        return Err(PyTypeError::new_err(
            "`warm_start` must be a dict with keys 'x', 'z_box', 'z_lin', 'y_box', 'y_lin' (or empty dict)",
        ));
    };
    if dict.is_empty() {
        return Ok(AdmmWarmStart::default());
    }
    let get_vec = |key: &str| -> PyResult<Vec<f64>> {
        let item = dict.get_item(key)?.ok_or_else(|| {
            PyValueError::new_err(format!("`warm_start` dict missing required key '{key}'"))
        })?;
        Ok(Array1F64::extract(&item)?.as_slice()?.to_vec())
    };
    Ok(AdmmWarmStart {
        x: get_vec("x")?,
        z_box: get_vec("z_box")?,
        z_lin: get_vec("z_lin")?,
        y_box: get_vec("y_box")?,
        y_lin: get_vec("y_lin")?,
    })
}

/// Solve a composite convex quadratic program with low-rank-plus-diagonal curvature,
/// separable $L_1$ center regularization, coordinate box bounds, and linear band constraints
/// via over-relaxed Woodbury-ADMM.
///
/// Minimizes $\frac{1}{2} x^\top (\operatorname{diag}(d_Q) + \gamma B^\top B) x + c^\top x
/// + \sum_i \lambda_i |x_i - x_{0,i}|$ subject to $l_b \le x \le u_b$ and $l_A \le A x \le u_A$.
///
/// Note on sign convention: `c` is the linear **cost** $+c^\top x$ (matching `solve_qp` and
/// `solve_lp`); to maximize $\mu^\top x - \frac{1}{2} x^\top Q x$, pass `c = -mu`.
/// `l1_weight` accepts either a scalar float or a 1D float64 array of coordinate-wise weights.
#[pyfunction]
#[pyo3(signature = (
    diag_q,
    c,
    low_rank_b = None,
    gamma = 1.0,
    l1_weight = None,
    l1_center = None,
    lb = None,
    ub = None,
    a_mat = None,
    a_lo = None,
    a_hi = None,
    rho = None,
    alpha_relax = 1.6,
    tol = 1e-7,
    max_iter = 1200,
    adaptive_rho = true,
    warm_start = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches canonical composite Woodbury-ADMM QP problem surface"
)]
fn solve_woodbury_admm_qp<'py>(
    py: Python<'py>,
    diag_q: &Bound<'py, PyAny>,
    c: &Bound<'py, PyAny>,
    low_rank_b: Option<&Bound<'py, PyAny>>,
    gamma: f64,
    l1_weight: Option<&Bound<'py, PyAny>>,
    l1_center: Option<&Bound<'py, PyAny>>,
    lb: Option<&Bound<'py, PyAny>>,
    ub: Option<&Bound<'py, PyAny>>,
    a_mat: Option<&Bound<'py, PyAny>>,
    a_lo: Option<&Bound<'py, PyAny>>,
    a_hi: Option<&Bound<'py, PyAny>>,
    rho: Option<f64>,
    alpha_relax: f64,
    tol: f64,
    max_iter: usize,
    adaptive_rho: bool,
    warm_start: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyWoodburyAdmmQpResult> {
    let dq_holder = Array1F64::extract(diag_q)?;
    let c_holder = Array1F64::extract(c)?;
    let dq_slice = dq_holder.as_slice()?;
    let c_slice = c_holder.as_slice()?;
    let n = dq_slice.len();

    let b_holder = match low_rank_b {
        Some(b) => Some(Array2F64::extract(b)?),
        None => None,
    };
    let b_ref = match &b_holder {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };

    let (l1_scalar, l1_factors) = match l1_weight {
        None => (0.0_f64, None),
        Some(obj) => {
            reject_numpy_masked(obj, "l1_weight")?;
            if obj.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "`l1_weight` must be None, a scalar float, or a 1D float64 array (not bool)",
                ));
            }
            if let Ok(arr) = Array1F64::extract(obj) {
                (1.0_f64, Some(arr.as_slice()?.to_vec()))
            } else if let Ok(scalar) = obj.extract::<f64>() {
                (scalar, None)
            } else {
                return Err(PyTypeError::new_err(
                    "`l1_weight` must be None, a scalar float, or a 1D float64 array",
                ));
            }
        }
    };

    let x0_holder = match l1_center {
        Some(x0) => Some(Array1F64::extract(x0)?),
        None => None,
    };
    let x0_slice = match &x0_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let lb_holder = match lb {
        Some(obj) => extract_box_bound_array(obj, n)?,
        None => Array1F64::Owned(vec![f64::NEG_INFINITY; n]),
    };
    let ub_holder = match ub {
        Some(obj) => extract_box_bound_array(obj, n)?,
        None => Array1F64::Owned(vec![f64::INFINITY; n]),
    };
    let lb_slice = lb_holder.as_slice()?;
    let ub_slice = ub_holder.as_slice()?;

    let a_holder = match a_mat {
        Some(a) => Some(Array2F64::extract(a)?),
        None => None,
    };
    let a_ref = match &a_holder {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    if a_ref.is_none() && (a_lo.is_some() || a_hi.is_some()) {
        return Err(so_err_to_py(SoError::InvalidInput(
            "solve_woodbury_admm_qp: `a_lo`/`a_hi` provided while `a_mat` is None".to_owned(),
        )));
    }
    let m = a_ref.map_or(0, |a| a.nrows());
    let a_lo_holder = match a_lo {
        Some(obj) => Some(extract_box_bound_array(obj, m)?),
        None => None,
    };
    let a_hi_holder = match a_hi {
        Some(obj) => Some(extract_box_bound_array(obj, m)?),
        None => None,
    };
    let a_lo_slice = match &a_lo_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let a_hi_slice = match &a_hi_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let mut ws = match warm_start {
        Some(obj) => extract_admm_warm_start(obj)?,
        None => AdmmWarmStart::default(),
    };

    let cfg = AdmmQpConfig {
        rho,
        alpha_relax,
        tol,
        max_iter,
        adaptive_rho,
        l1_penalty_factors: l1_factors,
    };

    let res = py
        .detach(|| {
            so_optim::solve_woodbury_admm_qp(
                dq_slice,
                b_ref,
                gamma,
                c_slice,
                l1_scalar,
                x0_slice,
                lb_slice,
                ub_slice,
                a_ref,
                a_lo_slice,
                a_hi_slice,
                &cfg,
                Some(&mut ws),
            )
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("x", vec_f64_to_pyarray1(py, res.x))?;
    out.set_item("objective", res.objective)?;
    out.set_item("primal_residual", res.primal_residual)?;
    out.set_item("dual_residual", res.dual_residual)?;
    out.set_item("max_constraint_violation", res.max_constraint_violation)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    out.set_item("status", optim_status_str(res.status))?;
    if ws.x.is_empty() {
        out.set_item("warm_start", py.None())?;
    } else {
        let ws_dict = PyDict::new(py);
        ws_dict.set_item("x", vec_f64_to_pyarray1(py, ws.x))?;
        ws_dict.set_item("z_box", vec_f64_to_pyarray1(py, ws.z_box))?;
        ws_dict.set_item("z_lin", vec_f64_to_pyarray1(py, ws.z_lin))?;
        ws_dict.set_item("y_box", vec_f64_to_pyarray1(py, ws.y_box))?;
        ws_dict.set_item("y_lin", vec_f64_to_pyarray1(py, ws.y_lin))?;
        out.set_item("warm_start", ws_dict)?;
    }
    Ok(PyWoodburyAdmmQpResult::from_dict(out))
}

/// Solve the strictly convex quadratic-plus-log-barrier optimization problem
/// $\min_{y > 0} \frac{1}{2} y^\top Q y - \sum_i b_i \ln y_i$ via dyadic-equilibrated
/// Spinu damped Newton with Roncalli cancellation-free CCD fallback.
#[pyfunction]
#[pyo3(signature = (q, b, tol = 1e-10, max_newton_iter = 100, max_ccd_iter = 5000))]
fn solve_log_barrier_qp<'py>(
    py: Python<'py>,
    q: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    tol: f64,
    max_newton_iter: usize,
    max_ccd_iter: usize,
) -> PyResult<PyLogBarrierQpResult> {
    let q_holder = Array2F64::extract(q)?;
    let b_holder = Array1F64::extract(b)?;
    let q_ref = q_holder.as_mat_ref()?;
    let b_slice = b_holder.as_slice()?;
    let cfg = LogBarrierQpConfig {
        tol,
        max_newton_iter,
        max_ccd_iter,
    };

    let res = py
        .detach(|| so_optim::solve_log_barrier_qp(q_ref, b_slice, &cfg))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("y", vec_f64_to_pyarray1(py, res.y))?;
    out.set_item("weights", vec_f64_to_pyarray1(py, res.weights))?;
    out.set_item("contributions", vec_f64_to_pyarray1(py, res.contributions))?;
    out.set_item("objective", res.objective)?;
    out.set_item("max_kkt_error", res.max_kkt_error)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    out.set_item("used_ccd_fallback", res.used_ccd_fallback)?;
    out.set_item("status", optim_status_str(res.status))?;
    Ok(PyLogBarrierQpResult::from_dict(out))
}

/// Register the `optim` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "optim")?;
    sub.add_class::<PyOptimResult>()?;
    sub.add_class::<PyLpResult>()?;
    sub.add_class::<PyQuantileLpResult>()?;
    sub.add_class::<PyQpResult>()?;
    sub.add_class::<PyElasticNetCdResult>()?;
    sub.add_class::<PyElasticNetPathResult>()?;
    sub.add_class::<PyWoodburyAdmmQpResult>()?;
    sub.add_class::<PyLogBarrierQpResult>()?;
    sub.add_function(wrap_pyfunction!(brent_root, &sub)?)?;
    sub.add_function(wrap_pyfunction!(brent_min, &sub)?)?;
    sub.add_function(wrap_pyfunction!(golden_section_min, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nelder_mead, &sub)?)?;
    sub.add_function(wrap_pyfunction!(powell, &sub)?)?;
    sub.add_function(wrap_pyfunction!(minimize_bfgs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(minimize_lbfgs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(minimize_lbfgs_b, &sub)?)?;
    sub.add_function(wrap_pyfunction!(minimize_trust_region_ncg, &sub)?)?;
    sub.add_function(wrap_pyfunction!(minimize_levenberg_marquardt, &sub)?)?;
    sub.add_function(wrap_pyfunction!(project_simplex, &sub)?)?;
    sub.add_function(wrap_pyfunction!(project_box_simplex, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_lambda_max, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_elastic_net_cd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_elastic_net_gram_cd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_elastic_net_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_elastic_net_gram_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(
        solve_non_negative_gram_ridge_active_set,
        &sub
    )?)?;
    sub.add_function(wrap_pyfunction!(minimize_fista, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_lp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_quantile_lp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_qp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_woodbury_admm_qp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_log_barrier_qp, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.optim", &sub)?;
    Ok(())
}
