//! Python bindings (`statoxide.bayes`) for `so-bayes`.
//!
//! Exposes a zero-math, zero-copy PyO3 PPL surface (`Var`, `ModelBuilder`,
//! `CompiledModel`, `InferenceData`), GIL-released MCMC / ADVI / Pathfinder /
//! Laplace / SMC inference, high-level Bayesian presets, and standalone
//! `ArviZ`-grade diagnostics operating directly on NumPy draw arrays.

use std::sync::{Arc, Mutex, MutexGuard};

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use so_bayes::{
    AdviConfig, AdviMode, AdviResult, BayesFactorResult, BayesLinearConfig, BayesLogisticConfig,
    BayesRegressionResult, CompiledBayesModel, HierarchicalNormalConfig, HmcConfig, InferenceData,
    LaplaceConfig, LaplaceResult, LogDensity, MassMatrixKind, MclmcConfig, MetropolisConfig,
    ModelBuilder, ModelComparisonResult, NutsConfig, Param, ParamSummary, PathfinderConfig,
    PathfinderResult, PredictiveSamples, PsisLooResult, SavageDickeyResult, SigmaPrior,
    SliceConfig, SmcConfig, SmcKernel, SmcResult, WaicResult, WalnutsConfig, WeightMethod,
};
use so_core::SoRng;

use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_design_2d, extract_i64_vec, reject_numpy_masked,
    vec_f64_to_pyarray1, vec_usize_to_pyarray1, vec_vec_f64_to_pyarray2,
};
use crate::result_common::{
    extract_f64_no_bool_py, extract_opt_f64_no_bool_py, extract_opt_usize_no_bool_py,
    extract_u64_no_bool_py, extract_usize_no_bool_py, is_py_or_np_bool,
};
use crate::so_err_to_py;

// ============================================================================
// Parsing, locking, and NumPy array marshaling helpers
// ============================================================================

fn lock_builder(b: &Arc<Mutex<ModelBuilder>>) -> PyResult<MutexGuard<'_, ModelBuilder>> {
    b.lock()
        .map_err(|_| PyRuntimeError::new_err("ModelBuilder lock poisoned"))
}

const DEFAULT_LOW_RANK_MAX_RANK: usize = 20;

fn parse_mass_matrix(name: &str, max_rank: Option<usize>) -> PyResult<MassMatrixKind> {
    let lower = name.to_ascii_lowercase();
    match lower.as_str() {
        "low_rank" | "low-rank" | "lowrank" | "fisher_low_rank" | "fisher-low-rank" => {
            let rank = max_rank.unwrap_or(DEFAULT_LOW_RANK_MAX_RANK);
            if rank == 0 {
                return Err(PyValueError::new_err(
                    "max_rank must be >= 1 when mass_matrix='low_rank'",
                ));
            }
            Ok(MassMatrixKind::LowRank { max_rank: rank })
        }
        "unit" | "identity" | "diagonal" | "diag" | "dense" | "full" | "fisher_diag"
        | "fisher-diag" | "fisher" | "fisher_diagonal" => {
            if max_rank.is_some() {
                return Err(PyValueError::new_err(format!(
                    "max_rank is only valid when mass_matrix='low_rank' (got mass_matrix='{name}')"
                )));
            }
            match lower.as_str() {
                "unit" | "identity" => Ok(MassMatrixKind::Unit),
                "diagonal" | "diag" => Ok(MassMatrixKind::Diagonal),
                "dense" | "full" => Ok(MassMatrixKind::Dense),
                _ => Ok(MassMatrixKind::FisherDiag),
            }
        }
        other => Err(PyValueError::new_err(format!(
            "invalid mass_matrix `{other}` (expected 'unit', 'diagonal', 'dense', 'fisher_diag', or 'low_rank')"
        ))),
    }
}

fn parse_smc_kernel(name: &str) -> PyResult<SmcKernel> {
    match name.to_ascii_lowercase().as_str() {
        "mh" | "random_walk_mh" | "random-walk-mh" | "metropolis" => Ok(SmcKernel::RandomWalkMh),
        "hmc" => Ok(SmcKernel::Hmc),
        other => Err(PyValueError::new_err(format!(
            "invalid SMC kernel `{other}` (expected 'mh' or 'hmc')"
        ))),
    }
}

fn parse_advi_mode(name: &str) -> PyResult<AdviMode> {
    match name.to_ascii_lowercase().as_str() {
        "mean_field" | "mean-field" | "meanfield" | "mf" => Ok(AdviMode::MeanField),
        "full_rank" | "full-rank" | "fullrank" | "fr" => Ok(AdviMode::FullRank),
        other => Err(PyValueError::new_err(format!(
            "invalid ADVI mode `{other}` (expected 'mean_field' or 'full_rank')"
        ))),
    }
}

fn parse_weight_method(name: &str, n_boot: usize, seed: u64) -> PyResult<WeightMethod> {
    match name.to_ascii_lowercase().as_str() {
        "stacking" => Ok(WeightMethod::Stacking),
        "pseudo_bma" | "pseudo-bma" | "pbma" => Ok(WeightMethod::PseudoBma),
        "pseudo_bma_bb" | "pseudo-bma-bb" | "pseudo_bma+" | "bb_pseudo_bma" | "pbma_bb" => {
            Ok(WeightMethod::PseudoBmaBb { n_boot, seed })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid comparison method `{other}` (expected 'stacking', 'pseudo_bma', or 'pseudo_bma_bb')"
        ))),
    }
}

fn weight_method_label(m: WeightMethod) -> &'static str {
    match m {
        WeightMethod::Stacking => "stacking",
        WeightMethod::PseudoBma => "pseudo_bma",
        WeightMethod::PseudoBmaBb { .. } => "pseudo_bma_bb",
    }
}

fn parse_sigma_prior(name: &str, scale: f64) -> PyResult<SigmaPrior> {
    match name.to_ascii_lowercase().as_str() {
        "half_normal" | "half-normal" | "halfnormal" => Ok(SigmaPrior::HalfNormal(scale)),
        "half_cauchy" | "half-cauchy" | "halfcauchy" => Ok(SigmaPrior::HalfCauchy(scale)),
        other => Err(PyValueError::new_err(format!(
            "invalid sigma_prior `{other}` (expected 'half_normal' or 'half_cauchy')"
        ))),
    }
}

fn extract_u64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        if let Ok(s) = arr.as_slice() {
            return Ok(s.to_vec());
        }
        return Ok(arr.as_array().iter().copied().collect());
    }
    let vals = extract_i64_vec(obj)?;
    vals.into_iter()
        .map(|v| {
            u64::try_from(v)
                .map_err(|_| PyValueError::new_err(format!("expected non-negative count, got {v}")))
        })
        .collect()
}

fn extract_opt_vec_f64(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    let Some(o) = obj else {
        return Ok(None);
    };
    if o.is_none() {
        return Ok(None);
    }
    reject_numpy_masked(o, "init")?;
    if is_py_or_np_bool(o) || o.extract::<PyReadonlyArray1<'_, bool>>().is_ok() {
        return Err(PyTypeError::new_err(
            "expected a 1D float64 NumPy array or numeric sequence, not bool",
        ));
    }
    if o.extract::<PyReadonlyArray1<'_, f64>>().is_err()
        && o.extract::<PyReadonlyArray1<'_, f32>>().is_err()
        && o.extract::<PyReadonlyArray1<'_, i64>>().is_err()
        && o.extract::<PyReadonlyArray1<'_, i32>>().is_err()
        && let Ok(iter) = o.try_iter()
    {
        for item in iter {
            let elem = item?;
            if is_py_or_np_bool(&elem) {
                return Err(PyTypeError::new_err(
                    "expected a numeric sequence for `init`, not bool",
                ));
            }
        }
    }
    Ok(Some(Array1F64::extract(o)?.as_slice()?.to_vec()))
}

/// Zero-copy holder for a 2D `(n_chains, n_draws)` row-major draw matrix (or 1D single-chain
/// array), borrowing C-contiguous `float64` NumPy buffers directly without heap allocation.
enum Chains2DBorrow<'py> {
    Borrowed2D {
        arr: PyReadonlyArray2<'py, f64>,
        n_chains: usize,
        n_draws: usize,
    },
    Borrowed1D {
        arr: PyReadonlyArray1<'py, f64>,
        n_draws: usize,
    },
    Owned {
        flat: Vec<f64>,
        n_chains: usize,
        n_draws: usize,
    },
}

impl<'py> Chains2DBorrow<'py> {
    fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        reject_numpy_masked(obj, "chains")?;
        if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
            let shape = arr.shape();
            let (n_chains, n_draws) = (shape[0], shape[1]);
            if arr.is_c_contiguous() && arr.as_slice().is_ok() {
                return Ok(Self::Borrowed2D {
                    arr,
                    n_chains,
                    n_draws,
                });
            }
            let view = arr.as_array();
            let mut flat = Vec::with_capacity(n_chains.saturating_mul(n_draws));
            for i in 0..n_chains {
                for j in 0..n_draws {
                    flat.push(view[(i, j)]);
                }
            }
            return Ok(Self::Owned {
                flat,
                n_chains,
                n_draws,
            });
        }
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
            let n_draws = arr.len();
            if arr.as_slice().is_ok() {
                return Ok(Self::Borrowed1D { arr, n_draws });
            }
            let flat: Vec<f64> = arr.as_array().iter().copied().collect();
            return Ok(Self::Owned {
                flat,
                n_chains: 1,
                n_draws,
            });
        }
        if let Ok(arr2) = Array2F64::extract(obj) {
            let m = arr2.as_mat_ref()?;
            let (n_chains, n_draws) = (m.nrows(), m.ncols());
            let mut flat = Vec::with_capacity(n_chains.saturating_mul(n_draws));
            for i in 0..n_chains {
                for j in 0..n_draws {
                    flat.push(m[(i, j)]);
                }
            }
            return Ok(Self::Owned {
                flat,
                n_chains,
                n_draws,
            });
        }
        if let Ok(arr1) = Array1F64::extract(obj) {
            let slice = arr1.as_slice()?;
            return Ok(Self::Owned {
                flat: slice.to_vec(),
                n_chains: 1,
                n_draws: slice.len(),
            });
        }
        Err(PyTypeError::new_err(
            "expected a 2D float64 NumPy array (n_chains, n_draws) or 1D draw array",
        ))
    }

    fn as_row_major(&self) -> PyResult<(&[f64], usize, usize)> {
        match self {
            Self::Borrowed2D {
                arr,
                n_chains,
                n_draws,
            } => {
                let s = arr.as_slice().map_err(|e| {
                    PyValueError::new_err(format!("non-contiguous 2D chain array: {e}"))
                })?;
                Ok((s, *n_chains, *n_draws))
            }
            Self::Borrowed1D { arr, n_draws } => {
                let s = arr.as_slice().map_err(|e| {
                    PyValueError::new_err(format!("non-contiguous 1D draw array: {e}"))
                })?;
                Ok((s, 1, *n_draws))
            }
            Self::Owned {
                flat,
                n_chains,
                n_draws,
            } => Ok((flat.as_slice(), *n_chains, *n_draws)),
        }
    }
}

fn try_extract_3d_numpy(obj: &Bound<'_, PyAny>) -> Option<Vec<Vec<Vec<f64>>>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let view = arr.as_array();
        let shape = arr.shape();
        let (c, d, k) = (shape[0], shape[1], shape[2]);
        let mut out = Vec::with_capacity(c);
        for ci in 0..c {
            let mut chain = Vec::with_capacity(d);
            for di in 0..d {
                let mut row = Vec::with_capacity(k);
                for ki in 0..k {
                    row.push(view[(ci, di, ki)]);
                }
                chain.push(row);
            }
            out.push(chain);
        }
        return Some(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f32>>() {
        let view = arr.as_array();
        let shape = arr.shape();
        let (c, d, k) = (shape[0], shape[1], shape[2]);
        let mut out = Vec::with_capacity(c);
        for ci in 0..c {
            let mut chain = Vec::with_capacity(d);
            for di in 0..d {
                let mut row = Vec::with_capacity(k);
                for ki in 0..k {
                    row.push(f64::from(view[(ci, di, ki)]));
                }
                chain.push(row);
            }
            out.push(chain);
        }
        return Some(out);
    }
    None
}

fn extract_3d_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Vec<f64>>>> {
    if let Some(out) = try_extract_3d_numpy(obj) {
        return Ok(out);
    }
    if let Ok(nested) = obj.extract::<Vec<Vec<Vec<f64>>>>() {
        return Ok(nested);
    }
    if let Ok(arr2) = Array2F64::extract(obj) {
        let m = arr2.as_mat_ref()?;
        let mut chain = Vec::with_capacity(m.nrows());
        for i in 0..m.nrows() {
            let mut row = Vec::with_capacity(m.ncols());
            for j in 0..m.ncols() {
                row.push(m[(i, j)]);
            }
            chain.push(row);
        }
        return Ok(vec![chain]);
    }
    Err(PyTypeError::new_err(
        "expected a 3D float64 NumPy array (n_chains, n_draws, n_obs) or 2D array (n_draws, n_obs)",
    ))
}

enum UnconstrainedDrawsInput {
    Rank1(Vec<Vec<Vec<f64>>>),
    Rank2(Vec<Vec<Vec<f64>>>),
    Rank3(Vec<Vec<Vec<f64>>>),
}

fn extract_unconstrained_draws(obj: &Bound<'_, PyAny>) -> PyResult<UnconstrainedDrawsInput> {
    if let Some(out) = try_extract_3d_numpy(obj) {
        return Ok(UnconstrainedDrawsInput::Rank3(out));
    }
    if let Ok(arr2) = Array2F64::extract(obj) {
        let m = arr2.as_mat_ref()?;
        let mut chain = Vec::with_capacity(m.nrows());
        for i in 0..m.nrows() {
            let mut row = Vec::with_capacity(m.ncols());
            for j in 0..m.ncols() {
                row.push(m[(i, j)]);
            }
            chain.push(row);
        }
        return Ok(UnconstrainedDrawsInput::Rank2(vec![chain]));
    }
    if let Ok(arr1) = Array1F64::extract(obj) {
        return Ok(UnconstrainedDrawsInput::Rank1(vec![vec![
            arr1.as_slice()?.to_vec(),
        ]]));
    }
    if let Ok(nested) = obj.extract::<Vec<Vec<Vec<f64>>>>() {
        return Ok(UnconstrainedDrawsInput::Rank3(nested));
    }
    Err(PyTypeError::new_err(
        "expected a 1D (D,), 2D (n_draws, D), or 3D (n_chains, n_draws, D) float64 array or InferenceData",
    ))
}

fn vec3_f64_to_pyarray3<'py>(
    py: Python<'py>,
    data: &[Vec<Vec<f64>>],
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let d0 = data.len();
    let d1 = data.first().map_or(0, Vec::len);
    let d2 = data.first().and_then(|c| c.first()).map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(d0 * d1 * d2);
    for chain in data {
        if chain.len() != d1 {
            return Err(PyValueError::new_err("ragged 3D output along axis 1"));
        }
        for row in chain {
            if row.len() != d2 {
                return Err(PyValueError::new_err("ragged 3D output along axis 2"));
            }
            flat.extend_from_slice(row);
        }
    }
    PyArray1::from_vec(py, flat).reshape([d0, d1, d2])
}

fn vec_vec_bool_to_pyarray2<'py>(
    py: Python<'py>,
    rows: &[Vec<bool>],
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(nrows * ncols);
    for r in rows {
        if r.len() != ncols {
            return Err(PyValueError::new_err("ragged 2D boolean output"));
        }
        flat.extend_from_slice(r);
    }
    PyArray1::from_vec(py, flat).reshape([nrows, ncols])
}

fn vec_vec_usize_to_pyarray2<'py>(
    py: Python<'py>,
    rows: &[Vec<usize>],
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(nrows * ncols);
    for r in rows {
        if r.len() != ncols {
            return Err(PyValueError::new_err("ragged 2D integer output"));
        }
        for &v in r {
            flat.push(
                i64::try_from(v)
                    .map_err(|_| PyValueError::new_err(format!("integer {v} exceeds i64::MAX")))?,
            );
        }
    }
    PyArray1::from_vec(py, flat).reshape([nrows, ncols])
}

fn extract_param(builder: &Arc<Mutex<ModelBuilder>>, obj: &Bound<'_, PyAny>) -> PyResult<Param> {
    if let Ok(var) = obj.cast::<PyVar>() {
        let pv = var.get();
        if !Arc::ptr_eq(builder, &pv.builder) {
            return Err(PyValueError::new_err(
                "Var belongs to a different ModelBuilder instance",
            ));
        }
        return Ok(pv.param);
    }
    if let Ok(val) = obj.extract::<f64>() {
        return Ok(Param::Const(val));
    }
    Err(PyTypeError::new_err(
        "expected a bayes.Var or finite float hyperparameter",
    ))
}

fn extract_param_seq(
    builder: &Arc<Mutex<ModelBuilder>>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<Param>> {
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("expected a sequence of bayes.Var or float values"))?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        out.push(extract_param(builder, &elem)?);
    }
    Ok(out)
}

fn is_scalar_param_candidate(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyVar>() || obj.extract::<f64>().is_ok()
}

fn extract_param_seq_or_broadcast(
    builder: &Arc<Mutex<ModelBuilder>>,
    obj: &Bound<'_, PyAny>,
    target_len: usize,
) -> PyResult<Vec<Param>> {
    if is_scalar_param_candidate(obj) {
        let single = extract_param(builder, obj)?;
        return Ok(vec![single; target_len]);
    }
    extract_param_seq(builder, obj)
}

macro_rules! resolve_single_var {
    ($mb:expr, $param:expr) => {{
        match $param {
            Param::Var(v) => v,
            Param::Const(c) => {
                if !c.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "expected finite constant in graph expression, got {c}"
                    )));
                }
                $mb.constant(c)
            }
        }
    }};
}

macro_rules! resolve_var_vec {
    ($mb:expr, $params:expr) => {{
        let mut vars = Vec::with_capacity($params.len());
        for p in $params {
            vars.push(resolve_single_var!($mb, p));
        }
        vars
    }};
}

// ============================================================================
// Result struct -> Python dict helpers
// ============================================================================

fn param_summary_to_dict<'py>(py: Python<'py>, p: ParamSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", p.name)?;
    d.set_item("mean", p.mean)?;
    d.set_item("sd", p.sd)?;
    d.set_item("hdi_low", p.hdi_low)?;
    d.set_item("hdi_high", p.hdi_high)?;
    d.set_item("eti_low", p.eti_low)?;
    d.set_item("eti_high", p.eti_high)?;
    d.set_item("mcse_mean", p.mcse_mean)?;
    d.set_item("mcse_sd", p.mcse_sd)?;
    d.set_item("ess_bulk", p.ess_bulk)?;
    d.set_item("ess_tail", p.ess_tail)?;
    d.set_item("r_hat", p.r_hat)?;
    Ok(d)
}

fn summary_rows_to_pylist<'py>(
    py: Python<'py>,
    rows: Vec<ParamSummary>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for row in rows {
        list.append(param_summary_to_dict(py, row)?)?;
    }
    Ok(list)
}

fn psis_loo_to_dict<'py>(py: Python<'py>, r: PsisLooResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("elpd_loo", r.elpd_loo)?;
    out.set_item("looic", r.looic)?;
    out.set_item("p_loo", r.p_loo)?;
    out.set_item("se", r.se)?;
    out.set_item("elpd_i", vec_f64_to_pyarray1(py, r.elpd_i))?;
    out.set_item("p_loo_i", vec_f64_to_pyarray1(py, r.p_loo_i))?;
    out.set_item("pareto_k", vec_f64_to_pyarray1(py, r.pareto_k))?;
    out.set_item("n_good", r.n_good)?;
    out.set_item("n_ok", r.n_ok)?;
    out.set_item("n_bad", r.n_bad)?;
    out.set_item("n_very_bad", r.n_very_bad)?;
    Ok(out)
}

fn waic_to_dict<'py>(py: Python<'py>, r: WaicResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("elpd_waic", r.elpd_waic)?;
    out.set_item("waic", r.waic)?;
    out.set_item("p_waic", r.p_waic)?;
    out.set_item("se", r.se)?;
    out.set_item("elpd_i", vec_f64_to_pyarray1(py, r.elpd_i))?;
    out.set_item("p_waic_i", vec_f64_to_pyarray1(py, r.p_waic_i))?;
    Ok(out)
}

fn predictive_to_dict<'py>(py: Python<'py>, p: PredictiveSamples) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("param_names", p.param_names)?;
    out.set_item("param_draws", vec_vec_f64_to_pyarray2(py, &p.param_draws)?)?;
    out.set_item("obs_names", p.obs_names)?;
    out.set_item("obs_draws", vec_vec_f64_to_pyarray2(py, &p.obs_draws)?)?;
    Ok(out)
}

fn preset_result_to_dict<'py>(
    py: Python<'py>,
    res: BayesRegressionResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let n_div = res.summary.n_divergences;
    let bfmi = res.summary.bfmi;
    let rows = summary_rows_to_pylist(py, res.summary.params)?;
    let idata_obj = Py::new(
        py,
        PyInferenceData {
            idata: res.inference_data,
        },
    )?;
    out.set_item("idata", idata_obj)?;
    out.set_item("summary", rows)?;
    out.set_item("psis_loo", psis_loo_to_dict(py, res.loo)?)?;
    out.set_item("waic", waic_to_dict(py, res.waic)?)?;
    out.set_item("n_divergences", n_div)?;
    out.set_item("bfmi", vec_f64_to_pyarray1(py, bfmi))?;
    Ok(out)
}

// ============================================================================
// #[pyclass] Var
// ============================================================================

/// Lightweight handle to a differentiable graph node in a [`ModelBuilder`].
#[pyclass(name = "Var", module = "statoxide.bayes", frozen, from_py_object)]
#[derive(Clone)]
struct PyVar {
    builder: Arc<Mutex<ModelBuilder>>,
    param: Param,
}

impl PyVar {
    fn from_param(builder: &Arc<Mutex<ModelBuilder>>, param: Param) -> Self {
        Self {
            builder: Arc::clone(builder),
            param,
        }
    }
}

#[pymethods]
impl PyVar {
    fn __repr__(&self) -> String {
        format!("Var({:?})", self.param)
    }

    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let b = resolve_single_var!(mb, rhs_p);
        let out = mb.add(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, lhs_p);
        let b = resolve_single_var!(mb, self.param);
        let out = mb.add(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let b = resolve_single_var!(mb, rhs_p);
        let out = mb.sub(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, lhs_p);
        let b = resolve_single_var!(mb, self.param);
        let out = mb.sub(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let b = resolve_single_var!(mb, rhs_p);
        let out = mb.mul(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, lhs_p);
        let b = resolve_single_var!(mb, self.param);
        let out = mb.mul(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let b = resolve_single_var!(mb, rhs_p);
        let out = mb.div(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lhs_p = extract_param(&self.builder, other)?;
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, lhs_p);
        let b = resolve_single_var!(mb, self.param);
        let out = mb.div(a, b);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __neg__(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.neg(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    fn __abs__(&self) -> PyResult<Self> {
        self.abs()
    }

    /// Differentiable exponential `exp(self)`.
    fn exp(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.exp(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable natural logarithm `ln(self)`.
    fn ln(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.ln(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable `ln(1 + self)`.
    fn ln_1p(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.ln_1p(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable square root `sqrt(self)`.
    fn sqrt(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.sqrt(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable square `self^2`.
    fn square(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.square(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable absolute value `|self|`.
    fn abs(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.abs(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable hyperbolic tangent `tanh(self)`.
    fn tanh(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.tanh(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable logistic sigmoid `1 / (1 + exp(-self))`.
    fn expit(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.expit(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable softplus `ln(1 + exp(self))`.
    fn softplus(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.softplus(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable logit `ln(self / (1 - self))`.
    fn logit(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.logit(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }

    /// Differentiable log-gamma function `ln Gamma(self)`.
    fn lgamma(&self) -> PyResult<Self> {
        let mut mb = lock_builder(&self.builder)?;
        let a = resolve_single_var!(mb, self.param);
        let out = mb.lgamma(a);
        Ok(Self::from_param(&self.builder, Param::from(out)))
    }
}

// ============================================================================
// #[pyclass] ModelBuilder
// ============================================================================

/// Pure-Rust probabilistic programming model builder exposed to Python.
#[pyclass(name = "ModelBuilder", module = "statoxide.bayes", frozen)]
struct PyModelBuilder {
    inner: Arc<Mutex<ModelBuilder>>,
}

#[pymethods]
impl PyModelBuilder {
    /// Create a new empty probabilistic programming `ModelBuilder`.
    #[new]
    #[pyo3(signature = ())]
    fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ModelBuilder::new())),
        }
    }

    // ---- Scalar Priors ----

    /// Add an unconstrained Normal(`mu`, `sigma`) scalar prior variable.
    #[pyo3(signature = (name, mu = None, sigma = None))]
    fn normal(
        &self,
        name: &str,
        mu: Option<&Bound<'_, PyAny>>,
        sigma: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let mu_p = match mu {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sig_p = match sigma {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .normal(name, mu_p, sig_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a positive HalfNormal(`sigma`) scalar prior variable.
    #[pyo3(signature = (name, sigma = None))]
    fn half_normal(&self, name: &str, sigma: Option<&Bound<'_, PyAny>>) -> PyResult<PyVar> {
        let sig_p = match sigma {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .half_normal(name, sig_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add an unconstrained Student-t(`df`, `loc`, `scale`) scalar prior variable.
    #[pyo3(signature = (name, df, loc = None, scale = None))]
    fn student_t(
        &self,
        name: &str,
        df: &Bound<'_, PyAny>,
        loc: Option<&Bound<'_, PyAny>>,
        scale: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let df_p = extract_param(&self.inner, df)?;
        let loc_p = match loc {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sc_p = match scale {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .student_t(name, df_p, loc_p, sc_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add an unconstrained Cauchy(`loc`, `scale`) scalar prior variable.
    #[pyo3(signature = (name, loc = None, scale = None))]
    fn cauchy(
        &self,
        name: &str,
        loc: Option<&Bound<'_, PyAny>>,
        scale: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let loc_p = match loc {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sc_p = match scale {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .cauchy(name, loc_p, sc_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a positive HalfCauchy(`scale`) scalar prior variable.
    #[pyo3(signature = (name, scale = None))]
    fn half_cauchy(&self, name: &str, scale: Option<&Bound<'_, PyAny>>) -> PyResult<PyVar> {
        let sc_p = match scale {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .half_cauchy(name, sc_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a positive Exponential(`rate`) scalar prior variable.
    #[pyo3(signature = (name, rate = None))]
    fn exponential(&self, name: &str, rate: Option<&Bound<'_, PyAny>>) -> PyResult<PyVar> {
        let rt_p = match rate {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .exponential(name, rt_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a positive Gamma(`shape`, `rate`) scalar prior variable.
    #[pyo3(signature = (name, shape, rate = None))]
    fn gamma(
        &self,
        name: &str,
        shape: &Bound<'_, PyAny>,
        rate: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let sh_p = extract_param(&self.inner, shape)?;
        let rt_p = match rate {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .gamma(name, sh_p, rt_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a positive InverseGamma(`shape`, `scale`) scalar prior variable.
    #[pyo3(signature = (name, shape, scale = None))]
    fn inverse_gamma(
        &self,
        name: &str,
        shape: &Bound<'_, PyAny>,
        scale: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let sh_p = extract_param(&self.inner, shape)?;
        let sc_p = match scale {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .inverse_gamma(name, sh_p, sc_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a unit-interval Beta(`alpha`, `beta`) scalar prior variable.
    #[pyo3(signature = (name, alpha = None, beta = None))]
    fn beta(
        &self,
        name: &str,
        alpha: Option<&Bound<'_, PyAny>>,
        beta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let a_p = match alpha {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let b_p = match beta {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .beta(name, a_p, b_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a positive LogNormal(`mu`, `sigma`) scalar prior variable.
    #[pyo3(signature = (name, mu = None, sigma = None))]
    fn log_normal(
        &self,
        name: &str,
        mu: Option<&Bound<'_, PyAny>>,
        sigma: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let mu_p = match mu {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sig_p = match sigma {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .log_normal(name, mu_p, sig_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add a bounded Uniform(`low`, `high`) scalar prior variable.
    #[pyo3(signature = (name, low = 0.0, high = 1.0))]
    fn uniform(&self, name: &str, low: f64, high: f64) -> PyResult<PyVar> {
        let h = lock_builder(&self.inner)?
            .uniform(name, low, high)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    /// Add an unconstrained Laplace(`loc`, `scale`) scalar prior variable.
    #[pyo3(signature = (name, loc = None, scale = None))]
    fn laplace(
        &self,
        name: &str,
        loc: Option<&Bound<'_, PyAny>>,
        scale: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyVar> {
        let loc_p = match loc {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sc_p = match scale {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .laplace(name, loc_p, sc_p)
            .map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(h)))
    }

    // ---- Vector & Structured Priors ----

    /// Add a length-`dim` vector of i.i.d. Normal(`mu`, `sigma`) priors.
    #[pyo3(signature = (name, dim, mu = None, sigma = None))]
    fn normal_vec(
        &self,
        name: &str,
        dim: usize,
        mu: Option<&Bound<'_, PyAny>>,
        sigma: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let mu_p = match mu {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sig_p = match sigma {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .normal_vec(name, dim, mu_p, sig_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add a strictly increasing length-`dim` ordered vector with Normal(`mu`, `sigma`) prior.
    #[pyo3(signature = (name, dim, mu = None, sigma = None))]
    fn ordered_normal(
        &self,
        name: &str,
        dim: usize,
        mu: Option<&Bound<'_, PyAny>>,
        sigma: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let mu_p = match mu {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sig_p = match sigma {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .ordered_normal(name, dim, mu_p, sig_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add a length-`dim` vector of positive HalfNormal(`sigma`) priors.
    #[pyo3(signature = (name, dim, sigma = None))]
    fn half_normal_vec(
        &self,
        name: &str,
        dim: usize,
        sigma: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let sig_p = match sigma {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .half_normal_vec(name, dim, sig_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add a length-`dim` vector of i.i.d. Student-t(`df`, `loc`, `scale`) priors.
    #[pyo3(signature = (name, dim, df, loc = None, scale = None))]
    fn student_t_vec(
        &self,
        name: &str,
        dim: usize,
        df: &Bound<'_, PyAny>,
        loc: Option<&Bound<'_, PyAny>>,
        scale: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let df_p = extract_param(&self.inner, df)?;
        let loc_p = match loc {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(0.0),
        };
        let sc_p = match scale {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .student_t_vec(name, dim, df_p, loc_p, sc_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add a length-`dim` vector of positive Exponential(`rate`) priors.
    #[pyo3(signature = (name, dim, rate = None))]
    fn exponential_vec(
        &self,
        name: &str,
        dim: usize,
        rate: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let rt_p = match rate {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .exponential_vec(name, dim, rt_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add a length-`dim` vector of positive Gamma(`shape`, `rate`) priors.
    #[pyo3(signature = (name, dim, shape, rate = None))]
    fn gamma_vec(
        &self,
        name: &str,
        dim: usize,
        shape: &Bound<'_, PyAny>,
        rate: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let sh_p = extract_param(&self.inner, shape)?;
        let rt_p = match rate {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .gamma_vec(name, dim, sh_p, rt_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add a length-`dim` vector of unit-interval Beta(`alpha`, `beta`) priors.
    #[pyo3(signature = (name, dim, alpha = None, beta = None))]
    fn beta_vec(
        &self,
        name: &str,
        dim: usize,
        alpha: Option<&Bound<'_, PyAny>>,
        beta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let a_p = match alpha {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let b_p = match beta {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .beta_vec(name, dim, a_p, b_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add a probability-simplex Dirichlet(`alpha`) prior vector.
    #[pyo3(signature = (name, alpha))]
    fn dirichlet(&self, name: &str, alpha: &Bound<'_, PyAny>) -> PyResult<Vec<PyVar>> {
        if let Ok(ah) = Array1F64::extract(alpha) {
            let h = lock_builder(&self.inner)?
                .dirichlet(name, ah.as_slice()?)
                .map_err(so_err_to_py)?;
            return Ok(h
                .vars()
                .iter()
                .copied()
                .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
                .collect());
        }
        let params = extract_param_seq(&self.inner, alpha)?;
        let mut mb = lock_builder(&self.inner)?;
        let alpha_vars = resolve_var_vec!(mb, params);
        let h = mb.dirichlet_vars(name, &alpha_vars).map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    /// Add an LKJ(`eta`) prior over a `dim x dim` lower-triangular correlation Cholesky factor.
    #[pyo3(signature = (name, dim, eta = None))]
    fn lkj_cholesky(
        &self,
        name: &str,
        dim: usize,
        eta: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyVar>> {
        let eta_p = match eta {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let h = lock_builder(&self.inner)?
            .lkj_cholesky(name, dim, eta_p)
            .map_err(so_err_to_py)?;
        Ok(h.vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.inner, Param::from(v)))
            .collect())
    }

    // ---- Algebra & Deterministics ----

    /// Insert a finite scalar constant node into the model graph.
    #[pyo3(signature = (val,))]
    fn constant(&self, val: f64) -> PyResult<PyVar> {
        if !val.is_finite() {
            return Err(PyValueError::new_err(format!(
                "constant value must be finite, got {val}"
            )));
        }
        let v = lock_builder(&self.inner)?.constant(val);
        Ok(PyVar::from_param(&self.inner, Param::from(v)))
    }

    /// Compute the differentiable inner product of two equal-length variable sequences.
    #[pyo3(signature = (a, b))]
    fn dot(&self, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        let pa = extract_param_seq(&self.inner, a)?;
        let pb = extract_param_seq(&self.inner, b)?;
        let mut mb = lock_builder(&self.inner)?;
        let va = resolve_var_vec!(mb, pa);
        let vb = resolve_var_vec!(mb, pb);
        let out = mb.dot(&va, &vb).map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(out)))
    }

    /// Compute the differentiable weighted linear combination `sum_i weights[i] * vars[i]`.
    #[pyo3(signature = (weights, vars))]
    fn linear_combination(
        &self,
        weights: &Bound<'_, PyAny>,
        vars: &Bound<'_, PyAny>,
    ) -> PyResult<PyVar> {
        let wh = Array1F64::extract(weights)?;
        let ws = wh.as_slice()?;
        let pv = extract_param_seq(&self.inner, vars)?;
        let mut mb = lock_builder(&self.inner)?;
        let vv = resolve_var_vec!(mb, pv);
        let out = mb.linear_combination(ws, &vv).map_err(so_err_to_py)?;
        Ok(PyVar::from_param(&self.inner, Param::from(out)))
    }

    /// Sum a sequence of graph variables or constants.
    #[pyo3(signature = (vars,))]
    fn sum(&self, vars: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        let pv = extract_param_seq(&self.inner, vars)?;
        let mut mb = lock_builder(&self.inner)?;
        let vv = resolve_var_vec!(mb, pv);
        let out = mb.sum(&vv);
        Ok(PyVar::from_param(&self.inner, Param::from(out)))
    }

    /// Compute the numerically stable differentiable `ln(sum(exp(vars)))`.
    #[pyo3(signature = (vars,))]
    fn logsumexp(&self, vars: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        let pv = extract_param_seq(&self.inner, vars)?;
        let mut mb = lock_builder(&self.inner)?;
        let vv = resolve_var_vec!(mb, pv);
        let out = mb.logsumexp(&vv);
        Ok(PyVar::from_param(&self.inner, Param::from(out)))
    }

    /// Record a named deterministic node to be evaluated and stored in posterior draws.
    #[pyo3(signature = (name, var))]
    fn deterministic(&self, name: &str, var: &Bound<'_, PyAny>) -> PyResult<PyVar> {
        let p = extract_param(&self.inner, var)?;
        let mut mb = lock_builder(&self.inner)?;
        let v = resolve_single_var!(mb, p);
        let out = mb.deterministic(name, v);
        Ok(PyVar::from_param(&self.inner, Param::from(out)))
    }

    // ---- Observations & Potentials ----

    /// Attach a Normal(`mu`, `sigma`) observation likelihood for data `y`.
    #[pyo3(signature = (name, mu, sigma, y))]
    fn observe_normal(
        &self,
        name: &str,
        mu: &Bound<'_, PyAny>,
        sigma: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        if is_scalar_param_candidate(mu) {
            let mu_p = extract_param(&self.inner, mu)?;
            if is_scalar_param_candidate(sigma) {
                let sig_p = extract_param(&self.inner, sigma)?;
                return lock_builder(&self.inner)?
                    .observe_normal(name, mu_p, sig_p, ys)
                    .map_err(so_err_to_py);
            }
            let sig_seq = extract_param_seq(&self.inner, sigma)?;
            let mu_seq = vec![mu_p; ys.len()];
            let mut mb = lock_builder(&self.inner)?;
            let mu_vars = resolve_var_vec!(mb, mu_seq);
            let sig_vars = resolve_var_vec!(mb, sig_seq);
            return mb
                .observe_normal_vec_sd(name, &mu_vars, &sig_vars, ys)
                .map_err(so_err_to_py);
        }
        let mu_seq = extract_param_seq(&self.inner, mu)?;
        if is_scalar_param_candidate(sigma) {
            let sig_p = extract_param(&self.inner, sigma)?;
            let mut mb = lock_builder(&self.inner)?;
            let mu_vars = resolve_var_vec!(mb, mu_seq);
            return mb
                .observe_normal_vec(name, &mu_vars, sig_p, ys)
                .map_err(so_err_to_py);
        }
        let sig_seq = extract_param_seq(&self.inner, sigma)?;
        let mut mb = lock_builder(&self.inner)?;
        let mu_vars = resolve_var_vec!(mb, mu_seq);
        let sig_vars = resolve_var_vec!(mb, sig_seq);
        mb.observe_normal_vec_sd(name, &mu_vars, &sig_vars, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a Normal(`mu`, `sigma`) observation likelihood with fixed known SDs `sigma`.
    #[pyo3(signature = (name, mu, sigma, y))]
    fn observe_normal_known_sd(
        &self,
        name: &str,
        mu: &Bound<'_, PyAny>,
        sigma: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let sh = Array1F64::extract(sigma)?;
        let ss = sh.as_slice()?;
        let mu_seq = extract_param_seq_or_broadcast(&self.inner, mu, ys.len())?;
        let mut mb = lock_builder(&self.inner)?;
        let mu_vars = resolve_var_vec!(mb, mu_seq);
        mb.observe_normal_known_sd(name, &mu_vars, ss, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a fused linear-Gaussian regression likelihood `y ~ Normal(X @ beta + intercept, sigma)`.
    #[pyo3(signature = (name, x, beta, sigma, y, intercept = None))]
    fn observe_linear_normal(
        &self,
        name: &str,
        x: &Bound<'_, PyAny>,
        beta: &Bound<'_, PyAny>,
        sigma: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        intercept: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let xh = extract_design_2d(x)?;
        let xref = xh.as_mat_ref()?;
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let beta_seq = extract_param_seq(&self.inner, beta)?;
        let sig_p = extract_param(&self.inner, sigma)?;
        let int_p = match intercept {
            Some(o) => Some(extract_param(&self.inner, o)?),
            None => None,
        };
        let mut mb = lock_builder(&self.inner)?;
        let beta_vars = resolve_var_vec!(mb, beta_seq);
        let int_var = match int_p {
            Some(p) => Some(resolve_single_var!(mb, p)),
            None => None,
        };
        mb.observe_linear_normal(name, xref, &beta_vars, int_var, sig_p, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a Bernoulli(`p`) observation likelihood for binary outcomes `y`.
    #[pyo3(signature = (name, p, y))]
    fn observe_bernoulli(
        &self,
        name: &str,
        p: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let pp = extract_param(&self.inner, p)?;
        let mut mb = lock_builder(&self.inner)?;
        let pv = resolve_single_var!(mb, pp);
        mb.observe_bernoulli(name, pv, ys).map_err(so_err_to_py)
    }

    /// Attach a Binomial(`n_trials`, `p`) observation likelihood for `k` successes.
    #[pyo3(signature = (name, n_trials, p, k))]
    fn observe_binomial(
        &self,
        name: &str,
        n_trials: u64,
        p: &Bound<'_, PyAny>,
        k: u64,
    ) -> PyResult<()> {
        let pp = extract_param(&self.inner, p)?;
        let mut mb = lock_builder(&self.inner)?;
        let pv = resolve_single_var!(mb, pp);
        mb.observe_binomial(name, n_trials, pv, k)
            .map_err(so_err_to_py)
    }

    /// Attach a Bernoulli-logit(`logit_p`) observation likelihood for binary outcomes `y`.
    #[pyo3(signature = (name, logit_p, y))]
    fn observe_bernoulli_logit(
        &self,
        name: &str,
        logit_p: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let lp_seq = extract_param_seq_or_broadcast(&self.inner, logit_p, ys.len())?;
        let mut mb = lock_builder(&self.inner)?;
        let lp_vars = resolve_var_vec!(mb, lp_seq);
        mb.observe_bernoulli_logit(name, &lp_vars, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a fused logistic regression likelihood `y ~ Bernoulli(expit(X @ beta + intercept))`.
    #[pyo3(signature = (name, x, beta, y, intercept = None))]
    fn observe_linear_bernoulli_logit(
        &self,
        name: &str,
        x: &Bound<'_, PyAny>,
        beta: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        intercept: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let xh = extract_design_2d(x)?;
        let xref = xh.as_mat_ref()?;
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let beta_seq = extract_param_seq(&self.inner, beta)?;
        let int_p = match intercept {
            Some(o) => Some(extract_param(&self.inner, o)?),
            None => None,
        };
        let mut mb = lock_builder(&self.inner)?;
        let beta_vars = resolve_var_vec!(mb, beta_seq);
        let int_var = match int_p {
            Some(p) => Some(resolve_single_var!(mb, p)),
            None => None,
        };
        mb.observe_linear_bernoulli_logit(name, xref, &beta_vars, int_var, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a Poisson(`exp(log_rate)`) observation likelihood for count data `y`.
    #[pyo3(signature = (name, log_rate, y))]
    fn observe_poisson_log(
        &self,
        name: &str,
        log_rate: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let lr_seq = extract_param_seq_or_broadcast(&self.inner, log_rate, ys.len())?;
        let mut mb = lock_builder(&self.inner)?;
        let lr_vars = resolve_var_vec!(mb, lr_seq);
        mb.observe_poisson_log(name, &lr_vars, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a fused log-linear Poisson likelihood `y ~ Poisson(exp(X @ beta + intercept))`.
    #[pyo3(signature = (name, x, beta, y, intercept = None))]
    fn observe_linear_poisson_log(
        &self,
        name: &str,
        x: &Bound<'_, PyAny>,
        beta: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        intercept: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let xh = extract_design_2d(x)?;
        let xref = xh.as_mat_ref()?;
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let beta_seq = extract_param_seq(&self.inner, beta)?;
        let int_p = match intercept {
            Some(o) => Some(extract_param(&self.inner, o)?),
            None => None,
        };
        let mut mb = lock_builder(&self.inner)?;
        let beta_vars = resolve_var_vec!(mb, beta_seq);
        let int_var = match int_p {
            Some(p) => Some(resolve_single_var!(mb, p)),
            None => None,
        };
        mb.observe_linear_poisson_log(name, xref, &beta_vars, int_var, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a Student-t(`df`, `loc`, `scale`) observation likelihood for data `y`.
    #[pyo3(signature = (name, df, loc, scale, y))]
    fn observe_student_t(
        &self,
        name: &str,
        df: &Bound<'_, PyAny>,
        loc: &Bound<'_, PyAny>,
        scale: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let df_p = extract_param(&self.inner, df)?;
        let loc_seq = extract_param_seq_or_broadcast(&self.inner, loc, ys.len())?;
        let sc_p = extract_param(&self.inner, scale)?;
        let mut mb = lock_builder(&self.inner)?;
        let loc_vars = resolve_var_vec!(mb, loc_seq);
        mb.observe_student_t(name, df_p, &loc_vars, sc_p, ys)
            .map_err(so_err_to_py)
    }

    /// Attach an Exponential(`rate`) observation likelihood for positive data `y`.
    #[pyo3(signature = (name, rate, y))]
    fn observe_exponential(
        &self,
        name: &str,
        rate: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let rt_seq = extract_param_seq_or_broadcast(&self.inner, rate, ys.len())?;
        let mut mb = lock_builder(&self.inner)?;
        let rt_vars = resolve_var_vec!(mb, rt_seq);
        mb.observe_exponential(name, &rt_vars, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a Gamma(`shape`, `rate`) observation likelihood for positive data `y`.
    #[pyo3(signature = (name, shape, rate, y))]
    fn observe_gamma(
        &self,
        name: &str,
        shape: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let sh_p = extract_param(&self.inner, shape)?;
        let rt_seq = extract_param_seq_or_broadcast(&self.inner, rate, ys.len())?;
        let mut mb = lock_builder(&self.inner)?;
        let rt_vars = resolve_var_vec!(mb, rt_seq);
        mb.observe_gamma(name, sh_p, &rt_vars, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a Beta(`alpha`, `beta`) observation likelihood for unit-interval data `y`.
    #[pyo3(signature = (name, alpha, beta, y))]
    fn observe_beta(
        &self,
        name: &str,
        alpha: &Bound<'_, PyAny>,
        beta: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let a_seq = extract_param_seq_or_broadcast(&self.inner, alpha, ys.len())?;
        let b_seq = extract_param_seq_or_broadcast(&self.inner, beta, ys.len())?;
        let mut mb = lock_builder(&self.inner)?;
        let a_vars = resolve_var_vec!(mb, a_seq);
        let b_vars = resolve_var_vec!(mb, b_seq);
        mb.observe_beta(name, &a_vars, &b_vars, ys)
            .map_err(so_err_to_py)
    }

    /// Attach a Multinomial(`probs`) observation likelihood for category `counts`.
    #[pyo3(signature = (name, probs, counts))]
    fn observe_multinomial(
        &self,
        name: &str,
        probs: &Bound<'_, PyAny>,
        counts: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let cnts = extract_u64_vec(counts)?;
        let p_seq = extract_param_seq(&self.inner, probs)?;
        let mut mb = lock_builder(&self.inner)?;
        let p_vars = resolve_var_vec!(mb, p_seq);
        mb.observe_multinomial(name, &p_vars, &cnts)
            .map_err(so_err_to_py)
    }

    /// Add an arbitrary differentiable log-density potential term `var` to the joint log-posterior.
    #[pyo3(signature = (name, var))]
    fn add_potential(&self, name: &str, var: &Bound<'_, PyAny>) -> PyResult<()> {
        let p = extract_param(&self.inner, var)?;
        let mut mb = lock_builder(&self.inner)?;
        let v = resolve_single_var!(mb, p);
        mb.add_potential(name, v);
        Ok(())
    }

    /// Compile the model graph into an immutable, thread-safe `CompiledModel`.
    fn compile(&self, py: Python<'_>) -> PyResult<PyCompiledModel> {
        let snapshot = lock_builder(&self.inner)?.clone();
        let compiled = py.detach(|| snapshot.compile()).map_err(so_err_to_py)?;
        Ok(PyCompiledModel { model: compiled })
    }
}

// ============================================================================
// #[pyclass] InferenceData
// ============================================================================

/// Posterior inference container holding constrained draws, unconstrained draws,
/// sampler statistics, and optional pointwise log-likelihoods.
#[pyclass(name = "InferenceData", module = "statoxide.bayes", frozen)]
struct PyInferenceData {
    idata: InferenceData,
}

#[pymethods]
impl PyInferenceData {
    /// Names of constrained parameters and tracked deterministic variables.
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.idata.param_names.clone()
    }

    /// Dimension of the unconstrained sampling space.
    #[getter]
    fn unconstrained_dim(&self) -> usize {
        self.idata.unconstrained_dim
    }

    /// Number of independent chains.
    #[getter]
    fn n_chains(&self) -> usize {
        self.idata.n_chains
    }

    /// Number of retained post-warmup draws per chain.
    #[getter]
    fn n_draws(&self) -> usize {
        self.idata.n_draws
    }

    /// Number of warmup (adaptation) iterations discarded per chain.
    #[getter]
    fn n_warmup(&self) -> usize {
        self.idata.n_warmup
    }

    /// Return a dict mapping each parameter name to a 2D array `(n_chains, n_draws)`.
    fn posterior<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let n_chains = self.idata.n_chains;
        let n_draws = self.idata.n_draws;
        for (p_idx, name) in self.idata.param_names.iter().enumerate() {
            let flat = self
                .idata
                .param_slice_at(p_idx)
                .map_err(so_err_to_py)?
                .to_vec();
            let arr = PyArray1::from_vec(py, flat).reshape([n_chains, n_draws])?;
            out.set_item(name, arr)?;
        }
        Ok(out)
    }

    /// Return all constrained posterior draws as a 3D array `(n_chains, n_draws, n_params)`.
    fn posterior_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        vec3_f64_to_pyarray3(py, &self.idata.draws)
    }

    /// Extract parameter `name` as a composable 2D `(n_chains, n_draws)` `PosteriorEstimate`
    /// bound to this sampling run's nominal `PosteriorDrawPlan`.
    #[pyo3(signature = (name))]
    fn posterior_estimate(
        &self,
        py: Python<'_>,
        name: &str,
    ) -> PyResult<crate::infer::PyPosteriorEstimate> {
        let pe = py
            .detach(|| self.idata.posterior_estimate(name))
            .map_err(so_err_to_py)?;
        Ok(crate::infer::PyPosteriorEstimate { inner: pe })
    }

    /// Return all unconstrained posterior draws as a 3D array `(n_chains, n_draws, unconstrained_dim)`.
    fn unconstrained_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        vec3_f64_to_pyarray3(py, &self.idata.unconstrained_draws)
    }

    /// Return pointwise log-likelihoods as a 3D array `(n_chains, n_draws, n_obs)` if present.
    fn log_likelihood<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
        match &self.idata.log_likelihood {
            Some(ll) => Ok(Some(vec3_f64_to_pyarray3(py, ll)?)),
            None => Ok(None),
        }
    }

    /// Return sampler diagnostics (`lp`, `energy`, `diverging`, `tree_depth`, `step_size`,
    /// `accept_stat`, `n_leapfrog`, `n_divergences`).
    fn sample_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ss = &self.idata.sample_stats;
        let out = PyDict::new(py);
        out.set_item("lp", vec_vec_f64_to_pyarray2(py, &ss.lp)?)?;
        out.set_item("energy", vec_vec_f64_to_pyarray2(py, &ss.energy)?)?;
        out.set_item("diverging", vec_vec_bool_to_pyarray2(py, &ss.diverging)?)?;
        out.set_item("tree_depth", vec_vec_usize_to_pyarray2(py, &ss.tree_depth)?)?;
        out.set_item("step_size", vec_vec_f64_to_pyarray2(py, &ss.step_size)?)?;
        out.set_item("accept_stat", vec_vec_f64_to_pyarray2(py, &ss.accept_stat)?)?;
        out.set_item("n_leapfrog", vec_vec_usize_to_pyarray2(py, &ss.n_leapfrog)?)?;
        out.set_item("n_divergences", self.idata.total_divergences())?;
        Ok(out)
    }

    /// Return explicit unadjusted MCLMC diagnostics (`unadjusted`, `eevpd`,
    /// `l_adapted`, `step_size`) when produced by `sample_mclmc`, or `None` otherwise.
    fn mclmc_diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(diag) = self.idata.mclmc_diagnostics() else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("unadjusted", diag.unadjusted)?;
        out.set_item("eevpd", vec_f64_to_pyarray1(py, diag.eevpd.clone()))?;
        out.set_item("l_adapted", vec_f64_to_pyarray1(py, diag.l_adapted.clone()))?;
        out.set_item("step_size", vec_f64_to_pyarray1(py, diag.step_size.clone()))?;
        Ok(Some(out))
    }

    /// Compute an ArviZ-style per-parameter posterior diagnostic summary list of dicts.
    #[pyo3(signature = (hdi_prob = 0.94))]
    fn summary<'py>(&self, py: Python<'py>, hdi_prob: f64) -> PyResult<Bound<'py, PyList>> {
        let summ = py
            .detach(|| so_bayes::summarize(&self.idata, hdi_prob))
            .map_err(so_err_to_py)?;
        summary_rows_to_pylist(py, summ.params)
    }

    /// Compute PSIS-LOO cross-validation diagnostics from attached pointwise log-likelihoods.
    fn psis_loo<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ll = self.idata.log_likelihood.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "InferenceData does not contain pointwise log_likelihood (re-run with compute_log_lik=True)",
            )
        })?;
        let res = py.detach(|| so_bayes::psis_loo(ll)).map_err(so_err_to_py)?;
        psis_loo_to_dict(py, res)
    }

    /// Compute WAIC from attached pointwise log-likelihoods.
    fn waic<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let ll = self.idata.log_likelihood.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "InferenceData does not contain pointwise log_likelihood (re-run with compute_log_lik=True)",
            )
        })?;
        let res = py.detach(|| so_bayes::waic(ll)).map_err(so_err_to_py)?;
        waic_to_dict(py, res)
    }

    /// Compute Energy Bayesian Fraction of Missing Information (BFMI) per chain.
    fn bfmi<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let energies = &self.idata.sample_stats.energy;
        let vals = py
            .detach(|| so_bayes::bfmi_per_chain(energies))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, vals))
    }
}

// ============================================================================
// #[pyclass] CompiledModel
// ============================================================================

/// Compiled, immutable, thread-safe Bayesian model ready for zero-allocation
/// MCMC, ADVI, Pathfinder, Laplace, SMC, and predictive simulation.
#[pyclass(name = "CompiledModel", module = "statoxide.bayes", frozen)]
struct PyCompiledModel {
    model: CompiledBayesModel,
}

#[pymethods]
impl PyCompiledModel {
    /// Names of constrained parameters and tracked deterministic variables.
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.model.param_names().to_vec()
    }

    /// Names of unconstrained coordinates in the sampling space.
    #[getter]
    fn unconstrained_names(&self) -> Vec<String> {
        self.model.unconstrained_names().to_vec()
    }

    /// Names of observed likelihood groups registered in the model.
    #[getter]
    fn obs_names(&self) -> Vec<String> {
        self.model.obs_names()
    }

    /// Dimension of the unconstrained sampling space.
    #[getter]
    fn unconstrained_dim(&self) -> usize {
        self.model.unconstrained_dim()
    }

    /// Total number of scalar observations attached to the model.
    #[getter]
    fn n_obs(&self) -> usize {
        self.model.n_obs()
    }

    /// Evaluate unconstrained joint log-posterior and reverse-mode gradient at `z`.
    #[pyo3(signature = (z,))]
    fn eval_logp_and_grad<'py>(
        &self,
        py: Python<'py>,
        z: &Bound<'py, PyAny>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let zh = Array1F64::extract(z)?;
        let zs = zh.as_slice()?;
        let dim = self.model.unconstrained_dim();
        let (lp, grad) = py
            .detach(|| -> so_core::SoResult<_> {
                let mut g = vec![0.0_f64; dim];
                let lp = self.model.logp_and_grad(zs, &mut g)?;
                Ok((lp, g))
            })
            .map_err(so_err_to_py)?;
        Ok((lp, vec_f64_to_pyarray1(py, grad)))
    }

    /// Evaluate unconstrained joint log-posterior at `z`.
    #[pyo3(signature = (z,))]
    fn eval_logp(&self, py: Python<'_>, z: &Bound<'_, PyAny>) -> PyResult<f64> {
        let zh = Array1F64::extract(z)?;
        let zs = zh.as_slice()?;
        py.detach(|| self.model.logp(zs)).map_err(so_err_to_py)
    }

    /// Map an unconstrained point `z` to constrained RVs and named deterministics.
    #[pyo3(signature = (z,))]
    fn constrain_draw<'py>(
        &self,
        py: Python<'py>,
        z: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let zh = Array1F64::extract(z)?;
        let zs = zh.as_slice()?;
        let out = py
            .detach(|| self.model.constrain_draw(zs))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Evaluate exact pointwise observation log-likelihoods for unconstrained draws `u`.
    ///
    /// Accepts a 1D vector `(D,)`, 2D matrix `(n_draws, D)`, 3D tensor
    /// `(n_chains, n_draws, D)`, or an [`InferenceData`] object, returning an array with
    /// matching leading shape `(n_obs,)`, `(n_draws, n_obs)`, or
    /// `(n_chains, n_draws, n_obs)`.
    #[pyo3(signature = (u,))]
    fn eval_pointwise_log_lik<'py>(
        &self,
        py: Python<'py>,
        u: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Ok(idata) = u.cast::<PyInferenceData>() {
            let draws = &idata.get().idata.unconstrained_draws;
            let ll = py
                .detach(|| self.model.eval_pointwise_log_lik(draws))
                .map_err(so_err_to_py)?;
            return Ok(vec3_f64_to_pyarray3(py, &ll)?.into_any());
        }
        match extract_unconstrained_draws(u)? {
            UnconstrainedDrawsInput::Rank1(draws) => {
                let ll = py
                    .detach(|| self.model.eval_pointwise_log_lik(&draws))
                    .map_err(so_err_to_py)?;
                let row = ll
                    .into_iter()
                    .next()
                    .and_then(|c| c.into_iter().next())
                    .unwrap_or_default();
                Ok(vec_f64_to_pyarray1(py, row).into_any())
            }
            UnconstrainedDrawsInput::Rank2(draws) => {
                let ll = py
                    .detach(|| self.model.eval_pointwise_log_lik(&draws))
                    .map_err(so_err_to_py)?;
                let rows = ll.first().map_or(&[][..], Vec::as_slice);
                Ok(vec_vec_f64_to_pyarray2(py, rows)?.into_any())
            }
            UnconstrainedDrawsInput::Rank3(draws) => {
                let ll = py
                    .detach(|| self.model.eval_pointwise_log_lik(&draws))
                    .map_err(so_err_to_py)?;
                Ok(vec3_f64_to_pyarray3(py, &ll)?.into_any())
            }
        }
    }

    /// Draw `n_draws` ancestral prior samples in unconstrained coordinates `(n_draws, D)`.
    #[pyo3(signature = (n_draws = 500, seed = 42))]
    fn sample_prior_unconstrained<'py>(
        &self,
        py: Python<'py>,
        n_draws: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if n_draws == 0 {
            return Err(PyValueError::new_err(
                "sample_prior_unconstrained requires n_draws >= 1",
            ));
        }
        let draws = py
            .detach(|| -> so_core::SoResult<Vec<Vec<f64>>> {
                let mut rng = SoRng::seed(seed);
                let mut out = Vec::with_capacity(n_draws);
                for _ in 0..n_draws {
                    out.push(self.model.sample_prior_unconstrained(&mut rng)?);
                }
                Ok(out)
            })
            .map_err(so_err_to_py)?;
        vec_vec_f64_to_pyarray2(py, &draws)
    }

    /// Sample from the posterior using dynamic multinomial NUTS.
    #[pyo3(signature = (
        n_draws = 1000,
        n_warmup = 1000,
        n_chains = 4,
        target_accept = 0.8,
        max_treedepth = 10,
        mass_matrix = "fisher_diag",
        compute_log_lik = true,
        seed = 42,
        max_delta_h = 1000.0,
        init_step_size = None,
        init = None,
        init_radius = 1.0,
        max_rank = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full NutsConfig surface for Python callers"
    )]
    fn sample_nuts(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
        mass_matrix: &str,
        compute_log_lik: bool,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_delta_h: f64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step_size: Option<f64>,
        init: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
        #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
    ) -> PyResult<PyInferenceData> {
        let cfg = NutsConfig {
            n_chains,
            n_warmup,
            n_draws,
            target_accept,
            max_treedepth,
            max_delta_h,
            mass_matrix: parse_mass_matrix(mass_matrix, max_rank)?,
            init_step_size,
            init: extract_opt_vec_f64(init)?,
            init_radius,
            compute_log_lik,
            seed,
        };
        let idata = py
            .detach(|| so_bayes::sample_nuts(&self.model, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData { idata })
    }

    /// Sample from the posterior using Within-Orbit Adaptive Leapfrog NUTS (WALNUTS).
    #[pyo3(signature = (
        n_draws = 1000,
        n_warmup = 1000,
        n_chains = 4,
        target_accept = 0.8,
        max_treedepth = 10,
        max_halving_level = 8,
        micro_energy_tol = 0.25,
        max_stop_prob = 0.85,
        mass_matrix = "fisher_diag",
        compute_log_lik = true,
        seed = 42,
        max_delta_h = 1000.0,
        init_step_size = None,
        init = None,
        init_radius = 1.0,
        max_rank = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full WalnutsConfig surface for Python callers"
    )]
    fn sample_walnuts(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] max_halving_level: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] micro_energy_tol: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_stop_prob: f64,
        mass_matrix: &str,
        compute_log_lik: bool,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_delta_h: f64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step_size: Option<f64>,
        init: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
        #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
    ) -> PyResult<PyInferenceData> {
        let cfg = WalnutsConfig {
            n_chains,
            n_warmup,
            n_draws,
            target_accept,
            max_treedepth,
            max_delta_h,
            max_halving_level,
            micro_energy_tol,
            max_stop_prob,
            mass_matrix: parse_mass_matrix(mass_matrix, max_rank)?,
            init_step_size,
            init: extract_opt_vec_f64(init)?,
            init_radius,
            compute_log_lik,
            seed,
        };
        let idata = py
            .detach(|| so_bayes::sample_walnuts(&self.model, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData { idata })
    }

    /// Sample from the posterior using unadjusted Microcanonical Langevin Monte Carlo (MCLMC).
    #[pyo3(signature = (
        n_draws = 1000,
        n_warmup = 1000,
        n_chains = 4,
        target_eevpd = 5e-4,
        max_eevpd = 0.05,
        adapt_mass_matrix = true,
        compute_log_lik = true,
        seed = 42,
        init_step_size = None,
        init_l = None,
        init = None,
        init_radius = 1.0,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full MclmcConfig surface for Python callers"
    )]
    fn sample_mclmc(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] target_eevpd: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_eevpd: f64,
        adapt_mass_matrix: bool,
        compute_log_lik: bool,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step_size: Option<f64>,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_l: Option<f64>,
        init: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
    ) -> PyResult<PyInferenceData> {
        let cfg = MclmcConfig {
            n_chains,
            n_warmup,
            n_draws,
            target_eevpd,
            max_eevpd,
            init_step_size,
            init_l,
            adapt_mass_matrix,
            init: extract_opt_vec_f64(init)?,
            init_radius,
            compute_log_lik,
            seed,
        };
        let idata = py
            .detach(|| so_bayes::sample_mclmc(&self.model, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData { idata })
    }

    /// Sample from the posterior using static Euclidean HMC.
    #[pyo3(signature = (
        n_draws = 1000,
        n_warmup = 1000,
        n_chains = 4,
        n_leapfrog = 15,
        target_accept = 0.65,
        mass_matrix = "fisher_diag",
        compute_log_lik = true,
        seed = 42,
        max_delta_h = 1000.0,
        init_step_size = None,
        init = None,
        init_radius = 1.0,
        max_rank = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full HmcConfig surface for Python callers"
    )]
    fn sample_hmc(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_leapfrog: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
        mass_matrix: &str,
        compute_log_lik: bool,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_delta_h: f64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step_size: Option<f64>,
        init: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
        #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
    ) -> PyResult<PyInferenceData> {
        let cfg = HmcConfig {
            n_chains,
            n_warmup,
            n_draws,
            n_leapfrog,
            target_accept,
            max_delta_h,
            mass_matrix: parse_mass_matrix(mass_matrix, max_rank)?,
            init_step_size,
            init: extract_opt_vec_f64(init)?,
            init_radius,
            compute_log_lik,
            seed,
        };
        let idata = py
            .detach(|| so_bayes::sample_hmc(&self.model, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData { idata })
    }

    /// Sample from the posterior using Neal (2003) coordinate-wise Slice Sampling.
    #[pyo3(signature = (
        n_draws = 500,
        n_warmup = 250,
        n_chains = 4,
        initial_width = 1.0,
        max_stepping_out = 25,
        compute_log_lik = true,
        seed = 42,
        init = None,
        init_radius = 1.0,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full SliceConfig surface for Python callers"
    )]
    fn sample_slice(
        &self,
        py: Python<'_>,
        n_draws: usize,
        n_warmup: usize,
        n_chains: usize,
        initial_width: f64,
        max_stepping_out: usize,
        compute_log_lik: bool,
        seed: u64,
        init: Option<&Bound<'_, PyAny>>,
        init_radius: f64,
    ) -> PyResult<PyInferenceData> {
        let cfg = SliceConfig {
            n_chains,
            n_warmup,
            n_draws,
            initial_width,
            max_stepping_out,
            init: extract_opt_vec_f64(init)?,
            init_radius,
            compute_log_lik,
            seed,
        };
        let idata = py
            .detach(|| so_bayes::sample_slice(&self.model, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData { idata })
    }

    /// Sample from the posterior using Adaptive Random-Walk Metropolis-Hastings.
    #[pyo3(signature = (
        n_draws = 1000,
        n_warmup = 1000,
        n_chains = 4,
        initial_scale = 0.5,
        target_accept = 0.234,
        compute_log_lik = true,
        seed = 42,
        init = None,
        init_radius = 1.0,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full MetropolisConfig surface for Python callers"
    )]
    fn sample_metropolis(
        &self,
        py: Python<'_>,
        n_draws: usize,
        n_warmup: usize,
        n_chains: usize,
        initial_scale: f64,
        target_accept: f64,
        compute_log_lik: bool,
        seed: u64,
        init: Option<&Bound<'_, PyAny>>,
        init_radius: f64,
    ) -> PyResult<PyInferenceData> {
        let cfg = MetropolisConfig {
            n_chains,
            n_warmup,
            n_draws,
            initial_scale,
            target_accept,
            init: extract_opt_vec_f64(init)?,
            init_radius,
            compute_log_lik,
            seed,
        };
        let idata = py
            .detach(|| so_bayes::sample_metropolis(&self.model, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData { idata })
    }

    /// Sample using adaptive-tempering Sequential Monte Carlo (SMC) with exact log marginal likelihood.
    #[pyo3(signature = (
        n_particles = 1000,
        n_chains = 2,
        ess_threshold = 0.5,
        kernel = "mh",
        n_steps = 5,
        seed = 42,
        hmc_leapfrog = 5,
        hmc_step_size = 0.25,
        max_stages = 200,
        compute_log_lik = true,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full SmcConfig surface for Python callers"
    )]
    fn sample_smc<'py>(
        &self,
        py: Python<'py>,
        n_particles: usize,
        n_chains: usize,
        ess_threshold: f64,
        kernel: &str,
        n_steps: usize,
        seed: u64,
        hmc_leapfrog: usize,
        hmc_step_size: f64,
        max_stages: usize,
        compute_log_lik: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = SmcConfig {
            n_chains,
            n_particles,
            ess_threshold,
            n_rejuvenation_steps: n_steps,
            kernel: parse_smc_kernel(kernel)?,
            hmc_leapfrog,
            hmc_step_size,
            max_stages,
            compute_log_lik,
            seed,
        };
        let res: SmcResult = py
            .detach(|| so_bayes::sample_smc(&self.model, &cfg))
            .map_err(so_err_to_py)?;

        let beta_list = PyList::empty(py);
        for b in res.beta_schedule {
            beta_list.append(vec_f64_to_pyarray1(py, b))?;
        }
        let ess_list = PyList::empty(py);
        for e in res.ess_history {
            ess_list.append(vec_f64_to_pyarray1(py, e))?;
        }

        let out = PyDict::new(py);
        out.set_item("idata", Py::new(py, PyInferenceData { idata: res.draws })?)?;
        out.set_item("log_marginal_likelihood", res.log_marginal_likelihood)?;
        out.set_item(
            "chain_log_marginal_likelihoods",
            vec_f64_to_pyarray1(py, res.chain_log_marginal_likelihoods),
        )?;
        out.set_item("beta_schedule", beta_list)?;
        out.set_item("ess_history", ess_list)?;
        out.set_item("n_stages", vec_usize_to_pyarray1(py, res.n_stages)?)?;
        Ok(out)
    }

    /// Fit Mean-Field or Full-Rank Automatic Differentiation Variational Inference (ADVI).
    #[pyo3(signature = (
        mode = "mean_field",
        n_iter = 2000,
        n_mc_samples = 4,
        lr = 0.05,
        n_draws = 1000,
        seed = 42,
        tol = 1e-4,
        max_grad_norm = 100.0,
        init = None,
        compute_log_lik = false,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full AdviConfig surface for Python callers"
    )]
    fn fit_advi<'py>(
        &self,
        py: Python<'py>,
        mode: &str,
        n_iter: usize,
        n_mc_samples: usize,
        lr: f64,
        n_draws: usize,
        seed: u64,
        tol: f64,
        max_grad_norm: f64,
        init: Option<&Bound<'py, PyAny>>,
        compute_log_lik: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let advi_mode = parse_advi_mode(mode)?;
        let cfg = AdviConfig {
            mode: advi_mode,
            max_iter: n_iter,
            learning_rate: lr,
            mc_samples: n_mc_samples,
            tol,
            max_grad_norm,
            n_draws,
            init: extract_opt_vec_f64(init)?,
            compute_log_lik,
            seed,
        };
        let res: AdviResult = py
            .detach(|| so_bayes::fit_advi(&self.model, &cfg))
            .map_err(so_err_to_py)?;

        let d = res.mean.len();
        let chol = PyArray1::from_vec(py, res.cov_chol_row_major).reshape([d, d])?;
        let std_arr = vec_f64_to_pyarray1(py, res.std);
        let mode_label = match res.mode {
            AdviMode::MeanField => "mean_field",
            AdviMode::FullRank => "full_rank",
        };

        let out = PyDict::new(py);
        out.set_item("idata", Py::new(py, PyInferenceData { idata: res.draws })?)?;
        out.set_item("mode", mode_label)?;
        out.set_item("elbo_history", vec_f64_to_pyarray1(py, res.elbo_history))?;
        out.set_item("final_elbo", res.final_elbo)?;
        out.set_item("mean", vec_f64_to_pyarray1(py, res.mean))?;
        out.set_item("std", &std_arr)?;
        out.set_item("cov_chol", &chol)?;
        match res.mode {
            AdviMode::MeanField => out.set_item("scale_or_chol", &std_arr)?,
            AdviMode::FullRank => out.set_item("scale_or_chol", &chol)?,
        }
        out.set_item("iterations", res.iterations)?;
        out.set_item("converged", res.converged)?;
        Ok(out)
    }

    /// Fit single- or multi-path Pathfinder variational approximation with PSIS resampling.
    #[pyo3(signature = (
        n_paths = 4,
        n_draws = 1000,
        max_iter = 200,
        seed = 42,
        history_size = 6,
        elbo_draws = 12,
        draws_per_path = 400,
        grad_tol = 1e-7,
        init_radius = 2.0,
        init = None,
        compute_log_lik = false,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full PathfinderConfig surface for Python callers"
    )]
    fn fit_pathfinder<'py>(
        &self,
        py: Python<'py>,
        n_paths: usize,
        n_draws: usize,
        max_iter: usize,
        seed: u64,
        history_size: usize,
        elbo_draws: usize,
        draws_per_path: usize,
        grad_tol: f64,
        init_radius: f64,
        init: Option<&Bound<'py, PyAny>>,
        compute_log_lik: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = PathfinderConfig {
            n_paths,
            max_iter,
            history_size,
            elbo_draws,
            draws_per_path,
            n_draws,
            grad_tol,
            init_radius,
            init: extract_opt_vec_f64(init)?,
            compute_log_lik,
            seed,
        };
        let res: PathfinderResult = py
            .detach(|| so_bayes::fit_pathfinder(&self.model, &cfg))
            .map_err(so_err_to_py)?;

        let out = PyDict::new(py);
        out.set_item("idata", Py::new(py, PyInferenceData { idata: res.draws })?)?;
        out.set_item("mean", vec_f64_to_pyarray1(py, res.mean))?;
        out.set_item("std", vec_f64_to_pyarray1(py, res.std))?;
        out.set_item("elbo", res.best_elbo)?;
        out.set_item("path_elbos", vec_f64_to_pyarray1(py, res.path_elbos))?;
        out.set_item("pareto_k", res.pareto_k)?;
        Ok(out)
    }

    /// Fit an exact MAP + Laplace Gaussian posterior approximation.
    #[pyo3(signature = (
        n_draws = 1000,
        max_iter = 500,
        seed = 42,
        grad_tol = 1e-9,
        min_eig = 1e-6,
        init = None,
        compute_log_lik = false,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full LaplaceConfig surface for Python callers"
    )]
    fn fit_laplace<'py>(
        &self,
        py: Python<'py>,
        n_draws: usize,
        max_iter: usize,
        seed: u64,
        grad_tol: f64,
        min_eig: f64,
        init: Option<&Bound<'py, PyAny>>,
        compute_log_lik: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = LaplaceConfig {
            max_iter,
            grad_tol,
            min_eig,
            n_draws,
            init: extract_opt_vec_f64(init)?,
            compute_log_lik,
            seed,
        };
        let res: LaplaceResult = py
            .detach(|| so_bayes::fit_laplace(&self.model, &cfg))
            .map_err(so_err_to_py)?;

        let d = res.mode_unconstrained.len();
        let cov = PyArray1::from_vec(py, res.cov_row_major).reshape([d, d])?;

        let out = PyDict::new(py);
        out.set_item("idata", Py::new(py, PyInferenceData { idata: res.draws })?)?;
        out.set_item(
            "map_unconstrained",
            vec_f64_to_pyarray1(py, res.mode_unconstrained),
        )?;
        out.set_item(
            "map_constrained",
            vec_f64_to_pyarray1(py, res.mode_constrained),
        )?;
        out.set_item("cov_unconstrained", cov)?;
        out.set_item(
            "std_unconstrained",
            vec_f64_to_pyarray1(py, res.std_unconstrained),
        )?;
        out.set_item("logp_at_mode", res.logp_at_mode)?;
        out.set_item("log_marginal_likelihood", res.log_marginal_likelihood)?;
        out.set_item("iterations", res.iterations)?;
        out.set_item("converged", res.converged)?;
        Ok(out)
    }

    /// Draw ancestral prior predictive samples `(param_draws, obs_draws)`.
    #[pyo3(signature = (n_draws = 500, seed = 42))]
    fn sample_prior_predictive<'py>(
        &self,
        py: Python<'py>,
        n_draws: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pred = py
            .detach(|| self.model.sample_prior_predictive(n_draws, seed))
            .map_err(so_err_to_py)?;
        predictive_to_dict(py, pred)
    }

    /// Draw posterior predictive observations conditioned on an [`InferenceData`].
    #[pyo3(signature = (idata, seed = 42))]
    fn sample_posterior_predictive<'py>(
        &self,
        py: Python<'py>,
        idata: &Bound<'py, PyInferenceData>,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let u_draws = &idata.get().idata.unconstrained_draws;
        let pred = py
            .detach(|| self.model.sample_posterior_predictive(u_draws, seed))
            .map_err(so_err_to_py)?;
        predictive_to_dict(py, pred)
    }
}

// ============================================================================
// Module-Level Sampler Entrypoints (WALNUTS / MCLMC)
// ============================================================================

/// Sample from a compiled model using Within-Orbit Adaptive Leapfrog NUTS (WALNUTS).
#[pyfunction]
#[pyo3(signature = (
    model,
    n_draws = 1000,
    n_warmup = 1000,
    n_chains = 4,
    target_accept = 0.8,
    max_treedepth = 10,
    max_halving_level = 8,
    micro_energy_tol = 0.25,
    max_stop_prob = 0.85,
    mass_matrix = "fisher_diag",
    compute_log_lik = true,
    seed = 42,
    max_delta_h = 1000.0,
    init_step_size = None,
    init = None,
    init_radius = 1.0,
    max_rank = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches CompiledModel.sample_walnuts surface for module-level callers"
)]
fn sample_walnuts(
    py: Python<'_>,
    model: &Bound<'_, PyCompiledModel>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_halving_level: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] micro_energy_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] max_stop_prob: f64,
    mass_matrix: &str,
    compute_log_lik: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] max_delta_h: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step_size: Option<f64>,
    init: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
) -> PyResult<PyInferenceData> {
    model.get().sample_walnuts(
        py,
        n_draws,
        n_warmup,
        n_chains,
        target_accept,
        max_treedepth,
        max_halving_level,
        micro_energy_tol,
        max_stop_prob,
        mass_matrix,
        compute_log_lik,
        seed,
        max_delta_h,
        init_step_size,
        init,
        init_radius,
        max_rank,
    )
}

/// Sample from a compiled model using unadjusted Microcanonical Langevin Monte Carlo (MCLMC).
#[pyfunction]
#[pyo3(signature = (
    model,
    n_draws = 1000,
    n_warmup = 1000,
    n_chains = 4,
    target_eevpd = 5e-4,
    max_eevpd = 0.05,
    adapt_mass_matrix = true,
    compute_log_lik = true,
    seed = 42,
    init_step_size = None,
    init_l = None,
    init = None,
    init_radius = 1.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches CompiledModel.sample_mclmc surface for module-level callers"
)]
fn sample_mclmc(
    py: Python<'_>,
    model: &Bound<'_, PyCompiledModel>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] target_eevpd: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] max_eevpd: f64,
    adapt_mass_matrix: bool,
    compute_log_lik: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step_size: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_l: Option<f64>,
    init: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
) -> PyResult<PyInferenceData> {
    model.get().sample_mclmc(
        py,
        n_draws,
        n_warmup,
        n_chains,
        target_eevpd,
        max_eevpd,
        adapt_mass_matrix,
        compute_log_lik,
        seed,
        init_step_size,
        init_l,
        init,
        init_radius,
    )
}

// ============================================================================
// High-Level Bayesian Presets
// ============================================================================

/// Fit Bayesian linear-Gaussian regression with fused `so-autodiff` likelihood and NUTS.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    fit_intercept = true,
    beta_prior_sd = 5.0,
    intercept_prior_sd = 10.0,
    sigma_prior = "half_normal",
    sigma_prior_scale = 5.0,
    n_draws = 500,
    n_warmup = 500,
    n_chains = 4,
    target_accept = 0.8,
    max_treedepth = 10,
    mass_matrix = "fisher_diag",
    hdi_prob = 0.94,
    seed = 42,
    max_rank = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full BayesLinearConfig + NutsConfig preset surface"
)]
fn bayesian_linear_regression<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    fit_intercept: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] beta_prior_sd: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] intercept_prior_sd: f64,
    sigma_prior: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] sigma_prior_scale: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
    mass_matrix: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdi_prob: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let cfg = BayesLinearConfig {
        fit_intercept,
        beta_prior_sd,
        intercept_prior_sd,
        sigma_prior: parse_sigma_prior(sigma_prior, sigma_prior_scale)?,
        hdi_prob,
        nuts: NutsConfig {
            n_chains,
            n_warmup,
            n_draws,
            target_accept,
            max_treedepth,
            mass_matrix: parse_mass_matrix(mass_matrix, max_rank)?,
            compute_log_lik: true,
            seed,
            ..NutsConfig::default()
        },
    };
    let res = py
        .detach(|| so_bayes::bayesian_linear_regression(xref, ys, &cfg))
        .map_err(so_err_to_py)?;
    preset_result_to_dict(py, res)
}

/// Fit Bayesian logistic regression with fused `so-autodiff` likelihood and NUTS.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    fit_intercept = true,
    beta_prior_sd = 2.5,
    intercept_prior_sd = 5.0,
    n_draws = 500,
    n_warmup = 500,
    n_chains = 4,
    target_accept = 0.8,
    max_treedepth = 10,
    mass_matrix = "fisher_diag",
    hdi_prob = 0.94,
    seed = 42,
    max_rank = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full BayesLogisticConfig + NutsConfig preset surface"
)]
fn bayesian_logistic_regression<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    fit_intercept: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] beta_prior_sd: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] intercept_prior_sd: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
    mass_matrix: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdi_prob: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let cfg = BayesLogisticConfig {
        fit_intercept,
        beta_prior_sd,
        intercept_prior_sd,
        hdi_prob,
        nuts: NutsConfig {
            n_chains,
            n_warmup,
            n_draws,
            target_accept,
            max_treedepth,
            mass_matrix: parse_mass_matrix(mass_matrix, max_rank)?,
            compute_log_lik: true,
            seed,
            ..NutsConfig::default()
        },
    };
    let res = py
        .detach(|| so_bayes::bayesian_logistic_regression(xref, ys, &cfg))
        .map_err(so_err_to_py)?;
    preset_result_to_dict(py, res)
}

/// Fit the canonical hierarchical Normal-Normal shrinkage model (Eight Schools)
/// in either centered or non-centered parameterization with NUTS.
#[pyfunction]
#[pyo3(signature = (
    y,
    sigma,
    centered = false,
    n_draws = 1000,
    n_warmup = 1000,
    n_chains = 4,
    target_accept = 0.9,
    seed = 42,
    mu_prior_loc = 0.0,
    mu_prior_scale = 5.0,
    tau_prior_scale = 5.0,
    max_treedepth = 10,
    mass_matrix = "fisher_diag",
    hdi_prob = 0.94,
    max_rank = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full HierarchicalNormalConfig + NutsConfig preset surface"
)]
fn fit_hierarchical_normal<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    centered: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] mu_prior_loc: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] mu_prior_scale: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tau_prior_scale: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
    mass_matrix: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdi_prob: f64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let sh = Array1F64::extract(sigma)?;
    let ss = sh.as_slice()?;
    let cfg = HierarchicalNormalConfig {
        centered,
        mu_prior_loc,
        mu_prior_scale,
        tau_prior_scale,
        hdi_prob,
        nuts: NutsConfig {
            n_chains,
            n_warmup,
            n_draws,
            target_accept,
            max_treedepth,
            mass_matrix: parse_mass_matrix(mass_matrix, max_rank)?,
            compute_log_lik: true,
            seed,
            ..NutsConfig::default()
        },
    };
    let res = py
        .detach(|| so_bayes::fit_hierarchical_normal(ys, ss, &cfg))
        .map_err(so_err_to_py)?;
    preset_result_to_dict(py, res)
}

/// Build the compiled hierarchical Normal-Normal shrinkage model (Eight Schools)
/// in centered (`centered=True`) or non-centered (`centered=False`, default)
/// parameterization without running MCMC.
#[pyfunction]
#[pyo3(signature = (
    y,
    sigma,
    centered = false,
    mu_prior_sd = 5.0,
    tau_prior_scale = 5.0,
    mu_prior_loc = 0.0,
))]
fn hierarchical_normal_model(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    sigma: &Bound<'_, PyAny>,
    centered: bool,
    mu_prior_sd: f64,
    tau_prior_scale: f64,
    mu_prior_loc: f64,
) -> PyResult<PyCompiledModel> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let sh = Array1F64::extract(sigma)?;
    let ss = sh.as_slice()?;
    let cfg = HierarchicalNormalConfig {
        centered,
        mu_prior_loc,
        mu_prior_scale: mu_prior_sd,
        tau_prior_scale,
        ..HierarchicalNormalConfig::default()
    };
    let model = py
        .detach(|| so_bayes::hierarchical_normal_model_configured(ys, ss, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCompiledModel { model })
}

// ============================================================================
// Standalone ArviZ-Grade Diagnostics
// ============================================================================

/// Compute Vehtari et al. (2021) Split Rank-Normalized $\hat{R}$ directly on a 2D array `(n_chains, n_draws)`.
#[pyfunction]
#[pyo3(signature = (chains_2d,))]
fn r_hat(py: Python<'_>, chains_2d: &Bound<'_, PyAny>) -> PyResult<f64> {
    let borrowed = Chains2DBorrow::extract(chains_2d)?;
    let (draws, n_chains, n_draws) = borrowed.as_row_major()?;
    py.detach(|| so_bayes::diagnostics::r_hat_matrix(draws, n_chains, n_draws))
        .map_err(so_err_to_py)
}

/// Compute Vehtari et al. (2021) Rank-Normalized Bulk ESS directly on a 2D array `(n_chains, n_draws)`.
#[pyfunction]
#[pyo3(signature = (chains_2d,))]
fn ess_bulk(py: Python<'_>, chains_2d: &Bound<'_, PyAny>) -> PyResult<f64> {
    let borrowed = Chains2DBorrow::extract(chains_2d)?;
    let (draws, n_chains, n_draws) = borrowed.as_row_major()?;
    py.detach(|| so_bayes::diagnostics::ess_bulk_matrix(draws, n_chains, n_draws))
        .map_err(so_err_to_py)
}

/// Compute Vehtari et al. (2021) Tail ESS directly on a 2D array `(n_chains, n_draws)`.
#[pyfunction]
#[pyo3(signature = (chains_2d,))]
fn ess_tail(py: Python<'_>, chains_2d: &Bound<'_, PyAny>) -> PyResult<f64> {
    let borrowed = Chains2DBorrow::extract(chains_2d)?;
    let (draws, n_chains, n_draws) = borrowed.as_row_major()?;
    py.detach(|| so_bayes::diagnostics::ess_tail_matrix(draws, n_chains, n_draws))
        .map_err(so_err_to_py)
}

/// Compute Monte Carlo Standard Error of the posterior mean on a 2D array `(n_chains, n_draws)`.
#[pyfunction]
#[pyo3(signature = (chains_2d,))]
fn mcse_mean(py: Python<'_>, chains_2d: &Bound<'_, PyAny>) -> PyResult<f64> {
    let borrowed = Chains2DBorrow::extract(chains_2d)?;
    let (draws, n_chains, n_draws) = borrowed.as_row_major()?;
    py.detach(|| so_bayes::diagnostics::mcse_mean_matrix(draws, n_chains, n_draws))
        .map_err(so_err_to_py)
}

/// Compute Monte Carlo Standard Error of the posterior SD on a 2D array `(n_chains, n_draws)`.
#[pyfunction]
#[pyo3(signature = (chains_2d,))]
fn mcse_sd(py: Python<'_>, chains_2d: &Bound<'_, PyAny>) -> PyResult<f64> {
    let borrowed = Chains2DBorrow::extract(chains_2d)?;
    let (draws, n_chains, n_draws) = borrowed.as_row_major()?;
    py.detach(|| so_bayes::diagnostics::mcse_sd_matrix(draws, n_chains, n_draws))
        .map_err(so_err_to_py)
}

/// Compute shortest `prob` Highest Density Interval `(low, high)` on a 1D sample array.
#[pyfunction]
#[pyo3(signature = (samples_1d, prob = 0.94))]
fn hdi(py: Python<'_>, samples_1d: &Bound<'_, PyAny>, prob: f64) -> PyResult<(f64, f64)> {
    let sh = Array1F64::extract(samples_1d)?;
    let ss = sh.as_slice()?;
    py.detach(|| so_bayes::hdi(ss, prob)).map_err(so_err_to_py)
}

/// Compute Equal-Tailed Interval `(low, high)` at coverage `prob` on a 1D sample array.
#[pyfunction]
#[pyo3(signature = (samples_1d, prob = 0.94))]
fn eti(py: Python<'_>, samples_1d: &Bound<'_, PyAny>, prob: f64) -> PyResult<(f64, f64)> {
    let sh = Array1F64::extract(samples_1d)?;
    let ss = sh.as_slice()?;
    py.detach(|| so_bayes::eti(ss, prob)).map_err(so_err_to_py)
}

/// Compute per-chain Energy BFMI from a 2D Hamiltonian energy array `(n_chains, n_draws)`.
#[pyfunction]
#[pyo3(signature = (energies_2d,))]
fn bfmi<'py>(
    py: Python<'py>,
    energies_2d: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let borrowed = Chains2DBorrow::extract(energies_2d)?;
    let (energies, n_chains, n_draws) = borrowed.as_row_major()?;
    let vals = py
        .detach(|| so_bayes::diagnostics::bfmi_per_chain_matrix(energies, n_chains, n_draws))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, vals))
}

/// Compute PSIS-LOO cross-validation directly on a 3D log-likelihood array `(n_chains, n_draws, n_obs)`.
#[pyfunction]
#[pyo3(signature = (log_lik_3d,))]
fn psis_loo<'py>(py: Python<'py>, log_lik_3d: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let ll = extract_3d_f64(log_lik_3d)?;
    let res = py
        .detach(|| so_bayes::psis_loo(&ll))
        .map_err(so_err_to_py)?;
    psis_loo_to_dict(py, res)
}

/// Apply Pareto-Smoothed Importance Sampling (PSIS) tail smoothing to raw 1D log
/// importance weights, returning `{"smoothed_log_weights", "pareto_k"}`.
#[pyfunction]
#[pyo3(signature = (log_weights, r_eff = 1.0))]
fn psis_smooth_log_weights<'py>(
    py: Python<'py>,
    log_weights: &Bound<'py, PyAny>,
    r_eff: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let lh = Array1F64::extract(log_weights)?;
    let ls = lh.as_slice()?;
    let (smoothed, pareto_k) = py
        .detach(|| so_bayes::psis_smooth_log_weights(ls, r_eff))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("smoothed_log_weights", vec_f64_to_pyarray1(py, smoothed))?;
    out.set_item("pareto_k", pareto_k)?;
    Ok(out)
}

/// Compute WAIC directly on a 3D log-likelihood array `(n_chains, n_draws, n_obs)`.
#[pyfunction]
#[pyo3(signature = (log_lik_3d,))]
fn waic<'py>(py: Python<'py>, log_lik_3d: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let ll = extract_3d_f64(log_lik_3d)?;
    let res = py.detach(|| so_bayes::waic(&ll)).map_err(so_err_to_py)?;
    waic_to_dict(py, res)
}

/// Compare candidate Bayesian models via PSIS-LOO and compute optimal model weights
/// (`stacking`, `pseudo_bma`, or `pseudo_bma_bb`).
///
/// `named_log_liks` may be a `dict[str, log_lik_3d | InferenceData]` or a sequence of
/// `(name, log_lik_3d | InferenceData)` pairs.
#[pyfunction]
#[pyo3(signature = (named_log_liks, method = "stacking", n_boot = 1000, seed = 42))]
fn compare_models<'py>(
    py: Python<'py>,
    named_log_liks: &Bound<'py, PyAny>,
    method: &str,
    n_boot: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let w_method = parse_weight_method(method, n_boot, seed)?;
    let mut entries: Vec<(String, Vec<Vec<Vec<f64>>>)> = Vec::new();

    if let Ok(dict) = named_log_liks.cast::<PyDict>() {
        for (k, v) in dict.iter() {
            let name = k.extract::<String>()?;
            let ll = if let Ok(idata) = v.cast::<PyInferenceData>() {
                idata.get().idata.log_likelihood.clone().ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "InferenceData for model `{name}` has no log_likelihood"
                    ))
                })?
            } else {
                extract_3d_f64(&v)?
            };
            entries.push((name, ll));
        }
    } else {
        let iter = named_log_liks.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "named_log_liks must be a dict[str, array|InferenceData] or sequence of (name, array|InferenceData)",
            )
        })?;
        for item in iter {
            let elem = item?;
            let parts: Vec<Bound<'py, PyAny>> = elem
                .try_iter()
                .map_err(|_| PyTypeError::new_err("each entry must be a (name, log_lik) pair"))?
                .collect::<PyResult<_>>()?;
            if parts.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "expected (name, log_lik) pair, got {} elements",
                    parts.len()
                )));
            }
            let name = parts[0].extract::<String>()?;
            let ll = if let Ok(idata) = parts[1].cast::<PyInferenceData>() {
                idata.get().idata.log_likelihood.clone().ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "InferenceData for model `{name}` has no log_likelihood"
                    ))
                })?
            } else {
                extract_3d_f64(&parts[1])?
            };
            entries.push((name, ll));
        }
    }

    let cmp: ModelComparisonResult = py
        .detach(|| -> so_core::SoResult<_> {
            let mut loos = Vec::with_capacity(entries.len());
            for (name, ll) in &entries {
                loos.push((name.as_str(), so_bayes::psis_loo(ll)?));
            }
            let pairs: Vec<(&str, &PsisLooResult)> = loos.iter().map(|(n, r)| (*n, r)).collect();
            so_bayes::compare_models(&pairs, w_method)
        })
        .map_err(so_err_to_py)?;

    let rows = PyList::empty(py);
    for r in cmp.rows {
        let d = PyDict::new(py);
        d.set_item("name", r.name)?;
        d.set_item("rank", r.rank)?;
        d.set_item("elpd_loo", r.elpd_loo)?;
        d.set_item("p_loo", r.p_loo)?;
        d.set_item("elpd_diff", r.elpd_diff)?;
        d.set_item("se", r.se)?;
        d.set_item("dse", r.dse)?;
        d.set_item("weight", r.weight)?;
        rows.append(d)?;
    }

    let out = PyDict::new(py);
    out.set_item("method", weight_method_label(cmp.method))?;
    out.set_item("rows", rows)?;
    Ok(out)
}

/// Compute the Bayes factor $\text{BF}_{10} = Z_1 / Z_0$ from two log marginal likelihoods.
#[pyfunction]
#[pyo3(signature = (log_z_1, log_z_0))]
fn bayes_factor<'py>(py: Python<'py>, log_z_1: f64, log_z_0: f64) -> PyResult<Bound<'py, PyDict>> {
    let res: BayesFactorResult = so_bayes::bayes_factor(log_z_1, log_z_0).map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("log_bf_10", res.log_bf_10)?;
    out.set_item("bf_10", res.bf_10)?;
    out.set_item("bf_01", res.bf_01)?;
    out.set_item("evidence", res.evidence)?;
    Ok(out)
}

/// Compute the Savage–Dickey density ratio Bayes factor comparing $H_0: \theta = \theta_0$.
#[pyfunction]
#[pyo3(signature = (posterior_1d, prior_density_at_null, null_value = 0.0))]
fn savage_dickey_bf<'py>(
    py: Python<'py>,
    posterior_1d: &Bound<'py, PyAny>,
    prior_density_at_null: f64,
    null_value: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let ph = Array1F64::extract(posterior_1d)?;
    let ps = ph.as_slice()?;
    let res: SavageDickeyResult = py
        .detach(|| so_bayes::savage_dickey_bf(ps, prior_density_at_null, null_value))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("null_value", res.null_value)?;
    out.set_item("prior_density", res.prior_density)?;
    out.set_item("posterior_density", res.posterior_density)?;
    out.set_item("bandwidth", res.bandwidth)?;
    out.set_item("bf_10", res.bf_10)?;
    out.set_item("bf_01", res.bf_01)?;
    out.set_item("log_bf_10", res.log_bf_10)?;
    Ok(out)
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `bayes` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "bayes")?;
    // Core PPL classes
    sub.add_class::<PyVar>()?;
    sub.add_class::<PyModelBuilder>()?;
    sub.add_class::<PyCompiledModel>()?;
    sub.add_class::<PyInferenceData>()?;
    // Module-level MCMC entrypoints
    sub.add_function(wrap_pyfunction!(sample_walnuts, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_mclmc, &sub)?)?;
    // High-level Bayesian presets
    sub.add_function(wrap_pyfunction!(bayesian_linear_regression, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bayesian_logistic_regression, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hierarchical_normal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hierarchical_normal_model, &sub)?)?;
    // Standalone ArviZ-grade diagnostics & model comparison
    sub.add_function(wrap_pyfunction!(r_hat, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ess_bulk, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ess_tail, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mcse_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mcse_sd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hdi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eti, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bfmi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(psis_loo, &sub)?)?;
    sub.add_function(wrap_pyfunction!(psis_smooth_log_weights, &sub)?)?;
    sub.add_function(wrap_pyfunction!(waic, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compare_models, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bayes_factor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(savage_dickey_bf, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.bayes", &sub)?;
    Ok(())
}
