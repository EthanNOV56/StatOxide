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
use pyo3::exceptions::{
    PyImportError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyIterator, PyList};
use so_autodiff::{
    OdeAdjointResult, OdeConfig, OdeForwardSensResult, OdeSolution, OdeSystem, QuadConfig,
    QuadDomain, QuadResult, ode_rk45 as core_ode_rk45, ode_rk45_adjoint as core_ode_rk45_adjoint,
    ode_rk45_forward_sens as core_ode_rk45_forward_sens, quad_gk15 as core_quad_gk15,
    quad_gk15_adaptive as core_quad_gk15_adaptive,
};
use so_bayes::{
    AbcDistance, AbcKernel, AdviConfig, AdviMode, AdviResult, ArdBaseKernel, AutoScalePrior,
    BartConfig, BartFit, BartKind, BartModel, BartPrediction, BayesFactorResult, BayesFamily,
    BayesFormulaConfig, BayesFormulaModel, BayesLinearConfig, BayesLogisticConfig,
    BayesRegressionResult, BhCalibrationConfig, BhCalibrationResult, CalibrationFailure,
    ClosureAbcTarget, CompiledBayesModel, CompoundInferenceData, CompoundNutsGibbsConfig,
    CompoundTarget, DiscreteDomain, DiscreteGibbsConfig, DiscreteGibbsResult, DiscreteGibbsTarget,
    DiscreteKernelKind, DiscreteParamDiagnostics, DiscreteScanOrder, ExactGp, ExactGpConfig,
    ExactGpFit, GpKernel, GpPrediction, HierarchicalNormalConfig, HmcConfig, HsgpConfig, HsgpFit,
    HsgpHandle, HsgpKernel, HsgpModel, HsgpPriorSpec, InferenceData, LaplaceConfig, LaplaceResult,
    LogDensity, LooPitConfig, LooPitResult, MarkovKernel1d, MassMatrixKind, MclmcConfig,
    MetropolisConfig, ModelBuilder, ModelComparisonResult, NutsConfig, Param, ParamSummary,
    PathfinderConfig, PathfinderResult, PredictiveSamples, PsisLooResult, QuasiseparableGp1d,
    QuasiseparableGp1dConfig, QuasiseparableGp1dFit, RandomEffectsParam, ReferenceMoments,
    SavageDickeyResult, SbcConfig, SbcResult, SigmaPrior, SliceConfig, SmcAbcConfig, SmcAbcResult,
    SmcAbcStopReason, SmcConfig, SmcKernel, SmcResult, SparseGp, SparseGpConfig, SparseGpFit,
    SparseGpMethod, SparseLaplaceConfig, SparseLaplaceEval, SparseLaplaceResult, TestedMoment,
    WaicResult, WalnutsConfig, WeightMethod,
    sample_compound_nuts_gibbs as core_sample_compound_nuts_gibbs,
    sample_discrete_gibbs as core_sample_discrete_gibbs, sample_smc_abc as core_sample_smc_abc,
};
use so_core::{ConfigBuilder, SoError, SoResult, SoRng};
use so_linalg::Mat;

use crate::arrow_bridge::{export_inference_data_arrow_stream, extract_table};
use crate::infer::PyPosteriorEstimate;
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_design_2d, extract_i64_vec, mat_to_pyarray2, reject_numpy_masked,
    vec_f64_to_pyarray1, vec_i64_to_pyarray1, vec_usize_to_pyarray1, vec_vec_f64_to_pyarray2,
};
use crate::result_common::{
    PyReadonlyMapping, PySummaryTable, extract_array1_f64_no_bool, extract_design_2d_no_bool,
    extract_f64_no_bool_py, extract_f64_vec_no_bool, extract_opt_f64_no_bool_py,
    extract_opt_u64_no_bool, extract_opt_usize_no_bool_py, extract_strict_bool_py,
    extract_u64_no_bool_py, extract_usize_no_bool_py, extract_usize_vec_no_bool, is_py_or_np_bool,
    mapping_contains, mapping_get, mapping_getitem, mapping_items, mapping_iter, mapping_keys,
    mapping_len, mapping_values, parse_missing_policy, reject_bool_sequence,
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

fn parse_bayes_family(name: &str) -> PyResult<BayesFamily> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(BayesFamily::Gaussian),
        "student_t" | "student-t" | "studentt" | "t" => Ok(BayesFamily::StudentT),
        "bernoulli" | "logit" | "logistic" => Ok(BayesFamily::Bernoulli),
        "binomial" => Ok(BayesFamily::Binomial),
        "poisson" => Ok(BayesFamily::Poisson),
        "negative_binomial" | "negative-binomial" | "negbin" | "nb" | "nb2" => {
            Ok(BayesFamily::NegativeBinomial)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid Bayes family `{other}` (expected 'gaussian', 'student_t', 'bernoulli', 'binomial', 'poisson', or 'negative_binomial')"
        ))),
    }
}

fn bayes_family_label(family: BayesFamily) -> &'static str {
    match family {
        BayesFamily::Gaussian => "gaussian",
        BayesFamily::StudentT => "student_t",
        BayesFamily::Bernoulli => "bernoulli",
        BayesFamily::Binomial => "binomial",
        BayesFamily::Poisson => "poisson",
        BayesFamily::NegativeBinomial => "negative_binomial",
    }
}

fn parse_random_effects_param(name: &str) -> PyResult<RandomEffectsParam> {
    match name.to_ascii_lowercase().as_str() {
        "non_centered" | "non-centered" | "noncentered" | "ncp" => {
            Ok(RandomEffectsParam::NonCentered)
        }
        "centered" | "cp" => Ok(RandomEffectsParam::Centered),
        other => Err(PyValueError::new_err(format!(
            "invalid random_effects_param `{other}` (expected 'non_centered' or 'centered')"
        ))),
    }
}

fn random_effects_param_label(param: RandomEffectsParam) -> &'static str {
    match param {
        RandomEffectsParam::NonCentered => "non_centered",
        RandomEffectsParam::Centered => "centered",
    }
}

fn parse_auto_scale_prior(name: &str) -> PyResult<AutoScalePrior> {
    match name.to_ascii_lowercase().as_str() {
        "exponential" | "exp" => Ok(AutoScalePrior::Exponential),
        "half_normal" | "half-normal" | "halfnormal" => Ok(AutoScalePrior::HalfNormal),
        "half_cauchy" | "half-cauchy" | "halfcauchy" => Ok(AutoScalePrior::HalfCauchy),
        other => Err(PyValueError::new_err(format!(
            "invalid scale_prior `{other}` (expected 'exponential', 'half_normal', or 'half_cauchy')"
        ))),
    }
}

fn extract_opt_f64_vec_no_bool(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<Option<Vec<f64>>> {
    let Some(o) = obj else {
        return Ok(None);
    };
    if o.is_none() {
        return Ok(None);
    }
    Ok(Some(extract_f64_vec_no_bool(o, name)?))
}

fn extract_2d_usize_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<usize>>> {
    reject_bool_sequence(obj, name)?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                let v = view[(i, j)];
                row.push(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!(
                        "`{name}` requires non-negative integers, got {v}"
                    ))
                })?);
            }
            out.push(row);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                let v = view[(i, j)];
                row.push(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!(
                        "`{name}` requires non-negative integers, got {v}"
                    ))
                })?);
            }
            out.push(row);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, usize>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                row.push(view[(i, j)]);
            }
            out.push(row);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            let u = usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("`{name}` requires non-negative integers, got {v}"))
            })?;
            out.push(vec![u]);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            let u = usize::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("`{name}` requires non-negative integers, got {v}"))
            })?;
            out.push(vec![u]);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, usize>>() {
        return Ok(arr.as_array().iter().map(|&u| vec![u]).collect());
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "`{name}` must be a 1D or 2D array/sequence of non-negative integers"
            ))
        })?
        .collect::<PyResult<_>>()?;
    if items.is_empty() {
        return Ok(Vec::new());
    }
    // Check if 1D sequence of scalars vs 2D sequence of rows.
    if items[0].try_iter().is_err() {
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            out.push(vec![extract_usize_no_bool_py(item)?]);
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(items.len());
    for row_obj in &items {
        out.push(extract_usize_vec_no_bool(row_obj, name)?);
    }
    Ok(out)
}

fn extract_2d_f64_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<f64>>> {
    reject_bool_sequence(obj, name)?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                row.push(view[(i, j)]);
            }
            out.push(row);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f32>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                row.push(f64::from(view[(i, j)]));
            }
            out.push(row);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i64>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                row.push(view[(i, j)] as f64);
            }
            out.push(row);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, i32>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                row.push(f64::from(view[(i, j)]));
            }
            out.push(row);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().map(|&v| vec![v]).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(arr.as_array().iter().map(|&v| vec![f64::from(v)]).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_array().iter().map(|&v| vec![v as f64]).collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| vec![f64::from(v)]).collect());
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "`{name}` must be a 1D or 2D numeric array/sequence"
            ))
        })?
        .collect::<PyResult<_>>()?;
    if items.is_empty() {
        return Ok(Vec::new());
    }
    if items[0].try_iter().is_err() {
        let mut out = Vec::with_capacity(items.len());
        for item in &items {
            out.push(vec![extract_f64_no_bool_py(item)?]);
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(items.len());
    for row_obj in &items {
        out.push(extract_f64_vec_no_bool(row_obj, name)?);
    }
    Ok(out)
}

fn extract_3d_f64_no_bool(
    obj: &Bound<'_, PyAny>,
    name: &str,
    wrap_2d_as_1param: bool,
) -> PyResult<Vec<Vec<Vec<f64>>>> {
    reject_bool_sequence(obj, name)?;
    if let Some(out) = try_extract_3d_numpy(obj) {
        return Ok(out);
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr2.shape();
        let view = arr2.as_array();
        if wrap_2d_as_1param {
            let mut out = Vec::with_capacity(shape[0]);
            for i in 0..shape[0] {
                let mut row = Vec::with_capacity(shape[1]);
                for j in 0..shape[1] {
                    row.push(vec![view[(i, j)]]);
                }
                out.push(row);
            }
            return Ok(out);
        }
        let mut chain = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            let mut row = Vec::with_capacity(shape[1]);
            for j in 0..shape[1] {
                row.push(view[(i, j)]);
            }
            chain.push(row);
        }
        return Ok(vec![chain]);
    }
    let outer: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "`{name}` must be a 3D or 2D numeric array/sequence"
            ))
        })?
        .collect::<PyResult<_>>()?;
    if outer.is_empty() {
        return Ok(Vec::new());
    }
    // Check if nested 3D or 2D.
    let first_inner: Vec<Bound<'_, PyAny>> = outer[0]
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "`{name}` must be a 2D or 3D numeric array/sequence"
            ))
        })?
        .collect::<PyResult<_>>()?;
    let is_3d = first_inner.first().is_some_and(|el| el.try_iter().is_ok());
    if is_3d {
        let mut out = Vec::with_capacity(outer.len());
        for mat_obj in &outer {
            out.push(extract_2d_f64_no_bool(mat_obj, name)?);
        }
        return Ok(out);
    }
    let mat2 = extract_2d_f64_no_bool(obj, name)?;
    if wrap_2d_as_1param {
        Ok(mat2
            .into_iter()
            .map(|r| r.into_iter().map(|v| vec![v]).collect())
            .collect())
    } else {
        Ok(vec![mat2])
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

fn sparse_laplace_eval_to_dict<'py>(
    py: Python<'py>,
    ev: SparseLaplaceEval,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("theta", vec_f64_to_pyarray1(py, ev.theta))?;
    out.set_item("u_hat", vec_f64_to_pyarray1(py, ev.u_hat))?;
    out.set_item("joint_logp", ev.joint_logp)?;
    out.set_item("log_det_h_uu", ev.log_det_h_uu)?;
    out.set_item("marginal_logp", ev.marginal_logp)?;
    out.set_item("grad_theta", vec_f64_to_pyarray1(py, ev.grad_theta))?;
    out.set_item("inner_grad_inf_norm", ev.inner_grad_inf_norm)?;
    out.set_item("inner_iterations", ev.inner_iterations)?;
    out.set_item("n_colors", ev.n_colors)?;
    out.set_item("nnz_h_uu_lower", ev.nnz_h_uu_lower)?;
    Ok(out)
}

fn sparse_laplace_result_to_dict<'py>(
    py: Python<'py>,
    res: SparseLaplaceResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d_theta = res.theta_hat.len();
    let out = PyDict::new(py);
    out.set_item("theta_hat", vec_f64_to_pyarray1(py, res.theta_hat))?;
    out.set_item("u_hat", vec_f64_to_pyarray1(py, res.u_hat))?;
    out.set_item("joint_logp", res.joint_logp)?;
    out.set_item("log_det_h_uu", res.log_det_h_uu)?;
    out.set_item("marginal_logp", res.marginal_logp)?;
    out.set_item("grad_theta", vec_f64_to_pyarray1(py, res.grad_theta))?;
    match res.outer_hessian_row_major {
        Some(h) => out.set_item(
            "outer_hessian",
            PyArray1::from_vec(py, h).reshape([d_theta, d_theta])?,
        )?,
        None => out.set_item("outer_hessian", py.None())?,
    }
    match res.theta_cov_row_major {
        Some(c) => out.set_item(
            "theta_cov",
            PyArray1::from_vec(py, c).reshape([d_theta, d_theta])?,
        )?,
        None => out.set_item("theta_cov", py.None())?,
    }
    match res.theta_se {
        Some(se) => out.set_item("theta_se", vec_f64_to_pyarray1(py, se))?,
        None => out.set_item("theta_se", py.None())?,
    }
    out.set_item(
        "u_conditional_var",
        vec_f64_to_pyarray1(py, res.u_conditional_var),
    )?;
    match res.u_marginal_var {
        Some(v) => out.set_item("u_marginal_var", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("u_marginal_var", py.None())?,
    }
    out.set_item("outer_iterations", res.outer_iterations)?;
    out.set_item("outer_converged", res.outer_converged)?;
    out.set_item("n_colors", res.n_colors)?;
    out.set_item("nnz_h_uu_lower", res.nnz_h_uu_lower)?;
    out.set_item("nnz_chol_l", res.nnz_chol_l)?;
    Ok(out)
}

fn sbc_result_to_dict<'py>(py: Python<'py>, res: SbcResult) -> PyResult<Bound<'py, PyDict>> {
    let params = PyList::empty(py);
    for p in res.params {
        let d = PyDict::new(py);
        d.set_item("name", p.name)?;
        d.set_item("ranks", vec_usize_to_pyarray1(py, p.ranks)?)?;
        d.set_item("grid", vec_f64_to_pyarray1(py, p.grid))?;
        d.set_item("ecdf_diff", vec_f64_to_pyarray1(py, p.ecdf_diff))?;
        d.set_item("envelope_lower", vec_f64_to_pyarray1(py, p.envelope_lower))?;
        d.set_item("envelope_upper", vec_f64_to_pyarray1(py, p.envelope_upper))?;
        d.set_item("gamma", p.gamma)?;
        d.set_item("gamma_obs", p.gamma_obs)?;
        d.set_item("ecdf_p_value", p.ecdf_p_value)?;
        d.set_item("pass_simultaneous_envelope", p.pass_simultaneous_envelope)?;
        d.set_item("chi2_stat", p.chi2_stat)?;
        d.set_item("chi2_df", p.chi2_df)?;
        d.set_item("chi2_p_value", p.chi2_p_value)?;
        d.set_item("ks_stat", p.ks_stat)?;
        d.set_item("ks_p_value", p.ks_p_value)?;
        params.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("n_sims", res.n_sims)?;
    out.set_item("max_rank", res.max_rank)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("params", params)?;
    out.set_item("min_p_value", res.min_p_value)?;
    out.set_item("pass_simultaneous_envelope", res.pass_simultaneous_envelope)?;
    out.set_item("passed", res.passed)?;
    Ok(out)
}

fn loo_pit_result_to_dict<'py>(py: Python<'py>, res: LooPitResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("u_values", vec_f64_to_pyarray1(py, res.u_values))?;
    out.set_item("pareto_k", vec_f64_to_pyarray1(py, res.pareto_k))?;
    out.set_item("n_high_pareto_k", res.n_high_pareto_k)?;
    out.set_item("grid", vec_f64_to_pyarray1(py, res.grid))?;
    out.set_item("ecdf_diff", vec_f64_to_pyarray1(py, res.ecdf_diff))?;
    out.set_item(
        "envelope_lower",
        vec_f64_to_pyarray1(py, res.envelope_lower),
    )?;
    out.set_item(
        "envelope_upper",
        vec_f64_to_pyarray1(py, res.envelope_upper),
    )?;
    out.set_item("gamma", res.gamma)?;
    out.set_item("gamma_obs", res.gamma_obs)?;
    out.set_item("ecdf_p_value", res.ecdf_p_value)?;
    out.set_item("pass_simultaneous_envelope", res.pass_simultaneous_envelope)?;
    out.set_item("ks_stat", res.ks_stat)?;
    out.set_item("ks_p_value", res.ks_p_value)?;
    Ok(out)
}

fn bh_calibration_result_to_dict<'py>(
    py: Python<'py>,
    res: BhCalibrationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let params = PyList::empty(py);
    for p in res.params {
        let d = PyDict::new(py);
        d.set_item("name", p.name)?;
        d.set_item("mean", p.mean)?;
        d.set_item("sd", p.sd)?;
        d.set_item("ref_mean", p.ref_mean)?;
        d.set_item("ref_sd", p.ref_sd)?;
        d.set_item("r_hat", p.r_hat)?;
        d.set_item("ess_bulk", p.ess_bulk)?;
        d.set_item("z_mean", p.z_mean)?;
        d.set_item("z_second_moment", p.z_second_moment)?;
        d.set_item("p_mean", p.p_mean)?;
        d.set_item("p_second_moment", p.p_second_moment)?;
        d.set_item("bh_p_mean", p.bh_p_mean)?;
        d.set_item("bh_p_second_moment", p.bh_p_second_moment)?;
        d.set_item("mean_rejected", p.mean_rejected)?;
        d.set_item("second_moment_rejected", p.second_moment_rejected)?;
        params.append(d)?;
    }
    let failures = PyList::empty(py);
    for f in res.failures {
        let d = PyDict::new(py);
        match f {
            CalibrationFailure::RhatExceeded {
                param,
                r_hat,
                max_r_hat,
            } => {
                d.set_item("kind", "rhat_exceeded")?;
                d.set_item("param", param)?;
                d.set_item("r_hat", r_hat)?;
                d.set_item("max_r_hat", max_r_hat)?;
            }
            CalibrationFailure::InsufficientEss {
                param,
                ess_bulk,
                min_ess,
            } => {
                d.set_item("kind", "insufficient_ess")?;
                d.set_item("param", param)?;
                d.set_item("ess_bulk", ess_bulk)?;
                d.set_item("min_ess", min_ess)?;
            }
            CalibrationFailure::BhRejected {
                param,
                moment,
                z_score,
                bh_p_value,
                q,
            } => {
                d.set_item("kind", "bh_rejected")?;
                d.set_item("param", param)?;
                d.set_item(
                    "moment",
                    match moment {
                        TestedMoment::Mean => "mean",
                        TestedMoment::SecondMoment => "second_moment",
                    },
                )?;
                d.set_item("z_score", z_score)?;
                d.set_item("bh_p_value", bh_p_value)?;
                d.set_item("q", q)?;
            }
        }
        failures.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("q", res.q)?;
    out.set_item("params", params)?;
    out.set_item("z_scores", vec_f64_to_pyarray1(py, res.z_scores))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, res.p_values))?;
    out.set_item(
        "bh_adjusted_p_values",
        vec_f64_to_pyarray1(py, res.bh_adjusted_p_values),
    )?;
    out.set_item("bh_rejected", res.bh_rejected)?;
    out.set_item("max_r_hat", res.max_r_hat)?;
    out.set_item("min_ess_bulk", res.min_ess_bulk)?;
    out.set_item("r_hat_passed", res.r_hat_passed)?;
    out.set_item("ess_passed", res.ess_passed)?;
    out.set_item("bh_passed", res.bh_passed)?;
    out.set_item("passed", res.passed)?;
    out.set_item("failures", failures)?;
    Ok(out)
}

fn advi_result_to_dict<'py>(py: Python<'py>, res: AdviResult) -> PyResult<Bound<'py, PyDict>> {
    let d = res.mean.len();
    let chol = PyArray1::from_vec(py, res.cov_chol_row_major).reshape([d, d])?;
    let std_arr = vec_f64_to_pyarray1(py, res.std);
    let mode_label = match res.mode {
        AdviMode::MeanField => "mean_field",
        AdviMode::FullRank => "full_rank",
    };

    let out = PyDict::new(py);
    out.set_item(
        "idata",
        Py::new(py, PyInferenceData::from_idata(res.draws))?,
    )?;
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

fn pathfinder_result_to_dict<'py>(
    py: Python<'py>,
    res: PathfinderResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "idata",
        Py::new(py, PyInferenceData::from_idata(res.draws))?,
    )?;
    out.set_item("mean", vec_f64_to_pyarray1(py, res.mean))?;
    out.set_item("std", vec_f64_to_pyarray1(py, res.std))?;
    out.set_item("elbo", res.best_elbo)?;
    out.set_item("path_elbos", vec_f64_to_pyarray1(py, res.path_elbos))?;
    out.set_item("pareto_k", res.pareto_k)?;
    Ok(out)
}

fn laplace_result_to_dict<'py>(
    py: Python<'py>,
    res: LaplaceResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = res.mode_unconstrained.len();
    let cov = PyArray1::from_vec(py, res.cov_row_major).reshape([d, d])?;

    let out = PyDict::new(py);
    out.set_item(
        "idata",
        Py::new(py, PyInferenceData::from_idata(res.draws))?,
    )?;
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

fn preset_result_to_dict<'py>(
    py: Python<'py>,
    res: BayesRegressionResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let n_div = res.summary.n_divergences;
    let bfmi = res.summary.bfmi;
    let rows = summary_rows_to_pylist(py, res.summary.params)?;
    let idata_obj = Py::new(py, PyInferenceData::from_idata(res.inference_data))?;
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

    /// Add a non-centered Solin-Särkkä Hilbert-Space Gaussian Process prior (`d in 1..=3`)
    /// to this model graph, returning an `HsgpHandle` with `z`, `beta`, `f`, and basis helpers.
    #[pyo3(signature = (
        name,
        x,
        kernel = "matern52",
        n_basis = None,
        boundary_factors = None,
        variance = None,
        length_scales = None,
        alpha = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full HsgpPriorSpec PPL specification"
    )]
    fn add_hsgp(
        &self,
        name: &str,
        x: &Bound<'_, PyAny>,
        kernel: &str,
        n_basis: Option<&Bound<'_, PyAny>>,
        boundary_factors: Option<&Bound<'_, PyAny>>,
        variance: Option<&Bound<'_, PyAny>>,
        length_scales: Option<&Bound<'_, PyAny>>,
        alpha: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyHsgpHandle> {
        let xh = extract_design_2d_no_bool(x, "x")?;
        let xref = xh.as_mat_ref()?;
        let hk = parse_hsgp_kernel(kernel)?;
        let nb = extract_usize_or_vec(n_basis, "n_basis", 24)?;
        let bf = extract_f64_or_vec(boundary_factors, "boundary_factors", 1.5)?;
        let var_p = match variance.filter(|o| !o.is_none()) {
            Some(o) => extract_param(&self.inner, o)?,
            None => Param::Const(1.0),
        };
        let ls_params = match length_scales.filter(|o| !o.is_none()) {
            Some(o) => {
                if is_scalar_param_candidate(o) {
                    vec![extract_param(&self.inner, o)?]
                } else {
                    extract_param_seq(&self.inner, o)?
                }
            }
            None => vec![Param::Const(1.0)],
        };
        let alpha_p = match alpha.filter(|o| !o.is_none()) {
            Some(o) => Some(extract_param(&self.inner, o)?),
            None => None,
        };
        let spec = HsgpPriorSpec {
            kernel: hk,
            n_basis: nb,
            boundary_factors: bf,
            variance: var_p,
            length_scales: ls_params,
            alpha: alpha_p,
        };
        let handle = lock_builder(&self.inner)?
            .add_hsgp(name, xref, &spec)
            .map_err(so_err_to_py)?;
        Ok(PyHsgpHandle {
            inner: handle,
            builder: Arc::clone(&self.inner),
        })
    }

    /// Observe Gaussian data `y ~ Normal(intercept + f, sigma)` for an HSGP prior created by
    /// `add_hsgp`, using the fused O(M^2) sufficient-statistics likelihood.
    #[pyo3(signature = (name, hsgp, sigma, y, intercept = None))]
    fn observe_hsgp_normal(
        &self,
        name: &str,
        hsgp: &PyHsgpHandle,
        sigma: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        intercept: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if !Arc::ptr_eq(&self.inner, &hsgp.builder) {
            return Err(PyValueError::new_err(
                "HsgpHandle belongs to a different ModelBuilder instance",
            ));
        }
        let yh = extract_f64_vec_no_bool(y, "y")?;
        let sig_p = extract_param(&self.inner, sigma)?;
        let int_p = match intercept.filter(|o| !o.is_none()) {
            Some(o) => Some(extract_param(&self.inner, o)?),
            None => None,
        };
        let mut mb = lock_builder(&self.inner)?;
        let int_var = match int_p {
            Some(p) => Some(resolve_single_var!(mb, p)),
            None => None,
        };
        mb.observe_hsgp_normal(name, &hsgp.inner, int_var, sig_p, &yh)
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
    idata: Arc<InferenceData>,
}

impl PyInferenceData {
    fn from_idata(idata: InferenceData) -> Self {
        Self {
            idata: Arc::new(idata),
        }
    }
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

    /// Export posterior draws via the zero-copy Apache Arrow C Stream PyCapsule protocol.
    ///
    /// Emits columns `chain: int64`, `draw: int64`, and one `float64` column per parameter
    /// backed directly by `InferenceData`'s contiguous parameter-major storage.
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if let Some(req) = requested_schema
            && !req.is_none()
        {
            return Err(PyNotImplementedError::new_err(
                "InferenceData.__arrow_c_stream__ does not support requested_schema casting",
            ));
        }
        export_inference_data_arrow_stream(py, Arc::clone(&self.idata))
    }

    /// Materialize a zero-copy `pyarrow.Table` via `__arrow_c_stream__()`.
    ///
    /// Raises `ImportError` if `pyarrow` is not installed.
    fn to_arrow<'py>(slf: PyRef<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pa = py.import("pyarrow").map_err(|_| {
            PyImportError::new_err(
                "pyarrow is required for InferenceData.to_arrow(); install pyarrow or consume __arrow_c_stream__() directly",
            )
        })?;
        pa.getattr("table")?.call1((slf,))
    }

    /// Convert directly to an `arviz.InferenceData` populated from parameter-major posterior
    /// draws, sampler statistics, and optional pointwise log-likelihoods.
    ///
    /// Raises `ImportError` if `arviz` is not installed, or `ValueError` if any parameter is
    /// named `"chain"` or `"draw"` (which collides with reserved xarray/ArviZ coordinate dims).
    fn to_arviz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        for name in &self.idata.param_names {
            if name == "chain" || name == "draw" {
                return Err(PyValueError::new_err(format!(
                    "parameter name `{name}` collides with reserved ArviZ/xarray coordinate dimension `{name}`; rename the parameter or use `idata.posterior()` directly"
                )));
            }
        }
        let az = py.import("arviz").map_err(|_| {
            PyImportError::new_err("arviz is required for InferenceData.to_arviz(); install arviz")
        })?;
        let posterior = self.posterior(py)?;
        let ss = &self.idata.sample_stats;
        let sample_stats = PyDict::new(py);
        sample_stats.set_item("lp", vec_vec_f64_to_pyarray2(py, &ss.lp)?)?;
        sample_stats.set_item("energy", vec_vec_f64_to_pyarray2(py, &ss.energy)?)?;
        sample_stats.set_item("diverging", vec_vec_bool_to_pyarray2(py, &ss.diverging)?)?;
        sample_stats.set_item("tree_depth", vec_vec_usize_to_pyarray2(py, &ss.tree_depth)?)?;
        sample_stats.set_item("step_size", vec_vec_f64_to_pyarray2(py, &ss.step_size)?)?;
        sample_stats.set_item("accept_stat", vec_vec_f64_to_pyarray2(py, &ss.accept_stat)?)?;
        sample_stats.set_item("n_leapfrog", vec_vec_usize_to_pyarray2(py, &ss.n_leapfrog)?)?;

        let groups = PyDict::new(py);
        groups.set_item("posterior", posterior)?;
        groups.set_item("sample_stats", sample_stats)?;
        if let Some(ref ll) = self.idata.log_likelihood {
            let ll_dict = PyDict::new(py);
            ll_dict.set_item("y", vec3_f64_to_pyarray3(py, ll)?)?;
            groups.set_item("log_likelihood", ll_dict)?;
        }
        let from_dict = az.getattr("from_dict")?;
        // ArviZ >= 1.0 takes a single positional nested group dict (`from_dict(data)`) and returns
        // an xarray DataTree; ArviZ 0.x takes keyword group dicts (`from_dict(**groups)`).
        match from_dict.call1((&groups,)) {
            Ok(res) => Ok(res),
            Err(err) if err.is_instance_of::<PyTypeError>(py) => from_dict.call((), Some(&groups)),
            Err(err) => Err(err),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "InferenceData(n_chains={}, n_draws={}, n_params={})",
            self.idata.n_chains,
            self.idata.n_draws,
            self.idata.param_names.len()
        )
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
        Ok(PyInferenceData::from_idata(idata))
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
        Ok(PyInferenceData::from_idata(idata))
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
        Ok(PyInferenceData::from_idata(idata))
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
        Ok(PyInferenceData::from_idata(idata))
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
        Ok(PyInferenceData::from_idata(idata))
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
        Ok(PyInferenceData::from_idata(idata))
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
        out.set_item(
            "idata",
            Py::new(py, PyInferenceData::from_idata(res.draws))?,
        )?;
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
        advi_result_to_dict(py, res)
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
        pathfinder_result_to_dict(py, res)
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
        laplace_result_to_dict(py, res)
    }

    /// Evaluate the TMB-grade Sparse Marginal Laplace log-likelihood and exact implicit outer
    /// gradient at a fixed `theta` over the partition `(theta_indices, latent_indices)`.
    #[pyo3(signature = (
        theta,
        theta_indices,
        latent_indices,
        u_init = None,
        inner_max_iter = 50,
        inner_grad_tol = 1e-10,
        max_lm_damping = 1e12,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches SparseLaplaceConfig evaluation surface"
    )]
    fn eval_marginal_laplace<'py>(
        &self,
        py: Python<'py>,
        theta: &Bound<'py, PyAny>,
        theta_indices: &Bound<'py, PyAny>,
        latent_indices: &Bound<'py, PyAny>,
        u_init: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] inner_max_iter: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] inner_grad_tol: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_lm_damping: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let th = extract_f64_vec_no_bool(theta, "theta")?;
        let t_idx = extract_usize_vec_no_bool(theta_indices, "theta_indices")?;
        let u_idx = extract_usize_vec_no_bool(latent_indices, "latent_indices")?;
        let u0 = extract_opt_f64_vec_no_bool(u_init, "u_init")?;
        let cfg = SparseLaplaceConfig {
            inner_max_iter,
            inner_grad_tol,
            max_lm_damping,
            ..SparseLaplaceConfig::default()
        };
        let ev = py
            .detach(|| {
                so_bayes::eval_marginal_laplace(
                    self.model.joint_graph(),
                    &t_idx,
                    &u_idx,
                    &th,
                    u0.as_deref(),
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        sparse_laplace_eval_to_dict(py, ev)
    }

    /// Maximize the TMB-grade Sparse Marginal Laplace log-likelihood over `theta_indices`
    /// while integrating out `latent_indices`.
    #[pyo3(signature = (
        theta_indices,
        latent_indices,
        init_theta = None,
        init_u = None,
        inner_max_iter = 50,
        inner_grad_tol = 1e-10,
        outer_max_iter = 200,
        outer_grad_tol = 1e-6,
        compute_outer_hessian = true,
        fd_step = 1e-5,
        max_lm_damping = 1e12,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full SparseLaplaceConfig surface for Python callers"
    )]
    fn fit_marginal_laplace<'py>(
        &self,
        py: Python<'py>,
        theta_indices: &Bound<'py, PyAny>,
        latent_indices: &Bound<'py, PyAny>,
        init_theta: Option<&Bound<'py, PyAny>>,
        init_u: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] inner_max_iter: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] inner_grad_tol: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] outer_max_iter: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] outer_grad_tol: f64,
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_outer_hessian: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] fd_step: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_lm_damping: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let t_idx = extract_usize_vec_no_bool(theta_indices, "theta_indices")?;
        let u_idx = extract_usize_vec_no_bool(latent_indices, "latent_indices")?;
        let cfg = SparseLaplaceConfig {
            inner_max_iter,
            inner_grad_tol,
            outer_max_iter,
            outer_grad_tol,
            init_theta: extract_opt_f64_vec_no_bool(init_theta, "init_theta")?,
            init_u: extract_opt_f64_vec_no_bool(init_u, "init_u")?,
            compute_outer_hessian,
            fd_step,
            max_lm_damping,
        };
        let res = py
            .detach(|| {
                so_bayes::fit_marginal_laplace(self.model.joint_graph(), &t_idx, &u_idx, &cfg)
            })
            .map_err(so_err_to_py)?;
        sparse_laplace_result_to_dict(py, res)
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
// High-Level Bayesian Presets & Frozen Rich Result Handles
// ============================================================================

/// Frozen rich result handle returned by high-level Bayesian fits
/// (`bayesian_linear_regression`, `bayesian_logistic_regression`,
/// `fit_hierarchical_normal`, `fit_bayes_formula`).
#[pyclass(frozen, mapping, name = "BayesFitResult", module = "statoxide.bayes")]
struct PyBayesFitResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyBayesFitResult, "BayesFitResult");

/// Frozen rich result handle returned by `psis_loo`.
#[pyclass(frozen, mapping, name = "PsisLooResult", module = "statoxide.bayes")]
struct PyPsisLooResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyPsisLooResult, "PsisLooResult");

/// Frozen rich result handle returned by `psis_smooth_log_weights`.
#[pyclass(frozen, mapping, name = "PsisSmoothResult", module = "statoxide.bayes")]
struct PyPsisSmoothResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyPsisSmoothResult, "PsisSmoothResult");

/// Frozen rich result handle returned by `waic`.
#[pyclass(frozen, mapping, name = "WaicResult", module = "statoxide.bayes")]
struct PyWaicResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyWaicResult, "WaicResult");

/// Frozen rich result handle returned by `compare_models`.
#[pyclass(
    frozen,
    mapping,
    name = "ModelComparisonResult",
    module = "statoxide.bayes"
)]
struct PyModelComparisonResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyModelComparisonResult, "ModelComparisonResult");

/// Frozen rich result handle returned by `bayes_factor`.
#[pyclass(
    frozen,
    mapping,
    name = "BayesFactorResult",
    module = "statoxide.bayes"
)]
struct PyBayesFactorResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyBayesFactorResult, "BayesFactorResult");

/// Frozen rich result handle returned by `savage_dickey_bf`.
#[pyclass(
    frozen,
    mapping,
    name = "SavageDickeyResult",
    module = "statoxide.bayes"
)]
struct PySavageDickeyResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PySavageDickeyResult, "SavageDickeyResult");

/// Frozen rich result handle returned by `eval_marginal_laplace`.
#[pyclass(
    frozen,
    mapping,
    name = "MarginalLaplaceEvalResult",
    module = "statoxide.bayes"
)]
struct PyMarginalLaplaceEvalResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyMarginalLaplaceEvalResult, "MarginalLaplaceEvalResult");

/// Frozen rich result handle returned by `fit_marginal_laplace`.
#[pyclass(
    frozen,
    mapping,
    name = "MarginalLaplaceResult",
    module = "statoxide.bayes"
)]
struct PyMarginalLaplaceResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyMarginalLaplaceResult, "MarginalLaplaceResult");

/// Frozen rich result handle returned by `sbc_from_ranks` and `sbc_from_draws`.
#[pyclass(frozen, mapping, name = "SbcResult", module = "statoxide.bayes")]
struct PySbcResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PySbcResult, "SbcResult");

/// Frozen rich result handle returned by `loo_pit`, `loo_pit_continuous`,
/// `loo_pit_discrete`, and `loo_pit_discrete_cdf`.
#[pyclass(frozen, mapping, name = "LooPitResult", module = "statoxide.bayes")]
struct PyLooPitResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyLooPitResult, "LooPitResult");

/// Frozen rich result handle returned by `ess_adjusted_bh_test`.
#[pyclass(
    frozen,
    mapping,
    name = "BhCalibrationResult",
    module = "statoxide.bayes"
)]
struct PyBhCalibrationResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyBhCalibrationResult, "BhCalibrationResult");

/// Frozen rich result handle returned by GP objective/LML-and-gradient evaluators
/// (`exact_gp_lml_and_grad`, `quasiseparable_gp1d_lml_and_grad`, `sparse_gp_objective_and_grad`).
#[pyclass(
    frozen,
    mapping,
    name = "GpObjectiveGradResult",
    module = "statoxide.bayes"
)]
struct PyGpObjectiveGradResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyGpObjectiveGradResult, "GpObjectiveGradResult");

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
) -> PyResult<PyBayesFitResult> {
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
    Ok(PyBayesFitResult::from_dict(preset_result_to_dict(py, res)?))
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
) -> PyResult<PyBayesFitResult> {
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
    Ok(PyBayesFitResult::from_dict(preset_result_to_dict(py, res)?))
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
) -> PyResult<PyBayesFitResult> {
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
    Ok(PyBayesFitResult::from_dict(preset_result_to_dict(py, res)?))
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
fn psis_loo<'py>(py: Python<'py>, log_lik_3d: &Bound<'py, PyAny>) -> PyResult<PyPsisLooResult> {
    let ll = extract_3d_f64(log_lik_3d)?;
    let res = py
        .detach(|| so_bayes::psis_loo(&ll))
        .map_err(so_err_to_py)?;
    Ok(PyPsisLooResult::from_dict(psis_loo_to_dict(py, res)?))
}

/// Apply Pareto-Smoothed Importance Sampling (PSIS) tail smoothing to raw 1D log
/// importance weights, returning a frozen `PsisSmoothResult` (`smoothed_log_weights`, `pareto_k`).
#[pyfunction]
#[pyo3(signature = (log_weights, r_eff = 1.0))]
fn psis_smooth_log_weights<'py>(
    py: Python<'py>,
    log_weights: &Bound<'py, PyAny>,
    r_eff: f64,
) -> PyResult<PyPsisSmoothResult> {
    let lh = Array1F64::extract(log_weights)?;
    let ls = lh.as_slice()?;
    let (smoothed, pareto_k) = py
        .detach(|| so_bayes::psis_smooth_log_weights(ls, r_eff))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("smoothed_log_weights", vec_f64_to_pyarray1(py, smoothed))?;
    out.set_item("pareto_k", pareto_k)?;
    Ok(PyPsisSmoothResult::from_dict(out))
}

/// Compute WAIC directly on a 3D log-likelihood array `(n_chains, n_draws, n_obs)`.
#[pyfunction]
#[pyo3(signature = (log_lik_3d,))]
fn waic<'py>(py: Python<'py>, log_lik_3d: &Bound<'py, PyAny>) -> PyResult<PyWaicResult> {
    let ll = extract_3d_f64(log_lik_3d)?;
    let res = py.detach(|| so_bayes::waic(&ll)).map_err(so_err_to_py)?;
    Ok(PyWaicResult::from_dict(waic_to_dict(py, res)?))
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
) -> PyResult<PyModelComparisonResult> {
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
    Ok(PyModelComparisonResult::from_dict(out))
}

/// Compute the Bayes factor $\text{BF}_{10} = Z_1 / Z_0$ from two log marginal likelihoods.
#[pyfunction]
#[pyo3(signature = (log_z_1, log_z_0))]
fn bayes_factor<'py>(py: Python<'py>, log_z_1: f64, log_z_0: f64) -> PyResult<PyBayesFactorResult> {
    let res: BayesFactorResult = so_bayes::bayes_factor(log_z_1, log_z_0).map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("log_bf_10", res.log_bf_10)?;
    out.set_item("bf_10", res.bf_10)?;
    out.set_item("bf_01", res.bf_01)?;
    out.set_item("evidence", res.evidence)?;
    Ok(PyBayesFactorResult::from_dict(out))
}

/// Compute the Savage–Dickey density ratio Bayes factor comparing $H_0: \theta = \theta_0$.
#[pyfunction]
#[pyo3(signature = (posterior_1d, prior_density_at_null, null_value = 0.0))]
fn savage_dickey_bf<'py>(
    py: Python<'py>,
    posterior_1d: &Bound<'py, PyAny>,
    prior_density_at_null: f64,
    null_value: f64,
) -> PyResult<PySavageDickeyResult> {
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
    Ok(PySavageDickeyResult::from_dict(out))
}

// ============================================================================
// #[pyclass] BayesFormulaModel (brms / Bambi Formula PPL Frontend)
// ============================================================================

/// Compiled `brms`/`Bambi`-style Bayesian formula model with centered fixed effects,
/// auto-scaled weakly informative priors, and automatic non-centered `(1 + x | group)`
/// random effects.
#[pyclass(name = "BayesFormulaModel", module = "statoxide.bayes", frozen)]
struct PyBayesFormulaModel {
    inner: BayesFormulaModel,
}

#[pymethods]
impl PyBayesFormulaModel {
    /// Build a compiled `BayesFormulaModel` from a Wilkinson–Rogers formula and tabular data.
    #[new]
    #[pyo3(signature = (
        formula,
        data,
        family = "gaussian",
        missing = "raise",
        random_effects_param = "non_centered",
        center_predictors = true,
        scale_prior = "exponential",
        prior_scale_multiplier = 2.5,
        lkj_eta = 2.0,
        binomial_trials_col = None,
        binomial_trials = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full BayesFormulaConfig surface for Python callers"
    )]
    fn new(
        py: Python<'_>,
        formula: &str,
        data: &Bound<'_, PyAny>,
        family: &str,
        missing: &str,
        random_effects_param: &str,
        #[pyo3(from_py_with = extract_strict_bool_py)] center_predictors: bool,
        scale_prior: &str,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] prior_scale_multiplier: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] lkj_eta: f64,
        binomial_trials_col: Option<String>,
        binomial_trials: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let table = extract_table(py, data)?;
        let fam = parse_bayes_family(family)?;
        let cfg = BayesFormulaConfig {
            missing: parse_missing_policy(missing)?,
            random_effects_param: parse_random_effects_param(random_effects_param)?,
            center_predictors,
            scale_prior: parse_auto_scale_prior(scale_prior)?,
            prior_scale_multiplier,
            lkj_eta,
            binomial_trials_col,
            binomial_trials: extract_opt_f64_vec_no_bool(binomial_trials, "binomial_trials")?,
        };
        let inner = py
            .detach(|| BayesFormulaModel::from_formula(formula, &table.as_view(), fam, &cfg))
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn family(&self) -> &'static str {
        bayes_family_label(self.inner.family())
    }

    #[getter]
    fn random_effects_param(&self) -> &'static str {
        random_effects_param_label(self.inner.random_effects_param())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }

    #[getter]
    fn kept_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.kept_rows().to_vec())
    }

    #[getter]
    fn response<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.response().to_vec())
    }

    #[getter]
    fn binomial_trials<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
        match self.inner.binomial_trials() {
            Some(ts) => {
                let mut out = Vec::with_capacity(ts.len());
                for &v in ts {
                    out.push(i64::try_from(v).map_err(|_| {
                        PyValueError::new_err(format!("binomial trial count {v} exceeds i64::MAX"))
                    })?);
                }
                Ok(Some(PyArray1::from_vec(py, out)))
            }
            None => Ok(None),
        }
    }

    #[getter]
    fn has_intercept(&self) -> bool {
        self.inner.has_intercept()
    }

    #[getter]
    fn centered_predictors(&self) -> bool {
        self.inner.centered_predictors()
    }

    #[getter]
    fn fixed_effect_names(&self) -> Vec<String> {
        self.inner.fixed_effect_names().to_vec()
    }

    #[getter]
    fn predictor_means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.predictor_means().to_vec())
    }

    #[getter]
    fn predictor_sds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.predictor_sds().to_vec())
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.compiled().param_names().to_vec()
    }

    #[getter]
    fn unconstrained_names(&self) -> Vec<String> {
        self.inner.compiled().unconstrained_names().to_vec()
    }

    #[getter]
    fn unconstrained_dim(&self) -> usize {
        self.inner.compiled().unconstrained_dim()
    }

    #[getter]
    fn theta_indices(&self) -> Vec<usize> {
        self.inner.theta_indices().to_vec()
    }

    #[getter]
    fn u_indices(&self) -> Vec<usize> {
        self.inner.u_indices().to_vec()
    }

    #[getter]
    fn random_effect_blocks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for blk in self.inner.random_effect_blocks() {
            let d = PyDict::new(py);
            d.set_item("group_name", &blk.group_name)?;
            d.set_item("group_levels", &blk.group_levels)?;
            d.set_item("col_names", &blk.col_names)?;
            d.set_item("correlated", blk.correlated)?;
            d.set_item("u_indices", &blk.u_indices)?;
            d.set_item("hyper_indices", &blk.hyper_indices)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Return a cloned `CompiledModel` handle for low-level graph/inference access.
    fn compiled(&self) -> PyCompiledModel {
        PyCompiledModel {
            model: self.inner.compiled().clone(),
        }
    }

    /// Sample from the formula model posterior using dynamic multinomial NUTS.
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
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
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
            .detach(|| self.inner.sample_nuts(&cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData::from_idata(idata))
    }

    /// Sample from the formula model posterior using WALNUTS.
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
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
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
            .detach(|| self.inner.sample_walnuts(&cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData::from_idata(idata))
    }

    /// Sample from the formula model posterior using MCLMC.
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
        #[pyo3(from_py_with = extract_strict_bool_py)] adapt_mass_matrix: bool,
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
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
            .detach(|| self.inner.sample_mclmc(&cfg))
            .map_err(so_err_to_py)?;
        Ok(PyInferenceData::from_idata(idata))
    }

    /// Fit dense MAP + Laplace approximation on the formula model.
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
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] grad_tol: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] min_eig: f64,
        init: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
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
        let res = py
            .detach(|| self.inner.fit_laplace(&cfg))
            .map_err(so_err_to_py)?;
        laplace_result_to_dict(py, res)
    }

    /// Fit ADVI on the formula model.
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
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_iter: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_mc_samples: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] lr: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_grad_norm: f64,
        init: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cfg = AdviConfig {
            mode: parse_advi_mode(mode)?,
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
        let res = py
            .detach(|| self.inner.fit_advi(&cfg))
            .map_err(so_err_to_py)?;
        advi_result_to_dict(py, res)
    }

    /// Fit Pathfinder on the formula model.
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
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_paths: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] history_size: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] elbo_draws: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] draws_per_path: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] grad_tol: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
        init: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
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
        let res = py
            .detach(|| self.inner.fit_pathfinder(&cfg))
            .map_err(so_err_to_py)?;
        pathfinder_result_to_dict(py, res)
    }

    /// Evaluate TMB-grade Sparse Marginal Laplace at `theta` using the model's `(theta_indices, u_indices)`.
    #[pyo3(signature = (
        theta,
        theta_indices = None,
        latent_indices = None,
        u_init = None,
        inner_max_iter = 50,
        inner_grad_tol = 1e-10,
        max_lm_damping = 1e12,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches SparseLaplaceConfig evaluation surface"
    )]
    fn eval_marginal_laplace<'py>(
        &self,
        py: Python<'py>,
        theta: &Bound<'py, PyAny>,
        theta_indices: Option<&Bound<'py, PyAny>>,
        latent_indices: Option<&Bound<'py, PyAny>>,
        u_init: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] inner_max_iter: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] inner_grad_tol: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_lm_damping: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let th = extract_f64_vec_no_bool(theta, "theta")?;
        let t_idx = match theta_indices {
            Some(o) if !o.is_none() => extract_usize_vec_no_bool(o, "theta_indices")?,
            _ => self.inner.theta_indices().to_vec(),
        };
        let u_idx = match latent_indices {
            Some(o) if !o.is_none() => extract_usize_vec_no_bool(o, "latent_indices")?,
            _ => self.inner.u_indices().to_vec(),
        };
        let u0 = extract_opt_f64_vec_no_bool(u_init, "u_init")?;
        let cfg = SparseLaplaceConfig {
            inner_max_iter,
            inner_grad_tol,
            max_lm_damping,
            ..SparseLaplaceConfig::default()
        };
        let ev = py
            .detach(|| {
                so_bayes::eval_marginal_laplace(
                    self.inner.compiled().joint_graph(),
                    &t_idx,
                    &u_idx,
                    &th,
                    u0.as_deref(),
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        sparse_laplace_eval_to_dict(py, ev)
    }

    /// Maximize TMB-grade Sparse Marginal Laplace using the model's `(theta_indices, u_indices)`.
    #[pyo3(signature = (
        theta_indices = None,
        latent_indices = None,
        init_theta = None,
        init_u = None,
        inner_max_iter = 50,
        inner_grad_tol = 1e-10,
        outer_max_iter = 200,
        outer_grad_tol = 1e-6,
        compute_outer_hessian = true,
        fd_step = 1e-5,
        max_lm_damping = 1e12,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full SparseLaplaceConfig surface for Python callers"
    )]
    fn fit_marginal_laplace<'py>(
        &self,
        py: Python<'py>,
        theta_indices: Option<&Bound<'py, PyAny>>,
        latent_indices: Option<&Bound<'py, PyAny>>,
        init_theta: Option<&Bound<'py, PyAny>>,
        init_u: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] inner_max_iter: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] inner_grad_tol: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] outer_max_iter: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] outer_grad_tol: f64,
        #[pyo3(from_py_with = extract_strict_bool_py)] compute_outer_hessian: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] fd_step: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] max_lm_damping: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let t_idx = match theta_indices {
            Some(o) if !o.is_none() => extract_usize_vec_no_bool(o, "theta_indices")?,
            _ => self.inner.theta_indices().to_vec(),
        };
        let u_idx = match latent_indices {
            Some(o) if !o.is_none() => extract_usize_vec_no_bool(o, "latent_indices")?,
            _ => self.inner.u_indices().to_vec(),
        };
        let cfg = SparseLaplaceConfig {
            inner_max_iter,
            inner_grad_tol,
            outer_max_iter,
            outer_grad_tol,
            init_theta: extract_opt_f64_vec_no_bool(init_theta, "init_theta")?,
            init_u: extract_opt_f64_vec_no_bool(init_u, "init_u")?,
            compute_outer_hessian,
            fd_step,
            max_lm_damping,
        };
        let res = py
            .detach(|| {
                so_bayes::fit_marginal_laplace(
                    self.inner.compiled().joint_graph(),
                    &t_idx,
                    &u_idx,
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        sparse_laplace_result_to_dict(py, res)
    }

    /// Evaluate exact pointwise observation log-likelihoods `(n_chains, n_draws, n_obs)`.
    #[pyo3(signature = (idata,))]
    fn eval_pointwise_log_lik<'py>(
        &self,
        py: Python<'py>,
        idata: &Bound<'py, PyInferenceData>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let draws = &idata.get().idata.unconstrained_draws;
        let ll = py
            .detach(|| self.inner.eval_pointwise_log_lik(draws))
            .map_err(so_err_to_py)?;
        vec3_f64_to_pyarray3(py, &ll)
    }

    /// Draw posterior predictive outcomes `(n_chains, n_draws, n_obs)` across all 6 families.
    #[pyo3(signature = (idata, seed = 42))]
    fn sample_posterior_predictive<'py>(
        &self,
        py: Python<'py>,
        idata: &Bound<'py, PyInferenceData>,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let draws = &idata.get().idata.unconstrained_draws;
        let y_rep = py
            .detach(|| self.inner.sample_posterior_predictive(draws, seed))
            .map_err(so_err_to_py)?;
        vec3_f64_to_pyarray3(py, &y_rep)
    }
}

// ============================================================================
// Module-Level Sparse Laplace, Formula PPL & Calibration Entrypoints
// ============================================================================

/// Evaluate the TMB-grade Sparse Marginal Laplace log-likelihood and exact implicit outer
/// gradient at `theta` on a `CompiledModel` or `BayesFormulaModel`.
#[pyfunction]
#[pyo3(signature = (
    model,
    theta,
    theta_indices = None,
    latent_indices = None,
    u_init = None,
    inner_max_iter = 50,
    inner_grad_tol = 1e-10,
    max_lm_damping = 1e12,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SparseLaplaceConfig evaluation surface"
)]
fn eval_marginal_laplace<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    theta: &Bound<'py, PyAny>,
    theta_indices: Option<&Bound<'py, PyAny>>,
    latent_indices: Option<&Bound<'py, PyAny>>,
    u_init: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] inner_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] inner_grad_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] max_lm_damping: f64,
) -> PyResult<PyMarginalLaplaceEvalResult> {
    if let Ok(fm) = model.cast::<PyBayesFormulaModel>() {
        let out = fm.get().eval_marginal_laplace(
            py,
            theta,
            theta_indices,
            latent_indices,
            u_init,
            inner_max_iter,
            inner_grad_tol,
            max_lm_damping,
        )?;
        return Ok(PyMarginalLaplaceEvalResult::from_dict(out));
    }
    if let Ok(cm) = model.cast::<PyCompiledModel>() {
        let t_obj = theta_indices.filter(|o| !o.is_none()).ok_or_else(|| {
            PyValueError::new_err(
                "theta_indices is required when calling eval_marginal_laplace on CompiledModel",
            )
        })?;
        let u_obj = latent_indices.filter(|o| !o.is_none()).ok_or_else(|| {
            PyValueError::new_err(
                "latent_indices is required when calling eval_marginal_laplace on CompiledModel",
            )
        })?;
        let out = cm.get().eval_marginal_laplace(
            py,
            theta,
            t_obj,
            u_obj,
            u_init,
            inner_max_iter,
            inner_grad_tol,
            max_lm_damping,
        )?;
        return Ok(PyMarginalLaplaceEvalResult::from_dict(out));
    }
    Err(PyTypeError::new_err(
        "model must be a CompiledModel or BayesFormulaModel",
    ))
}

/// Maximize the TMB-grade Sparse Marginal Laplace log-likelihood over `theta_indices`
/// while integrating out `latent_indices` on a `CompiledModel` or `BayesFormulaModel`.
#[pyfunction]
#[pyo3(signature = (
    model,
    theta_indices = None,
    latent_indices = None,
    init_theta = None,
    init_u = None,
    inner_max_iter = 50,
    inner_grad_tol = 1e-10,
    outer_max_iter = 200,
    outer_grad_tol = 1e-6,
    compute_outer_hessian = true,
    fd_step = 1e-5,
    max_lm_damping = 1e12,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SparseLaplaceConfig surface for Python callers"
)]
fn fit_marginal_laplace<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    theta_indices: Option<&Bound<'py, PyAny>>,
    latent_indices: Option<&Bound<'py, PyAny>>,
    init_theta: Option<&Bound<'py, PyAny>>,
    init_u: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] inner_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] inner_grad_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] outer_max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] outer_grad_tol: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] compute_outer_hessian: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fd_step: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] max_lm_damping: f64,
) -> PyResult<PyMarginalLaplaceResult> {
    if let Ok(fm) = model.cast::<PyBayesFormulaModel>() {
        let out = fm.get().fit_marginal_laplace(
            py,
            theta_indices,
            latent_indices,
            init_theta,
            init_u,
            inner_max_iter,
            inner_grad_tol,
            outer_max_iter,
            outer_grad_tol,
            compute_outer_hessian,
            fd_step,
            max_lm_damping,
        )?;
        return Ok(PyMarginalLaplaceResult::from_dict(out));
    }
    if let Ok(cm) = model.cast::<PyCompiledModel>() {
        let t_obj = theta_indices.filter(|o| !o.is_none()).ok_or_else(|| {
            PyValueError::new_err(
                "theta_indices is required when calling fit_marginal_laplace on CompiledModel",
            )
        })?;
        let u_obj = latent_indices.filter(|o| !o.is_none()).ok_or_else(|| {
            PyValueError::new_err(
                "latent_indices is required when calling fit_marginal_laplace on CompiledModel",
            )
        })?;
        let out = cm.get().fit_marginal_laplace(
            py,
            t_obj,
            u_obj,
            init_theta,
            init_u,
            inner_max_iter,
            inner_grad_tol,
            outer_max_iter,
            outer_grad_tol,
            compute_outer_hessian,
            fd_step,
            max_lm_damping,
        )?;
        return Ok(PyMarginalLaplaceResult::from_dict(out));
    }
    Err(PyTypeError::new_err(
        "model must be a CompiledModel or BayesFormulaModel",
    ))
}

/// Build and fit a `BayesFormulaModel` in one ergonomic call (`method="nuts" | "walnuts" | "mclmc" | "laplace" | "marginal_laplace" | "advi" | "pathfinder"`).
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    family = "gaussian",
    method = "nuts",
    missing = "raise",
    random_effects_param = "non_centered",
    center_predictors = true,
    scale_prior = "exponential",
    prior_scale_multiplier = 2.5,
    lkj_eta = 2.0,
    binomial_trials_col = None,
    binomial_trials = None,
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
    reason = "matches ergonomic formula + sampler convenience entrypoint"
)]
fn fit_bayes_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    family: &str,
    method: &str,
    missing: &str,
    random_effects_param: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] center_predictors: bool,
    scale_prior: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] prior_scale_multiplier: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] lkj_eta: f64,
    binomial_trials_col: Option<String>,
    binomial_trials: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
    mass_matrix: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hdi_prob: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
) -> PyResult<PyBayesFitResult> {
    let parsed_mass_matrix = parse_mass_matrix(mass_matrix, max_rank)?;
    if !hdi_prob.is_finite() || !(0.0 < hdi_prob && hdi_prob < 1.0) {
        return Err(PyValueError::new_err(format!(
            "hdi_prob must lie strictly in (0, 1), got {hdi_prob}"
        )));
    }
    let fm = PyBayesFormulaModel::new(
        py,
        formula,
        data,
        family,
        missing,
        random_effects_param,
        center_predictors,
        scale_prior,
        prior_scale_multiplier,
        lkj_eta,
        binomial_trials_col,
        binomial_trials,
    )?;
    let out = PyDict::new(py);
    let method_lower = method.to_ascii_lowercase();
    match method_lower.as_str() {
        "nuts" | "walnuts" | "mclmc" => {
            let idata = match method_lower.as_str() {
                "nuts" => {
                    let cfg = NutsConfig {
                        n_chains,
                        n_warmup,
                        n_draws,
                        target_accept,
                        max_treedepth,
                        mass_matrix: parsed_mass_matrix,
                        compute_log_lik: true,
                        seed,
                        ..NutsConfig::default()
                    };
                    py.detach(|| fm.inner.sample_nuts(&cfg))
                        .map_err(so_err_to_py)?
                }
                "walnuts" => {
                    let cfg = WalnutsConfig {
                        n_chains,
                        n_warmup,
                        n_draws,
                        target_accept,
                        max_treedepth,
                        mass_matrix: parsed_mass_matrix,
                        compute_log_lik: true,
                        seed,
                        ..WalnutsConfig::default()
                    };
                    py.detach(|| fm.inner.sample_walnuts(&cfg))
                        .map_err(so_err_to_py)?
                }
                _ => {
                    let cfg = MclmcConfig {
                        n_chains,
                        n_warmup,
                        n_draws,
                        compute_log_lik: true,
                        seed,
                        ..MclmcConfig::default()
                    };
                    py.detach(|| fm.inner.sample_mclmc(&cfg))
                        .map_err(so_err_to_py)?
                }
            };
            let summ = py
                .detach(|| so_bayes::summarize(&idata, hdi_prob))
                .map_err(so_err_to_py)?;
            let loo = match idata.log_likelihood.as_ref() {
                Some(ll) => Some(py.detach(|| so_bayes::psis_loo(ll)).map_err(so_err_to_py)?),
                None => None,
            };
            let waic_res = match idata.log_likelihood.as_ref() {
                Some(ll) => Some(py.detach(|| so_bayes::waic(ll)).map_err(so_err_to_py)?),
                None => None,
            };
            out.set_item("model", Py::new(py, fm)?)?;
            out.set_item("idata", Py::new(py, PyInferenceData::from_idata(idata))?)?;
            out.set_item("summary", summary_rows_to_pylist(py, summ.params)?)?;
            match loo {
                Some(r) => out.set_item("psis_loo", psis_loo_to_dict(py, r)?)?,
                None => out.set_item("psis_loo", py.None())?,
            }
            match waic_res {
                Some(r) => out.set_item("waic", waic_to_dict(py, r)?)?,
                None => out.set_item("waic", py.None())?,
            }
            out.set_item("n_divergences", summ.n_divergences)?;
            out.set_item("bfmi", vec_f64_to_pyarray1(py, summ.bfmi))?;
        }
        "laplace" => {
            let cfg = LaplaceConfig {
                n_draws,
                seed,
                ..LaplaceConfig::default()
            };
            let res = py
                .detach(|| fm.inner.fit_laplace(&cfg))
                .map_err(so_err_to_py)?;
            let d = laplace_result_to_dict(py, res)?;
            d.set_item("model", Py::new(py, fm)?)?;
            return Ok(PyBayesFitResult::from_dict(d));
        }
        "marginal_laplace" | "sparse_laplace" => {
            let t_idx = fm.inner.theta_indices().to_vec();
            let u_idx = fm.inner.u_indices().to_vec();
            let cfg = SparseLaplaceConfig::default();
            let res = py
                .detach(|| {
                    so_bayes::fit_marginal_laplace(
                        fm.inner.compiled().joint_graph(),
                        &t_idx,
                        &u_idx,
                        &cfg,
                    )
                })
                .map_err(so_err_to_py)?;
            let d = sparse_laplace_result_to_dict(py, res)?;
            d.set_item("model", Py::new(py, fm)?)?;
            return Ok(PyBayesFitResult::from_dict(d));
        }
        "advi" => {
            let cfg = AdviConfig {
                n_draws,
                seed,
                ..AdviConfig::default()
            };
            let res = py
                .detach(|| fm.inner.fit_advi(&cfg))
                .map_err(so_err_to_py)?;
            let d = advi_result_to_dict(py, res)?;
            d.set_item("model", Py::new(py, fm)?)?;
            return Ok(PyBayesFitResult::from_dict(d));
        }
        "pathfinder" => {
            let cfg = PathfinderConfig {
                n_draws,
                seed,
                ..PathfinderConfig::default()
            };
            let res = py
                .detach(|| fm.inner.fit_pathfinder(&cfg))
                .map_err(so_err_to_py)?;
            let d = pathfinder_result_to_dict(py, res)?;
            d.set_item("model", Py::new(py, fm)?)?;
            return Ok(PyBayesFitResult::from_dict(d));
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid fit_bayes_formula method `{other}` (expected 'nuts', 'walnuts', 'mclmc', 'laplace', 'marginal_laplace', 'advi', or 'pathfinder')"
            )));
        }
    }
    Ok(PyBayesFitResult::from_dict(out))
}

/// Evaluate Simulation-Based Calibration directly from precomputed ranks `(n_sims, n_params)`.
#[pyfunction]
#[pyo3(signature = (ranks, max_rank, param_names = None, alpha = 0.05, max_eval_bins = 64))]
fn sbc_from_ranks<'py>(
    py: Python<'py>,
    ranks: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_rank: usize,
    param_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_eval_bins: usize,
) -> PyResult<PySbcResult> {
    let ranks_2d = extract_2d_usize_no_bool(ranks, "ranks")?;
    let cfg = SbcConfig {
        alpha,
        max_eval_bins,
        ..SbcConfig::default()
    };
    let res = py
        .detach(|| so_bayes::sbc_from_ranks(&ranks_2d, max_rank, param_names, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySbcResult::from_dict(sbc_result_to_dict(py, res)?))
}

/// Evaluate Simulation-Based Calibration from prior draws `(n_sims, n_params)` and
/// posterior draws `(n_sims, n_post_draws, n_params)` with deterministic tie-breaking.
#[pyfunction]
#[pyo3(signature = (
    prior_draws,
    posterior_draws,
    param_names = None,
    n_post_draws = None,
    alpha = 0.05,
    max_eval_bins = 64,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SbcConfig surface for Python callers"
)]
fn sbc_from_draws<'py>(
    py: Python<'py>,
    prior_draws: &Bound<'py, PyAny>,
    posterior_draws: &Bound<'py, PyAny>,
    param_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_post_draws: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_eval_bins: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySbcResult> {
    let prior_2d = extract_2d_f64_no_bool(prior_draws, "prior_draws")?;
    let post_3d = extract_3d_f64_no_bool(posterior_draws, "posterior_draws", true)?;
    let cfg = SbcConfig {
        n_post_draws,
        alpha,
        max_eval_bins,
        seed,
        ..SbcConfig::default()
    };
    let res = py
        .detach(|| so_bayes::sbc_from_draws(&prior_2d, &post_3d, param_names, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySbcResult::from_dict(sbc_result_to_dict(py, res)?))
}

/// Compute PSIS-LOO Probability Integral Transform diagnostics (continuous or randomized discrete).
#[pyfunction]
#[pyo3(signature = (
    y,
    y_rep,
    log_lik,
    discrete = false,
    alpha = 0.05,
    max_eval_bins = 64,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full LooPitConfig surface for Python callers"
)]
fn loo_pit<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    y_rep: &Bound<'py, PyAny>,
    log_lik: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_strict_bool_py)] discrete: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_eval_bins: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyLooPitResult> {
    let y_vec = extract_f64_vec_no_bool(y, "y")?;
    let y_rep_3d = extract_3d_f64_no_bool(y_rep, "y_rep", false)?;
    let ll_3d = extract_3d_f64_no_bool(log_lik, "log_lik", false)?;
    let cfg = LooPitConfig {
        discrete,
        alpha,
        max_eval_bins,
        seed,
    };
    let res = py
        .detach(|| so_bayes::loo_pit(&y_vec, &y_rep_3d, &ll_3d, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyLooPitResult::from_dict(loo_pit_result_to_dict(py, res)?))
}

/// Compute continuous-outcome PSIS-LOO PIT diagnostics (Gabry et al. 2019).
#[pyfunction]
#[pyo3(signature = (y, y_rep, log_lik, alpha = 0.05))]
fn loo_pit_continuous<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    y_rep: &Bound<'py, PyAny>,
    log_lik: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyLooPitResult> {
    let y_vec = extract_f64_vec_no_bool(y, "y")?;
    let y_rep_3d = extract_3d_f64_no_bool(y_rep, "y_rep", false)?;
    let ll_3d = extract_3d_f64_no_bool(log_lik, "log_lik", false)?;
    let res = py
        .detach(|| so_bayes::loo_pit_continuous(&y_vec, &y_rep_3d, &ll_3d, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyLooPitResult::from_dict(loo_pit_result_to_dict(py, res)?))
}

/// Compute randomized discrete-outcome PSIS-LOO PIT diagnostics (Czado–Gneiting–Held 2009).
#[pyfunction]
#[pyo3(signature = (y, y_rep, log_lik, seed = 42, alpha = 0.05))]
fn loo_pit_discrete<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    y_rep: &Bound<'py, PyAny>,
    log_lik: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyLooPitResult> {
    let y_vec = extract_f64_vec_no_bool(y, "y")?;
    let y_rep_3d = extract_3d_f64_no_bool(y_rep, "y_rep", false)?;
    let ll_3d = extract_3d_f64_no_bool(log_lik, "log_lik", false)?;
    let res = py
        .detach(|| so_bayes::loo_pit_discrete(&y_vec, &y_rep_3d, &ll_3d, seed, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyLooPitResult::from_dict(loo_pit_result_to_dict(py, res)?))
}

/// Compute exact analytical-CDF randomized discrete PSIS-LOO PIT diagnostics.
#[pyfunction]
#[pyo3(signature = (cdf_lower, cdf_upper, log_lik, seed = 42, alpha = 0.05))]
fn loo_pit_discrete_cdf<'py>(
    py: Python<'py>,
    cdf_lower: &Bound<'py, PyAny>,
    cdf_upper: &Bound<'py, PyAny>,
    log_lik: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyLooPitResult> {
    let lo_3d = extract_3d_f64_no_bool(cdf_lower, "cdf_lower", false)?;
    let hi_3d = extract_3d_f64_no_bool(cdf_upper, "cdf_upper", false)?;
    let ll_3d = extract_3d_f64_no_bool(log_lik, "log_lik", false)?;
    let res = py
        .detach(|| so_bayes::loo_pit_discrete_cdf(&lo_3d, &hi_3d, &ll_3d, seed, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyLooPitResult::from_dict(loo_pit_result_to_dict(py, res)?))
}

fn extract_reference_moments_entry(
    name: String,
    val: &Bound<'_, PyAny>,
) -> PyResult<ReferenceMoments> {
    if let Ok(d) = val.cast::<PyDict>() {
        let mean_obj = d.get_item("mean")?.ok_or_else(|| {
            PyValueError::new_err(format!(
                "reference entry `{name}` missing required key `mean`"
            ))
        })?;
        let sd_obj = d.get_item("sd")?.ok_or_else(|| {
            PyValueError::new_err(format!(
                "reference entry `{name}` missing required key `sd`"
            ))
        })?;
        let mean = extract_f64_no_bool_py(&mean_obj)?;
        let sd = extract_f64_no_bool_py(&sd_obj)?;
        let mut rm = ReferenceMoments::exact(name, mean, sd).map_err(so_err_to_py)?;
        if let Some(m_mcse) = d.get_item("mean_mcse")?
            && !m_mcse.is_none()
        {
            rm.mean_mcse = extract_f64_no_bool_py(&m_mcse)?;
        }
        if let Some(m2_mcse) = d.get_item("second_moment_mcse")?
            && !m2_mcse.is_none()
        {
            rm.second_moment_mcse = extract_f64_no_bool_py(&m2_mcse)?;
        }
        return Ok(rm);
    }
    let items: Vec<Bound<'_, PyAny>> = val
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "reference entry for `{name}` must be a (mean, sd) tuple or dict"
            ))
        })?
        .collect::<PyResult<_>>()?;
    if items.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "reference entry for `{name}` must have 2 elements (mean, sd), got {}",
            items.len()
        )));
    }
    let mean = extract_f64_no_bool_py(&items[0])?;
    let sd = extract_f64_no_bool_py(&items[1])?;
    ReferenceMoments::exact(name, mean, sd).map_err(so_err_to_py)
}

/// Run the ESS-adjusted Benjamini–Hochberg calibration test (`posteriordb` protocol)
/// comparing candidate `InferenceData` against analytical reference moments or a reference
/// `InferenceData` across posterior means and second moments with anti-inflation R-hat/ESS floors.
#[pyfunction]
#[pyo3(signature = (
    idata,
    reference,
    q = 0.001,
    max_r_hat = 1.05,
    min_ess = 100.0,
    param_names = None,
))]
fn ess_adjusted_bh_test<'py>(
    py: Python<'py>,
    idata: &Bound<'py, PyInferenceData>,
    reference: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] q: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] max_r_hat: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] min_ess: f64,
    param_names: Option<Vec<String>>,
) -> PyResult<PyBhCalibrationResult> {
    let cfg = BhCalibrationConfig {
        q,
        max_r_hat,
        min_ess,
    };
    let cand = &idata.get().idata;
    if let Ok(ref_idata) = reference.cast::<PyInferenceData>() {
        let ref_inner = &ref_idata.get().idata;
        let res = py
            .detach(|| {
                let name_refs: Option<Vec<&str>> = param_names
                    .as_ref()
                    .map(|ns| ns.iter().map(String::as_str).collect());
                so_bayes::ess_adjusted_bh_test_from_draws(
                    cand,
                    ref_inner,
                    name_refs.as_deref(),
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        return Ok(PyBhCalibrationResult::from_dict(
            bh_calibration_result_to_dict(py, res)?,
        ));
    }

    let mut refs = Vec::new();
    if let Ok(dict) = reference.cast::<PyDict>() {
        for (k, v) in dict.iter() {
            let name = k.extract::<String>()?;
            if let Some(ref filter) = param_names
                && !filter.iter().any(|n| n == &name)
            {
                continue;
            }
            refs.push(extract_reference_moments_entry(name, &v)?);
        }
    } else {
        let iter = reference.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "reference must be an InferenceData, dict[str, (mean, sd) | dict], or sequence of dicts",
            )
        })?;
        for item in iter {
            let elem = item?;
            let d = elem.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err(
                    "each reference sequence entry must be a dict with keys 'name', 'mean', 'sd'",
                )
            })?;
            let name_obj = d.get_item("name")?.ok_or_else(|| {
                PyValueError::new_err("reference dict missing required key `name`")
            })?;
            let name = name_obj.extract::<String>()?;
            if let Some(ref filter) = param_names
                && !filter.iter().any(|n| n == &name)
            {
                continue;
            }
            refs.push(extract_reference_moments_entry(name, &elem)?);
        }
    }
    let res = py
        .detach(|| so_bayes::ess_adjusted_bh_test(cand, &refs, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyBhCalibrationResult::from_dict(
        bh_calibration_result_to_dict(py, res)?,
    ))
}

// ============================================================================
// Wave C2: Composable Gaussian Process Engine (`GpKernel`, `ExactGp`, `Hsgp`,
//          `QuasiseparableGp1d`, `SparseGp`)
// ============================================================================

fn parse_ard_base_kernel(name: &str, alpha: f64) -> PyResult<ArdBaseKernel> {
    match name.to_ascii_lowercase().as_str() {
        "rbf" | "se" | "squared_exponential" => Ok(ArdBaseKernel::Rbf),
        "matern12" | "matern_12" | "exp" => Ok(ArdBaseKernel::Matern12),
        "matern32" | "matern_32" => Ok(ArdBaseKernel::Matern32),
        "matern52" | "matern_52" => Ok(ArdBaseKernel::Matern52),
        "rational_quadratic" | "rational-quadratic" | "rq" => {
            Ok(ArdBaseKernel::RationalQuadratic { alpha })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid ARD base kernel `{other}` (expected 'rbf', 'matern12', 'matern32', 'matern52', or 'rational_quadratic')"
        ))),
    }
}

fn parse_hsgp_kernel(name: &str) -> PyResult<HsgpKernel> {
    match name.to_ascii_lowercase().as_str() {
        "rbf" | "se" | "squared_exponential" => Ok(HsgpKernel::Rbf),
        "matern12" | "matern_12" | "exp" => Ok(HsgpKernel::Matern12),
        "matern32" | "matern_32" => Ok(HsgpKernel::Matern32),
        "matern52" | "matern_52" => Ok(HsgpKernel::Matern52),
        "rational_quadratic" | "rational-quadratic" | "rq" => Ok(HsgpKernel::RationalQuadratic),
        other => Err(PyValueError::new_err(format!(
            "invalid HSGP kernel `{other}` (expected 'rbf', 'matern12', 'matern32', 'matern52', or 'rational_quadratic')"
        ))),
    }
}

fn hsgp_kernel_label(k: HsgpKernel) -> &'static str {
    match k {
        HsgpKernel::Rbf => "rbf",
        HsgpKernel::Matern12 => "matern12",
        HsgpKernel::Matern32 => "matern32",
        HsgpKernel::Matern52 => "matern52",
        HsgpKernel::RationalQuadratic => "rational_quadratic",
    }
}

fn parse_sparse_gp_method(name: &str) -> PyResult<SparseGpMethod> {
    match name.to_ascii_lowercase().as_str() {
        "vfe" | "titsias" => Ok(SparseGpMethod::Vfe),
        "dtc" | "seeger" => Ok(SparseGpMethod::Dtc),
        "fitc" | "snelson" => Ok(SparseGpMethod::Fitc),
        other => Err(PyValueError::new_err(format!(
            "invalid SparseGp method `{other}` (expected 'vfe', 'dtc', or 'fitc')"
        ))),
    }
}

fn sparse_gp_method_label(m: SparseGpMethod) -> &'static str {
    match m {
        SparseGpMethod::Vfe => "vfe",
        SparseGpMethod::Dtc => "dtc",
        SparseGpMethod::Fitc => "fitc",
    }
}

fn extract_usize_or_vec(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
    default_val: usize,
) -> PyResult<Vec<usize>> {
    let Some(o) = obj.filter(|v| !v.is_none()) else {
        return Ok(vec![default_val]);
    };
    if let Ok(single) = extract_usize_no_bool_py(o) {
        return Ok(vec![single]);
    }
    extract_usize_vec_no_bool(o, name)
}

fn extract_f64_or_vec(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
    default_val: f64,
) -> PyResult<Vec<f64>> {
    let Some(o) = obj.filter(|v| !v.is_none()) else {
        return Ok(vec![default_val]);
    };
    if let Ok(single) = extract_f64_no_bool_py(o) {
        return Ok(vec![single]);
    }
    extract_f64_vec_no_bool(o, name)
}

fn extract_f64_bounds_pair(obj: Option<&Bound<'_, PyAny>>) -> PyResult<(f64, f64)> {
    let Some(o) = obj.filter(|v| !v.is_none()) else {
        return Ok((-12.0, 12.0));
    };
    let vals = extract_f64_vec_no_bool(o, "log_param_bounds")?;
    if vals.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "log_param_bounds must be a 2-tuple (low, high), got length {}",
            vals.len()
        )));
    }
    Ok((vals[0], vals[1]))
}

fn extract_1d_time_coords(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(v) = extract_f64_vec_no_bool(obj, name) {
        return Ok(v);
    }
    let m = extract_design_2d_no_bool(obj, name)?;
    let mr = m.as_mat_ref()?;
    if mr.ncols() != 1 {
        return Err(PyValueError::new_err(format!(
            "`{name}` must be 1D or single-column (n, 1), got shape ({}, {})",
            mr.nrows(),
            mr.ncols()
        )));
    }
    Ok((0..mr.nrows()).map(|i| mr[(i, 0)]).collect())
}

type PyMeanCov<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

fn gp_prediction_to_dict<'py>(py: Python<'py>, pred: GpPrediction) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("mean", vec_f64_to_pyarray1(py, pred.mean))?;
    out.set_item("variance", vec_f64_to_pyarray1(py, pred.variance))?;
    out.set_item("std_dev", vec_f64_to_pyarray1(py, pred.std_dev))?;
    Ok(out)
}

fn kernel_params_dict<'py>(
    py: Python<'py>,
    names: &[String],
    log_params: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (name, &lp) in names.iter().zip(log_params.iter()) {
        out.set_item(name, lp.exp())?;
    }
    Ok(out)
}

/// Handle returned by `ModelBuilder.add_hsgp(...)` exposing non-centered HSGP graph nodes
/// (`z`, `beta`, `f`) and the precomputed Solin-Särkkä Dirichlet Laplacian basis.
#[pyclass(frozen, name = "HsgpHandle", module = "statoxide.bayes")]
struct PyHsgpHandle {
    inner: HsgpHandle,
    builder: Arc<Mutex<ModelBuilder>>,
}

#[pymethods]
impl PyHsgpHandle {
    /// Non-centered standard-Normal basis weights `z ~ Normal(0, I_M)` as `Var`s.
    #[getter]
    fn z(&self) -> Vec<PyVar> {
        self.inner
            .z
            .vars()
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.builder, Param::from(v)))
            .collect()
    }

    /// Scaled spectral coefficients `beta_j = sqrt(S(omega_j)) * z_j` as `Var`s.
    #[getter]
    fn beta(&self) -> Vec<PyVar> {
        self.inner
            .beta
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.builder, Param::from(v)))
            .collect()
    }

    /// Latent GP function evaluations `f = Phi @ beta` at training inputs as `Var`s.
    #[getter]
    fn f(&self) -> Vec<PyVar> {
        self.inner
            .f
            .iter()
            .copied()
            .map(|v| PyVar::from_param(&self.builder, Param::from(v)))
            .collect()
    }

    #[getter]
    fn input_dim(&self) -> usize {
        self.inner.basis.input_dim()
    }

    #[getter]
    fn n_basis_total(&self) -> usize {
        self.inner.basis.n_basis_total()
    }

    #[getter]
    fn n_basis_per_dim(&self) -> Vec<usize> {
        self.inner.basis.n_basis_per_dim().to_vec()
    }

    #[getter]
    fn centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.basis.centers())
    }

    #[getter]
    fn boundaries<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.basis.boundaries())
    }

    /// Return the precomputed training basis design matrix `Phi` of shape `(n_train, M)`.
    fn phi<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.basis.phi().as_ref())
    }

    /// Evaluate the Dirichlet Laplacian basis matrix `Phi_*` at query points `x_star`.
    fn design_matrix<'py>(
        &self,
        py: Python<'py>,
        x_star: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d_no_bool(x_star, "x_star")?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.basis.design_matrix(xr))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }
}

/// Composable positive-definite Gaussian Process covariance kernel algebra (all 13 variants).
#[pyclass(frozen, from_py_object, name = "GpKernel", module = "statoxide.bayes")]
#[derive(Clone)]
struct PyGpKernel {
    inner: GpKernel,
}

#[pymethods]
impl PyGpKernel {
    /// Isotropic Squared-Exponential (RBF) kernel: `exp(-r^2 / (2 * length_scale^2))`.
    #[staticmethod]
    #[pyo3(signature = (length_scale = 1.0))]
    fn rbf(#[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64) -> PyResult<Self> {
        let k = GpKernel::Rbf { length_scale };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Isotropic Matérn nu=1/2 (exponential) kernel.
    #[staticmethod]
    #[pyo3(signature = (length_scale = 1.0))]
    fn matern12(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
    ) -> PyResult<Self> {
        let k = GpKernel::Matern12 { length_scale };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Isotropic Matérn nu=3/2 kernel.
    #[staticmethod]
    #[pyo3(signature = (length_scale = 1.0))]
    fn matern32(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
    ) -> PyResult<Self> {
        let k = GpKernel::Matern32 { length_scale };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Isotropic Matérn nu=5/2 kernel.
    #[staticmethod]
    #[pyo3(signature = (length_scale = 1.0))]
    fn matern52(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
    ) -> PyResult<Self> {
        let k = GpKernel::Matern52 { length_scale };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Isotropic Rational Quadratic kernel: `(1 + r^2 / (2 * alpha * length_scale^2))^(-alpha)`.
    #[staticmethod]
    #[pyo3(signature = (length_scale = 1.0, alpha = 1.0))]
    fn rational_quadratic(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<Self> {
        let k = GpKernel::RationalQuadratic {
            length_scale,
            alpha,
        };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Isotropic Periodic (Exp-Sine-Squared) kernel.
    #[staticmethod]
    #[pyo3(signature = (length_scale = 1.0, period = 1.0))]
    fn periodic(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] period: f64,
    ) -> PyResult<Self> {
        let k = GpKernel::Periodic {
            length_scale,
            period,
        };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Linear (Dot-Product) kernel: `sigma_0^2 + x @ x'`.
    #[staticmethod]
    #[pyo3(signature = (sigma_0 = 1.0))]
    fn linear(#[pyo3(from_py_with = extract_f64_no_bool_py)] sigma_0: f64) -> PyResult<Self> {
        let k = GpKernel::Linear { sigma_0 };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Independent White-Noise kernel with diagonal `variance`.
    #[staticmethod]
    #[pyo3(signature = (variance = 1.0))]
    fn white_noise(#[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64) -> PyResult<Self> {
        let k = GpKernel::WhiteNoise { variance };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Constant covariance kernel: `k(x, x') = c`.
    #[staticmethod]
    #[pyo3(signature = (c = 1.0))]
    fn constant(#[pyo3(from_py_with = extract_f64_no_bool_py)] c: f64) -> PyResult<Self> {
        let k = GpKernel::Constant { c };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Automatic Relevance Determination (ARD) stationary kernel (`rbf`, `matern12`,
    /// `matern32`, `matern52`, or `rational_quadratic`).
    #[staticmethod]
    #[pyo3(signature = (base, length_scales, alpha = 1.0))]
    fn ard(
        base: &str,
        length_scales: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<Self> {
        let ls = extract_f64_vec_no_bool(length_scales, "length_scales")?;
        let base_enum = parse_ard_base_kernel(base, alpha)?;
        let k = GpKernel::Ard {
            base: base_enum,
            length_scales: ls,
        };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Scale this kernel by signal variance `variance > 0`.
    fn scale(
        &self,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64,
    ) -> PyResult<Self> {
        let k = GpKernel::Scale {
            variance,
            kernel: Box::new(self.inner.clone()),
        };
        k.validate(None).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Combine two kernels additively (`self + rhs`).
    fn add(&self, rhs: &Self) -> Self {
        Self {
            inner: GpKernel::Sum(Box::new(self.inner.clone()), Box::new(rhs.inner.clone())),
        }
    }

    /// Combine two kernels multiplicatively (`self * rhs`).
    fn mul(&self, rhs: &Self) -> Self {
        Self {
            inner: GpKernel::Product(Box::new(self.inner.clone()), Box::new(rhs.inner.clone())),
        }
    }

    fn __add__(&self, other: &Self) -> Self {
        self.add(other)
    }

    fn __mul__(&self, other: &Self) -> Self {
        self.mul(other)
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }

    /// Pack all positive hyperparameters into unconstrained log-parameters.
    fn pack_log_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let lp = self.inner.pack_log_params().map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, lp))
    }

    /// Rebuild a kernel with identical topology from unconstrained log-parameters.
    fn with_log_params(&self, log_params: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lp = extract_f64_vec_no_bool(log_params, "log_params")?;
        let k = self.inner.with_log_params(&lp).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Evaluate cross-covariance `k(x1, x2)`.
    fn eval(&self, x1: &Bound<'_, PyAny>, x2: &Bound<'_, PyAny>) -> PyResult<f64> {
        let v1 = extract_f64_vec_no_bool(x1, "x1")?;
        let v2 = extract_f64_vec_no_bool(x2, "x2")?;
        self.inner.eval(&v1, &v2).map_err(so_err_to_py)
    }

    /// Evaluate `(k(x1, x2), grad_log_params)` for a cross-pair.
    fn eval_with_grads<'py>(
        &self,
        py: Python<'py>,
        x1: &Bound<'py, PyAny>,
        x2: &Bound<'py, PyAny>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let v1 = extract_f64_vec_no_bool(x1, "x1")?;
        let v2 = extract_f64_vec_no_bool(x2, "x2")?;
        let (val, g) = self.inner.eval_with_grads(&v1, &v2).map_err(so_err_to_py)?;
        Ok((val, vec_f64_to_pyarray1(py, g)))
    }

    /// Evaluate `(k(x, x), grad_log_params)` on the self-diagonal (including WhiteNoise).
    fn eval_diag_with_grads<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let v = extract_f64_vec_no_bool(x, "x")?;
        let (val, g) = self.inner.eval_diag_with_grads(&v).map_err(so_err_to_py)?;
        Ok((val, vec_f64_to_pyarray1(py, g)))
    }

    /// Evaluate `(k(x1, x2), grad_x1)` with respect to the first spatial argument `x1`.
    fn eval_spatial_grad<'py>(
        &self,
        py: Python<'py>,
        x1: &Bound<'py, PyAny>,
        x2: &Bound<'py, PyAny>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let v1 = extract_f64_vec_no_bool(x1, "x1")?;
        let v2 = extract_f64_vec_no_bool(x2, "x2")?;
        let (val, g) = self
            .inner
            .eval_spatial_grad(&v1, &v2)
            .map_err(so_err_to_py)?;
        Ok((val, vec_f64_to_pyarray1(py, g)))
    }

    /// Evaluate the symmetric Gram matrix `K(X, X)` of shape `(n, n)`.
    fn gram<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d_no_bool(x, "x")?;
        let xr = xh.as_mat_ref()?;
        let mat = py.detach(|| self.inner.gram(xr)).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Evaluate the cross-covariance matrix `K(X1, X2)` of shape `(n1, n2)`.
    fn cross_gram<'py>(
        &self,
        py: Python<'py>,
        x1: &Bound<'py, PyAny>,
        x2: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let h1 = extract_design_2d_no_bool(x1, "x1")?;
        let h2 = extract_design_2d_no_bool(x2, "x2")?;
        let r1 = h1.as_mat_ref()?;
        let r2 = h2.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.cross_gram(r1, r2))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Evaluate the self-covariance diagonal `k(x_i, x_i)` of shape `(n,)`.
    fn diag<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d_no_bool(x, "x")?;
        let xr = xh.as_mat_ref()?;
        let d = py.detach(|| self.inner.diag(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, d))
    }

    fn __repr__(&self) -> String {
        format!(
            "GpKernel(n_params={}, params={:?})",
            self.inner.n_params(),
            self.inner.param_names()
        )
    }
}

const EXACT_GP_RESULT_KEYS: &[&str] = &[
    "kernel",
    "noise_variance",
    "jitter",
    "mean_y",
    "log_marginal_likelihood",
    "n_train",
    "n_features",
    "n_iter",
    "converged",
    "param_names",
    "params",
];

/// Frozen fitted Exact O(N^3) Gaussian Process handle (`so_bayes::ExactGpFit`).
#[pyclass(frozen, mapping, name = "ExactGpResult", module = "statoxide.bayes")]
struct PyExactGpResult {
    inner: ExactGpFit,
}

#[pymethods]
impl PyExactGpResult {
    /// Predict posterior `mean`, latent `variance`, and observation `std_dev` at `x_star`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_star: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d_no_bool(x_star, "x_star")?;
        let xr = xh.as_mat_ref()?;
        let pred = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        gp_prediction_to_dict(py, pred)
    }

    /// Predict `(mean, cov)` with full symmetric posterior latent covariance matrix.
    fn predict_cov<'py>(
        &self,
        py: Python<'py>,
        x_star: &Bound<'py, PyAny>,
    ) -> PyResult<PyMeanCov<'py>> {
        let xh = extract_design_2d_no_bool(x_star, "x_star")?;
        let xr = xh.as_mat_ref()?;
        let (mean, cov) = py
            .detach(|| self.inner.predict_cov(xr))
            .map_err(so_err_to_py)?;
        Ok((
            vec_f64_to_pyarray1(py, mean),
            mat_to_pyarray2(py, cov.as_ref())?,
        ))
    }

    /// Build a formatted `SummaryTable` describing the fitted Exact GP.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
    }

    #[getter]
    fn kernel(&self) -> PyGpKernel {
        PyGpKernel {
            inner: self.inner.kernel.clone(),
        }
    }

    #[getter]
    fn noise_variance(&self) -> f64 {
        self.inner.noise_variance
    }

    #[getter]
    fn jitter(&self) -> f64 {
        self.inner.jitter
    }

    #[getter]
    fn mean_y(&self) -> f64 {
        self.inner.mean_y
    }

    #[getter]
    fn log_marginal_likelihood(&self) -> f64 {
        self.inner.log_marginal_likelihood
    }

    #[getter]
    fn n_train(&self) -> usize {
        self.inner.n_train
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features
    }

    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.kernel.param_names()
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let names = self.inner.kernel.param_names();
        let lp = self.inner.kernel.pack_log_params().map_err(so_err_to_py)?;
        kernel_params_dict(py, &names, &lp)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExactGpResult(n_train={}, n_features={}, lml={:.6}, noise_variance={:.6e})",
            self.inner.n_train,
            self.inner.n_features,
            self.inner.log_marginal_likelihood,
            self.inner.noise_variance
        )
    }
}

impl PyReadonlyMapping for PyExactGpResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(EXACT_GP_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("kernel", self.kernel().into_pyobject(py)?)?;
        out.set_item("noise_variance", self.inner.noise_variance)?;
        out.set_item("jitter", self.inner.jitter)?;
        out.set_item("mean_y", self.inner.mean_y)?;
        out.set_item(
            "log_marginal_likelihood",
            self.inner.log_marginal_likelihood,
        )?;
        out.set_item("n_train", self.inner.n_train)?;
        out.set_item("n_features", self.inner.n_features)?;
        out.set_item("n_iter", self.inner.n_iter)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("param_names", self.inner.kernel.param_names())?;
        out.set_item("params", self.params(py)?)?;
        Ok(out)
    }
}

/// Fit an Exact O(N^3) Gaussian Process regression model with exact-gradient L-BFGS-B optimization.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    kernel = None,
    noise_variance = 1e-2,
    optimize_hyperparams = true,
    optimize_noise = true,
    fit_mean = false,
    jitter = 1e-8,
    log_param_bounds = None,
    max_iter = 200,
    grad_tol = 1e-6,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full ExactGpConfig hyperparameter surface"
)]
fn fit_exact_gp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kernel: Option<PyRef<'_, PyGpKernel>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_variance: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_hyperparams: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_noise: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] fit_mean: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] jitter: f64,
    log_param_bounds: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] grad_tol: f64,
) -> PyResult<PyExactGpResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let bounds = extract_f64_bounds_pair(log_param_bounds)?;
    let k = match kernel {
        Some(kref) => kref.inner.clone(),
        None => GpKernel::matern52(1.0).scale(1.0),
    };
    let cfg = ExactGpConfig {
        kernel: k,
        noise_variance,
        optimize_hyperparams,
        optimize_noise,
        fit_mean,
        jitter,
        log_param_bounds: bounds,
        max_iter,
        grad_tol,
    };
    let fit = py
        .detach(|| ExactGp::fit(xr, &ys, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyExactGpResult { inner: fit })
}

/// Evaluate exact GP log-marginal likelihood and analytic log-parameter gradients.
#[pyfunction]
#[pyo3(signature = (x, y, kernel, noise_variance = 1e-2, jitter = 1e-8))]
fn exact_gp_lml_and_grad<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    kernel: &PyGpKernel,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_variance: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] jitter: f64,
) -> PyResult<PyGpObjectiveGradResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let k = kernel.inner.clone();
    let (lml, g_k, g_n) = py
        .detach(|| ExactGp::log_marginal_likelihood_and_grad(xr, &ys, &k, noise_variance, jitter))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("log_marginal_likelihood", lml)?;
    out.set_item("grad_log_kernel", vec_f64_to_pyarray1(py, g_k))?;
    out.set_item("grad_log_noise", g_n)?;
    Ok(PyGpObjectiveGradResult::from_dict(out))
}

const HSGP_RESULT_KEYS: &[&str] = &[
    "kernel",
    "variance",
    "length_scales",
    "alpha",
    "noise_variance",
    "mean_y",
    "log_marginal_likelihood",
    "n_train",
    "n_iter",
    "converged",
    "input_dim",
    "n_basis_per_dim",
    "n_basis_total",
    "boundary_factors",
    "centers",
    "boundaries",
];

/// Frozen fitted standalone O(M^3) Hilbert-Space GP handle (`so_bayes::HsgpFit`).
#[pyclass(frozen, mapping, name = "HsgpResult", module = "statoxide.bayes")]
struct PyHsgpResult {
    inner: HsgpFit,
}

#[pymethods]
impl PyHsgpResult {
    /// Predict posterior `mean`, latent `variance`, and observation `std_dev` at `x_star`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_star: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d_no_bool(x_star, "x_star")?;
        let xr = xh.as_mat_ref()?;
        let pred = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        gp_prediction_to_dict(py, pred)
    }

    /// Predict `(mean, cov)` with full symmetric posterior latent covariance matrix.
    fn predict_cov<'py>(
        &self,
        py: Python<'py>,
        x_star: &Bound<'py, PyAny>,
    ) -> PyResult<PyMeanCov<'py>> {
        let xh = extract_design_2d_no_bool(x_star, "x_star")?;
        let xr = xh.as_mat_ref()?;
        let (mean, cov) = py
            .detach(|| self.inner.predict_cov(xr))
            .map_err(so_err_to_py)?;
        Ok((
            vec_f64_to_pyarray1(py, mean),
            mat_to_pyarray2(py, cov.as_ref())?,
        ))
    }

    /// Build a formatted `SummaryTable` describing the fitted HSGP model.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
    }

    #[getter]
    fn kernel(&self) -> &'static str {
        hsgp_kernel_label(self.inner.kernel)
    }

    #[getter]
    fn variance(&self) -> f64 {
        self.inner.variance
    }

    #[getter]
    fn length_scales<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.length_scales)
    }

    #[getter]
    fn alpha(&self) -> Option<f64> {
        self.inner.alpha
    }

    #[getter]
    fn noise_variance(&self) -> f64 {
        self.inner.noise_variance
    }

    #[getter]
    fn mean_y(&self) -> f64 {
        self.inner.mean_y
    }

    #[getter]
    fn log_marginal_likelihood(&self) -> f64 {
        self.inner.log_marginal_likelihood
    }

    #[getter]
    fn n_train(&self) -> usize {
        self.inner.n_train
    }

    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn input_dim(&self) -> usize {
        self.inner.basis.input_dim()
    }

    #[getter]
    fn n_basis_per_dim(&self) -> Vec<usize> {
        self.inner.basis.n_basis_per_dim().to_vec()
    }

    #[getter]
    fn n_basis_total(&self) -> usize {
        self.inner.basis.n_basis_total()
    }

    #[getter]
    fn boundary_factors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.basis.boundary_factors())
    }

    #[getter]
    fn centers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.basis.centers())
    }

    #[getter]
    fn boundaries<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.basis.boundaries())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "HsgpResult(kernel={:?}, n_train={}, M={}, lml={:.6})",
            hsgp_kernel_label(self.inner.kernel),
            self.inner.n_train,
            self.inner.basis.n_basis_total(),
            self.inner.log_marginal_likelihood
        )
    }
}

impl PyReadonlyMapping for PyHsgpResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(HSGP_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("kernel", hsgp_kernel_label(self.inner.kernel))?;
        out.set_item("variance", self.inner.variance)?;
        out.set_item(
            "length_scales",
            PyArray1::from_slice(py, &self.inner.length_scales),
        )?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("noise_variance", self.inner.noise_variance)?;
        out.set_item("mean_y", self.inner.mean_y)?;
        out.set_item(
            "log_marginal_likelihood",
            self.inner.log_marginal_likelihood,
        )?;
        out.set_item("n_train", self.inner.n_train)?;
        out.set_item("n_iter", self.inner.n_iter)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("input_dim", self.inner.basis.input_dim())?;
        out.set_item(
            "n_basis_per_dim",
            self.inner.basis.n_basis_per_dim().to_vec(),
        )?;
        out.set_item("n_basis_total", self.inner.basis.n_basis_total())?;
        out.set_item(
            "boundary_factors",
            PyArray1::from_slice(py, self.inner.basis.boundary_factors()),
        )?;
        out.set_item(
            "centers",
            PyArray1::from_slice(py, self.inner.basis.centers()),
        )?;
        out.set_item(
            "boundaries",
            PyArray1::from_slice(py, self.inner.basis.boundaries()),
        )?;
        Ok(out)
    }
}

/// Fit a standalone O(M^3) Hilbert-Space Gaussian Process (Solin-Särkkä 2020, d in 1..=3).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    kernel = "matern52",
    n_basis = None,
    boundary_factors = None,
    variance = 1.0,
    length_scales = None,
    isotropic = true,
    alpha = 1.0,
    noise_variance = 1e-2,
    optimize_hyperparams = true,
    optimize_noise = true,
    fit_mean = false,
    log_param_bounds = None,
    max_iter = 200,
    grad_tol = 1e-6,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full HsgpConfig hyperparameter surface"
)]
fn fit_hsgp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kernel: &str,
    n_basis: Option<&Bound<'_, PyAny>>,
    boundary_factors: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64,
    length_scales: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] isotropic: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_variance: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_hyperparams: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_noise: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] fit_mean: bool,
    log_param_bounds: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] grad_tol: f64,
) -> PyResult<PyHsgpResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let hk = parse_hsgp_kernel(kernel)?;
    let nb = extract_usize_or_vec(n_basis, "n_basis", 24)?;
    let bf = extract_f64_or_vec(boundary_factors, "boundary_factors", 1.5)?;
    let ls = extract_f64_or_vec(length_scales, "length_scales", 1.0)?;
    let bounds = extract_f64_bounds_pair(log_param_bounds)?;
    let cfg = HsgpConfig {
        kernel: hk,
        n_basis: nb,
        boundary_factors: bf,
        variance,
        length_scales: ls,
        isotropic,
        alpha,
        noise_variance,
        optimize_hyperparams,
        optimize_noise,
        fit_mean,
        log_param_bounds: bounds,
        max_iter,
        grad_tol,
    };
    let fit = py
        .detach(|| HsgpModel::fit(xr, &ys, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHsgpResult { inner: fit })
}

/// Evaluate exact d-dimensional Solin-Särkkä spectral density `S(omega)` for an HSGP kernel.
#[pyfunction]
#[pyo3(signature = (kernel, omega, variance, length_scales, alpha = None))]
fn hsgp_spectral_density(
    kernel: &str,
    omega: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64,
    length_scales: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] alpha: Option<f64>,
) -> PyResult<f64> {
    let hk = parse_hsgp_kernel(kernel)?;
    let om = extract_f64_or_vec(Some(omega), "omega", 0.0)?;
    let ls = extract_f64_or_vec(Some(length_scales), "length_scales", 1.0)?;
    so_bayes::hsgp_spectral_density(hk, &om, variance, &ls, alpha).map_err(so_err_to_py)
}

/// Evaluate exact d-dimensional Rational Quadratic spectral density via 64-pt saddle quadrature.
#[pyfunction]
#[pyo3(signature = (omega, variance, length_scales, alpha))]
fn hsgp_rq_spectral_density_quad(
    omega: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64,
    length_scales: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<f64> {
    let om = extract_f64_or_vec(Some(omega), "omega", 0.0)?;
    let ls = extract_f64_or_vec(Some(length_scales), "length_scales", 1.0)?;
    so_bayes::hsgp_rq_spectral_density_quad(&om, variance, &ls, alpha).map_err(so_err_to_py)
}

/// Exact 1D Markovian SDE kernel (`Matern12`, `Matern32`, `Matern52`, and sums) for `QuasiseparableGp1d`.
#[pyclass(
    frozen,
    from_py_object,
    name = "MarkovKernel1d",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PyMarkovKernel1d {
    inner: MarkovKernel1d,
}

#[pymethods]
impl PyMarkovKernel1d {
    /// Scaled 1D Matérn nu=1/2 Markov kernel (state dim 1).
    #[staticmethod]
    #[pyo3(signature = (variance = 1.0, length_scale = 1.0))]
    fn matern12(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
    ) -> PyResult<Self> {
        let k = MarkovKernel1d::Matern12 {
            variance,
            length_scale,
        };
        k.validate().map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Scaled 1D Matérn nu=3/2 Markov kernel (state dim 2).
    #[staticmethod]
    #[pyo3(signature = (variance = 1.0, length_scale = 1.0))]
    fn matern32(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
    ) -> PyResult<Self> {
        let k = MarkovKernel1d::Matern32 {
            variance,
            length_scale,
        };
        k.validate().map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Scaled 1D Matérn nu=5/2 Markov kernel (state dim 3).
    #[staticmethod]
    #[pyo3(signature = (variance = 1.0, length_scale = 1.0))]
    fn matern52(
        #[pyo3(from_py_with = extract_f64_no_bool_py)] variance: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] length_scale: f64,
    ) -> PyResult<Self> {
        let k = MarkovKernel1d::Matern52 {
            variance,
            length_scale,
        };
        k.validate().map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Convert a compatible 1D `GpKernel` (`Matern12/32/52`, `Scale`, `Sum`) into `MarkovKernel1d`.
    #[staticmethod]
    fn from_gp_kernel(kernel: &PyGpKernel) -> PyResult<Self> {
        let k = MarkovKernel1d::from_gp_kernel(&kernel.inner).map_err(so_err_to_py)?;
        Ok(Self { inner: k })
    }

    /// Convert this `MarkovKernel1d` into an equivalent `GpKernel`.
    fn to_gp_kernel(&self) -> PyGpKernel {
        PyGpKernel {
            inner: self.inner.to_gp_kernel(),
        }
    }

    /// Combine two 1D Markov kernels additively into a block-diagonal state-space sum.
    fn add(&self, rhs: &Self) -> Self {
        let mut parts = Vec::new();
        match &self.inner {
            MarkovKernel1d::Sum(v) => parts.extend(v.iter().cloned()),
            other => parts.push(other.clone()),
        }
        match &rhs.inner {
            MarkovKernel1d::Sum(v) => parts.extend(v.iter().cloned()),
            other => parts.push(other.clone()),
        }
        Self {
            inner: MarkovKernel1d::Sum(parts),
        }
    }

    fn __add__(&self, other: &Self) -> Self {
        self.add(other)
    }

    #[getter]
    fn state_dim(&self) -> usize {
        self.inner.state_dim()
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }

    fn pack_log_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let lp = self.inner.pack_log_params().map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, lp))
    }

    fn __repr__(&self) -> String {
        format!(
            "MarkovKernel1d(state_dim={}, params={:?})",
            self.inner.state_dim(),
            self.inner.param_names()
        )
    }
}

fn extract_markov_kernel_opt(obj: Option<&Bound<'_, PyAny>>) -> PyResult<MarkovKernel1d> {
    let Some(o) = obj.filter(|v| !v.is_none()) else {
        return Ok(MarkovKernel1d::matern52(1.0, 1.0));
    };
    if let Ok(mk) = o.extract::<PyRef<'_, PyMarkovKernel1d>>() {
        return Ok(mk.inner.clone());
    }
    if let Ok(gk) = o.extract::<PyRef<'_, PyGpKernel>>() {
        return MarkovKernel1d::from_gp_kernel(&gk.inner).map_err(so_err_to_py);
    }
    Err(PyTypeError::new_err(
        "kernel must be a MarkovKernel1d, compatible GpKernel, or None",
    ))
}

const QUASISEPARABLE_GP1D_RESULT_KEYS: &[&str] = &[
    "kernel",
    "noise_variance",
    "mean_y",
    "log_marginal_likelihood",
    "n_train",
    "state_dim",
    "n_iter",
    "converged",
    "param_names",
    "params",
];

/// Frozen fitted exact O(N) 1D Markov SDE GP handle (`so_bayes::QuasiseparableGp1dFit`).
#[pyclass(
    frozen,
    mapping,
    name = "QuasiseparableGp1dResult",
    module = "statoxide.bayes"
)]
struct PyQuasiseparableGp1dResult {
    inner: QuasiseparableGp1dFit,
}

#[pymethods]
impl PyQuasiseparableGp1dResult {
    /// Predict exact posterior `mean`, latent `variance`, and observation `std_dev` at 1D `t_star`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        t_star: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ts = extract_1d_time_coords(t_star, "t_star")?;
        let pred = py
            .detach(|| self.inner.predict(&ts))
            .map_err(so_err_to_py)?;
        gp_prediction_to_dict(py, pred)
    }

    /// Build a formatted `SummaryTable` describing the fitted 1D Markov GP.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
    }

    #[getter]
    fn kernel(&self) -> PyMarkovKernel1d {
        PyMarkovKernel1d {
            inner: self.inner.kernel.clone(),
        }
    }

    #[getter]
    fn noise_variance(&self) -> f64 {
        self.inner.noise_variance
    }

    #[getter]
    fn mean_y(&self) -> f64 {
        self.inner.mean_y
    }

    #[getter]
    fn log_marginal_likelihood(&self) -> f64 {
        self.inner.log_marginal_likelihood
    }

    #[getter]
    fn n_train(&self) -> usize {
        self.inner.n_train
    }

    #[getter]
    fn state_dim(&self) -> usize {
        self.inner.kernel.state_dim()
    }

    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.kernel.param_names()
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let names = self.inner.kernel.param_names();
        let lp = self.inner.kernel.pack_log_params().map_err(so_err_to_py)?;
        kernel_params_dict(py, &names, &lp)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "QuasiseparableGp1dResult(n_train={}, state_dim={}, lml={:.6})",
            self.inner.n_train,
            self.inner.kernel.state_dim(),
            self.inner.log_marginal_likelihood
        )
    }
}

impl PyReadonlyMapping for PyQuasiseparableGp1dResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(QUASISEPARABLE_GP1D_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("kernel", self.kernel().into_pyobject(py)?)?;
        out.set_item("noise_variance", self.inner.noise_variance)?;
        out.set_item("mean_y", self.inner.mean_y)?;
        out.set_item(
            "log_marginal_likelihood",
            self.inner.log_marginal_likelihood,
        )?;
        out.set_item("n_train", self.inner.n_train)?;
        out.set_item("state_dim", self.inner.kernel.state_dim())?;
        out.set_item("n_iter", self.inner.n_iter)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("param_names", self.inner.kernel.param_names())?;
        out.set_item("params", self.params(py)?)?;
        Ok(out)
    }
}

/// Fit an exact O(N) 1D Markov SDE Gaussian Process on arbitrary irregular 1D inputs `t`.
#[pyfunction]
#[pyo3(signature = (
    t,
    y,
    kernel = None,
    noise_variance = 1e-2,
    optimize_hyperparams = true,
    optimize_noise = true,
    fit_mean = false,
    log_param_bounds = None,
    max_iter = 200,
    grad_tol = 1e-6,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full QuasiseparableGp1dConfig hyperparameter surface"
)]
fn fit_quasiseparable_gp1d(
    py: Python<'_>,
    t: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kernel: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_variance: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_hyperparams: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_noise: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] fit_mean: bool,
    log_param_bounds: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] grad_tol: f64,
) -> PyResult<PyQuasiseparableGp1dResult> {
    let ts = extract_1d_time_coords(t, "t")?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let mk = extract_markov_kernel_opt(kernel)?;
    let bounds = extract_f64_bounds_pair(log_param_bounds)?;
    let cfg = QuasiseparableGp1dConfig {
        kernel: mk,
        noise_variance,
        optimize_hyperparams,
        optimize_noise,
        fit_mean,
        log_param_bounds: bounds,
        max_iter,
        grad_tol,
    };
    let fit = py
        .detach(|| QuasiseparableGp1d::fit(&ts, &ys, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyQuasiseparableGp1dResult { inner: fit })
}

/// Evaluate exact O(N) 1D Markov GP log-marginal likelihood and forward-sensitivity gradients.
#[pyfunction]
#[pyo3(signature = (t, y, kernel, noise_variance = 1e-2))]
fn quasiseparable_gp1d_lml_and_grad<'py>(
    py: Python<'py>,
    t: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    kernel: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_variance: f64,
) -> PyResult<PyGpObjectiveGradResult> {
    let ts = extract_1d_time_coords(t, "t")?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let mk = extract_markov_kernel_opt(Some(kernel))?;
    let (lml, g_k, g_n) = py
        .detach(|| {
            QuasiseparableGp1d::log_marginal_likelihood_and_grad(&ts, &ys, &mk, noise_variance)
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("log_marginal_likelihood", lml)?;
    out.set_item("grad_log_kernel", vec_f64_to_pyarray1(py, g_k))?;
    out.set_item("grad_log_noise", g_n)?;
    Ok(PyGpObjectiveGradResult::from_dict(out))
}

const SPARSE_GP_RESULT_KEYS: &[&str] = &[
    "method",
    "kernel",
    "noise_variance",
    "jitter",
    "mean_y",
    "objective",
    "n_train",
    "n_inducing",
    "n_features",
    "n_iter",
    "converged",
    "inducing_points",
    "param_names",
    "params",
];

/// Frozen fitted inducing-point O(N M^2) Sparse GP handle (`so_bayes::SparseGpFit`).
#[pyclass(frozen, mapping, name = "SparseGpResult", module = "statoxide.bayes")]
struct PySparseGpResult {
    inner: SparseGpFit,
}

#[pymethods]
impl PySparseGpResult {
    /// Predict posterior `mean`, latent `variance`, and observation `std_dev` at `x_star`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_star: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d_no_bool(x_star, "x_star")?;
        let xr = xh.as_mat_ref()?;
        let pred = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        gp_prediction_to_dict(py, pred)
    }

    /// Predict `(mean, cov)` with full symmetric posterior latent covariance matrix.
    fn predict_cov<'py>(
        &self,
        py: Python<'py>,
        x_star: &Bound<'py, PyAny>,
    ) -> PyResult<PyMeanCov<'py>> {
        let xh = extract_design_2d_no_bool(x_star, "x_star")?;
        let xr = xh.as_mat_ref()?;
        let (mean, cov) = py
            .detach(|| self.inner.predict_cov(xr))
            .map_err(so_err_to_py)?;
        Ok((
            vec_f64_to_pyarray1(py, mean),
            mat_to_pyarray2(py, cov.as_ref())?,
        ))
    }

    /// Build a formatted `SummaryTable` describing the fitted Sparse GP.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
    }

    #[getter]
    fn method(&self) -> &'static str {
        sparse_gp_method_label(self.inner.method)
    }

    #[getter]
    fn kernel(&self) -> PyGpKernel {
        PyGpKernel {
            inner: self.inner.kernel.clone(),
        }
    }

    #[getter]
    fn noise_variance(&self) -> f64 {
        self.inner.noise_variance
    }

    #[getter]
    fn jitter(&self) -> f64 {
        self.inner.jitter
    }

    #[getter]
    fn mean_y(&self) -> f64 {
        self.inner.mean_y
    }

    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
    }

    #[getter]
    fn n_train(&self) -> usize {
        self.inner.n_train
    }

    #[getter]
    fn n_inducing(&self) -> usize {
        self.inner.n_inducing
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features
    }

    #[getter]
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn inducing_points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.inducing_points.as_ref())
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.kernel.param_names()
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let names = self.inner.kernel.param_names();
        let lp = self.inner.kernel.pack_log_params().map_err(so_err_to_py)?;
        kernel_params_dict(py, &names, &lp)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SparseGpResult(method={:?}, n_train={}, M={}, objective={:.6})",
            sparse_gp_method_label(self.inner.method),
            self.inner.n_train,
            self.inner.n_inducing,
            self.inner.objective
        )
    }
}

impl PyReadonlyMapping for PySparseGpResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SPARSE_GP_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("method", sparse_gp_method_label(self.inner.method))?;
        out.set_item("kernel", self.kernel().into_pyobject(py)?)?;
        out.set_item("noise_variance", self.inner.noise_variance)?;
        out.set_item("jitter", self.inner.jitter)?;
        out.set_item("mean_y", self.inner.mean_y)?;
        out.set_item("objective", self.inner.objective)?;
        out.set_item("n_train", self.inner.n_train)?;
        out.set_item("n_inducing", self.inner.n_inducing)?;
        out.set_item("n_features", self.inner.n_features)?;
        out.set_item("n_iter", self.inner.n_iter)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item(
            "inducing_points",
            mat_to_pyarray2(py, self.inner.inducing_points.as_ref())?,
        )?;
        out.set_item("param_names", self.inner.kernel.param_names())?;
        out.set_item("params", self.params(py)?)?;
        Ok(out)
    }
}

/// Fit an inducing-point O(N M^2) Sparse Gaussian Process (`vfe`, `dtc`, or `fitc`).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    kernel = None,
    method = "vfe",
    n_inducing = 64,
    inducing_points = None,
    noise_variance = 1e-2,
    optimize_hyperparams = true,
    optimize_noise = true,
    optimize_inducing = false,
    fit_mean = false,
    jitter = 1e-6,
    log_param_bounds = None,
    max_iter = 200,
    grad_tol = 1e-6,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SparseGpConfig hyperparameter surface"
)]
fn fit_sparse_gp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kernel: Option<PyRef<'_, PyGpKernel>>,
    method: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_inducing: usize,
    inducing_points: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_variance: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_hyperparams: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_noise: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] optimize_inducing: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] fit_mean: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] jitter: f64,
    log_param_bounds: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] grad_tol: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySparseGpResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let z_opt = match inducing_points.filter(|o| !o.is_none()) {
        Some(zo) => {
            let zh = extract_design_2d_no_bool(zo, "inducing_points")?;
            let zr = zh.as_mat_ref()?;
            Some(so_linalg::Mat::from_fn(zr.nrows(), zr.ncols(), |r, c| {
                zr[(r, c)]
            }))
        }
        None => None,
    };
    let k = match kernel {
        Some(kref) => kref.inner.clone(),
        None => GpKernel::matern52(1.0).scale(1.0),
    };
    let m_enum = parse_sparse_gp_method(method)?;
    let bounds = extract_f64_bounds_pair(log_param_bounds)?;
    let cfg = SparseGpConfig {
        kernel: k,
        method: m_enum,
        n_inducing,
        inducing_points: z_opt,
        noise_variance,
        optimize_hyperparams,
        optimize_noise,
        optimize_inducing,
        fit_mean,
        jitter,
        log_param_bounds: bounds,
        max_iter,
        grad_tol,
        seed,
    };
    let fit = py
        .detach(|| SparseGp::fit(xr, &ys, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySparseGpResult { inner: fit })
}

/// Evaluate Sparse GP objective (`vfe`, `dtc`, or `fitc`) and exact analytic gradients wrt
/// kernel log-parameters, `ln(noise_variance)`, and inducing locations `Z`.
#[pyfunction]
#[pyo3(signature = (x, z, y, kernel, noise_variance = 1e-2, method = "vfe", jitter = 1e-6))]
#[allow(
    clippy::too_many_arguments,
    reason = "PyO3 pyfunction exposes explicit Python keyword parameters"
)]
fn sparse_gp_objective_and_grad<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    kernel: &PyGpKernel,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] noise_variance: f64,
    method: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] jitter: f64,
) -> PyResult<PyGpObjectiveGradResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let zh = extract_design_2d_no_bool(z, "z")?;
    let xr = xh.as_mat_ref()?;
    let zr = zh.as_mat_ref()?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let k = kernel.inner.clone();
    let m_enum = parse_sparse_gp_method(method)?;
    let res = py
        .detach(|| SparseGp::objective_and_grad(xr, zr, &ys, &k, noise_variance, m_enum, jitter))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("objective", res.objective)?;
    out.set_item(
        "grad_log_kernel",
        vec_f64_to_pyarray1(py, res.grad_log_kernel),
    )?;
    out.set_item("grad_log_noise", res.grad_log_noise)?;
    out.set_item(
        "grad_inducing",
        mat_to_pyarray2(py, res.grad_inducing.as_ref())?,
    )?;
    Ok(PyGpObjectiveGradResult::from_dict(out))
}

// ============================================================================
// Wave C3/D1: SMC-ABC, Discrete Gibbs, Compound NUTS+Gibbs, Quad GK15 & ODE RK45
// ============================================================================

fn parse_abc_kernel(name: &str) -> PyResult<AbcKernel> {
    match name.to_ascii_lowercase().as_str() {
        "uniform" | "uniform_indicator" | "uniform-indicator" | "indicator" => {
            Ok(AbcKernel::UniformIndicator)
        }
        "gaussian" | "normal" => Ok(AbcKernel::Gaussian),
        "epanechnikov" => Ok(AbcKernel::Epanechnikov),
        other => Err(PyValueError::new_err(format!(
            "invalid ABC kernel `{other}` (expected 'uniform_indicator', 'gaussian', or 'epanechnikov')"
        ))),
    }
}

fn parse_abc_distance(
    name: &str,
    scales: Option<&Bound<'_, PyAny>>,
    use_mad: bool,
    cov: Option<&Bound<'_, PyAny>>,
) -> PyResult<AbcDistance> {
    match name.to_ascii_lowercase().as_str() {
        "euclidean" => Ok(AbcDistance::Euclidean),
        "weighted" | "weighted_euclidean" | "weighted-euclidean" => {
            let sc = match scales.filter(|o| !o.is_none()) {
                Some(obj) => Some(extract_f64_vec_no_bool(obj, "distance_scales")?),
                None => None,
            };
            Ok(AbcDistance::WeightedEuclidean {
                scales: sc,
                use_mad,
            })
        }
        "mahalanobis" => {
            let cov_mat = match cov.filter(|o| !o.is_none()) {
                Some(obj) => {
                    let ch = extract_design_2d_no_bool(obj, "distance_cov")?;
                    let cr = ch.as_mat_ref()?;
                    Some(Mat::from_fn(cr.nrows(), cr.ncols(), |r, c| cr[(r, c)]))
                }
                None => None,
            };
            Ok(AbcDistance::Mahalanobis { cov: cov_mat })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid ABC distance `{other}` (expected 'euclidean', 'weighted_euclidean', or 'mahalanobis')"
        ))),
    }
}

fn abc_stop_reason_label(r: SmcAbcStopReason) -> &'static str {
    match r {
        SmcAbcStopReason::ReachedTargetTolerance => "reached_target_tolerance",
        SmcAbcStopReason::LowAcceptanceRate => "low_acceptance_rate",
        SmcAbcStopReason::ToleranceStalled => "tolerance_stalled",
        SmcAbcStopReason::MaxStagesReached => "max_stages_reached",
    }
}

const SMC_ABC_RESULT_KEYS: &[&str] = &[
    "idata",
    "epsilon_schedule",
    "ess_history",
    "accept_rate_history",
    "final_distances",
    "final_weights",
    "stop_reason",
];

/// Frozen adaptive Sequential Monte Carlo Approximate Bayesian Computation (SMC-ABC) result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "SmcAbcResult",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PySmcAbcResult {
    inner: SmcAbcResult,
}

impl PyReadonlyMapping for PySmcAbcResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SMC_ABC_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "idata",
            Py::new(py, PyInferenceData::from_idata(self.inner.draws.clone()))?,
        )?;
        out.set_item("epsilon_schedule", self.inner.epsilon_schedule.clone())?;
        out.set_item("ess_history", self.inner.ess_history.clone())?;
        out.set_item(
            "accept_rate_history",
            self.inner.accept_rate_history.clone(),
        )?;
        out.set_item(
            "final_distances",
            vec_vec_f64_to_pyarray2(py, &self.inner.final_distances)?,
        )?;
        out.set_item(
            "final_weights",
            vec_vec_f64_to_pyarray2(py, &self.inner.final_weights)?,
        )?;
        let reasons: Vec<&'static str> = self
            .inner
            .stop_reason
            .iter()
            .copied()
            .map(abc_stop_reason_label)
            .collect();
        out.set_item("stop_reason", reasons)?;
        Ok(out)
    }
}

#[pymethods]
impl PySmcAbcResult {
    #[getter]
    fn idata(&self) -> PyInferenceData {
        PyInferenceData::from_idata(self.inner.draws.clone())
    }

    #[getter]
    fn epsilon_schedule(&self) -> Vec<Vec<f64>> {
        self.inner.epsilon_schedule.clone()
    }

    #[getter]
    fn ess_history(&self) -> Vec<Vec<f64>> {
        self.inner.ess_history.clone()
    }

    #[getter]
    fn accept_rate_history(&self) -> Vec<Vec<f64>> {
        self.inner.accept_rate_history.clone()
    }

    #[getter]
    fn final_distances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.final_distances)
    }

    #[getter]
    fn final_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.final_weights)
    }

    #[getter]
    fn stop_reason(&self) -> Vec<&'static str> {
        self.inner
            .stop_reason
            .iter()
            .copied()
            .map(abc_stop_reason_label)
            .collect()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "SmcAbcResult(n_chains={}, n_particles={})",
            self.inner.draws.n_chains, self.inner.draws.n_draws
        )
    }
}

/// Adaptive Sequential Monte Carlo Approximate Bayesian Computation (Del Moral-Doucet-Jasra 2012).
///
/// Callbacks:
/// - `sample_prior(seed: int) -> 1D float array` (length `dim`)
/// - `log_prior(z: 1D float array) -> float`
/// - `simulate(z: 1D float array, seed: int) -> 1D float array` (length `len(observed_summary)`)
#[pyfunction]
#[pyo3(signature = (
    dim,
    observed_summary,
    sample_prior,
    log_prior,
    simulate,
    *,
    param_names = None,
    n_chains = 2,
    n_particles = 500,
    n_replicates = 1,
    ess_reduction_factor = 0.5,
    resample_threshold = 0.5,
    eps_target = 1e-2,
    n_rejuvenation_steps = 5,
    min_accept_rate = 0.01,
    max_stages = 100,
    distance = "euclidean",
    distance_scales = None,
    use_mad = true,
    distance_cov = None,
    kernel = "uniform_indicator",
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full SmcAbcConfig and ClosureAbcTarget Python surface"
)]
fn sample_smc_abc(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] dim: usize,
    observed_summary: &Bound<'_, PyAny>,
    sample_prior: &Bound<'_, PyAny>,
    log_prior: &Bound<'_, PyAny>,
    simulate: &Bound<'_, PyAny>,
    param_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_particles: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_replicates: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] ess_reduction_factor: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] resample_threshold: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] eps_target: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_rejuvenation_steps: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] min_accept_rate: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_stages: usize,
    distance: &str,
    distance_scales: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] use_mad: bool,
    distance_cov: Option<&Bound<'_, PyAny>>,
    kernel: &str,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySmcAbcResult> {
    if !sample_prior.is_callable() || !log_prior.is_callable() || !simulate.is_callable() {
        return Err(PyTypeError::new_err(
            "sample_prior, log_prior, and simulate must all be callable",
        ));
    }
    let obs = extract_f64_vec_no_bool(observed_summary, "observed_summary")?;
    let dist_enum = parse_abc_distance(distance, distance_scales, use_mad, distance_cov)?;
    let kern_enum = parse_abc_kernel(kernel)?;
    let cfg = SmcAbcConfig::builder()
        .with_n_chains(n_chains)
        .with_n_particles(n_particles)
        .with_n_replicates(n_replicates)
        .with_ess_reduction_factor(ess_reduction_factor)
        .with_resample_threshold(resample_threshold)
        .with_eps_target(eps_target)
        .with_n_rejuvenation_steps(n_rejuvenation_steps)
        .with_min_accept_rate(min_accept_rate)
        .with_max_stages(max_stages)
        .with_distance(dist_enum)
        .with_kernel(kern_enum)
        .with_seed(seed)
        .build()
        .map_err(so_err_to_py)?;

    let sp_py: Py<PyAny> = sample_prior.clone().unbind();
    let lp_py: Py<PyAny> = log_prior.clone().unbind();
    let sim_py: Py<PyAny> = simulate.clone().unbind();

    let mut target = ClosureAbcTarget::new(
        dim,
        obs,
        move |rng: &mut SoRng| -> SoResult<Vec<f64>> {
            let sub_seed = rng.next_u64();
            Python::attach(|py_in| {
                let res = sp_py
                    .bind(py_in)
                    .call1((sub_seed,))
                    .map_err(|e| SoError::InvalidInput(format!("sample_prior failed: {e}")))?;
                extract_f64_vec_no_bool(&res, "sample_prior")
                    .map_err(|e| SoError::InvalidInput(format!("sample_prior output invalid: {e}")))
            })
        },
        move |z: &[f64]| -> SoResult<f64> {
            Python::attach(|py_in| {
                let z_arr = PyArray1::from_slice(py_in, z);
                let res = lp_py
                    .bind(py_in)
                    .call1((z_arr,))
                    .map_err(|e| SoError::InvalidInput(format!("log_prior failed: {e}")))?;
                res.extract::<f64>()
                    .map_err(|e| SoError::InvalidInput(format!("log_prior must return float: {e}")))
            })
        },
        move |z: &[f64], rng: &mut SoRng, out: &mut [f64]| -> SoResult<()> {
            let sub_seed = rng.next_u64();
            Python::attach(|py_in| {
                let z_arr = PyArray1::from_slice(py_in, z);
                let res = sim_py
                    .bind(py_in)
                    .call1((z_arr, sub_seed))
                    .map_err(|e| SoError::InvalidInput(format!("simulate failed: {e}")))?;
                let v = extract_f64_vec_no_bool(&res, "simulate")
                    .map_err(|e| SoError::InvalidInput(format!("simulate output invalid: {e}")))?;
                if v.len() != out.len() {
                    return Err(SoError::DimensionMismatch {
                        context: "simulate summary output".to_owned(),
                        expected: out.len(),
                        actual: v.len(),
                    });
                }
                out.copy_from_slice(&v);
                Ok(())
            })
        },
    )
    .map_err(so_err_to_py)?;

    if let Some(names) = param_names {
        target = target.with_names(names).map_err(so_err_to_py)?;
    }

    let inner = py
        .detach(|| core_sample_smc_abc(&target, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySmcAbcResult { inner })
}

// ---- Discrete Gibbs & Compound NUTS + Discrete Gibbs ----

fn parse_discrete_kernel(name: &str) -> PyResult<DiscreteKernelKind> {
    match name.to_ascii_lowercase().as_str() {
        "standard" | "standard_gibbs" | "standard-gibbs" | "gibbs" => {
            Ok(DiscreteKernelKind::StandardGibbs)
        }
        "metropolized" | "metropolized_gibbs" | "metropolized-gibbs" | "mg" => {
            Ok(DiscreteKernelKind::MetropolizedGibbs)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid discrete kernel `{other}` (expected 'standard_gibbs' or 'metropolized_gibbs')"
        ))),
    }
}

fn parse_discrete_scan_order(name: &str) -> PyResult<DiscreteScanOrder> {
    match name.to_ascii_lowercase().as_str() {
        "systematic" => Ok(DiscreteScanOrder::Systematic),
        "random_permutation" | "random-permutation" | "permutation" => {
            Ok(DiscreteScanOrder::RandomPermutation)
        }
        "random_coordinate" | "random-coordinate" | "random" => {
            Ok(DiscreteScanOrder::RandomCoordinate)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid discrete scan_order `{other}` (expected 'systematic', 'random_permutation', or 'random_coordinate')"
        ))),
    }
}

fn parse_single_discrete_domain(obj: &Bound<'_, PyAny>) -> PyResult<DiscreteDomain> {
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "binary" | "bool" | "bernoulli" => Ok(DiscreteDomain::Binary),
            other => Err(PyValueError::new_err(format!(
                "invalid discrete domain string `{other}` (expected 'binary', int k, (low, high) tuple, or dict)"
            ))),
        };
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let kind_obj = d
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("discrete domain dict requires key 'kind'"))?;
        let kind = kind_obj.extract::<String>()?;
        return match kind.to_ascii_lowercase().as_str() {
            "binary" => Ok(DiscreteDomain::Binary),
            "categorical" | "finite_categorical" => {
                let k_obj = d
                    .get_item("k")?
                    .ok_or_else(|| PyValueError::new_err("categorical domain requires key 'k'"))?;
                let k = extract_usize_no_bool_py(&k_obj)?;
                Ok(DiscreteDomain::FiniteCategorical { k })
            }
            "bounded_int" | "int" | "range" => {
                let lo_obj = d.get_item("low")?.ok_or_else(|| {
                    PyValueError::new_err("bounded_int domain requires key 'low'")
                })?;
                let hi_obj = d.get_item("high")?.ok_or_else(|| {
                    PyValueError::new_err("bounded_int domain requires key 'high'")
                })?;
                if is_py_or_np_bool(&lo_obj) || is_py_or_np_bool(&hi_obj) {
                    return Err(PyTypeError::new_err(
                        "bounded_int low/high must be integers, not bool",
                    ));
                }
                let low = lo_obj.extract::<i64>()?;
                let high = hi_obj.extract::<i64>()?;
                Ok(DiscreteDomain::BoundedInt { low, high })
            }
            other => Err(PyValueError::new_err(format!(
                "invalid discrete domain kind `{other}`"
            ))),
        };
    }
    if !is_py_or_np_bool(obj)
        && let Ok(k) = obj.extract::<usize>()
    {
        return Ok(DiscreteDomain::FiniteCategorical { k });
    }
    if let Ok(pair) = obj.extract::<(i64, i64)>() {
        return Ok(DiscreteDomain::BoundedInt {
            low: pair.0,
            high: pair.1,
        });
    }
    Err(PyTypeError::new_err(
        "each discrete domain must be 'binary', an integer k, a (low, high) tuple, or a dict",
    ))
}

fn parse_discrete_domains(obj: &Bound<'_, PyAny>) -> PyResult<Vec<DiscreteDomain>> {
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("domains must be a sequence of discrete domain specs"))?;
    let mut out = Vec::new();
    for item in iter {
        out.push(parse_single_discrete_domain(&item?)?);
    }
    Ok(out)
}

fn discrete_domains_to_pylist<'py>(
    py: Python<'py>,
    domains: &[DiscreteDomain],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for dom in domains {
        let d = PyDict::new(py);
        match *dom {
            DiscreteDomain::Binary => {
                d.set_item("kind", "binary")?;
                d.set_item("cardinality", 2usize)?;
            }
            DiscreteDomain::FiniteCategorical { k } => {
                d.set_item("kind", "finite_categorical")?;
                d.set_item("k", k)?;
                d.set_item("cardinality", k)?;
            }
            DiscreteDomain::BoundedInt { low, high } => {
                d.set_item("kind", "bounded_int")?;
                d.set_item("low", low)?;
                d.set_item("high", high)?;
                d.set_item("cardinality", dom.cardinality())?;
            }
        }
        list.append(d)?;
    }
    Ok(list)
}

fn discrete_diag_to_pylist<'py>(
    py: Python<'py>,
    diags: &[DiscreteParamDiagnostics],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for dg in diags {
        let d = PyDict::new(py);
        d.set_item("name", dg.name.as_str())?;
        d.set_item("values", vec_i64_to_pyarray1(py, dg.values.clone()))?;
        d.set_item(
            "marginal_probs",
            vec_f64_to_pyarray1(py, dg.marginal_probs.clone()),
        )?;
        d.set_item(
            "chain_marginal_probs",
            vec_vec_f64_to_pyarray2(py, &dg.chain_marginal_probs)?,
        )?;
        d.set_item("mode", dg.mode)?;
        d.set_item("posterior_entropy", dg.posterior_entropy)?;
        d.set_item("switch_rate", dg.switch_rate)?;
        d.set_item(
            "chain_switch_rates",
            vec_f64_to_pyarray1(py, dg.chain_switch_rates.clone()),
        )?;
        d.set_item("max_indicator_r_hat", dg.max_indicator_r_hat)?;
        d.set_item("min_indicator_ess", dg.min_indicator_ess)?;
        list.append(d)?;
    }
    Ok(list)
}

fn discrete_draws_to_pyarray3<'py>(
    py: Python<'py>,
    draws: &[Vec<Vec<i64>>],
) -> PyResult<Bound<'py, PyArray3<i64>>> {
    let n_chains = draws.len();
    let n_draws = draws.first().map_or(0, Vec::len);
    let n_params = draws.first().and_then(|c| c.first()).map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(n_chains * n_draws * n_params);
    for ch in draws {
        for row in ch {
            flat.extend_from_slice(row);
        }
    }
    PyArray1::from_vec(py, flat).reshape([n_chains, n_draws, n_params])
}

struct PyDiscreteTargetAdapter {
    domains: Vec<DiscreteDomain>,
    names: Vec<String>,
    logp_cond: Py<PyAny>,
}

impl DiscreteGibbsTarget for PyDiscreteTargetAdapter {
    fn domains(&self) -> &[DiscreteDomain] {
        &self.domains
    }

    fn param_names(&self) -> Vec<String> {
        self.names.clone()
    }

    fn logp_conditional(&self, coord: usize, candidate_val: i64, state: &[i64]) -> SoResult<f64> {
        Python::attach(|py_in| {
            let st_arr = PyArray1::from_slice(py_in, state);
            let res = self
                .logp_cond
                .bind(py_in)
                .call1((coord, candidate_val, st_arr))
                .map_err(|e| SoError::InvalidInput(format!("logp_conditional failed: {e}")))?;
            res.extract::<f64>().map_err(|e| {
                SoError::InvalidInput(format!("logp_conditional must return float: {e}"))
            })
        })
    }
}

const DISCRETE_GIBBS_KEYS: &[&str] = &[
    "param_names",
    "domains",
    "n_chains",
    "n_draws",
    "n_warmup",
    "draws",
    "diagnostics",
    "switch_counts",
];

/// Frozen standalone discrete Gibbs / Metropolized Gibbs sampling result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "DiscreteGibbsResult",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PyDiscreteGibbsResult {
    inner: DiscreteGibbsResult,
}

impl PyReadonlyMapping for PyDiscreteGibbsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DISCRETE_GIBBS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("param_names", self.inner.param_names.clone())?;
        out.set_item(
            "domains",
            discrete_domains_to_pylist(py, &self.inner.domains)?,
        )?;
        out.set_item("n_chains", self.inner.n_chains)?;
        out.set_item("n_draws", self.inner.n_draws)?;
        out.set_item("n_warmup", self.inner.n_warmup)?;
        out.set_item("draws", discrete_draws_to_pyarray3(py, &self.inner.draws)?)?;
        out.set_item(
            "diagnostics",
            discrete_diag_to_pylist(py, &self.inner.diagnostics)?,
        )?;
        out.set_item(
            "switch_counts",
            vec_usize_to_pyarray1(py, self.inner.switch_counts.clone())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyDiscreteGibbsResult {
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }

    #[getter]
    fn domains<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        discrete_domains_to_pylist(py, &self.inner.domains)
    }

    #[getter]
    fn n_chains(&self) -> usize {
        self.inner.n_chains
    }

    #[getter]
    fn n_draws(&self) -> usize {
        self.inner.n_draws
    }

    #[getter]
    fn n_warmup(&self) -> usize {
        self.inner.n_warmup
    }

    #[getter]
    fn draws<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<i64>>> {
        discrete_draws_to_pyarray3(py, &self.inner.draws)
    }

    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        discrete_diag_to_pylist(py, &self.inner.diagnostics)
    }

    #[getter]
    fn switch_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.switch_counts.clone())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "DiscreteGibbsResult(n_chains={}, n_draws={}, n_params={})",
            self.inner.n_chains,
            self.inner.n_draws,
            self.inner.param_names.len()
        )
    }
}

/// Standalone multi-chain exact discrete Gibbs or Liu (1996) Metropolized Gibbs sampler.
#[pyfunction]
#[pyo3(signature = (
    domains,
    logp_conditional,
    *,
    param_names = None,
    n_chains = 4,
    n_warmup = 200,
    n_draws = 500,
    n_sweeps_per_draw = 1,
    kernel = "metropolized_gibbs",
    scan_order = "systematic",
    init = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full DiscreteGibbsConfig Python surface"
)]
fn sample_discrete_gibbs(
    py: Python<'_>,
    domains: &Bound<'_, PyAny>,
    logp_conditional: &Bound<'_, PyAny>,
    param_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_sweeps_per_draw: usize,
    kernel: &str,
    scan_order: &str,
    init: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyDiscreteGibbsResult> {
    if !logp_conditional.is_callable() {
        return Err(PyTypeError::new_err("logp_conditional must be callable"));
    }
    let doms = parse_discrete_domains(domains)?;
    let names = match param_names {
        Some(ns) => ns,
        None => (0..doms.len()).map(|j| format!("z[{j}]")).collect(),
    };
    let kern = parse_discrete_kernel(kernel)?;
    let order = parse_discrete_scan_order(scan_order)?;
    let mut builder = DiscreteGibbsConfig::builder()
        .with_n_chains(n_chains)
        .with_n_warmup(n_warmup)
        .with_n_draws(n_draws)
        .with_n_sweeps_per_draw(n_sweeps_per_draw)
        .with_kernel(kern)
        .with_scan_order(order)
        .with_seed(seed);
    if let Some(init_obj) = init.filter(|o| !o.is_none()) {
        reject_bool_sequence(init_obj, "init")?;
        builder = builder.with_init(extract_i64_vec(init_obj)?);
    }
    let cfg = builder.build().map_err(so_err_to_py)?;
    let target = PyDiscreteTargetAdapter {
        domains: doms,
        names,
        logp_cond: logp_conditional.clone().unbind(),
    };
    let inner = py
        .detach(|| core_sample_discrete_gibbs(&target, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDiscreteGibbsResult { inner })
}

struct PyCompoundTargetAdapter {
    continuous_dim: usize,
    continuous_names: Vec<String>,
    discrete_domains: Vec<DiscreteDomain>,
    discrete_names: Vec<String>,
    logp_and_grad: Py<PyAny>,
    logp_discrete: Py<PyAny>,
}

impl CompoundTarget for PyCompoundTargetAdapter {
    fn continuous_dim(&self) -> usize {
        self.continuous_dim
    }

    fn continuous_param_names(&self) -> Vec<String> {
        self.continuous_names.clone()
    }

    fn discrete_domains(&self) -> &[DiscreteDomain] {
        &self.discrete_domains
    }

    fn discrete_param_names(&self) -> Vec<String> {
        self.discrete_names.clone()
    }

    fn logp_and_grad_continuous(
        &self,
        x_unc: &[f64],
        z: &[i64],
        grad_x: &mut [f64],
    ) -> SoResult<f64> {
        Python::attach(|py_in| {
            let x_arr = PyArray1::from_slice(py_in, x_unc);
            let z_arr = PyArray1::from_slice(py_in, z);
            let res = self
                .logp_and_grad
                .bind(py_in)
                .call1((x_arr, z_arr))
                .map_err(|e| {
                    SoError::InvalidInput(format!("logp_and_grad_continuous failed: {e}"))
                })?;
            let (lp, grad_obj): (f64, Bound<'_, PyAny>) = res.extract().map_err(|e| {
                SoError::InvalidInput(format!(
                    "logp_and_grad_continuous must return (float, grad_1d): {e}"
                ))
            })?;
            let g = extract_f64_vec_no_bool(&grad_obj, "grad_x")
                .map_err(|e| SoError::InvalidInput(format!("grad_x invalid: {e}")))?;
            if g.len() != grad_x.len() {
                return Err(SoError::DimensionMismatch {
                    context: "logp_and_grad_continuous grad_x".to_owned(),
                    expected: grad_x.len(),
                    actual: g.len(),
                });
            }
            grad_x.copy_from_slice(&g);
            Ok(lp)
        })
    }

    fn logp_discrete_conditional(
        &self,
        j: usize,
        val: i64,
        x_unc: &[f64],
        z: &[i64],
    ) -> SoResult<f64> {
        Python::attach(|py_in| {
            let x_arr = PyArray1::from_slice(py_in, x_unc);
            let z_arr = PyArray1::from_slice(py_in, z);
            let res = self
                .logp_discrete
                .bind(py_in)
                .call1((j, val, x_arr, z_arr))
                .map_err(|e| {
                    SoError::InvalidInput(format!("logp_discrete_conditional failed: {e}"))
                })?;
            res.extract::<f64>().map_err(|e| {
                SoError::InvalidInput(format!("logp_discrete_conditional must return float: {e}"))
            })
        })
    }
}

const COMPOUND_IDATA_KEYS: &[&str] = &[
    "continuous",
    "discrete_param_names",
    "discrete_domains",
    "discrete_draws",
    "discrete_diagnostics",
];

/// Frozen unified hybrid continuous-NUTS + discrete-Gibbs posterior container.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "CompoundInferenceData",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PyCompoundInferenceData {
    inner: CompoundInferenceData,
}

impl PyReadonlyMapping for PyCompoundInferenceData {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(COMPOUND_IDATA_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "continuous",
            Py::new(
                py,
                PyInferenceData::from_idata(self.inner.continuous.clone()),
            )?,
        )?;
        out.set_item(
            "discrete_param_names",
            self.inner.discrete_param_names.clone(),
        )?;
        out.set_item(
            "discrete_domains",
            discrete_domains_to_pylist(py, &self.inner.discrete_domains)?,
        )?;
        out.set_item(
            "discrete_draws",
            discrete_draws_to_pyarray3(py, &self.inner.discrete_draws)?,
        )?;
        out.set_item(
            "discrete_diagnostics",
            discrete_diag_to_pylist(py, &self.inner.discrete_diagnostics)?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyCompoundInferenceData {
    #[getter]
    fn continuous(&self) -> PyInferenceData {
        PyInferenceData::from_idata(self.inner.continuous.clone())
    }

    #[getter]
    fn discrete_param_names(&self) -> Vec<String> {
        self.inner.discrete_param_names.clone()
    }

    #[getter]
    fn discrete_domains<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        discrete_domains_to_pylist(py, &self.inner.discrete_domains)
    }

    #[getter]
    fn discrete_draws<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<i64>>> {
        discrete_draws_to_pyarray3(py, &self.inner.discrete_draws)
    }

    #[getter]
    fn discrete_diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        discrete_diag_to_pylist(py, &self.inner.discrete_diagnostics)
    }

    /// Extract 2D `(n_chains, n_draws)` integer chains for discrete parameter `name`.
    fn discrete_param_chains<'py>(
        &self,
        py: Python<'py>,
        name: &str,
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let chains = self
            .inner
            .discrete_param_chains(name)
            .map_err(so_err_to_py)?;
        let n_chains = chains.len();
        let n_draws = chains.first().map_or(0, Vec::len);
        let mut flat = Vec::with_capacity(n_chains * n_draws);
        for ch in chains {
            flat.extend_from_slice(&ch);
        }
        PyArray1::from_vec(py, flat).reshape([n_chains, n_draws])
    }

    /// Extract binary category indicator `1{z[name] == val}` as a composable `PosteriorEstimate`.
    fn discrete_indicator_estimate(&self, name: &str, val: i64) -> PyResult<PyPosteriorEstimate> {
        let inner = self
            .inner
            .discrete_indicator_estimate(name, val)
            .map_err(so_err_to_py)?;
        Ok(PyPosteriorEstimate { inner })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "CompoundInferenceData(n_chains={}, n_draws={}, n_continuous={}, n_discrete={})",
            self.inner.continuous.n_chains,
            self.inner.continuous.n_draws,
            self.inner.continuous.param_names.len(),
            self.inner.discrete_param_names.len()
        )
    }
}

/// Compound continuous-NUTS + discrete-Gibbs sampler for hybrid continuous-discrete posteriors.
#[pyfunction]
#[pyo3(signature = (
    continuous_dim,
    discrete_domains,
    logp_and_grad_continuous,
    logp_discrete_conditional,
    *,
    continuous_param_names = None,
    discrete_param_names = None,
    n_chains = 4,
    n_warmup = 500,
    n_draws = 500,
    target_accept = 0.8,
    max_treedepth = 10,
    max_delta_h = 1000.0,
    mass_matrix = "diagonal",
    max_rank = None,
    init_step_size = None,
    init_continuous = None,
    init_discrete = None,
    init_radius = 1.0,
    discrete_kernel = "metropolized_gibbs",
    discrete_scan_order = "systematic",
    n_discrete_sweeps = 1,
    compute_log_lik = true,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full CompoundNutsGibbsConfig Python surface"
)]
fn sample_compound_nuts_gibbs(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] continuous_dim: usize,
    discrete_domains: &Bound<'_, PyAny>,
    logp_and_grad_continuous: &Bound<'_, PyAny>,
    logp_discrete_conditional: &Bound<'_, PyAny>,
    continuous_param_names: Option<Vec<String>>,
    discrete_param_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] target_accept: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_treedepth: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] max_delta_h: f64,
    mass_matrix: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_rank: Option<usize>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step_size: Option<f64>,
    init_continuous: Option<&Bound<'_, PyAny>>,
    init_discrete: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] init_radius: f64,
    discrete_kernel: &str,
    discrete_scan_order: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_discrete_sweeps: usize,
    #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyCompoundInferenceData> {
    if !logp_and_grad_continuous.is_callable() || !logp_discrete_conditional.is_callable() {
        return Err(PyTypeError::new_err(
            "logp_and_grad_continuous and logp_discrete_conditional must be callable",
        ));
    }
    let doms = parse_discrete_domains(discrete_domains)?;
    let c_names = match continuous_param_names {
        Some(ns) => ns,
        None => (0..continuous_dim).map(|i| format!("x[{i}]")).collect(),
    };
    let d_names = match discrete_param_names {
        Some(ns) => ns,
        None => (0..doms.len()).map(|j| format!("z[{j}]")).collect(),
    };
    let mm = parse_mass_matrix(mass_matrix, max_rank)?;
    let dk = parse_discrete_kernel(discrete_kernel)?;
    let dso = parse_discrete_scan_order(discrete_scan_order)?;
    let mut cfg = CompoundNutsGibbsConfig {
        n_chains,
        n_warmup,
        n_draws,
        target_accept,
        max_treedepth,
        max_delta_h,
        mass_matrix: mm,
        init_step_size,
        init_continuous: None,
        init_discrete: None,
        init_radius,
        discrete_kernel: dk,
        discrete_scan_order: dso,
        n_discrete_sweeps,
        compute_log_lik,
        seed,
    };
    if let Some(ic) = init_continuous.filter(|o| !o.is_none()) {
        cfg.init_continuous = Some(extract_f64_vec_no_bool(ic, "init_continuous")?);
    }
    if let Some(id) = init_discrete.filter(|o| !o.is_none()) {
        reject_bool_sequence(id, "init_discrete")?;
        cfg.init_discrete = Some(extract_i64_vec(id)?);
    }
    let target = PyCompoundTargetAdapter {
        continuous_dim,
        continuous_names: c_names,
        discrete_domains: doms,
        discrete_names: d_names,
        logp_and_grad: logp_and_grad_continuous.clone().unbind(),
        logp_discrete: logp_discrete_conditional.clone().unbind(),
    };
    let inner = py
        .detach(|| core_sample_compound_nuts_gibbs(&target, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCompoundInferenceData { inner })
}

// ---- Differentiable Numerical Kernels: Gauss-Kronrod GK15 & DOPRI5 ODE RK45 ----

const QUAD_RESULT_KEYS: &[&str] = &[
    "value",
    "error_estimate",
    "raw_error",
    "max_component_error",
    "n_evals",
    "n_subdivisions",
    "converged",
];

/// Frozen 15-point Gauss-Kronrod quadrature result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "QuadResult",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PyQuadResult {
    inner: QuadResult<f64>,
}

impl PyReadonlyMapping for PyQuadResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(QUAD_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("value", self.inner.value)?;
        out.set_item("error_estimate", self.inner.error_estimate)?;
        out.set_item("raw_error", self.inner.raw_error)?;
        out.set_item("max_component_error", self.inner.max_component_error)?;
        out.set_item("n_evals", self.inner.n_evals)?;
        out.set_item("n_subdivisions", self.inner.n_subdivisions)?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

#[pymethods]
impl PyQuadResult {
    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    #[getter]
    fn error_estimate(&self) -> f64 {
        self.inner.error_estimate
    }

    #[getter]
    fn raw_error(&self) -> f64 {
        self.inner.raw_error
    }

    #[getter]
    fn max_component_error(&self) -> f64 {
        self.inner.max_component_error
    }

    #[getter]
    fn n_evals(&self) -> usize {
        self.inner.n_evals
    }

    #[getter]
    fn n_subdivisions(&self) -> usize {
        self.inner.n_subdivisions
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "QuadResult(value={:.12}, error_estimate={:.3e}, n_evals={})",
            self.inner.value, self.inner.error_estimate, self.inner.n_evals
        )
    }
}

/// Evaluate a single 15-point Gauss-Kronrod `(G7, K15)` rule on finite interval `[a, b]`.
#[pyfunction]
fn quad_gk15(
    py: Python<'_>,
    func: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] a: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] b: f64,
) -> PyResult<PyQuadResult> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err("func must be callable"));
    }
    let f_py: Py<PyAny> = func.clone().unbind();
    let inner = py
        .detach(|| {
            core_quad_gk15(
                |t: f64| -> SoResult<f64> {
                    Python::attach(|py_in| {
                        let v = f_py
                            .bind(py_in)
                            .call1((t,))
                            .map_err(|e| SoError::InvalidInput(format!("integrand failed: {e}")))?;
                        v.extract::<f64>().map_err(|e| {
                            SoError::InvalidInput(format!("integrand must return float: {e}"))
                        })
                    })
                },
                a,
                b,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyQuadResult { inner })
}

/// Global adaptive 15-point Gauss-Kronrod `(G7, K15)` quadrature over finite, semi-infinite,
/// or doubly-infinite domains (`a=None/-inf`, `b=None/+inf`).
#[pyfunction]
#[pyo3(signature = (func, a = None, b = None, *, abs_tol = 1e-10, rel_tol = 1e-10, max_subdivisions = 256))]
fn quad_gk15_adaptive(
    py: Python<'_>,
    func: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] a: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] b: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] abs_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] rel_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_subdivisions: usize,
) -> PyResult<PyQuadResult> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err("func must be callable"));
    }
    let domain = match (a, b) {
        (None, None) => QuadDomain::Infinite,
        (Some(av), None) if av.is_infinite() && av.is_sign_negative() => QuadDomain::Infinite,
        (None, Some(bv)) if bv.is_infinite() && bv.is_sign_positive() => QuadDomain::Infinite,
        (Some(av), Some(bv))
            if av.is_infinite()
                && av.is_sign_negative()
                && bv.is_infinite()
                && bv.is_sign_positive() =>
        {
            QuadDomain::Infinite
        }
        (None, Some(bv)) => QuadDomain::SemiInfiniteLower(bv),
        (Some(av), Some(bv)) if av.is_infinite() && av.is_sign_negative() => {
            QuadDomain::SemiInfiniteLower(bv)
        }
        (Some(av), None) => QuadDomain::SemiInfiniteUpper(av),
        (Some(av), Some(bv)) if bv.is_infinite() && bv.is_sign_positive() => {
            QuadDomain::SemiInfiniteUpper(av)
        }
        (Some(av), Some(bv)) => QuadDomain::Finite(av, bv),
    };
    let cfg = QuadConfig::builder()
        .with_abs_tol(abs_tol)
        .with_rel_tol(rel_tol)
        .with_max_subdivisions(max_subdivisions)
        .build()
        .map_err(so_err_to_py)?;
    let f_py: Py<PyAny> = func.clone().unbind();
    let inner = py
        .detach(|| {
            core_quad_gk15_adaptive(
                |t: f64| -> SoResult<f64> {
                    Python::attach(|py_in| {
                        let v = f_py
                            .bind(py_in)
                            .call1((t,))
                            .map_err(|e| SoError::InvalidInput(format!("integrand failed: {e}")))?;
                        v.extract::<f64>().map_err(|e| {
                            SoError::InvalidInput(format!("integrand must return float: {e}"))
                        })
                    })
                },
                domain,
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyQuadResult { inner })
}

struct PyOdeSystemAdapter {
    state_dim: usize,
    param_dim: usize,
    rhs: Py<PyAny>,
    jac_y: Option<Py<PyAny>>,
    jac_theta: Option<Py<PyAny>>,
    fd_eps: f64,
}

impl PyOdeSystemAdapter {
    fn eval_jac_y(&self, t: f64, y: &[f64], theta: &[f64]) -> SoResult<Mat<f64>> {
        let d = self.state_dim;
        if let Some(ref jy) = self.jac_y {
            return Python::attach(|py_in| {
                let ya = PyArray1::from_slice(py_in, y);
                let ta = PyArray1::from_slice(py_in, theta);
                let res = jy
                    .bind(py_in)
                    .call1((t, ya, ta))
                    .map_err(|e| SoError::InvalidInput(format!("jac_y failed: {e}")))?;
                let mh = extract_design_2d_no_bool(&res, "jac_y")
                    .map_err(|e| SoError::InvalidInput(format!("jac_y invalid: {e}")))?;
                let mr = mh
                    .as_mat_ref()
                    .map_err(|e| SoError::InvalidInput(format!("jac_y view invalid: {e}")))?;
                if mr.nrows() != d || mr.ncols() != d {
                    return Err(SoError::DimensionMismatch {
                        context: "jac_y shape".to_owned(),
                        expected: d * d,
                        actual: mr.nrows() * mr.ncols(),
                    });
                }
                Ok(Mat::from_fn(d, d, |r, c| mr[(r, c)]))
            });
        }
        // Central finite-difference Jacobian df/dy
        let mut jac = Mat::<f64>::zeros(d, d);
        let mut y_pert = y.to_vec();
        let mut f_plus = vec![0.0; d];
        let mut f_minus = vec![0.0; d];
        for j in 0..d {
            let h = self.fd_eps * (1.0 + y[j].abs());
            y_pert[j] = y[j] + h;
            self.rhs_f64(t, &y_pert, theta, &mut f_plus)?;
            y_pert[j] = y[j] - h;
            self.rhs_f64(t, &y_pert, theta, &mut f_minus)?;
            y_pert[j] = y[j];
            let inv_2h = 0.5 / h;
            for i in 0..d {
                jac[(i, j)] = (f_plus[i] - f_minus[i]) * inv_2h;
            }
        }
        Ok(jac)
    }

    fn eval_jac_theta(&self, t: f64, y: &[f64], theta: &[f64]) -> SoResult<Mat<f64>> {
        let d = self.state_dim;
        let p = self.param_dim;
        if p == 0 {
            return Ok(Mat::<f64>::zeros(d, 0));
        }
        if let Some(ref jt) = self.jac_theta {
            return Python::attach(|py_in| {
                let ya = PyArray1::from_slice(py_in, y);
                let ta = PyArray1::from_slice(py_in, theta);
                let res = jt
                    .bind(py_in)
                    .call1((t, ya, ta))
                    .map_err(|e| SoError::InvalidInput(format!("jac_theta failed: {e}")))?;
                let mh = extract_design_2d_no_bool(&res, "jac_theta")
                    .map_err(|e| SoError::InvalidInput(format!("jac_theta invalid: {e}")))?;
                let mr = mh
                    .as_mat_ref()
                    .map_err(|e| SoError::InvalidInput(format!("jac_theta view invalid: {e}")))?;
                if mr.nrows() != d || mr.ncols() != p {
                    return Err(SoError::DimensionMismatch {
                        context: "jac_theta shape".to_owned(),
                        expected: d * p,
                        actual: mr.nrows() * mr.ncols(),
                    });
                }
                Ok(Mat::from_fn(d, p, |r, c| mr[(r, c)]))
            });
        }
        let mut jac = Mat::<f64>::zeros(d, p);
        let mut th_pert = theta.to_vec();
        let mut f_plus = vec![0.0; d];
        let mut f_minus = vec![0.0; d];
        for k in 0..p {
            let h = self.fd_eps * (1.0 + theta[k].abs());
            th_pert[k] = theta[k] + h;
            self.rhs_f64(t, y, &th_pert, &mut f_plus)?;
            th_pert[k] = theta[k] - h;
            self.rhs_f64(t, y, &th_pert, &mut f_minus)?;
            th_pert[k] = theta[k];
            let inv_2h = 0.5 / h;
            for i in 0..d {
                jac[(i, k)] = (f_plus[i] - f_minus[i]) * inv_2h;
            }
        }
        Ok(jac)
    }
}

impl OdeSystem for PyOdeSystemAdapter {
    fn state_dim(&self) -> usize {
        self.state_dim
    }

    fn param_dim(&self) -> usize {
        self.param_dim
    }

    fn rhs_f64(&self, t: f64, y: &[f64], theta: &[f64], dy: &mut [f64]) -> SoResult<()> {
        Python::attach(|py_in| {
            let ya = PyArray1::from_slice(py_in, y);
            let ta = PyArray1::from_slice(py_in, theta);
            let res = self
                .rhs
                .bind(py_in)
                .call1((t, ya, ta))
                .map_err(|e| SoError::InvalidInput(format!("ODE rhs failed: {e}")))?;
            let v = extract_f64_vec_no_bool(&res, "rhs")
                .map_err(|e| SoError::InvalidInput(format!("ODE rhs output invalid: {e}")))?;
            if v.len() != dy.len() {
                return Err(SoError::DimensionMismatch {
                    context: "ODE rhs output".to_owned(),
                    expected: dy.len(),
                    actual: v.len(),
                });
            }
            dy.copy_from_slice(&v);
            Ok(())
        })
    }

    fn rhs_jvp(
        &self,
        t: f64,
        y: &[f64],
        y_dot: &[f64],
        theta: &[f64],
        theta_dot: &[f64],
        dy: &mut [f64],
        jvp: &mut [f64],
    ) -> SoResult<()> {
        self.rhs_f64(t, y, theta, dy)?;
        let jy = self.eval_jac_y(t, y, theta)?;
        let jt = self.eval_jac_theta(t, y, theta)?;
        let d = self.state_dim;
        let p = self.param_dim;
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += jy[(i, j)] * y_dot[j];
            }
            for k in 0..p {
                acc += jt[(i, k)] * theta_dot[k];
            }
            jvp[i] = acc;
        }
        Ok(())
    }

    fn rhs_vjp(
        &self,
        t: f64,
        y: &[f64],
        theta: &[f64],
        adj_y: &[f64],
        vjp_y: &mut [f64],
        vjp_theta: &mut [f64],
    ) -> SoResult<()> {
        let jy = self.eval_jac_y(t, y, theta)?;
        let jt = self.eval_jac_theta(t, y, theta)?;
        let d = self.state_dim;
        let p = self.param_dim;
        for j in 0..d {
            let mut acc = 0.0_f64;
            for i in 0..d {
                acc += jy[(i, j)] * adj_y[i];
            }
            vjp_y[j] = acc;
        }
        for k in 0..p {
            let mut acc = 0.0_f64;
            for i in 0..d {
                acc += jt[(i, k)] * adj_y[i];
            }
            vjp_theta[k] = acc;
        }
        Ok(())
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "constructs full OdeConfig from Python keyword parameters"
)]
fn build_ode_config(
    abs_tol: f64,
    rel_tol: f64,
    max_steps: usize,
    init_step: Option<f64>,
    min_step: f64,
    max_step: Option<f64>,
    safety: f64,
    fac_min: f64,
    fac_max: f64,
    sens_in_error_control: bool,
) -> PyResult<OdeConfig> {
    let mut b = OdeConfig::builder()
        .with_abs_tol(abs_tol)
        .with_rel_tol(rel_tol)
        .with_max_steps(max_steps)
        .with_min_step(min_step)
        .with_max_step(max_step.unwrap_or(f64::INFINITY))
        .with_safety(safety)
        .with_fac_min(fac_min)
        .with_fac_max(fac_max)
        .with_sens_in_error_control(sens_in_error_control);
    if let Some(h0) = init_step {
        b = b.with_init_step(h0);
    }
    b.build().map_err(so_err_to_py)
}

const ODE_SOLUTION_KEYS: &[&str] = &[
    "t_obs",
    "y_obs",
    "t_knots",
    "y_end",
    "n_steps",
    "n_rejected",
    "n_rhs_evals",
];

/// Frozen Dormand-Prince RK45 (`DOPRI5`) primal ODE solution handle with 4th-order `CONTD5`
/// dense Hermite interpolation (`.eval(t)`).
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "OdeSolution",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PyOdeSolution {
    inner: OdeSolution,
}

impl PyReadonlyMapping for PyOdeSolution {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ODE_SOLUTION_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("t_obs", vec_f64_to_pyarray1(py, self.inner.t_obs.clone()))?;
        out.set_item("y_obs", vec_vec_f64_to_pyarray2(py, &self.inner.y_obs)?)?;
        out.set_item(
            "t_knots",
            vec_f64_to_pyarray1(py, self.inner.trajectory.t_knots().to_vec()),
        )?;
        out.set_item(
            "y_end",
            vec_f64_to_pyarray1(py, self.inner.trajectory.y_end().to_vec()),
        )?;
        out.set_item("n_steps", self.inner.trajectory.n_steps())?;
        out.set_item("n_rejected", self.inner.trajectory.n_rejected())?;
        out.set_item("n_rhs_evals", self.inner.trajectory.n_rhs_evals())?;
        Ok(out)
    }
}

#[pymethods]
impl PyOdeSolution {
    #[getter]
    fn t_obs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_obs.clone())
    }

    #[getter]
    fn y_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.y_obs)
    }

    #[getter]
    fn t_knots<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.trajectory.t_knots().to_vec())
    }

    #[getter]
    fn y_end<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.trajectory.y_end().to_vec())
    }

    #[getter]
    fn n_steps(&self) -> usize {
        self.inner.trajectory.n_steps()
    }

    #[getter]
    fn n_rejected(&self) -> usize {
        self.inner.trajectory.n_rejected()
    }

    #[getter]
    fn n_rhs_evals(&self) -> usize {
        self.inner.trajectory.n_rhs_evals()
    }

    /// Evaluate the dense 4th-order `CONTD5` Hermite interpolant `y(t)` at any `t in [t0, t_end]`.
    fn eval<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.inner.trajectory.eval(t).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, v))
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "OdeSolution(n_obs={}, state_dim={}, n_steps={})",
            self.inner.t_obs.len(),
            self.inner.trajectory.state_dim(),
            self.inner.trajectory.n_steps()
        )
    }
}

fn mats_to_pyarray3<'py>(
    py: Python<'py>,
    mats: &[Mat<f64>],
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let m = mats.len();
    let r = mats.first().map_or(0, Mat::nrows);
    let c = mats.first().map_or(0, Mat::ncols);
    let mut flat = Vec::with_capacity(m * r * c);
    for mat in mats {
        for i in 0..r {
            for j in 0..c {
                flat.push(mat[(i, j)]);
            }
        }
    }
    PyArray1::from_vec(py, flat).reshape([m, r, c])
}

const ODE_FORWARD_SENS_KEYS: &[&str] = &[
    "t_obs",
    "y_obs",
    "dy_dy0",
    "dy_dtheta",
    "n_steps",
    "n_rejected",
];

/// Frozen Dormand-Prince RK45 forward sensitivity solution handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "OdeForwardSensResult",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PyOdeForwardSensResult {
    inner: OdeForwardSensResult,
}

impl PyReadonlyMapping for PyOdeForwardSensResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ODE_FORWARD_SENS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("t_obs", vec_f64_to_pyarray1(py, self.inner.t_obs.clone()))?;
        out.set_item("y_obs", vec_vec_f64_to_pyarray2(py, &self.inner.y_obs)?)?;
        out.set_item("dy_dy0", mats_to_pyarray3(py, &self.inner.dy_dy0)?)?;
        out.set_item("dy_dtheta", mats_to_pyarray3(py, &self.inner.dy_dtheta)?)?;
        out.set_item("n_steps", self.inner.n_steps)?;
        out.set_item("n_rejected", self.inner.n_rejected)?;
        Ok(out)
    }
}

#[pymethods]
impl PyOdeForwardSensResult {
    #[getter]
    fn t_obs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_obs.clone())
    }

    #[getter]
    fn y_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.y_obs)
    }

    #[getter]
    fn dy_dy0<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        mats_to_pyarray3(py, &self.inner.dy_dy0)
    }

    #[getter]
    fn dy_dtheta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        mats_to_pyarray3(py, &self.inner.dy_dtheta)
    }

    #[getter]
    fn n_steps(&self) -> usize {
        self.inner.n_steps
    }

    #[getter]
    fn n_rejected(&self) -> usize {
        self.inner.n_rejected
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "OdeForwardSensResult(n_obs={}, n_steps={})",
            self.inner.t_obs.len(),
            self.inner.n_steps
        )
    }
}

const ODE_ADJOINT_KEYS: &[&str] = &[
    "y_obs",
    "grad_y0",
    "grad_theta",
    "n_forward_steps",
    "n_backward_steps",
];

/// Frozen checkpointed continuous reverse adjoint ODE gradient result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "OdeAdjointResult",
    module = "statoxide.bayes"
)]
#[derive(Clone)]
struct PyOdeAdjointResult {
    inner: OdeAdjointResult,
}

impl PyReadonlyMapping for PyOdeAdjointResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ODE_ADJOINT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("y_obs", vec_vec_f64_to_pyarray2(py, &self.inner.y_obs)?)?;
        out.set_item(
            "grad_y0",
            vec_f64_to_pyarray1(py, self.inner.grad_y0.clone()),
        )?;
        out.set_item(
            "grad_theta",
            vec_f64_to_pyarray1(py, self.inner.grad_theta.clone()),
        )?;
        out.set_item("n_forward_steps", self.inner.n_forward_steps)?;
        out.set_item("n_backward_steps", self.inner.n_backward_steps)?;
        Ok(out)
    }
}

#[pymethods]
impl PyOdeAdjointResult {
    #[getter]
    fn y_obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.y_obs)
    }

    #[getter]
    fn grad_y0<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.grad_y0.clone())
    }

    #[getter]
    fn grad_theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.grad_theta.clone())
    }

    #[getter]
    fn n_forward_steps(&self) -> usize {
        self.inner.n_forward_steps
    }

    #[getter]
    fn n_backward_steps(&self) -> usize {
        self.inner.n_backward_steps
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "OdeAdjointResult(n_forward_steps={}, n_backward_steps={})",
            self.inner.n_forward_steps, self.inner.n_backward_steps
        )
    }
}

/// Integrate `dy/dt = rhs(t, y, theta)` using explicit 7-stage FSAL Dormand-Prince RK45 (`DOPRI5`)
/// with 4th-order `CONTD5` dense Hermite interpolation.
#[pyfunction]
#[pyo3(signature = (
    rhs,
    t0,
    y0,
    theta,
    t_obs,
    *,
    abs_tol = 1e-8,
    rel_tol = 1e-8,
    max_steps = 100_000,
    init_step = None,
    min_step = 1e-15,
    max_step = None,
    safety = 0.9,
    fac_min = 0.2,
    fac_max = 10.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full OdeConfig hyperparameter surface"
)]
fn ode_rk45(
    py: Python<'_>,
    rhs: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] t0: f64,
    y0: &Bound<'_, PyAny>,
    theta: &Bound<'_, PyAny>,
    t_obs: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] abs_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] rel_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_steps: usize,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] min_step: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] max_step: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] safety: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fac_min: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fac_max: f64,
) -> PyResult<PyOdeSolution> {
    if !rhs.is_callable() {
        return Err(PyTypeError::new_err("rhs must be callable"));
    }
    let y0_vec = extract_f64_vec_no_bool(y0, "y0")?;
    let th_vec = extract_f64_vec_no_bool(theta, "theta")?;
    let tobs_vec = extract_f64_vec_no_bool(t_obs, "t_obs")?;
    let cfg = build_ode_config(
        abs_tol, rel_tol, max_steps, init_step, min_step, max_step, safety, fac_min, fac_max, true,
    )?;
    let sys = PyOdeSystemAdapter {
        state_dim: y0_vec.len(),
        param_dim: th_vec.len(),
        rhs: rhs.clone().unbind(),
        jac_y: None,
        jac_theta: None,
        fd_eps: 1e-7,
    };
    let inner = py
        .detach(|| core_ode_rk45(&sys, t0, &y0_vec, &th_vec, &tobs_vec, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyOdeSolution { inner })
}

/// Integrate `dy/dt = rhs(t, y, theta)` together with forward sensitivities `dy/dy0` and `dy/dtheta`.
#[pyfunction]
#[pyo3(signature = (
    rhs,
    t0,
    y0,
    theta,
    t_obs,
    *,
    jac_y = None,
    jac_theta = None,
    fd_eps = 1e-7,
    abs_tol = 1e-8,
    rel_tol = 1e-8,
    max_steps = 100_000,
    init_step = None,
    min_step = 1e-15,
    max_step = None,
    safety = 0.9,
    fac_min = 0.2,
    fac_max = 10.0,
    sens_in_error_control = true,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full OdeConfig + optional analytic Jacobian callbacks"
)]
fn ode_rk45_forward_sens(
    py: Python<'_>,
    rhs: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] t0: f64,
    y0: &Bound<'_, PyAny>,
    theta: &Bound<'_, PyAny>,
    t_obs: &Bound<'_, PyAny>,
    jac_y: Option<&Bound<'_, PyAny>>,
    jac_theta: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fd_eps: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] abs_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] rel_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_steps: usize,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] min_step: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] max_step: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] safety: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fac_min: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fac_max: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] sens_in_error_control: bool,
) -> PyResult<PyOdeForwardSensResult> {
    if !rhs.is_callable() {
        return Err(PyTypeError::new_err("rhs must be callable"));
    }
    let y0_vec = extract_f64_vec_no_bool(y0, "y0")?;
    let th_vec = extract_f64_vec_no_bool(theta, "theta")?;
    let tobs_vec = extract_f64_vec_no_bool(t_obs, "t_obs")?;
    let cfg = build_ode_config(
        abs_tol,
        rel_tol,
        max_steps,
        init_step,
        min_step,
        max_step,
        safety,
        fac_min,
        fac_max,
        sens_in_error_control,
    )?;
    let sys = PyOdeSystemAdapter {
        state_dim: y0_vec.len(),
        param_dim: th_vec.len(),
        rhs: rhs.clone().unbind(),
        jac_y: jac_y.filter(|o| !o.is_none()).map(|o| o.clone().unbind()),
        jac_theta: jac_theta
            .filter(|o| !o.is_none())
            .map(|o| o.clone().unbind()),
        fd_eps,
    };
    let inner = py
        .detach(|| core_ode_rk45_forward_sens(&sys, t0, &y0_vec, &th_vec, &tobs_vec, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyOdeForwardSensResult { inner })
}

/// Compute checkpointed reverse continuous adjoint gradients `grad_y0` and `grad_theta` from
/// observation adjoints `adj_y_obs` of shape `(len(t_obs), state_dim)`.
#[pyfunction]
#[pyo3(signature = (
    rhs,
    t0,
    y0,
    theta,
    t_obs,
    adj_y_obs,
    *,
    jac_y = None,
    jac_theta = None,
    fd_eps = 1e-7,
    abs_tol = 1e-8,
    rel_tol = 1e-8,
    max_steps = 100_000,
    init_step = None,
    min_step = 1e-15,
    max_step = None,
    safety = 0.9,
    fac_min = 0.2,
    fac_max = 10.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full OdeConfig + optional analytic Jacobian callbacks"
)]
fn ode_rk45_adjoint(
    py: Python<'_>,
    rhs: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] t0: f64,
    y0: &Bound<'_, PyAny>,
    theta: &Bound<'_, PyAny>,
    t_obs: &Bound<'_, PyAny>,
    adj_y_obs: &Bound<'_, PyAny>,
    jac_y: Option<&Bound<'_, PyAny>>,
    jac_theta: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fd_eps: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] abs_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] rel_tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_steps: usize,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] init_step: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] min_step: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] max_step: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] safety: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fac_min: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fac_max: f64,
) -> PyResult<PyOdeAdjointResult> {
    if !rhs.is_callable() {
        return Err(PyTypeError::new_err("rhs must be callable"));
    }
    let y0_vec = extract_f64_vec_no_bool(y0, "y0")?;
    let th_vec = extract_f64_vec_no_bool(theta, "theta")?;
    let tobs_vec = extract_f64_vec_no_bool(t_obs, "t_obs")?;
    let ah = extract_design_2d_no_bool(adj_y_obs, "adj_y_obs")?;
    let ar = ah.as_mat_ref()?;
    let mut adj_rows = Vec::with_capacity(ar.nrows());
    for r in 0..ar.nrows() {
        adj_rows.push((0..ar.ncols()).map(|c| ar[(r, c)]).collect());
    }
    let cfg = build_ode_config(
        abs_tol, rel_tol, max_steps, init_step, min_step, max_step, safety, fac_min, fac_max, true,
    )?;
    let sys = PyOdeSystemAdapter {
        state_dim: y0_vec.len(),
        param_dim: th_vec.len(),
        rhs: rhs.clone().unbind(),
        jac_y: jac_y.filter(|o| !o.is_none()).map(|o| o.clone().unbind()),
        jac_theta: jac_theta
            .filter(|o| !o.is_none())
            .map(|o| o.clone().unbind()),
        fd_eps,
    };
    let inner = py
        .detach(|| core_ode_rk45_adjoint(&sys, t0, &y0_vec, &th_vec, &tobs_vec, &adj_rows, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyOdeAdjointResult { inner })
}

// ============================================================================
// Track 4 Slice 4D-2: Chipman-George-McCulloch BART (`BartModel`)
// ============================================================================

fn parse_bart_kind(name: &str) -> PyResult<BartKind> {
    match name.to_ascii_lowercase().as_str() {
        "regression" | "gaussian" | "normal" => Ok(BartKind::Regression),
        "probit" | "binary" | "classification" => Ok(BartKind::Probit),
        other => Err(PyValueError::new_err(format!(
            "invalid BART kind `{other}` (expected 'regression' or 'probit')"
        ))),
    }
}

fn bart_kind_label(kind: BartKind) -> &'static str {
    match kind {
        BartKind::Regression => "regression",
        BartKind::Probit => "probit",
    }
}

fn bart_prediction_to_dict<'py>(
    py: Python<'py>,
    pred: BartPrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("mean", vec_f64_to_pyarray1(py, pred.mean))?;
    out.set_item("latent_mean", vec_f64_to_pyarray1(py, pred.latent_mean))?;
    out.set_item("sd", vec_f64_to_pyarray1(py, pred.sd))?;
    out.set_item(
        "credible_lower",
        vec_f64_to_pyarray1(py, pred.credible_lower),
    )?;
    out.set_item(
        "credible_upper",
        vec_f64_to_pyarray1(py, pred.credible_upper),
    )?;
    out.set_item("pred_lower", vec_f64_to_pyarray1(py, pred.pred_lower))?;
    out.set_item("pred_upper", vec_f64_to_pyarray1(py, pred.pred_upper))?;
    out.set_item("alpha", pred.alpha)?;
    Ok(out)
}

const BART_RESULT_KEYS: &[&str] = &[
    "kind",
    "n_obs",
    "n_features",
    "n_trees",
    "n_chains",
    "n_warmup",
    "n_draws",
    "thin",
    "y_shift",
    "y_scale",
    "sigma_mu",
    "sigma_hat_rough",
    "prior_lambda",
    "constant_y",
    "vip",
    "accept_rate",
    "f_hat_train",
    "sigma_draws",
    "sigma_mean",
    "idata",
];

/// Frozen Chipman–George–McCulloch BART posterior ensemble handle returned by `fit_bart`.
#[pyclass(frozen, mapping, name = "BartResult", module = "statoxide.bayes")]
struct PyBartResult {
    fit: BartFit,
}

impl PyBartResult {
    fn compute_sigma_mean(&self) -> f64 {
        if self.fit.sigma_draws.is_empty() {
            return match self.fit.kind {
                BartKind::Regression => 0.0,
                BartKind::Probit => 1.0,
            };
        }
        let sum: f64 = self.fit.sigma_draws.iter().sum();
        sum / (self.fit.sigma_draws.len() as f64)
    }
}

impl PyReadonlyMapping for PyBartResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(BART_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("kind", bart_kind_label(self.fit.kind))?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_features", self.fit.n_features)?;
        out.set_item("n_trees", self.fit.config.n_trees)?;
        out.set_item("n_chains", self.fit.config.n_chains)?;
        out.set_item("n_warmup", self.fit.config.n_warmup)?;
        out.set_item("n_draws", self.fit.config.n_draws)?;
        out.set_item("thin", self.fit.config.thin)?;
        out.set_item("y_shift", self.fit.y_shift)?;
        out.set_item("y_scale", self.fit.y_scale)?;
        out.set_item("sigma_mu", self.fit.sigma_mu)?;
        out.set_item("sigma_hat_rough", self.fit.sigma_hat_rough)?;
        out.set_item("prior_lambda", self.fit.lambda)?;
        out.set_item("constant_y", self.fit.constant_y)?;
        out.set_item("vip", PyArray1::from_slice(py, &self.fit.vip))?;
        out.set_item(
            "accept_rate",
            PyArray1::from_slice(py, &self.fit.accept_rate),
        )?;
        out.set_item(
            "f_hat_train",
            PyArray1::from_slice(py, &self.fit.f_hat_train),
        )?;
        out.set_item(
            "sigma_draws",
            PyArray1::from_slice(py, &self.fit.sigma_draws),
        )?;
        out.set_item("sigma_mean", self.compute_sigma_mean())?;
        out.set_item(
            "idata",
            Py::new(
                py,
                PyInferenceData::from_idata(self.fit.inference_data.clone()),
            )?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyBartResult {
    #[getter]
    fn kind(&self) -> &'static str {
        bart_kind_label(self.fit.kind)
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.fit.n_features
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.fit.config.n_trees
    }

    #[getter]
    fn n_chains(&self) -> usize {
        self.fit.config.n_chains
    }

    #[getter]
    fn n_warmup(&self) -> usize {
        self.fit.config.n_warmup
    }

    #[getter]
    fn n_draws(&self) -> usize {
        self.fit.config.n_draws
    }

    #[getter]
    fn thin(&self) -> usize {
        self.fit.config.thin
    }

    #[getter]
    fn y_shift(&self) -> f64 {
        self.fit.y_shift
    }

    #[getter]
    fn y_scale(&self) -> f64 {
        self.fit.y_scale
    }

    #[getter]
    fn sigma_mu(&self) -> f64 {
        self.fit.sigma_mu
    }

    #[getter]
    fn sigma_hat_rough(&self) -> f64 {
        self.fit.sigma_hat_rough
    }

    #[getter]
    fn prior_lambda(&self) -> f64 {
        self.fit.lambda
    }

    #[getter]
    fn constant_y(&self) -> bool {
        self.fit.constant_y
    }

    #[getter]
    fn vip<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.vip)
    }

    #[getter]
    fn accept_rate<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.accept_rate)
    }

    #[getter]
    fn f_hat_train<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.f_hat_train)
    }

    #[getter]
    fn sigma_draws<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.sigma_draws)
    }

    #[getter]
    fn sigma_mean(&self) -> f64 {
        self.compute_sigma_mean()
    }

    #[getter]
    fn idata(&self) -> PyInferenceData {
        PyInferenceData::from_idata(self.fit.inference_data.clone())
    }

    /// Compute posterior predictive means, SDs, credible intervals, and predictive intervals.
    #[pyo3(signature = (x_new, alpha = 0.05, seed = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d_no_bool(x_new, "x_new")?;
        let xref = xh.as_mat_ref()?;
        let rng_seed = extract_opt_u64_no_bool(seed, "seed")?
            .unwrap_or_else(|| self.fit.config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
        let pred = py
            .detach(|| {
                let mut rng = SoRng::seed(rng_seed);
                self.fit.predict(xref, alpha, &mut rng)
            })
            .map_err(so_err_to_py)?;
        bart_prediction_to_dict(py, pred)
    }

    /// Compute deterministic posterior mean predictions on `x_new`.
    #[pyo3(signature = (x_new,))]
    fn predict_mean<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d_no_bool(x_new, "x_new")?;
        let xref = xh.as_mat_ref()?;
        let vals = py
            .detach(|| self.fit.predict_mean(xref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, vals))
    }

    /// Evaluate all retained posterior predictive draws on `x_new`, shape `(n_chains * n_draws, n_new)`.
    #[pyo3(signature = (x_new,))]
    fn predict_draws<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d_no_bool(x_new, "x_new")?;
        let xref = xh.as_mat_ref()?;
        let draws = py
            .detach(|| self.fit.predict_draws(xref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, draws.as_ref())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.mapping_dict(py)
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_getitem(self, py, key)
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        mapping_contains(self, py, key)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        mapping_len(self, py)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        mapping_iter(self, py)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_keys(self, py)
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_values(self, py)
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mapping_items(self, py)
    }

    #[pyo3(signature = (key, default = None))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "BartResult(kind='{}', n_obs={}, n_features={}, n_trees={}, n_chains={}, n_draws={}, sigma_mean={:.4})",
            bart_kind_label(self.fit.kind),
            self.fit.n_obs,
            self.fit.n_features,
            self.fit.config.n_trees,
            self.fit.config.n_chains,
            self.fit.config.n_draws,
            self.compute_sigma_mean(),
        )
    }
}

/// Fit Chipman–George–McCulloch (2010) Bayesian Additive Regression Trees (BART)
/// for Gaussian regression (`kind="regression"`) or Albert–Chib binary probit
/// classification (`kind="probit"`).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    kind = "regression",
    n_trees = 200,
    n_chains = 4,
    n_warmup = 500,
    n_draws = 500,
    thin = 1,
    alpha = 0.95,
    beta = 2.0,
    k = 2.0,
    nu = 3.0,
    q = 0.90,
    numcut = 100,
    min_leaf_obs = 5,
    compute_log_lik = true,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full BartConfig hyperparameter surface"
)]
fn fit_bart(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kind: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_trees: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_chains: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_warmup: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_draws: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] thin: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] beta: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] k: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] nu: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] q: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] numcut: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] min_leaf_obs: usize,
    #[pyo3(from_py_with = extract_strict_bool_py)] compute_log_lik: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyBartResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xref = xh.as_mat_ref()?;
    let yh = extract_array1_f64_no_bool(y, "y")?;
    let yslice = yh.as_slice()?;
    let bart_kind = parse_bart_kind(kind)?;
    let cfg = BartConfig::builder()
        .with_kind(bart_kind)
        .with_n_trees(n_trees)
        .with_n_chains(n_chains)
        .with_n_warmup(n_warmup)
        .with_n_draws(n_draws)
        .with_thin(thin)
        .with_alpha(alpha)
        .with_beta(beta)
        .with_k(k)
        .with_nu(nu)
        .with_q(q)
        .with_numcut(numcut)
        .with_min_leaf_obs(min_leaf_obs)
        .with_compute_log_lik(compute_log_lik)
        .with_seed(seed)
        .build()
        .map_err(so_err_to_py)?;
    let fit = py
        .detach(|| BartModel::fit(xref, yslice, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyBartResult { fit })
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
    sub.add_class::<PyBayesFormulaModel>()?;
    // Wave C2 Composable GP classes
    sub.add_class::<PyGpKernel>()?;
    sub.add_class::<PyMarkovKernel1d>()?;
    sub.add_class::<PyHsgpHandle>()?;
    sub.add_class::<PyExactGpResult>()?;
    sub.add_class::<PyHsgpResult>()?;
    sub.add_class::<PyQuasiseparableGp1dResult>()?;
    sub.add_class::<PySparseGpResult>()?;
    // Wave C3/D1 SMC-ABC, Compound NUTS+Gibbs, Quad GK15 & ODE RK45 classes
    sub.add_class::<PySmcAbcResult>()?;
    sub.add_class::<PyDiscreteGibbsResult>()?;
    sub.add_class::<PyCompoundInferenceData>()?;
    sub.add_class::<PyQuadResult>()?;
    sub.add_class::<PyOdeSolution>()?;
    sub.add_class::<PyOdeForwardSensResult>()?;
    sub.add_class::<PyOdeAdjointResult>()?;
    // Track 4 Slice 4D-2 BART classes
    sub.add_class::<PyBartResult>()?;
    // Track 5C frozen rich result handles
    sub.add_class::<PyBayesFitResult>()?;
    sub.add_class::<PyPsisLooResult>()?;
    sub.add_class::<PyPsisSmoothResult>()?;
    sub.add_class::<PyWaicResult>()?;
    sub.add_class::<PyModelComparisonResult>()?;
    sub.add_class::<PyBayesFactorResult>()?;
    sub.add_class::<PySavageDickeyResult>()?;
    sub.add_class::<PyMarginalLaplaceEvalResult>()?;
    sub.add_class::<PyMarginalLaplaceResult>()?;
    sub.add_class::<PySbcResult>()?;
    sub.add_class::<PyLooPitResult>()?;
    sub.add_class::<PyBhCalibrationResult>()?;
    sub.add_class::<PyGpObjectiveGradResult>()?;
    // Module-level MCMC, Sparse Laplace & Formula PPL entrypoints
    sub.add_function(wrap_pyfunction!(sample_walnuts, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_mclmc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(eval_marginal_laplace, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_marginal_laplace, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_bayes_formula, &sub)?)?;
    // Wave C2 Composable GP entrypoints
    sub.add_function(wrap_pyfunction!(fit_exact_gp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(exact_gp_lml_and_grad, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hsgp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hsgp_spectral_density, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hsgp_rq_spectral_density_quad, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_quasiseparable_gp1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quasiseparable_gp1d_lml_and_grad, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sparse_gp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sparse_gp_objective_and_grad, &sub)?)?;
    // Calibration diagnostics suite
    sub.add_function(wrap_pyfunction!(sbc_from_ranks, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sbc_from_draws, &sub)?)?;
    sub.add_function(wrap_pyfunction!(loo_pit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(loo_pit_continuous, &sub)?)?;
    sub.add_function(wrap_pyfunction!(loo_pit_discrete, &sub)?)?;
    sub.add_function(wrap_pyfunction!(loo_pit_discrete_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ess_adjusted_bh_test, &sub)?)?;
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
    // Wave C3/D1 SMC-ABC, Compound NUTS+Gibbs, Quad GK15 & ODE RK45 entrypoints
    sub.add_function(wrap_pyfunction!(sample_smc_abc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_discrete_gibbs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_compound_nuts_gibbs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quad_gk15, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quad_gk15_adaptive, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ode_rk45, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ode_rk45_forward_sens, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ode_rk45_adjoint, &sub)?)?;
    // Track 4 Slice 4D-2 BART entrypoints
    sub.add_function(wrap_pyfunction!(fit_bart, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.bayes", &sub)?;
    Ok(())
}
