//! Python bindings (`statoxide.multivar`) for `so-multivar`.
//!
//! Exposes zero-copy NumPy and Arrow PyCapsule tabular wrappers with GIL release
//! (`py.detach`) for PCA (exact SVD, HMT randomized, probabilistic, sparse),
//! Exploratory Factor Analysis, Canonical Correlation Analysis, lavaan-style
//! Structural Equation Modeling (raw data & sufficient-statistic covariance),
//! Hotelling's $T^2$, one-way MANOVA, Box's $M$, Mardia & Henze–Zirkler MVN tests,
//! regularized LDA/QDA, Gaussian Mixture Models, Ledoit–Wolf/OAS/Graphical Lasso,
//! elliptical/Archimedean/vine copulas, and Extreme Value Theory (GEV, GPD, MRL,
//! Hill, Pickands).

use std::collections::BTreeMap;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use so_core::{CoefficientRow, ColumnView, ConfInt, MissingPolicy, SoRng, SummaryTable, Table};
use so_linalg::{Mat, validate_finite_mat};
use so_multivar::{
    BivariateCopula, BivariateCopulaFamily, BoxMResult, CanonicalTest, Cca, EvtMethod,
    FactorAnalysis, FactorAnalysisConfig, FactorMethod, FactorRotation, FactorScoreMethod, FastIca,
    FastIcaConfig, GaussianCopula, GaussianMixture, GevFit, GmmConfig, GmmCovType, GpdFit,
    GraphicalLassoResult, HenzeZirklerResult, HotellingResult, IcaAlgorithm, IcaFun, LdaModel,
    LowOverlapPolicy, LowRankLedoitWolfResult, ManovaResult, ManovaStat, MardiaTestResult,
    MeanResidualLifePoint, Pca, PcaConfig, PlsRegression, ProbabilisticPca, QdaModel,
    RandomizedPca, ReturnLevelResult, SemConfig, SemEstimator, SemFit, SemModel, SemModelSpec,
    SemOperator, SemSeKind, ShrinkageCovResult, SparsePca, StudentTCopula, TailIndexEstimate,
    VineCopula, VineCriterion, VineStructure,
};

use crate::arrow_bridge::extract_table;
use crate::numpy_bridge::{
    Array1F64, Array2F64, ScalarOrArray1, extract_design_2d, extract_usize_vec, mat_to_pyarray2,
    reject_numpy_masked, resolve_broadcast_len, vec_f64_to_pyarray1, vec_mat_to_pyarray3,
    vec_usize_to_pyarray1,
};
use crate::result_common::{
    PySummaryTable, build_normal_summary_table, compute_confint_matrix, dict_to_pandas,
    dict_to_polars, extract_f64_no_bool_py, extract_opt_usize_no_bool_py, extract_usize_no_bool_py,
    parse_opt_missing_policy, weight_kind_label,
};
use crate::{parse_typed_weights, so_err_to_py};

// ============================================================================
// Enum parsing & formatting helpers
// ============================================================================

fn parse_factor_method(name: &str) -> PyResult<FactorMethod> {
    match name.to_ascii_lowercase().as_str() {
        "ml" | "mle" => Ok(FactorMethod::Ml),
        "paf" | "principal_axis" | "principal-axis" => Ok(FactorMethod::Paf),
        "minres" | "min_res" | "min-res" | "uls" => Ok(FactorMethod::MinRes),
        other => Err(PyValueError::new_err(format!(
            "invalid factor method `{other}` (expected 'ml', 'paf', or 'minres')"
        ))),
    }
}

fn factor_method_label(m: FactorMethod) -> &'static str {
    match m {
        FactorMethod::Ml => "ml",
        FactorMethod::Paf => "paf",
        FactorMethod::MinRes => "minres",
    }
}

fn parse_factor_rotation(name: &str) -> PyResult<FactorRotation> {
    match name.to_ascii_lowercase().as_str() {
        "none" | "unrotated" => Ok(FactorRotation::None),
        "varimax" => Ok(FactorRotation::Varimax),
        "promax" => Ok(FactorRotation::Promax),
        "oblimin" | "quartimin" => Ok(FactorRotation::Oblimin),
        other => Err(PyValueError::new_err(format!(
            "invalid factor rotation `{other}` (expected 'none', 'varimax', 'promax', or 'oblimin')"
        ))),
    }
}

fn factor_rotation_label(r: FactorRotation) -> &'static str {
    match r {
        FactorRotation::None => "none",
        FactorRotation::Varimax => "varimax",
        FactorRotation::Promax => "promax",
        FactorRotation::Oblimin => "oblimin",
    }
}

fn parse_factor_score_method(name: &str) -> PyResult<FactorScoreMethod> {
    match name.to_ascii_lowercase().as_str() {
        "regression" | "thomson" => Ok(FactorScoreMethod::Regression),
        "bartlett" | "gls" => Ok(FactorScoreMethod::Bartlett),
        other => Err(PyValueError::new_err(format!(
            "invalid factor score_method `{other}` (expected 'regression' or 'bartlett')"
        ))),
    }
}

fn parse_sem_estimator(name: &str) -> PyResult<SemEstimator> {
    match name.to_ascii_lowercase().as_str() {
        "ml" | "mle" => Ok(SemEstimator::Ml),
        "gls" => Ok(SemEstimator::Gls),
        "uls" => Ok(SemEstimator::Uls),
        "dwls" | "wls" => Ok(SemEstimator::Dwls),
        other => Err(PyValueError::new_err(format!(
            "invalid SEM estimator `{other}` (expected 'ml', 'gls', 'uls', or 'dwls')"
        ))),
    }
}

fn sem_estimator_label(e: SemEstimator) -> &'static str {
    match e {
        SemEstimator::Ml => "ml",
        SemEstimator::Gls => "gls",
        SemEstimator::Uls => "uls",
        SemEstimator::Dwls => "dwls",
    }
}

fn parse_sem_se(name: &str) -> PyResult<SemSeKind> {
    match name.to_ascii_lowercase().as_str() {
        "expected" | "standard" => Ok(SemSeKind::Expected),
        "observed" => Ok(SemSeKind::Observed),
        "robust" | "satorra_bentler" | "satorra-bentler" | "sb" | "mlm" => Ok(SemSeKind::Robust),
        other => Err(PyValueError::new_err(format!(
            "invalid SEM se `{other}` (expected 'expected', 'observed', or 'robust')"
        ))),
    }
}

fn sem_se_label(s: SemSeKind) -> &'static str {
    match s {
        SemSeKind::Expected => "expected",
        SemSeKind::Observed => "observed",
        SemSeKind::Robust => "robust",
    }
}

fn sem_op_label(op: SemOperator) -> &'static str {
    match op {
        SemOperator::Measure => "=~",
        SemOperator::Regress => "~",
        SemOperator::Covariance => "~~",
    }
}

fn parse_gmm_cov_type(name: &str) -> PyResult<GmmCovType> {
    match name.to_ascii_lowercase().as_str() {
        "full" => Ok(GmmCovType::Full),
        "tied" => Ok(GmmCovType::Tied),
        "diag" | "diagonal" => Ok(GmmCovType::Diag),
        "spherical" | "isotropic" => Ok(GmmCovType::Spherical),
        other => Err(PyValueError::new_err(format!(
            "invalid GMM cov_type `{other}` (expected 'full', 'tied', 'diag', or 'spherical')"
        ))),
    }
}

fn gmm_cov_type_label(c: GmmCovType) -> &'static str {
    match c {
        GmmCovType::Full => "full",
        GmmCovType::Tied => "tied",
        GmmCovType::Diag => "diag",
        GmmCovType::Spherical => "spherical",
    }
}

fn parse_bivar_copula_family(name: &str) -> PyResult<BivariateCopulaFamily> {
    match name.to_ascii_lowercase().as_str() {
        "independence" | "indep" => Ok(BivariateCopulaFamily::Independence),
        "gaussian" | "normal" => Ok(BivariateCopulaFamily::Gaussian),
        "student_t" | "student-t" | "t" => Ok(BivariateCopulaFamily::StudentT),
        "clayton" => Ok(BivariateCopulaFamily::Clayton),
        "gumbel" => Ok(BivariateCopulaFamily::Gumbel),
        "frank" => Ok(BivariateCopulaFamily::Frank),
        "joe" => Ok(BivariateCopulaFamily::Joe),
        other => Err(PyValueError::new_err(format!(
            "invalid bivariate copula family `{other}` (expected 'independence', 'gaussian', 'student_t', 'clayton', 'gumbel', 'frank', or 'joe')"
        ))),
    }
}

fn bivar_copula_family_and_params<'py>(
    py: Python<'py>,
    cop: BivariateCopula,
) -> PyResult<(&'static str, Bound<'py, PyDict>, usize)> {
    let params = PyDict::new(py);
    let (label, k) = match cop {
        BivariateCopula::Independence => ("independence", 0usize),
        BivariateCopula::Gaussian { rho } => {
            params.set_item("rho", rho)?;
            ("gaussian", 1)
        }
        BivariateCopula::StudentT { rho, df } => {
            params.set_item("rho", rho)?;
            params.set_item("df", df)?;
            ("student_t", 2)
        }
        BivariateCopula::Clayton { theta } => {
            params.set_item("theta", theta)?;
            ("clayton", 1)
        }
        BivariateCopula::Gumbel { theta } => {
            params.set_item("theta", theta)?;
            ("gumbel", 1)
        }
        BivariateCopula::Frank { theta } => {
            params.set_item("theta", theta)?;
            ("frank", 1)
        }
        BivariateCopula::Joe { theta } => {
            params.set_item("theta", theta)?;
            ("joe", 1)
        }
    };
    Ok((label, params, k))
}

fn parse_vine_structure(name: &str) -> PyResult<VineStructure> {
    match name.to_ascii_lowercase().as_str() {
        "r_vine" | "r-vine" | "rvine" => Ok(VineStructure::RVine),
        "c_vine" | "c-vine" | "cvine" => Ok(VineStructure::CVine),
        "d_vine" | "d-vine" | "dvine" => Ok(VineStructure::DVine),
        other => Err(PyValueError::new_err(format!(
            "invalid vine structure `{other}` (expected 'r_vine', 'c_vine', or 'd_vine')"
        ))),
    }
}

fn vine_structure_label(s: VineStructure) -> &'static str {
    match s {
        VineStructure::RVine => "r_vine",
        VineStructure::CVine => "c_vine",
        VineStructure::DVine => "d_vine",
    }
}

fn parse_vine_criterion(name: &str) -> PyResult<VineCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "aic" => Ok(VineCriterion::Aic),
        "bic" => Ok(VineCriterion::Bic),
        other => Err(PyValueError::new_err(format!(
            "invalid vine criterion `{other}` (expected 'aic' or 'bic')"
        ))),
    }
}

fn vine_criterion_label(c: VineCriterion) -> &'static str {
    match c {
        VineCriterion::Aic => "aic",
        VineCriterion::Bic => "bic",
    }
}

fn parse_evt_method(name: &str) -> PyResult<EvtMethod> {
    match name.to_ascii_lowercase().as_str() {
        "mle" | "ml" => Ok(EvtMethod::Mle),
        "pwm" | "lmoments" | "l_moments" => Ok(EvtMethod::Pwm),
        "mom" | "moments" => Ok(EvtMethod::Mom),
        other => Err(PyValueError::new_err(format!(
            "invalid EVT method `{other}` (expected 'mle', 'pwm', or 'mom')"
        ))),
    }
}

fn evt_method_label(m: EvtMethod) -> &'static str {
    match m {
        EvtMethod::Mle => "mle",
        EvtMethod::Pwm => "pwm",
        EvtMethod::Mom => "mom",
    }
}

fn parse_ica_algorithm(name: &str) -> PyResult<IcaAlgorithm> {
    match name.to_ascii_lowercase().as_str() {
        "parallel" | "symmetric" => Ok(IcaAlgorithm::Parallel),
        "deflation" | "sequential" => Ok(IcaAlgorithm::Deflation),
        other => Err(PyValueError::new_err(format!(
            "invalid FastICA algorithm `{other}` (expected 'parallel' or 'deflation')"
        ))),
    }
}

fn ica_algorithm_label(a: IcaAlgorithm) -> &'static str {
    match a {
        IcaAlgorithm::Parallel => "parallel",
        IcaAlgorithm::Deflation => "deflation",
    }
}

fn parse_ica_fun(name: &str) -> PyResult<IcaFun> {
    match name.to_ascii_lowercase().as_str() {
        "logcosh" | "log_cosh" | "tanh" => Ok(IcaFun::Logcosh),
        "exp" | "gauss" | "gaussian" => Ok(IcaFun::Exp),
        "cube" | "cubic" | "kurtosis" => Ok(IcaFun::Cube),
        other => Err(PyValueError::new_err(format!(
            "invalid FastICA fun `{other}` (expected 'logcosh', 'exp', or 'cube')"
        ))),
    }
}

fn ica_fun_label(f: IcaFun) -> &'static str {
    match f {
        IcaFun::Logcosh => "logcosh",
        IcaFun::Exp => "exp",
        IcaFun::Cube => "cube",
    }
}

fn parse_low_overlap_policy(name: &str) -> PyResult<LowOverlapPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "error" | "raise" => Ok(LowOverlapPolicy::Error),
        "zero_off_diag" | "zero-off-diag" | "zero" => Ok(LowOverlapPolicy::ZeroOffDiag),
        other => Err(PyValueError::new_err(format!(
            "invalid low_overlap policy `{other}` (expected 'error' or 'zero_off_diag')"
        ))),
    }
}

fn build_bivar_copula(
    family: &str,
    theta: Option<f64>,
    rho: Option<f64>,
    df: Option<f64>,
) -> PyResult<BivariateCopula> {
    match parse_bivar_copula_family(family)? {
        BivariateCopulaFamily::Independence => Ok(BivariateCopula::Independence),
        BivariateCopulaFamily::Gaussian => {
            let r = rho
                .ok_or_else(|| PyValueError::new_err("Gaussian bivariate copula requires `rho`"))?;
            Ok(BivariateCopula::Gaussian { rho: r })
        }
        BivariateCopulaFamily::StudentT => {
            let r = rho.ok_or_else(|| {
                PyValueError::new_err("Student-t bivariate copula requires `rho`")
            })?;
            let d = df
                .ok_or_else(|| PyValueError::new_err("Student-t bivariate copula requires `df`"))?;
            Ok(BivariateCopula::StudentT { rho: r, df: d })
        }
        BivariateCopulaFamily::Clayton => {
            let t = theta.ok_or_else(|| {
                PyValueError::new_err("Clayton bivariate copula requires `theta`")
            })?;
            Ok(BivariateCopula::Clayton { theta: t })
        }
        BivariateCopulaFamily::Gumbel => {
            let t = theta
                .ok_or_else(|| PyValueError::new_err("Gumbel bivariate copula requires `theta`"))?;
            Ok(BivariateCopula::Gumbel { theta: t })
        }
        BivariateCopulaFamily::Frank => {
            let t = theta
                .ok_or_else(|| PyValueError::new_err("Frank bivariate copula requires `theta`"))?;
            Ok(BivariateCopula::Frank { theta: t })
        }
        BivariateCopulaFamily::Joe => {
            let t = theta
                .ok_or_else(|| PyValueError::new_err("Joe bivariate copula requires `theta`"))?;
            Ok(BivariateCopula::Joe { theta: t })
        }
    }
}

fn extract_cov_stack_3d(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Mat<f64>>> {
    reject_numpy_masked(obj, "covariances")?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let shape = arr.shape();
        let (k, r, c) = (shape[0], shape[1], shape[2]);
        let view = arr.as_array();
        let mut mats = Vec::with_capacity(k);
        for comp in 0..k {
            mats.push(Mat::from_fn(r, c, |i, j| view[(comp, i, j)]));
        }
        return Ok(mats);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f32>>() {
        let shape = arr.shape();
        let (k, r, c) = (shape[0], shape[1], shape[2]);
        let view = arr.as_array();
        let mut mats = Vec::with_capacity(k);
        for comp in 0..k {
            mats.push(Mat::from_fn(r, c, |i, j| f64::from(view[(comp, i, j)])));
        }
        return Ok(mats);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "covariances must be a 3D float array of shape (K, p, p) or sequence of 2D (p, p) matrices",
        )
    })?;
    let mut mats = Vec::new();
    for item in iter {
        let elem = item?;
        let mh = Array2F64::extract(&elem)?;
        mats.push(mh.as_mat_ref()?.to_owned_mat());
    }
    Ok(mats)
}

fn table_to_sem_matrix(table: &Table, spec: &SemModelSpec) -> PyResult<(Mat<f64>, Vec<String>)> {
    let view = table.as_view();
    let n = view.nrows();
    let names = spec.observed_vars.clone();
    let p = names.len();
    let mut cols_f64: Vec<Vec<f64>> = Vec::with_capacity(p);
    for col_name in &names {
        let col = view.column(col_name).map_err(so_err_to_py)?;
        let vals: Vec<f64> = match col {
            ColumnView::F64(s) => s.to_vec(),
            ColumnView::I64(s) => s.iter().map(|&v| v as f64).collect(),
            ColumnView::Bool(s) => s.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect(),
            ColumnView::Categorical { .. } => {
                return Err(PyTypeError::new_err(format!(
                    "SEM observed variable `{col_name}` must be numeric, got categorical column"
                )));
            }
        };
        cols_f64.push(vals);
    }
    let mat = Mat::from_fn(n, p, |i, j| cols_f64[j][i]);
    Ok((mat, names))
}

// ============================================================================
// Result struct -> Python dict helpers
// ============================================================================

fn hotelling_to_dict<'py>(py: Python<'py>, r: HotellingResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("t2_stat", r.t2_stat)?;
    out.set_item("f_stat", r.f_stat)?;
    out.set_item("df1", r.df1)?;
    out.set_item("df2", r.df2)?;
    out.set_item("p_value", r.p_value)?;
    out.set_item("mean_diff", vec_f64_to_pyarray1(py, r.mean_diff))?;
    Ok(out)
}

fn manova_stat_to_dict<'py>(py: Python<'py>, s: ManovaStat) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("value", s.value)?;
    out.set_item("f_stat", s.f_stat)?;
    out.set_item("df1", s.df1)?;
    out.set_item("df2", s.df2)?;
    out.set_item("p_value", s.p_value)?;
    Ok(out)
}

fn shrinkage_cov_to_dict<'py>(
    py: Python<'py>,
    r: ShrinkageCovResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("covariance", mat_to_pyarray2(py, r.covariance.as_ref())?)?;
    out.set_item("shrinkage", r.shrinkage)?;
    out.set_item("target_scale", r.target_scale)?;
    Ok(out)
}

fn return_level_to_dict<'py>(
    py: Python<'py>,
    r: ReturnLevelResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("return_period", r.return_period)?;
    out.set_item("level", r.level)?;
    out.set_item("std_err", r.std_error)?;
    out.set_item("ci_lower", r.ci_lower)?;
    out.set_item("ci_upper", r.ci_upper)?;
    out.set_item("alpha", r.alpha)?;
    Ok(out)
}

fn tail_index_to_dict<'py>(py: Python<'py>, r: TailIndexEstimate) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("k", r.k)?;
    out.set_item("gamma", r.gamma)?;
    out.set_item("tail_alpha", r.tail_alpha)?;
    out.set_item("std_err", r.std_error)?;
    out.set_item("ci_lower", r.ci_lower)?;
    out.set_item("ci_upper", r.ci_upper)?;
    Ok(out)
}

fn sem_params_to_pylist<'py>(py: Python<'py>, fit: &SemFit) -> PyResult<Bound<'py, PyList>> {
    let params_list = PyList::empty(py);
    for p in &fit.params {
        let d = PyDict::new(py);
        d.set_item("lhs", &p.lhs)?;
        d.set_item("op", sem_op_label(p.op))?;
        d.set_item("rhs", &p.rhs)?;
        d.set_item("free", p.free)?;
        d.set_item("param_index", p.param_index)?;
        d.set_item("estimate", p.estimate)?;
        d.set_item("se", p.std_error)?;
        d.set_item("z_value", p.z_value)?;
        d.set_item("p_value", p.p_value)?;
        d.set_item("std_all", p.std_all)?;
        params_list.append(d)?;
    }
    Ok(params_list)
}

fn sem_mi_to_pylist<'py>(py: Python<'py>, fit: &SemFit) -> PyResult<Bound<'py, PyList>> {
    let mi_list = PyList::empty(py);
    for m in &fit.modification_indices {
        let d = PyDict::new(py);
        d.set_item("lhs", &m.lhs)?;
        d.set_item("op", sem_op_label(m.op))?;
        d.set_item("rhs", &m.rhs)?;
        d.set_item("mi", m.mi)?;
        d.set_item("epc", m.epc)?;
        mi_list.append(d)?;
    }
    Ok(mi_list)
}

fn sem_fit_indices_to_dict<'py>(py: Python<'py>, fit: &SemFit) -> PyResult<Bound<'py, PyDict>> {
    let fi = &fit.fit_indices;
    let fi_dict = PyDict::new(py);
    fi_dict.set_item("chi2", fi.chi2)?;
    fi_dict.set_item("df", fi.df)?;
    fi_dict.set_item("p_value", fi.p_value)?;
    fi_dict.set_item("baseline_chi2", fi.baseline_chi2)?;
    fi_dict.set_item("baseline_df", fi.baseline_df)?;
    fi_dict.set_item("cfi", fi.cfi)?;
    fi_dict.set_item("tli", fi.tli)?;
    fi_dict.set_item("rmsea", fi.rmsea)?;
    fi_dict.set_item("rmsea_ci_lower", fi.rmsea_ci_lower)?;
    fi_dict.set_item("rmsea_ci_upper", fi.rmsea_ci_upper)?;
    fi_dict.set_item("srmr", fi.srmr)?;
    fi_dict.set_item("log_likelihood", fi.log_likelihood)?;
    fi_dict.set_item("aic", fi.aic)?;
    fi_dict.set_item("bic", fi.bic)?;
    fi_dict.set_item("sb_scaling_factor", fi.sb_scaling_factor)?;
    fi_dict.set_item("sb_chi2", fi.sb_chi2)?;
    fi_dict.set_item("sb_p_value", fi.sb_p_value)?;
    Ok(fi_dict)
}

fn sem_fit_to_dict<'py>(py: Python<'py>, fit: &SemFit) -> PyResult<Bound<'py, PyDict>> {
    let params_list = sem_params_to_pylist(py, fit)?;
    let mi_list = sem_mi_to_pylist(py, fit)?;
    let fi_dict = sem_fit_indices_to_dict(py, fit)?;
    let fi = &fit.fit_indices;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_observed", fit.n_observed)?;
    out.set_item("n_latent", fit.n_latent)?;
    out.set_item("n_free_params", fit.n_free_params)?;
    out.set_item("estimator", sem_estimator_label(fit.estimator))?;
    out.set_item("se", sem_se_label(fit.se_kind))?;
    out.set_item("observed_vars", fit.observed_vars.clone())?;
    out.set_item("latent_vars", fit.latent_vars.clone())?;
    out.set_item("params", params_list)?;
    out.set_item("free_theta", PyArray1::from_slice(py, &fit.free_theta))?;
    out.set_item("param_vcov", mat_to_pyarray2(py, fit.param_vcov.as_ref())?)?;
    out.set_item("sample_cov", mat_to_pyarray2(py, fit.sample_cov.as_ref())?)?;
    out.set_item(
        "implied_cov",
        mat_to_pyarray2(py, fit.implied_cov.as_ref())?,
    )?;
    out.set_item("ram_a", mat_to_pyarray2(py, fit.ram_a.as_ref())?)?;
    out.set_item("ram_s", mat_to_pyarray2(py, fit.ram_s.as_ref())?)?;
    out.set_item("discrepancy", fit.discrepancy)?;
    out.set_item("fit_indices", fi_dict)?;
    out.set_item("chi2", fi.chi2)?;
    out.set_item("df", fi.df)?;
    out.set_item("p_value", fi.p_value)?;
    out.set_item("baseline_chi2", fi.baseline_chi2)?;
    out.set_item("baseline_df", fi.baseline_df)?;
    out.set_item("cfi", fi.cfi)?;
    out.set_item("tli", fi.tli)?;
    out.set_item("rmsea", fi.rmsea)?;
    out.set_item("rmsea_ci_lower", fi.rmsea_ci_lower)?;
    out.set_item("rmsea_ci_upper", fi.rmsea_ci_upper)?;
    out.set_item("srmr", fi.srmr)?;
    out.set_item("log_likelihood", fi.log_likelihood)?;
    out.set_item("aic", fi.aic)?;
    out.set_item("bic", fi.bic)?;
    out.set_item("sb_scaling_factor", fi.sb_scaling_factor)?;
    out.set_item("sb_chi2", fi.sb_chi2)?;
    out.set_item("sb_p_value", fi.sb_p_value)?;
    out.set_item("modification_indices", mi_list)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(out)
}

/// Frozen Structural Equation Modeling (SEM) result handle returned by `fit_sem`.
#[pyclass(frozen, name = "SemResult", module = "statoxide.multivar")]
struct PySemResult {
    fit: SemFit,
}

impl PySemResult {
    fn build_summary_table(&self) -> SummaryTable {
        let fi = &self.fit.fit_indices;
        let metadata = vec![
            (
                "Estimator".to_owned(),
                sem_estimator_label(self.fit.estimator).to_owned(),
            ),
            ("SE".to_owned(), sem_se_label(self.fit.se_kind).to_owned()),
            ("Observations".to_owned(), format!("{}", self.fit.n_obs)),
            (
                "Free parameters".to_owned(),
                format!("{}", self.fit.n_free_params),
            ),
            (
                "Chi2 (df)".to_owned(),
                format!("{:.4} ({}, p = {:.4})", fi.chi2, fi.df, fi.p_value),
            ),
            ("CFI".to_owned(), format!("{:.4}", fi.cfi)),
            ("TLI".to_owned(), format!("{:.4}", fi.tli)),
            ("RMSEA".to_owned(), format!("{:.4}", fi.rmsea)),
            ("SRMR".to_owned(), format!("{:.4}", fi.srmr)),
            ("AIC".to_owned(), format!("{:.4}", fi.aic)),
            ("BIC".to_owned(), format!("{:.4}", fi.bic)),
        ];
        let mut names = Vec::with_capacity(self.fit.params.len());
        let mut ests = Vec::with_capacity(self.fit.params.len());
        let mut ses = Vec::with_capacity(self.fit.params.len());
        let mut stats = Vec::with_capacity(self.fit.params.len());
        let mut pvals = Vec::with_capacity(self.fit.params.len());
        for p in &self.fit.params {
            names.push(format!("{} {} {}", p.lhs, sem_op_label(p.op), p.rhs));
            ests.push(p.estimate);
            ses.push(p.std_error);
            stats.push(p.z_value);
            pvals.push(p.p_value);
        }
        let notes = vec![format!(
            "Converged: {} ({} iterations)",
            self.fit.converged, self.fit.iterations
        )];
        build_normal_summary_table(
            "Structural Equation Model (SEM) Results",
            metadata,
            &names,
            &ests,
            &ses,
            &stats,
            &pvals,
            notes,
        )
    }

    fn build_tidy_dict<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let n = self.fit.params.len();
        let mut terms = Vec::with_capacity(n);
        let mut lhs = Vec::with_capacity(n);
        let mut op = Vec::with_capacity(n);
        let mut rhs = Vec::with_capacity(n);
        let mut free = Vec::with_capacity(n);
        let mut ests = Vec::with_capacity(n);
        let mut ses = Vec::with_capacity(n);
        let mut stats = Vec::with_capacity(n);
        let mut pvals = Vec::with_capacity(n);
        let mut std_all = Vec::with_capacity(n);
        for p in &self.fit.params {
            let op_s = sem_op_label(p.op);
            terms.push(format!("{} {} {}", p.lhs, op_s, p.rhs));
            lhs.push(p.lhs.clone());
            op.push(op_s.to_owned());
            rhs.push(p.rhs.clone());
            free.push(p.free);
            ests.push(p.estimate);
            ses.push(p.std_error);
            stats.push(p.z_value);
            pvals.push(p.p_value);
            std_all.push(p.std_all);
        }
        let out = PyDict::new(py);
        out.set_item("term", terms)?;
        out.set_item("lhs", lhs)?;
        out.set_item("op", op)?;
        out.set_item("rhs", rhs)?;
        out.set_item("free", free)?;
        out.set_item("estimate", PyArray1::from_slice(py, &ests))?;
        out.set_item("std_error", PyArray1::from_slice(py, &ses))?;
        out.set_item("statistic", PyArray1::from_slice(py, &stats))?;
        out.set_item("p_value", PyArray1::from_slice(py, &pvals))?;
        out.set_item("std_all", PyArray1::from_slice(py, &std_all))?;
        if conf_int {
            let ci = compute_confint_matrix(&ests, &ses, None, level).map_err(so_err_to_py)?;
            let p = ci.nrows();
            let lo: Vec<f64> = (0..p).map(|j| ci[(j, 0)]).collect();
            let hi: Vec<f64> = (0..p).map(|j| ci[(j, 1)]).collect();
            out.set_item("conf_low", vec_f64_to_pyarray1(py, lo))?;
            out.set_item("conf_high", vec_f64_to_pyarray1(py, hi))?;
        }
        Ok(out)
    }
}

#[pymethods]
impl PySemResult {
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_observed(&self) -> usize {
        self.fit.n_observed
    }
    #[getter]
    fn n_latent(&self) -> usize {
        self.fit.n_latent
    }
    #[getter]
    fn n_free_params(&self) -> usize {
        self.fit.n_free_params
    }
    #[getter]
    fn estimator(&self) -> &'static str {
        sem_estimator_label(self.fit.estimator)
    }
    #[getter]
    fn se(&self) -> &'static str {
        sem_se_label(self.fit.se_kind)
    }
    #[getter]
    fn observed_vars(&self) -> Vec<String> {
        self.fit.observed_vars.clone()
    }
    #[getter]
    fn latent_vars(&self) -> Vec<String> {
        self.fit.latent_vars.clone()
    }
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        sem_params_to_pylist(py, &self.fit)
    }
    #[getter]
    fn free_theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.free_theta)
    }
    #[getter]
    fn param_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.param_vcov.as_ref())
    }
    #[getter]
    fn sample_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.sample_cov.as_ref())
    }
    #[getter]
    fn implied_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.implied_cov.as_ref())
    }
    #[getter]
    fn ram_a<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.ram_a.as_ref())
    }
    #[getter]
    fn ram_s<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.ram_s.as_ref())
    }
    #[getter]
    fn discrepancy(&self) -> f64 {
        self.fit.discrepancy
    }
    #[getter]
    fn fit_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        sem_fit_indices_to_dict(py, &self.fit)
    }
    #[getter]
    fn chi2(&self) -> f64 {
        self.fit.fit_indices.chi2
    }
    #[getter]
    fn df(&self) -> usize {
        self.fit.fit_indices.df
    }
    #[getter]
    fn p_value(&self) -> f64 {
        self.fit.fit_indices.p_value
    }
    #[getter]
    fn baseline_chi2(&self) -> f64 {
        self.fit.fit_indices.baseline_chi2
    }
    #[getter]
    fn baseline_df(&self) -> usize {
        self.fit.fit_indices.baseline_df
    }
    #[getter]
    fn cfi(&self) -> f64 {
        self.fit.fit_indices.cfi
    }
    #[getter]
    fn tli(&self) -> f64 {
        self.fit.fit_indices.tli
    }
    #[getter]
    fn rmsea(&self) -> f64 {
        self.fit.fit_indices.rmsea
    }
    #[getter]
    fn rmsea_ci_lower(&self) -> f64 {
        self.fit.fit_indices.rmsea_ci_lower
    }
    #[getter]
    fn rmsea_ci_upper(&self) -> f64 {
        self.fit.fit_indices.rmsea_ci_upper
    }
    #[getter]
    fn srmr(&self) -> f64 {
        self.fit.fit_indices.srmr
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.fit_indices.log_likelihood
    }
    #[getter]
    fn aic(&self) -> f64 {
        self.fit.fit_indices.aic
    }
    #[getter]
    fn bic(&self) -> f64 {
        self.fit.fit_indices.bic
    }
    #[getter]
    fn sb_scaling_factor(&self) -> Option<f64> {
        self.fit.fit_indices.sb_scaling_factor
    }
    #[getter]
    fn sb_chi2(&self) -> Option<f64> {
        self.fit.fit_indices.sb_chi2
    }
    #[getter]
    fn sb_p_value(&self) -> Option<f64> {
        self.fit.fit_indices.sb_p_value
    }
    #[getter]
    fn modification_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        sem_mi_to_pylist(py, &self.fit)
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.build_summary_table())
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy_dict(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let fi = &self.fit.fit_indices;
        let out = PyDict::new(py);
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_observed", self.fit.n_observed)?;
        out.set_item("n_latent", self.fit.n_latent)?;
        out.set_item("n_free_params", self.fit.n_free_params)?;
        out.set_item("estimator", sem_estimator_label(self.fit.estimator))?;
        out.set_item("se", sem_se_label(self.fit.se_kind))?;
        out.set_item("discrepancy", self.fit.discrepancy)?;
        out.set_item("chi2", fi.chi2)?;
        out.set_item("df", fi.df)?;
        out.set_item("p_value", fi.p_value)?;
        out.set_item("cfi", fi.cfi)?;
        out.set_item("tli", fi.tli)?;
        out.set_item("rmsea", fi.rmsea)?;
        out.set_item("srmr", fi.srmr)?;
        out.set_item("log_likelihood", fi.log_likelihood)?;
        out.set_item("aic", fi.aic)?;
        out.set_item("bic", fi.bic)?;
        out.set_item("converged", self.fit.converged)?;
        out.set_item("iterations", self.fit.iterations)?;
        Ok(out)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py, true, 0.95)?;
        dict_to_polars(py, &cols)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py, true, 0.95)?;
        dict_to_pandas(py, &cols)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        sem_fit_to_dict(py, &self.fit)
    }

    fn __str__(&self) -> String {
        self.build_summary_table().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "SemResult(estimator='{}', n_obs={}, n_free={}, cfi={:.4}, rmsea={:.4})",
            sem_estimator_label(self.fit.estimator),
            self.fit.n_obs,
            self.fit.n_free_params,
            self.fit.fit_indices.cfi,
            self.fit.fit_indices.rmsea,
        )
    }
}

/// Frozen Principal Component Analysis result handle returned by `fit_pca`.
#[pyclass(frozen, name = "PcaResult", module = "statoxide.multivar")]
struct PyPcaResult {
    fit: Pca,
    transformed: Option<Mat<f64>>,
    reconstructed: Option<Mat<f64>>,
    inverse_transformed: Option<Mat<f64>>,
}

impl PyPcaResult {
    fn build_summary_table(&self) -> SummaryTable {
        let mut table = SummaryTable::new("Principal Component Analysis (PCA) Results");
        let n_active = if self.fit.n_active > 0 {
            self.fit.n_active
        } else {
            self.fit.n_obs
        };
        let n_eff = if self.fit.n_eff > 0.0 {
            self.fit.n_eff
        } else {
            self.fit.n_obs as f64
        };
        let mut metadata = vec![
            ("Observations".to_owned(), format!("{}", self.fit.n_obs)),
            ("Features".to_owned(), format!("{}", self.fit.n_features)),
            (
                "Components".to_owned(),
                format!("{}", self.fit.n_components),
            ),
            ("Center".to_owned(), format!("{}", self.fit.center)),
            (
                "Standardize".to_owned(),
                format!("{}", self.fit.standardize),
            ),
            (
                "Total variance".to_owned(),
                format!("{:.6}", self.fit.total_variance),
            ),
        ];
        if self.fit.weight_kind != so_core::WeightKind::Uniform {
            metadata.push((
                "Weights".to_owned(),
                weight_kind_label(self.fit.weight_kind).to_owned(),
            ));
            metadata.push(("Active obs".to_owned(), format!("{n_active}")));
            metadata.push(("Effective N".to_owned(), format!("{n_eff:.2}")));
        }
        table.metadata = metadata;
        let mut cum = 0.0_f64;
        table.rows = (0..self.fit.n_components)
            .map(|k| {
                let ev = self.fit.explained_variance[k];
                let evr = self.fit.explained_variance_ratio[k];
                cum += evr;
                CoefficientRow {
                    name: format!("PC{}", k + 1),
                    estimate: ev,
                    std_error: self.fit.singular_values[k],
                    statistic: evr,
                    p_value: cum,
                    conf_int: ConfInt {
                        lower: f64::NAN,
                        upper: f64::NAN,
                        level: 0.95,
                    },
                }
            })
            .collect();
        table.notes = vec![
            "Columns: Estimate=explained_variance, Std.Err=singular_value, Stat=variance_ratio, p=cum_variance_ratio"
                .to_owned(),
        ];
        table
    }

    fn build_tidy_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let k = self.fit.n_components;
        let comp: Vec<String> = (1..=k).map(|i| format!("PC{i}")).collect();
        let mut cum = Vec::with_capacity(k);
        let mut acc = 0.0_f64;
        for &r in &self.fit.explained_variance_ratio {
            acc += r;
            cum.push(acc);
        }
        let out = PyDict::new(py);
        out.set_item("component", comp)?;
        out.set_item(
            "explained_variance",
            PyArray1::from_slice(py, &self.fit.explained_variance),
        )?;
        out.set_item(
            "explained_variance_ratio",
            PyArray1::from_slice(py, &self.fit.explained_variance_ratio),
        )?;
        out.set_item("cumulative_variance_ratio", vec_f64_to_pyarray1(py, cum))?;
        out.set_item(
            "singular_value",
            PyArray1::from_slice(py, &self.fit.singular_values),
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyPcaResult {
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_obs_raw(&self) -> usize {
        if self.fit.n_obs_raw > 0 {
            self.fit.n_obs_raw
        } else {
            self.fit.n_obs
        }
    }
    #[getter]
    fn n_active(&self) -> usize {
        if self.fit.n_active > 0 {
            self.fit.n_active
        } else {
            self.fit.n_obs
        }
    }
    #[getter]
    fn n_eff(&self) -> f64 {
        if self.fit.n_eff > 0.0 {
            self.fit.n_eff
        } else {
            self.fit.n_obs as f64
        }
    }
    #[getter]
    fn weight_kind(&self) -> &'static str {
        weight_kind_label(self.fit.weight_kind)
    }
    #[getter]
    fn kept_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.fit.kept_rows {
            Some(kr) => Ok(vec_usize_to_pyarray1(py, kr.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn n_features(&self) -> usize {
        self.fit.n_features
    }
    #[getter]
    fn n_components(&self) -> usize {
        self.fit.n_components
    }
    #[getter]
    fn center(&self) -> bool {
        self.fit.center
    }
    #[getter]
    fn standardize(&self) -> bool {
        self.fit.standardize
    }
    #[getter]
    fn components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.components.as_ref())
    }
    #[getter]
    fn explained_variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.explained_variance)
    }
    #[getter]
    fn explained_variance_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.explained_variance_ratio)
    }
    #[getter]
    fn total_variance(&self) -> f64 {
        self.fit.total_variance
    }
    #[getter]
    fn singular_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.singular_values)
    }
    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.scores.as_ref())
    }
    #[getter]
    fn loadings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.loadings.as_ref())
    }
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.mean)
    }
    #[getter]
    fn scale<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.scale)
    }
    #[getter]
    fn transformed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.transformed {
            Some(m) => Ok(mat_to_pyarray2(py, m.as_ref())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn reconstructed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.reconstructed {
            Some(m) => Ok(mat_to_pyarray2(py, m.as_ref())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn inverse_transformed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inverse_transformed {
            Some(m) => Ok(mat_to_pyarray2(py, m.as_ref())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    /// Project a new `(m, p)` matrix `x_new` onto the fitted principal axes.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xnh = Array2F64::extract(x_new)?;
        let xnref = xnh.as_mat_ref()?;
        let out = py
            .detach(|| self.fit.transform(xnref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, out.as_ref())
    }

    /// Reconstruct observations from `(m, K)` component scores `scores_new`.
    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        scores_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let snh = Array2F64::extract(scores_new)?;
        let snref = snh.as_mat_ref()?;
        let out = py
            .detach(|| self.fit.inverse_transform(snref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, out.as_ref())
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.build_summary_table())
    }

    fn tidy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy_dict(py)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_obs_raw", self.n_obs_raw())?;
        out.set_item("n_active", self.n_active())?;
        out.set_item("n_eff", self.n_eff())?;
        out.set_item("weight_kind", self.weight_kind())?;
        out.set_item("n_features", self.fit.n_features)?;
        out.set_item("n_components", self.fit.n_components)?;
        out.set_item("center", self.fit.center)?;
        out.set_item("standardize", self.fit.standardize)?;
        out.set_item("total_variance", self.fit.total_variance)?;
        let ev_sum: f64 = self.fit.explained_variance.iter().sum();
        let evr_sum: f64 = self.fit.explained_variance_ratio.iter().sum();
        out.set_item("explained_variance_sum", ev_sum)?;
        out.set_item("explained_variance_ratio_sum", evr_sum)?;
        Ok(out)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py)?;
        dict_to_polars(py, &cols)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.build_tidy_dict(py)?;
        dict_to_pandas(py, &cols)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_obs_raw", self.n_obs_raw())?;
        out.set_item("n_active", self.n_active())?;
        out.set_item("n_eff", self.n_eff())?;
        out.set_item("weight_kind", self.weight_kind())?;
        match &self.fit.kept_rows {
            Some(kr) => out.set_item("kept_rows", vec_usize_to_pyarray1(py, kr.clone())?)?,
            None => out.set_item("kept_rows", py.None())?,
        }
        out.set_item("n_features", self.fit.n_features)?;
        out.set_item("n_components", self.fit.n_components)?;
        out.set_item("center", self.fit.center)?;
        out.set_item("standardize", self.fit.standardize)?;
        out.set_item(
            "components",
            mat_to_pyarray2(py, self.fit.components.as_ref())?,
        )?;
        out.set_item(
            "explained_variance",
            PyArray1::from_slice(py, &self.fit.explained_variance),
        )?;
        out.set_item(
            "explained_variance_ratio",
            PyArray1::from_slice(py, &self.fit.explained_variance_ratio),
        )?;
        out.set_item("total_variance", self.fit.total_variance)?;
        out.set_item(
            "singular_values",
            PyArray1::from_slice(py, &self.fit.singular_values),
        )?;
        out.set_item("scores", mat_to_pyarray2(py, self.fit.scores.as_ref())?)?;
        out.set_item("loadings", mat_to_pyarray2(py, self.fit.loadings.as_ref())?)?;
        out.set_item("mean", PyArray1::from_slice(py, &self.fit.mean))?;
        out.set_item("scale", PyArray1::from_slice(py, &self.fit.scale))?;
        match &self.transformed {
            Some(m) => out.set_item("transformed", mat_to_pyarray2(py, m.as_ref())?)?,
            None => out.set_item("transformed", py.None())?,
        }
        match &self.reconstructed {
            Some(m) => out.set_item("reconstructed", mat_to_pyarray2(py, m.as_ref())?)?,
            None => out.set_item("reconstructed", py.None())?,
        }
        match &self.inverse_transformed {
            Some(m) => out.set_item("inverse_transformed", mat_to_pyarray2(py, m.as_ref())?)?,
            None => out.set_item("inverse_transformed", py.None())?,
        }
        Ok(out)
    }

    fn __str__(&self) -> String {
        self.build_summary_table().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "PcaResult(n_obs={}, n_features={}, n_components={}, total_variance={:.4})",
            self.fit.n_obs, self.fit.n_features, self.fit.n_components, self.fit.total_variance,
        )
    }
}

// ============================================================================
// PCA, Factor Analysis, and CCA
// ============================================================================

/// Fit exact thin-SVD Principal Component Analysis with optional typed ADR-005 `weights`,
/// `weight_type`, and `missing` policy, returning a frozen [`PcaResult`] handle.
#[pyfunction]
#[pyo3(signature = (
    x,
    n_components = None,
    center = true,
    scale = false,
    x_new = None,
    scores_new = None,
    zero_pad_rank_deficient = false,
    weights = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches PCA Python API options including typed weights and missing policy"
)]
fn fit_pca(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_components: Option<usize>,
    center: bool,
    scale: bool,
    x_new: Option<&Bound<'_, PyAny>>,
    scores_new: Option<&Bound<'_, PyAny>>,
    zero_pad_rank_deficient: bool,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyPcaResult> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let snh = match scores_new {
        Some(sn) => Some(extract_design_2d(sn)?),
        None => None,
    };
    let snref = match &snh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let raw_weights = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(raw_weights, weight_type)?;
    let policy = parse_opt_missing_policy(missing, MissingPolicy::Raise)?;
    let cfg = PcaConfig {
        n_components,
        center,
        standardize: scale,
        zero_pad_rank_deficient,
        weights: typed_weights,
        missing: policy,
    };
    let (fit, transformed, reconstructed, inverse_transformed) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = Pca::fit_with_config(xref, &cfg)?;
            let (tr, rec) = match xnref {
                Some(xn) => {
                    let tr = fit.transform(xn)?;
                    let rec = fit.inverse_transform(tr.as_ref())?;
                    (Some(tr), Some(rec))
                }
                None => (None, None),
            };
            let inv = match snref {
                Some(sn) => Some(fit.inverse_transform(sn)?),
                None => None,
            };
            Ok((fit, tr, rec, inv))
        })
        .map_err(so_err_to_py)?;

    Ok(PyPcaResult {
        fit,
        transformed,
        reconstructed,
        inverse_transformed,
    })
}

/// Convert an owned `Mat<f64>` into a C-contiguous 2D NumPy array, moving row-major
/// `Vec`-backed storage directly without copying.
fn owned_mat_to_pyarray2<'py>(py: Python<'py>, m: Mat<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if m.try_as_row_major_slice().is_some() {
        let (nrows, ncols) = m.shape();
        PyArray1::from_vec(py, m.into_vec()).reshape([nrows, ncols])
    } else {
        mat_to_pyarray2(py, m.as_ref())
    }
}

/// Fit Halko–Martinsson–Tropp (2011) Randomized PCA.
#[pyfunction]
#[pyo3(signature = (x, n_components, n_oversamples = 10, n_iter = 4, seed = 42, x_new = None, scores_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RandomizedPca parameters plus optional out-of-sample transform and reconstruction"
)]
fn fit_randomized_pca<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    n_components: usize,
    n_oversamples: usize,
    n_iter: usize,
    seed: u64,
    x_new: Option<&Bound<'py, PyAny>>,
    scores_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let snh = match scores_new {
        Some(sn) => Some(extract_design_2d(sn)?),
        None => None,
    };
    let snref = match &snh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let (fit, transformed, reconstructed, inv_transformed) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = RandomizedPca::fit(xref, n_components, n_oversamples, n_iter, seed)?;
            let (tr, rec) = match xnref {
                Some(xn) => {
                    let tr = fit.transform(xn)?;
                    let rec = fit.inverse_transform(tr.as_ref())?;
                    (Some(tr), Some(rec))
                }
                None => (None, None),
            };
            let inv = match snref {
                Some(sn) => Some(fit.inverse_transform(sn)?),
                None => None,
            };
            Ok((fit, tr, rec, inv))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_features", fit.n_features)?;
    out.set_item("n_components", fit.n_components)?;
    out.set_item("components", mat_to_pyarray2(py, fit.components.as_ref())?)?;
    out.set_item(
        "explained_variance",
        vec_f64_to_pyarray1(py, fit.explained_variance),
    )?;
    out.set_item(
        "explained_variance_ratio",
        vec_f64_to_pyarray1(py, fit.explained_variance_ratio),
    )?;
    out.set_item("total_variance", fit.total_variance)?;
    out.set_item(
        "singular_values",
        vec_f64_to_pyarray1(py, fit.singular_values),
    )?;
    out.set_item("scores", owned_mat_to_pyarray2(py, fit.scores)?)?;
    out.set_item("loadings", mat_to_pyarray2(py, fit.loadings.as_ref())?)?;
    out.set_item("mean", vec_f64_to_pyarray1(py, fit.mean))?;
    match transformed {
        Some(m) => out.set_item("transformed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("transformed", py.None())?,
    }
    match reconstructed {
        Some(m) => out.set_item("reconstructed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("reconstructed", py.None())?,
    }
    match inv_transformed {
        Some(m) => out.set_item("inverse_transformed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("inverse_transformed", py.None())?,
    }
    Ok(out)
}

/// Fit Probabilistic PCA (Tipping & Bishop 1999 closed-form MLE).
#[pyfunction]
#[pyo3(signature = (x, n_components, max_iter = 200, tol = 1e-6, x_new = None))]
fn fit_probabilistic_pca<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    n_components: usize,
    max_iter: usize,
    tol: f64,
    x_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if max_iter == 0 {
        return Err(PyValueError::new_err("max_iter must be at least 1"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be finite and positive"));
    }
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let (fit, cov, transformed) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = ProbabilisticPca::fit(xref, n_components)?;
            let cov = fit.covariance()?;
            let tr = match xnref {
                Some(xn) => Some(fit.transform(xn)?),
                None => None,
            };
            Ok((fit, cov, tr))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_features", fit.n_features)?;
    out.set_item("n_components", fit.n_components)?;
    out.set_item("mean", vec_f64_to_pyarray1(py, fit.mean))?;
    out.set_item("w_loadings", mat_to_pyarray2(py, fit.w_loadings.as_ref())?)?;
    out.set_item("covariance", mat_to_pyarray2(py, cov.as_ref())?)?;
    out.set_item("noise_variance", fit.noise_variance)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("scores", mat_to_pyarray2(py, fit.scores.as_ref())?)?;
    match transformed {
        Some(m) => out.set_item("transformed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("transformed", py.None())?,
    }
    Ok(out)
}

/// Fit Sparse PCA (Zou–Hastie–Tibshirani 2006).
#[pyfunction]
#[pyo3(signature = (x, n_components, alpha = 0.1, max_iter = 100, tol = 1e-5, x_new = None))]
fn fit_sparse_pca<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    n_components: usize,
    alpha: f64,
    max_iter: usize,
    tol: f64,
    x_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be finite and positive"));
    }
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let (fit, transformed) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = SparsePca::fit_with_tol(xref, n_components, alpha, max_iter, tol)?;
            let tr = match xnref {
                Some(xn) => Some(fit.transform(xn)?),
                None => None,
            };
            Ok((fit, tr))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_features", fit.n_features)?;
    out.set_item("n_components", fit.n_components)?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("mean", vec_f64_to_pyarray1(py, fit.mean))?;
    out.set_item("components", mat_to_pyarray2(py, fit.components.as_ref())?)?;
    out.set_item("scores", mat_to_pyarray2(py, fit.scores.as_ref())?)?;
    out.set_item(
        "adjusted_explained_variance",
        vec_f64_to_pyarray1(py, fit.adjusted_explained_variance),
    )?;
    out.set_item(
        "explained_variance_ratio",
        vec_f64_to_pyarray1(py, fit.explained_variance_ratio),
    )?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    match transformed {
        Some(m) => out.set_item("transformed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("transformed", py.None())?,
    }
    Ok(out)
}

/// Fit Exploratory Factor Analysis (`ml`, `paf`, or `minres`) with optional rotation
/// (`none`, `varimax`, `promax`, `oblimin`) and factor scores (`regression` or `bartlett`).
#[pyfunction]
#[pyo3(signature = (
    x,
    n_factors,
    method = "ml",
    rotation = "varimax",
    max_iter = 200,
    tol = 1e-6,
    score_method = "regression",
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FactorAnalysis extraction, rotation, and scoring surface"
)]
fn fit_factor_analysis<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    n_factors: usize,
    method: &str,
    rotation: &str,
    max_iter: usize,
    tol: f64,
    score_method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if max_iter == 0 {
        return Err(PyValueError::new_err("max_iter must be at least 1"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be finite and positive"));
    }
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let fm = parse_factor_method(method)?;
    let fr = parse_factor_rotation(rotation)?;
    let fsm = parse_factor_score_method(score_method)?;
    let cfg = FactorAnalysisConfig {
        n_factors,
        method: fm,
        rotation: fr,
        max_iter,
        tol,
    };

    let (fit, scores): (FactorAnalysis, Mat<f64>) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = FactorAnalysis::fit_with_config(xref, &cfg)?;
            let scores = fit.scores(xref, fsm)?;
            Ok((fit, scores))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_features", fit.n_features)?;
    out.set_item("n_factors", fit.n_factors)?;
    out.set_item("method", factor_method_label(fit.method))?;
    out.set_item("rotation", factor_rotation_label(fit.rotation))?;
    out.set_item("mean", vec_f64_to_pyarray1(py, fit.mean))?;
    out.set_item("std_dev", vec_f64_to_pyarray1(py, fit.std_dev))?;
    out.set_item("corr", mat_to_pyarray2(py, fit.corr.as_ref())?)?;
    out.set_item(
        "unrotated_loadings",
        mat_to_pyarray2(py, fit.unrotated_loadings.as_ref())?,
    )?;
    out.set_item("loadings", mat_to_pyarray2(py, fit.loadings.as_ref())?)?;
    out.set_item(
        "factor_corr",
        mat_to_pyarray2(py, fit.factor_corr.as_ref())?,
    )?;
    out.set_item("uniquenesses", vec_f64_to_pyarray1(py, fit.uniquenesses))?;
    out.set_item("communalities", vec_f64_to_pyarray1(py, fit.communalities))?;
    out.set_item("ss_loadings", vec_f64_to_pyarray1(py, fit.ss_loadings))?;
    out.set_item(
        "proportion_var",
        vec_f64_to_pyarray1(py, fit.proportion_var),
    )?;
    out.set_item("objective", fit.objective)?;
    out.set_item("chi2", fit.chi2)?;
    out.set_item("df", fit.df)?;
    out.set_item("p_value", fit.p_value)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("scores", mat_to_pyarray2(py, scores.as_ref())?)?;
    Ok(out)
}

/// Fit Canonical Correlation Analysis (or Regularized CCA) with sequential Wilks' Lambda tests.
#[pyfunction]
#[pyo3(signature = (x, y, n_components = None, reg_x = 0.0, reg_y = 0.0, x_new = None, y_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches CCA parameters plus optional out-of-sample canonical variate transformation"
)]
fn fit_cca<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    n_components: Option<usize>,
    reg_x: f64,
    reg_y: f64,
    x_new: Option<&Bound<'py, PyAny>>,
    y_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let yh = extract_design_2d(y)?;
    let xref = xh.as_mat_ref()?;
    let yref = yh.as_mat_ref()?;
    let (xnh, ynh) = match (x_new, y_new) {
        (Some(xn), Some(yn)) => (Some(extract_design_2d(xn)?), Some(extract_design_2d(yn)?)),
        (None, None) => (None, None),
        _ => {
            return Err(PyValueError::new_err(
                "fit_cca requires both `x_new` and `y_new` to transform new observations",
            ));
        }
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let ynref = match &ynh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let k = n_components.unwrap_or_else(|| xref.ncols().min(yref.ncols()));

    let (fit, transformed_pair) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = Cca::fit(xref, yref, k, reg_x, reg_y)?;
            let tr = match (xnref, ynref) {
                (Some(xn), Some(yn)) => Some(fit.transform(xn, yn)?),
                _ => None,
            };
            Ok((fit, tr))
        })
        .map_err(so_err_to_py)?;

    let tests = PyList::empty(py);
    for t in fit.wilks_tests {
        let ct: CanonicalTest = t;
        let d = PyDict::new(py);
        d.set_item("dimension", ct.dimension)?;
        d.set_item("correlation", ct.correlation)?;
        d.set_item("wilks_lambda", ct.wilks_lambda)?;
        d.set_item("f_stat", ct.f_stat)?;
        d.set_item("df1", ct.df1)?;
        d.set_item("df2", ct.df2)?;
        d.set_item("p_value", ct.p_value)?;
        tests.append(d)?;
    }

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_features_x", fit.n_features_x)?;
    out.set_item("n_features_y", fit.n_features_y)?;
    out.set_item("n_components", fit.n_components)?;
    out.set_item("reg_x", fit.reg_x)?;
    out.set_item("reg_y", fit.reg_y)?;
    out.set_item("x_mean", vec_f64_to_pyarray1(py, fit.x_mean))?;
    out.set_item("y_mean", vec_f64_to_pyarray1(py, fit.y_mean))?;
    out.set_item(
        "canonical_correlations",
        vec_f64_to_pyarray1(py, fit.correlations),
    )?;
    out.set_item(
        "all_correlations",
        vec_f64_to_pyarray1(py, fit.all_correlations),
    )?;
    out.set_item("x_weights", mat_to_pyarray2(py, fit.x_weights.as_ref())?)?;
    out.set_item("y_weights", mat_to_pyarray2(py, fit.y_weights.as_ref())?)?;
    out.set_item("x_scores", mat_to_pyarray2(py, fit.x_scores.as_ref())?)?;
    out.set_item("y_scores", mat_to_pyarray2(py, fit.y_scores.as_ref())?)?;
    out.set_item("tests", tests)?;
    match transformed_pair {
        Some((ux, vy)) => {
            out.set_item("transformed_x", mat_to_pyarray2(py, ux.as_ref())?)?;
            out.set_item("transformed_y", mat_to_pyarray2(py, vy.as_ref())?)?;
        }
        None => {
            out.set_item("transformed_x", py.None())?;
            out.set_item("transformed_y", py.None())?;
        }
    }
    Ok(out)
}

/// Fit Partial Least Squares (PLS1 / PLS2) regression via NIPALS Mode-A with regression deflation.
#[pyfunction]
#[pyo3(signature = (x, y, n_components = 2, scale = true, max_iter = 500, tol = 1e-12, x_new = None, y_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches PlsRegression hyperparameters plus optional out-of-sample prediction/transform"
)]
fn fit_pls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    n_components: usize,
    scale: bool,
    max_iter: usize,
    tol: f64,
    x_new: Option<&Bound<'py, PyAny>>,
    y_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let yh = extract_design_2d(y)?;
    let xref = xh.as_mat_ref()?;
    let yref = yh.as_mat_ref()?;
    let xnh = match x_new {
        Some(xn) => Some(extract_design_2d(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let ynh = match y_new {
        Some(yn) => Some(extract_design_2d(yn)?),
        None => None,
    };
    let ynref = match &ynh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };

    let (fit, predicted, transformed, transformed_y) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = PlsRegression::fit(xref, yref, n_components, scale, max_iter, tol)?;
            let (pred, tr) = match xnref {
                Some(xn) => (Some(fit.predict(xn)?), Some(fit.transform(xn)?)),
                None => (None, None),
            };
            let tr_y = match ynref {
                Some(yn) => Some(fit.transform_y(yn)?),
                None => None,
            };
            Ok((fit, pred, tr, tr_y))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_features_x", fit.n_features_x)?;
    out.set_item("n_features_y", fit.n_features_y)?;
    out.set_item("n_components", fit.n_components)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("x_mean", vec_f64_to_pyarray1(py, fit.x_mean))?;
    out.set_item("x_std", vec_f64_to_pyarray1(py, fit.x_std))?;
    out.set_item("y_mean", vec_f64_to_pyarray1(py, fit.y_mean))?;
    out.set_item("y_std", vec_f64_to_pyarray1(py, fit.y_std))?;
    out.set_item("x_weights", mat_to_pyarray2(py, fit.x_weights.as_ref())?)?;
    out.set_item("y_weights", mat_to_pyarray2(py, fit.y_weights.as_ref())?)?;
    out.set_item("x_loadings", mat_to_pyarray2(py, fit.x_loadings.as_ref())?)?;
    out.set_item("y_loadings", mat_to_pyarray2(py, fit.y_loadings.as_ref())?)?;
    out.set_item("x_scores", mat_to_pyarray2(py, fit.x_scores.as_ref())?)?;
    out.set_item("y_scores", mat_to_pyarray2(py, fit.y_scores.as_ref())?)?;
    out.set_item(
        "x_rotations",
        mat_to_pyarray2(py, fit.x_rotations.as_ref())?,
    )?;
    out.set_item(
        "y_rotations",
        mat_to_pyarray2(py, fit.y_rotations.as_ref())?,
    )?;
    out.set_item(
        "coef_scaled",
        mat_to_pyarray2(py, fit.coef_scaled.as_ref())?,
    )?;
    out.set_item("coef", mat_to_pyarray2(py, fit.coef.as_ref())?)?;
    out.set_item("intercept", vec_f64_to_pyarray1(py, fit.intercept))?;
    out.set_item("n_iter", vec_usize_to_pyarray1(py, fit.n_iter)?)?;
    match predicted {
        Some(m) => out.set_item("predicted", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("predicted", py.None())?,
    }
    match transformed {
        Some(m) => out.set_item("transformed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("transformed", py.None())?,
    }
    match transformed_y {
        Some(m) => out.set_item("transformed_y", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("transformed_y", py.None())?,
    }
    Ok(out)
}

/// Fit Independent Component Analysis (FastICA) via Hyvärinen & Oja (1999, 2000).
#[pyfunction]
#[pyo3(signature = (
    x,
    n_components = None,
    algorithm = "parallel",
    fun = "logcosh",
    whiten = true,
    max_iter = 200,
    tol = 1e-4,
    seed = 42,
    x_new = None,
    fun_alpha = 1.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FastIcaConfig plus optional out-of-sample transform"
)]
fn fit_fast_ica<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    n_components: Option<usize>,
    algorithm: &str,
    fun: &str,
    whiten: bool,
    max_iter: usize,
    tol: f64,
    seed: u64,
    x_new: Option<&Bound<'py, PyAny>>,
    fun_alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = FastIcaConfig {
        n_components,
        algorithm: parse_ica_algorithm(algorithm)?,
        fun: parse_ica_fun(fun)?,
        fun_alpha,
        whiten,
        max_iter,
        tol,
        seed,
    };

    let (fit, transformed, reconstructed) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = FastIca::fit(xref, &cfg)?;
            let (tr, rec) = match xnref {
                Some(xn) => {
                    let tr = fit.transform(xn)?;
                    let rec = fit.inverse_transform(tr.as_ref())?;
                    (Some(tr), Some(rec))
                }
                None => (None, None),
            };
            Ok((fit, tr, rec))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_features", fit.n_features)?;
    out.set_item("n_components", fit.n_components)?;
    out.set_item("algorithm", ica_algorithm_label(fit.algorithm))?;
    out.set_item("fun", ica_fun_label(fit.fun))?;
    out.set_item("whiten", fit.whiten)?;
    out.set_item("mean", vec_f64_to_pyarray1(py, fit.mean))?;
    out.set_item("whitening", mat_to_pyarray2(py, fit.whitening.as_ref())?)?;
    out.set_item("unmixing", mat_to_pyarray2(py, fit.unmixing.as_ref())?)?;
    out.set_item("components", mat_to_pyarray2(py, fit.components.as_ref())?)?;
    out.set_item("mixing", mat_to_pyarray2(py, fit.mixing.as_ref())?)?;
    out.set_item("sources", mat_to_pyarray2(py, fit.sources.as_ref())?)?;
    out.set_item("n_iter", fit.iterations)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    match transformed {
        Some(m) => out.set_item("transformed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("transformed", py.None())?,
    }
    match reconstructed {
        Some(m) => out.set_item("reconstructed", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("reconstructed", py.None())?,
    }
    Ok(out)
}

// ============================================================================
// Lavaan-style Structural Equation Modeling (SEM)
// ============================================================================

/// Fit a lavaan-style Structural Equation Model from either raw observations
/// (`data` as Polars/PyArrow/Pandas DataFrame, Python dict, or 2D NumPy array + `var_names`)
/// or sufficient statistics (`sample_cov` + `n_obs`).
#[pyfunction]
#[pyo3(signature = (
    formula,
    data = None,
    sample_cov = None,
    n_obs = None,
    var_names = None,
    estimator = "ml",
    se = "expected",
    max_iter = 500,
    tol = 1e-7,
    std_lv = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full lavaan-style SemConfig plus raw-data and covariance input modes"
)]
fn fit_sem(
    py: Python<'_>,
    formula: &str,
    data: Option<&Bound<'_, PyAny>>,
    sample_cov: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_obs: Option<usize>,
    var_names: Option<Vec<String>>,
    estimator: &str,
    se: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    tol: f64,
    std_lv: bool,
) -> PyResult<PySemResult> {
    let spec = SemModelSpec::parse(formula).map_err(so_err_to_py)?;
    let cfg = SemConfig {
        estimator: parse_sem_estimator(estimator)?,
        se_kind: parse_sem_se(se)?,
        std_lv,
        max_iter,
        tol,
    };

    let fit: SemFit = match (data, sample_cov) {
        (Some(_), Some(_)) => {
            return Err(PyValueError::new_err(
                "fit_sem accepts either `data` or `sample_cov`, not both",
            ));
        }
        (None, None) => {
            return Err(PyValueError::new_err(
                "fit_sem requires either `data` or (`sample_cov`, `n_obs`)",
            ));
        }
        (Some(data_obj), None) => {
            if let Some(names) = var_names {
                if let Ok(mat_h) = Array2F64::extract(data_obj) {
                    let mref = mat_h.as_mat_ref()?;
                    py.detach(|| {
                        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
                        SemModel::fit(&spec, mref, &name_refs, &cfg)
                    })
                    .map_err(so_err_to_py)?
                } else {
                    let table = extract_table(py, data_obj)?;
                    let (mat, tbl_names) = table_to_sem_matrix(&table, &spec)?;
                    py.detach(|| {
                        let name_refs: Vec<&str> = tbl_names.iter().map(String::as_str).collect();
                        SemModel::fit(&spec, mat.as_ref(), &name_refs, &cfg)
                    })
                    .map_err(so_err_to_py)?
                }
            } else if let Ok(table) = extract_table(py, data_obj) {
                let (mat, tbl_names) = table_to_sem_matrix(&table, &spec)?;
                py.detach(|| {
                    let name_refs: Vec<&str> = tbl_names.iter().map(String::as_str).collect();
                    SemModel::fit(&spec, mat.as_ref(), &name_refs, &cfg)
                })
                .map_err(so_err_to_py)?
            } else {
                let mat_h = Array2F64::extract(data_obj)?;
                let mref = mat_h.as_mat_ref()?;
                if mref.ncols() != spec.observed_vars.len() {
                    return Err(PyValueError::new_err(format!(
                        "2D array `data` with {} columns requires `var_names` matching the {} observed SEM variables",
                        mref.ncols(),
                        spec.observed_vars.len()
                    )));
                }
                py.detach(|| {
                    let name_refs: Vec<&str> =
                        spec.observed_vars.iter().map(String::as_str).collect();
                    SemModel::fit(&spec, mref, &name_refs, &cfg)
                })
                .map_err(so_err_to_py)?
            }
        }
        (None, Some(cov_obj)) => {
            let n = n_obs.ok_or_else(|| {
                PyValueError::new_err("fit_sem with `sample_cov` requires `n_obs`")
            })?;
            let cov_h = Array2F64::extract(cov_obj)?;
            let cref = cov_h.as_mat_ref()?;
            let names = match var_names {
                Some(v) => v,
                None => {
                    if cref.nrows() != spec.observed_vars.len() {
                        return Err(PyValueError::new_err(format!(
                            "sample_cov of size {} requires `var_names` matching the {} observed SEM variables",
                            cref.nrows(),
                            spec.observed_vars.len()
                        )));
                    }
                    spec.observed_vars.clone()
                }
            };
            py.detach(|| {
                let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
                SemModel::fit_cov(&spec, cref, n, &name_refs, &cfg)
            })
            .map_err(so_err_to_py)?
        }
    };

    Ok(PySemResult { fit })
}

// ============================================================================
// Multivariate Hypothesis Tests
// ============================================================================

/// One-sample Hotelling's $T^2$ test of $H_0: \mu = \mu_0$.
#[pyfunction]
#[pyo3(signature = (x, mu0))]
fn hotelling_t2_1samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    mu0: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let mh = Array1F64::extract(mu0)?;
    let ms = mh.as_slice()?;
    let res = py
        .detach(|| so_multivar::hotelling_t2_1samp(xref, ms))
        .map_err(so_err_to_py)?;
    hotelling_to_dict(py, res)
}

/// Two-sample pooled-covariance Hotelling's $T^2$ test of $H_0: \mu_1 = \mu_2$.
#[pyfunction]
#[pyo3(signature = (x, y))]
fn hotelling_t2_2samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let yh = extract_design_2d(y)?;
    let xref = xh.as_mat_ref()?;
    let yref = yh.as_mat_ref()?;
    let res = py
        .detach(|| so_multivar::hotelling_t2_2samp(xref, yref))
        .map_err(so_err_to_py)?;
    hotelling_to_dict(py, res)
}

/// One-way Multivariate Analysis of Variance (MANOVA: Pillai, Wilks, Hotelling–Lawley, Roy).
#[pyfunction]
#[pyo3(signature = (x, groups))]
fn manova<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let grps = extract_usize_vec(groups)?;
    let res: ManovaResult = py
        .detach(|| so_multivar::manova(xref, &grps))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("n_vars", res.n_vars)?;
    out.set_item("n_groups", res.n_groups)?;
    out.set_item("df_hypothesis", res.df_hypothesis)?;
    out.set_item("df_error", res.df_error)?;
    out.set_item("eigenvalues", vec_f64_to_pyarray1(py, res.eigenvalues))?;
    out.set_item(
        "hypothesis_sscp",
        mat_to_pyarray2(py, res.hypothesis_sscp.as_ref())?,
    )?;
    out.set_item("error_sscp", mat_to_pyarray2(py, res.error_sscp.as_ref())?)?;
    out.set_item("pillai", manova_stat_to_dict(py, res.pillai)?)?;
    out.set_item("wilks", manova_stat_to_dict(py, res.wilks)?)?;
    out.set_item(
        "hotelling_lawley",
        manova_stat_to_dict(py, res.hotelling_lawley)?,
    )?;
    out.set_item("roy", manova_stat_to_dict(py, res.roy)?)?;
    Ok(out)
}

/// Box's $M$ test for homogeneity of covariance matrices across groups.
///
/// Accepts either `(x, groups)` where `x` is a 2D array and `groups` is a 1D integer
/// group label vector, or `(group_matrices, None)` where `x` is a sequence of 2D matrices.
#[pyfunction]
#[pyo3(signature = (x, groups = None))]
fn box_m_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    groups: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let res: BoxMResult = match groups {
        Some(g_obj) => {
            let xh = extract_design_2d(x)?;
            let xref = xh.as_mat_ref()?;
            let grps = extract_usize_vec(g_obj)?;
            if grps.len() != xref.nrows() {
                return Err(PyValueError::new_err(format!(
                    "groups length ({}) must match x rows ({})",
                    grps.len(),
                    xref.nrows()
                )));
            }
            let p = xref.ncols();
            let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (i, &g) in grps.iter().enumerate() {
                buckets.entry(g).or_default().push(i);
            }
            let group_mats: Vec<Mat<f64>> = buckets
                .into_values()
                .map(|rows| Mat::from_fn(rows.len(), p, |r, c| xref[(rows[r], c)]))
                .collect();
            py.detach(|| {
                let refs: Vec<so_linalg::MatRef<'_, f64>> =
                    group_mats.iter().map(Mat::as_ref).collect();
                so_multivar::box_m_test(&refs)
            })
            .map_err(so_err_to_py)?
        }
        None => {
            let iter = x.try_iter().map_err(|_| {
                PyTypeError::new_err(
                    "when `groups` is None, `x` must be a sequence of 2D group matrices",
                )
            })?;
            let mut holders = Vec::new();
            for item in iter {
                let elem = item?;
                holders.push(extract_design_2d(&elem)?);
            }
            let mut refs = Vec::with_capacity(holders.len());
            for h in &holders {
                refs.push(h.as_mat_ref()?);
            }
            py.detach(|| so_multivar::box_m_test(&refs))
                .map_err(so_err_to_py)?
        }
    };

    let out = PyDict::new(py);
    out.set_item("m_stat", res.m_stat)?;
    out.set_item("chi2_stat", res.chi2_stat)?;
    out.set_item("df", res.df)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("f_stat", res.f_stat)?;
    out.set_item("f_df1", res.f_df1)?;
    out.set_item("f_df2", res.f_df2)?;
    out.set_item("f_p_value", res.f_p_value)?;
    Ok(out)
}

/// Mardia's (1970) multivariate skewness and kurtosis test for multivariate normality.
#[pyfunction]
#[pyo3(signature = (x,))]
fn mardia_normality_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let res: MardiaTestResult = py
        .detach(|| so_multivar::mardia_normality_test(xref))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("skewness", res.skewness)?;
    out.set_item("skewness_chi2", res.skewness_chi2)?;
    out.set_item("skewness_df", res.skewness_df)?;
    out.set_item("skewness_p_value", res.skewness_p_value)?;
    out.set_item("kurtosis", res.kurtosis)?;
    out.set_item("kurtosis_z", res.kurtosis_z)?;
    out.set_item("kurtosis_p_value", res.kurtosis_p_value)?;
    Ok(out)
}

/// Henze–Zirkler (1990) affine-invariant characteristic-function test for multivariate normality.
#[pyfunction]
#[pyo3(signature = (x,))]
fn henze_zirkler_test<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let res: HenzeZirklerResult = py
        .detach(|| so_multivar::henze_zirkler_test(xref))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("beta", res.beta)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("lognorm_mu", res.lognorm_mu)?;
    out.set_item("lognorm_sigma", res.lognorm_sigma)?;
    Ok(out)
}

// ============================================================================
// Discriminant Analysis (LDA / QDA) & Gaussian Mixture Models
// ============================================================================

/// Fit Regularized Linear Discriminant Analysis with optional prediction on `x_new`.
#[pyfunction]
#[pyo3(signature = (x, y, x_new = None, shrinkage = None))]
fn fit_lda<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_new: Option<&Bound<'py, PyAny>>,
    shrinkage: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let labels = extract_usize_vec(y)?;
    let xnh = match x_new {
        Some(xn) => Some(extract_design_2d(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };

    let (model, preds, probs): (LdaModel, Option<Vec<usize>>, Option<Mat<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let model = LdaModel::fit(xref, &labels, shrinkage)?;
            let (pr, pb) = match xnref {
                Some(xn) => (Some(model.predict(xn)?), Some(model.predict_proba(xn)?)),
                None => (None, None),
            };
            Ok((model, pr, pb))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("classes", vec_usize_to_pyarray1(py, model.classes)?)?;
    out.set_item("n_features", model.n_features)?;
    out.set_item("priors", vec_f64_to_pyarray1(py, model.priors))?;
    out.set_item("means", mat_to_pyarray2(py, model.means.as_ref())?)?;
    out.set_item(
        "covariance",
        mat_to_pyarray2(py, model.covariance.as_ref())?,
    )?;
    out.set_item("coef", mat_to_pyarray2(py, model.coef.as_ref())?)?;
    out.set_item("intercept", vec_f64_to_pyarray1(py, model.intercept))?;
    out.set_item("shrinkage", model.shrinkage)?;
    match preds {
        Some(v) => out.set_item("predictions", vec_usize_to_pyarray1(py, v)?)?,
        None => out.set_item("predictions", py.None())?,
    }
    match probs {
        Some(m) => out.set_item("probabilities", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("probabilities", py.None())?,
    }
    Ok(out)
}

/// Fit Regularized Quadratic Discriminant Analysis with optional prediction on `x_new`.
#[pyfunction]
#[pyo3(signature = (x, y, x_new = None, reg_param = 0.0))]
fn fit_qda<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_new: Option<&Bound<'py, PyAny>>,
    reg_param: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let labels = extract_usize_vec(y)?;
    let xnh = match x_new {
        Some(xn) => Some(extract_design_2d(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };

    let (model, preds, probs): (QdaModel, Option<Vec<usize>>, Option<Mat<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let model = QdaModel::fit(xref, &labels, reg_param)?;
            let (pr, pb) = match xnref {
                Some(xn) => (Some(model.predict(xn)?), Some(model.predict_proba(xn)?)),
                None => (None, None),
            };
            Ok((model, pr, pb))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("classes", vec_usize_to_pyarray1(py, model.classes)?)?;
    out.set_item("n_features", model.n_features)?;
    out.set_item("priors", vec_f64_to_pyarray1(py, model.priors))?;
    out.set_item("means", mat_to_pyarray2(py, model.means.as_ref())?)?;
    out.set_item("covariances", vec_mat_to_pyarray3(py, &model.covariances)?)?;
    out.set_item("reg_param", model.reg_param)?;
    match preds {
        Some(v) => out.set_item("predictions", vec_usize_to_pyarray1(py, v)?)?,
        None => out.set_item("predictions", py.None())?,
    }
    match probs {
        Some(m) => out.set_item("probabilities", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("probabilities", py.None())?,
    }
    Ok(out)
}

/// Fit a Gaussian Mixture Model via deterministic $k$-means++ seeded EM.
#[pyfunction]
#[pyo3(signature = (
    x,
    n_components,
    cov_type = "full",
    max_iter = 200,
    tol = 1e-5,
    n_init = 3,
    seed = 42,
    reg_covar = 1e-6,
    x_new = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full GmmConfig + optional out-of-sample prediction surface"
)]
fn fit_gmm<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    n_components: usize,
    cov_type: &str,
    max_iter: usize,
    tol: f64,
    n_init: usize,
    seed: u64,
    reg_covar: f64,
    x_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let ctype = parse_gmm_cov_type(cov_type)?;
    let cfg = GmmConfig {
        max_iter,
        tol,
        reg_covar,
        n_init,
        seed,
    };
    let xnh = match x_new {
        Some(xn) => Some(extract_design_2d(xn)?),
        None => None,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };

    let (model, labels, resp, scores, new_labels, new_resp, new_scores) = py
        .detach(|| -> so_core::SoResult<_> {
            let (model, labels, resp, scores) =
                GaussianMixture::fit_and_evaluate(xref, n_components, ctype, &cfg)?;
            let (nl, nr, ns) = match xnref {
                Some(xn) => {
                    let (nl, nr, ns) = model.evaluate(xn)?;
                    (Some(nl), Some(nr), Some(ns))
                }
                None => (None, None, None),
            };
            Ok((model, labels, resp, scores, nl, nr, ns))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", model.n_obs)?;
    out.set_item("n_features", model.n_features)?;
    out.set_item("n_components", model.n_components)?;
    out.set_item("cov_type", gmm_cov_type_label(model.cov_type))?;
    out.set_item("weights", vec_f64_to_pyarray1(py, model.weights))?;
    out.set_item("means", mat_to_pyarray2(py, model.means.as_ref())?)?;
    out.set_item("covariances", vec_mat_to_pyarray3(py, &model.covariances)?)?;
    out.set_item("log_likelihood", model.log_likelihood)?;
    out.set_item("aic", model.aic)?;
    out.set_item("bic", model.bic)?;
    out.set_item("icl", model.icl)?;
    out.set_item("iterations", model.iterations)?;
    out.set_item("converged", model.converged)?;
    out.set_item("labels", vec_usize_to_pyarray1(py, labels)?)?;
    out.set_item("responsibilities", mat_to_pyarray2(py, resp.as_ref())?)?;
    out.set_item("sample_log_likelihood", vec_f64_to_pyarray1(py, scores))?;
    match new_labels {
        Some(v) => out.set_item("new_labels", vec_usize_to_pyarray1(py, v)?)?,
        None => out.set_item("new_labels", py.None())?,
    }
    match new_resp {
        Some(m) => out.set_item("new_responsibilities", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("new_responsibilities", py.None())?,
    }
    match new_scores {
        Some(v) => out.set_item("new_sample_log_likelihood", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("new_sample_log_likelihood", py.None())?,
    }
    Ok(out)
}

/// Evaluate per-observation Gaussian Mixture Model log-densities $\ln p(x_i)$
/// given component `weights`, `means`, and `covariances` (`(K, p, p)` stack).
#[pyfunction]
#[pyo3(signature = (x, weights, means, covariances, cov_type = "full"))]
fn gmm_score_samples<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    means: &Bound<'py, PyAny>,
    covariances: &Bound<'py, PyAny>,
    cov_type: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let wh = Array1F64::extract(weights)?;
    let ws = wh.as_slice()?;
    let mh = extract_design_2d(means)?;
    let mref = mh.as_mat_ref()?;
    let covs = extract_cov_stack_3d(covariances)?;
    let ctype = parse_gmm_cov_type(cov_type)?;

    let k = ws.len();
    if k == 0 {
        return Err(PyValueError::new_err(
            "gmm_score_samples requires at least 1 mixture component",
        ));
    }
    let mut w_sum = 0.0_f64;
    for (idx, &w) in ws.iter().enumerate() {
        if !w.is_finite() {
            return Err(so_err_to_py(so_core::SoError::NonFiniteInput {
                name: "weights".to_owned(),
                index: idx,
            }));
        }
        if w < 0.0 {
            return Err(PyValueError::new_err(format!(
                "gmm_score_samples weights must be non-negative, got {w} at index {idx}"
            )));
        }
        w_sum += w;
    }
    if !w_sum.is_finite() || (w_sum - 1.0).abs() > 1e-6 {
        return Err(PyValueError::new_err(format!(
            "gmm_score_samples weights must sum to 1.0, got {w_sum}"
        )));
    }
    let p = mref.ncols();
    if p == 0 {
        return Err(PyValueError::new_err(
            "gmm_score_samples requires at least 1 feature column",
        ));
    }
    if mref.nrows() != k {
        return Err(PyValueError::new_err(format!(
            "means row count ({}) must match weights length ({k})",
            mref.nrows()
        )));
    }
    validate_finite_mat("means", mref).map_err(so_err_to_py)?;
    if covs.len() != k {
        return Err(PyValueError::new_err(format!(
            "covariances length ({}) must match weights length ({k})",
            covs.len()
        )));
    }
    for (comp, cov_k) in covs.iter().enumerate() {
        if cov_k.nrows() != p || cov_k.ncols() != p {
            return Err(PyValueError::new_err(format!(
                "covariances[{comp}] has shape ({}, {}), expected ({p}, {p})",
                cov_k.nrows(),
                cov_k.ncols()
            )));
        }
        validate_finite_mat("covariances", cov_k.as_ref()).map_err(so_err_to_py)?;
        if matches!(ctype, GmmCovType::Diag | GmmCovType::Spherical) {
            for j in 0..p {
                if cov_k[(j, j)] <= 0.0 {
                    return Err(so_err_to_py(so_core::SoError::SingularMatrix(format!(
                        "gmm_score_samples: non-positive diagonal variance {} in component {comp}",
                        cov_k[(j, j)]
                    ))));
                }
            }
        }
    }

    let model = GaussianMixture {
        n_obs: 0,
        n_features: p,
        n_components: k,
        cov_type: ctype,
        weights: ws.to_vec(),
        means: mref.to_owned_mat(),
        covariances: covs,
        log_likelihood: 0.0,
        aic: 0.0,
        bic: 0.0,
        icl: 0.0,
        iterations: 0,
        converged: true,
    };
    let scores = py
        .detach(|| model.score_samples(xref))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, scores))
}

// ============================================================================
// High-Dimensional Shrinkage Covariance & Graphical Lasso
// ============================================================================

/// Analytical Ledoit–Wolf (2004) optimal shrinkage covariance estimator toward
/// the scaled identity target $\mu I_p$ using the maximum-likelihood `1/n` sample
/// covariance convention.
///
/// Returns a dict with keys:
/// - `covariance` (`ndarray[float64, (p, p)]`): shrunk covariance
///   $\hat{\Sigma} = (1 - \hat{\rho}) S + \hat{\rho} \mu I_p$.
/// - `shrinkage` (`float`): optimal shrinkage intensity $\hat{\rho} \in [0, 1]$.
/// - `target_scale` (`float`): isotropic target scale $\mu = \operatorname{tr}(S) / p$.
///
/// Degenerate isotropy convention: on $p = 1$, exact/numerical isotropy ($S = \mu I_p$),
/// or all-constant inputs ($X_c \equiv 0$, $\mu = 0$), StatOxide canonically reports
/// `shrinkage = 1.0` — the exact continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$
/// that keeps low-rank Woodbury diagonal shifts non-singular (`diag_shift = mu > 0`)
/// — whereas `scikit-learn` reports `0.0` (both yield the identical matrix $\mu I_p$).
#[pyfunction]
#[pyo3(signature = (x, ddof = None))]
fn ledoit_wolf_cov<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    ddof: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let res = py
        .detach(|| match ddof {
            None => so_multivar::ledoit_wolf_cov(xref),
            Some(d) => so_multivar::ledoit_wolf_cov_with_ddof(xref, d),
        })
        .map_err(so_err_to_py)?;
    shrinkage_cov_to_dict(py, res)
}

/// Compact $O(T^2 N)$ Ledoit–Wolf (2004) shrinkage covariance estimator returning the
/// factorized representation $\hat{\Sigma} = \texttt{diag\_shift} \cdot I_N + \texttt{factor}^\top \texttt{factor}$
/// without allocating an $N \times N$ covariance matrix.
#[pyfunction]
#[pyo3(signature = (x, ddof = None))]
fn ledoit_wolf_cov_low_rank<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    ddof: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let res: LowRankLedoitWolfResult = py
        .detach(|| match ddof {
            None => so_multivar::ledoit_wolf_cov_low_rank(xref),
            Some(d) => so_multivar::ledoit_wolf_cov_low_rank_with_ddof(xref, d),
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("factor", mat_to_pyarray2(py, res.factor.as_ref())?)?;
    out.set_item("diag_shift", res.diag_shift)?;
    out.set_item("shrinkage", res.shrinkage)?;
    out.set_item("target_scale", res.target_scale)?;
    Ok(out)
}

/// Compact $O(T N)$ centered sample-covariance factor $B \in \mathbb{R}^{T \times N}$
/// satisfying $B^\top B = \hat{\Sigma}_{\text{sample}}$ without forming an $N \times N$ matrix.
#[pyfunction]
#[pyo3(signature = (x, ddof = 1))]
fn sample_cov_low_rank<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    ddof: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let factor = py
        .detach(|| so_multivar::sample_cov_low_rank(xref, ddof))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, factor.as_ref())
}

/// Pairwise-complete NaN-aware Ledoit–Wolf shrinkage covariance estimator toward $\mu I_N$
/// with exact positive-semidefiniteness floor and configurable `ddof` (`0` or `1`) and
/// off-diagonal `low_overlap` policy (`"error"` or `"zero_off_diag"`).
#[pyfunction]
#[pyo3(signature = (x, min_periods = 2, ddof = None, low_overlap = None))]
fn ledoit_wolf_cov_pairwise_nan<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    min_periods: usize,
    ddof: Option<usize>,
    low_overlap: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let policy = match low_overlap {
        Some(name) => Some(parse_low_overlap_policy(name)?),
        None => None,
    };
    let res = py
        .detach(|| match (ddof, policy) {
            (None, None) => so_multivar::ledoit_wolf_cov_pairwise_nan(xref, min_periods),
            (d_opt, p_opt) => so_multivar::ledoit_wolf_cov_pairwise_nan_with_options(
                xref,
                min_periods,
                d_opt.unwrap_or(1),
                p_opt.unwrap_or(LowOverlapPolicy::Error),
            ),
        })
        .map_err(so_err_to_py)?;
    shrinkage_cov_to_dict(py, res)
}

/// Causal exponentially weighted moving-average (EWMA) covariance estimator with unbiased
/// reliability weights and optional variance-preserving diagonal shrinkage.
#[pyfunction]
#[pyo3(signature = (x, half_life, diag_shrinkage = 0.0))]
fn ewma_cov<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    half_life: f64,
    diag_shrinkage: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let cov = py
        .detach(|| so_multivar::ewma_cov(xref, half_life, diag_shrinkage))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, cov.as_ref())
}

/// Oracle Approximating Shrinkage (OAS — Chen, Wiesel, Eldar & Hero 2010, Eq. 23)
/// analytical shrinkage covariance estimator toward $\mu I_p$ using the
/// maximum-likelihood `1/n` sample covariance convention.
///
/// Implements the exact finite-$p$ Chen et al. (2010) Eq. (23) formula including the
/// $(1 - 2/p)\operatorname{tr}(S^2)$ and $(n + 1 - 2/p)$ terms (note that
/// `scikit-learn`'s `OAS` drops the $2/p$ terms).
///
/// Returns a dict with keys:
/// - `covariance` (`ndarray[float64, (p, p)]`): shrunk covariance
///   $\hat{\Sigma} = (1 - \hat{\rho}) S + \hat{\rho} \mu I_p$.
/// - `shrinkage` (`float`): optimal shrinkage intensity $\hat{\rho} \in [0, 1]$.
/// - `target_scale` (`float`): isotropic target scale $\mu = \operatorname{tr}(S) / p$.
///
/// Degenerate isotropy convention: on $p = 1$, exact/numerical isotropy ($S = \mu I_p$),
/// or all-constant inputs, StatOxide canonically reports `shrinkage = 1.0` — the exact
/// continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho}_{\text{OAS}} = 1.0$ (whereas
/// `scikit-learn` reports `0.0`; both yield $\hat{\Sigma} = \mu I_p$).
#[pyfunction]
#[pyo3(signature = (x,))]
fn oas_cov<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let res = py
        .detach(|| so_multivar::oas_cov(xref))
        .map_err(so_err_to_py)?;
    shrinkage_cov_to_dict(py, res)
}

/// Graphical Lasso sparse precision matrix estimation (Friedman, Hastie & Tibshirani 2008).
#[pyfunction]
#[pyo3(signature = (sample_cov, alpha, max_iter = 200, tol = 1e-5))]
fn graphical_lasso<'py>(
    py: Python<'py>,
    sample_cov: &Bound<'py, PyAny>,
    alpha: f64,
    max_iter: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let sh = Array2F64::extract(sample_cov)?;
    let sref = sh.as_mat_ref()?;
    let res: GraphicalLassoResult = py
        .detach(|| so_multivar::graphical_lasso(sref, alpha, tol, max_iter))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("covariance", mat_to_pyarray2(py, res.covariance.as_ref())?)?;
    out.set_item("precision", mat_to_pyarray2(py, res.precision.as_ref())?)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("dual_gap", res.dual_gap)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(out)
}

// ============================================================================
// Copulas (Pseudo-Observations, Bivariate, Elliptical, and Vine)
// ============================================================================

/// Compute empirical rank-based pseudo-observations $U_{ij} = R_{ij} / (n + 1) \in (0, 1)$.
#[pyfunction]
#[pyo3(signature = (x,))]
fn pseudo_observations<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let out = py
        .detach(|| so_multivar::pseudo_observations(xref))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, out.as_ref())
}

/// Fit a parametric bivariate copula (`independence`, `gaussian`, `student_t`,
/// `clayton`, `gumbel`, `frank`, or `joe`) via MLE or Kendall-tau inversion.
#[pyfunction]
#[pyo3(signature = (u, v, family = "clayton", method = "mle", n_samples = None, seed = 42))]
fn fit_bivariate_copula<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    family: &str,
    method: &str,
    n_samples: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let uh = Array1F64::extract(u)?;
    let vh = Array1F64::extract(v)?;
    let us = uh.as_slice()?;
    let vs = vh.as_slice()?;
    let fam = parse_bivar_copula_family(family)?;
    let use_itau = match method.to_ascii_lowercase().as_str() {
        "mle" | "ml" => false,
        "itau" | "kendall" | "tau" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid copula estimation method `{other}` (expected 'mle' or 'itau')"
            )));
        }
    };

    let (cop, ll, tau, (td_lo, td_hi), samples) = py
        .detach(|| -> so_core::SoResult<_> {
            let cop = if use_itau {
                BivariateCopula::fit_itau(fam, us, vs)?
            } else {
                BivariateCopula::fit_mle(fam, us, vs)?
            };
            let ll = cop.total_log_likelihood(us, vs)?;
            let tau = cop.kendall_tau()?;
            let td = cop.tail_dependence()?;
            let samp = match n_samples {
                Some(ns) => {
                    let mut rng = SoRng::seed(seed);
                    let pairs = cop.sample(ns, &mut rng)?;
                    Some(Mat::from_fn(pairs.len(), 2, |i, j| {
                        if j == 0 { pairs[i].0 } else { pairs[i].1 }
                    }))
                }
                None => None,
            };
            Ok((cop, ll, tau, td, samp))
        })
        .map_err(so_err_to_py)?;

    let (fam_label, params_dict, k_params) = bivar_copula_family_and_params(py, cop)?;
    let kf = k_params as f64;
    let nf = us.len() as f64;
    let aic = -2.0 * ll + 2.0 * kf;
    let bic = -2.0 * ll + kf * nf.ln();

    let out = PyDict::new(py);
    out.set_item("family", fam_label)?;
    out.set_item("params", params_dict)?;
    out.set_item("log_likelihood", ll)?;
    out.set_item("aic", aic)?;
    out.set_item("bic", bic)?;
    out.set_item("kendall_tau", tau)?;
    out.set_item("tail_dep_lower", td_lo)?;
    out.set_item("tail_dep_upper", td_hi)?;
    match samples {
        Some(m) => out.set_item("samples", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("samples", py.None())?,
    }
    Ok(out)
}

/// Evaluate the bivariate copula conditional CDF ($h$-function)
/// $h(u \mid v) = \partial C(u, v) / \partial v = P(U \le u \mid V = v)$
/// for scalar or broadcastable 1D arrays `(u, v)`.
#[pyfunction]
#[pyo3(signature = (u, v, family = "clayton", theta = None, rho = None, df = None))]
fn bivariate_copula_h_func<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    family: &str,
    theta: Option<f64>,
    rho: Option<f64>,
    df: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let cop = build_bivar_copula(family, theta, rho, df)?;
    let vu = ScalarOrArray1::extract(u)?;
    let vv = ScalarOrArray1::extract(v)?;
    let n_opt = resolve_broadcast_len(&[vu.array_len()?, vv.array_len()?])?;
    let u_view = vu.as_view()?;
    let v_view = vv.as_view()?;
    match n_opt {
        None => {
            let val = py
                .detach(|| cop.h_func(u_view.get(0), v_view.get(0)))
                .map_err(so_err_to_py)?;
            Ok(val.into_pyobject(py)?.into_any())
        }
        Some(n) => {
            let out = py
                .detach(|| -> so_core::SoResult<Vec<f64>> {
                    cop.validate()?;
                    let mut vals = Vec::with_capacity(n);
                    for i in 0..n {
                        vals.push(cop.h_func(u_view.get(i), v_view.get(i))?);
                    }
                    Ok(vals)
                })
                .map_err(so_err_to_py)?;
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

/// Evaluate the inverse bivariate copula conditional CDF $h^{-1}(p \mid v)$
/// returning $u \in (0, 1)$ such that $h(u \mid v) = p$ for scalar or broadcastable 1D arrays.
#[pyfunction]
#[pyo3(signature = (p, v, family = "clayton", theta = None, rho = None, df = None))]
fn bivariate_copula_h_inv<'py>(
    py: Python<'py>,
    p: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    family: &str,
    theta: Option<f64>,
    rho: Option<f64>,
    df: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let cop = build_bivar_copula(family, theta, rho, df)?;
    let vp = ScalarOrArray1::extract(p)?;
    let vv = ScalarOrArray1::extract(v)?;
    let n_opt = resolve_broadcast_len(&[vp.array_len()?, vv.array_len()?])?;
    let p_view = vp.as_view()?;
    let v_view = vv.as_view()?;
    match n_opt {
        None => {
            let val = py
                .detach(|| cop.h_inv(p_view.get(0), v_view.get(0)))
                .map_err(so_err_to_py)?;
            Ok(val.into_pyobject(py)?.into_any())
        }
        Some(n) => {
            let out = py
                .detach(|| -> so_core::SoResult<Vec<f64>> {
                    cop.validate()?;
                    let mut vals = Vec::with_capacity(n);
                    for i in 0..n {
                        vals.push(cop.h_inv(p_view.get(i), v_view.get(i))?);
                    }
                    Ok(vals)
                })
                .map_err(so_err_to_py)?;
            Ok(vec_f64_to_pyarray1(py, out).into_any())
        }
    }
}

/// Fit a $d$-dimensional Gaussian Copula by normal-score MLE on pseudo-observations.
#[pyfunction]
#[pyo3(signature = (u, n_samples = None, seed = 42))]
fn fit_gaussian_copula<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    n_samples: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let uh = Array2F64::extract(u)?;
    let uref = uh.as_mat_ref()?;
    let (cop, ll, samples): (GaussianCopula, f64, Option<Mat<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let cop = GaussianCopula::fit(uref)?;
            let ll = cop.total_log_likelihood(uref)?;
            let samp = match n_samples {
                Some(ns) => {
                    let mut rng = SoRng::seed(seed);
                    Some(cop.sample(ns, &mut rng)?)
                }
                None => None,
            };
            Ok((cop, ll, samp))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("dim", cop.dim)?;
    out.set_item("corr", mat_to_pyarray2(py, cop.corr.as_ref())?)?;
    out.set_item("log_likelihood", ll)?;
    match samples {
        Some(m) => out.set_item("samples", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("samples", py.None())?,
    }
    Ok(out)
}

/// Fit a $d$-dimensional Student-$t$ Copula on pseudo-observations.
#[pyfunction]
#[pyo3(signature = (u, n_samples = None, seed = 42))]
fn fit_student_t_copula<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    n_samples: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let uh = Array2F64::extract(u)?;
    let uref = uh.as_mat_ref()?;
    let (cop, ll, samples): (StudentTCopula, f64, Option<Mat<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let cop = StudentTCopula::fit(uref)?;
            let ll = cop.total_log_likelihood(uref)?;
            let samp = match n_samples {
                Some(ns) => {
                    let mut rng = SoRng::seed(seed);
                    Some(cop.sample(ns, &mut rng)?)
                }
                None => None,
            };
            Ok((cop, ll, samp))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("dim", cop.dim)?;
    out.set_item("corr", mat_to_pyarray2(py, cop.corr.as_ref())?)?;
    out.set_item("df", cop.df)?;
    out.set_item("log_likelihood", ll)?;
    match samples {
        Some(m) => out.set_item("samples", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("samples", py.None())?,
    }
    Ok(out)
}

/// Fit a C-Vine, D-Vine, or Dißmann R-Vine Copula with automatic pair-copula selection.
#[pyfunction]
#[pyo3(signature = (
    u,
    structure = "r_vine",
    criterion = "aic",
    families = None,
    n_samples = None,
    seed = 42,
))]
fn fit_vine_copula<'py>(
    py: Python<'py>,
    u: &Bound<'py, PyAny>,
    structure: &str,
    criterion: &str,
    families: Option<Vec<String>>,
    n_samples: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let uh = Array2F64::extract(u)?;
    let uref = uh.as_mat_ref()?;
    let st = parse_vine_structure(structure)?;
    let crit = parse_vine_criterion(criterion)?;
    let fams: Option<Vec<BivariateCopulaFamily>> = match families {
        Some(names) => Some(
            names
                .iter()
                .map(String::as_str)
                .map(parse_bivar_copula_family)
                .collect::<PyResult<Vec<_>>>()?,
        ),
        None => None,
    };

    let (vine, samples): (VineCopula, Option<Mat<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let vine = VineCopula::fit(uref, st, crit, fams.as_deref())?;
            let samp = match n_samples {
                Some(ns) => {
                    let mut rng = SoRng::seed(seed);
                    Some(vine.sample(ns, &mut rng)?)
                }
                None => None,
            };
            Ok((vine, samp))
        })
        .map_err(so_err_to_py)?;

    let pc_rows = PyList::empty(py);
    for row in &vine.pair_copulas {
        let py_row = PyList::empty(py);
        for cell in row {
            match cell {
                Some(cop) => {
                    let (flabel, pdict, _) = bivar_copula_family_and_params(py, *cop)?;
                    let entry = PyDict::new(py);
                    entry.set_item("family", flabel)?;
                    entry.set_item("params", pdict)?;
                    py_row.append(entry)?;
                }
                None => py_row.append(py.None())?,
            }
        }
        pc_rows.append(py_row)?;
    }

    let out = PyDict::new(py);
    out.set_item("dim", vine.dim)?;
    out.set_item("structure", vine_structure_label(vine.structure))?;
    out.set_item("criterion", vine_criterion_label(vine.criterion))?;
    out.set_item("perm", vec_usize_to_pyarray1(py, vine.perm)?)?;
    out.set_item("matrix", vine.matrix)?;
    out.set_item("max_matrix", vine.max_matrix)?;
    out.set_item("pair_copulas", pc_rows)?;
    out.set_item("log_likelihood", vine.log_likelihood)?;
    out.set_item("n_params", vine.n_params)?;
    out.set_item("aic", vine.aic)?;
    out.set_item("bic", vine.bic)?;
    match samples {
        Some(m) => out.set_item("samples", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("samples", py.None())?,
    }
    Ok(out)
}

// ============================================================================
// Extreme Value Theory (GEV, GPD, Mean Residual Life, Hill, Pickands)
// ============================================================================

/// Fit a Generalized Extreme Value (GEV) distribution to block maxima via MLE or PWM.
#[pyfunction]
#[pyo3(signature = (x, method = "mle", return_periods = None, alpha = 0.05, profile_ci = false))]
fn fit_gev<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    method: &str,
    return_periods: Option<&Bound<'py, PyAny>>,
    alpha: f64,
    profile_ci: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let m = parse_evt_method(method)?;
    let rph = match return_periods {
        Some(rp) => Some(Array1F64::extract(rp)?),
        None => None,
    };
    let rps = match &rph {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, rls): (GevFit, Option<Vec<ReturnLevelResult>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = GevFit::fit(xs, m)?;
            let rls = match rps {
                Some(periods) => {
                    let mut out_rl = Vec::with_capacity(periods.len());
                    for &p in periods {
                        let rl = if profile_ci {
                            fit.profile_return_level_ci(xs, p, alpha)?
                        } else {
                            fit.return_level(p, alpha)?
                        };
                        out_rl.push(rl);
                    }
                    Some(out_rl)
                }
                None => None,
            };
            Ok((fit, rls))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("method", evt_method_label(fit.method))?;
    out.set_item("loc", fit.loc)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("shape", fit.shape)?;
    out.set_item("se_loc", fit.se_loc)?;
    out.set_item("se_scale", fit.se_scale)?;
    out.set_item("se_shape", fit.se_shape)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match rls {
        Some(items) => {
            let list = PyList::empty(py);
            for rl in items {
                list.append(return_level_to_dict(py, rl)?)?;
            }
            out.set_item("return_levels", list)?;
        }
        None => out.set_item("return_levels", py.None())?,
    }
    Ok(out)
}

/// Fit a Peaks-Over-Threshold Generalized Pareto Distribution (GPD) via MLE or PWM.
#[pyfunction]
#[pyo3(signature = (x, threshold, method = "mle", return_periods = None, alpha = 0.05))]
fn fit_gpd<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    threshold: f64,
    method: &str,
    return_periods: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let m = parse_evt_method(method)?;
    let rph = match return_periods {
        Some(rp) => Some(Array1F64::extract(rp)?),
        None => None,
    };
    let rps = match &rph {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, rls): (GpdFit, Option<Vec<ReturnLevelResult>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = GpdFit::fit(xs, threshold, m)?;
            let rls = match rps {
                Some(periods) => {
                    let mut out_rl = Vec::with_capacity(periods.len());
                    for &p in periods {
                        out_rl.push(fit.return_level(p, alpha)?);
                    }
                    Some(out_rl)
                }
                None => None,
            };
            Ok((fit, rls))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("n_total", fit.n_total)?;
    out.set_item("n_exceed", fit.n_exceed)?;
    out.set_item("threshold", fit.threshold)?;
    out.set_item("exceed_rate", fit.exceed_rate)?;
    out.set_item("method", evt_method_label(fit.method))?;
    out.set_item("scale", fit.scale)?;
    out.set_item("shape", fit.shape)?;
    out.set_item("se_scale", fit.se_scale)?;
    out.set_item("se_shape", fit.se_shape)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match rls {
        Some(items) => {
            let list = PyList::empty(py);
            for rl in items {
                list.append(return_level_to_dict(py, rl)?)?;
            }
            out.set_item("return_levels", list)?;
        }
        None => out.set_item("return_levels", py.None())?,
    }
    Ok(out)
}

/// Compute Mean Residual Life (mean excess) diagnostics across candidate thresholds.
#[pyfunction]
#[pyo3(signature = (x, thresholds, alpha = 0.05))]
fn mean_residual_life<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    thresholds: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let th = Array1F64::extract(thresholds)?;
    let xs = xh.as_slice()?;
    let ts = th.as_slice()?;

    let pts: Vec<MeanResidualLifePoint> = py
        .detach(|| so_multivar::mean_residual_life(xs, ts, alpha))
        .map_err(so_err_to_py)?;

    let mut thr_out = Vec::with_capacity(pts.len());
    let mut n_exc = Vec::with_capacity(pts.len());
    let mut mean_exc = Vec::with_capacity(pts.len());
    let mut se_out = Vec::with_capacity(pts.len());
    let mut lo_out = Vec::with_capacity(pts.len());
    let mut hi_out = Vec::with_capacity(pts.len());
    let py_pts = PyList::empty(py);

    for p in pts {
        thr_out.push(p.threshold);
        n_exc.push(p.n_exceed);
        mean_exc.push(p.mean_excess);
        se_out.push(p.std_error);
        lo_out.push(p.ci_lower);
        hi_out.push(p.ci_upper);
        let d = PyDict::new(py);
        d.set_item("threshold", p.threshold)?;
        d.set_item("n_exceed", p.n_exceed)?;
        d.set_item("mean_excess", p.mean_excess)?;
        d.set_item("std_err", p.std_error)?;
        d.set_item("ci_lower", p.ci_lower)?;
        d.set_item("ci_upper", p.ci_upper)?;
        py_pts.append(d)?;
    }

    let out = PyDict::new(py);
    out.set_item("thresholds", vec_f64_to_pyarray1(py, thr_out))?;
    out.set_item("n_exceed", vec_usize_to_pyarray1(py, n_exc)?)?;
    out.set_item("mean_excess", vec_f64_to_pyarray1(py, mean_exc))?;
    out.set_item("std_err", vec_f64_to_pyarray1(py, se_out))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, lo_out))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, hi_out))?;
    out.set_item("points", py_pts)?;
    Ok(out)
}

/// Nonparametric Hill (1975) tail-index estimator for heavy-tailed distributions.
#[pyfunction]
#[pyo3(signature = (x, k))]
fn hill_estimator<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_multivar::hill_estimator(xs, k))
        .map_err(so_err_to_py)?;
    tail_index_to_dict(py, res)
}

/// Nonparametric Pickands (1975) tail-index estimator across all extreme-value domains.
#[pyfunction]
#[pyo3(signature = (x, k))]
fn pickands_estimator<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    k: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_multivar::pickands_estimator(xs, k))
        .map_err(so_err_to_py)?;
    tail_index_to_dict(py, res)
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `multivar` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "multivar")?;
    // Rich frozen model result handles
    sub.add_class::<PyPcaResult>()?;
    sub.add_class::<PySemResult>()?;
    // PCA, Factor Analysis, CCA, PLS, FastICA
    sub.add_function(wrap_pyfunction!(fit_pca, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_randomized_pca, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_probabilistic_pca, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sparse_pca, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_factor_analysis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_cca, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_pls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fast_ica, &sub)?)?;
    // SEM
    sub.add_function(wrap_pyfunction!(fit_sem, &sub)?)?;
    // Multivariate hypothesis tests
    sub.add_function(wrap_pyfunction!(hotelling_t2_1samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hotelling_t2_2samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(manova, &sub)?)?;
    sub.add_function(wrap_pyfunction!(box_m_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mardia_normality_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(henze_zirkler_test, &sub)?)?;
    // LDA / QDA / GMM
    sub.add_function(wrap_pyfunction!(fit_lda, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_qda, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gmm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gmm_score_samples, &sub)?)?;
    // High-dimensional covariance & precision
    sub.add_function(wrap_pyfunction!(ledoit_wolf_cov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ledoit_wolf_cov_low_rank, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_cov_low_rank, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ledoit_wolf_cov_pairwise_nan, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ewma_cov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(oas_cov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(graphical_lasso, &sub)?)?;
    // Copulas
    sub.add_function(wrap_pyfunction!(pseudo_observations, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_bivariate_copula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bivariate_copula_h_func, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bivariate_copula_h_inv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gaussian_copula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_student_t_copula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_vine_copula, &sub)?)?;
    // Extreme Value Theory
    sub.add_function(wrap_pyfunction!(fit_gev, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gpd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mean_residual_life, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hill_estimator, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pickands_estimator, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.multivar", &sub)?;
    Ok(())
}
