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
use pyo3::types::{PyDict, PyIterator, PyList};
use so_core::{CoefficientRow, ColumnView, ConfInt, MissingPolicy, SoRng, SummaryTable, Table};
use so_linalg::{Mat, validate_finite_mat};
use so_multivar::{
    BivariateCopula, BivariateCopulaFamily, BoxMResult, CanonicalTest, Cca, DifType, EtsDifFlag,
    EvtMethod, FactorAnalysis, FactorAnalysisConfig, FactorMethod, FactorRotation,
    FactorScoreMethod, FastIca, FastIcaConfig, FimlSemFit, GaussianCopula, GaussianMixture, GevFit,
    GmmConfig, GmmCovType, GpdFit, GraphicalLassoResult, HenzeZirklerResult, HotellingResult,
    IcaAlgorithm, IcaFun, ItemFitSChi2, ItemType, LdaModel, LowOverlapPolicy,
    LowRankLedoitWolfResult, LrDifRow, M2FitResult, ManovaResult, ManovaStat, MantelHaenszelDifRow,
    MardiaTestResult, MeanResidualLifePoint, MirtAlgorithm, MirtConfig, MirtFit, MirtItemParams,
    MirtModel, Pca, PcaConfig, PersonScoreResult, PlsRegression, PolychoricMatrixResult,
    PolychoricResult, PolyserialResult, ProbabilisticPca, QdaModel, RandomizedPca,
    ReturnLevelResult, SemConfig, SemEstimator, SemFit, SemMissing, SemModel, SemModelSpec,
    SemOperator, SemSeKind, ShrinkageCovResult, SparsePca, StudentTCopula, TailIndexEstimate,
    VineCopula, VineCriterion, VineStructure, WlsmvSemFit,
    bivariate_normal_cdf as core_bivariate_normal_cdf, fit_fiml as core_fit_fiml,
    fit_wlsmv as core_fit_wlsmv, lr_dif as core_lr_dif,
    mantel_haenszel_dif as core_mantel_haenszel_dif, polychoric_corr as core_polychoric_corr,
    polychoric_matrix as core_polychoric_matrix, polychoric_matrix_from_mat,
    polyserial_corr as core_polyserial_corr, tetrachoric_corr as core_tetrachoric_corr,
};

use crate::arrow_bridge::extract_table;
use crate::numpy_bridge::{
    Array1F64, Array2F64, ScalarOrArray1, extract_bool_vec, extract_design_2d, extract_usize_vec,
    mat_to_pyarray2, reject_numpy_masked, resolve_broadcast_len, vec_f64_to_pyarray1,
    vec_mat_to_pyarray3, vec_usize_to_pyarray1,
};
use crate::result_common::{
    PyReadonlyMapping, PySummaryTable, build_normal_summary_table, compute_confint_matrix,
    dict_to_pandas, dict_to_polars, extract_f64_no_bool_py, extract_opt_f64_no_bool_py,
    extract_opt_usize_no_bool_py, extract_u64_no_bool_py, extract_usize_no_bool_py,
    extract_usize_vec_no_bool, mapping_contains, mapping_get, mapping_getitem, mapping_items,
    mapping_iter, mapping_keys, mapping_len, mapping_values, parse_opt_missing_policy,
    weight_kind_label,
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
        "wlsmv" => Ok(SemEstimator::Wlsmv),
        other => Err(PyValueError::new_err(format!(
            "invalid SEM estimator `{other}` (expected 'ml', 'gls', 'uls', 'dwls', or 'wlsmv')"
        ))),
    }
}

fn sem_estimator_label(e: SemEstimator) -> &'static str {
    match e {
        SemEstimator::Ml => "ml",
        SemEstimator::Gls => "gls",
        SemEstimator::Uls => "uls",
        SemEstimator::Dwls => "dwls",
        SemEstimator::Wlsmv => "wlsmv",
    }
}

fn parse_sem_missing(name: &str) -> PyResult<SemMissing> {
    match name.to_ascii_lowercase().as_str() {
        "listwise" | "complete" => Ok(SemMissing::Listwise),
        "fiml" | "ml" => Ok(SemMissing::Fiml),
        other => Err(PyValueError::new_err(format!(
            "invalid SEM missing strategy `{other}` (expected 'listwise' or 'fiml')"
        ))),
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
    missing = "listwise",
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
    missing: &str,
) -> PyResult<PySemResult> {
    let spec = SemModelSpec::parse(formula).map_err(so_err_to_py)?;
    let cfg = SemConfig {
        estimator: parse_sem_estimator(estimator)?,
        se_kind: parse_sem_se(se)?,
        std_lv,
        max_iter,
        tol,
        missing: parse_sem_missing(missing)?,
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
// Wave C4 (Slice 3C): Polychoric / Tetrachoric / Polyserial, SEM WLSMV & FIML,
// Multidimensional IRT (`fit_mirt`) and DIF (`mantel_haenszel_dif`, `lr_dif`)
// ============================================================================

fn recode_ordinal_dense(raw: &[usize]) -> Vec<usize> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut levels = raw.to_vec();
    levels.sort_unstable();
    levels.dedup();
    if levels.len() <= 1 {
        return vec![0; raw.len()];
    }
    raw.iter()
        .map(|&v| levels.partition_point(|&lv| lv < v))
        .collect()
}

fn parse_item_type(name: &str) -> PyResult<ItemType> {
    match name.to_ascii_lowercase().as_str() {
        "1pl" | "rasch" | "rasch1pl" | "rasch_1pl" | "1_pl" => Ok(ItemType::Rasch1Pl),
        "2pl" | "two_pl" | "2_pl" => Ok(ItemType::TwoPl),
        "3pl" | "three_pl" | "3_pl" => Ok(ItemType::ThreePl),
        "4pl" | "four_pl" | "4_pl" => Ok(ItemType::FourPl),
        "grm" | "graded" => Ok(ItemType::Grm),
        "gpcm" | "generalized_partial_credit" => Ok(ItemType::Gpcm),
        other => Err(PyValueError::new_err(format!(
            "invalid MIRT item_type `{other}` (expected '1pl'/'rasch', '2pl', '3pl', '4pl', 'grm', or 'gpcm')"
        ))),
    }
}

fn item_type_label(it: ItemType) -> &'static str {
    match it {
        ItemType::Rasch1Pl => "1pl",
        ItemType::TwoPl => "2pl",
        ItemType::ThreePl => "3pl",
        ItemType::FourPl => "4pl",
        ItemType::Grm => "grm",
        ItemType::Gpcm => "gpcm",
    }
}

fn parse_mirt_item_types(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<ItemType>> {
    let Some(val) = obj else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(single) = val.extract::<String>() {
        return Ok(vec![parse_item_type(&single)?]);
    }
    let iter = val.try_iter().map_err(|_| {
        PyTypeError::new_err("`item_types` must be None, a string, or a sequence of strings")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let s: String = item?.extract()?;
        out.push(parse_item_type(&s)?);
    }
    Ok(out)
}

fn parse_mirt_algorithm(name: &str) -> PyResult<MirtAlgorithm> {
    match name.to_ascii_lowercase().as_str() {
        "em" | "ghq" | "bock_aitkin" => Ok(MirtAlgorithm::Em),
        "mhrm" | "mh_rm" | "mh-rm" => Ok(MirtAlgorithm::Mhrm),
        other => Err(PyValueError::new_err(format!(
            "invalid MIRT algorithm `{other}` (expected 'em' or 'mhrm')"
        ))),
    }
}

fn mirt_algorithm_label(alg: MirtAlgorithm) -> &'static str {
    match alg {
        MirtAlgorithm::Em => "em",
        MirtAlgorithm::Mhrm => "mhrm",
    }
}

fn parse_dif_type(name: &str) -> PyResult<DifType> {
    match name.to_ascii_lowercase().as_str() {
        "uniform" => Ok(DifType::Uniform),
        "non_uniform" | "non-uniform" | "nonuniform" => Ok(DifType::NonUniform),
        "omnibus" | "both" | "all" => Ok(DifType::Omnibus),
        other => Err(PyValueError::new_err(format!(
            "invalid DIF type `{other}` (expected 'uniform', 'non_uniform', or 'omnibus')"
        ))),
    }
}

fn dif_type_label(dt: DifType) -> &'static str {
    match dt {
        DifType::Uniform => "uniform",
        DifType::NonUniform => "non_uniform",
        DifType::Omnibus => "omnibus",
    }
}

fn ets_dif_flag_label(flag: EtsDifFlag) -> &'static str {
    match flag {
        EtsDifFlag::A => "A",
        EtsDifFlag::B => "B",
        EtsDifFlag::C => "C",
    }
}

fn extract_bool_matrix_2d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<bool>>> {
    reject_numpy_masked(obj, name)?;
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<'_, bool>>() {
        let shape = arr.shape();
        let view = arr.as_array();
        let mut out = Vec::with_capacity(shape[0]);
        for i in 0..shape[0] {
            out.push((0..shape[1]).map(|j| view[(i, j)]).collect());
        }
        return Ok(out);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "`{name}` must be a 2D boolean array or list of lists"
        ))
    })?;
    let mut rows = Vec::new();
    for item in iter {
        let row_obj = item?;
        rows.push(extract_bool_vec(&row_obj)?);
    }
    Ok(rows)
}

fn extract_sem_raw_data(
    py: Python<'_>,
    data_obj: &Bound<'_, PyAny>,
    var_names: Option<Vec<String>>,
    spec: &SemModelSpec,
) -> PyResult<(Mat<f64>, Vec<String>)> {
    if let Some(names) = var_names {
        if let Ok(mat_h) = Array2F64::extract(data_obj) {
            return Ok((mat_h.as_mat_ref()?.to_owned_mat(), names));
        }
        let table = extract_table(py, data_obj)?;
        table_to_sem_matrix(&table, spec)
    } else if let Ok(table) = extract_table(py, data_obj) {
        table_to_sem_matrix(&table, spec)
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
        Ok((mref.to_owned_mat(), spec.observed_vars.clone()))
    }
}

// ----------------------------------------------------------------------------
// 1. Polychoric, Tetrachoric, Polyserial & Bivariate Normal CDF
// ----------------------------------------------------------------------------

/// High-accuracy standard bivariate normal CDF $\Phi_2(h, k; \rho)$.
#[pyfunction]
#[pyo3(signature = (h, k, rho))]
fn bivariate_normal_cdf(
    #[pyo3(from_py_with = extract_f64_no_bool_py)] h: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] k: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] rho: f64,
) -> f64 {
    core_bivariate_normal_cdf(h, k, rho)
}

const POLYCHORIC_MAPPING_KEYS: &[&str] = &[
    "rho",
    "std_error",
    "thresholds_x",
    "thresholds_y",
    "log_likelihood",
    "n_obs",
];

/// Frozen polychoric / tetrachoric correlation result handle.
#[pyclass(
    frozen,
    mapping,
    name = "PolychoricResult",
    module = "statoxide.multivar"
)]
struct PyPolychoricResult {
    fit: PolychoricResult,
}

impl PyReadonlyMapping for PyPolychoricResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(POLYCHORIC_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("rho", self.fit.rho)?;
        out.set_item("std_error", self.fit.std_error)?;
        out.set_item(
            "thresholds_x",
            PyArray1::from_slice(py, &self.fit.thresholds_x),
        )?;
        out.set_item(
            "thresholds_y",
            PyArray1::from_slice(py, &self.fit.thresholds_y),
        )?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("n_obs", self.fit.n_obs)?;
        Ok(out)
    }
}

#[pymethods]
impl PyPolychoricResult {
    #[getter]
    fn rho(&self) -> f64 {
        self.fit.rho
    }
    #[getter]
    fn std_error(&self) -> f64 {
        self.fit.std_error
    }
    #[getter]
    fn thresholds_x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.thresholds_x)
    }
    #[getter]
    fn thresholds_y<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.thresholds_y)
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.log_likelihood
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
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

    fn __repr__(&self) -> String {
        format!(
            "PolychoricResult(rho={:.6}, std_error={:.6}, n_obs={})",
            self.fit.rho, self.fit.std_error, self.fit.n_obs,
        )
    }
}

const POLYSERIAL_MAPPING_KEYS: &[&str] =
    &["rho", "std_error", "thresholds", "log_likelihood", "n_obs"];

/// Frozen polyserial correlation result handle returned by `polyserial_corr`.
#[pyclass(
    frozen,
    mapping,
    name = "PolyserialResult",
    module = "statoxide.multivar"
)]
struct PyPolyserialResult {
    fit: PolyserialResult,
}

impl PyReadonlyMapping for PyPolyserialResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(POLYSERIAL_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("rho", self.fit.rho)?;
        out.set_item("std_error", self.fit.std_error)?;
        out.set_item("thresholds", PyArray1::from_slice(py, &self.fit.thresholds))?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("n_obs", self.fit.n_obs)?;
        Ok(out)
    }
}

#[pymethods]
impl PyPolyserialResult {
    #[getter]
    fn rho(&self) -> f64 {
        self.fit.rho
    }
    #[getter]
    fn std_error(&self) -> f64 {
        self.fit.std_error
    }
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.thresholds)
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.log_likelihood
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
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

    fn __repr__(&self) -> String {
        format!(
            "PolyserialResult(rho={:.6}, std_error={:.6}, n_obs={})",
            self.fit.rho, self.fit.std_error, self.fit.n_obs,
        )
    }
}

const POLYCHORIC_MATRIX_MAPPING_KEYS: &[&str] = &[
    "corr",
    "thresholds",
    "n_categories",
    "gamma",
    "gamma_corr",
    "n_obs",
];

fn thresholds_to_pylist<'py>(py: Python<'py>, thrs: &[Vec<f64>]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for ts in thrs {
        list.append(PyArray1::from_slice(py, ts))?;
    }
    Ok(list)
}

/// Frozen multivariate polychoric correlation matrix handle returned by `polychoric_matrix`.
#[pyclass(
    frozen,
    mapping,
    name = "PolychoricMatrixResult",
    module = "statoxide.multivar"
)]
struct PyPolychoricMatrixResult {
    fit: PolychoricMatrixResult,
}

impl PyReadonlyMapping for PyPolychoricMatrixResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(POLYCHORIC_MATRIX_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("corr", mat_to_pyarray2(py, self.fit.corr.as_ref())?)?;
        out.set_item(
            "thresholds",
            thresholds_to_pylist(py, &self.fit.thresholds)?,
        )?;
        out.set_item(
            "n_categories",
            vec_usize_to_pyarray1(py, self.fit.n_categories.clone())?,
        )?;
        out.set_item("gamma", mat_to_pyarray2(py, self.fit.gamma.as_ref())?)?;
        out.set_item(
            "gamma_corr",
            mat_to_pyarray2(py, self.fit.gamma_corr.as_ref())?,
        )?;
        out.set_item("n_obs", self.fit.n_obs)?;
        Ok(out)
    }
}

#[pymethods]
impl PyPolychoricMatrixResult {
    #[getter]
    fn corr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.corr.as_ref())
    }
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        thresholds_to_pylist(py, &self.fit.thresholds)
    }
    #[getter]
    fn n_categories<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.n_categories.clone())
    }
    #[getter]
    fn gamma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.gamma.as_ref())
    }
    #[getter]
    fn gamma_corr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.gamma_corr.as_ref())
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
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

    fn __repr__(&self) -> String {
        format!(
            "PolychoricMatrixResult(n_vars={}, n_obs={})",
            self.fit.n_categories.len(),
            self.fit.n_obs,
        )
    }
}

/// Estimate the two-step Olsson (1979) polychoric correlation between two ordinal variables.
#[pyfunction]
#[pyo3(signature = (x, y, zero_add = None))]
fn polychoric_corr(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] zero_add: Option<f64>,
) -> PyResult<PyPolychoricResult> {
    let xu = recode_ordinal_dense(&extract_usize_vec_no_bool(x, "x")?);
    let yu = recode_ordinal_dense(&extract_usize_vec_no_bool(y, "y")?);
    let fit = py
        .detach(|| core_polychoric_corr(&xu, &yu, zero_add))
        .map_err(so_err_to_py)?;
    Ok(PyPolychoricResult { fit })
}

/// Estimate the tetrachoric correlation between two binary variables.
#[pyfunction]
#[pyo3(signature = (x, y, zero_add = None))]
fn tetrachoric_corr(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] zero_add: Option<f64>,
) -> PyResult<PyPolychoricResult> {
    let xb = extract_bool_vec(x)?;
    let yb = extract_bool_vec(y)?;
    let fit = py
        .detach(|| core_tetrachoric_corr(&xb, &yb, zero_add))
        .map_err(so_err_to_py)?;
    Ok(PyPolychoricResult { fit })
}

/// Estimate the two-step Olsson (1982) polyserial correlation between continuous `x_cont`
/// and ordinal `y_ord`.
#[pyfunction]
#[pyo3(signature = (x_cont, y_ord))]
fn polyserial_corr(
    py: Python<'_>,
    x_cont: &Bound<'_, PyAny>,
    y_ord: &Bound<'_, PyAny>,
) -> PyResult<PyPolyserialResult> {
    let xh = Array1F64::extract(x_cont)?;
    let xs = xh.as_slice()?;
    let yu = recode_ordinal_dense(&extract_usize_vec_no_bool(y_ord, "y_ord")?);
    let fit = py
        .detach(|| core_polyserial_corr(xs, &yu))
        .map_err(so_err_to_py)?;
    Ok(PyPolyserialResult { fit })
}

/// Estimate the full $p \times p$ polychoric correlation matrix, thresholds, and joint
/// asymptotic covariance matrix $\hat{\Gamma}$ from an $(N, p)$ ordinal integer matrix
/// or a sequence of $p$ ordinal integer column vectors.
#[pyfunction]
#[pyo3(signature = (data, zero_add = None))]
fn polychoric_matrix(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] zero_add: Option<f64>,
) -> PyResult<PyPolychoricMatrixResult> {
    if let Ok(mat_h) = Array2F64::extract(data) {
        let mref = mat_h.as_mat_ref()?;
        let fit = py
            .detach(|| polychoric_matrix_from_mat(mref, zero_add))
            .map_err(so_err_to_py)?;
        return Ok(PyPolychoricMatrixResult { fit });
    }
    let iter = data.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`data` must be a 2D integer-valued ordinal matrix or sequence of 1D ordinal columns",
        )
    })?;
    let mut cols: Vec<Vec<usize>> = Vec::new();
    for item in iter {
        let col_obj = item?;
        cols.push(recode_ordinal_dense(&extract_usize_vec_no_bool(
            &col_obj, "column",
        )?));
    }
    let fit = py
        .detach(|| core_polychoric_matrix(&cols, zero_add))
        .map_err(so_err_to_py)?;
    Ok(PyPolychoricMatrixResult { fit })
}

// ----------------------------------------------------------------------------
// 2. Ordinal WLSMV SEM (`WlsmvSemResult`) & Missing-Data FIML SEM (`FimlSemResult`)
// ----------------------------------------------------------------------------

const WLSMV_SEM_MAPPING_KEYS: &[&str] = &[
    "sem_fit",
    "thresholds",
    "polychoric_corr",
    "gamma_corr",
    "naive_chi2",
    "shift_scale_a",
    "shift_b",
    "wlsmv_chi2",
    "wlsmv_p_value",
    "mv_df",
    "mv_chi2",
];

/// Frozen ordinal WLSMV Structural Equation Modeling result handle returned by `fit_sem_wlsmv`.
#[pyclass(
    frozen,
    mapping,
    name = "WlsmvSemResult",
    module = "statoxide.multivar"
)]
struct PyWlsmvSemResult {
    fit: WlsmvSemFit,
}

impl PyReadonlyMapping for PyWlsmvSemResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(WLSMV_SEM_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "sem_fit",
            Py::new(
                py,
                PySemResult {
                    fit: self.fit.sem_fit.clone(),
                },
            )?,
        )?;
        out.set_item(
            "thresholds",
            thresholds_to_pylist(py, &self.fit.thresholds)?,
        )?;
        out.set_item(
            "polychoric_corr",
            mat_to_pyarray2(py, self.fit.polychoric_corr.as_ref())?,
        )?;
        out.set_item(
            "gamma_corr",
            mat_to_pyarray2(py, self.fit.gamma_corr.as_ref())?,
        )?;
        out.set_item("naive_chi2", self.fit.naive_chi2)?;
        out.set_item("shift_scale_a", self.fit.shift_scale_a)?;
        out.set_item("shift_b", self.fit.shift_b)?;
        out.set_item("wlsmv_chi2", self.fit.wlsmv_chi2)?;
        out.set_item("wlsmv_p_value", self.fit.wlsmv_p_value)?;
        out.set_item("mv_df", self.fit.mv_df)?;
        out.set_item("mv_chi2", self.fit.mv_chi2)?;
        Ok(out)
    }
}

#[pymethods]
impl PyWlsmvSemResult {
    #[getter]
    fn sem_fit(&self) -> PySemResult {
        PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
    }
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        thresholds_to_pylist(py, &self.fit.thresholds)
    }
    #[getter]
    fn polychoric_corr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.polychoric_corr.as_ref())
    }
    #[getter]
    fn gamma_corr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.gamma_corr.as_ref())
    }
    #[getter]
    fn naive_chi2(&self) -> f64 {
        self.fit.naive_chi2
    }
    #[getter]
    fn shift_scale_a(&self) -> f64 {
        self.fit.shift_scale_a
    }
    #[getter]
    fn shift_b(&self) -> f64 {
        self.fit.shift_b
    }
    #[getter]
    fn wlsmv_chi2(&self) -> f64 {
        self.fit.wlsmv_chi2
    }
    #[getter]
    fn wlsmv_p_value(&self) -> f64 {
        self.fit.wlsmv_p_value
    }
    #[getter]
    fn mv_df(&self) -> f64 {
        self.fit.mv_df
    }
    #[getter]
    fn mv_chi2(&self) -> f64 {
        self.fit.mv_chi2
    }

    fn summary(&self) -> PySummaryTable {
        PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
        .summary()
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
        .build_tidy_dict(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
        .glance(py)?;
        out.set_item("naive_chi2", self.fit.naive_chi2)?;
        out.set_item("wlsmv_chi2", self.fit.wlsmv_chi2)?;
        out.set_item("wlsmv_p_value", self.fit.wlsmv_p_value)?;
        out.set_item("shift_scale_a", self.fit.shift_scale_a)?;
        out.set_item("shift_b", self.fit.shift_b)?;
        Ok(out)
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

    fn __repr__(&self) -> String {
        format!(
            "WlsmvSemResult(n_obs={}, df={}, wlsmv_chi2={:.4}, cfi={:.4}, rmsea={:.4})",
            self.fit.sem_fit.n_obs,
            self.fit.sem_fit.fit_indices.df,
            self.fit.wlsmv_chi2,
            self.fit.sem_fit.fit_indices.cfi,
            self.fit.sem_fit.fit_indices.rmsea,
        )
    }
}

/// Fit an ordinal Structural Equation Model via WLSMV (Delta parameterization +
/// polychoric correlations + Asparouhov–Muthén 2010 scaled-shifted $\chi^2$).
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    var_names = None,
    max_iter = 1000,
    tol = 1e-9,
    std_lv = false,
))]
fn fit_sem_wlsmv(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    var_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    std_lv: bool,
) -> PyResult<PyWlsmvSemResult> {
    let spec = SemModelSpec::parse(formula).map_err(so_err_to_py)?;
    let (mat, names) = extract_sem_raw_data(py, data, var_names, &spec)?;
    let cfg = SemConfig {
        estimator: SemEstimator::Wlsmv,
        se_kind: SemSeKind::Robust,
        std_lv,
        max_iter,
        tol,
        missing: SemMissing::Listwise,
    };
    let fit = py
        .detach(|| {
            let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
            core_fit_wlsmv(&spec, mat.as_ref(), &name_refs, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyWlsmvSemResult { fit })
}

const FIML_SEM_MAPPING_KEYS: &[&str] = &[
    "sem_fit",
    "intercepts",
    "intercept_std_errors",
    "implied_means",
    "h1_means",
    "h1_cov",
    "h1_log_likelihood",
    "baseline_log_likelihood",
    "n_patterns",
];

/// Frozen missing-data FIML Structural Equation Modeling result handle returned by `fit_sem_fiml`.
#[pyclass(frozen, mapping, name = "FimlSemResult", module = "statoxide.multivar")]
struct PyFimlSemResult {
    fit: FimlSemFit,
}

impl PyReadonlyMapping for PyFimlSemResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(FIML_SEM_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "sem_fit",
            Py::new(
                py,
                PySemResult {
                    fit: self.fit.sem_fit.clone(),
                },
            )?,
        )?;
        out.set_item("intercepts", PyArray1::from_slice(py, &self.fit.intercepts))?;
        out.set_item(
            "intercept_std_errors",
            PyArray1::from_slice(py, &self.fit.intercept_std_errors),
        )?;
        out.set_item(
            "implied_means",
            PyArray1::from_slice(py, &self.fit.implied_means),
        )?;
        out.set_item("h1_means", PyArray1::from_slice(py, &self.fit.h1_means))?;
        out.set_item("h1_cov", mat_to_pyarray2(py, self.fit.h1_cov.as_ref())?)?;
        out.set_item("h1_log_likelihood", self.fit.h1_log_likelihood)?;
        out.set_item("baseline_log_likelihood", self.fit.baseline_log_likelihood)?;
        out.set_item("n_patterns", self.fit.n_patterns)?;
        Ok(out)
    }
}

#[pymethods]
impl PyFimlSemResult {
    #[getter]
    fn sem_fit(&self) -> PySemResult {
        PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
    }
    #[getter]
    fn intercepts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.intercepts)
    }
    #[getter]
    fn intercept_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.intercept_std_errors)
    }
    #[getter]
    fn implied_means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.implied_means)
    }
    #[getter]
    fn h1_means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.h1_means)
    }
    #[getter]
    fn h1_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.h1_cov.as_ref())
    }
    #[getter]
    fn h1_log_likelihood(&self) -> f64 {
        self.fit.h1_log_likelihood
    }
    #[getter]
    fn baseline_log_likelihood(&self) -> f64 {
        self.fit.baseline_log_likelihood
    }
    #[getter]
    fn n_patterns(&self) -> usize {
        self.fit.n_patterns
    }

    fn summary(&self) -> PySummaryTable {
        PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
        .summary()
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
        .build_tidy_dict(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PySemResult {
            fit: self.fit.sem_fit.clone(),
        }
        .glance(py)?;
        out.set_item("h1_log_likelihood", self.fit.h1_log_likelihood)?;
        out.set_item("baseline_log_likelihood", self.fit.baseline_log_likelihood)?;
        out.set_item("n_patterns", self.fit.n_patterns)?;
        Ok(out)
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

    fn __repr__(&self) -> String {
        format!(
            "FimlSemResult(n_obs={}, n_patterns={}, chi2={:.4}, cfi={:.4}, rmsea={:.4})",
            self.fit.sem_fit.n_obs,
            self.fit.n_patterns,
            self.fit.sem_fit.fit_indices.chi2,
            self.fit.sem_fit.fit_indices.cfi,
            self.fit.sem_fit.fit_indices.rmsea,
        )
    }
}

/// Fit a Structural Equation Model with missing data (`NaN`) via Full Information Maximum
/// Likelihood (FIML).
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    var_names = None,
    max_iter = 1000,
    tol = 1e-9,
    std_lv = false,
))]
fn fit_sem_fiml(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    var_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    std_lv: bool,
) -> PyResult<PyFimlSemResult> {
    let spec = SemModelSpec::parse(formula).map_err(so_err_to_py)?;
    let (mat, names) = extract_sem_raw_data(py, data, var_names, &spec)?;
    let cfg = SemConfig {
        estimator: SemEstimator::Ml,
        se_kind: SemSeKind::Observed,
        std_lv,
        max_iter,
        tol,
        missing: SemMissing::Fiml,
    };
    let fit = py
        .detach(|| {
            let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
            core_fit_fiml(&spec, mat.as_ref(), &name_refs, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyFimlSemResult { fit })
}

// ----------------------------------------------------------------------------
// 3. Multidimensional IRT (`MirtResult`, `fit_mirt`) & DIF (`DifResult`)
// ----------------------------------------------------------------------------

fn mirt_item_to_dict<'py>(py: Python<'py>, item: &MirtItemParams) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("item_type", item_type_label(item.item_type))?;
    d.set_item("n_categories", item.n_categories)?;
    d.set_item("slopes", PyArray1::from_slice(py, &item.slopes))?;
    d.set_item("intercepts", PyArray1::from_slice(py, &item.intercepts))?;
    d.set_item("guessing", item.guessing)?;
    d.set_item("upper_asymptote", item.upper_asymptote)?;
    d.set_item("difficulty", item.difficulty)?;
    Ok(d)
}

fn mirt_items_to_pylist<'py>(
    py: Python<'py>,
    items: &[MirtItemParams],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for item in items {
        list.append(mirt_item_to_dict(py, item)?)?;
    }
    Ok(list)
}

fn person_score_to_dict<'py>(
    py: Python<'py>,
    res: &PersonScoreResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("scores", mat_to_pyarray2(py, res.scores.as_ref())?)?;
    out.set_item("std_errors", mat_to_pyarray2(py, res.std_errors.as_ref())?)?;
    out.set_item("at_boundary", res.at_boundary.clone())?;
    Ok(out)
}

fn item_fit_s_chi2_to_pylist<'py>(
    py: Python<'py>,
    rows: &[ItemFitSChi2],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for r in rows {
        let d = PyDict::new(py);
        d.set_item("item_index", r.item_index)?;
        d.set_item("s_chi2", r.s_chi2)?;
        d.set_item("df", r.df)?;
        d.set_item("p_value", r.p_value)?;
        d.set_item("n_bins", r.n_bins)?;
        list.append(d)?;
    }
    Ok(list)
}

fn m2_fit_to_dict<'py>(py: Python<'py>, res: M2FitResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("m2", res.m2)?;
    out.set_item("df", res.df)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("rmsea2", res.rmsea2)?;
    Ok(out)
}

const MIRT_MAPPING_KEYS: &[&str] = &[
    "n_factors",
    "n_items",
    "n_obs",
    "items",
    "slopes",
    "factor_cov",
    "free_slope_mask",
    "n_free_params",
    "log_likelihood",
    "aic",
    "bic",
    "algorithm",
    "n_quad",
    "converged",
    "iterations",
];

/// Frozen Multidimensional IRT result handle returned by `fit_mirt`.
#[pyclass(frozen, mapping, name = "MirtResult", module = "statoxide.multivar")]
struct PyMirtResult {
    fit: MirtFit,
}

impl PyMirtResult {
    fn slopes_mat(&self) -> Mat<f64> {
        Mat::from_fn(self.fit.n_items, self.fit.n_factors, |j, d| {
            self.fit.items[j].slopes[d]
        })
    }
}

impl PyReadonlyMapping for PyMirtResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MIRT_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let slopes = self.slopes_mat();
        let out = PyDict::new(py);
        out.set_item("n_factors", self.fit.n_factors)?;
        out.set_item("n_items", self.fit.n_items)?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("items", mirt_items_to_pylist(py, &self.fit.items)?)?;
        out.set_item("slopes", mat_to_pyarray2(py, slopes.as_ref())?)?;
        out.set_item(
            "factor_cov",
            mat_to_pyarray2(py, self.fit.factor_cov.as_ref())?,
        )?;
        out.set_item("free_slope_mask", self.fit.free_slope_mask.clone())?;
        out.set_item("n_free_params", self.fit.n_free_params)?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("aic", self.fit.aic)?;
        out.set_item("bic", self.fit.bic)?;
        out.set_item("algorithm", mirt_algorithm_label(self.fit.algorithm))?;
        out.set_item("n_quad", self.fit.n_quad)?;
        out.set_item("converged", self.fit.converged)?;
        out.set_item("iterations", self.fit.iterations)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMirtResult {
    #[getter]
    fn n_factors(&self) -> usize {
        self.fit.n_factors
    }
    #[getter]
    fn n_items(&self) -> usize {
        self.fit.n_items
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn items_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        mirt_items_to_pylist(py, &self.fit.items)
    }
    #[getter]
    fn slopes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.slopes_mat();
        mat_to_pyarray2(py, m.as_ref())
    }
    #[getter]
    fn factor_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.factor_cov.as_ref())
    }
    #[getter]
    fn free_slope_mask(&self) -> Vec<Vec<bool>> {
        self.fit.free_slope_mask.clone()
    }
    #[getter]
    fn n_free_params(&self) -> usize {
        self.fit.n_free_params
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.log_likelihood
    }
    #[getter]
    fn aic(&self) -> f64 {
        self.fit.aic
    }
    #[getter]
    fn bic(&self) -> f64 {
        self.fit.bic
    }
    #[getter]
    fn algorithm(&self) -> &'static str {
        mirt_algorithm_label(self.fit.algorithm)
    }
    #[getter]
    fn n_quad(&self) -> usize {
        self.fit.n_quad
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }

    #[pyo3(signature = (item_idx, theta))]
    fn item_probs<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] item_idx: usize,
        theta: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let th = Array1F64::extract(theta)?;
        let ts = th.as_slice()?;
        let probs = self.fit.item_probs(item_idx, ts).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    #[pyo3(signature = (item_idx, theta))]
    fn item_information<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] item_idx: usize,
        theta: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let th = Array1F64::extract(theta)?;
        let ts = th.as_slice()?;
        let info = self
            .fit
            .item_information(item_idx, ts)
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, info.as_ref())
    }

    #[pyo3(signature = (theta))]
    fn test_information<'py>(
        &self,
        py: Python<'py>,
        theta: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let th = Array1F64::extract(theta)?;
        let ts = th.as_slice()?;
        let info = self.fit.test_information(ts).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, info.as_ref())
    }

    #[pyo3(signature = (responses))]
    fn score_eap<'py>(
        &self,
        py: Python<'py>,
        responses: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rm = Array2F64::extract(responses)?;
        let rref = rm.as_mat_ref()?;
        let res = py
            .detach(|| self.fit.score_eap(rref))
            .map_err(so_err_to_py)?;
        person_score_to_dict(py, &res)
    }

    #[pyo3(signature = (responses))]
    fn score_map<'py>(
        &self,
        py: Python<'py>,
        responses: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rm = Array2F64::extract(responses)?;
        let rref = rm.as_mat_ref()?;
        let res = py
            .detach(|| self.fit.score_map(rref))
            .map_err(so_err_to_py)?;
        person_score_to_dict(py, &res)
    }

    #[pyo3(signature = (responses))]
    fn score_mle<'py>(
        &self,
        py: Python<'py>,
        responses: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rm = Array2F64::extract(responses)?;
        let rref = rm.as_mat_ref()?;
        let res = py
            .detach(|| self.fit.score_mle(rref))
            .map_err(so_err_to_py)?;
        person_score_to_dict(py, &res)
    }

    #[pyo3(signature = (responses))]
    fn item_fit_s_chi2<'py>(
        &self,
        py: Python<'py>,
        responses: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let rm = Array2F64::extract(responses)?;
        let rref = rm.as_mat_ref()?;
        let rows = py
            .detach(|| self.fit.item_fit_s_chi2(rref))
            .map_err(so_err_to_py)?;
        item_fit_s_chi2_to_pylist(py, &rows)
    }

    #[pyo3(signature = (responses))]
    fn m2_fit<'py>(
        &self,
        py: Python<'py>,
        responses: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rm = Array2F64::extract(responses)?;
        let rref = rm.as_mat_ref()?;
        let res = py.detach(|| self.fit.m2_fit(rref)).map_err(so_err_to_py)?;
        m2_fit_to_dict(py, res)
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

    fn __repr__(&self) -> String {
        format!(
            "MirtResult(n_factors={}, n_items={}, n_obs={}, algorithm='{}', log_likelihood={:.4}, converged={})",
            self.fit.n_factors,
            self.fit.n_items,
            self.fit.n_obs,
            mirt_algorithm_label(self.fit.algorithm),
            self.fit.log_likelihood,
            self.fit.converged,
        )
    }
}

/// Fit a Multidimensional Item Response Theory model (Rasch/1PL, 2PL, 3PL, 4PL, GRM, GPCM)
/// via Bock–Aitkin Gauss–Hermite EM or Cai (2010) MHRM.
#[pyfunction]
#[pyo3(signature = (
    responses,
    n_factors = 1,
    item_types = None,
    algorithm = "em",
    n_quad = None,
    factor_mask = None,
    estimate_factor_cov = false,
    rasch_fixed_slope = true,
    guessing_prior = Some((-1.386_294_361_119_890_6, 1.0)),
    max_iter = 300,
    tol = 1e-5,
    mhrm_burnin = 80,
    mhrm_iter = 200,
    mhrm_avg = 80,
    mhrm_step_power = 0.75,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full MirtConfig options for EM and MHRM multidimensional IRT"
)]
fn fit_mirt(
    py: Python<'_>,
    responses: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_factors: usize,
    item_types: Option<&Bound<'_, PyAny>>,
    algorithm: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_quad: Option<usize>,
    factor_mask: Option<&Bound<'_, PyAny>>,
    estimate_factor_cov: bool,
    rasch_fixed_slope: bool,
    guessing_prior: Option<(f64, f64)>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] mhrm_burnin: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] mhrm_iter: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] mhrm_avg: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] mhrm_step_power: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyMirtResult> {
    let rm = Array2F64::extract(responses)?;
    let rref = rm.as_mat_ref()?;
    let mask = match factor_mask {
        Some(obj) if !obj.is_none() => Some(extract_bool_matrix_2d(obj, "factor_mask")?),
        _ => None,
    };
    let cfg = MirtConfig {
        n_factors,
        item_types: parse_mirt_item_types(item_types)?,
        algorithm: parse_mirt_algorithm(algorithm)?,
        n_quad,
        factor_mask: mask,
        estimate_factor_cov,
        rasch_fixed_slope,
        guessing_prior,
        max_iter,
        tol,
        mhrm_burnin,
        mhrm_iter,
        mhrm_avg,
        mhrm_step_power,
        seed,
    };
    let fit = py
        .detach(|| MirtModel::fit(rref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMirtResult { fit })
}

enum DifResultInner {
    MantelHaenszel(Vec<MantelHaenszelDifRow>),
    LikelihoodRatio {
        dif_type: DifType,
        rows: Vec<LrDifRow>,
    },
}

const DIF_MAPPING_KEYS: &[&str] = &[
    "method",
    "dif_type",
    "n_items",
    "item_indices",
    "statistics",
    "df",
    "p_values",
    "p_values_adj",
    "ets_flags",
    "alpha_mh",
    "delta_mh",
    "log_alpha_se",
    "rows",
];

/// Frozen Differential Item Functioning (DIF) result handle returned by
/// `mantel_haenszel_dif` and `lr_dif`.
#[pyclass(frozen, mapping, name = "DifResult", module = "statoxide.multivar")]
struct PyDifResult {
    inner: DifResultInner,
}

impl PyDifResult {
    fn rows_pylist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => {
                for r in rows {
                    let d = PyDict::new(py);
                    d.set_item("item_index", r.item_index)?;
                    d.set_item("alpha_mh", r.alpha_mh)?;
                    d.set_item("delta_mh", r.delta_mh)?;
                    d.set_item("log_alpha_se", r.log_alpha_se)?;
                    d.set_item("chi2", r.chi2)?;
                    d.set_item("p_value", r.p_value)?;
                    d.set_item("ets_flag", ets_dif_flag_label(r.ets_flag))?;
                    list.append(d)?;
                }
            }
            DifResultInner::LikelihoodRatio { rows, .. } => {
                for r in rows {
                    let d = PyDict::new(py);
                    d.set_item("item_index", r.item_index)?;
                    d.set_item("g2", r.g2)?;
                    d.set_item("df", r.df)?;
                    d.set_item("p_value", r.p_value)?;
                    d.set_item("p_value_adj", r.p_value_adj)?;
                    list.append(d)?;
                }
            }
        }
        Ok(list)
    }

    fn method_str(&self) -> &'static str {
        match &self.inner {
            DifResultInner::MantelHaenszel(_) => "mantel_haenszel",
            DifResultInner::LikelihoodRatio { .. } => "likelihood_ratio",
        }
    }

    fn n_items_val(&self) -> usize {
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => rows.len(),
            DifResultInner::LikelihoodRatio { rows, .. } => rows.len(),
        }
    }
}

impl PyReadonlyMapping for PyDifResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DIF_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("method", self.method_str())?;
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => {
                out.set_item("dif_type", py.None())?;
                out.set_item("n_items", rows.len())?;
                out.set_item(
                    "item_indices",
                    vec_usize_to_pyarray1(py, rows.iter().map(|r| r.item_index).collect())?,
                )?;
                out.set_item(
                    "statistics",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.chi2).collect()),
                )?;
                out.set_item("df", vec_usize_to_pyarray1(py, vec![1usize; rows.len()])?)?;
                out.set_item(
                    "p_values",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.p_value).collect()),
                )?;
                out.set_item("p_values_adj", py.None())?;
                let flags: Vec<&'static str> = rows
                    .iter()
                    .map(|r| ets_dif_flag_label(r.ets_flag))
                    .collect();
                out.set_item("ets_flags", flags)?;
                out.set_item(
                    "alpha_mh",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.alpha_mh).collect()),
                )?;
                out.set_item(
                    "delta_mh",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.delta_mh).collect()),
                )?;
                out.set_item(
                    "log_alpha_se",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.log_alpha_se).collect()),
                )?;
            }
            DifResultInner::LikelihoodRatio { dif_type, rows } => {
                out.set_item("dif_type", dif_type_label(*dif_type))?;
                out.set_item("n_items", rows.len())?;
                out.set_item(
                    "item_indices",
                    vec_usize_to_pyarray1(py, rows.iter().map(|r| r.item_index).collect())?,
                )?;
                out.set_item(
                    "statistics",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.g2).collect()),
                )?;
                out.set_item(
                    "df",
                    vec_usize_to_pyarray1(py, rows.iter().map(|r| r.df).collect())?,
                )?;
                out.set_item(
                    "p_values",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.p_value).collect()),
                )?;
                out.set_item(
                    "p_values_adj",
                    vec_f64_to_pyarray1(py, rows.iter().map(|r| r.p_value_adj).collect()),
                )?;
                out.set_item("ets_flags", py.None())?;
                out.set_item("alpha_mh", py.None())?;
                out.set_item("delta_mh", py.None())?;
                out.set_item("log_alpha_se", py.None())?;
            }
        }
        out.set_item("rows", self.rows_pylist(py)?)?;
        Ok(out)
    }
}

#[pymethods]
impl PyDifResult {
    #[getter]
    fn method(&self) -> &'static str {
        self.method_str()
    }
    #[getter]
    fn dif_type(&self) -> Option<&'static str> {
        match &self.inner {
            DifResultInner::MantelHaenszel(_) => None,
            DifResultInner::LikelihoodRatio { dif_type, .. } => Some(dif_type_label(*dif_type)),
        }
    }
    #[getter]
    fn n_items(&self) -> usize {
        self.n_items_val()
    }
    #[getter]
    fn item_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let idx = match &self.inner {
            DifResultInner::MantelHaenszel(rows) => rows.iter().map(|r| r.item_index).collect(),
            DifResultInner::LikelihoodRatio { rows, .. } => {
                rows.iter().map(|r| r.item_index).collect()
            }
        };
        vec_usize_to_pyarray1(py, idx)
    }
    #[getter]
    fn statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let vals = match &self.inner {
            DifResultInner::MantelHaenszel(rows) => rows.iter().map(|r| r.chi2).collect(),
            DifResultInner::LikelihoodRatio { rows, .. } => rows.iter().map(|r| r.g2).collect(),
        };
        vec_f64_to_pyarray1(py, vals)
    }
    #[getter]
    fn df<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let vals = match &self.inner {
            DifResultInner::MantelHaenszel(rows) => vec![1usize; rows.len()],
            DifResultInner::LikelihoodRatio { rows, .. } => rows.iter().map(|r| r.df).collect(),
        };
        vec_usize_to_pyarray1(py, vals)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let vals = match &self.inner {
            DifResultInner::MantelHaenszel(rows) => rows.iter().map(|r| r.p_value).collect(),
            DifResultInner::LikelihoodRatio { rows, .. } => {
                rows.iter().map(|r| r.p_value).collect()
            }
        };
        vec_f64_to_pyarray1(py, vals)
    }
    #[getter]
    fn p_values_adj<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.inner {
            DifResultInner::MantelHaenszel(_) => py.None().into_bound(py),
            DifResultInner::LikelihoodRatio { rows, .. } => {
                vec_f64_to_pyarray1(py, rows.iter().map(|r| r.p_value_adj).collect()).into_any()
            }
        }
    }
    #[getter]
    fn ets_flags(&self) -> Option<Vec<&'static str>> {
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => Some(
                rows.iter()
                    .map(|r| ets_dif_flag_label(r.ets_flag))
                    .collect(),
            ),
            DifResultInner::LikelihoodRatio { .. } => None,
        }
    }
    #[getter]
    fn alpha_mh<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => {
                vec_f64_to_pyarray1(py, rows.iter().map(|r| r.alpha_mh).collect()).into_any()
            }
            DifResultInner::LikelihoodRatio { .. } => py.None().into_bound(py),
        }
    }
    #[getter]
    fn delta_mh<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => {
                vec_f64_to_pyarray1(py, rows.iter().map(|r| r.delta_mh).collect()).into_any()
            }
            DifResultInner::LikelihoodRatio { .. } => py.None().into_bound(py),
        }
    }
    #[getter]
    fn log_alpha_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => {
                vec_f64_to_pyarray1(py, rows.iter().map(|r| r.log_alpha_se).collect()).into_any()
            }
            DifResultInner::LikelihoodRatio { .. } => py.None().into_bound(py),
        }
    }
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.rows_pylist(py)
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

    fn __repr__(&self) -> String {
        match &self.inner {
            DifResultInner::MantelHaenszel(rows) => {
                format!(
                    "DifResult(method='mantel_haenszel', n_items={})",
                    rows.len()
                )
            }
            DifResultInner::LikelihoodRatio { dif_type, rows } => format!(
                "DifResult(method='likelihood_ratio', dif_type='{}', n_items={})",
                dif_type_label(*dif_type),
                rows.len(),
            ),
        }
    }
}

/// Mantel–Haenszel Differential Item Functioning (DIF) test for binary items.
#[pyfunction]
#[pyo3(signature = (responses, focal_mask, yates_correction = true))]
fn mantel_haenszel_dif(
    py: Python<'_>,
    responses: &Bound<'_, PyAny>,
    focal_mask: &Bound<'_, PyAny>,
    yates_correction: bool,
) -> PyResult<PyDifResult> {
    let rm = Array2F64::extract(responses)?;
    let rref = rm.as_mat_ref()?;
    let fmask = extract_bool_vec(focal_mask)?;
    let rows = py
        .detach(|| core_mantel_haenszel_dif(rref, &fmask, yates_correction))
        .map_err(so_err_to_py)?;
    Ok(PyDifResult {
        inner: DifResultInner::MantelHaenszel(rows),
    })
}

/// Thissen et al. (1993) two-group likelihood-ratio Differential Item Functioning (DIF) test.
#[pyfunction]
#[pyo3(signature = (
    responses,
    focal_mask,
    dif_type = "omnibus",
    n_factors = 1,
    item_types = None,
    n_quad = None,
    factor_mask = None,
    rasch_fixed_slope = true,
    guessing_prior = Some((-1.386_294_361_119_890_6, 1.0)),
    max_iter = 300,
    tol = 1e-5,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches MirtConfig and DifType options for two-group likelihood-ratio DIF"
)]
fn lr_dif(
    py: Python<'_>,
    responses: &Bound<'_, PyAny>,
    focal_mask: &Bound<'_, PyAny>,
    dif_type: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_factors: usize,
    item_types: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_quad: Option<usize>,
    factor_mask: Option<&Bound<'_, PyAny>>,
    rasch_fixed_slope: bool,
    guessing_prior: Option<(f64, f64)>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PyDifResult> {
    let rm = Array2F64::extract(responses)?;
    let rref = rm.as_mat_ref()?;
    let fmask = extract_bool_vec(focal_mask)?;
    let dt = parse_dif_type(dif_type)?;
    let mask = match factor_mask {
        Some(obj) if !obj.is_none() => Some(extract_bool_matrix_2d(obj, "factor_mask")?),
        _ => None,
    };
    let cfg = MirtConfig {
        n_factors,
        item_types: parse_mirt_item_types(item_types)?,
        algorithm: MirtAlgorithm::Em,
        n_quad,
        factor_mask: mask,
        estimate_factor_cov: false,
        rasch_fixed_slope,
        guessing_prior,
        max_iter,
        tol,
        ..MirtConfig::default()
    };
    let rows = py
        .detach(|| core_lr_dif(rref, &fmask, &cfg, dt))
        .map_err(so_err_to_py)?;
    Ok(PyDifResult {
        inner: DifResultInner::LikelihoodRatio { dif_type: dt, rows },
    })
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
    sub.add_class::<PyPolychoricResult>()?;
    sub.add_class::<PyPolyserialResult>()?;
    sub.add_class::<PyPolychoricMatrixResult>()?;
    sub.add_class::<PyWlsmvSemResult>()?;
    sub.add_class::<PyFimlSemResult>()?;
    sub.add_class::<PyMirtResult>()?;
    sub.add_class::<PyDifResult>()?;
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
    // Wave C4 (Slice 3C): Polychoric, SEM WLSMV/FIML, MIRT & DIF
    sub.add_function(wrap_pyfunction!(bivariate_normal_cdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(polychoric_corr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tetrachoric_corr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(polyserial_corr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(polychoric_matrix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sem_wlsmv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sem_fiml, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mirt, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mantel_haenszel_dif, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lr_dif, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.multivar", &sub)?;
    Ok(())
}
