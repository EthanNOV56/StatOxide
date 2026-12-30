//! Python bindings (`statoxide.survey`) for `so-survey`.
//!
//! Exposes complex survey sampling designs (`SurveyDesign`, `ReplicateDesign`),
//! multi-stage Taylor linearization (`svyrecvar`), Deville-Sarndal calibration
//! (`post_stratify`, `rake`, `calibrate_greg` + replicate variants), survey estimators
//! (`svy_mean`, `svy_total`, `svy_ratio`, `svy_quantile`, `svy_glm`, `svy_glm_formula`,
//! Rao-Scott tests), complex-survey survival (`svy_km`, `svy_coxph`), and Fay-Herriot
//! Small Area Estimation (`sae_fay_herriot`).
//!
//! All 11 handle classes are frozen rich handles implementing Python read-only
//! `collections.abc.Mapping` semantics (`PyReadonlyMapping`) alongside `.to_dict()`,
//! with native compute executed with the GIL released (`py.detach`).

use std::sync::Mutex;

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList, PyString};
use so_core::{ConfigBuilder, FitDiagnostics, MissingPolicy, SoError, SummaryTable, TabularFit};
use so_optim::IrlsConfig;
use so_survey::{
    CalibrationFun, FayHerriotResult, FpcSpec, LonelyPsuPolicy, QuantileCiMethod, QuantileRule,
    RakeMargin, RaoScottTestMethod, RaoScottTestResult, ReplicateDesign, ReplicateEstimate,
    ReplicateMethod, SaeMethod, SurveyCoxConfig, SurveyCoxPhFit, SurveyCoxTieMethod, SurveyDesign,
    SurveyDesignBuilder, SurveyEstimateResult, SurveyGlmConfig, SurveyGlmFit, SurveyKmResult,
    SurveyLinearizedInference, SurveyQuantileResult, calibrate_greg as core_calibrate_greg,
    calibrate_greg_replicates as core_calibrate_greg_replicates,
    post_stratify as core_post_stratify, post_stratify_replicates as core_post_stratify_replicates,
    rake as core_rake, rake_replicates as core_rake_replicates,
    sae_fay_herriot as core_sae_fay_herriot, svy_coxph as core_svy_coxph, svy_glm as core_svy_glm,
    svy_glm_formula as core_svy_glm_formula, svy_km as core_svy_km, svy_mean as core_svy_mean,
    svy_quantile as core_svy_quantile, svy_ratio as core_svy_ratio, svy_total as core_svy_total,
};

use crate::arrow_bridge::extract_table;
use crate::infer::{PyEstimate, PyEstimateVec, PySample};
use crate::numpy_bridge::{
    Array1F64, extract_bool_vec, extract_cluster_ways, mat_to_pyarray2, vec_bool_to_pyarray1,
    vec_f64_to_pyarray1, vec_usize_to_pyarray1,
};
use crate::reg::{parse_glm_family, resolve_glm_link};
use crate::result_common::{
    PyReadonlyMapping, PyRichFit, PySummaryTable, extract_array1_f64_no_bool,
    extract_design_2d_no_bool, extract_f64_no_bool_py, extract_f64_vec_no_bool,
    extract_opt_f64_no_bool_py, extract_opt_usize_no_bool_py, extract_strict_bool_py,
    extract_u64_no_bool_py, extract_usize_no_bool_py, extract_usize_vec_no_bool, mapping_contains,
    mapping_get, mapping_getitem, mapping_items, mapping_iter, mapping_keys, mapping_len,
    mapping_values, parse_missing_policy,
};
use crate::{conf_ints_to_pylist, so_err_to_py};

// ============================================================================
// Enum & argument parsing helpers
// ============================================================================

fn parse_lonely_psu(name: &str) -> PyResult<LonelyPsuPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "fail" => Ok(LonelyPsuPolicy::Fail),
        "certainty" | "remove" => Ok(LonelyPsuPolicy::Certainty),
        "adjust" => Ok(LonelyPsuPolicy::Adjust),
        "average" => Ok(LonelyPsuPolicy::Average),
        other => Err(PyValueError::new_err(format!(
            "invalid lonely_psu policy `{other}` (expected 'fail', 'certainty', 'adjust', or 'average')"
        ))),
    }
}

fn lonely_psu_str(policy: LonelyPsuPolicy) -> &'static str {
    match policy {
        LonelyPsuPolicy::Fail => "fail",
        LonelyPsuPolicy::Certainty => "certainty",
        LonelyPsuPolicy::Adjust => "adjust",
        LonelyPsuPolicy::Average => "average",
    }
}

fn parse_fpc_spec_single(obj: &Bound<'_, PyAny>, default_kind: &str) -> PyResult<FpcSpec> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind_obj = dict
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("fpc dict requires 'kind' key"))?;
        let kind = kind_obj.extract::<String>()?;
        let vals_obj = dict
            .get_item("values")?
            .ok_or_else(|| PyValueError::new_err("fpc dict requires 'values' key"))?;
        let vals = extract_f64_vec_no_bool(&vals_obj, "fpc.values")?;
        return build_fpc_spec(&kind, vals);
    }
    let vals = extract_f64_vec_no_bool(obj, "fpc")?;
    build_fpc_spec(default_kind, vals)
}

fn build_fpc_spec(kind: &str, vals: Vec<f64>) -> PyResult<FpcSpec> {
    match kind.to_ascii_lowercase().as_str() {
        "population_size" | "population-size" | "pop_size" | "population" | "n" => {
            Ok(FpcSpec::PopulationSize(vals))
        }
        "sampling_fraction" | "sampling-fraction" | "fraction" | "frac" | "f" => {
            Ok(FpcSpec::SamplingFraction(vals))
        }
        other => Err(PyValueError::new_err(format!(
            "invalid fpc_kind `{other}` (expected 'population_size' or 'sampling_fraction')"
        ))),
    }
}

fn extract_fpc_specs(obj: &Bound<'_, PyAny>, default_kind: &str) -> PyResult<Vec<FpcSpec>> {
    if obj.is_instance_of::<PyDict>() {
        return Ok(vec![parse_fpc_spec_single(obj, default_kind)?]);
    }
    // Check if `obj` is a 1D numeric array / flat numeric sequence first.
    if extract_f64_vec_no_bool(obj, "fpc").is_ok() {
        return Ok(vec![parse_fpc_spec_single(obj, default_kind)?]);
    }
    // Otherwise expect a non-empty sequence of per-stage FPC specs (1D arrays or dicts).
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`fpc` must be a 1D numeric array, a dict {'kind', 'values'}, or a sequence of per-stage FPC specs",
        )
    })?;
    let mut specs = Vec::new();
    for item in iter {
        let elem = item?;
        specs.push(parse_fpc_spec_single(&elem, default_kind)?);
    }
    if specs.is_empty() {
        return Err(PyValueError::new_err("`fpc` stage list must not be empty"));
    }
    Ok(specs)
}

fn extract_stage_strata(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Option<Vec<usize>>>> {
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("`stage_strata` must be a sequence of optional 1D integer arrays")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if elem.is_none() {
            out.push(None);
        } else {
            out.push(Some(extract_usize_vec_no_bool(&elem, "stage_strata")?));
        }
    }
    Ok(out)
}

fn parse_replicate_method(
    name: &str,
    rho: f64,
    n_replicates: usize,
    seed: u64,
) -> PyResult<ReplicateMethod> {
    match name.to_ascii_lowercase().as_str() {
        "brr" => Ok(ReplicateMethod::Brr),
        "fay" => Ok(ReplicateMethod::Fay { rho }),
        "jk1" => Ok(ReplicateMethod::Jk1),
        "jkn" => Ok(ReplicateMethod::Jkn),
        "rao_wu_bootstrap" | "rao-wu-bootstrap" | "rao_wu" | "bootstrap" | "subbootstrap" => {
            Ok(ReplicateMethod::RaoWuBootstrap { n_replicates, seed })
        }
        "custom" => Ok(ReplicateMethod::Custom),
        other => Err(PyValueError::new_err(format!(
            "invalid replicate method `{other}` (expected 'brr', 'fay', 'jk1', 'jkn', 'rao_wu_bootstrap', or 'custom')"
        ))),
    }
}

fn replicate_method_str(method: ReplicateMethod) -> &'static str {
    match method {
        ReplicateMethod::Brr => "brr",
        ReplicateMethod::Fay { .. } => "fay",
        ReplicateMethod::Jk1 => "jk1",
        ReplicateMethod::Jkn => "jkn",
        ReplicateMethod::RaoWuBootstrap { .. } => "rao_wu_bootstrap",
        ReplicateMethod::Custom => "custom",
    }
}

fn parse_calibration_fun(
    name: &str,
    lower: Option<f64>,
    upper: Option<f64>,
) -> PyResult<CalibrationFun> {
    match name.to_ascii_lowercase().as_str() {
        "linear" | "greg" => {
            if lower.is_some() || upper.is_some() {
                return Err(PyValueError::new_err(
                    "`lower` and `upper` bounds are only valid when cal_fun='logit'",
                ));
            }
            Ok(CalibrationFun::Linear)
        }
        "raking" | "rake" => {
            if lower.is_some() || upper.is_some() {
                return Err(PyValueError::new_err(
                    "`lower` and `upper` bounds are only valid when cal_fun='logit'",
                ));
            }
            Ok(CalibrationFun::Raking)
        }
        "logit" => {
            let lo = lower.ok_or_else(|| {
                PyValueError::new_err("cal_fun='logit' requires `lower` bound (0 <= lower < 1)")
            })?;
            let hi = upper.ok_or_else(|| {
                PyValueError::new_err("cal_fun='logit' requires `upper` bound (upper > 1)")
            })?;
            Ok(CalibrationFun::Logit {
                lower: lo,
                upper: hi,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid cal_fun `{other}` (expected 'linear', 'raking', or 'logit')"
        ))),
    }
}

fn extract_rake_margins(obj: &Bound<'_, PyAny>) -> PyResult<Vec<RakeMargin>> {
    if obj.is_instance_of::<PyDict>() || obj.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "`margins` must be a sequence of (strata, pop_totals) pairs or {'strata', 'pop_totals'} dicts",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`margins` must be a sequence of (strata, pop_totals) pairs or {'strata', 'pop_totals'} dicts",
        )
    })?;
    let mut margins = Vec::new();
    for item in iter {
        let elem = item?;
        if let Ok(dict) = elem.cast::<PyDict>() {
            let strata_obj = dict
                .get_item("strata")?
                .ok_or_else(|| PyValueError::new_err("rake margin dict requires 'strata' key"))?;
            let pop_obj = dict.get_item("pop_totals")?.ok_or_else(|| {
                PyValueError::new_err("rake margin dict requires 'pop_totals' key")
            })?;
            let strata = extract_usize_vec_no_bool(&strata_obj, "margin.strata")?;
            let pop_totals = extract_f64_vec_no_bool(&pop_obj, "margin.pop_totals")?;
            margins.push(RakeMargin::new(strata, pop_totals));
        } else {
            let parts: Vec<Bound<'_, PyAny>> = elem
                .try_iter()
                .map_err(|_| {
                    PyTypeError::new_err(
                        "each rake margin must be a (strata, pop_totals) 2-tuple or dict",
                    )
                })?
                .collect::<PyResult<Vec<_>>>()?;
            if parts.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "each rake margin tuple must have length 2 (strata, pop_totals), got {}",
                    parts.len()
                )));
            }
            let strata = extract_usize_vec_no_bool(&parts[0], "margin.strata")?;
            let pop_totals = extract_f64_vec_no_bool(&parts[1], "margin.pop_totals")?;
            margins.push(RakeMargin::new(strata, pop_totals));
        }
    }
    Ok(margins)
}

fn parse_quantile_rule(name: &str) -> PyResult<QuantileRule> {
    match name.to_ascii_lowercase().as_str() {
        "math" => Ok(QuantileRule::Math),
        "hf7" => Ok(QuantileRule::Hf7),
        other => Err(PyValueError::new_err(format!(
            "invalid quantile rule `{other}` (expected 'math' or 'hf7')"
        ))),
    }
}

fn quantile_rule_str(rule: QuantileRule) -> &'static str {
    match rule {
        QuantileRule::Math => "math",
        QuantileRule::Hf7 => "hf7",
    }
}

fn parse_quantile_ci_method(name: &str) -> PyResult<QuantileCiMethod> {
    match name.to_ascii_lowercase().as_str() {
        "woodruff" | "mean" => Ok(QuantileCiMethod::Woodruff),
        "beta_wald" | "beta-wald" | "beta" => Ok(QuantileCiMethod::BetaWald),
        other => Err(PyValueError::new_err(format!(
            "invalid ci_method `{other}` (expected 'woodruff' or 'beta_wald')"
        ))),
    }
}

fn quantile_ci_method_str(method: QuantileCiMethod) -> &'static str {
    match method {
        QuantileCiMethod::Woodruff => "woodruff",
        QuantileCiMethod::BetaWald => "beta_wald",
    }
}

fn parse_rao_scott_method(name: &str) -> PyResult<RaoScottTestMethod> {
    match name.to_ascii_lowercase().as_str() {
        "working_wald" | "working-wald" | "wald" => Ok(RaoScottTestMethod::WorkingWald),
        "working_lrt" | "working-lrt" | "lrt" => Ok(RaoScottTestMethod::WorkingLrt),
        other => Err(PyValueError::new_err(format!(
            "invalid Rao-Scott test method `{other}` (expected 'working_wald' or 'working_lrt')"
        ))),
    }
}

fn rao_scott_method_str(method: RaoScottTestMethod) -> &'static str {
    match method {
        RaoScottTestMethod::WorkingWald => "working_wald",
        RaoScottTestMethod::WorkingLrt => "working_lrt",
    }
}

fn parse_cox_tie_method(name: &str) -> PyResult<SurveyCoxTieMethod> {
    match name.to_ascii_lowercase().as_str() {
        "efron" => Ok(SurveyCoxTieMethod::Efron),
        "breslow" => Ok(SurveyCoxTieMethod::Breslow),
        other => Err(PyValueError::new_err(format!(
            "invalid tie_method `{other}` (expected 'efron' or 'breslow')"
        ))),
    }
}

fn cox_tie_method_str(method: SurveyCoxTieMethod) -> &'static str {
    match method {
        SurveyCoxTieMethod::Efron => "efron",
        SurveyCoxTieMethod::Breslow => "breslow",
    }
}

fn parse_sae_method(name: &str) -> PyResult<SaeMethod> {
    match name.to_ascii_lowercase().as_str() {
        "reml" => Ok(SaeMethod::Reml),
        "ml" => Ok(SaeMethod::Ml),
        "fay_herriot" | "fay-herriot" | "fh" => Ok(SaeMethod::FayHerriot),
        "prasad_rao" | "prasad-rao" | "pr" => Ok(SaeMethod::PrasadRao),
        other => Err(PyValueError::new_err(format!(
            "invalid SAE method `{other}` (expected 'reml', 'ml', 'fay_herriot', or 'prasad_rao')"
        ))),
    }
}

fn sae_method_str(method: SaeMethod) -> &'static str {
    match method {
        SaeMethod::Reml => "reml",
        SaeMethod::Ml => "ml",
        SaeMethod::FayHerriot => "fay_herriot",
        SaeMethod::PrasadRao => "prasad_rao",
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared SurveyGlmConfig builder parsing full GLM family, link, offset, and IRLS options"
)]
fn build_survey_glm_config(
    family: &str,
    link: Option<&str>,
    link_power: Option<f64>,
    nb_alpha: f64,
    tweedie_power: f64,
    offset: Option<Vec<f64>>,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<SurveyGlmConfig> {
    let fam = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let lnk = resolve_glm_link(link, link_power)?;
    let mut cfg = SurveyGlmConfig::new(fam)
        .with_irls(IrlsConfig {
            max_iter,
            tol,
            ..IrlsConfig::default()
        })
        .with_alpha(alpha);
    if let Some(l) = lnk {
        cfg = cfg.with_link(l);
    }
    if let Some(off) = offset {
        cfg = cfg.with_offset(off);
    }
    if let Some(names) = col_names {
        cfg = cfg.with_col_names(names);
    }
    Ok(cfg)
}

// ============================================================================
// 1. SurveyDesign
// ============================================================================

const SURVEY_DESIGN_KEYS: &[&str] = &[
    "n_obs",
    "n_active",
    "n_stages",
    "n_strata",
    "n_psu",
    "weights",
    "domain_mask",
    "lonely_psu",
    "is_nested",
    "is_calibrated",
    "degf",
    "kish_n_eff",
];

/// Frozen multi-stage stratified cluster survey sampling design (`so_survey::SurveyDesign`).
#[pyclass(frozen, mapping, name = "SurveyDesign", module = "statoxide.survey")]
pub(crate) struct PySurveyDesign {
    inner: SurveyDesign,
}

impl PyReadonlyMapping for PySurveyDesign {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURVEY_DESIGN_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_obs", self.inner.n_obs())?;
        out.set_item("n_active", self.inner.n_active())?;
        out.set_item("n_stages", self.inner.n_stages())?;
        out.set_item("n_strata", self.inner.n_strata())?;
        out.set_item("n_psu", self.inner.n_psu())?;
        out.set_item(
            "weights",
            vec_f64_to_pyarray1(py, self.inner.weights().to_vec()),
        )?;
        out.set_item(
            "domain_mask",
            vec_bool_to_pyarray1(py, self.inner.domain_mask().to_vec()),
        )?;
        out.set_item("lonely_psu", lonely_psu_str(self.inner.lonely_psu()))?;
        out.set_item("is_nested", self.inner.is_nested())?;
        out.set_item("is_calibrated", self.inner.is_calibrated())?;
        out.set_item("degf", self.inner.degf())?;
        out.set_item("kish_n_eff", self.inner.kish_n_eff())?;
        Ok(out)
    }
}

#[pymethods]
impl PySurveyDesign {
    #[new]
    #[pyo3(signature = (
        n_obs,
        *,
        ids = None,
        psu = None,
        strata = None,
        stage_strata = None,
        weights = None,
        probs = None,
        fpc = None,
        fpc_kind = "population_size",
        nest = false,
        lonely_psu = "fail",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors R survey::svydesign and SurveyDesignBuilder configuration options"
    )]
    fn new(
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_obs: usize,
        ids: Option<&Bound<'_, PyAny>>,
        psu: Option<&Bound<'_, PyAny>>,
        strata: Option<&Bound<'_, PyAny>>,
        stage_strata: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        probs: Option<&Bound<'_, PyAny>>,
        fpc: Option<&Bound<'_, PyAny>>,
        fpc_kind: &str,
        #[pyo3(from_py_with = extract_strict_bool_py)] nest: bool,
        lonely_psu: &str,
    ) -> PyResult<Self> {
        let mut builder = SurveyDesignBuilder::new(n_obs)
            .with_nest(nest)
            .with_lonely_psu(parse_lonely_psu(lonely_psu)?);

        match (ids, psu) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "specify either `ids` or `psu`, not both",
                ));
            }
            (Some(ids_obj), None) => {
                let ways = extract_cluster_ways(ids_obj)?;
                builder = builder.with_ids(ways);
            }
            (None, Some(psu_obj)) => {
                let p = extract_usize_vec_no_bool(psu_obj, "psu")?;
                builder = builder.with_psu(p);
            }
            (None, None) => {}
        }

        match (strata, stage_strata) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "specify either `strata` or `stage_strata`, not both",
                ));
            }
            (Some(st_obj), None) => {
                let st = extract_usize_vec_no_bool(st_obj, "strata")?;
                builder = builder.with_strata(st);
            }
            (None, Some(ss_obj)) => {
                let ss = extract_stage_strata(ss_obj)?;
                builder = builder.with_stage_strata(ss);
            }
            (None, None) => {}
        }

        if let Some(w_obj) = weights {
            builder = builder.with_weights(extract_f64_vec_no_bool(w_obj, "weights")?);
        }
        if let Some(p_obj) = probs {
            builder = builder.with_probs(extract_f64_vec_no_bool(p_obj, "probs")?);
        }
        if let Some(fpc_obj) = fpc {
            let mut specs = extract_fpc_specs(fpc_obj, fpc_kind)?;
            if specs.len() == 1
                && let Some(single) = specs.pop()
            {
                builder = builder.with_stage1_fpc(single);
            } else {
                builder = builder.with_fpc(specs);
            }
        }

        let design = builder.build().map_err(so_err_to_py)?;
        Ok(Self { inner: design })
    }

    /// Construct a simple random sampling (single-stratum, element-level) design.
    #[staticmethod]
    #[pyo3(signature = (n_obs, *, weights = None))]
    fn srs(
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_obs: usize,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let w = match weights {
            Some(obj) => Some(extract_f64_vec_no_bool(obj, "weights")?),
            None => None,
        };
        let design = SurveyDesign::srs(n_obs, w).map_err(so_err_to_py)?;
        Ok(Self { inner: design })
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }

    #[getter]
    fn n_active(&self) -> usize {
        self.inner.n_active()
    }

    #[getter]
    fn n_stages(&self) -> usize {
        self.inner.n_stages()
    }

    #[getter]
    fn n_strata(&self) -> usize {
        self.inner.n_strata()
    }

    #[getter]
    fn n_psu(&self) -> usize {
        self.inner.n_psu()
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.weights().to_vec())
    }

    #[getter]
    fn domain_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        vec_bool_to_pyarray1(py, self.inner.domain_mask().to_vec())
    }

    #[getter]
    fn lonely_psu(&self) -> &'static str {
        lonely_psu_str(self.inner.lonely_psu())
    }

    #[getter]
    fn is_nested(&self) -> bool {
        self.inner.is_nested()
    }

    #[getter]
    fn is_calibrated(&self) -> bool {
        self.inner.is_calibrated()
    }

    #[getter]
    fn degf(&self) -> usize {
        self.inner.degf()
    }

    #[getter]
    fn kish_n_eff(&self) -> f64 {
        self.inner.kish_n_eff()
    }

    /// Create a weight-preserving domain subpopulation design (matching R `survey::subset`).
    fn subset_domain(&self, mask: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mask_vec = extract_bool_vec(mask)?;
        let out = self.inner.subset_domain(&mask_vec).map_err(so_err_to_py)?;
        Ok(Self { inner: out })
    }

    /// Return a cloned design with an updated lonely-PSU variance policy.
    fn with_lonely_psu(&self, policy: &str) -> PyResult<Self> {
        let parsed = parse_lonely_psu(policy)?;
        Ok(Self {
            inner: self.inner.with_lonely_psu(parsed),
        })
    }

    /// Compute the exact multi-stage Taylor covariance matrix (`svyrecvar`) for root-aligned scores.
    fn taylor_vcov<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let scores_mat = extract_design_2d_no_bool(scores, "scores")?;
        let scores_ref = scores_mat.as_mat_ref()?;
        let design = &self.inner;
        let vcov = py
            .detach(|| design.taylor_vcov(scores_ref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, vcov.as_ref())
    }

    /// Compute full complex-survey Taylor inference for arbitrary point estimates and scores.
    #[pyo3(signature = (estimates, scores, *, names = None, alpha = 0.05))]
    fn infer_linearized(
        &self,
        py: Python<'_>,
        estimates: &Bound<'_, PyAny>,
        scores: &Bound<'_, PyAny>,
        names: Option<Vec<String>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PySurveyLinearizedInference> {
        let est_arr = extract_array1_f64_no_bool(estimates, "estimates")?;
        let est_slice = est_arr.as_slice()?;
        let scores_mat = extract_design_2d_no_bool(scores, "scores")?;
        let scores_ref = scores_mat.as_mat_ref()?;
        let design = &self.inner;
        let res = py
            .detach(|| design.infer_linearized(est_slice, scores_ref, names, alpha))
            .map_err(so_err_to_py)?;
        Ok(PySurveyLinearizedInference { inner: res })
    }

    /// Convert this Taylor survey design into a `ReplicateDesign` (`brr`, `fay`, `jk1`, `jkn`, `rao_wu_bootstrap`).
    #[pyo3(signature = (method = "jkn", *, rho = 0.5, n_replicates = 100, seed = 0))]
    fn to_replicate(
        &self,
        py: Python<'_>,
        method: &str,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] rho: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_replicates: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<PyReplicateDesign> {
        let parsed = parse_replicate_method(method, rho, n_replicates, seed)?;
        let design = &self.inner;
        let rep = py
            .detach(|| ReplicateDesign::from_design(design, parsed))
            .map_err(so_err_to_py)?;
        Ok(PyReplicateDesign { inner: rep })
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
            "SurveyDesign(n_obs={}, n_active={}, n_stages={}, n_strata={}, n_psu={}, degf={})",
            self.inner.n_obs(),
            self.inner.n_active(),
            self.inner.n_stages(),
            self.inner.n_strata(),
            self.inner.n_psu(),
            self.inner.degf()
        )
    }
}

// ============================================================================
// 2. SurveyLinearizedInference
// ============================================================================

const SURVEY_LIN_INFER_KEYS: &[&str] = &[
    "names",
    "estimates",
    "vcov",
    "std_errors",
    "t_values",
    "p_values",
    "conf_int",
    "df",
    "alpha",
    "scores",
];

/// Frozen result of complex-survey linearized Taylor inference (`so_survey::SurveyLinearizedInference`).
#[pyclass(
    frozen,
    mapping,
    name = "SurveyLinearizedInference",
    module = "statoxide.survey"
)]
pub(crate) struct PySurveyLinearizedInference {
    inner: SurveyLinearizedInference,
}

impl PyReadonlyMapping for PySurveyLinearizedInference {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURVEY_LIN_INFER_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "estimates",
            vec_f64_to_pyarray1(py, self.inner.estimates.clone()),
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "t_values",
            vec_f64_to_pyarray1(py, self.inner.t_values.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("scores", mat_to_pyarray2(py, self.inner.scores.as_ref())?)?;
        Ok(out)
    }
}

#[pymethods]
impl PySurveyLinearizedInference {
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.estimates.clone())
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_values.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.scores.as_ref())
    }

    /// Evaluate a linear contrast `c^T theta` inheriting full multi-stage Taylor variance.
    #[pyo3(signature = (design, contrast, *, label = None, alpha = 0.05))]
    fn linear_contrast(
        &self,
        py: Python<'_>,
        design: &PySurveyDesign,
        contrast: &Bound<'_, PyAny>,
        label: Option<String>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<Self> {
        let c_arr = extract_array1_f64_no_bool(contrast, "contrast")?;
        let c_slice = c_arr.as_slice()?;
        let inner = &self.inner;
        let d = &design.inner;
        let res = py
            .detach(|| inner.linear_contrast(d, c_slice, label, alpha))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: res })
    }

    /// Export coordinate `index` as an AutoInfer 2.0 `Estimate` aligned to `sample`.
    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self.inner.to_estimate(root, index).map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    /// Export all coordinates as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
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
            "SurveyLinearizedInference(k={}, df={})",
            self.inner.estimates.len(),
            self.inner.df
        )
    }
}

// ============================================================================
// 3. ReplicateDesign & 4. ReplicateEstimate
// ============================================================================

const REPLICATE_DESIGN_KEYS: &[&str] = &[
    "n_obs",
    "n_replicates",
    "weights",
    "rep_weights",
    "domain_mask",
    "scale",
    "rscales",
    "mse",
    "df",
    "method",
];

/// Frozen replicate-weight survey design (`so_survey::ReplicateDesign`).
#[pyclass(frozen, mapping, name = "ReplicateDesign", module = "statoxide.survey")]
pub(crate) struct PyReplicateDesign {
    inner: ReplicateDesign,
}

impl PyReadonlyMapping for PyReplicateDesign {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(REPLICATE_DESIGN_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_obs", self.inner.n_obs())?;
        out.set_item("n_replicates", self.inner.n_replicates())?;
        out.set_item(
            "weights",
            vec_f64_to_pyarray1(py, self.inner.weights().to_vec()),
        )?;
        out.set_item(
            "rep_weights",
            mat_to_pyarray2(py, self.inner.rep_weights())?,
        )?;
        out.set_item(
            "domain_mask",
            vec_bool_to_pyarray1(py, self.inner.domain_mask().to_vec()),
        )?;
        out.set_item("scale", self.inner.scale())?;
        out.set_item(
            "rscales",
            vec_f64_to_pyarray1(py, self.inner.rscales().to_vec()),
        )?;
        out.set_item("mse", self.inner.mse())?;
        out.set_item("df", self.inner.df())?;
        out.set_item("method", replicate_method_str(self.inner.method()))?;
        Ok(out)
    }
}

#[pymethods]
impl PyReplicateDesign {
    /// Construct a `ReplicateDesign` from a `SurveyDesign` (`brr`, `fay`, `jk1`, `jkn`, `rao_wu_bootstrap`).
    #[staticmethod]
    #[pyo3(signature = (design, method = "jkn", *, rho = 0.5, n_replicates = 100, seed = 0))]
    fn from_design(
        py: Python<'_>,
        design: &PySurveyDesign,
        method: &str,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] rho: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_replicates: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<Self> {
        let parsed = parse_replicate_method(method, rho, n_replicates, seed)?;
        let d = &design.inner;
        let rep = py
            .detach(|| ReplicateDesign::from_design(d, parsed))
            .map_err(so_err_to_py)?;
        Ok(Self { inner: rep })
    }

    /// Construct a custom `ReplicateDesign` from caller-supplied full and replicate weights.
    #[staticmethod]
    #[pyo3(signature = (weights, rep_weights, *, scale = 1.0, rscales = None, mse = true, df = None))]
    fn from_weights(
        weights: &Bound<'_, PyAny>,
        rep_weights: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] scale: f64,
        rscales: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = extract_strict_bool_py)] mse: bool,
        #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] df: Option<usize>,
    ) -> PyResult<Self> {
        let w = extract_f64_vec_no_bool(weights, "weights")?;
        let rw_holder = extract_design_2d_no_bool(rep_weights, "rep_weights")?;
        let rw_mat = rw_holder.as_mat_ref()?.to_owned_mat();
        let r_count = rw_mat.ncols();
        let rs = match rscales {
            Some(obj) => extract_f64_vec_no_bool(obj, "rscales")?,
            None => vec![1.0_f64; r_count],
        };
        let rep =
            ReplicateDesign::from_weights(w, rw_mat, scale, rs, mse, df).map_err(so_err_to_py)?;
        Ok(Self { inner: rep })
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }

    #[getter]
    fn n_replicates(&self) -> usize {
        self.inner.n_replicates()
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.weights().to_vec())
    }

    #[getter]
    fn rep_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.rep_weights())
    }

    #[getter]
    fn domain_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        vec_bool_to_pyarray1(py, self.inner.domain_mask().to_vec())
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale()
    }

    #[getter]
    fn rscales<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rscales().to_vec())
    }

    #[getter]
    fn mse(&self) -> bool {
        self.inner.mse()
    }

    #[getter]
    fn df(&self) -> Option<usize> {
        self.inner.df()
    }

    #[getter]
    fn method(&self) -> &'static str {
        replicate_method_str(self.inner.method())
    }

    /// Return a cloned replicate design with updated `mse` centering flag.
    fn with_mse(&self, #[pyo3(from_py_with = extract_strict_bool_py)] mse: bool) -> Self {
        Self {
            inner: self.inner.clone().with_mse(mse),
        }
    }

    /// Return a cloned replicate design with updated design degrees of freedom.
    fn with_df(
        &self,
        #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] df: Option<usize>,
    ) -> Self {
        Self {
            inner: self.inner.clone().with_df(df),
        }
    }

    /// Create a weight-preserving domain subpopulation replicate design.
    fn subset_domain(&self, mask: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mask_vec = extract_bool_vec(mask)?;
        let out = self.inner.subset_domain(&mask_vec).map_err(so_err_to_py)?;
        Ok(Self { inner: out })
    }

    /// Evaluate a Python estimator callable `f(weights) -> float | 1D array` across all replicates.
    #[pyo3(signature = (estimator, *, names = None, alpha = 0.05))]
    fn with_replicates(
        &self,
        py: Python<'_>,
        estimator: &Bound<'_, PyAny>,
        names: Option<Vec<String>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PyReplicateEstimate> {
        if !estimator.is_callable() {
            return Err(PyTypeError::new_err("`estimator` must be callable"));
        }
        let cb: Py<PyAny> = estimator.clone().unbind();
        let py_err_slot: Mutex<Option<PyErr>> = Mutex::new(None);
        let inner = &self.inner;

        let res = py.detach(|| {
            inner.with_replicates(
                |w: &[f64]| {
                    Python::attach(|py_inner| {
                        let w_arr = PyArray1::from_slice(py_inner, w);
                        let call_res = cb.bind(py_inner).call1((w_arr,)).and_then(|val| {
                            if let Ok(scalar) = extract_f64_no_bool_py(&val) {
                                Ok(vec![scalar])
                            } else {
                                let arr = Array1F64::extract(&val)?;
                                Ok(arr.as_slice()?.to_vec())
                            }
                        });
                        match call_res {
                            Ok(vec_out) => Ok(vec_out),
                            Err(err) => {
                                let msg = err.to_string();
                                if let Ok(mut guard) = py_err_slot.lock()
                                    && guard.is_none()
                                {
                                    *guard = Some(err);
                                }
                                Err(SoError::InvalidInput(format!(
                                    "Python replicate estimator failed: {msg}"
                                )))
                            }
                        }
                    })
                },
                names,
                alpha,
            )
        });

        match res {
            Ok(est) => Ok(PyReplicateEstimate { inner: est }),
            Err(so_err) => {
                if let Ok(mut guard) = py_err_slot.lock()
                    && let Some(py_err) = guard.take()
                {
                    return Err(py_err);
                }
                Err(so_err_to_py(so_err))
            }
        }
    }

    /// Estimate survey means with replicate-weight covariance.
    #[pyo3(signature = (y, *, names = None, alpha = 0.05))]
    fn svy_mean(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        names: Option<Vec<String>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PyReplicateEstimate> {
        let y_mat = extract_design_2d_no_bool(y, "y")?;
        let y_ref = y_mat.as_mat_ref()?;
        let inner = &self.inner;
        let res = py
            .detach(|| inner.svy_mean(y_ref, names, alpha))
            .map_err(so_err_to_py)?;
        Ok(PyReplicateEstimate { inner: res })
    }

    /// Estimate survey totals with replicate-weight covariance.
    #[pyo3(signature = (y, *, names = None, alpha = 0.05))]
    fn svy_total(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        names: Option<Vec<String>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PyReplicateEstimate> {
        let y_mat = extract_design_2d_no_bool(y, "y")?;
        let y_ref = y_mat.as_mat_ref()?;
        let inner = &self.inner;
        let res = py
            .detach(|| inner.svy_total(y_ref, names, alpha))
            .map_err(so_err_to_py)?;
        Ok(PyReplicateEstimate { inner: res })
    }

    /// Estimate survey ratios with replicate-weight covariance.
    #[pyo3(signature = (numerator, denominator, *, names = None, alpha = 0.05))]
    fn svy_ratio(
        &self,
        py: Python<'_>,
        numerator: &Bound<'_, PyAny>,
        denominator: &Bound<'_, PyAny>,
        names: Option<Vec<String>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<PyReplicateEstimate> {
        let num_mat = extract_design_2d_no_bool(numerator, "numerator")?;
        let den_mat = extract_design_2d_no_bool(denominator, "denominator")?;
        let num_ref = num_mat.as_mat_ref()?;
        let den_ref = den_mat.as_mat_ref()?;
        let inner = &self.inner;
        let res = py
            .detach(|| inner.svy_ratio(num_ref, den_ref, names, alpha))
            .map_err(so_err_to_py)?;
        Ok(PyReplicateEstimate { inner: res })
    }

    /// Fit a survey GLM across all replicates in parallel with replicate-weight covariance.
    #[pyo3(signature = (
        x,
        y,
        *,
        family = "gaussian",
        link = None,
        link_power = None,
        nb_alpha = 1.0,
        tweedie_power = 1.5,
        offset = None,
        max_iter = 50,
        tol = 1e-8,
        alpha = 0.05,
        col_names = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors svy_glm GLM family, link, offset, and convergence configuration"
    )]
    fn svy_glm(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        family: &str,
        link: Option<&str>,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] link_power: Option<f64>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] nb_alpha: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] tweedie_power: f64,
        offset: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        col_names: Option<Vec<String>>,
    ) -> PyResult<PyReplicateEstimate> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let y_arr = extract_array1_f64_no_bool(y, "y")?;
        let y_slice = y_arr.as_slice()?;
        let off_vec = match offset {
            Some(obj) => Some(extract_f64_vec_no_bool(obj, "offset")?),
            None => None,
        };
        let cfg = build_survey_glm_config(
            family,
            link,
            link_power,
            nb_alpha,
            tweedie_power,
            off_vec,
            max_iter,
            tol,
            alpha,
            col_names,
        )?;
        let inner = &self.inner;
        let res = py
            .detach(|| inner.svy_glm(x_ref, y_slice, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyReplicateEstimate { inner: res })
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
            "ReplicateDesign(n_obs={}, n_replicates={}, method='{}', mse={})",
            self.inner.n_obs(),
            self.inner.n_replicates(),
            replicate_method_str(self.inner.method()),
            self.inner.mse()
        )
    }
}

const REPLICATE_ESTIMATE_KEYS: &[&str] = &[
    "names",
    "estimates",
    "replicates",
    "vcov",
    "std_errors",
    "t_values",
    "p_values",
    "conf_int",
    "df",
    "mse",
    "scale",
    "rscales",
    "alpha",
];

/// Frozen result of replicate-weight variance estimation (`so_survey::ReplicateEstimate`).
#[pyclass(
    frozen,
    mapping,
    name = "ReplicateEstimate",
    module = "statoxide.survey"
)]
pub(crate) struct PyReplicateEstimate {
    inner: ReplicateEstimate,
}

impl PyReadonlyMapping for PyReplicateEstimate {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(REPLICATE_ESTIMATE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "estimates",
            vec_f64_to_pyarray1(py, self.inner.estimates.clone()),
        )?;
        out.set_item(
            "replicates",
            mat_to_pyarray2(py, self.inner.replicates.as_ref())?,
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "t_values",
            vec_f64_to_pyarray1(py, self.inner.t_values.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("mse", self.inner.mse)?;
        out.set_item("scale", self.inner.scale)?;
        out.set_item(
            "rscales",
            vec_f64_to_pyarray1(py, self.inner.rscales.clone()),
        )?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PyReplicateEstimate {
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.estimates.clone())
    }

    #[getter]
    fn replicates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.replicates.as_ref())
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_values.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn df(&self) -> Option<usize> {
        self.inner.df
    }

    #[getter]
    fn mse(&self) -> bool {
        self.inner.mse
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    #[getter]
    fn rscales<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rscales.clone())
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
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
            "ReplicateEstimate(k={}, n_replicates={}, mse={})",
            self.inner.estimates.len(),
            self.inner.replicates.nrows(),
            self.inner.mse
        )
    }
}

// ============================================================================
// 5. SurveyEstimateResult
// ============================================================================

const SURVEY_ESTIMATE_KEYS: &[&str] = &[
    "estimator",
    "names",
    "estimates",
    "vcov",
    "std_errors",
    "t_values",
    "p_values",
    "conf_int",
    "deff",
    "kish_n_eff",
    "df",
    "n_obs",
    "alpha",
    "scores",
];

/// Frozen result of `svy_mean`, `svy_total`, or `svy_ratio` (`so_survey::SurveyEstimateResult`).
#[pyclass(
    frozen,
    mapping,
    name = "SurveyEstimateResult",
    module = "statoxide.survey"
)]
pub(crate) struct PySurveyEstimateResult {
    inner: SurveyEstimateResult,
}

impl PyReadonlyMapping for PySurveyEstimateResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURVEY_ESTIMATE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("estimator", &self.inner.estimator)?;
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "estimates",
            vec_f64_to_pyarray1(py, self.inner.estimates.clone()),
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "t_values",
            vec_f64_to_pyarray1(py, self.inner.t_values.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("deff", vec_f64_to_pyarray1(py, self.inner.deff.clone()))?;
        out.set_item("kish_n_eff", self.inner.kish_n_eff)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("scores", mat_to_pyarray2(py, self.inner.scores.as_ref())?)?;
        Ok(out)
    }
}

#[pymethods]
impl PySurveyEstimateResult {
    #[getter]
    fn estimator(&self) -> &str {
        &self.inner.estimator
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.estimates.clone())
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_values.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn deff<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.deff.clone())
    }

    #[getter]
    fn kish_n_eff(&self) -> f64 {
        self.inner.kish_n_eff
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.scores.as_ref())
    }

    /// Export coordinate `index` as an AutoInfer 2.0 `Estimate` aligned to `sample`.
    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self.inner.to_estimate(root, index).map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    /// Export all coordinates as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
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
            "SurveyEstimateResult(estimator='{}', k={}, n_obs={}, df={})",
            self.inner.estimator,
            self.inner.estimates.len(),
            self.inner.n_obs,
            self.inner.df
        )
    }
}

// ============================================================================
// 6. SurveyQuantileResult
// ============================================================================

const SURVEY_QUANTILE_KEYS: &[&str] = &[
    "probs",
    "quantiles",
    "std_errors",
    "conf_int",
    "rule",
    "ci_method",
    "df",
    "n_obs",
    "alpha",
];

/// Frozen result of `svy_quantile` (`so_survey::SurveyQuantileResult`).
#[pyclass(
    frozen,
    mapping,
    name = "SurveyQuantileResult",
    module = "statoxide.survey"
)]
pub(crate) struct PySurveyQuantileResult {
    inner: SurveyQuantileResult,
}

impl PyReadonlyMapping for PySurveyQuantileResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURVEY_QUANTILE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("probs", vec_f64_to_pyarray1(py, self.inner.probs.clone()))?;
        out.set_item(
            "quantiles",
            vec_f64_to_pyarray1(py, self.inner.quantiles.clone()),
        )?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("rule", quantile_rule_str(self.inner.rule))?;
        out.set_item("ci_method", quantile_ci_method_str(self.inner.ci_method))?;
        out.set_item("df", self.inner.df)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PySurveyQuantileResult {
    #[getter]
    fn probs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.probs.clone())
    }

    #[getter]
    fn quantiles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.quantiles.clone())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn rule(&self) -> &'static str {
        quantile_rule_str(self.inner.rule)
    }

    #[getter]
    fn ci_method(&self) -> &'static str {
        quantile_ci_method_str(self.inner.ci_method)
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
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
            "SurveyQuantileResult(n_probs={}, rule='{}', ci_method='{}', df={})",
            self.inner.probs.len(),
            quantile_rule_str(self.inner.rule),
            quantile_ci_method_str(self.inner.ci_method),
            self.inner.df
        )
    }
}

// ============================================================================
// 7. RaoScottTestResult & 8. SurveyGlmResult
// ============================================================================

const RAO_SCOTT_KEYS: &[&str] = &[
    "method",
    "term_indices",
    "statistic",
    "p_value",
    "df_num",
    "df_denom",
    "eigenvalues",
    "used_saddlepoint",
];

/// Frozen result of `SurveyGlmResult.rao_scott_test` (`so_survey::RaoScottTestResult`).
#[pyclass(
    frozen,
    mapping,
    name = "RaoScottTestResult",
    module = "statoxide.survey"
)]
pub(crate) struct PyRaoScottTestResult {
    inner: RaoScottTestResult,
}

impl PyReadonlyMapping for PyRaoScottTestResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RAO_SCOTT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("method", rao_scott_method_str(self.inner.method))?;
        out.set_item(
            "term_indices",
            vec_usize_to_pyarray1(py, self.inner.term_indices.clone())?,
        )?;
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("df_num", self.inner.df_num)?;
        out.set_item("df_denom", self.inner.df_denom)?;
        out.set_item(
            "eigenvalues",
            vec_f64_to_pyarray1(py, self.inner.eigenvalues.clone()),
        )?;
        out.set_item("used_saddlepoint", self.inner.used_saddlepoint)?;
        Ok(out)
    }
}

#[pymethods]
impl PyRaoScottTestResult {
    #[getter]
    fn method(&self) -> &'static str {
        rao_scott_method_str(self.inner.method)
    }

    #[getter]
    fn term_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.term_indices.clone())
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
    fn df_num(&self) -> f64 {
        self.inner.df_num
    }

    #[getter]
    fn df_denom(&self) -> f64 {
        self.inner.df_denom
    }

    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.eigenvalues.clone())
    }

    #[getter]
    fn used_saddlepoint(&self) -> bool {
        self.inner.used_saddlepoint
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
            "RaoScottTestResult(method='{}', statistic={:.4}, p_value={:.4e})",
            rao_scott_method_str(self.inner.method),
            self.inner.statistic,
            self.inner.p_value
        )
    }
}

const SURVEY_GLM_KEYS: &[&str] = &[
    "family",
    "link",
    "coefficients",
    "vcov",
    "bread_inv",
    "std_errors",
    "t_values",
    "p_values",
    "conf_int",
    "mu",
    "eta",
    "deviance",
    "null_deviance",
    "dispersion",
    "converged",
    "iterations",
    "rank",
    "df_resid",
    "n_obs",
    "alpha",
    "col_names",
    "scores",
];

/// Frozen fitted complex-survey GLM (`so_survey::SurveyGlmFit`).
#[pyclass(frozen, mapping, name = "SurveyGlmResult", module = "statoxide.survey")]
pub(crate) struct PySurveyGlmResult {
    inner: SurveyGlmFit,
}

impl PyRichFit for PySurveyGlmResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.col_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.t_values
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        if self.inner.df_resid > 0.0 {
            Some(self.inner.df_resid)
        } else {
            None
        }
    }
}

impl PyReadonlyMapping for PySurveyGlmResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURVEY_GLM_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("family", format!("{:?}", self.inner.family))?;
        out.set_item("link", format!("{:?}", self.inner.link))?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "bread_inv",
            mat_to_pyarray2(py, self.inner.bread_inv.as_ref())?,
        )?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "t_values",
            vec_f64_to_pyarray1(py, self.inner.t_values.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("mu", vec_f64_to_pyarray1(py, self.inner.mu.clone()))?;
        out.set_item("eta", vec_f64_to_pyarray1(py, self.inner.eta.clone()))?;
        out.set_item("deviance", self.inner.deviance)?;
        out.set_item("null_deviance", self.inner.null_deviance)?;
        out.set_item("dispersion", self.inner.dispersion)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("rank", self.inner.rank)?;
        out.set_item("df_resid", self.inner.df_resid)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("col_names", self.inner.col_names.clone())?;
        out.set_item("scores", mat_to_pyarray2(py, self.inner.scores.as_ref())?)?;
        Ok(out)
    }
}

#[pymethods]
impl PySurveyGlmResult {
    #[getter]
    fn family(&self) -> String {
        format!("{:?}", self.inner.family)
    }

    #[getter]
    fn link(&self) -> String {
        format!("{:?}", self.inner.link)
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn bread_inv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.bread_inv.as_ref())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_values.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn mu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.mu.clone())
    }

    #[getter]
    fn eta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.eta.clone())
    }

    #[getter]
    fn deviance(&self) -> f64 {
        self.inner.deviance
    }

    #[getter]
    fn null_deviance(&self) -> f64 {
        self.inner.null_deviance
    }

    #[getter]
    fn dispersion(&self) -> f64 {
        self.inner.dispersion
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    #[getter]
    fn df_resid(&self) -> f64 {
        self.inner.df_resid
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.inner.col_names.clone()
    }

    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.scores.as_ref())
    }

    /// Predict mean response `g^{-1}(X_new @ beta + offset)` (alias for `predict_mean`).
    #[pyo3(signature = (x_new, *, offset = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        offset: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.predict_mean(py, x_new, offset)
    }

    /// Predict linear predictor `X_new @ beta + offset`.
    #[pyo3(signature = (x_new, *, offset = None))]
    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        offset: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x_new, "x_new")?;
        let x_ref = x_mat.as_mat_ref()?;
        let off_vec = match offset {
            Some(obj) => Some(extract_f64_vec_no_bool(obj, "offset")?),
            None => None,
        };
        let inner = &self.inner;
        let out = py
            .detach(|| inner.predict_linear(x_ref, off_vec.as_deref()))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Predict mean response `g^{-1}(X_new @ beta + offset)`.
    #[pyo3(signature = (x_new, *, offset = None))]
    fn predict_mean<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        offset: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x_new, "x_new")?;
        let x_ref = x_mat.as_mat_ref()?;
        let off_vec = match offset {
            Some(obj) => Some(extract_f64_vec_no_bool(obj, "offset")?),
            None => None,
        };
        let inner = &self.inner;
        let out = py
            .detach(|| inner.predict_mean(x_ref, off_vec.as_deref()))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Execute an exact Rao-Scott working-Wald or working-LRT test for `H0: beta[term_indices] = 0`.
    #[pyo3(signature = (design, x, y, term_indices, *, method = "working_wald"))]
    fn rao_scott_test(
        &self,
        py: Python<'_>,
        design: &PySurveyDesign,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        term_indices: &Bound<'_, PyAny>,
        method: &str,
    ) -> PyResult<PyRaoScottTestResult> {
        let x_mat = extract_design_2d_no_bool(x, "x")?;
        let x_ref = x_mat.as_mat_ref()?;
        let y_arr = extract_array1_f64_no_bool(y, "y")?;
        let y_slice = y_arr.as_slice()?;
        let terms = extract_usize_vec_no_bool(term_indices, "term_indices")?;
        let m = parse_rao_scott_method(method)?;
        let inner = &self.inner;
        let d = &design.inner;
        let res = py
            .detach(|| inner.rao_scott_test(d, x_ref, y_slice, &terms, m))
            .map_err(so_err_to_py)?;
        Ok(PyRaoScottTestResult { inner: res })
    }

    /// Export coefficient `index` as an AutoInfer 2.0 `Estimate` aligned to `sample`.
    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self.inner.to_estimate(root, index).map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    /// Export all coefficients as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_strict_bool_py)] conf_int: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_glance(py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_polars(py)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_pandas(py)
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
            "SurveyGlmResult(family={:?}, p={}, n_obs={}, df_resid={:.1})",
            self.inner.family,
            self.inner.coefficients.len(),
            self.inner.n_obs,
            self.inner.df_resid
        )
    }
}

// ============================================================================
// 9. SurveyKmResult & 10. SurveyCoxPhResult
// ============================================================================

const SURVEY_KM_KEYS: &[&str] = &[
    "times",
    "survival",
    "survival_km",
    "survival_aalen",
    "cum_hazard",
    "std_errors",
    "var_log",
    "conf_int",
    "n_obs",
    "n_events",
    "alpha",
];

/// Frozen result of `svy_km` (`so_survey::SurveyKmResult`).
#[pyclass(frozen, mapping, name = "SurveyKmResult", module = "statoxide.survey")]
pub(crate) struct PySurveyKmResult {
    inner: SurveyKmResult,
}

impl PyReadonlyMapping for PySurveyKmResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURVEY_KM_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("times", vec_f64_to_pyarray1(py, self.inner.times.clone()))?;
        out.set_item(
            "survival",
            vec_f64_to_pyarray1(py, self.inner.survival.clone()),
        )?;
        out.set_item(
            "survival_km",
            vec_f64_to_pyarray1(py, self.inner.survival_km.clone()),
        )?;
        out.set_item(
            "survival_aalen",
            vec_f64_to_pyarray1(py, self.inner.survival_aalen.clone()),
        )?;
        out.set_item(
            "cum_hazard",
            vec_f64_to_pyarray1(py, self.inner.cum_hazard.clone()),
        )?;
        match &self.inner.std_errors {
            Some(v) => out.set_item("std_errors", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("std_errors", py.None())?,
        }
        match &self.inner.var_log {
            Some(v) => out.set_item("var_log", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("var_log", py.None())?,
        }
        match &self.inner.conf_int {
            Some(cis) => out.set_item("conf_int", conf_ints_to_pylist(py, cis)?)?,
            None => out.set_item("conf_int", py.None())?,
        }
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_events", self.inner.n_events)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PySurveyKmResult {
    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.times.clone())
    }

    #[getter]
    fn survival<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.survival.clone())
    }

    #[getter]
    fn survival_km<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.survival_km.clone())
    }

    #[getter]
    fn survival_aalen<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.survival_aalen.clone())
    }

    #[getter]
    fn cum_hazard<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.cum_hazard.clone())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .std_errors
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn var_log<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .var_log
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        self.inner
            .conf_int
            .as_ref()
            .map(|cis| conf_ints_to_pylist(py, cis))
            .transpose()
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_events(&self) -> usize {
        self.inner.n_events
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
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
            "SurveyKmResult(n_times={}, n_obs={}, n_events={})",
            self.inner.times.len(),
            self.inner.n_obs,
            self.inner.n_events
        )
    }
}

const SURVEY_COX_KEYS: &[&str] = &[
    "coefficients",
    "hazard_ratios",
    "vcov",
    "naive_vcov",
    "std_errors",
    "z_values",
    "p_values",
    "conf_int",
    "log_partial_likelihood",
    "null_log_partial_likelihood",
    "converged",
    "iterations",
    "n_obs",
    "n_events",
    "df",
    "alpha",
    "tie_method",
    "col_names",
    "x_center",
    "scores",
];

/// Frozen fitted complex-survey Cox PH model (`so_survey::SurveyCoxPhFit`).
#[pyclass(
    frozen,
    mapping,
    name = "SurveyCoxPhResult",
    module = "statoxide.survey"
)]
pub(crate) struct PySurveyCoxPhResult {
    inner: SurveyCoxPhFit,
}

impl PyRichFit for PySurveyCoxPhResult {
    fn summary_table(&self) -> SummaryTable {
        self.inner.summary()
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.inner.fit_diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.inner.col_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.inner.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.inner.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.inner.z_values
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.inner.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }
}

impl PyReadonlyMapping for PySurveyCoxPhResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURVEY_COX_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item(
            "hazard_ratios",
            vec_f64_to_pyarray1(py, self.inner.hazard_ratios.clone()),
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "naive_vcov",
            mat_to_pyarray2(py, self.inner.naive_vcov.as_ref())?,
        )?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "z_values",
            vec_f64_to_pyarray1(py, self.inner.z_values.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("log_partial_likelihood", self.inner.log_partial_likelihood)?;
        out.set_item(
            "null_log_partial_likelihood",
            self.inner.null_log_partial_likelihood,
        )?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_events", self.inner.n_events)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("tie_method", cox_tie_method_str(self.inner.tie_method))?;
        out.set_item("col_names", self.inner.col_names.clone())?;
        out.set_item(
            "x_center",
            vec_f64_to_pyarray1(py, self.inner.x_center.clone()),
        )?;
        out.set_item("scores", mat_to_pyarray2(py, self.inner.scores.as_ref())?)?;
        Ok(out)
    }
}

#[pymethods]
impl PySurveyCoxPhResult {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn hazard_ratios<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.hazard_ratios.clone())
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn naive_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.naive_vcov.as_ref())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.z_values.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn log_partial_likelihood(&self) -> f64 {
        self.inner.log_partial_likelihood
    }

    #[getter]
    fn null_log_partial_likelihood(&self) -> f64 {
        self.inner.null_log_partial_likelihood
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_events(&self) -> usize {
        self.inner.n_events
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn tie_method(&self) -> &'static str {
        cox_tie_method_str(self.inner.tie_method)
    }

    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.inner.col_names.clone()
    }

    #[getter]
    fn x_center<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.x_center.clone())
    }

    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.scores.as_ref())
    }

    /// Predict relative hazard `exp((X_new - x_center) @ beta)` (alias for `predict_risk`).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.predict_risk(py, x_new)
    }

    /// Predict centered linear predictor `(X_new - x_center) @ beta`.
    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x_new, "x_new")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let out = py
            .detach(|| inner.predict_linear(x_ref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Predict relative hazard `exp((X_new - x_center) @ beta)`.
    fn predict_risk<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_design_2d_no_bool(x_new, "x_new")?;
        let x_ref = x_mat.as_mat_ref()?;
        let inner = &self.inner;
        let out = py
            .detach(|| inner.predict_risk(x_ref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, out))
    }

    /// Export coefficient `index` as an AutoInfer 2.0 `Estimate` aligned to `sample`.
    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self.inner.to_estimate(root, index).map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    /// Export all coefficients as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_strict_bool_py)] conf_int: bool,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.build_tidy(py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.build_glance(py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_polars(py)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.build_to_pandas(py)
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
            "SurveyCoxPhResult(p={}, n_obs={}, n_events={}, tie_method='{}')",
            self.inner.coefficients.len(),
            self.inner.n_obs,
            self.inner.n_events,
            cox_tie_method_str(self.inner.tie_method)
        )
    }
}

// ============================================================================
// 11. FayHerriotResult
// ============================================================================

const FAY_HERRIOT_KEYS: &[&str] = &[
    "method",
    "eblup",
    "mse",
    "rmse",
    "g1",
    "g2",
    "g3",
    "bias_term",
    "shrinkage",
    "sigma2_u",
    "beta",
    "beta_vcov",
    "beta_std_errors",
    "beta_z_values",
    "beta_p_values",
    "beta_conf_int",
    "log_likelihood",
    "reml_log_likelihood",
    "aic",
    "bic",
    "converged",
    "iterations",
    "n_areas",
    "col_names",
];

/// Frozen result of Fay-Herriot Small Area Estimation (`so_survey::FayHerriotResult`).
#[pyclass(
    frozen,
    mapping,
    name = "FayHerriotResult",
    module = "statoxide.survey"
)]
pub(crate) struct PyFayHerriotResult {
    inner: FayHerriotResult,
}

impl PyReadonlyMapping for PyFayHerriotResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(FAY_HERRIOT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("method", sae_method_str(self.inner.method))?;
        out.set_item("eblup", vec_f64_to_pyarray1(py, self.inner.eblup.clone()))?;
        out.set_item("mse", vec_f64_to_pyarray1(py, self.inner.mse.clone()))?;
        out.set_item("rmse", vec_f64_to_pyarray1(py, self.inner.rmse.clone()))?;
        out.set_item("g1", vec_f64_to_pyarray1(py, self.inner.g1.clone()))?;
        out.set_item("g2", vec_f64_to_pyarray1(py, self.inner.g2.clone()))?;
        out.set_item("g3", vec_f64_to_pyarray1(py, self.inner.g3.clone()))?;
        out.set_item(
            "bias_term",
            vec_f64_to_pyarray1(py, self.inner.bias_term.clone()),
        )?;
        out.set_item(
            "shrinkage",
            vec_f64_to_pyarray1(py, self.inner.shrinkage.clone()),
        )?;
        out.set_item("sigma2_u", self.inner.sigma2_u)?;
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item(
            "beta_vcov",
            mat_to_pyarray2(py, self.inner.beta_vcov.as_ref())?,
        )?;
        out.set_item(
            "beta_std_errors",
            vec_f64_to_pyarray1(py, self.inner.beta_std_errors.clone()),
        )?;
        out.set_item(
            "beta_z_values",
            vec_f64_to_pyarray1(py, self.inner.beta_z_values.clone()),
        )?;
        out.set_item(
            "beta_p_values",
            vec_f64_to_pyarray1(py, self.inner.beta_p_values.clone()),
        )?;
        out.set_item(
            "beta_conf_int",
            conf_ints_to_pylist(py, &self.inner.beta_conf_int)?,
        )?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("reml_log_likelihood", self.inner.reml_log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("n_areas", self.inner.n_areas)?;
        out.set_item("col_names", self.inner.col_names.clone())?;
        Ok(out)
    }
}

#[pymethods]
impl PyFayHerriotResult {
    #[getter]
    fn method(&self) -> &'static str {
        sae_method_str(self.inner.method)
    }

    #[getter]
    fn eblup<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.eblup.clone())
    }

    #[getter]
    fn mse<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.mse.clone())
    }

    #[getter]
    fn rmse<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.rmse.clone())
    }

    #[getter]
    fn g1<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.g1.clone())
    }

    #[getter]
    fn g2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.g2.clone())
    }

    #[getter]
    fn g3<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.g3.clone())
    }

    #[getter]
    fn bias_term<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.bias_term.clone())
    }

    #[getter]
    fn shrinkage<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.shrinkage.clone())
    }

    #[getter]
    fn sigma2_u(&self) -> f64 {
        self.inner.sigma2_u
    }

    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn beta_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.beta_vcov.as_ref())
    }

    #[getter]
    fn beta_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta_std_errors.clone())
    }

    #[getter]
    fn beta_z_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta_z_values.clone())
    }

    #[getter]
    fn beta_p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta_p_values.clone())
    }

    #[getter]
    fn beta_conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.beta_conf_int)
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn reml_log_likelihood(&self) -> f64 {
        self.inner.reml_log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn n_areas(&self) -> usize {
        self.inner.n_areas
    }

    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.inner.col_names.clone()
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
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
            "FayHerriotResult(method='{}', n_areas={}, sigma2_u={:.6}, converged={})",
            sae_method_str(self.inner.method),
            self.inner.n_areas,
            self.inner.sigma2_u,
            self.inner.converged
        )
    }
}

// ============================================================================
// Top-level survey functions (15)
// ============================================================================

/// Post-stratify a `SurveyDesign` to known population totals with post-calibration Taylor variance.
#[pyfunction]
fn post_stratify(
    py: Python<'_>,
    design: &PySurveyDesign,
    strata_post: &Bound<'_, PyAny>,
    pop_totals: &Bound<'_, PyAny>,
) -> PyResult<PySurveyDesign> {
    let sp = extract_usize_vec_no_bool(strata_post, "strata_post")?;
    let pt = extract_f64_vec_no_bool(pop_totals, "pop_totals")?;
    let d = &design.inner;
    let out = py
        .detach(|| core_post_stratify(d, &sp, &pt))
        .map_err(so_err_to_py)?;
    Ok(PySurveyDesign { inner: out })
}

/// Calibrate a `SurveyDesign` to multiple marginal population tables via IPF raking.
#[pyfunction]
#[pyo3(signature = (design, margins, *, max_iter = 50, tol = 1e-10))]
fn rake(
    py: Python<'_>,
    design: &PySurveyDesign,
    margins: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PySurveyDesign> {
    let parsed_margins = extract_rake_margins(margins)?;
    let d = &design.inner;
    let out = py
        .detach(|| core_rake(d, &parsed_margins, max_iter, tol))
        .map_err(so_err_to_py)?;
    Ok(PySurveyDesign { inner: out })
}

/// Calibrate a `SurveyDesign` to auxiliary population totals via Deville-Sarndal (`linear`, `raking`, `logit`).
#[pyfunction]
#[pyo3(signature = (design, x_aux, pop_totals, *, cal_fun = "linear", lower = None, upper = None, max_iter = 50, tol = 1e-10))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors Deville-Sarndal calibration with explicit link bounds and convergence controls"
)]
fn calibrate_greg(
    py: Python<'_>,
    design: &PySurveyDesign,
    x_aux: &Bound<'_, PyAny>,
    pop_totals: &Bound<'_, PyAny>,
    cal_fun: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] lower: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] upper: Option<f64>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PySurveyDesign> {
    let x_mat = extract_design_2d_no_bool(x_aux, "x_aux")?;
    let x_ref = x_mat.as_mat_ref()?;
    let pt = extract_f64_vec_no_bool(pop_totals, "pop_totals")?;
    let fun = parse_calibration_fun(cal_fun, lower, upper)?;
    let d = &design.inner;
    let out = py
        .detach(|| core_calibrate_greg(d, x_ref, &pt, fun, max_iter, tol))
        .map_err(so_err_to_py)?;
    Ok(PySurveyDesign { inner: out })
}

/// Post-stratify a `ReplicateDesign` (full sample + every replicate column in parallel).
#[pyfunction]
fn post_stratify_replicates(
    py: Python<'_>,
    rep_design: &PyReplicateDesign,
    strata_post: &Bound<'_, PyAny>,
    pop_totals: &Bound<'_, PyAny>,
) -> PyResult<PyReplicateDesign> {
    let sp = extract_usize_vec_no_bool(strata_post, "strata_post")?;
    let pt = extract_f64_vec_no_bool(pop_totals, "pop_totals")?;
    let rep = &rep_design.inner;
    let out = py
        .detach(|| core_post_stratify_replicates(rep, &sp, &pt))
        .map_err(so_err_to_py)?;
    Ok(PyReplicateDesign { inner: out })
}

/// Rake a `ReplicateDesign` across full sample and every replicate column in parallel.
#[pyfunction]
#[pyo3(signature = (rep_design, margins, *, max_iter = 50, tol = 1e-10))]
fn rake_replicates(
    py: Python<'_>,
    rep_design: &PyReplicateDesign,
    margins: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PyReplicateDesign> {
    let parsed_margins = extract_rake_margins(margins)?;
    let rep = &rep_design.inner;
    let out = py
        .detach(|| core_rake_replicates(rep, &parsed_margins, max_iter, tol))
        .map_err(so_err_to_py)?;
    Ok(PyReplicateDesign { inner: out })
}

/// Calibrate a `ReplicateDesign` via Deville-Sarndal (`linear`, `raking`, `logit`) in parallel.
#[pyfunction]
#[pyo3(signature = (rep_design, x_aux, pop_totals, *, cal_fun = "linear", lower = None, upper = None, max_iter = 50, tol = 1e-10))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors Deville-Sarndal replicate calibration with explicit link bounds and convergence controls"
)]
fn calibrate_greg_replicates(
    py: Python<'_>,
    rep_design: &PyReplicateDesign,
    x_aux: &Bound<'_, PyAny>,
    pop_totals: &Bound<'_, PyAny>,
    cal_fun: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] lower: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] upper: Option<f64>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PyReplicateDesign> {
    let x_mat = extract_design_2d_no_bool(x_aux, "x_aux")?;
    let x_ref = x_mat.as_mat_ref()?;
    let pt = extract_f64_vec_no_bool(pop_totals, "pop_totals")?;
    let fun = parse_calibration_fun(cal_fun, lower, upper)?;
    let rep = &rep_design.inner;
    let out = py
        .detach(|| core_calibrate_greg_replicates(rep, x_ref, &pt, fun, max_iter, tol))
        .map_err(so_err_to_py)?;
    Ok(PyReplicateDesign { inner: out })
}

/// Estimate complex-survey means with multi-stage Taylor covariance and design effects.
#[pyfunction]
#[pyo3(signature = (design, y, *, names = None, deff_wor = false, alpha = 0.05))]
fn svy_mean(
    py: Python<'_>,
    design: &PySurveyDesign,
    y: &Bound<'_, PyAny>,
    names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] deff_wor: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySurveyEstimateResult> {
    let y_mat = extract_design_2d_no_bool(y, "y")?;
    let y_ref = y_mat.as_mat_ref()?;
    let d = &design.inner;
    let res = py
        .detach(|| core_svy_mean(d, y_ref, names, deff_wor, alpha))
        .map_err(so_err_to_py)?;
    Ok(PySurveyEstimateResult { inner: res })
}

/// Estimate complex-survey totals with multi-stage Taylor covariance and design effects.
#[pyfunction]
#[pyo3(signature = (design, y, *, names = None, deff_wor = false, alpha = 0.05))]
fn svy_total(
    py: Python<'_>,
    design: &PySurveyDesign,
    y: &Bound<'_, PyAny>,
    names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] deff_wor: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySurveyEstimateResult> {
    let y_mat = extract_design_2d_no_bool(y, "y")?;
    let y_ref = y_mat.as_mat_ref()?;
    let d = &design.inner;
    let res = py
        .detach(|| core_svy_total(d, y_ref, names, deff_wor, alpha))
        .map_err(so_err_to_py)?;
    Ok(PySurveyEstimateResult { inner: res })
}

/// Estimate complex-survey ratios with multi-stage Taylor linearization.
#[pyfunction]
#[pyo3(signature = (design, numerator, denominator, *, names = None, alpha = 0.05))]
fn svy_ratio(
    py: Python<'_>,
    design: &PySurveyDesign,
    numerator: &Bound<'_, PyAny>,
    denominator: &Bound<'_, PyAny>,
    names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySurveyEstimateResult> {
    let num_mat = extract_design_2d_no_bool(numerator, "numerator")?;
    let den_mat = extract_design_2d_no_bool(denominator, "denominator")?;
    let num_ref = num_mat.as_mat_ref()?;
    let den_ref = den_mat.as_mat_ref()?;
    let d = &design.inner;
    let res = py
        .detach(|| core_svy_ratio(d, num_ref, den_ref, names, alpha))
        .map_err(so_err_to_py)?;
    Ok(PySurveyEstimateResult { inner: res })
}

/// Estimate complex-survey quantiles with Woodruff or Korn-Graubard Beta-Wald CI inversion.
#[pyfunction]
#[pyo3(signature = (design, y, probs, *, rule = "math", ci_method = "woodruff", alpha = 0.05))]
fn svy_quantile(
    py: Python<'_>,
    design: &PySurveyDesign,
    y: &Bound<'_, PyAny>,
    probs: &Bound<'_, PyAny>,
    rule: &str,
    ci_method: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySurveyQuantileResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let p_arr = extract_array1_f64_no_bool(probs, "probs")?;
    let p_slice = p_arr.as_slice()?;
    let r = parse_quantile_rule(rule)?;
    let ci = parse_quantile_ci_method(ci_method)?;
    let d = &design.inner;
    let res = py
        .detach(|| core_svy_quantile(d, y_slice, p_slice, r, ci, alpha))
        .map_err(so_err_to_py)?;
    Ok(PySurveyQuantileResult { inner: res })
}

/// Fit a complex-survey Generalized Linear Model (Binder 1983 pseudo-MLE).
#[pyfunction]
#[pyo3(signature = (
    design,
    x,
    y,
    *,
    family = "gaussian",
    link = None,
    link_power = None,
    nb_alpha = 1.0,
    tweedie_power = 1.5,
    offset = None,
    max_iter = 50,
    tol = 1e-8,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors R survey::svyglm family, link, offset, and convergence parameters"
)]
fn svy_glm(
    py: Python<'_>,
    design: &PySurveyDesign,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    family: &str,
    link: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] link_power: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] nb_alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tweedie_power: f64,
    offset: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PySurveyGlmResult> {
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let off_vec = match offset {
        Some(obj) => Some(extract_f64_vec_no_bool(obj, "offset")?),
        None => None,
    };
    let cfg = build_survey_glm_config(
        family,
        link,
        link_power,
        nb_alpha,
        tweedie_power,
        off_vec,
        max_iter,
        tol,
        alpha,
        col_names,
    )?;
    let d = &design.inner;
    let fit = py
        .detach(|| core_svy_glm(d, x_ref, y_slice, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySurveyGlmResult { inner: fit })
}

/// Fit a complex-survey GLM from a Wilkinson-Rogers formula and DataFrame/table.
#[pyfunction]
#[pyo3(signature = (
    design,
    formula,
    data,
    *,
    family = "gaussian",
    link = None,
    link_power = None,
    nb_alpha = 1.0,
    tweedie_power = 1.5,
    offset = None,
    max_iter = 50,
    tol = 1e-8,
    alpha = 0.05,
    missing = "raise",
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors R survey::svyglm formula workflow with family, link, offset, and missing controls"
)]
fn svy_glm_formula(
    py: Python<'_>,
    design: &PySurveyDesign,
    formula: &str,
    data: &Bound<'_, PyAny>,
    family: &str,
    link: Option<&str>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] link_power: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] nb_alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tweedie_power: f64,
    offset: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    missing: &str,
) -> PyResult<PySurveyGlmResult> {
    let table = extract_table(py, data)?;
    let off_vec = match offset {
        Some(obj) => Some(extract_f64_vec_no_bool(obj, "offset")?),
        None => None,
    };
    let missing_policy: MissingPolicy = parse_missing_policy(missing)?;
    let cfg = build_survey_glm_config(
        family,
        link,
        link_power,
        nb_alpha,
        tweedie_power,
        off_vec,
        max_iter,
        tol,
        alpha,
        None,
    )?;
    let d = &design.inner;
    let view = table.as_view();
    let fit = py
        .detach(|| core_svy_glm_formula(d, formula, &view, &cfg, missing_policy))
        .map_err(so_err_to_py)?;
    Ok(PySurveyGlmResult { inner: fit })
}

/// Estimate complex-survey Kaplan-Meier / Nelson-Aalen survival curves with linearized SEs.
#[pyfunction]
#[pyo3(signature = (design, time, event, *, compute_se = true, alpha = 0.05))]
fn svy_km(
    py: Python<'_>,
    design: &PySurveyDesign,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_strict_bool_py)] compute_se: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PySurveyKmResult> {
    let time_arr = extract_array1_f64_no_bool(time, "time")?;
    let time_slice = time_arr.as_slice()?;
    let ev_vec = extract_bool_vec(event)?;
    let d = &design.inner;
    let res = py
        .detach(|| core_svy_km(d, time_slice, &ev_vec, compute_se, alpha))
        .map_err(so_err_to_py)?;
    Ok(PySurveyKmResult { inner: res })
}

/// Fit a complex-survey Cox Proportional Hazards model (Binder 1992 / Lin 2000).
#[pyfunction]
#[pyo3(signature = (
    design,
    x,
    time,
    event,
    *,
    tie_method = "efron",
    strata = None,
    offset = None,
    max_iter = 50,
    tol = 1e-10,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors R survey::svycoxph with tie handling, baseline strata, offset, and convergence controls"
)]
fn svy_coxph(
    py: Python<'_>,
    design: &PySurveyDesign,
    x: &Bound<'_, PyAny>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    tie_method: &str,
    strata: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PySurveyCoxPhResult> {
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let time_arr = extract_array1_f64_no_bool(time, "time")?;
    let time_slice = time_arr.as_slice()?;
    let ev_vec = extract_bool_vec(event)?;

    let mut cfg = SurveyCoxConfig::default()
        .with_tie_method(parse_cox_tie_method(tie_method)?)
        .with_max_iter(max_iter)
        .with_tol(tol)
        .with_alpha(alpha);
    if let Some(st_obj) = strata {
        cfg = cfg.with_strata(extract_usize_vec_no_bool(st_obj, "strata")?);
    }
    if let Some(off_obj) = offset {
        cfg = cfg.with_offset(extract_f64_vec_no_bool(off_obj, "offset")?);
    }
    if let Some(names) = col_names {
        cfg = cfg.with_col_names(names);
    }

    let d = &design.inner;
    let fit = py
        .detach(|| core_svy_coxph(d, x_ref, time_slice, &ev_vec, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySurveyCoxPhResult { inner: fit })
}

/// Fit a Fay-Herriot (1979) area-level Small Area Estimation model (`reml`, `ml`, `fay_herriot`, `prasad_rao`).
#[pyfunction]
#[pyo3(signature = (y, x, sampling_var, *, method = "reml", max_iter = 100, tol = 1e-12, alpha = 0.05, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors R sae::mseFH area-level Fay-Herriot API with method and convergence parameters"
)]
fn sae_fay_herriot(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    sampling_var: &Bound<'_, PyAny>,
    method: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyFayHerriotResult> {
    let y_arr = extract_array1_f64_no_bool(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let x_mat = extract_design_2d_no_bool(x, "x")?;
    let x_ref = x_mat.as_mat_ref()?;
    let d_arr = extract_array1_f64_no_bool(sampling_var, "sampling_var")?;
    let d_slice = d_arr.as_slice()?;
    let m = parse_sae_method(method)?;

    let res = py
        .detach(|| {
            core_sae_fay_herriot(y_slice, x_ref, d_slice, m, max_iter, tol, alpha, col_names)
        })
        .map_err(so_err_to_py)?;
    Ok(PyFayHerriotResult { inner: res })
}

// ============================================================================
// Submodule registration
// ============================================================================

pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "survey")?;
    sub.add_class::<PySurveyDesign>()?;
    sub.add_class::<PySurveyLinearizedInference>()?;
    sub.add_class::<PyReplicateDesign>()?;
    sub.add_class::<PyReplicateEstimate>()?;
    sub.add_class::<PySurveyEstimateResult>()?;
    sub.add_class::<PySurveyQuantileResult>()?;
    sub.add_class::<PyRaoScottTestResult>()?;
    sub.add_class::<PySurveyGlmResult>()?;
    sub.add_class::<PySurveyKmResult>()?;
    sub.add_class::<PySurveyCoxPhResult>()?;
    sub.add_class::<PyFayHerriotResult>()?;

    sub.add_function(wrap_pyfunction!(post_stratify, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rake, &sub)?)?;
    sub.add_function(wrap_pyfunction!(calibrate_greg, &sub)?)?;
    sub.add_function(wrap_pyfunction!(post_stratify_replicates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rake_replicates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(calibrate_greg_replicates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_total, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_ratio, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_quantile, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_glm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_glm_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_km, &sub)?)?;
    sub.add_function(wrap_pyfunction!(svy_coxph, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sae_fay_herriot, &sub)?)?;

    parent.add_submodule(&sub)?;
    Ok(())
}
