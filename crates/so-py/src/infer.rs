//! Python bindings (`statoxide.infer`) for `so-infer`, `so-stats` (`mean_estimate`,
//! `mean_generated`, `residual_mean_estimate`, `residual_mean_table`), and `so-reg`
//! (`OlsModel`, `OlsStage`, `LogitModel`, `LogitStage`).
//!
//! Thin zero-math surface: Rust owns all sample identity, contribution state, scalar
//! arithmetic, upstream pullbacks, and HC0/CR0 variance reduction. Table wrappers retain
//! their Python owner only while constructing leaves or fitting stages, reborrowing and
//! validating unit IDs via `Rows::verify_table_ids` before every table-backed operation;
//! extracted `OlsStage`, `LogitStage`, `GeneratedColumn`, and `Estimate` handles hold purely
//! Rust-owned state so dropping source DataFrames and `Sample` wrappers leaves downstream
//! stages, predictions, and estimates valid. All native compute executes with the GIL released.

use std::collections::HashMap;

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyIterator, PyList, PyNotImplemented,
    PySet, PyString,
};
use so_causal::{DmlConfig, DmlIrm, DmlPlr};
use so_core::{ColumnView, ConfInt, HacKernel, OwnedColumn, SoError, SoResult, Table};
use so_formula::{ArithExpr, Factor, Formula};
use so_infer::{
    BootstrapCiMethod, BootstrapEstimate, BootstrapJointEstimate, BootstrapStatus,
    Cr0RestrictionKind, DenominatorCheck, Estimate, EstimateVec, EvidenceReport, Explanation,
    GeneratedColumn, HacBandwidth, HacSpec, Inference, InferenceComparison, InferenceRequest,
    InferenceStatus, InferenceVcov, JointVcovReport, JointWaldResult, LeafInfo, MStage,
    MStageConfig, PosteriorEstimate, PosteriorIntervalKind, PosteriorStatus, PredictScale,
    ResamplingPlan, ResamplingScheme, Rows, RubinConfig, RubinMultivarResult, RubinPool,
    RubinScalarResult, RubinWaldResult, Sample, SimultaneousCiResult, TimeBlockKind,
    TwoWayPsdPolicy, compare_inference as core_compare_inference,
};
use so_linalg::{Col, Mat};
use so_panel::{FeOlsConfig, FeOlsModel, PreparedFeOls};
use so_reg::{
    DesignColumn, GlmModel, GlmStage, GlmStageConfig, LogitModel, LogitStage, OlsModel, OlsStage,
};
use so_stats::{
    bootstrap_mean_with_plan, bootstrap_sd_with_plan, bootstrap_subgroup_mean_with_plan,
    bootstrap_subgroup_sd_with_plan, mean_estimate, mean_generated as stats_mean_generated,
    residual_mean_estimate, residual_mean_table,
};
use so_survival::{CoxConfig, CoxPhModel, CoxTimeVarying};
use so_tsa::{bootstrap_acf_with_plan, bootstrap_sharpe_with_plan};

use crate::arrow_bridge::extract_table;
use crate::causal::{parse_classifier_opt, parse_irm_score, parse_plr_score, parse_regressor_opt};
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_bool_vec, extract_design_2d, extract_usize_vec, mat_to_pyarray2,
    reject_numpy_masked, vec_f64_to_pyarray1,
};
use crate::panel::extract_fe_groups_opt;
use crate::reg::{parse_glm_family, resolve_glm_link};
use crate::result_common::{
    PyReadonlyMapping, PySummaryTable, define_frozen_mapping_handle, mapping_contains, mapping_get,
    mapping_getitem, mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_values,
    parse_missing_policy,
};
use crate::survival::parse_tie_method;
use crate::{conf_int_to_dict, parse_typed_weights, so_err_to_py};

const MAX_EXACT_F64_INT: i64 = 1_i64 << 53;

// ============================================================================
// Strict boundary validation & parsing helpers
// ============================================================================

fn parse_infer_hac_kernel(name: &str) -> PyResult<HacKernel> {
    if name.eq_ignore_ascii_case("bartlett")
        || name.eq_ignore_ascii_case("newey_west")
        || name.eq_ignore_ascii_case("newey-west")
    {
        Ok(HacKernel::Bartlett)
    } else if name.eq_ignore_ascii_case("parzen") {
        Ok(HacKernel::Parzen)
    } else if name.eq_ignore_ascii_case("quadratic_spectral")
        || name.eq_ignore_ascii_case("quadratic-spectral")
        || name.eq_ignore_ascii_case("qs")
    {
        Ok(HacKernel::QuadraticSpectral)
    } else {
        let other = name.to_ascii_lowercase();
        Err(so_err_to_py(SoError::InvalidInput(format!(
            "invalid HAC kernel '{other}' (expected 'bartlett', 'parzen', or 'quadratic_spectral'/'qs')"
        ))))
    }
}

fn parse_two_way_psd_policy(name: &str) -> PyResult<TwoWayPsdPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "clip_zero" | "clip-zero" | "clip" => Ok(TwoWayPsdPolicy::ClipZero),
        "raw_unclipped" | "raw-unclipped" | "raw" | "unclipped" => {
            Ok(TwoWayPsdPolicy::RawUnclipped)
        }
        "strict_reject" | "strict-reject" | "strict" => Ok(TwoWayPsdPolicy::StrictReject),
        other => Err(so_err_to_py(SoError::InvalidInput(format!(
            "invalid psd_policy '{other}' (expected 'clip_zero', 'raw_unclipped', or 'strict_reject')"
        )))),
    }
}

fn psd_policy_str(policy: TwoWayPsdPolicy) -> &'static str {
    match policy {
        TwoWayPsdPolicy::ClipZero => "clip_zero",
        TwoWayPsdPolicy::RawUnclipped => "raw_unclipped",
        TwoWayPsdPolicy::StrictReject => "strict_reject",
    }
}

fn parse_predict_scale(name: &str) -> PyResult<PredictScale> {
    match name.to_ascii_lowercase().as_str() {
        "response" | "mean" | "mu" => Ok(PredictScale::Response),
        "link" | "linear" | "eta" => Ok(PredictScale::Link),
        other => Err(PyValueError::new_err(format!(
            "invalid prediction scale '{other}' (expected 'response' or 'link')"
        ))),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "parses full InferenceRequest including HAC and TwoWayCluster PSD options"
)]
fn parse_infer_request(
    vcov: &str,
    alpha: StrictF64,
    null: StrictF64,
    kernel: Option<&str>,
    lags: Option<&Bound<'_, PyAny>>,
    bandwidth: Option<&Bound<'_, PyAny>>,
    auto: Option<&str>,
    psd_policy: &str,
) -> PyResult<InferenceRequest> {
    let has_lags = lags.is_some_and(|o| !o.is_none());
    let has_bw = bandwidth.is_some_and(|o| !o.is_none());
    let has_auto = auto.is_some();

    let is_hc0 = vcov.eq_ignore_ascii_case("hc0");
    let is_cr0 = vcov.eq_ignore_ascii_case("cr0");
    let is_two_way = vcov.eq_ignore_ascii_case("two_way_cluster")
        || vcov.eq_ignore_ascii_case("two-way-cluster")
        || vcov.eq_ignore_ascii_case("twoway")
        || vcov.eq_ignore_ascii_case("two_way")
        || vcov.eq_ignore_ascii_case("cr0_twoway");
    let is_hac = vcov.eq_ignore_ascii_case("hac");
    let is_dk =
        vcov.eq_ignore_ascii_case("driscoll_kraay") || vcov.eq_ignore_ascii_case("driscoll-kraay");

    let policy = parse_two_way_psd_policy(psd_policy)?;

    let design = if is_hc0 || is_cr0 || is_two_way {
        if kernel.is_some() || has_lags || has_bw || has_auto {
            let vcov_norm = vcov.to_ascii_lowercase();
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "HAC parameters (kernel, lags, bandwidth, auto) are not valid when vcov='{vcov_norm}'"
            ))));
        }
        if is_hc0 {
            InferenceVcov::Hc0
        } else if is_cr0 {
            InferenceVcov::Cr0
        } else {
            InferenceVcov::TwoWayCluster
        }
    } else if is_hac || is_dk {
        let k = match kernel {
            None => HacKernel::Bartlett,
            Some(name) => parse_infer_hac_kernel(name)?,
        };
        let n_specs = usize::from(has_lags) + usize::from(has_bw) + usize::from(has_auto);
        if n_specs == 0 {
            let vcov_norm = vcov.to_ascii_lowercase();
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "vcov='{vcov_norm}' requires exactly one of `lags`, `bandwidth`, or `auto`"
            ))));
        }
        if n_specs > 1 {
            let vcov_norm = vcov.to_ascii_lowercase();
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "vcov='{vcov_norm}' accepts at most one of `lags`, `bandwidth`, or `auto` (mutually exclusive)"
            ))));
        }
        let bw = if let Some(l_obj) = lags
            && !l_obj.is_none()
        {
            HacBandwidth::FixedLags(extract_strict_nonneg_usize(l_obj, "lags")?)
        } else if let Some(b_obj) = bandwidth
            && !b_obj.is_none()
        {
            HacBandwidth::FixedBandwidth(extract_strict_scalar_f64(b_obj, "bandwidth")?)
        } else if let Some(auto_name) = auto {
            if auto_name.eq_ignore_ascii_case("nw94")
                || auto_name.eq_ignore_ascii_case("newey_west_1994")
                || auto_name.eq_ignore_ascii_case("newey-west-1994")
            {
                HacBandwidth::AutoNeweyWest1994
            } else if auto_name.eq_ignore_ascii_case("andrews")
                || auto_name.eq_ignore_ascii_case("andrews_1991")
                || auto_name.eq_ignore_ascii_case("andrews-1991")
            {
                HacBandwidth::AutoAndrews1991
            } else {
                let auto_norm = auto_name.to_ascii_lowercase();
                return Err(so_err_to_py(SoError::InvalidInput(format!(
                    "invalid HAC auto bandwidth rule '{auto_norm}' (expected 'nw94'/'newey_west_1994' or 'andrews'/'andrews_1991')"
                ))));
            }
        } else {
            let vcov_norm = vcov.to_ascii_lowercase();
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "vcov='{vcov_norm}' requires one of `lags`, `bandwidth`, or `auto`"
            ))));
        };
        let spec = HacSpec {
            kernel: k,
            bandwidth: bw,
        };
        if is_hac {
            InferenceVcov::Hac(spec)
        } else {
            InferenceVcov::DriscollKraay(spec)
        }
    } else {
        let vcov_norm = vcov.to_ascii_lowercase();
        return Err(so_err_to_py(SoError::UnsupportedOperation(format!(
            "so-infer supports 'hc0', 'cr0', 'two_way_cluster', 'hac', and 'driscoll_kraay'; got '{vcov_norm}'"
        ))));
    };

    Ok(InferenceRequest::new(design)
        .with_alpha(alpha.0)
        .with_null(null.0)
        .with_psd_policy(policy))
}

fn parse_compare_vcov_requests(
    vcovs: &Bound<'_, PyAny>,
    alpha: StrictF64,
    null: StrictF64,
    default_psd_policy: &str,
) -> PyResult<Vec<InferenceRequest>> {
    if vcovs.is_instance_of::<PyString>()
        || vcovs.is_instance_of::<PyBytes>()
        || vcovs.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "`vcovs` must be a sequence of vcov strings or option dicts",
        ));
    }
    let iter = vcovs
        .try_iter()
        .map_err(|_| PyTypeError::new_err("`vcovs` must be a sequence of vcov specs"))?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if let Ok(s) = elem.extract::<String>() {
            out.push(parse_infer_request(
                &s,
                alpha,
                null,
                None,
                None,
                None,
                None,
                default_psd_policy,
            )?);
            continue;
        }
        if let Ok(d) = elem.cast::<PyDict>() {
            let vcov_obj = d
                .get_item("vcov")?
                .ok_or_else(|| PyValueError::new_err("vcov spec dict requires key 'vcov'"))?;
            let vcov_name = vcov_obj
                .extract::<String>()
                .map_err(|_| PyTypeError::new_err("vcov spec 'vcov' must be a string"))?;
            let kernel = match d.get_item("kernel")? {
                Some(k) if !k.is_none() => Some(k.extract::<String>()?),
                _ => None,
            };
            let lags = d.get_item("lags")?;
            let bandwidth = d.get_item("bandwidth")?;
            let auto = match d.get_item("auto")? {
                Some(a) if !a.is_none() => Some(a.extract::<String>()?),
                _ => None,
            };
            let psd = match d.get_item("psd_policy")? {
                Some(p) if !p.is_none() => p.extract::<String>()?,
                _ => default_psd_policy.to_owned(),
            };
            out.push(parse_infer_request(
                &vcov_name,
                alpha,
                null,
                kernel.as_deref(),
                lags.as_ref(),
                bandwidth.as_ref(),
                auto.as_deref(),
                &psd,
            )?);
            continue;
        }
        return Err(PyTypeError::new_err(
            "each entry in `vcovs` must be a string (e.g. 'hc0') or a dict with key 'vcov'",
        ));
    }
    Ok(out)
}

fn extract_unit_hessians_opt(
    obj: Option<&Bound<'_, PyAny>>,
    expected_m: usize,
    expected_p: usize,
) -> PyResult<Option<Vec<Mat<f64>>>> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    reject_numpy_masked(val, "unit_hessians")?;
    if let Ok(arr3) = val.extract::<PyReadonlyArray3<'_, f64>>() {
        let shape = arr3.shape();
        if shape[0] != expected_m || shape[1] != expected_p || shape[2] != expected_p {
            return Err(so_err_to_py(SoError::DimensionMismatch {
                context: "unit_hessians 3D shape".to_owned(),
                expected: expected_m * expected_p * expected_p,
                actual: shape[0] * shape[1] * shape[2],
            }));
        }
        let view = arr3.as_array();
        let mut mats = Vec::with_capacity(expected_m);
        for i in 0..expected_m {
            mats.push(Mat::from_fn(expected_p, expected_p, |r, c| view[(i, r, c)]));
        }
        return Ok(Some(mats));
    }
    if val.is_instance_of::<PyString>()
        || val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "unit_hessians must be a 3D (m, p, p) float array or sequence of (p, p) matrices",
        ));
    }
    let iter = val.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "unit_hessians must be a 3D (m, p, p) float array or sequence of (p, p) matrices",
        )
    })?;
    let mut mats = Vec::with_capacity(expected_m);
    for item in iter {
        let elem = item?;
        validate_numeric_py_input(&elem, "unit_hessians element")?;
        let arr2 = Array2F64::extract(&elem)?;
        mats.push(arr2.as_mat_ref()?.to_owned_mat());
    }
    Ok(Some(mats))
}

fn parse_resampling_scheme(
    scheme: &str,
    block_length: Option<&Bound<'_, PyAny>>,
    avg_block_len: Option<&Bound<'_, PyAny>>,
) -> PyResult<ResamplingScheme> {
    let scheme_norm = scheme.to_ascii_lowercase();
    let has_bl = block_length.is_some_and(|o| !o.is_none());
    let has_abl = avg_block_len.is_some_and(|o| !o.is_none());

    match scheme_norm.as_str() {
        "iid" | "iid_units" => {
            if has_bl || has_abl {
                return Err(so_err_to_py(SoError::InvalidInput(
                    "block_length and avg_block_len are not valid for scheme='iid'".to_owned(),
                )));
            }
            Ok(ResamplingScheme::IidUnits)
        }
        "cluster" | "one_way_cluster" => {
            if has_bl || has_abl {
                return Err(so_err_to_py(SoError::InvalidInput(
                    "block_length and avg_block_len are not valid for scheme='cluster'".to_owned(),
                )));
            }
            Ok(ResamplingScheme::OneWayCluster)
        }
        "moving_block" | "circular_block" | "panel_moving_block" | "panel_circular_block" => {
            if has_abl {
                return Err(so_err_to_py(SoError::InvalidInput(format!(
                    "avg_block_len is not valid for scheme='{scheme_norm}'; pass block_length"
                ))));
            }
            let Some(bl_obj) = block_length.filter(|o| !o.is_none()) else {
                return Err(so_err_to_py(SoError::InvalidInput(format!(
                    "scheme='{scheme_norm}' requires `block_length`"
                ))));
            };
            let block_len = extract_strict_nonneg_usize(bl_obj, "block_length")?;
            match scheme_norm.as_str() {
                "moving_block" => Ok(ResamplingScheme::TimeBlock(TimeBlockKind::MovingBlock {
                    block_len,
                })),
                "circular_block" => Ok(ResamplingScheme::TimeBlock(TimeBlockKind::CircularBlock {
                    block_len,
                })),
                "panel_moving_block" => Ok(ResamplingScheme::PanelTimeBlock(
                    TimeBlockKind::MovingBlock { block_len },
                )),
                _ => Ok(ResamplingScheme::PanelTimeBlock(
                    TimeBlockKind::CircularBlock { block_len },
                )),
            }
        }
        "stationary_block" | "stationary" | "panel_stationary_block" | "panel_stationary" => {
            if has_bl {
                return Err(so_err_to_py(SoError::InvalidInput(format!(
                    "block_length is not valid for scheme='{scheme_norm}'; pass avg_block_len"
                ))));
            }
            let Some(abl_obj) = avg_block_len.filter(|o| !o.is_none()) else {
                return Err(so_err_to_py(SoError::InvalidInput(format!(
                    "scheme='{scheme_norm}' requires `avg_block_len`"
                ))));
            };
            let abl = extract_strict_scalar_f64(abl_obj, "avg_block_len")?;
            let kind = TimeBlockKind::Stationary { avg_block_len: abl };
            if scheme_norm.starts_with("panel_") {
                Ok(ResamplingScheme::PanelTimeBlock(kind))
            } else {
                Ok(ResamplingScheme::TimeBlock(kind))
            }
        }
        other => Err(so_err_to_py(SoError::InvalidInput(format!(
            "invalid resampling scheme '{other}' (expected 'iid', 'cluster', 'moving_block', 'circular_block', 'stationary_block', 'panel_moving_block', 'panel_circular_block', or 'panel_stationary_block')"
        )))),
    }
}

fn scheme_str(scheme: ResamplingScheme) -> &'static str {
    match scheme {
        ResamplingScheme::IidUnits => "iid",
        ResamplingScheme::OneWayCluster => "cluster",
        ResamplingScheme::TimeBlock(TimeBlockKind::MovingBlock { .. }) => "moving_block",
        ResamplingScheme::TimeBlock(TimeBlockKind::CircularBlock { .. }) => "circular_block",
        ResamplingScheme::TimeBlock(TimeBlockKind::Stationary { .. }) => "stationary_block",
        ResamplingScheme::PanelTimeBlock(TimeBlockKind::MovingBlock { .. }) => "panel_moving_block",
        ResamplingScheme::PanelTimeBlock(TimeBlockKind::CircularBlock { .. }) => {
            "panel_circular_block"
        }
        ResamplingScheme::PanelTimeBlock(TimeBlockKind::Stationary { .. }) => {
            "panel_stationary_block"
        }
    }
}

fn parse_bootstrap_ci_method(name: &str) -> PyResult<BootstrapCiMethod> {
    match name.to_ascii_lowercase().as_str() {
        "bca" => Ok(BootstrapCiMethod::Bca),
        "percentile" => Ok(BootstrapCiMethod::Percentile),
        "basic" => Ok(BootstrapCiMethod::Basic),
        "normal" => Ok(BootstrapCiMethod::Normal),
        "normal_bias_corrected" | "normal-bias-corrected" | "normal_bc" => {
            Ok(BootstrapCiMethod::NormalBiasCorrected)
        }
        other => Err(so_err_to_py(SoError::InvalidInput(format!(
            "invalid bootstrap CI method '{other}' (expected 'bca', 'percentile', 'basic', 'normal', or 'normal_bias_corrected')"
        )))),
    }
}

fn parse_posterior_interval_kind(name: &str) -> PyResult<PosteriorIntervalKind> {
    match name.to_ascii_lowercase().as_str() {
        "equal_tailed" | "equal-tailed" | "eti" => Ok(PosteriorIntervalKind::EqualTailed),
        "shortest_hpd" | "shortest-hpd" | "hpd" | "hdi" => Ok(PosteriorIntervalKind::ShortestHpd),
        other => Err(so_err_to_py(SoError::InvalidInput(format!(
            "invalid posterior credible interval kind '{other}' (expected 'equal_tailed' or 'shortest_hpd')"
        )))),
    }
}

fn bootstrap_status_str(status: BootstrapStatus) -> &'static str {
    match status {
        BootstrapStatus::Ok => "ok",
        BootstrapStatus::Degenerate => "degenerate",
        BootstrapStatus::UnstableDenominator => "unstable_denominator",
    }
}

fn posterior_status_str(status: PosteriorStatus) -> &'static str {
    match status {
        PosteriorStatus::Ok => "ok",
        PosteriorStatus::Degenerate => "degenerate",
        PosteriorStatus::UnstableDenominator => "unstable_denominator",
    }
}

fn format_bounded_py_label(raw: String) -> String {
    const MAX_BYTES: usize = 128;
    if raw.len() <= MAX_BYTES {
        return raw;
    }
    let mut end = MAX_BYTES - 3;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + 3);
    out.push_str(&raw[..end]);
    out.push_str("...");
    out
}

fn json_value_to_py<'py>(py: Python<'py>, val: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    match val {
        serde_json::Value::Null => Ok(py.None().into_bound(py)),
        serde_json::Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any()),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any())
            } else {
                Err(so_err_to_py(SoError::NumericalInstability(
                    "non-representable JSON number in EvidenceReport".to_owned(),
                )))
            }
        }
        serde_json::Value::String(s) => Ok(s.into_pyobject(py)?.into_any()),
        serde_json::Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(json_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        serde_json::Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_value_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

fn evidence_report_to_pydict<'py>(
    py: Python<'py>,
    report: &EvidenceReport,
) -> PyResult<Bound<'py, PyDict>> {
    let val = serde_json::to_value(report).map_err(|e| {
        so_err_to_py(SoError::NumericalInstability(format!(
            "failed to serialize EvidenceReport: {e}"
        )))
    })?;
    let py_obj = json_value_to_py(py, &val)?;
    py_obj.cast_into::<PyDict>().map_err(|_| {
        so_err_to_py(SoError::NumericalInstability(
            "serialized EvidenceReport did not produce a JSON object".to_owned(),
        ))
    })
}

fn vcov_str(vcov: InferenceVcov) -> &'static str {
    match vcov {
        InferenceVcov::Hc0 => "hc0",
        InferenceVcov::Cr0 => "cr0",
        InferenceVcov::TwoWayCluster => "two_way_cluster",
        InferenceVcov::Hac(_) => "hac",
        InferenceVcov::DriscollKraay(_) => "driscoll_kraay",
    }
}

fn status_str(status: InferenceStatus) -> &'static str {
    match status {
        InferenceStatus::Ok => "ok",
        InferenceStatus::Degenerate => "degenerate",
        InferenceStatus::UnstableDenominator => "unstable_denominator",
    }
}

/// Zero-copy holder for a strict non-missing 1D `i64` input (borrowed contiguous `int64`
/// NumPy buffer or owned fallback via [`extract_strict_i64_vec`]).
enum Array1StrictI64<'py> {
    Borrowed(PyReadonlyArray1<'py, i64>),
    Owned(Vec<i64>),
}

impl<'py> Array1StrictI64<'py> {
    fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        reject_numpy_masked(obj, name)?;
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i64>>() {
            if arr.as_slice().is_ok() {
                return Ok(Self::Borrowed(arr));
            }
            return Ok(Self::Owned(arr.as_array().iter().copied().collect()));
        }
        extract_strict_i64_vec(obj, name).map(Self::Owned)
    }

    fn as_slice(&self) -> PyResult<&[i64]> {
        match self {
            Self::Borrowed(arr) => arr.as_slice().map_err(|e| {
                so_err_to_py(SoError::InvalidInput(format!(
                    "non-contiguous 1D i64 array: {e}"
                )))
            }),
            Self::Owned(v) => Ok(v.as_slice()),
        }
    }
}

/// Extract a non-missing 1D `Vec<i64>` strictly rejecting masked arrays, booleans, floats,
/// strings, `None`, `NaN`, scalars, and multi-dimensional arrays.
fn extract_strict_i64_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i64>> {
    reject_numpy_masked(obj, name)?;
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBool>() {
        return Err(so_err_to_py(SoError::InvalidInput(format!(
            "{name} must be a 1D non-missing integer sequence or array"
        ))));
    }
    let target = if obj.hasattr("to_numpy")? && !obj.is_instance_of::<PyString>() {
        obj.call_method0("to_numpy")?
    } else {
        obj.clone()
    };
    reject_numpy_masked(&target, name)?;

    if target.extract::<PyReadonlyArray1<'_, bool>>().is_ok() {
        return Err(so_err_to_py(SoError::InvalidInput(format!(
            "{name} must contain integers, not booleans"
        ))));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i64>>() {
        return Ok(arr.as_slice().map_or_else(
            |_| arr.as_array().iter().copied().collect(),
            <[i64]>::to_vec,
        ));
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i32>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i16>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, i8>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, u32>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, u16>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, u8>>() {
        return Ok(arr.as_array().iter().map(|&v| i64::from(v)).collect());
    }
    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, u64>>() {
        return arr
            .as_array()
            .iter()
            .enumerate()
            .map(|(idx, &v)| {
                i64::try_from(v).map_err(|_| {
                    so_err_to_py(SoError::InvalidInput(format!(
                        "{name}[{idx}] unsigned integer {v} exceeds i64::MAX"
                    )))
                })
            })
            .collect();
    }
    if target.extract::<PyReadonlyArray1<'_, f64>>().is_ok()
        || target.extract::<PyReadonlyArray1<'_, f32>>().is_ok()
    {
        return Err(so_err_to_py(SoError::InvalidInput(format!(
            "{name} must contain lossless non-missing integers, not floating-point values"
        ))));
    }

    let iter = target.try_iter().map_err(|_| {
        so_err_to_py(SoError::InvalidInput(format!(
            "{name} must be a 1D non-missing integer sequence or array"
        )))
    })?;
    let mut out = Vec::new();
    for (idx, item_res) in iter.enumerate() {
        let item = item_res?;
        reject_numpy_masked(&item, name)?;
        if item.is_none() {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name}[{idx}] is missing (None)"
            ))));
        }
        if item.is_instance_of::<PyBool>() {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name}[{idx}] must be an integer, not bool"
            ))));
        }
        if item.is_instance_of::<PyFloat>() {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name}[{idx}] must be an integer, not float"
            ))));
        }
        if item.is_instance_of::<PyInt>() {
            let v = item.extract::<i64>().map_err(|_| {
                so_err_to_py(SoError::InvalidInput(format!(
                    "{name}[{idx}] integer value out of i64 range"
                )))
            })?;
            out.push(v);
            continue;
        }
        let ty_name = item
            .get_type()
            .name()
            .map(|s| s.to_string())
            .unwrap_or_default();
        if ty_name.starts_with("int") || ty_name.starts_with("uint") {
            let v = item.extract::<i64>().map_err(|_| {
                so_err_to_py(SoError::InvalidInput(format!(
                    "{name}[{idx}] integer value out of i64 range"
                )))
            })?;
            out.push(v);
        } else {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name}[{idx}] must be a non-missing integer, got {ty_name}"
            ))));
        }
    }
    Ok(out)
}

/// Extract a non-missing 1D `Vec<bool>` strictly rejecting masked arrays, integers, floats,
/// strings, and `None`.
fn extract_strict_bool_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<bool>> {
    reject_numpy_masked(obj, name)?;
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBool>() {
        return Err(so_err_to_py(SoError::InvalidInput(format!(
            "{name} must be a 1D non-missing boolean sequence or array"
        ))));
    }
    let target = if obj.hasattr("to_numpy")? && !obj.is_instance_of::<PyString>() {
        obj.call_method0("to_numpy")?
    } else {
        obj.clone()
    };
    reject_numpy_masked(&target, name)?;

    if let Ok(arr) = target.extract::<PyReadonlyArray1<'_, bool>>() {
        return Ok(arr.as_slice().map_or_else(
            |_| arr.as_array().iter().copied().collect(),
            <[bool]>::to_vec,
        ));
    }
    if target.extract::<PyReadonlyArray1<'_, i64>>().is_ok()
        || target.extract::<PyReadonlyArray1<'_, i32>>().is_ok()
        || target.extract::<PyReadonlyArray1<'_, f64>>().is_ok()
        || target.extract::<PyReadonlyArray1<'_, f32>>().is_ok()
    {
        return Err(so_err_to_py(SoError::InvalidInput(format!(
            "{name} must contain strict booleans (dtype=bool), not numeric values"
        ))));
    }

    let iter = target.try_iter().map_err(|_| {
        so_err_to_py(SoError::InvalidInput(format!(
            "{name} must be a 1D non-missing boolean sequence or array"
        )))
    })?;
    let mut out = Vec::new();
    for (idx, item_res) in iter.enumerate() {
        let item = item_res?;
        reject_numpy_masked(&item, name)?;
        if item.is_none() {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name}[{idx}] is missing (None)"
            ))));
        }
        if item.is_instance_of::<PyBool>() {
            out.push(item.extract::<bool>()?);
            continue;
        }
        let ty_name = item
            .get_type()
            .name()
            .map(|s| s.to_string())
            .unwrap_or_default();
        if ty_name == "bool" || ty_name == "bool_" {
            out.push(item.extract::<bool>()?);
        } else {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name}[{idx}] must be a non-missing bool, got {ty_name}"
            ))));
        }
    }
    Ok(out)
}

/// Extract a non-boolean scalar float constant from a Python object, returning `Ok(None)`
/// for unsupported non-numeric types (so Python operator dunders return `NotImplemented`)
/// and rejecting NumPy masked scalars explicitly.
fn extract_scalar_const_opt(obj: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    reject_numpy_masked(obj, "scalar")?;
    if obj.is_instance_of::<PyBool>() {
        return Ok(None);
    }
    if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
        return Ok(Some(obj.extract::<f64>()?));
    }
    let ty_name = obj
        .get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_default();
    if ty_name == "bool_" {
        return Ok(None);
    }
    if (ty_name.starts_with("float") || ty_name.starts_with("int") || ty_name.starts_with("uint"))
        && let Ok(v) = obj.extract::<f64>()
    {
        return Ok(Some(v));
    }
    Ok(None)
}

/// Extract a required scalar float constant rejecting `bool`, `np.bool_`, `MaskedConstant`,
/// `None`, and non-numeric types explicitly.
fn extract_strict_scalar_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    reject_numpy_masked(obj, name)?;
    extract_scalar_const_opt(obj)?.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{name} must be a numeric float or int, not bool or non-numeric"
        ))
    })
}

/// Extract a required non-negative 0-based integer index rejecting `bool`, `np.bool_`,
/// floats, `MaskedConstant`, `None`, and negative integers.
fn extract_strict_nonneg_usize(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    reject_numpy_masked(obj, name)?;
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, not bool"
        )));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, not float"
        )));
    }
    if obj.is_instance_of::<PyInt>() {
        let raw = obj.extract::<isize>().map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} integer value out of range"
            )))
        })?;
        return usize::try_from(raw).map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} must be a non-negative 0-based integer, got {raw}"
            )))
        });
    }
    let ty_name = obj
        .get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_default();
    if ty_name == "bool_" {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, not bool_"
        )));
    }
    if ty_name.starts_with("int") || ty_name.starts_with("uint") {
        let raw = obj.extract::<isize>().map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} integer value out of range"
            )))
        })?;
        return usize::try_from(raw).map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} must be a non-negative 0-based integer, got {raw}"
            )))
        });
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a non-negative integer, got {ty_name}"
    )))
}

/// Extract a required non-negative `u64` integer rejecting `bool`, `np.bool_`, floats,
/// `MaskedConstant`, `None`, negative integers, and values exceeding `u64::MAX`.
fn extract_strict_nonneg_u64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<u64> {
    reject_numpy_masked(obj, name)?;
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, not bool"
        )));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, not float"
        )));
    }
    if obj.is_instance_of::<PyInt>() {
        let raw = obj.extract::<i128>().map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} integer value out of u64 range"
            )))
        })?;
        return u64::try_from(raw).map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} must be a non-negative u64 integer, got {raw}"
            )))
        });
    }
    let ty_name = obj
        .get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_default();
    if ty_name == "bool_" {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a non-negative integer, not bool_"
        )));
    }
    if ty_name.starts_with("int") || ty_name.starts_with("uint") {
        let raw = obj.extract::<i128>().map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} integer value out of u64 range"
            )))
        })?;
        return u64::try_from(raw).map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} must be a non-negative u64 integer, got {raw}"
            )))
        });
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a non-negative integer, got {ty_name}"
    )))
}

/// Strict `f64` PyO3 parameter extractor that rejects `bool`, `np.bool_`, `None`, and
/// `MaskedConstant` while accepting Python `float`/`int` and NumPy numeric scalars.
#[derive(Clone, Copy)]
struct StrictF64(f64);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictF64 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        extract_strict_scalar_f64(&obj, "numeric parameter").map(Self)
    }
}

#[derive(Clone, Copy)]
struct StrictUsize(usize);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictUsize {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        extract_strict_nonneg_usize(&obj, "integer parameter").map(Self)
    }
}

#[derive(Clone, Copy)]
struct StrictU64(u64);

impl<'a, 'py> FromPyObject<'a, 'py> for StrictU64 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        extract_strict_nonneg_u64(&obj, "seed").map(Self)
    }
}

fn is_py_or_np_bool(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyBool>()
        || obj
            .get_type()
            .name()
            .is_ok_and(|n| n == "bool" || n == "bool_")
}

/// Return `true` if `obj` is a `numpy.ndarray` or any Python subclass thereof (e.g. `np.memmap`).
fn is_numpy_ndarray(obj: &Bound<'_, PyAny>) -> bool {
    let ty = obj.get_type();
    if let Ok(name) = ty.name() {
        if name == "ndarray" {
            return true;
        }
        if name == "list"
            || name == "tuple"
            || name == "int"
            || name == "float"
            || name == "bool"
            || name == "str"
            || name == "bytes"
            || name == "dict"
            || name == "set"
            || name == "frozenset"
            || name == "NoneType"
        {
            return false;
        }
    }
    if let Ok(mro) = ty.getattr("__mro__")
        && let Ok(iter) = mro.try_iter()
    {
        for base in iter.flatten() {
            if let Ok(bname) = base.getattr("__name__").and_then(|n| n.extract::<String>())
                && bname == "ndarray"
            {
                return true;
            }
        }
    }
    false
}

/// Validate a single Python/NumPy scalar inside a numeric sequence, rejecting masked scalars,
/// booleans, and integers whose magnitude exceeds lossless IEEE-754 `f64` integer range ±2^53.
fn validate_py_numeric_scalar(elem: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    reject_numpy_masked(elem, name)?;
    if is_py_or_np_bool(elem) {
        return Err(so_err_to_py(SoError::InvalidInput(format!(
            "{name} must contain numeric values, not booleans"
        ))));
    }
    let check_int = elem.is_instance_of::<PyInt>()
        || elem
            .get_type()
            .name()
            .is_ok_and(|n| n == "int64" || n == "uint64");
    if check_int {
        let v = elem.extract::<i128>().map_err(|_| {
            so_err_to_py(SoError::InvalidInput(format!(
                "{name} integer value exceeds lossless f64 integer range ±2^53"
            )))
        })?;
        if v.unsigned_abs() > (MAX_EXACT_F64_INT as u128) {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name} integer value {v} exceeds lossless f64 integer range ±2^53"
            ))));
        }
    }
    Ok(())
}

/// Fast-path strict 1D `float64` extraction borrowing contiguous NumPy `float64` arrays
/// zero-copy in O(1) without Python `dtype` attribute lookups, while delegating all non-`f64`
/// inputs to [`validate_numeric_py_input`] + [`Array1F64::extract`] for identical validation.
fn extract_strict_1d_f64<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Array1F64<'py>> {
    reject_numpy_masked(obj, name)?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        if arr.as_slice().is_ok() {
            return Ok(Array1F64::Borrowed(arr));
        }
        return Ok(Array1F64::Owned(arr.as_array().iter().copied().collect()));
    }
    validate_numeric_py_input(obj, name)?;
    Array1F64::extract(obj)
}

/// Reject masked arrays, boolean 1D/2D inputs, and lossy 64-bit integers exceeding ±2^53
/// before delegating to `Array1F64` / `Array2F64`.
///
/// Ordinary dense floating-point or sub-64-bit integer `numpy.ndarray` objects exit in O(1)
/// without iterating elements in Python.
fn validate_numeric_py_input(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    reject_numpy_masked(obj, name)?;
    if is_numpy_ndarray(obj)
        && let Ok(dtype) = obj.getattr("dtype")
        && let Ok(kind) = dtype.getattr("kind")
        && let Ok(s) = kind.extract::<String>()
    {
        if s == "b" {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "{name} must be a numeric array, not boolean"
            ))));
        }
        if s == "f" {
            return Ok(());
        }
        if s == "i" || s == "u" {
            let itemsize = dtype
                .getattr("itemsize")
                .and_then(|v| v.extract::<usize>())
                .unwrap_or(8);
            if itemsize < 8 {
                return Ok(());
            }
            if s == "i"
                && let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, i64>>()
            {
                for (idx, &v) in arr.as_array().iter().enumerate() {
                    if v.unsigned_abs() > (MAX_EXACT_F64_INT as u64) {
                        return Err(so_err_to_py(SoError::InvalidInput(format!(
                            "{name}[{idx}] integer value {v} exceeds lossless f64 integer range ±2^53"
                        ))));
                    }
                }
                return Ok(());
            }
            if s == "u"
                && let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, u64>>()
            {
                for (idx, &v) in arr.as_array().iter().enumerate() {
                    if v > (MAX_EXACT_F64_INT as u64) {
                        return Err(so_err_to_py(SoError::InvalidInput(format!(
                            "{name}[{idx}] unsigned integer value {v} exceeds lossless f64 integer range ±2^53"
                        ))));
                    }
                }
                return Ok(());
            }
        }
    }
    if obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok() {
        return Err(so_err_to_py(SoError::InvalidInput(format!(
            "{name} must be a numeric array, not boolean"
        ))));
    }
    if let Ok(iter) = obj.try_iter() {
        for item in iter {
            let elem = item?;
            validate_py_numeric_scalar(&elem, name)?;
            if !elem.is_instance_of::<PyString>()
                && !elem.is_instance_of::<PyBytes>()
                && let Ok(inner_iter) = elem.try_iter()
            {
                for sub in inner_iter {
                    let sub_elem = sub?;
                    validate_py_numeric_scalar(&sub_elem, name)?;
                }
            }
        }
    }
    Ok(())
}

/// Slice every column of `table` according to `indices` (which may reorder or subset rows).
fn slice_table_rows(table: &Table, indices: &[usize]) -> SoResult<Table> {
    let nrows = table.nrows();
    for &idx in indices {
        if idx >= nrows {
            return Err(SoError::InvalidInput(format!(
                "row subset index {idx} out of bounds for table with {nrows} row(s)"
            )));
        }
    }
    let mut out = Table::new();
    for (name, col) in table.as_view().iter() {
        let sliced = match col {
            ColumnView::F64(s) => OwnedColumn::F64(indices.iter().map(|&i| s[i]).collect()),
            ColumnView::I64(s) => OwnedColumn::I64(indices.iter().map(|&i| s[i]).collect()),
            ColumnView::Bool(s) => OwnedColumn::Bool(indices.iter().map(|&i| s[i]).collect()),
            ColumnView::Categorical { codes, levels } => OwnedColumn::Categorical {
                codes: indices.iter().map(|&i| codes[i]).collect(),
                levels: levels.to_vec(),
            },
        };
        out.insert(name.to_owned(), sliced)?;
    }
    Ok(out)
}

fn require_i64_column<'a>(table: &'a Table, col_name: &str, role: &str) -> SoResult<&'a [i64]> {
    let view = table.as_view();
    let col = view.column(col_name)?;
    match col {
        ColumnView::I64(ids) => Ok(ids),
        other => Err(SoError::InvalidInput(format!(
            "{role} column `{col_name}` must be a non-missing integer column (i64), got {}",
            other.dtype_name()
        ))),
    }
}

fn require_bool_column<'a>(table: &'a Table, col_name: &str) -> SoResult<&'a [bool]> {
    let view = table.as_view();
    let col = view.column(col_name)?;
    match col {
        ColumnView::Bool(mask) => Ok(mask),
        other => Err(SoError::InvalidInput(format!(
            "where column `{col_name}` must be a non-missing boolean column, got {}",
            other.dtype_name()
        ))),
    }
}

fn collect_arith_vars<'a>(expr: &'a ArithExpr, out: &mut Vec<&'a str>) {
    match expr {
        ArithExpr::Var(name) => out.push(name.as_str()),
        ArithExpr::Literal(_) => {}
        ArithExpr::Unary { expr, .. } => collect_arith_vars(expr, out),
        ArithExpr::Binary { lhs, rhs, .. } => {
            collect_arith_vars(lhs, out);
            collect_arith_vars(rhs, out);
        }
    }
}

fn collect_factor_vars<'a>(factor: &'a Factor, out: &mut Vec<&'a str>) {
    match factor {
        Factor::Var(v)
        | Factor::Categorical { var: v, .. }
        | Factor::Lag { var: v, .. }
        | Factor::Diff { var: v, .. } => out.push(v.as_str()),
        Factor::Dot => {}
        Factor::Indicator(spec) => {
            out.push(spec.factor_var.as_str());
            if let Some(v) = &spec.interact_var {
                out.push(v.as_str());
            }
        }
        Factor::SunAb(spec) => {
            out.push(spec.cohort_var.as_str());
            out.push(spec.period_var.as_str());
        }
        Factor::Identity(e)
        | Factor::Log(e)
        | Factor::Exp(e)
        | Factor::Sqrt(e)
        | Factor::Abs(e)
        | Factor::Center(e)
        | Factor::Scale(e)
        | Factor::Poly { expr: e, .. }
        | Factor::BSpline { expr: e, .. }
        | Factor::NaturalSpline { expr: e, .. } => collect_arith_vars(e, out),
    }
}

fn validate_formula_table_lossless_i64(formula: &str, table: &Table) -> SoResult<()> {
    let Ok(parsed) = Formula::parse(formula) else {
        return Ok(());
    };
    let mut vars: Vec<&str> = Vec::new();
    if let Some(lhs) = &parsed.lhs {
        collect_factor_vars(lhs, &mut vars);
    }
    for term in &parsed.terms {
        for factor in &term.factors {
            collect_factor_vars(factor, &mut vars);
        }
    }
    for offset in &parsed.offsets {
        collect_arith_vars(offset, &mut vars);
    }
    for fe in &parsed.fe_terms {
        for var in &fe.vars {
            vars.push(var.as_str());
        }
    }
    if let Some(iv) = &parsed.iv {
        for term in iv.endog.iter().chain(iv.instruments.iter()) {
            for factor in &term.factors {
                collect_factor_vars(factor, &mut vars);
            }
        }
    }
    for re in &parsed.random_effects {
        for term in &re.terms {
            for factor in &term.factors {
                collect_factor_vars(factor, &mut vars);
            }
        }
        for var in &re.group_vars {
            vars.push(var.as_str());
        }
    }
    let view = table.as_view();
    for col_name in vars {
        if let Ok(ColumnView::I64(vals)) = view.column(col_name) {
            for (idx, &v) in vals.iter().enumerate() {
                if v.unsigned_abs() > (MAX_EXACT_F64_INT as u64) {
                    return Err(SoError::InvalidInput(format!(
                        "column `{col_name}` integer value {v} at row {idx} exceeds lossless f64 integer range ±2^53"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn validate_numeric_table_column(table: &Table, col_name: &str) -> SoResult<()> {
    let view = table.as_view();
    let col = view.column(col_name)?;
    match col {
        ColumnView::F64(_) => Ok(()),
        ColumnView::I64(vals) => {
            for (idx, &v) in vals.iter().enumerate() {
                if v.unsigned_abs() > (MAX_EXACT_F64_INT as u64) {
                    return Err(SoError::InvalidInput(format!(
                        "column `{col_name}` integer value {v} at row {idx} exceeds lossless f64 integer range ±2^53"
                    )));
                }
            }
            Ok(())
        }
        other => Err(SoError::InvalidInput(format!(
            "column `{col_name}` must be numeric (f64 or lossless i64), got {}",
            other.dtype_name()
        ))),
    }
}

fn extract_numeric_column(table: &Table, col_name: &str) -> SoResult<Vec<f64>> {
    let view = table.as_view();
    let col = view.column(col_name)?;
    match col {
        ColumnView::F64(vals) => Ok(vals.to_vec()),
        ColumnView::I64(vals) => {
            let mut out = Vec::with_capacity(vals.len());
            for (idx, &v) in vals.iter().enumerate() {
                if v.unsigned_abs() > (MAX_EXACT_F64_INT as u64) {
                    return Err(SoError::InvalidInput(format!(
                        "column `{col_name}` integer value {v} at row {idx} exceeds lossless f64 integer range ±2^53"
                    )));
                }
                out.push(v as f64);
            }
            Ok(out)
        }
        other => Err(SoError::InvalidInput(format!(
            "column `{col_name}` must be numeric (f64 or lossless i64), got {}",
            other.dtype_name()
        ))),
    }
}

/// Optional `where` clause parsed under the GIL before entering `py.detach`.
enum WhereSpec {
    None,
    Column(String),
    Mask(Vec<bool>),
}

fn parse_where_spec(where_obj: Option<&Bound<'_, PyAny>>) -> PyResult<WhereSpec> {
    let Some(obj) = where_obj else {
        return Ok(WhereSpec::None);
    };
    if obj.is_none() {
        return Ok(WhereSpec::None);
    }
    if let Ok(col) = obj.extract::<String>() {
        return Ok(WhereSpec::Column(col));
    }
    let mask = extract_strict_bool_vec(obj, "where")?;
    Ok(WhereSpec::Mask(mask))
}

/// Apply `row_subset` (if any), verify `unit_col` IDs against `rows`, and apply `where_spec`
/// (re-verifying IDs on the filtered table) purely in Rust without holding the GIL, returning
/// `(active_rows, active_table, kept_local_indices)` where `kept_local_indices` is `Some` when
/// `where_spec` filtered `base_table`.
fn prepare_verified_table_with_indices(
    rows: &Rows,
    raw_table: Table,
    row_subset: Option<&[usize]>,
    unit_col: &str,
    where_spec: &WhereSpec,
) -> SoResult<(Rows, Table, Option<Vec<usize>>)> {
    let base_table = match row_subset {
        Some(indices) => slice_table_rows(&raw_table, indices)?,
        None => raw_table,
    };
    rows.verify_table_ids(&base_table.as_view(), unit_col)?;

    let mask_owned: Option<Vec<bool>> = match where_spec {
        WhereSpec::None => None,
        WhereSpec::Column(col_name) => Some(require_bool_column(&base_table, col_name)?.to_vec()),
        WhereSpec::Mask(mask) => Some(mask.clone()),
    };

    if let Some(mask) = mask_owned {
        let filtered_rows = rows.filter(&mask)?;
        let kept_local: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &keep)| keep.then_some(i))
            .collect();
        let filtered_table = slice_table_rows(&base_table, &kept_local)?;
        filtered_rows.verify_table_ids(&filtered_table.as_view(), unit_col)?;
        Ok((filtered_rows, filtered_table, Some(kept_local)))
    } else {
        Ok((rows.clone(), base_table, None))
    }
}

/// Apply `row_subset` (if any), verify `unit_col` IDs against `rows`, and apply `where_spec`
/// (re-verifying IDs on the filtered table) purely in Rust without holding the GIL.
fn prepare_verified_table(
    rows: &Rows,
    raw_table: Table,
    row_subset: Option<&[usize]>,
    unit_col: &str,
    where_spec: &WhereSpec,
) -> SoResult<(Rows, Table)> {
    let (active_rows, active_table, _) =
        prepare_verified_table_with_indices(rows, raw_table, row_subset, unit_col, where_spec)?;
    Ok((active_rows, active_table))
}

// ============================================================================
// Typed Python result classes (zero recomputation of Rust fields)
// ============================================================================

/// Pointwise two-sided normal confidence interval returned by `Estimate.infer`.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "ConfInt",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyConfInt {
    inner: ConfInt,
}

#[pymethods]
impl PyConfInt {
    #[getter]
    fn lower(&self) -> f64 {
        self.inner.lower
    }

    #[getter]
    fn upper(&self) -> f64 {
        self.inner.upper
    }

    #[getter]
    fn level(&self) -> f64 {
        self.inner.level
    }

    fn as_tuple(&self) -> (f64, f64) {
        (self.inner.lower, self.inner.upper)
    }

    fn __repr__(&self) -> String {
        format!(
            "ConfInt(lower={:?}, upper={:?}, level={:?})",
            self.inner.lower, self.inner.upper, self.inner.level
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Stability diagnostic for a single deduplicated random denominator under `(vcov, alpha)`.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "DenominatorCheck",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyDenominatorCheck {
    inner: DenominatorCheck,
}

#[pymethods]
impl PyDenominatorCheck {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    #[getter]
    fn stable(&self) -> bool {
        self.inner.stable
    }

    fn __repr__(&self) -> String {
        format!(
            "DenominatorCheck(label={:?}, value={:?}, std_error={:?}, threshold={:?}, stable={})",
            self.inner.label,
            self.inner.value,
            self.inner.std_error,
            self.inner.threshold,
            self.inner.stable
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Immutable provenance metadata for a participating leaf estimator.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "LeafInfo",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyLeafInfo {
    inner: LeafInfo,
}

#[pymethods]
impl PyLeafInfo {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn selected_count(&self) -> usize {
        self.inner.selected_count
    }

    #[getter]
    fn centering_residual(&self) -> f64 {
        self.inner.centering_residual
    }

    #[getter]
    fn relative_centering_residual(&self) -> Option<f64> {
        self.inner.relative_centering_residual
    }

    #[getter]
    fn all_zero_contributions(&self) -> bool {
        self.inner.all_zero_contributions
    }

    #[getter]
    fn active_clusters(&self) -> Option<usize> {
        self.inner.active_clusters
    }

    #[getter]
    fn cr0_restriction_reason(&self) -> Option<&str> {
        self.inner
            .cr0_restriction
            .as_ref()
            .map(|r| r.reason.as_str())
    }

    #[getter]
    fn cr0_restriction_kind(&self) -> Option<&'static str> {
        self.inner.cr0_restriction.as_ref().map(|r| match r.kind {
            Cr0RestrictionKind::InsufficientIndependentClusters { .. } => {
                "insufficient_independent_clusters"
            }
            Cr0RestrictionKind::NumericalUncertainty => "numerical_uncertainty",
        })
    }

    #[getter]
    fn cr0_effective_clusters(&self) -> Option<usize> {
        self.inner
            .cr0_restriction
            .as_ref()
            .and_then(|r| r.effective_clusters())
    }

    #[getter]
    fn active_second_clusters(&self) -> Option<usize> {
        self.inner.active_second_clusters
    }

    #[getter]
    fn second_cr0_restriction_reason(&self) -> Option<&str> {
        self.inner
            .second_cr0_restriction
            .as_ref()
            .map(|r| r.reason.as_str())
    }

    #[getter]
    fn second_cr0_restriction_kind(&self) -> Option<&'static str> {
        self.inner
            .second_cr0_restriction
            .as_ref()
            .map(|r| match r.kind {
                Cr0RestrictionKind::InsufficientIndependentClusters { .. } => {
                    "insufficient_independent_clusters"
                }
                Cr0RestrictionKind::NumericalUncertainty => "numerical_uncertainty",
            })
    }

    #[getter]
    fn second_cr0_effective_clusters(&self) -> Option<usize> {
        self.inner
            .second_cr0_restriction
            .as_ref()
            .and_then(|r| r.effective_clusters())
    }

    fn __repr__(&self) -> String {
        format!(
            "LeafInfo(label={:?}, selected_count={}, active_clusters={:?})",
            self.inner.label, self.inner.selected_count, self.inner.active_clusters
        )
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

/// Pointwise first-order asymptotic normal inference result.
///
/// Forwards all native fields verbatim without recomputing `statistic`, `p_value`,
/// `conf_int`, or `diagnostics`. Absent fields are `None` (never `NaN`).
#[pyclass(frozen, name = "Inference", module = "statoxide.infer")]
struct PyInference {
    inner: Inference,
}

#[pymethods]
impl PyInference {
    #[getter]
    fn estimate(&self) -> f64 {
        self.inner.estimate
    }

    #[getter]
    fn std_error(&self) -> Option<f64> {
        self.inner.std_error
    }

    #[getter]
    fn conf_int(&self) -> Option<PyConfInt> {
        self.inner.conf_int.map(|inner| PyConfInt { inner })
    }

    #[getter]
    fn half_width(&self) -> Option<f64> {
        self.inner.half_width
    }

    #[getter]
    fn ci_resolution_loss(&self) -> bool {
        self.inner.ci_resolution_loss
    }

    #[getter]
    fn statistic(&self) -> Option<f64> {
        self.inner.statistic
    }

    #[getter]
    fn p_value(&self) -> Option<f64> {
        self.inner.p_value
    }

    #[getter]
    fn log_p_value(&self) -> Option<f64> {
        self.inner.log_p_value
    }

    #[getter]
    fn p_value_underflow(&self) -> bool {
        self.inner.p_value_underflow
    }

    #[getter]
    fn status(&self) -> &'static str {
        status_str(self.inner.status)
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn null(&self) -> f64 {
        self.inner.null
    }

    #[getter]
    fn vcov(&self) -> &'static str {
        vcov_str(self.inner.vcov)
    }

    #[getter]
    fn reference_law(&self) -> &'static str {
        self.inner.reference_law
    }

    #[getter]
    fn denominator_checks(&self) -> Vec<PyDenominatorCheck> {
        self.inner
            .denominator_checks
            .iter()
            .cloned()
            .map(|inner| PyDenominatorCheck { inner })
            .collect()
    }

    #[getter]
    fn diagnostics(&self) -> Vec<String> {
        self.inner.diagnostics.clone()
    }

    /// Return a detached Python dictionary containing the exact raw inference fields.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("estimate", self.inner.estimate)?;
        out.set_item("std_error", self.inner.std_error)?;
        match self.inner.conf_int {
            Some(ci) => {
                let ci_dict = PyDict::new(py);
                ci_dict.set_item("lower", ci.lower)?;
                ci_dict.set_item("upper", ci.upper)?;
                ci_dict.set_item("level", ci.level)?;
                out.set_item("conf_int", ci_dict)?;
            }
            None => out.set_item("conf_int", py.None())?,
        }
        out.set_item("half_width", self.inner.half_width)?;
        out.set_item("ci_resolution_loss", self.inner.ci_resolution_loss)?;
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("log_p_value", self.inner.log_p_value)?;
        out.set_item("p_value_underflow", self.inner.p_value_underflow)?;
        out.set_item("status", status_str(self.inner.status))?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("null", self.inner.null)?;
        out.set_item("vcov", vcov_str(self.inner.vcov))?;
        out.set_item("reference_law", self.inner.reference_law)?;
        out.set_item("denominator_checks", self.denominator_checks())?;
        out.set_item("diagnostics", self.inner.diagnostics.clone())?;
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!(
            "Inference(status={:?}, estimate={:?}, std_error={:?}, vcov={:?}, alpha={:?}, null={:?})",
            status_str(self.inner.status),
            self.inner.estimate,
            self.inner.std_error,
            vcov_str(self.inner.vcov),
            self.inner.alpha,
            self.inner.null
        )
    }
}

/// Structured audit trail produced by `Estimate.explain` without refitting or exposing raw IDs.
#[pyclass(frozen, name = "Explanation", module = "statoxide.infer")]
struct PyExplanation {
    inner: Explanation,
}

#[pymethods]
impl PyExplanation {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn estimate(&self) -> f64 {
        self.inner.estimate
    }

    #[getter]
    fn vcov(&self) -> &'static str {
        vcov_str(self.inner.vcov)
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn null(&self) -> f64 {
        self.inner.null
    }

    #[getter]
    fn leaves(&self) -> Vec<PyLeafInfo> {
        self.inner
            .leaves
            .iter()
            .cloned()
            .map(|inner| PyLeafInfo { inner })
            .collect()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.n_root
    }

    #[getter]
    fn union_support_len(&self) -> usize {
        self.inner.union_support_len
    }

    #[getter]
    fn union_active_clusters(&self) -> Option<usize> {
        self.inner.union_active_clusters
    }

    #[getter]
    fn correction_policy(&self) -> &'static str {
        self.inner.correction_policy
    }

    #[getter]
    fn reference_law(&self) -> &'static str {
        self.inner.reference_law
    }

    #[getter]
    fn denominator_checks(&self) -> Vec<PyDenominatorCheck> {
        self.inner
            .denominator_checks
            .iter()
            .cloned()
            .map(|inner| PyDenominatorCheck { inner })
            .collect()
    }

    #[getter]
    fn checked_inputs(&self) -> Vec<String> {
        self.inner.checked_inputs.clone()
    }

    #[getter]
    fn assumptions(&self) -> Vec<String> {
        self.inner.assumptions.clone()
    }

    #[getter]
    fn diagnostics(&self) -> Vec<String> {
        self.inner.diagnostics.clone()
    }

    /// Return a detached Python dictionary containing the exact audit fields.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("label", &self.inner.label)?;
        out.set_item("estimate", self.inner.estimate)?;
        out.set_item("vcov", vcov_str(self.inner.vcov))?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("null", self.inner.null)?;
        out.set_item("leaves", self.leaves())?;
        out.set_item("n_root", self.inner.n_root)?;
        out.set_item("union_support_len", self.inner.union_support_len)?;
        out.set_item("union_active_clusters", self.inner.union_active_clusters)?;
        out.set_item("correction_policy", self.inner.correction_policy)?;
        out.set_item("reference_law", self.inner.reference_law)?;
        out.set_item("denominator_checks", self.denominator_checks())?;
        out.set_item("checked_inputs", self.inner.checked_inputs.clone())?;
        out.set_item("assumptions", self.inner.assumptions.clone())?;
        out.set_item("diagnostics", self.inner.diagnostics.clone())?;
        Ok(out)
    }

    /// Project this audit trail into a compact, flat JSON-compatible `EvidenceReport` dict
    /// (`schema_version == 1`) with strictly disjoint `verified_checks` and `unverified_assumptions`.
    fn to_evidence_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let rep = py.detach(|| self.inner.to_evidence_report());
        evidence_report_to_pydict(py, &rep)
    }

    fn __repr__(&self) -> String {
        format!(
            "Explanation(label={:?}, estimate={:?}, vcov={:?}, n_leaves={}, union_support_len={})",
            self.inner.label,
            self.inner.estimate,
            vcov_str(self.inner.vcov),
            self.inner.leaves.len(),
            self.inner.union_support_len
        )
    }
}

// ============================================================================
// Core handles: Sample and Estimate
// ============================================================================

/// Root sample or row selection handle carrying private root identity, optional cluster
/// codes, and (for tabular workflows) a retained reference to the Python table owner.
///
/// Extracted [`Estimate`] objects hold purely Rust-owned state and remain valid after
/// dropping both the source table and this `Sample` handle.
#[pyclass(frozen, name = "Sample", module = "statoxide.infer")]
pub(crate) struct PySample {
    root: Sample,
    rows: Rows,
    table_owner: Option<Py<PyAny>>,
    unit_col: Option<String>,
    row_subset: Option<Vec<usize>>,
}

impl PySample {
    pub(crate) fn root_sample(&self) -> PyResult<&Sample> {
        if self.row_subset.is_some() {
            return Err(so_err_to_py(SoError::InvalidInput(
                "survey score export requires a root-frame Sample without row subsetting; use SurveyDesign.subset_domain() for domain subpopulations".to_owned(),
            )));
        }
        Ok(&self.root)
    }
}

fn resolve_attached_table_source<'py>(
    py: Python<'py>,
    table_owner: Option<&Py<PyAny>>,
    unit_col: Option<&str>,
    row_subset: Option<&[usize]>,
    data: Option<&Bound<'py, PyAny>>,
    unit: Option<&str>,
) -> PyResult<(Table, Option<Vec<usize>>, String)> {
    if let Some(df) = data {
        let ucol = unit
            .map(str::to_owned)
            .or_else(|| unit_col.map(str::to_owned))
            .ok_or_else(|| {
                so_err_to_py(SoError::InvalidInput(
                    "table-backed estimation requires a `unit` column name to verify ID alignment against Sample"
                        .to_owned(),
                ))
            })?;
        let table = extract_table(py, df)?;
        Ok((table, None, ucol))
    } else {
        let owner = table_owner.ok_or_else(|| {
            so_err_to_py(SoError::InvalidInput(
                "Sample has no attached table; pass `data=` explicitly or construct with `so.infer.sample(df, unit=...)`"
                    .to_owned(),
            ))
        })?;
        let ucol = unit
            .map(str::to_owned)
            .or_else(|| unit_col.map(str::to_owned))
            .ok_or_else(|| {
                so_err_to_py(SoError::InvalidInput(
                    "Sample has no unit column name; pass `unit=` explicitly".to_owned(),
                ))
            })?;
        let table = extract_table(py, owner.bind(py))?;
        Ok((table, row_subset.map(<[usize]>::to_vec), ucol))
    }
}

impl PySample {
    fn resolve_table_source<'py>(
        &self,
        py: Python<'py>,
        data: Option<&Bound<'py, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<(Table, Option<Vec<usize>>, String)> {
        resolve_attached_table_source(
            py,
            self.table_owner.as_ref(),
            self.unit_col.as_deref(),
            self.row_subset.as_deref(),
            data,
            unit,
        )
    }
}

#[pymethods]
impl PySample {
    /// Create a table-backed `Sample` with unique integer `unit` IDs, optional `cluster` IDs,
    /// optional `second_cluster` IDs (two-way clustering), and optional integer `time` axis column.
    #[staticmethod]
    #[pyo3(signature = (data, unit, cluster = None, *, second_cluster = None, time = None))]
    fn from_table(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        unit: &str,
        cluster: Option<&str>,
        second_cluster: Option<&str>,
        time: Option<&str>,
    ) -> PyResult<Self> {
        sample(py, data, unit, cluster, second_cluster, time)
    }

    /// Create an array-only `Sample` directly from unique integer `unit_ids`, optional
    /// `cluster_ids`, optional `second_cluster_ids`, and optional integer `time_ids`.
    #[staticmethod]
    #[pyo3(signature = (unit_ids, cluster_ids = None, *, second_cluster_ids = None, time_ids = None))]
    fn from_ids(
        py: Python<'_>,
        unit_ids: &Bound<'_, PyAny>,
        cluster_ids: Option<&Bound<'_, PyAny>>,
        second_cluster_ids: Option<&Bound<'_, PyAny>>,
        time_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        sample_from_ids(py, unit_ids, cluster_ids, second_cluster_ids, time_ids)
    }

    /// Attach a second cluster axis to a root `Sample`, returning a fresh `Sample` identity.
    #[pyo3(signature = (second_cluster_ids))]
    fn with_second_cluster(
        &self,
        py: Python<'_>,
        second_cluster_ids: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        if self.row_subset.is_some() || self.rows.len() != self.root.n_units() {
            return Err(so_err_to_py(SoError::InvalidInput(
                "Sample.with_second_cluster must be called on a root Sample before select/filter"
                    .to_owned(),
            )));
        }
        let ids2 = Array1StrictI64::extract(second_cluster_ids, "second_cluster_ids")?;
        let slice2 = ids2.as_slice()?;
        let root_clone = self.root.clone();
        let new_root = py
            .detach(|| root_clone.with_second_cluster(slice2))
            .map_err(so_err_to_py)?;
        let rows = new_root.rows();
        Ok(Self {
            root: new_root,
            rows,
            table_owner: self.table_owner.as_ref().map(|o| o.clone_ref(py)),
            unit_col: self.unit_col.clone(),
            row_subset: None,
        })
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.rows.n_root()
    }

    #[getter]
    fn n_selected(&self) -> usize {
        self.rows.len()
    }

    #[getter]
    fn has_clusters(&self) -> bool {
        self.rows.root_n_clusters().is_some()
    }

    #[getter]
    fn n_clusters(&self) -> Option<usize> {
        self.rows.root_n_clusters()
    }

    #[getter]
    fn has_second_cluster(&self) -> bool {
        self.rows.root_n_second_clusters().is_some()
    }

    #[getter]
    fn n_second_clusters(&self) -> Option<usize> {
        self.rows.root_n_second_clusters()
    }

    #[getter]
    fn n_cluster_intersections(&self) -> Option<usize> {
        self.rows.root_n_cluster_intersections()
    }

    #[getter]
    fn has_time_axis(&self) -> bool {
        self.root.has_time_axis()
    }

    /// Construct a nominal-identity [`ResamplingPlan`] over this `Sample`'s selected rows.
    ///
    /// Supports `scheme` in `("iid", "cluster", "moving_block", "circular_block",
    /// "stationary_block", "panel_moving_block", "panel_circular_block", "panel_stationary_block")`.
    #[pyo3(
        signature = (scheme = "iid", *, n_replicates = StrictUsize(1000), seed = StrictU64(0), block_length = None, avg_block_len = None),
        text_signature = "($self, scheme='iid', *, n_replicates=1000, seed=0, block_length=None, avg_block_len=None)"
    )]
    fn resampling_plan(
        &self,
        py: Python<'_>,
        scheme: &str,
        n_replicates: StrictUsize,
        seed: StrictU64,
        block_length: Option<&Bound<'_, PyAny>>,
        avg_block_len: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyResamplingPlan> {
        let rs_scheme = parse_resampling_scheme(scheme, block_length, avg_block_len)?;
        let plan = py
            .detach(|| match rs_scheme {
                ResamplingScheme::PanelTimeBlock(kind) => {
                    ResamplingPlan::panel_time_block(&self.rows, kind, n_replicates.0, seed.0)
                }
                other => ResamplingPlan::new(&self.rows, other, n_replicates.0, seed.0),
            })
            .map_err(so_err_to_py)?;
        Ok(PyResamplingPlan {
            inner: plan,
            table_owner: self.table_owner.as_ref().map(|o| o.clone_ref(py)),
            unit_col: self.unit_col.clone(),
            row_subset: self.row_subset.clone(),
        })
    }

    fn __len__(&self) -> usize {
        self.rows.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sample(n_root={}, n_selected={}, n_clusters={:?})",
            self.rows.n_root(),
            self.rows.len(),
            self.rows.root_n_clusters()
        )
    }

    /// Derive a row selection by explicit unique root unit `ids` (preserving input order).
    ///
    /// If `data` is supplied, validates `data[unit]` against the selected IDs via
    /// `Rows::verify_table_ids` immediately and attaches `data` as the child's table owner.
    #[pyo3(signature = (ids, *, data = None, unit = None))]
    fn select(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        data: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<Self> {
        let ids_vec = extract_strict_i64_vec(ids, "ids")?;
        let child_rows = py
            .detach(|| self.root.select(&ids_vec))
            .map_err(so_err_to_py)?;

        if let Some(df) = data {
            let ucol = unit
                .map(str::to_owned)
                .or_else(|| self.unit_col.clone())
                .ok_or_else(|| {
                    so_err_to_py(SoError::InvalidInput(
                        "Sample.select(..., data=...) requires a `unit` column name".to_owned(),
                    ))
                })?;
            let table = extract_table(py, df)?;
            py.detach(|| child_rows.verify_table_ids(&table.as_view(), &ucol))
                .map_err(so_err_to_py)?;
            return Ok(Self {
                root: self.root.clone(),
                rows: child_rows,
                table_owner: Some(df.clone().unbind()),
                unit_col: Some(ucol),
                row_subset: None,
            });
        }

        let (child_owner, child_ucol, child_subset) =
            if let (Some(owner), Some(ucol)) = (&self.table_owner, &self.unit_col) {
                let table = extract_table(py, owner.bind(py))?;
                let id_slice = require_i64_column(&table, ucol, "unit").map_err(so_err_to_py)?;
                let mut pos_by_id = HashMap::with_capacity(id_slice.len());
                for (pos, &id) in id_slice.iter().enumerate() {
                    if pos_by_id.insert(id, pos).is_some() {
                        return Err(so_err_to_py(SoError::InvalidInput(format!(
                            "duplicate unit ID {id} detected in attached table column `{ucol}`"
                        ))));
                    }
                }
                let mut positions = Vec::with_capacity(ids_vec.len());
                let mut all_found = true;
                for &id in &ids_vec {
                    if let Some(&pos) = pos_by_id.get(&id) {
                        positions.push(pos);
                    } else {
                        all_found = false;
                        break;
                    }
                }
                if all_found {
                    (
                        Some(owner.clone_ref(py)),
                        Some(ucol.clone()),
                        Some(positions),
                    )
                } else {
                    (None, Some(ucol.clone()), None)
                }
            } else {
                (None, self.unit_col.clone(), None)
            };

        Ok(Self {
            root: self.root.clone(),
            rows: child_rows,
            table_owner: child_owner,
            unit_col: child_ucol,
            row_subset: child_subset,
        })
    }

    /// Filter the current selection by a boolean column name or 1D non-missing boolean mask.
    fn filter(&self, py: Python<'_>, mask: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bool_mask = if let Ok(col_name) = mask.extract::<String>() {
            let (raw_table, subset, ucol) = self.resolve_table_source(py, None, None)?;
            py.detach(|| {
                let base_table = match subset.as_deref() {
                    Some(indices) => slice_table_rows(&raw_table, indices)?,
                    None => raw_table,
                };
                self.rows.verify_table_ids(&base_table.as_view(), &ucol)?;
                Ok::<Vec<bool>, SoError>(require_bool_column(&base_table, &col_name)?.to_vec())
            })
            .map_err(so_err_to_py)?
        } else {
            extract_strict_bool_vec(mask, "mask")?
        };

        let child_rows = py
            .detach(|| self.rows.filter(&bool_mask))
            .map_err(so_err_to_py)?;

        let child_subset = if self.table_owner.is_some() {
            let kept_local: Vec<usize> = bool_mask
                .iter()
                .enumerate()
                .filter_map(|(i, &keep)| keep.then_some(i))
                .collect();
            Some(match &self.row_subset {
                None => kept_local,
                Some(prev) => kept_local.iter().map(|&i| prev[i]).collect(),
            })
        } else {
            None
        };

        Ok(Self {
            root: self.root.clone(),
            rows: child_rows,
            table_owner: self.table_owner.as_ref().map(|o| o.clone_ref(py)),
            unit_col: self.unit_col.clone(),
            row_subset: child_subset,
        })
    }

    /// Fit full-rank OLS via formula and extract the composable [`Estimate`] for `term`.
    ///
    /// Reborrows the table owner (or `data` if supplied), validates ID alignment via
    /// `Rows::verify_table_ids` before fitting, rejects missing values (`MissingPolicy::Raise`)
    /// and unsupported formula features, and runs native OLS with the GIL released.
    #[pyo3(signature = (formula, term, *, data = None, r#where = None, unit = None))]
    fn ols(
        &self,
        py: Python<'_>,
        formula: &str,
        term: &str,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &self.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                validate_formula_table_lossless_i64(formula, &active_table)?;
                OlsModel::estimate_formula(&active_rows, &active_table.as_view(), formula, term)
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit full-rank OLS directly on design matrix `x` and response vector `y` aligned with
    /// this `Sample`'s selected rows, extracting the 0-based `term_index` coefficient.
    #[pyo3(signature = (x, y, term_index))]
    fn ols_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        term_index: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimate> {
        let col_idx = extract_strict_nonneg_usize(term_index, "term_index")?;
        validate_numeric_py_input(x, "x")?;
        validate_numeric_py_input(y, "y")?;
        let x_arr = Array2F64::extract(x)?;
        let y_arr = Array1F64::extract(y)?;
        let x_ref = x_arr.as_mat_ref()?;
        let y_slice = y_arr.as_slice()?;
        let est = py
            .detach(|| OlsModel::estimate(&self.rows, x_ref, y_slice, col_idx))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Compute the sample mean [`Estimate`] of numeric `column` (optionally filtered by
    /// boolean column name or 1D boolean mask `where`).
    #[pyo3(signature = (column, r#where = None, *, data = None, unit = None))]
    fn mean(
        &self,
        py: Python<'_>,
        column: &str,
        r#where: Option<&Bound<'_, PyAny>>,
        data: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &self.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                let vals = extract_numeric_column(&active_table, column)?;
                mean_estimate(&active_rows, &vals)
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Compute the sample mean [`Estimate`] directly from a 1D numeric array `y` aligned with
    /// this `Sample`'s selected rows.
    fn mean_values(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<PyEstimate> {
        let y_arr = extract_strict_1d_f64(y, "y")?;
        let y_slice = y_arr.as_slice()?;
        let est = py
            .detach(|| mean_estimate(&self.rows, y_slice))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit an immutable first-stage full-rank OLS model via Wilkinson-Rogers formula for
    /// downstream multi-stage residual means, predicted means, and generated-regressor OLS.
    #[pyo3(signature = (formula, *, data = None, r#where = None, unit = None))]
    fn fit_ols(
        &self,
        py: Python<'_>,
        formula: &str,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyOlsStage> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let stage = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &self.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                validate_formula_table_lossless_i64(formula, &active_table)?;
                OlsModel::fit_stage_formula(&active_rows, &active_table.as_view(), formula)
            })
            .map_err(so_err_to_py)?;
        Ok(PyOlsStage { inner: stage })
    }

    /// Fit an immutable first-stage full-rank OLS model directly on design matrix `x` and
    /// response vector `y` aligned with this `Sample`'s selected rows.
    #[pyo3(signature = (x, y, label = "ols_stage"))]
    fn fit_ols_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        label: &str,
    ) -> PyResult<PyOlsStage> {
        validate_numeric_py_input(x, "x")?;
        validate_numeric_py_input(y, "y")?;
        let x_arr = Array2F64::extract(x)?;
        let y_arr = Array1F64::extract(y)?;
        let x_ref = x_arr.as_mat_ref()?;
        let y_slice = y_arr.as_slice()?;
        let stage = py
            .detach(|| OlsModel::fit_stage(&self.rows, x_ref, y_slice, label))
            .map_err(so_err_to_py)?;
        Ok(PyOlsStage { inner: stage })
    }

    /// Fit an immutable first-stage unpenalized canonical Bernoulli logistic regression model
    /// via formula for downstream counterfactual standardization and generated-regressor OLS.
    #[pyo3(signature = (formula, *, data = None, r#where = None, unit = None))]
    fn fit_logit(
        &self,
        py: Python<'_>,
        formula: &str,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyLogitStage> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let stage = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &self.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                validate_formula_table_lossless_i64(formula, &active_table)?;
                LogitModel::fit_stage_formula(&active_rows, &active_table.as_view(), formula)
            })
            .map_err(so_err_to_py)?;
        Ok(PyLogitStage { inner: stage })
    }

    /// Fit an immutable first-stage unpenalized canonical Bernoulli logistic regression model
    /// directly on design matrix `x` and binary response vector `y` aligned with this `Sample`.
    #[pyo3(signature = (x, y, label = "logit_stage"))]
    fn fit_logit_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        label: &str,
    ) -> PyResult<PyLogitStage> {
        validate_numeric_py_input(x, "x")?;
        validate_numeric_py_input(y, "y")?;
        let x_arr = Array2F64::extract(x)?;
        let y_arr = Array1F64::extract(y)?;
        let x_ref = x_arr.as_mat_ref()?;
        let y_slice = y_arr.as_slice()?;
        let stage = py
            .detach(|| LogitModel::fit_stage(&self.rows, x_ref, y_slice, label))
            .map_err(so_err_to_py)?;
        Ok(PyLogitStage { inner: stage })
    }

    /// Fit an immutable first-stage unpenalized GLM provider from a formula against this
    /// `Sample`'s table (or explicit `data`).
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full GlmStageConfig formula fitting options"
    )]
    #[pyo3(
        signature = (
            formula,
            *,
            family = "gaussian",
            link = None,
            link_power = None,
            nb_alpha = StrictF64(1.0),
            tweedie_power = StrictF64(1.5),
            offset = None,
            weights = None,
            weight_type = None,
            missing = "raise",
            max_iter = StrictUsize(100),
            tol = StrictF64(1e-9),
            data = None,
            r#where = None,
            unit = None,
        ),
        text_signature = "($self, formula, *, family='gaussian', link=None, link_power=None, nb_alpha=1.0, tweedie_power=1.5, offset=None, weights=None, weight_type=None, missing='raise', max_iter=100, tol=1e-9, data=None, where=None, unit=None)"
    )]
    fn fit_glm(
        &self,
        py: Python<'_>,
        formula: &str,
        family: &str,
        link: Option<&str>,
        link_power: Option<StrictF64>,
        nb_alpha: StrictF64,
        tweedie_power: StrictF64,
        offset: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        weight_type: Option<&str>,
        missing: &str,
        max_iter: StrictUsize,
        tol: StrictF64,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyGlmStage> {
        let fam = parse_glm_family(family, nb_alpha.0, tweedie_power.0)?;
        let lnk = resolve_glm_link(link, link_power.map(|p| p.0))?;
        let off_vec = match offset {
            Some(o) if !o.is_none() => {
                Some(extract_strict_1d_f64(o, "offset")?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let w_vec = match weights {
            Some(w) if !w.is_none() => {
                Some(extract_strict_1d_f64(w, "weights")?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let typed_weights = parse_typed_weights(w_vec, weight_type)?;
        let miss_policy = parse_missing_policy(missing)?;
        let mut cfg = GlmStageConfig::new(fam)
            .with_weights(typed_weights)
            .with_missing(miss_policy);
        if let Some(l) = lnk {
            cfg = cfg.with_link(l);
        }
        if let Some(o) = off_vec {
            cfg = cfg.with_offset(o);
        }
        cfg.irls.max_iter = max_iter.0;
        cfg.irls.tol = tol.0;

        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let stage = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &self.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                validate_formula_table_lossless_i64(formula, &active_table)?;
                GlmModel::fit_stage_formula(&active_rows, &active_table.as_view(), formula, &cfg)
            })
            .map_err(so_err_to_py)?;
        Ok(PyGlmStage { inner: stage })
    }

    /// Fit an immutable first-stage unpenalized GLM provider directly on `(x, y)` aligned with
    /// this `Sample`.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches full GlmStageConfig array fitting options"
    )]
    #[pyo3(
        signature = (
            x,
            y,
            *,
            family = "gaussian",
            link = None,
            link_power = None,
            nb_alpha = StrictF64(1.0),
            tweedie_power = StrictF64(1.5),
            offset = None,
            weights = None,
            weight_type = None,
            missing = "raise",
            max_iter = StrictUsize(100),
            tol = StrictF64(1e-9),
            label = "glm_stage",
        ),
        text_signature = "($self, x, y, *, family='gaussian', link=None, link_power=None, nb_alpha=1.0, tweedie_power=1.5, offset=None, weights=None, weight_type=None, missing='raise', max_iter=100, tol=1e-9, label='glm_stage')"
    )]
    fn fit_glm_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        family: &str,
        link: Option<&str>,
        link_power: Option<StrictF64>,
        nb_alpha: StrictF64,
        tweedie_power: StrictF64,
        offset: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        weight_type: Option<&str>,
        missing: &str,
        max_iter: StrictUsize,
        tol: StrictF64,
        label: &str,
    ) -> PyResult<PyGlmStage> {
        validate_numeric_py_input(x, "x")?;
        validate_numeric_py_input(y, "y")?;
        let x_arr = Array2F64::extract(x)?;
        let y_arr = Array1F64::extract(y)?;
        let fam = parse_glm_family(family, nb_alpha.0, tweedie_power.0)?;
        let lnk = resolve_glm_link(link, link_power.map(|p| p.0))?;
        let off_vec = match offset {
            Some(o) if !o.is_none() => {
                Some(extract_strict_1d_f64(o, "offset")?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let w_vec = match weights {
            Some(w) if !w.is_none() => {
                Some(extract_strict_1d_f64(w, "weights")?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let typed_weights = parse_typed_weights(w_vec, weight_type)?;
        let miss_policy = parse_missing_policy(missing)?;
        let mut cfg = GlmStageConfig::new(fam)
            .with_weights(typed_weights)
            .with_missing(miss_policy);
        if let Some(l) = lnk {
            cfg = cfg.with_link(l);
        }
        if let Some(o) = off_vec {
            cfg = cfg.with_offset(o);
        }
        cfg.irls.max_iter = max_iter.0;
        cfg.irls.tol = tol.0;

        let x_ref = x_arr.as_mat_ref()?;
        let y_slice = y_arr.as_slice()?;
        let stage = py
            .detach(|| GlmModel::fit_stage(&self.rows, x_ref, y_slice, &cfg, label))
            .map_err(so_err_to_py)?;
        Ok(PyGlmStage { inner: stage })
    }

    /// Construct a generic first-stage M-/Z-estimator [`MStage`] on this `Sample` from
    /// converged `params`, per-unit `scores`, and negative score-Jacobian `hessian`.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches MStage::from_scores_and_hessian configuration surface"
    )]
    #[pyo3(
        signature = (
            params,
            scores,
            hessian,
            *,
            unit_hessians = None,
            stationarity_tol = StrictF64(1e-6),
            param_names = None,
            label = "m_stage",
        ),
        text_signature = "($self, params, scores, hessian, *, unit_hessians=None, stationarity_tol=1e-6, param_names=None, label='m_stage')"
    )]
    fn fit_m_stage(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        scores: &Bound<'_, PyAny>,
        hessian: &Bound<'_, PyAny>,
        unit_hessians: Option<&Bound<'_, PyAny>>,
        stationarity_tol: StrictF64,
        param_names: Option<Vec<String>>,
        label: &str,
    ) -> PyResult<PyMStage> {
        PyMStage::from_scores_and_hessian(
            py,
            self,
            params,
            scores,
            hessian,
            unit_hessians,
            stationarity_tol,
            param_names,
            label,
        )
    }

    /// Compute the composable mean residual `mean(table[column] - predicted)` propagating
    /// upstream Stage-1 uncertainty, verifying ID alignment and exact selection match.
    #[pyo3(signature = (predicted, column, r#where = None, *, data = None, unit = None))]
    fn residual_mean(
        &self,
        py: Python<'_>,
        predicted: &PyGeneratedColumn,
        column: &str,
        r#where: Option<&Bound<'_, PyAny>>,
        data: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let pred = predicted.inner.clone();
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &self.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                if !pred.rows().same_selection(&active_rows) {
                    return Err(SoError::InvalidInput(
                        "Sample.residual_mean: predicted GeneratedColumn row selection or order does not match Sample selection"
                            .to_owned(),
                    ));
                }
                validate_numeric_table_column(&active_table, column)?;
                residual_mean_table(&pred, &active_table.as_view(), column)
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit full-rank Stage-2 OLS over a sequence of fixed 1D numeric arrays and/or
    /// `GeneratedColumn` predictors aligned with this `Sample`, propagating upstream
    /// uncertainty for the 0-based `term_index` coefficient.
    #[pyo3(signature = (columns, y, term_index, label = None))]
    fn ols_columns(
        &self,
        py: Python<'_>,
        columns: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        term_index: &Bound<'_, PyAny>,
        label: Option<&str>,
    ) -> PyResult<PyEstimate> {
        enum ExtractedDesignCol<'py> {
            Fixed(Array1F64<'py>),
            Generated(GeneratedColumn),
        }

        let col_idx = extract_strict_nonneg_usize(term_index, "term_index")?;
        reject_numpy_masked(columns, "columns")?;
        if columns.is_instance_of::<PyString>()
            || columns.is_instance_of::<PyBytes>()
            || columns.is_instance_of::<PyDict>()
            || columns.is_instance_of::<PySet>()
            || columns.is_instance_of::<PyFrozenSet>()
            || columns.is_instance_of::<PyGeneratedColumn>()
        {
            return Err(PyTypeError::new_err(
                "columns must be an ordered sequence of 1D numeric arrays and/or GeneratedColumn objects",
            ));
        }
        if is_numpy_ndarray(columns) {
            return Err(PyTypeError::new_err(
                "columns must be an ordered sequence of 1D arrays and/or GeneratedColumn objects, not a numpy.ndarray or subclass",
            ));
        }

        let iter = columns.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "columns must be a sequence of 1D numeric arrays and/or GeneratedColumn objects",
            )
        })?;
        let mut extracted = Vec::new();
        for (j, item_res) in iter.enumerate() {
            let item = item_res?;
            if let Ok(gen_col) = item.extract::<PyRef<'_, PyGeneratedColumn>>() {
                extracted.push(ExtractedDesignCol::Generated(gen_col.inner.clone()));
                continue;
            }
            if item.is_instance_of::<PyString>() || item.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(format!(
                    "columns[{j}] must be a 1D numeric array or GeneratedColumn, not str/bytes"
                )));
            }
            let col_name = format!("columns[{j}]");
            validate_numeric_py_input(&item, &col_name)?;
            let arr = Array1F64::extract(&item)?;
            extracted.push(ExtractedDesignCol::Fixed(arr));
        }

        validate_numeric_py_input(y, "y")?;
        let y_arr = Array1F64::extract(y)?;
        let y_slice = y_arr.as_slice()?;

        let mut design_cols = Vec::with_capacity(extracted.len());
        for col in &extracted {
            match col {
                ExtractedDesignCol::Fixed(arr) => {
                    design_cols.push(DesignColumn::Fixed(arr.as_slice()?));
                }
                ExtractedDesignCol::Generated(gen_col) => {
                    design_cols.push(DesignColumn::Generated(gen_col));
                }
            }
        }
        let owned_label = label.map_or_else(|| format!("ols_columns[{col_idx}]"), str::to_owned);
        let est = py
            .detach(|| {
                OlsModel::estimate_columns(&self.rows, &design_cols, y_slice, col_idx, &owned_label)
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Construct a custom leaf [`Estimate`] from already-scaled signed unit contributions
    /// aligned to this `Sample`'s selected rows.
    #[pyo3(name = "from_contributions", signature = (value, signed, label = "custom"))]
    fn make_from_contributions(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        signed: &Bound<'_, PyAny>,
        label: &str,
    ) -> PyResult<PyEstimate> {
        let val = extract_strict_scalar_f64(value, "value")?;
        validate_numeric_py_input(signed, "signed")?;
        let c_arr = Array1F64::extract(signed)?;
        let c_slice = c_arr.as_slice()?;
        let est = py
            .detach(|| Estimate::from_contributions(&self.rows, val, c_slice, label))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit a DoubleML Partially Linear Regression (PLR) model aligned to this `Sample` and
    /// return a composable [`Estimate`] for treatment column `target_col`.
    ///
    /// Automatically groups cross-fitting folds by `Sample` cluster IDs whenever this `Sample`
    /// carries cluster labels.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.dml_plr exposes canonical DoubleML PLR keyword arguments"
    )]
    #[pyo3(
        signature = (y, d, x, *, target_col = StrictUsize(0), ml_l = None, ml_m = None, score = "partialling_out", n_folds = StrictUsize(5), seed = StrictU64(42)),
        text_signature = "($self, y, d, x, *, target_col=0, ml_l=None, ml_m=None, score='partialling_out', n_folds=5, seed=42)"
    )]
    fn dml_plr(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        d: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        target_col: StrictUsize,
        ml_l: Option<&Bound<'_, PyAny>>,
        ml_m: Option<&Bound<'_, PyAny>>,
        score: &str,
        n_folds: StrictUsize,
        seed: StrictU64,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(y, "y")?;
        validate_numeric_py_input(d, "d")?;
        validate_numeric_py_input(x, "x")?;
        let yh = Array1F64::extract(y)?;
        let dh = extract_design_2d(d)?;
        let xh = extract_design_2d(x)?;
        let l_reg = parse_regressor_opt(ml_l, "ridge")?;
        let m_reg = parse_regressor_opt(ml_m, "ridge")?;
        let score_kind = parse_plr_score(score)?;
        let cfg = DmlConfig {
            n_folds: n_folds.0,
            n_rep: 1,
            seed: seed.0,
            ..DmlConfig::default()
        };
        let ys = yh.as_slice()?;
        let dr = dh.as_mat_ref()?;
        let xr = xh.as_mat_ref()?;
        let rows = self.rows.clone();
        let est = py
            .detach(|| {
                DmlPlr::estimate(
                    &rows,
                    ys,
                    dr,
                    xr,
                    target_col.0,
                    l_reg.as_ref(),
                    m_reg.as_ref(),
                    score_kind,
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit a DoubleML Interactive Regression Model (IRM: `"ate"` or `"atte"`) aligned to this
    /// `Sample` and return a composable [`Estimate`], strictly enforcing out-of-fold overlap
    /// against `trim` and cluster-grouped cross-fitting when clustered.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.dml_irm exposes canonical DoubleML IRM keyword arguments"
    )]
    #[pyo3(
        signature = (y, d, x, *, ml_g = None, ml_m = None, score = "ate", trim = StrictF64(0.01), n_folds = StrictUsize(5), seed = StrictU64(42)),
        text_signature = "($self, y, d, x, *, ml_g=None, ml_m=None, score='ate', trim=0.01, n_folds=5, seed=42)"
    )]
    fn dml_irm(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        d: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        ml_g: Option<&Bound<'_, PyAny>>,
        ml_m: Option<&Bound<'_, PyAny>>,
        score: &str,
        trim: StrictF64,
        n_folds: StrictUsize,
        seed: StrictU64,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(y, "y")?;
        validate_numeric_py_input(d, "d")?;
        validate_numeric_py_input(x, "x")?;
        let yh = Array1F64::extract(y)?;
        let dh = Array1F64::extract(d)?;
        let xh = extract_design_2d(x)?;
        let g_reg = parse_regressor_opt(ml_g, "ridge")?;
        let m_clf = parse_classifier_opt(ml_m, "logit")?;
        let score_kind = parse_irm_score(score)?;
        let cfg = DmlConfig {
            n_folds: n_folds.0,
            n_rep: 1,
            propensity_clip: trim.0,
            seed: seed.0,
            ..DmlConfig::default()
        };
        let ys = yh.as_slice()?;
        let ds = dh.as_slice()?;
        let xr = xh.as_mat_ref()?;
        let rows = self.rows.clone();
        let est = py
            .detach(|| {
                DmlIrm::estimate(
                    &rows,
                    ys,
                    ds,
                    xr,
                    g_reg.as_ref(),
                    m_clf.as_ref(),
                    score_kind,
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit a multi-way HDFE panel model via Wilkinson–Rogers formula (e.g. `"y ~ x1 + x2 | firm + year"`)
    /// verified against this `Sample` and return a composable [`Estimate`] for `term`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.fe_ols exposes table source and HDFE configuration keyword options"
    )]
    #[pyo3(
        signature = (formula, term, *, data = None, r#where = None, unit = None, weights = None, drop_singletons = true, hdfe_tol = StrictF64(1e-10), hdfe_max_iter = StrictUsize(10000)),
        text_signature = "($self, formula, term, *, data=None, where=None, unit=None, weights=None, drop_singletons=True, hdfe_tol=1e-10, hdfe_max_iter=10000)"
    )]
    fn fe_ols(
        &self,
        py: Python<'_>,
        formula: &str,
        term: &str,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
        weights: Option<&Bound<'_, PyAny>>,
        drop_singletons: bool,
        hdfe_tol: StrictF64,
        hdfe_max_iter: StrictUsize,
    ) -> PyResult<PyEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let mut cfg = FeOlsConfig {
            weights: w_vec.map_or(so_core::Weights::Uniform, so_core::Weights::Analytic),
            drop_singletons,
            hdfe_tol: hdfe_tol.0,
            hdfe_max_iter: hdfe_max_iter.0,
            ..FeOlsConfig::default()
        };
        let est = py
            .detach(|| {
                let base_nrows = self.rows.len();
                if let Some(w) = cfg.weights.as_slice()
                    && w.len() != base_nrows
                {
                    return Err(SoError::DimensionMismatch {
                        context: "Sample::fe_ols weights".to_owned(),
                        expected: base_nrows,
                        actual: w.len(),
                    });
                }
                let (active_rows, active_table, kept_local_opt) =
                    prepare_verified_table_with_indices(
                        &self.rows,
                        raw_table,
                        subset.as_deref(),
                        &ucol,
                        &where_spec,
                    )?;
                if let Some(ref kept_local) = kept_local_opt
                    && !cfg.weights.is_uniform()
                {
                    cfg.weights = cfg.weights.select_rows(kept_local)?;
                }
                FeOlsModel::estimate_formula(
                    &active_rows,
                    formula,
                    &active_table.as_view(),
                    &ucol,
                    term,
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit a multi-way HDFE panel model directly on arrays `(y, x, fe_groups)` aligned to this
    /// `Sample` and return a composable [`Estimate`] for slope column `target_col`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.fe_ols_xy exposes HDFE array arguments and configuration options"
    )]
    #[pyo3(
        signature = (y, x, fe_groups, *, target_col = StrictUsize(0), weights = None, drop_singletons = true, hdfe_tol = StrictF64(1e-10), hdfe_max_iter = StrictUsize(10000)),
        text_signature = "($self, y, x, fe_groups, *, target_col=0, weights=None, drop_singletons=True, hdfe_tol=1e-10, hdfe_max_iter=10000)"
    )]
    fn fe_ols_xy(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        fe_groups: Option<&Bound<'_, PyAny>>,
        target_col: StrictUsize,
        weights: Option<&Bound<'_, PyAny>>,
        drop_singletons: bool,
        hdfe_tol: StrictF64,
        hdfe_max_iter: StrictUsize,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(y, "y")?;
        validate_numeric_py_input(x, "x")?;
        let yh = Array1F64::extract(y)?;
        let xh = extract_design_2d(x)?;
        let fe_owned = extract_fe_groups_opt(fe_groups.filter(|o| !o.is_none()))?;
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let cfg = FeOlsConfig {
            weights: w_vec.map_or(so_core::Weights::Uniform, so_core::Weights::Analytic),
            drop_singletons,
            hdfe_tol: hdfe_tol.0,
            hdfe_max_iter: hdfe_max_iter.0,
            ..FeOlsConfig::default()
        };
        let ys = yh.as_slice()?;
        let xr = xh.as_mat_ref()?;
        let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
        let rows = self.rows.clone();
        let est = py
            .detach(|| FeOlsModel::estimate(&rows, ys, xr, &fe_refs, target_col.0, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Prepare a reusable multi-way HDFE design aligned to this `Sample` so multiple outcomes
    /// can emit composable [`Estimate`]s with zero re-demeaning or re-factorization of `x`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.prepare_fe_ols_xy exposes HDFE preparation options"
    )]
    #[pyo3(
        signature = (x, fe_groups, *, weights = None, drop_singletons = true, hdfe_tol = StrictF64(1e-10), hdfe_max_iter = StrictUsize(10000)),
        text_signature = "($self, x, fe_groups, *, weights=None, drop_singletons=True, hdfe_tol=1e-10, hdfe_max_iter=10000)"
    )]
    fn prepare_fe_ols_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        fe_groups: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        drop_singletons: bool,
        hdfe_tol: StrictF64,
        hdfe_max_iter: StrictUsize,
    ) -> PyResult<PyPreparedFeOls> {
        validate_numeric_py_input(x, "x")?;
        let xh = extract_design_2d(x)?;
        let xr = xh.as_mat_ref()?;
        if xr.nrows() != self.rows.len() {
            return Err(so_err_to_py(SoError::DimensionMismatch {
                context: "Sample.prepare_fe_ols_xy rows vs x".to_owned(),
                expected: self.rows.len(),
                actual: xr.nrows(),
            }));
        }
        let fe_owned = extract_fe_groups_opt(fe_groups.filter(|o| !o.is_none()))?;
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let cfg = FeOlsConfig {
            weights: w_vec.map_or(so_core::Weights::Uniform, so_core::Weights::Analytic),
            drop_singletons,
            hdfe_tol: hdfe_tol.0,
            hdfe_max_iter: hdfe_max_iter.0,
            ..FeOlsConfig::default()
        };
        let fe_refs: Vec<&[usize]> = fe_owned.iter().map(Vec::as_slice).collect();
        let inner = py
            .detach(|| FeOlsModel::prepare(xr, &fe_refs, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyPreparedFeOls {
            inner,
            rows: self.rows.clone(),
        })
    }

    /// Fit an unpenalized right-censored Cox Proportional Hazards model (`"efron"` or `"breslow"`)
    /// aligned to this `Sample` and return a composable [`Estimate`] (log-hazard-ratio scale) for
    /// covariate `target_col`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.cox_ph exposes survival arrays and Cox configuration options"
    )]
    #[pyo3(
        signature = (time, event, x, *, target_col = StrictUsize(0), ties = "efron", strata = None, weights = None, max_iter = StrictUsize(100), tol = StrictF64(1e-9)),
        text_signature = "($self, time, event, x, *, target_col=0, ties='efron', strata=None, weights=None, max_iter=100, tol=1e-9)"
    )]
    fn cox_ph(
        &self,
        py: Python<'_>,
        time: &Bound<'_, PyAny>,
        event: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        target_col: StrictUsize,
        ties: &str,
        strata: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        max_iter: StrictUsize,
        tol: StrictF64,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(time, "time")?;
        validate_numeric_py_input(x, "x")?;
        let th = Array1F64::extract(time)?;
        let ev = extract_bool_vec(event)?;
        let xh = extract_design_2d(x)?;
        let tie_method = parse_tie_method(ties)?;
        let strata_vec = match strata {
            Some(obj) if !obj.is_none() => Some(extract_usize_vec(obj)?),
            _ => None,
        };
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let cfg = CoxConfig {
            tie_method,
            strata: strata_vec,
            weights: w_vec.map_or(so_core::Weights::Uniform, so_core::Weights::Analytic),
            max_iter: max_iter.0,
            tol: tol.0,
            ..CoxConfig::default()
        };
        let ts = th.as_slice()?;
        let xr = xh.as_mat_ref()?;
        let rows = self.rows.clone();
        let est = py
            .detach(|| CoxPhModel::estimate(&rows, xr, ts, &ev, target_col.0, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit an unpenalized right-censored Cox Proportional Hazards model via Wilkinson–Rogers RHS
    /// formula verified against this `Sample` and return a composable [`Estimate`] for `term`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.cox_ph_formula exposes formula, survival columns, table source, and Cox options"
    )]
    #[pyo3(
        signature = (formula, duration_col, event_col, term, *, data = None, r#where = None, unit = None, ties = "efron", strata = None, weights = None, max_iter = StrictUsize(100), tol = StrictF64(1e-9)),
        text_signature = "($self, formula, duration_col, event_col, term, *, data=None, where=None, unit=None, ties='efron', strata=None, weights=None, max_iter=100, tol=1e-9)"
    )]
    fn cox_ph_formula(
        &self,
        py: Python<'_>,
        formula: &str,
        duration_col: &str,
        event_col: &str,
        term: &str,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
        ties: &str,
        strata: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        max_iter: StrictUsize,
        tol: StrictF64,
    ) -> PyResult<PyEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let tie_method = parse_tie_method(ties)?;
        let strata_vec = match strata {
            Some(obj) if !obj.is_none() => Some(extract_usize_vec(obj)?),
            _ => None,
        };
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let mut cfg = CoxConfig {
            tie_method,
            strata: strata_vec,
            weights: w_vec.map_or(so_core::Weights::Uniform, so_core::Weights::Analytic),
            max_iter: max_iter.0,
            tol: tol.0,
            ..CoxConfig::default()
        };
        let est = py
            .detach(|| {
                let base_nrows = self.rows.len();
                if let Some(w) = cfg.weights.as_slice()
                    && w.len() != base_nrows
                {
                    return Err(SoError::DimensionMismatch {
                        context: "Sample::cox_ph_formula weights".to_owned(),
                        expected: base_nrows,
                        actual: w.len(),
                    });
                }
                if let Some(ref s) = cfg.strata
                    && s.len() != base_nrows
                {
                    return Err(SoError::DimensionMismatch {
                        context: "Sample::cox_ph_formula strata".to_owned(),
                        expected: base_nrows,
                        actual: s.len(),
                    });
                }
                let (active_rows, active_table, kept_local_opt) =
                    prepare_verified_table_with_indices(
                        &self.rows,
                        raw_table,
                        subset.as_deref(),
                        &ucol,
                        &where_spec,
                    )?;
                if let Some(ref kept_local) = kept_local_opt {
                    if !cfg.weights.is_uniform() {
                        cfg.weights = cfg.weights.select_rows(kept_local)?;
                    }
                    if let Some(ref s) = cfg.strata {
                        cfg.strata = Some(kept_local.iter().map(|&i| s[i]).collect());
                    }
                }
                CoxPhModel::estimate_formula(
                    &active_rows,
                    formula,
                    &active_table.as_view(),
                    &ucol,
                    duration_col,
                    event_col,
                    term,
                    &cfg,
                )
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Fit an unpenalized Andersen–Gill counting-process `(start, stop, event)` Cox model
    /// (`"efron"` or `"breslow"`), aggregate weighted episode scores onto unique subjects in this
    /// `Sample` via `subject_ids`, and return a composable [`Estimate`] for covariate `target_col`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python Sample.cox_time_varying exposes counting-process arrays and Cox options"
    )]
    #[pyo3(
        signature = (start, stop, event, x, subject_ids, *, target_col = StrictUsize(0), ties = "efron", strata = None, weights = None, max_iter = StrictUsize(100), tol = StrictF64(1e-9)),
        text_signature = "($self, start, stop, event, x, subject_ids, *, target_col=0, ties='efron', strata=None, weights=None, max_iter=100, tol=1e-9)"
    )]
    fn cox_time_varying(
        &self,
        py: Python<'_>,
        start: &Bound<'_, PyAny>,
        stop: &Bound<'_, PyAny>,
        event: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
        subject_ids: &Bound<'_, PyAny>,
        target_col: StrictUsize,
        ties: &str,
        strata: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        max_iter: StrictUsize,
        tol: StrictF64,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(start, "start")?;
        validate_numeric_py_input(stop, "stop")?;
        validate_numeric_py_input(x, "x")?;
        let sh = Array1F64::extract(start)?;
        let eh = Array1F64::extract(stop)?;
        let ev = extract_bool_vec(event)?;
        let xh = extract_design_2d(x)?;
        let subj_ids = extract_strict_i64_vec(subject_ids, "subject_ids")?;
        let tie_method = parse_tie_method(ties)?;
        let strata_vec = match strata {
            Some(obj) if !obj.is_none() => Some(extract_usize_vec(obj)?),
            _ => None,
        };
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let cfg = CoxConfig {
            tie_method,
            strata: strata_vec,
            weights: w_vec.map_or(so_core::Weights::Uniform, so_core::Weights::Analytic),
            max_iter: max_iter.0,
            tol: tol.0,
            ..CoxConfig::default()
        };
        let ss = sh.as_slice()?;
        let es = eh.as_slice()?;
        let xr = xh.as_mat_ref()?;
        let rows = self.rows.clone();
        let est = py
            .detach(|| {
                CoxTimeVarying::estimate(&rows, xr, ss, es, &ev, &subj_ids, target_col.0, &cfg)
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }
}

/// Prepared multi-way HDFE design handle bound to a `Sample` row selection for amortized
/// multi-outcome composable inference.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "PreparedFeOls",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyPreparedFeOls {
    inner: PreparedFeOls,
    rows: Rows,
}

#[pymethods]
impl PyPreparedFeOls {
    #[getter]
    fn n_obs_input(&self) -> usize {
        self.inner.n_obs_input()
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn n_singletons_dropped(&self) -> usize {
        self.inner.n_singletons_dropped()
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank()
    }

    #[getter]
    fn absorbed_dof(&self) -> usize {
        self.inner.absorbed_dof()
    }

    /// Estimate outcome `y` against this prepared HDFE design and return a composable [`Estimate`]
    /// for slope column `target_col` without re-demeaning or re-factorizing `x`.
    #[pyo3(
        signature = (y, target_col = StrictUsize(0), weights = None),
        text_signature = "($self, y, target_col=0, weights=None)"
    )]
    fn estimate_outcome(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        target_col: StrictUsize,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(y, "y")?;
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let est = py
            .detach(|| {
                self.inner
                    .estimate_outcome(&self.rows, ys, w_vec.as_deref(), target_col.0)
            })
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Estimate outcome `y` against this prepared HDFE design and return composable [`Estimate`]s
    /// for all slope columns sharing one `StageIdentity`.
    #[pyo3(
        signature = (y, weights = None),
        text_signature = "($self, y, weights=None)"
    )]
    fn estimate_outcome_all(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyEstimate>> {
        validate_numeric_py_input(y, "y")?;
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let w_vec = match weights {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "weights")?;
                Some(Array1F64::extract(obj)?.as_slice()?.to_vec())
            }
            _ => None,
        };
        let out = py
            .detach(|| {
                self.inner
                    .estimate_outcome_all(&self.rows, ys, w_vec.as_deref())
            })
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyEstimate { inner }).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "PreparedFeOls(n_obs_input={}, n_obs={}, n_features={}, absorbed_dof={})",
            self.inner.n_obs_input(),
            self.inner.n_obs(),
            self.inner.n_features(),
            self.inner.absorbed_dof()
        )
    }
}

/// Composable scalar statistical estimate backed exclusively by immutable Rust state.
///
/// Supports arithmetic with other `Estimate` instances on the same root `Sample` as well
/// as finite scalar constants (including reverse operators `k - e`, `k / e`, `k + e`, `k * e`).
/// Dropping the source DataFrame and `Sample` leaves this `Estimate` fully usable.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "Estimate",
    module = "statoxide.infer"
)]
#[derive(Clone)]
pub(crate) struct PyEstimate {
    inner: Estimate,
}

impl PyEstimate {
    pub(crate) fn from_inner(inner: Estimate) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEstimate {
    /// Construct a custom leaf `Estimate` from already-scaled signed unit contributions
    /// aligned to `sample`.
    #[staticmethod]
    #[pyo3(signature = (sample, value, signed, label = "custom"))]
    fn from_contributions(
        py: Python<'_>,
        sample: &PySample,
        value: &Bound<'_, PyAny>,
        signed: &Bound<'_, PyAny>,
        label: &str,
    ) -> PyResult<Self> {
        sample.make_from_contributions(py, value, signed, label)
    }

    #[getter]
    fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.n_root()
    }

    #[getter]
    fn support_len(&self) -> usize {
        self.inner.support_len()
    }

    #[getter]
    fn active_clusters(&self) -> Option<usize> {
        self.inner.active_clusters()
    }

    #[getter]
    fn leaves(&self) -> Vec<PyLeafInfo> {
        self.inner
            .leaves()
            .cloned()
            .map(|inner| PyLeafInfo { inner })
            .collect()
    }

    /// Return `True` if `self` and `other` share the exact same immutable native node identity.
    fn same_identity(&self, other: &Self) -> bool {
        self.inner.same_identity(&other.inner)
    }

    /// Attach a producer-declared structural one-way CR0 restriction (`effective_clusters < 2`).
    fn with_cr0_restriction(
        &self,
        reason: &str,
        effective_clusters: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let k = extract_strict_nonneg_usize(effective_clusters, "effective_clusters")?;
        let inner = self
            .inner
            .with_cr0_restriction(reason, k)
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Attach a deferred CR0 numerical-uncertainty restriction on a single leaf estimate.
    fn with_cr0_numerical_uncertainty(&self, reason: &str) -> PyResult<Self> {
        let inner = self
            .inner
            .with_cr0_numerical_uncertainty(reason)
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Attach a producer-declared structural second-cluster CR0 restriction (`effective_clusters < 2`).
    fn with_second_cr0_restriction(
        &self,
        reason: &str,
        effective_clusters: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let k = extract_strict_nonneg_usize(effective_clusters, "effective_clusters")?;
        let inner = self
            .inner
            .with_second_cr0_restriction(reason, k)
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Attach a deferred second-cluster numerical-uncertainty restriction on a single leaf estimate.
    fn with_second_cr0_numerical_uncertainty(&self, reason: &str) -> PyResult<Self> {
        let inner = self
            .inner
            .with_second_cr0_numerical_uncertainty(reason)
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Compute pointwise first-order asymptotic normal inference under explicit `vcov`
    /// (`"hc0"`, `"cr0"`, `"two_way_cluster"`, `"hac"`, or `"driscoll_kraay"`), without refitting.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (vcov, alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, vcov, alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<PyInference> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let out = py.detach(|| self.inner.infer(&req)).map_err(so_err_to_py)?;
        Ok(PyInference { inner: out })
    }

    /// Produce a structured audit trail under explicit `vcov` (`"hc0"`, `"cr0"`,
    /// `"two_way_cluster"`, `"hac"`, or `"driscoll_kraay"`), without refitting.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (vcov, alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, vcov, alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn explain(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<PyExplanation> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let out = py
            .detach(|| self.inner.explain(&req))
            .map_err(so_err_to_py)?;
        Ok(PyExplanation { inner: out })
    }

    /// Assemble a structured, JSON-compatible `EvidenceReport` dict (`schema_version == 1`)
    /// separating mechanically verified checks from unverified statistical assumptions.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (vcov, alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, vcov, alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn evidence<'py>(
        &self,
        py: Python<'py>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let rep = py
            .detach(|| self.inner.evidence(&req))
            .map_err(so_err_to_py)?;
        evidence_report_to_pydict(py, &rep)
    }

    /// Compare inference across multiple variance designs and optional paired bootstrap /
    /// posterior reports (`COMPARISON_SCHEMA_VERSION == 2`).
    #[allow(
        clippy::too_many_arguments,
        reason = "matches compare_inference cross-paradigm comparison API"
    )]
    #[pyo3(
        signature = (vcovs, *, alpha = StrictF64(0.05), null = StrictF64(0.0), psd_policy = "clip_zero", bootstrap = None, bootstrap_ci = "bca", posterior = None, posterior_ci = "equal_tailed"),
        text_signature = "($self, vcovs, *, alpha=0.05, null=0.0, psd_policy='clip_zero', bootstrap=None, bootstrap_ci='bca', posterior=None, posterior_ci='equal_tailed')"
    )]
    fn compare_inference(
        &self,
        py: Python<'_>,
        vcovs: &Bound<'_, PyAny>,
        alpha: StrictF64,
        null: StrictF64,
        psd_policy: &str,
        bootstrap: Option<&PyBootstrapEstimate>,
        bootstrap_ci: &str,
        posterior: Option<&PyPosteriorEstimate>,
        posterior_ci: &str,
    ) -> PyResult<PyInferenceComparison> {
        compare_inference(
            py,
            self,
            vcovs,
            alpha,
            null,
            psd_policy,
            bootstrap,
            bootstrap_ci,
            posterior,
            posterior_ci,
        )
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.try_neg()).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    fn __pos__(&self) -> Self {
        self.clone()
    }

    fn __add__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let res = py
                .detach(|| self.inner.try_add(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let res = py
                .detach(|| self.inner.try_add_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let res = py
                .detach(|| self.inner.try_add_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __sub__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let res = py
                .detach(|| self.inner.try_sub(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let res = py
                .detach(|| self.inner.try_sub_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rsub__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let res = py
                .detach(|| self.inner.try_rsub_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let res = py
                .detach(|| self.inner.try_mul(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let res = py
                .detach(|| self.inner.try_mul_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let res = py
                .detach(|| self.inner.try_mul_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __truediv__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let res = py
                .detach(|| self.inner.try_div(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let res = py
                .detach(|| self.inner.try_div_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rtruediv__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let res = py
                .detach(|| self.inner.try_rdiv_const(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner: res })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "Estimate(label={:?}, value={:?}, support_len={})",
            self.inner.label(),
            self.inner.value(),
            self.inner.support_len()
        )
    }
}

// ============================================================================
// Multi-stage handles: OlsStage, LogitStage, GeneratedColumn
// ============================================================================

/// Immutable first-stage full-rank OLS provider backed exclusively by Rust state.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "OlsStage",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyOlsStage {
    inner: OlsStage,
}

#[pymethods]
impl PyOlsStage {
    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn n_selected(&self) -> usize {
        self.inner.rows().len()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.rows().n_root()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.coefficients())
    }

    #[getter]
    fn predictor_columns(&self) -> Option<Vec<String>> {
        self.inner
            .predictor_columns()
            .map(|cols| cols.into_iter().map(str::to_owned).collect())
    }

    /// Return `True` if `self` and `other` refer to the exact same fitted OLS stage.
    fn same_stage(&self, other: &Self) -> bool {
        self.inner.same_stage(&other.inner)
    }

    /// Generate linear predictions on `sample` for design matrix `x`, preserving upstream
    /// first-order uncertainty without refitting.
    #[pyo3(signature = (sample, x))]
    fn predict(
        &self,
        py: Python<'_>,
        sample: &PySample,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyGeneratedColumn> {
        validate_numeric_py_input(x, "x")?;
        let x_arr = Array2F64::extract(x)?;
        let x_ref = x_arr.as_mat_ref()?;
        let col = py
            .detach(|| self.inner.predict(&sample.rows, x_ref))
            .map_err(so_err_to_py)?;
        Ok(PyGeneratedColumn { inner: col })
    }

    /// Generate linear predictions on `sample` from a formula-fitted stage, verifying ID
    /// alignment and validating only the required predictor columns (supporting counterfactual
    /// tables that omit the Stage-1 response column).
    #[pyo3(signature = (sample, *, data = None, r#where = None, unit = None))]
    fn predict_table(
        &self,
        py: Python<'_>,
        sample: &PySample,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyGeneratedColumn> {
        let (raw_table, subset, ucol) = sample.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let col = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &sample.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                self.inner
                    .predict_table(&active_rows, &active_table.as_view())
            })
            .map_err(so_err_to_py)?;
        Ok(PyGeneratedColumn { inner: col })
    }

    /// Extract a composable scalar `Estimate` for the 0-based `col_index` coefficient
    /// reusing this stage's retained factorization without refitting.
    #[pyo3(signature = (col_index))]
    fn estimate_coef(&self, py: Python<'_>, col_index: &Bound<'_, PyAny>) -> PyResult<PyEstimate> {
        let idx = extract_strict_nonneg_usize(col_index, "col_index")?;
        let est = py
            .detach(|| self.inner.estimate_coef(idx))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Extract a composable scalar `Estimate` for named formula `term` without refitting.
    #[pyo3(signature = (term))]
    fn estimate_term(&self, py: Python<'_>, term: &str) -> PyResult<PyEstimate> {
        let est = py
            .detach(|| self.inner.estimate_term(term))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Extract a composable scalar `Estimate` for linear contrast `c^T beta` without refitting.
    #[pyo3(signature = (contrast))]
    fn estimate_contrast(
        &self,
        py: Python<'_>,
        contrast: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(contrast, "contrast")?;
        let c_arr = Array1F64::extract(contrast)?;
        let c_slice = c_arr.as_slice()?;
        let est = py
            .detach(|| self.inner.estimate_contrast(c_slice))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Extract all fitted coefficients as a joint [`EstimateVec`].
    fn estimate_coefs(&self, py: Python<'_>) -> PyResult<PyEstimateVec> {
        let inner = py
            .detach(|| self.inner.estimate_coefs())
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    /// Extract a batch of linear contrast columns `(n_features, K)` as a joint [`EstimateVec`].
    #[pyo3(signature = (contrasts))]
    fn estimate_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimateVec> {
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.estimate_contrasts(c_ref))
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    /// Evaluate a batch of linear contrasts `contrasts` of shape `(n_features, n_contrasts)`
    /// directly to a list of [`Inference`] results reusing this stage's retained factorization.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (contrasts, vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, contrasts, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let out = py
            .detach(|| self.inner.infer_contrasts(c_ref, &req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    /// Evaluate inference for all fitted coefficients of this stage in a single batch pass.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_coefs(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let out = py
            .detach(|| self.inner.infer_coefs(&req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "OlsStage(label={:?}, n_selected={}, n_features={})",
            self.inner.label(),
            self.inner.rows().len(),
            self.inner.n_features()
        )
    }
}

/// Immutable first-stage canonical Bernoulli logistic regression provider backed exclusively
/// by Rust state.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "LogitStage",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyLogitStage {
    inner: LogitStage,
}

#[pymethods]
impl PyLogitStage {
    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn n_selected(&self) -> usize {
        self.inner.rows().len()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.rows().n_root()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.coefficients())
    }

    #[getter]
    fn predictor_columns(&self) -> Option<Vec<String>> {
        self.inner
            .predictor_columns()
            .map(|cols| cols.into_iter().map(str::to_owned).collect())
    }

    /// Return `True` if `self` and `other` refer to the exact same fitted Logit stage.
    fn same_stage(&self, other: &Self) -> bool {
        self.inner.same_stage(&other.inner)
    }

    /// Generate predicted probabilities on `sample` for observed or counterfactual design
    /// matrix `x`, preserving upstream first-order uncertainty without refitting.
    #[pyo3(signature = (sample, x))]
    fn predict(
        &self,
        py: Python<'_>,
        sample: &PySample,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyGeneratedColumn> {
        validate_numeric_py_input(x, "x")?;
        let x_arr = Array2F64::extract(x)?;
        let x_ref = x_arr.as_mat_ref()?;
        let col = py
            .detach(|| self.inner.predict(&sample.rows, x_ref))
            .map_err(so_err_to_py)?;
        Ok(PyGeneratedColumn { inner: col })
    }

    /// Generate predicted probabilities on `sample` from a formula-fitted stage, verifying ID
    /// alignment and validating only the required predictor columns (supporting counterfactual
    /// tables that omit the Stage-1 binary response column).
    #[pyo3(signature = (sample, *, data = None, r#where = None, unit = None))]
    fn predict_table(
        &self,
        py: Python<'_>,
        sample: &PySample,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyGeneratedColumn> {
        let (raw_table, subset, ucol) = sample.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let col = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &sample.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                self.inner
                    .predict_table(&active_rows, &active_table.as_view())
            })
            .map_err(so_err_to_py)?;
        Ok(PyGeneratedColumn { inner: col })
    }

    /// Extract a composable scalar `Estimate` for the 0-based `col_index` coefficient
    /// reusing this stage's retained Fisher factorization without refitting.
    #[pyo3(signature = (col_index))]
    fn estimate_coef(&self, py: Python<'_>, col_index: &Bound<'_, PyAny>) -> PyResult<PyEstimate> {
        let idx = extract_strict_nonneg_usize(col_index, "col_index")?;
        let est = py
            .detach(|| self.inner.estimate_coef(idx))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Extract a composable scalar `Estimate` for named formula `term` without refitting.
    #[pyo3(signature = (term))]
    fn estimate_term(&self, py: Python<'_>, term: &str) -> PyResult<PyEstimate> {
        let est = py
            .detach(|| self.inner.estimate_term(term))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Extract a composable scalar `Estimate` for linear contrast `c^T beta` without refitting.
    #[pyo3(signature = (contrast))]
    fn estimate_contrast(
        &self,
        py: Python<'_>,
        contrast: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(contrast, "contrast")?;
        let c_arr = Array1F64::extract(contrast)?;
        let c_slice = c_arr.as_slice()?;
        let est = py
            .detach(|| self.inner.estimate_contrast(c_slice))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Extract all fitted coefficients as a joint [`EstimateVec`].
    fn estimate_coefs(&self, py: Python<'_>) -> PyResult<PyEstimateVec> {
        let inner = py
            .detach(|| self.inner.estimate_coefs())
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    /// Extract a batch of linear contrast columns `(n_features, K)` as a joint [`EstimateVec`].
    #[pyo3(signature = (contrasts))]
    fn estimate_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimateVec> {
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.estimate_contrasts(c_ref))
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    /// Evaluate a batch of linear contrasts `contrasts` of shape `(n_features, n_contrasts)`
    /// directly to a list of [`Inference`] results reusing this stage's retained factorization.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (contrasts, vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, contrasts, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let out = py
            .detach(|| self.inner.infer_contrasts(c_ref, &req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    /// Evaluate inference for all fitted coefficients of this stage in a single batch pass.
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_coefs(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let out = py
            .detach(|| self.inner.infer_coefs(&req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "LogitStage(label={:?}, n_selected={}, n_features={})",
            self.inner.label(),
            self.inner.rows().len(),
            self.inner.n_features()
        )
    }
}

/// Immutable first-stage unpenalized GLM provider supporting all exponential-dispersion families,
/// canonical/non-canonical links, offsets, and weights.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "GlmStage",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyGlmStage {
    inner: GlmStage,
}

#[pymethods]
impl PyGlmStage {
    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn n_selected(&self) -> usize {
        self.inner.rows().len()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.rows().n_root()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.coefficients())
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names().to_vec()
    }

    #[getter]
    fn family(&self) -> String {
        format!("{:?}", self.inner.family())
    }

    #[getter]
    fn link(&self) -> String {
        format!("{:?}", self.inner.link())
    }

    fn same_stage(&self, other: &Self) -> bool {
        self.inner.same_stage(&other.inner)
    }

    /// Generate mean-response (`scale='response'`) or linear-predictor (`scale='link'`)
    /// predictions on `sample` for design matrix `x` with optional `offset`.
    #[pyo3(signature = (sample, x, *, offset = None, scale = "response"))]
    fn predict(
        &self,
        py: Python<'_>,
        sample: &PySample,
        x: &Bound<'_, PyAny>,
        offset: Option<&Bound<'_, PyAny>>,
        scale: &str,
    ) -> PyResult<PyGeneratedColumn> {
        validate_numeric_py_input(x, "x")?;
        let x_arr = Array2F64::extract(x)?;
        let x_ref = x_arr.as_mat_ref()?;
        let off_holder = match offset {
            Some(o) if !o.is_none() => Some(extract_strict_1d_f64(o, "offset")?),
            _ => None,
        };
        let off_slice = match &off_holder {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let sc = parse_predict_scale(scale)?;
        let col = py
            .detach(|| {
                self.inner
                    .predict_with_scale(&sample.rows, x_ref, off_slice, sc)
            })
            .map_err(so_err_to_py)?;
        Ok(PyGeneratedColumn { inner: col })
    }

    /// Generate predictions on `sample` from a formula-fitted `GlmStage` against its table.
    #[allow(
        clippy::too_many_arguments,
        reason = "Python keyword-argument signature mirrors GlmStage::predict_table"
    )]
    #[pyo3(signature = (sample, *, offset = None, scale = "response", data = None, r#where = None, unit = None))]
    fn predict_table(
        &self,
        py: Python<'_>,
        sample: &PySample,
        offset: Option<&Bound<'_, PyAny>>,
        scale: &str,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyGeneratedColumn> {
        let off_holder = match offset {
            Some(o) if !o.is_none() => Some(extract_strict_1d_f64(o, "offset")?),
            _ => None,
        };
        let off_slice = match &off_holder {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let sc = parse_predict_scale(scale)?;
        let (raw_table, subset, ucol) = sample.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let col = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    &sample.rows,
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                self.inner.predict_table_with_scale(
                    &active_rows,
                    &active_table.as_view(),
                    off_slice,
                    sc,
                )
            })
            .map_err(so_err_to_py)?;
        Ok(PyGeneratedColumn { inner: col })
    }

    #[pyo3(signature = (col_index))]
    fn estimate_coef(&self, py: Python<'_>, col_index: &Bound<'_, PyAny>) -> PyResult<PyEstimate> {
        let idx = extract_strict_nonneg_usize(col_index, "col_index")?;
        let est = py
            .detach(|| self.inner.estimate_coef(idx))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    fn estimate_coefs(&self, py: Python<'_>) -> PyResult<PyEstimateVec> {
        let inner = py
            .detach(|| self.inner.estimate_coefs())
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    #[pyo3(signature = (term))]
    fn estimate_term(&self, py: Python<'_>, term: &str) -> PyResult<PyEstimate> {
        let est = py
            .detach(|| self.inner.estimate_term(term))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    #[pyo3(signature = (contrast))]
    fn estimate_contrast(
        &self,
        py: Python<'_>,
        contrast: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(contrast, "contrast")?;
        let c_arr = Array1F64::extract(contrast)?;
        let c_slice = c_arr.as_slice()?;
        let est = py
            .detach(|| self.inner.estimate_contrast(c_slice))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    #[pyo3(signature = (contrasts))]
    fn estimate_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimateVec> {
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.estimate_contrasts(c_ref))
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (contrasts, vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, contrasts, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let out = py
            .detach(|| self.inner.infer_contrasts(c_ref, &req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_coefs(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let out = py
            .detach(|| self.inner.infer_coefs(&req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "GlmStage(label={:?}, family={:?}, link={:?}, n_selected={}, n_features={})",
            self.inner.label(),
            self.inner.family(),
            self.inner.link(),
            self.inner.rows().len(),
            self.inner.n_features()
        )
    }
}

/// Generic M-/Z-estimation Stage-1 provider backed by `so_infer::MStage`.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "MStage",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyMStage {
    inner: MStage,
}

#[pymethods]
impl PyMStage {
    /// Construct an [`MStage`] from converged `params` `(p,)`, per-unit `scores` `(m, p)`,
    /// negative score-Jacobian `hessian` `(p, p)`, and optional per-unit Hessians `(m, p, p)`.
    #[staticmethod]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches MStage::from_scores_and_hessian full argument surface"
    )]
    #[pyo3(
        signature = (
            sample,
            params,
            scores,
            hessian,
            *,
            unit_hessians = None,
            stationarity_tol = StrictF64(1e-6),
            param_names = None,
            label = "m_stage",
        ),
        text_signature = "(sample, params, scores, hessian, *, unit_hessians=None, stationarity_tol=1e-6, param_names=None, label='m_stage')"
    )]
    fn from_scores_and_hessian(
        py: Python<'_>,
        sample: &PySample,
        params: &Bound<'_, PyAny>,
        scores: &Bound<'_, PyAny>,
        hessian: &Bound<'_, PyAny>,
        unit_hessians: Option<&Bound<'_, PyAny>>,
        stationarity_tol: StrictF64,
        param_names: Option<Vec<String>>,
        label: &str,
    ) -> PyResult<Self> {
        let p_vec = extract_strict_1d_f64(params, "params")?
            .as_slice()?
            .to_vec();
        validate_numeric_py_input(scores, "scores")?;
        validate_numeric_py_input(hessian, "hessian")?;
        let s_arr = Array2F64::extract(scores)?;
        let h_arr = Array2F64::extract(hessian)?;
        let uh_opt = extract_unit_hessians_opt(unit_hessians, sample.rows.len(), p_vec.len())?;
        let s_ref = s_arr.as_mat_ref()?;
        let h_ref = h_arr.as_mat_ref()?;
        let cfg = MStageConfig {
            stationarity_tol: stationarity_tol.0,
            param_names,
            ..MStageConfig::default()
        };
        let stage = py
            .detach(|| {
                MStage::from_scores_and_hessian(
                    &sample.rows,
                    p_vec,
                    s_ref,
                    h_ref,
                    uh_opt.as_deref(),
                    &cfg,
                    label,
                )
            })
            .map_err(so_err_to_py)?;
        Ok(Self { inner: stage })
    }

    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn n_selected(&self) -> usize {
        self.inner.rows().len()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.rows().n_root()
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.coefficients())
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.params())
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names().to_vec()
    }

    fn same_stage(&self, other: &Self) -> bool {
        self.inner.same_stage(&other.inner)
    }

    /// Generate a [`GeneratedColumn`] from pre-computed `values` `(m_eval,)` and parameter
    /// `jacobian` `(m_eval, p)` bound to this stage's M-estimation pullback.
    #[pyo3(signature = (sample, values, jacobian, *, label = None))]
    fn predict_with_jacobian(
        &self,
        py: Python<'_>,
        sample: &PySample,
        values: &Bound<'_, PyAny>,
        jacobian: &Bound<'_, PyAny>,
        label: Option<&str>,
    ) -> PyResult<PyGeneratedColumn> {
        let v_vec = extract_strict_1d_f64(values, "values")?
            .as_slice()?
            .to_vec();
        validate_numeric_py_input(jacobian, "jacobian")?;
        let j_arr = Array2F64::extract(jacobian)?;
        let j_ref = j_arr.as_mat_ref()?;
        let col = py
            .detach(|| {
                self.inner
                    .predict_with_jacobian(&sample.rows, v_vec, j_ref, label)
            })
            .map_err(so_err_to_py)?;
        Ok(PyGeneratedColumn { inner: col })
    }

    #[pyo3(signature = (index))]
    fn estimate_coef(&self, py: Python<'_>, index: &Bound<'_, PyAny>) -> PyResult<PyEstimate> {
        let idx = extract_strict_nonneg_usize(index, "index")?;
        let est = py
            .detach(|| self.inner.estimate_coef(idx))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    fn estimate_coefs(&self, py: Python<'_>) -> PyResult<PyEstimateVec> {
        let inner = py
            .detach(|| self.inner.estimate_coefs())
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    #[pyo3(signature = (contrast))]
    fn estimate_contrast(
        &self,
        py: Python<'_>,
        contrast: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimate> {
        validate_numeric_py_input(contrast, "contrast")?;
        let c_arr = Array1F64::extract(contrast)?;
        let c_slice = c_arr.as_slice()?;
        let est = py
            .detach(|| self.inner.estimate_contrast(c_slice))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    #[pyo3(signature = (contrasts))]
    fn estimate_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
    ) -> PyResult<PyEstimateVec> {
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.estimate_contrasts(c_ref))
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec { inner })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (contrasts, vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, contrasts, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_contrasts(
        &self,
        py: Python<'_>,
        contrasts: &Bound<'_, PyAny>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        validate_numeric_py_input(contrasts, "contrasts")?;
        let c_arr = Array2F64::extract(contrasts)?;
        let c_ref = c_arr.as_mat_ref()?;
        let out = py
            .detach(|| self.inner.infer_contrasts(c_ref, &req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 method signature exposes explicit keyword-only HAC and TwoWayCluster options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, kernel = None, lags = None, bandwidth = None, auto = None, psd_policy = "clip_zero"),
        text_signature = "($self, vcov='hc0', alpha=0.05, null=0.0, *, kernel=None, lags=None, bandwidth=None, auto=None, psd_policy='clip_zero')"
    )]
    fn infer_coefs(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
        psd_policy: &str,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let out = py
            .detach(|| self.inner.infer_coefs(&req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "MStage(label={:?}, n_selected={}, n_params={})",
            self.inner.label(),
            self.inner.rows().len(),
            self.inner.n_params()
        )
    }
}

// ============================================================================
// AutoInfer 2.0 Joint Handles & Cross-Design Comparison (PyReadonlyMapping)
// ============================================================================

/// Frozen joint covariance report returned by `EstimateVec.vcov_report`.
#[pyclass(frozen, mapping, name = "JointVcovReport", module = "statoxide.infer")]
struct PyJointVcovReport {
    inner: JointVcovReport,
}

#[pymethods]
impl PyJointVcovReport {
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn vcov_kind(&self) -> &'static str {
        vcov_str(self.inner.vcov_kind)
    }

    #[getter]
    fn psd_policy(&self) -> &'static str {
        psd_policy_str(self.inner.psd_policy)
    }

    #[getter]
    fn was_non_psd(&self) -> bool {
        self.inner.was_non_psd
    }

    #[getter]
    fn was_psd_clipped(&self) -> bool {
        self.inner.was_psd_clipped
    }

    #[getter]
    fn min_raw_eigenvalue(&self) -> Option<f64> {
        self.inner.min_raw_eigenvalue
    }

    #[getter]
    fn resolved_hac_bandwidth(&self) -> Option<f64> {
        self.inner.resolved_hac_bandwidth
    }

    #[getter]
    fn resolved_hac_max_lag(&self) -> Option<usize> {
        self.inner.resolved_hac_max_lag
    }

    #[getter]
    fn diagnostics(&self) -> Vec<String> {
        self.inner.diagnostics.clone()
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
            "JointVcovReport(vcov_kind={:?}, shape=({}, {}), was_psd_clipped={})",
            vcov_str(self.inner.vcov_kind),
            self.inner.vcov.nrows(),
            self.inner.vcov.ncols(),
            self.inner.was_psd_clipped
        )
    }
}

impl PyReadonlyMapping for PyJointVcovReport {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("vcov_kind", vcov_str(self.inner.vcov_kind))?;
        out.set_item("psd_policy", psd_policy_str(self.inner.psd_policy))?;
        out.set_item("was_non_psd", self.inner.was_non_psd)?;
        out.set_item("was_psd_clipped", self.inner.was_psd_clipped)?;
        out.set_item("min_raw_eigenvalue", self.inner.min_raw_eigenvalue)?;
        out.set_item("resolved_hac_bandwidth", self.inner.resolved_hac_bandwidth)?;
        out.set_item("resolved_hac_max_lag", self.inner.resolved_hac_max_lag)?;
        out.set_item("diagnostics", self.inner.diagnostics.clone())?;
        Ok(out)
    }
}

/// Frozen joint asymptotic $\chi^2_k$ Wald test handle returned by `EstimateVec.joint_wald`.
#[pyclass(frozen, mapping, name = "JointWaldResult", module = "statoxide.infer")]
struct PyJointWaldResult {
    inner: JointWaldResult,
}

#[pymethods]
impl PyJointWaldResult {
    #[getter]
    fn statistic(&self) -> Option<f64> {
        self.inner.statistic
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df
    }

    #[getter]
    fn p_value(&self) -> Option<f64> {
        self.inner.p_value
    }

    #[getter]
    fn log_p_value(&self) -> Option<f64> {
        self.inner.log_p_value
    }

    #[getter]
    fn p_value_underflow(&self) -> bool {
        self.inner.p_value_underflow
    }

    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.estimates)
    }

    #[getter]
    fn null<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.null)
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .std_errors
            .as_ref()
            .map(|se| PyArray1::from_slice(py, se))
    }

    #[getter]
    fn vcov_mat<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.vcov_mat {
            Some(m) => Ok(Some(mat_to_pyarray2(py, m.as_ref())?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn status(&self) -> &'static str {
        status_str(self.inner.status)
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn vcov(&self) -> &'static str {
        vcov_str(self.inner.vcov)
    }

    #[getter]
    fn denominator_checks(&self) -> Vec<PyDenominatorCheck> {
        self.inner
            .denominator_checks
            .iter()
            .cloned()
            .map(|inner| PyDenominatorCheck { inner })
            .collect()
    }

    #[getter]
    fn diagnostics(&self) -> Vec<String> {
        self.inner.diagnostics.clone()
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
            "JointWaldResult(df={}, statistic={:?}, p_value={:?}, status={:?})",
            self.inner.df,
            self.inner.statistic,
            self.inner.p_value,
            status_str(self.inner.status)
        )
    }
}

impl PyReadonlyMapping for PyJointWaldResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("log_p_value", self.inner.log_p_value)?;
        out.set_item("p_value_underflow", self.inner.p_value_underflow)?;
        out.set_item("estimates", PyArray1::from_slice(py, &self.inner.estimates))?;
        out.set_item("null", PyArray1::from_slice(py, &self.inner.null))?;
        match &self.inner.std_errors {
            Some(se) => out.set_item("std_errors", PyArray1::from_slice(py, se))?,
            None => out.set_item("std_errors", py.None())?,
        }
        match &self.inner.vcov_mat {
            Some(m) => out.set_item("vcov_mat", mat_to_pyarray2(py, m.as_ref())?)?,
            None => out.set_item("vcov_mat", py.None())?,
        }
        out.set_item("status", status_str(self.inner.status))?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("vcov", vcov_str(self.inner.vcov))?;
        out.set_item("diagnostics", self.inner.diagnostics.clone())?;
        Ok(out)
    }
}

/// Frozen simultaneous sup-$t$ confidence band handle returned by `EstimateVec.simultaneous_ci`.
#[pyclass(
    frozen,
    mapping,
    name = "SimultaneousCiResult",
    module = "statoxide.infer"
)]
struct PySimultaneousCiResult {
    inner: SimultaneousCiResult,
}

#[pymethods]
impl PySimultaneousCiResult {
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.estimates)
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .std_errors
            .as_ref()
            .map(|se| PyArray1::from_slice(py, se))
    }

    #[getter]
    fn conf_ints(&self) -> Option<Vec<PyConfInt>> {
        self.inner.conf_ints.as_ref().map(|cis| {
            cis.iter()
                .copied()
                .map(|inner| PyConfInt { inner })
                .collect()
        })
    }

    #[getter]
    fn half_widths<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .half_widths
            .as_ref()
            .map(|hw| PyArray1::from_slice(py, hw))
    }

    #[getter]
    fn adj_p_values<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .adj_p_values
            .as_ref()
            .map(|p| PyArray1::from_slice(py, p))
    }

    #[getter]
    fn crit_value(&self) -> Option<f64> {
        self.inner.crit_value
    }

    #[getter]
    fn pointwise_crit_value(&self) -> f64 {
        self.inner.pointwise_crit_value
    }

    #[getter]
    fn bonferroni_crit_value(&self) -> f64 {
        self.inner.bonferroni_crit_value
    }

    #[getter]
    fn correlation_rank(&self) -> Option<usize> {
        self.inner.correlation_rank
    }

    #[getter]
    fn status(&self) -> &'static str {
        status_str(self.inner.status)
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn vcov(&self) -> &'static str {
        vcov_str(self.inner.vcov)
    }

    #[getter]
    fn n_draws(&self) -> usize {
        self.inner.n_draws
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn denominator_checks(&self) -> Vec<PyDenominatorCheck> {
        self.inner
            .denominator_checks
            .iter()
            .cloned()
            .map(|inner| PyDenominatorCheck { inner })
            .collect()
    }

    #[getter]
    fn diagnostics(&self) -> Vec<String> {
        self.inner.diagnostics.clone()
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
            "SimultaneousCiResult(k={}, crit_value={:?}, status={:?}, n_draws={})",
            self.inner.names.len(),
            self.inner.crit_value,
            status_str(self.inner.status),
            self.inner.n_draws
        )
    }
}

impl PyReadonlyMapping for PySimultaneousCiResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("names", self.inner.names.clone())?;
        out.set_item("estimates", PyArray1::from_slice(py, &self.inner.estimates))?;
        match &self.inner.std_errors {
            Some(se) => out.set_item("std_errors", PyArray1::from_slice(py, se))?,
            None => out.set_item("std_errors", py.None())?,
        }
        match &self.inner.conf_ints {
            Some(cis) => {
                let list = PyList::empty(py);
                for &ci in cis {
                    list.append(conf_int_to_dict(py, ci)?)?;
                }
                out.set_item("conf_ints", list)?;
            }
            None => out.set_item("conf_ints", py.None())?,
        }
        match &self.inner.half_widths {
            Some(hw) => out.set_item("half_widths", PyArray1::from_slice(py, hw))?,
            None => out.set_item("half_widths", py.None())?,
        }
        match &self.inner.adj_p_values {
            Some(p) => out.set_item("adj_p_values", PyArray1::from_slice(py, p))?,
            None => out.set_item("adj_p_values", py.None())?,
        }
        out.set_item("crit_value", self.inner.crit_value)?;
        out.set_item("pointwise_crit_value", self.inner.pointwise_crit_value)?;
        out.set_item("bonferroni_crit_value", self.inner.bonferroni_crit_value)?;
        out.set_item("correlation_rank", self.inner.correlation_rank)?;
        out.set_item("status", status_str(self.inner.status))?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("vcov", vcov_str(self.inner.vcov))?;
        out.set_item("n_draws", self.inner.n_draws)?;
        out.set_item("seed", self.inner.seed)?;
        out.set_item("diagnostics", self.inner.diagnostics.clone())?;
        Ok(out)
    }
}

/// Frozen joint vector of composable [`Estimate`] handles sharing one root [`Sample`].
#[pyclass(
    frozen,
    mapping,
    skip_from_py_object,
    name = "EstimateVec",
    module = "statoxide.infer"
)]
#[derive(Clone)]
pub(crate) struct PyEstimateVec {
    inner: EstimateVec,
}

impl PyEstimateVec {
    pub(crate) fn from_inner(inner: EstimateVec) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyEstimateVec {
    /// Construct a validated `EstimateVec` from a non-empty sequence of `Estimate` objects.
    #[new]
    #[pyo3(signature = (estimates, *, names = None))]
    fn new(
        py: Python<'_>,
        estimates: &Bound<'_, PyAny>,
        names: Option<Vec<String>>,
    ) -> PyResult<Self> {
        if estimates.is_instance_of::<PyString>()
            || estimates.is_instance_of::<PyBytes>()
            || estimates.is_instance_of::<PyDict>()
        {
            return Err(PyTypeError::new_err(
                "EstimateVec requires a non-empty sequence of Estimate objects",
            ));
        }
        let iter = estimates.try_iter().map_err(|_| {
            PyTypeError::new_err("EstimateVec requires a non-empty sequence of Estimate objects")
        })?;
        let mut vec = Vec::new();
        for item in iter {
            let elem = item?;
            let est = elem.extract::<PyRef<'_, PyEstimate>>().map_err(|_| {
                PyTypeError::new_err("every element of EstimateVec must be an Estimate")
            })?;
            vec.push(est.inner.clone());
        }
        let inner = py
            .detach(|| {
                let ev = EstimateVec::new(vec)?;
                match names {
                    Some(ns) => ev.with_names(ns),
                    None => Ok(ev),
                }
            })
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names().to_vec()
    }

    #[getter]
    fn point_estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.values())
    }

    #[getter]
    fn estimates(&self) -> Vec<PyEstimate> {
        self.inner
            .estimates()
            .iter()
            .cloned()
            .map(|inner| PyEstimate { inner })
            .collect()
    }

    #[getter]
    fn n_estimates(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.n_root()
    }

    #[getter]
    fn support_len(&self) -> usize {
        self.inner.support_len()
    }

    /// Return the `index`-th component `Estimate`.
    #[pyo3(signature = (index))]
    fn item(&self, index: &Bound<'_, PyAny>) -> PyResult<PyEstimate> {
        let idx = extract_strict_nonneg_usize(index, "index")?;
        let Some(est) = self.inner.get(idx) else {
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "EstimateVec.item: index {idx} out of bounds for length {}",
                self.inner.len()
            ))));
        };
        Ok(PyEstimate { inner: est.clone() })
    }

    /// Return a new `EstimateVec` with custom coordinate `names`.
    #[pyo3(signature = (names))]
    fn with_names(&self, names: Vec<String>) -> PyResult<Self> {
        let inner = self.inner.with_names(names).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Compute the exact `(k, k)` joint covariance matrix under `vcov` and `psd_policy`.
    #[allow(
        clippy::too_many_arguments,
        reason = "exposes full InferenceVcov and TwoWayPsdPolicy options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", *, psd_policy = "clip_zero", kernel = None, lags = None, bandwidth = None, auto = None),
        text_signature = "($self, vcov='hc0', *, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
    )]
    fn vcov<'py>(
        &self,
        py: Python<'py>,
        vcov: &str,
        psd_policy: &str,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let req = parse_infer_request(
            vcov,
            StrictF64(0.05),
            StrictF64(0.0),
            kernel,
            lags,
            bandwidth,
            auto,
            psd_policy,
        )?;
        let rep = py
            .detach(|| self.inner.vcov_with_policy(req.vcov, req.psd_policy))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, rep.vcov.as_ref())
    }

    /// Compute the `(k, k)` joint covariance matrix together with PSD & HAC diagnostics.
    #[allow(
        clippy::too_many_arguments,
        reason = "exposes full InferenceVcov and TwoWayPsdPolicy options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", *, psd_policy = "clip_zero", kernel = None, lags = None, bandwidth = None, auto = None),
        text_signature = "($self, vcov='hc0', *, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
    )]
    fn vcov_report(
        &self,
        py: Python<'_>,
        vcov: &str,
        psd_policy: &str,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
    ) -> PyResult<PyJointVcovReport> {
        let req = parse_infer_request(
            vcov,
            StrictF64(0.05),
            StrictF64(0.0),
            kernel,
            lags,
            bandwidth,
            auto,
            psd_policy,
        )?;
        let inner = py
            .detach(|| self.inner.vcov_with_policy(req.vcov, req.psd_policy))
            .map_err(so_err_to_py)?;
        Ok(PyJointVcovReport { inner })
    }

    /// Run a joint asymptotic $\chi^2_k$ Wald test against `null` (defaults to zero vector).
    #[allow(
        clippy::too_many_arguments,
        reason = "exposes full joint Wald and variance-design options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", *, alpha = StrictF64(0.05), null = None, psd_policy = "clip_zero", kernel = None, lags = None, bandwidth = None, auto = None),
        text_signature = "($self, vcov='hc0', *, alpha=0.05, null=None, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
    )]
    fn joint_wald(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: Option<&Bound<'_, PyAny>>,
        psd_policy: &str,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
    ) -> PyResult<PyJointWaldResult> {
        let req = parse_infer_request(
            vcov,
            alpha,
            StrictF64(0.0),
            kernel,
            lags,
            bandwidth,
            auto,
            psd_policy,
        )?;
        let null_holder = match null {
            Some(n) if !n.is_none() => Some(extract_strict_1d_f64(n, "null")?),
            _ => None,
        };
        let null_slice = match &null_holder {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let inner = py
            .detach(|| self.inner.joint_wald(&req, null_slice))
            .map_err(so_err_to_py)?;
        Ok(PyJointWaldResult { inner })
    }

    /// Form a scalar linear contrast `w^T theta` as a composable [`Estimate`].
    #[pyo3(signature = (weights, *, label = None))]
    fn linear_contrast(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
        label: Option<&str>,
    ) -> PyResult<PyEstimate> {
        let w_arr = extract_strict_1d_f64(weights, "weights")?;
        let w_slice = w_arr.as_slice()?;
        let inner = py
            .detach(|| self.inner.linear_contrast(w_slice, label))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner })
    }

    /// Form `q` simultaneous linear contrasts `L @ theta` (`L` of shape `(q, k)`) as an `EstimateVec`.
    #[pyo3(signature = (contrast_mat, *, labels = None))]
    fn linear_contrasts(
        &self,
        py: Python<'_>,
        contrast_mat: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
    ) -> PyResult<Self> {
        validate_numeric_py_input(contrast_mat, "contrast_mat")?;
        let c_arr = Array2F64::extract(contrast_mat)?;
        let c_ref = c_arr.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.linear_contrasts(c_ref, labels.as_deref()))
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Compute deterministic multiplier simultaneous sup-$t$ confidence bands & FWER-adjusted p-values.
    #[allow(
        clippy::too_many_arguments,
        reason = "exposes full SimultaneousCiConfig and InferenceVcov options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", *, alpha = StrictF64(0.05), null = StrictF64(0.0), n_draws = StrictUsize(10000), seed = StrictU64(42), psd_policy = "clip_zero", kernel = None, lags = None, bandwidth = None, auto = None),
        text_signature = "($self, vcov='hc0', *, alpha=0.05, null=0.0, n_draws=10000, seed=42, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
    )]
    fn simultaneous_ci(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        n_draws: StrictUsize,
        seed: StrictU64,
        psd_policy: &str,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
    ) -> PyResult<PySimultaneousCiResult> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let inner = py
            .detach(|| self.inner.simultaneous_ci(&req, n_draws.0, seed.0))
            .map_err(so_err_to_py)?;
        Ok(PySimultaneousCiResult { inner })
    }

    /// Evaluate pointwise asymptotic normal inference for every coordinate of this vector.
    #[allow(
        clippy::too_many_arguments,
        reason = "exposes full InferenceRequest options"
    )]
    #[pyo3(
        signature = (vcov = "hc0", alpha = StrictF64(0.05), null = StrictF64(0.0), *, psd_policy = "clip_zero", kernel = None, lags = None, bandwidth = None, auto = None),
        text_signature = "($self, vcov='hc0', alpha=0.05, null=0.0, *, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
    )]
    fn infer_pointwise(
        &self,
        py: Python<'_>,
        vcov: &str,
        alpha: StrictF64,
        null: StrictF64,
        psd_policy: &str,
        kernel: Option<&str>,
        lags: Option<&Bound<'_, PyAny>>,
        bandwidth: Option<&Bound<'_, PyAny>>,
        auto: Option<&str>,
    ) -> PyResult<Vec<PyInference>> {
        let req =
            parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
        let out = py
            .detach(|| self.inner.infer_pointwise(&req))
            .map_err(so_err_to_py)?;
        Ok(out.into_iter().map(|inner| PyInference { inner }).collect())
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
            "EstimateVec(n_estimates={}, n_root={}, support_len={})",
            self.inner.len(),
            self.inner.n_root(),
            self.inner.support_len()
        )
    }
}

impl PyReadonlyMapping for PyEstimateVec {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("names", self.inner.names().to_vec())?;
        out.set_item(
            "point_estimates",
            PyArray1::from_slice(py, self.inner.values()),
        )?;
        out.set_item("n_estimates", self.inner.len())?;
        out.set_item("n_root", self.inner.n_root())?;
        out.set_item("support_len", self.inner.support_len())?;
        Ok(out)
    }
}

/// Frozen multi-design and cross-paradigm inference comparison report (`schema_version == 2`).
#[pyclass(
    frozen,
    mapping,
    name = "InferenceComparison",
    module = "statoxide.infer"
)]
struct PyInferenceComparison {
    inner: InferenceComparison,
}

#[pymethods]
impl PyInferenceComparison {
    #[getter]
    fn schema_version(&self) -> u32 {
        self.inner.schema_version
    }

    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    #[getter]
    fn baseline_design(&self) -> &str {
        &self.inner.baseline_design
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn null(&self) -> f64 {
        self.inner.null
    }

    #[getter]
    fn max_se_inflation_ratio(&self) -> Option<f64> {
        self.inner.max_se_inflation_ratio
    }

    #[getter]
    fn min_se_inflation_ratio(&self) -> Option<f64> {
        self.inner.min_se_inflation_ratio
    }

    #[getter]
    fn min_ci_iou(&self) -> Option<f64> {
        self.inner.min_ci_iou
    }

    #[getter]
    fn max_abs_ci_asymmetry(&self) -> Option<f64> {
        self.inner.max_abs_ci_asymmetry
    }

    #[getter]
    fn rejection_discordance(&self) -> bool {
        self.inner.rejection_discordance
    }

    #[getter]
    fn status_discordance(&self) -> bool {
        self.inner.status_discordance
    }

    #[getter]
    fn entries<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let val = serde_json::to_value(&self.inner.entries).map_err(|e| {
            so_err_to_py(SoError::NumericalInstability(format!(
                "failed to serialize InferenceComparison.entries: {e}"
            )))
        })?;
        json_value_to_py(py, &val)?
            .cast_into::<PyList>()
            .map_err(|_| {
                so_err_to_py(SoError::NumericalInstability(
                    "serialized InferenceComparison.entries did not produce a list".to_owned(),
                ))
            })
    }

    #[getter]
    fn verified_checks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let val = serde_json::to_value(&self.inner.verified_checks).map_err(|e| {
            so_err_to_py(SoError::NumericalInstability(format!(
                "failed to serialize InferenceComparison.verified_checks: {e}"
            )))
        })?;
        json_value_to_py(py, &val)?
            .cast_into::<PyList>()
            .map_err(|_| {
                so_err_to_py(SoError::NumericalInstability(
                    "serialized InferenceComparison.verified_checks did not produce a list"
                        .to_owned(),
                ))
            })
    }

    #[getter]
    fn diagnostics(&self) -> Vec<String> {
        self.inner.diagnostics.clone()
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
            "InferenceComparison(label={:?}, baseline={:?}, n_designs={}, rejection_discordance={})",
            self.inner.label,
            self.inner.baseline_design,
            self.inner.entries.len(),
            self.inner.rejection_discordance
        )
    }
}

impl PyReadonlyMapping for PyInferenceComparison {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let val = serde_json::to_value(&self.inner).map_err(|e| {
            so_err_to_py(SoError::NumericalInstability(format!(
                "failed to serialize InferenceComparison: {e}"
            )))
        })?;
        json_value_to_py(py, &val)?
            .cast_into::<PyDict>()
            .map_err(|_| {
                so_err_to_py(SoError::NumericalInstability(
                    "serialized InferenceComparison did not produce a JSON object".to_owned(),
                ))
            })
    }
}

/// Immutable generated prediction column carrying values aligned to its evaluation `Rows`
/// together with its upstream reverse-mode first-order pullback handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "GeneratedColumn",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyGeneratedColumn {
    inner: GeneratedColumn,
}

#[pymethods]
impl PyGeneratedColumn {
    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn n_selected(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn n_root(&self) -> usize {
        self.inner.rows().n_root()
    }

    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.values())
    }

    #[getter]
    fn has_two_part(&self) -> bool {
        self.inner.values_lo().is_some()
    }

    #[getter]
    fn err_bound(&self) -> f64 {
        self.inner.err_bound()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Compute the composable sample mean of this generated prediction column, propagating
    /// both evaluation-sample variation and Stage-1 parameter uncertainty.
    fn mean(&self, py: Python<'_>) -> PyResult<PyEstimate> {
        let est = py
            .detach(|| stats_mean_generated(&self.inner))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    /// Compute the composable mean residual `mean(y - self)` against aligned 1D array `y`,
    /// propagating upstream Stage-1 parameter uncertainty.
    #[pyo3(signature = (y))]
    fn residual_mean_values(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<PyEstimate> {
        validate_numeric_py_input(y, "y")?;
        let y_arr = Array1F64::extract(y)?;
        let y_slice = y_arr.as_slice()?;
        let est = py
            .detach(|| residual_mean_estimate(&self.inner, y_slice))
            .map_err(so_err_to_py)?;
        Ok(PyEstimate { inner: est })
    }

    fn __repr__(&self) -> String {
        format!(
            "GeneratedColumn(label={:?}, n_selected={}, n_root={})",
            self.inner.label(),
            self.inner.len(),
            self.inner.rows().n_root()
        )
    }
}

// ============================================================================
// Phase 4A/4B handles: ResamplingPlan, BootstrapEstimate, PosteriorEstimate
// ============================================================================

/// Nominal-identity resampling plan (`Arc::ptr_eq`) for cross-domain paired bootstrap
/// estimation (`iid`, `cluster`, `moving_block`, `circular_block`, `stationary_block`).
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "ResamplingPlan",
    module = "statoxide.infer"
)]
struct PyResamplingPlan {
    inner: ResamplingPlan,
    table_owner: Option<Py<PyAny>>,
    unit_col: Option<String>,
    row_subset: Option<Vec<usize>>,
}

impl PyResamplingPlan {
    fn resolve_table_source<'py>(
        &self,
        py: Python<'py>,
        data: Option<&Bound<'py, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<(Table, Option<Vec<usize>>, String)> {
        resolve_attached_table_source(
            py,
            self.table_owner.as_ref(),
            self.unit_col.as_deref(),
            self.row_subset.as_deref(),
            data,
            unit,
        )
    }
}

#[pymethods]
impl PyResamplingPlan {
    #[getter]
    fn scheme(&self) -> &'static str {
        scheme_str(self.inner.scheme())
    }

    #[getter]
    fn n_units(&self) -> usize {
        self.inner.n_units()
    }

    #[getter]
    fn n_replicates(&self) -> usize {
        self.inner.n_replicates()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed()
    }

    #[getter]
    fn n_clusters(&self) -> Option<usize> {
        self.inner.n_clusters()
    }

    #[getter]
    fn n_time_periods(&self) -> Option<usize> {
        self.inner.n_time_periods()
    }

    /// Return `True` iff `self` and `other` reference the exact same nominal plan instance.
    fn same_plan(&self, other: &Self) -> bool {
        self.inner.is_same_plan(&other.inner)
    }

    /// Bootstrap the sample mean of numeric `column` (optionally filtered to a subgroup via
    /// boolean column name or 1D boolean mask `where`) on this plan's shared resampled worlds.
    #[pyo3(signature = (column, r#where = None, *, data = None, unit = None))]
    fn mean(
        &self,
        py: Python<'_>,
        column: &str,
        r#where: Option<&Bound<'_, PyAny>>,
        data: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyBootstrapEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    plan.rows(),
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                let vals = extract_numeric_column(&active_table, column)?;
                if active_rows.same_selection(plan.rows()) {
                    bootstrap_mean_with_plan(&plan, &vals)
                } else {
                    bootstrap_subgroup_mean_with_plan(&plan, &active_rows, &vals)
                }
            })
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: format_bounded_py_label(format!("mean:{column}")),
        })
    }

    /// Bootstrap the sample mean directly from a 1D numeric array `y` aligned with this plan.
    #[pyo3(signature = (y))]
    fn mean_values(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<PyBootstrapEstimate> {
        validate_numeric_py_input(y, "y")?;
        let y_arr = Array1F64::extract(y)?;
        let y_slice = y_arr.as_slice()?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| bootstrap_mean_with_plan(&plan, y_slice))
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: "mean".to_owned(),
        })
    }

    /// Bootstrap the sample standard deviation (`ddof = 1`) of numeric `column` (optionally
    /// filtered to a subgroup via boolean column name or 1D boolean mask `where`) on this plan.
    #[pyo3(signature = (column, r#where = None, *, data = None, unit = None))]
    fn sd(
        &self,
        py: Python<'_>,
        column: &str,
        r#where: Option<&Bound<'_, PyAny>>,
        data: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyBootstrapEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    plan.rows(),
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                let vals = extract_numeric_column(&active_table, column)?;
                if active_rows.same_selection(plan.rows()) {
                    bootstrap_sd_with_plan(&plan, &vals)
                } else {
                    bootstrap_subgroup_sd_with_plan(&plan, &active_rows, &vals)
                }
            })
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: format_bounded_py_label(format!("sd:{column}")),
        })
    }

    /// Bootstrap the sample standard deviation (`ddof = 1`) directly from a 1D numeric array `y`.
    #[pyo3(signature = (y))]
    fn sd_values(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<PyBootstrapEstimate> {
        validate_numeric_py_input(y, "y")?;
        let y_arr = Array1F64::extract(y)?;
        let y_slice = y_arr.as_slice()?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| bootstrap_sd_with_plan(&plan, y_slice))
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: "sd".to_owned(),
        })
    }

    /// Bootstrap the annualized Sharpe ratio of numeric `column` on a 1D time-block plan.
    #[pyo3(
        signature = (column, *, risk_free = StrictF64(0.0), periods_per_year = StrictF64(1.0), data = None, r#where = None, unit = None),
        text_signature = "($self, column, *, risk_free=0.0, periods_per_year=1.0, data=None, where=None, unit=None)"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "Python keyword signature mirrors Sample/ResamplingPlan table methods"
    )]
    fn sharpe(
        &self,
        py: Python<'_>,
        column: &str,
        risk_free: StrictF64,
        periods_per_year: StrictF64,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyBootstrapEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    plan.rows(),
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                if !active_rows.same_selection(plan.rows()) {
                    return Err(SoError::UnsupportedOperation(
                        "ResamplingPlan.sharpe requires the full plan frame; subgroup masks drop intermediate dates and break regular time spacing"
                            .to_owned(),
                    ));
                }
                let vals = extract_numeric_column(&active_table, column)?;
                bootstrap_sharpe_with_plan(&plan, &vals, risk_free.0, periods_per_year.0)
            })
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: format_bounded_py_label(format!("sharpe:{column}")),
        })
    }

    /// Bootstrap the annualized Sharpe ratio directly from a 1D returns array on a 1D time-block plan.
    #[pyo3(
        signature = (returns, *, risk_free = StrictF64(0.0), periods_per_year = StrictF64(1.0)),
        text_signature = "($self, returns, *, risk_free=0.0, periods_per_year=1.0)"
    )]
    fn sharpe_values(
        &self,
        py: Python<'_>,
        returns: &Bound<'_, PyAny>,
        risk_free: StrictF64,
        periods_per_year: StrictF64,
    ) -> PyResult<PyBootstrapEstimate> {
        validate_numeric_py_input(returns, "returns")?;
        let r_arr = Array1F64::extract(returns)?;
        let r_slice = r_arr.as_slice()?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| bootstrap_sharpe_with_plan(&plan, r_slice, risk_free.0, periods_per_year.0))
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: "sharpe".to_owned(),
        })
    }

    /// Bootstrap lag-`lag` autocorrelation of numeric `column` via Künsch Blocks-of-Blocks
    /// lag-tuple weighting on a 1D time-block plan.
    #[pyo3(
        signature = (column, lag = StrictUsize(1), *, data = None, r#where = None, unit = None),
        text_signature = "($self, column, lag=1, *, data=None, where=None, unit=None)"
    )]
    fn acf(
        &self,
        py: Python<'_>,
        column: &str,
        lag: StrictUsize,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyBootstrapEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    plan.rows(),
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                if !active_rows.same_selection(plan.rows()) {
                    return Err(SoError::UnsupportedOperation(
                        "ResamplingPlan.acf requires the full plan frame; subgroup masks drop intermediate dates and destroy physical lag spacing"
                            .to_owned(),
                    ));
                }
                let vals = extract_numeric_column(&active_table, column)?;
                bootstrap_acf_with_plan(&plan, &vals, lag.0)
            })
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: format_bounded_py_label(format!("acf({}):{column}", lag.0)),
        })
    }

    /// Bootstrap lag-`lag` autocorrelation directly from a 1D series via Künsch Blocks-of-Blocks
    /// lag-tuple weighting on a 1D time-block plan.
    #[pyo3(
        signature = (series, lag = StrictUsize(1)),
        text_signature = "($self, series, lag=1)"
    )]
    fn acf_values(
        &self,
        py: Python<'_>,
        series: &Bound<'_, PyAny>,
        lag: StrictUsize,
    ) -> PyResult<PyBootstrapEstimate> {
        validate_numeric_py_input(series, "series")?;
        let s_arr = Array1F64::extract(series)?;
        let s_slice = s_arr.as_slice()?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| bootstrap_acf_with_plan(&plan, s_slice, lag.0))
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: format!("acf({})", lag.0),
        })
    }

    /// Bootstrap full-rank OLS via Wilkinson-Rogers `formula` on this plan's resampled worlds
    /// and extract the paired [`BootstrapEstimate`] for `term`.
    #[pyo3(signature = (formula, term, *, data = None, r#where = None, unit = None))]
    fn ols(
        &self,
        py: Python<'_>,
        formula: &str,
        term: &str,
        data: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        unit: Option<&str>,
    ) -> PyResult<PyBootstrapEstimate> {
        let (raw_table, subset, ucol) = self.resolve_table_source(py, data, unit)?;
        let where_spec = parse_where_spec(r#where)?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| {
                let (active_rows, active_table) = prepare_verified_table(
                    plan.rows(),
                    raw_table,
                    subset.as_deref(),
                    &ucol,
                    &where_spec,
                )?;
                if !active_rows.same_selection(plan.rows()) {
                    return Err(SoError::UnsupportedOperation(
                        "ResamplingPlan.ols requires the full plan frame; construct a ResamplingPlan on sample.filter(where) for subgroup OLS bootstrap"
                            .to_owned(),
                    ));
                }
                validate_formula_table_lossless_i64(formula, &active_table)?;
                OlsModel::bootstrap_formula_with_plan(&active_table.as_view(), formula, term, &plan)
            })
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: format_bounded_py_label(format!("ols:{term}")),
        })
    }

    /// Bootstrap full-rank OLS directly on design matrix `x` and response vector `y` aligned
    /// with this plan, extracting the 0-based `term_index` coefficient.
    #[pyo3(signature = (x, y, term_index))]
    fn ols_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        term_index: &Bound<'_, PyAny>,
    ) -> PyResult<PyBootstrapEstimate> {
        let col_idx = extract_strict_nonneg_usize(term_index, "term_index")?;
        validate_numeric_py_input(x, "x")?;
        validate_numeric_py_input(y, "y")?;
        let x_arr = Array2F64::extract(x)?;
        let y_arr = Array1F64::extract(y)?;
        let x_ref = x_arr.as_mat_ref()?;
        let y_slice = y_arr.as_slice()?;
        let plan = self.inner.clone();
        let est = py
            .detach(|| {
                let joint = OlsModel::bootstrap_with_plan(x_ref, y_slice, &plan)?;
                joint.component(col_idx)
            })
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapEstimate {
            inner: est,
            label: format!("ols[{col_idx}]"),
        })
    }

    /// Bootstrap full-rank OLS directly on design matrix `x` and response vector `y` aligned
    /// with this plan, returning the full joint [`BootstrapJointEstimate`] across all coefficients.
    #[pyo3(signature = (x, y))]
    fn ols_joint_xy(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<PyBootstrapJointEstimate> {
        validate_numeric_py_input(x, "x")?;
        validate_numeric_py_input(y, "y")?;
        let x_arr = Array2F64::extract(x)?;
        let y_arr = Array1F64::extract(y)?;
        let x_ref = x_arr.as_mat_ref()?;
        let y_slice = y_arr.as_slice()?;
        let plan = self.inner.clone();
        let inner = py
            .detach(|| OlsModel::bootstrap_with_plan(x_ref, y_slice, &plan))
            .map_err(so_err_to_py)?;
        Ok(PyBootstrapJointEstimate { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "ResamplingPlan(scheme={:?}, n_units={}, n_replicates={}, seed={})",
            scheme_str(self.inner.scheme()),
            self.inner.n_units(),
            self.inner.n_replicates(),
            self.inner.seed()
        )
    }
}

/// Composable scalar bootstrap estimate bound to a nominal [`ResamplingPlan`].
///
/// Supports paired arithmetic with other `BootstrapEstimate` instances sharing the exact same
/// `ResamplingPlan` as well as finite scalar constants, propagating both replicate alignment
/// and delete-1 jackknife acceleration for BCa intervals.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "BootstrapEstimate",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyBootstrapEstimate {
    inner: BootstrapEstimate,
    label: String,
}

#[pymethods]
impl PyBootstrapEstimate {
    #[getter]
    fn estimate(&self) -> f64 {
        self.inner.estimate()
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error()
    }

    #[getter]
    fn bias(&self) -> f64 {
        self.inner.bias()
    }

    #[getter]
    fn replicates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.replicates())
    }

    #[getter]
    fn status(&self) -> &'static str {
        bootstrap_status_str(self.inner.status())
    }

    #[getter]
    fn label(&self) -> &str {
        &self.label
    }

    #[getter]
    fn n_replicates(&self) -> usize {
        self.inner.plan().n_replicates()
    }

    /// Return `True` iff `self` and `other` originate from the exact same nominal `ResamplingPlan`.
    fn same_plan(&self, other: &Self) -> bool {
        self.inner.plan().is_same_plan(other.inner.plan())
    }

    /// Compute a two-sided bootstrap confidence interval under `method` (`"bca"`,
    /// `"percentile"`, `"basic"`, `"normal"`, or `"normal_bias_corrected"`).
    ///
    /// Returns `None` when `status` is `"degenerate"` or `"unstable_denominator"`.
    #[pyo3(
        signature = (method = "bca", conf_level = StrictF64(0.95)),
        text_signature = "($self, method='bca', conf_level=0.95)"
    )]
    fn ci(
        &self,
        py: Python<'_>,
        method: &str,
        conf_level: StrictF64,
    ) -> PyResult<Option<PyConfInt>> {
        let ci_method = parse_bootstrap_ci_method(method)?;
        let out = py
            .detach(|| self.inner.ci(ci_method, conf_level.0))
            .map_err(so_err_to_py)?;
        Ok(out.map(|inner| PyConfInt { inner }))
    }

    /// Assemble a structured, JSON-compatible `EvidenceReport` dict (`schema_version == 1`).
    #[pyo3(
        signature = (method = "bca", conf_level = StrictF64(0.95)),
        text_signature = "($self, method='bca', conf_level=0.95)"
    )]
    fn evidence<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        conf_level: StrictF64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ci_method = parse_bootstrap_ci_method(method)?;
        let lbl = self.label.clone();
        let rep = py
            .detach(|| self.inner.evidence(lbl, ci_method, conf_level.0))
            .map_err(so_err_to_py)?;
        evidence_report_to_pydict(py, &rep)
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.scale(-1.0)).map_err(so_err_to_py)?;
        Ok(Self {
            inner,
            label: format_bounded_py_label(format!("(-{})", self.label)),
        })
    }

    fn __pos__(&self) -> Self {
        self.clone()
    }

    fn __add__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let rhs_lbl = other.label.clone();
            let inner = py
                .detach(|| self.inner.try_add(&rhs_est))
                .map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} + {rhs_lbl})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py.detach(|| self.inner.shift(k)).map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} + {k})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py.detach(|| self.inner.shift(k)).map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({k} + {})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __sub__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let rhs_lbl = other.label.clone();
            let inner = py
                .detach(|| self.inner.try_sub(&rhs_est))
                .map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} - {rhs_lbl})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py.detach(|| self.inner.shift(-k)).map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} - {k})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rsub__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py
                .detach(|| self.inner.scale(-1.0)?.shift(k))
                .map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({k} - {})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let rhs_lbl = other.label.clone();
            let inner = py
                .detach(|| self.inner.try_mul(&rhs_est))
                .map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} * {rhs_lbl})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py.detach(|| self.inner.scale(k)).map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} * {k})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py.detach(|| self.inner.scale(k)).map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({k} * {})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __truediv__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let rhs_lbl = other.label.clone();
            let inner = py
                .detach(|| self.inner.try_div(&rhs_est))
                .map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} / {rhs_lbl})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py
                .detach(|| self.inner.div_scalar(k))
                .map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({} / {k})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rtruediv__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py
                .detach(|| {
                    if !k.is_finite() {
                        return Err(SoError::NonFiniteInput {
                            name: "numerator".to_owned(),
                            index: 0,
                        });
                    }
                    let plan = self.inner.plan().clone();
                    let reps = vec![k; plan.n_replicates()];
                    let deltas = plan.jackknife_units().map(|u| vec![0.0_f64; u]);
                    let k_est =
                        BootstrapEstimate::from_replicates_with_deltas(plan, k, reps, deltas)?;
                    k_est.try_div(&self.inner)
                })
                .map_err(so_err_to_py)?;
            let label = format_bounded_py_label(format!("({k} / {})", self.label));
            return Ok(Py::new(py, Self { inner, label })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "BootstrapEstimate(label={:?}, estimate={:?}, status={:?}, n_replicates={})",
            self.label,
            self.inner.estimate(),
            bootstrap_status_str(self.inner.status()),
            self.inner.plan().n_replicates()
        )
    }
}

/// Multi-parameter bootstrap estimate bound to a shared nominal [`ResamplingPlan`].
///
/// Retains a $p$-vector point estimate, a $(B, p)$ replicate matrix, and an optional
/// $(U, p)$ delete-1 jackknife matrix so callers can compute the $p \times p$ bootstrap
/// covariance matrix (`vcov()`), per-parameter standard errors (`std_errors()`), and
/// paired scalar components (`component(index)`) or linear contrasts (`contrast(weights)`).
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "BootstrapJointEstimate",
    module = "statoxide.infer"
)]
#[derive(Clone)]
struct PyBootstrapJointEstimate {
    inner: BootstrapJointEstimate,
}

#[pymethods]
impl PyBootstrapJointEstimate {
    /// Construct a validated [`BootstrapJointEstimate`] from a [`ResamplingPlan`], 1D
    /// `estimates` of length `p`, 2D `replicates` of shape `(n_replicates, p)`, optional 2D
    /// `jackknife_loo` of shape `(n_jackknife_units, p)`, and optional `col_names`.
    #[staticmethod]
    #[pyo3(
        signature = (plan, estimates, replicates, jackknife_loo = None, col_names = None),
        text_signature = "(plan, estimates, replicates, jackknife_loo=None, col_names=None)"
    )]
    fn from_replicates(
        py: Python<'_>,
        plan: &PyResamplingPlan,
        estimates: &Bound<'_, PyAny>,
        replicates: &Bound<'_, PyAny>,
        jackknife_loo: Option<&Bound<'_, PyAny>>,
        col_names: Option<Vec<String>>,
    ) -> PyResult<Self> {
        validate_numeric_py_input(estimates, "estimates")?;
        validate_numeric_py_input(replicates, "replicates")?;
        let est_arr = Array1F64::extract(estimates)?;
        let est_slice = est_arr.as_slice()?;
        let reps_arr = Array2F64::extract(replicates)?;
        let reps_ref = reps_arr.as_mat_ref()?;
        let p = est_slice.len();
        let b_len = plan.inner.n_replicates();
        if reps_ref.nrows() != b_len || reps_ref.ncols() != p {
            return Err(so_err_to_py(SoError::DimensionMismatch {
                context: format!(
                    "BootstrapJointEstimate.from_replicates replicates shape (expected ({b_len}, {p}), got ({}, {}))",
                    reps_ref.nrows(),
                    reps_ref.ncols()
                ),
                expected: b_len.saturating_mul(p),
                actual: reps_ref.nrows().saturating_mul(reps_ref.ncols()),
            }));
        }
        let loo_arr = match jackknife_loo {
            Some(obj) if !obj.is_none() => {
                validate_numeric_py_input(obj, "jackknife_loo")?;
                Some(Array2F64::extract(obj)?)
            }
            _ => None,
        };
        let loo_ref = match loo_arr.as_ref() {
            Some(a) => {
                let m = a.as_mat_ref()?;
                if m.ncols() != p {
                    return Err(so_err_to_py(SoError::DimensionMismatch {
                        context: "BootstrapJointEstimate.from_replicates jackknife_loo columns"
                            .to_owned(),
                        expected: p,
                        actual: m.ncols(),
                    }));
                }
                Some(m)
            }
            None => None,
        };
        let plan_inner = plan.inner.clone();
        let est_vec = est_slice.to_vec();
        let inner = py
            .detach(|| {
                let reps_flat = so_linalg::mat_to_row_major(reps_ref);
                let loo_flat = loo_ref.map(so_linalg::mat_to_row_major);
                BootstrapJointEstimate::from_replicates(
                    plan_inner, est_vec, reps_flat, loo_flat, col_names,
                )
            })
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }

    #[getter]
    fn n_replicates(&self) -> usize {
        self.inner.plan().n_replicates()
    }

    #[getter]
    fn estimates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.estimates())
    }

    #[getter]
    fn replicates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        PyArray1::from_slice(py, self.inner.replicates())
            .reshape([self.inner.plan().n_replicates(), self.inner.n_params()])
    }

    #[getter]
    fn jackknife_loo<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let p = self.inner.n_params();
        match self.inner.jackknife_loo() {
            Some(flat) => {
                let u_len = flat.len() / p;
                Ok(Some(PyArray1::from_slice(py, flat).reshape([u_len, p])?))
            }
            None => Ok(None),
        }
    }

    #[getter]
    fn col_names(&self) -> Option<Vec<String>> {
        self.inner.col_names().map(<[String]>::to_vec)
    }

    /// Return `True` iff `self` and `other` originate from the exact same nominal `ResamplingPlan`.
    fn same_plan(&self, other: &Self) -> bool {
        self.inner.plan().is_same_plan(other.inner.plan())
    }

    /// Symmetric `(p, p)` bootstrap sample covariance matrix (`ddof = 1`, matching `vcovBS`).
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = py.detach(|| self.inner.vcov());
        mat_to_pyarray2(py, m.as_ref())
    }

    /// Per-parameter overflow/subnormal-safe bootstrap standard errors (`ddof = 1`).
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let ses = py.detach(|| self.inner.std_errors());
        vec_f64_to_pyarray1(py, ses)
    }

    /// Extract 0-based parameter `index` as a composable [`BootstrapEstimate`] on the same plan.
    #[pyo3(signature = (index), text_signature = "($self, index)")]
    fn component(&self, py: Python<'_>, index: StrictUsize) -> PyResult<PyBootstrapEstimate> {
        let idx = index.0;
        let inner = py
            .detach(|| self.inner.component(idx))
            .map_err(so_err_to_py)?;
        let label = self
            .inner
            .col_names()
            .and_then(|names| names.get(idx))
            .map_or_else(
                || format!("param[{idx}]"),
                |name| format_bounded_py_label(name.clone()),
            );
        Ok(PyBootstrapEstimate { inner, label })
    }

    /// Evaluate linear contrast `weights @ estimates` as a composable [`BootstrapEstimate`] on the same plan.
    #[pyo3(
        signature = (weights, label = None),
        text_signature = "($self, weights, label=None)"
    )]
    fn contrast(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
        label: Option<&str>,
    ) -> PyResult<PyBootstrapEstimate> {
        validate_numeric_py_input(weights, "weights")?;
        let w_arr = Array1F64::extract(weights)?;
        let w_slice = w_arr.as_slice()?;
        let inner = py
            .detach(|| self.inner.contrast(w_slice))
            .map_err(so_err_to_py)?;
        let lbl = label.map_or_else(
            || "contrast".to_owned(),
            |s| format_bounded_py_label(s.to_owned()),
        );
        Ok(PyBootstrapEstimate { inner, label: lbl })
    }

    fn __repr__(&self) -> String {
        format!(
            "BootstrapJointEstimate(n_params={}, n_replicates={})",
            self.inner.n_params(),
            self.inner.plan().n_replicates()
        )
    }
}

/// Composable 2D `(n_chains, n_draws)` Bayesian posterior quantity bound to a nominal
/// `PosteriorDrawPlan`, preserving Markov chain geometry across paired arithmetic.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "PosteriorEstimate",
    module = "statoxide.infer"
)]
#[derive(Clone)]
pub(crate) struct PyPosteriorEstimate {
    pub(crate) inner: PosteriorEstimate,
}

#[pymethods]
impl PyPosteriorEstimate {
    #[getter]
    fn label(&self) -> &str {
        self.inner.label()
    }

    #[getter]
    fn status(&self) -> &'static str {
        posterior_status_str(self.inner.status())
    }

    #[getter]
    fn n_chains(&self) -> usize {
        self.inner.n_chains()
    }

    #[getter]
    fn n_draws(&self) -> usize {
        self.inner.n_draws()
    }

    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean()
    }

    #[getter]
    fn median(&self) -> f64 {
        self.inner.median()
    }

    #[getter]
    fn sd(&self) -> f64 {
        self.inner.sd()
    }

    #[getter]
    fn draws<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        PyArray1::from_slice(py, self.inner.draws())
            .reshape([self.inner.n_chains(), self.inner.n_draws()])
    }

    /// Return `True` iff `self` and `other` originate from the exact same joint MCMC run.
    fn same_plan(&self, other: &Self) -> bool {
        self.inner.plan().is_same_plan(other.inner.plan())
    }

    /// Compute an `"equal_tailed"` (ETI) or `"shortest_hpd"` (Chen-Shao HDI) credible interval.
    ///
    /// Returns `None` when `status` is `"degenerate"` or `"unstable_denominator"`.
    #[pyo3(
        signature = (kind = "equal_tailed", prob = StrictF64(0.95)),
        text_signature = "($self, kind='equal_tailed', prob=0.95)"
    )]
    fn credible_interval(
        &self,
        py: Python<'_>,
        kind: &str,
        prob: StrictF64,
    ) -> PyResult<Option<PyConfInt>> {
        let interval_kind = parse_posterior_interval_kind(kind)?;
        let out = py
            .detach(|| self.inner.credible_interval(interval_kind, prob.0))
            .map_err(so_err_to_py)?;
        Ok(out.map(|inner| PyConfInt { inner }))
    }

    /// Vehtari et al. (2021) split rank-normalized R-hat preserving 2D `(n_chains, n_draws)` geometry.
    fn r_hat(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| self.inner.r_hat()).map_err(so_err_to_py)
    }

    /// Vehtari et al. (2021) rank-normalized Bulk-ESS preserving 2D `(n_chains, n_draws)` geometry.
    fn ess_bulk(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| self.inner.ess_bulk()).map_err(so_err_to_py)
    }

    /// Vehtari et al. (2021) quantile Tail-ESS preserving 2D `(n_chains, n_draws)` geometry.
    fn ess_tail(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| self.inner.ess_tail()).map_err(so_err_to_py)
    }

    /// Monte Carlo standard error of the posterior mean (`None` if `"unstable_denominator"`).
    fn mcse_mean(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        py.detach(|| self.inner.mcse_mean()).map_err(so_err_to_py)
    }

    /// Monte Carlo standard error of the posterior SD (`None` if `"unstable_denominator"`).
    fn mcse_sd(&self, py: Python<'_>) -> PyResult<Option<f64>> {
        py.detach(|| self.inner.mcse_sd()).map_err(so_err_to_py)
    }

    /// Assemble a structured, JSON-compatible `EvidenceReport` dict (`schema_version == 1`).
    #[pyo3(
        signature = (kind = "equal_tailed", prob = StrictF64(0.95)),
        text_signature = "($self, kind='equal_tailed', prob=0.95)"
    )]
    fn evidence<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        prob: StrictF64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let interval_kind = parse_posterior_interval_kind(kind)?;
        let rep = py
            .detach(|| self.inner.evidence(interval_kind, prob.0))
            .map_err(so_err_to_py)?;
        evidence_report_to_pydict(py, &rep)
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.neg()).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    fn __pos__(&self) -> Self {
        self.clone()
    }

    fn __add__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let inner = py
                .detach(|| self.inner.try_add(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py.detach(|| self.inner.shift(k)).map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __radd__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py.detach(|| self.inner.shift(k)).map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __sub__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let inner = py
                .detach(|| self.inner.try_sub(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py
                .detach(|| self.inner.sub_scalar(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rsub__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py
                .detach(|| self.inner.rsub_scalar(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __mul__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let inner = py
                .detach(|| self.inner.try_mul(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py.detach(|| self.inner.scale(k)).map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rmul__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py.detach(|| self.inner.scale(k)).map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __truediv__(&self, py: Python<'_>, rhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(other) = rhs.extract::<PyRef<'_, Self>>() {
            let rhs_est = other.inner.clone();
            let inner = py
                .detach(|| self.inner.try_div(&rhs_est))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        if let Some(k) = extract_scalar_const_opt(rhs)? {
            let inner = py
                .detach(|| self.inner.div_scalar(k))
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __rtruediv__(&self, py: Python<'_>, lhs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Some(k) = extract_scalar_const_opt(lhs)? {
            let inner = py
                .detach(|| {
                    if !k.is_finite() {
                        return Err(SoError::NonFiniteInput {
                            name: "numerator".to_owned(),
                            index: 0,
                        });
                    }
                    let plan = self.inner.plan().clone();
                    let k_est = PosteriorEstimate::from_draws(
                        plan.clone(),
                        vec![k; plan.total_draws()],
                        format!("{k}"),
                    )?;
                    k_est.try_div(&self.inner)
                })
                .map_err(so_err_to_py)?;
            return Ok(Py::new(py, Self { inner })?.into_any());
        }
        Ok(PyNotImplemented::get(py).to_owned().into_any().unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "PosteriorEstimate(label={:?}, status={:?}, shape=({}, {}))",
            self.inner.label(),
            posterior_status_str(self.inner.status()),
            self.inner.n_chains(),
            self.inner.n_draws()
        )
    }
}

// ============================================================================
// Module-level constructors & registration
// ============================================================================

/// Construct a table-backed root [`Sample`] from a Polars/PyArrow/Pandas DataFrame or
/// column dict with unique non-missing integer `unit` IDs, optional one-way `cluster` IDs,
/// optional `second_cluster` IDs, and optional integer `time` axis column.
#[pyfunction]
#[pyo3(signature = (data, unit, cluster = None, *, second_cluster = None, time = None))]
fn sample(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    unit: &str,
    cluster: Option<&str>,
    second_cluster: Option<&str>,
    time: Option<&str>,
) -> PyResult<PySample> {
    let table = extract_table(py, data)?;
    let root = py
        .detach(|| {
            let unit_ids = require_i64_column(&table, unit, "unit")?;
            let cluster_ids = match cluster {
                Some(col) => Some(require_i64_column(&table, col, "cluster")?),
                None => None,
            };
            let s = Sample::new(unit_ids, cluster_ids)?;
            let s = match second_cluster {
                Some(c2) => {
                    let c2_ids = require_i64_column(&table, c2, "second_cluster")?;
                    s.with_second_cluster(c2_ids)?
                }
                None => s,
            };
            match time {
                Some(tcol) => {
                    let time_ids = require_i64_column(&table, tcol, "time")?;
                    s.with_time_axis(time_ids)
                }
                None => Ok(s),
            }
        })
        .map_err(so_err_to_py)?;
    let rows = root.rows();
    Ok(PySample {
        root,
        rows,
        table_owner: Some(data.clone().unbind()),
        unit_col: Some(unit.to_owned()),
        row_subset: None,
    })
}

/// Construct an array-only root [`Sample`] directly from unique non-missing integer
/// `unit_ids`, optional one-way `cluster_ids`, optional `second_cluster_ids`, and optional
/// integer `time_ids`.
#[pyfunction]
#[pyo3(signature = (unit_ids, cluster_ids = None, *, second_cluster_ids = None, time_ids = None))]
fn sample_from_ids(
    py: Python<'_>,
    unit_ids: &Bound<'_, PyAny>,
    cluster_ids: Option<&Bound<'_, PyAny>>,
    second_cluster_ids: Option<&Bound<'_, PyAny>>,
    time_ids: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySample> {
    let ids = Array1StrictI64::extract(unit_ids, "unit_ids")?;
    let clusters = match cluster_ids {
        Some(obj) if !obj.is_none() => Some(Array1StrictI64::extract(obj, "cluster_ids")?),
        _ => None,
    };
    let clusters2 = match second_cluster_ids {
        Some(obj) if !obj.is_none() => Some(Array1StrictI64::extract(obj, "second_cluster_ids")?),
        _ => None,
    };
    let times = match time_ids {
        Some(obj) if !obj.is_none() => Some(Array1StrictI64::extract(obj, "time_ids")?),
        _ => None,
    };
    let ids_slice = ids.as_slice()?;
    let clusters_slice = match clusters.as_ref() {
        Some(c) => Some(c.as_slice()?),
        None => None,
    };
    let clusters2_slice = match clusters2.as_ref() {
        Some(c) => Some(c.as_slice()?),
        None => None,
    };
    let times_slice = match times.as_ref() {
        Some(t) => Some(t.as_slice()?),
        None => None,
    };
    let root = py
        .detach(|| {
            let s = Sample::new(ids_slice, clusters_slice)?;
            let s = match clusters2_slice {
                Some(c2) => s.with_second_cluster(c2)?,
                None => s,
            };
            match times_slice {
                Some(ts) => s.with_time_axis(ts),
                None => Ok(s),
            }
        })
        .map_err(so_err_to_py)?;
    let rows = root.rows();
    Ok(PySample {
        root,
        rows,
        table_owner: None,
        unit_col: None,
        row_subset: None,
    })
}

/// Compare inference for `estimate` across two or more variance designs (`vcovs`) and
/// optional paired `bootstrap` and/or `posterior` reports (`COMPARISON_SCHEMA_VERSION == 2`).
#[pyfunction]
#[allow(
    clippy::too_many_arguments,
    reason = "matches compare_inference cross-paradigm comparison API"
)]
#[pyo3(
    signature = (estimate, vcovs, *, alpha = StrictF64(0.05), null = StrictF64(0.0), psd_policy = "clip_zero", bootstrap = None, bootstrap_ci = "bca", posterior = None, posterior_ci = "equal_tailed"),
    text_signature = "(estimate, vcovs, *, alpha=0.05, null=0.0, psd_policy='clip_zero', bootstrap=None, bootstrap_ci='bca', posterior=None, posterior_ci='equal_tailed')"
)]
fn compare_inference(
    py: Python<'_>,
    estimate: &PyEstimate,
    vcovs: &Bound<'_, PyAny>,
    alpha: StrictF64,
    null: StrictF64,
    psd_policy: &str,
    bootstrap: Option<&PyBootstrapEstimate>,
    bootstrap_ci: &str,
    posterior: Option<&PyPosteriorEstimate>,
    posterior_ci: &str,
) -> PyResult<PyInferenceComparison> {
    let reqs = parse_compare_vcov_requests(vcovs, alpha, null, psd_policy)?;
    let boot_arg = match bootstrap {
        Some(b) => Some((b.inner.clone(), parse_bootstrap_ci_method(bootstrap_ci)?)),
        None => None,
    };
    let post_arg = match posterior {
        Some(p) => Some((
            p.inner.clone(),
            parse_posterior_interval_kind(posterior_ci)?,
        )),
        None => None,
    };
    let est = estimate.inner.clone();
    let inner = py
        .detach(|| {
            core_compare_inference(
                &est,
                &reqs,
                boot_arg.as_ref().map(|(b, m)| (b, *m)),
                post_arg.as_ref().map(|(p, k)| (p, *k)),
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyInferenceComparison { inner })
}

/// Compute the composable sample mean of a [`GeneratedColumn`], propagating upstream
/// first-order Stage-1 uncertainty alongside evaluation-sample variation.
#[pyfunction]
#[pyo3(signature = (predicted))]
fn mean_generated(py: Python<'_>, predicted: &PyGeneratedColumn) -> PyResult<PyEstimate> {
    predicted.mean(py)
}

/// Compute the composable mean residual `mean(y - predicted)` against aligned 1D array `y`,
/// propagating upstream first-order Stage-1 uncertainty.
#[pyfunction]
#[pyo3(signature = (predicted, y))]
fn residual_mean_values(
    py: Python<'_>,
    predicted: &PyGeneratedColumn,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyEstimate> {
    predicted.residual_mean_values(py, y)
}

enum Draws2DBorrow<'py> {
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

impl<'py> Draws2DBorrow<'py> {
    fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        validate_numeric_py_input(obj, "draws")?;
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
            let flat = so_linalg::mat_to_row_major(m);
            return Ok(Self::Owned {
                flat,
                n_chains,
                n_draws,
            });
        }
        let arr1 = Array1F64::extract(obj)?;
        let slice = arr1.as_slice()?;
        Ok(Self::Owned {
            flat: slice.to_vec(),
            n_chains: 1,
            n_draws: slice.len(),
        })
    }

    fn as_slice_and_shape(&self) -> PyResult<(&[f64], usize, usize)> {
        match self {
            Self::Borrowed2D {
                arr,
                n_chains,
                n_draws,
            } => {
                let s = arr.as_slice().map_err(|e| {
                    so_err_to_py(SoError::InvalidInput(format!(
                        "non-contiguous 2D draw array: {e}"
                    )))
                })?;
                Ok((s, *n_chains, *n_draws))
            }
            Self::Borrowed1D { arr, n_draws } => {
                let s = arr.as_slice().map_err(|e| {
                    so_err_to_py(SoError::InvalidInput(format!(
                        "non-contiguous 1D draw array: {e}"
                    )))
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

/// Split-chain basic Effective Sample Size (ESS) on a 2D `(n_chains, n_draws)` (or 1D single-chain)
/// draw matrix.
#[pyfunction]
#[pyo3(signature = (draws))]
fn ess_basic_matrix(py: Python<'_>, draws: &Bound<'_, PyAny>) -> PyResult<f64> {
    let holder = Draws2DBorrow::extract(draws)?;
    let (slice, n_chains, n_draws) = holder.as_slice_and_shape()?;
    py.detach(|| so_infer::ess_basic_matrix(slice, n_chains, n_draws))
        .map_err(so_err_to_py)
}

define_frozen_mapping_handle!(
    PyHacMeanTestResult,
    name = "HacMeanTestResult",
    module = "statoxide.infer",
    doc = "Frozen 1D HAC mean test result handle returned by `hac_mean_test`."
);

/// Lightweight 1D HAC mean test for $H_0: \mu = 0$ on a regularly-spaced series `x`.
///
/// Accepts `kernel` (`"bartlett"`, `"parzen"`, or `"quadratic_spectral"` / `"qs"`),
/// at most one of `lags` (integer >= 0), `bandwidth` (float > 0), or `auto` (`"nw94"` or
/// `"andrews"`, defaulting to `"nw94"` when all three are omitted), and `small_sample_adjust`
/// (scaling long-run variance by `n / (n - 1)` when `True`).
#[pyfunction]
#[pyo3(
    signature = (x, *, kernel = "bartlett", lags = None, bandwidth = None, auto = None, small_sample_adjust = false),
    text_signature = "(x, *, kernel='bartlett', lags=None, bandwidth=None, auto=None, small_sample_adjust=False)"
)]
fn hac_mean_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    kernel: &str,
    lags: Option<&Bound<'_, PyAny>>,
    bandwidth: Option<&Bound<'_, PyAny>>,
    auto: Option<&str>,
    small_sample_adjust: bool,
) -> PyResult<PyHacMeanTestResult> {
    validate_numeric_py_input(x, "x")?;
    let x_arr = Array1F64::extract(x)?;
    let x_slice = x_arr.as_slice()?;

    let k = parse_infer_hac_kernel(kernel)?;
    let has_lags = lags.is_some_and(|o| !o.is_none());
    let has_bw = bandwidth.is_some_and(|o| !o.is_none());
    let has_auto = auto.is_some();
    if usize::from(has_lags) + usize::from(has_bw) + usize::from(has_auto) > 1 {
        return Err(so_err_to_py(SoError::InvalidInput(
            "hac_mean_test accepts at most one of `lags`, `bandwidth`, or `auto` (mutually exclusive)"
                .to_owned(),
        )));
    }
    let bw = if let Some(l_obj) = lags
        && !l_obj.is_none()
    {
        HacBandwidth::FixedLags(extract_strict_nonneg_usize(l_obj, "lags")?)
    } else if let Some(b_obj) = bandwidth
        && !b_obj.is_none()
    {
        HacBandwidth::FixedBandwidth(extract_strict_scalar_f64(b_obj, "bandwidth")?)
    } else if let Some(auto_name) = auto {
        if auto_name.eq_ignore_ascii_case("nw94")
            || auto_name.eq_ignore_ascii_case("newey_west_1994")
            || auto_name.eq_ignore_ascii_case("newey-west-1994")
        {
            HacBandwidth::AutoNeweyWest1994
        } else if auto_name.eq_ignore_ascii_case("andrews")
            || auto_name.eq_ignore_ascii_case("andrews_1991")
            || auto_name.eq_ignore_ascii_case("andrews-1991")
        {
            HacBandwidth::AutoAndrews1991
        } else {
            let auto_norm = auto_name.to_ascii_lowercase();
            return Err(so_err_to_py(SoError::InvalidInput(format!(
                "invalid HAC auto bandwidth rule '{auto_norm}' (expected 'nw94'/'newey_west_1994' or 'andrews'/'andrews_1991')"
            ))));
        }
    } else {
        HacBandwidth::AutoNeweyWest1994
    };
    let spec = HacSpec {
        kernel: k,
        bandwidth: bw,
    };

    let res = py
        .detach(|| so_infer::hac_mean_test(x_slice, spec, small_sample_adjust))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("mean", res.mean)?;
    out.set_item("se", res.se)?;
    out.set_item("t_stat", res.t_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("long_run_variance", res.long_run_variance)?;
    out.set_item("bandwidth", res.bandwidth)?;
    out.set_item("n", res.n)?;
    Ok(PyHacMeanTestResult::from_dict(out))
}

/// Construct a composable Hájek weighted mean [`Estimate`] aligned to the active retained
/// units of `sample`, rejecting booleans, masked arrays, `Weights::Frequency`, and
/// `MissingPolicy::Propagate`.
#[pyfunction]
#[pyo3(signature = (sample, y, weights = None, weight_type = None, missing = "raise"))]
fn weighted_mean_estimate(
    py: Python<'_>,
    sample: &PySample,
    y: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: &str,
) -> PyResult<PyEstimate> {
    let y_arr = extract_strict_1d_f64(y, "y")?;
    let y_slice = y_arr.as_slice()?;
    let w_vec = match weights {
        Some(obj) if !obj.is_none() => {
            Some(extract_strict_1d_f64(obj, "weights")?.as_slice()?.to_vec())
        }
        _ => None,
    };
    let typed_weights = parse_typed_weights(w_vec, weight_type)?;
    let policy = parse_missing_policy(missing)?;
    let rows = sample.rows.clone();
    let est = py
        .detach(|| so_infer::weighted_mean_estimate(&rows, y_slice, &typed_weights, policy))
        .map_err(so_err_to_py)?;
    Ok(PyEstimate { inner: est })
}

// ============================================================================
// Wave C4: Rubin (1987) / Barnard-Rubin (1999) / D1 & D2 Multiple-Imputation Pooling
// ============================================================================

fn rubin_status_str(status: InferenceStatus) -> &'static str {
    match status {
        InferenceStatus::Ok => "ok",
        InferenceStatus::Degenerate => "degenerate",
        InferenceStatus::UnstableDenominator => "unstable_denominator",
    }
}

fn parse_rubin_config(
    alpha: StrictF64,
    null: StrictF64,
    df_com: Option<StrictF64>,
) -> PyResult<RubinConfig> {
    let mut builder = RubinConfig::builder().with_alpha(alpha.0).with_null(null.0);
    if let Some(df) = df_com {
        builder = builder.with_df_com(Some(df.0));
    }
    so_core::ConfigBuilder::build(builder).map_err(so_err_to_py)
}

fn extract_estimate_list(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Estimate>> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "estimates must be a sequence of statoxide.infer.Estimate objects",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("estimates must be a sequence of statoxide.infer.Estimate objects")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let est = elem.extract::<PyRef<'_, PyEstimate>>().map_err(|_| {
            PyTypeError::new_err("every element of estimates must be an Estimate handle")
        })?;
        out.push(est.inner.clone());
    }
    Ok(out)
}

fn extract_estimate_vec_list(obj: &Bound<'_, PyAny>) -> PyResult<Vec<EstimateVec>> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "estimates must be a sequence of statoxide.infer.EstimateVec objects",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("estimates must be a sequence of statoxide.infer.EstimateVec objects")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let ev = elem.extract::<PyRef<'_, PyEstimateVec>>().map_err(|_| {
            PyTypeError::new_err("every element of estimates must be an EstimateVec handle")
        })?;
        out.push(ev.inner.clone());
    }
    Ok(out)
}

fn extract_q_vecs(q: &Bound<'_, PyAny>) -> PyResult<Vec<Col<f64>>> {
    reject_numpy_masked(q, "q")?;
    if let Ok(arr2) = Array2F64::extract(q) {
        let m_ref = arr2.as_mat_ref()?;
        let (m, k) = (m_ref.nrows(), m_ref.ncols());
        let mut out = Vec::with_capacity(m);
        for l in 0..m {
            out.push(Col::from_fn(k, |j| m_ref[(l, j)]));
        }
        return Ok(out);
    }
    if q.is_instance_of::<PyString>()
        || q.is_instance_of::<PyBytes>()
        || q.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "q must be a 2D (m, k) numeric array or sequence of 1D length-k arrays",
        ));
    }
    let iter = q.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "q must be a 2D (m, k) numeric array or sequence of 1D length-k arrays",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let v = extract_strict_1d_f64(&elem, "q[l]")?;
        let s = v.as_slice()?;
        out.push(Col::from_fn(s.len(), |j| s[j]));
    }
    Ok(out)
}

fn extract_u_mats(u: &Bound<'_, PyAny>) -> PyResult<Vec<Mat<f64>>> {
    reject_numpy_masked(u, "u")?;
    if let Ok(arr3) = u.extract::<PyReadonlyArray3<'_, f64>>() {
        let shape = arr3.shape();
        let (m, k1, k2) = (shape[0], shape[1], shape[2]);
        let view = arr3.as_array();
        let mut out = Vec::with_capacity(m);
        for l in 0..m {
            out.push(Mat::from_fn(k1, k2, |r, c| view[(l, r, c)]));
        }
        return Ok(out);
    }
    if u.is_instance_of::<PyString>()
        || u.is_instance_of::<PyBytes>()
        || u.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "u must be a 3D (m, k, k) numeric array or sequence of 2D (k, k) matrices",
        ));
    }
    let iter = u.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "u must be a 3D (m, k, k) numeric array or sequence of 2D (k, k) matrices",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        validate_numeric_py_input(&elem, "u[l]")?;
        let mh = extract_design_2d(&elem)?;
        let mr = mh.as_mat_ref()?;
        out.push(Mat::from_fn(mr.nrows(), mr.ncols(), |r, c| mr[(r, c)]));
    }
    Ok(out)
}

const RUBIN_SCALAR_KEYS: &[&str] = &[
    "m",
    "pooled_estimate",
    "within_var",
    "between_var",
    "total_var",
    "std_error",
    "lambda_",
    "riv",
    "fmi",
    "df_old",
    "df",
    "df_com",
    "statistic",
    "p_value",
    "conf_int",
    "alpha",
    "null",
    "status",
    "label",
];

/// Frozen scalar multiple-imputation pooling result (`RubinPool::pool_scalar` / `pool_estimates`).
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "RubinScalarResult",
    module = "statoxide.infer"
)]
#[derive(Clone)]
pub(crate) struct PyRubinScalarResult {
    inner: RubinScalarResult,
}

impl PyRubinScalarResult {
    pub(crate) const fn from_inner(inner: RubinScalarResult) -> Self {
        Self { inner }
    }
}

impl PyReadonlyMapping for PyRubinScalarResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RUBIN_SCALAR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("m", self.inner.m)?;
        out.set_item("pooled_estimate", self.inner.pooled_estimate)?;
        out.set_item("within_var", self.inner.within_var)?;
        out.set_item("between_var", self.inner.between_var)?;
        out.set_item("total_var", self.inner.total_var)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("lambda_", self.inner.lambda)?;
        out.set_item("riv", self.inner.riv)?;
        out.set_item("fmi", self.inner.fmi)?;
        out.set_item("df_old", self.inner.df_old)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("df_com", self.inner.df_com)?;
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("p_value", self.inner.p_value)?;
        match self.inner.conf_int {
            Some(ci) => out.set_item("conf_int", conf_int_to_dict(py, ci)?)?,
            None => out.set_item("conf_int", py.None())?,
        }
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("null", self.inner.null)?;
        out.set_item("status", rubin_status_str(self.inner.status))?;
        out.set_item("label", self.inner.label.clone())?;
        Ok(out)
    }
}

#[pymethods]
impl PyRubinScalarResult {
    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    #[getter]
    fn pooled_estimate(&self) -> f64 {
        self.inner.pooled_estimate
    }

    #[getter]
    fn within_var(&self) -> Option<f64> {
        self.inner.within_var
    }

    #[getter]
    fn between_var(&self) -> Option<f64> {
        self.inner.between_var
    }

    #[getter]
    fn total_var(&self) -> Option<f64> {
        self.inner.total_var
    }

    #[getter]
    fn std_error(&self) -> Option<f64> {
        self.inner.std_error
    }

    #[getter]
    fn lambda_(&self) -> Option<f64> {
        self.inner.lambda
    }

    #[getter]
    fn riv(&self) -> Option<f64> {
        self.inner.riv
    }

    #[getter]
    fn fmi(&self) -> Option<f64> {
        self.inner.fmi
    }

    #[getter]
    fn df_old(&self) -> Option<f64> {
        self.inner.df_old
    }

    #[getter]
    fn df(&self) -> Option<f64> {
        self.inner.df
    }

    #[getter]
    fn df_com(&self) -> Option<f64> {
        self.inner.df_com
    }

    #[getter]
    fn statistic(&self) -> Option<f64> {
        self.inner.statistic
    }

    #[getter]
    fn p_value(&self) -> Option<f64> {
        self.inner.p_value
    }

    #[getter]
    fn conf_int(&self) -> Option<PyConfInt> {
        self.inner.conf_int.map(|inner| PyConfInt { inner })
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn null(&self) -> f64 {
        self.inner.null
    }

    #[getter]
    fn status(&self) -> &'static str {
        rubin_status_str(self.inner.status)
    }

    #[getter]
    fn label(&self) -> Option<&str> {
        self.inner.label.as_deref()
    }

    /// Extended degrees of freedom (`inf` when `status == 'ok'` and `df` is `None`, else `nan`).
    fn df_extended(&self) -> f64 {
        self.inner.df()
    }

    /// Extended relative increase in variance (`inf` when `status == 'ok'` and `riv` is `None`).
    fn riv_extended(&self) -> f64 {
        self.inner.riv()
    }

    /// Export a structured JSON-finite `EvidenceReport` dict (`schema_version == 1`).
    #[pyo3(signature = (label = ""), text_signature = "($self, label='')")]
    fn evidence<'py>(&self, py: Python<'py>, label: &str) -> PyResult<Bound<'py, PyDict>> {
        let rep = self.inner.to_evidence_report(label);
        evidence_report_to_pydict(py, &rep)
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
            "RubinScalarResult(m={}, pooled_estimate={:.6}, status='{}')",
            self.inner.m,
            self.inner.pooled_estimate,
            rubin_status_str(self.inner.status)
        )
    }
}

const RUBIN_WALD_KEYS: &[&str] = &["method", "statistic", "df1", "df2", "p_value", "riv", "m"];

/// Frozen multivariate $D_1$ or $D_2$ pooled Wald test result.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "RubinWaldResult",
    module = "statoxide.infer"
)]
#[derive(Clone)]
pub(crate) struct PyRubinWaldResult {
    inner: RubinWaldResult,
}

impl PyReadonlyMapping for PyRubinWaldResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RUBIN_WALD_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("method", self.inner.method.as_str())?;
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("df1", self.inner.df1)?;
        out.set_item("df2", self.inner.df2)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("riv", self.inner.riv)?;
        out.set_item("m", self.inner.m)?;
        Ok(out)
    }
}

#[pymethods]
impl PyRubinWaldResult {
    #[getter]
    fn method(&self) -> &str {
        self.inner.method.as_str()
    }

    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn df1(&self) -> f64 {
        self.inner.df1
    }

    #[getter]
    fn df2(&self) -> Option<f64> {
        self.inner.df2
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn riv(&self) -> f64 {
        self.inner.riv
    }

    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    /// Extended denominator degrees of freedom (`inf` when `df2` is `None`).
    fn df2_extended(&self) -> f64 {
        self.inner.df2()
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
            "RubinWaldResult(method='{}', statistic={:.6}, df1={:.1}, p_value={:.4e})",
            self.inner.method, self.inner.statistic, self.inner.df1, self.inner.p_value
        )
    }
}

const RUBIN_MULTIVAR_KEYS: &[&str] = &[
    "m",
    "dim",
    "names",
    "pooled_estimate",
    "within_cov",
    "between_cov",
    "total_cov",
    "coords",
    "alpha",
    "df_com",
];

/// Frozen multivariate multiple-imputation pooling result (`RubinPool::pool_multivar` / `pool_estimate_vecs`).
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "RubinMultivarResult",
    module = "statoxide.infer"
)]
#[derive(Clone)]
pub(crate) struct PyRubinMultivarResult {
    inner: RubinMultivarResult,
}

impl PyRubinMultivarResult {
    pub(crate) const fn from_inner(inner: RubinMultivarResult) -> Self {
        Self { inner }
    }
}

impl PyReadonlyMapping for PyRubinMultivarResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RUBIN_MULTIVAR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("m", self.inner.m)?;
        out.set_item("dim", self.inner.dim)?;
        out.set_item("names", self.inner.names.clone())?;
        let est: Vec<f64> = (0..self.inner.dim)
            .map(|i| self.inner.pooled_estimate[i])
            .collect();
        out.set_item("pooled_estimate", vec_f64_to_pyarray1(py, est))?;
        out.set_item(
            "within_cov",
            mat_to_pyarray2(py, self.inner.within_cov.as_ref())?,
        )?;
        out.set_item(
            "between_cov",
            mat_to_pyarray2(py, self.inner.between_cov.as_ref())?,
        )?;
        out.set_item(
            "total_cov",
            mat_to_pyarray2(py, self.inner.total_cov.as_ref())?,
        )?;
        let coords = PyList::empty(py);
        for c in &self.inner.coords {
            coords.append(Py::new(py, PyRubinScalarResult::from_inner(c.clone()))?)?;
        }
        out.set_item("coords", coords)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("df_com", self.inner.df_com)?;
        Ok(out)
    }
}

#[pymethods]
impl PyRubinMultivarResult {
    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn pooled_estimate<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let est: Vec<f64> = (0..self.inner.dim)
            .map(|i| self.inner.pooled_estimate[i])
            .collect();
        vec_f64_to_pyarray1(py, est)
    }

    #[getter]
    fn within_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.within_cov.as_ref())
    }

    #[getter]
    fn between_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.between_cov.as_ref())
    }

    #[getter]
    fn total_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.total_cov.as_ref())
    }

    #[getter]
    fn coords(&self) -> Vec<PyRubinScalarResult> {
        self.inner
            .coords
            .iter()
            .cloned()
            .map(PyRubinScalarResult::from_inner)
            .collect()
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn df_com(&self) -> Option<f64> {
        self.inner.df_com
    }

    /// Render coordinate-wise pooled estimates as a `SummaryTable`.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary_table())
    }

    /// Multivariate Li-Raghunathan-Rubin (1991) $D_1$ Wald test of $H_0: Q = \text{null}$.
    #[pyo3(signature = (null = None), text_signature = "($self, null=None)")]
    fn test_d1(
        &self,
        py: Python<'_>,
        null: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRubinWaldResult> {
        let null_vec = match null.filter(|o| !o.is_none()) {
            Some(obj) => extract_strict_1d_f64(obj, "null")?.as_slice()?.to_vec(),
            None => vec![0.0; self.inner.dim],
        };
        let res = py
            .detach(|| self.inner.test_d1(&null_vec))
            .map_err(so_err_to_py)?;
        Ok(PyRubinWaldResult { inner: res })
    }

    /// Multivariate $D_1$ linear-contrast test of $H_0: C Q = c_0$.
    #[pyo3(signature = (contrast_mat, c0 = None), text_signature = "($self, contrast_mat, c0=None)")]
    fn test_d1_contrast(
        &self,
        py: Python<'_>,
        contrast_mat: &Bound<'_, PyAny>,
        c0: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRubinWaldResult> {
        validate_numeric_py_input(contrast_mat, "contrast_mat")?;
        let ch = extract_design_2d(contrast_mat)?;
        let cr = ch.as_mat_ref()?;
        let c0_vec = match c0.filter(|o| !o.is_none()) {
            Some(obj) => extract_strict_1d_f64(obj, "c0")?.as_slice()?.to_vec(),
            None => vec![0.0; cr.nrows()],
        };
        let res = py
            .detach(|| self.inner.test_d1_contrast(cr, &c0_vec))
            .map_err(so_err_to_py)?;
        Ok(PyRubinWaldResult { inner: res })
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
            "RubinMultivarResult(m={}, dim={})",
            self.inner.m, self.inner.dim
        )
    }
}

/// Pool $m \ge 2$ scalar point estimates `q` and within-imputation variances `u` via Rubin's
/// (1987) rules with optional Barnard-Rubin (1999) small-sample `df_com` adjustment.
#[pyfunction]
#[pyo3(
    signature = (q, u, *, alpha = StrictF64(0.05), null = StrictF64(0.0), df_com = None),
    text_signature = "(q, u, *, alpha=0.05, null=0.0, df_com=None)"
)]
fn pool_rubin_scalar(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    alpha: StrictF64,
    null: StrictF64,
    df_com: Option<StrictF64>,
) -> PyResult<PyRubinScalarResult> {
    let q_arr = extract_strict_1d_f64(q, "q")?;
    let u_arr = extract_strict_1d_f64(u, "u")?;
    let qs = q_arr.as_slice()?;
    let us = u_arr.as_slice()?;
    let cfg = parse_rubin_config(alpha, null, df_com)?;
    let inner = py
        .detach(|| RubinPool::pool_scalar(qs, us, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRubinScalarResult::from_inner(inner))
}

/// Pool $m \ge 2$ composable `Estimate` handles evaluated under the requested variance design.
#[pyfunction]
#[pyo3(
    signature = (
        estimates,
        vcov = "hc0",
        *,
        alpha = StrictF64(0.05),
        null = StrictF64(0.0),
        df_com = None,
        psd_policy = "clip_zero",
        kernel = None,
        lags = None,
        bandwidth = None,
        auto = None,
    ),
    text_signature = "(estimates, vcov='hc0', *, alpha=0.05, null=0.0, df_com=None, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full InferenceRequest + RubinConfig Python keyword surface"
)]
fn pool_rubin_estimates(
    py: Python<'_>,
    estimates: &Bound<'_, PyAny>,
    vcov: &str,
    alpha: StrictF64,
    null: StrictF64,
    df_com: Option<StrictF64>,
    psd_policy: &str,
    kernel: Option<&str>,
    lags: Option<&Bound<'_, PyAny>>,
    bandwidth: Option<&Bound<'_, PyAny>>,
    auto: Option<&str>,
) -> PyResult<PyRubinScalarResult> {
    let ests = extract_estimate_list(estimates)?;
    let req = parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
    let cfg = parse_rubin_config(alpha, null, df_com)?;
    let inner = py
        .detach(|| RubinPool::pool_estimates(&ests, &req, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRubinScalarResult::from_inner(inner))
}

/// Pool $m \ge 2$ parameter vectors `q` and within-imputation covariance matrices `u`.
#[pyfunction]
#[pyo3(
    signature = (q, u, *, names = None, alpha = StrictF64(0.05), null = StrictF64(0.0), df_com = None),
    text_signature = "(q, u, *, names=None, alpha=0.05, null=0.0, df_com=None)"
)]
fn pool_rubin_multivar(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    names: Option<Vec<String>>,
    alpha: StrictF64,
    null: StrictF64,
    df_com: Option<StrictF64>,
) -> PyResult<PyRubinMultivarResult> {
    let q_vecs = extract_q_vecs(q)?;
    let u_mats = extract_u_mats(u)?;
    let cfg = parse_rubin_config(alpha, null, df_com)?;
    let inner = py
        .detach(|| RubinPool::pool_multivar(&q_vecs, &u_mats, names.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRubinMultivarResult::from_inner(inner))
}

/// Pool $m \ge 2$ composable `EstimateVec` handles under the requested variance design.
#[pyfunction]
#[pyo3(
    signature = (
        estimates,
        vcov = "hc0",
        *,
        alpha = StrictF64(0.05),
        null = StrictF64(0.0),
        df_com = None,
        psd_policy = "clip_zero",
        kernel = None,
        lags = None,
        bandwidth = None,
        auto = None,
    ),
    text_signature = "(estimates, vcov='hc0', *, alpha=0.05, null=0.0, df_com=None, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full InferenceRequest + RubinConfig Python keyword surface"
)]
fn pool_rubin_estimate_vecs(
    py: Python<'_>,
    estimates: &Bound<'_, PyAny>,
    vcov: &str,
    alpha: StrictF64,
    null: StrictF64,
    df_com: Option<StrictF64>,
    psd_policy: &str,
    kernel: Option<&str>,
    lags: Option<&Bound<'_, PyAny>>,
    bandwidth: Option<&Bound<'_, PyAny>>,
    auto: Option<&str>,
) -> PyResult<PyRubinMultivarResult> {
    let ests = extract_estimate_vec_list(estimates)?;
    let req = parse_infer_request(vcov, alpha, null, kernel, lags, bandwidth, auto, psd_policy)?;
    let cfg = parse_rubin_config(alpha, null, df_com)?;
    let inner = py
        .detach(|| RubinPool::pool_estimate_vecs(&ests, req.vcov, req.psd_policy, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRubinMultivarResult::from_inner(inner))
}

/// Direct multivariate $D_1$ pooled Wald test of $H_0: Q = \text{null}$ across $m \ge 2$
/// imputation vectors and within-imputation covariance matrices.
#[pyfunction]
#[pyo3(
    signature = (q, u, null = None, *, alpha = StrictF64(0.05), df_com = None),
    text_signature = "(q, u, null=None, *, alpha=0.05, df_com=None)"
)]
fn pool_rubin_d1(
    py: Python<'_>,
    q: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    null: Option<&Bound<'_, PyAny>>,
    alpha: StrictF64,
    df_com: Option<StrictF64>,
) -> PyResult<PyRubinWaldResult> {
    let q_vecs = extract_q_vecs(q)?;
    let u_mats = extract_u_mats(u)?;
    let k = q_vecs.first().map_or(0, Col::len);
    let null_vec = match null.filter(|o| !o.is_none()) {
        Some(obj) => extract_strict_1d_f64(obj, "null")?.as_slice()?.to_vec(),
        None => vec![0.0; k],
    };
    let cfg = parse_rubin_config(alpha, StrictF64(0.0), df_com)?;
    let inner = py
        .detach(|| RubinPool::pool_d1(&q_vecs, &u_mats, &null_vec, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRubinWaldResult { inner })
}

/// Li-Meng-Raghunathan-Rubin (1991) $D_2$ pooled test combining $m \ge 2$ scalar $\chi^2_k$
/// Wald statistics across imputations.
#[pyfunction]
#[pyo3(signature = (d_stats, k), text_signature = "(d_stats, k)")]
fn pool_rubin_d2(
    py: Python<'_>,
    d_stats: &Bound<'_, PyAny>,
    k: StrictUsize,
) -> PyResult<PyRubinWaldResult> {
    let arr = extract_strict_1d_f64(d_stats, "d_stats")?;
    let ds = arr.as_slice()?;
    let inner = py
        .detach(|| RubinPool::pool_d2(ds, k.0))
        .map_err(so_err_to_py)?;
    Ok(PyRubinWaldResult { inner })
}

/// Pool joint Wald $\chi^2_k$ statistics from $m \ge 2$ `EstimateVec` handles via $D_2$.
#[pyfunction]
#[pyo3(
    signature = (
        estimates,
        null = None,
        vcov = "hc0",
        *,
        alpha = StrictF64(0.05),
        psd_policy = "clip_zero",
        kernel = None,
        lags = None,
        bandwidth = None,
        auto = None,
    ),
    text_signature = "(estimates, null=None, vcov='hc0', *, alpha=0.05, psd_policy='clip_zero', kernel=None, lags=None, bandwidth=None, auto=None)"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors full InferenceRequest + D2 Python keyword surface"
)]
fn pool_rubin_d2_estimate_vecs(
    py: Python<'_>,
    estimates: &Bound<'_, PyAny>,
    null: Option<&Bound<'_, PyAny>>,
    vcov: &str,
    alpha: StrictF64,
    psd_policy: &str,
    kernel: Option<&str>,
    lags: Option<&Bound<'_, PyAny>>,
    bandwidth: Option<&Bound<'_, PyAny>>,
    auto: Option<&str>,
) -> PyResult<PyRubinWaldResult> {
    let ests = extract_estimate_vec_list(estimates)?;
    let k = ests.first().map_or(0, EstimateVec::len);
    let null_vec = match null.filter(|o| !o.is_none()) {
        Some(obj) => extract_strict_1d_f64(obj, "null")?.as_slice()?.to_vec(),
        None => vec![0.0; k],
    };
    let req = parse_infer_request(
        vcov,
        alpha,
        StrictF64(0.0),
        kernel,
        lags,
        bandwidth,
        auto,
        psd_policy,
    )?;
    let inner = py
        .detach(|| RubinPool::pool_d2_estimate_vecs(&ests, &null_vec, req.vcov, alpha.0))
        .map_err(so_err_to_py)?;
    Ok(PyRubinWaldResult { inner })
}

pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "infer")?;
    sub.add_class::<PySample>()?;
    sub.add_class::<PyPreparedFeOls>()?;
    sub.add_class::<PyOlsStage>()?;
    sub.add_class::<PyLogitStage>()?;
    sub.add_class::<PyGlmStage>()?;
    sub.add_class::<PyMStage>()?;
    sub.add_class::<PyGeneratedColumn>()?;
    sub.add_class::<PyEstimate>()?;
    sub.add_class::<PyEstimateVec>()?;
    sub.add_class::<PyJointVcovReport>()?;
    sub.add_class::<PyJointWaldResult>()?;
    sub.add_class::<PySimultaneousCiResult>()?;
    sub.add_class::<PyInferenceComparison>()?;
    sub.add_class::<PyResamplingPlan>()?;
    sub.add_class::<PyBootstrapEstimate>()?;
    sub.add_class::<PyBootstrapJointEstimate>()?;
    sub.add_class::<PyPosteriorEstimate>()?;
    sub.add_class::<PyConfInt>()?;
    sub.add_class::<PyDenominatorCheck>()?;
    sub.add_class::<PyLeafInfo>()?;
    sub.add_class::<PyInference>()?;
    sub.add_class::<PyExplanation>()?;
    sub.add_class::<PyRubinScalarResult>()?;
    sub.add_class::<PyRubinWaldResult>()?;
    sub.add_class::<PyRubinMultivarResult>()?;
    sub.add_class::<PyHacMeanTestResult>()?;
    sub.add_function(wrap_pyfunction!(sample, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_from_ids, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compare_inference, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mean_generated, &sub)?)?;
    sub.add_function(wrap_pyfunction!(residual_mean_values, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ess_basic_matrix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hac_mean_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(weighted_mean_estimate, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pool_rubin_scalar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pool_rubin_estimates, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pool_rubin_multivar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pool_rubin_estimate_vecs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pool_rubin_d1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pool_rubin_d2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pool_rubin_d2_estimate_vecs, &sub)?)?;
    parent.add_submodule(&sub)?;
    Ok(())
}
