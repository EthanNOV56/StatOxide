//! Python bindings (`statoxide.survival`) for `so-survival`.
//!
//! Exposes zero-copy NumPy and Arrow PyCapsule tabular wrappers with GIL release
//! (`py.detach`) for Kaplan–Meier, Nelson–Aalen, Fleming–Harrington, $K$-sample
//! stratified weighted Log-Rank / Fleming–Harrington tests, Cox Proportional Hazards
//! (array & formula), Andersen–Gill time-varying Cox, Grambsch–Therneau `cox_zph_test`,
//! parametric AFT (right/left/interval-censored), Royston–Parmar spline models,
//! Aalen–Johansen CIF, Fine & Gray subdistribution hazards, and survival metrics
//! (Harrell's C-index, Uno IPCW C-index, IPCW Brier / IBS, time-dependent ROC-AUC).

use std::sync::Arc;

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList};
use so_core::{ColumnView, MissingPolicy, ModelColumn, SoError, Table};
use so_linalg::{Mat, mat_vec_mul, validate_finite_mat};
use so_survival::{
    AalenAdditiveModel, AalenConfig, AalenFit, AalenJohansen, AalenJohansenFit, AalenWeightKind,
    AftConfig, AftFamily, AftFit, AftModel, ConcordanceResult, CoxConfig, CoxPhFit, CoxPhModel,
    CoxTimeVarying, CoxTimeVaryingFit, CoxZphResult, CoxnetConfig, CoxnetModel, CureLatency,
    CvCoxnetConfig, CvCoxnetResult, FineGrayConfig, FineGrayFit, FineGrayModel, FlemingHarrington,
    FlemingHarringtonFit, FrailtyDist, KaplanMeier, KaplanMeierFit, KmCiMethod, LogRankTestResult,
    LogRankWeight, McfResult, MixtureCureConfig, MixtureCureFit, MixtureCureModel, MultiStateAjFit,
    MultiStateCoxConfig, MultiStateCoxFit, MultiStateEpisode, MultiStateModel,
    MultiStateRmstResult, NelsonAalen, NelsonAalenFit, RandomSurvivalForest, RecurrentConfig,
    RecurrentEventFit, RecurrentEventModel, RecurrentMethod, RmstResult, RoystonParmarConfig,
    RoystonParmarFit, RoystonParmarModel, RoystonParmarScale, RsfConfig, RsfSampleMode,
    RsfSplitRule, RsfSplitSearch, SharedFrailtyConfig, SharedFrailtyCox, SharedFrailtyFit,
    StateOccupationResult, StratumBaseline, SurvCalibMethod, SurvivalCalibrationResult, TieMethod,
    TransitionCovariateMode, TransitionCoxEntry, TransitionGraph, TurnbullConfig, TurnbullFit,
    TurnbullNpmle, ZphTransform, cv_coxnet as core_cv_coxnet, mcf_ghosh_lin as core_mcf_ghosh_lin,
    mcf_nelson_aalen as core_mcf_nelson_aalen, survival_calibration as core_survival_calibration,
};

use crate::arrow_bridge::extract_table;
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_bool_vec, extract_design_2d, extract_usize_vec,
    is_tabular_object, mat_to_pyarray2, vec_f64_to_pyarray1, vec_mat_to_pyarray3,
    vec_usize_to_pyarray1, vec_vec_f64_to_pyarray2,
};
use crate::result_common::{
    ParsedVcovOverride, PyHypothesisTestResult, PyReadonlyMapping, PyRichFit, PySummaryTable,
    compute_confint_matrix, define_frozen_mapping_handle, extract_array1_f64_no_bool,
    extract_design_2d_no_bool, extract_f64_no_bool_py, extract_f64_vec_no_bool,
    extract_opt_f64_no_bool_py, extract_opt_usize_no_bool, extract_opt_usize_no_bool_py,
    extract_strict_bool_py, extract_u64_no_bool_py, extract_usize_no_bool_py,
    extract_usize_vec_no_bool, is_py_or_np_bool, mapping_contains, mapping_get, mapping_getitem,
    mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_values,
    parse_opt_missing_policy, predictor_only_encoding, reject_bool_sequence, weight_kind_label,
};
use crate::{
    conf_int_to_dict, conf_ints_to_pylist, hypothesis_test_to_dict, parse_typed_weights,
    so_err_to_py,
};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

fn parse_km_ci_method(name: &str) -> PyResult<KmCiMethod> {
    match name.to_ascii_lowercase().as_str() {
        "loglog" | "log-log" | "log_log" => Ok(KmCiMethod::LogLog),
        "linear" | "plain" => Ok(KmCiMethod::Linear),
        "log" => Ok(KmCiMethod::Log),
        other => Err(PyValueError::new_err(format!(
            "invalid ci_method `{other}` (expected 'loglog', 'linear', or 'log')"
        ))),
    }
}

fn km_ci_method_label(method: KmCiMethod) -> &'static str {
    match method {
        KmCiMethod::LogLog => "loglog",
        KmCiMethod::Linear => "linear",
        KmCiMethod::Log => "log",
    }
}

fn parse_logrank_weight(name: &str, rho: f64, gamma: f64) -> PyResult<LogRankWeight> {
    match name.to_ascii_lowercase().as_str() {
        "logrank" | "log-rank" | "log_rank" | "mantel_haenszel" | "mh" => {
            if rho != 0.0 || gamma != 0.0 {
                Ok(LogRankWeight::FlemingHarrington { rho, gamma })
            } else {
                Ok(LogRankWeight::LogRank)
            }
        }
        "wilcoxon" | "wilcoxon_breslow" | "wilcoxon-breslow" | "gehan" | "breslow" => {
            Ok(LogRankWeight::WilcoxonBreslow)
        }
        "tarone_ware" | "tarone-ware" | "tw" => Ok(LogRankWeight::TaroneWare),
        "peto" | "peto_peto" | "peto-peto" => Ok(LogRankWeight::PetoPeto),
        "fleming_harrington" | "fleming-harrington" | "fh" | "g_rho_gamma" => {
            Ok(LogRankWeight::FlemingHarrington { rho, gamma })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid log-rank weight `{other}` (expected 'logrank', 'wilcoxon', 'tarone_ware', 'peto_peto', or 'fleming_harrington')"
        ))),
    }
}

pub(crate) fn parse_tie_method(name: &str) -> PyResult<TieMethod> {
    match name.to_ascii_lowercase().as_str() {
        "efron" => Ok(TieMethod::Efron),
        "breslow" => Ok(TieMethod::Breslow),
        "exact" => Ok(TieMethod::Exact),
        other => Err(PyValueError::new_err(format!(
            "invalid ties `{other}` (expected 'efron', 'breslow', or 'exact')"
        ))),
    }
}

fn tie_method_label(method: TieMethod) -> &'static str {
    match method {
        TieMethod::Efron => "efron",
        TieMethod::Breslow => "breslow",
        TieMethod::Exact => "exact",
    }
}

fn parse_zph_transform(name: &str) -> PyResult<ZphTransform> {
    match name.to_ascii_lowercase().as_str() {
        "km" | "kaplan_meier" | "kaplan-meier" => Ok(ZphTransform::KaplanMeier),
        "rank" => Ok(ZphTransform::Rank),
        "identity" | "linear" => Ok(ZphTransform::Identity),
        "log" => Ok(ZphTransform::Log),
        other => Err(PyValueError::new_err(format!(
            "invalid transform `{other}` (expected 'km', 'rank', 'identity', or 'log')"
        ))),
    }
}

fn zph_transform_label(tf: ZphTransform) -> &'static str {
    match tf {
        ZphTransform::KaplanMeier => "km",
        ZphTransform::Rank => "rank",
        ZphTransform::Identity => "identity",
        ZphTransform::Log => "log",
    }
}

fn parse_aft_family(name: &str, knots: Option<Vec<f64>>) -> PyResult<AftFamily> {
    match name.to_ascii_lowercase().as_str() {
        "weibull" => Ok(AftFamily::Weibull),
        "exponential" | "exp" => Ok(AftFamily::Exponential),
        "lognormal" | "log_normal" | "log-normal" => Ok(AftFamily::LogNormal),
        "loglogistic" | "log_logistic" | "log-logistic" => Ok(AftFamily::LogLogistic),
        "generalized_gamma" | "generalized-gamma" | "gengamma" | "gen_gamma" => {
            Ok(AftFamily::GeneralizedGamma)
        }
        "piecewise_exponential" | "piecewise-exponential" | "piecewise" | "pwexp" => {
            let k = knots.ok_or_else(|| {
                PyValueError::new_err(
                    "family='piecewise_exponential' requires `knots` (strictly increasing positive boundaries)",
                )
            })?;
            Ok(AftFamily::PiecewiseExponential { knots: k })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid AFT family `{other}` (expected 'weibull', 'exponential', 'lognormal', 'loglogistic', 'generalized_gamma', or 'piecewise_exponential')"
        ))),
    }
}

fn aft_family_label(family: &AftFamily) -> &'static str {
    match family {
        AftFamily::Weibull => "weibull",
        AftFamily::Exponential => "exponential",
        AftFamily::LogNormal => "lognormal",
        AftFamily::LogLogistic => "loglogistic",
        AftFamily::GeneralizedGamma => "generalized_gamma",
        AftFamily::PiecewiseExponential { .. } => "piecewise_exponential",
    }
}

fn parse_rp_scale(name: &str) -> PyResult<RoystonParmarScale> {
    match name.to_ascii_lowercase().as_str() {
        "hazard" | "ph" => Ok(RoystonParmarScale::Hazard),
        "odds" | "po" => Ok(RoystonParmarScale::Odds),
        "normal" | "probit" => Ok(RoystonParmarScale::Normal),
        other => Err(PyValueError::new_err(format!(
            "invalid Royston-Parmar scale `{other}` (expected 'hazard', 'odds', or 'normal')"
        ))),
    }
}

fn rp_scale_label(scale: RoystonParmarScale) -> &'static str {
    match scale {
        RoystonParmarScale::Hazard => "hazard",
        RoystonParmarScale::Odds => "odds",
        RoystonParmarScale::Normal => "normal",
    }
}

fn extract_table_id_col(table: &Table, col_name: &str) -> PyResult<Vec<usize>> {
    let view = table.as_view();
    let col = view.column(col_name).map_err(so_err_to_py)?;
    match col {
        ColumnView::I64(vals) => vals
            .iter()
            .map(|&v| {
                usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!(
                        "id column `{col_name}` must contain non-negative integers, got {v}"
                    ))
                })
            })
            .collect(),
        ColumnView::Categorical { codes, .. } => codes
            .iter()
            .map(|&c| {
                usize::try_from(c).map_err(|_| {
                    PyValueError::new_err(format!(
                        "categorical id column `{col_name}` contains missing code {c}"
                    ))
                })
            })
            .collect(),
        ColumnView::F64(vals) => vals
            .iter()
            .map(|&v| {
                if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
                    Err(PyValueError::new_err(format!(
                        "id column `{col_name}` must contain non-negative integer values, got {v}"
                    )))
                } else {
                    Ok(v as usize)
                }
            })
            .collect(),
        ColumnView::Bool(vals) => Ok(vals.iter().map(|&b| usize::from(b)).collect()),
    }
}

fn extract_opt_id_with_table(
    obj: Option<&Bound<'_, PyAny>>,
    table: Option<&Table>,
) -> PyResult<Option<Vec<usize>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if let Some(tbl) = table
        && let Ok(col_name) = val.extract::<String>()
    {
        return Ok(Some(extract_table_id_col(tbl, &col_name)?));
    }
    Ok(Some(extract_usize_vec(val)?))
}

fn extract_opt_weights_with_table(
    obj: Option<&Bound<'_, PyAny>>,
    table: Option<&Table>,
) -> PyResult<Option<Vec<f64>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if let Some(tbl) = table
        && let Ok(col_name) = val.extract::<String>()
    {
        let col = tbl.as_view().f64_column(&col_name).map_err(so_err_to_py)?;
        return Ok(Some(col.to_vec()));
    }
    Ok(Some(Array1F64::extract(val)?.as_slice()?.to_vec()))
}

fn diag_se_from_mat(m: &so_linalg::Mat<f64>) -> Vec<f64> {
    let p = m.nrows().min(m.ncols());
    (0..p).map(|j| m[(j, j)].max(0.0).sqrt()).collect()
}

enum SurvPredInput<'py> {
    Matrix(Array2F64<'py>),
    Table(Table),
}

fn extract_surv_pred_input<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<SurvPredInput<'py>> {
    if is_tabular_object(obj)? {
        return Ok(SurvPredInput::Table(extract_table(py, obj)?));
    }
    if let Ok(m) = Array2F64::extract(obj) {
        return Ok(SurvPredInput::Matrix(m));
    }
    if let Ok(tbl) = extract_table(py, obj) {
        return Ok(SurvPredInput::Table(tbl));
    }
    let m = extract_design_2d(obj)?;
    Ok(SurvPredInput::Matrix(m))
}

fn resolve_cox_predict_matrix(fit: &CoxPhFit, tbl: &Table) -> so_core::SoResult<Mat<f64>> {
    let enc = fit.encoding.as_ref().ok_or_else(|| {
        SoError::UnsupportedOperation(
            "CoxPhResult.predict on a table/DataFrame requires a model fit via `fit_cox_ph_formula`"
                .to_owned(),
        )
    })?;
    let pred_enc = predictor_only_encoding(enc, false, false);
    let dm_new = pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
    if fit.dropped_intercept && dm_new.col_names.first().is_some_and(|c| c == "(Intercept)") {
        let p_eff = dm_new.ncols().saturating_sub(1);
        Ok(Mat::from_fn(dm_new.nrows(), p_eff, |i, j| {
            dm_new.x[(i, j + 1)]
        }))
    } else {
        Ok(dm_new.x)
    }
}

fn resolve_aft_predict_matrix(fit: &AftFit, tbl: &Table) -> so_core::SoResult<Mat<f64>> {
    let enc = fit.encoding.as_ref().ok_or_else(|| {
        SoError::UnsupportedOperation(
            "AftResult.predict on a table/DataFrame requires a model fit via `fit_aft_formula`"
                .to_owned(),
        )
    })?;
    let pred_enc = predictor_only_encoding(enc, false, false);
    let dm_new = pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
    if dm_new.col_names.first().is_some_and(|c| c == "(Intercept)") {
        let p_eff = dm_new.ncols().saturating_sub(1);
        Ok(Mat::from_fn(dm_new.nrows(), p_eff, |i, j| {
            dm_new.x[(i, j + 1)]
        }))
    } else {
        Ok(dm_new.x)
    }
}

fn extract_opt_typed_weights(
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    table: Option<&Table>,
) -> PyResult<so_core::Weights> {
    let raw = extract_opt_weights_with_table(weights, table)?;
    parse_typed_weights(raw, weight_type)
}

// ============================================================================
// Result struct -> Python dict converters
// ============================================================================

fn rmst_to_dict<'py>(py: Python<'py>, r: RmstResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("tau", r.tau)?;
    out.set_item("rmst", r.rmst)?;
    out.set_item("variance", r.variance)?;
    out.set_item("std_err", r.std_error)?;
    out.set_item("conf_int", conf_int_to_dict(py, r.conf_int)?)?;
    Ok(out)
}

fn stratum_baseline_to_dict<'py>(
    py: Python<'py>,
    b: &StratumBaseline,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("stratum_id", b.stratum_id)?;
    out.set_item("timeline", vec_f64_to_pyarray1(py, b.timeline.clone()))?;
    out.set_item(
        "cumulative_hazard",
        vec_f64_to_pyarray1(py, b.cumulative_hazard.clone()),
    )?;
    out.set_item(
        "centered_cumulative_hazard",
        vec_f64_to_pyarray1(py, b.centered_cumulative_hazard.clone()),
    )?;
    out.set_item(
        "baseline_survival",
        vec_f64_to_pyarray1(py, b.baseline_survival.clone()),
    )?;
    Ok(out)
}

fn baselines_to_pylist<'py>(
    py: Python<'py>,
    baselines: &[StratumBaseline],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for b in baselines {
        list.append(stratum_baseline_to_dict(py, b)?)?;
    }
    Ok(list)
}

fn cox_ph_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &CoxPhFit,
    pred_ph: Option<&[f64]>,
    pred_lp: Option<&[f64]>,
    pred_surv: Option<&Mat<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let naive_se = diag_se_from_mat(&fit.naive_vcov);
    let robust_se = diag_se_from_mat(&fit.robust_vcov);
    let (base_times, base_cum_haz, base_centered_cum_haz, base_surv) =
        if let Some(first) = fit.baseline_hazards.first() {
            (
                first.timeline.as_slice(),
                first.cumulative_hazard.as_slice(),
                first.centered_cumulative_hazard.as_slice(),
                first.baseline_survival.as_slice(),
            )
        } else {
            (&[][..], &[][..], &[][..], &[][..])
        };
    let baselines_py = baselines_to_pylist(py, &fit.baseline_hazards)?;
    let out = PyDict::new(py);
    out.set_item("coef", PyArray1::from_slice(py, &fit.coefficients))?;
    out.set_item(
        "hazard_ratios",
        PyArray1::from_slice(py, &fit.hazard_ratios),
    )?;
    out.set_item("se", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("naive_se", vec_f64_to_pyarray1(py, naive_se))?;
    out.set_item("robust_se", vec_f64_to_pyarray1(py, robust_se))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("naive_vcov", mat_to_pyarray2(py, fit.naive_vcov.as_ref())?)?;
    out.set_item(
        "robust_vcov",
        mat_to_pyarray2(py, fit.robust_vcov.as_ref())?,
    )?;
    out.set_item("z_stats", PyArray1::from_slice(py, &fit.z_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item(
        "hazard_ratio_conf_int",
        conf_ints_to_pylist(py, &fit.hazard_ratio_conf_int)?,
    )?;
    out.set_item("log_likelihood", fit.log_partial_likelihood)?;
    out.set_item("null_log_likelihood", fit.null_log_partial_likelihood)?;
    out.set_item("concordance", fit.concordance)?;
    out.set_item("lr_test", hypothesis_test_to_dict(py, fit.lr_test.clone())?)?;
    out.set_item(
        "wald_test",
        hypothesis_test_to_dict(py, fit.wald_test.clone())?,
    )?;
    out.set_item(
        "score_test",
        hypothesis_test_to_dict(py, fit.score_test.clone())?,
    )?;
    out.set_item("baseline_times", PyArray1::from_slice(py, base_times))?;
    out.set_item(
        "baseline_cum_hazard",
        PyArray1::from_slice(py, base_cum_haz),
    )?;
    out.set_item(
        "baseline_centered_cum_hazard",
        PyArray1::from_slice(py, base_centered_cum_haz),
    )?;
    out.set_item("baseline_survival", PyArray1::from_slice(py, base_surv))?;
    out.set_item("baseline_hazards", baselines_py)?;
    out.set_item(
        "martingale_residuals",
        PyArray1::from_slice(py, &fit.martingale_residuals),
    )?;
    out.set_item(
        "deviance_residuals",
        PyArray1::from_slice(py, &fit.deviance_residuals),
    )?;
    out.set_item(
        "score_residuals",
        mat_to_pyarray2(py, fit.score_residuals.as_ref())?,
    )?;
    out.set_item(
        "schoenfeld_times",
        PyArray1::from_slice(py, &fit.schoenfeld_times),
    )?;
    out.set_item(
        "schoenfeld_residuals",
        mat_to_pyarray2(py, fit.schoenfeld_residuals.as_ref())?,
    )?;
    out.set_item(
        "scaled_schoenfeld_residuals",
        mat_to_pyarray2(py, fit.scaled_schoenfeld_residuals.as_ref())?,
    )?;
    out.set_item("x_mean", PyArray1::from_slice(py, &fit.x_mean))?;
    out.set_item("feature_names", fit.col_names.clone())?;
    out.set_item("ties", tie_method_label(fit.tie_method))?;
    out.set_item("robust", fit.robust)?;
    out.set_item("n_clusters", fit.n_clusters)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item(
        "n_obs_raw",
        if fit.n_obs_raw > 0 {
            fit.n_obs_raw
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_active",
        if fit.n_active > 0 {
            fit.n_active
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    out.set_item("n_events", fit.n_events)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("summary", summary_md)?;
    match pred_ph {
        Some(v) => out.set_item("predicted_partial_hazard", PyArray1::from_slice(py, v))?,
        None => out.set_item("predicted_partial_hazard", py.None())?,
    }
    match pred_lp {
        Some(v) => out.set_item("predicted_linear_predictor", PyArray1::from_slice(py, v))?,
        None => out.set_item("predicted_linear_predictor", py.None())?,
    }
    match pred_surv {
        Some(m) => out.set_item("predicted_survival", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("predicted_survival", py.None())?,
    }
    Ok(out)
}

/// Frozen Cox Proportional Hazards result handle returned by `fit_cox_ph` and `fit_cox_ph_formula`.
#[pyclass(frozen, mapping, name = "CoxPhResult", module = "statoxide.survival")]
pub(crate) struct PyCoxPhResult {
    pub(crate) fit: Arc<CoxPhFit>,
    pred_ph: Option<Vec<f64>>,
    pred_lp: Option<Vec<f64>>,
    pred_surv: Option<Mat<f64>>,
}

impl PyRichFit for PyCoxPhResult {
    fn summary_table(&self) -> so_core::SummaryTable {
        self.fit.summary()
    }

    fn fit_diagnostics(&self) -> so_core::FitDiagnostics {
        self.fit.diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.fit.col_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.fit.coefficients
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.fit.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.fit.z_values
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.fit.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }

    fn extra_glance_fields<'py>(&self, _py: Python<'py>, out: &Bound<'py, PyDict>) -> PyResult<()> {
        out.set_item("n_events", self.fit.n_events)?;
        out.set_item("concordance", self.fit.concordance)?;
        out.set_item("null_log_likelihood", self.fit.null_log_partial_likelihood)?;
        out.set_item("ties", tie_method_label(self.fit.tie_method))?;
        out.set_item("robust", self.fit.robust)?;
        out.set_item("n_clusters", self.fit.n_clusters)?;
        Ok(())
    }
}

impl PyCoxPhResult {
    pub(crate) fn to_model_column(
        &self,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        if vcov_override.is_some() {
            return Err(PyValueError::new_err(
                "refit-free `vcov` override in etable() is not supported for CoxPhResult; pass `robust=True` or `clusters` to fit_cox_ph / fit_cox_ph_formula",
            ));
        }
        Ok(ModelColumn::from_fit(self.fit.as_ref()))
    }

    fn resolve_predict_matrix(&self, tbl: &Table) -> so_core::SoResult<Mat<f64>> {
        resolve_cox_predict_matrix(&self.fit, tbl)
    }
}

#[pymethods]
impl PyCoxPhResult {
    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn hazard_ratios<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.hazard_ratios)
    }
    #[getter]
    fn se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
    }
    #[getter]
    fn naive_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, diag_se_from_mat(&self.fit.naive_vcov))
    }
    #[getter]
    fn robust_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, diag_se_from_mat(&self.fit.robust_vcov))
    }
    #[getter]
    fn naive_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.naive_vcov.as_ref())
    }
    #[getter]
    fn robust_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.robust_vcov.as_ref())
    }
    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
    }
    #[getter]
    fn hazard_ratio_conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.hazard_ratio_conf_int)
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.log_partial_likelihood
    }
    #[getter]
    fn null_log_likelihood(&self) -> f64 {
        self.fit.null_log_partial_likelihood
    }
    #[getter]
    fn concordance(&self) -> f64 {
        self.fit.concordance
    }
    #[getter]
    fn lr_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.fit.lr_test.clone())
    }
    #[getter]
    fn wald_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.fit.wald_test.clone())
    }
    #[getter]
    fn score_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.fit.score_test.clone())
    }
    #[getter]
    fn baseline_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        match self.fit.baseline_hazards.first() {
            Some(first) => PyArray1::from_slice(py, &first.timeline),
            None => PyArray1::from_slice(py, &[]),
        }
    }
    #[getter]
    fn baseline_cum_hazard<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        match self.fit.baseline_hazards.first() {
            Some(first) => PyArray1::from_slice(py, &first.cumulative_hazard),
            None => PyArray1::from_slice(py, &[]),
        }
    }
    #[getter]
    fn baseline_centered_cum_hazard<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        match self.fit.baseline_hazards.first() {
            Some(first) => PyArray1::from_slice(py, &first.centered_cumulative_hazard),
            None => PyArray1::from_slice(py, &[]),
        }
    }
    #[getter]
    fn baseline_survival<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        match self.fit.baseline_hazards.first() {
            Some(first) => PyArray1::from_slice(py, &first.baseline_survival),
            None => PyArray1::from_slice(py, &[]),
        }
    }
    #[getter]
    fn baseline_hazards<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        baselines_to_pylist(py, &self.fit.baseline_hazards)
    }
    #[getter]
    fn martingale_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.martingale_residuals)
    }
    #[getter]
    fn deviance_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.deviance_residuals)
    }
    #[getter]
    fn score_residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.score_residuals.as_ref())
    }
    #[getter]
    fn schoenfeld_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.schoenfeld_times)
    }
    #[getter]
    fn schoenfeld_residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.schoenfeld_residuals.as_ref())
    }
    #[getter]
    fn scaled_schoenfeld_residuals<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.scaled_schoenfeld_residuals.as_ref())
    }
    #[getter]
    fn x_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.x_mean)
    }
    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn ties(&self) -> &'static str {
        tie_method_label(self.fit.tie_method)
    }
    #[getter]
    fn robust(&self) -> bool {
        self.fit.robust
    }
    #[getter]
    fn n_clusters(&self) -> Option<usize> {
        self.fit.n_clusters
    }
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
    fn n_events(&self) -> usize {
        self.fit.n_events
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.fit.alpha
    }
    #[getter]
    fn predicted_partial_hazard<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.pred_ph {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn predicted_linear_predictor<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.pred_lp {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn predicted_survival<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.pred_surv {
            Some(m) => Ok(mat_to_pyarray2(py, m.as_ref())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    /// Return a structured [`SummaryTable`] of Cox PH log-hazard ratios and model diagnostics.
    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    /// Return the active parameter covariance matrix `(p, p)`.
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov.as_ref())
    }

    /// Return a `(p, 2)` array of asymptotic Normal confidence intervals `[lower, upper]` at `level`.
    #[pyo3(signature = (level = 0.95))]
    fn confint<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ci = compute_confint_matrix(&self.fit.coefficients, &self.fit.std_errors, None, level)
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    /// Predict partial hazard (`kind="risk"`), linear predictor (`kind="lp"`), or survival curve
    /// matrix (`kind="survival"`, requiring `times`) on `x_new` (2D array, or DataFrame/Arrow table
    /// when fit via `fit_cox_ph_formula`).
    #[pyo3(signature = (x_new, kind = "risk", times = None, stratum_id = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        kind: &str,
        times: Option<&Bound<'py, PyAny>>,
        stratum_id: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let pred_in = extract_surv_pred_input(py, x_new)?;
        let sid = extract_opt_usize_no_bool(stratum_id, "stratum_id")?;
        let th = match times {
            Some(t_obj) if !t_obj.is_none() => Some(Array1F64::extract(t_obj)?),
            _ => None,
        };
        let ts = match &th {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let mode = kind.to_ascii_lowercase();
        let pred_ref = match &pred_in {
            SurvPredInput::Matrix(m) => Ok(m.as_mat_ref()?),
            SurvPredInput::Table(t) => Err(t),
        };
        match mode.as_str() {
            "risk" | "partial_hazard" | "hazard" => {
                if ts.is_some() {
                    return Err(PyValueError::new_err(
                        "`times` is only valid when kind='survival'",
                    ));
                }
                let v = py
                    .detach(|| -> so_core::SoResult<Vec<f64>> {
                        match pred_ref {
                            Ok(xm) => self.fit.predict_partial_hazard(xm),
                            Err(tbl) => {
                                let xm = self.resolve_predict_matrix(tbl)?;
                                self.fit.predict_partial_hazard(xm.as_ref())
                            }
                        }
                    })
                    .map_err(so_err_to_py)?;
                Ok(vec_f64_to_pyarray1(py, v).into_any())
            }
            "lp" | "linear_predictor" | "linear" => {
                if ts.is_some() {
                    return Err(PyValueError::new_err(
                        "`times` is only valid when kind='survival'",
                    ));
                }
                let v = py
                    .detach(|| -> so_core::SoResult<Vec<f64>> {
                        match pred_ref {
                            Ok(xm) => self.fit.predict_linear_predictor(xm),
                            Err(tbl) => {
                                let xm = self.resolve_predict_matrix(tbl)?;
                                self.fit.predict_linear_predictor(xm.as_ref())
                            }
                        }
                    })
                    .map_err(so_err_to_py)?;
                Ok(vec_f64_to_pyarray1(py, v).into_any())
            }
            "survival" | "surv" => {
                let times_slice = ts.ok_or_else(|| {
                    PyValueError::new_err("predict(..., kind='survival') requires `times`")
                })?;
                let m = py
                    .detach(|| -> so_core::SoResult<Mat<f64>> {
                        match pred_ref {
                            Ok(xm) => self.fit.predict_survival_function(xm, times_slice, sid),
                            Err(tbl) => {
                                let xm = self.resolve_predict_matrix(tbl)?;
                                self.fit
                                    .predict_survival_function(xm.as_ref(), times_slice, sid)
                            }
                        }
                    })
                    .map_err(so_err_to_py)?;
                Ok(mat_to_pyarray2(py, m.as_ref())?.into_any())
            }
            other => Err(PyValueError::new_err(format!(
                "invalid predict kind `{other}` (expected 'risk', 'lp', or 'survival')"
            ))),
        }
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.fit.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "CoxPhResult(n_obs={}, n_events={}, k={}, concordance={:.4}, ties='{}')",
            self.fit.n_obs,
            self.fit.n_events,
            self.fit.coefficients.len(),
            self.fit.concordance,
            tie_method_label(self.fit.tie_method),
        )
    }
}

impl PyReadonlyMapping for PyCoxPhResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        cox_ph_fit_to_dict(
            py,
            &self.fit,
            self.pred_ph.as_deref(),
            self.pred_lp.as_deref(),
            self.pred_surv.as_ref(),
        )
    }
}

fn cox_tv_fit_to_dict<'py>(
    py: Python<'py>,
    fit: CoxTimeVaryingFit,
) -> PyResult<Bound<'py, PyDict>> {
    let naive_se = diag_se_from_mat(&fit.naive_vcov);
    let robust_se = diag_se_from_mat(&fit.robust_vcov);
    let (base_times, base_cum_haz) = if let Some(first) = fit.baseline_hazards.first() {
        (first.timeline.clone(), first.cumulative_hazard.clone())
    } else {
        (Vec::new(), Vec::new())
    };
    let baselines_py = baselines_to_pylist(py, &fit.baseline_hazards)?;
    let out = PyDict::new(py);
    out.set_item("coef", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("hazard_ratios", vec_f64_to_pyarray1(py, fit.hazard_ratios))?;
    out.set_item("se", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("naive_se", vec_f64_to_pyarray1(py, naive_se))?;
    out.set_item("robust_se", vec_f64_to_pyarray1(py, robust_se))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("naive_vcov", mat_to_pyarray2(py, fit.naive_vcov.as_ref())?)?;
    out.set_item(
        "robust_vcov",
        mat_to_pyarray2(py, fit.robust_vcov.as_ref())?,
    )?;
    out.set_item("z_stats", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("log_likelihood", fit.log_partial_likelihood)?;
    out.set_item("null_log_likelihood", fit.null_log_partial_likelihood)?;
    out.set_item("lr_test", hypothesis_test_to_dict(py, fit.lr_test)?)?;
    out.set_item("wald_test", hypothesis_test_to_dict(py, fit.wald_test)?)?;
    out.set_item("score_test", hypothesis_test_to_dict(py, fit.score_test)?)?;
    out.set_item("baseline_times", vec_f64_to_pyarray1(py, base_times))?;
    out.set_item("baseline_cum_hazard", vec_f64_to_pyarray1(py, base_cum_haz))?;
    out.set_item("baseline_hazards", baselines_py)?;
    out.set_item(
        "score_residuals",
        mat_to_pyarray2(py, fit.score_residuals.as_ref())?,
    )?;
    out.set_item("x_mean", vec_f64_to_pyarray1(py, fit.x_mean))?;
    out.set_item("feature_names", fit.col_names)?;
    out.set_item("n_intervals", fit.n_intervals)?;
    out.set_item("n_subjects", fit.n_subjects)?;
    out.set_item("n_events", fit.n_events)?;
    out.set_item(
        "n_obs_raw",
        if fit.n_obs_raw > 0 {
            fit.n_obs_raw
        } else {
            fit.n_intervals
        },
    )?;
    out.set_item(
        "n_active",
        if fit.n_active > 0 {
            fit.n_active
        } else {
            fit.n_intervals
        },
    )?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_intervals as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("alpha", fit.alpha)?;
    Ok(out)
}

fn aft_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &AftFit,
    pred_median: Option<&[f64]>,
    pred_exp: Option<&[Option<f64>]>,
    pred_surv: Option<&Mat<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let fam_label = aft_family_label(&fit.family);
    let shape_params = PyDict::new(py);
    shape_params.set_item("scale", fit.scale)?;
    shape_params.set_item("log_scale", fit.log_scale)?;
    shape_params.set_item("shape", fit.shape)?;
    match &fit.piecewise_log_hazards {
        Some(h) => shape_params.set_item("piecewise_log_hazards", PyArray1::from_slice(py, h))?,
        None => shape_params.set_item("piecewise_log_hazards", py.None())?,
    }

    let out = PyDict::new(py);
    out.set_item("family", fam_label)?;
    out.set_item("coef", PyArray1::from_slice(py, &fit.coefficients))?;
    out.set_item("intercept", fit.intercept)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("log_scale", fit.log_scale)?;
    out.set_item("shape", fit.shape)?;
    match &fit.piecewise_log_hazards {
        Some(h) => out.set_item("piecewise_log_hazards", PyArray1::from_slice(py, h))?,
        None => out.set_item("piecewise_log_hazards", py.None())?,
    }
    out.set_item("shape_params", shape_params)?;
    out.set_item("params", PyArray1::from_slice(py, &fit.params))?;
    out.set_item("param_names", fit.param_names.clone())?;
    out.set_item("se", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("z_stats", PyArray1::from_slice(py, &fit.z_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item(
        "n_obs_raw",
        if fit.n_obs_raw > 0 {
            fit.n_obs_raw
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_active",
        if fit.n_active > 0 {
            fit.n_active
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    out.set_item("n_events", fit.n_events)?;
    out.set_item("robust", fit.robust)?;
    out.set_item("n_clusters", fit.n_clusters)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("feature_names", fit.col_names.clone())?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("summary", summary_md)?;
    match pred_median {
        Some(v) => out.set_item("predicted_median", PyArray1::from_slice(py, v))?,
        None => out.set_item("predicted_median", py.None())?,
    }
    match pred_exp {
        Some(v) => out.set_item("predicted_expectation", v.to_vec())?,
        None => out.set_item("predicted_expectation", py.None())?,
    }
    match pred_surv {
        Some(m) => out.set_item("predicted_survival", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("predicted_survival", py.None())?,
    }
    Ok(out)
}

/// Frozen parametric Accelerated Failure Time (AFT) result handle returned by `fit_aft` and
/// `fit_aft_formula`.
#[pyclass(frozen, mapping, name = "AftResult", module = "statoxide.survival")]
pub(crate) struct PyAftResult {
    pub(crate) fit: Arc<AftFit>,
    pred_median: Option<Vec<f64>>,
    pred_exp: Option<Vec<Option<f64>>>,
    pred_surv: Option<Mat<f64>>,
}

impl PyRichFit for PyAftResult {
    fn summary_table(&self) -> so_core::SummaryTable {
        self.fit.summary()
    }

    fn fit_diagnostics(&self) -> so_core::FitDiagnostics {
        self.fit.diagnostics()
    }

    fn term_names(&self) -> &[String] {
        &self.fit.param_names
    }

    fn coefficients_slice(&self) -> &[f64] {
        &self.fit.params
    }

    fn std_errors_slice(&self) -> &[f64] {
        &self.fit.std_errors
    }

    fn statistics_slice(&self) -> &[f64] {
        &self.fit.z_values
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.fit.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        None
    }

    fn extra_glance_fields<'py>(&self, _py: Python<'py>, out: &Bound<'py, PyDict>) -> PyResult<()> {
        out.set_item("family", aft_family_label(&self.fit.family))?;
        out.set_item("scale", self.fit.scale)?;
        out.set_item("log_scale", self.fit.log_scale)?;
        out.set_item("shape", self.fit.shape)?;
        out.set_item("n_events", self.fit.n_events)?;
        out.set_item("robust", self.fit.robust)?;
        out.set_item("n_clusters", self.fit.n_clusters)?;
        Ok(())
    }
}

impl PyAftResult {
    pub(crate) fn to_model_column(
        &self,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        if vcov_override.is_some() {
            return Err(PyValueError::new_err(
                "refit-free `vcov` override in etable() is not supported for AftResult; pass `robust=True` or `clusters` to fit_aft / fit_aft_formula",
            ));
        }
        Ok(ModelColumn::from_fit(self.fit.as_ref()))
    }

    fn resolve_predict_matrix(&self, tbl: &Table) -> so_core::SoResult<Mat<f64>> {
        resolve_aft_predict_matrix(&self.fit, tbl)
    }

    fn predict_lp_mat(&self, x: so_linalg::MatRef<'_, f64>) -> so_core::SoResult<Vec<f64>> {
        let p = self.fit.coefficients.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "AftResult::predict linear predictor columns".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;
        let base = self.fit.intercept.unwrap_or(0.0);
        let n = x.nrows();
        if n == 0 {
            return Ok(Vec::new());
        }
        if p == 0 {
            return Ok(vec![base; n]);
        }
        let mut out = mat_vec_mul(x, &self.fit.coefficients)?;
        for v in &mut out {
            *v += base;
        }
        Ok(out)
    }
}

#[pymethods]
impl PyAftResult {
    #[getter]
    fn family(&self) -> &'static str {
        aft_family_label(&self.fit.family)
    }
    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn intercept(&self) -> Option<f64> {
        self.fit.intercept
    }
    #[getter]
    fn scale(&self) -> f64 {
        self.fit.scale
    }
    #[getter]
    fn log_scale(&self) -> f64 {
        self.fit.log_scale
    }
    #[getter]
    fn shape(&self) -> Option<f64> {
        self.fit.shape
    }
    #[getter]
    fn piecewise_log_hazards<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.fit.piecewise_log_hazards {
            Some(h) => PyArray1::from_slice(py, h).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn shape_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let shape_params = PyDict::new(py);
        shape_params.set_item("scale", self.fit.scale)?;
        shape_params.set_item("log_scale", self.fit.log_scale)?;
        shape_params.set_item("shape", self.fit.shape)?;
        match &self.fit.piecewise_log_hazards {
            Some(h) => {
                shape_params.set_item("piecewise_log_hazards", PyArray1::from_slice(py, h))?
            }
            None => shape_params.set_item("piecewise_log_hazards", py.None())?,
        }
        Ok(shape_params)
    }
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.params)
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.fit.param_names.clone()
    }
    #[getter]
    fn se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
    }
    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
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
    fn n_events(&self) -> usize {
        self.fit.n_events
    }
    #[getter]
    fn robust(&self) -> bool {
        self.fit.robust
    }
    #[getter]
    fn n_clusters(&self) -> Option<usize> {
        self.fit.n_clusters
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }
    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.fit.alpha
    }
    #[getter]
    fn predicted_median<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.pred_median {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn predicted_expectation(&self) -> Option<Vec<Option<f64>>> {
        self.pred_exp.clone()
    }
    #[getter]
    fn predicted_survival<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.pred_surv {
            Some(m) => Ok(mat_to_pyarray2(py, m.as_ref())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    /// Return a structured [`SummaryTable`] of fitted AFT parameters and diagnostics.
    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    /// Return the full parameter covariance matrix `(k, k)` matching `param_names`.
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov.as_ref())
    }

    /// Return a `(k, 2)` array of asymptotic Normal confidence intervals `[lower, upper]` at `level`.
    #[pyo3(signature = (level = 0.95))]
    fn confint<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] level: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ci = compute_confint_matrix(&self.fit.params, &self.fit.std_errors, None, level)
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    /// Predict conditional median survival (`kind="median"`), conditional expectation (`kind="mean"`),
    /// linear predictor (`kind="lp"`), or survival curve matrix (`kind="survival"`, requiring `times`)
    /// on `x_new` (2D array, or DataFrame/Arrow table when fit via `fit_aft_formula`).
    #[pyo3(signature = (x_new, kind = "median", times = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        kind: &str,
        times: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let pred_in = extract_surv_pred_input(py, x_new)?;
        let th = match times {
            Some(t_obj) if !t_obj.is_none() => Some(Array1F64::extract(t_obj)?),
            _ => None,
        };
        let ts = match &th {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let mode = kind.to_ascii_lowercase();
        let pred_ref = match &pred_in {
            SurvPredInput::Matrix(m) => Ok(m.as_mat_ref()?),
            SurvPredInput::Table(t) => Err(t),
        };
        match mode.as_str() {
            "median" => {
                if ts.is_some() {
                    return Err(PyValueError::new_err(
                        "`times` is only valid when kind='survival'",
                    ));
                }
                let v = py
                    .detach(|| -> so_core::SoResult<Vec<f64>> {
                        match pred_ref {
                            Ok(xm) => self.fit.predict_median(xm),
                            Err(tbl) => {
                                let xm = self.resolve_predict_matrix(tbl)?;
                                self.fit.predict_median(xm.as_ref())
                            }
                        }
                    })
                    .map_err(so_err_to_py)?;
                Ok(vec_f64_to_pyarray1(py, v).into_any())
            }
            "mean" | "expectation" => {
                if ts.is_some() {
                    return Err(PyValueError::new_err(
                        "`times` is only valid when kind='survival'",
                    ));
                }
                let v = py
                    .detach(|| -> so_core::SoResult<Vec<Option<f64>>> {
                        match pred_ref {
                            Ok(xm) => self.fit.predict_expectation(xm),
                            Err(tbl) => {
                                let xm = self.resolve_predict_matrix(tbl)?;
                                self.fit.predict_expectation(xm.as_ref())
                            }
                        }
                    })
                    .map_err(so_err_to_py)?;
                Ok(v.into_pyobject(py)?.into_any())
            }
            "lp" | "linear_predictor" | "linear" => {
                if ts.is_some() {
                    return Err(PyValueError::new_err(
                        "`times` is only valid when kind='survival'",
                    ));
                }
                let v = py
                    .detach(|| -> so_core::SoResult<Vec<f64>> {
                        match pred_ref {
                            Ok(xm) => self.predict_lp_mat(xm),
                            Err(tbl) => {
                                let xm = self.resolve_predict_matrix(tbl)?;
                                self.predict_lp_mat(xm.as_ref())
                            }
                        }
                    })
                    .map_err(so_err_to_py)?;
                Ok(vec_f64_to_pyarray1(py, v).into_any())
            }
            "survival" | "surv" => {
                let times_slice = ts.ok_or_else(|| {
                    PyValueError::new_err("predict(..., kind='survival') requires `times`")
                })?;
                let m = py
                    .detach(|| -> so_core::SoResult<Mat<f64>> {
                        match pred_ref {
                            Ok(xm) => self.fit.predict_survival_function(xm, times_slice),
                            Err(tbl) => {
                                let xm = self.resolve_predict_matrix(tbl)?;
                                self.fit.predict_survival_function(xm.as_ref(), times_slice)
                            }
                        }
                    })
                    .map_err(so_err_to_py)?;
                Ok(mat_to_pyarray2(py, m.as_ref())?.into_any())
            }
            other => Err(PyValueError::new_err(format!(
                "invalid predict kind `{other}` (expected 'median', 'mean', 'lp', or 'survival')"
            ))),
        }
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.fit.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "AftResult(family='{}', n_obs={}, n_events={}, k={}, log_likelihood={:.4})",
            aft_family_label(&self.fit.family),
            self.fit.n_obs,
            self.fit.n_events,
            self.fit.params.len(),
            self.fit.log_likelihood,
        )
    }
}

impl PyReadonlyMapping for PyAftResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        aft_fit_to_dict(
            py,
            &self.fit,
            self.pred_median.as_deref(),
            self.pred_exp.as_deref(),
            self.pred_surv.as_ref(),
        )
    }
}

// ============================================================================
// Frozen Rich Handles for Legacy Survival Endpoints (Track 5C)
// ============================================================================

define_frozen_mapping_handle!(
    PySurvivalCurveResult,
    name = "SurvivalCurveResult",
    module = "statoxide.survival",
    doc = "Frozen non-parametric survival / hazard / CIF curve handle returned by `kaplan_meier`, `nelson_aalen`, `fleming_harrington`, and `aalen_johansen`."
);

define_frozen_mapping_handle!(
    PyLogRankTestResult,
    name = "LogRankTestResult",
    module = "statoxide.survival",
    doc = "Frozen K-sample weighted log-rank test handle returned by `logrank_test`."
);

define_frozen_mapping_handle!(
    PyCoxTimeVaryingResult,
    name = "CoxTimeVaryingResult",
    module = "statoxide.survival",
    doc = "Frozen Andersen-Gill time-varying Cox regression handle returned by `fit_cox_time_varying`."
);

define_frozen_mapping_handle!(
    PyCoxZphResult,
    name = "CoxZphResult",
    module = "statoxide.survival",
    doc = "Frozen Grambsch-Therneau proportional hazards test handle returned by `cox_zph_test`."
);

define_frozen_mapping_handle!(
    PyRoystonParmarResult,
    name = "RoystonParmarResult",
    module = "statoxide.survival",
    doc = "Frozen Royston-Parmar flexible spline survival model handle returned by `fit_royston_parmar`."
);

define_frozen_mapping_handle!(
    PyFineGrayResult,
    name = "FineGrayResult",
    module = "statoxide.survival",
    doc = "Frozen Fine-Gray competing-risks subdistribution hazard handle returned by `fit_fine_gray`."
);

define_frozen_mapping_handle!(
    PyConcordanceResult,
    name = "ConcordanceResult",
    module = "statoxide.survival",
    doc =
        "Frozen Harrell concordance index details handle returned by `concordance_index_details`."
);

// ============================================================================
// Non-parametric Survival Estimators
// ============================================================================

/// Fit a Kaplan–Meier product-limit survival curve with Greenwood / Horvitz–Thompson IJ
/// variance, log-log / linear / log confidence intervals, Brookmeyer–Crowley median CI,
/// optional evaluation grid `eval_times`, optional RMST at horizon `rmst_tau`, and typed
/// ADR-005 `weight_type` & `missing` policies.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    weights = None,
    alpha = 0.05,
    ci_method = "loglog",
    eval_times = None,
    rmst_tau = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full Kaplan-Meier options including CI method, eval grid, RMST horizon, typed weights, and missing policy"
)]
fn kaplan_meier(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    ci_method: &str,
    eval_times: Option<&Bound<'_, PyAny>>,
    rmst_tau: Option<f64>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PySurvivalCurveResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let typed_weights = extract_opt_typed_weights(weights, weight_type, None)?;
    let policy = parse_opt_missing_policy(missing, MissingPolicy::Raise)?;
    let eh = match eval_times {
        Some(et) => Some(Array1F64::extract(et)?),
        None => None,
    };
    let es = match &eh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let ci_meth = parse_km_ci_method(ci_method)?;

    let (fit, med, surv_at, rmst_res): (
        KaplanMeierFit,
        so_survival::MedianSurvival,
        Option<Vec<f64>>,
        Option<RmstResult>,
    ) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = KaplanMeier::fit_weighted(ts, &ev, &typed_weights, policy, alpha, ci_meth)?;
            let med = fit.median_survival();
            let surv_at = es.map(|grid| grid.iter().map(|&t| fit.survival_at(t)).collect());
            let rmst_res = match rmst_tau {
                Some(tau) => Some(fit.rmst(tau)?),
                None => None,
            };
            Ok((fit, med, surv_at, rmst_res))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("timeline", vec_f64_to_pyarray1(py, fit.timeline))?;
    out.set_item("survival", vec_f64_to_pyarray1(py, fit.survival))?;
    out.set_item("variance", vec_f64_to_pyarray1(py, fit.variance))?;
    out.set_item("std_err", vec_f64_to_pyarray1(py, fit.std_error))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, fit.ci_lower))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, fit.ci_upper))?;
    out.set_item("n_at_risk", vec_f64_to_pyarray1(py, fit.n_at_risk))?;
    out.set_item("n_events", vec_f64_to_pyarray1(py, fit.n_events))?;
    out.set_item("n_censored", vec_f64_to_pyarray1(py, fit.n_censored))?;
    out.set_item("median", med.estimate)?;
    out.set_item("median_ci_lower", med.ci_lower)?;
    out.set_item("median_ci_upper", med.ci_upper)?;
    match surv_at {
        Some(v) => out.set_item("survival_at", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("survival_at", py.None())?,
    }
    match rmst_res {
        Some(r) => out.set_item("rmst", rmst_to_dict(py, r)?)?,
        None => out.set_item("rmst", py.None())?,
    }
    out.set_item("ci_method", km_ci_method_label(fit.ci_method))?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item(
        "n_obs_raw",
        if fit.n_obs_raw > 0 {
            fit.n_obs_raw
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_active",
        if fit.n_active > 0 {
            fit.n_active
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    out.set_item("total_weight", fit.total_weight)?;
    out.set_item("total_events", fit.total_events)?;
    Ok(PySurvivalCurveResult::from_dict(out))
}

/// Compute the full structured actuarial Kaplan–Meier life table across all distinct
/// observed times (`so_survival::KaplanMeierFit::life_table`).
///
/// Returns a list of row dicts with keys
/// `{time, n_at_risk, n_events, n_censored, survival, std_error, ci_lower, ci_upper}`.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    weights = None,
    alpha = 0.05,
    ci_method = "loglog",
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Kaplan-Meier life table options including typed weights and missing policy"
)]
fn kaplan_meier_life_table<'py>(
    py: Python<'py>,
    time: &Bound<'py, PyAny>,
    event: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
    alpha: f64,
    ci_method: &str,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<Bound<'py, PyList>> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let typed_weights = extract_opt_typed_weights(weights, weight_type, None)?;
    let policy = parse_opt_missing_policy(missing, MissingPolicy::Raise)?;
    let ci_meth = parse_km_ci_method(ci_method)?;

    let rows = py
        .detach(|| -> so_core::SoResult<Vec<so_survival::LifeTableRow>> {
            let fit = KaplanMeier::fit_weighted(ts, &ev, &typed_weights, policy, alpha, ci_meth)?;
            Ok(fit.life_table())
        })
        .map_err(so_err_to_py)?;

    let list = PyList::empty(py);
    for row in rows {
        let d = PyDict::new(py);
        d.set_item("time", row.time)?;
        d.set_item("n_at_risk", row.n_at_risk)?;
        d.set_item("n_events", row.n_events)?;
        d.set_item("n_censored", row.n_censored)?;
        d.set_item("survival", row.survival)?;
        d.set_item("std_error", row.std_error)?;
        d.set_item("ci_lower", row.ci_lower)?;
        d.set_item("ci_upper", row.ci_upper)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Fit a Nelson–Aalen non-parametric cumulative hazard estimator with Aalen / Horvitz–Thompson IJ
/// variance and log-transformed confidence intervals.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    weights = None,
    alpha = 0.05,
    eval_times = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Nelson-Aalen options including typed weights and missing policy"
)]
fn nelson_aalen(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    eval_times: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PySurvivalCurveResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let typed_weights = extract_opt_typed_weights(weights, weight_type, None)?;
    let policy = parse_opt_missing_policy(missing, MissingPolicy::Raise)?;
    let eh = match eval_times {
        Some(et) => Some(Array1F64::extract(et)?),
        None => None,
    };
    let es = match &eh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, h_at): (NelsonAalenFit, Option<Vec<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = NelsonAalen::fit_weighted(ts, &ev, &typed_weights, policy, alpha)?;
            let h_at = es.map(|grid| grid.iter().map(|&t| fit.cumulative_hazard_at(t)).collect());
            Ok((fit, h_at))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("timeline", vec_f64_to_pyarray1(py, fit.timeline))?;
    out.set_item("cum_hazard", vec_f64_to_pyarray1(py, fit.cumulative_hazard))?;
    out.set_item("variance", vec_f64_to_pyarray1(py, fit.variance))?;
    out.set_item("std_err", vec_f64_to_pyarray1(py, fit.std_error))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, fit.ci_lower))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, fit.ci_upper))?;
    out.set_item(
        "breslow_survival",
        vec_f64_to_pyarray1(py, fit.breslow_survival),
    )?;
    out.set_item("n_at_risk", vec_f64_to_pyarray1(py, fit.n_at_risk))?;
    out.set_item("n_events", vec_f64_to_pyarray1(py, fit.n_events))?;
    out.set_item("n_censored", vec_f64_to_pyarray1(py, fit.n_censored))?;
    match h_at {
        Some(v) => out.set_item("cum_hazard_at", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("cum_hazard_at", py.None())?,
    }
    out.set_item("alpha", fit.alpha)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item(
        "n_obs_raw",
        if fit.n_obs_raw > 0 {
            fit.n_obs_raw
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_active",
        if fit.n_active > 0 {
            fit.n_active
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    Ok(PySurvivalCurveResult::from_dict(out))
}

/// Fit the tie-adjusted Fleming–Harrington cumulative hazard and survival estimator.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    weights = None,
    alpha = 0.05,
    eval_times = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Fleming-Harrington options including typed weights and missing policy"
)]
fn fleming_harrington(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    eval_times: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PySurvivalCurveResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let typed_weights = extract_opt_typed_weights(weights, weight_type, None)?;
    let policy = parse_opt_missing_policy(missing, MissingPolicy::Raise)?;
    let eh = match eval_times {
        Some(et) => Some(Array1F64::extract(et)?),
        None => None,
    };
    let es = match &eh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, surv_at): (FlemingHarringtonFit, Option<Vec<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = FlemingHarrington::fit_weighted(ts, &ev, &typed_weights, policy, alpha)?;
            let surv_at = es.map(|grid| grid.iter().map(|&t| fit.survival_at(t)).collect());
            Ok((fit, surv_at))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("timeline", vec_f64_to_pyarray1(py, fit.timeline))?;
    out.set_item("cum_hazard", vec_f64_to_pyarray1(py, fit.cumulative_hazard))?;
    out.set_item("survival", vec_f64_to_pyarray1(py, fit.survival))?;
    out.set_item("variance", vec_f64_to_pyarray1(py, fit.variance))?;
    out.set_item("std_err", vec_f64_to_pyarray1(py, fit.std_error))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, fit.ci_lower))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, fit.ci_upper))?;
    out.set_item("n_at_risk", vec_f64_to_pyarray1(py, fit.n_at_risk))?;
    out.set_item("n_events", vec_f64_to_pyarray1(py, fit.n_events))?;
    out.set_item("n_censored", vec_f64_to_pyarray1(py, fit.n_censored))?;
    match surv_at {
        Some(v) => out.set_item("survival_at", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("survival_at", py.None())?,
    }
    out.set_item("alpha", fit.alpha)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item(
        "n_obs_raw",
        if fit.n_obs_raw > 0 {
            fit.n_obs_raw
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_active",
        if fit.n_active > 0 {
            fit.n_active
        } else {
            fit.n_obs
        },
    )?;
    out.set_item(
        "n_eff",
        if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        },
    )?;
    out.set_item("weight_kind", weight_kind_label(fit.weight_kind))?;
    Ok(PySurvivalCurveResult::from_dict(out))
}

// ============================================================================
// K-Sample & Stratified Weighted Survival Tests
// ============================================================================

/// Perform a $K$-sample (optionally stratified) weighted survival comparison test
/// (Log-Rank, Gehan–Breslow–Wilcoxon, Tarone–Ware, Peto–Peto, or Fleming–Harrington $G^{\rho,\gamma}$).
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    groups,
    weight = "logrank",
    rho = 0.0,
    gamma = 0.0,
    strata = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches K-sample stratified weighted log-rank and Fleming-Harrington G(rho, gamma) surface"
)]
fn logrank_test(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    groups: &Bound<'_, PyAny>,
    weight: &str,
    rho: f64,
    gamma: f64,
    strata: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyLogRankTestResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let grps = extract_usize_vec(groups)?;
    let strata_vec = match strata {
        Some(s) => Some(extract_usize_vec(s)?),
        None => None,
    };
    let w_scheme = parse_logrank_weight(weight, rho, gamma)?;

    let res: LogRankTestResult = py
        .detach(|| {
            so_survival::weighted_logrank_test(ts, &ev, &grps, strata_vec.as_deref(), w_scheme)
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("test_name", &res.test.test_name)?;
    out.set_item("statistic", res.test.statistic)?;
    out.set_item("p_value", res.test.p_value)?;
    out.set_item("df", res.test.df)?;
    out.set_item("group_ids", vec_usize_to_pyarray1(py, res.group_ids)?)?;
    out.set_item("observed", vec_f64_to_pyarray1(py, res.observed))?;
    out.set_item("expected", vec_f64_to_pyarray1(py, res.expected))?;
    out.set_item(
        "weighted_score",
        vec_f64_to_pyarray1(py, res.weighted_score),
    )?;
    out.set_item("covariance", mat_to_pyarray2(py, res.covariance.as_ref())?)?;
    out.set_item("n_strata", res.n_strata)?;
    out.set_item("test", hypothesis_test_to_dict(py, res.test)?)?;
    Ok(PyLogRankTestResult::from_dict(out))
}

/// Perform Tarone's (1975) 1-df ordered weighted log-rank trend test across $K \ge 2$ groups.
#[pyfunction]
#[pyo3(signature = (
    durations,
    events,
    groups,
    scores = None,
    strata = None,
    weight = "logrank",
    rho = 0.0,
    gamma = 0.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Tarone ordered weighted log-rank trend test with optional scores, strata, and G(rho, gamma) weights"
)]
fn logrank_trend_test(
    py: Python<'_>,
    durations: &Bound<'_, PyAny>,
    events: &Bound<'_, PyAny>,
    groups: &Bound<'_, PyAny>,
    scores: Option<&Bound<'_, PyAny>>,
    strata: Option<&Bound<'_, PyAny>>,
    weight: &str,
    rho: f64,
    gamma: f64,
) -> PyResult<PyHypothesisTestResult> {
    let dh = Array1F64::extract(durations)?;
    let ds = dh.as_slice()?;
    let ev = extract_bool_vec(events)?;
    let grps = extract_usize_vec(groups)?;
    let sh = match scores {
        Some(s) => Some(Array1F64::extract(s)?),
        None => None,
    };
    let ss = match &sh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let strata_vec = match strata {
        Some(s) => Some(extract_usize_vec(s)?),
        None => None,
    };
    let w_scheme = parse_logrank_weight(weight, rho, gamma)?;

    let ht = py
        .detach(|| {
            so_survival::logrank_trend_test(ds, &ev, &grps, ss, strata_vec.as_deref(), w_scheme)
        })
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(ht))
}

// ============================================================================
// Semi-parametric Cox PH, Time-Varying Cox, and Grambsch–Therneau ZPH
// ============================================================================

/// Fit a semi-parametric Cox Proportional Hazards regression model, returning a frozen
/// [`CoxPhResult`] handle.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    ties = "efron",
    strata = None,
    weights = None,
    l1_ratio = 0.0,
    penalizer = 0.0,
    robust = false,
    clusters = None,
    alpha = 0.05,
    feature_names = None,
    max_iter = 100,
    tol = 1e-9,
    predict_x = None,
    predict_times = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full CoxConfig + typed weights + missing policy + optional prediction evaluation surface"
)]
fn fit_cox_ph(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ties: &str,
    strata: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    l1_ratio: f64,
    penalizer: f64,
    robust: bool,
    clusters: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    feature_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    tol: f64,
    predict_x: Option<&Bound<'_, PyAny>>,
    predict_times: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyCoxPhResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let pxh = match predict_x {
        Some(px) => Some(extract_design_2d(px)?),
        None => None,
    };
    let pxref = match &pxh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let pth = match predict_times {
        Some(pt) => Some(Array1F64::extract(pt)?),
        None => None,
    };
    let pts = match &pth {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let cfg = CoxConfig {
        tie_method: parse_tie_method(ties)?,
        strata: extract_opt_id_with_table(strata, None)?,
        weights: extract_opt_typed_weights(weights, weight_type, None)?,
        missing: parse_opt_missing_policy(missing, MissingPolicy::Raise)?,
        clusters: extract_opt_id_with_table(clusters, None)?,
        penalizer,
        l1_ratio,
        robust,
        max_iter,
        tol,
        alpha,
        col_names: feature_names,
    };

    let (fit, pred_ph, pred_lp, pred_surv) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = CoxPhModel::fit(xref, ts, &ev, &cfg)?;
            let (ph, lp, surv) = if let Some(px) = pxref {
                let ph = fit.predict_partial_hazard(px)?;
                let lp = fit.predict_linear_predictor(px)?;
                let surv = match pts {
                    Some(times) => Some(fit.predict_survival_function(px, times, None)?),
                    None => None,
                };
                (Some(ph), Some(lp), surv)
            } else {
                (None, None, None)
            };
            Ok((fit, ph, lp, surv))
        })
        .map_err(so_err_to_py)?;

    Ok(PyCoxPhResult {
        fit: Arc::new(fit),
        pred_ph,
        pred_lp,
        pred_surv,
    })
}

/// Fit a Cox Proportional Hazards model directly from a Wilkinson–Rogers formula
/// against a Polars, PyArrow, Pandas DataFrame (via Arrow PyCapsule) or Python dict,
/// returning a frozen [`CoxPhResult`] handle.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    time_col,
    event_col,
    ties = "efron",
    strata = None,
    weights = None,
    l1_ratio = 0.0,
    penalizer = 0.0,
    robust = false,
    clusters = None,
    alpha = 0.05,
    max_iter = 100,
    tol = 1e-9,
    predict_x = None,
    predict_times = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full formula Cox PH configuration + typed weights + missing policy + optional prediction surface"
)]
fn fit_cox_ph_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    time_col: &str,
    event_col: &str,
    ties: &str,
    strata: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    l1_ratio: f64,
    penalizer: f64,
    robust: bool,
    clusters: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    tol: f64,
    predict_x: Option<&Bound<'_, PyAny>>,
    predict_times: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyCoxPhResult> {
    let table = extract_table(py, data)?;
    let pred_in = match predict_x {
        Some(px) if !px.is_none() => Some(extract_surv_pred_input(py, px)?),
        _ => None,
    };
    let pred_ref = match &pred_in {
        Some(SurvPredInput::Matrix(m)) => Some(Ok(m.as_mat_ref()?)),
        Some(SurvPredInput::Table(t)) => Some(Err(t)),
        None => None,
    };
    let pth = match predict_times {
        Some(pt) => Some(Array1F64::extract(pt)?),
        None => None,
    };
    let pts = match &pth {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cfg = CoxConfig {
        tie_method: parse_tie_method(ties)?,
        strata: extract_opt_id_with_table(strata, Some(&table))?,
        weights: extract_opt_typed_weights(weights, weight_type, Some(&table))?,
        missing: parse_opt_missing_policy(missing, MissingPolicy::Omit)?,
        clusters: extract_opt_id_with_table(clusters, Some(&table))?,
        penalizer,
        l1_ratio,
        robust,
        max_iter,
        tol,
        alpha,
        col_names: None,
    };

    let (fit, pred_ph, pred_lp, pred_surv) = py
        .detach(|| -> so_core::SoResult<_> {
            let view = table.as_view();
            let fit = CoxPhModel::fit_formula(formula, &view, time_col, event_col, &cfg)?;
            let (ph, lp, surv) = match pred_ref {
                Some(Ok(px)) => {
                    let ph = fit.predict_partial_hazard(px)?;
                    let lp = fit.predict_linear_predictor(px)?;
                    let surv = match pts {
                        Some(times) => Some(fit.predict_survival_function(px, times, None)?),
                        None => None,
                    };
                    (Some(ph), Some(lp), surv)
                }
                Some(Err(tbl)) => {
                    let xm = resolve_cox_predict_matrix(&fit, tbl)?;
                    let ph = fit.predict_partial_hazard(xm.as_ref())?;
                    let lp = fit.predict_linear_predictor(xm.as_ref())?;
                    let surv = match pts {
                        Some(times) => {
                            Some(fit.predict_survival_function(xm.as_ref(), times, None)?)
                        }
                        None => None,
                    };
                    (Some(ph), Some(lp), surv)
                }
                None => (None, None, None),
            };
            Ok((fit, ph, lp, surv))
        })
        .map_err(so_err_to_py)?;

    Ok(PyCoxPhResult {
        fit: Arc::new(fit),
        pred_ph,
        pred_lp,
        pred_surv,
    })
}

/// Fit an Andersen–Gill counting-process `(start, stop, event)` time-varying Cox model.
#[pyfunction]
#[pyo3(signature = (
    start,
    stop,
    event,
    x,
    ties = "efron",
    strata = None,
    weights = None,
    clusters = None,
    alpha = 0.05,
    l1_ratio = 0.0,
    penalizer = 0.0,
    robust = false,
    max_iter = 100,
    tol = 1e-9,
    feature_names = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full Andersen-Gill time-varying Cox configuration surface"
)]
fn fit_cox_time_varying(
    py: Python<'_>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ties: &str,
    strata: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    clusters: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    l1_ratio: f64,
    penalizer: f64,
    robust: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    tol: f64,
    feature_names: Option<Vec<String>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyCoxTimeVaryingResult> {
    let sh = Array1F64::extract(start)?;
    let ss = sh.as_slice()?;
    let eh = Array1F64::extract(stop)?;
    let es = eh.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let id_vec = extract_opt_id_with_table(clusters, None)?;

    let cfg = CoxConfig {
        tie_method: parse_tie_method(ties)?,
        strata: extract_opt_id_with_table(strata, None)?,
        weights: extract_opt_typed_weights(weights, weight_type, None)?,
        missing: parse_opt_missing_policy(missing, MissingPolicy::Raise)?,
        clusters: None,
        penalizer,
        l1_ratio,
        robust,
        max_iter,
        tol,
        alpha,
        col_names: feature_names,
    };

    let fit = py
        .detach(|| CoxTimeVarying::fit(xref, ss, es, &ev, id_vec.as_deref(), &cfg))
        .map_err(so_err_to_py)?;

    Ok(PyCoxTimeVaryingResult::from_dict(cox_tv_fit_to_dict(
        py, fit,
    )?))
}

/// Run the Grambsch–Therneau (1994) proportional hazards assumption test (`cox.zph`).
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    coef = None,
    ties = "efron",
    transform = "km",
    strata = None,
    weights = None,
    feature_names = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Grambsch-Therneau cox_zph_test surface with tie/strata/transform/typed weights/missing options"
)]
fn cox_zph_test(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    coef: Option<&Bound<'_, PyAny>>,
    ties: &str,
    transform: &str,
    strata: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    feature_names: Option<Vec<String>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyCoxZphResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let coef_holder = match coef {
        Some(c_obj) => {
            let ch = Array1F64::extract(c_obj)?;
            let cs = ch.as_slice()?;
            if cs.len() != xref.ncols() {
                return Err(PyValueError::new_err(format!(
                    "coef length ({}) must match x columns ({})",
                    cs.len(),
                    xref.ncols()
                )));
            }
            Some(ch)
        }
        None => None,
    };
    let coef_slice = match &coef_holder {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let tf = parse_zph_transform(transform)?;
    let cfg = CoxConfig {
        tie_method: parse_tie_method(ties)?,
        strata: extract_opt_id_with_table(strata, None)?,
        weights: extract_opt_typed_weights(weights, weight_type, None)?,
        missing: parse_opt_missing_policy(missing, MissingPolicy::Raise)?,
        col_names: feature_names,
        ..CoxConfig::default()
    };

    let res: CoxZphResult = py
        .detach(|| -> so_core::SoResult<_> {
            match coef_slice {
                Some(cs) => so_survival::cox_zph_test_with_coef(xref, ts, &ev, cs, &cfg, tf),
                None => {
                    let fit = CoxPhModel::fit(xref, ts, &ev, &cfg)?;
                    so_survival::cox_zph_test(&fit, tf)
                }
            }
        })
        .map_err(so_err_to_py)?;

    let covs = PyList::empty(py);
    for row in res.covariates {
        let d = PyDict::new(py);
        d.set_item("name", row.name)?;
        d.set_item("rho", row.rho)?;
        d.set_item("chisq", row.chisq)?;
        d.set_item("df", row.df)?;
        d.set_item("p_value", row.p_value)?;
        covs.append(d)?;
    }

    let out = PyDict::new(py);
    out.set_item("transform", zph_transform_label(res.transform))?;
    out.set_item("global_stat", res.global_test.statistic)?;
    out.set_item("global_df", res.global_test.df)?;
    out.set_item("global_p_value", res.global_test.p_value)?;
    out.set_item("global_test", hypothesis_test_to_dict(py, res.global_test)?)?;
    out.set_item("covariates", covs)?;
    Ok(PyCoxZphResult::from_dict(out))
}

// ============================================================================
// Parametric AFT & Royston–Parmar Spline Survival Models
// ============================================================================

/// Fit a parametric Accelerated Failure Time (AFT) survival model supporting
/// right-, left-, and interval-censored data, returning a frozen [`AftResult`] handle.
#[pyfunction]
#[pyo3(signature = (
    time = None,
    event = None,
    x = None,
    family = "weibull",
    lower_time = None,
    upper_time = None,
    alpha = 0.05,
    feature_names = None,
    fit_intercept = true,
    weights = None,
    ridge = 0.0,
    knots = None,
    predict_x = None,
    predict_times = None,
    robust = false,
    clusters = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full AftConfig + interval-censoring + typed weights + missing policy + prediction surface"
)]
fn fit_aft(
    py: Python<'_>,
    time: Option<&Bound<'_, PyAny>>,
    event: Option<&Bound<'_, PyAny>>,
    x: Option<&Bound<'_, PyAny>>,
    family: &str,
    lower_time: Option<&Bound<'_, PyAny>>,
    upper_time: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    feature_names: Option<Vec<String>>,
    fit_intercept: bool,
    weights: Option<&Bound<'_, PyAny>>,
    ridge: f64,
    knots: Option<&Bound<'_, PyAny>>,
    predict_x: Option<&Bound<'_, PyAny>>,
    predict_times: Option<&Bound<'_, PyAny>>,
    robust: bool,
    clusters: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyAftResult> {
    let x_obj = x.ok_or_else(|| PyValueError::new_err("fit_aft requires design matrix `x`"))?;
    let xh = extract_design_2d(x_obj)?;
    let xref = xh.as_mat_ref()?;
    let knots_vec = match knots {
        Some(k) => Some(Array1F64::extract(k)?.as_slice()?.to_vec()),
        None => None,
    };
    let fam = parse_aft_family(family, knots_vec)?;
    let cfg = AftConfig {
        fit_intercept,
        weights: extract_opt_typed_weights(weights, weight_type, None)?,
        missing: parse_opt_missing_policy(missing, MissingPolicy::Raise)?,
        robust,
        clusters: extract_opt_id_with_table(clusters, None)?,
        ridge,
        alpha,
        col_names: feature_names,
        ..AftConfig::default()
    };

    let pxh = match predict_x {
        Some(px) => Some(extract_design_2d(px)?),
        None => None,
    };
    let pxref = match &pxh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let pth = match predict_times {
        Some(pt) => Some(Array1F64::extract(pt)?),
        None => None,
    };
    let pts = match &pth {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, pred_median, pred_exp, pred_surv) = match (lower_time, upper_time) {
        (Some(lo_obj), Some(hi_obj)) => {
            let loh = Array1F64::extract(lo_obj)?;
            let hih = Array1F64::extract(hi_obj)?;
            let los = loh.as_slice()?;
            let his = hih.as_slice()?;
            py.detach(|| -> so_core::SoResult<_> {
                let fit = AftModel::fit_interval(xref, los, his, fam, &cfg)?;
                let (med, exp, surv) = if let Some(px) = pxref {
                    let med = fit.predict_median(px)?;
                    let exp = fit.predict_expectation(px)?;
                    let surv = match pts {
                        Some(times) => Some(fit.predict_survival_function(px, times)?),
                        None => None,
                    };
                    (Some(med), Some(exp), surv)
                } else {
                    (None, None, None)
                };
                Ok((fit, med, exp, surv))
            })
            .map_err(so_err_to_py)?
        }
        (None, None) => {
            let t_obj = time.ok_or_else(|| {
                PyValueError::new_err(
                    "fit_aft requires (`time`, `event`) or (`lower_time`, `upper_time`)",
                )
            })?;
            let e_obj = event.ok_or_else(|| {
                PyValueError::new_err(
                    "fit_aft requires (`time`, `event`) or (`lower_time`, `upper_time`)",
                )
            })?;
            let th = Array1F64::extract(t_obj)?;
            let ts = th.as_slice()?;
            let ev = extract_bool_vec(e_obj)?;
            py.detach(|| -> so_core::SoResult<_> {
                let fit = AftModel::fit(xref, ts, &ev, fam, &cfg)?;
                let (med, exp, surv) = if let Some(px) = pxref {
                    let med = fit.predict_median(px)?;
                    let exp = fit.predict_expectation(px)?;
                    let surv = match pts {
                        Some(times) => Some(fit.predict_survival_function(px, times)?),
                        None => None,
                    };
                    (Some(med), Some(exp), surv)
                } else {
                    (None, None, None)
                };
                Ok((fit, med, exp, surv))
            })
            .map_err(so_err_to_py)?
        }
        _ => {
            return Err(PyValueError::new_err(
                "fit_aft requires both `lower_time` and `upper_time` for interval-censored fits",
            ));
        }
    };

    Ok(PyAftResult {
        fit: Arc::new(fit),
        pred_median,
        pred_exp,
        pred_surv,
    })
}

/// Fit a parametric Accelerated Failure Time (AFT) survival model directly from a
/// Wilkinson–Rogers formula against a Polars, PyArrow, Pandas DataFrame (via Arrow PyCapsule)
/// or Python dict, returning a frozen [`AftResult`] handle.
#[pyfunction]
#[pyo3(signature = (
    formula,
    data,
    time_col,
    event_col,
    family = "weibull",
    alpha = 0.05,
    weights = None,
    ridge = 0.0,
    knots = None,
    robust = false,
    clusters = None,
    predict_x = None,
    predict_times = None,
    weight_type = None,
    missing = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full formula AFT configuration + typed weights + missing policy + prediction surface"
)]
fn fit_aft_formula(
    py: Python<'_>,
    formula: &str,
    data: &Bound<'_, PyAny>,
    time_col: &str,
    event_col: &str,
    family: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    weights: Option<&Bound<'_, PyAny>>,
    ridge: f64,
    knots: Option<&Bound<'_, PyAny>>,
    robust: bool,
    clusters: Option<&Bound<'_, PyAny>>,
    predict_x: Option<&Bound<'_, PyAny>>,
    predict_times: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyAftResult> {
    let table = extract_table(py, data)?;
    let knots_vec = match knots {
        Some(k) => Some(Array1F64::extract(k)?.as_slice()?.to_vec()),
        None => None,
    };
    let fam = parse_aft_family(family, knots_vec)?;
    let cfg = AftConfig {
        weights: extract_opt_typed_weights(weights, weight_type, Some(&table))?,
        missing: parse_opt_missing_policy(missing, MissingPolicy::Omit)?,
        robust,
        clusters: extract_opt_id_with_table(clusters, Some(&table))?,
        ridge,
        alpha,
        ..AftConfig::default()
    };

    let pred_in = match predict_x {
        Some(px) if !px.is_none() => Some(extract_surv_pred_input(py, px)?),
        _ => None,
    };
    let pred_ref = match &pred_in {
        Some(SurvPredInput::Matrix(m)) => Some(Ok(m.as_mat_ref()?)),
        Some(SurvPredInput::Table(t)) => Some(Err(t)),
        None => None,
    };
    let pth = match predict_times {
        Some(pt) => Some(Array1F64::extract(pt)?),
        None => None,
    };
    let pts = match &pth {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, pred_median, pred_exp, pred_surv) = py
        .detach(|| -> so_core::SoResult<_> {
            let view = table.as_view();
            let fit = AftModel::fit_formula(formula, &view, time_col, event_col, fam, &cfg)?;
            let (med, exp, surv) = match pred_ref {
                Some(Ok(px)) => {
                    let med = fit.predict_median(px)?;
                    let exp = fit.predict_expectation(px)?;
                    let surv = match pts {
                        Some(times) => Some(fit.predict_survival_function(px, times)?),
                        None => None,
                    };
                    (Some(med), Some(exp), surv)
                }
                Some(Err(tbl)) => {
                    let xm = resolve_aft_predict_matrix(&fit, tbl)?;
                    let med = fit.predict_median(xm.as_ref())?;
                    let exp = fit.predict_expectation(xm.as_ref())?;
                    let surv = match pts {
                        Some(times) => Some(fit.predict_survival_function(xm.as_ref(), times)?),
                        None => None,
                    };
                    (Some(med), Some(exp), surv)
                }
                None => (None, None, None),
            };
            Ok((fit, med, exp, surv))
        })
        .map_err(so_err_to_py)?;

    Ok(PyAftResult {
        fit: Arc::new(fit),
        pred_median,
        pred_exp,
        pred_surv,
    })
}

/// Fit a Royston–Parmar (2002) flexible natural-cubic-spline parametric survival model.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    df = 3,
    scale = "hazard",
    alpha = 0.05,
    feature_names = None,
    predict_x = None,
    predict_times = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RoystonParmarConfig + optional prediction evaluation surface"
)]
fn fit_royston_parmar(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    df: usize,
    scale: &str,
    alpha: f64,
    feature_names: Option<Vec<String>>,
    predict_x: Option<&Bound<'_, PyAny>>,
    predict_times: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRoystonParmarResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let rp_scale = parse_rp_scale(scale)?;
    let cfg = RoystonParmarConfig {
        alpha,
        col_names: feature_names,
        ..RoystonParmarConfig::default()
    };
    let pxh = match predict_x {
        Some(px) => Some(extract_design_2d(px)?),
        None => None,
    };
    let pxref = match &pxh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let pth = match predict_times {
        Some(pt) => Some(Array1F64::extract(pt)?),
        None => None,
    };
    let pts = match &pth {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, pred_surv, pred_haz): (
        RoystonParmarFit,
        Option<so_linalg::Mat<f64>>,
        Option<so_linalg::Mat<f64>>,
    ) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = RoystonParmarModel::fit(xref, ts, &ev, df, rp_scale, &cfg)?;
            let (surv, haz) = match (pxref, pts) {
                (Some(px), Some(times)) => (
                    Some(fit.predict_survival_function(px, times)?),
                    Some(fit.predict_hazard_function(px, times)?),
                ),
                _ => (None, None),
            };
            Ok((fit, surv, haz))
        })
        .map_err(so_err_to_py)?;

    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("scale", rp_scale_label(fit.scale))?;
    out.set_item("df", fit.df)?;
    out.set_item("gamma_intercept", fit.gamma_intercept)?;
    out.set_item("gamma", vec_f64_to_pyarray1(py, fit.gamma))?;
    out.set_item("coef", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("params", vec_f64_to_pyarray1(py, fit.params))?;
    out.set_item("param_names", fit.param_names)?;
    out.set_item("se", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_stats", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_events", fit.n_events)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("feature_names", fit.col_names)?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("summary", summary_md)?;
    match pred_surv {
        Some(m) => out.set_item("predicted_survival", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("predicted_survival", py.None())?,
    }
    match pred_haz {
        Some(m) => out.set_item("predicted_hazard", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("predicted_hazard", py.None())?,
    }
    Ok(PyRoystonParmarResult::from_dict(out))
}

// ============================================================================
// Competing Risks (Aalen–Johansen CIF & Fine–Gray Subdistribution Hazards)
// ============================================================================

/// Fit the non-parametric Aalen–Johansen Cumulative Incidence Function (CIF)
/// for `event_of_interest >= 1` (`0` denotes right-censoring).
#[pyfunction]
#[pyo3(signature = (time, event, event_of_interest = 1, alpha = 0.05, eval_times = None))]
fn aalen_johansen(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    event_of_interest: usize,
    alpha: f64,
    eval_times: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySurvivalCurveResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_usize_vec(event)?;
    let eh = match eval_times {
        Some(et) => Some(Array1F64::extract(et)?),
        None => None,
    };
    let es = match &eh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, cif_at): (AalenJohansenFit, Option<Vec<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = AalenJohansen::fit(ts, &ev, event_of_interest, alpha)?;
            let cif_at = es.map(|grid| grid.iter().map(|&t| fit.cif_at(t)).collect());
            Ok((fit, cif_at))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("target_cause", fit.target_cause)?;
    out.set_item("timeline", vec_f64_to_pyarray1(py, fit.timeline))?;
    out.set_item("cif", vec_f64_to_pyarray1(py, fit.cif))?;
    out.set_item(
        "overall_survival",
        vec_f64_to_pyarray1(py, fit.overall_survival),
    )?;
    out.set_item("variance", vec_f64_to_pyarray1(py, fit.variance))?;
    out.set_item("std_err", vec_f64_to_pyarray1(py, fit.std_error))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, fit.ci_lower))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, fit.ci_upper))?;
    out.set_item("n_at_risk", vec_f64_to_pyarray1(py, fit.n_at_risk))?;
    out.set_item(
        "n_target_events",
        vec_f64_to_pyarray1(py, fit.n_target_events),
    )?;
    out.set_item(
        "n_competing_events",
        vec_f64_to_pyarray1(py, fit.n_competing_events),
    )?;
    out.set_item("n_censored", vec_f64_to_pyarray1(py, fit.n_censored))?;
    match cif_at {
        Some(v) => out.set_item("cif_at", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("cif_at", py.None())?,
    }
    out.set_item("alpha", fit.alpha)?;
    out.set_item("n_obs", fit.n_obs)?;
    Ok(PySurvivalCurveResult::from_dict(out))
}

/// Fit a Fine & Gray (1999) proportional subdistribution hazard competing-risks model.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    event_of_interest = 1,
    alpha = 0.05,
    penalizer = 0.0,
    l1_ratio = 0.0,
    max_iter = 100,
    tol = 1e-9,
    feature_names = None,
    predict_x = None,
    predict_times = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches FineGrayConfig + optional CIF prediction surface"
)]
fn fit_fine_gray(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    event_of_interest: usize,
    alpha: f64,
    penalizer: f64,
    l1_ratio: f64,
    max_iter: usize,
    tol: f64,
    feature_names: Option<Vec<String>>,
    predict_x: Option<&Bound<'_, PyAny>>,
    predict_times: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyFineGrayResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_usize_vec(event)?;
    let xh = extract_design_2d(x)?;
    let xref = xh.as_mat_ref()?;
    let cfg = FineGrayConfig {
        penalizer,
        l1_ratio,
        max_iter,
        tol,
        alpha,
        col_names: feature_names,
    };
    let pxh = match predict_x {
        Some(px) => Some(extract_design_2d(px)?),
        None => None,
    };
    let pxref = match &pxh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let pth = match predict_times {
        Some(pt) => Some(Array1F64::extract(pt)?),
        None => None,
    };
    let pts = match &pth {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let (fit, pred_sh, pred_cif): (FineGrayFit, Option<Vec<f64>>, Option<so_linalg::Mat<f64>>) = py
        .detach(|| -> so_core::SoResult<_> {
            let fit = FineGrayModel::fit(xref, ts, &ev, event_of_interest, &cfg)?;
            let (sh, cif) = if let Some(px) = pxref {
                let sh = fit.predict_partial_subhazard(px)?;
                let cif = match pts {
                    Some(times) => Some(fit.predict_cif(px, times)?),
                    None => None,
                };
                (Some(sh), cif)
            } else {
                (None, None)
            };
            Ok((fit, sh, cif))
        })
        .map_err(so_err_to_py)?;

    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("target_cause", fit.target_cause)?;
    out.set_item("coef", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item(
        "subdist_hazard_ratios",
        vec_f64_to_pyarray1(py, fit.subdistribution_hazard_ratios),
    )?;
    out.set_item("se", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("naive_vcov", mat_to_pyarray2(py, fit.naive_vcov.as_ref())?)?;
    out.set_item("z_stats", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("shr_conf_int", conf_ints_to_pylist(py, &fit.shr_conf_int)?)?;
    out.set_item("log_likelihood", fit.log_partial_likelihood)?;
    out.set_item("null_log_likelihood", fit.null_log_partial_likelihood)?;
    out.set_item("lr_test", hypothesis_test_to_dict(py, fit.lr_test)?)?;
    out.set_item("wald_test", hypothesis_test_to_dict(py, fit.wald_test)?)?;
    out.set_item(
        "baseline_times",
        vec_f64_to_pyarray1(py, fit.baseline_times),
    )?;
    out.set_item(
        "baseline_subhazard",
        vec_f64_to_pyarray1(py, fit.baseline_subhazard),
    )?;
    out.set_item(
        "centered_baseline_subhazard",
        vec_f64_to_pyarray1(py, fit.centered_baseline_subhazard),
    )?;
    out.set_item("x_mean", vec_f64_to_pyarray1(py, fit.x_mean))?;
    out.set_item("feature_names", fit.col_names)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_target_events", fit.n_target_events)?;
    out.set_item("n_competing_events", fit.n_competing_events)?;
    out.set_item("n_censored", fit.n_censored)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("summary", summary_md)?;
    match pred_sh {
        Some(v) => out.set_item("predicted_partial_subhazard", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("predicted_partial_subhazard", py.None())?,
    }
    match pred_cif {
        Some(m) => out.set_item("predicted_cif", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("predicted_cif", py.None())?,
    }
    Ok(PyFineGrayResult::from_dict(out))
}

// ============================================================================
// Survival Evaluation Metrics
// ============================================================================

/// Compute Harrell's concordance index ($C$-index) in $O(n \log n)$ time.
///
/// Follows the `lifelines` survival-score convention: higher `predicted_scores`
/// indicate longer predicted survival (e.g., predicted median survival or $-\eta_i$),
/// in contrast to `uno_c_index` and `time_dependent_auc` which accept `risk_scores`
/// (higher = higher hazard / shorter survival).
#[pyfunction]
#[pyo3(signature = (time, event, predicted_scores))]
fn concordance_index(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    predicted_scores: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let sh = Array1F64::extract(predicted_scores)?;
    let ss = sh.as_slice()?;
    py.detach(|| so_survival::concordance_index(ts, &ev, ss))
        .map_err(so_err_to_py)
}

/// Compute Harrell's concordance index together with exact concordant, discordant,
/// tied-risk, and total comparable pair counts.
///
/// Follows the `lifelines` survival-score convention: higher `predicted_scores`
/// indicate longer predicted survival (e.g., predicted median survival or $-\eta_i$),
/// in contrast to `uno_c_index` and `time_dependent_auc` which accept `risk_scores`
/// (higher = higher hazard / shorter survival).
#[pyfunction]
#[pyo3(signature = (time, event, predicted_scores))]
fn concordance_index_details(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    predicted_scores: &Bound<'_, PyAny>,
) -> PyResult<PyConcordanceResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let sh = Array1F64::extract(predicted_scores)?;
    let ss = sh.as_slice()?;
    let res: ConcordanceResult = py
        .detach(|| so_survival::concordance_index_details(ts, &ev, ss))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("c_index", res.c_index)?;
    out.set_item("concordant", res.concordant)?;
    out.set_item("discordant", res.discordant)?;
    out.set_item("tied_risk", res.tied_risk)?;
    out.set_item("comparable", res.comparable)?;
    Ok(PyConcordanceResult::from_dict(out))
}

/// Compute Uno et al. (2011) IPCW-weighted concordance index
/// (higher `risk_scores` = higher hazard / shorter survival).
#[pyfunction]
#[pyo3(signature = (train_time, train_event, test_time, test_event, risk_scores, tau = None))]
fn uno_c_index(
    py: Python<'_>,
    train_time: &Bound<'_, PyAny>,
    train_event: &Bound<'_, PyAny>,
    test_time: &Bound<'_, PyAny>,
    test_event: &Bound<'_, PyAny>,
    risk_scores: &Bound<'_, PyAny>,
    tau: Option<f64>,
) -> PyResult<f64> {
    let tr_th = Array1F64::extract(train_time)?;
    let tr_ts = tr_th.as_slice()?;
    let tr_ev = extract_bool_vec(train_event)?;
    let te_th = Array1F64::extract(test_time)?;
    let te_ts = te_th.as_slice()?;
    let te_ev = extract_bool_vec(test_event)?;
    let sh = Array1F64::extract(risk_scores)?;
    let ss = sh.as_slice()?;
    py.detach(|| so_survival::uno_c_index(tr_ts, &tr_ev, te_ts, &te_ev, ss, tau))
        .map_err(so_err_to_py)
}

/// Compute Graf et al. (1999) IPCW Brier score at evaluation time `eval_time`.
#[pyfunction]
#[pyo3(signature = (train_time, train_event, test_time, test_event, surv_probs, eval_time))]
fn ipcw_brier_score(
    py: Python<'_>,
    train_time: &Bound<'_, PyAny>,
    train_event: &Bound<'_, PyAny>,
    test_time: &Bound<'_, PyAny>,
    test_event: &Bound<'_, PyAny>,
    surv_probs: &Bound<'_, PyAny>,
    eval_time: f64,
) -> PyResult<f64> {
    let tr_th = Array1F64::extract(train_time)?;
    let tr_ts = tr_th.as_slice()?;
    let tr_ev = extract_bool_vec(train_event)?;
    let te_th = Array1F64::extract(test_time)?;
    let te_ts = te_th.as_slice()?;
    let te_ev = extract_bool_vec(test_event)?;
    let ph = Array1F64::extract(surv_probs)?;
    let ps = ph.as_slice()?;
    py.detach(|| so_survival::ipcw_brier_score(tr_ts, &tr_ev, te_ts, &te_ev, ps, eval_time))
        .map_err(so_err_to_py)
}

/// Compute Graf et al. (1999) trapezoidal Integrated Brier Score across strictly increasing `eval_times`.
#[pyfunction]
#[pyo3(signature = (train_time, train_event, test_time, test_event, surv_matrix, eval_times))]
fn integrated_brier_score(
    py: Python<'_>,
    train_time: &Bound<'_, PyAny>,
    train_event: &Bound<'_, PyAny>,
    test_time: &Bound<'_, PyAny>,
    test_event: &Bound<'_, PyAny>,
    surv_matrix: &Bound<'_, PyAny>,
    eval_times: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let tr_th = Array1F64::extract(train_time)?;
    let tr_ts = tr_th.as_slice()?;
    let tr_ev = extract_bool_vec(train_event)?;
    let te_th = Array1F64::extract(test_time)?;
    let te_ts = te_th.as_slice()?;
    let te_ev = extract_bool_vec(test_event)?;
    let sm = Array2F64::extract(surv_matrix)?;
    let sm_ref = sm.as_mat_ref()?;
    let eth = Array1F64::extract(eval_times)?;
    let ets = eth.as_slice()?;
    py.detach(|| so_survival::integrated_brier_score(tr_ts, &tr_ev, te_ts, &te_ev, sm_ref, ets))
        .map_err(so_err_to_py)
}

/// Compute Hung–Chiang (2010) / Uno et al. (2007) IPCW cumulative/dynamic time-dependent ROC-AUC
/// (higher `risk_scores` = higher hazard / shorter survival).
#[pyfunction]
#[pyo3(signature = (train_time, train_event, test_time, test_event, risk_scores, eval_time))]
fn time_dependent_auc(
    py: Python<'_>,
    train_time: &Bound<'_, PyAny>,
    train_event: &Bound<'_, PyAny>,
    test_time: &Bound<'_, PyAny>,
    test_event: &Bound<'_, PyAny>,
    risk_scores: &Bound<'_, PyAny>,
    eval_time: f64,
) -> PyResult<f64> {
    let tr_th = Array1F64::extract(train_time)?;
    let tr_ts = tr_th.as_slice()?;
    let tr_ev = extract_bool_vec(train_event)?;
    let te_th = Array1F64::extract(test_time)?;
    let te_ts = te_th.as_slice()?;
    let te_ev = extract_bool_vec(test_event)?;
    let sh = Array1F64::extract(risk_scores)?;
    let ss = sh.as_slice()?;
    py.detach(|| so_survival::time_dependent_auc(tr_ts, &tr_ev, te_ts, &te_ev, ss, eval_time))
        .map_err(so_err_to_py)
}

// ============================================================================
// Wave C4 (Slice 3C): RSF, Coxnet, Mixture Cure, Shared Frailty, Aalen,
// Turnbull NPMLE, and Survival Calibration
// ============================================================================

fn parse_rsf_split_rule(name: &str) -> PyResult<RsfSplitRule> {
    match name.to_ascii_lowercase().as_str() {
        "logrank" | "log_rank" | "log-rank" => Ok(RsfSplitRule::LogRank),
        "logrank_score" | "log_rank_score" | "log-rank-score" | "score" => {
            Ok(RsfSplitRule::LogRankScore)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid RSF split_rule `{other}` (expected 'logrank' or 'logrank_score')"
        ))),
    }
}

fn rsf_split_rule_label(rule: RsfSplitRule) -> &'static str {
    match rule {
        RsfSplitRule::LogRank => "logrank",
        RsfSplitRule::LogRankScore => "logrank_score",
    }
}

fn parse_rsf_sample_mode(name: &str, subsample_fraction: f64) -> PyResult<RsfSampleMode> {
    match name.to_ascii_lowercase().as_str() {
        "bootstrap" | "swr" => Ok(RsfSampleMode::Bootstrap),
        "subsample" | "swor" => Ok(RsfSampleMode::Subsample {
            fraction: subsample_fraction,
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid RSF sample_mode `{other}` (expected 'bootstrap' or 'subsample')"
        ))),
    }
}

fn rsf_sample_mode_label(mode: RsfSampleMode) -> &'static str {
    match mode {
        RsfSampleMode::Bootstrap => "bootstrap",
        RsfSampleMode::Subsample { .. } => "subsample",
    }
}

fn parse_rsf_split_search(name: &str, n_split: usize) -> PyResult<RsfSplitSearch> {
    match name.to_ascii_lowercase().as_str() {
        "exact" => Ok(RsfSplitSearch::Exact),
        "random" => Ok(RsfSplitSearch::Random { n_split }),
        "quantile" => Ok(RsfSplitSearch::Quantile { n_split }),
        other => Err(PyValueError::new_err(format!(
            "invalid RSF split_search `{other}` (expected 'exact', 'random', or 'quantile')"
        ))),
    }
}

fn rsf_split_search_label(search: RsfSplitSearch) -> &'static str {
    match search {
        RsfSplitSearch::Exact => "exact",
        RsfSplitSearch::Random { .. } => "random",
        RsfSplitSearch::Quantile { .. } => "quantile",
    }
}

fn parse_cure_latency(name: &str) -> PyResult<CureLatency> {
    match name.to_ascii_lowercase().as_str() {
        "weibull" => Ok(CureLatency::Weibull),
        "cox" | "ph" => Ok(CureLatency::Cox),
        other => Err(PyValueError::new_err(format!(
            "invalid mixture cure latency `{other}` (expected 'weibull' or 'cox')"
        ))),
    }
}

fn cure_latency_label(latency: CureLatency) -> &'static str {
    match latency {
        CureLatency::Weibull => "weibull",
        CureLatency::Cox => "cox",
    }
}

fn parse_frailty_dist(name: &str) -> PyResult<FrailtyDist> {
    match name.to_ascii_lowercase().as_str() {
        "gamma" => Ok(FrailtyDist::Gamma),
        "log_normal" | "lognormal" | "log-normal" | "gaussian" => Ok(FrailtyDist::LogNormal),
        other => Err(PyValueError::new_err(format!(
            "invalid frailty dist `{other}` (expected 'gamma' or 'log_normal')"
        ))),
    }
}

fn frailty_dist_label(dist: FrailtyDist) -> &'static str {
    match dist {
        FrailtyDist::Gamma => "gamma",
        FrailtyDist::LogNormal => "log_normal",
    }
}

fn parse_aalen_weight_kind(name: &str) -> PyResult<AalenWeightKind> {
    match name.to_ascii_lowercase().as_str() {
        "variance_inverse" | "variance-inverse" | "var_inv" | "aalen" => {
            Ok(AalenWeightKind::VarianceInverse)
        }
        "uniform" | "unit" => Ok(AalenWeightKind::Uniform),
        other => Err(PyValueError::new_err(format!(
            "invalid Aalen weight_kind `{other}` (expected 'variance_inverse' or 'uniform')"
        ))),
    }
}

fn parse_surv_calib_method(name: &str) -> PyResult<SurvCalibMethod> {
    match name.to_ascii_lowercase().as_str() {
        "natural_spline" | "natural-spline" | "spline" => Ok(SurvCalibMethod::NaturalSpline),
        "ipcw_loess" | "ipcw-loess" | "loess" => Ok(SurvCalibMethod::IpcwLoess),
        other => Err(PyValueError::new_err(format!(
            "invalid survival calibration method `{other}` (expected 'natural_spline' or 'ipcw_loess')"
        ))),
    }
}

// ----------------------------------------------------------------------------
// 1. Random Survival Forest (`RsfResult` + `fit_rsf`)
// ----------------------------------------------------------------------------

const RSF_MAPPING_KEYS: &[&str] = &[
    "n_obs",
    "n_features",
    "n_trees",
    "event_times",
    "oob_mortality",
    "oob_c_index",
    "oob_error",
    "vimp",
    "split_rule",
    "split_search",
    "sample_mode",
    "min_node_size",
    "max_depth",
    "mtry",
    "seed",
];

/// Frozen Random Survival Forest result handle returned by `fit_rsf`.
#[pyclass(frozen, mapping, name = "RsfResult", module = "statoxide.survival")]
struct PyRsfResult {
    fit: RandomSurvivalForest,
}

impl PyReadonlyMapping for PyRsfResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RSF_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_features", self.fit.n_features)?;
        out.set_item("n_trees", self.fit.n_trees)?;
        out.set_item(
            "event_times",
            PyArray1::from_slice(py, &self.fit.event_times),
        )?;
        out.set_item(
            "oob_mortality",
            PyArray1::from_slice(py, &self.fit.oob_mortality),
        )?;
        out.set_item("oob_c_index", self.fit.oob_c_index)?;
        out.set_item("oob_error", self.fit.oob_error)?;
        match &self.fit.vimp {
            Some(v) => out.set_item("vimp", PyArray1::from_slice(py, v))?,
            None => out.set_item("vimp", py.None())?,
        }
        out.set_item(
            "split_rule",
            rsf_split_rule_label(self.fit.config.split_rule),
        )?;
        out.set_item(
            "split_search",
            rsf_split_search_label(self.fit.config.split_search),
        )?;
        out.set_item(
            "sample_mode",
            rsf_sample_mode_label(self.fit.config.sample_mode),
        )?;
        out.set_item("min_node_size", self.fit.config.min_node_size)?;
        out.set_item("max_depth", self.fit.config.max_depth)?;
        out.set_item("mtry", self.fit.config.mtry)?;
        out.set_item("seed", self.fit.config.seed)?;
        Ok(out)
    }
}

#[pymethods]
impl PyRsfResult {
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
        self.fit.n_trees
    }
    #[getter]
    fn event_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.event_times)
    }
    #[getter]
    fn oob_mortality<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.oob_mortality)
    }
    #[getter]
    fn oob_c_index(&self) -> Option<f64> {
        self.fit.oob_c_index
    }
    #[getter]
    fn oob_error(&self) -> Option<f64> {
        self.fit.oob_error
    }
    #[getter]
    fn vimp<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.fit.vimp {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn split_rule(&self) -> &'static str {
        rsf_split_rule_label(self.fit.config.split_rule)
    }
    #[getter]
    fn split_search(&self) -> &'static str {
        rsf_split_search_label(self.fit.config.split_search)
    }
    #[getter]
    fn sample_mode(&self) -> &'static str {
        rsf_sample_mode_label(self.fit.config.sample_mode)
    }
    #[getter]
    fn min_node_size(&self) -> usize {
        self.fit.config.min_node_size
    }
    #[getter]
    fn max_depth(&self) -> Option<usize> {
        self.fit.config.max_depth
    }
    #[getter]
    fn mtry(&self) -> Option<usize> {
        self.fit.config.mtry
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.fit.config.seed
    }

    #[pyo3(signature = (x, times = None))]
    fn predict_chf<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        times: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = extract_design_2d(x)?;
        let xref = xm.as_mat_ref()?;
        let th = match times {
            Some(t_obj) if !t_obj.is_none() => Some(Array1F64::extract(t_obj)?),
            _ => None,
        };
        let ts = match &th {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let m = py
            .detach(|| self.fit.predict_chf(xref, ts))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, m.as_ref())
    }

    #[pyo3(signature = (x, times = None))]
    fn predict_survival<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        times: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = extract_design_2d(x)?;
        let xref = xm.as_mat_ref()?;
        let th = match times {
            Some(t_obj) if !t_obj.is_none() => Some(Array1F64::extract(t_obj)?),
            _ => None,
        };
        let ts = match &th {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let m = py
            .detach(|| self.fit.predict_survival(xref, ts))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, m.as_ref())
    }

    #[pyo3(signature = (x))]
    fn predict_risk<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xm = extract_design_2d(x)?;
        let xref = xm.as_mat_ref()?;
        let risks = py
            .detach(|| self.fit.predict_risk(xref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, risks))
    }

    #[pyo3(signature = (time, event, x))]
    fn permutation_vimp<'py>(
        &self,
        py: Python<'py>,
        time: &Bound<'py, PyAny>,
        event: &Bound<'py, PyAny>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let th = Array1F64::extract(time)?;
        let ts = th.as_slice()?;
        let ev = extract_bool_vec(event)?;
        let xm = extract_design_2d(x)?;
        let xref = xm.as_mat_ref()?;
        let vimp = py
            .detach(|| self.fit.permutation_vimp(xref, ts, &ev))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, vimp))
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
            "RsfResult(n_obs={}, n_features={}, n_trees={}, split_rule='{}', oob_c_index={:?})",
            self.fit.n_obs,
            self.fit.n_features,
            self.fit.n_trees,
            rsf_split_rule_label(self.fit.config.split_rule),
            self.fit.oob_c_index,
        )
    }
}

/// Fit a Random Survival Forest ensemble (Ishwaran et al. 2008).
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    n_trees = 100,
    max_depth = None,
    min_node_size = 15,
    min_events = 2,
    min_child_events = 1,
    mtry = None,
    split_rule = "logrank",
    split_search = "quantile",
    n_split = 32,
    sample_mode = "subsample",
    subsample_fraction = 0.632,
    seed = 42,
    compute_vimp = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full RsfConfig hyperparameters for RandomSurvivalForest::fit"
)]
fn fit_rsf(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_trees: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_depth: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] min_node_size: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] min_events: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] min_child_events: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] mtry: Option<usize>,
    split_rule: &str,
    split_search: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_split: usize,
    sample_mode: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] subsample_fraction: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    compute_vimp: bool,
) -> PyResult<PyRsfResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xm = extract_design_2d(x)?;
    let xref = xm.as_mat_ref()?;

    let cfg = RsfConfig {
        n_trees,
        max_depth,
        min_node_size,
        min_events,
        min_child_events,
        mtry,
        split_rule: parse_rsf_split_rule(split_rule)?,
        split_search: parse_rsf_split_search(split_search, n_split)?,
        sample_mode: parse_rsf_sample_mode(sample_mode, subsample_fraction)?,
        seed,
        compute_vimp,
    };

    let fit = py
        .detach(|| RandomSurvivalForest::fit(xref, ts, &ev, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRsfResult { fit })
}

// ----------------------------------------------------------------------------
// 2. Elastic-Net Cox Path & Cross-Validation (`CoxnetResult`, `CvCoxnetResult`)
// ----------------------------------------------------------------------------

const COXNET_MAPPING_KEYS: &[&str] = &[
    "lambdas",
    "coefficients",
    "n_nonzero",
    "log_partial_likelihoods",
    "deviance_ratios",
    "null_log_partial_likelihood",
    "saturated_log_partial_likelihood",
    "kkt_violations",
    "converged",
    "col_means",
    "col_scales",
    "event_times",
    "baseline_chf",
    "n_obs",
    "n_features",
    "l1_ratio",
    "ties",
];

/// Frozen Elastic-Net Cox regularization path result handle returned by `fit_coxnet`.
#[pyclass(frozen, mapping, name = "CoxnetResult", module = "statoxide.survival")]
struct PyCoxnetResult {
    fit: CoxnetModel,
}

impl PyReadonlyMapping for PyCoxnetResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(COXNET_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.fit.lambdas))?;
        out.set_item(
            "coefficients",
            mat_to_pyarray2(py, self.fit.coefficients.as_ref())?,
        )?;
        out.set_item(
            "n_nonzero",
            vec_usize_to_pyarray1(py, self.fit.n_nonzero.clone())?,
        )?;
        out.set_item(
            "log_partial_likelihoods",
            PyArray1::from_slice(py, &self.fit.log_partial_likelihoods),
        )?;
        out.set_item(
            "deviance_ratios",
            PyArray1::from_slice(py, &self.fit.deviance_ratios),
        )?;
        out.set_item(
            "null_log_partial_likelihood",
            self.fit.null_log_partial_likelihood,
        )?;
        out.set_item(
            "saturated_log_partial_likelihood",
            self.fit.saturated_log_partial_likelihood,
        )?;
        out.set_item(
            "kkt_violations",
            PyArray1::from_slice(py, &self.fit.kkt_violations),
        )?;
        out.set_item("converged", self.fit.converged.clone())?;
        out.set_item("col_means", PyArray1::from_slice(py, &self.fit.col_means))?;
        out.set_item("col_scales", PyArray1::from_slice(py, &self.fit.col_scales))?;
        out.set_item(
            "event_times",
            PyArray1::from_slice(py, &self.fit.event_times),
        )?;
        out.set_item(
            "baseline_chf",
            mat_to_pyarray2(py, self.fit.baseline_chf.as_ref())?,
        )?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_features", self.fit.n_features)?;
        out.set_item("l1_ratio", self.fit.l1_ratio)?;
        out.set_item("ties", tie_method_label(self.fit.tie_method))?;
        Ok(out)
    }
}

#[pymethods]
impl PyCoxnetResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.lambdas)
    }
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.coefficients.as_ref())
    }
    #[getter]
    fn n_nonzero<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.n_nonzero.clone())
    }
    #[getter]
    fn log_partial_likelihoods<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.log_partial_likelihoods)
    }
    #[getter]
    fn deviance_ratios<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.deviance_ratios)
    }
    #[getter]
    fn null_log_partial_likelihood(&self) -> f64 {
        self.fit.null_log_partial_likelihood
    }
    #[getter]
    fn saturated_log_partial_likelihood(&self) -> f64 {
        self.fit.saturated_log_partial_likelihood
    }
    #[getter]
    fn kkt_violations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.kkt_violations)
    }
    #[getter]
    fn converged(&self) -> Vec<bool> {
        self.fit.converged.clone()
    }
    #[getter]
    fn col_means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.col_means)
    }
    #[getter]
    fn col_scales<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.col_scales)
    }
    #[getter]
    fn event_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.event_times)
    }
    #[getter]
    fn baseline_chf<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.baseline_chf.as_ref())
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
    fn l1_ratio(&self) -> f64 {
        self.fit.l1_ratio
    }
    #[getter]
    fn ties(&self) -> &'static str {
        tie_method_label(self.fit.tie_method)
    }

    #[pyo3(signature = (idx))]
    fn coefficients_at<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] idx: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let coef = self.fit.coefficients_at(idx).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, coef))
    }

    #[pyo3(signature = (x, idx))]
    fn predict_risk_at<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] idx: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xm = extract_design_2d(x)?;
        let xref = xm.as_mat_ref()?;
        let risk = py
            .detach(|| self.fit.predict_risk_at(xref, idx))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, risk))
    }

    #[pyo3(signature = (x, idx, times = None))]
    fn predict_survival_at<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] idx: usize,
        times: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = extract_design_2d(x)?;
        let xref = xm.as_mat_ref()?;
        let th = match times {
            Some(t_obj) if !t_obj.is_none() => Some(Array1F64::extract(t_obj)?),
            _ => None,
        };
        let ts = match &th {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let m = py
            .detach(|| self.fit.predict_survival_at(xref, idx, ts))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, m.as_ref())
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
            "CoxnetResult(n_obs={}, n_features={}, n_lambdas={}, l1_ratio={:.3}, ties='{}')",
            self.fit.n_obs,
            self.fit.n_features,
            self.fit.lambdas.len(),
            self.fit.l1_ratio,
            tie_method_label(self.fit.tie_method),
        )
    }
}

const CV_COXNET_MAPPING_KEYS: &[&str] = &[
    "lambdas",
    "cvm",
    "cvsd",
    "best_idx",
    "one_se_idx",
    "lambda_min",
    "lambda_1se",
    "full_fit",
];

/// Frozen stratified K-fold Verweij–van Houwelingen CV result handle returned by `cv_coxnet`.
#[pyclass(
    frozen,
    mapping,
    name = "CvCoxnetResult",
    module = "statoxide.survival"
)]
struct PyCvCoxnetResult {
    fit: CvCoxnetResult,
}

impl PyReadonlyMapping for PyCvCoxnetResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CV_COXNET_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.fit.lambdas))?;
        out.set_item("cvm", PyArray1::from_slice(py, &self.fit.cvm))?;
        out.set_item("cvsd", PyArray1::from_slice(py, &self.fit.cvsd))?;
        out.set_item("best_idx", self.fit.best_idx)?;
        out.set_item("one_se_idx", self.fit.one_se_idx)?;
        out.set_item("lambda_min", self.fit.lambda_min)?;
        out.set_item("lambda_1se", self.fit.lambda_1se)?;
        out.set_item(
            "full_fit",
            Py::new(
                py,
                PyCoxnetResult {
                    fit: self.fit.full_fit.clone(),
                },
            )?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyCvCoxnetResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.lambdas)
    }
    #[getter]
    fn cvm<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.cvm)
    }
    #[getter]
    fn cvsd<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.cvsd)
    }
    #[getter]
    fn best_idx(&self) -> usize {
        self.fit.best_idx
    }
    #[getter]
    fn one_se_idx(&self) -> usize {
        self.fit.one_se_idx
    }
    #[getter]
    fn lambda_min(&self) -> f64 {
        self.fit.lambda_min
    }
    #[getter]
    fn lambda_1se(&self) -> f64 {
        self.fit.lambda_1se
    }
    #[getter]
    fn full_fit(&self) -> PyCoxnetResult {
        PyCoxnetResult {
            fit: self.fit.full_fit.clone(),
        }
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
            "CvCoxnetResult(n_lambdas={}, lambda_min={:.6}, lambda_1se={:.6}, best_idx={}, one_se_idx={})",
            self.fit.lambdas.len(),
            self.fit.lambda_min,
            self.fit.lambda_1se,
            self.fit.best_idx,
            self.fit.one_se_idx,
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared CoxnetConfig builder for fit_coxnet and cv_coxnet"
)]
fn build_coxnet_config(
    l1_ratio: f64,
    n_lambdas: usize,
    lambda_min_ratio: Option<f64>,
    lambdas: Option<&Bound<'_, PyAny>>,
    penalty_factor: Option<&Bound<'_, PyAny>>,
    ties: &str,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    standardize: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<CoxnetConfig> {
    let lambdas_vec = match lambdas {
        Some(obj) if !obj.is_none() => Some(Array1F64::extract(obj)?.as_slice()?.to_vec()),
        _ => None,
    };
    let pf_vec = match penalty_factor {
        Some(obj) if !obj.is_none() => Some(Array1F64::extract(obj)?.as_slice()?.to_vec()),
        _ => None,
    };
    let typed_weights = extract_opt_typed_weights(weights, weight_type, None)?;
    Ok(CoxnetConfig {
        l1_ratio,
        n_lambdas,
        lambda_min_ratio,
        lambdas: lambdas_vec,
        penalty_factor: pf_vec,
        tie_method: parse_tie_method(ties)?,
        weights: typed_weights,
        standardize,
        max_iter,
        tol,
    })
}

/// Fit a warm-started elastic-net Cox proportional hazards regularization path.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    l1_ratio = 1.0,
    n_lambdas = 100,
    lambda_min_ratio = None,
    lambdas = None,
    penalty_factor = None,
    ties = "breslow",
    weights = None,
    weight_type = None,
    standardize = true,
    max_iter = 200,
    tol = 1e-7,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full glmnet CoxnetConfig regularization path options"
)]
fn fit_coxnet(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] l1_ratio: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_lambdas: usize,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] lambda_min_ratio: Option<f64>,
    lambdas: Option<&Bound<'_, PyAny>>,
    penalty_factor: Option<&Bound<'_, PyAny>>,
    ties: &str,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    standardize: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PyCoxnetResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xm = extract_design_2d(x)?;
    let xref = xm.as_mat_ref()?;
    let cfg = build_coxnet_config(
        l1_ratio,
        n_lambdas,
        lambda_min_ratio,
        lambdas,
        penalty_factor,
        ties,
        weights,
        weight_type,
        standardize,
        max_iter,
        tol,
    )?;
    let fit = py
        .detach(|| CoxnetModel::fit(xref, ts, &ev, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCoxnetResult { fit })
}

/// Stratified K-fold Verweij–van Houwelingen cross-validation for elastic-net Cox PH.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    n_folds = 5,
    seed = 42,
    l1_ratio = 1.0,
    n_lambdas = 100,
    lambda_min_ratio = None,
    lambdas = None,
    penalty_factor = None,
    ties = "breslow",
    weights = None,
    weight_type = None,
    standardize = true,
    max_iter = 200,
    tol = 1e-7,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full glmnet cv.glmnet(family='cox') configuration"
)]
fn cv_coxnet(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] l1_ratio: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_lambdas: usize,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] lambda_min_ratio: Option<f64>,
    lambdas: Option<&Bound<'_, PyAny>>,
    penalty_factor: Option<&Bound<'_, PyAny>>,
    ties: &str,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    standardize: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PyCvCoxnetResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xm = extract_design_2d(x)?;
    let xref = xm.as_mat_ref()?;
    let coxnet_cfg = build_coxnet_config(
        l1_ratio,
        n_lambdas,
        lambda_min_ratio,
        lambdas,
        penalty_factor,
        ties,
        weights,
        weight_type,
        standardize,
        max_iter,
        tol,
    )?;
    let cfg = CvCoxnetConfig {
        coxnet: coxnet_cfg,
        n_folds,
        seed,
    };
    let fit = py
        .detach(|| core_cv_coxnet(xref, ts, &ev, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCvCoxnetResult { fit })
}

// ----------------------------------------------------------------------------
// 3. Mixture Cure Model (`MixtureCureResult` + `fit_mixture_cure`)
// ----------------------------------------------------------------------------

const MIXTURE_CURE_MAPPING_KEYS: &[&str] = &[
    "latency",
    "incidence_coef",
    "incidence_std_errors",
    "incidence_p_values",
    "latency_coef",
    "latency_std_errors",
    "latency_p_values",
    "log_scale",
    "log_scale_std_error",
    "scale",
    "vcov",
    "uncured_weights",
    "event_times",
    "baseline_chf",
    "max_event_time",
    "log_likelihood",
    "aic",
    "bic",
    "n_obs",
    "n_events",
    "n_incidence_features",
    "n_latency_features",
    "converged",
    "iterations",
];

/// Frozen Mixture Cure Survival Model result handle returned by `fit_mixture_cure`.
#[pyclass(
    frozen,
    mapping,
    name = "MixtureCureResult",
    module = "statoxide.survival"
)]
struct PyMixtureCureResult {
    fit: MixtureCureFit,
}

impl PyReadonlyMapping for PyMixtureCureResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MIXTURE_CURE_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("latency", cure_latency_label(self.fit.latency))?;
        out.set_item(
            "incidence_coef",
            PyArray1::from_slice(py, &self.fit.incidence_coef),
        )?;
        out.set_item(
            "incidence_std_errors",
            PyArray1::from_slice(py, &self.fit.incidence_std_errors),
        )?;
        out.set_item(
            "incidence_p_values",
            PyArray1::from_slice(py, &self.fit.incidence_p_values),
        )?;
        out.set_item(
            "latency_coef",
            PyArray1::from_slice(py, &self.fit.latency_coef),
        )?;
        out.set_item(
            "latency_std_errors",
            PyArray1::from_slice(py, &self.fit.latency_std_errors),
        )?;
        out.set_item(
            "latency_p_values",
            PyArray1::from_slice(py, &self.fit.latency_p_values),
        )?;
        out.set_item("log_scale", self.fit.log_scale)?;
        out.set_item("log_scale_std_error", self.fit.log_scale_std_error)?;
        out.set_item("scale", self.fit.scale)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.fit.vcov.as_ref())?)?;
        out.set_item(
            "uncured_weights",
            PyArray1::from_slice(py, &self.fit.uncured_weights),
        )?;
        out.set_item(
            "event_times",
            PyArray1::from_slice(py, &self.fit.event_times),
        )?;
        out.set_item(
            "baseline_chf",
            PyArray1::from_slice(py, &self.fit.baseline_chf),
        )?;
        out.set_item("max_event_time", self.fit.max_event_time)?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("aic", self.fit.aic)?;
        out.set_item("bic", self.fit.bic)?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_events", self.fit.n_events)?;
        out.set_item("n_incidence_features", self.fit.n_incidence_features)?;
        out.set_item("n_latency_features", self.fit.n_latency_features)?;
        out.set_item("converged", self.fit.converged)?;
        out.set_item("iterations", self.fit.iterations)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMixtureCureResult {
    #[getter]
    fn latency(&self) -> &'static str {
        cure_latency_label(self.fit.latency)
    }
    #[getter]
    fn incidence_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.incidence_coef)
    }
    #[getter]
    fn incidence_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.incidence_std_errors)
    }
    #[getter]
    fn incidence_p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.incidence_p_values)
    }
    #[getter]
    fn latency_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.latency_coef)
    }
    #[getter]
    fn latency_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.latency_std_errors)
    }
    #[getter]
    fn latency_p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.latency_p_values)
    }
    #[getter]
    fn log_scale(&self) -> Option<f64> {
        self.fit.log_scale
    }
    #[getter]
    fn log_scale_std_error(&self) -> Option<f64> {
        self.fit.log_scale_std_error
    }
    #[getter]
    fn scale(&self) -> Option<f64> {
        self.fit.scale
    }
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov.as_ref())
    }
    #[getter]
    fn uncured_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.uncured_weights)
    }
    #[getter]
    fn event_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.event_times)
    }
    #[getter]
    fn baseline_chf<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.baseline_chf)
    }
    #[getter]
    fn max_event_time(&self) -> f64 {
        self.fit.max_event_time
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
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_events(&self) -> usize {
        self.fit.n_events
    }
    #[getter]
    fn n_incidence_features(&self) -> usize {
        self.fit.n_incidence_features
    }
    #[getter]
    fn n_latency_features(&self) -> usize {
        self.fit.n_latency_features
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }

    #[pyo3(signature = (z_incidence))]
    fn predict_incidence<'py>(
        &self,
        py: Python<'py>,
        z_incidence: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let zm = extract_design_2d(z_incidence)?;
        let zref = zm.as_mat_ref()?;
        let probs = py
            .detach(|| self.fit.predict_incidence(zref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    #[pyo3(signature = (x_latency, times))]
    fn predict_latency_survival<'py>(
        &self,
        py: Python<'py>,
        x_latency: &Bound<'py, PyAny>,
        times: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = extract_design_2d(x_latency)?;
        let xref = xm.as_mat_ref()?;
        let th = Array1F64::extract(times)?;
        let ts = th.as_slice()?;
        let m = py
            .detach(|| self.fit.predict_latency_survival(xref, ts))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, m.as_ref())
    }

    #[pyo3(signature = (x_latency, z_incidence, times))]
    fn predict_survival<'py>(
        &self,
        py: Python<'py>,
        x_latency: &Bound<'py, PyAny>,
        z_incidence: &Bound<'py, PyAny>,
        times: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xm = extract_design_2d(x_latency)?;
        let xref = xm.as_mat_ref()?;
        let zm = extract_design_2d(z_incidence)?;
        let zref = zm.as_mat_ref()?;
        let th = Array1F64::extract(times)?;
        let ts = th.as_slice()?;
        let m = py
            .detach(|| self.fit.predict_survival(xref, zref, ts))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, m.as_ref())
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
            "MixtureCureResult(latency='{}', n_obs={}, n_events={}, log_likelihood={:.4}, converged={})",
            cure_latency_label(self.fit.latency),
            self.fit.n_obs,
            self.fit.n_events,
            self.fit.log_likelihood,
            self.fit.converged,
        )
    }
}

/// Fit a Mixture Cure survival model with logistic incidence and Weibull or Cox latency.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x_latency,
    z_incidence = None,
    latency = "weibull",
    max_iter = 500,
    tol = 1e-7,
    n_boot = 200,
    seed = 42,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full MixtureCureConfig options plus separate latency and incidence designs"
)]
fn fit_mixture_cure(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x_latency: &Bound<'_, PyAny>,
    z_incidence: Option<&Bound<'_, PyAny>>,
    latency: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_boot: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyMixtureCureResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xm = extract_design_2d(x_latency)?;
    let xref = xm.as_mat_ref()?;
    let zm_opt = match z_incidence {
        Some(obj) if !obj.is_none() => Some(extract_design_2d(obj)?),
        _ => None,
    };
    let zref = match &zm_opt {
        Some(zm) => zm.as_mat_ref()?,
        None => xref,
    };
    let cfg = MixtureCureConfig {
        latency: parse_cure_latency(latency)?,
        max_iter,
        tol,
        n_boot,
        seed,
        alpha,
    };
    let fit = py
        .detach(|| MixtureCureModel::fit(xref, zref, ts, &ev, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMixtureCureResult { fit })
}

// ----------------------------------------------------------------------------
// 4. Shared Frailty Cox PH (`SharedFrailtyResult` + `fit_shared_frailty_cox`)
// ----------------------------------------------------------------------------

const SHARED_FRAILTY_MAPPING_KEYS: &[&str] = &[
    "dist",
    "feature_names",
    "coef",
    "se",
    "z_stats",
    "p_values",
    "vcov",
    "frailty_variance",
    "cluster_ids",
    "cluster_log_frailties",
    "cluster_frailties",
    "kendall_tau",
    "edf",
    "marginal_log_likelihood",
    "null_frailty_log_likelihood",
    "frailty_lr_stat",
    "frailty_lr_p_value",
    "n_obs",
    "n_events",
    "n_clusters",
];

/// Frozen Shared Frailty Cox PH result handle returned by `fit_shared_frailty_cox`.
#[pyclass(
    frozen,
    mapping,
    name = "SharedFrailtyResult",
    module = "statoxide.survival"
)]
struct PySharedFrailtyResult {
    fit: SharedFrailtyFit,
}

impl PyReadonlyMapping for PySharedFrailtyResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SHARED_FRAILTY_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("dist", frailty_dist_label(self.fit.dist))?;
        out.set_item("feature_names", self.fit.col_names.clone())?;
        out.set_item("coef", PyArray1::from_slice(py, &self.fit.coefficients))?;
        out.set_item("se", PyArray1::from_slice(py, &self.fit.std_errors))?;
        out.set_item("z_stats", PyArray1::from_slice(py, &self.fit.z_values))?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.fit.p_values))?;
        out.set_item("vcov", mat_to_pyarray2(py, self.fit.vcov.as_ref())?)?;
        out.set_item("frailty_variance", self.fit.frailty_variance)?;
        out.set_item(
            "cluster_ids",
            vec_usize_to_pyarray1(py, self.fit.cluster_ids.clone())?,
        )?;
        out.set_item(
            "cluster_log_frailties",
            PyArray1::from_slice(py, &self.fit.cluster_log_frailties),
        )?;
        out.set_item(
            "cluster_frailties",
            PyArray1::from_slice(py, &self.fit.cluster_frailties),
        )?;
        out.set_item("kendall_tau", self.fit.kendall_tau)?;
        out.set_item("edf", self.fit.edf)?;
        out.set_item("marginal_log_likelihood", self.fit.marginal_log_likelihood)?;
        out.set_item(
            "null_frailty_log_likelihood",
            self.fit.null_frailty_log_likelihood,
        )?;
        out.set_item("frailty_lr_stat", self.fit.frailty_lr_stat)?;
        out.set_item("frailty_lr_p_value", self.fit.frailty_lr_p_value)?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_events", self.fit.n_events)?;
        out.set_item("n_clusters", self.fit.n_clusters)?;
        Ok(out)
    }
}

#[pymethods]
impl PySharedFrailtyResult {
    #[getter]
    fn dist(&self) -> &'static str {
        frailty_dist_label(self.fit.dist)
    }
    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
    }
    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov.as_ref())
    }
    #[getter]
    fn frailty_variance(&self) -> f64 {
        self.fit.frailty_variance
    }
    #[getter]
    fn cluster_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.fit.cluster_ids.clone())
    }
    #[getter]
    fn cluster_log_frailties<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.cluster_log_frailties)
    }
    #[getter]
    fn cluster_frailties<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.cluster_frailties)
    }
    #[getter]
    fn kendall_tau(&self) -> Option<f64> {
        self.fit.kendall_tau
    }
    #[getter]
    fn edf(&self) -> f64 {
        self.fit.edf
    }
    #[getter]
    fn marginal_log_likelihood(&self) -> f64 {
        self.fit.marginal_log_likelihood
    }
    #[getter]
    fn null_frailty_log_likelihood(&self) -> f64 {
        self.fit.null_frailty_log_likelihood
    }
    #[getter]
    fn frailty_lr_stat(&self) -> f64 {
        self.fit.frailty_lr_stat
    }
    #[getter]
    fn frailty_lr_p_value(&self) -> f64 {
        self.fit.frailty_lr_p_value
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_events(&self) -> usize {
        self.fit.n_events
    }
    #[getter]
    fn n_clusters(&self) -> usize {
        self.fit.n_clusters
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
            "SharedFrailtyResult(dist='{}', n_obs={}, n_clusters={}, frailty_variance={:.4}, edf={:.2})",
            frailty_dist_label(self.fit.dist),
            self.fit.n_obs,
            self.fit.n_clusters,
            self.fit.frailty_variance,
            self.fit.edf,
        )
    }
}

/// Fit a Gamma or Log-Normal Shared Frailty Cox Proportional Hazards model.
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    clusters,
    dist = "gamma",
    ties = "breslow",
    n_quad = 20,
    use_ghq = true,
    max_iter = 200,
    tol = 1e-8,
    alpha = 0.05,
    feature_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SharedFrailtyConfig hyperparameters"
)]
fn fit_shared_frailty_cox(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    clusters: &Bound<'_, PyAny>,
    dist: &str,
    ties: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_quad: usize,
    use_ghq: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    feature_names: Option<Vec<String>>,
) -> PyResult<PySharedFrailtyResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xm = extract_design_2d(x)?;
    let xref = xm.as_mat_ref()?;
    let clust = extract_usize_vec(clusters)?;
    let cfg = SharedFrailtyConfig {
        dist: parse_frailty_dist(dist)?,
        tie_method: parse_tie_method(ties)?,
        n_quad,
        use_ghq,
        max_iter,
        tol,
        alpha,
        col_names: feature_names,
    };
    let fit = py
        .detach(|| SharedFrailtyCox::fit(xref, ts, &ev, &clust, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySharedFrailtyResult { fit })
}

// ----------------------------------------------------------------------------
// 5. Aalen Additive Hazard Regression (`AalenResult` + `fit_aalen_additive`)
// ----------------------------------------------------------------------------

const AALEN_MAPPING_KEYS: &[&str] = &[
    "param_names",
    "event_times",
    "increments",
    "cumulative_coefficients",
    "cumulative_std_errors",
    "terminal_cov",
    "test_statistics",
    "test_std_errors",
    "z_values",
    "p_values",
    "n_obs",
    "n_event_times",
];

/// Frozen Aalen Additive Hazard Regression result handle returned by `fit_aalen_additive`.
#[pyclass(frozen, mapping, name = "AalenResult", module = "statoxide.survival")]
struct PyAalenResult {
    fit: AalenFit,
}

impl PyReadonlyMapping for PyAalenResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(AALEN_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("param_names", self.fit.param_names.clone())?;
        out.set_item(
            "event_times",
            PyArray1::from_slice(py, &self.fit.event_times),
        )?;
        out.set_item(
            "increments",
            mat_to_pyarray2(py, self.fit.increments.as_ref())?,
        )?;
        out.set_item(
            "cumulative_coefficients",
            mat_to_pyarray2(py, self.fit.cumulative_coefficients.as_ref())?,
        )?;
        out.set_item(
            "cumulative_std_errors",
            mat_to_pyarray2(py, self.fit.cumulative_std_errors.as_ref())?,
        )?;
        out.set_item(
            "terminal_cov",
            mat_to_pyarray2(py, self.fit.terminal_cov.as_ref())?,
        )?;
        out.set_item(
            "test_statistics",
            PyArray1::from_slice(py, &self.fit.test_statistics),
        )?;
        out.set_item(
            "test_std_errors",
            PyArray1::from_slice(py, &self.fit.test_std_errors),
        )?;
        out.set_item("z_values", PyArray1::from_slice(py, &self.fit.z_values))?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.fit.p_values))?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("n_event_times", self.fit.n_event_times)?;
        Ok(out)
    }
}

#[pymethods]
impl PyAalenResult {
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.fit.param_names.clone()
    }
    #[getter]
    fn event_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.event_times)
    }
    #[getter]
    fn increments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.increments.as_ref())
    }
    #[getter]
    fn cumulative_coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.cumulative_coefficients.as_ref())
    }
    #[getter]
    fn cumulative_std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.cumulative_std_errors.as_ref())
    }
    #[getter]
    fn terminal_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.terminal_cov.as_ref())
    }
    #[getter]
    fn test_statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.test_statistics)
    }
    #[getter]
    fn test_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.test_std_errors)
    }
    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn n_event_times(&self) -> usize {
        self.fit.n_event_times
    }

    #[pyo3(signature = (t))]
    fn cumulative_coef_at<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.fit.cumulative_coef_at(t))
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
            "AalenResult(n_obs={}, n_event_times={}, n_params={})",
            self.fit.n_obs,
            self.fit.n_event_times,
            self.fit.param_names.len(),
        )
    }
}

/// Fit an Aalen Additive Hazard Regression model (Aalen 1989).
#[pyfunction]
#[pyo3(signature = (
    time,
    event,
    x,
    fit_intercept = true,
    weight_kind = "variance_inverse",
    weights = None,
    weight_type = None,
    allow_rank_deficient_tail = false,
    alpha = 0.05,
    feature_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full AalenConfig hyperparameters"
)]
fn fit_aalen_additive(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    fit_intercept: bool,
    weight_kind: &str,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    allow_rank_deficient_tail: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    feature_names: Option<Vec<String>>,
) -> PyResult<PyAalenResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xm = extract_design_2d(x)?;
    let xref = xm.as_mat_ref()?;
    let typed_weights = extract_opt_typed_weights(weights, weight_type, None)?;
    let cfg = AalenConfig {
        fit_intercept,
        weight_kind: parse_aalen_weight_kind(weight_kind)?,
        weights: typed_weights,
        allow_rank_deficient_tail,
        alpha,
        col_names: feature_names,
    };
    let fit = py
        .detach(|| AalenAdditiveModel::fit(xref, ts, &ev, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyAalenResult { fit })
}

// ----------------------------------------------------------------------------
// 6. Turnbull NPMLE for Interval-Censored Data (`TurnbullResult` + `fit_turnbull`)
// ----------------------------------------------------------------------------

const TURNBULL_MAPPING_KEYS: &[&str] = &[
    "intervals",
    "left",
    "right",
    "mass",
    "survival_after",
    "log_likelihood",
    "max_kkt_violation",
    "converged",
    "iterations",
    "n_obs",
];

fn turnbull_intervals_to_pylist<'py>(
    py: Python<'py>,
    fit: &TurnbullFit,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for iv in &fit.intervals {
        let d = PyDict::new(py);
        d.set_item("left", iv.left)?;
        d.set_item("right", iv.right)?;
        d.set_item("mass", iv.mass)?;
        d.set_item("survival_after", iv.survival_after)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Frozen Turnbull NPMLE interval-censored survival result handle returned by `fit_turnbull`.
#[pyclass(
    frozen,
    mapping,
    name = "TurnbullResult",
    module = "statoxide.survival"
)]
struct PyTurnbullResult {
    fit: TurnbullFit,
}

impl PyReadonlyMapping for PyTurnbullResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(TURNBULL_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let left: Vec<f64> = self.fit.intervals.iter().map(|iv| iv.left).collect();
        let right: Vec<f64> = self.fit.intervals.iter().map(|iv| iv.right).collect();
        let mass: Vec<f64> = self.fit.intervals.iter().map(|iv| iv.mass).collect();
        let surv: Vec<f64> = self
            .fit
            .intervals
            .iter()
            .map(|iv| iv.survival_after)
            .collect();
        let out = PyDict::new(py);
        out.set_item("intervals", turnbull_intervals_to_pylist(py, &self.fit)?)?;
        out.set_item("left", vec_f64_to_pyarray1(py, left))?;
        out.set_item("right", vec_f64_to_pyarray1(py, right))?;
        out.set_item("mass", vec_f64_to_pyarray1(py, mass))?;
        out.set_item("survival_after", vec_f64_to_pyarray1(py, surv))?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("max_kkt_violation", self.fit.max_kkt_violation)?;
        out.set_item("converged", self.fit.converged)?;
        out.set_item("iterations", self.fit.iterations)?;
        out.set_item("n_obs", self.fit.n_obs)?;
        Ok(out)
    }
}

#[pymethods]
impl PyTurnbullResult {
    #[getter]
    fn intervals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        turnbull_intervals_to_pylist(py, &self.fit)
    }
    #[getter]
    fn left<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.fit.intervals.iter().map(|iv| iv.left).collect())
    }
    #[getter]
    fn right<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.fit.intervals.iter().map(|iv| iv.right).collect())
    }
    #[getter]
    fn mass<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.fit.intervals.iter().map(|iv| iv.mass).collect())
    }
    #[getter]
    fn survival_after<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(
            py,
            self.fit
                .intervals
                .iter()
                .map(|iv| iv.survival_after)
                .collect(),
        )
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.log_likelihood
    }
    #[getter]
    fn max_kkt_violation(&self) -> f64 {
        self.fit.max_kkt_violation
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }

    #[pyo3(signature = (t))]
    fn survival_bounds_at(
        &self,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> (f64, f64) {
        self.fit.survival_bounds_at(t)
    }

    #[pyo3(signature = (t))]
    fn survival_at(&self, #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64) -> f64 {
        self.fit.survival_at(t)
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
            "TurnbullResult(n_obs={}, n_intervals={}, log_likelihood={:.4}, converged={})",
            self.fit.n_obs,
            self.fit.intervals.len(),
            self.fit.log_likelihood,
            self.fit.converged,
        )
    }
}

/// Fit the Turnbull NPMLE for interval-, left-, and right-censored survival data.
#[pyfunction]
#[pyo3(signature = (
    left,
    right,
    left_open = None,
    right_open = None,
    weights = None,
    max_iter = 500,
    tol = 1e-10,
    use_icm = true,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches TurnbullNpmle::fit and fit_with_open_flags options"
)]
fn fit_turnbull(
    py: Python<'_>,
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    left_open: Option<&Bound<'_, PyAny>>,
    right_open: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    use_icm: bool,
) -> PyResult<PyTurnbullResult> {
    let lh = Array1F64::extract(left)?;
    let ls = lh.as_slice()?;
    let rh = Array1F64::extract(right)?;
    let rs = rh.as_slice()?;
    let wh = match weights {
        Some(obj) if !obj.is_none() => Some(Array1F64::extract(obj)?),
        _ => None,
    };
    let ws = match &wh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cfg = TurnbullConfig {
        max_iter,
        tol,
        use_icm,
    };

    let lo_opt = match left_open {
        Some(obj) if !obj.is_none() => Some(extract_bool_vec(obj)?),
        _ => None,
    };
    let ro_opt = match right_open {
        Some(obj) if !obj.is_none() => Some(extract_bool_vec(obj)?),
        _ => None,
    };

    let fit = match (lo_opt, ro_opt) {
        (None, None) => py
            .detach(|| TurnbullNpmle::fit(ls, rs, ws, &cfg))
            .map_err(so_err_to_py)?,
        (Some(lo), Some(ro)) => py
            .detach(|| TurnbullNpmle::fit_with_open_flags(ls, rs, &lo, &ro, ws, &cfg))
            .map_err(so_err_to_py)?,
        _ => {
            return Err(PyValueError::new_err(
                "`left_open` and `right_open` must both be provided or both omitted",
            ));
        }
    };
    Ok(PyTurnbullResult { fit })
}

// ----------------------------------------------------------------------------
// 7. Survival Calibration (`SurvivalCalibrationResult` + `survival_calibration`)
// ----------------------------------------------------------------------------

const SURV_CALIB_MAPPING_KEYS: &[&str] = &[
    "horizon",
    "ici",
    "e50",
    "e90",
    "e_max",
    "slope",
    "slope_se",
    "intercept",
    "predicted_risk",
    "calibrated_risk",
];

/// Frozen survival calibration diagnostic handle returned by `survival_calibration`.
#[pyclass(
    frozen,
    mapping,
    name = "SurvivalCalibrationResult",
    module = "statoxide.survival"
)]
struct PySurvivalCalibrationResult {
    fit: SurvivalCalibrationResult,
}

impl PyReadonlyMapping for PySurvivalCalibrationResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SURV_CALIB_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("horizon", self.fit.horizon)?;
        out.set_item("ici", self.fit.ici)?;
        out.set_item("e50", self.fit.e50)?;
        out.set_item("e90", self.fit.e90)?;
        out.set_item("e_max", self.fit.e_max)?;
        out.set_item("slope", self.fit.slope)?;
        out.set_item("slope_se", self.fit.slope_se)?;
        out.set_item("intercept", self.fit.intercept)?;
        out.set_item(
            "predicted_risk",
            PyArray1::from_slice(py, &self.fit.predicted_risk),
        )?;
        out.set_item(
            "calibrated_risk",
            PyArray1::from_slice(py, &self.fit.calibrated_risk),
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PySurvivalCalibrationResult {
    #[getter]
    fn horizon(&self) -> f64 {
        self.fit.horizon
    }
    #[getter]
    fn ici(&self) -> f64 {
        self.fit.ici
    }
    #[getter]
    fn e50(&self) -> f64 {
        self.fit.e50
    }
    #[getter]
    fn e90(&self) -> f64 {
        self.fit.e90
    }
    #[getter]
    fn e_max(&self) -> f64 {
        self.fit.e_max
    }
    #[getter]
    fn slope(&self) -> f64 {
        self.fit.slope
    }
    #[getter]
    fn slope_se(&self) -> f64 {
        self.fit.slope_se
    }
    #[getter]
    fn intercept(&self) -> f64 {
        self.fit.intercept
    }
    #[getter]
    fn predicted_risk<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.predicted_risk)
    }
    #[getter]
    fn calibrated_risk<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.calibrated_risk)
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
            "SurvivalCalibrationResult(horizon={:.4}, ici={:.4}, slope={:.4}, intercept={:.4})",
            self.fit.horizon, self.fit.ici, self.fit.slope, self.fit.intercept,
        )
    }
}

/// Compute Austin, Harrell & van Klaveren (2020) survival calibration diagnostics at `horizon`.
#[pyfunction]
#[pyo3(signature = (time, event, predicted_survival, horizon, method = "natural_spline"))]
fn survival_calibration(
    py: Python<'_>,
    time: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    predicted_survival: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] horizon: f64,
    method: &str,
) -> PyResult<PySurvivalCalibrationResult> {
    let th = Array1F64::extract(time)?;
    let ts = th.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let sh = Array1F64::extract(predicted_survival)?;
    let ss = sh.as_slice()?;
    let m = parse_surv_calib_method(method)?;
    let fit = py
        .detach(|| core_survival_calibration(ts, &ev, ss, horizon, m))
        .map_err(so_err_to_py)?;
    Ok(PySurvivalCalibrationResult { fit })
}

// ============================================================================
// Track 4 Slice 4D-1: Multi-State Survival (Aalen–Johansen & Markov Cox),
// Recurrent Event Regression (AG / PWP-TT / PWP-GT / WLW), and
// Mean Cumulative Function (Lawless–Nadeau & Ghosh–Lin)
// ============================================================================

fn parse_transition_covariate_mode(name: &str) -> PyResult<TransitionCovariateMode> {
    match name.to_ascii_lowercase().as_str() {
        "transition_specific" | "transition-specific" | "specific" => {
            Ok(TransitionCovariateMode::TransitionSpecific)
        }
        "shared" | "common" => Ok(TransitionCovariateMode::Shared),
        other => Err(PyValueError::new_err(format!(
            "invalid transition covariate mode `{other}` (expected 'transition_specific' or 'shared')"
        ))),
    }
}

fn transition_covariate_mode_str(mode: TransitionCovariateMode) -> &'static str {
    match mode {
        TransitionCovariateMode::TransitionSpecific => "transition_specific",
        TransitionCovariateMode::Shared => "shared",
    }
}

fn parse_recurrent_method(name: &str) -> PyResult<RecurrentMethod> {
    match name.to_ascii_lowercase().as_str() {
        "andersen_gill" | "andersen-gill" | "ag" => Ok(RecurrentMethod::AndersenGill),
        "pwp_total_time" | "pwp-total-time" | "pwp_tt" | "pwp-tt" => {
            Ok(RecurrentMethod::PwpTotalTime)
        }
        "pwp_gap_time" | "pwp-gap-time" | "pwp_gt" | "pwp-gt" => Ok(RecurrentMethod::PwpGapTime),
        "wlw_marginal" | "wlw-marginal" | "wlw" => Ok(RecurrentMethod::WlwMarginal),
        other => Err(PyValueError::new_err(format!(
            "invalid recurrent event method `{other}` (expected 'andersen_gill', 'pwp_total_time', 'pwp_gap_time', or 'wlw_marginal')"
        ))),
    }
}

fn recurrent_method_str(method: RecurrentMethod) -> &'static str {
    match method {
        RecurrentMethod::AndersenGill => "andersen_gill",
        RecurrentMethod::PwpTotalTime => "pwp_total_time",
        RecurrentMethod::PwpGapTime => "pwp_gap_time",
        RecurrentMethod::WlwMarginal => "wlw_marginal",
    }
}

/// Extract optional destination state vector (`None` / `-1` / `NaN` = right-censored).
fn extract_to_state_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Option<usize>>> {
    reject_bool_sequence(obj, "to_state")?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            if v == -1 {
                out.push(None);
            } else if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "`to_state` requires non-negative state indices or -1/None for censored, got {v}"
                )));
            } else {
                out.push(Some(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("`to_state` value {v} exceeds usize::MAX"))
                })?));
            }
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            if v == -1 {
                out.push(None);
            } else if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "`to_state` requires non-negative state indices or -1/None for censored, got {v}"
                )));
            } else {
                out.push(Some(v as usize));
            }
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            if v.is_nan() {
                out.push(None);
            } else if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
                return Err(PyValueError::new_err(format!(
                    "`to_state` float array requires non-negative integer values or NaN, got {v}"
                )));
            } else {
                out.push(Some(v as usize));
            }
        }
        return Ok(out);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("`to_state` must be a 1D sequence of non-negative ints or None/-1")
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if elem.is_none() {
            out.push(None);
        } else if is_py_or_np_bool(&elem) {
            return Err(PyTypeError::new_err(
                "`to_state` elements must be int or None, not bool",
            ));
        } else if let Ok(v) = elem.extract::<i64>() {
            if v == -1 {
                out.push(None);
            } else if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "`to_state` requires non-negative state indices or -1/None for censored, got {v}"
                )));
            } else {
                out.push(Some(usize::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("`to_state` value {v} exceeds usize::MAX"))
                })?));
            }
        } else if let Ok(f) = elem.extract::<f64>() {
            if f.is_nan() {
                out.push(None);
            } else {
                return Err(PyTypeError::new_err(format!(
                    "`to_state` elements must be non-negative int or None, got {f}"
                )));
            }
        } else {
            return Err(PyTypeError::new_err(
                "`to_state` elements must be non-negative int or None",
            ));
        }
    }
    Ok(out)
}

fn extract_transition_graph(
    n_states: usize,
    transitions: &Bound<'_, PyAny>,
    state_names: Option<Vec<String>>,
) -> PyResult<TransitionGraph> {
    let mut graph = if let Ok(preset) = transitions.extract::<String>() {
        match preset.to_ascii_lowercase().as_str() {
            "illness_death" | "illness-death" => {
                if n_states != 3 {
                    return Err(PyValueError::new_err(format!(
                        "preset 'illness_death' requires n_states=3, got {n_states}"
                    )));
                }
                TransitionGraph::illness_death(false)
            }
            "illness_death_reversible" | "illness-death-reversible" => {
                if n_states != 3 {
                    return Err(PyValueError::new_err(format!(
                        "preset 'illness_death_reversible' requires n_states=3, got {n_states}"
                    )));
                }
                TransitionGraph::illness_death(true)
            }
            "complete" => TransitionGraph::complete(n_states).map_err(so_err_to_py)?,
            "competing_risks" | "competing-risks" => {
                if n_states < 2 {
                    return Err(PyValueError::new_err(format!(
                        "preset 'competing_risks' requires n_states >= 2, got {n_states}"
                    )));
                }
                TransitionGraph::competing_risks(n_states - 1).map_err(so_err_to_py)?
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid transitions preset `{other}` (expected sequence of (from, to) pairs or 'illness_death', 'illness_death_reversible', 'complete', 'competing_risks')"
                )));
            }
        }
    } else {
        reject_bool_sequence(transitions, "transitions")?;
        let mut edges = Vec::new();
        if let Ok(arr2) = transitions.extract::<PyReadonlyArray2<'_, i64>>() {
            let shape = arr2.shape();
            if shape[1] != 2 {
                return Err(PyValueError::new_err(format!(
                    "`transitions` 2D array must have shape (m, 2), got ({}, {})",
                    shape[0], shape[1]
                )));
            }
            let view = arr2.as_array();
            for r in 0..shape[0] {
                let u = usize::try_from(view[(r, 0)]).map_err(|_| {
                    PyValueError::new_err("`transitions` requires non-negative state indices")
                })?;
                let v = usize::try_from(view[(r, 1)]).map_err(|_| {
                    PyValueError::new_err("`transitions` requires non-negative state indices")
                })?;
                edges.push((u, v));
            }
        } else {
            let iter = transitions.try_iter().map_err(|_| {
                PyTypeError::new_err(
                    "`transitions` must be a sequence of (from_state, to_state) pairs or preset string",
                )
            })?;
            for (idx, item) in iter.enumerate() {
                let elem = item?;
                let pair = extract_usize_vec_no_bool(&elem, &format!("transitions[{idx}]"))?;
                if pair.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "`transitions[{idx}]` must be a (from_state, to_state) pair, got length {}",
                        pair.len()
                    )));
                }
                edges.push((pair[0], pair[1]));
            }
        }
        TransitionGraph::new(n_states, &edges).map_err(so_err_to_py)?
    };
    if let Some(names) = state_names {
        graph = graph.with_state_names(names).map_err(so_err_to_py)?;
    }
    Ok(graph)
}

fn build_multistate_episodes(
    subject_id: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    from_state: &Bound<'_, PyAny>,
    to_state: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<MultiStateEpisode>> {
    let sids = extract_usize_vec_no_bool(subject_id, "subject_id")?;
    let starts = extract_f64_vec_no_bool(start, "start")?;
    let stops = extract_f64_vec_no_bool(stop, "stop")?;
    let froms = extract_usize_vec_no_bool(from_state, "from_state")?;
    let tos = extract_to_state_vec(to_state)?;
    let n = sids.len();
    if starts.len() != n || stops.len() != n || froms.len() != n || tos.len() != n {
        return Err(PyValueError::new_err(format!(
            "multistate episode arrays must have equal length (subject_id={}, start={}, stop={}, from_state={}, to_state={})",
            n,
            starts.len(),
            stops.len(),
            froms.len(),
            tos.len(),
        )));
    }
    let ws = match weights {
        Some(obj) if !obj.is_none() => {
            let v = extract_f64_vec_no_bool(obj, "weights")?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "`weights` length ({}) must match episode count ({n})",
                    v.len()
                )));
            }
            Some(v)
        }
        _ => None,
    };
    let mut eps = Vec::with_capacity(n);
    for i in 0..n {
        let mut ep = MultiStateEpisode::new(sids[i], starts[i], stops[i], froms[i], tos[i]);
        if let Some(ref wv) = ws {
            ep = ep.with_weight(wv[i]);
        }
        eps.push(ep);
    }
    Ok(eps)
}

fn vec_mat_to_pyarray3_shaped<'py>(
    py: Python<'py>,
    mats: &[Mat<f64>],
    nrows: usize,
    ncols: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    if mats.is_empty() {
        return PyArray1::from_vec(py, Vec::<f64>::new()).reshape([0, nrows, ncols]);
    }
    vec_mat_to_pyarray3(py, mats)
}

fn vec_vec_f64_to_pyarray2_shaped<'py>(
    py: Python<'py>,
    rows: &[Vec<f64>],
    ncols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if rows.is_empty() {
        return PyArray1::from_vec(py, Vec::<f64>::new()).reshape([0, ncols]);
    }
    vec_vec_f64_to_pyarray2(py, rows)
}

fn state_occupation_to_dict<'py>(
    py: Python<'py>,
    res: StateOccupationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("time", res.time)?;
    d.set_item("probs", vec_f64_to_pyarray1(py, res.probs))?;
    d.set_item("cov", mat_to_pyarray2(py, res.cov.as_ref())?)?;
    d.set_item("std_errors", vec_f64_to_pyarray1(py, res.std_errors))?;
    Ok(d)
}

fn multistate_rmst_to_dict<'py>(
    py: Python<'py>,
    res: MultiStateRmstResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("start_time", res.start_time)?;
    d.set_item("tau", res.tau)?;
    d.set_item("rmst", mat_to_pyarray2(py, res.rmst.as_ref())?)?;
    d.set_item("variance", mat_to_pyarray2(py, res.variance.as_ref())?)?;
    d.set_item("std_errors", mat_to_pyarray2(py, res.std_errors.as_ref())?)?;
    d.set_item("ci_lower", mat_to_pyarray2(py, res.ci_lower.as_ref())?)?;
    d.set_item("ci_upper", mat_to_pyarray2(py, res.ci_upper.as_ref())?)?;
    d.set_item("alpha", res.alpha)?;
    Ok(d)
}

const MULTISTATE_AJ_MAPPING_KEYS: &[&str] = &[
    "n_states",
    "start_time",
    "timeline",
    "transition_probs",
    "cov_matrices",
    "std_errors",
    "cum_hazards",
    "d_hazards",
    "n_at_risk",
    "n_transitions",
];

/// Frozen non-parametric matrix-product Aalen–Johansen multi-state handle returned by `fit_multistate_aj`.
#[pyclass(
    frozen,
    mapping,
    name = "MultiStateAjResult",
    module = "statoxide.survival"
)]
struct PyMultiStateAjResult {
    fit: MultiStateAjFit,
}

impl PyReadonlyMapping for PyMultiStateAjResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MULTISTATE_AJ_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.fit.n_states;
        let s2 = s * s;
        let d = PyDict::new(py);
        d.set_item("n_states", s)?;
        d.set_item("start_time", self.fit.start_time)?;
        d.set_item("timeline", PyArray1::from_slice(py, &self.fit.timeline))?;
        d.set_item(
            "transition_probs",
            vec_mat_to_pyarray3_shaped(py, &self.fit.transition_probs, s, s)?,
        )?;
        d.set_item(
            "cov_matrices",
            vec_mat_to_pyarray3_shaped(py, &self.fit.cov_matrices, s2, s2)?,
        )?;
        d.set_item(
            "std_errors",
            vec_mat_to_pyarray3_shaped(py, &self.fit.std_errors, s, s)?,
        )?;
        d.set_item(
            "cum_hazards",
            vec_mat_to_pyarray3_shaped(py, &self.fit.cum_hazards, s, s)?,
        )?;
        d.set_item(
            "d_hazards",
            vec_mat_to_pyarray3_shaped(py, &self.fit.d_hazards, s, s)?,
        )?;
        d.set_item(
            "n_at_risk",
            vec_vec_f64_to_pyarray2_shaped(py, &self.fit.n_at_risk, s)?,
        )?;
        d.set_item(
            "n_transitions",
            vec_mat_to_pyarray3_shaped(py, &self.fit.n_transitions, s, s)?,
        )?;
        Ok(d)
    }
}

#[pymethods]
impl PyMultiStateAjResult {
    #[getter]
    fn n_states(&self) -> usize {
        self.fit.n_states
    }
    #[getter]
    fn start_time(&self) -> f64 {
        self.fit.start_time
    }
    #[getter]
    fn timeline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.timeline)
    }
    #[getter]
    fn transition_probs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let s = self.fit.n_states;
        vec_mat_to_pyarray3_shaped(py, &self.fit.transition_probs, s, s)
    }
    #[getter]
    fn cov_matrices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let s2 = self.fit.n_states * self.fit.n_states;
        vec_mat_to_pyarray3_shaped(py, &self.fit.cov_matrices, s2, s2)
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let s = self.fit.n_states;
        vec_mat_to_pyarray3_shaped(py, &self.fit.std_errors, s, s)
    }
    #[getter]
    fn cum_hazards<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let s = self.fit.n_states;
        vec_mat_to_pyarray3_shaped(py, &self.fit.cum_hazards, s, s)
    }
    #[getter]
    fn d_hazards<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let s = self.fit.n_states;
        vec_mat_to_pyarray3_shaped(py, &self.fit.d_hazards, s, s)
    }
    #[getter]
    fn n_at_risk<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2_shaped(py, &self.fit.n_at_risk, self.fit.n_states)
    }
    #[getter]
    fn n_transitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let s = self.fit.n_states;
        vec_mat_to_pyarray3_shaped(py, &self.fit.n_transitions, s, s)
    }

    /// Evaluate the right-continuous transition probability matrix $\hat{P}(s, t)$.
    #[pyo3(signature = (t))]
    fn transition_prob_at<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.fit.transition_prob_at(t);
        mat_to_pyarray2(py, m.as_ref())
    }

    /// Evaluate the pointwise Greenwood standard error matrix at time `t`.
    #[pyo3(signature = (t))]
    fn std_error_at<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.fit.std_error_at(t);
        mat_to_pyarray2(py, m.as_ref())
    }

    /// Evaluate the full $S^2 \times S^2$ Greenwood covariance matrix $V(t)$ at time `t`.
    #[pyo3(signature = (t))]
    fn cov_at<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.fit.cov_at(t);
        mat_to_pyarray2(py, m.as_ref())
    }

    /// Compute state occupation probabilities $\hat{\pi}(t)$ and exact Greenwood covariance.
    #[pyo3(signature = (initial_probs, t))]
    fn state_occupation<'py>(
        &self,
        py: Python<'py>,
        initial_probs: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let init_arr = extract_array1_f64_no_bool(initial_probs, "initial_probs")?;
        let init_s = init_arr.as_slice()?;
        let fit = &self.fit;
        let res = py
            .detach(|| fit.state_occupation(init_s, t))
            .map_err(so_err_to_py)?;
        state_occupation_to_dict(py, res)
    }

    /// Compute Restricted Mean Time in State $\operatorname{RMST}_{ih}(s, \tau)$ with exact Greenwood SEs.
    #[pyo3(signature = (tau, alpha = 0.05))]
    fn rmst<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] tau: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fit = &self.fit;
        let res = py.detach(|| fit.rmst(tau, alpha)).map_err(so_err_to_py)?;
        multistate_rmst_to_dict(py, res)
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
            "MultiStateAjResult(n_states={}, start_time={:.4}, n_times={})",
            self.fit.n_states,
            self.fit.start_time,
            self.fit.timeline.len(),
        )
    }
}

/// Fit a general-graph non-parametric matrix-product Aalen–Johansen multi-state model.
#[pyfunction]
#[pyo3(signature = (
    subject_id,
    start,
    stop,
    from_state,
    to_state,
    n_states,
    transitions,
    start_time = 0.0,
    weights = None,
    state_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches MultiStateEpisode columns, TransitionGraph specification, and landmark time"
)]
fn fit_multistate_aj(
    py: Python<'_>,
    subject_id: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    from_state: &Bound<'_, PyAny>,
    to_state: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_states: usize,
    transitions: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] start_time: f64,
    weights: Option<&Bound<'_, PyAny>>,
    state_names: Option<Vec<String>>,
) -> PyResult<PyMultiStateAjResult> {
    let eps = build_multistate_episodes(subject_id, start, stop, from_state, to_state, weights)?;
    let graph = extract_transition_graph(n_states, transitions, state_names)?;
    let fit = py
        .detach(|| MultiStateModel::fit_aalen_johansen(&eps, &graph, start_time))
        .map_err(so_err_to_py)?;
    Ok(PyMultiStateAjResult { fit })
}

fn transition_cox_entry_to_dict<'py>(
    py: Python<'py>,
    entry: &TransitionCoxEntry,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("from_state", entry.from_state)?;
    d.set_item("to_state", entry.to_state)?;
    d.set_item("transition_id", entry.transition_id)?;
    d.set_item("n_events", entry.n_events)?;
    d.set_item("n_at_risk_episodes", entry.n_at_risk_episodes)?;
    match &entry.fit {
        Some(f) => d.set_item("fit", cox_tv_fit_to_dict(py, f.clone())?)?,
        None => d.set_item("fit", py.None())?,
    }
    Ok(d)
}

const MULTISTATE_COX_MAPPING_KEYS: &[&str] = &[
    "n_states",
    "mode",
    "n_covariates",
    "state_names",
    "allowed_transitions",
    "shared_fit",
    "transitions",
];

/// Frozen Markov Cox multi-state regression handle returned by `fit_multistate_cox`.
#[pyclass(
    frozen,
    mapping,
    name = "MultiStateCoxResult",
    module = "statoxide.survival"
)]
struct PyMultiStateCoxResult {
    fit: MultiStateCoxFit,
}

impl PyReadonlyMapping for PyMultiStateCoxResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MULTISTATE_COX_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("n_states", self.fit.graph.n_states)?;
        d.set_item("mode", transition_covariate_mode_str(self.fit.mode))?;
        d.set_item("n_covariates", self.fit.n_covariates)?;
        d.set_item("state_names", self.fit.graph.state_names.clone())?;
        d.set_item("allowed_transitions", self.fit.graph.transitions())?;
        match &self.fit.shared_fit {
            Some(sf) => d.set_item("shared_fit", cox_tv_fit_to_dict(py, sf.clone())?)?,
            None => d.set_item("shared_fit", py.None())?,
        }
        let trans_list = PyList::empty(py);
        for entry in &self.fit.transitions {
            trans_list.append(transition_cox_entry_to_dict(py, entry)?)?;
        }
        d.set_item("transitions", trans_list)?;
        Ok(d)
    }
}

#[pymethods]
impl PyMultiStateCoxResult {
    #[getter]
    fn n_states(&self) -> usize {
        self.fit.graph.n_states
    }
    #[getter]
    fn mode(&self) -> &'static str {
        transition_covariate_mode_str(self.fit.mode)
    }
    #[getter]
    fn n_covariates(&self) -> usize {
        self.fit.n_covariates
    }
    #[getter]
    fn state_names(&self) -> Option<Vec<String>> {
        self.fit.graph.state_names.clone()
    }
    #[getter]
    fn allowed_transitions(&self) -> Vec<(usize, usize)> {
        self.fit.graph.transitions()
    }
    #[getter]
    fn shared_fit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.fit.shared_fit {
            Some(sf) => Ok(cox_tv_fit_to_dict(py, sf.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn transitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let trans_list = PyList::empty(py);
        for entry in &self.fit.transitions {
            trans_list.append(transition_cox_entry_to_dict(py, entry)?)?;
        }
        Ok(trans_list)
    }

    /// Predict the subject-specific Markov transition probability matrix $\hat{P}(s, t \mid x_{\mathrm{new}})$.
    #[pyo3(signature = (x_new, s, t))]
    fn predict_transition_probs<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] s: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_array1_f64_no_bool(x_new, "x_new")?;
        let xs = xh.as_slice()?;
        let fit = &self.fit;
        let mat = py
            .detach(|| fit.predict_transition_probs(xs, s, t))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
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
            "MultiStateCoxResult(n_states={}, mode='{}', n_transitions={}, n_covariates={})",
            self.fit.graph.n_states,
            transition_covariate_mode_str(self.fit.mode),
            self.fit.transitions.len(),
            self.fit.n_covariates,
        )
    }
}

/// Fit a Markov Cox multi-state regression model (`transition_specific` or `shared` covariates).
#[pyfunction]
#[pyo3(signature = (
    subject_id,
    start,
    stop,
    from_state,
    to_state,
    x,
    n_states,
    transitions,
    mode = "transition_specific",
    ties = "efron",
    weights = None,
    alpha = 0.05,
    l1_ratio = 0.0,
    penalizer = 0.0,
    max_iter = 100,
    tol = 1e-9,
    feature_names = None,
    state_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches MultiStateCoxConfig and CoxConfig hyperparameters"
)]
fn fit_multistate_cox(
    py: Python<'_>,
    subject_id: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    from_state: &Bound<'_, PyAny>,
    to_state: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_states: usize,
    transitions: &Bound<'_, PyAny>,
    mode: &str,
    ties: &str,
    weights: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] l1_ratio: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] penalizer: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    feature_names: Option<Vec<String>>,
    state_names: Option<Vec<String>>,
) -> PyResult<PyMultiStateCoxResult> {
    let eps = build_multistate_episodes(subject_id, start, stop, from_state, to_state, weights)?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xref = xh.as_mat_ref()?;
    let graph = extract_transition_graph(n_states, transitions, state_names)?;
    let cox_cfg = CoxConfig {
        tie_method: parse_tie_method(ties)?,
        penalizer,
        l1_ratio,
        robust: true,
        max_iter,
        tol,
        alpha,
        col_names: feature_names,
        ..CoxConfig::default()
    };
    let cfg = MultiStateCoxConfig::default()
        .with_mode(parse_transition_covariate_mode(mode)?)
        .with_cox(cox_cfg);
    let fit = py
        .detach(|| MultiStateModel::fit_cox(&eps, xref, &graph, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMultiStateCoxResult { fit })
}

const RECURRENT_EVENT_MAPPING_KEYS: &[&str] = &[
    "method",
    "coef",
    "hazard_ratios",
    "se",
    "naive_se",
    "vcov",
    "naive_vcov",
    "z_stats",
    "p_values",
    "conf_int",
    "log_likelihood",
    "null_log_likelihood",
    "wald_test",
    "baseline_hazards",
    "feature_names",
    "n_subjects",
    "n_intervals",
    "n_events",
    "n_strata",
    "converged",
    "iterations",
    "alpha",
];

/// Frozen recurrent-event Cox regression handle returned by `fit_recurrent_events`.
#[pyclass(
    frozen,
    mapping,
    name = "RecurrentEventResult",
    module = "statoxide.survival"
)]
struct PyRecurrentEventResult {
    fit: RecurrentEventFit,
}

impl PyReadonlyMapping for PyRecurrentEventResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RECURRENT_EVENT_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let naive_se = diag_se_from_mat(&self.fit.naive_vcov);
        let d = PyDict::new(py);
        d.set_item("method", recurrent_method_str(self.fit.method))?;
        d.set_item("coef", PyArray1::from_slice(py, &self.fit.coefficients))?;
        d.set_item(
            "hazard_ratios",
            PyArray1::from_slice(py, &self.fit.hazard_ratios),
        )?;
        d.set_item("se", PyArray1::from_slice(py, &self.fit.std_errors))?;
        d.set_item("naive_se", vec_f64_to_pyarray1(py, naive_se))?;
        d.set_item("vcov", mat_to_pyarray2(py, self.fit.vcov.as_ref())?)?;
        d.set_item(
            "naive_vcov",
            mat_to_pyarray2(py, self.fit.naive_vcov.as_ref())?,
        )?;
        d.set_item("z_stats", PyArray1::from_slice(py, &self.fit.z_values))?;
        d.set_item("p_values", PyArray1::from_slice(py, &self.fit.p_values))?;
        d.set_item("conf_int", conf_ints_to_pylist(py, &self.fit.conf_int)?)?;
        d.set_item("log_likelihood", self.fit.log_partial_likelihood)?;
        d.set_item("null_log_likelihood", self.fit.null_log_partial_likelihood)?;
        d.set_item(
            "wald_test",
            hypothesis_test_to_dict(py, self.fit.wald_test.clone())?,
        )?;
        d.set_item(
            "baseline_hazards",
            baselines_to_pylist(py, &self.fit.baseline_hazards)?,
        )?;
        d.set_item("feature_names", self.fit.col_names.clone())?;
        d.set_item("n_subjects", self.fit.n_subjects)?;
        d.set_item("n_intervals", self.fit.n_intervals)?;
        d.set_item("n_events", self.fit.n_events)?;
        d.set_item("n_strata", self.fit.n_strata)?;
        d.set_item("converged", self.fit.converged)?;
        d.set_item("iterations", self.fit.iterations)?;
        d.set_item("alpha", self.fit.alpha)?;
        Ok(d)
    }
}

#[pymethods]
impl PyRecurrentEventResult {
    #[getter]
    fn method(&self) -> &'static str {
        recurrent_method_str(self.fit.method)
    }
    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn hazard_ratios<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.hazard_ratios)
    }
    #[getter]
    fn se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
    }
    #[getter]
    fn naive_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, diag_se_from_mat(&self.fit.naive_vcov))
    }
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov.as_ref())
    }
    #[getter]
    fn naive_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.naive_vcov.as_ref())
    }
    #[getter]
    fn z_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.fit.log_partial_likelihood
    }
    #[getter]
    fn null_log_likelihood(&self) -> f64 {
        self.fit.null_log_partial_likelihood
    }
    #[getter]
    fn wald_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hypothesis_test_to_dict(py, self.fit.wald_test.clone())
    }
    #[getter]
    fn baseline_hazards<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        baselines_to_pylist(py, &self.fit.baseline_hazards)
    }
    #[getter]
    fn feature_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn n_subjects(&self) -> usize {
        self.fit.n_subjects
    }
    #[getter]
    fn n_intervals(&self) -> usize {
        self.fit.n_intervals
    }
    #[getter]
    fn n_events(&self) -> usize {
        self.fit.n_events
    }
    #[getter]
    fn n_strata(&self) -> usize {
        self.fit.n_strata
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.fit.alpha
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
            "RecurrentEventResult(method='{}', n_subjects={}, n_events={}, n_strata={}, converged={})",
            recurrent_method_str(self.fit.method),
            self.fit.n_subjects,
            self.fit.n_events,
            self.fit.n_strata,
            self.fit.converged,
        )
    }
}

/// Fit a recurrent-event Cox regression model (`andersen_gill`, `pwp_total_time`,
/// `pwp_gap_time`, or `wlw_marginal`) with subject-clustered Lin–Wei sandwich variance.
#[pyfunction]
#[pyo3(signature = (
    subject_id,
    start,
    stop,
    event,
    x,
    method = "andersen_gill",
    max_order = None,
    stratum_specific_coefs = false,
    ties = "efron",
    weights = None,
    weight_type = None,
    alpha = 0.05,
    l1_ratio = 0.0,
    penalizer = 0.0,
    max_iter = 100,
    tol = 1e-9,
    feature_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full RecurrentConfig and CoxConfig hyperparameters"
)]
fn fit_recurrent_events(
    py: Python<'_>,
    subject_id: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    method: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_order: Option<usize>,
    #[pyo3(from_py_with = extract_strict_bool_py)] stratum_specific_coefs: bool,
    ties: &str,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] l1_ratio: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] penalizer: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    feature_names: Option<Vec<String>>,
) -> PyResult<PyRecurrentEventResult> {
    let sids = extract_usize_vec_no_bool(subject_id, "subject_id")?;
    let sh = extract_array1_f64_no_bool(start, "start")?;
    let eh = extract_array1_f64_no_bool(stop, "stop")?;
    let ss = sh.as_slice()?;
    let es = eh.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xref = xh.as_mat_ref()?;
    let typed_weights = extract_opt_typed_weights(weights, weight_type, None)?;
    let cox_cfg = CoxConfig {
        tie_method: parse_tie_method(ties)?,
        weights: typed_weights,
        penalizer,
        l1_ratio,
        robust: true,
        max_iter,
        tol,
        alpha,
        col_names: feature_names,
        ..CoxConfig::default()
    };
    let cfg = RecurrentConfig::new(parse_recurrent_method(method)?)
        .with_cox(cox_cfg)
        .with_max_order(max_order)
        .with_stratum_specific_coefs(stratum_specific_coefs);
    let fit = py
        .detach(|| RecurrentEventModel::fit(xref, &sids, ss, es, &ev, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRecurrentEventResult { fit })
}

const MCF_MAPPING_KEYS: &[&str] = &[
    "timeline",
    "mcf",
    "variance",
    "std_error",
    "ci_lower",
    "ci_upper",
    "n_at_risk",
    "n_events",
    "n_terminal_events",
    "terminal_survival",
    "alpha",
    "n_subjects",
];

/// Frozen Mean Cumulative Function (MCF) handle returned by `mcf_nelson_aalen` and `mcf_ghosh_lin`.
#[pyclass(frozen, mapping, name = "McfResult", module = "statoxide.survival")]
struct PyMcfResult {
    inner: McfResult,
}

impl PyReadonlyMapping for PyMcfResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MCF_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("timeline", PyArray1::from_slice(py, &self.inner.timeline))?;
        d.set_item("mcf", PyArray1::from_slice(py, &self.inner.mcf))?;
        d.set_item("variance", PyArray1::from_slice(py, &self.inner.variance))?;
        d.set_item("std_error", PyArray1::from_slice(py, &self.inner.std_error))?;
        d.set_item("ci_lower", PyArray1::from_slice(py, &self.inner.ci_lower))?;
        d.set_item("ci_upper", PyArray1::from_slice(py, &self.inner.ci_upper))?;
        d.set_item("n_at_risk", PyArray1::from_slice(py, &self.inner.n_at_risk))?;
        d.set_item("n_events", PyArray1::from_slice(py, &self.inner.n_events))?;
        match &self.inner.n_terminal_events {
            Some(v) => d.set_item("n_terminal_events", PyArray1::from_slice(py, v))?,
            None => d.set_item("n_terminal_events", py.None())?,
        }
        match &self.inner.terminal_survival {
            Some(v) => d.set_item("terminal_survival", PyArray1::from_slice(py, v))?,
            None => d.set_item("terminal_survival", py.None())?,
        }
        d.set_item("alpha", self.inner.alpha)?;
        d.set_item("n_subjects", self.inner.n_subjects)?;
        Ok(d)
    }
}

#[pymethods]
impl PyMcfResult {
    #[getter]
    fn timeline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.timeline)
    }
    #[getter]
    fn mcf<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.mcf)
    }
    #[getter]
    fn variance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.variance)
    }
    #[getter]
    fn std_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_error)
    }
    #[getter]
    fn ci_lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.ci_lower)
    }
    #[getter]
    fn ci_upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.ci_upper)
    }
    #[getter]
    fn n_at_risk<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.n_at_risk)
    }
    #[getter]
    fn n_events<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.n_events)
    }
    #[getter]
    fn n_terminal_events<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.inner.n_terminal_events {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn terminal_survival<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.inner.terminal_survival {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    fn n_subjects(&self) -> usize {
        self.inner.n_subjects
    }

    /// Evaluate the right-continuous step-function MCF $\hat{M}(t)$ at time `t`.
    #[pyo3(signature = (t))]
    fn mcf_at(&self, #[pyo3(from_py_with = extract_f64_no_bool_py)] t: f64) -> f64 {
        self.inner.mcf_at(t)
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
            "McfResult(n_subjects={}, n_times={}, terminal_aware={})",
            self.inner.n_subjects,
            self.inner.timeline.len(),
            self.inner.n_terminal_events.is_some(),
        )
    }
}

/// Estimate the Nelson–Aalen Mean Cumulative Function (MCF) with Lawless & Nadeau (1995) variance.
#[pyfunction]
#[pyo3(signature = (subject_id, start, stop, event, alpha = 0.05))]
fn mcf_nelson_aalen(
    py: Python<'_>,
    subject_id: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    stop: &Bound<'_, PyAny>,
    event: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyMcfResult> {
    let sids = extract_usize_vec_no_bool(subject_id, "subject_id")?;
    let sh = extract_array1_f64_no_bool(start, "start")?;
    let eh = extract_array1_f64_no_bool(stop, "stop")?;
    let ss = sh.as_slice()?;
    let es = eh.as_slice()?;
    let ev = extract_bool_vec(event)?;
    let inner = py
        .detach(|| core_mcf_nelson_aalen(&sids, ss, es, &ev, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyMcfResult { inner })
}

/// Estimate the Ghosh & Lin (2000) Mean Cumulative Function (MCF) with competing terminal event.
#[pyfunction]
#[pyo3(signature = (followup, terminal_event, recurrent_times, alpha = 0.05))]
fn mcf_ghosh_lin(
    py: Python<'_>,
    followup: &Bound<'_, PyAny>,
    terminal_event: &Bound<'_, PyAny>,
    recurrent_times: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyMcfResult> {
    let fh = extract_array1_f64_no_bool(followup, "followup")?;
    let fs = fh.as_slice()?;
    let term_ev = extract_bool_vec(terminal_event)?;
    let iter = recurrent_times.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`recurrent_times` must be a sequence of 1D float sequences (one per subject)",
        )
    })?;
    let mut rec_vecs = Vec::new();
    for (idx, item) in iter.enumerate() {
        let elem = item?;
        rec_vecs.push(extract_f64_vec_no_bool(
            &elem,
            &format!("recurrent_times[{idx}]"),
        )?);
    }
    let inner = py
        .detach(|| core_mcf_ghosh_lin(fs, &term_ev, &rec_vecs, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyMcfResult { inner })
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `survival` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "survival")?;
    // Rich frozen model result handles
    sub.add_class::<PyCoxPhResult>()?;
    sub.add_class::<PyAftResult>()?;
    sub.add_class::<PyRsfResult>()?;
    sub.add_class::<PyCoxnetResult>()?;
    sub.add_class::<PyCvCoxnetResult>()?;
    sub.add_class::<PyMixtureCureResult>()?;
    sub.add_class::<PySharedFrailtyResult>()?;
    sub.add_class::<PyAalenResult>()?;
    sub.add_class::<PyTurnbullResult>()?;
    sub.add_class::<PySurvivalCalibrationResult>()?;
    // Track 4 Slice 4D-1: Multi-state, recurrent events & MCF
    sub.add_class::<PyMultiStateAjResult>()?;
    sub.add_class::<PyMultiStateCoxResult>()?;
    sub.add_class::<PyRecurrentEventResult>()?;
    sub.add_class::<PyMcfResult>()?;
    // Track 5C: Frozen rich handles for legacy survival endpoints
    sub.add_class::<PySurvivalCurveResult>()?;
    sub.add_class::<PyLogRankTestResult>()?;
    sub.add_class::<PyCoxTimeVaryingResult>()?;
    sub.add_class::<PyCoxZphResult>()?;
    sub.add_class::<PyRoystonParmarResult>()?;
    sub.add_class::<PyFineGrayResult>()?;
    sub.add_class::<PyConcordanceResult>()?;
    // Non-parametric estimators & K-sample tests
    sub.add_function(wrap_pyfunction!(kaplan_meier, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kaplan_meier_life_table, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nelson_aalen, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fleming_harrington, &sub)?)?;
    sub.add_function(wrap_pyfunction!(logrank_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(logrank_trend_test, &sub)?)?;
    // Cox PH, formula, time-varying, and ZPH test
    sub.add_function(wrap_pyfunction!(fit_cox_ph, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_cox_ph_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_cox_time_varying, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cox_zph_test, &sub)?)?;
    // Parametric AFT & Royston–Parmar splines
    sub.add_function(wrap_pyfunction!(fit_aft, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_aft_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_royston_parmar, &sub)?)?;
    // Competing risks
    sub.add_function(wrap_pyfunction!(aalen_johansen, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fine_gray, &sub)?)?;
    // Evaluation metrics
    sub.add_function(wrap_pyfunction!(concordance_index, &sub)?)?;
    sub.add_function(wrap_pyfunction!(concordance_index_details, &sub)?)?;
    sub.add_function(wrap_pyfunction!(uno_c_index, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ipcw_brier_score, &sub)?)?;
    sub.add_function(wrap_pyfunction!(integrated_brier_score, &sub)?)?;
    sub.add_function(wrap_pyfunction!(time_dependent_auc, &sub)?)?;
    // Wave C4 (Slice 3C): RSF, Coxnet, Mixture Cure, Shared Frailty, Aalen, Turnbull, Calibration
    sub.add_function(wrap_pyfunction!(fit_rsf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_coxnet, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cv_coxnet, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mixture_cure, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_shared_frailty_cox, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_aalen_additive, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_turnbull, &sub)?)?;
    sub.add_function(wrap_pyfunction!(survival_calibration, &sub)?)?;
    // Track 4 Slice 4D-1: Multi-state, recurrent events & MCF
    sub.add_function(wrap_pyfunction!(fit_multistate_aj, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_multistate_cox, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_recurrent_events, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mcf_nelson_aalen, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mcf_ghosh_lin, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.survival", &sub)?;
    Ok(())
}
