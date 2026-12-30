//! Python bindings (`statoxide.tsa`) for `so-tsa`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`) for time-series
//! autocorrelation/unit-root/cointegration tests, classical/STL/MSTL decomposition,
//! macroeconomic filters (HP/BK/CF/Hamilton) & spectral density, state-space
//! Kalman filter/smoother/UCM/DFM, ARIMA/SARIMAX/Auto-ARIMA/ETS/Theta forecasting,
//! VAR/SVAR/Johansen/VECM/Local Projections, Markov regime-switching, GARCH/DCC
//! volatility & realized measures, and stationary bootstrap / Hansen SPA / MCS tests.

use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyIterator, PyList, PyString, PyType};
use so_core::{
    Alternative, CoefficientRow, ConfInt, ConfigBuilder, HacKernel, SoError, SoRng, SummaryTable,
};
use so_dist::{ContinuousDist, StudentT};
use so_infer::{BootstrapCiMethod, ResamplingPlan, Rows, Sample};
use so_linalg::Mat;
use so_stats::bootstrap_mean_with_plan;
use so_tsa::{
    AcfResult, AdfResult, AdfTrend, Adida, ArEstimate, ArchLmResult, ArdlBoundsTest, ArdlCase,
    ArdlConfig, ArdlFit, ArdlModel, ArimaConfig, ArimaFit, ArimaModel, ArimaOrder, AutoArima,
    AutoArimaConfig, AutoArimaCriterion, AutoCes, AutoCesConfig, AutoCesFit, BatchModelSpec,
    BdsResult, BnsJumpTestResult, BocpdModel, BocpdResult, BoundsCriticalValues, CesSeasonality,
    ChangepointResult, ClarkWestResult, CointRegConfig, CointRegFit, CointTrend, CpdCost,
    CpdPenalty, CriticalValues, CrostonClassic, CrostonSba, CscvConfig, CscvMetric, CscvResult,
    DccConfig, DccGarch, DccGarchFit, DecomposeKind, DecomposeResult, DfGlsResult, DfGlsTrend,
    DfmConfig, DfmFit, DfmMqConfig, DfmMqFit, DieboldMarianoResult, DmLoss, DynamicFactorModel,
    DynamicFactorMq, EngleGrangerResult, ErmVariant, EsAcerbiSzekelyResult, EsMcNeilFreyResult,
    EtsConfig, EtsError, EtsFit, EtsModel, EtsSeasonal, EtsSpec, EtsTrend, ForecastPanelResult,
    ForecastResult, ForecastRunner, ForecastRunnerConfig, GarchConfig, GarchFit, GarchForecast,
    GarchModel, GrangerResult, HamiltonFilterResult, HannanRissanenFit, HawkesConfig,
    HawkesDecaySpec, HawkesFit, HawkesGoodnessOfFit, HawkesProcess, HawkesSimulation,
    HierarchyMatrix, HmmConfig, HmmEmission, HmmEmissionParams, HmmFit, HmmInitMethod, HmmModel,
    Imapa, InnovationDist, IntermittentFit, IrfBootstrapConfig, IrfResult, JohansenDetOrder,
    JohansenResult, KalmanFilterResult, KalmanSmootherResult, KpssCriticalValues, KpssResult,
    KpssTrend, LagSelection, LocalProjections, LocalProjectionsResult, MarkovSwitchingConfig,
    MarkovSwitchingFit, MarkovSwitchingModel, McsConfig, McsResult, McsStat, MeanSpec, MidasConfig,
    MidasFit, MidasModel, MidasWeight, MinTraceMethod, MstlConfig, MstlResult, PanelSeries,
    PermbuResult, PhillipsOuliarisResult, PhillipsPerronResult, PoTestType, PolitisWhiteResult,
    ReconcileMethod, ReconcileResult, SeasonalOrder, SpaConfig, SpaResult, SpectralDensity,
    StateInit, StateSpaceForecast, StateSpaceSpec, StlConfig, SvarFit, SvarIdent, SvarModel, Tbats,
    TbatsConfig, TbatsFit, ThetaFit, ThetaModel, TimeMatrix, TimeVector, TopDownProportions,
    TrendCycleResult, Tsb, UcConfig, UcFit, UcLevel, UnobservedComponentsModel,
    VarChristoffersenResult, VarFit, VarForecast, VarKupiecResult, VarModel, VarOrderSelection,
    VarTrend, VarianceRatioResult, VecmFit, VecmModel, VolForecastMethod, VolSpec, ZaBreak,
    ZivotAndrewsResult,
};

use crate::infer::{PyEstimateVec, PySample};
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_design_2d, extract_usize_vec, mat_to_pyarray2,
    vec_f64_to_pyarray1, vec_mat_to_pyarray3, vec_usize_to_pyarray1, vec_vec_f64_to_pyarray2,
};
use crate::result_common::{
    PyHypothesisTestResult, PyReadonlyMapping, PySummaryTable, build_normal_summary_table,
    compute_confint_matrix, define_frozen_mapping_handle, dict_to_pandas, dict_to_polars,
    extract_array1_f64_no_bool, extract_design_2d_no_bool, extract_f64_no_bool_py,
    extract_f64_vec_no_bool, extract_opt_f64_no_bool_py, extract_opt_strict_bool_py,
    extract_opt_usize_no_bool, extract_opt_usize_no_bool_py, extract_strict_bool_py,
    extract_u64_no_bool_py, extract_usize_no_bool_py, extract_usize_tuple3_no_bool_py,
    extract_usize_tuple4_no_bool_py, extract_usize_vec_no_bool, is_py_or_np_bool, mapping_contains,
    mapping_get, mapping_getitem, mapping_items, mapping_iter, mapping_keys, mapping_len,
    mapping_values, reject_bool_sequence,
};
use crate::{conf_ints_to_pylist, hypothesis_test_to_dict, parse_hac_kernel, so_err_to_py};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

fn parse_adf_trend(name: &str) -> PyResult<AdfTrend> {
    match name.to_ascii_lowercase().as_str() {
        "n" | "nc" | "none" | "no_const" | "no-const" => Ok(AdfTrend::NoConst),
        "c" | "const" | "constant" => Ok(AdfTrend::Const),
        "ct" | "const_trend" | "const-trend" | "trend" => Ok(AdfTrend::ConstTrend),
        other => Err(PyValueError::new_err(format!(
            "invalid ADF/PP/EG trend `{other}` (expected 'n', 'c', or 'ct')"
        ))),
    }
}

fn parse_lag_selection(
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
) -> PyResult<LagSelection> {
    if let Some(k) = lags {
        return Ok(LagSelection::Fixed(k));
    }
    match lag_rule.to_ascii_lowercase().as_str() {
        "aic" => Ok(LagSelection::Aic { max_lags }),
        "bic" | "sic" => Ok(LagSelection::Bic { max_lags }),
        "tstat" | "t-stat" | "t_stat" => Ok(LagSelection::TStat { max_lags }),
        "fixed" => Ok(LagSelection::Fixed(max_lags.unwrap_or(0))),
        other => Err(PyValueError::new_err(format!(
            "invalid lag_rule `{other}` (expected 'aic', 'bic', 'tstat', or 'fixed')"
        ))),
    }
}

fn parse_kpss_trend(name: &str) -> PyResult<KpssTrend> {
    match name.to_ascii_lowercase().as_str() {
        "c" | "level" | "const" | "constant" => Ok(KpssTrend::Level),
        "ct" | "trend" | "const_trend" => Ok(KpssTrend::Trend),
        other => Err(PyValueError::new_err(format!(
            "invalid KPSS trend `{other}` (expected 'c'/'level' or 'ct'/'trend')"
        ))),
    }
}

fn parse_dfgls_trend(name: &str) -> PyResult<DfGlsTrend> {
    match name.to_ascii_lowercase().as_str() {
        "c" | "const" | "constant" => Ok(DfGlsTrend::Const),
        "ct" | "const_trend" | "trend" => Ok(DfGlsTrend::ConstTrend),
        other => Err(PyValueError::new_err(format!(
            "invalid DF-GLS trend `{other}` (expected 'c' or 'ct')"
        ))),
    }
}

fn parse_za_break(name: &str) -> PyResult<ZaBreak> {
    match name.to_ascii_lowercase().as_str() {
        "c" | "const" | "intercept" => Ok(ZaBreak::Const),
        "t" | "trend" => Ok(ZaBreak::Trend),
        "ct" | "both" => Ok(ZaBreak::Both),
        other => Err(PyValueError::new_err(format!(
            "invalid Zivot-Andrews break_kind `{other}` (expected 'c', 't', or 'both')"
        ))),
    }
}

fn parse_decompose_kind(name: &str) -> PyResult<DecomposeKind> {
    match name.to_ascii_lowercase().as_str() {
        "additive" | "add" => Ok(DecomposeKind::Additive),
        "multiplicative" | "mul" | "mult" => Ok(DecomposeKind::Multiplicative),
        other => Err(PyValueError::new_err(format!(
            "invalid decompose kind `{other}` (expected 'additive' or 'multiplicative')"
        ))),
    }
}

fn parse_uc_level(name: &str) -> PyResult<UcLevel> {
    match name.to_ascii_lowercase().as_str() {
        "local_level" | "local-level" | "ll" | "llevel" => Ok(UcLevel::LocalLevel),
        "local_linear_trend" | "local-linear-trend" | "llt" | "lltrend" => {
            Ok(UcLevel::LocalLinearTrend)
        }
        "random_walk_with_drift" | "random-walk-with-drift" | "rwd" | "rwdrift" => {
            Ok(UcLevel::RandomWalkWithDrift)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid UCM level `{other}` (expected 'local_level', 'local_linear_trend', or 'random_walk_with_drift')"
        ))),
    }
}

fn parse_auto_arima_criterion(name: &str) -> PyResult<AutoArimaCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "aicc" => Ok(AutoArimaCriterion::Aicc),
        "aic" => Ok(AutoArimaCriterion::Aic),
        "bic" => Ok(AutoArimaCriterion::Bic),
        other => Err(PyValueError::new_err(format!(
            "invalid auto_arima criterion `{other}` (expected 'aicc', 'aic', or 'bic')"
        ))),
    }
}

fn parse_ets_spec(
    error: &str,
    trend: &str,
    seasonal: &str,
    period: Option<usize>,
) -> PyResult<EtsSpec> {
    let err = match error.to_ascii_lowercase().as_str() {
        "a" | "add" | "additive" => EtsError::Additive,
        "m" | "mul" | "mult" | "multiplicative" => EtsError::Multiplicative,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid ETS error `{other}` (expected 'additive' or 'multiplicative')"
            )));
        }
    };
    let tr = match trend.to_ascii_lowercase().as_str() {
        "n" | "none" => EtsTrend::None,
        "a" | "add" | "additive" => EtsTrend::Additive,
        "ad" | "damped" | "additive_damped" | "additive-damped" => EtsTrend::AdditiveDamped,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid ETS trend `{other}` (expected 'none', 'additive', or 'additive_damped')"
            )));
        }
    };
    let seas = match seasonal.to_ascii_lowercase().as_str() {
        "n" | "none" => EtsSeasonal::None,
        "a" | "add" | "additive" => EtsSeasonal::Additive,
        "m" | "mul" | "mult" | "multiplicative" => EtsSeasonal::Multiplicative,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid ETS seasonal `{other}` (expected 'none', 'additive', or 'multiplicative')"
            )));
        }
    };
    Ok(EtsSpec {
        error: err,
        trend: tr,
        seasonal: seas,
        period,
    })
}

fn parse_var_trend(name: &str) -> PyResult<VarTrend> {
    match name.to_ascii_lowercase().as_str() {
        "n" | "nc" | "none" => Ok(VarTrend::None),
        "c" | "const" | "constant" => Ok(VarTrend::Const),
        "ct" | "const_trend" | "const-trend" | "trend" => Ok(VarTrend::ConstTrend),
        other => Err(PyValueError::new_err(format!(
            "invalid VAR trend `{other}` (expected 'n', 'c', or 'ct')"
        ))),
    }
}

fn parse_johansen_det(name: &str) -> PyResult<JohansenDetOrder> {
    match name.to_ascii_lowercase().as_str() {
        "no_det" | "no-det" | "n" | "nc" | "none" | "-1" => Ok(JohansenDetOrder::NoDet),
        "restricted_const" | "restricted-const" | "ci" => Ok(JohansenDetOrder::RestrictedConst),
        "const" | "constant" | "c" | "co" | "0" => Ok(JohansenDetOrder::Const),
        "restricted_trend" | "restricted-trend" | "li" => Ok(JohansenDetOrder::RestrictedTrend),
        "trend" | "ct" | "lo" | "1" => Ok(JohansenDetOrder::Trend),
        other => Err(PyValueError::new_err(format!(
            "invalid Johansen det_order `{other}` (expected 'no_det', 'restricted_const', 'const', 'restricted_trend', or 'trend')"
        ))),
    }
}

fn parse_mean_spec(name: &str, ar_lags: usize, har_lags: Option<Vec<usize>>) -> PyResult<MeanSpec> {
    match name.to_ascii_lowercase().as_str() {
        "zero" | "none" => Ok(MeanSpec::Zero),
        "constant" | "const" | "c" => Ok(MeanSpec::Constant),
        "ar" | "arx" => Ok(MeanSpec::Arx { lags: ar_lags }),
        "har" | "harx" => Ok(match har_lags {
            Some(lags) => MeanSpec::Harx { lags },
            None => MeanSpec::harx_daily(),
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid GARCH mean `{other}` (expected 'zero', 'constant', 'arx', or 'harx')"
        ))),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "maps all 8 GARCH VolSpec variants from Python kwargs"
)]
fn parse_vol_spec(
    name: &str,
    p: usize,
    o: Option<usize>,
    q: usize,
    d_trunc: usize,
    ewma_lambda: f64,
) -> PyResult<VolSpec> {
    match name.to_ascii_lowercase().as_str() {
        "arch" => Ok(VolSpec::Arch { q }),
        "garch" => Ok(VolSpec::Garch { p, q }),
        "gjr" | "gjr_garch" | "gjr-garch" | "gjrgarch" => Ok(VolSpec::GjrGarch {
            p,
            o: o.unwrap_or(1),
            q,
        }),
        "tarch" | "zarch" | "tgarch" => Ok(VolSpec::Tarch {
            p,
            o: o.unwrap_or(1),
            q,
        }),
        "egarch" => Ok(VolSpec::Egarch {
            p,
            o: o.unwrap_or(1),
            q,
        }),
        "aparch" | "apgarch" => Ok(VolSpec::Aparch {
            p,
            o: o.unwrap_or(1),
            q,
        }),
        "figarch" => Ok(VolSpec::Figarch { p, d_trunc, q }),
        "ewma" | "riskmetrics" => Ok(VolSpec::Ewma {
            lambda: ewma_lambda,
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid GARCH vol `{other}` (expected 'arch', 'garch', 'gjr_garch', 'tarch', 'egarch', 'aparch', 'figarch', or 'ewma')"
        ))),
    }
}

fn parse_innovation_dist(name: &str) -> PyResult<InnovationDist> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "gaussian" | "norm" => Ok(InnovationDist::Normal),
        "student_t" | "student-t" | "studentt" | "t" => Ok(InnovationDist::StudentT),
        "hansen_skew_t" | "hansen-skew-t" | "skewt" | "skew_t" | "skew-t" => {
            Ok(InnovationDist::HansenSkewT)
        }
        "ged" | "generalized_error" => Ok(InnovationDist::Ged),
        other => Err(PyValueError::new_err(format!(
            "invalid GARCH innovation dist `{other}` (expected 'normal', 'student_t', 'hansen_skew_t', or 'ged')"
        ))),
    }
}

fn parse_vol_forecast_method(name: &str, n_sims: usize, seed: u64) -> PyResult<VolForecastMethod> {
    match name.to_ascii_lowercase().as_str() {
        "analytic" | "analytical" => Ok(VolForecastMethod::Analytic),
        "simulation" | "sim" | "mc" => Ok(VolForecastMethod::Simulation { n_sims, seed }),
        "bootstrap" | "boot" | "fhs" => Ok(VolForecastMethod::Bootstrap { n_sims, seed }),
        other => Err(PyValueError::new_err(format!(
            "invalid GARCH forecast_method `{other}` (expected 'analytic', 'simulation', or 'bootstrap')"
        ))),
    }
}

fn parse_mcs_stat(name: &str) -> PyResult<McsStat> {
    match name.to_ascii_lowercase().as_str() {
        "range" | "tr" | "r" => Ok(McsStat::Range),
        "max" | "tmax" => Ok(McsStat::Max),
        other => Err(PyValueError::new_err(format!(
            "invalid MCS stat `{other}` (expected 'range' or 'max')"
        ))),
    }
}

fn parse_cscv_metric(name: &str, ddof: usize) -> PyResult<CscvMetric> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(CscvMetric::Mean),
        "studentized" | "t_ratio" | "t-ratio" => Ok(CscvMetric::Studentized { ddof }),
        other => Err(PyValueError::new_err(format!(
            "invalid CSCV metric `{other}` (expected 'mean' or 'studentized')"
        ))),
    }
}

fn parse_coint_trend(name: &str) -> PyResult<CointTrend> {
    match name.to_ascii_lowercase().as_str() {
        "n" | "nc" | "none" | "no_const" | "no-const" => Ok(CointTrend::NoConst),
        "c" | "const" | "constant" => Ok(CointTrend::Const),
        "ct" | "const_trend" | "const-trend" | "trend" => Ok(CointTrend::ConstTrend),
        other => Err(PyValueError::new_err(format!(
            "invalid cointegration trend `{other}` (expected 'n', 'c', or 'ct')"
        ))),
    }
}

fn coint_trend_str(t: CointTrend) -> &'static str {
    match t {
        CointTrend::NoConst => "n",
        CointTrend::Const => "c",
        CointTrend::ConstTrend => "ct",
    }
}

fn parse_po_test_type(name: &str) -> PyResult<PoTestType> {
    match name.to_ascii_lowercase().as_str() {
        "zt" | "z_t" | "z-t" => Ok(PoTestType::Zt),
        "za" | "z_a" | "z-a" | "z_alpha" | "z-alpha" => Ok(PoTestType::Za),
        other => Err(PyValueError::new_err(format!(
            "invalid Phillips-Ouliaris test_type `{other}` (expected 'zt' or 'za')"
        ))),
    }
}

fn po_test_type_str(tt: PoTestType) -> &'static str {
    match tt {
        PoTestType::Za => "za",
        PoTestType::Zt => "zt",
    }
}

fn hac_kernel_label(k: HacKernel) -> &'static str {
    match k {
        HacKernel::Bartlett => "bartlett",
        HacKernel::Parzen => "parzen",
        HacKernel::QuadraticSpectral => "quadratic_spectral",
    }
}

/// Convert a 2D array or sequence of 2D arrays into a [`TimeMatrix`].
fn extract_time_matrix(obj: &Bound<'_, PyAny>) -> PyResult<TimeMatrix> {
    if let Ok(m2) = Array2F64::extract(obj) {
        let mr = m2.as_mat_ref()?;
        return Ok(TimeMatrix::constant(mr.to_owned_mat()));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("state-space matrix must be a 2D array or a sequence of 2D arrays")
    })?;
    let mut mats = Vec::new();
    for item in iter {
        let elem = item?;
        let m2 = Array2F64::extract(&elem)?;
        mats.push(m2.as_mat_ref()?.to_owned_mat());
    }
    if mats.is_empty() {
        return Err(PyValueError::new_err(
            "time-varying state-space matrix sequence must not be empty",
        ));
    }
    Ok(TimeMatrix::varying(mats))
}

/// Convert an optional 1D (constant) or 2D (time-varying rows) array into an optional [`TimeVector`].
fn extract_time_vector_opt(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<TimeVector>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if let Ok(v1) = Array1F64::extract(val) {
        return Ok(Some(TimeVector::constant(v1.as_slice()?.to_vec())));
    }
    if let Ok(m2) = Array2F64::extract(val) {
        let mr = m2.as_mat_ref()?;
        let mut vecs = Vec::with_capacity(mr.nrows());
        for i in 0..mr.nrows() {
            let mut row = Vec::with_capacity(mr.ncols());
            for j in 0..mr.ncols() {
                row.push(mr[(i, j)]);
            }
            vecs.push(row);
        }
        return Ok(Some(TimeVector::varying(vecs)));
    }
    Err(PyTypeError::new_err(
        "state-space intercept must be a 1D array (constant) or 2D array (time-varying)",
    ))
}

#[allow(
    clippy::too_many_arguments,
    reason = "constructs StateSpaceSpec from Python system matrices and initialization options"
)]
fn extract_state_space_spec(
    z: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    r: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    d: Option<&Bound<'_, PyAny>>,
    c: Option<&Bound<'_, PyAny>>,
    init: &str,
    init_mean: Option<&Bound<'_, PyAny>>,
    init_cov: Option<&Bound<'_, PyAny>>,
    diffuse_kappa: f64,
) -> PyResult<StateSpaceSpec> {
    let zm = extract_time_matrix(z)?;
    let tm = extract_time_matrix(t)?;
    let rm = extract_time_matrix(r)?;
    let qm = extract_time_matrix(q)?;
    let hm = extract_time_matrix(h)?;
    let z0 = zm.at(0);
    let (p_dim, m_dim) = (z0.nrows(), z0.ncols());

    let dv = match extract_time_vector_opt(d)? {
        Some(tv) => tv,
        None => TimeVector::constant(vec![0.0; p_dim]),
    };
    let cv = match extract_time_vector_opt(c)? {
        Some(tv) => tv,
        None => TimeVector::constant(vec![0.0; m_dim]),
    };
    let state_init = match init.to_ascii_lowercase().as_str() {
        "stationary" => StateInit::Stationary,
        "diffuse" => StateInit::Diffuse {
            kappa: diffuse_kappa,
        },
        "known" => {
            let mean_obj = init_mean.ok_or_else(|| {
                PyValueError::new_err("init='known' requires `init_mean` to be provided")
            })?;
            let cov_obj = init_cov.ok_or_else(|| {
                PyValueError::new_err("init='known' requires `init_cov` to be provided")
            })?;
            let mh = Array1F64::extract(mean_obj)?;
            let ch = Array2F64::extract(cov_obj)?;
            StateInit::Known {
                mean: mh.as_slice()?.to_vec(),
                cov: ch.as_mat_ref()?.to_owned_mat(),
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid state-space init `{other}` (expected 'stationary', 'diffuse', or 'known')"
            )));
        }
    };

    Ok(StateSpaceSpec {
        z: zm,
        t: tm,
        r: rm,
        q: qm,
        h: hm,
        d: dv,
        c: cv,
        init: state_init,
    })
}

/// Extract a 2D mask matrix (`Vec<Vec<Option<f64>>>`) for SVAR ABModel constraints
/// (`None` or `NaN` marks a free parameter; a finite number marks a fixed constraint).
fn extract_opt_mask_2d(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Option<f64>>>> {
    let rows_iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("SVAR mask must be a 2D sequence of float | None"))?;
    let mut rows = Vec::new();
    for row_item in rows_iter {
        let row_obj = row_item?;
        let cols_iter = row_obj
            .try_iter()
            .map_err(|_| PyTypeError::new_err("SVAR mask rows must be iterable"))?;
        let mut row = Vec::new();
        for cell in cols_iter {
            let c = cell?;
            if c.is_none() {
                row.push(None);
            } else {
                let v = c.extract::<f64>()?;
                if v.is_nan() {
                    row.push(None);
                } else {
                    row.push(Some(v));
                }
            }
        }
        rows.push(row);
    }
    Ok(rows)
}

// ============================================================================
// Result struct -> Python dict converters
// ============================================================================

fn crit_values_to_dict<'py>(py: Python<'py>, cv: CriticalValues) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("1%", cv.cv_1pct)?;
    out.set_item("5%", cv.cv_5pct)?;
    out.set_item("10%", cv.cv_10pct)?;
    Ok(out)
}

fn kpss_crit_values_to_dict<'py>(
    py: Python<'py>,
    cv: KpssCriticalValues,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("10%", cv.cv_10pct)?;
    out.set_item("5%", cv.cv_5pct)?;
    out.set_item("2.5%", cv.cv_2_5pct)?;
    out.set_item("1%", cv.cv_1pct)?;
    Ok(out)
}

fn adf_trend_str(t: AdfTrend) -> &'static str {
    match t {
        AdfTrend::NoConst => "n",
        AdfTrend::Const => "c",
        AdfTrend::ConstTrend => "ct",
    }
}

fn ar_estimate_to_dict<'py>(py: Python<'py>, res: ArEstimate) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("rho", vec_f64_to_pyarray1(py, res.rho))?;
    out.set_item("sigma", res.sigma)?;
    out.set_item("mean", res.mean)?;
    out.set_item("pacf", vec_f64_to_pyarray1(py, res.pacf))?;
    out.set_item("order", res.order)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(out)
}

fn coint_reg_fit_to_dict<'py>(py: Python<'py>, fit: CointRegFit) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("method", fit.method)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("coint_vector", vec_f64_to_pyarray1(py, fit.coint_vector))?;
    out.set_item(
        "det_coefficients",
        vec_f64_to_pyarray1(py, fit.det_coefficients),
    )?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("long_run_variance", fit.long_run_variance)?;
    out.set_item("bandwidth", fit.bandwidth)?;
    out.set_item("kernel", hac_kernel_label(fit.kernel))?;
    out.set_item("trend", coint_trend_str(fit.trend))?;
    out.set_item("lags", fit.lags)?;
    out.set_item("leads", fit.leads)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_coint_vars", fit.n_coint_vars)?;
    out.set_item("r_squared", fit.r_squared)?;
    Ok(out)
}

fn decompose_to_dict<'py>(py: Python<'py>, res: DecomposeResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("trend", vec_f64_to_pyarray1(py, res.trend))?;
    out.set_item("seasonal", vec_f64_to_pyarray1(py, res.seasonal))?;
    out.set_item("resid", vec_f64_to_pyarray1(py, res.resid))?;
    out.set_item("weights", vec_f64_to_pyarray1(py, res.weights))?;
    Ok(out)
}

fn trend_cycle_to_dict<'py>(
    py: Python<'py>,
    res: TrendCycleResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("trend", vec_f64_to_pyarray1(py, res.trend))?;
    out.set_item("cycle", vec_f64_to_pyarray1(py, res.cycle))?;
    Ok(out)
}

fn spectral_to_dict<'py>(py: Python<'py>, res: SpectralDensity) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("frequencies", vec_f64_to_pyarray1(py, res.frequencies))?;
    out.set_item("psd", vec_f64_to_pyarray1(py, res.psd))?;
    Ok(out)
}

fn forecast_result_to_dict<'py>(
    py: Python<'py>,
    fc: ForecastResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("mean", vec_f64_to_pyarray1(py, fc.mean))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fc.std_errors))?;
    out.set_item("lower", vec_f64_to_pyarray1(py, fc.lower))?;
    out.set_item("upper", vec_f64_to_pyarray1(py, fc.upper))?;
    out.set_item("alpha", fc.alpha)?;
    Ok(out)
}

fn ss_forecast_to_dict<'py>(
    py: Python<'py>,
    fc: StateSpaceForecast,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("mean", mat_to_pyarray2(py, fc.mean.as_ref())?)?;
    out.set_item("covs", vec_mat_to_pyarray3(py, &fc.covs)?)?;
    out.set_item("state_means", vec_vec_f64_to_pyarray2(py, &fc.state_means)?)?;
    out.set_item("state_covs", vec_mat_to_pyarray3(py, &fc.state_covs)?)?;
    Ok(out)
}

fn kalman_filter_to_dict<'py>(
    py: Python<'py>,
    res: KalmanFilterResult,
    forecast: Option<StateSpaceForecast>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("log_likelihood", res.log_likelihood)?;
    out.set_item("n_obs_valid", res.n_obs_valid)?;
    out.set_item(
        "predicted_states",
        vec_vec_f64_to_pyarray2(py, &res.predicted_states)?,
    )?;
    out.set_item(
        "predicted_covs",
        vec_mat_to_pyarray3(py, &res.predicted_covs)?,
    )?;
    out.set_item(
        "filtered_states",
        vec_vec_f64_to_pyarray2(py, &res.filtered_states)?,
    )?;
    out.set_item(
        "filtered_covs",
        vec_mat_to_pyarray3(py, &res.filtered_covs)?,
    )?;
    out.set_item("next_state", vec_f64_to_pyarray1(py, res.next_state))?;
    out.set_item("next_cov", mat_to_pyarray2(py, res.next_cov.as_ref())?)?;
    out.set_item(
        "innovations",
        vec_vec_f64_to_pyarray2(py, &res.innovations)?,
    )?;
    out.set_item(
        "innovation_covs",
        vec_mat_to_pyarray3(py, &res.innovation_covs)?,
    )?;
    out.set_item(
        "standardized_innovations",
        vec_vec_f64_to_pyarray2(py, &res.standardized_innovations)?,
    )?;
    match forecast {
        Some(fc) => out.set_item("forecast", ss_forecast_to_dict(py, fc)?)?,
        None => out.set_item("forecast", py.None())?,
    }
    Ok(out)
}

fn arima_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &ArimaFit,
    forecast: Option<&ForecastResult>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("order", (fit.order.p, fit.order.d, fit.order.q))?;
    out.set_item(
        "seasonal_order",
        (
            fit.seasonal.p,
            fit.seasonal.d,
            fit.seasonal.q,
            fit.seasonal.period,
        ),
    )?;
    out.set_item("has_constant", fit.has_constant)?;
    out.set_item("constant", fit.constant)?;
    out.set_item("exog_coefs", PyArray1::from_slice(py, &fit.exog_coefs))?;
    out.set_item("ar_coefs", PyArray1::from_slice(py, &fit.ar_coefs))?;
    out.set_item("ma_coefs", PyArray1::from_slice(py, &fit.ma_coefs))?;
    out.set_item("sar_coefs", PyArray1::from_slice(py, &fit.sar_coefs))?;
    out.set_item("sma_coefs", PyArray1::from_slice(py, &fit.sma_coefs))?;
    out.set_item("sigma2", fit.sigma2)?;
    out.set_item("param_names", fit.param_names.clone())?;
    out.set_item("params", PyArray1::from_slice(py, &fit.params))?;
    out.set_item("std_errors", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("z_values", PyArray1::from_slice(py, &fit.z_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("aicc", fit.aicc)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("residuals", PyArray1::from_slice(py, &fit.residuals))?;
    out.set_item(
        "standardized_residuals",
        PyArray1::from_slice(py, &fit.standardized_residuals),
    )?;
    out.set_item("converged", fit.converged)?;
    match forecast {
        Some(fc) => out.set_item("forecast", forecast_result_to_dict(py, fc.clone())?)?,
        None => out.set_item("forecast", py.None())?,
    }
    Ok(out)
}

/// Frozen ARIMA / SARIMAX result handle returned by `fit_arima` and `fit_auto_arima`.
#[pyclass(frozen, name = "ArimaResult", module = "statoxide.tsa")]
struct PyArimaResult {
    fit: ArimaFit,
    forecast_cached: Option<ForecastResult>,
}

impl PyArimaResult {
    fn build_summary_table(&self) -> SummaryTable {
        let metadata = vec![
            (
                "Order".to_owned(),
                format!(
                    "({}, {}, {}) x ({}, {}, {}, {})",
                    self.fit.order.p,
                    self.fit.order.d,
                    self.fit.order.q,
                    self.fit.seasonal.p,
                    self.fit.seasonal.d,
                    self.fit.seasonal.q,
                    self.fit.seasonal.period
                ),
            ),
            ("Observations".to_owned(), format!("{}", self.fit.n_obs)),
            (
                "Log-likelihood".to_owned(),
                format!("{:.4}", self.fit.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.fit.aic)),
            ("AICc".to_owned(), format!("{:.4}", self.fit.aicc)),
            ("BIC".to_owned(), format!("{:.4}", self.fit.bic)),
            ("Sigma^2".to_owned(), format!("{:.6}", self.fit.sigma2)),
        ];
        let notes = vec![format!("Converged: {}", self.fit.converged)];
        build_normal_summary_table(
            "ARIMA / SARIMAX Estimation Results",
            metadata,
            &self.fit.param_names,
            &self.fit.params,
            &self.fit.std_errors,
            &self.fit.z_values,
            &self.fit.p_values,
            notes,
        )
    }

    fn build_tidy_dict<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("term", self.fit.param_names.clone())?;
        out.set_item("estimate", PyArray1::from_slice(py, &self.fit.params))?;
        out.set_item("std_error", PyArray1::from_slice(py, &self.fit.std_errors))?;
        out.set_item("statistic", PyArray1::from_slice(py, &self.fit.z_values))?;
        out.set_item("p_value", PyArray1::from_slice(py, &self.fit.p_values))?;
        if conf_int {
            let ci = compute_confint_matrix(&self.fit.params, &self.fit.std_errors, None, level)
                .map_err(so_err_to_py)?;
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
impl PyArimaResult {
    #[getter]
    fn order(&self) -> (usize, usize, usize) {
        (self.fit.order.p, self.fit.order.d, self.fit.order.q)
    }
    #[getter]
    fn seasonal_order(&self) -> (usize, usize, usize, usize) {
        (
            self.fit.seasonal.p,
            self.fit.seasonal.d,
            self.fit.seasonal.q,
            self.fit.seasonal.period,
        )
    }
    #[getter]
    fn has_constant(&self) -> bool {
        self.fit.has_constant
    }
    #[getter]
    fn constant(&self) -> Option<f64> {
        self.fit.constant
    }
    #[getter]
    fn exog_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.exog_coefs)
    }
    #[getter]
    fn ar_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.ar_coefs)
    }
    #[getter]
    fn ma_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.ma_coefs)
    }
    #[getter]
    fn sar_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.sar_coefs)
    }
    #[getter]
    fn sma_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.sma_coefs)
    }
    #[getter]
    fn sigma2(&self) -> f64 {
        self.fit.sigma2
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.fit.param_names.clone()
    }
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.params)
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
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
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov.as_ref())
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
    fn aicc(&self) -> f64 {
        self.fit.aicc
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
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.residuals)
    }
    #[getter]
    fn standardized_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.standardized_residuals)
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn forecast_result<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.forecast_cached {
            Some(fc) => Ok(forecast_result_to_dict(py, fc.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    /// Return a structured [`SummaryTable`] of ARIMA/SARIMAX estimates and information criteria.
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.build_summary_table())
    }

    /// Compute multi-step forecasts `(mean, std_errors, lower, upper, alpha)` for `steps` horizons
    /// ahead (or return the pre-computed fit-time forecast when `steps=None` and `forecast_steps > 0`
    /// with matching `alpha` and no new `exog_future`).
    #[pyo3(signature = (steps = None, alpha = 0.05, exog_future = None))]
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        steps: Option<&Bound<'py, PyAny>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        exog_future: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let steps_opt = extract_opt_usize_no_bool(steps, "steps")?;
        let exog_fut_h = match exog_future {
            Some(e) if !e.is_none() => Some(extract_design_2d(e)?),
            _ => None,
        };
        let exog_fut_ref = match exog_fut_h {
            Some(ref m) => Some(m.as_mat_ref()?),
            None => None,
        };
        let h = match steps_opt {
            Some(h) => h,
            None => {
                let Some(ref fc) = self.forecast_cached else {
                    return Err(PyValueError::new_err(
                        "forecast() requires `steps >= 1` when no forecast was pre-computed at fit time",
                    ));
                };
                if exog_fut_ref.is_none() && alpha.is_finite() && (alpha - fc.alpha).abs() == 0.0 {
                    return forecast_result_to_dict(py, fc.clone());
                }
                fc.mean.len()
            }
        };
        let fc = py
            .detach(|| self.fit.forecast(h, exog_fut_ref, alpha))
            .map_err(so_err_to_py)?;
        forecast_result_to_dict(py, fc)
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
        let out = PyDict::new(py);
        out.set_item(
            "order",
            (self.fit.order.p, self.fit.order.d, self.fit.order.q),
        )?;
        out.set_item(
            "seasonal_order",
            (
                self.fit.seasonal.p,
                self.fit.seasonal.d,
                self.fit.seasonal.q,
                self.fit.seasonal.period,
            ),
        )?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("sigma2", self.fit.sigma2)?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("aic", self.fit.aic)?;
        out.set_item("aicc", self.fit.aicc)?;
        out.set_item("bic", self.fit.bic)?;
        out.set_item("converged", self.fit.converged)?;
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
        arima_fit_to_dict(py, &self.fit, self.forecast_cached.as_ref())
    }

    fn __str__(&self) -> String {
        self.build_summary_table().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ArimaResult(order=({}, {}, {}), seasonal=({}, {}, {}, {}), n_obs={}, aic={:.4})",
            self.fit.order.p,
            self.fit.order.d,
            self.fit.order.q,
            self.fit.seasonal.p,
            self.fit.seasonal.d,
            self.fit.seasonal.q,
            self.fit.seasonal.period,
            self.fit.n_obs,
            self.fit.aic,
        )
    }
}

fn irf_result_to_dict<'py>(py: Python<'py>, irf: IrfResult) -> PyResult<Bound<'py, PyDict>> {
    let n_steps = irf.responses.len();
    let k = irf.n_vars;
    let out = PyDict::new(py);
    out.set_item("responses", vec_mat_to_pyarray3(py, &irf.responses)?)?;
    match irf.lower {
        Some(rows) => {
            let flat: Vec<f64> = rows.into_iter().flatten().collect();
            out.set_item(
                "lower",
                PyArray1::from_vec(py, flat).reshape([n_steps, k, k])?,
            )?;
        }
        None => out.set_item("lower", py.None())?,
    }
    match irf.upper {
        Some(rows) => {
            let flat: Vec<f64> = rows.into_iter().flatten().collect();
            out.set_item(
                "upper",
                PyArray1::from_vec(py, flat).reshape([n_steps, k, k])?,
            )?;
        }
        None => out.set_item("upper", py.None())?,
    }
    out.set_item("orthogonalized", irf.orthogonalized)?;
    out.set_item("n_vars", k)?;
    Ok(out)
}

fn granger_result_to_dict<'py>(
    py: Python<'py>,
    g: GrangerResult,
    caused: &[usize],
    causing: &[usize],
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("caused", vec_usize_to_pyarray1(py, caused.to_vec())?)?;
    out.set_item("causing", vec_usize_to_pyarray1(py, causing.to_vec())?)?;
    out.set_item("wald_statistic", g.wald_statistic)?;
    out.set_item("wald_p_value", g.wald_p_value)?;
    out.set_item("f_statistic", g.f_statistic)?;
    out.set_item("f_p_value", g.f_p_value)?;
    out.set_item("df_num", g.df_num)?;
    out.set_item("df_denom", g.df_denom)?;
    Ok(out)
}

type GrangerEntry = (Vec<usize>, Vec<usize>, GrangerResult);

fn var_trend_label(trend: VarTrend) -> &'static str {
    match trend {
        VarTrend::None => "n",
        VarTrend::Const => "c",
        VarTrend::ConstTrend => "ct",
    }
}

fn var_forecast_to_dict<'py>(py: Python<'py>, fc: &VarForecast) -> PyResult<Bound<'py, PyDict>> {
    let fdict = PyDict::new(py);
    fdict.set_item("mean", mat_to_pyarray2(py, fc.mean.as_ref())?)?;
    fdict.set_item("covs", vec_mat_to_pyarray3(py, &fc.covs)?)?;
    Ok(fdict)
}

fn var_granger_to_pylist<'py>(
    py: Python<'py>,
    items: &[GrangerEntry],
) -> PyResult<Bound<'py, PyList>> {
    let glist = PyList::empty(py);
    for (caused, causing, gres) in items {
        glist.append(granger_result_to_dict(py, gres.clone(), caused, causing)?)?;
    }
    Ok(glist)
}

fn var_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &VarFit,
    forecast: Option<&VarForecast>,
    irf: Option<&IrfResult>,
    oirf: Option<&IrfResult>,
    fevd: Option<&[Mat<f64>]>,
    granger: Option<&[GrangerEntry]>,
) -> PyResult<Bound<'py, PyDict>> {
    let trend_str = var_trend_label(fit.trend);
    let eig_list = PyList::empty(py);
    for c in &fit.companion_eigenvalues {
        eig_list.append(PyComplex::from_doubles(py, c.re, c.im))?;
    }
    let out = PyDict::new(py);
    out.set_item("n_vars", fit.n_vars)?;
    out.set_item("lags", fit.lags)?;
    out.set_item("trend", trend_str)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("df_resid", fit.df_resid)?;
    match &fit.intercept {
        Some(v) => out.set_item("intercept", PyArray1::from_slice(py, v))?,
        None => out.set_item("intercept", py.None())?,
    }
    match &fit.trend_coefs {
        Some(v) => out.set_item("trend_coefs", PyArray1::from_slice(py, v))?,
        None => out.set_item("trend_coefs", py.None())?,
    }
    out.set_item("coefs_ar", vec_mat_to_pyarray3(py, &fit.coefs_ar)?)?;
    out.set_item(
        "coef_matrix",
        mat_to_pyarray2(py, fit.coef_matrix.as_ref())?,
    )?;
    out.set_item("ztz_inv", mat_to_pyarray2(py, fit.ztz_inv.as_ref())?)?;
    out.set_item("sigma", mat_to_pyarray2(py, fit.sigma.as_ref())?)?;
    out.set_item("sigma_mle", mat_to_pyarray2(py, fit.sigma_mle.as_ref())?)?;
    out.set_item("residuals", mat_to_pyarray2(py, fit.residuals.as_ref())?)?;
    out.set_item("companion_eigenvalues", eig_list)?;
    out.set_item("max_modulus", fit.max_modulus)?;
    out.set_item("is_stable", fit.is_stable)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("hqic", fit.hqic)?;
    out.set_item("fpe", fit.fpe)?;
    match forecast {
        Some(fc) => out.set_item("forecast", var_forecast_to_dict(py, fc)?)?,
        None => out.set_item("forecast", py.None())?,
    }
    match irf {
        Some(r) => out.set_item("irf", irf_result_to_dict(py, r.clone())?)?,
        None => out.set_item("irf", py.None())?,
    }
    match oirf {
        Some(r) => out.set_item("oirf", irf_result_to_dict(py, r.clone())?)?,
        None => out.set_item("oirf", py.None())?,
    }
    match fevd {
        Some(mats) => out.set_item("fevd", vec_mat_to_pyarray3(py, mats)?)?,
        None => out.set_item("fevd", py.None())?,
    }
    match granger {
        Some(items) => out.set_item("granger", var_granger_to_pylist(py, items)?)?,
        None => out.set_item("granger", py.None())?,
    }
    Ok(out)
}

/// Frozen reduced-form VAR(p) result handle returned by `fit_var`.
#[pyclass(frozen, name = "VarResult", module = "statoxide.tsa")]
struct PyVarResult {
    fit: VarFit,
    forecast_cached: Option<VarForecast>,
    irf_cached: Option<IrfResult>,
    oirf_cached: Option<IrfResult>,
    fevd_cached: Option<Vec<Mat<f64>>>,
    granger_cached: Option<Vec<GrangerEntry>>,
}

struct VarTidyVectors {
    terms: Vec<String>,
    estimates: Vec<f64>,
    std_errors: Vec<f64>,
    statistics: Vec<f64>,
    p_values: Vec<f64>,
}

impl PyVarResult {
    fn regressor_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(self.fit.coef_matrix.nrows());
        match self.fit.trend {
            VarTrend::None => {}
            VarTrend::Const => names.push("const".to_owned()),
            VarTrend::ConstTrend => {
                names.push("const".to_owned());
                names.push("trend".to_owned());
            }
        }
        for lag in 1..=self.fit.lags {
            for j in 0..self.fit.n_vars {
                names.push(format!("L{lag}.y{j}"));
            }
        }
        names
    }

    fn extract_tidy_vectors(&self) -> VarTidyVectors {
        let reg_names = self.regressor_names();
        let n_reg = self.fit.coef_matrix.nrows();
        let k = self.fit.n_vars;
        let cap = n_reg * k;
        let mut terms = Vec::with_capacity(cap);
        let mut estimates = Vec::with_capacity(cap);
        let mut std_errors = Vec::with_capacity(cap);
        let mut statistics = Vec::with_capacity(cap);
        let mut p_values = Vec::with_capacity(cap);
        let t_dist = (self.fit.df_resid > 0)
            .then(|| StudentT::new(self.fit.df_resid as f64).ok())
            .flatten();

        for eq in 0..k {
            let s2 = self.fit.sigma[(eq, eq)];
            for (r, reg) in reg_names.iter().enumerate().take(n_reg) {
                let est = self.fit.coef_matrix[(r, eq)];
                let v = s2 * self.fit.ztz_inv[(r, r)];
                let se = if v.is_finite() && v >= 0.0 {
                    v.sqrt()
                } else {
                    f64::NAN
                };
                let stat = if se.is_finite() && se > 0.0 {
                    est / se
                } else {
                    f64::NAN
                };
                let pval = match (&t_dist, stat.is_finite()) {
                    (Some(td), true) => 2.0 * td.sf(stat.abs()),
                    _ => f64::NAN,
                };
                terms.push(format!("y{eq}:{reg}"));
                estimates.push(est);
                std_errors.push(se);
                statistics.push(stat);
                p_values.push(pval);
            }
        }
        VarTidyVectors {
            terms,
            estimates,
            std_errors,
            statistics,
            p_values,
        }
    }

    fn build_summary_table(&self) -> SummaryTable {
        let tv = self.extract_tidy_vectors();
        let df_opt = (self.fit.df_resid > 0).then_some(self.fit.df_resid as f64);
        let ci_mat = compute_confint_matrix(&tv.estimates, &tv.std_errors, df_opt, 0.95).ok();
        let mut table = SummaryTable::new("Vector Autoregression (VAR) Results");
        table.metadata = vec![
            ("Variables".to_owned(), format!("{}", self.fit.n_vars)),
            ("Lags".to_owned(), format!("{}", self.fit.lags)),
            (
                "Trend".to_owned(),
                var_trend_label(self.fit.trend).to_owned(),
            ),
            ("Observations".to_owned(), format!("{}", self.fit.n_obs)),
            ("df_resid".to_owned(), format!("{}", self.fit.df_resid)),
            (
                "Log-likelihood".to_owned(),
                format!("{:.4}", self.fit.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.fit.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.fit.bic)),
            ("HQIC".to_owned(), format!("{:.4}", self.fit.hqic)),
            ("FPE".to_owned(), format!("{:.6}", self.fit.fpe)),
            (
                "Stable".to_owned(),
                format!(
                    "{} (max|λ| = {:.4})",
                    self.fit.is_stable, self.fit.max_modulus
                ),
            ),
        ];
        table.rows = (0..tv.terms.len())
            .map(|i| {
                let (lo, hi) = ci_mat
                    .as_ref()
                    .map_or((f64::NAN, f64::NAN), |m| (m[(i, 0)], m[(i, 1)]));
                CoefficientRow {
                    name: tv.terms[i].clone(),
                    estimate: tv.estimates[i],
                    std_error: tv.std_errors[i],
                    statistic: tv.statistics[i],
                    p_value: tv.p_values[i],
                    conf_int: ConfInt {
                        lower: lo,
                        upper: hi,
                        level: 0.95,
                    },
                }
            })
            .collect();
        table
    }

    fn build_tidy_dict<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let tv = self.extract_tidy_vectors();
        let out = PyDict::new(py);
        out.set_item("term", tv.terms)?;
        out.set_item("estimate", PyArray1::from_slice(py, &tv.estimates))?;
        out.set_item("std_error", PyArray1::from_slice(py, &tv.std_errors))?;
        out.set_item("statistic", PyArray1::from_slice(py, &tv.statistics))?;
        out.set_item("p_value", PyArray1::from_slice(py, &tv.p_values))?;
        if conf_int {
            let df_opt = (self.fit.df_resid > 0).then_some(self.fit.df_resid as f64);
            let ci = compute_confint_matrix(&tv.estimates, &tv.std_errors, df_opt, level)
                .map_err(so_err_to_py)?;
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
impl PyVarResult {
    #[getter]
    fn n_vars(&self) -> usize {
        self.fit.n_vars
    }
    #[getter]
    fn lags(&self) -> usize {
        self.fit.lags
    }
    #[getter]
    fn trend(&self) -> &'static str {
        var_trend_label(self.fit.trend)
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.fit.n_obs
    }
    #[getter]
    fn df_resid(&self) -> usize {
        self.fit.df_resid
    }
    #[getter]
    fn intercept<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.fit.intercept {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn trend_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.fit.trend_coefs {
            Some(v) => PyArray1::from_slice(py, v).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn coefs_ar<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
        vec_mat_to_pyarray3(py, &self.fit.coefs_ar)
    }
    #[getter]
    fn coef_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.coef_matrix.as_ref())
    }
    #[getter]
    fn ztz_inv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.ztz_inv.as_ref())
    }
    #[getter]
    fn sigma<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.sigma.as_ref())
    }
    #[getter]
    fn sigma_mle<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.sigma_mle.as_ref())
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.residuals.as_ref())
    }
    #[getter]
    fn companion_eigenvalues<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let eig_list = PyList::empty(py);
        for c in &self.fit.companion_eigenvalues {
            eig_list.append(PyComplex::from_doubles(py, c.re, c.im))?;
        }
        Ok(eig_list)
    }
    #[getter]
    fn max_modulus(&self) -> f64 {
        self.fit.max_modulus
    }
    #[getter]
    fn is_stable(&self) -> bool {
        self.fit.is_stable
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
    fn hqic(&self) -> f64 {
        self.fit.hqic
    }
    #[getter]
    fn fpe(&self) -> f64 {
        self.fit.fpe
    }
    #[getter]
    fn forecast<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.forecast_cached {
            Some(fc) => Ok(var_forecast_to_dict(py, fc)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn irf<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.irf_cached {
            Some(r) => Ok(irf_result_to_dict(py, r.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn oirf<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.oirf_cached {
            Some(r) => Ok(irf_result_to_dict(py, r.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn fevd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.fevd_cached {
            Some(mats) => Ok(vec_mat_to_pyarray3(py, mats)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn granger<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.granger_cached {
            Some(items) => Ok(var_granger_to_pylist(py, items)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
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
        let out = PyDict::new(py);
        out.set_item("n_vars", self.fit.n_vars)?;
        out.set_item("lags", self.fit.lags)?;
        out.set_item("trend", var_trend_label(self.fit.trend))?;
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("df_resid", self.fit.df_resid)?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("aic", self.fit.aic)?;
        out.set_item("bic", self.fit.bic)?;
        out.set_item("hqic", self.fit.hqic)?;
        out.set_item("fpe", self.fit.fpe)?;
        out.set_item("max_modulus", self.fit.max_modulus)?;
        out.set_item("is_stable", self.fit.is_stable)?;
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
        var_fit_to_dict(
            py,
            &self.fit,
            self.forecast_cached.as_ref(),
            self.irf_cached.as_ref(),
            self.oirf_cached.as_ref(),
            self.fevd_cached.as_deref(),
            self.granger_cached.as_deref(),
        )
    }

    fn __str__(&self) -> String {
        self.build_summary_table().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "VarResult(n_vars={}, lags={}, n_obs={}, is_stable={}, aic={:.4})",
            self.fit.n_vars, self.fit.lags, self.fit.n_obs, self.fit.is_stable, self.fit.aic,
        )
    }
}

fn garch_forecast_to_dict<'py>(
    py: Python<'py>,
    fc: &GarchForecast,
) -> PyResult<Bound<'py, PyDict>> {
    let fdict = PyDict::new(py);
    fdict.set_item("variance", PyArray1::from_slice(py, &fc.variance))?;
    fdict.set_item("volatility", PyArray1::from_slice(py, &fc.volatility))?;
    fdict.set_item("mean", PyArray1::from_slice(py, &fc.mean))?;
    Ok(fdict)
}

fn garch_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &GarchFit,
    forecast: Option<&GarchForecast>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("param_names", fit.param_names.clone())?;
    out.set_item("params", PyArray1::from_slice(py, &fit.params))?;
    out.set_item("mean_params", PyArray1::from_slice(py, &fit.mean_params))?;
    out.set_item("vol_params", PyArray1::from_slice(py, &fit.vol_params))?;
    out.set_item("dist_params", PyArray1::from_slice(py, &fit.dist_params))?;
    out.set_item(
        "robust_std_errors",
        PyArray1::from_slice(py, &fit.robust_std_errors),
    )?;
    out.set_item(
        "classical_std_errors",
        PyArray1::from_slice(py, &fit.classical_std_errors),
    )?;
    out.set_item("t_values", PyArray1::from_slice(py, &fit.t_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item(
        "vcov_robust",
        mat_to_pyarray2(py, fit.vcov_robust.as_ref())?,
    )?;
    out.set_item(
        "vcov_classical",
        mat_to_pyarray2(py, fit.vcov_classical.as_ref())?,
    )?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("residuals", PyArray1::from_slice(py, &fit.residuals))?;
    out.set_item(
        "conditional_volatility",
        PyArray1::from_slice(py, &fit.conditional_volatility),
    )?;
    out.set_item(
        "standardized_residuals",
        PyArray1::from_slice(py, &fit.standardized_residuals),
    )?;
    out.set_item("backcast_variance", fit.backcast_variance)?;
    out.set_item("converged", fit.converged)?;
    match forecast {
        Some(fc) => out.set_item("forecast", garch_forecast_to_dict(py, fc)?)?,
        None => out.set_item("forecast", py.None())?,
    }
    Ok(out)
}

/// Frozen GARCH-family volatility result handle returned by `fit_garch`.
#[pyclass(frozen, name = "GarchResult", module = "statoxide.tsa")]
struct PyGarchResult {
    fit: GarchFit,
    forecast_cached: Option<GarchForecast>,
}

impl PyGarchResult {
    fn build_summary_table(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.fit.n_obs)),
            (
                "Log-likelihood".to_owned(),
                format!("{:.4}", self.fit.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.fit.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.fit.bic)),
            (
                "Backcast variance".to_owned(),
                format!("{:.6}", self.fit.backcast_variance),
            ),
        ];
        let notes = vec![
            "Standard errors: Bollerslev-Wooldridge QML robust".to_owned(),
            format!("Converged: {}", self.fit.converged),
        ];
        build_normal_summary_table(
            "GARCH Volatility Model Results",
            metadata,
            &self.fit.param_names,
            &self.fit.params,
            &self.fit.robust_std_errors,
            &self.fit.t_values,
            &self.fit.p_values,
            notes,
        )
    }

    fn build_tidy_dict<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("term", self.fit.param_names.clone())?;
        out.set_item("estimate", PyArray1::from_slice(py, &self.fit.params))?;
        out.set_item(
            "std_error",
            PyArray1::from_slice(py, &self.fit.robust_std_errors),
        )?;
        out.set_item("statistic", PyArray1::from_slice(py, &self.fit.t_values))?;
        out.set_item("p_value", PyArray1::from_slice(py, &self.fit.p_values))?;
        if conf_int {
            let ci =
                compute_confint_matrix(&self.fit.params, &self.fit.robust_std_errors, None, level)
                    .map_err(so_err_to_py)?;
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
impl PyGarchResult {
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.fit.param_names.clone()
    }
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.params)
    }
    #[getter]
    fn mean_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.mean_params)
    }
    #[getter]
    fn vol_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.vol_params)
    }
    #[getter]
    fn dist_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.dist_params)
    }
    #[getter]
    fn robust_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.robust_std_errors)
    }
    #[getter]
    fn classical_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.classical_std_errors)
    }
    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.t_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.p_values)
    }
    #[getter]
    fn vcov_robust<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov_robust.as_ref())
    }
    #[getter]
    fn vcov_classical<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.fit.vcov_classical.as_ref())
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
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.residuals)
    }
    #[getter]
    fn conditional_volatility<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.conditional_volatility)
    }
    #[getter]
    fn standardized_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.standardized_residuals)
    }
    #[getter]
    fn backcast_variance(&self) -> f64 {
        self.fit.backcast_variance
    }
    #[getter]
    fn converged(&self) -> bool {
        self.fit.converged
    }
    #[getter]
    fn forecast<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.forecast_cached {
            Some(fc) => Ok(garch_forecast_to_dict(py, fc)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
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
        let out = PyDict::new(py);
        out.set_item("n_obs", self.fit.n_obs)?;
        out.set_item("log_likelihood", self.fit.log_likelihood)?;
        out.set_item("aic", self.fit.aic)?;
        out.set_item("bic", self.fit.bic)?;
        out.set_item("backcast_variance", self.fit.backcast_variance)?;
        out.set_item("converged", self.fit.converged)?;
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
        garch_fit_to_dict(py, &self.fit, self.forecast_cached.as_ref())
    }

    fn __str__(&self) -> String {
        self.build_summary_table().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "GarchResult(n_obs={}, k={}, log_likelihood={:.4}, aic={:.4})",
            self.fit.n_obs,
            self.fit.params.len(),
            self.fit.log_likelihood,
            self.fit.aic,
        )
    }
}

// ============================================================================
// Frozen Mapping-Compatible Rich Result Handles (Track 5C-3)
// ============================================================================

define_frozen_mapping_handle!(
    PyAcfResult,
    name = "AcfResult",
    module = "statoxide.tsa",
    doc = "Frozen sample autocorrelation function (ACF) result handle returned by `acf`."
);

define_frozen_mapping_handle!(
    PyTsaTestResult,
    name = "TsaTestResult",
    module = "statoxide.tsa",
    doc = "Frozen time-series diagnostic test result handle (`arch_lm_test`, `variance_ratio_test`, `bds_test`, `bns_jump_test`)."
);

define_frozen_mapping_handle!(
    PyUnitRootTestResult,
    name = "UnitRootTestResult",
    module = "statoxide.tsa",
    doc = "Frozen unit-root and stationarity test result handle (`adf_test`, `kpss_test`, `phillips_perron_test`, `df_gls_test`, `zivot_andrews_test`)."
);

define_frozen_mapping_handle!(
    PyCointTestResult,
    name = "CointTestResult",
    module = "statoxide.tsa",
    doc = "Frozen cointegration test result handle (`engle_granger_test`, `phillips_ouliaris_test`, `johansen_test`)."
);

define_frozen_mapping_handle!(
    PyCointRegResult,
    name = "CointRegResult",
    module = "statoxide.tsa",
    doc = "Frozen cointegrating regression result handle (`fit_dols`, `fit_fmols`, `fit_ccr`)."
);

define_frozen_mapping_handle!(
    PyArEstimateResult,
    name = "ArEstimateResult",
    module = "statoxide.tsa",
    doc = "Frozen AR/ARMA direct estimator result handle (`yule_walker`, `burg`, `hannan_rissanen_arma`)."
);

define_frozen_mapping_handle!(
    PyDecompResult,
    name = "DecompResult",
    module = "statoxide.tsa",
    doc = "Frozen seasonal decomposition result handle (`classical_decompose`, `stl_decompose`, `mstl_decompose`)."
);

define_frozen_mapping_handle!(
    PyTrendCycleResult,
    name = "TrendCycleResult",
    module = "statoxide.tsa",
    doc = "Frozen macroeconomic trend-cycle filter result handle (`hp_filter`, `cf_filter`, `hamilton_filter`)."
);

define_frozen_mapping_handle!(
    PySpectralResult,
    name = "SpectralResult",
    module = "statoxide.tsa",
    doc = "Frozen power spectral density result handle (`periodogram`, `welch_psd`)."
);

define_frozen_mapping_handle!(
    PyStateSpaceResult,
    name = "StateSpaceResult",
    module = "statoxide.tsa",
    doc = "Frozen state-space filter, smoother, UCM, or dynamic factor model result handle (`kalman_filter`, `kalman_smoother`, `simulation_smoother`, `fit_ucm`, `fit_dfm`)."
);

define_frozen_mapping_handle!(
    PyForecastResult,
    name = "ForecastResult",
    module = "statoxide.tsa",
    doc = "Frozen univariate forecast result handle returned by `seasonal_naive_forecast`."
);

define_frozen_mapping_handle!(
    PyEtsResult,
    name = "EtsResult",
    module = "statoxide.tsa",
    doc = "Frozen exponential smoothing (ETS) model result handle returned by `fit_ets`."
);

define_frozen_mapping_handle!(
    PyThetaResult,
    name = "ThetaResult",
    module = "statoxide.tsa",
    doc = "Frozen Theta forecasting model result handle returned by `fit_theta`."
);

define_frozen_mapping_handle!(
    PyVarOrderResult,
    name = "VarOrderResult",
    module = "statoxide.tsa",
    doc = "Frozen VAR lag-order selection result handle returned by `select_var_order`."
);

define_frozen_mapping_handle!(
    PySvarResult,
    name = "SvarResult",
    module = "statoxide.tsa",
    doc = "Frozen Structural VAR (SVAR) estimation result handle returned by `fit_svar`."
);

define_frozen_mapping_handle!(
    PyVecmResult,
    name = "VecmResult",
    module = "statoxide.tsa",
    doc = "Frozen Vector Error Correction Model (VECM) result handle returned by `fit_vecm`."
);

define_frozen_mapping_handle!(
    PyLocalProjectionsResult,
    name = "LocalProjectionsResult",
    module = "statoxide.tsa",
    doc = "Frozen Local Projections impulse-response result handle returned by `fit_local_projections`."
);

define_frozen_mapping_handle!(
    PyMarkovSwitchingResult,
    name = "MarkovSwitchingResult",
    module = "statoxide.tsa",
    doc = "Frozen Markov regime-switching model result handle returned by `fit_markov_switching`."
);

define_frozen_mapping_handle!(
    PyDccGarchResult,
    name = "DccGarchResult",
    module = "statoxide.tsa",
    doc = "Frozen Dynamic Conditional Correlation (DCC-GARCH) result handle returned by `fit_dcc_garch`."
);

define_frozen_mapping_handle!(
    PyBlockBootstrapCiResult,
    name = "BlockBootstrapCiResult",
    module = "statoxide.tsa",
    doc = "Frozen dependent block-bootstrap mean confidence interval result handle (`stationary_bootstrap_mean_ci`, `circular_block_bootstrap_mean_ci`, `moving_block_bootstrap_mean_ci`)."
);

define_frozen_mapping_handle!(
    PySpaTestResult,
    name = "SpaTestResult",
    module = "statoxide.tsa",
    doc = "Frozen Hansen Superior Predictive Ability (SPA) test result handle returned by `spa_test`."
);

define_frozen_mapping_handle!(
    PyMcsResult,
    name = "McsResult",
    module = "statoxide.tsa",
    doc = "Frozen Model Confidence Set (MCS) result handle returned by `model_confidence_set`."
);

define_frozen_mapping_handle!(
    PyCscvResult,
    name = "CscvResult",
    module = "statoxide.tsa",
    doc = "Frozen Combinatorially Symmetric Cross-Validation (CSCV) overfitting test result handle returned by `cscv_overfitting_test`."
);

define_frozen_mapping_handle!(
    PyHawkesEvalResult,
    name = "HawkesEvalResult",
    module = "statoxide.tsa",
    doc = "Frozen Hawkes log-likelihood and gradient evaluation handle returned by `hawkes_log_likelihood_and_grad`."
);

define_frozen_mapping_handle!(
    PyHawkesSimResult,
    name = "HawkesSimResult",
    module = "statoxide.tsa",
    doc = "Frozen Hawkes process simulation result handle returned by `simulate_hawkes`."
);

// ============================================================================
// 1. Autocorrelation, Diagnostic & Unit-Root / Cointegration Tests
// ============================================================================

/// Compute sample Autocorrelation Function (ACF) with Bartlett standard errors and 95% bands.
#[pyfunction]
#[pyo3(signature = (x, nlags = 20, adjusted = false))]
fn acf(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    nlags: usize,
    adjusted: bool,
) -> PyResult<PyAcfResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res: AcfResult = py
        .detach(|| so_tsa::acf(xs, nlags, adjusted))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("values", vec_f64_to_pyarray1(py, res.values))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, res.std_errors))?;
    out.set_item(
        "conf_int_lower",
        vec_f64_to_pyarray1(py, res.conf_int_lower),
    )?;
    out.set_item(
        "conf_int_upper",
        vec_f64_to_pyarray1(py, res.conf_int_upper),
    )?;
    Ok(PyAcfResult::from_dict(out))
}

/// Compute Partial Autocorrelation Function (PACF) via Yule–Walker / Durbin–Levinson.
#[pyfunction]
#[pyo3(signature = (x, nlags = 20))]
fn pacf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    nlags: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::pacf(xs, nlags))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

/// Compute sample Cross-Correlation Function (CCF) between two equal-length series.
#[pyfunction]
#[pyo3(signature = (x, y, nlags = 20))]
fn ccf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    nlags: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_tsa::ccf(xs, ys, nlags))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

/// Ljung–Box portmanteau white-noise test.
#[pyfunction]
#[pyo3(signature = (x, lags = 10, model_df = 0))]
fn ljung_box_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    lags: usize,
    model_df: usize,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ht = py
        .detach(|| so_tsa::ljung_box_test(xs, lags, model_df))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(ht))
}

/// Box–Pierce portmanteau white-noise test.
#[pyfunction]
#[pyo3(signature = (x, lags = 10, model_df = 0))]
fn box_pierce_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    lags: usize,
    model_df: usize,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ht = py
        .detach(|| so_tsa::box_pierce_test(xs, lags, model_df))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(ht))
}

/// Engle's ARCH-LM heteroskedasticity test on squared residuals.
#[pyfunction]
#[pyo3(signature = (resid, lags = 5))]
fn arch_lm_test(
    py: Python<'_>,
    resid: &Bound<'_, PyAny>,
    lags: usize,
) -> PyResult<PyTsaTestResult> {
    let rh = Array1F64::extract(resid)?;
    let rs = rh.as_slice()?;
    let res: ArchLmResult = py
        .detach(|| so_tsa::arch_lm_test(rs, lags))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("lm_statistic", res.lm_statistic)?;
    out.set_item("lm_p_value", res.lm_p_value)?;
    out.set_item("f_statistic", res.f_statistic)?;
    out.set_item("f_p_value", res.f_p_value)?;
    out.set_item("lags", res.lags)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(PyTsaTestResult::from_dict(out))
}

/// Augmented Dickey–Fuller (ADF) unit-root test with MacKinnon critical values & p-values.
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lag_rule = "aic", max_lags = None, lags = None))]
fn adf_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
) -> PyResult<PyUnitRootTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let tr = parse_adf_trend(trend)?;
    let lr = parse_lag_selection(lag_rule, max_lags, lags)?;
    let res: AdfResult = py
        .detach(|| so_tsa::adf_test(xs, tr, lr))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("used_lags", res.used_lags)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item(
        "critical_values",
        crit_values_to_dict(py, res.critical_values)?,
    )?;
    out.set_item("ic_best", res.ic_best)?;
    out.set_item("trend", adf_trend_str(res.trend))?;
    Ok(PyUnitRootTestResult::from_dict(out))
}

/// Kwiatkowski–Phillips–Schmidt–Shin (KPSS) stationarity test.
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lags = None))]
fn kpss_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    lags: Option<usize>,
) -> PyResult<PyUnitRootTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let tr = parse_kpss_trend(trend)?;
    let res: KpssResult = py
        .detach(|| so_tsa::kpss_test(xs, tr, lags))
        .map_err(so_err_to_py)?;
    let tr_str = match res.trend {
        KpssTrend::Level => "c",
        KpssTrend::Trend => "ct",
    };
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("used_lags", res.used_lags)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item(
        "critical_values",
        kpss_crit_values_to_dict(py, res.critical_values)?,
    )?;
    out.set_item("trend", tr_str)?;
    Ok(PyUnitRootTestResult::from_dict(out))
}

/// Phillips–Perron (1988) nonparametric unit-root test (`Z_t` and `Z_alpha`).
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lags = None))]
fn phillips_perron_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    lags: Option<usize>,
) -> PyResult<PyUnitRootTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let tr = parse_adf_trend(trend)?;
    let res: PhillipsPerronResult = py
        .detach(|| so_tsa::phillips_perron_test(xs, tr, lags))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("z_t", res.z_t)?;
    out.set_item("z_alpha", res.z_alpha)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("used_lags", res.used_lags)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item(
        "critical_values",
        crit_values_to_dict(py, res.critical_values)?,
    )?;
    out.set_item("trend", adf_trend_str(res.trend))?;
    Ok(PyUnitRootTestResult::from_dict(out))
}

/// Elliott–Rothenberg–Stock DF-GLS unit-root test.
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lag_rule = "aic", max_lags = None, lags = None))]
fn df_gls_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
) -> PyResult<PyUnitRootTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let tr = parse_dfgls_trend(trend)?;
    let lr = parse_lag_selection(lag_rule, max_lags, lags)?;
    let res: DfGlsResult = py
        .detach(|| so_tsa::df_gls_test(xs, tr, lr))
        .map_err(so_err_to_py)?;
    let tr_str = match res.trend {
        DfGlsTrend::Const => "c",
        DfGlsTrend::ConstTrend => "ct",
    };
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("used_lags", res.used_lags)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item(
        "critical_values",
        crit_values_to_dict(py, res.critical_values)?,
    )?;
    out.set_item("trend", tr_str)?;
    Ok(PyUnitRootTestResult::from_dict(out))
}

/// Zivot–Andrews (1992) endogenous structural-break unit-root test.
#[pyfunction]
#[pyo3(signature = (x, break_kind = "c", lag_rule = "aic", max_lags = None, lags = None, trim = 0.15))]
fn zivot_andrews_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    break_kind: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
    trim: f64,
) -> PyResult<PyUnitRootTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let bk = parse_za_break(break_kind)?;
    let lr = parse_lag_selection(lag_rule, max_lags, lags)?;
    let res: ZivotAndrewsResult = py
        .detach(|| so_tsa::zivot_andrews_test(xs, bk, lr, trim))
        .map_err(so_err_to_py)?;
    let bk_str = match res.break_kind {
        ZaBreak::Const => "c",
        ZaBreak::Trend => "t",
        ZaBreak::Both => "both",
    };
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("break_index", res.break_index)?;
    out.set_item("used_lags", res.used_lags)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item(
        "critical_values",
        crit_values_to_dict(py, res.critical_values)?,
    )?;
    out.set_item("break_kind", bk_str)?;
    Ok(PyUnitRootTestResult::from_dict(out))
}

/// Lo–MacKinlay (1988) Variance Ratio random-walk test (homoskedastic & heteroskedastic).
#[pyfunction]
#[pyo3(signature = (x, period = 2))]
fn variance_ratio_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    period: usize,
) -> PyResult<PyTsaTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res: VarianceRatioResult = py
        .detach(|| so_tsa::variance_ratio_test(xs, period))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("ratio", res.ratio)?;
    out.set_item("z_homoskedastic", res.z_homoskedastic)?;
    out.set_item("p_homoskedastic", res.p_homoskedastic)?;
    out.set_item("z_heteroskedastic", res.z_heteroskedastic)?;
    out.set_item("p_heteroskedastic", res.p_heteroskedastic)?;
    out.set_item("period", res.period)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(PyTsaTestResult::from_dict(out))
}

/// Engle–Granger two-step residual-based cointegration test.
#[pyfunction]
#[pyo3(signature = (y, x, trend = "c", lag_rule = "aic", max_lags = None, lags = None))]
fn engle_granger_test(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
) -> PyResult<PyCointTestResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let tr = parse_adf_trend(trend)?;
    let lr = parse_lag_selection(lag_rule, max_lags, lags)?;
    let res: EngleGrangerResult = py
        .detach(|| so_tsa::engle_granger_test(ys, xref, tr, lr))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item(
        "critical_values",
        crit_values_to_dict(py, res.critical_values)?,
    )?;
    out.set_item(
        "coint_coefficients",
        vec_f64_to_pyarray1(py, res.coint_coefficients),
    )?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, res.residuals))?;
    out.set_item("used_lags", res.used_lags)?;
    out.set_item("n_vars", res.n_vars)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("trend", adf_trend_str(res.trend))?;
    Ok(PyCointTestResult::from_dict(out))
}

/// Brock–Dechert–Scheinkman–LeBaron (1996) BDS test for i.i.d. independence against linear
/// or nonlinear serial dependence.
#[pyfunction]
#[pyo3(signature = (x, max_dim = 2, epsilon = None, distance = 1.5))]
fn bds_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    max_dim: usize,
    epsilon: Option<f64>,
    distance: f64,
) -> PyResult<PyTsaTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res: BdsResult = py
        .detach(|| so_tsa::bds_test(xs, max_dim, epsilon, distance))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("dimensions", vec_usize_to_pyarray1(py, res.dimensions)?)?;
    out.set_item("statistics", vec_f64_to_pyarray1(py, res.statistics))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, res.p_values))?;
    out.set_item(
        "correlation_integrals",
        vec_f64_to_pyarray1(py, res.correlation_integrals),
    )?;
    out.set_item("epsilon", res.epsilon)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(PyTsaTestResult::from_dict(out))
}

/// Estimate an AR(p) model via the Yule–Walker equations.
#[pyfunction]
#[pyo3(signature = (x, order = 1, adjusted = false, demean = true))]
fn yule_walker(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    order: usize,
    adjusted: bool,
    demean: bool,
) -> PyResult<PyArEstimateResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::yule_walker(xs, order, adjusted, demean))
        .map_err(so_err_to_py)?;
    Ok(PyArEstimateResult::from_dict(ar_estimate_to_dict(py, res)?))
}

/// Estimate a guaranteed-stationary AR(p) model via Burg's maximum-entropy recursion.
#[pyfunction]
#[pyo3(signature = (x, order = 1, demean = true))]
fn burg(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    order: usize,
    demean: bool,
) -> PyResult<PyArEstimateResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::burg(xs, order, demean))
        .map_err(so_err_to_py)?;
    Ok(PyArEstimateResult::from_dict(ar_estimate_to_dict(py, res)?))
}

/// Andrews (1991) AR(1) plug-in automatic HAC bandwidth selection for a 1D or 2D residual array.
#[pyfunction]
#[pyo3(signature = (u, kernel = "bartlett"))]
fn andrews_bandwidth(py: Python<'_>, u: &Bound<'_, PyAny>, kernel: &str) -> PyResult<f64> {
    let uh = extract_design_2d(u)?;
    let uref = uh.as_mat_ref()?;
    let kern = parse_hac_kernel(kernel)?;
    py.detach(|| so_tsa::andrews_bandwidth(uref, kern))
        .map_err(so_err_to_py)
}

/// Phillips–Ouliaris (1990) residual-based cointegration test (`zt` or `za`).
#[pyfunction]
#[pyo3(signature = (y, x, trend = "c", test_type = "zt", lags = None, kernel = "bartlett", bandwidth = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Phillips-Ouliaris cointegration test options including trend, test_type, kernel, and bandwidth/lags"
)]
fn phillips_ouliaris_test(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    test_type: &str,
    lags: Option<f64>,
    kernel: &str,
    bandwidth: Option<f64>,
) -> PyResult<PyCointTestResult> {
    if lags.is_some() && bandwidth.is_some() {
        return Err(PyValueError::new_err(
            "phillips_ouliaris_test accepts either `lags` or `bandwidth`, not both",
        ));
    }
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let tr = parse_coint_trend(trend)?;
    let tt = parse_po_test_type(test_type)?;
    let kern = parse_hac_kernel(kernel)?;
    let bw = bandwidth.or(lags);

    let res: PhillipsOuliarisResult = py
        .detach(|| so_tsa::phillips_ouliaris_test(ys, xref, tr, tt, kern, bw))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item(
        "critical_values",
        crit_values_to_dict(py, res.critical_values)?,
    )?;
    out.set_item("test_type", po_test_type_str(res.test_type))?;
    out.set_item("trend", coint_trend_str(res.trend))?;
    out.set_item("kernel", hac_kernel_label(res.kernel))?;
    out.set_item("bandwidth", res.bandwidth)?;
    out.set_item(
        "coint_coefficients",
        vec_f64_to_pyarray1(py, res.coint_coefficients),
    )?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, res.residuals))?;
    out.set_item("n_vars", res.n_vars)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(PyCointTestResult::from_dict(out))
}

/// Stock & Watson (1993) Dynamic OLS (DOLS) cointegrating regression estimator.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    trend = "c",
    lags = None,
    leads = None,
    kernel = "bartlett",
    bandwidth = None,
    df_adjust = false,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full CointRegConfig surface for Dynamic OLS"
)]
fn fit_dols(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    lags: Option<usize>,
    leads: Option<usize>,
    kernel: &str,
    bandwidth: Option<f64>,
    df_adjust: bool,
    alpha: f64,
) -> PyResult<PyCointRegResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let cfg = CointRegConfig {
        trend: parse_coint_trend(trend)?,
        kernel: parse_hac_kernel(kernel)?,
        bandwidth,
        lags,
        leads,
        df_adjust,
        alpha,
    };
    let fit = py
        .detach(|| so_tsa::fit_dols(ys, xref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCointRegResult::from_dict(coint_reg_fit_to_dict(py, fit)?))
}

/// Phillips & Hansen (1990) Fully Modified OLS (FMOLS) cointegrating regression estimator.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    trend = "c",
    kernel = "bartlett",
    bandwidth = None,
    df_adjust = false,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full CointRegConfig surface for Fully Modified OLS"
)]
fn fit_fmols(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    kernel: &str,
    bandwidth: Option<f64>,
    df_adjust: bool,
    alpha: f64,
) -> PyResult<PyCointRegResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let cfg = CointRegConfig {
        trend: parse_coint_trend(trend)?,
        kernel: parse_hac_kernel(kernel)?,
        bandwidth,
        lags: None,
        leads: None,
        df_adjust,
        alpha,
    };
    let fit = py
        .detach(|| so_tsa::fit_fmols(ys, xref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCointRegResult::from_dict(coint_reg_fit_to_dict(py, fit)?))
}

/// Park (1992) Canonical Cointegrating Regression (CCR) estimator.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    trend = "c",
    kernel = "bartlett",
    bandwidth = None,
    df_adjust = false,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full CointRegConfig surface for Canonical Cointegrating Regression"
)]
fn fit_ccr(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    trend: &str,
    kernel: &str,
    bandwidth: Option<f64>,
    df_adjust: bool,
    alpha: f64,
) -> PyResult<PyCointRegResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let cfg = CointRegConfig {
        trend: parse_coint_trend(trend)?,
        kernel: parse_hac_kernel(kernel)?,
        bandwidth,
        lags: None,
        leads: None,
        df_adjust,
        alpha,
    };
    let fit = py
        .detach(|| so_tsa::fit_ccr(ys, xref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCointRegResult::from_dict(coint_reg_fit_to_dict(py, fit)?))
}

// ============================================================================
// 2. Decomposition, Macroeconomic Filters & Spectral Density
// ============================================================================

/// Classical centered moving-average seasonal decomposition (additive or multiplicative).
#[pyfunction]
#[pyo3(signature = (x, period, kind = "additive"))]
fn classical_decompose(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    period: usize,
    kind: &str,
) -> PyResult<PyDecompResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let dk = parse_decompose_kind(kind)?;
    let res = py
        .detach(|| so_tsa::classical_decompose(xs, period, dk))
        .map_err(so_err_to_py)?;
    Ok(PyDecompResult::from_dict(decompose_to_dict(py, res)?))
}

/// Cleveland et al. (1990) STL (Seasonal-Trend decomposition using LOESS).
#[pyfunction]
#[pyo3(signature = (
    x,
    period,
    seasonal = 7,
    trend = None,
    low_pass = None,
    seasonal_deg = 1,
    trend_deg = 1,
    low_pass_deg = 1,
    robust = true,
    inner_iter = None,
    outer_iter = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full StlConfig smoothing parameters"
)]
fn stl_decompose(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    period: usize,
    seasonal: usize,
    trend: Option<usize>,
    low_pass: Option<usize>,
    seasonal_deg: usize,
    trend_deg: usize,
    low_pass_deg: usize,
    robust: bool,
    inner_iter: Option<usize>,
    outer_iter: Option<usize>,
) -> PyResult<PyDecompResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let cfg = StlConfig {
        period,
        seasonal,
        trend,
        low_pass,
        seasonal_deg,
        trend_deg,
        low_pass_deg,
        robust,
        inner_iter,
        outer_iter,
    };
    let res = py
        .detach(|| so_tsa::stl_decompose(xs, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDecompResult::from_dict(decompose_to_dict(py, res)?))
}

/// Multiple-Seasonal STL (MSTL) decomposition for multi-period time series.
#[pyfunction]
#[pyo3(signature = (x, periods, iterate = 2, robust = true, seasonal = 7))]
fn mstl_decompose(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    periods: &Bound<'_, PyAny>,
    iterate: usize,
    robust: bool,
    seasonal: usize,
) -> PyResult<PyDecompResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ps = extract_usize_vec(periods)?;
    let cfg = MstlConfig {
        iterate,
        robust,
        seasonal,
    };
    let res: MstlResult = py
        .detach(|| so_tsa::mstl_decompose(xs, &ps, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("periods", vec_usize_to_pyarray1(py, res.periods)?)?;
    out.set_item("trend", vec_f64_to_pyarray1(py, res.trend))?;
    out.set_item("seasonals", vec_vec_f64_to_pyarray2(py, &res.seasonals)?)?;
    out.set_item("resid", vec_f64_to_pyarray1(py, res.resid))?;
    Ok(PyDecompResult::from_dict(out))
}

/// Exact banded O(T) Hodrick–Prescott (1997) trend-cycle filter.
#[pyfunction]
#[pyo3(signature = (x, lam = 1600.0))]
fn hp_filter(py: Python<'_>, x: &Bound<'_, PyAny>, lam: f64) -> PyResult<PyTrendCycleResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::hp_filter(xs, lam))
        .map_err(so_err_to_py)?;
    Ok(PyTrendCycleResult::from_dict(trend_cycle_to_dict(py, res)?))
}

/// Baxter–King (1999) fixed-length symmetric band-pass filter.
#[pyfunction]
#[pyo3(signature = (x, low = 6.0, high = 32.0, k = 12))]
fn bk_filter<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    low: f64,
    high: f64,
    k: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::bk_filter(xs, low, high, k))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

/// Christiano–Fitzgerald (2003) asymmetric random-walk band-pass filter.
#[pyfunction]
#[pyo3(signature = (x, low = 6.0, high = 32.0, drift = true))]
fn cf_filter(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    low: f64,
    high: f64,
    drift: bool,
) -> PyResult<PyTrendCycleResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::cf_filter(xs, low, high, drift))
        .map_err(so_err_to_py)?;
    Ok(PyTrendCycleResult::from_dict(trend_cycle_to_dict(py, res)?))
}

/// Hamilton (2018) OLS regression trend-cycle filter.
#[pyfunction]
#[pyo3(signature = (x, h = 8, p = 4))]
fn hamilton_filter(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    h: usize,
    p: usize,
) -> PyResult<PyTrendCycleResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res: HamiltonFilterResult = py
        .detach(|| so_tsa::hamilton_filter(xs, h, p))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("trend", vec_f64_to_pyarray1(py, res.trend))?;
    out.set_item("cycle", vec_f64_to_pyarray1(py, res.cycle))?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, res.coefficients))?;
    out.set_item("start_index", res.start_index)?;
    Ok(PyTrendCycleResult::from_dict(out))
}

/// One-sided FFT periodogram power spectral density.
#[pyfunction]
fn periodogram(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PySpectralResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::periodogram(xs))
        .map_err(so_err_to_py)?;
    Ok(PySpectralResult::from_dict(spectral_to_dict(py, res)?))
}

/// Welch overlapped Hann-windowed power spectral density estimate.
#[pyfunction]
#[pyo3(signature = (x, nperseg = 256, noverlap = 128))]
fn welch_psd(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    nperseg: usize,
    noverlap: usize,
) -> PyResult<PySpectralResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::welch_psd(xs, nperseg, noverlap))
        .map_err(so_err_to_py)?;
    Ok(PySpectralResult::from_dict(spectral_to_dict(py, res)?))
}

// ============================================================================
// 3. State-Space Kalman Filter / Smoother, UCM & Dynamic Factor Model
// ============================================================================

/// Exact Joseph-form linear Gaussian Kalman filter with missing-observation (`NaN`) support.
#[pyfunction]
#[pyo3(signature = (
    y,
    z,
    t,
    r,
    q,
    h,
    d = None,
    c = None,
    init = "diffuse",
    init_mean = None,
    init_cov = None,
    diffuse_kappa = 1e6,
    forecast_steps = 0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "maps complete StateSpaceSpec matrices, intercepts, and initialization options"
)]
fn kalman_filter(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    r: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    d: Option<&Bound<'_, PyAny>>,
    c: Option<&Bound<'_, PyAny>>,
    init: &str,
    init_mean: Option<&Bound<'_, PyAny>>,
    init_cov: Option<&Bound<'_, PyAny>>,
    diffuse_kappa: f64,
    forecast_steps: usize,
) -> PyResult<PyStateSpaceResult> {
    let yh = extract_design_2d(y)?;
    let yref = yh.as_mat_ref()?;
    let spec = extract_state_space_spec(
        z,
        t,
        r,
        q,
        h,
        d,
        c,
        init,
        init_mean,
        init_cov,
        diffuse_kappa,
    )?;
    let (res, fc) = py
        .detach(
            || -> so_core::SoResult<(KalmanFilterResult, Option<StateSpaceForecast>)> {
                let kf = so_tsa::kalman_filter(yref, &spec)?;
                let fc = if forecast_steps > 0 {
                    Some(kf.forecast(&spec, forecast_steps)?)
                } else {
                    None
                };
                Ok((kf, fc))
            },
        )
        .map_err(so_err_to_py)?;
    Ok(PyStateSpaceResult::from_dict(kalman_filter_to_dict(
        py, res, fc,
    )?))
}

/// Exact Durbin–Koopman backward state & disturbance smoother.
#[pyfunction]
#[pyo3(signature = (
    y,
    z,
    t,
    r,
    q,
    h,
    d = None,
    c = None,
    init = "diffuse",
    init_mean = None,
    init_cov = None,
    diffuse_kappa = 1e6,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "maps complete StateSpaceSpec matrices, intercepts, and initialization options"
)]
fn kalman_smoother(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    r: &Bound<'_, PyAny>,
    q: &Bound<'_, PyAny>,
    h: &Bound<'_, PyAny>,
    d: Option<&Bound<'_, PyAny>>,
    c: Option<&Bound<'_, PyAny>>,
    init: &str,
    init_mean: Option<&Bound<'_, PyAny>>,
    init_cov: Option<&Bound<'_, PyAny>>,
    diffuse_kappa: f64,
) -> PyResult<PyStateSpaceResult> {
    let yh = extract_design_2d(y)?;
    let yref = yh.as_mat_ref()?;
    let spec = extract_state_space_spec(
        z,
        t,
        r,
        q,
        h,
        d,
        c,
        init,
        init_mean,
        init_cov,
        diffuse_kappa,
    )?;
    let res: KalmanSmootherResult = py
        .detach(|| so_tsa::kalman_smoother(yref, &spec))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("filter", kalman_filter_to_dict(py, res.filter, None)?)?;
    out.set_item(
        "smoothed_states",
        vec_vec_f64_to_pyarray2(py, &res.smoothed_states)?,
    )?;
    out.set_item(
        "smoothed_covs",
        vec_mat_to_pyarray3(py, &res.smoothed_covs)?,
    )?;
    out.set_item(
        "smoothed_state_disturbances",
        vec_vec_f64_to_pyarray2(py, &res.smoothed_state_disturbances)?,
    )?;
    out.set_item(
        "smoothed_obs_disturbances",
        vec_vec_f64_to_pyarray2(py, &res.smoothed_obs_disturbances)?,
    )?;
    out.set_item("lag_one_covs", vec_mat_to_pyarray3(py, &res.lag_one_covs)?)?;
    Ok(PyStateSpaceResult::from_dict(out))
}

/// Durbin & Koopman (2002) exact Gaussian state-space posterior simulation smoother.
#[pyfunction]
#[pyo3(signature = (
    y,
    z,
    t_mat,
    r_mat,
    q_mat,
    h_mat,
    init = "diffuse",
    init_mean = None,
    init_cov = None,
    c = None,
    d = None,
    n_draws = 1,
    seed = 42,
    diffuse_kappa = 1e6,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "maps complete StateSpaceSpec matrices, initialization, intercepts, and posterior draw count"
)]
fn simulation_smoother(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    t_mat: &Bound<'_, PyAny>,
    r_mat: &Bound<'_, PyAny>,
    q_mat: &Bound<'_, PyAny>,
    h_mat: &Bound<'_, PyAny>,
    init: &str,
    init_mean: Option<&Bound<'_, PyAny>>,
    init_cov: Option<&Bound<'_, PyAny>>,
    c: Option<&Bound<'_, PyAny>>,
    d: Option<&Bound<'_, PyAny>>,
    n_draws: usize,
    seed: u64,
    diffuse_kappa: f64,
) -> PyResult<PyStateSpaceResult> {
    if n_draws == 0 {
        return Err(PyValueError::new_err(
            "simulation_smoother requires n_draws >= 1",
        ));
    }
    let yh = extract_design_2d(y)?;
    let yref = yh.as_mat_ref()?;
    let spec = extract_state_space_spec(
        z,
        t_mat,
        r_mat,
        q_mat,
        h_mat,
        d,
        c,
        init,
        init_mean,
        init_cov,
        diffuse_kappa,
    )?;
    let draws: Vec<Vec<Vec<f64>>> = py
        .detach(|| -> so_core::SoResult<_> {
            let mut rng = SoRng::seed(seed);
            let mut out_draws = Vec::with_capacity(n_draws);
            for _ in 0..n_draws {
                out_draws.push(so_tsa::simulation_smoother(yref, &spec, &mut rng)?);
            }
            Ok(out_draws)
        })
        .map_err(so_err_to_py)?;

    let t_len = draws.first().map_or(0, Vec::len);
    let m_dim = draws.first().and_then(|tr| tr.first()).map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(n_draws * t_len * m_dim);
    for traj in &draws {
        for row in traj {
            flat.extend_from_slice(row);
        }
    }
    let draws_arr = PyArray1::from_vec(py, flat).reshape([n_draws, t_len, m_dim])?;
    let out = PyDict::new(py);
    out.set_item("draws", draws_arr)?;
    out.set_item("n_draws", n_draws)?;
    out.set_item("n_obs", t_len)?;
    out.set_item("state_dim", m_dim)?;
    Ok(PyStateSpaceResult::from_dict(out))
}

/// Fit Structural Time Series / Unobserved Components Model (UCM) via Kalman MLE.
#[pyfunction]
#[pyo3(signature = (y, level = "local_linear_trend", seasonal = None, cycle = false, max_iter = 200, forecast_steps = 0))]
fn fit_ucm(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    level: &str,
    seasonal: Option<usize>,
    cycle: bool,
    max_iter: usize,
    forecast_steps: usize,
) -> PyResult<PyStateSpaceResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let cfg = UcConfig {
        level: parse_uc_level(level)?,
        seasonal,
        cycle,
        max_iter,
    };
    let (fit, fc) = py
        .detach(
            || -> so_core::SoResult<(UcFit, Option<StateSpaceForecast>)> {
                let f = UnobservedComponentsModel::fit(ys, &cfg)?;
                let fc = if forecast_steps > 0 {
                    Some(f.forecast(forecast_steps)?)
                } else {
                    None
                };
                Ok((f, fc))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("level", vec_f64_to_pyarray1(py, fit.level))?;
    match fit.trend {
        Some(v) => out.set_item("trend", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("trend", py.None())?,
    }
    match fit.seasonal {
        Some(v) => out.set_item("seasonal", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("seasonal", py.None())?,
    }
    match fit.cycle {
        Some(v) => out.set_item("cycle", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("cycle", py.None())?,
    }
    out.set_item("irregular", vec_f64_to_pyarray1(py, fit.irregular))?;
    out.set_item("sigma2_irregular", fit.sigma2_irregular)?;
    out.set_item("sigma2_level", fit.sigma2_level)?;
    out.set_item("sigma2_trend", fit.sigma2_trend)?;
    out.set_item("sigma2_seasonal", fit.sigma2_seasonal)?;
    out.set_item("sigma2_cycle", fit.sigma2_cycle)?;
    out.set_item("cycle_params", fit.cycle_params)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    match fc {
        Some(f) => out.set_item("forecast", ss_forecast_to_dict(py, f)?)?,
        None => out.set_item("forecast", py.None())?,
    }
    Ok(PyStateSpaceResult::from_dict(out))
}

/// Fit Dynamic Factor Model (DFM) via Shumway–Stoffer EM + Durbin–Koopman smoother.
#[pyfunction]
#[pyo3(signature = (y, n_factors = 1, factor_order = 1, max_iter = 100, tol = 1e-6))]
fn fit_dfm(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    n_factors: usize,
    factor_order: usize,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyStateSpaceResult> {
    let yh = Array2F64::extract(y)?;
    let yref = yh.as_mat_ref()?;
    let cfg = DfmConfig {
        n_factors,
        factor_order,
        max_iter,
        tol,
    };
    let fit: DfmFit = py
        .detach(|| DynamicFactorModel::fit(yref, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("loadings", mat_to_pyarray2(py, fit.loadings.as_ref())?)?;
    out.set_item("factor_ar", vec_mat_to_pyarray3(py, &fit.factor_ar)?)?;
    out.set_item("factor_cov", mat_to_pyarray2(py, fit.factor_cov.as_ref())?)?;
    out.set_item("obs_noise_var", vec_f64_to_pyarray1(py, fit.obs_noise_var))?;
    out.set_item("means", vec_f64_to_pyarray1(py, fit.means))?;
    out.set_item(
        "smoothed_factors",
        mat_to_pyarray2(py, fit.smoothed_factors.as_ref())?,
    )?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    Ok(PyStateSpaceResult::from_dict(out))
}

// ============================================================================
// 4. ARIMA / SARIMAX, Auto-ARIMA, ETS & Theta Forecasting
// ============================================================================

/// Fit ARIMA / SARIMAX via exact state-space Kalman MLE with optional multi-step forecast.
#[pyfunction]
#[pyo3(signature = (
    y,
    order = (1, 0, 0),
    seasonal_order = (0, 0, 0, 0),
    exog = None,
    include_constant = None,
    enforce_stationarity = true,
    max_iter = 250,
    compute_se = true,
    forecast_steps = 0,
    exog_future = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches complete ARIMA/SARIMAX + forecast surface"
)]
fn fit_arima(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_tuple3_no_bool_py)] order: (usize, usize, usize),
    #[pyo3(from_py_with = extract_usize_tuple4_no_bool_py)] seasonal_order: (
        usize,
        usize,
        usize,
        usize,
    ),
    exog: Option<&Bound<'_, PyAny>>,
    include_constant: Option<bool>,
    enforce_stationarity: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    compute_se: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] forecast_steps: usize,
    exog_future: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyArimaResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let exog_h = match exog {
        Some(e) => Some(extract_design_2d(e)?),
        None => None,
    };
    let exog_ref = match exog_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let exog_fut_h = match exog_future {
        Some(e) => Some(extract_design_2d(e)?),
        None => None,
    };
    let exog_fut_ref = match exog_fut_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let ord = ArimaOrder {
        p: order.0,
        d: order.1,
        q: order.2,
    };
    let sord = SeasonalOrder {
        p: seasonal_order.0,
        d: seasonal_order.1,
        q: seasonal_order.2,
        period: seasonal_order.3,
    };
    let cfg = ArimaConfig {
        include_constant,
        enforce_stationarity,
        max_iter,
        compute_se,
    };
    let (fit, forecast_cached) = py
        .detach(
            || -> so_core::SoResult<(ArimaFit, Option<ForecastResult>)> {
                let f = ArimaModel::fit(ys, ord, sord, exog_ref, &cfg)?;
                let fc = if forecast_steps > 0 {
                    Some(f.forecast(forecast_steps, exog_fut_ref, alpha)?)
                } else {
                    None
                };
                Ok((f, fc))
            },
        )
        .map_err(so_err_to_py)?;
    Ok(PyArimaResult {
        fit,
        forecast_cached,
    })
}

/// Schur–Cohn / step-down Levinson–Durbin stationarity criterion for an AR($p$) lag
/// polynomial $\Phi(z) = 1 - \sum_{k=1}^p \phi_k z^k$.
#[pyfunction]
#[pyo3(signature = (phi,))]
fn is_ar_stationary(py: Python<'_>, phi: &Bound<'_, PyAny>) -> PyResult<bool> {
    let ph = Array1F64::extract(phi)?;
    let ps = ph.as_slice()?;
    Ok(py.detach(|| so_tsa::is_ar_stationary(ps)))
}

/// Fast two-stage Hannan–Rissanen (1982) ARMA($p, q$) estimator via sequential pivoted QR.
#[pyfunction]
#[pyo3(signature = (y, p = 1, q = 1, enforce_stability = true))]
fn hannan_rissanen_arma(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    p: usize,
    q: usize,
    enforce_stability: bool,
) -> PyResult<PyArEstimateResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let fit: HannanRissanenFit = py
        .detach(|| so_tsa::hannan_rissanen_arma(ys, p, q, enforce_stability))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("ar", vec_f64_to_pyarray1(py, fit.ar))?;
    out.set_item("ma", vec_f64_to_pyarray1(py, fit.ma))?;
    out.set_item("intercept", fit.intercept)?;
    out.set_item("sigma2", fit.sigma2)?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    Ok(PyArEstimateResult::from_dict(out))
}

/// Hyndman–Khandakar (2008) stepwise automatic ARIMA / SARIMA order selection & fitting.
#[pyfunction]
#[pyo3(signature = (
    y,
    max_p = 5,
    max_d = 2,
    max_q = 5,
    d = None,
    period = 0,
    max_sp = 2,
    max_sd = 1,
    max_sq = 2,
    sd = None,
    criterion = "aicc",
    max_models = 40,
    forecast_steps = 0,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches AutoArimaConfig stepwise search surface"
)]
fn fit_auto_arima(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_p: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_d: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_q: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] d: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] period: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_sp: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_sd: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_sq: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] sd: Option<usize>,
    criterion: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_models: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] forecast_steps: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyArimaResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let cfg = AutoArimaConfig {
        max_p,
        max_d,
        max_q,
        d,
        period,
        max_sp,
        max_sd,
        max_sq,
        sd,
        criterion: parse_auto_arima_criterion(criterion)?,
        max_models,
    };
    let (fit, forecast_cached) = py
        .detach(
            || -> so_core::SoResult<(ArimaFit, Option<ForecastResult>)> {
                let f = AutoArima::fit(ys, &cfg)?;
                let fc = if forecast_steps > 0 {
                    Some(f.forecast(forecast_steps, None, alpha)?)
                } else {
                    None
                };
                Ok((f, fc))
            },
        )
        .map_err(so_err_to_py)?;
    Ok(PyArimaResult {
        fit,
        forecast_cached,
    })
}

/// Fit Innovations State-Space Exponential Smoothing (ETS) with optional multi-step forecast.
#[pyfunction]
#[pyo3(signature = (
    y,
    error = "additive",
    trend = "none",
    seasonal = "none",
    period = None,
    max_iter = 250,
    forecast_steps = 0,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches EtsSpec + EtsConfig + forecast surface"
)]
fn fit_ets(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    error: &str,
    trend: &str,
    seasonal: &str,
    period: Option<usize>,
    max_iter: usize,
    forecast_steps: usize,
    alpha: f64,
) -> PyResult<PyEtsResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let spec = parse_ets_spec(error, trend, seasonal, period)?;
    let cfg = EtsConfig { max_iter };
    let (fit, fc) = py
        .detach(|| -> so_core::SoResult<(EtsFit, Option<ForecastResult>)> {
            let f = EtsModel::fit(ys, spec, &cfg)?;
            let fc = if forecast_steps > 0 {
                Some(f.forecast(forecast_steps, alpha)?)
            } else {
                None
            };
            Ok((f, fc))
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("alpha", fit.alpha)?;
    out.set_item("beta", fit.beta)?;
    out.set_item("gamma", fit.gamma)?;
    out.set_item("phi", fit.phi)?;
    out.set_item("sigma2", fit.sigma2)?;
    out.set_item("init_level", fit.init_level)?;
    out.set_item("init_trend", fit.init_trend)?;
    match fit.init_seasonal {
        Some(v) => out.set_item("init_seasonal", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("init_seasonal", py.None())?,
    }
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("final_level", fit.final_level)?;
    out.set_item("final_trend", fit.final_trend)?;
    out.set_item(
        "final_seasonal",
        vec_f64_to_pyarray1(py, fit.final_seasonal),
    )?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("aicc", fit.aicc)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("n_obs", fit.n_obs)?;
    match fc {
        Some(f) => out.set_item("forecast", forecast_result_to_dict(py, f)?)?,
        None => out.set_item("forecast", py.None())?,
    }
    Ok(PyEtsResult::from_dict(out))
}

/// Fit Assimakopoulos–Nikolopoulos (2000) Theta forecasting model (with optional seasonal adjustment).
#[pyfunction]
#[pyo3(signature = (y, period = 1, forecast_steps = 0, alpha = 0.05))]
fn fit_theta(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    period: usize,
    forecast_steps: usize,
    alpha: f64,
) -> PyResult<PyThetaResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let (fit, fc) = py
        .detach(
            || -> so_core::SoResult<(ThetaFit, Option<ForecastResult>)> {
                let f = ThetaModel::fit(ys, period)?;
                let fc = if forecast_steps > 0 {
                    Some(f.forecast(forecast_steps, alpha)?)
                } else {
                    None
                };
                Ok((f, fc))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("alpha", fit.alpha)?;
    out.set_item("b0", fit.b0)?;
    out.set_item("final_level", fit.final_level)?;
    out.set_item("sigma2", fit.sigma2)?;
    out.set_item("period", fit.period)?;
    out.set_item(
        "seasonal_cycle",
        vec_f64_to_pyarray1(py, fit.seasonal_cycle),
    )?;
    out.set_item("multiplicative_seasonal", fit.multiplicative_seasonal)?;
    out.set_item("n_obs", fit.n_obs)?;
    match fc {
        Some(f) => out.set_item("forecast", forecast_result_to_dict(py, f)?)?,
        None => out.set_item("forecast", py.None())?,
    }
    Ok(PyThetaResult::from_dict(out))
}

// ============================================================================
// 5. VAR, SVAR, Johansen Cointegration, VECM & Local Projections
// ============================================================================

/// Fit reduced-form VAR(p) with optional forecasts, IRF/OIRF (with bootstrap CIs), FEVD,
/// and Granger causality tests.
#[pyfunction]
#[pyo3(signature = (
    y,
    lags = 1,
    trend = "c",
    forecast_steps = 0,
    irf_steps = 0,
    fevd_steps = 0,
    irf_boot = 0,
    irf_alpha = 0.05,
    irf_seed = 42,
    granger_pairs = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "exposes VAR estimation together with forecast, IRF/OIRF, FEVD, and Granger tests"
)]
fn fit_var(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] lags: usize,
    trend: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] forecast_steps: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] irf_steps: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] fevd_steps: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] irf_boot: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] irf_alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] irf_seed: u64,
    granger_pairs: Option<Vec<(Vec<usize>, Vec<usize>)>>,
) -> PyResult<PyVarResult> {
    let yh = Array2F64::extract(y)?;
    let yref = yh.as_mat_ref()?;
    let tr = parse_var_trend(trend)?;
    let boot_cfg = if irf_boot > 0 {
        Some(IrfBootstrapConfig {
            n_boot: irf_boot,
            alpha: irf_alpha,
            seed: irf_seed,
        })
    } else {
        None
    };

    type VarBundle = (
        VarFit,
        Option<VarForecast>,
        Option<IrfResult>,
        Option<IrfResult>,
        Option<Vec<Mat<f64>>>,
        Option<Vec<GrangerEntry>>,
    );
    let (fit, forecast_cached, irf_cached, oirf_cached, fevd_cached, granger_cached): VarBundle =
        py.detach(|| -> so_core::SoResult<VarBundle> {
            let f = VarModel::fit(yref, lags, tr)?;
            let fc = if forecast_steps > 0 {
                Some(f.forecast(forecast_steps)?)
            } else {
                None
            };
            let irf = if irf_steps > 0 {
                Some(f.irf(irf_steps, boot_cfg)?)
            } else {
                None
            };
            let oirf = if irf_steps > 0 {
                Some(f.oirf(irf_steps, boot_cfg)?)
            } else {
                None
            };
            let fevd = if fevd_steps > 0 {
                Some(f.fevd(fevd_steps)?)
            } else {
                None
            };
            let granger = match granger_pairs {
                Some(pairs) => {
                    let mut out_g = Vec::with_capacity(pairs.len());
                    for (caused, causing) in pairs {
                        let gres = f.granger_causality_test(&caused, &causing)?;
                        out_g.push((caused, causing, gres));
                    }
                    Some(out_g)
                }
                None => None,
            };
            Ok((f, fc, irf, oirf, fevd, granger))
        })
        .map_err(so_err_to_py)?;

    Ok(PyVarResult {
        fit,
        forecast_cached,
        irf_cached,
        oirf_cached,
        fevd_cached,
        granger_cached,
    })
}

/// Select VAR lag order over `1..=max_lags` using AIC, BIC, HQIC, and FPE on a common sample.
#[pyfunction]
#[pyo3(signature = (y, max_lags = 8, trend = "c"))]
fn select_var_order(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    max_lags: usize,
    trend: &str,
) -> PyResult<PyVarOrderResult> {
    let yh = Array2F64::extract(y)?;
    let yref = yh.as_mat_ref()?;
    let tr = parse_var_trend(trend)?;
    let res: VarOrderSelection = py
        .detach(|| so_tsa::select_var_order(yref, max_lags, tr))
        .map_err(so_err_to_py)?;
    let scores = PyList::empty(py);
    for s in res.scores {
        let d = PyDict::new(py);
        d.set_item("lag", s.lag)?;
        d.set_item("aic", s.aic)?;
        d.set_item("bic", s.bic)?;
        d.set_item("hqic", s.hqic)?;
        d.set_item("fpe", s.fpe)?;
        scores.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("scores", scores)?;
    out.set_item("best_aic", res.best_aic)?;
    out.set_item("best_bic", res.best_bic)?;
    out.set_item("best_hqic", res.best_hqic)?;
    out.set_item("best_fpe", res.best_fpe)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(PyVarOrderResult::from_dict(out))
}

/// Fit Structural VAR (Cholesky, AB-Model constraints, or Blanchard–Quah long-run identification).
#[pyfunction]
#[pyo3(signature = (
    y,
    lags = 1,
    trend = "c",
    ident = "cholesky",
    a_mask = None,
    b_mask = None,
    irf_steps = 0,
    fevd_steps = 0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SvarModel::fit + structural IRF/FEVD options"
)]
fn fit_svar(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    lags: usize,
    trend: &str,
    ident: &str,
    a_mask: Option<&Bound<'_, PyAny>>,
    b_mask: Option<&Bound<'_, PyAny>>,
    irf_steps: usize,
    fevd_steps: usize,
) -> PyResult<PySvarResult> {
    let yh = Array2F64::extract(y)?;
    let yref = yh.as_mat_ref()?;
    let tr = parse_var_trend(trend)?;
    let svar_ident = match ident.to_ascii_lowercase().as_str() {
        "cholesky" | "chol" | "recursive" => SvarIdent::Cholesky,
        "blanchard_quah" | "blanchard-quah" | "bq" | "long_run" => SvarIdent::BlanchardQuah,
        "ab" | "ab_model" | "ab-model" => {
            let am = a_mask.ok_or_else(|| {
                PyValueError::new_err("ident='ab' requires `a_mask` to be provided")
            })?;
            let bm = b_mask.ok_or_else(|| {
                PyValueError::new_err("ident='ab' requires `b_mask` to be provided")
            })?;
            SvarIdent::ABModel {
                a_mask: extract_opt_mask_2d(am)?,
                b_mask: extract_opt_mask_2d(bm)?,
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid SVAR ident `{other}` (expected 'cholesky', 'ab', or 'blanchard_quah')"
            )));
        }
    };
    type SvarBundle = (SvarFit, Option<Vec<Mat<f64>>>, Option<Vec<Mat<f64>>>);
    let (fit, irf, fevd): SvarBundle = py
        .detach(|| -> so_core::SoResult<SvarBundle> {
            let f = SvarModel::fit(yref, lags, tr, svar_ident)?;
            let irf = if irf_steps > 0 {
                Some(f.irf(irf_steps)?)
            } else {
                None
            };
            let fevd = if fevd_steps > 0 {
                Some(f.fevd(fevd_steps)?)
            } else {
                None
            };
            Ok((f, irf, fevd))
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item(
        "var_fit",
        var_fit_to_dict(py, &fit.var_fit, None, None, None, None, None)?,
    )?;
    out.set_item("a_mat", mat_to_pyarray2(py, fit.a_mat.as_ref())?)?;
    out.set_item("b_mat", mat_to_pyarray2(py, fit.b_mat.as_ref())?)?;
    out.set_item("impact_mat", mat_to_pyarray2(py, fit.impact_mat.as_ref())?)?;
    match fit.long_run_mat {
        Some(rows) => out.set_item("long_run_mat", vec_vec_f64_to_pyarray2(py, &rows)?)?,
        None => out.set_item("long_run_mat", py.None())?,
    }
    out.set_item("log_likelihood", fit.log_likelihood)?;
    match irf {
        Some(mats) => out.set_item("irf", vec_mat_to_pyarray3(py, &mats)?)?,
        None => out.set_item("irf", py.None())?,
    }
    match fevd {
        Some(mats) => out.set_item("fevd", vec_mat_to_pyarray3(py, &mats)?)?,
        None => out.set_item("fevd", py.None())?,
    }
    Ok(PySvarResult::from_dict(out))
}

/// Johansen (1991, 1995) reduced-rank cointegration trace & max-eigenvalue test.
#[pyfunction]
#[pyo3(signature = (y, lags = 1, det_order = "const"))]
fn johansen_test(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    lags: usize,
    det_order: &str,
) -> PyResult<PyCointTestResult> {
    let yh = Array2F64::extract(y)?;
    let yref = yh.as_mat_ref()?;
    let det = parse_johansen_det(det_order)?;
    let res: JohansenResult = py
        .detach(|| so_tsa::johansen_test(yref, lags, det))
        .map_err(so_err_to_py)?;
    let trace_crit_rows: Vec<Vec<f64>> = res.trace_crit.iter().map(|r| r.to_vec()).collect();
    let max_eig_crit_rows: Vec<Vec<f64>> = res.max_eig_crit.iter().map(|r| r.to_vec()).collect();
    let out = PyDict::new(py);
    out.set_item("eigenvalues", vec_f64_to_pyarray1(py, res.eigenvalues))?;
    out.set_item(
        "eigenvectors",
        mat_to_pyarray2(py, res.eigenvectors.as_ref())?,
    )?;
    out.set_item("trace_stats", vec_f64_to_pyarray1(py, res.trace_stats))?;
    out.set_item("trace_crit", vec_vec_f64_to_pyarray2(py, &trace_crit_rows)?)?;
    out.set_item("max_eig_stats", vec_f64_to_pyarray1(py, res.max_eig_stats))?;
    out.set_item(
        "max_eig_crit",
        vec_vec_f64_to_pyarray2(py, &max_eig_crit_rows)?,
    )?;
    out.set_item("n_vars", res.n_vars)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("lags", res.lags)?;
    Ok(PyCointTestResult::from_dict(out))
}

/// Fit Vector Error Correction Model (VECM) via Johansen reduced-rank MLE.
#[pyfunction]
#[pyo3(signature = (y, lags = 1, coint_rank = 1, det_order = "const", forecast_steps = 0))]
fn fit_vecm(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    lags: usize,
    coint_rank: usize,
    det_order: &str,
    forecast_steps: usize,
) -> PyResult<PyVecmResult> {
    let yh = Array2F64::extract(y)?;
    let yref = yh.as_mat_ref()?;
    let det = parse_johansen_det(det_order)?;
    let (fit, fc) = py
        .detach(|| -> so_core::SoResult<(VecmFit, Option<Mat<f64>>)> {
            let f = VecmModel::fit(yref, lags, coint_rank, det)?;
            let fc = if forecast_steps > 0 {
                Some(f.forecast(forecast_steps)?)
            } else {
                None
            };
            Ok((f, fc))
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("alpha", mat_to_pyarray2(py, fit.alpha.as_ref())?)?;
    out.set_item("beta", mat_to_pyarray2(py, fit.beta.as_ref())?)?;
    out.set_item("pi_mat", mat_to_pyarray2(py, fit.pi_mat.as_ref())?)?;
    out.set_item("gamma", vec_mat_to_pyarray3(py, &fit.gamma)?)?;
    out.set_item("det_coefs", mat_to_pyarray2(py, fit.det_coefs.as_ref())?)?;
    out.set_item("sigma", mat_to_pyarray2(py, fit.sigma.as_ref())?)?;
    out.set_item("residuals", mat_to_pyarray2(py, fit.residuals.as_ref())?)?;
    out.set_item("eigenvalues", vec_f64_to_pyarray1(py, fit.eigenvalues))?;
    out.set_item("coint_rank", fit.coint_rank)?;
    out.set_item("lags", fit.lags)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("n_obs", fit.n_obs)?;
    match fc {
        Some(m) => out.set_item("forecast", mat_to_pyarray2(py, m.as_ref())?)?,
        None => out.set_item("forecast", py.None())?,
    }
    Ok(PyVecmResult::from_dict(out))
}

/// Jordà (2005) Local Projections impulse responses with Newey–West HAC standard errors.
#[pyfunction]
#[pyo3(signature = (y, shock, controls = None, max_horizon = 12, lags = 4, alpha = 0.05))]
fn fit_local_projections(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    shock: &Bound<'_, PyAny>,
    controls: Option<&Bound<'_, PyAny>>,
    max_horizon: usize,
    lags: usize,
    alpha: f64,
) -> PyResult<PyLocalProjectionsResult> {
    let yh = Array1F64::extract(y)?;
    let sh = Array1F64::extract(shock)?;
    let ys = yh.as_slice()?;
    let ss = sh.as_slice()?;
    let ch = match controls {
        Some(c) => Some(extract_design_2d(c)?),
        None => None,
    };
    let cref = match ch {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let res: LocalProjectionsResult = py
        .detach(|| LocalProjections::fit(ys, ss, cref, max_horizon, lags, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("horizons", vec_usize_to_pyarray1(py, res.horizons)?)?;
    out.set_item("irf", vec_f64_to_pyarray1(py, res.irf))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, res.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, res.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, res.p_values))?;
    out.set_item("lower", vec_f64_to_pyarray1(py, res.lower))?;
    out.set_item("upper", vec_f64_to_pyarray1(py, res.upper))?;
    out.set_item("n_obs", vec_usize_to_pyarray1(py, res.n_obs)?)?;
    out.set_item("alpha", res.alpha)?;
    Ok(PyLocalProjectionsResult::from_dict(out))
}

// ============================================================================
// 6. Markov Regime-Switching Regression / AR
// ============================================================================

/// Fit Hamilton (1989) Markov Regime-Switching Regression / AR via EM + Kim smoother + L-BFGS polish.
#[pyfunction]
#[pyo3(signature = (
    y,
    x = None,
    k_regimes = 2,
    ar_order = 0,
    switching_variance = false,
    max_em_iter = 200,
    em_tol = 1e-7,
    polish_lbfgs = true,
    lbfgs_max_iter = 150,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches MarkovSwitchingModel::fit + MarkovSwitchingConfig surface"
)]
fn fit_markov_switching(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: Option<&Bound<'_, PyAny>>,
    k_regimes: usize,
    ar_order: usize,
    switching_variance: bool,
    max_em_iter: usize,
    em_tol: f64,
    polish_lbfgs: bool,
    lbfgs_max_iter: usize,
) -> PyResult<PyMarkovSwitchingResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let xh = match x {
        Some(xv) => Some(extract_design_2d(xv)?),
        None => None,
    };
    let xref = match xh {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let cfg = MarkovSwitchingConfig {
        max_em_iter,
        em_tol,
        polish_lbfgs,
        lbfgs_max_iter,
    };
    let fit: MarkovSwitchingFit = py
        .detach(|| {
            MarkovSwitchingModel::fit(ys, xref, k_regimes, ar_order, switching_variance, &cfg)
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("k_regimes", fit.k_regimes)?;
    out.set_item("ar_order", fit.ar_order)?;
    out.set_item("switching_variance", fit.switching_variance)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item(
        "regime_coefs",
        vec_vec_f64_to_pyarray2(py, &fit.regime_coefs)?,
    )?;
    out.set_item(
        "regime_variances",
        vec_f64_to_pyarray1(py, fit.regime_variances),
    )?;
    out.set_item(
        "transition_matrix",
        mat_to_pyarray2(py, fit.transition_matrix.as_ref())?,
    )?;
    out.set_item("ergodic_probs", vec_f64_to_pyarray1(py, fit.ergodic_probs))?;
    out.set_item(
        "expected_durations",
        vec_f64_to_pyarray1(py, fit.expected_durations),
    )?;
    out.set_item(
        "filtered_probs",
        mat_to_pyarray2(py, fit.filtered_probs.as_ref())?,
    )?;
    out.set_item(
        "smoothed_probs",
        mat_to_pyarray2(py, fit.smoothed_probs.as_ref())?,
    )?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("em_iterations", fit.em_iterations)?;
    out.set_item("converged", fit.converged)?;
    Ok(PyMarkovSwitchingResult::from_dict(out))
}

// ============================================================================
// 7. Financial Volatility (GARCH Family, DCC-GARCH, Realized Measures)
// ============================================================================

/// Fit univariate GARCH-family volatility models (ARCH, GARCH, GJR-GARCH, TARCH, EGARCH,
/// APARCH, FIGARCH, EWMA) under Normal / Student-t / Hansen Skew-t / GED innovations with
/// Bollerslev–Wooldridge QML sandwich SEs and analytic / simulation / bootstrap forecasts.
#[pyfunction]
#[pyo3(signature = (
    y,
    mean = "constant",
    vol = "garch",
    p = 1,
    o = None,
    q = 1,
    dist = "normal",
    ar_lags = 1,
    har_lags = None,
    d_trunc = 500,
    ewma_lambda = 0.94,
    exog = None,
    max_iter = 300,
    forecast_steps = 0,
    forecast_method = "analytic",
    forecast_sims = 1000,
    forecast_seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full GarchConfig (8 vol models x 4 mean specs x 4 innovation dists) + forecasts"
)]
fn fit_garch(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    mean: &str,
    vol: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] p: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] o: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] q: usize,
    dist: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] ar_lags: usize,
    har_lags: Option<Vec<usize>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] d_trunc: usize,
    ewma_lambda: f64,
    exog: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] forecast_steps: usize,
    forecast_method: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] forecast_sims: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] forecast_seed: u64,
) -> PyResult<PyGarchResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let exog_h = match exog {
        Some(e) => Some(extract_design_2d(e)?),
        None => None,
    };
    let exog_ref = match exog_h {
        Some(ref m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let cfg = GarchConfig {
        mean: parse_mean_spec(mean, ar_lags, har_lags)?,
        vol: parse_vol_spec(vol, p, o, q, d_trunc, ewma_lambda)?,
        dist: parse_innovation_dist(dist)?,
        max_iter,
    };
    let fc_method = parse_vol_forecast_method(forecast_method, forecast_sims, forecast_seed)?;
    let (fit, forecast_cached) = py
        .detach(|| -> so_core::SoResult<(GarchFit, Option<GarchForecast>)> {
            let f = GarchModel::fit_with_exog(ys, exog_ref, &cfg)?;
            let fc = if forecast_steps > 0 {
                Some(f.forecast(forecast_steps, fc_method)?)
            } else {
                None
            };
            Ok((f, fc))
        })
        .map_err(so_err_to_py)?;
    Ok(PyGarchResult {
        fit,
        forecast_cached,
    })
}

/// Fit Engle (2002) two-step Dynamic Conditional Correlation (DCC-GARCH) model.
#[pyfunction]
#[pyo3(signature = (
    returns,
    mean = "constant",
    vol = "garch",
    p = 1,
    o = None,
    q = 1,
    dist = "normal",
    max_iter = 200,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DccConfig marginal + correlation estimation surface"
)]
fn fit_dcc_garch(
    py: Python<'_>,
    returns: &Bound<'_, PyAny>,
    mean: &str,
    vol: &str,
    p: usize,
    o: Option<usize>,
    q: usize,
    dist: &str,
    max_iter: usize,
) -> PyResult<PyDccGarchResult> {
    let rh = Array2F64::extract(returns)?;
    let rref = rh.as_mat_ref()?;
    let marginal = GarchConfig {
        mean: parse_mean_spec(mean, 1, None)?,
        vol: parse_vol_spec(vol, p, o, q, 500, 0.94)?,
        dist: parse_innovation_dist(dist)?,
        max_iter,
    };
    let cfg = DccConfig { marginal, max_iter };
    let fit: DccGarchFit = py
        .detach(|| DccGarch::fit(rref, &cfg))
        .map_err(so_err_to_py)?;
    let marginals = PyList::empty(py);
    for m in &fit.marginals {
        marginals.append(garch_fit_to_dict(py, m, None)?)?;
    }
    let out = PyDict::new(py);
    out.set_item("marginals", marginals)?;
    out.set_item("a", fit.a)?;
    out.set_item("b", fit.b)?;
    out.set_item("q_bar", mat_to_pyarray2(py, fit.q_bar.as_ref())?)?;
    out.set_item("correlations", vec_mat_to_pyarray3(py, &fit.correlations)?)?;
    out.set_item("covariances", vec_mat_to_pyarray3(py, &fit.covariances)?)?;
    out.set_item("dcc_log_likelihood", fit.dcc_log_likelihood)?;
    out.set_item("total_log_likelihood", fit.total_log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_assets", fit.n_assets)?;
    Ok(PyDccGarchResult::from_dict(out))
}

/// Realized variance `sum(r_i^2)` from high-frequency intraday returns.
#[pyfunction]
fn realized_variance(py: Python<'_>, returns: &Bound<'_, PyAny>) -> PyResult<f64> {
    let rh = Array1F64::extract(returns)?;
    let rs = rh.as_slice()?;
    py.detach(|| so_tsa::realized_variance(rs))
        .map_err(so_err_to_py)
}

/// Barndorff-Nielsen & Shephard (2004) Bipower Variation jump-robust integrated variance estimator.
#[pyfunction]
fn bipower_variation(py: Python<'_>, returns: &Bound<'_, PyAny>) -> PyResult<f64> {
    let rh = Array1F64::extract(returns)?;
    let rs = rh.as_slice()?;
    py.detach(|| so_tsa::bipower_variation(rs))
        .map_err(so_err_to_py)
}

/// Barndorff-Nielsen & Shephard (2006) jump test comparing Realized Variance vs Bipower Variation.
#[pyfunction]
fn bns_jump_test(py: Python<'_>, returns: &Bound<'_, PyAny>) -> PyResult<PyTsaTestResult> {
    let rh = Array1F64::extract(returns)?;
    let rs = rh.as_slice()?;
    let res: BnsJumpTestResult = py
        .detach(|| so_tsa::bns_jump_test(rs))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("realized_variance", res.realized_variance)?;
    out.set_item("bipower_variation", res.bipower_variation)?;
    out.set_item("tripower_quarticity", res.tripower_quarticity)?;
    out.set_item("jump_component", res.jump_component)?;
    out.set_item("z_statistic", res.z_statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(PyTsaTestResult::from_dict(out))
}

/// Barndorff-Nielsen et al. (2008) Parzen-kernel noise-robust Realized Kernel variance estimator.
#[pyfunction]
#[pyo3(signature = (returns, bandwidth = 5))]
fn realized_kernel(py: Python<'_>, returns: &Bound<'_, PyAny>, bandwidth: usize) -> PyResult<f64> {
    let rh = Array1F64::extract(returns)?;
    let rs = rh.as_slice()?;
    py.detach(|| so_tsa::realized_kernel(rs, bandwidth))
        .map_err(so_err_to_py)
}

// ============================================================================
// 8. Dependent Time-Series Bootstrap, Hansen SPA & Model Confidence Set
// ============================================================================

fn vec_vec_usize_to_pyarray2<'py>(
    py: Python<'py>,
    rows: &[Vec<usize>],
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(nrows * ncols);
    for r in rows {
        if r.len() != ncols {
            return Err(PyValueError::new_err(format!(
                "ragged 2D index output: expected row length {ncols}, got {}",
                r.len()
            )));
        }
        for &v in r {
            flat.push(
                i64::try_from(v)
                    .map_err(|_| PyValueError::new_err(format!("index {v} exceeds i64::MAX")))?,
            );
        }
    }
    PyArray1::from_vec(py, flat).reshape([nrows, ncols])
}

/// Politis–Romano (1992) Circular Block Bootstrap deterministic `(n_boot, n)` index matrix.
#[pyfunction]
#[pyo3(signature = (n, block_len, n_boot = 1000, seed = 42))]
fn circular_block_bootstrap<'py>(
    py: Python<'py>,
    n: usize,
    block_len: usize,
    n_boot: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let samples = py
        .detach(|| so_tsa::circular_block_bootstrap(n, block_len, n_boot, seed))
        .map_err(so_err_to_py)?;
    vec_vec_usize_to_pyarray2(py, &samples)
}

/// Künsch (1989) Moving Block Bootstrap deterministic `(n_boot, n)` index matrix.
#[pyfunction]
#[pyo3(signature = (n, block_len, n_boot = 1000, seed = 42))]
fn moving_block_bootstrap<'py>(
    py: Python<'py>,
    n: usize,
    block_len: usize,
    n_boot: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let samples = py
        .detach(|| so_tsa::moving_block_bootstrap(n, block_len, n_boot, seed))
        .map_err(so_err_to_py)?;
    vec_vec_usize_to_pyarray2(py, &samples)
}

/// Politis–Romano (1994) Stationary Bootstrap deterministic `(n_boot, n)` index matrix.
#[pyfunction]
#[pyo3(signature = (n, avg_block_len = 10.0, n_boot = 1000, seed = 42))]
fn stationary_bootstrap<'py>(
    py: Python<'py>,
    n: usize,
    avg_block_len: f64,
    n_boot: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let samples = py
        .detach(|| so_tsa::stationary_bootstrap(n, avg_block_len, n_boot, seed))
        .map_err(so_err_to_py)?;
    vec_vec_usize_to_pyarray2(py, &samples)
}

fn block_bootstrap_mean_ci_via_infer<F>(
    context: &str,
    xs: &[f64],
    alpha: f64,
    build_plan: F,
) -> so_core::SoResult<(f64, f64, f64, f64, Vec<f64>)>
where
    F: FnOnce(&Rows) -> so_core::SoResult<ResamplingPlan>,
{
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "{context} requires alpha in (0, 1), got {alpha}"
        )));
    }
    let ids: Vec<i64> = (0..xs.len()).map(|i| i as i64).collect();
    let sample = Sample::new(&ids, None)?.with_time_axis(&ids)?;
    let rows = sample.rows();
    let plan = build_plan(&rows)?;
    let est = bootstrap_mean_with_plan(&plan, xs)?;
    let (lower, upper) = match est.ci(BootstrapCiMethod::Percentile, 1.0 - alpha)? {
        Some(ci) => (ci.lower, ci.upper),
        None => {
            let c = est.replicates().first().copied().unwrap_or(est.estimate());
            (c, c)
        }
    };
    Ok((
        est.estimate(),
        est.std_error(),
        lower,
        upper,
        est.replicates().to_vec(),
    ))
}

/// Politis–Romano (1994) Stationary Bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (x, avg_block_len = 10.0, n_boot = 1000, alpha = 0.05, seed = 42))]
fn stationary_bootstrap_mean_ci(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    avg_block_len: f64,
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyBlockBootstrapCiResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let (estimate, std_error, lower, upper, replicates) = py
        .detach(|| {
            block_bootstrap_mean_ci_via_infer("stationary_bootstrap_mean_ci", xs, alpha, |rows| {
                ResamplingPlan::stationary_block(rows, avg_block_len, n_boot, seed)
            })
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("estimate", estimate)?;
    out.set_item("std_error", std_error)?;
    out.set_item("lower", lower)?;
    out.set_item("upper", upper)?;
    out.set_item("alpha", alpha)?;
    out.set_item("avg_block_len", avg_block_len)?;
    out.set_item("n_boot", n_boot)?;
    out.set_item("replicates", vec_f64_to_pyarray1(py, replicates))?;
    Ok(PyBlockBootstrapCiResult::from_dict(out))
}

/// Politis–Romano (1992) Circular Block Bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (x, block_len, n_boot = 1000, alpha = 0.05, seed = 42))]
fn circular_block_bootstrap_mean_ci(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    block_len: usize,
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyBlockBootstrapCiResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let (estimate, std_error, lower, upper, replicates) = py
        .detach(|| {
            block_bootstrap_mean_ci_via_infer(
                "circular_block_bootstrap_mean_ci",
                xs,
                alpha,
                |rows| ResamplingPlan::circular_block(rows, block_len, n_boot, seed),
            )
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("estimate", estimate)?;
    out.set_item("std_error", std_error)?;
    out.set_item("lower", lower)?;
    out.set_item("upper", upper)?;
    out.set_item("alpha", alpha)?;
    out.set_item("block_len", block_len)?;
    out.set_item("n_boot", n_boot)?;
    out.set_item("replicates", vec_f64_to_pyarray1(py, replicates))?;
    Ok(PyBlockBootstrapCiResult::from_dict(out))
}

/// Künsch (1989) Moving Block Bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (x, block_len, n_boot = 1000, alpha = 0.05, seed = 42))]
fn moving_block_bootstrap_mean_ci(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    block_len: usize,
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyBlockBootstrapCiResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let (estimate, std_error, lower, upper, replicates) = py
        .detach(|| {
            block_bootstrap_mean_ci_via_infer("moving_block_bootstrap_mean_ci", xs, alpha, |rows| {
                ResamplingPlan::moving_block(rows, block_len, n_boot, seed)
            })
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("estimate", estimate)?;
    out.set_item("std_error", std_error)?;
    out.set_item("lower", lower)?;
    out.set_item("upper", upper)?;
    out.set_item("alpha", alpha)?;
    out.set_item("block_len", block_len)?;
    out.set_item("n_boot", n_boot)?;
    out.set_item("replicates", vec_f64_to_pyarray1(py, replicates))?;
    Ok(PyBlockBootstrapCiResult::from_dict(out))
}

/// Hansen (2005) Superior Predictive Ability (SPA) forecast comparison test.
#[pyfunction]
#[pyo3(signature = (benchmark_loss, model_losses, avg_block_len = 10.0, n_boot = 1000, studentized = true, seed = 42))]
fn spa_test(
    py: Python<'_>,
    benchmark_loss: &Bound<'_, PyAny>,
    model_losses: &Bound<'_, PyAny>,
    avg_block_len: f64,
    n_boot: usize,
    studentized: bool,
    seed: u64,
) -> PyResult<PySpaTestResult> {
    let bh = Array1F64::extract(benchmark_loss)?;
    let mh = extract_design_2d(model_losses)?;
    let bs = bh.as_slice()?;
    let mref = mh.as_mat_ref()?;
    let cfg = SpaConfig {
        avg_block_len,
        n_boot,
        studentized,
        seed,
    };
    let res: SpaResult = py
        .detach(|| so_tsa::spa_test(bs, mref, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("p_lower", res.p_lower)?;
    out.set_item("p_consistent", res.p_consistent)?;
    out.set_item("p_upper", res.p_upper)?;
    out.set_item("mean_diff", vec_f64_to_pyarray1(py, res.mean_diff))?;
    out.set_item("omega_hat", vec_f64_to_pyarray1(py, res.omega_hat))?;
    out.set_item("best_model_index", res.best_model_index)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("n_models", res.n_models)?;
    Ok(PySpaTestResult::from_dict(out))
}

/// Hansen–Lunde–Nason (2011) Model Confidence Set (MCS) sequential elimination procedure.
#[pyfunction]
#[pyo3(signature = (losses, alpha = 0.05, avg_block_len = 10.0, n_boot = 1000, stat = "range", seed = 42))]
fn model_confidence_set(
    py: Python<'_>,
    losses: &Bound<'_, PyAny>,
    alpha: f64,
    avg_block_len: f64,
    n_boot: usize,
    stat: &str,
    seed: u64,
) -> PyResult<PyMcsResult> {
    let lh = Array2F64::extract(losses)?;
    let lref = lh.as_mat_ref()?;
    let cfg = McsConfig {
        alpha,
        avg_block_len,
        n_boot,
        stat: parse_mcs_stat(stat)?,
        seed,
    };
    let res: McsResult = py
        .detach(|| so_tsa::model_confidence_set(lref, &cfg))
        .map_err(so_err_to_py)?;
    let stat_str = match res.stat {
        McsStat::Range => "range",
        McsStat::Max => "max",
    };
    let out = PyDict::new(py);
    out.set_item("included", vec_usize_to_pyarray1(py, res.included)?)?;
    out.set_item("excluded", vec_usize_to_pyarray1(py, res.excluded)?)?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, res.p_values))?;
    out.set_item(
        "elimination_order",
        vec_usize_to_pyarray1(py, res.elimination_order)?,
    )?;
    out.set_item("mean_losses", vec_f64_to_pyarray1(py, res.mean_losses))?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("stat", stat_str)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("n_models", res.n_models)?;
    Ok(PyMcsResult::from_dict(out))
}

/// Combinatorially Symmetric Cross-Validation (CSCV) model-selection overfitting test.
#[pyfunction]
#[pyo3(signature = (scores, n_blocks = 16, metric = "mean", ddof = 1, max_combinations = None, oos_threshold = 0.0, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors CscvConfig fields plus metric/ddof options as Python keyword arguments"
)]
fn cscv_overfitting_test(
    py: Python<'_>,
    scores: &Bound<'_, PyAny>,
    n_blocks: usize,
    metric: &str,
    ddof: usize,
    max_combinations: Option<usize>,
    oos_threshold: f64,
    seed: u64,
) -> PyResult<PyCscvResult> {
    let sh = Array2F64::extract(scores)?;
    let sref = sh.as_mat_ref()?;
    let cfg = CscvConfig {
        n_blocks,
        metric: parse_cscv_metric(metric, ddof)?,
        max_combinations,
        oos_threshold,
        seed,
    };
    let res: CscvResult = py
        .detach(|| so_tsa::cscv_overfitting_test(sref, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("p_overfit", res.p_overfit)?;
    out.set_item("logit_mean", res.logit_mean)?;
    out.set_item("logit_std", res.logit_std)?;
    out.set_item("logit_median", res.logit_median)?;
    out.set_item("logit_q05", res.logit_q05)?;
    out.set_item("logit_q25", res.logit_q25)?;
    out.set_item("logit_q75", res.logit_q75)?;
    out.set_item("logit_q95", res.logit_q95)?;
    out.set_item("degradation_slope", res.degradation_slope)?;
    out.set_item("degradation_intercept", res.degradation_intercept)?;
    out.set_item("prob_oos_below_threshold", res.prob_oos_below_threshold)?;
    out.set_item("logits", vec_f64_to_pyarray1(py, res.logits))?;
    out.set_item(
        "relative_ranks",
        vec_f64_to_pyarray1(py, res.relative_ranks),
    )?;
    out.set_item(
        "selected_is_scores",
        vec_f64_to_pyarray1(py, res.selected_is_scores),
    )?;
    out.set_item(
        "selected_oos_scores",
        vec_f64_to_pyarray1(py, res.selected_oos_scores),
    )?;
    out.set_item(
        "selected_models",
        vec_usize_to_pyarray1(py, res.selected_models)?,
    )?;
    out.set_item("n_combinations", res.n_combinations)?;
    out.set_item("n_blocks", res.n_blocks)?;
    out.set_item("block_len", res.block_len)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("n_models", res.n_models)?;
    out.set_item("subsampled", res.subsampled)?;
    out.set_item("oos_threshold", res.oos_threshold)?;
    Ok(PyCscvResult::from_dict(out))
}

// ============================================================================
// Wave B3: Intermittent / Complex Seasonal, Batch Panel, Reconciliation,
//          Changepoint Detection, Macroeconometrics & Financial Risk Backtests
// ============================================================================

fn parse_ces_seasonality(name: &str) -> PyResult<CesSeasonality> {
    match name.to_ascii_lowercase().as_str() {
        "none" | "n" => Ok(CesSeasonality::None),
        "simple" | "s" => Ok(CesSeasonality::Simple),
        "partial" | "p" => Ok(CesSeasonality::Partial),
        "full" | "f" => Ok(CesSeasonality::Full),
        other => Err(PyValueError::new_err(format!(
            "invalid CES seasonality `{other}` (expected 'none', 'simple', 'partial', or 'full')"
        ))),
    }
}

fn ces_seasonality_str(s: CesSeasonality) -> &'static str {
    match s {
        CesSeasonality::None => "none",
        CesSeasonality::Simple => "simple",
        CesSeasonality::Partial => "partial",
        CesSeasonality::Full => "full",
    }
}

fn parse_reconcile_method(method: &str, erm_lambda: f64) -> PyResult<ReconcileMethod> {
    match method.to_ascii_lowercase().as_str() {
        "bottom_up" | "bottom-up" | "bu" => Ok(ReconcileMethod::BottomUp),
        "top_down_ahp" | "top-down-ahp" | "average_proportions" | "ahp" => Ok(
            ReconcileMethod::TopDownProportions(TopDownProportions::AverageProportions),
        ),
        "top_down_pha" | "top-down-pha" | "proportion_averages" | "pha" => Ok(
            ReconcileMethod::TopDownProportions(TopDownProportions::ProportionAverages),
        ),
        "top_down_forecast" | "top-down-forecast" | "forecast_proportions" | "td_fp" => {
            Ok(ReconcileMethod::TopDownForecastProportions)
        }
        "ols" | "mint_ols" | "mint-ols" => Ok(ReconcileMethod::MinTrace(MinTraceMethod::Ols)),
        "wls_struct" | "wls-struct" | "mint_wls_struct" | "mint-wls-struct" => {
            Ok(ReconcileMethod::MinTrace(MinTraceMethod::WlsStruct))
        }
        "wls_var" | "wls-var" | "mint_wls_var" | "mint-wls-var" => {
            Ok(ReconcileMethod::MinTrace(MinTraceMethod::WlsVar))
        }
        "mint_shrink" | "mint-shrink" | "shrink" => {
            Ok(ReconcileMethod::MinTrace(MinTraceMethod::Shrink))
        }
        "erm" | "erm_closed" | "erm-closed" | "closed" => {
            Ok(ReconcileMethod::Erm(ErmVariant::Closed))
        }
        "erm_reg" | "erm-reg" => Ok(ReconcileMethod::Erm(ErmVariant::Reg { lambda: erm_lambda })),
        "erm_reg_bu" | "erm-reg-bu" => Ok(ReconcileMethod::Erm(ErmVariant::RegBu {
            lambda: erm_lambda,
        })),
        other => Err(PyValueError::new_err(format!(
            "invalid reconcile method `{other}` (expected 'bottom_up', 'top_down_ahp', 'top_down_pha', 'top_down_forecast', 'mint_ols', 'mint_wls_struct', 'mint_wls_var', 'mint_shrink', 'erm_closed', 'erm_reg', or 'erm_reg_bu')"
        ))),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "maps all 6 CpdCost variants with cost-specific parameters"
)]
fn parse_cpd_cost(
    cost: &str,
    var_floor: f64,
    gamma: Option<f64>,
    clip_exponent: bool,
    nystrom_threshold: usize,
    nystrom_rank: usize,
) -> PyResult<CpdCost> {
    match cost.to_ascii_lowercase().as_str() {
        "l2" | "mean" | "euclidean" => Ok(CpdCost::L2),
        "normal" | "normal_mean_var" | "normal-mean-var" | "gaussian" => {
            Ok(CpdCost::NormalMeanVar { var_floor })
        }
        "poisson" | "count" => Ok(CpdCost::Poisson),
        "linear" | "linear_trend" | "linear-trend" | "trend" => Ok(CpdCost::LinearTrend),
        "rbf" | "rbf_kernel" | "rbf-kernel" | "kernel" => Ok(CpdCost::RbfKernel {
            gamma,
            clip_exponent,
            nystrom_threshold,
            nystrom_rank,
        }),
        "rank" => Ok(CpdCost::Rank),
        other => Err(PyValueError::new_err(format!(
            "invalid changepoint cost `{other}` (expected 'l2', 'normal', 'poisson', 'linear_trend', 'rbf_kernel', or 'rank')"
        ))),
    }
}

fn parse_cpd_penalty(penalty: &Bound<'_, PyAny>) -> PyResult<CpdPenalty> {
    if is_py_or_np_bool(penalty) {
        return Err(PyTypeError::new_err(
            "penalty must be 'bic', 'aic', 'mbic', or a non-negative float (not bool)",
        ));
    }
    if let Ok(s) = penalty.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "bic" => Ok(CpdPenalty::Bic),
            "aic" => Ok(CpdPenalty::Aic),
            "mbic" => Ok(CpdPenalty::Mbic),
            other => Err(PyValueError::new_err(format!(
                "invalid changepoint penalty `{other}` (expected 'bic', 'aic', 'mbic', or a numeric float)"
            ))),
        };
    }
    if let Ok(v) = penalty.extract::<f64>() {
        return Ok(CpdPenalty::Manual(v));
    }
    Err(PyTypeError::new_err(
        "penalty must be 'bic', 'aic', 'mbic', or a numeric float",
    ))
}

fn parse_bocpd_model(
    model: &str,
    mu0: f64,
    kappa0: f64,
    alpha0: f64,
    beta0: f64,
) -> PyResult<BocpdModel> {
    match model.to_ascii_lowercase().as_str() {
        "normal" | "normal_unknown_mean_var" | "normal-unknown-mean-var" | "nig" => {
            Ok(BocpdModel::NormalUnknownMeanVar {
                mu0,
                kappa0,
                alpha0,
                beta0,
            })
        }
        "poisson" | "poisson_gamma" | "poisson-gamma" => {
            Ok(BocpdModel::PoissonGamma { alpha0, beta0 })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid BOCPD model `{other}` (expected 'normal' or 'poisson_gamma')"
        ))),
    }
}

fn parse_midas_weight(weight: &str, degree: usize) -> PyResult<MidasWeight> {
    match weight.to_ascii_lowercase().as_str() {
        "exp_almon" | "exp-almon" | "nealmon" => Ok(MidasWeight::ExpAlmon { degree }),
        "beta" => Ok(MidasWeight::Beta),
        "beta_zero" | "beta-zero" | "beta0" => Ok(MidasWeight::BetaZero),
        "almon_poly" | "almon-poly" | "almon" | "pdl" => Ok(MidasWeight::AlmonPoly { degree }),
        other => Err(PyValueError::new_err(format!(
            "invalid MIDAS weight `{other}` (expected 'exp_almon', 'beta', 'beta_zero', or 'almon_poly')"
        ))),
    }
}

fn midas_weight_str(weight: MidasWeight) -> &'static str {
    match weight {
        MidasWeight::ExpAlmon { .. } => "exp_almon",
        MidasWeight::Beta => "beta",
        MidasWeight::BetaZero => "beta_zero",
        MidasWeight::AlmonPoly { .. } => "almon_poly",
    }
}

fn parse_ardl_case(case: &str) -> PyResult<ArdlCase> {
    match case.to_ascii_lowercase().as_str() {
        "case_i" | "case-i" | "case1" | "1" | "i" => Ok(ArdlCase::CaseI),
        "case_ii" | "case-ii" | "case2" | "2" | "ii" => Ok(ArdlCase::CaseII),
        "case_iii" | "case-iii" | "case3" | "3" | "iii" => Ok(ArdlCase::CaseIII),
        "case_iv" | "case-iv" | "case4" | "4" | "iv" => Ok(ArdlCase::CaseIV),
        "case_v" | "case-v" | "case5" | "5" | "v" => Ok(ArdlCase::CaseV),
        other => Err(PyValueError::new_err(format!(
            "invalid ARDL case `{other}` (expected 'case_i'..'case_v' or '1'..'5')"
        ))),
    }
}

fn ardl_case_str(case: ArdlCase) -> &'static str {
    match case {
        ArdlCase::CaseI => "case_i",
        ArdlCase::CaseII => "case_ii",
        ArdlCase::CaseIII => "case_iii",
        ArdlCase::CaseIV => "case_iv",
        ArdlCase::CaseV => "case_v",
    }
}

fn parse_dm_loss(loss: &str, power: Option<f64>) -> PyResult<DmLoss> {
    match loss.to_ascii_lowercase().as_str() {
        "squared" | "mse" | "l2" => Ok(DmLoss::Squared),
        "absolute" | "mae" | "l1" => Ok(DmLoss::Absolute),
        "power" | "lp" => {
            let p = power.ok_or_else(|| {
                PyValueError::new_err("loss='power' requires explicit positive `power` parameter")
            })?;
            Ok(DmLoss::Power(p))
        }
        other => Err(PyValueError::new_err(format!(
            "invalid Diebold-Mariano loss `{other}` (expected 'squared', 'absolute', or 'power')"
        ))),
    }
}

fn parse_tsa_alternative(name: &str) -> PyResult<Alternative> {
    match name.to_ascii_lowercase().as_str() {
        "two-sided" | "two_sided" | "two.sided" => Ok(Alternative::TwoSided),
        "less" => Ok(Alternative::Less),
        "greater" => Ok(Alternative::Greater),
        other => Err(PyValueError::new_err(format!(
            "invalid alternative `{other}` (expected 'two-sided', 'less', or 'greater')"
        ))),
    }
}

fn bounds_crit_list_to_py<'py>(
    py: Python<'py>,
    crits: &[BoundsCriticalValues],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for c in crits {
        let d = PyDict::new(py);
        d.set_item("level", c.level)?;
        d.set_item("i0", c.i0)?;
        d.set_item("i1", c.i1)?;
        out.append(d)?;
    }
    Ok(out)
}

fn ardl_bounds_to_dict<'py>(py: Python<'py>, bt: &ArdlBoundsTest) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("case", ardl_case_str(bt.case))?;
    d.set_item("k_exog", bt.k_exog)?;
    d.set_item("f_stat", bt.f_stat)?;
    d.set_item("f_df1", bt.f_df1)?;
    d.set_item("f_df2", bt.f_df2)?;
    d.set_item("f_crit", bounds_crit_list_to_py(py, &bt.f_crit)?)?;
    d.set_item("f_p_i0", bt.f_p_i0)?;
    d.set_item("f_p_i1", bt.f_p_i1)?;
    d.set_item("t_stat", bt.t_stat)?;
    d.set_item("t_crit", bounds_crit_list_to_py(py, &bt.t_crit)?)?;
    d.set_item("t_p_i0", bt.t_p_i0)?;
    d.set_item("t_p_i1", bt.t_p_i1)?;
    Ok(d)
}

fn dict_opt_usize_key(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<usize>> {
    match dict.get_item(key)? {
        Some(v) => extract_opt_usize_no_bool_py(&v),
        None => Ok(None),
    }
}

fn dict_opt_f64_key(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<f64>> {
    match dict.get_item(key)? {
        Some(v) => extract_opt_f64_no_bool_py(&v),
        None => Ok(None),
    }
}

fn dict_opt_bool_key(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
    match dict.get_item(key)? {
        Some(v) => extract_opt_strict_bool_py(&v),
        None => Ok(None),
    }
}

fn dict_opt_str_key(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<String>()?)),
        _ => Ok(None),
    }
}

fn parse_batch_model_spec(obj: &Bound<'_, PyAny>) -> PyResult<BatchModelSpec> {
    if let Ok(name) = obj.extract::<String>() {
        return match name.to_ascii_lowercase().as_str() {
            "auto_arima" | "auto-arima" => {
                Ok(BatchModelSpec::AutoArima(AutoArimaConfig::default()))
            }
            "ets" => Ok(BatchModelSpec::Ets {
                spec: parse_ets_spec("additive", "none", "none", None)?,
                config: EtsConfig { max_iter: 250 },
            }),
            "theta" => Ok(BatchModelSpec::Theta { period: 1 }),
            "croston_classic" | "croston-classic" => {
                Ok(BatchModelSpec::CrostonClassic { alpha: 0.1 })
            }
            "croston_sba" | "croston-sba" => Ok(BatchModelSpec::CrostonSba { alpha: 0.1 }),
            "tsb" => Ok(BatchModelSpec::Tsb {
                alpha_d: 0.2,
                alpha_p: 0.2,
            }),
            "adida" => Ok(BatchModelSpec::Adida),
            "imapa" => Ok(BatchModelSpec::Imapa),
            "auto_ces" | "auto-ces" | "ces" => {
                Ok(BatchModelSpec::AutoCes(AutoCesConfig::default()))
            }
            "tbats" => Ok(BatchModelSpec::Tbats(TbatsConfig::default())),
            "seasonal_naive" | "seasonal-naive" | "snaive" => {
                Ok(BatchModelSpec::SeasonalNaive { period: 1 })
            }
            other => Err(PyValueError::new_err(format!(
                "invalid BatchModelSpec `{other}` (expected one of 'auto_arima', 'ets', 'theta', 'croston_classic', 'croston_sba', 'tsb', 'adida', 'imapa', 'auto_ces', 'tbats', 'seasonal_naive')"
            ))),
        };
    }

    let dict = obj.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(
            "each model in `models` must be a model name str or configuration dict",
        )
    })?;
    let name = dict_opt_str_key(dict, "model")?.ok_or_else(|| {
        PyValueError::new_err("BatchModelSpec dict requires a 'model' string key")
    })?;
    match name.to_ascii_lowercase().as_str() {
        "auto_arima" | "auto-arima" => {
            let mut cfg = AutoArimaConfig::default();
            if let Some(v) = dict_opt_usize_key(dict, "max_p")? {
                cfg.max_p = v;
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_d")? {
                cfg.max_d = v;
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_q")? {
                cfg.max_q = v;
            }
            if let Some(v) = dict_opt_usize_key(dict, "d")? {
                cfg.d = Some(v);
            }
            if let Some(v) = dict_opt_usize_key(dict, "period")? {
                cfg.period = v;
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_sp")? {
                cfg.max_sp = v;
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_sd")? {
                cfg.max_sd = v;
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_sq")? {
                cfg.max_sq = v;
            }
            if let Some(v) = dict_opt_usize_key(dict, "sd")? {
                cfg.sd = Some(v);
            }
            if let Some(crit) = dict_opt_str_key(dict, "criterion")? {
                cfg.criterion = parse_auto_arima_criterion(&crit)?;
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_models")? {
                cfg.max_models = v;
            }
            Ok(BatchModelSpec::AutoArima(cfg))
        }
        "ets" => {
            let err = dict_opt_str_key(dict, "error")?.unwrap_or_else(|| "additive".to_owned());
            let tr = dict_opt_str_key(dict, "trend")?.unwrap_or_else(|| "none".to_owned());
            let seas = dict_opt_str_key(dict, "seasonal")?.unwrap_or_else(|| "none".to_owned());
            let period = dict_opt_usize_key(dict, "period")?;
            let max_iter = dict_opt_usize_key(dict, "max_iter")?.unwrap_or(250);
            Ok(BatchModelSpec::Ets {
                spec: parse_ets_spec(&err, &tr, &seas, period)?,
                config: EtsConfig { max_iter },
            })
        }
        "theta" => Ok(BatchModelSpec::Theta {
            period: dict_opt_usize_key(dict, "period")?.unwrap_or(1),
        }),
        "croston_classic" | "croston-classic" => Ok(BatchModelSpec::CrostonClassic {
            alpha: dict_opt_f64_key(dict, "alpha")?.unwrap_or(0.1),
        }),
        "croston_sba" | "croston-sba" => Ok(BatchModelSpec::CrostonSba {
            alpha: dict_opt_f64_key(dict, "alpha")?.unwrap_or(0.1),
        }),
        "tsb" => Ok(BatchModelSpec::Tsb {
            alpha_d: dict_opt_f64_key(dict, "alpha_d")?.unwrap_or(0.2),
            alpha_p: dict_opt_f64_key(dict, "alpha_p")?.unwrap_or(0.2),
        }),
        "adida" => Ok(BatchModelSpec::Adida),
        "imapa" => Ok(BatchModelSpec::Imapa),
        "auto_ces" | "auto-ces" | "ces" => {
            let mut b = AutoCesConfig::builder();
            if let Some(p) = dict_opt_usize_key(dict, "period")? {
                b = b.with_period(p);
            }
            if let Some(s) = dict_opt_str_key(dict, "seasonality")? {
                b = b.with_seasonality(parse_ces_seasonality(&s)?);
            }
            if let Some(m) = dict_opt_usize_key(dict, "max_iter")? {
                b = b.with_max_iter(m);
            }
            Ok(BatchModelSpec::AutoCes(b.build().map_err(so_err_to_py)?))
        }
        "tbats" => {
            let mut b = TbatsConfig::builder();
            if let Some(sp) = dict.get_item("seasonal_periods")?
                && !sp.is_none()
            {
                let periods = extract_usize_vec_no_bool(&sp, "seasonal_periods")?;
                b = b.with_seasonal_periods(periods);
            }
            if let Some(v) = dict_opt_bool_key(dict, "use_box_cox")? {
                b = b.with_box_cox(v);
            }
            if let Some(v) = dict_opt_bool_key(dict, "use_trend")? {
                b = b.with_trend(v);
            }
            if let Some(v) = dict_opt_bool_key(dict, "use_damped_trend")? {
                b = b.with_damped_trend(v);
            }
            if let Some(v) = dict_opt_bool_key(dict, "use_arma_errors")? {
                b = b.with_arma_errors(v);
            }
            if let Some(v) = dict_opt_bool_key(dict, "bias_adjust")? {
                b = b.with_bias_adjust(v);
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_harmonics")? {
                b = b.with_max_harmonics(v);
            }
            if let Some(v) = dict_opt_usize_key(dict, "max_iter")? {
                b = b.with_max_iter(v);
            }
            Ok(BatchModelSpec::Tbats(b.build().map_err(so_err_to_py)?))
        }
        "seasonal_naive" | "seasonal-naive" | "snaive" => Ok(BatchModelSpec::SeasonalNaive {
            period: dict_opt_usize_key(dict, "period")?.unwrap_or(1),
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid BatchModelSpec model `{other}`"
        ))),
    }
}

fn extract_panel_series_list(obj: &Bound<'_, PyAny>) -> PyResult<Vec<PanelSeries>> {
    if obj.is_instance_of::<PyDict>() || obj.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "`series` must be a sequence of {'unique_id', 'ds', 'y'} dicts or (unique_id, ds, y) tuples",
        ));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`series` must be a sequence of {'unique_id', 'ds', 'y'} dicts or (unique_id, ds, y) tuples",
        )
    })?;
    let mut panel = Vec::new();
    for item in iter {
        let elem = item?;
        if let Ok(dict) = elem.cast::<PyDict>() {
            let uid = dict
                .get_item("unique_id")?
                .ok_or_else(|| PyValueError::new_err("panel series dict requires 'unique_id'"))?
                .extract::<String>()?;
            let y_obj = dict
                .get_item("y")?
                .ok_or_else(|| PyValueError::new_err("panel series dict requires 'y'"))?;
            let y = extract_f64_vec_no_bool(&y_obj, "series.y")?;
            let ds = match dict.get_item("ds")? {
                Some(ds_obj) if !ds_obj.is_none() => extract_f64_vec_no_bool(&ds_obj, "series.ds")?,
                _ => (0..y.len()).map(|i| i as f64).collect(),
            };
            panel.push(PanelSeries::new(uid, ds, y).map_err(so_err_to_py)?);
        } else {
            let parts: Vec<Bound<'_, PyAny>> = elem
                .try_iter()
                .map_err(|_| {
                    PyTypeError::new_err(
                        "each panel series must be a dict or (unique_id, ds, y) / (unique_id, y) tuple",
                    )
                })?
                .collect::<PyResult<Vec<_>>>()?;
            if parts.len() == 2 {
                let uid = parts[0].extract::<String>()?;
                let y = extract_f64_vec_no_bool(&parts[1], "series.y")?;
                let ds: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
                panel.push(PanelSeries::new(uid, ds, y).map_err(so_err_to_py)?);
            } else if parts.len() == 3 {
                let uid = parts[0].extract::<String>()?;
                let ds = extract_f64_vec_no_bool(&parts[1], "series.ds")?;
                let y = extract_f64_vec_no_bool(&parts[2], "series.y")?;
                panel.push(PanelSeries::new(uid, ds, y).map_err(so_err_to_py)?);
            } else {
                return Err(PyValueError::new_err(format!(
                    "each panel series tuple must have length 2 or 3, got {}",
                    parts.len()
                )));
            }
        }
    }
    Ok(panel)
}

fn extract_hierarchy_matrix(obj: &Bound<'_, PyAny>) -> PyResult<HierarchyMatrix> {
    if let Ok(h) = obj.extract::<PyRef<'_, PyHierarchyMatrix>>() {
        return Ok(h.inner.clone());
    }
    let sh = Array2F64::extract(obj)?;
    let sref = sh.as_mat_ref()?;
    HierarchyMatrix::new(sref.to_owned_mat()).map_err(so_err_to_py)
}

fn extract_marginal_samples_3d(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Mat<f64>>> {
    if obj.is_instance_of::<PyDict>() || obj.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "marginal_samples must be a 3D float64 array (H, n_all, M) or sequence of 2D (n_all, M) arrays",
        ));
    }
    if let Ok(arr3) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let view = arr3.as_array();
        let shape = view.shape();
        let (h_dim, n_all, m_draws) = (shape[0], shape[1], shape[2]);
        let mut mats = Vec::with_capacity(h_dim);
        for h in 0..h_dim {
            let mat = Mat::from_fn(n_all, m_draws, |r, c| view[[h, r, c]]);
            mats.push(mat);
        }
        return Ok(mats);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "marginal_samples must be a 3D float64 array (H, n_all, M) or sequence of 2D (n_all, M) arrays",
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

// ----------------------------------------------------------------------------
// 1. IntermittentFitResult
// ----------------------------------------------------------------------------

const INTERMITTENT_FIT_KEYS: &[&str] = &[
    "model_name",
    "point_forecast",
    "fitted",
    "residuals",
    "sigma",
    "alpha_demand",
    "alpha_interval",
    "aggregation_level",
    "n_obs",
    "n_nonzero",
];

/// Frozen intermittent-demand fit handle (`CrostonClassic`, `CrostonSba`, `Tsb`, `Adida`, `Imapa`).
#[pyclass(
    frozen,
    mapping,
    name = "IntermittentFitResult",
    module = "statoxide.tsa"
)]
pub(crate) struct PyIntermittentFitResult {
    inner: IntermittentFit,
}

impl PyReadonlyMapping for PyIntermittentFitResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(INTERMITTENT_FIT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("model_name", self.inner.model_name.as_str())?;
        d.set_item("point_forecast", self.inner.point_forecast)?;
        d.set_item("fitted", vec_f64_to_pyarray1(py, self.inner.fitted.clone()))?;
        d.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        d.set_item("sigma", self.inner.sigma)?;
        d.set_item("alpha_demand", self.inner.alpha_demand)?;
        d.set_item("alpha_interval", self.inner.alpha_interval)?;
        d.set_item("aggregation_level", self.inner.aggregation_level)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("n_nonzero", self.inner.n_nonzero)?;
        Ok(d)
    }
}

#[pymethods]
impl PyIntermittentFitResult {
    #[getter]
    fn model_name(&self) -> &str {
        &self.inner.model_name
    }

    #[getter]
    fn point_forecast(&self) -> f64 {
        self.inner.point_forecast
    }

    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }

    #[getter]
    fn alpha_demand(&self) -> f64 {
        self.inner.alpha_demand
    }

    #[getter]
    fn alpha_interval(&self) -> Option<f64> {
        self.inner.alpha_interval
    }

    #[getter]
    fn aggregation_level(&self) -> Option<usize> {
        self.inner.aggregation_level
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_nonzero(&self) -> usize {
        self.inner.n_nonzero
    }

    /// Produce `steps`-ahead forecasts with non-negative lower bounds at level `1 - alpha`.
    #[pyo3(signature = (steps, alpha = 0.05))]
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] steps: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let fc = py
            .detach(|| inner.forecast(steps, alpha))
            .map_err(so_err_to_py)?;
        forecast_result_to_dict(py, fc)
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
            "IntermittentFitResult(model='{}', point_forecast={:.4}, n_obs={}, n_nonzero={})",
            self.inner.model_name,
            self.inner.point_forecast,
            self.inner.n_obs,
            self.inner.n_nonzero
        )
    }
}

// ----------------------------------------------------------------------------
// 2. AutoCesResult
// ----------------------------------------------------------------------------

const AUTO_CES_KEYS: &[&str] = &[
    "seasonality",
    "period",
    "alpha_0",
    "alpha_1",
    "beta_0",
    "beta_1",
    "sigma2",
    "log_likelihood",
    "aic",
    "aicc",
    "bic",
    "fitted",
    "residuals",
    "n_obs",
];

/// Frozen Complex Exponential Smoothing (`AutoCes`) fit handle.
#[pyclass(frozen, mapping, name = "AutoCesResult", module = "statoxide.tsa")]
pub(crate) struct PyAutoCesResult {
    inner: AutoCesFit,
}

impl PyReadonlyMapping for PyAutoCesResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(AUTO_CES_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("seasonality", ces_seasonality_str(self.inner.seasonality))?;
        d.set_item("period", self.inner.period)?;
        d.set_item("alpha_0", self.inner.alpha_0)?;
        d.set_item("alpha_1", self.inner.alpha_1)?;
        d.set_item("beta_0", self.inner.beta_0)?;
        d.set_item("beta_1", self.inner.beta_1)?;
        d.set_item("sigma2", self.inner.sigma2)?;
        d.set_item("log_likelihood", self.inner.log_likelihood)?;
        d.set_item("aic", self.inner.aic)?;
        d.set_item("aicc", self.inner.aicc)?;
        d.set_item("bic", self.inner.bic)?;
        d.set_item("fitted", vec_f64_to_pyarray1(py, self.inner.fitted.clone()))?;
        d.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        d.set_item("n_obs", self.inner.n_obs)?;
        Ok(d)
    }
}

#[pymethods]
impl PyAutoCesResult {
    #[getter]
    fn seasonality(&self) -> &'static str {
        ces_seasonality_str(self.inner.seasonality)
    }

    #[getter]
    fn period(&self) -> usize {
        self.inner.period
    }

    #[getter]
    fn alpha_0(&self) -> f64 {
        self.inner.alpha_0
    }

    #[getter]
    fn alpha_1(&self) -> f64 {
        self.inner.alpha_1
    }

    #[getter]
    fn beta_0(&self) -> Option<f64> {
        self.inner.beta_0
    }

    #[getter]
    fn beta_1(&self) -> Option<f64> {
        self.inner.beta_1
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn aicc(&self) -> f64 {
        self.inner.aicc
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    /// Forecast `steps` periods ahead with symmetric Gaussian intervals at level `1 - alpha`.
    #[pyo3(signature = (steps, alpha = 0.05))]
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] steps: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let fc = py
            .detach(|| inner.forecast(steps, alpha))
            .map_err(so_err_to_py)?;
        forecast_result_to_dict(py, fc)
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
            "AutoCesResult(seasonality='{}', period={}, aicc={:.2}, n_obs={})",
            ces_seasonality_str(self.inner.seasonality),
            self.inner.period,
            self.inner.aicc,
            self.inner.n_obs
        )
    }
}

// ----------------------------------------------------------------------------
// 3. TbatsResult
// ----------------------------------------------------------------------------

const TBATS_KEYS: &[&str] = &[
    "seasonal_periods",
    "harmonics",
    "box_cox_lambda",
    "use_trend",
    "use_damped_trend",
    "alpha",
    "beta",
    "phi",
    "gamma_1",
    "gamma_2",
    "ar_coefs",
    "ma_coefs",
    "sigma2",
    "log_likelihood",
    "aic",
    "aicc",
    "bic",
    "fitted",
    "residuals",
    "n_obs",
    "bias_adjust",
];

/// Frozen TBATS multi-seasonal Box-Cox trigonometric state-space fit handle.
#[pyclass(frozen, mapping, name = "TbatsResult", module = "statoxide.tsa")]
pub(crate) struct PyTbatsResult {
    inner: TbatsFit,
}

impl PyReadonlyMapping for PyTbatsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(TBATS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "seasonal_periods",
            vec_usize_to_pyarray1(py, self.inner.seasonal_periods.clone())?,
        )?;
        d.set_item(
            "harmonics",
            vec_usize_to_pyarray1(py, self.inner.harmonics.clone())?,
        )?;
        d.set_item("box_cox_lambda", self.inner.box_cox_lambda)?;
        d.set_item("use_trend", self.inner.use_trend)?;
        d.set_item("use_damped_trend", self.inner.use_damped_trend)?;
        d.set_item("alpha", self.inner.alpha)?;
        d.set_item("beta", self.inner.beta)?;
        d.set_item("phi", self.inner.phi)?;
        d.set_item(
            "gamma_1",
            vec_f64_to_pyarray1(py, self.inner.gamma_1.clone()),
        )?;
        d.set_item(
            "gamma_2",
            vec_f64_to_pyarray1(py, self.inner.gamma_2.clone()),
        )?;
        d.set_item(
            "ar_coefs",
            vec_f64_to_pyarray1(py, self.inner.ar_coefs.clone()),
        )?;
        d.set_item(
            "ma_coefs",
            vec_f64_to_pyarray1(py, self.inner.ma_coefs.clone()),
        )?;
        d.set_item("sigma2", self.inner.sigma2)?;
        d.set_item("log_likelihood", self.inner.log_likelihood)?;
        d.set_item("aic", self.inner.aic)?;
        d.set_item("aicc", self.inner.aicc)?;
        d.set_item("bic", self.inner.bic)?;
        d.set_item("fitted", vec_f64_to_pyarray1(py, self.inner.fitted.clone()))?;
        d.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("bias_adjust", self.inner.bias_adjust)?;
        Ok(d)
    }
}

#[pymethods]
impl PyTbatsResult {
    #[getter]
    fn seasonal_periods<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.seasonal_periods.clone())
    }

    #[getter]
    fn harmonics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.harmonics.clone())
    }

    #[getter]
    fn box_cox_lambda(&self) -> Option<f64> {
        self.inner.box_cox_lambda
    }

    #[getter]
    fn use_trend(&self) -> bool {
        self.inner.use_trend
    }

    #[getter]
    fn use_damped_trend(&self) -> bool {
        self.inner.use_damped_trend
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn beta(&self) -> Option<f64> {
        self.inner.beta
    }

    #[getter]
    fn phi(&self) -> Option<f64> {
        self.inner.phi
    }

    #[getter]
    fn gamma_1<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gamma_1.clone())
    }

    #[getter]
    fn gamma_2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gamma_2.clone())
    }

    #[getter]
    fn ar_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.ar_coefs.clone())
    }

    #[getter]
    fn ma_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.ma_coefs.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.inner.aic
    }

    #[getter]
    fn aicc(&self) -> f64 {
        self.inner.aicc
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.inner.bic
    }

    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn bias_adjust(&self) -> bool {
        self.inner.bias_adjust
    }

    /// Forecast `steps` periods ahead on the original observation scale.
    #[pyo3(signature = (steps, alpha = 0.05))]
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] steps: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let fc = py
            .detach(|| inner.forecast(steps, alpha))
            .map_err(so_err_to_py)?;
        forecast_result_to_dict(py, fc)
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
            "TbatsResult(periods={:?}, harmonics={:?}, aicc={:.2}, n_obs={})",
            self.inner.seasonal_periods, self.inner.harmonics, self.inner.aicc, self.inner.n_obs
        )
    }
}

// ----------------------------------------------------------------------------
// 4. ForecastPanelResult
// ----------------------------------------------------------------------------

const FORECAST_PANEL_KEYS: &[&str] = &["horizon", "alpha", "series"];

/// Frozen panel-ordered batch forecast result returned by `forecast_panel`.
#[pyclass(
    frozen,
    mapping,
    name = "ForecastPanelResult",
    module = "statoxide.tsa"
)]
pub(crate) struct PyForecastPanelResult {
    inner: ForecastPanelResult,
}

impl PyForecastPanelResult {
    fn series_to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for sf in &self.inner.series {
            let entry = PyDict::new(py);
            entry.set_item("unique_id", sf.unique_id.as_str())?;
            entry.set_item("model_names", sf.model_names.clone())?;
            let fcs = PyList::empty(py);
            for fc in &sf.forecasts {
                fcs.append(forecast_result_to_dict(py, fc.clone())?)?;
            }
            entry.set_item("forecasts", fcs)?;
            out.append(entry)?;
        }
        Ok(out)
    }
}

impl PyReadonlyMapping for PyForecastPanelResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(FORECAST_PANEL_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("horizon", self.inner.horizon)?;
        d.set_item("alpha", self.inner.alpha)?;
        d.set_item("series", self.series_to_py(py)?)?;
        Ok(d)
    }
}

#[pymethods]
impl PyForecastPanelResult {
    #[getter]
    fn horizon(&self) -> usize {
        self.inner.horizon
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn series<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.series_to_py(py)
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
            "ForecastPanelResult(n_series={}, horizon={}, alpha={})",
            self.inner.series.len(),
            self.inner.horizon,
            self.inner.alpha
        )
    }
}

// ----------------------------------------------------------------------------
// 5. HierarchyMatrix
// ----------------------------------------------------------------------------

const HIERARCHY_MATRIX_KEYS: &[&str] = &["s", "n_all", "n_bottom", "bottom_rows", "top_row"];

/// Validated binary summing matrix $S$ for hierarchical and grouped forecast reconciliation.
#[pyclass(frozen, mapping, name = "HierarchyMatrix", module = "statoxide.tsa")]
pub(crate) struct PyHierarchyMatrix {
    inner: HierarchyMatrix,
}

impl PyReadonlyMapping for PyHierarchyMatrix {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(HIERARCHY_MATRIX_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("s", mat_to_pyarray2(py, self.inner.as_mat())?)?;
        d.set_item("n_all", self.inner.n_all())?;
        d.set_item("n_bottom", self.inner.n_bottom())?;
        d.set_item(
            "bottom_rows",
            vec_usize_to_pyarray1(py, self.inner.bottom_rows().to_vec())?,
        )?;
        d.set_item("top_row", self.inner.top_row())?;
        Ok(d)
    }
}

#[pymethods]
impl PyHierarchyMatrix {
    #[new]
    fn new(s: &Bound<'_, PyAny>) -> PyResult<Self> {
        let sh = Array2F64::extract(s)?;
        let sref = sh.as_mat_ref()?;
        let inner = HierarchyMatrix::new(sref.to_owned_mat()).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Construct canonical summing matrix `S = [S_upper; I_n_bottom]`.
    #[classmethod]
    fn from_upper(_cls: &Bound<'_, PyType>, s_upper: &Bound<'_, PyAny>) -> PyResult<Self> {
        let sh = Array2F64::extract(s_upper)?;
        let sref = sh.as_mat_ref()?;
        let inner = HierarchyMatrix::from_upper(sref).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn s<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.as_mat())
    }

    #[getter]
    fn n_all(&self) -> usize {
        self.inner.n_all()
    }

    #[getter]
    fn n_bottom(&self) -> usize {
        self.inner.n_bottom()
    }

    #[getter]
    fn bottom_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.bottom_rows().to_vec())
    }

    #[getter]
    fn top_row(&self) -> Option<usize> {
        self.inner.top_row()
    }

    /// Return the summing matrix `S` as a 2D float64 NumPy array.
    fn as_mat<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.as_mat())
    }

    /// Maximum absolute coherence violation `max |Y - S Y_bot|`.
    fn coherence_error(&self, py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
        let yh = Array2F64::extract(y)?;
        let yref = yh.as_mat_ref()?;
        let inner = &self.inner;
        py.detach(|| inner.coherence_error(yref))
            .map_err(so_err_to_py)
    }

    /// Return `True` if `coherence_error(y) <= tol`.
    #[pyo3(signature = (y, tol = 1e-8))]
    fn is_coherent(
        &self,
        py: Python<'_>,
        y: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    ) -> PyResult<bool> {
        let yh = Array2F64::extract(y)?;
        let yref = yh.as_mat_ref()?;
        let inner = &self.inner;
        py.detach(|| inner.is_coherent(yref, tol))
            .map_err(so_err_to_py)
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
            "HierarchyMatrix(n_all={}, n_bottom={}, top_row={:?})",
            self.inner.n_all(),
            self.inner.n_bottom(),
            self.inner.top_row()
        )
    }
}

// ----------------------------------------------------------------------------
// 6. ReconcileResult
// ----------------------------------------------------------------------------

const RECONCILE_RESULT_KEYS: &[&str] = &[
    "reconciled",
    "bottom_forecasts",
    "p_matrix",
    "shrinkage_lambda",
    "reconciled_cov",
    "coherence_error",
];

/// Frozen coherent forecast reconciliation result returned by `reconcile_forecasts`.
#[pyclass(frozen, mapping, name = "ReconcileResult", module = "statoxide.tsa")]
pub(crate) struct PyReconcileResult {
    inner: ReconcileResult,
}

impl PyReadonlyMapping for PyReconcileResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RECONCILE_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "reconciled",
            mat_to_pyarray2(py, self.inner.reconciled.as_ref())?,
        )?;
        d.set_item(
            "bottom_forecasts",
            mat_to_pyarray2(py, self.inner.bottom_forecasts.as_ref())?,
        )?;
        match &self.inner.p_matrix {
            Some(p) => d.set_item("p_matrix", vec_vec_f64_to_pyarray2(py, p)?)?,
            None => d.set_item("p_matrix", py.None())?,
        }
        d.set_item("shrinkage_lambda", self.inner.shrinkage_lambda)?;
        match &self.inner.reconciled_cov {
            Some(cov) => d.set_item("reconciled_cov", vec_vec_f64_to_pyarray2(py, cov)?)?,
            None => d.set_item("reconciled_cov", py.None())?,
        }
        d.set_item("coherence_error", self.inner.coherence_error)?;
        Ok(d)
    }
}

#[pymethods]
impl PyReconcileResult {
    #[getter]
    fn reconciled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.reconciled.as_ref())
    }

    #[getter]
    fn bottom_forecasts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.bottom_forecasts.as_ref())
    }

    #[getter]
    fn p_matrix<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.p_matrix {
            Some(p) => Ok(Some(vec_vec_f64_to_pyarray2(py, p)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn shrinkage_lambda(&self) -> Option<f64> {
        self.inner.shrinkage_lambda
    }

    #[getter]
    fn reconciled_cov<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.reconciled_cov {
            Some(cov) => Ok(Some(vec_vec_f64_to_pyarray2(py, cov)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn coherence_error(&self) -> f64 {
        self.inner.coherence_error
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
            "ReconcileResult(shape=({}, {}), coherence_error={:.3e})",
            self.inner.reconciled.nrows(),
            self.inner.reconciled.ncols(),
            self.inner.coherence_error
        )
    }
}

// ----------------------------------------------------------------------------
// 7. PermbuResult
// ----------------------------------------------------------------------------

const PERMBU_RESULT_KEYS: &[&str] = &["samples", "mean", "coherence_error"];

/// Frozen coherent probabilistic PERMBU reconciliation result returned by `reconcile_permbu`.
#[pyclass(frozen, mapping, name = "PermbuResult", module = "statoxide.tsa")]
pub(crate) struct PyPermbuResult {
    inner: PermbuResult,
}

impl PyReadonlyMapping for PyPermbuResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(PERMBU_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("samples", vec_mat_to_pyarray3(py, &self.inner.samples)?)?;
        d.set_item("mean", mat_to_pyarray2(py, self.inner.mean.as_ref())?)?;
        d.set_item("coherence_error", self.inner.coherence_error)?;
        Ok(d)
    }
}

#[pymethods]
impl PyPermbuResult {
    #[getter]
    fn samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        vec_mat_to_pyarray3(py, &self.inner.samples)
    }

    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.mean.as_ref())
    }

    #[getter]
    fn coherence_error(&self) -> f64 {
        self.inner.coherence_error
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
            "PermbuResult(horizons={}, coherence_error={:.3e})",
            self.inner.samples.len(),
            self.inner.coherence_error
        )
    }
}

// ----------------------------------------------------------------------------
// 8. ChangepointResult
// ----------------------------------------------------------------------------

const CHANGEPOINT_KEYS: &[&str] = &[
    "changepoints",
    "total_cost",
    "penalty_value",
    "n_obs",
    "n_dims",
    "segments",
];

/// Frozen offline changepoint detection result returned by `pelt_detect`, `binseg_detect`, `kernel_cpd_detect`.
#[pyclass(frozen, mapping, name = "ChangepointResult", module = "statoxide.tsa")]
pub(crate) struct PyChangepointResult {
    inner: ChangepointResult,
}

impl PyReadonlyMapping for PyChangepointResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CHANGEPOINT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "changepoints",
            vec_usize_to_pyarray1(py, self.inner.changepoints.clone())?,
        )?;
        d.set_item("total_cost", self.inner.total_cost)?;
        d.set_item("penalty_value", self.inner.penalty_value)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("n_dims", self.inner.n_dims)?;
        d.set_item("segments", self.inner.segments())?;
        Ok(d)
    }
}

#[pymethods]
impl PyChangepointResult {
    #[getter]
    fn changepoints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.changepoints.clone())
    }

    #[getter]
    fn total_cost(&self) -> f64 {
        self.inner.total_cost
    }

    #[getter]
    fn penalty_value(&self) -> f64 {
        self.inner.penalty_value
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_dims(&self) -> usize {
        self.inner.n_dims
    }

    /// Return half-open `(start, end)` segment index tuples covering `0..n_obs`.
    fn segments(&self) -> Vec<(usize, usize)> {
        self.inner.segments()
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
            "ChangepointResult(n_bkps={}, n_obs={}, n_dims={}, total_cost={:.4})",
            self.inner.changepoints.len(),
            self.inner.n_obs,
            self.inner.n_dims,
            self.inner.total_cost
        )
    }
}

// ----------------------------------------------------------------------------
// 9. BocpdResult
// ----------------------------------------------------------------------------

const BOCPD_KEYS: &[&str] = &[
    "map_run_lengths",
    "changepoint_probs",
    "expected_run_lengths",
    "detected_changepoints",
    "log_evidence",
];

/// Frozen Bayesian Online Changepoint Detection result returned by `bocpd_detect`.
#[pyclass(frozen, mapping, name = "BocpdResult", module = "statoxide.tsa")]
pub(crate) struct PyBocpdResult {
    inner: BocpdResult,
}

impl PyReadonlyMapping for PyBocpdResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(BOCPD_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "map_run_lengths",
            vec_usize_to_pyarray1(py, self.inner.map_run_lengths.clone())?,
        )?;
        d.set_item(
            "changepoint_probs",
            vec_f64_to_pyarray1(py, self.inner.changepoint_probs.clone()),
        )?;
        d.set_item(
            "expected_run_lengths",
            vec_f64_to_pyarray1(py, self.inner.expected_run_lengths.clone()),
        )?;
        d.set_item(
            "detected_changepoints",
            vec_usize_to_pyarray1(py, self.inner.detected_changepoints.clone())?,
        )?;
        d.set_item("log_evidence", self.inner.log_evidence)?;
        Ok(d)
    }
}

#[pymethods]
impl PyBocpdResult {
    #[getter]
    fn map_run_lengths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.map_run_lengths.clone())
    }

    #[getter]
    fn changepoint_probs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.changepoint_probs.clone())
    }

    #[getter]
    fn expected_run_lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.expected_run_lengths.clone())
    }

    #[getter]
    fn detected_changepoints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.detected_changepoints.clone())
    }

    #[getter]
    fn log_evidence(&self) -> f64 {
        self.inner.log_evidence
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
            "BocpdResult(n_obs={}, n_detected={}, log_evidence={:.2})",
            self.inner.map_run_lengths.len(),
            self.inner.detected_changepoints.len(),
            self.inner.log_evidence
        )
    }
}

// ----------------------------------------------------------------------------
// 10. MidasResult
// ----------------------------------------------------------------------------

const MIDAS_KEYS: &[&str] = &[
    "weight",
    "include_intercept",
    "k_lags",
    "n_low_exog",
    "gamma",
    "beta",
    "theta",
    "weights",
    "param_names",
    "params",
    "std_errors",
    "hac_std_errors",
    "t_values",
    "p_values",
    "vcov",
    "hac_vcov",
    "fitted",
    "residuals",
    "sigma2",
    "r_squared",
    "adj_r_squared",
    "log_likelihood",
    "aic",
    "bic",
    "n_obs",
    "converged",
];

/// Frozen Mixed Data Sampling (MIDAS) regression result returned by `fit_midas`.
#[pyclass(frozen, mapping, name = "MidasResult", module = "statoxide.tsa")]
pub(crate) struct PyMidasResult {
    inner: MidasFit,
}

impl PyReadonlyMapping for PyMidasResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MIDAS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("weight", midas_weight_str(self.inner.weight))?;
        d.set_item("include_intercept", self.inner.include_intercept)?;
        d.set_item("k_lags", self.inner.k_lags)?;
        d.set_item("n_low_exog", self.inner.n_low_exog)?;
        d.set_item("gamma", vec_f64_to_pyarray1(py, self.inner.gamma.clone()))?;
        d.set_item("beta", self.inner.beta)?;
        d.set_item("theta", vec_f64_to_pyarray1(py, self.inner.theta.clone()))?;
        d.set_item(
            "weights",
            vec_f64_to_pyarray1(py, self.inner.weights.clone()),
        )?;
        d.set_item("param_names", self.inner.param_names.clone())?;
        d.set_item("params", vec_f64_to_pyarray1(py, self.inner.params.clone()))?;
        d.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        d.set_item(
            "hac_std_errors",
            vec_f64_to_pyarray1(py, self.inner.hac_std_errors.clone()),
        )?;
        d.set_item(
            "t_values",
            vec_f64_to_pyarray1(py, self.inner.t_values.clone()),
        )?;
        d.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        d.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        d.set_item(
            "hac_vcov",
            mat_to_pyarray2(py, self.inner.hac_vcov.as_ref())?,
        )?;
        d.set_item("fitted", vec_f64_to_pyarray1(py, self.inner.fitted.clone()))?;
        d.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        d.set_item("sigma2", self.inner.sigma2)?;
        d.set_item("r_squared", self.inner.r_squared)?;
        d.set_item("adj_r_squared", self.inner.adj_r_squared)?;
        d.set_item("log_likelihood", self.inner.log_likelihood)?;
        d.set_item("aic", self.inner.aic)?;
        d.set_item("bic", self.inner.bic)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("converged", self.inner.converged)?;
        Ok(d)
    }
}

#[pymethods]
impl PyMidasResult {
    #[getter]
    fn weight(&self) -> &'static str {
        midas_weight_str(self.inner.weight)
    }

    #[getter]
    fn include_intercept(&self) -> bool {
        self.inner.include_intercept
    }

    #[getter]
    fn k_lags(&self) -> usize {
        self.inner.k_lags
    }

    #[getter]
    fn n_low_exog(&self) -> usize {
        self.inner.n_low_exog
    }

    #[getter]
    fn gamma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gamma.clone())
    }

    #[getter]
    fn beta(&self) -> f64 {
        self.inner.beta
    }

    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.theta.clone())
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.weights.clone())
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }

    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.params.clone())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn hac_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.hac_std_errors.clone())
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
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn hac_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.hac_vcov.as_ref())
    }

    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn r_squared(&self) -> f64 {
        self.inner.r_squared
    }

    #[getter]
    fn adj_r_squared(&self) -> f64 {
        self.inner.adj_r_squared
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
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
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// Predict low-frequency responses for new high-frequency lag matrix `x_hf` and optional `z_lf`.
    #[pyo3(signature = (x_hf, z_lf = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_hf: &Bound<'py, PyAny>,
        z_lf: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_hf)?;
        let zh = match z_lf {
            Some(z) => Some(extract_design_2d(z)?),
            None => None,
        };
        let xref = xh.as_mat_ref()?;
        let zref = match &zh {
            Some(h) => Some(h.as_mat_ref()?),
            None => None,
        };
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict(xref, zref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Export MIDAS parameter estimates and scaled influence contributions as an `infer.EstimateVec`.
    fn to_estimate_vec(&self, py: Python<'_>, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let rows = root.rows();
        let inner = &self.inner;
        let ev = py
            .detach(|| inner.to_estimate_vec(&rows))
            .map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    /// Publication-ready summary table (Newey-West HAC standard errors).
    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(build_normal_summary_table(
            format!("MIDAS ({})", midas_weight_str(self.inner.weight)),
            vec![
                ("Observations".to_owned(), self.inner.n_obs.to_string()),
                ("HF Lags (K)".to_owned(), self.inner.k_lags.to_string()),
                (
                    "R-squared".to_owned(),
                    format!("{:.4}", self.inner.r_squared),
                ),
                ("AIC".to_owned(), format!("{:.2}", self.inner.aic)),
                ("BIC".to_owned(), format!("{:.2}", self.inner.bic)),
            ],
            &self.inner.param_names,
            &self.inner.params,
            &self.inner.hac_std_errors,
            &self.inner.t_values,
            &self.inner.p_values,
            vec!["Standard errors: Newey-West HAC.".to_owned()],
        ))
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
            "MidasResult(weight='{}', k_lags={}, n_obs={}, r2={:.4}, converged={})",
            midas_weight_str(self.inner.weight),
            self.inner.k_lags,
            self.inner.n_obs,
            self.inner.r_squared,
            self.inner.converged
        )
    }
}

// ----------------------------------------------------------------------------
// 11. ArdlResult
// ----------------------------------------------------------------------------

const ARDL_KEYS: &[&str] = &[
    "p",
    "q",
    "case",
    "n_obs",
    "ect_coef",
    "ect_se",
    "long_run_coefs",
    "long_run_se",
    "long_run_vcov",
    "uecm_param_names",
    "uecm_params",
    "uecm_se",
    "residuals",
    "sigma2",
    "r_squared",
    "log_likelihood",
    "aic",
    "bic",
    "bounds_test",
];

/// Frozen Pesaran-Shin-Smith (2001) ARDL-ECM + cointegration bounds test result.
#[pyclass(frozen, mapping, name = "ArdlResult", module = "statoxide.tsa")]
pub(crate) struct PyArdlResult {
    inner: ArdlFit,
}

impl PyReadonlyMapping for PyArdlResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ARDL_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("p", self.inner.p)?;
        d.set_item("q", vec_usize_to_pyarray1(py, self.inner.q.clone())?)?;
        d.set_item("case", ardl_case_str(self.inner.case))?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("ect_coef", self.inner.ect_coef)?;
        d.set_item("ect_se", self.inner.ect_se)?;
        d.set_item(
            "long_run_coefs",
            vec_f64_to_pyarray1(py, self.inner.long_run_coefs.clone()),
        )?;
        d.set_item(
            "long_run_se",
            vec_f64_to_pyarray1(py, self.inner.long_run_se.clone()),
        )?;
        d.set_item(
            "long_run_vcov",
            mat_to_pyarray2(py, self.inner.long_run_vcov.as_ref())?,
        )?;
        d.set_item("uecm_param_names", self.inner.uecm_param_names.clone())?;
        d.set_item(
            "uecm_params",
            vec_f64_to_pyarray1(py, self.inner.uecm_params.clone()),
        )?;
        d.set_item(
            "uecm_se",
            vec_f64_to_pyarray1(py, self.inner.uecm_se.clone()),
        )?;
        d.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        d.set_item("sigma2", self.inner.sigma2)?;
        d.set_item("r_squared", self.inner.r_squared)?;
        d.set_item("log_likelihood", self.inner.log_likelihood)?;
        d.set_item("aic", self.inner.aic)?;
        d.set_item("bic", self.inner.bic)?;
        d.set_item(
            "bounds_test",
            ardl_bounds_to_dict(py, &self.inner.bounds_test)?,
        )?;
        Ok(d)
    }
}

#[pymethods]
impl PyArdlResult {
    #[getter]
    fn p(&self) -> usize {
        self.inner.p
    }

    #[getter]
    fn q<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.q.clone())
    }

    #[getter]
    fn case(&self) -> &'static str {
        ardl_case_str(self.inner.case)
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn ect_coef(&self) -> f64 {
        self.inner.ect_coef
    }

    #[getter]
    fn ect_se(&self) -> f64 {
        self.inner.ect_se
    }

    #[getter]
    fn long_run_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.long_run_coefs.clone())
    }

    #[getter]
    fn long_run_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.long_run_se.clone())
    }

    #[getter]
    fn long_run_vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.long_run_vcov.as_ref())
    }

    #[getter]
    fn uecm_param_names(&self) -> Vec<String> {
        self.inner.uecm_param_names.clone()
    }

    #[getter]
    fn uecm_params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.uecm_params.clone())
    }

    #[getter]
    fn uecm_se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.uecm_se.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn r_squared(&self) -> f64 {
        self.inner.r_squared
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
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
    fn bounds_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        ardl_bounds_to_dict(py, &self.inner.bounds_test)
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
            "ArdlResult(p={}, q={:?}, case='{}', f_stat={:.4}, n_obs={})",
            self.inner.p,
            self.inner.q,
            ardl_case_str(self.inner.case),
            self.inner.bounds_test.f_stat,
            self.inner.n_obs
        )
    }
}

// ----------------------------------------------------------------------------
// 12. PolitisWhiteResult
// ----------------------------------------------------------------------------

const POLITIS_WHITE_KEYS: &[&str] = &[
    "stationary_block_length",
    "circular_block_length",
    "bandwidth_m",
    "spectral_g",
    "long_run_var_c0",
];

/// Frozen Politis-White (2004) / Patton-Politis-White (2009) optimal block-length result.
#[pyclass(frozen, mapping, name = "PolitisWhiteResult", module = "statoxide.tsa")]
pub(crate) struct PyPolitisWhiteResult {
    inner: PolitisWhiteResult,
}

impl PyReadonlyMapping for PyPolitisWhiteResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(POLITIS_WHITE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "stationary_block_length",
            self.inner.stationary_block_length,
        )?;
        d.set_item("circular_block_length", self.inner.circular_block_length)?;
        d.set_item("bandwidth_m", self.inner.bandwidth_m)?;
        d.set_item("spectral_g", self.inner.spectral_g)?;
        d.set_item("long_run_var_c0", self.inner.long_run_var_c0)?;
        Ok(d)
    }
}

#[pymethods]
impl PyPolitisWhiteResult {
    #[getter]
    fn stationary_block_length(&self) -> f64 {
        self.inner.stationary_block_length
    }

    #[getter]
    fn circular_block_length(&self) -> f64 {
        self.inner.circular_block_length
    }

    #[getter]
    fn bandwidth_m(&self) -> usize {
        self.inner.bandwidth_m
    }

    #[getter]
    fn spectral_g(&self) -> f64 {
        self.inner.spectral_g
    }

    #[getter]
    fn long_run_var_c0(&self) -> f64 {
        self.inner.long_run_var_c0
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
            "PolitisWhiteResult(b_sb={:.3}, b_cb={:.3}, M={})",
            self.inner.stationary_block_length,
            self.inner.circular_block_length,
            self.inner.bandwidth_m
        )
    }
}

// ----------------------------------------------------------------------------
// 13. DieboldMarianoResult
// ----------------------------------------------------------------------------

const DIEBOLD_MARIANO_KEYS: &[&str] = &[
    "statistic",
    "p_value",
    "mean_loss_diff",
    "lrv",
    "df",
    "used_bartlett_fallback",
    "hln_corrected",
];

/// Frozen Diebold-Mariano / Harvey-Leybourne-Newbold predictive accuracy test result.
#[pyclass(
    frozen,
    mapping,
    name = "DieboldMarianoResult",
    module = "statoxide.tsa"
)]
pub(crate) struct PyDieboldMarianoResult {
    inner: DieboldMarianoResult,
}

impl PyReadonlyMapping for PyDieboldMarianoResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DIEBOLD_MARIANO_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("statistic", self.inner.statistic)?;
        d.set_item("p_value", self.inner.p_value)?;
        d.set_item("mean_loss_diff", self.inner.mean_loss_diff)?;
        d.set_item("lrv", self.inner.lrv)?;
        d.set_item("df", self.inner.df)?;
        d.set_item("used_bartlett_fallback", self.inner.used_bartlett_fallback)?;
        d.set_item("hln_corrected", self.inner.hln_corrected)?;
        Ok(d)
    }
}

#[pymethods]
impl PyDieboldMarianoResult {
    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn mean_loss_diff(&self) -> f64 {
        self.inner.mean_loss_diff
    }

    #[getter]
    fn lrv(&self) -> f64 {
        self.inner.lrv
    }

    #[getter]
    fn df(&self) -> usize {
        self.inner.df
    }

    #[getter]
    fn used_bartlett_fallback(&self) -> bool {
        self.inner.used_bartlett_fallback
    }

    #[getter]
    fn hln_corrected(&self) -> bool {
        self.inner.hln_corrected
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
            "DieboldMarianoResult(statistic={:.4}, p_value={:.4}, df={})",
            self.inner.statistic, self.inner.p_value, self.inner.df
        )
    }
}

// ----------------------------------------------------------------------------
// 14. ClarkWestResult
// ----------------------------------------------------------------------------

const CLARK_WEST_KEYS: &[&str] = &["statistic", "p_value", "mean_adj_diff", "lrv", "n_obs"];

/// Frozen Clark-West (2007) nested predictive accuracy test result.
#[pyclass(frozen, mapping, name = "ClarkWestResult", module = "statoxide.tsa")]
pub(crate) struct PyClarkWestResult {
    inner: ClarkWestResult,
}

impl PyReadonlyMapping for PyClarkWestResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CLARK_WEST_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("statistic", self.inner.statistic)?;
        d.set_item("p_value", self.inner.p_value)?;
        d.set_item("mean_adj_diff", self.inner.mean_adj_diff)?;
        d.set_item("lrv", self.inner.lrv)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        Ok(d)
    }
}

#[pymethods]
impl PyClarkWestResult {
    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn mean_adj_diff(&self) -> f64 {
        self.inner.mean_adj_diff
    }

    #[getter]
    fn lrv(&self) -> f64 {
        self.inner.lrv
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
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
            "ClarkWestResult(statistic={:.4}, p_value={:.4}, n_obs={})",
            self.inner.statistic, self.inner.p_value, self.inner.n_obs
        )
    }
}

// ----------------------------------------------------------------------------
// 15. VarKupiecResult
// ----------------------------------------------------------------------------

const VAR_KUPIEC_KEYS: &[&str] = &[
    "lr_uc",
    "p_value",
    "n_exceedances",
    "n_obs",
    "empirical_rate",
    "expected_rate",
];

/// Frozen Kupiec (1995) Value-at-Risk unconditional coverage test result.
#[pyclass(frozen, mapping, name = "VarKupiecResult", module = "statoxide.tsa")]
pub(crate) struct PyVarKupiecResult {
    inner: VarKupiecResult,
}

impl PyReadonlyMapping for PyVarKupiecResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(VAR_KUPIEC_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("lr_uc", self.inner.lr_uc)?;
        d.set_item("p_value", self.inner.p_value)?;
        d.set_item("n_exceedances", self.inner.n_exceedances)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("empirical_rate", self.inner.empirical_rate)?;
        d.set_item("expected_rate", self.inner.expected_rate)?;
        Ok(d)
    }
}

#[pymethods]
impl PyVarKupiecResult {
    #[getter]
    fn lr_uc(&self) -> f64 {
        self.inner.lr_uc
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn n_exceedances(&self) -> usize {
        self.inner.n_exceedances
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn empirical_rate(&self) -> f64 {
        self.inner.empirical_rate
    }

    #[getter]
    fn expected_rate(&self) -> f64 {
        self.inner.expected_rate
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
            "VarKupiecResult(lr_uc={:.4}, p_value={:.4}, n_exceedances={}/{})",
            self.inner.lr_uc, self.inner.p_value, self.inner.n_exceedances, self.inner.n_obs
        )
    }
}

// ----------------------------------------------------------------------------
// 16. VarChristoffersenResult
// ----------------------------------------------------------------------------

const VAR_CHRISTOFFERSEN_KEYS: &[&str] = &[
    "lr_uc",
    "p_value_uc",
    "lr_ind",
    "p_value_ind",
    "lr_cc",
    "p_value_cc",
    "n_exceedances",
    "n_obs",
    "transitions",
];

/// Frozen Christoffersen (1998) Markov independence & conditional VaR coverage test result.
#[pyclass(
    frozen,
    mapping,
    name = "VarChristoffersenResult",
    module = "statoxide.tsa"
)]
pub(crate) struct PyVarChristoffersenResult {
    inner: VarChristoffersenResult,
}

impl PyVarChristoffersenResult {
    fn transitions_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let t = self.inner.transitions;
        let rows = vec![
            vec![
                i64::try_from(t[0][0])
                    .map_err(|_| PyValueError::new_err("transition count exceeds i64"))?,
                i64::try_from(t[0][1])
                    .map_err(|_| PyValueError::new_err("transition count exceeds i64"))?,
            ],
            vec![
                i64::try_from(t[1][0])
                    .map_err(|_| PyValueError::new_err("transition count exceeds i64"))?,
                i64::try_from(t[1][1])
                    .map_err(|_| PyValueError::new_err("transition count exceeds i64"))?,
            ],
        ];
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

impl PyReadonlyMapping for PyVarChristoffersenResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(VAR_CHRISTOFFERSEN_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("lr_uc", self.inner.lr_uc)?;
        d.set_item("p_value_uc", self.inner.p_value_uc)?;
        d.set_item("lr_ind", self.inner.lr_ind)?;
        d.set_item("p_value_ind", self.inner.p_value_ind)?;
        d.set_item("lr_cc", self.inner.lr_cc)?;
        d.set_item("p_value_cc", self.inner.p_value_cc)?;
        d.set_item("n_exceedances", self.inner.n_exceedances)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("transitions", self.transitions_array(py)?)?;
        Ok(d)
    }
}

#[pymethods]
impl PyVarChristoffersenResult {
    #[getter]
    fn lr_uc(&self) -> f64 {
        self.inner.lr_uc
    }

    #[getter]
    fn p_value_uc(&self) -> f64 {
        self.inner.p_value_uc
    }

    #[getter]
    fn lr_ind(&self) -> f64 {
        self.inner.lr_ind
    }

    #[getter]
    fn p_value_ind(&self) -> f64 {
        self.inner.p_value_ind
    }

    #[getter]
    fn lr_cc(&self) -> f64 {
        self.inner.lr_cc
    }

    #[getter]
    fn p_value_cc(&self) -> f64 {
        self.inner.p_value_cc
    }

    #[getter]
    fn n_exceedances(&self) -> usize {
        self.inner.n_exceedances
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn transitions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        self.transitions_array(py)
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
            "VarChristoffersenResult(lr_cc={:.4}, p_value_cc={:.4}, n_exceedances={}/{})",
            self.inner.lr_cc, self.inner.p_value_cc, self.inner.n_exceedances, self.inner.n_obs
        )
    }
}

// ----------------------------------------------------------------------------
// 17. EsMcNeilFreyResult
// ----------------------------------------------------------------------------

const ES_MCNEIL_FREY_KEYS: &[&str] = &[
    "statistic",
    "p_value_t",
    "p_value_boot",
    "mean_exceedance_resid",
    "n_exceedances",
];

/// Frozen McNeil-Frey (2000) Expected Shortfall exceedance-residual backtest result.
#[pyclass(frozen, mapping, name = "EsMcNeilFreyResult", module = "statoxide.tsa")]
pub(crate) struct PyEsMcNeilFreyResult {
    inner: EsMcNeilFreyResult,
}

impl PyReadonlyMapping for PyEsMcNeilFreyResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ES_MCNEIL_FREY_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("statistic", self.inner.statistic)?;
        d.set_item("p_value_t", self.inner.p_value_t)?;
        d.set_item("p_value_boot", self.inner.p_value_boot)?;
        d.set_item("mean_exceedance_resid", self.inner.mean_exceedance_resid)?;
        d.set_item("n_exceedances", self.inner.n_exceedances)?;
        Ok(d)
    }
}

#[pymethods]
impl PyEsMcNeilFreyResult {
    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn p_value_t(&self) -> f64 {
        self.inner.p_value_t
    }

    #[getter]
    fn p_value_boot(&self) -> Option<f64> {
        self.inner.p_value_boot
    }

    #[getter]
    fn mean_exceedance_resid(&self) -> f64 {
        self.inner.mean_exceedance_resid
    }

    #[getter]
    fn n_exceedances(&self) -> usize {
        self.inner.n_exceedances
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
            "EsMcNeilFreyResult(statistic={:.4}, p_value_t={:.4}, n_exceedances={})",
            self.inner.statistic, self.inner.p_value_t, self.inner.n_exceedances
        )
    }
}

// ----------------------------------------------------------------------------
// 18. EsAcerbiSzekelyResult
// ----------------------------------------------------------------------------

const ES_ACERBI_SZEKELY_KEYS: &[&str] = &[
    "z1",
    "p_value_z1",
    "z2",
    "p_value_z2",
    "n_exceedances",
    "n_obs",
];

/// Frozen Acerbi-Szekely (2014) Z1/Z2 Expected Shortfall backtest result.
#[pyclass(
    frozen,
    mapping,
    name = "EsAcerbiSzekelyResult",
    module = "statoxide.tsa"
)]
pub(crate) struct PyEsAcerbiSzekelyResult {
    inner: EsAcerbiSzekelyResult,
}

impl PyReadonlyMapping for PyEsAcerbiSzekelyResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ES_ACERBI_SZEKELY_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("z1", self.inner.z1)?;
        d.set_item("p_value_z1", self.inner.p_value_z1)?;
        d.set_item("z2", self.inner.z2)?;
        d.set_item("p_value_z2", self.inner.p_value_z2)?;
        d.set_item("n_exceedances", self.inner.n_exceedances)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        Ok(d)
    }
}

#[pymethods]
impl PyEsAcerbiSzekelyResult {
    #[getter]
    fn z1(&self) -> Option<f64> {
        self.inner.z1
    }

    #[getter]
    fn p_value_z1(&self) -> Option<f64> {
        self.inner.p_value_z1
    }

    #[getter]
    fn z2(&self) -> f64 {
        self.inner.z2
    }

    #[getter]
    fn p_value_z2(&self) -> Option<f64> {
        self.inner.p_value_z2
    }

    #[getter]
    fn n_exceedances(&self) -> usize {
        self.inner.n_exceedances
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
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
            "EsAcerbiSzekelyResult(z1={:?}, z2={:.4}, n_exceedances={}/{})",
            self.inner.z1, self.inner.z2, self.inner.n_exceedances, self.inner.n_obs
        )
    }
}

// ----------------------------------------------------------------------------
// 19. DfmMqResult
// ----------------------------------------------------------------------------

const DFM_MQ_KEYS: &[&str] = &[
    "loadings_monthly",
    "loadings_quarterly",
    "factor_ar",
    "factor_cov",
    "obs_noise_var",
    "means",
    "smoothed_factors",
    "nowcasts",
    "log_likelihood",
    "aic",
    "bic",
    "iterations",
    "converged",
];

/// Frozen Mixed-Frequency Monthly/Quarterly Dynamic Factor Model result (`fit_dfm_mq`).
#[pyclass(frozen, mapping, name = "DfmMqResult", module = "statoxide.tsa")]
pub(crate) struct PyDfmMqResult {
    inner: DfmMqFit,
}

impl PyReadonlyMapping for PyDfmMqResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DFM_MQ_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "loadings_monthly",
            mat_to_pyarray2(py, self.inner.loadings_monthly.as_ref())?,
        )?;
        d.set_item(
            "loadings_quarterly",
            mat_to_pyarray2(py, self.inner.loadings_quarterly.as_ref())?,
        )?;
        d.set_item("factor_ar", vec_mat_to_pyarray3(py, &self.inner.factor_ar)?)?;
        d.set_item(
            "factor_cov",
            mat_to_pyarray2(py, self.inner.factor_cov.as_ref())?,
        )?;
        d.set_item(
            "obs_noise_var",
            vec_f64_to_pyarray1(py, self.inner.obs_noise_var.clone()),
        )?;
        d.set_item("means", vec_f64_to_pyarray1(py, self.inner.means.clone()))?;
        d.set_item(
            "smoothed_factors",
            mat_to_pyarray2(py, self.inner.smoothed_factors.as_ref())?,
        )?;
        d.set_item(
            "nowcasts",
            mat_to_pyarray2(py, self.inner.nowcasts.as_ref())?,
        )?;
        d.set_item("log_likelihood", self.inner.log_likelihood)?;
        d.set_item("aic", self.inner.aic)?;
        d.set_item("bic", self.inner.bic)?;
        d.set_item("iterations", self.inner.iterations)?;
        d.set_item("converged", self.inner.converged)?;
        Ok(d)
    }
}

#[pymethods]
impl PyDfmMqResult {
    #[getter]
    fn loadings_monthly<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.loadings_monthly.as_ref())
    }

    #[getter]
    fn loadings_quarterly<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.loadings_quarterly.as_ref())
    }

    #[getter]
    fn factor_ar<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        vec_mat_to_pyarray3(py, &self.inner.factor_ar)
    }

    #[getter]
    fn factor_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.factor_cov.as_ref())
    }

    #[getter]
    fn obs_noise_var<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.obs_noise_var.clone())
    }

    #[getter]
    fn means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.means.clone())
    }

    #[getter]
    fn smoothed_factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.smoothed_factors.as_ref())
    }

    #[getter]
    fn nowcasts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.nowcasts.as_ref())
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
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
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    /// Forecast all monthly and quarterly series `steps` months ahead in original units.
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] steps: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = &self.inner;
        let fc = py.detach(|| inner.forecast(steps)).map_err(so_err_to_py)?;
        ss_forecast_to_dict(py, fc)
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
            "DfmMqResult(n_monthly={}, n_quarterly={}, n_factors={}, converged={})",
            self.inner.loadings_monthly.nrows(),
            self.inner.loadings_quarterly.nrows(),
            self.inner.smoothed_factors.ncols(),
            self.inner.converged
        )
    }
}

// ----------------------------------------------------------------------------
// Wave B3 Top-level Python Functions
// ----------------------------------------------------------------------------

/// Fit Classical Croston (1972) intermittent demand model (`alpha=0.1` when omitted).
#[pyfunction]
#[pyo3(signature = (y, alpha = None))]
fn fit_croston_classic(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] alpha: Option<f64>,
) -> PyResult<PyIntermittentFitResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let inner = py
        .detach(|| match alpha {
            Some(a) => CrostonClassic::fit(ys, a),
            None => CrostonClassic::fit_default(ys),
        })
        .map_err(so_err_to_py)?;
    Ok(PyIntermittentFitResult { inner })
}

/// Fit Syntetos-Boylan Approximation (2005) bias-corrected Croston model (`alpha=0.1` when omitted).
#[pyfunction]
#[pyo3(signature = (y, alpha = None))]
fn fit_croston_sba(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] alpha: Option<f64>,
) -> PyResult<PyIntermittentFitResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let inner = py
        .detach(|| match alpha {
            Some(a) => CrostonSba::fit(ys, a),
            None => CrostonSba::fit_default(ys),
        })
        .map_err(so_err_to_py)?;
    Ok(PyIntermittentFitResult { inner })
}

/// Fit Teunter-Syntetos-Babai (2011) intermittent demand model (`alpha_d=0.2, alpha_p=0.2` when omitted).
#[pyfunction]
#[pyo3(signature = (y, alpha_d = None, alpha_p = None))]
fn fit_tsb(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] alpha_d: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] alpha_p: Option<f64>,
) -> PyResult<PyIntermittentFitResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let inner = py
        .detach(|| match (alpha_d, alpha_p) {
            (None, None) => Tsb::fit_default(ys),
            (ad, ap) => Tsb::fit(ys, ad.unwrap_or(0.2), ap.unwrap_or(0.2)),
        })
        .map_err(so_err_to_py)?;
    Ok(PyIntermittentFitResult { inner })
}

/// Fit ADIDA (Aggregate-Disaggregate Intermittent Demand Approach, Nikolopoulos et al. 2011).
#[pyfunction]
fn fit_adida(py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<PyIntermittentFitResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let inner = py.detach(|| Adida::fit(ys)).map_err(so_err_to_py)?;
    Ok(PyIntermittentFitResult { inner })
}

/// Fit IMAPA (Intermittent Multiple Aggregation Prediction Algorithm, Syntetos & Boylan 2021).
#[pyfunction]
fn fit_imapa(py: Python<'_>, y: &Bound<'_, PyAny>) -> PyResult<PyIntermittentFitResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let inner = py.detach(|| Imapa::fit(ys)).map_err(so_err_to_py)?;
    Ok(PyIntermittentFitResult { inner })
}

/// Fit Complex Exponential Smoothing (`AutoCes`, Svetunkov, Kourentzes & Ord 2022).
#[pyfunction]
#[pyo3(signature = (y, period = 1, seasonality = None, max_iter = 200))]
fn fit_auto_ces(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] period: usize,
    seasonality: Option<&str>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
) -> PyResult<PyAutoCesResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let mut builder = AutoCesConfig::builder()
        .with_period(period)
        .with_max_iter(max_iter);
    if let Some(s) = seasonality {
        builder = builder.with_seasonality(parse_ces_seasonality(s)?);
    }
    let cfg = builder.build().map_err(so_err_to_py)?;
    let inner = py.detach(|| AutoCes::fit(ys, &cfg)).map_err(so_err_to_py)?;
    Ok(PyAutoCesResult { inner })
}

/// Fit TBATS multi-seasonal Box-Cox trigonometric ARMA state-space model (De Livera et al. 2011).
#[pyfunction]
#[pyo3(signature = (
    y,
    seasonal_periods = None,
    use_box_cox = None,
    use_trend = None,
    use_damped_trend = None,
    use_arma_errors = true,
    bias_adjust = true,
    max_harmonics = None,
    max_iter = 250,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full TbatsConfig builder surface"
)]
fn fit_tbats(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    seasonal_periods: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_opt_strict_bool_py)] use_box_cox: Option<bool>,
    #[pyo3(from_py_with = extract_opt_strict_bool_py)] use_trend: Option<bool>,
    #[pyo3(from_py_with = extract_opt_strict_bool_py)] use_damped_trend: Option<bool>,
    #[pyo3(from_py_with = extract_strict_bool_py)] use_arma_errors: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] bias_adjust: bool,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_harmonics: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
) -> PyResult<PyTbatsResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let mut builder = TbatsConfig::builder()
        .with_arma_errors(use_arma_errors)
        .with_bias_adjust(bias_adjust)
        .with_max_iter(max_iter);
    if let Some(sp) = seasonal_periods {
        let periods = extract_usize_vec_no_bool(sp, "seasonal_periods")?;
        builder = builder.with_seasonal_periods(periods);
    }
    if let Some(v) = use_box_cox {
        builder = builder.with_box_cox(v);
    }
    if let Some(v) = use_trend {
        builder = builder.with_trend(v);
    }
    if let Some(v) = use_damped_trend {
        builder = builder.with_damped_trend(v);
    }
    if let Some(mh) = max_harmonics {
        builder = builder.with_max_harmonics(mh);
    }
    let cfg = builder.build().map_err(so_err_to_py)?;
    let inner = py.detach(|| Tbats::fit(ys, &cfg)).map_err(so_err_to_py)?;
    Ok(PyTbatsResult { inner })
}

/// Seasonal naive baseline forecast `y_{T+h|T} = y_{T + ((h-1) mod period) - period}`.
#[pyfunction]
#[pyo3(signature = (y, period = 1, steps = 1, alpha = 0.05))]
fn seasonal_naive_forecast(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] period: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] steps: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyForecastResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let fc = py
        .detach(|| so_tsa::seasonal_naive_forecast(ys, period, steps, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyForecastResult::from_dict(forecast_result_to_dict(
        py, fc,
    )?))
}

/// Parallel Rayon batch panel forecaster across heterogeneous Tier-B model specifications.
#[pyfunction]
#[pyo3(signature = (series, models, horizon = 1, alpha = 0.05))]
fn forecast_panel(
    py: Python<'_>,
    series: &Bound<'_, PyAny>,
    models: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] horizon: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyForecastPanelResult> {
    let panel = extract_panel_series_list(series)?;
    if models.is_instance_of::<PyDict>() || models.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "`models` must be a non-empty sequence of model names or config dicts",
        ));
    }
    let iter = models.try_iter().map_err(|_| {
        PyTypeError::new_err("`models` must be a non-empty sequence of model names or config dicts")
    })?;
    let mut specs = Vec::new();
    for item in iter {
        specs.push(parse_batch_model_spec(&item?)?);
    }
    let cfg = ForecastRunnerConfig::builder()
        .with_models(specs)
        .with_horizon(horizon)
        .with_alpha(alpha)
        .build()
        .map_err(so_err_to_py)?;
    let runner = ForecastRunner::new(cfg).map_err(so_err_to_py)?;
    let inner = py
        .detach(|| runner.forecast_panel(&panel))
        .map_err(so_err_to_py)?;
    Ok(PyForecastPanelResult { inner })
}

/// Reconcile hierarchical or grouped base forecasts (`BottomUp`, `TopDown`, `MinTrace`, `ERM`).
#[pyfunction]
#[pyo3(signature = (
    hierarchy,
    base_forecasts,
    method = "mint_shrink",
    residuals = None,
    actuals = None,
    base_in_sample = None,
    erm_lambda = 0.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full hierarchical forecast reconciliation API"
)]
fn reconcile_forecasts(
    py: Python<'_>,
    hierarchy: &Bound<'_, PyAny>,
    base_forecasts: &Bound<'_, PyAny>,
    method: &str,
    residuals: Option<&Bound<'_, PyAny>>,
    actuals: Option<&Bound<'_, PyAny>>,
    base_in_sample: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] erm_lambda: f64,
) -> PyResult<PyReconcileResult> {
    let hmat = extract_hierarchy_matrix(hierarchy)?;
    let bh = Array2F64::extract(base_forecasts)?;
    let rh = match residuals {
        Some(r) => Some(Array2F64::extract(r)?),
        None => None,
    };
    let ah = match actuals {
        Some(a) => Some(Array2F64::extract(a)?),
        None => None,
    };
    let bih = match base_in_sample {
        Some(b) => Some(Array2F64::extract(b)?),
        None => None,
    };
    let bref = bh.as_mat_ref()?;
    let rref = match &rh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let aref = match &ah {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let biref = match &bih {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let rm = parse_reconcile_method(method, erm_lambda)?;
    let inner = py
        .detach(|| so_tsa::reconcile_forecasts(&hmat, bref, rm, rref, aref, biref))
        .map_err(so_err_to_py)?;
    Ok(PyReconcileResult { inner })
}

/// Coherent probabilistic forecast reconciliation via `PERMBU` (Taieb, Taylor & Hyndman 2017).
#[pyfunction]
#[pyo3(signature = (hierarchy, marginal_samples, residuals, seed = None))]
fn reconcile_permbu(
    py: Python<'_>,
    hierarchy: &Bound<'_, PyAny>,
    marginal_samples: &Bound<'_, PyAny>,
    residuals: &Bound<'_, PyAny>,
    seed: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyPermbuResult> {
    let hmat = extract_hierarchy_matrix(hierarchy)?;
    let sample_mats = extract_marginal_samples_3d(marginal_samples)?;
    let rh = Array2F64::extract(residuals)?;
    let rref = rh.as_mat_ref()?;
    let seed_val = match seed {
        Some(s) if !s.is_none() => Some(extract_u64_no_bool_py(s)?),
        _ => None,
    };
    let inner = py
        .detach(|| {
            let refs: Vec<_> = sample_mats.iter().map(Mat::as_ref).collect();
            so_tsa::reconcile_permbu(&hmat, &refs, rref, seed_val)
        })
        .map_err(so_err_to_py)?;
    Ok(PyPermbuResult { inner })
}

/// Pruned Exact Linear Time (`PELT`) offline changepoint detection (Killick et al. 2012).
#[pyfunction]
#[pyo3(signature = (
    data,
    cost = "l2",
    penalty = None,
    min_size = 2,
    var_floor = 1e-6,
    gamma = None,
    clip_exponent = false,
    nystrom_threshold = 4096,
    nystrom_rank = 256,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full PELT cost and penalty configuration"
)]
fn pelt_detect(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cost: &str,
    penalty: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] min_size: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] var_floor: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] gamma: Option<f64>,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_exponent: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] nystrom_threshold: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] nystrom_rank: usize,
) -> PyResult<PyChangepointResult> {
    let dh = extract_design_2d(data)?;
    let dref = dh.as_mat_ref()?;
    let cpd_cost = parse_cpd_cost(
        cost,
        var_floor,
        gamma,
        clip_exponent,
        nystrom_threshold,
        nystrom_rank,
    )?;
    let cpd_pen = match penalty {
        Some(p) => parse_cpd_penalty(p)?,
        None => CpdPenalty::Bic,
    };
    let inner = py
        .detach(|| so_tsa::pelt_detect(dref, cpd_cost, cpd_pen, min_size))
        .map_err(so_err_to_py)?;
    Ok(PyChangepointResult { inner })
}

/// Binary Segmentation offline changepoint detection.
#[pyfunction]
#[pyo3(signature = (
    data,
    cost = "l2",
    penalty = None,
    min_size = 2,
    max_bkps = None,
    var_floor = 1e-6,
    gamma = None,
    clip_exponent = false,
    nystrom_threshold = 4096,
    nystrom_rank = 256,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full Binary Segmentation cost, penalty, and cap configuration"
)]
fn binseg_detect(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    cost: &str,
    penalty: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] min_size: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_bkps: Option<usize>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] var_floor: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] gamma: Option<f64>,
    #[pyo3(from_py_with = extract_strict_bool_py)] clip_exponent: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] nystrom_threshold: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] nystrom_rank: usize,
) -> PyResult<PyChangepointResult> {
    let dh = extract_design_2d(data)?;
    let dref = dh.as_mat_ref()?;
    let cpd_cost = parse_cpd_cost(
        cost,
        var_floor,
        gamma,
        clip_exponent,
        nystrom_threshold,
        nystrom_rank,
    )?;
    let cpd_pen = match penalty {
        Some(p) => parse_cpd_penalty(p)?,
        None => CpdPenalty::Bic,
    };
    let inner = py
        .detach(|| so_tsa::binseg_detect(dref, cpd_cost, cpd_pen, min_size, max_bkps))
        .map_err(so_err_to_py)?;
    Ok(PyChangepointResult { inner })
}

/// Nonparametric RBF Kernel changepoint detection (exact Gram prefix sums or Nystrom RKHS).
#[pyfunction]
#[pyo3(signature = (
    data,
    gamma = None,
    penalty = None,
    min_size = 2,
    nystrom_threshold = 4096,
    nystrom_rank = 256,
))]
fn kernel_cpd_detect(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] gamma: Option<f64>,
    penalty: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] min_size: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] nystrom_threshold: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] nystrom_rank: usize,
) -> PyResult<PyChangepointResult> {
    let dh = extract_design_2d(data)?;
    let dref = dh.as_mat_ref()?;
    let cpd_pen = match penalty {
        Some(p) => parse_cpd_penalty(p)?,
        None => CpdPenalty::Bic,
    };
    let inner = py
        .detach(|| {
            so_tsa::kernel_cpd_detect(
                dref,
                gamma,
                cpd_pen,
                min_size,
                nystrom_threshold,
                nystrom_rank,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyChangepointResult { inner })
}

/// Exact log-space Bayesian Online Changepoint Detection (`BOCPD`, Adams & MacKay 2007).
#[pyfunction]
#[pyo3(signature = (
    y,
    model = "normal",
    hazard = 0.01,
    prune_tol = 1e-6,
    cp_threshold = 0.5,
    mu0 = 0.0,
    kappa0 = 1.0,
    alpha0 = 1.0,
    beta0 = 1.0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches BOCPD prior hyperparameters and online pruning controls"
)]
fn bocpd_detect(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    model: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] hazard: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] prune_tol: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] cp_threshold: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] mu0: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] kappa0: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha0: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] beta0: f64,
) -> PyResult<PyBocpdResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let bmodel = parse_bocpd_model(model, mu0, kappa0, alpha0, beta0)?;
    let inner = py
        .detach(|| so_tsa::bocpd_detect(ys, bmodel, hazard, prune_tol, cp_threshold))
        .map_err(so_err_to_py)?;
    Ok(PyBocpdResult { inner })
}

/// Fit Mixed Data Sampling (`MIDAS`) nonlinear least squares regression with HAC SEs.
#[pyfunction]
#[pyo3(signature = (
    y,
    x_hf,
    z_lf = None,
    weight = "exp_almon",
    degree = 2,
    include_intercept = true,
    hac_lags = None,
    max_iter = 250,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full MidasConfig surface"
)]
fn fit_midas(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x_hf: &Bound<'_, PyAny>,
    z_lf: Option<&Bound<'_, PyAny>>,
    weight: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] degree: usize,
    #[pyo3(from_py_with = extract_strict_bool_py)] include_intercept: bool,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] hac_lags: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
) -> PyResult<PyMidasResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x_hf)?;
    let zh = match z_lf {
        Some(z) => Some(extract_design_2d(z)?),
        None => None,
    };
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let zref = match &zh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let mut builder = MidasConfig::builder()
        .with_weight(parse_midas_weight(weight, degree)?)
        .with_intercept(include_intercept)
        .with_max_iter(max_iter);
    if let Some(hl) = hac_lags {
        builder = builder.with_hac_lags(hl);
    }
    let cfg = builder.build().map_err(so_err_to_py)?;
    let inner = py
        .detach(|| MidasModel::fit(ys, xref, zref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMidasResult { inner })
}

/// Fit Pesaran, Shin & Smith (2001) ARDL-ECM with Cases I-V cointegration bounds test.
#[pyfunction]
#[pyo3(signature = (
    y,
    x,
    max_p = 4,
    max_q = 4,
    p = None,
    q = None,
    case = "case_iii",
    criterion = "bic",
    mc_reps = 0,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full ArdlConfig builder surface"
)]
fn fit_ardl(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_p: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_q: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] p: Option<usize>,
    q: Option<&Bound<'_, PyAny>>,
    case: &str,
    criterion: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] mc_reps: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyArdlResult> {
    let yh = Array1F64::extract(y)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let xref = xh.as_mat_ref()?;
    let mut builder = ArdlConfig::builder()
        .with_max_p(max_p)
        .with_max_q(max_q)
        .with_case(parse_ardl_case(case)?)
        .with_criterion(parse_auto_arima_criterion(criterion)?)
        .with_mc_reps(mc_reps, seed);
    if let Some(p_val) = p {
        builder = builder.with_p(p_val);
    }
    if let Some(q_obj) = q {
        let q_vec = extract_usize_vec_no_bool(q_obj, "q")?;
        builder = builder.with_q(q_vec);
    }
    let cfg = builder.build().map_err(so_err_to_py)?;
    let inner = py
        .detach(|| ArdlModel::fit(ys, xref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyArdlResult { inner })
}

/// Politis-White (2004) / Patton-Politis-White (2009) automatic optimal block-length selector.
#[pyfunction]
fn politis_white_block_length(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyPolitisWhiteResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let inner = py
        .detach(|| so_tsa::politis_white_block_length(ys))
        .map_err(so_err_to_py)?;
    Ok(PyPolitisWhiteResult { inner })
}

/// Diebold-Mariano (1995) predictive accuracy test with Harvey-Leybourne-Newbold (1997) correction.
#[pyfunction]
#[pyo3(signature = (
    e1,
    e2,
    horizon = 1,
    loss = "squared",
    power = None,
    hln_correction = true,
    use_bartlett = false,
    alternative = "two-sided",
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full Diebold-Mariano HLN predictive accuracy test options"
)]
fn diebold_mariano_test(
    py: Python<'_>,
    e1: &Bound<'_, PyAny>,
    e2: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] horizon: usize,
    loss: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] power: Option<f64>,
    #[pyo3(from_py_with = extract_strict_bool_py)] hln_correction: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] use_bartlett: bool,
    alternative: &str,
) -> PyResult<PyDieboldMarianoResult> {
    let e1h = Array1F64::extract(e1)?;
    let e2h = Array1F64::extract(e2)?;
    let e1s = e1h.as_slice()?;
    let e2s = e2h.as_slice()?;
    let dm_loss = parse_dm_loss(loss, power)?;
    let alt = parse_tsa_alternative(alternative)?;
    let inner = py
        .detach(|| {
            so_tsa::diebold_mariano_test(
                e1s,
                e2s,
                horizon,
                dm_loss,
                hln_correction,
                use_bartlett,
                alt,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDieboldMarianoResult { inner })
}

/// Clark & West (2007) MSPE-adjusted predictive accuracy test for nested models.
#[pyfunction]
#[pyo3(signature = (y, y_hat1, y_hat2, horizon = 1))]
fn clark_west_test(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    y_hat1: &Bound<'_, PyAny>,
    y_hat2: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] horizon: usize,
) -> PyResult<PyClarkWestResult> {
    let yh = Array1F64::extract(y)?;
    let h1 = Array1F64::extract(y_hat1)?;
    let h2 = Array1F64::extract(y_hat2)?;
    let ys = yh.as_slice()?;
    let y1s = h1.as_slice()?;
    let y2s = h2.as_slice()?;
    let inner = py
        .detach(|| so_tsa::clark_west_test(ys, y1s, y2s, horizon))
        .map_err(so_err_to_py)?;
    Ok(PyClarkWestResult { inner })
}

/// Kupiec (1995) Proportion-of-Failures unconditional Value-at-Risk coverage test.
#[pyfunction]
#[pyo3(signature = (losses, var_forecasts, alpha_tail = 0.05))]
fn var_kupiec_test(
    py: Python<'_>,
    losses: &Bound<'_, PyAny>,
    var_forecasts: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha_tail: f64,
) -> PyResult<PyVarKupiecResult> {
    let lh = Array1F64::extract(losses)?;
    let vh = Array1F64::extract(var_forecasts)?;
    let ls = lh.as_slice()?;
    let vs = vh.as_slice()?;
    let inner = py
        .detach(|| so_tsa::var_kupiec_test(ls, vs, alpha_tail))
        .map_err(so_err_to_py)?;
    Ok(PyVarKupiecResult { inner })
}

/// Christoffersen (1998) Markov independence and joint conditional VaR coverage test.
#[pyfunction]
#[pyo3(signature = (losses, var_forecasts, alpha_tail = 0.05))]
fn var_christoffersen_test(
    py: Python<'_>,
    losses: &Bound<'_, PyAny>,
    var_forecasts: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha_tail: f64,
) -> PyResult<PyVarChristoffersenResult> {
    let lh = Array1F64::extract(losses)?;
    let vh = Array1F64::extract(var_forecasts)?;
    let ls = lh.as_slice()?;
    let vs = vh.as_slice()?;
    let inner = py
        .detach(|| so_tsa::var_christoffersen_test(ls, vs, alpha_tail))
        .map_err(so_err_to_py)?;
    Ok(PyVarChristoffersenResult { inner })
}

/// McNeil & Frey (2000) Expected Shortfall exceedance-residual test (Student-t + bootstrap).
#[pyfunction]
#[pyo3(signature = (losses, var_forecasts, es_forecasts, scales = None, n_boot = 0, seed = 42))]
fn es_mcneil_frey_test(
    py: Python<'_>,
    losses: &Bound<'_, PyAny>,
    var_forecasts: &Bound<'_, PyAny>,
    es_forecasts: &Bound<'_, PyAny>,
    scales: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_boot: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyEsMcNeilFreyResult> {
    let lh = Array1F64::extract(losses)?;
    let vh = Array1F64::extract(var_forecasts)?;
    let eh = Array1F64::extract(es_forecasts)?;
    let sh = match scales {
        Some(s) => Some(Array1F64::extract(s)?),
        None => None,
    };
    let ls = lh.as_slice()?;
    let vs = vh.as_slice()?;
    let es = eh.as_slice()?;
    let ss = match &sh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let inner = py
        .detach(|| so_tsa::es_mcneil_frey_test(ls, vs, es, ss, n_boot, seed))
        .map_err(so_err_to_py)?;
    Ok(PyEsMcNeilFreyResult { inner })
}

/// Acerbi & Szekely (2014) Z1/Z2 Expected Shortfall backtest with optional null simulation p-values.
#[pyfunction]
#[pyo3(signature = (losses, var_forecasts, es_forecasts, alpha_tail = 0.05, sim_losses = None))]
fn es_acerbi_szekely_test(
    py: Python<'_>,
    losses: &Bound<'_, PyAny>,
    var_forecasts: &Bound<'_, PyAny>,
    es_forecasts: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha_tail: f64,
    sim_losses: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyEsAcerbiSzekelyResult> {
    let lh = Array1F64::extract(losses)?;
    let vh = Array1F64::extract(var_forecasts)?;
    let eh = Array1F64::extract(es_forecasts)?;
    let smh = match sim_losses {
        Some(s) => Some(Array2F64::extract(s)?),
        None => None,
    };
    let ls = lh.as_slice()?;
    let vs = vh.as_slice()?;
    let es = eh.as_slice()?;
    let smref = match &smh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let inner = py
        .detach(|| so_tsa::es_acerbi_szekely_test(ls, vs, es, alpha_tail, smref))
        .map_err(so_err_to_py)?;
    Ok(PyEsAcerbiSzekelyResult { inner })
}

/// Fit Mixed-Frequency Monthly/Quarterly Dynamic Factor Model (Mariano-Murasawa + Banbura-Modugno EM).
#[pyfunction]
#[pyo3(signature = (
    y,
    n_factors = 1,
    factor_order = 1,
    n_monthly = None,
    n_quarterly = 0,
    max_iter = 100,
    tol = 1e-4,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DfmMqConfig builder surface"
)]
fn fit_dfm_mq(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_factors: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] factor_order: usize,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_monthly: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_quarterly: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PyDfmMqResult> {
    let yh = Array2F64::extract(y)?;
    let yref = yh.as_mat_ref()?;
    let resolved_monthly = match n_monthly {
        Some(m) => m,
        None => yref.ncols().saturating_sub(n_quarterly),
    };
    let cfg = DfmMqConfig::builder()
        .with_n_factors(n_factors)
        .with_factor_order(factor_order)
        .with_frequencies(resolved_monthly, n_quarterly)
        .with_max_iter(max_iter)
        .with_tol(tol)
        .build()
        .map_err(so_err_to_py)?;
    let inner = py
        .detach(|| DynamicFactorMq::fit(yref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDfmMqResult { inner })
}

// ============================================================================
// Track 4 Slice 4D-1: Hidden Markov Models (`HmmResult`, `fit_hmm`) &
// Exponential / Sum-of-Exponentials Hawkes Processes (`HawkesResult`, `fit_hawkes`,
// `hawkes_log_likelihood_and_grad`, `simulate_hawkes`)
// ============================================================================

fn parse_hmm_init_method(name: &str) -> PyResult<HmmInitMethod> {
    match name.to_ascii_lowercase().as_str() {
        "kmeans" | "k_means" | "k-means" | "kmeans++" => Ok(HmmInitMethod::KMeans),
        "quantile" | "quantiles" => Ok(HmmInitMethod::Quantile),
        "random" => Ok(HmmInitMethod::Random),
        other => Err(PyValueError::new_err(format!(
            "invalid HMM init_method `{other}` (expected 'kmeans', 'quantile', or 'random')"
        ))),
    }
}

fn hmm_emission_label(emission: HmmEmission) -> &'static str {
    match emission {
        HmmEmission::Discrete { .. } => "discrete",
        HmmEmission::GaussianDiag { .. } => "gaussian_diag",
        HmmEmission::GaussianFull { .. } => "gaussian_full",
        HmmEmission::Poisson { .. } => "poisson",
    }
}

fn hmm_emission_n_symbols(emission: HmmEmission) -> Option<usize> {
    match emission {
        HmmEmission::Discrete { n_symbols } => Some(n_symbols),
        HmmEmission::GaussianDiag { .. }
        | HmmEmission::GaussianFull { .. }
        | HmmEmission::Poisson { .. } => None,
    }
}

fn hmm_emission_params_to_dict<'py>(
    py: Python<'py>,
    params: &HmmEmissionParams,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match params {
        HmmEmissionParams::Discrete { probs } => {
            d.set_item("kind", "discrete")?;
            d.set_item("probs", mat_to_pyarray2(py, probs.as_ref())?)?;
        }
        HmmEmissionParams::GaussianDiag { means, variances } => {
            d.set_item("kind", "gaussian_diag")?;
            d.set_item("means", mat_to_pyarray2(py, means.as_ref())?)?;
            d.set_item("variances", mat_to_pyarray2(py, variances.as_ref())?)?;
        }
        HmmEmissionParams::GaussianFull { means, covariances } => {
            d.set_item("kind", "gaussian_full")?;
            d.set_item("means", mat_to_pyarray2(py, means.as_ref())?)?;
            d.set_item("covariances", vec_mat_to_pyarray3(py, covariances)?)?;
        }
        HmmEmissionParams::Poisson { rates } => {
            d.set_item("kind", "poisson")?;
            d.set_item("rates", mat_to_pyarray2(py, rates.as_ref())?)?;
        }
    }
    Ok(d)
}

fn is_numeric_ndarray(obj: &Bound<'_, PyAny>) -> bool {
    obj.extract::<PyReadonlyArray2<'_, f64>>().is_ok()
        || obj.extract::<PyReadonlyArray2<'_, f32>>().is_ok()
        || obj.extract::<PyReadonlyArray2<'_, i64>>().is_ok()
        || obj.extract::<PyReadonlyArray2<'_, i32>>().is_ok()
        || obj.extract::<PyReadonlyArray1<'_, f64>>().is_ok()
        || obj.extract::<PyReadonlyArray1<'_, f32>>().is_ok()
        || obj.extract::<PyReadonlyArray1<'_, i64>>().is_ok()
        || obj.extract::<PyReadonlyArray1<'_, i32>>().is_ok()
}

/// Extract either a single `(T, D)` matrix (1D arrays promoted to `(T, 1)`) or a sequence of
/// independent `(T_r, D)` observation matrices for `fit_hmm` / `HmmResult.score`.
fn extract_hmm_sequences(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Mat<f64>>> {
    reject_bool_sequence(obj, name)?;
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyDict>() {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a 1D/2D numeric array or sequence of observation arrays"
        )));
    }
    // Single NumPy array fast path.
    if is_numeric_ndarray(obj) {
        let m = extract_design_2d_no_bool(obj, name)?;
        return Ok(vec![m.as_mat_ref()?.to_owned_mat()]);
    }
    // Python list/tuple: distinguish list-of-sequences from a single 1D/2D numeric list.
    if let Ok(iter) = obj.try_iter() {
        let items: Vec<Bound<'_, PyAny>> = iter.collect::<PyResult<Vec<_>>>()?;
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let first = &items[0];
        let is_multi_seq = if is_numeric_ndarray(first) {
            true
        } else if !first.is_instance_of::<PyString>()
            && let Ok(mut inner) = first.try_iter()
            && let Some(Ok(first_inner)) = inner.next()
        {
            // Nested 3D-like list: list of 2D sequences.
            !first_inner.is_instance_of::<PyString>() && first_inner.try_iter().is_ok()
        } else {
            false
        };
        if is_multi_seq {
            let mut seqs = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let m = extract_design_2d_no_bool(item, &format!("{name}[{idx}]"))?;
                seqs.push(m.as_mat_ref()?.to_owned_mat());
            }
            return Ok(seqs);
        }
    }
    let m = extract_design_2d_no_bool(obj, name)?;
    Ok(vec![m.as_mat_ref()?.to_owned_mat()])
}

fn infer_discrete_n_symbols(seqs: &[Mat<f64>]) -> PyResult<usize> {
    let mut max_sym: Option<usize> = None;
    for seq in seqs {
        for r in 0..seq.nrows() {
            for c in 0..seq.ncols() {
                let v = seq[(r, c)];
                if !v.is_finite() {
                    return Err(PyValueError::new_err(
                        "Discrete HMM observations must be finite non-negative integers",
                    ));
                }
                let rounded = v.round();
                if (v - rounded).abs() > 1e-9 || rounded < 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "Discrete HMM observation must be a non-negative integer, got {v}"
                    )));
                }
                let sym = rounded as usize;
                max_sym = Some(max_sym.map_or(sym, |cur| cur.max(sym)));
            }
        }
    }
    Ok(max_sym.map_or(0, |m| m + 1))
}

const HMM_MAPPING_KEYS: &[&str] = &[
    "n_states",
    "emission",
    "obs_dim",
    "n_symbols",
    "start_prob",
    "trans_mat",
    "emission_params",
    "emission_probs",
    "means",
    "variances",
    "covariances",
    "rates",
    "log_likelihood",
    "map_objective",
    "n_free_params",
    "n_obs",
    "n_sequences",
    "aic",
    "bic",
    "n_iter",
    "converged",
    "log_likelihood_history",
];

/// Return tuple `(observations, states)` for `HmmResult.sample`.
type HmmSampleTuple<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<i64>>);

/// Frozen Hidden Markov Model result handle returned by `fit_hmm`.
#[pyclass(frozen, mapping, name = "HmmResult", module = "statoxide.tsa")]
struct PyHmmResult {
    inner: HmmFit,
}

impl PyReadonlyMapping for PyHmmResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(HMM_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("n_states", self.inner.n_states)?;
        d.set_item("emission", hmm_emission_label(self.inner.emission))?;
        d.set_item("obs_dim", self.inner.emission.obs_dim())?;
        d.set_item("n_symbols", hmm_emission_n_symbols(self.inner.emission))?;
        d.set_item(
            "start_prob",
            PyArray1::from_slice(py, &self.inner.start_prob),
        )?;
        d.set_item(
            "trans_mat",
            mat_to_pyarray2(py, self.inner.trans_mat.as_ref())?,
        )?;
        d.set_item(
            "emission_params",
            hmm_emission_params_to_dict(py, &self.inner.emission_params)?,
        )?;
        match &self.inner.emission_params {
            HmmEmissionParams::Discrete { probs } => {
                d.set_item("emission_probs", mat_to_pyarray2(py, probs.as_ref())?)?;
                d.set_item("means", py.None())?;
                d.set_item("variances", py.None())?;
                d.set_item("covariances", py.None())?;
                d.set_item("rates", py.None())?;
            }
            HmmEmissionParams::GaussianDiag { means, variances } => {
                d.set_item("emission_probs", py.None())?;
                d.set_item("means", mat_to_pyarray2(py, means.as_ref())?)?;
                d.set_item("variances", mat_to_pyarray2(py, variances.as_ref())?)?;
                d.set_item("covariances", py.None())?;
                d.set_item("rates", py.None())?;
            }
            HmmEmissionParams::GaussianFull { means, covariances } => {
                d.set_item("emission_probs", py.None())?;
                d.set_item("means", mat_to_pyarray2(py, means.as_ref())?)?;
                d.set_item("variances", py.None())?;
                d.set_item("covariances", vec_mat_to_pyarray3(py, covariances)?)?;
                d.set_item("rates", py.None())?;
            }
            HmmEmissionParams::Poisson { rates } => {
                d.set_item("emission_probs", py.None())?;
                d.set_item("means", py.None())?;
                d.set_item("variances", py.None())?;
                d.set_item("covariances", py.None())?;
                d.set_item("rates", mat_to_pyarray2(py, rates.as_ref())?)?;
            }
        }
        d.set_item("log_likelihood", self.inner.log_likelihood)?;
        d.set_item("map_objective", self.inner.map_objective)?;
        d.set_item("n_free_params", self.inner.n_free_params)?;
        d.set_item("n_obs", self.inner.n_obs)?;
        d.set_item("n_sequences", self.inner.n_sequences)?;
        d.set_item("aic", self.inner.aic)?;
        d.set_item("bic", self.inner.bic)?;
        d.set_item("n_iter", self.inner.n_iter)?;
        d.set_item("converged", self.inner.converged)?;
        d.set_item(
            "log_likelihood_history",
            PyArray1::from_slice(py, &self.inner.log_likelihood_history),
        )?;
        Ok(d)
    }
}

#[pymethods]
impl PyHmmResult {
    #[getter]
    fn n_states(&self) -> usize {
        self.inner.n_states
    }
    #[getter]
    fn emission(&self) -> &'static str {
        hmm_emission_label(self.inner.emission)
    }
    #[getter]
    fn obs_dim(&self) -> usize {
        self.inner.emission.obs_dim()
    }
    #[getter]
    fn n_symbols(&self) -> Option<usize> {
        hmm_emission_n_symbols(self.inner.emission)
    }
    #[getter]
    fn start_prob<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.start_prob)
    }
    #[getter]
    fn trans_mat<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.trans_mat.as_ref())
    }
    #[getter]
    fn emission_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        hmm_emission_params_to_dict(py, &self.inner.emission_params)
    }
    #[getter]
    fn emission_probs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner.emission_params {
            HmmEmissionParams::Discrete { probs } => {
                Ok(mat_to_pyarray2(py, probs.as_ref())?.into_any())
            }
            _ => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn means<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner.emission_params {
            HmmEmissionParams::GaussianDiag { means, .. }
            | HmmEmissionParams::GaussianFull { means, .. } => {
                Ok(mat_to_pyarray2(py, means.as_ref())?.into_any())
            }
            _ => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn variances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner.emission_params {
            HmmEmissionParams::GaussianDiag { variances, .. } => {
                Ok(mat_to_pyarray2(py, variances.as_ref())?.into_any())
            }
            _ => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn covariances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner.emission_params {
            HmmEmissionParams::GaussianFull { covariances, .. } => {
                Ok(vec_mat_to_pyarray3(py, covariances)?.into_any())
            }
            _ => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn rates<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.inner.emission_params {
            HmmEmissionParams::Poisson { rates } => {
                Ok(mat_to_pyarray2(py, rates.as_ref())?.into_any())
            }
            _ => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }
    #[getter]
    fn map_objective(&self) -> f64 {
        self.inner.map_objective
    }
    #[getter]
    fn n_free_params(&self) -> usize {
        self.inner.n_free_params
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }
    #[getter]
    fn n_sequences(&self) -> usize {
        self.inner.n_sequences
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
    fn n_iter(&self) -> usize {
        self.inner.n_iter
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    #[getter]
    fn log_likelihood_history<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.log_likelihood_history)
    }

    /// Evaluate the exact marginal log-likelihood of a single sequence, concatenated sequence
    /// with `lengths`, or list of independent sequences.
    #[pyo3(signature = (x, lengths = None))]
    fn score(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        lengths: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        if let Some(len_obj) = lengths {
            let mat_h = extract_design_2d_no_bool(x, "x")?;
            let mat_ref = mat_h.as_mat_ref()?;
            let lens = extract_usize_vec_no_bool(len_obj, "lengths")?;
            let mut total = 0usize;
            for (idx, &l) in lens.iter().enumerate() {
                if l == 0 {
                    return Err(PyValueError::new_err(format!(
                        "lengths[{idx}] must be >= 1"
                    )));
                }
                total = total
                    .checked_add(l)
                    .ok_or_else(|| PyValueError::new_err("sum(lengths) overflowed usize"))?;
            }
            if total != mat_ref.nrows() {
                return Err(PyValueError::new_err(format!(
                    "sum(lengths)={} does not match x.shape[0]={}",
                    total,
                    mat_ref.nrows()
                )));
            }
            let d = mat_ref.ncols();
            let mut owned = Vec::with_capacity(lens.len());
            let mut off = 0usize;
            for &l in &lens {
                owned.push(Mat::from_fn(l, d, |r, c| mat_ref[(off + r, c)]));
                off += l;
            }
            let fit = &self.inner;
            return py
                .detach(|| {
                    let refs: Vec<_> = owned.iter().map(Mat::as_ref).collect();
                    fit.score_sequences(&refs)
                })
                .map_err(so_err_to_py);
        }
        let seqs = extract_hmm_sequences(x, "x")?;
        let fit = &self.inner;
        py.detach(|| {
            if seqs.len() == 1 {
                fit.score(seqs[0].as_ref())
            } else {
                let refs: Vec<_> = seqs.iter().map(Mat::as_ref).collect();
                fit.score_sequences(&refs)
            }
        })
        .map_err(so_err_to_py)
    }

    /// Decode the globally most likely hidden state sequence via exact log-space Viterbi DP.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let mh = extract_design_2d_no_bool(x, "x")?;
        let mref = mh.as_mat_ref()?;
        let fit = &self.inner;
        let path = py.detach(|| fit.predict(mref)).map_err(so_err_to_py)?;
        vec_usize_to_pyarray1(py, path)
    }

    /// Compute smoothed state posterior probabilities `(T, n_states)` via forward-backward.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mh = extract_design_2d_no_bool(x, "x")?;
        let mref = mh.as_mat_ref()?;
        let fit = &self.inner;
        let gamma = py
            .detach(|| fit.predict_proba(mref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, gamma.as_ref())
    }

    /// Deterministically simulate `(observations, states)` of length `n_steps`.
    #[pyo3(signature = (n_steps, seed = 42))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_steps: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<HmmSampleTuple<'py>> {
        let fit = &self.inner;
        let (obs, states) = py
            .detach(|| fit.sample(n_steps, seed))
            .map_err(so_err_to_py)?;
        Ok((
            mat_to_pyarray2(py, obs.as_ref())?,
            vec_usize_to_pyarray1(py, states)?,
        ))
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
            "HmmResult(n_states={}, emission='{}', n_obs={}, log_likelihood={:.4}, converged={})",
            self.inner.n_states,
            hmm_emission_label(self.inner.emission),
            self.inner.n_obs,
            self.inner.log_likelihood,
            self.inner.converged,
        )
    }
}

/// Fit a single- or multi-sequence multivariate Hidden Markov Model (`discrete`,
/// `gaussian_diag`, `gaussian_full`, or `poisson`) via parallel multi-start Baum–Welch EM.
#[pyfunction]
#[pyo3(signature = (
    x,
    n_states = 2,
    emission = "gaussian_diag",
    n_symbols = None,
    lengths = None,
    max_iter = 200,
    tol = 1e-6,
    n_init = 5,
    init_method = "kmeans",
    cov_reg = 1e-6,
    dirichlet_prior = 0.0,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full HmmConfig hyperparameters and multi-sequence input conventions"
)]
fn fit_hmm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_states: usize,
    emission: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_symbols: Option<usize>,
    lengths: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_init: usize,
    init_method: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] cov_reg: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] dirichlet_prior: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyHmmResult> {
    let init_m = parse_hmm_init_method(init_method)?;

    if let Some(len_obj) = lengths {
        let mh = extract_design_2d_no_bool(x, "x")?;
        let mref = mh.as_mat_ref()?;
        let lens = extract_usize_vec_no_bool(len_obj, "lengths")?;
        let dim = mref.ncols();
        let em = match emission.to_ascii_lowercase().as_str() {
            "discrete" | "categorical" => {
                let m = match n_symbols {
                    Some(v) => v,
                    None => infer_discrete_n_symbols(&[mref.to_owned_mat()])?,
                };
                HmmEmission::Discrete { n_symbols: m }
            }
            "gaussian_diag" | "gaussian-diag" | "diag" | "gaussian" => {
                HmmEmission::GaussianDiag { dim }
            }
            "gaussian_full" | "gaussian-full" | "full" => HmmEmission::GaussianFull { dim },
            "poisson" => HmmEmission::Poisson { dim },
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid HMM emission `{other}` (expected 'discrete', 'gaussian_diag', 'gaussian_full', or 'poisson')"
                )));
            }
        };
        let cfg = HmmConfig::new(n_states, em)
            .with_max_iter(max_iter)
            .with_tol(tol)
            .with_n_init(n_init)
            .with_init_method(init_m)
            .with_cov_reg(cov_reg)
            .with_dirichlet_prior(dirichlet_prior)
            .with_seed(seed);
        let inner = py
            .detach(|| HmmModel::fit_concatenated(mref, &lens, &cfg))
            .map_err(so_err_to_py)?;
        return Ok(PyHmmResult { inner });
    }

    let seqs = extract_hmm_sequences(x, "x")?;
    let dim = seqs.first().map_or(0, Mat::ncols);
    let em = match emission.to_ascii_lowercase().as_str() {
        "discrete" | "categorical" => {
            let m = match n_symbols {
                Some(v) => v,
                None => infer_discrete_n_symbols(&seqs)?,
            };
            HmmEmission::Discrete { n_symbols: m }
        }
        "gaussian_diag" | "gaussian-diag" | "diag" | "gaussian" => {
            HmmEmission::GaussianDiag { dim }
        }
        "gaussian_full" | "gaussian-full" | "full" => HmmEmission::GaussianFull { dim },
        "poisson" => HmmEmission::Poisson { dim },
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid HMM emission `{other}` (expected 'discrete', 'gaussian_diag', 'gaussian_full', or 'poisson')"
            )));
        }
    };
    let cfg = HmmConfig::new(n_states, em)
        .with_max_iter(max_iter)
        .with_tol(tol)
        .with_n_init(n_init)
        .with_init_method(init_m)
        .with_cov_reg(cov_reg)
        .with_dirichlet_prior(dirichlet_prior)
        .with_seed(seed);
    let inner = py
        .detach(|| {
            let refs: Vec<_> = seqs.iter().map(Mat::as_ref).collect();
            HmmModel::fit_sequences(&refs, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyHmmResult { inner })
}

fn extract_f64_scalar_or_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    reject_bool_sequence(obj, name)?;
    if let Ok(v) = extract_f64_no_bool_py(obj) {
        return Ok(vec![v]);
    }
    extract_f64_vec_no_bool(obj, name)
}

/// Extract Hawkes excitation matrices `alpha` from a 3D `(M, D, D)` array, a 2D `(D, D)` array
/// (`M = 1`), a sequence of `M` 2D `(D, D)` matrices, or a scalar float (`M = 1, D = 1`).
fn extract_hawkes_alpha(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Mat<f64>>> {
    reject_bool_sequence(obj, "alpha")?;
    if let Ok(v) = extract_f64_no_bool_py(obj) {
        return Ok(vec![Mat::from_fn(1, 1, |_, _| v)]);
    }
    if let Ok(arr3) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let shape = arr3.shape();
        let (m_exp, nrows, ncols) = (shape[0], shape[1], shape[2]);
        let view = arr3.as_array();
        let mut out = Vec::with_capacity(m_exp);
        for m in 0..m_exp {
            out.push(Mat::from_fn(nrows, ncols, |i, j| view[(m, i, j)]));
        }
        return Ok(out);
    }
    if let Ok(arr2) = Array2F64::extract(obj) {
        return Ok(vec![arr2.as_mat_ref()?.to_owned_mat()]);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`alpha` must be a scalar, 2D (D, D) array, 3D (M, D, D) array, or sequence of 2D matrices",
        )
    })?;
    let mut out = Vec::new();
    for (idx, item) in iter.enumerate() {
        let elem = item?;
        let m2 = extract_design_2d_no_bool(&elem, &format!("alpha[{idx}]"))?;
        out.push(m2.as_mat_ref()?.to_owned_mat());
    }
    Ok(out)
}

fn hawkes_sim_to_dict<'py>(py: Python<'py>, sim: HawkesSimulation) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("times", vec_f64_to_pyarray1(py, sim.times))?;
    d.set_item("dims", vec_usize_to_pyarray1(py, sim.dims)?)?;
    d.set_item("t_end", sim.t_end)?;
    d.set_item("truncated", sim.truncated)?;
    Ok(d)
}

fn hawkes_gof_to_dict<'py>(
    py: Python<'py>,
    gof: HawkesGoodnessOfFit,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("pooled", hypothesis_test_to_dict(py, gof.pooled)?)?;
    let per_dim = PyList::empty(py);
    for ht in gof.per_dim {
        per_dim.append(hypothesis_test_to_dict(py, ht)?)?;
    }
    d.set_item("per_dim", per_dim)?;
    let taus = PyList::empty(py);
    for vec in gof.rescaled_interarrivals {
        taus.append(vec_f64_to_pyarray1(py, vec))?;
    }
    d.set_item("rescaled_interarrivals", taus)?;
    Ok(d)
}

fn resolve_hawkes_dims(
    dims: Option<&Bound<'_, PyAny>>,
    n_events: usize,
    n_dims: usize,
    name: &str,
) -> PyResult<Vec<usize>> {
    match dims {
        Some(obj) => extract_usize_vec_no_bool(obj, name),
        None => {
            if n_dims != 1 {
                return Err(PyValueError::new_err(format!(
                    "`{name}` is required for multivariate Hawkes processes with n_dims={n_dims}"
                )));
            }
            Ok(vec![0usize; n_events])
        }
    }
}

const HAWKES_MAPPING_KEYS: &[&str] = &[
    "n_dims",
    "n_exp",
    "n_events",
    "t_end",
    "baseline",
    "alpha",
    "beta",
    "branching_matrix",
    "branching_ratio",
    "is_stable",
    "log_likelihood",
    "aic",
    "bic",
    "n_free_params",
    "converged",
    "iterations",
    "grad_norm",
];

/// Frozen univariate/multivariate exponential Hawkes process result handle returned by `fit_hawkes`.
#[pyclass(frozen, mapping, name = "HawkesResult", module = "statoxide.tsa")]
struct PyHawkesResult {
    inner: HawkesFit,
}

impl PyReadonlyMapping for PyHawkesResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(HAWKES_MAPPING_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("n_dims", self.inner.n_dims)?;
        d.set_item("n_exp", self.inner.n_exp)?;
        d.set_item("n_events", self.inner.n_events)?;
        d.set_item("t_end", self.inner.t_end)?;
        d.set_item("baseline", PyArray1::from_slice(py, &self.inner.baseline))?;
        d.set_item("alpha", vec_mat_to_pyarray3(py, &self.inner.alpha)?)?;
        d.set_item("beta", PyArray1::from_slice(py, &self.inner.beta))?;
        d.set_item(
            "branching_matrix",
            mat_to_pyarray2(py, self.inner.branching_matrix.as_ref())?,
        )?;
        d.set_item("branching_ratio", self.inner.branching_ratio)?;
        d.set_item("is_stable", self.inner.is_stable)?;
        d.set_item("log_likelihood", self.inner.log_likelihood)?;
        d.set_item("aic", self.inner.aic)?;
        d.set_item("bic", self.inner.bic)?;
        d.set_item("n_free_params", self.inner.n_free_params)?;
        d.set_item("converged", self.inner.converged)?;
        d.set_item("iterations", self.inner.iterations)?;
        d.set_item("grad_norm", self.inner.grad_norm)?;
        Ok(d)
    }
}

#[pymethods]
impl PyHawkesResult {
    #[getter]
    fn n_dims(&self) -> usize {
        self.inner.n_dims
    }
    #[getter]
    fn n_exp(&self) -> usize {
        self.inner.n_exp
    }
    #[getter]
    fn n_events(&self) -> usize {
        self.inner.n_events
    }
    #[getter]
    fn t_end(&self) -> f64 {
        self.inner.t_end
    }
    #[getter]
    fn baseline<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.baseline)
    }
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        vec_mat_to_pyarray3(py, &self.inner.alpha)
    }
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.beta)
    }
    #[getter]
    fn branching_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.branching_matrix.as_ref())
    }
    #[getter]
    fn branching_ratio(&self) -> f64 {
        self.inner.branching_ratio
    }
    #[getter]
    fn is_stable(&self) -> bool {
        self.inner.is_stable
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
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
    fn n_free_params(&self) -> usize {
        self.inner.n_free_params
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
    fn grad_norm(&self) -> f64 {
        self.inner.grad_norm
    }

    /// Evaluate the exact log-likelihood of an event stream under the fitted parameters.
    #[pyo3(signature = (times, dims = None, t_end = None))]
    fn log_likelihood_at(
        &self,
        py: Python<'_>,
        times: &Bound<'_, PyAny>,
        dims: Option<&Bound<'_, PyAny>>,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] t_end: Option<f64>,
    ) -> PyResult<f64> {
        let th = extract_array1_f64_no_bool(times, "times")?;
        let ts = th.as_slice()?;
        let ds = resolve_hawkes_dims(dims, ts.len(), self.inner.n_dims, "dims")?;
        let fit = &self.inner;
        py.detach(|| fit.log_likelihood_at(ts, &ds, t_end))
            .map_err(so_err_to_py)
    }

    /// Evaluate left-continuous conditional intensity `(len(query_times), n_dims)` at `query_times`.
    #[pyo3(signature = (query_times, history_times, history_dims = None))]
    fn intensity_at<'py>(
        &self,
        py: Python<'py>,
        query_times: &Bound<'py, PyAny>,
        history_times: &Bound<'py, PyAny>,
        history_dims: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let qh = extract_array1_f64_no_bool(query_times, "query_times")?;
        let qs = qh.as_slice()?;
        let hh = extract_array1_f64_no_bool(history_times, "history_times")?;
        let hs = hh.as_slice()?;
        let hd = resolve_hawkes_dims(history_dims, hs.len(), self.inner.n_dims, "history_dims")?;
        let fit = &self.inner;
        let mat = py
            .detach(|| fit.intensity_at(qs, hs, &hd))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Compute exact Ogata (1988) time-rescaled compensator inter-arrival increments per dimension.
    #[pyo3(signature = (times, dims = None))]
    fn compensator<'py>(
        &self,
        py: Python<'py>,
        times: &Bound<'py, PyAny>,
        dims: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let th = extract_array1_f64_no_bool(times, "times")?;
        let ts = th.as_slice()?;
        let ds = resolve_hawkes_dims(dims, ts.len(), self.inner.n_dims, "dims")?;
        let fit = &self.inner;
        let taus = py
            .detach(|| fit.compensator(ts, &ds))
            .map_err(so_err_to_py)?;
        let out = PyList::empty(py);
        for vec in taus {
            out.append(vec_f64_to_pyarray1(py, vec))?;
        }
        Ok(out)
    }

    /// Run Ogata (1988) time-rescaling Kolmogorov–Smirnov goodness-of-fit diagnostics.
    #[pyo3(signature = (times, dims = None))]
    fn ks_goodness_of_fit<'py>(
        &self,
        py: Python<'py>,
        times: &Bound<'py, PyAny>,
        dims: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let th = extract_array1_f64_no_bool(times, "times")?;
        let ts = th.as_slice()?;
        let ds = resolve_hawkes_dims(dims, ts.len(), self.inner.n_dims, "dims")?;
        let fit = &self.inner;
        let gof = py
            .detach(|| fit.ks_goodness_of_fit(ts, &ds))
            .map_err(so_err_to_py)?;
        hawkes_gof_to_dict(py, gof)
    }

    /// Simulate a fresh trajectory from the fitted Hawkes parameters on `(0, t_end]`.
    #[pyo3(signature = (t_end, max_events = 100_000, seed = 42))]
    fn simulate<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] t_end: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] max_events: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let fit = &self.inner;
        let sim = py
            .detach(|| fit.simulate(t_end, max_events, seed))
            .map_err(so_err_to_py)?;
        hawkes_sim_to_dict(py, sim)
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
            "HawkesResult(n_dims={}, n_exp={}, n_events={}, branching_ratio={:.4}, log_likelihood={:.4}, converged={})",
            self.inner.n_dims,
            self.inner.n_exp,
            self.inner.n_events,
            self.inner.branching_ratio,
            self.inner.log_likelihood,
            self.inner.converged,
        )
    }
}

/// Fit a univariate or $D$-variate exponential / sum-of-exponentials Hawkes process via
/// box-constrained L-BFGS-B with exact $O(N D^2 M)$ recursive log-likelihood and analytic gradient.
#[pyfunction]
#[pyo3(signature = (
    times,
    dims = None,
    n_dims = None,
    t_end = None,
    decay = "estimated",
    n_exp = 1,
    fixed_beta = None,
    max_iter = 500,
    tol = 1e-8,
    n_restarts = 3,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full HawkesConfig and univariate/multivariate event input surface"
)]
fn fit_hawkes(
    py: Python<'_>,
    times: &Bound<'_, PyAny>,
    dims: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_dims: Option<usize>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] t_end: Option<f64>,
    decay: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_exp: usize,
    fixed_beta: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_restarts: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyHawkesResult> {
    let th = extract_array1_f64_no_bool(times, "times")?;
    let ts = th.as_slice()?;
    let decay_spec = match decay.to_ascii_lowercase().as_str() {
        "estimated" => {
            if fixed_beta.is_some() {
                return Err(PyValueError::new_err(
                    "`fixed_beta` may only be passed when decay='fixed'",
                ));
            }
            HawkesDecaySpec::Estimated { n_exp }
        }
        "fixed" => {
            let fb_obj = fixed_beta.ok_or_else(|| {
                PyValueError::new_err("decay='fixed' requires `fixed_beta` to be provided")
            })?;
            let fb = extract_f64_scalar_or_vec(fb_obj, "fixed_beta")?;
            HawkesDecaySpec::Fixed(fb)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid Hawkes decay `{other}` (expected 'estimated' or 'fixed')"
            )));
        }
    };
    let cfg = HawkesConfig::default()
        .with_decay(decay_spec)
        .with_max_iter(max_iter)
        .with_tol(tol)
        .with_n_restarts(n_restarts)
        .with_seed(seed);

    let inner = match dims {
        None => {
            if let Some(d) = n_dims
                && d != 1
            {
                return Err(PyValueError::new_err(format!(
                    "`dims` is required when n_dims={d} > 1"
                )));
            }
            py.detach(|| HawkesProcess::fit_univariate(ts, t_end, &cfg))
                .map_err(so_err_to_py)?
        }
        Some(dims_obj) => {
            let ds = extract_usize_vec_no_bool(dims_obj, "dims")?;
            let resolved_d =
                n_dims.unwrap_or_else(|| ds.iter().copied().max().map_or(1, |m| m + 1));
            py.detach(|| HawkesProcess::fit(ts, &ds, resolved_d, t_end, &cfg))
                .map_err(so_err_to_py)?
        }
    };
    Ok(PyHawkesResult { inner })
}

/// Evaluate exact $O(N D^2 M)$ Hawkes recursive log-likelihood and analytic gradients.
#[pyfunction]
#[pyo3(signature = (times, t_end, baseline, alpha, beta, dims = None))]
fn hawkes_log_likelihood_and_grad(
    py: Python<'_>,
    times: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] t_end: f64,
    baseline: &Bound<'_, PyAny>,
    alpha: &Bound<'_, PyAny>,
    beta: &Bound<'_, PyAny>,
    dims: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHawkesEvalResult> {
    let th = extract_array1_f64_no_bool(times, "times")?;
    let ts = th.as_slice()?;
    let mu = extract_f64_scalar_or_vec(baseline, "baseline")?;
    let a_mats = extract_hawkes_alpha(alpha)?;
    let b_vec = extract_f64_scalar_or_vec(beta, "beta")?;
    let ds = resolve_hawkes_dims(dims, ts.len(), mu.len(), "dims")?;

    let (ll, g_mu, g_alpha, g_beta) = py
        .detach(|| HawkesProcess::log_likelihood_and_grad(ts, &ds, t_end, &mu, &a_mats, &b_vec))
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("log_likelihood", ll)?;
    out.set_item("grad_baseline", vec_f64_to_pyarray1(py, g_mu))?;
    out.set_item("grad_alpha", vec_mat_to_pyarray3(py, &g_alpha)?)?;
    out.set_item("grad_beta", vec_f64_to_pyarray1(py, g_beta))?;
    Ok(PyHawkesEvalResult::from_dict(out))
}

/// Simulate a $D$-variate $M$-exponential Hawkes process via exact $O(N_{\mathrm{sim}} D M)$
/// Markov-state Ogata thinning.
#[pyfunction]
#[pyo3(signature = (baseline, alpha, beta, t_end, max_events = 100_000, seed = 42))]
fn simulate_hawkes(
    py: Python<'_>,
    baseline: &Bound<'_, PyAny>,
    alpha: &Bound<'_, PyAny>,
    beta: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] t_end: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_events: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyHawkesSimResult> {
    let mu = extract_f64_scalar_or_vec(baseline, "baseline")?;
    let a_mats = extract_hawkes_alpha(alpha)?;
    let b_vec = extract_f64_scalar_or_vec(beta, "beta")?;
    let sim = py
        .detach(|| HawkesProcess::simulate(&mu, &a_mats, &b_vec, t_end, max_events, seed))
        .map_err(so_err_to_py)?;
    Ok(PyHawkesSimResult::from_dict(hawkes_sim_to_dict(py, sim)?))
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `tsa` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "tsa")?;
    // Rich frozen model result handles
    sub.add_class::<PyArimaResult>()?;
    sub.add_class::<PyGarchResult>()?;
    sub.add_class::<PyVarResult>()?;
    // Track 5C-3 renovated frozen mapping result handles
    sub.add_class::<PyAcfResult>()?;
    sub.add_class::<PyTsaTestResult>()?;
    sub.add_class::<PyUnitRootTestResult>()?;
    sub.add_class::<PyCointTestResult>()?;
    sub.add_class::<PyCointRegResult>()?;
    sub.add_class::<PyArEstimateResult>()?;
    sub.add_class::<PyDecompResult>()?;
    sub.add_class::<PyTrendCycleResult>()?;
    sub.add_class::<PySpectralResult>()?;
    sub.add_class::<PyStateSpaceResult>()?;
    sub.add_class::<PyForecastResult>()?;
    sub.add_class::<PyEtsResult>()?;
    sub.add_class::<PyThetaResult>()?;
    sub.add_class::<PyVarOrderResult>()?;
    sub.add_class::<PySvarResult>()?;
    sub.add_class::<PyVecmResult>()?;
    sub.add_class::<PyLocalProjectionsResult>()?;
    sub.add_class::<PyMarkovSwitchingResult>()?;
    sub.add_class::<PyDccGarchResult>()?;
    sub.add_class::<PyBlockBootstrapCiResult>()?;
    sub.add_class::<PySpaTestResult>()?;
    sub.add_class::<PyMcsResult>()?;
    sub.add_class::<PyCscvResult>()?;
    sub.add_class::<PyHawkesEvalResult>()?;
    sub.add_class::<PyHawkesSimResult>()?;
    // Wave B3 rich frozen handles
    sub.add_class::<PyIntermittentFitResult>()?;
    sub.add_class::<PyAutoCesResult>()?;
    sub.add_class::<PyTbatsResult>()?;
    sub.add_class::<PyForecastPanelResult>()?;
    sub.add_class::<PyHierarchyMatrix>()?;
    sub.add_class::<PyReconcileResult>()?;
    sub.add_class::<PyPermbuResult>()?;
    sub.add_class::<PyChangepointResult>()?;
    sub.add_class::<PyBocpdResult>()?;
    sub.add_class::<PyMidasResult>()?;
    sub.add_class::<PyArdlResult>()?;
    sub.add_class::<PyPolitisWhiteResult>()?;
    sub.add_class::<PyDieboldMarianoResult>()?;
    sub.add_class::<PyClarkWestResult>()?;
    sub.add_class::<PyVarKupiecResult>()?;
    sub.add_class::<PyVarChristoffersenResult>()?;
    sub.add_class::<PyEsMcNeilFreyResult>()?;
    sub.add_class::<PyEsAcerbiSzekelyResult>()?;
    sub.add_class::<PyDfmMqResult>()?;
    // Track 4 Slice 4D-1 rich frozen handles
    sub.add_class::<PyHmmResult>()?;
    sub.add_class::<PyHawkesResult>()?;
    // Autocorrelation, diagnostics, unit roots & cointegration
    sub.add_function(wrap_pyfunction!(acf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pacf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ccf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ljung_box_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(box_pierce_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(arch_lm_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(adf_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kpss_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(phillips_perron_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(df_gls_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(zivot_andrews_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(variance_ratio_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(engle_granger_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bds_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(yule_walker, &sub)?)?;
    sub.add_function(wrap_pyfunction!(burg, &sub)?)?;
    sub.add_function(wrap_pyfunction!(andrews_bandwidth, &sub)?)?;
    sub.add_function(wrap_pyfunction!(phillips_ouliaris_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fmols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ccr, &sub)?)?;
    // Decomposition, macro filters & spectral
    sub.add_function(wrap_pyfunction!(classical_decompose, &sub)?)?;
    sub.add_function(wrap_pyfunction!(stl_decompose, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mstl_decompose, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hp_filter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bk_filter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cf_filter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hamilton_filter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(periodogram, &sub)?)?;
    sub.add_function(wrap_pyfunction!(welch_psd, &sub)?)?;
    // State-space
    sub.add_function(wrap_pyfunction!(kalman_filter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kalman_smoother, &sub)?)?;
    sub.add_function(wrap_pyfunction!(simulation_smoother, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ucm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dfm, &sub)?)?;
    // ARIMA, ETS & Theta
    sub.add_function(wrap_pyfunction!(fit_arima, &sub)?)?;
    sub.add_function(wrap_pyfunction!(is_ar_stationary, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hannan_rissanen_arma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_auto_arima, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ets, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_theta, &sub)?)?;
    // Multivariate VAR / SVAR / Johansen / VECM / Local Projections
    sub.add_function(wrap_pyfunction!(fit_var, &sub)?)?;
    sub.add_function(wrap_pyfunction!(select_var_order, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_svar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(johansen_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_vecm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_local_projections, &sub)?)?;
    // Regime switching
    sub.add_function(wrap_pyfunction!(fit_markov_switching, &sub)?)?;
    // Financial volatility & realized measures
    sub.add_function(wrap_pyfunction!(fit_garch, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dcc_garch, &sub)?)?;
    sub.add_function(wrap_pyfunction!(realized_variance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bipower_variation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bns_jump_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(realized_kernel, &sub)?)?;
    // Dependent time-series bootstrap, SPA & MCS
    sub.add_function(wrap_pyfunction!(circular_block_bootstrap, &sub)?)?;
    sub.add_function(wrap_pyfunction!(moving_block_bootstrap, &sub)?)?;
    sub.add_function(wrap_pyfunction!(stationary_bootstrap, &sub)?)?;
    sub.add_function(wrap_pyfunction!(stationary_bootstrap_mean_ci, &sub)?)?;
    sub.add_function(wrap_pyfunction!(circular_block_bootstrap_mean_ci, &sub)?)?;
    sub.add_function(wrap_pyfunction!(moving_block_bootstrap_mean_ci, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spa_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(model_confidence_set, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cscv_overfitting_test, &sub)?)?;
    // Wave B3: Intermittent, complex seasonal & batch panel forecasting
    sub.add_function(wrap_pyfunction!(fit_croston_classic, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_croston_sba, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_tsb, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_adida, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_imapa, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_auto_ces, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_tbats, &sub)?)?;
    sub.add_function(wrap_pyfunction!(seasonal_naive_forecast, &sub)?)?;
    sub.add_function(wrap_pyfunction!(forecast_panel, &sub)?)?;
    // Wave B3: Hierarchical/grouped reconciliation & PERMBU
    sub.add_function(wrap_pyfunction!(reconcile_forecasts, &sub)?)?;
    sub.add_function(wrap_pyfunction!(reconcile_permbu, &sub)?)?;
    // Wave B3: Offline & online changepoint detection
    sub.add_function(wrap_pyfunction!(pelt_detect, &sub)?)?;
    sub.add_function(wrap_pyfunction!(binseg_detect, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kernel_cpd_detect, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bocpd_detect, &sub)?)?;
    // Wave B3: Macroeconometrics, risk backtests & mixed-frequency DFM
    sub.add_function(wrap_pyfunction!(fit_midas, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ardl, &sub)?)?;
    sub.add_function(wrap_pyfunction!(politis_white_block_length, &sub)?)?;
    sub.add_function(wrap_pyfunction!(diebold_mariano_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(clark_west_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(var_kupiec_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(var_christoffersen_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(es_mcneil_frey_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(es_acerbi_szekely_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dfm_mq, &sub)?)?;
    // Track 4 Slice 4D-1: HMM & Hawkes point processes
    sub.add_function(wrap_pyfunction!(fit_hmm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hawkes, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hawkes_log_likelihood_and_grad, &sub)?)?;
    sub.add_function(wrap_pyfunction!(simulate_hawkes, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.tsa", &sub)?;
    Ok(())
}
