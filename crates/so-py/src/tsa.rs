//! Python bindings (`statoxide.tsa`) for `so-tsa`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`) for time-series
//! autocorrelation/unit-root/cointegration tests, classical/STL/MSTL decomposition,
//! macroeconomic filters (HP/BK/CF/Hamilton) & spectral density, state-space
//! Kalman filter/smoother/UCM/DFM, ARIMA/SARIMAX/Auto-ARIMA/ETS/Theta forecasting,
//! VAR/SVAR/Johansen/VECM/Local Projections, Markov regime-switching, GARCH/DCC
//! volatility & realized measures, and stationary bootstrap / Hansen SPA / MCS tests.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyList};
use so_core::{CoefficientRow, ConfInt, HacKernel, SoError, SoRng, SummaryTable};
use so_dist::{ContinuousDist, StudentT};
use so_infer::{BootstrapCiMethod, ResamplingPlan, Rows, Sample};
use so_linalg::Mat;
use so_stats::bootstrap_mean_with_plan;
use so_tsa::{
    AcfResult, AdfResult, AdfTrend, ArEstimate, ArchLmResult, ArimaConfig, ArimaFit, ArimaModel,
    ArimaOrder, AutoArima, AutoArimaConfig, AutoArimaCriterion, BdsResult, BnsJumpTestResult,
    CointRegConfig, CointRegFit, CointTrend, CriticalValues, CscvConfig, CscvMetric, CscvResult,
    DccConfig, DccGarch, DccGarchFit, DecomposeKind, DecomposeResult, DfGlsResult, DfGlsTrend,
    DfmConfig, DfmFit, DynamicFactorModel, EngleGrangerResult, EtsConfig, EtsError, EtsFit,
    EtsModel, EtsSeasonal, EtsSpec, EtsTrend, ForecastResult, GarchConfig, GarchFit, GarchForecast,
    GarchModel, GrangerResult, HamiltonFilterResult, HannanRissanenFit, InnovationDist,
    IrfBootstrapConfig, IrfResult, JohansenDetOrder, JohansenResult, KalmanFilterResult,
    KalmanSmootherResult, KpssCriticalValues, KpssResult, KpssTrend, LagSelection,
    LocalProjections, LocalProjectionsResult, MarkovSwitchingConfig, MarkovSwitchingFit,
    MarkovSwitchingModel, McsConfig, McsResult, McsStat, MeanSpec, MstlConfig, MstlResult,
    PhillipsOuliarisResult, PhillipsPerronResult, PoTestType, SeasonalOrder, SpaConfig, SpaResult,
    SpectralDensity, StateInit, StateSpaceForecast, StateSpaceSpec, StlConfig, SvarFit, SvarIdent,
    SvarModel, ThetaFit, ThetaModel, TimeMatrix, TimeVector, TrendCycleResult, UcConfig, UcFit,
    UcLevel, UnobservedComponentsModel, VarFit, VarForecast, VarModel, VarOrderSelection, VarTrend,
    VarianceRatioResult, VecmFit, VecmModel, VolForecastMethod, VolSpec, ZaBreak,
    ZivotAndrewsResult,
};

use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_design_2d, extract_usize_vec, mat_to_pyarray2,
    vec_f64_to_pyarray1, vec_mat_to_pyarray3, vec_usize_to_pyarray1, vec_vec_f64_to_pyarray2,
};
use crate::result_common::{
    PySummaryTable, build_normal_summary_table, compute_confint_matrix, dict_to_pandas,
    dict_to_polars, extract_f64_no_bool_py, extract_opt_usize_no_bool,
    extract_opt_usize_no_bool_py, extract_u64_no_bool_py, extract_usize_no_bool_py,
    extract_usize_tuple3_no_bool_py, extract_usize_tuple4_no_bool_py,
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
// 1. Autocorrelation, Diagnostic & Unit-Root / Cointegration Tests
// ============================================================================

/// Compute sample Autocorrelation Function (ACF) with Bartlett standard errors and 95% bands.
#[pyfunction]
#[pyo3(signature = (x, nlags = 20, adjusted = false))]
fn acf<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    nlags: usize,
    adjusted: bool,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn ljung_box_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lags: usize,
    model_df: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ht = py
        .detach(|| so_tsa::ljung_box_test(xs, lags, model_df))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, ht)
}

/// Box–Pierce portmanteau white-noise test.
#[pyfunction]
#[pyo3(signature = (x, lags = 10, model_df = 0))]
fn box_pierce_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lags: usize,
    model_df: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ht = py
        .detach(|| so_tsa::box_pierce_test(xs, lags, model_df))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, ht)
}

/// Engle's ARCH-LM heteroskedasticity test on squared residuals.
#[pyfunction]
#[pyo3(signature = (resid, lags = 5))]
fn arch_lm_test<'py>(
    py: Python<'py>,
    resid: &Bound<'py, PyAny>,
    lags: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Augmented Dickey–Fuller (ADF) unit-root test with MacKinnon critical values & p-values.
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lag_rule = "aic", max_lags = None, lags = None))]
fn adf_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Kwiatkowski–Phillips–Schmidt–Shin (KPSS) stationarity test.
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lags = None))]
fn kpss_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    lags: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Phillips–Perron (1988) nonparametric unit-root test (`Z_t` and `Z_alpha`).
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lags = None))]
fn phillips_perron_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    lags: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Elliott–Rothenberg–Stock DF-GLS unit-root test.
#[pyfunction]
#[pyo3(signature = (x, trend = "c", lag_rule = "aic", max_lags = None, lags = None))]
fn df_gls_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Zivot–Andrews (1992) endogenous structural-break unit-root test.
#[pyfunction]
#[pyo3(signature = (x, break_kind = "c", lag_rule = "aic", max_lags = None, lags = None, trim = 0.15))]
fn zivot_andrews_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    break_kind: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
    trim: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Lo–MacKinlay (1988) Variance Ratio random-walk test (homoskedastic & heteroskedastic).
#[pyfunction]
#[pyo3(signature = (x, period = 2))]
fn variance_ratio_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    period: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Engle–Granger two-step residual-based cointegration test.
#[pyfunction]
#[pyo3(signature = (y, x, trend = "c", lag_rule = "aic", max_lags = None, lags = None))]
fn engle_granger_test<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    lag_rule: &str,
    max_lags: Option<usize>,
    lags: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Brock–Dechert–Scheinkman–LeBaron (1996) BDS test for i.i.d. independence against linear
/// or nonlinear serial dependence.
#[pyfunction]
#[pyo3(signature = (x, max_dim = 2, epsilon = None, distance = 1.5))]
fn bds_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    max_dim: usize,
    epsilon: Option<f64>,
    distance: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Estimate an AR(p) model via the Yule–Walker equations.
#[pyfunction]
#[pyo3(signature = (x, order = 1, adjusted = false, demean = true))]
fn yule_walker<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    order: usize,
    adjusted: bool,
    demean: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::yule_walker(xs, order, adjusted, demean))
        .map_err(so_err_to_py)?;
    ar_estimate_to_dict(py, res)
}

/// Estimate a guaranteed-stationary AR(p) model via Burg's maximum-entropy recursion.
#[pyfunction]
#[pyo3(signature = (x, order = 1, demean = true))]
fn burg<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    order: usize,
    demean: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::burg(xs, order, demean))
        .map_err(so_err_to_py)?;
    ar_estimate_to_dict(py, res)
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
fn phillips_ouliaris_test<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    test_type: &str,
    lags: Option<f64>,
    kernel: &str,
    bandwidth: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn fit_dols<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    lags: Option<usize>,
    leads: Option<usize>,
    kernel: &str,
    bandwidth: Option<f64>,
    df_adjust: bool,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    coint_reg_fit_to_dict(py, fit)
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
fn fit_fmols<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    kernel: &str,
    bandwidth: Option<f64>,
    df_adjust: bool,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    coint_reg_fit_to_dict(py, fit)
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
fn fit_ccr<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    trend: &str,
    kernel: &str,
    bandwidth: Option<f64>,
    df_adjust: bool,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    coint_reg_fit_to_dict(py, fit)
}

// ============================================================================
// 2. Decomposition, Macroeconomic Filters & Spectral Density
// ============================================================================

/// Classical centered moving-average seasonal decomposition (additive or multiplicative).
#[pyfunction]
#[pyo3(signature = (x, period, kind = "additive"))]
fn classical_decompose<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    period: usize,
    kind: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let dk = parse_decompose_kind(kind)?;
    let res = py
        .detach(|| so_tsa::classical_decompose(xs, period, dk))
        .map_err(so_err_to_py)?;
    decompose_to_dict(py, res)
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
fn stl_decompose<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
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
) -> PyResult<Bound<'py, PyDict>> {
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
    decompose_to_dict(py, res)
}

/// Multiple-Seasonal STL (MSTL) decomposition for multi-period time series.
#[pyfunction]
#[pyo3(signature = (x, periods, iterate = 2, robust = true, seasonal = 7))]
fn mstl_decompose<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    periods: &Bound<'py, PyAny>,
    iterate: usize,
    robust: bool,
    seasonal: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Exact banded O(T) Hodrick–Prescott (1997) trend-cycle filter.
#[pyfunction]
#[pyo3(signature = (x, lam = 1600.0))]
fn hp_filter<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lam: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::hp_filter(xs, lam))
        .map_err(so_err_to_py)?;
    trend_cycle_to_dict(py, res)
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
fn cf_filter<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    low: f64,
    high: f64,
    drift: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::cf_filter(xs, low, high, drift))
        .map_err(so_err_to_py)?;
    trend_cycle_to_dict(py, res)
}

/// Hamilton (2018) OLS regression trend-cycle filter.
#[pyfunction]
#[pyo3(signature = (x, h = 8, p = 4))]
fn hamilton_filter<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    h: usize,
    p: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// One-sided FFT periodogram power spectral density.
#[pyfunction]
fn periodogram<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::periodogram(xs))
        .map_err(so_err_to_py)?;
    spectral_to_dict(py, res)
}

/// Welch overlapped Hann-windowed power spectral density estimate.
#[pyfunction]
#[pyo3(signature = (x, nperseg = 256, noverlap = 128))]
fn welch_psd<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    nperseg: usize,
    noverlap: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_tsa::welch_psd(xs, nperseg, noverlap))
        .map_err(so_err_to_py)?;
    spectral_to_dict(py, res)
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
fn kalman_filter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    r: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    d: Option<&Bound<'py, PyAny>>,
    c: Option<&Bound<'py, PyAny>>,
    init: &str,
    init_mean: Option<&Bound<'py, PyAny>>,
    init_cov: Option<&Bound<'py, PyAny>>,
    diffuse_kappa: f64,
    forecast_steps: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    kalman_filter_to_dict(py, res, fc)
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
fn kalman_smoother<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    r: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    h: &Bound<'py, PyAny>,
    d: Option<&Bound<'py, PyAny>>,
    c: Option<&Bound<'py, PyAny>>,
    init: &str,
    init_mean: Option<&Bound<'py, PyAny>>,
    init_cov: Option<&Bound<'py, PyAny>>,
    diffuse_kappa: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn simulation_smoother<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    t_mat: &Bound<'py, PyAny>,
    r_mat: &Bound<'py, PyAny>,
    q_mat: &Bound<'py, PyAny>,
    h_mat: &Bound<'py, PyAny>,
    init: &str,
    init_mean: Option<&Bound<'py, PyAny>>,
    init_cov: Option<&Bound<'py, PyAny>>,
    c: Option<&Bound<'py, PyAny>>,
    d: Option<&Bound<'py, PyAny>>,
    n_draws: usize,
    seed: u64,
    diffuse_kappa: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Fit Structural Time Series / Unobserved Components Model (UCM) via Kalman MLE.
#[pyfunction]
#[pyo3(signature = (y, level = "local_linear_trend", seasonal = None, cycle = false, max_iter = 200, forecast_steps = 0))]
fn fit_ucm<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    level: &str,
    seasonal: Option<usize>,
    cycle: bool,
    max_iter: usize,
    forecast_steps: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Fit Dynamic Factor Model (DFM) via Shumway–Stoffer EM + Durbin–Koopman smoother.
#[pyfunction]
#[pyo3(signature = (y, n_factors = 1, factor_order = 1, max_iter = 100, tol = 1e-6))]
fn fit_dfm<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    n_factors: usize,
    factor_order: usize,
    max_iter: usize,
    tol: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn hannan_rissanen_arma<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    p: usize,
    q: usize,
    enforce_stability: bool,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn fit_ets<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    error: &str,
    trend: &str,
    seasonal: &str,
    period: Option<usize>,
    max_iter: usize,
    forecast_steps: usize,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Fit Assimakopoulos–Nikolopoulos (2000) Theta forecasting model (with optional seasonal adjustment).
#[pyfunction]
#[pyo3(signature = (y, period = 1, forecast_steps = 0, alpha = 0.05))]
fn fit_theta<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    period: usize,
    forecast_steps: usize,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn select_var_order<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    max_lags: usize,
    trend: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn fit_svar<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    lags: usize,
    trend: &str,
    ident: &str,
    a_mask: Option<&Bound<'py, PyAny>>,
    b_mask: Option<&Bound<'py, PyAny>>,
    irf_steps: usize,
    fevd_steps: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Johansen (1991, 1995) reduced-rank cointegration trace & max-eigenvalue test.
#[pyfunction]
#[pyo3(signature = (y, lags = 1, det_order = "const"))]
fn johansen_test<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    lags: usize,
    det_order: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Fit Vector Error Correction Model (VECM) via Johansen reduced-rank MLE.
#[pyfunction]
#[pyo3(signature = (y, lags = 1, coint_rank = 1, det_order = "const", forecast_steps = 0))]
fn fit_vecm<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    lags: usize,
    coint_rank: usize,
    det_order: &str,
    forecast_steps: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Jordà (2005) Local Projections impulse responses with Newey–West HAC standard errors.
#[pyfunction]
#[pyo3(signature = (y, shock, controls = None, max_horizon = 12, lags = 4, alpha = 0.05))]
fn fit_local_projections<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    shock: &Bound<'py, PyAny>,
    controls: Option<&Bound<'py, PyAny>>,
    max_horizon: usize,
    lags: usize,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn fit_markov_switching<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    x: Option<&Bound<'py, PyAny>>,
    k_regimes: usize,
    ar_order: usize,
    switching_variance: bool,
    max_em_iter: usize,
    em_tol: f64,
    polish_lbfgs: bool,
    lbfgs_max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn fit_dcc_garch<'py>(
    py: Python<'py>,
    returns: &Bound<'py, PyAny>,
    mean: &str,
    vol: &str,
    p: usize,
    o: Option<usize>,
    q: usize,
    dist: &str,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn bns_jump_test<'py>(
    py: Python<'py>,
    returns: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn stationary_bootstrap_mean_ci<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    avg_block_len: f64,
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Politis–Romano (1992) Circular Block Bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (x, block_len, n_boot = 1000, alpha = 0.05, seed = 42))]
fn circular_block_bootstrap_mean_ci<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    block_len: usize,
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Künsch (1989) Moving Block Bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (x, block_len, n_boot = 1000, alpha = 0.05, seed = 42))]
fn moving_block_bootstrap_mean_ci<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    block_len: usize,
    n_boot: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Hansen (2005) Superior Predictive Ability (SPA) forecast comparison test.
#[pyfunction]
#[pyo3(signature = (benchmark_loss, model_losses, avg_block_len = 10.0, n_boot = 1000, studentized = true, seed = 42))]
fn spa_test<'py>(
    py: Python<'py>,
    benchmark_loss: &Bound<'py, PyAny>,
    model_losses: &Bound<'py, PyAny>,
    avg_block_len: f64,
    n_boot: usize,
    studentized: bool,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Hansen–Lunde–Nason (2011) Model Confidence Set (MCS) sequential elimination procedure.
#[pyfunction]
#[pyo3(signature = (losses, alpha = 0.05, avg_block_len = 10.0, n_boot = 1000, stat = "range", seed = 42))]
fn model_confidence_set<'py>(
    py: Python<'py>,
    losses: &Bound<'py, PyAny>,
    alpha: f64,
    avg_block_len: f64,
    n_boot: usize,
    stat: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Combinatorially Symmetric Cross-Validation (CSCV) model-selection overfitting test.
#[pyfunction]
#[pyo3(signature = (scores, n_blocks = 16, metric = "mean", ddof = 1, max_combinations = None, oos_threshold = 0.0, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors CscvConfig fields plus metric/ddof options as Python keyword arguments"
)]
fn cscv_overfitting_test<'py>(
    py: Python<'py>,
    scores: &Bound<'py, PyAny>,
    n_blocks: usize,
    metric: &str,
    ddof: usize,
    max_combinations: Option<usize>,
    oos_threshold: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.tsa", &sub)?;
    Ok(())
}
