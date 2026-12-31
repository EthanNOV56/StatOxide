//! Python bindings (`statoxide.stats`) for `so-stats`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`) for descriptive &
//! robust statistics, linear/rank/nonlinear correlations, parametric & nonparametric
//! hypothesis tests, multiple-testing corrections, exact & FFT-binned KDE, deterministic
//! resampling, online experimentation (CUPED/CUPAC/mSPRT/group sequential), and
//! distribution-free conformal prediction.

use std::sync::Mutex;

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList, PyString};
use so_core::{Alternative, ConfInt, ConfigBuilder, SoRng, validate_finite_slice};
use so_dist::{
    Beta, Cauchy, ChiSquared, ContinuousDist, Exponential, FisherF, Gamma, GeneralizedExtremeValue,
    GeneralizedPareto, Gumbel, HalfNormal, InverseGamma, InverseGaussian, Laplace, LogNormal,
    Logistic, Normal, Pareto, Rayleigh, SkewNormal, StudentT, Uniform, Weibull,
};
use so_infer::{RubinConfig, RubinPool};
use so_linalg::{Col, Mat};
use so_stats::{
    AciMethod, AciResult, AdDistribution, AlphaSpending, ApsResult, AucCiMethod, BandwidthRule,
    BarnardResult, BarnardStatistic, BootstrapMethod, BoschlooResult, BoxCoxResult,
    CapabilityResult, CcdAlpha, CcdKind, CcdResult, ConformalIntervals, CpsResult,
    CronbachAlphaResult, CupedResult, CusumChartResult, CutoffCriterion, DeLongCiResult,
    DeLongCovResult, DeLongTestResult, DesignModel, DiffEntropyMethod, DualShewhartResult,
    EggerModel, EggerTestResult, EnergyTestResult, EnsembleAggregation, EwmaChartResult,
    FractionalFactorialResult, GageRrResult, HaltonScramble, HaltonSequence, HksjResult,
    HotellingT2Result, IccResult, IccType, KappaResult, KappaWeights, Kde1d, KdeNd, KendallVariant,
    KernelKind, KrippendorffAlphaResult, KrippendorffScale, LatinHypercube, LeveneCenter, LhsMode,
    LillieforsDist, MetaAnalysisResult, MetaMethod, MetaRegMethod, MetaRegression,
    MetaRegressionConfig, MetaRegressionResult, MewmaChartResult, MiceConfig, MiceEngine,
    MiceMethod, MiceResult, MmdKernel, MmdNullMethod, MmdTestResult, MondrianApsResult,
    MondrianIntervals, MsprtResult, MultipleTestingMethod, NetSplitRow, NmaConfig, NmaContrast,
    NmaModel, NmaResult, NmaSmallValues, NmaStudy, NriIdiResult, OaxacaComponent, OaxacaFold,
    OaxacaReference, OaxacaResult, OaxacaVcov, Ols1dResult, OnlineCov, OnlineMeanVar, OnlineOls,
    OnlineOlsResult, OnlineQr, OnlineStat, OptimalCutoffResult, OptimalDesignConfig,
    OptimalDesignResult, OptimalityCriterion, P2Quantile, PartialAucFocus, PartialAucResult,
    PermutationKind, PmmMatchType, PostHocComparison, PrcAucMethod, PrcCurveResult, PropCiMethod,
    QmcIntegrateResult, QuantileMethod, RcpsBound, RcpsResult, RmAnovaResult, RocCurveResult,
    RocDirection, ShewhartChartResult, SinkhornConfig, SinkhornDivergenceResult, SinkhornResult,
    SobolIndicesResult, SobolScramble, SobolSequence, SpcConstants, SpcPhase, SpcRulePreset,
    TieMethod, TostResult, TrimFillEstimator, TrimFillResult, TrimFillSide, VisitSequence,
    WilcoxonZeroMethod,
};

use crate::infer::{PyRubinMultivarResult, PyRubinScalarResult};
use crate::numpy_bridge::{
    Array1F64, Array2F64, ScalarOrArray1, extract_bool_vec, extract_design_2d, extract_usize_vec,
    mat_to_pyarray2, reject_numpy_masked, vec_bool_to_pyarray1, vec_f64_to_pyarray1,
    vec_i64_to_pyarray1, vec_usize_to_pyarray1,
};
use crate::result_common::{
    PyHypothesisTestResult, PyReadonlyMapping, PySummaryTable, define_frozen_mapping_handle,
    extract_array1_f64_no_bool, extract_design_2d_no_bool, extract_f64_no_bool_py,
    extract_f64_vec_no_bool, extract_opt_f64_no_bool_py, extract_opt_usize_no_bool_py,
    extract_strict_bool_py, extract_u64_no_bool_py, extract_usize_no_bool_py,
    extract_usize_vec_no_bool, is_py_or_np_bool, mapping_contains, mapping_get, mapping_getitem,
    mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_values,
};
use crate::{conf_int_to_dict, conf_ints_to_pylist, hypothesis_test_to_dict, so_err_to_py};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

fn parse_alternative(name: &str) -> PyResult<Alternative> {
    match name.to_ascii_lowercase().as_str() {
        "two-sided" | "two_sided" | "two.sided" => Ok(Alternative::TwoSided),
        "less" => Ok(Alternative::Less),
        "greater" => Ok(Alternative::Greater),
        other => Err(PyValueError::new_err(format!(
            "invalid alternative `{other}` (expected 'two-sided', 'less', or 'greater')"
        ))),
    }
}

fn parse_quantile_method(name: &str) -> PyResult<QuantileMethod> {
    match name.to_ascii_lowercase().as_str() {
        "r1" | "1" | "inverted_cdf" => Ok(QuantileMethod::R1),
        "r2" | "2" | "averaged_inverted_cdf" => Ok(QuantileMethod::R2),
        "r3" | "3" | "closest_observation" => Ok(QuantileMethod::R3),
        "r4" | "4" | "interpolated_inverted_cdf" => Ok(QuantileMethod::R4),
        "r5" | "5" | "hazen" => Ok(QuantileMethod::R5),
        "r6" | "6" | "weibull" => Ok(QuantileMethod::R6),
        "r7" | "7" | "linear" => Ok(QuantileMethod::R7),
        "r8" | "8" | "median_unbiased" => Ok(QuantileMethod::R8),
        "r9" | "9" | "normal_unbiased" => Ok(QuantileMethod::R9),
        other => Err(PyValueError::new_err(format!(
            "invalid quantile method `{other}` (expected 'r1'..'r9')"
        ))),
    }
}

fn parse_kendall_variant(name: &str) -> PyResult<KendallVariant> {
    match name.to_ascii_lowercase().as_str() {
        "a" | "tau_a" | "tau-a" => Ok(KendallVariant::TauA),
        "b" | "tau_b" | "tau-b" => Ok(KendallVariant::TauB),
        "c" | "tau_c" | "tau-c" => Ok(KendallVariant::TauC),
        other => Err(PyValueError::new_err(format!(
            "invalid kendall variant `{other}` (expected 'a', 'b', or 'c')"
        ))),
    }
}

fn parse_levene_center(name: &str, proportiontocut: f64) -> PyResult<LeveneCenter> {
    match name.to_ascii_lowercase().as_str() {
        "mean" => Ok(LeveneCenter::Mean),
        "median" => Ok(LeveneCenter::Median),
        "trimmed" => Ok(LeveneCenter::Trimmed(proportiontocut)),
        other => Err(PyValueError::new_err(format!(
            "invalid levene center `{other}` (expected 'mean', 'median', or 'trimmed')"
        ))),
    }
}

fn parse_wilcoxon_zero_method(name: &str) -> PyResult<WilcoxonZeroMethod> {
    match name.to_ascii_lowercase().as_str() {
        "wilcox" => Ok(WilcoxonZeroMethod::Wilcox),
        "pratt" => Ok(WilcoxonZeroMethod::Pratt),
        other => Err(PyValueError::new_err(format!(
            "invalid wilcoxon zero_method `{other}` (expected 'wilcox' or 'pratt')"
        ))),
    }
}

fn parse_mt_method(name: &str, lam: f64) -> PyResult<MultipleTestingMethod> {
    match name.to_ascii_lowercase().as_str() {
        "bonferroni" => Ok(MultipleTestingMethod::Bonferroni),
        "sidak" => Ok(MultipleTestingMethod::Sidak),
        "holm" => Ok(MultipleTestingMethod::Holm),
        "holm_sidak" | "holm-sidak" => Ok(MultipleTestingMethod::HolmSidak),
        "hochberg" => Ok(MultipleTestingMethod::Hochberg),
        "hommel" => Ok(MultipleTestingMethod::Hommel),
        "bh" | "benjamini_hochberg" | "fdr_bh" => Ok(MultipleTestingMethod::BenjaminiHochberg),
        "by" | "benjamini_yekutieli" | "fdr_by" => Ok(MultipleTestingMethod::BenjaminiYekutieli),
        "storey" | "storey_qvalue" | "qvalue" => {
            Ok(MultipleTestingMethod::StoreyQValue { lambda: lam })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid multiple-testing method `{other}`"
        ))),
    }
}

fn parse_kernel_kind(name: &str) -> PyResult<KernelKind> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(KernelKind::Gaussian),
        "epanechnikov" => Ok(KernelKind::Epanechnikov),
        "triangular" => Ok(KernelKind::Triangular),
        "biweight" | "quartic" => Ok(KernelKind::Biweight),
        "cosine" => Ok(KernelKind::Cosine),
        "uniform" | "boxcar" => Ok(KernelKind::Uniform),
        other => Err(PyValueError::new_err(format!(
            "invalid KDE kernel `{other}`"
        ))),
    }
}

fn parse_bandwidth_rule(obj: &Bound<'_, PyAny>) -> PyResult<BandwidthRule> {
    if let Ok(val) = obj.extract::<f64>() {
        return Ok(BandwidthRule::Fixed(val));
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "scott" => Ok(BandwidthRule::Scott),
            "silverman" => Ok(BandwidthRule::Silverman),
            "sheather_jones" | "sheather-jones" | "sj" | "ste" => Ok(BandwidthRule::SheatherJones),
            other => Err(PyValueError::new_err(format!(
                "invalid bandwidth rule `{other}` (expected 'scott', 'silverman', 'sheather_jones', or float)"
            ))),
        };
    }
    Err(PyTypeError::new_err(
        "bandwidth must be a positive float or rule string ('scott', 'silverman', 'sheather_jones')",
    ))
}

fn parse_bootstrap_method(name: &str) -> PyResult<BootstrapMethod> {
    match name.to_ascii_lowercase().as_str() {
        "percentile" => Ok(BootstrapMethod::Percentile),
        "basic" => Ok(BootstrapMethod::Basic),
        "bca" => Ok(BootstrapMethod::Bca),
        "studentized" => Ok(BootstrapMethod::Studentized),
        other => Err(PyValueError::new_err(format!(
            "invalid bootstrap method `{other}` (expected 'percentile', 'basic', 'bca', or 'studentized')"
        ))),
    }
}

fn parse_permutation_kind(name: &str) -> PyResult<PermutationKind> {
    match name.to_ascii_lowercase().as_str() {
        "two_sample" | "two-sample" | "independent" => Ok(PermutationKind::TwoSample),
        "paired" => Ok(PermutationKind::Paired),
        "correlation" => Ok(PermutationKind::Correlation),
        other => Err(PyValueError::new_err(format!(
            "invalid permutation kind `{other}` (expected 'two_sample', 'paired', or 'correlation')"
        ))),
    }
}

fn parse_alpha_spending(name: &str) -> PyResult<AlphaSpending> {
    match name.to_ascii_lowercase().as_str() {
        "obrien_fleming" | "obrien-fleming" | "obf" | "of" => Ok(AlphaSpending::OBrienFleming),
        "pocock" => Ok(AlphaSpending::Pocock),
        other => Err(PyValueError::new_err(format!(
            "invalid alpha spending function `{other}` (expected 'obrien_fleming' or 'pocock')"
        ))),
    }
}

fn extract_groups<'py>(groups: &Bound<'py, PyAny>) -> PyResult<Vec<Array1F64<'py>>> {
    let iter = groups.try_iter()?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        out.push(Array1F64::extract(&elem)?);
    }
    Ok(out)
}

fn extract_2x2_u64(table: &Bound<'_, PyAny>) -> PyResult<[[u64; 2]; 2]> {
    let mat = Array2F64::extract(table)?;
    let m = mat.as_mat_ref()?;
    if m.nrows() != 2 || m.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "expected a 2x2 table of non-negative integer counts, got {}x{}",
            m.nrows(),
            m.ncols()
        )));
    }
    let mut out = [[0u64; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            let v = m[(r, c)];
            if !v.is_finite() || v < 0.0 || (v - v.round()).abs() > 1e-9 {
                return Err(PyValueError::new_err(format!(
                    "table entry ({r}, {c}) must be a non-negative integer, got {v}"
                )));
            }
            out[r][c] = v.round() as u64;
        }
    }
    Ok(out)
}

fn posthoc_to_pylist<'py>(
    py: Python<'py>,
    rows: Vec<PostHocComparison>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for row in rows {
        let d = PyDict::new(py);
        d.set_item("group_i", row.group_i)?;
        d.set_item("group_j", row.group_j)?;
        d.set_item("mean_diff", row.mean_diff)?;
        d.set_item("std_error", row.std_error)?;
        d.set_item("statistic", row.statistic)?;
        d.set_item("df", row.df)?;
        d.set_item("p_value", row.p_value)?;
        match row.conf_int {
            Some(ci) => d.set_item("conf_int", conf_int_to_dict(py, ci)?)?,
            None => d.set_item("conf_int", py.None())?,
        }
        list.append(d)?;
    }
    Ok(list)
}

fn cuped_to_dict<'py>(py: Python<'py>, res: CupedResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("theta", res.theta)?;
    out.set_item("ate", res.ate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("raw_ate", res.raw_ate)?;
    out.set_item("raw_std_error", res.raw_std_error)?;
    out.set_item("variance_reduction_pct", res.variance_reduction_pct)?;
    out.set_item("test", hypothesis_test_to_dict(py, res.test)?)?;
    Ok(out)
}

fn conformal_to_dict<'py>(
    py: Python<'py>,
    res: ConformalIntervals,
) -> PyResult<Bound<'py, PyDict>> {
    let mean_width = res.mean_width();
    let out = PyDict::new(py);
    out.set_item("lower", vec_f64_to_pyarray1(py, res.lower))?;
    out.set_item("upper", vec_f64_to_pyarray1(py, res.upper))?;
    out.set_item("quantile", res.quantile)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("mean_width", mean_width)?;
    Ok(out)
}

fn msprt_to_dict<'py>(py: Python<'py>, res: MsprtResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("n", res.n)?;
    out.set_item("diff_mean", res.diff_mean)?;
    out.set_item("likelihood_ratio", res.likelihood_ratio)?;
    out.set_item("always_valid_p", res.always_valid_p)?;
    out.set_item("rejected", res.rejected)?;
    out.set_item("conf_seq", conf_int_to_dict(py, res.conf_seq)?)?;
    Ok(out)
}

fn boxcox_to_dict<'py>(py: Python<'py>, res: BoxCoxResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("transformed", vec_f64_to_pyarray1(py, res.transformed))?;
    out.set_item("lambda", res.lambda)?;
    out.set_item("max_log_likelihood", res.max_log_likelihood)?;
    match res.conf_int {
        Some(ci) => out.set_item("conf_int", conf_int_to_dict(py, ci)?)?,
        None => out.set_item("conf_int", py.None())?,
    }
    Ok(out)
}

fn ols_1d_to_dict<'py>(py: Python<'py>, res: Ols1dResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("slope", res.slope)?;
    out.set_item("intercept", res.intercept)?;
    out.set_item("r_squared", res.r_squared)?;
    out.set_item("residual_se", res.residual_se)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(out)
}

fn kappa_to_dict<'py>(py: Python<'py>, res: KappaResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("kappa", res.kappa)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("std_error_null", res.std_error_null)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("observed_agreement", res.observed_agreement)?;
    out.set_item("expected_agreement", res.expected_agreement)?;
    out.set_item("kappa_max", res.kappa_max)?;
    match res.conf_int {
        Some(ci) => out.set_item("conf_int", conf_int_to_dict(py, ci)?)?,
        None => out.set_item("conf_int", py.None())?,
    }
    Ok(out)
}

fn parse_tie_method(name: &str) -> PyResult<TieMethod> {
    match name.to_ascii_lowercase().as_str() {
        "average" | "avg" => Ok(TieMethod::Average),
        "min" => Ok(TieMethod::Min),
        "max" => Ok(TieMethod::Max),
        "dense" => Ok(TieMethod::Dense),
        "ordinal" => Ok(TieMethod::Ordinal),
        other => Err(PyValueError::new_err(format!(
            "invalid rank method `{other}` (expected 'average', 'min', 'max', 'dense', or 'ordinal')"
        ))),
    }
}

fn parse_ad_distribution(name: &str) -> PyResult<AdDistribution> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "norm" => Ok(AdDistribution::Normal),
        "expon" | "exponential" => Ok(AdDistribution::Exponential),
        "logistic" => Ok(AdDistribution::Logistic),
        "gumbel_r" | "gumbel" | "extreme1" | "gumbel_right" => Ok(AdDistribution::GumbelRight),
        "gumbel_l" | "gumbel_left" => Ok(AdDistribution::GumbelLeft),
        other => Err(PyValueError::new_err(format!(
            "invalid Anderson-Darling dist `{other}` (expected 'normal', 'expon', 'logistic', 'gumbel_r', or 'gumbel_l')"
        ))),
    }
}

fn parse_lilliefors_dist(name: &str) -> PyResult<LillieforsDist> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "norm" => Ok(LillieforsDist::Normal),
        "expon" | "exponential" => Ok(LillieforsDist::Exponential),
        other => Err(PyValueError::new_err(format!(
            "invalid Lilliefors dist `{other}` (expected 'normal' or 'expon')"
        ))),
    }
}

fn parse_prop_ci_method(name: &str) -> PyResult<PropCiMethod> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "wald" => Ok(PropCiMethod::Normal),
        "wilson" => Ok(PropCiMethod::Wilson),
        "agresti_coull" | "agresti-coull" | "ac" => Ok(PropCiMethod::AgrestiCoull),
        "beta" | "clopper_pearson" | "clopper-pearson" | "exact" => Ok(PropCiMethod::Beta),
        "jeffreys" | "jeffrey" => Ok(PropCiMethod::Jeffreys),
        other => Err(PyValueError::new_err(format!(
            "invalid proportion_confint method `{other}` (expected 'normal', 'wilson', 'agresti_coull', 'beta', or 'jeffreys')"
        ))),
    }
}

fn parse_diff_entropy_method(name: &str) -> PyResult<DiffEntropyMethod> {
    match name.to_ascii_lowercase().as_str() {
        "vasicek" => Ok(DiffEntropyMethod::Vasicek),
        "van_es" | "van-es" | "vanes" => Ok(DiffEntropyMethod::VanEs),
        "ebrahimi" => Ok(DiffEntropyMethod::Ebrahimi),
        "correa" => Ok(DiffEntropyMethod::Correa),
        other => Err(PyValueError::new_err(format!(
            "invalid differential_entropy method `{other}` (expected 'vasicek', 'van_es', 'ebrahimi', or 'correa')"
        ))),
    }
}

fn parse_kappa_weights(name: &str) -> PyResult<KappaWeights> {
    match name.to_ascii_lowercase().as_str() {
        "unweighted" | "none" | "equal" => Ok(KappaWeights::Unweighted),
        "linear" => Ok(KappaWeights::Linear),
        "quadratic" | "squared" => Ok(KappaWeights::Quadratic),
        other => Err(PyValueError::new_err(format!(
            "invalid cohens_kappa weights `{other}` (expected 'unweighted', 'linear', or 'quadratic')"
        ))),
    }
}

fn parse_meta_method(name: &str) -> PyResult<MetaMethod> {
    match name.to_ascii_lowercase().as_str() {
        "fixed" | "fe" | "common" => Ok(MetaMethod::Fixed),
        "dl" | "dersimonian_laird" | "der_simonian_laird" | "dersimonian-laird" => {
            Ok(MetaMethod::DerSimonianLaird)
        }
        "pm" | "paule_mandel" | "paule-mandel" => Ok(MetaMethod::PauleMandel),
        "reml" => Ok(MetaMethod::Reml),
        other => Err(PyValueError::new_err(format!(
            "invalid meta_analysis method `{other}` (expected 'fixed', 'dl', 'pm', or 'reml')"
        ))),
    }
}

fn meta_method_name(method: MetaMethod) -> &'static str {
    match method {
        MetaMethod::Fixed => "fixed",
        MetaMethod::DerSimonianLaird => "dl",
        MetaMethod::PauleMandel => "pm",
        MetaMethod::Reml => "reml",
    }
}

fn extract_u64_scalar_or_vec(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    if let Ok(v) = obj.extract::<u64>() {
        return Ok(vec![v]);
    }
    if let Ok(v) = obj.extract::<i64>() {
        let u = u64::try_from(v).map_err(|_| {
            PyValueError::new_err(format!("{name} must be non-negative integer, got {v}"))
        })?;
        return Ok(vec![u]);
    }
    let vals = extract_usize_vec(obj)?;
    Ok(vals.into_iter().map(|v| v as u64).collect())
}

fn dict_req_f64(params: &Bound<'_, PyDict>, keys: &[&str], dist_name: &str) -> PyResult<f64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<f64>();
        }
    }
    Err(PyValueError::new_err(format!(
        "distribution `{dist_name}` requires parameter {}",
        keys.join(" or ")
    )))
}

fn dict_opt_f64(params: &Bound<'_, PyDict>, keys: &[&str], default: f64) -> PyResult<f64> {
    for &k in keys {
        if let Some(v) = params.get_item(k)? {
            return v.extract::<f64>();
        }
    }
    Ok(default)
}

fn dict_has_key(params: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    Ok(params.get_item(key)?.is_some())
}

fn build_continuous_dist_from_dict(
    name: &str,
    params: &Bound<'_, PyDict>,
) -> PyResult<Box<dyn ContinuousDist + Send + Sync>> {
    let dist: Box<dyn ContinuousDist + Send + Sync> = match name {
        "normal" | "norm" | "standard_normal" => Box::new(
            Normal::new(
                dict_opt_f64(params, &["mu", "loc"], 0.0)?,
                dict_opt_f64(params, &["sigma", "scale"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "lognormal" | "lognorm" => Box::new(
            LogNormal::new(
                dict_opt_f64(params, &["mu", "loc"], 0.0)?,
                dict_opt_f64(params, &["sigma", "scale"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "half_normal" | "halfnorm" => Box::new(
            HalfNormal::new(dict_opt_f64(params, &["sigma", "scale"], 1.0)?)
                .map_err(so_err_to_py)?,
        ),
        "student_t" | "t" => Box::new(
            StudentT::new(dict_req_f64(params, &["df", "nu"], name)?).map_err(so_err_to_py)?,
        ),
        "cauchy" => Box::new(
            Cauchy::new(
                dict_opt_f64(params, &["loc", "x0"], 0.0)?,
                dict_opt_f64(params, &["scale", "gamma"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "laplace" => Box::new(
            Laplace::new(
                dict_opt_f64(params, &["loc", "mu"], 0.0)?,
                dict_opt_f64(params, &["scale", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "logistic" => Box::new(
            Logistic::new(
                dict_opt_f64(params, &["loc", "mu"], 0.0)?,
                dict_opt_f64(params, &["scale", "s"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "uniform" => Box::new(
            Uniform::new(
                dict_opt_f64(params, &["low", "a", "loc"], 0.0)?,
                dict_opt_f64(params, &["high", "b"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "expon" | "exponential" => {
            if dict_has_key(params, "scale")? && !dict_has_key(params, "rate")? {
                Box::new(
                    Exponential::from_scale(dict_req_f64(params, &["scale"], name)?)
                        .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    Exponential::new(dict_opt_f64(params, &["rate", "lam", "lambda"], 1.0)?)
                        .map_err(so_err_to_py)?,
                )
            }
        }
        "gamma" => {
            let shape = dict_req_f64(params, &["shape", "a", "alpha"], name)?;
            if dict_has_key(params, "scale")? && !dict_has_key(params, "rate")? {
                Box::new(
                    Gamma::from_shape_scale(shape, dict_req_f64(params, &["scale"], name)?)
                        .map_err(so_err_to_py)?,
                )
            } else {
                Box::new(
                    Gamma::new(shape, dict_opt_f64(params, &["rate", "beta"], 1.0)?)
                        .map_err(so_err_to_py)?,
                )
            }
        }
        "invgamma" | "inverse_gamma" => Box::new(
            InverseGamma::new(
                dict_req_f64(params, &["shape", "a", "alpha"], name)?,
                dict_opt_f64(params, &["scale", "beta"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "chi2" | "chi_squared" | "chisq" => {
            Box::new(ChiSquared::new(dict_req_f64(params, &["df"], name)?).map_err(so_err_to_py)?)
        }
        "f" | "fisher_f" => Box::new(
            FisherF::new(
                dict_req_f64(params, &["df1", "dfn"], name)?,
                dict_req_f64(params, &["df2", "dfd"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "beta" => Box::new(
            Beta::new(
                dict_req_f64(params, &["alpha", "a"], name)?,
                dict_req_f64(params, &["beta", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "skewnorm" | "skew_normal" => Box::new(
            SkewNormal::new(
                dict_opt_f64(params, &["loc", "xi"], 0.0)?,
                dict_opt_f64(params, &["scale", "omega"], 1.0)?,
                dict_req_f64(params, &["alpha", "a"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "weibull" | "weibull_min" => Box::new(
            Weibull::new(
                dict_req_f64(params, &["shape", "c", "k"], name)?,
                dict_opt_f64(params, &["scale", "lam", "lambda"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "invgauss" | "inverse_gaussian" => Box::new(
            InverseGaussian::new(
                dict_req_f64(params, &["mu"], name)?,
                dict_req_f64(params, &["lambda", "lam", "shape"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "rayleigh" => Box::new(
            Rayleigh::new(dict_opt_f64(params, &["scale", "sigma"], 1.0)?).map_err(so_err_to_py)?,
        ),
        "gumbel" | "gumbel_r" => Box::new(
            Gumbel::new(
                dict_opt_f64(params, &["loc", "mu"], 0.0)?,
                dict_opt_f64(params, &["scale", "beta"], 1.0)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gev" | "genextreme" => Box::new(
            GeneralizedExtremeValue::new(
                dict_opt_f64(params, &["loc", "mu"], 0.0)?,
                dict_opt_f64(params, &["scale", "sigma"], 1.0)?,
                dict_req_f64(params, &["shape", "xi", "c"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "gpd" | "genpareto" => Box::new(
            GeneralizedPareto::new(
                dict_opt_f64(params, &["loc", "mu"], 0.0)?,
                dict_opt_f64(params, &["scale", "sigma"], 1.0)?,
                dict_req_f64(params, &["shape", "xi", "c"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        "pareto" => Box::new(
            Pareto::new(
                dict_opt_f64(params, &["scale", "xm"], 1.0)?,
                dict_req_f64(params, &["shape", "alpha", "b"], name)?,
            )
            .map_err(so_err_to_py)?,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported continuous distribution `{other}` for 1-sample GOF test"
            )));
        }
    };
    Ok(dist)
}

fn build_continuous_dist(
    py: Python<'_>,
    dist_name: &str,
    params: Option<&Bound<'_, PyAny>>,
) -> PyResult<Box<dyn ContinuousDist + Send + Sync>> {
    let lower = dist_name.to_ascii_lowercase();
    let Some(p_obj) = params else {
        let empty = PyDict::new(py);
        return build_continuous_dist_from_dict(&lower, &empty);
    };
    if let Ok(d) = p_obj.cast::<PyDict>() {
        return build_continuous_dist_from_dict(&lower, d);
    }
    let vals_h = Array1F64::extract(p_obj)?;
    let vals = vals_h.as_slice()?;
    let d = PyDict::new(py);
    match lower.as_str() {
        "normal" | "norm" | "standard_normal" | "lognormal" | "lognorm" => {
            if let Some(&v0) = vals.first() {
                d.set_item("mu", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("sigma", v1)?;
            }
        }
        "cauchy" | "laplace" | "logistic" | "gumbel" | "gumbel_r" => {
            if let Some(&v0) = vals.first() {
                d.set_item("loc", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("scale", v1)?;
            }
        }
        "uniform" => {
            if let Some(&v0) = vals.first() {
                d.set_item("low", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("high", v1)?;
            }
        }
        "expon" | "exponential" => {
            if let Some(&v0) = vals.first() {
                d.set_item("rate", v0)?;
            }
        }
        "student_t" | "t" | "chi2" | "chi_squared" | "chisq" => {
            if let Some(&v0) = vals.first() {
                d.set_item("df", v0)?;
            }
        }
        "f" | "fisher_f" => {
            if let Some(&v0) = vals.first() {
                d.set_item("df1", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("df2", v1)?;
            }
        }
        "gamma" => {
            if let Some(&v0) = vals.first() {
                d.set_item("shape", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("rate", v1)?;
            }
        }
        "invgamma" | "inverse_gamma" | "weibull" | "weibull_min" => {
            if let Some(&v0) = vals.first() {
                d.set_item("shape", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("scale", v1)?;
            }
        }
        "beta" => {
            if let Some(&v0) = vals.first() {
                d.set_item("alpha", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("beta", v1)?;
            }
        }
        "invgauss" | "inverse_gaussian" => {
            if let Some(&v0) = vals.first() {
                d.set_item("mu", v0)?;
            }
            if let Some(&v1) = vals.get(1) {
                d.set_item("lambda", v1)?;
            }
        }
        "rayleigh" | "half_normal" | "halfnorm" => {
            if let Some(&v0) = vals.first() {
                d.set_item("scale", v0)?;
            }
        }
        "pareto" => {
            if vals.len() == 1 {
                d.set_item("shape", vals[0])?;
            } else if vals.len() >= 2 {
                d.set_item("scale", vals[0])?;
                d.set_item("shape", vals[1])?;
            }
        }
        "skewnorm" | "skew_normal" => {
            if vals.len() == 1 {
                d.set_item("alpha", vals[0])?;
            } else if vals.len() >= 3 {
                d.set_item("loc", vals[0])?;
                d.set_item("scale", vals[1])?;
                d.set_item("alpha", vals[2])?;
            }
        }
        "gev" | "genextreme" | "gpd" | "genpareto" => {
            if vals.len() == 1 {
                d.set_item("shape", vals[0])?;
            } else if vals.len() >= 3 {
                d.set_item("loc", vals[0])?;
                d.set_item("scale", vals[1])?;
                d.set_item("shape", vals[2])?;
            }
        }
        _ => {}
    }
    build_continuous_dist_from_dict(&lower, &d)
}

enum OneSampleCdf {
    Dist(Box<dyn ContinuousDist + Send + Sync>),
    Precomputed(Vec<f64>),
}

fn resolve_one_sample_cdf(
    py: Python<'_>,
    x_obj: &Bound<'_, PyAny>,
    xs: &[f64],
    dist: Option<&Bound<'_, PyAny>>,
    params: Option<&Bound<'_, PyAny>>,
    cdf_values: Option<&Bound<'_, PyAny>>,
) -> PyResult<OneSampleCdf> {
    if let Some(cv) = cdf_values {
        validate_finite_slice("x", xs).map_err(so_err_to_py)?;
        let cvh = Array1F64::extract(cv)?;
        let cvs = cvh.as_slice()?;
        if cvs.len() != xs.len() {
            return Err(PyValueError::new_err(format!(
                "cdf_values length ({}) must match x length ({})",
                cvs.len(),
                xs.len()
            )));
        }
        return Ok(OneSampleCdf::Precomputed(cvs.to_vec()));
    }
    if let Some(d_obj) = dist
        && d_obj.is_callable()
    {
        validate_finite_slice("x", xs).map_err(so_err_to_py)?;
        if let Ok(vec_res) = d_obj.call1((x_obj,))
            && let Ok(arr_h) = Array1F64::extract(&vec_res)
            && let Ok(slice) = arr_h.as_slice()
            && slice.len() == xs.len()
        {
            return Ok(OneSampleCdf::Precomputed(slice.to_vec()));
        }
        let mut out = Vec::with_capacity(xs.len());
        for &xi in xs {
            out.push(d_obj.call1((xi,))?.extract::<f64>()?);
        }
        return Ok(OneSampleCdf::Precomputed(out));
    }
    let dist_name = match dist {
        Some(d_obj) => d_obj.extract::<String>()?,
        None => "normal".to_owned(),
    };
    let d_box = build_continuous_dist(py, &dist_name, params)?;
    Ok(OneSampleCdf::Dist(d_box))
}

// ============================================================================
// 0. Frozen read-only Mapping rich handles for legacy stats endpoints (Track 5C)
// ============================================================================

define_frozen_mapping_handle!(
    PyDescribeResult,
    name = "DescribeResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `describe`.",
);

define_frozen_mapping_handle!(
    PyChi2ContingencyResult,
    name = "Chi2ContingencyResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `chi2_contingency`.",
);

define_frozen_mapping_handle!(
    PyMultipleTestingResult,
    name = "MultipleTestingResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `adjust_pvalues`.",
);

define_frozen_mapping_handle!(
    PyKdeResult,
    name = "KdeResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `kde1d_eval` and `kde_nd_eval`.",
);

define_frozen_mapping_handle!(
    PyBootstrapResult,
    name = "BootstrapResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `bootstrap_mean_ci`.",
);

define_frozen_mapping_handle!(
    PyJackknifeResult,
    name = "JackknifeResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `jackknife_mean`.",
);

define_frozen_mapping_handle!(
    PyCupedResult,
    name = "CupedResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `cuped_ab_test` and `cupac_lin_ab_test`.",
);

define_frozen_mapping_handle!(
    PyRatioMetricResult,
    name = "RatioMetricResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `ratio_metric_ab_test`.",
);

define_frozen_mapping_handle!(
    PyMsprtResult,
    name = "MsprtResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `msprt_normal`.",
);

define_frozen_mapping_handle!(
    PyConformalIntervalsResult,
    name = "ConformalIntervalsResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by conformal regression interval endpoints.",
);

define_frozen_mapping_handle!(
    PyApsResult,
    name = "ApsResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `adaptive_prediction_sets` and `raps_prediction_sets`.",
);

define_frozen_mapping_handle!(
    PyEcdfResult,
    name = "EcdfResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `ecdf`.",
);

define_frozen_mapping_handle!(
    PyLogRankSampleSizeResult,
    name = "LogRankSampleSizeResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `sample_size_log_rank`.",
);

define_frozen_mapping_handle!(
    PyAndersonKsampResult,
    name = "AndersonKsampResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `anderson_ksamp`.",
);

define_frozen_mapping_handle!(
    PyDunnettTestResult,
    name = "DunnettTestResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `dunnett_test`.",
);

define_frozen_mapping_handle!(
    PyPowerTransformResult,
    name = "PowerTransformResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `boxcox_transform` and `yeojohnson_transform`.",
);

define_frozen_mapping_handle!(
    PyOddsRatioResult,
    name = "OddsRatioResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `odds_ratio_2x2`.",
);

define_frozen_mapping_handle!(
    PyRelativeRiskResult,
    name = "RelativeRiskResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `relative_risk_2x2`.",
);

define_frozen_mapping_handle!(
    PyConfIntResult,
    name = "ConfIntResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `proportion_confint`.",
);

define_frozen_mapping_handle!(
    PyTostResult,
    name = "TostResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by TOST equivalence testing endpoints.",
);

define_frozen_mapping_handle!(
    PyKappaResult,
    name = "KappaResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `cohens_kappa` and `fleiss_kappa`.",
);

define_frozen_mapping_handle!(
    PyMetaAnalysisResult,
    name = "MetaAnalysisResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `meta_analysis`.",
);

define_frozen_mapping_handle!(
    PyOls1dResult,
    name = "Ols1dResult",
    module = "statoxide.stats",
    doc = "Frozen rich result handle returned by `ols_1d` and `wls_1d`.",
);
// ============================================================================
// 1. Descriptive & robust statistics
// ============================================================================

/// Compute comprehensive univariate descriptive summary statistics.
#[pyfunction]
fn describe(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyDescribeResult> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let res = py
        .detach(|| so_stats::describe(x_slice))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("count", res.count)?;
    out.set_item("mean", res.mean)?;
    out.set_item("std", res.std)?;
    out.set_item("variance", res.variance)?;
    out.set_item("min", res.min)?;
    out.set_item("q25", res.q25)?;
    out.set_item("median", res.median)?;
    out.set_item("q75", res.q75)?;
    out.set_item("max", res.max)?;
    out.set_item("iqr", res.iqr)?;
    out.set_item("mad", res.mad)?;
    out.set_item("skewness", res.skewness)?;
    out.set_item("kurtosis", res.kurtosis)?;
    Ok(PyDescribeResult::from_dict(out))
}

/// Compute Hyndman-Fan sample quantile(s) (`r1`..`r9`) for scalar or 1D array `q`.
#[pyfunction]
#[pyo3(signature = (x, q, method = "r7"))]
fn quantile<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    q: &Bound<'py, PyAny>,
    method: &str,
) -> PyResult<Py<PyAny>> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    let q_in = ScalarOrArray1::extract(q)?;
    let qm = parse_quantile_method(method)?;
    match q_in {
        ScalarOrArray1::Scalar(qv) => {
            let val = py
                .detach(|| so_stats::quantile(x_slice, qv, qm))
                .map_err(so_err_to_py)?;
            Ok(val.into_pyobject(py)?.into_any().unbind())
        }
        ScalarOrArray1::Array(q_arr) => {
            let qs = q_arr.as_slice()?;
            let vals = py
                .detach(|| so_stats::quantiles(x_slice, qs, qm))
                .map_err(so_err_to_py)?;
            Ok(vec_f64_to_pyarray1(py, vals).into_any().unbind())
        }
    }
}

/// Sample skewness matching `scipy.stats.skew(x, bias=bias)`.
#[pyfunction]
#[pyo3(signature = (x, bias = true))]
fn skewness(py: Python<'_>, x: &Bound<'_, PyAny>, bias: bool) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::skewness(x_slice, bias))
        .map_err(so_err_to_py)
}

/// Sample kurtosis matching `scipy.stats.kurtosis(x, fisher=fisher, bias=bias)`.
#[pyfunction]
#[pyo3(signature = (x, fisher = true, bias = true))]
fn kurtosis(py: Python<'_>, x: &Bound<'_, PyAny>, fisher: bool, bias: bool) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::kurtosis(x_slice, fisher, bias))
        .map_err(so_err_to_py)
}

/// Rousseeuw-Croux Qn robust scale estimator.
#[pyfunction]
fn qn_scale(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::qn_scale(x_slice))
        .map_err(so_err_to_py)
}

/// Rousseeuw-Croux Sn robust scale estimator.
#[pyfunction]
fn sn_scale(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::sn_scale(x_slice))
        .map_err(so_err_to_py)
}

/// Huber M-estimator of location with fixed MAD scale.
#[pyfunction]
#[pyo3(signature = (x, c = 1.345, tol = 1e-10, max_iter = 100))]
fn huber_location(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    c: f64,
    tol: f64,
    max_iter: usize,
) -> PyResult<f64> {
    let x_holder = Array1F64::extract(x)?;
    let x_slice = x_holder.as_slice()?;
    py.detach(|| so_stats::huber_location(x_slice, c, tol, max_iter))
        .map_err(so_err_to_py)
}

// ============================================================================
// 2. Correlations
// ============================================================================

/// Pearson product-moment correlation test with exact Student-t p-value and Fisher-z 95% CI.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn pearson_r(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::pearson_r(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Spearman rank correlation test with average-tie ranking.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn spearman_r(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::spearman_r(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Knight's O(n log n) Kendall tau correlation test (`a`, `b`, or `c`).
#[pyfunction]
#[pyo3(signature = (x, y, variant = "b", alternative = "two-sided"))]
fn kendall_tau(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    variant: &str,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let kv = parse_kendall_variant(variant)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::kendall_tau(xs, ys, kv, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Szekely-Rizzo biased sample distance correlation.
#[pyfunction]
fn distance_correlation(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::distance_correlation(xs, ys))
        .map_err(so_err_to_py)
}

/// Szekely-Rizzo unbiased U-centered distance correlation.
#[pyfunction]
fn distance_correlation_u(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::distance_correlation_u(xs, ys))
        .map_err(so_err_to_py)
}

/// Hilbert-Schmidt Independence Criterion (HSIC) with RBF kernels.
#[pyfunction]
#[pyo3(signature = (x, y, sigma_x = None, sigma_y = None))]
fn hsic(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    sigma_x: Option<f64>,
    sigma_y: Option<f64>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::hsic(xs, ys, sigma_x, sigma_y))
        .map_err(so_err_to_py)
}

// ============================================================================
// 3. Parametric hypothesis tests, normality, GOF & ANOVA
// ============================================================================

/// One-sample Student's t-test.
#[pyfunction]
#[pyo3(signature = (x, popmean = 0.0, alternative = "two-sided"))]
fn t_test_1samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    popmean: f64,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_1samp(xs, popmean, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Two-sample independent t-test (Student if `equal_var=True`, Welch if `False`).
#[pyfunction]
#[pyo3(signature = (x, y, equal_var = true, alternative = "two-sided"))]
fn t_test_ind(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    equal_var: bool,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_ind(xs, ys, equal_var, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Paired-sample Student's t-test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn t_test_rel(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_rel(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Levene / Brown-Forsythe test for homogeneity of variances.
#[pyfunction]
#[pyo3(signature = (groups, center = "median", proportiontocut = 0.05))]
fn levene_test(
    py: Python<'_>,
    groups: &Bound<'_, PyAny>,
    center: &str,
    proportiontocut: f64,
) -> PyResult<PyHypothesisTestResult> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let lc = parse_levene_center(center, proportiontocut)?;
    let res = py
        .detach(|| so_stats::levene_test(&slices, lc))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Bartlett's test for homogeneity of variances across groups.
#[pyfunction]
fn bartlett_test(py: Python<'_>, groups: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::bartlett_test(&slices))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Royston AS R94 Shapiro-Wilk normality test (`3 <= n <= 5000`).
#[pyfunction]
fn shapiro_wilk(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::shapiro_wilk(xs))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Jarque-Bera goodness-of-fit test for normality.
#[pyfunction]
fn jarque_bera(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::jarque_bera(xs))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// D'Agostino-Pearson omnibus K^2 normality test.
#[pyfunction]
fn dagostino_pearson(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::dagostino_pearson(xs))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Stephens Anderson-Darling test for composite normality.
#[pyfunction]
fn anderson_darling_normal(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::anderson_darling_normal(xs))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// One-sample Kolmogorov-Smirnov test against Normal(mu, sigma).
#[pyfunction]
#[pyo3(signature = (x, mu = 0.0, sigma = 1.0, alternative = "two-sided"))]
fn ks_1samp_normal(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    mu: f64,
    sigma: f64,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let norm = Normal::new(mu, sigma).map_err(so_err_to_py)?;
    let res = py
        .detach(|| so_stats::ks_1samp(xs, |v| norm.cdf(v), alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Two-sample Kolmogorov-Smirnov test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn ks_2samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::ks_2samp(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Two-sample Cramer-von Mises goodness-of-fit test.
#[pyfunction]
fn cramer_von_mises_2samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::cramer_von_mises_2samp(xs, ys))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// One-way classical ANOVA F-test.
#[pyfunction]
fn anova_oneway(py: Python<'_>, groups: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::anova_oneway(&slices))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Welch's unequal-variance one-way ANOVA test.
#[pyfunction]
fn welch_anova(py: Python<'_>, groups: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::welch_anova(&slices))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Tukey-Kramer Honestly Significant Difference (HSD) pairwise post-hoc comparisons.
#[pyfunction]
#[pyo3(signature = (groups, alpha = 0.05))]
fn tukey_hsd<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyList>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let rows = py
        .detach(|| so_stats::tukey_hsd(&slices, alpha))
        .map_err(so_err_to_py)?;
    posthoc_to_pylist(py, rows)
}

/// Games-Howell unequal-variance pairwise post-hoc comparisons.
#[pyfunction]
#[pyo3(signature = (groups, alpha = 0.05))]
fn games_howell<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyList>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let rows = py
        .detach(|| so_stats::games_howell(&slices, alpha))
        .map_err(so_err_to_py)?;
    posthoc_to_pylist(py, rows)
}

// ============================================================================
// 4. Nonparametric & contingency tests
// ============================================================================

/// Mann-Whitney U (Wilcoxon rank-sum) two-sample test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided", continuity = true))]
fn mann_whitney_u(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
    continuity: bool,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::mann_whitney_u(xs, ys, alt, continuity))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Wilcoxon signed-rank test (`wilcox` or `pratt` zero handling).
#[pyfunction]
#[pyo3(signature = (x, y = None, alternative = "two-sided", zero_method = "wilcox", continuity = false))]
fn wilcoxon_signed_rank(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: Option<&Bound<'_, PyAny>>,
    alternative: &str,
    zero_method: &str,
    continuity: bool,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = match y {
        Some(yv) => Some(Array1F64::extract(yv)?),
        None => None,
    };
    let xs = xh.as_slice()?;
    let ys = match &yh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let alt = parse_alternative(alternative)?;
    let zm = parse_wilcoxon_zero_method(zero_method)?;
    let res = py
        .detach(|| so_stats::wilcoxon_signed_rank(xs, ys, alt, zm, continuity))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Kruskal-Wallis H-test across two or more independent groups.
#[pyfunction]
fn kruskal_wallis(py: Python<'_>, groups: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::kruskal_wallis(&slices))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Friedman chi-squared test for repeated measures (`blocks` has shape `(n_blocks, n_treatments)`).
#[pyfunction]
fn friedman_test(py: Python<'_>, blocks: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let bh = Array2F64::extract(blocks)?;
    let bref = bh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::friedman_test(bref))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Brunner-Munzel nonparametric stochastic-equality test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn brunner_munzel(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::brunner_munzel(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Pearson chi-squared goodness-of-fit test.
#[pyfunction]
#[pyo3(signature = (observed, expected = None, ddof = 0))]
fn chi2_gof(
    py: Python<'_>,
    observed: &Bound<'_, PyAny>,
    expected: Option<&Bound<'_, PyAny>>,
    ddof: usize,
) -> PyResult<PyHypothesisTestResult> {
    let oh = Array1F64::extract(observed)?;
    let eh = match expected {
        Some(ev) => Some(Array1F64::extract(ev)?),
        None => None,
    };
    let os = oh.as_slice()?;
    let es = match &eh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let res = py
        .detach(|| so_stats::chi2_gof(os, es, ddof))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Contingency-table chi-squared test (Pearson + optional Yates + G-test + Cramer's V).
#[pyfunction]
#[pyo3(signature = (table, correction = true))]
fn chi2_contingency(
    py: Python<'_>,
    table: &Bound<'_, PyAny>,
    correction: bool,
) -> PyResult<PyChi2ContingencyResult> {
    let th = Array2F64::extract(table)?;
    let tref = th.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::chi2_contingency(tref, correction))
        .map_err(so_err_to_py)?;
    let exp_arr = PyArray1::from_vec(py, res.expected).reshape([res.nrows, res.ncols])?;
    let out = PyDict::new(py);
    out.set_item("pearson", hypothesis_test_to_dict(py, res.pearson)?)?;
    out.set_item("g_test", hypothesis_test_to_dict(py, res.g_test)?)?;
    out.set_item("expected", exp_arr)?;
    out.set_item("cramers_v", res.cramers_v)?;
    Ok(PyChi2ContingencyResult::from_dict(out))
}

/// Fisher's exact test for a 2x2 contingency table.
#[pyfunction]
#[pyo3(signature = (table, alternative = "two-sided"))]
fn fisher_exact_2x2(
    py: Python<'_>,
    table: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let tab = extract_2x2_u64(table)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::fisher_exact_2x2(tab, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// McNemar's test for paired nominal 2x2 data.
#[pyfunction]
#[pyo3(signature = (table, exact = true, continuity = true))]
fn mcnemar_test(
    py: Python<'_>,
    table: &Bound<'_, PyAny>,
    exact: bool,
    continuity: bool,
) -> PyResult<PyHypothesisTestResult> {
    let tab = extract_2x2_u64(table)?;
    let res = py
        .detach(|| so_stats::mcnemar_test(tab, exact, continuity))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Exact two-sided or one-sided binomial test with Clopper-Pearson confidence interval.
#[pyfunction]
#[pyo3(signature = (k, n, p0 = 0.5, alternative = "two-sided"))]
fn binomial_test(
    py: Python<'_>,
    k: u64,
    n: u64,
    p0: f64,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::binomial_test(k, n, p0, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

// ============================================================================
// 5. Multiple testing
// ============================================================================

/// Adjust p-values for multiple comparisons (Bonferroni, Sidak, Holm, Holm-Sidak,
/// Hochberg, Hommel, BH, BY, Storey q-values).
#[pyfunction]
#[pyo3(signature = (pvalues, alpha = 0.05, method = "bh", lam = 0.5))]
fn adjust_pvalues(
    py: Python<'_>,
    pvalues: &Bound<'_, PyAny>,
    alpha: f64,
    method: &str,
    lam: f64,
) -> PyResult<PyMultipleTestingResult> {
    let ph = Array1F64::extract(pvalues)?;
    let ps = ph.as_slice()?;
    let mt = parse_mt_method(method, lam)?;
    let res = py
        .detach(|| so_stats::adjust_pvalues(ps, alpha, mt))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("alpha", res.alpha)?;
    out.set_item(
        "adjusted_pvalues",
        vec_f64_to_pyarray1(py, res.adjusted_pvalues),
    )?;
    out.set_item("rejected", vec_bool_to_pyarray1(py, res.rejected))?;
    out.set_item("pi0_hat", res.pi0_hat)?;
    Ok(PyMultipleTestingResult::from_dict(out))
}

/// Adjust p-values for multiple comparisons using pure-Rust, zero-libm, non-FMA
/// 106-bit double-double arithmetic (`bh`, `by`, `bonferroni`, `holm`, `hochberg`,
/// `hommel`, `storey`).
#[pyfunction]
#[pyo3(signature = (pvalues, alpha = 0.05, method = "bh", lam = 0.5))]
fn adjust_pvalues_dd(
    py: Python<'_>,
    pvalues: &Bound<'_, PyAny>,
    alpha: f64,
    method: &str,
    lam: f64,
) -> PyResult<PyMultipleTestingResult> {
    let ph = Array1F64::extract(pvalues)?;
    let ps = ph.as_slice()?;
    let mt = parse_mt_method(method, lam)?;
    let res = py
        .detach(|| so_stats::adjust_pvalues_dd(ps, alpha, mt))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("alpha", res.alpha)?;
    out.set_item(
        "adjusted_pvalues",
        vec_f64_to_pyarray1(py, res.adjusted_pvalues),
    )?;
    out.set_item("rejected", vec_bool_to_pyarray1(py, res.rejected))?;
    out.set_item("pi0_hat", res.pi0_hat)?;
    Ok(PyMultipleTestingResult::from_dict(out))
}

/// Romano-Wolf stepdown FWER-adjusted p-values from bootstrap/permutation statistics.
#[pyfunction]
fn romano_wolf_stepdown<'py>(
    py: Python<'py>,
    t_obs: &Bound<'py, PyAny>,
    t_boot: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let oh = Array1F64::extract(t_obs)?;
    let bh = Array2F64::extract(t_boot)?;
    let os = oh.as_slice()?;
    let bref = bh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::romano_wolf_stepdown(os, bref))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

// ============================================================================
// 6. Kernel density estimation (KDE)
// ============================================================================

/// Fit and evaluate a 1D kernel density estimator (exact or FFT-binned convolution).
#[pyfunction]
#[pyo3(signature = (data, grid = None, kernel = "gaussian", bw = None, method = "exact", grid_min = None, grid_max = None, n_grid = 512))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches unified 1D KDE exact/FFT evaluation surface"
)]
fn kde1d_eval(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    grid: Option<&Bound<'_, PyAny>>,
    kernel: &str,
    bw: Option<&Bound<'_, PyAny>>,
    method: &str,
    grid_min: Option<f64>,
    grid_max: Option<f64>,
    n_grid: usize,
) -> PyResult<PyKdeResult> {
    let dh = Array1F64::extract(data)?;
    let ds = dh.as_slice()?;
    let gh = match grid {
        Some(g) => Some(Array1F64::extract(g)?),
        None => None,
    };
    let gs = match &gh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let kk = parse_kernel_kind(kernel)?;
    let rule = match bw {
        Some(obj) => parse_bandwidth_rule(obj)?,
        None => BandwidthRule::Silverman,
    };
    let use_fft = match method.to_ascii_lowercase().as_str() {
        "exact" => false,
        "fft" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid KDE evaluation method `{other}` (expected 'exact' or 'fft')"
            )));
        }
    };

    let (bandwidth, out_grid, density) = py
        .detach(|| -> so_core::SoResult<(f64, Vec<f64>, Vec<f64>)> {
            let kde = Kde1d::fit(ds, kk, rule)?;
            let h = kde.bandwidth();
            if use_fft {
                let (lo, hi, m) = if let (Some(a), Some(b)) = (grid_min, grid_max) {
                    (a, b, n_grid)
                } else if let Some(g) = gs
                    && g.len() >= 2
                {
                    (g[0], g[g.len() - 1], g.len())
                } else {
                    let mut mn = f64::INFINITY;
                    let mut mx = f64::NEG_INFINITY;
                    for &v in ds {
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                    }
                    (
                        grid_min.unwrap_or(mn - 3.0 * h),
                        grid_max.unwrap_or(mx + 3.0 * h),
                        n_grid,
                    )
                };
                let (xg, dens) = kde.evaluate_grid_fft(lo, hi, m)?;
                Ok((h, xg, dens))
            } else {
                let eval_grid = match gs {
                    Some(g) => g.to_vec(),
                    None => {
                        let mut mn = f64::INFINITY;
                        let mut mx = f64::NEG_INFINITY;
                        for &v in ds {
                            if v < mn {
                                mn = v;
                            }
                            if v > mx {
                                mx = v;
                            }
                        }
                        let lo = grid_min.unwrap_or(mn - 3.0 * h);
                        let hi = grid_max.unwrap_or(mx + 3.0 * h);
                        let m = n_grid.max(2);
                        let step = (hi - lo) / ((m - 1) as f64);
                        (0..m).map(|i| lo + (i as f64) * step).collect()
                    }
                };
                let dens = kde.evaluate_slice(&eval_grid);
                Ok((h, eval_grid, dens))
            }
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("bandwidth", bandwidth)?;
    out.set_item("grid", vec_f64_to_pyarray1(py, out_grid))?;
    out.set_item("density", vec_f64_to_pyarray1(py, density))?;
    Ok(PyKdeResult::from_dict(out))
}

// ============================================================================
// 7. Resampling
// ============================================================================

/// Deterministic Rayon-parallel bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (data, n_boot = 2000, confidence_level = 0.95, method = "bca", seed = 42))]
fn bootstrap_mean_ci(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    n_boot: usize,
    confidence_level: f64,
    method: &str,
    seed: u64,
) -> PyResult<PyBootstrapResult> {
    let dh = Array1F64::extract(data)?;
    let ds = dh.as_slice()?;
    let bm = parse_bootstrap_method(method)?;
    let res = py
        .detach(|| {
            so_stats::bootstrap_ci(
                ds,
                |s| s.iter().sum::<f64>() / (s.len() as f64),
                n_boot,
                confidence_level,
                bm,
                seed,
            )
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("bias", res.bias)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    out.set_item("n_boot", res.n_boot)?;
    out.set_item("replicates", vec_f64_to_pyarray1(py, res.replicates))?;
    Ok(PyBootstrapResult::from_dict(out))
}

/// Deterministic Rayon-parallel two-sample (or paired / correlation) permutation test.
#[pyfunction]
#[pyo3(signature = (x, y, kind = "two_sample", alternative = "two-sided", n_perm = 1000, seed = 42))]
fn permutation_test_two_sample(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kind: &str,
    alternative: &str,
    n_perm: usize,
    seed: u64,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let pk = parse_permutation_kind(kind)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::permutation_test(xs, ys, pk, alt, n_perm, seed))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

// ============================================================================
// 8. Online experimentation & conformal prediction
// ============================================================================

/// Exact noncentral-t power for a balanced two-sample t-test.
#[pyfunction]
#[pyo3(signature = (n_per_group, delta, sigma, alpha = 0.05, alternative = "two-sided"))]
fn power_two_sample_mean(
    py: Python<'_>,
    n_per_group: usize,
    delta: f64,
    sigma: f64,
    alpha: f64,
    alternative: &str,
) -> PyResult<f64> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::power_two_sample_mean(n_per_group, delta, sigma, alpha, alt))
        .map_err(so_err_to_py)
}

/// Exact minimum per-group sample size for a balanced two-sample t-test.
#[pyfunction]
#[pyo3(signature = (delta, sigma, alpha = 0.05, power = 0.8, alternative = "two-sided"))]
fn sample_size_two_sample_mean(
    py: Python<'_>,
    delta: f64,
    sigma: f64,
    alpha: f64,
    power: f64,
    alternative: &str,
) -> PyResult<usize> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::sample_size_two_sample_mean(delta, sigma, alpha, power, alt))
        .map_err(so_err_to_py)
}

/// CUPED (Controlled-experiment Using Pre-Experiment Data) variance-reduced A/B test.
#[pyfunction]
#[pyo3(signature = (y_ctrl, x_ctrl, y_trt, x_trt, alpha = 0.05))]
fn cuped_ab_test(
    py: Python<'_>,
    y_ctrl: &Bound<'_, PyAny>,
    x_ctrl: &Bound<'_, PyAny>,
    y_trt: &Bound<'_, PyAny>,
    x_trt: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyCupedResult> {
    let yc = Array1F64::extract(y_ctrl)?;
    let xc = Array1F64::extract(x_ctrl)?;
    let yt = Array1F64::extract(y_trt)?;
    let xt = Array1F64::extract(x_trt)?;
    let ycs = yc.as_slice()?;
    let xcs = xc.as_slice()?;
    let yts = yt.as_slice()?;
    let xts = xt.as_slice()?;
    let res = py
        .detach(|| so_stats::cuped_ab_test(ycs, xcs, yts, xts, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyCupedResult::from_dict(cuped_to_dict(py, res)?))
}

/// Lin (2013) interacted multivariate CUPAC regression-adjusted A/B test with HC2 SEs.
#[pyfunction]
#[pyo3(signature = (y, treat, covariates, alpha = 0.05))]
fn cupac_lin_ab_test(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    treat: &Bound<'_, PyAny>,
    covariates: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyCupedResult> {
    let yh = Array1F64::extract(y)?;
    let tr = extract_bool_vec(treat)?;
    let ch = Array2F64::extract(covariates)?;
    let ys = yh.as_slice()?;
    let cref = ch.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::cupac_lin_ab_test(ys, &tr, cref, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyCupedResult::from_dict(cuped_to_dict(py, res)?))
}

/// Johari et al. (2017) always-valid mixture Sequential Probability Ratio Test (mSPRT).
#[pyfunction]
#[pyo3(signature = (diff_mean, diff_var, n, tau_sq, alpha = 0.05))]
fn msprt_normal(
    py: Python<'_>,
    diff_mean: f64,
    diff_var: f64,
    n: usize,
    tau_sq: f64,
    alpha: f64,
) -> PyResult<PyMsprtResult> {
    let res = py
        .detach(|| so_stats::msprt_normal(diff_mean, diff_var, n, tau_sq, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyMsprtResult::from_dict(msprt_to_dict(py, res)?))
}

/// Lan-DeMets group-sequential stopping boundaries (O'Brien-Fleming or Pocock).
#[pyfunction]
#[pyo3(signature = (info_fracs, alpha = 0.05, spending = "obrien_fleming"))]
fn group_sequential_bounds<'py>(
    py: Python<'py>,
    info_fracs: &Bound<'py, PyAny>,
    alpha: f64,
    spending: &str,
) -> PyResult<Bound<'py, PyList>> {
    let fh = Array1F64::extract(info_fracs)?;
    let fs = fh.as_slice()?;
    let sp = parse_alpha_spending(spending)?;
    let bounds = py
        .detach(|| so_stats::group_sequential_bounds(fs, alpha, sp))
        .map_err(so_err_to_py)?;
    let list = PyList::empty(py);
    for b in bounds {
        let d = PyDict::new(py);
        d.set_item("stage", b.stage)?;
        d.set_item("info_frac", b.info_frac)?;
        d.set_item("alpha_spent", b.alpha_spent)?;
        d.set_item("incremental_alpha", b.incremental_alpha)?;
        d.set_item("z_bound", b.z_bound)?;
        d.set_item("nominal_p", b.nominal_p)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Split conformal regression intervals with exact finite-sample marginal coverage.
#[pyfunction]
#[pyo3(signature = (cal_y, cal_pred, test_pred, alpha = 0.1))]
fn split_conformal_regression(
    py: Python<'_>,
    cal_y: &Bound<'_, PyAny>,
    cal_pred: &Bound<'_, PyAny>,
    test_pred: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyConformalIntervalsResult> {
    let cy = Array1F64::extract(cal_y)?;
    let cp = Array1F64::extract(cal_pred)?;
    let tp = Array1F64::extract(test_pred)?;
    let cys = cy.as_slice()?;
    let cps = cp.as_slice()?;
    let tps = tp.as_slice()?;
    let res = py
        .detach(|| so_stats::split_conformal_regression(cys, cps, tps, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyConformalIntervalsResult::from_dict(conformal_to_dict(
        py, res,
    )?))
}

/// Conformalized Quantile Regression (CQR) heteroskedastic prediction intervals.
#[pyfunction]
#[pyo3(signature = (cal_y, cal_q_lo, cal_q_hi, test_q_lo, test_q_hi, alpha = 0.1))]
fn cqr_intervals(
    py: Python<'_>,
    cal_y: &Bound<'_, PyAny>,
    cal_q_lo: &Bound<'_, PyAny>,
    cal_q_hi: &Bound<'_, PyAny>,
    test_q_lo: &Bound<'_, PyAny>,
    test_q_hi: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyConformalIntervalsResult> {
    let cy = Array1F64::extract(cal_y)?;
    let clo = Array1F64::extract(cal_q_lo)?;
    let chi = Array1F64::extract(cal_q_hi)?;
    let tlo = Array1F64::extract(test_q_lo)?;
    let thi = Array1F64::extract(test_q_hi)?;
    let cys = cy.as_slice()?;
    let clos = clo.as_slice()?;
    let chis = chi.as_slice()?;
    let tlos = tlo.as_slice()?;
    let this = thi.as_slice()?;
    let res = py
        .detach(|| so_stats::cqr_intervals(cys, clos, chis, tlos, this, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyConformalIntervalsResult::from_dict(conformal_to_dict(
        py, res,
    )?))
}

// ============================================================================
// 8. Wave 2 Extended Bindings (29 previously unbound + 24 Tier-B statistics)
// ============================================================================

/// One-sample Cramer-von Mises goodness-of-fit test against a named `so-dist` CDF,
/// Python callable CDF, or precomputed `cdf_values`.
#[pyfunction]
#[pyo3(signature = (x, dist = None, params = None, cdf_values = None))]
fn cramer_von_mises_1samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    dist: Option<&Bound<'_, PyAny>>,
    params: Option<&Bound<'_, PyAny>>,
    cdf_values: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let cdf = resolve_one_sample_cdf(py, x, xs, dist, params, cdf_values)?;
    let res = py
        .detach(|| match cdf {
            OneSampleCdf::Dist(d) => so_stats::cramer_von_mises_1samp(xs, |v| d.cdf(v)),
            OneSampleCdf::Precomputed(u) => so_stats::cramer_von_mises_1samp(&u, |v| v),
        })
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// One-sample Kolmogorov-Smirnov goodness-of-fit test against a named `so-dist` CDF,
/// Python callable CDF, or precomputed `cdf_values`.
#[pyfunction]
#[pyo3(signature = (x, dist = None, params = None, alternative = "two-sided", cdf_values = None))]
fn ks_1samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    dist: Option<&Bound<'_, PyAny>>,
    params: Option<&Bound<'_, PyAny>>,
    alternative: &str,
    cdf_values: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let cdf = resolve_one_sample_cdf(py, x, xs, dist, params, cdf_values)?;
    let res = py
        .detach(|| match cdf {
            OneSampleCdf::Dist(d) => so_stats::ks_1samp(xs, |v| d.cdf(v), alt),
            OneSampleCdf::Precomputed(u) => so_stats::ks_1samp(&u, |v| v, alt),
        })
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Fligner-Killeen nonparametric k-sample test for homogeneity of variances (median-centered).
#[pyfunction]
#[pyo3(signature = (groups, center = "median"))]
fn fligner_killeen_test(
    py: Python<'_>,
    groups: &Bound<'_, PyAny>,
    center: &str,
) -> PyResult<PyHypothesisTestResult> {
    if !center.eq_ignore_ascii_case("median") {
        return Err(PyValueError::new_err(format!(
            "fligner_killeen_test only supports center='median', got `{center}`"
        )));
    }
    let holders = extract_groups(groups)?;
    let mut slices = Vec::with_capacity(holders.len());
    for h in &holders {
        slices.push(h.as_slice()?);
    }
    let res = py
        .detach(|| so_stats::fligner_killeen_test(&slices))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Classical two-sample F-test for equality of variances.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn f_test_var(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::f_test_var(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// One-sample Z-test for a population mean with known population standard deviation `sigma`.
#[pyfunction]
#[pyo3(signature = (x, popmean, sigma, alternative = "two-sided"))]
fn z_test_1samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    popmean: f64,
    sigma: f64,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::z_test_1samp(xs, popmean, sigma, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Two-sample Z-test for difference in population means with known standard deviations.
#[pyfunction]
#[pyo3(signature = (x, y, sigma_x, sigma_y, diff = 0.0, alternative = "two-sided"))]
fn z_test_2samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    sigma_x: f64,
    sigma_y: f64,
    diff: f64,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    if !diff.is_finite() {
        return Err(PyValueError::new_err(format!(
            "z_test_2samp requires finite diff, got {diff}"
        )));
    }
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| -> so_core::SoResult<so_core::HypothesisTest> {
            if diff == 0.0 {
                return so_stats::z_test_2samp(xs, ys, sigma_x, sigma_y, alt);
            }
            let x_shifted: Vec<f64> = xs.iter().map(|&v| v - diff).collect();
            let mut r = so_stats::z_test_2samp(&x_shifted, ys, sigma_x, sigma_y, alt)?;
            r.estimate = r.estimate.map(|e| e + diff);
            r.null_value = Some(diff);
            if let Some(ci) = r.conf_int {
                r.conf_int = Some(ConfInt::new(ci.lower + diff, ci.upper + diff, ci.level)?);
            }
            Ok(r)
        })
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Upper-tail survival function P(Q >= q) of the Studentized range distribution.
#[pyfunction]
fn studentized_range_sf(py: Python<'_>, q: f64, k: usize, df: f64) -> PyResult<f64> {
    py.detach(|| so_stats::studentized_range_sf(q, k, df))
        .map_err(so_err_to_py)
}

/// Mood's k-sample median test (chi-squared contingency test around the grand median).
#[pyfunction]
fn mood_median_test(py: Python<'_>, groups: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let holders = extract_groups(groups)?;
    let mut slices = Vec::with_capacity(holders.len());
    for h in &holders {
        slices.push(h.as_slice()?);
    }
    let res = py
        .detach(|| so_stats::mood_median_test(&slices))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Cochran's Q test for k >= 2 matched binary (0/1) treatments across n blocks.
#[pyfunction]
fn cochran_q(py: Python<'_>, table: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let mh = Array2F64::extract(table)?;
    let mref = mh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::cochran_q(mref))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Wald-Wolfowitz runs test for randomness above/below the sample median.
#[pyfunction]
#[pyo3(signature = (x, cutoff = "median"))]
fn runs_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    cutoff: &str,
) -> PyResult<PyHypothesisTestResult> {
    if !cutoff.eq_ignore_ascii_case("median") {
        return Err(PyValueError::new_err(format!(
            "runs_test only supports cutoff='median', got `{cutoff}`"
        )));
    }
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::runs_test(xs))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Exact binomial one-sample or paired sign test for the median.
#[pyfunction]
#[pyo3(signature = (x, y = None, m0 = 0.0, alternative = "two-sided"))]
fn sign_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: Option<&Bound<'_, PyAny>>,
    m0: f64,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let yh = match y {
        Some(yo) => Some(Array1F64::extract(yo)?),
        None => None,
    };
    let ys = match &yh {
        Some(h) => {
            let s = h.as_slice()?;
            if s.len() != xs.len() {
                return Err(PyValueError::new_err(format!(
                    "sign_test paired arrays must have equal length ({} vs {})",
                    xs.len(),
                    s.len()
                )));
            }
            Some(s)
        }
        None => None,
    };
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| match ys {
            Some(y_slice) => {
                let diffs: Vec<f64> = xs
                    .iter()
                    .zip(y_slice.iter())
                    .map(|(&a, &b)| a - b)
                    .collect();
                so_stats::sign_test(&diffs, m0, alt)
            }
            None => so_stats::sign_test(xs, m0, alt),
        })
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Compute the symmetric Pearson correlation matrix across columns of `x`.
#[pyfunction]
fn corr_matrix<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let mat = py
        .detach(|| so_stats::corr_matrix(xref))
        .map_err(so_err_to_py)?;
    Ok(mat_to_pyarray2(py, mat.as_ref())?.into_any().unbind())
}

/// Compute the symmetric Spearman rank correlation matrix across columns of `x` (ranking each column once).
#[pyfunction]
fn spearman_corr_matrix<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Py<PyAny>> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let mat = py
        .detach(|| so_stats::spearman_corr_matrix(xref))
        .map_err(so_err_to_py)?;
    Ok(mat_to_pyarray2(py, mat.as_ref())?.into_any().unbind())
}

/// Zero-allocation Spearman rank correlation from precomputed 1-based average-tie rank vectors (0-ULP parity with `spearman_r`).
#[pyfunction]
fn spearman_corr_from_ranks(
    py: Python<'_>,
    rx: &Bound<'_, PyAny>,
    ry: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let rxh = Array1F64::extract(rx)?;
    let ryh = Array1F64::extract(ry)?;
    let rxs = rxh.as_slice()?;
    let rys = ryh.as_slice()?;
    py.detach(|| so_stats::spearman_corr_from_ranks(rxs, rys))
        .map_err(so_err_to_py)
}

/// Zero-allocation pairwise-finite Pearson correlation dropping pairs where either entry is non-finite.
#[pyfunction]
fn pearson_corr_nan(py: Python<'_>, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::pearson_corr_nan(xs, ys))
        .map_err(so_err_to_py)
}

/// Pairwise-finite Spearman rank correlation dropping pairs where either entry is non-finite.
#[pyfunction]
fn spearman_corr_nan(py: Python<'_>, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::spearman_corr_nan(xs, ys))
        .map_err(so_err_to_py)
}

/// Compute the symmetric sample covariance matrix across columns of `x` with denominator `n - ddof`.
#[pyfunction]
#[pyo3(signature = (x, ddof = 1))]
fn cov_matrix<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, ddof: usize) -> PyResult<Py<PyAny>> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let mat = py
        .detach(|| so_stats::cov_matrix(xref, ddof))
        .map_err(so_err_to_py)?;
    Ok(mat_to_pyarray2(py, mat.as_ref())?.into_any().unbind())
}

/// Partial Pearson correlation between `x` and `y` controlling for covariates `controls`.
#[pyfunction]
#[pyo3(signature = (x, y, controls, alternative = "two-sided"))]
fn partial_correlation(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    controls: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let ch = extract_design_2d(controls)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let cref = ch.as_mat_ref()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::partial_correlation(xs, ys, cref, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Compute the right-continuous empirical cumulative distribution function (ECDF).
#[pyfunction]
fn ecdf(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyEcdfResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let (values, probs) = py.detach(|| so_stats::ecdf(xs)).map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("values", vec_f64_to_pyarray1(py, values))?;
    out.set_item("cdf", vec_f64_to_pyarray1(py, probs))?;
    Ok(PyEcdfResult::from_dict(out))
}

/// Assign 1-based ranks to `x` using tie-breaking rule `method`.
#[pyfunction]
#[pyo3(signature = (x, method = "average"))]
fn rank_data<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let tm = parse_tie_method(method)?;
    let ranks = py
        .detach(|| so_stats::rank_data(xs, tm))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, ranks))
}

/// Symmetric alpha-trimmed mean removing `proportiontocut` from each tail.
#[pyfunction]
fn trimmed_mean(py: Python<'_>, x: &Bound<'_, PyAny>, proportiontocut: f64) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::trimmed_mean(xs, proportiontocut))
        .map_err(so_err_to_py)
}

/// Winsorize `x` by clamping lower/upper tail proportions to their boundary order statistics.
#[pyfunction]
fn winsorize<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lower: f64,
    upper: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let out = py
        .detach(|| so_stats::winsorize(xs, lower, upper))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Non-negative weighted arithmetic mean.
#[pyfunction]
fn weighted_mean(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let wh = Array1F64::extract(weights)?;
    let xs = xh.as_slice()?;
    let ws = wh.as_slice()?;
    py.detach(|| so_stats::weighted_mean(xs, ws))
        .map_err(so_err_to_py)
}

/// Weighted variance (`ddof=0` population/frequency weights; `ddof=1` Kish reliability weights).
#[pyfunction]
#[pyo3(signature = (x, weights, ddof = 0))]
fn weighted_variance(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
    ddof: usize,
) -> PyResult<f64> {
    let reliability_weights = match ddof {
        0 => false,
        1 => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "weighted_variance supports ddof=0 (population) or ddof=1 (reliability weights), got {other}"
            )));
        }
    };
    let xh = Array1F64::extract(x)?;
    let wh = Array1F64::extract(weights)?;
    let xs = xh.as_slice()?;
    let ws = wh.as_slice()?;
    py.detach(|| so_stats::weighted_variance(xs, ws, reliability_weights))
        .map_err(so_err_to_py)
}

/// Multivariate Gaussian KDE evaluation using full Cholesky-factored covariance bandwidth.
#[pyfunction]
#[pyo3(signature = (data, eval_points, bw_method = None))]
fn kde_nd_eval(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    eval_points: &Bound<'_, PyAny>,
    bw_method: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyKdeResult> {
    let dh = extract_design_2d(data)?;
    let eh = extract_design_2d(eval_points)?;
    let dref = dh.as_mat_ref()?;
    let eref = eh.as_mat_ref()?;
    let rule = match bw_method {
        Some(obj) => parse_bandwidth_rule(obj)?,
        None => BandwidthRule::Scott,
    };
    let (density, bw_factor, dim) = py
        .detach(|| -> so_core::SoResult<(Vec<f64>, f64, usize)> {
            let kde = KdeNd::fit(dref, rule)?;
            let dens = kde.pdf_mat(eref)?;
            Ok((dens, kde.bandwidth_factor(), kde.dim()))
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("density", vec_f64_to_pyarray1(py, density))?;
    out.set_item("bandwidth_factor", bw_factor)?;
    out.set_item("dim", dim)?;
    Ok(PyKdeResult::from_dict(out))
}

/// Delete-1 Quenouille-Tukey jackknife bias, standard error, pseudo-values, and CI for the sample mean.
#[pyfunction]
#[pyo3(signature = (x, alpha = 0.05))]
fn jackknife_mean(py: Python<'_>, x: &Bound<'_, PyAny>, alpha: f64) -> PyResult<PyJackknifeResult> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(PyValueError::new_err(format!(
            "jackknife_mean requires alpha in (0, 1), got {alpha}"
        )));
    }
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let (res, ci) = py
        .detach(
            || -> so_core::SoResult<(so_stats::JackknifeResult, ConfInt)> {
                let jk = so_stats::jackknife(xs, |s| s.iter().sum::<f64>() / (s.len() as f64))?;
                let z = Normal::standard().isf(0.5 * alpha);
                let half = z * jk.std_error;
                let ci = ConfInt::new(jk.estimate - half, jk.estimate + half, 1.0 - alpha)?;
                Ok((jk, ci))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("bias", res.bias)?;
    out.set_item("bias_corrected_estimate", res.bias_corrected_estimate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("leave_one_out", vec_f64_to_pyarray1(py, res.leave_one_out))?;
    out.set_item("pseudo_values", vec_f64_to_pyarray1(py, res.pseudo_values))?;
    out.set_item("conf_int", conf_int_to_dict(py, ci)?)?;
    Ok(PyJackknifeResult::from_dict(out))
}

/// Asymptotic power for a two-proportion Z-test (equal arm sizes `n1`, `n2 == n1`).
#[pyfunction]
#[pyo3(signature = (p1, p2, n1, n2 = None, alpha = 0.05, alternative = "two-sided"))]
fn power_two_proportions(
    py: Python<'_>,
    p1: f64,
    p2: f64,
    n1: usize,
    n2: Option<usize>,
    alpha: f64,
    alternative: &str,
) -> PyResult<f64> {
    if let Some(v2) = n2
        && v2 != n1
    {
        return Err(PyValueError::new_err(format!(
            "power_two_proportions currently supports equal group sizes (n2 == n1), got n1={n1}, n2={v2}"
        )));
    }
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::power_two_proportions(n1, p1, p2, alpha, alt))
        .map_err(so_err_to_py)
}

/// Required per-group sample size for a balanced two-proportion Z-test.
#[pyfunction]
#[pyo3(signature = (p1, p2, power = 0.8, alpha = 0.05, ratio = 1.0, alternative = "two-sided"))]
fn sample_size_two_proportions(
    py: Python<'_>,
    p1: f64,
    p2: f64,
    power: f64,
    alpha: f64,
    ratio: f64,
    alternative: &str,
) -> PyResult<usize> {
    if !ratio.is_finite() || (ratio - 1.0).abs() > 1e-12 {
        return Err(PyValueError::new_err(format!(
            "sample_size_two_proportions currently supports balanced arms (ratio=1.0), got {ratio}"
        )));
    }
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::sample_size_two_proportions(p1, p2, alpha, power, alt))
        .map_err(so_err_to_py)
}

/// Schoenfeld (1983) required event count and total sample size for a two-arm log-rank test.
#[pyfunction]
#[pyo3(signature = (hazard_ratio, power = 0.8, alpha = 0.05, prob_event = 1.0, ratio = 1.0))]
fn sample_size_log_rank(
    py: Python<'_>,
    hazard_ratio: f64,
    power: f64,
    alpha: f64,
    prob_event: f64,
    ratio: f64,
) -> PyResult<PyLogRankSampleSizeResult> {
    let res = py
        .detach(|| so_stats::sample_size_log_rank(hazard_ratio, alpha, power, ratio, prob_event))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("required_events", res.required_events)?;
    out.set_item("total_sample_size", res.total_sample_size)?;
    out.set_item("n_treatment", res.n_treatment)?;
    out.set_item("n_control", res.n_control)?;
    Ok(PyLogRankSampleSizeResult::from_dict(out))
}

/// Delta-method A/B test for cluster/user-level ratio metrics (e.g., CTR, revenue per session).
#[pyfunction]
#[pyo3(signature = (num_c, den_c, num_t, den_t, alpha = 0.05))]
fn ratio_metric_ab_test(
    py: Python<'_>,
    num_c: &Bound<'_, PyAny>,
    den_c: &Bound<'_, PyAny>,
    num_t: &Bound<'_, PyAny>,
    den_t: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyRatioMetricResult> {
    let nch = Array1F64::extract(num_c)?;
    let dch = Array1F64::extract(den_c)?;
    let nth = Array1F64::extract(num_t)?;
    let dth = Array1F64::extract(den_t)?;
    let ncs = nch.as_slice()?;
    let dcs = dch.as_slice()?;
    let nts = nth.as_slice()?;
    let dts = dth.as_slice()?;
    let res = py
        .detach(|| so_stats::ratio_metric_ab_test(ncs, dcs, nts, dts, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("ratio_ctrl", res.ratio_ctrl)?;
    out.set_item("ratio_trt", res.ratio_trt)?;
    out.set_item("diff", res.diff)?;
    out.set_item("rel_lift", res.rel_lift)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("test", hypothesis_test_to_dict(py, res.test)?)?;
    Ok(PyRatioMetricResult::from_dict(out))
}

/// Sequential Johari et al. (2017/2022) Gaussian mSPRT across a stream of difference observations.
#[pyfunction]
#[pyo3(signature = (diffs, sigma_sq, tau_sq, alpha = 0.05))]
fn msprt_stream<'py>(
    py: Python<'py>,
    diffs: &Bound<'py, PyAny>,
    sigma_sq: f64,
    tau_sq: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyList>> {
    let dh = Array1F64::extract(diffs)?;
    let ds = dh.as_slice()?;
    let steps = py
        .detach(|| so_stats::msprt_stream(ds, sigma_sq, tau_sq, alpha))
        .map_err(so_err_to_py)?;
    let list = PyList::empty(py);
    for step in steps {
        list.append(msprt_to_dict(py, step)?)?;
    }
    Ok(list)
}

/// Barber et al. (2021) Jackknife+ distribution-free conformal prediction intervals.
#[pyfunction]
#[pyo3(signature = (resid_loo, pred_loo, alpha = 0.1))]
fn jackknife_plus_intervals(
    py: Python<'_>,
    resid_loo: &Bound<'_, PyAny>,
    pred_loo: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyConformalIntervalsResult> {
    let rh = Array1F64::extract(resid_loo)?;
    let ph = Array2F64::extract(pred_loo)?;
    let rs = rh.as_slice()?;
    let pref = ph.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::jackknife_plus_intervals(rs, pref, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyConformalIntervalsResult::from_dict(conformal_to_dict(
        py, res,
    )?))
}

/// Romano-Sesia-Candes (2020) Adaptive Prediction Sets (APS) conformal multi-class sets.
#[pyfunction]
#[pyo3(signature = (cal_probs, cal_labels, test_probs, alpha = 0.1, randomized = true, seed = 42))]
fn adaptive_prediction_sets(
    py: Python<'_>,
    cal_probs: &Bound<'_, PyAny>,
    cal_labels: &Bound<'_, PyAny>,
    test_probs: &Bound<'_, PyAny>,
    alpha: f64,
    randomized: bool,
    seed: u64,
) -> PyResult<PyApsResult> {
    let cph = Array2F64::extract(cal_probs)?;
    let cl = extract_usize_vec(cal_labels)?;
    let tph = Array2F64::extract(test_probs)?;
    let cpref = cph.as_mat_ref()?;
    let tpref = tph.as_mat_ref()?;
    let res = py
        .detach(|| {
            let mut rng = SoRng::seed(seed);
            let rng_opt = if randomized { Some(&mut rng) } else { None };
            so_stats::adaptive_prediction_sets(cpref, &cl, tpref, alpha, randomized, rng_opt)
        })
        .map_err(so_err_to_py)?;
    let mean_set_size = res.mean_set_size();
    let out = PyDict::new(py);
    out.set_item("sets", res.sets)?;
    out.set_item("quantile", res.quantile)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("randomized", res.randomized)?;
    out.set_item("mean_set_size", mean_set_size)?;
    Ok(PyApsResult::from_dict(out))
}

/// Ansari-Bradley two-sample rank test for equal scale parameters.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn ansari_bradley_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::ansari_bradley_test(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Mood's two-sample rank test for equal scale parameters.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn mood_scale_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::mood_scale_test(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Epps-Singleton two-sample empirical characteristic function test.
#[pyfunction]
#[pyo3(signature = (x, y, t = None))]
fn epps_singleton_2samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    t: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let th = match t {
        Some(to) => Some(Array1F64::extract(to)?),
        None => None,
    };
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let ts = match &th {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let res = py
        .detach(|| so_stats::epps_singleton_2samp(xs, ys, ts))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Baumgartner-Weiss-Schindler (1998) two-sample permutation test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided", n_resamples = None, seed = 42))]
fn bws_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
    n_resamples: Option<usize>,
    seed: u64,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::bws_test(xs, ys, alt, n_resamples, seed))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Scholz-Stephens (1987) k-sample Anderson-Darling test.
#[pyfunction]
#[pyo3(signature = (groups, midrank = true))]
fn anderson_ksamp(
    py: Python<'_>,
    groups: &Bound<'_, PyAny>,
    midrank: bool,
) -> PyResult<PyAndersonKsampResult> {
    let holders = extract_groups(groups)?;
    let mut slices = Vec::with_capacity(holders.len());
    for h in &holders {
        slices.push(h.as_slice()?);
    }
    let res = py
        .detach(|| so_stats::anderson_ksamp(&slices, midrank))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("raw_statistic", res.raw_statistic)?;
    out.set_item(
        "critical_values",
        vec_f64_to_pyarray1(py, res.critical_values.to_vec()),
    )?;
    out.set_item(
        "significance_levels",
        vec_f64_to_pyarray1(py, res.significance_levels.to_vec()),
    )?;
    out.set_item("p_value", res.p_value)?;
    Ok(PyAndersonKsampResult::from_dict(out))
}

/// Composite Anderson-Darling goodness-of-fit test (`normal`, `expon`, `logistic`, `gumbel_r`, `gumbel_l`).
#[pyfunction]
#[pyo3(signature = (x, dist = "normal"))]
fn anderson_darling_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    dist: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ad_dist = parse_ad_distribution(dist)?;
    let res = py
        .detach(|| so_stats::anderson_darling_test(xs, ad_dist))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Lilliefors composite Kolmogorov-Smirnov test for normality or exponentiality.
#[pyfunction]
#[pyo3(signature = (x, dist = "normal"))]
fn lilliefors_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    dist: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ld = parse_lilliefors_dist(dist)?;
    let res = py
        .detach(|| so_stats::lilliefors_test(xs, ld))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Dunnett's exact many-to-one multiple comparisons test against a shared control group.
#[pyfunction]
#[pyo3(signature = (samples, control, alternative = "two-sided"))]
fn dunnett_test(
    py: Python<'_>,
    samples: &Bound<'_, PyAny>,
    control: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyDunnettTestResult> {
    let holders = extract_groups(samples)?;
    let ch = Array1F64::extract(control)?;
    let mut slices = Vec::with_capacity(holders.len());
    for h in &holders {
        slices.push(h.as_slice()?);
    }
    let cs = ch.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::dunnett_test(&slices, cs, alt))
        .map_err(so_err_to_py)?;
    let alt_str = match res.alternative {
        Alternative::TwoSided => "two-sided",
        Alternative::Less => "less",
        Alternative::Greater => "greater",
    };
    let out = PyDict::new(py);
    out.set_item("statistics", vec_f64_to_pyarray1(py, res.statistics))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, res.p_values))?;
    out.set_item("df", res.df)?;
    out.set_item("mean_diffs", vec_f64_to_pyarray1(py, res.mean_diffs))?;
    out.set_item("pooled_std", res.pooled_std)?;
    out.set_item("alternative", alt_str)?;
    Ok(PyDunnettTestResult::from_dict(out))
}

/// Asymmetric Somers' D ordinal association statistic D(Y | X).
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn somers_d(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::somers_d(xs, ys, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Chatterjee (2021) rank correlation coefficient xi_n(X, Y) with asymptotic one-sided p-value.
#[pyfunction]
fn chatterjee_xi(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::chatterjee_xi(xs, ys))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Box-Cox profile log-likelihood evaluated at power exponent `lmbda`.
#[pyfunction]
fn boxcox_llf(py: Python<'_>, x: &Bound<'_, PyAny>, lmbda: f64) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::boxcox_llf(xs, lmbda))
        .map_err(so_err_to_py)
}

/// Box-Cox power transformation with optional MLE exponent estimation and profile-likelihood CI.
#[pyfunction]
#[pyo3(signature = (x, lmbda = None, alpha = None))]
fn boxcox_transform(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    lmbda: Option<f64>,
    alpha: Option<f64>,
) -> PyResult<PyPowerTransformResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::boxcox_transform(xs, lmbda, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyPowerTransformResult::from_dict(boxcox_to_dict(py, res)?))
}

/// Yeo-Johnson profile log-likelihood evaluated at power exponent `lmbda`.
#[pyfunction]
fn yeojohnson_llf(py: Python<'_>, x: &Bound<'_, PyAny>, lmbda: f64) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::yeojohnson_llf(xs, lmbda))
        .map_err(so_err_to_py)
}

/// Yeo-Johnson power transformation (handles negative, zero, and positive observations).
#[pyfunction]
#[pyo3(signature = (x, lmbda = None))]
fn yeojohnson_transform(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    lmbda: Option<f64>,
) -> PyResult<PyPowerTransformResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::yeojohnson_transform(xs, lmbda))
        .map_err(so_err_to_py)?;
    Ok(PyPowerTransformResult::from_dict(boxcox_to_dict(py, res)?))
}

/// Sample odds ratio and Woolf confidence interval for a 2x2 contingency table.
#[pyfunction]
#[pyo3(signature = (table, alpha = 0.05))]
fn odds_ratio_2x2(
    py: Python<'_>,
    table: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyOddsRatioResult> {
    let mat = extract_2x2_u64(table)?;
    let res = py
        .detach(|| so_stats::odds_ratio_2x2(mat, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("odds_ratio", res.odds_ratio)?;
    out.set_item("log_odds_ratio", res.log_odds_ratio)?;
    out.set_item("log_se", res.log_se)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    Ok(PyOddsRatioResult::from_dict(out))
}

/// Sample relative risk and Katz confidence interval for two independent binomial proportions.
#[pyfunction]
#[pyo3(signature = (exposed_cases, exposed_total, control_cases, control_total, alpha = 0.05))]
fn relative_risk_2x2(
    py: Python<'_>,
    exposed_cases: u64,
    exposed_total: u64,
    control_cases: u64,
    control_total: u64,
    alpha: f64,
) -> PyResult<PyRelativeRiskResult> {
    let res = py
        .detach(|| {
            so_stats::relative_risk_2x2(
                exposed_cases,
                exposed_total,
                control_cases,
                control_total,
                alpha,
            )
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("relative_risk", res.relative_risk)?;
    out.set_item("exposed_risk", res.exposed_risk)?;
    out.set_item("control_risk", res.control_risk)?;
    out.set_item("log_se", res.log_se)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    Ok(PyRelativeRiskResult::from_dict(out))
}

/// Binomial proportion confidence interval (`normal`, `wilson`, `agresti_coull`, `beta`, `jeffreys`).
#[pyfunction]
#[pyo3(signature = (count, nobs, alpha = 0.05, method = "wilson"))]
fn proportion_confint(
    py: Python<'_>,
    count: u64,
    nobs: u64,
    alpha: f64,
    method: &str,
) -> PyResult<PyConfIntResult> {
    let pm = parse_prop_ci_method(method)?;
    let ci = py
        .detach(|| so_stats::proportion_confint(count, nobs, alpha, pm))
        .map_err(so_err_to_py)?;
    Ok(PyConfIntResult::from_dict(conf_int_to_dict(py, ci)?))
}

/// One-sample or two-sample Z-test for binomial proportions (accepts scalar or 1D count/nobs).
#[pyfunction]
#[pyo3(signature = (count, nobs, value = None, alternative = "two-sided"))]
fn proportions_ztest(
    py: Python<'_>,
    count: &Bound<'_, PyAny>,
    nobs: &Bound<'_, PyAny>,
    value: Option<f64>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let counts = extract_u64_scalar_or_vec(count, "count")?;
    let totals = extract_u64_scalar_or_vec(nobs, "nobs")?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::proportions_ztest(&counts, &totals, value, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Two One-Sided Tests (TOST) for independent two-sample equivalence within `[low, high]`.
#[pyfunction]
#[pyo3(signature = (x, y, low, high, equal_var = true))]
fn tost_ind(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    low: f64,
    high: f64,
    equal_var: bool,
) -> PyResult<PyTostResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::tost_ind(xs, ys, low, high, equal_var))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("p_value", res.p_value)?;
    out.set_item("lower_test", hypothesis_test_to_dict(py, res.lower_test)?)?;
    out.set_item("upper_test", hypothesis_test_to_dict(py, res.upper_test)?)?;
    out.set_item("mean_diff", res.mean_diff)?;
    out.set_item("low", res.low)?;
    out.set_item("high", res.high)?;
    Ok(PyTostResult::from_dict(out))
}

/// Discrete Shannon entropy H(P) or Kullback-Leibler divergence D_KL(P || Q).
#[pyfunction]
#[pyo3(signature = (pk, qk = None, base = None))]
fn shannon_entropy(
    py: Python<'_>,
    pk: &Bound<'_, PyAny>,
    qk: Option<&Bound<'_, PyAny>>,
    base: Option<f64>,
) -> PyResult<f64> {
    let ph = Array1F64::extract(pk)?;
    let qh = match qk {
        Some(qo) => Some(Array1F64::extract(qo)?),
        None => None,
    };
    let ps = ph.as_slice()?;
    let qs = match &qh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    py.detach(|| so_stats::shannon_entropy(ps, qs, base))
        .map_err(so_err_to_py)
}

/// Nonparametric differential entropy (`vasicek`, `van_es`, `ebrahimi`, `correa`).
#[pyfunction]
#[pyo3(signature = (x, method = "van_es", window_length = None, base = None))]
fn differential_entropy(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    method: &str,
    window_length: Option<usize>,
    base: Option<f64>,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let dm = parse_diff_entropy_method(method)?;
    py.detach(|| so_stats::differential_entropy(xs, dm, window_length, base))
        .map_err(so_err_to_py)
}

/// Cohen's kappa inter-rater agreement for a square k x k contingency table.
#[pyfunction]
#[pyo3(signature = (table, weights = "unweighted"))]
fn cohens_kappa(
    py: Python<'_>,
    table: &Bound<'_, PyAny>,
    weights: &str,
) -> PyResult<PyKappaResult> {
    let mh = Array2F64::extract(table)?;
    let mref = mh.as_mat_ref()?;
    let kw = parse_kappa_weights(weights)?;
    let res = py
        .detach(|| so_stats::cohens_kappa(mref, kw))
        .map_err(so_err_to_py)?;
    Ok(PyKappaResult::from_dict(kappa_to_dict(py, res)?))
}

/// Fleiss' kappa multi-rater agreement for an N x k matrix of subject-by-category counts.
#[pyfunction]
fn fleiss_kappa(py: Python<'_>, table: &Bound<'_, PyAny>) -> PyResult<PyKappaResult> {
    let mh = Array2F64::extract(table)?;
    let mref = mh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::fleiss_kappa(mref))
        .map_err(so_err_to_py)?;
    Ok(PyKappaResult::from_dict(kappa_to_dict(py, res)?))
}

/// Fixed-effect or random-effects inverse-variance meta-analysis (`fixed`, `dl`, `pm`, `reml`).
#[pyfunction]
#[pyo3(signature = (effects, variances, method = "dl", alpha = 0.05))]
fn meta_analysis(
    py: Python<'_>,
    effects: &Bound<'_, PyAny>,
    variances: &Bound<'_, PyAny>,
    method: &str,
    alpha: f64,
) -> PyResult<PyMetaAnalysisResult> {
    let eh = Array1F64::extract(effects)?;
    let vh = Array1F64::extract(variances)?;
    let es = eh.as_slice()?;
    let vs = vh.as_slice()?;
    let mm = parse_meta_method(method)?;
    let res = py
        .detach(|| so_stats::meta_analysis(es, vs, mm, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("effect", res.effect)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    out.set_item("tau2", res.tau2)?;
    out.set_item("q_stat", res.q_stat)?;
    out.set_item("q_df", res.q_df)?;
    out.set_item("q_p_value", res.q_p_value)?;
    out.set_item("i2", res.i2)?;
    out.set_item("h2", res.h2)?;
    out.set_item("weights", vec_f64_to_pyarray1(py, res.weights))?;
    out.set_item("method", meta_method_name(res.method))?;
    Ok(PyMetaAnalysisResult::from_dict(out))
}

// ============================================================================
// 9. Scalar Descriptive, Standardization, 1D Regression & Wald Power Primitives
// ============================================================================

/// Compensated arithmetic mean.
#[pyfunction]
fn mean(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::mean(xs)).map_err(so_err_to_py)
}

/// Compensated variance with denominator `n - ddof` (defaults to `ddof = 1`).
#[pyfunction]
#[pyo3(signature = (x, ddof = 1))]
fn variance(py: Python<'_>, x: &Bound<'_, PyAny>, ddof: usize) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::variance(xs, ddof))
        .map_err(so_err_to_py)
}

/// Compensated standard deviation with denominator `n - ddof` (defaults to `ddof = 1`).
#[pyfunction]
#[pyo3(signature = (x, ddof = 1))]
fn std_dev(py: Python<'_>, x: &Bound<'_, PyAny>, ddof: usize) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::std_dev(xs, ddof))
        .map_err(so_err_to_py)
}

/// Sample median (Hyndman-Fan `R7`).
#[pyfunction]
fn median(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::median(xs)).map_err(so_err_to_py)
}

/// Interquartile range `Q(0.75) - Q(0.25)` using Hyndman-Fan method (`r1`..`r9`).
#[pyfunction]
#[pyo3(signature = (x, method = "r7"))]
fn iqr(py: Python<'_>, x: &Bound<'_, PyAny>, method: &str) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let qm = parse_quantile_method(method)?;
    py.detach(|| so_stats::iqr(xs, qm)).map_err(so_err_to_py)
}

/// Median absolute deviation (`scale_to_normal=True` multiplies by `1 / Phi^{-1}(3/4)`).
#[pyfunction]
#[pyo3(signature = (x, scale_to_normal = true))]
fn mad(py: Python<'_>, x: &Bound<'_, PyAny>, scale_to_normal: bool) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::mad(xs, scale_to_normal))
        .map_err(so_err_to_py)
}

/// Mean absolute deviation from the arithmetic mean.
#[pyfunction]
fn mean_abs_dev(py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    py.detach(|| so_stats::mean_abs_dev(xs))
        .map_err(so_err_to_py)
}

/// Evaluate a Hyndman-Fan (`r1`..`r9`) quantile on a pre-sorted ascending 1D array in O(1) time.
#[pyfunction]
#[pyo3(signature = (sorted_x, q, method = "r7"))]
fn quantile_sorted(
    py: Python<'_>,
    sorted_x: &Bound<'_, PyAny>,
    q: f64,
    method: &str,
) -> PyResult<f64> {
    let xh = Array1F64::extract(sorted_x)?;
    let xs = xh.as_slice()?;
    let qm = parse_quantile_method(method)?;
    py.detach(|| so_stats::quantile_sorted(xs, q, qm))
        .map_err(so_err_to_py)
}

/// Compute lower and upper quantile clamping bounds `(lo, hi)` for winsorization.
#[pyfunction]
#[pyo3(signature = (x, lower_q, upper_q, method = "r7"))]
fn winsorize_bounds(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    lower_q: f64,
    upper_q: f64,
    method: &str,
) -> PyResult<(f64, f64)> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let qm = parse_quantile_method(method)?;
    py.detach(|| so_stats::winsorize_bounds(xs, lower_q, upper_q, qm))
        .map_err(so_err_to_py)
}

/// Standardize `x` to z-scores `(x_i - mean) / std_dev(ddof)` (defaults to `ddof = 0`).
#[pyfunction]
#[pyo3(signature = (x, ddof = 0))]
fn zscore<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    ddof: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let out = py
        .detach(|| so_stats::zscore(xs, ddof))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Standardize `x` using non-negative `weights` (optional Kish `reliability_weights` denominator).
#[pyfunction]
#[pyo3(signature = (x, weights, reliability_weights = false))]
fn weighted_zscore<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    reliability_weights: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let wh = Array1F64::extract(weights)?;
    let xs = xh.as_slice()?;
    let ws = wh.as_slice()?;
    let out = py
        .detach(|| so_stats::weighted_zscore(xs, ws, reliability_weights))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Van der Waerden rank-based inverse-normal (Rank-Gauss) transformation.
#[pyfunction]
#[pyo3(signature = (x, method = "average"))]
fn rank_gauss<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let tm = parse_tie_method(method)?;
    let out = py
        .detach(|| so_stats::rank_gauss(xs, tm))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, out))
}

/// Sample covariance between `x` and `y` with denominator `n - ddof` (defaults to `ddof = 1`).
#[pyfunction]
#[pyo3(signature = (x, y, ddof = 1))]
fn covariance(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    ddof: usize,
) -> PyResult<f64> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    py.detach(|| so_stats::covariance(xs, ys, ddof))
        .map_err(so_err_to_py)
}

/// Closed-form scale- and shift-invariant 1D simple ordinary least squares (`y = intercept + slope * x`).
#[pyfunction]
fn ols_1d(py: Python<'_>, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<PyOls1dResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::ols_1d(xs, ys))
        .map_err(so_err_to_py)?;
    Ok(PyOls1dResult::from_dict(ols_1d_to_dict(py, res)?))
}

/// Closed-form scale- and shift-invariant weighted 1D simple linear regression.
#[pyfunction]
fn wls_1d(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    weights: &Bound<'_, PyAny>,
) -> PyResult<PyOls1dResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = Array1F64::extract(weights)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let ws = wh.as_slice()?;
    let res = py
        .detach(|| so_stats::wls_1d(xs, ys, ws))
        .map_err(so_err_to_py)?;
    Ok(PyOls1dResult::from_dict(ols_1d_to_dict(py, res)?))
}

/// Two-sided Wald z-test statistical power for `effect` with standard error `se` at level `alpha`.
#[pyfunction]
#[pyo3(signature = (effect, se, alpha = 0.05))]
fn statistical_power(py: Python<'_>, effect: f64, se: f64, alpha: f64) -> PyResult<f64> {
    py.detach(|| so_stats::statistical_power(effect, se, alpha))
        .map_err(so_err_to_py)
}

/// Out-of-sample predictive $R^2$ against the sample-mean (`zero_benchmark=False`) or
/// zero (`zero_benchmark=True`) benchmark. Strictly rejects non-finite inputs.
#[pyfunction]
#[pyo3(signature = (y_true, y_pred, zero_benchmark = false))]
fn r2_oos(
    py: Python<'_>,
    y_true: &Bound<'_, PyAny>,
    y_pred: &Bound<'_, PyAny>,
    zero_benchmark: bool,
) -> PyResult<f64> {
    let yt = Array1F64::extract(y_true)?;
    let yp = Array1F64::extract(y_pred)?;
    let yt_s = yt.as_slice()?;
    let yp_s = yp.as_slice()?;
    py.detach(|| so_stats::r2_oos(yt_s, yp_s, zero_benchmark))
        .map_err(so_err_to_py)
}

// ============================================================================
// 9. Wave B3 Full Conformal Delta
// ============================================================================

fn parse_ensemble_aggregation(name: &str) -> PyResult<EnsembleAggregation> {
    match name.to_ascii_lowercase().as_str() {
        "mean" | "average" | "avg" => Ok(EnsembleAggregation::Mean),
        "median" => Ok(EnsembleAggregation::Median),
        other => Err(PyValueError::new_err(format!(
            "invalid ensemble aggregation `{other}` (expected 'mean' or 'median')"
        ))),
    }
}

fn parse_aci_method(
    method: &str,
    gamma: f64,
    gammas: Option<&Bound<'_, PyAny>>,
) -> PyResult<AciMethod> {
    match method.to_ascii_lowercase().as_str() {
        "aci" => Ok(AciMethod::Aci { gamma }),
        "ag_aci" | "ag-aci" | "agaci" => match gammas {
            Some(g) => Ok(AciMethod::AgAci {
                gammas: extract_f64_vec_no_bool(g, "gammas")?,
            }),
            None => Ok(AciMethod::ag_aci_default()),
        },
        other => Err(PyValueError::new_err(format!(
            "invalid ACI method `{other}` (expected 'aci' or 'ag_aci')"
        ))),
    }
}

fn parse_rcps_bound(name: &str) -> PyResult<RcpsBound> {
    match name.to_ascii_lowercase().as_str() {
        "hoeffding_bentkus" | "hoeffding-bentkus" | "hb" => Ok(RcpsBound::HoeffdingBentkus),
        "waudby_smith_ramdas" | "waudby-smith-ramdas" | "wsr" => Ok(RcpsBound::WaudbySmithRamdas),
        other => Err(PyValueError::new_err(format!(
            "invalid RCPS bound `{other}` (expected 'hoeffding_bentkus' or 'waudby_smith_ramdas')"
        ))),
    }
}

fn rcps_bound_str(bound: RcpsBound) -> &'static str {
    match bound {
        RcpsBound::HoeffdingBentkus => "hoeffding_bentkus",
        RcpsBound::WaudbySmithRamdas => "waudby_smith_ramdas",
    }
}

fn aps_result_to_dict<'py>(py: Python<'py>, res: ApsResult) -> PyResult<Bound<'py, PyDict>> {
    let mean_set_size = res.mean_set_size();
    let out = PyDict::new(py);
    out.set_item("sets", res.sets)?;
    out.set_item("quantile", res.quantile)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("randomized", res.randomized)?;
    out.set_item("mean_set_size", mean_set_size)?;
    Ok(out)
}

fn group_quantiles_to_pydict<'py>(
    py: Python<'py>,
    map: &std::collections::BTreeMap<usize, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (&g, &q) in map {
        out.set_item(g, q)?;
    }
    Ok(out)
}

// ----------------------------------------------------------------------------
// Frozen PyReadonlyMapping handles for Wave B3 Conformal
// ----------------------------------------------------------------------------

const MONDRIAN_INTERVALS_KEYS: &[&str] = &[
    "lower",
    "upper",
    "quantile",
    "alpha",
    "mean_width",
    "group_quantiles",
];

/// Frozen group-conditional Mondrian split conformal regression intervals.
#[pyclass(
    frozen,
    mapping,
    name = "MondrianIntervals",
    module = "statoxide.stats"
)]
pub(crate) struct PyMondrianIntervals {
    inner: MondrianIntervals,
}

impl PyReadonlyMapping for PyMondrianIntervals {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MONDRIAN_INTERVALS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "lower",
            vec_f64_to_pyarray1(py, self.inner.intervals.lower.clone()),
        )?;
        d.set_item(
            "upper",
            vec_f64_to_pyarray1(py, self.inner.intervals.upper.clone()),
        )?;
        d.set_item("quantile", self.inner.intervals.quantile)?;
        d.set_item("alpha", self.inner.intervals.alpha)?;
        d.set_item("mean_width", self.inner.intervals.mean_width())?;
        d.set_item(
            "group_quantiles",
            group_quantiles_to_pydict(py, &self.inner.group_quantiles)?,
        )?;
        Ok(d)
    }
}

#[pymethods]
impl PyMondrianIntervals {
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.intervals.lower.clone())
    }

    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.intervals.upper.clone())
    }

    #[getter]
    fn quantile(&self) -> Option<f64> {
        self.inner.intervals.quantile
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.intervals.alpha
    }

    #[getter]
    fn mean_width(&self) -> f64 {
        self.inner.intervals.mean_width()
    }

    #[getter]
    fn group_quantiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        group_quantiles_to_pydict(py, &self.inner.group_quantiles)
    }

    /// Compute empirical marginal coverage on ground-truth labels `y_true`.
    fn coverage(&self, py: Python<'_>, y_true: &Bound<'_, PyAny>) -> PyResult<f64> {
        let yh = Array1F64::extract(y_true)?;
        let ys = yh.as_slice()?;
        let inner = &self.inner;
        py.detach(|| inner.intervals.coverage(ys))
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
            "MondrianIntervals(n_test={}, n_groups={}, alpha={})",
            self.inner.intervals.len(),
            self.inner.group_quantiles.len(),
            self.inner.intervals.alpha
        )
    }
}

const MONDRIAN_APS_KEYS: &[&str] = &[
    "sets",
    "quantile",
    "alpha",
    "randomized",
    "mean_set_size",
    "group_quantiles",
];

/// Frozen group-conditional Mondrian Adaptive Prediction Sets result.
#[pyclass(
    frozen,
    mapping,
    name = "MondrianApsResult",
    module = "statoxide.stats"
)]
pub(crate) struct PyMondrianApsResult {
    inner: MondrianApsResult,
}

impl PyReadonlyMapping for PyMondrianApsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MONDRIAN_APS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("sets", self.inner.aps.sets.clone())?;
        d.set_item("quantile", self.inner.aps.quantile)?;
        d.set_item("alpha", self.inner.aps.alpha)?;
        d.set_item("randomized", self.inner.aps.randomized)?;
        d.set_item("mean_set_size", self.inner.aps.mean_set_size())?;
        d.set_item(
            "group_quantiles",
            group_quantiles_to_pydict(py, &self.inner.group_quantiles)?,
        )?;
        Ok(d)
    }
}

#[pymethods]
impl PyMondrianApsResult {
    #[getter]
    fn sets(&self) -> Vec<Vec<usize>> {
        self.inner.aps.sets.clone()
    }

    #[getter]
    fn quantile(&self) -> f64 {
        self.inner.aps.quantile
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.aps.alpha
    }

    #[getter]
    fn randomized(&self) -> bool {
        self.inner.aps.randomized
    }

    #[getter]
    fn mean_set_size(&self) -> f64 {
        self.inner.aps.mean_set_size()
    }

    #[getter]
    fn group_quantiles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        group_quantiles_to_pydict(py, &self.inner.group_quantiles)
    }

    /// Compute empirical marginal coverage on ground-truth integer class labels `y_true`.
    fn coverage(&self, py: Python<'_>, y_true: &Bound<'_, PyAny>) -> PyResult<f64> {
        let labels = extract_usize_vec(y_true)?;
        let inner = &self.inner;
        py.detach(|| inner.aps.coverage(&labels))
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
            "MondrianApsResult(n_test={}, n_groups={}, mean_set_size={:.3})",
            self.inner.aps.sets.len(),
            self.inner.group_quantiles.len(),
            self.inner.aps.mean_set_size()
        )
    }
}

const ACI_RESULT_KEYS: &[&str] = &[
    "lower",
    "upper",
    "quantile",
    "alpha",
    "mean_width",
    "alpha_trajectory",
    "errors",
    "empirical_miscoverage",
];

/// Frozen online Adaptive Conformal Inference (`ACI` / `AgACI`) result.
#[pyclass(frozen, mapping, name = "AciResult", module = "statoxide.stats")]
pub(crate) struct PyAciResult {
    inner: AciResult,
}

impl PyReadonlyMapping for PyAciResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ACI_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "lower",
            vec_f64_to_pyarray1(py, self.inner.intervals.lower.clone()),
        )?;
        d.set_item(
            "upper",
            vec_f64_to_pyarray1(py, self.inner.intervals.upper.clone()),
        )?;
        d.set_item("quantile", self.inner.intervals.quantile)?;
        d.set_item("alpha", self.inner.intervals.alpha)?;
        d.set_item("mean_width", self.inner.intervals.mean_width())?;
        d.set_item(
            "alpha_trajectory",
            vec_f64_to_pyarray1(py, self.inner.alpha_trajectory.clone()),
        )?;
        d.set_item(
            "errors",
            vec_i64_to_pyarray1(
                py,
                self.inner.errors.iter().map(|&b| i64::from(b)).collect(),
            ),
        )?;
        d.set_item("empirical_miscoverage", self.inner.empirical_miscoverage)?;
        Ok(d)
    }
}

#[pymethods]
impl PyAciResult {
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.intervals.lower.clone())
    }

    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.intervals.upper.clone())
    }

    #[getter]
    fn quantile(&self) -> Option<f64> {
        self.inner.intervals.quantile
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.intervals.alpha
    }

    #[getter]
    fn mean_width(&self) -> f64 {
        self.inner.intervals.mean_width()
    }

    #[getter]
    fn alpha_trajectory<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.alpha_trajectory.clone())
    }

    #[getter]
    fn errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        vec_i64_to_pyarray1(
            py,
            self.inner.errors.iter().map(|&b| i64::from(b)).collect(),
        )
    }

    #[getter]
    fn empirical_miscoverage(&self) -> f64 {
        self.inner.empirical_miscoverage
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
            "AciResult(n_test={}, alpha={}, empirical_miscoverage={:.4})",
            self.inner.intervals.len(),
            self.inner.intervals.alpha,
            self.inner.empirical_miscoverage
        )
    }
}

const CPS_RESULT_KEYS: &[&str] = &["sorted_residuals", "test_preds", "test_scales", "n_test"];

/// Frozen Split Conformal Predictive System (Vovk et al. 2019).
#[pyclass(frozen, mapping, name = "CpsResult", module = "statoxide.stats")]
pub(crate) struct PyCpsResult {
    inner: CpsResult,
}

impl PyReadonlyMapping for PyCpsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CPS_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item(
            "sorted_residuals",
            vec_f64_to_pyarray1(py, self.inner.sorted_residuals.clone()),
        )?;
        d.set_item(
            "test_preds",
            vec_f64_to_pyarray1(py, self.inner.test_preds.clone()),
        )?;
        d.set_item(
            "test_scales",
            vec_f64_to_pyarray1(py, self.inner.test_scales.clone()),
        )?;
        d.set_item("n_test", self.inner.len())?;
        Ok(d)
    }
}

#[pymethods]
impl PyCpsResult {
    #[getter]
    fn sorted_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.sorted_residuals.clone())
    }

    #[getter]
    fn test_preds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.test_preds.clone())
    }

    #[getter]
    fn test_scales<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.test_scales.clone())
    }

    #[getter]
    fn n_test(&self) -> usize {
        self.inner.len()
    }

    /// Lower and upper predictive CDF bounds `(Pi_j^-(y), Pi_j^+(y))`.
    fn cdf_bounds(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] test_idx: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] y: f64,
    ) -> PyResult<(f64, f64)> {
        self.inner.cdf_bounds(test_idx, y).map_err(so_err_to_py)
    }

    /// Predictive CDF `Pi_j(y; tau)` for `tau` in `[0, 1]`.
    #[pyo3(signature = (test_idx, y, tau = 0.5))]
    fn cdf(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] test_idx: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] y: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] tau: f64,
    ) -> PyResult<f64> {
        self.inner.cdf(test_idx, y, tau).map_err(so_err_to_py)
    }

    /// Randomized predictive CDF `Pi_j(y; U)` using deterministic `SoRng::seed(seed)`.
    #[pyo3(signature = (test_idx, y, seed = 42))]
    fn cdf_randomized(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] test_idx: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] y: f64,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<f64> {
        let mut rng = SoRng::seed(seed);
        self.inner
            .cdf_randomized(test_idx, y, &mut rng)
            .map_err(so_err_to_py)
    }

    /// Exact conformal predictive quantile inverse `Q_j(p)` for `p` in `(0, 1)`.
    fn quantile(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] test_idx: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] p: f64,
    ) -> PyResult<f64> {
        self.inner.quantile(test_idx, p).map_err(so_err_to_py)
    }

    /// Equal-tailed `(1 - alpha)` prediction interval `[Q_j(alpha/2), Q_j(1 - alpha/2)]`.
    #[pyo3(signature = (test_idx, alpha = 0.1))]
    fn interval(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] test_idx: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    ) -> PyResult<(f64, f64)> {
        self.inner.interval(test_idx, alpha).map_err(so_err_to_py)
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
            "CpsResult(n_cal={}, n_test={})",
            self.inner.sorted_residuals.len(),
            self.inner.len()
        )
    }
}

const RCPS_RESULT_KEYS: &[&str] = &[
    "lambda_hat",
    "selected_index",
    "empirical_risks",
    "upper_confidence_bounds",
    "alpha",
    "delta",
    "bound",
];

/// Frozen Risk-Controlling Prediction Sets (`RCPS`, Bates et al. 2021) result.
#[pyclass(frozen, mapping, name = "RcpsResult", module = "statoxide.stats")]
pub(crate) struct PyRcpsResult {
    inner: RcpsResult,
}

impl PyReadonlyMapping for PyRcpsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RCPS_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("lambda_hat", self.inner.lambda_hat)?;
        d.set_item("selected_index", self.inner.selected_index)?;
        d.set_item(
            "empirical_risks",
            vec_f64_to_pyarray1(py, self.inner.empirical_risks.clone()),
        )?;
        d.set_item(
            "upper_confidence_bounds",
            vec_f64_to_pyarray1(py, self.inner.upper_confidence_bounds.clone()),
        )?;
        d.set_item("alpha", self.inner.alpha)?;
        d.set_item("delta", self.inner.delta)?;
        d.set_item("bound", rcps_bound_str(self.inner.bound))?;
        Ok(d)
    }
}

#[pymethods]
impl PyRcpsResult {
    #[getter]
    fn lambda_hat(&self) -> Option<f64> {
        self.inner.lambda_hat
    }

    #[getter]
    fn selected_index(&self) -> Option<usize> {
        self.inner.selected_index
    }

    #[getter]
    fn empirical_risks<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.empirical_risks.clone())
    }

    #[getter]
    fn upper_confidence_bounds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.upper_confidence_bounds.clone())
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn delta(&self) -> f64 {
        self.inner.delta
    }

    #[getter]
    fn bound(&self) -> &'static str {
        rcps_bound_str(self.inner.bound)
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
            "RcpsResult(lambda_hat={:?}, alpha={}, delta={}, bound='{}')",
            self.inner.lambda_hat,
            self.inner.alpha,
            self.inner.delta,
            rcps_bound_str(self.inner.bound)
        )
    }
}

// ----------------------------------------------------------------------------
// Wave B3 Conformal Top-level Functions
// ----------------------------------------------------------------------------

/// K-fold Cross-Validation+ (`CV+`) distribution-free prediction intervals (Barber et al. 2021).
#[pyfunction]
#[pyo3(signature = (oof_residuals, fold_ids, fold_test_preds, alpha = 0.1))]
fn cv_plus_intervals(
    py: Python<'_>,
    oof_residuals: &Bound<'_, PyAny>,
    fold_ids: &Bound<'_, PyAny>,
    fold_test_preds: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyConformalIntervalsResult> {
    let rh = Array1F64::extract(oof_residuals)?;
    let fids = extract_usize_vec(fold_ids)?;
    let ph = Array2F64::extract(fold_test_preds)?;
    let rs = rh.as_slice()?;
    let pref = ph.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::cv_plus_intervals(rs, &fids, pref, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyConformalIntervalsResult::from_dict(conformal_to_dict(
        py, res,
    )?))
}

/// Jackknife+-after-Bootstrap (`J+aB`, Kim, Xu & Barber 2020) conformal prediction intervals.
#[pyfunction]
#[pyo3(signature = (
    y_train,
    in_bag_counts,
    boot_train_preds,
    boot_test_preds,
    alpha = 0.1,
    aggregation = "mean",
))]
fn jackknife_plus_after_bootstrap(
    py: Python<'_>,
    y_train: &Bound<'_, PyAny>,
    in_bag_counts: &Bound<'_, PyAny>,
    boot_train_preds: &Bound<'_, PyAny>,
    boot_test_preds: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    aggregation: &str,
) -> PyResult<PyConformalIntervalsResult> {
    let yh = Array1F64::extract(y_train)?;
    let ibh = Array2F64::extract(in_bag_counts)?;
    let btr = Array2F64::extract(boot_train_preds)?;
    let bte = Array2F64::extract(boot_test_preds)?;
    let ys = yh.as_slice()?;
    let ibref = ibh.as_mat_ref()?;
    let btrref = btr.as_mat_ref()?;
    let bteref = bte.as_mat_ref()?;
    let agg = parse_ensemble_aggregation(aggregation)?;
    let res = py
        .detach(|| so_stats::jackknife_plus_after_bootstrap(ys, ibref, btrref, bteref, alpha, agg))
        .map_err(so_err_to_py)?;
    Ok(PyConformalIntervalsResult::from_dict(conformal_to_dict(
        py, res,
    )?))
}

/// Regularized Adaptive Prediction Sets (`RAPS`, Angelopoulos et al. 2021).
#[pyfunction]
#[pyo3(signature = (
    cal_probs,
    cal_labels,
    test_probs,
    alpha = 0.1,
    lambda_reg = 0.01,
    k_reg = 1,
    randomized = true,
    disallow_zero_sets = true,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full RAPS regularization, randomization, and zero-set options"
)]
fn raps_prediction_sets(
    py: Python<'_>,
    cal_probs: &Bound<'_, PyAny>,
    cal_labels: &Bound<'_, PyAny>,
    test_probs: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] lambda_reg: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k_reg: usize,
    #[pyo3(from_py_with = extract_strict_bool_py)] randomized: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] disallow_zero_sets: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyApsResult> {
    let cph = Array2F64::extract(cal_probs)?;
    let cl = extract_usize_vec(cal_labels)?;
    let tph = Array2F64::extract(test_probs)?;
    let cpref = cph.as_mat_ref()?;
    let tpref = tph.as_mat_ref()?;
    let res = py
        .detach(|| {
            let mut rng = SoRng::seed(seed);
            let rng_opt = if randomized { Some(&mut rng) } else { None };
            so_stats::raps_prediction_sets(
                cpref,
                &cl,
                tpref,
                alpha,
                lambda_reg,
                k_reg,
                randomized,
                disallow_zero_sets,
                rng_opt,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyApsResult::from_dict(aps_result_to_dict(py, res)?))
}

/// Group-conditional Mondrian split conformal regression.
#[pyfunction]
#[pyo3(signature = (
    cal_y,
    cal_pred,
    cal_groups,
    test_pred,
    test_groups,
    alpha = 0.1,
    allow_unseen_groups = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full Mondrian conformal regression signature"
)]
fn mondrian_conformal_regression(
    py: Python<'_>,
    cal_y: &Bound<'_, PyAny>,
    cal_pred: &Bound<'_, PyAny>,
    cal_groups: &Bound<'_, PyAny>,
    test_pred: &Bound<'_, PyAny>,
    test_groups: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] allow_unseen_groups: bool,
) -> PyResult<PyMondrianIntervals> {
    let cy = Array1F64::extract(cal_y)?;
    let cp = Array1F64::extract(cal_pred)?;
    let cg = extract_usize_vec(cal_groups)?;
    let tp = Array1F64::extract(test_pred)?;
    let tg = extract_usize_vec(test_groups)?;
    let cys = cy.as_slice()?;
    let cps = cp.as_slice()?;
    let tps = tp.as_slice()?;
    let inner = py
        .detach(|| {
            so_stats::mondrian_conformal_regression(
                cys,
                cps,
                &cg,
                tps,
                &tg,
                alpha,
                allow_unseen_groups,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyMondrianIntervals { inner })
}

/// Group-conditional Mondrian Adaptive Prediction Sets (`mondrian_aps`).
#[pyfunction]
#[pyo3(signature = (
    cal_probs,
    cal_labels,
    cal_groups,
    test_probs,
    test_groups,
    alpha = 0.1,
    randomized = true,
    allow_unseen_groups = false,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full Mondrian APS signature"
)]
fn mondrian_aps(
    py: Python<'_>,
    cal_probs: &Bound<'_, PyAny>,
    cal_labels: &Bound<'_, PyAny>,
    cal_groups: &Bound<'_, PyAny>,
    test_probs: &Bound<'_, PyAny>,
    test_groups: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] randomized: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] allow_unseen_groups: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyMondrianApsResult> {
    let cph = Array2F64::extract(cal_probs)?;
    let cl = extract_usize_vec(cal_labels)?;
    let cg = extract_usize_vec(cal_groups)?;
    let tph = Array2F64::extract(test_probs)?;
    let tg = extract_usize_vec(test_groups)?;
    let cpref = cph.as_mat_ref()?;
    let tpref = tph.as_mat_ref()?;
    let inner = py
        .detach(|| {
            let mut rng = SoRng::seed(seed);
            let rng_opt = if randomized { Some(&mut rng) } else { None };
            so_stats::mondrian_aps(
                cpref,
                &cl,
                &cg,
                tpref,
                &tg,
                alpha,
                randomized,
                allow_unseen_groups,
                rng_opt,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyMondrianApsResult { inner })
}

/// Weighted Conformal Regression under covariate shift (Tibshirani et al. 2019).
#[pyfunction]
#[pyo3(signature = (cal_y, cal_pred, cal_weights, test_pred, test_weights, alpha = 0.1))]
fn weighted_conformal_regression(
    py: Python<'_>,
    cal_y: &Bound<'_, PyAny>,
    cal_pred: &Bound<'_, PyAny>,
    cal_weights: &Bound<'_, PyAny>,
    test_pred: &Bound<'_, PyAny>,
    test_weights: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyConformalIntervalsResult> {
    let cy = Array1F64::extract(cal_y)?;
    let cp = Array1F64::extract(cal_pred)?;
    let cw = Array1F64::extract(cal_weights)?;
    let tp = Array1F64::extract(test_pred)?;
    let tw = Array1F64::extract(test_weights)?;
    let cys = cy.as_slice()?;
    let cps = cp.as_slice()?;
    let cws = cw.as_slice()?;
    let tps = tp.as_slice()?;
    let tws = tw.as_slice()?;
    let res = py
        .detach(|| so_stats::weighted_conformal_regression(cys, cps, cws, tps, tws, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyConformalIntervalsResult::from_dict(conformal_to_dict(
        py, res,
    )?))
}

/// Ensemble Batch Prediction Intervals (`EnbPI`, Xu & Xie 2021) for time-series forecasting.
#[pyfunction]
#[pyo3(signature = (
    y_train,
    in_bag_counts,
    boot_train_preds,
    boot_test_preds,
    y_test = None,
    alpha = 0.1,
    aggregation = "mean",
    symmetric = true,
    window_size = None,
    stride = 1,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full EnbPI streaming conformal interval options"
)]
fn enbpi_intervals(
    py: Python<'_>,
    y_train: &Bound<'_, PyAny>,
    in_bag_counts: &Bound<'_, PyAny>,
    boot_train_preds: &Bound<'_, PyAny>,
    boot_test_preds: &Bound<'_, PyAny>,
    y_test: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    aggregation: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] symmetric: bool,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] window_size: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] stride: usize,
) -> PyResult<PyConformalIntervalsResult> {
    let yh = Array1F64::extract(y_train)?;
    let ibh = Array2F64::extract(in_bag_counts)?;
    let btr = Array2F64::extract(boot_train_preds)?;
    let bte = Array2F64::extract(boot_test_preds)?;
    let yte = match y_test {
        Some(y) => Some(Array1F64::extract(y)?),
        None => None,
    };
    let ys = yh.as_slice()?;
    let ibref = ibh.as_mat_ref()?;
    let btrref = btr.as_mat_ref()?;
    let bteref = bte.as_mat_ref()?;
    let ytes = match &yte {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let agg = parse_ensemble_aggregation(aggregation)?;
    let res = py
        .detach(|| {
            so_stats::enbpi_intervals(
                ys,
                ibref,
                btrref,
                bteref,
                ytes,
                alpha,
                agg,
                symmetric,
                window_size,
                stride,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyConformalIntervalsResult::from_dict(conformal_to_dict(
        py, res,
    )?))
}

/// Online Adaptive Conformal Inference (`ACI`, Gibbs & Candes 2021) and `AgACI` (Zaffran et al. 2022).
#[pyfunction]
#[pyo3(signature = (
    cal_scores,
    test_preds,
    test_y,
    alpha = 0.1,
    method = "aci",
    gamma = 0.01,
    gammas = None,
    window_size = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ACI and AgACI online adaptation parameters"
)]
fn aci_conformal(
    py: Python<'_>,
    cal_scores: &Bound<'_, PyAny>,
    test_preds: &Bound<'_, PyAny>,
    test_y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    method: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] gamma: f64,
    gammas: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] window_size: Option<usize>,
) -> PyResult<PyAciResult> {
    let cs = Array1F64::extract(cal_scores)?;
    let tp = Array1F64::extract(test_preds)?;
    let ty = Array1F64::extract(test_y)?;
    let css = cs.as_slice()?;
    let tps = tp.as_slice()?;
    let tys = ty.as_slice()?;
    let aci_method = parse_aci_method(method, gamma, gammas)?;
    let inner = py
        .detach(|| so_stats::aci_conformal(css, tps, tys, alpha, aci_method, window_size))
        .map_err(so_err_to_py)?;
    Ok(PyAciResult { inner })
}

/// Construct a Split Conformal Predictive System (`CpsResult`, Vovk et al. 2019).
#[pyfunction]
#[pyo3(signature = (cal_y, cal_pred, test_pred, cal_scales = None, test_scales = None))]
fn conformal_predictive_system(
    py: Python<'_>,
    cal_y: &Bound<'_, PyAny>,
    cal_pred: &Bound<'_, PyAny>,
    test_pred: &Bound<'_, PyAny>,
    cal_scales: Option<&Bound<'_, PyAny>>,
    test_scales: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCpsResult> {
    let cy = Array1F64::extract(cal_y)?;
    let cp = Array1F64::extract(cal_pred)?;
    let tp = Array1F64::extract(test_pred)?;
    let csc = match cal_scales {
        Some(s) => Some(Array1F64::extract(s)?),
        None => None,
    };
    let tsc = match test_scales {
        Some(s) => Some(Array1F64::extract(s)?),
        None => None,
    };
    let cys = cy.as_slice()?;
    let cps = cp.as_slice()?;
    let tps = tp.as_slice()?;
    let cscs = match &csc {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let tscs = match &tsc {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let inner = py
        .detach(|| so_stats::conformal_predictive_system(cys, cps, cscs, tps, tscs))
        .map_err(so_err_to_py)?;
    Ok(PyCpsResult { inner })
}

/// Risk-Controlling Prediction Sets (`RCPS`, Bates et al. 2021) monotone threshold selection.
#[pyfunction]
#[pyo3(signature = (losses, lambdas, alpha = 0.1, delta = 0.1, bound = "hoeffding_bentkus"))]
fn rcps_threshold(
    py: Python<'_>,
    losses: &Bound<'_, PyAny>,
    lambdas: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] delta: f64,
    bound: &str,
) -> PyResult<PyRcpsResult> {
    let lh = Array2F64::extract(losses)?;
    let lamh = Array1F64::extract(lambdas)?;
    let lref = lh.as_mat_ref()?;
    let lams = lamh.as_slice()?;
    let rb = parse_rcps_bound(bound)?;
    let inner = py
        .detach(|| so_stats::rcps_threshold(lref, lams, alpha, delta, rb))
        .map_err(so_err_to_py)?;
    Ok(PyRcpsResult { inner })
}

// ============================================================================
// Wave C4: MICE, Streaming Online Stats, QMC/Sobol & Applied Statistics
// ============================================================================

fn alternative_label(alt: Alternative) -> &'static str {
    match alt {
        Alternative::TwoSided => "two-sided",
        Alternative::Less => "less",
        Alternative::Greater => "greater",
    }
}

fn tost_result_to_dict<'py>(py: Python<'py>, res: TostResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("p_value", res.p_value)?;
    out.set_item("lower_test", hypothesis_test_to_dict(py, res.lower_test)?)?;
    out.set_item("upper_test", hypothesis_test_to_dict(py, res.upper_test)?)?;
    out.set_item("mean_diff", res.mean_diff)?;
    out.set_item("low", res.low)?;
    out.set_item("high", res.high)?;
    Ok(out)
}

fn parse_pmm_match_type(name: &str) -> PyResult<PmmMatchType> {
    match name.to_ascii_lowercase().as_str() {
        "type1" | "type_1" | "1" => Ok(PmmMatchType::Type1),
        "type2" | "type_2" | "2" => Ok(PmmMatchType::Type2),
        other => Err(PyValueError::new_err(format!(
            "invalid pmm_match_type `{other}` (expected 'type1' or 'type2')"
        ))),
    }
}

fn parse_mice_method_str(
    name: &str,
    donors: usize,
    match_type: PmmMatchType,
    rf_n_trees: usize,
    rf_min_leaf: usize,
) -> PyResult<MiceMethod> {
    match name.to_ascii_lowercase().as_str() {
        "pmm" => Ok(MiceMethod::Pmm { donors, match_type }),
        "bayesian_linear" | "bayesian-linear" | "norm" | "linear" => Ok(MiceMethod::BayesianLinear),
        "bayesian_logit" | "bayesian-logit" | "logreg" | "logit" => Ok(MiceMethod::BayesianLogit),
        "random_forest" | "random-forest" | "rf" => Ok(MiceMethod::RandomForest {
            n_trees: rf_n_trees,
            min_leaf: rf_min_leaf,
        }),
        "sample" => Ok(MiceMethod::Sample),
        other => Err(PyValueError::new_err(format!(
            "invalid MICE method `{other}` (expected 'pmm', 'bayesian_linear', 'bayesian_logit', 'random_forest', or 'sample')"
        ))),
    }
}

fn parse_visit_sequence(obj: &Bound<'_, PyAny>) -> PyResult<VisitSequence> {
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "left_to_right" | "left-to-right" | "ltr" => Ok(VisitSequence::LeftToRight),
            "monotone" => Ok(VisitSequence::Monotone),
            "random" => Ok(VisitSequence::Random),
            other => Err(PyValueError::new_err(format!(
                "invalid visit_sequence `{other}` (expected 'left_to_right', 'monotone', 'random', or a sequence of column indices)"
            ))),
        };
    }
    let cols = extract_usize_vec_no_bool(obj, "visit_sequence")?;
    Ok(VisitSequence::Custom(cols))
}

fn extract_predictor_matrix_opt(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<Vec<bool>>>> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    let iter = val
        .try_iter()
        .map_err(|_| PyTypeError::new_err("predictor_matrix must be a 2D sequence of booleans"))?;
    let mut rows = Vec::new();
    for item in iter {
        let row_obj = item?;
        let row_iter = row_obj.try_iter().map_err(|_| {
            PyTypeError::new_err("predictor_matrix must be a 2D sequence of booleans")
        })?;
        let mut row = Vec::new();
        for cell in row_iter {
            let c = cell?;
            if let Ok(b) = c.extract::<bool>() {
                row.push(b);
            } else if let Ok(i) = c.extract::<i64>() {
                row.push(i != 0);
            } else {
                return Err(PyTypeError::new_err(
                    "predictor_matrix entries must be bool or int",
                ));
            }
        }
        rows.push(row);
    }
    Ok(Some(rows))
}

const MICE_RESULT_KEYS: &[&str] = &[
    "imputed_datasets",
    "trace",
    "missing_counts",
    "n_obs",
    "n_cols",
    "m",
    "max_iter",
    "seed",
];

/// Frozen Multiple Imputation by Chained Equations (MICE) result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "MiceResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyMiceResult {
    inner: MiceResult,
}

impl PyMiceResult {
    fn trace_to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("chain_means", self.inner.trace.chain_means.clone())?;
        d.set_item("chain_sds", self.inner.trace.chain_sds.clone())?;
        Ok(d)
    }

    fn datasets_to_pylist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for ds in &self.inner.imputed_datasets {
            list.append(mat_to_pyarray2(py, ds.as_ref())?)?;
        }
        Ok(list)
    }
}

impl PyReadonlyMapping for PyMiceResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MICE_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("imputed_datasets", self.datasets_to_pylist(py)?)?;
        out.set_item("trace", self.trace_to_dict(py)?)?;
        out.set_item(
            "missing_counts",
            vec_usize_to_pyarray1(py, self.inner.missing_counts.clone())?,
        )?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_cols", self.inner.n_cols)?;
        out.set_item("m", self.inner.m)?;
        out.set_item("max_iter", self.inner.max_iter)?;
        out.set_item("seed", self.inner.seed)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMiceResult {
    #[getter]
    fn imputed_datasets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.datasets_to_pylist(py)
    }

    #[getter]
    fn trace<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.trace_to_dict(py)
    }

    #[getter]
    fn missing_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.missing_counts.clone())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_cols(&self) -> usize {
        self.inner.n_cols
    }

    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    #[getter]
    fn max_iter(&self) -> usize {
        self.inner.max_iter
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    /// Impute missing (`NaN`) entries in unseen data `x_new` strictly from frozen terminal
    /// training imputers (zero test-row leakage).
    #[pyo3(signature = (x_new, seed = 42))]
    fn impute_new_data<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<Bound<'py, PyList>> {
        let xh = Array2F64::extract(x_new)?;
        let xr = xh.as_mat_ref()?;
        let imputed = py
            .detach(|| self.inner.impute_new_data(xr, seed))
            .map_err(so_err_to_py)?;
        let list = PyList::empty(py);
        for ds in imputed {
            list.append(mat_to_pyarray2(py, ds.as_ref())?)?;
        }
        Ok(list)
    }

    /// Analyze each completed dataset with `analyze(dataset_2d) -> (estimate, variance)` and
    /// pool via Rubin's rules (`RubinPool::pool_scalar`).
    #[pyo3(signature = (analyze, alpha = 0.05, null = 0.0, df_com = None))]
    fn pool_scalar(
        &self,
        py: Python<'_>,
        analyze: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] null: f64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df_com: Option<f64>,
    ) -> PyResult<PyRubinScalarResult> {
        let mut qs = Vec::with_capacity(self.inner.m);
        let mut us = Vec::with_capacity(self.inner.m);
        for ds in &self.inner.imputed_datasets {
            let arr = mat_to_pyarray2(py, ds.as_ref())?;
            let res = analyze.call1((arr,))?;
            let (q, u): (f64, f64) = res.extract()?;
            qs.push(q);
            us.push(u);
        }
        let cfg = RubinConfig::builder()
            .with_alpha(alpha)
            .with_null(null)
            .with_df_com(df_com)
            .build()
            .map_err(so_err_to_py)?;
        let pooled = py
            .detach(|| RubinPool::pool_scalar(&qs, &us, &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyRubinScalarResult::from_inner(pooled))
    }

    /// Alias for `pool_scalar`.
    #[pyo3(signature = (analyze, alpha = 0.05, null = 0.0, df_com = None))]
    fn pool_rubin(
        &self,
        py: Python<'_>,
        analyze: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] null: f64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df_com: Option<f64>,
    ) -> PyResult<PyRubinScalarResult> {
        self.pool_scalar(py, analyze, alpha, null, df_com)
    }

    /// Analyze each completed dataset with `analyze(dataset_2d) -> (beta_1d, vcov_2d)` and
    /// pool via multivariate Rubin rules (`RubinPool::pool_multivar`).
    #[pyo3(signature = (analyze, names = None, alpha = 0.05, null = 0.0, df_com = None))]
    fn pool_multivar(
        &self,
        py: Python<'_>,
        analyze: &Bound<'_, PyAny>,
        names: Option<Vec<String>>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] null: f64,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df_com: Option<f64>,
    ) -> PyResult<PyRubinMultivarResult> {
        let mut qs = Vec::with_capacity(self.inner.m);
        let mut us = Vec::with_capacity(self.inner.m);
        for ds in &self.inner.imputed_datasets {
            let arr = mat_to_pyarray2(py, ds.as_ref())?;
            let res = analyze.call1((arr,))?;
            let (q_obj, u_obj): (Bound<'_, PyAny>, Bound<'_, PyAny>) = res.extract()?;
            let qv = extract_f64_vec_no_bool(&q_obj, "beta")?;
            let uh = Array2F64::extract(&u_obj)?;
            let ur = uh.as_mat_ref()?;
            qs.push(Col::from_fn(qv.len(), |i| qv[i]));
            us.push(Mat::from_fn(ur.nrows(), ur.ncols(), |r, c| ur[(r, c)]));
        }
        let cfg = RubinConfig::builder()
            .with_alpha(alpha)
            .with_null(null)
            .with_df_com(df_com)
            .build()
            .map_err(so_err_to_py)?;
        let pooled = py
            .detach(|| RubinPool::pool_multivar(&qs, &us, names.as_deref(), &cfg))
            .map_err(so_err_to_py)?;
        Ok(PyRubinMultivarResult::from_inner(pooled))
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
            "MiceResult(m={}, n_obs={}, n_cols={}, max_iter={})",
            self.inner.m, self.inner.n_obs, self.inner.n_cols, self.inner.max_iter
        )
    }
}

/// Fit Multiple Imputation by Chained Equations (MICE) on a 2D numeric matrix with `NaN` missingness.
#[pyfunction]
#[pyo3(signature = (
    x,
    m = 5,
    max_iter = 10,
    seed = 42,
    method = "pmm",
    pmm_donors = 5,
    pmm_match_type = "type1",
    rf_n_trees = 10,
    rf_min_leaf = 5,
    column_methods = None,
    predictor_matrix = None,
    visit_sequence = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "exposes full MiceConfig parameter surface cleanly to Python"
)]
fn fit_mice(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] m: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    method: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] pmm_donors: usize,
    pmm_match_type: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] rf_n_trees: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] rf_min_leaf: usize,
    column_methods: Option<&Bound<'_, PyDict>>,
    predictor_matrix: Option<&Bound<'_, PyAny>>,
    visit_sequence: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyMiceResult> {
    let xh = Array2F64::extract(x)?;
    let xr = xh.as_mat_ref()?;
    let mt = parse_pmm_match_type(pmm_match_type)?;
    let default_method = parse_mice_method_str(method, pmm_donors, mt, rf_n_trees, rf_min_leaf)?;
    let mut builder = MiceConfig::builder()
        .with_m(m)
        .with_max_iter(max_iter)
        .with_seed(seed)
        .with_default_method(default_method);

    if let Some(cm) = column_methods {
        for (k, v) in cm.iter() {
            let col = extract_usize_no_bool_py(&k)?;
            let m_name = v.extract::<String>().map_err(|_| {
                PyTypeError::new_err("column_methods values must be method name strings")
            })?;
            let col_m = parse_mice_method_str(&m_name, pmm_donors, mt, rf_n_trees, rf_min_leaf)?;
            builder = builder.with_column_method(col, col_m);
        }
    }
    if let Some(pm) = extract_predictor_matrix_opt(predictor_matrix)? {
        builder = builder.with_predictor_matrix(pm);
    }
    if let Some(vs) = visit_sequence.filter(|o| !o.is_none()) {
        builder = builder.with_visit_sequence(parse_visit_sequence(vs)?);
    }
    let cfg = builder.build().map_err(so_err_to_py)?;
    let inner = py
        .detach(|| MiceEngine::fit(xr, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMiceResult { inner })
}

// ---- Streaming Online Statistics ----

/// Streaming 4-moment univariate accumulator (Pébay 2008 single-pass & parallel merge).
#[pyclass(name = "OnlineMeanVar", module = "statoxide.stats")]
struct PyOnlineMeanVar {
    inner: OnlineMeanVar,
}

#[pymethods]
impl PyOnlineMeanVar {
    #[new]
    fn new() -> Self {
        Self {
            inner: OnlineMeanVar::new(),
        }
    }

    fn fit_one(&mut self, #[pyo3(from_py_with = extract_f64_no_bool_py)] obs: f64) -> PyResult<()> {
        self.inner.fit_one(obs).map_err(so_err_to_py)
    }

    fn fit_slice(&mut self, py: Python<'_>, batch: &Bound<'_, PyAny>) -> PyResult<()> {
        let arr = Array1F64::extract(batch)?;
        let s = arr.as_slice()?;
        py.detach(|| self.inner.fit_slice(s)).map_err(so_err_to_py)
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        self.inner.merge(&other.inner).map_err(so_err_to_py)
    }

    #[getter]
    fn n_obs(&self) -> u64 {
        self.inner.n_obs()
    }

    fn mean(&self) -> PyResult<f64> {
        self.inner.mean().map_err(so_err_to_py)
    }

    #[pyo3(signature = (ddof = 1))]
    fn variance(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] ddof: usize,
    ) -> PyResult<f64> {
        self.inner.variance(ddof).map_err(so_err_to_py)
    }

    #[pyo3(signature = (ddof = 1))]
    fn std_dev(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] ddof: usize,
    ) -> PyResult<f64> {
        self.inner.std_dev(ddof).map_err(so_err_to_py)
    }

    fn skewness(&self) -> PyResult<f64> {
        self.inner.skewness().map_err(so_err_to_py)
    }

    fn excess_kurtosis(&self) -> PyResult<f64> {
        self.inner.excess_kurtosis().map_err(so_err_to_py)
    }

    #[getter]
    fn min(&self) -> Option<f64> {
        self.inner.min()
    }

    #[getter]
    fn max(&self) -> Option<f64> {
        self.inner.max()
    }

    fn sum_sq_dev(&self) -> f64 {
        self.inner.sum_sq_dev()
    }

    fn sum_sq_uncentered(&self) -> f64 {
        self.inner.sum_sq_uncentered()
    }

    fn __repr__(&self) -> String {
        format!("OnlineMeanVar(n_obs={})", self.inner.n_obs())
    }
}

/// Streaming multivariate mean, covariance, and correlation accumulator (Pébay 2008).
#[pyclass(name = "OnlineCov", module = "statoxide.stats")]
struct PyOnlineCov {
    inner: OnlineCov,
}

#[pymethods]
impl PyOnlineCov {
    #[new]
    fn new(#[pyo3(from_py_with = extract_usize_no_bool_py)] dim: usize) -> PyResult<Self> {
        let inner = OnlineCov::new(dim).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    fn fit_one(&mut self, obs: &Bound<'_, PyAny>) -> PyResult<()> {
        let arr = Array1F64::extract(obs)?;
        let s = arr.as_slice()?;
        self.inner.fit_one(s).map_err(so_err_to_py)
    }

    fn fit_slice(&mut self, py: Python<'_>, batch: &Bound<'_, PyAny>) -> PyResult<()> {
        let mh = Array2F64::extract(batch)?;
        let mr = mh.as_mat_ref()?;
        py.detach(|| self.inner.fit_slice(mr)).map_err(so_err_to_py)
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        self.inner.merge(&other.inner).map_err(so_err_to_py)
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn n_obs(&self) -> u64 {
        self.inner.n_obs()
    }

    fn mean<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = self.inner.mean().map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, m.to_vec()))
    }

    #[pyo3(signature = (ddof = 1))]
    fn cov<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] ddof: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let c = self.inner.cov(ddof).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, c.as_ref())
    }

    fn corr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = self.inner.corr().map_err(so_err_to_py)?;
        mat_to_pyarray2(py, r.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "OnlineCov(dim={}, n_obs={})",
            self.inner.dim(),
            self.inner.n_obs()
        )
    }
}

/// Jain-Chlamtac (1985) O(1)-memory streaming P-squared quantile estimator.
#[pyclass(name = "P2Quantile", module = "statoxide.stats")]
struct PyP2Quantile {
    inner: P2Quantile,
}

#[pymethods]
impl PyP2Quantile {
    #[new]
    fn new(#[pyo3(from_py_with = extract_f64_no_bool_py)] q: f64) -> PyResult<Self> {
        let inner = P2Quantile::new(q).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    fn fit_one(&mut self, #[pyo3(from_py_with = extract_f64_no_bool_py)] obs: f64) -> PyResult<()> {
        self.inner.fit_one(obs).map_err(so_err_to_py)
    }

    fn fit_slice(&mut self, py: Python<'_>, batch: &Bound<'_, PyAny>) -> PyResult<()> {
        let arr = Array1F64::extract(batch)?;
        let s = arr.as_slice()?;
        py.detach(|| self.inner.fit_slice(s)).map_err(so_err_to_py)
    }

    fn merge(&mut self, other: &Self) -> PyResult<()> {
        self.inner.merge(&other.inner).map_err(so_err_to_py)
    }

    #[getter]
    fn target_q(&self) -> f64 {
        self.inner.target_q()
    }

    #[getter]
    fn n_obs(&self) -> u64 {
        self.inner.n_obs()
    }

    fn quantile(&self) -> PyResult<f64> {
        self.inner.quantile().map_err(so_err_to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "P2Quantile(target_q={}, n_obs={})",
            self.inner.target_q(),
            self.inner.n_obs()
        )
    }
}

/// Streaming and MapReduce-mergeable O(k^2)-memory upper-triangular QR factorizer.
#[pyclass(name = "OnlineQr", module = "statoxide.stats")]
struct PyOnlineQr {
    inner: OnlineQr,
}

#[pymethods]
impl PyOnlineQr {
    #[new]
    fn new(#[pyo3(from_py_with = extract_usize_no_bool_py)] ncols: usize) -> PyResult<Self> {
        let inner = OnlineQr::new(ncols).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    fn fit_one(&mut self, obs: &Bound<'_, PyAny>) -> PyResult<()> {
        let arr = Array1F64::extract(obs)?;
        let s = arr.as_slice()?;
        self.inner.fit_one(s).map_err(so_err_to_py)
    }

    fn fit_slice(&mut self, py: Python<'_>, batch: &Bound<'_, PyAny>) -> PyResult<()> {
        let mh = Array2F64::extract(batch)?;
        let mr = mh.as_mat_ref()?;
        py.detach(|| self.inner.fit_slice(mr)).map_err(so_err_to_py)
    }

    fn merge(&mut self, py: Python<'_>, other: &Self) -> PyResult<()> {
        py.detach(|| self.inner.merge(&other.inner))
            .map_err(so_err_to_py)
    }

    fn flush(&mut self) -> PyResult<()> {
        self.inner.flush().map_err(so_err_to_py)
    }

    #[getter]
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    #[getter]
    fn n_obs(&self) -> u64 {
        self.inner.n_obs()
    }

    fn r_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = py.detach(|| self.inner.r_matrix()).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, r.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "OnlineQr(ncols={}, n_obs={})",
            self.inner.ncols(),
            self.inner.n_obs()
        )
    }
}

const ONLINE_OLS_RESULT_KEYS: &[&str] = &[
    "names",
    "coefficients",
    "std_errors",
    "t_stats",
    "p_values",
    "conf_ints",
    "vcov",
    "rss",
    "sigma_hat",
    "r_squared",
    "adj_r_squared",
    "n_obs",
    "df_resid",
    "alpha",
    "fit_intercept",
];

/// Frozen streaming QR OLS inference summary handle returned by `OnlineOls.solve`.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "OnlineOlsResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyOnlineOlsResult {
    inner: OnlineOlsResult,
}

impl PyReadonlyMapping for PyOnlineOlsResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ONLINE_OLS_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("names", self.inner.names.clone())?;
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "t_stats",
            vec_f64_to_pyarray1(py, self.inner.t_stats.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        let cis = PyList::empty(py);
        for &ci in &self.inner.conf_ints {
            cis.append(conf_int_to_dict(py, ci)?)?;
        }
        out.set_item("conf_ints", cis)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("rss", self.inner.rss)?;
        out.set_item("sigma_hat", self.inner.sigma_hat)?;
        out.set_item("r_squared", self.inner.r_squared)?;
        out.set_item("adj_r_squared", self.inner.adj_r_squared)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("df_resid", self.inner.df_resid)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("fit_intercept", self.inner.fit_intercept)?;
        Ok(out)
    }
}

#[pymethods]
impl PyOnlineOlsResult {
    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn t_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t_stats.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_ints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let cis = PyList::empty(py);
        for &ci in &self.inner.conf_ints {
            cis.append(conf_int_to_dict(py, ci)?)?;
        }
        Ok(cis)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn rss(&self) -> f64 {
        self.inner.rss
    }

    #[getter]
    fn sigma_hat(&self) -> f64 {
        self.inner.sigma_hat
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
    fn n_obs(&self) -> u64 {
        self.inner.n_obs
    }

    #[getter]
    fn df_resid(&self) -> f64 {
        self.inner.df_resid
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary_table())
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
            "OnlineOlsResult(n_obs={}, r_squared={:.6})",
            self.inner.n_obs, self.inner.r_squared
        )
    }
}

/// Streaming and MapReduce-mergeable exact OLS regression backed by `OnlineQr` (O(p^2) memory).
#[pyclass(name = "OnlineOls", module = "statoxide.stats")]
struct PyOnlineOls {
    inner: OnlineOls,
}

#[pymethods]
impl PyOnlineOls {
    #[new]
    #[pyo3(signature = (n_features, fit_intercept = true))]
    fn new(
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_features: usize,
        #[pyo3(from_py_with = extract_strict_bool_py)] fit_intercept: bool,
    ) -> PyResult<Self> {
        let inner = OnlineOls::new(n_features, fit_intercept).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    fn fit_one(
        &mut self,
        x: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] y: f64,
    ) -> PyResult<()> {
        let xh = Array1F64::extract(x)?;
        let xs = xh.as_slice()?;
        self.inner.fit_one((xs, y)).map_err(so_err_to_py)
    }

    fn fit_slice(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let xh = Array2F64::extract(x)?;
        let yh = Array1F64::extract(y)?;
        let xr = xh.as_mat_ref()?;
        let ys = yh.as_slice()?;
        py.detach(|| self.inner.fit_slice((xr, ys)))
            .map_err(so_err_to_py)
    }

    fn merge(&mut self, py: Python<'_>, other: &Self) -> PyResult<()> {
        py.detach(|| self.inner.merge(&other.inner))
            .map_err(so_err_to_py)
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept()
    }

    #[getter]
    fn design_dim(&self) -> usize {
        self.inner.design_dim()
    }

    #[getter]
    fn n_obs(&self) -> u64 {
        self.inner.n_obs()
    }

    #[pyo3(signature = (alpha = 0.05, names = None))]
    fn solve(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
        names: Option<Vec<String>>,
    ) -> PyResult<PyOnlineOlsResult> {
        let inner = py
            .detach(|| self.inner.solve(alpha, names.as_deref()))
            .map_err(so_err_to_py)?;
        Ok(PyOnlineOlsResult { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "OnlineOls(n_features={}, fit_intercept={}, n_obs={})",
            self.inner.n_features(),
            self.inner.fit_intercept(),
            self.inner.n_obs()
        )
    }
}

// ---- Quasi-Monte Carlo (QMC) & Sobol Global Sensitivity ----

fn parse_sobol_scramble(name: &str, seed: u64) -> PyResult<SobolScramble> {
    match name.to_ascii_lowercase().as_str() {
        "none" | "unscrambled" => Ok(SobolScramble::None),
        "owen" => Ok(SobolScramble::Owen { seed }),
        "digital_shift" | "digital-shift" => Ok(SobolScramble::DigitalShift { seed }),
        "cranley_patterson" | "cranley-patterson" | "shift" => {
            Ok(SobolScramble::CranleyPatterson { seed })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid Sobol scramble `{other}` (expected 'none', 'owen', 'digital_shift', or 'cranley_patterson')"
        ))),
    }
}

fn parse_halton_scramble(name: &str, seed: u64) -> PyResult<HaltonScramble> {
    match name.to_ascii_lowercase().as_str() {
        "none" | "unscrambled" => Ok(HaltonScramble::None),
        "faure" => Ok(HaltonScramble::Faure),
        "owen" => Ok(HaltonScramble::Owen { seed }),
        other => Err(PyValueError::new_err(format!(
            "invalid Halton scramble `{other}` (expected 'none', 'faure', or 'owen')"
        ))),
    }
}

fn parse_lhs_mode(name: &str, iterations: usize) -> PyResult<LhsMode> {
    match name.to_ascii_lowercase().as_str() {
        "centered" => Ok(LhsMode::Centered),
        "random" => Ok(LhsMode::Random),
        "maximin" => Ok(LhsMode::Maximin { iterations }),
        other => Err(PyValueError::new_err(format!(
            "invalid LHS mode `{other}` (expected 'centered', 'random', or 'maximin')"
        ))),
    }
}

/// Generate an `(n, dim)` Sobol low-discrepancy point set (Joe & Kuo direction numbers up to d=128).
#[pyfunction]
#[pyo3(signature = (dim, n, scramble = "owen", seed = 42))]
fn sobol_sequence<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] dim: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    scramble: &str,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sc = parse_sobol_scramble(scramble, seed)?;
    let mat = py
        .detach(|| -> so_core::SoResult<Mat<f64>> {
            let mut seq = SobolSequence::new(dim, sc)?;
            Ok(seq.generate(n))
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Generate an `(n, dim)` Halton low-discrepancy point set (prime bases up to d=128).
#[pyfunction]
#[pyo3(signature = (dim, n, scramble = "owen", seed = 42))]
fn halton_sequence<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] dim: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    scramble: &str,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let sc = parse_halton_scramble(scramble, seed)?;
    let mat = py
        .detach(|| -> so_core::SoResult<Mat<f64>> {
            let mut seq = HaltonSequence::new(dim, sc)?;
            Ok(seq.generate(n))
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Generate an `(n, dim)` Latin Hypercube design (`centered`, `random`, or `maximin`).
#[pyfunction]
#[pyo3(signature = (dim, n, mode = "random", iterations = 200, seed = 42))]
fn latin_hypercube<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] dim: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    mode: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] iterations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let lm = parse_lhs_mode(mode, iterations)?;
    let mat = py
        .detach(|| -> so_core::SoResult<Mat<f64>> {
            let mut lhs = LatinHypercube::new(dim, lm, seed)?;
            lhs.generate(n)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Scale unit-hypercube QMC points `[0, 1]^d` affinely to `[lower, upper]`.
#[pyfunction]
fn qmc_scale<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let ph = Array2F64::extract(points)?;
    let pr = ph.as_mat_ref()?;
    let lo = extract_f64_vec_no_bool(lower, "lower")?;
    let hi = extract_f64_vec_no_bool(upper, "upper")?;
    let scaled = py
        .detach(|| so_stats::qmc_scale(pr, &lo, &hi))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, scaled.as_ref())
}

/// Hickernell (1998) squared centered L2 discrepancy $C^2(P)$ on `[0, 1]^d`.
#[pyfunction]
fn centered_discrepancy(py: Python<'_>, points: &Bound<'_, PyAny>) -> PyResult<f64> {
    let ph = Array2F64::extract(points)?;
    let pr = ph.as_mat_ref()?;
    py.detach(|| so_stats::centered_discrepancy(pr))
        .map_err(so_err_to_py)
}

const QMC_INTEGRATE_KEYS: &[&str] = &[
    "estimate",
    "std_error",
    "conf_int",
    "replicates",
    "n_points",
    "n_replicates",
];

/// Frozen randomized QMC integration result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "QmcIntegrateResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyQmcIntegrateResult {
    inner: QmcIntegrateResult,
}

impl PyReadonlyMapping for PyQmcIntegrateResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(QMC_INTEGRATE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("estimate", self.inner.estimate)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        out.set_item(
            "replicates",
            vec_f64_to_pyarray1(py, self.inner.replicates.clone()),
        )?;
        out.set_item("n_points", self.inner.n_points)?;
        out.set_item("n_replicates", self.inner.n_replicates)?;
        Ok(out)
    }
}

#[pymethods]
impl PyQmcIntegrateResult {
    #[getter]
    fn estimate(&self) -> f64 {
        self.inner.estimate
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
    }

    #[getter]
    fn replicates<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.replicates.clone())
    }

    #[getter]
    fn n_points(&self) -> usize {
        self.inner.n_points
    }

    #[getter]
    fn n_replicates(&self) -> usize {
        self.inner.n_replicates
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
            "QmcIntegrateResult(estimate={:.6}, std_error={:.3e}, n_points={}, n_replicates={})",
            self.inner.estimate, self.inner.std_error, self.inner.n_points, self.inner.n_replicates
        )
    }
}

/// Randomized QMC integration over `[lower, upper]` using independent Owen-scrambled Sobol replicates.
#[pyfunction]
#[pyo3(signature = (func, lower, upper, n_points_pow2 = 10, n_replicates = 8, alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches so_stats::qmc_integrate signature directly"
)]
fn qmc_integrate(
    py: Python<'_>,
    func: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_points_pow2: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_replicates: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyQmcIntegrateResult> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err("func must be callable"));
    }
    let lo = extract_f64_vec_no_bool(lower, "lower")?;
    let hi = extract_f64_vec_no_bool(upper, "upper")?;
    let pow2 = u32::try_from(n_points_pow2)
        .map_err(|_| PyValueError::new_err("n_points_pow2 out of u32 range"))?;
    let func_py: Py<PyAny> = func.clone().unbind();
    let py_err: Mutex<Option<PyErr>> = Mutex::new(None);
    let res = py.detach(|| {
        so_stats::qmc_integrate(
            |pt| {
                Python::attach(|py_inner| {
                    let arr = PyArray1::from_slice(py_inner, pt);
                    match func_py
                        .bind(py_inner)
                        .call1((arr,))
                        .and_then(|v| v.extract::<f64>())
                    {
                        Ok(val) => val,
                        Err(e) => {
                            if let Ok(mut guard) = py_err.lock()
                                && guard.is_none()
                            {
                                *guard = Some(e);
                            }
                            f64::NAN
                        }
                    }
                })
            },
            &lo,
            &hi,
            pow2,
            n_replicates,
            alpha,
            seed,
        )
    });
    if let Ok(mut guard) = py_err.lock()
        && let Some(err) = guard.take()
    {
        return Err(err);
    }
    let inner = res.map_err(so_err_to_py)?;
    Ok(PyQmcIntegrateResult { inner })
}

const SOBOL_INDICES_KEYS: &[&str] = &[
    "first_order",
    "total_order",
    "first_order_se_analytical",
    "total_order_se_analytical",
    "first_order_se_boot",
    "total_order_se_boot",
    "first_order_ci",
    "total_order_ci",
    "output_variance",
    "n_base",
    "n_evals",
];

/// Frozen Saltelli/Jansen Sobol global sensitivity indices result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "SobolIndicesResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PySobolIndicesResult {
    inner: SobolIndicesResult,
}

impl PyReadonlyMapping for PySobolIndicesResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SOBOL_INDICES_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "first_order",
            vec_f64_to_pyarray1(py, self.inner.first_order.clone()),
        )?;
        out.set_item(
            "total_order",
            vec_f64_to_pyarray1(py, self.inner.total_order.clone()),
        )?;
        out.set_item(
            "first_order_se_analytical",
            vec_f64_to_pyarray1(py, self.inner.first_order_se_analytical.clone()),
        )?;
        out.set_item(
            "total_order_se_analytical",
            vec_f64_to_pyarray1(py, self.inner.total_order_se_analytical.clone()),
        )?;
        match &self.inner.first_order_se_boot {
            Some(v) => out.set_item("first_order_se_boot", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("first_order_se_boot", py.None())?,
        }
        match &self.inner.total_order_se_boot {
            Some(v) => out.set_item("total_order_se_boot", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("total_order_se_boot", py.None())?,
        }
        let ci1 = PyList::empty(py);
        for &ci in &self.inner.first_order_ci {
            ci1.append(conf_int_to_dict(py, ci)?)?;
        }
        let cit = PyList::empty(py);
        for &ci in &self.inner.total_order_ci {
            cit.append(conf_int_to_dict(py, ci)?)?;
        }
        out.set_item("first_order_ci", ci1)?;
        out.set_item("total_order_ci", cit)?;
        out.set_item("output_variance", self.inner.output_variance)?;
        out.set_item("n_base", self.inner.n_base)?;
        out.set_item("n_evals", self.inner.n_evals)?;
        Ok(out)
    }
}

#[pymethods]
impl PySobolIndicesResult {
    #[getter]
    fn first_order<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.first_order.clone())
    }

    #[getter]
    fn total_order<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.total_order.clone())
    }

    #[getter]
    fn first_order_se_analytical<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.first_order_se_analytical.clone())
    }

    #[getter]
    fn total_order_se_analytical<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.total_order_se_analytical.clone())
    }

    #[getter]
    fn first_order_se_boot<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .first_order_se_boot
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn total_order_se_boot<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .total_order_se_boot
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn first_order_ci<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for &ci in &self.inner.first_order_ci {
            out.append(conf_int_to_dict(py, ci)?)?;
        }
        Ok(out)
    }

    #[getter]
    fn total_order_ci<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for &ci in &self.inner.total_order_ci {
            out.append(conf_int_to_dict(py, ci)?)?;
        }
        Ok(out)
    }

    #[getter]
    fn output_variance(&self) -> f64 {
        self.inner.output_variance
    }

    #[getter]
    fn n_base(&self) -> usize {
        self.inner.n_base
    }

    #[getter]
    fn n_evals(&self) -> usize {
        self.inner.n_evals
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
            "SobolIndicesResult(dim={}, n_base={}, n_evals={})",
            self.inner.first_order.len(),
            self.inner.n_base,
            self.inner.n_evals
        )
    }
}

/// Saltelli (2010) first-order and Jansen (1999) total-effect Sobol sensitivity indices.
#[pyfunction]
#[pyo3(signature = (func, lower, upper, n_base_pow2 = 8, n_boot = 200, alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches so_stats::sobol_sensitivity_indices signature directly"
)]
fn sobol_sensitivity_indices(
    py: Python<'_>,
    func: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_base_pow2: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_boot: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PySobolIndicesResult> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err("func must be callable"));
    }
    let lo = extract_f64_vec_no_bool(lower, "lower")?;
    let hi = extract_f64_vec_no_bool(upper, "upper")?;
    let pow2 = u32::try_from(n_base_pow2)
        .map_err(|_| PyValueError::new_err("n_base_pow2 out of u32 range"))?;
    let func_py: Py<PyAny> = func.clone().unbind();
    let py_err: Mutex<Option<PyErr>> = Mutex::new(None);
    let res = py.detach(|| {
        so_stats::sobol_sensitivity_indices(
            |pt| {
                Python::attach(|py_inner| {
                    let arr = PyArray1::from_slice(py_inner, pt);
                    match func_py
                        .bind(py_inner)
                        .call1((arr,))
                        .and_then(|v| v.extract::<f64>())
                    {
                        Ok(val) => val,
                        Err(e) => {
                            if let Ok(mut guard) = py_err.lock()
                                && guard.is_none()
                            {
                                *guard = Some(e);
                            }
                            f64::NAN
                        }
                    }
                })
            },
            &lo,
            &hi,
            pow2,
            n_boot,
            alpha,
            seed,
        )
    });
    if let Ok(mut guard) = py_err.lock()
        && let Some(err) = guard.take()
    {
        return Err(err);
    }
    let inner = res.map_err(so_err_to_py)?;
    Ok(PySobolIndicesResult { inner })
}

// ---- Applied Statistics Expansion ----

fn parse_barnard_statistic(name: &str) -> PyResult<BarnardStatistic> {
    match name.to_ascii_lowercase().as_str() {
        "score" | "pooled" => Ok(BarnardStatistic::Score),
        "wald" | "unpooled" => Ok(BarnardStatistic::Wald),
        other => Err(PyValueError::new_err(format!(
            "invalid Barnard statistic `{other}` (expected 'score' or 'wald')"
        ))),
    }
}

fn barnard_stat_label(kind: BarnardStatistic) -> &'static str {
    match kind {
        BarnardStatistic::Score => "score",
        BarnardStatistic::Wald => "wald",
    }
}

const BARNARD_RESULT_KEYS: &[&str] = &[
    "statistic",
    "p_value",
    "nuisance_param",
    "alternative",
    "statistic_kind",
];

/// Frozen Barnard's exact unconditional 2x2 test result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "BarnardResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyBarnardResult {
    inner: BarnardResult,
}

impl PyReadonlyMapping for PyBarnardResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(BARNARD_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("nuisance_param", self.inner.nuisance_param)?;
        out.set_item("alternative", alternative_label(self.inner.alternative))?;
        out.set_item(
            "statistic_kind",
            barnard_stat_label(self.inner.statistic_kind),
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyBarnardResult {
    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn nuisance_param(&self) -> f64 {
        self.inner.nuisance_param
    }

    #[getter]
    fn alternative(&self) -> &'static str {
        alternative_label(self.inner.alternative)
    }

    #[getter]
    fn statistic_kind(&self) -> &'static str {
        barnard_stat_label(self.inner.statistic_kind)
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
            "BarnardResult(statistic={:.6}, p_value={:.4e})",
            self.inner.statistic, self.inner.p_value
        )
    }
}

/// Barnard's (1945) exact unconditional 2x2 test (`score` or `wald`).
#[pyfunction]
#[pyo3(signature = (table, alternative = "two-sided", statistic = "score"))]
fn barnard_exact_2x2(
    py: Python<'_>,
    table: &Bound<'_, PyAny>,
    alternative: &str,
    statistic: &str,
) -> PyResult<PyBarnardResult> {
    let tab = extract_2x2_u64(table)?;
    let alt = parse_alternative(alternative)?;
    let st = parse_barnard_statistic(statistic)?;
    let inner = py
        .detach(|| so_stats::barnard_exact_2x2(tab, alt, st))
        .map_err(so_err_to_py)?;
    Ok(PyBarnardResult { inner })
}

const BOSCHLOO_RESULT_KEYS: &[&str] =
    &["fisher_p_value", "p_value", "nuisance_param", "alternative"];

/// Frozen Boschloo's exact unconditional 2x2 test result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "BoschlooResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyBoschlooResult {
    inner: BoschlooResult,
}

impl PyReadonlyMapping for PyBoschlooResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(BOSCHLOO_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("fisher_p_value", self.inner.fisher_p_value)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("nuisance_param", self.inner.nuisance_param)?;
        out.set_item("alternative", alternative_label(self.inner.alternative))?;
        Ok(out)
    }
}

#[pymethods]
impl PyBoschlooResult {
    #[getter]
    fn fisher_p_value(&self) -> f64 {
        self.inner.fisher_p_value
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn nuisance_param(&self) -> f64 {
        self.inner.nuisance_param
    }

    #[getter]
    fn alternative(&self) -> &'static str {
        alternative_label(self.inner.alternative)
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
            "BoschlooResult(fisher_p_value={:.4e}, p_value={:.4e})",
            self.inner.fisher_p_value, self.inner.p_value
        )
    }
}

/// Boschloo's (1970) exact unconditional 2x2 test uniformly more powerful than Fisher's exact.
#[pyfunction]
#[pyo3(signature = (table, alternative = "two-sided"))]
fn boschloo_exact_2x2(
    py: Python<'_>,
    table: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyBoschlooResult> {
    let tab = extract_2x2_u64(table)?;
    let alt = parse_alternative(alternative)?;
    let inner = py
        .detach(|| so_stats::boschloo_exact_2x2(tab, alt))
        .map_err(so_err_to_py)?;
    Ok(PyBoschlooResult { inner })
}

/// Jonckheere-Terpstra ordered-alternative nonparametric rank test across `k >= 2` groups.
#[pyfunction]
#[pyo3(signature = (groups, alternative = "two-sided"))]
fn jonckheere_terpstra_test(
    py: Python<'_>,
    groups: &Bound<'_, PyAny>,
    alternative: &str,
) -> PyResult<PyHypothesisTestResult> {
    let g_arrs = extract_groups(groups)?;
    let mut slices = Vec::with_capacity(g_arrs.len());
    for g in &g_arrs {
        slices.push(g.as_slice()?);
    }
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::jonckheere_terpstra_test(&slices, alt))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Page's L trend test for ordered repeated-measures blocks (`n_blocks x k_treatments`).
#[pyfunction]
fn page_trend_test(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let mh = Array2F64::extract(data)?;
    let mr = mh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::page_trend_test(mr))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// One-sample Two One-Sided Tests (TOST) for mean equivalence within `[low, high]`.
#[pyfunction]
fn tost_1samp(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] low: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] high: f64,
) -> PyResult<PyTostResult> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::tost_1samp(xs, low, high))
        .map_err(so_err_to_py)?;
    Ok(PyTostResult::from_dict(tost_result_to_dict(py, res)?))
}

/// Paired-sample Two One-Sided Tests (TOST) for mean difference equivalence within `[low, high]`.
#[pyfunction]
fn tost_paired(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] low: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] high: f64,
) -> PyResult<PyTostResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::tost_paired(xs, ys, low, high))
        .map_err(so_err_to_py)?;
    Ok(PyTostResult::from_dict(tost_result_to_dict(py, res)?))
}

/// Two-proportion Two One-Sided Tests (TOST) for proportion difference equivalence within `[low, high]`.
#[pyfunction]
#[allow(
    clippy::too_many_arguments,
    reason = "matches so_stats::tost_two_proportions signature directly"
)]
fn tost_two_proportions(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] count1: u64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] n1: u64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] count2: u64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] n2: u64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] low: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] high: f64,
) -> PyResult<PyTostResult> {
    let res = py
        .detach(|| so_stats::tost_two_proportions(count1, n1, count2, n2, low, high))
        .map_err(so_err_to_py)?;
    Ok(PyTostResult::from_dict(tost_result_to_dict(py, res)?))
}

/// Fisher-z Two One-Sided Tests (TOST) for correlation equivalence within `[low, high]`.
#[pyfunction]
fn tost_correlation(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] r: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] low: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] high: f64,
) -> PyResult<PyTostResult> {
    let res = py
        .detach(|| so_stats::tost_correlation(r, n, low, high))
        .map_err(so_err_to_py)?;
    Ok(PyTostResult::from_dict(tost_result_to_dict(py, res)?))
}

/// Exact noncentral-t power of a one-sample t-test.
#[pyfunction]
#[pyo3(signature = (n, d, alpha = 0.05, alternative = "two-sided"))]
fn power_one_sample_mean(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] d: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    alternative: &str,
) -> PyResult<f64> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::power_one_sample_mean(n, d, alpha, alt))
        .map_err(so_err_to_py)
}

/// Exact noncentral-t power of a paired t-test.
#[pyfunction]
#[pyo3(signature = (n, d, alpha = 0.05, alternative = "two-sided"))]
fn power_paired_mean(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] d: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    alternative: &str,
) -> PyResult<f64> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::power_paired_mean(n, d, alpha, alt))
        .map_err(so_err_to_py)
}

/// Exact noncentral-F power of a balanced `k`-group one-way ANOVA test.
#[pyfunction]
#[pyo3(signature = (k, n_per_group, f, alpha = 0.05))]
fn power_anova_oneway(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_per_group: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] f: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<f64> {
    py.detach(|| so_stats::power_anova_oneway(k, n_per_group, f, alpha))
        .map_err(so_err_to_py)
}

/// Exact noncentral chi-squared power of a goodness-of-fit / contingency test.
#[pyfunction]
#[pyo3(signature = (n, df, w, alpha = 0.05))]
fn power_chi2_gof(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] df: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] w: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<f64> {
    py.detach(|| so_stats::power_chi2_gof(n, df, w, alpha))
        .map_err(so_err_to_py)
}

/// Exact power of a Pearson correlation test matching R `pwr::pwr.r.test`.
#[pyfunction]
#[pyo3(signature = (n, r, alpha = 0.05, alternative = "two-sided"))]
fn power_correlation(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] r: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    alternative: &str,
) -> PyResult<f64> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::power_correlation(n, r, alpha, alt))
        .map_err(so_err_to_py)
}

/// Minimum sample size for a one-sample t-test to achieve `power`.
#[pyfunction]
#[pyo3(signature = (d, alpha = 0.05, power = 0.8, alternative = "two-sided"))]
fn sample_size_one_sample_mean(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] d: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] power: f64,
    alternative: &str,
) -> PyResult<usize> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::sample_size_one_sample_mean(d, alpha, power, alt))
        .map_err(so_err_to_py)
}

/// Minimum number of pairs for a paired t-test to achieve `power`.
#[pyfunction]
#[pyo3(signature = (d, alpha = 0.05, power = 0.8, alternative = "two-sided"))]
fn sample_size_paired_mean(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] d: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] power: f64,
    alternative: &str,
) -> PyResult<usize> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::sample_size_paired_mean(d, alpha, power, alt))
        .map_err(so_err_to_py)
}

/// Minimum per-group sample size for a balanced `k`-group one-way ANOVA test to achieve `power`.
#[pyfunction]
#[pyo3(signature = (k, f, alpha = 0.05, power = 0.8))]
fn sample_size_anova_oneway(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] f: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] power: f64,
) -> PyResult<usize> {
    py.detach(|| so_stats::sample_size_anova_oneway(k, f, alpha, power))
        .map_err(so_err_to_py)
}

/// Minimum total sample size for a chi-squared test (`df`, Cohen's `w`) to achieve `power`.
#[pyfunction]
#[pyo3(signature = (df, w, alpha = 0.05, power = 0.8))]
fn sample_size_chi2_gof(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] df: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] w: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] power: f64,
) -> PyResult<usize> {
    py.detach(|| so_stats::sample_size_chi2_gof(df, w, alpha, power))
        .map_err(so_err_to_py)
}

/// Minimum sample size for a Pearson correlation test to achieve `power`.
#[pyfunction]
#[pyo3(signature = (r, alpha = 0.05, power = 0.8, alternative = "two-sided"))]
fn sample_size_correlation(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] r: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] power: f64,
    alternative: &str,
) -> PyResult<usize> {
    let alt = parse_alternative(alternative)?;
    py.detach(|| so_stats::sample_size_correlation(r, alpha, power, alt))
        .map_err(so_err_to_py)
}

fn parse_icc_type(name: &str) -> PyResult<IccType> {
    match name.to_ascii_lowercase().as_str() {
        "icc11" | "icc1" | "1,1" | "icc(1,1)" => Ok(IccType::Icc11),
        "icc1k" | "1,k" | "icc(1,k)" => Ok(IccType::Icc1k),
        "icc21" | "icc2" | "2,1" | "icc(2,1)" | "a,1" => Ok(IccType::Icc21),
        "icc2k" | "2,k" | "icc(2,k)" | "a,k" => Ok(IccType::Icc2k),
        "icc31" | "icc3" | "3,1" | "icc(3,1)" | "c,1" => Ok(IccType::Icc31),
        "icc3k" | "3,k" | "icc(3,k)" | "c,k" => Ok(IccType::Icc3k),
        other => Err(PyValueError::new_err(format!(
            "invalid icc_type `{other}` (expected 'icc11', 'icc1k', 'icc21', 'icc2k', 'icc31', or 'icc3k')"
        ))),
    }
}

fn icc_type_label(t: IccType) -> &'static str {
    match t {
        IccType::Icc11 => "icc11",
        IccType::Icc1k => "icc1k",
        IccType::Icc21 => "icc21",
        IccType::Icc2k => "icc2k",
        IccType::Icc31 => "icc31",
        IccType::Icc3k => "icc3k",
    }
}

const ICC_RESULT_KEYS: &[&str] = &[
    "icc_type",
    "icc",
    "f_stat",
    "df1",
    "df2",
    "p_value",
    "conf_int",
    "n_subjects",
    "n_raters",
];

/// Frozen Intraclass Correlation Coefficient (ICC) result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "IccResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyIccResult {
    inner: IccResult,
}

impl PyReadonlyMapping for PyIccResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ICC_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("icc_type", icc_type_label(self.inner.icc_type))?;
        out.set_item("icc", self.inner.icc)?;
        out.set_item("f_stat", self.inner.f_stat)?;
        out.set_item("df1", self.inner.df1)?;
        out.set_item("df2", self.inner.df2)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        out.set_item("n_subjects", self.inner.n_subjects)?;
        out.set_item("n_raters", self.inner.n_raters)?;
        Ok(out)
    }
}

#[pymethods]
impl PyIccResult {
    #[getter]
    fn icc_type(&self) -> &'static str {
        icc_type_label(self.inner.icc_type)
    }

    #[getter]
    fn icc(&self) -> f64 {
        self.inner.icc
    }

    #[getter]
    fn f_stat(&self) -> f64 {
        self.inner.f_stat
    }

    #[getter]
    fn df1(&self) -> f64 {
        self.inner.df1
    }

    #[getter]
    fn df2(&self) -> f64 {
        self.inner.df2
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
    }

    #[getter]
    fn n_subjects(&self) -> usize {
        self.inner.n_subjects
    }

    #[getter]
    fn n_raters(&self) -> usize {
        self.inner.n_raters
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
            "IccResult(icc_type='{}', icc={:.6}, p_value={:.4e})",
            icc_type_label(self.inner.icc_type),
            self.inner.icc,
            self.inner.p_value
        )
    }
}

/// Intraclass Correlation Coefficient (`icc11`, `icc1k`, `icc21`, `icc2k`, `icc31`, `icc3k`).
#[pyfunction]
#[pyo3(signature = (ratings, icc_type = "icc21", alpha = 0.05))]
fn icc(
    py: Python<'_>,
    ratings: &Bound<'_, PyAny>,
    icc_type: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyIccResult> {
    let rh = Array2F64::extract(ratings)?;
    let rr = rh.as_mat_ref()?;
    let it = parse_icc_type(icc_type)?;
    let inner = py
        .detach(|| so_stats::icc(rr, it, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyIccResult { inner })
}

const CRONBACH_ALPHA_KEYS: &[&str] = &["alpha", "conf_int", "n_obs", "n_items"];

/// Frozen Cronbach's alpha reliability result handle with Feldt confidence interval.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "CronbachAlphaResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyCronbachAlphaResult {
    inner: CronbachAlphaResult,
}

impl PyReadonlyMapping for PyCronbachAlphaResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CRONBACH_ALPHA_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_items", self.inner.n_items)?;
        Ok(out)
    }
}

#[pymethods]
impl PyCronbachAlphaResult {
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_items(&self) -> usize {
        self.inner.n_items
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
            "CronbachAlphaResult(alpha={:.6}, n_obs={}, n_items={})",
            self.inner.alpha, self.inner.n_obs, self.inner.n_items
        )
    }
}

/// Cronbach's alpha internal consistency reliability with exact Feldt confidence interval.
#[pyfunction]
#[pyo3(signature = (items, sig_level = 0.05))]
fn cronbach_alpha(
    py: Python<'_>,
    items: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] sig_level: f64,
) -> PyResult<PyCronbachAlphaResult> {
    let ih = Array2F64::extract(items)?;
    let ir = ih.as_mat_ref()?;
    let inner = py
        .detach(|| so_stats::cronbach_alpha(ir, sig_level))
        .map_err(so_err_to_py)?;
    Ok(PyCronbachAlphaResult { inner })
}

fn parse_krippendorff_scale(name: &str) -> PyResult<KrippendorffScale> {
    match name.to_ascii_lowercase().as_str() {
        "nominal" => Ok(KrippendorffScale::Nominal),
        "ordinal" => Ok(KrippendorffScale::Ordinal),
        "interval" => Ok(KrippendorffScale::Interval),
        "ratio" => Ok(KrippendorffScale::Ratio),
        other => Err(PyValueError::new_err(format!(
            "invalid Krippendorff scale `{other}` (expected 'nominal', 'ordinal', 'interval', or 'ratio')"
        ))),
    }
}

fn krippendorff_scale_label(s: KrippendorffScale) -> &'static str {
    match s {
        KrippendorffScale::Nominal => "nominal",
        KrippendorffScale::Ordinal => "ordinal",
        KrippendorffScale::Interval => "interval",
        KrippendorffScale::Ratio => "ratio",
    }
}

const KRIPPENDORFF_ALPHA_KEYS: &[&str] = &[
    "alpha",
    "observed_disagreement",
    "expected_disagreement",
    "n_pairable_units",
    "n_pairable_values",
    "scale",
];

/// Frozen Krippendorff's alpha inter-rater reliability result handle.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "KrippendorffAlphaResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyKrippendorffAlphaResult {
    inner: KrippendorffAlphaResult,
}

impl PyReadonlyMapping for PyKrippendorffAlphaResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(KRIPPENDORFF_ALPHA_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("observed_disagreement", self.inner.observed_disagreement)?;
        out.set_item("expected_disagreement", self.inner.expected_disagreement)?;
        out.set_item("n_pairable_units", self.inner.n_pairable_units)?;
        out.set_item("n_pairable_values", self.inner.n_pairable_values)?;
        out.set_item("scale", krippendorff_scale_label(self.inner.scale))?;
        Ok(out)
    }
}

#[pymethods]
impl PyKrippendorffAlphaResult {
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn observed_disagreement(&self) -> f64 {
        self.inner.observed_disagreement
    }

    #[getter]
    fn expected_disagreement(&self) -> f64 {
        self.inner.expected_disagreement
    }

    #[getter]
    fn n_pairable_units(&self) -> usize {
        self.inner.n_pairable_units
    }

    #[getter]
    fn n_pairable_values(&self) -> usize {
        self.inner.n_pairable_values
    }

    #[getter]
    fn scale(&self) -> &'static str {
        krippendorff_scale_label(self.inner.scale)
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
            "KrippendorffAlphaResult(alpha={:.6}, scale='{}')",
            self.inner.alpha,
            krippendorff_scale_label(self.inner.scale)
        )
    }
}

/// Krippendorff's alpha reliability on a `coders x units` matrix (`NaN` = missing).
#[pyfunction]
#[pyo3(signature = (data, scale = "nominal"))]
fn krippendorff_alpha(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    scale: &str,
) -> PyResult<PyKrippendorffAlphaResult> {
    let dh = Array2F64::extract(data)?;
    let dr = dh.as_mat_ref()?;
    let sc = parse_krippendorff_scale(scale)?;
    let inner = py
        .detach(|| so_stats::krippendorff_alpha(dr, sc))
        .map_err(so_err_to_py)?;
    Ok(PyKrippendorffAlphaResult { inner })
}

const RM_ANOVA_KEYS: &[&str] = &[
    "f_stat",
    "df_num",
    "df_den",
    "p_value",
    "partial_eta_sq",
    "ss_treatment",
    "ss_subject",
    "ss_error",
    "ms_treatment",
    "ms_error",
    "mauchly_w",
    "mauchly_chi2",
    "mauchly_df",
    "mauchly_p_value",
    "epsilon_gg",
    "p_value_gg",
    "epsilon_hf",
    "p_value_hf",
    "n_subjects",
    "n_conditions",
];

/// Frozen repeated-measures one-way ANOVA result handle (with Mauchly sphericity & GG/HF corrections).
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "RmAnovaResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyRmAnovaResult {
    inner: RmAnovaResult,
}

impl PyReadonlyMapping for PyRmAnovaResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(RM_ANOVA_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("f_stat", self.inner.f_stat)?;
        out.set_item("df_num", self.inner.df_num)?;
        out.set_item("df_den", self.inner.df_den)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("partial_eta_sq", self.inner.partial_eta_sq)?;
        out.set_item("ss_treatment", self.inner.ss_treatment)?;
        out.set_item("ss_subject", self.inner.ss_subject)?;
        out.set_item("ss_error", self.inner.ss_error)?;
        out.set_item("ms_treatment", self.inner.ms_treatment)?;
        out.set_item("ms_error", self.inner.ms_error)?;
        out.set_item("mauchly_w", self.inner.mauchly_w)?;
        out.set_item("mauchly_chi2", self.inner.mauchly_chi2)?;
        out.set_item("mauchly_df", self.inner.mauchly_df)?;
        out.set_item("mauchly_p_value", self.inner.mauchly_p_value)?;
        out.set_item("epsilon_gg", self.inner.epsilon_gg)?;
        out.set_item("p_value_gg", self.inner.p_value_gg)?;
        out.set_item("epsilon_hf", self.inner.epsilon_hf)?;
        out.set_item("p_value_hf", self.inner.p_value_hf)?;
        out.set_item("n_subjects", self.inner.n_subjects)?;
        out.set_item("n_conditions", self.inner.n_conditions)?;
        Ok(out)
    }
}

#[pymethods]
impl PyRmAnovaResult {
    #[getter]
    fn f_stat(&self) -> f64 {
        self.inner.f_stat
    }

    #[getter]
    fn df_num(&self) -> f64 {
        self.inner.df_num
    }

    #[getter]
    fn df_den(&self) -> f64 {
        self.inner.df_den
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn partial_eta_sq(&self) -> f64 {
        self.inner.partial_eta_sq
    }

    #[getter]
    fn ss_treatment(&self) -> f64 {
        self.inner.ss_treatment
    }

    #[getter]
    fn ss_subject(&self) -> f64 {
        self.inner.ss_subject
    }

    #[getter]
    fn ss_error(&self) -> f64 {
        self.inner.ss_error
    }

    #[getter]
    fn ms_treatment(&self) -> f64 {
        self.inner.ms_treatment
    }

    #[getter]
    fn ms_error(&self) -> f64 {
        self.inner.ms_error
    }

    #[getter]
    fn mauchly_w(&self) -> Option<f64> {
        self.inner.mauchly_w
    }

    #[getter]
    fn mauchly_chi2(&self) -> Option<f64> {
        self.inner.mauchly_chi2
    }

    #[getter]
    fn mauchly_df(&self) -> Option<f64> {
        self.inner.mauchly_df
    }

    #[getter]
    fn mauchly_p_value(&self) -> Option<f64> {
        self.inner.mauchly_p_value
    }

    #[getter]
    fn epsilon_gg(&self) -> f64 {
        self.inner.epsilon_gg
    }

    #[getter]
    fn p_value_gg(&self) -> f64 {
        self.inner.p_value_gg
    }

    #[getter]
    fn epsilon_hf(&self) -> f64 {
        self.inner.epsilon_hf
    }

    #[getter]
    fn p_value_hf(&self) -> f64 {
        self.inner.p_value_hf
    }

    #[getter]
    fn n_subjects(&self) -> usize {
        self.inner.n_subjects
    }

    #[getter]
    fn n_conditions(&self) -> usize {
        self.inner.n_conditions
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
            "RmAnovaResult(f_stat={:.4}, p_value={:.4e}, epsilon_gg={:.4})",
            self.inner.f_stat, self.inner.p_value, self.inner.epsilon_gg
        )
    }
}

/// Repeated-measures one-way ANOVA on an `n_subjects x n_conditions` matrix.
#[pyfunction]
fn rm_anova(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<PyRmAnovaResult> {
    let dh = Array2F64::extract(data)?;
    let dr = dh.as_mat_ref()?;
    let inner = py.detach(|| so_stats::rm_anova(dr)).map_err(so_err_to_py)?;
    Ok(PyRmAnovaResult { inner })
}

fn parse_oaxaca_reference(name: &str) -> PyResult<OaxacaReference> {
    match name.to_ascii_lowercase().as_str() {
        "group_a" | "group-a" | "a" => Ok(OaxacaReference::GroupA),
        "group_b" | "group-b" | "b" => Ok(OaxacaReference::GroupB),
        "reimers" => Ok(OaxacaReference::Reimers),
        "cotton" => Ok(OaxacaReference::Cotton),
        "neumark_pooled" | "neumark-pooled" | "neumark" | "pooled" => {
            Ok(OaxacaReference::NeumarkPooled)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid Oaxaca reference `{other}` (expected 'group_a', 'group_b', 'reimers', 'cotton', or 'neumark_pooled')"
        ))),
    }
}

fn parse_oaxaca_fold(fold: &str, reference: &str) -> PyResult<OaxacaFold> {
    match fold.to_ascii_lowercase().as_str() {
        "two_fold" | "two-fold" | "2fold" | "twofold" => {
            Ok(OaxacaFold::TwoFold(parse_oaxaca_reference(reference)?))
        }
        "three_fold" | "three-fold" | "3fold" | "threefold" => Ok(OaxacaFold::ThreeFold),
        other => Err(PyValueError::new_err(format!(
            "invalid Oaxaca fold `{other}` (expected 'two_fold' or 'three_fold')"
        ))),
    }
}

fn parse_oaxaca_vcov(name: &str) -> PyResult<OaxacaVcov> {
    match name.to_ascii_lowercase().as_str() {
        "homoskedastic" | "ols" | "classic" => Ok(OaxacaVcov::Homoskedastic),
        "hc1" | "robust" => Ok(OaxacaVcov::Hc1),
        other => Err(PyValueError::new_err(format!(
            "invalid Oaxaca vcov `{other}` (expected 'homoskedastic' or 'hc1')"
        ))),
    }
}

fn oaxaca_comp_to_dict<'py>(
    py: Python<'py>,
    comp: &OaxacaComponent,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("estimate", comp.estimate)?;
    d.set_item("std_error", comp.std_error)?;
    d.set_item("z_stat", comp.z_stat)?;
    d.set_item("p_value", comp.p_value)?;
    d.set_item("conf_int", conf_int_to_dict(py, comp.conf_int)?)?;
    Ok(d)
}

fn oaxaca_comp_vec_to_pylist<'py>(
    py: Python<'py>,
    comps: &[OaxacaComponent],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for c in comps {
        list.append(oaxaca_comp_to_dict(py, c)?)?;
    }
    Ok(list)
}

const OAXACA_RESULT_KEYS: &[&str] = &[
    "mean_a",
    "mean_b",
    "total_gap",
    "gap_se",
    "explained",
    "unexplained",
    "interaction",
    "detailed_explained",
    "detailed_unexplained",
    "detailed_interaction",
    "beta_a",
    "beta_b",
    "beta_ref",
    "n_a",
    "n_b",
    "alpha",
];

/// Frozen Oaxaca-Blinder decomposition result handle with Jann (2008) analytical SEs.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "OaxacaResult",
    module = "statoxide.stats"
)]
#[derive(Clone)]
struct PyOaxacaResult {
    inner: OaxacaResult,
}

impl PyReadonlyMapping for PyOaxacaResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(OAXACA_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("mean_a", self.inner.mean_a)?;
        out.set_item("mean_b", self.inner.mean_b)?;
        out.set_item("total_gap", self.inner.total_gap)?;
        out.set_item("gap_se", self.inner.gap_se)?;
        out.set_item("explained", oaxaca_comp_to_dict(py, &self.inner.explained)?)?;
        out.set_item(
            "unexplained",
            oaxaca_comp_to_dict(py, &self.inner.unexplained)?,
        )?;
        match &self.inner.interaction {
            Some(c) => out.set_item("interaction", oaxaca_comp_to_dict(py, c)?)?,
            None => out.set_item("interaction", py.None())?,
        }
        out.set_item(
            "detailed_explained",
            oaxaca_comp_vec_to_pylist(py, &self.inner.detailed_explained)?,
        )?;
        out.set_item(
            "detailed_unexplained",
            oaxaca_comp_vec_to_pylist(py, &self.inner.detailed_unexplained)?,
        )?;
        match &self.inner.detailed_interaction {
            Some(v) => out.set_item("detailed_interaction", oaxaca_comp_vec_to_pylist(py, v)?)?,
            None => out.set_item("detailed_interaction", py.None())?,
        }
        out.set_item("beta_a", vec_f64_to_pyarray1(py, self.inner.beta_a.clone()))?;
        out.set_item("beta_b", vec_f64_to_pyarray1(py, self.inner.beta_b.clone()))?;
        out.set_item(
            "beta_ref",
            vec_f64_to_pyarray1(py, self.inner.beta_ref.clone()),
        )?;
        out.set_item("n_a", self.inner.n_a)?;
        out.set_item("n_b", self.inner.n_b)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

#[pymethods]
impl PyOaxacaResult {
    #[getter]
    fn mean_a(&self) -> f64 {
        self.inner.mean_a
    }

    #[getter]
    fn mean_b(&self) -> f64 {
        self.inner.mean_b
    }

    #[getter]
    fn total_gap(&self) -> f64 {
        self.inner.total_gap
    }

    #[getter]
    fn gap_se(&self) -> f64 {
        self.inner.gap_se
    }

    #[getter]
    fn explained<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        oaxaca_comp_to_dict(py, &self.inner.explained)
    }

    #[getter]
    fn unexplained<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        oaxaca_comp_to_dict(py, &self.inner.unexplained)
    }

    #[getter]
    fn interaction<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.interaction {
            Some(c) => Ok(Some(oaxaca_comp_to_dict(py, c)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn detailed_explained<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        oaxaca_comp_vec_to_pylist(py, &self.inner.detailed_explained)
    }

    #[getter]
    fn detailed_unexplained<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        oaxaca_comp_vec_to_pylist(py, &self.inner.detailed_unexplained)
    }

    #[getter]
    fn detailed_interaction<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        match &self.inner.detailed_interaction {
            Some(v) => Ok(Some(oaxaca_comp_vec_to_pylist(py, v)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn beta_a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta_a.clone())
    }

    #[getter]
    fn beta_b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta_b.clone())
    }

    #[getter]
    fn beta_ref<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta_ref.clone())
    }

    #[getter]
    fn n_a(&self) -> usize {
        self.inner.n_a
    }

    #[getter]
    fn n_b(&self) -> usize {
        self.inner.n_b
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
            "OaxacaResult(total_gap={:.6}, explained={:.6}, unexplained={:.6})",
            self.inner.total_gap, self.inner.explained.estimate, self.inner.unexplained.estimate
        )
    }
}

/// Oaxaca-Blinder two-fold or three-fold mean outcome decomposition with Jann (2008) analytical SEs.
#[pyfunction]
#[pyo3(signature = (x_a, y_a, x_b, y_b, fold = "two_fold", reference = "neumark_pooled", vcov = "hc1", alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Oaxaca-Blinder two-group design and decomposition options"
)]
fn oaxaca_blinder(
    py: Python<'_>,
    x_a: &Bound<'_, PyAny>,
    y_a: &Bound<'_, PyAny>,
    x_b: &Bound<'_, PyAny>,
    y_b: &Bound<'_, PyAny>,
    fold: &str,
    reference: &str,
    vcov: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyOaxacaResult> {
    let xah = Array2F64::extract(x_a)?;
    let yah = Array1F64::extract(y_a)?;
    let xbh = Array2F64::extract(x_b)?;
    let ybh = Array1F64::extract(y_b)?;
    let xar = xah.as_mat_ref()?;
    let yas = yah.as_slice()?;
    let xbr = xbh.as_mat_ref()?;
    let ybs = ybh.as_slice()?;
    let f = parse_oaxaca_fold(fold, reference)?;
    let v = parse_oaxaca_vcov(vcov)?;
    let inner = py
        .detach(|| so_stats::oaxaca_blinder(xar, yas, xbr, ybs, f, v, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyOaxacaResult { inner })
}

/// Sample circular mean direction in `(-pi, pi]` for angles in radians.
#[pyfunction]
fn circular_mean(py: Python<'_>, angles: &Bound<'_, PyAny>) -> PyResult<f64> {
    let ah = Array1F64::extract(angles)?;
    let s = ah.as_slice()?;
    py.detach(|| so_stats::circular_mean(s))
        .map_err(so_err_to_py)
}

/// Mean resultant length $\bar{R} \in [0, 1]$ for circular angles in radians.
#[pyfunction]
fn circular_resultant_length(py: Python<'_>, angles: &Bound<'_, PyAny>) -> PyResult<f64> {
    let ah = Array1F64::extract(angles)?;
    let s = ah.as_slice()?;
    py.detach(|| so_stats::circular_resultant_length(s))
        .map_err(so_err_to_py)
}

/// Rayleigh's test of circular uniformity against a unimodal alternative.
#[pyfunction]
fn rayleigh_test(py: Python<'_>, angles: &Bound<'_, PyAny>) -> PyResult<PyHypothesisTestResult> {
    let ah = Array1F64::extract(angles)?;
    let s = ah.as_slice()?;
    let res = py
        .detach(|| so_stats::rayleigh_test(s))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Watson-Williams F-test comparing mean directions across `k >= 2` circular samples.
#[pyfunction]
fn watson_williams_test(
    py: Python<'_>,
    groups: &Bound<'_, PyAny>,
) -> PyResult<PyHypothesisTestResult> {
    let g_arrs = extract_groups(groups)?;
    let mut slices = Vec::with_capacity(g_arrs.len());
    for g in &g_arrs {
        slices.push(g.as_slice()?);
    }
    let res = py
        .detach(|| so_stats::watson_williams_test(&slices))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

// ============================================================================
// Track 4 Slice 4C: ROC/DeLong, Meta-Analysis Ext/NMA, DoE, SPC & OT
// ============================================================================

/// Extract binary `{0, 1}` labels as `Vec<u8>`, accepting `uint8`, `bool`, integer, or 0/1 float arrays.
fn extract_binary_labels_u8(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u8>> {
    reject_numpy_masked(obj, name)?;
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a 1D sequence of binary 0/1 or bool labels, not str/bytes"
        )));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            if v > 1 {
                return Err(PyValueError::new_err(format!(
                    "`{name}` entries must be 0 or 1, got {v}"
                )));
            }
            out.push(v);
        }
        return Ok(out);
    }
    let bools = extract_bool_vec(obj)?;
    Ok(bools.into_iter().map(u8::from).collect())
}

/// Extract a 2-tuple `(lo, hi)` of floats while rejecting booleans.
fn extract_f64_pair_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<(f64, f64)> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a 2-tuple of floats, not str/bytes"
        )));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err(format!("`{name}` must be a 2-tuple of floats")))?;
    let mut vals = Vec::with_capacity(2);
    for item in iter {
        let elem = item?;
        vals.push(extract_f64_no_bool_py(&elem)?);
    }
    if vals.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "`{name}` must contain exactly 2 floats, got {}",
            vals.len()
        )));
    }
    Ok((vals[0], vals[1]))
}

/// Extract a 1D `Vec<u64>` while strictly rejecting scalars, `bool`, and negative integers.
fn extract_u64_vec_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    reject_numpy_masked(obj, name)?;
    if is_py_or_np_bool(obj)
        || obj.extract::<PyReadonlyArray1<'_, bool>>().is_ok()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
    {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a 1D sequence of non-negative integers"
        )));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, u64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let mut out = Vec::with_capacity(arr.len());
        for &v in arr.as_array() {
            let u = u64::try_from(v).map_err(|_| {
                PyValueError::new_err(format!("`{name}` requires non-negative integers, got {v}"))
            })?;
            out.push(u);
        }
        return Ok(out);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "`{name}` must be a 1D sequence of non-negative integers"
        ))
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        out.push(extract_u64_no_bool_py(&elem)?);
    }
    Ok(out)
}

/// PyO3 `from_py_with` extractor for `u32` rejecting `bool`.
fn extract_u32_no_bool_py(obj: &Bound<'_, PyAny>) -> PyResult<u32> {
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(
            "expected a non-negative integer, not bool",
        ));
    }
    obj.extract::<u32>()
}

fn meta_analysis_to_dict<'py>(
    py: Python<'py>,
    res: &MetaAnalysisResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("effect", res.effect)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    out.set_item("tau2", res.tau2)?;
    out.set_item("q_stat", res.q_stat)?;
    out.set_item("q_df", res.q_df)?;
    out.set_item("q_p_value", res.q_p_value)?;
    out.set_item("i2", res.i2)?;
    out.set_item("h2", res.h2)?;
    out.set_item("weights", vec_f64_to_pyarray1(py, res.weights.clone()))?;
    out.set_item("method", meta_method_name(res.method))?;
    Ok(out)
}

// ----------------------------------------------------------------------------
// 12A. ROC / DeLong / Partial AUC / PRC / Optimal Cutoffs / NRI-IDI
// ----------------------------------------------------------------------------

fn parse_roc_direction(name: &str) -> PyResult<RocDirection> {
    match name.to_ascii_lowercase().as_str() {
        "controls_lt_cases" | "controls-lt-cases" | "controls<cases" | "<" | "lt" | "ascending" => {
            Ok(RocDirection::ControlsLtCases)
        }
        "controls_gt_cases" | "controls-gt-cases" | "controls>cases" | ">" | "gt"
        | "descending" => Ok(RocDirection::ControlsGtCases),
        "auto" => Ok(RocDirection::Auto),
        other => Err(PyValueError::new_err(format!(
            "invalid ROC direction `{other}` (expected 'controls_lt_cases', 'controls_gt_cases', or 'auto')"
        ))),
    }
}

fn roc_direction_label(dir: RocDirection) -> &'static str {
    match dir {
        RocDirection::ControlsLtCases => "controls_lt_cases",
        RocDirection::ControlsGtCases => "controls_gt_cases",
        RocDirection::Auto => "auto",
    }
}

fn parse_auc_ci_method(name: &str) -> PyResult<AucCiMethod> {
    match name.to_ascii_lowercase().as_str() {
        "delong" | "de_long" | "de-long" | "wald" => Ok(AucCiMethod::DeLong),
        "logit" => Ok(AucCiMethod::Logit),
        other => Err(PyValueError::new_err(format!(
            "invalid AUC CI method `{other}` (expected 'delong' or 'logit')"
        ))),
    }
}

fn auc_ci_method_label(method: AucCiMethod) -> &'static str {
    match method {
        AucCiMethod::DeLong => "delong",
        AucCiMethod::Logit => "logit",
    }
}

fn parse_partial_auc_focus(name: &str) -> PyResult<PartialAucFocus> {
    match name.to_ascii_lowercase().as_str() {
        "fpr" | "1-specificity" => Ok(PartialAucFocus::Fpr),
        "specificity" | "spec" => Ok(PartialAucFocus::Specificity),
        "sensitivity" | "sens" | "tpr" => Ok(PartialAucFocus::Sensitivity),
        other => Err(PyValueError::new_err(format!(
            "invalid partial AUC focus `{other}` (expected 'fpr', 'specificity', or 'sensitivity')"
        ))),
    }
}

fn partial_auc_focus_label(focus: PartialAucFocus) -> &'static str {
    match focus {
        PartialAucFocus::Fpr => "fpr",
        PartialAucFocus::Specificity => "specificity",
        PartialAucFocus::Sensitivity => "sensitivity",
    }
}

fn parse_prc_auc_method(name: &str) -> PyResult<PrcAucMethod> {
    match name.to_ascii_lowercase().as_str() {
        "davis_goadrich" | "davis-goadrich" | "dg" | "prroc" => Ok(PrcAucMethod::DavisGoadrich),
        "average_precision" | "average-precision" | "ap" | "sklearn" => {
            Ok(PrcAucMethod::AveragePrecision)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid PRC AUC method `{other}` (expected 'davis_goadrich' or 'average_precision')"
        ))),
    }
}

fn parse_cutoff_criterion(
    name: &str,
    fp_cost: f64,
    fn_cost: f64,
    prevalence: Option<f64>,
) -> PyResult<CutoffCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "youden" | "youden_j" | "youden-j" => Ok(CutoffCriterion::Youden),
        "closest_top_left" | "closest-top-left" | "closest.topleft" | "topleft" => {
            Ok(CutoffCriterion::ClosestTopLeft)
        }
        "f1_max" | "f1-max" | "f1" => Ok(CutoffCriterion::F1Max),
        "cost_weighted" | "cost-weighted" | "cost" => Ok(CutoffCriterion::CostWeighted {
            fp_cost,
            fn_cost,
            prevalence,
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid cutoff criterion `{other}` (expected 'youden', 'closest_top_left', 'f1_max', or 'cost_weighted')"
        ))),
    }
}

fn cutoff_criterion_label(c: CutoffCriterion) -> &'static str {
    match c {
        CutoffCriterion::Youden => "youden",
        CutoffCriterion::ClosestTopLeft => "closest_top_left",
        CutoffCriterion::F1Max => "f1_max",
        CutoffCriterion::CostWeighted { .. } => "cost_weighted",
    }
}

const ROC_CURVE_KEYS: &[&str] = &[
    "thresholds",
    "tpr",
    "fpr",
    "specificity",
    "ppv",
    "npv",
    "auc",
    "direction",
    "n_pos",
    "n_neg",
];

/// Frozen empirical ROC operating-point curve and Mann-Whitney AUC handle.
#[pyclass(frozen, mapping, name = "RocCurveResult", module = "statoxide.stats")]
struct PyRocCurveResult {
    inner: RocCurveResult,
}

impl PyReadonlyMapping for PyRocCurveResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ROC_CURVE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "thresholds",
            vec_f64_to_pyarray1(py, self.inner.thresholds.clone()),
        )?;
        out.set_item("tpr", vec_f64_to_pyarray1(py, self.inner.tpr.clone()))?;
        out.set_item("fpr", vec_f64_to_pyarray1(py, self.inner.fpr.clone()))?;
        out.set_item(
            "specificity",
            vec_f64_to_pyarray1(py, self.inner.specificity.clone()),
        )?;
        out.set_item("ppv", vec_f64_to_pyarray1(py, self.inner.ppv.clone()))?;
        out.set_item("npv", vec_f64_to_pyarray1(py, self.inner.npv.clone()))?;
        out.set_item("auc", self.inner.auc)?;
        out.set_item("direction", roc_direction_label(self.inner.direction))?;
        out.set_item("n_pos", self.inner.n_pos)?;
        out.set_item("n_neg", self.inner.n_neg)?;
        Ok(out)
    }
}

#[pymethods]
impl PyRocCurveResult {
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.thresholds.clone())
    }

    #[getter]
    fn tpr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.tpr.clone())
    }

    #[getter]
    fn fpr<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fpr.clone())
    }

    #[getter]
    fn specificity<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.specificity.clone())
    }

    #[getter]
    fn ppv<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.ppv.clone())
    }

    #[getter]
    fn npv<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.npv.clone())
    }

    #[getter]
    fn auc(&self) -> f64 {
        self.inner.auc
    }

    #[getter]
    fn direction(&self) -> &'static str {
        roc_direction_label(self.inner.direction)
    }

    #[getter]
    fn n_pos(&self) -> usize {
        self.inner.n_pos
    }

    #[getter]
    fn n_neg(&self) -> usize {
        self.inner.n_neg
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
            "RocCurveResult(auc={:.6}, n_pos={}, n_neg={}, direction={:?})",
            self.inner.auc,
            self.inner.n_pos,
            self.inner.n_neg,
            roc_direction_label(self.inner.direction)
        )
    }
}

const DELONG_CI_KEYS: &[&str] = &[
    "auc",
    "std_error",
    "variance",
    "conf_int",
    "method",
    "direction",
    "n_pos",
    "n_neg",
];

/// Frozen single-curve Sun-Xu / DeLong AUC variance and confidence interval handle.
#[pyclass(frozen, mapping, name = "DeLongCiResult", module = "statoxide.stats")]
struct PyDeLongCiResult {
    inner: DeLongCiResult,
}

impl PyReadonlyMapping for PyDeLongCiResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DELONG_CI_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("auc", self.inner.auc)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("variance", self.inner.variance)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        out.set_item("method", auc_ci_method_label(self.inner.method))?;
        out.set_item("direction", roc_direction_label(self.inner.direction))?;
        out.set_item("n_pos", self.inner.n_pos)?;
        out.set_item("n_neg", self.inner.n_neg)?;
        Ok(out)
    }
}

#[pymethods]
impl PyDeLongCiResult {
    #[getter]
    fn auc(&self) -> f64 {
        self.inner.auc
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error
    }

    #[getter]
    fn variance(&self) -> f64 {
        self.inner.variance
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
    }

    #[getter]
    fn method(&self) -> &'static str {
        auc_ci_method_label(self.inner.method)
    }

    #[getter]
    fn direction(&self) -> &'static str {
        roc_direction_label(self.inner.direction)
    }

    #[getter]
    fn n_pos(&self) -> usize {
        self.inner.n_pos
    }

    #[getter]
    fn n_neg(&self) -> usize {
        self.inner.n_neg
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
            "DeLongCiResult(auc={:.6}, std_error={:.6}, ci=[{:.4}, {:.4}])",
            self.inner.auc,
            self.inner.std_error,
            self.inner.conf_int.lower,
            self.inner.conf_int.upper
        )
    }
}

const DELONG_COV_KEYS: &[&str] = &["aucs", "covariance", "n_pos", "n_neg"];

/// Frozen multi-marker K x K DeLong AUC covariance matrix handle.
#[pyclass(frozen, mapping, name = "DeLongCovResult", module = "statoxide.stats")]
struct PyDeLongCovResult {
    inner: DeLongCovResult,
}

impl PyReadonlyMapping for PyDeLongCovResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DELONG_COV_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("aucs", vec_f64_to_pyarray1(py, self.inner.aucs.clone()))?;
        out.set_item(
            "covariance",
            mat_to_pyarray2(py, self.inner.covariance.as_ref())?,
        )?;
        out.set_item("n_pos", self.inner.n_pos)?;
        out.set_item("n_neg", self.inner.n_neg)?;
        Ok(out)
    }
}

#[pymethods]
impl PyDeLongCovResult {
    #[getter]
    fn aucs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.aucs.clone())
    }

    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.covariance.as_ref())
    }

    #[getter]
    fn n_pos(&self) -> usize {
        self.inner.n_pos
    }

    #[getter]
    fn n_neg(&self) -> usize {
        self.inner.n_neg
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
            "DeLongCovResult(n_markers={}, n_pos={}, n_neg={})",
            self.inner.aucs.len(),
            self.inner.n_pos,
            self.inner.n_neg
        )
    }
}

const DELONG_TEST_KEYS: &[&str] = &[
    "auc_1",
    "auc_2",
    "diff",
    "std_error",
    "cov_12",
    "statistic",
    "df",
    "p_value",
    "conf_int",
    "alternative",
    "paired",
];

/// Frozen paired or unpaired two-curve DeLong ROC comparison test handle.
#[pyclass(frozen, mapping, name = "DeLongTestResult", module = "statoxide.stats")]
struct PyDeLongTestResult {
    inner: DeLongTestResult,
}

impl PyReadonlyMapping for PyDeLongTestResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DELONG_TEST_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("auc_1", self.inner.auc_1)?;
        out.set_item("auc_2", self.inner.auc_2)?;
        out.set_item("diff", self.inner.diff)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("cov_12", self.inner.cov_12)?;
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        out.set_item("alternative", alternative_label(self.inner.alternative))?;
        out.set_item("paired", self.inner.paired)?;
        Ok(out)
    }
}

#[pymethods]
impl PyDeLongTestResult {
    #[getter]
    fn auc_1(&self) -> f64 {
        self.inner.auc_1
    }

    #[getter]
    fn auc_2(&self) -> f64 {
        self.inner.auc_2
    }

    #[getter]
    fn diff(&self) -> f64 {
        self.inner.diff
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error
    }

    #[getter]
    fn cov_12(&self) -> Option<f64> {
        self.inner.cov_12
    }

    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn df(&self) -> Option<f64> {
        self.inner.df
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
    }

    #[getter]
    fn alternative(&self) -> &'static str {
        alternative_label(self.inner.alternative)
    }

    #[getter]
    fn paired(&self) -> bool {
        self.inner.paired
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
            "DeLongTestResult(diff={:.6}, statistic={:.4}, p_value={:.4e}, paired={})",
            self.inner.diff, self.inner.statistic, self.inner.p_value, self.inner.paired
        )
    }
}

const PARTIAL_AUC_KEYS: &[&str] = &[
    "partial_auc",
    "corrected_partial_auc",
    "focus",
    "range",
    "min_area",
    "max_area",
];

/// Frozen McClish partial ROC AUC handle.
#[pyclass(frozen, mapping, name = "PartialAucResult", module = "statoxide.stats")]
struct PyPartialAucResult {
    inner: PartialAucResult,
}

impl PyReadonlyMapping for PyPartialAucResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(PARTIAL_AUC_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("partial_auc", self.inner.partial_auc)?;
        out.set_item("corrected_partial_auc", self.inner.corrected_partial_auc)?;
        out.set_item("focus", partial_auc_focus_label(self.inner.focus))?;
        out.set_item("range", self.inner.range)?;
        out.set_item("min_area", self.inner.min_area)?;
        out.set_item("max_area", self.inner.max_area)?;
        Ok(out)
    }
}

#[pymethods]
impl PyPartialAucResult {
    #[getter]
    fn partial_auc(&self) -> f64 {
        self.inner.partial_auc
    }

    #[getter]
    fn corrected_partial_auc(&self) -> Option<f64> {
        self.inner.corrected_partial_auc
    }

    #[getter]
    fn focus(&self) -> &'static str {
        partial_auc_focus_label(self.inner.focus)
    }

    #[getter]
    fn range(&self) -> (f64, f64) {
        self.inner.range
    }

    #[getter]
    fn min_area(&self) -> f64 {
        self.inner.min_area
    }

    #[getter]
    fn max_area(&self) -> f64 {
        self.inner.max_area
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
            "PartialAucResult(partial_auc={:.6}, corrected={:?}, focus={:?})",
            self.inner.partial_auc,
            self.inner.corrected_partial_auc,
            partial_auc_focus_label(self.inner.focus)
        )
    }
}

const PRC_CURVE_KEYS: &[&str] = &[
    "thresholds",
    "precision",
    "recall",
    "auc_ap",
    "auc_davis_goadrich",
    "n_pos",
    "n_neg",
];

/// Frozen Precision-Recall curve handle (Average Precision + Davis-Goadrich PRC-AUC).
#[pyclass(frozen, mapping, name = "PrcCurveResult", module = "statoxide.stats")]
struct PyPrcCurveResult {
    inner: PrcCurveResult,
}

impl PyReadonlyMapping for PyPrcCurveResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(PRC_CURVE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "thresholds",
            vec_f64_to_pyarray1(py, self.inner.thresholds.clone()),
        )?;
        out.set_item(
            "precision",
            vec_f64_to_pyarray1(py, self.inner.precision.clone()),
        )?;
        out.set_item("recall", vec_f64_to_pyarray1(py, self.inner.recall.clone()))?;
        out.set_item("auc_ap", self.inner.auc_ap)?;
        out.set_item("auc_davis_goadrich", self.inner.auc_davis_goadrich)?;
        out.set_item("n_pos", self.inner.n_pos)?;
        out.set_item("n_neg", self.inner.n_neg)?;
        Ok(out)
    }
}

#[pymethods]
impl PyPrcCurveResult {
    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.thresholds.clone())
    }

    #[getter]
    fn precision<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.precision.clone())
    }

    #[getter]
    fn recall<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.recall.clone())
    }

    #[getter]
    fn auc_ap(&self) -> f64 {
        self.inner.auc_ap
    }

    #[getter]
    fn auc_davis_goadrich(&self) -> f64 {
        self.inner.auc_davis_goadrich
    }

    #[getter]
    fn n_pos(&self) -> usize {
        self.inner.n_pos
    }

    #[getter]
    fn n_neg(&self) -> usize {
        self.inner.n_neg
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
            "PrcCurveResult(auc_ap={:.6}, auc_davis_goadrich={:.6}, n_pos={}, n_neg={})",
            self.inner.auc_ap, self.inner.auc_davis_goadrich, self.inner.n_pos, self.inner.n_neg
        )
    }
}

const OPTIMAL_CUTOFF_KEYS: &[&str] = &[
    "threshold",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "score",
    "criterion",
    "fp_cost",
    "fn_cost",
    "prevalence",
    "direction",
];

/// Frozen optimal ROC cutoff result handle.
#[pyclass(
    frozen,
    mapping,
    name = "OptimalCutoffResult",
    module = "statoxide.stats"
)]
struct PyOptimalCutoffResult {
    inner: OptimalCutoffResult,
}

impl PyOptimalCutoffResult {
    fn cost_params(&self) -> (Option<f64>, Option<f64>, Option<f64>) {
        match self.inner.criterion {
            CutoffCriterion::CostWeighted {
                fp_cost,
                fn_cost,
                prevalence,
            } => (Some(fp_cost), Some(fn_cost), prevalence),
            _ => (None, None, None),
        }
    }
}

impl PyReadonlyMapping for PyOptimalCutoffResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(OPTIMAL_CUTOFF_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (fp_cost, fn_cost, prevalence) = self.cost_params();
        let out = PyDict::new(py);
        out.set_item("threshold", self.inner.threshold)?;
        out.set_item("sensitivity", self.inner.sensitivity)?;
        out.set_item("specificity", self.inner.specificity)?;
        out.set_item("ppv", self.inner.ppv)?;
        out.set_item("npv", self.inner.npv)?;
        out.set_item("score", self.inner.score)?;
        out.set_item("criterion", cutoff_criterion_label(self.inner.criterion))?;
        out.set_item("fp_cost", fp_cost)?;
        out.set_item("fn_cost", fn_cost)?;
        out.set_item("prevalence", prevalence)?;
        out.set_item("direction", roc_direction_label(self.inner.direction))?;
        Ok(out)
    }
}

#[pymethods]
impl PyOptimalCutoffResult {
    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    #[getter]
    fn sensitivity(&self) -> f64 {
        self.inner.sensitivity
    }

    #[getter]
    fn specificity(&self) -> f64 {
        self.inner.specificity
    }

    #[getter]
    fn ppv(&self) -> f64 {
        self.inner.ppv
    }

    #[getter]
    fn npv(&self) -> f64 {
        self.inner.npv
    }

    #[getter]
    fn score(&self) -> f64 {
        self.inner.score
    }

    #[getter]
    fn criterion(&self) -> &'static str {
        cutoff_criterion_label(self.inner.criterion)
    }

    #[getter]
    fn fp_cost(&self) -> Option<f64> {
        self.cost_params().0
    }

    #[getter]
    fn fn_cost(&self) -> Option<f64> {
        self.cost_params().1
    }

    #[getter]
    fn prevalence(&self) -> Option<f64> {
        self.cost_params().2
    }

    #[getter]
    fn direction(&self) -> &'static str {
        roc_direction_label(self.inner.direction)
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
            "OptimalCutoffResult(threshold={:.6}, sens={:.4}, spec={:.4}, criterion={:?})",
            self.inner.threshold,
            self.inner.sensitivity,
            self.inner.specificity,
            cutoff_criterion_label(self.inner.criterion)
        )
    }
}

const NRI_IDI_KEYS: &[&str] = &[
    "nri",
    "nri_events",
    "nri_nonevents",
    "nri_se",
    "nri_z",
    "nri_p_value",
    "nri_ci",
    "idi",
    "idi_se",
    "idi_z",
    "idi_p_value",
    "idi_ci",
    "n_events",
    "n_nonevents",
];

/// Frozen Pencina Net Reclassification Improvement (NRI) and IDI handle.
#[pyclass(frozen, mapping, name = "NriIdiResult", module = "statoxide.stats")]
struct PyNriIdiResult {
    inner: NriIdiResult,
}

impl PyReadonlyMapping for PyNriIdiResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(NRI_IDI_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("nri", self.inner.nri)?;
        out.set_item("nri_events", self.inner.nri_events)?;
        out.set_item("nri_nonevents", self.inner.nri_nonevents)?;
        out.set_item("nri_se", self.inner.nri_se)?;
        out.set_item("nri_z", self.inner.nri_z)?;
        out.set_item("nri_p_value", self.inner.nri_p_value)?;
        out.set_item("nri_ci", conf_int_to_dict(py, self.inner.nri_ci)?)?;
        out.set_item("idi", self.inner.idi)?;
        out.set_item("idi_se", self.inner.idi_se)?;
        out.set_item("idi_z", self.inner.idi_z)?;
        out.set_item("idi_p_value", self.inner.idi_p_value)?;
        out.set_item("idi_ci", conf_int_to_dict(py, self.inner.idi_ci)?)?;
        out.set_item("n_events", self.inner.n_events)?;
        out.set_item("n_nonevents", self.inner.n_nonevents)?;
        Ok(out)
    }
}

#[pymethods]
impl PyNriIdiResult {
    #[getter]
    fn nri(&self) -> f64 {
        self.inner.nri
    }

    #[getter]
    fn nri_events(&self) -> f64 {
        self.inner.nri_events
    }

    #[getter]
    fn nri_nonevents(&self) -> f64 {
        self.inner.nri_nonevents
    }

    #[getter]
    fn nri_se(&self) -> f64 {
        self.inner.nri_se
    }

    #[getter]
    fn nri_z(&self) -> f64 {
        self.inner.nri_z
    }

    #[getter]
    fn nri_p_value(&self) -> f64 {
        self.inner.nri_p_value
    }

    #[getter]
    fn nri_ci<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.nri_ci)
    }

    #[getter]
    fn idi(&self) -> f64 {
        self.inner.idi
    }

    #[getter]
    fn idi_se(&self) -> f64 {
        self.inner.idi_se
    }

    #[getter]
    fn idi_z(&self) -> f64 {
        self.inner.idi_z
    }

    #[getter]
    fn idi_p_value(&self) -> f64 {
        self.inner.idi_p_value
    }

    #[getter]
    fn idi_ci<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.idi_ci)
    }

    #[getter]
    fn n_events(&self) -> usize {
        self.inner.n_events
    }

    #[getter]
    fn n_nonevents(&self) -> usize {
        self.inner.n_nonevents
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
            "NriIdiResult(nri={:.6}, nri_p={:.4e}, idi={:.6}, idi_p={:.4e})",
            self.inner.nri, self.inner.nri_p_value, self.inner.idi, self.inner.idi_p_value
        )
    }
}

/// Empirical ROC curve and exact Mann-Whitney AUC in O(N log N) time.
#[pyfunction]
#[pyo3(signature = (labels, scores, direction = "controls_lt_cases"))]
fn roc_curve(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    direction: &str,
) -> PyResult<PyRocCurveResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let sc = extract_array1_f64_no_bool(scores, "scores")?;
    let sc_s = sc.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let inner = py
        .detach(|| so_stats::roc_curve(&lbl, sc_s, dir))
        .map_err(so_err_to_py)?;
    Ok(PyRocCurveResult { inner })
}

/// Single-curve Sun-Xu / DeLong AUC variance and (1 - alpha) confidence interval.
#[pyfunction]
#[pyo3(signature = (labels, scores, direction = "controls_lt_cases", method = "delong", alpha = 0.05))]
fn delong_roc_ci(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    direction: &str,
    method: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyDeLongCiResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let sc = extract_array1_f64_no_bool(scores, "scores")?;
    let sc_s = sc.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let meth = parse_auc_ci_method(method)?;
    let inner = py
        .detach(|| so_stats::delong_roc_ci(&lbl, sc_s, dir, meth, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyDeLongCiResult { inner })
}

/// Multi-marker K x K DeLong AUC covariance matrix across correlated markers.
#[pyfunction]
#[pyo3(signature = (labels, scores_mat, direction = "controls_lt_cases"))]
fn delong_covariance_matrix(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores_mat: &Bound<'_, PyAny>,
    direction: &str,
) -> PyResult<PyDeLongCovResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let sm = extract_design_2d_no_bool(scores_mat, "scores_mat")?;
    let sm_ref = sm.as_mat_ref()?;
    let dir = parse_roc_direction(direction)?;
    let inner = py
        .detach(|| so_stats::delong_covariance_matrix(&lbl, sm_ref, dir))
        .map_err(so_err_to_py)?;
    Ok(PyDeLongCovResult { inner })
}

/// Unified paired or unpaired two-curve DeLong ROC comparison test.
#[pyfunction]
#[pyo3(signature = (labels_1, scores_1, scores_2, labels_2 = None, paired = true, direction = "controls_lt_cases", alternative = "two-sided", alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches unified paired/unpaired pROC::roc.test signature"
)]
fn delong_roc_test(
    py: Python<'_>,
    labels_1: &Bound<'_, PyAny>,
    scores_1: &Bound<'_, PyAny>,
    scores_2: &Bound<'_, PyAny>,
    labels_2: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] paired: bool,
    direction: &str,
    alternative: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyDeLongTestResult> {
    let l1 = extract_binary_labels_u8(labels_1, "labels_1")?;
    let s1 = extract_array1_f64_no_bool(scores_1, "scores_1")?;
    let s2 = extract_array1_f64_no_bool(scores_2, "scores_2")?;
    let l2_opt = match labels_2 {
        Some(obj) if !obj.is_none() => Some(extract_binary_labels_u8(obj, "labels_2")?),
        _ => None,
    };
    let s1_s = s1.as_slice()?;
    let s2_s = s2.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let alt = parse_alternative(alternative)?;
    let inner = py
        .detach(|| {
            so_stats::delong_roc_test(&l1, s1_s, l2_opt.as_deref(), s2_s, paired, dir, alt, alpha)
        })
        .map_err(so_err_to_py)?;
    Ok(PyDeLongTestResult { inner })
}

/// Paired correlated two-curve DeLong ROC comparison test.
#[pyfunction]
#[pyo3(signature = (labels, scores_1, scores_2, direction = "controls_lt_cases", alternative = "two-sided", alpha = 0.05))]
fn delong_test_paired(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores_1: &Bound<'_, PyAny>,
    scores_2: &Bound<'_, PyAny>,
    direction: &str,
    alternative: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyDeLongTestResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let s1 = extract_array1_f64_no_bool(scores_1, "scores_1")?;
    let s2 = extract_array1_f64_no_bool(scores_2, "scores_2")?;
    let s1_s = s1.as_slice()?;
    let s2_s = s2.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let alt = parse_alternative(alternative)?;
    let inner = py
        .detach(|| so_stats::delong_test_paired(&lbl, s1_s, s2_s, dir, alt, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyDeLongTestResult { inner })
}

/// Unpaired independent two-curve DeLong ROC comparison test (Welch-Satterthwaite Student-t).
#[pyfunction]
#[pyo3(signature = (labels_1, scores_1, labels_2, scores_2, direction = "controls_lt_cases", alternative = "two-sided", alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches unpaired two-sample DeLong ROC test signature"
)]
fn delong_test_unpaired(
    py: Python<'_>,
    labels_1: &Bound<'_, PyAny>,
    scores_1: &Bound<'_, PyAny>,
    labels_2: &Bound<'_, PyAny>,
    scores_2: &Bound<'_, PyAny>,
    direction: &str,
    alternative: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyDeLongTestResult> {
    let l1 = extract_binary_labels_u8(labels_1, "labels_1")?;
    let s1 = extract_array1_f64_no_bool(scores_1, "scores_1")?;
    let l2 = extract_binary_labels_u8(labels_2, "labels_2")?;
    let s2 = extract_array1_f64_no_bool(scores_2, "scores_2")?;
    let s1_s = s1.as_slice()?;
    let s2_s = s2.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let alt = parse_alternative(alternative)?;
    let inner = py
        .detach(|| so_stats::delong_test_unpaired(&l1, s1_s, &l2, s2_s, dir, alt, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyDeLongTestResult { inner })
}

/// Partial ROC AUC over a window along FPR, specificity, or sensitivity with optional McClish correction.
#[pyfunction]
#[pyo3(signature = (labels, scores, range, focus = "specificity", direction = "controls_lt_cases", mcclish_correct = false))]
fn partial_auc(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    range: &Bound<'_, PyAny>,
    focus: &str,
    direction: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] mcclish_correct: bool,
) -> PyResult<PyPartialAucResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let sc = extract_array1_f64_no_bool(scores, "scores")?;
    let sc_s = sc.as_slice()?;
    let rng = extract_f64_pair_no_bool(range, "range")?;
    let foc = parse_partial_auc_focus(focus)?;
    let dir = parse_roc_direction(direction)?;
    let inner = py
        .detach(|| so_stats::partial_auc(&lbl, sc_s, dir, foc, rng, mcclish_correct))
        .map_err(so_err_to_py)?;
    Ok(PyPartialAucResult { inner })
}

/// Precision-Recall curve together with Average Precision and exact Davis-Goadrich PRC-AUC.
#[pyfunction]
#[pyo3(signature = (labels, scores, direction = "controls_lt_cases"))]
fn prc_curve(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    direction: &str,
) -> PyResult<PyPrcCurveResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let sc = extract_array1_f64_no_bool(scores, "scores")?;
    let sc_s = sc.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let inner = py
        .detach(|| so_stats::prc_curve(&lbl, sc_s, dir))
        .map_err(so_err_to_py)?;
    Ok(PyPrcCurveResult { inner })
}

/// Precision-Recall Area Under the Curve (`davis_goadrich` or `average_precision`).
#[pyfunction]
#[pyo3(signature = (labels, scores, direction = "controls_lt_cases", method = "davis_goadrich"))]
fn prc_auc(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    direction: &str,
    method: &str,
) -> PyResult<f64> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let sc = extract_array1_f64_no_bool(scores, "scores")?;
    let sc_s = sc.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let meth = parse_prc_auc_method(method)?;
    py.detach(|| so_stats::prc_auc(&lbl, sc_s, dir, meth))
        .map_err(so_err_to_py)
}

/// Optimal ROC diagnostic threshold under Youden's J, closest-to-top-left, F1-max, or cost-weighted net benefit.
#[pyfunction]
#[pyo3(signature = (labels, scores, direction = "controls_lt_cases", criterion = "youden", fp_cost = 1.0, fn_cost = 1.0, prevalence = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "exposes all CutoffCriterion variants including CostWeighted parameters"
)]
fn optimal_roc_cutoff(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    direction: &str,
    criterion: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fp_cost: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] fn_cost: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] prevalence: Option<f64>,
) -> PyResult<PyOptimalCutoffResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let sc = extract_array1_f64_no_bool(scores, "scores")?;
    let sc_s = sc.as_slice()?;
    let dir = parse_roc_direction(direction)?;
    let crit = parse_cutoff_criterion(criterion, fp_cost, fn_cost, prevalence)?;
    let inner = py
        .detach(|| so_stats::optimal_roc_cutoff(&lbl, sc_s, dir, crit))
        .map_err(so_err_to_py)?;
    Ok(PyOptimalCutoffResult { inner })
}

/// Pencina Net Reclassification Improvement (categorical or continuous NRI) and IDI.
#[pyfunction]
#[pyo3(signature = (labels, prob_old, prob_new, cutoffs = None, alpha = 0.05))]
fn nri_idi(
    py: Python<'_>,
    labels: &Bound<'_, PyAny>,
    prob_old: &Bound<'_, PyAny>,
    prob_new: &Bound<'_, PyAny>,
    cutoffs: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyNriIdiResult> {
    let lbl = extract_binary_labels_u8(labels, "labels")?;
    let po = extract_array1_f64_no_bool(prob_old, "prob_old")?;
    let pn = extract_array1_f64_no_bool(prob_new, "prob_new")?;
    let cuts_opt = match cutoffs {
        Some(c) if !c.is_none() => Some(extract_f64_vec_no_bool(c, "cutoffs")?),
        _ => None,
    };
    let po_s = po.as_slice()?;
    let pn_s = pn.as_slice()?;
    let inner = py
        .detach(|| so_stats::nri_idi(&lbl, po_s, pn_s, cuts_opt.as_deref(), alpha))
        .map_err(so_err_to_py)?;
    Ok(PyNriIdiResult { inner })
}

// ----------------------------------------------------------------------------
// 12B. Extended Meta-Analysis (HKSJ, Meta-Regression, Publication Bias & NMA)
// ----------------------------------------------------------------------------

fn parse_meta_reg_method(name: &str) -> PyResult<MetaRegMethod> {
    match name.to_ascii_lowercase().as_str() {
        "fixed" | "fe" | "common" => Ok(MetaRegMethod::Fixed),
        "dl" | "dersimonian_laird" | "der_simonian_laird" | "dersimonian-laird" => {
            Ok(MetaRegMethod::DerSimonianLaird)
        }
        "pm" | "paule_mandel" | "paule-mandel" => Ok(MetaRegMethod::PauleMandel),
        "ml" => Ok(MetaRegMethod::Ml),
        "reml" => Ok(MetaRegMethod::Reml),
        other => Err(PyValueError::new_err(format!(
            "invalid meta-regression method `{other}` (expected 'fixed', 'dl', 'pm', 'ml', or 'reml')"
        ))),
    }
}

fn meta_reg_method_label(method: MetaRegMethod) -> &'static str {
    match method {
        MetaRegMethod::Fixed => "fixed",
        MetaRegMethod::DerSimonianLaird => "dl",
        MetaRegMethod::PauleMandel => "pm",
        MetaRegMethod::Ml => "ml",
        MetaRegMethod::Reml => "reml",
    }
}

fn parse_egger_model(model: &str, method: &str) -> PyResult<EggerModel> {
    match model.to_ascii_lowercase().as_str() {
        "lm" | "classical_lm" | "classical-lm" | "classical" => Ok(EggerModel::ClassicalLm),
        "rma" | "mixed_rma" | "mixed-rma" | "mixed" => {
            Ok(EggerModel::MixedRma(parse_meta_reg_method(method)?))
        }
        "rma_fixed" => Ok(EggerModel::MixedRma(MetaRegMethod::Fixed)),
        "rma_dl" => Ok(EggerModel::MixedRma(MetaRegMethod::DerSimonianLaird)),
        "rma_pm" => Ok(EggerModel::MixedRma(MetaRegMethod::PauleMandel)),
        "rma_ml" => Ok(EggerModel::MixedRma(MetaRegMethod::Ml)),
        "rma_reml" => Ok(EggerModel::MixedRma(MetaRegMethod::Reml)),
        other => Err(PyValueError::new_err(format!(
            "invalid Egger model `{other}` (expected 'classical_lm' or 'mixed_rma')"
        ))),
    }
}

fn egger_model_label(model: EggerModel) -> (&'static str, Option<&'static str>) {
    match model {
        EggerModel::ClassicalLm => ("classical_lm", None),
        EggerModel::MixedRma(m) => ("mixed_rma", Some(meta_reg_method_label(m))),
    }
}

fn parse_trim_fill_estimator(name: &str) -> PyResult<TrimFillEstimator> {
    match name.to_ascii_lowercase().as_str() {
        "l0" => Ok(TrimFillEstimator::L0),
        "r0" => Ok(TrimFillEstimator::R0),
        other => Err(PyValueError::new_err(format!(
            "invalid trim-and-fill estimator `{other}` (expected 'l0' or 'r0')"
        ))),
    }
}

fn trim_fill_estimator_label(est: TrimFillEstimator) -> &'static str {
    match est {
        TrimFillEstimator::L0 => "l0",
        TrimFillEstimator::R0 => "r0",
    }
}

fn parse_trim_fill_side(name: &str) -> PyResult<TrimFillSide> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(TrimFillSide::Auto),
        "left" => Ok(TrimFillSide::Left),
        "right" => Ok(TrimFillSide::Right),
        other => Err(PyValueError::new_err(format!(
            "invalid trim-and-fill side `{other}` (expected 'auto', 'left', or 'right')"
        ))),
    }
}

fn trim_fill_side_label(side: TrimFillSide) -> &'static str {
    match side {
        TrimFillSide::Auto => "auto",
        TrimFillSide::Left => "left",
        TrimFillSide::Right => "right",
    }
}

fn parse_nma_small_values(name: &str) -> PyResult<NmaSmallValues> {
    match name.to_ascii_lowercase().as_str() {
        "desirable" | "good" => Ok(NmaSmallValues::Desirable),
        "undesirable" | "bad" => Ok(NmaSmallValues::Undesirable),
        other => Err(PyValueError::new_err(format!(
            "invalid NMA small_values `{other}` (expected 'desirable' or 'undesirable')"
        ))),
    }
}

const HKSJ_RESULT_KEYS: &[&str] = &[
    "base",
    "effect",
    "tau2",
    "q_scale",
    "q_eff",
    "std_error",
    "t_stat",
    "df",
    "p_value",
    "conf_int",
    "truncated_at_1",
];

/// Frozen Hartung-Knapp-Sidik-Jonkman (HKSJ) meta-analysis result handle.
#[pyclass(frozen, mapping, name = "HksjResult", module = "statoxide.stats")]
struct PyHksjResult {
    inner: HksjResult,
}

impl PyReadonlyMapping for PyHksjResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(HKSJ_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("base", meta_analysis_to_dict(py, &self.inner.base)?)?;
        out.set_item("effect", self.inner.base.effect)?;
        out.set_item("tau2", self.inner.base.tau2)?;
        out.set_item("q_scale", self.inner.q_scale)?;
        out.set_item("q_eff", self.inner.q_eff)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("t_stat", self.inner.t_stat)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        out.set_item("truncated_at_1", self.inner.truncated_at_1)?;
        Ok(out)
    }
}

#[pymethods]
impl PyHksjResult {
    #[getter]
    fn base<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        meta_analysis_to_dict(py, &self.inner.base)
    }

    #[getter]
    fn effect(&self) -> f64 {
        self.inner.base.effect
    }

    #[getter]
    fn tau2(&self) -> f64 {
        self.inner.base.tau2
    }

    #[getter]
    fn q_scale(&self) -> f64 {
        self.inner.q_scale
    }

    #[getter]
    fn q_eff(&self) -> f64 {
        self.inner.q_eff
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error
    }

    #[getter]
    fn t_stat(&self) -> f64 {
        self.inner.t_stat
    }

    #[getter]
    fn df(&self) -> f64 {
        self.inner.df
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
    }

    #[getter]
    fn truncated_at_1(&self) -> bool {
        self.inner.truncated_at_1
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
            "HksjResult(effect={:.6}, std_error={:.6}, t_stat={:.4}, df={:.1}, p_value={:.4e})",
            self.inner.base.effect,
            self.inner.std_error,
            self.inner.t_stat,
            self.inner.df,
            self.inner.p_value
        )
    }
}

const META_REGRESSION_KEYS: &[&str] = &[
    "coefficients",
    "std_errors",
    "statistics",
    "p_values",
    "conf_ints",
    "vcov",
    "tau2",
    "se_tau2",
    "q_e",
    "q_e_df",
    "q_e_p_value",
    "q_m",
    "q_m_df1",
    "q_m_df2",
    "q_m_p_value",
    "i2",
    "h2",
    "r2",
    "knha_scale",
    "fitted_values",
    "residuals",
    "weights",
    "n_studies",
    "n_params",
    "method",
    "fit_intercept",
    "knha",
];

/// Frozen mixed-effects meta-regression result handle (`metafor::rma` parity).
#[pyclass(
    frozen,
    mapping,
    name = "MetaRegressionResult",
    module = "statoxide.stats"
)]
struct PyMetaRegressionResult {
    inner: MetaRegressionResult,
}

impl PyReadonlyMapping for PyMetaRegressionResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(META_REGRESSION_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "coefficients",
            vec_f64_to_pyarray1(py, self.inner.coefficients.clone()),
        )?;
        out.set_item(
            "std_errors",
            vec_f64_to_pyarray1(py, self.inner.std_errors.clone()),
        )?;
        out.set_item(
            "statistics",
            vec_f64_to_pyarray1(py, self.inner.statistics.clone()),
        )?;
        out.set_item(
            "p_values",
            vec_f64_to_pyarray1(py, self.inner.p_values.clone()),
        )?;
        out.set_item("conf_ints", conf_ints_to_pylist(py, &self.inner.conf_ints)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("tau2", self.inner.tau2)?;
        out.set_item("se_tau2", self.inner.se_tau2)?;
        out.set_item("q_e", self.inner.q_e)?;
        out.set_item("q_e_df", self.inner.q_e_df)?;
        out.set_item("q_e_p_value", self.inner.q_e_p_value)?;
        out.set_item("q_m", self.inner.q_m)?;
        out.set_item("q_m_df1", self.inner.q_m_df1)?;
        out.set_item("q_m_df2", self.inner.q_m_df2)?;
        out.set_item("q_m_p_value", self.inner.q_m_p_value)?;
        out.set_item("i2", self.inner.i2)?;
        out.set_item("h2", self.inner.h2)?;
        out.set_item("r2", self.inner.r2)?;
        out.set_item("knha_scale", self.inner.knha_scale)?;
        out.set_item(
            "fitted_values",
            vec_f64_to_pyarray1(py, self.inner.fitted_values.clone()),
        )?;
        out.set_item(
            "residuals",
            vec_f64_to_pyarray1(py, self.inner.residuals.clone()),
        )?;
        out.set_item(
            "weights",
            vec_f64_to_pyarray1(py, self.inner.weights.clone()),
        )?;
        out.set_item("n_studies", self.inner.n_studies)?;
        out.set_item("n_params", self.inner.n_params)?;
        out.set_item("method", meta_reg_method_label(self.inner.method))?;
        out.set_item("fit_intercept", self.inner.fit_intercept)?;
        out.set_item("knha", self.inner.knha)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMetaRegressionResult {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn statistics<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.statistics.clone())
    }

    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_values.clone())
    }

    #[getter]
    fn conf_ints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_ints)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn tau2(&self) -> f64 {
        self.inner.tau2
    }

    #[getter]
    fn se_tau2(&self) -> Option<f64> {
        self.inner.se_tau2
    }

    #[getter]
    fn q_e(&self) -> f64 {
        self.inner.q_e
    }

    #[getter]
    fn q_e_df(&self) -> f64 {
        self.inner.q_e_df
    }

    #[getter]
    fn q_e_p_value(&self) -> f64 {
        self.inner.q_e_p_value
    }

    #[getter]
    fn q_m(&self) -> f64 {
        self.inner.q_m
    }

    #[getter]
    fn q_m_df1(&self) -> f64 {
        self.inner.q_m_df1
    }

    #[getter]
    fn q_m_df2(&self) -> Option<f64> {
        self.inner.q_m_df2
    }

    #[getter]
    fn q_m_p_value(&self) -> f64 {
        self.inner.q_m_p_value
    }

    #[getter]
    fn i2(&self) -> f64 {
        self.inner.i2
    }

    #[getter]
    fn h2(&self) -> f64 {
        self.inner.h2
    }

    #[getter]
    fn r2(&self) -> Option<f64> {
        self.inner.r2
    }

    #[getter]
    fn knha_scale(&self) -> Option<f64> {
        self.inner.knha_scale
    }

    #[getter]
    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_values.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.weights.clone())
    }

    #[getter]
    fn n_studies(&self) -> usize {
        self.inner.n_studies
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params
    }

    #[getter]
    fn method(&self) -> &'static str {
        meta_reg_method_label(self.inner.method)
    }

    #[getter]
    fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }

    #[getter]
    fn knha(&self) -> bool {
        self.inner.knha
    }

    /// Predict linear effects for a new moderator matrix (1D or 2D).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        moderators: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mh = extract_design_2d_no_bool(moderators, "moderators")?;
        let mr = mh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(mr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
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
            "MetaRegressionResult(n_studies={}, n_params={}, tau2={:.6}, method={:?}, knha={})",
            self.inner.n_studies,
            self.inner.n_params,
            self.inner.tau2,
            meta_reg_method_label(self.inner.method),
            self.inner.knha
        )
    }
}

const EGGER_TEST_KEYS: &[&str] = &[
    "asymmetry",
    "std_error",
    "statistic",
    "df",
    "p_value",
    "limit_estimate",
    "conf_int",
    "model",
    "reg_method",
];

/// Frozen Egger regression funnel-plot asymmetry test handle.
#[pyclass(frozen, mapping, name = "EggerTestResult", module = "statoxide.stats")]
struct PyEggerTestResult {
    inner: EggerTestResult,
}

impl PyReadonlyMapping for PyEggerTestResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(EGGER_TEST_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (model_lbl, reg_lbl) = egger_model_label(self.inner.model);
        let out = PyDict::new(py);
        out.set_item("asymmetry", self.inner.asymmetry)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("df", self.inner.df)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("limit_estimate", self.inner.limit_estimate)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        out.set_item("model", model_lbl)?;
        out.set_item("reg_method", reg_lbl)?;
        Ok(out)
    }
}

#[pymethods]
impl PyEggerTestResult {
    #[getter]
    fn asymmetry(&self) -> f64 {
        self.inner.asymmetry
    }

    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error
    }

    #[getter]
    fn statistic(&self) -> f64 {
        self.inner.statistic
    }

    #[getter]
    fn df(&self) -> Option<f64> {
        self.inner.df
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn limit_estimate(&self) -> f64 {
        self.inner.limit_estimate
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
    }

    #[getter]
    fn model(&self) -> &'static str {
        egger_model_label(self.inner.model).0
    }

    #[getter]
    fn reg_method(&self) -> Option<&'static str> {
        egger_model_label(self.inner.model).1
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
            "EggerTestResult(asymmetry={:.6}, statistic={:.4}, p_value={:.4e})",
            self.inner.asymmetry, self.inner.statistic, self.inner.p_value
        )
    }
}

const TRIM_FILL_KEYS: &[&str] = &[
    "side",
    "estimator",
    "k0",
    "k0_se",
    "p_k0",
    "converged",
    "iterations",
    "original",
    "filled",
    "filled_effects",
    "filled_variances",
];

/// Frozen Duval-Tweedie trim-and-fill publication-bias adjustment handle.
#[pyclass(frozen, mapping, name = "TrimFillResult", module = "statoxide.stats")]
struct PyTrimFillResult {
    inner: TrimFillResult,
}

impl PyReadonlyMapping for PyTrimFillResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(TRIM_FILL_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("side", trim_fill_side_label(self.inner.side))?;
        out.set_item("estimator", trim_fill_estimator_label(self.inner.estimator))?;
        out.set_item("k0", self.inner.k0)?;
        out.set_item("k0_se", self.inner.k0_se)?;
        out.set_item("p_k0", self.inner.p_k0)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("original", meta_analysis_to_dict(py, &self.inner.original)?)?;
        out.set_item("filled", meta_analysis_to_dict(py, &self.inner.filled)?)?;
        out.set_item(
            "filled_effects",
            vec_f64_to_pyarray1(py, self.inner.filled_effects.clone()),
        )?;
        out.set_item(
            "filled_variances",
            vec_f64_to_pyarray1(py, self.inner.filled_variances.clone()),
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyTrimFillResult {
    #[getter]
    fn side(&self) -> &'static str {
        trim_fill_side_label(self.inner.side)
    }

    #[getter]
    fn estimator(&self) -> &'static str {
        trim_fill_estimator_label(self.inner.estimator)
    }

    #[getter]
    fn k0(&self) -> usize {
        self.inner.k0
    }

    #[getter]
    fn k0_se(&self) -> f64 {
        self.inner.k0_se
    }

    #[getter]
    fn p_k0(&self) -> Option<f64> {
        self.inner.p_k0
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
    fn original<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        meta_analysis_to_dict(py, &self.inner.original)
    }

    #[getter]
    fn filled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        meta_analysis_to_dict(py, &self.inner.filled)
    }

    #[getter]
    fn filled_effects<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.filled_effects.clone())
    }

    #[getter]
    fn filled_variances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.filled_variances.clone())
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
            "TrimFillResult(k0={}, side={:?}, estimator={:?}, converged={})",
            self.inner.k0,
            trim_fill_side_label(self.inner.side),
            trim_fill_estimator_label(self.inner.estimator),
            self.inner.converged
        )
    }
}

fn net_split_row_to_dict<'py>(py: Python<'py>, row: &NetSplitRow) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("treat_1", row.treat_1)?;
    d.set_item("treat_2", row.treat_2)?;
    d.set_item("k_direct", row.k_direct)?;
    d.set_item("direct_proportion", row.direct_proportion)?;
    d.set_item("nma_effect", row.nma_effect)?;
    d.set_item("nma_se", row.nma_se)?;
    d.set_item("direct_effect", row.direct_effect)?;
    d.set_item("direct_se", row.direct_se)?;
    d.set_item("indirect_effect", row.indirect_effect)?;
    d.set_item("indirect_se", row.indirect_se)?;
    d.set_item("diff", row.diff)?;
    d.set_item("diff_se", row.diff_se)?;
    d.set_item("z_stat", row.z_stat)?;
    d.set_item("p_value", row.p_value)?;
    Ok(d)
}

fn net_split_to_pylist<'py>(py: Python<'py>, rows: &[NetSplitRow]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for row in rows {
        list.append(net_split_row_to_dict(py, row)?)?;
    }
    Ok(list)
}

const NMA_RESULT_KEYS: &[&str] = &[
    "n_treatments",
    "n_studies",
    "treatment_ids",
    "potentials",
    "league_effects",
    "league_se",
    "p_scores",
    "tau2",
    "q_total",
    "df_total",
    "q_total_p_value",
    "q_within",
    "df_within",
    "q_within_p_value",
    "q_between",
    "df_between",
    "q_between_p_value",
    "i2",
    "net_split",
    "random_effects",
];

/// Frozen graph-theoretical Network Meta-Analysis (`netmeta`) result handle.
#[pyclass(frozen, mapping, name = "NmaResult", module = "statoxide.stats")]
struct PyNmaResult {
    inner: NmaResult,
}

impl PyReadonlyMapping for PyNmaResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(NMA_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_treatments", self.inner.n_treatments)?;
        out.set_item("n_studies", self.inner.n_studies)?;
        out.set_item(
            "treatment_ids",
            vec_usize_to_pyarray1(py, self.inner.treatment_ids.clone())?,
        )?;
        out.set_item(
            "potentials",
            vec_f64_to_pyarray1(py, self.inner.potentials.clone()),
        )?;
        out.set_item(
            "league_effects",
            mat_to_pyarray2(py, self.inner.league_effects.as_ref())?,
        )?;
        out.set_item(
            "league_se",
            mat_to_pyarray2(py, self.inner.league_se.as_ref())?,
        )?;
        out.set_item(
            "p_scores",
            vec_f64_to_pyarray1(py, self.inner.p_scores.clone()),
        )?;
        out.set_item("tau2", self.inner.tau2)?;
        out.set_item("q_total", self.inner.q_total)?;
        out.set_item("df_total", self.inner.df_total)?;
        out.set_item("q_total_p_value", self.inner.q_total_p_value)?;
        out.set_item("q_within", self.inner.q_within)?;
        out.set_item("df_within", self.inner.df_within)?;
        out.set_item("q_within_p_value", self.inner.q_within_p_value)?;
        out.set_item("q_between", self.inner.q_between)?;
        out.set_item("df_between", self.inner.df_between)?;
        out.set_item("q_between_p_value", self.inner.q_between_p_value)?;
        out.set_item("i2", self.inner.i2)?;
        out.set_item("net_split", net_split_to_pylist(py, &self.inner.net_split)?)?;
        out.set_item("random_effects", self.inner.random_effects)?;
        Ok(out)
    }
}

#[pymethods]
impl PyNmaResult {
    #[getter]
    fn n_treatments(&self) -> usize {
        self.inner.n_treatments
    }

    #[getter]
    fn n_studies(&self) -> usize {
        self.inner.n_studies
    }

    #[getter]
    fn treatment_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.treatment_ids.clone())
    }

    #[getter]
    fn potentials<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.potentials.clone())
    }

    #[getter]
    fn league_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.league_effects.as_ref())
    }

    #[getter]
    fn league_se<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.league_se.as_ref())
    }

    #[getter]
    fn p_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.p_scores.clone())
    }

    #[getter]
    fn tau2(&self) -> f64 {
        self.inner.tau2
    }

    #[getter]
    fn q_total(&self) -> f64 {
        self.inner.q_total
    }

    #[getter]
    fn df_total(&self) -> usize {
        self.inner.df_total
    }

    #[getter]
    fn q_total_p_value(&self) -> f64 {
        self.inner.q_total_p_value
    }

    #[getter]
    fn q_within(&self) -> f64 {
        self.inner.q_within
    }

    #[getter]
    fn df_within(&self) -> usize {
        self.inner.df_within
    }

    #[getter]
    fn q_within_p_value(&self) -> f64 {
        self.inner.q_within_p_value
    }

    #[getter]
    fn q_between(&self) -> f64 {
        self.inner.q_between
    }

    #[getter]
    fn df_between(&self) -> usize {
        self.inner.df_between
    }

    #[getter]
    fn q_between_p_value(&self) -> f64 {
        self.inner.q_between_p_value
    }

    #[getter]
    fn i2(&self) -> f64 {
        self.inner.i2
    }

    #[getter]
    fn net_split<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        net_split_to_pylist(py, &self.inner.net_split)
    }

    #[getter]
    fn random_effects(&self) -> bool {
        self.inner.random_effects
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
            "NmaResult(n_treatments={}, n_studies={}, tau2={:.6}, q_total={:.4}, random_effects={})",
            self.inner.n_treatments,
            self.inner.n_studies,
            self.inner.tau2,
            self.inner.q_total,
            self.inner.random_effects
        )
    }
}

fn extract_nma_contrast(obj: &Bound<'_, PyAny>) -> PyResult<NmaContrast> {
    if let Ok(d) = obj.cast::<PyDict>() {
        let t1_obj = d
            .get_item("treat_1")?
            .or(d.get_item("t1")?)
            .ok_or_else(|| PyValueError::new_err("NMA contrast dict requires 'treat_1'"))?;
        let t2_obj = d
            .get_item("treat_2")?
            .or(d.get_item("t2")?)
            .ok_or_else(|| PyValueError::new_err("NMA contrast dict requires 'treat_2'"))?;
        let eff_obj = d
            .get_item("effect")?
            .or(d.get_item("te")?)
            .ok_or_else(|| PyValueError::new_err("NMA contrast dict requires 'effect'"))?;
        let se_obj = d
            .get_item("std_error")?
            .or(d.get_item("se")?)
            .or(d.get_item("se_te")?)
            .ok_or_else(|| PyValueError::new_err("NMA contrast dict requires 'std_error'"))?;
        return Ok(NmaContrast {
            treat_1: extract_usize_no_bool_py(&t1_obj)?,
            treat_2: extract_usize_no_bool_py(&t2_obj)?,
            effect: extract_f64_no_bool_py(&eff_obj)?,
            std_error: extract_f64_no_bool_py(&se_obj)?,
        });
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(
                "each NMA contrast must be a dict or 4-tuple (treat_1, treat_2, effect, std_error)",
            )
        })?
        .collect::<PyResult<Vec<_>>>()?;
    if items.len() != 4 {
        return Err(PyValueError::new_err(format!(
            "NMA contrast tuple must have length 4, got {}",
            items.len()
        )));
    }
    Ok(NmaContrast {
        treat_1: extract_usize_no_bool_py(&items[0])?,
        treat_2: extract_usize_no_bool_py(&items[1])?,
        effect: extract_f64_no_bool_py(&items[2])?,
        std_error: extract_f64_no_bool_py(&items[3])?,
    })
}

fn extract_nma_studies(obj: &Bound<'_, PyAny>) -> PyResult<Vec<NmaStudy>> {
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyDict>()
    {
        return Err(PyTypeError::new_err(
            "`studies` must be a sequence of study dicts or tuples",
        ));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("`studies` must be an iterable of studies"))?;
    let mut out = Vec::new();
    for (s_idx, item) in iter.enumerate() {
        let elem = item?;
        let default_id = format!("study_{s_idx}");
        if let Ok(d) = elem.cast::<PyDict>() {
            let study_id = match d.get_item("study_id")? {
                Some(v) if !v.is_none() => v.extract::<String>()?,
                _ => default_id,
            };
            if let Some(arms_obj) = d.get_item("arms")? {
                let arm_iter = arms_obj.try_iter().map_err(|_| {
                    PyTypeError::new_err("study 'arms' must be a sequence of (treat, mean, var)")
                })?;
                let mut arms = Vec::new();
                for a_item in arm_iter {
                    let a_elem = a_item?;
                    if let Ok(ad) = a_elem.cast::<PyDict>() {
                        let tid_obj = ad
                            .get_item("treatment")?
                            .or(ad.get_item("treat")?)
                            .or(ad.get_item("id")?)
                            .ok_or_else(|| {
                                PyValueError::new_err("NMA arm dict requires 'treatment'")
                            })?;
                        let mean_obj = ad
                            .get_item("mean")?
                            .ok_or_else(|| PyValueError::new_err("NMA arm dict requires 'mean'"))?;
                        let var_val =
                            if let Some(v_obj) = ad.get_item("variance")?.or(ad.get_item("var")?) {
                                extract_f64_no_bool_py(&v_obj)?
                            } else if let Some(se_obj) =
                                ad.get_item("std_error")?.or(ad.get_item("se")?)
                            {
                                let se = extract_f64_no_bool_py(&se_obj)?;
                                se * se
                            } else {
                                return Err(PyValueError::new_err(
                                    "NMA arm dict requires 'variance' (or 'std_error')",
                                ));
                            };
                        arms.push((
                            extract_usize_no_bool_py(&tid_obj)?,
                            extract_f64_no_bool_py(&mean_obj)?,
                            var_val,
                        ));
                    } else {
                        let parts: Vec<Bound<'_, PyAny>> = a_elem
                            .try_iter()
                            .map_err(|_| {
                                PyTypeError::new_err(
                                    "each NMA arm must be a dict or 3-tuple (treatment, mean, variance)",
                                )
                            })?
                            .collect::<PyResult<Vec<_>>>()?;
                        if parts.len() != 3 {
                            return Err(PyValueError::new_err(format!(
                                "NMA arm tuple must have length 3, got {}",
                                parts.len()
                            )));
                        }
                        arms.push((
                            extract_usize_no_bool_py(&parts[0])?,
                            extract_f64_no_bool_py(&parts[1])?,
                            extract_f64_no_bool_py(&parts[2])?,
                        ));
                    }
                }
                out.push(NmaStudy::from_arms(study_id, &arms).map_err(so_err_to_py)?);
            } else if let Some(c_obj) = d.get_item("contrasts")? {
                let c_iter = c_obj
                    .try_iter()
                    .map_err(|_| PyTypeError::new_err("study 'contrasts' must be a sequence"))?;
                let mut contrasts = Vec::new();
                for c_item in c_iter {
                    let c_elem = c_item?;
                    contrasts.push(extract_nma_contrast(&c_elem)?);
                }
                out.push(NmaStudy {
                    study_id,
                    contrasts,
                });
            } else {
                let c = extract_nma_contrast(&elem)?;
                out.push(NmaStudy::two_arm(
                    study_id,
                    c.treat_1,
                    c.treat_2,
                    c.effect,
                    c.std_error,
                ));
            }
        } else {
            let parts: Vec<Bound<'_, PyAny>> = elem
                .try_iter()
                .map_err(|_| {
                    PyTypeError::new_err(
                        "each NMA study must be a dict or 4/5-tuple (treat_1, treat_2, effect, std_error)",
                    )
                })?
                .collect::<PyResult<Vec<_>>>()?;
            match parts.len() {
                4 => out.push(NmaStudy::two_arm(
                    default_id,
                    extract_usize_no_bool_py(&parts[0])?,
                    extract_usize_no_bool_py(&parts[1])?,
                    extract_f64_no_bool_py(&parts[2])?,
                    extract_f64_no_bool_py(&parts[3])?,
                )),
                5 => out.push(NmaStudy::two_arm(
                    parts[0].extract::<String>()?,
                    extract_usize_no_bool_py(&parts[1])?,
                    extract_usize_no_bool_py(&parts[2])?,
                    extract_f64_no_bool_py(&parts[3])?,
                    extract_f64_no_bool_py(&parts[4])?,
                )),
                n => {
                    return Err(PyValueError::new_err(format!(
                        "NMA study tuple must have length 4 or 5, got {n}"
                    )));
                }
            }
        }
    }
    Ok(out)
}

/// Hartung-Knapp-Sidik-Jonkman (HKSJ) small-sample random-effects meta-analysis adjustment.
#[pyfunction]
#[pyo3(signature = (effects, variances, method = "reml", alpha = 0.05, truncate_q_at_1 = false))]
fn meta_analysis_hksj(
    py: Python<'_>,
    effects: &Bound<'_, PyAny>,
    variances: &Bound<'_, PyAny>,
    method: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] truncate_q_at_1: bool,
) -> PyResult<PyHksjResult> {
    let eh = extract_array1_f64_no_bool(effects, "effects")?;
    let vh = extract_array1_f64_no_bool(variances, "variances")?;
    let es = eh.as_slice()?;
    let vs = vh.as_slice()?;
    let mm = parse_meta_method(method)?;
    let inner = py
        .detach(|| so_stats::meta_analysis_hksj(es, vs, mm, alpha, truncate_q_at_1))
        .map_err(so_err_to_py)?;
    Ok(PyHksjResult { inner })
}

/// Fit mixed-effects meta-regression (`metafor::rma` parity) with optional Knapp-Hartung adjustment.
#[pyfunction]
#[pyo3(signature = (effects, variances, moderators = None, method = "reml", fit_intercept = true, knha = false, truncate_knha_at_1 = false, alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches MetaRegressionConfig and R metafor::rma options"
)]
fn fit_meta_regression(
    py: Python<'_>,
    effects: &Bound<'_, PyAny>,
    variances: &Bound<'_, PyAny>,
    moderators: Option<&Bound<'_, PyAny>>,
    method: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] fit_intercept: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] knha: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] truncate_knha_at_1: bool,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyMetaRegressionResult> {
    let eh = extract_array1_f64_no_bool(effects, "effects")?;
    let vh = extract_array1_f64_no_bool(variances, "variances")?;
    let es = eh.as_slice()?;
    let vs = vh.as_slice()?;
    let mod_holder = match moderators {
        Some(obj) if !obj.is_none() => extract_design_2d_no_bool(obj, "moderators")?,
        _ => Array2F64::Owned(Mat::<f64>::zeros(es.len(), 0)),
    };
    let mr = mod_holder.as_mat_ref()?;
    let cfg = MetaRegressionConfig::new()
        .with_method(parse_meta_reg_method(method)?)
        .with_intercept(fit_intercept)
        .with_knha(knha)
        .with_truncate_knha_at_1(truncate_knha_at_1)
        .with_alpha(alpha);
    let inner = py
        .detach(|| MetaRegression::fit(es, vs, mr, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyMetaRegressionResult { inner })
}

/// Egger's regression test for funnel-plot asymmetry (`metafor::regtest`).
#[pyfunction]
#[pyo3(signature = (effects, variances, model = "mixed_rma", method = "reml", alpha = 0.05))]
fn egger_test(
    py: Python<'_>,
    effects: &Bound<'_, PyAny>,
    variances: &Bound<'_, PyAny>,
    model: &str,
    method: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyEggerTestResult> {
    let eh = extract_array1_f64_no_bool(effects, "effects")?;
    let vh = extract_array1_f64_no_bool(variances, "variances")?;
    let es = eh.as_slice()?;
    let vs = vh.as_slice()?;
    let em = parse_egger_model(model, method)?;
    let inner = py
        .detach(|| so_stats::egger_test(es, vs, em, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyEggerTestResult { inner })
}

/// Begg-Mazumdar rank-correlation test for funnel-plot asymmetry (`metafor::ranktest`).
#[pyfunction]
fn begg_mazumdar_test(
    py: Python<'_>,
    effects: &Bound<'_, PyAny>,
    variances: &Bound<'_, PyAny>,
) -> PyResult<PyHypothesisTestResult> {
    let eh = extract_array1_f64_no_bool(effects, "effects")?;
    let vh = extract_array1_f64_no_bool(variances, "variances")?;
    let es = eh.as_slice()?;
    let vs = vh.as_slice()?;
    let res = py
        .detach(|| so_stats::begg_mazumdar_test(es, vs))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Duval-Tweedie iterative trim-and-fill publication-bias adjustment (`metafor::trimfill`).
#[pyfunction]
#[pyo3(signature = (effects, variances, method = "reml", estimator = "l0", side = "auto", alpha = 0.05))]
fn trim_and_fill(
    py: Python<'_>,
    effects: &Bound<'_, PyAny>,
    variances: &Bound<'_, PyAny>,
    method: &str,
    estimator: &str,
    side: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyTrimFillResult> {
    let eh = extract_array1_f64_no_bool(effects, "effects")?;
    let vh = extract_array1_f64_no_bool(variances, "variances")?;
    let es = eh.as_slice()?;
    let vs = vh.as_slice()?;
    let mm = parse_meta_method(method)?;
    let est = parse_trim_fill_estimator(estimator)?;
    let sd = parse_trim_fill_side(side)?;
    let inner = py
        .detach(|| so_stats::trim_and_fill(es, vs, mm, est, sd, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyTrimFillResult { inner })
}

/// Fit Rücker (2012) graph-theoretical Network Meta-Analysis (`netmeta` parity).
#[pyfunction]
#[pyo3(signature = (studies, random_effects = true, small_values = "undesirable", alpha = 0.05, tol_multiarm = 1e-4))]
fn fit_nma(
    py: Python<'_>,
    studies: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_strict_bool_py)] random_effects: bool,
    small_values: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol_multiarm: f64,
) -> PyResult<PyNmaResult> {
    let parsed_studies = extract_nma_studies(studies)?;
    let cfg = NmaConfig::new()
        .with_random_effects(random_effects)
        .with_small_values(parse_nma_small_values(small_values)?)
        .with_alpha(alpha)
        .with_tol_multiarm(tol_multiarm);
    let inner = py
        .detach(|| NmaModel::fit(&parsed_studies, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyNmaResult { inner })
}

// ----------------------------------------------------------------------------
// 12C. Industrial Design of Experiments (DoE)
// ----------------------------------------------------------------------------

fn parse_ccd_alpha(obj: Option<&Bound<'_, PyAny>>) -> PyResult<CcdAlpha> {
    let Some(val) = obj else {
        return Ok(CcdAlpha::Rotatable);
    };
    if val.is_none() {
        return Ok(CcdAlpha::Rotatable);
    }
    if is_py_or_np_bool(val) {
        return Err(PyTypeError::new_err(
            "`alpha` must be 'rotatable', 'spherical', 'orthogonal', or a positive float, not bool",
        ));
    }
    if let Ok(s) = val.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "rotatable" => Ok(CcdAlpha::Rotatable),
            "spherical" => Ok(CcdAlpha::Spherical),
            "orthogonal" => Ok(CcdAlpha::Orthogonal),
            other => Err(PyValueError::new_err(format!(
                "invalid CCD alpha `{other}` (expected 'rotatable', 'spherical', 'orthogonal', or positive float)"
            ))),
        };
    }
    if let Ok(v) = val.extract::<f64>() {
        return Ok(CcdAlpha::Custom(v));
    }
    Err(PyTypeError::new_err(
        "`alpha` must be 'rotatable', 'spherical', 'orthogonal', or a positive float",
    ))
}

fn parse_ccd_kind(kind: &str, alpha: CcdAlpha) -> PyResult<CcdKind> {
    match kind.to_ascii_lowercase().as_str() {
        "circumscribed" | "ccc" => Ok(CcdKind::Circumscribed(alpha)),
        "face_centered" | "face-centered" | "ccf" => Ok(CcdKind::FaceCentered),
        "inscribed" | "cci" => Ok(CcdKind::Inscribed),
        other => Err(PyValueError::new_err(format!(
            "invalid CCD kind `{other}` (expected 'circumscribed', 'face_centered', or 'inscribed')"
        ))),
    }
}

fn parse_design_model(name: &str) -> PyResult<DesignModel> {
    match name.to_ascii_lowercase().as_str() {
        "linear" | "main" => Ok(DesignModel::Linear),
        "interaction" | "interactions" | "2fi" => Ok(DesignModel::Interaction),
        "quadratic" | "quad" | "rsm" | "second_order" | "second-order" => {
            Ok(DesignModel::Quadratic)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid design model `{other}` (expected 'linear', 'interaction', or 'quadratic')"
        ))),
    }
}

fn parse_optimality_criterion(name: &str) -> PyResult<OptimalityCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "d" | "d_optimal" | "d-optimal" => Ok(OptimalityCriterion::D),
        "a" | "a_optimal" | "a-optimal" => Ok(OptimalityCriterion::A),
        "i" | "i_optimal" | "i-optimal" | "iv" => Ok(OptimalityCriterion::I),
        other => Err(PyValueError::new_err(format!(
            "invalid optimality criterion `{other}` (expected 'd', 'a', or 'i')"
        ))),
    }
}

const FRACTIONAL_FACTORIAL_KEYS: &[&str] = &[
    "design",
    "k",
    "p",
    "generators",
    "defining_words",
    "word_length_pattern",
    "resolution",
    "aliases",
];

/// Frozen regular 2^(k-p) fractional factorial design handle.
#[pyclass(
    frozen,
    mapping,
    name = "FractionalFactorialResult",
    module = "statoxide.stats"
)]
struct PyFractionalFactorialResult {
    inner: FractionalFactorialResult,
}

impl PyReadonlyMapping for PyFractionalFactorialResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(FRACTIONAL_FACTORIAL_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("design", mat_to_pyarray2(py, self.inner.design.as_ref())?)?;
        out.set_item("k", self.inner.k)?;
        out.set_item("p", self.inner.p)?;
        out.set_item("generators", self.inner.generators.clone())?;
        out.set_item("defining_words", self.inner.defining_words.clone())?;
        out.set_item(
            "word_length_pattern",
            self.inner.word_length_pattern.clone(),
        )?;
        out.set_item("resolution", self.inner.resolution)?;
        out.set_item("aliases", self.inner.aliases.clone())?;
        Ok(out)
    }
}

#[pymethods]
impl PyFractionalFactorialResult {
    #[getter]
    fn design<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.design.as_ref())
    }

    #[getter]
    fn k(&self) -> usize {
        self.inner.k
    }

    #[getter]
    fn p(&self) -> usize {
        self.inner.p
    }

    #[getter]
    fn generators(&self) -> Vec<u64> {
        self.inner.generators.clone()
    }

    #[getter]
    fn defining_words(&self) -> Vec<u64> {
        self.inner.defining_words.clone()
    }

    #[getter]
    fn word_length_pattern(&self) -> Vec<usize> {
        self.inner.word_length_pattern.clone()
    }

    #[getter]
    fn resolution(&self) -> usize {
        self.inner.resolution
    }

    #[getter]
    fn aliases(&self) -> Vec<Vec<u64>> {
        self.inner.aliases.clone()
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
            "FractionalFactorialResult(k={}, p={}, n_runs={}, resolution={})",
            self.inner.k,
            self.inner.p,
            self.inner.design.nrows(),
            self.inner.resolution
        )
    }
}

const CCD_RESULT_KEYS: &[&str] = &["design", "alpha", "n_factorial", "n_axial", "n_center"];

/// Frozen Central Composite Design (CCC / CCF / CCI) result handle.
#[pyclass(frozen, mapping, name = "CcdResult", module = "statoxide.stats")]
struct PyCcdResult {
    inner: CcdResult,
}

impl PyReadonlyMapping for PyCcdResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CCD_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("design", mat_to_pyarray2(py, self.inner.design.as_ref())?)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("n_factorial", self.inner.n_factorial)?;
        out.set_item("n_axial", self.inner.n_axial)?;
        out.set_item("n_center", self.inner.n_center)?;
        Ok(out)
    }
}

#[pymethods]
impl PyCcdResult {
    #[getter]
    fn design<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.design.as_ref())
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn n_factorial(&self) -> usize {
        self.inner.n_factorial
    }

    #[getter]
    fn n_axial(&self) -> usize {
        self.inner.n_axial
    }

    #[getter]
    fn n_center(&self) -> usize {
        self.inner.n_center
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
            "CcdResult(n_runs={}, k={}, alpha={:.4})",
            self.inner.design.nrows(),
            self.inner.design.ncols(),
            self.inner.alpha
        )
    }
}

const OPTIMAL_DESIGN_KEYS: &[&str] = &[
    "selected_indices",
    "design",
    "info_matrix",
    "d_eff",
    "a_eff",
    "g_eff",
    "i_crit",
    "log_det",
    "trace_inv",
    "iterations",
];

/// Frozen Fedorov row-exchange D-/A-/I-optimal experimental design handle.
#[pyclass(
    frozen,
    mapping,
    name = "OptimalDesignResult",
    module = "statoxide.stats"
)]
struct PyOptimalDesignResult {
    inner: OptimalDesignResult,
}

impl PyReadonlyMapping for PyOptimalDesignResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(OPTIMAL_DESIGN_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "selected_indices",
            vec_usize_to_pyarray1(py, self.inner.selected_indices.clone())?,
        )?;
        out.set_item("design", mat_to_pyarray2(py, self.inner.design.as_ref())?)?;
        out.set_item(
            "info_matrix",
            mat_to_pyarray2(py, self.inner.info_matrix.as_ref())?,
        )?;
        out.set_item("d_eff", self.inner.d_eff)?;
        out.set_item("a_eff", self.inner.a_eff)?;
        out.set_item("g_eff", self.inner.g_eff)?;
        out.set_item("i_crit", self.inner.i_crit)?;
        out.set_item("log_det", self.inner.log_det)?;
        out.set_item("trace_inv", self.inner.trace_inv)?;
        out.set_item("iterations", self.inner.iterations)?;
        Ok(out)
    }
}

#[pymethods]
impl PyOptimalDesignResult {
    #[getter]
    fn selected_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.selected_indices.clone())
    }

    #[getter]
    fn design<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.design.as_ref())
    }

    #[getter]
    fn info_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.info_matrix.as_ref())
    }

    #[getter]
    fn d_eff(&self) -> f64 {
        self.inner.d_eff
    }

    #[getter]
    fn a_eff(&self) -> f64 {
        self.inner.a_eff
    }

    #[getter]
    fn g_eff(&self) -> f64 {
        self.inner.g_eff
    }

    #[getter]
    fn i_crit(&self) -> f64 {
        self.inner.i_crit
    }

    #[getter]
    fn log_det(&self) -> f64 {
        self.inner.log_det
    }

    #[getter]
    fn trace_inv(&self) -> f64 {
        self.inner.trace_inv
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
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
            "OptimalDesignResult(n_runs={}, p={}, d_eff={:.4}, a_eff={:.4}, i_crit={:.4})",
            self.inner.design.nrows(),
            self.inner.design.ncols(),
            self.inner.d_eff,
            self.inner.a_eff,
            self.inner.i_crit
        )
    }
}

/// General multi-level full factorial design coded linearly onto [-1, 1] in Yates order.
#[pyfunction]
fn full_factorial<'py>(
    py: Python<'py>,
    levels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let lv = extract_usize_vec_no_bool(levels, "levels")?;
    let mat = py
        .detach(|| so_stats::full_factorial(&lv))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Two-level 2^k full factorial design coded in {-1, +1} in standard Yates order.
#[pyfunction]
fn full_factorial_2level<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mat = py
        .detach(|| so_stats::full_factorial_2level(k))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Regular 2^(k-p) fractional factorial design with word-length pattern, resolution, and aliases.
#[pyfunction]
#[pyo3(signature = (k, p, generators = None))]
fn fractional_factorial(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] p: usize,
    generators: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyFractionalFactorialResult> {
    let gen_opt = match generators {
        Some(obj) if !obj.is_none() => Some(extract_u64_vec_no_bool(obj, "generators")?),
        _ => None,
    };
    let inner = py
        .detach(|| so_stats::fractional_factorial(k, p, gen_opt.as_deref()))
        .map_err(so_err_to_py)?;
    Ok(PyFractionalFactorialResult { inner })
}

/// Orthogonal Hadamard Plackett-Burman screening design for k two-level factors.
#[pyfunction]
fn plackett_burman<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mat = py
        .detach(|| so_stats::plackett_burman(k))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Central Composite Design (CCC, CCF, or CCI) for k >= 2 factors.
#[pyfunction]
#[pyo3(signature = (k, kind = "circumscribed", alpha = None, n_center = 4, fraction_p = 0))]
fn central_composite(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
    kind: &str,
    alpha: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_center: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] fraction_p: usize,
) -> PyResult<PyCcdResult> {
    let ccd_alpha = parse_ccd_alpha(alpha)?;
    let ccd_kind = parse_ccd_kind(kind, ccd_alpha)?;
    let inner = py
        .detach(|| so_stats::central_composite(k, ccd_kind, n_center, fraction_p))
        .map_err(so_err_to_py)?;
    Ok(PyCcdResult { inner })
}

/// Box-Behnken three-level response-surface design for k >= 3 factors.
#[pyfunction]
#[pyo3(signature = (k, n_center = 3))]
fn box_behnken<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_center: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mat = py
        .detach(|| so_stats::box_behnken(k, n_center))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Expand a factor candidate matrix into a linear, interaction, or quadratic polynomial design matrix.
#[pyfunction]
#[pyo3(signature = (factors, model = "quadratic"))]
fn expand_design_model<'py>(
    py: Python<'py>,
    factors: &Bound<'py, PyAny>,
    model: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let fh = extract_design_2d_no_bool(factors, "factors")?;
    let fr = fh.as_mat_ref()?;
    let dm = parse_design_model(model)?;
    let mat = py
        .detach(|| so_stats::expand_design_model(fr, dm))
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, mat.as_ref())
}

/// Multi-start Fedorov row-exchange D-, A-, or I-optimal experimental design (`AlgDesign::optFederov` parity).
#[pyfunction]
#[pyo3(signature = (candidates, n_runs, criterion = "d", n_starts = 16, max_iter = 200, seed = 42, moment_matrix = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches OptimalDesignConfig plus optional moment_matrix"
)]
fn optimal_design(
    py: Python<'_>,
    candidates: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_runs: usize,
    criterion: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_starts: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    moment_matrix: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyOptimalDesignResult> {
    let ch = extract_design_2d_no_bool(candidates, "candidates")?;
    let cr = ch.as_mat_ref()?;
    let mm_holder = match moment_matrix {
        Some(obj) if !obj.is_none() => Some(extract_design_2d_no_bool(obj, "moment_matrix")?),
        _ => None,
    };
    let mm_ref = match &mm_holder {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = OptimalDesignConfig::new(n_runs)
        .with_criterion(parse_optimality_criterion(criterion)?)
        .with_n_starts(n_starts)
        .with_max_iter(max_iter)
        .with_seed(seed);
    let inner = py
        .detach(|| so_stats::optimal_design(cr, &cfg, mm_ref))
        .map_err(so_err_to_py)?;
    Ok(PyOptimalDesignResult { inner })
}

// ----------------------------------------------------------------------------
// 12D. Statistical Process Control (SPC), Capability & Gage R&R
// ----------------------------------------------------------------------------

fn parse_spc_rule_preset(name: &str) -> PyResult<SpcRulePreset> {
    match name.to_ascii_lowercase().as_str() {
        "qcc" => Ok(SpcRulePreset::Qcc),
        "western_electric" | "western-electric" | "weco" | "we" => {
            Ok(SpcRulePreset::WesternElectric)
        }
        "nelson" => Ok(SpcRulePreset::Nelson),
        other => Err(PyValueError::new_err(format!(
            "invalid SPC rule preset `{other}` (expected 'qcc', 'western_electric', or 'nelson')"
        ))),
    }
}

fn parse_spc_phase(name: &str) -> PyResult<SpcPhase> {
    match name.to_ascii_lowercase().as_str() {
        "phase_i" | "phase-i" | "phase1" | "phase_1" | "i" | "1" => Ok(SpcPhase::PhaseI),
        "phase_ii" | "phase-ii" | "phase2" | "phase_2" | "ii" | "2" => Ok(SpcPhase::PhaseII),
        other => Err(PyValueError::new_err(format!(
            "invalid SPC phase `{other}` (expected 'phase_i' or 'phase_ii')"
        ))),
    }
}

fn spc_phase_label(phase: SpcPhase) -> &'static str {
    match phase {
        SpcPhase::PhaseI => "phase_i",
        SpcPhase::PhaseII => "phase_ii",
    }
}

const SPC_CONSTANTS_KEYS: &[&str] = &[
    "n",
    "c4",
    "d2",
    "d3",
    "a2",
    "a3",
    "b3",
    "b4",
    "d3_factor",
    "d4_factor",
];

/// Frozen normal-theory SPC unbiasing constants and 3-sigma Shewhart factors handle.
#[pyclass(frozen, mapping, name = "SpcConstants", module = "statoxide.stats")]
struct PySpcConstants {
    inner: SpcConstants,
}

impl PyReadonlyMapping for PySpcConstants {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SPC_CONSTANTS_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n", self.inner.n)?;
        out.set_item("c4", self.inner.c4)?;
        out.set_item("d2", self.inner.d2)?;
        out.set_item("d3", self.inner.d3)?;
        out.set_item("a2", self.inner.a2)?;
        out.set_item("a3", self.inner.a3)?;
        out.set_item("b3", self.inner.b3)?;
        out.set_item("b4", self.inner.b4)?;
        out.set_item("d3_factor", self.inner.d3_factor)?;
        out.set_item("d4_factor", self.inner.d4_factor)?;
        Ok(out)
    }
}

#[pymethods]
impl PySpcConstants {
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    #[getter]
    fn c4(&self) -> f64 {
        self.inner.c4
    }

    #[getter]
    fn d2(&self) -> f64 {
        self.inner.d2
    }

    #[getter]
    fn d3(&self) -> f64 {
        self.inner.d3
    }

    #[getter]
    fn a2(&self) -> f64 {
        self.inner.a2
    }

    #[getter]
    fn a3(&self) -> f64 {
        self.inner.a3
    }

    #[getter]
    fn b3(&self) -> f64 {
        self.inner.b3
    }

    #[getter]
    fn b4(&self) -> f64 {
        self.inner.b4
    }

    #[getter]
    fn d3_factor(&self) -> f64 {
        self.inner.d3_factor
    }

    #[getter]
    fn d4_factor(&self) -> f64 {
        self.inner.d4_factor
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
            "SpcConstants(n={}, c4={:.6}, d2={:.6}, d3={:.6})",
            self.inner.n, self.inner.c4, self.inner.d2, self.inner.d3
        )
    }
}

const SHEWHART_CHART_KEYS: &[&str] = &[
    "values",
    "center",
    "lcl",
    "ucl",
    "sigma_hat",
    "out_of_control",
];

/// Frozen single Shewhart control chart result handle.
#[pyclass(
    frozen,
    mapping,
    name = "ShewhartChartResult",
    module = "statoxide.stats"
)]
struct PyShewhartChartResult {
    inner: ShewhartChartResult,
}

impl PyReadonlyMapping for PyShewhartChartResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SHEWHART_CHART_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("values", vec_f64_to_pyarray1(py, self.inner.values.clone()))?;
        out.set_item("center", self.inner.center)?;
        out.set_item("lcl", vec_f64_to_pyarray1(py, self.inner.lcl.clone()))?;
        out.set_item("ucl", vec_f64_to_pyarray1(py, self.inner.ucl.clone()))?;
        out.set_item("sigma_hat", self.inner.sigma_hat)?;
        out.set_item(
            "out_of_control",
            vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyShewhartChartResult {
    #[getter]
    fn values_data<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.values.clone())
    }

    #[getter]
    fn center(&self) -> f64 {
        self.inner.center
    }

    #[getter]
    fn lcl<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.lcl.clone())
    }

    #[getter]
    fn ucl<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.ucl.clone())
    }

    #[getter]
    fn sigma_hat(&self) -> f64 {
        self.inner.sigma_hat
    }

    #[getter]
    fn out_of_control<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())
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
            "ShewhartChartResult(n={}, center={:.4}, sigma_hat={:.4}, n_ooc={})",
            self.inner.values.len(),
            self.inner.center,
            self.inner.sigma_hat,
            self.inner.out_of_control.len()
        )
    }
}

const DUAL_SHEWHART_KEYS: &[&str] = &["primary", "dispersion"];

/// Frozen paired location + dispersion Shewhart chart handle (`Xbar-R`, `Xbar-S`, `I-MR`).
#[pyclass(
    frozen,
    mapping,
    name = "DualShewhartResult",
    module = "statoxide.stats"
)]
struct PyDualShewhartResult {
    inner: DualShewhartResult,
}

impl PyReadonlyMapping for PyDualShewhartResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DUAL_SHEWHART_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "primary",
            PyShewhartChartResult {
                inner: self.inner.primary.clone(),
            },
        )?;
        out.set_item(
            "dispersion",
            PyShewhartChartResult {
                inner: self.inner.dispersion.clone(),
            },
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyDualShewhartResult {
    #[getter]
    fn primary(&self) -> PyShewhartChartResult {
        PyShewhartChartResult {
            inner: self.inner.primary.clone(),
        }
    }

    #[getter]
    fn dispersion(&self) -> PyShewhartChartResult {
        PyShewhartChartResult {
            inner: self.inner.dispersion.clone(),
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
        default: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default.as_ref())
    }

    fn __repr__(&self) -> String {
        format!(
            "DualShewhartResult(primary_center={:.4}, dispersion_center={:.4})",
            self.inner.primary.center, self.inner.dispersion.center
        )
    }
}

const EWMA_CHART_KEYS: &[&str] = &[
    "ewma",
    "target",
    "sigma",
    "lcl",
    "ucl",
    "out_of_control",
    "lam",
    "l_factor",
];

/// Frozen EWMA control chart result handle (`qcc::ewma` parity).
#[pyclass(frozen, mapping, name = "EwmaChartResult", module = "statoxide.stats")]
struct PyEwmaChartResult {
    inner: EwmaChartResult,
}

impl PyReadonlyMapping for PyEwmaChartResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(EWMA_CHART_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("ewma", vec_f64_to_pyarray1(py, self.inner.ewma.clone()))?;
        out.set_item("target", self.inner.target)?;
        out.set_item("sigma", self.inner.sigma)?;
        out.set_item("lcl", vec_f64_to_pyarray1(py, self.inner.lcl.clone()))?;
        out.set_item("ucl", vec_f64_to_pyarray1(py, self.inner.ucl.clone()))?;
        out.set_item(
            "out_of_control",
            vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())?,
        )?;
        out.set_item("lam", self.inner.lambda)?;
        out.set_item("l_factor", self.inner.l_factor)?;
        Ok(out)
    }
}

#[pymethods]
impl PyEwmaChartResult {
    #[getter]
    fn ewma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.ewma.clone())
    }

    #[getter]
    fn target(&self) -> f64 {
        self.inner.target
    }

    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }

    #[getter]
    fn lcl<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.lcl.clone())
    }

    #[getter]
    fn ucl<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.ucl.clone())
    }

    #[getter]
    fn out_of_control<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())
    }

    #[getter]
    fn lam(&self) -> f64 {
        self.inner.lambda
    }

    #[getter]
    fn l_factor(&self) -> f64 {
        self.inner.l_factor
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
            "EwmaChartResult(n={}, target={:.4}, lam={:.3}, n_ooc={})",
            self.inner.ewma.len(),
            self.inner.target,
            self.inner.lambda,
            self.inner.out_of_control.len()
        )
    }
}

const CUSUM_CHART_KEYS: &[&str] = &[
    "c_plus",
    "c_minus",
    "target",
    "sigma",
    "k_slack",
    "h_limit",
    "upper_alarms",
    "lower_alarms",
    "out_of_control",
];

/// Frozen two-sided standardized tabular CUSUM control chart handle (`qcc::cusum` parity).
#[pyclass(frozen, mapping, name = "CusumChartResult", module = "statoxide.stats")]
struct PyCusumChartResult {
    inner: CusumChartResult,
}

impl PyReadonlyMapping for PyCusumChartResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CUSUM_CHART_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("c_plus", vec_f64_to_pyarray1(py, self.inner.c_plus.clone()))?;
        out.set_item(
            "c_minus",
            vec_f64_to_pyarray1(py, self.inner.c_minus.clone()),
        )?;
        out.set_item("target", self.inner.target)?;
        out.set_item("sigma", self.inner.sigma)?;
        out.set_item("k_slack", self.inner.k_slack)?;
        out.set_item("h_limit", self.inner.h_limit)?;
        out.set_item(
            "upper_alarms",
            vec_usize_to_pyarray1(py, self.inner.upper_alarms.clone())?,
        )?;
        out.set_item(
            "lower_alarms",
            vec_usize_to_pyarray1(py, self.inner.lower_alarms.clone())?,
        )?;
        out.set_item(
            "out_of_control",
            vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyCusumChartResult {
    #[getter]
    fn c_plus<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.c_plus.clone())
    }

    #[getter]
    fn c_minus<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.c_minus.clone())
    }

    #[getter]
    fn target(&self) -> f64 {
        self.inner.target
    }

    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }

    #[getter]
    fn k_slack(&self) -> f64 {
        self.inner.k_slack
    }

    #[getter]
    fn h_limit(&self) -> f64 {
        self.inner.h_limit
    }

    #[getter]
    fn upper_alarms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.upper_alarms.clone())
    }

    #[getter]
    fn lower_alarms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.lower_alarms.clone())
    }

    #[getter]
    fn out_of_control<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())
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
            "CusumChartResult(n={}, k_slack={:.3}, h_limit={:.3}, n_ooc={})",
            self.inner.c_plus.len(),
            self.inner.k_slack,
            self.inner.h_limit,
            self.inner.out_of_control.len()
        )
    }
}

const HOTELLING_T2_KEYS: &[&str] = &[
    "t2",
    "ucl",
    "out_of_control",
    "mean",
    "cov",
    "phase",
    "n_ref_subgroups",
    "subgroup_size",
];

/// Frozen multivariate Hotelling T^2 control chart result handle.
#[pyclass(
    frozen,
    mapping,
    name = "HotellingT2Result",
    module = "statoxide.stats"
)]
struct PyHotellingT2Result {
    inner: HotellingT2Result,
}

impl PyReadonlyMapping for PyHotellingT2Result {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(HOTELLING_T2_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("t2", vec_f64_to_pyarray1(py, self.inner.t2.clone()))?;
        out.set_item("ucl", self.inner.ucl)?;
        out.set_item(
            "out_of_control",
            vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())?,
        )?;
        out.set_item("mean", vec_f64_to_pyarray1(py, self.inner.mean.clone()))?;
        out.set_item("cov", mat_to_pyarray2(py, self.inner.cov.as_ref())?)?;
        out.set_item("phase", spc_phase_label(self.inner.phase))?;
        out.set_item("n_ref_subgroups", self.inner.n_ref_subgroups)?;
        out.set_item("subgroup_size", self.inner.subgroup_size)?;
        Ok(out)
    }
}

#[pymethods]
impl PyHotellingT2Result {
    #[getter]
    fn t2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t2.clone())
    }

    #[getter]
    fn ucl(&self) -> f64 {
        self.inner.ucl
    }

    #[getter]
    fn out_of_control<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())
    }

    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.mean.clone())
    }

    #[getter]
    fn cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.cov.as_ref())
    }

    #[getter]
    fn phase(&self) -> &'static str {
        spc_phase_label(self.inner.phase)
    }

    #[getter]
    fn n_ref_subgroups(&self) -> usize {
        self.inner.n_ref_subgroups
    }

    #[getter]
    fn subgroup_size(&self) -> usize {
        self.inner.subgroup_size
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
            "HotellingT2Result(n={}, ucl={:.4}, phase={:?}, n_ooc={})",
            self.inner.t2.len(),
            self.inner.ucl,
            spc_phase_label(self.inner.phase),
            self.inner.out_of_control.len()
        )
    }
}

const MEWMA_CHART_KEYS: &[&str] = &["t2", "ucl", "out_of_control", "r"];

/// Frozen Lowry-Woodall Multivariate EWMA (MEWMA) control chart handle.
#[pyclass(frozen, mapping, name = "MewmaChartResult", module = "statoxide.stats")]
struct PyMewmaChartResult {
    inner: MewmaChartResult,
}

impl PyReadonlyMapping for PyMewmaChartResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MEWMA_CHART_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("t2", vec_f64_to_pyarray1(py, self.inner.t2.clone()))?;
        out.set_item("ucl", self.inner.ucl)?;
        out.set_item(
            "out_of_control",
            vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())?,
        )?;
        out.set_item("r", self.inner.r)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMewmaChartResult {
    #[getter]
    fn t2<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.t2.clone())
    }

    #[getter]
    fn ucl(&self) -> f64 {
        self.inner.ucl
    }

    #[getter]
    fn out_of_control<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.out_of_control.clone())
    }

    #[getter]
    fn r(&self) -> f64 {
        self.inner.r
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
            "MewmaChartResult(n={}, ucl={:.4}, r={:.3}, n_ooc={})",
            self.inner.t2.len(),
            self.inner.ucl,
            self.inner.r,
            self.inner.out_of_control.len()
        )
    }
}

const CAPABILITY_RESULT_KEYS: &[&str] = &[
    "mean",
    "sigma_within",
    "sigma_overall",
    "df_within",
    "df_overall",
    "cp",
    "cpl",
    "cpu",
    "cpk",
    "cpm",
    "pp",
    "ppl",
    "ppu",
    "ppk",
    "cp_ci",
    "pp_ci",
    "cpk_ci_bissell",
    "cpl_ci_nct",
    "cpu_ci_nct",
    "cpk_ci_exact_nct",
    "ppk_ci_bissell",
];

/// Frozen process capability analysis handle (Cp/Cpk/Cpm/Pp/Ppk + Chi-square, Bissell & NCT CIs).
#[pyclass(frozen, mapping, name = "CapabilityResult", module = "statoxide.stats")]
struct PyCapabilityResult {
    inner: CapabilityResult,
}

impl PyReadonlyMapping for PyCapabilityResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(CAPABILITY_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("mean", self.inner.mean)?;
        out.set_item("sigma_within", self.inner.sigma_within)?;
        out.set_item("sigma_overall", self.inner.sigma_overall)?;
        out.set_item("df_within", self.inner.df_within)?;
        out.set_item("df_overall", self.inner.df_overall)?;
        out.set_item("cp", self.inner.cp)?;
        out.set_item("cpl", self.inner.cpl)?;
        out.set_item("cpu", self.inner.cpu)?;
        out.set_item("cpk", self.inner.cpk)?;
        out.set_item("cpm", self.inner.cpm)?;
        out.set_item("pp", self.inner.pp)?;
        out.set_item("ppl", self.inner.ppl)?;
        out.set_item("ppu", self.inner.ppu)?;
        out.set_item("ppk", self.inner.ppk)?;
        out.set_item("cp_ci", conf_int_to_dict(py, self.inner.cp_ci)?)?;
        out.set_item("pp_ci", conf_int_to_dict(py, self.inner.pp_ci)?)?;
        out.set_item(
            "cpk_ci_bissell",
            conf_int_to_dict(py, self.inner.cpk_ci_bissell)?,
        )?;
        out.set_item("cpl_ci_nct", conf_int_to_dict(py, self.inner.cpl_ci_nct)?)?;
        out.set_item("cpu_ci_nct", conf_int_to_dict(py, self.inner.cpu_ci_nct)?)?;
        out.set_item(
            "cpk_ci_exact_nct",
            conf_int_to_dict(py, self.inner.cpk_ci_exact_nct)?,
        )?;
        out.set_item(
            "ppk_ci_bissell",
            conf_int_to_dict(py, self.inner.ppk_ci_bissell)?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyCapabilityResult {
    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean
    }

    #[getter]
    fn sigma_within(&self) -> f64 {
        self.inner.sigma_within
    }

    #[getter]
    fn sigma_overall(&self) -> f64 {
        self.inner.sigma_overall
    }

    #[getter]
    fn df_within(&self) -> f64 {
        self.inner.df_within
    }

    #[getter]
    fn df_overall(&self) -> f64 {
        self.inner.df_overall
    }

    #[getter]
    fn cp(&self) -> f64 {
        self.inner.cp
    }

    #[getter]
    fn cpl(&self) -> f64 {
        self.inner.cpl
    }

    #[getter]
    fn cpu(&self) -> f64 {
        self.inner.cpu
    }

    #[getter]
    fn cpk(&self) -> f64 {
        self.inner.cpk
    }

    #[getter]
    fn cpm(&self) -> Option<f64> {
        self.inner.cpm
    }

    #[getter]
    fn pp(&self) -> f64 {
        self.inner.pp
    }

    #[getter]
    fn ppl(&self) -> f64 {
        self.inner.ppl
    }

    #[getter]
    fn ppu(&self) -> f64 {
        self.inner.ppu
    }

    #[getter]
    fn ppk(&self) -> f64 {
        self.inner.ppk
    }

    #[getter]
    fn cp_ci<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.cp_ci)
    }

    #[getter]
    fn pp_ci<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.pp_ci)
    }

    #[getter]
    fn cpk_ci_bissell<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.cpk_ci_bissell)
    }

    #[getter]
    fn cpl_ci_nct<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.cpl_ci_nct)
    }

    #[getter]
    fn cpu_ci_nct<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.cpu_ci_nct)
    }

    #[getter]
    fn cpk_ci_exact_nct<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.cpk_ci_exact_nct)
    }

    #[getter]
    fn ppk_ci_bissell<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.ppk_ci_bissell)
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
            "CapabilityResult(cp={:.4}, cpk={:.4}, pp={:.4}, ppk={:.4})",
            self.inner.cp, self.inner.cpk, self.inner.pp, self.inner.ppk
        )
    }
}

const GAGE_RR_KEYS: &[&str] = &[
    "n_parts",
    "n_operators",
    "n_replicates",
    "ss_part",
    "ss_operator",
    "ss_interaction",
    "ss_repeatability",
    "ms_part",
    "ms_operator",
    "ms_interaction",
    "ms_repeatability",
    "f_interaction",
    "p_interaction",
    "interaction_pooled",
    "var_repeatability",
    "var_operator",
    "var_interaction",
    "var_reproducibility",
    "var_grr",
    "var_part",
    "var_total",
    "pct_grr",
    "pct_contribution",
    "ndc",
];

/// Frozen balanced two-way crossed ANOVA Gage R&R result handle (AIAG MSA 4th ed.).
#[pyclass(frozen, mapping, name = "GageRrResult", module = "statoxide.stats")]
struct PyGageRrResult {
    inner: GageRrResult,
}

impl PyReadonlyMapping for PyGageRrResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GAGE_RR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_parts", self.inner.n_parts)?;
        out.set_item("n_operators", self.inner.n_operators)?;
        out.set_item("n_replicates", self.inner.n_replicates)?;
        out.set_item("ss_part", self.inner.ss_part)?;
        out.set_item("ss_operator", self.inner.ss_operator)?;
        out.set_item("ss_interaction", self.inner.ss_interaction)?;
        out.set_item("ss_repeatability", self.inner.ss_repeatability)?;
        out.set_item("ms_part", self.inner.ms_part)?;
        out.set_item("ms_operator", self.inner.ms_operator)?;
        out.set_item("ms_interaction", self.inner.ms_interaction)?;
        out.set_item("ms_repeatability", self.inner.ms_repeatability)?;
        out.set_item("f_interaction", self.inner.f_interaction)?;
        out.set_item("p_interaction", self.inner.p_interaction)?;
        out.set_item("interaction_pooled", self.inner.interaction_pooled)?;
        out.set_item("var_repeatability", self.inner.var_repeatability)?;
        out.set_item("var_operator", self.inner.var_operator)?;
        out.set_item("var_interaction", self.inner.var_interaction)?;
        out.set_item("var_reproducibility", self.inner.var_reproducibility)?;
        out.set_item("var_grr", self.inner.var_grr)?;
        out.set_item("var_part", self.inner.var_part)?;
        out.set_item("var_total", self.inner.var_total)?;
        out.set_item("pct_grr", self.inner.pct_grr)?;
        out.set_item("pct_contribution", self.inner.pct_contribution)?;
        out.set_item("ndc", self.inner.ndc)?;
        Ok(out)
    }
}

#[pymethods]
impl PyGageRrResult {
    #[getter]
    fn n_parts(&self) -> usize {
        self.inner.n_parts
    }

    #[getter]
    fn n_operators(&self) -> usize {
        self.inner.n_operators
    }

    #[getter]
    fn n_replicates(&self) -> usize {
        self.inner.n_replicates
    }

    #[getter]
    fn ss_part(&self) -> f64 {
        self.inner.ss_part
    }

    #[getter]
    fn ss_operator(&self) -> f64 {
        self.inner.ss_operator
    }

    #[getter]
    fn ss_interaction(&self) -> f64 {
        self.inner.ss_interaction
    }

    #[getter]
    fn ss_repeatability(&self) -> f64 {
        self.inner.ss_repeatability
    }

    #[getter]
    fn ms_part(&self) -> f64 {
        self.inner.ms_part
    }

    #[getter]
    fn ms_operator(&self) -> f64 {
        self.inner.ms_operator
    }

    #[getter]
    fn ms_interaction(&self) -> f64 {
        self.inner.ms_interaction
    }

    #[getter]
    fn ms_repeatability(&self) -> f64 {
        self.inner.ms_repeatability
    }

    #[getter]
    fn f_interaction(&self) -> f64 {
        self.inner.f_interaction
    }

    #[getter]
    fn p_interaction(&self) -> f64 {
        self.inner.p_interaction
    }

    #[getter]
    fn interaction_pooled(&self) -> bool {
        self.inner.interaction_pooled
    }

    #[getter]
    fn var_repeatability(&self) -> f64 {
        self.inner.var_repeatability
    }

    #[getter]
    fn var_operator(&self) -> f64 {
        self.inner.var_operator
    }

    #[getter]
    fn var_interaction(&self) -> f64 {
        self.inner.var_interaction
    }

    #[getter]
    fn var_reproducibility(&self) -> f64 {
        self.inner.var_reproducibility
    }

    #[getter]
    fn var_grr(&self) -> f64 {
        self.inner.var_grr
    }

    #[getter]
    fn var_part(&self) -> f64 {
        self.inner.var_part
    }

    #[getter]
    fn var_total(&self) -> f64 {
        self.inner.var_total
    }

    #[getter]
    fn pct_grr(&self) -> f64 {
        self.inner.pct_grr
    }

    #[getter]
    fn pct_contribution(&self) -> f64 {
        self.inner.pct_contribution
    }

    #[getter]
    fn ndc(&self) -> usize {
        self.inner.ndc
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
            "GageRrResult(pct_grr={:.2}%, pct_contribution={:.2}%, ndc={}, pooled={})",
            self.inner.pct_grr,
            self.inner.pct_contribution,
            self.inner.ndc,
            self.inner.interaction_pooled
        )
    }
}

/// Exact normal-theory SPC unbiasing constants (c4, d2, d3) and 3-sigma Shewhart factors.
#[pyfunction]
fn spc_constants(
    py: Python<'_>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n: usize,
) -> PyResult<PySpcConstants> {
    let inner = py
        .detach(|| so_stats::spc_constants(n))
        .map_err(so_err_to_py)?;
    Ok(PySpcConstants { inner })
}

fn extract_scalar_or_vec_f64_no_bool(
    obj: &Bound<'_, PyAny>,
    name: &str,
    broadcast_len: usize,
) -> PyResult<Vec<f64>> {
    reject_numpy_masked(obj, name)?;
    if is_py_or_np_bool(obj) {
        return Err(PyTypeError::new_err(format!(
            "`{name}` must be a float or 1D numeric array, not bool"
        )));
    }
    if obj.len().is_err()
        && let Ok(v) = obj.extract::<f64>()
    {
        return Ok(vec![v; broadcast_len]);
    }
    extract_f64_vec_no_bool(obj, name)
}

/// Evaluate Shewhart run rules (`qcc`, `western_electric`, or `nelson` Rules 1-8).
#[pyfunction]
#[pyo3(signature = (values, center, sigma, preset = "nelson"))]
fn evaluate_spc_rules<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    center: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    preset: &str,
) -> PyResult<Bound<'py, PyList>> {
    let vh = extract_array1_f64_no_bool(values, "values")?;
    let vs = vh.as_slice()?;
    let cs = extract_scalar_or_vec_f64_no_bool(center, "center", vs.len())?;
    let ss = extract_scalar_or_vec_f64_no_bool(sigma, "sigma", vs.len())?;
    let pr = parse_spc_rule_preset(preset)?;
    let viols = py
        .detach(|| so_stats::evaluate_spc_rules(vs, &cs, &ss, pr))
        .map_err(so_err_to_py)?;
    let list = PyList::empty(py);
    for v in viols {
        let d = PyDict::new(py);
        d.set_item("index", v.index)?;
        d.set_item("rule", v.rule)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Shewhart Xbar-R control chart on an (m x n) matrix of subgroups.
#[pyfunction]
fn xbar_r_chart(py: Python<'_>, subgroups: &Bound<'_, PyAny>) -> PyResult<PyDualShewhartResult> {
    let sh = extract_design_2d_no_bool(subgroups, "subgroups")?;
    let sr = sh.as_mat_ref()?;
    let inner = py
        .detach(|| so_stats::xbar_r_chart(sr))
        .map_err(so_err_to_py)?;
    Ok(PyDualShewhartResult { inner })
}

/// Shewhart Xbar-S control chart on an (m x n) matrix of subgroups.
#[pyfunction]
fn xbar_s_chart(py: Python<'_>, subgroups: &Bound<'_, PyAny>) -> PyResult<PyDualShewhartResult> {
    let sh = extract_design_2d_no_bool(subgroups, "subgroups")?;
    let sr = sh.as_mat_ref()?;
    let inner = py
        .detach(|| so_stats::xbar_s_chart(sr))
        .map_err(so_err_to_py)?;
    Ok(PyDualShewhartResult { inner })
}

/// Individuals and Moving Range (I-MR, span 2) Shewhart chart.
#[pyfunction]
fn i_mr_chart(py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<PyDualShewhartResult> {
    let vh = extract_array1_f64_no_bool(values, "values")?;
    let vs = vh.as_slice()?;
    let inner = py
        .detach(|| so_stats::i_mr_chart(vs))
        .map_err(so_err_to_py)?;
    Ok(PyDualShewhartResult { inner })
}

/// Attribute p-chart for fraction nonconforming with variable subgroup sizes.
#[pyfunction]
fn p_chart(
    py: Python<'_>,
    defects: &Bound<'_, PyAny>,
    sample_sizes: &Bound<'_, PyAny>,
) -> PyResult<PyShewhartChartResult> {
    let d = extract_usize_vec_no_bool(defects, "defects")?;
    let n = extract_usize_vec_no_bool(sample_sizes, "sample_sizes")?;
    let inner = py
        .detach(|| so_stats::p_chart(&d, &n))
        .map_err(so_err_to_py)?;
    Ok(PyShewhartChartResult { inner })
}

/// Attribute np-chart for count of nonconforming units under constant subgroup size.
#[pyfunction]
fn np_chart(
    py: Python<'_>,
    defects: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] sample_size: usize,
) -> PyResult<PyShewhartChartResult> {
    let d = extract_usize_vec_no_bool(defects, "defects")?;
    let inner = py
        .detach(|| so_stats::np_chart(&d, sample_size))
        .map_err(so_err_to_py)?;
    Ok(PyShewhartChartResult { inner })
}

/// Attribute c-chart for count of defects per constant inspection unit.
#[pyfunction]
fn c_chart(py: Python<'_>, counts: &Bound<'_, PyAny>) -> PyResult<PyShewhartChartResult> {
    let c = extract_usize_vec_no_bool(counts, "counts")?;
    let inner = py.detach(|| so_stats::c_chart(&c)).map_err(so_err_to_py)?;
    Ok(PyShewhartChartResult { inner })
}

/// Attribute u-chart for defects per unit across variable inspection areas/sizes.
#[pyfunction]
fn u_chart(
    py: Python<'_>,
    counts: &Bound<'_, PyAny>,
    units: &Bound<'_, PyAny>,
) -> PyResult<PyShewhartChartResult> {
    let c = extract_usize_vec_no_bool(counts, "counts")?;
    let uh = extract_array1_f64_no_bool(units, "units")?;
    let us = uh.as_slice()?;
    let inner = py
        .detach(|| so_stats::u_chart(&c, us))
        .map_err(so_err_to_py)?;
    Ok(PyShewhartChartResult { inner })
}

/// EWMA control chart with exact time-varying variance limits (`qcc::ewma` parity).
#[pyfunction]
#[pyo3(signature = (values, lam = 0.2, l_factor = 3.0, target = None, sigma = None))]
fn ewma_chart(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] lam: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] l_factor: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] target: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] sigma: Option<f64>,
) -> PyResult<PyEwmaChartResult> {
    let vh = extract_array1_f64_no_bool(values, "values")?;
    let vs = vh.as_slice()?;
    let inner = py
        .detach(|| so_stats::ewma_chart(vs, lam, l_factor, target, sigma))
        .map_err(so_err_to_py)?;
    Ok(PyEwmaChartResult { inner })
}

/// Two-sided standardized tabular CUSUM control chart (`qcc::cusum` parity).
#[pyfunction]
#[pyo3(signature = (values, k_slack = 0.5, h_limit = 5.0, target = None, sigma = None))]
fn cusum_chart(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] k_slack: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] h_limit: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] target: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] sigma: Option<f64>,
) -> PyResult<PyCusumChartResult> {
    let vh = extract_array1_f64_no_bool(values, "values")?;
    let vs = vh.as_slice()?;
    let inner = py
        .detach(|| so_stats::cusum_chart(vs, k_slack, h_limit, target, sigma))
        .map_err(so_err_to_py)?;
    Ok(PyCusumChartResult { inner })
}

/// Multivariate Hotelling T^2 control chart for individuals or rational subgroups (Phase I / Phase II).
#[pyfunction]
#[pyo3(signature = (data, subgroup_size = 1, phase = "phase_i", alpha = 0.05, reference_data = None))]
fn hotelling_t2_chart(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] subgroup_size: usize,
    phase: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    reference_data: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHotellingT2Result> {
    let dh = extract_design_2d_no_bool(data, "data")?;
    let dr = dh.as_mat_ref()?;
    let rh = match reference_data {
        Some(obj) if !obj.is_none() => Some(extract_design_2d_no_bool(obj, "reference_data")?),
        _ => None,
    };
    let rr = match &rh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let ph = parse_spc_phase(phase)?;
    let inner = py
        .detach(|| so_stats::hotelling_t2_chart(dr, subgroup_size, ph, alpha, rr))
        .map_err(so_err_to_py)?;
    Ok(PyHotellingT2Result { inner })
}

/// Lowry-Woodall Multivariate EWMA (MEWMA) control chart.
#[pyfunction]
#[pyo3(signature = (data, r, mu_0, sigma_0, h_limit = None, alpha = 0.05))]
fn mewma_chart(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] r: f64,
    mu_0: &Bound<'_, PyAny>,
    sigma_0: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] h_limit: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyMewmaChartResult> {
    let dh = extract_design_2d_no_bool(data, "data")?;
    let dr = dh.as_mat_ref()?;
    let mh = extract_array1_f64_no_bool(mu_0, "mu_0")?;
    let ms = mh.as_slice()?;
    let sh = extract_design_2d_no_bool(sigma_0, "sigma_0")?;
    let sr = sh.as_mat_ref()?;
    let inner = py
        .detach(|| so_stats::mewma_chart(dr, r, ms, sr, h_limit, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyMewmaChartResult { inner })
}

/// Process capability indices (Cp, Cpl, Cpu, Cpk, Cpm, Pp, Ppk) with Chi-square, Bissell & NCT CIs.
#[pyfunction]
#[pyo3(signature = (data, lsl, usl, target = None, sigma_within = None, df_within = None, alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches process_capability specification limits, optional target, sigma_within/df_within, and alpha"
)]
fn process_capability(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] lsl: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] usl: f64,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] target: Option<f64>,
    sigma_within: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] df_within: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<PyCapabilityResult> {
    let dh = extract_array1_f64_no_bool(data, "data")?;
    let ds = dh.as_slice()?;
    let sw_opt = match sigma_within {
        None => {
            if df_within.is_some() {
                return Err(PyValueError::new_err(
                    "`df_within` requires `sigma_within` to be specified",
                ));
            }
            None
        }
        Some(obj) if obj.is_none() => {
            if df_within.is_some() {
                return Err(PyValueError::new_err(
                    "`df_within` requires `sigma_within` to be specified",
                ));
            }
            None
        }
        Some(obj) => {
            if is_py_or_np_bool(obj) {
                return Err(PyTypeError::new_err(
                    "`sigma_within` must be a float or (sigma, df) pair, not bool",
                ));
            }
            if let Ok(sw) = obj.extract::<f64>() {
                let dfw = df_within.unwrap_or_else(|| (ds.len().saturating_sub(1)) as f64);
                Some((sw, dfw))
            } else {
                if df_within.is_some() {
                    return Err(PyValueError::new_err(
                        "pass either `sigma_within=(sigma, df)` or `sigma_within=sigma, df_within=df`, not both",
                    ));
                }
                let pair = extract_f64_pair_no_bool(obj, "sigma_within")?;
                Some(pair)
            }
        }
    };
    let inner = py
        .detach(|| so_stats::process_capability(ds, lsl, usl, target, sw_opt, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyCapabilityResult { inner })
}

/// Balanced two-way crossed ANOVA Gage R&R study (AIAG MSA 4th edition).
///
/// Accepts either a 3D array of shape `(n_parts, n_operators, n_replicates)` or a 1D flat
/// C-order array with explicit `n_parts`, `n_operators`, and `n_replicates`.
#[pyfunction]
#[pyo3(signature = (measurements, n_parts = None, n_operators = None, n_replicates = None, alpha_interaction = Some(0.25)))]
fn gage_rr_anova(
    py: Python<'_>,
    measurements: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_parts: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_operators: Option<usize>,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] n_replicates: Option<usize>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] alpha_interaction: Option<f64>,
) -> PyResult<PyGageRrResult> {
    reject_numpy_masked(measurements, "measurements")?;
    if is_py_or_np_bool(measurements)
        || measurements.extract::<PyReadonlyArray3<'_, bool>>().is_ok()
    {
        return Err(PyTypeError::new_err(
            "`measurements` must be numeric, not bool",
        ));
    }
    if let Ok(arr3) = measurements.extract::<PyReadonlyArray3<'_, f64>>() {
        let shape = arr3.shape();
        let (p, o, r) = (shape[0], shape[1], shape[2]);
        if let Some(ep) = n_parts
            && ep != p
        {
            return Err(PyValueError::new_err(format!(
                "n_parts ({ep}) does not match 3D array axis 0 ({p})"
            )));
        }
        if let Some(eo) = n_operators
            && eo != o
        {
            return Err(PyValueError::new_err(format!(
                "n_operators ({eo}) does not match 3D array axis 1 ({o})"
            )));
        }
        if let Some(er) = n_replicates
            && er != r
        {
            return Err(PyValueError::new_err(format!(
                "n_replicates ({er}) does not match 3D array axis 2 ({r})"
            )));
        }
        let owned: Vec<f64> = if arr3.is_c_contiguous()
            && let Ok(s) = arr3.as_slice()
        {
            s.to_vec()
        } else {
            let v = arr3.as_array();
            let mut flat = Vec::with_capacity(p * o * r);
            for pi in 0..p {
                for oi in 0..o {
                    for ri in 0..r {
                        flat.push(v[(pi, oi, ri)]);
                    }
                }
            }
            flat
        };
        let inner = py
            .detach(|| so_stats::gage_rr_anova(&owned, p, o, r, alpha_interaction))
            .map_err(so_err_to_py)?;
        return Ok(PyGageRrResult { inner });
    }
    let (Some(p), Some(o), Some(r)) = (n_parts, n_operators, n_replicates) else {
        return Err(PyValueError::new_err(
            "1D `measurements` requires explicit `n_parts`, `n_operators`, and `n_replicates` (or pass a 3D float64 array)",
        ));
    };
    let mh = extract_array1_f64_no_bool(measurements, "measurements")?;
    let ms = mh.as_slice()?;
    let inner = py
        .detach(|| so_stats::gage_rr_anova(ms, p, o, r, alpha_interaction))
        .map_err(so_err_to_py)?;
    Ok(PyGageRrResult { inner })
}

// ----------------------------------------------------------------------------
// 12E. Two-Sample Distances, Kernel MMD & Optimal Transport (OT)
// ----------------------------------------------------------------------------

fn parse_mmd_kernel(
    kernel: &str,
    sigma: Option<f64>,
    degree: u32,
    gamma: f64,
    coef0: f64,
) -> PyResult<MmdKernel> {
    match kernel.to_ascii_lowercase().as_str() {
        "rbf" | "gaussian" => Ok(MmdKernel::Rbf { sigma }),
        "laplacian" | "laplace" => Ok(MmdKernel::Laplacian { sigma }),
        "polynomial" | "poly" => Ok(MmdKernel::Polynomial {
            degree,
            gamma,
            coef0,
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid MMD kernel `{other}` (expected 'rbf', 'laplacian', or 'polynomial')"
        ))),
    }
}

fn parse_mmd_null_method(
    method: &str,
    n_permutations: usize,
    seed: u64,
) -> PyResult<MmdNullMethod> {
    match method.to_ascii_lowercase().as_str() {
        "permutation" | "perm" => Ok(MmdNullMethod::Permutation {
            n_permutations,
            seed,
        }),
        "gamma" | "gamma_approx" | "gamma-approx" => Ok(MmdNullMethod::GammaApprox),
        other => Err(PyValueError::new_err(format!(
            "invalid MMD null method `{other}` (expected 'permutation' or 'gamma_approx')"
        ))),
    }
}

fn mmd_null_method_parts(method: MmdNullMethod) -> (&'static str, Option<usize>, Option<u64>) {
    match method {
        MmdNullMethod::Permutation {
            n_permutations,
            seed,
        } => ("permutation", Some(n_permutations), Some(seed)),
        MmdNullMethod::GammaApprox => ("gamma_approx", None, None),
    }
}

const ENERGY_TEST_KEYS: &[&str] = &[
    "energy_distance",
    "e_statistic",
    "t_statistic",
    "p_value",
    "n_x",
    "n_y",
    "dim",
    "n_permutations",
];

/// Frozen two-sample Székely-Rizzo energy-distance permutation test handle.
#[pyclass(frozen, mapping, name = "EnergyTestResult", module = "statoxide.stats")]
struct PyEnergyTestResult {
    inner: EnergyTestResult,
}

impl PyReadonlyMapping for PyEnergyTestResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ENERGY_TEST_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("energy_distance", self.inner.energy_distance)?;
        out.set_item("e_statistic", self.inner.e_statistic)?;
        out.set_item("t_statistic", self.inner.t_statistic)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("n_x", self.inner.n_x)?;
        out.set_item("n_y", self.inner.n_y)?;
        out.set_item("dim", self.inner.dim)?;
        out.set_item("n_permutations", self.inner.n_permutations)?;
        Ok(out)
    }
}

#[pymethods]
impl PyEnergyTestResult {
    #[getter]
    fn energy_distance(&self) -> f64 {
        self.inner.energy_distance
    }

    #[getter]
    fn e_statistic(&self) -> f64 {
        self.inner.e_statistic
    }

    #[getter]
    fn t_statistic(&self) -> f64 {
        self.inner.t_statistic
    }

    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }

    #[getter]
    fn n_x(&self) -> usize {
        self.inner.n_x
    }

    #[getter]
    fn n_y(&self) -> usize {
        self.inner.n_y
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn n_permutations(&self) -> usize {
        self.inner.n_permutations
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
            "EnergyTestResult(energy_distance={:.6}, t_statistic={:.4}, p_value={:.4e})",
            self.inner.energy_distance, self.inner.t_statistic, self.inner.p_value
        )
    }
}

const MMD_TEST_KEYS: &[&str] = &[
    "mmd_u2",
    "mmd_b2",
    "statistic",
    "p_value",
    "bandwidth",
    "n_x",
    "n_y",
    "dim",
    "method",
    "n_permutations",
    "seed",
];

/// Frozen two-sample kernel Maximum Mean Discrepancy (MMD) test handle.
#[pyclass(frozen, mapping, name = "MmdTestResult", module = "statoxide.stats")]
struct PyMmdTestResult {
    inner: MmdTestResult,
}

impl PyReadonlyMapping for PyMmdTestResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(MMD_TEST_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (method_lbl, n_perm, seed) = mmd_null_method_parts(self.inner.method);
        let out = PyDict::new(py);
        out.set_item("mmd_u2", self.inner.mmd_u2)?;
        out.set_item("mmd_b2", self.inner.mmd_b2)?;
        out.set_item("statistic", self.inner.statistic)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("bandwidth", self.inner.bandwidth)?;
        out.set_item("n_x", self.inner.n_x)?;
        out.set_item("n_y", self.inner.n_y)?;
        out.set_item("dim", self.inner.dim)?;
        out.set_item("method", method_lbl)?;
        out.set_item("n_permutations", n_perm)?;
        out.set_item("seed", seed)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMmdTestResult {
    #[getter]
    fn mmd_u2(&self) -> f64 {
        self.inner.mmd_u2
    }

    #[getter]
    fn mmd_b2(&self) -> f64 {
        self.inner.mmd_b2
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
    fn bandwidth(&self) -> Option<f64> {
        self.inner.bandwidth
    }

    #[getter]
    fn n_x(&self) -> usize {
        self.inner.n_x
    }

    #[getter]
    fn n_y(&self) -> usize {
        self.inner.n_y
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn method(&self) -> &'static str {
        mmd_null_method_parts(self.inner.method).0
    }

    #[getter]
    fn n_permutations(&self) -> Option<usize> {
        mmd_null_method_parts(self.inner.method).1
    }

    #[getter]
    fn seed(&self) -> Option<u64> {
        mmd_null_method_parts(self.inner.method).2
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
            "MmdTestResult(mmd_u2={:.6}, p_value={:.4e}, method={:?})",
            self.inner.mmd_u2,
            self.inner.p_value,
            mmd_null_method_parts(self.inner.method).0
        )
    }
}

const SINKHORN_RESULT_KEYS: &[&str] = &[
    "plan",
    "transport_cost",
    "regularized_cost",
    "f_dual",
    "g_dual",
    "iterations",
    "converged",
    "marginal_error",
];

/// Frozen stabilized log-domain Sinkhorn entropic OT handle (`POT` `ot.sinkhorn` parity).
#[pyclass(frozen, mapping, name = "SinkhornResult", module = "statoxide.stats")]
struct PySinkhornResult {
    inner: SinkhornResult,
}

impl PyReadonlyMapping for PySinkhornResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SINKHORN_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("plan", mat_to_pyarray2(py, self.inner.plan.as_ref())?)?;
        out.set_item("transport_cost", self.inner.transport_cost)?;
        out.set_item("regularized_cost", self.inner.regularized_cost)?;
        out.set_item("f_dual", vec_f64_to_pyarray1(py, self.inner.f_dual.clone()))?;
        out.set_item("g_dual", vec_f64_to_pyarray1(py, self.inner.g_dual.clone()))?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("marginal_error", self.inner.marginal_error)?;
        Ok(out)
    }
}

#[pymethods]
impl PySinkhornResult {
    #[getter]
    fn plan<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.plan.as_ref())
    }

    #[getter]
    fn transport_cost(&self) -> f64 {
        self.inner.transport_cost
    }

    #[getter]
    fn regularized_cost(&self) -> f64 {
        self.inner.regularized_cost
    }

    #[getter]
    fn f_dual<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.f_dual.clone())
    }

    #[getter]
    fn g_dual<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.g_dual.clone())
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn marginal_error(&self) -> f64 {
        self.inner.marginal_error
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
            "SinkhornResult(transport_cost={:.6}, converged={}, iterations={}, marginal_error={:.2e})",
            self.inner.transport_cost,
            self.inner.converged,
            self.inner.iterations,
            self.inner.marginal_error
        )
    }
}

const SINKHORN_DIVERGENCE_KEYS: &[&str] = &[
    "divergence",
    "ot_ab",
    "ot_aa",
    "ot_bb",
    "converged",
    "marginal_error",
];

/// Frozen Feydy et al. (2019) debiased Sinkhorn divergence handle.
#[pyclass(
    frozen,
    mapping,
    name = "SinkhornDivergenceResult",
    module = "statoxide.stats"
)]
struct PySinkhornDivergenceResult {
    inner: SinkhornDivergenceResult,
}

impl PyReadonlyMapping for PySinkhornDivergenceResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(SINKHORN_DIVERGENCE_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("divergence", self.inner.divergence)?;
        out.set_item("ot_ab", self.inner.ot_ab)?;
        out.set_item("ot_aa", self.inner.ot_aa)?;
        out.set_item("ot_bb", self.inner.ot_bb)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("marginal_error", self.inner.marginal_error)?;
        Ok(out)
    }
}

#[pymethods]
impl PySinkhornDivergenceResult {
    #[getter]
    fn divergence(&self) -> f64 {
        self.inner.divergence
    }

    #[getter]
    fn ot_ab(&self) -> f64 {
        self.inner.ot_ab
    }

    #[getter]
    fn ot_aa(&self) -> f64 {
        self.inner.ot_aa
    }

    #[getter]
    fn ot_bb(&self) -> f64 {
        self.inner.ot_bb
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn marginal_error(&self) -> f64 {
        self.inner.marginal_error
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
            "SinkhornDivergenceResult(divergence={:.6}, converged={}, marginal_error={:.2e})",
            self.inner.divergence, self.inner.converged, self.inner.marginal_error
        )
    }
}

/// Exact O((n+m) log(n+m)) 1D energy distance (`scipy.stats.energy_distance` parity).
#[pyfunction]
#[pyo3(signature = (u, v, u_weights = None, v_weights = None))]
fn energy_distance_1d(
    py: Python<'_>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    u_weights: Option<&Bound<'_, PyAny>>,
    v_weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let uh = extract_array1_f64_no_bool(u, "u")?;
    let vh = extract_array1_f64_no_bool(v, "v")?;
    let uwh = match u_weights {
        Some(obj) if !obj.is_none() => Some(extract_array1_f64_no_bool(obj, "u_weights")?),
        _ => None,
    };
    let vwh = match v_weights {
        Some(obj) if !obj.is_none() => Some(extract_array1_f64_no_bool(obj, "v_weights")?),
        _ => None,
    };
    let us = uh.as_slice()?;
    let vs = vh.as_slice()?;
    let uws = match &uwh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let vws = match &vwh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    py.detach(|| so_stats::energy_distance_1d(us, vs, uws, vws))
        .map_err(so_err_to_py)
}

/// Two-sample Székely-Rizzo energy-distance permutation test (1D fast path or d-D Euclidean).
#[pyfunction]
#[pyo3(signature = (x, y, n_permutations = 1000, seed = 42))]
fn energy_distance_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyEnergyTestResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let yh = extract_design_2d_no_bool(y, "y")?;
    let xr = xh.as_mat_ref()?;
    let yr = yh.as_mat_ref()?;
    let inner = py
        .detach(|| so_stats::energy_distance_test(xr, yr, n_permutations, seed))
        .map_err(so_err_to_py)?;
    Ok(PyEnergyTestResult { inner })
}

/// Unbiased two-sample Maximum Mean Discrepancy statistic MMD_u^2 (Gretton et al. 2012).
#[pyfunction]
#[pyo3(signature = (x, y, kernel = "rbf", sigma = None, degree = 3, gamma = 1.0, coef0 = 1.0))]
#[allow(
    clippy::too_many_arguments,
    reason = "exposes all MmdKernel variants (Rbf, Laplacian, Polynomial)"
)]
fn mmd_u2(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kernel: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] sigma: Option<f64>,
    #[pyo3(from_py_with = extract_u32_no_bool_py)] degree: u32,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] gamma: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] coef0: f64,
) -> PyResult<f64> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let yh = extract_design_2d_no_bool(y, "y")?;
    let xr = xh.as_mat_ref()?;
    let yr = yh.as_mat_ref()?;
    let kern = parse_mmd_kernel(kernel, sigma, degree, gamma, coef0)?;
    py.detach(|| so_stats::mmd_u2(xr, yr, kern))
        .map_err(so_err_to_py)
}

/// Two-sample kernel Maximum Mean Discrepancy (MMD) test (permutation or Gretton Gamma null).
#[pyfunction]
#[pyo3(signature = (x, y, kernel = "rbf", sigma = None, degree = 3, gamma = 1.0, coef0 = 1.0, method = "permutation", n_permutations = 1000, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "exposes all MmdKernel and MmdNullMethod variants"
)]
fn mmd_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    kernel: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] sigma: Option<f64>,
    #[pyo3(from_py_with = extract_u32_no_bool_py)] degree: u32,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] gamma: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] coef0: f64,
    method: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyMmdTestResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let yh = extract_design_2d_no_bool(y, "y")?;
    let xr = xh.as_mat_ref()?;
    let yr = yh.as_mat_ref()?;
    let kern = parse_mmd_kernel(kernel, sigma, degree, gamma, coef0)?;
    let null_m = parse_mmd_null_method(method, n_permutations, seed)?;
    let inner = py
        .detach(|| so_stats::mmd_test(xr, yr, kern, null_m))
        .map_err(so_err_to_py)?;
    Ok(PyMmdTestResult { inner })
}

/// Exact O((n+m) log(n+m)) 1D p-Wasserstein distance (p >= 1, weighted or unweighted).
#[pyfunction]
#[pyo3(signature = (u, v, p = 1.0, u_weights = None, v_weights = None))]
fn wasserstein_1d(
    py: Python<'_>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] p: f64,
    u_weights: Option<&Bound<'_, PyAny>>,
    v_weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<f64> {
    let uh = extract_array1_f64_no_bool(u, "u")?;
    let vh = extract_array1_f64_no_bool(v, "v")?;
    let uwh = match u_weights {
        Some(obj) if !obj.is_none() => Some(extract_array1_f64_no_bool(obj, "u_weights")?),
        _ => None,
    };
    let vwh = match v_weights {
        Some(obj) if !obj.is_none() => Some(extract_array1_f64_no_bool(obj, "v_weights")?),
        _ => None,
    };
    let us = uh.as_slice()?;
    let vs = vh.as_slice()?;
    let uws = match &uwh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let vws = match &vwh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    py.detach(|| so_stats::wasserstein_1d(us, vs, p, uws, vws))
        .map_err(so_err_to_py)
}

/// Stabilized log-domain Sinkhorn entropic optimal transport (`POT` `ot.sinkhorn` parity).
#[pyfunction]
#[pyo3(signature = (a, b, cost, reg = 0.1, max_iter = 2000, tol = 1e-9))]
fn sinkhorn_ot(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    cost: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] reg: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PySinkhornResult> {
    let ah = extract_array1_f64_no_bool(a, "a")?;
    let bh = extract_array1_f64_no_bool(b, "b")?;
    let ch = extract_design_2d_no_bool(cost, "cost")?;
    let a_s = ah.as_slice()?;
    let b_s = bh.as_slice()?;
    let cr = ch.as_mat_ref()?;
    let cfg = SinkhornConfig::new(reg)
        .with_max_iter(max_iter)
        .with_tol(tol);
    let inner = py
        .detach(|| so_stats::sinkhorn_ot(a_s, b_s, cr, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySinkhornResult { inner })
}

/// Feydy et al. (2019) debiased Sinkhorn divergence S_eps(a, b) >= 0.
#[pyfunction]
#[pyo3(signature = (a, b, cost_ab, cost_aa, cost_bb, reg = 0.1, max_iter = 2000, tol = 1e-9))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Sinkhorn divergence marginals, three cost matrices, and SinkhornConfig"
)]
fn sinkhorn_divergence(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    cost_ab: &Bound<'_, PyAny>,
    cost_aa: &Bound<'_, PyAny>,
    cost_bb: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] reg: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] tol: f64,
) -> PyResult<PySinkhornDivergenceResult> {
    let ah = extract_array1_f64_no_bool(a, "a")?;
    let bh = extract_array1_f64_no_bool(b, "b")?;
    let cab_h = extract_design_2d_no_bool(cost_ab, "cost_ab")?;
    let caa_h = extract_design_2d_no_bool(cost_aa, "cost_aa")?;
    let cbb_h = extract_design_2d_no_bool(cost_bb, "cost_bb")?;
    let a_s = ah.as_slice()?;
    let b_s = bh.as_slice()?;
    let cab = cab_h.as_mat_ref()?;
    let caa = caa_h.as_mat_ref()?;
    let cbb = cbb_h.as_mat_ref()?;
    let cfg = SinkhornConfig::new(reg)
        .with_max_iter(max_iter)
        .with_tol(tol);
    let inner = py
        .detach(|| so_stats::sinkhorn_divergence(a_s, b_s, cab, caa, cbb, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySinkhornDivergenceResult { inner })
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `stats` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "stats")?;
    // Track 5C Batch 5C-1: Frozen read-only Mapping rich handles for legacy stats endpoints
    sub.add_class::<PyDescribeResult>()?;
    sub.add_class::<PyChi2ContingencyResult>()?;
    sub.add_class::<PyMultipleTestingResult>()?;
    sub.add_class::<PyKdeResult>()?;
    sub.add_class::<PyBootstrapResult>()?;
    sub.add_class::<PyJackknifeResult>()?;
    sub.add_class::<PyCupedResult>()?;
    sub.add_class::<PyRatioMetricResult>()?;
    sub.add_class::<PyMsprtResult>()?;
    sub.add_class::<PyConformalIntervalsResult>()?;
    sub.add_class::<PyApsResult>()?;
    sub.add_class::<PyEcdfResult>()?;
    sub.add_class::<PyLogRankSampleSizeResult>()?;
    sub.add_class::<PyAndersonKsampResult>()?;
    sub.add_class::<PyDunnettTestResult>()?;
    sub.add_class::<PyPowerTransformResult>()?;
    sub.add_class::<PyOddsRatioResult>()?;
    sub.add_class::<PyRelativeRiskResult>()?;
    sub.add_class::<PyConfIntResult>()?;
    sub.add_class::<PyTostResult>()?;
    sub.add_class::<PyKappaResult>()?;
    sub.add_class::<PyMetaAnalysisResult>()?;
    sub.add_class::<PyOls1dResult>()?;
    // Wave B3 Conformal rich frozen handles
    sub.add_class::<PyMondrianIntervals>()?;
    sub.add_class::<PyMondrianApsResult>()?;
    sub.add_class::<PyAciResult>()?;
    sub.add_class::<PyCpsResult>()?;
    sub.add_class::<PyRcpsResult>()?;
    // Wave C4 MICE, Online, QMC & Applied rich handles
    sub.add_class::<PyMiceResult>()?;
    sub.add_class::<PyOnlineMeanVar>()?;
    sub.add_class::<PyOnlineCov>()?;
    sub.add_class::<PyP2Quantile>()?;
    sub.add_class::<PyOnlineQr>()?;
    sub.add_class::<PyOnlineOls>()?;
    sub.add_class::<PyOnlineOlsResult>()?;
    sub.add_class::<PyQmcIntegrateResult>()?;
    sub.add_class::<PySobolIndicesResult>()?;
    sub.add_class::<PyBarnardResult>()?;
    sub.add_class::<PyBoschlooResult>()?;
    sub.add_class::<PyIccResult>()?;
    sub.add_class::<PyCronbachAlphaResult>()?;
    sub.add_class::<PyKrippendorffAlphaResult>()?;
    sub.add_class::<PyRmAnovaResult>()?;
    sub.add_class::<PyOaxacaResult>()?;
    // Track 4 Slice 4C: ROC, Meta-Analysis Ext, DoE, SPC & OT rich handles
    sub.add_class::<PyRocCurveResult>()?;
    sub.add_class::<PyDeLongCiResult>()?;
    sub.add_class::<PyDeLongCovResult>()?;
    sub.add_class::<PyDeLongTestResult>()?;
    sub.add_class::<PyPartialAucResult>()?;
    sub.add_class::<PyPrcCurveResult>()?;
    sub.add_class::<PyOptimalCutoffResult>()?;
    sub.add_class::<PyNriIdiResult>()?;
    sub.add_class::<PyHksjResult>()?;
    sub.add_class::<PyMetaRegressionResult>()?;
    sub.add_class::<PyEggerTestResult>()?;
    sub.add_class::<PyTrimFillResult>()?;
    sub.add_class::<PyNmaResult>()?;
    sub.add_class::<PyFractionalFactorialResult>()?;
    sub.add_class::<PyCcdResult>()?;
    sub.add_class::<PyOptimalDesignResult>()?;
    sub.add_class::<PySpcConstants>()?;
    sub.add_class::<PyShewhartChartResult>()?;
    sub.add_class::<PyDualShewhartResult>()?;
    sub.add_class::<PyEwmaChartResult>()?;
    sub.add_class::<PyCusumChartResult>()?;
    sub.add_class::<PyHotellingT2Result>()?;
    sub.add_class::<PyMewmaChartResult>()?;
    sub.add_class::<PyCapabilityResult>()?;
    sub.add_class::<PyGageRrResult>()?;
    sub.add_class::<PyEnergyTestResult>()?;
    sub.add_class::<PyMmdTestResult>()?;
    sub.add_class::<PySinkhornResult>()?;
    sub.add_class::<PySinkhornDivergenceResult>()?;
    // Descriptive & robust
    sub.add_function(wrap_pyfunction!(describe, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quantile, &sub)?)?;
    sub.add_function(wrap_pyfunction!(skewness, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kurtosis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(qn_scale, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sn_scale, &sub)?)?;
    sub.add_function(wrap_pyfunction!(huber_location, &sub)?)?;
    // Correlations
    sub.add_function(wrap_pyfunction!(pearson_r, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spearman_r, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kendall_tau, &sub)?)?;
    sub.add_function(wrap_pyfunction!(distance_correlation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(distance_correlation_u, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hsic, &sub)?)?;
    // Parametric & ANOVA
    sub.add_function(wrap_pyfunction!(t_test_1samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(t_test_ind, &sub)?)?;
    sub.add_function(wrap_pyfunction!(t_test_rel, &sub)?)?;
    sub.add_function(wrap_pyfunction!(levene_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bartlett_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(shapiro_wilk, &sub)?)?;
    sub.add_function(wrap_pyfunction!(jarque_bera, &sub)?)?;
    sub.add_function(wrap_pyfunction!(dagostino_pearson, &sub)?)?;
    sub.add_function(wrap_pyfunction!(anderson_darling_normal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ks_1samp_normal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ks_2samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cramer_von_mises_2samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(anova_oneway, &sub)?)?;
    sub.add_function(wrap_pyfunction!(welch_anova, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tukey_hsd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(games_howell, &sub)?)?;
    // Nonparametric & contingency
    sub.add_function(wrap_pyfunction!(mann_whitney_u, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wilcoxon_signed_rank, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kruskal_wallis, &sub)?)?;
    sub.add_function(wrap_pyfunction!(friedman_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(brunner_munzel, &sub)?)?;
    sub.add_function(wrap_pyfunction!(chi2_gof, &sub)?)?;
    sub.add_function(wrap_pyfunction!(chi2_contingency, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fisher_exact_2x2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mcnemar_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(binomial_test, &sub)?)?;
    // Multiple testing
    sub.add_function(wrap_pyfunction!(adjust_pvalues, &sub)?)?;
    sub.add_function(wrap_pyfunction!(adjust_pvalues_dd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(romano_wolf_stepdown, &sub)?)?;
    // KDE
    sub.add_function(wrap_pyfunction!(kde1d_eval, &sub)?)?;
    // Resampling
    sub.add_function(wrap_pyfunction!(bootstrap_mean_ci, &sub)?)?;
    sub.add_function(wrap_pyfunction!(permutation_test_two_sample, &sub)?)?;
    // Experiments & conformal
    sub.add_function(wrap_pyfunction!(power_two_sample_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_two_sample_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cuped_ab_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cupac_lin_ab_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(msprt_normal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(group_sequential_bounds, &sub)?)?;
    sub.add_function(wrap_pyfunction!(split_conformal_regression, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cqr_intervals, &sub)?)?;
    // Wave 2 extended bindings (previously unbound + Tier-B)
    sub.add_function(wrap_pyfunction!(cramer_von_mises_1samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ks_1samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fligner_killeen_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(f_test_var, &sub)?)?;
    sub.add_function(wrap_pyfunction!(z_test_1samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(z_test_2samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(studentized_range_sf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mood_median_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cochran_q, &sub)?)?;
    sub.add_function(wrap_pyfunction!(runs_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sign_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(corr_matrix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spearman_corr_matrix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spearman_corr_from_ranks, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pearson_corr_nan, &sub)?)?;
    sub.add_function(wrap_pyfunction!(spearman_corr_nan, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cov_matrix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(partial_correlation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ecdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rank_data, &sub)?)?;
    sub.add_function(wrap_pyfunction!(trimmed_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(winsorize, &sub)?)?;
    sub.add_function(wrap_pyfunction!(weighted_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(weighted_variance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(kde_nd_eval, &sub)?)?;
    sub.add_function(wrap_pyfunction!(jackknife_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(power_two_proportions, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_two_proportions, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_log_rank, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ratio_metric_ab_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(msprt_stream, &sub)?)?;
    sub.add_function(wrap_pyfunction!(jackknife_plus_intervals, &sub)?)?;
    sub.add_function(wrap_pyfunction!(adaptive_prediction_sets, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ansari_bradley_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mood_scale_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(epps_singleton_2samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bws_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(anderson_ksamp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(anderson_darling_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lilliefors_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(dunnett_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(somers_d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(chatterjee_xi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(boxcox_llf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(boxcox_transform, &sub)?)?;
    sub.add_function(wrap_pyfunction!(yeojohnson_llf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(yeojohnson_transform, &sub)?)?;
    sub.add_function(wrap_pyfunction!(odds_ratio_2x2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(relative_risk_2x2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(proportion_confint, &sub)?)?;
    sub.add_function(wrap_pyfunction!(proportions_ztest, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tost_ind, &sub)?)?;
    sub.add_function(wrap_pyfunction!(shannon_entropy, &sub)?)?;
    sub.add_function(wrap_pyfunction!(differential_entropy, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cohens_kappa, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fleiss_kappa, &sub)?)?;
    sub.add_function(wrap_pyfunction!(meta_analysis, &sub)?)?;
    // Scalar descriptive, standardization, 1D regression & Wald power primitives
    sub.add_function(wrap_pyfunction!(mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(variance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(std_dev, &sub)?)?;
    sub.add_function(wrap_pyfunction!(median, &sub)?)?;
    sub.add_function(wrap_pyfunction!(iqr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mad, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mean_abs_dev, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quantile_sorted, &sub)?)?;
    sub.add_function(wrap_pyfunction!(winsorize_bounds, &sub)?)?;
    sub.add_function(wrap_pyfunction!(zscore, &sub)?)?;
    sub.add_function(wrap_pyfunction!(weighted_zscore, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rank_gauss, &sub)?)?;
    sub.add_function(wrap_pyfunction!(covariance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ols_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wls_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(statistical_power, &sub)?)?;
    sub.add_function(wrap_pyfunction!(r2_oos, &sub)?)?;
    // Wave B3 Conformal delta
    sub.add_function(wrap_pyfunction!(cv_plus_intervals, &sub)?)?;
    sub.add_function(wrap_pyfunction!(jackknife_plus_after_bootstrap, &sub)?)?;
    sub.add_function(wrap_pyfunction!(raps_prediction_sets, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mondrian_conformal_regression, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mondrian_aps, &sub)?)?;
    sub.add_function(wrap_pyfunction!(weighted_conformal_regression, &sub)?)?;
    sub.add_function(wrap_pyfunction!(enbpi_intervals, &sub)?)?;
    sub.add_function(wrap_pyfunction!(aci_conformal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(conformal_predictive_system, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rcps_threshold, &sub)?)?;
    // Wave C4 MICE, QMC & Applied Statistics
    sub.add_function(wrap_pyfunction!(fit_mice, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sobol_sequence, &sub)?)?;
    sub.add_function(wrap_pyfunction!(halton_sequence, &sub)?)?;
    sub.add_function(wrap_pyfunction!(latin_hypercube, &sub)?)?;
    sub.add_function(wrap_pyfunction!(qmc_scale, &sub)?)?;
    sub.add_function(wrap_pyfunction!(centered_discrepancy, &sub)?)?;
    sub.add_function(wrap_pyfunction!(qmc_integrate, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sobol_sensitivity_indices, &sub)?)?;
    sub.add_function(wrap_pyfunction!(barnard_exact_2x2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(boschloo_exact_2x2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(jonckheere_terpstra_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(page_trend_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tost_1samp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tost_paired, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tost_two_proportions, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tost_correlation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(power_one_sample_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(power_paired_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(power_anova_oneway, &sub)?)?;
    sub.add_function(wrap_pyfunction!(power_chi2_gof, &sub)?)?;
    sub.add_function(wrap_pyfunction!(power_correlation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_one_sample_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_paired_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_anova_oneway, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_chi2_gof, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sample_size_correlation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(icc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cronbach_alpha, &sub)?)?;
    sub.add_function(wrap_pyfunction!(krippendorff_alpha, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rm_anova, &sub)?)?;
    sub.add_function(wrap_pyfunction!(oaxaca_blinder, &sub)?)?;
    sub.add_function(wrap_pyfunction!(circular_mean, &sub)?)?;
    sub.add_function(wrap_pyfunction!(circular_resultant_length, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rayleigh_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(watson_williams_test, &sub)?)?;
    // Track 4 Slice 4C: ROC / DeLong
    sub.add_function(wrap_pyfunction!(roc_curve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(delong_roc_ci, &sub)?)?;
    sub.add_function(wrap_pyfunction!(delong_covariance_matrix, &sub)?)?;
    sub.add_function(wrap_pyfunction!(delong_roc_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(delong_test_paired, &sub)?)?;
    sub.add_function(wrap_pyfunction!(delong_test_unpaired, &sub)?)?;
    sub.add_function(wrap_pyfunction!(partial_auc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(prc_curve, &sub)?)?;
    sub.add_function(wrap_pyfunction!(prc_auc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(optimal_roc_cutoff, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nri_idi, &sub)?)?;
    // Track 4 Slice 4C: Extended Meta-Analysis & NMA
    sub.add_function(wrap_pyfunction!(meta_analysis_hksj, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_meta_regression, &sub)?)?;
    sub.add_function(wrap_pyfunction!(egger_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(begg_mazumdar_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(trim_and_fill, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_nma, &sub)?)?;
    // Track 4 Slice 4C: Industrial DoE
    sub.add_function(wrap_pyfunction!(full_factorial, &sub)?)?;
    sub.add_function(wrap_pyfunction!(full_factorial_2level, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fractional_factorial, &sub)?)?;
    sub.add_function(wrap_pyfunction!(plackett_burman, &sub)?)?;
    sub.add_function(wrap_pyfunction!(central_composite, &sub)?)?;
    sub.add_function(wrap_pyfunction!(box_behnken, &sub)?)?;
    sub.add_function(wrap_pyfunction!(expand_design_model, &sub)?)?;
    sub.add_function(wrap_pyfunction!(optimal_design, &sub)?)?;
    // Track 4 Slice 4C: SPC, Capability & Gage R&R
    sub.add_function(wrap_pyfunction!(spc_constants, &sub)?)?;
    sub.add_function(wrap_pyfunction!(evaluate_spc_rules, &sub)?)?;
    sub.add_function(wrap_pyfunction!(xbar_r_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(xbar_s_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(i_mr_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(p_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(np_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(c_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(u_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ewma_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cusum_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hotelling_t2_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mewma_chart, &sub)?)?;
    sub.add_function(wrap_pyfunction!(process_capability, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gage_rr_anova, &sub)?)?;
    // Track 4 Slice 4C: Two-Sample Distances, MMD & Optimal Transport
    sub.add_function(wrap_pyfunction!(energy_distance_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(energy_distance_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mmd_u2, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mmd_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wasserstein_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sinkhorn_ot, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sinkhorn_divergence, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.stats", &sub)?;
    Ok(())
}
