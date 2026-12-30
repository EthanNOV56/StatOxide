//! Python bindings (`statoxide.stats`) for `so-stats`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`) for descriptive &
//! robust statistics, linear/rank/nonlinear correlations, parametric & nonparametric
//! hypothesis tests, multiple-testing corrections, exact & FFT-binned KDE, deterministic
//! resampling, online experimentation (CUPED/CUPAC/mSPRT/group sequential), and
//! distribution-free conformal prediction.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList};
use so_core::{Alternative, ConfInt, SoRng, validate_finite_slice};
use so_dist::{
    Beta, Cauchy, ChiSquared, ContinuousDist, Exponential, FisherF, Gamma, GeneralizedExtremeValue,
    GeneralizedPareto, Gumbel, HalfNormal, InverseGamma, InverseGaussian, Laplace, LogNormal,
    Logistic, Normal, Pareto, Rayleigh, SkewNormal, StudentT, Uniform, Weibull,
};
use so_stats::{
    AciMethod, AciResult, AdDistribution, AlphaSpending, ApsResult, BandwidthRule, BootstrapMethod,
    BoxCoxResult, ConformalIntervals, CpsResult, CupedResult, DiffEntropyMethod,
    EnsembleAggregation, KappaResult, KappaWeights, Kde1d, KdeNd, KendallVariant, KernelKind,
    LeveneCenter, LillieforsDist, MetaMethod, MondrianApsResult, MondrianIntervals, MsprtResult,
    MultipleTestingMethod, Ols1dResult, PermutationKind, PostHocComparison, PropCiMethod,
    QuantileMethod, RcpsBound, RcpsResult, TieMethod, WilcoxonZeroMethod,
};

use crate::numpy_bridge::{
    Array1F64, Array2F64, ScalarOrArray1, extract_bool_vec, extract_design_2d, extract_usize_vec,
    mat_to_pyarray2, vec_bool_to_pyarray1, vec_f64_to_pyarray1, vec_i64_to_pyarray1,
};
use crate::result_common::{
    PyReadonlyMapping, extract_f64_no_bool_py, extract_f64_vec_no_bool,
    extract_opt_usize_no_bool_py, extract_strict_bool_py, extract_u64_no_bool_py,
    extract_usize_no_bool_py, mapping_contains, mapping_get, mapping_getitem, mapping_items,
    mapping_iter, mapping_keys, mapping_len, mapping_values,
};
use crate::{conf_int_to_dict, hypothesis_test_to_dict, so_err_to_py};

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
// 1. Descriptive & robust statistics
// ============================================================================

/// Compute comprehensive univariate descriptive summary statistics.
#[pyfunction]
fn describe<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn pearson_r<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::pearson_r(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Spearman rank correlation test with average-tie ranking.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn spearman_r<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::spearman_r(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Knight's O(n log n) Kendall tau correlation test (`a`, `b`, or `c`).
#[pyfunction]
#[pyo3(signature = (x, y, variant = "b", alternative = "two-sided"))]
fn kendall_tau<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    variant: &str,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let kv = parse_kendall_variant(variant)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::kendall_tau(xs, ys, kv, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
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
fn t_test_1samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    popmean: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_1samp(xs, popmean, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two-sample independent t-test (Student if `equal_var=True`, Welch if `False`).
#[pyfunction]
#[pyo3(signature = (x, y, equal_var = true, alternative = "two-sided"))]
fn t_test_ind<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    equal_var: bool,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_ind(xs, ys, equal_var, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Paired-sample Student's t-test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn t_test_rel<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::t_test_rel(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Levene / Brown-Forsythe test for homogeneity of variances.
#[pyfunction]
#[pyo3(signature = (groups, center = "median", proportiontocut = 0.05))]
fn levene_test<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    center: &str,
    proportiontocut: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let lc = parse_levene_center(center, proportiontocut)?;
    let res = py
        .detach(|| so_stats::levene_test(&slices, lc))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Bartlett's test for homogeneity of variances across groups.
#[pyfunction]
fn bartlett_test<'py>(py: Python<'py>, groups: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::bartlett_test(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Royston AS R94 Shapiro-Wilk normality test (`3 <= n <= 5000`).
#[pyfunction]
fn shapiro_wilk<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::shapiro_wilk(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Jarque-Bera goodness-of-fit test for normality.
#[pyfunction]
fn jarque_bera<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::jarque_bera(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// D'Agostino-Pearson omnibus K^2 normality test.
#[pyfunction]
fn dagostino_pearson<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::dagostino_pearson(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Stephens Anderson-Darling test for composite normality.
#[pyfunction]
fn anderson_darling_normal<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::anderson_darling_normal(xs))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// One-sample Kolmogorov-Smirnov test against Normal(mu, sigma).
#[pyfunction]
#[pyo3(signature = (x, mu = 0.0, sigma = 1.0, alternative = "two-sided"))]
fn ks_1samp_normal<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    mu: f64,
    sigma: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let norm = Normal::new(mu, sigma).map_err(so_err_to_py)?;
    let res = py
        .detach(|| so_stats::ks_1samp(xs, |v| norm.cdf(v), alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two-sample Kolmogorov-Smirnov test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn ks_2samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::ks_2samp(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two-sample Cramer-von Mises goodness-of-fit test.
#[pyfunction]
fn cramer_von_mises_2samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::cramer_von_mises_2samp(xs, ys))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// One-way classical ANOVA F-test.
#[pyfunction]
fn anova_oneway<'py>(py: Python<'py>, groups: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::anova_oneway(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Welch's unequal-variance one-way ANOVA test.
#[pyfunction]
fn welch_anova<'py>(py: Python<'py>, groups: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::welch_anova(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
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
fn mann_whitney_u<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
    continuity: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::mann_whitney_u(xs, ys, alt, continuity))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Wilcoxon signed-rank test (`wilcox` or `pratt` zero handling).
#[pyfunction]
#[pyo3(signature = (x, y = None, alternative = "two-sided", zero_method = "wilcox", continuity = false))]
fn wilcoxon_signed_rank<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: Option<&Bound<'py, PyAny>>,
    alternative: &str,
    zero_method: &str,
    continuity: bool,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Kruskal-Wallis H-test across two or more independent groups.
#[pyfunction]
fn kruskal_wallis<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let slices: Vec<&[f64]> = holders
        .iter()
        .map(Array1F64::as_slice)
        .collect::<PyResult<Vec<_>>>()?;
    let res = py
        .detach(|| so_stats::kruskal_wallis(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Friedman chi-squared test for repeated measures (`blocks` has shape `(n_blocks, n_treatments)`).
#[pyfunction]
fn friedman_test<'py>(py: Python<'py>, blocks: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let bh = Array2F64::extract(blocks)?;
    let bref = bh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::friedman_test(bref))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Brunner-Munzel nonparametric stochastic-equality test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn brunner_munzel<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::brunner_munzel(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Pearson chi-squared goodness-of-fit test.
#[pyfunction]
#[pyo3(signature = (observed, expected = None, ddof = 0))]
fn chi2_gof<'py>(
    py: Python<'py>,
    observed: &Bound<'py, PyAny>,
    expected: Option<&Bound<'py, PyAny>>,
    ddof: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Contingency-table chi-squared test (Pearson + optional Yates + G-test + Cramer's V).
#[pyfunction]
#[pyo3(signature = (table, correction = true))]
fn chi2_contingency<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    correction: bool,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Fisher's exact test for a 2x2 contingency table.
#[pyfunction]
#[pyo3(signature = (table, alternative = "two-sided"))]
fn fisher_exact_2x2<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let tab = extract_2x2_u64(table)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::fisher_exact_2x2(tab, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// McNemar's test for paired nominal 2x2 data.
#[pyfunction]
#[pyo3(signature = (table, exact = true, continuity = true))]
fn mcnemar_test<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    exact: bool,
    continuity: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let tab = extract_2x2_u64(table)?;
    let res = py
        .detach(|| so_stats::mcnemar_test(tab, exact, continuity))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Exact two-sided or one-sided binomial test with Clopper-Pearson confidence interval.
#[pyfunction]
#[pyo3(signature = (k, n, p0 = 0.5, alternative = "two-sided"))]
fn binomial_test<'py>(
    py: Python<'py>,
    k: u64,
    n: u64,
    p0: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::binomial_test(k, n, p0, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

// ============================================================================
// 5. Multiple testing
// ============================================================================

/// Adjust p-values for multiple comparisons (Bonferroni, Sidak, Holm, Holm-Sidak,
/// Hochberg, Hommel, BH, BY, Storey q-values).
#[pyfunction]
#[pyo3(signature = (pvalues, alpha = 0.05, method = "bh", lam = 0.5))]
fn adjust_pvalues<'py>(
    py: Python<'py>,
    pvalues: &Bound<'py, PyAny>,
    alpha: f64,
    method: &str,
    lam: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn kde1d_eval<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    grid: Option<&Bound<'py, PyAny>>,
    kernel: &str,
    bw: Option<&Bound<'py, PyAny>>,
    method: &str,
    grid_min: Option<f64>,
    grid_max: Option<f64>,
    n_grid: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

// ============================================================================
// 7. Resampling
// ============================================================================

/// Deterministic Rayon-parallel bootstrap confidence interval for the sample mean.
#[pyfunction]
#[pyo3(signature = (data, n_boot = 2000, confidence_level = 0.95, method = "bca", seed = 42))]
fn bootstrap_mean_ci<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    n_boot: usize,
    confidence_level: f64,
    method: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Deterministic Rayon-parallel two-sample (or paired / correlation) permutation test.
#[pyfunction]
#[pyo3(signature = (x, y, kind = "two_sample", alternative = "two-sided", n_perm = 1000, seed = 42))]
fn permutation_test_two_sample<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    kind: &str,
    alternative: &str,
    n_perm: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let pk = parse_permutation_kind(kind)?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::permutation_test(xs, ys, pk, alt, n_perm, seed))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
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
fn cuped_ab_test<'py>(
    py: Python<'py>,
    y_ctrl: &Bound<'py, PyAny>,
    x_ctrl: &Bound<'py, PyAny>,
    y_trt: &Bound<'py, PyAny>,
    x_trt: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    cuped_to_dict(py, res)
}

/// Lin (2013) interacted multivariate CUPAC regression-adjusted A/B test with HC2 SEs.
#[pyfunction]
#[pyo3(signature = (y, treat, covariates, alpha = 0.05))]
fn cupac_lin_ab_test<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    treat: &Bound<'py, PyAny>,
    covariates: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let yh = Array1F64::extract(y)?;
    let tr = extract_bool_vec(treat)?;
    let ch = Array2F64::extract(covariates)?;
    let ys = yh.as_slice()?;
    let cref = ch.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::cupac_lin_ab_test(ys, &tr, cref, alpha))
        .map_err(so_err_to_py)?;
    cuped_to_dict(py, res)
}

/// Johari et al. (2017) always-valid mixture Sequential Probability Ratio Test (mSPRT).
#[pyfunction]
#[pyo3(signature = (diff_mean, diff_var, n, tau_sq, alpha = 0.05))]
fn msprt_normal<'py>(
    py: Python<'py>,
    diff_mean: f64,
    diff_var: f64,
    n: usize,
    tau_sq: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .detach(|| so_stats::msprt_normal(diff_mean, diff_var, n, tau_sq, alpha))
        .map_err(so_err_to_py)?;
    msprt_to_dict(py, res)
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
fn split_conformal_regression<'py>(
    py: Python<'py>,
    cal_y: &Bound<'py, PyAny>,
    cal_pred: &Bound<'py, PyAny>,
    test_pred: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let cy = Array1F64::extract(cal_y)?;
    let cp = Array1F64::extract(cal_pred)?;
    let tp = Array1F64::extract(test_pred)?;
    let cys = cy.as_slice()?;
    let cps = cp.as_slice()?;
    let tps = tp.as_slice()?;
    let res = py
        .detach(|| so_stats::split_conformal_regression(cys, cps, tps, alpha))
        .map_err(so_err_to_py)?;
    conformal_to_dict(py, res)
}

/// Conformalized Quantile Regression (CQR) heteroskedastic prediction intervals.
#[pyfunction]
#[pyo3(signature = (cal_y, cal_q_lo, cal_q_hi, test_q_lo, test_q_hi, alpha = 0.1))]
fn cqr_intervals<'py>(
    py: Python<'py>,
    cal_y: &Bound<'py, PyAny>,
    cal_q_lo: &Bound<'py, PyAny>,
    cal_q_hi: &Bound<'py, PyAny>,
    test_q_lo: &Bound<'py, PyAny>,
    test_q_hi: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    conformal_to_dict(py, res)
}

// ============================================================================
// 8. Wave 2 Extended Bindings (29 previously unbound + 24 Tier-B statistics)
// ============================================================================

/// One-sample Cramer-von Mises goodness-of-fit test against a named `so-dist` CDF,
/// Python callable CDF, or precomputed `cdf_values`.
#[pyfunction]
#[pyo3(signature = (x, dist = None, params = None, cdf_values = None))]
fn cramer_von_mises_1samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    dist: Option<&Bound<'py, PyAny>>,
    params: Option<&Bound<'py, PyAny>>,
    cdf_values: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let cdf = resolve_one_sample_cdf(py, x, xs, dist, params, cdf_values)?;
    let res = py
        .detach(|| match cdf {
            OneSampleCdf::Dist(d) => so_stats::cramer_von_mises_1samp(xs, |v| d.cdf(v)),
            OneSampleCdf::Precomputed(u) => so_stats::cramer_von_mises_1samp(&u, |v| v),
        })
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// One-sample Kolmogorov-Smirnov goodness-of-fit test against a named `so-dist` CDF,
/// Python callable CDF, or precomputed `cdf_values`.
#[pyfunction]
#[pyo3(signature = (x, dist = None, params = None, alternative = "two-sided", cdf_values = None))]
fn ks_1samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    dist: Option<&Bound<'py, PyAny>>,
    params: Option<&Bound<'py, PyAny>>,
    alternative: &str,
    cdf_values: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Fligner-Killeen nonparametric k-sample test for homogeneity of variances (median-centered).
#[pyfunction]
#[pyo3(signature = (groups, center = "median"))]
fn fligner_killeen_test<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    center: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Classical two-sample F-test for equality of variances.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn f_test_var<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::f_test_var(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// One-sample Z-test for a population mean with known population standard deviation `sigma`.
#[pyfunction]
#[pyo3(signature = (x, popmean, sigma, alternative = "two-sided"))]
fn z_test_1samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    popmean: f64,
    sigma: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::z_test_1samp(xs, popmean, sigma, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two-sample Z-test for difference in population means with known standard deviations.
#[pyfunction]
#[pyo3(signature = (x, y, sigma_x, sigma_y, diff = 0.0, alternative = "two-sided"))]
fn z_test_2samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    sigma_x: f64,
    sigma_y: f64,
    diff: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Upper-tail survival function P(Q >= q) of the Studentized range distribution.
#[pyfunction]
fn studentized_range_sf(py: Python<'_>, q: f64, k: usize, df: f64) -> PyResult<f64> {
    py.detach(|| so_stats::studentized_range_sf(q, k, df))
        .map_err(so_err_to_py)
}

/// Mood's k-sample median test (chi-squared contingency test around the grand median).
#[pyfunction]
fn mood_median_test<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let holders = extract_groups(groups)?;
    let mut slices = Vec::with_capacity(holders.len());
    for h in &holders {
        slices.push(h.as_slice()?);
    }
    let res = py
        .detach(|| so_stats::mood_median_test(&slices))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Cochran's Q test for k >= 2 matched binary (0/1) treatments across n blocks.
#[pyfunction]
fn cochran_q<'py>(py: Python<'py>, table: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let mh = Array2F64::extract(table)?;
    let mref = mh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::cochran_q(mref))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Wald-Wolfowitz runs test for randomness above/below the sample median.
#[pyfunction]
#[pyo3(signature = (x, cutoff = "median"))]
fn runs_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    cutoff: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Exact binomial one-sample or paired sign test for the median.
#[pyfunction]
#[pyo3(signature = (x, y = None, m0 = 0.0, alternative = "two-sided"))]
fn sign_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: Option<&Bound<'py, PyAny>>,
    m0: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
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
fn partial_correlation<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    controls: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Compute the right-continuous empirical cumulative distribution function (ECDF).
#[pyfunction]
fn ecdf<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let (values, probs) = py.detach(|| so_stats::ecdf(xs)).map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("values", vec_f64_to_pyarray1(py, values))?;
    out.set_item("cdf", vec_f64_to_pyarray1(py, probs))?;
    Ok(out)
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
fn kde_nd_eval<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    eval_points: &Bound<'py, PyAny>,
    bw_method: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Delete-1 Quenouille-Tukey jackknife bias, standard error, pseudo-values, and CI for the sample mean.
#[pyfunction]
#[pyo3(signature = (x, alpha = 0.05))]
fn jackknife_mean<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn sample_size_log_rank<'py>(
    py: Python<'py>,
    hazard_ratio: f64,
    power: f64,
    alpha: f64,
    prob_event: f64,
    ratio: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .detach(|| so_stats::sample_size_log_rank(hazard_ratio, alpha, power, ratio, prob_event))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("required_events", res.required_events)?;
    out.set_item("total_sample_size", res.total_sample_size)?;
    out.set_item("n_treatment", res.n_treatment)?;
    out.set_item("n_control", res.n_control)?;
    Ok(out)
}

/// Delta-method A/B test for cluster/user-level ratio metrics (e.g., CTR, revenue per session).
#[pyfunction]
#[pyo3(signature = (num_c, den_c, num_t, den_t, alpha = 0.05))]
fn ratio_metric_ab_test<'py>(
    py: Python<'py>,
    num_c: &Bound<'py, PyAny>,
    den_c: &Bound<'py, PyAny>,
    num_t: &Bound<'py, PyAny>,
    den_t: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn jackknife_plus_intervals<'py>(
    py: Python<'py>,
    resid_loo: &Bound<'py, PyAny>,
    pred_loo: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let rh = Array1F64::extract(resid_loo)?;
    let ph = Array2F64::extract(pred_loo)?;
    let rs = rh.as_slice()?;
    let pref = ph.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::jackknife_plus_intervals(rs, pref, alpha))
        .map_err(so_err_to_py)?;
    conformal_to_dict(py, res)
}

/// Romano-Sesia-Candes (2020) Adaptive Prediction Sets (APS) conformal multi-class sets.
#[pyfunction]
#[pyo3(signature = (cal_probs, cal_labels, test_probs, alpha = 0.1, randomized = true, seed = 42))]
fn adaptive_prediction_sets<'py>(
    py: Python<'py>,
    cal_probs: &Bound<'py, PyAny>,
    cal_labels: &Bound<'py, PyAny>,
    test_probs: &Bound<'py, PyAny>,
    alpha: f64,
    randomized: bool,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Ansari-Bradley two-sample rank test for equal scale parameters.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn ansari_bradley_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::ansari_bradley_test(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Mood's two-sample rank test for equal scale parameters.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn mood_scale_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::mood_scale_test(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Epps-Singleton two-sample empirical characteristic function test.
#[pyfunction]
#[pyo3(signature = (x, y, t = None))]
fn epps_singleton_2samp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    t: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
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
    hypothesis_test_to_dict(py, res)
}

/// Baumgartner-Weiss-Schindler (1998) two-sample permutation test.
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided", n_resamples = None, seed = 42))]
fn bws_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
    n_resamples: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::bws_test(xs, ys, alt, n_resamples, seed))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Scholz-Stephens (1987) k-sample Anderson-Darling test.
#[pyfunction]
#[pyo3(signature = (groups, midrank = true))]
fn anderson_ksamp<'py>(
    py: Python<'py>,
    groups: &Bound<'py, PyAny>,
    midrank: bool,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Composite Anderson-Darling goodness-of-fit test (`normal`, `expon`, `logistic`, `gumbel_r`, `gumbel_l`).
#[pyfunction]
#[pyo3(signature = (x, dist = "normal"))]
fn anderson_darling_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    dist: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ad_dist = parse_ad_distribution(dist)?;
    let res = py
        .detach(|| so_stats::anderson_darling_test(xs, ad_dist))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Lilliefors composite Kolmogorov-Smirnov test for normality or exponentiality.
#[pyfunction]
#[pyo3(signature = (x, dist = "normal"))]
fn lilliefors_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    dist: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let ld = parse_lilliefors_dist(dist)?;
    let res = py
        .detach(|| so_stats::lilliefors_test(xs, ld))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Dunnett's exact many-to-one multiple comparisons test against a shared control group.
#[pyfunction]
#[pyo3(signature = (samples, control, alternative = "two-sided"))]
fn dunnett_test<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    control: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Asymmetric Somers' D ordinal association statistic D(Y | X).
#[pyfunction]
#[pyo3(signature = (x, y, alternative = "two-sided"))]
fn somers_d<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::somers_d(xs, ys, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Chatterjee (2021) rank correlation coefficient xi_n(X, Y) with asymptotic one-sided p-value.
#[pyfunction]
fn chatterjee_xi<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::chatterjee_xi(xs, ys))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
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
fn boxcox_transform<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lmbda: Option<f64>,
    alpha: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::boxcox_transform(xs, lmbda, alpha))
        .map_err(so_err_to_py)?;
    boxcox_to_dict(py, res)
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
fn yeojohnson_transform<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    lmbda: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let xs = xh.as_slice()?;
    let res = py
        .detach(|| so_stats::yeojohnson_transform(xs, lmbda))
        .map_err(so_err_to_py)?;
    boxcox_to_dict(py, res)
}

/// Sample odds ratio and Woolf confidence interval for a 2x2 contingency table.
#[pyfunction]
#[pyo3(signature = (table, alpha = 0.05))]
fn odds_ratio_2x2<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Sample relative risk and Katz confidence interval for two independent binomial proportions.
#[pyfunction]
#[pyo3(signature = (exposed_cases, exposed_total, control_cases, control_total, alpha = 0.05))]
fn relative_risk_2x2<'py>(
    py: Python<'py>,
    exposed_cases: u64,
    exposed_total: u64,
    control_cases: u64,
    control_total: u64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
}

/// Binomial proportion confidence interval (`normal`, `wilson`, `agresti_coull`, `beta`, `jeffreys`).
#[pyfunction]
#[pyo3(signature = (count, nobs, alpha = 0.05, method = "wilson"))]
fn proportion_confint<'py>(
    py: Python<'py>,
    count: u64,
    nobs: u64,
    alpha: f64,
    method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let pm = parse_prop_ci_method(method)?;
    let ci = py
        .detach(|| so_stats::proportion_confint(count, nobs, alpha, pm))
        .map_err(so_err_to_py)?;
    conf_int_to_dict(py, ci)
}

/// One-sample or two-sample Z-test for binomial proportions (accepts scalar or 1D count/nobs).
#[pyfunction]
#[pyo3(signature = (count, nobs, value = None, alternative = "two-sided"))]
fn proportions_ztest<'py>(
    py: Python<'py>,
    count: &Bound<'py, PyAny>,
    nobs: &Bound<'py, PyAny>,
    value: Option<f64>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let counts = extract_u64_scalar_or_vec(count, "count")?;
    let totals = extract_u64_scalar_or_vec(nobs, "nobs")?;
    let alt = parse_alternative(alternative)?;
    let res = py
        .detach(|| so_stats::proportions_ztest(&counts, &totals, value, alt))
        .map_err(so_err_to_py)?;
    hypothesis_test_to_dict(py, res)
}

/// Two One-Sided Tests (TOST) for independent two-sample equivalence within `[low, high]`.
#[pyfunction]
#[pyo3(signature = (x, y, low, high, equal_var = true))]
fn tost_ind<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    low: f64,
    high: f64,
    equal_var: bool,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn cohens_kappa<'py>(
    py: Python<'py>,
    table: &Bound<'py, PyAny>,
    weights: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mh = Array2F64::extract(table)?;
    let mref = mh.as_mat_ref()?;
    let kw = parse_kappa_weights(weights)?;
    let res = py
        .detach(|| so_stats::cohens_kappa(mref, kw))
        .map_err(so_err_to_py)?;
    kappa_to_dict(py, res)
}

/// Fleiss' kappa multi-rater agreement for an N x k matrix of subject-by-category counts.
#[pyfunction]
fn fleiss_kappa<'py>(py: Python<'py>, table: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let mh = Array2F64::extract(table)?;
    let mref = mh.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::fleiss_kappa(mref))
        .map_err(so_err_to_py)?;
    kappa_to_dict(py, res)
}

/// Fixed-effect or random-effects inverse-variance meta-analysis (`fixed`, `dl`, `pm`, `reml`).
#[pyfunction]
#[pyo3(signature = (effects, variances, method = "dl", alpha = 0.05))]
fn meta_analysis<'py>(
    py: Python<'py>,
    effects: &Bound<'py, PyAny>,
    variances: &Bound<'py, PyAny>,
    method: &str,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    Ok(out)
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
fn ols_1d<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_stats::ols_1d(xs, ys))
        .map_err(so_err_to_py)?;
    ols_1d_to_dict(py, res)
}

/// Closed-form scale- and shift-invariant weighted 1D simple linear regression.
#[pyfunction]
fn wls_1d<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = Array1F64::extract(weights)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let ws = wh.as_slice()?;
    let res = py
        .detach(|| so_stats::wls_1d(xs, ys, ws))
        .map_err(so_err_to_py)?;
    ols_1d_to_dict(py, res)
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
fn cv_plus_intervals<'py>(
    py: Python<'py>,
    oof_residuals: &Bound<'py, PyAny>,
    fold_ids: &Bound<'py, PyAny>,
    fold_test_preds: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let rh = Array1F64::extract(oof_residuals)?;
    let fids = extract_usize_vec(fold_ids)?;
    let ph = Array2F64::extract(fold_test_preds)?;
    let rs = rh.as_slice()?;
    let pref = ph.as_mat_ref()?;
    let res = py
        .detach(|| so_stats::cv_plus_intervals(rs, &fids, pref, alpha))
        .map_err(so_err_to_py)?;
    conformal_to_dict(py, res)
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
fn jackknife_plus_after_bootstrap<'py>(
    py: Python<'py>,
    y_train: &Bound<'py, PyAny>,
    in_bag_counts: &Bound<'py, PyAny>,
    boot_train_preds: &Bound<'py, PyAny>,
    boot_test_preds: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    aggregation: &str,
) -> PyResult<Bound<'py, PyDict>> {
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
    conformal_to_dict(py, res)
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
fn raps_prediction_sets<'py>(
    py: Python<'py>,
    cal_probs: &Bound<'py, PyAny>,
    cal_labels: &Bound<'py, PyAny>,
    test_probs: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] lambda_reg: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] k_reg: usize,
    #[pyo3(from_py_with = extract_strict_bool_py)] randomized: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] disallow_zero_sets: bool,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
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
    aps_result_to_dict(py, res)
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
fn weighted_conformal_regression<'py>(
    py: Python<'py>,
    cal_y: &Bound<'py, PyAny>,
    cal_pred: &Bound<'py, PyAny>,
    cal_weights: &Bound<'py, PyAny>,
    test_pred: &Bound<'py, PyAny>,
    test_weights: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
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
    conformal_to_dict(py, res)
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
fn enbpi_intervals<'py>(
    py: Python<'py>,
    y_train: &Bound<'py, PyAny>,
    in_bag_counts: &Bound<'py, PyAny>,
    boot_train_preds: &Bound<'py, PyAny>,
    boot_test_preds: &Bound<'py, PyAny>,
    y_test: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    aggregation: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] symmetric: bool,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] window_size: Option<usize>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] stride: usize,
) -> PyResult<Bound<'py, PyDict>> {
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
    conformal_to_dict(py, res)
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
// Submodule registration
// ============================================================================

/// Register the `stats` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "stats")?;
    // Wave B3 Conformal rich frozen handles
    sub.add_class::<PyMondrianIntervals>()?;
    sub.add_class::<PyMondrianApsResult>()?;
    sub.add_class::<PyAciResult>()?;
    sub.add_class::<PyCpsResult>()?;
    sub.add_class::<PyRcpsResult>()?;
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

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.stats", &sub)?;
    Ok(())
}
