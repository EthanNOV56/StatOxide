//! Python bindings (`statoxide.reg`) for `so-reg`.
//!
//! Exposes zero-copy NumPy and Arrow PyCapsule tabular wrappers with GIL release
//! (`py.detach`) for OLS/WLS/GLS/GLSAR, unified sandwich/HC/HAC/Cluster/CR2/Wild
//! Bootstrap covariance, regression diagnostics, GLM (+ AME), GEE, discrete choice
//! (Logit, Probit, MNLogit, Ordered, NegBin, ZIP, ZINB, Tobit, Heckman), robust &
//! quantile regression, mixed-effects (LMM REML/ML, GLMM Laplace/AGQ), penalized
//! (Ridge CV, ElasticNet CV, Debiased Lasso), and nonparametric/GAM smoothers.

use std::collections::BTreeSet;
use std::sync::Arc;

use numpy::{PyArray1, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList};
use so_core::{
    ConfigBuilder, FitDiagnostics, HacKernel, MissingPolicy, ModelColumn, SoError, SoResult, SoRng,
    SummaryTable, Table, TabularFit, VcovKind, WeightKind,
};
use so_formula::Formula;
use so_linalg::{Mat, MatRef, col_to_vec};
use so_optim::{Bounds, CoordinateDescentConfig, GramSufficientStats, IpmConfig, OptimConfig};
use so_reg::{
    BamConfig, BamFit, BamModel, BetaLink, BetaRegConfig, BetaRegModel, BinaryChoiceFit,
    ClusterSpec, DebiasedLasso, DebiasedLassoConfig, DiscreteConfig, ElasticNetModel,
    FixedXKnockoffs, FosrConfig, FosrFit, FosrPredictorFit, Fpca, FpcaConfig, FpcaFit,
    FunctionOnScalarReg, FunctionalEffectFit, FunctionalPredictor, FusedLasso, FusedLassoConfig,
    FusedLassoFit, FusedLassoSolver, GamConfig, GamFit, GamModel, GamSmoothingMethod, GamSpec,
    GamTermPrediction, GamlssAlgorithm, GamlssConfig, GamlssFamily, GamlssFit, GamlssModel,
    GamlssParamDesign, GamlssParamFit, GamlssParamSpec, GamlssPrediction, GeeConfig, GeeModel,
    GlmConfig, GlmFamily, GlmFit, GlmLink, GlmModel, GlmmApprox, GlmmConfig, GlmmFamily, GlmmFit,
    GlmmModel, GlmmRandomTerm, GlmmSpec, GlsModel, GlsarModel, GroupLasso, GroupLassoConfig,
    GroupLassoCvFit, GroupLassoFit, GroupLassoPathFit, HeckmanTwoStep, HurdleKind, HurdleModel,
    KernelReg, KernelRegKind, KnockoffConfig, KnockoffFdrMode, KnockoffMethod, KnockoffResult,
    KnockoffStat, LassoLambdaScale, LinearFit, LinearPrediction, LmFTestResult, LmmConfig, LmmFit,
    LmmModel, LmmSpec, LogitModel, MarginalEffectsResult, McpRegression, MixedLogitConfig,
    MixedLogitFit, MixedLogitModel, MmEstimator, ModelXKnockoffs, MultinomialLogit, NegBinModel,
    NestIiaDiagnostic, NestedLogitConfig, NestedLogitFit, NestedLogitModel, NlmeConfig, NlmeFit,
    NlmeFunction, NlmeMethod, NlmeModel, NlsConfig, NlsFit, NlsFunction, NlsModel, NlsPrediction,
    NlsProfileCi, NonconvexConfig, NonconvexCvFit, NonconvexFit, NonconvexMethod, NonconvexPathFit,
    NonconvexPenalty, OlsModel, OrderedLink, OrderedModel, PaceConfig, PaceFit,
    PenalizedLogitConfig, PenalizedLogitModel, PenalizedLoss, PolyhedralInferenceResult,
    PriceParam, ProbitModel, QuadratureRule, QuantRegConfig, QuantRegFit, QuantRegModel,
    QuantRegSeMethod, RandomCoefDist, RandomCovStructure, RePcaReport, RecursiveLs,
    RegistrationResult, RestrictedLsModel, RidgeCvCriterion, RidgeModel, RlmConfig, RlmCovType,
    RlmFit, RlmModel, RobustNorm, RollingOls, RollingOlsConfig, ScadRegression,
    ScalarOnFunctionReg, ScaleEstimator, ScaleMethod, SelectiveInferenceConfig,
    SelectiveInferenceResult, SelectiveInferenceRow, SmoothBasis, SmoothKernel, SmoothTerm,
    SmoothTestRow, SmoothingSpline, SofrConfig, SofrFit, SparseCurve, SparseGroupLasso,
    SparseGroupLassoConfig, SparseGroupLassoCvFit, SparseGroupLassoFit, SparseGroupLassoPathFit,
    SrvfConfig, TobitModel, VcovRequest, WildBootstrapConfig, WildBootstrapWeight, WlsModel,
    WorkingCorrelation, WtpEntry, WtpReport, ZeroInflatedFit, ZeroInflatedKind, ZeroInflatedModel,
    flsa_1d as core_flsa_1d, fraiman_muniz_depth as core_fraiman_muniz_depth,
    knockoff_threshold as core_knockoff_threshold, modified_band_depth as core_modified_band_depth,
    parse_gam_formula as core_parse_gam_formula, quadrature_weights as core_quadrature_weights,
    register_landmark as core_register_landmark, register_srvf as core_register_srvf,
    selective_inference_lasso as core_selective_inference_lasso,
    selective_inference_polyhedral as core_selective_inference_polyhedral,
    solve_knockoff_s as core_solve_knockoff_s,
};

use crate::arrow_bridge::extract_table;
use crate::infer::{PyEstimateVec, PySample};
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_bool_vec, extract_cluster_ways, extract_design_2d,
    extract_usize_vec, is_tabular_object, mat_to_pyarray2, vec_bool_to_pyarray1,
    vec_f64_to_pyarray1, vec_usize_to_pyarray1, vec_vec_f64_to_pyarray2,
};
use crate::result_common::{
    ParsedVcovOverride, PyHypothesisTestResult, PyReadonlyMapping, PyRichFit, PySummaryTable,
    compute_confint_matrix, define_frozen_mapping_handle, dict_to_pandas, dict_to_polars,
    extract_opt_f64_no_bool_py, extract_opt_u64_no_bool, extract_opt_usize_no_bool,
    extract_opt_usize_no_bool_py, mapping_contains, mapping_get, mapping_getitem, mapping_items,
    mapping_iter, mapping_keys, mapping_len, mapping_values, predictor_only_encoding,
    weight_kind_label,
};
use crate::{
    conf_int_to_dict, conf_ints_to_pylist, hypothesis_test_to_dict, parse_deferred_clusters,
    parse_deferred_time_ids, parse_hac_kernel, parse_typed_weights, so_err_to_py,
    validate_lossless_i64_excluding,
};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

fn parse_missing_policy(name: &str) -> PyResult<MissingPolicy> {
    match name.to_ascii_lowercase().as_str() {
        "omit" | "drop" => Ok(MissingPolicy::Omit),
        "raise" => Ok(MissingPolicy::Raise),
        "propagate" => Ok(MissingPolicy::Propagate),
        other => Err(PyValueError::new_err(format!(
            "invalid missing policy `{other}` (expected 'omit', 'raise', or 'propagate')"
        ))),
    }
}

fn parse_vcov_kind(
    name: &str,
    hac_kernel: HacKernel,
    hac_lags: Option<usize>,
    n_groups: usize,
    small_sample_correction: Option<bool>,
    n_boot: usize,
    seed: u64,
) -> PyResult<VcovKind> {
    match name.to_ascii_lowercase().as_str() {
        "homoskedastic" | "nonrobust" | "classical" | "iid" => Ok(VcovKind::Homoskedastic),
        "hc0" => Ok(VcovKind::HC0),
        "hc1" => Ok(VcovKind::HC1),
        "hc2" => Ok(VcovKind::HC2),
        "hc3" => Ok(VcovKind::HC3),
        "hc4" => Ok(VcovKind::HC4),
        "hac" | "newey_west" | "newey-west" | "nw" => Ok(VcovKind::HAC {
            kernel: hac_kernel,
            lags: hac_lags,
            small_sample_correction: small_sample_correction.unwrap_or(false),
        }),
        "clustered" | "cluster" | "cl" => Ok(VcovKind::Clustered {
            groups: n_groups,
            small_sample_correction: small_sample_correction.unwrap_or(true),
        }),
        "driscoll_kraay" | "driscoll-kraay" | "dk" => {
            Ok(VcovKind::DriscollKraay { lags: hac_lags })
        }
        "bootstrap" | "boot" => Ok(VcovKind::Bootstrap { n_boot, seed }),
        other => Err(PyValueError::new_err(format!(
            "invalid vcov_kind `{other}` (expected 'homoskedastic', 'hc0'..'hc4', 'hac', 'clustered', 'driscoll_kraay', or 'bootstrap')"
        ))),
    }
}

pub(crate) fn parse_glm_family(
    name: &str,
    nb_alpha: f64,
    tweedie_power: f64,
) -> PyResult<GlmFamily> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(GlmFamily::Gaussian),
        "binomial" | "bernoulli" => Ok(GlmFamily::Binomial),
        "poisson" => Ok(GlmFamily::Poisson),
        "gamma" => Ok(GlmFamily::Gamma),
        "inverse_gaussian" | "inverse-gaussian" | "inversegaussian" | "invgauss" => {
            Ok(GlmFamily::InverseGaussian)
        }
        "negative_binomial" | "negative-binomial" | "negbin" | "nb" | "nb2" => {
            Ok(GlmFamily::NegativeBinomial { alpha: nb_alpha })
        }
        "tweedie" => Ok(GlmFamily::Tweedie {
            var_power: tweedie_power,
        }),
        "quasi_poisson" | "quasipoisson" => Ok(GlmFamily::QuasiPoisson),
        "quasi_binomial" | "quasibinomial" => Ok(GlmFamily::QuasiBinomial),
        other => Err(PyValueError::new_err(format!(
            "invalid GLM family `{other}`"
        ))),
    }
}

fn parse_glm_link(name: &str, link_power: Option<f64>) -> PyResult<GlmLink> {
    let lower = name.to_ascii_lowercase();
    if let Some(inner) = lower
        .strip_prefix("power(")
        .and_then(|s| s.strip_suffix(')'))
    {
        if link_power.is_some() {
            return Err(PyValueError::new_err(
                "do not pass `link_power` together with inline `power(p)` link string",
            ));
        }
        let p = inner.trim().parse::<f64>().map_err(|_| {
            PyValueError::new_err(format!("invalid GLM power link exponent `{inner}`"))
        })?;
        return Ok(GlmLink::Power(p));
    }
    if lower == "power" {
        let p = link_power.ok_or_else(|| {
            PyValueError::new_err("link='power' requires `link_power` (finite float exponent)")
        })?;
        return Ok(GlmLink::Power(p));
    }
    if link_power.is_some() {
        return Err(PyValueError::new_err(format!(
            "`link_power` is only valid when link='power' or link=None, got link='{name}'"
        )));
    }
    match lower.as_str() {
        "identity" => Ok(GlmLink::Identity),
        "log" => Ok(GlmLink::Log),
        "logit" => Ok(GlmLink::Logit),
        "probit" => Ok(GlmLink::Probit),
        "cloglog" => Ok(GlmLink::CLogLog),
        "inverse" | "reciprocal" => Ok(GlmLink::Inverse),
        "inverse_squared" | "inverse-squared" | "inv_sq" | "inverse_power" => {
            Ok(GlmLink::InverseSquared)
        }
        "sqrt" => Ok(GlmLink::Sqrt),
        other => Err(PyValueError::new_err(format!("invalid GLM link `{other}`"))),
    }
}

pub(crate) fn resolve_glm_link(
    link: Option<&str>,
    link_power: Option<f64>,
) -> PyResult<Option<GlmLink>> {
    match (link, link_power) {
        (Some(l), lp) => Ok(Some(parse_glm_link(l, lp)?)),
        (None, Some(p)) => Ok(Some(GlmLink::Power(p))),
        (None, None) => Ok(None),
    }
}

pub(crate) fn parse_scale_method(name: &str) -> PyResult<ScaleMethod> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(ScaleMethod::Auto),
        "pearson" | "x2" => Ok(ScaleMethod::Pearson),
        "deviance" | "dev" => Ok(ScaleMethod::Deviance),
        other => {
            if let Ok(val) = other.parse::<f64>() {
                return Ok(ScaleMethod::Fixed(val));
            }
            Err(PyValueError::new_err(format!(
                "invalid scale_method `{other}` (expected 'auto', 'pearson', 'deviance', or float)"
            )))
        }
    }
}

fn parse_working_corr(name: &str) -> PyResult<WorkingCorrelation> {
    match name.to_ascii_lowercase().as_str() {
        "independence" | "ind" => Ok(WorkingCorrelation::Independence),
        "exchangeable" | "exch" => Ok(WorkingCorrelation::Exchangeable),
        "ar1" | "ar(1)" => Ok(WorkingCorrelation::Ar1),
        "unstructured" | "unstr" => Ok(WorkingCorrelation::Unstructured),
        other => Err(PyValueError::new_err(format!(
            "invalid working correlation `{other}` (expected 'independence', 'exchangeable', 'ar1', or 'unstructured')"
        ))),
    }
}

fn parse_ordered_link(name: &str) -> PyResult<OrderedLink> {
    match name.to_ascii_lowercase().as_str() {
        "logit" | "logistic" => Ok(OrderedLink::Logit),
        "probit" | "normal" => Ok(OrderedLink::Probit),
        other => Err(PyValueError::new_err(format!(
            "invalid ordered link `{other}` (expected 'logit' or 'probit')"
        ))),
    }
}

fn parse_robust_norm(name: &str, tuning: Option<f64>) -> PyResult<RobustNorm> {
    match name.to_ascii_lowercase().as_str() {
        "huber" | "hubert" | "huber_t" => Ok(RobustNorm::HuberT(tuning.unwrap_or(1.345))),
        "tukey" | "tukey_biweight" | "biweight" | "bisquare" => {
            Ok(RobustNorm::TukeyBiweight(tuning.unwrap_or(4.685)))
        }
        "andrews" | "andrews_wave" => Ok(RobustNorm::AndrewsWave(tuning.unwrap_or(1.339))),
        "hampel" => Ok(RobustNorm::Hampel(2.0, 4.0, 8.0)),
        "ramsay" | "ramsay_e" => Ok(RobustNorm::RamsayE(tuning.unwrap_or(0.3))),
        other => Err(PyValueError::new_err(format!(
            "invalid robust norm `{other}` (expected 'huber', 'tukey', 'andrews', 'hampel', or 'ramsay')"
        ))),
    }
}

fn parse_rlm_cov_type(name: &str) -> PyResult<RlmCovType> {
    match name.to_ascii_lowercase().as_str() {
        "h1" => Ok(RlmCovType::H1),
        "h2" => Ok(RlmCovType::H2),
        "h3" => Ok(RlmCovType::H3),
        other => Err(PyValueError::new_err(format!(
            "invalid RLM cov_type `{other}` (expected 'h1', 'h2', or 'h3')"
        ))),
    }
}

fn parse_scale_estimator(name: &str) -> PyResult<ScaleEstimator> {
    match name.to_ascii_lowercase().as_str() {
        "mad" => Ok(ScaleEstimator::Mad),
        "huber_proposal2" | "proposal2" | "huberscale" => Ok(ScaleEstimator::HuberProposal2),
        other => Err(PyValueError::new_err(format!(
            "invalid scale_estimator `{other}` (expected 'mad' or 'huber_proposal2')"
        ))),
    }
}

fn parse_glmm_family(name: &str) -> PyResult<GlmmFamily> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(GlmmFamily::Gaussian),
        "binomial" | "bernoulli" => Ok(GlmmFamily::Binomial),
        "poisson" => Ok(GlmmFamily::Poisson),
        "negbin2" | "nbinom2" | "negative_binomial" | "negbin" => Ok(GlmmFamily::NegBin2),
        "negbin1" | "nbinom1" => Ok(GlmmFamily::NegBin1),
        "gamma" => Ok(GlmmFamily::Gamma),
        "beta" => Ok(GlmmFamily::Beta),
        other => Err(PyValueError::new_err(format!(
            "invalid GLMM family `{other}` (expected 'gaussian', 'binomial', 'poisson', 'negbin2', 'negbin1', 'gamma', or 'beta')"
        ))),
    }
}

fn glmm_family_str(family: GlmmFamily) -> &'static str {
    match family {
        GlmmFamily::Gaussian => "gaussian",
        GlmmFamily::Binomial => "binomial",
        GlmmFamily::Poisson => "poisson",
        GlmmFamily::NegBin2 => "negbin2",
        GlmmFamily::NegBin1 => "negbin1",
        GlmmFamily::Gamma => "gamma",
        GlmmFamily::Beta => "beta",
    }
}

fn parse_gam_smoothing_method(name: &str) -> PyResult<GamSmoothingMethod> {
    match name.to_ascii_lowercase().as_str() {
        "reml" => Ok(GamSmoothingMethod::Reml),
        "ml" => Ok(GamSmoothingMethod::Ml),
        "gcv" => Ok(GamSmoothingMethod::Gcv),
        "ubre" | "cp" => Ok(GamSmoothingMethod::Ubre),
        "fixed" => Ok(GamSmoothingMethod::Fixed),
        other => Err(PyValueError::new_err(format!(
            "invalid GAM smoothing method `{other}` (expected 'reml', 'ml', 'gcv', 'ubre', or 'fixed')"
        ))),
    }
}

fn gam_smoothing_method_str(method: GamSmoothingMethod) -> &'static str {
    match method {
        GamSmoothingMethod::Gcv => "gcv",
        GamSmoothingMethod::Ubre => "ubre",
        GamSmoothingMethod::Reml => "reml",
        GamSmoothingMethod::Ml => "ml",
        GamSmoothingMethod::Fixed => "fixed",
    }
}

fn parse_random_cov_structure(
    name: &str,
    rank: Option<usize>,
    heterogeneous: bool,
) -> PyResult<RandomCovStructure> {
    match name.to_ascii_lowercase().as_str() {
        "unstructured" | "us" => Ok(RandomCovStructure::Unstructured),
        "diagonal" | "diag" => Ok(RandomCovStructure::Diagonal),
        "compound_symmetry" | "compound-symmetry" | "cs" => {
            Ok(RandomCovStructure::CompoundSymmetry { heterogeneous })
        }
        "cs_het" | "compound_symmetry_het" | "compound-symmetry-het" => {
            Ok(RandomCovStructure::CompoundSymmetry {
                heterogeneous: true,
            })
        }
        "ar1" | "ar(1)" => Ok(RandomCovStructure::Ar1),
        "ou" | "ornstein_uhlenbeck" | "ornstein-uhlenbeck" => {
            Ok(RandomCovStructure::OrnsteinUhlenbeck)
        }
        "toeplitz" | "toep" => Ok(RandomCovStructure::Toeplitz),
        "reduced_rank" | "reduced-rank" | "rr" | "factor" => {
            let r = rank.ok_or_else(|| {
                PyValueError::new_err("cov_structure='reduced_rank' requires `rank` (>= 1)")
            })?;
            Ok(RandomCovStructure::ReducedRank { rank: r })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid cov_structure `{other}` (expected 'unstructured', 'diagonal', 'compound_symmetry', 'ar1', 'ou', 'toeplitz', or 'reduced_rank')"
        ))),
    }
}

fn random_cov_structure_str(cov: RandomCovStructure) -> &'static str {
    match cov {
        RandomCovStructure::Unstructured => "unstructured",
        RandomCovStructure::Diagonal => "diagonal",
        RandomCovStructure::CompoundSymmetry {
            heterogeneous: false,
        } => "compound_symmetry",
        RandomCovStructure::CompoundSymmetry {
            heterogeneous: true,
        } => "compound_symmetry_het",
        RandomCovStructure::Ar1 => "ar1",
        RandomCovStructure::OrnsteinUhlenbeck => "ornstein_uhlenbeck",
        RandomCovStructure::Toeplitz => "toeplitz",
        RandomCovStructure::ReducedRank { .. } => "reduced_rank",
    }
}

fn parse_glmm_approx(approx: Option<&str>, n_agq: usize) -> PyResult<GlmmApprox> {
    match approx.map(str::to_ascii_lowercase).as_deref() {
        Some("laplace") => Ok(GlmmApprox::Laplace),
        Some("aghq" | "agq") => Ok(GlmmApprox::Aghq { n_agq }),
        Some(other) => Err(PyValueError::new_err(format!(
            "invalid GLMM approx `{other}` (expected 'laplace' or 'aghq')"
        ))),
        None => {
            if n_agq <= 1 {
                Ok(GlmmApprox::Laplace)
            } else {
                Ok(GlmmApprox::Aghq { n_agq })
            }
        }
    }
}

fn glmm_approx_str(approx: GlmmApprox) -> &'static str {
    match approx {
        GlmmApprox::Laplace => "laplace",
        GlmmApprox::Aghq { .. } => "aghq",
    }
}

fn repca_to_pydict<'py>(py: Python<'py>, rep: RePcaReport) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "singular_values",
        vec_f64_to_pyarray1(py, rep.singular_values),
    )?;
    out.set_item("sdev", vec_f64_to_pyarray1(py, rep.sdev))?;
    out.set_item("prop_variance", vec_f64_to_pyarray1(py, rep.prop_variance))?;
    out.set_item("cum_variance", vec_f64_to_pyarray1(py, rep.cum_variance))?;
    out.set_item("effective_rank", rep.effective_rank)?;
    out.set_item("is_singular", rep.is_singular)?;
    out.set_item("tol", rep.tol)?;
    Ok(out)
}

fn smooth_tests_to_pylist<'py>(
    py: Python<'py>,
    rows: &[SmoothTestRow],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for row in rows {
        let d = PyDict::new(py);
        d.set_item("term_label", &row.term_label)?;
        d.set_item("edf", row.edf)?;
        d.set_item("ref_df", row.ref_df)?;
        d.set_item("stat", row.stat)?;
        d.set_item("p_value", row.p_value)?;
        d.set_item("is_f_test", row.is_f_test)?;
        list.append(d)?;
    }
    Ok(list)
}

fn term_preds_to_pylist<'py>(
    py: Python<'py>,
    preds: Vec<GamTermPrediction>,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for tp in preds {
        let d = PyDict::new(py);
        d.set_item("term_label", tp.term_label)?;
        d.set_item("fit", vec_f64_to_pyarray1(py, tp.fit))?;
        d.set_item("std_errors", vec_f64_to_pyarray1(py, tp.std_errors))?;
        list.append(d)?;
    }
    Ok(list)
}

fn smooth_basis_to_pydict<'py>(
    py: Python<'py>,
    basis: &SmoothBasis,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match basis {
        SmoothBasis::PSpline {
            n_basis,
            degree,
            pen_order,
        } => {
            out.set_item("basis", "ps")?;
            out.set_item("n_basis", *n_basis)?;
            out.set_item("degree", *degree)?;
            out.set_item("pen_order", *pen_order)?;
        }
        SmoothBasis::ThinPlate { k, m, max_knots } => {
            out.set_item("basis", "tp")?;
            out.set_item("k", *k)?;
            out.set_item("m", *m)?;
            out.set_item("max_knots", *max_knots)?;
        }
        SmoothBasis::CyclicCubic { k } => {
            out.set_item("basis", "cc")?;
            out.set_item("k", *k)?;
        }
        SmoothBasis::TensorProduct {
            marginals,
            interaction_only,
        } => {
            out.set_item("basis", if *interaction_only { "ti" } else { "te" })?;
            out.set_item("interaction_only", *interaction_only)?;
            let mlist = PyList::empty(py);
            for marg in marginals {
                mlist.append(smooth_basis_to_pydict(py, marg)?)?;
            }
            out.set_item("marginals", mlist)?;
        }
        SmoothBasis::Adaptive { k, penalty_basis_k } => {
            out.set_item("basis", "ad")?;
            out.set_item("k", *k)?;
            out.set_item("penalty_basis_k", *penalty_basis_k)?;
        }
    }
    Ok(out)
}

fn parse_smooth_basis_dict(dict: &Bound<'_, PyDict>, n_cols_hint: usize) -> PyResult<SmoothBasis> {
    let kind_str: String = match dict.get_item("basis")? {
        Some(v) => v.extract::<String>()?,
        None => "ps".to_owned(),
    };
    match kind_str.to_ascii_lowercase().as_str() {
        "ps" | "p_spline" | "pspline" | "s" => {
            let n_basis: usize = match dict.get_item("n_basis")? {
                Some(v) => v.extract()?,
                None => match dict.get_item("k")? {
                    Some(v) => v.extract()?,
                    None => 10,
                },
            };
            let degree: usize = match dict.get_item("degree")? {
                Some(v) => v.extract()?,
                None => 3,
            };
            let pen_order: usize = match dict.get_item("pen_order")? {
                Some(v) => v.extract()?,
                None => match dict.get_item("m")? {
                    Some(v) => v.extract()?,
                    None => 2,
                },
            };
            Ok(SmoothBasis::PSpline {
                n_basis,
                degree,
                pen_order,
            })
        }
        "tp" | "thin_plate" | "tprs" => {
            let default_k = if n_cols_hint >= 2 { 30 } else { 10 };
            let k: usize = match dict.get_item("k")? {
                Some(v) => v.extract()?,
                None => default_k,
            };
            let m: Option<usize> = match dict.get_item("m")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
            let max_knots: usize = match dict.get_item("max_knots")? {
                Some(v) => v.extract()?,
                None => 2000,
            };
            Ok(SmoothBasis::ThinPlate { k, m, max_knots })
        }
        "cc" | "cyclic_cubic" | "cyclic" => {
            let k: usize = match dict.get_item("k")? {
                Some(v) => v.extract()?,
                None => 10,
            };
            Ok(SmoothBasis::CyclicCubic { k })
        }
        "te" | "tensor_product" | "ti" | "tensor_interaction" => {
            let default_inter = matches!(
                kind_str.to_ascii_lowercase().as_str(),
                "ti" | "tensor_interaction"
            );
            let interaction_only: bool = match dict.get_item("interaction_only")? {
                Some(v) => v.extract()?,
                None => default_inter,
            };
            let marginals: Vec<SmoothBasis> = match dict.get_item("marginals")? {
                Some(m_obj) if !m_obj.is_none() => {
                    let mut out = Vec::new();
                    for item in m_obj.try_iter()? {
                        let elem = item?;
                        let sub_dict = elem.cast::<PyDict>().map_err(|_| {
                            PyTypeError::new_err("tensor product marginals must be dicts")
                        })?;
                        out.push(parse_smooth_basis_dict(sub_dict, 1)?);
                    }
                    out
                }
                _ => {
                    let k: usize = match dict.get_item("k")? {
                        Some(v) => v.extract()?,
                        None => 6,
                    };
                    let m_count = n_cols_hint.max(2);
                    (0..m_count).map(|_| SmoothBasis::thin_plate(k)).collect()
                }
            };
            Ok(SmoothBasis::TensorProduct {
                marginals,
                interaction_only,
            })
        }
        "ad" | "adaptive" => {
            let k: usize = match dict.get_item("k")? {
                Some(v) => v.extract()?,
                None => 15,
            };
            let penalty_basis_k: usize = match dict.get_item("penalty_basis_k")? {
                Some(v) => v.extract()?,
                None => match dict.get_item("m")? {
                    Some(v) => v.extract()?,
                    None => 5,
                },
            };
            Ok(SmoothBasis::Adaptive { k, penalty_basis_k })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid smooth basis `{other}` (expected 'ps', 'tp', 'cc', 'te', 'ti', or 'ad')"
        ))),
    }
}

fn parse_smooth_terms(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SmoothTerm>> {
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("`smooth_terms` must be a sequence of smooth term dicts")
    })?;
    let mut terms = Vec::new();
    for (idx, item) in iter.enumerate() {
        let elem = item?;
        let dict = elem
            .cast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("each entry in `smooth_terms` must be a dict"))?;
        let cols: Vec<usize> = match dict.get_item("cols")? {
            Some(c_obj) => {
                if let Ok(single) = c_obj.extract::<usize>() {
                    vec![single]
                } else {
                    extract_usize_vec(&c_obj)?
                }
            }
            None => match dict.get_item("col_indices")? {
                Some(c_obj) => extract_usize_vec(&c_obj)?,
                None => vec![idx],
            },
        };
        let basis = parse_smooth_basis_dict(dict, cols.len())?;
        let label: String = match dict.get_item("label")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => format!("s(x{})", cols.first().copied().unwrap_or(idx)),
        };
        let mut term = SmoothTerm::new(label, basis, cols);
        if let Some(sp) = dict.get_item("scale_penalty")? {
            term.scale_penalty = sp.extract::<bool>()?;
        }
        terms.push(term);
    }
    Ok(terms)
}

fn extract_smooth_mat_f64(obj: &Bound<'_, PyAny>, n_obs: Option<usize>) -> PyResult<Mat<f64>> {
    if let Ok(arr2) = Array2F64::extract(obj) {
        return Ok(arr2.as_mat_ref()?.to_owned_mat());
    }
    if let Ok(arr1) = Array1F64::extract(obj) {
        let s = arr1.as_slice()?;
        return Ok(Mat::from_fn(s.len(), 1, |i, _| s[i]));
    }
    let cols = extract_smooth_matrix(obj, n_obs, None)?;
    let s = cols.len();
    let n = cols.first().map_or(0, Vec::len);
    for (j, c) in cols.iter().enumerate() {
        if c.len() != n {
            return Err(PyValueError::new_err(format!(
                "smooth covariate column {j} length {} does not match {n}",
                c.len()
            )));
        }
    }
    Ok(Mat::from_fn(n, s, |i, j| cols[j][i]))
}

fn tabular_fit_tidy<'py, T: TabularFit>(
    fit: &T,
    py: Python<'py>,
    conf_int: bool,
    level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = fit.coefficient_rows();
    let n = rows.len();
    let mut terms = Vec::with_capacity(n);
    let mut est = Vec::with_capacity(n);
    let mut se = Vec::with_capacity(n);
    let mut stat = Vec::with_capacity(n);
    let mut pval = Vec::with_capacity(n);
    for r in &rows {
        terms.push(r.name.clone());
        est.push(r.estimate);
        se.push(r.std_error);
        stat.push(r.statistic);
        pval.push(r.p_value);
    }
    let out = PyDict::new(py);
    out.set_item("term", terms)?;
    out.set_item("estimate", vec_f64_to_pyarray1(py, est.clone()))?;
    out.set_item("std_error", vec_f64_to_pyarray1(py, se.clone()))?;
    out.set_item("statistic", vec_f64_to_pyarray1(py, stat))?;
    out.set_item("p_value", vec_f64_to_pyarray1(py, pval))?;
    if conf_int {
        let d = fit.fit_diagnostics();
        let df_t = if d.df_resid.is_finite() && d.df_resid > 0.0 {
            Some(d.df_resid)
        } else {
            None
        };
        let ci = compute_confint_matrix(&est, &se, df_t, level).map_err(so_err_to_py)?;
        let lo: Vec<f64> = (0..n).map(|j| ci[(j, 0)]).collect();
        let hi: Vec<f64> = (0..n).map(|j| ci[(j, 1)]).collect();
        out.set_item("conf_low", vec_f64_to_pyarray1(py, lo))?;
        out.set_item("conf_high", vec_f64_to_pyarray1(py, hi))?;
    }
    Ok(out)
}

fn tabular_fit_glance<'py, T: TabularFit>(
    fit: &T,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = fit.fit_diagnostics();
    let out = PyDict::new(py);
    out.set_item("n_obs", d.n_obs)?;
    out.set_item("df_model", d.df_model)?;
    out.set_item("df_resid", d.df_resid)?;
    out.set_item("log_likelihood", d.log_likelihood)?;
    out.set_item("aic", d.aic)?;
    out.set_item("bic", d.bic)?;
    out.set_item("r_squared", d.r_squared)?;
    out.set_item("adj_r_squared", d.adj_r_squared)?;
    out.set_item("converged", d.converged)?;
    out.set_item("iterations", d.iterations)?;
    out.set_item("weight_kind", weight_kind_label(d.weight_kind))?;
    out.set_item("n_raw", d.n_raw)?;
    out.set_item("n_active", d.n_active)?;
    out.set_item("n_eff", d.n_eff)?;
    Ok(out)
}

fn parse_ridge_criterion(name: &str) -> PyResult<RidgeCvCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "gcv" => Ok(RidgeCvCriterion::Gcv),
        "loocv" | "loo" => Ok(RidgeCvCriterion::Loocv),
        other => Err(PyValueError::new_err(format!(
            "invalid ridge CV criterion `{other}` (expected 'gcv' or 'loocv')"
        ))),
    }
}

fn parse_wild_weight(name: &str) -> PyResult<WildBootstrapWeight> {
    match name.to_ascii_lowercase().as_str() {
        "rademacher" => Ok(WildBootstrapWeight::Rademacher),
        "webb" | "webb6" => Ok(WildBootstrapWeight::Webb6),
        other => Err(PyValueError::new_err(format!(
            "invalid wild bootstrap weight `{other}` (expected 'rademacher' or 'webb6')"
        ))),
    }
}

fn parse_quantreg_se_method(
    se_method: &str,
    n_boot: usize,
    seed: u64,
) -> PyResult<QuantRegSeMethod> {
    match se_method.to_ascii_lowercase().as_str() {
        "powell" | "powell_kernel" | "ker" => Ok(QuantRegSeMethod::PowellKernel),
        "bootstrap" | "boot" => Ok(QuantRegSeMethod::Bootstrap { n_boot, seed }),
        other => Err(PyValueError::new_err(format!(
            "invalid quantreg se_method `{other}` (expected 'powell' or 'bootstrap')"
        ))),
    }
}

fn parse_hurdle_kind(name: &str) -> PyResult<HurdleKind> {
    match name.to_ascii_lowercase().as_str() {
        "poisson" | "pois" => Ok(HurdleKind::Poisson),
        "negbin" | "negative_binomial" | "negative-binomial" | "nb" | "nb2" => {
            Ok(HurdleKind::NegBin)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid hurdle kind `{other}` (expected 'poisson' or 'negbin')"
        ))),
    }
}

fn parse_kernel_reg_kind(name: &str) -> PyResult<KernelRegKind> {
    match name.to_ascii_lowercase().as_str() {
        "nadaraya_watson" | "nadaraya-watson" | "nw" | "local_constant" => {
            Ok(KernelRegKind::NadarayaWatson)
        }
        "local_linear" | "local-linear" | "ll" => Ok(KernelRegKind::LocalLinear),
        other => Err(PyValueError::new_err(format!(
            "invalid kernel regression kind `{other}` (expected 'nadaraya_watson' or 'local_linear')"
        ))),
    }
}

fn parse_smooth_kernel(name: &str) -> PyResult<SmoothKernel> {
    match name.to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => Ok(SmoothKernel::Gaussian),
        "epanechnikov" | "epa" => Ok(SmoothKernel::Epanechnikov),
        "tricube" => Ok(SmoothKernel::Tricube),
        other => Err(PyValueError::new_err(format!(
            "invalid smoothing kernel `{other}` (expected 'gaussian', 'epanechnikov', or 'tricube')"
        ))),
    }
}

fn parse_beta_link(name: &str) -> PyResult<BetaLink> {
    match name.to_ascii_lowercase().as_str() {
        "logit" | "logistic" => Ok(BetaLink::Logit),
        "probit" | "normal" => Ok(BetaLink::Probit),
        "cloglog" | "complementary_log_log" => Ok(BetaLink::Cloglog),
        other => Err(PyValueError::new_err(format!(
            "invalid beta regression link `{other}` (expected 'logit', 'probit', or 'cloglog')"
        ))),
    }
}

fn beta_link_name(link: BetaLink) -> &'static str {
    match link {
        BetaLink::Logit => "logit",
        BetaLink::Probit => "probit",
        BetaLink::Cloglog => "cloglog",
    }
}

fn count_first_way_groups(cluster_ways: Option<&[Vec<usize>]>) -> usize {
    cluster_ways
        .and_then(<[Vec<usize>]>::first)
        .map_or(0, |c| c.iter().copied().collect::<BTreeSet<_>>().len())
}

fn extract_constraint_matrix(obj: &Bound<'_, PyAny>) -> PyResult<Mat<f64>> {
    if let Ok(m) = Array2F64::extract(obj) {
        return Ok(m.as_mat_ref()?.to_owned_mat());
    }
    if let Ok(v) = Array1F64::extract(obj) {
        let s = v.as_slice()?;
        return Ok(Mat::from_fn(1, s.len(), |_, j| s[j]));
    }
    Err(PyTypeError::new_err(
        "constraint matrix R must be a 1D or 2D float array",
    ))
}

fn extract_vec_or_scalar(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(s) = obj.extract::<f64>() {
        return Ok(vec![s]);
    }
    let h = Array1F64::extract(obj)?;
    Ok(h.as_slice()?.to_vec())
}

fn extract_smooth_matrix(
    x_smooths: &Bound<'_, PyAny>,
    n_obs: Option<usize>,
    expected_n_smooths: Option<usize>,
) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(arr2) = x_smooths.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr2.as_array();
        let shape = arr2.shape();
        let (n, s) = (shape[0], shape[1]);
        return Ok((0..s)
            .map(|j| (0..n).map(|i| view[(i, j)]).collect())
            .collect());
    }
    let iter = x_smooths.try_iter()?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        let h = Array1F64::extract(&elem)?;
        out.push(h.as_slice()?.to_vec());
    }
    let is_row_oriented = match (n_obs, expected_n_smooths) {
        (Some(n), _) => out.len() == n && out.first().is_some_and(|r| r.len() != n),
        (None, Some(s)) => out.len() != s && out.first().is_some_and(|r| r.len() == s),
        (None, None) => false,
    };
    if is_row_oriented {
        let s = out.first().map_or(0, Vec::len);
        Ok((0..s)
            .map(|j| out.iter().map(|row| row[j]).collect())
            .collect())
    } else {
        Ok(out)
    }
}

enum FormulaPredInput<'py> {
    Matrix(Array2F64<'py>),
    Table(Table),
}

fn extract_formula_pred_input<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
) -> PyResult<FormulaPredInput<'py>> {
    if is_tabular_object(obj)? {
        return Ok(FormulaPredInput::Table(extract_table(py, obj)?));
    }
    if let Ok(m) = Array2F64::extract(obj) {
        return Ok(FormulaPredInput::Matrix(m));
    }
    let tbl = extract_table(py, obj)?;
    Ok(FormulaPredInput::Table(tbl))
}

fn linear_prediction_to_dict<'py>(
    py: Python<'py>,
    pred: &LinearPrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("mean", PyArray1::from_slice(py, &pred.mean))?;
    out.set_item("se_mean", PyArray1::from_slice(py, &pred.se_mean))?;
    out.set_item("ci_lower", PyArray1::from_slice(py, &pred.ci_lower))?;
    out.set_item("ci_upper", PyArray1::from_slice(py, &pred.ci_upper))?;
    out.set_item("se_obs", PyArray1::from_slice(py, &pred.se_obs))?;
    out.set_item("pi_lower", PyArray1::from_slice(py, &pred.pi_lower))?;
    out.set_item("pi_upper", PyArray1::from_slice(py, &pred.pi_upper))?;
    Ok(out)
}

struct GlmOutputs {
    fit: GlmFit,
    x_retained: Mat<f64>,
    y_retained: Vec<f64>,
    kept_rows: Option<Vec<usize>>,
    ame: Option<MarginalEffectsResult>,
    mem: Option<MarginalEffectsResult>,
    pred_mean: Option<Vec<f64>>,
    pred_linear: Option<Vec<f64>>,
}

struct BinaryChoiceOutputs {
    fit: BinaryChoiceFit,
    ame: Option<MarginalEffectsResult>,
    mem: Option<MarginalEffectsResult>,
    pred_proba: Option<Vec<f64>>,
}

struct LinearOutputs {
    fit: LinearFit,
    x_retained: Option<Mat<f64>>,
    kept_rows: Option<Vec<usize>>,
    predictions: Option<LinearPrediction>,
    wald_test: Option<so_core::HypothesisTest>,
    is_gls: bool,
}

fn quantreg_fit_to_dict<'py>(
    py: Python<'py>,
    fit: QuantRegFit,
    predicted: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("tau", fit.tau)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("check_loss", fit.check_loss)?;
    out.set_item("pseudo_r2", fit.pseudo_r2)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    match predicted {
        Some(p) => out.set_item("predicted", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(out)
}

fn lm_f_test_to_dict<'py>(py: Python<'py>, res: LmFTestResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("lm", hypothesis_test_to_dict(py, res.lm)?)?;
    out.set_item("f_test", hypothesis_test_to_dict(py, res.f_test)?)?;
    Ok(out)
}

fn marginal_effects_to_dict<'py>(
    py: Python<'py>,
    me: &MarginalEffectsResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("col_names", me.col_names.clone())?;
    out.set_item("effects", PyArray1::from_slice(py, &me.effects))?;
    out.set_item("std_errors", PyArray1::from_slice(py, &me.std_errors))?;
    out.set_item("z_values", PyArray1::from_slice(py, &me.z_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &me.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &me.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, me.vcov.as_ref())?)?;
    Ok(out)
}

fn linear_fit_to_dict<'py>(py: Python<'py>, fit: &LinearFit) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let out = PyDict::new(py);
    out.set_item("coefficients", PyArray1::from_slice(py, &fit.coefficients))?;
    out.set_item("std_errors", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("t_values", PyArray1::from_slice(py, &fit.t_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("r_squared", fit.r_squared)?;
    out.set_item("adj_r_squared", fit.adj_r_squared)?;
    out.set_item("f_statistic", fit.f_statistic)?;
    out.set_item("f_p_value", fit.f_p_value)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("rss", fit.rss)?;
    out.set_item("tss", fit.tss)?;
    out.set_item("ess", fit.ess)?;
    out.set_item("df_model", fit.df_model)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item("rank", fit.rank)?;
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
    out.set_item("hat_diag", PyArray1::from_slice(py, &fit.hat_diag))?;
    out.set_item(
        "cooks_distance",
        PyArray1::from_slice(py, &fit.cooks_distance),
    )?;
    out.set_item("dffits", PyArray1::from_slice(py, &fit.dffits))?;
    out.set_item(
        "studentized_residuals",
        PyArray1::from_slice(py, &fit.studentized_residuals),
    )?;
    out.set_item("vif", PyArray1::from_slice(py, &fit.vif))?;
    out.set_item("residuals", PyArray1::from_slice(py, &fit.residuals))?;
    out.set_item("fitted", PyArray1::from_slice(py, &fit.fitted))?;
    out.set_item("col_names", fit.col_names.clone())?;
    out.set_item("summary", summary_md)?;
    Ok(out)
}

fn glm_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &GlmFit,
    ame: Option<&MarginalEffectsResult>,
    mem: Option<&MarginalEffectsResult>,
    pred_mean: Option<&[f64]>,
    pred_linear: Option<&[f64]>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let vcov_label = fit.vcov_kind.to_string();
    let out = PyDict::new(py);
    out.set_item("coefficients", PyArray1::from_slice(py, &fit.coefficients))?;
    out.set_item("std_errors", PyArray1::from_slice(py, &fit.std_errors))?;
    out.set_item("z_values", PyArray1::from_slice(py, &fit.z_values))?;
    out.set_item("p_values", PyArray1::from_slice(py, &fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_kind", vcov_label)?;
    out.set_item("mu", PyArray1::from_slice(py, &fit.mu))?;
    out.set_item("eta", PyArray1::from_slice(py, &fit.eta))?;
    out.set_item("deviance", fit.deviance)?;
    out.set_item("null_deviance", fit.null_deviance)?;
    out.set_item("pearson_chi2", fit.pearson_chi2)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item(
        "deviance_residuals",
        PyArray1::from_slice(py, &fit.deviance_residuals),
    )?;
    out.set_item(
        "pearson_residuals",
        PyArray1::from_slice(py, &fit.pearson_residuals),
    )?;
    out.set_item(
        "working_residuals",
        PyArray1::from_slice(py, &fit.working_residuals),
    )?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("rank", fit.rank)?;
    out.set_item("df_resid", fit.df_resid)?;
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
    out.set_item("col_names", fit.col_names.clone())?;
    out.set_item("summary", summary_md)?;
    match ame {
        Some(m) => out.set_item("ame", marginal_effects_to_dict(py, m)?)?,
        None => out.set_item("ame", py.None())?,
    }
    match mem {
        Some(m) => out.set_item("mem", marginal_effects_to_dict(py, m)?)?,
        None => out.set_item("mem", py.None())?,
    }
    match pred_mean {
        Some(p) => out.set_item("predicted_mean", PyArray1::from_slice(py, p))?,
        None => out.set_item("predicted_mean", py.None())?,
    }
    match pred_linear {
        Some(p) => out.set_item("predicted_linear", PyArray1::from_slice(py, p))?,
        None => out.set_item("predicted_linear", py.None())?,
    }
    Ok(out)
}

/// Align post-fit `clusters` arrays to the retained sample (accepting either `n_obs` directly
/// or `n_obs_raw` when `kept_rows` recorded omitted rows).
fn align_postfit_clusters(
    ways: Vec<Vec<usize>>,
    n_obs: usize,
    n_obs_raw: usize,
    kept_rows: Option<&[usize]>,
) -> Vec<Vec<usize>> {
    if let Some(kr) = kept_rows
        && n_obs != n_obs_raw
        && ways.iter().all(|w| w.len() == n_obs_raw)
    {
        return ways
            .into_iter()
            .map(|w| kr.iter().map(|&r| w[r]).collect())
            .collect();
    }
    ways
}

/// Align post-fit `time_ids` array to the retained sample.
fn align_postfit_time_ids(
    tids: Vec<usize>,
    n_obs: usize,
    n_obs_raw: usize,
    kept_rows: Option<&[usize]>,
) -> Vec<usize> {
    if let Some(kr) = kept_rows
        && n_obs != n_obs_raw
        && tids.len() == n_obs_raw
    {
        return kr.iter().map(|&r| tids[r]).collect();
    }
    tids
}

type RetainedMatrixSample = (Mat<f64>, Vec<f64>, Option<Vec<usize>>);

/// Compute retained `(x_retained, y_retained, kept_rows)` for matrix OLS/WLS/GLM fits when
/// `MissingPolicy::Omit` dropped rows, or copy `xref`/`ys` directly on the fast no-omission path.
fn retain_matrix_sample(
    xref: MatRef<'_, f64>,
    ys: &[f64],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    prior_weights: Option<&[f64]>,
    n_obs: usize,
    policy: MissingPolicy,
) -> so_core::SoResult<RetainedMatrixSample> {
    let n_raw = xref.nrows();
    if n_obs >= n_raw {
        return Ok((xref.to_owned_mat(), ys.to_vec(), None));
    }
    let p = xref.ncols();
    let x_cols: Vec<Vec<f64>> = (0..p)
        .map(|j| (0..n_raw).map(|i| xref[(i, j)]).collect())
        .collect();
    let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 4);
    scan_cols.push(("y", ys));
    for col in &x_cols {
        scan_cols.push(("x", col.as_slice()));
    }
    if let Some(off) = offset {
        scan_cols.push(("offset", off));
    }
    if let Some(w_raw) = weights {
        scan_cols.push(("weights", w_raw));
    }
    if let Some(pw) = prior_weights {
        scan_cols.push(("prior_weights", pw));
    }
    let kept = policy.listwise_kept_rows(n_raw, &scan_cols)?;
    let x_kept = Mat::from_fn(kept.len(), p, |r, j| xref[(kept[r], j)]);
    let y_kept: Vec<f64> = kept.iter().map(|&r| ys[r]).collect();
    Ok((x_kept, y_kept, Some(kept)))
}

/// Frozen linear regression result handle returned by `fit_ols`, `fit_ols_formula`,
/// `fit_wls`, and `fit_gls`.
#[pyclass(frozen, mapping, name = "LinearResult", module = "statoxide.reg")]
pub(crate) struct PyLinearResult {
    pub(crate) fit: Arc<LinearFit>,
    x_retained: Option<Mat<f64>>,
    kept_rows: Option<Vec<usize>>,
    predictions: Option<LinearPrediction>,
    wald_test: Option<so_core::HypothesisTest>,
    is_gls: bool,
}

impl From<LinearOutputs> for PyLinearResult {
    fn from(o: LinearOutputs) -> Self {
        Self {
            fit: Arc::new(o.fit),
            x_retained: o.x_retained,
            kept_rows: o.kept_rows,
            predictions: o.predictions,
            wald_test: o.wald_test,
            is_gls: o.is_gls,
        }
    }
}

impl PyRichFit for PyLinearResult {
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
        &self.fit.t_values
    }

    fn p_values_slice(&self) -> &[f64] {
        &self.fit.p_values
    }

    fn inference_df(&self) -> Option<f64> {
        Some(self.fit.df_resid)
    }

    fn extra_glance_fields<'py>(&self, _py: Python<'py>, out: &Bound<'py, PyDict>) -> PyResult<()> {
        out.set_item("sigma", self.fit.sigma)?;
        out.set_item("rss", self.fit.rss)?;
        out.set_item("tss", self.fit.tss)?;
        out.set_item("ess", self.fit.ess)?;
        out.set_item("f_statistic", self.fit.f_statistic)?;
        out.set_item("f_p_value", self.fit.f_p_value)?;
        out.set_item("rank", self.fit.rank)?;
        out.set_item("vcov_kind", self.fit.vcov_kind.to_string())?;
        Ok(())
    }
}

impl PyLinearResult {
    #[allow(
        clippy::too_many_arguments,
        reason = "shared refit-free covariance helper for LinearResult.vcov, confint, and etable"
    )]
    fn with_vcov_fit(
        &self,
        py: Python<'_>,
        vcov_kind: &str,
        clusters: Option<&Bound<'_, PyAny>>,
        max_lags: Option<usize>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'_, PyAny>>,
        clip_psd: bool,
        n_boot: Option<usize>,
        seed: Option<u64>,
    ) -> PyResult<LinearFit> {
        if self.is_gls {
            return Err(PyValueError::new_err(
                "refit-free vcov() recomputation with a different `vcov_kind` is not supported on GLS fits; pass `vcov_kind` to `fit_gls` directly",
            ));
        }
        let x_ret = self.x_retained.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "refit-free vcov() requires retained design matrix (unavailable on this fit)",
            )
        })?;
        let cluster_ways = match clusters {
            Some(c) => Some(align_postfit_clusters(
                extract_cluster_ways(c)?,
                self.fit.n_obs,
                self.fit.n_obs_raw,
                self.kept_rows.as_deref(),
            )),
            None => None,
        };
        let tids = match time_ids {
            Some(t) => Some(align_postfit_time_ids(
                extract_usize_vec(t)?,
                self.fit.n_obs,
                self.fit.n_obs_raw,
                self.kept_rows.as_deref(),
            )),
            None => None,
        };
        let n_groups = count_first_way_groups(cluster_ways.as_deref());
        let hac_k = parse_hac_kernel(kernel)?;
        let kind = parse_vcov_kind(
            vcov_kind,
            hac_k,
            max_lags,
            n_groups,
            small_sample_correction,
            n_boot.unwrap_or(500),
            seed.unwrap_or(42),
        )?;
        py.detach(|| -> so_core::SoResult<LinearFit> {
            let mut ways_refs = Vec::new();
            let mut req = build_linear_vcov_request(
                kind,
                cluster_ways.as_deref(),
                &mut ways_refs,
                tids.as_deref(),
                max_lags,
                clip_psd,
            )?;
            req.df_resid = self.fit.df_resid;
            self.fit.with_vcov(x_ret.as_ref(), &req)
        })
        .map_err(so_err_to_py)
    }

    pub(crate) fn to_model_column(
        &self,
        py: Python<'_>,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        match vcov_override {
            None => Ok(ModelColumn::from_fit(self.fit.as_ref())),
            Some(ov) => {
                let updated = self.with_vcov_fit(
                    py,
                    &ov.vcov_kind,
                    ov.clusters.as_ref(),
                    ov.max_lags,
                    &ov.kernel,
                    ov.small_sample_correction,
                    ov.time_ids.as_ref(),
                    ov.clip_psd,
                    ov.n_boot,
                    ov.seed,
                )?;
                Ok(ModelColumn::from_fit(&updated))
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared refit-free covariance helper for LinearResult.vcov and LinearResult.confint"
    )]
    fn compute_vcov_mat(
        &self,
        py: Python<'_>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'_, PyAny>>,
        max_lags: Option<usize>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'_, PyAny>>,
        clip_psd: bool,
        n_boot: Option<usize>,
        seed: Option<u64>,
    ) -> PyResult<Mat<f64>> {
        let Some(kind_str) = vcov_kind else {
            if clusters.is_some()
                || max_lags.is_some()
                || time_ids.is_some()
                || n_boot.is_some()
                || seed.is_some()
                || small_sample_correction.is_some()
            {
                return Err(PyValueError::new_err(
                    "clusters, max_lags, time_ids, small_sample_correction, n_boot, and seed require `vcov_kind` to be specified",
                ));
            }
            return Ok(self.fit.vcov.clone());
        };
        let updated = self.with_vcov_fit(
            py,
            kind_str,
            clusters,
            max_lags,
            kernel,
            small_sample_correction,
            time_ids,
            clip_psd,
            n_boot,
            seed,
        )?;
        Ok(updated.vcov)
    }
}

#[pymethods]
impl PyLinearResult {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.std_errors)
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
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
    }
    #[getter]
    fn vcov_kind(&self) -> String {
        self.fit.vcov_kind.to_string()
    }
    #[getter]
    fn r_squared(&self) -> f64 {
        self.fit.r_squared
    }
    #[getter]
    fn adj_r_squared(&self) -> f64 {
        self.fit.adj_r_squared
    }
    #[getter]
    fn f_statistic(&self) -> f64 {
        self.fit.f_statistic
    }
    #[getter]
    fn f_p_value(&self) -> f64 {
        self.fit.f_p_value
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
    fn sigma(&self) -> f64 {
        self.fit.sigma
    }
    #[getter]
    fn rss(&self) -> f64 {
        self.fit.rss
    }
    #[getter]
    fn tss(&self) -> f64 {
        self.fit.tss
    }
    #[getter]
    fn ess(&self) -> f64 {
        self.fit.ess
    }
    #[getter]
    fn df_model(&self) -> f64 {
        self.fit.df_model
    }
    #[getter]
    fn df_resid(&self) -> f64 {
        self.fit.df_resid
    }
    #[getter]
    fn rank(&self) -> usize {
        self.fit.rank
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
    fn hat_diag<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.hat_diag)
    }
    #[getter]
    fn cooks_distance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.cooks_distance)
    }
    #[getter]
    fn dffits<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.dffits)
    }
    #[getter]
    fn studentized_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.studentized_residuals)
    }
    #[getter]
    fn vif<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.vif)
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.residuals)
    }
    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.fitted)
    }
    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn predictions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.predictions {
            Some(p) => Ok(linear_prediction_to_dict(py, p)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn wald_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.wald_test {
            Some(w) => Ok(hypothesis_test_to_dict(py, w.clone())?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }

    /// Return a structured [`SummaryTable`] of estimation results.
    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    /// Return the parameter covariance matrix, optionally recomputing an alternative
    /// HC/Cluster/HAC/Driscoll-Kraay/Bootstrap covariance without refitting coefficients.
    #[pyo3(signature = (vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true, n_boot = None, seed = None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free linear covariance override surface"
    )]
    fn vcov<'py>(
        &self,
        py: Python<'py>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        clip_psd: bool,
        n_boot: Option<&Bound<'py, PyAny>>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let n_boot_val = extract_opt_usize_no_bool(n_boot, "n_boot")?;
        let seed_val = extract_opt_u64_no_bool(seed, "seed")?;
        let mat = self.compute_vcov_mat(
            py,
            vcov_kind,
            clusters,
            max_lags_val,
            kernel,
            small_sample_correction,
            time_ids,
            clip_psd,
            n_boot_val,
            seed_val,
        )?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Return a `(p, 2)` array of Student-t confidence intervals `[lower, upper]` at coverage `level`.
    #[pyo3(signature = (level = 0.95, vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true, n_boot = None, seed = None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free confidence interval override surface"
    )]
    fn confint<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        clip_psd: bool,
        n_boot: Option<&Bound<'py, PyAny>>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let n_boot_val = extract_opt_usize_no_bool(n_boot, "n_boot")?;
        let seed_val = extract_opt_u64_no_bool(seed, "seed")?;
        let se_owned: Vec<f64>;
        let se_slice: &[f64] = if vcov_kind.is_some()
            || clusters.is_some()
            || max_lags_val.is_some()
            || time_ids.is_some()
            || n_boot_val.is_some()
            || seed_val.is_some()
            || small_sample_correction.is_some()
        {
            let vmat = self.compute_vcov_mat(
                py,
                vcov_kind,
                clusters,
                max_lags_val,
                kernel,
                small_sample_correction,
                time_ids,
                clip_psd,
                n_boot_val,
                seed_val,
            )?;
            se_owned = (0..vmat.nrows())
                .map(|j| vmat[(j, j)].max(0.0).sqrt())
                .collect();
            &se_owned
        } else {
            &self.fit.std_errors
        };
        let ci = compute_confint_matrix(
            &self.fit.coefficients,
            se_slice,
            Some(self.fit.df_resid),
            level,
        )
        .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    /// Predict responses on `x_new` (2D NumPy array, or DataFrame/Arrow table when fit via formula).
    #[pyo3(signature = (x_new, interval = None, level = 0.95, new_weights = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        interval: Option<&str>,
        level: f64,
        new_weights: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let pred_in = extract_formula_pred_input(py, x_new)?;
        let pred_ref = match &pred_in {
            FormulaPredInput::Matrix(m) => Ok(m.as_mat_ref()?),
            FormulaPredInput::Table(t) => Err(t),
        };
        let nw_holder = match new_weights {
            Some(w) => Some(Array1F64::extract(w)?),
            None => None,
        };
        let nw_slice = match &nw_holder {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };

        let Some(interval_mode) = interval else {
            if nw_slice.is_some() {
                return Err(PyValueError::new_err(
                    "`new_weights` requires `interval='confidence'` or `interval='prediction'`",
                ));
            }
            let preds = py
                .detach(|| -> so_core::SoResult<Vec<f64>> {
                    match pred_ref {
                        Ok(xm) => self.fit.predict(xm),
                        Err(tbl) => self.fit.predict_table(&tbl.as_view()),
                    }
                })
                .map_err(so_err_to_py)?;
            return Ok(vec_f64_to_pyarray1(py, preds).into_any());
        };

        let mode_lower = interval_mode.to_ascii_lowercase();
        let is_pred_interval = match mode_lower.as_str() {
            "confidence" | "ci" => false,
            "prediction" | "pi" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid interval `{other}` (expected None, 'confidence', or 'prediction')"
                )));
            }
        };
        if !level.is_finite() || level <= 0.0 || level >= 1.0 {
            return Err(PyValueError::new_err(format!(
                "level must lie strictly in (0, 1), got {level}"
            )));
        }
        let alpha = 1.0 - level;
        let pred = py
            .detach(|| -> so_core::SoResult<LinearPrediction> {
                match pred_ref {
                    Ok(xm) => self
                        .fit
                        .predict_with_intervals_weighted(xm, alpha, nw_slice),
                    Err(tbl) => {
                        let enc = self.fit.encoding.as_ref().ok_or_else(|| {
                            so_core::SoError::UnsupportedOperation(
                                "LinearResult.predict on a table/DataFrame requires a model fit via `fit_ols_formula`"
                                    .to_owned(),
                            )
                        })?;
                        let pred_enc = predictor_only_encoding(enc, false, false);
                        let dm_new =
                            pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
                        self.fit
                            .predict_with_intervals_weighted(dm_new.x.as_ref(), alpha, nw_slice)
                    }
                }
            })
            .map_err(so_err_to_py)?;
        let out = linear_prediction_to_dict(py, &pred)?;
        if is_pred_interval {
            out.set_item("lower", PyArray1::from_slice(py, &pred.pi_lower))?;
            out.set_item("upper", PyArray1::from_slice(py, &pred.pi_upper))?;
        } else {
            out.set_item("lower", PyArray1::from_slice(py, &pred.ci_lower))?;
            out.set_item("upper", PyArray1::from_slice(py, &pred.ci_upper))?;
        }
        Ok(out.into_any())
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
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
            "LinearResult(n_obs={}, n_params={}, r_squared={:.4}, vcov_kind={:?})",
            self.fit.n_obs,
            self.fit.coefficients.len(),
            self.fit.r_squared,
            self.fit.vcov_kind.to_string(),
        )
    }
}

impl PyReadonlyMapping for PyLinearResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = linear_fit_to_dict(py, &self.fit)?;
        match &self.predictions {
            Some(p) => out.set_item("predictions", linear_prediction_to_dict(py, p)?)?,
            None => out.set_item("predictions", py.None())?,
        }
        match &self.wald_test {
            Some(w) => out.set_item("wald_test", hypothesis_test_to_dict(py, w.clone())?)?,
            None => out.set_item("wald_test", py.None())?,
        }
        Ok(out)
    }
}

/// Frozen Generalized Linear Model result handle returned by `fit_glm` and `fit_glm_formula`.
#[pyclass(frozen, mapping, name = "GlmResult", module = "statoxide.reg")]
pub(crate) struct PyGlmResult {
    pub(crate) fit: Arc<GlmFit>,
    x_retained: Mat<f64>,
    y_retained: Vec<f64>,
    kept_rows: Option<Vec<usize>>,
    ame: Option<MarginalEffectsResult>,
    mem: Option<MarginalEffectsResult>,
    pred_mean: Option<Vec<f64>>,
    pred_linear: Option<Vec<f64>>,
}

impl From<GlmOutputs> for PyGlmResult {
    fn from(o: GlmOutputs) -> Self {
        Self {
            fit: Arc::new(o.fit),
            x_retained: o.x_retained,
            y_retained: o.y_retained,
            kept_rows: o.kept_rows,
            ame: o.ame,
            mem: o.mem,
            pred_mean: o.pred_mean,
            pred_linear: o.pred_linear,
        }
    }
}

impl PyRichFit for PyGlmResult {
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
        out.set_item("deviance", self.fit.deviance)?;
        out.set_item("null_deviance", self.fit.null_deviance)?;
        out.set_item("pearson_chi2", self.fit.pearson_chi2)?;
        out.set_item("scale", self.fit.scale)?;
        out.set_item("rank", self.fit.rank)?;
        out.set_item("vcov_kind", self.fit.vcov_kind.to_string())?;
        Ok(())
    }
}

impl PyGlmResult {
    #[allow(
        clippy::too_many_arguments,
        reason = "shared refit-free covariance helper for GlmResult.vcov, confint, and etable"
    )]
    fn with_vcov_fit(
        &self,
        py: Python<'_>,
        vcov_kind: &str,
        clusters: Option<&Bound<'_, PyAny>>,
        max_lags: Option<usize>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'_, PyAny>>,
        clip_psd: bool,
        n_boot: Option<usize>,
        seed: Option<u64>,
    ) -> PyResult<GlmFit> {
        let cluster_ways = match clusters {
            Some(c) => Some(align_postfit_clusters(
                extract_cluster_ways(c)?,
                self.fit.n_obs,
                self.fit.n_obs_raw,
                self.kept_rows.as_deref(),
            )),
            None => None,
        };
        let tids = match time_ids {
            Some(t) => Some(align_postfit_time_ids(
                extract_usize_vec(t)?,
                self.fit.n_obs,
                self.fit.n_obs_raw,
                self.kept_rows.as_deref(),
            )),
            None => None,
        };
        let n_groups = count_first_way_groups(cluster_ways.as_deref());
        let hac_k = parse_hac_kernel(kernel)?;
        let kind = parse_vcov_kind(
            vcov_kind,
            hac_k,
            max_lags,
            n_groups,
            small_sample_correction,
            n_boot.unwrap_or(500),
            seed.unwrap_or(42),
        )?;
        py.detach(|| -> so_core::SoResult<GlmFit> {
            let mut ways_refs = Vec::new();
            let mut req = build_linear_vcov_request(
                kind,
                cluster_ways.as_deref(),
                &mut ways_refs,
                tids.as_deref(),
                max_lags,
                clip_psd,
            )?;
            req.df_resid = self.fit.df_resid;
            self.fit
                .with_vcov(self.x_retained.as_ref(), &self.y_retained, &req)
        })
        .map_err(so_err_to_py)
    }

    pub(crate) fn to_model_column(
        &self,
        py: Python<'_>,
        vcov_override: Option<&ParsedVcovOverride<'_>>,
    ) -> PyResult<ModelColumn> {
        match vcov_override {
            None => Ok(ModelColumn::from_fit(self.fit.as_ref())),
            Some(ov) => {
                let updated = self.with_vcov_fit(
                    py,
                    &ov.vcov_kind,
                    ov.clusters.as_ref(),
                    ov.max_lags,
                    &ov.kernel,
                    ov.small_sample_correction,
                    ov.time_ids.as_ref(),
                    ov.clip_psd,
                    ov.n_boot,
                    ov.seed,
                )?;
                Ok(ModelColumn::from_fit(&updated))
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shared refit-free covariance helper for GlmResult.vcov and GlmResult.confint"
    )]
    fn compute_vcov_mat(
        &self,
        py: Python<'_>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'_, PyAny>>,
        max_lags: Option<usize>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'_, PyAny>>,
        clip_psd: bool,
        n_boot: Option<usize>,
        seed: Option<u64>,
    ) -> PyResult<Mat<f64>> {
        let Some(kind_str) = vcov_kind else {
            if clusters.is_some()
                || max_lags.is_some()
                || time_ids.is_some()
                || n_boot.is_some()
                || seed.is_some()
                || small_sample_correction.is_some()
            {
                return Err(PyValueError::new_err(
                    "clusters, max_lags, time_ids, small_sample_correction, n_boot, and seed require `vcov_kind` to be specified",
                ));
            }
            return Ok(self.fit.vcov.clone());
        };
        let updated = self.with_vcov_fit(
            py,
            kind_str,
            clusters,
            max_lags,
            kernel,
            small_sample_correction,
            time_ids,
            clip_psd,
            n_boot,
            seed,
        )?;
        Ok(updated.vcov)
    }
}

#[pymethods]
impl PyGlmResult {
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.coefficients)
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
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.fit.conf_int)
    }
    #[getter]
    fn vcov_kind(&self) -> String {
        self.fit.vcov_kind.to_string()
    }
    #[getter]
    fn mu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.mu)
    }
    #[getter]
    fn eta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.eta)
    }
    #[getter]
    fn deviance(&self) -> f64 {
        self.fit.deviance
    }
    #[getter]
    fn null_deviance(&self) -> f64 {
        self.fit.null_deviance
    }
    #[getter]
    fn pearson_chi2(&self) -> f64 {
        self.fit.pearson_chi2
    }
    #[getter]
    fn scale(&self) -> f64 {
        self.fit.scale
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
    fn deviance_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.deviance_residuals)
    }
    #[getter]
    fn pearson_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.pearson_residuals)
    }
    #[getter]
    fn working_residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.fit.working_residuals)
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
    fn rank(&self) -> usize {
        self.fit.rank
    }
    #[getter]
    fn df_resid(&self) -> f64 {
        self.fit.df_resid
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
    fn col_names(&self) -> Vec<String> {
        self.fit.col_names.clone()
    }
    #[getter]
    fn ame<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.ame {
            Some(m) => Ok(marginal_effects_to_dict(py, m)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn mem<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match &self.mem {
            Some(m) => Ok(marginal_effects_to_dict(py, m)?.into_any()),
            None => Ok(py.None().into_bound(py)),
        }
    }
    #[getter]
    fn predicted_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.pred_mean {
            Some(p) => PyArray1::from_slice(py, p).into_any(),
            None => py.None().into_bound(py),
        }
    }
    #[getter]
    fn predicted_linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.pred_linear {
            Some(p) => PyArray1::from_slice(py, p).into_any(),
            None => py.None().into_bound(py),
        }
    }

    /// Return a structured [`SummaryTable`] of GLM estimation results.
    fn summary(&self) -> PySummaryTable {
        self.build_summary()
    }

    /// Return the parameter covariance matrix, optionally recomputing an alternative
    /// HC/Cluster/HAC/Driscoll-Kraay/Bootstrap covariance without refitting IRLS.
    #[pyo3(signature = (vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true, n_boot = None, seed = None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free GLM covariance override surface"
    )]
    fn vcov<'py>(
        &self,
        py: Python<'py>,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        clip_psd: bool,
        n_boot: Option<&Bound<'py, PyAny>>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let n_boot_val = extract_opt_usize_no_bool(n_boot, "n_boot")?;
        let seed_val = extract_opt_u64_no_bool(seed, "seed")?;
        let mat = self.compute_vcov_mat(
            py,
            vcov_kind,
            clusters,
            max_lags_val,
            kernel,
            small_sample_correction,
            time_ids,
            clip_psd,
            n_boot_val,
            seed_val,
        )?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Return a `(p, 2)` array of asymptotic Normal confidence intervals at coverage `level`.
    #[pyo3(signature = (level = 0.95, vcov_kind = None, clusters = None, max_lags = None, kernel = "bartlett", small_sample_correction = None, time_ids = None, clip_psd = true, n_boot = None, seed = None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "matches refit-free GLM confidence interval override surface"
    )]
    fn confint<'py>(
        &self,
        py: Python<'py>,
        level: f64,
        vcov_kind: Option<&str>,
        clusters: Option<&Bound<'py, PyAny>>,
        max_lags: Option<&Bound<'py, PyAny>>,
        kernel: &str,
        small_sample_correction: Option<bool>,
        time_ids: Option<&Bound<'py, PyAny>>,
        clip_psd: bool,
        n_boot: Option<&Bound<'py, PyAny>>,
        seed: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let max_lags_val = extract_opt_usize_no_bool(max_lags, "max_lags")?;
        let n_boot_val = extract_opt_usize_no_bool(n_boot, "n_boot")?;
        let seed_val = extract_opt_u64_no_bool(seed, "seed")?;
        let se_owned: Vec<f64>;
        let se_slice: &[f64] = if vcov_kind.is_some()
            || clusters.is_some()
            || max_lags_val.is_some()
            || time_ids.is_some()
            || n_boot_val.is_some()
            || seed_val.is_some()
            || small_sample_correction.is_some()
        {
            let vmat = self.compute_vcov_mat(
                py,
                vcov_kind,
                clusters,
                max_lags_val,
                kernel,
                small_sample_correction,
                time_ids,
                clip_psd,
                n_boot_val,
                seed_val,
            )?;
            se_owned = (0..vmat.nrows())
                .map(|j| vmat[(j, j)].max(0.0).sqrt())
                .collect();
            &se_owned
        } else {
            &self.fit.std_errors
        };
        let ci = compute_confint_matrix(&self.fit.coefficients, se_slice, None, level)
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, ci.as_ref())
    }

    /// Predict expected responses (`kind='response'`) or linear predictor (`kind='link'`)
    /// on `x_new` (2D array, or DataFrame/Arrow table when fit via `fit_glm_formula`).
    #[pyo3(signature = (x_new, kind = "response", offset = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        kind: &str,
        offset: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let is_mean = match kind.to_ascii_lowercase().as_str() {
            "response" | "mean" | "mu" => true,
            "link" | "linear" | "eta" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid GLM prediction kind `{other}` (expected 'response' or 'link')"
                )));
            }
        };
        let pred_in = extract_formula_pred_input(py, x_new)?;
        let pred_ref = match &pred_in {
            FormulaPredInput::Matrix(m) => Ok(m.as_mat_ref()?),
            FormulaPredInput::Table(t) => Err(t),
        };
        let off_h = match offset {
            Some(o) => Some(Array1F64::extract(o)?),
            None => None,
        };
        let off_slice = match &off_h {
            Some(h) => Some(h.as_slice()?),
            None => None,
        };
        let preds = py
            .detach(|| -> so_core::SoResult<Vec<f64>> {
                match pred_ref {
                    Ok(xm) => {
                        if is_mean {
                            self.fit.predict_mean(xm, off_slice)
                        } else {
                            self.fit.predict_linear(xm, off_slice)
                        }
                    }
                    Err(tbl) => {
                        let enc = self.fit.encoding.as_ref().ok_or_else(|| {
                            so_core::SoError::UnsupportedOperation(
                                "GlmResult.predict on a table/DataFrame requires a model fit via `fit_glm_formula`"
                                    .to_owned(),
                            )
                        })?;
                        let pred_enc = predictor_only_encoding(enc, false, off_slice.is_some());
                        let dm_new =
                            pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
                        let off_use = off_slice.or(dm_new.offset.as_deref());
                        if is_mean {
                            self.fit.predict_mean(dm_new.x.as_ref(), off_use)
                        } else {
                            self.fit.predict_linear(dm_new.x.as_ref(), off_use)
                        }
                    }
                }
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[pyo3(signature = (conf_int = false, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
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
            "GlmResult(family={:?}, link={:?}, n_obs={}, n_params={}, converged={})",
            self.fit.family,
            self.fit.link,
            self.fit.n_obs,
            self.fit.coefficients.len(),
            self.fit.converged,
        )
    }
}

impl PyReadonlyMapping for PyGlmResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        glm_fit_to_dict(
            py,
            &self.fit,
            self.ame.as_ref(),
            self.mem.as_ref(),
            self.pred_mean.as_deref(),
            self.pred_linear.as_deref(),
        )
    }
}

fn binary_choice_to_dict<'py>(
    py: Python<'py>,
    outputs: BinaryChoiceOutputs,
) -> PyResult<Bound<'py, PyDict>> {
    let BinaryChoiceOutputs {
        fit,
        ame,
        mem,
        pred_proba,
    } = outputs;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item(
        "coefficients",
        vec_f64_to_pyarray1(py, fit.glm.coefficients),
    )?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.glm.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.glm.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.glm.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.glm.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.glm.vcov.as_ref())?)?;
    out.set_item("mu", vec_f64_to_pyarray1(py, fit.glm.mu))?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("ll_null", fit.ll_null)?;
    out.set_item("mcfadden_r2", fit.mcfadden_r2)?;
    out.set_item("llr_test", hypothesis_test_to_dict(py, fit.llr_test)?)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.glm.converged)?;
    out.set_item("iterations", fit.glm.iterations)?;
    out.set_item("col_names", fit.glm.col_names)?;
    out.set_item("summary", summary_md)?;
    match ame {
        Some(m) => out.set_item("ame", marginal_effects_to_dict(py, &m)?)?,
        None => out.set_item("ame", py.None())?,
    }
    match mem {
        Some(m) => out.set_item("mem", marginal_effects_to_dict(py, &m)?)?,
        None => out.set_item("mem", py.None())?,
    }
    match pred_proba {
        Some(p) => out.set_item("predicted_proba", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_proba", py.None())?,
    }
    Ok(out)
}

fn zero_inflated_to_dict<'py>(
    py: Python<'py>,
    fit: ZeroInflatedFit,
    pred_mean: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("count_coefs", vec_f64_to_pyarray1(py, fit.count_coefs))?;
    out.set_item("inflate_coefs", vec_f64_to_pyarray1(py, fit.inflate_coefs))?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item(
        "count_std_errors",
        vec_f64_to_pyarray1(py, fit.count_std_errors),
    )?;
    out.set_item(
        "inflate_std_errors",
        vec_f64_to_pyarray1(py, fit.inflate_std_errors),
    )?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("vuong_stat", fit.vuong_stat)?;
    out.set_item("vuong_p_value", fit.vuong_p_value)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match pred_mean {
        Some(p) => out.set_item("predicted_mean", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_mean", py.None())?,
    }
    Ok(out)
}

fn rlm_fit_to_dict<'py>(
    py: Python<'py>,
    fit: RlmFit,
    predicted: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("weights", vec_f64_to_pyarray1(py, fit.weights))?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    match predicted {
        Some(p) => out.set_item("predicted", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(out)
}

/// Build a [`VcovRequest`] borrowing optional cluster/time slices for linear models.
fn build_linear_vcov_request<'a>(
    vcov_kind: VcovKind,
    cluster_ways: Option<&'a [Vec<usize>]>,
    ways_refs: &'a mut Vec<&'a [usize]>,
    time_ids: Option<&'a [usize]>,
    hac_lags: Option<usize>,
    clip_psd: bool,
) -> so_core::SoResult<VcovRequest<'a>> {
    let mut req = VcovRequest::new(vcov_kind, 0.0).with_clip_psd(clip_psd);
    if matches!(vcov_kind, VcovKind::Clustered { .. }) {
        let ways = cluster_ways.ok_or_else(|| {
            so_core::SoError::InvalidInput(
                "vcov_kind='clustered' requires `clusters` array(s)".to_owned(),
            )
        })?;
        if ways.len() == 1 {
            req = req.with_cluster(ClusterSpec::OneWay(&ways[0]));
        } else {
            ways_refs.clear();
            ways_refs.extend(ways.iter().map(Vec::as_slice));
            req = req.with_cluster(ClusterSpec::MultiWay(ways_refs.clone()));
        }
    } else if matches!(vcov_kind, VcovKind::DriscollKraay { .. }) {
        let tids = time_ids.ok_or_else(|| {
            so_core::SoError::InvalidInput(
                "vcov_kind='driscoll_kraay' requires `time_ids` array".to_owned(),
            )
        })?;
        req = req.with_cluster(ClusterSpec::DriscollKraay {
            time_ids: tids,
            lags: hac_lags,
        });
    }
    Ok(req)
}

/// Apply a requested covariance estimator (`HC0`–`HC4`, `HAC`, `Clustered`, `DriscollKraay`,
/// `Bootstrap`) to a fitted [`LinearFit`].
fn apply_linear_vcov(
    fit: LinearFit,
    x: MatRef<'_, f64>,
    vcov_kind: VcovKind,
    cluster_ways: Option<&[Vec<usize>]>,
    time_ids: Option<&[usize]>,
    hac_lags: Option<usize>,
    clip_psd: bool,
) -> so_core::SoResult<LinearFit> {
    if matches!(vcov_kind, VcovKind::Homoskedastic) {
        return Ok(fit);
    }
    let mut ways_refs = Vec::new();
    let mut req = build_linear_vcov_request(
        vcov_kind,
        cluster_ways,
        &mut ways_refs,
        time_ids,
        hac_lags,
        clip_psd,
    )?;
    req.df_resid = fit.df_resid;
    fit.with_vcov(x, &req)
}

/// Fit Ordinary Least Squares (OLS) via column-pivoted QR with optional robust/HAC/cluster SEs,
/// typed weights, missing-value policy, out-of-sample prediction intervals, and linear Wald F-tests.
#[pyfunction]
#[pyo3(signature = (x, y, vcov_kind = "homoskedastic", clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = None, clip_psd = true, n_boot = 500, seed = 42, col_names = None, x_new = None, pred_alpha = 0.05, wald_r = None, wald_q = None, weights = None, weight_type = None, missing = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches unified OLS + sandwich/HAC/cluster/Driscoll-Kraay covariance, typed weights, missing policy, prediction, and Wald surface"
)]
fn fit_ols<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    vcov_kind: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    clip_psd: bool,
    n_boot: usize,
    seed: u64,
    col_names: Option<Vec<String>>,
    x_new: Option<&Bound<'py, PyAny>>,
    pred_alpha: f64,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyLinearResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Raise,
    };
    let wald_spec = match wald_r {
        Some(r_obj) => {
            let r_mat = extract_constraint_matrix(r_obj)?;
            let m = r_mat.nrows();
            let q_vec = match wald_q {
                Some(q_obj) => extract_vec_or_scalar(q_obj)?,
                None => vec![0.0_f64; m],
            };
            Some((r_mat, q_vec))
        }
        None => None,
    };
    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = count_first_way_groups(cluster_ways.as_deref());
    let kernel = parse_hac_kernel(hac_kernel)?;
    let kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        n_boot,
        seed,
    )?;

    let outputs = py
        .detach(|| -> so_core::SoResult<LinearOutputs> {
            let fit = if typed_weights.is_uniform() && policy == MissingPolicy::Raise {
                let base = OlsModel::fit(xref, ys, col_names.as_deref())?;
                apply_linear_vcov(
                    base,
                    xref,
                    kind,
                    cluster_ways.as_deref(),
                    tids.as_deref(),
                    hac_lags,
                    clip_psd,
                )?
            } else {
                let mut ways_refs = Vec::new();
                let req = build_linear_vcov_request(
                    kind,
                    cluster_ways.as_deref(),
                    &mut ways_refs,
                    tids.as_deref(),
                    hac_lags,
                    clip_psd,
                )?;
                OlsModel::fit_with_options(
                    xref,
                    ys,
                    &typed_weights,
                    policy,
                    Some(&req),
                    col_names.as_deref(),
                )?
            };
            let (x_retained, _, kept_rows) = retain_matrix_sample(
                xref,
                ys,
                typed_weights.as_slice(),
                None,
                None,
                fit.n_obs,
                policy,
            )?;
            let predictions = match xnref {
                Some(xn) => Some(fit.predict_with_intervals(xn, pred_alpha)?),
                None => None,
            };
            let wald_test = match &wald_spec {
                Some((rm, qv)) => Some(fit.wald_test(rm.as_ref(), qv)?),
                None => None,
            };
            Ok(LinearOutputs {
                fit,
                x_retained: Some(x_retained),
                kept_rows,
                predictions,
                wald_test,
                is_gls: false,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyLinearResult::from(outputs))
}

/// Fit OLS directly from a Wilkinson-Rogers formula and Polars/PyArrow/Pandas table or dict.
#[pyfunction]
#[pyo3(signature = (formula, data, vcov_kind = "homoskedastic", missing = "omit", clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = None, clip_psd = true, x_new = None, pred_alpha = 0.05, wald_r = None, wald_q = None, weights = None, weight_type = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches formula OLS + covariance, typed weights, prediction, and Wald configuration surface"
)]
fn fit_ols_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    vcov_kind: &str,
    missing: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    clip_psd: bool,
    x_new: Option<&Bound<'py, PyAny>>,
    pred_alpha: f64,
    wald_r: Option<&Bound<'py, PyAny>>,
    wald_q: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
) -> PyResult<PyLinearResult> {
    let policy = parse_missing_policy(missing)?;
    let table = extract_table(py, data)?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let pred_in = match x_new {
        Some(xn) => Some(extract_formula_pred_input(py, xn)?),
        None => None,
    };
    let xn_mat_ref = match &pred_in {
        Some(FormulaPredInput::Matrix(m)) => Some(m.as_mat_ref()?),
        _ => None,
    };
    let xn_table_ref = match &pred_in {
        Some(FormulaPredInput::Table(t)) => Some(t),
        _ => None,
    };
    let wald_spec = match wald_r {
        Some(r_obj) => {
            let r_mat = extract_constraint_matrix(r_obj)?;
            let m = r_mat.nrows();
            let q_vec = match wald_q {
                Some(q_obj) => extract_vec_or_scalar(q_obj)?,
                None => vec![0.0_f64; m],
            };
            Some((r_mat, q_vec))
        }
        None => None,
    };
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(c, &table, extract_cluster_ways)?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, extract_usize_vec)?),
        None => None,
    };
    let kernel = parse_hac_kernel(hac_kernel)?;
    let prelim_kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        0,
        small_sample_correction,
        500,
        42,
    )?;

    let outputs = py
        .detach(|| -> so_core::SoResult<LinearOutputs> {
            policy.validate_for_estimation("OlsModel::fit_formula")?;
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = typed_weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "OlsModel::fit_formula weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }

            let parsed = Formula::parse(formula)?;
            validate_lossless_i64_excluding(
                &parsed,
                "OlsModel::fit_formula",
                &view,
                &aux_table_cols,
            )?;
            let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
            if let Some(w_raw) = typed_weights.as_slice() {
                aux_numeric.push(("weights", w_raw));
            }
            let dm = parsed.materialize_with_aux(&view, policy, &aux_numeric, &aux_table_cols)?;
            let Some(ref y_col) = dm.y else {
                return Err(so_core::SoError::FormulaError(
                    "OlsModel::fit_formula requires a response LHS".to_owned(),
                ));
            };
            let y_vec = col_to_vec(y_col.as_ref());
            let has_interior = dm.has_interior_omission();
            let weights_kept = typed_weights.select_rows(&dm.kept_rows)?;
            let kept_clusters = match &deferred_clusters {
                Some(dc) => Some(dc.resolve_on_rows(&view, &dm.kept_rows, orig_nrows)?),
                None => None,
            };
            let kept_tids = match &deferred_tids {
                Some(dt) => Some(dt.resolve_on_rows(&view, &dm.kept_rows, orig_nrows)?),
                None => None,
            };
            let kind_eff = match prelim_kind {
                VcovKind::Clustered {
                    small_sample_correction: ssc,
                    ..
                } => VcovKind::Clustered {
                    groups: count_first_way_groups(kept_clusters.as_deref()),
                    small_sample_correction: ssc,
                },
                other => other,
            };
            let mut ways_refs = Vec::new();
            let req = build_linear_vcov_request(
                kind_eff,
                kept_clusters.as_deref(),
                &mut ways_refs,
                kept_tids.as_deref(),
                hac_lags,
                clip_psd,
            )?
            .with_has_interior_omission(has_interior);
            let mut fit = OlsModel::fit_with_options(
                dm.x.as_ref(),
                &y_vec,
                &weights_kept,
                MissingPolicy::Raise,
                Some(&req),
                Some(&dm.col_names),
            )?;
            fit.n_obs_raw = orig_nrows;
            fit.has_interior_omission = has_interior;
            let enc = dm.encoding;
            let predictions = if let Some(xn) = xn_mat_ref {
                Some(fit.predict_with_intervals(xn, pred_alpha)?)
            } else if let Some(tbl) = xn_table_ref {
                let pred_enc = predictor_only_encoding(&enc, false, false);
                let dm_new =
                    pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
                Some(fit.predict_with_intervals(dm_new.x.as_ref(), pred_alpha)?)
            } else {
                None
            };
            fit.encoding = Some(enc);
            let wald_test = match &wald_spec {
                Some((rm, qv)) => Some(fit.wald_test(rm.as_ref(), qv)?),
                None => None,
            };
            let kept_rows = (dm.kept_rows.len() < orig_nrows).then_some(dm.kept_rows);
            Ok(LinearOutputs {
                fit,
                x_retained: Some(dm.x),
                kept_rows,
                predictions,
                wald_test,
                is_gls: false,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyLinearResult::from(outputs))
}

/// Fit Weighted Least Squares (WLS) with typed weights (`analytic` default, `frequency`, `sampling`,
/// or `uniform`), optional missing-value policy, and optional robust/HAC/cluster SEs.
#[pyfunction]
#[pyo3(signature = (x, y, weights, col_names = None, vcov_kind = "homoskedastic", clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = None, clip_psd = true, n_boot = 500, seed = 42, x_new = None, pred_alpha = 0.05, weight_type = None, missing = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches WLS + typed weights + missing policy + robust/HAC/cluster covariance and prediction surface"
)]
fn fit_wls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    col_names: Option<Vec<String>>,
    vcov_kind: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    clip_psd: bool,
    n_boot: usize,
    seed: u64,
    x_new: Option<&Bound<'py, PyAny>>,
    pred_alpha: f64,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyLinearResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = Array1F64::extract(weights)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = wh.as_slice()?;
    let typed_weights = parse_typed_weights(Some(ws.to_vec()), weight_type)?;
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Raise,
    };
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = count_first_way_groups(cluster_ways.as_deref());
    let kernel = parse_hac_kernel(hac_kernel)?;
    let kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        n_boot,
        seed,
    )?;

    let outputs = py
        .detach(|| -> so_core::SoResult<LinearOutputs> {
            let mut ways_refs = Vec::new();
            let req = build_linear_vcov_request(
                kind,
                cluster_ways.as_deref(),
                &mut ways_refs,
                tids.as_deref(),
                hac_lags,
                clip_psd,
            )?;
            let fit = WlsModel::fit_weighted(
                xref,
                ys,
                &typed_weights,
                policy,
                Some(&req),
                col_names.as_deref(),
            )?;
            let (x_retained, _, kept_rows) = retain_matrix_sample(
                xref,
                ys,
                typed_weights.as_slice(),
                None,
                None,
                fit.n_obs,
                policy,
            )?;
            let predictions = match xnref {
                Some(xn) => Some(fit.predict_with_intervals(xn, pred_alpha)?),
                None => None,
            };
            Ok(LinearOutputs {
                fit,
                x_retained: Some(x_retained),
                kept_rows,
                predictions,
                wald_test: None,
                is_gls: false,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyLinearResult::from(outputs))
}

/// Fit Generalized Least Squares (GLS) with known SPD covariance `sigma` and optional robust SEs.
#[pyfunction]
#[pyo3(signature = (x, y, sigma, col_names = None, vcov_kind = "homoskedastic", clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = None, clip_psd = true, n_boot = 500, seed = 42, x_new = None, pred_alpha = 0.05))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GLS + robust/HAC/cluster covariance and prediction surface"
)]
fn fit_gls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    sigma: &Bound<'py, PyAny>,
    col_names: Option<Vec<String>>,
    vcov_kind: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    clip_psd: bool,
    n_boot: usize,
    seed: u64,
    x_new: Option<&Bound<'py, PyAny>>,
    pred_alpha: f64,
) -> PyResult<PyLinearResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let sh = Array2F64::extract(sigma)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let sref = sh.as_mat_ref()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = count_first_way_groups(cluster_ways.as_deref());
    let kernel = parse_hac_kernel(hac_kernel)?;
    let kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        n_boot,
        seed,
    )?;

    let outputs = py
        .detach(|| -> so_core::SoResult<LinearOutputs> {
            let base = GlsModel::fit(xref, ys, sref, col_names.as_deref())?;
            let fit = apply_linear_vcov(
                base,
                xref,
                kind,
                cluster_ways.as_deref(),
                tids.as_deref(),
                hac_lags,
                clip_psd,
            )?;
            let predictions = match xnref {
                Some(xn) => Some(fit.predict_with_intervals(xn, pred_alpha)?),
                None => None,
            };
            Ok(LinearOutputs {
                fit,
                x_retained: None,
                kept_rows: None,
                predictions,
                wald_test: None,
                is_gls: true,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyLinearResult::from(outputs))
}

// ============================================================================
// Frozen Rich Handles for Legacy Regression & Diagnostics Endpoints (Track 5C)
// ============================================================================

define_frozen_mapping_handle!(
    PyGlsarResult,
    name = "GlsarResult",
    module = "statoxide.reg",
    doc = "Frozen Feasible GLS with AR(p) errors result handle returned by `fit_glsar`."
);

define_frozen_mapping_handle!(
    PyCr2VcovResult,
    name = "Cr2VcovResult",
    module = "statoxide.reg",
    doc = "Frozen Bell-McCaffrey CR2 cluster-robust covariance handle returned by `compute_cr2_vcov`."
);

define_frozen_mapping_handle!(
    PyWildBootstrapResult,
    name = "WildBootstrapResult",
    module = "statoxide.reg",
    doc = "Frozen Cameron-Gelbach-Miller wild cluster bootstrap handle returned by `wild_cluster_bootstrap`."
);

define_frozen_mapping_handle!(
    PyDiagnosticTestResult,
    name = "DiagnosticTestResult",
    module = "statoxide.reg",
    doc = "Frozen LM/F regression specification test handle returned by `breusch_pagan_test`, `white_test`, and `breusch_godfrey_test`."
);

define_frozen_mapping_handle!(
    PyGeeResult,
    name = "GeeResult",
    module = "statoxide.reg",
    doc = "Frozen Generalized Estimating Equations result handle returned by `fit_gee`."
);

define_frozen_mapping_handle!(
    PyBinaryChoiceResult,
    name = "BinaryChoiceResult",
    module = "statoxide.reg",
    doc = "Frozen binary choice MLE result handle returned by `fit_logit` and `fit_probit`."
);

define_frozen_mapping_handle!(
    PyDiscreteChoiceResult,
    name = "DiscreteChoiceResult",
    module = "statoxide.reg",
    doc = "Frozen multi-category discrete choice result handle returned by `fit_mnlogit` and `fit_ordered`."
);

define_frozen_mapping_handle!(
    PyCountModelResult,
    name = "CountModelResult",
    module = "statoxide.reg",
    doc = "Frozen count regression result handle returned by `fit_negbin`, `fit_zip`, `fit_zinb`, and `fit_hurdle`."
);

define_frozen_mapping_handle!(
    PySelectionModelResult,
    name = "SelectionModelResult",
    module = "statoxide.reg",
    doc = "Frozen censored / sample-selection regression handle returned by `fit_tobit` and `fit_heckman`."
);

define_frozen_mapping_handle!(
    PyRlmResult,
    name = "RlmResult",
    module = "statoxide.reg",
    doc = "Frozen robust regression result handle returned by `fit_rlm`, `fit_mm`, and `theil_sen_1d`."
);

define_frozen_mapping_handle!(
    PyQuantRegResult,
    name = "QuantRegResult",
    module = "statoxide.reg",
    doc = "Frozen linear quantile regression result handle returned by `fit_quantreg` and `fit_quantreg_multi`."
);

define_frozen_mapping_handle!(
    PyRidgeResult,
    name = "RidgeResult",
    module = "statoxide.reg",
    doc = "Frozen Ridge regression / CV / Gram-solver result handle returned by `fit_ridge`, `fit_ridge_cv`, `solve_ridge_gram`, and `solve_ridge_gram_path`."
);

define_frozen_mapping_handle!(
    PyElasticNetResult,
    name = "ElasticNetResult",
    module = "statoxide.reg",
    doc = "Frozen ElasticNet / Lasso / penalized logit result handle returned by `fit_elastic_net`, `fit_elastic_net_cv`, `fit_elastic_net_path`, and `fit_penalized_logit`."
);

define_frozen_mapping_handle!(
    PyDebiasedLassoResult,
    name = "DebiasedLassoResult",
    module = "statoxide.reg",
    doc = "Frozen Debiased (Desparsified) Lasso inference handle returned by `fit_debiased_lasso`."
);

define_frozen_mapping_handle!(
    PyNonparametricRegResult,
    name = "NonparametricRegResult",
    module = "statoxide.reg",
    doc = "Frozen 1D nonparametric smoother / kernel regression handle returned by `lowess`, `fit_smoothing_spline`, and `fit_kernel_reg`."
);

define_frozen_mapping_handle!(
    PyGamFormulaResult,
    name = "GamFormulaResult",
    module = "statoxide.reg",
    doc = "Frozen parsed GAM formula specification handle returned by `parse_gam_formula`."
);

define_frozen_mapping_handle!(
    PyRestrictedLsResult,
    name = "RestrictedLsResult",
    module = "statoxide.reg",
    doc = "Frozen equality-constrained Restricted Least Squares handle returned by `fit_restricted_ls`."
);

define_frozen_mapping_handle!(
    PyDynamicOlsResult,
    name = "DynamicOlsResult",
    module = "statoxide.reg",
    doc = "Frozen rolling / recursive OLS result handle returned by `fit_rolling_ols` and `fit_recursive_ls`."
);

define_frozen_mapping_handle!(
    PyDeltaMethodResult,
    name = "DeltaMethodResult",
    module = "statoxide.reg",
    doc = "Frozen multivariate Delta-method inference handle returned by `delta_method`."
);

define_frozen_mapping_handle!(
    PyInfluenceDiagnosticsResult,
    name = "InfluenceDiagnosticsResult",
    module = "statoxide.reg",
    doc = "Frozen Belsley-Kuh-Welsch OLS influence diagnostics handle returned by `ols_influence_diagnostics`."
);

define_frozen_mapping_handle!(
    PyAnovaLmResult,
    name = "AnovaLmResult",
    module = "statoxide.reg",
    doc =
        "Frozen sequential nested linear-model ANOVA F-test handle returned by `anova_lm_nested`."
);

define_frozen_mapping_handle!(
    PyBetaRegResult,
    name = "BetaRegResult",
    module = "statoxide.reg",
    doc = "Frozen Ferrari-Cribari-Neto Beta regression handle returned by `fit_beta_reg`."
);

/// Fit Feasible GLS with AR(p) errors (GLSAR).
#[pyfunction]
#[pyo3(signature = (x, y, rho_order = 1, max_iter = 50, tol = 1e-8))]
fn fit_glsar(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    rho_order: usize,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyGlsarResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| GlsarModel::fit(xref, ys, rho_order, max_iter, tol))
        .map_err(so_err_to_py)?;
    let out = linear_fit_to_dict(py, &res.fit)?;
    out.set_item("rho", vec_f64_to_pyarray1(py, res.rho))?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    Ok(PyGlsarResult::from_dict(out))
}

/// Compute Bell-McCaffrey CR2 cluster-robust covariance with exact Satterthwaite degrees of freedom.
#[pyfunction]
#[pyo3(signature = (x, resid, clusters, weights = None))]
fn compute_cr2_vcov(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    resid: &Bound<'_, PyAny>,
    clusters: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCr2VcovResult> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let cl = extract_usize_vec(clusters)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let ws = match &wh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let res = py
        .detach(|| so_reg::compute_cr2_vcov(xref, rs, &cl, ws))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("vcov", mat_to_pyarray2(py, res.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, res.std_errors))?;
    out.set_item(
        "satterthwaite_df",
        vec_f64_to_pyarray1(py, res.satterthwaite_df),
    )?;
    out.set_item("n_clusters", res.n_clusters)?;
    Ok(PyCr2VcovResult::from_dict(out))
}

/// Fast Cameron-Gelbach-Miller wild cluster bootstrap test for a single regression coefficient.
#[pyfunction]
#[pyo3(signature = (x, y, clusters, coef_idx, null_val = 0.0, n_boot = 999, seed = 42, weight = "rademacher", small_sample_correction = true))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches wild cluster bootstrap inference surface"
)]
fn wild_cluster_bootstrap(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    clusters: &Bound<'_, PyAny>,
    coef_idx: usize,
    null_val: f64,
    n_boot: usize,
    seed: u64,
    weight: &str,
    small_sample_correction: bool,
) -> PyResult<PyWildBootstrapResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cl = extract_usize_vec(clusters)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let p = xref.ncols();
    if coef_idx >= p {
        return Err(PyValueError::new_err(format!(
            "coef_idx ({coef_idx}) out of bounds for design matrix with {p} columns"
        )));
    }
    let mut contrast = vec![0.0_f64; p];
    contrast[coef_idx] = 1.0;
    let cfg = WildBootstrapConfig {
        n_boot,
        weight: parse_wild_weight(weight)?,
        seed,
        small_sample_correction,
    };
    let res = py
        .detach(|| so_reg::wild_cluster_bootstrap(xref, ys, &cl, &contrast, null_val, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("null_value", res.null_value)?;
    out.set_item("t_observed", res.t_observed)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("boot_t_stats", vec_f64_to_pyarray1(py, res.boot_t_stats))?;
    out.set_item("n_boot", res.n_boot)?;
    out.set_item("n_clusters", res.n_clusters)?;
    Ok(PyWildBootstrapResult::from_dict(out))
}

// ============================================================================
// 2. Regression diagnostics
// ============================================================================

/// Breusch-Pagan / Koenker LM and F heteroskedasticity test.
#[pyfunction]
fn breusch_pagan_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    resid: &Bound<'_, PyAny>,
) -> PyResult<PyDiagnosticTestResult> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let res = py
        .detach(|| so_reg::breusch_pagan_test(xref, rs))
        .map_err(so_err_to_py)?;
    Ok(PyDiagnosticTestResult::from_dict(lm_f_test_to_dict(
        py, res,
    )?))
}

/// White's general heteroskedasticity test (squares and cross-products).
#[pyfunction]
fn white_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    resid: &Bound<'_, PyAny>,
) -> PyResult<PyDiagnosticTestResult> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let res = py
        .detach(|| so_reg::white_test(xref, rs))
        .map_err(so_err_to_py)?;
    Ok(PyDiagnosticTestResult::from_dict(lm_f_test_to_dict(
        py, res,
    )?))
}

/// Durbin-Watson first-order autocorrelation statistic.
#[pyfunction]
fn durbin_watson(py: Python<'_>, resid: &Bound<'_, PyAny>) -> PyResult<f64> {
    let rh = Array1F64::extract(resid)?;
    let rs = rh.as_slice()?;
    py.detach(|| so_reg::durbin_watson(rs))
        .map_err(so_err_to_py)
}

/// Breusch-Godfrey Lagrange Multiplier test for serial correlation up to `nlags`.
#[pyfunction]
#[pyo3(signature = (x, resid, nlags = 1))]
fn breusch_godfrey_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    resid: &Bound<'_, PyAny>,
    nlags: usize,
) -> PyResult<PyDiagnosticTestResult> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let res = py
        .detach(|| so_reg::breusch_godfrey_test(xref, rs, nlags))
        .map_err(so_err_to_py)?;
    Ok(PyDiagnosticTestResult::from_dict(lm_f_test_to_dict(
        py, res,
    )?))
}

/// Ramsey RESET functional-form specification test up to fitted-value power `max_power`.
#[pyfunction]
#[pyo3(signature = (x, y, max_power = 3))]
fn ramsey_reset_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    max_power: usize,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::ramsey_reset_test(xref, ys, max_power))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

// ============================================================================
// 3. GLM & GEE
// ============================================================================

/// Fit a Generalized Linear Model via QR step-halving IRLS with optional clustered/HAC SEs,
/// AME/MEM marginal effects, and out-of-sample predictions.
#[pyfunction]
#[pyo3(signature = (x, y, family = "gaussian", link = None, vcov_kind = "homoskedastic", scale_method = "auto", offset = None, prior_weights = None, nb_alpha = 1.0, tweedie_power = 1.5, col_names = None, compute_ame = true, clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = None, compute_mem = false, x_new = None, offset_new = None, link_power = None, weights = None, weight_type = None, missing = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GLM family/link/vcov/clusters/scale/offset/weights/missing/marginal-effects/prediction surface"
)]
fn fit_glm<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    vcov_kind: &str,
    scale_method: &str,
    offset: Option<&Bound<'py, PyAny>>,
    prior_weights: Option<&Bound<'py, PyAny>>,
    nb_alpha: f64,
    tweedie_power: f64,
    col_names: Option<Vec<String>>,
    compute_ame: bool,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    compute_mem: bool,
    x_new: Option<&Bound<'py, PyAny>>,
    offset_new: Option<&Bound<'py, PyAny>>,
    link_power: Option<f64>,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    missing: Option<&str>,
) -> PyResult<PyGlmResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let onh = match offset_new {
        Some(on) => Some(Array1F64::extract(on)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let ons = match &onh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };

    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = count_first_way_groups(cluster_ways.as_deref());
    let kernel = parse_hac_kernel(hac_kernel)?;

    let fam = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let mut cfg = GlmConfig::new(fam);
    if let Some(l) = resolve_glm_link(link, link_power)? {
        cfg = cfg.with_link(l);
    }
    cfg.vcov_kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        500,
        42,
    )?;
    if let Some(ways) = cluster_ways {
        cfg = cfg.with_clusters(ways);
    }
    if let Some(t) = tids {
        cfg = cfg.with_time_ids(t);
    }
    cfg.scale_method = parse_scale_method(scale_method)?;
    if let Some(off) = offset {
        let oh = Array1F64::extract(off)?;
        cfg = cfg.with_offset(oh.as_slice()?.to_vec());
    }
    if let Some(pw) = prior_weights {
        let ph = Array1F64::extract(pw)?;
        cfg = cfg.with_prior_weights(ph.as_slice()?.to_vec());
    }
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    cfg = cfg.with_weights(parse_typed_weights(weights_vec, weight_type)?);
    let policy = match missing {
        Some(m) => parse_missing_policy(m)?,
        None => MissingPolicy::Raise,
    };
    cfg = cfg.with_missing(policy);

    let outputs = py
        .detach(|| -> so_core::SoResult<GlmOutputs> {
            let f = GlmModel::fit(xref, ys, &cfg, col_names.as_deref())?;
            let (x_retained, y_retained, kept_rows) = retain_matrix_sample(
                xref,
                ys,
                cfg.weights.as_slice(),
                cfg.offset.as_deref(),
                cfg.prior_weights.as_deref(),
                f.n_obs,
                policy,
            )?;
            let ame = if compute_ame {
                Some(f.average_marginal_effects(x_retained.as_ref())?)
            } else {
                None
            };
            let mem = if compute_mem {
                Some(f.marginal_effects_at_means(x_retained.as_ref())?)
            } else {
                None
            };
            let (pred_mean, pred_linear) = match xnref {
                Some(xn) => (
                    Some(f.predict_mean(xn, ons)?),
                    Some(f.predict_linear(xn, ons)?),
                ),
                None => (None, None),
            };
            Ok(GlmOutputs {
                fit: f,
                x_retained,
                y_retained,
                kept_rows,
                ame,
                mem,
                pred_mean,
                pred_linear,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyGlmResult::from(outputs))
}

/// Fit a GLM directly from a Wilkinson-Rogers formula and Polars/PyArrow/Pandas table or dict.
#[pyfunction]
#[pyo3(signature = (formula, data, family = "gaussian", link = None, vcov_kind = "homoskedastic", scale_method = "auto", missing = "omit", nb_alpha = 1.0, tweedie_power = 1.5, compute_ame = true, clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = None, compute_mem = false, x_new = None, offset_new = None, link_power = None, weights = None, weight_type = None, prior_weights = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches formula GLM + typed weights + clusters/HAC/marginal-effects/prediction configuration surface"
)]
fn fit_glm_formula<'py>(
    py: Python<'py>,
    formula: &str,
    data: &Bound<'py, PyAny>,
    family: &str,
    link: Option<&str>,
    vcov_kind: &str,
    scale_method: &str,
    missing: &str,
    nb_alpha: f64,
    tweedie_power: f64,
    compute_ame: bool,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    compute_mem: bool,
    x_new: Option<&Bound<'py, PyAny>>,
    offset_new: Option<&Bound<'py, PyAny>>,
    link_power: Option<f64>,
    weights: Option<&Bound<'py, PyAny>>,
    weight_type: Option<&str>,
    prior_weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyGlmResult> {
    let policy = parse_missing_policy(missing)?;
    let table = extract_table(py, data)?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let pw_vec = match prior_weights {
        Some(pw) => Some(Array1F64::extract(pw)?.as_slice()?.to_vec()),
        None => None,
    };
    let pred_in = match x_new {
        Some(xn) => Some(extract_formula_pred_input(py, xn)?),
        None => None,
    };
    let xn_mat_ref = match &pred_in {
        Some(FormulaPredInput::Matrix(m)) => Some(m.as_mat_ref()?),
        _ => None,
    };
    let xn_table_ref = match &pred_in {
        Some(FormulaPredInput::Table(t)) => Some(t),
        _ => None,
    };
    let onh = match offset_new {
        Some(on) => Some(Array1F64::extract(on)?),
        None => None,
    };
    let ons = match &onh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let deferred_clusters = match clusters {
        Some(c) => Some(parse_deferred_clusters(c, &table, extract_cluster_ways)?),
        None => None,
    };
    let deferred_tids = match time_ids {
        Some(t) => Some(parse_deferred_time_ids(t, &table, extract_usize_vec)?),
        None => None,
    };
    let kernel = parse_hac_kernel(hac_kernel)?;
    let fam = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let mut cfg = GlmConfig::new(fam);
    if let Some(l) = resolve_glm_link(link, link_power)? {
        cfg = cfg.with_link(l);
    }
    cfg.vcov_kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        0,
        small_sample_correction,
        500,
        42,
    )?;
    cfg.scale_method = parse_scale_method(scale_method)?;
    cfg = cfg.with_weights(typed_weights);
    if let Some(pw) = pw_vec {
        cfg = cfg.with_prior_weights(pw);
    }

    let outputs = py
        .detach(|| -> so_core::SoResult<GlmOutputs> {
            policy.validate_for_estimation("GlmModel::fit_formula")?;
            let view = table.as_view();
            let orig_nrows = view.nrows();
            if let Some(w_raw) = cfg.weights.as_slice()
                && w_raw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "GlmModel::fit_formula weights".to_owned(),
                    expected: orig_nrows,
                    actual: w_raw.len(),
                });
            }
            if let Some(ref pw) = cfg.prior_weights
                && pw.len() != orig_nrows
            {
                return Err(so_core::SoError::DimensionMismatch {
                    context: "GlmModel::fit_formula prior_weights".to_owned(),
                    expected: orig_nrows,
                    actual: pw.len(),
                });
            }
            let mut aux_table_cols: Vec<&str> = Vec::new();
            if let Some(ref dc) = deferred_clusters {
                aux_table_cols.extend(dc.table_col_names().iter().map(String::as_str));
            }
            if let Some(ref dt) = deferred_tids
                && let Some(name) = dt.table_col_name()
            {
                aux_table_cols.push(name);
            }

            let parsed = Formula::parse(formula)?;
            validate_lossless_i64_excluding(
                &parsed,
                "GlmModel::fit_formula",
                &view,
                &aux_table_cols,
            )?;
            let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
            if let Some(w_raw) = cfg.weights.as_slice() {
                aux_numeric.push(("weights", w_raw));
            }
            if let Some(ref pw) = cfg.prior_weights {
                aux_numeric.push(("prior_weights", pw.as_slice()));
            }
            let dm =
                parsed.materialize_with_aux(&view, policy, &aux_numeric, &aux_table_cols)?;
            let Some(ref y_col) = dm.y else {
                return Err(so_core::SoError::FormulaError(
                    "GlmModel::fit_formula requires a response LHS".to_owned(),
                ));
            };
            let y_vec = col_to_vec(y_col.as_ref());
            let has_interior = dm.has_interior_omission();
            if has_interior && matches!(cfg.vcov_kind, VcovKind::HAC { .. }) {
                return Err(so_core::SoError::InvalidInput(
                    "VcovKind::HAC is undefined when interior observations were omitted by MissingPolicy::Omit"
                        .to_owned(),
                ));
            }

            let mut cfg_use = cfg.clone();
            cfg_use.weights = cfg.weights.select_rows(&dm.kept_rows)?;
            cfg_use.missing = MissingPolicy::Raise;
            if let Some(ref pw) = cfg.prior_weights {
                cfg_use.prior_weights = Some(dm.kept_rows.iter().map(|&r| pw[r]).collect());
            }
            if let Some(ref off) = dm.offset {
                cfg_use.offset = Some(off.clone());
            }
            if let Some(ref dc) = deferred_clusters {
                let ways = dc.resolve_on_rows(&view, &dm.kept_rows, orig_nrows)?;
                if let VcovKind::Clustered {
                    small_sample_correction: ssc,
                    ..
                } = cfg_use.vcov_kind
                {
                    cfg_use.vcov_kind = VcovKind::Clustered {
                        groups: count_first_way_groups(Some(&ways)),
                        small_sample_correction: ssc,
                    };
                }
                cfg_use = cfg_use.with_clusters(ways);
            }
            if let Some(ref dt) = deferred_tids {
                let tids = dt.resolve_on_rows(&view, &dm.kept_rows, orig_nrows)?;
                cfg_use = cfg_use.with_time_ids(tids);
            }

            let mut f = GlmModel::fit(dm.x.as_ref(), &y_vec, &cfg_use, Some(&dm.col_names))?;
            f.n_obs_raw = orig_nrows;
            f.has_interior_omission = has_interior;
            f.encoding = Some(dm.encoding.clone());

            let ame = if compute_ame {
                Some(f.average_marginal_effects(dm.x.as_ref())?)
            } else {
                None
            };
            let mem = if compute_mem {
                Some(f.marginal_effects_at_means(dm.x.as_ref())?)
            } else {
                None
            };
            let (pred_mean, pred_linear) = if let Some(xn) = xn_mat_ref {
                (
                    Some(f.predict_mean(xn, ons)?),
                    Some(f.predict_linear(xn, ons)?),
                )
            } else if let Some(tbl) = xn_table_ref {
                let pred_enc = predictor_only_encoding(&dm.encoding, false, ons.is_some());
                let dm_new =
                    pred_enc.transform_with_policy(&tbl.as_view(), MissingPolicy::Raise)?;
                let off_use = ons.or(dm_new.offset.as_deref());
                (
                    Some(f.predict_mean(dm_new.x.as_ref(), off_use)?),
                    Some(f.predict_linear(dm_new.x.as_ref(), off_use)?),
                )
            } else {
                (None, None)
            };
            let kept_rows = (dm.kept_rows.len() < orig_nrows).then_some(dm.kept_rows);
            Ok(GlmOutputs {
                fit: f,
                x_retained: dm.x,
                y_retained: y_vec,
                kept_rows,
                ame,
                mem,
                pred_mean,
                pred_linear,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyGlmResult::from(outputs))
}

/// Fit Generalized Estimating Equations (GEE) with Liang-Zeger robust cluster SEs and QIC.
#[pyfunction]
#[pyo3(signature = (x, y, groups, family = "gaussian", link = None, corr_kind = "exchangeable", max_iter = 100, tol = 1e-8, col_names = None, x_new = None, link_power = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GEE family/link/working-correlation/prediction configuration surface"
)]
fn fit_gee(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    groups: &Bound<'_, PyAny>,
    family: &str,
    link: Option<&str>,
    corr_kind: &str,
    max_iter: usize,
    tol: f64,
    col_names: Option<Vec<String>>,
    x_new: Option<&Bound<'_, PyAny>>,
    link_power: Option<f64>,
) -> PyResult<PyGeeResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let gr = extract_usize_vec(groups)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let fam = parse_glm_family(family, 1.0, 1.5)?;
    let corr = parse_working_corr(corr_kind)?;
    let mut cfg = GeeConfig::new(fam, corr);
    if let Some(l) = resolve_glm_link(link, link_power)? {
        cfg = cfg.with_link(l);
    }
    cfg.max_iter = max_iter;
    cfg.tol = tol;

    let (fit, pred_mean) = py
        .detach(
            || -> so_core::SoResult<(so_reg::GeeFit, Option<Vec<f64>>)> {
                let f = GeeModel::fit(xref, ys, &gr, &cfg, col_names.as_deref())?;
                let pm = match xnref {
                    Some(xn) => Some(f.predict_mean(xn)?),
                    None => None,
                };
                Ok((f, pm))
            },
        )
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item(
        "naive_std_errors",
        vec_f64_to_pyarray1(py, fit.naive_std_errors),
    )?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("vcov_naive", mat_to_pyarray2(py, fit.vcov_naive.as_ref())?)?;
    out.set_item("mu", vec_f64_to_pyarray1(py, fit.mu))?;
    out.set_item("scale", fit.scale)?;
    out.set_item("corr_param", fit.corr_param)?;
    out.set_item(
        "working_corr",
        mat_to_pyarray2(py, fit.working_corr.as_ref())?,
    )?;
    out.set_item("qic", fit.qic)?;
    out.set_item("qic_u", fit.qic_u)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_clusters", fit.n_clusters)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    match pred_mean {
        Some(p) => out.set_item("predicted_mean", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_mean", py.None())?,
    }
    Ok(PyGeeResult::from_dict(out))
}

// ============================================================================
// 4. Discrete choice, count & selection models
// ============================================================================

/// Fit binary Logit MLE with McFadden pseudo-R^2, LLR test, marginal effects, and prediction.
#[pyfunction]
#[pyo3(signature = (x, y, ridge = 0.0, col_names = None, compute_ame = true, compute_mem = false, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches binary logit MLE + AME/MEM marginal-effects and prediction surface"
)]
fn fit_logit(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    ridge: f64,
    col_names: Option<Vec<String>>,
    compute_ame: bool,
    compute_mem: bool,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyBinaryChoiceResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let outputs = py
        .detach(|| -> so_core::SoResult<BinaryChoiceOutputs> {
            let f = LogitModel::fit(xref, ys, &cfg, col_names.as_deref())?;
            let ame = if compute_ame {
                Some(f.average_marginal_effects(xref)?)
            } else {
                None
            };
            let mem = if compute_mem {
                Some(f.marginal_effects_at_means(xref)?)
            } else {
                None
            };
            let pred_proba = match xnref {
                Some(xn) => Some(f.predict_proba(xn)?),
                None => None,
            };
            Ok(BinaryChoiceOutputs {
                fit: f,
                ame,
                mem,
                pred_proba,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyBinaryChoiceResult::from_dict(binary_choice_to_dict(
        py, outputs,
    )?))
}

/// Fit binary Probit MLE with McFadden pseudo-R^2, LLR test, marginal effects, and prediction.
#[pyfunction]
#[pyo3(signature = (x, y, ridge = 0.0, col_names = None, compute_ame = true, compute_mem = false, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches binary probit MLE + AME/MEM marginal-effects and prediction surface"
)]
fn fit_probit(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    ridge: f64,
    col_names: Option<Vec<String>>,
    compute_ame: bool,
    compute_mem: bool,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyBinaryChoiceResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let outputs = py
        .detach(|| -> so_core::SoResult<BinaryChoiceOutputs> {
            let f = ProbitModel::fit(xref, ys, &cfg, col_names.as_deref())?;
            let ame = if compute_ame {
                Some(f.average_marginal_effects(xref)?)
            } else {
                None
            };
            let mem = if compute_mem {
                Some(f.marginal_effects_at_means(xref)?)
            } else {
                None
            };
            let pred_proba = match xnref {
                Some(xn) => Some(f.predict_proba(xn)?),
                None => None,
            };
            Ok(BinaryChoiceOutputs {
                fit: f,
                ame,
                mem,
                pred_proba,
            })
        })
        .map_err(so_err_to_py)?;
    Ok(PyBinaryChoiceResult::from_dict(binary_choice_to_dict(
        py, outputs,
    )?))
}

/// Fit Multinomial Logit MLE (`y_classes` in `0..n_classes`, class 0 as baseline).
#[pyfunction]
#[pyo3(signature = (x, y_classes, n_classes = None, ridge = 0.0, x_new = None))]
fn fit_mnlogit(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y_classes: &Bound<'_, PyAny>,
    n_classes: Option<usize>,
    ridge: f64,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDiscreteChoiceResult> {
    let xh = Array2F64::extract(x)?;
    let yc = extract_usize_vec(y_classes)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let k = match n_classes {
        Some(v) => v,
        None => yc.iter().copied().max().map_or(0, |m| m + 1),
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, pred_proba) = py
        .detach(
            || -> so_core::SoResult<(so_reg::MultinomialLogitFit, Option<Mat<f64>>)> {
                let f = MultinomialLogit::fit(xref, &yc, k, &cfg)?;
                let pp = match xnref {
                    Some(xn) => Some(f.predict_proba(xn)?),
                    None => None,
                };
                Ok((f, pp))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item(
        "coefficients",
        mat_to_pyarray2(py, fit.coefficients.as_ref())?,
    )?;
    out.set_item("std_errors", mat_to_pyarray2(py, fit.std_errors.as_ref())?)?;
    out.set_item("z_values", mat_to_pyarray2(py, fit.z_values.as_ref())?)?;
    out.set_item("p_values", mat_to_pyarray2(py, fit.p_values.as_ref())?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("n_classes", fit.n_classes)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("ll_null", fit.ll_null)?;
    out.set_item("mcfadden_r2", fit.mcfadden_r2)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match pred_proba {
        Some(p) => out.set_item("predicted_proba", mat_to_pyarray2(py, p.as_ref())?)?,
        None => out.set_item("predicted_proba", py.None())?,
    }
    Ok(PyDiscreteChoiceResult::from_dict(out))
}

/// Fit cumulative Ordered Logit or Ordered Probit model (`y_levels` in `0..K`, no intercept column in `x`).
#[pyfunction]
#[pyo3(signature = (x, y_levels, link = "logit", ridge = 0.0, x_new = None))]
fn fit_ordered(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y_levels: &Bound<'_, PyAny>,
    link: &str,
    ridge: f64,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDiscreteChoiceResult> {
    let xh = Array2F64::extract(x)?;
    let yl = extract_usize_vec(y_levels)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let olink = parse_ordered_link(link)?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, pred_proba) = py
        .detach(
            || -> so_core::SoResult<(so_reg::OrderedFit, Option<Mat<f64>>)> {
                let f = OrderedModel::fit(xref, &yl, olink, &cfg)?;
                let pp = match xnref {
                    Some(xn) => Some(f.predict_proba(xn)?),
                    None => None,
                };
                Ok((f, pp))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("cutpoints", vec_f64_to_pyarray1(py, fit.cutpoints))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item(
        "cutpoint_std_errors",
        vec_f64_to_pyarray1(py, fit.cutpoint_std_errors),
    )?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("n_levels", fit.n_levels)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match pred_proba {
        Some(p) => out.set_item("predicted_proba", mat_to_pyarray2(py, p.as_ref())?)?,
        None => out.set_item("predicted_proba", py.None())?,
    }
    Ok(PyDiscreteChoiceResult::from_dict(out))
}

/// Fit NB2 Negative Binomial MLE estimating regression coefficients and overdispersion alpha.
#[pyfunction]
#[pyo3(signature = (x, y, ridge = 0.0, x_new = None))]
fn fit_negbin(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    ridge: f64,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCountModelResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, pred_mean) = py
        .detach(
            || -> so_core::SoResult<(so_reg::NegBinFit, Option<Vec<f64>>)> {
                let f = NegBinModel::fit(xref, ys, &cfg)?;
                let pm = match xnref {
                    Some(xn) => Some(f.predict_mean(xn)?),
                    None => None,
                };
                Ok((f, pm))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("alpha_std_error", fit.alpha_std_error)?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match pred_mean {
        Some(p) => out.set_item("predicted_mean", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_mean", py.None())?,
    }
    Ok(PyCountModelResult::from_dict(out))
}

/// Fit Zero-Inflated Poisson (ZIP) count model (`x_inflate` defaults to `x_count`).
#[pyfunction]
#[pyo3(signature = (x_count, y, x_inflate = None, ridge = 0.0, x_new = None, x_inflate_new = None))]
fn fit_zip(
    py: Python<'_>,
    x_count: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x_inflate: Option<&Bound<'_, PyAny>>,
    ridge: f64,
    x_new: Option<&Bound<'_, PyAny>>,
    x_inflate_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCountModelResult> {
    let xch = Array2F64::extract(x_count)?;
    let xih = match x_inflate {
        Some(xi) => Some(Array2F64::extract(xi)?),
        None => None,
    };
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xinh = match x_inflate_new {
        Some(xin) => Some(Array2F64::extract(xin)?),
        None => None,
    };
    let xcref = xch.as_mat_ref()?;
    let xiref = match &xih {
        Some(h) => h.as_mat_ref()?,
        None => xcref,
    };
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let xinref = match &xinh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, pred_mean) = py
        .detach(
            || -> so_core::SoResult<(ZeroInflatedFit, Option<Vec<f64>>)> {
                let f = ZeroInflatedModel::fit(xcref, xiref, ys, ZeroInflatedKind::Zip, &cfg)?;
                let pm = match xnref {
                    Some(xnc) => Some(f.predict_mean(xnc, xinref.unwrap_or(xnc))?),
                    None => None,
                };
                Ok((f, pm))
            },
        )
        .map_err(so_err_to_py)?;
    Ok(PyCountModelResult::from_dict(zero_inflated_to_dict(
        py, fit, pred_mean,
    )?))
}

/// Fit Zero-Inflated Negative Binomial (ZINB, NB2) count model (`x_inflate` defaults to `x_count`).
#[pyfunction]
#[pyo3(signature = (x_count, y, x_inflate = None, ridge = 0.0, x_new = None, x_inflate_new = None))]
fn fit_zinb(
    py: Python<'_>,
    x_count: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x_inflate: Option<&Bound<'_, PyAny>>,
    ridge: f64,
    x_new: Option<&Bound<'_, PyAny>>,
    x_inflate_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCountModelResult> {
    let xch = Array2F64::extract(x_count)?;
    let xih = match x_inflate {
        Some(xi) => Some(Array2F64::extract(xi)?),
        None => None,
    };
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xinh = match x_inflate_new {
        Some(xin) => Some(Array2F64::extract(xin)?),
        None => None,
    };
    let xcref = xch.as_mat_ref()?;
    let xiref = match &xih {
        Some(h) => h.as_mat_ref()?,
        None => xcref,
    };
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let xinref = match &xinh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, pred_mean) = py
        .detach(
            || -> so_core::SoResult<(ZeroInflatedFit, Option<Vec<f64>>)> {
                let f = ZeroInflatedModel::fit(xcref, xiref, ys, ZeroInflatedKind::Zinb, &cfg)?;
                let pm = match xnref {
                    Some(xnc) => Some(f.predict_mean(xnc, xinref.unwrap_or(xnc))?),
                    None => None,
                };
                Ok((f, pm))
            },
        )
        .map_err(so_err_to_py)?;
    Ok(PyCountModelResult::from_dict(zero_inflated_to_dict(
        py, fit, pred_mean,
    )?))
}

/// Fit Tobit censored regression MLE via Olsen's globally concave reparameterization.
#[pyfunction]
#[pyo3(signature = (x, y, lower_bound = None, upper_bound = None, ridge = 0.0, x_new = None))]
fn fit_tobit(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lower_bound: Option<f64>,
    upper_bound: Option<f64>,
    ridge: f64,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySelectionModelResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, pred_latent) = py
        .detach(
            || -> so_core::SoResult<(so_reg::TobitFit, Option<Vec<f64>>)> {
                let f = TobitModel::fit(xref, ys, lower_bound, upper_bound, &cfg)?;
                let pl = match xnref {
                    Some(xn) => Some(f.predict_latent(xn)?),
                    None => None,
                };
                Ok((f, pl))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("sigma_std_error", fit.sigma_std_error)?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("n_left_censored", fit.n_left_censored)?;
    out.set_item("n_uncensored", fit.n_uncensored)?;
    out.set_item("n_right_censored", fit.n_right_censored)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match pred_latent {
        Some(p) => out.set_item("predicted_latent", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_latent", py.None())?,
    }
    Ok(PySelectionModelResult::from_dict(out))
}

/// Fit Heckman two-step sample-selection model with Greene (1981) corrected SEs.
#[pyfunction]
#[pyo3(signature = (x_outcome, z_select, y_outcome, selected, col_names = None))]
fn fit_heckman(
    py: Python<'_>,
    x_outcome: &Bound<'_, PyAny>,
    z_select: &Bound<'_, PyAny>,
    y_outcome: &Bound<'_, PyAny>,
    selected: &Bound<'_, PyAny>,
    col_names: Option<Vec<String>>,
) -> PyResult<PySelectionModelResult> {
    let xh = Array2F64::extract(x_outcome)?;
    let zh = Array2F64::extract(z_select)?;
    let yh = Array1F64::extract(y_outcome)?;
    let sel = extract_bool_vec(selected)?;
    let xref = xh.as_mat_ref()?;
    let zref = zh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| HeckmanTwoStep::fit(xref, zref, ys, &sel, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("beta", vec_f64_to_pyarray1(py, fit.beta))?;
    out.set_item("lambda_coef", fit.lambda_coef)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("rho", fit.rho)?;
    out.set_item("gamma", vec_f64_to_pyarray1(py, fit.gamma))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item(
        "inverse_mills_ratio",
        vec_f64_to_pyarray1(py, fit.inverse_mills_ratio),
    )?;
    out.set_item("n_total", fit.n_total)?;
    out.set_item("n_selected", fit.n_selected)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(PySelectionModelResult::from_dict(out))
}

// ============================================================================
// 5. Robust & quantile regression
// ============================================================================

/// Fit Robust Linear Model (RLM) M-estimator with Huber/Tukey/Andrews/Hampel/Ramsay norms and H1/H2/H3 SEs.
#[pyfunction]
#[pyo3(signature = (x, y, norm = "huber", cov_type = "h1", scale_estimator = "mad", update_scale = true, tuning = None, max_iter = 100, tol = 1e-8, col_names = None, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches robust M-estimation norm/scale/covariance/prediction configuration surface"
)]
fn fit_rlm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    norm: &str,
    cov_type: &str,
    scale_estimator: &str,
    update_scale: bool,
    tuning: Option<f64>,
    max_iter: usize,
    tol: f64,
    col_names: Option<Vec<String>>,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRlmResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = RlmConfig {
        norm: parse_robust_norm(norm, tuning)?,
        scale_estimator: parse_scale_estimator(scale_estimator)?,
        cov_type: parse_rlm_cov_type(cov_type)?,
        max_iter,
        tol,
        update_scale,
        alpha: 0.05,
    };
    let (fit, pred) = py
        .detach(|| -> so_core::SoResult<(RlmFit, Option<Vec<f64>>)> {
            let f = RlmModel::fit(xref, ys, &cfg, col_names.as_deref())?;
            let p = match xnref {
                Some(xn) => Some(f.predict(xn)?),
                None => None,
            };
            Ok((f, p))
        })
        .map_err(so_err_to_py)?;
    Ok(PyRlmResult::from_dict(rlm_fit_to_dict(py, fit, pred)?))
}

/// Fit high-breakdown Yohai MM-estimator (S-initial + Tukey biweight redescending refinement).
#[pyfunction]
#[pyo3(signature = (x, y, seed = 42, col_names = None, x_new = None))]
fn fit_mm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    seed: u64,
    col_names: Option<Vec<String>>,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRlmResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let (fit, pred) = py
        .detach(|| -> so_core::SoResult<(RlmFit, Option<Vec<f64>>)> {
            let f = MmEstimator::fit(xref, ys, seed, col_names.as_deref())?;
            let p = match xnref {
                Some(xn) => Some(f.predict(xn)?),
                None => None,
            };
            Ok((f, p))
        })
        .map_err(so_err_to_py)?;
    Ok(PyRlmResult::from_dict(rlm_fit_to_dict(py, fit, pred)?))
}

/// Simple 1D Theil-Sen median-slope regression with Sen (1968) nonparametric CI.
#[pyfunction]
#[pyo3(signature = (x, y, alpha = 0.05))]
fn theil_sen_1d(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alpha: f64,
) -> PyResult<PyRlmResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::theil_sen_1d(xs, ys, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("slope", res.slope)?;
    out.set_item("intercept", res.intercept)?;
    out.set_item("slope_conf_int", conf_int_to_dict(py, res.slope_conf_int)?)?;
    out.set_item("n_pairs", res.n_pairs)?;
    Ok(PyRlmResult::from_dict(out))
}

/// Fit Linear Quantile Regression via Portnoy-Koenker interior-point LP with Powell kernel or bootstrap SEs.
#[pyfunction]
#[pyo3(signature = (x, y, tau = 0.5, se_method = "powell", n_boot = 200, seed = 42, tol = 1e-10, max_iter = 200, col_names = None, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Quantile Regression LP + SE estimation and prediction surface"
)]
fn fit_quantreg(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    tau: f64,
    se_method: &str,
    n_boot: usize,
    seed: u64,
    tol: f64,
    max_iter: usize,
    col_names: Option<Vec<String>>,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyQuantRegResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = QuantRegConfig {
        se_method: parse_quantreg_se_method(se_method, n_boot, seed)?,
        ipm: IpmConfig {
            max_iter,
            tol,
            ..IpmConfig::default()
        },
        alpha: 0.05,
    };
    let (fit, pred) = py
        .detach(|| -> so_core::SoResult<(QuantRegFit, Option<Vec<f64>>)> {
            let f = QuantRegModel::fit(xref, ys, tau, &cfg, col_names.as_deref())?;
            let p = match xnref {
                Some(xn) => Some(f.predict(xn)?),
                None => None,
            };
            Ok((f, p))
        })
        .map_err(so_err_to_py)?;
    Ok(PyQuantRegResult::from_dict(quantreg_fit_to_dict(
        py, fit, pred,
    )?))
}

// ============================================================================
// 6. Mixed-effects models (LMM & GLMM — Frozen Rich Handles + Read-Only Mapping)
// ============================================================================

const LMM_RESULT_KEYS: &[&str] = &[
    "beta",
    "vcov_beta",
    "std_errors",
    "t_values",
    "p_values",
    "conf_int",
    "random_cov",
    "lambda_rel",
    "cov_structure",
    "sigma2",
    "theta",
    "blups",
    "group_ids",
    "fitted_fixed",
    "fitted_conditional",
    "log_likelihood",
    "deviance",
    "reml",
    "aic",
    "bic",
    "icc",
    "r2_marginal",
    "r2_conditional",
    "n_obs",
    "n_groups",
    "converged",
    "col_names",
    "summary",
];

/// Frozen rich result handle for Linear Mixed-Effects Models (`fit_lmm`).
#[pyclass(frozen, mapping, name = "LmmResult", module = "statoxide.reg")]
pub(crate) struct PyLmmResult {
    inner: LmmFit,
}

impl PyRichFit for PyLmmResult {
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
        &self.inner.beta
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
        Some(
            self.inner
                .n_obs
                .saturating_sub(self.inner.beta.len())
                .max(1) as f64,
        )
    }
}

impl PyReadonlyMapping for PyLmmResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(LMM_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item(
            "vcov_beta",
            mat_to_pyarray2(py, self.inner.vcov_beta.as_ref())?,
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
        out.set_item(
            "random_cov",
            mat_to_pyarray2(py, self.inner.random_cov.as_ref())?,
        )?;
        out.set_item(
            "lambda_rel",
            mat_to_pyarray2(py, self.inner.lambda_rel.as_ref())?,
        )?;
        out.set_item(
            "cov_structure",
            random_cov_structure_str(self.inner.cov_structure),
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("theta", vec_f64_to_pyarray1(py, self.inner.theta.clone()))?;
        out.set_item("blups", mat_to_pyarray2(py, self.inner.blups.as_ref())?)?;
        out.set_item(
            "group_ids",
            vec_usize_to_pyarray1(py, self.inner.group_ids.clone())?,
        )?;
        out.set_item(
            "fitted_fixed",
            vec_f64_to_pyarray1(py, self.inner.fitted_fixed.clone()),
        )?;
        out.set_item(
            "fitted_conditional",
            vec_f64_to_pyarray1(py, self.inner.fitted_conditional.clone()),
        )?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("deviance", self.inner.deviance)?;
        out.set_item("reml", self.inner.reml)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("icc", self.inner.icc)?;
        out.set_item("r2_marginal", self.inner.r2_marginal)?;
        out.set_item("r2_conditional", self.inner.r2_conditional)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_groups", self.inner.n_groups)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("col_names", self.inner.col_names.clone())?;
        out.set_item("summary", self.inner.summary().to_markdown())?;
        Ok(out)
    }
}

#[pymethods]
impl PyLmmResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn vcov_beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov_beta.as_ref())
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
    fn random_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.random_cov.as_ref())
    }

    #[getter]
    fn lambda_rel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.lambda_rel.as_ref())
    }

    #[getter]
    fn cov_structure(&self) -> &'static str {
        random_cov_structure_str(self.inner.cov_structure)
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }

    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.theta.clone())
    }

    #[getter]
    fn blups<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.blups.as_ref())
    }

    #[getter]
    fn group_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.group_ids.clone())
    }

    #[getter]
    fn fitted_fixed<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_fixed.clone())
    }

    #[getter]
    fn fitted_conditional<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_conditional.clone())
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }

    #[getter]
    fn deviance(&self) -> f64 {
        self.inner.deviance
    }

    #[getter]
    fn reml(&self) -> bool {
        self.inner.reml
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
    fn icc(&self) -> f64 {
        self.inner.icc
    }

    #[getter]
    fn r2_marginal(&self) -> f64 {
        self.inner.r2_marginal
    }

    #[getter]
    fn r2_conditional(&self) -> f64 {
        self.inner.r2_conditional
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_groups(&self) -> usize {
        self.inner.n_groups
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[getter]
    fn col_names(&self) -> Vec<String> {
        self.inner.col_names.clone()
    }

    /// Random-effects PCA (`rePCA`) boundary-singularity diagnostics.
    #[pyo3(signature = (*, tol = None))]
    fn re_pca<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rep = match tol {
            Some(t) => self.inner.re_pca_with_tol(t),
            None => self.inner.re_pca(),
        }
        .map_err(so_err_to_py)?;
        repca_to_pydict(py, rep)
    }

    /// Predict marginal fixed-effect response `X_new @ beta` (alias for `predict_fixed`).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.predict_fixed(py, x_new)
    }

    /// Predict marginal fixed-effect response `X_new @ beta`.
    fn predict_fixed<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let pred = py
            .detach(|| inner.predict_fixed(xref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, pred))
    }

    /// Predict conditional response `X_new @ beta + Z_new @ b_g` (unseen groups fall back to 0).
    fn predict_conditional<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        z_new: &Bound<'py, PyAny>,
        groups_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let zh = extract_design_2d(z_new)?;
        let gr = extract_usize_vec(groups_new)?;
        let xref = xh.as_mat_ref()?;
        let zref = zh.as_mat_ref()?;
        let inner = &self.inner;
        let pred = py
            .detach(|| inner.predict_conditional(xref, zref, &gr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, pred))
    }

    /// Export fixed-effect estimates as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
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
        conf_int: bool,
        level: f64,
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
            "LmmResult(n_obs={}, n_groups={}, cov_structure='{}', reml={}, converged={})",
            self.inner.n_obs,
            self.inner.n_groups,
            random_cov_structure_str(self.inner.cov_structure),
            self.inner.reml,
            self.inner.converged
        )
    }
}

/// Fit Linear Mixed-Effects Model (LMM) via Bates-Machler-Bolker-Walker profiled REML or ML
/// with optional structured random-effects covariances (`unstructured`, `diagonal`,
/// `compound_symmetry`, `ar1`, `ou`, `toeplitz`, `reduced_rank`).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    z,
    groups,
    reml = true,
    col_names = None,
    *,
    cov_structure = "unstructured",
    rank = None,
    heterogeneous = false,
    time_coords = None,
    alpha = 0.05,
    max_iter = 300,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "preserves 0.8.1 fit_lmm positional contract while exposing structured LMM options"
)]
fn fit_lmm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    groups: &Bound<'_, PyAny>,
    reml: bool,
    col_names: Option<Vec<String>>,
    cov_structure: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] rank: Option<usize>,
    heterogeneous: bool,
    time_coords: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    max_iter: usize,
) -> PyResult<PyLmmResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let zh = extract_design_2d(z)?;
    let gr = extract_usize_vec(groups)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let zref = zh.as_mat_ref()?;
    let cov = parse_random_cov_structure(cov_structure, rank, heterogeneous)?;
    let tc_vec = match time_coords {
        Some(obj) => Some(Array1F64::extract(obj)?.as_slice()?.to_vec()),
        None => None,
    };
    let optim = OptimConfig {
        max_iter,
        ..OptimConfig::default()
    };

    let fit = if cov == RandomCovStructure::Unstructured && tc_vec.is_none() {
        let cfg = LmmConfig::builder()
            .with_reml(reml)
            .with_optim(optim)
            .with_alpha(alpha)
            .build()
            .map_err(so_err_to_py)?;
        py.detach(|| LmmModel::fit(xref, ys, zref, &gr, &cfg, col_names.as_deref()))
            .map_err(so_err_to_py)?
    } else {
        let mut sb = LmmSpec::builder()
            .with_reml(reml)
            .with_optim(optim)
            .with_alpha(alpha)
            .with_cov_structure(cov);
        if let Some(tc) = tc_vec {
            sb = sb.with_time_coords(tc);
        }
        let spec = sb.build().map_err(so_err_to_py)?;
        py.detach(|| LmmModel::fit_structured(xref, ys, zref, &gr, &spec, col_names.as_deref()))
            .map_err(so_err_to_py)?
    };
    Ok(PyLmmResult { inner: fit })
}

const GLMM_RESULT_KEYS: &[&str] = &[
    "family",
    "link",
    "approx",
    "n_agq",
    "cov_structure",
    "beta",
    "tau",
    "tau2",
    "blups",
    "blups_mat",
    "group_ids",
    "vcov",
    "random_cov",
    "random_cov_factor",
    "term_random_covs",
    "theta",
    "std_errors",
    "z_values",
    "p_values",
    "conf_int",
    "zi_beta",
    "disp_beta",
    "fitted_fixed",
    "fitted_conditional",
    "log_likelihood",
    "aic",
    "bic",
    "n_obs",
    "n_groups",
    "converged",
    "iterations",
    "col_names",
    "summary",
];

/// Frozen rich result handle for Generalized Linear Mixed Models (`fit_glmm`).
#[pyclass(frozen, mapping, name = "GlmmResult", module = "statoxide.reg")]
pub(crate) struct PyGlmmResult {
    inner: GlmmFit,
}

impl PyRichFit for PyGlmmResult {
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
        &self.inner.beta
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

impl PyReadonlyMapping for PyGlmmResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GLMM_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("family", glmm_family_str(self.inner.family))?;
        out.set_item("link", format!("{:?}", self.inner.link))?;
        out.set_item("approx", glmm_approx_str(self.inner.approx))?;
        out.set_item("n_agq", self.inner.n_agq)?;
        out.set_item(
            "cov_structure",
            random_cov_structure_str(self.inner.cov_structure),
        )?;
        out.set_item("beta", vec_f64_to_pyarray1(py, self.inner.beta.clone()))?;
        out.set_item("tau", self.inner.tau)?;
        out.set_item("tau2", self.inner.tau2)?;
        out.set_item("blups", vec_f64_to_pyarray1(py, self.inner.blups.clone()))?;
        out.set_item(
            "blups_mat",
            mat_to_pyarray2(py, self.inner.blups_mat.as_ref())?,
        )?;
        out.set_item(
            "group_ids",
            vec_usize_to_pyarray1(py, self.inner.group_ids.clone())?,
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "random_cov",
            mat_to_pyarray2(py, self.inner.random_cov.as_ref())?,
        )?;
        out.set_item(
            "random_cov_factor",
            mat_to_pyarray2(py, self.inner.random_cov_factor.as_ref())?,
        )?;
        let term_covs = PyList::empty(py);
        for cov in &self.inner.term_random_covs {
            term_covs.append(vec_f64_to_pyarray1(py, cov.clone()))?;
        }
        out.set_item("term_random_covs", term_covs)?;
        out.set_item("theta", vec_f64_to_pyarray1(py, self.inner.theta.clone()))?;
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
        match &self.inner.zi_beta {
            Some(v) => out.set_item("zi_beta", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("zi_beta", py.None())?,
        }
        match &self.inner.disp_beta {
            Some(v) => out.set_item("disp_beta", vec_f64_to_pyarray1(py, v.clone()))?,
            None => out.set_item("disp_beta", py.None())?,
        }
        out.set_item(
            "fitted_fixed",
            vec_f64_to_pyarray1(py, self.inner.fitted_fixed.clone()),
        )?;
        out.set_item(
            "fitted_conditional",
            vec_f64_to_pyarray1(py, self.inner.fitted_conditional.clone()),
        )?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_groups", self.inner.n_groups)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("col_names", self.inner.col_names.clone())?;
        out.set_item("summary", self.inner.summary().to_markdown())?;
        Ok(out)
    }
}

#[pymethods]
impl PyGlmmResult {
    #[getter]
    fn family(&self) -> &'static str {
        glmm_family_str(self.inner.family)
    }

    #[getter]
    fn link(&self) -> String {
        format!("{:?}", self.inner.link)
    }

    #[getter]
    fn approx(&self) -> &'static str {
        glmm_approx_str(self.inner.approx)
    }

    #[getter]
    fn n_agq(&self) -> usize {
        self.inner.n_agq
    }

    #[getter]
    fn cov_structure(&self) -> &'static str {
        random_cov_structure_str(self.inner.cov_structure)
    }

    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.beta.clone())
    }

    #[getter]
    fn tau(&self) -> f64 {
        self.inner.tau
    }

    #[getter]
    fn tau2(&self) -> f64 {
        self.inner.tau2
    }

    #[getter]
    fn blups<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.blups.clone())
    }

    #[getter]
    fn blups_mat<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.blups_mat.as_ref())
    }

    #[getter]
    fn group_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.group_ids.clone())
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn random_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.random_cov.as_ref())
    }

    #[getter]
    fn random_cov_factor<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.random_cov_factor.as_ref())
    }

    #[getter]
    fn term_random_covs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for cov in &self.inner.term_random_covs {
            out.append(vec_f64_to_pyarray1(py, cov.clone()))?;
        }
        Ok(out)
    }

    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.theta.clone())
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
    fn zi_beta<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .zi_beta
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn disp_beta<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .disp_beta
            .as_ref()
            .map(|v| vec_f64_to_pyarray1(py, v.clone()))
    }

    #[getter]
    fn fitted_fixed<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_fixed.clone())
    }

    #[getter]
    fn fitted_conditional<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted_conditional.clone())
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
    fn n_groups(&self) -> usize {
        self.inner.n_groups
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
    fn col_names(&self) -> Vec<String> {
        self.inner.col_names.clone()
    }

    /// Random-effects PCA (`rePCA`) boundary-singularity diagnostics.
    #[pyo3(signature = (*, tol = None))]
    fn re_pca<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rep = match tol {
            Some(t) => self.inner.re_pca_with_tol(t),
            None => self.inner.re_pca(),
        }
        .map_err(so_err_to_py)?;
        repca_to_pydict(py, rep)
    }

    /// Predict marginal fixed-effect response (alias for `predict_fixed`).
    #[pyo3(signature = (x_new, *, offset = None, response_scale = true))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        offset: Option<&Bound<'py, PyAny>>,
        response_scale: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.predict_fixed(py, x_new, offset, response_scale)
    }

    /// Predict marginal fixed-effect response or linear predictor.
    #[pyo3(signature = (x_new, *, offset = None, response_scale = true))]
    fn predict_fixed<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        offset: Option<&Bound<'py, PyAny>>,
        response_scale: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let off = match offset {
            Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
            None => None,
        };
        let inner = &self.inner;
        let pred = py
            .detach(|| inner.predict_fixed(xref, off.as_deref(), response_scale))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, pred))
    }

    /// Predict conditional response (incorporating group BLUPs and optional zero-inflation).
    #[pyo3(signature = (x_new, z_new, groups_new, *, offset = None, zi_x_new = None, response_scale = true))]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors GlmmFit::predict_conditional with optional offset and zero-inflation covariates"
    )]
    fn predict_conditional<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        z_new: &Bound<'py, PyAny>,
        groups_new: &Bound<'py, PyAny>,
        offset: Option<&Bound<'py, PyAny>>,
        zi_x_new: Option<&Bound<'py, PyAny>>,
        response_scale: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let zh = extract_design_2d(z_new)?;
        let gr = extract_usize_vec(groups_new)?;
        let off = match offset {
            Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
            None => None,
        };
        let zih = match zi_x_new {
            Some(z) => Some(Array2F64::extract(z)?),
            None => None,
        };
        let xref = xh.as_mat_ref()?;
        let zref = zh.as_mat_ref()?;
        let ziref = match &zih {
            Some(h) => Some(h.as_mat_ref()?),
            None => None,
        };
        let inner = &self.inner;
        let pred = py
            .detach(|| {
                inner.predict_conditional(xref, zref, &gr, off.as_deref(), ziref, response_scale)
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, pred))
    }

    /// Export fixed-effect estimates as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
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
        conf_int: bool,
        level: f64,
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
            "GlmmResult(family='{}', approx='{}', n_obs={}, n_groups={}, converged={})",
            glmm_family_str(self.inner.family),
            glmm_approx_str(self.inner.approx),
            self.inner.n_obs,
            self.inner.n_groups,
            self.inner.converged
        )
    }
}

struct OwnedRandomTerm {
    z: Mat<f64>,
    groups: Vec<usize>,
    cov_structure: RandomCovStructure,
    time_coords: Option<Vec<f64>>,
}

/// Fit Generalized Linear Mixed Model (GLMM) with exact analytic gradients, all 7 families
/// (`gaussian`, `binomial`, `poisson`, `negbin2`, `negbin1`, `gamma`, `beta`), all 7 structured
/// covariances, crossed/nested `random_terms`, Laplace/AGHQ, and optional `zi_x` / `disp_x`.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups = None,
    family = "binomial",
    n_agq = 1,
    col_names = None,
    *,
    z = None,
    cov_structure = "unstructured",
    rank = None,
    heterogeneous = false,
    time_coords = None,
    random_terms = None,
    trials = None,
    offset = None,
    zi_x = None,
    disp_x = None,
    approx = None,
    alpha = 0.05,
    max_iter = 200,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "preserves 0.8.1 fit_glmm positional contract while exposing full glmmTMB-grade options"
)]
fn fit_glmm(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    groups: Option<&Bound<'_, PyAny>>,
    family: &str,
    n_agq: usize,
    col_names: Option<Vec<String>>,
    z: Option<&Bound<'_, PyAny>>,
    cov_structure: &str,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] rank: Option<usize>,
    heterogeneous: bool,
    time_coords: Option<&Bound<'_, PyAny>>,
    random_terms: Option<&Bound<'_, PyAny>>,
    trials: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    zi_x: Option<&Bound<'_, PyAny>>,
    disp_x: Option<&Bound<'_, PyAny>>,
    approx: Option<&str>,
    alpha: f64,
    max_iter: usize,
) -> PyResult<PyGlmmResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let n = ys.len();
    let fam = parse_glmm_family(family)?;
    let cov = parse_random_cov_structure(cov_structure, rank, heterogeneous)?;
    let approx_val = parse_glmm_approx(approx, n_agq)?;
    let optim = OptimConfig {
        max_iter,
        ..OptimConfig::default()
    };

    let use_legacy = z.is_none()
        && random_terms.is_none()
        && trials.is_none()
        && offset.is_none()
        && zi_x.is_none()
        && disp_x.is_none()
        && time_coords.is_none()
        && cov == RandomCovStructure::Unstructured
        && approx.is_none();

    if use_legacy {
        let g_obj = groups
            .ok_or_else(|| PyValueError::new_err("fit_glmm requires `groups` or `random_terms`"))?;
        let gr = extract_usize_vec(g_obj)?;
        let cfg = GlmmConfig::builder()
            .with_optim(optim)
            .with_alpha(alpha)
            .build()
            .map_err(so_err_to_py)?;
        let fit = py
            .detach(|| GlmmModel::fit(xref, ys, &gr, fam, n_agq, &cfg, col_names.as_deref()))
            .map_err(so_err_to_py)?;
        return Ok(PyGlmmResult { inner: fit });
    }

    let mut owned_terms: Vec<OwnedRandomTerm> = Vec::new();
    if let Some(rt_obj) = random_terms {
        let iter = rt_obj.try_iter().map_err(|_| {
            PyTypeError::new_err("`random_terms` must be a sequence of random-term dicts")
        })?;
        for item in iter {
            let elem = item?;
            let d = elem
                .cast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("each entry in `random_terms` must be a dict"))?;
            let g_obj = d
                .get_item("groups")?
                .ok_or_else(|| PyValueError::new_err("random_terms entry requires 'groups' key"))?;
            let gr = extract_usize_vec(&g_obj)?;
            let z_mat = match d.get_item("z")? {
                Some(z_obj) if !z_obj.is_none() => {
                    extract_design_2d(&z_obj)?.as_mat_ref()?.to_owned_mat()
                }
                _ => Mat::from_fn(n, 1, |_, _| 1.0),
            };
            let cs_name: String = match d.get_item("cov_structure")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => "unstructured".to_owned(),
            };
            let r_opt: Option<usize> = match d.get_item("rank")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
            let het: bool = match d.get_item("heterogeneous")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => false,
            };
            let tc_opt: Option<Vec<f64>> = match d.get_item("time_coords")? {
                Some(v) if !v.is_none() => Some(Array1F64::extract(&v)?.as_slice()?.to_vec()),
                _ => None,
            };
            owned_terms.push(OwnedRandomTerm {
                z: z_mat,
                groups: gr,
                cov_structure: parse_random_cov_structure(&cs_name, r_opt, het)?,
                time_coords: tc_opt,
            });
        }
    } else {
        let g_obj = groups
            .ok_or_else(|| PyValueError::new_err("fit_glmm requires `groups` or `random_terms`"))?;
        let gr = extract_usize_vec(g_obj)?;
        let z_mat = match z {
            Some(z_obj) => extract_design_2d(z_obj)?.as_mat_ref()?.to_owned_mat(),
            None => Mat::from_fn(n, 1, |_, _| 1.0),
        };
        let tc_opt = match time_coords {
            Some(obj) => Some(Array1F64::extract(obj)?.as_slice()?.to_vec()),
            None => None,
        };
        owned_terms.push(OwnedRandomTerm {
            z: z_mat,
            groups: gr,
            cov_structure: cov,
            time_coords: tc_opt,
        });
    }

    let trials_vec = match trials {
        Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
        None => None,
    };
    let offset_vec = match offset {
        Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
        None => None,
    };
    let zi_mat = match zi_x {
        Some(o) => Some(Array2F64::extract(o)?),
        None => None,
    };
    let disp_mat = match disp_x {
        Some(o) => Some(Array2F64::extract(o)?),
        None => None,
    };
    let zi_ref = match &zi_mat {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let disp_ref = match &disp_mat {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };

    let mut sb = GlmmSpec::builder()
        .with_family(fam)
        .with_approx(approx_val)
        .with_optim(optim)
        .with_alpha(alpha);
    if let Some(cn) = col_names {
        sb = sb.with_col_names(cn);
    }
    let spec = sb.build().map_err(so_err_to_py)?;

    let fit = py
        .detach(|| {
            let borrowed_terms: Vec<GlmmRandomTerm<'_>> = owned_terms
                .iter()
                .map(|t| GlmmRandomTerm {
                    z: t.z.as_ref(),
                    groups: &t.groups,
                    cov_structure: t.cov_structure,
                    time_coords: t.time_coords.as_deref(),
                })
                .collect();
            GlmmModel::fit_spec(
                xref,
                ys,
                &borrowed_terms,
                trials_vec.as_deref(),
                offset_vec.as_deref(),
                zi_ref,
                disp_ref,
                &spec,
            )
        })
        .map_err(so_err_to_py)?;

    Ok(PyGlmmResult { inner: fit })
}

// ============================================================================
// 7. Penalized & nonparametric regression
// ============================================================================

/// Fit SVD-cached Ridge regression with exact closed-form GCV or LOOCV lambda selection,
/// with optional non-negativity constraint (`non_negative=True`).
#[pyfunction]
#[pyo3(signature = (x, y, lambdas = None, criterion = "gcv", fit_intercept = true, non_negative = false))]
fn fit_ridge_cv(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lambdas: Option<&Bound<'_, PyAny>>,
    criterion: &str,
    fit_intercept: bool,
    non_negative: bool,
) -> PyResult<PyRidgeResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lh = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ls = match &lh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let crit = parse_ridge_criterion(criterion)?;
    let fit = py
        .detach(|| RidgeModel::fit_cv_with_options(xref, ys, ls, crit, fit_intercept, non_negative))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("intercept", fit.best_fit.intercept)?;
    out.set_item(
        "coefficients",
        vec_f64_to_pyarray1(py, fit.best_fit.coefficients),
    )?;
    out.set_item("best_lambda", fit.best_lambda)?;
    out.set_item("effective_df", fit.best_fit.effective_df)?;
    out.set_item("gcv", fit.best_fit.gcv)?;
    out.set_item("loocv", fit.best_fit.loocv)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.best_fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.best_fit.residuals))?;
    out.set_item("lambdas", vec_f64_to_pyarray1(py, fit.lambdas))?;
    out.set_item("scores", vec_f64_to_pyarray1(py, fit.scores))?;
    out.set_item("effective_dfs", vec_f64_to_pyarray1(py, fit.effective_dfs))?;
    Ok(PyRidgeResult::from_dict(out))
}

/// Fit warm-started K-fold cross-validated ElasticNet (L1 + L2) with `lambda_min` and `lambda_1se`.
#[pyfunction]
#[pyo3(signature = (x, y, lambdas = None, alpha = 1.0, n_folds = 5, seed = 42, fit_intercept = true, non_negative = false, tol = 1e-10, max_iter = 10_000))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ElasticNet CV coordinate-descent configuration surface"
)]
fn fit_elastic_net_cv(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lambdas: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    n_folds: usize,
    seed: u64,
    fit_intercept: bool,
    non_negative: bool,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyElasticNetResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lh = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ls = match &lh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        non_negative,
        max_iter,
        tol,
        penalty_factors: None,
    };
    let fit = py
        .detach(|| ElasticNetModel::fit_cv(xref, ys, ls, n_folds, seed, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("lambda_min", fit.lambda_min)?;
    out.set_item("lambda_1se", fit.lambda_1se)?;
    out.set_item("lambdas", vec_f64_to_pyarray1(py, fit.lambdas))?;
    out.set_item("cv_mse", vec_f64_to_pyarray1(py, fit.cv_mse))?;
    out.set_item("cv_se", vec_f64_to_pyarray1(py, fit.cv_se))?;
    out.set_item("intercept_min", fit.fit_min.intercept)?;
    out.set_item("coef_min", vec_f64_to_pyarray1(py, fit.fit_min.coef))?;
    out.set_item("intercept_1se", fit.fit_1se.intercept)?;
    out.set_item("coef_1se", vec_f64_to_pyarray1(py, fit.fit_1se.coef))?;
    Ok(PyElasticNetResult::from_dict(out))
}

/// Fit Javanmard-Montanari / van de Geer Debiased (Desparsified) Lasso with valid post-selection SEs.
#[pyfunction]
#[pyo3(signature = (x, y, fit_intercept = true, lambda_init = None, lambda_nodewise = None, n_folds = 5, seed = 42, alpha = 0.05, col_names = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Debiased Lasso nodewise tuning and inference surface"
)]
fn fit_debiased_lasso(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    fit_intercept: bool,
    lambda_init: Option<f64>,
    lambda_nodewise: Option<f64>,
    n_folds: usize,
    seed: u64,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyDebiasedLassoResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = DebiasedLassoConfig {
        fit_intercept,
        lambda_init,
        lambda_nodewise,
        n_folds,
        seed,
        alpha,
    };
    let fit = py
        .detach(|| DebiasedLasso::fit(xref, ys, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("intercept", fit.intercept)?;
    out.set_item(
        "lasso_coefficients",
        vec_f64_to_pyarray1(py, fit.lasso_coefficients),
    )?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item(
        "theta_precision",
        mat_to_pyarray2(py, fit.theta_precision.as_ref())?,
    )?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("lambda_init", fit.lambda_init)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("summary", summary_md)?;
    Ok(PyDebiasedLassoResult::from_dict(out))
}

/// Cleveland (1979) LOWESS locally weighted scatterplot smoother (degree 1 or 2).
#[pyfunction]
#[pyo3(signature = (x, y, frac = 0.6666666666666666, iters = 3, degree = 1))]
fn lowess(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    frac: f64,
    iters: usize,
    degree: usize,
) -> PyResult<PyNonparametricRegResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::lowess(xs, ys, frac, iters, degree))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("fitted", vec_f64_to_pyarray1(py, res.fitted))?;
    out.set_item(
        "robustness_weights",
        vec_f64_to_pyarray1(py, res.robustness_weights),
    )?;
    out.set_item("frac", res.frac)?;
    out.set_item("iters", res.iters)?;
    out.set_item("degree", res.degree)?;
    Ok(PyNonparametricRegResult::from_dict(out))
}

/// Reinsch O(n) cubic smoothing spline with exact Takahashi GCV effective-df trace.
#[pyfunction]
#[pyo3(signature = (x, y, lam = None, x_new = None))]
fn fit_smoothing_spline(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lam: Option<f64>,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyNonparametricRegResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array1F64::extract(xn)?),
        None => None,
    };
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let xns = match &xnh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let (fit, pred) = py
        .detach(
            || -> so_core::SoResult<(so_reg::SmoothingSplineFit, Option<Vec<f64>>)> {
                let f = SmoothingSpline::fit(xs, ys, lam)?;
                let p = match xns {
                    Some(g) => Some(f.predict(g)?),
                    None => None,
                };
                Ok((f, p))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("knots", vec_f64_to_pyarray1(py, fit.knots))?;
    out.set_item("knot_values", vec_f64_to_pyarray1(py, fit.knot_values))?;
    out.set_item("second_derivs", vec_f64_to_pyarray1(py, fit.second_derivs))?;
    out.set_item("lam", fit.lambda)?;
    out.set_item("effective_df", fit.effective_df)?;
    out.set_item("gcv", fit.gcv)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    match pred {
        Some(p) => out.set_item("predicted", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(PyNonparametricRegResult::from_dict(out))
}

const GAM_RESULT_KEYS: &[&str] = &[
    "family",
    "link",
    "method",
    "intercept",
    "smooth_coefs",
    "lambdas",
    "edf_total",
    "edf_per_smooth",
    "edf1_per_smooth",
    "fitted",
    "eta",
    "residuals",
    "deviance",
    "gcv",
    "ubre",
    "scale",
    "reml_score",
    "ml_score",
    "n_obs",
    "n_param",
    "coefficients",
    "param_names",
    "std_errors",
    "vcov_beta",
    "vcov_freq",
    "smooth_tests",
    "converged",
    "iterations",
    "predicted",
];

fn gam_fit_to_dict<'py>(
    py: Python<'py>,
    fit: &GamFit,
    predicted: Option<&[f64]>,
) -> PyResult<Bound<'py, PyDict>> {
    let coefs_list = PyList::empty(py);
    for c in &fit.smooth_coefs {
        coefs_list.append(PyArray1::from_slice(py, c))?;
    }
    let out = PyDict::new(py);
    out.set_item("family", format!("{:?}", fit.family))?;
    out.set_item("link", format!("{:?}", fit.link))?;
    out.set_item("method", gam_smoothing_method_str(fit.method))?;
    out.set_item("intercept", fit.intercept)?;
    out.set_item("smooth_coefs", coefs_list)?;
    out.set_item("lambdas", vec_f64_to_pyarray1(py, fit.lambdas.clone()))?;
    out.set_item("edf_total", fit.edf_total)?;
    out.set_item(
        "edf_per_smooth",
        vec_f64_to_pyarray1(py, fit.edf_per_smooth.clone()),
    )?;
    out.set_item(
        "edf1_per_smooth",
        vec_f64_to_pyarray1(py, fit.edf1_per_smooth.clone()),
    )?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted.clone()))?;
    out.set_item("eta", vec_f64_to_pyarray1(py, fit.eta.clone()))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals.clone()))?;
    out.set_item("deviance", fit.deviance)?;
    out.set_item("gcv", fit.gcv)?;
    out.set_item("ubre", fit.ubre)?;
    out.set_item("scale", fit.scale)?;
    out.set_item("reml_score", fit.reml_score)?;
    out.set_item("ml_score", fit.ml_score)?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("n_param", fit.n_param)?;
    out.set_item(
        "coefficients",
        vec_f64_to_pyarray1(py, fit.coefficients.clone()),
    )?;
    out.set_item("param_names", fit.param_names.clone())?;
    out.set_item(
        "std_errors",
        vec_f64_to_pyarray1(py, fit.std_errors.clone()),
    )?;
    out.set_item("vcov_beta", mat_to_pyarray2(py, fit.vcov_beta.as_ref())?)?;
    out.set_item("vcov_freq", mat_to_pyarray2(py, fit.vcov_freq.as_ref())?)?;
    out.set_item(
        "smooth_tests",
        smooth_tests_to_pylist(py, &fit.smooth_tests)?,
    )?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    match predicted {
        Some(p) => out.set_item("predicted", PyArray1::from_slice(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(out)
}

/// Frozen rich result handle for Generalized Additive Models (`fit_gam`).
#[pyclass(frozen, mapping, name = "GamResult", module = "statoxide.reg")]
pub(crate) struct PyGamResult {
    inner: GamFit,
    predicted: Option<Vec<f64>>,
}

impl PyReadonlyMapping for PyGamResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GAM_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        gam_fit_to_dict(py, &self.inner, self.predicted.as_deref())
    }
}

#[pymethods]
impl PyGamResult {
    #[getter]
    fn family(&self) -> String {
        format!("{:?}", self.inner.family)
    }

    #[getter]
    fn link(&self) -> String {
        format!("{:?}", self.inner.link)
    }

    #[getter]
    fn method(&self) -> &'static str {
        gam_smoothing_method_str(self.inner.method)
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }

    #[getter]
    fn smooth_coefs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for c in &self.inner.smooth_coefs {
            out.append(PyArray1::from_slice(py, c))?;
        }
        Ok(out)
    }

    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.lambdas.clone())
    }

    #[getter]
    fn edf_total(&self) -> f64 {
        self.inner.edf_total
    }

    #[getter]
    fn edf_per_smooth<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.edf_per_smooth.clone())
    }

    #[getter]
    fn edf1_per_smooth<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.edf1_per_smooth.clone())
    }

    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.fitted.clone())
    }

    #[getter]
    fn eta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.eta.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.residuals.clone())
    }

    #[getter]
    fn deviance(&self) -> f64 {
        self.inner.deviance
    }

    #[getter]
    fn gcv(&self) -> f64 {
        self.inner.gcv
    }

    #[getter]
    fn ubre(&self) -> f64 {
        self.inner.ubre
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }

    #[getter]
    fn reml_score(&self) -> Option<f64> {
        self.inner.reml_score
    }

    #[getter]
    fn ml_score(&self) -> Option<f64> {
        self.inner.ml_score
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_param(&self) -> usize {
        self.inner.n_param
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.coefficients.clone())
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.std_errors.clone())
    }

    #[getter]
    fn vcov_beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov_beta.as_ref())
    }

    #[getter]
    fn vcov_freq<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov_freq.as_ref())
    }

    #[getter]
    fn smooth_tests<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        smooth_tests_to_pylist(py, &self.inner.smooth_tests)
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
    fn predicted<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.predicted.as_ref().map(|p| PyArray1::from_slice(py, p))
    }

    /// Predict response (`response_scale=True`) or linear predictor (`response_scale=False`).
    #[pyo3(signature = (x_smooth = None, *, x_param = None, offset = None, response_scale = true))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_smooth: Option<&Bound<'py, PyAny>>,
        x_param: Option<&Bound<'py, PyAny>>,
        offset: Option<&Bound<'py, PyAny>>,
        response_scale: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xp_holder = match x_param {
            Some(xp) => Some(extract_design_2d(xp)?),
            None => None,
        };
        let off_vec = match offset {
            Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
            None => None,
        };
        let inner = &self.inner;
        if xp_holder.is_none()
            && off_vec.is_none()
            && response_scale
            && !inner.bases.is_empty()
            && inner.n_param_external == 0
            && let Some(xs_obj) = x_smooth
        {
            let vecs = extract_smooth_matrix(xs_obj, None, Some(inner.bases.len()))?;
            let pred = py
                .detach(|| {
                    let refs: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
                    inner.predict(&refs)
                })
                .map_err(so_err_to_py)?;
            return Ok(vec_f64_to_pyarray1(py, pred));
        }
        let xs_mat = match x_smooth {
            Some(xs) => Some(extract_smooth_mat_f64(xs, None)?),
            None => None,
        };
        let xp_ref = match &xp_holder {
            Some(h) => Some(h.as_mat_ref()?),
            None => None,
        };
        let xs_ref = xs_mat.as_ref().map(Mat::as_ref);
        let pred = py
            .detach(|| inner.predict_spec(xp_ref, xs_ref, off_vec.as_deref(), response_scale))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, pred))
    }

    /// Evaluate per-smooth additive contributions and pointwise Bayesian standard errors.
    fn predict_terms<'py>(
        &self,
        py: Python<'py>,
        x_smooth: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let xs_mat = extract_smooth_mat_f64(x_smooth, None)?;
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_terms(xs_mat.as_ref()))
            .map_err(so_err_to_py)?;
        term_preds_to_pylist(py, preds)
    }

    /// Export GAM parameters as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        tabular_fit_tidy(&self.inner, py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        tabular_fit_glance(&self.inner, py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.tidy(py, true, 0.95)?;
        dict_to_polars(py, &cols)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.tidy(py, true, 0.95)?;
        dict_to_pandas(py, &cols)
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
            "GamResult(family={:?}, method='{}', edf_total={:.2}, converged={})",
            self.inner.family,
            gam_smoothing_method_str(self.inner.method),
            self.inner.edf_total,
            self.inner.converged
        )
    }
}

const BAM_RESULT_KEYS: &[&str] = &[
    "family",
    "link",
    "method",
    "intercept",
    "smooth_coefs",
    "lambdas",
    "edf_total",
    "edf_per_smooth",
    "edf1_per_smooth",
    "fitted",
    "eta",
    "residuals",
    "deviance",
    "gcv",
    "ubre",
    "scale",
    "reml_score",
    "ml_score",
    "n_obs",
    "n_param",
    "coefficients",
    "param_names",
    "std_errors",
    "vcov_beta",
    "vcov_freq",
    "smooth_tests",
    "converged",
    "iterations",
    "predicted",
    "discrete",
    "chunk_size",
    "n_discrete_bins",
    "qr_r",
];

/// Frozen rich result handle for Big Additive Models (`fit_bam`).
#[pyclass(frozen, mapping, name = "BamResult", module = "statoxide.reg")]
pub(crate) struct PyBamResult {
    inner: BamFit,
}

impl PyReadonlyMapping for PyBamResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(BAM_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = gam_fit_to_dict(py, &self.inner.gam, None)?;
        out.set_item("discrete", self.inner.discrete)?;
        out.set_item("chunk_size", self.inner.chunk_size)?;
        out.set_item("n_discrete_bins", self.inner.n_discrete_bins)?;
        out.set_item("qr_r", mat_to_pyarray2(py, self.inner.qr_r.as_ref())?)?;
        Ok(out)
    }
}

#[pymethods]
impl PyBamResult {
    #[getter]
    fn family(&self) -> String {
        format!("{:?}", self.inner.gam.family)
    }

    #[getter]
    fn link(&self) -> String {
        format!("{:?}", self.inner.gam.link)
    }

    #[getter]
    fn method(&self) -> &'static str {
        gam_smoothing_method_str(self.inner.gam.method)
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.gam.intercept
    }

    #[getter]
    fn smooth_coefs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for c in &self.inner.gam.smooth_coefs {
            out.append(PyArray1::from_slice(py, c))?;
        }
        Ok(out)
    }

    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.lambdas.clone())
    }

    #[getter]
    fn edf_total(&self) -> f64 {
        self.inner.gam.edf_total
    }

    #[getter]
    fn edf_per_smooth<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.edf_per_smooth.clone())
    }

    #[getter]
    fn edf1_per_smooth<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.edf1_per_smooth.clone())
    }

    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.fitted.clone())
    }

    #[getter]
    fn eta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.eta.clone())
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.residuals.clone())
    }

    #[getter]
    fn deviance(&self) -> f64 {
        self.inner.gam.deviance
    }

    #[getter]
    fn gcv(&self) -> f64 {
        self.inner.gam.gcv
    }

    #[getter]
    fn ubre(&self) -> f64 {
        self.inner.gam.ubre
    }

    #[getter]
    fn scale(&self) -> f64 {
        self.inner.gam.scale
    }

    #[getter]
    fn reml_score(&self) -> Option<f64> {
        self.inner.gam.reml_score
    }

    #[getter]
    fn ml_score(&self) -> Option<f64> {
        self.inner.gam.ml_score
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.gam.n_obs
    }

    #[getter]
    fn n_param(&self) -> usize {
        self.inner.gam.n_param
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.coefficients.clone())
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.gam.param_names.clone()
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_f64_to_pyarray1(py, self.inner.gam.std_errors.clone())
    }

    #[getter]
    fn vcov_beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.gam.vcov_beta.as_ref())
    }

    #[getter]
    fn vcov_freq<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.gam.vcov_freq.as_ref())
    }

    #[getter]
    fn smooth_tests<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        smooth_tests_to_pylist(py, self.inner.smooth_tests())
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.gam.converged
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.gam.iterations
    }

    #[getter]
    fn discrete(&self) -> bool {
        self.inner.discrete
    }

    #[getter]
    fn chunk_size(&self) -> usize {
        self.inner.chunk_size
    }

    #[getter]
    fn n_discrete_bins(&self) -> usize {
        self.inner.n_discrete_bins
    }

    #[getter]
    fn qr_r<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.qr_r.as_ref())
    }

    /// Predict response (`response_scale=True`) or linear predictor (`response_scale=False`).
    #[pyo3(signature = (x_smooth = None, *, x_param = None, offset = None, response_scale = true))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_smooth: Option<&Bound<'py, PyAny>>,
        x_param: Option<&Bound<'py, PyAny>>,
        offset: Option<&Bound<'py, PyAny>>,
        response_scale: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xp_holder = match x_param {
            Some(xp) => Some(extract_design_2d(xp)?),
            None => None,
        };
        let xs_mat = match x_smooth {
            Some(xs) => Some(extract_smooth_mat_f64(xs, None)?),
            None => None,
        };
        let off_vec = match offset {
            Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
            None => None,
        };
        let xp_ref = match &xp_holder {
            Some(h) => Some(h.as_mat_ref()?),
            None => None,
        };
        let xs_ref = xs_mat.as_ref().map(Mat::as_ref);
        let inner = &self.inner;
        let pred = py
            .detach(|| inner.predict_spec(xp_ref, xs_ref, off_vec.as_deref(), response_scale))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, pred))
    }

    /// Evaluate per-smooth additive contributions and pointwise Bayesian standard errors.
    fn predict_terms<'py>(
        &self,
        py: Python<'py>,
        x_smooth: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let xs_mat = extract_smooth_mat_f64(x_smooth, None)?;
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_terms(xs_mat.as_ref()))
            .map_err(so_err_to_py)?;
        term_preds_to_pylist(py, preds)
    }

    /// Export BAM parameters as an AutoInfer 2.0 `EstimateVec` aligned to `sample`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> PySummaryTable {
        PySummaryTable::new(self.inner.summary())
    }

    #[pyo3(signature = (*, conf_int = true, level = 0.95))]
    fn tidy<'py>(
        &self,
        py: Python<'py>,
        conf_int: bool,
        level: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        tabular_fit_tidy(&self.inner, py, conf_int, level)
    }

    fn glance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        tabular_fit_glance(&self.inner, py)
    }

    fn to_polars<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.tidy(py, true, 0.95)?;
        dict_to_polars(py, &cols)
    }

    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cols = self.tidy(py, true, 0.95)?;
        dict_to_pandas(py, &cols)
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
            "BamResult(family={:?}, method='{}', discrete={}, edf_total={:.2}, converged={})",
            self.inner.gam.family,
            gam_smoothing_method_str(self.inner.gam.method),
            self.inner.discrete,
            self.inner.gam.edf_total,
            self.inner.gam.converged
        )
    }
}

/// Fit an `mgcv`-grade Generalized Additive Model (GAM) supporting P-spline (`ps`), Thin-Plate
/// (`tp`), Cyclic Cubic (`cc`), Tensor Product (`te`), Tensor Interaction (`ti`), and Adaptive
/// (`ad`) smooths with outer REML/ML/GCV/UBRE smoothness selection.
#[pyfunction]
#[pyo3(signature = (
    x_smooths,
    y,
    family = "gaussian",
    link = None,
    n_basis = 10,
    degree = 3,
    lambdas = None,
    max_iter = 100,
    tol = 1e-8,
    x_new = None,
    link_power = None,
    *,
    smooth_terms = None,
    x_param = None,
    method = None,
    weights = None,
    offset = None,
    include_intercept = true,
    alpha = 0.05,
    param_names = None,
    nb_alpha = 1.0,
    tweedie_power = 1.5,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "preserves 0.8.1 fit_gam positional contract while exposing full mgcv GamSpec options"
)]
fn fit_gam(
    py: Python<'_>,
    x_smooths: Option<&Bound<'_, PyAny>>,
    y: &Bound<'_, PyAny>,
    family: &str,
    link: Option<&str>,
    n_basis: usize,
    degree: usize,
    lambdas: Option<&Bound<'_, PyAny>>,
    max_iter: usize,
    tol: f64,
    x_new: Option<&Bound<'_, PyAny>>,
    link_power: Option<f64>,
    smooth_terms: Option<&Bound<'_, PyAny>>,
    x_param: Option<&Bound<'_, PyAny>>,
    method: Option<&str>,
    weights: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    include_intercept: bool,
    alpha: f64,
    param_names: Option<Vec<String>>,
    nb_alpha: f64,
    tweedie_power: f64,
) -> PyResult<PyGamResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let n_obs = ys.len();
    let fam = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let parsed_link = resolve_glm_link(link, link_power)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };

    let use_legacy = smooth_terms.is_none()
        && x_param.is_none()
        && method.is_none()
        && weights.is_none()
        && offset.is_none()
        && include_intercept
        && param_names.is_none()
        && (alpha - 0.05).abs() <= f64::EPSILON;

    if use_legacy {
        let xs_obj = x_smooths
            .ok_or_else(|| PyValueError::new_err("fit_gam requires `x_smooths` or `x_param`"))?;
        let smooth_vecs = extract_smooth_matrix(xs_obj, Some(n_obs), None)?;
        let x_new_vecs = match x_new {
            Some(xn) => Some(extract_smooth_matrix(xn, None, Some(smooth_vecs.len()))?),
            None => None,
        };
        let mut cb = GamConfig::builder()
            .with_n_basis(n_basis)
            .with_degree(degree)
            .with_max_iter(max_iter)
            .with_tol(tol);
        if let Some(l) = parsed_link {
            cb = cb.with_link(l);
        }
        if let Some(ls) = lams {
            cb = cb.with_lambdas(ls);
        }
        let cfg = cb.build().map_err(so_err_to_py)?;

        let (fit, pred) = py
            .detach(|| -> so_core::SoResult<(GamFit, Option<Vec<f64>>)> {
                let refs: Vec<&[f64]> = smooth_vecs.iter().map(Vec::as_slice).collect();
                let f = GamModel::fit(&refs, ys, fam, &cfg)?;
                let p = match &x_new_vecs {
                    Some(vecs) => {
                        let new_refs: Vec<&[f64]> = vecs.iter().map(Vec::as_slice).collect();
                        Some(f.predict(&new_refs)?)
                    }
                    None => None,
                };
                Ok((f, p))
            })
            .map_err(so_err_to_py)?;

        return Ok(PyGamResult {
            inner: fit,
            predicted: pred,
        });
    }

    let xp_holder = match x_param {
        Some(xp) => Some(extract_design_2d(xp)?),
        None => None,
    };
    let xs_mat = match x_smooths {
        Some(xs) => Some(extract_smooth_mat_f64(xs, Some(n_obs))?),
        None => None,
    };
    let terms = match smooth_terms {
        Some(st) => parse_smooth_terms(st)?,
        None => match &xs_mat {
            Some(m) => (0..m.ncols())
                .map(|j| {
                    SmoothTerm::new(
                        format!("s(x{j})"),
                        SmoothBasis::p_spline(n_basis, degree, 2),
                        vec![j],
                    )
                })
                .collect(),
            None => Vec::new(),
        },
    };
    let w_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let off_vec = match offset {
        Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
        None => None,
    };
    let smooth_method = match method {
        Some(m) => parse_gam_smoothing_method(m)?,
        None => GamSmoothingMethod::Reml,
    };
    let mut sb = GamSpec::builder()
        .with_method(smooth_method)
        .with_include_intercept(include_intercept)
        .with_max_iter(max_iter)
        .with_tol(tol)
        .with_alpha(alpha);
    if let Some(l) = parsed_link {
        sb = sb.with_link(l);
    }
    if let Some(ls) = lams {
        sb = sb.with_lambdas(ls);
    }
    if let Some(pn) = param_names {
        sb = sb.with_param_names(pn);
    }
    let spec = sb.build().map_err(so_err_to_py)?;
    let x_new_mat = match x_new {
        Some(xn) => Some(extract_smooth_mat_f64(xn, None)?),
        None => None,
    };

    let xp_ref = match &xp_holder {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let xs_ref = xs_mat.as_ref().map(Mat::as_ref);

    let (fit, pred) = py
        .detach(|| -> so_core::SoResult<(GamFit, Option<Vec<f64>>)> {
            let f = GamModel::fit_spec(
                xp_ref,
                xs_ref,
                &terms,
                ys,
                fam,
                w_vec.as_deref(),
                off_vec.as_deref(),
                &spec,
            )?;
            let p = match &x_new_mat {
                Some(xn) if f.n_param_external == 0 => {
                    Some(f.predict_spec(None, Some(xn.as_ref()), None, true)?)
                }
                _ => None,
            };
            Ok((f, p))
        })
        .map_err(so_err_to_py)?;

    Ok(PyGamResult {
        inner: fit,
        predicted: pred,
    })
}

/// Fit a Big Additive Model (`BamModel`) via exact streaming chunked QR (`discrete=False`)
/// or Wood et al. (2017) covariate discretization (`discrete=True`).
#[pyfunction]
#[pyo3(signature = (
    x_smooths,
    y,
    *,
    smooth_terms = None,
    x_param = None,
    family = "gaussian",
    link = None,
    link_power = None,
    nb_alpha = 1.0,
    tweedie_power = 1.5,
    method = "reml",
    lambdas = None,
    weights = None,
    offset = None,
    include_intercept = true,
    discrete = false,
    chunk_size = 10_000,
    n_discrete_bins = 1000,
    tensor_marginal_bins = 100,
    n_basis = 10,
    degree = 3,
    max_iter = 100,
    tol = 1e-9,
    alpha = 0.05,
    param_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors mgcv::bam chunked QR and discretization configuration options"
)]
fn fit_bam(
    py: Python<'_>,
    x_smooths: Option<&Bound<'_, PyAny>>,
    y: &Bound<'_, PyAny>,
    smooth_terms: Option<&Bound<'_, PyAny>>,
    x_param: Option<&Bound<'_, PyAny>>,
    family: &str,
    link: Option<&str>,
    link_power: Option<f64>,
    nb_alpha: f64,
    tweedie_power: f64,
    method: &str,
    lambdas: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    include_intercept: bool,
    discrete: bool,
    chunk_size: usize,
    n_discrete_bins: usize,
    tensor_marginal_bins: usize,
    n_basis: usize,
    degree: usize,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    param_names: Option<Vec<String>>,
) -> PyResult<PyBamResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let n_obs = ys.len();
    let fam = parse_glm_family(family, nb_alpha, tweedie_power)?;
    let parsed_link = resolve_glm_link(link, link_power)?;
    let smooth_method = parse_gam_smoothing_method(method)?;
    let xp_holder = match x_param {
        Some(xp) => Some(extract_design_2d(xp)?),
        None => None,
    };
    let xs_mat = match x_smooths {
        Some(xs) => Some(extract_smooth_mat_f64(xs, Some(n_obs))?),
        None => None,
    };
    let terms = match smooth_terms {
        Some(st) => parse_smooth_terms(st)?,
        None => match &xs_mat {
            Some(m) => (0..m.ncols())
                .map(|j| {
                    SmoothTerm::new(
                        format!("s(x{j})"),
                        SmoothBasis::p_spline(n_basis, degree, 2),
                        vec![j],
                    )
                })
                .collect(),
            None => Vec::new(),
        },
    };
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let w_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let off_vec = match offset {
        Some(o) => Some(Array1F64::extract(o)?.as_slice()?.to_vec()),
        None => None,
    };

    let mut bb = BamConfig::builder()
        .with_method(smooth_method)
        .with_include_intercept(include_intercept)
        .with_max_iter(max_iter)
        .with_tol(tol)
        .with_alpha(alpha)
        .with_chunk_size(chunk_size)
        .with_discrete(discrete)
        .with_n_discrete_bins(n_discrete_bins)
        .with_tensor_marginal_bins(tensor_marginal_bins);
    if let Some(l) = parsed_link {
        bb = bb.with_link(l);
    }
    if let Some(ls) = lams {
        bb = bb.with_lambdas(ls);
    }
    if let Some(pn) = param_names {
        bb = bb.with_param_names(pn);
    }
    let cfg = bb.build().map_err(so_err_to_py)?;

    let xp_ref = match &xp_holder {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let xs_ref = xs_mat.as_ref().map(Mat::as_ref);

    let fit = py
        .detach(|| {
            BamModel::fit_spec(
                xp_ref,
                xs_ref,
                &terms,
                ys,
                fam,
                w_vec.as_deref(),
                off_vec.as_deref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyBamResult { inner: fit })
}

/// Parse an additive GAM formula string supporting `s`, `ps`, `tp`, `cc`, `te`, `ti`, and `ad`.
#[pyfunction]
fn parse_gam_formula(py: Python<'_>, formula: &str) -> PyResult<PyGamFormulaResult> {
    let parsed = core_parse_gam_formula(formula).map_err(so_err_to_py)?;
    let smooths_list = PyList::empty(py);
    for s in &parsed.smooths {
        let sd = PyDict::new(py);
        sd.set_item("label", &s.label)?;
        sd.set_item("vars", s.vars.clone())?;
        sd.set_item("basis", smooth_basis_to_pydict(py, &s.basis)?)?;
        smooths_list.append(sd)?;
    }
    let out = PyDict::new(py);
    out.set_item("response", parsed.response)?;
    out.set_item("has_intercept", parsed.has_intercept)?;
    out.set_item("parametric_vars", parsed.parametric_vars)?;
    out.set_item("smooths", smooths_list)?;
    Ok(PyGamFormulaResult::from_dict(out))
}

// ============================================================================
// 8. Wave 2 Extended Regression Models & Diagnostics (14 unbound + 3 Tier-B)
// ============================================================================

/// Fit two-part Hurdle count regression (`poisson` or `negbin`), with `x_zero` defaulting to `x_count`.
#[pyfunction]
#[pyo3(signature = (x_count, y, x_zero = None, kind = "poisson", ridge = 0.0, x_new = None, x_zero_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches two-part hurdle count/zero-stage estimation and prediction surface"
)]
fn fit_hurdle(
    py: Python<'_>,
    x_count: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x_zero: Option<&Bound<'_, PyAny>>,
    kind: &str,
    ridge: f64,
    x_new: Option<&Bound<'_, PyAny>>,
    x_zero_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyCountModelResult> {
    let xch = Array2F64::extract(x_count)?;
    let xzh = match x_zero {
        Some(xz) => Some(Array2F64::extract(xz)?),
        None => None,
    };
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xznh = match x_zero_new {
        Some(xzn) => Some(Array2F64::extract(xzn)?),
        None => None,
    };
    let xcref = xch.as_mat_ref()?;
    let xzref = match &xzh {
        Some(h) => h.as_mat_ref()?,
        None => xcref,
    };
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let xznref = match &xznh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let hkind = parse_hurdle_kind(kind)?;
    let cfg = DiscreteConfig {
        ridge,
        ..DiscreteConfig::default()
    };
    let (fit, pred_mean) = py
        .detach(
            || -> so_core::SoResult<(so_reg::HurdleFit, Option<Vec<f64>>)> {
                let f = HurdleModel::fit(xcref, xzref, ys, hkind, &cfg)?;
                let pm = match xnref {
                    Some(xnc) => Some(f.predict_mean(xnc, xznref.unwrap_or(xnc))?),
                    None => None,
                };
                Ok((f, pm))
            },
        )
        .map_err(so_err_to_py)?;
    let kind_str = match fit.kind {
        HurdleKind::Poisson => "poisson",
        HurdleKind::NegBin => "negbin",
    };
    let out = PyDict::new(py);
    out.set_item("kind", kind_str)?;
    out.set_item(
        "zero_stage",
        binary_choice_to_dict(
            py,
            BinaryChoiceOutputs {
                fit: fit.zero_stage,
                ame: None,
                mem: None,
                pred_proba: None,
            },
        )?,
    )?;
    out.set_item("count_coefs", vec_f64_to_pyarray1(py, fit.count_coefs))?;
    out.set_item(
        "count_std_errors",
        vec_f64_to_pyarray1(py, fit.count_std_errors),
    )?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("converged", fit.converged)?;
    match pred_mean {
        Some(p) => out.set_item("predicted_mean", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_mean", py.None())?,
    }
    Ok(PyCountModelResult::from_dict(out))
}

/// Fit 1D Nadaraya-Watson or Local Linear kernel regression with exact LOO-CV bandwidth selection.
#[pyfunction]
#[pyo3(signature = (x, y, x_eval = None, kind = "local_linear", kernel = "gaussian", bandwidth = None))]
fn fit_kernel_reg(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    x_eval: Option<&Bound<'_, PyAny>>,
    kind: &str,
    kernel: &str,
    bandwidth: Option<f64>,
) -> PyResult<PyNonparametricRegResult> {
    let xh = Array1F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xeh = match x_eval {
        Some(xe) => Some(Array1F64::extract(xe)?),
        None => None,
    };
    let xs = xh.as_slice()?;
    let ys = yh.as_slice()?;
    let xes = match &xeh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let kkind = parse_kernel_reg_kind(kind)?;
    let skernel = parse_smooth_kernel(kernel)?;
    let (fit, pred) = py
        .detach(
            || -> so_core::SoResult<(so_reg::KernelRegFit, Option<Vec<f64>>)> {
                let f = KernelReg::fit(xs, ys, kkind, skernel, bandwidth)?;
                let p = match xes {
                    Some(g) => Some(f.predict(g)?),
                    None => None,
                };
                Ok((f, p))
            },
        )
        .map_err(so_err_to_py)?;
    let kind_str = match fit.kind {
        KernelRegKind::NadarayaWatson => "nadaraya_watson",
        KernelRegKind::LocalLinear => "local_linear",
    };
    let kernel_str = match fit.kernel {
        SmoothKernel::Gaussian => "gaussian",
        SmoothKernel::Epanechnikov => "epanechnikov",
        SmoothKernel::Tricube => "tricube",
    };
    let out = PyDict::new(py);
    out.set_item("kind", kind_str)?;
    out.set_item("kernel", kernel_str)?;
    out.set_item("bandwidth", fit.bandwidth)?;
    out.set_item("loocv_mse", fit.loocv_mse)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    match pred {
        Some(p) => out.set_item("predicted", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(PyNonparametricRegResult::from_dict(out))
}

/// Fit equality-constrained Restricted Least Squares (`min ||y - X b||^2` s.t. `R b = q`).
#[pyfunction]
fn fit_restricted_ls(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    r_mat: &Bound<'_, PyAny>,
    q_vec: &Bound<'_, PyAny>,
) -> PyResult<PyRestrictedLsResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let rm = extract_constraint_matrix(r_mat)?;
    let qv = extract_vec_or_scalar(q_vec)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| RestrictedLsModel::fit(xref, ys, rm.as_ref(), &qv))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item(
        "lagrange_multipliers",
        vec_f64_to_pyarray1(py, fit.lagrange_multipliers),
    )?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("t_values", vec_f64_to_pyarray1(py, fit.t_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item("rss", fit.rss)?;
    out.set_item("sigma", fit.sigma)?;
    out.set_item("df_resid", fit.df_resid)?;
    out.set_item(
        "restriction_test",
        hypothesis_test_to_dict(py, fit.restriction_test)?,
    )?;
    Ok(PyRestrictedLsResult::from_dict(out))
}

/// Fit sliding-window Ordinary Least Squares across contiguous windows of length `window`.
#[pyfunction]
#[pyo3(signature = (x, y, window, weights = None, missing = "raise", min_n_obs = None))]
fn fit_rolling_ols(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    window: usize,
    weights: Option<&Bound<'_, PyAny>>,
    missing: &str,
    min_n_obs: Option<usize>,
) -> PyResult<PyDynamicOlsResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = RollingOlsConfig {
        missing_policy: parse_missing_policy(missing)?,
        weights: weights_vec,
        min_n_obs,
    };
    let res = py
        .detach(|| RollingOls::fit_with_config(xref, ys, window, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("params", mat_to_pyarray2(py, res.params.as_ref())?)?;
    out.set_item("std_errors", mat_to_pyarray2(py, res.std_errors.as_ref())?)?;
    out.set_item("r_squared", vec_f64_to_pyarray1(py, res.r_squared))?;
    out.set_item("sigma", vec_f64_to_pyarray1(py, res.sigma))?;
    out.set_item("rank", vec_usize_to_pyarray1(py, res.rank)?)?;
    out.set_item("n_obs", vec_usize_to_pyarray1(py, res.n_obs)?)?;
    out.set_item("window", res.window)?;
    Ok(PyDynamicOlsResult::from_dict(out))
}

/// Fit expanding-window Recursive Least Squares (RLS) with Brown-Durbin-Evans CUSUM / CUSUM-SQ tests.
#[pyfunction]
fn fit_recursive_ls(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyDynamicOlsResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| RecursiveLs::fit(xref, ys))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("start_index", res.start_index)?;
    out.set_item("params", mat_to_pyarray2(py, res.params.as_ref())?)?;
    out.set_item(
        "recursive_residuals",
        vec_f64_to_pyarray1(py, res.recursive_residuals),
    )?;
    out.set_item("cusum", vec_f64_to_pyarray1(py, res.cusum))?;
    out.set_item(
        "cusum_upper_5pct",
        vec_f64_to_pyarray1(py, res.cusum_upper_5pct),
    )?;
    out.set_item(
        "cusum_lower_5pct",
        vec_f64_to_pyarray1(py, res.cusum_lower_5pct),
    )?;
    out.set_item("cusum_squares", vec_f64_to_pyarray1(py, res.cusum_squares))?;
    out.set_item("cusum_rejects_5pct", res.cusum_rejects_5pct)?;
    Ok(PyDynamicOlsResult::from_dict(out))
}

/// Fit L1/L2 ElasticNet-penalized logistic regression via proximal Newton-IRLS + weighted CD.
#[pyfunction]
#[pyo3(signature = (x, y, lam, alpha = 1.0, fit_intercept = true, max_iter = 100, tol = 1e-8, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches penalized logistic regression configuration and prediction surface"
)]
fn fit_penalized_logit(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lam: f64,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyElasticNetResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = PenalizedLogitConfig {
        lambda: lam,
        alpha,
        fit_intercept,
        max_iter,
        tol,
    };
    let (fit, pred_proba) = py
        .detach(
            || -> so_core::SoResult<(so_reg::PenalizedLogitFit, Option<Vec<f64>>)> {
                let f = PenalizedLogitModel::fit(xref, ys, &cfg)?;
                let pp = match xnref {
                    Some(xn) => Some(f.predict_proba(xn)?),
                    None => None,
                };
                Ok((f, pp))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("intercept", fit.intercept)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("lam", fit.lambda)?;
    out.set_item("alpha", fit.alpha)?;
    out.set_item("objective", fit.objective)?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    match pred_proba {
        Some(p) => out.set_item("predicted_proba", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_proba", py.None())?,
    }
    Ok(PyElasticNetResult::from_dict(out))
}

/// Fit SVD closed-form Ridge regression at fixed penalty `lam >= 0` with analytic GCV and LOOCV,
/// or active-set non-negative Ridge when `non_negative=True`.
#[pyfunction]
#[pyo3(signature = (x, y, lam, fit_intercept = true, x_new = None, non_negative = false))]
fn fit_ridge(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lam: f64,
    fit_intercept: bool,
    x_new: Option<&Bound<'_, PyAny>>,
    non_negative: bool,
) -> PyResult<PyRidgeResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let (fit, pred) = py
        .detach(
            || -> so_core::SoResult<(so_reg::RidgeFit, Option<Vec<f64>>)> {
                let f = if non_negative {
                    RidgeModel::fit_non_negative(xref, ys, lam, fit_intercept)?
                } else {
                    RidgeModel::fit(xref, ys, lam, fit_intercept)?
                };
                let p = match xnref {
                    Some(xn) => Some(f.predict(xn)?),
                    None => None,
                };
                Ok((f, p))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("intercept", fit.intercept)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("lam", fit.lambda)?;
    out.set_item("effective_df", fit.effective_df)?;
    out.set_item("gcv", fit.gcv)?;
    out.set_item("loocv", fit.loocv)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    match pred {
        Some(p) => out.set_item("predicted", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(PyRidgeResult::from_dict(out))
}

/// Fit ElasticNet / Lasso coordinate descent at a single penalty `lam >= 0`.
#[pyfunction]
#[pyo3(signature = (x, y, lam, alpha = 1.0, fit_intercept = true, non_negative = false, tol = 1e-10, max_iter = 10_000, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches single-lambda ElasticNet coordinate-descent and prediction surface"
)]
fn fit_elastic_net(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lam: f64,
    alpha: f64,
    fit_intercept: bool,
    non_negative: bool,
    tol: f64,
    max_iter: usize,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyElasticNetResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        non_negative,
        max_iter,
        tol,
        penalty_factors: None,
    };
    let (fit, pred) = py
        .detach(
            || -> so_core::SoResult<(so_optim::ElasticNetResult, Option<Vec<f64>>)> {
                let f = ElasticNetModel::fit(xref, ys, lam, &cfg)?;
                let p = match xnref {
                    Some(xn) => Some(ElasticNetModel::predict(&f, xn)?),
                    None => None,
                };
                Ok((f, p))
            },
        )
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("intercept", fit.intercept)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coef))?;
    out.set_item("lam", fit.lambda)?;
    out.set_item("objective", fit.objective)?;
    out.set_item("max_kkt_violation", fit.max_kkt_violation)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    match pred {
        Some(p) => out.set_item("predicted", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted", py.None())?,
    }
    Ok(PyElasticNetResult::from_dict(out))
}

/// Fit a warm-started ElasticNet / Lasso regularization path across `lambdas` via active-set
/// coordinate descent with Tibshirani sequential strong rules and $O(p^2)$ Gram acceleration.
///
/// When `lambdas` is `None`, generates a descending log-spaced grid of length `n_lambdas`
/// starting at $\lambda_{\max}$.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambdas = None,
    alpha = 1.0,
    fit_intercept = true,
    non_negative = false,
    weights = None,
    penalty_factors = None,
    n_lambdas = 100,
    tol = 1e-10,
    max_iter = 10_000,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches warm-started ElasticNet regularization path configuration surface"
)]
fn fit_elastic_net_path(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lambdas: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    fit_intercept: bool,
    non_negative: bool,
    weights: Option<&Bound<'_, PyAny>>,
    penalty_factors: Option<&Bound<'_, PyAny>>,
    n_lambdas: usize,
    tol: f64,
    max_iter: usize,
) -> PyResult<PyElasticNetResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lh = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?),
        None => None,
    };
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let pf_vec = match penalty_factors {
        Some(pf) => Some(Array1F64::extract(pf)?.as_slice()?.to_vec()),
        None => None,
    };
    if lh.is_none() && n_lambdas == 0 {
        return Err(PyValueError::new_err(
            "fit_elastic_net_path: `n_lambdas` must be at least 1 when `lambdas` is None",
        ));
    }
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ls = match &lh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let ws = match &wh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cfg = CoordinateDescentConfig {
        alpha,
        fit_intercept,
        non_negative,
        max_iter,
        tol,
        penalty_factors: pf_vec,
    };
    let path = py
        .detach(|| -> so_core::SoResult<so_optim::ElasticNetPathResult> {
            let auto_lams: Vec<f64>;
            let lam_slice: &[f64] = match ls {
                Some(s) => s,
                None => {
                    let lam_max = so_optim::compute_lambda_max(xref, ys, ws, &cfg)?.max(1e-8);
                    let min_ratio = if xref.nrows() < xref.ncols() {
                        1e-2
                    } else {
                        1e-4
                    };
                    auto_lams = so_optim::log_lambda_grid(lam_max * min_ratio, lam_max, n_lambdas)?;
                    &auto_lams
                }
            };
            so_optim::solve_elastic_net_path(xref, ys, ws, lam_slice, &cfg)
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("lambdas", vec_f64_to_pyarray1(py, path.lambdas))?;
    out.set_item("intercepts", vec_f64_to_pyarray1(py, path.intercepts))?;
    out.set_item("coefficients", vec_vec_f64_to_pyarray2(py, &path.coefs)?)?;
    out.set_item("objectives", vec_f64_to_pyarray1(py, path.objectives))?;
    out.set_item(
        "max_kkt_violations",
        vec_f64_to_pyarray1(py, path.max_kkt_violations),
    )?;
    out.set_item("iterations", vec_usize_to_pyarray1(py, path.iterations)?)?;
    out.set_item("converged", vec_bool_to_pyarray1(py, path.converged))?;
    Ok(PyElasticNetResult::from_dict(out))
}

/// Solve Ridge regression directly from $p \times p$ sufficient statistics `(xtx, xty, n)`
/// with optional `(x_mean, y_mean)` intercept recovery and non-negativity constraint.
#[pyfunction]
#[pyo3(signature = (xtx, xty, n, lam, x_mean = None, y_mean = None, non_negative = false))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GramSufficientStats + lambda + non_negative Ridge Gram solver surface"
)]
fn solve_ridge_gram(
    py: Python<'_>,
    xtx: &Bound<'_, PyAny>,
    xty: &Bound<'_, PyAny>,
    n: usize,
    lam: f64,
    x_mean: Option<&Bound<'_, PyAny>>,
    y_mean: Option<f64>,
    non_negative: bool,
) -> PyResult<PyRidgeResult> {
    let xtx_h = Array2F64::extract(xtx)?;
    let xty_h = Array1F64::extract(xty)?;
    let xm_h = match x_mean {
        Some(xm) => Some(Array1F64::extract(xm)?),
        None => None,
    };
    let xtx_ref = xtx_h.as_mat_ref()?;
    let xty_s = xty_h.as_slice()?;
    let xm_s = match &xm_h {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let fit = py
        .detach(|| {
            let gram = GramSufficientStats {
                xtx: xtx_ref,
                xty: xty_s,
                n,
                x_mean: xm_s,
                y_mean,
            };
            so_reg::solve_ridge_gram(&gram, lam, non_negative)
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("intercept", fit.intercept)?;
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("lam", fit.lambda)?;
    out.set_item("effective_df", fit.effective_df)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("iterations", fit.iterations)?;
    Ok(PyRidgeResult::from_dict(out))
}

/// Solve a Ridge regression regularization path across `lambdas` directly from $p \times p$
/// sufficient statistics `(xtx, xty, n)` using a single $O(p^3)$ PSD validation / EVD.
#[pyfunction]
#[pyo3(signature = (xtx, xty, n, lambdas, x_mean = None, y_mean = None, non_negative = false))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GramSufficientStats + lambdas + non_negative Ridge Gram path solver surface"
)]
fn solve_ridge_gram_path(
    py: Python<'_>,
    xtx: &Bound<'_, PyAny>,
    xty: &Bound<'_, PyAny>,
    n: usize,
    lambdas: &Bound<'_, PyAny>,
    x_mean: Option<&Bound<'_, PyAny>>,
    y_mean: Option<f64>,
    non_negative: bool,
) -> PyResult<PyRidgeResult> {
    let xtx_h = Array2F64::extract(xtx)?;
    let xty_h = Array1F64::extract(xty)?;
    let lam_h = Array1F64::extract(lambdas)?;
    let xm_h = match x_mean {
        Some(xm) => Some(Array1F64::extract(xm)?),
        None => None,
    };
    let xtx_ref = xtx_h.as_mat_ref()?;
    let xty_s = xty_h.as_slice()?;
    let lam_s = lam_h.as_slice()?;
    let xm_s = match &xm_h {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let fits = py
        .detach(|| {
            let gram = GramSufficientStats {
                xtx: xtx_ref,
                xty: xty_s,
                n,
                x_mean: xm_s,
                y_mean,
            };
            so_reg::solve_ridge_gram_path(&gram, lam_s, non_negative)
        })
        .map_err(so_err_to_py)?;
    let m = fits.len();
    let mut out_lambdas = Vec::with_capacity(m);
    let mut out_intercepts = Vec::with_capacity(m);
    let mut out_coefs = Vec::with_capacity(m);
    let mut out_dfs = Vec::with_capacity(m);
    let mut out_converged = Vec::with_capacity(m);
    let mut out_iterations = Vec::with_capacity(m);
    for fit in fits {
        out_lambdas.push(fit.lambda);
        out_intercepts.push(fit.intercept);
        out_coefs.push(fit.coefficients);
        out_dfs.push(fit.effective_df);
        out_converged.push(fit.converged);
        out_iterations.push(fit.iterations);
    }
    let out = PyDict::new(py);
    out.set_item("lambdas", vec_f64_to_pyarray1(py, out_lambdas))?;
    out.set_item("intercepts", vec_f64_to_pyarray1(py, out_intercepts))?;
    out.set_item("coefficients", vec_vec_f64_to_pyarray2(py, &out_coefs)?)?;
    out.set_item("effective_dfs", vec_f64_to_pyarray1(py, out_dfs))?;
    out.set_item("converged", vec_bool_to_pyarray1(py, out_converged))?;
    out.set_item("iterations", vec_usize_to_pyarray1(py, out_iterations)?)?;
    Ok(PyRidgeResult::from_dict(out))
}

/// Fit Linear Quantile Regression simultaneously across multiple quantile levels `taus`.
#[pyfunction]
#[pyo3(signature = (x, y, taus, se_method = "powell", n_boot = 200, seed = 42, tol = 1e-10, max_iter = 200, col_names = None, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches multi-quantile regression LP + SE estimation and prediction surface"
)]
fn fit_quantreg_multi<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    taus: &Bound<'py, PyAny>,
    se_method: &str,
    n_boot: usize,
    seed: u64,
    tol: f64,
    max_iter: usize,
    col_names: Option<Vec<String>>,
    x_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let th = Array1F64::extract(taus)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ts = th.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = QuantRegConfig {
        se_method: parse_quantreg_se_method(se_method, n_boot, seed)?,
        ipm: IpmConfig {
            max_iter,
            tol,
            ..IpmConfig::default()
        },
        alpha: 0.05,
    };
    let results = py
        .detach(
            || -> so_core::SoResult<Vec<(QuantRegFit, Option<Vec<f64>>)>> {
                let fits = QuantRegModel::fit_multi(xref, ys, ts, &cfg, col_names.as_deref())?;
                let mut pairs = Vec::with_capacity(fits.len());
                for f in fits {
                    let p = match xnref {
                        Some(xn) => Some(f.predict(xn)?),
                        None => None,
                    };
                    pairs.push((f, p));
                }
                Ok(pairs)
            },
        )
        .map_err(so_err_to_py)?;
    let list = PyList::empty(py);
    for (fit, pred) in results {
        let handle = PyQuantRegResult::from_dict(quantreg_fit_to_dict(py, fit, pred)?);
        list.append(Py::new(py, handle)?)?;
    }
    Ok(list)
}

/// Chow (1960) structural break F-test comparing pooled vs split regressions at `split_idx`.
#[pyfunction]
fn chow_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    split_idx: usize,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::chow_test(xref, ys, split_idx))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Goldfeld-Quandt (1965) two-regime variance-ratio F-test for heteroskedasticity.
#[pyfunction]
#[pyo3(signature = (x, y, split_frac = 0.5))]
fn goldfeld_quandt_test(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    split_frac: f64,
) -> PyResult<PyHypothesisTestResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| so_reg::goldfeld_quandt_test(xref, ys, split_frac))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Likelihood Ratio chi-squared test `LR = 2 * (ll_full - ll_restricted) ~ chi2(df_diff)`.
#[pyfunction]
fn likelihood_ratio_test(
    py: Python<'_>,
    ll_full: f64,
    ll_restricted: f64,
    df_diff: f64,
) -> PyResult<PyHypothesisTestResult> {
    let res = py
        .detach(|| so_reg::likelihood_ratio_test(ll_full, ll_restricted, df_diff))
        .map_err(so_err_to_py)?;
    Ok(PyHypothesisTestResult::new(res))
}

/// Multivariate Delta-method nonlinear parameter inference.
///
/// Supports both:
/// - `delta_method(params, vcov, g_fn_or_vals, grad_fn_or_jac, alpha=0.05)`
/// - `delta_method(estimate, vcov, grad_vec_or_jac, alpha=0.05)` (when `grad_or_fn` is `None`).
#[pyfunction]
#[pyo3(signature = (params, vcov, g_or_fn, grad_or_fn = None, alpha = 0.05))]
fn delta_method(
    py: Python<'_>,
    params: &Bound<'_, PyAny>,
    vcov: &Bound<'_, PyAny>,
    g_or_fn: &Bound<'_, PyAny>,
    grad_or_fn: Option<&Bound<'_, PyAny>>,
    alpha: f64,
) -> PyResult<PyDeltaMethodResult> {
    let vh = Array2F64::extract(vcov)?;
    let vref = vh.as_mat_ref()?;
    let p = vref.nrows();

    fn extract_jac(obj: &Bound<'_, PyAny>) -> PyResult<Mat<f64>> {
        if let Ok(m) = Array2F64::extract(obj) {
            return Ok(m.as_mat_ref()?.to_owned_mat());
        }
        if let Ok(v) = Array1F64::extract(obj) {
            let s = v.as_slice()?;
            return Ok(Mat::from_fn(1, s.len(), |_, j| s[j]));
        }
        if let Ok(s) = obj.extract::<f64>() {
            return Ok(Mat::from_fn(1, 1, |_, _| s));
        }
        Err(PyTypeError::new_err(
            "delta_method Jacobian must be a scalar, 1D gradient vector, or 2D (m, p) matrix",
        ))
    }

    let (params_vec, g_vals, jac_mat) = match grad_or_fn {
        Some(grad_obj) => {
            let pv = extract_vec_or_scalar(params)?;
            let params_py = vec_f64_to_pyarray1(py, pv.clone());
            let gv = if g_or_fn.is_callable() {
                extract_vec_or_scalar(&g_or_fn.call1((&params_py,))?)?
            } else {
                extract_vec_or_scalar(g_or_fn)?
            };
            let jm = if grad_obj.is_callable() {
                extract_jac(&grad_obj.call1((&params_py,))?)?
            } else {
                extract_jac(grad_obj)?
            };
            (pv, gv, jm)
        }
        None => {
            if g_or_fn.is_callable() {
                return Err(PyValueError::new_err(
                    "delta_method requires `grad_or_fn` (Jacobian callable or array) when `g_or_fn` is callable",
                ));
            }
            let gv = extract_vec_or_scalar(params)?;
            let jm = extract_jac(g_or_fn)?;
            (vec![0.0_f64; p], gv, jm)
        }
    };

    let res = py
        .detach(|| {
            so_reg::delta_method(
                &params_vec,
                vref,
                |_| Ok(g_vals.clone()),
                |_| Ok(jac_mat.clone()),
                alpha,
            )
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimates", vec_f64_to_pyarray1(py, res.estimates))?;
    out.set_item("vcov", mat_to_pyarray2(py, res.vcov.as_ref())?)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, res.std_errors))?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, res.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, res.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &res.conf_int)?)?;
    Ok(PyDeltaMethodResult::from_dict(out))
}

/// Compute unified sandwich covariance matrix (`homoskedastic`, `hc0`..`hc4`, `hac`, `clustered`,
/// `driscoll_kraay`, `bootstrap`) from design matrix `x` and residuals `resid`.
#[pyfunction]
#[pyo3(signature = (x, resid, vcov_kind = "hc3", clusters = None, time_ids = None, hac_lags = None, hac_kernel = "bartlett", small_sample_correction = None, clip_psd = true, weights = None, n_boot = 500, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches unified sandwich/HC/HAC/cluster/Driscoll-Kraay covariance surface"
)]
fn compute_sandwich_vcov<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    resid: &Bound<'py, PyAny>,
    vcov_kind: &str,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    n_boot: usize,
    seed: u64,
) -> PyResult<Py<PyAny>> {
    let xh = Array2F64::extract(x)?;
    let rh = Array1F64::extract(resid)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let rs = rh.as_slice()?;
    let ws = match &wh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = count_first_way_groups(cluster_ways.as_deref());
    let kernel = parse_hac_kernel(hac_kernel)?;
    let kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        n_boot,
        seed,
    )?;

    let vcov = py
        .detach(|| -> so_core::SoResult<Mat<f64>> {
            let cluster = if matches!(kind, VcovKind::Clustered { .. }) {
                let ways = cluster_ways.as_deref().ok_or_else(|| {
                    so_core::SoError::InvalidInput(
                        "vcov_kind='clustered' requires `clusters` array(s)".to_owned(),
                    )
                })?;
                if ways.len() == 1 {
                    Some(ClusterSpec::OneWay(&ways[0]))
                } else {
                    let ways_refs: Vec<&[usize]> = ways.iter().map(Vec::as_slice).collect();
                    Some(ClusterSpec::MultiWay(ways_refs))
                }
            } else if matches!(kind, VcovKind::DriscollKraay { .. }) {
                let t = tids.as_deref().ok_or_else(|| {
                    so_core::SoError::InvalidInput(
                        "vcov_kind='driscoll_kraay' requires `time_ids` array".to_owned(),
                    )
                })?;
                Some(ClusterSpec::DriscollKraay {
                    time_ids: t,
                    lags: hac_lags,
                })
            } else {
                None
            };
            so_reg::compute_linear_sandwich_vcov(xref, rs, ws, kind, cluster, clip_psd)
        })
        .map_err(so_err_to_py)?;
    Ok(mat_to_pyarray2(py, vcov.as_ref())?.into_any().unbind())
}

/// Compute a generalized sandwich covariance matrix $V = B M B^\top$ directly from an
/// inverse-information bread matrix `bread` ($p \times p$) and observation-level score
/// matrix `scores` ($n \times p$) via `so_reg::compute_sandwich_vcov`.
#[pyfunction]
#[pyo3(signature = (
    bread,
    scores,
    vcov_kind = "hc0",
    df_resid = None,
    hat_diag = None,
    sigma2 = None,
    clusters = None,
    time_ids = None,
    hac_lags = None,
    hac_kernel = "bartlett",
    small_sample_correction = None,
    clip_psd = true,
    weights = None,
    n_boot = 500,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full VcovRequest generalized sandwich covariance surface"
)]
fn compute_sandwich_vcov_from_scores<'py>(
    py: Python<'py>,
    bread: &Bound<'py, PyAny>,
    scores: &Bound<'py, PyAny>,
    vcov_kind: &str,
    df_resid: Option<f64>,
    hat_diag: Option<&Bound<'py, PyAny>>,
    sigma2: Option<f64>,
    clusters: Option<&Bound<'py, PyAny>>,
    time_ids: Option<&Bound<'py, PyAny>>,
    hac_lags: Option<usize>,
    hac_kernel: &str,
    small_sample_correction: Option<bool>,
    clip_psd: bool,
    weights: Option<&Bound<'py, PyAny>>,
    n_boot: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let bh = Array2F64::extract(bread)?;
    let sh = Array2F64::extract(scores)?;
    let hh = match hat_diag {
        Some(h) => Some(Array1F64::extract(h)?),
        None => None,
    };
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let bref = bh.as_mat_ref()?;
    let sref = sh.as_mat_ref()?;
    let hs = match &hh {
        Some(h) => Some(h.as_slice()?),
        None => None,
    };
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cluster_ways = match clusters {
        Some(c) => Some(extract_cluster_ways(c)?),
        None => None,
    };
    let tids = match time_ids {
        Some(t) => Some(extract_usize_vec(t)?),
        None => None,
    };
    let n_groups = count_first_way_groups(cluster_ways.as_deref());
    let kernel = parse_hac_kernel(hac_kernel)?;
    let kind = parse_vcov_kind(
        vcov_kind,
        kernel,
        hac_lags,
        n_groups,
        small_sample_correction,
        n_boot,
        seed,
    )?;
    let eff_df_resid = df_resid.unwrap_or_else(|| sref.nrows().saturating_sub(bref.nrows()) as f64);

    let vcov = py
        .detach(|| -> so_core::SoResult<Mat<f64>> {
            let mut req = VcovRequest::new(kind, eff_df_resid).with_clip_psd(clip_psd);
            if let Some(h) = hs {
                req = req.with_hat_diag(h);
            }
            if let Some(w) = ws {
                req = req.with_weights(w);
            }
            if let Some(s2) = sigma2 {
                req = req.with_sigma2(s2);
            }
            if matches!(kind, VcovKind::Clustered { .. }) {
                let ways = cluster_ways.as_deref().ok_or_else(|| {
                    so_core::SoError::InvalidInput(
                        "vcov_kind='clustered' requires `clusters` array(s)".to_owned(),
                    )
                })?;
                if ways.len() == 1 {
                    req = req.with_cluster(ClusterSpec::OneWay(&ways[0]));
                } else {
                    let ways_refs: Vec<&[usize]> = ways.iter().map(Vec::as_slice).collect();
                    req = req.with_cluster(ClusterSpec::MultiWay(ways_refs));
                }
            } else if matches!(kind, VcovKind::DriscollKraay { .. }) {
                let t = tids.as_deref().ok_or_else(|| {
                    so_core::SoError::InvalidInput(
                        "vcov_kind='driscoll_kraay' requires `time_ids` array".to_owned(),
                    )
                })?;
                req = req.with_cluster(ClusterSpec::DriscollKraay {
                    time_ids: t,
                    lags: hac_lags,
                });
            }
            so_reg::compute_sandwich_vcov(bref, sref, &req)
        })
        .map_err(so_err_to_py)?;
    mat_to_pyarray2(py, vcov.as_ref())
}

/// Exact Belsley-Kuh-Welsch influence diagnostics (`dfbetas`, `covratio`, internal/external
/// studentized residuals, Cook's distance, DFFITS, leverage diagonal) for OLS or weighted OLS/WLS.
#[pyfunction]
#[pyo3(signature = (x, y, weights = None, weight_type = None))]
fn ols_influence_diagnostics(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
    weight_type: Option<&str>,
) -> PyResult<PyInfluenceDiagnosticsResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let weights_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let typed_weights = parse_typed_weights(weights_vec, weight_type)?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    struct InfluenceOutputs {
        fit: LinearFit,
        dfbetas_mat: Mat<f64>,
        covratio_vec: Vec<f64>,
        internal_stud: Vec<f64>,
    }
    let res = py
        .detach(|| -> so_core::SoResult<InfluenceOutputs> {
            let hc1_req = VcovRequest::new(VcovKind::HC1, 0.0);
            let vcov_req = match typed_weights.kind() {
                WeightKind::Sampling => Some(&hc1_req),
                WeightKind::Uniform | WeightKind::Frequency | WeightKind::Analytic => None,
            };
            let fit = OlsModel::fit_with_options(
                xref,
                ys,
                &typed_weights,
                MissingPolicy::Raise,
                vcov_req,
                None,
            )?;
            let dfbetas_mat = so_reg::dfbetas(xref, &fit)?;
            let covratio_vec = so_reg::covratio(&fit)?;
            let internal_stud = so_reg::internally_studentized_residuals(&fit)?;
            Ok(InfluenceOutputs {
                fit,
                dfbetas_mat,
                covratio_vec,
                internal_stud,
            })
        })
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("dfbetas", mat_to_pyarray2(py, res.dfbetas_mat.as_ref())?)?;
    out.set_item("covratio", vec_f64_to_pyarray1(py, res.covratio_vec))?;
    out.set_item(
        "internally_studentized_residuals",
        vec_f64_to_pyarray1(py, res.internal_stud),
    )?;
    out.set_item(
        "studentized_residuals",
        vec_f64_to_pyarray1(py, res.fit.studentized_residuals),
    )?;
    out.set_item(
        "cooks_distance",
        vec_f64_to_pyarray1(py, res.fit.cooks_distance),
    )?;
    out.set_item("dffits", vec_f64_to_pyarray1(py, res.fit.dffits))?;
    out.set_item("hat_diag", vec_f64_to_pyarray1(py, res.fit.hat_diag))?;
    Ok(PyInfluenceDiagnosticsResult::from_dict(out))
}

/// Sequential nested linear-model ANOVA F-test table comparing ordered design matrices `[X1, X2, ...]`.
#[pyfunction]
fn anova_lm_nested(
    py: Python<'_>,
    x_models: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyAnovaLmResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let iter = x_models
        .try_iter()
        .map_err(|_| PyTypeError::new_err("x_models must be a sequence of 2D design matrices"))?;
    let mut holders = Vec::new();
    for item in iter {
        let elem = item?;
        holders.push(extract_design_2d(&elem)?);
    }
    let mut xrefs = Vec::with_capacity(holders.len());
    for h in &holders {
        xrefs.push(h.as_mat_ref()?);
    }
    let res = py
        .detach(|| -> so_core::SoResult<so_reg::AnovaLmResult> {
            let mut fits = Vec::with_capacity(xrefs.len());
            for &xr in &xrefs {
                fits.push(OlsModel::fit(xr, ys, None)?);
            }
            let fit_refs: Vec<&LinearFit> = fits.iter().collect();
            so_reg::anova_lm_nested(&fit_refs)
        })
        .map_err(so_err_to_py)?;
    let rows = PyList::empty(py);
    for row in res.rows {
        let d = PyDict::new(py);
        d.set_item("df_resid", row.df_resid)?;
        d.set_item("ssr", row.ssr)?;
        d.set_item("df_diff", row.df_diff)?;
        d.set_item("ss_diff", row.ss_diff)?;
        d.set_item("f_statistic", row.f_statistic)?;
        d.set_item("p_value", row.p_value)?;
        rows.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("rows", rows)?;
    out.set_item("scale", res.scale)?;
    out.set_item("scale_df", res.scale_df)?;
    Ok(PyAnovaLmResult::from_dict(out))
}

/// Fit Ferrari & Cribari-Neto (2004) Beta regression for continuous proportions `y in (0, 1)`.
#[pyfunction]
#[pyo3(signature = (x, y, link = "logit", max_iter = 300, tol = 1e-8, alpha = 0.05, col_names = None, x_new = None))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Beta regression link/optimizer/inference/prediction configuration surface"
)]
fn fit_beta_reg(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    link: &str,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    col_names: Option<Vec<String>>,
    x_new: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyBetaRegResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let xnh = match x_new {
        Some(xn) => Some(Array2F64::extract(xn)?),
        None => None,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let xnref = match &xnh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = BetaRegConfig {
        link: parse_beta_link(link)?,
        max_iter,
        tol,
        alpha,
    };
    let (fit, pred_mean) = py
        .detach(
            || -> so_core::SoResult<(so_reg::BetaRegFit, Option<Vec<f64>>)> {
                let f = BetaRegModel::fit(xref, ys, &cfg, col_names.as_deref())?;
                let pm = match xnref {
                    Some(xn) => Some(f.predict_mean(xn)?),
                    None => None,
                };
                Ok((f, pm))
            },
        )
        .map_err(so_err_to_py)?;
    let summary_md = fit.summary().to_markdown();
    let out = PyDict::new(py);
    out.set_item("coefficients", vec_f64_to_pyarray1(py, fit.coefficients))?;
    out.set_item("phi", fit.phi)?;
    out.set_item("log_phi", fit.log_phi)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, fit.std_errors))?;
    out.set_item("phi_se", fit.phi_se)?;
    out.set_item("log_phi_se", fit.log_phi_se)?;
    out.set_item("z_values", vec_f64_to_pyarray1(py, fit.z_values))?;
    out.set_item("p_values", vec_f64_to_pyarray1(py, fit.p_values))?;
    out.set_item("conf_int", conf_ints_to_pylist(py, &fit.conf_int)?)?;
    out.set_item("vcov", mat_to_pyarray2(py, fit.vcov.as_ref())?)?;
    out.set_item("fitted", vec_f64_to_pyarray1(py, fit.fitted))?;
    out.set_item("residuals", vec_f64_to_pyarray1(py, fit.residuals))?;
    out.set_item(
        "pearson_residuals",
        vec_f64_to_pyarray1(py, fit.pearson_residuals),
    )?;
    out.set_item("log_likelihood", fit.log_likelihood)?;
    out.set_item("aic", fit.aic)?;
    out.set_item("bic", fit.bic)?;
    out.set_item("pseudo_r2", fit.pseudo_r2)?;
    out.set_item("link", beta_link_name(fit.link))?;
    out.set_item("n_obs", fit.n_obs)?;
    out.set_item("col_names", fit.col_names)?;
    out.set_item("iterations", fit.iterations)?;
    out.set_item("converged", fit.converged)?;
    out.set_item("summary", summary_md)?;
    match pred_mean {
        Some(p) => out.set_item("predicted_mean", vec_f64_to_pyarray1(py, p))?,
        None => out.set_item("predicted_mean", py.None())?,
    }
    Ok(PyBetaRegResult::from_dict(out))
}

// ============================================================================
// Track 4 Slice 4A: NLS, NLME, GAMLSS, Nested Logit, Mixed Logit
// ============================================================================

fn extract_mat_2d_or_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Mat<f64>> {
    if let Ok(a2) = Array2F64::extract(obj) {
        return Ok(a2.as_mat_ref()?.to_owned_mat());
    }
    if let Ok(a1) = Array1F64::extract(obj) {
        let s = a1.as_slice()?;
        return Ok(Mat::from_fn(s.len(), 1, |i, _| s[i]));
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D or 2D float64 array-like"
    )))
}

fn parse_bounds_opt(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Bounds>> {
    let Some(b_obj) = obj else {
        return Ok(None);
    };
    if b_obj.is_none() {
        return Ok(None);
    }
    let mut pairs: Vec<(Option<f64>, Option<f64>)> = Vec::new();
    for item in b_obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("bounds must be a sequence of (low, high) pairs"))?
    {
        let elem = item?;
        let parts: Vec<Bound<'_, PyAny>> = elem
            .try_iter()
            .map_err(|_| PyTypeError::new_err("each bound entry must be a 2-tuple (low, high)"))?
            .collect::<PyResult<_>>()?;
        if parts.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "each bound entry must have length 2, got {}",
                parts.len()
            )));
        }
        let lo = if parts[0].is_none() {
            None
        } else {
            Some(parts[0].extract::<f64>()?)
        };
        let hi = if parts[1].is_none() {
            None
        } else {
            Some(parts[1].extract::<f64>()?)
        };
        pairs.push((lo, hi));
    }
    let bounds = Bounds::new(pairs).map_err(so_err_to_py)?;
    Ok(Some(bounds))
}

fn parse_nls_vcov(name: &str) -> PyResult<VcovKind> {
    match name.to_ascii_lowercase().as_str() {
        "homoskedastic" | "classical" | "nonrobust" | "iid" => Ok(VcovKind::Homoskedastic),
        "hc0" => Ok(VcovKind::HC0),
        "hc1" => Ok(VcovKind::HC1),
        "hc2" => Ok(VcovKind::HC2),
        "hc3" => Ok(VcovKind::HC3),
        "hc4" => Ok(VcovKind::HC4),
        other => Err(PyValueError::new_err(format!(
            "invalid NLS vcov `{other}` (expected 'homoskedastic' or 'hc0'..'hc4')"
        ))),
    }
}

fn parse_nlme_method(name: &str) -> PyResult<NlmeMethod> {
    match name.to_ascii_lowercase().as_str() {
        "lindstrom_bates" | "lindstrom-bates" | "lb" | "pnls" => Ok(NlmeMethod::LindstromBates),
        "laplace" => Ok(NlmeMethod::Laplace),
        other => Err(PyValueError::new_err(format!(
            "invalid NLME method `{other}` (expected 'lindstrom_bates' or 'laplace')"
        ))),
    }
}

fn nlme_method_str(method: NlmeMethod) -> &'static str {
    match method {
        NlmeMethod::LindstromBates => "lindstrom_bates",
        NlmeMethod::Laplace => "laplace",
    }
}

fn parse_gamlss_family(name: &str) -> PyResult<GamlssFamily> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "no" | "gaussian" => Ok(GamlssFamily::Normal),
        "log_normal" | "log-normal" | "lognormal" | "logno" => Ok(GamlssFamily::LogNormal),
        "gamma" | "ga" => Ok(GamlssFamily::Gamma),
        "beta" | "be" => Ok(GamlssFamily::Beta),
        "neg_bin2" | "neg-bin2" | "negbin2" | "nbi" | "nb2" | "negative_binomial" => {
            Ok(GamlssFamily::NegBin2)
        }
        "student_t" | "student-t" | "tf" | "t" => Ok(GamlssFamily::StudentT),
        other => Err(PyValueError::new_err(format!(
            "invalid GAMLSS family `{other}` (expected 'normal', 'log_normal', 'gamma', 'beta', 'neg_bin2', or 'student_t')"
        ))),
    }
}

fn gamlss_family_str(f: GamlssFamily) -> &'static str {
    match f {
        GamlssFamily::Normal => "normal",
        GamlssFamily::LogNormal => "log_normal",
        GamlssFamily::Gamma => "gamma",
        GamlssFamily::Beta => "beta",
        GamlssFamily::NegBin2 => "neg_bin2",
        GamlssFamily::StudentT => "student_t",
    }
}

fn parse_gamlss_algorithm(name: &str) -> PyResult<GamlssAlgorithm> {
    match name.to_ascii_lowercase().as_str() {
        "rs" => Ok(GamlssAlgorithm::Rs),
        "cg" => Ok(GamlssAlgorithm::Cg),
        other => Err(PyValueError::new_err(format!(
            "invalid GAMLSS algorithm `{other}` (expected 'rs' or 'cg')"
        ))),
    }
}

fn gamlss_algorithm_str(a: GamlssAlgorithm) -> &'static str {
    match a {
        GamlssAlgorithm::Rs => "rs",
        GamlssAlgorithm::Cg => "cg",
    }
}

fn parse_random_coef_dist(name: &str) -> PyResult<RandomCoefDist> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "n" | "gaussian" => Ok(RandomCoefDist::Normal),
        "log_normal" | "log-normal" | "lognormal" | "ln" => Ok(RandomCoefDist::LogNormal),
        "triangular" | "t" | "tri" => Ok(RandomCoefDist::Triangular),
        other => Err(PyValueError::new_err(format!(
            "invalid random_coef_dist `{other}` (expected 'normal', 'log_normal', or 'triangular')"
        ))),
    }
}

fn random_coef_dist_str(d: RandomCoefDist) -> &'static str {
    match d {
        RandomCoefDist::Normal => "normal",
        RandomCoefDist::LogNormal => "log_normal",
        RandomCoefDist::Triangular => "triangular",
    }
}

fn extract_usize_nested_list(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<usize>>> {
    let mut out = Vec::new();
    for item in obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a sequence of index sequences"))
    })? {
        let elem = item?;
        out.push(extract_usize_vec(&elem)?);
    }
    Ok(out)
}

/// Thread-safe Python callable adapter implementing [`NlsFunction`].
struct PyNlsFunctionAdapter {
    func: Py<PyAny>,
    jac_fn: Option<Py<PyAny>>,
}

impl NlsFunction for PyNlsFunctionAdapter {
    fn eval(&self, x: MatRef<'_, f64>, theta: &[f64], f_out: &mut [f64]) -> SoResult<()> {
        let n = x.nrows();
        if f_out.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "PyNlsFunctionAdapter::eval f_out".to_owned(),
                expected: n,
                actual: f_out.len(),
            });
        }
        Python::attach(|py| -> SoResult<()> {
            let x_arr = mat_to_pyarray2(py, x)
                .map_err(|e| SoError::InvalidInput(format!("NLS func x conversion: {e}")))?;
            let th_arr = PyArray1::from_slice(py, theta);
            let res = self
                .func
                .bind(py)
                .call1((x_arr, th_arr))
                .map_err(|e| SoError::InvalidInput(format!("NLS func raised error: {e}")))?;
            let a1 = Array1F64::extract(&res).map_err(|e| {
                SoError::InvalidInput(format!("NLS func must return 1D float64: {e}"))
            })?;
            let s = a1
                .as_slice()
                .map_err(|e| SoError::InvalidInput(format!("NLS func slice error: {e}")))?;
            if s.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "NLS func output length".to_owned(),
                    expected: n,
                    actual: s.len(),
                });
            }
            for (i, &v) in s.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "NLS func returned non-finite value at index {i}"
                    )));
                }
                f_out[i] = v;
            }
            Ok(())
        })
    }

    fn jacobian(&self, x: MatRef<'_, f64>, theta: &[f64], jac_out: &mut Mat<f64>) -> SoResult<()> {
        let Some(ref jf) = self.jac_fn else {
            let n = x.nrows();
            let p = theta.len();
            let scale = f64::EPSILON.cbrt();
            let mut work = theta.to_vec();
            let mut f_plus = vec![0.0_f64; n];
            let mut f_minus = vec![0.0_f64; n];
            for j in 0..p {
                let tj = theta[j];
                let h = scale * tj.abs().max(1.0);
                let tp = tj + h;
                let tm = tj - h;
                let span = tp - tm;
                work[j] = tp;
                self.eval(x, &work, &mut f_plus)?;
                work[j] = tm;
                self.eval(x, &work, &mut f_minus)?;
                work[j] = tj;
                for i in 0..n {
                    let d = (f_plus[i] - f_minus[i]) / span;
                    if !d.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "NLS FD Jacobian non-finite at ({i}, {j})"
                        )));
                    }
                    jac_out[(i, j)] = d;
                }
            }
            return Ok(());
        };
        let n = x.nrows();
        let p = theta.len();
        Python::attach(|py| -> SoResult<()> {
            let x_arr = mat_to_pyarray2(py, x)
                .map_err(|e| SoError::InvalidInput(format!("NLS jac x conversion: {e}")))?;
            let th_arr = PyArray1::from_slice(py, theta);
            let res = jf
                .bind(py)
                .call1((x_arr, th_arr))
                .map_err(|e| SoError::InvalidInput(format!("NLS jac raised error: {e}")))?;
            let a2 = Array2F64::extract(&res).map_err(|e| {
                SoError::InvalidInput(format!("NLS jac must return 2D float64: {e}"))
            })?;
            let mref = a2
                .as_mat_ref()
                .map_err(|e| SoError::InvalidInput(format!("NLS jac view error: {e}")))?;
            if mref.nrows() != n || mref.ncols() != p {
                return Err(SoError::DimensionMismatch {
                    context: format!("NLS jac shape (expected ({n}, {p}))"),
                    expected: n * p,
                    actual: mref.nrows() * mref.ncols(),
                });
            }
            for j in 0..p {
                for i in 0..n {
                    let v = mref[(i, j)];
                    if !v.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "NLS jac returned non-finite value at ({i}, {j})"
                        )));
                    }
                    jac_out[(i, j)] = v;
                }
            }
            Ok(())
        })
    }
}

/// Thread-safe Python callable adapter implementing [`NlmeFunction`].
struct PyNlmeFunctionAdapter {
    func: Py<PyAny>,
    jac_fn: Option<Py<PyAny>>,
}

impl NlmeFunction for PyNlmeFunctionAdapter {
    fn eval(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        f_out: &mut [f64],
    ) -> SoResult<()> {
        let ng = x_g.nrows();
        if f_out.len() != ng {
            return Err(SoError::DimensionMismatch {
                context: "PyNlmeFunctionAdapter::eval f_out".to_owned(),
                expected: ng,
                actual: f_out.len(),
            });
        }
        Python::attach(|py| -> SoResult<()> {
            let x_arr = mat_to_pyarray2(py, x_g)
                .map_err(|e| SoError::InvalidInput(format!("NLME func x conversion: {e}")))?;
            let beta_arr = PyArray1::from_slice(py, beta);
            let b_arr = PyArray1::from_slice(py, b_g);
            let res = self
                .func
                .bind(py)
                .call1((x_arr, beta_arr, b_arr))
                .map_err(|e| SoError::InvalidInput(format!("NLME func raised error: {e}")))?;
            let a1 = Array1F64::extract(&res).map_err(|e| {
                SoError::InvalidInput(format!("NLME func must return 1D float64: {e}"))
            })?;
            let s = a1
                .as_slice()
                .map_err(|e| SoError::InvalidInput(format!("NLME func slice error: {e}")))?;
            if s.len() != ng {
                return Err(SoError::DimensionMismatch {
                    context: "NLME func output length".to_owned(),
                    expected: ng,
                    actual: s.len(),
                });
            }
            for (i, &v) in s.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "NLME func returned non-finite value at index {i}"
                    )));
                }
                f_out[i] = v;
            }
            Ok(())
        })
    }

    fn jacobians(
        &self,
        x_g: MatRef<'_, f64>,
        beta: &[f64],
        b_g: &[f64],
        x_jac: &mut Mat<f64>,
        z_jac: &mut Mat<f64>,
    ) -> SoResult<()> {
        let Some(ref jf) = self.jac_fn else {
            let ng = x_g.nrows();
            let p = beta.len();
            let q = b_g.len();
            let scale = f64::EPSILON.cbrt();
            let mut f_plus = vec![0.0_f64; ng];
            let mut f_minus = vec![0.0_f64; ng];
            let mut b_work = beta.to_vec();
            for j in 0..p {
                let bj = beta[j];
                let h = scale * bj.abs().max(1.0);
                let bp = bj + h;
                let bm = bj - h;
                let span = bp - bm;
                b_work[j] = bp;
                self.eval(x_g, &b_work, b_g, &mut f_plus)?;
                b_work[j] = bm;
                self.eval(x_g, &b_work, b_g, &mut f_minus)?;
                b_work[j] = bj;
                for i in 0..ng {
                    let d = (f_plus[i] - f_minus[i]) / span;
                    if !d.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "NLME FD d/dbeta non-finite at ({i}, {j})"
                        )));
                    }
                    x_jac[(i, j)] = d;
                }
            }
            let mut r_work = b_g.to_vec();
            for k in 0..q {
                let rk = b_g[k];
                let h = scale * rk.abs().max(1.0);
                let rp = rk + h;
                let rm = rk - h;
                let span = rp - rm;
                r_work[k] = rp;
                self.eval(x_g, beta, &r_work, &mut f_plus)?;
                r_work[k] = rm;
                self.eval(x_g, beta, &r_work, &mut f_minus)?;
                r_work[k] = rk;
                for i in 0..ng {
                    let d = (f_plus[i] - f_minus[i]) / span;
                    if !d.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "NLME FD d/db non-finite at ({i}, {k})"
                        )));
                    }
                    z_jac[(i, k)] = d;
                }
            }
            return Ok(());
        };
        let ng = x_g.nrows();
        let p = beta.len();
        let q = b_g.len();
        Python::attach(|py| -> SoResult<()> {
            let x_arr = mat_to_pyarray2(py, x_g)
                .map_err(|e| SoError::InvalidInput(format!("NLME jac x conversion: {e}")))?;
            let beta_arr = PyArray1::from_slice(py, beta);
            let b_arr = PyArray1::from_slice(py, b_g);
            let res = jf
                .bind(py)
                .call1((x_arr, beta_arr, b_arr))
                .map_err(|e| SoError::InvalidInput(format!("NLME jac raised error: {e}")))?;
            let pair: Vec<Bound<'_, PyAny>> = res
                .try_iter()
                .map_err(|e| {
                    SoError::InvalidInput(format!(
                        "NLME jac must return a 2-tuple (x_jac, z_jac): {e}"
                    ))
                })?
                .collect::<PyResult<_>>()
                .map_err(|e| SoError::InvalidInput(format!("NLME jac unpack error: {e}")))?;
            if pair.len() != 2 {
                return Err(SoError::InvalidInput(format!(
                    "NLME jac must return a 2-tuple (x_jac, z_jac), got len {}",
                    pair.len()
                )));
            }
            let xja = Array2F64::extract(&pair[0])
                .map_err(|e| SoError::InvalidInput(format!("NLME x_jac extract: {e}")))?;
            let zja = Array2F64::extract(&pair[1])
                .map_err(|e| SoError::InvalidInput(format!("NLME z_jac extract: {e}")))?;
            let xm = xja
                .as_mat_ref()
                .map_err(|e| SoError::InvalidInput(format!("NLME x_jac view: {e}")))?;
            let zm = zja
                .as_mat_ref()
                .map_err(|e| SoError::InvalidInput(format!("NLME z_jac view: {e}")))?;
            if xm.nrows() != ng || xm.ncols() != p || zm.nrows() != ng || zm.ncols() != q {
                return Err(SoError::DimensionMismatch {
                    context: "NLME jac shapes".to_owned(),
                    expected: ng * (p + q),
                    actual: xm.nrows() * xm.ncols() + zm.nrows() * zm.ncols(),
                });
            }
            for j in 0..p {
                for i in 0..ng {
                    x_jac[(i, j)] = xm[(i, j)];
                }
            }
            for k in 0..q {
                for i in 0..ng {
                    z_jac[(i, k)] = zm[(i, k)];
                }
            }
            Ok(())
        })
    }
}

fn nls_profile_ci_to_pylist<'py>(
    py: Python<'py>,
    cis: &[NlsProfileCi],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for c in cis {
        let d = PyDict::new(py);
        d.set_item("param_name", &c.param_name)?;
        d.set_item("lower", c.lower)?;
        d.set_item("upper", c.upper)?;
        d.set_item("level", c.level)?;
        d.set_item("unbounded_lower", c.unbounded_lower)?;
        d.set_item("unbounded_upper", c.unbounded_upper)?;
        list.append(d)?;
    }
    Ok(list)
}

fn nls_prediction_to_pydict<'py>(
    py: Python<'py>,
    pred: NlsPrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("mean", vec_f64_to_pyarray1(py, pred.mean))?;
    out.set_item("se_mean", vec_f64_to_pyarray1(py, pred.se_mean))?;
    out.set_item("se_pred", vec_f64_to_pyarray1(py, pred.se_pred))?;
    out.set_item("mean_ci", conf_ints_to_pylist(py, &pred.mean_ci)?)?;
    out.set_item("pred_ci", conf_ints_to_pylist(py, &pred.pred_ci)?)?;
    Ok(out)
}

/// Frozen Nonlinear Least Squares result handle returned by `fit_nls`.
#[pyclass(frozen, mapping, name = "NlsResult", module = "statoxide.reg")]
pub(crate) struct PyNlsResult {
    inner: NlsFit,
    func: Arc<PyNlsFunctionAdapter>,
}

impl PyReadonlyMapping for PyNlsResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("params", PyArray1::from_slice(py, &self.inner.params))?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("bread", mat_to_pyarray2(py, self.inner.bread.as_ref())?)?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item("t_values", PyArray1::from_slice(py, &self.inner.t_values))?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.inner.p_values))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("fitted", PyArray1::from_slice(py, &self.inner.fitted))?;
        out.set_item("residuals", PyArray1::from_slice(py, &self.inner.residuals))?;
        out.set_item("rss", self.inner.rss)?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item("sigma", self.inner.sigma)?;
        out.set_item("df_resid", self.inner.df_resid)?;
        out.set_item("relative_offset", self.inner.relative_offset)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("vcov_kind", self.inner.vcov_kind.to_string())?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("param_names", self.inner.param_names.clone())?;
        Ok(out)
    }
}

#[pymethods]
impl PyNlsResult {
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.params)
    }
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }
    #[getter]
    fn bread<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.bread.as_ref())
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }
    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.t_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }
    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.fitted)
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.residuals)
    }
    #[getter]
    fn rss(&self) -> f64 {
        self.inner.rss
    }
    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }
    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }
    #[getter]
    fn df_resid(&self) -> f64 {
        self.inner.df_resid
    }
    #[getter]
    fn relative_offset(&self) -> f64 {
        self.inner.relative_offset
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
    fn vcov_kind(&self) -> String {
        self.inner.vcov_kind.to_string()
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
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
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }

    #[pyo3(signature = (x_new, func = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        func: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_mat_2d_or_1d(x_new, "x_new")?;
        let adapter = match func {
            Some(f) => {
                if !f.is_callable() {
                    return Err(PyTypeError::new_err("func must be callable"));
                }
                Arc::new(PyNlsFunctionAdapter {
                    func: f.clone().unbind(),
                    jac_fn: None,
                })
            }
            None => Arc::clone(&self.func),
        };
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_values(x_mat.as_ref(), adapter.as_ref()))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[pyo3(signature = (x_new, weights_new = None, alpha = 0.05, func = None, jac = None))]
    fn predict_with_se<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        weights_new: Option<&Bound<'py, PyAny>>,
        alpha: f64,
        func: Option<&Bound<'py, PyAny>>,
        jac: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x_mat = extract_mat_2d_or_1d(x_new, "x_new")?;
        let wn_vec = match weights_new {
            Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
            None => None,
        };
        let adapter = match func {
            Some(f) => {
                if !f.is_callable() {
                    return Err(PyTypeError::new_err("func must be callable"));
                }
                Arc::new(PyNlsFunctionAdapter {
                    func: f.clone().unbind(),
                    jac_fn: jac.map(|j| j.clone().unbind()),
                })
            }
            None => Arc::clone(&self.func),
        };
        let inner = &self.inner;
        let pred = py
            .detach(|| {
                inner.predict_with_se(x_mat.as_ref(), adapter.as_ref(), wn_vec.as_deref(), alpha)
            })
            .map_err(so_err_to_py)?;
        nls_prediction_to_pydict(py, pred)
    }

    #[pyo3(signature = (x, y, alpha = 0.05, func = None, jac = None))]
    fn profile_ci<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        alpha: f64,
        func: Option<&Bound<'py, PyAny>>,
        jac: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let x_mat = extract_mat_2d_or_1d(x, "x")?;
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let adapter = match func {
            Some(f) => {
                if !f.is_callable() {
                    return Err(PyTypeError::new_err("func must be callable"));
                }
                Arc::new(PyNlsFunctionAdapter {
                    func: f.clone().unbind(),
                    jac_fn: jac.map(|j| j.clone().unbind()),
                })
            }
            None => Arc::clone(&self.func),
        };
        let inner = &self.inner;
        let cis = py
            .detach(|| inner.profile_confint(x_mat.as_ref(), ys, adapter.as_ref(), alpha))
            .map_err(so_err_to_py)?;
        nls_profile_ci_to_pylist(py, &cis)
    }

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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "NlsResult(n_obs={}, n_params={}, rss={:.6}, converged={})",
            self.inner.n_obs,
            self.inner.params.len(),
            self.inner.rss,
            self.inner.converged,
        )
    }
}

/// Fit Nonlinear Least Squares (Bates & Watts 1988; R `stats::nls` parity).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    func,
    theta_init,
    jac = None,
    weights = None,
    bounds = None,
    vcov = "homoskedastic",
    conv_tol = 1e-5,
    max_gn_iter = 100,
    max_iter = 500,
    tol = 1e-9,
    alpha = 0.05,
    param_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full NlsConfig surface with callbacks, bounds, weights, and VCOV"
)]
fn fit_nls<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    func: &Bound<'py, PyAny>,
    theta_init: &Bound<'py, PyAny>,
    jac: Option<&Bound<'py, PyAny>>,
    weights: Option<&Bound<'py, PyAny>>,
    bounds: Option<&Bound<'py, PyAny>>,
    vcov: &str,
    conv_tol: f64,
    max_gn_iter: usize,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    param_names: Option<Vec<String>>,
) -> PyResult<PyNlsResult> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err("func must be callable"));
    }
    if let Some(jf) = jac
        && !jf.is_callable()
    {
        return Err(PyTypeError::new_err("jac must be callable"));
    }
    let x_mat = extract_mat_2d_or_1d(x, "x")?;
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let th_h = Array1F64::extract(theta_init)?;
    let th_vec = th_h.as_slice()?.to_vec();
    let w_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let parsed_bounds = parse_bounds_opt(bounds)?;
    let cfg = NlsConfig {
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: tol * 1e-4,
            x_tol: tol * 1e-4,
        },
        conv_tol,
        max_gn_iter,
        weights: w_vec,
        vcov: parse_nls_vcov(vcov)?,
        bounds: parsed_bounds,
        alpha,
    };
    let adapter = Arc::new(PyNlsFunctionAdapter {
        func: func.clone().unbind(),
        jac_fn: jac.map(|j| j.clone().unbind()),
    });
    let fit = py
        .detach(|| {
            NlsModel::fit(
                x_mat.as_ref(),
                ys,
                adapter.as_ref(),
                &th_vec,
                &cfg,
                param_names.as_deref(),
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyNlsResult {
        inner: fit,
        func: adapter,
    })
}

/// Frozen Nonlinear Mixed-Effects result handle returned by `fit_nlme`.
#[pyclass(frozen, mapping, name = "NlmeResult", module = "statoxide.reg")]
pub(crate) struct PyNlmeResult {
    inner: NlmeFit,
    func: Arc<PyNlmeFunctionAdapter>,
}

impl PyReadonlyMapping for PyNlmeResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", PyArray1::from_slice(py, &self.inner.beta))?;
        out.set_item(
            "vcov_beta",
            mat_to_pyarray2(py, self.inner.vcov_beta.as_ref())?,
        )?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item("t_values", PyArray1::from_slice(py, &self.inner.t_values))?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.inner.p_values))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item(
            "random_cov",
            mat_to_pyarray2(py, self.inner.random_cov.as_ref())?,
        )?;
        out.set_item(
            "lambda_rel",
            mat_to_pyarray2(py, self.inner.lambda_rel.as_ref())?,
        )?;
        out.set_item("sigma2", self.inner.sigma2)?;
        out.set_item(
            "random_effects",
            mat_to_pyarray2(py, self.inner.random_effects.as_ref())?,
        )?;
        out.set_item(
            "group_ids",
            vec_usize_to_pyarray1(py, self.inner.group_ids.clone())?,
        )?;
        out.set_item(
            "fitted_fixed",
            PyArray1::from_slice(py, &self.inner.fitted_fixed),
        )?;
        out.set_item(
            "fitted_conditional",
            PyArray1::from_slice(py, &self.inner.fitted_conditional),
        )?;
        out.set_item("residuals", PyArray1::from_slice(py, &self.inner.residuals))?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("deviance", self.inner.deviance)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("method", nlme_method_str(self.inner.method))?;
        out.set_item(
            "cov_structure",
            random_cov_structure_str(self.inner.cov_structure),
        )?;
        out.set_item("reml", self.inner.reml)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_groups", self.inner.n_groups)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("param_names", self.inner.param_names.clone())?;
        Ok(out)
    }
}

#[pymethods]
impl PyNlmeResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.beta)
    }
    #[getter]
    fn vcov_beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov_beta.as_ref())
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }
    #[getter]
    fn t_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.t_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }
    #[getter]
    fn random_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.random_cov.as_ref())
    }
    #[getter]
    fn lambda_rel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.lambda_rel.as_ref())
    }
    #[getter]
    fn sigma2(&self) -> f64 {
        self.inner.sigma2
    }
    #[getter]
    fn random_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.random_effects.as_ref())
    }
    #[getter]
    fn group_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.group_ids.clone())
    }
    #[getter]
    fn fitted_fixed<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.fitted_fixed)
    }
    #[getter]
    fn fitted_conditional<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.fitted_conditional)
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.residuals)
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }
    #[getter]
    fn deviance(&self) -> f64 {
        self.inner.deviance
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
    fn method(&self) -> &'static str {
        nlme_method_str(self.inner.method)
    }
    #[getter]
    fn cov_structure(&self) -> &'static str {
        random_cov_structure_str(self.inner.cov_structure)
    }
    #[getter]
    fn reml(&self) -> bool {
        self.inner.reml
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }
    #[getter]
    fn n_groups(&self) -> usize {
        self.inner.n_groups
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
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }

    #[pyo3(signature = (x_new, func = None))]
    fn predict_fixed<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        func: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_mat_2d_or_1d(x_new, "x_new")?;
        let adapter = match func {
            Some(f) => {
                if !f.is_callable() {
                    return Err(PyTypeError::new_err("func must be callable"));
                }
                Arc::new(PyNlmeFunctionAdapter {
                    func: f.clone().unbind(),
                    jac_fn: None,
                })
            }
            None => Arc::clone(&self.func),
        };
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_fixed(x_mat.as_ref(), adapter.as_ref()))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[pyo3(signature = (x_new, groups_new, func = None))]
    fn predict_conditional<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        groups_new: &Bound<'py, PyAny>,
        func: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_mat = extract_mat_2d_or_1d(x_new, "x_new")?;
        let grp = extract_usize_vec(groups_new)?;
        let adapter = match func {
            Some(f) => {
                if !f.is_callable() {
                    return Err(PyTypeError::new_err("func must be callable"));
                }
                Arc::new(PyNlmeFunctionAdapter {
                    func: f.clone().unbind(),
                    jac_fn: None,
                })
            }
            None => Arc::clone(&self.func),
        };
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_conditional(x_mat.as_ref(), &grp, adapter.as_ref()))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "NlmeResult(method='{}', n_obs={}, n_groups={}, n_beta={}, converged={})",
            nlme_method_str(self.inner.method),
            self.inner.n_obs,
            self.inner.n_groups,
            self.inner.beta.len(),
            self.inner.converged,
        )
    }
}

/// Fit Nonlinear Mixed-Effects Model (Lindstrom–Bates PNLS/LME or profiled Laplace).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    func,
    beta_init,
    q_random = 1,
    jac = None,
    method = "lindstrom_bates",
    reml = true,
    cov_structure = "unstructured",
    rank = None,
    heterogeneous = false,
    time_coords = None,
    max_iter = 50,
    pnls_max_iter = 50,
    tol = 1e-6,
    alpha = 0.05,
    param_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full NlmeConfig surface with method, cov_structure, and callbacks"
)]
fn fit_nlme<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    func: &Bound<'py, PyAny>,
    beta_init: &Bound<'py, PyAny>,
    q_random: usize,
    jac: Option<&Bound<'py, PyAny>>,
    method: &str,
    reml: bool,
    cov_structure: &str,
    rank: Option<usize>,
    heterogeneous: bool,
    time_coords: Option<&Bound<'py, PyAny>>,
    max_iter: usize,
    pnls_max_iter: usize,
    tol: f64,
    alpha: f64,
    param_names: Option<Vec<String>>,
) -> PyResult<PyNlmeResult> {
    if !func.is_callable() {
        return Err(PyTypeError::new_err("func must be callable"));
    }
    if let Some(jf) = jac
        && !jf.is_callable()
    {
        return Err(PyTypeError::new_err("jac must be callable"));
    }
    let x_mat = extract_mat_2d_or_1d(x, "x")?;
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let grp = extract_usize_vec(groups)?;
    let b_h = Array1F64::extract(beta_init)?;
    let b_vec = b_h.as_slice()?.to_vec();
    let tc_vec = match time_coords {
        Some(tc) => Some(Array1F64::extract(tc)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = NlmeConfig {
        method: parse_nlme_method(method)?,
        reml,
        cov_structure: parse_random_cov_structure(cov_structure, rank, heterogeneous)?,
        time_coords: tc_vec,
        max_iter,
        pnls_max_iter,
        tol,
        optim: OptimConfig {
            max_iter: 250,
            grad_tol: 1e-7,
            f_tol: 1e-12,
            x_tol: 1e-12,
        },
        alpha,
    };
    let adapter = Arc::new(PyNlmeFunctionAdapter {
        func: func.clone().unbind(),
        jac_fn: jac.map(|j| j.clone().unbind()),
    });
    let fit = py
        .detach(|| {
            NlmeModel::fit(
                x_mat.as_ref(),
                ys,
                &grp,
                adapter.as_ref(),
                &b_vec,
                q_random,
                &cfg,
                param_names.as_deref(),
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyNlmeResult {
        inner: fit,
        func: adapter,
    })
}

fn gamlss_param_fit_to_pydict<'py>(
    py: Python<'py>,
    pf: &GamlssParamFit,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("param_label", &pf.param_label)?;
    d.set_item("link", format!("{:?}", pf.link))?;
    d.set_item("has_intercept", pf.has_intercept)?;
    d.set_item("n_param_external", pf.n_param_external)?;
    d.set_item("coefficients", PyArray1::from_slice(py, &pf.coefficients))?;
    d.set_item("std_errors", PyArray1::from_slice(py, &pf.std_errors))?;
    d.set_item("z_values", PyArray1::from_slice(py, &pf.z_values))?;
    d.set_item("p_values", PyArray1::from_slice(py, &pf.p_values))?;
    d.set_item("conf_int", conf_ints_to_pylist(py, &pf.conf_int)?)?;
    d.set_item("vcov", mat_to_pyarray2(py, pf.vcov.as_ref())?)?;
    d.set_item("param_names", pf.param_names.clone())?;
    d.set_item("lambdas", PyArray1::from_slice(py, &pf.lambdas))?;
    d.set_item("edf", pf.edf)?;
    d.set_item("fitted_eta", PyArray1::from_slice(py, &pf.fitted_eta))?;
    d.set_item("fitted_theta", PyArray1::from_slice(py, &pf.fitted_theta))?;
    Ok(d)
}

fn gamlss_prediction_to_pydict<'py>(
    py: Python<'py>,
    pred: GamlssPrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("mu", vec_f64_to_pyarray1(py, pred.mu))?;
    out.set_item("sigma", vec_f64_to_pyarray1(py, pred.sigma))?;
    match pred.nu {
        Some(v) => out.set_item("nu", vec_f64_to_pyarray1(py, v))?,
        None => out.set_item("nu", py.None())?,
    }
    let eta_list = PyList::empty(py);
    for e in pred.eta {
        eta_list.append(vec_f64_to_pyarray1(py, e))?;
    }
    out.set_item("eta", eta_list)?;
    Ok(out)
}

/// Frozen GAMLSS result handle returned by `fit_gamlss`.
#[pyclass(frozen, mapping, name = "GamlssResult", module = "statoxide.reg")]
pub(crate) struct PyGamlssResult {
    inner: GamlssFit,
}

impl PyReadonlyMapping for PyGamlssResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("family", gamlss_family_str(self.inner.family))?;
        out.set_item("algorithm", gamlss_algorithm_str(self.inner.algorithm))?;
        let plist = PyList::empty(py);
        for pf in &self.inner.params {
            plist.append(gamlss_param_fit_to_pydict(py, pf)?)?;
        }
        out.set_item("params", plist)?;
        out.set_item(
            "mu",
            PyArray1::from_slice(py, &self.inner.params[0].fitted_theta),
        )?;
        out.set_item(
            "sigma",
            PyArray1::from_slice(py, &self.inner.params[1].fitted_theta),
        )?;
        match self.inner.params.get(2) {
            Some(pf) => out.set_item("nu", PyArray1::from_slice(py, &pf.fitted_theta))?,
            None => out.set_item("nu", py.None())?,
        }
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("global_deviance", self.inner.global_deviance)?;
        out.set_item("edf_total", self.inner.edf_total)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

#[pymethods]
impl PyGamlssResult {
    #[getter]
    fn family(&self) -> &'static str {
        gamlss_family_str(self.inner.family)
    }
    #[getter]
    fn algorithm(&self) -> &'static str {
        gamlss_algorithm_str(self.inner.algorithm)
    }
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let plist = PyList::empty(py);
        for pf in &self.inner.params {
            plist.append(gamlss_param_fit_to_pydict(py, pf)?)?;
        }
        Ok(plist)
    }
    #[getter]
    fn mu<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.params[0].fitted_theta)
    }
    #[getter]
    fn sigma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.params[1].fitted_theta)
    }
    #[getter]
    fn nu<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .params
            .get(2)
            .map(|pf| PyArray1::from_slice(py, &pf.fitted_theta))
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }
    #[getter]
    fn global_deviance(&self) -> f64 {
        self.inner.global_deviance
    }
    #[getter]
    fn edf_total(&self) -> f64 {
        self.inner.edf_total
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
    fn iterations(&self) -> usize {
        self.inner.iterations
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[pyo3(signature = (penalty_k = 2.0))]
    fn gaic(&self, penalty_k: f64) -> f64 {
        self.inner.gaic(penalty_k)
    }

    #[pyo3(signature = (
        x_mu = None,
        x_sigma = None,
        x_nu = None,
        x_smooth_mu = None,
        x_smooth_sigma = None,
        x_smooth_nu = None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors per-parameter distributional design inputs of fit_gamlss"
    )]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_mu: Option<&Bound<'py, PyAny>>,
        x_sigma: Option<&Bound<'py, PyAny>>,
        x_nu: Option<&Bound<'py, PyAny>>,
        x_smooth_mu: Option<&Bound<'py, PyAny>>,
        x_smooth_sigma: Option<&Bound<'py, PyAny>>,
        x_smooth_nu: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xm = x_mu.map(|o| extract_mat_2d_or_1d(o, "x_mu")).transpose()?;
        let xs = x_sigma
            .map(|o| extract_mat_2d_or_1d(o, "x_sigma"))
            .transpose()?;
        let xn = x_nu.map(|o| extract_mat_2d_or_1d(o, "x_nu")).transpose()?;
        let xsm = x_smooth_mu
            .map(|o| extract_mat_2d_or_1d(o, "x_smooth_mu"))
            .transpose()?;
        let xss = x_smooth_sigma
            .map(|o| extract_mat_2d_or_1d(o, "x_smooth_sigma"))
            .transpose()?;
        let xsn = x_smooth_nu
            .map(|o| extract_mat_2d_or_1d(o, "x_smooth_nu"))
            .transpose()?;
        let k_fam = self.inner.params.len();
        let inner = &self.inner;
        let pred = py
            .detach(|| {
                let mut designs = Vec::with_capacity(k_fam);
                designs.push(GamlssParamDesign {
                    x_param: xm.as_ref().map(Mat::as_ref),
                    x_smooth: xsm.as_ref().map(Mat::as_ref),
                    param_names: None,
                });
                designs.push(GamlssParamDesign {
                    x_param: xs.as_ref().map(Mat::as_ref),
                    x_smooth: xss.as_ref().map(Mat::as_ref),
                    param_names: None,
                });
                if k_fam >= 3 {
                    designs.push(GamlssParamDesign {
                        x_param: xn.as_ref().map(Mat::as_ref),
                        x_smooth: xsn.as_ref().map(Mat::as_ref),
                        param_names: None,
                    });
                }
                inner.predict_params(&designs)
            })
            .map_err(so_err_to_py)?;
        gamlss_prediction_to_pydict(py, pred)
    }

    #[pyo3(signature = (y, seed = None))]
    fn rq_residuals<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'py, PyAny>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let yh = Array1F64::extract(y)?;
        let ys = yh.as_slice()?;
        let inner = &self.inner;
        let rq = py
            .detach(|| {
                let mut rng = seed.map(SoRng::seed);
                inner.rq_residuals(ys, rng.as_mut())
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, rq))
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "GamlssResult(family='{}', algorithm='{}', n_obs={}, edf_total={:.3}, converged={})",
            gamlss_family_str(self.inner.family),
            gamlss_algorithm_str(self.inner.algorithm),
            self.inner.n_obs,
            self.inner.edf_total,
            self.inner.converged,
        )
    }
}

/// Fit Generalized Additive Model for Location, Scale, and Shape (GAMLSS; Rigby & Stasinopoulos 2005).
#[pyfunction]
#[pyo3(signature = (
    y,
    family = "normal",
    algorithm = "rs",
    x_mu = None,
    x_sigma = None,
    x_nu = None,
    x_smooth_mu = None,
    x_smooth_sigma = None,
    x_smooth_nu = None,
    smooth_terms_mu = None,
    smooth_terms_sigma = None,
    smooth_terms_nu = None,
    link_mu = None,
    link_sigma = None,
    link_nu = None,
    include_intercept_mu = true,
    include_intercept_sigma = true,
    include_intercept_nu = true,
    smoothing_method = "reml",
    fixed_lambdas_mu = None,
    fixed_lambdas_sigma = None,
    fixed_lambdas_nu = None,
    param_names_mu = None,
    param_names_sigma = None,
    param_names_nu = None,
    weights = None,
    max_outer_iter = 100,
    max_inner_iter = 25,
    tol = 1e-6,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full GamlssConfig multi-parameter parametric + smooth specification"
)]
fn fit_gamlss<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    family: &str,
    algorithm: &str,
    x_mu: Option<&Bound<'py, PyAny>>,
    x_sigma: Option<&Bound<'py, PyAny>>,
    x_nu: Option<&Bound<'py, PyAny>>,
    x_smooth_mu: Option<&Bound<'py, PyAny>>,
    x_smooth_sigma: Option<&Bound<'py, PyAny>>,
    x_smooth_nu: Option<&Bound<'py, PyAny>>,
    smooth_terms_mu: Option<&Bound<'py, PyAny>>,
    smooth_terms_sigma: Option<&Bound<'py, PyAny>>,
    smooth_terms_nu: Option<&Bound<'py, PyAny>>,
    link_mu: Option<&str>,
    link_sigma: Option<&str>,
    link_nu: Option<&str>,
    include_intercept_mu: bool,
    include_intercept_sigma: bool,
    include_intercept_nu: bool,
    smoothing_method: &str,
    fixed_lambdas_mu: Option<&Bound<'py, PyAny>>,
    fixed_lambdas_sigma: Option<&Bound<'py, PyAny>>,
    fixed_lambdas_nu: Option<&Bound<'py, PyAny>>,
    param_names_mu: Option<Vec<String>>,
    param_names_sigma: Option<Vec<String>>,
    param_names_nu: Option<Vec<String>>,
    weights: Option<&Bound<'py, PyAny>>,
    max_outer_iter: usize,
    max_inner_iter: usize,
    tol: f64,
    alpha: f64,
) -> PyResult<PyGamlssResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let fam = parse_gamlss_family(family)?;
    let alg = parse_gamlss_algorithm(algorithm)?;
    let sm_method = parse_gam_smoothing_method(smoothing_method)?;
    let k_fam = fam.n_params();

    let build_spec = |link_s: Option<&str>,
                      inc_int: bool,
                      terms_opt: Option<&Bound<'py, PyAny>>,
                      fl_opt: Option<&Bound<'py, PyAny>>|
     -> PyResult<GamlssParamSpec> {
        let link = link_s.map(|s| parse_glm_link(s, None)).transpose()?;
        let smooths = match terms_opt {
            Some(t) if !t.is_none() => parse_smooth_terms(t)?,
            _ => Vec::new(),
        };
        let fl = match fl_opt {
            Some(l) if !l.is_none() => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
            _ => None,
        };
        Ok(GamlssParamSpec {
            link,
            include_intercept: inc_int,
            smooths,
            smoothing_method: if fl.is_some() {
                GamSmoothingMethod::Fixed
            } else {
                sm_method
            },
            fixed_lambdas: fl,
        })
    };

    let mut specs = Vec::with_capacity(k_fam);
    specs.push(build_spec(
        link_mu,
        include_intercept_mu,
        smooth_terms_mu,
        fixed_lambdas_mu,
    )?);
    specs.push(build_spec(
        link_sigma,
        include_intercept_sigma,
        smooth_terms_sigma,
        fixed_lambdas_sigma,
    )?);
    if k_fam >= 3 {
        specs.push(build_spec(
            link_nu,
            include_intercept_nu,
            smooth_terms_nu,
            fixed_lambdas_nu,
        )?);
    }

    let xm = x_mu.map(|o| extract_mat_2d_or_1d(o, "x_mu")).transpose()?;
    let xs = x_sigma
        .map(|o| extract_mat_2d_or_1d(o, "x_sigma"))
        .transpose()?;
    let xn = x_nu.map(|o| extract_mat_2d_or_1d(o, "x_nu")).transpose()?;
    let xsm = x_smooth_mu
        .map(|o| extract_mat_2d_or_1d(o, "x_smooth_mu"))
        .transpose()?;
    let xss = x_smooth_sigma
        .map(|o| extract_mat_2d_or_1d(o, "x_smooth_sigma"))
        .transpose()?;
    let xsn = x_smooth_nu
        .map(|o| extract_mat_2d_or_1d(o, "x_smooth_nu"))
        .transpose()?;
    let w_vec = match weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };

    let cfg = GamlssConfig {
        family: fam,
        algorithm: alg,
        param_specs: specs,
        max_outer_iter,
        max_inner_iter,
        tol,
        weights: w_vec,
        alpha,
    };

    let fit = py
        .detach(|| {
            let mut designs = Vec::with_capacity(k_fam);
            designs.push(GamlssParamDesign {
                x_param: xm.as_ref().map(Mat::as_ref),
                x_smooth: xsm.as_ref().map(Mat::as_ref),
                param_names: param_names_mu.as_deref(),
            });
            designs.push(GamlssParamDesign {
                x_param: xs.as_ref().map(Mat::as_ref),
                x_smooth: xss.as_ref().map(Mat::as_ref),
                param_names: param_names_sigma.as_deref(),
            });
            if k_fam >= 3 {
                designs.push(GamlssParamDesign {
                    x_param: xn.as_ref().map(Mat::as_ref),
                    x_smooth: xsn.as_ref().map(Mat::as_ref),
                    param_names: param_names_nu.as_deref(),
                });
            }
            GamlssModel::fit(ys, &designs, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyGamlssResult { inner: fit })
}

fn nest_iia_diagnostics_to_pylist<'py>(
    py: Python<'py>,
    diags: &[NestIiaDiagnostic],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for d in diags {
        let dict = PyDict::new(py);
        dict.set_item("nest_index", d.nest_index)?;
        dict.set_item("label", &d.label)?;
        dict.set_item("lambda_", d.lambda)?;
        dict.set_item("std_error", d.std_error)?;
        dict.set_item("z_stat_vs_one", d.z_stat_vs_one)?;
        dict.set_item("p_value_vs_one", d.p_value_vs_one)?;
        dict.set_item("rum_consistent", d.rum_consistent)?;
        list.append(dict)?;
    }
    Ok(list)
}

/// Frozen Nested Logit discrete-choice result handle returned by `fit_nested_logit`.
#[pyclass(frozen, mapping, name = "NestedLogitResult", module = "statoxide.reg")]
pub(crate) struct PyNestedLogitResult {
    inner: NestedLogitFit,
}

impl PyReadonlyMapping for PyNestedLogitResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("beta", PyArray1::from_slice(py, &self.inner.beta))?;
        out.set_item("lambdas", PyArray1::from_slice(py, &self.inner.lambdas))?;
        out.set_item("params", PyArray1::from_slice(py, &self.inner.params))?;
        out.set_item("param_names", self.inner.param_names.clone())?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "vcov_sandwich",
            mat_to_pyarray2(py, self.inner.vcov_sandwich.as_ref())?,
        )?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item("z_values", PyArray1::from_slice(py, &self.inner.z_values))?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.inner.p_values))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("nests", self.inner.nests.clone())?;
        out.set_item("n_alts", self.inner.n_alts)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("ll_mnl", self.inner.ll_mnl)?;
        match &self.inner.iia_lr_test {
            Some(ht) => out.set_item("iia_lr_test", hypothesis_test_to_dict(py, ht.clone())?)?,
            None => out.set_item("iia_lr_test", py.None())?,
        }
        out.set_item(
            "nest_diagnostics",
            nest_iia_diagnostics_to_pylist(py, &self.inner.nest_diagnostics)?,
        )?;
        out.set_item("rum_consistent", self.inner.rum_consistent)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item("single_lambda", self.inner.single_lambda)?;
        Ok(out)
    }
}

#[pymethods]
impl PyNestedLogitResult {
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.beta)
    }
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas)
    }
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.params)
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }
    #[getter]
    fn vcov_sandwich<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov_sandwich.as_ref())
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }
    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }
    #[getter]
    fn nests(&self) -> Vec<Vec<usize>> {
        self.inner.nests.clone()
    }
    #[getter]
    fn n_alts(&self) -> usize {
        self.inner.n_alts
    }
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }
    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.log_likelihood
    }
    #[getter]
    fn ll_mnl(&self) -> f64 {
        self.inner.ll_mnl
    }
    #[getter]
    fn iia_lr_test<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .iia_lr_test
            .as_ref()
            .map(|ht| hypothesis_test_to_dict(py, ht.clone()))
            .transpose()
    }
    #[getter]
    fn nest_diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        nest_iia_diagnostics_to_pylist(py, &self.inner.nest_diagnostics)
    }
    #[getter]
    fn rum_consistent(&self) -> bool {
        self.inner.rum_consistent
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
    #[getter]
    fn single_lambda(&self) -> bool {
        self.inner.single_lambda
    }

    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let probs = py
            .detach(|| inner.predict_proba(xref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, probs.as_ref())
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "NestedLogitResult(n_obs={}, n_alts={}, n_nests={}, rum_consistent={}, converged={})",
            self.inner.n_obs,
            self.inner.n_alts,
            self.inner.nests.len(),
            self.inner.rum_consistent,
            self.inner.converged,
        )
    }
}

/// Fit Nested Logit discrete-choice model (McFadden 1978; Train 2009 Ch. 4; R `mlogit` parity).
#[pyfunction]
#[pyo3(signature = (
    x,
    choices,
    nests,
    single_lambda = false,
    max_iter = 400,
    tol = 1e-8,
    alpha = 0.05,
    col_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches NestedLogitConfig surface"
)]
fn fit_nested_logit<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    choices: &Bound<'py, PyAny>,
    nests: &Bound<'py, PyAny>,
    single_lambda: bool,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    col_names: Option<Vec<String>>,
) -> PyResult<PyNestedLogitResult> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let ch = extract_usize_vec(choices)?;
    let nest_vecs = extract_usize_nested_list(nests, "nests")?;
    let cfg = NestedLogitConfig {
        single_lambda,
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: tol * 1e-4,
            x_tol: tol * 1e-4,
        },
        alpha,
    };
    let fit = py
        .detach(|| NestedLogitModel::fit(xref, &ch, &nest_vecs, &cfg, col_names.as_deref()))
        .map_err(so_err_to_py)?;
    Ok(PyNestedLogitResult { inner: fit })
}

fn wtp_report_to_pydict<'py>(py: Python<'py>, rep: WtpReport) -> PyResult<Bound<'py, PyDict>> {
    let entries = PyList::empty(py);
    for e in rep.entries {
        let WtpEntry {
            name,
            mean,
            std_error,
            median,
            sd,
            q05,
            q95,
        } = e;
        let d = PyDict::new(py);
        d.set_item("name", name)?;
        d.set_item("mean", mean)?;
        d.set_item("std_error", std_error)?;
        d.set_item("median", median)?;
        d.set_item("sd", sd)?;
        d.set_item("q05", q05)?;
        d.set_item("q95", q95)?;
        entries.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("entries", entries)?;
    out.set_item(
        "individual_wtp",
        mat_to_pyarray2(py, rep.individual_wtp.as_ref())?,
    )?;
    Ok(out)
}

/// Frozen Mixed Logit (Random-Parameters Logit) result handle returned by `fit_mixed_logit`.
#[pyclass(frozen, mapping, name = "MixedLogitResult", module = "statoxide.reg")]
pub(crate) struct PyMixedLogitResult {
    inner: MixedLogitFit,
}

impl PyReadonlyMapping for PyMixedLogitResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "fixed_coefs",
            PyArray1::from_slice(py, &self.inner.fixed_coefs),
        )?;
        out.set_item(
            "random_means",
            PyArray1::from_slice(py, &self.inner.random_means),
        )?;
        out.set_item(
            "cholesky_l",
            mat_to_pyarray2(py, self.inner.cholesky_l.as_ref())?,
        )?;
        out.set_item(
            "random_cov",
            mat_to_pyarray2(py, self.inner.random_cov.as_ref())?,
        )?;
        out.set_item("params", PyArray1::from_slice(py, &self.inner.params))?;
        out.set_item("param_names", self.inner.param_names.clone())?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item(
            "vcov_sandwich",
            mat_to_pyarray2(py, self.inner.vcov_sandwich.as_ref())?,
        )?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item("z_values", PyArray1::from_slice(py, &self.inner.z_values))?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.inner.p_values))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item(
            "individual_means",
            mat_to_pyarray2(py, self.inner.individual_means.as_ref())?,
        )?;
        out.set_item(
            "individual_sds",
            mat_to_pyarray2(py, self.inner.individual_sds.as_ref())?,
        )?;
        out.set_item(
            "individual_ids",
            vec_usize_to_pyarray1(py, self.inner.individual_ids.clone())?,
        )?;
        let dist_names: Vec<&'static str> = self
            .inner
            .random_dists
            .iter()
            .map(|&d| random_coef_dist_str(d))
            .collect();
        out.set_item("random_dists", dist_names)?;
        out.set_item("correlated", self.inner.correlated)?;
        out.set_item("n_alts", self.inner.n_alts)?;
        out.set_item("n_individuals", self.inner.n_individuals)?;
        out.set_item("n_occasions", self.inner.n_occasions)?;
        out.set_item("n_draws", self.inner.n_draws)?;
        out.set_item("log_likelihood", self.inner.log_likelihood)?;
        out.set_item("aic", self.inner.aic)?;
        out.set_item("bic", self.inner.bic)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

#[pymethods]
impl PyMixedLogitResult {
    #[getter]
    fn fixed_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.fixed_coefs)
    }
    #[getter]
    fn random_means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.random_means)
    }
    #[getter]
    fn cholesky_l<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.cholesky_l.as_ref())
    }
    #[getter]
    fn random_cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.random_cov.as_ref())
    }
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.params)
    }
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.inner.param_names.clone()
    }
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }
    #[getter]
    fn vcov_sandwich<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov_sandwich.as_ref())
    }
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }
    #[getter]
    fn z_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.z_values)
    }
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_values)
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }
    #[getter]
    fn individual_means<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.individual_means.as_ref())
    }
    #[getter]
    fn individual_sds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.individual_sds.as_ref())
    }
    #[getter]
    fn individual_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.individual_ids.clone())
    }
    #[getter]
    fn random_dists(&self) -> Vec<&'static str> {
        self.inner
            .random_dists
            .iter()
            .map(|&d| random_coef_dist_str(d))
            .collect()
    }
    #[getter]
    fn correlated(&self) -> bool {
        self.inner.correlated
    }
    #[getter]
    fn n_alts(&self) -> usize {
        self.inner.n_alts
    }
    #[getter]
    fn n_individuals(&self) -> usize {
        self.inner.n_individuals
    }
    #[getter]
    fn n_occasions(&self) -> usize {
        self.inner.n_occasions
    }
    #[getter]
    fn n_draws(&self) -> usize {
        self.inner.n_draws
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

    #[pyo3(signature = (x_rand_new, x_fixed_new = None))]
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_rand_new: &Bound<'py, PyAny>,
        x_fixed_new: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xrh = Array2F64::extract(x_rand_new)?;
        let xr_ref = xrh.as_mat_ref()?;
        let xfh = match x_fixed_new {
            Some(xf) => Some(Array2F64::extract(xf)?),
            None => None,
        };
        let xf_ref = match &xfh {
            Some(h) => Some(h.as_mat_ref()?),
            None => None,
        };
        let inner = &self.inner;
        let probs = py
            .detach(|| inner.predict_proba(xf_ref, xr_ref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, probs.as_ref())
    }

    #[pyo3(signature = (price_kind = "fixed", price_index = 0))]
    fn wtp<'py>(
        &self,
        py: Python<'py>,
        price_kind: &str,
        price_index: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pp = match price_kind.to_ascii_lowercase().as_str() {
            "fixed" => PriceParam::Fixed(price_index),
            "random" => PriceParam::Random(price_index),
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid price_kind `{other}` (expected 'fixed' or 'random')"
                )));
            }
        };
        let inner = &self.inner;
        let rep = py.detach(|| inner.wtp(pp)).map_err(so_err_to_py)?;
        wtp_report_to_pydict(py, rep)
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary().to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "MixedLogitResult(n_individuals={}, n_occasions={}, n_alts={}, correlated={}, converged={})",
            self.inner.n_individuals,
            self.inner.n_occasions,
            self.inner.n_alts,
            self.inner.correlated,
            self.inner.converged,
        )
    }
}

/// Fit Mixed Logit (Random-Parameters Logit) via Halton QMC Simulated Maximum Likelihood (Train 2009).
#[pyfunction]
#[pyo3(signature = (
    x_rand,
    choices,
    n_alts,
    x_fixed = None,
    individual_ids = None,
    random_dists = None,
    correlated = false,
    n_draws = 200,
    drop_init = 10,
    scramble_seed = None,
    max_iter = 400,
    tol = 1e-7,
    alpha = 0.05,
    fixed_names = None,
    rand_names = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full MixedLogitConfig surface"
)]
fn fit_mixed_logit<'py>(
    py: Python<'py>,
    x_rand: &Bound<'py, PyAny>,
    choices: &Bound<'py, PyAny>,
    n_alts: usize,
    x_fixed: Option<&Bound<'py, PyAny>>,
    individual_ids: Option<&Bound<'py, PyAny>>,
    random_dists: Option<Vec<String>>,
    correlated: bool,
    n_draws: usize,
    drop_init: usize,
    scramble_seed: Option<u64>,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    fixed_names: Option<Vec<String>>,
    rand_names: Option<Vec<String>>,
) -> PyResult<PyMixedLogitResult> {
    let xrh = Array2F64::extract(x_rand)?;
    let xr_ref = xrh.as_mat_ref()?;
    let xfh = match x_fixed {
        Some(xf) => Some(Array2F64::extract(xf)?),
        None => None,
    };
    let xf_ref = match &xfh {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let ch = extract_usize_vec(choices)?;
    let ind_ids = match individual_ids {
        Some(ids) => Some(extract_usize_vec(ids)?),
        None => None,
    };
    let dists: Vec<RandomCoefDist> = match random_dists {
        Some(ds) => ds
            .iter()
            .map(|s| parse_random_coef_dist(s))
            .collect::<PyResult<Vec<_>>>()?,
        None => Vec::new(),
    };
    let cfg = MixedLogitConfig {
        random_dists: dists,
        correlated,
        n_draws,
        drop_init,
        scramble_seed,
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: tol * 1e-4,
            x_tol: tol * 1e-4,
        },
        alpha,
    };
    let fit = py
        .detach(|| {
            MixedLogitModel::fit(
                xf_ref,
                xr_ref,
                &ch,
                n_alts,
                ind_ids.as_deref(),
                &cfg,
                fixed_names.as_deref(),
                rand_names.as_deref(),
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyMixedLogitResult { inner: fit })
}

// ============================================================================
// Track 4 Slice 4B: High-Dimensional (GroupLasso, SGL, FusedLasso, SCAD/MCP,
//                   Fixed-X/Model-X Knockoffs, Polyhedral Selective Inference)
//                   & Functional Data Analysis (FPCA, PACE, SoFR, FoSR,
//                   Functional Depth, Landmark & SRVF Registration)
// ============================================================================

fn parse_penalized_loss(name: &str) -> PyResult<PenalizedLoss> {
    match name.to_ascii_lowercase().as_str() {
        "squared" | "gaussian" | "ls" | "mse" => Ok(PenalizedLoss::Squared),
        "logistic" | "binomial" | "logit" => Ok(PenalizedLoss::Logistic),
        other => Err(PyValueError::new_err(format!(
            "invalid penalized loss `{other}` (expected 'squared' or 'logistic')"
        ))),
    }
}

fn penalized_loss_str(loss: PenalizedLoss) -> &'static str {
    match loss {
        PenalizedLoss::Squared => "squared",
        PenalizedLoss::Logistic => "logistic",
    }
}

fn parse_fused_lasso_solver(name: &str) -> PyResult<FusedLassoSolver> {
    match name.to_ascii_lowercase().as_str() {
        "admm" => Ok(FusedLassoSolver::Admm),
        "fista" => Ok(FusedLassoSolver::Fista),
        other => Err(PyValueError::new_err(format!(
            "invalid fused lasso solver `{other}` (expected 'admm' or 'fista')"
        ))),
    }
}

fn parse_nonconvex_method(name: &str) -> PyResult<NonconvexMethod> {
    match name.to_ascii_lowercase().as_str() {
        "cd" | "coordinate_descent" | "coordinate-descent" => {
            Ok(NonconvexMethod::CoordinateDescent)
        }
        "lla" => Ok(NonconvexMethod::Lla),
        other => Err(PyValueError::new_err(format!(
            "invalid nonconvex method `{other}` (expected 'coordinate_descent' or 'lla')"
        ))),
    }
}

fn nonconvex_penalty_str(p: NonconvexPenalty) -> &'static str {
    match p {
        NonconvexPenalty::Scad => "scad",
        NonconvexPenalty::Mcp => "mcp",
    }
}

fn parse_knockoff_method(name: &str) -> PyResult<KnockoffMethod> {
    match name.to_ascii_lowercase().as_str() {
        "equi" => Ok(KnockoffMethod::Equi),
        "sdp" => Ok(KnockoffMethod::Sdp),
        "asdp" => Ok(KnockoffMethod::Asdp),
        other => Err(PyValueError::new_err(format!(
            "invalid knockoff method `{other}` (expected 'equi', 'sdp', or 'asdp')"
        ))),
    }
}

fn parse_knockoff_stat(name: &str) -> PyResult<KnockoffStat> {
    match name.to_ascii_lowercase().as_str() {
        "lasso_coef_diff" | "lasso-coef-diff" | "lcd" => Ok(KnockoffStat::LassoCoefDiff),
        "lasso_signed_max" | "lasso-signed-max" | "lsm" => Ok(KnockoffStat::LassoSignedMax),
        other => Err(PyValueError::new_err(format!(
            "invalid knockoff stat `{other}` (expected 'lasso_coef_diff' or 'lasso_signed_max')"
        ))),
    }
}

fn parse_knockoff_fdr_mode(name: &str) -> PyResult<KnockoffFdrMode> {
    match name.to_ascii_lowercase().as_str() {
        "knockoff" => Ok(KnockoffFdrMode::Knockoff),
        "knockoff_plus" | "knockoff+" | "knockoff-plus" | "plus" => {
            Ok(KnockoffFdrMode::KnockoffPlus)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid knockoff fdr_mode `{other}` (expected 'knockoff' or 'knockoff_plus')"
        ))),
    }
}

fn knockoff_fdr_mode_str(m: KnockoffFdrMode) -> &'static str {
    match m {
        KnockoffFdrMode::Knockoff => "knockoff",
        KnockoffFdrMode::KnockoffPlus => "knockoff_plus",
    }
}

fn parse_lasso_lambda_scale(name: &str) -> PyResult<LassoLambdaScale> {
    match name.to_ascii_lowercase().as_str() {
        "normalized_over_n" | "normalized-over-n" | "glmnet" | "over_n" => {
            Ok(LassoLambdaScale::NormalizedOverN)
        }
        "unnormalized_sum_sq" | "unnormalized-sum-sq" | "raw" | "sum_sq" => {
            Ok(LassoLambdaScale::UnnormalizedSumSq)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid lambda_scale `{other}` (expected 'normalized_over_n' or 'unnormalized_sum_sq')"
        ))),
    }
}

fn parse_quadrature_rule(name: &str) -> PyResult<QuadratureRule> {
    match name.to_ascii_lowercase().as_str() {
        "trapezoidal" | "trapz" | "trapezoid" => Ok(QuadratureRule::Trapezoidal),
        "simpson" | "simpsons" => Ok(QuadratureRule::Simpson),
        other => Err(PyValueError::new_err(format!(
            "invalid quadrature rule `{other}` (expected 'trapezoidal' or 'simpson')"
        ))),
    }
}

/// Extract feature groups from either a partition of index lists (`[[0, 1], [2, 3]]`)
/// or a 1D per-feature integer group-label vector (`[0, 0, 1, 1]` or `[1, 1, 2, 2]`).
fn extract_group_partition(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    if let Ok(labels) = extract_usize_vec(obj) {
        let mut map: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (j, &lbl) in labels.iter().enumerate() {
            map.entry(lbl).or_default().push(j);
        }
        return Ok(map.into_values().collect());
    }
    extract_usize_nested_list(obj, "groups")
}

/// Frozen Group Lasso result handle returned by `fit_group_lasso`.
#[derive(Clone)]
#[pyclass(
    frozen,
    mapping,
    skip_from_py_object,
    name = "GroupLassoResult",
    module = "statoxide.reg"
)]
pub(crate) struct PyGroupLassoResult {
    inner: GroupLassoFit,
}

impl PyReadonlyMapping for PyGroupLassoResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("intercept", self.inner.intercept)?;
        out.set_item(
            "coefficients",
            PyArray1::from_slice(py, &self.inner.coefficients),
        )?;
        out.set_item("lambda_", self.inner.lambda)?;
        out.set_item("loss", penalized_loss_str(self.inner.loss))?;
        out.set_item("groups", self.inner.groups.clone())?;
        out.set_item("objective", self.inner.objective)?;
        out.set_item("max_kkt_violation", self.inner.max_kkt_violation)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item(
            "active_groups",
            vec_usize_to_pyarray1(py, self.inner.active_groups())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyGroupLassoResult {
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.coefficients)
    }
    #[getter]
    fn lambda_(&self) -> f64 {
        self.inner.lambda
    }
    #[getter]
    fn loss(&self) -> &'static str {
        penalized_loss_str(self.inner.loss)
    }
    #[getter]
    fn groups(&self) -> Vec<Vec<usize>> {
        self.inner.groups.clone()
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
    }
    #[getter]
    fn max_kkt_violation(&self) -> f64 {
        self.inner.max_kkt_violation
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
    fn active_groups<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.active_groups())
    }

    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_linear(xref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let preds = py.detach(|| inner.predict(xref)).map_err(so_err_to_py)?;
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }
    fn __repr__(&self) -> String {
        format!(
            "GroupLassoResult(lambda_={:.6}, loss='{}', n_groups={}, active={}, converged={})",
            self.inner.lambda,
            penalized_loss_str(self.inner.loss),
            self.inner.groups.len(),
            self.inner.active_groups().len(),
            self.inner.converged,
        )
    }
}

/// Frozen Group Lasso path result handle returned by `fit_group_lasso_path`.
#[pyclass(
    frozen,
    mapping,
    name = "GroupLassoPathResult",
    module = "statoxide.reg"
)]
pub(crate) struct PyGroupLassoPathResult {
    inner: GroupLassoPathFit,
}

impl PyReadonlyMapping for PyGroupLassoPathResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.inner.lambdas))?;
        let flist = PyList::empty(py);
        for f in &self.inner.fits {
            flist.append(Py::new(py, PyGroupLassoResult { inner: f.clone() })?)?;
        }
        out.set_item("fits", flist)?;
        Ok(out)
    }
}

#[pymethods]
impl PyGroupLassoPathResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas)
    }
    #[getter]
    fn fits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let flist = PyList::empty(py);
        for f in &self.inner.fits {
            flist.append(Py::new(py, PyGroupLassoResult { inner: f.clone() })?)?;
        }
        Ok(flist)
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
            "GroupLassoPathResult(n_lambdas={})",
            self.inner.lambdas.len()
        )
    }
}

/// Frozen Group Lasso cross-validation result handle returned by `fit_group_lasso_cv`.
#[pyclass(frozen, mapping, name = "GroupLassoCvResult", module = "statoxide.reg")]
pub(crate) struct PyGroupLassoCvResult {
    inner: GroupLassoCvFit,
}

impl PyReadonlyMapping for PyGroupLassoCvResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.inner.lambdas))?;
        out.set_item(
            "mean_cv_loss",
            PyArray1::from_slice(py, &self.inner.mean_cv_loss),
        )?;
        out.set_item(
            "se_cv_loss",
            PyArray1::from_slice(py, &self.inner.se_cv_loss),
        )?;
        out.set_item("lambda_min", self.inner.lambda_min)?;
        out.set_item("lambda_1se", self.inner.lambda_1se)?;
        out.set_item(
            "best_fit",
            Py::new(
                py,
                PyGroupLassoResult {
                    inner: self.inner.best_fit.clone(),
                },
            )?,
        )?;
        out.set_item(
            "fit_1se",
            Py::new(
                py,
                PyGroupLassoResult {
                    inner: self.inner.fit_1se.clone(),
                },
            )?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyGroupLassoCvResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas)
    }
    #[getter]
    fn mean_cv_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.mean_cv_loss)
    }
    #[getter]
    fn se_cv_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.se_cv_loss)
    }
    #[getter]
    fn lambda_min(&self) -> f64 {
        self.inner.lambda_min
    }
    #[getter]
    fn lambda_1se(&self) -> f64 {
        self.inner.lambda_1se
    }
    #[getter]
    fn best_fit(&self) -> PyGroupLassoResult {
        PyGroupLassoResult {
            inner: self.inner.best_fit.clone(),
        }
    }
    #[getter]
    fn fit_1se(&self) -> PyGroupLassoResult {
        PyGroupLassoResult {
            inner: self.inner.fit_1se.clone(),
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
            "GroupLassoCvResult(lambda_min={:.6}, lambda_1se={:.6}, n_lambdas={})",
            self.inner.lambda_min,
            self.inner.lambda_1se,
            self.inner.lambdas.len(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
    orthonormalize = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GroupLassoConfig lambda_max surface"
)]
fn group_lasso_lambda_max<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
    orthonormalize: bool,
) -> PyResult<f64> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = GroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        group_weights: gw,
        fit_intercept,
        orthonormalize,
        ..GroupLassoConfig::default()
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    py.detach(|| GroupLasso::lambda_max(xref, ys, &grp, &cfg))
        .map_err(so_err_to_py)
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    lambda_,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
    orthonormalize = false,
    max_iter = 10000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GroupLassoConfig surface"
)]
fn fit_group_lasso<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    lambda_: f64,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
    orthonormalize: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyGroupLassoResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = GroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        group_weights: gw,
        fit_intercept,
        orthonormalize,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| GroupLasso::fit(xref, ys, &grp, lambda_, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGroupLassoResult { inner: fit })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    lambdas = None,
    n_lambdas = 40,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
    orthonormalize = false,
    max_iter = 10000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GroupLasso::fit_path surface"
)]
fn fit_group_lasso_path<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_lambdas: usize,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
    orthonormalize: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyGroupLassoPathResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = GroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        group_weights: gw,
        fit_intercept,
        orthonormalize,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let path = py
        .detach(|| GroupLasso::fit_path(xref, ys, &grp, lams.as_deref(), n_lambdas, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGroupLassoPathResult { inner: path })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    lambdas = None,
    n_folds = 5,
    seed = 42,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
    orthonormalize = false,
    max_iter = 10000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GroupLasso::fit_cv surface"
)]
fn fit_group_lasso_cv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_folds: usize,
    seed: u64,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
    orthonormalize: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyGroupLassoCvResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = GroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        group_weights: gw,
        fit_intercept,
        orthonormalize,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cv = py
        .detach(|| GroupLasso::fit_cv(xref, ys, &grp, lams.as_deref(), n_folds, seed, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGroupLassoCvResult { inner: cv })
}

/// Frozen Sparse Group Lasso result handle returned by `fit_sparse_group_lasso`.
#[derive(Clone)]
#[pyclass(
    frozen,
    mapping,
    skip_from_py_object,
    name = "SparseGroupLassoResult",
    module = "statoxide.reg"
)]
pub(crate) struct PySparseGroupLassoResult {
    inner: SparseGroupLassoFit,
}

impl PyReadonlyMapping for PySparseGroupLassoResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("intercept", self.inner.intercept)?;
        out.set_item(
            "coefficients",
            PyArray1::from_slice(py, &self.inner.coefficients),
        )?;
        out.set_item("lambda_", self.inner.lambda)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("loss", penalized_loss_str(self.inner.loss))?;
        out.set_item("groups", self.inner.groups.clone())?;
        out.set_item("objective", self.inner.objective)?;
        out.set_item("max_kkt_violation", self.inner.max_kkt_violation)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        out.set_item(
            "active_groups",
            vec_usize_to_pyarray1(py, self.inner.active_groups())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PySparseGroupLassoResult {
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.coefficients)
    }
    #[getter]
    fn lambda_(&self) -> f64 {
        self.inner.lambda
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    fn loss(&self) -> &'static str {
        penalized_loss_str(self.inner.loss)
    }
    #[getter]
    fn groups(&self) -> Vec<Vec<usize>> {
        self.inner.groups.clone()
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
    }
    #[getter]
    fn max_kkt_violation(&self) -> f64 {
        self.inner.max_kkt_violation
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
    fn active_groups<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.active_groups())
    }

    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_linear(xref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let preds = py.detach(|| inner.predict(xref)).map_err(so_err_to_py)?;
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }
    fn __repr__(&self) -> String {
        format!(
            "SparseGroupLassoResult(lambda_={:.6}, alpha={:.3}, loss='{}', active={}, converged={})",
            self.inner.lambda,
            self.inner.alpha,
            penalized_loss_str(self.inner.loss),
            self.inner.active_groups().len(),
            self.inner.converged,
        )
    }
}

/// Frozen Sparse Group Lasso path result handle.
#[pyclass(
    frozen,
    mapping,
    name = "SparseGroupLassoPathResult",
    module = "statoxide.reg"
)]
pub(crate) struct PySparseGroupLassoPathResult {
    inner: SparseGroupLassoPathFit,
}

impl PyReadonlyMapping for PySparseGroupLassoPathResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.inner.lambdas))?;
        let flist = PyList::empty(py);
        for f in &self.inner.fits {
            flist.append(Py::new(py, PySparseGroupLassoResult { inner: f.clone() })?)?;
        }
        out.set_item("fits", flist)?;
        Ok(out)
    }
}

#[pymethods]
impl PySparseGroupLassoPathResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas)
    }
    #[getter]
    fn fits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let flist = PyList::empty(py);
        for f in &self.inner.fits {
            flist.append(Py::new(py, PySparseGroupLassoResult { inner: f.clone() })?)?;
        }
        Ok(flist)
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
            "SparseGroupLassoPathResult(n_lambdas={})",
            self.inner.lambdas.len()
        )
    }
}

/// Frozen Sparse Group Lasso cross-validation result handle.
#[pyclass(
    frozen,
    mapping,
    name = "SparseGroupLassoCvResult",
    module = "statoxide.reg"
)]
pub(crate) struct PySparseGroupLassoCvResult {
    inner: SparseGroupLassoCvFit,
}

impl PyReadonlyMapping for PySparseGroupLassoCvResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.inner.lambdas))?;
        out.set_item(
            "mean_cv_loss",
            PyArray1::from_slice(py, &self.inner.mean_cv_loss),
        )?;
        out.set_item(
            "se_cv_loss",
            PyArray1::from_slice(py, &self.inner.se_cv_loss),
        )?;
        out.set_item("lambda_min", self.inner.lambda_min)?;
        out.set_item("lambda_1se", self.inner.lambda_1se)?;
        out.set_item(
            "best_fit",
            Py::new(
                py,
                PySparseGroupLassoResult {
                    inner: self.inner.best_fit.clone(),
                },
            )?,
        )?;
        out.set_item(
            "fit_1se",
            Py::new(
                py,
                PySparseGroupLassoResult {
                    inner: self.inner.fit_1se.clone(),
                },
            )?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PySparseGroupLassoCvResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas)
    }
    #[getter]
    fn mean_cv_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.mean_cv_loss)
    }
    #[getter]
    fn se_cv_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.se_cv_loss)
    }
    #[getter]
    fn lambda_min(&self) -> f64 {
        self.inner.lambda_min
    }
    #[getter]
    fn lambda_1se(&self) -> f64 {
        self.inner.lambda_1se
    }
    #[getter]
    fn best_fit(&self) -> PySparseGroupLassoResult {
        PySparseGroupLassoResult {
            inner: self.inner.best_fit.clone(),
        }
    }
    #[getter]
    fn fit_1se(&self) -> PySparseGroupLassoResult {
        PySparseGroupLassoResult {
            inner: self.inner.fit_1se.clone(),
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
            "SparseGroupLassoCvResult(lambda_min={:.6}, lambda_1se={:.6}, n_lambdas={})",
            self.inner.lambda_min,
            self.inner.lambda_1se,
            self.inner.lambdas.len(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    alpha = 0.5,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SparseGroupLassoConfig lambda_max surface"
)]
fn sparse_group_lasso_lambda_max<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    alpha: f64,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
) -> PyResult<f64> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = SparseGroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        alpha,
        group_weights: gw,
        fit_intercept,
        ..SparseGroupLassoConfig::default()
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    py.detach(|| SparseGroupLasso::lambda_max(xref, ys, &grp, &cfg))
        .map_err(so_err_to_py)
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    lambda_,
    alpha = 0.5,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
    max_iter = 5000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SparseGroupLassoConfig surface"
)]
fn fit_sparse_group_lasso<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    lambda_: f64,
    alpha: f64,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<PySparseGroupLassoResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = SparseGroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        alpha,
        group_weights: gw,
        fit_intercept,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| SparseGroupLasso::fit(xref, ys, &grp, lambda_, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySparseGroupLassoResult { inner: fit })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    lambdas = None,
    n_lambdas = 30,
    alpha = 0.5,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
    max_iter = 5000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SparseGroupLasso::fit_path surface"
)]
fn fit_sparse_group_lasso_path<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_lambdas: usize,
    alpha: f64,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<PySparseGroupLassoPathResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = SparseGroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        alpha,
        group_weights: gw,
        fit_intercept,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let path = py
        .detach(|| SparseGroupLasso::fit_path(xref, ys, &grp, lams.as_deref(), n_lambdas, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySparseGroupLassoPathResult { inner: path })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    groups,
    lambdas = None,
    n_folds = 5,
    seed = 42,
    alpha = 0.5,
    loss = "squared",
    group_weights = None,
    fit_intercept = true,
    max_iter = 5000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SparseGroupLasso::fit_cv surface"
)]
fn fit_sparse_group_lasso_cv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    groups: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_folds: usize,
    seed: u64,
    alpha: f64,
    loss: &str,
    group_weights: Option<&Bound<'py, PyAny>>,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> PyResult<PySparseGroupLassoCvResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let grp = extract_group_partition(groups)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let gw = match group_weights {
        Some(w) => Some(Array1F64::extract(w)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = SparseGroupLassoConfig {
        loss: parse_penalized_loss(loss)?,
        alpha,
        group_weights: gw,
        fit_intercept,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cv = py
        .detach(|| SparseGroupLasso::fit_cv(xref, ys, &grp, lams.as_deref(), n_folds, seed, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySparseGroupLassoCvResult { inner: cv })
}

/// Exact O(n) 1D Fused Lasso Signal Approximator (Condat 2013 taut-string DP + soft-thresholding).
#[pyfunction]
#[pyo3(signature = (y, lambda_1 = 0.0, lambda_2 = 0.1))]
fn flsa_1d<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    lambda_1: f64,
    lambda_2: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| core_flsa_1d(ys, lambda_1, lambda_2))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

/// Frozen Fused Lasso regression result handle.
#[pyclass(frozen, mapping, name = "FusedLassoResult", module = "statoxide.reg")]
pub(crate) struct PyFusedLassoResult {
    inner: FusedLassoFit,
}

impl PyReadonlyMapping for PyFusedLassoResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("intercept", self.inner.intercept)?;
        out.set_item(
            "coefficients",
            PyArray1::from_slice(py, &self.inner.coefficients),
        )?;
        out.set_item("lambda_1", self.inner.lambda_1)?;
        out.set_item("lambda_2", self.inner.lambda_2)?;
        out.set_item("objective", self.inner.objective)?;
        out.set_item("primal_residual", self.inner.primal_residual)?;
        out.set_item("dual_residual", self.inner.dual_residual)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

#[pymethods]
impl PyFusedLassoResult {
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.coefficients)
    }
    #[getter]
    fn lambda_1(&self) -> f64 {
        self.inner.lambda_1
    }
    #[getter]
    fn lambda_2(&self) -> f64 {
        self.inner.lambda_2
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
    }
    #[getter]
    fn primal_residual(&self) -> f64 {
        self.inner.primal_residual
    }
    #[getter]
    fn dual_residual(&self) -> f64 {
        self.inner.dual_residual
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let preds = py.detach(|| inner.predict(xref)).map_err(so_err_to_py)?;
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }
    fn __repr__(&self) -> String {
        format!(
            "FusedLassoResult(lambda_1={:.6}, lambda_2={:.6}, p={}, converged={})",
            self.inner.lambda_1,
            self.inner.lambda_2,
            self.inner.coefficients.len(),
            self.inner.converged,
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambda_1 = 0.0,
    lambda_2 = 0.1,
    fit_intercept = true,
    solver = "admm",
    rho = None,
    max_iter = 5000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches FusedLassoConfig surface"
)]
fn fit_fused_lasso<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambda_1: f64,
    lambda_2: f64,
    fit_intercept: bool,
    solver: &str,
    rho: Option<f64>,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyFusedLassoResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cfg = FusedLassoConfig {
        lambda_1,
        lambda_2,
        fit_intercept,
        solver: parse_fused_lasso_solver(solver)?,
        rho,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| FusedLasso::fit(xref, ys, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyFusedLassoResult { inner: fit })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    penalty_matrix,
    lambda_1 = 0.0,
    lambda_2 = 0.1,
    fit_intercept = true,
    rho = None,
    max_iter = 5000,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches FusedLasso::fit_graph surface"
)]
fn fit_fused_lasso_graph<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    penalty_matrix: &Bound<'py, PyAny>,
    lambda_1: f64,
    lambda_2: f64,
    fit_intercept: bool,
    rho: Option<f64>,
    max_iter: usize,
    tol: f64,
) -> PyResult<PyFusedLassoResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let dh = Array2F64::extract(penalty_matrix)?;
    let cfg = FusedLassoConfig {
        lambda_1,
        lambda_2,
        fit_intercept,
        solver: FusedLassoSolver::Admm,
        rho,
        max_iter,
        tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let dref = dh.as_mat_ref()?;
    let fit = py
        .detach(|| FusedLasso::fit_graph(xref, ys, dref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyFusedLassoResult { inner: fit })
}

/// Frozen nonconvex penalized regression (SCAD / MCP) result handle.
#[derive(Clone)]
#[pyclass(
    frozen,
    mapping,
    skip_from_py_object,
    name = "NonconvexResult",
    module = "statoxide.reg"
)]
pub(crate) struct PyNonconvexResult {
    inner: NonconvexFit,
}

impl PyReadonlyMapping for PyNonconvexResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("penalty", nonconvex_penalty_str(self.inner.penalty))?;
        out.set_item("intercept", self.inner.intercept)?;
        out.set_item(
            "coefficients",
            PyArray1::from_slice(py, &self.inner.coefficients),
        )?;
        out.set_item("lambda_", self.inner.lambda)?;
        out.set_item("gamma", self.inner.gamma)?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("loss", penalized_loss_str(self.inner.loss))?;
        out.set_item("objective", self.inner.objective)?;
        out.set_item("is_locally_convex", self.inner.is_locally_convex)?;
        out.set_item("min_active_hessian_eig", self.inner.min_active_hessian_eig)?;
        out.set_item("hbic", self.inner.hbic)?;
        out.set_item("iterations", self.inner.iterations)?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

#[pymethods]
impl PyNonconvexResult {
    #[getter]
    fn penalty(&self) -> &'static str {
        nonconvex_penalty_str(self.inner.penalty)
    }
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.coefficients)
    }
    #[getter]
    fn lambda_(&self) -> f64 {
        self.inner.lambda
    }
    #[getter]
    fn gamma(&self) -> f64 {
        self.inner.gamma
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    fn loss(&self) -> &'static str {
        penalized_loss_str(self.inner.loss)
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
    }
    #[getter]
    fn is_locally_convex(&self) -> bool {
        self.inner.is_locally_convex
    }
    #[getter]
    fn min_active_hessian_eig(&self) -> f64 {
        self.inner.min_active_hessian_eig
    }
    #[getter]
    fn hbic(&self) -> f64 {
        self.inner.hbic
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.inner.iterations
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let preds = py
            .detach(|| inner.predict_linear(xref))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let preds = py.detach(|| inner.predict(xref)).map_err(so_err_to_py)?;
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }
    fn __repr__(&self) -> String {
        format!(
            "NonconvexResult(penalty='{}', lambda_={:.6}, gamma={:.3}, hbic={:.4}, converged={})",
            nonconvex_penalty_str(self.inner.penalty),
            self.inner.lambda,
            self.inner.gamma,
            self.inner.hbic,
            self.inner.converged,
        )
    }
}

/// Frozen nonconvex regularization path result handle (SCAD / MCP).
#[pyclass(
    frozen,
    mapping,
    name = "NonconvexPathResult",
    module = "statoxide.reg"
)]
pub(crate) struct PyNonconvexPathResult {
    inner: NonconvexPathFit,
}

impl PyReadonlyMapping for PyNonconvexPathResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.inner.lambdas))?;
        let flist = PyList::empty(py);
        for f in &self.inner.fits {
            flist.append(Py::new(py, PyNonconvexResult { inner: f.clone() })?)?;
        }
        out.set_item("fits", flist)?;
        out.set_item("convex_min_idx", self.inner.convex_min_idx)?;
        out.set_item("hbic_best_idx", self.inner.hbic_best_idx)?;
        Ok(out)
    }
}

#[pymethods]
impl PyNonconvexPathResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas)
    }
    #[getter]
    fn fits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let flist = PyList::empty(py);
        for f in &self.inner.fits {
            flist.append(Py::new(py, PyNonconvexResult { inner: f.clone() })?)?;
        }
        Ok(flist)
    }
    #[getter]
    fn convex_min_idx(&self) -> Option<usize> {
        self.inner.convex_min_idx
    }
    #[getter]
    fn hbic_best_idx(&self) -> usize {
        self.inner.hbic_best_idx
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
            "NonconvexPathResult(n_lambdas={}, hbic_best_idx={})",
            self.inner.lambdas.len(),
            self.inner.hbic_best_idx,
        )
    }
}

/// Frozen nonconvex cross-validation result handle (SCAD / MCP).
#[pyclass(frozen, mapping, name = "NonconvexCvResult", module = "statoxide.reg")]
pub(crate) struct PyNonconvexCvResult {
    inner: NonconvexCvFit,
}

impl PyReadonlyMapping for PyNonconvexCvResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("lambdas", PyArray1::from_slice(py, &self.inner.lambdas))?;
        out.set_item(
            "mean_cv_loss",
            PyArray1::from_slice(py, &self.inner.mean_cv_loss),
        )?;
        out.set_item(
            "se_cv_loss",
            PyArray1::from_slice(py, &self.inner.se_cv_loss),
        )?;
        out.set_item("lambda_min", self.inner.lambda_min)?;
        out.set_item("lambda_1se", self.inner.lambda_1se)?;
        out.set_item(
            "best_fit",
            Py::new(
                py,
                PyNonconvexResult {
                    inner: self.inner.best_fit.clone(),
                },
            )?,
        )?;
        out.set_item(
            "fit_1se",
            Py::new(
                py,
                PyNonconvexResult {
                    inner: self.inner.fit_1se.clone(),
                },
            )?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyNonconvexCvResult {
    #[getter]
    fn lambdas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lambdas)
    }
    #[getter]
    fn mean_cv_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.mean_cv_loss)
    }
    #[getter]
    fn se_cv_loss<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.se_cv_loss)
    }
    #[getter]
    fn lambda_min(&self) -> f64 {
        self.inner.lambda_min
    }
    #[getter]
    fn lambda_1se(&self) -> f64 {
        self.inner.lambda_1se
    }
    #[getter]
    fn best_fit(&self) -> PyNonconvexResult {
        PyNonconvexResult {
            inner: self.inner.best_fit.clone(),
        }
    }
    #[getter]
    fn fit_1se(&self) -> PyNonconvexResult {
        PyNonconvexResult {
            inner: self.inner.fit_1se.clone(),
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
            "NonconvexCvResult(lambda_min={:.6}, lambda_1se={:.6}, n_lambdas={})",
            self.inner.lambda_min,
            self.inner.lambda_1se,
            self.inner.lambdas.len(),
        )
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared NonconvexConfig builder for SCAD and MCP bindings"
)]
fn build_nonconvex_config(
    loss: &str,
    method: &str,
    gamma: Option<f64>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    lla_steps: usize,
    tol: f64,
) -> PyResult<NonconvexConfig> {
    Ok(NonconvexConfig {
        loss: parse_penalized_loss(loss)?,
        method: parse_nonconvex_method(method)?,
        gamma,
        alpha,
        fit_intercept,
        max_iter,
        lla_steps,
        tol,
    })
}

#[pyfunction]
#[pyo3(signature = (x, y, loss = "squared", alpha = 1.0, fit_intercept = true))]
fn scad_lambda_max<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    loss: &str,
    alpha: f64,
    fit_intercept: bool,
) -> PyResult<f64> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cfg = NonconvexConfig {
        loss: parse_penalized_loss(loss)?,
        alpha,
        fit_intercept,
        ..NonconvexConfig::default()
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    py.detach(|| ScadRegression::lambda_max(xref, ys, &cfg))
        .map_err(so_err_to_py)
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambda_,
    loss = "squared",
    method = "coordinate_descent",
    gamma = None,
    alpha = 1.0,
    fit_intercept = true,
    max_iter = 10000,
    lla_steps = 3,
    tol = 1e-8,
))]
#[allow(clippy::too_many_arguments, reason = "matches NonconvexConfig surface")]
fn fit_scad<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambda_: f64,
    loss: &str,
    method: &str,
    gamma: Option<f64>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    lla_steps: usize,
    tol: f64,
) -> PyResult<PyNonconvexResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cfg = build_nonconvex_config(
        loss,
        method,
        gamma,
        alpha,
        fit_intercept,
        max_iter,
        lla_steps,
        tol,
    )?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| ScadRegression::fit(xref, ys, lambda_, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyNonconvexResult { inner: fit })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambdas = None,
    n_lambdas = 50,
    loss = "squared",
    method = "coordinate_descent",
    gamma = None,
    alpha = 1.0,
    fit_intercept = true,
    max_iter = 10000,
    lla_steps = 3,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ScadRegression::fit_path surface"
)]
fn fit_scad_path<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_lambdas: usize,
    loss: &str,
    method: &str,
    gamma: Option<f64>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    lla_steps: usize,
    tol: f64,
) -> PyResult<PyNonconvexPathResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = build_nonconvex_config(
        loss,
        method,
        gamma,
        alpha,
        fit_intercept,
        max_iter,
        lla_steps,
        tol,
    )?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let path = py
        .detach(|| ScadRegression::fit_path(xref, ys, lams.as_deref(), n_lambdas, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyNonconvexPathResult { inner: path })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambdas = None,
    n_folds = 5,
    seed = 42,
    loss = "squared",
    method = "coordinate_descent",
    gamma = None,
    alpha = 1.0,
    fit_intercept = true,
    max_iter = 10000,
    lla_steps = 3,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ScadRegression::fit_cv surface"
)]
fn fit_scad_cv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_folds: usize,
    seed: u64,
    loss: &str,
    method: &str,
    gamma: Option<f64>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    lla_steps: usize,
    tol: f64,
) -> PyResult<PyNonconvexCvResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = build_nonconvex_config(
        loss,
        method,
        gamma,
        alpha,
        fit_intercept,
        max_iter,
        lla_steps,
        tol,
    )?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cv = py
        .detach(|| ScadRegression::fit_cv(xref, ys, lams.as_deref(), n_folds, seed, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyNonconvexCvResult { inner: cv })
}

#[pyfunction]
#[pyo3(signature = (x, y, loss = "squared", alpha = 1.0, fit_intercept = true))]
fn mcp_lambda_max<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    loss: &str,
    alpha: f64,
    fit_intercept: bool,
) -> PyResult<f64> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cfg = NonconvexConfig {
        loss: parse_penalized_loss(loss)?,
        alpha,
        fit_intercept,
        ..NonconvexConfig::default()
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    py.detach(|| McpRegression::lambda_max(xref, ys, &cfg))
        .map_err(so_err_to_py)
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambda_,
    loss = "squared",
    method = "coordinate_descent",
    gamma = None,
    alpha = 1.0,
    fit_intercept = true,
    max_iter = 10000,
    lla_steps = 3,
    tol = 1e-8,
))]
#[allow(clippy::too_many_arguments, reason = "matches NonconvexConfig surface")]
fn fit_mcp<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambda_: f64,
    loss: &str,
    method: &str,
    gamma: Option<f64>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    lla_steps: usize,
    tol: f64,
) -> PyResult<PyNonconvexResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cfg = build_nonconvex_config(
        loss,
        method,
        gamma,
        alpha,
        fit_intercept,
        max_iter,
        lla_steps,
        tol,
    )?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let fit = py
        .detach(|| McpRegression::fit(xref, ys, lambda_, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyNonconvexResult { inner: fit })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambdas = None,
    n_lambdas = 50,
    loss = "squared",
    method = "coordinate_descent",
    gamma = None,
    alpha = 1.0,
    fit_intercept = true,
    max_iter = 10000,
    lla_steps = 3,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches McpRegression::fit_path surface"
)]
fn fit_mcp_path<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_lambdas: usize,
    loss: &str,
    method: &str,
    gamma: Option<f64>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    lla_steps: usize,
    tol: f64,
) -> PyResult<PyNonconvexPathResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = build_nonconvex_config(
        loss,
        method,
        gamma,
        alpha,
        fit_intercept,
        max_iter,
        lla_steps,
        tol,
    )?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let path = py
        .detach(|| McpRegression::fit_path(xref, ys, lams.as_deref(), n_lambdas, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyNonconvexPathResult { inner: path })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambdas = None,
    n_folds = 5,
    seed = 42,
    loss = "squared",
    method = "coordinate_descent",
    gamma = None,
    alpha = 1.0,
    fit_intercept = true,
    max_iter = 10000,
    lla_steps = 3,
    tol = 1e-8,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches McpRegression::fit_cv surface"
)]
fn fit_mcp_cv<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambdas: Option<&Bound<'py, PyAny>>,
    n_folds: usize,
    seed: u64,
    loss: &str,
    method: &str,
    gamma: Option<f64>,
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    lla_steps: usize,
    tol: f64,
) -> PyResult<PyNonconvexCvResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let lams = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = build_nonconvex_config(
        loss,
        method,
        gamma,
        alpha,
        fit_intercept,
        max_iter,
        lla_steps,
        tol,
    )?;
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cv = py
        .detach(|| McpRegression::fit_cv(xref, ys, lams.as_deref(), n_folds, seed, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyNonconvexCvResult { inner: cv })
}

/// Frozen Fixed-X / Model-X Knockoff selection result handle.
#[pyclass(frozen, mapping, name = "KnockoffResult", module = "statoxide.reg")]
pub(crate) struct PyKnockoffResult {
    inner: KnockoffResult,
}

impl PyReadonlyMapping for PyKnockoffResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "selected",
            vec_usize_to_pyarray1(py, self.inner.selected.clone())?,
        )?;
        out.set_item("w_stats", PyArray1::from_slice(py, &self.inner.w_stats))?;
        out.set_item("threshold", self.inner.threshold)?;
        out.set_item("s_vec", PyArray1::from_slice(py, &self.inner.s_vec))?;
        out.set_item("x_tilde", mat_to_pyarray2(py, self.inner.x_tilde.as_ref())?)?;
        out.set_item("fdr", self.inner.fdr)?;
        out.set_item("fdr_mode", knockoff_fdr_mode_str(self.inner.fdr_mode))?;
        Ok(out)
    }
}

#[pymethods]
impl PyKnockoffResult {
    #[getter]
    fn selected<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.selected.clone())
    }
    #[getter]
    fn w_stats<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.w_stats)
    }
    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }
    #[getter]
    fn s_vec<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.s_vec)
    }
    #[getter]
    fn x_tilde<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.x_tilde.as_ref())
    }
    #[getter]
    fn fdr(&self) -> f64 {
        self.inner.fdr
    }
    #[getter]
    fn fdr_mode(&self) -> &'static str {
        knockoff_fdr_mode_str(self.inner.fdr_mode)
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
            "KnockoffResult(n_selected={}, p={}, fdr={:.3}, fdr_mode='{}')",
            self.inner.selected.len(),
            self.inner.w_stats.len(),
            self.inner.fdr,
            knockoff_fdr_mode_str(self.inner.fdr_mode),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (sigma, method = "sdp", asdp_max_block = 100))]
fn solve_knockoff_s<'py>(
    py: Python<'py>,
    sigma: &Bound<'py, PyAny>,
    method: &str,
    asdp_max_block: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sh = Array2F64::extract(sigma)?;
    let sref = sh.as_mat_ref()?;
    let m = parse_knockoff_method(method)?;
    let res = py
        .detach(|| core_solve_knockoff_s(sref, m, asdp_max_block))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

#[pyfunction]
#[pyo3(signature = (w_stats, fdr = 0.1, fdr_mode = "knockoff_plus"))]
fn knockoff_threshold<'py>(
    py: Python<'py>,
    w_stats: &Bound<'py, PyAny>,
    fdr: f64,
    fdr_mode: &str,
) -> PyResult<f64> {
    let wh = Array1F64::extract(w_stats)?;
    let ws = wh.as_slice()?;
    let mode = parse_knockoff_fdr_mode(fdr_mode)?;
    py.detach(|| core_knockoff_threshold(ws, fdr, mode))
        .map_err(so_err_to_py)
}

type KnockoffConstructOut<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
#[pyo3(signature = (x, method = "sdp", fit_intercept = true, asdp_max_block = 100, seed = 42))]
fn construct_fixed_x_knockoffs<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    method: &str,
    fit_intercept: bool,
    asdp_max_block: usize,
    seed: u64,
) -> PyResult<KnockoffConstructOut<'py>> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let m = parse_knockoff_method(method)?;
    let (xt, s) = py
        .detach(|| FixedXKnockoffs::construct(xref, m, fit_intercept, asdp_max_block, seed))
        .map_err(so_err_to_py)?;
    Ok((
        mat_to_pyarray2(py, xt.as_ref())?,
        vec_f64_to_pyarray1(py, s),
    ))
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    method = "sdp",
    stat = "lasso_coef_diff",
    fdr_mode = "knockoff_plus",
    fdr = 0.1,
    fit_intercept = true,
    asdp_max_block = 100,
    n_folds = 5,
    seed = 42,
))]
#[allow(clippy::too_many_arguments, reason = "matches KnockoffConfig surface")]
fn fixed_x_knockoffs<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    method: &str,
    stat: &str,
    fdr_mode: &str,
    fdr: f64,
    fit_intercept: bool,
    asdp_max_block: usize,
    n_folds: usize,
    seed: u64,
) -> PyResult<PyKnockoffResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let cfg = KnockoffConfig {
        method: parse_knockoff_method(method)?,
        stat: parse_knockoff_stat(stat)?,
        fdr_mode: parse_knockoff_fdr_mode(fdr_mode)?,
        fdr,
        fit_intercept,
        asdp_max_block,
        n_folds,
        seed,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| FixedXKnockoffs::select(xref, ys, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyKnockoffResult { inner: res })
}

#[pyfunction]
#[pyo3(signature = (x, mu = None, sigma = None, method = "sdp", asdp_max_block = 100, seed = 42))]
fn construct_model_x_knockoffs<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    mu: Option<&Bound<'py, PyAny>>,
    sigma: Option<&Bound<'py, PyAny>>,
    method: &str,
    asdp_max_block: usize,
    seed: u64,
) -> PyResult<KnockoffConstructOut<'py>> {
    let xh = Array2F64::extract(x)?;
    let xref = xh.as_mat_ref()?;
    let mu_vec = match mu {
        Some(m) => Some(Array1F64::extract(m)?.as_slice()?.to_vec()),
        None => None,
    };
    let sig_h = match sigma {
        Some(s) => Some(Array2F64::extract(s)?),
        None => None,
    };
    let sig_ref = match &sig_h {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let m = parse_knockoff_method(method)?;
    let (xt, s) = py
        .detach(|| {
            ModelXKnockoffs::construct(xref, mu_vec.as_deref(), sig_ref, m, asdp_max_block, seed)
        })
        .map_err(so_err_to_py)?;
    Ok((
        mat_to_pyarray2(py, xt.as_ref())?,
        vec_f64_to_pyarray1(py, s),
    ))
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    mu = None,
    sigma = None,
    method = "sdp",
    stat = "lasso_coef_diff",
    fdr_mode = "knockoff_plus",
    fdr = 0.1,
    fit_intercept = true,
    asdp_max_block = 100,
    n_folds = 5,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches ModelXKnockoffs::select surface"
)]
fn model_x_knockoffs<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    mu: Option<&Bound<'py, PyAny>>,
    sigma: Option<&Bound<'py, PyAny>>,
    method: &str,
    stat: &str,
    fdr_mode: &str,
    fdr: f64,
    fit_intercept: bool,
    asdp_max_block: usize,
    n_folds: usize,
    seed: u64,
) -> PyResult<PyKnockoffResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let mu_vec = match mu {
        Some(m) => Some(Array1F64::extract(m)?.as_slice()?.to_vec()),
        None => None,
    };
    let sig_h = match sigma {
        Some(s) => Some(Array2F64::extract(s)?),
        None => None,
    };
    let sig_ref = match &sig_h {
        Some(h) => Some(h.as_mat_ref()?),
        None => None,
    };
    let cfg = KnockoffConfig {
        method: parse_knockoff_method(method)?,
        stat: parse_knockoff_stat(stat)?,
        fdr_mode: parse_knockoff_fdr_mode(fdr_mode)?,
        fdr,
        fit_intercept,
        asdp_max_block,
        n_folds,
        seed,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| ModelXKnockoffs::select(xref, ys, mu_vec.as_deref(), sig_ref, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyKnockoffResult { inner: res })
}

fn selective_rows_to_pylist<'py>(
    py: Python<'py>,
    rows: &[SelectiveInferenceRow],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for r in rows {
        let d = PyDict::new(py);
        d.set_item("feature", r.feature)?;
        d.set_item("estimate", r.estimate)?;
        d.set_item("lasso_coef", r.lasso_coef)?;
        d.set_item("std_error", r.std_error)?;
        d.set_item("v_minus", r.v_minus)?;
        d.set_item("v_plus", r.v_plus)?;
        d.set_item("p_value", r.p_value)?;
        d.set_item("conf_int", conf_int_to_dict(py, r.conf_int)?)?;
        list.append(d)?;
    }
    Ok(list)
}

/// Frozen polyhedral selective inference result handle for Lasso (`selective_inference_lasso`).
#[pyclass(
    frozen,
    mapping,
    name = "SelectiveInferenceResult",
    module = "statoxide.reg"
)]
pub(crate) struct PySelectiveInferenceResult {
    inner: SelectiveInferenceResult,
}

impl PyReadonlyMapping for PySelectiveInferenceResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "active_set",
            vec_usize_to_pyarray1(py, self.inner.active_set.clone())?,
        )?;
        out.set_item("signs", PyArray1::from_slice(py, &self.inner.signs))?;
        out.set_item("lambda_raw", self.inner.lambda_raw)?;
        out.set_item("sigma", self.inner.sigma)?;
        out.set_item("rows", selective_rows_to_pylist(py, &self.inner.rows)?)?;
        Ok(out)
    }
}

#[pymethods]
impl PySelectiveInferenceResult {
    #[getter]
    fn active_set<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        vec_usize_to_pyarray1(py, self.inner.active_set.clone())
    }
    #[getter]
    fn signs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i8>> {
        PyArray1::from_slice(py, &self.inner.signs)
    }
    #[getter]
    fn lambda_raw(&self) -> f64 {
        self.inner.lambda_raw
    }
    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        selective_rows_to_pylist(py, &self.inner.rows)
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
            "SelectiveInferenceResult(n_active={}, lambda_raw={:.6}, sigma={:.4})",
            self.inner.active_set.len(),
            self.inner.lambda_raw,
            self.inner.sigma,
        )
    }
}

/// Frozen general polyhedral selective inference result handle (`selective_inference_polyhedral`).
#[pyclass(
    frozen,
    mapping,
    name = "PolyhedralInferenceResult",
    module = "statoxide.reg"
)]
pub(crate) struct PyPolyhedralInferenceResult {
    inner: PolyhedralInferenceResult,
}

impl PyReadonlyMapping for PyPolyhedralInferenceResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("estimate", self.inner.estimate)?;
        out.set_item("std_error", self.inner.std_error)?;
        out.set_item("v_minus", self.inner.v_minus)?;
        out.set_item("v_plus", self.inner.v_plus)?;
        out.set_item("p_value", self.inner.p_value)?;
        out.set_item("conf_int", conf_int_to_dict(py, self.inner.conf_int)?)?;
        Ok(out)
    }
}

#[pymethods]
impl PyPolyhedralInferenceResult {
    #[getter]
    fn estimate(&self) -> f64 {
        self.inner.estimate
    }
    #[getter]
    fn std_error(&self) -> f64 {
        self.inner.std_error
    }
    #[getter]
    fn v_minus(&self) -> f64 {
        self.inner.v_minus
    }
    #[getter]
    fn v_plus(&self) -> f64 {
        self.inner.v_plus
    }
    #[getter]
    fn p_value(&self) -> f64 {
        self.inner.p_value
    }
    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        conf_int_to_dict(py, self.inner.conf_int)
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
            "PolyhedralInferenceResult(estimate={:.6}, std_error={:.6}, p_value={:.6})",
            self.inner.estimate, self.inner.std_error, self.inner.p_value,
        )
    }
}

#[pyfunction]
#[pyo3(signature = (y, a_mat, b_vec, eta, sigma, alpha = 0.05))]
fn selective_inference_polyhedral<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    a_mat: &Bound<'py, PyAny>,
    b_vec: &Bound<'py, PyAny>,
    eta: &Bound<'py, PyAny>,
    sigma: f64,
    alpha: f64,
) -> PyResult<PyPolyhedralInferenceResult> {
    let yh = Array1F64::extract(y)?;
    let ah = Array2F64::extract(a_mat)?;
    let bh = Array1F64::extract(b_vec)?;
    let eh = Array1F64::extract(eta)?;
    let ys = yh.as_slice()?;
    let aref = ah.as_mat_ref()?;
    let bs = bh.as_slice()?;
    let es = eh.as_slice()?;
    let res = py
        .detach(|| core_selective_inference_polyhedral(ys, aref, bs, es, sigma, alpha))
        .map_err(so_err_to_py)?;
    Ok(PyPolyhedralInferenceResult { inner: res })
}

#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lambda_,
    sigma,
    beta_hat = None,
    lambda_scale = "normalized_over_n",
    fit_intercept = true,
    alpha = 0.05,
    active_tol = 1e-8,
    kkt_tol = 1e-4,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SelectiveInferenceConfig surface"
)]
fn selective_inference_lasso<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    lambda_: f64,
    sigma: f64,
    beta_hat: Option<&Bound<'py, PyAny>>,
    lambda_scale: &str,
    fit_intercept: bool,
    alpha: f64,
    active_tol: f64,
    kkt_tol: f64,
) -> PyResult<PySelectiveInferenceResult> {
    let xh = Array2F64::extract(x)?;
    let yh = Array1F64::extract(y)?;
    let b_vec = match beta_hat {
        Some(b) => Some(Array1F64::extract(b)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = SelectiveInferenceConfig {
        lambda_scale: parse_lasso_lambda_scale(lambda_scale)?,
        fit_intercept,
        alpha,
        active_tol,
        kkt_tol,
    };
    let xref = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let res = py
        .detach(|| core_selective_inference_lasso(xref, ys, lambda_, sigma, b_vec.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySelectiveInferenceResult { inner: res })
}

// ---------- Functional Data Analysis (FDA) ----------

#[pyfunction]
#[pyo3(signature = (grid, rule = "trapezoidal"))]
fn quadrature_weights<'py>(
    py: Python<'py>,
    grid: &Bound<'py, PyAny>,
    rule: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let gh = Array1F64::extract(grid)?;
    let gs = gh.as_slice()?;
    let r = parse_quadrature_rule(rule)?;
    let w = py
        .detach(|| core_quadrature_weights(gs, r))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, w))
}

/// Frozen dense FPCA result handle returned by `fit_fpca`.
#[pyclass(frozen, mapping, name = "FpcaResult", module = "statoxide.reg")]
pub(crate) struct PyFpcaResult {
    inner: FpcaFit,
}

impl PyReadonlyMapping for PyFpcaResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("grid", PyArray1::from_slice(py, &self.inner.grid))?;
        out.set_item("weights", PyArray1::from_slice(py, &self.inner.weights))?;
        out.set_item("mean", PyArray1::from_slice(py, &self.inner.mean))?;
        out.set_item(
            "eigenvalues",
            PyArray1::from_slice(py, &self.inner.eigenvalues),
        )?;
        out.set_item(
            "variance_ratio",
            PyArray1::from_slice(py, &self.inner.variance_ratio),
        )?;
        out.set_item(
            "cumulative_variance_ratio",
            PyArray1::from_slice(py, &self.inner.cumulative_variance_ratio),
        )?;
        out.set_item(
            "eigenfunctions",
            mat_to_pyarray2(py, self.inner.eigenfunctions.as_ref())?,
        )?;
        out.set_item("scores", mat_to_pyarray2(py, self.inner.scores.as_ref())?)?;
        out.set_item(
            "covariance",
            mat_to_pyarray2(py, self.inner.covariance.as_ref())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyFpcaResult {
    #[getter]
    fn grid<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.grid)
    }
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.weights)
    }
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.mean)
    }
    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.eigenvalues)
    }
    #[getter]
    fn variance_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.variance_ratio)
    }
    #[getter]
    fn cumulative_variance_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.cumulative_variance_ratio)
    }
    #[getter]
    fn eigenfunctions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.eigenfunctions.as_ref())
    }
    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.scores.as_ref())
    }
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.covariance.as_ref())
    }
    fn project<'py>(
        &self,
        py: Python<'py>,
        curves: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ch = Array2F64::extract(curves)?;
        let cref = ch.as_mat_ref()?;
        let inner = &self.inner;
        let sc = py.detach(|| inner.project(cref)).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, sc.as_ref())
    }
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let sh = Array2F64::extract(scores)?;
        let sref = sh.as_mat_ref()?;
        let inner = &self.inner;
        let rec = py
            .detach(|| inner.reconstruct(sref))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, rec.as_ref())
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
            "FpcaResult(n_grid={}, n_components={}, n_obs={})",
            self.inner.grid.len(),
            self.inner.eigenvalues.len(),
            self.inner.scores.nrows(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    curves,
    grid,
    n_components = None,
    variance_explained = 0.95,
    smoothing_lambda = 0.0,
    quadrature = "trapezoidal",
))]
fn fit_fpca<'py>(
    py: Python<'py>,
    curves: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    n_components: Option<usize>,
    variance_explained: f64,
    smoothing_lambda: f64,
    quadrature: &str,
) -> PyResult<PyFpcaResult> {
    let ch = Array2F64::extract(curves)?;
    let gh = Array1F64::extract(grid)?;
    let cfg = FpcaConfig {
        n_components,
        variance_explained,
        smoothing_lambda,
        quadrature: parse_quadrature_rule(quadrature)?,
    };
    let cref = ch.as_mat_ref()?;
    let gs = gh.as_slice()?;
    let fit = py
        .detach(|| Fpca::fit(cref, gs, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyFpcaResult { inner: fit })
}

/// Frozen PACE sparse irregular FPCA result handle returned by `fit_pace_fpca`.
#[pyclass(frozen, mapping, name = "PaceResult", module = "statoxide.reg")]
pub(crate) struct PyPaceResult {
    inner: PaceFit,
}

impl PyReadonlyMapping for PyPaceResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("grid", PyArray1::from_slice(py, &self.inner.grid))?;
        out.set_item("weights", PyArray1::from_slice(py, &self.inner.weights))?;
        out.set_item("mean", PyArray1::from_slice(py, &self.inner.mean))?;
        out.set_item(
            "eigenvalues",
            PyArray1::from_slice(py, &self.inner.eigenvalues),
        )?;
        out.set_item(
            "variance_ratio",
            PyArray1::from_slice(py, &self.inner.variance_ratio),
        )?;
        out.set_item(
            "eigenfunctions",
            mat_to_pyarray2(py, self.inner.eigenfunctions.as_ref())?,
        )?;
        out.set_item(
            "covariance_psd",
            mat_to_pyarray2(py, self.inner.covariance_psd.as_ref())?,
        )?;
        out.set_item("noise_variance", self.inner.noise_variance)?;
        out.set_item("scores", mat_to_pyarray2(py, self.inner.scores.as_ref())?)?;
        let covs = PyList::empty(py);
        for c in &self.inner.score_covs {
            covs.append(mat_to_pyarray2(py, c.as_ref())?)?;
        }
        out.set_item("score_covs", covs)?;
        out.set_item(
            "reconstructed",
            mat_to_pyarray2(py, self.inner.reconstructed.as_ref())?,
        )?;
        out.set_item(
            "reconstructed_se",
            mat_to_pyarray2(py, self.inner.reconstructed_se.as_ref())?,
        )?;
        Ok(out)
    }
}

#[pymethods]
impl PyPaceResult {
    #[getter]
    fn grid<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.grid)
    }
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.weights)
    }
    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.mean)
    }
    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.eigenvalues)
    }
    #[getter]
    fn variance_ratio<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.variance_ratio)
    }
    #[getter]
    fn eigenfunctions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.eigenfunctions.as_ref())
    }
    #[getter]
    fn covariance_psd<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.covariance_psd.as_ref())
    }
    #[getter]
    fn noise_variance(&self) -> f64 {
        self.inner.noise_variance
    }
    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.scores.as_ref())
    }
    #[getter]
    fn score_covs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let covs = PyList::empty(py);
        for c in &self.inner.score_covs {
            covs.append(mat_to_pyarray2(py, c.as_ref())?)?;
        }
        Ok(covs)
    }
    #[getter]
    fn reconstructed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.reconstructed.as_ref())
    }
    #[getter]
    fn reconstructed_se<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.reconstructed_se.as_ref())
    }

    fn predict_subject<'py>(
        &self,
        py: Python<'py>,
        times: &Bound<'py, PyAny>,
        values: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let curve = SparseCurve {
            times: Array1F64::extract(times)?.as_slice()?.to_vec(),
            values: Array1F64::extract(values)?.as_slice()?.to_vec(),
        };
        let inner = &self.inner;
        let (scores, cov, rec, se) = py
            .detach(|| inner.predict_subject(&curve))
            .map_err(so_err_to_py)?;
        let out = PyDict::new(py);
        out.set_item("scores", vec_f64_to_pyarray1(py, scores))?;
        out.set_item("score_cov", mat_to_pyarray2(py, cov.as_ref())?)?;
        out.set_item("reconstructed", vec_f64_to_pyarray1(py, rec))?;
        out.set_item("reconstructed_se", vec_f64_to_pyarray1(py, se))?;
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
            "PaceResult(n_grid={}, n_components={}, n_subjects={}, noise_variance={:.6})",
            self.inner.grid.len(),
            self.inner.eigenvalues.len(),
            self.inner.scores.nrows(),
            self.inner.noise_variance,
        )
    }
}

fn extract_sparse_curves(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SparseCurve>> {
    let mut out = Vec::new();
    for item in obj.try_iter().map_err(|_| {
        PyTypeError::new_err("subjects must be a sequence of (times, values) or dicts")
    })? {
        let elem = item?;
        if let Ok(d) = elem.cast::<PyDict>() {
            let t_obj = d
                .get_item("times")?
                .ok_or_else(|| PyValueError::new_err("subject dict missing key 'times'"))?;
            let v_obj = d
                .get_item("values")?
                .ok_or_else(|| PyValueError::new_err("subject dict missing key 'values'"))?;
            out.push(SparseCurve {
                times: Array1F64::extract(&t_obj)?.as_slice()?.to_vec(),
                values: Array1F64::extract(&v_obj)?.as_slice()?.to_vec(),
            });
        } else {
            let parts: Vec<Bound<'_, PyAny>> = elem
                .try_iter()
                .map_err(|_| {
                    PyTypeError::new_err("each subject must be a (times, values) pair or dict")
                })?
                .collect::<PyResult<_>>()?;
            if parts.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "subject tuple must have length 2 (times, values), got {}",
                    parts.len()
                )));
            }
            out.push(SparseCurve {
                times: Array1F64::extract(&parts[0])?.as_slice()?.to_vec(),
                values: Array1F64::extract(&parts[1])?.as_slice()?.to_vec(),
            });
        }
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    subjects,
    grid = None,
    grid_size = 51,
    n_components = None,
    variance_explained = 0.95,
    mean_n_basis = 10,
    cov_n_basis = 8,
))]
#[allow(clippy::too_many_arguments, reason = "matches PaceConfig surface")]
fn fit_pace_fpca<'py>(
    py: Python<'py>,
    subjects: &Bound<'py, PyAny>,
    grid: Option<&Bound<'py, PyAny>>,
    grid_size: usize,
    n_components: Option<usize>,
    variance_explained: f64,
    mean_n_basis: usize,
    cov_n_basis: usize,
) -> PyResult<PyPaceResult> {
    let curves = extract_sparse_curves(subjects)?;
    let g_vec = match grid {
        Some(g) => Some(Array1F64::extract(g)?.as_slice()?.to_vec()),
        None => None,
    };
    let cfg = PaceConfig {
        grid: g_vec,
        grid_size,
        n_components,
        variance_explained,
        mean_n_basis,
        cov_n_basis,
    };
    let fit = py
        .detach(|| Fpca::fit_sparse(&curves, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyPaceResult { inner: fit })
}

fn functional_effect_to_pydict<'py>(
    py: Python<'py>,
    eff: &FunctionalEffectFit,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("grid", PyArray1::from_slice(py, &eff.grid))?;
    d.set_item("weights", PyArray1::from_slice(py, &eff.weights))?;
    d.set_item("curve_mean", PyArray1::from_slice(py, &eff.curve_mean))?;
    d.set_item("basis_coefs", PyArray1::from_slice(py, &eff.basis_coefs))?;
    d.set_item("beta", PyArray1::from_slice(py, &eff.beta))?;
    d.set_item("std_errors", PyArray1::from_slice(py, &eff.std_errors))?;
    d.set_item(
        "pointwise_lower",
        PyArray1::from_slice(py, &eff.pointwise_lower),
    )?;
    d.set_item(
        "pointwise_upper",
        PyArray1::from_slice(py, &eff.pointwise_upper),
    )?;
    d.set_item(
        "simultaneous_lower",
        PyArray1::from_slice(py, &eff.simultaneous_lower),
    )?;
    d.set_item(
        "simultaneous_upper",
        PyArray1::from_slice(py, &eff.simultaneous_upper),
    )?;
    d.set_item("simultaneous_crit", eff.simultaneous_crit)?;
    d.set_item("edf", eff.edf)?;
    d.set_item("lambda_", eff.lambda)?;
    let td = PyDict::new(py);
    td.set_item("term_label", &eff.test.term_label)?;
    td.set_item("edf", eff.test.edf)?;
    td.set_item("ref_df", eff.test.ref_df)?;
    td.set_item("stat", eff.test.stat)?;
    td.set_item("p_value", eff.test.p_value)?;
    td.set_item("is_f_test", eff.test.is_f_test)?;
    d.set_item("test", td)?;
    Ok(d)
}

/// Frozen Scalar-on-Function Regression (`SoFR`) result handle returned by `fit_sofr`.
#[pyclass(frozen, mapping, name = "SofrResult", module = "statoxide.reg")]
pub(crate) struct PySofrResult {
    inner: SofrFit,
}

impl PyReadonlyMapping for PySofrResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("intercept", self.inner.intercept)?;
        out.set_item(
            "scalar_coefs",
            PyArray1::from_slice(py, &self.inner.scalar_coefs),
        )?;
        out.set_item(
            "scalar_std_errors",
            PyArray1::from_slice(py, &self.inner.scalar_std_errors),
        )?;
        let elist = PyList::empty(py);
        for eff in &self.inner.functional_effects {
            elist.append(functional_effect_to_pydict(py, eff)?)?;
        }
        out.set_item("functional_effects", elist)?;
        out.set_item("fitted", PyArray1::from_slice(py, &self.inner.fitted))?;
        out.set_item(
            "linear_predictor",
            PyArray1::from_slice(py, &self.inner.linear_predictor),
        )?;
        out.set_item("residuals", PyArray1::from_slice(py, &self.inner.residuals))?;
        out.set_item("scale", self.inner.scale)?;
        out.set_item("edf_total", self.inner.edf_total)?;
        out.set_item("family", format!("{:?}", self.inner.family))?;
        out.set_item("link", format!("{:?}", self.inner.link))?;
        out.set_item("method", gam_smoothing_method_str(self.inner.method))?;
        out.set_item("converged", self.inner.converged)?;
        Ok(out)
    }
}

fn extract_sofr_pred_mats(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Mat<f64>>> {
    if let Ok(a2) = Array2F64::extract(obj) {
        return Ok(vec![a2.as_mat_ref()?.to_owned_mat()]);
    }
    let mut out = Vec::new();
    for item in obj.try_iter().map_err(|_| {
        PyTypeError::new_err("functional_x must be a 2D array or sequence of 2D arrays")
    })? {
        let elem = item?;
        out.push(Array2F64::extract(&elem)?.as_mat_ref()?.to_owned_mat());
    }
    Ok(out)
}

#[pymethods]
impl PySofrResult {
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }
    #[getter]
    fn scalar_coefs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.scalar_coefs)
    }
    #[getter]
    fn scalar_std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.scalar_std_errors)
    }
    #[getter]
    fn functional_effects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let elist = PyList::empty(py);
        for eff in &self.inner.functional_effects {
            elist.append(functional_effect_to_pydict(py, eff)?)?;
        }
        Ok(elist)
    }
    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.fitted)
    }
    #[getter]
    fn linear_predictor<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.linear_predictor)
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.residuals)
    }
    #[getter]
    fn scale(&self) -> f64 {
        self.inner.scale
    }
    #[getter]
    fn edf_total(&self) -> f64 {
        self.inner.edf_total
    }
    #[getter]
    fn family(&self) -> String {
        format!("{:?}", self.inner.family)
    }
    #[getter]
    fn link(&self) -> String {
        format!("{:?}", self.inner.link)
    }
    #[getter]
    fn method(&self) -> &'static str {
        gam_smoothing_method_str(self.inner.method)
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }

    #[pyo3(signature = (functional_x, scalar_x = None))]
    fn predict_linear<'py>(
        &self,
        py: Python<'py>,
        functional_x: &Bound<'py, PyAny>,
        scalar_x: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fmats = extract_sofr_pred_mats(functional_x)?;
        let smat = scalar_x
            .map(|o| extract_mat_2d_or_1d(o, "scalar_x"))
            .transpose()?;
        let inner = &self.inner;
        let preds = py
            .detach(|| {
                let refs: Vec<MatRef<'_, f64>> = fmats.iter().map(Mat::as_ref).collect();
                inner.predict_linear(smat.as_ref().map(Mat::as_ref), &refs)
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[pyo3(signature = (functional_x, scalar_x = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        functional_x: &Bound<'py, PyAny>,
        scalar_x: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let fmats = extract_sofr_pred_mats(functional_x)?;
        let smat = scalar_x
            .map(|o| extract_mat_2d_or_1d(o, "scalar_x"))
            .transpose()?;
        let inner = &self.inner;
        let preds = py
            .detach(|| {
                let refs: Vec<MatRef<'_, f64>> = fmats.iter().map(Mat::as_ref).collect();
                inner.predict(smat.as_ref().map(Mat::as_ref), &refs)
            })
            .map_err(so_err_to_py)?;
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }
    fn __repr__(&self) -> String {
        format!(
            "SofrResult(family={:?}, n_functional={}, edf_total={:.3}, converged={})",
            self.inner.family,
            self.inner.functional_effects.len(),
            self.inner.edf_total,
            self.inner.converged,
        )
    }
}

struct OwnedFunctionalPredictor {
    curves: Mat<f64>,
    grid: Vec<f64>,
    n_basis: usize,
    degree: usize,
    pen_order: usize,
}

fn parse_one_functional_predictor(elem: &Bound<'_, PyAny>) -> PyResult<OwnedFunctionalPredictor> {
    if let Ok(d) = elem.cast::<PyDict>() {
        let c_obj = d
            .get_item("curves")?
            .ok_or_else(|| PyValueError::new_err("functional predictor dict missing 'curves'"))?;
        let g_obj = d
            .get_item("grid")?
            .ok_or_else(|| PyValueError::new_err("functional predictor dict missing 'grid'"))?;
        let n_basis: usize = match d.get_item("n_basis")? {
            Some(v) => v.extract()?,
            None => 15,
        };
        let degree: usize = match d.get_item("degree")? {
            Some(v) => v.extract()?,
            None => 3,
        };
        let pen_order: usize = match d.get_item("pen_order")? {
            Some(v) => v.extract()?,
            None => 2,
        };
        return Ok(OwnedFunctionalPredictor {
            curves: Array2F64::extract(&c_obj)?.as_mat_ref()?.to_owned_mat(),
            grid: Array1F64::extract(&g_obj)?.as_slice()?.to_vec(),
            n_basis,
            degree,
            pen_order,
        });
    }
    let parts: Vec<Bound<'_, PyAny>> = elem
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(
                "functional predictor must be a dict or tuple (curves, grid[, n_basis[, degree[, pen_order]]])",
            )
        })?
        .collect::<PyResult<_>>()?;
    if parts.len() < 2 || parts.len() > 5 {
        return Err(PyValueError::new_err(format!(
            "functional predictor tuple must have 2..=5 elements, got {}",
            parts.len()
        )));
    }
    let curves = Array2F64::extract(&parts[0])?.as_mat_ref()?.to_owned_mat();
    let grid = Array1F64::extract(&parts[1])?.as_slice()?.to_vec();
    let n_basis = if parts.len() >= 3 {
        parts[2].extract::<usize>()?
    } else {
        15
    };
    let degree = if parts.len() >= 4 {
        parts[3].extract::<usize>()?
    } else {
        3
    };
    let pen_order = if parts.len() >= 5 {
        parts[4].extract::<usize>()?
    } else {
        2
    };
    Ok(OwnedFunctionalPredictor {
        curves,
        grid,
        n_basis,
        degree,
        pen_order,
    })
}

fn extract_functional_predictors(
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<OwnedFunctionalPredictor>> {
    if obj.cast::<PyDict>().is_ok() {
        return Ok(vec![parse_one_functional_predictor(obj)?]);
    }
    let parts: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(
                "functional_x must be a (curves, grid) spec or sequence of predictor specs",
            )
        })?
        .collect::<PyResult<_>>()?;
    // Detect single tuple (curves, grid, ...) where parts[0] is a 2D array and parts[1] is a 1D array
    if parts.len() >= 2
        && parts.len() <= 5
        && Array2F64::extract(&parts[0]).is_ok()
        && Array1F64::extract(&parts[1]).is_ok()
    {
        return Ok(vec![parse_one_functional_predictor(obj)?]);
    }
    parts.iter().map(parse_one_functional_predictor).collect()
}

#[pyfunction]
#[pyo3(signature = (
    y,
    functional_x,
    scalar_x = None,
    family = "gaussian",
    link = None,
    method = "reml",
    alpha = 0.05,
    n_sim_draws = 2000,
    seed = 42,
    max_iter = 100,
))]
#[allow(clippy::too_many_arguments, reason = "matches SofrConfig surface")]
fn fit_sofr<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    functional_x: &Bound<'py, PyAny>,
    scalar_x: Option<&Bound<'py, PyAny>>,
    family: &str,
    link: Option<&str>,
    method: &str,
    alpha: f64,
    n_sim_draws: usize,
    seed: u64,
    max_iter: usize,
) -> PyResult<PySofrResult> {
    let yh = Array1F64::extract(y)?;
    let ys = yh.as_slice()?;
    let owned_preds = extract_functional_predictors(functional_x)?;
    let smat = scalar_x
        .map(|o| extract_mat_2d_or_1d(o, "scalar_x"))
        .transpose()?;
    let cfg = SofrConfig {
        family: parse_glm_family(family, 1.0, 1.5)?,
        link: link.map(|s| parse_glm_link(s, None)).transpose()?,
        method: parse_gam_smoothing_method(method)?,
        alpha,
        n_sim_draws,
        seed,
        max_iter,
    };
    let fit = py
        .detach(|| {
            let fp: Vec<FunctionalPredictor<'_>> = owned_preds
                .iter()
                .map(|p| FunctionalPredictor {
                    curves: p.curves.as_ref(),
                    grid: &p.grid,
                    n_basis: p.n_basis,
                    degree: p.degree,
                    pen_order: p.pen_order,
                })
                .collect();
            ScalarOnFunctionReg::fit(ys, smat.as_ref().map(Mat::as_ref), &fp, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PySofrResult { inner: fit })
}

fn fosr_predictor_to_pydict<'py>(
    py: Python<'py>,
    pf: &FosrPredictorFit,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("predictor", pf.predictor)?;
    d.set_item("basis_coefs", PyArray1::from_slice(py, &pf.basis_coefs))?;
    d.set_item("beta", PyArray1::from_slice(py, &pf.beta))?;
    d.set_item("std_errors", PyArray1::from_slice(py, &pf.std_errors))?;
    d.set_item(
        "pointwise_lower",
        PyArray1::from_slice(py, &pf.pointwise_lower),
    )?;
    d.set_item(
        "pointwise_upper",
        PyArray1::from_slice(py, &pf.pointwise_upper),
    )?;
    d.set_item(
        "simultaneous_lower",
        PyArray1::from_slice(py, &pf.simultaneous_lower),
    )?;
    d.set_item(
        "simultaneous_upper",
        PyArray1::from_slice(py, &pf.simultaneous_upper),
    )?;
    d.set_item("simultaneous_crit", pf.simultaneous_crit)?;
    d.set_item("lambda_", pf.lambda)?;
    Ok(d)
}

/// Frozen Function-on-Scalar Regression (`FoSR`) result handle returned by `fit_fosr`.
#[pyclass(frozen, mapping, name = "FosrResult", module = "statoxide.reg")]
pub(crate) struct PyFosrResult {
    inner: FosrFit,
}

impl PyReadonlyMapping for PyFosrResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("grid", PyArray1::from_slice(py, &self.inner.grid))?;
        let plist = PyList::empty(py);
        for pf in &self.inner.predictors {
            plist.append(fosr_predictor_to_pydict(py, pf)?)?;
        }
        out.set_item("predictors", plist)?;
        out.set_item("theta", mat_to_pyarray2(py, self.inner.theta.as_ref())?)?;
        out.set_item(
            "beta_matrix",
            mat_to_pyarray2(py, self.inner.beta_matrix.as_ref())?,
        )?;
        out.set_item("fitted", mat_to_pyarray2(py, self.inner.fitted.as_ref())?)?;
        out.set_item(
            "residuals",
            mat_to_pyarray2(py, self.inner.residuals.as_ref())?,
        )?;
        out.set_item("dispersion", self.inner.dispersion)?;
        out.set_item("residual_nugget", self.inner.residual_nugget)?;
        out.set_item("edf_total", self.inner.edf_total)?;
        Ok(out)
    }
}

#[pymethods]
impl PyFosrResult {
    #[getter]
    fn grid<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.grid)
    }
    #[getter]
    fn predictors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let plist = PyList::empty(py);
        for pf in &self.inner.predictors {
            plist.append(fosr_predictor_to_pydict(py, pf)?)?;
        }
        Ok(plist)
    }
    #[getter]
    fn theta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.theta.as_ref())
    }
    #[getter]
    fn beta_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.beta_matrix.as_ref())
    }
    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.fitted.as_ref())
    }
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.residuals.as_ref())
    }
    #[getter]
    fn dispersion(&self) -> f64 {
        self.inner.dispersion
    }
    #[getter]
    fn residual_nugget(&self) -> f64 {
        self.inner.residual_nugget
    }
    #[getter]
    fn edf_total(&self) -> f64 {
        self.inner.edf_total
    }
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = Array2F64::extract(x_new)?;
        let xref = xh.as_mat_ref()?;
        let inner = &self.inner;
        let pred = py.detach(|| inner.predict(xref)).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, pred.as_ref())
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
            "FosrResult(n_predictors={}, n_grid={}, edf_total={:.3})",
            self.inner.predictors.len(),
            self.inner.grid.len(),
            self.inner.edf_total,
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    y_curves,
    x,
    grid,
    n_basis = 15,
    degree = 3,
    pen_order = 2,
    fpca_variance_explained = 0.99,
    alpha = 0.05,
    n_sim_draws = 2000,
    seed = 42,
))]
#[allow(clippy::too_many_arguments, reason = "matches FosrConfig surface")]
fn fit_fosr<'py>(
    py: Python<'py>,
    y_curves: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    n_basis: usize,
    degree: usize,
    pen_order: usize,
    fpca_variance_explained: f64,
    alpha: f64,
    n_sim_draws: usize,
    seed: u64,
) -> PyResult<PyFosrResult> {
    let yh = Array2F64::extract(y_curves)?;
    let xmat = extract_mat_2d_or_1d(x, "x")?;
    let gh = Array1F64::extract(grid)?;
    let cfg = FosrConfig {
        n_basis,
        degree,
        pen_order,
        fpca_variance_explained,
        alpha,
        n_sim_draws,
        seed,
    };
    let yref = yh.as_mat_ref()?;
    let gs = gh.as_slice()?;
    let fit = py
        .detach(|| FunctionOnScalarReg::fit(yref, xmat.as_ref(), gs, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyFosrResult { inner: fit })
}

#[pyfunction]
#[pyo3(signature = (curves, grid = None))]
fn modified_band_depth<'py>(
    py: Python<'py>,
    curves: &Bound<'py, PyAny>,
    grid: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ch = Array2F64::extract(curves)?;
    let g_vec = match grid {
        Some(g) => Some(Array1F64::extract(g)?.as_slice()?.to_vec()),
        None => None,
    };
    let cref = ch.as_mat_ref()?;
    let res = py
        .detach(|| core_modified_band_depth(cref, g_vec.as_deref()))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

#[pyfunction]
#[pyo3(signature = (curves, grid = None))]
fn fraiman_muniz_depth<'py>(
    py: Python<'py>,
    curves: &Bound<'py, PyAny>,
    grid: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ch = Array2F64::extract(curves)?;
    let g_vec = match grid {
        Some(g) => Some(Array1F64::extract(g)?.as_slice()?.to_vec()),
        None => None,
    };
    let cref = ch.as_mat_ref()?;
    let res = py
        .detach(|| core_fraiman_muniz_depth(cref, g_vec.as_deref()))
        .map_err(so_err_to_py)?;
    Ok(vec_f64_to_pyarray1(py, res))
}

/// Frozen functional curve registration result handle returned by `register_landmark` / `register_srvf`.
#[pyclass(frozen, mapping, name = "RegistrationResult", module = "statoxide.reg")]
pub(crate) struct PyRegistrationResult {
    inner: RegistrationResult,
}

impl PyReadonlyMapping for PyRegistrationResult {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "registered",
            mat_to_pyarray2(py, self.inner.registered.as_ref())?,
        )?;
        out.set_item("warps", mat_to_pyarray2(py, self.inner.warps.as_ref())?)?;
        out.set_item("grid", PyArray1::from_slice(py, &self.inner.grid))?;
        out.set_item("template", PyArray1::from_slice(py, &self.inner.template))?;
        Ok(out)
    }
}

#[pymethods]
impl PyRegistrationResult {
    #[getter]
    fn registered<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.registered.as_ref())
    }
    #[getter]
    fn warps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.warps.as_ref())
    }
    #[getter]
    fn grid<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.grid)
    }
    #[getter]
    fn template<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.template)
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
            "RegistrationResult(n_curves={}, n_grid={})",
            self.inner.registered.nrows(),
            self.inner.grid.len(),
        )
    }
}

#[pyfunction]
fn register_landmark<'py>(
    py: Python<'py>,
    curves: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    landmarks: &Bound<'py, PyAny>,
) -> PyResult<PyRegistrationResult> {
    let ch = Array2F64::extract(curves)?;
    let gh = Array1F64::extract(grid)?;
    let lmat = extract_mat_2d_or_1d(landmarks, "landmarks")?;
    let cref = ch.as_mat_ref()?;
    let gs = gh.as_slice()?;
    let res = py
        .detach(|| core_register_landmark(cref, gs, lmat.as_ref()))
        .map_err(so_err_to_py)?;
    Ok(PyRegistrationResult { inner: res })
}

#[pyfunction]
#[pyo3(signature = (
    curves,
    grid,
    lambda_warp = 0.0,
    max_karcher_iter = 4,
    dp_nbhd = 5,
    tol = 1e-4,
))]
fn register_srvf<'py>(
    py: Python<'py>,
    curves: &Bound<'py, PyAny>,
    grid: &Bound<'py, PyAny>,
    lambda_warp: f64,
    max_karcher_iter: usize,
    dp_nbhd: usize,
    tol: f64,
) -> PyResult<PyRegistrationResult> {
    let ch = Array2F64::extract(curves)?;
    let gh = Array1F64::extract(grid)?;
    let cfg = SrvfConfig {
        lambda_warp,
        max_karcher_iter,
        dp_nbhd,
        tol,
    };
    let cref = ch.as_mat_ref()?;
    let gs = gh.as_slice()?;
    let res = py
        .detach(|| core_register_srvf(cref, gs, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRegistrationResult { inner: res })
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `reg` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "reg")?;
    // Rich result handles
    sub.add_class::<PyLinearResult>()?;
    sub.add_class::<PyGlmResult>()?;
    sub.add_class::<PyGamResult>()?;
    sub.add_class::<PyBamResult>()?;
    sub.add_class::<PyLmmResult>()?;
    sub.add_class::<PyGlmmResult>()?;
    // Track 4 Slice 4A & 4B rich result handles
    sub.add_class::<PyNlsResult>()?;
    sub.add_class::<PyNlmeResult>()?;
    sub.add_class::<PyGamlssResult>()?;
    sub.add_class::<PyNestedLogitResult>()?;
    sub.add_class::<PyMixedLogitResult>()?;
    sub.add_class::<PyGroupLassoResult>()?;
    sub.add_class::<PyGroupLassoPathResult>()?;
    sub.add_class::<PyGroupLassoCvResult>()?;
    sub.add_class::<PySparseGroupLassoResult>()?;
    sub.add_class::<PySparseGroupLassoPathResult>()?;
    sub.add_class::<PySparseGroupLassoCvResult>()?;
    sub.add_class::<PyFusedLassoResult>()?;
    sub.add_class::<PyNonconvexResult>()?;
    sub.add_class::<PyNonconvexPathResult>()?;
    sub.add_class::<PyNonconvexCvResult>()?;
    sub.add_class::<PyKnockoffResult>()?;
    sub.add_class::<PySelectiveInferenceResult>()?;
    sub.add_class::<PyPolyhedralInferenceResult>()?;
    sub.add_class::<PyFpcaResult>()?;
    sub.add_class::<PyPaceResult>()?;
    sub.add_class::<PySofrResult>()?;
    sub.add_class::<PyFosrResult>()?;
    sub.add_class::<PyRegistrationResult>()?;
    // Track 5C: Frozen rich handles for legacy regression & diagnostics endpoints
    sub.add_class::<PyGlsarResult>()?;
    sub.add_class::<PyCr2VcovResult>()?;
    sub.add_class::<PyWildBootstrapResult>()?;
    sub.add_class::<PyDiagnosticTestResult>()?;
    sub.add_class::<PyGeeResult>()?;
    sub.add_class::<PyBinaryChoiceResult>()?;
    sub.add_class::<PyDiscreteChoiceResult>()?;
    sub.add_class::<PyCountModelResult>()?;
    sub.add_class::<PySelectionModelResult>()?;
    sub.add_class::<PyRlmResult>()?;
    sub.add_class::<PyQuantRegResult>()?;
    sub.add_class::<PyRidgeResult>()?;
    sub.add_class::<PyElasticNetResult>()?;
    sub.add_class::<PyDebiasedLassoResult>()?;
    sub.add_class::<PyNonparametricRegResult>()?;
    sub.add_class::<PyGamFormulaResult>()?;
    sub.add_class::<PyRestrictedLsResult>()?;
    sub.add_class::<PyDynamicOlsResult>()?;
    sub.add_class::<PyDeltaMethodResult>()?;
    sub.add_class::<PyInfluenceDiagnosticsResult>()?;
    sub.add_class::<PyAnovaLmResult>()?;
    sub.add_class::<PyBetaRegResult>()?;
    // Linear models & covariance
    sub.add_function(wrap_pyfunction!(fit_ols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ols_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_wls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_glsar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_cr2_vcov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wild_cluster_bootstrap, &sub)?)?;
    // Diagnostics
    sub.add_function(wrap_pyfunction!(breusch_pagan_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(white_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(durbin_watson, &sub)?)?;
    sub.add_function(wrap_pyfunction!(breusch_godfrey_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ramsey_reset_test, &sub)?)?;
    // GLM & GEE
    sub.add_function(wrap_pyfunction!(fit_glm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_glm_formula, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gee, &sub)?)?;
    // Discrete choice, count & selection
    sub.add_function(wrap_pyfunction!(fit_logit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_probit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mnlogit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ordered, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_negbin, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_zip, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_zinb, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_tobit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_heckman, &sub)?)?;
    // Robust & quantile
    sub.add_function(wrap_pyfunction!(fit_rlm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(theil_sen_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_quantreg, &sub)?)?;
    // Mixed effects
    sub.add_function(wrap_pyfunction!(fit_lmm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_glmm, &sub)?)?;
    // Penalized & nonparametric
    sub.add_function(wrap_pyfunction!(fit_ridge_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_elastic_net_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_debiased_lasso, &sub)?)?;
    sub.add_function(wrap_pyfunction!(lowess, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_smoothing_spline, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gam, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_bam, &sub)?)?;
    sub.add_function(wrap_pyfunction!(parse_gam_formula, &sub)?)?;
    // Wave 2 extended bindings (previously unbound + Tier-B)
    sub.add_function(wrap_pyfunction!(fit_hurdle, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_kernel_reg, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_restricted_ls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_rolling_ols, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_recursive_ls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_penalized_logit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ridge, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_ridge_gram, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_ridge_gram_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_elastic_net, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_elastic_net_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_quantreg_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(chow_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(goldfeld_quandt_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(likelihood_ratio_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(delta_method, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_sandwich_vcov, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_sandwich_vcov_from_scores, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ols_influence_diagnostics, &sub)?)?;
    sub.add_function(wrap_pyfunction!(anova_lm_nested, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_beta_reg, &sub)?)?;
    // Track 4 Slice 4A: NLS, NLME, GAMLSS, Nested Logit, Mixed Logit
    sub.add_function(wrap_pyfunction!(fit_nls, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_nlme, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_gamlss, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_nested_logit, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mixed_logit, &sub)?)?;
    // Track 4 Slice 4B: High-Dimensional Penalized, Knockoffs, Selective Inference & FDA
    sub.add_function(wrap_pyfunction!(group_lasso_lambda_max, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_group_lasso, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_group_lasso_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_group_lasso_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sparse_group_lasso_lambda_max, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sparse_group_lasso, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sparse_group_lasso_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sparse_group_lasso_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(flsa_1d, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fused_lasso, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fused_lasso_graph, &sub)?)?;
    sub.add_function(wrap_pyfunction!(scad_lambda_max, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_scad, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_scad_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_scad_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(mcp_lambda_max, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mcp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mcp_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_mcp_cv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(solve_knockoff_s, &sub)?)?;
    sub.add_function(wrap_pyfunction!(knockoff_threshold, &sub)?)?;
    sub.add_function(wrap_pyfunction!(construct_fixed_x_knockoffs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fixed_x_knockoffs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(construct_model_x_knockoffs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(model_x_knockoffs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(selective_inference_polyhedral, &sub)?)?;
    sub.add_function(wrap_pyfunction!(selective_inference_lasso, &sub)?)?;
    sub.add_function(wrap_pyfunction!(quadrature_weights, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fpca, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_pace_fpca, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sofr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_fosr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(modified_band_depth, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fraiman_muniz_depth, &sub)?)?;
    sub.add_function(wrap_pyfunction!(register_landmark, &sub)?)?;
    sub.add_function(wrap_pyfunction!(register_srvf, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.reg", &sub)?;
    Ok(())
}
