//! Python bindings (`statoxide.causal`) for `so-causal`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`), pure-Rust built-in
//! nuisance learner specs (`"ridge"`, `"lasso"`, `"elastic_net"`, `"spline"`, `"tree"`,
//! `"rf"`, `"honest_rf"`, `"gbdt"`, `"logit"`, `"tree_clf"`, `"rf_clf"`, `"gbdt_clf"`,
//! plus dict hyperparameter configs), AND a scikit-learn-compatible Python callback
//! adapter (`PyRegressorFactory` / `PyClassifierFactory`) bridging any Python estimator
//! directly into StatOxide's cross-fitting engines.
//!
//! Covers:
//! - SCM / DoWhy graphical identification (`CausalGraph`, Bayes-Ball, Backdoor, Frontdoor, IV, Shpitser-Pearl `ID`),
//! - Refutation & sensitivity (`e_value`, `cinelli_hazlett_sensitivity`, `benchmark_confounder`,
//!   `placebo_treatment_refuter`, `random_common_cause_refuter`, `data_subset_refuter`,
//!   `bootstrap_refuter`, `dummy_outcome_refuter`),
//! - Classical observational causal estimators (`covariate_balance_smd`, `crump_overlap_mask`,
//!   `fit_matching`, `fit_ipw`, `fit_aipw`, `fit_tmle`),
//! - DoubleML (`fit_dml_plr`, `fit_dml_pliv`, `fit_dml_irm`, `fit_dml_iivm`, `fit_dml_did`,
//!   `fit_dml_did_cs`, `fit_dml_ssm`, `multiplier_bootstrap`),
//! - EconML CATE & Policy Learning (`fit_linear_dml`, `fit_sparse_linear_dml`,
//!   `fit_nonparam_dml`, `fit_causal_forest_dml`, `fit_dr_learner`, `fit_s_learner`,
//!   `fit_t_learner`, `fit_x_learner`, `fit_r_learner`, `blp_test`, `gates_test`,
//!   `uplift_qini_autoc`, `fit_policy_tree`).

use std::collections::BTreeMap;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList, PyType};
use so_causal::{
    AipwConfig, AipwEstimator, AnomalyAttributionConfig, AnomalyScorer, BenchmarkConfounderResult,
    BlpTestResult, CatePrediction, CausalEstimand, CausalForestDml, CausalForestDmlConfig,
    CausalGraph, CausalMechanismSpec, CiTest, CinelliHazlettResult, ClassicalCausalResult, Cpdag,
    Dagma, DagmaConfig, DidControlGroup, DidPrePeriodMode, DidScoreKind, DirectLingam,
    DirectLingamConfig, DiscoveryGraph, DiscoveryResult, DistributionChangeConfig,
    DistributionChangeMetric, DmlApo, DmlApoConfig, DmlApos, DmlAposConfig, DmlAposResult,
    DmlConfig, DmlCvar, DmlDid, DmlDidCs, DmlDidMulti, DmlDidMultiConfig, DmlDidMultiResult,
    DmlExtResult, DmlIivm, DmlIrm, DmlLplr, DmlLplrConfig, DmlLpq, DmlPliv, DmlPlpr, DmlPlprConfig,
    DmlPlr, DmlPq, DmlQte, DmlQteConfig, DmlQuantileConfig, DmlResult, DmlSensitivityConfig,
    DmlSensitivityElements, DmlSensitivityResult, DmlSsm, DrFinalKind, DrLearner, DrLearnerConfig,
    DynamicDml, DynamicDmlConfig, DynamicDmlResult, EValueScale, Endpoint, FciAlgorithm, FciConfig,
    GatesTestResult, GcmAttributionResult, GesAlgorithm, GesConfig, GesScore, IdentificationMethod,
    IdentificationResult, IntrinsicInfluenceConfig, IntrinsicMetric, IpwConfig, IpwEstimator,
    IrmScore, LinearDml, LinearDmlConfig, LplrScore, MatchingConfig, MatchingEstimator,
    MatchingMetric, MultiplierBootMethod, NonParamDml, NonParamDmlConfig, OrthoIv, OrthoIvConfig,
    OrthoIvResult, PcAlgorithm, PcConfig, PlprTransform, PlrScore, PolicyEvaluation, PolicyNode,
    PolicyTree, PropensityCalibration, PropensityConfig, PropensityProcessor, PropensityResult,
    PropensityTrim, QteMethod, RLearner, RScorer, RScorerConfig, RScorerResult, RefutationResult,
    SLearner, SparseLinearDml, SparseLinearDmlConfig, StructuralCausalModel, TLearner, TmleConfig,
    TmleEstimator, UpliftRateResult, XLearner,
};
use so_core::{SoError, SoResult, VcovKind};
use so_learners::{
    ClassifierFactory, ElasticNetLearner, ForestConfig, GbdtConfig, GbdtLoss, GrfConfig,
    GrfPrediction, LearnerSpec, PenalizedLogitLearner, Predictor, ProbPredictor, RegressorFactory,
    RidgeLearner, SplineBasisKind, SplineGamLearner, TreeConfig, TreeCriterion,
};
use so_linalg::{Mat, MatRef};
use so_reg::{DebiasedLassoConfig, RidgeCvCriterion};

use crate::infer::{PyEstimate, PyEstimateVec, PySample};
use crate::numpy_bridge::{
    Array1F64, Array2F64, extract_design_2d, extract_i64_vec, extract_usize_vec, mat_to_pyarray2,
    vec_bool_to_pyarray1, vec_f64_to_pyarray1, vec_i64_to_pyarray1, vec_usize_to_pyarray1,
    vec_vec_f64_to_pyarray2,
};
use crate::result_common::{
    PyReadonlyMapping, extract_design_2d_no_bool, extract_f64_no_bool_py, extract_f64_vec_no_bool,
    extract_opt_f64_no_bool_py, extract_opt_usize_no_bool_py, extract_strict_bool_py,
    extract_u64_no_bool_py, extract_usize_no_bool_py, extract_usize_vec_no_bool, is_py_or_np_bool,
    mapping_contains, mapping_get, mapping_getitem, mapping_items, mapping_iter, mapping_keys,
    mapping_len, mapping_values,
};
use crate::{conf_int_to_dict, conf_ints_to_pylist, so_err_to_py};

// ============================================================================
// 1. Nuisance Learner Spec Parsing & Scikit-Learn-Compatible Python Callbacks
// ============================================================================

fn py_err_to_so(context: &str, err: PyErr) -> SoError {
    SoError::InvalidInput(format!("{context}: {err}"))
}

/// Obtain a fresh unfitted Python estimator instance per cross-fitting fold.
///
/// Supports:
/// 1. Zero-argument callable factories (`lambda: Ridge(alpha=1.0)`) or estimator classes (`Ridge`).
/// 2. Objects implementing `.clone()`.
/// 3. Scikit-learn estimators via `sklearn.base.clone(est)`.
/// 4. Arbitrary Python estimator instances via `copy.deepcopy(est)`.
fn instantiate_py_estimator<'py>(
    py: Python<'py>,
    template: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    if template.is_instance_of::<PyType>() || (!template.hasattr("fit")? && template.is_callable())
    {
        return template.call0();
    }
    if template.hasattr("clone")? {
        let clone_attr = template.getattr("clone")?;
        if clone_attr.is_callable() {
            return clone_attr.call0();
        }
    }
    if let Ok(sk_base) = py.import("sklearn.base")
        && let Ok(cloned) = sk_base.call_method1("clone", (template,))
    {
        return Ok(cloned);
    }
    let copy_mod = py.import("copy")?;
    copy_mod.call_method1("deepcopy", (template,))
}

fn extract_py_pred_1d(
    obj: &Bound<'_, PyAny>,
    expected_len: usize,
    ctx: &str,
) -> SoResult<Vec<f64>> {
    let vals: Vec<f64> = if let Ok(a1) = Array1F64::extract(obj) {
        a1.as_slice().map_err(|e| py_err_to_so(ctx, e))?.to_vec()
    } else if let Ok(a2) = Array2F64::extract(obj) {
        let m = a2.as_mat_ref().map_err(|e| py_err_to_so(ctx, e))?;
        if m.ncols() != 1 {
            return Err(SoError::DimensionMismatch {
                context: format!("{ctx} prediction columns"),
                expected: 1,
                actual: m.ncols(),
            });
        }
        (0..m.nrows()).map(|i| m[(i, 0)]).collect()
    } else {
        return Err(SoError::InvalidInput(format!(
            "{ctx}: expected 1D float array or (n, 1) array from Python predictor"
        )));
    };
    if vals.len() != expected_len {
        return Err(SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: expected_len,
            actual: vals.len(),
        });
    }
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: ctx.to_owned(),
                index: idx,
            });
        }
    }
    Ok(vals)
}

fn extract_py_proba_1d(
    obj: &Bound<'_, PyAny>,
    expected_len: usize,
    ctx: &str,
) -> SoResult<Vec<f64>> {
    let raw: Vec<f64> = if let Ok(a2) = Array2F64::extract(obj) {
        let m = a2.as_mat_ref().map_err(|e| py_err_to_so(ctx, e))?;
        if m.ncols() == 2 {
            (0..m.nrows()).map(|i| m[(i, 1)]).collect()
        } else if m.ncols() == 1 {
            (0..m.nrows()).map(|i| m[(i, 0)]).collect()
        } else {
            return Err(SoError::DimensionMismatch {
                context: format!("{ctx} predict_proba columns (expected 1 or 2)"),
                expected: 2,
                actual: m.ncols(),
            });
        }
    } else if let Ok(a1) = Array1F64::extract(obj) {
        a1.as_slice().map_err(|e| py_err_to_so(ctx, e))?.to_vec()
    } else {
        return Err(SoError::InvalidInput(format!(
            "{ctx}: expected 1D or (n, 2) float array from Python classifier.predict_proba"
        )));
    };
    if raw.len() != expected_len {
        return Err(SoError::DimensionMismatch {
            context: ctx.to_owned(),
            expected: expected_len,
            actual: raw.len(),
        });
    }
    let mut clipped = Vec::with_capacity(raw.len());
    for (idx, v) in raw.into_iter().enumerate() {
        if !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: ctx.to_owned(),
                index: idx,
            });
        }
        clipped.push(v.clamp(1e-12, 1.0 - 1e-12));
    }
    Ok(clipped)
}

/// Fitted Python continuous predictor bridged via `Python::attach`.
struct PyFittedPredictor {
    model: Py<PyAny>,
}

impl Predictor for PyFittedPredictor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let n = x.nrows();
        Python::attach(|py| {
            let x_py = mat_to_pyarray2(py, x)
                .map_err(|e| py_err_to_so("Python predictor X marshaling failed", e))?;
            let out = self
                .model
                .bind(py)
                .call_method1("predict", (x_py,))
                .map_err(|e| py_err_to_so("Python predictor .predict(X) failed", e))?;
            extract_py_pred_1d(&out, n, "PyFittedPredictor::predict")
        })
    }
}

/// Fitted Python binary probability predictor bridged via `Python::attach`.
struct PyFittedProbPredictor {
    model: Py<PyAny>,
}

impl ProbPredictor for PyFittedProbPredictor {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let n = x.nrows();
        Python::attach(|py| {
            let x_py = mat_to_pyarray2(py, x)
                .map_err(|e| py_err_to_so("Python classifier X marshaling failed", e))?;
            let out = self
                .model
                .bind(py)
                .call_method1("predict_proba", (x_py,))
                .map_err(|e| py_err_to_so("Python classifier .predict_proba(X) failed", e))?;
            extract_py_proba_1d(&out, n, "PyFittedProbPredictor::predict_proba")
        })
    }
}

/// Scikit-learn / custom Python regressor adapter implementing [`RegressorFactory`].
struct PyRegressorFactory {
    template: Py<PyAny>,
}

impl RegressorFactory for PyRegressorFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        _seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        Python::attach(|py| {
            let est = instantiate_py_estimator(py, self.template.bind(py))
                .map_err(|e| py_err_to_so("Python regressor clone/init failed", e))?;
            let x_py = mat_to_pyarray2(py, x)
                .map_err(|e| py_err_to_so("Python regressor X marshaling failed", e))?;
            let y_py = PyArray1::from_slice(py, y);
            let ret = match weights {
                None => est
                    .call_method1("fit", (x_py, y_py))
                    .map_err(|e| py_err_to_so("Python regressor .fit(X, y) failed", e))?,
                Some(w) => {
                    let kwargs = PyDict::new(py);
                    kwargs
                        .set_item("sample_weight", PyArray1::from_slice(py, w))
                        .map_err(|e| py_err_to_so("Python regressor sample_weight failed", e))?;
                    est.call_method("fit", (x_py, y_py), Some(&kwargs))
                        .map_err(|e| {
                            py_err_to_so("Python regressor .fit(X, y, sample_weight=...) failed", e)
                        })?
                }
            };
            let fitted = if ret.is_none() { est } else { ret };
            Ok(Box::new(PyFittedPredictor {
                model: fitted.unbind(),
            }) as Box<dyn Predictor>)
        })
    }
}

/// Scikit-learn / custom Python classifier adapter implementing [`ClassifierFactory`].
struct PyClassifierFactory {
    template: Py<PyAny>,
}

impl ClassifierFactory for PyClassifierFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        _seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        Python::attach(|py| {
            let est = instantiate_py_estimator(py, self.template.bind(py))
                .map_err(|e| py_err_to_so("Python classifier clone/init failed", e))?;
            let x_py = mat_to_pyarray2(py, x)
                .map_err(|e| py_err_to_so("Python classifier X marshaling failed", e))?;
            let is_binary_int = y.iter().all(|&v| v == 0.0 || v == 1.0);
            let y_py = if is_binary_int {
                let y_int: Vec<i64> = y.iter().map(|&v| i64::from(v >= 0.5)).collect();
                vec_i64_to_pyarray1(py, y_int).into_any()
            } else {
                PyArray1::from_slice(py, y).into_any()
            };
            let ret = match weights {
                None => est
                    .call_method1("fit", (x_py, y_py))
                    .map_err(|e| py_err_to_so("Python classifier .fit(X, y) failed", e))?,
                Some(w) => {
                    let kwargs = PyDict::new(py);
                    kwargs
                        .set_item("sample_weight", PyArray1::from_slice(py, w))
                        .map_err(|e| py_err_to_so("Python classifier sample_weight failed", e))?;
                    est.call_method("fit", (x_py, y_py), Some(&kwargs))
                        .map_err(|e| {
                            py_err_to_so(
                                "Python classifier .fit(X, y, sample_weight=...) failed",
                                e,
                            )
                        })?
                }
            };
            let fitted = if ret.is_none() { est } else { ret };
            Ok(Box::new(PyFittedProbPredictor {
                model: fitted.unbind(),
            }) as Box<dyn ProbPredictor>)
        })
    }
}

/// Thin trait adapter exposing any [`ClassifierFactory`] as a [`RegressorFactory`] predicting
/// conditional probabilities $\hat{P}(T = 1 \mid X)$ for `discrete_treatment=True` CATE models.
struct ProbAsPredictor(Box<dyn ProbPredictor>);

impl Predictor for ProbAsPredictor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.0.predict_proba(x)
    }
}

struct ClassifierAsRegressor(Box<dyn ClassifierFactory>);

impl RegressorFactory for ClassifierAsRegressor {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        let fitted = self.0.fit(x, y, weights, seed)?;
        Ok(Box::new(ProbAsPredictor(fitted)))
    }
}

// Dict config extraction helpers for learner specifications.
fn dict_opt_f64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<f64>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)?
            && !v.is_none()
        {
            return Ok(Some(v.extract::<f64>()?));
        }
    }
    Ok(None)
}

fn dict_opt_usize(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<usize>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)?
            && !v.is_none()
        {
            return Ok(Some(v.extract::<usize>()?));
        }
    }
    Ok(None)
}

fn dict_opt_u64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u64>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)?
            && !v.is_none()
        {
            return Ok(Some(v.extract::<u64>()?));
        }
    }
    Ok(None)
}

fn dict_opt_bool(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<bool>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)?
            && !v.is_none()
        {
            return Ok(Some(v.extract::<bool>()?));
        }
    }
    Ok(None)
}

fn dict_opt_str(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<String>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)?
            && !v.is_none()
        {
            return Ok(Some(v.extract::<String>()?));
        }
    }
    Ok(None)
}

fn dict_opt_vec_f64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<Vec<f64>>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)?
            && !v.is_none()
        {
            let h = Array1F64::extract(&v)?;
            return Ok(Some(h.as_slice()?.to_vec()));
        }
    }
    Ok(None)
}

fn parse_learner_dict(d: &Bound<'_, PyDict>, for_classifier: bool) -> PyResult<LearnerSpec> {
    let kind = dict_opt_str(d, &["kind", "learner", "name"])?.ok_or_else(|| {
        PyValueError::new_err(
            "learner config dict must contain key 'kind' (e.g. {'kind': 'gbdt', 'n_estimators': 80})",
        )
    })?;
    match kind.to_ascii_lowercase().as_str() {
        "ridge" | "ridge_cv" => {
            let mut cfg = RidgeLearner::default();
            if let Some(lam) = dict_opt_f64(d, &["lambda", "lam", "alpha"])? {
                cfg.lambda = Some(lam);
            }
            if let Some(lams) = dict_opt_vec_f64(d, &["lambdas"])? {
                cfg.lambdas = Some(lams);
            }
            if let Some(crit) = dict_opt_str(d, &["criterion"])? {
                cfg.criterion = match crit.to_ascii_lowercase().as_str() {
                    "gcv" => RidgeCvCriterion::Gcv,
                    "loocv" | "loo" => RidgeCvCriterion::Loocv,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "invalid ridge criterion `{other}` (expected 'gcv' or 'loocv')"
                        )));
                    }
                };
            }
            if let Some(fi) = dict_opt_bool(d, &["fit_intercept"])? {
                cfg.fit_intercept = fi;
            }
            Ok(LearnerSpec::RidgeCv(cfg))
        }
        "lasso" | "lasso_cv" | "elastic_net" | "elasticnet" | "elastic_net_cv" => {
            let default_alpha = if kind.to_ascii_lowercase().starts_with("lasso") {
                1.0
            } else {
                0.5
            };
            let mut cfg = ElasticNetLearner {
                alpha: default_alpha,
                ..ElasticNetLearner::default()
            };
            if let Some(a) = dict_opt_f64(d, &["alpha", "l1_ratio"])? {
                cfg.alpha = a;
            }
            if let Some(lam) = dict_opt_f64(d, &["lambda", "lam"])? {
                cfg.lambda = Some(lam);
            }
            if let Some(lams) = dict_opt_vec_f64(d, &["lambdas"])? {
                cfg.lambdas = Some(lams);
            }
            if let Some(k) = dict_opt_usize(d, &["n_folds"])? {
                cfg.n_folds = k;
            }
            if let Some(u) = dict_opt_bool(d, &["use_1se"])? {
                cfg.use_1se = u;
            }
            if let Some(fi) = dict_opt_bool(d, &["fit_intercept"])? {
                cfg.fit_intercept = fi;
            }
            if let Some(mi) = dict_opt_usize(d, &["max_iter"])? {
                cfg.max_iter = mi;
            }
            if let Some(t) = dict_opt_f64(d, &["tol"])? {
                cfg.tol = t;
            }
            Ok(LearnerSpec::ElasticNetCv(cfg))
        }
        "logit" | "logistic" | "penalized_logit" | "lasso_logit" => {
            let mut cfg = PenalizedLogitLearner::default();
            if kind.eq_ignore_ascii_case("lasso_logit") {
                cfg.alpha = 1.0;
            }
            if let Some(a) = dict_opt_f64(d, &["alpha", "l1_ratio"])? {
                cfg.alpha = a;
            }
            if let Some(lam) = dict_opt_f64(d, &["lambda", "lam"])? {
                cfg.lambda = Some(lam);
            }
            if let Some(lams) = dict_opt_vec_f64(d, &["lambdas"])? {
                cfg.lambdas = Some(lams);
            }
            if let Some(k) = dict_opt_usize(d, &["n_folds"])? {
                cfg.n_folds = k;
            }
            if let Some(fi) = dict_opt_bool(d, &["fit_intercept"])? {
                cfg.fit_intercept = fi;
            }
            if let Some(mi) = dict_opt_usize(d, &["max_iter"])? {
                cfg.max_iter = mi;
            }
            if let Some(t) = dict_opt_f64(d, &["tol"])? {
                cfg.tol = t;
            }
            Ok(LearnerSpec::PenalizedLogit(cfg))
        }
        "spline" | "spline_gam" | "gam" => {
            let mut cfg = SplineGamLearner::default();
            if let Some(bk) = dict_opt_str(d, &["basis_kind", "basis"])? {
                cfg.basis_kind = match bk.to_ascii_lowercase().as_str() {
                    "bspline" | "b_spline" | "bs" => SplineBasisKind::BSpline,
                    "natural" | "natural_spline" | "ns" => SplineBasisKind::NaturalSpline,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "invalid spline basis_kind `{other}` (expected 'bspline' or 'natural')"
                        )));
                    }
                };
            }
            if let Some(nb) = dict_opt_usize(d, &["n_basis", "df"])? {
                cfg.n_basis = nb;
            }
            if let Some(deg) = dict_opt_usize(d, &["degree"])? {
                cfg.degree = deg;
            }
            if let Some(lams) = dict_opt_vec_f64(d, &["lambdas"])? {
                cfg.lambdas = Some(lams);
            }
            if let Some(mi) = dict_opt_usize(d, &["max_iter"])? {
                cfg.max_iter = mi;
            }
            if let Some(t) = dict_opt_f64(d, &["tol"])? {
                cfg.tol = t;
            }
            Ok(LearnerSpec::SplineGam(cfg))
        }
        "tree" | "tree_clf" | "decision_tree" | "cart" => {
            let mut cfg = TreeConfig {
                criterion: if for_classifier {
                    TreeCriterion::Gini
                } else {
                    TreeCriterion::Mse
                },
                ..TreeConfig::default()
            };
            if let Some(md) = dict_opt_usize(d, &["max_depth"])? {
                cfg.max_depth = md;
            }
            if let Some(ms) = dict_opt_usize(d, &["min_samples_split"])? {
                cfg.min_samples_split = ms;
            }
            if let Some(ml) = dict_opt_usize(d, &["min_samples_leaf"])? {
                cfg.min_samples_leaf = ml;
            }
            if let Some(mf) = dict_opt_usize(d, &["max_features"])? {
                cfg.max_features = Some(mf);
            }
            if let Some(mid) = dict_opt_f64(d, &["min_impurity_decrease"])? {
                cfg.min_impurity_decrease = mid;
            }
            if let Some(hf) = dict_opt_f64(d, &["honest_split_fraction"])? {
                cfg.honest_split_fraction = Some(hf);
            }
            if let Some(crit) = dict_opt_str(d, &["criterion"])? {
                cfg.criterion = match crit.to_ascii_lowercase().as_str() {
                    "mse" => TreeCriterion::Mse,
                    "gini" => TreeCriterion::Gini,
                    "entropy" => TreeCriterion::Entropy,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "invalid tree criterion `{other}` (expected 'mse', 'gini', or 'entropy')"
                        )));
                    }
                };
            }
            Ok(LearnerSpec::DecisionTree(cfg))
        }
        "rf" | "rf_clf" | "random_forest" | "honest_rf" | "honest_forest" => {
            let is_honest = kind.to_ascii_lowercase().starts_with("honest");
            let mut cfg = if is_honest {
                ForestConfig::honest(100)
            } else {
                ForestConfig {
                    n_trees: 100,
                    ..ForestConfig::default()
                }
            };
            if for_classifier {
                cfg.criterion = TreeCriterion::Gini;
            }
            if let Some(nt) = dict_opt_usize(d, &["n_trees", "n_estimators"])? {
                cfg.n_trees = nt;
            }
            if let Some(md) = dict_opt_usize(d, &["max_depth"])? {
                cfg.max_depth = md;
            }
            if let Some(ms) = dict_opt_usize(d, &["min_samples_split"])? {
                cfg.min_samples_split = ms;
            }
            if let Some(ml) = dict_opt_usize(d, &["min_samples_leaf"])? {
                cfg.min_samples_leaf = ml;
            }
            if let Some(mf) = dict_opt_usize(d, &["max_features"])? {
                cfg.max_features = Some(mf);
            }
            if let Some(sf) = dict_opt_f64(d, &["sample_fraction"])? {
                cfg.sample_fraction = sf;
            }
            if let Some(h) = dict_opt_bool(d, &["honesty"])? {
                cfg.honesty = h;
            }
            if let Some(hf) = dict_opt_f64(d, &["honesty_fraction"])? {
                cfg.honesty_fraction = hf;
            }
            if let Some(s) = dict_opt_u64(d, &["seed"])? {
                cfg.seed = s;
            }
            if cfg.honesty {
                Ok(LearnerSpec::HonestForest(cfg))
            } else {
                Ok(LearnerSpec::RandomForest(cfg))
            }
        }
        "gbdt" | "gbdt_clf" | "hist_gbdt" | "lgbm" => {
            let mut cfg = GbdtConfig {
                loss: if for_classifier {
                    GbdtLoss::LogLoss
                } else {
                    GbdtLoss::Squared
                },
                ..GbdtConfig::default()
            };
            if let Some(ne) = dict_opt_usize(d, &["n_estimators"])? {
                cfg.n_estimators = ne;
            }
            if let Some(lr) = dict_opt_f64(d, &["learning_rate"])? {
                cfg.learning_rate = lr;
            }
            if let Some(md) = dict_opt_usize(d, &["max_depth"])? {
                cfg.max_depth = md;
            }
            if let Some(ml) = dict_opt_usize(d, &["max_leaves"])? {
                cfg.max_leaves = ml;
            }
            if let Some(mc) = dict_opt_usize(d, &["min_samples_leaf", "min_child_samples"])? {
                cfg.min_child_samples = mc;
            }
            if let Some(mcw) = dict_opt_f64(d, &["min_child_weight"])? {
                cfg.min_child_weight = mcw;
            }
            if let Some(l2) = dict_opt_f64(d, &["l2_reg", "reg_lambda"])? {
                cfg.reg_lambda = l2;
            }
            if let Some(l1) = dict_opt_f64(d, &["l1_reg", "reg_alpha"])? {
                cfg.reg_alpha = l1;
            }
            if let Some(msg) = dict_opt_f64(d, &["min_split_gain"])? {
                cfg.min_split_gain = msg;
            }
            if let Some(mb) = dict_opt_usize(d, &["max_bins"])? {
                cfg.max_bins = mb;
            }
            if let Some(cs) = dict_opt_f64(d, &["colsample", "colsample_bytree"])? {
                cfg.colsample_bytree = cs;
            }
            if let Some(ss) = dict_opt_f64(d, &["subsample"])? {
                cfg.subsample = ss;
            }
            if let Some(es) = dict_opt_usize(d, &["early_stopping_rounds"])? {
                cfg.early_stopping_rounds = Some(es);
            }
            if let Some(vf) = dict_opt_f64(d, &["validation_fraction"])? {
                cfg.validation_fraction = vf;
            }
            if let Some(s) = dict_opt_u64(d, &["seed"])? {
                cfg.seed = s;
            }
            if !for_classifier && let Some(loss_name) = dict_opt_str(d, &["loss"])? {
                let delta = dict_opt_f64(d, &["huber_delta"])?.unwrap_or(1.0);
                let tau = dict_opt_f64(d, &["quantile_alpha", "tau"])?.unwrap_or(0.5);
                cfg.loss = match loss_name.to_ascii_lowercase().as_str() {
                    "l2" | "squared" | "mse" => GbdtLoss::Squared,
                    "huber" => GbdtLoss::Huber { delta },
                    "quantile" | "pinball" => GbdtLoss::Quantile { tau },
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "invalid gbdt regression loss `{other}`"
                        )));
                    }
                };
            }
            Ok(LearnerSpec::HistGbdt(cfg))
        }
        other => Err(PyValueError::new_err(format!(
            "unknown learner kind `{other}` in config dict"
        ))),
    }
}

fn parse_regressor_str(name: &str) -> PyResult<Box<dyn RegressorFactory>> {
    let spec = match name.to_ascii_lowercase().as_str() {
        "ridge" | "ridge_cv" => LearnerSpec::ridge_cv(),
        "lasso" | "lasso_cv" => LearnerSpec::lasso_cv(),
        "elastic_net" | "elasticnet" | "elastic_net_cv" => LearnerSpec::elastic_net_cv(0.5),
        "spline" | "spline_gam" | "gam" => LearnerSpec::spline_gam(),
        "tree" | "decision_tree" | "cart" => LearnerSpec::decision_tree(8),
        "rf" | "random_forest" => LearnerSpec::random_forest(100),
        "honest_rf" | "honest_forest" => LearnerSpec::honest_forest(100),
        "gbdt" | "hist_gbdt" | "lgbm" => LearnerSpec::hist_gbdt(100),
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid regressor spec `{other}` (expected 'ridge', 'lasso', 'elastic_net', 'spline', 'tree', 'rf', 'honest_rf', 'gbdt', a config dict, or a Python regressor)"
            )));
        }
    };
    spec.into_regressor().map_err(so_err_to_py)
}

fn parse_classifier_str(name: &str) -> PyResult<Box<dyn ClassifierFactory>> {
    let spec = match name.to_ascii_lowercase().as_str() {
        "logit" | "logistic" | "penalized_logit" => LearnerSpec::penalized_logit(0.0),
        "lasso_logit" | "logit_l1" => LearnerSpec::penalized_logit(1.0),
        "spline" | "spline_gam" | "gam" => LearnerSpec::spline_gam(),
        "tree" | "tree_clf" | "decision_tree" | "cart" => LearnerSpec::decision_tree(8),
        "rf" | "rf_clf" | "random_forest" => LearnerSpec::random_forest(100),
        "honest_rf" | "honest_forest" => LearnerSpec::honest_forest(100),
        "gbdt" | "gbdt_clf" | "hist_gbdt" | "lgbm" => LearnerSpec::hist_gbdt(100),
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid classifier spec `{other}` (expected 'logit', 'lasso_logit', 'spline', 'tree_clf', 'rf_clf', 'honest_rf', 'gbdt_clf', a config dict, or a Python classifier)"
            )));
        }
    };
    spec.into_classifier().map_err(so_err_to_py)
}

/// Parse a regression nuisance learner from a string spec, hyperparameter dict, or Python estimator.
fn parse_regressor_spec(obj: &Bound<'_, PyAny>) -> PyResult<Box<dyn RegressorFactory>> {
    if let Ok(name) = obj.extract::<String>() {
        return parse_regressor_str(&name);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return parse_learner_dict(d, false)?
            .into_regressor()
            .map_err(so_err_to_py);
    }
    if obj.is_callable() || (obj.hasattr("fit")? && obj.hasattr("predict")?) {
        return Ok(Box::new(PyRegressorFactory {
            template: obj.clone().unbind(),
        }));
    }
    Err(PyTypeError::new_err(
        "regressor learner must be a string spec, config dict, callable factory, or object with .fit(X, y) and .predict(X)",
    ))
}

/// Parse a binary classification nuisance learner from a string spec, hyperparameter dict, or Python estimator.
fn parse_classifier_spec(obj: &Bound<'_, PyAny>) -> PyResult<Box<dyn ClassifierFactory>> {
    if let Ok(name) = obj.extract::<String>() {
        return parse_classifier_str(&name);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        return parse_learner_dict(d, true)?
            .into_classifier()
            .map_err(so_err_to_py);
    }
    if obj.is_callable() || (obj.hasattr("fit")? && obj.hasattr("predict_proba")?) {
        return Ok(Box::new(PyClassifierFactory {
            template: obj.clone().unbind(),
        }));
    }
    Err(PyTypeError::new_err(
        "classifier learner must be a string spec, config dict, callable factory, or object with .fit(X, y) and .predict_proba(X)",
    ))
}

pub(crate) fn parse_regressor_opt(
    obj: Option<&Bound<'_, PyAny>>,
    default_kind: &str,
) -> PyResult<Box<dyn RegressorFactory>> {
    match obj {
        Some(v) => parse_regressor_spec(v),
        None => parse_regressor_str(default_kind),
    }
}

pub(crate) fn parse_classifier_opt(
    obj: Option<&Bound<'_, PyAny>>,
    default_kind: &str,
) -> PyResult<Box<dyn ClassifierFactory>> {
    match obj {
        Some(v) => parse_classifier_spec(v),
        None => parse_classifier_str(default_kind),
    }
}

fn parse_treatment_model(
    obj: Option<&Bound<'_, PyAny>>,
    discrete_treatment: bool,
    default_continuous: &str,
    default_discrete: &str,
) -> PyResult<Box<dyn RegressorFactory>> {
    if discrete_treatment {
        let clf = parse_classifier_opt(obj, default_discrete)?;
        Ok(Box::new(ClassifierAsRegressor(clf)))
    } else {
        parse_regressor_opt(obj, default_continuous)
    }
}

// ============================================================================
// 2. Shared Parsing & Result-Conversion Helpers
// ============================================================================

fn extract_str_list(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    if let Ok(single) = obj.extract::<String>() {
        return Ok(vec![single]);
    }
    if let Ok(list) = obj.extract::<Vec<String>>() {
        return Ok(list);
    }
    Err(PyTypeError::new_err(
        "expected a node name string or sequence of node name strings",
    ))
}

fn apply_graph_node_set<S>(
    graph: &CausalGraph,
    names: Vec<String>,
    op: fn(&CausalGraph, &S) -> CausalGraph,
) -> CausalGraph
where
    S: FromIterator<String>,
{
    let set: S = names.into_iter().collect();
    op(graph, &set)
}

fn extract_discrete_levels(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(vals) = extract_usize_vec(obj) {
        return Ok(vals);
    }
    let arr = Array1F64::extract(obj)?;
    arr.as_slice()?
        .iter()
        .map(|&v| {
            if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
                Err(PyValueError::new_err(format!(
                    "expected non-negative integer treatment level, got {v}"
                )))
            } else {
                Ok(v as usize)
            }
        })
        .collect()
}

fn parse_estimand(name: &str) -> PyResult<CausalEstimand> {
    match name.to_ascii_lowercase().as_str() {
        "ate" => Ok(CausalEstimand::Ate),
        "att" | "atte" => Ok(CausalEstimand::Att),
        other => Err(PyValueError::new_err(format!(
            "invalid estimand `{other}` (expected 'ate' or 'att')"
        ))),
    }
}

fn estimand_label(est: CausalEstimand) -> &'static str {
    match est {
        CausalEstimand::Ate => "ate",
        CausalEstimand::Att => "att",
    }
}

fn parse_e_value_scale(scale: &str, rare_outcome: bool) -> PyResult<EValueScale> {
    match scale.to_ascii_lowercase().as_str() {
        "rr" | "risk_ratio" | "risk-ratio" => Ok(EValueScale::RiskRatio),
        "or" | "odds_ratio" | "odds-ratio" => {
            if rare_outcome {
                Ok(EValueScale::OddsRatioRare)
            } else {
                Ok(EValueScale::OddsRatio)
            }
        }
        "or_rare" | "odds_ratio_rare" => Ok(EValueScale::OddsRatioRare),
        "hr" | "hazard_ratio" | "hazard-ratio" => {
            if rare_outcome {
                Ok(EValueScale::HazardRatioRare)
            } else {
                Ok(EValueScale::HazardRatio)
            }
        }
        "hr_rare" | "hazard_ratio_rare" => Ok(EValueScale::HazardRatioRare),
        "smd" | "d" | "cohens_d" => Ok(EValueScale::Smd),
        other => Err(PyValueError::new_err(format!(
            "invalid E-value scale `{other}` (expected 'rr', 'or', 'hr', or 'smd')"
        ))),
    }
}

fn e_value_scale_label(scale: EValueScale) -> &'static str {
    match scale {
        EValueScale::RiskRatio => "risk_ratio",
        EValueScale::OddsRatio => "odds_ratio",
        EValueScale::OddsRatioRare => "odds_ratio_rare",
        EValueScale::HazardRatio => "hazard_ratio",
        EValueScale::HazardRatioRare => "hazard_ratio_rare",
        EValueScale::Smd => "smd",
    }
}

pub(crate) fn parse_plr_score(name: &str) -> PyResult<PlrScore> {
    match name.to_ascii_lowercase().as_str() {
        "partialling_out" | "partialling-out" | "robinson" => Ok(PlrScore::PartiallingOut),
        "iv_type" | "iv-type" | "iv" => Ok(PlrScore::IvType),
        other => Err(PyValueError::new_err(format!(
            "invalid PLR score `{other}` (expected 'partialling_out' or 'iv_type')"
        ))),
    }
}

pub(crate) fn parse_irm_score(name: &str) -> PyResult<IrmScore> {
    match name.to_ascii_lowercase().as_str() {
        "ate" => Ok(IrmScore::Ate),
        "atte" | "att" => Ok(IrmScore::Atte),
        other => Err(PyValueError::new_err(format!(
            "invalid IRM score `{other}` (expected 'ate' or 'atte')"
        ))),
    }
}

fn parse_boot_method(name: &str) -> PyResult<MultiplierBootMethod> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "gaussian" => Ok(MultiplierBootMethod::Normal),
        "rademacher" => Ok(MultiplierBootMethod::Rademacher),
        "wild" | "mammen" => Ok(MultiplierBootMethod::Wild),
        other => Err(PyValueError::new_err(format!(
            "invalid multiplier bootstrap method `{other}` (expected 'normal', 'rademacher', or 'wild')"
        ))),
    }
}

fn parse_linear_vcov(name: &str, clusters: Option<&[usize]>) -> PyResult<VcovKind> {
    match name.to_ascii_lowercase().as_str() {
        "homoskedastic" | "classical" | "iid" | "nonrobust" => Ok(VcovKind::Homoskedastic),
        "hc0" => Ok(VcovKind::HC0),
        "hc1" | "robust" => Ok(VcovKind::HC1),
        "hc2" => Ok(VcovKind::HC2),
        "hc3" => Ok(VcovKind::HC3),
        "hc4" => Ok(VcovKind::HC4),
        "clustered" | "cluster" | "cl" => {
            let cl = clusters.ok_or_else(|| {
                PyValueError::new_err("vcov='clustered' requires `clusters` to be provided")
            })?;
            let mut uniq = cl.to_vec();
            uniq.sort_unstable();
            uniq.dedup();
            Ok(VcovKind::Clustered {
                groups: uniq.len(),
                small_sample_correction: true,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid vcov `{other}` (expected 'homoskedastic', 'hc0'..'hc4', or 'clustered')"
        ))),
    }
}

fn extract_score_rows(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(a2) = Array2F64::extract(obj) {
        let m = a2.as_mat_ref()?;
        let mut rows = Vec::with_capacity(m.nrows());
        for i in 0..m.nrows() {
            let mut row = Vec::with_capacity(m.ncols());
            for j in 0..m.ncols() {
                row.push(m[(i, j)]);
            }
            rows.push(row);
        }
        return Ok(rows);
    }
    if let Ok(a1) = Array1F64::extract(obj) {
        return Ok(vec![a1.as_slice()?.to_vec()]);
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "expected a 1D float array, 2D (n_treat, n_obs) array, or sequence of 1D float arrays",
        )
    })?;
    let mut rows = Vec::new();
    for item in iter {
        let elem = item?;
        let a1 = Array1F64::extract(&elem)?;
        rows.push(a1.as_slice()?.to_vec());
    }
    Ok(rows)
}

fn extract_policy_rewards(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a1) = Array1F64::extract(obj) {
        return Ok(a1.as_slice()?.to_vec());
    }
    if let Ok(a2) = Array2F64::extract(obj) {
        let m = a2.as_mat_ref()?;
        if m.ncols() == 2 {
            return Ok((0..m.nrows()).map(|i| m[(i, 1)] - m[(i, 0)]).collect());
        }
        if m.ncols() == 1 {
            return Ok((0..m.nrows()).map(|i| m[(i, 0)]).collect());
        }
        return Err(PyValueError::new_err(format!(
            "policy rewards 2D matrix must have 1 or 2 columns, got {}",
            m.ncols()
        )));
    }
    Err(PyTypeError::new_err(
        "policy rewards must be a 1D DR-score array (n,) or 2D binary reward matrix (n, 2)",
    ))
}

fn identification_result_to_dict<'py>(
    py: Python<'py>,
    res: IdentificationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match res {
        IdentificationResult::Identifiable {
            method,
            estimand,
            backdoor_sets,
            frontdoor_sets,
            iv_candidates,
        } => {
            let method_str = match method {
                IdentificationMethod::Backdoor => "backdoor",
                IdentificationMethod::Frontdoor => "frontdoor",
                IdentificationMethod::GeneralId => "general_id",
            };
            let adjustment_set = backdoor_sets.first().cloned();
            out.set_item("identified", true)?;
            out.set_item("method", method_str)?;
            out.set_item("estimand_str", estimand.to_string())?;
            out.set_item("adjustment_set", adjustment_set)?;
            out.set_item("backdoor_sets", backdoor_sets)?;
            out.set_item("frontdoor_sets", frontdoor_sets)?;
            out.set_item("iv_candidates", iv_candidates)?;
            out.set_item("hedge_f", py.None())?;
            out.set_item("hedge_f_prime", py.None())?;
        }
        IdentificationResult::NonIdentifiable {
            hedge_f,
            hedge_f_prime,
            iv_candidates,
        } => {
            out.set_item("identified", false)?;
            out.set_item("method", py.None())?;
            out.set_item("estimand_str", py.None())?;
            out.set_item("adjustment_set", py.None())?;
            out.set_item("backdoor_sets", Vec::<Vec<String>>::new())?;
            out.set_item("frontdoor_sets", Vec::<Vec<String>>::new())?;
            out.set_item("iv_candidates", iv_candidates)?;
            out.set_item("hedge_f", hedge_f)?;
            out.set_item("hedge_f_prime", hedge_f_prime)?;
        }
    }
    Ok(out)
}

fn cinelli_result_to_dict<'py>(
    py: Python<'py>,
    res: CinelliHazlettResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("se", res.se)?;
    out.set_item("df", res.df)?;
    out.set_item("t_stat", res.t_stat)?;
    out.set_item("partial_r2_yd_x", res.partial_r2_yd_x)?;
    out.set_item("rv_q", res.rv_q)?;
    out.set_item("rv_qa", res.rv_q_alpha)?;
    out.set_item("rv_q_alpha", res.rv_q_alpha)?;
    out.set_item("q", res.q)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("r2_dz", res.r2_dz)?;
    out.set_item("r2_dz_x", res.r2_dz)?;
    out.set_item("r2_yz_dx", res.r2_yz_dx)?;
    out.set_item("bias_magnitude", res.bias_magnitude)?;
    out.set_item("adjusted_estimate", res.adjusted_estimate)?;
    out.set_item("adjusted_se", res.adjusted_se)?;
    out.set_item("adjusted_t", res.adjusted_t_stat)?;
    out.set_item("adjusted_t_stat", res.adjusted_t_stat)?;
    out.set_item("adjusted_p_value", res.adjusted_p_value)?;
    Ok(out)
}

fn refutation_result_to_dict<'py>(
    py: Python<'py>,
    res: RefutationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("method", res.method)?;
    out.set_item("original_estimate", res.original_estimate)?;
    out.set_item("refuted_estimate", res.refuted_estimate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("passed", res.passed)?;
    out.set_item("n_sims", res.n_sims)?;
    out.set_item(
        "simulated_estimates",
        vec_f64_to_pyarray1(py, res.simulated_estimates),
    )?;
    Ok(out)
}

fn classical_result_to_dict<'py>(
    py: Python<'py>,
    res: ClassicalCausalResult,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("se", res.std_error)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    out.set_item(
        "influence_function",
        vec_f64_to_pyarray1(py, res.influence_function),
    )?;
    out.set_item(
        "propensity_scores",
        vec_f64_to_pyarray1(py, res.propensity_scores),
    )?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("estimand", estimand_label(res.estimand))?;
    Ok(out)
}

fn owned_rows_to_pyarray2<'py>(
    py: Python<'py>,
    mut rows: Vec<Vec<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if rows.len() == 1 {
        let row = rows.swap_remove(0);
        let ncols = row.len();
        return PyArray1::from_vec(py, row).reshape([1, ncols]);
    }
    vec_vec_f64_to_pyarray2(py, &rows)
}

fn dml_result_to_dict<'py>(py: Python<'py>, res: DmlResult) -> PyResult<Bound<'py, PyDict>> {
    let n_treat = res.coef.len();
    let estimate = res.estimate();
    let conf_int = conf_ints_to_pylist(py, &res.conf_int)?;
    let vcov = mat_to_pyarray2(py, res.vcov.as_ref())?;
    let psi = owned_rows_to_pyarray2(py, res.psi)?;
    let psi_a = owned_rows_to_pyarray2(py, res.psi_a)?;
    let psi_b = owned_rows_to_pyarray2(py, res.psi_b)?;
    let all_rep_coefs = owned_rows_to_pyarray2(py, res.all_rep_coefs)?;
    let all_rep_ses = owned_rows_to_pyarray2(py, res.all_rep_ses)?;
    let se_copy = res.std_error.clone();

    let out = PyDict::new(py);
    out.set_item("coef", vec_f64_to_pyarray1(py, res.coef))?;
    out.set_item("estimate", estimate)?;
    out.set_item("se", vec_f64_to_pyarray1(py, se_copy))?;
    out.set_item("std_error", vec_f64_to_pyarray1(py, res.std_error))?;
    out.set_item("t_stat", vec_f64_to_pyarray1(py, res.t_stat))?;
    out.set_item("p_value", vec_f64_to_pyarray1(py, res.p_value))?;
    out.set_item("conf_int", conf_int)?;
    out.set_item("vcov", vcov)?;
    out.set_item("psi", psi)?;
    out.set_item("psi_a", psi_a)?;
    out.set_item("psi_b", psi_b)?;
    out.set_item("all_rep_coefs", all_rep_coefs)?;
    out.set_item("all_rep_ses", all_rep_ses)?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("n_treat", n_treat)?;
    out.set_item("n_rep", res.n_rep)?;
    match res.sensitivity_elements {
        Some(elems) => {
            let list = PyList::empty(py);
            for e in elems {
                let d = PyDict::new(py);
                d.set_item("sigma2", e.sigma2)?;
                d.set_item("nu2", e.nu2)?;
                d.set_item("max_bias", e.max_bias())?;
                d.set_item("psi_sigma2", vec_f64_to_pyarray1(py, e.psi_sigma2))?;
                d.set_item("psi_nu2", vec_f64_to_pyarray1(py, e.psi_nu2))?;
                d.set_item("riesz_rep", vec_f64_to_pyarray1(py, e.riesz_rep))?;
                list.append(d)?;
            }
            out.set_item("sensitivity_elements", list)?;
        }
        None => out.set_item("sensitivity_elements", py.None())?,
    }
    Ok(out)
}

fn extract_sensitivity_elements_dict(d: &Bound<'_, PyDict>) -> PyResult<DmlSensitivityElements> {
    let sigma2 = d
        .get_item("sigma2")?
        .ok_or_else(|| PyValueError::new_err("sensitivity elements dict missing key 'sigma2'"))?
        .extract::<f64>()?;
    let nu2 = d
        .get_item("nu2")?
        .ok_or_else(|| PyValueError::new_err("sensitivity elements dict missing key 'nu2'"))?
        .extract::<f64>()?;
    let psi_sigma2_obj = d.get_item("psi_sigma2")?.ok_or_else(|| {
        PyValueError::new_err("sensitivity elements dict missing key 'psi_sigma2'")
    })?;
    let psi_nu2_obj = d
        .get_item("psi_nu2")?
        .ok_or_else(|| PyValueError::new_err("sensitivity elements dict missing key 'psi_nu2'"))?;
    let psi_sigma2 = Array1F64::extract(&psi_sigma2_obj)?.as_slice()?.to_vec();
    let psi_nu2 = Array1F64::extract(&psi_nu2_obj)?.as_slice()?.to_vec();
    let riesz_rep = match d.get_item("riesz_rep")? {
        Some(v) if !v.is_none() => Array1F64::extract(&v)?.as_slice()?.to_vec(),
        _ => Vec::new(),
    };
    Ok(DmlSensitivityElements {
        sigma2,
        nu2,
        psi_sigma2,
        psi_nu2,
        riesz_rep,
    })
}

fn extract_dict_or_mapping<'py>(
    obj: &Bound<'py, PyAny>,
    err_msg: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if let Ok(d) = obj.cast::<PyDict>() {
        return Ok(d.clone());
    }
    if obj.hasattr("to_dict")?
        && let Ok(d) = obj.call_method0("to_dict")?.cast_into::<PyDict>()
    {
        return Ok(d);
    }
    Err(PyTypeError::new_err(err_msg.to_owned()))
}

fn dml_result_from_pydict(obj: &Bound<'_, PyAny>) -> PyResult<DmlResult> {
    let d = extract_dict_or_mapping(obj, "expected a fitted DML result handle or dict")?;
    let coef: Vec<f64> = if let Some(c_obj) = d.get_item("coef")?
        && !c_obj.is_none()
    {
        if let Ok(scalar) = c_obj.extract::<f64>() {
            vec![scalar]
        } else {
            Array1F64::extract(&c_obj)?.as_slice()?.to_vec()
        }
    } else if let Some(e_obj) = d.get_item("estimate")?
        && !e_obj.is_none()
    {
        vec![e_obj.extract::<f64>()?]
    } else {
        return Err(PyValueError::new_err(
            "DML result dict missing required key 'coef' (or 'estimate')",
        ));
    };
    let psi_obj = d
        .get_item("psi")?
        .ok_or_else(|| PyValueError::new_err("DML result dict missing required key 'psi'"))?;
    let psi_a_obj = d
        .get_item("psi_a")?
        .ok_or_else(|| PyValueError::new_err("DML result dict missing required key 'psi_a'"))?;
    let psi = extract_score_rows(&psi_obj)?;
    let psi_a = extract_score_rows(&psi_a_obj)?;
    let k = coef.len();
    if psi.len() != k {
        return Err(PyValueError::new_err(format!(
            "DML result dict 'psi' row count ({}) must match 'coef' length ({k})",
            psi.len()
        )));
    }
    if psi_a.len() != k {
        return Err(PyValueError::new_err(format!(
            "DML result dict 'psi_a' row count ({}) must match 'coef' length ({k})",
            psi_a.len()
        )));
    }
    let n_obs = match d.get_item("n_obs")? {
        Some(v) if !v.is_none() => v.extract::<usize>()?,
        _ => psi.first().map_or(0, Vec::len),
    };
    Ok(DmlResult {
        coef,
        std_error: vec![0.0; k],
        t_stat: vec![0.0; k],
        p_value: vec![1.0; k],
        conf_int: Vec::new(),
        vcov: so_linalg::Mat::zeros(k, k),
        psi,
        psi_a,
        psi_b: Vec::new(),
        all_rep_coefs: Vec::new(),
        all_rep_ses: Vec::new(),
        n_obs,
        n_rep: 1,
        sensitivity_elements: None,
    })
}

fn dml_sensitivity_result_to_dict<'py>(
    py: Python<'py>,
    res: DmlSensitivityResult,
) -> PyResult<Bound<'py, PyDict>> {
    let summary = res.summary();
    let out = PyDict::new(py);
    out.set_item("theta", res.theta)?;
    out.set_item("se", res.se)?;
    out.set_item("theta_lower", res.theta_lower)?;
    out.set_item("theta_upper", res.theta_upper)?;
    out.set_item("se_lower", res.se_lower)?;
    out.set_item("se_upper", res.se_upper)?;
    out.set_item("ci_lower", res.ci_lower)?;
    out.set_item("ci_upper", res.ci_upper)?;
    out.set_item("calibration_factor", res.calibration_factor)?;
    out.set_item("max_bias", res.max_bias)?;
    out.set_item("bias_bound", res.bias_bound)?;
    out.set_item("sigma2", res.sigma2)?;
    out.set_item("nu2", res.nu2)?;
    out.set_item("rv", res.rv)?;
    out.set_item("rva", res.rva)?;
    out.set_item("cf_y", res.cf_y)?;
    out.set_item("cf_d", res.cf_d)?;
    out.set_item("rho", res.rho)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("null_hypothesis", res.null_hypothesis)?;
    out.set_item("summary", summary)?;
    Ok(out)
}

fn cate_prediction_to_dict<'py>(
    py: Python<'py>,
    pred: CatePrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let ci_lower: Vec<f64> = pred.conf_int.iter().map(|c| c.lower).collect();
    let ci_upper: Vec<f64> = pred.conf_int.iter().map(|c| c.upper).collect();
    let conf_int = conf_ints_to_pylist(py, &pred.conf_int)?;
    let out = PyDict::new(py);
    out.set_item("estimates", vec_f64_to_pyarray1(py, pred.estimates))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, pred.std_errors))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, ci_lower))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, ci_upper))?;
    out.set_item("conf_int", conf_int)?;
    Ok(out)
}

fn grf_prediction_to_dict<'py>(
    py: Python<'py>,
    pred: GrfPrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let ci_lower: Vec<f64> = pred.conf_int.iter().map(|c| c.lower).collect();
    let ci_upper: Vec<f64> = pred.conf_int.iter().map(|c| c.upper).collect();
    let conf_int = conf_ints_to_pylist(py, &pred.conf_int)?;
    let out = PyDict::new(py);
    out.set_item("estimates", vec_f64_to_pyarray1(py, pred.estimates))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, pred.std_errors))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, ci_lower))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, ci_upper))?;
    out.set_item("conf_int", conf_int)?;
    Ok(out)
}

fn policy_node_to_dict<'py>(py: Python<'py>, node: &PolicyNode) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    match node {
        PolicyNode::Leaf {
            action,
            n_samples,
            sum_gamma,
        } => {
            out.set_item("type", "leaf")?;
            out.set_item("action", i64::from(*action))?;
            out.set_item("n_samples", *n_samples)?;
            out.set_item("sum_gamma", *sum_gamma)?;
        }
        PolicyNode::Split {
            feature,
            threshold,
            left,
            right,
        } => {
            out.set_item("type", "split")?;
            out.set_item("feature", *feature)?;
            out.set_item("threshold", *threshold)?;
            out.set_item("left", policy_node_to_dict(py, left)?)?;
            out.set_item("right", policy_node_to_dict(py, right)?)?;
        }
    }
    Ok(out)
}

fn policy_eval_to_dict<'py>(
    py: Python<'py>,
    eval: PolicyEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("policy_value", eval.policy_value)?;
    out.set_item("std_error", eval.std_error)?;
    out.set_item("se", eval.std_error)?;
    out.set_item("conf_int", conf_int_to_dict(py, eval.conf_int)?)?;
    out.set_item("treat_fraction", eval.treat_fraction)?;
    out.set_item("always_treat_value", eval.always_treat_value)?;
    out.set_item("never_treat_value", eval.never_treat_value)?;
    out.set_item("gain_over_always_treat", eval.gain_over_always_treat)?;
    out.set_item("gain_over_always_treat_se", eval.gain_over_always_treat_se)?;
    out.set_item(
        "gain_over_always_treat_p_value",
        eval.gain_over_always_treat_p_value,
    )?;
    out.set_item(
        "gain_over_never_treat_p_value",
        eval.gain_over_never_treat_p_value,
    )?;
    Ok(out)
}

type RefuterCallback = Box<dyn Fn(&[f64], &[f64], MatRef<'_, f64>) -> SoResult<f64> + Send + Sync>;

fn make_refuter_callback(estimator: &Bound<'_, PyAny>) -> PyResult<RefuterCallback> {
    if !estimator.is_callable() {
        return Err(PyTypeError::new_err(
            "refuter `estimator` must be a callable fn(y, d, x) -> float",
        ));
    }
    let func = estimator.clone().unbind();
    Ok(Box::new(
        move |y_arg: &[f64], d_arg: &[f64], x_arg: MatRef<'_, f64>| -> SoResult<f64> {
            Python::attach(|py| {
                let y_py = PyArray1::from_slice(py, y_arg);
                let d_py = PyArray1::from_slice(py, d_arg);
                let x_py = mat_to_pyarray2(py, x_arg)
                    .map_err(|e| py_err_to_so("refuter X marshaling failed", e))?;
                let res = func
                    .bind(py)
                    .call1((y_py, d_py, x_py))
                    .map_err(|e| py_err_to_so("refuter estimator callback failed", e))?;
                let val = res
                    .extract::<f64>()
                    .map_err(|e| py_err_to_so("refuter estimator must return a float", e))?;
                if !val.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "refuter estimator return value".to_owned(),
                        index: 0,
                    });
                }
                Ok(val)
            })
        },
    ))
}

// ============================================================================
// 3. SCM / DoWhy Graphical Causal Identification (`CausalGraph`)
// ============================================================================

/// Acyclic Directed Mixed Graph (ADMG) for Structural Causal Model identification:
/// exact Bayes-Ball d-separation, Markov blanket, Backdoor, Frontdoor, IV discovery,
/// and the complete Shpitser-Pearl (2006) recursive `ID` algorithm.
#[pyclass(name = "CausalGraph", module = "statoxide.causal")]
struct PyCausalGraph {
    inner: CausalGraph,
}

#[pymethods]
impl PyCausalGraph {
    /// Construct an empty `CausalGraph` or initialize from directed and optional bidirected edges.
    #[new]
    #[pyo3(signature = (directed = None, bidirected = None))]
    fn new(
        directed: Option<Vec<(String, String)>>,
        bidirected: Option<Vec<(String, String)>>,
    ) -> PyResult<Self> {
        let dir = directed.unwrap_or_default();
        let bi = bidirected.unwrap_or_default();
        let dir_refs: Vec<(&str, &str)> =
            dir.iter().map(|(u, v)| (u.as_str(), v.as_str())).collect();
        let bi_refs: Vec<(&str, &str)> = bi.iter().map(|(u, v)| (u.as_str(), v.as_str())).collect();
        let inner = CausalGraph::from_edges(&dir_refs, &bi_refs).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Construct a `CausalGraph` from directed `(u, v)` and optional bidirected `(u, v)` edges.
    #[staticmethod]
    #[pyo3(signature = (directed, bidirected = None))]
    fn from_edges(
        directed: Vec<(String, String)>,
        bidirected: Option<Vec<(String, String)>>,
    ) -> PyResult<Self> {
        Self::new(Some(directed), bidirected)
    }

    /// Parse a `CausalGraph` from a Graphviz DOT string or edge-list specification.
    #[staticmethod]
    fn from_dot(dot_str: &str) -> PyResult<Self> {
        let inner = CausalGraph::from_dot(dot_str).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Insert a node into the graph (idempotent).
    fn add_node(&mut self, name: &str) -> PyResult<()> {
        self.inner.add_node(name).map_err(so_err_to_py)?;
        Ok(())
    }

    /// Add a directed causal edge `from_node -> to_node`, validating strict acyclicity.
    fn add_directed(&mut self, from_node: &str, to_node: &str) -> PyResult<()> {
        self.inner
            .add_directed(from_node, to_node)
            .map_err(so_err_to_py)?;
        Ok(())
    }

    /// Add a bidirected latent-confounder arc `u <-> v`.
    fn add_bidirected(&mut self, u: &str, v: &str) -> PyResult<()> {
        self.inner.add_bidirected(u, v).map_err(so_err_to_py)?;
        Ok(())
    }

    /// Ordered list of all node names in the causal graph.
    #[getter]
    fn nodes(&self) -> Vec<String> {
        self.inner.nodes()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Direct parents of `node`.
    fn parents(&self, node: &str) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .parents(node)
            .map_err(so_err_to_py)?
            .into_iter()
            .collect())
    }

    /// Direct children of `node`.
    fn children(&self, node: &str) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .children(node)
            .map_err(so_err_to_py)?
            .into_iter()
            .collect())
    }

    /// Bidirected latent-confounder neighbors of `node`.
    fn bidirected_neighbors(&self, node: &str) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .bidirected_neighbors(node)
            .map_err(so_err_to_py)?
            .into_iter()
            .collect())
    }

    /// Ancestors (inclusive) of one or more `targets`.
    fn ancestors(&self, targets: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        let names = extract_str_list(targets)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        Ok(self
            .inner
            .ancestors(&refs)
            .map_err(so_err_to_py)?
            .into_iter()
            .collect())
    }

    /// Descendants (inclusive) of one or more `targets`.
    fn descendants(&self, targets: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        let names = extract_str_list(targets)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        Ok(self
            .inner
            .descendants(&refs)
            .map_err(so_err_to_py)?
            .into_iter()
            .collect())
    }

    /// Deterministic topological ordering of all nodes.
    fn topological_order(&self) -> Vec<String> {
        self.inner.topological_order()
    }

    /// Confounded components (c-components / districts) of the ADMG.
    fn c_components(&self) -> Vec<Vec<String>> {
        self.inner
            .c_components()
            .into_iter()
            .map(|c| c.into_iter().collect())
            .collect()
    }

    /// Confounded component (district) containing `node`.
    fn c_component_of(&self, node: &str) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .c_component_of(node)
            .map_err(so_err_to_py)?
            .into_iter()
            .collect())
    }

    /// Induced subgraph `G[nodes]` keeping only `nodes` and edges with both endpoints in `nodes`.
    fn induced_subgraph(&self, nodes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let names = extract_str_list(nodes)?;
        let inner = apply_graph_node_set(&self.inner, names, CausalGraph::induced_subgraph);
        Ok(Self { inner })
    }

    /// Subgraph `G \ nodes` obtained by deleting all specified `nodes` and incident edges.
    fn remove_nodes(&self, nodes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let names = extract_str_list(nodes)?;
        let inner = apply_graph_node_set(&self.inner, names, CausalGraph::remove_nodes);
        Ok(Self { inner })
    }

    /// Interventional mutilated graph `G_{overline{nodes}}` removing incoming directed and bidirected edges into `nodes`.
    fn mutilate_incoming(&self, nodes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let names = extract_str_list(nodes)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let inner = self.inner.mutilate_incoming(&refs).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Interventional mutilated graph `G_{underline{nodes}}` removing outgoing directed edges from `nodes`.
    fn mutilate_outgoing(&self, nodes: &Bound<'_, PyAny>) -> PyResult<Self> {
        let names = extract_str_list(nodes)?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let inner = self.inner.mutilate_outgoing(&refs).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Exact Bayes-Ball d-separation / m-separation query `X _|_ Y | Z`.
    #[pyo3(signature = (x, y, z = None))]
    fn d_separated(
        &self,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let xv = extract_str_list(x)?;
        let yv = extract_str_list(y)?;
        let zv = match z {
            Some(z_obj) => extract_str_list(z_obj)?,
            None => Vec::new(),
        };
        let xr: Vec<&str> = xv.iter().map(String::as_str).collect();
        let yr: Vec<&str> = yv.iter().map(String::as_str).collect();
        let zr: Vec<&str> = zv.iter().map(String::as_str).collect();
        self.inner
            .is_d_separated(&xr, &yr, &zr)
            .map_err(so_err_to_py)
    }

    /// Generalized ADMG Markov blanket of `node`.
    fn markov_blanket(&self, node: &str) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .markov_blanket(node)
            .map_err(so_err_to_py)?
            .into_iter()
            .collect())
    }

    /// Test whether `z` satisfies Pearl's exact Backdoor Criterion for `(treatment, outcome)`.
    fn is_valid_backdoor_set(
        &self,
        treatment: &str,
        outcome: &str,
        z: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let zv = extract_str_list(z)?;
        let zr: Vec<&str> = zv.iter().map(String::as_str).collect();
        self.inner
            .is_valid_backdoor_set(treatment, outcome, &zr)
            .map_err(so_err_to_py)
    }

    /// Discover minimal valid backdoor adjustment sets for `(treatment, outcome)`.
    fn backdoor_sets(
        &self,
        py: Python<'_>,
        treatment: &str,
        outcome: &str,
    ) -> PyResult<Vec<Vec<String>>> {
        py.detach(|| self.inner.find_backdoor_sets(treatment, outcome))
            .map_err(so_err_to_py)
    }

    /// Discover minimal valid frontdoor mediator sets for `(treatment, outcome)`.
    fn frontdoor_sets(
        &self,
        py: Python<'_>,
        treatment: &str,
        outcome: &str,
    ) -> PyResult<Vec<Vec<String>>> {
        py.detach(|| self.inner.find_frontdoor_sets(treatment, outcome))
            .map_err(so_err_to_py)
    }

    /// Discover graphical Instrumental Variable (IV) candidates for `(treatment, outcome)`.
    #[pyo3(signature = (treatment, outcome, conditioning = None))]
    fn instrumental_variables(
        &self,
        treatment: &str,
        outcome: &str,
        conditioning: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let wv = match conditioning {
            Some(c) => extract_str_list(c)?,
            None => Vec::new(),
        };
        let wr: Vec<&str> = wv.iter().map(String::as_str).collect();
        self.inner
            .find_instrumental_variables(treatment, outcome, &wr)
            .map_err(so_err_to_py)
    }

    /// Run the complete Shpitser-Pearl (2006) recursive `ID` algorithm for `P(outcome | do(treatment))`.
    fn identify<'py>(
        &self,
        py: Python<'py>,
        treatment: &str,
        outcome: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let res = py
            .detach(|| self.inner.identify_causal_effect(treatment, outcome))
            .map_err(so_err_to_py)?;
        identification_result_to_dict(py, res)
    }

    /// Run the Shpitser-Pearl (2006) `ID` algorithm for a general joint intervention `P(y | do(x))`.
    fn identify_joint<'py>(
        &self,
        py: Python<'py>,
        y: &Bound<'py, PyAny>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let yv = extract_str_list(y)?;
        let xv = extract_str_list(x)?;
        let res = py
            .detach(|| {
                let yr: Vec<&str> = yv.iter().map(String::as_str).collect();
                let xr: Vec<&str> = xv.iter().map(String::as_str).collect();
                self.inner.identify_joint_effect(&yr, &xr)
            })
            .map_err(so_err_to_py)?;
        identification_result_to_dict(py, res)
    }
}

// ============================================================================
// 4. Refuters & Unobserved-Confounding Sensitivity Analysis
// ============================================================================

/// Frozen rich result handle returned by `e_value`.
#[pyclass(frozen, mapping, name = "EValueResult", module = "statoxide.causal")]
struct PyEValueResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyEValueResult, "EValueResult");

/// Frozen rich result handle returned by `cinelli_hazlett_sensitivity`.
#[pyclass(
    frozen,
    mapping,
    name = "CinelliHazlettResult",
    module = "statoxide.causal"
)]
struct PyCinelliHazlettResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyCinelliHazlettResult, "CinelliHazlettResult");

/// Frozen rich result handle returned by `benchmark_confounder`.
#[pyclass(
    frozen,
    mapping,
    name = "BenchmarkConfounderResult",
    module = "statoxide.causal"
)]
struct PyBenchmarkConfounderResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyBenchmarkConfounderResult, "BenchmarkConfounderResult");

/// Frozen rich result handle returned by causal refuter functions.
#[pyclass(
    frozen,
    mapping,
    name = "RefutationResult",
    module = "statoxide.causal"
)]
struct PyRefutationResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyRefutationResult, "RefutationResult");

/// Frozen rich result handle returned by `covariate_balance_smd`.
#[pyclass(
    frozen,
    mapping,
    name = "CovariateBalanceResult",
    module = "statoxide.causal"
)]
struct PyCovariateBalanceResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyCovariateBalanceResult, "CovariateBalanceResult");

/// Frozen rich result handle returned by `crump_overlap_mask`.
#[pyclass(
    frozen,
    mapping,
    name = "OverlapMaskResult",
    module = "statoxide.causal"
)]
struct PyOverlapMaskResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyOverlapMaskResult, "OverlapMaskResult");

/// Frozen rich result handle returned by `fit_matching`.
#[pyclass(frozen, mapping, name = "MatchingResult", module = "statoxide.causal")]
struct PyMatchingResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyMatchingResult, "MatchingResult");

/// Frozen rich result handle returned by classical observational causal estimators
/// (`fit_ipw`, `fit_aipw`, `fit_tmle`).
#[pyclass(
    frozen,
    mapping,
    name = "CausalEffectResult",
    module = "statoxide.causal"
)]
struct PyCausalEffectResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyCausalEffectResult, "CausalEffectResult");

/// Frozen rich result handle returned by DoubleML estimators (`fit_dml_plr`, `fit_dml_pliv`,
/// `fit_dml_irm`, `fit_dml_iivm`, `fit_dml_did`, `fit_dml_did_cs`, `fit_dml_ssm`, `fit_dml_apo`,
/// `fit_dml_apo_all`, `dml_apo_contrast`).
#[pyclass(frozen, mapping, name = "DmlResult", module = "statoxide.causal")]
struct PyDmlResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyDmlResult, "DmlResult");

/// Frozen rich result handle returned by `multiplier_bootstrap`.
#[pyclass(
    frozen,
    mapping,
    name = "MultiplierBootstrapResult",
    module = "statoxide.causal"
)]
struct PyMultiplierBootstrapResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyMultiplierBootstrapResult, "MultiplierBootstrapResult");

/// Frozen rich result handle returned by `dml_sensitivity_bounds`.
#[pyclass(
    frozen,
    mapping,
    name = "DmlSensitivityResult",
    module = "statoxide.causal"
)]
struct PyDmlSensitivityResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyDmlSensitivityResult, "DmlSensitivityResult");

/// Frozen rich result handle returned by `blp_test`.
#[pyclass(frozen, mapping, name = "BlpTestResult", module = "statoxide.causal")]
struct PyBlpTestResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyBlpTestResult, "BlpTestResult");

/// Frozen rich result handle returned by `gates_test`.
#[pyclass(frozen, mapping, name = "GatesTestResult", module = "statoxide.causal")]
struct PyGatesTestResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyGatesTestResult, "GatesTestResult");

/// Frozen rich result handle returned by `uplift_qini_autoc`.
#[pyclass(
    frozen,
    mapping,
    name = "UpliftRateResult",
    module = "statoxide.causal"
)]
struct PyUpliftRateResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyUpliftRateResult, "UpliftRateResult");

/// Frozen rich result handle returned by `ci_test`.
#[pyclass(frozen, mapping, name = "CiTestResult", module = "statoxide.causal")]
struct PyCiTestResult {
    data: Py<PyDict>,
}

crate::impl_frozen_dict_handle!(PyCiTestResult, "CiTestResult");

/// Compute the VanderWeele & Ding (2017) E-value for an effect estimate and optional CI bound.
#[pyfunction]
#[pyo3(signature = (estimate, ci_bound = None, scale = "rr", rare_outcome = false))]
fn e_value<'py>(
    py: Python<'py>,
    estimate: f64,
    ci_bound: Option<f64>,
    scale: &str,
    rare_outcome: bool,
) -> PyResult<PyEValueResult> {
    let sc = parse_e_value_scale(scale, rare_outcome)?;
    let res = so_causal::e_value(estimate, ci_bound, sc).map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("e_value_point", res.e_value_point)?;
    out.set_item("e_value_ci", res.e_value_ci)?;
    out.set_item("approx_rr", res.approx_rr)?;
    out.set_item("scale", e_value_scale_label(res.scale))?;
    Ok(PyEValueResult::from_dict(out))
}

/// Cinelli & Hazlett (2020) omitted variable bias sensitivity analysis.
#[pyfunction]
#[pyo3(signature = (
    estimate,
    se,
    df,
    r2_yz_dx = None,
    r2_dz_x = None,
    q = 1.0,
    alpha = 0.05,
    r2_dz = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Cinelli-Hazlett sensitivity analysis parameters and aliases"
)]
fn cinelli_hazlett_sensitivity<'py>(
    py: Python<'py>,
    estimate: f64,
    se: f64,
    df: f64,
    r2_yz_dx: Option<f64>,
    r2_dz_x: Option<f64>,
    q: f64,
    alpha: f64,
    r2_dz: Option<f64>,
) -> PyResult<PyCinelliHazlettResult> {
    let dz = r2_dz_x.or(r2_dz).unwrap_or(0.0);
    let yz = r2_yz_dx.unwrap_or(0.0);
    let res = so_causal::cinelli_hazlett_sensitivity(estimate, se, df, dz, yz, q, alpha)
        .map_err(so_err_to_py)?;
    Ok(PyCinelliHazlettResult::from_dict(cinelli_result_to_dict(
        py, res,
    )?))
}

/// Cinelli & Hazlett (2020) Theorem 2 observed-covariate confounder benchmarking.
///
/// Supply either explicit partial $R^2$ benchmarks (`r2_dxj` and `r2_yxj_d`) or a
/// benchmark covariate $t$-statistic (`t_benchmark`, mapped via $R^2 = t^2 / (t^2 + \mathrm{df})$).
#[pyfunction]
#[pyo3(signature = (
    estimate,
    se,
    df,
    r2_dxj = None,
    r2_yxj_d = None,
    kd = 1.0,
    ky = 1.0,
    q = 1.0,
    alpha = 0.05,
    t_benchmark = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches Cinelli-Hazlett Theorem 2 benchmarking surface"
)]
fn benchmark_confounder<'py>(
    py: Python<'py>,
    estimate: f64,
    se: f64,
    df: f64,
    r2_dxj: Option<f64>,
    r2_yxj_d: Option<f64>,
    kd: f64,
    ky: f64,
    q: f64,
    alpha: f64,
    t_benchmark: Option<f64>,
) -> PyResult<PyBenchmarkConfounderResult> {
    let (dxj, yxj) = match (r2_dxj, r2_yxj_d, t_benchmark) {
        (Some(d), Some(y), _) => (d, y),
        (d_opt, y_opt, Some(tb)) => {
            if !tb.is_finite() || !df.is_finite() || df <= 0.0 {
                return Err(PyValueError::new_err(
                    "benchmark_confounder requires finite `t_benchmark` and `df > 0`",
                ));
            }
            let r2 = (tb * tb) / (tb * tb + df);
            (d_opt.unwrap_or(r2), y_opt.unwrap_or(r2))
        }
        _ => {
            return Err(PyValueError::new_err(
                "benchmark_confounder requires either both (`r2_dxj`, `r2_yxj_d`) or `t_benchmark`",
            ));
        }
    };
    let res: BenchmarkConfounderResult =
        so_causal::benchmark_confounder_from_stats(estimate, se, df, dxj, yxj, kd, ky, q, alpha)
            .map_err(so_err_to_py)?;
    let sens_dict = cinelli_result_to_dict(py, res.sensitivity)?;
    let out = PyDict::new(py);
    out.set_item("r2_dz", res.r2_dz)?;
    out.set_item("r2_yz_dx", res.r2_yz_dx)?;
    out.set_item("k_d", res.k_d)?;
    out.set_item("k_y", res.k_y)?;
    out.set_item("rv_q", res.sensitivity.rv_q)?;
    out.set_item("rv_qa", res.sensitivity.rv_q_alpha)?;
    out.set_item("adjusted_estimate", res.sensitivity.adjusted_estimate)?;
    out.set_item("adjusted_se", res.sensitivity.adjusted_se)?;
    out.set_item("adjusted_t", res.sensitivity.adjusted_t_stat)?;
    out.set_item("adjusted_p_value", res.sensitivity.adjusted_p_value)?;
    out.set_item("sensitivity", sens_dict)?;
    Ok(PyBenchmarkConfounderResult::from_dict(out))
}

/// Placebo treatment refuter: permutes `d` and tests whether the effect collapses to zero.
#[pyfunction]
#[pyo3(signature = (y, d, x, estimator, n_sims = 50, alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoWhy placebo_treatment_refuter signature"
)]
fn placebo_treatment_refuter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimator: &Bound<'py, PyAny>,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyRefutationResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cb = make_refuter_callback(estimator)?;
    let res = py
        .detach(|| so_causal::placebo_treatment_refuter(ys, ds, xr, cb, n_sims, alpha, seed))
        .map_err(so_err_to_py)?;
    Ok(PyRefutationResult::from_dict(refutation_result_to_dict(
        py, res,
    )?))
}

/// Random common cause refuter: appends standard normal noise to `x` and tests stability.
#[pyfunction]
#[pyo3(signature = (y, d, x, estimator, n_sims = 50, alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoWhy random_common_cause_refuter signature"
)]
fn random_common_cause_refuter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimator: &Bound<'py, PyAny>,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyRefutationResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cb = make_refuter_callback(estimator)?;
    let res = py
        .detach(|| so_causal::random_common_cause_refuter(ys, ds, xr, cb, n_sims, alpha, seed))
        .map_err(so_err_to_py)?;
    Ok(PyRefutationResult::from_dict(refutation_result_to_dict(
        py, res,
    )?))
}

/// Data subset refuter: repeatedly subsamples `subset_fraction` of rows and tests stability.
#[pyfunction]
#[pyo3(signature = (y, d, x, estimator, subset_fraction = 0.8, n_sims = 50, alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoWhy data_subset_refuter signature"
)]
fn data_subset_refuter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimator: &Bound<'py, PyAny>,
    subset_fraction: f64,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyRefutationResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cb = make_refuter_callback(estimator)?;
    let res = py
        .detach(|| {
            so_causal::data_subset_refuter(ys, ds, xr, cb, subset_fraction, n_sims, alpha, seed)
        })
        .map_err(so_err_to_py)?;
    Ok(PyRefutationResult::from_dict(refutation_result_to_dict(
        py, res,
    )?))
}

/// Bootstrap refuter: resamples observations with replacement and tests stability.
#[pyfunction]
#[pyo3(signature = (y, d, x, estimator, n_sims = 50, alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoWhy bootstrap_refuter signature"
)]
fn bootstrap_refuter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimator: &Bound<'py, PyAny>,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyRefutationResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cb = make_refuter_callback(estimator)?;
    let res = py
        .detach(|| so_causal::bootstrap_refuter(ys, ds, xr, cb, n_sims, alpha, seed))
        .map_err(so_err_to_py)?;
    Ok(PyRefutationResult::from_dict(refutation_result_to_dict(
        py, res,
    )?))
}

/// Dummy outcome refuter: replaces `y` with matched Gaussian noise and tests null collapse.
#[pyfunction]
#[pyo3(signature = (y, d, x, estimator, n_sims = 50, alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoWhy dummy_outcome_refuter signature"
)]
fn dummy_outcome_refuter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimator: &Bound<'py, PyAny>,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> PyResult<PyRefutationResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cb = make_refuter_callback(estimator)?;
    let res = py
        .detach(|| so_causal::dummy_outcome_refuter(ys, ds, xr, cb, n_sims, alpha, seed))
        .map_err(so_err_to_py)?;
    Ok(PyRefutationResult::from_dict(refutation_result_to_dict(
        py, res,
    )?))
}

// ============================================================================
// 5. Classical Observational Causal Estimators
// ============================================================================

/// Compute treated vs control Standardized Mean Differences (SMD) and variance ratios.
#[pyfunction]
#[pyo3(signature = (x, d, weights = None))]
fn covariate_balance_smd<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyCovariateBalanceResult> {
    let xh = extract_design_2d(x)?;
    let dh = Array1F64::extract(d)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ds = dh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let res = py
        .detach(|| so_causal::covariate_balance_smd(xr, ds, ws))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("mean_treated", vec_f64_to_pyarray1(py, res.mean_treated))?;
    out.set_item("mean_control", vec_f64_to_pyarray1(py, res.mean_control))?;
    out.set_item("var_treated", vec_f64_to_pyarray1(py, res.var_treated))?;
    out.set_item("var_control", vec_f64_to_pyarray1(py, res.var_control))?;
    out.set_item("smd", vec_f64_to_pyarray1(py, res.smd))?;
    out.set_item(
        "variance_ratio",
        vec_f64_to_pyarray1(py, res.variance_ratio),
    )?;
    out.set_item("max_abs_smd", res.max_abs_smd)?;
    Ok(PyCovariateBalanceResult::from_dict(out))
}

/// Compute Crump et al. (2009) variance-optimal or fixed-cutoff propensity overlap trimming mask.
#[pyfunction]
#[pyo3(signature = (propensity, alpha = None))]
fn crump_overlap_mask<'py>(
    py: Python<'py>,
    propensity: &Bound<'py, PyAny>,
    alpha: Option<f64>,
) -> PyResult<PyOverlapMaskResult> {
    let ph = Array1F64::extract(propensity)?;
    let ps = ph.as_slice()?;
    let res = py
        .detach(|| so_causal::crump_overlap_mask(ps, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("mask", vec_bool_to_pyarray1(py, res.mask))?;
    out.set_item("alpha", res.threshold)?;
    out.set_item("threshold", res.threshold)?;
    out.set_item("n_kept", res.n_kept)?;
    out.set_item("n_trimmed", res.n_trimmed)?;
    Ok(PyOverlapMaskResult::from_dict(out))
}

/// Abadie-Imbens (2006, 2011) nearest-k matching estimator with regression bias adjustment.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    k = 1,
    metric = "mahalanobis",
    estimand = "ate",
    bias_adjust = true,
    caliper = None,
    propensity_scores = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches MatchingConfig hyperparameter surface"
)]
fn fit_matching<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    k: usize,
    metric: &str,
    estimand: &str,
    bias_adjust: bool,
    caliper: Option<f64>,
    propensity_scores: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyMatchingResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let parsed_metric = match metric.to_ascii_lowercase().as_str() {
        "mahalanobis" | "mahal" => MatchingMetric::Mahalanobis,
        "euclidean" | "standardized_euclidean" | "standardized" => {
            MatchingMetric::StandardizedEuclidean
        }
        "propensity" | "pscore" => {
            let ps_obj = propensity_scores.ok_or_else(|| {
                PyValueError::new_err(
                    "metric='propensity' requires `propensity_scores` to be provided",
                )
            })?;
            let ps_h = Array1F64::extract(ps_obj)?;
            MatchingMetric::Propensity {
                scores: ps_h.as_slice()?.to_vec(),
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid matching metric `{other}` (expected 'mahalanobis', 'standardized_euclidean', or 'propensity')"
            )));
        }
    };
    let cfg = MatchingConfig {
        estimand: parse_estimand(estimand)?,
        metric: parsed_metric,
        n_neighbors: k,
        caliper,
        bias_adjustment: bias_adjust,
        alpha,
    };
    let res = py
        .detach(|| MatchingEstimator::fit(ys, ds, xr, &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("se", res.std_error)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    out.set_item("estimand", estimand_label(res.estimand))?;
    out.set_item("n_matched", res.n_matched)?;
    out.set_item("n_dropped", res.n_dropped)?;
    out.set_item("match_counts", vec_f64_to_pyarray1(py, res.match_counts))?;
    Ok(PyMatchingResult::from_dict(out))
}

/// Inverse Probability Weighting (Horvitz-Thompson or stabilized Hajek IPW).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    estimand = "ate",
    stabilized = true,
    trim = 0.01,
    ml_m = None,
    seed = 42,
    n_folds = 5,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches IpwConfig hyperparameter surface"
)]
fn fit_ipw<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimand: &str,
    stabilized: bool,
    trim: f64,
    ml_m: Option<&Bound<'py, PyAny>>,
    seed: u64,
    n_folds: usize,
    alpha: f64,
) -> PyResult<PyCausalEffectResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let prop_clf = parse_classifier_opt(ml_m, "logit")?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cfg = IpwConfig {
        estimand: parse_estimand(estimand)?,
        stabilized,
        n_folds,
        propensity_clip: trim,
        alpha,
        seed,
    };
    let res = py
        .detach(|| IpwEstimator::fit(ys, ds, xr, prop_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCausalEffectResult::from_dict(classical_result_to_dict(
        py, res,
    )?))
}

/// Cross-fitted Doubly Robust Augmented IPW (AIPW) estimator with EIF standard errors.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    estimand = "ate",
    n_folds = 5,
    trim = 0.01,
    ml_g = None,
    ml_m = None,
    seed = 42,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches AipwConfig hyperparameter surface"
)]
fn fit_aipw<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimand: &str,
    n_folds: usize,
    trim: f64,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    seed: u64,
    alpha: f64,
) -> PyResult<PyCausalEffectResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let out_reg = parse_regressor_opt(ml_g, "ridge")?;
    let prop_clf = parse_classifier_opt(ml_m, "logit")?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cfg = AipwConfig {
        estimand: parse_estimand(estimand)?,
        n_folds,
        propensity_clip: trim,
        alpha,
        seed,
    };
    let res = py
        .detach(|| AipwEstimator::fit(ys, ds, xr, out_reg.as_ref(), prop_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCausalEffectResult::from_dict(classical_result_to_dict(
        py, res,
    )?))
}

/// Targeted Maximum Likelihood Estimation (van der Laan & Rubin 2006) / CV-TMLE.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    estimand = "ate",
    n_folds = 5,
    trim = 0.01,
    ml_g = None,
    ml_m = None,
    seed = 42,
    max_iter = 100,
    tol = 1e-10,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches TmleConfig hyperparameter surface"
)]
fn fit_tmle<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    estimand: &str,
    n_folds: usize,
    trim: f64,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    seed: u64,
    max_iter: usize,
    tol: f64,
    alpha: f64,
) -> PyResult<PyCausalEffectResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let out_reg = parse_regressor_opt(ml_g, "ridge")?;
    let prop_clf = parse_classifier_opt(ml_m, "logit")?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let cfg = TmleConfig {
        estimand: parse_estimand(estimand)?,
        n_folds,
        propensity_clip: trim,
        max_iter,
        tol,
        alpha,
        seed,
    };
    let res = py
        .detach(|| TmleEstimator::fit(ys, ds, xr, out_reg.as_ref(), prop_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("estimate", res.estimate)?;
    out.set_item("std_error", res.std_error)?;
    out.set_item("se", res.std_error)?;
    out.set_item("z_stat", res.z_stat)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("conf_int", conf_int_to_dict(py, res.conf_int)?)?;
    out.set_item("epsilon", res.epsilon)?;
    out.set_item("converged", res.converged)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item(
        "influence_function",
        vec_f64_to_pyarray1(py, res.influence_function),
    )?;
    out.set_item(
        "propensity_scores",
        vec_f64_to_pyarray1(py, res.propensity_scores),
    )?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("estimand", estimand_label(res.estimand))?;
    Ok(PyCausalEffectResult::from_dict(out))
}

// ============================================================================
// 6. DoubleML Suite (Chernozhukov et al. 2018)
// ============================================================================

/// DoubleML Partially Linear Regression (PLR) supporting single or multiple treatments.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    ml_l = None,
    ml_m = None,
    score = "partialling_out",
    n_folds = 5,
    n_rep = 1,
    clusters = None,
    seed = 42,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML PLR configuration surface"
)]
fn fit_dml_plr<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    ml_l: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    score: &str,
    n_folds: usize,
    n_rep: usize,
    clusters: Option<&Bound<'py, PyAny>>,
    seed: u64,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    enum TreatmentInput<'a> {
        Single(Array1F64<'a>),
        Multi(Array2F64<'a>),
    }

    let yh = Array1F64::extract(y)?;
    let dh = match Array1F64::extract(d) {
        Ok(d1) => TreatmentInput::Single(d1),
        Err(_) => TreatmentInput::Multi(extract_design_2d(d)?),
    };
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let l_reg = parse_regressor_opt(ml_l, "ridge")?;
    let m_reg = parse_regressor_opt(ml_m, "ridge")?;
    let score_kind = parse_plr_score(score)?;
    let cfg = DmlConfig {
        n_folds,
        n_rep,
        propensity_clip: 0.01,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = match &dh {
        TreatmentInput::Single(d1) => {
            let ds = d1.as_slice()?;
            py.detach(|| {
                DmlPlr::fit_single(ys, ds, xr, l_reg.as_ref(), m_reg.as_ref(), score_kind, &cfg)
            })
            .map_err(so_err_to_py)?
        }
        TreatmentInput::Multi(d2) => {
            let dr = d2.as_mat_ref()?;
            py.detach(|| DmlPlr::fit(ys, dr, xr, l_reg.as_ref(), m_reg.as_ref(), score_kind, &cfg))
                .map_err(so_err_to_py)?
        }
    };
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// DoubleML Partially Linear Instrumental Variable (PLIV) model.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    z,
    x,
    ml_l = None,
    ml_m = None,
    ml_r = None,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML PLIV configuration surface"
)]
fn fit_dml_pliv<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    ml_l: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    ml_r: Option<&Bound<'py, PyAny>>,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let zh = Array1F64::extract(z)?;
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let l_reg = parse_regressor_opt(ml_l, "ridge")?;
    let m_reg = parse_regressor_opt(ml_m, "ridge")?;
    let r_reg = parse_regressor_opt(ml_r, "ridge")?;
    let cfg = DmlConfig {
        n_folds,
        n_rep,
        propensity_clip: 0.01,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let zs = zh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| {
            DmlPliv::fit(
                ys,
                ds,
                zs,
                xr,
                l_reg.as_ref(),
                m_reg.as_ref(),
                r_reg.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// DoubleML Interactive Regression Model (IRM) for binary treatments (ATE & ATTE).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    ml_g = None,
    ml_m = None,
    score = "ate",
    trim = 0.01,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML IRM configuration surface"
)]
fn fit_dml_irm<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    score: &str,
    trim: f64,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let score_kind = parse_irm_score(score)?;
    let cfg = DmlConfig {
        n_folds,
        n_rep,
        propensity_clip: trim,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| DmlIrm::fit(ys, ds, xr, g_reg.as_ref(), m_clf.as_ref(), score_kind, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// DoubleML Interactive Instrumental Variable Model (IIVM) for LATE under binary Z and D.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    z,
    x,
    ml_g = None,
    ml_m = None,
    ml_r = None,
    trim = 0.01,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML IIVM configuration surface"
)]
fn fit_dml_iivm<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    ml_r: Option<&Bound<'py, PyAny>>,
    trim: f64,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let zh = Array1F64::extract(z)?;
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let r_clf = parse_classifier_opt(ml_r, "logit")?;
    let cfg = DmlConfig {
        n_folds,
        n_rep,
        propensity_clip: trim,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let zs = zh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| {
            DmlIivm::fit(
                ys,
                ds,
                zs,
                xr,
                g_reg.as_ref(),
                m_clf.as_ref(),
                r_clf.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// Panel DoubleML Difference-in-Differences (Sant'Anna & Zhao 2020; Chang 2020).
#[pyfunction]
#[pyo3(signature = (
    y_pre,
    y_post,
    d,
    x,
    ml_g = None,
    ml_m = None,
    in_sample_normalization = true,
    trim = 0.01,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML Panel DiD configuration surface"
)]
fn fit_dml_did<'py>(
    py: Python<'py>,
    y_pre: &Bound<'py, PyAny>,
    y_post: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    in_sample_normalization: bool,
    trim: f64,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let y0h = Array1F64::extract(y_pre)?;
    let y1h = Array1F64::extract(y_post)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let cfg = DmlConfig {
        n_folds,
        n_rep,
        propensity_clip: trim,
        alpha,
        seed,
        clusters: cl,
    };
    let y0s = y0h.as_slice()?;
    let y1s = y1h.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| {
            DmlDid::fit(
                y0s,
                y1s,
                ds,
                xr,
                g_reg.as_ref(),
                m_clf.as_ref(),
                in_sample_normalization,
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// Repeated Cross-Section DoubleML Difference-in-Differences (Sant'Anna & Zhao 2020).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    t,
    x,
    ml_g = None,
    ml_m = None,
    trim = 0.01,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML Repeated Cross-Section DiD configuration surface"
)]
fn fit_dml_did_cs<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    t: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    trim: f64,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let th = Array1F64::extract(t)?;
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let cfg = DmlConfig {
        n_folds,
        n_rep,
        propensity_clip: trim,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let ts = th.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| DmlDidCs::fit(ys, ds, ts, xr, g_reg.as_ref(), m_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// DoubleML Sample Selection Model under Missing-At-Random (MAR) selection (Bia et al. 2023).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    s,
    x,
    ml_g = None,
    ml_pi = None,
    ml_m = None,
    trim = 0.01,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML SSM configuration surface"
)]
fn fit_dml_ssm<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    s: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_pi: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    trim: f64,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let sh = Array1F64::extract(s)?;
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let pi_clf = parse_classifier_opt(ml_pi, "logit")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let cfg = DmlConfig {
        n_folds,
        n_rep,
        propensity_clip: trim,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let ss = sh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| {
            DmlSsm::fit(
                ys,
                ds,
                ss,
                xr,
                g_reg.as_ref(),
                pi_clf.as_ref(),
                m_clf.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// Simultaneous multiplier bootstrap computing uniform confidence bands and
/// Romano-Wolf (2005) stepdown FWER-adjusted p-values across DoubleML estimates.
#[pyfunction]
#[pyo3(signature = (estimates, psi, psi_a, n_boot = 500, method = "normal", alpha = 0.05, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML simultaneous multiplier_bootstrap signature"
)]
fn multiplier_bootstrap<'py>(
    py: Python<'py>,
    estimates: &Bound<'py, PyAny>,
    psi: &Bound<'py, PyAny>,
    psi_a: &Bound<'py, PyAny>,
    n_boot: usize,
    method: &str,
    alpha: f64,
    seed: u64,
) -> PyResult<PyMultiplierBootstrapResult> {
    let est_vec: Vec<f64> = if let Ok(scalar) = estimates.extract::<f64>() {
        vec![scalar]
    } else {
        Array1F64::extract(estimates)?.as_slice()?.to_vec()
    };
    let psi_rows = extract_score_rows(psi)?;
    let psi_a_rows = extract_score_rows(psi_a)?;
    let boot_method = parse_boot_method(method)?;
    let res = py
        .detach(|| {
            so_causal::multiplier_bootstrap(
                &est_vec,
                &psi_rows,
                &psi_a_rows,
                n_boot,
                boot_method,
                alpha,
                seed,
            )
        })
        .map_err(so_err_to_py)?;

    let out = PyDict::new(py);
    out.set_item("critical_value", res.critical_value)?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, res.std_errors))?;
    out.set_item("t_stats", vec_f64_to_pyarray1(py, res.t_stats))?;
    out.set_item(
        "joint_conf_int",
        conf_ints_to_pylist(py, &res.joint_conf_int)?,
    )?;
    out.set_item(
        "romano_wolf_p_values",
        vec_f64_to_pyarray1(py, res.romano_wolf_p_values),
    )?;
    out.set_item(
        "unadjusted_p_values",
        vec_f64_to_pyarray1(py, res.unadjusted_p_values),
    )?;
    out.set_item("n_boot", res.n_boot)?;
    out.set_item("alpha", res.alpha)?;
    Ok(PyMultiplierBootstrapResult::from_dict(out))
}

/// Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022) DoubleML omitted-variable
/// sensitivity bounds and robustness values (`rv`, `rva`).
#[pyfunction]
#[pyo3(signature = (
    dml_result_or_elements,
    cf_y = 0.03,
    cf_d = 0.03,
    rho = 1.0,
    alpha = 0.05,
    null_hypothesis = 0.0,
    index = 0,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DoubleML sensitivity bounds parameters plus coordinate index and optional clusters"
)]
fn dml_sensitivity_bounds<'py>(
    py: Python<'py>,
    dml_result_or_elements: &Bound<'py, PyAny>,
    cf_y: f64,
    cf_d: f64,
    rho: f64,
    alpha: f64,
    null_hypothesis: f64,
    index: usize,
    clusters: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyDmlSensitivityResult> {
    let d_owned = extract_dict_or_mapping(
        dml_result_or_elements,
        "dml_result_or_elements must be a fitted DML result handle/dict or sensitivity elements dict",
    )?;
    let d = &d_owned;

    let (theta, psi_k, psi_a_k, elements) = if let Some(se_obj) =
        d.get_item("sensitivity_elements")?
    {
        if se_obj.is_none() {
            return Err(PyValueError::new_err(
                "DML result has sensitivity_elements=None (supported by fit_dml_plr, fit_dml_irm, fit_dml_did, fit_dml_apo, fit_dml_apo_all)",
            ));
        }
        let res_partial = dml_result_from_pydict(dml_result_or_elements)?;
        if index >= res_partial.coef.len() {
            return Err(PyValueError::new_err(format!(
                "index ({index}) out of range for DML result with {} treatment coordinate(s)",
                res_partial.coef.len()
            )));
        }
        if index >= res_partial.psi.len() || index >= res_partial.psi_a.len() {
            return Err(PyValueError::new_err(format!(
                "index ({index}) out of range for DML score rows"
            )));
        }
        let elem = if let Ok(elem_dict) = se_obj.cast::<PyDict>() {
            if index != 0 {
                return Err(PyValueError::new_err(format!(
                    "index ({index}) out of range for single sensitivity_elements dict"
                )));
            }
            extract_sensitivity_elements_dict(elem_dict)?
        } else {
            let items: Vec<Bound<'py, PyAny>> = se_obj
                .try_iter()
                .map_err(|_| {
                    PyTypeError::new_err(
                        "sensitivity_elements must be a sequence of dicts or a single dict",
                    )
                })?
                .collect::<PyResult<_>>()?;
            let item = items.get(index).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "index ({index}) out of range for sensitivity_elements of length {}",
                    items.len()
                ))
            })?;
            let elem_dict = item.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("each sensitivity_elements entry must be a dict")
            })?;
            extract_sensitivity_elements_dict(elem_dict)?
        };
        (
            res_partial.coef[index],
            res_partial.psi[index].clone(),
            res_partial.psi_a[index].clone(),
            elem,
        )
    } else {
        let elem = extract_sensitivity_elements_dict(d)?;
        let theta = if let Some(t_obj) = d.get_item("theta")?
            && !t_obj.is_none()
        {
            t_obj.extract::<f64>()?
        } else if let Some(c_obj) = d.get_item("coef")?
            && !c_obj.is_none()
        {
            if let Ok(scalar) = c_obj.extract::<f64>() {
                scalar
            } else {
                let arr = Array1F64::extract(&c_obj)?;
                let s = arr.as_slice()?;
                *s.get(index).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "index ({index}) out of range for coef of length {}",
                        s.len()
                    ))
                })?
            }
        } else if let Some(e_obj) = d.get_item("estimate")?
            && !e_obj.is_none()
        {
            e_obj.extract::<f64>()?
        } else {
            return Err(PyValueError::new_err(
                "elements dict requires 'theta', 'coef', or 'estimate'",
            ));
        };
        let psi_obj = d
            .get_item("psi")?
            .ok_or_else(|| PyValueError::new_err("elements dict missing required key 'psi'"))?;
        let psi_a_obj = d
            .get_item("psi_a")?
            .ok_or_else(|| PyValueError::new_err("elements dict missing required key 'psi_a'"))?;
        let psi_rows = extract_score_rows(&psi_obj)?;
        let psi_a_rows = extract_score_rows(&psi_a_obj)?;
        let psi_k = psi_rows
            .get(index)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "index ({index}) out of range for psi with {} row(s)",
                    psi_rows.len()
                ))
            })?
            .clone();
        let psi_a_k = psi_a_rows
            .get(index)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "index ({index}) out of range for psi_a with {} row(s)",
                    psi_a_rows.len()
                ))
            })?
            .clone();
        (theta, psi_k, psi_a_k, elem)
    };

    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let cfg = DmlSensitivityConfig {
        cf_y,
        cf_d,
        rho,
        alpha,
        null_hypothesis,
        clusters: cl,
    };
    let res = py
        .detach(|| so_causal::dml_sensitivity_bounds(theta, &psi_k, &psi_a_k, &elements, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDmlSensitivityResult::from_dict(
        dml_sensitivity_result_to_dict(py, res)?,
    ))
}

/// DoubleML Average Potential Outcomes (APO) estimator for a single discrete treatment level.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    treatment_level,
    ml_g = None,
    ml_m = None,
    trim = 0.01,
    normalize_ipw = false,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DoubleML APO configuration and nuisance learner surface"
)]
fn fit_dml_apo<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    treatment_level: usize,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    trim: f64,
    normalize_ipw: bool,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let yh = Array1F64::extract(y)?;
    let ds = extract_discrete_levels(d)?;
    let xh = extract_design_2d(x)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let cfg = DmlApoConfig {
        n_folds,
        n_rep,
        trimming_threshold: trim,
        normalize_ipw,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| {
            DmlApo::fit(
                ys,
                &ds,
                xr,
                treatment_level,
                g_reg.as_ref(),
                m_clf.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// Joint DoubleML Average Potential Outcomes (APO) across multiple discrete `treatment_levels`
/// on shared cross-fitting folds with exact joint covariance matrix.
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    treatment_levels,
    ml_g = None,
    ml_m = None,
    trim = 0.01,
    normalize_ipw = false,
    n_folds = 5,
    n_rep = 1,
    seed = 42,
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DoubleML multi-arm APO configuration and nuisance learner surface"
)]
fn fit_dml_apo_all<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    treatment_levels: &Bound<'py, PyAny>,
    ml_g: Option<&Bound<'py, PyAny>>,
    ml_m: Option<&Bound<'py, PyAny>>,
    trim: f64,
    normalize_ipw: bool,
    n_folds: usize,
    n_rep: usize,
    seed: u64,
    clusters: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyDmlResult> {
    let yh = Array1F64::extract(y)?;
    let ds = extract_discrete_levels(d)?;
    let xh = extract_design_2d(x)?;
    let levels = extract_discrete_levels(treatment_levels)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let cfg = DmlApoConfig {
        n_folds,
        n_rep,
        trimming_threshold: trim,
        normalize_ipw,
        alpha,
        seed,
        clusters: cl,
    };
    let ys = yh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let res = py
        .detach(|| DmlApo::fit_all(ys, &ds, xr, &levels, g_reg.as_ref(), m_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

/// Pairwise contrast ATE `theta(d_1) - theta(d_0)` from two scalar DoubleML APO result handles/dicts
/// with exact influence-function standard error accounting for cross-arm score covariance.
#[pyfunction]
#[pyo3(signature = (apo_1, apo_0, alpha = 0.05, clusters = None))]
fn dml_apo_contrast<'py>(
    py: Python<'py>,
    apo_1: &Bound<'py, PyAny>,
    apo_0: &Bound<'py, PyAny>,
    alpha: f64,
    clusters: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyDmlResult> {
    let r1 = dml_result_from_pydict(apo_1)?;
    let r0 = dml_result_from_pydict(apo_0)?;
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let res = py
        .detach(|| DmlApo::contrast(&r1, &r0, alpha, cl.as_deref()))
        .map_err(so_err_to_py)?;
    Ok(PyDmlResult::from_dict(dml_result_to_dict(py, res)?))
}

// ============================================================================
// 7. EconML CATE Estimators, Heterogeneity Tests & Optimal Policy Trees
// ============================================================================

/// Fitted parametric linear CATE DoubleML model (`so_causal::LinearDml`).
#[pyclass(frozen, name = "LinearDml", module = "statoxide.causal")]
struct PyLinearDml {
    inner: LinearDml,
}

#[pymethods]
impl PyLinearDml {
    /// Predict pointwise CATE for every row of `x_new`.
    fn effect<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let eff = py.detach(|| self.inner.effect(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, eff))
    }

    /// Predict pointwise CATE with analytical standard errors and `(1 - alpha)` CIs.
    #[pyo3(signature = (x_new, alpha = 0.05))]
    fn effect_inference<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let pred = py
            .detach(|| self.inner.effect_interval(xr, alpha))
            .map_err(so_err_to_py)?;
        cate_prediction_to_dict(py, pred)
    }

    /// Compute estimated ATE, standard error, and `(1 - alpha)` CI.
    #[pyo3(signature = (alpha = 0.05))]
    fn ate_inference<'py>(&self, py: Python<'py>, alpha: f64) -> PyResult<Bound<'py, PyDict>> {
        let (ate, se, ci) = self.inner.ate_interval(alpha).map_err(so_err_to_py)?;
        let out = PyDict::new(py);
        out.set_item("ate", ate)?;
        out.set_item("se", se)?;
        out.set_item("std_error", se)?;
        out.set_item("conf_int", conf_int_to_dict(py, ci)?)?;
        Ok(out)
    }

    /// Estimated CATE heterogeneity coefficients (excluding intercept).
    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.coef)
    }

    /// Heteroskedasticity-robust standard errors of `coef`.
    #[getter]
    fn se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }

    /// Alias for `se`: heteroskedasticity-robust standard errors of `coef`.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }

    /// Two-sided Wald p-values for `coef`.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_values)
    }

    /// Estimated baseline CATE intercept term.
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }

    /// Average Treatment Effect (ATE) over the training sample.
    #[getter]
    fn ate(&self) -> f64 {
        self.inner.ate()
    }

    /// Number of training observations.
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    /// Cross-fitted outcome residuals `Y - E[Y | X, W]`.
    #[getter]
    fn y_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.y_tilde)
    }

    /// Cross-fitted treatment residuals `T - E[T | X, W]`.
    #[getter]
    fn t_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.t_tilde)
    }

    /// Convert fitted `LinearDml` summary into a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("intercept", self.inner.intercept)?;
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.coef))?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("se", PyArray1::from_slice(py, &self.inner.std_errors))?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.inner.p_values))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("fit_intercept", self.inner.fit_intercept)?;
        out.set_item("ate", self.inner.ate())?;
        out.set_item("y_tilde", PyArray1::from_slice(py, &self.inner.y_tilde))?;
        out.set_item("t_tilde", PyArray1::from_slice(py, &self.inner.t_tilde))?;
        out.set_item("n_obs", self.inner.n_obs)?;
        Ok(out)
    }
}

/// Fit a parametric linear CATE DoubleML model (`LinearDml`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    w = None,
    ml_y = None,
    ml_t = None,
    n_folds = 5,
    discrete_treatment = false,
    seed = 42,
    fit_intercept = true,
    vcov = "hc3",
    clusters = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches LinearDmlConfig and nuisance specification surface"
)]
fn fit_linear_dml(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    w: Option<&Bound<'_, PyAny>>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    n_folds: usize,
    discrete_treatment: bool,
    seed: u64,
    fit_intercept: bool,
    vcov: &str,
    clusters: Option<&Bound<'_, PyAny>>,
    alpha: f64,
) -> PyResult<PyLinearDml> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let wh = match w {
        Some(w_obj) => Some(extract_design_2d(w_obj)?),
        None => None,
    };
    let cl = match clusters {
        Some(c) => Some(extract_usize_vec(c)?),
        None => None,
    };
    let vcov_kind = parse_linear_vcov(vcov, cl.as_deref())?;
    let y_reg = parse_regressor_opt(ml_y, "ridge")?;
    let t_reg = parse_treatment_model(ml_t, discrete_treatment, "ridge", "logit")?;
    let cfg = LinearDmlConfig {
        n_folds,
        fit_intercept,
        vcov_kind,
        clusters: cl,
        alpha,
        seed,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let wr = match &wh {
        Some(m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let inner = py
        .detach(|| LinearDml::fit(ys, ds, xr, wr, y_reg.as_ref(), t_reg.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyLinearDml { inner })
}

/// Fitted high-dimensional Debiased Lasso CATE DoubleML model (`so_causal::SparseLinearDml`).
#[pyclass(frozen, name = "SparseLinearDml", module = "statoxide.causal")]
struct PySparseLinearDml {
    inner: SparseLinearDml,
}

#[pymethods]
impl PySparseLinearDml {
    /// Predict pointwise debiased CATE for every row of `x_new`.
    fn effect<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let eff = py.detach(|| self.inner.effect(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, eff))
    }

    /// Predict pointwise debiased CATE with post-selection SEs and `(1 - alpha)` CIs.
    #[pyo3(signature = (x_new, alpha = 0.05))]
    fn effect_inference<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let pred = py
            .detach(|| self.inner.effect_interval(xr, alpha))
            .map_err(so_err_to_py)?;
        cate_prediction_to_dict(py, pred)
    }

    /// Compute estimated ATE, standard error, and `(1 - alpha)` CI.
    #[pyo3(signature = (alpha = 0.05))]
    fn ate_inference<'py>(&self, py: Python<'py>, alpha: f64) -> PyResult<Bound<'py, PyDict>> {
        let (ate, se, ci) = self.inner.ate_interval(alpha).map_err(so_err_to_py)?;
        let out = PyDict::new(py);
        out.set_item("ate", ate)?;
        out.set_item("se", se)?;
        out.set_item("std_error", se)?;
        out.set_item("conf_int", conf_int_to_dict(py, ci)?)?;
        Ok(out)
    }

    /// Debiased high-dimensional CATE heterogeneity coefficients.
    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.coef)
    }

    /// Initial Lasso-penalized heterogeneity coefficients prior to debiasing.
    #[getter]
    fn lasso_coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.lasso_coef)
    }

    /// Asymptotic standard errors of debiased `coef`.
    #[getter]
    fn se<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }

    /// Alias for `se`: asymptotic standard errors of debiased `coef`.
    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }

    /// Two-sided Wald p-values for debiased `coef`.
    #[getter]
    fn p_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_values)
    }

    /// Estimated baseline CATE intercept term.
    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.intercept
    }

    /// Average Treatment Effect (ATE) over the training sample.
    #[getter]
    fn ate(&self) -> f64 {
        self.inner.ate()
    }

    /// Number of training observations.
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    /// Convert fitted `SparseLinearDml` summary into a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("intercept", self.inner.intercept)?;
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.coef))?;
        out.set_item(
            "lasso_coef",
            PyArray1::from_slice(py, &self.inner.lasso_coef),
        )?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("se", PyArray1::from_slice(py, &self.inner.std_errors))?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item("p_values", PyArray1::from_slice(py, &self.inner.p_values))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("fit_intercept", self.inner.fit_intercept)?;
        out.set_item("ate", self.inner.ate())?;
        out.set_item("y_tilde", PyArray1::from_slice(py, &self.inner.y_tilde))?;
        out.set_item("t_tilde", PyArray1::from_slice(py, &self.inner.t_tilde))?;
        out.set_item("n_obs", self.inner.n_obs)?;
        Ok(out)
    }
}

/// Fit a high-dimensional Debiased Lasso CATE DoubleML model (`SparseLinearDml`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    w = None,
    ml_y = None,
    ml_t = None,
    n_folds = 5,
    discrete_treatment = false,
    seed = 42,
    fit_intercept = true,
    lambda_init = None,
    lambda_nodewise = None,
    alpha = 0.05,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches SparseLinearDmlConfig hyperparameter surface"
)]
fn fit_sparse_linear_dml(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    w: Option<&Bound<'_, PyAny>>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    n_folds: usize,
    discrete_treatment: bool,
    seed: u64,
    fit_intercept: bool,
    lambda_init: Option<f64>,
    lambda_nodewise: Option<f64>,
    alpha: f64,
) -> PyResult<PySparseLinearDml> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let wh = match w {
        Some(w_obj) => Some(extract_design_2d(w_obj)?),
        None => None,
    };
    let y_reg = parse_regressor_opt(ml_y, "lasso")?;
    let t_reg = parse_treatment_model(ml_t, discrete_treatment, "lasso", "logit")?;
    let cfg = SparseLinearDmlConfig {
        n_folds,
        fit_intercept,
        debiased_config: DebiasedLassoConfig {
            fit_intercept: false,
            lambda_init,
            lambda_nodewise,
            n_folds,
            seed,
            alpha,
        },
        seed,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let wr = match &wh {
        Some(m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let inner = py
        .detach(|| SparseLinearDml::fit(ys, ds, xr, wr, y_reg.as_ref(), t_reg.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PySparseLinearDml { inner })
}

/// Fitted Nonparametric DoubleML CATE model (`so_causal::NonParamDml`).
#[pyclass(frozen, name = "NonParamDml", module = "statoxide.causal")]
struct PyNonParamDml {
    inner: NonParamDml,
}

#[pymethods]
impl PyNonParamDml {
    /// Predict heterogeneous CATE for every row of `x_new`.
    fn effect<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let eff = py.detach(|| self.inner.effect(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, eff))
    }

    /// Average Treatment Effect (ATE) over the training sample.
    #[getter]
    fn ate(&self) -> f64 {
        self.inner.ate()
    }

    /// Total number of training observations.
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }

    /// Number of observations retained after treatment-residual trimming.
    #[getter]
    fn n_used(&self) -> usize {
        self.inner.n_used()
    }

    /// Cross-fitted outcome residuals `Y - E[Y | X, W]`.
    #[getter]
    fn y_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.y_tilde())
    }

    /// Cross-fitted treatment residuals `T - E[T | X, W]`.
    #[getter]
    fn t_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.t_tilde())
    }

    /// Return fitted `NonParamDml` summary metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("ate", self.inner.ate())?;
        out.set_item("n_obs", self.inner.n_obs())?;
        out.set_item("n_used", self.inner.n_used())?;
        out.set_item("y_tilde", PyArray1::from_slice(py, self.inner.y_tilde()))?;
        out.set_item("t_tilde", PyArray1::from_slice(py, self.inner.t_tilde()))?;
        Ok(out)
    }
}

/// Fit a Nonparametric DoubleML model minimizing weighted Robinson R-loss (`NonParamDml`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    w = None,
    ml_y = None,
    ml_t = None,
    ml_final = None,
    n_folds = 5,
    discrete_treatment = false,
    min_t_tilde_tol = 1e-4,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches NonParamDmlConfig and nuisance specification surface"
)]
fn fit_nonparam_dml(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    w: Option<&Bound<'_, PyAny>>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    ml_final: Option<&Bound<'_, PyAny>>,
    n_folds: usize,
    discrete_treatment: bool,
    min_t_tilde_tol: f64,
    seed: u64,
) -> PyResult<PyNonParamDml> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let wh = match w {
        Some(w_obj) => Some(extract_design_2d(w_obj)?),
        None => None,
    };
    let y_reg = parse_regressor_opt(ml_y, "ridge")?;
    let t_reg = parse_treatment_model(ml_t, discrete_treatment, "ridge", "logit")?;
    let final_reg = parse_regressor_opt(ml_final, "ridge")?;
    let cfg = NonParamDmlConfig {
        n_folds,
        min_t_tilde_tol,
        seed,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let wr = match &wh {
        Some(m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let inner = py
        .detach(|| {
            NonParamDml::fit(
                ys,
                ds,
                xr,
                wr,
                y_reg.as_ref(),
                t_reg.as_ref(),
                final_reg.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyNonParamDml { inner })
}

/// Fitted Causal Forest DML model (`so_causal::CausalForestDml`).
#[pyclass(frozen, name = "CausalForestDml", module = "statoxide.causal")]
struct PyCausalForestDml {
    inner: CausalForestDml,
}

#[pymethods]
impl PyCausalForestDml {
    /// Predict heterogeneous CATE for every row of `x_new`.
    fn effect<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let eff = py.detach(|| self.inner.effect(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, eff))
    }

    /// Predict heterogeneous CATE with honest BLB standard errors and `(1 - alpha)` CIs.
    #[pyo3(signature = (x_new, alpha = 0.05))]
    fn effect_inference<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let pred = py
            .detach(|| self.inner.effect_interval(xr, alpha))
            .map_err(so_err_to_py)?;
        grf_prediction_to_dict(py, pred)
    }

    /// Average Treatment Effect (ATE) over the training sample.
    #[getter]
    fn ate(&self) -> f64 {
        self.inner.ate()
    }

    /// Depth-weighted GRF split variable importances for each heterogeneity feature.
    #[getter]
    fn variable_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.variable_importances())
    }

    /// Cross-fitted outcome residuals `Y - E[Y | X, W]`.
    #[getter]
    fn y_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.y_tilde())
    }

    /// Cross-fitted treatment residuals `T - E[T | X, W]`.
    #[getter]
    fn t_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.t_tilde())
    }

    /// Return fitted `CausalForestDml` summary metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("ate", self.inner.ate())?;
        out.set_item(
            "variable_importances",
            PyArray1::from_slice(py, self.inner.variable_importances()),
        )?;
        out.set_item("y_tilde", PyArray1::from_slice(py, self.inner.y_tilde()))?;
        out.set_item("t_tilde", PyArray1::from_slice(py, self.inner.t_tilde()))?;
        Ok(out)
    }
}

/// Fit a Causal Forest DML model (`CausalForestDml`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    w = None,
    ml_y = None,
    ml_t = None,
    n_trees = 100,
    n_folds = 5,
    discrete_treatment = false,
    seed = 42,
    sample_fraction = 0.5,
    honesty = true,
    honesty_fraction = 0.5,
    min_node_size = 5,
    max_depth = 12,
    mtry = None,
    alpha_imbalance = 0.05,
    num_groups = 50,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches CausalForestDmlConfig and GrfConfig hyperparameter surface"
)]
fn fit_causal_forest_dml(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    w: Option<&Bound<'_, PyAny>>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    n_trees: usize,
    n_folds: usize,
    discrete_treatment: bool,
    seed: u64,
    sample_fraction: f64,
    honesty: bool,
    honesty_fraction: f64,
    min_node_size: usize,
    max_depth: usize,
    mtry: Option<usize>,
    alpha_imbalance: f64,
    num_groups: usize,
) -> PyResult<PyCausalForestDml> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let wh = match w {
        Some(w_obj) => Some(extract_design_2d(w_obj)?),
        None => None,
    };
    let y_reg = parse_regressor_opt(ml_y, "gbdt")?;
    let t_reg = parse_treatment_model(ml_t, discrete_treatment, "gbdt", "gbdt_clf")?;
    let cfg = CausalForestDmlConfig {
        n_folds,
        grf_config: GrfConfig {
            n_trees,
            sample_fraction,
            honesty,
            honesty_fraction,
            min_node_size,
            max_depth,
            mtry,
            alpha_imbalance,
            num_groups,
            seed,
        },
        seed,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let wr = match &wh {
        Some(m) => Some(m.as_mat_ref()?),
        None => None,
    };
    let inner = py
        .detach(|| CausalForestDml::fit(ys, ds, xr, wr, y_reg.as_ref(), t_reg.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyCausalForestDml { inner })
}

/// Fitted Doubly Robust CATE Learner (`so_causal::DrLearner`).
#[pyclass(frozen, name = "DrLearner", module = "statoxide.causal")]
struct PyDrLearner {
    inner: DrLearner,
}

#[pymethods]
impl PyDrLearner {
    /// Predict heterogeneous CATE for every row of `x_new`.
    fn effect<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let eff = py.detach(|| self.inner.effect(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, eff))
    }

    /// Predict pointwise CATE with SEs and `(1 - alpha)` CIs (for `final_model="linear"` or `"forest"`).
    #[pyo3(signature = (x_new, alpha = 0.05))]
    fn effect_inference<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let pred = py
            .detach(|| self.inner.effect_interval(xr, alpha))
            .map_err(so_err_to_py)?;
        cate_prediction_to_dict(py, pred)
    }

    /// Doubly-robust Average Treatment Effect (ATE) estimate.
    #[getter]
    fn ate(&self) -> f64 {
        self.inner.ate()
    }

    /// Influence-function standard error of `ate`.
    #[getter]
    fn ate_se(&self) -> f64 {
        self.inner.ate_se()
    }

    /// Per-observation doubly-robust (AIPW) pseudo-outcomes.
    #[getter]
    fn dr_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.dr_scores())
    }

    /// Cross-fitted propensity scores `P(T = 1 | X, W)`.
    #[getter]
    fn propensity_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.propensity_scores())
    }

    /// Return fitted `DrLearner` summary metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("ate", self.inner.ate())?;
        out.set_item("ate_se", self.inner.ate_se())?;
        out.set_item(
            "dr_scores",
            PyArray1::from_slice(py, self.inner.dr_scores()),
        )?;
        out.set_item(
            "propensity_scores",
            PyArray1::from_slice(py, self.inner.propensity_scores()),
        )?;
        Ok(out)
    }
}

/// Fit a Kennedy (2023) Doubly Robust CATE Learner (`DrLearner`).
///
/// `final_model` accepts `"linear"` (enables analytical `effect_inference`), `"forest"` / `"grf"`
/// (enables BLB `effect_inference`), or any regressor spec / dict / Python estimator (default `"ridge"`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    w = None,
    ml_y = None,
    ml_m = None,
    final_model = None,
    n_folds = 5,
    seed = 42,
    trim = 0.01,
    alpha = 0.05,
    fit_intercept = true,
    vcov = "hc3",
    n_trees = 100,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DrLearnerConfig and DrFinalKind specification surface"
)]
fn fit_dr_learner(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    w: Option<&Bound<'_, PyAny>>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    final_model: Option<&Bound<'_, PyAny>>,
    n_folds: usize,
    seed: u64,
    trim: f64,
    alpha: f64,
    fit_intercept: bool,
    vcov: &str,
    n_trees: usize,
) -> PyResult<PyDrLearner> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let wh = match w {
        Some(w_obj) => Some(extract_design_2d(w_obj)?),
        None => None,
    };
    let y_reg = parse_regressor_opt(ml_y, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let cfg = DrLearnerConfig {
        n_folds,
        propensity_clip: trim,
        alpha,
        seed,
    };
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let wr = match &wh {
        Some(m) => Some(m.as_mat_ref()?),
        None => None,
    };

    enum ResolvedDrFinal {
        Linear {
            fit_intercept: bool,
            vcov_kind: VcovKind,
        },
        Forest(GrfConfig),
        NonParam(Box<dyn RegressorFactory>),
    }

    let resolved = match final_model {
        Some(obj) => {
            if let Ok(s) = obj.extract::<String>() {
                match s.to_ascii_lowercase().as_str() {
                    "linear" | "ols" => ResolvedDrFinal::Linear {
                        fit_intercept,
                        vcov_kind: parse_linear_vcov(vcov, None)?,
                    },
                    "forest" | "grf" | "grf_forest" => ResolvedDrFinal::Forest(GrfConfig {
                        n_trees,
                        seed,
                        ..GrfConfig::default()
                    }),
                    _ => ResolvedDrFinal::NonParam(parse_regressor_str(&s)?),
                }
            } else {
                ResolvedDrFinal::NonParam(parse_regressor_spec(obj)?)
            }
        }
        None => ResolvedDrFinal::NonParam(parse_regressor_str("ridge")?),
    };

    let inner = py
        .detach(|| {
            let final_kind = match &resolved {
                ResolvedDrFinal::Linear {
                    fit_intercept: fi,
                    vcov_kind: vk,
                } => DrFinalKind::Linear {
                    fit_intercept: *fi,
                    vcov_kind: *vk,
                },
                ResolvedDrFinal::Forest(grf_cfg) => DrFinalKind::Forest(grf_cfg.clone()),
                ResolvedDrFinal::NonParam(reg) => DrFinalKind::NonParam(reg.as_ref()),
            };
            DrLearner::fit(
                ys,
                ds,
                xr,
                wr,
                y_reg.as_ref(),
                m_clf.as_ref(),
                final_kind,
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDrLearner { inner })
}

enum CateModelInner {
    S(SLearner),
    T(TLearner),
    X(XLearner),
    R(RLearner),
}

/// Fitted meta-learner CATE model (`SLearner`, `TLearner`, `XLearner`, or `RLearner`).
#[pyclass(frozen, name = "CateModel", module = "statoxide.causal")]
struct PyCateModel {
    inner: CateModelInner,
}

#[pymethods]
impl PyCateModel {
    /// Predict heterogeneous CATE for every row of `x_new`.
    fn effect<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let eff = py
            .detach(|| match &self.inner {
                CateModelInner::S(m) => m.effect(xr),
                CateModelInner::T(m) => m.effect(xr),
                CateModelInner::X(m) => m.effect(xr),
                CateModelInner::R(m) => m.effect(xr),
            })
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, eff))
    }

    /// Average Treatment Effect (ATE) over the training sample.
    #[getter]
    fn ate(&self) -> f64 {
        match &self.inner {
            CateModelInner::S(m) => m.ate(),
            CateModelInner::T(m) => m.ate(),
            CateModelInner::X(m) => m.ate(),
            CateModelInner::R(m) => m.ate(),
        }
    }

    /// Meta-learner family identifier (`"s_learner"`, `"t_learner"`, `"x_learner"`, or `"r_learner"`).
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.inner {
            CateModelInner::S(_) => "s_learner",
            CateModelInner::T(_) => "t_learner",
            CateModelInner::X(_) => "x_learner",
            CateModelInner::R(_) => "r_learner",
        }
    }

    /// Return fitted meta-learner summary metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("kind", self.kind())?;
        out.set_item("ate", self.ate())?;
        if let CateModelInner::R(m) = &self.inner {
            out.set_item("y_tilde", PyArray1::from_slice(py, m.y_tilde()))?;
            out.set_item("t_tilde", PyArray1::from_slice(py, m.t_tilde()))?;
        }
        Ok(out)
    }
}

/// Fit an S-Learner meta-estimator (`SLearner`).
#[pyfunction]
#[pyo3(signature = (y, d, x, ml_overall = None, seed = 42))]
fn fit_s_learner(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ml_overall: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyCateModel> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let model = parse_regressor_opt(ml_overall, "gbdt")?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let fitted = py
        .detach(|| SLearner::fit(ys, ds, xr, model.as_ref(), seed))
        .map_err(so_err_to_py)?;
    Ok(PyCateModel {
        inner: CateModelInner::S(fitted),
    })
}

/// Fit a T-Learner meta-estimator (`TLearner`).
#[pyfunction]
#[pyo3(signature = (y, d, x, ml_0 = None, ml_1 = None, seed = 42))]
fn fit_t_learner(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ml_0: Option<&Bound<'_, PyAny>>,
    ml_1: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyCateModel> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let m0 = parse_regressor_opt(ml_0, "ridge")?;
    let m1 = parse_regressor_opt(ml_1.or(ml_0), "ridge")?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let fitted = py
        .detach(|| TLearner::fit(ys, ds, xr, m0.as_ref(), m1.as_ref(), seed))
        .map_err(so_err_to_py)?;
    Ok(PyCateModel {
        inner: CateModelInner::T(fitted),
    })
}

/// Fit a Künzel et al. (2019) X-Learner meta-estimator (`XLearner`).
#[pyfunction]
#[pyo3(signature = (y, d, x, ml_0 = None, ml_1 = None, cate_0 = None, cate_1 = None, ml_m = None, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches XLearner 5-model signature"
)]
fn fit_x_learner(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ml_0: Option<&Bound<'_, PyAny>>,
    ml_1: Option<&Bound<'_, PyAny>>,
    cate_0: Option<&Bound<'_, PyAny>>,
    cate_1: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyCateModel> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let m0 = parse_regressor_opt(ml_0, "ridge")?;
    let m1 = parse_regressor_opt(ml_1.or(ml_0), "ridge")?;
    let c0 = parse_regressor_opt(cate_0, "ridge")?;
    let c1 = parse_regressor_opt(cate_1.or(cate_0), "ridge")?;
    let prop = parse_classifier_opt(ml_m, "logit")?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let fitted = py
        .detach(|| {
            XLearner::fit(
                ys,
                ds,
                xr,
                m0.as_ref(),
                m1.as_ref(),
                c0.as_ref(),
                c1.as_ref(),
                prop.as_ref(),
                seed,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyCateModel {
        inner: CateModelInner::X(fitted),
    })
}

/// Fit a Nie & Wager (2021) R-Learner meta-estimator (`RLearner`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    ml_y = None,
    ml_t = None,
    ml_tau = None,
    n_folds = 5,
    discrete_treatment = false,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RLearner 3-model cross-fitting signature"
)]
fn fit_r_learner(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    ml_tau: Option<&Bound<'_, PyAny>>,
    n_folds: usize,
    discrete_treatment: bool,
    seed: u64,
) -> PyResult<PyCateModel> {
    let yh = Array1F64::extract(y)?;
    let dh = Array1F64::extract(d)?;
    let xh = extract_design_2d(x)?;
    let y_reg = parse_regressor_opt(ml_y, "ridge")?;
    let t_reg = parse_treatment_model(ml_t, discrete_treatment, "ridge", "logit")?;
    let tau_reg = parse_regressor_opt(ml_tau, "ridge")?;
    let ys = yh.as_slice()?;
    let ds = dh.as_slice()?;
    let xr = xh.as_mat_ref()?;
    let fitted = py
        .detach(|| {
            RLearner::fit(
                ys,
                ds,
                xr,
                y_reg.as_ref(),
                t_reg.as_ref(),
                tau_reg.as_ref(),
                n_folds,
                seed,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyCateModel {
        inner: CateModelInner::R(fitted),
    })
}

/// Best Linear Projection (BLP) calibration and omnibus CATE heterogeneity test.
///
/// Accepts either:
/// - 2 arrays: `blp_test(dr_scores, cate_hat, alpha=0.05)` (Chernozhukov et al. 2018 DR-score BLP), or
/// - 3 arrays: `blp_test(y_tilde, t_tilde, cate_hat, alpha=0.05)` (Robinson / GRF `test_calibration` BLP).
#[pyfunction]
#[pyo3(signature = (y_tilde, t_tilde, cate_hat = None, alpha = 0.05))]
fn blp_test<'py>(
    py: Python<'py>,
    y_tilde: &Bound<'py, PyAny>,
    t_tilde: &Bound<'py, PyAny>,
    cate_hat: Option<&Bound<'py, PyAny>>,
    alpha: f64,
) -> PyResult<PyBlpTestResult> {
    let a0 = Array1F64::extract(y_tilde)?;
    let a1 = Array1F64::extract(t_tilde)?;
    let res: BlpTestResult = match cate_hat {
        Some(c_obj) => {
            let a2 = Array1F64::extract(c_obj)?;
            let s0 = a0.as_slice()?;
            let s1 = a1.as_slice()?;
            let s2 = a2.as_slice()?;
            py.detach(|| so_causal::blp_test(s0, s1, s2, alpha))
                .map_err(so_err_to_py)?
        }
        None => {
            let dr_scores = a0.as_slice()?;
            let cate = a1.as_slice()?;
            let ones = vec![1.0_f64; dr_scores.len()];
            py.detach(|| so_causal::blp_test(dr_scores, &ones, cate, alpha))
                .map_err(so_err_to_py)?
        }
    };
    let out = PyDict::new(py);
    out.set_item("ate_coef", res.ate_coef)?;
    out.set_item("ate_se", res.ate_se)?;
    out.set_item("ate_t_stat", res.ate_t_stat)?;
    out.set_item("ate_p_value", res.ate_p_value)?;
    out.set_item("ate_conf_int", conf_int_to_dict(py, res.ate_conf_int)?)?;
    out.set_item("het_coef", res.het_coef)?;
    out.set_item("het_se", res.het_se)?;
    out.set_item("het_t_stat", res.het_t_stat)?;
    out.set_item("het_p_value", res.het_p_value)?;
    out.set_item("het_conf_int", conf_int_to_dict(py, res.het_conf_int)?)?;
    out.set_item("n_obs", res.n_obs)?;
    Ok(PyBlpTestResult::from_dict(out))
}

/// Sorted Group Average Treatment Effects (GATES) test across `n_groups` CATE quantiles.
#[pyfunction]
#[pyo3(signature = (dr_scores, cate_hat, n_groups = 5, alpha = 0.05))]
fn gates_test<'py>(
    py: Python<'py>,
    dr_scores: &Bound<'py, PyAny>,
    cate_hat: &Bound<'py, PyAny>,
    n_groups: usize,
    alpha: f64,
) -> PyResult<PyGatesTestResult> {
    let dh = Array1F64::extract(dr_scores)?;
    let ch = Array1F64::extract(cate_hat)?;
    let ds = dh.as_slice()?;
    let cs = ch.as_slice()?;
    let res: GatesTestResult = py
        .detach(|| so_causal::gates_test(ds, cs, n_groups, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("group_ates", vec_f64_to_pyarray1(py, res.group_ates))?;
    out.set_item("group_ses", vec_f64_to_pyarray1(py, res.group_ses))?;
    out.set_item(
        "group_conf_ints",
        conf_ints_to_pylist(py, &res.group_conf_ints)?,
    )?;
    out.set_item("group_sizes", vec_usize_to_pyarray1(py, res.group_sizes)?)?;
    out.set_item("top_minus_bottom", res.top_minus_bottom)?;
    out.set_item("top_minus_bottom_se", res.top_minus_bottom_se)?;
    out.set_item("top_minus_bottom_p_value", res.top_minus_bottom_p_value)?;
    out.set_item(
        "top_minus_bottom_conf_int",
        conf_int_to_dict(py, res.top_minus_bottom_conf_int)?,
    )?;
    out.set_item("omnibus_wald_stat", res.omnibus_wald_stat)?;
    out.set_item("omnibus_p_value", res.omnibus_p_value)?;
    Ok(PyGatesTestResult::from_dict(out))
}

/// Uplift curve, Qini AUC, and Yadlowsky et al. (2024) RATE / AUTOC evaluation.
#[pyfunction]
#[pyo3(signature = (dr_scores, cate_hat, alpha = 0.05))]
fn uplift_qini_autoc<'py>(
    py: Python<'py>,
    dr_scores: &Bound<'py, PyAny>,
    cate_hat: &Bound<'py, PyAny>,
    alpha: f64,
) -> PyResult<PyUpliftRateResult> {
    let dh = Array1F64::extract(dr_scores)?;
    let ch = Array1F64::extract(cate_hat)?;
    let ds = dh.as_slice()?;
    let cs = ch.as_slice()?;
    let res: UpliftRateResult = py
        .detach(|| so_causal::uplift_qini_autoc(ds, cs, alpha))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("autoc", res.autoc)?;
    out.set_item("autoc_se", res.autoc_se)?;
    out.set_item("autoc_z_stat", res.autoc_z_stat)?;
    out.set_item("autoc_p_value", res.autoc_p_value)?;
    out.set_item("autoc_conf_int", conf_int_to_dict(py, res.autoc_conf_int)?)?;
    out.set_item("qini_auc", res.qini_auc)?;
    out.set_item("uplift_auc", res.uplift_auc)?;
    out.set_item("fractions", vec_f64_to_pyarray1(py, res.fractions))?;
    out.set_item("uplift_curve", vec_f64_to_pyarray1(py, res.uplift_curve))?;
    out.set_item("qini_curve", vec_f64_to_pyarray1(py, res.qini_curve))?;
    out.set_item("toc_curve", vec_f64_to_pyarray1(py, res.toc_curve))?;
    Ok(PyUpliftRateResult::from_dict(out))
}

/// Fitted globally optimal Doubly-Robust Policy Tree (`so_causal::PolicyTree`).
#[pyclass(frozen, name = "PolicyTree", module = "statoxide.causal")]
struct PyPolicyTree {
    inner: PolicyTree,
}

#[pymethods]
impl PyPolicyTree {
    /// Predict optimal binary treatment actions (`0` or `1`) for every row of `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let actions = py
            .detach(|| self.inner.predict_action(xr))
            .map_err(so_err_to_py)?;
        let as_i64: Vec<i64> = actions.into_iter().map(i64::from).collect();
        Ok(vec_i64_to_pyarray1(py, as_i64))
    }

    /// Evaluate the learned policy on `(x, rewards)` returning DR policy value, SE, CI, and baseline gains.
    #[pyo3(signature = (x, rewards, alpha = 0.05))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        rewards: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x)?;
        let dr_scores = extract_policy_rewards(rewards)?;
        let xr = xh.as_mat_ref()?;
        let eval = py
            .detach(|| self.inner.evaluate_policy(xr, &dr_scores, alpha))
            .map_err(so_err_to_py)?;
        policy_eval_to_dict(py, eval)
    }

    /// Mean in-sample policy welfare achieved by the learned tree.
    #[getter]
    fn in_sample_value(&self) -> f64 {
        self.inner.in_sample_value()
    }

    /// Baseline mean welfare under an always-treat policy.
    #[getter]
    fn always_treat_value(&self) -> f64 {
        self.inner.always_treat_value()
    }

    /// Realized depth of the fitted policy tree.
    #[getter]
    fn depth(&self) -> usize {
        self.inner.depth()
    }

    /// Configured maximum tree depth.
    #[getter]
    fn max_depth(&self) -> usize {
        self.inner.max_depth()
    }

    /// Configured minimum observations per leaf.
    #[getter]
    fn min_leaf_size(&self) -> usize {
        self.inner.min_leaf_size()
    }

    /// Serialize fitted policy tree rules and summary values into a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("depth", self.inner.depth())?;
        out.set_item("max_depth", self.inner.max_depth())?;
        out.set_item("min_leaf_size", self.inner.min_leaf_size())?;
        out.set_item("in_sample_value", self.inner.in_sample_value())?;
        out.set_item("always_treat_value", self.inner.always_treat_value())?;
        out.set_item("tree", policy_node_to_dict(py, self.inner.root())?)?;
        Ok(out)
    }
}

/// Fit a globally optimal shallow Doubly-Robust Policy Tree (Athey & Wager 2021).
///
/// `rewards` may be a 1D DR-score vector `(n,)` (`Gamma_i = reward(1) - reward(0)`) or
/// a 2D binary reward matrix `(n, 2)` (`[reward_0, reward_1]`).
#[pyfunction]
#[pyo3(signature = (x, rewards, depth = 2, min_leaf_size = 5, max_thresholds = None))]
fn fit_policy_tree(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    rewards: &Bound<'_, PyAny>,
    depth: usize,
    min_leaf_size: usize,
    max_thresholds: Option<usize>,
) -> PyResult<PyPolicyTree> {
    let xh = extract_design_2d(x)?;
    let dr_scores = extract_policy_rewards(rewards)?;
    let xr = xh.as_mat_ref()?;
    let inner = py
        .detach(|| match max_thresholds {
            Some(mt) => {
                PolicyTree::fit_with_max_thresholds(xr, &dr_scores, depth, min_leaf_size, mt)
            }
            None => PolicyTree::fit(xr, &dr_scores, depth, min_leaf_size),
        })
        .map_err(so_err_to_py)?;
    Ok(PyPolicyTree { inner })
}

// ============================================================================
// 8. Wave B4: Propensity Processing, DoubleML+ & EconML+ (AutoInfer 2.0)
// ============================================================================

fn parse_propensity_calibration(name: &str, cv: bool) -> PyResult<PropensityCalibration> {
    match name.to_ascii_lowercase().as_str() {
        "none" => Ok(PropensityCalibration::None),
        "isotonic" => Ok(PropensityCalibration::Isotonic { cv }),
        "platt" | "sigmoid" => Ok(PropensityCalibration::Platt { cv }),
        other => Err(PyValueError::new_err(format!(
            "invalid propensity calibration `{other}` (expected 'none', 'isotonic', or 'platt')"
        ))),
    }
}

fn parse_propensity_trim(name: &str, threshold: Option<f64>) -> PyResult<PropensityTrim> {
    match name.to_ascii_lowercase().as_str() {
        "none" => Ok(PropensityTrim::None),
        "fixed" => Ok(PropensityTrim::Fixed(threshold.unwrap_or(0.05))),
        "quantile" => Ok(PropensityTrim::Quantile(threshold.unwrap_or(0.05))),
        "crump" => Ok(PropensityTrim::Crump),
        other => Err(PyValueError::new_err(format!(
            "invalid propensity trim `{other}` (expected 'none', 'fixed', 'quantile', or 'crump')"
        ))),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared PropensityConfig builder across Wave B4 causal entrypoints"
)]
fn build_propensity_config(
    calibration: &str,
    calibration_cv: bool,
    trim: &str,
    trim_threshold: Option<f64>,
    clip: f64,
    normalize_ipw: bool,
    seed: u64,
) -> PyResult<PropensityConfig> {
    let cfg = PropensityConfig {
        calibration: parse_propensity_calibration(calibration, calibration_cv)?,
        trim: parse_propensity_trim(trim, trim_threshold)?,
        clip,
        normalize_ipw,
        seed,
    };
    cfg.validate().map_err(so_err_to_py)?;
    Ok(cfg)
}

fn parse_lplr_score(name: &str) -> PyResult<LplrScore> {
    match name.to_ascii_lowercase().as_str() {
        "nuisance_space" | "nuisance-space" | "nuisance" => Ok(LplrScore::NuisanceSpace),
        "instrument" => Ok(LplrScore::Instrument),
        other => Err(PyValueError::new_err(format!(
            "invalid LPLR score `{other}` (expected 'nuisance_space' or 'instrument')"
        ))),
    }
}

fn parse_plpr_transform(name: &str) -> PyResult<PlprTransform> {
    match name.to_ascii_lowercase().as_str() {
        "within" | "wg" | "wg-approx" | "wg_approx" => Ok(PlprTransform::Within),
        "first_diff" | "first-diff" | "fd" | "fd-exact" | "fd_exact" => {
            Ok(PlprTransform::FirstDiff)
        }
        "cre_mundlak" | "cre-mundlak" | "cre_general" | "cre-general" | "mundlak" => {
            Ok(PlprTransform::CreMundlak)
        }
        "cre_normal" | "cre-normal" => Ok(PlprTransform::CreNormal),
        other => Err(PyValueError::new_err(format!(
            "invalid PLPR transform `{other}` (expected 'within', 'first_diff', 'cre_mundlak', or 'cre_normal')"
        ))),
    }
}

fn parse_qte_method(name: &str) -> PyResult<QteMethod> {
    match name.to_ascii_lowercase().as_str() {
        "pq" => Ok(QteMethod::Pq),
        "lpq" => Ok(QteMethod::Lpq),
        "cvar" => Ok(QteMethod::Cvar),
        other => Err(PyValueError::new_err(format!(
            "invalid QTE method `{other}` (expected 'pq', 'lpq', or 'cvar')"
        ))),
    }
}

fn parse_did_control_group(name: &str) -> PyResult<DidControlGroup> {
    match name.to_ascii_lowercase().as_str() {
        "never_treated" | "never-treated" | "nevertreated" => Ok(DidControlGroup::NeverTreated),
        "not_yet_treated" | "not-yet-treated" | "notyettreated" => {
            Ok(DidControlGroup::NotYetTreated)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid DiD control_group `{other}` (expected 'never_treated' or 'not_yet_treated')"
        ))),
    }
}

fn parse_did_pre_period_mode(name: &str) -> PyResult<DidPrePeriodMode> {
    match name.to_ascii_lowercase().as_str() {
        "standard" | "varying" => Ok(DidPrePeriodMode::Standard),
        "universal" => Ok(DidPrePeriodMode::Universal),
        "all" => Ok(DidPrePeriodMode::All),
        other => Err(PyValueError::new_err(format!(
            "invalid DiD pre_period_mode `{other}` (expected 'standard', 'universal', or 'all')"
        ))),
    }
}

fn parse_did_score_kind(name: &str) -> PyResult<DidScoreKind> {
    match name.to_ascii_lowercase().as_str() {
        "observational" => Ok(DidScoreKind::Observational),
        "experimental" => Ok(DidScoreKind::Experimental),
        other => Err(PyValueError::new_err(format!(
            "invalid DiD score `{other}` (expected 'observational' or 'experimental')"
        ))),
    }
}

fn extract_opt_clusters(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<usize>>> {
    match obj.filter(|o| !o.is_none()) {
        Some(o) => Ok(Some(extract_usize_vec_no_bool(o, "clusters")?)),
        None => Ok(None),
    }
}

fn extract_opt_folds(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<Vec<usize>>>> {
    let Some(o) = obj.filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let iter = o
        .try_iter()
        .map_err(|_| PyTypeError::new_err("`folds` must be a sequence of integer index arrays"))?;
    let mut folds = Vec::new();
    for item in iter {
        let elem = item?;
        folds.push(extract_usize_vec_no_bool(&elem, "folds[k]")?);
    }
    Ok(Some(folds))
}

fn extract_cohorts(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Option<i64>>> {
    let iter = obj
        .try_iter()
        .map_err(|_| PyTypeError::new_err("`cohorts` must be a 1D sequence of int | None | inf"))?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if elem.is_none() {
            out.push(None);
            continue;
        }
        if is_py_or_np_bool(&elem) {
            return Err(PyTypeError::new_err(
                "`cohorts` elements must be int, None, or inf, not bool",
            ));
        }
        if let Ok(iv) = elem.extract::<i64>() {
            out.push(Some(iv));
            continue;
        }
        if let Ok(fv) = elem.extract::<f64>() {
            if !fv.is_finite() {
                out.push(None);
            } else if fv.fract() == 0.0 {
                out.push(Some(fv as i64));
            } else {
                return Err(PyValueError::new_err(format!(
                    "`cohorts` float entry must be an integer or inf/nan, got {fv}"
                )));
            }
            continue;
        }
        return Err(PyTypeError::new_err(
            "`cohorts` elements must be integer period labels, None, or inf",
        ));
    }
    Ok(out)
}

fn extract_mat_seq(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Mat<f64>>> {
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("`{name}` must be a sequence of 1D/2D arrays"))
    })?;
    let mut mats = Vec::new();
    for item in iter {
        let elem = item?;
        let h = extract_design_2d_no_bool(&elem, name)?;
        let mr = h.as_mat_ref()?;
        mats.push(Mat::from_fn(mr.nrows(), mr.ncols(), |r, c| mr[(r, c)]));
    }
    Ok(mats)
}

const PROPENSITY_RESULT_KEYS: &[&str] = &[
    "raw",
    "calibrated",
    "processed",
    "keep_mask",
    "n_kept",
    "n_trimmed",
    "n_extreme",
    "trim_bounds",
    "ess_treated",
    "ess_control",
    "ess_ate",
    "ess_overlap",
    "platt_params",
];

/// Frozen propensity-score calibration, trimming, and Kish ESS diagnostics handle.
#[pyclass(
    frozen,
    mapping,
    name = "PropensityResult",
    module = "statoxide.causal"
)]
struct PyPropensityResult {
    inner: PropensityResult,
}

#[pymethods]
impl PyPropensityResult {
    #[getter]
    fn raw<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.raw)
    }

    #[getter]
    fn calibrated<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.calibrated)
    }

    #[getter]
    fn processed<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.processed)
    }

    #[getter]
    fn keep_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        vec_bool_to_pyarray1(py, self.inner.keep_mask.clone())
    }

    #[getter]
    fn n_kept(&self) -> usize {
        self.inner.n_kept
    }

    #[getter]
    fn n_trimmed(&self) -> usize {
        self.inner.n_trimmed
    }

    #[getter]
    fn n_extreme(&self) -> usize {
        self.inner.n_extreme
    }

    #[getter]
    fn trim_bounds(&self) -> (f64, f64) {
        self.inner.trim_bounds
    }

    #[getter]
    fn ess_treated(&self) -> f64 {
        self.inner.ess_treated
    }

    #[getter]
    fn ess_control(&self) -> f64 {
        self.inner.ess_control
    }

    #[getter]
    fn ess_ate(&self) -> f64 {
        self.inner.ess_ate
    }

    #[getter]
    fn ess_overlap(&self) -> f64 {
        self.inner.ess_overlap
    }

    #[getter]
    fn platt_params(&self) -> Option<(f64, f64)> {
        self.inner.platt_params
    }

    fn summary(&self) -> String {
        self.inner.summary()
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        self.inner.summary()
    }
}

impl PyReadonlyMapping for PyPropensityResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(PROPENSITY_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("raw", PyArray1::from_slice(py, &self.inner.raw))?;
        out.set_item(
            "calibrated",
            PyArray1::from_slice(py, &self.inner.calibrated),
        )?;
        out.set_item("processed", PyArray1::from_slice(py, &self.inner.processed))?;
        out.set_item(
            "keep_mask",
            vec_bool_to_pyarray1(py, self.inner.keep_mask.clone()),
        )?;
        out.set_item("n_kept", self.inner.n_kept)?;
        out.set_item("n_trimmed", self.inner.n_trimmed)?;
        out.set_item("n_extreme", self.inner.n_extreme)?;
        out.set_item("trim_bounds", self.inner.trim_bounds)?;
        out.set_item("ess_treated", self.inner.ess_treated)?;
        out.set_item("ess_control", self.inner.ess_control)?;
        out.set_item("ess_ate", self.inner.ess_ate)?;
        out.set_item("ess_overlap", self.inner.ess_overlap)?;
        out.set_item("platt_params", self.inner.platt_params)?;
        Ok(out)
    }
}

/// Calibrate, trim, clip, and optionally Hájek-normalize propensity scores with Kish ESS diagnostics.
#[pyfunction]
#[pyo3(signature = (
    e_raw,
    d,
    calibration = "none",
    calibration_cv = false,
    trim = "none",
    trim_threshold = None,
    clip = 0.01,
    normalize_ipw = false,
    folds = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full PropensityConfig surface"
)]
fn process_propensity(
    py: Python<'_>,
    e_raw: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    calibration: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] calibration_cv: bool,
    trim: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] trim_threshold: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] clip: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] normalize_ipw: bool,
    folds: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyPropensityResult> {
    let ev = extract_f64_vec_no_bool(e_raw, "e_raw")?;
    let dv = extract_f64_vec_no_bool(d, "d")?;
    let fv = extract_opt_folds(folds)?;
    let cfg = build_propensity_config(
        calibration,
        calibration_cv,
        trim,
        trim_threshold,
        clip,
        normalize_ipw,
        seed,
    )?;
    let inner = py
        .detach(|| PropensityProcessor::process(&ev, &dv, fv.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyPropensityResult { inner })
}

const DML_EXT_RESULT_KEYS: &[&str] = &[
    "estimator_name",
    "labels",
    "coef",
    "estimate",
    "se",
    "std_error",
    "t_stat",
    "p_value",
    "conf_int",
    "vcov",
    "psi",
    "jacobian",
    "unit_contributions",
    "n_obs",
    "n_units",
    "alpha",
];

/// Frozen Wave B4 DoubleML+ / EconML+ inference result handle with AutoInfer 2.0 emission.
#[pyclass(
    frozen,
    mapping,
    skip_from_py_object,
    name = "DmlExtResult",
    module = "statoxide.causal"
)]
#[derive(Clone)]
struct PyDmlExtResult {
    inner: DmlExtResult,
}

#[pymethods]
impl PyDmlExtResult {
    #[getter]
    fn estimator_name(&self) -> &str {
        &self.inner.estimator_name
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.labels.clone()
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.coef)
    }

    #[getter]
    fn estimate(&self) -> f64 {
        self.inner.estimate()
    }

    #[getter]
    fn se(&self) -> f64 {
        self.inner.se()
    }

    #[getter]
    fn std_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_error)
    }

    #[getter]
    fn t_stat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.t_stat)
    }

    #[getter]
    fn p_value<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.p_value)
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.vcov.as_ref())
    }

    #[getter]
    fn psi<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.psi)
    }

    #[getter]
    fn jacobian<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.jacobian.as_ref())
    }

    #[getter]
    fn unit_contributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.unit_contributions)
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_units(&self) -> usize {
        self.inner.n_units
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    /// Emit coordinate `index` (default 0) as a composable AutoInfer 2.0 `Estimate`.
    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self
            .inner
            .to_estimate_at(root, index)
            .map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    /// Emit all coordinates jointly as an AutoInfer 2.0 `EstimateVec`.
    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> String {
        self.inner.summary()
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        format!(
            "DmlExtResult(estimator={:?}, n_params={}, n_obs={}, estimate={:.6})",
            self.inner.estimator_name,
            self.inner.coef.len(),
            self.inner.n_obs,
            self.inner.estimate()
        )
    }
}

impl PyReadonlyMapping for PyDmlExtResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DML_EXT_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("estimator_name", &self.inner.estimator_name)?;
        out.set_item("labels", self.inner.labels.clone())?;
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.coef))?;
        out.set_item("estimate", self.inner.estimate())?;
        out.set_item("se", self.inner.se())?;
        out.set_item("std_error", PyArray1::from_slice(py, &self.inner.std_error))?;
        out.set_item("t_stat", PyArray1::from_slice(py, &self.inner.t_stat))?;
        out.set_item("p_value", PyArray1::from_slice(py, &self.inner.p_value))?;
        out.set_item("conf_int", conf_ints_to_pylist(py, &self.inner.conf_int)?)?;
        out.set_item("vcov", mat_to_pyarray2(py, self.inner.vcov.as_ref())?)?;
        out.set_item("psi", vec_vec_f64_to_pyarray2(py, &self.inner.psi)?)?;
        out.set_item(
            "jacobian",
            mat_to_pyarray2(py, self.inner.jacobian.as_ref())?,
        )?;
        out.set_item(
            "unit_contributions",
            vec_vec_f64_to_pyarray2(py, &self.inner.unit_contributions)?,
        )?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_units", self.inner.n_units)?;
        out.set_item("alpha", self.inner.alpha)?;
        Ok(out)
    }
}

const DML_APOS_RESULT_KEYS: &[&str] = &[
    "levels",
    "result",
    "labels",
    "coef",
    "std_error",
    "t_stat",
    "p_value",
    "conf_int",
    "vcov",
    "n_obs",
    "n_units",
    "alpha",
];

/// Frozen multi-valued discrete APO vector result handle (`so_causal::DmlAposResult`).
#[pyclass(frozen, mapping, name = "DmlAposResult", module = "statoxide.causal")]
struct PyDmlAposResult {
    inner: DmlAposResult,
}

#[pymethods]
impl PyDmlAposResult {
    /// Compute sharp causal contrasts `theta(d_k) - theta(ref_level)` for all `d_k != ref_level`.
    fn causal_contrast(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] ref_level: usize,
    ) -> PyResult<PyDmlExtResult> {
        let res = py
            .detach(|| self.inner.causal_contrast(ref_level))
            .map_err(so_err_to_py)?;
        Ok(PyDmlExtResult { inner: res })
    }

    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self
            .inner
            .to_estimate_at(root, index)
            .map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn levels(&self) -> Vec<usize> {
        self.inner.levels.clone()
    }

    #[getter]
    fn result(&self) -> PyDmlExtResult {
        PyDmlExtResult {
            inner: self.inner.result.clone(),
        }
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.result.labels.clone()
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.coef)
    }

    #[getter]
    fn std_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.std_error)
    }

    #[getter]
    fn t_stat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.t_stat)
    }

    #[getter]
    fn p_value<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.p_value)
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.result.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.result.vcov.as_ref())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.result.n_obs
    }

    #[getter]
    fn n_units(&self) -> usize {
        self.inner.result.n_units
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.result.alpha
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        format!(
            "DmlAposResult(levels={:?}, n_obs={})",
            self.inner.levels, self.inner.result.n_obs
        )
    }
}

impl PyReadonlyMapping for PyDmlAposResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DML_APOS_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("levels", self.inner.levels.clone())?;
        out.set_item("result", self.result().into_pyobject(py)?)?;
        out.set_item("labels", self.inner.result.labels.clone())?;
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.result.coef))?;
        out.set_item(
            "std_error",
            PyArray1::from_slice(py, &self.inner.result.std_error),
        )?;
        out.set_item(
            "t_stat",
            PyArray1::from_slice(py, &self.inner.result.t_stat),
        )?;
        out.set_item(
            "p_value",
            PyArray1::from_slice(py, &self.inner.result.p_value),
        )?;
        out.set_item(
            "conf_int",
            conf_ints_to_pylist(py, &self.inner.result.conf_int)?,
        )?;
        out.set_item(
            "vcov",
            mat_to_pyarray2(py, self.inner.result.vcov.as_ref())?,
        )?;
        out.set_item("n_obs", self.inner.result.n_obs)?;
        out.set_item("n_units", self.inner.result.n_units)?;
        out.set_item("alpha", self.inner.result.alpha)?;
        Ok(out)
    }
}

const DML_DID_MULTI_RESULT_KEYS: &[&str] = &[
    "cells",
    "result",
    "labels",
    "coef",
    "std_error",
    "t_stat",
    "p_value",
    "conf_int",
    "vcov",
    "n_obs",
    "n_units",
    "alpha",
];

/// Frozen staggered multi-period DiD ATT(g, t) result handle (`so_causal::DmlDidMultiResult`).
#[pyclass(
    frozen,
    mapping,
    name = "DmlDidMultiResult",
    module = "statoxide.causal"
)]
struct PyDmlDidMultiResult {
    inner: DmlDidMultiResult,
}

impl PyDmlDidMultiResult {
    fn cells_pylist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for c in &self.inner.cells {
            let d = PyDict::new(py);
            d.set_item("cohort", c.cohort)?;
            d.set_item("t_pre", c.t_pre)?;
            d.set_item("t_eval", c.t_eval)?;
            d.set_item("event_time", c.event_time)?;
            d.set_item("cohort_size", c.cohort_size)?;
            list.append(d)?;
        }
        Ok(list)
    }
}

#[pymethods]
impl PyDmlDidMultiResult {
    /// Aggregate ATT(g, t) cells by relative event time `e` weighted by cohort sizes.
    fn aggregate_event_study(&self, py: Python<'_>) -> PyResult<PyDmlExtResult> {
        let res = py
            .detach(|| self.inner.aggregate_event_study())
            .map_err(so_err_to_py)?;
        Ok(PyDmlExtResult { inner: res })
    }

    /// Aggregate post-treatment ATT(g, t) cells by treated cohort `g`.
    fn aggregate_group(&self, py: Python<'_>) -> PyResult<PyDmlExtResult> {
        let res = py
            .detach(|| self.inner.aggregate_group())
            .map_err(so_err_to_py)?;
        Ok(PyDmlExtResult { inner: res })
    }

    /// Aggregate post-treatment ATT(g, t) cells by calendar period `t` weighted by cohort sizes.
    fn aggregate_calendar(&self, py: Python<'_>) -> PyResult<PyDmlExtResult> {
        let res = py
            .detach(|| self.inner.aggregate_calendar())
            .map_err(so_err_to_py)?;
        Ok(PyDmlExtResult { inner: res })
    }

    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self
            .inner
            .to_estimate_at(root, index)
            .map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn cells<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        self.cells_pylist(py)
    }

    #[getter]
    fn result(&self) -> PyDmlExtResult {
        PyDmlExtResult {
            inner: self.inner.result.clone(),
        }
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.result.labels.clone()
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.coef)
    }

    #[getter]
    fn std_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.std_error)
    }

    #[getter]
    fn t_stat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.t_stat)
    }

    #[getter]
    fn p_value<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.p_value)
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.result.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.result.vcov.as_ref())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.result.n_obs
    }

    #[getter]
    fn n_units(&self) -> usize {
        self.inner.result.n_units
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.result.alpha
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        format!(
            "DmlDidMultiResult(n_cells={}, n_units={})",
            self.inner.cells.len(),
            self.inner.result.n_units
        )
    }
}

impl PyReadonlyMapping for PyDmlDidMultiResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DML_DID_MULTI_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("cells", self.cells_pylist(py)?)?;
        out.set_item("result", self.result().into_pyobject(py)?)?;
        out.set_item("labels", self.inner.result.labels.clone())?;
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.result.coef))?;
        out.set_item(
            "std_error",
            PyArray1::from_slice(py, &self.inner.result.std_error),
        )?;
        out.set_item(
            "t_stat",
            PyArray1::from_slice(py, &self.inner.result.t_stat),
        )?;
        out.set_item(
            "p_value",
            PyArray1::from_slice(py, &self.inner.result.p_value),
        )?;
        out.set_item(
            "conf_int",
            conf_ints_to_pylist(py, &self.inner.result.conf_int)?,
        )?;
        out.set_item(
            "vcov",
            mat_to_pyarray2(py, self.inner.result.vcov.as_ref())?,
        )?;
        out.set_item("n_obs", self.inner.result.n_obs)?;
        out.set_item("n_units", self.inner.result.n_units)?;
        out.set_item("alpha", self.inner.result.alpha)?;
        Ok(out)
    }
}

const ORTHO_IV_RESULT_KEYS: &[&str] = &[
    "result",
    "n_het_features",
    "n_treatments",
    "fit_intercept",
    "labels",
    "coef",
    "std_error",
    "t_stat",
    "p_value",
    "conf_int",
    "vcov",
    "n_obs",
    "n_units",
    "alpha",
];

/// Frozen Orthogonal IV CATE result handle (`so_causal::OrthoIvResult`).
#[pyclass(frozen, mapping, name = "OrthoIvResult", module = "statoxide.causal")]
struct PyOrthoIvResult {
    inner: OrthoIvResult,
}

#[pymethods]
impl PyOrthoIvResult {
    /// Predict heterogeneous treatment effects of shape `(n_new, n_treatments)` at `x_het`.
    fn effect<'py>(
        &self,
        py: Python<'py>,
        x_het: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d_no_bool(x_het, "x_het")?;
        let xr = xh.as_mat_ref()?;
        let mat = py.detach(|| self.inner.effect(xr)).map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self
            .inner
            .to_estimate_at(root, index)
            .map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn result(&self) -> PyDmlExtResult {
        PyDmlExtResult {
            inner: self.inner.result.clone(),
        }
    }

    #[getter]
    fn n_het_features(&self) -> usize {
        self.inner.n_het_features
    }

    #[getter]
    fn n_treatments(&self) -> usize {
        self.inner.n_treatments
    }

    #[getter]
    fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.result.labels.clone()
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.coef)
    }

    #[getter]
    fn std_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.std_error)
    }

    #[getter]
    fn t_stat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.t_stat)
    }

    #[getter]
    fn p_value<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.p_value)
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.result.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.result.vcov.as_ref())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.result.n_obs
    }

    #[getter]
    fn n_units(&self) -> usize {
        self.inner.result.n_units
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.result.alpha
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        format!(
            "OrthoIvResult(n_het_features={}, n_treatments={}, n_obs={})",
            self.inner.n_het_features, self.inner.n_treatments, self.inner.result.n_obs
        )
    }
}

impl PyReadonlyMapping for PyOrthoIvResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ORTHO_IV_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("result", self.result().into_pyobject(py)?)?;
        out.set_item("n_het_features", self.inner.n_het_features)?;
        out.set_item("n_treatments", self.inner.n_treatments)?;
        out.set_item("fit_intercept", self.inner.fit_intercept)?;
        out.set_item("labels", self.inner.result.labels.clone())?;
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.result.coef))?;
        out.set_item(
            "std_error",
            PyArray1::from_slice(py, &self.inner.result.std_error),
        )?;
        out.set_item(
            "t_stat",
            PyArray1::from_slice(py, &self.inner.result.t_stat),
        )?;
        out.set_item(
            "p_value",
            PyArray1::from_slice(py, &self.inner.result.p_value),
        )?;
        out.set_item(
            "conf_int",
            conf_ints_to_pylist(py, &self.inner.result.conf_int)?,
        )?;
        out.set_item(
            "vcov",
            mat_to_pyarray2(py, self.inner.result.vcov.as_ref())?,
        )?;
        out.set_item("n_obs", self.inner.result.n_obs)?;
        out.set_item("n_units", self.inner.result.n_units)?;
        out.set_item("alpha", self.inner.result.alpha)?;
        Ok(out)
    }
}

const DYNAMIC_DML_RESULT_KEYS: &[&str] = &[
    "result",
    "n_periods",
    "n_treatments",
    "n_x0_features",
    "fit_intercept",
    "labels",
    "coef",
    "std_error",
    "t_stat",
    "p_value",
    "conf_int",
    "vcov",
    "n_obs",
    "n_units",
    "alpha",
];

/// Frozen multi-period sequential orthogonalization Dynamic DML result handle.
#[pyclass(
    frozen,
    mapping,
    name = "DynamicDmlResult",
    module = "statoxide.causal"
)]
struct PyDynamicDmlResult {
    inner: DynamicDmlResult,
}

#[pymethods]
impl PyDynamicDmlResult {
    /// Predict dynamic treatment effect at `period` (`0 <= period < n_periods`) given `x0`.
    fn period_effect<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] period: usize,
        x0: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d_no_bool(x0, "x0")?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.period_effect(period, xr))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self
            .inner
            .to_estimate_at(root, index)
            .map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn result(&self) -> PyDmlExtResult {
        PyDmlExtResult {
            inner: self.inner.result.clone(),
        }
    }

    #[getter]
    fn n_periods(&self) -> usize {
        self.inner.n_periods
    }

    #[getter]
    fn n_treatments(&self) -> usize {
        self.inner.n_treatments
    }

    #[getter]
    fn n_x0_features(&self) -> usize {
        self.inner.n_x0_features
    }

    #[getter]
    fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.result.labels.clone()
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.coef)
    }

    #[getter]
    fn std_error<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.std_error)
    }

    #[getter]
    fn t_stat<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.t_stat)
    }

    #[getter]
    fn p_value<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.p_value)
    }

    #[getter]
    fn conf_int<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        conf_ints_to_pylist(py, &self.inner.result.conf_int)
    }

    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        mat_to_pyarray2(py, self.inner.result.vcov.as_ref())
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.result.n_obs
    }

    #[getter]
    fn n_units(&self) -> usize {
        self.inner.result.n_units
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.result.alpha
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        format!(
            "DynamicDmlResult(n_periods={}, n_treatments={}, n_units={})",
            self.inner.n_periods, self.inner.n_treatments, self.inner.result.n_units
        )
    }
}

impl PyReadonlyMapping for PyDynamicDmlResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DYNAMIC_DML_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("result", self.result().into_pyobject(py)?)?;
        out.set_item("n_periods", self.inner.n_periods)?;
        out.set_item("n_treatments", self.inner.n_treatments)?;
        out.set_item("n_x0_features", self.inner.n_x0_features)?;
        out.set_item("fit_intercept", self.inner.fit_intercept)?;
        out.set_item("labels", self.inner.result.labels.clone())?;
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.result.coef))?;
        out.set_item(
            "std_error",
            PyArray1::from_slice(py, &self.inner.result.std_error),
        )?;
        out.set_item(
            "t_stat",
            PyArray1::from_slice(py, &self.inner.result.t_stat),
        )?;
        out.set_item(
            "p_value",
            PyArray1::from_slice(py, &self.inner.result.p_value),
        )?;
        out.set_item(
            "conf_int",
            conf_ints_to_pylist(py, &self.inner.result.conf_int)?,
        )?;
        out.set_item(
            "vcov",
            mat_to_pyarray2(py, self.inner.result.vcov.as_ref())?,
        )?;
        out.set_item("n_obs", self.inner.result.n_obs)?;
        out.set_item("n_units", self.inner.result.n_units)?;
        out.set_item("alpha", self.inner.result.alpha)?;
        Ok(out)
    }
}

const R_SCORER_RESULT_KEYS: &[&str] = &[
    "names",
    "scores",
    "losses",
    "baseline_loss",
    "baseline_tau",
    "std_errors",
    "unit_contributions",
    "best_index",
    "best_model",
    "n_obs",
];

/// Frozen Nie & Wager (2021) R-loss CATE scoring and model-selection handle (`so_causal::RScorerResult`).
#[pyclass(frozen, mapping, name = "RScorerResult", module = "statoxide.causal")]
struct PyRScorerResult {
    inner: RScorerResult,
}

#[pymethods]
impl PyRScorerResult {
    /// Paired standard error `SE(R[m1] - R[m2])` accounting for shared nuisance residuals.
    fn paired_diff_se(
        &self,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] m1: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] m2: usize,
    ) -> PyResult<f64> {
        self.inner.paired_diff_se(m1, m2).map_err(so_err_to_py)
    }

    /// Compute softmax ensemble weights proportional to `exp(eta * R_m)`.
    #[pyo3(signature = (eta = 1.0))]
    fn softmax_weights<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] eta: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let w = self.inner.softmax_weights(eta).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, w))
    }

    #[pyo3(signature = (sample, index = 0))]
    fn to_estimate(
        &self,
        sample: &PySample,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] index: usize,
    ) -> PyResult<PyEstimate> {
        let root = sample.root_sample()?;
        let est = self
            .inner
            .to_estimate_at(root, index)
            .map_err(so_err_to_py)?;
        Ok(PyEstimate::from_inner(est))
    }

    fn to_estimate_vec(&self, sample: &PySample) -> PyResult<PyEstimateVec> {
        let root = sample.root_sample()?;
        let ev = self.inner.to_estimate_vec(root).map_err(so_err_to_py)?;
        Ok(PyEstimateVec::from_inner(ev))
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.clone()
    }

    #[getter]
    fn scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.scores)
    }

    #[getter]
    fn losses<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.losses)
    }

    #[getter]
    fn baseline_loss(&self) -> f64 {
        self.inner.baseline_loss
    }

    #[getter]
    fn baseline_tau<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.baseline_tau)
    }

    #[getter]
    fn std_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.std_errors)
    }

    #[getter]
    fn unit_contributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_vec_f64_to_pyarray2(py, &self.inner.unit_contributions)
    }

    #[getter]
    fn best_index(&self) -> usize {
        self.inner.best_index
    }

    #[getter]
    fn best_model(&self) -> String {
        self.inner
            .names
            .get(self.inner.best_index)
            .cloned()
            .unwrap_or_default()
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }

    fn __str__(&self) -> String {
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        format!(
            "RScorerResult(n_models={}, best={:?}, n_obs={})",
            self.inner.names.len(),
            self.best_model(),
            self.inner.n_obs
        )
    }
}

impl PyReadonlyMapping for PyRScorerResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(R_SCORER_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("names", self.inner.names.clone())?;
        out.set_item("scores", PyArray1::from_slice(py, &self.inner.scores))?;
        out.set_item("losses", PyArray1::from_slice(py, &self.inner.losses))?;
        out.set_item("baseline_loss", self.inner.baseline_loss)?;
        out.set_item(
            "baseline_tau",
            PyArray1::from_slice(py, &self.inner.baseline_tau),
        )?;
        out.set_item(
            "std_errors",
            PyArray1::from_slice(py, &self.inner.std_errors),
        )?;
        out.set_item(
            "unit_contributions",
            vec_vec_f64_to_pyarray2(py, &self.inner.unit_contributions)?,
        )?;
        out.set_item("best_index", self.inner.best_index)?;
        out.set_item("best_model", self.best_model())?;
        out.set_item("n_obs", self.inner.n_obs)?;
        Ok(out)
    }
}

/// Fit Logistic Partially Linear Regression DoubleML (`DoubleMLLPLR`, Liu-Lin-Chernozhukov 2021).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    ml_m_prob = None,
    ml_a = None,
    ml_t = None,
    ml_m = None,
    score = "nuisance_space",
    n_folds = 5,
    n_folds_inner = 5,
    alpha = 0.05,
    seed = 42,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlLplrConfig + 4 nuisance learners"
)]
fn fit_dml_lplr(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ml_m_prob: Option<&Bound<'_, PyAny>>,
    ml_a: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    score: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds_inner: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDmlExtResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ds = extract_f64_vec_no_bool(d, "d")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let m_prob = parse_classifier_opt(ml_m_prob, "logit")?;
    let a_reg = parse_regressor_opt(ml_a, "ridge")?;
    let t_reg = parse_regressor_opt(ml_t, "ridge")?;
    let m_reg = parse_regressor_opt(ml_m, "ridge")?;
    let cfg = DmlLplrConfig {
        score: parse_lplr_score(score)?,
        n_folds,
        n_folds_inner,
        alpha,
        seed,
        clusters: extract_opt_clusters(clusters)?,
    };
    let inner = py
        .detach(|| {
            DmlLplr::fit(
                &ys,
                &ds,
                xr,
                m_prob.as_ref(),
                a_reg.as_ref(),
                t_reg.as_ref(),
                m_reg.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlExtResult { inner })
}

/// Fit Panel Partially Linear Regression DoubleML (`DoubleMLPLPR`, Clarke & Polselli 2025).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    unit_ids,
    time_ids,
    ml_l = None,
    ml_m = None,
    transform = "within",
    score = "partialling_out",
    n_folds = 5,
    alpha = 0.05,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlPlprConfig panel DoubleML signature"
)]
fn fit_dml_plpr(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    unit_ids: &Bound<'_, PyAny>,
    time_ids: &Bound<'_, PyAny>,
    ml_l: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    transform: &str,
    score: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyDmlExtResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let dh = extract_design_2d_no_bool(d, "d")?;
    let dr = dh.as_mat_ref()?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let uids = extract_usize_vec_no_bool(unit_ids, "unit_ids")?;
    let tids = extract_i64_vec(time_ids)?;
    let l_reg = parse_regressor_opt(ml_l, "ridge")?;
    let m_reg = parse_regressor_opt(ml_m, "ridge")?;
    let cfg = DmlPlprConfig {
        transform: parse_plpr_transform(transform)?,
        score: parse_plr_score(score)?,
        n_folds,
        alpha,
        seed,
    };
    let inner = py
        .detach(|| {
            DmlPlpr::fit(
                &ys,
                dr,
                xr,
                &uids,
                &tids,
                l_reg.as_ref(),
                m_reg.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlExtResult { inner })
}

/// Fit Potential Quantile DoubleML (`DoubleMLPQ`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    quantile = 0.5,
    treatment_level = 1,
    ml_g = None,
    ml_m = None,
    n_folds = 5,
    clip = 0.01,
    normalize_ipw = true,
    calibration = "none",
    calibration_cv = false,
    trim = "none",
    trim_threshold = None,
    alpha = 0.05,
    seed = 42,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlQuantileConfig + propensity processing options"
)]
fn fit_dml_pq(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] quantile: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] treatment_level: usize,
    ml_g: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] clip: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] normalize_ipw: bool,
    calibration: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] calibration_cv: bool,
    trim: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] trim_threshold: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDmlExtResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ds = extract_f64_vec_no_bool(d, "d")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let g_clf = parse_classifier_opt(ml_g, "logit")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let propensity = build_propensity_config(
        calibration,
        calibration_cv,
        trim,
        trim_threshold,
        clip,
        normalize_ipw,
        seed,
    )?;
    let cfg = DmlQuantileConfig {
        quantile,
        treatment_level,
        n_folds,
        propensity,
        alpha,
        seed,
        clusters: extract_opt_clusters(clusters)?,
    };
    let inner = py
        .detach(|| DmlPq::fit(&ys, &ds, xr, g_clf.as_ref(), m_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDmlExtResult { inner })
}

/// Fit Local Potential Quantile (IV) DoubleML (`DoubleMLLPQ`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    z,
    x,
    quantile = 0.5,
    treatment_level = 1,
    ml_g = None,
    ml_m_z = None,
    ml_m_d = None,
    n_folds = 5,
    clip = 0.01,
    normalize_ipw = true,
    calibration = "none",
    calibration_cv = false,
    trim = "none",
    trim_threshold = None,
    alpha = 0.05,
    seed = 42,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlLpq signature with three classifiers and propensity config"
)]
fn fit_dml_lpq(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] quantile: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] treatment_level: usize,
    ml_g: Option<&Bound<'_, PyAny>>,
    ml_m_z: Option<&Bound<'_, PyAny>>,
    ml_m_d: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] clip: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] normalize_ipw: bool,
    calibration: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] calibration_cv: bool,
    trim: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] trim_threshold: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDmlExtResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ds = extract_f64_vec_no_bool(d, "d")?;
    let zs = extract_f64_vec_no_bool(z, "z")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let g_clf = parse_classifier_opt(ml_g, "logit")?;
    let mz_clf = parse_classifier_opt(ml_m_z, "logit")?;
    let md_clf = parse_classifier_opt(ml_m_d, "logit")?;
    let propensity = build_propensity_config(
        calibration,
        calibration_cv,
        trim,
        trim_threshold,
        clip,
        normalize_ipw,
        seed,
    )?;
    let cfg = DmlQuantileConfig {
        quantile,
        treatment_level,
        n_folds,
        propensity,
        alpha,
        seed,
        clusters: extract_opt_clusters(clusters)?,
    };
    let inner = py
        .detach(|| {
            DmlLpq::fit(
                &ys,
                &ds,
                &zs,
                xr,
                g_clf.as_ref(),
                mz_clf.as_ref(),
                md_clf.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlExtResult { inner })
}

/// Fit Conditional Value-at-Risk DoubleML (`DoubleMLCVAR`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    quantile = 0.5,
    treatment_level = 1,
    ml_g = None,
    ml_m = None,
    n_folds = 5,
    clip = 0.01,
    normalize_ipw = true,
    calibration = "none",
    calibration_cv = false,
    trim = "none",
    trim_threshold = None,
    alpha = 0.05,
    seed = 42,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlQuantileConfig + propensity processing options"
)]
fn fit_dml_cvar(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] quantile: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] treatment_level: usize,
    ml_g: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] clip: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] normalize_ipw: bool,
    calibration: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] calibration_cv: bool,
    trim: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] trim_threshold: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDmlExtResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ds = extract_f64_vec_no_bool(d, "d")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let propensity = build_propensity_config(
        calibration,
        calibration_cv,
        trim,
        trim_threshold,
        clip,
        normalize_ipw,
        seed,
    )?;
    let cfg = DmlQuantileConfig {
        quantile,
        treatment_level,
        n_folds,
        propensity,
        alpha,
        seed,
        clusters: extract_opt_clusters(clusters)?,
    };
    let inner = py
        .detach(|| DmlCvar::fit(&ys, &ds, xr, g_reg.as_ref(), m_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDmlExtResult { inner })
}

/// Fit synchronized Quantile / Local Quantile / CVaR Treatment Effects DoubleML (`DoubleMLQTE`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    quantiles = None,
    method = "pq",
    z = None,
    ml_g = None,
    ml_m = None,
    ml_m_d = None,
    n_folds = 5,
    clip = 0.01,
    normalize_ipw = true,
    calibration = "none",
    calibration_cv = false,
    trim = "none",
    trim_threshold = None,
    alpha = 0.05,
    seed = 42,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlQteConfig supporting PQ, LPQ, and CVaR methods"
)]
fn fit_dml_qte(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    quantiles: Option<&Bound<'_, PyAny>>,
    method: &str,
    z: Option<&Bound<'_, PyAny>>,
    ml_g: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    ml_m_d: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] clip: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] normalize_ipw: bool,
    calibration: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] calibration_cv: bool,
    trim: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] trim_threshold: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDmlExtResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ds = extract_f64_vec_no_bool(d, "d")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let qs = match quantiles.filter(|o| !o.is_none()) {
        Some(q) => extract_f64_vec_no_bool(q, "quantiles")?,
        None => vec![0.25, 0.5, 0.75],
    };
    let q_method = parse_qte_method(method)?;
    let zs = match z.filter(|o| !o.is_none()) {
        Some(zo) => Some(extract_f64_vec_no_bool(zo, "z")?),
        None => None,
    };
    let g_clf = match q_method {
        QteMethod::Pq | QteMethod::Lpq => Some(parse_classifier_opt(ml_g, "logit")?),
        QteMethod::Cvar => None,
    };
    let g_reg = match q_method {
        QteMethod::Cvar => Some(parse_regressor_opt(ml_g, "ridge")?),
        QteMethod::Pq | QteMethod::Lpq => None,
    };
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let md_clf = match q_method {
        QteMethod::Lpq => Some(parse_classifier_opt(ml_m_d, "logit")?),
        QteMethod::Pq | QteMethod::Cvar => None,
    };
    let propensity = build_propensity_config(
        calibration,
        calibration_cv,
        trim,
        trim_threshold,
        clip,
        normalize_ipw,
        seed,
    )?;
    let cfg = DmlQteConfig {
        quantiles: qs,
        method: q_method,
        n_folds,
        propensity,
        alpha,
        seed,
        clusters: extract_opt_clusters(clusters)?,
    };
    let inner = py
        .detach(|| {
            DmlQte::fit(
                &ys,
                &ds,
                xr,
                zs.as_deref(),
                g_clf.as_deref(),
                g_reg.as_deref(),
                m_clf.as_ref(),
                md_clf.as_deref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlExtResult { inner })
}

/// Fit multi-valued discrete Average Potential Outcomes (`DoubleMLAPOS`).
#[pyfunction]
#[pyo3(signature = (
    y,
    d,
    x,
    levels = None,
    ml_g = None,
    ml_m = None,
    n_folds = 5,
    clip = 0.01,
    normalize_ipw = true,
    calibration = "none",
    calibration_cv = false,
    trim = "none",
    trim_threshold = None,
    alpha = 0.05,
    seed = 42,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlAposConfig + propensity processing options"
)]
fn fit_dml_apos(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    levels: Option<&Bound<'_, PyAny>>,
    ml_g: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] clip: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] normalize_ipw: bool,
    calibration: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] calibration_cv: bool,
    trim: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] trim_threshold: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDmlAposResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ds = extract_usize_vec_no_bool(d, "d")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let lvls = match levels.filter(|o| !o.is_none()) {
        Some(l) => extract_usize_vec_no_bool(l, "levels")?,
        None => {
            let mut uniq = ds.clone();
            uniq.sort_unstable();
            uniq.dedup();
            uniq
        }
    };
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let propensity = build_propensity_config(
        calibration,
        calibration_cv,
        trim,
        trim_threshold,
        clip,
        normalize_ipw,
        seed,
    )?;
    let cfg = DmlAposConfig {
        n_folds,
        propensity,
        alpha,
        seed,
        clusters: extract_opt_clusters(clusters)?,
    };
    let inner = py
        .detach(|| DmlApos::fit(&ys, &ds, xr, &lvls, g_reg.as_ref(), m_clf.as_ref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDmlAposResult { inner })
}

/// Fit staggered Multi-Period Difference-in-Differences DoubleML (`DoubleMLDIDMulti`).
#[pyfunction]
#[pyo3(signature = (
    y,
    time_periods,
    cohorts,
    x,
    ml_g = None,
    ml_m = None,
    control_group = "never_treated",
    pre_period_mode = "standard",
    score = "observational",
    anticipation = 0,
    n_folds = 5,
    clip = 0.01,
    normalize_ipw = true,
    calibration = "none",
    calibration_cv = false,
    trim = "none",
    trim_threshold = None,
    alpha = 0.05,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DmlDidMultiConfig + propensity processing options"
)]
fn fit_dml_did_multi(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    time_periods: &Bound<'_, PyAny>,
    cohorts: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    ml_g: Option<&Bound<'_, PyAny>>,
    ml_m: Option<&Bound<'_, PyAny>>,
    control_group: &str,
    pre_period_mode: &str,
    score: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] anticipation: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] clip: f64,
    #[pyo3(from_py_with = extract_strict_bool_py)] normalize_ipw: bool,
    calibration: &str,
    #[pyo3(from_py_with = extract_strict_bool_py)] calibration_cv: bool,
    trim: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] trim_threshold: Option<f64>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyDmlDidMultiResult> {
    let yh = extract_design_2d_no_bool(y, "y")?;
    let yr = yh.as_mat_ref()?;
    let t_periods = extract_i64_vec(time_periods)?;
    let coh = extract_cohorts(cohorts)?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let g_reg = parse_regressor_opt(ml_g, "ridge")?;
    let m_clf = parse_classifier_opt(ml_m, "logit")?;
    let propensity = build_propensity_config(
        calibration,
        calibration_cv,
        trim,
        trim_threshold,
        clip,
        normalize_ipw,
        seed,
    )?;
    let cfg = DmlDidMultiConfig {
        control_group: parse_did_control_group(control_group)?,
        pre_period_mode: parse_did_pre_period_mode(pre_period_mode)?,
        score: parse_did_score_kind(score)?,
        anticipation,
        n_folds,
        propensity,
        alpha,
        seed,
    };
    let inner = py
        .detach(|| {
            DmlDidMulti::fit(
                yr,
                &t_periods,
                &coh,
                xr,
                g_reg.as_ref(),
                m_clf.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyDmlDidMultiResult { inner })
}

/// Fit Orthogonal Instrumental Variable CATE estimator (`EconML` `OrthoIV`).
#[pyfunction]
#[pyo3(signature = (
    y,
    t,
    z,
    x_het,
    w_ctrl = None,
    ml_y = None,
    ml_t = None,
    ml_z = None,
    projection = false,
    fit_intercept = true,
    n_folds = 5,
    alpha = 0.05,
    seed = 42,
    clusters = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full OrthoIvConfig + 3 nuisance learners"
)]
fn fit_ortho_iv(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    x_het: &Bound<'_, PyAny>,
    w_ctrl: Option<&Bound<'_, PyAny>>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    ml_z: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] projection: bool,
    #[pyo3(from_py_with = extract_strict_bool_py)] fit_intercept: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    clusters: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyOrthoIvResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let th = extract_design_2d_no_bool(t, "t")?;
    let zh = extract_design_2d_no_bool(z, "z")?;
    let xh = extract_design_2d_no_bool(x_het, "x_het")?;
    let wh = match w_ctrl.filter(|o| !o.is_none()) {
        Some(w) => Some(extract_design_2d_no_bool(w, "w_ctrl")?),
        None => None,
    };
    let tr = th.as_mat_ref()?;
    let zr = zh.as_mat_ref()?;
    let xr = xh.as_mat_ref()?;
    let wr = match &wh {
        Some(w) => Some(w.as_mat_ref()?),
        None => None,
    };
    let y_reg = parse_regressor_opt(ml_y, "ridge")?;
    let t_reg = parse_regressor_opt(ml_t, "ridge")?;
    let z_reg = parse_regressor_opt(ml_z, "ridge")?;
    let cfg = OrthoIvConfig {
        projection,
        fit_intercept,
        n_folds,
        alpha,
        seed,
        clusters: extract_opt_clusters(clusters)?,
    };
    let inner = py
        .detach(|| {
            OrthoIv::fit(
                &ys,
                tr,
                zr,
                xr,
                wr,
                y_reg.as_ref(),
                t_reg.as_ref(),
                z_reg.as_ref(),
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyOrthoIvResult { inner })
}

/// Fit Dynamic DML multi-period sequential orthogonalization (Lewis & Syrgkanis 2021).
#[pyfunction]
#[pyo3(signature = (
    y_final,
    t_seq,
    x_seq,
    ml_y = None,
    ml_t = None,
    fit_intercept = true,
    n_folds = 5,
    alpha = 0.05,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DynamicDmlConfig surface"
)]
fn fit_dynamic_dml(
    py: Python<'_>,
    y_final: &Bound<'_, PyAny>,
    t_seq: &Bound<'_, PyAny>,
    x_seq: &Bound<'_, PyAny>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_strict_bool_py)] fit_intercept: bool,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyDynamicDmlResult> {
    let ys = extract_f64_vec_no_bool(y_final, "y_final")?;
    let t_mats = extract_mat_seq(t_seq, "t_seq")?;
    let x_mats = extract_mat_seq(x_seq, "x_seq")?;
    let y_reg = parse_regressor_opt(ml_y, "ridge")?;
    let t_reg = parse_regressor_opt(ml_t, "ridge")?;
    let cfg = DynamicDmlConfig {
        fit_intercept,
        n_folds,
        alpha,
        seed,
    };
    let inner = py
        .detach(|| {
            let t_refs: Vec<MatRef<'_, f64>> = t_mats.iter().map(Mat::as_ref).collect();
            let x_refs: Vec<MatRef<'_, f64>> = x_mats.iter().map(Mat::as_ref).collect();
            DynamicDml::fit(&ys, &t_refs, &x_refs, y_reg.as_ref(), t_reg.as_ref(), &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyDynamicDmlResult { inner })
}

/// Score one or more candidate CATE prediction arrays using Nie & Wager (2021) R-loss (`RScorer`).
#[pyfunction]
#[pyo3(signature = (
    y,
    t,
    x,
    candidate_cates,
    names = None,
    ml_y = None,
    ml_t = None,
    n_folds = 5,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full RScorer fit + score surface"
)]
fn score_r_loss(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    t: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    candidate_cates: &Bound<'_, PyAny>,
    names: Option<Vec<String>>,
    ml_y: Option<&Bound<'_, PyAny>>,
    ml_t: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_folds: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyRScorerResult> {
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let th = extract_design_2d_no_bool(t, "t")?;
    let xh = extract_design_2d_no_bool(x, "x")?;
    let tr = th.as_mat_ref()?;
    let xr = xh.as_mat_ref()?;

    let (cand_names, cand_mats): (Vec<String>, Vec<Mat<f64>>) =
        if let Ok(dict) = candidate_cates.cast::<PyDict>() {
            let mut ns = Vec::with_capacity(dict.len());
            let mut ms = Vec::with_capacity(dict.len());
            for (k, v) in dict.iter() {
                ns.push(k.extract::<String>()?);
                let mh = extract_design_2d_no_bool(&v, "candidate_cates value")?;
                let mr = mh.as_mat_ref()?;
                ms.push(Mat::from_fn(mr.nrows(), mr.ncols(), |r, c| mr[(r, c)]));
            }
            (ns, ms)
        } else {
            let ms = extract_mat_seq(candidate_cates, "candidate_cates")?;
            let ns = match names {
                Some(v) => v,
                None => (0..ms.len()).map(|i| format!("model_{i}")).collect(),
            };
            (ns, ms)
        };

    let y_reg = parse_regressor_opt(ml_y, "ridge")?;
    let t_reg = parse_regressor_opt(ml_t, "ridge")?;
    let cfg = RScorerConfig { n_folds, seed };
    let inner = py
        .detach(|| {
            let scorer = RScorer::fit(&ys, tr, xr, y_reg.as_ref(), t_reg.as_ref(), &cfg)?;
            let name_refs: Vec<&str> = cand_names.iter().map(String::as_str).collect();
            let mat_refs: Vec<MatRef<'_, f64>> = cand_mats.iter().map(Mat::as_ref).collect();
            scorer.score(&name_refs, &mat_refs)
        })
        .map_err(so_err_to_py)?;
    Ok(PyRScorerResult { inner })
}

// ============================================================================
// 9. Wave C3: Causal Discovery (CI Tests, PC, FCI, GES, DirectLiNGAM, DAGMA)
// ============================================================================

fn parse_ci_test(name: &str, gamma: Option<f64>, num_f: usize, seed: u64) -> PyResult<CiTest> {
    match name.to_ascii_lowercase().as_str() {
        "fisher_z" | "fisher-z" | "fisherz" => Ok(CiTest::FisherZ),
        "gsq" | "g2" | "g_sq" => Ok(CiTest::Gsq),
        "kci" => Ok(CiTest::Kci { gamma }),
        "rcit" => Ok(CiTest::Rcit { num_f, seed }),
        other => Err(PyValueError::new_err(format!(
            "invalid CI test `{other}` (expected 'fisher_z', 'gsq', 'kci', or 'rcit')"
        ))),
    }
}

fn parse_ges_score(name: &str, penalty_discount: f64, ess: f64) -> PyResult<GesScore> {
    match name.to_ascii_lowercase().as_str() {
        "bic" => Ok(GesScore::Bic { penalty_discount }),
        "bdeu" => Ok(GesScore::Bdeu { ess }),
        other => Err(PyValueError::new_err(format!(
            "invalid GES score `{other}` (expected 'bic' or 'bdeu')"
        ))),
    }
}

fn endpoint_label(ep: Endpoint) -> &'static str {
    match ep {
        Endpoint::None => "none",
        Endpoint::Tail => "tail",
        Endpoint::Arrow => "arrow",
        Endpoint::Circle => "circle",
    }
}

fn endpoint_code(ep: Endpoint) -> i64 {
    match ep {
        Endpoint::None => 0,
        Endpoint::Tail => 1,
        Endpoint::Arrow => 2,
        Endpoint::Circle => 3,
    }
}

fn discovery_graph_kind(g: &DiscoveryGraph) -> &'static str {
    match g {
        DiscoveryGraph::Dag(_) => "dag",
        DiscoveryGraph::Cpdag(_) => "cpdag",
        DiscoveryGraph::Pag(_) => "pag",
    }
}

fn discovery_graph_nodes(g: &DiscoveryGraph) -> Vec<String> {
    match g {
        DiscoveryGraph::Dag(c) | DiscoveryGraph::Cpdag(c) => c.nodes.clone(),
        DiscoveryGraph::Pag(p) => p.nodes.clone(),
    }
}

fn extract_directed_bool_adj(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<bool>>> {
    if let Ok(dr) = obj.extract::<PyRef<'_, PyDiscoveryResult>>() {
        return Ok(dr.inner.graph.to_directed_binary());
    }
    if let Ok(arr_b) = obj.extract::<PyReadonlyArray2<'_, bool>>() {
        let view = arr_b.as_array();
        let shape = view.shape();
        return Ok((0..shape[0])
            .map(|i| (0..shape[1]).map(|j| view[(i, j)]).collect())
            .collect());
    }
    let mh = extract_design_2d(obj)?;
    let mr = mh.as_mat_ref()?;
    if mr.nrows() != mr.ncols() {
        return Err(PyValueError::new_err(format!(
            "`{name}` must be a square (d, d) adjacency matrix, got ({}, {})",
            mr.nrows(),
            mr.ncols()
        )));
    }
    let d = mr.nrows();
    Ok((0..d)
        .map(|i| (0..d).map(|j| mr[(i, j)] != 0.0).collect())
        .collect())
}

fn extract_discovery_graph(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<DiscoveryGraph> {
    if let Ok(dr) = obj.extract::<PyRef<'_, PyDiscoveryResult>>() {
        return Ok(dr.inner.graph.clone());
    }
    if let Ok(cg) = obj.extract::<PyRef<'_, PyCausalGraph>>() {
        let nodes = cg.inner.nodes();
        let d = nodes.len();
        let mut idx_map = BTreeMap::new();
        for (i, n) in nodes.iter().enumerate() {
            idx_map.insert(n.as_str(), i);
        }
        let mut cpdag = Cpdag::new(nodes.clone());
        for (u, u_name) in nodes.iter().enumerate() {
            let children = cg.inner.children(u_name).map_err(so_err_to_py)?;
            for ch in children {
                if let Some(&v) = idx_map.get(ch.as_str())
                    && u < d
                    && v < d
                {
                    cpdag.set_directed(u, v);
                }
            }
        }
        return Ok(DiscoveryGraph::Dag(cpdag));
    }
    let bin = extract_directed_bool_adj(obj, name)?;
    let d = bin.len();
    let names: Vec<String> = (0..d).map(|j| format!("X{j}")).collect();
    let mut cpdag = Cpdag::new(names);
    let mut has_undir = false;
    for i in 0..d {
        for j in (i + 1)..d {
            match (bin[i][j], bin[j][i]) {
                (true, false) => cpdag.set_directed(i, j),
                (false, true) => cpdag.set_directed(j, i),
                (true, true) => {
                    cpdag.set_undirected(i, j);
                    has_undir = true;
                }
                (false, false) => {}
            }
        }
    }
    if has_undir {
        Ok(DiscoveryGraph::Cpdag(cpdag))
    } else {
        Ok(DiscoveryGraph::Dag(cpdag))
    }
}

const DISCOVERY_RESULT_KEYS: &[&str] = &[
    "algorithm",
    "graph_kind",
    "nodes",
    "endpoints",
    "adjacency",
    "directed_adjacency",
    "directed_edges",
    "undirected_edges",
    "bidirected_edges",
    "weights",
    "causal_order",
    "varsortability",
    "standardize_inputs",
    "n_obs",
    "n_vars",
    "n_ci_tests",
    "score",
];

/// Frozen Wave C3 causal discovery result handle (`so_causal::DiscoveryResult`).
#[pyclass(frozen, mapping, name = "DiscoveryResult", module = "statoxide.causal")]
struct PyDiscoveryResult {
    inner: DiscoveryResult,
}

impl PyDiscoveryResult {
    fn endpoints_str_grid(&self) -> Vec<Vec<String>> {
        self.inner
            .graph
            .endpoints()
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&ep| endpoint_label(ep).to_owned())
                    .collect()
            })
            .collect()
    }

    fn adjacency_i64<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let eps = self.inner.graph.endpoints();
        let d = eps.len();
        let mut flat = Vec::with_capacity(d * d);
        for row in eps {
            for &ep in row {
                flat.push(endpoint_code(ep));
            }
        }
        PyArray1::from_vec(py, flat).reshape([d, d])
    }

    fn directed_adjacency_bool<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let bin = self.inner.graph.to_directed_binary();
        let d = bin.len();
        let mut flat = Vec::with_capacity(d * d);
        for row in bin {
            flat.extend_from_slice(&row);
        }
        PyArray1::from_vec(py, flat).reshape([d, d])
    }

    fn directed_edges_vec(&self) -> Vec<(usize, usize)> {
        match &self.inner.graph {
            DiscoveryGraph::Dag(c) | DiscoveryGraph::Cpdag(c) => c.directed_edges(),
            DiscoveryGraph::Pag(p) => p.directed_edges(),
        }
    }

    fn undirected_edges_vec(&self) -> Vec<(usize, usize)> {
        match &self.inner.graph {
            DiscoveryGraph::Dag(c) | DiscoveryGraph::Cpdag(c) => c.undirected_edges(),
            DiscoveryGraph::Pag(_) => Vec::new(),
        }
    }

    fn bidirected_edges_vec(&self) -> Vec<(usize, usize)> {
        match &self.inner.graph {
            DiscoveryGraph::Pag(p) => p.bidirected_edges(),
            DiscoveryGraph::Dag(_) | DiscoveryGraph::Cpdag(_) => Vec::new(),
        }
    }
}

#[pymethods]
impl PyDiscoveryResult {
    /// Convert a fully oriented DAG discovery result into a `CausalGraph`.
    fn to_causal_graph(&self) -> PyResult<PyCausalGraph> {
        match &self.inner.graph {
            DiscoveryGraph::Dag(c) | DiscoveryGraph::Cpdag(c) => {
                let g = c.to_causal_graph().map_err(so_err_to_py)?;
                Ok(PyCausalGraph { inner: g })
            }
            DiscoveryGraph::Pag(_) => Err(PyValueError::new_err(
                "cannot convert a Partial Ancestral Graph (PAG) directly to a DAG CausalGraph",
            )),
        }
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn algorithm(&self) -> &str {
        &self.inner.algorithm
    }

    #[getter]
    fn graph_kind(&self) -> &'static str {
        discovery_graph_kind(&self.inner.graph)
    }

    #[getter]
    fn nodes(&self) -> Vec<String> {
        discovery_graph_nodes(&self.inner.graph)
    }

    #[getter]
    fn endpoints(&self) -> Vec<Vec<String>> {
        self.endpoints_str_grid()
    }

    #[getter]
    fn adjacency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        self.adjacency_i64(py)
    }

    #[getter]
    fn directed_adjacency<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        self.directed_adjacency_bool(py)
    }

    #[getter]
    fn directed_edges(&self) -> Vec<(usize, usize)> {
        self.directed_edges_vec()
    }

    #[getter]
    fn undirected_edges(&self) -> Vec<(usize, usize)> {
        self.undirected_edges_vec()
    }

    #[getter]
    fn bidirected_edges(&self) -> Vec<(usize, usize)> {
        self.bidirected_edges_vec()
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.weights {
            Some(w) => Ok(Some(mat_to_pyarray2(py, w.as_ref())?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn causal_order(&self) -> Option<Vec<usize>> {
        self.inner.causal_order.clone()
    }

    #[getter]
    fn varsortability(&self) -> f64 {
        self.inner.varsortability
    }

    #[getter]
    fn standardize_inputs(&self) -> bool {
        self.inner.standardize_inputs
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.n_vars
    }

    #[getter]
    fn n_ci_tests(&self) -> usize {
        self.inner.n_ci_tests
    }

    #[getter]
    fn score(&self) -> Option<f64> {
        self.inner.score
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        self.inner.summary()
    }
}

impl PyReadonlyMapping for PyDiscoveryResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(DISCOVERY_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("algorithm", &self.inner.algorithm)?;
        out.set_item("graph_kind", discovery_graph_kind(&self.inner.graph))?;
        out.set_item("nodes", discovery_graph_nodes(&self.inner.graph))?;
        out.set_item("endpoints", self.endpoints_str_grid())?;
        out.set_item("adjacency", self.adjacency_i64(py)?)?;
        out.set_item("directed_adjacency", self.directed_adjacency_bool(py)?)?;
        out.set_item("directed_edges", self.directed_edges_vec())?;
        out.set_item("undirected_edges", self.undirected_edges_vec())?;
        out.set_item("bidirected_edges", self.bidirected_edges_vec())?;
        match &self.inner.weights {
            Some(w) => out.set_item("weights", mat_to_pyarray2(py, w.as_ref())?)?,
            None => out.set_item("weights", py.None())?,
        }
        out.set_item("causal_order", self.inner.causal_order.clone())?;
        out.set_item("varsortability", self.inner.varsortability)?;
        out.set_item("standardize_inputs", self.inner.standardize_inputs)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_vars", self.inner.n_vars)?;
        out.set_item("n_ci_tests", self.inner.n_ci_tests)?;
        out.set_item("score", self.inner.score)?;
        Ok(out)
    }
}

/// Evaluate a conditional independence test `X_a _|_ X_b | X_cond` (`fisher_z`, `gsq`, `kci`, `rcit`).
#[pyfunction]
#[pyo3(signature = (x, a, b, cond = None, test = "fisher_z", gamma = None, num_f = 25, seed = 42))]
#[allow(
    clippy::too_many_arguments,
    reason = "exposes all four CiTest variants and parameters"
)]
fn ci_test<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] a: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] b: usize,
    cond: Option<&Bound<'py, PyAny>>,
    test: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] gamma: Option<f64>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] num_f: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyCiTestResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let cond_vec = match cond.filter(|o| !o.is_none()) {
        Some(c) => extract_usize_vec_no_bool(c, "cond")?,
        None => Vec::new(),
    };
    let ci_kind = parse_ci_test(test, gamma, num_f, seed)?;
    let res = py
        .detach(|| so_causal::ci_test(xr, a, b, &cond_vec, ci_kind))
        .map_err(so_err_to_py)?;
    let out = PyDict::new(py);
    out.set_item("statistic", res.statistic)?;
    out.set_item("p_value", res.p_value)?;
    out.set_item("df", res.df)?;
    Ok(PyCiTestResult::from_dict(out))
}

/// Discover a CPDAG via order-independent Stable-PC with Meek R1-R4 closure.
#[pyfunction]
#[pyo3(signature = (
    x,
    node_names = None,
    ci_test = "fisher_z",
    alpha = 0.05,
    max_cond_set = None,
    standardize_inputs = false,
    gamma = None,
    num_f = 25,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full PcConfig + CiTest options"
)]
fn discover_pc(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    node_names: Option<Vec<String>>,
    ci_test: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_cond_set: Option<usize>,
    #[pyo3(from_py_with = extract_strict_bool_py)] standardize_inputs: bool,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] gamma: Option<f64>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] num_f: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyDiscoveryResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let cfg = PcConfig {
        ci_test: parse_ci_test(ci_test, gamma, num_f, seed)?,
        alpha,
        max_cond_set,
        standardize_inputs,
    };
    let inner = py
        .detach(|| PcAlgorithm::fit(xr, node_names.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDiscoveryResult { inner })
}

/// Discover a Partial Ancestral Graph (PAG) via FCI with Possible-D-Sep + Zhang R0-R10.
#[pyfunction]
#[pyo3(signature = (
    x,
    node_names = None,
    ci_test = "fisher_z",
    alpha = 0.05,
    max_cond_set = Some(3),
    standardize_inputs = false,
    gamma = None,
    num_f = 25,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full FciConfig + CiTest options"
)]
fn discover_fci(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    node_names: Option<Vec<String>>,
    ci_test: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] alpha: f64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_cond_set: Option<usize>,
    #[pyo3(from_py_with = extract_strict_bool_py)] standardize_inputs: bool,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] gamma: Option<f64>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] num_f: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyDiscoveryResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let cfg = FciConfig {
        ci_test: parse_ci_test(ci_test, gamma, num_f, seed)?,
        alpha,
        max_cond_set,
        standardize_inputs,
    };
    let inner = py
        .detach(|| FciAlgorithm::fit(xr, node_names.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDiscoveryResult { inner })
}

/// Discover a CPDAG via Chickering (2002) Greedy Equivalence Search (`bic` or `bdeu`).
#[pyfunction]
#[pyo3(signature = (
    x,
    node_names = None,
    score = "bic",
    penalty_discount = 0.5,
    ess = 10.0,
    max_parents = None,
    standardize_inputs = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full GesConfig + GesScore options"
)]
fn discover_ges(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    node_names: Option<Vec<String>>,
    score: &str,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] penalty_discount: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] ess: f64,
    #[pyo3(from_py_with = extract_opt_usize_no_bool_py)] max_parents: Option<usize>,
    #[pyo3(from_py_with = extract_strict_bool_py)] standardize_inputs: bool,
) -> PyResult<PyDiscoveryResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let cfg = GesConfig {
        score: parse_ges_score(score, penalty_discount, ess)?,
        max_parents,
        standardize_inputs,
    };
    let inner = py
        .detach(|| GesAlgorithm::fit(xr, node_names.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDiscoveryResult { inner })
}

/// Discover a linear non-Gaussian DAG via DirectLiNGAM (pwling ordering + BIC Adaptive Lasso).
#[pyfunction]
#[pyo3(signature = (
    x,
    node_names = None,
    weight_threshold = 1e-4,
    n_lambdas = 25,
    standardize_inputs = false,
))]
fn discover_direct_lingam(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    node_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] weight_threshold: f64,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_lambdas: usize,
    #[pyo3(from_py_with = extract_strict_bool_py)] standardize_inputs: bool,
) -> PyResult<PyDiscoveryResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let cfg = DirectLingamConfig {
        weight_threshold,
        n_lambdas,
        standardize_inputs,
    };
    let inner = py
        .detach(|| DirectLingam::fit(xr, node_names.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDiscoveryResult { inner })
}

/// Discover a weighted DAG via DAGMA (Bello et al. 2022) log-det acyclicity central path.
#[pyfunction]
#[pyo3(signature = (
    x,
    node_names = None,
    lambda1 = 0.02,
    w_threshold = 0.3,
    s_schedule = None,
    mu_schedule = None,
    max_iter_per_stage = 300,
    standardize_inputs = false,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DagmaConfig surface"
)]
fn discover_dagma(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    node_names: Option<Vec<String>>,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] lambda1: f64,
    #[pyo3(from_py_with = extract_f64_no_bool_py)] w_threshold: f64,
    s_schedule: Option<&Bound<'_, PyAny>>,
    mu_schedule: Option<&Bound<'_, PyAny>>,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] max_iter_per_stage: usize,
    #[pyo3(from_py_with = extract_strict_bool_py)] standardize_inputs: bool,
) -> PyResult<PyDiscoveryResult> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let default_cfg = DagmaConfig::default();
    let s_sched = match s_schedule.filter(|o| !o.is_none()) {
        Some(s) => extract_f64_vec_no_bool(s, "s_schedule")?,
        None => default_cfg.s_schedule,
    };
    let mu_sched = match mu_schedule.filter(|o| !o.is_none()) {
        Some(m) => extract_f64_vec_no_bool(m, "mu_schedule")?,
        None => default_cfg.mu_schedule,
    };
    let cfg = DagmaConfig {
        lambda1,
        w_threshold,
        s_schedule: s_sched,
        mu_schedule: mu_sched,
        max_iter_per_stage,
        standardize_inputs,
    };
    let inner = py
        .detach(|| Dagma::fit(xr, node_names.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyDiscoveryResult { inner })
}

/// Compute Reisach et al. (2021) varsortability diagnostic in `[0, 1]`.
#[pyfunction]
fn varsortability(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    directed_adj: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let xh = extract_design_2d_no_bool(x, "x")?;
    let xr = xh.as_mat_ref()?;
    let adj = extract_directed_bool_adj(directed_adj, "directed_adj")?;
    py.detach(|| so_causal::varsortability(xr, &adj))
        .map_err(so_err_to_py)
}

/// Structural Hamming Distance (SHD) between two graphs (`DiscoveryResult`, `CausalGraph`, or `(d, d)` matrix).
#[pyfunction]
fn structural_hamming_distance(
    est: &Bound<'_, PyAny>,
    truth: &Bound<'_, PyAny>,
) -> PyResult<usize> {
    let g_est = extract_discovery_graph(est, "est")?;
    let g_truth = extract_discovery_graph(truth, "truth")?;
    so_causal::structural_hamming_distance(&g_est, &g_truth).map_err(so_err_to_py)
}

/// Undirected skeleton F1 score between two graphs.
#[pyfunction]
fn skeleton_f1(est: &Bound<'_, PyAny>, truth: &Bound<'_, PyAny>) -> PyResult<f64> {
    let g_est = extract_discovery_graph(est, "est")?;
    let g_truth = extract_discovery_graph(truth, "truth")?;
    so_causal::skeleton_f1(&g_est, &g_truth).map_err(so_err_to_py)
}

/// Directed/arrowhead orientation F1 score between two graphs.
#[pyfunction]
fn orientation_f1(est: &Bound<'_, PyAny>, truth: &Bound<'_, PyAny>) -> PyResult<f64> {
    let g_est = extract_discovery_graph(est, "est")?;
    let g_truth = extract_discovery_graph(truth, "truth")?;
    so_causal::orientation_f1(&g_est, &g_truth).map_err(so_err_to_py)
}

// ============================================================================
// 10. Wave C3: Graphical Causal Models (`DoWhy.gcm` Parity)
// ============================================================================

fn parse_causal_mechanism_spec(
    name: &str,
    gbdt_n_estimators: usize,
    gbdt_max_depth: usize,
    gbdt_learning_rate: f64,
    gbdt_min_samples_leaf: usize,
    gbdt_seed: u64,
) -> PyResult<CausalMechanismSpec> {
    match name.to_ascii_lowercase().as_str() {
        "empirical_root" | "empirical-root" | "empirical" => Ok(CausalMechanismSpec::EmpiricalRoot),
        "linear_additive" | "linear-additive" | "linear" => Ok(CausalMechanismSpec::LinearAdditive),
        "non_linear_additive"
        | "nonlinear_additive"
        | "non-linear-additive"
        | "nonlinear"
        | "gbdt" => {
            let cfg = GbdtConfig {
                n_estimators: gbdt_n_estimators,
                max_depth: gbdt_max_depth,
                learning_rate: gbdt_learning_rate,
                min_child_samples: gbdt_min_samples_leaf,
                seed: gbdt_seed,
                ..GbdtConfig::default()
            };
            Ok(CausalMechanismSpec::NonLinearAdditive(Box::new(cfg)))
        }
        "conditional_discrete" | "conditional-discrete" | "discrete" => {
            Ok(CausalMechanismSpec::ConditionalDiscrete)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid causal mechanism `{other}` (expected 'empirical_root', 'linear_additive', 'non_linear_additive', or 'conditional_discrete')"
        ))),
    }
}

fn parse_anomaly_scorer(name: &str) -> PyResult<AnomalyScorer> {
    match name.to_ascii_lowercase().as_str() {
        "median_cdf_quantile" | "median-cdf-quantile" | "median_cdf" => {
            Ok(AnomalyScorer::MedianCdfQuantile)
        }
        "z_score" | "z-score" | "zscore" => Ok(AnomalyScorer::ZScore),
        "mad" => Ok(AnomalyScorer::Mad),
        other => Err(PyValueError::new_err(format!(
            "invalid anomaly scorer `{other}` (expected 'median_cdf_quantile', 'z_score', or 'mad')"
        ))),
    }
}

fn parse_distribution_change_metric(name: &str) -> PyResult<DistributionChangeMetric> {
    match name.to_ascii_lowercase().as_str() {
        "mean_diff" | "mean-diff" | "mean" => Ok(DistributionChangeMetric::MeanDiff),
        "variance_diff" | "variance-diff" | "var_diff" | "variance" => {
            Ok(DistributionChangeMetric::VarianceDiff)
        }
        "kl_divergence" | "kl-divergence" | "kl" => Ok(DistributionChangeMetric::KlDivergence),
        other => Err(PyValueError::new_err(format!(
            "invalid distribution change metric `{other}` (expected 'mean_diff', 'variance_diff', or 'kl_divergence')"
        ))),
    }
}

fn parse_intrinsic_metric(name: &str) -> PyResult<IntrinsicMetric> {
    match name.to_ascii_lowercase().as_str() {
        "variance" | "var" => Ok(IntrinsicMetric::Variance),
        "entropy" => Ok(IntrinsicMetric::Entropy),
        other => Err(PyValueError::new_err(format!(
            "invalid intrinsic metric `{other}` (expected 'variance' or 'entropy')"
        ))),
    }
}

fn extract_interventions(obj: &Bound<'_, PyDict>) -> PyResult<Vec<(String, f64)>> {
    let mut out = Vec::with_capacity(obj.len());
    for (k, v) in obj.iter() {
        let node = k.extract::<String>()?;
        let val = extract_f64_no_bool_py(&v)?;
        out.push((node, val));
    }
    Ok(out)
}

fn btreemap_to_pydict<'py>(
    py: Python<'py>,
    map: &BTreeMap<String, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, &v) in map {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// Graphical Structural Causal Model (`DoWhy.gcm` parity: `fit`, `sample`, `intervene`, `counterfactual`).
#[pyclass(name = "StructuralCausalModel", module = "statoxide.causal")]
struct PyStructuralCausalModel {
    inner: StructuralCausalModel,
}

#[pymethods]
impl PyStructuralCausalModel {
    /// Construct an unfitted `StructuralCausalModel` from a DAG `CausalGraph`.
    #[new]
    fn new(graph: &PyCausalGraph) -> PyResult<Self> {
        let inner = StructuralCausalModel::new(graph.inner.clone()).map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Assign a causal mechanism (`empirical_root`, `linear_additive`, `non_linear_additive`,
    /// or `conditional_discrete`) to `node`.
    #[pyo3(signature = (
        node,
        mechanism,
        gbdt_n_estimators = 50,
        gbdt_max_depth = 4,
        gbdt_learning_rate = 0.1,
        gbdt_min_samples_leaf = 10,
        gbdt_seed = 42,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "allows configuring NonLinearAdditive GBDT hyperparameters cleanly"
    )]
    fn set_mechanism(
        &mut self,
        node: &str,
        mechanism: &str,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] gbdt_n_estimators: usize,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] gbdt_max_depth: usize,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] gbdt_learning_rate: f64,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] gbdt_min_samples_leaf: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] gbdt_seed: u64,
    ) -> PyResult<()> {
        let spec = parse_causal_mechanism_spec(
            mechanism,
            gbdt_n_estimators,
            gbdt_max_depth,
            gbdt_learning_rate,
            gbdt_min_samples_leaf,
            gbdt_seed,
        )?;
        self.inner.set_mechanism(node, spec).map_err(so_err_to_py)?;
        Ok(())
    }

    /// Fit all node structural mechanisms from observational matrix `data` and column names `columns`.
    fn fit(
        &mut self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        columns: Vec<String>,
    ) -> PyResult<()> {
        let dh = extract_design_2d_no_bool(data, "data")?;
        let dr = dh.as_mat_ref()?;
        py.detach(|| self.inner.fit(dr, &columns))
            .map_err(so_err_to_py)
    }

    /// Draw `n_samples` observational samples in topological node order `(n_samples, d)`.
    #[pyo3(signature = (n_samples, seed = 42))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_samples: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mat = py
            .detach(|| self.inner.sample(n_samples, seed))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Draw `n_samples` interventional samples under constant `do(node = value)` assignments.
    #[pyo3(signature = (interventions, n_samples, seed = 42))]
    fn intervene<'py>(
        &self,
        py: Python<'py>,
        interventions: &Bound<'py, PyDict>,
        #[pyo3(from_py_with = extract_usize_no_bool_py)] n_samples: usize,
        #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let ints = extract_interventions(interventions)?;
        let mat = py
            .detach(|| self.inner.intervene(&ints, n_samples, seed))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Compute an exact Pearl 3-step counterfactual (Abduction -> Action -> Prediction)
    /// for a single observed row under `interventions`, returned in topological node order.
    fn counterfactual<'py>(
        &self,
        py: Python<'py>,
        observed_row: &Bound<'py, PyAny>,
        columns: Vec<String>,
        interventions: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let row = extract_f64_vec_no_bool(observed_row, "observed_row")?;
        let ints = extract_interventions(interventions)?;
        let cf = py
            .detach(|| self.inner.counterfactual(&row, &columns, &ints))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, cf))
    }

    #[getter]
    fn nodes_topological(&self) -> Vec<String> {
        self.inner.nodes_topological().to_vec()
    }

    #[getter]
    fn is_fitted(&self) -> bool {
        self.inner.is_fitted()
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    fn __str__(&self) -> String {
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        self.inner.summary()
    }
}

const GCM_ATTRIBUTION_RESULT_KEYS: &[&str] = &[
    "method",
    "target",
    "attributions",
    "total_value",
    "baseline_value",
    "mechanism_p_values",
    "mechanism_q_values",
];

/// Frozen Shapley causal attribution handle returned by `DoWhy.gcm` attribution functions.
#[pyclass(
    frozen,
    mapping,
    name = "GcmAttributionResult",
    module = "statoxide.causal"
)]
struct PyGcmAttributionResult {
    inner: GcmAttributionResult,
}

#[pymethods]
impl PyGcmAttributionResult {
    #[getter]
    fn method(&self) -> &str {
        &self.inner.method
    }

    #[getter]
    fn target(&self) -> &str {
        &self.inner.target
    }

    #[getter]
    fn attributions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        btreemap_to_pydict(py, &self.inner.attributions)
    }

    #[getter]
    fn total_value(&self) -> f64 {
        self.inner.total_value
    }

    #[getter]
    fn baseline_value(&self) -> f64 {
        self.inner.baseline_value
    }

    #[getter]
    fn mechanism_p_values<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.mechanism_p_values {
            Some(m) => Ok(Some(btreemap_to_pydict(py, m)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn mechanism_q_values<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.mechanism_q_values {
            Some(m) => Ok(Some(btreemap_to_pydict(py, m)?)),
            None => Ok(None),
        }
    }

    fn summary(&self) -> String {
        self.inner.summary()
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
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        format!(
            "GcmAttributionResult(method={:?}, target={:?}, total_value={:.6})",
            self.inner.method, self.inner.target, self.inner.total_value
        )
    }
}

impl PyReadonlyMapping for PyGcmAttributionResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(GCM_ATTRIBUTION_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("method", &self.inner.method)?;
        out.set_item("target", &self.inner.target)?;
        out.set_item(
            "attributions",
            btreemap_to_pydict(py, &self.inner.attributions)?,
        )?;
        out.set_item("total_value", self.inner.total_value)?;
        out.set_item("baseline_value", self.inner.baseline_value)?;
        match &self.inner.mechanism_p_values {
            Some(m) => out.set_item("mechanism_p_values", btreemap_to_pydict(py, m)?)?,
            None => out.set_item("mechanism_p_values", py.None())?,
        }
        match &self.inner.mechanism_q_values {
            Some(m) => out.set_item("mechanism_q_values", btreemap_to_pydict(py, m)?)?,
            None => out.set_item("mechanism_q_values", py.None())?,
        }
        Ok(out)
    }
}

/// Attribute a single anomalous observation's target value via Budhathoki et al. (2022) IT Shapley.
#[pyfunction]
#[pyo3(signature = (
    scm,
    target,
    anomalous_row,
    columns,
    scorer = "median_cdf_quantile",
    n_background = 3000,
    n_permutations = 200,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full AnomalyAttributionConfig surface"
)]
fn attribute_anomalies(
    py: Python<'_>,
    scm: &PyStructuralCausalModel,
    target: &str,
    anomalous_row: &Bound<'_, PyAny>,
    columns: Vec<String>,
    scorer: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_background: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyGcmAttributionResult> {
    let row = extract_f64_vec_no_bool(anomalous_row, "anomalous_row")?;
    let cfg = AnomalyAttributionConfig {
        scorer: parse_anomaly_scorer(scorer)?,
        n_background,
        n_permutations,
        seed,
    };
    let scm_clone = scm.inner.clone();
    let target_owned = target.to_owned();
    let inner = py
        .detach(|| so_causal::attribute_anomalies(&scm_clone, &target_owned, &row, &columns, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGcmAttributionResult { inner })
}

/// Attribute a distributional shift between `scm_old` and `scm_new` via mechanism-swap Shapley.
#[pyfunction]
#[pyo3(signature = (
    scm_old,
    scm_new,
    target,
    metric = "mean_diff",
    n_samples = 2000,
    n_permutations = 200,
    fdr_alpha = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full DistributionChangeConfig surface"
)]
fn distribution_change_attribution(
    py: Python<'_>,
    scm_old: &PyStructuralCausalModel,
    scm_new: &PyStructuralCausalModel,
    target: &str,
    metric: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_samples: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_permutations: usize,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] fdr_alpha: Option<f64>,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyGcmAttributionResult> {
    let cfg = DistributionChangeConfig {
        metric: parse_distribution_change_metric(metric)?,
        n_samples,
        n_permutations,
        fdr_alpha,
        seed,
    };
    let old_clone = scm_old.inner.clone();
    let new_clone = scm_new.inner.clone();
    let target_owned = target.to_owned();
    let inner = py
        .detach(|| {
            so_causal::distribution_change_attribution(&old_clone, &new_clone, &target_owned, &cfg)
        })
        .map_err(so_err_to_py)?;
    Ok(PyGcmAttributionResult { inner })
}

/// Compute Janzing et al. (2020) Intrinsic Causal Influence decomposing `variance` or `entropy`.
#[pyfunction]
#[pyo3(signature = (
    scm,
    target,
    metric = "variance",
    n_base = 200,
    n_rand = 100,
    n_permutations = 200,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full IntrinsicInfluenceConfig surface"
)]
fn intrinsic_causal_influence(
    py: Python<'_>,
    scm: &PyStructuralCausalModel,
    target: &str,
    metric: &str,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_base: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_rand: usize,
    #[pyo3(from_py_with = extract_usize_no_bool_py)] n_permutations: usize,
    #[pyo3(from_py_with = extract_u64_no_bool_py)] seed: u64,
) -> PyResult<PyGcmAttributionResult> {
    let cfg = IntrinsicInfluenceConfig {
        metric: parse_intrinsic_metric(metric)?,
        n_base,
        n_rand,
        n_permutations,
        seed,
    };
    let scm_clone = scm.inner.clone();
    let target_owned = target.to_owned();
    let inner = py
        .detach(|| so_causal::intrinsic_causal_influence(&scm_clone, &target_owned, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGcmAttributionResult { inner })
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `causal` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "causal")?;

    // Classes
    sub.add_class::<PyCausalGraph>()?;
    sub.add_class::<PyLinearDml>()?;
    sub.add_class::<PySparseLinearDml>()?;
    sub.add_class::<PyNonParamDml>()?;
    sub.add_class::<PyCausalForestDml>()?;
    sub.add_class::<PyDrLearner>()?;
    sub.add_class::<PyCateModel>()?;
    sub.add_class::<PyPolicyTree>()?;
    // Wave B4 & C3 rich handles & SCM class
    sub.add_class::<PyPropensityResult>()?;
    sub.add_class::<PyDmlExtResult>()?;
    sub.add_class::<PyDmlAposResult>()?;
    sub.add_class::<PyDmlDidMultiResult>()?;
    sub.add_class::<PyOrthoIvResult>()?;
    sub.add_class::<PyDynamicDmlResult>()?;
    sub.add_class::<PyRScorerResult>()?;
    sub.add_class::<PyDiscoveryResult>()?;
    sub.add_class::<PyStructuralCausalModel>()?;
    sub.add_class::<PyGcmAttributionResult>()?;
    // Track 5C frozen rich result handles
    sub.add_class::<PyEValueResult>()?;
    sub.add_class::<PyCinelliHazlettResult>()?;
    sub.add_class::<PyBenchmarkConfounderResult>()?;
    sub.add_class::<PyRefutationResult>()?;
    sub.add_class::<PyCovariateBalanceResult>()?;
    sub.add_class::<PyOverlapMaskResult>()?;
    sub.add_class::<PyMatchingResult>()?;
    sub.add_class::<PyCausalEffectResult>()?;
    sub.add_class::<PyDmlResult>()?;
    sub.add_class::<PyMultiplierBootstrapResult>()?;
    sub.add_class::<PyDmlSensitivityResult>()?;
    sub.add_class::<PyBlpTestResult>()?;
    sub.add_class::<PyGatesTestResult>()?;
    sub.add_class::<PyUpliftRateResult>()?;
    sub.add_class::<PyCiTestResult>()?;

    // Refutation & sensitivity
    sub.add_function(wrap_pyfunction!(e_value, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cinelli_hazlett_sensitivity, &sub)?)?;
    sub.add_function(wrap_pyfunction!(benchmark_confounder, &sub)?)?;
    sub.add_function(wrap_pyfunction!(placebo_treatment_refuter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(random_common_cause_refuter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(data_subset_refuter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bootstrap_refuter, &sub)?)?;
    sub.add_function(wrap_pyfunction!(dummy_outcome_refuter, &sub)?)?;

    // Classical observational causal
    sub.add_function(wrap_pyfunction!(covariate_balance_smd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(crump_overlap_mask, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_matching, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ipw, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_aipw, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_tmle, &sub)?)?;

    // DoubleML
    sub.add_function(wrap_pyfunction!(fit_dml_plr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_pliv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_irm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_iivm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_did, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_did_cs, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_ssm, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_apo, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_apo_all, &sub)?)?;
    sub.add_function(wrap_pyfunction!(dml_apo_contrast, &sub)?)?;
    sub.add_function(wrap_pyfunction!(dml_sensitivity_bounds, &sub)?)?;
    sub.add_function(wrap_pyfunction!(multiplier_bootstrap, &sub)?)?;

    // Wave B4 Propensity & DoubleML+ / EconML+
    sub.add_function(wrap_pyfunction!(process_propensity, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_lplr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_plpr, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_pq, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_lpq, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_cvar, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_qte, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_apos, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dml_did_multi, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ortho_iv, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dynamic_dml, &sub)?)?;
    sub.add_function(wrap_pyfunction!(score_r_loss, &sub)?)?;

    // EconML CATE, heterogeneity tests & PolicyTree
    sub.add_function(wrap_pyfunction!(fit_linear_dml, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_sparse_linear_dml, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_nonparam_dml, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_causal_forest_dml, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_dr_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_s_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_t_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_x_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_r_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(blp_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(gates_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(uplift_qini_autoc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_policy_tree, &sub)?)?;

    // Wave C3 Causal Discovery & DoWhy.gcm
    sub.add_function(wrap_pyfunction!(ci_test, &sub)?)?;
    sub.add_function(wrap_pyfunction!(discover_pc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(discover_fci, &sub)?)?;
    sub.add_function(wrap_pyfunction!(discover_ges, &sub)?)?;
    sub.add_function(wrap_pyfunction!(discover_direct_lingam, &sub)?)?;
    sub.add_function(wrap_pyfunction!(discover_dagma, &sub)?)?;
    sub.add_function(wrap_pyfunction!(varsortability, &sub)?)?;
    sub.add_function(wrap_pyfunction!(structural_hamming_distance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(skeleton_f1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(orientation_f1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(attribute_anomalies, &sub)?)?;
    sub.add_function(wrap_pyfunction!(distribution_change_attribution, &sub)?)?;
    sub.add_function(wrap_pyfunction!(intrinsic_causal_influence, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.causal", &sub)?;
    Ok(())
}
