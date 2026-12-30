//! Python bindings (`statoxide.learners`) for `so-learners`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`) and fitted
//! `#[pyclass]` predictor handles for exact CART Decision Trees, Breiman & Honest
//! Random Forests, 256-bin Histogram GBDT, and Generalized Random Forests
//! (Regression, Quantile, Causal CATE, and Instrumental Variable LATE forests).

use numpy::{PyArray1, PyArray2, PyArray3, PyArray4, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyIterator, PyList, PyString};
use so_learners::{
    DecisionTreeClassifier, DecisionTreeRegressor, ElasticNetLearner, FittedElasticNet,
    FittedPenalizedLogit, FittedRidge, FittedSplineGamClassifier, FittedSplineGamRegressor,
    ForestConfig, GbdtConfig, GbdtLoss, GrfCausalForest, GrfConfig, GrfIvForest, GrfPrediction,
    GrfQuantileForest, GrfRegressionForest, HistGbdtClassifier, HistGbdtRegressor,
    HistGbdtSurvival, InterventionalTreeShapExplainer, IsotonicCalibrator, IsotonicConfig,
    IsotonicDirection, IsotonicOutOfBounds, IsotonicRegression, PenalizedLogitLearner,
    ProbPredictor, RandomForestClassifier, RandomForestRegressor, RidgeLearner, SplineBasisKind,
    SplineGamLearner, SurvivalAftDist, SurvivalGbdtConfig, SurvivalGbdtLoss, SurvivalTieMethod,
    TreeConfig, TreeCriterion, TreeNode, TreeShapAlgorithm, TreeShapExplainer,
    TreeShapInteractions, TreeShapValues,
};
use so_reg::RidgeCvCriterion;

use crate::causal::parse_regressor_opt;
use crate::numpy_bridge::{
    Array1F64, extract_bool_vec, extract_design_2d, extract_i64_vec, mat_to_pyarray2,
    vec_f64_to_pyarray1, vec_i64_to_pyarray1, vec_usize_to_pyarray1,
};
use crate::result_common::{
    PyReadonlyMapping, extract_design_2d_no_bool, extract_f64_no_bool_py, extract_f64_vec_no_bool,
    extract_opt_f64_no_bool_py, extract_usize_vec_no_bool, mapping_contains, mapping_get,
    mapping_getitem, mapping_items, mapping_iter, mapping_keys, mapping_len, mapping_values,
    reject_bool_sequence,
};
use crate::{conf_ints_to_pylist, so_err_to_py};

// ============================================================================
// Parsing & marshaling helpers
// ============================================================================

fn parse_cls_tree_criterion(name: &str) -> PyResult<TreeCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "gini" => Ok(TreeCriterion::Gini),
        "entropy" | "log_loss" | "logloss" => Ok(TreeCriterion::Entropy),
        other => Err(PyValueError::new_err(format!(
            "invalid classification tree criterion `{other}` (expected 'gini' or 'entropy')"
        ))),
    }
}

fn parse_ridge_cv_criterion(name: &str) -> PyResult<RidgeCvCriterion> {
    match name.to_ascii_lowercase().as_str() {
        "gcv" => Ok(RidgeCvCriterion::Gcv),
        "loocv" | "loo" => Ok(RidgeCvCriterion::Loocv),
        other => Err(PyValueError::new_err(format!(
            "invalid ridge criterion `{other}` (expected 'gcv' or 'loocv')"
        ))),
    }
}

fn parse_spline_basis_kind(name: &str) -> PyResult<SplineBasisKind> {
    match name.to_ascii_lowercase().as_str() {
        "bspline" | "b_spline" | "b-spline" | "bs" => Ok(SplineBasisKind::BSpline),
        "natural" | "natural_spline" | "natural-spline" | "ns" => {
            Ok(SplineBasisKind::NaturalSpline)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid spline basis_kind `{other}` (expected 'bspline' or 'natural')"
        ))),
    }
}

fn spline_basis_kind_label(kind: SplineBasisKind) -> &'static str {
    match kind {
        SplineBasisKind::BSpline => "bspline",
        SplineBasisKind::NaturalSpline => "natural",
    }
}

fn parse_gbdt_reg_loss(
    name: &str,
    huber_delta: f64,
    quantile_alpha: f64,
    tweedie_variance_power: f64,
    quantiles: Option<&Bound<'_, PyAny>>,
) -> PyResult<GbdtLoss> {
    match name.to_ascii_lowercase().as_str() {
        "l2" | "squared" | "mse" | "ls" => Ok(GbdtLoss::Squared),
        "huber" => Ok(GbdtLoss::Huber { delta: huber_delta }),
        "quantile" | "pinball" => Ok(GbdtLoss::Quantile {
            tau: quantile_alpha,
        }),
        "poisson" => Ok(GbdtLoss::Poisson),
        "tweedie" => Ok(GbdtLoss::Tweedie {
            variance_power: tweedie_variance_power,
        }),
        "gamma" => Ok(GbdtLoss::Gamma),
        "l1" | "mae" | "lad" => Ok(GbdtLoss::L1),
        "mape" => Ok(GbdtLoss::Mape),
        "multi_quantile" | "multiquantile" | "multi-quantile" => {
            let Some(q_obj) = quantiles.filter(|o| !o.is_none()) else {
                return Err(PyValueError::new_err(
                    "loss='multi_quantile' requires `quantiles` (non-empty strictly ascending sequence in (0, 1))",
                ));
            };
            let alphas = extract_f64_vec_no_bool(q_obj, "quantiles")?;
            Ok(GbdtLoss::MultiQuantile { alphas })
        }
        "normal_nll" | "normalnll" | "normal-nll" | "gaussian_nll" => Ok(GbdtLoss::NormalNll),
        other => Err(PyValueError::new_err(format!(
            "invalid HistGbdtRegressor loss `{other}` (expected 'l2'/'squared', 'huber', 'quantile', 'poisson', 'tweedie', 'gamma', 'l1'/'mae', 'mape', 'multi_quantile', or 'normal_nll')"
        ))),
    }
}

fn parse_gbdt_cls_loss(name: &str, n_classes: Option<usize>, y: &[f64]) -> PyResult<GbdtLoss> {
    match name.to_ascii_lowercase().as_str() {
        "logloss" | "log_loss" | "binary" | "binary_logloss" => match n_classes {
            None | Some(2) => Ok(GbdtLoss::LogLoss),
            Some(k) if k >= 3 => Ok(GbdtLoss::MulticlassSoftmax { n_classes: k }),
            Some(k) => Err(PyValueError::new_err(format!(
                "n_classes must be 2 for binary logloss or >= 3 for multiclass, got {k}"
            ))),
        },
        "multiclass" | "softmax" | "multiclass_softmax" | "multiclass-softmax" => {
            let k = match n_classes {
                Some(k) => k,
                None => {
                    let mut max_cls = 0.0_f64;
                    for &v in y {
                        if v.is_finite() && v > max_cls {
                            max_cls = v;
                        }
                    }
                    (max_cls as usize).saturating_add(1)
                }
            };
            Ok(GbdtLoss::MulticlassSoftmax { n_classes: k })
        }
        other => Err(PyValueError::new_err(format!(
            "invalid HistGbdtClassifier loss `{other}` (expected 'logloss' or 'multiclass'/'softmax')"
        ))),
    }
}

fn parse_survival_tie_method(name: &str) -> PyResult<SurvivalTieMethod> {
    match name.to_ascii_lowercase().as_str() {
        "efron" => Ok(SurvivalTieMethod::Efron),
        "breslow" => Ok(SurvivalTieMethod::Breslow),
        other => Err(PyValueError::new_err(format!(
            "invalid tie_method `{other}` (expected 'efron' or 'breslow')"
        ))),
    }
}

fn parse_survival_aft_dist(name: &str) -> PyResult<SurvivalAftDist> {
    match name.to_ascii_lowercase().as_str() {
        "normal" | "lognormal" | "gaussian" => Ok(SurvivalAftDist::Normal),
        "logistic" | "loglogistic" => Ok(SurvivalAftDist::Logistic),
        "extreme" | "weibull" | "gumbel" => Ok(SurvivalAftDist::Extreme),
        other => Err(PyValueError::new_err(format!(
            "invalid survival AFT dist `{other}` (expected 'normal', 'logistic', or 'extreme')"
        ))),
    }
}

fn survival_loss_label(loss: SurvivalGbdtLoss) -> &'static str {
    match loss {
        SurvivalGbdtLoss::Cox {
            tie_method: SurvivalTieMethod::Efron,
        } => "cox_efron",
        SurvivalGbdtLoss::Cox {
            tie_method: SurvivalTieMethod::Breslow,
        } => "cox_breslow",
        SurvivalGbdtLoss::Aft {
            dist: SurvivalAftDist::Normal,
            ..
        } => "aft_normal",
        SurvivalGbdtLoss::Aft {
            dist: SurvivalAftDist::Logistic,
            ..
        } => "aft_logistic",
        SurvivalGbdtLoss::Aft {
            dist: SurvivalAftDist::Extreme,
            ..
        } => "aft_extreme",
    }
}

fn parse_tree_shap_algorithm(name: &str) -> PyResult<TreeShapAlgorithm> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(TreeShapAlgorithm::Auto),
        "linear" => Ok(TreeShapAlgorithm::Linear),
        "path_dependent" | "path-dependent" | "tree_path_dependent" => {
            Ok(TreeShapAlgorithm::PathDependent)
        }
        other => Err(PyValueError::new_err(format!(
            "invalid TreeSHAP algorithm `{other}` (expected 'auto', 'linear', or 'path_dependent')"
        ))),
    }
}

fn tree_shap_algorithm_label(alg: TreeShapAlgorithm) -> &'static str {
    match alg {
        TreeShapAlgorithm::Auto => "auto",
        TreeShapAlgorithm::Linear => "linear",
        TreeShapAlgorithm::PathDependent => "path_dependent",
    }
}

fn extract_categorical_features(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<usize>>> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    Ok(Some(extract_usize_vec_no_bool(
        val,
        "categorical_features",
    )?))
}

fn extract_interaction_constraints(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<Vec<usize>>>> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    reject_bool_sequence(val, "interaction_constraints")?;
    if val.is_instance_of::<PyString>() || val.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "`interaction_constraints` must be a sequence of feature-index sequences, not str/bytes",
        ));
    }
    let iter = val.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "`interaction_constraints` must be a sequence of feature-index sequences",
        )
    })?;
    let mut groups = Vec::new();
    for item in iter {
        let group = item?;
        groups.push(extract_usize_vec_no_bool(
            &group,
            "interaction_constraints group",
        )?);
    }
    Ok(Some(groups))
}

fn expected_value_to_py<'py>(py: Python<'py>, base_values: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    if base_values.len() == 1 {
        Ok(base_values[0].into_pyobject(py)?.into_any())
    } else {
        Ok(PyArray1::from_slice(py, base_values).into_any())
    }
}

fn extract_monotone_cst(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<i8>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    let raw = extract_i64_vec(val)?;
    let mut out = Vec::with_capacity(raw.len());
    for (idx, v) in raw.into_iter().enumerate() {
        if !(-1..=1).contains(&v) {
            return Err(PyValueError::new_err(format!(
                "monotone_cst[{idx}] must be -1, 0, or +1, got {v}"
            )));
        }
        out.push(v as i8);
    }
    Ok(Some(out))
}

fn tree_nodes_to_pylist<'py>(py: Python<'py>, nodes: &[TreeNode]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for node in nodes {
        let d = PyDict::new(py);
        d.set_item("feature", node.feature)?;
        d.set_item("threshold", node.threshold)?;
        d.set_item("left", node.left)?;
        d.set_item("right", node.right)?;
        d.set_item("value", node.value)?;
        d.set_item("impurity", node.impurity)?;
        d.set_item("n_weighted", node.n_weighted)?;
        d.set_item("n_samples", node.n_samples)?;
        d.set_item("is_leaf", node.is_leaf())?;
        list.append(d)?;
    }
    Ok(list)
}

fn grf_prediction_to_dict<'py>(
    py: Python<'py>,
    pred: GrfPrediction,
) -> PyResult<Bound<'py, PyDict>> {
    let ci_lower: Vec<f64> = pred.conf_int.iter().map(|c| c.lower).collect();
    let ci_upper: Vec<f64> = pred.conf_int.iter().map(|c| c.upper).collect();
    let conf_int_list = conf_ints_to_pylist(py, &pred.conf_int)?;
    let out = PyDict::new(py);
    out.set_item("predictions", vec_f64_to_pyarray1(py, pred.estimates))?;
    out.set_item("std_errors", vec_f64_to_pyarray1(py, pred.std_errors))?;
    out.set_item("ci_lower", vec_f64_to_pyarray1(py, ci_lower))?;
    out.set_item("ci_upper", vec_f64_to_pyarray1(py, ci_upper))?;
    out.set_item("conf_int", conf_int_list)?;
    Ok(out)
}

#[allow(
    clippy::too_many_arguments,
    reason = "maps all GrfConfig fields cleanly from Python kwargs"
)]
fn build_grf_config(
    n_trees: usize,
    sample_fraction: f64,
    honesty: bool,
    honesty_fraction: f64,
    min_node_size: usize,
    max_depth: Option<usize>,
    mtry: Option<usize>,
    alpha_imbalance: f64,
    num_groups: usize,
    seed: u64,
) -> GrfConfig {
    GrfConfig {
        n_trees,
        sample_fraction,
        honesty,
        honesty_fraction,
        min_node_size,
        max_depth: max_depth.unwrap_or(12),
        mtry,
        alpha_imbalance,
        num_groups,
        seed,
    }
}

fn subtract_equal_len(name: &str, lhs: &[f64], rhs: &[f64]) -> PyResult<Vec<f64>> {
    if lhs.len() != rhs.len() {
        return Err(PyValueError::new_err(format!(
            "length mismatch for `{name}`: expected {}, got {}",
            lhs.len(),
            rhs.len()
        )));
    }
    Ok(lhs.iter().zip(rhs.iter()).map(|(&a, &b)| a - b).collect())
}

// ============================================================================
// 1. CART Decision Trees (Regressor & Classifier)
// ============================================================================

/// Fitted exact CART regression tree (`so_learners::DecisionTreeRegressor`).
#[pyclass(frozen, name = "DecisionTreeRegressor", module = "statoxide.learners")]
struct PyTreeRegressor {
    inner: DecisionTreeRegressor,
}

#[pymethods]
impl PyTreeRegressor {
    /// Predict continuous outcomes for every row of `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Return the terminal leaf node index reached by each row of `x_new`.
    fn apply_leaf_ids<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let ids = py
            .detach(|| self.inner.apply_leaf_ids(xr))
            .map_err(so_err_to_py)?;
        vec_usize_to_pyarray1(py, ids)
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.nodes().len()
    }

    #[getter]
    fn depth(&self) -> usize {
        self.inner.depth()
    }

    #[getter]
    fn n_leaves(&self) -> usize {
        self.inner.n_leaves()
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.feature_importances())
    }

    /// Serialize fitted tree structure and summary statistics into a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_nodes", self.inner.nodes().len())?;
        out.set_item("depth", self.inner.depth())?;
        out.set_item("n_leaves", self.inner.n_leaves())?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        out.set_item("nodes", tree_nodes_to_pylist(py, self.inner.nodes())?)?;
        Ok(out)
    }
}

/// Fit an exact weighted CART regression tree.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    max_depth = None,
    min_samples_leaf = 5,
    min_samples_split = 2,
    max_features = None,
    min_impurity_decrease = 0.0,
    honest_split_fraction = None,
    weights = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DecisionTreeRegressor TreeConfig hyperparameters"
)]
fn fit_decision_tree_regressor(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    min_samples_split: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    honest_split_fraction: Option<f64>,
    weights: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyTreeRegressor> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = TreeConfig {
        criterion: TreeCriterion::Mse,
        max_depth: max_depth.unwrap_or(32),
        min_samples_split,
        min_samples_leaf,
        max_features,
        min_impurity_decrease,
        honest_split_fraction,
    };
    let inner = py
        .detach(|| DecisionTreeRegressor::fit(xr, ys, ws, &cfg, seed))
        .map_err(so_err_to_py)?;
    Ok(PyTreeRegressor { inner })
}

/// Fitted exact CART binary classification tree (`so_learners::DecisionTreeClassifier`).
#[pyclass(frozen, name = "DecisionTreeClassifier", module = "statoxide.learners")]
struct PyTreeClassifier {
    inner: DecisionTreeClassifier,
}

#[pymethods]
impl PyTreeClassifier {
    /// Predict positive-class probabilities clipped to `[1e-12, 1 - 1e-12]`.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let probs = py
            .detach(|| self.inner.predict_proba(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    /// Predict binary class labels (`0` or `1`) by thresholding `predict_proba` at `threshold`.
    #[pyo3(signature = (x_new, threshold = 0.5))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        threshold: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let classes = py
            .detach(|| self.inner.predict_class(xr, threshold))
            .map_err(so_err_to_py)?;
        let as_i64: Vec<i64> = classes.into_iter().map(i64::from).collect();
        Ok(vec_i64_to_pyarray1(py, as_i64))
    }

    /// Return the terminal leaf node index reached by each row of `x_new`.
    fn apply_leaf_ids<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let ids = py
            .detach(|| self.inner.apply_leaf_ids(xr))
            .map_err(so_err_to_py)?;
        vec_usize_to_pyarray1(py, ids)
    }

    #[getter]
    fn n_nodes(&self) -> usize {
        self.inner.nodes().len()
    }

    #[getter]
    fn depth(&self) -> usize {
        self.inner.depth()
    }

    #[getter]
    fn n_leaves(&self) -> usize {
        self.inner.n_leaves()
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.feature_importances())
    }

    /// Serialize fitted tree structure and summary statistics into a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_nodes", self.inner.nodes().len())?;
        out.set_item("depth", self.inner.depth())?;
        out.set_item("n_leaves", self.inner.n_leaves())?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        out.set_item("nodes", tree_nodes_to_pylist(py, self.inner.nodes())?)?;
        Ok(out)
    }
}

/// Fit an exact weighted CART binary classification tree (`gini` or `entropy`).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    criterion = "gini",
    max_depth = None,
    min_samples_leaf = 5,
    min_samples_split = 2,
    max_features = None,
    min_impurity_decrease = 0.0,
    honest_split_fraction = None,
    weights = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches DecisionTreeClassifier TreeConfig hyperparameters"
)]
fn fit_decision_tree_classifier(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    criterion: &str,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    min_samples_split: usize,
    max_features: Option<usize>,
    min_impurity_decrease: f64,
    honest_split_fraction: Option<f64>,
    weights: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyTreeClassifier> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = TreeConfig {
        criterion: parse_cls_tree_criterion(criterion)?,
        max_depth: max_depth.unwrap_or(32),
        min_samples_split,
        min_samples_leaf,
        max_features,
        min_impurity_decrease,
        honest_split_fraction,
    };
    let inner = py
        .detach(|| DecisionTreeClassifier::fit(xr, ys, ws, &cfg, seed))
        .map_err(so_err_to_py)?;
    Ok(PyTreeClassifier { inner })
}

// ============================================================================
// 2. Random Forests (Breiman Bagged & Athey-Imbens Honest)
// ============================================================================

/// Fitted deterministic Rayon-parallel Random Forest Regressor (`so_learners::RandomForestRegressor`).
#[pyclass(frozen, name = "RandomForestRegressor", module = "statoxide.learners")]
struct PyRandomForestRegressor {
    inner: RandomForestRegressor,
}

#[pymethods]
impl PyRandomForestRegressor {
    /// Predict continuous outcomes by averaging across all trees in the forest.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Compute dense normalized observation weights `alpha_i(x)` of shape `(n_queries, n_train)`.
    fn forest_weights<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.forest_weights(xr).map(|w| w.to_dense()))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn oob_predictions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.oob_predictions())
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.feature_importances())
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
    }

    /// Return fitted forest summary metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let cfg = self.inner.config();
        let out = PyDict::new(py);
        out.set_item("n_trees", self.inner.n_trees())?;
        out.set_item("honesty", cfg.honesty)?;
        out.set_item("sample_fraction", cfg.sample_fraction)?;
        out.set_item(
            "oob_predictions",
            PyArray1::from_slice(py, self.inner.oob_predictions()),
        )?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        Ok(out)
    }
}

/// Fit a deterministic Breiman or Athey-Imbens Honest Random Forest Regressor.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    n_trees = 100,
    max_depth = None,
    min_samples_leaf = 5,
    max_features = None,
    honesty = true,
    sample_fraction = 0.5,
    seed = 42,
    min_samples_split = 2,
    honesty_fraction = 0.5,
    weights = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RandomForestRegressor ForestConfig hyperparameters"
)]
fn fit_random_forest_regressor(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    n_trees: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    honesty: bool,
    sample_fraction: f64,
    seed: u64,
    min_samples_split: usize,
    honesty_fraction: f64,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRandomForestRegressor> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = ForestConfig {
        n_trees,
        max_depth: max_depth.unwrap_or(16),
        min_samples_split,
        min_samples_leaf,
        max_features,
        sample_fraction,
        honesty,
        honesty_fraction,
        criterion: TreeCriterion::Mse,
        seed,
    };
    let inner = py
        .detach(|| RandomForestRegressor::fit(xr, ys, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRandomForestRegressor { inner })
}

/// Fitted deterministic Rayon-parallel Random Forest Binary Classifier (`so_learners::RandomForestClassifier`).
#[pyclass(frozen, name = "RandomForestClassifier", module = "statoxide.learners")]
struct PyRandomForestClassifier {
    inner: RandomForestClassifier,
}

#[pymethods]
impl PyRandomForestClassifier {
    /// Predict positive-class probabilities clipped to `[1e-12, 1 - 1e-12]`.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let probs = py
            .detach(|| self.inner.predict_proba(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    /// Predict binary class labels (`0` or `1`) by thresholding `predict_proba` at `threshold`.
    #[pyo3(signature = (x_new, threshold = 0.5))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        threshold: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let classes = py
            .detach(|| self.inner.predict_class(xr, threshold))
            .map_err(so_err_to_py)?;
        let as_i64: Vec<i64> = classes.into_iter().map(i64::from).collect();
        Ok(vec_i64_to_pyarray1(py, as_i64))
    }

    /// Compute dense normalized observation weights `alpha_i(x)` of shape `(n_queries, n_train)`.
    fn forest_weights<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.forest_weights(xr).map(|w| w.to_dense()))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn oob_predictions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.oob_predictions())
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.feature_importances())
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
    }

    /// Return fitted classifier summary metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let cfg = self.inner.config();
        let out = PyDict::new(py);
        out.set_item("n_trees", self.inner.n_trees())?;
        out.set_item("honesty", cfg.honesty)?;
        out.set_item("sample_fraction", cfg.sample_fraction)?;
        out.set_item(
            "oob_predictions",
            PyArray1::from_slice(py, self.inner.oob_predictions()),
        )?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        Ok(out)
    }
}

/// Fit a deterministic Breiman or Athey-Imbens Honest Random Forest Binary Classifier.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    n_trees = 100,
    criterion = "gini",
    max_depth = None,
    min_samples_leaf = 5,
    max_features = None,
    honesty = true,
    sample_fraction = 0.5,
    seed = 42,
    min_samples_split = 2,
    honesty_fraction = 0.5,
    weights = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RandomForestClassifier ForestConfig hyperparameters"
)]
fn fit_random_forest_classifier(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    n_trees: usize,
    criterion: &str,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    max_features: Option<usize>,
    honesty: bool,
    sample_fraction: f64,
    seed: u64,
    min_samples_split: usize,
    honesty_fraction: f64,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRandomForestClassifier> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = ForestConfig {
        n_trees,
        max_depth: max_depth.unwrap_or(16),
        min_samples_split,
        min_samples_leaf,
        max_features,
        sample_fraction,
        honesty,
        honesty_fraction,
        criterion: parse_cls_tree_criterion(criterion)?,
        seed,
    };
    let inner = py
        .detach(|| RandomForestClassifier::fit(xr, ys, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyRandomForestClassifier { inner })
}

// ============================================================================
// 3. Pure-Rust 256-Bin Histogram GBDT (Regressor & Classifier)
// ============================================================================

/// Fitted 256-bin Histogram GBDT Regressor (`so_learners::HistGbdtRegressor`).
#[pyclass(
    frozen,
    mapping,
    name = "HistGbdtRegressor",
    module = "statoxide.learners"
)]
struct PyHistGbdtRegressor {
    inner: HistGbdtRegressor,
}

#[pymethods]
impl PyHistGbdtRegressor {
    /// Predict continuous outcomes for every row of `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Predict raw scalar margins (e.g. `ln(mu)` for log-link GLMs) for every row of `x_new`.
    fn predict_raw<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py
            .detach(|| self.inner.predict_raw(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Predict `(n, K)` multi-output responses (e.g. `multi_quantile` or `normal_nll`).
    fn predict_multi<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.predict_multi(xr))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Predict `(n, K)` raw multi-output margins.
    fn predict_multi_raw<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.predict_multi_raw(xr))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Warm-start boosting for `additional_rounds` extra iterations reusing fitted bin mappers.
    #[pyo3(signature = (x, y, additional_rounds, weights = None))]
    fn fit_continue(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        additional_rounds: usize,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let xh = extract_design_2d(x)?;
        let yh = Array1F64::extract(y)?;
        let wh = match weights {
            Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
            _ => None,
        };
        let xr = xh.as_mat_ref()?;
        let ys = yh.as_slice()?;
        let ws = match &wh {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        let inner = py
            .detach(|| self.inner.fit_continue(xr, ys, ws, additional_rounds))
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }

    #[getter]
    fn best_iteration(&self) -> usize {
        self.inner.best_iteration()
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.feature_importances())
    }

    /// Return fitted GBDT regressor summary metadata as a Python dict.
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
}

impl PyReadonlyMapping for PyHistGbdtRegressor {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_trees", self.inner.n_trees())?;
        out.set_item("n_features", self.inner.n_features())?;
        out.set_item("num_outputs", self.inner.num_outputs())?;
        out.set_item("best_iteration", self.inner.best_iteration())?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        Ok(out)
    }
}

/// Fit a pure-Rust 256-bin leaf-wise Histogram GBDT Regressor (`l2`, `huber`, `quantile`,
/// `poisson`, `tweedie`, `gamma`, `l1`, `mape`, `multi_quantile`, or `normal_nll`).
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    n_estimators = 100,
    learning_rate = 0.1,
    max_leaves = 31,
    max_depth = None,
    min_samples_leaf = 20,
    l2_reg = 1.0,
    loss = "l2",
    quantile_alpha = 0.5,
    monotone_cst = None,
    subsample = 1.0,
    colsample = 1.0,
    seed = 42,
    huber_delta = 1.0,
    l1_reg = 0.0,
    min_child_weight = 1e-3,
    min_split_gain = 0.0,
    max_bins = 255,
    early_stopping_rounds = None,
    validation_fraction = 0.1,
    weights = None,
    tweedie_variance_power = 1.5,
    quantiles = None,
    categorical_features = None,
    cat_smooth = 10.0,
    cat_l2 = 10.0,
    allow_nan_features = false,
    interaction_constraints = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full HistGbdtRegressor GbdtConfig hyperparameter surface"
)]
fn fit_hist_gbdt_regressor(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    n_estimators: usize,
    learning_rate: f64,
    max_leaves: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2_reg: f64,
    loss: &str,
    quantile_alpha: f64,
    monotone_cst: Option<&Bound<'_, PyAny>>,
    subsample: f64,
    colsample: f64,
    seed: u64,
    huber_delta: f64,
    l1_reg: f64,
    min_child_weight: f64,
    min_split_gain: f64,
    max_bins: usize,
    early_stopping_rounds: Option<usize>,
    validation_fraction: f64,
    weights: Option<&Bound<'_, PyAny>>,
    tweedie_variance_power: f64,
    quantiles: Option<&Bound<'_, PyAny>>,
    categorical_features: Option<&Bound<'_, PyAny>>,
    cat_smooth: f64,
    cat_l2: f64,
    allow_nan_features: bool,
    interaction_constraints: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHistGbdtRegressor> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
        _ => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = GbdtConfig {
        loss: parse_gbdt_reg_loss(
            loss,
            huber_delta,
            quantile_alpha,
            tweedie_variance_power,
            quantiles,
        )?,
        n_estimators,
        learning_rate,
        max_depth: max_depth.unwrap_or(32),
        max_leaves,
        min_child_samples: min_samples_leaf,
        min_child_weight,
        reg_lambda: l2_reg,
        reg_alpha: l1_reg,
        min_split_gain,
        max_bins,
        colsample_bytree: colsample,
        subsample,
        monotone_constraints: extract_monotone_cst(monotone_cst)?,
        early_stopping_rounds,
        validation_fraction,
        seed,
        categorical_features: extract_categorical_features(categorical_features)?,
        cat_smooth,
        cat_l2,
        allow_nan_features,
        interaction_constraints: extract_interaction_constraints(interaction_constraints)?,
    };
    let inner = py
        .detach(|| HistGbdtRegressor::fit(xr, ys, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHistGbdtRegressor { inner })
}

/// Fitted 256-bin Histogram GBDT Binary or Multiclass Classifier (`so_learners::HistGbdtClassifier`).
#[pyclass(
    frozen,
    mapping,
    name = "HistGbdtClassifier",
    module = "statoxide.learners"
)]
struct PyHistGbdtClassifier {
    inner: HistGbdtClassifier,
}

#[pymethods]
impl PyHistGbdtClassifier {
    /// Predict positive-class probabilities clipped to `[1e-12, 1 - 1e-12]` (binary only).
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let probs = py
            .detach(|| self.inner.predict_proba(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    /// Predict raw binary log-odds margin scores (binary only).
    fn predict_raw<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let raw = py
            .detach(|| self.inner.predict_raw(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, raw))
    }

    /// Predict `(n, n_classes)` class probability matrix (`[1-p, p]` for binary, softmax for multiclass).
    fn predict_proba_matrix<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.predict_proba_matrix(xr))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Predict `(n, K)` raw margin matrix (`(n, 1)` for binary, `(n, n_classes)` for multiclass).
    fn predict_raw_matrix<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.predict_raw_matrix(xr))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Predict argmax class indices `0..n_classes` (ties broken to smallest class index).
    fn predict_multiclass<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let classes = py
            .detach(|| self.inner.predict_multiclass(xr))
            .map_err(so_err_to_py)?;
        vec_usize_to_pyarray1(py, classes)
    }

    /// Predict class labels (binary thresholded at `threshold`, or multiclass argmax when `n_classes >= 3`).
    #[pyo3(signature = (x_new, threshold = 0.5))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        threshold: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        if self.inner.n_classes() >= 3 {
            let classes = py
                .detach(|| self.inner.predict_multiclass(xr))
                .map_err(so_err_to_py)?;
            return vec_usize_to_pyarray1(py, classes);
        }
        let classes = py
            .detach(|| self.inner.predict_class(xr, threshold))
            .map_err(so_err_to_py)?;
        let as_i64: Vec<i64> = classes.into_iter().map(i64::from).collect();
        Ok(vec_i64_to_pyarray1(py, as_i64))
    }

    /// Warm-start boosting for `additional_rounds` extra iterations reusing fitted bin mappers.
    #[pyo3(signature = (x, y, additional_rounds, weights = None))]
    fn fit_continue(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        additional_rounds: usize,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let xh = extract_design_2d(x)?;
        let yh = Array1F64::extract(y)?;
        let wh = match weights {
            Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
            _ => None,
        };
        let xr = xh.as_mat_ref()?;
        let ys = yh.as_slice()?;
        let ws = match &wh {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        let inner = py
            .detach(|| self.inner.fit_continue(xr, ys, ws, additional_rounds))
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
    }

    #[getter]
    fn n_classes(&self) -> usize {
        self.inner.n_classes()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn best_iteration(&self) -> usize {
        self.inner.best_iteration()
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.feature_importances())
    }

    /// Return fitted GBDT classifier summary metadata as a Python dict.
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
}

impl PyReadonlyMapping for PyHistGbdtClassifier {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_trees", self.inner.n_trees())?;
        out.set_item("n_classes", self.inner.n_classes())?;
        out.set_item("n_features", self.inner.n_features())?;
        out.set_item("best_iteration", self.inner.best_iteration())?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        Ok(out)
    }
}

/// Fit a pure-Rust 256-bin leaf-wise Histogram GBDT Binary (`logloss`) or Multiclass (`multiclass`) Classifier.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    n_estimators = 100,
    learning_rate = 0.1,
    max_leaves = 31,
    max_depth = None,
    min_samples_leaf = 20,
    l2_reg = 1.0,
    monotone_cst = None,
    subsample = 1.0,
    colsample = 1.0,
    seed = 42,
    l1_reg = 0.0,
    min_child_weight = 1e-3,
    min_split_gain = 0.0,
    max_bins = 255,
    early_stopping_rounds = None,
    validation_fraction = 0.1,
    weights = None,
    loss = "logloss",
    n_classes = None,
    categorical_features = None,
    cat_smooth = 10.0,
    cat_l2 = 10.0,
    allow_nan_features = false,
    interaction_constraints = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full HistGbdtClassifier GbdtConfig hyperparameter surface"
)]
fn fit_hist_gbdt_classifier(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    n_estimators: usize,
    learning_rate: f64,
    max_leaves: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2_reg: f64,
    monotone_cst: Option<&Bound<'_, PyAny>>,
    subsample: f64,
    colsample: f64,
    seed: u64,
    l1_reg: f64,
    min_child_weight: f64,
    min_split_gain: f64,
    max_bins: usize,
    early_stopping_rounds: Option<usize>,
    validation_fraction: f64,
    weights: Option<&Bound<'_, PyAny>>,
    loss: &str,
    n_classes: Option<usize>,
    categorical_features: Option<&Bound<'_, PyAny>>,
    cat_smooth: f64,
    cat_l2: f64,
    allow_nan_features: bool,
    interaction_constraints: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyHistGbdtClassifier> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
        _ => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = GbdtConfig {
        loss: parse_gbdt_cls_loss(loss, n_classes, ys)?,
        n_estimators,
        learning_rate,
        max_depth: max_depth.unwrap_or(32),
        max_leaves,
        min_child_samples: min_samples_leaf,
        min_child_weight,
        reg_lambda: l2_reg,
        reg_alpha: l1_reg,
        min_split_gain,
        max_bins,
        colsample_bytree: colsample,
        subsample,
        monotone_constraints: extract_monotone_cst(monotone_cst)?,
        early_stopping_rounds,
        validation_fraction,
        seed,
        categorical_features: extract_categorical_features(categorical_features)?,
        cat_smooth,
        cat_l2,
        allow_nan_features,
        interaction_constraints: extract_interaction_constraints(interaction_constraints)?,
    };
    let inner = py
        .detach(|| HistGbdtClassifier::fit(xr, ys, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHistGbdtClassifier { inner })
}

// ============================================================================
// 3b. Survival Histogram GBDT (`SurvivalCox` & `SurvivalAft`)
// ============================================================================

/// Fitted Survival Histogram GBDT (`so_learners::HistGbdtSurvival`) supporting Cox partial
/// likelihood (Efron/Breslow) and interval-censored AFT (`normal`/`logistic`/`extreme`).
#[pyclass(
    frozen,
    mapping,
    name = "HistGbdtSurvival",
    module = "statoxide.learners"
)]
struct PyHistGbdtSurvival {
    inner: HistGbdtSurvival,
}

#[pymethods]
impl PyHistGbdtSurvival {
    /// Predict survival response (Cox log-hazard; AFT `exp(mu)` time scale).
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Predict raw additive margin (Cox log-hazard; AFT log-time `mu`).
    fn predict_raw<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py
            .detach(|| self.inner.predict_raw(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Predict risk score (higher = higher hazard/earlier event: `+eta` for Cox, `-mu` for AFT).
    fn predict_risk<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let risk = py
            .detach(|| self.inner.predict_risk(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, risk))
    }

    /// Evaluate Harrell's concordance index (`c_index`) on `(x, times, events)` with optional weights.
    #[pyo3(signature = (x, times, events, weights = None))]
    fn c_index(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        times: &Bound<'_, PyAny>,
        events: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let xh = extract_design_2d(x)?;
        let th = Array1F64::extract(times)?;
        let ev = extract_bool_vec(events)?;
        let wh = match weights {
            Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
            _ => None,
        };
        let xr = xh.as_mat_ref()?;
        let ts = th.as_slice()?;
        let ws = match &wh {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        py.detach(|| self.inner.c_index(xr, ts, &ev, ws))
            .map_err(so_err_to_py)
    }

    /// Warm-start Cox survival GBDT for `additional_rounds` extra iterations.
    #[pyo3(signature = (x, times, events, additional_rounds, weights = None))]
    fn fit_continue_cox(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        times: &Bound<'_, PyAny>,
        events: &Bound<'_, PyAny>,
        additional_rounds: usize,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let xh = extract_design_2d(x)?;
        let th = Array1F64::extract(times)?;
        let ev = extract_bool_vec(events)?;
        let wh = match weights {
            Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
            _ => None,
        };
        let xr = xh.as_mat_ref()?;
        let ts = th.as_slice()?;
        let ws = match &wh {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        let inner = py
            .detach(|| {
                self.inner
                    .fit_continue_cox(xr, ts, &ev, ws, additional_rounds)
            })
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    /// Warm-start AFT survival GBDT for `additional_rounds` extra iterations.
    #[pyo3(signature = (x, lower, upper, additional_rounds, weights = None))]
    fn fit_continue_aft(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        lower: &Bound<'_, PyAny>,
        upper: &Bound<'_, PyAny>,
        additional_rounds: usize,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let xh = extract_design_2d(x)?;
        let lh = Array1F64::extract(lower)?;
        let uh = Array1F64::extract(upper)?;
        let wh = match weights {
            Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
            _ => None,
        };
        let xr = xh.as_mat_ref()?;
        let ls = lh.as_slice()?;
        let us = uh.as_slice()?;
        let ws = match &wh {
            Some(w) => Some(w.as_slice()?),
            None => None,
        };
        let inner = py
            .detach(|| {
                self.inner
                    .fit_continue_aft(xr, ls, us, ws, additional_rounds)
            })
            .map_err(so_err_to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn best_iteration(&self) -> usize {
        self.inner.best_iteration()
    }

    #[getter]
    fn loss(&self) -> &'static str {
        survival_loss_label(self.inner.loss())
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.feature_importances())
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
}

impl PyReadonlyMapping for PyHistGbdtSurvival {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("n_trees", self.inner.n_trees())?;
        out.set_item("n_features", self.inner.n_features())?;
        out.set_item("best_iteration", self.inner.best_iteration())?;
        out.set_item("loss", survival_loss_label(self.inner.loss()))?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        Ok(out)
    }
}

/// Fit a Cox Proportional Hazards Histogram GBDT (`efron` or `breslow` ties).
#[pyfunction]
#[pyo3(signature = (
    x,
    times,
    events,
    *,
    tie_method = "efron",
    n_estimators = 100,
    learning_rate = 0.1,
    max_leaves = 31,
    max_depth = None,
    min_samples_leaf = 20,
    l2_reg = 1.0,
    l1_reg = 0.0,
    min_child_weight = 1e-3,
    min_split_gain = 0.0,
    max_bins = 255,
    subsample = 1.0,
    colsample = 1.0,
    monotone_cst = None,
    early_stopping_rounds = None,
    validation_fraction = 0.1,
    categorical_features = None,
    cat_smooth = 10.0,
    cat_l2 = 10.0,
    allow_nan_features = false,
    interaction_constraints = None,
    weights = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SurvivalGbdtConfig hyperparameter surface"
)]
fn fit_hist_gbdt_survival_cox(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    times: &Bound<'_, PyAny>,
    events: &Bound<'_, PyAny>,
    tie_method: &str,
    n_estimators: usize,
    learning_rate: f64,
    max_leaves: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2_reg: f64,
    l1_reg: f64,
    min_child_weight: f64,
    min_split_gain: f64,
    max_bins: usize,
    subsample: f64,
    colsample: f64,
    monotone_cst: Option<&Bound<'_, PyAny>>,
    early_stopping_rounds: Option<usize>,
    validation_fraction: f64,
    categorical_features: Option<&Bound<'_, PyAny>>,
    cat_smooth: f64,
    cat_l2: f64,
    allow_nan_features: bool,
    interaction_constraints: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyHistGbdtSurvival> {
    let xh = extract_design_2d(x)?;
    let th = Array1F64::extract(times)?;
    let ev = extract_bool_vec(events)?;
    let wh = match weights {
        Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
        _ => None,
    };
    let xr = xh.as_mat_ref()?;
    let ts = th.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = SurvivalGbdtConfig {
        loss: SurvivalGbdtLoss::Cox {
            tie_method: parse_survival_tie_method(tie_method)?,
        },
        n_estimators,
        learning_rate,
        max_depth: max_depth.unwrap_or(6),
        max_leaves,
        min_child_samples: min_samples_leaf,
        min_child_weight,
        reg_lambda: l2_reg,
        reg_alpha: l1_reg,
        min_split_gain,
        max_bins,
        colsample_bytree: colsample,
        subsample,
        monotone_constraints: extract_monotone_cst(monotone_cst)?,
        early_stopping_rounds,
        validation_fraction,
        seed,
        categorical_features: extract_categorical_features(categorical_features)?,
        cat_smooth,
        cat_l2,
        allow_nan_features,
        interaction_constraints: extract_interaction_constraints(interaction_constraints)?,
    };
    let inner = py
        .detach(|| HistGbdtSurvival::fit_cox(xr, ts, &ev, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHistGbdtSurvival { inner })
}

/// Fit an interval-censored Accelerated Failure Time (AFT) Histogram GBDT (`normal`, `logistic`, or `extreme`).
#[pyfunction]
#[pyo3(signature = (
    x,
    lower,
    upper,
    *,
    dist = "normal",
    scale = 1.0,
    n_estimators = 100,
    learning_rate = 0.1,
    max_leaves = 31,
    max_depth = None,
    min_samples_leaf = 20,
    l2_reg = 1.0,
    l1_reg = 0.0,
    min_child_weight = 1e-3,
    min_split_gain = 0.0,
    max_bins = 255,
    subsample = 1.0,
    colsample = 1.0,
    monotone_cst = None,
    early_stopping_rounds = None,
    validation_fraction = 0.1,
    categorical_features = None,
    cat_smooth = 10.0,
    cat_l2 = 10.0,
    allow_nan_features = false,
    interaction_constraints = None,
    weights = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SurvivalGbdtConfig hyperparameter surface"
)]
fn fit_hist_gbdt_survival_aft(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    dist: &str,
    scale: f64,
    n_estimators: usize,
    learning_rate: f64,
    max_leaves: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2_reg: f64,
    l1_reg: f64,
    min_child_weight: f64,
    min_split_gain: f64,
    max_bins: usize,
    subsample: f64,
    colsample: f64,
    monotone_cst: Option<&Bound<'_, PyAny>>,
    early_stopping_rounds: Option<usize>,
    validation_fraction: f64,
    categorical_features: Option<&Bound<'_, PyAny>>,
    cat_smooth: f64,
    cat_l2: f64,
    allow_nan_features: bool,
    interaction_constraints: Option<&Bound<'_, PyAny>>,
    weights: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyHistGbdtSurvival> {
    let xh = extract_design_2d(x)?;
    let lh = Array1F64::extract(lower)?;
    let uh = Array1F64::extract(upper)?;
    let wh = match weights {
        Some(w) if !w.is_none() => Some(Array1F64::extract(w)?),
        _ => None,
    };
    let xr = xh.as_mat_ref()?;
    let ls = lh.as_slice()?;
    let us = uh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let cfg = SurvivalGbdtConfig {
        loss: SurvivalGbdtLoss::Aft {
            dist: parse_survival_aft_dist(dist)?,
            scale,
        },
        n_estimators,
        learning_rate,
        max_depth: max_depth.unwrap_or(6),
        max_leaves,
        min_child_samples: min_samples_leaf,
        min_child_weight,
        reg_lambda: l2_reg,
        reg_alpha: l1_reg,
        min_split_gain,
        max_bins,
        colsample_bytree: colsample,
        subsample,
        monotone_constraints: extract_monotone_cst(monotone_cst)?,
        early_stopping_rounds,
        validation_fraction,
        seed,
        categorical_features: extract_categorical_features(categorical_features)?,
        cat_smooth,
        cat_l2,
        allow_nan_features,
        interaction_constraints: extract_interaction_constraints(interaction_constraints)?,
    };
    let inner = py
        .detach(|| HistGbdtSurvival::fit_aft(xr, ls, us, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHistGbdtSurvival { inner })
}

// ============================================================================
// 3c. Exact TreeSHAP Explainers & Frozen Result Handles
// ============================================================================

/// Frozen TreeSHAP feature attribution result handle (`so_learners::TreeShapValues`).
#[pyclass(
    frozen,
    mapping,
    name = "TreeShapValues",
    module = "statoxide.learners"
)]
struct PyTreeShapValues {
    inner: TreeShapValues,
}

impl PyTreeShapValues {
    fn values_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let arr1 = PyArray1::from_slice(py, &self.inner.values);
        if self.inner.num_outputs == 1 {
            Ok(arr1
                .reshape([self.inner.n_rows, self.inner.n_features])?
                .into_any())
        } else {
            Ok(arr1
                .reshape([
                    self.inner.n_rows,
                    self.inner.num_outputs,
                    self.inner.n_features,
                ])?
                .into_any())
        }
    }
}

#[pymethods]
impl PyTreeShapValues {
    /// Attribution array of shape `(n_rows, n_features)` for single-output models or
    /// `(n_rows, num_outputs, n_features)` for multi-output models.
    #[getter]
    fn shap_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.values_py(py)
    }

    /// Always-3D attribution array of shape `(n_rows, num_outputs, n_features)`.
    #[getter]
    fn shap_values_3d<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        PyArray1::from_slice(py, &self.inner.values).reshape([
            self.inner.n_rows,
            self.inner.num_outputs,
            self.inner.n_features,
        ])
    }

    /// Expected baseline prediction per output channel, shape `(num_outputs,)`.
    #[getter]
    fn base_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.base_values)
    }

    /// Scalar expected value when `num_outputs == 1`, else 1D array of shape `(num_outputs,)`.
    #[getter]
    fn expected_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        expected_value_to_py(py, &self.inner.base_values)
    }

    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.n_rows
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs
    }

    /// Extract the `(n_rows, n_features)` attribution matrix for output channel `output_idx`.
    fn output_matrix<'py>(
        &self,
        py: Python<'py>,
        output_idx: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mat = self.inner.output_matrix(output_idx).map_err(so_err_to_py)?;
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }
}

impl PyReadonlyMapping for PyTreeShapValues {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("shap_values", self.values_py(py)?)?;
        out.set_item(
            "base_values",
            PyArray1::from_slice(py, &self.inner.base_values),
        )?;
        out.set_item(
            "expected_value",
            expected_value_to_py(py, &self.inner.base_values)?,
        )?;
        out.set_item("n_rows", self.inner.n_rows)?;
        out.set_item("n_features", self.inner.n_features)?;
        out.set_item("num_outputs", self.inner.num_outputs)?;
        Ok(out)
    }
}

/// Frozen TreeSHAP pairwise interaction result handle (`so_learners::TreeShapInteractions`).
#[pyclass(
    frozen,
    mapping,
    name = "TreeShapInteractions",
    module = "statoxide.learners"
)]
struct PyTreeShapInteractions {
    inner: TreeShapInteractions,
}

impl PyTreeShapInteractions {
    fn values_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let arr1 = PyArray1::from_slice(py, &self.inner.values);
        if self.inner.num_outputs == 1 {
            Ok(arr1
                .reshape([
                    self.inner.n_rows,
                    self.inner.n_features,
                    self.inner.n_features,
                ])?
                .into_any())
        } else {
            let arr4: Bound<'py, PyArray4<f64>> = arr1.reshape([
                self.inner.n_rows,
                self.inner.num_outputs,
                self.inner.n_features,
                self.inner.n_features,
            ])?;
            Ok(arr4.into_any())
        }
    }
}

#[pymethods]
impl PyTreeShapInteractions {
    /// Pairwise interaction array of shape `(n_rows, n_features, n_features)` for single-output
    /// models or `(n_rows, num_outputs, n_features, n_features)` for multi-output models.
    #[getter]
    fn interactions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.values_py(py)
    }

    /// Expected baseline prediction per output channel, shape `(num_outputs,)`.
    #[getter]
    fn base_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.base_values)
    }

    /// Scalar expected value when `num_outputs == 1`, else 1D array of shape `(num_outputs,)`.
    #[getter]
    fn expected_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        expected_value_to_py(py, &self.inner.base_values)
    }

    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.n_rows
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs
    }

    /// Extract the symmetric `(n_features, n_features)` interaction matrix for `(row, output_idx)`.
    #[pyo3(signature = (row, output_idx = 0))]
    fn row_matrix<'py>(
        &self,
        py: Python<'py>,
        row: usize,
        output_idx: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mat = self
            .inner
            .row_matrix(row, output_idx)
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
        default: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        mapping_get(self, py, key, default)
    }
}

impl PyReadonlyMapping for PyTreeShapInteractions {
    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("interactions", self.values_py(py)?)?;
        out.set_item(
            "base_values",
            PyArray1::from_slice(py, &self.inner.base_values),
        )?;
        out.set_item(
            "expected_value",
            expected_value_to_py(py, &self.inner.base_values)?,
        )?;
        out.set_item("n_rows", self.inner.n_rows)?;
        out.set_item("n_features", self.inner.n_features)?;
        out.set_item("num_outputs", self.inner.num_outputs)?;
        Ok(out)
    }
}

/// Exact TreeSHAP explainer (`so_learners::TreeShapExplainer`) supporting `HistGbdtRegressor`,
/// `HistGbdtClassifier`, `HistGbdtSurvival`, `RandomForestRegressor`, and `RandomForestClassifier`.
#[pyclass(frozen, name = "TreeShapExplainer", module = "statoxide.learners")]
struct PyTreeShapExplainer {
    inner: TreeShapExplainer,
}

#[pymethods]
impl PyTreeShapExplainer {
    /// Construct an exact TreeSHAP explainer for a fitted GBDT or Random Forest model.
    #[new]
    #[pyo3(signature = (model, *, algorithm = "auto", background = None))]
    fn new(
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        algorithm: &str,
        background: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let alg = parse_tree_shap_algorithm(algorithm)?;
        let bg_holder = match background {
            Some(b) if !b.is_none() => Some(extract_design_2d(b)?),
            _ => None,
        };
        let bg_ref = match &bg_holder {
            Some(h) => Some(h.as_mat_ref()?),
            None => None,
        };

        if let Ok(m) = model.extract::<PyRef<'_, PyHistGbdtRegressor>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| match bg_ref {
                    Some(bg) => {
                        TreeShapExplainer::from_gbdt_regressor_with_background(model_ref, bg, alg)
                    }
                    None => TreeShapExplainer::from_gbdt_regressor(model_ref, alg),
                })
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyHistGbdtClassifier>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| match bg_ref {
                    Some(bg) => {
                        TreeShapExplainer::from_gbdt_classifier_with_background(model_ref, bg, alg)
                    }
                    None => TreeShapExplainer::from_gbdt_classifier(model_ref, alg),
                })
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyHistGbdtSurvival>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| match bg_ref {
                    Some(bg) => {
                        TreeShapExplainer::from_gbdt_survival_with_background(model_ref, bg, alg)
                    }
                    None => TreeShapExplainer::from_gbdt_survival(model_ref, alg),
                })
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyRandomForestRegressor>>() {
            if bg_ref.is_some() {
                return Err(PyValueError::new_err(
                    "background cover calibration is only supported for HistGbdt* models; use InterventionalTreeShapExplainer for background-based RandomForest explanations",
                ));
            }
            let model_ref = &m.inner;
            let inner = py
                .detach(|| TreeShapExplainer::from_random_forest_regressor(model_ref, alg))
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyRandomForestClassifier>>() {
            if bg_ref.is_some() {
                return Err(PyValueError::new_err(
                    "background cover calibration is only supported for HistGbdt* models; use InterventionalTreeShapExplainer for background-based RandomForest explanations",
                ));
            }
            let model_ref = &m.inner;
            let inner = py
                .detach(|| TreeShapExplainer::from_random_forest_classifier(model_ref, alg))
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }

        Err(PyTypeError::new_err(
            "TreeShapExplainer expects HistGbdtRegressor, HistGbdtClassifier, HistGbdtSurvival, RandomForestRegressor, or RandomForestClassifier",
        ))
    }

    /// Compute exact per-sample SHAP feature attributions for `x`.
    fn shap_values(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyTreeShapValues> {
        let xh = extract_design_2d(x)?;
        let xr = xh.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.shap_values(xr))
            .map_err(so_err_to_py)?;
        Ok(PyTreeShapValues { inner })
    }

    /// Compute exact symmetric per-sample SHAP pairwise interaction matrices for `x`.
    fn shap_interaction_values(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<PyTreeShapInteractions> {
        let xh = extract_design_2d(x)?;
        let xr = xh.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.shap_interaction_values(xr))
            .map_err(so_err_to_py)?;
        Ok(PyTreeShapInteractions { inner })
    }

    #[getter]
    fn base_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.base_values())
    }

    #[getter]
    fn expected_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        expected_value_to_py(py, self.inner.base_values())
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }

    #[getter]
    fn algorithm(&self) -> &'static str {
        tree_shap_algorithm_label(self.inner.algorithm())
    }
}

/// Exact Interventional TreeSHAP explainer (`so_learners::InterventionalTreeShapExplainer`).
#[pyclass(
    frozen,
    name = "InterventionalTreeShapExplainer",
    module = "statoxide.learners"
)]
struct PyInterventionalTreeShapExplainer {
    inner: InterventionalTreeShapExplainer,
}

#[pymethods]
impl PyInterventionalTreeShapExplainer {
    /// Construct an interventional TreeSHAP explainer against empirical `background` rows.
    #[new]
    fn new(
        py: Python<'_>,
        model: &Bound<'_, PyAny>,
        background: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let bg_h = extract_design_2d(background)?;
        let bg = bg_h.as_mat_ref()?;

        if let Ok(m) = model.extract::<PyRef<'_, PyHistGbdtRegressor>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| InterventionalTreeShapExplainer::from_gbdt_regressor(model_ref, bg))
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyHistGbdtClassifier>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| InterventionalTreeShapExplainer::from_gbdt_classifier(model_ref, bg))
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyHistGbdtSurvival>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| InterventionalTreeShapExplainer::from_gbdt_survival(model_ref, bg))
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyRandomForestRegressor>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| {
                    InterventionalTreeShapExplainer::from_random_forest_regressor(model_ref, bg)
                })
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }
        if let Ok(m) = model.extract::<PyRef<'_, PyRandomForestClassifier>>() {
            let model_ref = &m.inner;
            let inner = py
                .detach(|| {
                    InterventionalTreeShapExplainer::from_random_forest_classifier(model_ref, bg)
                })
                .map_err(so_err_to_py)?;
            return Ok(Self { inner });
        }

        Err(PyTypeError::new_err(
            "InterventionalTreeShapExplainer expects HistGbdtRegressor, HistGbdtClassifier, HistGbdtSurvival, RandomForestRegressor, or RandomForestClassifier",
        ))
    }

    /// Compute exact interventional SHAP feature attributions for `x`.
    fn shap_values(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyTreeShapValues> {
        let xh = extract_design_2d(x)?;
        let xr = xh.as_mat_ref()?;
        let inner = py
            .detach(|| self.inner.shap_values(xr))
            .map_err(so_err_to_py)?;
        Ok(PyTreeShapValues { inner })
    }

    #[getter]
    fn base_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.base_values())
    }

    #[getter]
    fn expected_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        expected_value_to_py(py, self.inner.base_values())
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features()
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.inner.num_outputs()
    }

    #[getter]
    fn background_rows(&self) -> usize {
        self.inner.background_rows()
    }
}

// ============================================================================
// 4. Generalized Random Forests (Regression, Quantile, Causal, IV)
// ============================================================================

/// Fitted GRF Regression Forest with BLB pointwise standard errors (`so_learners::GrfRegressionForest`).
#[pyclass(frozen, name = "GrfRegressionForest", module = "statoxide.learners")]
struct PyGrfRegressionForest {
    inner: GrfRegressionForest,
}

#[pymethods]
impl PyGrfRegressionForest {
    /// Predict conditional mean with pointwise BLB standard errors and `(1 - alpha)` CIs.
    ///
    /// Returns dict `{predictions, std_errors, ci_lower, ci_upper, conf_int}`.
    #[pyo3(signature = (x_new, alpha = 0.05))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let pred = py
            .detach(|| self.inner.predict_with_se(xr, alpha))
            .map_err(so_err_to_py)?;
        grf_prediction_to_dict(py, pred)
    }

    /// Predict point estimates only (without BLB standard error overhead).
    fn predict_point<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let est = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, est))
    }

    /// Compute dense normalized observation weights `alpha_i(x)` of shape `(n_queries, n_train)`.
    fn forest_weights<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.forest_weights(xr).map(|w| w.to_dense()))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn variable_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.variable_importances())
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
    }
}

/// Fit an honest Generalized Random Forest Regression Forest with BLB variance estimation.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    n_trees = 200,
    sample_fraction = 0.5,
    honesty = true,
    honesty_fraction = 0.5,
    min_node_size = 5,
    max_depth = None,
    mtry = None,
    alpha_imbalance = 0.05,
    num_groups = 50,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GrfConfig hyperparameter surface"
)]
fn fit_grf_regression_forest(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    n_trees: usize,
    sample_fraction: f64,
    honesty: bool,
    honesty_fraction: f64,
    min_node_size: usize,
    max_depth: Option<usize>,
    mtry: Option<usize>,
    alpha_imbalance: f64,
    num_groups: usize,
    seed: u64,
) -> PyResult<PyGrfRegressionForest> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let cfg = build_grf_config(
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
    );
    let inner = py
        .detach(|| GrfRegressionForest::fit(xr, ys, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGrfRegressionForest { inner })
}

/// Fitted GRF Quantile Forest (`so_learners::GrfQuantileForest`).
#[pyclass(frozen, name = "GrfQuantileForest", module = "statoxide.learners")]
struct PyGrfQuantileForest {
    inner: GrfQuantileForest,
}

#[pymethods]
impl PyGrfQuantileForest {
    /// Predict conditional quantiles of shape `(n_queries, len(quantiles))`.
    ///
    /// Uses the training `split_quantiles` when `quantiles` is `None`.
    #[pyo3(signature = (x_new, quantiles = None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        quantiles: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let qh = match quantiles {
            Some(q) => Some(Array1F64::extract(q)?),
            None => None,
        };
        let taus: &[f64] = match &qh {
            Some(q) => q.as_slice()?,
            None => self.inner.split_quantiles(),
        };
        let mat = py
            .detach(|| self.inner.predict_quantiles(xr, taus))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    /// Compute dense normalized observation weights `alpha_i(x)` of shape `(n_queries, n_train)`.
    fn forest_weights<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.forest_weights(xr).map(|w| w.to_dense()))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn split_quantiles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.split_quantiles())
    }

    #[getter]
    fn variable_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.variable_importances())
    }
}

/// Fit an honest Generalized Random Forest Quantile Forest.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    quantiles = None,
    n_trees = 200,
    sample_fraction = 0.5,
    honesty = true,
    honesty_fraction = 0.5,
    min_node_size = 5,
    max_depth = None,
    mtry = None,
    alpha_imbalance = 0.05,
    num_groups = 50,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GrfQuantileForest GrfConfig hyperparameter surface"
)]
fn fit_grf_quantile_forest(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    quantiles: Option<&Bound<'_, PyAny>>,
    n_trees: usize,
    sample_fraction: f64,
    honesty: bool,
    honesty_fraction: f64,
    min_node_size: usize,
    max_depth: Option<usize>,
    mtry: Option<usize>,
    alpha_imbalance: f64,
    num_groups: usize,
    seed: u64,
) -> PyResult<PyGrfQuantileForest> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let qh = match quantiles {
        Some(q) => Some(Array1F64::extract(q)?),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let qs = match &qh {
        Some(q) => Some(q.as_slice()?),
        None => None,
    };
    let cfg = build_grf_config(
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
    );
    let inner = py
        .detach(|| GrfQuantileForest::fit(xr, ys, qs, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyGrfQuantileForest { inner })
}

/// Fitted GRF Causal Forest for heterogeneous CATE (`so_learners::GrfCausalForest`).
#[pyclass(frozen, name = "GrfCausalForest", module = "statoxide.learners")]
struct PyGrfCausalForest {
    inner: GrfCausalForest,
}

#[pymethods]
impl PyGrfCausalForest {
    /// Predict heterogeneous CATE with pointwise BLB standard errors and `(1 - alpha)` CIs.
    ///
    /// Returns dict `{predictions, std_errors, ci_lower, ci_upper, conf_int}`.
    #[pyo3(signature = (x_new, alpha = 0.05))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let pred = py
            .detach(|| self.inner.predict_with_se(xr, alpha))
            .map_err(so_err_to_py)?;
        grf_prediction_to_dict(py, pred)
    }

    /// Predict pointwise CATE estimates only (without BLB standard error overhead).
    fn predict_point<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let est = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, est))
    }

    /// Compute dense normalized observation weights `alpha_i(x)` of shape `(n_queries, n_train)`.
    fn forest_weights<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.forest_weights(xr).map(|w| w.to_dense()))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn variable_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.variable_importances())
    }

    #[getter]
    fn global_ate(&self) -> f64 {
        self.inner.global_ate()
    }

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
    }

    #[getter]
    fn y_hat<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.y_hat().map(|s| PyArray1::from_slice(py, s))
    }

    #[getter]
    fn w_hat<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.w_hat().map(|s| PyArray1::from_slice(py, s))
    }
}

/// Fit an honest Generalized Random Forest Causal Forest for heterogeneous CATE.
///
/// When `y_hat` and `w_hat` are both supplied, fits directly on the orthogonalized
/// residuals `(y - y_hat, w - w_hat)`; when both are `None`, performs automatic 5-fold
/// cross-fitted honest-forest orthogonalization.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    w,
    y_hat = None,
    w_hat = None,
    n_trees = 200,
    sample_fraction = 0.5,
    honesty = true,
    honesty_fraction = 0.5,
    min_node_size = 5,
    max_depth = None,
    mtry = None,
    alpha_imbalance = 0.05,
    num_groups = 50,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GrfCausalForest orthogonalization and GrfConfig hyperparameter surface"
)]
fn fit_grf_causal_forest(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    y_hat: Option<&Bound<'_, PyAny>>,
    w_hat: Option<&Bound<'_, PyAny>>,
    n_trees: usize,
    sample_fraction: f64,
    honesty: bool,
    honesty_fraction: f64,
    min_node_size: usize,
    max_depth: Option<usize>,
    mtry: Option<usize>,
    alpha_imbalance: f64,
    num_groups: usize,
    seed: u64,
) -> PyResult<PyGrfCausalForest> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = Array1F64::extract(w)?;
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = wh.as_slice()?;
    let cfg = build_grf_config(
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
    );

    let inner = match (y_hat, w_hat) {
        (Some(yh_obj), Some(wh_obj)) => {
            let y_hat_h = Array1F64::extract(yh_obj)?;
            let w_hat_h = Array1F64::extract(wh_obj)?;
            let y_tilde = subtract_equal_len("y_hat", ys, y_hat_h.as_slice()?)?;
            let w_tilde = subtract_equal_len("w_hat", ws, w_hat_h.as_slice()?)?;
            py.detach(|| GrfCausalForest::fit_orthogonalized(xr, &y_tilde, &w_tilde, &cfg))
                .map_err(so_err_to_py)?
        }
        (None, None) => py
            .detach(|| GrfCausalForest::fit(xr, ys, ws, &cfg))
            .map_err(so_err_to_py)?,
        _ => {
            return Err(PyValueError::new_err(
                "fit_grf_causal_forest requires `y_hat` and `w_hat` to either both be provided or both be None",
            ));
        }
    };
    Ok(PyGrfCausalForest { inner })
}

/// Fit an honest Generalized Random Forest Causal Forest using caller-supplied nuisance
/// learners (`y_learner` for `E[Y | X]` and `w_learner` for `E[W | X]`) across `n_folds`
/// deterministic cross-fitting folds.
///
/// Each learner may be a pure-Rust string spec (`"ridge"`, `"lasso"`, `"elastic_net"`,
/// `"spline"`, `"tree"`, `"rf"`, `"honest_rf"`, `"gbdt"`), a hyperparameter config dict
/// (e.g. `{"kind": "ridge", "lam": 1.0}`), or any scikit-learn-compatible Python regressor /
/// zero-argument factory implementing `.fit(X, y)` and `.predict(X)`.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    w,
    y_learner = None,
    w_learner = None,
    n_folds = 5,
    n_trees = 200,
    sample_fraction = 0.5,
    honesty = true,
    honesty_fraction = 0.5,
    min_node_size = 5,
    max_depth = None,
    mtry = None,
    alpha_imbalance = 0.05,
    num_groups = 50,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GrfCausalForest::fit_with_nuisance learner, cross-fitting, and GrfConfig surface"
)]
fn fit_grf_causal_forest_with_nuisance(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    y_learner: Option<&Bound<'_, PyAny>>,
    w_learner: Option<&Bound<'_, PyAny>>,
    n_folds: usize,
    n_trees: usize,
    sample_fraction: f64,
    honesty: bool,
    honesty_fraction: f64,
    min_node_size: usize,
    max_depth: Option<usize>,
    mtry: Option<usize>,
    alpha_imbalance: f64,
    num_groups: usize,
    seed: u64,
) -> PyResult<PyGrfCausalForest> {
    if n_folds < 2 {
        return Err(PyValueError::new_err(format!(
            "fit_grf_causal_forest_with_nuisance: `n_folds` must be at least 2, got {n_folds}"
        )));
    }
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = Array1F64::extract(w)?;
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = wh.as_slice()?;
    let y_reg = parse_regressor_opt(y_learner, "honest_rf")?;
    let w_reg = parse_regressor_opt(w_learner, "honest_rf")?;
    let cfg = build_grf_config(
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
    );
    let inner = py
        .detach(|| {
            GrfCausalForest::fit_with_nuisance(
                xr,
                ys,
                ws,
                y_reg.as_ref(),
                w_reg.as_ref(),
                n_folds,
                &cfg,
            )
        })
        .map_err(so_err_to_py)?;
    Ok(PyGrfCausalForest { inner })
}

/// Fitted GRF Instrumental Variable Forest for heterogeneous LATE (`so_learners::GrfIvForest`).
#[pyclass(frozen, name = "GrfIvForest", module = "statoxide.learners")]
struct PyGrfIvForest {
    inner: GrfIvForest,
}

#[pymethods]
impl PyGrfIvForest {
    /// Predict heterogeneous local Wald LATE with pointwise BLB standard errors and CIs.
    ///
    /// Returns dict `{predictions, std_errors, ci_lower, ci_upper, conf_int}`.
    #[pyo3(signature = (x_new, alpha = 0.05))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let pred = py
            .detach(|| self.inner.predict_with_se(xr, alpha))
            .map_err(so_err_to_py)?;
        grf_prediction_to_dict(py, pred)
    }

    /// Predict pointwise LATE estimates only (without BLB standard error overhead).
    fn predict_point<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let est = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, est))
    }

    /// Compute dense normalized observation weights `alpha_i(x)` of shape `(n_queries, n_train)`.
    fn forest_weights<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let mat = py
            .detach(|| self.inner.forest_weights(xr).map(|w| w.to_dense()))
            .map_err(so_err_to_py)?;
        mat_to_pyarray2(py, mat.as_ref())
    }

    #[getter]
    fn variable_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.variable_importances())
    }

    #[getter]
    fn global_late(&self) -> f64 {
        self.inner.global_late()
    }
}

/// Fit an honest Generalized Random Forest Instrumental Variable Forest for heterogeneous LATE.
///
/// When `y_hat`, `w_hat`, and `z_hat` are all supplied, fits directly on the orthogonalized
/// residuals `(y - y_hat, w - w_hat, z - z_hat)`; when all are `None`, runs automatic
/// 5-fold cross-fitted nuisance orthogonalization.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    w,
    z,
    y_hat = None,
    w_hat = None,
    z_hat = None,
    n_trees = 200,
    sample_fraction = 0.5,
    honesty = true,
    honesty_fraction = 0.5,
    min_node_size = 5,
    max_depth = None,
    mtry = None,
    alpha_imbalance = 0.05,
    num_groups = 50,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches GrfIvForest orthogonalization and GrfConfig hyperparameter surface"
)]
fn fit_grf_iv_forest(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    y_hat: Option<&Bound<'_, PyAny>>,
    w_hat: Option<&Bound<'_, PyAny>>,
    z_hat: Option<&Bound<'_, PyAny>>,
    n_trees: usize,
    sample_fraction: f64,
    honesty: bool,
    honesty_fraction: f64,
    min_node_size: usize,
    max_depth: Option<usize>,
    mtry: Option<usize>,
    alpha_imbalance: f64,
    num_groups: usize,
    seed: u64,
) -> PyResult<PyGrfIvForest> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = Array1F64::extract(w)?;
    let zh = Array1F64::extract(z)?;
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = wh.as_slice()?;
    let zs = zh.as_slice()?;
    let cfg = build_grf_config(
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
    );

    let inner = match (y_hat, w_hat, z_hat) {
        (Some(yh_obj), Some(wh_obj), Some(zh_obj)) => {
            let y_hat_h = Array1F64::extract(yh_obj)?;
            let w_hat_h = Array1F64::extract(wh_obj)?;
            let z_hat_h = Array1F64::extract(zh_obj)?;
            let y_tilde = subtract_equal_len("y_hat", ys, y_hat_h.as_slice()?)?;
            let w_tilde = subtract_equal_len("w_hat", ws, w_hat_h.as_slice()?)?;
            let z_tilde = subtract_equal_len("z_hat", zs, z_hat_h.as_slice()?)?;
            py.detach(|| GrfIvForest::fit_orthogonalized(xr, &y_tilde, &w_tilde, &z_tilde, &cfg))
                .map_err(so_err_to_py)?
        }
        (None, None, None) => py
            .detach(|| GrfIvForest::fit(xr, ys, ws, zs, &cfg))
            .map_err(so_err_to_py)?,
        _ => {
            return Err(PyValueError::new_err(
                "fit_grf_iv_forest requires `y_hat`, `w_hat`, and `z_hat` to either all be provided or all be None",
            ));
        }
    };
    Ok(PyGrfIvForest { inner })
}

// ============================================================================
// 5. Penalized Linear, Logistic, and Spline-GAM Pure-Rust Learners
// ============================================================================

/// Fitted SVD closed-form Ridge regression learner (`so_learners::FittedRidge`).
#[pyclass(frozen, name = "RidgeLearnerModel", module = "statoxide.learners")]
struct PyRidgeLearnerModel {
    inner: FittedRidge,
}

#[pymethods]
impl PyRidgeLearnerModel {
    /// Predict continuous outcomes for every row of `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.fit.coefficients)
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.fit.intercept
    }

    #[getter]
    fn lam(&self) -> f64 {
        self.inner.fit.lambda
    }

    #[getter]
    fn effective_df(&self) -> f64 {
        self.inner.fit.effective_df
    }

    #[getter]
    fn gcv(&self) -> f64 {
        self.inner.fit.gcv
    }

    #[getter]
    fn loocv(&self) -> f64 {
        self.inner.fit.loocv
    }

    /// Return fitted Ridge learner parameters and CV diagnostics as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "coef",
            PyArray1::from_slice(py, &self.inner.fit.coefficients),
        )?;
        out.set_item("intercept", self.inner.fit.intercept)?;
        out.set_item("lambda", self.inner.fit.lambda)?;
        out.set_item("effective_df", self.inner.fit.effective_df)?;
        out.set_item("gcv", self.inner.fit.gcv)?;
        out.set_item("loocv", self.inner.fit.loocv)?;
        Ok(out)
    }
}

/// Fit an SVD closed-form Ridge regression learner with analytic GCV/LOOCV or fixed `lam`.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lam = None,
    lambdas = None,
    criterion = "gcv",
    fit_intercept = true,
    weights = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches RidgeLearner hyperparameters and optional observation weights"
)]
fn fit_ridge_learner(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lam: Option<f64>,
    lambdas: Option<&Bound<'_, PyAny>>,
    criterion: &str,
    fit_intercept: bool,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRidgeLearnerModel> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let lam_grid = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let learner = RidgeLearner {
        lambda: lam,
        lambdas: lam_grid,
        criterion: parse_ridge_cv_criterion(criterion)?,
        fit_intercept,
    };
    let inner = py
        .detach(|| learner.fit_model(xr, ys, ws))
        .map_err(so_err_to_py)?;
    Ok(PyRidgeLearnerModel { inner })
}

/// Fitted penalized ElasticNet / Lasso learner (`so_learners::FittedElasticNet`).
#[pyclass(frozen, name = "ElasticNetLearnerModel", module = "statoxide.learners")]
struct PyElasticNetLearnerModel {
    inner: FittedElasticNet,
    alpha: f64,
}

#[pymethods]
impl PyElasticNetLearnerModel {
    /// Predict continuous outcomes for every row of `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.result.coef)
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.result.intercept
    }

    #[getter]
    fn lam(&self) -> f64 {
        self.inner.result.lambda
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.alpha
    }

    #[getter]
    fn objective(&self) -> f64 {
        self.inner.result.objective
    }

    #[getter]
    fn max_kkt_violation(&self) -> f64 {
        self.inner.result.max_kkt_violation
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.result.iterations
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.result.converged
    }

    /// Return fitted ElasticNet parameters and optimization diagnostics as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("coef", PyArray1::from_slice(py, &self.inner.result.coef))?;
        out.set_item("intercept", self.inner.result.intercept)?;
        out.set_item("lambda", self.inner.result.lambda)?;
        out.set_item("alpha", self.alpha)?;
        out.set_item("objective", self.inner.result.objective)?;
        out.set_item("max_kkt_violation", self.inner.result.max_kkt_violation)?;
        out.set_item("iterations", self.inner.result.iterations)?;
        out.set_item("converged", self.inner.result.converged)?;
        Ok(out)
    }
}

/// Fit a penalized ElasticNet / Lasso learner via warm-started coordinate descent and K-fold CV.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    alpha = 0.5,
    lam = None,
    lambdas = None,
    n_folds = 5,
    use_1se = false,
    fit_intercept = true,
    max_iter = 10000,
    tol = 1e-8,
    weights = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full ElasticNetLearner hyperparameter and CV surface"
)]
fn fit_elastic_net_learner(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    alpha: f64,
    lam: Option<f64>,
    lambdas: Option<&Bound<'_, PyAny>>,
    n_folds: usize,
    use_1se: bool,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
    weights: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyElasticNetLearnerModel> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let lam_grid = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let learner = ElasticNetLearner {
        alpha,
        lambda: lam,
        lambdas: lam_grid,
        n_folds,
        use_1se,
        fit_intercept,
        max_iter,
        tol,
    };
    let inner = py
        .detach(|| learner.fit_model(xr, ys, ws, seed))
        .map_err(so_err_to_py)?;
    Ok(PyElasticNetLearnerModel { inner, alpha })
}

/// Fitted L1/L2 penalized logistic classifier (`so_learners::FittedPenalizedLogit`).
#[pyclass(
    frozen,
    name = "PenalizedLogitLearnerModel",
    module = "statoxide.learners"
)]
struct PyPenalizedLogitLearnerModel {
    inner: FittedPenalizedLogit,
}

#[pymethods]
impl PyPenalizedLogitLearnerModel {
    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let probs = py
            .detach(|| self.inner.predict_proba(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    /// Predict binary class labels (`0` or `1`) by thresholding `predict_proba` at `threshold`.
    #[pyo3(signature = (x_new, threshold = 0.5))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        threshold: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let classes = py
            .detach(|| self.inner.predict_class(xr, threshold))
            .map_err(so_err_to_py)?;
        let as_i64: Vec<i64> = classes.into_iter().map(i64::from).collect();
        Ok(vec_i64_to_pyarray1(py, as_i64))
    }

    #[getter]
    fn coef<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.fit.coefficients)
    }

    #[getter]
    fn intercept(&self) -> f64 {
        self.inner.fit.intercept
    }

    #[getter]
    fn lam(&self) -> f64 {
        self.inner.fit.lambda
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.fit.alpha
    }

    #[getter]
    fn objective(&self) -> f64 {
        self.inner.fit.objective
    }

    #[getter]
    fn log_likelihood(&self) -> f64 {
        self.inner.fit.log_likelihood
    }

    #[getter]
    fn iterations(&self) -> usize {
        self.inner.fit.iterations
    }

    #[getter]
    fn converged(&self) -> bool {
        self.inner.fit.converged
    }

    /// Return fitted penalized logistic classifier metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "coef",
            PyArray1::from_slice(py, &self.inner.fit.coefficients),
        )?;
        out.set_item("intercept", self.inner.fit.intercept)?;
        out.set_item("lambda", self.inner.fit.lambda)?;
        out.set_item("alpha", self.inner.fit.alpha)?;
        out.set_item("objective", self.inner.fit.objective)?;
        out.set_item("log_likelihood", self.inner.fit.log_likelihood)?;
        out.set_item("iterations", self.inner.fit.iterations)?;
        out.set_item("converged", self.inner.fit.converged)?;
        Ok(out)
    }
}

/// Fit an L1/L2 penalized logistic binary classifier with fixed `lam` or K-fold log-loss CV.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    lam = None,
    lambdas = None,
    alpha = 0.0,
    n_folds = 5,
    fit_intercept = true,
    max_iter = 100,
    tol = 1e-7,
    weights = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full PenalizedLogitLearner hyperparameter and CV surface"
)]
fn fit_penalized_logit_learner(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    lam: Option<f64>,
    lambdas: Option<&Bound<'_, PyAny>>,
    alpha: f64,
    n_folds: usize,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
    weights: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PyPenalizedLogitLearnerModel> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let lam_grid = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let learner = PenalizedLogitLearner {
        lambda: lam,
        lambdas: lam_grid,
        alpha,
        n_folds,
        fit_intercept,
        max_iter,
        tol,
    };
    let inner = py
        .detach(|| learner.fit_model(xr, ys, ws, seed))
        .map_err(so_err_to_py)?;
    Ok(PyPenalizedLogitLearnerModel { inner })
}

/// Fitted additive spline GAM regressor (`so_learners::FittedSplineGamRegressor`).
#[pyclass(
    frozen,
    name = "SplineGamRegressorModel",
    module = "statoxide.learners"
)]
struct PySplineGamRegressorModel {
    inner: FittedSplineGamRegressor,
    basis_kind: SplineBasisKind,
    n_basis: usize,
    degree: usize,
    n_features: usize,
}

#[pymethods]
impl PySplineGamRegressorModel {
    /// Predict continuous responses for every row of `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let preds = py.detach(|| self.inner.predict(xr)).map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    #[getter]
    fn basis_kind(&self) -> &'static str {
        spline_basis_kind_label(self.basis_kind)
    }

    #[getter]
    fn n_basis(&self) -> usize {
        self.n_basis
    }

    #[getter]
    fn degree(&self) -> usize {
        self.degree
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.n_features
    }

    /// Return fitted spline GAM regressor configuration metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("basis_kind", spline_basis_kind_label(self.basis_kind))?;
        out.set_item("n_basis", self.n_basis)?;
        out.set_item("degree", self.degree)?;
        out.set_item("n_features", self.n_features)?;
        Ok(out)
    }
}

/// Fit an additive B-spline or natural cubic spline GAM regressor.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    basis_kind = "bspline",
    n_basis = 6,
    degree = 3,
    lambdas = None,
    max_iter = 100,
    tol = 1e-7,
    weights = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SplineGamLearner hyperparameter surface"
)]
fn fit_spline_gam_regressor(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    basis_kind: &str,
    n_basis: usize,
    degree: usize,
    lambdas: Option<&Bound<'_, PyAny>>,
    max_iter: usize,
    tol: f64,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<PySplineGamRegressorModel> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let lam_grid = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let n_features = xr.ncols();
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let bk = parse_spline_basis_kind(basis_kind)?;
    let learner = SplineGamLearner {
        basis_kind: bk,
        n_basis,
        degree,
        lambdas: lam_grid,
        max_iter,
        tol,
    };
    let inner = py
        .detach(|| learner.fit_regressor(xr, ys, ws))
        .map_err(so_err_to_py)?;
    Ok(PySplineGamRegressorModel {
        inner,
        basis_kind: bk,
        n_basis,
        degree,
        n_features,
    })
}

/// Fitted additive spline GAM binary classifier (`so_learners::FittedSplineGamClassifier`).
#[pyclass(
    frozen,
    name = "SplineGamClassifierModel",
    module = "statoxide.learners"
)]
struct PySplineGamClassifierModel {
    inner: FittedSplineGamClassifier,
    basis_kind: SplineBasisKind,
    n_basis: usize,
    degree: usize,
    n_features: usize,
}

#[pymethods]
impl PySplineGamClassifierModel {
    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let probs = py
            .detach(|| self.inner.predict_proba(xr))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    /// Predict binary class labels (`0` or `1`) by thresholding `predict_proba` at `threshold`.
    #[pyo3(signature = (x_new, threshold = 0.5))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        threshold: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xh = extract_design_2d(x_new)?;
        let xr = xh.as_mat_ref()?;
        let classes = py
            .detach(|| self.inner.predict_class(xr, threshold))
            .map_err(so_err_to_py)?;
        let as_i64: Vec<i64> = classes.into_iter().map(i64::from).collect();
        Ok(vec_i64_to_pyarray1(py, as_i64))
    }

    #[getter]
    fn basis_kind(&self) -> &'static str {
        spline_basis_kind_label(self.basis_kind)
    }

    #[getter]
    fn n_basis(&self) -> usize {
        self.n_basis
    }

    #[getter]
    fn degree(&self) -> usize {
        self.degree
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.n_features
    }

    /// Return fitted spline GAM classifier configuration metadata as a Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item("basis_kind", spline_basis_kind_label(self.basis_kind))?;
        out.set_item("n_basis", self.n_basis)?;
        out.set_item("degree", self.degree)?;
        out.set_item("n_features", self.n_features)?;
        Ok(out)
    }
}

/// Fit an additive B-spline or natural cubic spline GAM binary classifier.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    basis_kind = "bspline",
    n_basis = 6,
    degree = 3,
    lambdas = None,
    max_iter = 100,
    tol = 1e-7,
    weights = None,
    seed = 42,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full SplineGamLearner binary classification surface"
)]
fn fit_spline_gam_classifier(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    basis_kind: &str,
    n_basis: usize,
    degree: usize,
    lambdas: Option<&Bound<'_, PyAny>>,
    max_iter: usize,
    tol: f64,
    weights: Option<&Bound<'_, PyAny>>,
    seed: u64,
) -> PyResult<PySplineGamClassifierModel> {
    let xh = extract_design_2d(x)?;
    let yh = Array1F64::extract(y)?;
    let wh = match weights {
        Some(w) => Some(Array1F64::extract(w)?),
        None => None,
    };
    let lam_grid = match lambdas {
        Some(l) => Some(Array1F64::extract(l)?.as_slice()?.to_vec()),
        None => None,
    };
    let xr = xh.as_mat_ref()?;
    let n_features = xr.ncols();
    let ys = yh.as_slice()?;
    let ws = match &wh {
        Some(w) => Some(w.as_slice()?),
        None => None,
    };
    let bk = parse_spline_basis_kind(basis_kind)?;
    let learner = SplineGamLearner {
        basis_kind: bk,
        n_basis,
        degree,
        lambdas: lam_grid,
        max_iter,
        tol,
    };
    let inner = py
        .detach(|| learner.fit_classifier(xr, ys, ws, seed))
        .map_err(so_err_to_py)?;
    Ok(PySplineGamClassifierModel {
        inner,
        basis_kind: bk,
        n_basis,
        degree,
        n_features,
    })
}

// ============================================================================
// 6. Exact O(n) Weighted PAVA Isotonic Regression & Probability Calibration
// ============================================================================

fn parse_isotonic_direction(name: &str) -> PyResult<IsotonicDirection> {
    match name.to_ascii_lowercase().as_str() {
        "increasing" | "inc" => Ok(IsotonicDirection::Increasing),
        "decreasing" | "dec" => Ok(IsotonicDirection::Decreasing),
        "auto" => Ok(IsotonicDirection::Auto),
        other => Err(PyValueError::new_err(format!(
            "invalid isotonic direction `{other}` (expected 'increasing', 'decreasing', or 'auto')"
        ))),
    }
}

fn parse_isotonic_out_of_bounds(name: &str) -> PyResult<IsotonicOutOfBounds> {
    match name.to_ascii_lowercase().as_str() {
        "clip" => Ok(IsotonicOutOfBounds::Clip),
        "nan" => Ok(IsotonicOutOfBounds::Nan),
        "raise" => Ok(IsotonicOutOfBounds::Raise),
        other => Err(PyValueError::new_err(format!(
            "invalid isotonic out_of_bounds `{other}` (expected 'clip', 'nan', or 'raise')"
        ))),
    }
}

fn isotonic_out_of_bounds_label(oob: IsotonicOutOfBounds) -> &'static str {
    match oob {
        IsotonicOutOfBounds::Clip => "clip",
        IsotonicOutOfBounds::Nan => "nan",
        IsotonicOutOfBounds::Raise => "raise",
    }
}

/// Extract a 1D `Vec<f64>` from either a 1D numeric array/sequence or a single-column `(n, 1)` matrix.
fn extract_isotonic_1d(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(vec1) = extract_f64_vec_no_bool(obj, name) {
        return Ok(vec1);
    }
    let mat_h = extract_design_2d_no_bool(obj, name)?;
    let mat = mat_h.as_mat_ref()?;
    if mat.ncols() != 1 {
        return Err(PyValueError::new_err(format!(
            "`{name}` must be 1D or single-column (n, 1), got shape ({}, {})",
            mat.nrows(),
            mat.ncols()
        )));
    }
    Ok((0..mat.nrows()).map(|i| mat[(i, 0)]).collect())
}

const ISOTONIC_RESULT_KEYS: &[&str] = &[
    "x_thresholds",
    "y_thresholds",
    "increasing",
    "out_of_bounds",
    "x_min",
    "x_max",
    "y_min",
    "y_max",
    "n_obs",
    "n_knots",
];

/// Frozen fitted exact O(n) weighted PAVA isotonic regression handle (`so_learners::IsotonicRegression`).
#[pyclass(
    frozen,
    mapping,
    name = "IsotonicResult",
    module = "statoxide.learners"
)]
struct PyIsotonicResult {
    inner: IsotonicRegression,
}

#[pymethods]
impl PyIsotonicResult {
    /// Predict piecewise-linear isotonic values for 1D (or single-column `(n, 1)`) queries `x_new`.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let xs = extract_isotonic_1d(x_new, "x_new")?;
        let preds = py
            .detach(|| self.inner.predict_slice(&xs))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, preds))
    }

    /// Predict at a single scalar query `x_q`.
    fn predict_one(
        &self,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] x_q: f64,
    ) -> PyResult<f64> {
        self.inner.predict_one(x_q).map_err(so_err_to_py)
    }

    /// Return a human-readable summary string.
    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn x_thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.x_thresholds)
    }

    #[getter]
    fn y_thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.y_thresholds)
    }

    #[getter]
    fn increasing(&self) -> bool {
        self.inner.increasing
    }

    #[getter]
    fn out_of_bounds(&self) -> &'static str {
        isotonic_out_of_bounds_label(self.inner.out_of_bounds)
    }

    #[getter]
    fn x_min(&self) -> f64 {
        self.inner.x_min
    }

    #[getter]
    fn x_max(&self) -> f64 {
        self.inner.x_max
    }

    #[getter]
    fn y_min(&self) -> Option<f64> {
        self.inner.y_min
    }

    #[getter]
    fn y_max(&self) -> Option<f64> {
        self.inner.y_max
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.n_obs
    }

    #[getter]
    fn n_knots(&self) -> usize {
        self.inner.x_thresholds.len()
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

impl PyReadonlyMapping for PyIsotonicResult {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ISOTONIC_RESULT_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "x_thresholds",
            PyArray1::from_slice(py, &self.inner.x_thresholds),
        )?;
        out.set_item(
            "y_thresholds",
            PyArray1::from_slice(py, &self.inner.y_thresholds),
        )?;
        out.set_item("increasing", self.inner.increasing)?;
        out.set_item(
            "out_of_bounds",
            isotonic_out_of_bounds_label(self.inner.out_of_bounds),
        )?;
        out.set_item("x_min", self.inner.x_min)?;
        out.set_item("x_max", self.inner.x_max)?;
        out.set_item("y_min", self.inner.y_min)?;
        out.set_item("y_max", self.inner.y_max)?;
        out.set_item("n_obs", self.inner.n_obs)?;
        out.set_item("n_knots", self.inner.x_thresholds.len())?;
        Ok(out)
    }
}

/// Fit an exact O(n) weighted Pool Adjacent Violators Algorithm (PAVA) isotonic regression model.
#[pyfunction]
#[pyo3(signature = (
    x,
    y,
    direction = "increasing",
    y_min = None,
    y_max = None,
    out_of_bounds = "clip",
    weights = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches full IsotonicConfig hyperparameter surface"
)]
fn fit_isotonic(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    direction: &str,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] y_min: Option<f64>,
    #[pyo3(from_py_with = extract_opt_f64_no_bool_py)] y_max: Option<f64>,
    out_of_bounds: &str,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyIsotonicResult> {
    let xs = extract_isotonic_1d(x, "x")?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ws = match weights.filter(|o| !o.is_none()) {
        Some(w) => Some(extract_f64_vec_no_bool(w, "weights")?),
        None => None,
    };
    let cfg = IsotonicConfig {
        direction: parse_isotonic_direction(direction)?,
        y_min,
        y_max,
        out_of_bounds: parse_isotonic_out_of_bounds(out_of_bounds)?,
    };
    let inner = py
        .detach(|| IsotonicRegression::fit(&xs, &ys, ws.as_deref(), &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyIsotonicResult { inner })
}

const ISOTONIC_CALIBRATOR_KEYS: &[&str] = &[
    "x_thresholds",
    "y_thresholds",
    "x_min",
    "x_max",
    "n_obs",
    "n_knots",
];

/// Frozen non-decreasing probability calibrator backed by `so_learners::IsotonicCalibrator`.
#[pyclass(
    frozen,
    mapping,
    name = "IsotonicCalibrator",
    module = "statoxide.learners"
)]
struct PyIsotonicCalibrator {
    inner: IsotonicCalibrator,
}

#[pymethods]
impl PyIsotonicCalibrator {
    /// Calibrate 1D (or `(n, 1)`) raw scores into safe probabilities in `[1e-12, 1 - 1e-12]`.
    fn calibrate<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = extract_isotonic_1d(scores, "scores")?;
        let probs = py
            .detach(|| self.inner.calibrate(&s))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    /// Calibrate 1D (or `(n, 1)`) raw scores into `[0, 1]` probabilities without interior clamping.
    fn calibrate_unclipped<'py>(
        &self,
        py: Python<'py>,
        scores: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = extract_isotonic_1d(scores, "scores")?;
        let probs = py
            .detach(|| self.inner.calibrate_unclipped(&s))
            .map_err(so_err_to_py)?;
        Ok(vec_f64_to_pyarray1(py, probs))
    }

    /// Alias for `.calibrate(x_new)` matching `ProbPredictor` conventions.
    fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.calibrate(py, x_new)
    }

    /// Predict binary class labels (`0` or `1`) by thresholding calibrated probabilities at `threshold`.
    #[pyo3(signature = (x_new, threshold = 0.5))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: &Bound<'py, PyAny>,
        #[pyo3(from_py_with = extract_f64_no_bool_py)] threshold: f64,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(PyValueError::new_err(format!(
                "threshold must lie in [0, 1], got {threshold}"
            )));
        }
        let s = extract_isotonic_1d(x_new, "x_new")?;
        let probs = py
            .detach(|| self.inner.calibrate(&s))
            .map_err(so_err_to_py)?;
        let labels: Vec<i64> = probs
            .into_iter()
            .map(|p| i64::from(p >= threshold))
            .collect();
        Ok(vec_i64_to_pyarray1(py, labels))
    }

    /// Return a human-readable summary string.
    fn summary(&self) -> String {
        self.inner.summary()
    }

    #[getter]
    fn x_thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.inner().x_thresholds)
    }

    #[getter]
    fn y_thresholds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.inner().y_thresholds)
    }

    #[getter]
    fn x_min(&self) -> f64 {
        self.inner.inner().x_min
    }

    #[getter]
    fn x_max(&self) -> f64 {
        self.inner.inner().x_max
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.inner().n_obs
    }

    #[getter]
    fn n_knots(&self) -> usize {
        self.inner.inner().x_thresholds.len()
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

impl PyReadonlyMapping for PyIsotonicCalibrator {
    fn mapping_keys(&self) -> Option<&'static [&'static str]> {
        Some(ISOTONIC_CALIBRATOR_KEYS)
    }

    fn mapping_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let curve = self.inner.inner();
        let out = PyDict::new(py);
        out.set_item(
            "x_thresholds",
            PyArray1::from_slice(py, &curve.x_thresholds),
        )?;
        out.set_item(
            "y_thresholds",
            PyArray1::from_slice(py, &curve.y_thresholds),
        )?;
        out.set_item("x_min", curve.x_min)?;
        out.set_item("x_max", curve.x_max)?;
        out.set_item("n_obs", curve.n_obs)?;
        out.set_item("n_knots", curve.x_thresholds.len())?;
        Ok(out)
    }
}

/// Fit a monotone probability calibrator mapping uncalibrated `scores` to targets `y` in `[0, 1]`.
#[pyfunction]
#[pyo3(signature = (scores, y, weights = None))]
fn fit_isotonic_calibrator(
    py: Python<'_>,
    scores: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyIsotonicCalibrator> {
    let s = extract_isotonic_1d(scores, "scores")?;
    let ys = extract_f64_vec_no_bool(y, "y")?;
    let ws = match weights.filter(|o| !o.is_none()) {
        Some(w) => Some(extract_f64_vec_no_bool(w, "weights")?),
        None => None,
    };
    let inner = py
        .detach(|| IsotonicCalibrator::fit(&s, &ys, ws.as_deref()))
        .map_err(so_err_to_py)?;
    Ok(PyIsotonicCalibrator { inner })
}

// ============================================================================
// Submodule registration
// ============================================================================

/// Register the `learners` submodule on `parent`.
pub(crate) fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "learners")?;

    sub.add_class::<PyTreeRegressor>()?;
    sub.add_class::<PyTreeClassifier>()?;
    sub.add_class::<PyRandomForestRegressor>()?;
    sub.add_class::<PyRandomForestClassifier>()?;
    sub.add_class::<PyHistGbdtRegressor>()?;
    sub.add_class::<PyHistGbdtClassifier>()?;
    sub.add_class::<PyHistGbdtSurvival>()?;
    sub.add_class::<PyTreeShapValues>()?;
    sub.add_class::<PyTreeShapInteractions>()?;
    sub.add_class::<PyTreeShapExplainer>()?;
    sub.add_class::<PyInterventionalTreeShapExplainer>()?;
    sub.add_class::<PyGrfRegressionForest>()?;
    sub.add_class::<PyGrfQuantileForest>()?;
    sub.add_class::<PyGrfCausalForest>()?;
    sub.add_class::<PyGrfIvForest>()?;
    sub.add_class::<PyRidgeLearnerModel>()?;
    sub.add_class::<PyElasticNetLearnerModel>()?;
    sub.add_class::<PyPenalizedLogitLearnerModel>()?;
    sub.add_class::<PySplineGamRegressorModel>()?;
    sub.add_class::<PySplineGamClassifierModel>()?;
    sub.add_class::<PyIsotonicResult>()?;
    sub.add_class::<PyIsotonicCalibrator>()?;

    sub.add_function(wrap_pyfunction!(fit_decision_tree_regressor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_decision_tree_classifier, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_random_forest_regressor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_random_forest_classifier, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hist_gbdt_regressor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hist_gbdt_classifier, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hist_gbdt_survival_cox, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hist_gbdt_survival_aft, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_grf_regression_forest, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_grf_quantile_forest, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_grf_causal_forest, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_grf_causal_forest_with_nuisance, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_grf_iv_forest, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_ridge_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_elastic_net_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_penalized_logit_learner, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_spline_gam_regressor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_spline_gam_classifier, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_isotonic, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_isotonic_calibrator, &sub)?)?;

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.learners", &sub)?;
    Ok(())
}
