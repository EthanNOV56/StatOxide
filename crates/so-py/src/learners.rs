//! Python bindings (`statoxide.learners`) for `so-learners`.
//!
//! Exposes zero-copy NumPy wrappers with GIL release (`py.detach`) and fitted
//! `#[pyclass]` predictor handles for exact CART Decision Trees, Breiman & Honest
//! Random Forests, 256-bin Histogram GBDT, and Generalized Random Forests
//! (Regression, Quantile, Causal CATE, and Instrumental Variable LATE forests).

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use so_learners::{
    DecisionTreeClassifier, DecisionTreeRegressor, ElasticNetLearner, FittedElasticNet,
    FittedPenalizedLogit, FittedRidge, FittedSplineGamClassifier, FittedSplineGamRegressor,
    ForestConfig, GbdtConfig, GbdtLoss, GrfCausalForest, GrfConfig, GrfIvForest, GrfPrediction,
    GrfQuantileForest, GrfRegressionForest, HistGbdtClassifier, HistGbdtRegressor,
    PenalizedLogitLearner, ProbPredictor, RandomForestClassifier, RandomForestRegressor,
    RidgeLearner, SplineBasisKind, SplineGamLearner, TreeConfig, TreeCriterion, TreeNode,
};
use so_reg::RidgeCvCriterion;

use crate::causal::parse_regressor_opt;
use crate::numpy_bridge::{
    Array1F64, extract_design_2d, extract_i64_vec, mat_to_pyarray2, vec_f64_to_pyarray1,
    vec_i64_to_pyarray1, vec_usize_to_pyarray1,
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

fn parse_gbdt_reg_loss(name: &str, huber_delta: f64, quantile_alpha: f64) -> PyResult<GbdtLoss> {
    match name.to_ascii_lowercase().as_str() {
        "l2" | "squared" | "mse" | "ls" => Ok(GbdtLoss::Squared),
        "huber" => Ok(GbdtLoss::Huber { delta: huber_delta }),
        "quantile" | "pinball" | "l1" => Ok(GbdtLoss::Quantile {
            tau: quantile_alpha,
        }),
        other => Err(PyValueError::new_err(format!(
            "invalid HistGbdtRegressor loss `{other}` (expected 'l2'/'squared', 'huber', or 'quantile')"
        ))),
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
#[pyclass(frozen, name = "HistGbdtRegressor", module = "statoxide.learners")]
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

    #[getter]
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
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
        let out = PyDict::new(py);
        out.set_item("n_trees", self.inner.n_trees())?;
        out.set_item("best_iteration", self.inner.best_iteration())?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        Ok(out)
    }
}

/// Fit a pure-Rust 256-bin leaf-wise Histogram GBDT Regressor (`l2`, `huber`, or `quantile`).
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
) -> PyResult<PyHistGbdtRegressor> {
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
    let cfg = GbdtConfig {
        loss: parse_gbdt_reg_loss(loss, huber_delta, quantile_alpha)?,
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
    };
    let inner = py
        .detach(|| HistGbdtRegressor::fit(xr, ys, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHistGbdtRegressor { inner })
}

/// Fitted 256-bin Histogram GBDT Binary Classifier (`so_learners::HistGbdtClassifier`).
#[pyclass(frozen, name = "HistGbdtClassifier", module = "statoxide.learners")]
struct PyHistGbdtClassifier {
    inner: HistGbdtClassifier,
}

#[pymethods]
impl PyHistGbdtClassifier {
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

    /// Predict raw log-odds margin scores for every row of `x_new`.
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
    fn n_trees(&self) -> usize {
        self.inner.n_trees()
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
        let out = PyDict::new(py);
        out.set_item("n_trees", self.inner.n_trees())?;
        out.set_item("best_iteration", self.inner.best_iteration())?;
        out.set_item(
            "feature_importances",
            PyArray1::from_slice(py, self.inner.feature_importances()),
        )?;
        Ok(out)
    }
}

/// Fit a pure-Rust 256-bin leaf-wise Histogram GBDT Binary Classifier (`LogLoss`).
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
) -> PyResult<PyHistGbdtClassifier> {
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
    let cfg = GbdtConfig {
        loss: GbdtLoss::LogLoss,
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
    };
    let inner = py
        .detach(|| HistGbdtClassifier::fit(xr, ys, ws, &cfg))
        .map_err(so_err_to_py)?;
    Ok(PyHistGbdtClassifier { inner })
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
    sub.add_class::<PyGrfRegressionForest>()?;
    sub.add_class::<PyGrfQuantileForest>()?;
    sub.add_class::<PyGrfCausalForest>()?;
    sub.add_class::<PyGrfIvForest>()?;
    sub.add_class::<PyRidgeLearnerModel>()?;
    sub.add_class::<PyElasticNetLearnerModel>()?;
    sub.add_class::<PyPenalizedLogitLearnerModel>()?;
    sub.add_class::<PySplineGamRegressorModel>()?;
    sub.add_class::<PySplineGamClassifierModel>()?;

    sub.add_function(wrap_pyfunction!(fit_decision_tree_regressor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_decision_tree_classifier, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_random_forest_regressor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_random_forest_classifier, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hist_gbdt_regressor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fit_hist_gbdt_classifier, &sub)?)?;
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

    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("statoxide._core.learners", &sub)?;
    Ok(())
}
