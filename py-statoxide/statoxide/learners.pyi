"""Type stubs for `statoxide.learners` (backed by native Rust `so-learners`)."""

from typing import Any

import numpy as np
import numpy.typing as npt

class DecisionTreeRegressor:
    """Fitted exact weighted CART regression tree."""

    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def apply_leaf_ids(self, x_new: Any) -> npt.NDArray[np.int64]: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def depth(self) -> int: ...
    @property
    def n_leaves(self) -> int: ...
    @property
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class DecisionTreeClassifier:
    """Fitted exact weighted CART binary classification tree."""

    def predict_proba(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict(self, x_new: Any, threshold: float = 0.5) -> npt.NDArray[np.int64]: ...
    def apply_leaf_ids(self, x_new: Any) -> npt.NDArray[np.int64]: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def depth(self) -> int: ...
    @property
    def n_leaves(self) -> int: ...
    @property
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class RandomForestRegressor:
    """Fitted Breiman or Athey-Imbens Honest Random Forest Regressor."""

    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def forest_weights(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def oob_predictions(self) -> npt.NDArray[np.float64]: ...
    @property
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_trees(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class RandomForestClassifier:
    """Fitted Breiman or Athey-Imbens Honest Random Forest Binary Classifier."""

    def predict_proba(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict(self, x_new: Any, threshold: float = 0.5) -> npt.NDArray[np.int64]: ...
    def forest_weights(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def oob_predictions(self) -> npt.NDArray[np.float64]: ...
    @property
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_trees(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class HistGbdtRegressor:
    """Fitted pure-Rust 256-bin Histogram GBDT Regressor."""

    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def n_trees(self) -> int: ...
    @property
    def best_iteration(self) -> int: ...
    @property
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class HistGbdtClassifier:
    """Fitted pure-Rust 256-bin Histogram GBDT Binary Classifier."""

    def predict_proba(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict_raw(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict(self, x_new: Any, threshold: float = 0.5) -> npt.NDArray[np.int64]: ...
    @property
    def n_trees(self) -> int: ...
    @property
    def best_iteration(self) -> int: ...
    @property
    def feature_importances(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class GrfRegressionForest:
    """Fitted Generalized Random Forest Regression Forest with BLB standard errors."""

    def predict(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    def predict_point(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def forest_weights(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def variable_importances(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_trees(self) -> int: ...

class GrfQuantileForest:
    """Fitted Generalized Random Forest Quantile Forest."""

    def predict(
        self,
        x_new: Any,
        quantiles: Any | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def forest_weights(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def split_quantiles(self) -> npt.NDArray[np.float64]: ...
    @property
    def variable_importances(self) -> npt.NDArray[np.float64]: ...

class GrfCausalForest:
    """Fitted Generalized Random Forest Causal Forest (CATE) with BLB standard errors."""

    def predict(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    def predict_point(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def forest_weights(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def variable_importances(self) -> npt.NDArray[np.float64]: ...
    @property
    def global_ate(self) -> float: ...
    @property
    def n_trees(self) -> int: ...
    @property
    def y_hat(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def w_hat(self) -> npt.NDArray[np.float64] | None: ...

class GrfIvForest:
    """Fitted Generalized Random Forest Instrumental Variable Forest (LATE)."""

    def predict(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    def predict_point(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def forest_weights(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def variable_importances(self) -> npt.NDArray[np.float64]: ...
    @property
    def global_late(self) -> float: ...

class RidgeLearnerModel:
    """Fitted SVD closed-form Ridge regression learner."""

    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def lam(self) -> float: ...
    @property
    def effective_df(self) -> float: ...
    @property
    def gcv(self) -> float: ...
    @property
    def loocv(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...

class ElasticNetLearnerModel:
    """Fitted penalized ElasticNet / Lasso regression learner."""

    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def lam(self) -> float: ...
    @property
    def alpha(self) -> float: ...
    @property
    def objective(self) -> float: ...
    @property
    def max_kkt_violation(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...

class PenalizedLogitLearnerModel:
    """Fitted L1/L2 penalized logistic binary classifier learner."""

    def predict_proba(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict(self, x_new: Any, threshold: float = 0.5) -> npt.NDArray[np.int64]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def lam(self) -> float: ...
    @property
    def alpha(self) -> float: ...
    @property
    def objective(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...

class SplineGamRegressorModel:
    """Fitted additive B-spline / natural cubic spline GAM regressor."""

    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def basis_kind(self) -> str: ...
    @property
    def n_basis(self) -> int: ...
    @property
    def degree(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class SplineGamClassifierModel:
    """Fitted additive B-spline / natural cubic spline GAM binary classifier."""

    def predict_proba(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict(self, x_new: Any, threshold: float = 0.5) -> npt.NDArray[np.int64]: ...
    @property
    def basis_kind(self) -> str: ...
    @property
    def n_basis(self) -> int: ...
    @property
    def degree(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

# CART Decision Trees
def fit_decision_tree_regressor(
    x: Any,
    y: Any,
    max_depth: int | None = None,
    min_samples_leaf: int = 5,
    min_samples_split: int = 2,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    honest_split_fraction: float | None = None,
    weights: Any | None = None,
    seed: int = 42,
) -> DecisionTreeRegressor: ...
def fit_decision_tree_classifier(
    x: Any,
    y: Any,
    criterion: str = "gini",
    max_depth: int | None = None,
    min_samples_leaf: int = 5,
    min_samples_split: int = 2,
    max_features: int | None = None,
    min_impurity_decrease: float = 0.0,
    honest_split_fraction: float | None = None,
    weights: Any | None = None,
    seed: int = 42,
) -> DecisionTreeClassifier: ...

# Random Forests
def fit_random_forest_regressor(
    x: Any,
    y: Any,
    n_trees: int = 100,
    max_depth: int | None = None,
    min_samples_leaf: int = 5,
    max_features: int | None = None,
    honesty: bool = True,
    sample_fraction: float = 0.5,
    seed: int = 42,
    min_samples_split: int = 2,
    honesty_fraction: float = 0.5,
    weights: Any | None = None,
) -> RandomForestRegressor: ...
def fit_random_forest_classifier(
    x: Any,
    y: Any,
    n_trees: int = 100,
    criterion: str = "gini",
    max_depth: int | None = None,
    min_samples_leaf: int = 5,
    max_features: int | None = None,
    honesty: bool = True,
    sample_fraction: float = 0.5,
    seed: int = 42,
    min_samples_split: int = 2,
    honesty_fraction: float = 0.5,
    weights: Any | None = None,
) -> RandomForestClassifier: ...

# Histogram GBDT
def fit_hist_gbdt_regressor(
    x: Any,
    y: Any,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_leaves: int = 31,
    max_depth: int | None = None,
    min_samples_leaf: int = 20,
    l2_reg: float = 1.0,
    loss: str = "l2",
    quantile_alpha: float = 0.5,
    monotone_cst: Any | None = None,
    subsample: float = 1.0,
    colsample: float = 1.0,
    seed: int = 42,
    huber_delta: float = 1.0,
    l1_reg: float = 0.0,
    min_child_weight: float = 1e-3,
    min_split_gain: float = 0.0,
    max_bins: int = 255,
    early_stopping_rounds: int | None = None,
    validation_fraction: float = 0.1,
    weights: Any | None = None,
) -> HistGbdtRegressor: ...
def fit_hist_gbdt_classifier(
    x: Any,
    y: Any,
    n_estimators: int = 100,
    learning_rate: float = 0.1,
    max_leaves: int = 31,
    max_depth: int | None = None,
    min_samples_leaf: int = 20,
    l2_reg: float = 1.0,
    monotone_cst: Any | None = None,
    subsample: float = 1.0,
    colsample: float = 1.0,
    seed: int = 42,
    l1_reg: float = 0.0,
    min_child_weight: float = 1e-3,
    min_split_gain: float = 0.0,
    max_bins: int = 255,
    early_stopping_rounds: int | None = None,
    validation_fraction: float = 0.1,
    weights: Any | None = None,
) -> HistGbdtClassifier: ...

# Generalized Random Forests
def fit_grf_regression_forest(
    x: Any,
    y: Any,
    n_trees: int = 200,
    sample_fraction: float = 0.5,
    honesty: bool = True,
    honesty_fraction: float = 0.5,
    min_node_size: int = 5,
    max_depth: int | None = None,
    mtry: int | None = None,
    alpha_imbalance: float = 0.05,
    num_groups: int = 50,
    seed: int = 42,
) -> GrfRegressionForest: ...
def fit_grf_quantile_forest(
    x: Any,
    y: Any,
    quantiles: Any | None = None,
    n_trees: int = 200,
    sample_fraction: float = 0.5,
    honesty: bool = True,
    honesty_fraction: float = 0.5,
    min_node_size: int = 5,
    max_depth: int | None = None,
    mtry: int | None = None,
    alpha_imbalance: float = 0.05,
    num_groups: int = 50,
    seed: int = 42,
) -> GrfQuantileForest: ...
def fit_grf_causal_forest(
    x: Any,
    y: Any,
    w: Any,
    y_hat: Any | None = None,
    w_hat: Any | None = None,
    n_trees: int = 200,
    sample_fraction: float = 0.5,
    honesty: bool = True,
    honesty_fraction: float = 0.5,
    min_node_size: int = 5,
    max_depth: int | None = None,
    mtry: int | None = None,
    alpha_imbalance: float = 0.05,
    num_groups: int = 50,
    seed: int = 42,
) -> GrfCausalForest: ...
def fit_grf_causal_forest_with_nuisance(
    x: Any,
    y: Any,
    w: Any,
    y_learner: Any | None = None,
    w_learner: Any | None = None,
    n_folds: int = 5,
    n_trees: int = 200,
    sample_fraction: float = 0.5,
    honesty: bool = True,
    honesty_fraction: float = 0.5,
    min_node_size: int = 5,
    max_depth: int | None = None,
    mtry: int | None = None,
    alpha_imbalance: float = 0.05,
    num_groups: int = 50,
    seed: int = 42,
) -> GrfCausalForest: ...
def fit_grf_iv_forest(
    x: Any,
    y: Any,
    w: Any,
    z: Any,
    y_hat: Any | None = None,
    w_hat: Any | None = None,
    z_hat: Any | None = None,
    n_trees: int = 200,
    sample_fraction: float = 0.5,
    honesty: bool = True,
    honesty_fraction: float = 0.5,
    min_node_size: int = 5,
    max_depth: int | None = None,
    mtry: int | None = None,
    alpha_imbalance: float = 0.05,
    num_groups: int = 50,
    seed: int = 42,
) -> GrfIvForest: ...

# Penalized linear, logistic, and spline-GAM learners
def fit_ridge_learner(
    x: Any,
    y: Any,
    lam: float | None = None,
    lambdas: Any | None = None,
    criterion: str = "gcv",
    fit_intercept: bool = True,
    weights: Any | None = None,
) -> RidgeLearnerModel: ...
def fit_elastic_net_learner(
    x: Any,
    y: Any,
    alpha: float = 0.5,
    lam: float | None = None,
    lambdas: Any | None = None,
    n_folds: int = 5,
    use_1se: bool = False,
    fit_intercept: bool = True,
    max_iter: int = 10000,
    tol: float = 1e-8,
    weights: Any | None = None,
    seed: int = 42,
) -> ElasticNetLearnerModel: ...
def fit_penalized_logit_learner(
    x: Any,
    y: Any,
    lam: float | None = None,
    lambdas: Any | None = None,
    alpha: float = 0.0,
    n_folds: int = 5,
    fit_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-7,
    weights: Any | None = None,
    seed: int = 42,
) -> PenalizedLogitLearnerModel: ...
def fit_spline_gam_regressor(
    x: Any,
    y: Any,
    basis_kind: str = "bspline",
    n_basis: int = 6,
    degree: int = 3,
    lambdas: Any | None = None,
    max_iter: int = 100,
    tol: float = 1e-7,
    weights: Any | None = None,
) -> SplineGamRegressorModel: ...
def fit_spline_gam_classifier(
    x: Any,
    y: Any,
    basis_kind: str = "bspline",
    n_basis: int = 6,
    degree: int = 3,
    lambdas: Any | None = None,
    max_iter: int = 100,
    tol: float = 1e-7,
    weights: Any | None = None,
    seed: int = 42,
) -> SplineGamClassifierModel: ...

__all__ = [
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "ElasticNetLearnerModel",
    "GrfCausalForest",
    "GrfIvForest",
    "GrfQuantileForest",
    "GrfRegressionForest",
    "HistGbdtClassifier",
    "HistGbdtRegressor",
    "PenalizedLogitLearnerModel",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RidgeLearnerModel",
    "SplineGamClassifierModel",
    "SplineGamRegressorModel",
    "fit_decision_tree_classifier",
    "fit_decision_tree_regressor",
    "fit_elastic_net_learner",
    "fit_grf_causal_forest",
    "fit_grf_causal_forest_with_nuisance",
    "fit_grf_iv_forest",
    "fit_grf_quantile_forest",
    "fit_grf_regression_forest",
    "fit_hist_gbdt_classifier",
    "fit_hist_gbdt_regressor",
    "fit_penalized_logit_learner",
    "fit_random_forest_classifier",
    "fit_random_forest_regressor",
    "fit_ridge_learner",
    "fit_spline_gam_classifier",
    "fit_spline_gam_regressor",
]
