"""Type stubs for `statoxide.survival` (backed by native Rust `so-survival`)."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

from statoxide import SummaryTable

class CoxPhResult:
    """Frozen Cox Proportional Hazards result handle returned by `fit_cox_ph` and `fit_cox_ph_formula`."""

    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def hazard_ratios(self) -> npt.NDArray[np.float64]: ...
    @property
    def se(self) -> npt.NDArray[np.float64]: ...
    @property
    def naive_se(self) -> npt.NDArray[np.float64]: ...
    @property
    def robust_se(self) -> npt.NDArray[np.float64]: ...
    @property
    def naive_vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def robust_vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def z_stats(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def hazard_ratio_conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def null_log_likelihood(self) -> float: ...
    @property
    def concordance(self) -> float: ...
    @property
    def lr_test(self) -> dict[str, Any]: ...
    @property
    def wald_test(self) -> dict[str, Any]: ...
    @property
    def score_test(self) -> dict[str, Any]: ...
    @property
    def baseline_times(self) -> npt.NDArray[np.float64]: ...
    @property
    def baseline_cum_hazard(self) -> npt.NDArray[np.float64]: ...
    @property
    def baseline_centered_cum_hazard(self) -> npt.NDArray[np.float64]: ...
    @property
    def baseline_survival(self) -> npt.NDArray[np.float64]: ...
    @property
    def baseline_hazards(self) -> list[dict[str, Any]]: ...
    @property
    def martingale_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def deviance_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def score_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def schoenfeld_times(self) -> npt.NDArray[np.float64]: ...
    @property
    def schoenfeld_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def scaled_schoenfeld_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def x_mean(self) -> npt.NDArray[np.float64]: ...
    @property
    def feature_names(self) -> list[str]: ...
    @property
    def ties(self) -> str: ...
    @property
    def robust(self) -> bool: ...
    @property
    def n_clusters(self) -> int | None: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_obs_raw(self) -> int: ...
    @property
    def n_active(self) -> int: ...
    @property
    def n_eff(self) -> float: ...
    @property
    def weight_kind(self) -> str: ...
    @property
    def n_events(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def alpha(self) -> float: ...
    @property
    def predicted_partial_hazard(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def predicted_linear_predictor(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def predicted_survival(self) -> npt.NDArray[np.float64] | None: ...
    def summary(self) -> SummaryTable: ...
    def vcov(self) -> npt.NDArray[np.float64]: ...
    def confint(self, level: float = 0.95) -> npt.NDArray[np.float64]: ...
    def predict(
        self,
        x_new: Any,
        kind: str = "risk",
        times: Any | None = None,
        stratum_id: int | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class AftResult:
    """Frozen parametric Accelerated Failure Time result handle returned by `fit_aft` and `fit_aft_formula`."""

    @property
    def family(self) -> str: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float | None: ...
    @property
    def scale(self) -> float: ...
    @property
    def log_scale(self) -> float: ...
    @property
    def shape(self) -> float | None: ...
    @property
    def piecewise_log_hazards(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def shape_params(self) -> dict[str, Any]: ...
    @property
    def params(self) -> npt.NDArray[np.float64]: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def se(self) -> npt.NDArray[np.float64]: ...
    @property
    def z_stats(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_obs_raw(self) -> int: ...
    @property
    def n_active(self) -> int: ...
    @property
    def n_eff(self) -> float: ...
    @property
    def weight_kind(self) -> str: ...
    @property
    def n_events(self) -> int: ...
    @property
    def robust(self) -> bool: ...
    @property
    def n_clusters(self) -> int | None: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def feature_names(self) -> list[str]: ...
    @property
    def alpha(self) -> float: ...
    @property
    def predicted_median(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def predicted_expectation(self) -> list[float | None] | None: ...
    @property
    def predicted_survival(self) -> npt.NDArray[np.float64] | None: ...
    def summary(self) -> SummaryTable: ...
    def vcov(self) -> npt.NDArray[np.float64]: ...
    def confint(self, level: float = 0.95) -> npt.NDArray[np.float64]: ...
    def predict(
        self,
        x_new: Any,
        kind: str = "median",
        times: Any | None = None,
    ) -> Any: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

# Non-parametric survival estimators & K-sample tests
def kaplan_meier(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    ci_method: str = "loglog",
    eval_times: Any | None = None,
    rmst_tau: float | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> dict[str, Any]: ...
def kaplan_meier_life_table(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    ci_method: str = "loglog",
    weight_type: str | None = None,
    missing: str | None = None,
) -> list[dict[str, Any]]: ...
def nelson_aalen(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    eval_times: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> dict[str, Any]: ...
def fleming_harrington(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    eval_times: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> dict[str, Any]: ...
def logrank_test(
    time: Any,
    event: Any,
    groups: Any,
    weight: str = "logrank",
    rho: float = 0.0,
    gamma: float = 0.0,
    strata: Any | None = None,
) -> dict[str, Any]: ...
def logrank_trend_test(
    durations: Any,
    events: Any,
    groups: Any,
    scores: Any | None = None,
    strata: Any | None = None,
    weight: str = "logrank",
    rho: float = 0.0,
    gamma: float = 0.0,
) -> dict[str, Any]: ...

# Semi-parametric Cox PH, time-varying Cox, and ZPH test
def fit_cox_ph(
    time: Any,
    event: Any,
    x: Any,
    ties: str = "efron",
    strata: Any | None = None,
    weights: Any | None = None,
    l1_ratio: float = 0.0,
    penalizer: float = 0.0,
    robust: bool = False,
    clusters: Any | None = None,
    alpha: float = 0.05,
    feature_names: list[str] | None = None,
    max_iter: int = 100,
    tol: float = 1e-9,
    predict_x: Any | None = None,
    predict_times: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> CoxPhResult: ...
def fit_cox_ph_formula(
    formula: str,
    data: Any,
    time_col: str,
    event_col: str,
    ties: str = "efron",
    strata: Any | None = None,
    weights: Any | None = None,
    l1_ratio: float = 0.0,
    penalizer: float = 0.0,
    robust: bool = False,
    clusters: Any | None = None,
    alpha: float = 0.05,
    max_iter: int = 100,
    tol: float = 1e-9,
    predict_x: Any | None = None,
    predict_times: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> CoxPhResult: ...
def fit_cox_time_varying(
    start: Any,
    stop: Any,
    event: Any,
    x: Any,
    ties: str = "efron",
    strata: Any | None = None,
    weights: Any | None = None,
    clusters: Any | None = None,
    alpha: float = 0.05,
    l1_ratio: float = 0.0,
    penalizer: float = 0.0,
    robust: bool = False,
    max_iter: int = 100,
    tol: float = 1e-9,
    feature_names: list[str] | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> dict[str, Any]: ...
def cox_zph_test(
    time: Any,
    event: Any,
    x: Any,
    coef: Any | None = None,
    ties: str = "efron",
    transform: str = "km",
    strata: Any | None = None,
    weights: Any | None = None,
    feature_names: list[str] | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> dict[str, Any]: ...

# Parametric AFT & Royston-Parmar flexible spline models
def fit_aft(
    time: Any | None = None,
    event: Any | None = None,
    x: Any | None = None,
    family: str = "weibull",
    lower_time: Any | None = None,
    upper_time: Any | None = None,
    alpha: float = 0.05,
    feature_names: list[str] | None = None,
    fit_intercept: bool = True,
    weights: Any | None = None,
    ridge: float = 0.0,
    knots: Any | None = None,
    predict_x: Any | None = None,
    predict_times: Any | None = None,
    robust: bool = False,
    clusters: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> AftResult: ...
def fit_aft_formula(
    formula: str,
    data: Any,
    time_col: str,
    event_col: str,
    family: str = "weibull",
    alpha: float = 0.05,
    weights: Any | None = None,
    ridge: float = 0.0,
    knots: Any | None = None,
    robust: bool = False,
    clusters: Any | None = None,
    predict_x: Any | None = None,
    predict_times: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> AftResult: ...
def fit_royston_parmar(
    time: Any,
    event: Any,
    x: Any,
    df: int = 3,
    scale: str = "hazard",
    alpha: float = 0.05,
    feature_names: list[str] | None = None,
    predict_x: Any | None = None,
    predict_times: Any | None = None,
) -> dict[str, Any]: ...

# Competing risks
def aalen_johansen(
    time: Any,
    event: Any,
    event_of_interest: int = 1,
    alpha: float = 0.05,
    eval_times: Any | None = None,
) -> dict[str, Any]: ...
def fit_fine_gray(
    time: Any,
    event: Any,
    x: Any,
    event_of_interest: int = 1,
    alpha: float = 0.05,
    penalizer: float = 0.0,
    l1_ratio: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-9,
    feature_names: list[str] | None = None,
    predict_x: Any | None = None,
    predict_times: Any | None = None,
) -> dict[str, Any]: ...

# Survival evaluation metrics
def concordance_index(time: Any, event: Any, predicted_scores: Any) -> float:
    """Harrell's C-index (higher `predicted_scores` = longer predicted survival)."""

def concordance_index_details(time: Any, event: Any, predicted_scores: Any) -> dict[str, Any]:
    """Harrell's C-index with pair counts (higher `predicted_scores` = longer predicted survival)."""

def uno_c_index(
    train_time: Any,
    train_event: Any,
    test_time: Any,
    test_event: Any,
    risk_scores: Any,
    tau: float | None = None,
) -> float:
    """Uno et al. (2011) IPCW C-index (higher `risk_scores` = higher hazard)."""

def ipcw_brier_score(
    train_time: Any,
    train_event: Any,
    test_time: Any,
    test_event: Any,
    surv_probs: Any,
    eval_time: float,
) -> float: ...
def integrated_brier_score(
    train_time: Any,
    train_event: Any,
    test_time: Any,
    test_event: Any,
    surv_matrix: Any,
    eval_times: Any,
) -> float: ...
def time_dependent_auc(
    train_time: Any,
    train_event: Any,
    test_time: Any,
    test_event: Any,
    risk_scores: Any,
    eval_time: float,
) -> float:
    """IPCW cumulative/dynamic time-dependent ROC-AUC (higher `risk_scores` = higher hazard)."""

__all__ = [
    "AftResult",
    "CoxPhResult",
    "aalen_johansen",
    "concordance_index",
    "concordance_index_details",
    "cox_zph_test",
    "fit_aft",
    "fit_aft_formula",
    "fit_cox_ph",
    "fit_cox_ph_formula",
    "fit_cox_time_varying",
    "fit_fine_gray",
    "fit_royston_parmar",
    "fleming_harrington",
    "integrated_brier_score",
    "ipcw_brier_score",
    "kaplan_meier",
    "kaplan_meier_life_table",
    "logrank_test",
    "logrank_trend_test",
    "nelson_aalen",
    "time_dependent_auc",
    "uno_c_index",
]
