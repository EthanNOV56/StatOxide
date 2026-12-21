"""Type stubs for `statoxide.survival` (backed by native Rust `so-survival`)."""

from typing import Any

# Non-parametric survival estimators & K-sample tests
def kaplan_meier(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    ci_method: str = "loglog",
    eval_times: Any | None = None,
    rmst_tau: float | None = None,
) -> dict[str, Any]: ...
def kaplan_meier_life_table(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    ci_method: str = "loglog",
) -> list[dict[str, Any]]: ...
def nelson_aalen(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    eval_times: Any | None = None,
) -> dict[str, Any]: ...
def fleming_harrington(
    time: Any,
    event: Any,
    weights: Any | None = None,
    alpha: float = 0.05,
    eval_times: Any | None = None,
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
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...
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
    "aalen_johansen",
    "concordance_index",
    "concordance_index_details",
    "cox_zph_test",
    "fit_aft",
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
