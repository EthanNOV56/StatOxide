"""Type stubs for `statoxide.post` (exact AD post-estimation: predictions, comparisons, slopes, hypotheses, datagrid)."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from statoxide import SummaryTable

class PostResult:
    """Frozen post-estimation result handle backed by `so_infer::post::PostResult`."""

    @property
    def estimates(self) -> NDArray[np.float64]: ...
    @property
    def std_errors(self) -> NDArray[np.float64]: ...
    @property
    def statistics(self) -> NDArray[np.float64]: ...
    @property
    def p_values(self) -> NDArray[np.float64]: ...
    @property
    def conf_low(self) -> NDArray[np.float64]: ...
    @property
    def conf_high(self) -> NDArray[np.float64]: ...
    @property
    def row_names(self) -> list[str]: ...
    @property
    def scale(self) -> str: ...
    @property
    def variance_scope(self) -> str: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def weight_kind(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_active(self) -> int: ...
    def vcov(self) -> NDArray[np.float64] | None: ...
    def tidy(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def summary(self) -> SummaryTable: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __len__(self) -> int: ...

class HypothesisResult:
    """Frozen nonlinear hypothesis & Schuirmann TOST result handle backed by `so_infer::post::HypothesisResult`."""

    @property
    def expressions(self) -> list[str]: ...
    @property
    def estimates(self) -> NDArray[np.float64]: ...
    @property
    def std_errors(self) -> NDArray[np.float64]: ...
    @property
    def statistics(self) -> NDArray[np.float64]: ...
    @property
    def p_values(self) -> NDArray[np.float64]: ...
    @property
    def conf_low(self) -> NDArray[np.float64]: ...
    @property
    def conf_high(self) -> NDArray[np.float64]: ...
    @property
    def joint(self) -> dict[str, Any]: ...
    @property
    def jacobian(self) -> NDArray[np.float64]: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def weight_kind(self) -> str: ...
    def vcov(self) -> NDArray[np.float64]: ...
    def tidy(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def summary(self) -> SummaryTable: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __len__(self) -> int: ...

def predictions(
    model: Any,
    newdata: Any,
    *,
    scale: str = "response",
    missing: str | None = None,
    weights: ArrayLike | None = None,
    weight_type: str | None = None,
    conf_level: float = 0.95,
    dist: str | None = None,
    df: float | None = None,
    null_value: float = 0.0,
    equivalence: tuple[float, float] | None = None,
    offset: ArrayLike | None = None,
    compute_vcov: bool | None = None,
) -> PostResult: ...

def avg_predictions(
    model: Any,
    newdata: Any,
    *,
    by: str | Sequence[str] | None = None,
    scale: str = "response",
    missing: str | None = None,
    weights: ArrayLike | None = None,
    weight_type: str | None = None,
    conf_level: float = 0.95,
    dist: str | None = None,
    df: float | None = None,
    null_value: float = 0.0,
    equivalence: tuple[float, float] | None = None,
    offset: ArrayLike | None = None,
) -> PostResult: ...

def comparisons(
    model: Any,
    newdata: Any,
    variable: str,
    *,
    shift: str | float | tuple[float, float] | tuple[str, str] | tuple[bool, bool] | None = None,
    contrast: str = "difference",
    scale: str = "response",
    missing: str | None = None,
    weights: ArrayLike | None = None,
    weight_type: str | None = None,
    conf_level: float = 0.95,
    dist: str | None = None,
    df: float | None = None,
    null_value: float = 0.0,
    equivalence: tuple[float, float] | None = None,
    offset: ArrayLike | None = None,
    compute_vcov: bool | None = None,
) -> PostResult: ...

def avg_comparisons(
    model: Any,
    newdata: Any,
    variable: str,
    *,
    shift: str | float | tuple[float, float] | tuple[str, str] | tuple[bool, bool] | None = None,
    contrast: str = "difference",
    by: str | Sequence[str] | None = None,
    scale: str = "response",
    missing: str | None = None,
    weights: ArrayLike | None = None,
    weight_type: str | None = None,
    conf_level: float = 0.95,
    dist: str | None = None,
    df: float | None = None,
    null_value: float = 0.0,
    equivalence: tuple[float, float] | None = None,
    offset: ArrayLike | None = None,
) -> PostResult: ...

def slopes(
    model: Any,
    newdata: Any,
    variable: str,
    *,
    kind: str = "dydx",
    scale: str = "response",
    missing: str | None = None,
    weights: ArrayLike | None = None,
    weight_type: str | None = None,
    conf_level: float = 0.95,
    dist: str | None = None,
    df: float | None = None,
    null_value: float = 0.0,
    equivalence: tuple[float, float] | None = None,
    offset: ArrayLike | None = None,
    compute_vcov: bool | None = None,
) -> PostResult: ...

def avg_slopes(
    model: Any,
    newdata: Any,
    variable: str,
    *,
    kind: str = "dydx",
    by: str | Sequence[str] | None = None,
    scale: str = "response",
    missing: str | None = None,
    weights: ArrayLike | None = None,
    weight_type: str | None = None,
    conf_level: float = 0.95,
    dist: str | None = None,
    df: float | None = None,
    null_value: float = 0.0,
    equivalence: tuple[float, float] | None = None,
    offset: ArrayLike | None = None,
) -> PostResult: ...

def hypotheses(
    model: Any,
    expressions: str | Sequence[str],
    *,
    conf_level: float = 0.95,
    dist: str | None = None,
    df: float | None = None,
    equivalence: tuple[float, float] | None = None,
) -> HypothesisResult: ...

def datagrid(
    data: Any,
    overrides: Mapping[str, Any] | None = None,
    *,
    model: Any = None,
    mode: str = "mean_or_mode",
    missing: str | None = None,
    weights: ArrayLike | None = None,
    weight_type: str | None = None,
    categorical_columns: Sequence[str] | None = None,
    return_weights: bool | None = None,
) -> dict[str, Any]: ...

__all__ = [
    "HypothesisResult",
    "PostResult",
    "avg_comparisons",
    "avg_predictions",
    "avg_slopes",
    "comparisons",
    "datagrid",
    "hypotheses",
    "predictions",
    "slopes",
]
