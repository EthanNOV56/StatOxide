"""Type stubs for `statoxide` (thin Python surface over native Rust `statoxide._core`)."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from . import bayes as bayes
from . import bayes_dsl as bayes_dsl
from . import causal as causal
from . import dist as dist
from . import formula as formula
from . import infer as infer
from . import learners as learners
from . import linalg as linalg
from . import multivar as multivar
from . import optim as optim
from . import panel as panel
from . import post as post
from . import reg as reg
from . import spatial as spatial
from . import special as special
from . import stats as stats
from . import survey as survey
from . import survival as survival
from . import tsa as tsa

__version__: str

class StatOxideError(RuntimeError):
    """Base exception raised by StatOxide native kernels."""

class SummaryTable:
    """Structured model estimation summary table backed by Rust `so_core::SummaryTable`."""

    @property
    def title(self) -> str: ...
    @property
    def metadata(self) -> list[tuple[str, str]]: ...
    @property
    def rows(self) -> list[dict[str, Any]]: ...
    @property
    def notes(self) -> list[str]: ...
    def to_markdown(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...

class HypothesisTestResult(Mapping[str, Any]):
    """Frozen read-only mapping result handle wrapping Rust `so_core::HypothesisTest`."""

    @property
    def test_name(self) -> str: ...
    @property
    def statistic(self) -> float: ...
    @property
    def p_value(self) -> float: ...
    @property
    def df(self) -> float | None: ...
    @property
    def alternative(self) -> str: ...
    @property
    def estimate(self) -> float | None: ...
    @property
    def null_value(self) -> float | None: ...
    @property
    def conf_int(self) -> dict[str, float] | None: ...
    def reject(self, alpha: float = 0.05) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class TableSummaryResult(Mapping[str, Any]):
    """Frozen read-only mapping handle returned by `ingest_table_summary`."""

    @property
    def nrows(self) -> int: ...
    @property
    def ncols(self) -> int: ...
    @property
    def columns(self) -> list[str]: ...
    @property
    def dtypes(self) -> dict[str, str]: ...
    @property
    def null_counts(self) -> dict[str, int]: ...
    @property
    def categories(self) -> dict[str, list[str]]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

def version() -> str: ...
def ingest_table_summary(data: Any) -> TableSummaryResult: ...
def etable(
    models: Any,
    *,
    names: Sequence[str] | None = None,
    title: str | None = None,
    fmt: str = "console",
    stars: str | bool | None = "default",
    uncertainty: str = "se",
    digits: int = 4,
    vcov: str | Mapping[str, Any] | Sequence[str | Mapping[str, Any] | None] | None = None,
    keep: Sequence[str] | None = None,
    drop: Sequence[str] | None = None,
    rename: Mapping[str, str] | None = None,
    notes: str | Sequence[str] | None = None,
    intercept_pos: str = "first",
    fe_display: str = "checkmark",
) -> str: ...

__all__ = [
    "HypothesisTestResult",
    "StatOxideError",
    "SummaryTable",
    "TableSummaryResult",
    "bayes",
    "bayes_dsl",
    "causal",
    "dist",
    "etable",
    "formula",
    "infer",
    "ingest_table_summary",
    "learners",
    "linalg",
    "multivar",
    "optim",
    "panel",
    "post",
    "reg",
    "spatial",
    "special",
    "stats",
    "survey",
    "survival",
    "tsa",
    "version",
]
