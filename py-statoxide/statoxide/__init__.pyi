"""Type stubs for `statoxide` (thin Python surface over native Rust `statoxide._core`)."""

from collections.abc import Mapping, Sequence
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

def version() -> str: ...
def ingest_table_summary(data: Any) -> dict[str, Any]: ...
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
    "StatOxideError",
    "SummaryTable",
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
