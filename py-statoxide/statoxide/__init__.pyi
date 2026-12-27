"""Type stubs for `statoxide` (thin Python surface over native Rust `statoxide._core`)."""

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
from . import reg as reg
from . import special as special
from . import stats as stats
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

__all__ = [
    "StatOxideError",
    "SummaryTable",
    "bayes",
    "bayes_dsl",
    "causal",
    "dist",
    "formula",
    "infer",
    "ingest_table_summary",
    "learners",
    "linalg",
    "multivar",
    "optim",
    "panel",
    "reg",
    "special",
    "stats",
    "survival",
    "tsa",
    "version",
]
