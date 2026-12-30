"""Type stubs for `statoxide.dist` (backed by native Rust `so-dist`)."""

from typing import Any

def eval_continuous(
    name: str,
    params: dict[str, Any],
    x: Any,
    probs: Any | None = None,
) -> dict[str, Any]: ...
def eval_discrete(
    name: str,
    params: dict[str, Any],
    k: Any,
    probs: Any | None = None,
) -> dict[str, Any]: ...
def eval_multivariate(
    name: str,
    params: dict[str, Any],
    x: Any,
) -> dict[str, Any]: ...
def sample_continuous(
    name: str,
    params: dict[str, Any],
    n_samples: int,
    seed: int = 42,
) -> Any: ...
def sample_discrete(
    name: str,
    params: dict[str, Any],
    n_samples: int,
    seed: int = 42,
) -> Any: ...
def sample_multivariate(
    name: str,
    params: dict[str, Any],
    n_samples: int,
    seed: int = 42,
) -> Any: ...
def bijector_forward(
    kind: str,
    z: Any,
    low: float | None = None,
    high: float | None = None,
    dim: int | None = None,
) -> dict[str, Any]: ...
def bijector_inverse(
    kind: str,
    x: Any,
    low: float | None = None,
    high: float | None = None,
    dim: int | None = None,
) -> Any: ...
def lkj_log_normalizer(dim: int, eta: float) -> float: ...
def eval_truncated(
    base_name: str,
    base_params: dict[str, Any],
    lo: float,
    hi: float,
    x: Any,
    probs: Any | None = None,
) -> dict[str, Any]: ...
def sample_truncated(
    base_name: str,
    base_params: dict[str, Any],
    lo: float,
    hi: float,
    n_samples: int,
    seed: int = 42,
) -> Any: ...
def eval_censored(
    base_name: str,
    base_params: dict[str, Any],
    x: Any,
    lo: float | None = None,
    hi: float | None = None,
    probs: Any | None = None,
) -> dict[str, Any]: ...
def sample_censored(
    base_name: str,
    base_params: dict[str, Any],
    n_samples: int,
    lo: float | None = None,
    hi: float | None = None,
    seed: int = 42,
) -> Any: ...
def eval_mixture(
    components: Any,
    weights: Any,
    x: Any,
    probs: Any | None = None,
) -> dict[str, Any]: ...
def sample_mixture(
    components: Any,
    weights: Any,
    n_samples: int,
    seed: int = 42,
) -> Any: ...

__all__ = [
    "bijector_forward",
    "bijector_inverse",
    "eval_censored",
    "eval_continuous",
    "eval_discrete",
    "eval_mixture",
    "eval_multivariate",
    "eval_truncated",
    "lkj_log_normalizer",
    "sample_censored",
    "sample_continuous",
    "sample_discrete",
    "sample_mixture",
    "sample_multivariate",
    "sample_truncated",
]
