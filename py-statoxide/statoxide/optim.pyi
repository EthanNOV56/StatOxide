"""Type stubs for `statoxide.optim` (backed by native Rust `so-optim`)."""

from collections.abc import Callable
from typing import Any

def brent_root(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float: ...
def brent_min(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> tuple[float, float]: ...
def golden_section_min(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> tuple[float, float]: ...
def nelder_mead(
    func: Callable[[Any], float],
    x0: Any,
    tol: float = 1e-8,
    max_iter: int = 2000,
) -> dict[str, Any]: ...
def powell(
    func: Callable[[Any], float],
    x0: Any,
    tol: float = 1e-8,
    max_iter: int = 2000,
) -> dict[str, Any]: ...
def minimize_bfgs(
    func: Callable[[Any], float],
    x0: Any,
    grad: Callable[[Any], Any] | None = None,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> dict[str, Any]: ...
def minimize_lbfgs(
    func: Callable[[Any], float],
    x0: Any,
    grad: Callable[[Any], Any] | None = None,
    m: int = 10,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> dict[str, Any]: ...
def minimize_lbfgs_b(
    func: Callable[[Any], float],
    x0: Any,
    lower: Any | None = None,
    upper: Any | None = None,
    grad: Callable[[Any], Any] | None = None,
    m: int = 10,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> dict[str, Any]: ...
def minimize_trust_region_ncg(
    func: Callable[[Any], float],
    grad: Callable[[Any], Any],
    hvp: Callable[[Any, Any], Any],
    x0: Any,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> dict[str, Any]: ...
def minimize_levenberg_marquardt(
    residuals: Callable[[Any], Any],
    x0: Any,
    jacobian: Callable[[Any], Any] | None = None,
    tol: float = 1e-10,
    max_iter: int = 500,
) -> dict[str, Any]: ...
def project_simplex(v: Any, radius: float = 1.0) -> Any: ...
def project_box_simplex(v: Any, lb: Any, ub: Any, target_sum: float = 1.0) -> Any: ...
def compute_lambda_max(
    x: Any,
    y: Any,
    alpha: float = 1.0,
    standardize: bool = False,
    fit_intercept: bool = True,
    weights: Any | None = None,
) -> float: ...
def solve_elastic_net_cd(
    x: Any,
    y: Any,
    lam: float,
    alpha: float = 1.0,
    standardize: bool = False,
    fit_intercept: bool = True,
    non_negative: bool = False,
    weights: Any | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...
def solve_elastic_net_gram_cd(
    xtx: Any,
    xty: Any,
    n: int,
    lam: float,
    alpha: float = 1.0,
    fit_intercept: bool | None = None,
    non_negative: bool = False,
    x_mean: Any | None = None,
    y_mean: float | None = None,
    warm_start: Any | None = None,
    penalty_factors: Any | None = None,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...
def solve_elastic_net_path(
    x: Any,
    y: Any,
    lambdas: Any,
    alpha: float = 1.0,
    standardize: bool = False,
    fit_intercept: bool = True,
    non_negative: bool = False,
    weights: Any | None = None,
    tol: float = 1e-8,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...
def solve_elastic_net_gram_path(
    xtx: Any,
    xty: Any,
    n: int,
    lambdas: Any,
    alpha: float = 1.0,
    fit_intercept: bool | None = None,
    non_negative: bool = False,
    x_mean: Any | None = None,
    y_mean: float | None = None,
    penalty_factors: Any | None = None,
    tol: float = 1e-8,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...
def solve_non_negative_gram_ridge_active_set(
    g_psd: Any,
    xty: Any,
    n: int,
    lam: float,
    init_coef: Any | None = None,
    tol: float = 1e-12,
) -> Any: ...
def minimize_fista(
    func: Callable[[Any], float],
    grad: Callable[[Any], Any] | None,
    prox: Callable[[Any, float], Any],
    x0: Any,
    step_size: float = 1.0,
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> dict[str, Any]: ...
def solve_lp(
    c: Any,
    a: Any,
    b: Any,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, Any]: ...
def solve_quantile_lp(
    x: Any,
    y: Any,
    tau: float,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, Any]: ...
def solve_qp(
    h: Any,
    c: Any,
    a_eq: Any | None = None,
    b_eq: Any | None = None,
    g_ineq: Any | None = None,
    h_ineq: Any | None = None,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> dict[str, Any]: ...
def solve_woodbury_admm_qp(
    diag_q: Any,
    c: Any,
    low_rank_b: Any | None = None,
    gamma: float = 1.0,
    l1_weight: Any | None = None,
    l1_center: Any | None = None,
    lb: Any | None = None,
    ub: Any | None = None,
    a_mat: Any | None = None,
    a_lo: Any | None = None,
    a_hi: Any | None = None,
    rho: float | None = None,
    alpha_relax: float = 1.6,
    tol: float = 1e-7,
    max_iter: int = 1200,
    adaptive_rho: bool = True,
    warm_start: dict[str, Any] | None = None,
) -> dict[str, Any]: ...
def solve_log_barrier_qp(
    q: Any,
    b: Any,
    tol: float = 1e-10,
    max_newton_iter: int = 100,
    max_ccd_iter: int = 5000,
) -> dict[str, Any]: ...

__all__ = [
    "brent_min",
    "brent_root",
    "compute_lambda_max",
    "golden_section_min",
    "minimize_bfgs",
    "minimize_fista",
    "minimize_lbfgs",
    "minimize_lbfgs_b",
    "minimize_levenberg_marquardt",
    "minimize_trust_region_ncg",
    "nelder_mead",
    "powell",
    "project_box_simplex",
    "project_simplex",
    "solve_elastic_net_cd",
    "solve_elastic_net_gram_cd",
    "solve_elastic_net_gram_path",
    "solve_elastic_net_path",
    "solve_log_barrier_qp",
    "solve_lp",
    "solve_non_negative_gram_ridge_active_set",
    "solve_qp",
    "solve_quantile_lp",
    "solve_woodbury_admm_qp",
]
