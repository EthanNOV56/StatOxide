"""Type stubs for `statoxide.multivar` (backed by native Rust `so-multivar`)."""

from typing import Any

# PCA, Factor Analysis, CCA, PLS, and FastICA
def fit_pca(
    x: Any,
    n_components: int | None = None,
    center: bool = True,
    scale: bool = False,
    x_new: Any | None = None,
    scores_new: Any | None = None,
    zero_pad_rank_deficient: bool = False,
) -> dict[str, Any]: ...
def fit_randomized_pca(
    x: Any,
    n_components: int,
    n_oversamples: int = 10,
    n_iter: int = 4,
    seed: int = 42,
    x_new: Any | None = None,
    scores_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_probabilistic_pca(
    x: Any,
    n_components: int,
    max_iter: int = 200,
    tol: float = 1e-6,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_sparse_pca(
    x: Any,
    n_components: int,
    alpha: float = 0.1,
    max_iter: int = 100,
    tol: float = 1e-5,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_factor_analysis(
    x: Any,
    n_factors: int,
    method: str = "ml",
    rotation: str = "varimax",
    max_iter: int = 200,
    tol: float = 1e-6,
    score_method: str = "regression",
) -> dict[str, Any]: ...
def fit_cca(
    x: Any,
    y: Any,
    n_components: int | None = None,
    reg_x: float = 0.0,
    reg_y: float = 0.0,
    x_new: Any | None = None,
    y_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_pls(
    x: Any,
    y: Any,
    n_components: int = 2,
    scale: bool = True,
    max_iter: int = 500,
    tol: float = 1e-12,
    x_new: Any | None = None,
    y_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_fast_ica(
    x: Any,
    n_components: int | None = None,
    algorithm: str = "parallel",
    fun: str = "logcosh",
    whiten: bool = True,
    max_iter: int = 200,
    tol: float = 1e-4,
    seed: int = 42,
    x_new: Any | None = None,
    fun_alpha: float = 1.0,
) -> dict[str, Any]: ...

# Lavaan-style Structural Equation Modeling
def fit_sem(
    formula: str,
    data: Any | None = None,
    sample_cov: Any | None = None,
    n_obs: int | None = None,
    var_names: list[str] | None = None,
    estimator: str = "ml",
    se: str = "expected",
    max_iter: int = 500,
    tol: float = 1e-7,
    std_lv: bool = False,
) -> dict[str, Any]: ...

# Multivariate hypothesis tests
def hotelling_t2_1samp(x: Any, mu0: Any) -> dict[str, Any]: ...
def hotelling_t2_2samp(x: Any, y: Any) -> dict[str, Any]: ...
def manova(x: Any, groups: Any) -> dict[str, Any]: ...
def box_m_test(x: Any, groups: Any | None = None) -> dict[str, Any]: ...
def mardia_normality_test(x: Any) -> dict[str, Any]: ...
def henze_zirkler_test(x: Any) -> dict[str, Any]: ...

# Discriminant analysis & Gaussian mixture models
def fit_lda(
    x: Any,
    y: Any,
    x_new: Any | None = None,
    shrinkage: float | None = None,
) -> dict[str, Any]: ...
def fit_qda(
    x: Any,
    y: Any,
    x_new: Any | None = None,
    reg_param: float = 0.0,
) -> dict[str, Any]: ...
def fit_gmm(
    x: Any,
    n_components: int,
    cov_type: str = "full",
    max_iter: int = 200,
    tol: float = 1e-5,
    n_init: int = 3,
    seed: int = 42,
    reg_covar: float = 1e-6,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def gmm_score_samples(
    x: Any,
    weights: Any,
    means: Any,
    covariances: Any,
    cov_type: str = "full",
) -> Any: ...

# High-dimensional shrinkage covariance & graphical lasso
def ledoit_wolf_cov(x: Any, ddof: int | None = None) -> dict[str, Any]:
    """Analytical Ledoit-Wolf (2004) optimal shrinkage covariance estimator.

    Uses the ML `1/n` convention by default (`ddof=None` or `0`), or the unbiased
    `1/(n - 1)` convention when `ddof=1`. Returns a dict with keys ``covariance``
    (`(p, p)` array), ``shrinkage`` (`float` in `[0, 1]`), and ``target_scale``
    (`float`, `tr(S) / p`). On `p = 1`, exact/numerical isotropy (`S = mu * I_p`),
    or all-constant columns, canonically reports ``shrinkage = 1.0`` (the continuous
    limit as anisotropy approaches `0+`, preserving non-singular Woodbury diagonal
    shifts; ``scikit-learn`` reports ``0.0`` while returning the same covariance).
    """

def ledoit_wolf_cov_low_rank(x: Any, ddof: int | None = None) -> dict[str, Any]: ...
def sample_cov_low_rank(x: Any, ddof: int = 1) -> Any: ...
def ledoit_wolf_cov_pairwise_nan(
    x: Any,
    min_periods: int = 2,
    ddof: int | None = None,
    low_overlap: str | None = None,
) -> dict[str, Any]: ...
def ewma_cov(
    x: Any,
    half_life: float,
    diag_shrinkage: float = 0.0,
) -> Any: ...
def oas_cov(x: Any) -> dict[str, Any]:
    """Oracle Approximating Shrinkage (Chen et al. 2010 Eq. 23, ML `1/n` convention).

    Includes the exact finite-`p` `(1 - 2/p)` and `(n + 1 - 2/p)` terms (whereas
    ``scikit-learn`` drops the `2/p` terms). Returns a dict with keys ``covariance``,
    ``shrinkage``, and ``target_scale``. On `p = 1`, exact/numerical isotropy, or
    all-constant columns, canonically reports ``shrinkage = 1.0`` (the continuous limit
    as anisotropy approaches `0+`, vs. ``scikit-learn``'s ``0.0``).
    """

def graphical_lasso(
    sample_cov: Any,
    alpha: float,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> dict[str, Any]: ...

# Copulas
def pseudo_observations(x: Any) -> Any: ...
def fit_bivariate_copula(
    u: Any,
    v: Any,
    family: str = "clayton",
    method: str = "mle",
    n_samples: int | None = None,
    seed: int = 42,
) -> dict[str, Any]: ...
def bivariate_copula_h_func(
    u: Any,
    v: Any,
    family: str = "clayton",
    theta: float | None = None,
    rho: float | None = None,
    df: float | None = None,
) -> Any: ...
def bivariate_copula_h_inv(
    p: Any,
    v: Any,
    family: str = "clayton",
    theta: float | None = None,
    rho: float | None = None,
    df: float | None = None,
) -> Any: ...
def fit_gaussian_copula(
    u: Any,
    n_samples: int | None = None,
    seed: int = 42,
) -> dict[str, Any]: ...
def fit_student_t_copula(
    u: Any,
    n_samples: int | None = None,
    seed: int = 42,
) -> dict[str, Any]: ...
def fit_vine_copula(
    u: Any,
    structure: str = "r_vine",
    criterion: str = "aic",
    families: list[str] | None = None,
    n_samples: int | None = None,
    seed: int = 42,
) -> dict[str, Any]: ...

# Extreme Value Theory
def fit_gev(
    x: Any,
    method: str = "mle",
    return_periods: Any | None = None,
    alpha: float = 0.05,
    profile_ci: bool = False,
) -> dict[str, Any]: ...
def fit_gpd(
    x: Any,
    threshold: float,
    method: str = "mle",
    return_periods: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def mean_residual_life(
    x: Any,
    thresholds: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def hill_estimator(x: Any, k: int) -> dict[str, Any]: ...
def pickands_estimator(x: Any, k: int) -> dict[str, Any]: ...

__all__ = [
    "bivariate_copula_h_func",
    "bivariate_copula_h_inv",
    "box_m_test",
    "ewma_cov",
    "fit_bivariate_copula",
    "fit_cca",
    "fit_factor_analysis",
    "fit_fast_ica",
    "fit_gaussian_copula",
    "fit_gev",
    "fit_gmm",
    "fit_gpd",
    "fit_lda",
    "fit_pca",
    "fit_pls",
    "fit_probabilistic_pca",
    "fit_qda",
    "fit_randomized_pca",
    "fit_sem",
    "fit_sparse_pca",
    "fit_student_t_copula",
    "fit_vine_copula",
    "gmm_score_samples",
    "graphical_lasso",
    "henze_zirkler_test",
    "hill_estimator",
    "hotelling_t2_1samp",
    "hotelling_t2_2samp",
    "ledoit_wolf_cov",
    "ledoit_wolf_cov_low_rank",
    "ledoit_wolf_cov_pairwise_nan",
    "manova",
    "mardia_normality_test",
    "mean_residual_life",
    "oas_cov",
    "pickands_estimator",
    "pseudo_observations",
    "sample_cov_low_rank",
]
