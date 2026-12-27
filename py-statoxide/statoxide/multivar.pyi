"""Type stubs for `statoxide.multivar` (backed by native Rust `so-multivar`)."""

from typing import Any

import numpy as np
import numpy.typing as npt

from statoxide import SummaryTable

class PcaResult:
    """Frozen Principal Component Analysis result handle returned by `fit_pca`."""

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
    def kept_rows(self) -> npt.NDArray[np.intp] | None: ...
    @property
    def n_features(self) -> int: ...
    @property
    def n_components(self) -> int: ...
    @property
    def center(self) -> bool: ...
    @property
    def standardize(self) -> bool: ...
    @property
    def components(self) -> npt.NDArray[np.float64]: ...
    @property
    def explained_variance(self) -> npt.NDArray[np.float64]: ...
    @property
    def explained_variance_ratio(self) -> npt.NDArray[np.float64]: ...
    @property
    def total_variance(self) -> float: ...
    @property
    def singular_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def scores(self) -> npt.NDArray[np.float64]: ...
    @property
    def loadings(self) -> npt.NDArray[np.float64]: ...
    @property
    def mean(self) -> npt.NDArray[np.float64]: ...
    @property
    def scale(self) -> npt.NDArray[np.float64]: ...
    @property
    def transformed(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def reconstructed(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def inverse_transformed(self) -> npt.NDArray[np.float64] | None: ...
    def transform(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def inverse_transform(self, scores_new: Any) -> npt.NDArray[np.float64]: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

class SemResult:
    """Frozen Structural Equation Modeling result handle returned by `fit_sem`."""

    @property
    def n_obs(self) -> int: ...
    @property
    def n_observed(self) -> int: ...
    @property
    def n_latent(self) -> int: ...
    @property
    def n_free_params(self) -> int: ...
    @property
    def estimator(self) -> str: ...
    @property
    def se(self) -> str: ...
    @property
    def observed_vars(self) -> list[str]: ...
    @property
    def latent_vars(self) -> list[str]: ...
    @property
    def params(self) -> list[dict[str, Any]]: ...
    @property
    def free_theta(self) -> npt.NDArray[np.float64]: ...
    @property
    def param_vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def sample_cov(self) -> npt.NDArray[np.float64]: ...
    @property
    def implied_cov(self) -> npt.NDArray[np.float64]: ...
    @property
    def ram_a(self) -> npt.NDArray[np.float64]: ...
    @property
    def ram_s(self) -> npt.NDArray[np.float64]: ...
    @property
    def discrepancy(self) -> float: ...
    @property
    def fit_indices(self) -> dict[str, Any]: ...
    @property
    def chi2(self) -> float: ...
    @property
    def df(self) -> int: ...
    @property
    def p_value(self) -> float: ...
    @property
    def baseline_chi2(self) -> float: ...
    @property
    def baseline_df(self) -> int: ...
    @property
    def cfi(self) -> float: ...
    @property
    def tli(self) -> float: ...
    @property
    def rmsea(self) -> float: ...
    @property
    def rmsea_ci_lower(self) -> float: ...
    @property
    def rmsea_ci_upper(self) -> float: ...
    @property
    def srmr(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def sb_scaling_factor(self) -> float | None: ...
    @property
    def sb_chi2(self) -> float | None: ...
    @property
    def sb_p_value(self) -> float | None: ...
    @property
    def modification_indices(self) -> list[dict[str, Any]]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

# PCA, Factor Analysis, CCA, PLS, and FastICA
def fit_pca(
    x: Any,
    n_components: int | None = None,
    center: bool = True,
    scale: bool = False,
    x_new: Any | None = None,
    scores_new: Any | None = None,
    zero_pad_rank_deficient: bool = False,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> PcaResult: ...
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
) -> SemResult: ...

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
    "PcaResult",
    "SemResult",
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
