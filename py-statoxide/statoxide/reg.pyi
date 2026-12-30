"""Type stubs for `statoxide.reg` (backed by native Rust `so-reg`)."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

from statoxide import SummaryTable
from statoxide.infer import EstimateVec, Sample

class GamResult:
    """Frozen rich result handle for Generalized Additive Models (`fit_gam`)."""

    @property
    def family(self) -> str: ...
    @property
    def link(self) -> str: ...
    @property
    def method(self) -> str: ...
    @property
    def intercept(self) -> float: ...
    @property
    def smooth_coefs(self) -> list[npt.NDArray[np.float64]]: ...
    @property
    def lambdas(self) -> npt.NDArray[np.float64]: ...
    @property
    def edf_total(self) -> float: ...
    @property
    def edf_per_smooth(self) -> npt.NDArray[np.float64]: ...
    @property
    def edf1_per_smooth(self) -> npt.NDArray[np.float64]: ...
    @property
    def fitted(self) -> npt.NDArray[np.float64]: ...
    @property
    def eta(self) -> npt.NDArray[np.float64]: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def deviance(self) -> float: ...
    @property
    def gcv(self) -> float: ...
    @property
    def ubre(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def reml_score(self) -> float | None: ...
    @property
    def ml_score(self) -> float | None: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_param(self) -> int: ...
    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_beta(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_freq(self) -> npt.NDArray[np.float64]: ...
    @property
    def smooth_tests(self) -> list[dict[str, Any]]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def predicted(self) -> npt.NDArray[np.float64] | None: ...
    def predict(
        self,
        x_smooth: Any | None = None,
        *,
        x_param: Any | None = None,
        offset: Any | None = None,
        response_scale: bool = True,
    ) -> npt.NDArray[np.float64]: ...
    def predict_terms(self, x_smooth: Any) -> list[dict[str, Any]]: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self, *, conf_int: bool = True, level: float = 0.95) -> dict[str, Any]: ...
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

class BamResult:
    """Frozen rich result handle for Big Additive Models (`fit_bam`)."""

    @property
    def family(self) -> str: ...
    @property
    def link(self) -> str: ...
    @property
    def method(self) -> str: ...
    @property
    def intercept(self) -> float: ...
    @property
    def smooth_coefs(self) -> list[npt.NDArray[np.float64]]: ...
    @property
    def lambdas(self) -> npt.NDArray[np.float64]: ...
    @property
    def edf_total(self) -> float: ...
    @property
    def edf_per_smooth(self) -> npt.NDArray[np.float64]: ...
    @property
    def edf1_per_smooth(self) -> npt.NDArray[np.float64]: ...
    @property
    def fitted(self) -> npt.NDArray[np.float64]: ...
    @property
    def eta(self) -> npt.NDArray[np.float64]: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def deviance(self) -> float: ...
    @property
    def gcv(self) -> float: ...
    @property
    def ubre(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def reml_score(self) -> float | None: ...
    @property
    def ml_score(self) -> float | None: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_param(self) -> int: ...
    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_beta(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_freq(self) -> npt.NDArray[np.float64]: ...
    @property
    def smooth_tests(self) -> list[dict[str, Any]]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def discrete(self) -> bool: ...
    @property
    def chunk_size(self) -> int: ...
    @property
    def n_discrete_bins(self) -> int: ...
    @property
    def qr_r(self) -> npt.NDArray[np.float64]: ...
    def predict(
        self,
        x_smooth: Any | None = None,
        *,
        x_param: Any | None = None,
        offset: Any | None = None,
        response_scale: bool = True,
    ) -> npt.NDArray[np.float64]: ...
    def predict_terms(self, x_smooth: Any) -> list[dict[str, Any]]: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self, *, conf_int: bool = True, level: float = 0.95) -> dict[str, Any]: ...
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

class LmmResult:
    """Frozen rich result handle for Linear Mixed-Effects Models (`fit_lmm`)."""

    @property
    def beta(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_beta(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, float]]: ...
    @property
    def random_cov(self) -> npt.NDArray[np.float64]: ...
    @property
    def lambda_rel(self) -> npt.NDArray[np.float64]: ...
    @property
    def cov_structure(self) -> str: ...
    @property
    def sigma2(self) -> float: ...
    @property
    def theta(self) -> npt.NDArray[np.float64]: ...
    @property
    def blups(self) -> npt.NDArray[np.float64]: ...
    @property
    def group_ids(self) -> npt.NDArray[np.int64]: ...
    @property
    def fitted_fixed(self) -> npt.NDArray[np.float64]: ...
    @property
    def fitted_conditional(self) -> npt.NDArray[np.float64]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def deviance(self) -> float: ...
    @property
    def reml(self) -> bool: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def icc(self) -> float: ...
    @property
    def r2_marginal(self) -> float: ...
    @property
    def r2_conditional(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_groups(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def col_names(self) -> list[str]: ...
    def re_pca(self, *, tol: float | None = None) -> dict[str, Any]: ...
    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict_fixed(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict_conditional(
        self, x_new: Any, z_new: Any, groups_new: Any
    ) -> npt.NDArray[np.float64]: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self, *, conf_int: bool = True, level: float = 0.95) -> dict[str, Any]: ...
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

class GlmmResult:
    """Frozen rich result handle for Generalized Linear Mixed Models (`fit_glmm`)."""

    @property
    def family(self) -> str: ...
    @property
    def link(self) -> str: ...
    @property
    def approx(self) -> str: ...
    @property
    def n_agq(self) -> int: ...
    @property
    def cov_structure(self) -> str: ...
    @property
    def beta(self) -> npt.NDArray[np.float64]: ...
    @property
    def tau(self) -> float: ...
    @property
    def tau2(self) -> float: ...
    @property
    def blups(self) -> npt.NDArray[np.float64]: ...
    @property
    def blups_mat(self) -> npt.NDArray[np.float64]: ...
    @property
    def group_ids(self) -> npt.NDArray[np.int64]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def random_cov(self) -> npt.NDArray[np.float64]: ...
    @property
    def random_cov_factor(self) -> npt.NDArray[np.float64]: ...
    @property
    def term_random_covs(self) -> list[npt.NDArray[np.float64]]: ...
    @property
    def theta(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def z_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, float]]: ...
    @property
    def zi_beta(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def disp_beta(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def fitted_fixed(self) -> npt.NDArray[np.float64]: ...
    @property
    def fitted_conditional(self) -> npt.NDArray[np.float64]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_groups(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def col_names(self) -> list[str]: ...
    def re_pca(self, *, tol: float | None = None) -> dict[str, Any]: ...
    def predict(
        self,
        x_new: Any,
        *,
        offset: Any | None = None,
        response_scale: bool = True,
    ) -> npt.NDArray[np.float64]: ...
    def predict_fixed(
        self,
        x_new: Any,
        *,
        offset: Any | None = None,
        response_scale: bool = True,
    ) -> npt.NDArray[np.float64]: ...
    def predict_conditional(
        self,
        x_new: Any,
        z_new: Any,
        groups_new: Any,
        *,
        offset: Any | None = None,
        zi_x_new: Any | None = None,
        response_scale: bool = True,
    ) -> npt.NDArray[np.float64]: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self, *, conf_int: bool = True, level: float = 0.95) -> dict[str, Any]: ...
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

class LinearResult:
    """Frozen linear regression result handle returned by `fit_ols`, `fit_ols_formula`, `fit_wls`, and `fit_gls`."""

    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def r_squared(self) -> float: ...
    @property
    def adj_r_squared(self) -> float: ...
    @property
    def f_statistic(self) -> float: ...
    @property
    def f_p_value(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def sigma(self) -> float: ...
    @property
    def rss(self) -> float: ...
    @property
    def tss(self) -> float: ...
    @property
    def ess(self) -> float: ...
    @property
    def df_model(self) -> float: ...
    @property
    def df_resid(self) -> float: ...
    @property
    def rank(self) -> int: ...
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
    def hat_diag(self) -> npt.NDArray[np.float64]: ...
    @property
    def cooks_distance(self) -> npt.NDArray[np.float64]: ...
    @property
    def dffits(self) -> npt.NDArray[np.float64]: ...
    @property
    def studentized_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def vif(self) -> npt.NDArray[np.float64]: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def fitted(self) -> npt.NDArray[np.float64]: ...
    @property
    def col_names(self) -> list[str]: ...
    @property
    def predictions(self) -> dict[str, Any] | None: ...
    @property
    def wald_test(self) -> dict[str, Any] | None: ...
    def summary(self) -> SummaryTable: ...
    def vcov(
        self,
        vcov_kind: str | None = None,
        clusters: Any | None = None,
        max_lags: int | None = None,
        kernel: str = "bartlett",
        small_sample_correction: bool | None = None,
        time_ids: Any | None = None,
        clip_psd: bool = True,
        n_boot: int | None = None,
        seed: int | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def confint(
        self,
        level: float = 0.95,
        vcov_kind: str | None = None,
        clusters: Any | None = None,
        max_lags: int | None = None,
        kernel: str = "bartlett",
        small_sample_correction: bool | None = None,
        time_ids: Any | None = None,
        clip_psd: bool = True,
        n_boot: int | None = None,
        seed: int | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def predict(
        self,
        x_new: Any,
        interval: str | None = None,
        level: float = 0.95,
        new_weights: Any | None = None,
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

class GlmResult:
    """Frozen Generalized Linear Model result handle returned by `fit_glm` and `fit_glm_formula`."""

    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def z_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def mu(self) -> npt.NDArray[np.float64]: ...
    @property
    def eta(self) -> npt.NDArray[np.float64]: ...
    @property
    def deviance(self) -> float: ...
    @property
    def null_deviance(self) -> float: ...
    @property
    def pearson_chi2(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def deviance_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def pearson_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def working_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def rank(self) -> int: ...
    @property
    def df_resid(self) -> float: ...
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
    def col_names(self) -> list[str]: ...
    @property
    def ame(self) -> dict[str, Any] | None: ...
    @property
    def mem(self) -> dict[str, Any] | None: ...
    @property
    def predicted_mean(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def predicted_linear(self) -> npt.NDArray[np.float64] | None: ...
    def summary(self) -> SummaryTable: ...
    def vcov(
        self,
        vcov_kind: str | None = None,
        clusters: Any | None = None,
        max_lags: int | None = None,
        kernel: str = "bartlett",
        small_sample_correction: bool | None = None,
        time_ids: Any | None = None,
        clip_psd: bool = True,
        n_boot: int | None = None,
        seed: int | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def confint(
        self,
        level: float = 0.95,
        vcov_kind: str | None = None,
        clusters: Any | None = None,
        max_lags: int | None = None,
        kernel: str = "bartlett",
        small_sample_correction: bool | None = None,
        time_ids: Any | None = None,
        clip_psd: bool = True,
        n_boot: int | None = None,
        seed: int | None = None,
    ) -> npt.NDArray[np.float64]: ...
    def predict(
        self,
        x_new: Any,
        kind: str = "response",
        offset: Any | None = None,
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

# Linear models & covariance
def fit_ols(
    x: Any,
    y: Any,
    vcov_kind: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    clip_psd: bool = True,
    n_boot: int = 500,
    seed: int = 42,
    col_names: list[str] | None = None,
    x_new: Any | None = None,
    pred_alpha: float = 0.05,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> LinearResult: ...
def fit_ols_formula(
    formula: str,
    data: Any,
    vcov_kind: str = "homoskedastic",
    missing: str = "omit",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    clip_psd: bool = True,
    x_new: Any | None = None,
    pred_alpha: float = 0.05,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
    weights: Any | None = None,
    weight_type: str | None = None,
) -> LinearResult: ...
def fit_wls(
    x: Any,
    y: Any,
    weights: Any,
    col_names: list[str] | None = None,
    vcov_kind: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    clip_psd: bool = True,
    n_boot: int = 500,
    seed: int = 42,
    x_new: Any | None = None,
    pred_alpha: float = 0.05,
    weight_type: str | None = None,
    missing: str | None = None,
) -> LinearResult: ...
def fit_gls(
    x: Any,
    y: Any,
    sigma: Any,
    col_names: list[str] | None = None,
    vcov_kind: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    clip_psd: bool = True,
    n_boot: int = 500,
    seed: int = 42,
    x_new: Any | None = None,
    pred_alpha: float = 0.05,
) -> LinearResult: ...
def fit_glsar(
    x: Any,
    y: Any,
    rho_order: int = 1,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> dict[str, Any]: ...
def compute_cr2_vcov(
    x: Any,
    resid: Any,
    clusters: Any,
    weights: Any | None = None,
) -> dict[str, Any]: ...
def wild_cluster_bootstrap(
    x: Any,
    y: Any,
    clusters: Any,
    coef_idx: int,
    null_val: float = 0.0,
    n_boot: int = 999,
    seed: int = 42,
    weight: str = "rademacher",
    small_sample_correction: bool = True,
) -> dict[str, Any]: ...

# Diagnostics
def breusch_pagan_test(x: Any, resid: Any) -> dict[str, Any]: ...
def white_test(x: Any, resid: Any) -> dict[str, Any]: ...
def durbin_watson(resid: Any) -> float: ...
def breusch_godfrey_test(x: Any, resid: Any, nlags: int = 1) -> dict[str, Any]: ...
def ramsey_reset_test(x: Any, y: Any, max_power: int = 3) -> dict[str, Any]: ...

# GLM & GEE
def fit_glm(
    x: Any,
    y: Any,
    family: str = "gaussian",
    link: str | None = None,
    vcov_kind: str = "homoskedastic",
    scale_method: str = "auto",
    offset: Any | None = None,
    prior_weights: Any | None = None,
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    col_names: list[str] | None = None,
    compute_ame: bool = True,
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    compute_mem: bool = False,
    x_new: Any | None = None,
    offset_new: Any | None = None,
    link_power: float | None = None,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> GlmResult: ...
def fit_glm_formula(
    formula: str,
    data: Any,
    family: str = "gaussian",
    link: str | None = None,
    vcov_kind: str = "homoskedastic",
    scale_method: str = "auto",
    missing: str = "omit",
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    compute_ame: bool = True,
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    compute_mem: bool = False,
    x_new: Any | None = None,
    offset_new: Any | None = None,
    link_power: float | None = None,
    weights: Any | None = None,
    weight_type: str | None = None,
    prior_weights: Any | None = None,
) -> GlmResult: ...
def fit_gee(
    x: Any,
    y: Any,
    groups: Any,
    family: str = "gaussian",
    link: str | None = None,
    corr_kind: str = "exchangeable",
    max_iter: int = 100,
    tol: float = 1e-8,
    col_names: list[str] | None = None,
    x_new: Any | None = None,
    link_power: float | None = None,
) -> dict[str, Any]: ...

# Discrete choice, count & selection
def fit_logit(
    x: Any,
    y: Any,
    ridge: float = 0.0,
    col_names: list[str] | None = None,
    compute_ame: bool = True,
    compute_mem: bool = False,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_probit(
    x: Any,
    y: Any,
    ridge: float = 0.0,
    col_names: list[str] | None = None,
    compute_ame: bool = True,
    compute_mem: bool = False,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_mnlogit(
    x: Any,
    y_classes: Any,
    n_classes: int | None = None,
    ridge: float = 0.0,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_ordered(
    x: Any,
    y_levels: Any,
    link: str = "logit",
    ridge: float = 0.0,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_negbin(
    x: Any,
    y: Any,
    ridge: float = 0.0,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_zip(
    x_count: Any,
    y: Any,
    x_inflate: Any | None = None,
    ridge: float = 0.0,
    x_new: Any | None = None,
    x_inflate_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_zinb(
    x_count: Any,
    y: Any,
    x_inflate: Any | None = None,
    ridge: float = 0.0,
    x_new: Any | None = None,
    x_inflate_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_tobit(
    x: Any,
    y: Any,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    ridge: float = 0.0,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_heckman(
    x_outcome: Any,
    z_select: Any,
    y_outcome: Any,
    selected: Any,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...

# Robust & quantile
def fit_rlm(
    x: Any,
    y: Any,
    norm: str = "huber",
    cov_type: str = "h1",
    scale_estimator: str = "mad",
    update_scale: bool = True,
    tuning: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    col_names: list[str] | None = None,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_mm(
    x: Any,
    y: Any,
    seed: int = 42,
    col_names: list[str] | None = None,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def theil_sen_1d(x: Any, y: Any, alpha: float = 0.05) -> dict[str, Any]: ...
def fit_quantreg(
    x: Any,
    y: Any,
    tau: float = 0.5,
    se_method: str = "powell",
    n_boot: int = 200,
    seed: int = 42,
    tol: float = 1e-10,
    max_iter: int = 200,
    col_names: list[str] | None = None,
    x_new: Any | None = None,
) -> dict[str, Any]: ...

# Mixed effects
def fit_lmm(
    x: Any,
    y: Any,
    z: Any,
    groups: Any,
    reml: bool = True,
    col_names: list[str] | None = None,
    *,
    cov_structure: str = "unstructured",
    rank: int | None = None,
    heterogeneous: bool = False,
    time_coords: Any | None = None,
    alpha: float = 0.05,
    max_iter: int = 300,
) -> LmmResult: ...
def fit_glmm(
    x: Any,
    y: Any,
    groups: Any | None = None,
    family: str = "binomial",
    n_agq: int = 1,
    col_names: list[str] | None = None,
    *,
    z: Any | None = None,
    cov_structure: str = "unstructured",
    rank: int | None = None,
    heterogeneous: bool = False,
    time_coords: Any | None = None,
    random_terms: Any | None = None,
    trials: Any | None = None,
    offset: Any | None = None,
    zi_x: Any | None = None,
    disp_x: Any | None = None,
    approx: str | None = None,
    alpha: float = 0.05,
    max_iter: int = 200,
) -> GlmmResult: ...

# Penalized & nonparametric
def fit_ridge_cv(
    x: Any,
    y: Any,
    lambdas: Any | None = None,
    criterion: str = "gcv",
    fit_intercept: bool = True,
    non_negative: bool = False,
) -> dict[str, Any]: ...
def fit_elastic_net_cv(
    x: Any,
    y: Any,
    lambdas: Any | None = None,
    alpha: float = 1.0,
    n_folds: int = 5,
    seed: int = 42,
    fit_intercept: bool = True,
    non_negative: bool = False,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...
def fit_debiased_lasso(
    x: Any,
    y: Any,
    fit_intercept: bool = True,
    lambda_init: float | None = None,
    lambda_nodewise: float | None = None,
    n_folds: int = 5,
    seed: int = 42,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
) -> dict[str, Any]: ...
def lowess(
    x: Any,
    y: Any,
    frac: float = 0.6666666666666666,
    iters: int = 3,
    degree: int = 1,
) -> dict[str, Any]: ...
def fit_smoothing_spline(
    x: Any,
    y: Any,
    lam: float | None = None,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_gam(
    x_smooths: Any | None,
    y: Any,
    family: str = "gaussian",
    link: str | None = None,
    n_basis: int = 10,
    degree: int = 3,
    lambdas: Any | None = None,
    max_iter: int = 100,
    tol: float = 1e-8,
    x_new: Any | None = None,
    link_power: float | None = None,
    *,
    smooth_terms: Any | None = None,
    x_param: Any | None = None,
    method: str | None = None,
    weights: Any | None = None,
    offset: Any | None = None,
    include_intercept: bool = True,
    alpha: float = 0.05,
    param_names: list[str] | None = None,
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
) -> GamResult: ...
def fit_bam(
    x_smooths: Any | None,
    y: Any,
    *,
    smooth_terms: Any | None = None,
    x_param: Any | None = None,
    family: str = "gaussian",
    link: str | None = None,
    link_power: float | None = None,
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    method: str = "reml",
    lambdas: Any | None = None,
    weights: Any | None = None,
    offset: Any | None = None,
    include_intercept: bool = True,
    discrete: bool = False,
    chunk_size: int = 10_000,
    n_discrete_bins: int = 1000,
    tensor_marginal_bins: int = 100,
    n_basis: int = 10,
    degree: int = 3,
    max_iter: int = 100,
    tol: float = 1e-9,
    alpha: float = 0.05,
    param_names: list[str] | None = None,
) -> BamResult: ...
def parse_gam_formula(formula: str) -> dict[str, Any]: ...

# Hurdle, kernel, constrained/rolling/penalized, beta regression, and inference diagnostics
def fit_hurdle(
    x_count: Any,
    y: Any,
    x_zero: Any | None = None,
    kind: str = "poisson",
    ridge: float = 0.0,
    x_new: Any | None = None,
    x_zero_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_kernel_reg(
    x: Any,
    y: Any,
    x_eval: Any | None = None,
    kind: str = "local_linear",
    kernel: str = "gaussian",
    bandwidth: float | None = None,
) -> dict[str, Any]: ...
def fit_restricted_ls(
    x: Any,
    y: Any,
    r_mat: Any,
    q_vec: Any,
) -> dict[str, Any]: ...
def fit_rolling_ols(
    x: Any,
    y: Any,
    window: int,
    weights: Any | None = None,
    missing: str = "raise",
    min_n_obs: int | None = None,
) -> dict[str, Any]: ...
def fit_recursive_ls(x: Any, y: Any) -> dict[str, Any]: ...
def fit_penalized_logit(
    x: Any,
    y: Any,
    lam: float,
    alpha: float = 1.0,
    fit_intercept: bool = True,
    max_iter: int = 100,
    tol: float = 1e-8,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_ridge(
    x: Any,
    y: Any,
    lam: float,
    fit_intercept: bool = True,
    x_new: Any | None = None,
    non_negative: bool = False,
) -> dict[str, Any]: ...
def solve_ridge_gram(
    xtx: Any,
    xty: Any,
    n: int,
    lam: float,
    x_mean: Any | None = None,
    y_mean: float | None = None,
    non_negative: bool = False,
) -> dict[str, Any]: ...
def solve_ridge_gram_path(
    xtx: Any,
    xty: Any,
    n: int,
    lambdas: Any,
    x_mean: Any | None = None,
    y_mean: float | None = None,
    non_negative: bool = False,
) -> dict[str, Any]: ...
def fit_elastic_net(
    x: Any,
    y: Any,
    lam: float,
    alpha: float = 1.0,
    fit_intercept: bool = True,
    non_negative: bool = False,
    tol: float = 1e-10,
    max_iter: int = 10_000,
    x_new: Any | None = None,
) -> dict[str, Any]: ...
def fit_elastic_net_path(
    x: Any,
    y: Any,
    lambdas: Any | None = None,
    alpha: float = 1.0,
    fit_intercept: bool = True,
    non_negative: bool = False,
    weights: Any | None = None,
    penalty_factors: Any | None = None,
    n_lambdas: int = 100,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> dict[str, Any]: ...
def fit_quantreg_multi(
    x: Any,
    y: Any,
    taus: Any,
    se_method: str = "powell",
    n_boot: int = 200,
    seed: int = 42,
    tol: float = 1e-10,
    max_iter: int = 200,
    col_names: list[str] | None = None,
    x_new: Any | None = None,
) -> list[dict[str, Any]]: ...
def chow_test(x: Any, y: Any, split_idx: int) -> dict[str, Any]: ...
def goldfeld_quandt_test(
    x: Any,
    y: Any,
    split_frac: float = 0.5,
) -> dict[str, Any]: ...
def likelihood_ratio_test(
    ll_full: float,
    ll_restricted: float,
    df_diff: float,
) -> dict[str, Any]: ...
def delta_method(
    params: Any,
    vcov: Any,
    g_or_fn: Any,
    grad_or_fn: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def compute_sandwich_vcov(
    x: Any,
    resid: Any,
    vcov_kind: str = "hc3",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    clip_psd: bool = True,
    weights: Any | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> Any: ...
def compute_sandwich_vcov_from_scores(
    bread: Any,
    scores: Any,
    vcov_kind: str = "hc0",
    df_resid: float | None = None,
    hat_diag: Any | None = None,
    sigma2: float | None = None,
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool | None = None,
    clip_psd: bool = True,
    weights: Any | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> Any: ...
def ols_influence_diagnostics(
    x: Any,
    y: Any,
    weights: Any | None = None,
    weight_type: str | None = None,
) -> dict[str, Any]: ...
def anova_lm_nested(x_models: Any, y: Any) -> dict[str, Any]: ...
def fit_beta_reg(
    x: Any,
    y: Any,
    link: str = "logit",
    max_iter: int = 300,
    tol: float = 1e-8,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
    x_new: Any | None = None,
) -> dict[str, Any]: ...

__all__ = [
    "BamResult",
    "GamResult",
    "GlmResult",
    "GlmmResult",
    "LinearResult",
    "LmmResult",
    "anova_lm_nested",
    "breusch_godfrey_test",
    "breusch_pagan_test",
    "chow_test",
    "compute_cr2_vcov",
    "compute_sandwich_vcov",
    "compute_sandwich_vcov_from_scores",
    "delta_method",
    "durbin_watson",
    "fit_bam",
    "fit_beta_reg",
    "fit_debiased_lasso",
    "fit_elastic_net",
    "fit_elastic_net_cv",
    "fit_elastic_net_path",
    "fit_gam",
    "fit_gee",
    "fit_glm",
    "fit_glm_formula",
    "fit_glmm",
    "fit_gls",
    "fit_glsar",
    "fit_heckman",
    "fit_hurdle",
    "fit_kernel_reg",
    "fit_lmm",
    "fit_logit",
    "fit_mm",
    "fit_mnlogit",
    "fit_negbin",
    "fit_ols",
    "fit_ols_formula",
    "fit_ordered",
    "fit_penalized_logit",
    "fit_probit",
    "fit_quantreg",
    "fit_quantreg_multi",
    "fit_recursive_ls",
    "fit_restricted_ls",
    "fit_ridge",
    "fit_ridge_cv",
    "fit_rlm",
    "fit_rolling_ols",
    "fit_smoothing_spline",
    "fit_tobit",
    "fit_wls",
    "fit_zinb",
    "fit_zip",
    "goldfeld_quandt_test",
    "likelihood_ratio_test",
    "lowess",
    "ols_influence_diagnostics",
    "parse_gam_formula",
    "ramsey_reset_test",
    "solve_ridge_gram",
    "solve_ridge_gram_path",
    "theil_sen_1d",
    "white_test",
    "wild_cluster_bootstrap",
]
