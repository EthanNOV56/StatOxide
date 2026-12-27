"""Type stubs for `statoxide.tsa` (backed by native Rust `so-tsa`)."""

from typing import Any

import numpy as np
import numpy.typing as npt

from statoxide import SummaryTable

class ArimaResult:
    """Frozen ARIMA / SARIMAX result handle returned by `fit_arima` and `fit_auto_arima`."""

    @property
    def order(self) -> tuple[int, int, int]: ...
    @property
    def seasonal_order(self) -> tuple[int, int, int, int]: ...
    @property
    def has_constant(self) -> bool: ...
    @property
    def constant(self) -> float | None: ...
    @property
    def exog_coefs(self) -> npt.NDArray[np.float64]: ...
    @property
    def ar_coefs(self) -> npt.NDArray[np.float64]: ...
    @property
    def ma_coefs(self) -> npt.NDArray[np.float64]: ...
    @property
    def sar_coefs(self) -> npt.NDArray[np.float64]: ...
    @property
    def sma_coefs(self) -> npt.NDArray[np.float64]: ...
    @property
    def sigma2(self) -> float: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def params(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def z_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def aicc(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def standardized_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def converged(self) -> bool: ...
    @property
    def forecast_result(self) -> dict[str, Any] | None: ...
    def summary(self) -> SummaryTable: ...
    def forecast(
        self,
        steps: int | None = None,
        alpha: float = 0.05,
        exog_future: Any | None = None,
    ) -> dict[str, Any]: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

class GarchResult:
    """Frozen GARCH-family volatility result handle returned by `fit_garch`."""

    @property
    def param_names(self) -> list[str]: ...
    @property
    def params(self) -> npt.NDArray[np.float64]: ...
    @property
    def mean_params(self) -> npt.NDArray[np.float64]: ...
    @property
    def vol_params(self) -> npt.NDArray[np.float64]: ...
    @property
    def dist_params(self) -> npt.NDArray[np.float64]: ...
    @property
    def robust_std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def classical_std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_robust(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_classical(self) -> npt.NDArray[np.float64]: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def conditional_volatility(self) -> npt.NDArray[np.float64]: ...
    @property
    def standardized_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def backcast_variance(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def forecast(self) -> dict[str, Any] | None: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

class VarResult:
    """Frozen reduced-form VAR(p) result handle returned by `fit_var`."""

    @property
    def n_vars(self) -> int: ...
    @property
    def lags(self) -> int: ...
    @property
    def trend(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def df_resid(self) -> int: ...
    @property
    def intercept(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def trend_coefs(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def coefs_ar(self) -> npt.NDArray[np.float64]: ...
    @property
    def coef_matrix(self) -> npt.NDArray[np.float64]: ...
    @property
    def ztz_inv(self) -> npt.NDArray[np.float64]: ...
    @property
    def sigma(self) -> npt.NDArray[np.float64]: ...
    @property
    def sigma_mle(self) -> npt.NDArray[np.float64]: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def companion_eigenvalues(self) -> list[complex]: ...
    @property
    def max_modulus(self) -> float: ...
    @property
    def is_stable(self) -> bool: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def hqic(self) -> float: ...
    @property
    def fpe(self) -> float: ...
    @property
    def forecast(self) -> dict[str, Any] | None: ...
    @property
    def irf(self) -> dict[str, Any] | None: ...
    @property
    def oirf(self) -> dict[str, Any] | None: ...
    @property
    def fevd(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def granger(self) -> list[dict[str, Any]] | None: ...
    def summary(self) -> SummaryTable: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

# Autocorrelation, diagnostics, unit roots & cointegration
def acf(x: Any, nlags: int = 20, adjusted: bool = False) -> dict[str, Any]: ...
def pacf(x: Any, nlags: int = 20) -> npt.NDArray[np.float64]: ...
def ccf(x: Any, y: Any, nlags: int = 20) -> npt.NDArray[np.float64]: ...
def ljung_box_test(x: Any, lags: int = 10, model_df: int = 0) -> dict[str, Any]: ...
def box_pierce_test(x: Any, lags: int = 10, model_df: int = 0) -> dict[str, Any]: ...
def arch_lm_test(resid: Any, lags: int = 5) -> dict[str, Any]: ...
def adf_test(
    x: Any,
    trend: str = "c",
    lag_rule: str = "aic",
    max_lags: int | None = None,
    lags: int | None = None,
) -> dict[str, Any]: ...
def kpss_test(x: Any, trend: str = "c", lags: int | None = None) -> dict[str, Any]: ...
def phillips_perron_test(x: Any, trend: str = "c", lags: int | None = None) -> dict[str, Any]: ...
def df_gls_test(
    x: Any,
    trend: str = "c",
    lag_rule: str = "aic",
    max_lags: int | None = None,
    lags: int | None = None,
) -> dict[str, Any]: ...
def zivot_andrews_test(
    x: Any,
    break_kind: str = "c",
    lag_rule: str = "aic",
    max_lags: int | None = None,
    lags: int | None = None,
    trim: float = 0.15,
) -> dict[str, Any]: ...
def variance_ratio_test(x: Any, period: int = 2) -> dict[str, Any]: ...
def engle_granger_test(
    y: Any,
    x: Any,
    trend: str = "c",
    lag_rule: str = "aic",
    max_lags: int | None = None,
    lags: int | None = None,
) -> dict[str, Any]: ...
def bds_test(
    x: Any,
    max_dim: int = 2,
    epsilon: float | None = None,
    distance: float = 1.5,
) -> dict[str, Any]: ...
def yule_walker(
    x: Any,
    order: int = 1,
    adjusted: bool = False,
    demean: bool = True,
) -> dict[str, Any]: ...
def burg(x: Any, order: int = 1, demean: bool = True) -> dict[str, Any]: ...
def andrews_bandwidth(u: Any, kernel: str = "bartlett") -> float: ...
def phillips_ouliaris_test(
    y: Any,
    x: Any,
    trend: str = "c",
    test_type: str = "zt",
    lags: float | None = None,
    kernel: str = "bartlett",
    bandwidth: float | None = None,
) -> dict[str, Any]: ...
def fit_dols(
    y: Any,
    x: Any,
    trend: str = "c",
    lags: int | None = None,
    leads: int | None = None,
    kernel: str = "bartlett",
    bandwidth: float | None = None,
    df_adjust: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_fmols(
    y: Any,
    x: Any,
    trend: str = "c",
    kernel: str = "bartlett",
    bandwidth: float | None = None,
    df_adjust: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_ccr(
    y: Any,
    x: Any,
    trend: str = "c",
    kernel: str = "bartlett",
    bandwidth: float | None = None,
    df_adjust: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]: ...

# Decomposition, macro filters & spectral density
def classical_decompose(x: Any, period: int, kind: str = "additive") -> dict[str, Any]: ...
def stl_decompose(
    x: Any,
    period: int,
    seasonal: int = 7,
    trend: int | None = None,
    low_pass: int | None = None,
    seasonal_deg: int = 1,
    trend_deg: int = 1,
    low_pass_deg: int = 1,
    robust: bool = True,
    inner_iter: int | None = None,
    outer_iter: int | None = None,
) -> dict[str, Any]: ...
def mstl_decompose(
    x: Any,
    periods: Any,
    iterate: int = 2,
    robust: bool = True,
    seasonal: int = 7,
) -> dict[str, Any]: ...
def hp_filter(x: Any, lam: float = 1600.0) -> dict[str, Any]: ...
def bk_filter(
    x: Any,
    low: float = 6.0,
    high: float = 32.0,
    k: int = 12,
) -> npt.NDArray[np.float64]: ...
def cf_filter(
    x: Any,
    low: float = 6.0,
    high: float = 32.0,
    drift: bool = True,
) -> dict[str, Any]: ...
def hamilton_filter(x: Any, h: int = 8, p: int = 4) -> dict[str, Any]: ...
def periodogram(x: Any) -> dict[str, Any]: ...
def welch_psd(x: Any, nperseg: int = 256, noverlap: int = 128) -> dict[str, Any]: ...

# State-space models
def kalman_filter(
    y: Any,
    z: Any,
    t: Any,
    r: Any,
    q: Any,
    h: Any,
    d: Any | None = None,
    c: Any | None = None,
    init: str = "diffuse",
    init_mean: Any | None = None,
    init_cov: Any | None = None,
    diffuse_kappa: float = 1e6,
    forecast_steps: int = 0,
) -> dict[str, Any]: ...
def kalman_smoother(
    y: Any,
    z: Any,
    t: Any,
    r: Any,
    q: Any,
    h: Any,
    d: Any | None = None,
    c: Any | None = None,
    init: str = "diffuse",
    init_mean: Any | None = None,
    init_cov: Any | None = None,
    diffuse_kappa: float = 1e6,
) -> dict[str, Any]: ...
def simulation_smoother(
    y: Any,
    z: Any,
    t_mat: Any,
    r_mat: Any,
    q_mat: Any,
    h_mat: Any,
    init: str = "diffuse",
    init_mean: Any | None = None,
    init_cov: Any | None = None,
    c: Any | None = None,
    d: Any | None = None,
    n_draws: int = 1,
    seed: int = 42,
    diffuse_kappa: float = 1e6,
) -> dict[str, Any]: ...
def fit_ucm(
    y: Any,
    level: str = "local_linear_trend",
    seasonal: int | None = None,
    cycle: bool = False,
    max_iter: int = 200,
    forecast_steps: int = 0,
) -> dict[str, Any]: ...
def fit_dfm(
    y: Any,
    n_factors: int = 1,
    factor_order: int = 1,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, Any]: ...

# ARIMA, ETS & Theta forecasting
def fit_arima(
    y: Any,
    order: tuple[int, int, int] = (1, 0, 0),
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
    exog: Any | None = None,
    include_constant: bool | None = None,
    enforce_stationarity: bool = True,
    max_iter: int = 250,
    compute_se: bool = True,
    forecast_steps: int = 0,
    exog_future: Any | None = None,
    alpha: float = 0.05,
) -> ArimaResult: ...
def is_ar_stationary(phi: Any) -> bool: ...
def hannan_rissanen_arma(
    y: Any,
    p: int = 1,
    q: int = 1,
    enforce_stability: bool = True,
) -> dict[str, Any]: ...
def fit_auto_arima(
    y: Any,
    max_p: int = 5,
    max_d: int = 2,
    max_q: int = 5,
    d: int | None = None,
    period: int = 0,
    max_sp: int = 2,
    max_sd: int = 1,
    max_sq: int = 2,
    sd: int | None = None,
    criterion: str = "aicc",
    max_models: int = 40,
    forecast_steps: int = 0,
    alpha: float = 0.05,
) -> ArimaResult: ...
def fit_ets(
    y: Any,
    error: str = "additive",
    trend: str = "none",
    seasonal: str = "none",
    period: int | None = None,
    max_iter: int = 250,
    forecast_steps: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_theta(
    y: Any,
    period: int = 1,
    forecast_steps: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]: ...

# Multivariate VAR / SVAR / Johansen / VECM / Local Projections
def fit_var(
    y: Any,
    lags: int = 1,
    trend: str = "c",
    forecast_steps: int = 0,
    irf_steps: int = 0,
    fevd_steps: int = 0,
    irf_boot: int = 0,
    irf_alpha: float = 0.05,
    irf_seed: int = 42,
    granger_pairs: list[tuple[list[int], list[int]]] | None = None,
) -> VarResult: ...
def select_var_order(y: Any, max_lags: int = 8, trend: str = "c") -> dict[str, Any]: ...
def fit_svar(
    y: Any,
    lags: int = 1,
    trend: str = "c",
    ident: str = "cholesky",
    a_mask: Any | None = None,
    b_mask: Any | None = None,
    irf_steps: int = 0,
    fevd_steps: int = 0,
) -> dict[str, Any]: ...
def johansen_test(y: Any, lags: int = 1, det_order: str = "const") -> dict[str, Any]: ...
def fit_vecm(
    y: Any,
    lags: int = 1,
    coint_rank: int = 1,
    det_order: str = "const",
    forecast_steps: int = 0,
) -> dict[str, Any]: ...
def fit_local_projections(
    y: Any,
    shock: Any,
    controls: Any | None = None,
    max_horizon: int = 12,
    lags: int = 4,
    alpha: float = 0.05,
) -> dict[str, Any]: ...

# Regime switching
def fit_markov_switching(
    y: Any,
    x: Any | None = None,
    k_regimes: int = 2,
    ar_order: int = 0,
    switching_variance: bool = False,
    max_em_iter: int = 200,
    em_tol: float = 1e-7,
    polish_lbfgs: bool = True,
    lbfgs_max_iter: int = 150,
) -> dict[str, Any]: ...

# Financial volatility & realized measures
def fit_garch(
    y: Any,
    mean: str = "constant",
    vol: str = "garch",
    p: int = 1,
    o: int | None = None,
    q: int = 1,
    dist: str = "normal",
    ar_lags: int = 1,
    har_lags: list[int] | None = None,
    d_trunc: int = 500,
    ewma_lambda: float = 0.94,
    exog: Any | None = None,
    max_iter: int = 300,
    forecast_steps: int = 0,
    forecast_method: str = "analytic",
    forecast_sims: int = 1000,
    forecast_seed: int = 42,
) -> GarchResult: ...
def fit_dcc_garch(
    returns: Any,
    mean: str = "constant",
    vol: str = "garch",
    p: int = 1,
    o: int | None = None,
    q: int = 1,
    dist: str = "normal",
    max_iter: int = 200,
) -> dict[str, Any]: ...
def realized_variance(returns: Any) -> float: ...
def bipower_variation(returns: Any) -> float: ...
def bns_jump_test(returns: Any) -> dict[str, Any]: ...
def realized_kernel(returns: Any, bandwidth: int = 5) -> float: ...

# Dependent time-series bootstrap, SPA & MCS
def circular_block_bootstrap(
    n: int,
    block_len: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> npt.NDArray[np.int64]: ...
def moving_block_bootstrap(
    n: int,
    block_len: int,
    n_boot: int = 1000,
    seed: int = 42,
) -> npt.NDArray[np.int64]: ...
def stationary_bootstrap(
    n: int,
    avg_block_len: float = 10.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> npt.NDArray[np.int64]: ...
def stationary_bootstrap_mean_ci(
    x: Any,
    avg_block_len: float = 10.0,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def circular_block_bootstrap_mean_ci(
    x: Any,
    block_len: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def moving_block_bootstrap_mean_ci(
    x: Any,
    block_len: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def spa_test(
    benchmark_loss: Any,
    model_losses: Any,
    avg_block_len: float = 10.0,
    n_boot: int = 1000,
    studentized: bool = True,
    seed: int = 42,
) -> dict[str, Any]: ...
def model_confidence_set(
    losses: Any,
    alpha: float = 0.05,
    avg_block_len: float = 10.0,
    n_boot: int = 1000,
    stat: str = "range",
    seed: int = 42,
) -> dict[str, Any]: ...
def cscv_overfitting_test(
    scores: Any,
    n_blocks: int = 16,
    metric: str = "mean",
    ddof: int = 1,
    max_combinations: int | None = None,
    oos_threshold: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]: ...

__all__ = [
    "ArimaResult",
    "GarchResult",
    "VarResult",
    "acf",
    "adf_test",
    "andrews_bandwidth",
    "arch_lm_test",
    "bds_test",
    "bipower_variation",
    "bk_filter",
    "bns_jump_test",
    "box_pierce_test",
    "burg",
    "ccf",
    "cf_filter",
    "circular_block_bootstrap",
    "circular_block_bootstrap_mean_ci",
    "classical_decompose",
    "cscv_overfitting_test",
    "df_gls_test",
    "engle_granger_test",
    "fit_arima",
    "fit_auto_arima",
    "fit_ccr",
    "fit_dcc_garch",
    "fit_dfm",
    "fit_dols",
    "fit_ets",
    "fit_fmols",
    "fit_garch",
    "fit_local_projections",
    "fit_markov_switching",
    "fit_svar",
    "fit_theta",
    "fit_ucm",
    "fit_var",
    "fit_vecm",
    "hamilton_filter",
    "hannan_rissanen_arma",
    "hp_filter",
    "is_ar_stationary",
    "johansen_test",
    "kalman_filter",
    "kalman_smoother",
    "kpss_test",
    "ljung_box_test",
    "model_confidence_set",
    "moving_block_bootstrap",
    "moving_block_bootstrap_mean_ci",
    "mstl_decompose",
    "pacf",
    "periodogram",
    "phillips_ouliaris_test",
    "phillips_perron_test",
    "realized_kernel",
    "realized_variance",
    "select_var_order",
    "simulation_smoother",
    "spa_test",
    "stationary_bootstrap",
    "stationary_bootstrap_mean_ci",
    "stl_decompose",
    "variance_ratio_test",
    "welch_psd",
    "yule_walker",
    "zivot_andrews_test",
]
