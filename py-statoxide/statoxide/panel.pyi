"""Type stubs for `statoxide.panel` (backed by native Rust `so-panel`)."""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from statoxide import HypothesisTestResult, SummaryTable
from statoxide.infer import EstimateVec, Sample

class FeOlsResult:
    """Frozen multi-way HDFE Panel OLS / WLS result handle."""

    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def rss(self) -> float: ...
    @property
    def sigma(self) -> float: ...
    @property
    def within_r2(self) -> float: ...
    @property
    def adj_within_r2(self) -> float: ...
    @property
    def overall_r2(self) -> float: ...
    @property
    def f_statistic(self) -> float: ...
    @property
    def f_p_value(self) -> float: ...
    @property
    def n_obs_input(self) -> int: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_singletons_dropped(self) -> int: ...
    @property
    def active_mask(self) -> npt.NDArray[np.bool_]: ...
    @property
    def rank(self) -> int: ...
    @property
    def absorbed_dof(self) -> int: ...
    @property
    def fe_group_counts(self) -> npt.NDArray[np.int64]: ...
    @property
    def connected_components(self) -> int: ...
    @property
    def df_resid(self) -> float: ...
    @property
    def df_t(self) -> float: ...
    @property
    def n_eff(self) -> float: ...
    @property
    def weight_kind(self) -> str: ...
    @property
    def col_names(self) -> list[str]: ...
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
    ) -> npt.NDArray[np.float64]: ...
    def predict(self, x_new: Any) -> npt.NDArray[np.float64]: ...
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

class FeGlmResult:
    """Frozen multi-way HDFE Panel GLM / PPML result handle."""

    @property
    def family(self) -> str: ...
    @property
    def link(self) -> str: ...
    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def aliased(self) -> npt.NDArray[np.bool_]: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def statistics(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def mu(self) -> npt.NDArray[np.float64]: ...
    @property
    def eta(self) -> npt.NDArray[np.float64]: ...
    @property
    def fe_fitted(self) -> npt.NDArray[np.float64]: ...
    @property
    def deviance(self) -> float: ...
    @property
    def null_deviance(self) -> float: ...
    @property
    def fe_null_deviance(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def ll_null(self) -> float: ...
    @property
    def ll_fe_null(self) -> float: ...
    @property
    def mcfadden_r2(self) -> float: ...
    @property
    def within_pseudo_r2(self) -> float: ...
    @property
    def squared_cor(self) -> float: ...
    @property
    def pearson_chi2(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def is_fixed_dispersion(self) -> bool: ...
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
    def n_obs_input(self) -> int: ...
    @property
    def n_obs_retained(self) -> int: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_eff(self) -> float: ...
    @property
    def n_separated_dropped(self) -> int: ...
    @property
    def separated_rows(self) -> npt.NDArray[np.int64]: ...
    @property
    def n_singletons_dropped(self) -> int: ...
    @property
    def active_mask(self) -> npt.NDArray[np.bool_]: ...
    @property
    def rank(self) -> int: ...
    @property
    def absorbed_dof(self) -> int: ...
    @property
    def fe_group_counts(self) -> npt.NDArray[np.int64]: ...
    @property
    def connected_components(self) -> int: ...
    @property
    def df_resid(self) -> float: ...
    @property
    def df_t(self) -> float | None: ...
    @property
    def weight_kind(self) -> str: ...
    @property
    def col_names(self) -> list[str]: ...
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
    ) -> npt.NDArray[np.float64]: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

class FeNegBinResult:
    """Frozen multi-way HDFE Panel Negative Binomial (NB2) result handle."""

    @property
    def alpha(self) -> float: ...
    @property
    def theta(self) -> float: ...
    @property
    def theta_std_error(self) -> float | None: ...
    @property
    def poisson_boundary(self) -> bool: ...
    @property
    def outer_iterations(self) -> int: ...
    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def aliased(self) -> npt.NDArray[np.bool_]: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def statistics(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def mu(self) -> npt.NDArray[np.float64]: ...
    @property
    def eta(self) -> npt.NDArray[np.float64]: ...
    @property
    def fe_fitted(self) -> npt.NDArray[np.float64]: ...
    @property
    def deviance(self) -> float: ...
    @property
    def null_deviance(self) -> float: ...
    @property
    def fe_null_deviance(self) -> float: ...
    @property
    def log_likelihood(self) -> float: ...
    @property
    def ll_null(self) -> float: ...
    @property
    def ll_fe_null(self) -> float: ...
    @property
    def mcfadden_r2(self) -> float: ...
    @property
    def within_pseudo_r2(self) -> float: ...
    @property
    def squared_cor(self) -> float: ...
    @property
    def pearson_chi2(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def aic(self) -> float: ...
    @property
    def bic(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def n_obs_input(self) -> int: ...
    @property
    def n_obs_retained(self) -> int: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_eff(self) -> float: ...
    @property
    def n_separated_dropped(self) -> int: ...
    @property
    def separated_rows(self) -> npt.NDArray[np.int64]: ...
    @property
    def n_singletons_dropped(self) -> int: ...
    @property
    def active_mask(self) -> npt.NDArray[np.bool_]: ...
    @property
    def rank(self) -> int: ...
    @property
    def absorbed_dof(self) -> int: ...
    @property
    def fe_group_counts(self) -> npt.NDArray[np.int64]: ...
    @property
    def connected_components(self) -> int: ...
    @property
    def df_resid(self) -> float: ...
    @property
    def df_t(self) -> float | None: ...
    @property
    def weight_kind(self) -> str: ...
    @property
    def col_names(self) -> list[str]: ...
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
    ) -> npt.NDArray[np.float64]: ...
    def tidy(self, conf_int: bool = False, level: float = 0.95) -> dict[str, Any]: ...
    def glance(self) -> dict[str, Any]: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

class FixestMultiResult:
    """Frozen multi-estimation collection returned by `fit_feols_multi` / `fit_fe*_multi`."""

    @property
    def raw_formula(self) -> str: ...
    @property
    def model_names(self) -> list[str]: ...
    @property
    def formulas(self) -> list[str]: ...
    @property
    def lhs_labels(self) -> list[str]: ...
    @property
    def rhs_step_labels(self) -> list[str]: ...
    @property
    def fe_step_labels(self) -> list[str]: ...
    @property
    def split_labels(self) -> list[str | None]: ...
    @property
    def models(self) -> list[Any]: ...
    def etable(self, fmt: str = "console") -> str: ...
    def to_dicts(self) -> list[dict[str, Any]]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> Any: ...

class RiTestResult:
    """Frozen randomization-inference result returned by `ritest_feols` and `ritest_ols`."""

    @property
    def observed_stat(self) -> float: ...
    @property
    def observed_coef(self) -> float: ...
    @property
    def p_value(self) -> float: ...
    @property
    def mc_se(self) -> float: ...
    @property
    def p_value_ci(self) -> tuple[float, float]: ...
    @property
    def n_reps_requested(self) -> int: ...
    @property
    def n_reps_valid(self) -> int: ...
    @property
    def n_degenerate_skipped(self) -> int: ...
    @property
    def stat_kind(self) -> str: ...
    @property
    def null_value(self) -> float: ...
    @property
    def draws(self) -> npt.NDArray[np.float64] | None: ...
    def to_dict(self) -> dict[str, Any]: ...

class IvResult:
    """Frozen Instrumental Variables result handle returned by `fit_iv` and `fit_iv_formula`."""

    @property
    def coefficients(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov_kind(self) -> str: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def statistics(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def rss(self) -> float: ...
    @property
    def sigma(self) -> float: ...
    @property
    def r_squared(self) -> float: ...
    @property
    def kappa(self) -> float | None: ...
    @property
    def gmm_objective(self) -> float | None: ...
    @property
    def diagnostics(self) -> dict[str, Any]: ...
    @property
    def estimator(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_obs_raw(self) -> int: ...
    @property
    def n_eff(self) -> float: ...
    @property
    def weight_kind(self) -> str: ...
    @property
    def n_singletons_dropped(self) -> int: ...
    @property
    def absorbed_dof(self) -> int: ...
    @property
    def n_exog(self) -> int: ...
    @property
    def n_endog(self) -> int: ...
    @property
    def n_excl_instruments(self) -> int: ...
    @property
    def df_resid(self) -> float: ...
    @property
    def col_names(self) -> list[str]: ...
    @property
    def wald_test(self) -> dict[str, Any] | None: ...
    def summary(self) -> SummaryTable: ...
    def vcov(self, vcov_kind: str | None = None) -> npt.NDArray[np.float64]: ...
    def confint(self, level: float = 0.95) -> npt.NDArray[np.float64]: ...
    def predict(
        self,
        x_exog: Any,
        x_endog: Any | None = None,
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

class PreparedFeOls:
    """Prepared multi-way HDFE Panel OLS / WLS design handle reusable across outcomes."""

    @property
    def n_obs_input(self) -> int: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def n_singletons_dropped(self) -> int: ...
    @property
    def rank(self) -> int: ...
    @property
    def absorbed_dof(self) -> int: ...
    @property
    def connected_components(self) -> int: ...
    @property
    def hdfe_tol(self) -> float: ...
    @property
    def active_mask(self) -> npt.NDArray[np.bool_]: ...
    def fit_outcome(
        self,
        y: Any,
        vcov: str | None = None,
        clusters: Any | None = None,
        time_ids: Any | None = None,
        hac_lags: int | None = None,
        hac_kernel: str = "bartlett",
        small_sample_correction: bool = True,
        clip_psd: bool = True,
        wald_r: Any | None = None,
        wald_q: Any | None = None,
    ) -> FeOlsResult: ...
    def fit_outcomes(
        self,
        ys: Any,
        vcov: str | None = None,
        clusters: Any | None = None,
        time_ids: Any | None = None,
        hac_lags: int | None = None,
        hac_kernel: str = "bartlett",
        small_sample_correction: bool = True,
        clip_psd: bool = True,
        wald_r: Any | None = None,
        wald_q: Any | None = None,
    ) -> list[FeOlsResult]: ...

# Panel linear & dynamic GMM
def fit_fe_ols(
    y: Any,
    x: Any,
    fe_groups: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> FeOlsResult: ...
def prepare_fe_ols(
    x: Any,
    fe_groups: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
    weight_type: str | None = None,
) -> PreparedFeOls: ...
def fit_fe_ols_multi(
    ys: Any,
    x: Any,
    fe_groups: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
    missing: str = "raise",
    wald_r: Any | None = None,
    wald_q: Any | None = None,
    weight_type: str | None = None,
) -> list[FeOlsResult]: ...
def fit_fe_ols_formula(
    formula: str,
    data: Any,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> FeOlsResult: ...
class RandomEffectsResult(Mapping[str, Any]):
    """Frozen one-way Random Effects panel GLS result handle returned by `fit_random_effects`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class PanelLinearResult(Mapping[str, Any]):
    """Frozen linear panel regression result handle returned by `fit_first_difference`, `fit_between`, and `fit_pooled_ols`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class DynamicPanelGmmResult(Mapping[str, Any]):
    """Frozen Dynamic Panel GMM (Arellano-Bond / Blundell-Bond) result handle returned by `fit_dynamic_panel_gmm`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class SystemRegressionResult(Mapping[str, Any]):
    """Frozen multi-equation system regression handle returned by `fit_sur` and `fit_three_sls`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class FamaMacBethResult(Mapping[str, Any]):
    """Frozen two-pass Fama-MacBeth asset pricing regression handle returned by `fit_fama_macbeth`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class CallawaySantAnnaResult(Mapping[str, Any]):
    """Frozen Callaway-Sant'Anna staggered DiD result handle returned by `fit_callaway_santanna`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class EventStudyResult(Mapping[str, Any]):
    """Frozen staggered DiD / event-study result handle returned by `fit_sun_abraham`, `fit_borusyak_imputation`, and `fit_event_study`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class HonestDidResult(Mapping[str, Any]):
    """Frozen Rambachan-Roth HonestDiD sensitivity result handle returned by `honest_did_sensitivity`."""

    @property
    def point_estimate(self) -> float: ...
    @property
    def std_error(self) -> float: ...
    @property
    def identified_set_lower(self) -> float: ...
    @property
    def identified_set_upper(self) -> float: ...
    @property
    def robust_ci(self) -> dict[str, Any]: ...
    @property
    def breakdown_m(self) -> float: ...
    @property
    def method(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class SyntheticControlResult(Mapping[str, Any]):
    """Frozen synthetic control / SDID / ASCM result handle returned by `fit_synthetic_control`, `fit_synthetic_did`, and `fit_augmented_synth`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class RddResult(Mapping[str, Any]):
    """Frozen Sharp / Fuzzy Regression Discontinuity Design result handle returned by `fit_rdd`."""

    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...
    def __getattr__(self, name: str) -> Any: ...

class RddDensityTestResult(Mapping[str, Any]):
    """Frozen Cattaneo-Jansson-Ma RDD density test result handle returned by `rdd_density_test`."""

    @property
    def density_left(self) -> float: ...
    @property
    def density_right(self) -> float: ...
    @property
    def diff(self) -> float: ...
    @property
    def std_error(self) -> float: ...
    @property
    def t_statistic(self) -> float: ...
    @property
    def p_value(self) -> float: ...
    @property
    def bandwidth_left(self) -> float: ...
    @property
    def bandwidth_right(self) -> float: ...
    @property
    def n_left(self) -> int: ...
    @property
    def n_right(self) -> int: ...
    @property
    def n_eff_left(self) -> int: ...
    @property
    def n_eff_right(self) -> int: ...
    @property
    def test(self) -> dict[str, Any]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

def fit_random_effects(
    y: Any,
    x: Any,
    entity_ids: Any,
    method: str = "swamy_arora",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
) -> RandomEffectsResult: ...
def fit_first_difference(
    y: Any,
    x: Any,
    entity_ids: Any,
    time_ids: Any,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    require_consecutive: bool = False,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
) -> PanelLinearResult: ...
def fit_between(
    y: Any,
    x: Any,
    entity_ids: Any,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
) -> PanelLinearResult: ...
def fit_pooled_ols(
    y: Any,
    x: Any,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
) -> PanelLinearResult: ...
def hausman_test(
    fe_beta: Any,
    fe_vcov: Any,
    re_beta: Any,
    re_vcov: Any,
) -> HypothesisTestResult: ...
def pesaran_cd_test(
    residuals: Any,
    entity_ids: Any,
    time_ids: Any,
) -> HypothesisTestResult: ...
def fit_dynamic_panel_gmm(
    y: Any,
    entity_ids: Any,
    time_ids: Any,
    x_exog: Any | None = None,
    method: str = "difference",
    lags_y: int = 1,
    two_step: bool = True,
    windmeijer: bool = True,
    collapse: bool = False,
    max_iv_lags: int | None = None,
    alpha: float = 0.05,
    exog_names: list[str] | None = None,
) -> DynamicPanelGmmResult: ...

# Instrumental variables
def fit_iv(
    y: Any,
    x_endog: Any,
    z_excl: Any,
    x_exog: Any | None = None,
    estimator: str = "2sls",
    fuller_alpha: float = 1.0,
    gmm_steps: int = 2,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    fe_groups: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    small_sample: bool = True,
    alpha: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-10,
    col_names: list[str] | None = None,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> IvResult: ...
def fit_iv_formula(
    formula: str,
    data: Any,
    estimator: str = "2sls",
    fuller_alpha: float = 1.0,
    gmm_steps: int = 2,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    small_sample: bool = True,
    alpha: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-10,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
    weight_type: str | None = None,
    missing: str | None = None,
) -> IvResult: ...
def iv_c_statistic(
    y: Any,
    x_endog: Any,
    z_excl: Any,
    suspect_indices: Any,
    x_exog: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    fe_groups: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    small_sample: bool = True,
    alpha: float = 0.05,
    weight_type: str | None = None,
    missing: str | None = None,
) -> HypothesisTestResult: ...
def iv_endogeneity_c_statistic(
    y: Any,
    x_endog: Any,
    z_excl: Any,
    x_exog: Any | None = None,
    tested_endog_indices: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    fe_groups: Any | None = None,
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    small_sample: bool = True,
    alpha: float = 0.05,
    weight_type: str | None = None,
    missing: str | None = None,
) -> HypothesisTestResult: ...

# Multi-equation systems & asset pricing
def fit_sur(
    equations: Any,
    iterated: bool = False,
    debiased_sigma: bool = False,
    max_iter: int = 100,
    tol: float = 1e-10,
    alpha: float = 0.05,
) -> SystemRegressionResult: ...
def fit_three_sls(
    equations: Any,
    instruments: Any,
    iterated: bool = False,
    debiased_sigma: bool = False,
    max_iter: int = 100,
    tol: float = 1e-10,
    alpha: float = 0.05,
) -> SystemRegressionResult: ...
def fit_fama_macbeth(
    returns: Any,
    factors: Any,
    time_ids: Any | None = None,
    se_method: str = "fama_macbeth",
    hac_lags: int | None = None,
    include_intercept: bool = True,
    alpha: float = 0.05,
    factor_names: list[str] | None = None,
) -> FamaMacBethResult: ...

# Staggered DiD & HonestDiD
def fit_callaway_santanna(
    y: Any,
    unit_id: Any,
    time_id: Any,
    first_treat: Any,
    covariates: Any | None = None,
    control_group: str = "never_treated",
    method: str = "doubly_robust",
    base_period_universal: bool = False,
    n_boot: int = 999,
    seed: int = 42,
    alpha: float = 0.05,
    pscore_trim: float = 1e-4,
) -> CallawaySantAnnaResult: ...
def fit_sun_abraham(
    y: Any,
    unit_id: Any,
    time_id: Any,
    first_treat: Any,
    ref_period: int = -1,
    cluster_by_unit: bool = True,
    alpha: float = 0.05,
) -> EventStudyResult: ...
def fit_borusyak_imputation(
    y: Any,
    unit_id: Any,
    time_id: Any,
    first_treat: Any,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
) -> EventStudyResult: ...
def fit_event_study(
    y: Any,
    unit_id: Any,
    time_id: Any,
    first_treat: Any,
    ref_period: int = -1,
    min_event: int | None = None,
    max_event: int | None = None,
    cluster_by_unit: bool = True,
    alpha: float = 0.05,
) -> EventStudyResult: ...
def honest_did_sensitivity(
    beta_hat: Any,
    vcov: Any,
    n_pre: int,
    l_vec: Any,
    method: str = "relative_magnitudes",
    m_bar: float = 1.0,
    m: float = 0.0,
    alpha: float = 0.05,
) -> HonestDidResult: ...

# Synthetic control & SDID
def fit_synthetic_control(
    y_panel: Any,
    treated_unit: int,
    treat_time: int,
    covariates: Any | None = None,
    feature_weights: Any | None = None,
    ridge: float = 1e-10,
    run_placebo: bool = True,
    ipm_tol: float = 1e-10,
) -> SyntheticControlResult: ...
def fit_synthetic_did(
    y_panel: Any,
    treated_units: Any,
    treat_time: int,
    se_method: str = "placebo",
    n_reps: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
    zeta_unit: float | None = None,
    zeta_time: float | None = None,
    ipm_tol: float = 1e-10,
) -> SyntheticControlResult: ...
def fit_augmented_synth(
    y_panel: Any,
    treated_unit: int,
    treat_time: int,
    lam: float | None = None,
    scm_ridge: float = 1e-10,
    ipm_tol: float = 1e-10,
) -> SyntheticControlResult: ...

# Regression discontinuity design
def fit_rdd(
    y: Any,
    running_var: Any,
    treatment: Any | None = None,
    cutoff: float = 0.0,
    kernel: str = "triangular",
    poly_order: int = 1,
    bias_poly_order: int | None = None,
    bandwidth: float | None = None,
    bias_bandwidth: float | None = None,
    nn_matches: int = 3,
    alpha: float = 0.05,
) -> RddResult: ...
def rdd_density_test(running_var: Any, cutoff: float = 0.0) -> RddDensityTestResult: ...

# HDFE GLM / PPML / NegBin, FixestMulti & Randomization Inference (Wave A3)
def fit_fe_glm(
    y: Any,
    x: Any,
    fe_groups: Any | None = None,
    family: str = "poisson",
    link: str | None = None,
    link_power: float | None = None,
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    offset: Any | None = None,
    scale_method: str = "auto",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "raise",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
) -> FeGlmResult: ...
def fit_fe_glm_formula(
    formula: str,
    data: Any,
    family: str = "poisson",
    link: str | None = None,
    link_power: float | None = None,
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    offset: Any | None = None,
    scale_method: str = "auto",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "omit",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
) -> FeGlmResult: ...
def fit_fe_poisson(
    y: Any,
    x: Any,
    fe_groups: Any | None = None,
    offset: Any | None = None,
    scale_method: str = "auto",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "raise",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
) -> FeGlmResult: ...
def fit_fe_poisson_formula(
    formula: str,
    data: Any,
    offset: Any | None = None,
    scale_method: str = "auto",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "omit",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
) -> FeGlmResult: ...
def fit_fe_negbin(
    y: Any,
    x: Any,
    fe_groups: Any | None = None,
    offset: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "raise",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    col_names: list[str] | None = None,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
) -> FeNegBinResult: ...
def fit_fe_negbin_formula(
    formula: str,
    data: Any,
    offset: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "omit",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    wald_r: Any | None = None,
    wald_q: Any | None = None,
) -> FeNegBinResult: ...
def fit_feols_multi(
    formula: str,
    data: Any,
    split: str | None = None,
    fsplit: str | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "omit",
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
) -> FixestMultiResult: ...
def fit_feglm_multi(
    formula: str,
    data: Any,
    family: str = "poisson",
    link: str | None = None,
    link_power: float | None = None,
    nb_alpha: float = 1.0,
    tweedie_power: float = 1.5,
    split: str | None = None,
    fsplit: str | None = None,
    offset: Any | None = None,
    scale_method: str = "auto",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "omit",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
) -> FixestMultiResult: ...
def fit_fepois_multi(
    formula: str,
    data: Any,
    split: str | None = None,
    fsplit: str | None = None,
    offset: Any | None = None,
    scale_method: str = "auto",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "omit",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
) -> FixestMultiResult: ...
def fit_fenegbin_multi(
    formula: str,
    data: Any,
    split: str | None = None,
    fsplit: str | None = None,
    offset: Any | None = None,
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "omit",
    drop_singletons: bool = True,
    separation_check: str = "fe_and_relu",
    nested_fe_dof_adjust: bool = True,
    tol: float = 1e-9,
    max_iter: int = 50,
    hdfe_tol: float = 1e-11,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
) -> FixestMultiResult: ...
def ritest_feols(
    y: Any,
    x: Any,
    fe_groups: Any | None = None,
    target_col: int = 0,
    null_value: float = 0.0,
    n_reps: int = 999,
    seed: int = 0,
    scheme: str = "unrestricted",
    strata: Any | None = None,
    perm_clusters: Any | None = None,
    stat_kind: str = "t_stat",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "raise",
    drop_singletons: bool = True,
    nested_fe_dof_adjust: bool = True,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
    store_draws: bool = False,
) -> RiTestResult: ...
def ritest_ols(
    y: Any,
    x: Any,
    target_col: int = 0,
    null_value: float = 0.0,
    n_reps: int = 999,
    seed: int = 0,
    scheme: str = "unrestricted",
    strata: Any | None = None,
    perm_clusters: Any | None = None,
    stat_kind: str = "t_stat",
    vcov: str = "homoskedastic",
    clusters: Any | None = None,
    time_ids: Any | None = None,
    hac_lags: int | None = None,
    hac_kernel: str = "bartlett",
    small_sample_correction: bool = True,
    clip_psd: bool = True,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "raise",
    alpha: float = 0.05,
    store_draws: bool = False,
) -> RiTestResult: ...

class NonlinearGmmResult:
    """Frozen Nonlinear GMM result handle returned by `fit_nonlinear_gmm`."""

    @property
    def params(self) -> npt.NDArray[np.float64]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def z_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, Any]]: ...
    @property
    def objective_value(self) -> float: ...
    @property
    def j_test(self) -> dict[str, Any] | None: ...
    @property
    def mean_moments(self) -> npt.NDArray[np.float64]: ...
    @property
    def jacobian(self) -> npt.NDArray[np.float64]: ...
    @property
    def moment_cov(self) -> npt.NDArray[np.float64]: ...
    @property
    def weight_matrix(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_moments(self) -> int: ...
    @property
    def weighting(self) -> str: ...
    @property
    def iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def newey_west_lags(self) -> int | None: ...
    def c_test(
        self,
        data: Any,
        suspect_moment_indices: Any,
        moments_fn: Any | None = None,
        jac_fn: Any | None = None,
    ) -> dict[str, Any]: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> SummaryTable: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class EmpiricalLikelihoodResult:
    """Frozen Owen (2001) Empirical Likelihood result handle."""

    @property
    def neg_two_log_r(self) -> float: ...
    @property
    def neg_two_log_r_bartlett(self) -> float | None: ...
    @property
    def bartlett_factor(self) -> float | None: ...
    @property
    def p_value(self) -> float: ...
    @property
    def df(self) -> int: ...
    @property
    def lambda_(self) -> npt.NDArray[np.float64]: ...
    @property
    def weights(self) -> npt.NDArray[np.float64]: ...
    @property
    def in_convex_hull(self) -> bool: ...
    @property
    def moment_residual(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class ElCiResult:
    """Frozen 1D profile Empirical Likelihood confidence interval handle."""

    @property
    def lower(self) -> float: ...
    @property
    def upper(self) -> float: ...
    @property
    def level(self) -> float: ...
    @property
    def bartlett(self) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

def fit_nonlinear_gmm(
    data: Any,
    moments_fn: Any,
    theta_init: Any,
    n_moments: int | None = None,
    weighting: str = "two_step",
    moment_cov: str = "hc0",
    clusters: Any | None = None,
    newey_west_lags: int | None = None,
    centered_moment_cov: bool = False,
    efficient_vcov: bool = True,
    init_weight: Any | None = None,
    jac_fn: Any | None = None,
    iterated_max_iter: int = 25,
    iterated_tol: float = 1e-7,
    max_iter: int = 400,
    tol: float = 1e-9,
    alpha: float = 0.05,
    param_names: list[str] | None = None,
) -> NonlinearGmmResult: ...
def empirical_likelihood_estimating_eq(
    g: Any,
    max_iter: int = 100,
    tol: float = 1e-11,
    bartlett: bool = False,
) -> EmpiricalLikelihoodResult: ...
def empirical_likelihood_mean(
    x: Any,
    mu0: Any,
    max_iter: int = 100,
    tol: float = 1e-11,
    bartlett: bool = False,
) -> EmpiricalLikelihoodResult: ...
def empirical_likelihood_mean_1d(
    x: Any,
    mu0: float,
    max_iter: int = 100,
    tol: float = 1e-11,
    bartlett: bool = False,
) -> EmpiricalLikelihoodResult: ...
def el_mean_ci(
    x: Any,
    alpha: float = 0.05,
    bartlett: bool = False,
) -> ElCiResult: ...

__all__ = [
    "CallawaySantAnnaResult",
    "DynamicPanelGmmResult",
    "ElCiResult",
    "EmpiricalLikelihoodResult",
    "EventStudyResult",
    "FamaMacBethResult",
    "FeGlmResult",
    "FeNegBinResult",
    "FeOlsResult",
    "FixestMultiResult",
    "HonestDidResult",
    "IvResult",
    "NonlinearGmmResult",
    "PanelLinearResult",
    "PreparedFeOls",
    "RandomEffectsResult",
    "RddDensityTestResult",
    "RddResult",
    "RiTestResult",
    "SyntheticControlResult",
    "SystemRegressionResult",
    "el_mean_ci",
    "empirical_likelihood_estimating_eq",
    "empirical_likelihood_mean",
    "empirical_likelihood_mean_1d",
    "fit_augmented_synth",
    "fit_between",
    "fit_borusyak_imputation",
    "fit_callaway_santanna",
    "fit_dynamic_panel_gmm",
    "fit_event_study",
    "fit_fama_macbeth",
    "fit_fe_glm",
    "fit_fe_glm_formula",
    "fit_fe_negbin",
    "fit_fe_negbin_formula",
    "fit_fe_ols",
    "fit_fe_ols_formula",
    "fit_fe_ols_multi",
    "fit_fe_poisson",
    "fit_fe_poisson_formula",
    "fit_feglm_multi",
    "fit_fenegbin_multi",
    "fit_feols_multi",
    "fit_fepois_multi",
    "fit_first_difference",
    "fit_iv",
    "fit_iv_formula",
    "fit_nonlinear_gmm",
    "fit_pooled_ols",
    "fit_random_effects",
    "fit_rdd",
    "fit_sun_abraham",
    "fit_sur",
    "fit_synthetic_control",
    "fit_synthetic_did",
    "fit_three_sls",
    "hausman_test",
    "honest_did_sensitivity",
    "iv_c_statistic",
    "iv_endogeneity_c_statistic",
    "pesaran_cd_test",
    "prepare_fe_ols",
    "rdd_density_test",
    "ritest_feols",
    "ritest_ols",
]
