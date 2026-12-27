"""Type stubs for `statoxide.panel` (backed by native Rust `so-panel`)."""

from typing import Any

import numpy as np
import numpy.typing as npt

from statoxide import SummaryTable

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
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...
def hausman_test(
    fe_beta: Any,
    fe_vcov: Any,
    re_beta: Any,
    re_vcov: Any,
) -> dict[str, Any]: ...
def pesaran_cd_test(
    residuals: Any,
    entity_ids: Any,
    time_ids: Any,
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...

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
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...

# Multi-equation systems & asset pricing
def fit_sur(
    equations: Any,
    iterated: bool = False,
    debiased_sigma: bool = False,
    max_iter: int = 100,
    tol: float = 1e-10,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_three_sls(
    equations: Any,
    instruments: Any,
    iterated: bool = False,
    debiased_sigma: bool = False,
    max_iter: int = 100,
    tol: float = 1e-10,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_fama_macbeth(
    returns: Any,
    factors: Any,
    time_ids: Any | None = None,
    se_method: str = "fama_macbeth",
    hac_lags: int | None = None,
    include_intercept: bool = True,
    alpha: float = 0.05,
    factor_names: list[str] | None = None,
) -> dict[str, Any]: ...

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
) -> dict[str, Any]: ...
def fit_sun_abraham(
    y: Any,
    unit_id: Any,
    time_id: Any,
    first_treat: Any,
    ref_period: int = -1,
    cluster_by_unit: bool = True,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_borusyak_imputation(
    y: Any,
    unit_id: Any,
    time_id: Any,
    first_treat: Any,
    hdfe_tol: float = 1e-10,
    hdfe_max_iter: int = 10000,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...
def honest_did_sensitivity(
    beta_hat: Any,
    vcov: Any,
    n_pre: int,
    l_vec: Any,
    method: str = "relative_magnitudes",
    m_bar: float = 1.0,
    m: float = 0.0,
    alpha: float = 0.05,
) -> dict[str, Any]: ...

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
) -> dict[str, Any]: ...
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
) -> dict[str, Any]: ...
def fit_augmented_synth(
    y_panel: Any,
    treated_unit: int,
    treat_time: int,
    lam: float | None = None,
    scm_ridge: float = 1e-10,
    ipm_tol: float = 1e-10,
) -> dict[str, Any]: ...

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
) -> dict[str, Any]: ...
def rdd_density_test(running_var: Any, cutoff: float = 0.0) -> dict[str, Any]: ...

__all__ = [
    "FeOlsResult",
    "IvResult",
    "PreparedFeOls",
    "fit_augmented_synth",
    "fit_between",
    "fit_borusyak_imputation",
    "fit_callaway_santanna",
    "fit_dynamic_panel_gmm",
    "fit_event_study",
    "fit_fama_macbeth",
    "fit_fe_ols",
    "fit_fe_ols_formula",
    "fit_fe_ols_multi",
    "fit_first_difference",
    "fit_iv",
    "fit_iv_formula",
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
]
