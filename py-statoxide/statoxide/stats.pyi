"""Type stubs for `statoxide.stats` (backed by native Rust `so-stats`)."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

# Descriptive & robust
def describe(x: Any) -> dict[str, Any]: ...
def quantile(x: Any, q: Any, method: str = "r7") -> Any: ...
def skewness(x: Any, bias: bool = True) -> float: ...
def kurtosis(x: Any, fisher: bool = True, bias: bool = True) -> float: ...
def qn_scale(x: Any) -> float: ...
def sn_scale(x: Any) -> float: ...
def huber_location(
    x: Any,
    c: float = 1.345,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float: ...

# Correlations
def pearson_r(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def spearman_r(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def kendall_tau(
    x: Any,
    y: Any,
    variant: str = "b",
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def distance_correlation(x: Any, y: Any) -> float: ...
def distance_correlation_u(x: Any, y: Any) -> float: ...
def hsic(
    x: Any,
    y: Any,
    sigma_x: float | None = None,
    sigma_y: float | None = None,
) -> float: ...

# Parametric tests, normality, GOF & ANOVA
def t_test_1samp(
    x: Any,
    popmean: float = 0.0,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def t_test_ind(
    x: Any,
    y: Any,
    equal_var: bool = True,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def t_test_rel(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def levene_test(
    groups: Any,
    center: str = "median",
    proportiontocut: float = 0.05,
) -> dict[str, Any]: ...
def bartlett_test(groups: Any) -> dict[str, Any]: ...
def shapiro_wilk(x: Any) -> dict[str, Any]: ...
def jarque_bera(x: Any) -> dict[str, Any]: ...
def dagostino_pearson(x: Any) -> dict[str, Any]: ...
def anderson_darling_normal(x: Any) -> dict[str, Any]: ...
def ks_1samp_normal(
    x: Any,
    mu: float = 0.0,
    sigma: float = 1.0,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def ks_2samp(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def cramer_von_mises_2samp(x: Any, y: Any) -> dict[str, Any]: ...
def anova_oneway(groups: Any) -> dict[str, Any]: ...
def welch_anova(groups: Any) -> dict[str, Any]: ...
def tukey_hsd(groups: Any, alpha: float = 0.05) -> list[dict[str, Any]]: ...
def games_howell(groups: Any, alpha: float = 0.05) -> list[dict[str, Any]]: ...

# Nonparametric & contingency
def mann_whitney_u(
    x: Any,
    y: Any,
    alternative: str = "two-sided",
    continuity: bool = True,
) -> dict[str, Any]: ...
def wilcoxon_signed_rank(
    x: Any,
    y: Any | None = None,
    alternative: str = "two-sided",
    zero_method: str = "wilcox",
    continuity: bool = False,
) -> dict[str, Any]: ...
def kruskal_wallis(groups: Any) -> dict[str, Any]: ...
def friedman_test(blocks: Any) -> dict[str, Any]: ...
def brunner_munzel(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def chi2_gof(
    observed: Any,
    expected: Any | None = None,
    ddof: int = 0,
) -> dict[str, Any]: ...
def chi2_contingency(table: Any, correction: bool = True) -> dict[str, Any]: ...
def fisher_exact_2x2(table: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def mcnemar_test(
    table: Any,
    exact: bool = True,
    continuity: bool = True,
) -> dict[str, Any]: ...
def binomial_test(
    k: int,
    n: int,
    p0: float = 0.5,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...

# Multiple testing
def adjust_pvalues(
    pvalues: Any,
    alpha: float = 0.05,
    method: str = "bh",
    lam: float = 0.5,
) -> dict[str, Any]: ...
def romano_wolf_stepdown(t_obs: Any, t_boot: Any) -> Any: ...

# KDE
def kde1d_eval(
    data: Any,
    grid: Any | None = None,
    kernel: str = "gaussian",
    bw: str | float | None = None,
    method: str = "exact",
    grid_min: float | None = None,
    grid_max: float | None = None,
    n_grid: int = 512,
) -> dict[str, Any]: ...

# Resampling
def bootstrap_mean_ci(
    data: Any,
    n_boot: int = 2000,
    confidence_level: float = 0.95,
    method: str = "bca",
    seed: int = 42,
) -> dict[str, Any]: ...
def permutation_test_two_sample(
    x: Any,
    y: Any,
    kind: str = "two_sample",
    alternative: str = "two-sided",
    n_perm: int = 1000,
    seed: int = 42,
) -> dict[str, Any]: ...

# Experiments & conformal prediction
def power_two_sample_mean(
    n_per_group: int,
    delta: float,
    sigma: float,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> float: ...
def sample_size_two_sample_mean(
    delta: float,
    sigma: float,
    alpha: float = 0.05,
    power: float = 0.8,
    alternative: str = "two-sided",
) -> int: ...
def cuped_ab_test(
    y_ctrl: Any,
    x_ctrl: Any,
    y_trt: Any,
    x_trt: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def cupac_lin_ab_test(
    y: Any,
    treat: Any,
    covariates: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def msprt_normal(
    diff_mean: float,
    diff_var: float,
    n: int,
    tau_sq: float,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def group_sequential_bounds(
    info_fracs: Any,
    alpha: float = 0.05,
    spending: str = "obrien_fleming",
) -> list[dict[str, Any]]: ...
def split_conformal_regression(
    cal_y: Any,
    cal_pred: Any,
    test_pred: Any,
    alpha: float = 0.1,
) -> dict[str, Any]: ...
def cqr_intervals(
    cal_y: Any,
    cal_q_lo: Any,
    cal_q_hi: Any,
    test_q_lo: Any,
    test_q_hi: Any,
    alpha: float = 0.1,
) -> dict[str, Any]: ...

# Goodness-of-fit, variance/scale, rank, correlation, resampling, power, and meta-analysis
def cramer_von_mises_1samp(
    x: Any,
    dist: Any | None = None,
    params: Any | None = None,
    cdf_values: Any | None = None,
) -> dict[str, Any]: ...
def ks_1samp(
    x: Any,
    dist: Any | None = None,
    params: Any | None = None,
    alternative: str = "two-sided",
    cdf_values: Any | None = None,
) -> dict[str, Any]: ...
def fligner_killeen_test(groups: Any, center: str = "median") -> dict[str, Any]: ...
def f_test_var(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def z_test_1samp(
    x: Any,
    popmean: float,
    sigma: float,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def z_test_2samp(
    x: Any,
    y: Any,
    sigma_x: float,
    sigma_y: float,
    diff: float = 0.0,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def studentized_range_sf(q: float, k: int, df: float) -> float: ...
def mood_median_test(groups: Any) -> dict[str, Any]: ...
def cochran_q(table: Any) -> dict[str, Any]: ...
def runs_test(x: Any, cutoff: str = "median") -> dict[str, Any]: ...
def sign_test(
    x: Any,
    y: Any | None = None,
    m0: float = 0.0,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def corr_matrix(x: Any) -> Any: ...
def cov_matrix(x: Any, ddof: int = 1) -> Any: ...
def partial_correlation(
    x: Any,
    y: Any,
    controls: Any,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def ecdf(x: Any) -> dict[str, Any]: ...
def rank_data(x: Any, method: str = "average") -> Any: ...
def trimmed_mean(x: Any, proportiontocut: float) -> float: ...
def winsorize(x: Any, lower: float, upper: float) -> Any: ...
def weighted_mean(x: Any, weights: Any) -> float: ...
def weighted_variance(x: Any, weights: Any, ddof: int = 0) -> float: ...
def kde_nd_eval(
    data: Any,
    eval_points: Any,
    bw_method: str | float | None = None,
) -> dict[str, Any]: ...
def jackknife_mean(x: Any, alpha: float = 0.05) -> dict[str, Any]: ...
def power_two_proportions(
    p1: float,
    p2: float,
    n1: int,
    n2: int | None = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> float: ...
def sample_size_two_proportions(
    p1: float,
    p2: float,
    power: float = 0.8,
    alpha: float = 0.05,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> int: ...
def sample_size_log_rank(
    hazard_ratio: float,
    power: float = 0.8,
    alpha: float = 0.05,
    prob_event: float = 1.0,
    ratio: float = 1.0,
) -> dict[str, Any]: ...
def ratio_metric_ab_test(
    num_c: Any,
    den_c: Any,
    num_t: Any,
    den_t: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def msprt_stream(
    diffs: Any,
    sigma_sq: float,
    tau_sq: float,
    alpha: float = 0.05,
) -> list[dict[str, Any]]: ...
def jackknife_plus_intervals(
    resid_loo: Any,
    pred_loo: Any,
    alpha: float = 0.1,
) -> dict[str, Any]: ...
def adaptive_prediction_sets(
    cal_probs: Any,
    cal_labels: Any,
    test_probs: Any,
    alpha: float = 0.1,
    randomized: bool = True,
    seed: int = 42,
) -> dict[str, Any]: ...
def ansari_bradley_test(
    x: Any,
    y: Any,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def mood_scale_test(
    x: Any,
    y: Any,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def epps_singleton_2samp(
    x: Any,
    y: Any,
    t: Any | None = None,
) -> dict[str, Any]: ...
def bws_test(
    x: Any,
    y: Any,
    alternative: str = "two-sided",
    n_resamples: int | None = None,
    seed: int = 42,
) -> dict[str, Any]: ...
def anderson_ksamp(groups: Any, midrank: bool = True) -> dict[str, Any]: ...
def anderson_darling_test(x: Any, dist: str = "normal") -> dict[str, Any]: ...
def lilliefors_test(x: Any, dist: str = "normal") -> dict[str, Any]: ...
def dunnett_test(
    samples: Any,
    control: Any,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def somers_d(x: Any, y: Any, alternative: str = "two-sided") -> dict[str, Any]: ...
def chatterjee_xi(x: Any, y: Any) -> dict[str, Any]: ...
def boxcox_llf(x: Any, lmbda: float) -> float: ...
def boxcox_transform(
    x: Any,
    lmbda: float | None = None,
    alpha: float | None = None,
) -> dict[str, Any]: ...
def yeojohnson_llf(x: Any, lmbda: float) -> float: ...
def yeojohnson_transform(x: Any, lmbda: float | None = None) -> dict[str, Any]: ...
def odds_ratio_2x2(table: Any, alpha: float = 0.05) -> dict[str, Any]: ...
def relative_risk_2x2(
    exposed_cases: int,
    exposed_total: int,
    control_cases: int,
    control_total: int,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def proportion_confint(
    count: int,
    nobs: int,
    alpha: float = 0.05,
    method: str = "wilson",
) -> dict[str, Any]: ...
def proportions_ztest(
    count: Any,
    nobs: Any,
    value: float | None = None,
    alternative: str = "two-sided",
) -> dict[str, Any]: ...
def tost_ind(
    x: Any,
    y: Any,
    low: float,
    high: float,
    equal_var: bool = True,
) -> dict[str, Any]: ...
def shannon_entropy(
    pk: Any,
    qk: Any | None = None,
    base: float | None = None,
) -> float: ...
def differential_entropy(
    x: Any,
    method: str = "van_es",
    window_length: int | None = None,
    base: float | None = None,
) -> float: ...
def cohens_kappa(table: Any, weights: str = "unweighted") -> dict[str, Any]: ...
def fleiss_kappa(table: Any) -> dict[str, Any]: ...
def meta_analysis(
    effects: Any,
    variances: Any,
    method: str = "dl",
    alpha: float = 0.05,
) -> dict[str, Any]: ...

# Scalar descriptive, standardization, 1D regression & Wald power primitives
def mean(x: Any) -> float: ...
def variance(x: Any, ddof: int = 1) -> float: ...
def std_dev(x: Any, ddof: int = 1) -> float: ...
def median(x: Any) -> float: ...
def iqr(x: Any, method: str = "r7") -> float: ...
def mad(x: Any, scale_to_normal: bool = True) -> float: ...
def mean_abs_dev(x: Any) -> float: ...
def quantile_sorted(sorted_x: Any, q: float, method: str = "r7") -> float: ...
def winsorize_bounds(
    x: Any,
    lower_q: float,
    upper_q: float,
    method: str = "r7",
) -> tuple[float, float]: ...
def zscore(x: Any, ddof: int = 0) -> Any: ...
def weighted_zscore(
    x: Any,
    weights: Any,
    reliability_weights: bool = False,
) -> Any: ...
def rank_gauss(x: Any, method: str = "average") -> Any: ...
def covariance(x: Any, y: Any, ddof: int = 1) -> float: ...
def ols_1d(x: Any, y: Any) -> dict[str, Any]: ...
def wls_1d(x: Any, y: Any, weights: Any) -> dict[str, Any]: ...
def statistical_power(effect: float, se: float, alpha: float = 0.05) -> float: ...
def r2_oos(y_true: Any, y_pred: Any, zero_benchmark: bool = False) -> float: ...

class MondrianIntervals:
    """Frozen group-conditional Mondrian split conformal regression intervals."""

    @property
    def lower(self) -> npt.NDArray[np.float64]: ...
    @property
    def upper(self) -> npt.NDArray[np.float64]: ...
    @property
    def quantile(self) -> float | None: ...
    @property
    def alpha(self) -> float: ...
    @property
    def mean_width(self) -> float: ...
    @property
    def group_quantiles(self) -> dict[int, float]: ...
    def coverage(self, y_true: Any) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class MondrianApsResult:
    """Frozen group-conditional Mondrian Adaptive Prediction Sets result."""

    @property
    def sets(self) -> list[list[int]]: ...
    @property
    def quantile(self) -> float: ...
    @property
    def alpha(self) -> float: ...
    @property
    def randomized(self) -> bool: ...
    @property
    def mean_set_size(self) -> float: ...
    @property
    def group_quantiles(self) -> dict[int, float]: ...
    def coverage(self, y_true: Any) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class AciResult:
    """Frozen online Adaptive Conformal Inference (`ACI` / `AgACI`) result."""

    @property
    def lower(self) -> npt.NDArray[np.float64]: ...
    @property
    def upper(self) -> npt.NDArray[np.float64]: ...
    @property
    def quantile(self) -> float | None: ...
    @property
    def alpha(self) -> float: ...
    @property
    def mean_width(self) -> float: ...
    @property
    def alpha_trajectory(self) -> npt.NDArray[np.float64]: ...
    @property
    def errors(self) -> npt.NDArray[np.int64]: ...
    @property
    def empirical_miscoverage(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class CpsResult:
    """Frozen Split Conformal Predictive System (Vovk et al. 2019)."""

    @property
    def sorted_residuals(self) -> npt.NDArray[np.float64]: ...
    @property
    def test_preds(self) -> npt.NDArray[np.float64]: ...
    @property
    def test_scales(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_test(self) -> int: ...
    def cdf_bounds(self, test_idx: int, y: float) -> tuple[float, float]: ...
    def cdf(self, test_idx: int, y: float, tau: float = 0.5) -> float: ...
    def cdf_randomized(self, test_idx: int, y: float, seed: int = 42) -> float: ...
    def quantile(self, test_idx: int, p: float) -> float: ...
    def interval(self, test_idx: int, alpha: float = 0.1) -> tuple[float, float]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class RcpsResult:
    """Frozen Risk-Controlling Prediction Sets (`RCPS`, Bates et al. 2021) result."""

    @property
    def lambda_hat(self) -> float | None: ...
    @property
    def selected_index(self) -> int | None: ...
    @property
    def empirical_risks(self) -> npt.NDArray[np.float64]: ...
    @property
    def upper_confidence_bounds(self) -> npt.NDArray[np.float64]: ...
    @property
    def alpha(self) -> float: ...
    @property
    def delta(self) -> float: ...
    @property
    def bound(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

def cv_plus_intervals(
    oof_residuals: Any,
    fold_ids: Any,
    fold_test_preds: Any,
    alpha: float = 0.1,
) -> dict[str, Any]: ...
def jackknife_plus_after_bootstrap(
    y_train: Any,
    in_bag_counts: Any,
    boot_train_preds: Any,
    boot_test_preds: Any,
    alpha: float = 0.1,
    aggregation: str = "mean",
) -> dict[str, Any]: ...
def raps_prediction_sets(
    cal_probs: Any,
    cal_labels: Any,
    test_probs: Any,
    alpha: float = 0.1,
    lambda_reg: float = 0.01,
    k_reg: int = 1,
    randomized: bool = True,
    disallow_zero_sets: bool = True,
    seed: int = 42,
) -> dict[str, Any]: ...
def mondrian_conformal_regression(
    cal_y: Any,
    cal_pred: Any,
    cal_groups: Any,
    test_pred: Any,
    test_groups: Any,
    alpha: float = 0.1,
    allow_unseen_groups: bool = False,
) -> MondrianIntervals: ...
def mondrian_aps(
    cal_probs: Any,
    cal_labels: Any,
    cal_groups: Any,
    test_probs: Any,
    test_groups: Any,
    alpha: float = 0.1,
    randomized: bool = True,
    allow_unseen_groups: bool = False,
    seed: int = 42,
) -> MondrianApsResult: ...
def weighted_conformal_regression(
    cal_y: Any,
    cal_pred: Any,
    cal_weights: Any,
    test_pred: Any,
    test_weights: Any,
    alpha: float = 0.1,
) -> dict[str, Any]: ...
def enbpi_intervals(
    y_train: Any,
    in_bag_counts: Any,
    boot_train_preds: Any,
    boot_test_preds: Any,
    y_test: Any | None = None,
    alpha: float = 0.1,
    aggregation: str = "mean",
    symmetric: bool = True,
    window_size: int | None = None,
    stride: int = 1,
) -> dict[str, Any]: ...
def aci_conformal(
    cal_scores: Any,
    test_preds: Any,
    test_y: Any,
    alpha: float = 0.1,
    method: str = "aci",
    gamma: float = 0.01,
    gammas: Any | None = None,
    window_size: int | None = None,
) -> AciResult: ...
def conformal_predictive_system(
    cal_y: Any,
    cal_pred: Any,
    test_pred: Any,
    cal_scales: Any | None = None,
    test_scales: Any | None = None,
) -> CpsResult: ...
def rcps_threshold(
    losses: Any,
    lambdas: Any,
    alpha: float = 0.1,
    delta: float = 0.1,
    bound: str = "hoeffding_bentkus",
) -> RcpsResult: ...

__all__ = [
    "AciResult",
    "CpsResult",
    "MondrianApsResult",
    "MondrianIntervals",
    "RcpsResult",
    "aci_conformal",
    "adaptive_prediction_sets",
    "adjust_pvalues",
    "anderson_darling_normal",
    "anderson_darling_test",
    "anderson_ksamp",
    "anova_oneway",
    "ansari_bradley_test",
    "bartlett_test",
    "binomial_test",
    "bootstrap_mean_ci",
    "boxcox_llf",
    "boxcox_transform",
    "brunner_munzel",
    "bws_test",
    "chatterjee_xi",
    "chi2_contingency",
    "chi2_gof",
    "cochran_q",
    "cohens_kappa",
    "conformal_predictive_system",
    "corr_matrix",
    "cov_matrix",
    "covariance",
    "cqr_intervals",
    "cramer_von_mises_1samp",
    "cramer_von_mises_2samp",
    "cupac_lin_ab_test",
    "cuped_ab_test",
    "cv_plus_intervals",
    "dagostino_pearson",
    "describe",
    "differential_entropy",
    "distance_correlation",
    "distance_correlation_u",
    "dunnett_test",
    "ecdf",
    "enbpi_intervals",
    "epps_singleton_2samp",
    "f_test_var",
    "fisher_exact_2x2",
    "fleiss_kappa",
    "fligner_killeen_test",
    "friedman_test",
    "games_howell",
    "group_sequential_bounds",
    "hsic",
    "huber_location",
    "iqr",
    "jackknife_mean",
    "jackknife_plus_after_bootstrap",
    "jackknife_plus_intervals",
    "jarque_bera",
    "kde1d_eval",
    "kde_nd_eval",
    "kendall_tau",
    "kruskal_wallis",
    "ks_1samp",
    "ks_1samp_normal",
    "ks_2samp",
    "kurtosis",
    "levene_test",
    "lilliefors_test",
    "mad",
    "mann_whitney_u",
    "mcnemar_test",
    "mean",
    "mean_abs_dev",
    "median",
    "meta_analysis",
    "mondrian_aps",
    "mondrian_conformal_regression",
    "mood_median_test",
    "mood_scale_test",
    "msprt_normal",
    "msprt_stream",
    "odds_ratio_2x2",
    "ols_1d",
    "partial_correlation",
    "pearson_r",
    "permutation_test_two_sample",
    "power_two_proportions",
    "power_two_sample_mean",
    "proportion_confint",
    "proportions_ztest",
    "qn_scale",
    "quantile",
    "quantile_sorted",
    "r2_oos",
    "rank_data",
    "rank_gauss",
    "raps_prediction_sets",
    "ratio_metric_ab_test",
    "rcps_threshold",
    "relative_risk_2x2",
    "romano_wolf_stepdown",
    "runs_test",
    "sample_size_log_rank",
    "sample_size_two_proportions",
    "sample_size_two_sample_mean",
    "shannon_entropy",
    "shapiro_wilk",
    "sign_test",
    "skewness",
    "sn_scale",
    "somers_d",
    "spearman_r",
    "split_conformal_regression",
    "statistical_power",
    "std_dev",
    "studentized_range_sf",
    "t_test_1samp",
    "t_test_ind",
    "t_test_rel",
    "tost_ind",
    "trimmed_mean",
    "tukey_hsd",
    "variance",
    "weighted_conformal_regression",
    "weighted_mean",
    "weighted_variance",
    "weighted_zscore",
    "welch_anova",
    "wilcoxon_signed_rank",
    "winsorize",
    "winsorize_bounds",
    "wls_1d",
    "yeojohnson_llf",
    "yeojohnson_transform",
    "z_test_1samp",
    "z_test_2samp",
    "zscore",
]
