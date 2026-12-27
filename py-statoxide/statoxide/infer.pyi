"""Type stubs for `statoxide.infer` (backed by native Rust `so-infer`, `so-stats`, `so-reg`, `so-causal`, `so-panel`, `so-survival`)."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

class ConfInt:
    """Pointwise two-sided normal confidence interval."""

    @property
    def lower(self) -> float: ...
    @property
    def upper(self) -> float: ...
    @property
    def level(self) -> float: ...
    def as_tuple(self) -> tuple[float, float]: ...

class DenominatorCheck:
    """Stability diagnostic for a deduplicated random denominator under `(vcov, alpha)`."""

    @property
    def label(self) -> str: ...
    @property
    def value(self) -> float: ...
    @property
    def std_error(self) -> float: ...
    @property
    def threshold(self) -> float: ...
    @property
    def stable(self) -> bool: ...

class LeafInfo:
    """Immutable provenance metadata for a participating leaf estimator."""

    @property
    def label(self) -> str: ...
    @property
    def selected_count(self) -> int: ...
    @property
    def centering_residual(self) -> float: ...
    @property
    def relative_centering_residual(self) -> float | None: ...
    @property
    def all_zero_contributions(self) -> bool: ...
    @property
    def active_clusters(self) -> int | None: ...
    @property
    def cr0_restriction_reason(self) -> str | None: ...
    @property
    def cr0_restriction_kind(self) -> str | None: ...
    @property
    def cr0_effective_clusters(self) -> int | None: ...

class Inference:
    """Pointwise first-order asymptotic normal inference result."""

    @property
    def estimate(self) -> float: ...
    @property
    def std_error(self) -> float | None: ...
    @property
    def conf_int(self) -> ConfInt | None: ...
    @property
    def half_width(self) -> float | None: ...
    @property
    def ci_resolution_loss(self) -> bool: ...
    @property
    def statistic(self) -> float | None: ...
    @property
    def p_value(self) -> float | None: ...
    @property
    def log_p_value(self) -> float | None: ...
    @property
    def p_value_underflow(self) -> bool: ...
    @property
    def status(self) -> str: ...
    @property
    def alpha(self) -> float: ...
    @property
    def null(self) -> float: ...
    @property
    def vcov(self) -> str: ...
    @property
    def reference_law(self) -> str: ...
    @property
    def denominator_checks(self) -> list[DenominatorCheck]: ...
    @property
    def diagnostics(self) -> list[str]: ...
    def to_dict(self) -> dict[str, Any]: ...

class Explanation:
    """Structured audit trail produced by `Estimate.explain` without refitting."""

    @property
    def label(self) -> str: ...
    @property
    def estimate(self) -> float: ...
    @property
    def vcov(self) -> str: ...
    @property
    def alpha(self) -> float: ...
    @property
    def null(self) -> float: ...
    @property
    def leaves(self) -> list[LeafInfo]: ...
    @property
    def n_root(self) -> int: ...
    @property
    def union_support_len(self) -> int: ...
    @property
    def union_active_clusters(self) -> int | None: ...
    @property
    def correction_policy(self) -> str: ...
    @property
    def reference_law(self) -> str: ...
    @property
    def denominator_checks(self) -> list[DenominatorCheck]: ...
    @property
    def checked_inputs(self) -> list[str]: ...
    @property
    def assumptions(self) -> list[str]: ...
    @property
    def diagnostics(self) -> list[str]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def to_evidence_report(self) -> dict[str, Any]: ...

class Estimate:
    """Composable scalar statistical estimate backed by immutable Rust state."""

    @staticmethod
    def from_contributions(
        sample: Sample,
        value: float,
        signed: Any,
        label: str = "custom",
    ) -> Estimate: ...
    @property
    def value(self) -> float: ...
    @property
    def label(self) -> str: ...
    @property
    def n_root(self) -> int: ...
    @property
    def support_len(self) -> int: ...
    @property
    def active_clusters(self) -> int | None: ...
    @property
    def leaves(self) -> list[LeafInfo]: ...
    def same_identity(self, other: Estimate) -> bool: ...
    def with_cr0_restriction(self, reason: str, effective_clusters: int) -> Estimate: ...
    def with_cr0_numerical_uncertainty(self, reason: str) -> Estimate: ...
    def infer(
        self,
        vcov: str,
        alpha: float = 0.05,
        null: float = 0.0,
        *,
        kernel: str | None = None,
        lags: int | None = None,
        bandwidth: float | None = None,
        auto: str | None = None,
    ) -> Inference: ...
    def explain(
        self,
        vcov: str,
        alpha: float = 0.05,
        null: float = 0.0,
        *,
        kernel: str | None = None,
        lags: int | None = None,
        bandwidth: float | None = None,
        auto: str | None = None,
    ) -> Explanation: ...
    def evidence(
        self,
        vcov: str,
        alpha: float = 0.05,
        null: float = 0.0,
        *,
        kernel: str | None = None,
        lags: int | None = None,
        bandwidth: float | None = None,
        auto: str | None = None,
    ) -> dict[str, Any]: ...
    def __neg__(self) -> Estimate: ...
    def __pos__(self) -> Estimate: ...
    def __add__(self, rhs: Estimate | float) -> Estimate: ...
    def __radd__(self, lhs: float) -> Estimate: ...
    def __sub__(self, rhs: Estimate | float) -> Estimate: ...
    def __rsub__(self, lhs: float) -> Estimate: ...
    def __mul__(self, rhs: Estimate | float) -> Estimate: ...
    def __rmul__(self, lhs: float) -> Estimate: ...
    def __truediv__(self, rhs: Estimate | float) -> Estimate: ...
    def __rtruediv__(self, lhs: float) -> Estimate: ...

class GeneratedColumn:
    """Immutable generated prediction column bound to an upstream first-order pullback."""

    @property
    def label(self) -> str: ...
    @property
    def n_selected(self) -> int: ...
    @property
    def n_root(self) -> int: ...
    @property
    def values(self) -> NDArray[np.float64]: ...
    @property
    def has_two_part(self) -> bool: ...
    @property
    def err_bound(self) -> float: ...
    def __len__(self) -> int: ...
    def mean(self) -> Estimate: ...
    def residual_mean_values(self, y: Any) -> Estimate: ...

class OlsStage:
    """Immutable first-stage full-rank OLS provider backed by Rust state."""

    @property
    def label(self) -> str: ...
    @property
    def n_selected(self) -> int: ...
    @property
    def n_root(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def predictor_columns(self) -> list[str] | None: ...
    def same_stage(self, other: OlsStage) -> bool: ...
    def predict(self, sample: Sample, x: Any) -> GeneratedColumn: ...
    def predict_table(
        self,
        sample: Sample,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> GeneratedColumn: ...
    def estimate_coef(self, col_index: int) -> Estimate: ...
    def estimate_term(self, term: str) -> Estimate: ...
    def estimate_contrast(self, contrast: Any) -> Estimate: ...
    def infer_contrasts(
        self,
        contrasts: Any,
        vcov: str = "hc0",
        alpha: float = 0.05,
        null: float = 0.0,
        *,
        kernel: str | None = None,
        lags: int | None = None,
        bandwidth: float | None = None,
        auto: str | None = None,
    ) -> list[Inference]: ...
    def infer_coefs(
        self,
        vcov: str = "hc0",
        alpha: float = 0.05,
        null: float = 0.0,
        *,
        kernel: str | None = None,
        lags: int | None = None,
        bandwidth: float | None = None,
        auto: str | None = None,
    ) -> list[Inference]: ...

class LogitStage:
    """Immutable first-stage canonical Bernoulli logistic regression provider."""

    @property
    def label(self) -> str: ...
    @property
    def n_selected(self) -> int: ...
    @property
    def n_root(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def coefficients(self) -> NDArray[np.float64]: ...
    @property
    def predictor_columns(self) -> list[str] | None: ...
    def same_stage(self, other: LogitStage) -> bool: ...
    def predict(self, sample: Sample, x: Any) -> GeneratedColumn: ...
    def predict_table(
        self,
        sample: Sample,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> GeneratedColumn: ...
    def estimate_coef(self, col_index: int) -> Estimate: ...
    def estimate_term(self, term: str) -> Estimate: ...
    def estimate_contrast(self, contrast: Any) -> Estimate: ...
    def infer_contrasts(
        self,
        contrasts: Any,
        vcov: str = "hc0",
        alpha: float = 0.05,
        null: float = 0.0,
        *,
        kernel: str | None = None,
        lags: int | None = None,
        bandwidth: float | None = None,
        auto: str | None = None,
    ) -> list[Inference]: ...
    def infer_coefs(
        self,
        vcov: str = "hc0",
        alpha: float = 0.05,
        null: float = 0.0,
        *,
        kernel: str | None = None,
        lags: int | None = None,
        bandwidth: float | None = None,
        auto: str | None = None,
    ) -> list[Inference]: ...

class ResamplingPlan:
    """Nominal-identity resampling plan for cross-domain paired bootstrap estimation."""

    @property
    def scheme(self) -> str: ...
    @property
    def n_units(self) -> int: ...
    @property
    def n_replicates(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def n_clusters(self) -> int | None: ...
    @property
    def n_time_periods(self) -> int | None: ...
    def same_plan(self, other: ResamplingPlan) -> bool: ...
    def mean(
        self,
        column: str,
        where: Any | None = None,
        *,
        data: Any | None = None,
        unit: str | None = None,
    ) -> BootstrapEstimate: ...
    def mean_values(self, y: Any) -> BootstrapEstimate: ...
    def sd(
        self,
        column: str,
        where: Any | None = None,
        *,
        data: Any | None = None,
        unit: str | None = None,
    ) -> BootstrapEstimate: ...
    def sd_values(self, y: Any) -> BootstrapEstimate: ...
    def sharpe(
        self,
        column: str,
        *,
        risk_free: float = 0.0,
        periods_per_year: float = 1.0,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> BootstrapEstimate: ...
    def sharpe_values(
        self,
        returns: Any,
        *,
        risk_free: float = 0.0,
        periods_per_year: float = 1.0,
    ) -> BootstrapEstimate: ...
    def acf(
        self,
        column: str,
        lag: int = 1,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> BootstrapEstimate: ...
    def acf_values(self, series: Any, lag: int = 1) -> BootstrapEstimate: ...
    def ols(
        self,
        formula: str,
        term: str,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> BootstrapEstimate: ...
    def ols_xy(self, x: Any, y: Any, term_index: int) -> BootstrapEstimate: ...
    def ols_joint_xy(self, x: Any, y: Any) -> BootstrapJointEstimate: ...

class BootstrapEstimate:
    """Composable scalar bootstrap estimate bound to a nominal `ResamplingPlan`."""

    @property
    def estimate(self) -> float: ...
    @property
    def std_error(self) -> float: ...
    @property
    def bias(self) -> float: ...
    @property
    def replicates(self) -> NDArray[np.float64]: ...
    @property
    def status(self) -> str: ...
    @property
    def label(self) -> str: ...
    @property
    def n_replicates(self) -> int: ...
    def same_plan(self, other: BootstrapEstimate) -> bool: ...
    def ci(self, method: str = "bca", conf_level: float = 0.95) -> ConfInt | None: ...
    def evidence(self, method: str = "bca", conf_level: float = 0.95) -> dict[str, Any]: ...
    def __neg__(self) -> BootstrapEstimate: ...
    def __pos__(self) -> BootstrapEstimate: ...
    def __add__(self, rhs: BootstrapEstimate | float) -> BootstrapEstimate: ...
    def __radd__(self, lhs: float) -> BootstrapEstimate: ...
    def __sub__(self, rhs: BootstrapEstimate | float) -> BootstrapEstimate: ...
    def __rsub__(self, lhs: float) -> BootstrapEstimate: ...
    def __mul__(self, rhs: BootstrapEstimate | float) -> BootstrapEstimate: ...
    def __rmul__(self, lhs: float) -> BootstrapEstimate: ...
    def __truediv__(self, rhs: BootstrapEstimate | float) -> BootstrapEstimate: ...
    def __rtruediv__(self, lhs: float) -> BootstrapEstimate: ...

class BootstrapJointEstimate:
    """Multi-parameter bootstrap estimate bound to a nominal `ResamplingPlan`."""

    @staticmethod
    def from_replicates(
        plan: ResamplingPlan,
        estimates: Any,
        replicates: Any,
        jackknife_loo: Any | None = None,
        col_names: list[str] | None = None,
    ) -> BootstrapJointEstimate: ...
    @property
    def n_params(self) -> int: ...
    @property
    def n_replicates(self) -> int: ...
    @property
    def estimates(self) -> NDArray[np.float64]: ...
    @property
    def replicates(self) -> NDArray[np.float64]: ...
    @property
    def jackknife_loo(self) -> NDArray[np.float64] | None: ...
    @property
    def col_names(self) -> list[str] | None: ...
    def same_plan(self, other: BootstrapJointEstimate) -> bool: ...
    def vcov(self) -> NDArray[np.float64]: ...
    def std_errors(self) -> NDArray[np.float64]: ...
    def component(self, index: int) -> BootstrapEstimate: ...
    def contrast(self, weights: Any, label: str | None = None) -> BootstrapEstimate: ...

class PosteriorEstimate:
    """Composable 2D `(n_chains, n_draws)` Bayesian posterior estimate bound to a nominal plan."""

    @property
    def label(self) -> str: ...
    @property
    def status(self) -> str: ...
    @property
    def n_chains(self) -> int: ...
    @property
    def n_draws(self) -> int: ...
    @property
    def mean(self) -> float: ...
    @property
    def median(self) -> float: ...
    @property
    def sd(self) -> float: ...
    @property
    def draws(self) -> NDArray[np.float64]: ...
    def same_plan(self, other: PosteriorEstimate) -> bool: ...
    def credible_interval(
        self, kind: str = "equal_tailed", prob: float = 0.95
    ) -> ConfInt | None: ...
    def r_hat(self) -> float: ...
    def ess_bulk(self) -> float: ...
    def ess_tail(self) -> float: ...
    def mcse_mean(self) -> float | None: ...
    def mcse_sd(self) -> float | None: ...
    def evidence(self, kind: str = "equal_tailed", prob: float = 0.95) -> dict[str, Any]: ...
    def __neg__(self) -> PosteriorEstimate: ...
    def __pos__(self) -> PosteriorEstimate: ...
    def __add__(self, rhs: PosteriorEstimate | float) -> PosteriorEstimate: ...
    def __radd__(self, lhs: float) -> PosteriorEstimate: ...
    def __sub__(self, rhs: PosteriorEstimate | float) -> PosteriorEstimate: ...
    def __rsub__(self, lhs: float) -> PosteriorEstimate: ...
    def __mul__(self, rhs: PosteriorEstimate | float) -> PosteriorEstimate: ...
    def __rmul__(self, lhs: float) -> PosteriorEstimate: ...
    def __truediv__(self, rhs: PosteriorEstimate | float) -> PosteriorEstimate: ...
    def __rtruediv__(self, lhs: float) -> PosteriorEstimate: ...

class PreparedFeOls:
    """Prepared multi-way HDFE design bound to a `Sample` for amortized multi-outcome inference."""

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
    def estimate_outcome(
        self,
        y: Any,
        target_col: int = 0,
        weights: Any | None = None,
    ) -> Estimate: ...
    def estimate_outcome_all(
        self,
        y: Any,
        weights: Any | None = None,
    ) -> list[Estimate]: ...

class Sample:
    """Root sample or row selection handle carrying private root identity."""

    @staticmethod
    def from_table(
        data: Any,
        unit: str,
        cluster: str | None = None,
        *,
        time: str | None = None,
    ) -> Sample: ...
    @staticmethod
    def from_ids(
        unit_ids: Any,
        cluster_ids: Any | None = None,
        *,
        time_ids: Any | None = None,
    ) -> Sample: ...
    @property
    def n_root(self) -> int: ...
    @property
    def n_selected(self) -> int: ...
    @property
    def has_clusters(self) -> bool: ...
    @property
    def n_clusters(self) -> int | None: ...
    @property
    def has_time_axis(self) -> bool: ...
    def resampling_plan(
        self,
        scheme: str = "iid",
        *,
        n_replicates: int = 1000,
        seed: int = 0,
        block_length: int | None = None,
        avg_block_len: float | None = None,
    ) -> ResamplingPlan: ...
    def __len__(self) -> int: ...
    def select(
        self,
        ids: Any,
        *,
        data: Any | None = None,
        unit: str | None = None,
    ) -> Sample: ...
    def filter(self, mask: Any) -> Sample: ...
    def ols(
        self,
        formula: str,
        term: str,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> Estimate: ...
    def ols_xy(self, x: Any, y: Any, term_index: int) -> Estimate: ...
    def mean(
        self,
        column: str,
        where: Any | None = None,
        *,
        data: Any | None = None,
        unit: str | None = None,
    ) -> Estimate: ...
    def mean_values(self, y: Any) -> Estimate: ...
    def fit_ols(
        self,
        formula: str,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> OlsStage: ...
    def fit_ols_xy(self, x: Any, y: Any, label: str = "ols_stage") -> OlsStage: ...
    def fit_logit(
        self,
        formula: str,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
    ) -> LogitStage: ...
    def fit_logit_xy(self, x: Any, y: Any, label: str = "logit_stage") -> LogitStage: ...
    def residual_mean(
        self,
        predicted: GeneratedColumn,
        column: str,
        where: Any | None = None,
        *,
        data: Any | None = None,
        unit: str | None = None,
    ) -> Estimate: ...
    def ols_columns(
        self,
        columns: Any,
        y: Any,
        term_index: int,
        label: str | None = None,
    ) -> Estimate: ...
    def from_contributions(
        self,
        value: float,
        signed: Any,
        label: str = "custom",
    ) -> Estimate: ...
    def dml_plr(
        self,
        y: Any,
        d: Any,
        x: Any,
        *,
        target_col: int = 0,
        ml_l: Any | None = None,
        ml_m: Any | None = None,
        score: str = "partialling_out",
        n_folds: int = 5,
        seed: int = 42,
    ) -> Estimate: ...
    def dml_irm(
        self,
        y: Any,
        d: Any,
        x: Any,
        *,
        ml_g: Any | None = None,
        ml_m: Any | None = None,
        score: str = "ate",
        trim: float = 0.01,
        n_folds: int = 5,
        seed: int = 42,
    ) -> Estimate: ...
    def fe_ols(
        self,
        formula: str,
        term: str,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
        weights: Any | None = None,
        drop_singletons: bool = True,
        hdfe_tol: float = 1e-10,
        hdfe_max_iter: int = 10000,
    ) -> Estimate: ...
    def fe_ols_xy(
        self,
        y: Any,
        x: Any,
        fe_groups: Any | None,
        *,
        target_col: int = 0,
        weights: Any | None = None,
        drop_singletons: bool = True,
        hdfe_tol: float = 1e-10,
        hdfe_max_iter: int = 10000,
    ) -> Estimate: ...
    def prepare_fe_ols_xy(
        self,
        x: Any,
        fe_groups: Any | None,
        *,
        weights: Any | None = None,
        drop_singletons: bool = True,
        hdfe_tol: float = 1e-10,
        hdfe_max_iter: int = 10000,
    ) -> PreparedFeOls: ...
    def cox_ph(
        self,
        time: Any,
        event: Any,
        x: Any,
        *,
        target_col: int = 0,
        ties: str = "efron",
        strata: Any | None = None,
        weights: Any | None = None,
        max_iter: int = 100,
        tol: float = 1e-9,
    ) -> Estimate: ...
    def cox_ph_formula(
        self,
        formula: str,
        duration_col: str,
        event_col: str,
        term: str,
        *,
        data: Any | None = None,
        where: Any | None = None,
        unit: str | None = None,
        ties: str = "efron",
        strata: Any | None = None,
        weights: Any | None = None,
        max_iter: int = 100,
        tol: float = 1e-9,
    ) -> Estimate: ...
    def cox_time_varying(
        self,
        start: Any,
        stop: Any,
        event: Any,
        x: Any,
        subject_ids: Any,
        *,
        target_col: int = 0,
        ties: str = "efron",
        strata: Any | None = None,
        weights: Any | None = None,
        max_iter: int = 100,
        tol: float = 1e-9,
    ) -> Estimate: ...

def sample(
    data: Any,
    unit: str,
    cluster: str | None = None,
    *,
    time: str | None = None,
) -> Sample: ...
def sample_from_ids(
    unit_ids: Any,
    cluster_ids: Any | None = None,
    *,
    time_ids: Any | None = None,
) -> Sample: ...
def mean_generated(predicted: GeneratedColumn) -> Estimate: ...
def residual_mean_values(predicted: GeneratedColumn, y: Any) -> Estimate: ...
def ess_basic_matrix(draws: Any) -> float: ...
def hac_mean_test(
    x: Any,
    *,
    kernel: str = "bartlett",
    lags: int | None = None,
    bandwidth: float | None = None,
    auto: str | None = None,
    small_sample_adjust: bool = False,
) -> dict[str, Any]: ...
def weighted_mean_estimate(
    sample: Sample,
    y: Any,
    weights: Any | None = None,
    weight_type: str | None = None,
    missing: str = "raise",
) -> Estimate: ...

__all__ = [
    "BootstrapEstimate",
    "BootstrapJointEstimate",
    "ConfInt",
    "DenominatorCheck",
    "Estimate",
    "Explanation",
    "GeneratedColumn",
    "Inference",
    "LeafInfo",
    "LogitStage",
    "OlsStage",
    "PosteriorEstimate",
    "PreparedFeOls",
    "ResamplingPlan",
    "Sample",
    "ess_basic_matrix",
    "hac_mean_test",
    "mean_generated",
    "residual_mean_values",
    "sample",
    "sample_from_ids",
    "weighted_mean_estimate",
]
