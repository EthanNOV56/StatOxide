"""Type stubs for `statoxide.causal` (backed by native Rust `so-causal`)."""

from collections.abc import Callable, Iterator
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

from statoxide.infer import Estimate, EstimateVec, Sample

LearnerSpecLike: TypeAlias = str | dict[str, Any] | Any | None
RefuterEstimator: TypeAlias = Callable[
    [npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    float,
]

class CausalGraph:
    """Acyclic Directed Mixed Graph (ADMG) for Structural Causal Model identification."""

    def __init__(
        self,
        directed: list[tuple[str, str]] | None = None,
        bidirected: list[tuple[str, str]] | None = None,
    ) -> None: ...
    @staticmethod
    def from_edges(
        directed: list[tuple[str, str]],
        bidirected: list[tuple[str, str]] | None = None,
    ) -> CausalGraph: ...
    @staticmethod
    def from_dot(dot_str: str) -> CausalGraph: ...
    def add_node(self, name: str) -> None: ...
    def add_directed(self, from_node: str, to_node: str) -> None: ...
    def add_bidirected(self, u: str, v: str) -> None: ...
    @property
    def nodes(self) -> list[str]: ...
    def __len__(self) -> int: ...
    def parents(self, node: str) -> list[str]: ...
    def children(self, node: str) -> list[str]: ...
    def bidirected_neighbors(self, node: str) -> list[str]: ...
    def ancestors(self, targets: str | list[str]) -> list[str]: ...
    def descendants(self, targets: str | list[str]) -> list[str]: ...
    def topological_order(self) -> list[str]: ...
    def c_components(self) -> list[list[str]]: ...
    def c_component_of(self, node: str) -> list[str]: ...
    def induced_subgraph(self, nodes: str | list[str]) -> CausalGraph: ...
    def remove_nodes(self, nodes: str | list[str]) -> CausalGraph: ...
    def mutilate_incoming(self, nodes: str | list[str]) -> CausalGraph: ...
    def mutilate_outgoing(self, nodes: str | list[str]) -> CausalGraph: ...
    def d_separated(
        self,
        x: str | list[str],
        y: str | list[str],
        z: str | list[str] | None = None,
    ) -> bool: ...
    def markov_blanket(self, node: str) -> list[str]: ...
    def is_valid_backdoor_set(
        self,
        treatment: str,
        outcome: str,
        z: str | list[str],
    ) -> bool: ...
    def backdoor_sets(self, treatment: str, outcome: str) -> list[list[str]]: ...
    def frontdoor_sets(self, treatment: str, outcome: str) -> list[list[str]]: ...
    def instrumental_variables(
        self,
        treatment: str,
        outcome: str,
        conditioning: str | list[str] | None = None,
    ) -> list[str]: ...
    def identify(self, treatment: str, outcome: str) -> dict[str, Any]: ...
    def identify_joint(
        self,
        y: str | list[str],
        x: str | list[str],
    ) -> dict[str, Any]: ...

class LinearDml:
    """Fitted parametric linear CATE DoubleML model."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    def ate_inference(self, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def se(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def ate(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def y_tilde(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_tilde(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class SparseLinearDml:
    """Fitted high-dimensional Debiased Lasso CATE DoubleML model."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    def ate_inference(self, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def lasso_coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def se(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_values(self) -> npt.NDArray[np.float64]: ...
    @property
    def intercept(self) -> float: ...
    @property
    def ate(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class NonParamDml:
    """Fitted Nonparametric DoubleML CATE model (weighted Robinson R-loss)."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def ate(self) -> float: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_used(self) -> int: ...
    @property
    def y_tilde(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_tilde(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class CausalForestDml:
    """Fitted Causal Forest DML model with BLB pointwise CATE inference."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def ate(self) -> float: ...
    @property
    def variable_importances(self) -> npt.NDArray[np.float64]: ...
    @property
    def y_tilde(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_tilde(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class DrLearner:
    """Fitted Kennedy (2023) Doubly Robust CATE Learner."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def effect_inference(self, x_new: Any, alpha: float = 0.05) -> dict[str, Any]: ...
    @property
    def ate(self) -> float: ...
    @property
    def ate_se(self) -> float: ...
    @property
    def dr_scores(self) -> npt.NDArray[np.float64]: ...
    @property
    def propensity_scores(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...

class CateModel:
    """Fitted meta-learner CATE estimator (`S`, `T`, `X`, or `R`-Learner)."""

    def effect(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    @property
    def ate(self) -> float: ...
    @property
    def kind(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...

class PolicyTree:
    """Fitted globally optimal shallow Doubly-Robust Policy Tree."""

    def predict(self, x_new: Any) -> npt.NDArray[np.int64]: ...
    def evaluate(
        self,
        x: Any,
        rewards: Any,
        alpha: float = 0.05,
    ) -> dict[str, Any]: ...
    @property
    def in_sample_value(self) -> float: ...
    @property
    def always_treat_value(self) -> float: ...
    @property
    def depth(self) -> int: ...
    @property
    def max_depth(self) -> int: ...
    @property
    def min_leaf_size(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class PropensityResult:
    """Frozen propensity-score calibration, overlap trimming, and Kish ESS handle."""

    @property
    def raw(self) -> npt.NDArray[np.float64]: ...
    @property
    def calibrated(self) -> npt.NDArray[np.float64]: ...
    @property
    def processed(self) -> npt.NDArray[np.float64]: ...
    @property
    def keep_mask(self) -> npt.NDArray[np.bool_]: ...
    @property
    def n_kept(self) -> int: ...
    @property
    def n_trimmed(self) -> int: ...
    @property
    def n_extreme(self) -> int: ...
    @property
    def trim_bounds(self) -> tuple[float, float]: ...
    @property
    def ess_treated(self) -> float: ...
    @property
    def ess_control(self) -> float: ...
    @property
    def ess_ate(self) -> float: ...
    @property
    def ess_overlap(self) -> float: ...
    @property
    def platt_params(self) -> tuple[float, float] | None: ...
    def summary(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class DmlExtResult:
    """Frozen Wave B4 DoubleML+ / EconML+ inference handle with AutoInfer 2.0 emission."""

    @property
    def estimator_name(self) -> str: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def estimate(self) -> float: ...
    @property
    def se(self) -> float: ...
    @property
    def std_error(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_stat(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_value(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, float]]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def psi(self) -> npt.NDArray[np.float64]: ...
    @property
    def jacobian(self) -> npt.NDArray[np.float64]: ...
    @property
    def unit_contributions(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_units(self) -> int: ...
    @property
    def alpha(self) -> float: ...
    def to_estimate(self, sample: Sample, index: int = 0) -> Estimate: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class DmlAposResult:
    """Frozen multi-valued discrete APO vector result handle (`DoubleMLAPOS`)."""

    def causal_contrast(self, ref_level: int) -> DmlExtResult: ...
    def to_estimate(self, sample: Sample, index: int = 0) -> Estimate: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> str: ...
    @property
    def levels(self) -> list[int]: ...
    @property
    def result(self) -> DmlExtResult: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_error(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_stat(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_value(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, float]]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_units(self) -> int: ...
    @property
    def alpha(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class DmlDidMultiResult:
    """Frozen staggered multi-period DiD ATT(g, t) result handle (`DoubleMLDIDMulti`)."""

    def aggregate_event_study(self) -> DmlExtResult: ...
    def aggregate_group(self) -> DmlExtResult: ...
    def aggregate_calendar(self) -> DmlExtResult: ...
    def to_estimate(self, sample: Sample, index: int = 0) -> Estimate: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> str: ...
    @property
    def cells(self) -> list[dict[str, int]]: ...
    @property
    def result(self) -> DmlExtResult: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_error(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_stat(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_value(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, float]]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_units(self) -> int: ...
    @property
    def alpha(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class OrthoIvResult:
    """Frozen Orthogonal IV CATE result handle (`EconML` `OrthoIV`)."""

    def effect(self, x_het: Any) -> npt.NDArray[np.float64]: ...
    def to_estimate(self, sample: Sample, index: int = 0) -> Estimate: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> str: ...
    @property
    def result(self) -> DmlExtResult: ...
    @property
    def n_het_features(self) -> int: ...
    @property
    def n_treatments(self) -> int: ...
    @property
    def fit_intercept(self) -> bool: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_error(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_stat(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_value(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, float]]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_units(self) -> int: ...
    @property
    def alpha(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class DynamicDmlResult:
    """Frozen multi-period Dynamic DML result handle (Lewis & Syrgkanis 2021)."""

    def period_effect(self, period: int, x0: Any) -> npt.NDArray[np.float64]: ...
    def to_estimate(self, sample: Sample, index: int = 0) -> Estimate: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> str: ...
    @property
    def result(self) -> DmlExtResult: ...
    @property
    def n_periods(self) -> int: ...
    @property
    def n_treatments(self) -> int: ...
    @property
    def n_x0_features(self) -> int: ...
    @property
    def fit_intercept(self) -> bool: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def coef(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_error(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_stat(self) -> npt.NDArray[np.float64]: ...
    @property
    def p_value(self) -> npt.NDArray[np.float64]: ...
    @property
    def conf_int(self) -> list[dict[str, float]]: ...
    @property
    def vcov(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_units(self) -> int: ...
    @property
    def alpha(self) -> float: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class RScorerResult:
    """Frozen Nie & Wager (2021) R-loss CATE scoring and ensembling handle."""

    def paired_diff_se(self, m1: int, m2: int) -> float: ...
    def softmax_weights(self, eta: float = 1.0) -> npt.NDArray[np.float64]: ...
    def to_estimate(self, sample: Sample, index: int = 0) -> Estimate: ...
    def to_estimate_vec(self, sample: Sample) -> EstimateVec: ...
    def summary(self) -> str: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def scores(self) -> npt.NDArray[np.float64]: ...
    @property
    def losses(self) -> npt.NDArray[np.float64]: ...
    @property
    def baseline_loss(self) -> float: ...
    @property
    def baseline_tau(self) -> npt.NDArray[np.float64]: ...
    @property
    def std_errors(self) -> npt.NDArray[np.float64]: ...
    @property
    def unit_contributions(self) -> npt.NDArray[np.float64]: ...
    @property
    def best_index(self) -> int: ...
    @property
    def best_model(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class DiscoveryResult:
    """Frozen Wave C3 causal discovery result handle (DAG, CPDAG, or PAG)."""

    def to_causal_graph(self) -> CausalGraph: ...
    def summary(self) -> str: ...
    @property
    def algorithm(self) -> str: ...
    @property
    def graph_kind(self) -> str: ...
    @property
    def nodes(self) -> list[str]: ...
    @property
    def endpoints(self) -> list[list[str]]: ...
    @property
    def adjacency(self) -> npt.NDArray[np.int64]: ...
    @property
    def directed_adjacency(self) -> npt.NDArray[np.bool_]: ...
    @property
    def directed_edges(self) -> list[tuple[int, int]]: ...
    @property
    def undirected_edges(self) -> list[tuple[int, int]]: ...
    @property
    def bidirected_edges(self) -> list[tuple[int, int]]: ...
    @property
    def weights(self) -> npt.NDArray[np.float64] | None: ...
    @property
    def causal_order(self) -> list[int] | None: ...
    @property
    def varsortability(self) -> float: ...
    @property
    def standardize_inputs(self) -> bool: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_vars(self) -> int: ...
    @property
    def n_ci_tests(self) -> int: ...
    @property
    def score(self) -> float | None: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class StructuralCausalModel:
    """Graphical Structural Causal Model (`DoWhy.gcm` parity)."""

    def __init__(self, graph: CausalGraph) -> None: ...
    def set_mechanism(
        self,
        node: str,
        mechanism: str,
        gbdt_n_estimators: int = 50,
        gbdt_max_depth: int = 4,
        gbdt_learning_rate: float = 0.1,
        gbdt_min_samples_leaf: int = 10,
        gbdt_seed: int = 42,
    ) -> None: ...
    def fit(self, data: Any, columns: list[str]) -> None: ...
    def sample(self, n_samples: int, seed: int = 42) -> npt.NDArray[np.float64]: ...
    def intervene(
        self,
        interventions: dict[str, float],
        n_samples: int,
        seed: int = 42,
    ) -> npt.NDArray[np.float64]: ...
    def counterfactual(
        self,
        observed_row: Any,
        columns: list[str],
        interventions: dict[str, float],
    ) -> npt.NDArray[np.float64]: ...
    @property
    def nodes_topological(self) -> list[str]: ...
    @property
    def is_fitted(self) -> bool: ...
    def summary(self) -> str: ...

class GcmAttributionResult:
    """Frozen Shapley causal attribution handle returned by `DoWhy.gcm` functions."""

    @property
    def method(self) -> str: ...
    @property
    def target(self) -> str: ...
    @property
    def attributions(self) -> dict[str, float]: ...
    @property
    def total_value(self) -> float: ...
    @property
    def baseline_value(self) -> float: ...
    @property
    def mechanism_p_values(self) -> dict[str, float] | None: ...
    @property
    def mechanism_q_values(self) -> dict[str, float] | None: ...
    def summary(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

# Refutation & sensitivity analysis
def e_value(
    estimate: float,
    ci_bound: float | None = None,
    scale: str = "rr",
    rare_outcome: bool = False,
) -> dict[str, Any]: ...
def cinelli_hazlett_sensitivity(
    estimate: float,
    se: float,
    df: float,
    r2_yz_dx: float | None = None,
    r2_dz_x: float | None = None,
    q: float = 1.0,
    alpha: float = 0.05,
    r2_dz: float | None = None,
) -> dict[str, Any]: ...
def benchmark_confounder(
    estimate: float,
    se: float,
    df: float,
    r2_dxj: float | None = None,
    r2_yxj_d: float | None = None,
    kd: float = 1.0,
    ky: float = 1.0,
    q: float = 1.0,
    alpha: float = 0.05,
    t_benchmark: float | None = None,
) -> dict[str, Any]: ...
def placebo_treatment_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def random_common_cause_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def data_subset_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    subset_fraction: float = 0.8,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def bootstrap_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def dummy_outcome_refuter(
    y: Any,
    d: Any,
    x: Any,
    estimator: RefuterEstimator,
    n_sims: int = 50,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...

# Classical observational causal
def covariate_balance_smd(
    x: Any,
    d: Any,
    weights: Any | None = None,
) -> dict[str, Any]: ...
def crump_overlap_mask(
    propensity: Any,
    alpha: float | None = None,
) -> dict[str, Any]: ...
def fit_matching(
    y: Any,
    d: Any,
    x: Any,
    k: int = 1,
    metric: str = "mahalanobis",
    estimand: str = "ate",
    bias_adjust: bool = True,
    caliper: float | None = None,
    propensity_scores: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_ipw(
    y: Any,
    d: Any,
    x: Any,
    estimand: str = "ate",
    stabilized: bool = True,
    trim: float = 0.01,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
    n_folds: int = 5,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_aipw(
    y: Any,
    d: Any,
    x: Any,
    estimand: str = "ate",
    n_folds: int = 5,
    trim: float = 0.01,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_tmle(
    y: Any,
    d: Any,
    x: Any,
    estimand: str = "ate",
    n_folds: int = 5,
    trim: float = 0.01,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
    max_iter: int = 100,
    tol: float = 1e-10,
    alpha: float = 0.05,
) -> dict[str, Any]: ...

# DoubleML
def fit_dml_plr(
    y: Any,
    d: Any,
    x: Any,
    ml_l: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    score: str = "partialling_out",
    n_folds: int = 5,
    n_rep: int = 1,
    clusters: Any | None = None,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_pliv(
    y: Any,
    d: Any,
    z: Any,
    x: Any,
    ml_l: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    ml_r: LearnerSpecLike = None,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_irm(
    y: Any,
    d: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    score: str = "ate",
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_iivm(
    y: Any,
    d: Any,
    z: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    ml_r: LearnerSpecLike = None,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_did(
    y_pre: Any,
    y_post: Any,
    d: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    in_sample_normalization: bool = True,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_did_cs(
    y: Any,
    d: Any,
    t: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_ssm(
    y: Any,
    d: Any,
    s: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_pi: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def multiplier_bootstrap(
    estimates: Any,
    psi: Any,
    psi_a: Any,
    n_boot: int = 500,
    method: str = "normal",
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]: ...
def dml_sensitivity_bounds(
    dml_result_or_elements: dict[str, Any],
    cf_y: float = 0.03,
    cf_d: float = 0.03,
    rho: float = 1.0,
    alpha: float = 0.05,
    null_hypothesis: float = 0.0,
    index: int = 0,
    clusters: Any | None = None,
) -> dict[str, Any]: ...
def fit_dml_apo(
    y: Any,
    d: Any,
    x: Any,
    treatment_level: int,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    normalize_ipw: bool = False,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_dml_apo_all(
    y: Any,
    d: Any,
    x: Any,
    treatment_levels: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    trim: float = 0.01,
    normalize_ipw: bool = False,
    n_folds: int = 5,
    n_rep: int = 1,
    seed: int = 42,
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def dml_apo_contrast(
    apo_1: dict[str, Any],
    apo_0: dict[str, Any],
    alpha: float = 0.05,
    clusters: Any | None = None,
) -> dict[str, Any]: ...

# EconML CATE, heterogeneity diagnostics & PolicyTree
def fit_linear_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
    fit_intercept: bool = True,
    vcov: str = "hc3",
    clusters: Any | None = None,
    alpha: float = 0.05,
) -> LinearDml: ...
def fit_sparse_linear_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
    fit_intercept: bool = True,
    lambda_init: float | None = None,
    lambda_nodewise: float | None = None,
    alpha: float = 0.05,
) -> SparseLinearDml: ...
def fit_nonparam_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    ml_final: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    min_t_tilde_tol: float = 1e-4,
    seed: int = 42,
) -> NonParamDml: ...
def fit_causal_forest_dml(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    n_trees: int = 100,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
    sample_fraction: float = 0.5,
    honesty: bool = True,
    honesty_fraction: float = 0.5,
    min_node_size: int = 5,
    max_depth: int = 12,
    mtry: int | None = None,
    alpha_imbalance: float = 0.05,
    num_groups: int = 50,
) -> CausalForestDml: ...
def fit_dr_learner(
    y: Any,
    d: Any,
    x: Any,
    w: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    final_model: LearnerSpecLike = None,
    n_folds: int = 5,
    seed: int = 42,
    trim: float = 0.01,
    alpha: float = 0.05,
    fit_intercept: bool = True,
    vcov: str = "hc3",
    n_trees: int = 100,
) -> DrLearner: ...
def fit_s_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_overall: LearnerSpecLike = None,
    seed: int = 42,
) -> CateModel: ...
def fit_t_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_0: LearnerSpecLike = None,
    ml_1: LearnerSpecLike = None,
    seed: int = 42,
) -> CateModel: ...
def fit_x_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_0: LearnerSpecLike = None,
    ml_1: LearnerSpecLike = None,
    cate_0: LearnerSpecLike = None,
    cate_1: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    seed: int = 42,
) -> CateModel: ...
def fit_r_learner(
    y: Any,
    d: Any,
    x: Any,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    ml_tau: LearnerSpecLike = None,
    n_folds: int = 5,
    discrete_treatment: bool = False,
    seed: int = 42,
) -> CateModel: ...
def blp_test(
    y_tilde: Any,
    t_tilde: Any,
    cate_hat: Any | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def gates_test(
    dr_scores: Any,
    cate_hat: Any,
    n_groups: int = 5,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def uplift_qini_autoc(
    dr_scores: Any,
    cate_hat: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def fit_policy_tree(
    x: Any,
    rewards: Any,
    depth: int = 2,
    min_leaf_size: int = 5,
    max_thresholds: int | None = None,
) -> PolicyTree: ...

# Wave B4 Propensity Processing & DoubleML+ / EconML+
def process_propensity(
    e_raw: Any,
    d: Any,
    calibration: str = "none",
    calibration_cv: bool = False,
    trim: str = "none",
    trim_threshold: float | None = None,
    clip: float = 0.01,
    normalize_ipw: bool = False,
    folds: Any | None = None,
    seed: int = 42,
) -> PropensityResult: ...
def fit_dml_lplr(
    y: Any,
    d: Any,
    x: Any,
    ml_m_prob: LearnerSpecLike = None,
    ml_a: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    score: str = "nuisance_space",
    n_folds: int = 5,
    n_folds_inner: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
    clusters: Any | None = None,
) -> DmlExtResult: ...
def fit_dml_plpr(
    y: Any,
    d: Any,
    x: Any,
    unit_ids: Any,
    time_ids: Any,
    ml_l: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    transform: str = "within",
    score: str = "partialling_out",
    n_folds: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
) -> DmlExtResult: ...
def fit_dml_pq(
    y: Any,
    d: Any,
    x: Any,
    quantile: float = 0.5,
    treatment_level: int = 1,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    n_folds: int = 5,
    clip: float = 0.01,
    normalize_ipw: bool = True,
    calibration: str = "none",
    calibration_cv: bool = False,
    trim: str = "none",
    trim_threshold: float | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    clusters: Any | None = None,
) -> DmlExtResult: ...
def fit_dml_lpq(
    y: Any,
    d: Any,
    z: Any,
    x: Any,
    quantile: float = 0.5,
    treatment_level: int = 1,
    ml_g: LearnerSpecLike = None,
    ml_m_z: LearnerSpecLike = None,
    ml_m_d: LearnerSpecLike = None,
    n_folds: int = 5,
    clip: float = 0.01,
    normalize_ipw: bool = True,
    calibration: str = "none",
    calibration_cv: bool = False,
    trim: str = "none",
    trim_threshold: float | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    clusters: Any | None = None,
) -> DmlExtResult: ...
def fit_dml_cvar(
    y: Any,
    d: Any,
    x: Any,
    quantile: float = 0.5,
    treatment_level: int = 1,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    n_folds: int = 5,
    clip: float = 0.01,
    normalize_ipw: bool = True,
    calibration: str = "none",
    calibration_cv: bool = False,
    trim: str = "none",
    trim_threshold: float | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    clusters: Any | None = None,
) -> DmlExtResult: ...
def fit_dml_qte(
    y: Any,
    d: Any,
    x: Any,
    quantiles: Any | None = None,
    method: str = "pq",
    z: Any | None = None,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    ml_m_d: LearnerSpecLike = None,
    n_folds: int = 5,
    clip: float = 0.01,
    normalize_ipw: bool = True,
    calibration: str = "none",
    calibration_cv: bool = False,
    trim: str = "none",
    trim_threshold: float | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    clusters: Any | None = None,
) -> DmlExtResult: ...
def fit_dml_apos(
    y: Any,
    d: Any,
    x: Any,
    levels: Any | None = None,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    n_folds: int = 5,
    clip: float = 0.01,
    normalize_ipw: bool = True,
    calibration: str = "none",
    calibration_cv: bool = False,
    trim: str = "none",
    trim_threshold: float | None = None,
    alpha: float = 0.05,
    seed: int = 42,
    clusters: Any | None = None,
) -> DmlAposResult: ...
def fit_dml_did_multi(
    y: Any,
    time_periods: Any,
    cohorts: Any,
    x: Any,
    ml_g: LearnerSpecLike = None,
    ml_m: LearnerSpecLike = None,
    control_group: str = "never_treated",
    pre_period_mode: str = "standard",
    score: str = "observational",
    anticipation: int = 0,
    n_folds: int = 5,
    clip: float = 0.01,
    normalize_ipw: bool = True,
    calibration: str = "none",
    calibration_cv: bool = False,
    trim: str = "none",
    trim_threshold: float | None = None,
    alpha: float = 0.05,
    seed: int = 42,
) -> DmlDidMultiResult: ...
def fit_ortho_iv(
    y: Any,
    t: Any,
    z: Any,
    x_het: Any,
    w_ctrl: Any | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    ml_z: LearnerSpecLike = None,
    projection: bool = False,
    fit_intercept: bool = True,
    n_folds: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
    clusters: Any | None = None,
) -> OrthoIvResult: ...
def fit_dynamic_dml(
    y_final: Any,
    t_seq: Any,
    x_seq: Any,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    fit_intercept: bool = True,
    n_folds: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
) -> DynamicDmlResult: ...
def score_r_loss(
    y: Any,
    t: Any,
    x: Any,
    candidate_cates: Any,
    names: list[str] | None = None,
    ml_y: LearnerSpecLike = None,
    ml_t: LearnerSpecLike = None,
    n_folds: int = 5,
    seed: int = 42,
) -> RScorerResult: ...

# Wave C3 Causal Discovery & DoWhy.gcm
def ci_test(
    x: Any,
    a: int,
    b: int,
    cond: Any | None = None,
    test: str = "fisher_z",
    gamma: float | None = None,
    num_f: int = 25,
    seed: int = 42,
) -> dict[str, Any]: ...
def discover_pc(
    x: Any,
    node_names: list[str] | None = None,
    ci_test: str = "fisher_z",
    alpha: float = 0.05,
    max_cond_set: int | None = None,
    standardize_inputs: bool = False,
    gamma: float | None = None,
    num_f: int = 25,
    seed: int = 42,
) -> DiscoveryResult: ...
def discover_fci(
    x: Any,
    node_names: list[str] | None = None,
    ci_test: str = "fisher_z",
    alpha: float = 0.05,
    max_cond_set: int | None = 3,
    standardize_inputs: bool = False,
    gamma: float | None = None,
    num_f: int = 25,
    seed: int = 42,
) -> DiscoveryResult: ...
def discover_ges(
    x: Any,
    node_names: list[str] | None = None,
    score: str = "bic",
    penalty_discount: float = 0.5,
    ess: float = 10.0,
    max_parents: int | None = None,
    standardize_inputs: bool = False,
) -> DiscoveryResult: ...
def discover_direct_lingam(
    x: Any,
    node_names: list[str] | None = None,
    weight_threshold: float = 1e-4,
    n_lambdas: int = 25,
    standardize_inputs: bool = False,
) -> DiscoveryResult: ...
def discover_dagma(
    x: Any,
    node_names: list[str] | None = None,
    lambda1: float = 0.02,
    w_threshold: float = 0.3,
    s_schedule: Any | None = None,
    mu_schedule: Any | None = None,
    max_iter_per_stage: int = 300,
    standardize_inputs: bool = False,
) -> DiscoveryResult: ...
def varsortability(x: Any, directed_adj: Any) -> float: ...
def structural_hamming_distance(est: Any, truth: Any) -> int: ...
def skeleton_f1(est: Any, truth: Any) -> float: ...
def orientation_f1(est: Any, truth: Any) -> float: ...
def attribute_anomalies(
    scm: StructuralCausalModel,
    target: str,
    anomalous_row: Any,
    columns: list[str],
    scorer: str = "median_cdf_quantile",
    n_background: int = 3000,
    n_permutations: int = 200,
    seed: int = 42,
) -> GcmAttributionResult: ...
def distribution_change_attribution(
    scm_old: StructuralCausalModel,
    scm_new: StructuralCausalModel,
    target: str,
    metric: str = "mean_diff",
    n_samples: int = 2000,
    n_permutations: int = 200,
    fdr_alpha: float | None = None,
    seed: int = 42,
) -> GcmAttributionResult: ...
def intrinsic_causal_influence(
    scm: StructuralCausalModel,
    target: str,
    metric: str = "variance",
    n_base: int = 200,
    n_rand: int = 100,
    n_permutations: int = 200,
    seed: int = 42,
) -> GcmAttributionResult: ...

__all__ = [
    "CateModel",
    "CausalForestDml",
    "CausalGraph",
    "DiscoveryResult",
    "DmlAposResult",
    "DmlDidMultiResult",
    "DmlExtResult",
    "DrLearner",
    "DynamicDmlResult",
    "GcmAttributionResult",
    "LinearDml",
    "NonParamDml",
    "OrthoIvResult",
    "PolicyTree",
    "PropensityResult",
    "RScorerResult",
    "SparseLinearDml",
    "StructuralCausalModel",
    "attribute_anomalies",
    "benchmark_confounder",
    "blp_test",
    "bootstrap_refuter",
    "ci_test",
    "cinelli_hazlett_sensitivity",
    "covariate_balance_smd",
    "crump_overlap_mask",
    "data_subset_refuter",
    "discover_dagma",
    "discover_direct_lingam",
    "discover_fci",
    "discover_ges",
    "discover_pc",
    "distribution_change_attribution",
    "dml_apo_contrast",
    "dml_sensitivity_bounds",
    "dummy_outcome_refuter",
    "e_value",
    "fit_aipw",
    "fit_causal_forest_dml",
    "fit_dml_apo",
    "fit_dml_apo_all",
    "fit_dml_apos",
    "fit_dml_cvar",
    "fit_dml_did",
    "fit_dml_did_cs",
    "fit_dml_did_multi",
    "fit_dml_iivm",
    "fit_dml_irm",
    "fit_dml_lplr",
    "fit_dml_lpq",
    "fit_dml_pliv",
    "fit_dml_plpr",
    "fit_dml_plr",
    "fit_dml_pq",
    "fit_dml_qte",
    "fit_dml_ssm",
    "fit_dr_learner",
    "fit_dynamic_dml",
    "fit_ipw",
    "fit_linear_dml",
    "fit_matching",
    "fit_nonparam_dml",
    "fit_ortho_iv",
    "fit_policy_tree",
    "fit_r_learner",
    "fit_s_learner",
    "fit_sparse_linear_dml",
    "fit_t_learner",
    "fit_tmle",
    "fit_x_learner",
    "gates_test",
    "intrinsic_causal_influence",
    "multiplier_bootstrap",
    "orientation_f1",
    "placebo_treatment_refuter",
    "process_propensity",
    "random_common_cause_refuter",
    "score_r_loss",
    "skeleton_f1",
    "structural_hamming_distance",
    "uplift_qini_autoc",
    "varsortability",
]
