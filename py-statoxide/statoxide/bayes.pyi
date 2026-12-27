"""Type stubs for `statoxide.bayes` (backed by native Rust `so-bayes`)."""

from typing import Any

from .infer import PosteriorEstimate

class Var:
    """Lightweight handle to a differentiable graph node inside a `ModelBuilder`."""

    def __add__(self, other: Var | float) -> Var: ...
    def __radd__(self, other: Var | float) -> Var: ...
    def __sub__(self, other: Var | float) -> Var: ...
    def __rsub__(self, other: Var | float) -> Var: ...
    def __mul__(self, other: Var | float) -> Var: ...
    def __rmul__(self, other: Var | float) -> Var: ...
    def __truediv__(self, other: Var | float) -> Var: ...
    def __rtruediv__(self, other: Var | float) -> Var: ...
    def __neg__(self) -> Var: ...
    def __abs__(self) -> Var: ...
    def exp(self) -> Var: ...
    def ln(self) -> Var: ...
    def ln_1p(self) -> Var: ...
    def sqrt(self) -> Var: ...
    def square(self) -> Var: ...
    def abs(self) -> Var: ...
    def tanh(self) -> Var: ...
    def expit(self) -> Var: ...
    def softplus(self) -> Var: ...
    def logit(self) -> Var: ...
    def lgamma(self) -> Var: ...

class InferenceData:
    """Posterior draws, sampler diagnostics, and optional pointwise log-likelihoods."""

    @property
    def param_names(self) -> list[str]: ...
    @property
    def unconstrained_dim(self) -> int: ...
    @property
    def n_chains(self) -> int: ...
    @property
    def n_draws(self) -> int: ...
    @property
    def n_warmup(self) -> int: ...
    def posterior(self) -> dict[str, Any]: ...
    def posterior_array(self) -> Any: ...
    def posterior_estimate(self, name: str) -> PosteriorEstimate: ...
    def unconstrained_array(self) -> Any: ...
    def log_likelihood(self) -> Any | None: ...
    def sample_stats(self) -> dict[str, Any]: ...
    def mclmc_diagnostics(self) -> dict[str, Any] | None: ...
    def summary(self, hdi_prob: float = 0.94) -> list[dict[str, Any]]: ...
    def psis_loo(self) -> dict[str, Any]: ...
    def waic(self) -> dict[str, Any]: ...
    def bfmi(self) -> Any: ...
    def __arrow_c_stream__(self, requested_schema: Any | None = None) -> Any: ...
    def to_arrow(self) -> Any: ...
    def to_arviz(self) -> Any: ...

class CompiledModel:
    """Immutable, thread-safe compiled Bayesian model for MCMC, VI, SMC, and PPC."""

    @property
    def param_names(self) -> list[str]: ...
    @property
    def unconstrained_names(self) -> list[str]: ...
    @property
    def obs_names(self) -> list[str]: ...
    @property
    def unconstrained_dim(self) -> int: ...
    @property
    def n_obs(self) -> int: ...
    def eval_logp_and_grad(self, z: Any) -> tuple[float, Any]: ...
    def eval_logp(self, z: Any) -> float: ...
    def constrain_draw(self, z: Any) -> Any: ...
    def eval_pointwise_log_lik(self, u: Any) -> Any: ...
    def sample_prior_unconstrained(self, n_draws: int = 500, seed: int = 42) -> Any: ...
    def sample_nuts(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        target_accept: float = 0.8,
        max_treedepth: int = 10,
        mass_matrix: str = "fisher_diag",
        compute_log_lik: bool = True,
        seed: int = 42,
        max_delta_h: float = 1000.0,
        init_step_size: float | None = None,
        init: Any | None = None,
        init_radius: float = 1.0,
        max_rank: int | None = None,
    ) -> InferenceData: ...
    def sample_walnuts(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        target_accept: float = 0.8,
        max_treedepth: int = 10,
        max_halving_level: int = 8,
        micro_energy_tol: float = 0.25,
        max_stop_prob: float = 0.85,
        mass_matrix: str = "fisher_diag",
        compute_log_lik: bool = True,
        seed: int = 42,
        max_delta_h: float = 1000.0,
        init_step_size: float | None = None,
        init: Any | None = None,
        init_radius: float = 1.0,
        max_rank: int | None = None,
    ) -> InferenceData: ...
    def sample_mclmc(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        target_eevpd: float = 5e-4,
        max_eevpd: float = 0.05,
        adapt_mass_matrix: bool = True,
        compute_log_lik: bool = True,
        seed: int = 42,
        init_step_size: float | None = None,
        init_l: float | None = None,
        init: Any | None = None,
        init_radius: float = 1.0,
    ) -> InferenceData: ...
    def sample_hmc(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        n_leapfrog: int = 15,
        target_accept: float = 0.65,
        mass_matrix: str = "fisher_diag",
        compute_log_lik: bool = True,
        seed: int = 42,
        max_delta_h: float = 1000.0,
        init_step_size: float | None = None,
        init: Any | None = None,
        init_radius: float = 1.0,
        max_rank: int | None = None,
    ) -> InferenceData: ...
    def sample_slice(
        self,
        n_draws: int = 500,
        n_warmup: int = 250,
        n_chains: int = 4,
        initial_width: float = 1.0,
        max_stepping_out: int = 25,
        compute_log_lik: bool = True,
        seed: int = 42,
        init: Any | None = None,
        init_radius: float = 1.0,
    ) -> InferenceData: ...
    def sample_metropolis(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        initial_scale: float = 0.5,
        target_accept: float = 0.234,
        compute_log_lik: bool = True,
        seed: int = 42,
        init: Any | None = None,
        init_radius: float = 1.0,
    ) -> InferenceData: ...
    def sample_smc(
        self,
        n_particles: int = 1000,
        n_chains: int = 2,
        ess_threshold: float = 0.5,
        kernel: str = "mh",
        n_steps: int = 5,
        seed: int = 42,
        hmc_leapfrog: int = 5,
        hmc_step_size: float = 0.25,
        max_stages: int = 200,
        compute_log_lik: bool = True,
    ) -> dict[str, Any]: ...
    def fit_advi(
        self,
        mode: str = "mean_field",
        n_iter: int = 2000,
        n_mc_samples: int = 4,
        lr: float = 0.05,
        n_draws: int = 1000,
        seed: int = 42,
        tol: float = 1e-4,
        max_grad_norm: float = 100.0,
        init: Any | None = None,
        compute_log_lik: bool = False,
    ) -> dict[str, Any]: ...
    def fit_pathfinder(
        self,
        n_paths: int = 4,
        n_draws: int = 1000,
        max_iter: int = 200,
        seed: int = 42,
        history_size: int = 6,
        elbo_draws: int = 12,
        draws_per_path: int = 400,
        grad_tol: float = 1e-7,
        init_radius: float = 2.0,
        init: Any | None = None,
        compute_log_lik: bool = False,
    ) -> dict[str, Any]: ...
    def fit_laplace(
        self,
        n_draws: int = 1000,
        max_iter: int = 500,
        seed: int = 42,
        grad_tol: float = 1e-9,
        min_eig: float = 1e-6,
        init: Any | None = None,
        compute_log_lik: bool = False,
    ) -> dict[str, Any]: ...
    def eval_marginal_laplace(
        self,
        theta: Any,
        theta_indices: Any,
        latent_indices: Any,
        u_init: Any | None = None,
        inner_max_iter: int = 50,
        inner_grad_tol: float = 1e-10,
        max_lm_damping: float = 1e12,
    ) -> dict[str, Any]: ...
    def fit_marginal_laplace(
        self,
        theta_indices: Any,
        latent_indices: Any,
        init_theta: Any | None = None,
        init_u: Any | None = None,
        inner_max_iter: int = 50,
        inner_grad_tol: float = 1e-10,
        outer_max_iter: int = 200,
        outer_grad_tol: float = 1e-6,
        compute_outer_hessian: bool = True,
        fd_step: float = 1e-5,
        max_lm_damping: float = 1e12,
    ) -> dict[str, Any]: ...
    def sample_prior_predictive(
        self,
        n_draws: int = 500,
        seed: int = 42,
    ) -> dict[str, Any]: ...
    def sample_posterior_predictive(
        self,
        idata: InferenceData,
        seed: int = 42,
    ) -> dict[str, Any]: ...

class ModelBuilder:
    """Native Rust probabilistic programming graph builder."""

    def __init__(self) -> None: ...
    # Scalar priors
    def normal(
        self,
        name: str,
        mu: Var | float | None = None,
        sigma: Var | float | None = None,
    ) -> Var: ...
    def half_normal(self, name: str, sigma: Var | float | None = None) -> Var: ...
    def student_t(
        self,
        name: str,
        df: Var | float,
        loc: Var | float | None = None,
        scale: Var | float | None = None,
    ) -> Var: ...
    def cauchy(
        self,
        name: str,
        loc: Var | float | None = None,
        scale: Var | float | None = None,
    ) -> Var: ...
    def half_cauchy(self, name: str, scale: Var | float | None = None) -> Var: ...
    def exponential(self, name: str, rate: Var | float | None = None) -> Var: ...
    def gamma(
        self,
        name: str,
        shape: Var | float,
        rate: Var | float | None = None,
    ) -> Var: ...
    def inverse_gamma(
        self,
        name: str,
        shape: Var | float,
        scale: Var | float | None = None,
    ) -> Var: ...
    def beta(
        self,
        name: str,
        alpha: Var | float | None = None,
        beta: Var | float | None = None,
    ) -> Var: ...
    def log_normal(
        self,
        name: str,
        mu: Var | float | None = None,
        sigma: Var | float | None = None,
    ) -> Var: ...
    def uniform(self, name: str, low: float = 0.0, high: float = 1.0) -> Var: ...
    def laplace(
        self,
        name: str,
        loc: Var | float | None = None,
        scale: Var | float | None = None,
    ) -> Var: ...
    # Vector & structured priors
    def normal_vec(
        self,
        name: str,
        dim: int,
        mu: Var | float | None = None,
        sigma: Var | float | None = None,
    ) -> list[Var]: ...
    def ordered_normal(
        self,
        name: str,
        dim: int,
        mu: Var | float | None = None,
        sigma: Var | float | None = None,
    ) -> list[Var]: ...
    def half_normal_vec(
        self,
        name: str,
        dim: int,
        sigma: Var | float | None = None,
    ) -> list[Var]: ...
    def student_t_vec(
        self,
        name: str,
        dim: int,
        df: Var | float,
        loc: Var | float | None = None,
        scale: Var | float | None = None,
    ) -> list[Var]: ...
    def exponential_vec(
        self,
        name: str,
        dim: int,
        rate: Var | float | None = None,
    ) -> list[Var]: ...
    def gamma_vec(
        self,
        name: str,
        dim: int,
        shape: Var | float,
        rate: Var | float | None = None,
    ) -> list[Var]: ...
    def beta_vec(
        self,
        name: str,
        dim: int,
        alpha: Var | float | None = None,
        beta: Var | float | None = None,
    ) -> list[Var]: ...
    def dirichlet(self, name: str, alpha: Any) -> list[Var]: ...
    def lkj_cholesky(
        self,
        name: str,
        dim: int,
        eta: Var | float | None = None,
    ) -> list[Var]: ...
    # Algebra & deterministics
    def constant(self, val: float) -> Var: ...
    def dot(self, a: Any, b: Any) -> Var: ...
    def linear_combination(self, weights: Any, vars: Any) -> Var: ...
    def sum(self, vars: Any) -> Var: ...
    def logsumexp(self, vars: Any) -> Var: ...
    def deterministic(self, name: str, var: Var | float) -> Var: ...
    # Observations & potentials
    def observe_normal(
        self,
        name: str,
        mu: Any,
        sigma: Any,
        y: Any,
    ) -> None: ...
    def observe_normal_known_sd(
        self,
        name: str,
        mu: Any,
        sigma: Any,
        y: Any,
    ) -> None: ...
    def observe_linear_normal(
        self,
        name: str,
        x: Any,
        beta: Any,
        sigma: Var | float,
        y: Any,
        intercept: Var | float | None = None,
    ) -> None: ...
    def observe_bernoulli(self, name: str, p: Var | float, y: Any) -> None: ...
    def observe_binomial(
        self,
        name: str,
        n_trials: int,
        p: Var | float,
        k: int,
    ) -> None: ...
    def observe_bernoulli_logit(self, name: str, logit_p: Any, y: Any) -> None: ...
    def observe_linear_bernoulli_logit(
        self,
        name: str,
        x: Any,
        beta: Any,
        y: Any,
        intercept: Var | float | None = None,
    ) -> None: ...
    def observe_poisson_log(self, name: str, log_rate: Any, y: Any) -> None: ...
    def observe_linear_poisson_log(
        self,
        name: str,
        x: Any,
        beta: Any,
        y: Any,
        intercept: Var | float | None = None,
    ) -> None: ...
    def observe_student_t(
        self,
        name: str,
        df: Var | float,
        loc: Any,
        scale: Var | float,
        y: Any,
    ) -> None: ...
    def observe_exponential(self, name: str, rate: Any, y: Any) -> None: ...
    def observe_gamma(
        self,
        name: str,
        shape: Var | float,
        rate: Any,
        y: Any,
    ) -> None: ...
    def observe_beta(self, name: str, alpha: Any, beta: Any, y: Any) -> None: ...
    def observe_multinomial(self, name: str, probs: Any, counts: Any) -> None: ...
    def add_potential(self, name: str, var: Var | float) -> None: ...
    def compile(self) -> CompiledModel: ...

class BayesFormulaModel:
    """Compiled `brms`/`Bambi`-style Bayesian formula model."""

    def __init__(
        self,
        formula: str,
        data: Any,
        family: str = "gaussian",
        missing: str = "raise",
        random_effects_param: str = "non_centered",
        center_predictors: bool = True,
        scale_prior: str = "exponential",
        prior_scale_multiplier: float = 2.5,
        lkj_eta: float = 2.0,
        binomial_trials_col: str | None = None,
        binomial_trials: Any | None = None,
    ) -> None: ...
    @property
    def family(self) -> str: ...
    @property
    def random_effects_param(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def kept_rows(self) -> Any: ...
    @property
    def response(self) -> Any: ...
    @property
    def binomial_trials(self) -> Any | None: ...
    @property
    def has_intercept(self) -> bool: ...
    @property
    def centered_predictors(self) -> bool: ...
    @property
    def fixed_effect_names(self) -> list[str]: ...
    @property
    def predictor_means(self) -> Any: ...
    @property
    def predictor_sds(self) -> Any: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def unconstrained_names(self) -> list[str]: ...
    @property
    def unconstrained_dim(self) -> int: ...
    @property
    def theta_indices(self) -> list[int]: ...
    @property
    def u_indices(self) -> list[int]: ...
    @property
    def random_effect_blocks(self) -> list[dict[str, Any]]: ...
    def compiled(self) -> CompiledModel: ...
    def sample_nuts(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        target_accept: float = 0.8,
        max_treedepth: int = 10,
        mass_matrix: str = "fisher_diag",
        compute_log_lik: bool = True,
        seed: int = 42,
        max_delta_h: float = 1000.0,
        init_step_size: float | None = None,
        init: Any | None = None,
        init_radius: float = 1.0,
        max_rank: int | None = None,
    ) -> InferenceData: ...
    def sample_walnuts(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        target_accept: float = 0.8,
        max_treedepth: int = 10,
        max_halving_level: int = 8,
        micro_energy_tol: float = 0.25,
        max_stop_prob: float = 0.85,
        mass_matrix: str = "fisher_diag",
        compute_log_lik: bool = True,
        seed: int = 42,
        max_delta_h: float = 1000.0,
        init_step_size: float | None = None,
        init: Any | None = None,
        init_radius: float = 1.0,
        max_rank: int | None = None,
    ) -> InferenceData: ...
    def sample_mclmc(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        target_eevpd: float = 5e-4,
        max_eevpd: float = 0.05,
        adapt_mass_matrix: bool = True,
        compute_log_lik: bool = True,
        seed: int = 42,
        init_step_size: float | None = None,
        init_l: float | None = None,
        init: Any | None = None,
        init_radius: float = 1.0,
    ) -> InferenceData: ...
    def fit_laplace(
        self,
        n_draws: int = 1000,
        max_iter: int = 500,
        seed: int = 42,
        grad_tol: float = 1e-9,
        min_eig: float = 1e-6,
        init: Any | None = None,
        compute_log_lik: bool = False,
    ) -> dict[str, Any]: ...
    def fit_advi(
        self,
        mode: str = "mean_field",
        n_iter: int = 2000,
        n_mc_samples: int = 4,
        lr: float = 0.05,
        n_draws: int = 1000,
        seed: int = 42,
        tol: float = 1e-4,
        max_grad_norm: float = 100.0,
        init: Any | None = None,
        compute_log_lik: bool = False,
    ) -> dict[str, Any]: ...
    def fit_pathfinder(
        self,
        n_paths: int = 4,
        n_draws: int = 1000,
        max_iter: int = 200,
        seed: int = 42,
        history_size: int = 6,
        elbo_draws: int = 12,
        draws_per_path: int = 400,
        grad_tol: float = 1e-7,
        init_radius: float = 2.0,
        init: Any | None = None,
        compute_log_lik: bool = False,
    ) -> dict[str, Any]: ...
    def eval_marginal_laplace(
        self,
        theta: Any,
        theta_indices: Any | None = None,
        latent_indices: Any | None = None,
        u_init: Any | None = None,
        inner_max_iter: int = 50,
        inner_grad_tol: float = 1e-10,
        max_lm_damping: float = 1e12,
    ) -> dict[str, Any]: ...
    def fit_marginal_laplace(
        self,
        theta_indices: Any | None = None,
        latent_indices: Any | None = None,
        init_theta: Any | None = None,
        init_u: Any | None = None,
        inner_max_iter: int = 50,
        inner_grad_tol: float = 1e-10,
        outer_max_iter: int = 200,
        outer_grad_tol: float = 1e-6,
        compute_outer_hessian: bool = True,
        fd_step: float = 1e-5,
        max_lm_damping: float = 1e12,
    ) -> dict[str, Any]: ...
    def eval_pointwise_log_lik(self, idata: InferenceData) -> Any: ...
    def sample_posterior_predictive(self, idata: InferenceData, seed: int = 42) -> Any: ...

# Module-level MCMC, Sparse Laplace & Formula PPL entrypoints
def eval_marginal_laplace(
    model: CompiledModel | BayesFormulaModel,
    theta: Any,
    theta_indices: Any | None = None,
    latent_indices: Any | None = None,
    u_init: Any | None = None,
    inner_max_iter: int = 50,
    inner_grad_tol: float = 1e-10,
    max_lm_damping: float = 1e12,
) -> dict[str, Any]: ...
def fit_marginal_laplace(
    model: CompiledModel | BayesFormulaModel,
    theta_indices: Any | None = None,
    latent_indices: Any | None = None,
    init_theta: Any | None = None,
    init_u: Any | None = None,
    inner_max_iter: int = 50,
    inner_grad_tol: float = 1e-10,
    outer_max_iter: int = 200,
    outer_grad_tol: float = 1e-6,
    compute_outer_hessian: bool = True,
    fd_step: float = 1e-5,
    max_lm_damping: float = 1e12,
) -> dict[str, Any]: ...
def fit_bayes_formula(
    formula: str,
    data: Any,
    family: str = "gaussian",
    method: str = "nuts",
    missing: str = "raise",
    random_effects_param: str = "non_centered",
    center_predictors: bool = True,
    scale_prior: str = "exponential",
    prior_scale_multiplier: float = 2.5,
    lkj_eta: float = 2.0,
    binomial_trials_col: str | None = None,
    binomial_trials: Any | None = None,
    n_draws: int = 500,
    n_warmup: int = 500,
    n_chains: int = 4,
    target_accept: float = 0.8,
    max_treedepth: int = 10,
    mass_matrix: str = "fisher_diag",
    hdi_prob: float = 0.94,
    seed: int = 42,
    max_rank: int | None = None,
) -> dict[str, Any]: ...

# Calibration diagnostics suite
def sbc_from_ranks(
    ranks: Any,
    max_rank: int,
    param_names: list[str] | None = None,
    alpha: float = 0.05,
    max_eval_bins: int = 64,
) -> dict[str, Any]: ...
def sbc_from_draws(
    prior_draws: Any,
    posterior_draws: Any,
    param_names: list[str] | None = None,
    n_post_draws: int | None = None,
    alpha: float = 0.05,
    max_eval_bins: int = 64,
    seed: int = 42,
) -> dict[str, Any]: ...
def loo_pit(
    y: Any,
    y_rep: Any,
    log_lik: Any,
    discrete: bool = False,
    alpha: float = 0.05,
    max_eval_bins: int = 64,
    seed: int = 42,
) -> dict[str, Any]: ...
def loo_pit_continuous(
    y: Any,
    y_rep: Any,
    log_lik: Any,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def loo_pit_discrete(
    y: Any,
    y_rep: Any,
    log_lik: Any,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def loo_pit_discrete_cdf(
    cdf_lower: Any,
    cdf_upper: Any,
    log_lik: Any,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]: ...
def ess_adjusted_bh_test(
    idata: InferenceData,
    reference: Any,
    q: float = 0.001,
    max_r_hat: float = 1.05,
    min_ess: float = 100.0,
    param_names: list[str] | None = None,
) -> dict[str, Any]: ...

# Module-level MCMC entrypoints
def sample_walnuts(
    model: CompiledModel,
    n_draws: int = 1000,
    n_warmup: int = 1000,
    n_chains: int = 4,
    target_accept: float = 0.8,
    max_treedepth: int = 10,
    max_halving_level: int = 8,
    micro_energy_tol: float = 0.25,
    max_stop_prob: float = 0.85,
    mass_matrix: str = "fisher_diag",
    compute_log_lik: bool = True,
    seed: int = 42,
    max_delta_h: float = 1000.0,
    init_step_size: float | None = None,
    init: Any | None = None,
    init_radius: float = 1.0,
    max_rank: int | None = None,
) -> InferenceData: ...
def sample_mclmc(
    model: CompiledModel,
    n_draws: int = 1000,
    n_warmup: int = 1000,
    n_chains: int = 4,
    target_eevpd: float = 5e-4,
    max_eevpd: float = 0.05,
    adapt_mass_matrix: bool = True,
    compute_log_lik: bool = True,
    seed: int = 42,
    init_step_size: float | None = None,
    init_l: float | None = None,
    init: Any | None = None,
    init_radius: float = 1.0,
) -> InferenceData: ...

# High-level Bayesian presets
def bayesian_linear_regression(
    x: Any,
    y: Any,
    fit_intercept: bool = True,
    beta_prior_sd: float = 5.0,
    intercept_prior_sd: float = 10.0,
    sigma_prior: str = "half_normal",
    sigma_prior_scale: float = 5.0,
    n_draws: int = 500,
    n_warmup: int = 500,
    n_chains: int = 4,
    target_accept: float = 0.8,
    max_treedepth: int = 10,
    mass_matrix: str = "fisher_diag",
    hdi_prob: float = 0.94,
    seed: int = 42,
    max_rank: int | None = None,
) -> dict[str, Any]: ...
def bayesian_logistic_regression(
    x: Any,
    y: Any,
    fit_intercept: bool = True,
    beta_prior_sd: float = 2.5,
    intercept_prior_sd: float = 5.0,
    n_draws: int = 500,
    n_warmup: int = 500,
    n_chains: int = 4,
    target_accept: float = 0.8,
    max_treedepth: int = 10,
    mass_matrix: str = "fisher_diag",
    hdi_prob: float = 0.94,
    seed: int = 42,
    max_rank: int | None = None,
) -> dict[str, Any]: ...
def fit_hierarchical_normal(
    y: Any,
    sigma: Any,
    centered: bool = False,
    n_draws: int = 1000,
    n_warmup: int = 1000,
    n_chains: int = 4,
    target_accept: float = 0.9,
    seed: int = 42,
    mu_prior_loc: float = 0.0,
    mu_prior_scale: float = 5.0,
    tau_prior_scale: float = 5.0,
    max_treedepth: int = 10,
    mass_matrix: str = "fisher_diag",
    hdi_prob: float = 0.94,
    max_rank: int | None = None,
) -> dict[str, Any]: ...
def hierarchical_normal_model(
    y: Any,
    sigma: Any,
    centered: bool = False,
    mu_prior_sd: float = 5.0,
    tau_prior_scale: float = 5.0,
    mu_prior_loc: float = 0.0,
) -> CompiledModel: ...

# Standalone ArviZ-grade diagnostics & model comparison
def r_hat(chains_2d: Any) -> float: ...
def ess_bulk(chains_2d: Any) -> float: ...
def ess_tail(chains_2d: Any) -> float: ...
def mcse_mean(chains_2d: Any) -> float: ...
def mcse_sd(chains_2d: Any) -> float: ...
def hdi(samples_1d: Any, prob: float = 0.94) -> tuple[float, float]: ...
def eti(samples_1d: Any, prob: float = 0.94) -> tuple[float, float]: ...
def bfmi(energies_2d: Any) -> Any: ...
def psis_loo(log_lik_3d: Any) -> dict[str, Any]: ...
def psis_smooth_log_weights(log_weights: Any, r_eff: float = 1.0) -> dict[str, Any]: ...
def waic(log_lik_3d: Any) -> dict[str, Any]: ...
def compare_models(
    named_log_liks: Any,
    method: str = "stacking",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]: ...
def bayes_factor(log_z_1: float, log_z_0: float) -> dict[str, Any]: ...
def savage_dickey_bf(
    posterior_1d: Any,
    prior_density_at_null: float,
    null_value: float = 0.0,
) -> dict[str, Any]: ...

__all__ = [
    "BayesFormulaModel",
    "CompiledModel",
    "InferenceData",
    "ModelBuilder",
    "Var",
    "bayes_factor",
    "bayesian_linear_regression",
    "bayesian_logistic_regression",
    "bfmi",
    "compare_models",
    "ess_adjusted_bh_test",
    "ess_bulk",
    "ess_tail",
    "eti",
    "eval_marginal_laplace",
    "fit_bayes_formula",
    "fit_hierarchical_normal",
    "fit_marginal_laplace",
    "hdi",
    "hierarchical_normal_model",
    "loo_pit",
    "loo_pit_continuous",
    "loo_pit_discrete",
    "loo_pit_discrete_cdf",
    "mcse_mean",
    "mcse_sd",
    "psis_loo",
    "psis_smooth_log_weights",
    "r_hat",
    "sample_mclmc",
    "sample_walnuts",
    "savage_dickey_bf",
    "sbc_from_draws",
    "sbc_from_ranks",
    "waic",
]
