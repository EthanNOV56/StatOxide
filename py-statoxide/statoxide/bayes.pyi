"""Type stubs for `statoxide.bayes` (backed by native Rust `so-bayes`)."""

from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt

from statoxide import SummaryTable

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
    def add_hsgp(
        self,
        name: str,
        x: Any,
        kernel: str = "matern52",
        n_basis: int | list[int] | None = None,
        boundary_factors: float | list[float] | None = None,
        variance: Var | float | None = None,
        length_scales: Var | float | list[Var | float] | None = None,
        alpha: Var | float | None = None,
    ) -> HsgpHandle: ...
    def observe_hsgp_normal(
        self,
        name: str,
        hsgp: HsgpHandle,
        sigma: Var | float,
        y: Any,
        intercept: Var | float | None = None,
    ) -> None: ...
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

class HsgpHandle:
    """Handle returned by `ModelBuilder.add_hsgp(...)` exposing non-centered HSGP graph nodes."""

    @property
    def z(self) -> list[Var]: ...
    @property
    def beta(self) -> list[Var]: ...
    @property
    def f(self) -> list[Var]: ...
    @property
    def input_dim(self) -> int: ...
    @property
    def n_basis_total(self) -> int: ...
    @property
    def n_basis_per_dim(self) -> list[int]: ...
    @property
    def centers(self) -> npt.NDArray[np.float64]: ...
    @property
    def boundaries(self) -> npt.NDArray[np.float64]: ...
    def phi(self) -> npt.NDArray[np.float64]: ...
    def design_matrix(self, x_star: Any) -> npt.NDArray[np.float64]: ...

class GpKernel:
    """Composable positive-definite Gaussian Process covariance kernel algebra (13 variants)."""

    @staticmethod
    def rbf(length_scale: float = 1.0) -> GpKernel: ...
    @staticmethod
    def matern12(length_scale: float = 1.0) -> GpKernel: ...
    @staticmethod
    def matern32(length_scale: float = 1.0) -> GpKernel: ...
    @staticmethod
    def matern52(length_scale: float = 1.0) -> GpKernel: ...
    @staticmethod
    def rational_quadratic(length_scale: float = 1.0, alpha: float = 1.0) -> GpKernel: ...
    @staticmethod
    def periodic(length_scale: float = 1.0, period: float = 1.0) -> GpKernel: ...
    @staticmethod
    def linear(sigma_0: float = 1.0) -> GpKernel: ...
    @staticmethod
    def white_noise(variance: float = 1.0) -> GpKernel: ...
    @staticmethod
    def constant(c: float = 1.0) -> GpKernel: ...
    @staticmethod
    def ard(base: str, length_scales: Any, alpha: float = 1.0) -> GpKernel: ...
    def scale(self, variance: float) -> GpKernel: ...
    def add(self, rhs: GpKernel) -> GpKernel: ...
    def mul(self, rhs: GpKernel) -> GpKernel: ...
    def __add__(self, other: GpKernel) -> GpKernel: ...
    def __mul__(self, other: GpKernel) -> GpKernel: ...
    @property
    def n_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    def pack_log_params(self) -> npt.NDArray[np.float64]: ...
    def with_log_params(self, log_params: Any) -> GpKernel: ...
    def eval(self, x1: Any, x2: Any) -> float: ...
    def eval_with_grads(self, x1: Any, x2: Any) -> tuple[float, npt.NDArray[np.float64]]: ...
    def eval_diag_with_grads(self, x: Any) -> tuple[float, npt.NDArray[np.float64]]: ...
    def eval_spatial_grad(self, x1: Any, x2: Any) -> tuple[float, npt.NDArray[np.float64]]: ...
    def gram(self, x: Any) -> npt.NDArray[np.float64]: ...
    def cross_gram(self, x1: Any, x2: Any) -> npt.NDArray[np.float64]: ...
    def diag(self, x: Any) -> npt.NDArray[np.float64]: ...

class ExactGpResult:
    """Frozen fitted Exact O(N^3) Gaussian Process handle."""

    def predict(self, x_star: Any) -> dict[str, npt.NDArray[np.float64]]: ...
    def predict_cov(
        self, x_star: Any
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def summary(self) -> SummaryTable: ...
    @property
    def kernel(self) -> GpKernel: ...
    @property
    def noise_variance(self) -> float: ...
    @property
    def jitter(self) -> float: ...
    @property
    def mean_y(self) -> float: ...
    @property
    def log_marginal_likelihood(self) -> float: ...
    @property
    def n_train(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def n_iter(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def params(self) -> dict[str, float]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class HsgpResult:
    """Frozen fitted standalone O(M^3) Hilbert-Space Gaussian Process handle."""

    def predict(self, x_star: Any) -> dict[str, npt.NDArray[np.float64]]: ...
    def predict_cov(
        self, x_star: Any
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def summary(self) -> SummaryTable: ...
    @property
    def kernel(self) -> str: ...
    @property
    def variance(self) -> float: ...
    @property
    def length_scales(self) -> npt.NDArray[np.float64]: ...
    @property
    def alpha(self) -> float | None: ...
    @property
    def noise_variance(self) -> float: ...
    @property
    def mean_y(self) -> float: ...
    @property
    def log_marginal_likelihood(self) -> float: ...
    @property
    def n_train(self) -> int: ...
    @property
    def n_iter(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def input_dim(self) -> int: ...
    @property
    def n_basis_per_dim(self) -> list[int]: ...
    @property
    def n_basis_total(self) -> int: ...
    @property
    def boundary_factors(self) -> npt.NDArray[np.float64]: ...
    @property
    def centers(self) -> npt.NDArray[np.float64]: ...
    @property
    def boundaries(self) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class MarkovKernel1d:
    """Exact 1D Markovian SDE kernel (`Matern12`, `Matern32`, `Matern52`, and sums)."""

    @staticmethod
    def matern12(variance: float = 1.0, length_scale: float = 1.0) -> MarkovKernel1d: ...
    @staticmethod
    def matern32(variance: float = 1.0, length_scale: float = 1.0) -> MarkovKernel1d: ...
    @staticmethod
    def matern52(variance: float = 1.0, length_scale: float = 1.0) -> MarkovKernel1d: ...
    @staticmethod
    def from_gp_kernel(kernel: GpKernel) -> MarkovKernel1d: ...
    def to_gp_kernel(self) -> GpKernel: ...
    def add(self, rhs: MarkovKernel1d) -> MarkovKernel1d: ...
    def __add__(self, other: MarkovKernel1d) -> MarkovKernel1d: ...
    @property
    def state_dim(self) -> int: ...
    @property
    def n_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    def pack_log_params(self) -> npt.NDArray[np.float64]: ...

class QuasiseparableGp1dResult:
    """Frozen fitted exact O(N) 1D Markov SDE Gaussian Process handle."""

    def predict(self, t_star: Any) -> dict[str, npt.NDArray[np.float64]]: ...
    def summary(self) -> SummaryTable: ...
    @property
    def kernel(self) -> MarkovKernel1d: ...
    @property
    def noise_variance(self) -> float: ...
    @property
    def mean_y(self) -> float: ...
    @property
    def log_marginal_likelihood(self) -> float: ...
    @property
    def n_train(self) -> int: ...
    @property
    def state_dim(self) -> int: ...
    @property
    def n_iter(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def params(self) -> dict[str, float]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class SparseGpResult:
    """Frozen fitted inducing-point O(N M^2) Sparse Gaussian Process handle."""

    def predict(self, x_star: Any) -> dict[str, npt.NDArray[np.float64]]: ...
    def predict_cov(
        self, x_star: Any
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
    def summary(self) -> SummaryTable: ...
    @property
    def method(self) -> str: ...
    @property
    def kernel(self) -> GpKernel: ...
    @property
    def noise_variance(self) -> float: ...
    @property
    def jitter(self) -> float: ...
    @property
    def mean_y(self) -> float: ...
    @property
    def objective(self) -> float: ...
    @property
    def n_train(self) -> int: ...
    @property
    def n_inducing(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def n_iter(self) -> int: ...
    @property
    def converged(self) -> bool: ...
    @property
    def inducing_points(self) -> npt.NDArray[np.float64]: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def params(self) -> dict[str, float]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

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

# Wave C2 Composable Gaussian Process entrypoints
def fit_exact_gp(
    x: Any,
    y: Any,
    kernel: GpKernel | None = None,
    noise_variance: float = 1e-2,
    optimize_hyperparams: bool = True,
    optimize_noise: bool = True,
    fit_mean: bool = False,
    jitter: float = 1e-8,
    log_param_bounds: Any | None = None,
    max_iter: int = 200,
    grad_tol: float = 1e-6,
) -> ExactGpResult: ...
def exact_gp_lml_and_grad(
    x: Any,
    y: Any,
    kernel: GpKernel,
    noise_variance: float = 1e-2,
    jitter: float = 1e-8,
) -> dict[str, Any]: ...
def fit_hsgp(
    x: Any,
    y: Any,
    kernel: str = "matern52",
    n_basis: int | list[int] | None = None,
    boundary_factors: float | list[float] | None = None,
    variance: float = 1.0,
    length_scales: float | list[float] | None = None,
    isotropic: bool = True,
    alpha: float = 1.0,
    noise_variance: float = 1e-2,
    optimize_hyperparams: bool = True,
    optimize_noise: bool = True,
    fit_mean: bool = False,
    log_param_bounds: Any | None = None,
    max_iter: int = 200,
    grad_tol: float = 1e-6,
) -> HsgpResult: ...
def hsgp_spectral_density(
    kernel: str,
    omega: Any,
    variance: float,
    length_scales: Any,
    alpha: float | None = None,
) -> float: ...
def hsgp_rq_spectral_density_quad(
    omega: Any,
    variance: float,
    length_scales: Any,
    alpha: float,
) -> float: ...
def fit_quasiseparable_gp1d(
    t: Any,
    y: Any,
    kernel: MarkovKernel1d | GpKernel | None = None,
    noise_variance: float = 1e-2,
    optimize_hyperparams: bool = True,
    optimize_noise: bool = True,
    fit_mean: bool = False,
    log_param_bounds: Any | None = None,
    max_iter: int = 200,
    grad_tol: float = 1e-6,
) -> QuasiseparableGp1dResult: ...
def quasiseparable_gp1d_lml_and_grad(
    t: Any,
    y: Any,
    kernel: MarkovKernel1d | GpKernel,
    noise_variance: float = 1e-2,
) -> dict[str, Any]: ...
def fit_sparse_gp(
    x: Any,
    y: Any,
    kernel: GpKernel | None = None,
    method: str = "vfe",
    n_inducing: int = 64,
    inducing_points: Any | None = None,
    noise_variance: float = 1e-2,
    optimize_hyperparams: bool = True,
    optimize_noise: bool = True,
    optimize_inducing: bool = False,
    fit_mean: bool = False,
    jitter: float = 1e-6,
    log_param_bounds: Any | None = None,
    max_iter: int = 200,
    grad_tol: float = 1e-6,
    seed: int = 42,
) -> SparseGpResult: ...
def sparse_gp_objective_and_grad(
    x: Any,
    z: Any,
    y: Any,
    kernel: GpKernel,
    noise_variance: float = 1e-2,
    method: str = "vfe",
    jitter: float = 1e-6,
) -> dict[str, Any]: ...

# Wave C3/D1 SMC-ABC, Discrete Gibbs, Compound NUTS+Gibbs, Quad GK15 & ODE RK45
class SmcAbcResult:
    """Frozen adaptive SMC-ABC result handle."""

    @property
    def idata(self) -> InferenceData: ...
    @property
    def epsilon_schedule(self) -> list[list[float]]: ...
    @property
    def ess_history(self) -> list[list[float]]: ...
    @property
    def accept_rate_history(self) -> list[list[float]]: ...
    @property
    def final_distances(self) -> npt.NDArray[np.float64]: ...
    @property
    def final_weights(self) -> npt.NDArray[np.float64]: ...
    @property
    def stop_reason(self) -> list[str]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class DiscreteGibbsResult:
    """Frozen standalone discrete Gibbs / Metropolized Gibbs result handle."""

    @property
    def param_names(self) -> list[str]: ...
    @property
    def domains(self) -> list[dict[str, Any]]: ...
    @property
    def n_chains(self) -> int: ...
    @property
    def n_draws(self) -> int: ...
    @property
    def n_warmup(self) -> int: ...
    @property
    def draws(self) -> npt.NDArray[np.int64]: ...
    @property
    def diagnostics(self) -> list[dict[str, Any]]: ...
    @property
    def switch_counts(self) -> npt.NDArray[np.int64]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class CompoundInferenceData:
    """Frozen unified hybrid continuous-NUTS + discrete-Gibbs posterior handle."""

    @property
    def continuous(self) -> InferenceData: ...
    @property
    def discrete_param_names(self) -> list[str]: ...
    @property
    def discrete_domains(self) -> list[dict[str, Any]]: ...
    @property
    def discrete_draws(self) -> npt.NDArray[np.int64]: ...
    @property
    def discrete_diagnostics(self) -> list[dict[str, Any]]: ...
    def discrete_param_chains(self, name: str) -> npt.NDArray[np.int64]: ...
    def discrete_indicator_estimate(
        self, name: str, val: int
    ) -> PosteriorEstimate: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class QuadResult:
    """Frozen 15-point Gauss-Kronrod quadrature result handle."""

    @property
    def value(self) -> float: ...
    @property
    def error_estimate(self) -> float: ...
    @property
    def raw_error(self) -> float: ...
    @property
    def max_component_error(self) -> float: ...
    @property
    def n_evals(self) -> int: ...
    @property
    def n_subdivisions(self) -> int: ...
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

class OdeSolution:
    """Frozen Dormand-Prince RK45 primal ODE solution handle."""

    @property
    def t_obs(self) -> npt.NDArray[np.float64]: ...
    @property
    def y_obs(self) -> npt.NDArray[np.float64]: ...
    @property
    def t_knots(self) -> npt.NDArray[np.float64]: ...
    @property
    def y_end(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_steps(self) -> int: ...
    @property
    def n_rejected(self) -> int: ...
    @property
    def n_rhs_evals(self) -> int: ...
    def eval(self, t: float) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class OdeForwardSensResult:
    """Frozen Dormand-Prince RK45 forward sensitivity ODE result handle."""

    @property
    def t_obs(self) -> npt.NDArray[np.float64]: ...
    @property
    def y_obs(self) -> npt.NDArray[np.float64]: ...
    @property
    def dy_dy0(self) -> npt.NDArray[np.float64]: ...
    @property
    def dy_dtheta(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_steps(self) -> int: ...
    @property
    def n_rejected(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

class OdeAdjointResult:
    """Frozen checkpointed reverse continuous adjoint ODE gradient result handle."""

    @property
    def y_obs(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_y0(self) -> npt.NDArray[np.float64]: ...
    @property
    def grad_theta(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_forward_steps(self) -> int: ...
    @property
    def n_backward_steps(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

def sample_smc_abc(
    dim: int,
    observed_summary: Any,
    sample_prior: Any,
    log_prior: Any,
    simulate: Any,
    *,
    param_names: list[str] | None = None,
    n_chains: int = 2,
    n_particles: int = 500,
    n_replicates: int = 1,
    ess_reduction_factor: float = 0.5,
    resample_threshold: float = 0.5,
    eps_target: float = 1e-2,
    n_rejuvenation_steps: int = 5,
    min_accept_rate: float = 0.01,
    max_stages: int = 100,
    distance: str = "euclidean",
    distance_scales: Any | None = None,
    use_mad: bool = True,
    distance_cov: Any | None = None,
    kernel: str = "uniform_indicator",
    seed: int = 42,
) -> SmcAbcResult: ...
def sample_discrete_gibbs(
    domains: Any,
    logp_conditional: Any,
    *,
    param_names: list[str] | None = None,
    n_chains: int = 4,
    n_warmup: int = 200,
    n_draws: int = 500,
    n_sweeps_per_draw: int = 1,
    kernel: str = "metropolized_gibbs",
    scan_order: str = "systematic",
    init: Any | None = None,
    seed: int = 42,
) -> DiscreteGibbsResult: ...
def sample_compound_nuts_gibbs(
    continuous_dim: int,
    discrete_domains: Any,
    logp_and_grad_continuous: Any,
    logp_discrete_conditional: Any,
    *,
    continuous_param_names: list[str] | None = None,
    discrete_param_names: list[str] | None = None,
    n_chains: int = 4,
    n_warmup: int = 500,
    n_draws: int = 500,
    target_accept: float = 0.8,
    max_treedepth: int = 10,
    max_delta_h: float = 1000.0,
    mass_matrix: str = "diagonal",
    max_rank: int | None = None,
    init_step_size: float | None = None,
    init_continuous: Any | None = None,
    init_discrete: Any | None = None,
    init_radius: float = 1.0,
    discrete_kernel: str = "metropolized_gibbs",
    discrete_scan_order: str = "systematic",
    n_discrete_sweeps: int = 1,
    compute_log_lik: bool = True,
    seed: int = 42,
) -> CompoundInferenceData: ...
def quad_gk15(func: Any, a: float, b: float) -> QuadResult: ...
def quad_gk15_adaptive(
    func: Any,
    a: float | None = None,
    b: float | None = None,
    *,
    abs_tol: float = 1e-10,
    rel_tol: float = 1e-10,
    max_subdivisions: int = 256,
) -> QuadResult: ...
def ode_rk45(
    rhs: Any,
    t0: float,
    y0: Any,
    theta: Any,
    t_obs: Any,
    *,
    abs_tol: float = 1e-8,
    rel_tol: float = 1e-8,
    max_steps: int = 100_000,
    init_step: float | None = None,
    min_step: float = 1e-15,
    max_step: float | None = None,
    safety: float = 0.9,
    fac_min: float = 0.2,
    fac_max: float = 10.0,
) -> OdeSolution: ...
def ode_rk45_forward_sens(
    rhs: Any,
    t0: float,
    y0: Any,
    theta: Any,
    t_obs: Any,
    *,
    jac_y: Any | None = None,
    jac_theta: Any | None = None,
    fd_eps: float = 1e-7,
    abs_tol: float = 1e-8,
    rel_tol: float = 1e-8,
    max_steps: int = 100_000,
    init_step: float | None = None,
    min_step: float = 1e-15,
    max_step: float | None = None,
    safety: float = 0.9,
    fac_min: float = 0.2,
    fac_max: float = 10.0,
    sens_in_error_control: bool = True,
) -> OdeForwardSensResult: ...
def ode_rk45_adjoint(
    rhs: Any,
    t0: float,
    y0: Any,
    theta: Any,
    t_obs: Any,
    adj_y_obs: Any,
    *,
    jac_y: Any | None = None,
    jac_theta: Any | None = None,
    fd_eps: float = 1e-7,
    abs_tol: float = 1e-8,
    rel_tol: float = 1e-8,
    max_steps: int = 100_000,
    init_step: float | None = None,
    min_step: float = 1e-15,
    max_step: float | None = None,
    safety: float = 0.9,
    fac_min: float = 0.2,
    fac_max: float = 10.0,
) -> OdeAdjointResult: ...

class BartResult:
    """Frozen Chipman-George-McCulloch BART posterior ensemble handle returned by `fit_bart`."""

    @property
    def kind(self) -> str: ...
    @property
    def n_obs(self) -> int: ...
    @property
    def n_features(self) -> int: ...
    @property
    def n_trees(self) -> int: ...
    @property
    def n_chains(self) -> int: ...
    @property
    def n_warmup(self) -> int: ...
    @property
    def n_draws(self) -> int: ...
    @property
    def thin(self) -> int: ...
    @property
    def y_shift(self) -> float: ...
    @property
    def y_scale(self) -> float: ...
    @property
    def sigma_mu(self) -> float: ...
    @property
    def sigma_hat_rough(self) -> float: ...
    @property
    def prior_lambda(self) -> float: ...
    @property
    def constant_y(self) -> bool: ...
    @property
    def vip(self) -> npt.NDArray[np.float64]: ...
    @property
    def accept_rate(self) -> npt.NDArray[np.float64]: ...
    @property
    def f_hat_train(self) -> npt.NDArray[np.float64]: ...
    @property
    def sigma_draws(self) -> npt.NDArray[np.float64]: ...
    @property
    def sigma_mean(self) -> float: ...
    @property
    def idata(self) -> InferenceData: ...
    def predict(
        self,
        x_new: Any,
        alpha: float = 0.05,
        seed: int | None = None,
    ) -> dict[str, Any]: ...
    def predict_mean(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def predict_draws(self, x_new: Any) -> npt.NDArray[np.float64]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __getitem__(self, key: str) -> Any: ...
    def __contains__(self, key: object) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[Any]: ...
    def items(self) -> list[tuple[str, Any]]: ...
    def get(self, key: str, default: Any = None) -> Any: ...

def fit_bart(
    x: Any,
    y: Any,
    kind: str = "regression",
    n_trees: int = 200,
    n_chains: int = 4,
    n_warmup: int = 500,
    n_draws: int = 500,
    thin: int = 1,
    alpha: float = 0.95,
    beta: float = 2.0,
    k: float = 2.0,
    nu: float = 3.0,
    q: float = 0.90,
    numcut: int = 100,
    min_leaf_obs: int = 5,
    compute_log_lik: bool = True,
    seed: int = 42,
) -> BartResult: ...

__all__ = [
    "BartResult",
    "BayesFormulaModel",
    "CompiledModel",
    "CompoundInferenceData",
    "DiscreteGibbsResult",
    "ExactGpResult",
    "GpKernel",
    "HsgpHandle",
    "HsgpResult",
    "InferenceData",
    "MarkovKernel1d",
    "ModelBuilder",
    "OdeAdjointResult",
    "OdeForwardSensResult",
    "OdeSolution",
    "QuadResult",
    "QuasiseparableGp1dResult",
    "SmcAbcResult",
    "SparseGpResult",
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
    "exact_gp_lml_and_grad",
    "fit_bart",
    "fit_bayes_formula",
    "fit_exact_gp",
    "fit_hierarchical_normal",
    "fit_hsgp",
    "fit_marginal_laplace",
    "fit_quasiseparable_gp1d",
    "fit_sparse_gp",
    "hdi",
    "hierarchical_normal_model",
    "hsgp_rq_spectral_density_quad",
    "hsgp_spectral_density",
    "loo_pit",
    "loo_pit_continuous",
    "loo_pit_discrete",
    "loo_pit_discrete_cdf",
    "mcse_mean",
    "mcse_sd",
    "ode_rk45",
    "ode_rk45_adjoint",
    "ode_rk45_forward_sens",
    "psis_loo",
    "psis_smooth_log_weights",
    "quad_gk15",
    "quad_gk15_adaptive",
    "quasiseparable_gp1d_lml_and_grad",
    "r_hat",
    "sample_compound_nuts_gibbs",
    "sample_discrete_gibbs",
    "sample_mclmc",
    "sample_smc_abc",
    "sample_walnuts",
    "savage_dickey_bf",
    "sbc_from_draws",
    "sbc_from_ranks",
    "sparse_gp_objective_and_grad",
    "waic",
]
