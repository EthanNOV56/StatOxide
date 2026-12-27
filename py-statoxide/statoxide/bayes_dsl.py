"""Ultra-thin, zero-math Pythonic context manager over `statoxide._core.bayes.ModelBuilder`.

All graph construction, bijector transforms, reverse-mode autodiff, MCMC/VI/SMC
inference, and diagnostics execute exclusively inside the native Rust `so-bayes`
engine. This module provides only ergonomic Python syntax (`with Model() as m:`)
and direct method forwarding.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from ._core import bayes as _bayes

if TYPE_CHECKING:
    from . import bayes

_ACTIVE_MODEL: ContextVar[Model | None] = ContextVar("_statoxide_active_bayes_model", default=None)


class Model:
    """Ergonomic context-manager facade over native Rust `statoxide.bayes.ModelBuilder`.

    Example
    -------
    >>> with Model() as m:
    ...     mu = m.normal("mu", 0.0, 5.0)
    ...     sigma = m.half_normal("sigma", 2.0)
    ...     m.observe_normal("y", mu, sigma, [1.2, 0.8, 1.5])
    ...     idata = m.sample_nuts(n_draws=500, n_warmup=500, n_chains=2, seed=42)
    """

    __slots__ = ("_builder", "_compiled", "_tokens")

    def __init__(self) -> None:
        self._builder: bayes.ModelBuilder = _bayes.ModelBuilder()
        self._compiled: bayes.CompiledModel | None = None
        self._tokens: list[Token[Model | None]] = []

    def __enter__(self) -> Self:
        self._tokens.append(_ACTIVE_MODEL.set(self))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._tokens:
            _ACTIVE_MODEL.reset(self._tokens.pop())

    @classmethod
    def current(cls) -> Model:
        """Return the innermost active `Model` inside a `with Model() as m:` block."""
        active = _ACTIVE_MODEL.get()
        if active is None:
            raise RuntimeError("No active statoxide.bayes_dsl.Model context")
        return active

    @property
    def builder(self) -> bayes.ModelBuilder:
        """Return the underlying native Rust `ModelBuilder`."""
        return self._builder

    def _invalidate(self) -> None:
        self._compiled = None

    # ------------------------------------------------------------------
    # Scalar priors
    # ------------------------------------------------------------------

    def normal(
        self,
        name: str,
        mu: Any | None = None,
        sigma: Any | None = None,
    ) -> bayes.Var:
        """Add an unconstrained Normal(`mu`, `sigma`) scalar prior variable."""
        self._invalidate()
        return self._builder.normal(name, mu=mu, sigma=sigma)

    def half_normal(self, name: str, sigma: Any | None = None) -> bayes.Var:
        """Add a positive HalfNormal(`sigma`) scalar prior variable."""
        self._invalidate()
        return self._builder.half_normal(name, sigma=sigma)

    def student_t(
        self,
        name: str,
        df: Any,
        loc: Any | None = None,
        scale: Any | None = None,
    ) -> bayes.Var:
        """Add an unconstrained Student-t(`df`, `loc`, `scale`) scalar prior variable."""
        self._invalidate()
        return self._builder.student_t(name, df, loc=loc, scale=scale)

    def cauchy(
        self,
        name: str,
        loc: Any | None = None,
        scale: Any | None = None,
    ) -> bayes.Var:
        """Add an unconstrained Cauchy(`loc`, `scale`) scalar prior variable."""
        self._invalidate()
        return self._builder.cauchy(name, loc=loc, scale=scale)

    def half_cauchy(self, name: str, scale: Any | None = None) -> bayes.Var:
        """Add a positive HalfCauchy(`scale`) scalar prior variable."""
        self._invalidate()
        return self._builder.half_cauchy(name, scale=scale)

    def exponential(self, name: str, rate: Any | None = None) -> bayes.Var:
        """Add a positive Exponential(`rate`) scalar prior variable."""
        self._invalidate()
        return self._builder.exponential(name, rate=rate)

    def gamma(self, name: str, shape: Any, rate: Any | None = None) -> bayes.Var:
        """Add a positive Gamma(`shape`, `rate`) scalar prior variable."""
        self._invalidate()
        return self._builder.gamma(name, shape, rate=rate)

    def inverse_gamma(self, name: str, shape: Any, scale: Any | None = None) -> bayes.Var:
        """Add a positive InverseGamma(`shape`, `scale`) scalar prior variable."""
        self._invalidate()
        return self._builder.inverse_gamma(name, shape, scale=scale)

    def beta(
        self,
        name: str,
        alpha: Any | None = None,
        beta: Any | None = None,
    ) -> bayes.Var:
        """Add a unit-interval Beta(`alpha`, `beta`) scalar prior variable."""
        self._invalidate()
        return self._builder.beta(name, alpha=alpha, beta=beta)

    def log_normal(
        self,
        name: str,
        mu: Any | None = None,
        sigma: Any | None = None,
    ) -> bayes.Var:
        """Add a positive LogNormal(`mu`, `sigma`) scalar prior variable."""
        self._invalidate()
        return self._builder.log_normal(name, mu=mu, sigma=sigma)

    def uniform(self, name: str, low: float = 0.0, high: float = 1.0) -> bayes.Var:
        """Add a bounded Uniform(`low`, `high`) scalar prior variable."""
        self._invalidate()
        return self._builder.uniform(name, low=low, high=high)

    def laplace(
        self,
        name: str,
        loc: Any | None = None,
        scale: Any | None = None,
    ) -> bayes.Var:
        """Add an unconstrained Laplace(`loc`, `scale`) scalar prior variable."""
        self._invalidate()
        return self._builder.laplace(name, loc=loc, scale=scale)

    # ------------------------------------------------------------------
    # Vector & structured priors
    # ------------------------------------------------------------------

    def normal_vec(
        self,
        name: str,
        dim: int,
        mu: Any | None = None,
        sigma: Any | None = None,
    ) -> list[bayes.Var]:
        """Add a length-`dim` vector of i.i.d. Normal(`mu`, `sigma`) priors."""
        self._invalidate()
        return self._builder.normal_vec(name, dim, mu=mu, sigma=sigma)

    def ordered_normal(
        self,
        name: str,
        dim: int,
        mu: Any | None = None,
        sigma: Any | None = None,
    ) -> list[bayes.Var]:
        """Add a strictly increasing length-`dim` ordered vector with Normal(`mu`, `sigma`) prior."""
        self._invalidate()
        return self._builder.ordered_normal(name, dim, mu=mu, sigma=sigma)

    def half_normal_vec(
        self,
        name: str,
        dim: int,
        sigma: Any | None = None,
    ) -> list[bayes.Var]:
        """Add a length-`dim` vector of positive HalfNormal(`sigma`) priors."""
        self._invalidate()
        return self._builder.half_normal_vec(name, dim, sigma=sigma)

    def student_t_vec(
        self,
        name: str,
        dim: int,
        df: Any,
        loc: Any | None = None,
        scale: Any | None = None,
    ) -> list[bayes.Var]:
        """Add a length-`dim` vector of i.i.d. Student-t(`df`, `loc`, `scale`) priors."""
        self._invalidate()
        return self._builder.student_t_vec(name, dim, df, loc=loc, scale=scale)

    def exponential_vec(
        self,
        name: str,
        dim: int,
        rate: Any | None = None,
    ) -> list[bayes.Var]:
        """Add a length-`dim` vector of positive Exponential(`rate`) priors."""
        self._invalidate()
        return self._builder.exponential_vec(name, dim, rate=rate)

    def gamma_vec(
        self,
        name: str,
        dim: int,
        shape: Any,
        rate: Any | None = None,
    ) -> list[bayes.Var]:
        """Add a length-`dim` vector of positive Gamma(`shape`, `rate`) priors."""
        self._invalidate()
        return self._builder.gamma_vec(name, dim, shape, rate=rate)

    def beta_vec(
        self,
        name: str,
        dim: int,
        alpha: Any | None = None,
        beta: Any | None = None,
    ) -> list[bayes.Var]:
        """Add a length-`dim` vector of unit-interval Beta(`alpha`, `beta`) priors."""
        self._invalidate()
        return self._builder.beta_vec(name, dim, alpha=alpha, beta=beta)

    def dirichlet(self, name: str, alpha: Any) -> list[bayes.Var]:
        """Add a probability-simplex Dirichlet(`alpha`) prior vector."""
        self._invalidate()
        return self._builder.dirichlet(name, alpha)

    def lkj_cholesky(
        self,
        name: str,
        dim: int,
        eta: Any | None = None,
    ) -> list[bayes.Var]:
        """Add an LKJ(`eta`) prior over a `dim x dim` correlation Cholesky factor."""
        self._invalidate()
        return self._builder.lkj_cholesky(name, dim, eta=eta)

    # ------------------------------------------------------------------
    # Graph algebra & named deterministics
    # ------------------------------------------------------------------

    def constant(self, val: float) -> bayes.Var:
        """Insert a finite constant scalar node into the model graph."""
        self._invalidate()
        return self._builder.constant(val)

    def dot(self, a: Any, b: Any) -> bayes.Var:
        """Compute the differentiable inner product of two equal-length variable sequences."""
        self._invalidate()
        return self._builder.dot(a, b)

    def linear_combination(self, weights: Any, vars: Any) -> bayes.Var:
        """Compute the weighted linear combination `sum_i weights[i] * vars[i]`."""
        self._invalidate()
        return self._builder.linear_combination(weights, vars)

    def sum(self, vars: Any) -> bayes.Var:
        """Sum a sequence of graph variables or constants."""
        self._invalidate()
        return self._builder.sum(vars)

    def logsumexp(self, vars: Any) -> bayes.Var:
        """Compute the numerically stable differentiable `log(sum(exp(vars)))`."""
        self._invalidate()
        return self._builder.logsumexp(vars)

    def deterministic(self, name: str, var: Any) -> bayes.Var:
        """Record a named deterministic transformation tracked in posterior draws."""
        self._invalidate()
        return self._builder.deterministic(name, var)

    # ------------------------------------------------------------------
    # Observed likelihoods & potentials
    # ------------------------------------------------------------------

    def observe_normal(self, name: str, mu: Any, sigma: Any, y: Any) -> None:
        """Attach a Normal(`mu`, `sigma`) observation likelihood for data `y`."""
        self._invalidate()
        self._builder.observe_normal(name, mu, sigma, y)

    def observe_normal_known_sd(self, name: str, mu: Any, sigma: Any, y: Any) -> None:
        """Attach a Normal(`mu`, `sigma`) observation likelihood with fixed known SDs `sigma`."""
        self._invalidate()
        self._builder.observe_normal_known_sd(name, mu, sigma, y)

    def observe_linear_normal(
        self,
        name: str,
        x: Any,
        beta: Any,
        sigma: Any,
        y: Any,
        intercept: Any | None = None,
    ) -> None:
        """Attach a fused linear-Gaussian regression likelihood `y ~ Normal(X @ beta + intercept, sigma)`."""
        self._invalidate()
        self._builder.observe_linear_normal(name, x, beta, sigma, y, intercept=intercept)

    def observe_bernoulli(self, name: str, p: Any, y: Any) -> None:
        """Attach a Bernoulli(`p`) observation likelihood for binary outcomes `y`."""
        self._invalidate()
        self._builder.observe_bernoulli(name, p, y)

    def observe_binomial(self, name: str, n_trials: int, p: Any, k: int) -> None:
        """Attach a Binomial(`n_trials`, `p`) observation likelihood for `k` successes."""
        self._invalidate()
        self._builder.observe_binomial(name, n_trials, p, k)

    def observe_bernoulli_logit(self, name: str, logit_p: Any, y: Any) -> None:
        """Attach a Bernoulli-logit(`logit_p`) observation likelihood for binary outcomes `y`."""
        self._invalidate()
        self._builder.observe_bernoulli_logit(name, logit_p, y)

    def observe_linear_bernoulli_logit(
        self,
        name: str,
        x: Any,
        beta: Any,
        y: Any,
        intercept: Any | None = None,
    ) -> None:
        """Attach a fused logistic regression likelihood `y ~ Bernoulli(expit(X @ beta + intercept))`."""
        self._invalidate()
        self._builder.observe_linear_bernoulli_logit(name, x, beta, y, intercept=intercept)

    def observe_poisson_log(self, name: str, log_rate: Any, y: Any) -> None:
        """Attach a Poisson(`exp(log_rate)`) observation likelihood for counts `y`."""
        self._invalidate()
        self._builder.observe_poisson_log(name, log_rate, y)

    def observe_linear_poisson_log(
        self,
        name: str,
        x: Any,
        beta: Any,
        y: Any,
        intercept: Any | None = None,
    ) -> None:
        """Attach a fused log-linear Poisson likelihood `y ~ Poisson(exp(X @ beta + intercept))`."""
        self._invalidate()
        self._builder.observe_linear_poisson_log(name, x, beta, y, intercept=intercept)

    def observe_student_t(
        self,
        name: str,
        df: Any,
        loc: Any,
        scale: Any,
        y: Any,
    ) -> None:
        """Attach a Student-t(`df`, `loc`, `scale`) observation likelihood for data `y`."""
        self._invalidate()
        self._builder.observe_student_t(name, df, loc, scale, y)

    def observe_exponential(self, name: str, rate: Any, y: Any) -> None:
        """Attach an Exponential(`rate`) observation likelihood for positive data `y`."""
        self._invalidate()
        self._builder.observe_exponential(name, rate, y)

    def observe_gamma(self, name: str, shape: Any, rate: Any, y: Any) -> None:
        """Attach a Gamma(`shape`, `rate`) observation likelihood for positive data `y`."""
        self._invalidate()
        self._builder.observe_gamma(name, shape, rate, y)

    def observe_beta(self, name: str, alpha: Any, beta: Any, y: Any) -> None:
        """Attach a Beta(`alpha`, `beta`) observation likelihood for unit-interval data `y`."""
        self._invalidate()
        self._builder.observe_beta(name, alpha, beta, y)

    def observe_multinomial(self, name: str, probs: Any, counts: Any) -> None:
        """Attach a Multinomial(`probs`) observation likelihood for category `counts`."""
        self._invalidate()
        self._builder.observe_multinomial(name, probs, counts)

    def add_potential(self, name: str, var: Any) -> None:
        """Add an arbitrary differentiable log-density potential term `var` to the joint logp."""
        self._invalidate()
        self._builder.add_potential(name, var)

    # ------------------------------------------------------------------
    # Compilation, introspection & native Rust inference
    # ------------------------------------------------------------------

    def compile(self) -> bayes.CompiledModel:
        """Compile the current graph into a native `CompiledModel` (cached until mutated)."""
        if self._compiled is None:
            self._compiled = self._builder.compile()
        return self._compiled

    @property
    def param_names(self) -> list[str]:
        """Constrained parameter and deterministic variable names of the compiled model."""
        return self.compile().param_names

    @property
    def unconstrained_names(self) -> list[str]:
        """Unconstrained coordinate names of the compiled model."""
        return self.compile().unconstrained_names

    @property
    def obs_names(self) -> list[str]:
        """Names of observed likelihood groups registered in the compiled model."""
        return self.compile().obs_names

    @property
    def unconstrained_dim(self) -> int:
        """Dimension of the unconstrained sampling space."""
        return self.compile().unconstrained_dim

    @property
    def n_obs(self) -> int:
        """Total number of scalar observations attached to the compiled model."""
        return self.compile().n_obs

    def eval_logp_and_grad(self, z: Any) -> tuple[float, Any]:
        """Evaluate unconstrained joint log-posterior and its reverse-mode gradient at `z`."""
        return self.compile().eval_logp_and_grad(z)

    def eval_logp(self, z: Any) -> float:
        """Evaluate unconstrained joint log-posterior at `z`."""
        return self.compile().eval_logp(z)

    def constrain_draw(self, z: Any) -> Any:
        """Map an unconstrained point `z` to constrained parameters and deterministics."""
        return self.compile().constrain_draw(z)

    def eval_pointwise_log_lik(self, u: Any) -> Any:
        """Evaluate exact pointwise observation log-likelihoods for unconstrained draws or `InferenceData`."""
        return self.compile().eval_pointwise_log_lik(u)

    def sample_prior_unconstrained(self, n_draws: int = 500, seed: int = 42) -> Any:
        """Draw `n_draws` ancestral prior samples in unconstrained coordinates `(n_draws, D)`."""
        return self.compile().sample_prior_unconstrained(n_draws=n_draws, seed=seed)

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
        **kwargs: Any,
    ) -> bayes.InferenceData:
        """Sample from the posterior using dynamic multinomial NUTS."""
        return self.compile().sample_nuts(
            n_draws=n_draws,
            n_warmup=n_warmup,
            n_chains=n_chains,
            target_accept=target_accept,
            max_treedepth=max_treedepth,
            mass_matrix=mass_matrix,
            compute_log_lik=compute_log_lik,
            seed=seed,
            **kwargs,
        )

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
        **kwargs: Any,
    ) -> bayes.InferenceData:
        """Sample from the posterior using static Euclidean HMC."""
        return self.compile().sample_hmc(
            n_draws=n_draws,
            n_warmup=n_warmup,
            n_chains=n_chains,
            n_leapfrog=n_leapfrog,
            target_accept=target_accept,
            mass_matrix=mass_matrix,
            compute_log_lik=compute_log_lik,
            seed=seed,
            **kwargs,
        )

    def sample_slice(
        self,
        n_draws: int = 500,
        n_warmup: int = 250,
        n_chains: int = 4,
        initial_width: float = 1.0,
        max_stepping_out: int = 25,
        compute_log_lik: bool = True,
        seed: int = 42,
        **kwargs: Any,
    ) -> bayes.InferenceData:
        """Sample from the posterior using coordinate-wise Slice Sampling."""
        return self.compile().sample_slice(
            n_draws=n_draws,
            n_warmup=n_warmup,
            n_chains=n_chains,
            initial_width=initial_width,
            max_stepping_out=max_stepping_out,
            compute_log_lik=compute_log_lik,
            seed=seed,
            **kwargs,
        )

    def sample_metropolis(
        self,
        n_draws: int = 1000,
        n_warmup: int = 1000,
        n_chains: int = 4,
        initial_scale: float = 0.5,
        target_accept: float = 0.234,
        compute_log_lik: bool = True,
        seed: int = 42,
        **kwargs: Any,
    ) -> bayes.InferenceData:
        """Sample from the posterior using Adaptive Random-Walk Metropolis-Hastings."""
        return self.compile().sample_metropolis(
            n_draws=n_draws,
            n_warmup=n_warmup,
            n_chains=n_chains,
            initial_scale=initial_scale,
            target_accept=target_accept,
            compute_log_lik=compute_log_lik,
            seed=seed,
            **kwargs,
        )

    def sample_smc(
        self,
        n_particles: int = 1000,
        n_chains: int = 2,
        ess_threshold: float = 0.5,
        kernel: str = "mh",
        n_steps: int = 5,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Sample using adaptive-tempering Sequential Monte Carlo (SMC) with marginal likelihood."""
        return self.compile().sample_smc(
            n_particles=n_particles,
            n_chains=n_chains,
            ess_threshold=ess_threshold,
            kernel=kernel,
            n_steps=n_steps,
            seed=seed,
            **kwargs,
        )

    def fit_advi(
        self,
        mode: str = "mean_field",
        n_iter: int = 2000,
        n_mc_samples: int = 4,
        lr: float = 0.05,
        n_draws: int = 1000,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Fit Mean-Field or Full-Rank Automatic Differentiation Variational Inference (ADVI)."""
        return self.compile().fit_advi(
            mode=mode,
            n_iter=n_iter,
            n_mc_samples=n_mc_samples,
            lr=lr,
            n_draws=n_draws,
            seed=seed,
            **kwargs,
        )

    def fit_pathfinder(
        self,
        n_paths: int = 4,
        n_draws: int = 1000,
        max_iter: int = 200,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Fit single- or multi-path Pathfinder variational approximation with PSIS resampling."""
        return self.compile().fit_pathfinder(
            n_paths=n_paths,
            n_draws=n_draws,
            max_iter=max_iter,
            seed=seed,
            **kwargs,
        )

    def fit_laplace(
        self,
        n_draws: int = 1000,
        max_iter: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Fit a MAP + Laplace Gaussian posterior approximation."""
        return self.compile().fit_laplace(
            n_draws=n_draws,
            max_iter=max_iter,
            seed=seed,
            **kwargs,
        )

    def sample_prior_predictive(self, n_draws: int = 500, seed: int = 42) -> dict[str, Any]:
        """Draw ancestral prior predictive parameter and observation samples."""
        return self.compile().sample_prior_predictive(n_draws=n_draws, seed=seed)

    def sample_posterior_predictive(
        self, idata: bayes.InferenceData, seed: int = 42
    ) -> dict[str, Any]:
        """Draw posterior predictive observations conditioned on an `InferenceData`."""
        return self.compile().sample_posterior_predictive(idata, seed=seed)


__all__ = ["Model"]
