//! Pure-Rust continuous, discrete, and multivariate probability distributions,
//! unconstrained parameter bijectors with exact log-determinant Jacobians, and
//! differentiable `so-autodiff` log-density primitives for StatOxide.
//!
//! `so-dist` sits in the `kernel` tier and builds strictly on `so-core`, `so-special`,
//! `so-linalg`, and `so-autodiff` with zero direct `libm` or `statrs`
//! dependencies and `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::unwrap_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod ad_logprob;
pub mod bijector;
pub mod combinators;
pub mod continuous;
pub mod discrete;
pub mod multivariate;
pub mod traits;

pub use ad_logprob::{
    bernoulli_logit_logpmf_var, beta_logpdf_var, cauchy_logpdf_var, dirichlet_logpdf_var,
    exponential_logpdf_var, gamma_logpdf_var, half_normal_logpdf_var, inverse_gamma_logpdf_var,
    laplace_logpdf_var, lkj_cholesky_logpdf_var, lognormal_logpdf_var, normal_logpdf_var,
    poisson_log_logpmf_var, student_t_logpdf_var,
};
pub use bijector::Bijector;
pub use combinators::{Censored, Mixture, Truncated};
pub use continuous::{
    Beta, BetaPrime, Cauchy, ChiSquared, Exponential, FisherF, Gamma, GeneralizedError,
    GeneralizedExtremeValue, GeneralizedGamma, GeneralizedPareto, Gompertz, Gumbel, HalfNormal,
    HansenSkewT, InverseGamma, InverseGaussian, Laplace, LogLogistic, LogNormal, Logistic,
    NoncentralChiSquared, NoncentralF, NoncentralT, Normal, Pareto, Rayleigh, SkewNormal, StudentT,
    TruncatedNormal, Uniform, VonMises, Weibull,
};
pub use discrete::{
    Bernoulli, BetaBinomial, Binomial, Categorical, ConwayMaxwellPoisson, DiscreteUniform,
    Geometric, Hypergeometric, NegativeBinomial, Poisson, Skellam, ZeroInflatedNegBin,
    ZeroInflatedPoisson, Zipf,
};
pub use multivariate::{
    Dirichlet, InverseWishart, LkjCorr, MatrixNormal, Multinomial, MultivariateNormal,
    MultivariateStudentT, Wishart,
};
pub use traits::{ContinuousDist, DiscreteDist, MultivariateDist};

#[cfg(test)]
mod tests;
