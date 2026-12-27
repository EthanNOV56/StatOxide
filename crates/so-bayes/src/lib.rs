//! Pure-Rust Probabilistic Programming (PPL), Hamiltonian &
//! derivative-free MCMC, Variational / Pathfinder / Laplace inference,
//! adaptive-tempering Sequential Monte Carlo (SMC), and `ArviZ`-grade diagnostics
//! for StatOxide.
//!
//! `so-bayes` sits in the `domain` tier and builds strictly on StatOxide `kernel`
//! crates (`so-core`, `so-special`, `so-linalg`, `so-autodiff`, `so-optim`,
//! `so-dist`, `so-infer`) with `#![forbid(unsafe_code)]`, zero direct `libm`
//! dependencies, zero panics in non-test library code, zero-allocation hot
//! leapfrog loops, and bit-reproducible multi-chain Rayon parallelism:
//!
//! - [`model`]: [`ModelBuilder`] PPL DSL with automatic unconstrained bijectors
//!   and exact log-determinant Jacobians, fused likelihoods, named deterministic
//!   expressions, [`CompiledBayesModel`], [`LogDensity`], exact pointwise
//!   log-likelihoods, and prior/posterior predictive simulation.
//! - [`mcmc`]: Iterative dynamic multinomial NUTS ([`sample_nuts`]) with windowed
//!   Welford and score-informed Fisher-divergence mass-matrix adaptation
//!   (`Unit`/`Diagonal`/`Dense`/`FisherDiag`/`LowRank`), Within-Orbit Adaptive
//!   Leapfrog NUTS ([`sample_walnuts`]), unadjusted Microcanonical Langevin Monte
//!   Carlo ([`sample_mclmc`]), static HMC ([`sample_hmc`]), Neal (2003) Slice
//!   Sampling ([`sample_slice`]), and Haario–Saksman–Tamminen Adaptive Metropolis
//!   ([`sample_metropolis`]).
//! - [`vi`]: Mean-Field & Full-Rank ADVI ([`fit_advi`]), single- and multi-path
//!   Pathfinder with PSIS resampling ([`fit_pathfinder`]), and exact Hessian
//!   Laplace approximation ([`fit_laplace`]).
//! - [`smc`]: Adaptive-tempering SMC ([`sample_smc`]) with exact log marginal
//!   likelihood $\ln \hat{Z}$, systematic resampling, MH/HMC rejuvenation, and
//!   Bayes factors ([`bayes_factor`]).
//! - [`diagnostics`]: Vehtari et al. (2021) Split Rank-Normalized [`r_hat`] and
//!   FFT [`ess_bulk`] / [`ess_tail`], [`mcse_mean`], [`mcse_sd`], [`hdi`], [`eti`],
//!   [`bfmi_per_chain`], [`summarize`], Zhang–Stephens GPD [`psis_loo`], [`waic`],
//!   Bayesian Stacking & Pseudo-BMA+ [`compare_models`], and [`savage_dickey_bf`].
//! - [`presets`]: Ergonomic [`bayesian_linear_regression`],
//!   [`bayesian_logistic_regression`], and [`hierarchical_normal_model`]
//!   (Eight Schools, centered and non-centered).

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

pub mod diagnostics;
pub mod mcmc;
pub mod model;
pub mod presets;
pub mod smc;
pub mod vi;

pub use diagnostics::{
    ModelComparisonResult, ModelComparisonRow, ParamSummary, PosteriorSummary, PsisLooResult,
    SavageDickeyResult, WaicResult, WeightMethod, bfmi_per_chain, bfmi_per_chain_matrix,
    compare_models, ess_bulk, ess_bulk_matrix, ess_tail, ess_tail_matrix, eti, hdi, mcse_mean,
    mcse_mean_matrix, mcse_sd, mcse_sd_matrix, psis_loo, psis_smooth_log_weights, r_hat,
    r_hat_matrix, savage_dickey_bf, summarize, waic,
};
pub use mcmc::{
    HmcConfig, InferenceData, MassMatrixKind, MclmcConfig, MclmcDiagnostics, MetropolisConfig,
    NutsConfig, SampleStats, SliceConfig, WalnutsConfig, sample_hmc, sample_mclmc,
    sample_metropolis, sample_nuts, sample_slice, sample_walnuts,
};
pub use model::{
    ClosureLogDensity, CompiledBayesModel, LogDensity, LogDensityEval, ModelBuilder, Param,
    PredictiveSamples, RvHandle, RvVecHandle,
};
pub use presets::{
    BayesLinearConfig, BayesLogisticConfig, BayesRegressionResult, HierarchicalNormalConfig,
    SigmaPrior, bayesian_linear_regression, bayesian_logistic_regression, fit_hierarchical_normal,
    hierarchical_normal_model, hierarchical_normal_model_configured,
};
pub use smc::{
    BayesFactorResult, SmcConfig, SmcKernel, SmcResult, SmcTarget, bayes_factor, sample_smc,
};
pub use vi::{
    AdviConfig, AdviMode, AdviResult, LaplaceConfig, LaplaceResult, PathfinderConfig,
    PathfinderResult, fit_advi, fit_laplace, fit_pathfinder,
};

#[cfg(test)]
mod tests;
