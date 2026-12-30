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
//! - [`smc_abc`]: Likelihood-free Del Moral–Doucet–Jasra (2012) adaptive SMC-ABC
//!   ([`sample_smc_abc`]) with alive-count weights, log-space Gaussian/Epanechnikov/uniform
//!   kernels, calibrated summary distances, and deterministic Rayon parallelism.
//! - [`compound`]: Standalone discrete Gibbs ([`sample_discrete_gibbs`]) with
//!   cancellation-free Liu (1996) Metropolized Gibbs and hybrid continuous–discrete
//!   compound NUTS + Gibbs sampling ([`sample_compound_nuts_gibbs`]).
//! - [`diagnostics`]: Vehtari et al. (2021) Split Rank-Normalized [`r_hat`] and
//!   FFT [`ess_bulk`] / [`ess_tail`], [`mcse_mean`], [`mcse_sd`], [`hdi`], [`eti`],
//!   [`bfmi_per_chain`], [`summarize`], Zhang–Stephens GPD [`psis_loo`], [`waic`],
//!   Bayesian Stacking & Pseudo-BMA+ [`compare_models`], and [`savage_dickey_bf`].
//! - [`formula_model`]: `brms`/`Bambi`-style [`BayesFormulaModel`] lowering
//!   `so-formula` specifications with internally centered fixed effects, auto-scaled
//!   weakly informative priors, and automatic non-centered `(1 + x | group)` random effects.
//! - [`calibration`]: Formal calibration diagnostics — Simulation-Based Calibration
//!   ([`sbc_check`], [`sbc_from_draws`], [`sbc_from_ranks`]), PSIS-LOO Probability Integral
//!   Transform ([`loo_pit`], [`loo_pit_continuous`], [`loo_pit_discrete`],
//!   [`loo_pit_discrete_cdf`]), and ESS-adjusted Benjamini–Hochberg calibration testing
//!   ([`ess_adjusted_bh_test`], [`ess_adjusted_bh_test_from_draws`]).
//! - [`gp`]: Composable Gaussian Process engine — 13-variant [`GpKernel`] algebra
//!   with exact analytic derivatives, $O(N^3)$ [`ExactGp`], Solin–Särkkä [`HsgpModel`]
//!   and non-centered [`ModelBuilder::add_hsgp`] lowering, exact $O(N)$ 1D Markov SDE
//!   [`QuasiseparableGp1d`], and $O(N M^2)$ inducing-point [`SparseGp`] (`Vfe`/`Dtc`/`Fitc`).
//! - [`bart`]: Chipman–George–McCulloch (2010) Bayesian Additive Regression Trees
//!   ([`BartModel`], [`BartKind::Regression`] and Albert–Chib [`BartKind::Probit`])
//!   with quantized routing, exact MH `GROW`/`PRUNE`/`CHANGE`/`SWAP` moves, multi-chain
//!   Rayon parallelism, `InferenceData` + `psis_loo`/`waic` integration, variable
//!   inclusion proportions, and credible/prediction intervals.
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

pub mod bart;
pub mod calibration;
pub mod compound;
pub mod diagnostics;
pub mod formula_model;
pub mod gp;
pub mod mcmc;
pub mod model;
pub mod presets;
pub mod smc;
pub mod smc_abc;
pub mod sparse_laplace;
pub mod vi;

pub use bart::{
    BartConfig, BartConfigBuilder, BartFit, BartKind, BartModel, BartNode, BartPrediction, BartTree,
};
pub use calibration::{
    BhCalibrationConfig, BhCalibrationResult, BhParamResult, CalibrationFailure, LooPitConfig,
    LooPitResult, ReferenceMoments, SbcConfig, SbcParamResult, SbcResult, TestedMoment,
    ess_adjusted_bh_test, ess_adjusted_bh_test_from_draws, loo_pit, loo_pit_continuous,
    loo_pit_discrete, loo_pit_discrete_cdf, sbc_check, sbc_from_draws, sbc_from_ranks,
};
pub use compound::{
    CompoundInferenceData, CompoundNutsGibbsConfig, CompoundNutsGibbsConfigBuilder, CompoundTarget,
    DiscreteDomain, DiscreteGibbsConfig, DiscreteGibbsConfigBuilder, DiscreteGibbsResult,
    DiscreteGibbsTarget, DiscreteKernelKind, DiscreteParamDiagnostics, DiscreteScanOrder,
    sample_compound_nuts_gibbs, sample_discrete_gibbs,
};
pub use diagnostics::{
    ModelComparisonResult, ModelComparisonRow, ParamSummary, PosteriorSummary, PsisLooResult,
    SavageDickeyResult, WaicResult, WeightMethod, bfmi_per_chain, bfmi_per_chain_matrix,
    compare_models, ess_bulk, ess_bulk_matrix, ess_tail, ess_tail_matrix, eti, hdi, mcse_mean,
    mcse_mean_matrix, mcse_sd, mcse_sd_matrix, psis_loo, psis_smooth_log_weights, r_hat,
    r_hat_matrix, savage_dickey_bf, summarize, waic,
};
pub use formula_model::{
    AutoScalePrior, BayesFamily, BayesFormulaConfig, BayesFormulaModel, RandomEffectBlockMeta,
    RandomEffectsParam,
};
pub use gp::{
    ArdBaseKernel, ExactGp, ExactGpConfig, ExactGpConfigBuilder, ExactGpFit, GpKernel,
    GpPrediction, HsgpBasis, HsgpConfig, HsgpConfigBuilder, HsgpFit, HsgpHandle, HsgpKernel,
    HsgpModel, HsgpPriorSpec, MarkovKernel1d, QuasiseparableGp1d, QuasiseparableGp1dConfig,
    QuasiseparableGp1dConfigBuilder, QuasiseparableGp1dFit, SparseGp, SparseGpConfig,
    SparseGpConfigBuilder, SparseGpFit, SparseGpMethod, SparseGpObjectiveGrad,
    hsgp_rq_spectral_density_quad, hsgp_spectral_density,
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
pub use smc_abc::{
    AbcDistance, AbcKernel, AbcTarget, ClosureAbcTarget, SmcAbcConfig, SmcAbcConfigBuilder,
    SmcAbcResult, SmcAbcStopReason, sample_smc_abc,
};
pub use sparse_laplace::{
    SparseLaplaceConfig, SparseLaplaceEval, SparseLaplaceResult, eval_marginal_laplace,
    fit_marginal_laplace,
};
pub use vi::{
    AdviConfig, AdviMode, AdviResult, LaplaceConfig, LaplaceResult, PathfinderConfig,
    PathfinderResult, fit_advi, fit_laplace, fit_pathfinder,
};

#[cfg(test)]
mod tests;
