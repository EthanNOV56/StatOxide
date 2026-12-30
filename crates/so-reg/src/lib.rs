//! Pure-Rust regression, generalized linear models, discrete choice, robust & quantile
//! regression, mixed-effects models, penalized & debiased high-dimensional inference, and
//! nonparametric/GAM smoothers for StatOxide.
//!
//! `so-reg` lives in the `domain` tier and builds strictly on StatOxide `kernel` crates
//! (`so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`) with
//! `#![forbid(unsafe_code)]`, no direct linear algebra or math backend dependencies, and zero panics in
//! library code.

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

pub mod betareg;
pub mod diagnostics;
pub mod discrete;
pub mod gam;
pub mod gee;
pub mod glm;
pub mod linear;
pub mod mixed;
pub mod nonparametric;
pub mod penalized;
pub mod quantile;
pub mod robust;
pub mod stage;
pub(crate) mod utils;
pub mod vcov;

pub use betareg::{BetaLink, BetaRegConfig, BetaRegFit, BetaRegModel};
pub use diagnostics::{
    AnovaLmResult, AnovaLmRow, DeltaMethodResult, LmFTestResult, anova_lm_nested,
    breusch_godfrey_test, breusch_pagan_test, chow_test, covratio, delta_method, dfbetas,
    durbin_watson, goldfeld_quandt_test, internally_studentized_residuals, likelihood_ratio_test,
    ramsey_reset_test, white_test,
};
pub use discrete::{
    BinaryChoiceFit, DiscreteConfig, HeckmanFit, HeckmanTwoStep, HurdleFit, HurdleKind,
    HurdleModel, LogitModel, MultinomialLogit, MultinomialLogitFit, NegBinFit, NegBinModel,
    OrderedFit, OrderedLink, OrderedModel, ProbitModel, TobitFit, TobitModel, ZeroInflatedFit,
    ZeroInflatedKind, ZeroInflatedModel,
};
pub use gam::{
    BamConfig, BamConfigBuilder, BamFit, BamModel, FittedCyclicCubic, FittedPSpline,
    FittedSmoothBlock, FittedSmoothKind, FittedTensorMarginal, FittedTensorProduct,
    FittedThinPlate, GamConfig, GamConfigBuilder, GamFit, GamFormulaSmooth, GamModel,
    GamSmoothingMethod, GamSpec, GamSpecBuilder, GamTermPrediction, ParsedGamFormula, SmoothBasis,
    SmoothTerm, SmoothTestRow, fit_smooth_block, parse_gam_formula,
};
pub use gee::{GeeConfig, GeeFit, GeeModel, WorkingCorrelation};
pub use glm::{
    GlmConfig, GlmFamily, GlmFit, GlmLink, GlmModel, MarginalEffectKind, MarginalEffectsResult,
    Nb2LogLikEval, ScaleMethod, nb2_loglik_and_derivs,
};
pub use linear::{
    Cr0Estimability, GlsModel, GlsarFit, GlsarModel, LinearFit, LinearPrediction, OlsModel,
    RecursiveLs, RecursiveLsResult, RestrictedLsFit, RestrictedLsModel, RollingOls,
    RollingOlsConfig, RollingOlsResult, WlsModel, check_design_cr0_estimability,
};
pub use mixed::{
    DEFAULT_REPCA_TOL, GlmmApprox, GlmmConfig, GlmmConfigBuilder, GlmmFamily, GlmmFit, GlmmModel,
    GlmmRandomTerm, GlmmSpec, GlmmSpecBuilder, LmmConfig, LmmConfigBuilder, LmmFit, LmmModel,
    LmmSpec, LmmSpecBuilder, RandomCovStructure, RePcaReport, compute_re_pca,
};
pub use nonparametric::{
    KernelReg, KernelRegFit, KernelRegKind, LowessResult, SmoothKernel, SmoothingSpline,
    SmoothingSplineFit, lowess,
};
pub use penalized::{
    DebiasedLasso, DebiasedLassoConfig, DebiasedLassoFit, ElasticNetCvFit, ElasticNetModel,
    PenalizedLogitConfig, PenalizedLogitFit, PenalizedLogitModel, RidgeCvCriterion, RidgeCvFit,
    RidgeFit, RidgeGramFit, RidgeModel, default_ridge_lambdas, solve_ridge_gram,
    solve_ridge_gram_path,
};
pub use quantile::{QuantRegConfig, QuantRegFit, QuantRegModel, QuantRegSeMethod};
pub use robust::{
    MmEstimator, RlmConfig, RlmCovType, RlmFit, RlmModel, RobustNorm, ScaleEstimator,
    TheilSenResult, theil_sen_1d,
};
pub use stage::{DesignColumn, GlmStage, GlmStageBuilder, GlmStageConfig, LogitStage, OlsStage};
pub use vcov::{
    ClusterSpec, Cr2Result, VcovRequest, WildBootstrapConfig, WildBootstrapResult,
    WildBootstrapWeight, compute_cr2_vcov, compute_linear_sandwich_vcov, compute_sandwich_vcov,
    wild_cluster_bootstrap,
};

#[cfg(test)]
mod tests;
