//! Pure-Rust panel econometrics, instrumental variables, multi-equation systems,
//! and quasi-experimental causal inference for StatOxide.
//!
//! `so-panel` lives in the `domain` tier and builds strictly on StatOxide `kernel` crates
//! (`so-core`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`) and `so-reg` with
//! `#![forbid(unsafe_code)]`, no direct linear algebra or math backend dependencies, and zero panics in
//! library code:
//!
//! - [`panel`]: Multi-way HDFE Panel OLS / WLS (`FeOlsModel`), Random Effects GLS
//!   (`RandomEffectsModel`: Swamy–Arora, Wallace–Hussain, Nerlove), First Difference, Between,
//!   Pooled OLS, Hausman & Pesaran CD diagnostics, and Dynamic Panel GMM (`DynamicPanelGmm`:
//!   Arellano–Bond Difference GMM & Blundell–Bond System GMM with Windmeijer correction).
//! - [`iv`]: Instrumental Variables (`IvModel`: 2SLS, LIML, Fuller, IV-GMM, IV-CUE) with
//!   optional multi-way HDFE absorption and complete weak-IV / overidentification / endogeneity
//!   diagnostics (first-stage $F$, Cragg–Donald $F$, Kleibergen–Paap $rk$ Wald $F$,
//!   Anderson–Rubin test & 1D CI, Sargan / Hansen $J$, Wu–Hausman).
//! - [`systems`]: Seemingly Unrelated Regressions (`SurModel`), Three-Stage Least Squares
//!   (`ThreeSlsModel`), and Two-Pass Fama–MacBeth Asset Pricing (`FamaMacBeth`) with
//!   Newey–West HAC SEs, Shanken (1992) EIV correction, and exact Gibbons–Ross–Shanken $F$-test.
//! - [`did`]: Modern staggered Difference-in-Differences (`CallawaySantAnna`, `SunAbraham`,
//!   `BorusyakImputation`), canonical TWFE [`EventStudy`], and Rambachan–Roth (2023)
//!   [`HonestDidSensitivity`] parallel-trends bounds via LP.
//! - [`synth`]: Abadie–Diamond–Hainmueller [`SyntheticControl`], Arkhangelsky et al. (2021)
//!   [`SyntheticDid`], and Ben-Michael–Feller–Rothstein (2021) Ridge-[`AugmentedSynth`].
//! - [`rdd`]: Sharp & Fuzzy [`RddModel`] with MSE-optimal CCT/IK bandwidth selection,
//!   Calonico–Cattaneo–Titiunik (2014) robust bias-corrected inference, and Cattaneo–Jansson–Ma
//!   (2020) local polynomial CDF [`rdd_density_test`].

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

pub mod did;
pub mod emp_lik;
pub mod feglm;
pub mod gmm_nl;
pub mod iv;
pub mod multi;
pub mod panel;
pub mod rdd;
pub mod ritest;
pub mod synth;
pub mod systems;
pub(crate) mod utils;

pub use did::{
    AttGtCell, BorusyakConfig, BorusyakFit, BorusyakImputation, CallawaySantAnna,
    CallawaySantAnnaConfig, CallawaySantAnnaFit, ControlGroup, DidAggEntry, DidAggregation,
    DidAggregationResult, DidEstMethod, EventStudy, EventStudyConfig, EventStudyFit,
    EventTimeEstimate, HonestDidMethod, HonestDidResult, HonestDidSensitivity, SunAbraham,
    SunAbrahamConfig, SunAbrahamFit,
};
pub use emp_lik::{
    ElConfig, ElConfigBuilder, EmpiricalLikelihoodResult, el_mean_ci,
    empirical_likelihood_estimating_eq, empirical_likelihood_mean, empirical_likelihood_mean_1d,
};
pub use feglm::{
    FeGlmConfig, FeGlmFit, FeGlmModel, FeNegBinFit, FeNegBinModel, FePoissonModel, SeparationCheck,
};
pub use gmm_nl::{
    AdGmmMoments, GmmMomentCov, GmmMomentFunction, GmmWeighting, NonlinearGmmConfig,
    NonlinearGmmConfigBuilder, NonlinearGmmFit, NonlinearGmmModel,
};
pub use iv::{
    IvConfig, IvDiagnostics, IvEstimator, IvFit, IvModel, c_statistic, endogeneity_c_statistic,
};
pub use multi::{
    FixestMulti, MultiSplitMode, feglm_multi, fenegbin_multi, feols_multi, fepois_multi,
};
pub use panel::{
    BetweenModel, DynamicPanelConfig, DynamicPanelGmm, DynamicPanelGmmFit, DynamicPanelMethod,
    FeOlsConfig, FeOlsFit, FeOlsModel, FeOlsStage, FirstDifferenceModel, PanelLinearConfig,
    PanelLinearFit, PanelVcovSpec, PooledOlsModel, PreparedFeOls, RandomEffectsConfig,
    RandomEffectsFit, RandomEffectsModel, ReVarianceMethod, hausman_test, pesaran_cd_test,
};
pub use rdd::{RddConfig, RddDensityTestResult, RddFit, RddKernel, RddModel, rdd_density_test};
pub use ritest::{
    RiPermutationScheme, RiStatKind, RiTestConfig, RiTestResult, ritest_feols, ritest_ols,
};
pub use synth::{
    AugSynthConfig, AugSynthFit, AugmentedSynth, SdidConfig, SdidFit, SdidSeMethod, SynthConfig,
    SynthFit, SyntheticControl, SyntheticDid,
};
pub use systems::{
    EquationFit, FamaMacBeth, FamaMacBethConfig, FamaMacBethFit, FamaMacBethSeMethod, SurConfig,
    SurFit, SurModel, SystemEquation, ThreeSlsFit, ThreeSlsModel,
};

#[cfg(test)]
mod tests;
