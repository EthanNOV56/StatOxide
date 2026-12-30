//! Pure-Rust causal inference for StatOxide (`DoWhy` + `DoubleML` + `EconML`):
//!
//! - [`scm`]: Acyclic Directed Mixed Graphs (ADMGs), exact $O(|V| + |E|)$ Bayes-Ball
//!   $d$-separation, minimal Backdoor/Frontdoor/IV discovery, and the complete
//!   Shpitser–Pearl (2006) recursive `ID` identification algorithm.
//! - [`refutation`]: DoWhy-style refutation tests (placebo treatment, random common cause,
//!   data subset, bootstrap, dummy outcome), VanderWeele & Ding (2017) E-values, and
//!   Cinelli & Hazlett (2020) omitted variable bias sensitivity analysis & covariate benchmarking.
//! - [`classical`]: Covariate balance SMD, Crump et al. (2009) optimal overlap trimming,
//!   Abadie–Imbens (2006, 2011) bias-corrected nearest-$k$ matching, Horvitz–Thompson &
//!   stabilized Hajek IPW, cross-fitted Doubly Robust AIPW, and van der Laan & Rubin (2006) TMLE.
//! - [`doubleml`]: Chernozhukov et al. (2018) Double/Debiased ML suite (`DmlPlr`, `DmlPliv`,
//!   `DmlIrm`, `DmlIivm`, `DmlDid`, `DmlDidCs`, `DmlSsm`, `DmlApo`) with repeated cross-fitting
//!   median aggregation, cluster-grouped cross-fitting, Chernozhukov et al. (2022) sensitivity
//!   bounds (`dml_sensitivity_bounds`), and simultaneous multiplier bootstrap with uniform
//!   confidence bands & Romano–Wolf stepdown adjusted $p$-values.
//! - [`econml`]: Heterogeneous treatment effect (CATE) estimators (`LinearDml`, `SparseLinearDml`,
//!   `NonParamDml`, `CausalForestDml`, `DrLearner`, `SLearner`, `TLearner`, `XLearner`,
//!   `RLearner`), heterogeneity diagnostics (`blp_test`, `gates_test`, `uplift_qini_autoc`),
//!   and globally optimal depth-1/2/3 Athey–Wager (2021) [`PolicyTree`].

//! - [`propensity`]: Propensity-score calibration (Isotonic, Platt), overlap trimming
//!   (`Fixed`, `Quantile`, Crump), Hájek IPW normalization, and Kish overlap ESS diagnostics.
//! - [`dml_ext`]: Wave B4 `DoubleML+` & `EconML+` suite (`DmlLplr`, `DmlPlpr`, `DmlPq`,
//!   `DmlLpq`, `DmlCvar`, `DmlQte`, `DmlApos`, `DmlDidMulti`, `OrthoIv`, `DynamicDml`,
//!   `RScorer`) with exact AutoInfer 2.0 `Estimate`/`EstimateVec` emission.
//! - [`discovery`]: Causal discovery (`CiTest::{FisherZ, Gsq, Kci, Rcit}`, `PcAlgorithm`,
//!   `FciAlgorithm`, `GesAlgorithm`, `DirectLingam`, `Dagma`), Reisach `varsortability`,
//!   and structural graph metrics (`structural_hamming_distance`, `skeleton_f1`, `orientation_f1`).
//! - [`gcm`]: `DoWhy.gcm` parity (`StructuralCausalModel`, `attribute_anomalies`,
//!   `distribution_change_attribution`, `intrinsic_causal_influence`).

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

pub mod classical;
pub mod discovery;
pub mod dml_ext;
pub mod doubleml;
pub mod econml;
pub mod gcm;
pub mod propensity;
pub mod refutation;
pub mod scm;
pub(crate) mod utils;

pub use classical::{
    AipwConfig, AipwEstimator, CausalEstimand, ClassicalCausalResult, CovariateBalance, IpwConfig,
    IpwEstimator, MatchingConfig, MatchingEstimator, MatchingMetric, MatchingResult, OverlapMask,
    TmleConfig, TmleEstimator, TmleResult, covariate_balance_smd, crump_overlap_mask,
};
pub use discovery::{
    CiTest, CiTestResult, Cpdag, Dagma, DagmaConfig, DagmaConfigBuilder, DirectLingam,
    DirectLingamConfig, DirectLingamConfigBuilder, DiscoveryGraph, DiscoveryResult, Endpoint,
    FciAlgorithm, FciConfig, FciConfigBuilder, GesAlgorithm, GesConfig, GesConfigBuilder, GesScore,
    Pag, PcAlgorithm, PcConfig, PcConfigBuilder, ci_test, orientation_f1, skeleton_f1,
    structural_hamming_distance, varsortability,
};
pub use dml_ext::{
    DidCellKey, DidControlGroup, DidPrePeriodMode, DidScoreKind, DmlApos, DmlAposConfig,
    DmlAposConfigBuilder, DmlAposResult, DmlCvar, DmlDidMulti, DmlDidMultiConfig,
    DmlDidMultiConfigBuilder, DmlDidMultiResult, DmlExtResult, DmlLplr, DmlLplrConfig,
    DmlLplrConfigBuilder, DmlLpq, DmlPlpr, DmlPlprConfig, DmlPlprConfigBuilder, DmlPq, DmlQte,
    DmlQteConfig, DmlQteConfigBuilder, DmlQuantileConfig, DmlQuantileConfigBuilder, DynamicDml,
    DynamicDmlConfig, DynamicDmlConfigBuilder, DynamicDmlResult, LplrScore, OrthoIv, OrthoIvConfig,
    OrthoIvConfigBuilder, OrthoIvResult, PlprTransform, QteMethod, RScorer, RScorerConfig,
    RScorerConfigBuilder, RScorerResult,
};
pub use doubleml::{
    DmlApo, DmlApoConfig, DmlConfig, DmlDid, DmlDidCs, DmlIivm, DmlIrm, DmlPliv, DmlPlr, DmlResult,
    DmlSensitivityConfig, DmlSensitivityElements, DmlSensitivityResult, DmlSsm, IrmScore,
    MultiplierBootMethod, MultiplierBootstrapResult, PlrScore, dml_sensitivity_bounds,
    multiplier_bootstrap,
};
pub use econml::{
    BlpTestResult, CatePrediction, CausalForestDml, CausalForestDmlConfig, DrFinalKind, DrLearner,
    DrLearnerConfig, GatesTestResult, LinearDml, LinearDmlConfig, NonParamDml, NonParamDmlConfig,
    PolicyEvaluation, PolicyNode, PolicyTree, RLearner, SLearner, SparseLinearDml,
    SparseLinearDmlConfig, TLearner, UpliftRateResult, XLearner, blp_test, gates_test,
    uplift_qini_autoc,
};
pub use gcm::{
    AnomalyAttributionConfig, AnomalyAttributionConfigBuilder, AnomalyScorer, CausalMechanism,
    CausalMechanismSpec, DistributionChangeConfig, DistributionChangeConfigBuilder,
    DistributionChangeMetric, GcmAttributionResult, IntrinsicInfluenceConfig,
    IntrinsicInfluenceConfigBuilder, IntrinsicMetric, StructuralCausalModel, attribute_anomalies,
    distribution_change_attribution, intrinsic_causal_influence,
};
pub use propensity::{
    PropensityCalibration, PropensityConfig, PropensityConfigBuilder, PropensityProcessor,
    PropensityResult, PropensityTrim,
};
pub use refutation::{
    BenchmarkConfounderResult, CinelliHazlettResult, EValueResult, EValueScale, RefutationResult,
    benchmark_confounder_from_stats, bootstrap_refuter, cinelli_hazlett_sensitivity,
    data_subset_refuter, dummy_outcome_refuter, e_value, placebo_treatment_refuter,
    random_common_cause_refuter,
};
pub use scm::{CausalGraph, IdentificationMethod, IdentificationResult, ProbExpr};

#[cfg(test)]
mod tests;
