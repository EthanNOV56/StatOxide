//! Pure-Rust survival and reliability analysis (`lifelines` and R `survival` / `flexsurv` /
//! `cmprsk` parity) for StatOxide.
//!
//! `so-survival` lives in the `domain` tier and builds strictly on StatOxide `kernel` crates
//! (`so-core`, `so-special`, `so-linalg`, `so-dist`, `so-optim`, `so-formula`) with
//! `#![forbid(unsafe_code)]`, zero direct `libm` dependencies, and zero panics in
//! library code:
//!
//! - [`nonparametric`]: Kaplan–Meier product-limit survival with Greenwood variance, log-log /
//!   linear / log CIs, Brookmeyer–Crowley median survival CIs, Restricted Mean Survival Time
//!   (RMST) with exact Greenwood variance, Nelson–Aalen cumulative hazard, and tie-adjusted
//!   Fleming–Harrington estimators.
//! - [`tests_surv`]: $K$-sample and stratified weighted survival comparison tests (Log-Rank,
//!   Gehan–Breslow–Wilcoxon, Tarone–Ware, Peto–Peto, and Fleming–Harrington $G^{\rho, \gamma}$)
//!   with exact hypergeometric covariance matrices.
//! - [`cox`]: Semi-parametric Cox Proportional Hazards (`Efron`, `Breslow`, and log-space
//!   Kalbfleisch–Prentice `Exact` ties; stratification; case weights; $L_1$/$L_2$ elastic-net
//!   proximal Newton; Lin–Wei robust & cluster-robust sandwich SEs; Breslow/Efron baseline
//!   hazards; Martingale, Deviance, Score, and Schoenfeld residuals; Grambsch–Therneau
//!   `cox_zph_test`), plus Andersen–Gill `(start, stop, event)` time-varying Cox models.
//! - [`aft`]: Parametric Accelerated Failure Time models (`Weibull`, `Exponential`, `LogNormal`,
//!   `LogLogistic`, Prentice 1974 `GeneralizedGamma`, and `PiecewiseExponential`) supporting
//!   right-, left-, and interval-censored data, plus Royston–Parmar flexible natural-cubic-spline
//!   survival models (`Hazard`, `Odds`, and `Normal` scales).
//! - [`competing_risks`]: Non-parametric Aalen–Johansen Cumulative Incidence Function (CIF) and
//!   Fine & Gray (1999) IPCW proportional subdistribution hazard regression with censoring-corrected
//!   sandwich SEs.
//! - [`metrics`]: $O(n \log n)$ exact tie-aware Harrell's $C$-index, Uno et al. (2011) IPCW
//!   $C$-index, Graf et al. (1999) IPCW Brier score & Integrated Brier Score, and Hung–Chiang
//!   time-dependent ROC-AUC.
//! - [`rsf`]: Self-contained Random Survival Forests ([`RandomSurvivalForest`]) with pre-sorted
//!   column splits, Log-Rank and Log-Rank Score splitting, deterministic Rayon tree streams, OOB
//!   Harrell $C$-index, and $O(1)$-leaf permutation VIMP.
//! - [`coxnet`]: Warm-started Elastic-Net Cox regularization paths ([`CoxnetModel`]) with
//!   sequential strong rules, exact Breslow/Efron working derivatives, KKT verification, and
//!   stratified $K$-fold Verweij–van Houwelingen cross-validation ([`cv_coxnet`]).
//! - [`cure`]: Parametric Weibull and semi-parametric Cox Mixture Cure models ([`MixtureCureModel`])
//!   and Austin–Harrell–van Klaveren survival calibration diagnostics ([`survival_calibration`]).
//! - [`frailty`]: Exact Gamma and Log-Normal Shared Frailty Cox models ([`SharedFrailtyCox`]) and
//!   Aalen Additive Hazard Regression ([`AalenAdditiveModel`]).
//! - [`interval`]: Turnbull NPMLE for interval-, left-, and right-censored survival data
//!   ([`TurnbullNpmle`]) via hybrid EM-ICM active-set optimization.
//! - [`multistate`]: Arbitrary-graph [`MultiStateModel`] (matrix-product Aalen–Johansen
//!   transition probabilities, recursive Greenwood covariance, exact backward RMST variance,
//!   and Markov Cox regression), [`RecurrentEventModel`] (`AndersenGill`, `PwpTotalTime`,
//!   `PwpGapTime`, `WlwMarginal`), and [`mcf_nelson_aalen`] / [`mcf_ghosh_lin`].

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

pub mod aft;
pub mod competing_risks;
pub mod cox;
pub mod coxnet;
pub mod cure;
pub mod frailty;
pub mod interval;
pub mod metrics;
pub mod multistate;
pub mod nonparametric;
pub mod rsf;
pub mod tests_surv;
pub(crate) mod utils;

pub use aft::{
    AftConfig, AftFamily, AftFit, AftModel, RoystonParmarConfig, RoystonParmarFit,
    RoystonParmarModel, RoystonParmarScale,
};
pub use competing_risks::{
    AalenJohansen, AalenJohansenFit, FineGrayConfig, FineGrayFit, FineGrayModel,
};
pub use cox::{
    CoxConfig, CoxPhFit, CoxPhModel, CoxTimeVarying, CoxTimeVaryingFit, CoxZphResult,
    StratumBaseline, TieMethod, ZphCovariateRow, ZphTransform, cox_zph_test,
    cox_zph_test_with_coef,
};
pub use coxnet::{CoxnetConfig, CoxnetModel, CvCoxnetConfig, CvCoxnetResult, cv_coxnet};
pub use cure::{
    CureLatency, MixtureCureConfig, MixtureCureFit, MixtureCureModel, SurvCalibMethod,
    SurvivalCalibrationResult, survival_calibration,
};
pub use frailty::{
    AalenAdditiveModel, AalenConfig, AalenFit, AalenWeightKind, FrailtyDist, SharedFrailtyConfig,
    SharedFrailtyCox, SharedFrailtyFit,
};
pub use interval::{TurnbullConfig, TurnbullFit, TurnbullInterval, TurnbullNpmle};
pub use metrics::{
    ConcordanceResult, concordance_index, concordance_index_details, integrated_brier_score,
    ipcw_brier_score, time_dependent_auc, uno_c_index,
};
pub use multistate::{
    McfResult, MultiStateAjFit, MultiStateCoxConfig, MultiStateCoxFit, MultiStateEpisode,
    MultiStateModel, MultiStateRmstResult, RecurrentConfig, RecurrentEventFit, RecurrentEventModel,
    RecurrentMethod, StateOccupationResult, TransitionCovariateMode, TransitionCoxEntry,
    TransitionGraph, mcf_ghosh_lin, mcf_nelson_aalen,
};
pub use nonparametric::{
    FlemingHarrington, FlemingHarringtonFit, KaplanMeier, KaplanMeierFit, KmCiMethod, LifeTableRow,
    MedianSurvival, NelsonAalen, NelsonAalenFit, RmstResult,
};
pub use rsf::{
    RandomSurvivalForest, RsfConfig, RsfConfigBuilder, RsfSampleMode, RsfSplitRule, RsfSplitSearch,
};
pub use tests_surv::{
    LogRankTestResult, LogRankWeight, logrank_test, logrank_trend_test, weighted_logrank_test,
};

#[cfg(test)]
mod tests;
