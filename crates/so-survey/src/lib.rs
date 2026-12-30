//! Pure-Rust complex survey sampling and small area estimation for **StatOxide**
//! (R `survey` & `sae::mseFH` parity).
//!
//! `so-survey` lives in the `domain` tier with `#![forbid(unsafe_code)]`, zero panics in
//! library code, and zero dependency on `so-survival` (preserving StatOxide's Tier-2
//! `independent_siblings` DAG):
//!
//! - [`design`]: Multi-stage stratified cluster designs ([`SurveyDesign`],
//!   [`SurveyDesignBuilder`], [`FpcSpec`], all 4 [`LonelyPsuPolicy`] rules, and
//!   weight-preserving domain subpopulations via [`SurveyDesign::subset_domain`]).
//! - [`variance`]: Exact recursive multi-stage Taylor linearization (`svyrecvar`) with
//!   flat BLAS-3 Gram aggregation, [`SurveyDesign::taylor_vcov`], [`SurveyDesign::infer_linearized`],
//!   and AutoInfer 2.0 [`so_infer::Estimate`] / [`so_infer::EstimateVec`] interoperability.
//! - [`replicates`]: Replicate-weight designs ([`ReplicateDesign`], [`ReplicateMethod`])
//!   supporting BRR, Fay's BRR, JK1, JKn, deterministic counter-keyed Rao–Wu–Yue bootstrap,
//!   and custom replicate matrices with Rayon-parallel evaluation.
//! - [`calibration`]: Deville–Särndal (1992) calibration ([`CalibrationFun`], [`post_stratify`],
//!   [`rake`], [`calibrate_greg`]) with automatic FIFO post-calibration Taylor score residualization
//!   and parallel replicate-weight re-calibration.
//! - [`estimators`]: [`svy_mean`], [`svy_total`], [`svy_ratio`] (with DEFF & Kish $n_{\text{eff}}$),
//!   [`svy_quantile`] (Woodruff & Korn–Graubard Beta-Wald), and [`svy_glm`] / [`svy_glm_formula`]
//!   (Binder 1983 sandwich + Kuonen saddlepoint / Satterthwaite Rao–Scott tests).
//! - [`survival`]: Self-contained [`svy_km`] (linearized survey Kaplan–Meier / Nelson–Aalen) and
//!   [`svy_coxph`] (Binder/Lin weighted Efron & Breslow Cox PH).
//! - [`sae`]: Fay–Herriot (1979) Small Area Estimation ([`sae_fay_herriot`], [`SaeMethod`])
//!   with exact second-order unbiased MSE across `Reml`, `Ml`, `FayHerriot`, and `PrasadRao`.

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

pub mod calibration;
pub mod design;
pub mod estimators;
pub mod replicates;
pub mod sae;
pub(crate) mod serde_util;
pub mod survival;
pub mod variance;

pub use calibration::{
    CalibrationFun, RakeMargin, calibrate_greg, calibrate_greg_replicates, post_stratify,
    post_stratify_replicates, rake, rake_replicates,
};
pub use design::{FpcSpec, LonelyPsuPolicy, SurveyDesign, SurveyDesignBuilder};
pub use estimators::{
    QuantileCiMethod, QuantileRule, RaoScottTestMethod, RaoScottTestResult, SurveyEstimateResult,
    SurveyGlmConfig, SurveyGlmFit, SurveyQuantileResult, svy_glm, svy_glm_formula, svy_mean,
    svy_quantile, svy_ratio, svy_total,
};
pub use replicates::{ReplicateDesign, ReplicateEstimate, ReplicateMethod};
pub use sae::{FayHerriotResult, SaeMethod, sae_fay_herriot};
pub use survival::{
    SurveyCoxConfig, SurveyCoxPhFit, SurveyCoxTieMethod, SurveyKmResult, svy_coxph, svy_km,
};
pub use variance::SurveyLinearizedInference;
