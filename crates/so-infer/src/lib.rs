//! Composable first-order joint statistical inference kernel for **StatOxide**.
//!
//! `so-infer` owns root sample identity ([`Sample`], optional [`Sample::with_time_axis`]),
//! explicit row selections and permutations ([`Rows`]), composable scalar estimates carrying
//! root-aligned signed unit contributions ([`Estimate`], [`LeafInfo`], [`Cr0Restriction`]),
//! pointwise first-order HC0 / one-way CR0 / HAC / panel Driscoll–Kraay inference and
//! explanations ([`InferenceRequest`], [`InferenceVcov`], [`HacSpec`], [`HacBandwidth`],
//! [`Inference`], [`InferenceStatus`], [`DenominatorCheck`], [`Explanation`]),
//! cross-domain paired resampling ([`ResamplingPlan`], [`ResamplingScheme`], [`TimeBlockKind`],
//! [`BootstrapEstimate`], [`BootstrapJointEstimate`], [`BootstrapCiMethod`], [`BootstrapStatus`]),
//! joint Bayesian posterior pairing ([`PosteriorDrawPlan`], [`PosteriorEstimate`],
//! [`PosteriorStatus`], [`PosteriorIntervalKind`]), and structured machine-readable
//! [`EvidenceReport`] audit artifacts across all three paradigms.
//!
//! # Contribution Convention
//!
//! Each leaf stores signed, already-scaled unit contributions $c_{ij}$ in the units
//! of the point estimate: for a regular asymptotically linear estimator on declared
//! support $S_j$ of size $m_j$ with mean-zero influence function $\hat{\phi}_j$,
//! $c_{ij} = \mathbf{1}\{i \in S_j\}\,\hat{\phi}_j(Z_i)/m_j$. Reducers never divide
//! by the root sample size $N$ a second time.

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

mod estimate;
mod evidence;
mod infer;
mod joint;
pub mod post;
mod posterior;
mod reduce;
mod resample;
pub mod rubin;
mod sample;
mod stage;
mod support;

pub use estimate::{Cr0Restriction, Cr0RestrictionKind, Estimate, LeafInfo};

/// Construct a composable Hájek weighted mean [`Estimate`] aligned to the active retained
/// units of `rows`.
///
/// Convenience entry point delegating to [`Estimate::weighted_mean`].
///
/// # Errors
///
/// Propagates all validation, missing-data, weight-kind, and numerical errors from
/// [`Estimate::weighted_mean`].
pub fn weighted_mean_estimate(
    rows: &Rows,
    y: &[f64],
    weights: &so_core::Weights,
    missing: so_core::MissingPolicy,
) -> so_core::SoResult<Estimate> {
    Estimate::weighted_mean(rows, y, weights, missing)
}
pub use evidence::{
    COMPARISON_SCHEMA_VERSION, CheckOutcome, DesignDiscrepancyEntry, EVIDENCE_SCHEMA_VERSION,
    EvidenceParadigm, EvidenceReport, InferenceComparison, MethodEvidence, UnverifiedAssumption,
    VerifiedCheck, compare_inference,
};
pub use infer::{
    DenominatorCheck, Explanation, HacBandwidth, HacSpec, Inference, InferenceRequest,
    InferenceStatus, InferenceVcov, MeanHacResult, TwoWayPsdPolicy, finish_inference_from_se,
    hac_mean_test,
};
pub use joint::{
    EstimateVec, JointVcovReport, JointWaldResult, SimultaneousCiBuilder, SimultaneousCiConfig,
    SimultaneousCiResult,
};
pub use post::{
    AvgPredictionEval, ComposablePostStage, ContrastKind, DataGridOptions, DataGridResult,
    DifferentiablePredictor, GridMode, GridValue, HypothesisOptions, HypothesisResult,
    HypothesisRow, HypothesisTarget, InferenceDist, JointWaldTest, PostOptions, PostResult,
    PostRow, PredictScale, PredictionEval, SingleIndexDesign, SingleIndexPredictor, SlopeEval,
    SlopeKind, TostResult, UnitChunkedEval, VariableShift, VarianceScope, avg_comparisons,
    avg_comparisons_bootstrap, avg_comparisons_estimates, avg_comparisons_posterior,
    avg_predictions, avg_predictions_bootstrap, avg_predictions_estimates,
    avg_predictions_posterior, avg_slopes, avg_slopes_bootstrap, avg_slopes_estimates,
    avg_slopes_posterior, comparisons, datagrid, datagrid_for_model, hypotheses,
    hypotheses_posterior, predictions, slopes,
};
pub use posterior::{
    PosteriorDrawPlan, PosteriorEstimate, PosteriorIntervalKind, PosteriorStatus, ess_basic_matrix,
    ess_bulk_chains, ess_tail_chains, eti_samples, hdi_samples, mcse_mean_chains, mcse_sd_chains,
    r_hat_chains,
};
pub use reduce::hac_kernel_weight;
pub use resample::{
    BlockBootstrapPlan, BootstrapCiMethod, BootstrapEstimate, BootstrapJointEstimate,
    BootstrapStatus, ResamplingPlan, ResamplingScheme, TimeBlockKind, bca_ci_endpoints,
    collect_bootstrap_outcomes, draw_time_block_replicate_indices, fill_time_block_indices,
};
pub use rubin::{
    RubinConfig, RubinConfigBuilder, RubinMultivarResult, RubinPool, RubinScalarResult,
    RubinWaldResult,
};
pub use sample::{Rows, RowsClusterCodes, Sample};
pub use stage::{
    GeneratedColumn, MStage, MStageBuilder, MStageConfig, StageIdentity, UpstreamPullback,
};
