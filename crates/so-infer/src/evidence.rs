//! Structured, machine-readable [`EvidenceReport`] spanning all three `so-infer`
//! statistical inference paradigms:
//!
//! 1. First-order asymptotic inference ([`crate::Estimate::evidence`],
//!    [`crate::Explanation::to_evidence_report`]),
//! 2. Cross-domain paired resampling ([`crate::BootstrapEstimate::evidence`]), and
//! 3. Joint Bayesian posterior pairing ([`crate::PosteriorEstimate::evidence`]).
//!
//! # Design Invariants
//!
//! - **Zero hot-path cost:** Reports are materialized lazily only when `.evidence(...)`
//!   or `.to_evidence_report()` is called.
//! - **Strict epistemic separation:** [`EvidenceReport::verified_checks`] records only
//!   runtime computational and algebraic invariants verified on the actual data, while
//!   [`EvidenceReport::unverified_assumptions`] records untestable scientific/sampling
//!   assumptions that remain the caller's responsibility. Their `code` sets are strictly
//!   disjoint.
//! - **Zero raw-data leakage:** Reports never serialize unit IDs, cluster labels,
//!   timestamps, residual/contribution vectors, or raw replicate/posterior draw arrays.
//! - **Strict JSON finiteness:** Every floating-point field emitted into an
//!   [`EvidenceReport`] is finite so `serde_json` round-trips losslessly.

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult};
use so_linalg::accurate_mean;
use so_special::NeumaierSum;

use crate::estimate::{Estimate, LeafInfo};
use crate::infer::{
    DenominatorCheck, Explanation, InferenceRequest, InferenceStatus, InferenceVcov,
};
use crate::posterior::{PosteriorEstimate, PosteriorIntervalKind, PosteriorStatus};
use crate::resample::{
    BootstrapCiMethod, BootstrapEstimate, BootstrapStatus, ResamplingScheme, centered_unit_scale,
};

/// Frozen JSON schema version for single-design [`EvidenceReport`] across the `0.5`–`0.9` series.
pub const EVIDENCE_SCHEMA_VERSION: u32 = 1;

/// Frozen JSON schema version for multi-design / cross-paradigm [`InferenceComparison`].
pub const COMPARISON_SCHEMA_VERSION: u32 = 2;

/// Kernel-emitted first-order [`VerifiedCheck`] codes reserved against opposite-category collision.
pub(crate) const RESERVED_KERNEL_CHECK_CODES: &[&str] = &[
    "shared_root_sample",
    "finite_contributions_and_precision_bound",
    "cluster_support_and_loco_rank",
    "two_way_cluster_psd",
    "time_axis_regularity",
    "upstream_stage_pullback",
    "denominator_stability",
];

/// Kernel-emitted first-order [`UnverifiedAssumption`] codes reserved against opposite-category collision.
pub(crate) const RESERVED_KERNEL_ASSUMPTION_CODES: &[&str] = &[
    "valid_first_order_influence_leaves",
    "predeclared_subset_selection",
    "asymptotic_normal_adequacy",
    "unit_independence",
    "cluster_independence_and_many_clusters",
    "two_way_cluster_independence_and_many_clusters",
    "weak_stationarity_and_mixing_decay",
    "large_t_cross_sectional_mixing",
];

/// Statistical inference paradigm that generated an [`EvidenceReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceParadigm {
    /// Pointwise first-order asymptotic normal inference (`HC0`, `CR0`, `HAC`, `DriscollKraay`).
    FirstOrderAsymptotic,
    /// Cross-domain paired nonparametric bootstrap resampling (`IidUnits`, `OneWayCluster`, `TimeBlock`, `PanelTimeBlock`).
    ResamplingBootstrap,
    /// Joint Bayesian posterior inference over a nominal `(n_chains, n_draws)` chain matrix.
    BayesianPosterior,
}

/// Outcome of a single mechanically verified runtime check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckOutcome {
    /// Runtime invariant passed within contract thresholds.
    Passed,
    /// Runtime diagnostic flagged a non-fatal convergence or sampling concern.
    Warning,
    /// Inference quantity (interval, standard error, or diagnostic) was explicitly withheld.
    Withheld,
}

/// Single mechanically verified computational, algebraic, or structural check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedCheck {
    /// Stable machine-readable check identifier (strictly disjoint from assumption codes).
    pub code: String,
    /// Pass / warning / withheld outcome.
    pub outcome: CheckOutcome,
    /// Concise human-readable summary of what was verified (contains no raw unit IDs or draws).
    pub detail: String,
}

/// Single untestable statistical, sampling, or identification assumption that remains
/// the caller's scientific responsibility.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnverifiedAssumption {
    /// Stable machine-readable assumption identifier (strictly disjoint from check codes).
    pub code: String,
    /// Domain scope tag (e.g. `"time_series_hac"`, `"cluster_resampling"`, `"bayesian_model"`).
    pub domain_scope: String,
    /// Explicit plain-language statement of the assumption.
    pub statement: String,
}

/// Paradigm-specific structured metadata attached to an [`EvidenceReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MethodEvidence {
    /// First-order asymptotic variance and provenance metadata.
    FirstOrder {
        /// Requested variance design (`Hc0`, `Cr0`, `Hac`, or `DriscollKraay`).
        vcov: InferenceVcov,
        /// Regularity / denominator stability status.
        status: InferenceStatus,
        /// Total root sample unit count $N$.
        n_root: usize,
        /// Number of active root units in the union of declared leaf supports.
        union_support_len: usize,
        /// Number of root units outside the union support (`n_root - union_support_len`).
        excluded_root_units: usize,
        /// Active root clusters represented on the union support, when cluster labels exist.
        union_active_clusters: Option<usize>,
        /// Active second-axis clusters on union support for `TwoWayCluster`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        union_active_second_clusters: Option<usize>,
        /// Active `(c1, c2)` intersection cells on union support for `TwoWayCluster`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        union_active_intersections: Option<usize>,
        /// Whether two-way CGM variance required zero-floor PSD clipping.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        two_way_psd_clipped: Option<bool>,
        /// Number of distinct regular calendar periods $T$ for `Hac` / `DriscollKraay`.
        time_periods: Option<usize>,
        /// Resolved continuous kernel bandwidth $b$ when HAC / Driscoll–Kraay reduction ran.
        resolved_hac_bandwidth: Option<f64>,
        /// Resolved maximum nonzero lag $\ell_{\max}$ summed in HAC / Driscoll–Kraay reduction.
        resolved_hac_max_lag: Option<usize>,
        /// Finite-sample correction policy applied.
        correction_policy: String,
        /// Reference asymptotic law string.
        reference_law: String,
        /// Deduplicated participating leaf provenance records.
        leaves: Vec<LeafInfo>,
        /// Stability checks evaluated on all deduplicated participating random denominators.
        denominator_checks: Vec<DenominatorCheck>,
    },
    /// Cross-domain paired bootstrap metadata.
    Bootstrap {
        /// Configured resampling scheme (`IidUnits`, `OneWayCluster`, `TimeBlock`, or `PanelTimeBlock`).
        scheme: ResamplingScheme,
        /// Requested bootstrap confidence interval construction rule.
        ci_method: BootstrapCiMethod,
        /// Regularity / denominator stability status.
        status: BootstrapStatus,
        /// Total root sample size $N$.
        n_root: usize,
        /// Frame unit count $m$ governed by the resampling plan.
        plan_units: usize,
        /// Active clusters $G$ on the plan frame for `OneWayCluster`.
        active_clusters: Option<usize>,
        /// Number of bootstrap replicates $B$.
        n_replicates: usize,
        /// Deterministic 64-bit plan seed.
        seed: u64,
        /// Whether delete-1 jackknife values/deltas were attached for BCa acceleration.
        has_jackknife_acceleration: bool,
        /// Scale-invariant sample skewness of bootstrap replicates when regular.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        replicate_skewness: Option<f64>,
        /// BCa bias-correction parameter $z_0 = \Phi^{-1}(p_0)$ when strictly interior.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bca_z0: Option<f64>,
        /// BCa jackknife acceleration parameter $\hat{a}$ when available and non-degenerate.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bca_acceleration: Option<f64>,
        /// Bowley interval asymmetry $(U + L - 2\hat{\theta}) / (U - L) \in [-1, 1]$.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ci_bowley_asymmetry: Option<f64>,
        /// Interval arm ratio $(U - \hat{\theta}) / (\hat{\theta} - L)$ when strictly interior.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ci_arm_ratio: Option<f64>,
    },
    /// Joint Bayesian posterior metadata.
    Posterior {
        /// Credible interval rule (`EqualTailed` or `ShortestHpd`).
        interval_kind: PosteriorIntervalKind,
        /// Regularity / denominator stability status.
        status: PosteriorStatus,
        /// Sampler identifier recorded on the originating [`crate::PosteriorDrawPlan`].
        sampler_name: String,
        /// Number of parallel Markov chains $C$.
        n_chains: usize,
        /// Number of retained post-warmup draws per chain $D$.
        n_draws_per_chain: usize,
        /// Number of discarded warmup iterations per chain.
        n_warmup: usize,
        /// Total pooled draws $S = C \cdot D$.
        total_draws: usize,
        /// Total post-warmup divergent transitions across all chains.
        total_divergences: usize,
        /// Finite split rank-normalized $\hat{R}$ (`None` if `n_draws < 4` or infinite).
        r_hat: Option<f64>,
        /// Multi-chain rank-normalized Bulk-ESS (`None` if `n_draws < 4`).
        ess_bulk: Option<f64>,
        /// Multi-chain quantile Tail-ESS (`None` if `n_draws < 4`).
        ess_tail: Option<f64>,
        /// Scale-invariant sample skewness of pooled posterior draws when regular.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        draw_skewness: Option<f64>,
        /// Bowley credible interval asymmetry $(U + L - 2\hat{\theta}) / (U - L) \in [-1, 1]$.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ci_bowley_asymmetry: Option<f64>,
        /// Credible interval arm ratio $(U - \hat{\theta}) / (\hat{\theta} - L)$ when strictly interior.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ci_arm_ratio: Option<f64>,
    },
}

/// Compact, flat, `serde`-serializable audit artifact unifying first-order asymptotic,
/// paired bootstrap, and joint Bayesian posterior inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceReport {
    /// Frozen schema version (currently [`EVIDENCE_SCHEMA_VERSION`] `= 1`).
    pub schema_version: u32,
    /// Descriptive label of the target estimand.
    pub label: String,
    /// Inference paradigm that generated this report.
    pub paradigm: EvidenceParadigm,
    /// Scalar point summary (point estimate for first-order/bootstrap; posterior mean for
    /// regular/degenerate posteriors, or posterior median when `UnstableDenominator`).
    pub estimate: f64,
    /// Estimated standard error or posterior SD (`None` when withheld under `UnstableDenominator`).
    pub std_error_or_sd: Option<f64>,
    /// Confidence or credible interval (`None` when withheld under `Degenerate` or `UnstableDenominator`).
    pub interval: Option<ConfInt>,
    /// Paradigm-specific structured method metadata.
    pub method: MethodEvidence,
    /// Mechanically verified runtime invariants (disjoint from `unverified_assumptions`).
    pub verified_checks: Vec<VerifiedCheck>,
    /// Untestable scientific and sampling assumptions (disjoint from `verified_checks`).
    pub unverified_assumptions: Vec<UnverifiedAssumption>,
    /// Actionable numerical, convergence, or stability diagnostic notes.
    pub diagnostics: Vec<String>,
}

fn check(code: &str, outcome: CheckOutcome, detail: String) -> VerifiedCheck {
    VerifiedCheck {
        code: code.to_owned(),
        outcome,
        detail,
    }
}

fn assumption(code: &str, domain_scope: &str, statement: &str) -> UnverifiedAssumption {
    UnverifiedAssumption {
        code: code.to_owned(),
        domain_scope: domain_scope.to_owned(),
        statement: statement.to_owned(),
    }
}

/// Scale-invariant sample skewness $\sqrt{n}\sum u_i^3 / (\sum u_i^2)^{3/2}$ on centered
/// unit-scaled draws $u_i = (v_i - \bar{v}) / \max |v_j - \bar{v}|$.
fn sample_skewness_unit_scaled(values: &[f64]) -> Option<f64> {
    let n = values.len();
    if n < 3 {
        return None;
    }
    let mean = accurate_mean(values).ok()?;
    let (max_abs, pre_scale) = centered_unit_scale(values, mean);
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return None;
    }
    let scaled_mean = pre_scale * mean;
    let mut sum2 = NeumaierSum::new();
    let mut sum3 = NeumaierSum::new();
    for &v in values {
        let u = (pre_scale * v - scaled_mean) / max_abs;
        let u2 = u * u;
        sum2.add(u2);
        sum3.add(u2 * u);
    }
    let s2 = sum2.sum();
    if !s2.is_finite() || s2 <= 0.0 {
        return None;
    }
    let skew = (n as f64).sqrt() * sum3.sum() / (s2 * s2.sqrt());
    skew.is_finite().then_some(skew)
}

/// Compute `(ci_bowley_asymmetry, ci_arm_ratio)` without `2 * est` cancellation.
fn ci_asymmetry_metrics(estimate: f64, interval: Option<ConfInt>) -> (Option<f64>, Option<f64>) {
    let Some(ci) = interval else {
        return (None, None);
    };
    let width = ci.upper - ci.lower;
    if !width.is_finite() || width <= 0.0 {
        return (None, None);
    }
    let upper_arm = ci.upper - estimate;
    let lower_arm = estimate - ci.lower;
    let bowley = ((upper_arm - lower_arm) / width).clamp(-1.0, 1.0);
    let bowley_opt = bowley.is_finite().then_some(bowley);
    let arm_ratio_opt = if lower_arm > 0.0 && upper_arm > 0.0 {
        let r = upper_arm / lower_arm;
        r.is_finite().then_some(r)
    } else {
        None
    };
    (bowley_opt, arm_ratio_opt)
}

/// Project a validated [`Explanation`] into a structured [`EvidenceReport`] with zero
/// recomputation or divergence from [`crate::Estimate::infer`].
pub(crate) fn build_first_order_evidence(explanation: &Explanation) -> EvidenceReport {
    let snap = explanation.evidence_snapshot();

    let mut verified_checks = Vec::with_capacity(6);
    verified_checks.push(check(
        "shared_root_sample",
        CheckOutcome::Passed,
        format!(
            "verified nominal root Sample identity across {} leaf/leaves (N={}, union_support={}, excluded={})",
            explanation.leaves.len(),
            explanation.n_root,
            explanation.union_support_len,
            snap.excluded_root_units,
        ),
    ));

    let finite_detail = match snap.status {
        InferenceStatus::Ok => {
            "verified finite point estimate, finite signed unit contributions, and scalar precision bound <= 1e-3 * SE"
                .to_owned()
        }
        InferenceStatus::Degenerate => {
            "verified finite point estimate and finite signed unit contributions (confirmed exact zero contribution norm)"
                .to_owned()
        }
        InferenceStatus::UnstableDenominator => {
            "verified finite point estimate and finite signed unit contributions (target SE and precision bound withheld due to unstable denominator)"
                .to_owned()
        }
    };
    verified_checks.push(check(
        "finite_contributions_and_precision_bound",
        CheckOutcome::Passed,
        finite_detail,
    ));

    match explanation.vcov {
        InferenceVcov::Hc0 => {}
        InferenceVcov::Cr0 => {
            verified_checks.push(check(
                "cluster_support_and_loco_rank",
                CheckOutcome::Passed,
                format!(
                    "verified one-way cluster labels with >= 2 active clusters per leaf and {} active clusters on union support",
                    explanation.union_active_clusters.unwrap_or(0),
                ),
            ));
        }
        InferenceVcov::TwoWayCluster => {
            verified_checks.push(check(
                "cluster_support_and_loco_rank",
                CheckOutcome::Passed,
                format!(
                    "verified two-way cluster labels with >= 2 active clusters along both axes per leaf ({} primary, {} second-axis, {} intersections on union support)",
                    explanation.union_active_clusters.unwrap_or(0),
                    snap.union_active_second_clusters.unwrap_or(0),
                    snap.union_active_intersections.unwrap_or(0),
                ),
            ));
            if snap.two_way_psd_clipped == Some(true) {
                verified_checks.push(check(
                    "two_way_cluster_psd",
                    CheckOutcome::Warning,
                    "raw two-way Cameron-Gelbach-Miller variance was negative and floored to 0.0 under TwoWayPsdPolicy::ClipZero"
                        .to_owned(),
                ));
            } else {
                verified_checks.push(check(
                    "two_way_cluster_psd",
                    CheckOutcome::Passed,
                    "raw two-way Cameron-Gelbach-Miller variance was non-negative without PSD clipping"
                        .to_owned(),
                ));
            }
        }
        InferenceVcov::Hac(spec) => {
            let detail = match (
                snap.time_periods,
                snap.resolved_hac_bandwidth,
                snap.resolved_hac_max_lag,
            ) {
                (Some(t), Some(bw), Some(max_lag)) => format!(
                    "verified regular contiguous TimeAxis with T={t} unique timestamps; HAC kernel={}, resolved bandwidth={bw:.6}, max_lag={max_lag}",
                    spec.kernel,
                ),
                (Some(t), _, _) => format!(
                    "verified regular contiguous TimeAxis with T={t} unique timestamps; HAC kernel={}",
                    spec.kernel,
                ),
                _ => format!(
                    "verified regular contiguous TimeAxis; HAC kernel={}",
                    spec.kernel
                ),
            };
            verified_checks.push(check("time_axis_regularity", CheckOutcome::Passed, detail));
        }
        InferenceVcov::DriscollKraay(spec) => {
            let detail = match (
                snap.time_periods,
                snap.resolved_hac_bandwidth,
                snap.resolved_hac_max_lag,
            ) {
                (Some(t), Some(bw), Some(max_lag)) => format!(
                    "verified regular contiguous TimeAxis with T={t} calendar periods over N={} panel rows; Driscoll-Kraay kernel={}, resolved bandwidth={bw:.6}, max_lag={max_lag}",
                    explanation.n_root, spec.kernel,
                ),
                (Some(t), _, _) => format!(
                    "verified regular contiguous TimeAxis with T={t} calendar periods over N={} panel rows; Driscoll-Kraay kernel={}",
                    explanation.n_root, spec.kernel,
                ),
                _ => format!(
                    "verified regular contiguous TimeAxis over N={} panel rows; Driscoll-Kraay kernel={}",
                    explanation.n_root, spec.kernel,
                ),
            };
            verified_checks.push(check("time_axis_regularity", CheckOutcome::Passed, detail));
        }
    }

    if snap.has_upstream_pullback {
        verified_checks.push(check(
            "upstream_stage_pullback",
            CheckOutcome::Passed,
            "propagated and deduplicated upstream stage score pullback(s) into second-stage contributions"
                .to_owned(),
        ));
    }

    if !explanation.denominator_checks.is_empty() {
        let n_total = explanation.denominator_checks.len();
        let n_unstable = explanation
            .denominator_checks
            .iter()
            .filter(|chk| !chk.stable)
            .count();
        if n_unstable == 0 {
            verified_checks.push(check(
                "denominator_stability",
                CheckOutcome::Passed,
                format!(
                    "all {n_total} deduplicated random denominator(s) satisfied |d| > z * SE(d) under {}",
                    explanation.vcov.as_str(),
                ),
            ));
        } else {
            verified_checks.push(check(
                "denominator_stability",
                CheckOutcome::Withheld,
                format!(
                    "{n_unstable}/{n_total} deduplicated random denominator(s) failed |d| > z * SE(d) under {}; SE and interval withheld",
                    explanation.vcov.as_str(),
                ),
            ));
        }
    }

    let mut unverified_assumptions = vec![
        assumption(
            "valid_first_order_influence_leaves",
            "first_order_influence",
            "Each participating leaf supplies a valid first-order signed contribution c_ij = 1{i in S_j} phi_j(Z_i) / m_j.",
        ),
        assumption(
            "predeclared_subset_selection",
            "subsample_selection",
            "Row selections are fixed or predeclared predicates with limiting sample fractions bounded away from zero (no post-selection inference).",
        ),
        assumption(
            "asymptotic_normal_adequacy",
            "asymptotic_approximation",
            "Pointwise first-order asymptotic normal approximation without finite-sample degrees-of-freedom correction is adequate for the sample size.",
        ),
    ];

    match explanation.vcov {
        InferenceVcov::Hc0 => {
            unverified_assumptions.push(assumption(
                "unit_independence",
                "cross_section_hc0",
                "Sampling units are mutually independent with finite second moments (HC0 ignores within-cluster or serial correlation).",
            ));
        }
        InferenceVcov::Cr0 => {
            unverified_assumptions.push(assumption(
                "cluster_independence_and_many_clusters",
                "cluster_cr0",
                "Clusters are mutually independent with arbitrary within-cluster dependence, many-cluster CLT holds, and no single cluster dominates.",
            ));
        }
        InferenceVcov::TwoWayCluster => {
            unverified_assumptions.push(assumption(
                "two_way_cluster_independence_and_many_clusters",
                "two_way_cluster_cgm",
                "Cluster groups are independent across both non-nested dimensions with arbitrary within-cluster dependence and many clusters along min(G1, G2).",
            ));
        }
        InferenceVcov::Hac(_) => {
            unverified_assumptions.push(assumption(
                "weak_stationarity_and_mixing_decay",
                "time_series_hac",
                "Score series is weakly stationary with summable mixing decay and adequate time length T for kernel lag weighting.",
            ));
        }
        InferenceVcov::DriscollKraay(_) => {
            unverified_assumptions.push(assumption(
                "large_t_cross_sectional_mixing",
                "panel_driscoll_kraay",
                "Large-T panel asymptotics hold with arbitrary cross-sectional dependence within calendar periods and weakly dependent serial dynamics across periods.",
            ));
        }
    }

    for chk in &snap.producer_verified_checks {
        if !verified_checks
            .iter()
            .any(|c| c.code == chk.code && c.detail == chk.detail)
        {
            verified_checks.push(chk.clone());
        }
    }
    for asm in &snap.producer_unverified_assumptions {
        if !unverified_assumptions.iter().any(|a| a.code == asm.code) {
            unverified_assumptions.push(asm.clone());
        }
    }

    EvidenceReport {
        schema_version: EVIDENCE_SCHEMA_VERSION,
        label: explanation.label.clone(),
        paradigm: EvidenceParadigm::FirstOrderAsymptotic,
        estimate: explanation.estimate,
        std_error_or_sd: snap.std_error,
        interval: snap.conf_int,
        method: MethodEvidence::FirstOrder {
            vcov: explanation.vcov,
            status: snap.status,
            n_root: explanation.n_root,
            union_support_len: explanation.union_support_len,
            excluded_root_units: snap.excluded_root_units,
            union_active_clusters: explanation.union_active_clusters,
            union_active_second_clusters: snap.union_active_second_clusters,
            union_active_intersections: snap.union_active_intersections,
            two_way_psd_clipped: snap.two_way_psd_clipped,
            time_periods: snap.time_periods,
            resolved_hac_bandwidth: snap.resolved_hac_bandwidth,
            resolved_hac_max_lag: snap.resolved_hac_max_lag,
            correction_policy: explanation.correction_policy.to_owned(),
            reference_law: explanation.reference_law.to_owned(),
            leaves: explanation.leaves.clone(),
            denominator_checks: explanation.denominator_checks.clone(),
        },
        verified_checks,
        unverified_assumptions,
        diagnostics: explanation.diagnostics.clone(),
    }
}

/// Assemble a structured [`EvidenceReport`] from a [`BootstrapEstimate`] using the exact
/// same validation and interval rules as [`BootstrapEstimate::ci`].
pub(crate) fn build_bootstrap_evidence(
    estimate: &BootstrapEstimate,
    label: impl Into<String>,
    ci_method: BootstrapCiMethod,
    confidence_level: f64,
) -> SoResult<EvidenceReport> {
    let interval = estimate.ci(ci_method, confidence_level)?;
    let plan = estimate.plan();
    let status = estimate.status();
    let raw_label = label.into();
    let label_str = if raw_label.trim().is_empty() {
        "bootstrap_estimate".to_owned()
    } else {
        raw_label
    };

    let std_error_or_sd = match status {
        BootstrapStatus::Ok => {
            let se = estimate.std_error();
            if !se.is_finite() {
                return Err(SoError::NumericalInstability(
                    "BootstrapEstimate::evidence standard error overflowed f64".to_owned(),
                ));
            }
            Some(se)
        }
        BootstrapStatus::Degenerate => Some(0.0),
        BootstrapStatus::UnstableDenominator => None,
    };

    let mut diagnostics = Vec::new();
    let mut verified_checks = Vec::with_capacity(5);
    verified_checks.push(check(
        "resampling_plan_identity",
        CheckOutcome::Passed,
        format!(
            "verified nominal ResamplingPlan (plan_units={}, n_root={}, B={}, seed={})",
            plan.n_units(),
            plan.rows().n_root(),
            plan.n_replicates(),
            plan.seed(),
        ),
    ));
    verified_checks.push(check(
        "replicate_completeness",
        CheckOutcome::Passed,
        format!(
            "{}/{} bootstrap replicates are finite and complete",
            plan.n_replicates(),
            plan.n_replicates(),
        ),
    ));

    match plan.scheme() {
        ResamplingScheme::TimeBlock(kind) => {
            verified_checks.push(check(
                "time_axis_contiguity",
                CheckOutcome::Passed,
                format!(
                    "verified strictly increasing regular TimeAxis across {} contiguous time-series observations ({kind:?})",
                    plan.n_units(),
                ),
            ));
        }
        ResamplingScheme::PanelTimeBlock(kind) => {
            verified_checks.push(check(
                "time_axis_contiguity",
                CheckOutcome::Passed,
                format!(
                    "verified regular contiguous panel TimeAxis across {} distinct calendar periods and {} frame observations ({kind:?})",
                    plan.n_time_periods().unwrap_or(0),
                    plan.n_units(),
                ),
            ));
        }
        ResamplingScheme::IidUnits | ResamplingScheme::OneWayCluster => {}
    }

    if ci_method == BootstrapCiMethod::Bca {
        match status {
            BootstrapStatus::Ok => {
                verified_checks.push(check(
                    "bca_hull_and_pole_positivity",
                    CheckOutcome::Passed,
                    "verified strict interior mid-rank 0 < p0 < 1, finite nonzero jackknife variance, and positive BCa pole margin 1 - a*(z0 + z) > 0"
                        .to_owned(),
                ));
            }
            BootstrapStatus::Degenerate => {
                verified_checks.push(check(
                    "bca_hull_and_pole_positivity",
                    CheckOutcome::Withheld,
                    "BCa interval withheld because bootstrap replicate distribution is degenerate (zero spread)"
                        .to_owned(),
                ));
            }
            BootstrapStatus::UnstableDenominator => {
                verified_checks.push(check(
                    "bca_hull_and_pole_positivity",
                    CheckOutcome::Withheld,
                    "BCa interval withheld because a paired ratio denominator straddled zero"
                        .to_owned(),
                ));
            }
        }
    }

    if status == BootstrapStatus::Degenerate {
        diagnostics.push(
            "all bootstrap replicates are identical (zero spread); confidence interval withheld"
                .to_owned(),
        );
    }

    if estimate.had_ratio() || status == BootstrapStatus::UnstableDenominator {
        match status {
            BootstrapStatus::UnstableDenominator => {
                verified_checks.push(check(
                    "denominator_sign_stability",
                    CheckOutcome::Withheld,
                    "ratio denominator replicates straddled zero (min < 0 < max); bootstrap SE and confidence interval withheld"
                        .to_owned(),
                ));
                diagnostics.push(
                    "paired bootstrap ratio denominator straddled zero; per Fieller/Gleser-Hwang unbounded-confidence theorem, scalar SE and confidence interval are withheld"
                        .to_owned(),
                );
            }
            BootstrapStatus::Ok | BootstrapStatus::Degenerate => {
                verified_checks.push(check(
                    "denominator_sign_stability",
                    CheckOutcome::Passed,
                    "paired ratio denominator preserved strict single sign across full sample and all bootstrap replicates"
                        .to_owned(),
                ));
            }
        }
    }

    let scheme_assumption = match plan.scheme() {
        ResamplingScheme::IidUnits => assumption(
            "exchangeable_iid_units",
            "iid_resampling",
            "Sampling units within the resampling frame are independent and identically distributed (exchangeable).",
        ),
        ResamplingScheme::OneWayCluster => assumption(
            "independent_clusters",
            "cluster_resampling",
            "Clusters are mutually independent macro-units with non-degenerate cluster count G and no single dominant cluster.",
        ),
        ResamplingScheme::TimeBlock(_) => assumption(
            "stationary_weakly_dependent_blocks",
            "time_block_resampling",
            "Series is weakly stationary with mixing decay compatible with the chosen block length.",
        ),
        ResamplingScheme::PanelTimeBlock(_) => assumption(
            "stationary_panel_calendar_blocks",
            "panel_time_block_resampling",
            "Cross-sectional panel blocks are weakly stationary along calendar time with mixing decay compatible with the chosen block length.",
        ),
    };
    let unverified_assumptions = vec![
        scheme_assumption,
        assumption(
            "bootstrap_consistency_and_smoothness",
            "bootstrap_approximation",
            "Target estimator is bootstrap-consistent (e.g., Hadamard differentiable) and replicate count B is adequate for the requested interval method.",
        ),
    ];

    let (replicate_skewness, bca_z0, bca_acceleration) = if status == BootstrapStatus::Ok {
        let skew = sample_skewness_unit_scaled(estimate.replicates());
        let (z0, acc) = estimate.bca_diagnostics();
        (skew, z0, acc)
    } else {
        (None, None, None)
    };
    let (ci_bowley_asymmetry, ci_arm_ratio) = ci_asymmetry_metrics(estimate.estimate(), interval);

    Ok(EvidenceReport {
        schema_version: EVIDENCE_SCHEMA_VERSION,
        label: label_str,
        paradigm: EvidenceParadigm::ResamplingBootstrap,
        estimate: estimate.estimate(),
        std_error_or_sd,
        interval,
        method: MethodEvidence::Bootstrap {
            scheme: plan.scheme(),
            ci_method,
            status,
            n_root: plan.rows().n_root(),
            plan_units: plan.n_units(),
            active_clusters: plan.n_clusters(),
            n_replicates: plan.n_replicates(),
            seed: plan.seed(),
            has_jackknife_acceleration: estimate.has_jackknife(),
            replicate_skewness,
            bca_z0,
            bca_acceleration,
            ci_bowley_asymmetry,
            ci_arm_ratio,
        },
        verified_checks,
        unverified_assumptions,
        diagnostics,
    })
}

/// Assemble a structured [`EvidenceReport`] from a [`PosteriorEstimate`] preserving 2D
/// `(n_chains, n_draws)` chain diagnostics and strict JSON finiteness.
pub(crate) fn build_posterior_evidence(
    estimate: &PosteriorEstimate,
    interval_kind: PosteriorIntervalKind,
    prob: f64,
) -> SoResult<EvidenceReport> {
    let interval = estimate.credible_interval(interval_kind, prob)?;
    let plan = estimate.plan();
    let status = estimate.status();
    let n_chains = plan.n_chains();
    let n_draws = plan.n_draws();
    let total_draws = plan.total_draws();
    let total_divergences = plan.total_divergences();

    let mut diagnostics = Vec::new();
    let (point_summary, std_error_or_sd) = match status {
        PosteriorStatus::Ok => {
            let sd = estimate.sd();
            if !sd.is_finite() {
                return Err(SoError::NumericalInstability(
                    "PosteriorEstimate::evidence posterior SD overflowed f64".to_owned(),
                ));
            }
            (estimate.mean(), Some(sd))
        }
        PosteriorStatus::Degenerate => {
            diagnostics.push(
                "all posterior draws are identical (zero spread); credible interval withheld"
                    .to_owned(),
            );
            (estimate.mean(), Some(0.0))
        }
        PosteriorStatus::UnstableDenominator => {
            diagnostics.push(
                "posterior ratio denominator straddled zero (Cauchy-like tails with undefined expectation/variance); point estimate reports posterior median while SD, MCSE, and credible interval are withheld"
                    .to_owned(),
            );
            (estimate.median(), None)
        }
    };

    let (r_hat_opt, ess_bulk_opt, ess_tail_opt, rhat_is_infinite) = if n_draws >= 4 {
        let rh = estimate.r_hat()?;
        let eb = estimate.ess_bulk()?;
        let et = estimate.ess_tail()?;
        if rh.is_finite() {
            (Some(rh), Some(eb), Some(et), false)
        } else {
            diagnostics.push(
                "split R-hat is infinite (zero within-chain variance with nonzero between-chain dispersion); chains are stuck at distinct constant values"
                    .to_owned(),
            );
            (None, Some(eb), Some(et), true)
        }
    } else {
        diagnostics.push(format!(
            "n_draws_per_chain={n_draws} < 4: split R-hat, Bulk-ESS, and Tail-ESS withheld"
        ));
        (None, None, None, false)
    };

    let mut verified_checks = Vec::with_capacity(6);
    verified_checks.push(check(
        "posterior_plan_identity",
        CheckOutcome::Passed,
        format!(
            "verified nominal PosteriorDrawPlan (sampler={}, chains={n_chains}, draws_per_chain={n_draws}, total_draws={total_draws}, warmup={}, thin={})",
            plan.sampler_name(),
            plan.n_warmup(),
            plan.thin(),
        ),
    ));
    verified_checks.push(check(
        "finite_chain_matrix_geometry",
        CheckOutcome::Passed,
        format!("verified rectangular ({n_chains} x {n_draws}) finite contiguous draw matrix"),
    ));

    if total_divergences == 0 {
        verified_checks.push(check(
            "mcmc_divergences",
            CheckOutcome::Passed,
            "0 post-warmup divergent transitions recorded in originating sampling run".to_owned(),
        ));
    } else {
        verified_checks.push(check(
            "mcmc_divergences",
            CheckOutcome::Warning,
            format!(
                "originating sampling run recorded {total_divergences} post-warmup divergent transition(s)"
            ),
        ));
        diagnostics.push(format!(
            "{total_divergences} post-warmup divergent transition(s) recorded in originating MCMC run; inspect step size / funnel geometry"
        ));
    }

    if n_chains >= 2 {
        verified_checks.push(check(
            "mcmc_chain_count",
            CheckOutcome::Passed,
            format!("{n_chains} independent chains available for cross-chain convergence checks"),
        ));
    } else {
        verified_checks.push(check(
            "mcmc_chain_count",
            CheckOutcome::Warning,
            "single-chain posterior (n_chains=1); cross-chain non-convergence across separated modes cannot be detected"
                .to_owned(),
        ));
        diagnostics.push(
            "single-chain posterior (n_chains = 1) cannot detect between-chain non-convergence; run >= 2 chains"
                .to_owned(),
        );
    }

    let ess_floor = 100.0 * (n_chains as f64);
    if n_draws < 4 {
        verified_checks.push(check(
            "mcmc_rhat_and_ess",
            CheckOutcome::Withheld,
            format!("n_draws_per_chain={n_draws} < 4; split R-hat and ESS require at least 4 draws per chain"),
        ));
    } else if rhat_is_infinite {
        verified_checks.push(check(
            "mcmc_rhat_and_ess",
            CheckOutcome::Warning,
            format!(
                "split R-hat is infinite (chains stuck at distinct constants); Bulk-ESS={:.1}, Tail-ESS={:.1}",
                ess_bulk_opt.unwrap_or(0.0),
                ess_tail_opt.unwrap_or(0.0),
            ),
        ));
    } else if status == PosteriorStatus::Degenerate {
        verified_checks.push(check(
            "mcmc_rhat_and_ess",
            CheckOutcome::Warning,
            "all posterior draws are identical; convergence diagnostics are trivially degenerate"
                .to_owned(),
        ));
    } else if let (Some(rh), Some(eb), Some(et)) = (r_hat_opt, ess_bulk_opt, ess_tail_opt) {
        if rh > 1.01 || eb < ess_floor || et < ess_floor {
            verified_checks.push(check(
                "mcmc_rhat_and_ess",
                CheckOutcome::Warning,
                format!(
                    "convergence threshold exceeded: split R-hat={rh:.4} (limit <= 1.01), Bulk-ESS={eb:.1}, Tail-ESS={et:.1} (recommended >= {ess_floor:.0})"
                ),
            ));
            diagnostics.push(format!(
                "MCMC convergence warning: R-hat={rh:.4}, Bulk-ESS={eb:.1}, Tail-ESS={et:.1} (thresholds: R-hat <= 1.01, ESS >= {ess_floor:.0})"
            ));
        } else {
            verified_checks.push(check(
                "mcmc_rhat_and_ess",
                CheckOutcome::Passed,
                format!(
                    "split R-hat={rh:.4} <= 1.01, Bulk-ESS={eb:.1} >= {ess_floor:.0}, Tail-ESS={et:.1} >= {ess_floor:.0}"
                ),
            ));
        }
    }

    if estimate.had_ratio() || status == PosteriorStatus::UnstableDenominator {
        match status {
            PosteriorStatus::UnstableDenominator => {
                verified_checks.push(check(
                    "denominator_sign_stability",
                    CheckOutcome::Withheld,
                    "posterior ratio denominator straddled zero (min < 0 < max); SD, MCSE, and credible interval withheld"
                        .to_owned(),
                ));
            }
            PosteriorStatus::Ok | PosteriorStatus::Degenerate => {
                verified_checks.push(check(
                    "denominator_sign_stability",
                    CheckOutcome::Passed,
                    "posterior ratio denominator preserved strict single sign across all chains and draws"
                        .to_owned(),
                ));
            }
        }
    }

    let mut unverified_assumptions = vec![
        assumption(
            "likelihood_and_prior_specification",
            "bayesian_model",
            "Joint likelihood and prior accurately reflect the data-generating process and parameter domain.",
        ),
        assumption(
            "markov_chain_geometric_ergodicity",
            "mcmc_sampling",
            "Markov chains are geometrically ergodic with finite posterior moments and have explored all high-mass posterior regions.",
        ),
    ];
    if interval_kind == PosteriorIntervalKind::ShortestHpd {
        unverified_assumptions.push(assumption(
            "connected_unimodal_hpd_region",
            "credible_interval",
            "Contiguous Chen-Shao shortest HPD interval assumes the highest posterior density region is a single connected interval.",
        ));
    }

    let draw_skewness = if status == PosteriorStatus::Ok {
        sample_skewness_unit_scaled(estimate.draws_flat())
    } else {
        None
    };
    let (ci_bowley_asymmetry, ci_arm_ratio) = ci_asymmetry_metrics(point_summary, interval);

    Ok(EvidenceReport {
        schema_version: EVIDENCE_SCHEMA_VERSION,
        label: estimate.label().to_owned(),
        paradigm: EvidenceParadigm::BayesianPosterior,
        estimate: point_summary,
        std_error_or_sd,
        interval,
        method: MethodEvidence::Posterior {
            interval_kind,
            status,
            sampler_name: plan.sampler_name().to_owned(),
            n_chains,
            n_draws_per_chain: n_draws,
            n_warmup: plan.n_warmup(),
            total_draws,
            total_divergences,
            r_hat: r_hat_opt,
            ess_bulk: ess_bulk_opt,
            ess_tail: ess_tail_opt,
            draw_skewness,
            ci_bowley_asymmetry,
            ci_arm_ratio,
        },
        verified_checks,
        unverified_assumptions,
        diagnostics,
    })
}

// ============================================================================
// Multi-Design & Cross-Paradigm Discrepancy Comparison (Schema v2)
// ============================================================================

/// Single evaluated inference design entry inside [`InferenceComparison`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesignDiscrepancyEntry {
    /// Descriptive design identifier (e.g. `"HC0"`, `"CR0"`, `"TwoWayCluster"`, `"Bootstrap(bca)"`).
    pub design_label: String,
    /// Inference paradigm for this entry.
    pub paradigm: EvidenceParadigm,
    /// Point estimate (or posterior summary).
    pub estimate: f64,
    /// Standard error or posterior SD (`None` when withheld).
    pub std_error_or_sd: Option<f64>,
    /// Confidence or credible interval (`None` when withheld).
    pub interval: Option<ConfInt>,
    /// Whether `interval` strictly excludes `null` (`None` when interval is withheld).
    pub excludes_null: Option<bool>,
    /// Ratio $\mathrm{SE}_d / \mathrm{SE}_{\text{base}}$ relative to the baseline design.
    pub se_inflation_ratio: Option<f64>,
    /// Variance design effect $(\mathrm{SE}_d / \mathrm{SE}_{\text{base}})^2$.
    pub variance_design_effect: Option<f64>,
    /// Interval width ratio $(U_d - L_d) / (U_{\text{base}} - L_{\text{base}})$.
    pub ci_width_ratio: Option<f64>,
    /// Interval Intersection-over-Union (IoU) against the baseline interval in `[0, 1]`.
    pub ci_iou_vs_baseline: Option<f64>,
    /// Standardized point-summary shift $|\hat{\theta}_d - \hat{\theta}_{\text{base}}| / \mathrm{SE}_{\text{base}}$.
    pub standardized_center_shift: Option<f64>,
    /// Bowley interval asymmetry $(U + L - 2\hat{\theta}) / (U - L) \in [-1, 1]$.
    pub ci_bowley_asymmetry: Option<f64>,
    /// Interval arm ratio $(U - \hat{\theta}) / (\hat{\theta} - L)$ when strictly interior.
    pub ci_arm_ratio: Option<f64>,
    /// Sample skewness of bootstrap replicates or posterior draws (when applicable).
    pub skewness: Option<f64>,
    /// Full underlying single-design [`EvidenceReport`] (`schema_version == 1`).
    pub report: EvidenceReport,
}

/// Multi-design and cross-paradigm inference comparison report (`COMPARISON_SCHEMA_VERSION = 2`).
///
/// Compares two or more variance designs (and optionally paired bootstrap and/or Bayesian
/// posterior reports) for the same estimand, quantifying SE inflation, interval overlap,
/// asymmetry, and decision/status discordance without exposing raw data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceComparison {
    /// Frozen comparison schema version ([`COMPARISON_SCHEMA_VERSION`] `= 2`).
    pub schema_version: u32,
    /// Descriptive label of the target estimand.
    pub label: String,
    /// Design label of `entries[0]` used as the discrepancy baseline.
    pub baseline_design: String,
    /// Two-sided significance level $\alpha \in (0, 1)$ used for intervals and null exclusion.
    pub alpha: f64,
    /// Hypothesized scalar null $h_0$ used to check decision discordance.
    pub null: f64,
    /// Maximum finite SE inflation ratio $\max_d (\mathrm{SE}_d / \mathrm{SE}_{\text{base}})$.
    pub max_se_inflation_ratio: Option<f64>,
    /// Minimum finite SE inflation ratio $\min_d (\mathrm{SE}_d / \mathrm{SE}_{\text{base}})$.
    pub min_se_inflation_ratio: Option<f64>,
    /// Minimum interval IoU relative to baseline across all designs with intervals.
    pub min_ci_iou: Option<f64>,
    /// Maximum absolute Bowley CI asymmetry across all designs with intervals.
    pub max_abs_ci_asymmetry: Option<f64>,
    /// `true` iff at least one design's interval excludes `null` and another contains `null`.
    pub rejection_discordance: bool,
    /// `true` iff designs disagree on whether inference is regular vs degenerate/withheld.
    pub status_discordance: bool,
    /// Ordered evaluated design entries (`entries[0]` is baseline).
    pub entries: Vec<DesignDiscrepancyEntry>,
    /// Automated discrepancy checks (`cluster_or_serial_se_inflation`,
    /// `inference_decision_discordance`, `denominator_stability_across_designs`,
    /// `skewness_or_asymmetry_departure`).
    pub verified_checks: Vec<VerifiedCheck>,
    /// Actionable cross-design diagnostic notes.
    pub diagnostics: Vec<String>,
}

fn first_order_design_label(req: &InferenceRequest) -> String {
    match req.vcov {
        InferenceVcov::Hc0 => "HC0".to_owned(),
        InferenceVcov::Cr0 => "CR0".to_owned(),
        InferenceVcov::TwoWayCluster => "TwoWayCluster".to_owned(),
        InferenceVcov::Hac(spec) => format!("HAC({})", spec.kernel),
        InferenceVcov::DriscollKraay(spec) => format!("Driscoll-Kraay({})", spec.kernel),
    }
}

fn report_is_regular(report: &EvidenceReport) -> bool {
    match &report.method {
        MethodEvidence::FirstOrder { status, .. } => *status == InferenceStatus::Ok,
        MethodEvidence::Bootstrap { status, .. } => *status == BootstrapStatus::Ok,
        MethodEvidence::Posterior { status, .. } => *status == PosteriorStatus::Ok,
    }
}

fn report_is_unstable_denominator(report: &EvidenceReport) -> bool {
    match &report.method {
        MethodEvidence::FirstOrder { status, .. } => {
            *status == InferenceStatus::UnstableDenominator
        }
        MethodEvidence::Bootstrap { status, .. } => *status == BootstrapStatus::UnstableDenominator,
        MethodEvidence::Posterior { status, .. } => *status == PosteriorStatus::UnstableDenominator,
    }
}

fn report_skewness_and_z0(report: &EvidenceReport) -> (Option<f64>, Option<f64>) {
    match &report.method {
        MethodEvidence::FirstOrder { .. } => (None, None),
        MethodEvidence::Bootstrap {
            replicate_skewness,
            bca_z0,
            ..
        } => (*replicate_skewness, *bca_z0),
        MethodEvidence::Posterior { draw_skewness, .. } => (*draw_skewness, None),
    }
}

/// Compare inference for `estimate` across multiple first-order variance designs (`requests`)
/// and optional paired `bootstrap` and/or Bayesian `posterior` estimates.
///
/// Requires at least 2 total evaluated designs (`requests.len() + bootstrap + posterior >= 2`).
/// Baseline is `entries[0]`; `alpha` and `null` are taken from `requests[0]` when `requests`
/// is non-empty (or default `alpha = 0.05`, `null = 0.0` otherwise).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if fewer than 2 total designs are provided, or
/// propagates any validation/design/numerical error from [`Estimate::explain`],
/// [`BootstrapEstimate::evidence`], or [`PosteriorEstimate::evidence`].
pub fn compare_inference(
    estimate: &Estimate,
    requests: &[InferenceRequest],
    bootstrap: Option<(&BootstrapEstimate, BootstrapCiMethod)>,
    posterior: Option<(&PosteriorEstimate, PosteriorIntervalKind)>,
) -> SoResult<InferenceComparison> {
    let total_designs =
        requests.len() + usize::from(bootstrap.is_some()) + usize::from(posterior.is_some());
    if total_designs < 2 {
        return Err(SoError::InvalidInput(format!(
            "compare_inference requires at least 2 inference designs to compare, got {total_designs}"
        )));
    }

    let (alpha, null) = if let Some(first) = requests.first() {
        (first.alpha, first.null)
    } else {
        (0.05, 0.0)
    };
    let raw_level = 1.0 - alpha;
    let level = if raw_level < 1.0 {
        raw_level
    } else {
        1.0_f64.next_down()
    };

    let mut raw_reports: Vec<(String, EvidenceReport)> = Vec::with_capacity(total_designs);
    for req in requests {
        let rep = estimate.evidence(req)?;
        raw_reports.push((first_order_design_label(req), rep));
    }
    if let Some((boot, ci_method)) = bootstrap {
        let rep = boot.evidence(estimate.label(), ci_method, level)?;
        raw_reports.push((format!("Bootstrap({ci_method:?})"), rep));
    }
    if let Some((post, interval_kind)) = posterior {
        let rep = post.evidence(interval_kind, level)?;
        raw_reports.push((format!("Posterior({interval_kind:?})"), rep));
    }

    let baseline_design = raw_reports[0].0.clone();
    let base_est = raw_reports[0].1.estimate;
    let base_se = raw_reports[0].1.std_error_or_sd;
    let base_ci = raw_reports[0].1.interval;

    let mut entries = Vec::with_capacity(raw_reports.len());
    let mut max_se_ratio: Option<f64> = None;
    let mut min_se_ratio: Option<f64> = None;
    let mut min_iou: Option<f64> = None;
    let mut max_abs_asym: Option<f64> = None;
    let mut any_excludes = false;
    let mut any_includes = false;
    let mut any_regular = false;
    let mut any_non_regular = false;
    let mut any_unstable_denom = false;
    let mut any_skew_or_asym_warning = false;

    for (design_label, report) in raw_reports {
        if report_is_regular(&report) {
            any_regular = true;
        } else {
            any_non_regular = true;
        }
        if report_is_unstable_denominator(&report) {
            any_unstable_denom = true;
        }

        let excludes_null = report.interval.map(|ci| {
            let excl = !(ci.lower <= null && null <= ci.upper);
            if excl {
                any_excludes = true;
            } else {
                any_includes = true;
            }
            excl
        });

        let se_inflation_ratio = match (report.std_error_or_sd, base_se) {
            (Some(se_d), Some(se_b)) if se_b > 0.0 && se_d >= 0.0 => {
                let r = se_d / se_b;
                r.is_finite().then_some(r)
            }
            _ => None,
        };
        if let Some(r) = se_inflation_ratio {
            max_se_ratio = Some(max_se_ratio.map_or(r, |cur| cur.max(r)));
            min_se_ratio = Some(min_se_ratio.map_or(r, |cur| cur.min(r)));
        }
        let variance_design_effect = se_inflation_ratio.map(|r| r * r).filter(|v| v.is_finite());

        let ci_width_ratio = match (report.interval, base_ci) {
            (Some(ci_d), Some(ci_b)) => {
                let wd = ci_d.width();
                let wb = ci_b.width();
                if wb > 0.0 && wd >= 0.0 {
                    let r = wd / wb;
                    r.is_finite().then_some(r)
                } else {
                    None
                }
            }
            _ => None,
        };

        let ci_iou_vs_baseline = match (report.interval, base_ci) {
            (Some(ci_d), Some(ci_b)) => {
                let inter = (ci_d.upper.min(ci_b.upper) - ci_d.lower.max(ci_b.lower)).max(0.0);
                let union = ci_d.upper.max(ci_b.upper) - ci_d.lower.min(ci_b.lower);
                let iou = if union > 0.0 {
                    (inter / union).clamp(0.0, 1.0)
                } else if (ci_d.lower - ci_b.lower).abs() == 0.0 {
                    1.0
                } else {
                    0.0
                };
                iou.is_finite().then_some(iou)
            }
            _ => None,
        };
        if let Some(iou) = ci_iou_vs_baseline {
            min_iou = Some(min_iou.map_or(iou, |cur| cur.min(iou)));
        }

        let standardized_center_shift = match base_se {
            Some(se_b) if se_b > 0.0 => {
                let s = (report.estimate - base_est).abs() / se_b;
                s.is_finite().then_some(s)
            }
            _ => None,
        };

        let (ci_bowley_asymmetry, ci_arm_ratio) =
            ci_asymmetry_metrics(report.estimate, report.interval);
        if let Some(asym) = ci_bowley_asymmetry {
            let a = asym.abs();
            max_abs_asym = Some(max_abs_asym.map_or(a, |cur| cur.max(a)));
            if a > 0.20 {
                any_skew_or_asym_warning = true;
            }
        }

        let (skewness, bca_z0) = report_skewness_and_z0(&report);
        if let Some(sk) = skewness
            && sk.abs() > 0.5
        {
            any_skew_or_asym_warning = true;
        }
        if let Some(z0) = bca_z0
            && z0.abs() > 0.25
        {
            any_skew_or_asym_warning = true;
        }

        entries.push(DesignDiscrepancyEntry {
            design_label,
            paradigm: report.paradigm,
            estimate: report.estimate,
            std_error_or_sd: report.std_error_or_sd,
            interval: report.interval,
            excludes_null,
            se_inflation_ratio,
            variance_design_effect,
            ci_width_ratio,
            ci_iou_vs_baseline,
            standardized_center_shift,
            ci_bowley_asymmetry,
            ci_arm_ratio,
            skewness,
            report,
        });
    }

    let rejection_discordance = any_excludes && any_includes;
    let status_discordance = any_regular && any_non_regular;

    let mut verified_checks = Vec::with_capacity(4);
    let mut diagnostics = Vec::new();

    // 1. SE inflation / deflation check
    let se_flagged =
        max_se_ratio.is_some_and(|r| r >= 1.5) || min_se_ratio.is_some_and(|r| r <= 0.5);
    if se_flagged {
        let msg = format!(
            "substantial SE ratio departure across variance designs relative to `{baseline_design}` (min_ratio={:?}, max_ratio={:?})",
            min_se_ratio, max_se_ratio
        );
        verified_checks.push(check(
            "cluster_or_serial_se_inflation",
            CheckOutcome::Warning,
            msg.clone(),
        ));
        diagnostics.push(msg);
    } else {
        verified_checks.push(check(
            "cluster_or_serial_se_inflation",
            CheckOutcome::Passed,
            format!(
                "SE ratios across designs remain within [0.5, 1.5] of baseline `{baseline_design}` (min_ratio={:?}, max_ratio={:?})",
                min_se_ratio, max_se_ratio
            ),
        ));
    }

    // 2. Decision discordance check
    if rejection_discordance {
        let msg = format!(
            "inference decision discordance at null={null}, alpha={alpha}: some designs exclude the null while others contain it"
        );
        verified_checks.push(check(
            "inference_decision_discordance",
            CheckOutcome::Warning,
            msg.clone(),
        ));
        diagnostics.push(msg);
    } else {
        verified_checks.push(check(
            "inference_decision_discordance",
            CheckOutcome::Passed,
            format!(
                "all designs with regular intervals agree on null exclusion at null={null}, alpha={alpha}"
            ),
        ));
    }

    // 3. Denominator / regularity status stability across designs
    if status_discordance {
        let outcome = if any_unstable_denom {
            CheckOutcome::Withheld
        } else {
            CheckOutcome::Warning
        };
        let msg = "status discordance across designs: inference is regular under some designs but withheld/degenerate under others".to_owned();
        verified_checks.push(check(
            "denominator_stability_across_designs",
            outcome,
            msg.clone(),
        ));
        diagnostics.push(msg);
    } else {
        verified_checks.push(check(
            "denominator_stability_across_designs",
            CheckOutcome::Passed,
            "all compared designs agree on regularity / denominator stability status".to_owned(),
        ));
    }

    // 4. Skewness / interval asymmetry departure check
    if any_skew_or_asym_warning {
        let msg = format!(
            "skewness or interval asymmetry departure detected (max_abs_ci_asymmetry={:?}); normal approximation may be asymmetric",
            max_abs_asym
        );
        verified_checks.push(check(
            "skewness_or_asymmetry_departure",
            CheckOutcome::Warning,
            msg.clone(),
        ));
        diagnostics.push(msg);
    } else {
        verified_checks.push(check(
            "skewness_or_asymmetry_departure",
            CheckOutcome::Passed,
            "no material replicate/draw skewness or interval asymmetry detected across designs"
                .to_owned(),
        ));
    }

    Ok(InferenceComparison {
        schema_version: COMPARISON_SCHEMA_VERSION,
        label: estimate.label().to_owned(),
        baseline_design,
        alpha,
        null,
        max_se_inflation_ratio: max_se_ratio,
        min_se_inflation_ratio: min_se_ratio,
        min_ci_iou: min_iou,
        max_abs_ci_asymmetry: max_abs_asym,
        rejection_discordance,
        status_discordance,
        entries,
        verified_checks,
        diagnostics,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::{HacSpec, InferenceRequest, PosteriorDrawPlan, ResamplingPlan, Sample};
    use so_core::HacKernel;

    fn assert_f64_ulp(actual: f64, expected: f64, ctx: &str) {
        let tol = 4.0 * f64::EPSILON * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tol,
            "{ctx}: actual={actual:?} vs expected={expected:?} (tol={tol:e})"
        );
    }

    fn assert_opt_f64_ulp(actual: Option<f64>, expected: Option<f64>, ctx: &str) {
        match (actual, expected) {
            (Some(a), Some(e)) => assert_f64_ulp(a, e, ctx),
            (None, None) => {}
            _ => panic!("{ctx}: option mismatch {actual:?} vs {expected:?}"),
        }
    }

    fn assert_strict_epistemic_and_json_contract(report: &EvidenceReport) {
        assert_eq!(report.schema_version, EVIDENCE_SCHEMA_VERSION);
        let check_codes: HashSet<&str> = report
            .verified_checks
            .iter()
            .map(|c| c.code.as_str())
            .collect();
        let assump_codes: HashSet<&str> = report
            .unverified_assumptions
            .iter()
            .map(|a| a.code.as_str())
            .collect();
        assert!(!check_codes.is_empty());
        assert!(!assump_codes.is_empty());
        assert!(
            check_codes.is_disjoint(&assump_codes),
            "verified_checks and unverified_assumptions codes must be disjoint"
        );

        let json = serde_json::to_string(report).unwrap();
        let parsed: EvidenceReport = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.schema_version, report.schema_version);
        assert_eq!(parsed.label, report.label);
        assert_eq!(parsed.paradigm, report.paradigm);
        assert_f64_ulp(parsed.estimate, report.estimate, "estimate");
        assert_opt_f64_ulp(
            parsed.std_error_or_sd,
            report.std_error_or_sd,
            "std_error_or_sd",
        );
        match (parsed.interval, report.interval) {
            (Some(a), Some(e)) => {
                assert_f64_ulp(a.lower, e.lower, "interval.lower");
                assert_f64_ulp(a.upper, e.upper, "interval.upper");
                assert_f64_ulp(a.level, e.level, "interval.level");
            }
            (None, None) => {}
            _ => panic!("interval presence mismatch"),
        }
        assert_eq!(parsed.verified_checks, report.verified_checks);
        assert_eq!(parsed.unverified_assumptions, report.unverified_assumptions);
        assert_eq!(parsed.diagnostics, report.diagnostics);

        match (&parsed.method, &report.method) {
            (
                MethodEvidence::FirstOrder {
                    vcov: v1,
                    status: s1,
                    n_root: nr1,
                    union_support_len: u1,
                    excluded_root_units: ex1,
                    union_active_clusters: c1,
                    union_active_second_clusters: c2_1,
                    union_active_intersections: ci_1,
                    two_way_psd_clipped: cl_1,
                    time_periods: t1,
                    resolved_hac_bandwidth: bw1,
                    resolved_hac_max_lag: ml1,
                    correction_policy: cp1,
                    reference_law: rl1,
                    leaves: l1,
                    denominator_checks: d1,
                },
                MethodEvidence::FirstOrder {
                    vcov: v2,
                    status: s2,
                    n_root: nr2,
                    union_support_len: u2,
                    excluded_root_units: ex2,
                    union_active_clusters: c2,
                    union_active_second_clusters: c2_2,
                    union_active_intersections: ci_2,
                    two_way_psd_clipped: cl_2,
                    time_periods: t2,
                    resolved_hac_bandwidth: bw2,
                    resolved_hac_max_lag: ml2,
                    correction_policy: cp2,
                    reference_law: rl2,
                    leaves: l2,
                    denominator_checks: d2,
                },
            ) => {
                assert_eq!(v1, v2);
                assert_eq!(s1, s2);
                assert_eq!(nr1, nr2);
                assert_eq!(u1, u2);
                assert_eq!(ex1, ex2);
                assert_eq!(c1, c2);
                assert_eq!(c2_1, c2_2);
                assert_eq!(ci_1, ci_2);
                assert_eq!(cl_1, cl_2);
                assert_eq!(t1, t2);
                assert_opt_f64_ulp(*bw1, *bw2, "resolved_hac_bandwidth");
                assert_eq!(ml1, ml2);
                assert_eq!(cp1, cp2);
                assert_eq!(rl1, rl2);
                assert_eq!(l1.len(), l2.len());
                assert_eq!(d1.len(), d2.len());
                for (a, e) in d1.iter().zip(d2.iter()) {
                    assert_eq!(a.label, e.label);
                    assert_eq!(a.stable, e.stable);
                    assert_f64_ulp(a.value, e.value, "denom.value");
                    assert_f64_ulp(a.std_error, e.std_error, "denom.std_error");
                    assert_f64_ulp(a.threshold, e.threshold, "denom.threshold");
                }
            }
            (
                MethodEvidence::Bootstrap {
                    scheme: sc1,
                    ci_method: cm1,
                    status: st1,
                    n_root: nr1,
                    plan_units: pu1,
                    active_clusters: ac1,
                    n_replicates: rep1,
                    seed: sd1,
                    has_jackknife_acceleration: hj1,
                    replicate_skewness: sk1,
                    bca_z0: z1,
                    bca_acceleration: acc1,
                    ci_bowley_asymmetry: ba1,
                    ci_arm_ratio: ar1,
                },
                MethodEvidence::Bootstrap {
                    scheme: sc2,
                    ci_method: cm2,
                    status: st2,
                    n_root: nr2,
                    plan_units: pu2,
                    active_clusters: ac2,
                    n_replicates: rep2,
                    seed: sd2,
                    has_jackknife_acceleration: hj2,
                    replicate_skewness: sk2,
                    bca_z0: z2,
                    bca_acceleration: acc2,
                    ci_bowley_asymmetry: ba2,
                    ci_arm_ratio: ar2,
                },
            ) => {
                assert_eq!(sc1, sc2);
                assert_eq!(cm1, cm2);
                assert_eq!(st1, st2);
                assert_eq!(nr1, nr2);
                assert_eq!(pu1, pu2);
                assert_eq!(ac1, ac2);
                assert_eq!(rep1, rep2);
                assert_eq!(sd1, sd2);
                assert_eq!(hj1, hj2);
                assert_opt_f64_ulp(*sk1, *sk2, "replicate_skewness");
                assert_opt_f64_ulp(*z1, *z2, "bca_z0");
                assert_opt_f64_ulp(*acc1, *acc2, "bca_acceleration");
                assert_opt_f64_ulp(*ba1, *ba2, "ci_bowley_asymmetry");
                assert_opt_f64_ulp(*ar1, *ar2, "ci_arm_ratio");
            }
            (
                MethodEvidence::Posterior {
                    interval_kind: ik1,
                    status: s1,
                    sampler_name: sn1,
                    n_chains: nc1,
                    n_draws_per_chain: nd1,
                    n_warmup: nw1,
                    total_draws: td1,
                    total_divergences: div1,
                    r_hat: rh1,
                    ess_bulk: eb1,
                    ess_tail: et1,
                    draw_skewness: sk1,
                    ci_bowley_asymmetry: ba1,
                    ci_arm_ratio: ar1,
                },
                MethodEvidence::Posterior {
                    interval_kind: ik2,
                    status: s2,
                    sampler_name: sn2,
                    n_chains: nc2,
                    n_draws_per_chain: nd2,
                    n_warmup: nw2,
                    total_draws: td2,
                    total_divergences: div2,
                    r_hat: rh2,
                    ess_bulk: eb2,
                    ess_tail: et2,
                    draw_skewness: sk2,
                    ci_bowley_asymmetry: ba2,
                    ci_arm_ratio: ar2,
                },
            ) => {
                assert_eq!(ik1, ik2);
                assert_eq!(s1, s2);
                assert_eq!(sn1, sn2);
                assert_eq!(nc1, nc2);
                assert_eq!(nd1, nd2);
                assert_eq!(nw1, nw2);
                assert_eq!(td1, td2);
                assert_eq!(div1, div2);
                assert_opt_f64_ulp(*rh1, *rh2, "r_hat");
                assert_opt_f64_ulp(*eb1, *eb2, "ess_bulk");
                assert_opt_f64_ulp(*et1, *et2, "ess_tail");
                assert_opt_f64_ulp(*sk1, *sk2, "draw_skewness");
                assert_opt_f64_ulp(*ba1, *ba2, "ci_bowley_asymmetry");
                assert_opt_f64_ulp(*ar1, *ar2, "ci_arm_ratio");
            }
            _ => panic!("method variant mismatch across JSON round-trip"),
        }

        let raw: serde_json::Value = serde_json::from_str(&json).unwrap();
        let obj = raw.as_object().unwrap();
        assert!(!obj.contains_key("unit_ids"));
        assert!(!obj.contains_key("contributions"));
        assert!(!obj.contains_key("draws"));
        assert!(!obj.contains_key("replicates"));
    }

    #[test]
    fn evidence_report_round_trips_across_all_three_paradigms() {
        let ids: Vec<i64> = (0..20).collect();
        let ts: Vec<i64> = (0..20).map(|t| t * 7).collect();
        let clusters: Vec<i64> = (0..20).map(|i| i / 4).collect();
        let sample = Sample::new(&ids, Some(&clusters))
            .unwrap()
            .with_time_axis(&ts)
            .unwrap();
        let rows = sample.rows();

        // 1. First-order asymptotic (HAC + HC0 + CR0 + DK)
        let c1: Vec<f64> = (0..20).map(|i| (((i % 5) as f64) - 2.0) / 20.0).collect();
        let c2: Vec<f64> = (0..20).map(|i| (((i % 4) as f64) - 1.5) / 40.0).collect();
        let e1 = crate::Estimate::from_contributions(&rows, 4.0, &c1, "num").unwrap();
        let e2 = crate::Estimate::from_contributions(&rows, 2.0, &c2, "den").unwrap();
        let ratio = e1.try_div(&e2).unwrap();

        for vcov in [
            InferenceVcov::Hc0,
            InferenceVcov::Cr0,
            InferenceVcov::Hac(HacSpec::newey_west(3)),
            InferenceVcov::Hac(HacSpec::with_bandwidth(HacKernel::QuadraticSpectral, 2.5)),
            InferenceVcov::DriscollKraay(HacSpec::newey_west_auto()),
        ] {
            let req = InferenceRequest::new(vcov);
            let rep_direct = ratio.evidence(&req).unwrap();
            let rep_via_explain = ratio.explain(&req).unwrap().to_evidence_report();
            assert_eq!(rep_direct, rep_via_explain);
            assert_eq!(rep_direct.paradigm, EvidenceParadigm::FirstOrderAsymptotic);
            assert_strict_epistemic_and_json_contract(&rep_direct);
        }

        // 2. Bootstrap (OneWayCluster + BCa)
        let plan_bs = ResamplingPlan::one_way_cluster(&rows, 40, 123).unwrap();
        let reps: Vec<f64> = (0..40).map(|b| 2.0 + 0.05 * ((b as f64) - 19.5)).collect();
        let jack: Vec<f64> = vec![1.98, 2.03, 1.99, 2.01, 1.99];
        let bs = BootstrapEstimate::from_replicates(plan_bs, 2.0, reps, Some(jack)).unwrap();
        let rep_bs = bs
            .evidence("boot_param", BootstrapCiMethod::Bca, 0.95)
            .unwrap();
        assert_eq!(rep_bs.paradigm, EvidenceParadigm::ResamplingBootstrap);
        assert_strict_epistemic_and_json_contract(&rep_bs);

        // 3. Posterior (ShortestHpd with divergences + infinite R-hat guard)
        let plan_post = PosteriorDrawPlan::new(2, 20, 10, 1, Some(7), "nuts", 2).unwrap();
        let draws: Vec<f64> = (0..40)
            .map(|k| 3.0 + 0.2 * ((k as f64) * 0.9).sin())
            .collect();
        let post = PosteriorEstimate::from_draws(plan_post, draws, "theta").unwrap();
        let rep_post = post
            .evidence(PosteriorIntervalKind::ShortestHpd, 0.95)
            .unwrap();
        assert_eq!(rep_post.paradigm, EvidenceParadigm::BayesianPosterior);
        assert!(
            rep_post
                .verified_checks
                .iter()
                .any(|c| c.code == "mcmc_divergences" && c.outcome == CheckOutcome::Warning)
        );
        assert_strict_epistemic_and_json_contract(&rep_post);

        // Infinite R-hat (two chains stuck at distinct constants) still round-trips JSON cleanly!
        let plan_stuck = PosteriorDrawPlan::new(2, 8, 4, 1, None, "hmc", 0).unwrap();
        let stuck_draws = vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
        ];
        let post_stuck = PosteriorEstimate::from_draws(plan_stuck, stuck_draws, "stuck").unwrap();
        let rep_stuck = post_stuck
            .evidence(PosteriorIntervalKind::EqualTailed, 0.95)
            .unwrap();
        assert_strict_epistemic_and_json_contract(&rep_stuck);
        if let MethodEvidence::Posterior { r_hat, .. } = rep_stuck.method {
            assert!(r_hat.is_none());
        } else {
            panic!("expected MethodEvidence::Posterior");
        }
    }

    #[test]
    fn producer_evidence_disclosures_validate_deduplicate_and_round_trip() {
        use crate::{Estimate, StageIdentity};

        let ids: Vec<i64> = (0..12).collect();
        let sample = Sample::new(&ids, None).unwrap();
        let rows = sample.rows();
        let c1: Vec<f64> = (0..12).map(|i| (((i % 4) as f64) - 1.5) / 12.0).collect();
        let c2: Vec<f64> = (0..12).map(|i| (((i % 3) as f64) - 1.0) / 12.0).collect();

        // Validation rejections: empty strings, opposite-category kernel collision, self collision, composite estimate.
        let base = Estimate::from_contributions(&rows, 1.0, &c1, "leaf").unwrap();
        assert!(matches!(
            base.clone().with_evidence_disclosures(
                vec![VerifiedCheck {
                    code: " ".to_owned(),
                    outcome: CheckOutcome::Passed,
                    detail: "ok".to_owned(),
                }],
                vec![],
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            base.clone().with_evidence_disclosures(
                vec![VerifiedCheck {
                    code: "unit_independence".to_owned(),
                    outcome: CheckOutcome::Passed,
                    detail: "collides with kernel assumption".to_owned(),
                }],
                vec![],
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            base.clone().with_evidence_disclosures(
                vec![],
                vec![UnverifiedAssumption {
                    code: "shared_root_sample".to_owned(),
                    domain_scope: "test".to_owned(),
                    statement: "collides with kernel check".to_owned(),
                }],
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            base.clone().with_evidence_disclosures(
                vec![VerifiedCheck {
                    code: "dup_code".to_owned(),
                    outcome: CheckOutcome::Passed,
                    detail: "checked".to_owned(),
                }],
                vec![UnverifiedAssumption {
                    code: "dup_code".to_owned(),
                    domain_scope: "test".to_owned(),
                    statement: "assumed".to_owned(),
                }],
            ),
            Err(SoError::InvalidInput(_))
        ));

        let other = Estimate::from_contributions(&rows, 2.0, &c2, "other").unwrap();
        let comp = base.try_sub(&other).unwrap();
        assert!(matches!(
            comp.with_evidence_disclosures(
                vec![VerifiedCheck {
                    code: "c".to_owned(),
                    outcome: CheckOutcome::Passed,
                    detail: "d".to_owned(),
                }],
                vec![],
            ),
            Err(SoError::InvalidInput(_))
        ));

        // Shared StageIdentity merges check outcomes with lattice Withheld > Warning > Passed
        // and deduplicates assumptions by code.
        let stage = StageIdentity::new();
        let s1 = Estimate::from_stage_contributions_two_part(
            &rows,
            &stage,
            "stage_x",
            1.5,
            0.0,
            0.0,
            &c1,
            "stage_x[0]",
        )
        .unwrap()
        .with_evidence_disclosures(
            vec![VerifiedCheck {
                code: "domain_check".to_owned(),
                outcome: CheckOutcome::Passed,
                detail: "passed detail".to_owned(),
            }],
            vec![UnverifiedAssumption {
                code: "domain_asm".to_owned(),
                domain_scope: "domain".to_owned(),
                statement: "Domain identification assumption.".to_owned(),
            }],
        )
        .unwrap();
        let s2 = Estimate::from_stage_contributions_two_part(
            &rows,
            &stage,
            "stage_x",
            0.5,
            0.0,
            0.0,
            &c2,
            "stage_x[1]",
        )
        .unwrap()
        .with_evidence_disclosures(
            vec![VerifiedCheck {
                code: "domain_check".to_owned(),
                outcome: CheckOutcome::Warning,
                detail: "warning detail".to_owned(),
            }],
            vec![UnverifiedAssumption {
                code: "domain_asm".to_owned(),
                domain_scope: "domain".to_owned(),
                statement: "Domain identification assumption.".to_owned(),
            }],
        )
        .unwrap();

        let diff = s1.try_sub(&s2).unwrap();
        let req = InferenceRequest::new(InferenceVcov::Hc0);
        let expl = diff.explain(&req).unwrap();
        assert_eq!(expl.leaves.len(), 1);
        assert!(expl.checked_inputs.iter().any(|s| s == "warning detail"));
        assert!(
            expl.assumptions
                .iter()
                .filter(|s| s.as_str() == "Domain identification assumption.")
                .count()
                == 1
        );
        let rep = expl.to_evidence_report();
        assert_strict_epistemic_and_json_contract(&rep);
        assert_eq!(
            rep.verified_checks
                .iter()
                .filter(|c| c.code == "domain_check")
                .count(),
            1
        );
        assert_eq!(
            rep.verified_checks
                .iter()
                .find(|c| c.code == "domain_check")
                .unwrap()
                .outcome,
            CheckOutcome::Warning
        );
        assert_eq!(
            rep.unverified_assumptions
                .iter()
                .filter(|a| a.code == "domain_asm")
                .count(),
            1
        );

        // Equal-rank check tie-break must be strictly commutative across operand orders.
        let s3 = Estimate::from_stage_contributions_two_part(
            &rows,
            &stage,
            "stage_x",
            0.25,
            0.0,
            0.0,
            &c2,
            "stage_x[2]",
        )
        .unwrap()
        .with_evidence_disclosures(
            vec![VerifiedCheck {
                code: "domain_check".to_owned(),
                outcome: CheckOutcome::Warning,
                detail: "alpha warning detail".to_owned(),
            }],
            vec![],
        )
        .unwrap();
        let rep_23 = s2.try_add(&s3).unwrap().evidence(&req).unwrap();
        let rep_32 = s3.try_add(&s2).unwrap().evidence(&req).unwrap();
        assert_eq!(
            rep_23
                .verified_checks
                .iter()
                .find(|c| c.code == "domain_check"),
            rep_32
                .verified_checks
                .iter()
                .find(|c| c.code == "domain_check"),
        );
        assert_eq!(
            rep_23
                .verified_checks
                .iter()
                .find(|c| c.code == "domain_check")
                .unwrap()
                .detail,
            "alpha warning detail",
        );
    }

    #[test]
    fn compare_inference_schema_v2_discrepancy_metrics_and_checks() {
        let n = 64usize;
        let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
        let mut x = Vec::with_capacity(n);
        let mut c1 = Vec::with_capacity(n);
        let mut c2 = Vec::with_capacity(n);
        for i in 0..n {
            let g1 = i / 8;
            let g2 = i % 8;
            c1.push(g1 as i64);
            c2.push(g2 as i64);
            x.push(2.0 + 0.5 * (g1 as f64) - 0.3 * (g2 as f64) + 0.1 * ((i % 3) as f64));
        }
        let mean_x = x.iter().sum::<f64>() / (n as f64);
        let contribs: Vec<f64> = x.iter().map(|&v| (v - mean_x) / (n as f64)).collect();
        let sample = Sample::new(&ids, Some(&c1))
            .unwrap()
            .with_second_cluster(&c2)
            .unwrap();
        let est =
            Estimate::from_contributions(&sample.rows(), mean_x, &contribs, "mean_x").unwrap();

        let designs = [
            InferenceRequest::new(InferenceVcov::Hc0),
            InferenceRequest::new(InferenceVcov::Cr0),
            InferenceRequest::new(InferenceVcov::TwoWayCluster),
        ];
        let cmp = est.compare_inference(&designs).unwrap();
        assert_eq!(cmp.schema_version, COMPARISON_SCHEMA_VERSION);
        assert_eq!(cmp.baseline_design, "HC0");
        assert_eq!(cmp.entries.len(), 3);
        let max_ratio = cmp.max_se_inflation_ratio.unwrap();
        let min_ratio = cmp.min_se_inflation_ratio.unwrap();
        assert!(max_ratio.is_finite() && max_ratio >= 1.0);
        assert!(min_ratio.is_finite() && min_ratio <= max_ratio);
        let min_iou = cmp.min_ci_iou.unwrap();
        assert!(min_iou.is_finite() && (0.0..=1.0).contains(&min_iou));

        for entry in &cmp.entries {
            assert_strict_epistemic_and_json_contract(&entry.report);
            assert!(entry.se_inflation_ratio.is_some());
            assert!(entry.variance_design_effect.is_some());
        }
        assert!(
            cmp.verified_checks
                .iter()
                .any(|c| c.code == "cluster_or_serial_se_inflation")
        );
        assert!(
            cmp.verified_checks
                .iter()
                .any(|c| c.code == "inference_decision_discordance")
        );
        assert!(
            cmp.verified_checks
                .iter()
                .any(|c| c.code == "denominator_stability_across_designs")
        );
        assert!(
            cmp.verified_checks
                .iter()
                .any(|c| c.code == "skewness_or_asymmetry_departure")
        );

        let json = serde_json::to_string_pretty(&cmp).unwrap();
        let roundtrip: InferenceComparison = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, cmp);

        // Two-way cluster evidence report must stay schema v1 and pass strict contract.
        let tw_rep = est
            .evidence(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .unwrap();
        assert_strict_epistemic_and_json_contract(&tw_rep);
        assert!(
            tw_rep
                .verified_checks
                .iter()
                .any(|c| c.code == "two_way_cluster_psd")
        );
        assert!(
            tw_rep
                .unverified_assumptions
                .iter()
                .any(|a| a.code == "two_way_cluster_independence_and_many_clusters")
        );
    }
}
