//! Pointwise first-order normal inference ([`Inference`]) and audit trail ([`Explanation`]).

use std::collections::HashSet;
use std::f64::consts::{FRAC_1_SQRT_2, LN_2};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, HacKernel, SoError, SoResult, VcovKind, validate_finite_slice};
use so_linalg::{accurate_mean, dd_add_with_err};
use so_special::{NeumaierSum, erfc, log_norm_sf, ndtri_exp, norm_isf};

use crate::estimate::{EstimateInner, LeafInfo, LeafRecord};
use crate::evidence::{CheckOutcome, EvidenceReport, UnverifiedAssumption, VerifiedCheck};
use crate::reduce::{
    ClusterScratch, HAC_STREAM_MAX_LAG, HacReductionMeta, TwoWayReductionMeta, exact_pow2_scale,
    fixed_hac_bandwidth_and_lag, reduce_hac_1d_normalized, reduce_hac_1d_normalized_exact,
    reduce_hac_1d_streaming, reduce_hac_1d_streaming_l0, reduce_se_inner_with_policy,
    reduce_se_with_meta_and_policy, validate_design_inner, validate_hac_spec_for_periods,
};

const REFERENCE_LAW: &str = "asymptotic normal (pointwise, two-sided, first-order)";
const CORRECTION_HC0: &str = "none (raw HC0; no finite-sample adjustment)";
const CORRECTION_CR0: &str = "none (raw one-way CR0; no finite-sample adjustment)";
const CORRECTION_TWO_WAY_CLUSTER: &str =
    "none (raw two-way Cameron-Gelbach-Miller CR0; no finite-sample adjustment)";
const CORRECTION_HAC: &str = "none (raw HAC; no finite-sample adjustment)";
const CORRECTION_DRISCOLL_KRAAY: &str = "none (raw Driscoll-Kraay; no finite-sample adjustment)";

/// Bandwidth / lag-truncation rule for composable HAC and Driscoll–Kraay inference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", content = "value", rename_all = "snake_case")]
pub enum HacBandwidth {
    /// Integer lag cutoff `0 <= L < T`.
    ///
    /// - `Bartlett` / `Parzen`: sums lags `1..=L` with bandwidth `b = (L + 1) as f64`
    ///   (matching `statsmodels` `maxlags=L` and R `sandwich::NeweyWest(lag=L, prewhite=FALSE, adjust=FALSE)`).
    /// - `QuadraticSpectral`: uses bandwidth `b = L as f64` (`L == 0` reduces to `HC0`/`CR0`)
    ///   and sums across all observable lags `1..=T-1` so Bochner positive-semidefiniteness is preserved.
    FixedLags(usize),
    /// Real positive bandwidth `b > 0.0` (`k(l / b)` summed across `1..=min(floor(b), T-1)` for
    /// `Bartlett`/`Parzen` and `1..=T-1` for `QuadraticSpectral`; matches R `sandwich::kernHAC(bw=b)`).
    FixedBandwidth(f64),
    /// Newey & West (1994) plug-in nonparametric lag selection on the 1D target contribution series
    /// (`prewhite = false`; matches R `sandwich::NeweyWest(..., lag=NULL, prewhite=FALSE, adjust=FALSE)`).
    AutoNeweyWest1994,
    /// Andrews (1991) AR(1) plug-in optimal bandwidth on the 1D target contribution series
    /// (`prewhite = false`; matches R `sandwich::bwAndrews(..., approx="AR(1)", prewhite=0)`).
    AutoAndrews1991,
}

/// Kernel and bandwidth specification for composable HAC and Driscoll–Kraay variance estimation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HacSpec {
    /// Lag weighting kernel (`Bartlett`, `Parzen`, or `QuadraticSpectral`).
    pub kernel: HacKernel,
    /// Lag truncation cutoff or automatic bandwidth selection rule.
    pub bandwidth: HacBandwidth,
}

impl HacSpec {
    /// Construct a fixed-lag Newey–West (`Bartlett`) specification (`0 <= lags < T`).
    #[inline]
    #[must_use]
    pub const fn newey_west(lags: usize) -> Self {
        Self {
            kernel: HacKernel::Bartlett,
            bandwidth: HacBandwidth::FixedLags(lags),
        }
    }

    /// Construct a Newey–West (1994) automatic (`Bartlett`) specification.
    #[inline]
    #[must_use]
    pub const fn newey_west_auto() -> Self {
        Self {
            kernel: HacKernel::Bartlett,
            bandwidth: HacBandwidth::AutoNeweyWest1994,
        }
    }

    /// Construct an Andrews (1991) AR(1) automatic bandwidth specification for `kernel`.
    #[inline]
    #[must_use]
    pub const fn andrews(kernel: HacKernel) -> Self {
        Self {
            kernel,
            bandwidth: HacBandwidth::AutoAndrews1991,
        }
    }

    /// Construct a fixed continuous bandwidth specification (`bandwidth > 0.0`) for `kernel`.
    #[inline]
    #[must_use]
    pub const fn with_bandwidth(kernel: HacKernel, bandwidth: f64) -> Self {
        Self {
            kernel,
            bandwidth: HacBandwidth::FixedBandwidth(bandwidth),
        }
    }
}

/// Positive-semidefinite (PSD) handling policy for Cameron–Gelbach–Miller (2011) two-way
/// cluster covariance matrices $V_{12}^{\text{raw}} = V_1 + V_2 - V_{1 \cap 2}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwoWayPsdPolicy {
    /// Spectral zero-floor $V^+ = U \max(\Lambda, 0) U^\top$ plus an explicit diagnostic
    /// warning when $\lambda_{\min} < -\tau_{\text{psd}}$ (default; matches R `fixest` and
    /// `sandwich::vcovCL(..., fix = TRUE)`).
    #[default]
    ClipZero,
    /// Return raw unclipped $V_1 + V_2 - V_{1 \cap 2}$ in `EstimateVec::vcov_with_policy`
    /// (matches R `sandwich::vcovCL(..., fix = FALSE)`), while rejecting negative variance
    /// or indefinite covariance in SE/Wald/CI reductions with [`SoError::NumericalInstability`].
    RawUnclipped,
    /// Fail closed with [`SoError::NumericalInstability`] whenever $\lambda_{\min} < -\tau_{\text{psd}}$.
    StrictReject,
}

/// Supported variance designs for first-order inference on an [`crate::Estimate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InferenceVcov {
    /// White (1980) heteroskedasticity-consistent variance (`HC0`), no small-sample scaling.
    Hc0,
    /// One-way cluster-robust variance (`CR0`), no small-sample scaling.
    Cr0,
    /// Cameron–Gelbach–Miller (2011) two-way cluster-robust variance ($V_1 + V_2 - V_{1 \cap 2}$),
    /// no small-sample scaling.
    TwoWayCluster,
    /// Composable 1D heteroskedasticity- and autocorrelation-consistent variance (`HAC`)
    /// over a regular contiguous root [`crate::Sample::with_time_axis`] with unique timestamps.
    Hac(HacSpec),
    /// Composable panel Driscoll–Kraay variance aggregating root contributions by calendar
    /// period on a regular contiguous root [`crate::Sample::with_time_axis`] before applying
    /// HAC kernel weighting across calendar lags.
    DriscollKraay(HacSpec),
}

impl InferenceVcov {
    /// Human-readable short name for diagnostics and display.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hc0 => "HC0",
            Self::Cr0 => "CR0",
            Self::TwoWayCluster => "TwoWayCluster",
            Self::Hac(_) => "HAC",
            Self::DriscollKraay(_) => "Driscoll-Kraay",
        }
    }
}

/// Request configuring variance design, significance level, two-sided point null, and
/// two-way cluster PSD policy for [`crate::Estimate::infer`] and [`crate::Estimate::explain`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferenceRequest {
    /// Requested variance estimator (`Hc0`, `Cr0`, `TwoWayCluster`, `Hac`, or `DriscollKraay`).
    pub vcov: InferenceVcov,
    /// Two-sided significance level in `(0, 1)` (default `0.05`).
    pub alpha: f64,
    /// Hypothesized two-sided point null $h_0$ (default `0.0`).
    pub null: f64,
    /// PSD projection policy for [`InferenceVcov::TwoWayCluster`] (default [`TwoWayPsdPolicy::ClipZero`]).
    pub psd_policy: TwoWayPsdPolicy,
}

impl InferenceRequest {
    /// Create a request with explicit variance design and defaults `alpha = 0.05`, `null = 0.0`,
    /// `psd_policy = TwoWayPsdPolicy::ClipZero`.
    #[inline]
    #[must_use]
    pub const fn new(vcov: InferenceVcov) -> Self {
        Self {
            vcov,
            alpha: 0.05,
            null: 0.0,
            psd_policy: TwoWayPsdPolicy::ClipZero,
        }
    }

    /// Translate a general [`VcovKind`] into an [`InferenceRequest`], explicitly rejecting
    /// unsupported covariance modes (including finite-sample corrected clustering and HAC).
    ///
    /// Never interprets `VcovKind::Clustered.groups` as a cluster membership vector.
    /// Maps `VcovKind::HAC { kernel, lags, small_sample_correction: false }` and
    /// `VcovKind::DriscollKraay { lags }` (`Bartlett`) using `FixedLags(l)` for `Some(l)` and
    /// `AutoAndrews1991` for `None`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for any variant other than `VcovKind::HC0`,
    /// `VcovKind::Clustered { small_sample_correction: false, .. }`,
    /// `VcovKind::HAC { small_sample_correction: false, .. }`, or
    /// `VcovKind::DriscollKraay`.
    pub fn from_vcov_kind(kind: VcovKind) -> SoResult<Self> {
        match kind {
            VcovKind::HC0 => Ok(Self::new(InferenceVcov::Hc0)),
            VcovKind::Clustered {
                small_sample_correction: false,
                ..
            } => Ok(Self::new(InferenceVcov::Cr0)),
            VcovKind::HAC {
                kernel,
                lags,
                small_sample_correction: false,
            } => {
                let bandwidth = match lags {
                    Some(l) => HacBandwidth::FixedLags(l),
                    None => HacBandwidth::AutoAndrews1991,
                };
                Ok(Self::new(InferenceVcov::Hac(HacSpec { kernel, bandwidth })))
            }
            VcovKind::DriscollKraay { lags } => {
                let bandwidth = match lags {
                    Some(l) => HacBandwidth::FixedLags(l),
                    None => HacBandwidth::AutoAndrews1991,
                };
                Ok(Self::new(InferenceVcov::DriscollKraay(HacSpec {
                    kernel: HacKernel::Bartlett,
                    bandwidth,
                })))
            }
            other => Err(SoError::UnsupportedOperation(format!(
                "so-infer supports raw HC0, uncorrected one-way CR0, uncorrected HAC, and Driscoll-Kraay; got {other}"
            ))),
        }
    }

    /// Set the two-sided significance level $\alpha \in (0, 1)$ (validated on `infer`/`explain`).
    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the hypothesized point null $h_0$ (validated on `infer`/`explain`).
    #[inline]
    #[must_use]
    pub const fn with_null(mut self, null: f64) -> Self {
        self.null = null;
        self
    }

    /// Set the PSD projection policy for [`InferenceVcov::TwoWayCluster`].
    #[inline]
    #[must_use]
    pub const fn with_psd_policy(mut self, psd_policy: TwoWayPsdPolicy) -> Self {
        self.psd_policy = psd_policy;
        self
    }
}

/// Outcome status of first-order normal inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferenceStatus {
    /// Regular finite normal interval and test were produced.
    Ok,
    /// Confirmed exact zero contribution norm: `std_error == Some(0.0)`, interval and test absent.
    Degenerate,
    /// At least one participating random denominator has $|d| \le z_{\alpha/2}\,\mathrm{SE}(d)$:
    /// point estimate only; SE, interval, and test are withheld.
    UnstableDenominator,
}

/// Stability diagnostic for a single deduplicated random denominator under the requested design.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenominatorCheck {
    /// Descriptive label of the denominator estimate.
    pub label: String,
    /// Point estimate of the denominator.
    pub value: f64,
    /// Estimated standard error of the denominator under the requested variance design.
    pub std_error: f64,
    /// Stability cutoff $z_{\alpha/2} \cdot \mathrm{SE}(d)$ (inclusive boundary: unstable if $|d| \le \text{threshold}$).
    pub threshold: f64,
    /// `true` iff $|d| > z_{\alpha/2} \cdot \mathrm{SE}(d)$.
    pub stable: bool,
}

/// Pointwise first-order asymptotic normal inference result.
///
/// Absent fields remain `None` (never converted to `NaN`). Never exposes raw IDs or outcomes.
#[derive(Debug, Clone, PartialEq)]
pub struct Inference {
    /// Scalar point estimate.
    pub estimate: f64,
    /// Estimated standard error (`Some(0.0)` when `Degenerate`, `None` when `UnstableDenominator`).
    pub std_error: Option<f64>,
    /// Pointwise two-sided normal confidence interval when `status == Ok`.
    pub conf_int: Option<ConfInt>,
    /// Exact positive half-width $z_{\alpha/2}\,\mathrm{SE}$ when `status == Ok` (retained even
    /// if `estimate ± half_width` collapses to identical endpoints in `f64`).
    pub half_width: Option<f64>,
    /// `true` when `status == Ok` and a positive `half_width` rounded both interval endpoints
    /// to the same `f64` value (`conf_int.lower == conf_int.upper`).
    pub ci_resolution_loss: bool,
    /// Two-sided Wald $z$-statistic $(\hat{h} - h_0)/\mathrm{SE}$ when `status == Ok`.
    pub statistic: Option<f64>,
    /// Two-sided normal tail probability $\operatorname{erfc}(|z| / \sqrt{2})$ when `status == Ok`
    /// and representable without underflow to `0.0`.
    pub p_value: Option<f64>,
    /// Natural logarithm of the two-sided normal tail probability $\ln(2\,\bar{\Phi}(|z|))$
    /// when `status == Ok` and finite (retained even when `p_value` underflows in `f64`).
    pub log_p_value: Option<f64>,
    /// `true` if `p_value` underflowed to `0.0` in `f64` for a finite statistic `z`.
    pub p_value_underflow: bool,
    /// Regularity / stability status.
    pub status: InferenceStatus,
    /// Requested significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Requested point null $h_0$.
    pub null: f64,
    /// Requested variance design (`Hc0`, `Cr0`, `Hac`, or `DriscollKraay`).
    pub vcov: InferenceVcov,
    /// Reference asymptotic law string.
    pub reference_law: &'static str,
    /// Per-denominator stability checks evaluated under `(vcov, alpha)`.
    pub denominator_checks: Vec<DenominatorCheck>,
    /// Diagnostic notes (unstable denominator identifiers, underflow, level rounding, or
    /// interval endpoint resolution loss).
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FirstOrderEvidenceSnapshot {
    pub(crate) status: InferenceStatus,
    pub(crate) std_error: Option<f64>,
    pub(crate) conf_int: Option<ConfInt>,
    pub(crate) union_active_second_clusters: Option<usize>,
    pub(crate) union_active_intersections: Option<usize>,
    pub(crate) two_way_psd_clipped: Option<bool>,
    pub(crate) time_periods: Option<usize>,
    pub(crate) resolved_hac_bandwidth: Option<f64>,
    pub(crate) resolved_hac_max_lag: Option<usize>,
    pub(crate) has_upstream_pullback: bool,
    pub(crate) excluded_root_units: usize,
    pub(crate) producer_verified_checks: Vec<VerifiedCheck>,
    pub(crate) producer_unverified_assumptions: Vec<UnverifiedAssumption>,
}

/// Structured audit trail produced by [`crate::Estimate::explain`] without refitting or
/// returning raw unit/cluster identifiers or outcome data.
#[derive(Debug, Clone, PartialEq)]
pub struct Explanation {
    /// Descriptive label of the target estimate.
    pub label: String,
    /// Scalar point estimate.
    pub estimate: f64,
    /// Requested variance design.
    pub vcov: InferenceVcov,
    /// Requested significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Requested point null $h_0$.
    pub null: f64,
    /// Participating leaf provenance entries (labels, selected counts, centering residuals,
    /// active cluster counts, and any producer CR0 restrictions).
    pub leaves: Vec<LeafInfo>,
    /// Total root sample size $N$.
    pub n_root: usize,
    /// Number of active root units in the union of declared leaf supports.
    pub union_support_len: usize,
    /// Number of distinct root clusters represented on the union support, when clusters exist.
    pub union_active_clusters: Option<usize>,
    /// Finite-sample correction policy applied (`none` for raw HC0, CR0, HAC, and Driscoll–Kraay).
    pub correction_policy: &'static str,
    /// Reference asymptotic law string.
    pub reference_law: &'static str,
    /// Stability checks for all participating random denominators under `(vcov, alpha)`.
    pub denominator_checks: Vec<DenominatorCheck>,
    /// Explicit summary of runtime invariants verified before inference.
    pub checked_inputs: Vec<String>,
    /// Statistical assumptions that the caller remains responsible for defending.
    pub assumptions: Vec<String>,
    /// Additional diagnostic notes from leaves, denominator checks, and numerical evaluation.
    pub diagnostics: Vec<String>,
    evidence_snapshot: FirstOrderEvidenceSnapshot,
}

impl Explanation {
    #[inline]
    pub(crate) fn evidence_snapshot(&self) -> &FirstOrderEvidenceSnapshot {
        &self.evidence_snapshot
    }

    /// Project this audit trail into a compact, flat, `serde`-serializable [`EvidenceReport`]
    /// without recomputing variance reductions or exposing raw identifiers.
    #[must_use]
    pub fn to_evidence_report(&self) -> EvidenceReport {
        crate::evidence::build_first_order_evidence(self)
    }
}

pub(crate) fn validate_alpha_z_crit(alpha: f64) -> SoResult<f64> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "InferenceRequest::alpha must lie strictly in (0, 1), got {alpha}"
        )));
    }
    let half = alpha * 0.5;
    let z = if half >= f64::MIN_POSITIVE {
        norm_isf(half)
    } else {
        -ndtri_exp(alpha.ln() - LN_2)
    };
    if !z.is_finite() || z <= 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "could not compute finite positive normal critical value for alpha={alpha:e}"
        )));
    }
    Ok(z)
}

pub(crate) fn validate_request(req: &InferenceRequest) -> SoResult<f64> {
    let z = validate_alpha_z_crit(req.alpha)?;
    if !req.null.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "null".to_owned(),
            index: 0,
        });
    }
    Ok(z)
}

pub(crate) fn evaluate_denominators_slice(
    denominators: &[Arc<EstimateInner>],
    vcov: InferenceVcov,
    psd_policy: TwoWayPsdPolicy,
    z_crit: f64,
    scratch: &mut ClusterScratch,
) -> SoResult<Vec<DenominatorCheck>> {
    let mut checks = Vec::with_capacity(denominators.len());
    for denom in denominators {
        let denom_se = reduce_se_inner_with_policy(denom, vcov, psd_policy, scratch)?;
        let threshold = z_crit * denom_se;
        if !threshold.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "denominator `{}` stability threshold overflowed to non-finite value",
                denom.label()
            )));
        }
        // Two-part inclusive boundary check: unstable when |d_hi + d_lo| <= z * SE(d).
        let (abs_hi, abs_lo) = if denom.value() < 0.0 {
            (-denom.value(), -denom.value_lo())
        } else {
            (denom.value(), denom.value_lo())
        };
        let ((margin_hi, margin_lo), margin_step_err) =
            dd_add_with_err(abs_hi, abs_lo, -threshold, 0.0)?;
        let total_err = denom.value_err_bound() + margin_step_err;
        if !total_err.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "denominator `{}` scalar error bound overflowed",
                denom.label()
            )));
        }
        if total_err > 0.0 && margin_hi.abs() <= total_err {
            return Err(SoError::NumericalInstability(format!(
                "denominator `{}` scalar precision bound ({total_err:.3e}) cannot resolve stability boundary |d| - z * SE(d) = {margin_hi:.3e}",
                denom.label()
            )));
        }
        let stable = margin_hi > 0.0 || (margin_hi == 0.0 && margin_lo > 0.0);
        checks.push(DenominatorCheck {
            label: denom.label().to_owned(),
            value: denom.value(),
            std_error: denom_se,
            threshold,
            stable,
        });
    }
    Ok(checks)
}

fn evaluate_denominators(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    psd_policy: TwoWayPsdPolicy,
    z_crit: f64,
    scratch: &mut ClusterScratch,
) -> SoResult<Vec<DenominatorCheck>> {
    evaluate_denominators_slice(inner.denominators(), vcov, psd_policy, z_crit, scratch)
}

/// Compute `z = ((est_hi + est_lo) - null) / se` without losing low-order scalar bits or
/// triggering spurious overflow when `est_hi - null` exceeds `f64::MAX` while the true ratio
/// remains finite (e.g., `0.75*MAX - (-0.75*MAX)` divided by `0.125*MAX` equals `12.0`).
fn compute_z_statistic(
    est_hi: f64,
    est_lo: f64,
    null: f64,
    diff_opt: Option<(f64, f64)>,
    se: f64,
) -> SoResult<f64> {
    let z = if let Some((diff_hi, diff_lo)) = diff_opt {
        let q_hi = diff_hi / se;
        if diff_lo == 0.0 {
            q_hi
        } else {
            q_hi + diff_lo / se
        }
    } else {
        let e_div = est_hi / se;
        let lo_div = est_lo / se;
        let n_div = null / se;
        if e_div.is_finite() && lo_div.is_finite() && n_div.is_finite() {
            (e_div - n_div) + lo_div
        } else {
            f64::INFINITY
        }
    };
    if !z.is_finite() {
        return Err(SoError::NumericalInstability(
            "test statistic overflowed to a non-finite value".to_owned(),
        ));
    }
    Ok(z)
}

/// Shared internal evaluation projected into either [`Inference`] or [`Explanation`],
/// guaranteeing identical validation and numerical error semantics for `infer` and `explain`.
struct EvaluatedInference {
    inference: Inference,
    union_active_clusters: Option<usize>,
    hac_meta: Option<HacReductionMeta>,
    two_way_meta: Option<TwoWayReductionMeta>,
}

fn evaluate_inference(
    inner: &EstimateInner,
    req: &InferenceRequest,
) -> SoResult<EvaluatedInference> {
    let z_crit = validate_request(req)?;
    let union_active_clusters = validate_design_inner(inner, req.vcov)?;

    let mut scratch = ClusterScratch::default();
    let denominator_checks =
        evaluate_denominators(inner, req.vcov, req.psd_policy, z_crit, &mut scratch)?;

    let mut diagnostics = Vec::new();
    let unstable_labels: Vec<&str> = denominator_checks
        .iter()
        .filter(|chk| !chk.stable)
        .map(|chk| chk.label.as_str())
        .collect();
    if !unstable_labels.is_empty() {
        diagnostics.push(format!(
            "unstable random denominator(s) with |d| <= z * SE(d) under {} at alpha={}: {}",
            req.vcov.as_str(),
            req.alpha,
            unstable_labels.join(", ")
        ));
        return Ok(EvaluatedInference {
            inference: Inference {
                estimate: inner.value(),
                std_error: None,
                conf_int: None,
                half_width: None,
                ci_resolution_loss: false,
                statistic: None,
                p_value: None,
                log_p_value: None,
                p_value_underflow: false,
                status: InferenceStatus::UnstableDenominator,
                alpha: req.alpha,
                null: req.null,
                vcov: req.vcov,
                reference_law: REFERENCE_LAW,
                denominator_checks,
                diagnostics,
            },
            union_active_clusters,
            hac_meta: None,
            two_way_meta: None,
        });
    }

    let (se, hac_meta, two_way_meta) =
        reduce_se_with_meta_and_policy(inner, req.vcov, req.psd_policy, &mut scratch)?;
    if let Some(tw) = two_way_meta
        && tw.was_clipped
    {
        diagnostics.push(format!(
            "TwoWayCluster raw CGM variance was negative ({:.6e}); floored to 0.0 under TwoWayPsdPolicy::ClipZero, interval and test withheld",
            tw.raw_var
        ));
    }
    let inference = finish_inference_from_se_validated(
        inner.value(),
        inner.value_lo(),
        inner.value_err_bound(),
        se,
        z_crit,
        req,
        denominator_checks,
        diagnostics,
    )?;

    Ok(EvaluatedInference {
        inference,
        union_active_clusters,
        hac_meta,
        two_way_meta,
    })
}

/// Assemble a complete pointwise [`Inference`] record from a two-part scalar center
/// `(value_hi, value_lo, value_err_bound)` and an already-validated raw HC0/CR0 standard
/// error `se`, applying identical `Degenerate`, precision-bound, two-part center,
/// CI-resolution-loss, `1 - alpha` saturation, subnormal `erfc`, and `p_value_underflow`
/// semantics as [`crate::Estimate::infer`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `req.alpha` is outside `(0, 1)`, `value_err_bound < 0.0`,
/// or `se < 0.0`; [`SoError::NonFiniteInput`] if `req.null`, `value_hi`, `value_lo`,
/// `value_err_bound`, or `se` is non-finite; or [`SoError::NumericalInstability`] if scalar
/// normalization, precision-bound checks, CI endpoints, or the test statistic fail.
pub fn finish_inference_from_se(
    value_hi: f64,
    value_lo: f64,
    value_err_bound: f64,
    se: f64,
    req: &InferenceRequest,
    denominator_checks: Vec<DenominatorCheck>,
    diagnostics: Vec<String>,
) -> SoResult<Inference> {
    let z_crit = validate_request(req)?;
    if !value_hi.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "value_hi".to_owned(),
            index: 0,
        });
    }
    if !value_lo.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "value_lo".to_owned(),
            index: 0,
        });
    }
    if !value_err_bound.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "value_err_bound".to_owned(),
            index: 0,
        });
    }
    if value_err_bound < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "finish_inference_from_se: value_err_bound must be non-negative, got {value_err_bound}"
        )));
    }
    if !se.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "se".to_owned(),
            index: 0,
        });
    }
    if se < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "finish_inference_from_se: standard error must be non-negative, got {se}"
        )));
    }
    let ((norm_hi, norm_lo), norm_err) = dd_add_with_err(value_hi, value_lo, 0.0, 0.0)?;
    let total_err = value_err_bound + norm_err;
    if !total_err.is_finite() {
        return Err(SoError::NumericalInstability(
            "finish_inference_from_se: scalar error bound overflowed".to_owned(),
        ));
    }
    finish_inference_from_se_validated(
        norm_hi,
        norm_lo,
        total_err,
        se,
        z_crit,
        req,
        denominator_checks,
        diagnostics,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal shared scalar-to-Inference tail matching Estimate::infer identically"
)]
fn finish_inference_from_se_validated(
    est_hi: f64,
    est_lo: f64,
    est_err: f64,
    se: f64,
    z_crit: f64,
    req: &InferenceRequest,
    denominator_checks: Vec<DenominatorCheck>,
    mut diagnostics: Vec<String>,
) -> SoResult<Inference> {
    if se == 0.0 {
        diagnostics.push(
            "confirmed exact zero contribution norm under requested variance design; interval and test withheld".to_owned(),
        );
        return Ok(Inference {
            estimate: est_hi,
            std_error: Some(0.0),
            conf_int: None,
            half_width: None,
            ci_resolution_loss: false,
            statistic: None,
            p_value: None,
            log_p_value: None,
            p_value_underflow: false,
            status: InferenceStatus::Degenerate,
            alpha: req.alpha,
            null: req.null,
            vcov: req.vcov,
            reference_law: REFERENCE_LAW,
            denominator_checks,
            diagnostics,
        });
    }

    let (diff_opt, sub_err) = match dd_add_with_err(est_hi, est_lo, -req.null, 0.0) {
        Ok(((d_hi, d_lo), step_err)) => (Some((d_hi, d_lo)), step_err),
        Err(_) => (None, 0.0),
    };
    let total_scalar_err = est_err + sub_err;
    if !total_scalar_err.is_finite() || total_scalar_err > 1e-3 * se {
        return Err(SoError::NumericalInstability(format!(
            "scalar point estimate precision bound ({total_scalar_err:.3e}) exceeds 1e-3 * {} SE ({se:.3e}); reformulate in centered coordinates or avoid cancelling large offsets",
            req.vcov.as_str()
        )));
    }

    let half_width = z_crit * se;
    if !half_width.is_finite() {
        return Err(SoError::NumericalInstability(
            "confidence interval half-width overflowed to non-finite value".to_owned(),
        ));
    }
    if half_width == 0.0 {
        return Err(SoError::NumericalInstability(
            "confidence interval half-width underflowed to zero despite positive standard error"
                .to_owned(),
        ));
    }
    let (lower, upper) = if est_lo == 0.0 {
        (est_hi - half_width, est_hi + half_width)
    } else {
        let ((lo_hi, _), _) = dd_add_with_err(est_hi, est_lo, -half_width, 0.0)?;
        let ((hi_hi, _), _) = dd_add_with_err(est_hi, est_lo, half_width, 0.0)?;
        (lo_hi, hi_hi)
    };
    if !lower.is_finite() || !upper.is_finite() {
        return Err(SoError::NumericalInstability(
            "confidence interval endpoint overflowed to non-finite value".to_owned(),
        ));
    }

    if est_lo != 0.0 && est_lo.abs() > 1e-3 * se {
        diagnostics.push(format!(
            "f64 point estimate ({est_hi}) rounded away signed low-order residual ({est_lo:+.3e}) exceeding 1e-3 * {} SE ({se:.3e}); statistic, p_value, and conf_int use the unrounded two-part center ({est_hi} {est_lo:+.3e})",
            req.vcov.as_str()
        ));
    }

    let ci_resolution_loss = lower == upper;
    if ci_resolution_loss {
        diagnostics.push(format!(
            "confidence interval endpoints collapsed to point estimate in f64 (positive half_width={half_width:e} below 0.5 ulp of estimate); inspect half_width"
        ));
    }

    let raw_level = 1.0 - req.alpha;
    let ci_level = if raw_level < 1.0 {
        raw_level
    } else {
        diagnostics.push(format!(
            "confidence level 1 - alpha saturated to 1.0 in f64 for alpha={:e}; ConfInt.level stores nearest representable value < 1.0 while Inference.alpha retains exact alpha",
            req.alpha
        ));
        1.0_f64.next_down()
    };
    let conf_int = ConfInt::new(lower, upper, ci_level)?;

    let statistic = compute_z_statistic(est_hi, est_lo, req.null, diff_opt, se)?;
    let abs_z = statistic.abs();
    // Direct erfc(|z| / sqrt(2)) avoids premature underflow of `2 * (0.5 * erfc(...))`
    // for extreme subnormal two-sided p-values (e.g., |z| = 38.48 -> 2^-1074).
    let raw_p = erfc(abs_z * FRAC_1_SQRT_2);
    let log_p = LN_2 + log_norm_sf(abs_z);
    let p_value_underflow = raw_p == 0.0;
    let p_value = if p_value_underflow {
        diagnostics.push(format!(
            "two-sided p-value underflowed to 0.0 in f64 for |z|={abs_z:.6}; inspect log_p_value"
        ));
        None
    } else {
        Some(raw_p.clamp(0.0, 1.0))
    };
    let log_p_value = log_p.is_finite().then_some(log_p);

    Ok(Inference {
        estimate: est_hi,
        std_error: Some(se),
        conf_int: Some(conf_int),
        half_width: Some(half_width),
        ci_resolution_loss,
        statistic: Some(statistic),
        p_value,
        log_p_value,
        p_value_underflow,
        status: InferenceStatus::Ok,
        alpha: req.alpha,
        null: req.null,
        vcov: req.vcov,
        reference_law: REFERENCE_LAW,
        denominator_checks,
        diagnostics,
    })
}

pub(crate) fn run_infer(inner: &EstimateInner, req: &InferenceRequest) -> SoResult<Inference> {
    Ok(evaluate_inference(inner, req)?.inference)
}

pub(crate) fn run_explain(inner: &EstimateInner, req: &InferenceRequest) -> SoResult<Explanation> {
    let evaluated = evaluate_inference(inner, req)?;
    let union_active_clusters = evaluated.union_active_clusters;
    let denominator_checks = evaluated.inference.denominator_checks;

    let leaves: Vec<LeafInfo> = inner
        .leaves()
        .iter()
        .map(|leaf| leaf.info().clone())
        .collect();
    let correction_policy = match req.vcov {
        InferenceVcov::Hc0 => CORRECTION_HC0,
        InferenceVcov::Cr0 => CORRECTION_CR0,
        InferenceVcov::TwoWayCluster => CORRECTION_TWO_WAY_CLUSTER,
        InferenceVcov::Hac(_) => CORRECTION_HAC,
        InferenceVcov::DriscollKraay(_) => CORRECTION_DRISCOLL_KRAAY,
    };

    let mut checked_inputs = vec![
        format!(
            "shared private root sample identity verified across {} leaf/leaves (N = {} root units, {} active in union support)",
            leaves.len(),
            inner.sample().n_units(),
            inner.support().count()
        ),
        "finite point estimates, finite signed contributions, explicit declared supports, and exact/compensated sums checked".to_owned(),
        format!(
            "request validated: vcov = {}, alpha = {}, null = {}",
            req.vcov.as_str(),
            req.alpha,
            req.null
        ),
    ];
    let union_active_second_clusters = inner.active_second_clusters();
    let union_active_intersections = inner.active_cluster_intersections();
    match req.vcov {
        InferenceVcov::Hc0 => {}
        InferenceVcov::Cr0 => {
            checked_inputs.push(format!(
                "one-way cluster labels verified: >= 2 active clusters per participating leaf and {} active clusters on union support",
                union_active_clusters.unwrap_or(0)
            ));
        }
        InferenceVcov::TwoWayCluster => {
            checked_inputs.push(format!(
                "two-way cluster labels verified: >= 2 active clusters on both axes per participating leaf ({} primary, {} second-axis, {} intersection cells on union support; psd_policy = {:?})",
                union_active_clusters.unwrap_or(0),
                union_active_second_clusters.unwrap_or(0),
                union_active_intersections.unwrap_or(0),
                req.psd_policy,
            ));
        }
        InferenceVcov::Hac(spec) => {
            if let Some(meta) = evaluated.hac_meta {
                checked_inputs.push(format!(
                    "regular contiguous root TimeAxis verified: T = {} distinct periods (unique timestamps); HAC kernel = {}, bandwidth = {:?} (resolved bw = {:.6}, max_lag = {})",
                    meta.time_periods, spec.kernel, spec.bandwidth, meta.resolved_bandwidth, meta.resolved_max_lag
                ));
            } else {
                let t_periods = inner
                    .sample()
                    .time_axis_index()
                    .map_or(0, |ta| ta.n_periods);
                checked_inputs.push(format!(
                    "regular contiguous root TimeAxis verified: T = {t_periods} distinct periods (unique timestamps); HAC kernel = {}, bandwidth = {:?}",
                    spec.kernel, spec.bandwidth
                ));
            }
        }
        InferenceVcov::DriscollKraay(spec) => {
            if let Some(meta) = evaluated.hac_meta {
                checked_inputs.push(format!(
                    "regular contiguous root TimeAxis verified: T = {} distinct calendar periods aggregated from N = {} panel rows; Driscoll-Kraay kernel = {}, bandwidth = {:?} (resolved bw = {:.6}, max_lag = {})",
                    meta.time_periods,
                    inner.sample().n_units(),
                    spec.kernel,
                    spec.bandwidth,
                    meta.resolved_bandwidth,
                    meta.resolved_max_lag
                ));
            } else {
                let t_periods = inner
                    .sample()
                    .time_axis_index()
                    .map_or(0, |ta| ta.n_periods);
                checked_inputs.push(format!(
                    "regular contiguous root TimeAxis verified: T = {t_periods} distinct calendar periods aggregated from N = {} panel rows; Driscoll-Kraay kernel = {}, bandwidth = {:?}",
                    inner.sample().n_units(),
                    spec.kernel,
                    spec.bandwidth
                ));
            }
        }
    }
    if !denominator_checks.is_empty() {
        checked_inputs.push(format!(
            "checked {} deduplicated random denominator(s) against inclusive cutoff |d| <= z * SE(d)",
            denominator_checks.len()
        ));
    }

    let mut assumptions = vec![
        "each participating leaf supplies a valid first-order signed contribution c_ij = 1{i in S_j} phi_j(Z_i) / m_j".to_owned(),
        "row selections are fixed or predeclared predicates with limiting sample fractions bounded away from zero (no post-selection inference)".to_owned(),
        "pointwise first-order asymptotic normal approximation with no finite-sample degrees-of-freedom correction".to_owned(),
    ];
    match req.vcov {
        InferenceVcov::Hc0 => {
            assumptions.push(
                "independent sampling units with finite second moments (HC0 ignores any within-cluster or serial correlation)".to_owned(),
            );
        }
        InferenceVcov::Cr0 => {
            assumptions.push(
                "independent clusters with arbitrary within-cluster dependence, many-cluster CLT approximation, and no single dominant cluster".to_owned(),
            );
        }
        InferenceVcov::TwoWayCluster => {
            assumptions.push(
                "two-way cluster independence along both grouping dimensions with arbitrary within-cluster correlation and many clusters along min(G1, G2)".to_owned(),
            );
        }
        InferenceVcov::Hac(_) => {
            assumptions.push(
                "weakly stationary time-series contributions with summable mixing decay and adequate sample length T for kernel lag weighting".to_owned(),
            );
        }
        InferenceVcov::DriscollKraay(_) => {
            assumptions.push(
                "large-T panel asymptotics with arbitrary cross-sectional dependence within calendar periods and weakly dependent serial dynamics across periods".to_owned(),
            );
        }
    }

    let mut producer_verified_checks: Vec<VerifiedCheck> = Vec::new();
    let mut producer_unverified_assumptions: Vec<UnverifiedAssumption> = Vec::new();
    for leaf_rec in inner.leaves() {
        for chk in leaf_rec.verified_checks() {
            if let Some(existing) = producer_verified_checks
                .iter_mut()
                .find(|c| c.code == chk.code && c.detail == chk.detail)
            {
                let rank = |o: CheckOutcome| match o {
                    CheckOutcome::Passed => 0_u8,
                    CheckOutcome::Warning => 1_u8,
                    CheckOutcome::Withheld => 2_u8,
                };
                if rank(chk.outcome) > rank(existing.outcome) {
                    existing.outcome = chk.outcome;
                }
            } else {
                producer_verified_checks.push(chk.clone());
            }
        }
        for asm in leaf_rec.unverified_assumptions() {
            if !producer_unverified_assumptions
                .iter()
                .any(|a| a.code == asm.code)
            {
                producer_unverified_assumptions.push(asm.clone());
            }
        }
    }
    if !producer_verified_checks.is_empty() && !producer_unverified_assumptions.is_empty() {
        let check_codes: HashSet<&str> = producer_verified_checks
            .iter()
            .map(|c| c.code.as_str())
            .collect();
        for asm in &producer_unverified_assumptions {
            if check_codes.contains(asm.code.as_str()) {
                return Err(SoError::InvalidInput(format!(
                    "Estimate::explain: disclosure code `{}` collides between verified_checks and unverified_assumptions across participating leaves",
                    asm.code
                )));
            }
        }
    }
    for chk in &producer_verified_checks {
        checked_inputs.push(chk.detail.clone());
    }
    for asm in &producer_unverified_assumptions {
        assumptions.push(asm.statement.clone());
    }

    let mut diagnostics = evaluated.inference.diagnostics;
    for leaf in &leaves {
        if leaf.all_zero_contributions {
            diagnostics.push(format!(
                "leaf `{}` has all-zero signed contributions (relative centering residual absent)",
                leaf.label
            ));
        }
    }

    let n_root = inner.sample().n_units();
    let union_support_len = inner.support().count();
    let time_periods = match req.vcov {
        InferenceVcov::Hac(_) | InferenceVcov::DriscollKraay(_) => evaluated
            .hac_meta
            .map(|m| m.time_periods)
            .or_else(|| inner.sample().time_axis_index().map(|ta| ta.n_periods)),
        InferenceVcov::Hc0 | InferenceVcov::Cr0 | InferenceVcov::TwoWayCluster => None,
    };
    let evidence_snapshot = FirstOrderEvidenceSnapshot {
        status: evaluated.inference.status,
        std_error: evaluated.inference.std_error,
        conf_int: evaluated.inference.conf_int,
        union_active_second_clusters: matches!(req.vcov, InferenceVcov::TwoWayCluster)
            .then_some(union_active_second_clusters)
            .flatten(),
        union_active_intersections: matches!(req.vcov, InferenceVcov::TwoWayCluster)
            .then_some(union_active_intersections)
            .flatten(),
        two_way_psd_clipped: evaluated.two_way_meta.map(|m| m.was_clipped),
        time_periods,
        resolved_hac_bandwidth: evaluated.hac_meta.map(|m| m.resolved_bandwidth),
        resolved_hac_max_lag: evaluated.hac_meta.map(|m| m.resolved_max_lag),
        has_upstream_pullback: inner.leaves().iter().any(LeafRecord::is_upstream_pullback),
        excluded_root_units: n_root.saturating_sub(union_support_len),
        producer_verified_checks,
        producer_unverified_assumptions,
    };

    Ok(Explanation {
        label: inner.label().to_owned(),
        estimate: inner.value(),
        vcov: req.vcov,
        alpha: req.alpha,
        null: req.null,
        leaves,
        n_root,
        union_support_len,
        union_active_clusters,
        correction_policy,
        reference_law: REFERENCE_LAW,
        denominator_checks,
        checked_inputs,
        assumptions,
        diagnostics,
        evidence_snapshot,
    })
}

/// Result of lightweight 1D HAC mean inference ([`hac_mean_test`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeanHacResult {
    /// Sample arithmetic mean $\bar{x}$.
    pub mean: f64,
    /// HAC standard error of the sample mean ($\sqrt{\hat{\Omega} / n}$).
    pub se: f64,
    /// Two-sided asymptotic normal test statistic $\bar{x} / \text{se}$ for $H_0: \mu = 0$.
    pub t_stat: f64,
    /// Two-sided asymptotic normal p-value $\operatorname{erfc}(|t| / \sqrt{2})$.
    pub p_value: f64,
    /// Estimated long-run variance $\hat{\Omega} = n \cdot \text{se}^2$.
    pub long_run_variance: f64,
    /// Resolved kernel bandwidth (`0.0` for `FixedLags(0)` or zero auto-bandwidth).
    pub bandwidth: f64,
    /// Observation count $n$.
    pub n: usize,
}

/// Lightweight 1D HAC mean inference on a contiguous, regularly-spaced series `x` with zero
/// `Sample`/`HashMap` overhead and a zero-allocation stack fast path for `n <= 512`.
///
/// Shares the exact power-of-two equilibrated kernel and automatic bandwidth selectors
/// (`Bartlett`, `Parzen`, `QuadraticSpectral`; `FixedLags`, `FixedBandwidth`,
/// `AutoNeweyWest1994`, `AutoAndrews1991`) with [`crate::Estimate::infer`].
///
/// When `small_sample_adjust == true`, scales the long-run variance by $n / (n - 1)$
/// (matching R `sandwich::NeweyWest(lm(x ~ 1), prewhite = FALSE, adjust = TRUE)`) so that
/// `HacBandwidth::FixedLags(0)` reproduces the IID sample mean $t$-statistic $\bar{x} / (s / \sqrt{n})$
/// to machine precision. When `small_sample_adjust == false`, matches raw `Estimate::infer`
/// and `sandwich::NeweyWest(..., adjust = FALSE)`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2` (or `< 3` for automatic
/// bandwidth selectors), [`SoError::NonFiniteInput`] if `x` or a `FixedBandwidth` is
/// non-finite, [`SoError::InvalidInput`] if `x` is constant or `spec` is invalid for `x.len()`,
/// or [`SoError::NumericalInstability`] if the long-run variance is non-positive or non-finite.
pub fn hac_mean_test(
    x: &[f64],
    spec: HacSpec,
    small_sample_adjust: bool,
) -> SoResult<MeanHacResult> {
    const STACK_SMALL: usize = 256;
    const STACK_CAP: usize = 512;
    const POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);
    const POW2_POS_512: f64 = f64::from_bits(((1023 + 512) as u64) << 52);

    let n = x.len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "hac_mean_test".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_hac_spec_for_periods(n, spec, "hac_mean_test")?;

    // Single fused 4-wide pass for finiteness detection, range, and initial sum.
    let first = x[0];
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let mut min0 = first;
    let mut min1 = first;
    let mut min2 = first;
    let mut min3 = first;
    let mut max0 = first;
    let mut max1 = first;
    let mut max2 = first;
    let mut max3 = first;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for &[v0, v1, v2, v3] in x_chunks {
        s0 += v0;
        s1 += v1;
        s2 += v2;
        s3 += v3;
        if v0 < min0 {
            min0 = v0;
        }
        if v0 > max0 {
            max0 = v0;
        }
        if v1 < min1 {
            min1 = v1;
        }
        if v1 > max1 {
            max1 = v1;
        }
        if v2 < min2 {
            min2 = v2;
        }
        if v2 > max2 {
            max2 = v2;
        }
        if v3 < min3 {
            min3 = v3;
        }
        if v3 > max3 {
            max3 = v3;
        }
    }
    let mut min_x = min0.min(min1).min(min2.min(min3));
    let mut max_x = max0.max(max1).max(max2.max(max3));
    let mut s_rem = 0.0_f64;
    for &v in x_rem {
        s_rem += v;
        if v < min_x {
            min_x = v;
        }
        if v > max_x {
            max_x = v;
        }
    }
    let sum_x = ((s0 + s1) + (s2 + s3)) + s_rem;
    if !sum_x.is_finite() {
        validate_finite_slice("x", x)?;
    }
    if min_x == max_x {
        return Err(SoError::InvalidInput(
            "hac_mean_test: sample has zero variance".to_owned(),
        ));
    }

    let nf = n as f64;
    let max_abs = min_x.abs().max(max_x.abs());
    let span = max_x - min_x;
    let pre_scale = if max_abs > 1.0e300 { POW2_NEG_512 } else { 1.0 };
    let inv_pre_scale = if max_abs > 1.0e300 { POW2_POS_512 } else { 1.0 };

    // Fast well-conditioned two-step centering vs Sterbenz-anchored compensated centering for
    // huge offsets (e.g. 1e15 + small increments) and extreme binary64 scales.
    let (mean, anchor, mu0, delta) = if sum_x.is_finite()
        && pre_scale == 1.0
        && max_abs < 1.0e140
        && span > 1.0e-140
        && max_abs <= 1.0e6 * span
    {
        let m0 = sum_x / nf;
        let mut r0 = 0.0_f64;
        let mut r1 = 0.0_f64;
        let mut r2 = 0.0_f64;
        let mut r3 = 0.0_f64;
        for &[v0, v1, v2, v3] in x_chunks {
            r0 += v0 - m0;
            r1 += v1 - m0;
            r2 += v2 - m0;
            r3 += v3 - m0;
        }
        let mut r_rem = 0.0_f64;
        for &v in x_rem {
            r_rem += v - m0;
        }
        let d = (((r0 + r1) + (r2 + r3)) + r_rem) / nf;
        (m0 + d, 0.0, m0, d)
    } else {
        let min_s = min_x * pre_scale;
        let max_s = max_x * pre_scale;
        let anc = if min_s > 0.0 && max_s <= 2.0 * min_s {
            min_s
        } else if max_s < 0.0 && min_s >= 2.0 * max_s {
            max_s
        } else {
            0.0
        };
        let mut s = NeumaierSum::new();
        for &v in x {
            s.add(v * pre_scale - anc);
        }
        let m0 = s.sum() / nf;
        let mut r = NeumaierSum::new();
        for &v in x {
            r.add((v * pre_scale - anc) - m0);
        }
        let d = r.sum() / nf;
        let mean_est = if pre_scale == 1.0 {
            accurate_mean(x)?
        } else {
            ((anc + m0) + d) * inv_pre_scale
        };
        (mean_est, anc, m0, d)
    };
    if !mean.is_finite() {
        return Err(SoError::NumericalInstability(
            "hac_mean_test: sample mean overflowed finite precision".to_owned(),
        ));
    }

    let max_dev_scaled = (((max_x * pre_scale - anchor) - mu0) - delta)
        .abs()
        .max((((min_x * pre_scale - anchor) - mu0) - delta).abs());
    if max_dev_scaled == 0.0 {
        return Err(SoError::InvalidInput(
            "hac_mean_test: sample has zero variance".to_owned(),
        ));
    }
    let dev_scale = exact_pow2_scale(max_dev_scaled);

    let fill_norm_range = |start: usize, dst: &mut [f64]| {
        let src = &x[start..start + dst.len()];
        if pre_scale == 1.0 && anchor == 0.0 && dev_scale >= f64::MIN_POSITIVE {
            let inv_dev_scale = 1.0 / dev_scale;
            for (slot, &xi) in dst.iter_mut().zip(src.iter()) {
                *slot = ((xi - mu0) - delta) * inv_dev_scale;
            }
        } else if pre_scale == 1.0 && dev_scale >= f64::MIN_POSITIVE {
            let inv_dev_scale = 1.0 / dev_scale;
            for (slot, &xi) in dst.iter_mut().zip(src.iter()) {
                *slot = (((xi - anchor) - mu0) - delta) * inv_dev_scale;
            }
        } else if pre_scale == 1.0 {
            for (slot, &xi) in dst.iter_mut().zip(src.iter()) {
                *slot = (((xi - anchor) - mu0) - delta) / dev_scale;
            }
        } else {
            for (slot, &xi) in dst.iter_mut().zip(src.iter()) {
                *slot = (((xi * pre_scale - anchor) - mu0) - delta) / dev_scale;
            }
        }
    };

    // Zero-heap L1-blocked streaming fast path for any `n` on fixed-lag/fixed-bandwidth specs
    // with `max_lag <= HAC_STREAM_MAX_LAG`. Falls back to materialized exact compensated replay
    // on cancellation, large lags, or automatic bandwidth selectors.
    let (sqrt_v_norm, meta) = if let Some((bw, max_lag)) = fixed_hac_bandwidth_and_lag(n, spec)
        && max_lag <= HAC_STREAM_MAX_LAG
    {
        if max_lag == 0 || bw <= 0.0 {
            let se_norm = reduce_hac_1d_streaming_l0(n, 1.0, &fill_norm_range)?;
            (
                se_norm,
                HacReductionMeta {
                    time_periods: n,
                    resolved_bandwidth: bw,
                    resolved_max_lag: 0,
                },
            )
        } else if let Some(se_norm) =
            reduce_hac_1d_streaming(n, 1.0, spec.kernel, bw, max_lag, &fill_norm_range)?
        {
            (
                se_norm,
                HacReductionMeta {
                    time_periods: n,
                    resolved_bandwidth: bw,
                    resolved_max_lag: max_lag,
                },
            )
        } else if n <= STACK_SMALL {
            let mut buf = [0.0_f64; STACK_SMALL];
            let slice = &mut buf[..n];
            fill_norm_range(0, slice);
            reduce_hac_1d_normalized_exact(slice, 1.0, spec.kernel, bw, max_lag)?
        } else if n <= STACK_CAP {
            let mut buf = [0.0_f64; STACK_CAP];
            let slice = &mut buf[..n];
            fill_norm_range(0, slice);
            reduce_hac_1d_normalized_exact(slice, 1.0, spec.kernel, bw, max_lag)?
        } else {
            let mut buf = vec![0.0_f64; n];
            fill_norm_range(0, &mut buf);
            reduce_hac_1d_normalized_exact(&buf, 1.0, spec.kernel, bw, max_lag)?
        }
    } else if n <= STACK_SMALL {
        let mut buf = [0.0_f64; STACK_SMALL];
        let slice = &mut buf[..n];
        fill_norm_range(0, slice);
        reduce_hac_1d_normalized(slice, 1.0, spec)?
    } else if n <= STACK_CAP {
        let mut buf = [0.0_f64; STACK_CAP];
        let slice = &mut buf[..n];
        fill_norm_range(0, slice);
        reduce_hac_1d_normalized(slice, 1.0, spec)?
    } else {
        let mut buf = vec![0.0_f64; n];
        fill_norm_range(0, &mut buf);
        reduce_hac_1d_normalized(&buf, 1.0, spec)?
    };

    let raw_se = if pre_scale == 1.0 {
        (sqrt_v_norm / nf) * dev_scale
    } else {
        ((sqrt_v_norm / nf) * inv_pre_scale) * dev_scale
    };
    if !raw_se.is_finite() || raw_se <= 0.0 {
        return Err(SoError::NumericalInstability(
            "hac_mean_test: non-positive or non-finite long-run variance".to_owned(),
        ));
    }

    let se = if small_sample_adjust {
        raw_se * (nf / (nf - 1.0)).sqrt()
    } else {
        raw_se
    };
    if !se.is_finite() || se <= 0.0 {
        return Err(SoError::NumericalInstability(
            "hac_mean_test: adjusted standard error is non-positive or non-finite".to_owned(),
        ));
    }

    let long_run_variance = (nf * se) * se;
    if !long_run_variance.is_finite() {
        return Err(SoError::NumericalInstability(
            "hac_mean_test: long-run variance overflowed finite precision".to_owned(),
        ));
    }
    let t_stat = mean / se;
    if !t_stat.is_finite() {
        return Err(SoError::NumericalInstability(
            "hac_mean_test: t-statistic overflowed finite precision".to_owned(),
        ));
    }
    let p_value = erfc(t_stat.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0);

    Ok(MeanHacResult {
        mean,
        se,
        t_stat,
        p_value,
        long_run_variance,
        bandwidth: meta.resolved_bandwidth,
        n,
    })
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use so_linalg::mean_estimate_parts;

    use super::*;
    use crate::estimate::Estimate;
    use crate::sample::Sample;

    /// Independent, unpruned textbook kernel formula (does NOT call `hac_kernel_weight`).
    fn textbook_kernel(kernel: HacKernel, z: f64) -> f64 {
        let az = z.abs();
        match kernel {
            HacKernel::Bartlett => (1.0 - az).max(0.0),
            HacKernel::Parzen => {
                if az <= 0.5 {
                    1.0 - 6.0 * az * az + 6.0 * az * az * az
                } else if az <= 1.0 {
                    2.0 * (1.0 - az).powi(3)
                } else {
                    0.0
                }
            }
            HacKernel::QuadraticSpectral => {
                let x = 1.2 * PI * az;
                if x < 1e-4 {
                    let x2 = x * x;
                    1.0 - x2 * (0.1 - x2 * (1.0 / 280.0 - x2 / 15_120.0))
                } else {
                    3.0 * (x.sin() / x - x.cos()) / (x * x)
                }
            }
        }
    }

    /// Independent textbook exact-accumulator HAC SE for an already-scaled contribution series `c`
    /// (does NOT share blocking, tiling, unrolling, or cancellation thresholds with `reduce.rs`).
    fn textbook_hac_se_from_contribs(
        contribs: &[f64],
        kernel: HacKernel,
        bw: f64,
        max_lag: usize,
    ) -> f64 {
        let n = contribs.len();
        if contribs.iter().all(|&v| v == 0.0) {
            return 0.0;
        }
        let g0 = so_linalg::sum_triple_products(contribs.iter().map(|&v| [v, v, 1.0])).unwrap();
        let mut weighted_terms = Vec::with_capacity(max_lag + 1);
        weighted_terms.push([1.0, g0, 1.0]);
        if bw > 0.0 {
            for lag in 1..=max_lag {
                let w = textbook_kernel(kernel, (lag as f64) / bw);
                if w == 0.0 {
                    continue;
                }
                let gl = so_linalg::sum_triple_products(
                    (lag..n).map(|t| [contribs[t], contribs[t - lag], 1.0]),
                )
                .unwrap();
                weighted_terms.push([2.0, w, gl]);
            }
        }
        let total = so_linalg::sum_triple_products(weighted_terms).unwrap();
        total.sqrt()
    }

    /// Independent textbook HAC mean test SE using two-pass compensated centering.
    fn textbook_hac_mean_se(
        x: &[f64],
        kernel: HacKernel,
        bw: f64,
        max_lag: usize,
        small_sample_adjust: bool,
    ) -> (f64, f64) {
        let n = x.len();
        let nf = n as f64;
        let anchor = x[0];
        let mut s = NeumaierSum::new();
        for &v in x {
            s.add(v - anchor);
        }
        let mean_off = s.sum() / nf;
        let mut r = NeumaierSum::new();
        for &v in x {
            r.add((v - anchor) - mean_off);
        }
        let delta = r.sum() / nf;
        let mean = (anchor + mean_off) + delta;
        let contribs: Vec<f64> = x
            .iter()
            .map(|&v| (((v - anchor) - mean_off) - delta) / nf)
            .collect();
        let raw_se = textbook_hac_se_from_contribs(&contribs, kernel, bw, max_lag);
        let se = if small_sample_adjust {
            raw_se * (nf / (nf - 1.0)).sqrt()
        } else {
            raw_se
        };
        (mean, se)
    }

    fn make_ar1_series(n: usize, phi: f64, shift: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        let mut state = 0.0_f64;
        #[allow(
            clippy::approx_constant,
            reason = "deterministic synthetic AR(1) test fixture frequency"
        )]
        for t in 0..n {
            let eps = ((t as f64) * 0.618_033_988_75).sin()
                + 0.4 * ((t as f64) * 1.414_213_562_37).cos()
                + 0.15 * ((t as f64) * 2.236_067_977_5).sin();
            state = phi * state + eps;
            out.push(shift + state);
        }
        out
    }

    #[test]
    fn hac_streaming_and_large_lag_match_textbook_across_kernels_and_tile_boundaries() {
        // 1. Multi-tile series (n = 1,037 crosses 4x256 tile boundaries + non-multiple-of-4 tail)
        //    covering L=0, L=1, L=10, L=17, L=64 (streaming ceiling), and L=70 (>64 large path).
        let x = make_ar1_series(1_037, 0.6, 1.5);
        let ids: Vec<i64> = (0..x.len()).map(|i| i as i64).collect();
        let sample = Sample::new(&ids, None)
            .unwrap()
            .with_time_axis(&ids)
            .unwrap();
        let parts = mean_estimate_parts(&x).unwrap();
        let est = Estimate::from_owned_contributions_two_part(
            &sample.rows(),
            parts.mean,
            parts.mean_lo,
            parts.err_bound,
            parts.contributions,
            "mean:ar1",
        )
        .unwrap();

        for kernel in [HacKernel::Bartlett, HacKernel::Parzen] {
            for lags in [0_usize, 1, 4, 10, 17, 64, 70] {
                let spec = HacSpec {
                    kernel,
                    bandwidth: HacBandwidth::FixedLags(lags),
                };
                let bw = if lags == 0 { 0.0 } else { (lags + 1) as f64 };
                let (ref_mean, ref_se_raw) = textbook_hac_mean_se(&x, kernel, bw, lags, false);
                let (_, ref_se_adj) = textbook_hac_mean_se(&x, kernel, bw, lags, true);

                let fast_raw = hac_mean_test(&x, spec, false).unwrap();
                let fast_adj = hac_mean_test(&x, spec, true).unwrap();
                let est_inf = est
                    .infer(&InferenceRequest::new(InferenceVcov::Hac(spec)))
                    .unwrap();

                assert!(
                    (fast_raw.mean - ref_mean).abs() <= 1e-14 * ref_mean.abs().max(1.0),
                    "mean mismatch for {kernel:?} L={lags}"
                );
                assert!(
                    (fast_raw.se - ref_se_raw).abs() <= 1e-14 * ref_se_raw,
                    "hac_mean_test raw SE mismatch for {kernel:?} L={lags}: got={}, ref={ref_se_raw}",
                    fast_raw.se
                );
                assert!(
                    (fast_adj.se - ref_se_adj).abs() <= 1e-14 * ref_se_adj,
                    "hac_mean_test adj SE mismatch for {kernel:?} L={lags}: got={}, ref={ref_se_adj}",
                    fast_adj.se
                );
                let est_se = est_inf.std_error.unwrap();
                assert!(
                    (est_se - ref_se_raw).abs() <= 1e-14 * ref_se_raw,
                    "Estimate::infer SE mismatch for {kernel:?} L={lags}: got={est_se}, ref={ref_se_raw}"
                );
            }
        }

        // 2. FixedBandwidth edge cases: bw=0.5 (max_lag=0), bw=1.0 (eff_max_lag=0 for Bartlett),
        //    and fractional bw=6.5.
        for bw in [0.5_f64, 1.0, 6.5] {
            for kernel in [HacKernel::Bartlett, HacKernel::Parzen] {
                let spec = HacSpec::with_bandwidth(kernel, bw);
                let max_lag = (bw.floor() as usize).min(x.len() - 1);
                let (_, ref_se) = textbook_hac_mean_se(&x, kernel, bw, max_lag, false);
                let fast = hac_mean_test(&x, spec, false).unwrap();
                let est_inf = est
                    .infer(&InferenceRequest::new(InferenceVcov::Hac(spec)))
                    .unwrap();
                assert!(
                    (fast.se - ref_se).abs() <= 1e-14 * ref_se,
                    "FixedBandwidth({bw}) {kernel:?} hac_mean_test mismatch"
                );
                assert!(
                    (est_inf.std_error.unwrap() - ref_se).abs() <= 1e-14 * ref_se,
                    "FixedBandwidth({bw}) {kernel:?} Estimate::infer mismatch"
                );
            }
        }

        // 3. QuadraticSpectral V7 Bochner PSD across both streaming (T=45 <= 65) and large-lag
        //    (T=260 > 65) regimes: must sum all 1..=T-1 observable lags without truncation.
        for t_len in [45_usize, 260] {
            let x_qs = make_ar1_series(t_len, -0.75, 0.5);
            let ids_qs: Vec<i64> = (0..t_len).map(|i| i as i64).collect();
            let s_qs = Sample::new(&ids_qs, None)
                .unwrap()
                .with_time_axis(&ids_qs)
                .unwrap();
            let p_qs = mean_estimate_parts(&x_qs).unwrap();
            let e_qs = Estimate::from_owned_contributions_two_part(
                &s_qs.rows(),
                p_qs.mean,
                p_qs.mean_lo,
                p_qs.err_bound,
                p_qs.contributions,
                "mean:qs",
            )
            .unwrap();
            let spec_qs = HacSpec {
                kernel: HacKernel::QuadraticSpectral,
                bandwidth: HacBandwidth::FixedLags(6),
            };
            let (_, ref_se) =
                textbook_hac_mean_se(&x_qs, HacKernel::QuadraticSpectral, 6.0, t_len - 1, false);
            let fast_qs = hac_mean_test(&x_qs, spec_qs, false).unwrap();
            let inf_qs = e_qs
                .infer(&InferenceRequest::new(InferenceVcov::Hac(spec_qs)))
                .unwrap();
            assert!(fast_qs.long_run_variance > 0.0);
            assert!(
                (fast_qs.se - ref_se).abs() <= 1e-13 * ref_se,
                "QS T={t_len} hac_mean_test mismatch: got={}, ref={ref_se}",
                fast_qs.se
            );
            assert!(
                (inf_qs.std_error.unwrap() - ref_se).abs() <= 1e-13 * ref_se,
                "QS T={t_len} Estimate::infer mismatch: got={}, ref={ref_se}",
                inf_qs.std_error.unwrap()
            );
        }

        // 4. Inspecting lazy LeafInfo after infer preserves exact centering diagnostics.
        let leaf = est.leaves().next().unwrap();
        assert!(!leaf.all_zero_contributions);
        assert!(leaf.centering_residual.abs() < 1e-13);
        assert!(leaf.relative_centering_residual.unwrap() < 1e-12);
    }

    #[test]
    fn hac_shift_invariance_extreme_scales_cancellation_subgroup_and_errors() {
        // 1. Exact-dyadic +1e7 / +2^24 / +2^48 shift invariance (zero input quantization) and
        //    continuous AR(1) +1e7 parity against quantized textbook reference.
        let base_dyadic: Vec<f64> = (0_usize..600)
            .map(|t| (((t * 17 + 3) % 31) as f64 - 15.0) * 0.25)
            .collect();
        let spec = HacSpec::newey_west(10);
        let dyadic_base_res = hac_mean_test(&base_dyadic, spec, false).unwrap();
        for shift in [1.0e7_f64, 16_777_216.0_f64, 2.0_f64.powi(48)] {
            let shifted: Vec<f64> = base_dyadic.iter().map(|&v| v + shift).collect();
            let shifted_res = hac_mean_test(&shifted, spec, false).unwrap();
            assert!(
                (shifted_res.se - dyadic_base_res.se).abs() <= 1e-14 * dyadic_base_res.se,
                "exact dyadic shift={shift:e} SE drift: got={}, base={}",
                shifted_res.se,
                dyadic_base_res.se
            );
        }

        let base = make_ar1_series(600, 0.55, 1.25);
        let base_res = hac_mean_test(&base, spec, false).unwrap();
        let x_1e7: Vec<f64> = base.iter().map(|&v| v + 1.0e7).collect();
        let (_, ref_1e7_se) = textbook_hac_mean_se(&x_1e7, HacKernel::Bartlett, 11.0, 10, false);
        let res_1e7 = hac_mean_test(&x_1e7, spec, false).unwrap();
        assert!(
            (res_1e7.se - ref_1e7_se).abs() <= 1e-14 * ref_1e7_se,
            "+1e7 shift mismatch vs quantized textbook ref: got={}, ref={ref_1e7_se}",
            res_1e7.se
        );
        assert!((res_1e7.se - base_res.se).abs() <= 1e-8 * base_res.se);
        // End-to-end Sample + mean_estimate_parts + Estimate::infer on +1e7 shifted data.
        let ids: Vec<i64> = (0..base.len()).map(|i| i as i64).collect();
        let sample = Sample::new(&ids, None)
            .unwrap()
            .with_time_axis(&ids)
            .unwrap();
        let p_1e7 = mean_estimate_parts(&x_1e7).unwrap();
        let e_1e7 = Estimate::from_owned_contributions_two_part(
            &sample.rows(),
            p_1e7.mean,
            p_1e7.mean_lo,
            p_1e7.err_bound,
            p_1e7.contributions,
            "mean:1e7",
        )
        .unwrap();
        let inf_1e7 = e_1e7
            .infer(&InferenceRequest::new(InferenceVcov::Hac(spec)))
            .unwrap();
        assert!((inf_1e7.std_error.unwrap() - ref_1e7_se).abs() <= 1e-14 * ref_1e7_se);

        // 2. Extreme normal scales (1e-140 and 1e140) and subnormal scale (2^-1030) preserve
        //    scale equivariance without overflow or underflow.
        for scale in [1.0e-140_f64, 1.0e140_f64] {
            let scaled: Vec<f64> = base.iter().map(|&v| v * scale).collect();
            let r_scaled = hac_mean_test(&scaled, spec, false).unwrap();
            let expected_se = base_res.se * scale;
            assert!(
                (r_scaled.se - expected_se).abs() <= 1e-13 * expected_se,
                "scale={scale:e}: got={:e}, expected={expected_se:e}",
                r_scaled.se
            );
        }
        let sub_scale = f64::from_bits(1_u64 << 44); // 2^-1030 (subnormal)
        assert!(sub_scale.is_subnormal());
        let sub_series: Vec<f64> = base_dyadic.iter().map(|&v| v * sub_scale).collect();
        let r_sub = hac_mean_test(&sub_series, spec, false).unwrap();
        let expected_sub_se = dyadic_base_res.se * sub_scale;
        assert!(r_sub.se.is_finite() && r_sub.se > 0.0);
        assert!(
            (r_sub.se - expected_sub_se).abs() <= 1e-9 * expected_sub_se,
            "subnormal scale 2^-1030: got={:e}, expected={expected_sub_se:e}",
            r_sub.se
        );

        // 3. Heavy-cancellation alternating series triggers exact compensated fallback cleanly.
        let mut alt = Vec::with_capacity(300);
        for t in 0_usize..300 {
            let sign = if t.is_multiple_of(2) { 1.0 } else { -1.0 };
            alt.push(sign + 1.0e-3 * ((t as f64) * 0.13).sin());
        }
        let spec_cancel = HacSpec::newey_west(12);
        let (_, ref_cancel_se) = textbook_hac_mean_se(&alt, HacKernel::Bartlett, 13.0, 12, false);
        let fast_cancel = hac_mean_test(&alt, spec_cancel, false).unwrap();
        assert!(
            (fast_cancel.se - ref_cancel_se).abs() <= 1e-13 * ref_cancel_se,
            "cancellation fallback mismatch: got={}, ref={ref_cancel_se}",
            fast_cancel.se
        );

        // 4. Zero-padding subgroup HAC and scrambled root timestamps match textbook exactly.
        let t_sub = 320usize;
        let sub_ids: Vec<i64> = (0..t_sub).map(|i| (i as i64) + 100).collect();
        let sub_ts: Vec<i64> = (0..t_sub).map(|i| (i as i64) * 10).collect();
        let s_sorted = Sample::new(&sub_ids, None)
            .unwrap()
            .with_time_axis(&sub_ts)
            .unwrap();
        let mask: Vec<bool> = (0..t_sub).map(|t| t % 3 != 1).collect();
        let kept_rows = s_sorted.rows().filter(&mask).unwrap();
        let y_sub = make_ar1_series(kept_rows.len(), 0.5, 2.0);
        let p_sub = mean_estimate_parts(&y_sub).unwrap();
        let mut zero_padded = vec![0.0_f64; t_sub];
        let mut local_k = 0usize;
        for (t, &keep) in mask.iter().enumerate() {
            if keep {
                zero_padded[t] = p_sub.contributions[local_k];
                local_k += 1;
            }
        }
        let est_sub = Estimate::from_owned_contributions_two_part(
            &kept_rows,
            p_sub.mean,
            p_sub.mean_lo,
            p_sub.err_bound,
            p_sub.contributions,
            "mean:subgroup",
        )
        .unwrap();
        let ref_sub_se = textbook_hac_se_from_contribs(&zero_padded, HacKernel::Bartlett, 9.0, 8);
        let inf_sub = est_sub
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(8),
            )))
            .unwrap();
        assert!((inf_sub.std_error.unwrap() - ref_sub_se).abs() <= 1e-14 * ref_sub_se);

        // Scrambled root timestamp order must yield identical HAC SE.
        let perm: Vec<usize> = (0..t_sub).rev().collect();
        let scr_ids: Vec<i64> = perm.iter().map(|&i| sub_ids[i]).collect();
        let scr_ts: Vec<i64> = perm.iter().map(|&i| sub_ts[i]).collect();
        let scr_contribs: Vec<f64> = perm.iter().map(|&i| zero_padded[i]).collect();
        let s_scr = Sample::new(&scr_ids, None)
            .unwrap()
            .with_time_axis(&scr_ts)
            .unwrap();
        let est_scr =
            Estimate::from_contributions(&s_scr.rows(), p_sub.mean, &scr_contribs, "scr").unwrap();
        let inf_scr = est_scr
            .infer(&InferenceRequest::new(InferenceVcov::Hac(
                HacSpec::newey_west(8),
            )))
            .unwrap();
        assert!((inf_scr.std_error.unwrap() - ref_sub_se).abs() <= 1e-14 * ref_sub_se);

        // 5. Validation & error rejections: L >= n, constant series, n < 2, NaN, ±Inf.
        assert!(matches!(
            hac_mean_test(&[1.0, 2.0, 3.0], HacSpec::newey_west(3), false),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            hac_mean_test(&[4.2; 32], HacSpec::newey_west(2), false),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            hac_mean_test(&[1.0], HacSpec::newey_west(0), false),
            Err(SoError::InsufficientObservations { .. })
        ));
        let mut with_nan = base.clone();
        with_nan[123] = f64::NAN;
        assert!(matches!(
            hac_mean_test(&with_nan, spec, false),
            Err(SoError::NonFiniteInput { index: 123, .. })
        ));
        let mut with_inf = base.clone();
        with_inf[599] = f64::INFINITY;
        assert!(matches!(
            hac_mean_test(&with_inf, spec, false),
            Err(SoError::NonFiniteInput { index: 599, .. })
        ));
        let mut with_ninf = base;
        with_ninf[0] = f64::NEG_INFINITY;
        assert!(matches!(
            hac_mean_test(&with_ninf, spec, false),
            Err(SoError::NonFiniteInput { index: 0, .. })
        ));
    }
}
