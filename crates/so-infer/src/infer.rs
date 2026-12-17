//! Pointwise first-order normal inference ([`Inference`]) and audit trail ([`Explanation`]).

use std::collections::HashSet;
use std::f64::consts::{FRAC_1_SQRT_2, LN_2};

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, HacKernel, SoError, SoResult, VcovKind, validate_finite_slice};
use so_linalg::{accurate_mean, dd_add_with_err};
use so_special::{NeumaierSum, erfc, log_norm_sf, ndtri_exp, norm_isf};

use crate::estimate::{EstimateInner, LeafInfo, LeafRecord};
use crate::evidence::{CheckOutcome, EvidenceReport, UnverifiedAssumption, VerifiedCheck};
use crate::reduce::{
    ClusterScratch, HacReductionMeta, exact_pow2_scale, reduce_hac_1d_normalized, reduce_se_inner,
    reduce_se_with_meta, validate_design_inner, validate_hac_spec_for_periods,
};

const REFERENCE_LAW: &str = "asymptotic normal (pointwise, two-sided, first-order)";
const CORRECTION_HC0: &str = "none (raw HC0; no finite-sample adjustment)";
const CORRECTION_CR0: &str = "none (raw one-way CR0; no finite-sample adjustment)";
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

/// Supported variance designs for first-order inference on an [`crate::Estimate`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InferenceVcov {
    /// White (1980) heteroskedasticity-consistent variance (`HC0`), no small-sample scaling.
    Hc0,
    /// One-way cluster-robust variance (`CR0`), no small-sample scaling.
    Cr0,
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
            Self::Hac(_) => "HAC",
            Self::DriscollKraay(_) => "Driscoll-Kraay",
        }
    }
}

/// Request configuring variance design, significance level, and two-sided point null
/// for [`crate::Estimate::infer`] and [`crate::Estimate::explain`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferenceRequest {
    /// Requested variance estimator (`Hc0`, `Cr0`, `Hac`, or `DriscollKraay`).
    pub vcov: InferenceVcov,
    /// Two-sided significance level in `(0, 1)` (default `0.05`).
    pub alpha: f64,
    /// Hypothesized two-sided point null $h_0$ (default `0.0`).
    pub null: f64,
}

impl InferenceRequest {
    /// Create a request with explicit variance design and defaults `alpha = 0.05`, `null = 0.0`.
    #[inline]
    #[must_use]
    pub const fn new(vcov: InferenceVcov) -> Self {
        Self {
            vcov,
            alpha: 0.05,
            null: 0.0,
        }
    }

    /// Translate a general [`VcovKind`] into an [`InferenceRequest`], explicitly rejecting
    /// unsupported covariance modes (including finite-sample corrected clustering).
    ///
    /// Never interprets `VcovKind::Clustered.groups` as a cluster membership vector.
    /// Maps `VcovKind::HAC { kernel, lags }` and `VcovKind::DriscollKraay { lags }` (`Bartlett`)
    /// using `FixedLags(l)` for `Some(l)` and `AutoAndrews1991` for `None`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] for any variant other than `VcovKind::HC0`,
    /// `VcovKind::Clustered { small_sample_correction: false, .. }`, `VcovKind::HAC`, or
    /// `VcovKind::DriscollKraay`.
    pub fn from_vcov_kind(kind: VcovKind) -> SoResult<Self> {
        match kind {
            VcovKind::HC0 => Ok(Self::new(InferenceVcov::Hc0)),
            VcovKind::Clustered {
                small_sample_correction: false,
                ..
            } => Ok(Self::new(InferenceVcov::Cr0)),
            VcovKind::HAC { kernel, lags } => {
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
                "so-infer supports raw HC0, uncorrected one-way CR0, HAC, and Driscoll-Kraay; got {other}"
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

fn validate_request(req: &InferenceRequest) -> SoResult<f64> {
    if !req.alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if req.alpha <= 0.0 || req.alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "InferenceRequest::alpha must lie strictly in (0, 1), got {}",
            req.alpha
        )));
    }
    if !req.null.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "null".to_owned(),
            index: 0,
        });
    }

    // Positive two-sided normal critical value z = Phi^{-1}(1 - alpha/2) = -Phi^{-1}(alpha/2).
    // Use `norm_isf(alpha * 0.5)` in normal range and `-ndtri_exp(ln(alpha) - ln(2))` when
    // `alpha * 0.5` enters the subnormal range or underflows to 0.
    let half = req.alpha * 0.5;
    let z = if half >= f64::MIN_POSITIVE {
        norm_isf(half)
    } else {
        -ndtri_exp(req.alpha.ln() - LN_2)
    };
    if !z.is_finite() || z <= 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "could not compute finite positive normal critical value for alpha={:e}",
            req.alpha
        )));
    }
    Ok(z)
}

fn evaluate_denominators(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    z_crit: f64,
    scratch: &mut ClusterScratch,
) -> SoResult<Vec<DenominatorCheck>> {
    let mut checks = Vec::with_capacity(inner.denominators().len());
    for denom in inner.denominators() {
        let denom_se = reduce_se_inner(denom, vcov, scratch)?;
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
}

fn evaluate_inference(
    inner: &EstimateInner,
    req: &InferenceRequest,
) -> SoResult<EvaluatedInference> {
    let z_crit = validate_request(req)?;
    let union_active_clusters = validate_design_inner(inner, req.vcov)?;

    let mut scratch = ClusterScratch::default();
    let denominator_checks = evaluate_denominators(inner, req.vcov, z_crit, &mut scratch)?;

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
        });
    }

    let (se, hac_meta) = reduce_se_with_meta(inner, req.vcov, &mut scratch)?;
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
    match req.vcov {
        InferenceVcov::Hc0 => {}
        InferenceVcov::Cr0 => {
            checked_inputs.push(format!(
                "one-way cluster labels verified: >= 2 active clusters per participating leaf and {} active clusters on union support",
                union_active_clusters.unwrap_or(0)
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
        InferenceVcov::Hc0 | InferenceVcov::Cr0 => None,
    };
    let evidence_snapshot = FirstOrderEvidenceSnapshot {
        status: evaluated.inference.status,
        std_error: evaluated.inference.std_error,
        conf_int: evaluated.inference.conf_int,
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

    // Single fused pass for finiteness detection, range, and initial sum.
    let mut min_x = x[0];
    let mut max_x = x[0];
    let mut sum_x = 0.0_f64;
    for &v in x {
        if v < min_x {
            min_x = v;
        }
        if v > max_x {
            max_x = v;
        }
        sum_x += v;
    }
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
        let mut r_sum = 0.0_f64;
        for &v in x {
            r_sum += v - m0;
        }
        let d = r_sum / nf;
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

    let fill_norm = |dst: &mut [f64]| {
        if pre_scale == 1.0 && anchor == 0.0 && dev_scale >= f64::MIN_POSITIVE {
            let inv_dev_scale = 1.0 / dev_scale;
            for (slot, &xi) in dst.iter_mut().zip(x.iter()) {
                *slot = ((xi - mu0) - delta) * inv_dev_scale;
            }
        } else if pre_scale == 1.0 && dev_scale >= f64::MIN_POSITIVE {
            let inv_dev_scale = 1.0 / dev_scale;
            for (slot, &xi) in dst.iter_mut().zip(x.iter()) {
                *slot = (((xi - anchor) - mu0) - delta) * inv_dev_scale;
            }
        } else if pre_scale == 1.0 {
            for (slot, &xi) in dst.iter_mut().zip(x.iter()) {
                *slot = (((xi - anchor) - mu0) - delta) / dev_scale;
            }
        } else {
            for (slot, &xi) in dst.iter_mut().zip(x.iter()) {
                *slot = (((xi * pre_scale - anchor) - mu0) - delta) / dev_scale;
            }
        }
    };

    // Single equilibrated buffer (0 heap allocations for n <= 512). Pass dimensionless scale = 1.0
    // so sqrt(v_norm) = O(sqrt(n)) is divided by n before multiplying dev_scale, preventing
    // premature subnormal underflow on dev_scale / n.
    let (sqrt_v_norm, meta) = if n <= STACK_SMALL {
        let mut buf = [0.0_f64; STACK_SMALL];
        let slice = &mut buf[..n];
        fill_norm(slice);
        reduce_hac_1d_normalized(slice, 1.0, spec)?
    } else if n <= STACK_CAP {
        let mut buf = [0.0_f64; STACK_CAP];
        let slice = &mut buf[..n];
        fill_norm(slice);
        reduce_hac_1d_normalized(slice, 1.0, spec)?
    } else {
        let mut buf = vec![0.0_f64; n];
        fill_norm(&mut buf);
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
