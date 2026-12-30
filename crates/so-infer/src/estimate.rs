//! Composable scalar [`Estimate`] carrying private root-aligned signed unit contributions,
//! bounded expression labels, $O(1)$ cloning, accurate first-order quotient/product rules,
//! and object-identity denominator tracking.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use so_core::{MissingPolicy, SoError, SoResult, Weights, validate_finite_slice};
use so_linalg::{
    dd_add_with_err, l2_norm, mean_estimate_parts, neumaier_sum, pow2_exponent, scale_by_pow2_exp,
    sterbenz_anchor, two_prod, two_sum,
};

use crate::evidence::{
    CheckOutcome, EvidenceReport, RESERVED_KERNEL_ASSUMPTION_CODES, RESERVED_KERNEL_CHECK_CODES,
    UnverifiedAssumption, VerifiedCheck,
};
use crate::infer::{Explanation, Inference, InferenceRequest};
use crate::sample::{RowOrder, Rows, SampleInner};
use crate::stage::StageIdentity;
use crate::support::Support;

/// Hard upper bound (in UTF-8 bytes) for generated composite expression labels.
///
/// Labels are descriptive previews only and never carry identity, history, or diagnostics.
const MAX_COMPOSITE_LABEL_BYTES: usize = 128;

/// Exact power of 2 ($2^{-600}$) used to scale extreme vectors when computing the
/// scale-free relative centering diagnostic $|\sum c_i| / \|c\|_2$.
const REL_CENTER_SCALE_DOWN: f64 = f64::from_bits(((1023 - 600) as u64) << 52);

/// Category of a producer-declared one-way CR0 restriction on a participating leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Cr0RestrictionKind {
    /// Target estimand lacks independent multi-cluster support (`InsufficientObservations`).
    InsufficientIndependentClusters {
        /// Effective number of independent clusters supporting the target estimand (`< 2`).
        effective_clusters: usize,
    },
    /// Leave-one-cluster-out estimability could not be resolved numerically (`NumericalInstability`).
    NumericalUncertainty,
}

/// Producer-declared restriction preventing one-way CR0 inference on a participating leaf.
///
/// Restrictions are stored on leaf provenance and enforced lazily only when CR0 inference
/// or explanation is requested, leaving point estimates and HC0 unaffected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cr0Restriction {
    /// Human-readable reason why CR0 is unsupported for this leaf (e.g., target estimand
    /// depends structurally on a single cluster, or leave-one-cluster-out rank is ambiguous).
    pub reason: String,
    /// Structured category determining the error reported on CR0 requests without fabricating
    /// an effective cluster count when numerical resolution is uncertain.
    pub kind: Cr0RestrictionKind,
}

impl Cr0Restriction {
    /// Return the effective independent cluster count if this restriction reflects structural
    /// insufficient-cluster support, or `None` for numerical uncertainty.
    #[inline]
    #[must_use]
    pub const fn effective_clusters(&self) -> Option<usize> {
        match self.kind {
            Cr0RestrictionKind::InsufficientIndependentClusters { effective_clusters } => {
                Some(effective_clusters)
            }
            Cr0RestrictionKind::NumericalUncertainty => None,
        }
    }
}

/// Immutable provenance metadata recorded for each participating leaf estimator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeafInfo {
    /// Descriptive producer label (not used for identity).
    pub label: String,
    /// Number of selected units $m_j$ in this leaf's declared support.
    pub selected_count: usize,
    /// Exact/compensated sum $\sum_{i \in S_j} c_{ij}$ of signed contributions (diagnostic only;
    /// never silently subtracted).
    pub centering_residual: f64,
    /// Scale-free centering ratio $|\sum_i c_{ij}| / \|c_j\|_2$ (bounded by $\sqrt{m_j}$),
    /// or `None` when every contribution is exact zero.
    pub relative_centering_residual: Option<f64>,
    /// `true` if every root-aligned contribution of this leaf is exact `0.0`.
    pub all_zero_contributions: bool,
    /// Distinct root clusters represented in this leaf's support, when clusters exist.
    pub active_clusters: Option<usize>,
    /// Optional producer-declared CR0 design restriction enforced lazily on CR0 requests.
    pub cr0_restriction: Option<Cr0Restriction>,
    /// Distinct second-axis root clusters represented in this leaf's support, when attached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_second_clusters: Option<usize>,
    /// Optional producer-declared second-axis CR0 design restriction enforced lazily on
    /// two-way cluster requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_cr0_restriction: Option<Cr0Restriction>,
}

fn empty_verified_checks() -> Arc<[VerifiedCheck]> {
    static EMPTY: OnceLock<Arc<[VerifiedCheck]>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

fn empty_unverified_assumptions() -> Arc<[UnverifiedAssumption]> {
    static EMPTY: OnceLock<Arc<[UnverifiedAssumption]>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from([])))
}

#[inline]
const fn check_outcome_rank(outcome: CheckOutcome) -> u8 {
    match outcome {
        CheckOutcome::Passed => 0,
        CheckOutcome::Warning => 1,
        CheckOutcome::Withheld => 2,
    }
}

fn merge_verified_checks_by_code(
    lhs: &[VerifiedCheck],
    rhs: &[VerifiedCheck],
) -> Arc<[VerifiedCheck]> {
    let mut merged: Vec<VerifiedCheck> = Vec::with_capacity(lhs.len() + rhs.len());
    for item in lhs.iter().chain(rhs.iter()) {
        if let Some(existing) = merged.iter_mut().find(|c| c.code == item.code) {
            let new_rank = check_outcome_rank(item.outcome);
            let cur_rank = check_outcome_rank(existing.outcome);
            if new_rank > cur_rank || (new_rank == cur_rank && item.detail < existing.detail) {
                existing.outcome = item.outcome;
                existing.detail.clone_from(&item.detail);
            }
        } else {
            merged.push(item.clone());
        }
    }
    merged.sort_by(|a, b| a.code.cmp(&b.code));
    Arc::from(merged)
}

fn merge_unverified_assumptions_by_code(
    lhs: &[UnverifiedAssumption],
    rhs: &[UnverifiedAssumption],
) -> Arc<[UnverifiedAssumption]> {
    let mut merged: Vec<UnverifiedAssumption> = Vec::with_capacity(lhs.len() + rhs.len());
    for item in lhs.iter().chain(rhs.iter()) {
        if let Some(existing) = merged.iter_mut().find(|a| a.code == item.code) {
            if (&item.domain_scope, &item.statement) < (&existing.domain_scope, &existing.statement)
            {
                existing.domain_scope.clone_from(&item.domain_scope);
                existing.statement.clone_from(&item.statement);
            }
        } else {
            merged.push(item.clone());
        }
    }
    merged.sort_by(|a, b| a.code.cmp(&b.code));
    Arc::from(merged)
}

/// Backing storage for [`LeafRecord`]'s [`LeafInfo`], deferring exact centering-residual
/// and relative-norm diagnostics until [`LeafRecord::info`] is inspected whenever
/// `m * max_abs` is finite (so the exact contribution sum is guaranteed overflow-free).
enum LeafInfoState {
    Eager(LeafInfo),
    Lazy {
        label: String,
        selected_count: usize,
        active_clusters: Option<usize>,
        cr0_restriction: Option<Cr0Restriction>,
        active_second_clusters: Option<usize>,
        second_cr0_restriction: Option<Cr0Restriction>,
        contributions: Arc<Vec<f64>>,
        computed: OnceLock<LeafInfo>,
    },
}

impl LeafInfoState {
    #[inline]
    fn info(&self) -> &LeafInfo {
        match self {
            Self::Eager(info) => info,
            Self::Lazy {
                label,
                selected_count,
                active_clusters,
                cr0_restriction,
                active_second_clusters,
                second_cr0_restriction,
                contributions,
                computed,
            } => computed.get_or_init(|| {
                let slice = contributions.as_slice();
                let centering_residual = neumaier_sum(slice).unwrap_or(0.0);
                let (all_zero_contributions, relative_centering_residual) =
                    compute_relative_centering(slice, centering_residual);
                LeafInfo {
                    label: label.clone(),
                    selected_count: *selected_count,
                    centering_residual,
                    relative_centering_residual,
                    all_zero_contributions,
                    active_clusters: *active_clusters,
                    cr0_restriction: cr0_restriction.clone(),
                    active_second_clusters: *active_second_clusters,
                    second_cr0_restriction: second_cr0_restriction.clone(),
                }
            }),
        }
    }

    #[inline]
    fn label(&self) -> &str {
        match self {
            Self::Eager(info) => info.label.as_str(),
            Self::Lazy { label, .. } => label.as_str(),
        }
    }

    #[inline]
    fn active_clusters(&self) -> Option<usize> {
        match self {
            Self::Eager(info) => info.active_clusters,
            Self::Lazy {
                active_clusters, ..
            } => *active_clusters,
        }
    }

    #[inline]
    fn cr0_restriction(&self) -> Option<&Cr0Restriction> {
        match self {
            Self::Eager(info) => info.cr0_restriction.as_ref(),
            Self::Lazy {
                cr0_restriction, ..
            } => cr0_restriction.as_ref(),
        }
    }

    #[inline]
    fn active_second_clusters(&self) -> Option<usize> {
        match self {
            Self::Eager(info) => info.active_second_clusters,
            Self::Lazy {
                active_second_clusters,
                ..
            } => *active_second_clusters,
        }
    }

    #[inline]
    fn second_cr0_restriction(&self) -> Option<&Cr0Restriction> {
        match self {
            Self::Eager(info) => info.second_cr0_restriction.as_ref(),
            Self::Lazy {
                second_cr0_restriction,
                ..
            } => second_cr0_restriction.as_ref(),
        }
    }

    fn with_merged_cr0_restriction(&self, restriction: Cr0Restriction) -> Self {
        match self {
            Self::Eager(info) => {
                let mut updated = info.clone();
                updated.cr0_restriction = Some(merge_cr0_restriction(
                    updated.cr0_restriction.as_ref(),
                    restriction,
                ));
                Self::Eager(updated)
            }
            Self::Lazy {
                label,
                selected_count,
                active_clusters,
                cr0_restriction,
                active_second_clusters,
                second_cr0_restriction,
                contributions,
                ..
            } => Self::Lazy {
                label: label.clone(),
                selected_count: *selected_count,
                active_clusters: *active_clusters,
                cr0_restriction: Some(merge_cr0_restriction(cr0_restriction.as_ref(), restriction)),
                active_second_clusters: *active_second_clusters,
                second_cr0_restriction: second_cr0_restriction.clone(),
                contributions: Arc::clone(contributions),
                computed: OnceLock::new(),
            },
        }
    }

    fn with_merged_second_cr0_restriction(&self, restriction: Cr0Restriction) -> Self {
        match self {
            Self::Eager(info) => {
                let mut updated = info.clone();
                updated.second_cr0_restriction = Some(merge_cr0_restriction(
                    updated.second_cr0_restriction.as_ref(),
                    restriction,
                ));
                Self::Eager(updated)
            }
            Self::Lazy {
                label,
                selected_count,
                active_clusters,
                cr0_restriction,
                active_second_clusters,
                second_cr0_restriction,
                contributions,
                ..
            } => Self::Lazy {
                label: label.clone(),
                selected_count: *selected_count,
                active_clusters: *active_clusters,
                cr0_restriction: cr0_restriction.clone(),
                active_second_clusters: *active_second_clusters,
                second_cr0_restriction: Some(merge_cr0_restriction(
                    second_cr0_restriction.as_ref(),
                    restriction,
                )),
                contributions: Arc::clone(contributions),
                computed: OnceLock::new(),
            },
        }
    }
}

/// Internal provenance entry pairing an immutable deduplication identity token with [`LeafInfo`].
///
/// Regular single-stage leaves allocate a fresh identity token per leaf construction. Multiple
/// upstream pullbacks emitted by the same fitted stage share one [`StageIdentity`] token so
/// [`merge_leaves`] deduplicates the upstream audit entry while lattice-merging any
/// direction-specific CR0 restrictions and retaining conservative centering bounds.
#[derive(Clone)]
pub(crate) struct LeafRecord {
    identity: Arc<()>,
    info: Arc<LeafInfoState>,
    is_upstream_pullback: bool,
    verified_checks: Arc<[VerifiedCheck]>,
    unverified_assumptions: Arc<[UnverifiedAssumption]>,
}

impl LeafRecord {
    #[inline]
    pub(crate) fn info(&self) -> &LeafInfo {
        self.info.info()
    }

    #[inline]
    pub(crate) fn label(&self) -> &str {
        self.info.label()
    }

    #[inline]
    pub(crate) fn active_clusters(&self) -> Option<usize> {
        self.info.active_clusters()
    }

    #[inline]
    pub(crate) fn cr0_restriction(&self) -> Option<&Cr0Restriction> {
        self.info.cr0_restriction()
    }

    #[inline]
    pub(crate) fn active_second_clusters(&self) -> Option<usize> {
        self.info.active_second_clusters()
    }

    #[inline]
    pub(crate) fn second_cr0_restriction(&self) -> Option<&Cr0Restriction> {
        self.info.second_cr0_restriction()
    }

    #[inline]
    pub(crate) fn is_upstream_pullback(&self) -> bool {
        self.is_upstream_pullback
    }

    #[inline]
    pub(crate) fn verified_checks(&self) -> &[VerifiedCheck] {
        &self.verified_checks
    }

    #[inline]
    pub(crate) fn unverified_assumptions(&self) -> &[UnverifiedAssumption] {
        &self.unverified_assumptions
    }
}

/// Shared immutable node backing an [`Estimate`].
///
/// The allocation address of `Arc<EstimateInner>` defines object identity for $O(1)$
/// cloning and exact random-denominator deduplication (distinguishing `d` from `d - 9`
/// even when they share the exact same contribution buffer).
pub(crate) struct EstimateInner {
    sample: Arc<SampleInner>,
    value: f64,
    value_lo: f64,
    value_err_bound: f64,
    contributions: Arc<Vec<f64>>,
    support: Support,
    leaves: Arc<[LeafRecord]>,
    denominators: Arc<[Arc<EstimateInner>]>,
    label: Arc<str>,
}

impl EstimateInner {
    #[inline]
    pub(crate) fn sample(&self) -> &SampleInner {
        &self.sample
    }

    #[inline]
    pub(crate) fn sample_arc(&self) -> &Arc<SampleInner> {
        &self.sample
    }

    #[inline]
    pub(crate) fn value(&self) -> f64 {
        self.value
    }

    #[inline]
    pub(crate) fn value_lo(&self) -> f64 {
        self.value_lo
    }

    #[inline]
    pub(crate) fn value_err_bound(&self) -> f64 {
        self.value_err_bound
    }

    #[inline]
    pub(crate) fn label(&self) -> &str {
        &self.label
    }

    #[inline]
    pub(crate) fn contributions(&self) -> &[f64] {
        &self.contributions
    }

    #[inline]
    pub(crate) fn support(&self) -> &Support {
        &self.support
    }

    #[inline]
    pub(crate) fn leaves(&self) -> &[LeafRecord] {
        &self.leaves
    }

    #[inline]
    pub(crate) fn denominators(&self) -> &[Arc<EstimateInner>] {
        &self.denominators
    }

    #[inline]
    pub(crate) fn active_clusters(&self) -> Option<usize> {
        self.sample
            .count_clusters_in_indices(self.support.iter_ones())
    }

    #[inline]
    pub(crate) fn active_second_clusters(&self) -> Option<usize> {
        self.sample
            .count_second_clusters_in_indices(self.support.iter_ones())
    }

    #[inline]
    pub(crate) fn active_cluster_intersections(&self) -> Option<usize> {
        self.sample
            .count_cluster_intersections_in_indices(self.support.iter_ones())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal constructor for joint linear_contrast preserving two-part precision and merged provenance"
    )]
    pub(crate) fn from_composed_parts(
        sample: Arc<SampleInner>,
        value: f64,
        value_lo: f64,
        value_err_bound: f64,
        contributions: Vec<f64>,
        support: Support,
        leaves: Arc<[LeafRecord]>,
        denominators: Arc<[Arc<EstimateInner>]>,
        label: String,
    ) -> Estimate {
        Estimate {
            inner: Arc::new(Self {
                sample,
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(contributions),
                support,
                leaves,
                denominators,
                label: Arc::from(label),
            }),
        }
    }
}

/// Composable scalar statistical estimate with private root-aligned signed contributions.
///
/// Cloning an [`Estimate`] is strictly $O(1)$ (a single `Arc` clone with zero heap
/// allocations). Dropping the originating [`crate::Sample`] or [`Rows`] leaves existing
/// estimates valid.
#[derive(Clone)]
pub struct Estimate {
    pub(crate) inner: Arc<EstimateInner>,
}

impl fmt::Debug for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Estimate")
            .field("label", &self.label())
            .field("value", &self.value())
            .field("n_root", &self.n_root())
            .field("support_len", &self.support_len())
            .field("n_leaves", &self.inner.leaves.len())
            .field("n_denominators", &self.inner.denominators.len())
            .finish()
    }
}

/// Exact binary64 decomposition $x = m \cdot 2^e$ with $m = 0$ if $x = 0$, else
/// $0.5 \le |m| < 1$. Handles subnormals without rounding error.
#[inline]
fn frexp_f64(x: f64) -> (f64, i32) {
    if x == 0.0 {
        return (0.0, 0);
    }
    let e = pow2_exponent(x) + 1;
    (scale_by_pow2_exp(x, -e), e)
}

/// Accurate double-double quotient `(n_hi + n_lo) / (d_hi + d_lo)` for normalized mantissas
/// `0.25 <= d_hi < 1.0`.
#[inline]
fn dd_div(n_hi: f64, n_lo: f64, d_hi: f64, d_lo: f64) -> f64 {
    let q_hi = n_hi / d_hi;
    let rem = q_hi.mul_add(-d_hi, n_hi) + n_lo - q_hi * d_lo;
    q_hi + rem / d_hi
}

/// Safe exponent-aligned positive magnitude multiplication `a * b` failing on overflow.
fn safe_mul_nonneg(a: f64, b: f64, op: &str) -> SoResult<f64> {
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let prod = a * b;
    if prod.is_finite() {
        return Ok(prod);
    }
    Err(SoError::NumericalInstability(format!(
        "Estimate::{op}: scalar error bound overflowed to non-finite value"
    )))
}

/// Safe exponent-aligned positive magnitude division `a / b` (`b > 0`) failing on overflow.
fn safe_div_pos(a: f64, b: f64, op: &str) -> SoResult<f64> {
    if a == 0.0 {
        return Ok(0.0);
    }
    let (ma, ea) = frexp_f64(a);
    let (mb, eb) = frexp_f64(b);
    let q = scale_by_pow2_exp(ma / mb, ea - eb);
    if !q.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: scalar error bound overflowed to non-finite value"
        )));
    }
    Ok(q)
}

/// Multiply two normalized two-part scalars `(a_hi + a_lo) * (b_hi + b_lo)` while propagating
/// input error bounds `(a_err, b_err)` and bounding any discarded 3rd-order tail.
fn dd_mul_with_err(
    a_hi: f64,
    a_lo: f64,
    a_err: f64,
    b_hi: f64,
    b_lo: f64,
    b_err: f64,
    op: &str,
) -> SoResult<((f64, f64), f64)> {
    let prop_err = safe_mul_nonneg(a_err, b_hi.abs() + b_lo.abs(), op)?
        + safe_mul_nonneg(b_err, a_hi.abs() + a_lo.abs(), op)?
        + safe_mul_nonneg(a_err, b_err, op)?;
    if !prop_err.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: scalar error bound overflowed"
        )));
    }
    if a_hi == 0.0 || b_hi == 0.0 {
        return Ok(((0.0, 0.0), prop_err));
    }

    let (ma, ea) = frexp_f64(a_hi);
    let (mb, eb) = frexp_f64(b_hi);
    let ma_lo = scale_by_pow2_exp(a_lo, -ea);
    let mb_lo = scale_by_pow2_exp(b_lo, -eb);
    let a_lo_dropped = if a_lo != 0.0 && ma_lo == 0.0 {
        safe_mul_nonneg(a_lo.abs(), b_hi.abs(), op)?
    } else {
        0.0
    };
    let b_lo_dropped = if b_lo != 0.0 && mb_lo == 0.0 {
        safe_mul_nonneg(b_lo.abs(), a_hi.abs(), op)?
    } else {
        0.0
    };

    let (p_hi, p_lo) = two_prod(ma, mb);
    let (c1_hi, c1_lo) = two_prod(ma, mb_lo);
    let (c2_hi, c2_lo) = two_prod(ma_lo, mb);
    let c3 = ma_lo * mb_lo;

    let ((t1_hi, t1_lo), e1) = dd_add_with_err(p_hi, p_lo, c1_hi, c1_lo)?;
    let ((t2_hi, t2_lo), e2) = dd_add_with_err(t1_hi, t1_lo, c2_hi, c2_lo)?;
    let ((m_hi, m_lo), e3) = dd_add_with_err(t2_hi, t2_lo, c3, 0.0)?;
    let mant_err = e1 + e2 + e3 + f64::EPSILON * c3.abs();

    let net_exp = ea + eb;
    let mut res_hi = scale_by_pow2_exp(m_hi, net_exp);
    if !res_hi.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: point estimate product is non-finite"
        )));
    }
    let mut res_lo = scale_by_pow2_exp(m_lo, net_exp);
    if !res_lo.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: point estimate low limb is non-finite"
        )));
    }
    let mut step_err = scale_by_pow2_exp(mant_err, net_exp) + a_lo_dropped + b_lo_dropped;
    if (m_hi != 0.0 && res_hi == 0.0) || (m_lo != 0.0 && res_lo == 0.0) {
        step_err += f64::from_bits(1);
    }
    if res_hi == 0.0 {
        res_hi = 0.0;
        res_lo = 0.0;
    }
    let total_err = prop_err + step_err;
    if !total_err.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: scalar error bound overflowed"
        )));
    }
    Ok(((res_hi, res_lo), total_err))
}

/// Divide two normalized two-part scalars `(a_hi + a_lo) / (b_hi + b_lo)` (`b_hi != 0`)
/// to ~106-bit accuracy while propagating input error bounds and bounding any 3rd-order tail.
fn dd_div_with_err(
    a_hi: f64,
    a_lo: f64,
    a_err: f64,
    b_hi: f64,
    b_lo: f64,
    b_err: f64,
    op: &str,
) -> SoResult<((f64, f64), f64)> {
    let abs_b = b_hi.abs();
    if 2.0 * b_err >= abs_b {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: denominator scalar error bound ({b_err:.3e}) exceeds half of |b| ({abs_b:.3e})"
        )));
    }
    if a_hi == 0.0 {
        let prop_err = safe_div_pos(a_err, abs_b - b_err, op)?;
        return Ok(((0.0, 0.0), prop_err));
    }

    let (ma, ea) = frexp_f64(a_hi);
    let (mb, eb) = frexp_f64(b_hi);
    let ma_lo = scale_by_pow2_exp(a_lo, -ea);
    let mb_lo = scale_by_pow2_exp(b_lo, -eb);
    let a_lo_dropped = if a_lo != 0.0 && ma_lo == 0.0 {
        safe_div_pos(a_lo.abs(), abs_b, op)?
    } else {
        0.0
    };
    let b_lo_dropped = if b_lo != 0.0 && mb_lo == 0.0 {
        let ratio_est = scale_by_pow2_exp((ma / mb).abs(), ea - eb);
        safe_div_pos(safe_mul_nonneg(ratio_est, b_lo.abs(), op)?, abs_b, op)?
    } else {
        0.0
    };

    // Three-step Karp-Markstein / Bailey quotient on normalized mantissas (0.5 <= |ma|, |mb| < 1).
    let q1 = ma / mb;
    let (p1_hi, p1_lo) = two_prod(q1, mb);
    let ((r1_hi, r1_lo), e_r1) = dd_add_with_err(ma, ma_lo, -p1_hi, -p1_lo)?;
    let (q1_blo_hi, q1_blo_lo) = two_prod(q1, mb_lo);
    let ((r_hi, r_lo), e_r2) = dd_add_with_err(r1_hi, r1_lo, -q1_blo_hi, -q1_blo_lo)?;

    let q2 = r_hi / mb;
    let (p2_hi, p2_lo) = two_prod(q2, mb);
    let ((r2_hi, r2_lo), e_r3) = dd_add_with_err(r_hi, r_lo, -p2_hi, -p2_lo)?;
    let r2 = (r2_hi + r2_lo) - q2 * mb_lo;
    let q3 = r2 / mb;

    let ((q12_hi, q12_lo), e_q1) = dd_add_with_err(q1, 0.0, q2, 0.0)?;
    let ((m_hi, m_lo), e_q2) = dd_add_with_err(q12_hi, q12_lo, q3, 0.0)?;

    let mant_err = (e_r1 + e_r2 + e_r3 + 2.0 * f64::EPSILON * r2.abs() + (q3 * mb_lo).abs())
        / mb.abs()
        + e_q1
        + e_q2;

    let net_exp = ea - eb;
    let mut res_hi = scale_by_pow2_exp(m_hi, net_exp);
    if !res_hi.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: ratio point estimate is non-finite"
        )));
    }
    let mut res_lo = scale_by_pow2_exp(m_lo, net_exp);
    if !res_lo.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: ratio low limb is non-finite"
        )));
    }
    let mut step_err = scale_by_pow2_exp(mant_err, net_exp) + a_lo_dropped + b_lo_dropped;
    if (m_hi != 0.0 && res_hi == 0.0) || (m_lo != 0.0 && res_lo == 0.0) {
        step_err += f64::from_bits(1);
    }
    if res_hi == 0.0 {
        res_hi = 0.0;
        res_lo = 0.0;
    }

    let denom_lb = abs_b - b_err;
    let prop_err = safe_div_pos(a_err, denom_lb, op)?
        + safe_div_pos(safe_mul_nonneg(res_hi.abs(), b_err, op)?, denom_lb, op)?;
    let total_err = prop_err + step_err;
    if !total_err.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: scalar error bound overflowed"
        )));
    }
    Ok(((res_hi, res_lo), total_err))
}

/// Pre-decomposed two-part scalar for hoisting `frexp` outside per-row contribution loops.
#[derive(Clone, Copy)]
struct SplitScalar {
    hi_m: f64,
    hi_e: i32,
    lo_m: f64,
    lo_e: i32,
}

impl SplitScalar {
    #[inline]
    fn from_parts(hi: f64, lo: f64) -> Self {
        let (hi_m, hi_e) = frexp_f64(hi);
        let (lo_m, lo_e) = frexp_f64(lo);
        Self {
            hi_m,
            hi_e,
            lo_m,
            lo_e,
        }
    }

    #[inline]
    fn negate(self) -> Self {
        Self {
            hi_m: -self.hi_m,
            hi_e: self.hi_e,
            lo_m: -self.lo_m,
            lo_e: self.lo_e,
        }
    }
}

/// Compute exact-aligned `(s1 * u + s2 * v)` as `Some((mantissa, exponent))`, or `None` iff
/// the real-arithmetic combination is exact zero. Preserves both high and low scalar limbs.
fn scaled_linear_comb(
    s1: SplitScalar,
    u: f64,
    s2: SplitScalar,
    v: f64,
) -> SoResult<Option<(f64, i32)>> {
    let t1_zero = s1.hi_m == 0.0 || u == 0.0;
    let t2_zero = s2.hi_m == 0.0 || v == 0.0;
    if t1_zero && t2_zero {
        return Ok(None);
    }
    if t1_zero {
        let (mv, ev) = frexp_f64(v);
        let p_hi = s2.hi_m * mv;
        let p_lo = if s2.lo_m == 0.0 {
            0.0
        } else {
            scale_by_pow2_exp(s2.lo_m * mv, s2.lo_e - s2.hi_e)
        };
        return Ok(Some((p_hi + p_lo, s2.hi_e + ev)));
    }
    if t2_zero {
        let (mu, eu) = frexp_f64(u);
        let p_hi = s1.hi_m * mu;
        let p_lo = if s1.lo_m == 0.0 {
            0.0
        } else {
            scale_by_pow2_exp(s1.lo_m * mu, s1.lo_e - s1.hi_e)
        };
        return Ok(Some((p_hi + p_lo, s1.hi_e + eu)));
    }

    let (mu, eu) = frexp_f64(u);
    let (mv, ev) = frexp_f64(v);
    let e1 = s1.hi_e + eu;
    let e2 = s2.hi_e + ev;
    let (p1_hi, p1_lo) = two_prod(s1.hi_m, mu);
    let (p2_hi, p2_lo) = two_prod(s2.hi_m, mv);
    let e_max = e1.max(e2);
    let delta = e1.abs_diff(e2);

    if s1.lo_m == 0.0 && s2.lo_m == 0.0 {
        if delta <= 128 {
            let s1_shift = e1 - e_max;
            let s2_shift = e2 - e_max;
            let terms = [
                scale_by_pow2_exp(p1_hi, s1_shift),
                scale_by_pow2_exp(p1_lo, s1_shift),
                scale_by_pow2_exp(p2_hi, s2_shift),
                scale_by_pow2_exp(p2_lo, s2_shift),
            ];
            let det = neumaier_sum(&terms)?;
            if det == 0.0 {
                return Ok(None);
            }
            return Ok(Some((det, e_max)));
        }
        return if e1 > e2 {
            Ok(Some((p1_hi + p1_lo, e1)))
        } else {
            Ok(Some((p2_hi + p2_lo, e2)))
        };
    }

    // Two-part path: include `s1.lo * u` and `s2.lo * v` so first-order product/quotient rules
    // retain full accuracy when `s1.hi * u + s2.hi * v` cancels near the low-order limb.
    if delta > 128 {
        return if e1 > e2 {
            let extra = if s1.lo_m == 0.0 {
                0.0
            } else {
                scale_by_pow2_exp(s1.lo_m * mu, s1.lo_e - s1.hi_e)
            };
            Ok(Some((p1_hi + (p1_lo + extra), e1)))
        } else {
            let extra = if s2.lo_m == 0.0 {
                0.0
            } else {
                scale_by_pow2_exp(s2.lo_m * mv, s2.lo_e - s2.hi_e)
            };
            Ok(Some((p2_hi + (p2_lo + extra), e2)))
        };
    }

    let s1_shift = e1 - e_max;
    let s2_shift = e2 - e_max;
    let mut terms = [0.0_f64; 8];
    let mut len = 4usize;
    terms[0] = scale_by_pow2_exp(p1_hi, s1_shift);
    terms[1] = scale_by_pow2_exp(p1_lo, s1_shift);
    terms[2] = scale_by_pow2_exp(p2_hi, s2_shift);
    terms[3] = scale_by_pow2_exp(p2_lo, s2_shift);

    let mut deferred_lo = false;
    let e1_lo = s1.lo_e + eu;
    let e2_lo = s2.lo_e + ev;
    if s1.lo_m != 0.0 {
        let shift = e1_lo - e_max;
        if shift >= -900 {
            let (l1_hi, l1_lo) = two_prod(s1.lo_m, mu);
            terms[len] = scale_by_pow2_exp(l1_hi, shift);
            terms[len + 1] = scale_by_pow2_exp(l1_lo, shift);
            len += 2;
        } else {
            deferred_lo = true;
        }
    }
    if s2.lo_m != 0.0 {
        let shift = e2_lo - e_max;
        if shift >= -900 {
            let (l2_hi, l2_lo) = two_prod(s2.lo_m, mv);
            terms[len] = scale_by_pow2_exp(l2_hi, shift);
            terms[len + 1] = scale_by_pow2_exp(l2_lo, shift);
            len += 2;
        } else {
            deferred_lo = true;
        }
    }

    let det = neumaier_sum(&terms[..len])?;
    if det != 0.0 {
        return Ok(Some((det, e_max)));
    }
    if !deferred_lo {
        return Ok(None);
    }

    // High-order sum cancelled to exact zero while at least one tiny low-order limb lay below
    // 2^-900 of `e_max`; evaluate the low-order pair at its own exponent.
    let lo1 = SplitScalar {
        hi_m: s1.lo_m,
        hi_e: s1.lo_e,
        lo_m: 0.0,
        lo_e: 0,
    };
    let lo2 = SplitScalar {
        hi_m: s2.lo_m,
        hi_e: s2.lo_e,
        lo_m: 0.0,
        lo_e: 0,
    };
    scaled_linear_comb(lo1, u, lo2, v)
}

/// Compute exact-aligned signed product-rule contribution $b u + a v$ without spurious
/// intermediate overflow, underflow, or cancellation.
///
/// Returns `Ok(0.0)` iff $b u + a v = 0$ in exact real arithmetic. Returns
/// [`SoError::NumericalInstability`] if a mathematically nonzero contribution overflows or
/// underflows to `0.0` in `f64`.
fn product_contrib(
    a: SplitScalar,
    b: SplitScalar,
    u: f64,
    v: f64,
    root_idx: usize,
) -> SoResult<f64> {
    let Some((sum_mant, sum_exp)) = scaled_linear_comb(b, u, a, v)? else {
        return Ok(0.0);
    };
    let c = scale_by_pow2_exp(sum_mant, sum_exp);
    if c == 0.0 || !c.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::try_mul: nonzero contribution not representable at root index {root_idx}"
        )));
    }
    Ok(c)
}

/// Compute normalized two-part mantissa of $b^2$ for `quotient_contrib`.
fn split_square_mantissa(b: SplitScalar) -> SoResult<(f64, f64)> {
    let (sq_hi, sq_lo) = two_prod(b.hi_m, b.hi_m);
    if b.lo_m == 0.0 {
        return Ok((sq_hi, sq_lo));
    }
    let b_lo_rel = scale_by_pow2_exp(b.lo_m, b.lo_e - b.hi_e);
    let cross = (2.0 * b.hi_m) * b_lo_rel;
    let ((d_hi, d_lo), _) = dd_add_with_err(sq_hi, sq_lo, cross, b_lo_rel * b_lo_rel)?;
    Ok((d_hi, d_lo))
}

/// Compute exact-aligned signed quotient-rule contribution $(b u - a v) / b^2$ directly
/// from two-part mantissas and exponents without rounding $r = a/b$ or materializing unscaled $b^2$.
///
/// Returns `Ok(0.0)` iff $b u - a v = 0$ in exact real arithmetic (eliminating false
/// non-degeneracy on exact ratios such as `a / (49 * a)` without clamping 1-ULP neighbors).
/// Returns [`SoError::NumericalInstability`] if a mathematically nonzero contribution
/// cannot be represented in `f64` (underflow to `0.0` or overflow).
fn quotient_contrib(
    a: SplitScalar,
    b: SplitScalar,
    b_sq: (f64, f64),
    u: f64,
    v: f64,
    op: &str,
    root_idx: usize,
) -> SoResult<f64> {
    let (d_hi, d_lo) = b_sq;
    let t1_zero = u == 0.0;
    let t2_zero = a.hi_m == 0.0 || v == 0.0;
    if t1_zero && t2_zero {
        return Ok(0.0);
    }

    if t2_zero {
        // u / b
        let (mu, eu) = frexp_f64(u);
        let q = if b.lo_m == 0.0 {
            mu / b.hi_m
        } else {
            dd_div(mu, 0.0, b.hi_m, scale_by_pow2_exp(b.lo_m, b.lo_e - b.hi_e))
        };
        let c = scale_by_pow2_exp(q, eu - b.hi_e);
        if c == 0.0 || !c.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "Estimate::{op}: nonzero quotient-rule contribution not representable at root index {root_idx}"
            )));
        }
        return Ok(c);
    }

    let Some((det, det_exp)) = scaled_linear_comb(b, u, a.negate(), v)? else {
        return Ok(0.0);
    };
    let (md, ed) = frexp_f64(det);
    let q = dd_div(md, 0.0, d_hi, d_lo);
    let c = scale_by_pow2_exp(q, (det_exp + ed) - 2 * b.hi_e);
    if c == 0.0 || !c.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "Estimate::{op}: nonzero quotient-rule contribution not representable at root index {root_idx}"
        )));
    }
    Ok(c)
}

/// Truncate `s` to at most `max_bytes` along a valid UTF-8 character boundary.
fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Format a bounded preview of `s` guaranteed to fit within `max_bytes` UTF-8 bytes.
fn bounded_preview(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    if max_bytes <= 3 {
        return truncate_utf8(s, max_bytes).to_owned();
    }
    let prefix = truncate_utf8(s, max_bytes - 3);
    format!("{prefix}...")
}

fn compose_unary_label(prefix: &str, inner: &str) -> Arc<str> {
    let overhead = prefix.len() + 2;
    let max_inner = MAX_COMPOSITE_LABEL_BYTES.saturating_sub(overhead);
    let shown = bounded_preview(inner, max_inner);
    Arc::from(format!("({prefix}{shown})"))
}

fn compose_binary_label(op: &str, lhs: &str, rhs: &str) -> Arc<str> {
    let overhead = op.len() + 4;
    if lhs.len().saturating_add(rhs.len()).saturating_add(overhead) <= MAX_COMPOSITE_LABEL_BYTES {
        return Arc::from(format!("({lhs} {op} {rhs})"));
    }
    let budget = MAX_COMPOSITE_LABEL_BYTES.saturating_sub(overhead);
    let half = budget / 2;
    let lhs_shown = bounded_preview(lhs, half);
    let rhs_shown = bounded_preview(rhs, budget.saturating_sub(lhs_shown.len()));
    Arc::from(format!("({lhs_shown} {op} {rhs_shown})"))
}

fn merge_leaf_info(existing: &LeafInfo, incoming: &LeafInfo) -> LeafInfo {
    let cr0_restriction = match (&existing.cr0_restriction, &incoming.cr0_restriction) {
        (None, None) => None,
        (Some(prev), None) => Some(prev.clone()),
        (None, Some(next)) => Some(next.clone()),
        (Some(prev), Some(next)) => Some(merge_cr0_restriction(Some(prev), next.clone())),
    };
    let existing_abs = existing.centering_residual.abs();
    let incoming_abs = incoming.centering_residual.abs();
    let centering_residual = if incoming_abs > existing_abs
        || (incoming_abs == existing_abs
            && incoming.centering_residual > existing.centering_residual)
    {
        incoming.centering_residual
    } else {
        existing.centering_residual
    };
    let relative_centering_residual = match (
        existing.relative_centering_residual,
        incoming.relative_centering_residual,
    ) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let active_clusters = match (existing.active_clusters, incoming.active_clusters) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let active_second_clusters = match (
        existing.active_second_clusters,
        incoming.active_second_clusters,
    ) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let second_cr0_restriction = match (
        &existing.second_cr0_restriction,
        &incoming.second_cr0_restriction,
    ) {
        (None, None) => None,
        (Some(prev), None) => Some(prev.clone()),
        (None, Some(next)) => Some(next.clone()),
        (Some(prev), Some(next)) => Some(merge_cr0_restriction(Some(prev), next.clone())),
    };
    let selected_count = existing.selected_count.min(incoming.selected_count);
    LeafInfo {
        label: existing.label.clone(),
        selected_count,
        centering_residual,
        relative_centering_residual,
        all_zero_contributions: existing.all_zero_contributions && incoming.all_zero_contributions,
        active_clusters,
        cr0_restriction,
        active_second_clusters,
        second_cr0_restriction,
    }
}

pub(crate) fn merge_leaves(lhs: &[LeafRecord], rhs: &[LeafRecord]) -> Arc<[LeafRecord]> {
    let mut merged = Vec::with_capacity(lhs.len() + rhs.len());
    merged.extend(lhs.iter().cloned());
    for incoming in rhs {
        if let Some(existing) = merged
            .iter_mut()
            .find(|entry| Arc::ptr_eq(&entry.identity, &incoming.identity))
        {
            if !Arc::ptr_eq(&existing.info, &incoming.info) {
                existing.info = Arc::new(LeafInfoState::Eager(merge_leaf_info(
                    existing.info(),
                    incoming.info(),
                )));
            }
            existing.is_upstream_pullback |= incoming.is_upstream_pullback;
            if !Arc::ptr_eq(&existing.verified_checks, &incoming.verified_checks) {
                if existing.verified_checks.is_empty() {
                    existing.verified_checks = Arc::clone(&incoming.verified_checks);
                } else if !incoming.verified_checks.is_empty() {
                    existing.verified_checks = merge_verified_checks_by_code(
                        &existing.verified_checks,
                        &incoming.verified_checks,
                    );
                }
            }
            if !Arc::ptr_eq(
                &existing.unverified_assumptions,
                &incoming.unverified_assumptions,
            ) {
                if existing.unverified_assumptions.is_empty() {
                    existing.unverified_assumptions = Arc::clone(&incoming.unverified_assumptions);
                } else if !incoming.unverified_assumptions.is_empty() {
                    existing.unverified_assumptions = merge_unverified_assumptions_by_code(
                        &existing.unverified_assumptions,
                        &incoming.unverified_assumptions,
                    );
                }
            }
        } else {
            merged.push(incoming.clone());
        }
    }
    Arc::from(merged)
}

pub(crate) fn merge_denominators(
    lhs: &[Arc<EstimateInner>],
    rhs: &[Arc<EstimateInner>],
    extra: Option<&Arc<EstimateInner>>,
) -> Arc<[Arc<EstimateInner>]> {
    let cap = lhs.len() + rhs.len() + usize::from(extra.is_some());
    let mut merged = Vec::with_capacity(cap);
    merged.extend(lhs.iter().cloned());
    for denom in rhs {
        if !merged.iter().any(|existing| Arc::ptr_eq(existing, denom)) {
            merged.push(Arc::clone(denom));
        }
    }
    if let Some(denom) = extra
        && !merged.iter().any(|existing| Arc::ptr_eq(existing, denom))
    {
        merged.push(Arc::clone(denom));
    }
    Arc::from(merged)
}

/// Single 4-wide branchless pass validating that every entry of `signed` is finite and
/// returning `max_i |signed[i]|`. Falls back to [`validate_finite_slice`] on non-finite or
/// overflowing raw sums so exact error indices are always preserved.
fn validate_signed_and_max_abs(signed: &[f64]) -> SoResult<f64> {
    let (chunks, rem) = signed.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    for &[a, b, c, d] in chunks {
        s0 += a;
        s1 += b;
        s2 += c;
        s3 += d;
        let aa = a.abs();
        let bb = b.abs();
        let cc = c.abs();
        let dd = d.abs();
        if aa > m0 {
            m0 = aa;
        }
        if bb > m1 {
            m1 = bb;
        }
        if cc > m2 {
            m2 = cc;
        }
        if dd > m3 {
            m3 = dd;
        }
    }
    let mut max_abs = m0.max(m1).max(m2.max(m3));
    let mut s_rem = 0.0_f64;
    for &v in rem {
        s_rem += v;
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    let total = ((s0 + s1) + (s2 + s3)) + s_rem;
    if !total.is_finite() {
        validate_finite_slice("signed", signed)?;
        max_abs = 0.0;
        for &v in signed {
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }
    }
    Ok(max_abs)
}

enum LeafSigned<'a> {
    Borrowed(&'a [f64]),
    Owned(Vec<f64>),
}

impl LeafSigned<'_> {
    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Compute `(all_zero_contributions, relative_centering_residual)` without overflow or
/// spurious underflow, using a power-of-2 scaled vector if the unscaled norm overflows.
fn compute_relative_centering(
    contributions: &[f64],
    centering_residual: f64,
) -> (bool, Option<f64>) {
    let all_zero = contributions.iter().all(|&c| c == 0.0);
    if all_zero {
        return (true, None);
    }
    let norm = l2_norm(contributions);
    if norm.is_finite() && norm > 0.0 {
        let ratio = centering_residual.abs() / norm;
        return (false, ratio.is_finite().then_some(ratio));
    }
    let scaled: Vec<f64> = contributions
        .iter()
        .map(|&c| c * REL_CENTER_SCALE_DOWN)
        .collect();
    let scaled_norm = l2_norm(&scaled);
    if scaled_norm.is_finite() && scaled_norm > 0.0 {
        let ratio = (centering_residual * REL_CENTER_SCALE_DOWN).abs() / scaled_norm;
        (false, ratio.is_finite().then_some(ratio))
    } else {
        (false, None)
    }
}

fn check_finite_const(op: &str, k: f64) -> SoResult<()> {
    if !k.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: format!("{op} constant"),
            index: 0,
        });
    }
    Ok(())
}

fn merge_cr0_restriction(
    existing: Option<&Cr0Restriction>,
    incoming: Cr0Restriction,
) -> Cr0Restriction {
    match (existing, &incoming.kind) {
        (None, _) => incoming,
        (
            Some(
                prev @ Cr0Restriction {
                    kind: Cr0RestrictionKind::InsufficientIndependentClusters { .. },
                    ..
                },
            ),
            Cr0RestrictionKind::NumericalUncertainty,
        ) => prev.clone(),
        (
            Some(Cr0Restriction {
                kind: Cr0RestrictionKind::NumericalUncertainty,
                ..
            }),
            Cr0RestrictionKind::InsufficientIndependentClusters { .. },
        ) => incoming,
        (
            Some(
                prev @ Cr0Restriction {
                    kind:
                        Cr0RestrictionKind::InsufficientIndependentClusters {
                            effective_clusters: prev_k,
                        },
                    ..
                },
            ),
            Cr0RestrictionKind::InsufficientIndependentClusters {
                effective_clusters: new_k,
            },
        ) => {
            if *new_k < *prev_k {
                incoming
            } else {
                prev.clone()
            }
        }
        (
            Some(
                prev @ Cr0Restriction {
                    kind: Cr0RestrictionKind::NumericalUncertainty,
                    ..
                },
            ),
            Cr0RestrictionKind::NumericalUncertainty,
        ) => prev.clone(),
    }
}

/// Zero-temp-allocation ordinary-scale certified 4-lane compensated fast path for
/// [`Estimate::weighted_mean`].
///
/// Uses an exact power-of-two weight scale factor `w_factor = 2^{-e_w}` (0-ULP identical to
/// `Weights::equilibrated_active`), Sterbenz anchoring, 4-lane register `Dot2` accumulation,
/// and an Ogita–Rump–Oishi cancellation gate that routes adversarial cancellations to the
/// exact `ExactAccumulator` fallback.
fn try_weighted_mean_fast(
    rows_active: &Rows,
    y_act: &[f64],
    w_act: &[f64],
    min_y: f64,
    max_y: f64,
    e_w: i32,
) -> SoResult<Option<Estimate>> {
    let n_act = y_act.len();
    let w_factor = scale_by_pow2_exp(1.0, -e_w);
    let anchor = sterbenz_anchor(min_y, max_y);

    let (y_chunks, y_rem) = y_act.as_chunks::<4>();
    let (w_chunks, w_rem) = w_act.as_chunks::<4>();

    // Pass 1: 4-lane register Dot2 for weight sum and anchored weighted sum (0 heap allocs).
    let mut ws = [0.0_f64; 4];
    let mut wc = [0.0_f64; 4];
    let mut s0_hi = [0.0_f64; 4];
    let mut s0_lo = [0.0_f64; 4];

    for (yc, wc_in) in y_chunks.iter().zip(w_chunks.iter()) {
        for l in 0..4 {
            let wi = wc_in[l] * w_factor;
            let (nws, nwe) = two_sum(ws[l], wi);
            ws[l] = nws;
            wc[l] += nwe;
            let shifted = yc[l] - anchor;
            let (p_hi, p_lo) = two_prod(wi, shifted);
            let (ns, ne) = two_sum(s0_hi[l], p_hi);
            s0_hi[l] = ns;
            s0_lo[l] += ne + p_lo;
        }
    }
    for (&yi, &wi_raw) in y_rem.iter().zip(w_rem.iter()) {
        let wi = wi_raw * w_factor;
        let (nws, nwe) = two_sum(ws[0], wi);
        ws[0] = nws;
        wc[0] += nwe;
        let shifted = yi - anchor;
        let (p_hi, p_lo) = two_prod(wi, shifted);
        let (ns, ne) = two_sum(s0_hi[0], p_hi);
        s0_hi[0] = ns;
        s0_lo[0] += ne + p_lo;
    }

    let w_sum = neumaier_sum(&[ws[0], ws[1], ws[2], ws[3], wc[0], wc[1], wc[2], wc[3]])?;
    let s0 = neumaier_sum(&[
        s0_hi[0], s0_hi[1], s0_hi[2], s0_hi[3], s0_lo[0], s0_lo[1], s0_lo[2], s0_lo[3],
    ])?;
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Ok(None);
    }
    let m0 = s0 / w_sum;
    if !m0.is_finite() {
        return Ok(None);
    }

    // Pass 2: 4-lane register residual refinement + Ogita-Rump-Oishi error bound (0 heap allocs).
    let neg_m0 = -m0;
    let mut cs = [0.0_f64; 4];
    let mut cc = [0.0_f64; 4];
    let mut abs_hi = [0.0_f64; 4];
    let mut abs_lo = [0.0_f64; 4];

    for (yc, wc_in) in y_chunks.iter().zip(w_chunks.iter()) {
        for l in 0..4 {
            let wi = wc_in[l] * w_factor;
            let shifted = yc[l] - anchor;
            let (hi, lo) = two_sum(shifted, neg_m0);
            let (ph1, pl1) = two_prod(wi, hi);
            let w_lo = wi * lo;
            let (ncs, nce) = two_sum(cs[l], ph1);
            cs[l] = ncs;
            cc[l] += nce + pl1 + w_lo;
            abs_hi[l] += ph1.abs();
            abs_lo[l] += pl1.abs() + w_lo.abs();
        }
    }
    for (&yi, &wi_raw) in y_rem.iter().zip(w_rem.iter()) {
        let wi = wi_raw * w_factor;
        let shifted = yi - anchor;
        let (hi, lo) = two_sum(shifted, neg_m0);
        let (ph1, pl1) = two_prod(wi, hi);
        let w_lo = wi * lo;
        let (ncs, nce) = two_sum(cs[0], ph1);
        cs[0] = ncs;
        cc[0] += nce + pl1 + w_lo;
        abs_hi[0] += ph1.abs();
        abs_lo[0] += pl1.abs() + w_lo.abs();
    }

    let corr_sum = neumaier_sum(&[cs[0], cs[1], cs[2], cs[3], cc[0], cc[1], cc[2], cc[3]])?;
    let delta = corr_sum / w_sum;
    let k_len = n_act.div_ceil(4) as f64;
    let g = (k_len + 3.0) * (0.5 * f64::EPSILON);
    let abs_hi_tot = (abs_hi[0] + abs_hi[1]) + (abs_hi[2] + abs_hi[3]);
    let abs_lo_tot = (abs_lo[0] + abs_lo[1]) + (abs_lo[2] + abs_lo[3]);
    let delta_err = ((2.0 * g * g) * abs_hi_tot + (2.0 * g) * abs_lo_tot) / w_sum;

    let ((s1_hi, s1_lo), e1) = dd_add_with_err(anchor, 0.0, m0, 0.0)?;
    let ((mu_hi, mu_lo), e2) = dd_add_with_err(s1_hi, s1_lo, delta, 0.0)?;

    if !(g < 1e-3
        && delta.is_finite()
        && delta_err.is_finite()
        && mu_hi.is_finite()
        && mu_lo.is_finite()
        && mu_hi != 0.0
        && delta_err <= 0.0625 * f64::EPSILON * mu_hi.abs())
    {
        return Ok(None);
    }

    let raw_delta_err = 4.0 * f64::EPSILON * delta.abs();
    let base_err = if delta != 0.0 && raw_delta_err == 0.0 {
        f64::from_bits(1)
    } else {
        raw_delta_err
    };
    let err_bound = e1 + e2 + base_err + delta_err;
    if !err_bound.is_finite() {
        return Ok(None);
    }

    // Pass 3: single allocation of output contributions.
    let neg_delta = -delta;
    let mut contribs = vec![0.0_f64; n_act];
    let (c_chunks, c_rem) = contribs.as_chunks_mut::<4>();
    let mut ok = true;

    for ((yc, wc_in), cc_out) in y_chunks
        .iter()
        .zip(w_chunks.iter())
        .zip(c_chunks.iter_mut())
    {
        for l in 0..4 {
            let wi = wc_in[l] * w_factor;
            let shifted = yc[l] - anchor;
            let (h, lo) = two_sum(shifted, neg_m0);
            let (a, e) = two_sum(h, neg_delta);
            let (b, f) = two_sum(a, lo);
            let r = b + (e + f);
            let c = if r == 0.0 { 0.0 } else { (wi * r) / w_sum };
            if !c.is_finite() || (r != 0.0 && c == 0.0) {
                ok = false;
            }
            cc_out[l] = c;
        }
    }
    for ((&yi, &wi_raw), c_out) in y_rem.iter().zip(w_rem.iter()).zip(c_rem.iter_mut()) {
        let wi = wi_raw * w_factor;
        let shifted = yi - anchor;
        let (h, lo) = two_sum(shifted, neg_m0);
        let (a, e) = two_sum(h, neg_delta);
        let (b, f) = two_sum(a, lo);
        let r = b + (e + f);
        let c = if r == 0.0 { 0.0 } else { (wi * r) / w_sum };
        if !c.is_finite() || (r != 0.0 && c == 0.0) {
            ok = false;
        }
        *c_out = c;
    }

    if !ok {
        return Ok(None);
    }

    Estimate::from_owned_contributions_two_part(
        rows_active,
        mu_hi,
        mu_lo,
        err_bound,
        contribs,
        "weighted_mean",
    )
    .map(Some)
}

impl Estimate {
    /// Construct a leaf [`Estimate`] from validated, already-scaled signed unit contributions
    /// aligned to `rows`.
    ///
    /// The caller is responsible for supplying mathematically valid signed contributions
    /// $c_{ij} = \mathbf{1}\{i \in S_j\}\,\hat{\phi}_j(Z_i)/m_j$ in local `rows` order.
    /// Contributions are scattered once into root order, the explicit declared support is
    /// retained separately from numerical zeros, and the root-order centering residual
    /// $\sum_i c_{ij}$ is recorded without silently re-centering.
    ///
    /// Note that `from_contributions` records only the single `f64` scalar `value` submitted
    /// by the caller (`value_lo = 0.0`, `value_err_bound = 0.0`). Producers that compute a
    /// two-part scalar center `(value_hi + value_lo)` should use
    /// [`Estimate::from_contributions_two_part`].
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`SoError::NonFiniteInput`] if `value` or any entry of `signed` is non-finite.
    /// - [`SoError::DimensionMismatch`] if `signed.len() != rows.len()`.
    /// - [`SoError::InsufficientObservations`] if `rows.len() < 2`.
    /// - [`SoError::NumericalInstability`] if the exact/compensated sum of `signed` overflows.
    pub fn from_contributions(
        rows: &Rows,
        value: f64,
        signed: &[f64],
        label: impl Into<String>,
    ) -> SoResult<Self> {
        Self::from_contributions_two_part(rows, value, 0.0, 0.0, signed, label)
    }

    /// Construct a leaf [`Estimate`] carrying a normalized two-part scalar center
    /// `value_hi + value_lo` and an upper bound `value_err_bound` on residual scalar error
    /// beyond two `f64` limbs.
    ///
    /// Preserves low-order scalar bits across downstream subtractions, constant shifts,
    /// scaling, quotients, denominator checks, and request-specific null tests without
    /// widening per-row contribution buffers.
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`SoError::NonFiniteInput`] if `value_hi`, `value_lo`, `value_err_bound`, or any
    ///   entry of `signed` is non-finite.
    /// - [`SoError::InvalidInput`] if `value_err_bound < 0.0`.
    /// - [`SoError::DimensionMismatch`] if `signed.len() != rows.len()`.
    /// - [`SoError::InsufficientObservations`] if `rows.len() < 2`.
    /// - [`SoError::NumericalInstability`] if normalizing `value_hi + value_lo` or summing
    ///   `signed` overflows.
    pub fn from_contributions_two_part(
        rows: &Rows,
        value_hi: f64,
        value_lo: f64,
        value_err_bound: f64,
        signed: &[f64],
        label: impl Into<String>,
    ) -> SoResult<Self> {
        let label_str = label.into();
        Self::build_leaf_estimate(
            rows,
            value_hi,
            value_lo,
            value_err_bound,
            LeafSigned::Borrowed(signed),
            label_str.clone(),
            label_str,
            Arc::new(()),
            false,
        )
    }

    /// Construct a leaf [`Estimate`] carrying a normalized two-part scalar center
    /// `value_hi + value_lo`, scalar rounding bound `value_err_bound`, and an owned
    /// `Vec<f64>` of signed contributions aligned to `rows`, avoiding an extra buffer copy
    /// when `rows` covers the full root sample in identity order.
    ///
    /// # Errors
    ///
    /// Returns the same validation and numerical errors as [`Estimate::from_contributions_two_part`].
    pub fn from_owned_contributions_two_part(
        rows: &Rows,
        value_hi: f64,
        value_lo: f64,
        value_err_bound: f64,
        signed: Vec<f64>,
        label: impl Into<String>,
    ) -> SoResult<Self> {
        let label_str = label.into();
        Self::build_leaf_estimate(
            rows,
            value_hi,
            value_lo,
            value_err_bound,
            LeafSigned::Owned(signed),
            label_str.clone(),
            label_str,
            Arc::new(()),
            false,
        )
    }

    /// Construct a scalar [`Estimate`] carrying a two-part center `(value_hi, value_lo)` and
    /// shared [`StageIdentity`] provenance while separating the participating stage label
    /// (`stage_label` in [`LeafInfo::label`]) from the expression display label
    /// (`estimate_label` in [`Estimate::label`]).
    ///
    /// Splitting `stage_label` from `estimate_label` guarantees that composing multiple
    /// coefficients, contrasts, and downstream pullbacks from the same fitted stage
    /// deduplicates [`Explanation::leaves`] commutatively to a single deterministic stage
    /// leaf regardless of operand order.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `value_hi`, `value_lo`, `value_err_bound`, or
    /// any entry of `signed` is non-finite; [`SoError::InvalidInput`] if `value_err_bound < 0.0`;
    /// [`SoError::DimensionMismatch`] if `signed.len() != rows.len()`;
    /// [`SoError::InsufficientObservations`] if `rows.len() < 2`; or
    /// [`SoError::NumericalInstability`] if normalizing `value_hi + value_lo` or summing
    /// `signed` overflows.
    #[allow(
        clippy::too_many_arguments,
        reason = "two-part center plus separate stage and expression labels avoid ambiguous parameter bundling"
    )]
    pub fn from_stage_contributions_two_part(
        rows: &Rows,
        stage: &StageIdentity,
        stage_label: impl Into<String>,
        value_hi: f64,
        value_lo: f64,
        value_err_bound: f64,
        signed: &[f64],
        estimate_label: impl Into<String>,
    ) -> SoResult<Self> {
        Self::build_leaf_estimate(
            rows,
            value_hi,
            value_lo,
            value_err_bound,
            LeafSigned::Borrowed(signed),
            stage_label.into(),
            estimate_label.into(),
            Arc::clone(&stage.token),
            false,
        )
    }

    /// Construct a zero-value upstream pullback contribution [`Estimate`] carrying a shared
    /// [`StageIdentity`] token so multiple downstream branches sharing the same fitted
    /// upstream stage deduplicate their upstream provenance entry while retaining every
    /// numerical contribution path and merging direction-specific CR0 restrictions.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `signed.len() != rows.len()`,
    /// [`SoError::InsufficientObservations`] if `rows.len() < 2`,
    /// [`SoError::NonFiniteInput`] if any entry of `signed` is non-finite, or
    /// [`SoError::NumericalInstability`] if summing `signed` overflows.
    pub fn from_upstream_pullback(
        rows: &Rows,
        stage: &StageIdentity,
        signed: &[f64],
        label: impl Into<String>,
    ) -> SoResult<Self> {
        let label_str = label.into();
        Self::build_leaf_estimate(
            rows,
            0.0,
            0.0,
            0.0,
            LeafSigned::Borrowed(signed),
            label_str.clone(),
            label_str,
            Arc::clone(&stage.token),
            true,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal shared leaf builder separating stage_label from estimate_label"
    )]
    fn build_leaf_estimate(
        rows: &Rows,
        value_hi: f64,
        value_lo: f64,
        value_err_bound: f64,
        signed: LeafSigned<'_>,
        stage_label: String,
        estimate_label: String,
        leaf_identity: Arc<()>,
        is_upstream_pullback: bool,
    ) -> SoResult<Self> {
        if !value_hi.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "value".to_owned(),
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
                "Estimate::from_contributions_two_part: value_err_bound must be non-negative, got {value_err_bound}"
            )));
        }

        let ((norm_hi, norm_lo), norm_err) = dd_add_with_err(value_hi, value_lo, 0.0, 0.0)?;
        let total_err_bound = value_err_bound + norm_err;
        if !total_err_bound.is_finite() {
            return Err(SoError::NumericalInstability(
                "Estimate::from_contributions_two_part: scalar error bound overflowed".to_owned(),
            ));
        }

        let m = rows.len();
        let signed_len = signed.as_slice().len();
        if signed_len != m {
            return Err(SoError::DimensionMismatch {
                context: "Estimate::from_contributions signed".to_owned(),
                expected: m,
                actual: signed_len,
            });
        }
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "Estimate::from_contributions requires at least 2 selected units"
                    .to_owned(),
                required: 2,
                actual: m,
            });
        }

        let max_abs = validate_signed_and_max_abs(signed.as_slice())?;

        let n_root = rows.n_root();
        let (contributions, support, active_clusters, active_second_clusters) = match &rows.order {
            RowOrder::Identity => {
                let vec = match signed {
                    LeafSigned::Owned(v) => v,
                    LeafSigned::Borrowed(s) => s.to_vec(),
                };
                (
                    Arc::new(vec),
                    Support::full(n_root),
                    rows.sample.n_clusters(),
                    rows.sample.n_second_clusters(),
                )
            }
            RowOrder::Mapped(indices) => {
                let signed_slice = signed.as_slice();
                let mut scattered = vec![0.0_f64; n_root];
                for (&root_idx, &c) in indices.iter().zip(signed_slice.iter()) {
                    let Some(slot) = scattered.get_mut(root_idx) else {
                        return Err(SoError::InvalidInput(format!(
                            "Estimate::from_contributions: root index {root_idx} out of bounds for {n_root} unit(s)"
                        )));
                    };
                    *slot = c;
                }
                let support = Support::from_indices(n_root, indices.iter().copied());
                let active_clusters = rows
                    .sample
                    .count_clusters_in_indices(indices.iter().copied());
                let active_second_clusters = rows
                    .sample
                    .count_second_clusters_in_indices(indices.iter().copied());
                (
                    Arc::new(scattered),
                    support,
                    active_clusters,
                    active_second_clusters,
                )
            }
        };

        // When `m * max_abs` is finite, the exact sum of signed contributions is guaranteed
        // finite and overflow-free, so exact centering diagnostics can be computed lazily
        // on demand when `LeafInfo` is inspected (never needed during fast `infer` paths).
        let leaf_info_state = if !((m as f64) * max_abs).is_finite() {
            let slice = contributions.as_slice();
            let centering_residual = neumaier_sum(slice)?;
            let (all_zero_contributions, relative_centering_residual) =
                compute_relative_centering(slice, centering_residual);
            LeafInfoState::Eager(LeafInfo {
                label: stage_label,
                selected_count: m,
                centering_residual,
                relative_centering_residual,
                all_zero_contributions,
                active_clusters,
                cr0_restriction: None,
                active_second_clusters,
                second_cr0_restriction: None,
            })
        } else {
            LeafInfoState::Lazy {
                label: stage_label,
                selected_count: m,
                active_clusters,
                cr0_restriction: None,
                active_second_clusters,
                second_cr0_restriction: None,
                contributions: Arc::clone(&contributions),
                computed: OnceLock::new(),
            }
        };

        let leaf = LeafRecord {
            identity: leaf_identity,
            info: Arc::new(leaf_info_state),
            is_upstream_pullback,
            verified_checks: empty_verified_checks(),
            unverified_assumptions: empty_unverified_assumptions(),
        };

        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&rows.sample),
                value: norm_hi,
                value_lo: norm_lo,
                value_err_bound: total_err_bound,
                contributions,
                support,
                leaves: Arc::from([leaf]),
                denominators: Arc::from([]),
                label: Arc::from(estimate_label),
            }),
        })
    }

    fn attach_cr0_restriction(
        &self,
        restriction: Cr0Restriction,
        second_axis: bool,
        op: &str,
    ) -> SoResult<Self> {
        if self.inner.leaves.len() != 1 || !self.inner.denominators.is_empty() {
            return Err(SoError::InvalidInput(format!(
                "Estimate::{op} applies only to a single leaf estimate"
            )));
        }
        let existing = &self.inner.leaves[0];
        let updated_info = if second_axis {
            existing
                .info
                .with_merged_second_cr0_restriction(restriction)
        } else {
            existing.info.with_merged_cr0_restriction(restriction)
        };
        let updated_leaf = LeafRecord {
            identity: Arc::clone(&existing.identity),
            info: Arc::new(updated_info),
            is_upstream_pullback: existing.is_upstream_pullback,
            verified_checks: Arc::clone(&existing.verified_checks),
            unverified_assumptions: Arc::clone(&existing.unverified_assumptions),
        };
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value: self.inner.value,
                value_lo: self.inner.value_lo,
                value_err_bound: self.inner.value_err_bound,
                contributions: Arc::clone(&self.inner.contributions),
                support: self.inner.support.clone(),
                leaves: Arc::from([updated_leaf]),
                denominators: Arc::from([]),
                label: Arc::clone(&self.inner.label),
            }),
        })
    }

    /// Return a new leaf [`Estimate`] carrying a producer-declared structural one-way CR0
    /// restriction (for example, a regression contrast whose estimability depends structurally
    /// on a single cluster).
    ///
    /// The restriction is enforced lazily only when CR0 or two-way cluster inference or
    /// explanation is requested (returning [`SoError::InsufficientObservations`]); point
    /// values and HC0 inference remain available.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if called on a composite estimate with more or fewer
    /// than one leaf, or if `effective_clusters >= 2`.
    pub fn with_cr0_restriction(
        &self,
        reason: impl Into<String>,
        effective_clusters: usize,
    ) -> SoResult<Self> {
        if effective_clusters >= 2 {
            return Err(SoError::InvalidInput(format!(
                "Estimate::with_cr0_restriction requires effective_clusters < 2, got {effective_clusters}"
            )));
        }
        self.attach_cr0_restriction(
            Cr0Restriction {
                reason: reason.into(),
                kind: Cr0RestrictionKind::InsufficientIndependentClusters { effective_clusters },
            },
            false,
            "with_cr0_restriction",
        )
    }

    /// Return a new leaf [`Estimate`] recording that one-way CR0 leave-one-cluster-out
    /// estimability could not be resolved numerically.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if called on a composite estimate with more or fewer
    /// than one leaf.
    pub fn with_cr0_numerical_uncertainty(&self, reason: impl Into<String>) -> SoResult<Self> {
        self.attach_cr0_restriction(
            Cr0Restriction {
                reason: reason.into(),
                kind: Cr0RestrictionKind::NumericalUncertainty,
            },
            false,
            "with_cr0_numerical_uncertainty",
        )
    }

    /// Return a new leaf [`Estimate`] carrying a producer-declared structural second-axis
    /// cluster restriction enforced lazily on [`crate::InferenceVcov::TwoWayCluster`] requests.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if called on a composite estimate with more or fewer
    /// than one leaf, or if `effective_clusters >= 2`.
    pub fn with_second_cr0_restriction(
        &self,
        reason: impl Into<String>,
        effective_clusters: usize,
    ) -> SoResult<Self> {
        if effective_clusters >= 2 {
            return Err(SoError::InvalidInput(format!(
                "Estimate::with_second_cr0_restriction requires effective_clusters < 2, got {effective_clusters}"
            )));
        }
        self.attach_cr0_restriction(
            Cr0Restriction {
                reason: reason.into(),
                kind: Cr0RestrictionKind::InsufficientIndependentClusters { effective_clusters },
            },
            true,
            "with_second_cr0_restriction",
        )
    }

    /// Return a new leaf [`Estimate`] recording that second-axis leave-one-cluster-out
    /// estimability could not be resolved numerically (enforced lazily on
    /// [`crate::InferenceVcov::TwoWayCluster`] requests).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if called on a composite estimate with more or fewer
    /// than one leaf.
    pub fn with_second_cr0_numerical_uncertainty(
        &self,
        reason: impl Into<String>,
    ) -> SoResult<Self> {
        self.attach_cr0_restriction(
            Cr0Restriction {
                reason: reason.into(),
                kind: Cr0RestrictionKind::NumericalUncertainty,
            },
            true,
            "with_second_cr0_numerical_uncertainty",
        )
    }

    /// Attach estimator-specific mechanically verified checks and untestable statistical
    /// assumptions to a single leaf [`Estimate`] without altering [`LeafInfo`] or adding
    /// overhead to unannotated leaves.
    ///
    /// Attached disclosures are deduplicated deterministically across shared stages and
    /// materialized lazily into [`Explanation`] and [`EvidenceReport`] (`schema_version == 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if called on a composite estimate, if any check or
    /// assumption contains empty `code`/`detail`/`domain_scope`/`statement`, or if any code
    /// collides between verified checks and unverified assumptions (including reserved kernel
    /// codes in the opposite epistemic category).
    pub fn with_evidence_disclosures(
        self,
        verified_checks: Vec<VerifiedCheck>,
        unverified_assumptions: Vec<UnverifiedAssumption>,
    ) -> SoResult<Self> {
        if self.inner.leaves.len() != 1 || !self.inner.denominators.is_empty() {
            return Err(SoError::InvalidInput(
                "Estimate::with_evidence_disclosures applies only to a single leaf estimate"
                    .to_owned(),
            ));
        }
        if verified_checks.is_empty() && unverified_assumptions.is_empty() {
            return Ok(self);
        }

        for chk in &verified_checks {
            if chk.code.trim().is_empty() || chk.detail.trim().is_empty() {
                return Err(SoError::InvalidInput(
                    "Estimate::with_evidence_disclosures: verified check code and detail must be non-empty"
                        .to_owned(),
                ));
            }
            if RESERVED_KERNEL_ASSUMPTION_CODES.contains(&chk.code.as_str()) {
                return Err(SoError::InvalidInput(format!(
                    "Estimate::with_evidence_disclosures: verified check code `{}` collides with a reserved kernel assumption code",
                    chk.code
                )));
            }
        }
        for asm in &unverified_assumptions {
            if asm.code.trim().is_empty()
                || asm.domain_scope.trim().is_empty()
                || asm.statement.trim().is_empty()
            {
                return Err(SoError::InvalidInput(
                    "Estimate::with_evidence_disclosures: unverified assumption code, domain_scope, and statement must be non-empty"
                        .to_owned(),
                ));
            }
            if RESERVED_KERNEL_CHECK_CODES.contains(&asm.code.as_str()) {
                return Err(SoError::InvalidInput(format!(
                    "Estimate::with_evidence_disclosures: unverified assumption code `{}` collides with a reserved kernel check code",
                    asm.code
                )));
            }
        }

        let existing = &self.inner.leaves[0];
        let merged_checks = if verified_checks.is_empty() {
            Arc::clone(&existing.verified_checks)
        } else if existing.verified_checks.is_empty() {
            merge_verified_checks_by_code(&[], &verified_checks)
        } else {
            merge_verified_checks_by_code(&existing.verified_checks, &verified_checks)
        };
        let merged_assumptions = if unverified_assumptions.is_empty() {
            Arc::clone(&existing.unverified_assumptions)
        } else if existing.unverified_assumptions.is_empty() {
            merge_unverified_assumptions_by_code(&[], &unverified_assumptions)
        } else {
            merge_unverified_assumptions_by_code(
                &existing.unverified_assumptions,
                &unverified_assumptions,
            )
        };

        let check_codes: HashSet<&str> = merged_checks.iter().map(|c| c.code.as_str()).collect();
        for asm in merged_assumptions.iter() {
            if check_codes.contains(asm.code.as_str()) {
                return Err(SoError::InvalidInput(format!(
                    "Estimate::with_evidence_disclosures: code `{}` cannot appear in both verified_checks and unverified_assumptions",
                    asm.code
                )));
            }
        }

        let updated_leaf = LeafRecord {
            identity: Arc::clone(&existing.identity),
            info: Arc::clone(&existing.info),
            is_upstream_pullback: existing.is_upstream_pullback,
            verified_checks: merged_checks,
            unverified_assumptions: merged_assumptions,
        };
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value: self.inner.value,
                value_lo: self.inner.value_lo,
                value_err_bound: self.inner.value_err_bound,
                contributions: Arc::clone(&self.inner.contributions),
                support: self.inner.support.clone(),
                leaves: Arc::from([updated_leaf]),
                denominators: Arc::from([]),
                label: Arc::clone(&self.inner.label),
            }),
        })
    }

    fn require_same_root(&self, rhs: &Self, op: &str) -> SoResult<()> {
        if !Arc::ptr_eq(&self.inner.sample, &rhs.inner.sample) {
            return Err(SoError::InvalidInput(format!(
                "Estimate::{op}: estimates do not belong to the same root Sample"
            )));
        }
        Ok(())
    }

    /// Combine a downstream local [`Estimate`] with a zero-value upstream pullback
    /// contribution on the shared root [`crate::Sample`].
    ///
    /// Preserves `self`'s two-part point estimate and label, sums root-aligned signed
    /// contributions, records the support union $F \cup E$ (even under exact cancellation),
    /// places upstream provenance before downstream leaves while deduplicating shared stages
    /// by [`StageIdentity`], and preserves all random denominators.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `self` and `upstream` belong to different root
    /// samples or if `upstream` has a non-zero point value, or [`SoError::NumericalInstability`]
    /// if adding contributions overflows to a non-finite value.
    pub fn try_add_upstream(&self, upstream: &Self) -> SoResult<Self> {
        self.require_same_root(upstream, "try_add_upstream")?;
        if !upstream.has_exact_zero_point_value() {
            return Err(SoError::InvalidInput(
                "Estimate::try_add_upstream: upstream contribution must have exact zero point value"
                    .to_owned(),
            ));
        }
        let mut out = Vec::with_capacity(self.inner.contributions.len());
        for (root_idx, (&local_c, &up_c)) in self
            .inner
            .contributions
            .iter()
            .zip(upstream.inner.contributions.iter())
            .enumerate()
        {
            let sum = local_c + up_c;
            if !sum.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "Estimate::try_add_upstream: non-finite contribution sum at root index {root_idx}"
                )));
            }
            out.push(sum);
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value: self.inner.value,
                value_lo: self.inner.value_lo,
                value_err_bound: self.inner.value_err_bound,
                contributions: Arc::new(out),
                support: self.inner.support.union(&upstream.inner.support),
                leaves: merge_leaves(&upstream.inner.leaves, &self.inner.leaves),
                denominators: merge_denominators(
                    &self.inner.denominators,
                    &upstream.inner.denominators,
                    None,
                ),
                label: Arc::clone(&self.inner.label),
            }),
        })
    }

    #[inline]
    pub(crate) fn same_root_rows(&self, rows: &Rows) -> bool {
        Arc::ptr_eq(&self.inner.sample, &rows.sample)
    }

    #[inline]
    pub(crate) fn has_exact_zero_point_value(&self) -> bool {
        self.inner.value == 0.0 && self.inner.value_lo == 0.0 && self.inner.value_err_bound == 0.0
    }

    pub(crate) fn mark_upstream_pullback(self) -> Self {
        if self
            .inner
            .leaves
            .iter()
            .all(LeafRecord::is_upstream_pullback)
        {
            return self;
        }
        let leaves: Vec<LeafRecord> = self
            .inner
            .leaves
            .iter()
            .cloned()
            .map(|mut rec| {
                rec.is_upstream_pullback = true;
                rec
            })
            .collect();
        Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value: self.inner.value,
                value_lo: self.inner.value_lo,
                value_err_bound: self.inner.value_err_bound,
                contributions: Arc::clone(&self.inner.contributions),
                support: self.inner.support.clone(),
                leaves: Arc::from(leaves),
                denominators: Arc::clone(&self.inner.denominators),
                label: Arc::clone(&self.inner.label),
            }),
        }
    }

    /// Unary negation (`-self`).
    ///
    /// Negates both the two-part point estimate and every signed contribution while preserving
    /// support, leaves, and recorded random denominators.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NumericalInstability`] if the negated value is non-finite.
    pub fn try_neg(&self) -> SoResult<Self> {
        let value = if self.inner.value == 0.0 {
            0.0
        } else {
            -self.inner.value
        };
        let value_lo = if self.inner.value_lo == 0.0 {
            0.0
        } else {
            -self.inner.value_lo
        };
        if !value.is_finite() || !value_lo.is_finite() {
            return Err(SoError::NumericalInstability(
                "Estimate::try_neg: negated point estimate is non-finite".to_owned(),
            ));
        }
        let negated: Vec<f64> = self
            .inner
            .contributions
            .iter()
            .map(|&c| if c == 0.0 { 0.0 } else { -c })
            .collect();
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound: self.inner.value_err_bound,
                contributions: Arc::new(negated),
                support: self.inner.support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: Arc::clone(&self.inner.denominators),
                label: compose_unary_label("-", self.label()),
            }),
        })
    }

    /// Add `rhs` to `self` on the shared root sample (`self + rhs`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `self` and `rhs` do not share the same root
    /// [`crate::Sample`], or [`SoError::NumericalInstability`] on overflow.
    pub fn try_add(&self, rhs: &Self) -> SoResult<Self> {
        self.require_same_root(rhs, "try_add")?;
        let ((value, value_lo), step_err) = dd_add_with_err(
            self.inner.value,
            self.inner.value_lo,
            rhs.inner.value,
            rhs.inner.value_lo,
        )?;
        let value_err_bound = self.inner.value_err_bound + rhs.inner.value_err_bound + step_err;
        if !value_err_bound.is_finite() {
            return Err(SoError::NumericalInstability(
                "Estimate::try_add: scalar error bound overflowed".to_owned(),
            ));
        }
        let mut out = Vec::with_capacity(self.inner.contributions.len());
        for (root_idx, (&u, &v)) in self
            .inner
            .contributions
            .iter()
            .zip(rhs.inner.contributions.iter())
            .enumerate()
        {
            let s = u + v;
            if !s.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "Estimate::try_add: non-finite contribution sum at root index {root_idx}"
                )));
            }
            out.push(s);
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(out),
                support: self.inner.support.union(&rhs.inner.support),
                leaves: merge_leaves(&self.inner.leaves, &rhs.inner.leaves),
                denominators: merge_denominators(
                    &self.inner.denominators,
                    &rhs.inner.denominators,
                    None,
                ),
                label: compose_binary_label("+", self.label(), rhs.label()),
            }),
        })
    }

    /// Subtract `rhs` from `self` on the shared root sample (`self - rhs`).
    ///
    /// Contributions are subtracted in root order before any variance reduction, preserving
    /// exact cancellation (including `a.try_sub(&a)`). Two-part scalar centers are combined
    /// with error-free TwoSum renormalization. Support is the union of declared leaf supports;
    /// shared leaves and random denominators are deduplicated by object identity.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `self` and `rhs` do not share the same root
    /// [`crate::Sample`], or [`SoError::NumericalInstability`] on overflow.
    pub fn try_sub(&self, rhs: &Self) -> SoResult<Self> {
        self.require_same_root(rhs, "try_sub")?;
        let (value, value_lo, value_err_bound) = if Arc::ptr_eq(&self.inner, &rhs.inner) {
            (0.0, 0.0, 0.0)
        } else {
            let ((v_hi, v_lo), step_err) = dd_add_with_err(
                self.inner.value,
                self.inner.value_lo,
                -rhs.inner.value,
                -rhs.inner.value_lo,
            )?;
            let err = self.inner.value_err_bound + rhs.inner.value_err_bound + step_err;
            if !err.is_finite() {
                return Err(SoError::NumericalInstability(
                    "Estimate::try_sub: scalar error bound overflowed".to_owned(),
                ));
            }
            (v_hi, v_lo, err)
        };
        let mut diff = Vec::with_capacity(self.inner.contributions.len());
        for (root_idx, (&u, &v)) in self
            .inner
            .contributions
            .iter()
            .zip(rhs.inner.contributions.iter())
            .enumerate()
        {
            let d = u - v;
            if !d.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "Estimate::try_sub: non-finite contribution difference at root index {root_idx}"
                )));
            }
            diff.push(d);
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(diff),
                support: self.inner.support.union(&rhs.inner.support),
                leaves: merge_leaves(&self.inner.leaves, &rhs.inner.leaves),
                denominators: merge_denominators(
                    &self.inner.denominators,
                    &rhs.inner.denominators,
                    None,
                ),
                label: compose_binary_label("-", self.label(), rhs.label()),
            }),
        })
    }

    /// Multiply `self` by `rhs` on the shared root sample (`self * rhs`), applying the
    /// exact-aligned first-order product rule $d_i = \hat{b}\,u_i + \hat{a}\,v_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `self` and `rhs` do not share the same root
    /// [`crate::Sample`], or [`SoError::NumericalInstability`] on overflow or nonzero
    /// contribution underflow.
    pub fn try_mul(&self, rhs: &Self) -> SoResult<Self> {
        self.require_same_root(rhs, "try_mul")?;
        let ((value, value_lo), value_err_bound) = dd_mul_with_err(
            self.inner.value,
            self.inner.value_lo,
            self.inner.value_err_bound,
            rhs.inner.value,
            rhs.inner.value_lo,
            rhs.inner.value_err_bound,
            "try_mul",
        )?;
        let a_split = SplitScalar::from_parts(self.inner.value, self.inner.value_lo);
        let b_split = SplitScalar::from_parts(rhs.inner.value, rhs.inner.value_lo);
        let mut out = Vec::with_capacity(self.inner.contributions.len());
        for (root_idx, (&u, &v)) in self
            .inner
            .contributions
            .iter()
            .zip(rhs.inner.contributions.iter())
            .enumerate()
        {
            out.push(product_contrib(a_split, b_split, u, v, root_idx)?);
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(out),
                support: self.inner.support.union(&rhs.inner.support),
                leaves: merge_leaves(&self.inner.leaves, &rhs.inner.leaves),
                denominators: merge_denominators(
                    &self.inner.denominators,
                    &rhs.inner.denominators,
                    None,
                ),
                label: compose_binary_label("*", self.label(), rhs.label()),
            }),
        })
    }

    /// Divide `self` by a random denominator `rhs` on the shared root sample (`self / rhs`),
    /// applying the exact-aligned first-order quotient rule
    /// $d_i = (\hat{b}\,u_i - \hat{a}\,v_i) / \hat{b}^2$.
    ///
    /// Exact zero denominators fail immediately with [`SoError::InvalidInput`]. Nonzero
    /// random denominators are recorded by immutable estimate identity for variance- and
    /// level-dependent stability checking during [`Estimate::infer`] and [`Estimate::explain`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on mismatched roots or exact zero denominator, or
    /// [`SoError::NumericalInstability`] if the ratio or any mathematically nonzero
    /// quotient-rule contribution overflows or underflows to `0.0` in `f64`.
    pub fn try_div(&self, rhs: &Self) -> SoResult<Self> {
        self.require_same_root(rhs, "try_div")?;
        if rhs.inner.value == 0.0 {
            return Err(SoError::InvalidInput(
                "Estimate::try_div: division by exact zero denominator".to_owned(),
            ));
        }
        let ((value, value_lo), value_err_bound) = dd_div_with_err(
            self.inner.value,
            self.inner.value_lo,
            self.inner.value_err_bound,
            rhs.inner.value,
            rhs.inner.value_lo,
            rhs.inner.value_err_bound,
            "try_div",
        )?;

        let a_split = SplitScalar::from_parts(self.inner.value, self.inner.value_lo);
        let b_split = SplitScalar::from_parts(rhs.inner.value, rhs.inner.value_lo);
        let b_sq = split_square_mantissa(b_split)?;

        let mut out = Vec::with_capacity(self.inner.contributions.len());
        for (root_idx, (&u, &v)) in self
            .inner
            .contributions
            .iter()
            .zip(rhs.inner.contributions.iter())
            .enumerate()
        {
            out.push(quotient_contrib(
                a_split, b_split, b_sq, u, v, "try_div", root_idx,
            )?);
        }

        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(out),
                support: self.inner.support.union(&rhs.inner.support),
                leaves: merge_leaves(&self.inner.leaves, &rhs.inner.leaves),
                denominators: merge_denominators(
                    &self.inner.denominators,
                    &rhs.inner.denominators,
                    Some(&rhs.inner),
                ),
                label: compose_binary_label("/", self.label(), rhs.label()),
            }),
        })
    }

    /// Add a finite known constant (`self + k`).
    ///
    /// Shares the immutable contribution buffer with zero copy while creating a distinct
    /// estimate identity (so `d` and `d + k` are never conflated as denominators) and
    /// combining the two-part scalar center with error-free TwoSum renormalization.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `k` is non-finite, or
    /// [`SoError::NumericalInstability`] if `self.value() + k` overflows.
    pub fn try_add_const(&self, k: f64) -> SoResult<Self> {
        check_finite_const("try_add_const", k)?;
        let ((value, value_lo), step_err) =
            dd_add_with_err(self.inner.value, self.inner.value_lo, k, 0.0)?;
        let value_err_bound = self.inner.value_err_bound + step_err;
        if !value_err_bound.is_finite() {
            return Err(SoError::NumericalInstability(
                "Estimate::try_add_const: scalar error bound overflowed".to_owned(),
            ));
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::clone(&self.inner.contributions),
                support: self.inner.support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: Arc::clone(&self.inner.denominators),
                label: compose_binary_label("+", self.label(), &format!("{k}")),
            }),
        })
    }

    /// Subtract a finite known constant (`self - k`).
    ///
    /// Shares the immutable contribution buffer with zero copy while creating a distinct
    /// estimate identity (so `d` and `d - k` are never conflated as denominators) and
    /// combining the two-part scalar center with error-free TwoSum renormalization.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `k` is non-finite, or
    /// [`SoError::NumericalInstability`] if `self.value() - k` overflows.
    pub fn try_sub_const(&self, k: f64) -> SoResult<Self> {
        check_finite_const("try_sub_const", k)?;
        let ((value, value_lo), step_err) =
            dd_add_with_err(self.inner.value, self.inner.value_lo, -k, 0.0)?;
        let value_err_bound = self.inner.value_err_bound + step_err;
        if !value_err_bound.is_finite() {
            return Err(SoError::NumericalInstability(
                "Estimate::try_sub_const: scalar error bound overflowed".to_owned(),
            ));
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::clone(&self.inner.contributions),
                support: self.inner.support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: Arc::clone(&self.inner.denominators),
                label: compose_binary_label("-", self.label(), &format!("{k}")),
            }),
        })
    }

    /// Subtract `self` from a finite known constant (`k - self`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `k` is non-finite, or
    /// [`SoError::NumericalInstability`] if `k - self.value()` overflows.
    pub fn try_rsub_const(&self, k: f64) -> SoResult<Self> {
        check_finite_const("try_rsub_const", k)?;
        let ((value, value_lo), step_err) =
            dd_add_with_err(k, 0.0, -self.inner.value, -self.inner.value_lo)?;
        let value_err_bound = self.inner.value_err_bound + step_err;
        if !value_err_bound.is_finite() {
            return Err(SoError::NumericalInstability(
                "Estimate::try_rsub_const: scalar error bound overflowed".to_owned(),
            ));
        }
        let negated: Vec<f64> = self
            .inner
            .contributions
            .iter()
            .map(|&c| if c == 0.0 { 0.0 } else { -c })
            .collect();
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(negated),
                support: self.inner.support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: Arc::clone(&self.inner.denominators),
                label: compose_binary_label("-", &format!("{k}"), self.label()),
            }),
        })
    }

    /// Multiply `self` by a finite known constant (`self * k`).
    ///
    /// Multiplying by exact `0.0` retains root identity, support, participating leaves, and
    /// recorded random denominators so subsequent inference enforces design and denominator
    /// checks before reporting `Degenerate`. Multiplying a nonzero contribution by a nonzero
    /// constant that underflows to `0.0` in `f64` fails explicitly with
    /// [`SoError::NumericalInstability`] rather than masquerading as exact cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `k` is non-finite, or
    /// [`SoError::NumericalInstability`] on overflow or nonzero contribution underflow.
    pub fn try_mul_const(&self, k: f64) -> SoResult<Self> {
        check_finite_const("try_mul_const", k)?;
        let ((value, value_lo), value_err_bound) = if k == 0.0 {
            ((0.0, 0.0), 0.0)
        } else {
            dd_mul_with_err(
                self.inner.value,
                self.inner.value_lo,
                self.inner.value_err_bound,
                k,
                0.0,
                0.0,
                "try_mul_const",
            )?
        };
        let mut out = Vec::with_capacity(self.inner.contributions.len());
        if k == 0.0 {
            out.resize(self.inner.contributions.len(), 0.0);
        } else {
            for (root_idx, &u) in self.inner.contributions.iter().enumerate() {
                if u == 0.0 {
                    out.push(0.0);
                    continue;
                }
                let s = u * k;
                if !s.is_finite() || s == 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "Estimate::try_mul_const: nonzero scaled contribution not representable at root index {root_idx}"
                    )));
                }
                out.push(s);
            }
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(out),
                support: self.inner.support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: Arc::clone(&self.inner.denominators),
                label: compose_binary_label("*", self.label(), &format!("{k}")),
            }),
        })
    }

    /// Divide `self` by a known finite nonzero constant (`self / k`).
    ///
    /// Known nonzero constants are not random denominators and require no stability check.
    /// Dividing a nonzero contribution by `k` that underflows to `0.0` in `f64` fails
    /// explicitly with [`SoError::NumericalInstability`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `k` is non-finite, [`SoError::InvalidInput`]
    /// if `k == 0.0`, or [`SoError::NumericalInstability`] on overflow or nonzero underflow.
    pub fn try_div_const(&self, k: f64) -> SoResult<Self> {
        check_finite_const("try_div_const", k)?;
        if k == 0.0 {
            return Err(SoError::InvalidInput(
                "Estimate::try_div_const: division by exact zero constant".to_owned(),
            ));
        }
        let ((value, value_lo), value_err_bound) = dd_div_with_err(
            self.inner.value,
            self.inner.value_lo,
            self.inner.value_err_bound,
            k,
            0.0,
            0.0,
            "try_div_const",
        )?;
        let mut out = Vec::with_capacity(self.inner.contributions.len());
        for (root_idx, &u) in self.inner.contributions.iter().enumerate() {
            if u == 0.0 {
                out.push(0.0);
                continue;
            }
            let s = u / k;
            if !s.is_finite() || s == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "Estimate::try_div_const: nonzero scaled contribution not representable at root index {root_idx}"
                )));
            }
            out.push(s);
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(out),
                support: self.inner.support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: Arc::clone(&self.inner.denominators),
                label: compose_binary_label("/", self.label(), &format!("{k}")),
            }),
        })
    }

    /// Divide a known finite constant by `self` (`k / self`), recording `self` as a random
    /// denominator for subsequent stability checks and evaluating $-k v_i / \hat{b}^2$ via
    /// exponent-aligned scaling.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `k` is non-finite, [`SoError::InvalidInput`]
    /// if `self.value() == 0.0`, or [`SoError::NumericalInstability`] on overflow or nonzero
    /// contribution underflow.
    pub fn try_rdiv_const(&self, k: f64) -> SoResult<Self> {
        check_finite_const("try_rdiv_const", k)?;
        if self.inner.value == 0.0 {
            return Err(SoError::InvalidInput(
                "Estimate::try_rdiv_const: division by exact zero denominator".to_owned(),
            ));
        }
        let ((value, value_lo), value_err_bound) = dd_div_with_err(
            k,
            0.0,
            0.0,
            self.inner.value,
            self.inner.value_lo,
            self.inner.value_err_bound,
            "try_rdiv_const",
        )?;
        let k_split = SplitScalar::from_parts(k, 0.0);
        let b_split = SplitScalar::from_parts(self.inner.value, self.inner.value_lo);
        let b_sq = split_square_mantissa(b_split)?;

        let mut out = Vec::with_capacity(self.inner.contributions.len());
        for (root_idx, &v) in self.inner.contributions.iter().enumerate() {
            out.push(quotient_contrib(
                k_split,
                b_split,
                b_sq,
                0.0,
                v,
                "try_rdiv_const",
                root_idx,
            )?);
        }
        Ok(Self {
            inner: Arc::new(EstimateInner {
                sample: Arc::clone(&self.inner.sample),
                value,
                value_lo,
                value_err_bound,
                contributions: Arc::new(out),
                support: self.inner.support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: merge_denominators(&self.inner.denominators, &[], Some(&self.inner)),
                label: compose_binary_label("/", &format!("{k}"), self.label()),
            }),
        })
    }

    /// Construct a composable Hájek weighted mean [`Estimate`] aligned to the active retained
    /// units of `rows`.
    ///
    /// Computes the weighted mean $\hat{\mu}_w = W_1^{-1}\sum_{i \in \mathcal{A}} w_i y_i$ over
    /// retained observations with $w_i > 0$ (after applying `missing`) and registers signed
    /// unit contributions
    /// $$c_i = \frac{w_i}{W_1}(y_i - \hat{\mu}_w), \qquad \sum_{i \in \mathcal{A}} c_i = 0,$$
    /// on `rows_active` so omitted (`NaN`) and zero-weight ($w_i = 0$) rows are excluded from
    /// declared support and receive exact `0.0` root contributions. Under [`crate::InferenceVcov::Hc0`]
    /// and [`crate::InferenceVcov::Cr0`], this yields exact Taylor-linearized Horvitz–Thompson / Hájek
    /// standard errors.
    ///
    /// Internally equilibrates [`Weights::Analytic`] and [`Weights::Sampling`] weights by exact
    /// power-of-two scaling (`2^(-floor(log2(w_max)))`) so `w -> c * w` is strictly invariant
    /// (0-ULP bit-exact for dyadic `c = 2^k`).
    ///
    /// # Errors
    ///
    /// Returns:
    /// - [`SoError::DimensionMismatch`] if `y.len() != rows.len()` or non-uniform `weights`
    ///   have length `!= rows.len()`.
    /// - [`SoError::NonFiniteInput`] if `y` or `weights` contains `±Inf` (under all policies)
    ///   or `NaN` under [`MissingPolicy::Raise`].
    /// - [`SoError::InvalidInput`] if `missing` is [`MissingPolicy::Propagate`], or if `weights`
    ///   contains negative values or all-zero retained weights.
    /// - [`SoError::UnsupportedOperation`] if `weights` is [`Weights::Frequency`], since
    ///   compressed frequency rows cannot represent independent units in `HC0`/`CR0` reductions.
    /// - [`SoError::InsufficientObservations`] if fewer than 2 retained units have `w_i > 0`.
    /// - [`SoError::NumericalInstability`] if weight equilibration underflows a positive weight
    ///   or a nonzero mean/contribution cannot be represented in finite `f64`.
    pub fn weighted_mean(
        rows: &Rows,
        y: &[f64],
        weights: &Weights,
        missing: MissingPolicy,
    ) -> SoResult<Self> {
        let n_raw = rows.len();
        if y.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "weighted_mean_estimate y".to_owned(),
                expected: n_raw,
                actual: y.len(),
            });
        }
        if let Some(w) = weights.as_slice()
            && w.len() != n_raw
        {
            return Err(SoError::DimensionMismatch {
                context: "weighted_mean_estimate weights".to_owned(),
                expected: n_raw,
                actual: w.len(),
            });
        }
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "weighted_mean_estimate requires at least 2 active units".to_owned(),
                required: 2,
                actual: 0,
            });
        }

        // Unconditional ±Inf scan under all policies before policy/weight-kind checks.
        for (index, &v) in y.iter().enumerate() {
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "y".to_owned(),
                    index,
                });
            }
        }
        if let Some(w) = weights.as_slice() {
            for (index, &v) in w.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: "weights".to_owned(),
                        index,
                    });
                }
            }
        }

        missing.validate_for_estimation("weighted_mean_estimate")?;

        if matches!(weights, Weights::Frequency(_)) {
            return Err(SoError::UnsupportedOperation(
                "weighted_mean_estimate does not support compressed Weights::Frequency because each Sample row represents one independent unit in HC0/CR0 reductions; expand rows or use Uniform/Analytic/Sampling weights"
                    .to_owned(),
            ));
        }

        // Step 1: listwise MissingPolicy handling and weight slicing.
        let (rows_ret, weights_ret, y_ret_owned): (Rows, Weights, Option<Vec<f64>>) = match missing
        {
            MissingPolicy::Raise => {
                validate_finite_slice("y", y)?;
                weights.validate_len(n_raw)?;
                (rows.clone(), weights.clone(), None)
            }
            MissingPolicy::Omit => {
                let kept_rows = match weights.as_slice() {
                    Some(w) => missing.listwise_kept_rows(n_raw, &[("y", y), ("weights", w)])?,
                    None => missing.listwise_kept_rows(n_raw, &[("y", y)])?,
                };
                if kept_rows.len() == n_raw {
                    weights.validate_len(n_raw)?;
                    (rows.clone(), weights.clone(), None)
                } else {
                    let w_sel = weights.select_rows(&kept_rows)?;
                    let r_sel = rows.select_local_indices(&kept_rows)?;
                    let y_sel: Vec<f64> = kept_rows.iter().map(|&idx| y[idx]).collect();
                    (r_sel, w_sel, Some(y_sel))
                }
            }
            MissingPolicy::Propagate => {
                return Err(SoError::InvalidInput(
                    "weighted_mean_estimate does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
                        .to_owned(),
                ));
            }
        };

        let y_ret: &[f64] = y_ret_owned.as_deref().unwrap_or(y);
        let n_ret = y_ret.len();

        // Uniform fast path: reuse exact unweighted mean_estimate_parts with zero extra allocations.
        if weights_ret.is_uniform() {
            if n_ret < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "weighted_mean_estimate requires at least 2 active units (w_i > 0)"
                        .to_owned(),
                    required: 2,
                    actual: n_ret,
                });
            }
            let parts = mean_estimate_parts(y_ret).map_err(|err| match err {
                SoError::NonFiniteInput { index, .. } => SoError::NonFiniteInput {
                    name: "y".to_owned(),
                    index,
                },
                other => other,
            })?;
            return Self::from_owned_contributions_two_part(
                &rows_ret,
                parts.mean,
                parts.mean_lo,
                parts.err_bound,
                parts.contributions,
                "weighted_mean",
            );
        }

        // Step 2: filter strictly positive active units (w_i > 0) without allocating when all
        // retained weights are already positive.
        let Some(w_ret) = weights_ret.as_slice() else {
            return Err(SoError::InvalidInput(
                "weighted_mean_estimate: expected explicit weight slice".to_owned(),
            ));
        };
        let mut n_act = 0usize;
        let mut min_w_pos = f64::INFINITY;
        let mut w_max = 0.0_f64;
        for &wv in w_ret {
            if wv > 0.0 {
                n_act += 1;
                if wv < min_w_pos {
                    min_w_pos = wv;
                }
                if wv > w_max {
                    w_max = wv;
                }
            }
        }
        if n_act < 2 {
            return Err(SoError::InsufficientObservations {
                context: "weighted_mean_estimate requires at least 2 active units (w_i > 0)"
                    .to_owned(),
                required: 2,
                actual: n_act,
            });
        }

        let (rows_active, y_active_owned, w_active_owned): (
            Rows,
            Option<Vec<f64>>,
            Option<Vec<f64>>,
        ) = if n_act == n_ret {
            (rows_ret, None, None)
        } else {
            let mut active_rel = Vec::with_capacity(n_act);
            let mut y_act_vec = Vec::with_capacity(n_act);
            let mut w_act_vec = Vec::with_capacity(n_act);
            for (idx, &wv) in w_ret.iter().enumerate() {
                if wv > 0.0 {
                    active_rel.push(idx);
                    y_act_vec.push(y_ret[idx]);
                    w_act_vec.push(wv);
                }
            }
            let r_act = rows_ret.select_local_indices(&active_rel)?;
            (r_act, Some(y_act_vec), Some(w_act_vec))
        };
        let y_act: &[f64] = y_active_owned.as_deref().unwrap_or(y_ret);
        let w_act: &[f64] = w_active_owned.as_deref().unwrap_or(w_ret);

        // Step 3: single-pass constant shortcut & scale inspection.
        let first_y = y_act[0];
        let mut all_equal = true;
        let mut min_y = first_y;
        let mut max_y = first_y;
        let mut max_abs = first_y.abs();
        for &v in &y_act[1..] {
            if v != first_y {
                all_equal = false;
            }
            if v < min_y {
                min_y = v;
            }
            if v > max_y {
                max_y = v;
            }
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
        }

        let e_w = pow2_exponent(w_max);
        let min_w_eq = scale_by_pow2_exp(min_w_pos, -e_w);
        if all_equal && min_w_eq > 0.0 {
            return Self::from_owned_contributions_two_part(
                &rows_active,
                first_y,
                0.0,
                0.0,
                vec![0.0_f64; n_act],
                "weighted_mean",
            );
        }

        // Step 4: zero-temp-alloc ordinary-scale certified fast path.
        let span = max_y - min_y;
        if (-1022..=1023).contains(&(-e_w))
            && min_w_eq >= 1.0e-140
            && (1.0e-140..=1.0e140).contains(&max_abs)
            && span > 1.0e-140
            && n_act <= 16_777_216
            && let Some(est) =
                try_weighted_mean_fast(&rows_active, y_act, w_act, min_y, max_y, e_w)?
        {
            return Ok(est);
        }

        // Exact fallback for extreme scales, subnormals, or adversarial cancellations.
        let w_eq = weights_ret.equilibrated_active(n_ret)?;
        let w_sum = neumaier_sum(&w_eq)?;
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(SoError::NumericalInstability(
                "weighted_mean_estimate: equilibrated weight sum is not finite positive".to_owned(),
            ));
        }

        if all_equal {
            return Self::from_owned_contributions_two_part(
                &rows_active,
                first_y,
                0.0,
                0.0,
                vec![0.0_f64; n_act],
                "weighted_mean",
            );
        }

        const TINY_THRESHOLD: f64 = f64::from_bits(((1023 - 900) as u64) << 52);
        let e_py: i32 = if max_abs > 1.0e280 {
            -512
        } else if max_abs > 0.0 && max_abs < TINY_THRESHOLD {
            512
        } else {
            0
        };
        let min_s = scale_by_pow2_exp(min_y, e_py);
        let max_s = scale_by_pow2_exp(max_y, e_py);
        let anchor = sterbenz_anchor(min_s, max_s);

        let mut terms0 = Vec::with_capacity(n_act.saturating_mul(2));
        for (&yi, &wi) in y_act.iter().zip(w_eq.iter()) {
            let shifted = scale_by_pow2_exp(yi, e_py) - anchor;
            let (p_hi, p_lo) = two_prod(wi, shifted);
            terms0.push(p_hi);
            terms0.push(p_lo);
        }
        let s0 = neumaier_sum(&terms0)?;
        let m0 = s0 / w_sum;
        if !m0.is_finite() {
            return Err(SoError::NumericalInstability(
                "weighted_mean_estimate: initial weighted mean is non-finite".to_owned(),
            ));
        }

        let mut res_hi = Vec::with_capacity(n_act);
        let mut res_lo = Vec::with_capacity(n_act);
        let mut corr_terms = Vec::with_capacity(n_act.saturating_mul(4));
        for (&yi, &wi) in y_act.iter().zip(w_eq.iter()) {
            let shifted = scale_by_pow2_exp(yi, e_py) - anchor;
            let (hi, lo) = two_sum(shifted, -m0);
            if !hi.is_finite() || !lo.is_finite() {
                return Err(SoError::NumericalInstability(
                    "weighted_mean_estimate: residual split overflowed".to_owned(),
                ));
            }
            res_hi.push(hi);
            res_lo.push(lo);
            let (ph1, pl1) = two_prod(wi, hi);
            let (ph2, pl2) = two_prod(wi, lo);
            corr_terms.push(ph1);
            corr_terms.push(pl1);
            corr_terms.push(ph2);
            corr_terms.push(pl2);
        }
        let corr_sum = neumaier_sum(&corr_terms)?;
        let delta = corr_sum / w_sum;
        if !delta.is_finite() {
            return Err(SoError::NumericalInstability(
                "weighted_mean_estimate: refined mean correction is non-finite".to_owned(),
            ));
        }

        let ((s1_hi, s1_lo), e1) = dd_add_with_err(anchor, 0.0, m0, 0.0)?;
        let ((ms_hi, ms_lo), e2) = dd_add_with_err(s1_hi, s1_lo, delta, 0.0)?;
        let mu_hi = scale_by_pow2_exp(ms_hi, -e_py);
        let mut mu_lo = scale_by_pow2_exp(ms_lo, -e_py);
        let raw_delta_err = 4.0 * f64::EPSILON * delta.abs();
        let mut err_bound = scale_by_pow2_exp(e1 + e2 + raw_delta_err, -e_py);
        if (ms_lo != 0.0 && mu_lo == 0.0) || (delta != 0.0 && raw_delta_err == 0.0) {
            err_bound += f64::from_bits(1);
        }
        if !mu_hi.is_finite() || !mu_lo.is_finite() || !err_bound.is_finite() {
            return Err(SoError::NumericalInstability(
                "weighted_mean_estimate: weighted mean is non-finite".to_owned(),
            ));
        }
        if mu_hi == 0.0 {
            mu_lo = 0.0;
        }

        let (md, ed) = frexp_f64(w_sum);
        let mut contribs = Vec::with_capacity(n_act);
        for i in 0..n_act {
            let r_scaled = neumaier_sum(&[res_hi[i], res_lo[i], -delta])?;
            if r_scaled == 0.0 {
                contribs.push(0.0);
                continue;
            }
            let (mw, ew) = frexp_f64(w_eq[i]);
            let (mr, er) = frexp_f64(r_scaled);
            let c = scale_by_pow2_exp((mw * mr) / md, (ew + er - e_py) - ed);
            if !c.is_finite() || c == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "weighted_mean_estimate: nonzero contribution not representable at active index {i}"
                )));
            }
            contribs.push(c);
        }

        Self::from_owned_contributions_two_part(
            &rows_active,
            mu_hi,
            mu_lo,
            err_bound,
            contribs,
            "weighted_mean",
        )
    }

    /// Compute pointwise first-order normal inference under `request`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::NonFiniteInput`],
    /// [`SoError::InsufficientObservations`], or [`SoError::NumericalInstability`] when the
    /// request, cluster design, or numerical evaluation is invalid.
    pub fn infer(&self, request: &InferenceRequest) -> SoResult<Inference> {
        crate::infer::run_infer(&self.inner, request)
    }

    /// Produce a structured audit trail of inputs, leaf provenance, denominator checks,
    /// variance policy, and assumptions under `request` without refitting or exposing raw IDs.
    ///
    /// Shares the exact same internal validation and numerical evaluation as [`Estimate::infer`].
    ///
    /// # Errors
    ///
    /// Returns the exact same validation and numerical errors as [`Estimate::infer`].
    pub fn explain(&self, request: &InferenceRequest) -> SoResult<Explanation> {
        crate::infer::run_explain(&self.inner, request)
    }

    /// Assemble a compact, `serde`-serializable [`EvidenceReport`] separating mechanically
    /// verified runtime checks from unverified statistical assumptions under `request`.
    ///
    /// Equivalent to `Ok(self.explain(request)?.to_evidence_report())`.
    ///
    /// # Errors
    ///
    /// Returns the exact same validation and numerical errors as [`Estimate::infer`].
    pub fn evidence(&self, request: &InferenceRequest) -> SoResult<EvidenceReport> {
        Ok(self.explain(request)?.to_evidence_report())
    }

    /// Compare inference across two or more variance designs (`requests`), producing a
    /// structured [`crate::evidence::InferenceComparison`] (`COMPARISON_SCHEMA_VERSION = 2`)
    /// with SE inflation ratios, variance design effects, CI overlap (IoU), and discordance checks.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `requests.len() < 2`, or propagates any
    /// validation/numerical error from [`Estimate::explain`].
    pub fn compare_inference(
        &self,
        requests: &[InferenceRequest],
    ) -> SoResult<crate::evidence::InferenceComparison> {
        crate::evidence::compare_inference(self, requests, None, None)
    }

    /// Return the scalar point estimate.
    #[inline]
    #[must_use]
    pub fn value(&self) -> f64 {
        self.inner.value
    }

    /// Return the descriptive label of this estimate (bounded for composite expressions).
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.inner.label
    }

    /// Return the root sample unit count $N$.
    #[inline]
    #[must_use]
    pub fn n_root(&self) -> usize {
        self.inner.sample.n_units()
    }

    /// Return the number of root units in the declared union support.
    #[inline]
    #[must_use]
    pub fn support_len(&self) -> usize {
        self.inner.support.count()
    }

    /// Return the number of distinct root clusters represented on the union support,
    /// or `None` if the root sample has no cluster labels.
    #[must_use]
    pub fn active_clusters(&self) -> Option<usize> {
        self.inner.active_clusters()
    }

    /// Return the number of distinct second-axis root clusters represented on the union support,
    /// or `None` if the root sample has no second cluster axis.
    #[must_use]
    pub fn active_second_clusters(&self) -> Option<usize> {
        self.inner.active_second_clusters()
    }

    /// Return the number of distinct `(c1, c2)` cluster intersections represented on the union
    /// support, or `None` if the root sample has no second cluster axis.
    #[must_use]
    pub fn active_cluster_intersections(&self) -> Option<usize> {
        self.inner.active_cluster_intersections()
    }

    /// Iterate over the participating leaf metadata entries (deduplicated by identity).
    pub fn leaves(&self) -> impl ExactSizeIterator<Item = &LeafInfo> {
        self.inner.leaves.iter().map(LeafRecord::info)
    }

    /// Return `true` if `self` and `other` reference the exact same immutable estimate node.
    #[inline]
    #[must_use]
    pub fn same_identity(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn contributions(&self) -> &[f64] {
        self.inner.contributions()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn support(&self) -> &Support {
        self.inner.support()
    }
}

#[cfg(test)]
mod weighted_mean_tests {
    use super::*;
    use crate::{InferenceRequest, InferenceStatus, InferenceVcov, Sample, weighted_mean_estimate};

    #[test]
    fn hajek_weighted_mean_hc0_cr0_scale_and_dead_row_invariance() {
        let ids = [10_i64, 20, 30, 40, 50, 60];
        let clusters = [1_i64, 1, 2, 2, 3, 3];
        let y = [1.2, 2.1, 2.9, 4.2, 5.1, 3.7];
        let pw = [0.5, 1.5, 2.0, 0.8, 1.2, 1.0];

        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let rows = sample.rows();
        let w_samp = Weights::sampling(pw.to_vec()).unwrap();
        let est = weighted_mean_estimate(&rows, &y, &w_samp, MissingPolicy::Raise).unwrap();

        // Independent textbook Hajek mean, HC0 SE, and CR0 SE.
        let w1: f64 = pw.iter().sum();
        let mu_ref: f64 = y
            .iter()
            .zip(pw.iter())
            .map(|(&yi, &wi)| wi * yi)
            .sum::<f64>()
            / w1;
        let c_ref: Vec<f64> = y
            .iter()
            .zip(pw.iter())
            .map(|(&yi, &wi)| (wi / w1) * (yi - mu_ref))
            .collect();
        let hc0_se_ref = c_ref.iter().map(|&c| c * c).sum::<f64>().sqrt();
        let mut g_sums = [0.0_f64; 3];
        for (i, &c) in c_ref.iter().enumerate() {
            g_sums[(clusters[i] - 1) as usize] += c;
        }
        let cr0_se_ref = g_sums.iter().map(|&s| s * s).sum::<f64>().sqrt();

        assert!((est.value() - mu_ref).abs() < 1e-14);
        assert_eq!(est.support_len(), 6);
        assert_eq!(est.active_clusters(), Some(3));
        let leaf = est.leaves().next().unwrap();
        assert!(leaf.centering_residual.abs() < 1e-15);
        assert!(leaf.relative_centering_residual.unwrap() < 1e-14);

        let hc0 = est
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        let cr0 = est
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();
        assert_eq!(hc0.status, InferenceStatus::Ok);
        assert_eq!(cr0.status, InferenceStatus::Ok);
        assert!((hc0.std_error.unwrap() - hc0_se_ref).abs() < 1e-14);
        assert!((cr0.std_error.unwrap() - cr0_se_ref).abs() < 1e-14);

        // 0-ULP dyadic scale invariance (w -> 8.0 * w).
        let pw_8 = Weights::sampling(pw.iter().map(|&v| v * 8.0).collect()).unwrap();
        let est_8 = weighted_mean_estimate(&rows, &y, &pw_8, MissingPolicy::Raise).unwrap();
        assert_eq!(est.value().to_bits(), est_8.value().to_bits());
        assert_eq!(
            hc0.std_error.unwrap().to_bits(),
            est_8
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .std_error
                .unwrap()
                .to_bits()
        );
        assert_eq!(
            cr0.std_error.unwrap().to_bits(),
            est_8
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .std_error
                .unwrap()
                .to_bits()
        );

        // Arbitrary positive scale invariance (w -> 7.5 * w and w -> 1e120 * w and 1e-120 * w).
        for factor in [7.5_f64, 1e120_f64, 1e-120_f64] {
            let w_sc = Weights::sampling(pw.iter().map(|&v| v * factor).collect()).unwrap();
            let est_sc = weighted_mean_estimate(&rows, &y, &w_sc, MissingPolicy::Raise).unwrap();
            assert!((est_sc.value() - est.value()).abs() <= 1e-14 * est.value().abs().max(1.0));
            let hc_sc = est_sc
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .std_error
                .unwrap();
            let cr_sc = est_sc
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .std_error
                .unwrap();
            assert!((hc_sc - hc0.std_error.unwrap()).abs() <= 1e-14);
            assert!((cr_sc - cr0.std_error.unwrap()).abs() <= 1e-14);
        }

        // Zero-weight dead-row & dead-cluster padding invariance.
        let ids_pad = [10_i64, 20, 30, 40, 50, 60, 70, 80];
        let clusters_pad = [1_i64, 1, 2, 2, 3, 3, 99, 100];
        let y_pad = [1.2, 2.1, 2.9, 4.2, 5.1, 3.7, -1.0e6, 1.0e6];
        let pw_pad = [0.5, 1.5, 2.0, 0.8, 1.2, 1.0, 0.0, 0.0];
        let sample_pad = Sample::new(&ids_pad, Some(&clusters_pad)).unwrap();
        let est_pad = weighted_mean_estimate(
            &sample_pad.rows(),
            &y_pad,
            &Weights::sampling(pw_pad.to_vec()).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();
        assert_eq!(est_pad.support_len(), 6);
        assert_eq!(est_pad.active_clusters(), Some(3));
        assert_eq!(est_pad.value().to_bits(), est.value().to_bits());
        assert_eq!(
            est_pad
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .std_error
                .unwrap()
                .to_bits(),
            hc0.std_error.unwrap().to_bits()
        );
        assert_eq!(
            est_pad
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .std_error
                .unwrap()
                .to_bits(),
            cr0.std_error.unwrap().to_bits()
        );
        assert_eq!(est_pad.contributions()[6], 0.0);
        assert_eq!(est_pad.contributions()[7], 0.0);
    }

    #[test]
    fn hajek_weighted_mean_omit_composition_and_refusals() {
        let ids = [1_i64, 2, 3, 4, 5, 6];
        let clusters = [10_i64, 10, 20, 20, 30, 30];
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let rows = sample.rows();

        // MissingPolicy::Omit drops NaN in y (row 1) and NaN in weights (row 4).
        let y_na = [1.0, f64::NAN, 3.0, 5.0, 9.0, 7.0];
        let w_na = Weights::Sampling(vec![1.0, 2.0, 3.0, 1.0, f64::NAN, 2.0]);
        let est_omit = weighted_mean_estimate(&rows, &y_na, &w_na, MissingPolicy::Omit).unwrap();
        assert_eq!(est_omit.support_len(), 4);
        assert_eq!(est_omit.active_clusters(), Some(3));

        // Matches selecting kept rows directly on the same Sample.
        let rows_kept = sample.select(&[1, 3, 4, 6]).unwrap();
        let est_direct = weighted_mean_estimate(
            &rows_kept,
            &[1.0, 3.0, 5.0, 7.0],
            &Weights::sampling(vec![1.0, 3.0, 1.0, 2.0]).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();
        assert_eq!(est_omit.value().to_bits(), est_direct.value().to_bits());
        let diff = est_omit.try_sub(&est_direct).unwrap();
        assert_eq!(diff.value(), 0.0);
        assert!(diff.contributions().iter().all(|&c| c.abs() <= 1e-16));

        // Large constant shift (+1e12) retains full two-part center and contribution accuracy.
        let y_base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y_shift: Vec<f64> = y_base.iter().map(|&v| v + 1.0e12).collect();
        let aw = Weights::analytic(vec![0.5, 1.5, 2.0, 0.8, 1.2, 1.0]).unwrap();
        let est_base = weighted_mean_estimate(&rows, &y_base, &aw, MissingPolicy::Raise).unwrap();
        let est_shift = weighted_mean_estimate(&rows, &y_shift, &aw, MissingPolicy::Raise).unwrap();
        let unshifted = est_shift.try_sub_const(1.0e12).unwrap();
        assert!((unshifted.value() - est_base.value()).abs() < 1e-13);
        let se_base = est_base
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let se_shift = est_shift
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert!((se_base - se_shift).abs() < 1e-13);

        // Uniform parity.
        let est_u = weighted_mean_estimate(&rows, &y_base, &Weights::Uniform, MissingPolicy::Raise)
            .unwrap();
        let est_u_eq = weighted_mean_estimate(
            &rows,
            &y_base,
            &Weights::analytic(vec![3.0; 6]).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();
        assert!((est_u.value() - est_u_eq.value()).abs() < 1e-15);

        // Negative / refusal tests.
        // 1. Frequency refused with UnsupportedOperation.
        assert!(matches!(
            weighted_mean_estimate(
                &rows,
                &y_base,
                &Weights::frequency(vec![2.0, 1.0, 3.0, 1.0, 2.0, 1.0]).unwrap(),
                MissingPolicy::Raise,
            ),
            Err(SoError::UnsupportedOperation(_))
        ));

        // 2. MissingPolicy::Propagate refused with InvalidInput.
        assert!(matches!(
            weighted_mean_estimate(&rows, &y_base, &aw, MissingPolicy::Propagate),
            Err(SoError::InvalidInput(_))
        ));

        // 3. ±Inf rejected with NonFiniteInput under ALL policies (Raise, Omit, Propagate).
        let y_inf = [1.0, f64::INFINITY, f64::NAN, 4.0, 5.0, 6.0];
        let w_inf = Weights::Sampling(vec![1.0, 1.0, 1.0, f64::NEG_INFINITY, 1.0, 1.0]);
        for pol in [
            MissingPolicy::Raise,
            MissingPolicy::Omit,
            MissingPolicy::Propagate,
        ] {
            assert!(matches!(
                weighted_mean_estimate(&rows, &y_inf, &aw, pol),
                Err(SoError::NonFiniteInput { name, index: 1 }) if name == "y"
            ));
            assert!(matches!(
                weighted_mean_estimate(&rows, &y_base, &w_inf, pol),
                Err(SoError::NonFiniteInput { name, index: 3 }) if name == "weights"
            ));
        }

        // 4. All-zero retained weights after Omit -> InvalidInput.
        let y_drop_pos = [1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN];
        let w_zero_rem = Weights::Sampling(vec![0.0, 0.0, 0.0, 0.0, 0.0, 5.0]);
        assert!(matches!(
            weighted_mean_estimate(&rows, &y_drop_pos, &w_zero_rem, MissingPolicy::Omit),
            Err(SoError::InvalidInput(_))
        ));

        // 5. Fewer than 2 active units -> InsufficientObservations.
        let w_one_act = Weights::Sampling(vec![0.0, 0.0, 2.5, 0.0, 0.0, 0.0]);
        assert!(matches!(
            weighted_mean_estimate(&rows, &y_base, &w_one_act, MissingPolicy::Raise),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
    }

    #[test]
    fn hajek_weighted_mean_two_prod_cancellation_and_subnormal_regressions() {
        // S3 counterexample: w = [3*(1+2^-51), 5*(1+2^-51), 1], y = [5*2^55, -3*2^55, 9].
        let eps = 2.0_f64.powi(-51);
        let w_vals = [3.0 * (1.0 + eps), 5.0 * (1.0 + eps), 1.0];
        let y_vals = [5.0 * 2.0_f64.powi(55), -3.0 * 2.0_f64.powi(55), 9.0];
        let sample = Sample::new(&[1, 2, 3], None).unwrap();
        let rows = sample.rows();
        let w = Weights::analytic(w_vals.to_vec()).unwrap();
        let est = weighted_mean_estimate(&rows, &y_vals, &w, MissingPolicy::Raise).unwrap();

        let exact_num = {
            let (p0h, p0l) = two_prod(w_vals[0], y_vals[0]);
            let (p1h, p1l) = two_prod(w_vals[1], y_vals[1]);
            let (p2h, p2l) = two_prod(w_vals[2], y_vals[2]);
            neumaier_sum(&[p0h, p0l, p1h, p1l, p2h, p2l]).unwrap()
        };
        let exact_den = neumaier_sum(&w_vals).unwrap();
        let exact_mu = exact_num / exact_den;
        assert!(
            (est.value() - exact_mu).abs() <= 1e-14,
            "got={}, exact={exact_mu}",
            est.value()
        );
        assert!(
            (est.value() - 6.333_333_333_333_331).abs() < 1e-12,
            "expected ~6.333333333333331, got {}",
            est.value()
        );
        let leaf = est.leaves().next().unwrap();
        assert!(leaf.relative_centering_residual.unwrap() < 1e-14);

        // Multi-tier cancellation [2^100, 2^60, 1, -2^100, -2^60, 3].
        let s6 = Sample::new(&[1, 2, 3, 4, 5, 6], None).unwrap();
        let p100 = 2.0_f64.powi(100);
        let p60 = 2.0_f64.powi(60);
        let y_tier = [p100, p60, 1.0, -p100, -p60, 3.0];
        let est_tier = weighted_mean_estimate(
            &s6.rows(),
            &y_tier,
            &Weights::sampling(vec![1.0; 6]).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();
        assert!((est_tier.value() - (4.0 / 6.0)).abs() <= 1e-15);

        // Subnormal inputs (< 1e-290) scale identically with 2^512-lifted inputs.
        let y_sub = [f64::from_bits(20), f64::from_bits(40), f64::from_bits(100)];
        let y_up: Vec<f64> = y_sub.iter().map(|&v| scale_by_pow2_exp(v, 512)).collect();
        let w_sub = Weights::sampling(vec![0.3, 0.7, 1.1]).unwrap();
        let est_sub = weighted_mean_estimate(&rows, &y_sub, &w_sub, MissingPolicy::Raise).unwrap();
        let est_up = weighted_mean_estimate(&rows, &y_up, &w_sub, MissingPolicy::Raise).unwrap();
        assert_eq!(
            est_sub.value().to_bits(),
            scale_by_pow2_exp(est_up.value(), -512).to_bits()
        );
        for (&cs, &cu) in est_sub
            .contributions()
            .iter()
            .zip(est_up.contributions().iter())
        {
            assert_eq!(cs.to_bits(), scale_by_pow2_exp(cu, -512).to_bits());
        }

        // Higher-mantissa subnormal (< 1e-290) also passes HC0 inference with bit-exact SE.
        let y_sub_hi = [
            f64::from_bits(20_u64 << 36),
            f64::from_bits(40_u64 << 36),
            f64::from_bits(100_u64 << 36),
        ];
        assert!(y_sub_hi.iter().all(|&v| v.is_subnormal()));
        let y_up_hi: Vec<f64> = y_sub_hi
            .iter()
            .map(|&v| scale_by_pow2_exp(v, 512))
            .collect();
        let est_sub_hi =
            weighted_mean_estimate(&rows, &y_sub_hi, &w_sub, MissingPolicy::Raise).unwrap();
        let est_up_hi =
            weighted_mean_estimate(&rows, &y_up_hi, &w_sub, MissingPolicy::Raise).unwrap();
        let se_sub = est_sub_hi
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let se_up = est_up_hi
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert_eq!(se_sub.to_bits(), scale_by_pow2_exp(se_up, -512).to_bits());
    }

    #[test]
    fn weighted_mean_fast_path_parity_dyadic_invariance_and_shift() {
        use crate::infer::{InferenceRequest, InferenceVcov};
        use crate::sample::Sample;

        // Exercise both 4-lane chunks and scalar remainder (n = 35).
        let n = 35_usize;
        let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
        let sample = Sample::new(&ids, None).unwrap();
        let rows = sample.rows();
        let y: Vec<f64> = (0..n)
            .map(|i| 1.5 + 0.37 * ((i as f64) * 0.7).sin() - 0.19 * (i as f64))
            .collect();
        let w_raw: Vec<f64> = (0..n)
            .map(|i| 0.25 + ((i * 7 + 3) % 11) as f64 * 0.31)
            .collect();
        let w_8x: Vec<f64> = w_raw.iter().map(|&v| 8.0 * v).collect();

        let est = weighted_mean_estimate(
            &rows,
            &y,
            &Weights::analytic(w_raw.clone()).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();
        let est_8x = weighted_mean_estimate(
            &rows,
            &y,
            &Weights::analytic(w_8x).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();

        // 0-ULP dyadic weight scale invariance (8 * w).
        assert_eq!(est.value().to_bits(), est_8x.value().to_bits());
        for (&c1, &c2) in est
            .contributions()
            .iter()
            .zip(est_8x.contributions().iter())
        {
            assert_eq!(c1.to_bits(), c2.to_bits());
        }

        // Verify exact reference parity (<= 1e-14).
        let mut num_terms = Vec::with_capacity(2 * n);
        for (&yi, &wi) in y.iter().zip(w_raw.iter()) {
            let (hi, lo) = two_prod(wi, yi);
            num_terms.push(hi);
            num_terms.push(lo);
        }
        let exact_mu = neumaier_sum(&num_terms).unwrap() / neumaier_sum(&w_raw).unwrap();
        assert!(
            (est.value() - exact_mu).abs() <= 1e-14,
            "fast={}, exact={exact_mu}",
            est.value()
        );
        let se = est
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();

        // 1e12 location shift invariance on fast path: use exact shifted inputs so input
        // quantization at ULP(1e12) = 2^-13 does not mask estimator accuracy.
        let shift = 1.0e12_f64;
        let y_shifted: Vec<f64> = y.iter().map(|&v| v + shift).collect();
        let y_quant_base: Vec<f64> = y_shifted.iter().map(|&v| v - shift).collect();
        let est_quant = weighted_mean_estimate(
            &rows,
            &y_quant_base,
            &Weights::sampling(w_raw.clone()).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();
        let est_shift = weighted_mean_estimate(
            &rows,
            &y_shifted,
            &Weights::sampling(w_raw).unwrap(),
            MissingPolicy::Raise,
        )
        .unwrap();
        // Point estimate near 1e12 is exact within 1 ULP(1e12) = 2^-13 ≈ 1.22e-4,
        // while O(1) contributions & HC0 SE stay accurate to <= 1e-12.
        assert!(((est_shift.value() - shift) - est_quant.value()).abs() <= 2.0e-4);
        let se_quant = est_quant
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        let se_shift = est_shift
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap()
            .std_error
            .unwrap();
        assert!((se_shift - se_quant).abs() <= 1e-12 * se_quant.max(1.0));
        assert!(se.is_finite() && se > 0.0);
    }
}
