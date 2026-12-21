//! Composable scalar [`Estimate`] carrying private root-aligned signed unit contributions,
//! bounded expression labels, $O(1)$ cloning, accurate first-order quotient/product rules,
//! and object-identity denominator tracking.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{
    dd_add_with_err, l2_norm, neumaier_sum, pow2_exponent, scale_by_pow2_exp, two_prod,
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
                contributions,
                ..
            } => Self::Lazy {
                label: label.clone(),
                selected_count: *selected_count,
                active_clusters: *active_clusters,
                cr0_restriction: Some(merge_cr0_restriction(cr0_restriction.as_ref(), restriction)),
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
    let selected_count = existing.selected_count.min(incoming.selected_count);
    LeafInfo {
        label: existing.label.clone(),
        selected_count,
        centering_residual,
        relative_centering_residual,
        all_zero_contributions: existing.all_zero_contributions && incoming.all_zero_contributions,
        active_clusters,
        cr0_restriction,
    }
}

fn merge_leaves(lhs: &[LeafRecord], rhs: &[LeafRecord]) -> Arc<[LeafRecord]> {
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

fn merge_denominators(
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
        let (contributions, support, active_clusters) = match &rows.order {
            RowOrder::Identity => {
                let vec = match signed {
                    LeafSigned::Owned(v) => v,
                    LeafSigned::Borrowed(s) => s.to_vec(),
                };
                (
                    Arc::new(vec),
                    Support::full(n_root),
                    rows.sample.n_clusters(),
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
                (Arc::new(scattered), support, active_clusters)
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
            })
        } else {
            LeafInfoState::Lazy {
                label: stage_label,
                selected_count: m,
                active_clusters,
                cr0_restriction: None,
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

    fn attach_cr0_restriction(&self, restriction: Cr0Restriction, op: &str) -> SoResult<Self> {
        if self.inner.leaves.len() != 1 || !self.inner.denominators.is_empty() {
            return Err(SoError::InvalidInput(format!(
                "Estimate::{op} applies only to a single leaf estimate"
            )));
        }
        let existing = &self.inner.leaves[0];
        let updated_info = existing.info.with_merged_cr0_restriction(restriction);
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
    /// The restriction is enforced lazily only when CR0 inference or explanation is requested
    /// (returning [`SoError::InsufficientObservations`]); point values and HC0 inference remain
    /// available. Attaching multiple restrictions to the same leaf preserves the stricter
    /// priority lattice: structural cluster-support failure (with smaller `effective_clusters`)
    /// always takes precedence over numerical uncertainty regardless of attachment order.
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
            "with_cr0_restriction",
        )
    }

    /// Return a new leaf [`Estimate`] recording that one-way CR0 leave-one-cluster-out
    /// estimability could not be resolved numerically.
    ///
    /// Enforced lazily only when CR0 inference or explanation is requested (returning
    /// [`SoError::NumericalInstability`]), leaving point estimates and HC0 unaffected and
    /// never fabricating an effective cluster count. Structural cluster-support failures on
    /// the same leaf or any participating leaf always take precedence over numerical
    /// uncertainty regardless of attachment order.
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
            "with_cr0_numerical_uncertainty",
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
