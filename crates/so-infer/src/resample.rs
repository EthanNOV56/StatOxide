//! Shared cross-domain resampling plans ([`ResamplingPlan`]), paired bootstrap
//! estimation algebra ([`BootstrapEstimate`], [`BootstrapJointEstimate`]), shared
//! time-block index generation ([`fill_time_block_indices`]), and exact Efron (1987)
//! BCa interval computation ([`bca_ci_endpoints`]).
//!
//! `so-infer` remains a pure `kernel` crate with zero `rayon` dependency: parallel
//! execution lives in domain producers (`so-stats`, `so-reg`, `so-tsa`), while
//! [`ResamplingPlan`] generates replicate `b`'s draws lazily from counter-keyed
//! [`SoRng::replicate_stream`] in $O(m)$ scratch memory, guaranteeing bit-identical
//! resampled worlds across thread counts and domains.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, validate_positive};
use so_linalg::{Mat, accurate_mean, compensated_dot};
use so_special::{NeumaierSum, norm_cdf, norm_isf, norm_ppf};

use crate::evidence::EvidenceReport;
use crate::sample::Rows;

/// Frozen 64-bit domain separation tags for counter-keyed replicate streams (`"SOPLAN\0\x01"..`).
const TAG_IID: u64 = 0x534F_504C_414E_0001;
const TAG_CLUSTER: u64 = 0x534F_504C_414E_0002;
const TAG_MBB: u64 = 0x534F_504C_414E_0003;
const TAG_CBB: u64 = 0x534F_504C_414E_0004;
const TAG_SB: u64 = 0x534F_504C_414E_0005;
const TAG_PANEL_MBB: u64 = 0x534F_504C_414E_0006;
const TAG_PANEL_CBB: u64 = 0x534F_504C_414E_0007;
const TAG_PANEL_SB: u64 = 0x534F_504C_414E_0008;

/// Time-series block resampling kernel for [`ResamplingScheme::TimeBlock`] and
/// [`ResamplingScheme::PanelTimeBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TimeBlockKind {
    /// Künsch (1989) Moving Block Bootstrap with fixed non-wrapping block length `block_len`.
    MovingBlock {
        /// Contiguous block length $1 \le L \le T$.
        block_len: usize,
    },
    /// Politis & Romano (1992) Circular Block Bootstrap with fixed wrapping block length `block_len`.
    CircularBlock {
        /// Contiguous circular block length $1 \le L \le T$.
        block_len: usize,
    },
    /// Politis & Romano (1994) Stationary Bootstrap with geometric block lengths of mean `avg_block_len`.
    Stationary {
        /// Mean geometric block length $L_{\text{avg}} \ge 1.0$ (restart probability $p = 1 / L_{\text{avg}}$).
        avg_block_len: f64,
    },
}

impl TimeBlockKind {
    /// Return the frozen 64-bit counter-keyed stream domain separation tag for 1D time-block
    /// resampling under this kernel.
    #[inline]
    #[must_use]
    pub const fn domain_tag(self) -> u64 {
        match self {
            Self::MovingBlock { .. } => TAG_MBB,
            Self::CircularBlock { .. } => TAG_CBB,
            Self::Stationary { .. } => TAG_SB,
        }
    }

    #[inline]
    const fn panel_domain_tag(self) -> u64 {
        match self {
            Self::MovingBlock { .. } => TAG_PANEL_MBB,
            Self::CircularBlock { .. } => TAG_PANEL_CBB,
            Self::Stationary { .. } => TAG_PANEL_SB,
        }
    }
}

/// Resampling design governed by a [`ResamplingPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "scheme", content = "config", rename_all = "snake_case")]
pub enum ResamplingScheme {
    /// Independent unit-level resampling with replacement ($m$ draws from `0..m`).
    IidUnits,
    /// One-way cluster resampling with replacement ($G$ cluster draws from `0..G`).
    OneWayCluster,
    /// Contiguous 1D time-series block resampling on a strictly increasing regular [`crate::Sample::with_time_axis`].
    TimeBlock(TimeBlockKind),
    /// Panel / repeated cross-section calendar-block resampling (Gonçalves 2011) over $T \ge 2$
    /// regular distinct calendar periods on [`crate::Sample::with_time_axis`].
    PanelTimeBlock(TimeBlockKind),
}

/// Statistical regularity status of a [`BootstrapEstimate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootstrapStatus {
    /// Non-degenerate finite replicates with valid confidence intervals.
    Ok,
    /// Replicate distribution collapsed to zero spread (`min == max`); CIs withheld (`Ok(None)`).
    Degenerate,
    /// A ratio denominator's replicates straddled zero (`min < 0.0 < max`); by the
    /// Fieller (1954) / Gleser–Hwang (1987) unbounded-confidence theorem, scalar CIs are
    /// withheld (`Ok(None)`).
    UnstableDenominator,
}

/// Confidence interval construction method for [`BootstrapEstimate::ci`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootstrapCiMethod {
    /// Hyndman–Fan Type 7 (`R7`) percentile interval $[Q_{\alpha/2}(\theta^*), Q_{1-\alpha/2}(\theta^*)]$.
    Percentile,
    /// Reverse-pivotal basic interval $[\hat{\theta} + (\hat{\theta} - Q_{1-\alpha/2}), \hat{\theta} + (\hat{\theta} - Q_{\alpha/2})]$.
    Basic,
    /// Unadjusted bootstrap Wald normal interval $\hat{\theta} \pm z_{1-\alpha/2}\,\hat{\sigma}^*$ (Stata convention).
    Normal,
    /// First-order bias-adjusted normal interval $(\hat{\theta} - \widehat{\text{bias}}^*) \pm z_{1-\alpha/2}\,\hat{\sigma}^*$ (R `boot` `norm.ci`).
    NormalBiasCorrected,
    /// Efron (1987) bias-corrected and accelerated (BCa) interval (`IidUnits` and `OneWayCluster` with $G \ge 3$).
    Bca,
}

fn validate_time_block_kind(kind: TimeBlockKind, n: usize) -> SoResult<()> {
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "time-block resampling".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    match kind {
        TimeBlockKind::MovingBlock { block_len } | TimeBlockKind::CircularBlock { block_len } => {
            if block_len == 0 || block_len > n {
                return Err(SoError::InvalidInput(format!(
                    "time-block resampling requires block_len in 1..={n}, got {block_len}"
                )));
            }
        }
        TimeBlockKind::Stationary { avg_block_len } => {
            validate_positive("avg_block_len", avg_block_len)?;
            if avg_block_len < 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "stationary bootstrap requires avg_block_len >= 1.0, got {avg_block_len}"
                )));
            }
        }
    }
    Ok(())
}

fn emit_time_block_indices<F>(
    kind: TimeBlockKind,
    n: usize,
    rng: &mut SoRng,
    mut emit: F,
) -> SoResult<()>
where
    F: FnMut(usize) -> SoResult<()>,
{
    validate_time_block_kind(kind, n)?;
    match kind {
        TimeBlockKind::MovingBlock { block_len } => {
            let n_starts = n - block_len + 1;
            let mut filled = 0usize;
            while filled < n {
                let start = rng.gen_range_usize(n_starts)?;
                let take = block_len.min(n - filled);
                for offset in 0..take {
                    emit(start + offset)?;
                }
                filled += take;
            }
        }
        TimeBlockKind::CircularBlock { block_len } => {
            let mut filled = 0usize;
            while filled < n {
                let start = rng.gen_range_usize(n)?;
                let take = block_len.min(n - filled);
                for offset in 0..take {
                    emit((start + offset) % n)?;
                }
                filled += take;
            }
        }
        TimeBlockKind::Stationary { avg_block_len } => {
            let p_restart = 1.0 / avg_block_len;
            let mut cur = rng.gen_range_usize(n)?;
            emit(cur)?;
            for _ in 1..n {
                if rng.next_f64() < p_restart {
                    cur = rng.gen_range_usize(n)?;
                } else {
                    cur = (cur + 1) % n;
                }
                emit(cur)?;
            }
        }
    }
    Ok(())
}

/// Fill `scratch` with a single deterministic length-`n` index draw under `kind` using `rng`.
///
/// Shared by [`ResamplingPlan::draw_replicate_indices`] and `so-tsa` standalone block
/// bootstrap entry points so moving, circular, and stationary block index kernels live in
/// exactly one place.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `n == 0`, [`SoError::NonFiniteInput`]
/// if `avg_block_len` is non-finite, or [`SoError::InvalidInput`] if `block_len` or
/// `avg_block_len` is out of range.
pub fn fill_time_block_indices(
    kind: TimeBlockKind,
    n: usize,
    rng: &mut SoRng,
    scratch: &mut Vec<usize>,
) -> SoResult<()> {
    validate_time_block_kind(kind, n)?;
    scratch.clear();
    scratch.reserve(n);
    emit_time_block_indices(kind, n, rng, |idx| {
        scratch.push(idx);
        Ok(())
    })
}

/// Lazily draw replicate `replicate_idx`'s length-`n` index sequence under `kind` using the
/// bit-frozen counter-keyed stream `SoRng::replicate_stream(seed, kind.domain_tag(), replicate_idx)`.
///
/// Produces bit-identical draws to 1D [`ResamplingPlan::time_block`] while requiring only $O(n)$
/// caller-owned scratch memory (eliminating $O(B \cdot n)$ materialized index matrices in
/// standalone `so-tsa` bootstraps, `spa_test`, and `model_confidence_set`).
///
/// # Errors
///
/// Propagates parameter validation errors from [`fill_time_block_indices`].
pub fn draw_time_block_replicate_indices(
    kind: TimeBlockKind,
    n: usize,
    seed: u64,
    replicate_idx: usize,
    scratch: &mut Vec<usize>,
) -> SoResult<()> {
    validate_time_block_kind(kind, n)?;
    let mut rng = SoRng::replicate_stream(seed, kind.domain_tag(), replicate_idx as u64);
    fill_time_block_indices(kind, n, &mut rng, scratch)
}

/// Deterministically reduce per-replicate `SoResult<T>` outcomes in replicate-index order,
/// reporting the total failure count and the smallest failing replicate index $b_{\min}$.
///
/// Guarantees identical error messages and variants regardless of Rayon thread count or
/// scheduling order, and never silently drops failed replicates.
///
/// # Errors
///
/// Returns the first failing replicate's wrapped [`SoError`] if any replicate failed.
pub fn collect_bootstrap_outcomes<T>(
    context: &str,
    outcomes: Vec<SoResult<T>>,
) -> SoResult<Vec<T>> {
    let total = outcomes.len();
    let mut values = Vec::with_capacity(total);
    let mut failed_count = 0usize;
    let mut first_failure: Option<(usize, SoError)> = None;

    for (b, item) in outcomes.into_iter().enumerate() {
        match item {
            Ok(v) => {
                if failed_count == 0 {
                    values.push(v);
                }
            }
            Err(err) => {
                failed_count += 1;
                if first_failure.is_none() {
                    first_failure = Some((b, err));
                }
            }
        }
    }

    if let Some((b_min, first_err)) = first_failure {
        let detail = format!(
            "{context}: {failed_count} of {total} bootstrap replicates failed (first at replicate {b_min}: {first_err})"
        );
        let wrapped = match first_err {
            SoError::SingularMatrix(_) => SoError::SingularMatrix(detail),
            SoError::InvalidInput(_) => SoError::InvalidInput(detail),
            SoError::UnsupportedOperation(_) => SoError::UnsupportedOperation(detail),
            SoError::InsufficientObservations {
                required, actual, ..
            } => SoError::InsufficientObservations {
                context: detail,
                required,
                actual,
            },
            _ => SoError::NumericalInstability(detail),
        };
        return Err(wrapped);
    }

    Ok(values)
}

#[inline]
fn validate_confidence_level(confidence_level: f64) -> SoResult<()> {
    if !confidence_level.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "confidence_level".to_owned(),
            index: 0,
        });
    }
    if confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "confidence_level must lie in (0, 1), got {confidence_level}"
        )));
    }
    Ok(())
}

/// Hyndman–Fan Type 7 (`R7`, matching NumPy/SciPy `method="linear"`) quantile on a
/// non-empty slice sorted ascending via `f64::total_cmp`.
#[inline]
pub(crate) fn quantile_r7_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    let p_clamped = p.clamp(0.0, 1.0);
    let h = p_clamped * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    if lo == hi {
        return sorted[lo];
    }
    let frac = h - (lo as f64);
    let diff = sorted[hi] - sorted[lo];
    if diff.is_finite() {
        sorted[lo] + frac * diff
    } else {
        (1.0 - frac) * sorted[lo] + frac * sorted[hi]
    }
}

/// Compute Efron (1987) BCa confidence interval endpoints from full-sample `estimate`,
/// `replicates`, ascending `sorted_replicates`, and delete-1 `jackknife_loo` values.
///
/// Uses tie-unbiased mid-rank bias correction
/// $p_0 = (\#\{\theta^* < \hat{\theta}\} + \frac{1}{2}\#\{\theta^* = \hat{\theta}\}) / B$,
/// scale-normalized leave-one-out acceleration via direct division `(loo_mean - v) / max_abs`
/// (overflow- and subnormal-safe across the entire binary64 exponent range), and explicit
/// guards against infinite $z_0$ ($p_0 \in \{0, 1\}$), zero jackknife influence variance,
/// and crossed monotone-transformation poles $1 - \hat{a}(z_0 + z_\alpha) \le 0$.
///
/// Shared by [`BootstrapEstimate::ci`] and `so-stats::bootstrap_ci`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] on invalid arguments,
/// [`SoError::DimensionMismatch`] if `sorted_replicates.len() != replicates.len()`,
/// [`SoError::InsufficientObservations`] if `replicates.len() < 10` or `jackknife_loo.len() < 2`,
/// or [`SoError::NumericalInstability`] on outside-hull $p_0$, zero jackknife influence
/// variance, or a crossed BCa transformation pole.
pub fn bca_ci_endpoints(
    estimate: f64,
    replicates: &[f64],
    sorted_replicates: &[f64],
    jackknife_loo: &[f64],
    confidence_level: f64,
) -> SoResult<(f64, f64)> {
    validate_confidence_level(confidence_level)?;
    if !estimate.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "estimate".to_owned(),
            index: 0,
        });
    }
    if replicates.len() < 10 {
        return Err(SoError::InsufficientObservations {
            context: "bca_ci_endpoints replicates".to_owned(),
            required: 10,
            actual: replicates.len(),
        });
    }
    if sorted_replicates.len() != replicates.len() {
        return Err(SoError::DimensionMismatch {
            context: "bca_ci_endpoints sorted_replicates".to_owned(),
            expected: replicates.len(),
            actual: sorted_replicates.len(),
        });
    }
    if jackknife_loo.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "bca_ci_endpoints jackknife_loo".to_owned(),
            required: 2,
            actual: jackknife_loo.len(),
        });
    }

    let mut below = 0usize;
    let mut equal = 0usize;
    for &v in replicates {
        if v < estimate {
            below += 1;
        } else if v == estimate {
            equal += 1;
        }
    }
    let p0 = ((below as f64) + 0.5 * (equal as f64)) / (replicates.len() as f64);
    if !p0.is_finite() || p0 <= 0.0 || p0 >= 1.0 {
        return Err(SoError::NumericalInstability(
            "BCa bias-correction z0 is infinite because point estimate lies outside bootstrap replicate support"
                .to_owned(),
        ));
    }
    let z0 = norm_ppf(p0);
    if !z0.is_finite() {
        return Err(SoError::NumericalInstability(
            "BCa bias-correction z0 is non-finite".to_owned(),
        ));
    }

    let loo_mean = accurate_mean(jackknife_loo)?;
    let mut max_abs = 0.0_f64;
    for &v in jackknife_loo {
        let d = (loo_mean - v).abs();
        if !d.is_finite() {
            return Err(SoError::NumericalInstability(
                "BCa jackknife influence difference is non-finite".to_owned(),
            ));
        }
        if d > max_abs {
            max_abs = d;
        }
    }
    if max_abs <= 0.0 {
        return Err(SoError::NumericalInstability(
            "BCa jackknife influence variance is zero".to_owned(),
        ));
    }

    let mut sum2 = NeumaierSum::new();
    let mut sum3 = NeumaierSum::new();
    for &v in jackknife_loo {
        // Direct division avoids `1.0 / max_abs` overflow to +Inf on subnormal LOO scales.
        let u = (loo_mean - v) / max_abs;
        let u2 = u * u;
        sum2.add(u2);
        sum3.add(u2 * u);
    }
    let s2 = sum2.sum();
    if !s2.is_finite() || s2 <= 0.0 {
        return Err(SoError::NumericalInstability(
            "BCa jackknife influence variance is zero".to_owned(),
        ));
    }
    let acc = sum3.sum() / (6.0 * s2 * s2.sqrt());
    if !acc.is_finite() {
        return Err(SoError::NumericalInstability(
            "BCa jackknife acceleration is non-finite".to_owned(),
        ));
    }

    let half_alpha = 0.5 * (1.0 - confidence_level);
    let z_hi = norm_isf(half_alpha);
    let z_lo = -z_hi;
    let num_lo = z0 + z_lo;
    let num_hi = z0 + z_hi;
    let den_lo = 1.0 - acc * num_lo;
    let den_hi = 1.0 - acc * num_hi;
    if !den_lo.is_finite() || !den_hi.is_finite() || den_lo <= 0.0 || den_hi <= 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "BCa transformation pole crossed: 1 - a*(z0 + z_alpha) <= 0 (den_lo={den_lo:.4e}, den_hi={den_hi:.4e})"
        )));
    }

    let p_lo = norm_cdf(z0 + num_lo / den_lo).clamp(0.0, 1.0);
    let p_hi = norm_cdf(z0 + num_hi / den_hi).clamp(0.0, 1.0);
    Ok((
        quantile_r7_sorted(sorted_replicates, p_lo),
        quantile_r7_sorted(sorted_replicates, p_hi),
    ))
}

struct ResamplingPlanInner {
    rows: Rows,
    scheme: ResamplingScheme,
    n_replicates: usize,
    seed: u64,
    /// Compressed CSR group membership reused exclusively by `OneWayCluster` (first-seen
    /// cluster order) and `PanelTimeBlock` (chronological calendar-period order).
    /// Group `g` owns `group_members[group_offsets[g]..group_offsets[g + 1]]`.
    group_offsets: Box<[usize]>,
    group_members: Box<[usize]>,
}

/// Shared resampling plan governing nominal paired identity and $O(m)$ lazy replicate replay.
///
/// Cloning a [`ResamplingPlan`] is $O(1)$ and preserves its nominal identity
/// ([`ResamplingPlan::is_same_plan`]). Constructing a second plan independently—even with
/// identical `(rows, scheme, n_replicates, seed)`—creates a distinct nominal plan that
/// cannot be paired with estimates from the first plan.
#[derive(Clone)]
pub struct ResamplingPlan {
    inner: Arc<ResamplingPlanInner>,
}

/// Semantic alias for paired time-series and panel calendar-block [`ResamplingPlan`] handles.
///
/// Sharing the exact nominal [`ResamplingPlan`] type allows `so-tsa`, `so-stats`, and `so-reg`
/// estimates to compose directly via [`BootstrapEstimate`] arithmetic without parallel plan types.
pub type BlockBootstrapPlan = ResamplingPlan;

impl fmt::Debug for ResamplingPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResamplingPlan")
            .field("n_units", &self.n_units())
            .field("scheme", &self.inner.scheme)
            .field("n_replicates", &self.inner.n_replicates)
            .field("seed", &self.inner.seed)
            .field("n_clusters", &self.n_clusters())
            .field("n_time_periods", &self.n_time_periods())
            .finish()
    }
}

impl ResamplingPlan {
    /// Construct a validated [`ResamplingPlan`] over frame selection `rows`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `n_replicates < 10`, cluster labels are absent
    /// for `OneWayCluster`, `TimeAxis` is missing/scrambled/gapped for `TimeBlock`, or block
    /// parameters are invalid; returns [`SoError::InsufficientObservations`] if `rows.len() < 2`
    /// or `OneWayCluster` has fewer than 2 active clusters.
    pub fn new(
        rows: &Rows,
        scheme: ResamplingScheme,
        n_replicates: usize,
        seed: u64,
    ) -> SoResult<Self> {
        if n_replicates < 10 {
            return Err(SoError::InvalidInput(format!(
                "ResamplingPlan requires n_replicates >= 10, got {n_replicates}"
            )));
        }
        let m = rows.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "ResamplingPlan".to_owned(),
                required: 2,
                actual: m,
            });
        }

        let (group_offsets, group_members) = match scheme {
            ResamplingScheme::IidUnits => (Vec::new(), Vec::new()),
            ResamplingScheme::OneWayCluster => {
                let Some(codes_iter) = rows.cluster_codes() else {
                    return Err(SoError::InvalidInput(
                        "OneWayCluster resampling plan requires a Sample with cluster labels"
                            .to_owned(),
                    ));
                };
                let mut root_to_local_cluster: HashMap<usize, usize> = HashMap::new();
                let mut buckets: Vec<Vec<usize>> = Vec::new();
                for (local_row, root_code) in codes_iter.enumerate() {
                    let c_idx = *root_to_local_cluster.entry(root_code).or_insert_with(|| {
                        let idx = buckets.len();
                        buckets.push(Vec::new());
                        idx
                    });
                    buckets[c_idx].push(local_row);
                }
                let n_clusters = buckets.len();
                if n_clusters < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "ResamplingPlan::one_way_cluster active clusters".to_owned(),
                        required: 2,
                        actual: n_clusters,
                    });
                }
                let mut offsets = Vec::with_capacity(n_clusters + 1);
                let mut members = Vec::with_capacity(m);
                offsets.push(0);
                for bucket in buckets {
                    members.extend(bucket);
                    offsets.push(members.len());
                }
                (offsets, members)
            }
            ResamplingScheme::TimeBlock(kind) => {
                let _ = rows.validate_regular_time_axis()?;
                validate_time_block_kind(kind, m)?;
                (Vec::new(), Vec::new())
            }
            ResamplingScheme::PanelTimeBlock(kind) => {
                let (offsets, members, n_periods) = rows.group_regular_time_periods()?;
                validate_time_block_kind(kind, n_periods)?;
                (offsets, members)
            }
        };

        Ok(Self {
            inner: Arc::new(ResamplingPlanInner {
                rows: rows.clone(),
                scheme,
                n_replicates,
                seed,
                group_offsets: group_offsets.into_boxed_slice(),
                group_members: group_members.into_boxed_slice(),
            }),
        })
    }

    /// Construct an IID unit-level resampling plan (`m >= 2`, `n_replicates >= 10`).
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`ResamplingPlan::new`].
    pub fn iid(rows: &Rows, n_replicates: usize, seed: u64) -> SoResult<Self> {
        Self::new(rows, ResamplingScheme::IidUnits, n_replicates, seed)
    }

    /// Construct a one-way cluster resampling plan over `rows` ($G \ge 2$ active clusters).
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`ResamplingPlan::new`].
    pub fn one_way_cluster(rows: &Rows, n_replicates: usize, seed: u64) -> SoResult<Self> {
        Self::new(rows, ResamplingScheme::OneWayCluster, n_replicates, seed)
    }

    /// Construct a 1D time-block resampling plan over `rows` carrying a validated regular `TimeAxis`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`ResamplingPlan::new`].
    pub fn time_block(
        rows: &Rows,
        kind: TimeBlockKind,
        n_replicates: usize,
        seed: u64,
    ) -> SoResult<Self> {
        Self::new(rows, ResamplingScheme::TimeBlock(kind), n_replicates, seed)
    }

    /// Construct a 1D Moving Block Bootstrap plan (`1 <= block_len <= T`).
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`ResamplingPlan::new`].
    pub fn moving_block(
        rows: &Rows,
        block_len: usize,
        n_replicates: usize,
        seed: u64,
    ) -> SoResult<Self> {
        Self::time_block(
            rows,
            TimeBlockKind::MovingBlock { block_len },
            n_replicates,
            seed,
        )
    }

    /// Construct a 1D Circular Block Bootstrap plan (`1 <= block_len <= T`).
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`ResamplingPlan::new`].
    pub fn circular_block(
        rows: &Rows,
        block_len: usize,
        n_replicates: usize,
        seed: u64,
    ) -> SoResult<Self> {
        Self::time_block(
            rows,
            TimeBlockKind::CircularBlock { block_len },
            n_replicates,
            seed,
        )
    }

    /// Construct a 1D Politis–Romano Stationary Bootstrap plan (`avg_block_len >= 1.0`).
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`ResamplingPlan::new`].
    pub fn stationary_block(
        rows: &Rows,
        avg_block_len: f64,
        n_replicates: usize,
        seed: u64,
    ) -> SoResult<Self> {
        Self::time_block(
            rows,
            TimeBlockKind::Stationary { avg_block_len },
            n_replicates,
            seed,
        )
    }

    /// Construct a panel / repeated cross-section calendar-block resampling plan (Gonçalves 2011)
    /// over `rows` carrying an attached `TimeAxis` with $T \ge 2$ regular distinct periods.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`ResamplingPlan::new`].
    pub fn panel_time_block(
        rows: &Rows,
        kind: TimeBlockKind,
        n_replicates: usize,
        seed: u64,
    ) -> SoResult<Self> {
        Self::new(
            rows,
            ResamplingScheme::PanelTimeBlock(kind),
            n_replicates,
            seed,
        )
    }

    /// Return `true` iff `self` and `other` share the exact same nominal plan instance
    /// (`Arc::ptr_eq`).
    #[inline]
    #[must_use]
    pub fn is_same_plan(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Frame row selection governed by this plan.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> &Rows {
        &self.inner.rows
    }

    /// Resampling scheme configured on this plan.
    #[inline]
    #[must_use]
    pub fn scheme(&self) -> ResamplingScheme {
        self.inner.scheme
    }

    /// Number of frame observations $m = \text{rows.len()}$.
    #[inline]
    #[must_use]
    pub fn n_units(&self) -> usize {
        self.inner.rows.len()
    }

    /// Number of bootstrap replicates $B$.
    #[inline]
    #[must_use]
    pub fn n_replicates(&self) -> usize {
        self.inner.n_replicates
    }

    /// Base 64-bit deterministic seed configured on this plan.
    #[inline]
    #[must_use]
    pub fn seed(&self) -> u64 {
        self.inner.seed
    }

    /// Number of active clusters $G$ on `rows` for `OneWayCluster`, or `None` otherwise.
    #[inline]
    #[must_use]
    pub fn n_clusters(&self) -> Option<usize> {
        if self.inner.scheme == ResamplingScheme::OneWayCluster {
            Some(self.inner.group_offsets.len().saturating_sub(1))
        } else {
            None
        }
    }

    /// Number of distinct regular calendar periods $T$ governed by this plan (`Some(m)` for
    /// `TimeBlock`, `Some(T)` for `PanelTimeBlock`, or `None` for `IidUnits` / `OneWayCluster`).
    #[inline]
    #[must_use]
    pub fn n_time_periods(&self) -> Option<usize> {
        match self.inner.scheme {
            ResamplingScheme::TimeBlock(_) => Some(self.n_units()),
            ResamplingScheme::PanelTimeBlock(_) => {
                Some(self.inner.group_offsets.len().saturating_sub(1))
            }
            ResamplingScheme::IidUnits | ResamplingScheme::OneWayCluster => None,
        }
    }

    /// Local row indices (`0..n_units()`) belonging to cluster `cluster_idx` (`0..G`) for
    /// `OneWayCluster`, or `None` if out of bounds or not a cluster plan.
    #[inline]
    #[must_use]
    pub fn cluster_members(&self, cluster_idx: usize) -> Option<&[usize]> {
        if self.inner.scheme != ResamplingScheme::OneWayCluster {
            return None;
        }
        let start = *self.inner.group_offsets.get(cluster_idx)?;
        let end = *self.inner.group_offsets.get(cluster_idx + 1)?;
        self.inner.group_members.get(start..end)
    }

    /// Number of delete-1 jackknife units $U$ supported by this scheme for BCa acceleration:
    /// `Some(m)` for `IidUnits`, `Some(G)` for `OneWayCluster` when $G \ge 3$, and `None`
    /// for `OneWayCluster` ($G = 2$), `TimeBlock`, or `PanelTimeBlock`.
    #[inline]
    #[must_use]
    pub fn jackknife_units(&self) -> Option<usize> {
        match self.inner.scheme {
            ResamplingScheme::IidUnits => Some(self.n_units()),
            ResamplingScheme::OneWayCluster => {
                let g = self.n_clusters().unwrap_or(0);
                if g >= 3 { Some(g) } else { None }
            }
            ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
        }
    }

    #[inline]
    fn domain_tag(&self) -> u64 {
        match self.inner.scheme {
            ResamplingScheme::IidUnits => TAG_IID,
            ResamplingScheme::OneWayCluster => TAG_CLUSTER,
            ResamplingScheme::TimeBlock(kind) => kind.domain_tag(),
            ResamplingScheme::PanelTimeBlock(kind) => kind.panel_domain_tag(),
        }
    }

    /// Validate that `subgroup_rows` belongs to the same root sample and is a non-empty
    /// subset of `self.rows()`, returning the frame-local index (`0..self.n_units()`) for
    /// each row in `subgroup_rows` in `subgroup_rows`'s exact local order.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `subgroup_rows` is empty, or
    /// [`SoError::InvalidInput`] if `subgroup_rows` comes from a different root sample or
    /// contains any unit absent from `self.rows()`.
    pub fn map_subgroup_rows(&self, subgroup_rows: &Rows) -> SoResult<Vec<usize>> {
        self.inner.rows.map_subgroup_to_local(subgroup_rows)
    }

    /// Lazily replay replicate `replicate_idx`'s ordered local row indices into `scratch`.
    ///
    /// Output length equals $m$ for `IidUnits` and `TimeBlock`, and equals the random
    /// variable $M^{*(b)} = \sum_{g=0}^{G-1} k_g^{(b)} n_g$ for `OneWayCluster` (preserving
    /// exact location-shift equivariance under unbalanced cluster sizes).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `replicate_idx >= self.n_replicates()`.
    pub fn draw_replicate_indices(
        &self,
        replicate_idx: usize,
        scratch: &mut Vec<usize>,
    ) -> SoResult<()> {
        if replicate_idx >= self.inner.n_replicates {
            return Err(SoError::InvalidInput(format!(
                "replicate_idx {replicate_idx} out of bounds for n_replicates {}",
                self.inner.n_replicates
            )));
        }
        let m = self.n_units();
        let mut rng =
            SoRng::replicate_stream(self.inner.seed, self.domain_tag(), replicate_idx as u64);
        match self.inner.scheme {
            ResamplingScheme::IidUnits => {
                scratch.clear();
                scratch.reserve(m);
                for _ in 0..m {
                    scratch.push(rng.gen_range_usize(m)?);
                }
                Ok(())
            }
            ResamplingScheme::OneWayCluster => {
                scratch.clear();
                let g = self.inner.group_offsets.len().saturating_sub(1);
                for _ in 0..g {
                    let c = rng.gen_range_usize(g)?;
                    let start = self.inner.group_offsets[c];
                    let end = self.inner.group_offsets[c + 1];
                    scratch.extend_from_slice(&self.inner.group_members[start..end]);
                }
                Ok(())
            }
            ResamplingScheme::TimeBlock(kind) => {
                fill_time_block_indices(kind, m, &mut rng, scratch)
            }
            ResamplingScheme::PanelTimeBlock(kind) => {
                scratch.clear();
                let t_periods = self.inner.group_offsets.len().saturating_sub(1);
                emit_time_block_indices(kind, t_periods, &mut rng, |period_idx| {
                    let start = self.inner.group_offsets[period_idx];
                    let end = self.inner.group_offsets[period_idx + 1];
                    scratch.extend_from_slice(&self.inner.group_members[start..end]);
                    Ok(())
                })
            }
        }
    }

    /// Lazily replay replicate `replicate_idx`'s per-cluster frequency multiplicities into
    /// `cluster_counts_out` (length $G$) for [`ResamplingScheme::OneWayCluster`] in $O(G)$
    /// time and $O(G)$ scratch memory, returning `(total_obs, n_active_rows, n_active_clusters)`.
    ///
    /// Consumes the exact same counter-keyed RNG draw sequence as
    /// [`ResamplingPlan::draw_replicate_indices`] and
    /// [`ResamplingPlan::draw_replicate_multiplicities`], preserving 0-ULP paired world
    /// identity while enabling $O(G p^2)$ sufficient-statistic cluster resampling.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `self.scheme()` is not
    /// [`ResamplingScheme::OneWayCluster`] or `replicate_idx >= self.n_replicates()`,
    /// [`SoError::DimensionMismatch`] if `cluster_counts_out.len() != G`, or
    /// [`SoError::NumericalInstability`] on counter overflow.
    pub fn draw_replicate_cluster_multiplicities(
        &self,
        replicate_idx: usize,
        cluster_counts_out: &mut [u32],
    ) -> SoResult<(usize, usize, usize)> {
        if self.inner.scheme != ResamplingScheme::OneWayCluster {
            return Err(SoError::InvalidInput(
                "ResamplingPlan::draw_replicate_cluster_multiplicities requires OneWayCluster scheme"
                    .to_owned(),
            ));
        }
        if replicate_idx >= self.inner.n_replicates {
            return Err(SoError::InvalidInput(format!(
                "replicate_idx {replicate_idx} out of bounds for n_replicates {}",
                self.inner.n_replicates
            )));
        }
        let g = self.inner.group_offsets.len().saturating_sub(1);
        if cluster_counts_out.len() != g {
            return Err(SoError::DimensionMismatch {
                context: "ResamplingPlan::draw_replicate_cluster_multiplicities cluster_counts_out"
                    .to_owned(),
                expected: g,
                actual: cluster_counts_out.len(),
            });
        }
        cluster_counts_out.fill(0);
        let mut rng = SoRng::replicate_stream(self.inner.seed, TAG_CLUSTER, replicate_idx as u64);
        for _ in 0..g {
            let c = rng.gen_range_usize(g)?;
            cluster_counts_out[c] = cluster_counts_out[c].checked_add(1).ok_or_else(|| {
                SoError::NumericalInstability(
                    "cluster replicate multiplicity counter overflowed u32".to_owned(),
                )
            })?;
        }
        let mut total_obs = 0usize;
        let mut n_active_rows = 0usize;
        let mut n_active_clusters = 0usize;
        for (c, &kc) in cluster_counts_out.iter().enumerate() {
            if kc == 0 {
                continue;
            }
            n_active_clusters += 1;
            let n_c = self.inner.group_offsets[c + 1] - self.inner.group_offsets[c];
            n_active_rows = n_active_rows.checked_add(n_c).ok_or_else(|| {
                SoError::NumericalInstability(
                    "resampled cluster active row count overflowed usize".to_owned(),
                )
            })?;
            let contrib = (kc as usize).checked_mul(n_c).ok_or_else(|| {
                SoError::NumericalInstability(
                    "resampled cluster total observation count overflowed usize".to_owned(),
                )
            })?;
            total_obs = total_obs.checked_add(contrib).ok_or_else(|| {
                SoError::NumericalInstability(
                    "resampled cluster total observation count overflowed usize".to_owned(),
                )
            })?;
        }
        Ok((total_obs, n_active_rows, n_active_clusters))
    }

    /// Lazily replay replicate `replicate_idx`'s per-unit frequency multiplicities into
    /// `counts_out` (length $m$), returning the total resampled observation count
    /// $M^{*(b)} = \sum_{i=0}^{m-1} m_i^{*(b)}$.
    ///
    /// Consumes the exact same RNG draw sequence as [`ResamplingPlan::draw_replicate_indices`]
    /// so frequency-weighted WLS / moment estimators live in the exact same resampled world
    /// as index-gathered estimators sharing this plan.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `replicate_idx >= self.n_replicates()`,
    /// [`SoError::DimensionMismatch`] if `counts_out.len() != self.n_units()`, or
    /// [`SoError::NumericalInstability`] on `u32` counter overflow.
    pub fn draw_replicate_multiplicities(
        &self,
        replicate_idx: usize,
        counts_out: &mut [u32],
    ) -> SoResult<usize> {
        if replicate_idx >= self.inner.n_replicates {
            return Err(SoError::InvalidInput(format!(
                "replicate_idx {replicate_idx} out of bounds for n_replicates {}",
                self.inner.n_replicates
            )));
        }
        let m = self.n_units();
        if counts_out.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "ResamplingPlan::draw_replicate_multiplicities counts_out".to_owned(),
                expected: m,
                actual: counts_out.len(),
            });
        }
        counts_out.fill(0);
        let mut rng =
            SoRng::replicate_stream(self.inner.seed, self.domain_tag(), replicate_idx as u64);
        match self.inner.scheme {
            ResamplingScheme::IidUnits => {
                for _ in 0..m {
                    let idx = rng.gen_range_usize(m)?;
                    counts_out[idx] = counts_out[idx].checked_add(1).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "replicate multiplicity counter overflowed u32".to_owned(),
                        )
                    })?;
                }
                Ok(m)
            }
            ResamplingScheme::OneWayCluster => {
                let g = self.inner.group_offsets.len().saturating_sub(1);
                let mut stack_counts = [0_u32; 256];
                let mut heap_counts = if g > 256 { vec![0_u32; g] } else { Vec::new() };
                let cluster_counts: &mut [u32] = if g <= 256 {
                    &mut stack_counts[..g]
                } else {
                    &mut heap_counts
                };
                for _ in 0..g {
                    let c = rng.gen_range_usize(g)?;
                    cluster_counts[c] = cluster_counts[c].checked_add(1).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "replicate multiplicity counter overflowed u32".to_owned(),
                        )
                    })?;
                }
                let mut total = 0usize;
                for (c, &kc) in cluster_counts.iter().enumerate() {
                    if kc == 0 {
                        continue;
                    }
                    let start = self.inner.group_offsets[c];
                    let end = self.inner.group_offsets[c + 1];
                    let members = &self.inner.group_members[start..end];
                    for &row in members {
                        counts_out[row] = kc;
                    }
                    let contrib = (kc as usize).checked_mul(members.len()).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "resampled cluster total observation count overflowed usize".to_owned(),
                        )
                    })?;
                    total = total.checked_add(contrib).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "resampled cluster total observation count overflowed usize".to_owned(),
                        )
                    })?;
                }
                Ok(total)
            }
            ResamplingScheme::TimeBlock(kind) => {
                emit_time_block_indices(kind, m, &mut rng, |idx| {
                    counts_out[idx] = counts_out[idx].checked_add(1).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "replicate multiplicity counter overflowed u32".to_owned(),
                        )
                    })?;
                    Ok(())
                })?;
                Ok(m)
            }
            ResamplingScheme::PanelTimeBlock(kind) => {
                let t_periods = self.inner.group_offsets.len().saturating_sub(1);
                let mut total = 0usize;
                emit_time_block_indices(kind, t_periods, &mut rng, |period_idx| {
                    let start = self.inner.group_offsets[period_idx];
                    let end = self.inner.group_offsets[period_idx + 1];
                    let members = &self.inner.group_members[start..end];
                    for &row in members {
                        counts_out[row] = counts_out[row].checked_add(1).ok_or_else(|| {
                            SoError::NumericalInstability(
                                "replicate multiplicity counter overflowed u32".to_owned(),
                            )
                        })?;
                    }
                    total = total.checked_add(members.len()).ok_or_else(|| {
                        SoError::NumericalInstability(
                            "resampled panel total observation count overflowed usize".to_owned(),
                        )
                    })?;
                    Ok(())
                })?;
                Ok(total)
            }
        }
    }
}

/// Scalar bootstrap estimate bound to a nominal [`ResamplingPlan`] instance.
///
/// Retains the full-sample point estimate, all $B$ finite bootstrap replicates in replicate
/// order, and optional delete-1 unit/cluster jackknife values so paired combinations
/// (`try_add`, `try_sub`, `try_mul`, `try_div`, `try_lincomb`, `try_zip_with`) across
/// distinct crates propagate both cross-estimator correlation and exact second-order BCa
/// acceleration.
#[derive(Clone)]
pub struct BootstrapEstimate {
    plan: ResamplingPlan,
    estimate: f64,
    replicates: Arc<[f64]>,
    jackknife_loo: Option<Arc<[f64]>>,
    jackknife_deltas: Option<Arc<[f64]>>,
    status: BootstrapStatus,
    had_ratio: bool,
}

impl fmt::Debug for BootstrapEstimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BootstrapEstimate")
            .field("estimate", &self.estimate)
            .field("n_replicates", &self.replicates.len())
            .field(
                "has_jackknife",
                &(self.jackknife_loo.is_some() || self.jackknife_deltas.is_some()),
            )
            .field("status", &self.status)
            .finish()
    }
}

/// Compute `(max_abs, pre_scale)` for centered deviations `pre_scale * v - pre_scale * mu`,
/// falling back to `pre_scale = 0.5` only if any `v - mu` overflows `f64::MAX`.
#[inline]
pub(crate) fn centered_unit_scale(values: &[f64], mu: f64) -> (f64, f64) {
    let mut max_abs = 0.0_f64;
    for &v in values {
        let d = (v - mu).abs();
        if d > max_abs {
            max_abs = d;
        }
    }
    if max_abs.is_finite() {
        return (max_abs, 1.0);
    }
    let half_mu = 0.5 * mu;
    let mut half_max = 0.0_f64;
    for &v in values {
        let d = (0.5 * v - half_mu).abs();
        if d > half_max {
            half_max = d;
        }
    }
    (half_max, 0.5)
}

#[derive(Clone, Copy)]
enum BinaryDeltaOp {
    Add,
    Sub,
    Mul,
    Div,
    Arbitrary,
}

fn derive_loo_from_deltas(estimate: f64, deltas: &[f64]) -> Option<Arc<[f64]>> {
    let mut loo = Vec::with_capacity(deltas.len());
    for &d in deltas {
        let v = estimate + d;
        if !v.is_finite() {
            return None;
        }
        loo.push(v);
    }
    Some(Arc::from(loo))
}

fn validate_scalar_jackknife(
    plan: &ResamplingPlan,
    values: Vec<f64>,
    field_name: &str,
) -> SoResult<Arc<[f64]>> {
    let Some(expected_u) = plan.jackknife_units() else {
        return Err(SoError::InvalidInput(format!(
            "BootstrapEstimate {field_name} is not valid for this ResamplingScheme"
        )));
    };
    if values.len() != expected_u {
        return Err(SoError::DimensionMismatch {
            context: format!("BootstrapEstimate {field_name}"),
            expected: expected_u,
            actual: values.len(),
        });
    }
    for (u, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "BootstrapEstimate {field_name} at index {u} is non-finite"
            )));
        }
    }
    Ok(Arc::from(values))
}

fn classify_replicates_status(replicates: &[f64], force_unstable: bool) -> BootstrapStatus {
    if force_unstable {
        return BootstrapStatus::UnstableDenominator;
    }
    let first = replicates[0];
    if replicates.iter().all(|&v| v == first) {
        BootstrapStatus::Degenerate
    } else {
        BootstrapStatus::Ok
    }
}

impl BootstrapEstimate {
    /// Construct a validated [`BootstrapEstimate`] from pre-evaluated finite replicates
    /// and optional delete-1 jackknife vector.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `replicates.len() != plan.n_replicates()`
    /// or `jackknife_loo` length mismatches `plan.jackknife_units()`, [`SoError::InvalidInput`]
    /// if `jackknife_loo` is supplied for a scheme without jackknife support, or
    /// [`SoError::NumericalInstability`] if any value is non-finite.
    pub fn from_replicates(
        plan: ResamplingPlan,
        estimate: f64,
        replicates: Vec<f64>,
        jackknife_loo: Option<Vec<f64>>,
    ) -> SoResult<Self> {
        Self::validate_estimate_and_reps(&plan, estimate, &replicates)?;
        let jackknife_arc = match jackknife_loo {
            Some(loo) => Some(validate_scalar_jackknife(&plan, loo, "jackknife_loo")?),
            None => None,
        };
        Ok(Self::from_validated_parts(
            plan,
            estimate,
            replicates,
            jackknife_arc,
            None,
            false,
            false,
        ))
    }

    /// Construct a validated [`BootstrapEstimate`] from pre-evaluated finite replicates
    /// and optional centered delete-1 jackknife deltas $\delta_u = \hat{\theta}_{(-u)} - \hat{\theta}$.
    ///
    /// Retaining centered deltas prevents floating-point absorption (`estimate + delta == estimate`)
    /// from collapsing BCa acceleration when $|\hat{\theta}| \gg |\delta_u|$ (e.g. large-offset
    /// location statistics at $m \ge 10^4$), while also deriving `jackknife_loo` (`estimate + delta`)
    /// whenever all shifted values remain finite.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `replicates.len() != plan.n_replicates()`
    /// or `jackknife_deltas` length mismatches `plan.jackknife_units()`, [`SoError::InvalidInput`]
    /// if `jackknife_deltas` is supplied for a scheme without jackknife support, or
    /// [`SoError::NumericalInstability`] if any value is non-finite.
    pub fn from_replicates_with_deltas(
        plan: ResamplingPlan,
        estimate: f64,
        replicates: Vec<f64>,
        jackknife_deltas: Option<Vec<f64>>,
    ) -> SoResult<Self> {
        Self::validate_estimate_and_reps(&plan, estimate, &replicates)?;
        let deltas_arc = match jackknife_deltas {
            Some(ds) => Some(validate_scalar_jackknife(&plan, ds, "jackknife_deltas")?),
            None => None,
        };
        let loo_arc = deltas_arc
            .as_deref()
            .and_then(|ds| derive_loo_from_deltas(estimate, ds));
        Ok(Self::from_validated_parts(
            plan, estimate, replicates, loo_arc, deltas_arc, false, false,
        ))
    }

    fn validate_estimate_and_reps(
        plan: &ResamplingPlan,
        estimate: f64,
        replicates: &[f64],
    ) -> SoResult<()> {
        if !estimate.is_finite() {
            return Err(SoError::NumericalInstability(
                "BootstrapEstimate point estimate is non-finite".to_owned(),
            ));
        }
        let expected_b = plan.n_replicates();
        if replicates.len() != expected_b {
            return Err(SoError::DimensionMismatch {
                context: "BootstrapEstimate replicates".to_owned(),
                expected: expected_b,
                actual: replicates.len(),
            });
        }
        for (b, &v) in replicates.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapEstimate replicate at index {b} is non-finite"
                )));
            }
        }
        Ok(())
    }

    fn from_validated_parts(
        plan: ResamplingPlan,
        estimate: f64,
        replicates: Vec<f64>,
        jackknife_loo: Option<Arc<[f64]>>,
        jackknife_deltas: Option<Arc<[f64]>>,
        force_unstable: bool,
        had_ratio: bool,
    ) -> Self {
        let status = classify_replicates_status(&replicates, force_unstable);
        Self {
            plan,
            estimate,
            replicates: Arc::from(replicates),
            jackknife_loo,
            jackknife_deltas,
            status,
            had_ratio,
        }
    }

    #[inline]
    fn jackknife_len(&self) -> Option<usize> {
        self.jackknife_deltas
            .as_deref()
            .map(<[f64]>::len)
            .or_else(|| self.jackknife_loo.as_deref().map(<[f64]>::len))
    }

    #[inline]
    fn jackknife_delta_at(&self, u: usize) -> Option<f64> {
        if let Some(ds) = self.jackknife_deltas.as_deref() {
            Some(ds[u])
        } else if let Some(loo) = self.jackknife_loo.as_deref() {
            let d = loo[u] - self.estimate;
            d.is_finite().then_some(d)
        } else {
            None
        }
    }

    /// Shared [`ResamplingPlan`] governing this estimate.
    #[inline]
    #[must_use]
    pub fn plan(&self) -> &ResamplingPlan {
        &self.plan
    }

    /// Full-sample point estimate $\hat{\theta}$.
    #[inline]
    #[must_use]
    pub fn estimate(&self) -> f64 {
        self.estimate
    }

    /// All $B$ finite bootstrap replicate values in replicate index order.
    #[inline]
    #[must_use]
    pub fn replicates(&self) -> &[f64] {
        &self.replicates
    }

    /// Stored delete-1 unit/cluster jackknife vector when available.
    #[inline]
    #[must_use]
    pub fn jackknife_loo(&self) -> Option<&[f64]> {
        self.jackknife_loo.as_deref()
    }

    /// Regularity / denominator stability status.
    #[inline]
    #[must_use]
    pub fn status(&self) -> BootstrapStatus {
        self.status
    }

    #[inline]
    pub(crate) fn has_jackknife(&self) -> bool {
        self.jackknife_deltas.is_some() || self.jackknife_loo.is_some()
    }

    #[inline]
    pub(crate) fn had_ratio(&self) -> bool {
        self.had_ratio
    }

    /// Compute optional finite `(bca_z0, bca_acceleration)` diagnostics for [`crate::EvidenceReport`].
    pub(crate) fn bca_diagnostics(&self) -> (Option<f64>, Option<f64>) {
        if self.status != BootstrapStatus::Ok || self.replicates.is_empty() {
            return (None, None);
        }
        let mut below = 0usize;
        let mut equal = 0usize;
        for &v in self.replicates.iter() {
            if v < self.estimate {
                below += 1;
            } else if v == self.estimate {
                equal += 1;
            }
        }
        let p0 = ((below as f64) + 0.5 * (equal as f64)) / (self.replicates.len() as f64);
        let z0 = if p0.is_finite() && p0 > 0.0 && p0 < 1.0 {
            let val = norm_ppf(p0);
            val.is_finite().then_some(val)
        } else {
            None
        };

        let acc = self
            .jackknife_deltas
            .as_deref()
            .or(self.jackknife_loo.as_deref())
            .and_then(|jack| {
                if jack.len() < 2 {
                    return None;
                }
                let loo_mean = accurate_mean(jack).ok()?;
                let (max_abs, pre_scale) = centered_unit_scale(jack, loo_mean);
                if !max_abs.is_finite() || max_abs <= 0.0 {
                    return None;
                }
                let scaled_mean = pre_scale * loo_mean;
                let mut sum2 = NeumaierSum::new();
                let mut sum3 = NeumaierSum::new();
                for &v in jack {
                    let u = (scaled_mean - pre_scale * v) / max_abs;
                    let u2 = u * u;
                    sum2.add(u2);
                    sum3.add(u2 * u);
                }
                let s2 = sum2.sum();
                if !s2.is_finite() || s2 <= 0.0 {
                    return None;
                }
                let a = sum3.sum() / (6.0 * s2 * s2.sqrt());
                a.is_finite().then_some(a)
            });

        (z0, acc)
    }

    /// Mark this estimate as originating from a verified ratio estimand (such as Sharpe ratio)
    /// whose denominator sign was verified across the full sample and all replicates, so
    /// [`BootstrapEstimate::evidence`] records `denominator_sign_stability`.
    #[inline]
    #[must_use]
    pub fn with_ratio_check(mut self) -> Self {
        self.had_ratio = true;
        self
    }

    /// Assemble a structured, `serde`-serializable [`EvidenceReport`] separating mechanically
    /// verified resampling checks from unverified bootstrap assumptions.
    ///
    /// Applies the exact same validation rules and interval semantics as [`BootstrapEstimate::ci`].
    ///
    /// # Errors
    ///
    /// Propagates all validation, unsupported-scheme (`Bca` on `TimeBlock`), insufficient-cluster,
    /// and BCa numerical errors from [`BootstrapEstimate::ci`].
    pub fn evidence(
        &self,
        label: impl Into<String>,
        ci_method: BootstrapCiMethod,
        confidence_level: f64,
    ) -> SoResult<EvidenceReport> {
        crate::evidence::build_bootstrap_evidence(self, label, ci_method, confidence_level)
    }

    /// Mean $\bar{\theta}^* = \frac{1}{B}\sum_{b=0}^{B-1} \hat{\theta}^{*(b)}$ of bootstrap replicates.
    #[must_use]
    pub fn replicate_mean(&self) -> f64 {
        accurate_mean(&self.replicates).unwrap_or(self.estimate)
    }

    /// First-order bootstrap bias estimate $\bar{\theta}^* - \hat{\theta}$.
    #[must_use]
    pub fn bias(&self) -> f64 {
        self.replicate_mean() - self.estimate
    }

    /// Overflow- and subnormal-safe bootstrap standard error $\hat{\sigma}^*$ (`ddof = 1`).
    #[must_use]
    pub fn std_error(&self) -> f64 {
        let mean = self.replicate_mean();
        let (max_abs, pre_scale) = centered_unit_scale(&self.replicates, mean);
        if max_abs == 0.0 {
            return 0.0;
        }
        let scaled_mean = pre_scale * mean;
        let mut ssq = NeumaierSum::new();
        for &v in self.replicates.iter() {
            let u = (pre_scale * v - scaled_mean) / max_abs;
            ssq.add(u * u);
        }
        let rms = (ssq.sum() / ((self.replicates.len() - 1) as f64)).sqrt();
        if pre_scale == 1.0 {
            max_abs * rms
        } else {
            max_abs * (rms / pre_scale)
        }
    }

    fn require_same_plan(&self, other: &Self) -> SoResult<()> {
        if !self.plan.is_same_plan(&other.plan) {
            return Err(SoError::InvalidInput(format!(
                "paired bootstrap mismatch: estimates were not produced under the same ResamplingPlan instance (left={:?}, B={}, seed={}; right={:?}, B={}, seed={})",
                self.plan.scheme(),
                self.plan.n_replicates(),
                self.plan.seed(),
                other.plan.scheme(),
                other.plan.n_replicates(),
                other.plan.seed(),
            )));
        }
        Ok(())
    }

    /// Compute a two-sided $(1 - \alpha)$ bootstrap confidence interval under `method`.
    ///
    /// Returns `Ok(None)` when `status` is [`BootstrapStatus::Degenerate`] or
    /// [`BootstrapStatus::UnstableDenominator`] (except that `BootstrapCiMethod::Bca` on
    /// `TimeBlock` always fails with [`SoError::UnsupportedOperation`], and `Bca` on
    /// `OneWayCluster` with $G < 3$ always fails with [`SoError::InsufficientObservations`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] if `confidence_level`
    /// is outside `(0, 1)`, [`SoError::UnsupportedOperation`] for `Bca` on `TimeBlock`,
    /// [`SoError::InsufficientObservations`] for `Bca` on `OneWayCluster` with $G < 3$, or
    /// [`SoError::NumericalInstability`] if BCa jackknife values are missing, $p_0 \in \{0, 1\}$,
    /// jackknife variance is zero, the BCa pole is crossed, or interval endpoints overflow.
    pub fn ci(
        &self,
        method: BootstrapCiMethod,
        confidence_level: f64,
    ) -> SoResult<Option<ConfInt>> {
        validate_confidence_level(confidence_level)?;

        if method == BootstrapCiMethod::Bca {
            match self.plan.scheme() {
                ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => {
                    return Err(SoError::UnsupportedOperation(
                        "BCa confidence intervals are mathematically invalid under time-block or panel calendar-block resampling; use Percentile, Basic, Normal, or NormalBiasCorrected"
                            .to_owned(),
                    ));
                }
                ResamplingScheme::OneWayCluster => {
                    let g = self.plan.n_clusters().unwrap_or(0);
                    if g < 3 {
                        return Err(SoError::InsufficientObservations {
                            context: "BCa one-way cluster jackknife".to_owned(),
                            required: 3,
                            actual: g,
                        });
                    }
                }
                ResamplingScheme::IidUnits => {}
            }
        }

        if self.status != BootstrapStatus::Ok {
            return Ok(None);
        }

        let half_alpha = 0.5 * (1.0 - confidence_level);
        let (lo, hi) = match method {
            BootstrapCiMethod::Percentile => {
                let mut sorted = self.replicates.to_vec();
                sorted.sort_unstable_by(f64::total_cmp);
                (
                    quantile_r7_sorted(&sorted, half_alpha),
                    quantile_r7_sorted(&sorted, 1.0 - half_alpha),
                )
            }
            BootstrapCiMethod::Basic => {
                let mut sorted = self.replicates.to_vec();
                sorted.sort_unstable_by(f64::total_cmp);
                let q_lo = quantile_r7_sorted(&sorted, half_alpha);
                let q_hi = quantile_r7_sorted(&sorted, 1.0 - half_alpha);
                (
                    self.estimate + (self.estimate - q_hi),
                    self.estimate + (self.estimate - q_lo),
                )
            }
            BootstrapCiMethod::Normal => {
                let z = norm_isf(half_alpha);
                let half_width = z * self.std_error();
                (self.estimate - half_width, self.estimate + half_width)
            }
            BootstrapCiMethod::NormalBiasCorrected => {
                let z = norm_isf(half_alpha);
                let half_width = z * self.std_error();
                let center = self.estimate + (self.estimate - self.replicate_mean());
                (center - half_width, center + half_width)
            }
            BootstrapCiMethod::Bca => {
                let Some(jack) = self
                    .jackknife_deltas
                    .as_deref()
                    .or(self.jackknife_loo.as_deref())
                else {
                    return Err(SoError::NumericalInstability(
                        "BCa requires valid finite leave-one-unit/cluster-out jackknife values"
                            .to_owned(),
                    ));
                };
                let mut sorted = self.replicates.to_vec();
                sorted.sort_unstable_by(f64::total_cmp);
                bca_ci_endpoints(
                    self.estimate,
                    &self.replicates,
                    &sorted,
                    jack,
                    confidence_level,
                )?
            }
        };

        if !lo.is_finite() || !hi.is_finite() {
            return Err(SoError::NumericalInstability(
                "bootstrap confidence interval endpoint overflowed to non-finite value".to_owned(),
            ));
        }
        Ok(Some(ConfInt::new(lo, hi, confidence_level)?))
    }

    /// Combine two estimates sharing the exact same nominal [`ResamplingPlan`] via arbitrary
    /// elementwise function `f(left, right)` across point estimate, replicates, and stored
    /// delete-1 jackknife vectors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on nominal plan mismatch, or
    /// [`SoError::NumericalInstability`] if `f` yields a non-finite point estimate or replicate.
    pub fn try_zip_with(&self, other: &Self, f: impl Fn(f64, f64) -> f64) -> SoResult<Self> {
        self.combine_binary(other, f, BinaryDeltaOp::Arbitrary)
    }

    fn combine_binary(
        &self,
        other: &Self,
        f: impl Fn(f64, f64) -> f64,
        op: BinaryDeltaOp,
    ) -> SoResult<Self> {
        self.require_same_plan(other)?;
        let mut unstable = self.status == BootstrapStatus::UnstableDenominator
            || other.status == BootstrapStatus::UnstableDenominator;

        if matches!(op, BinaryDeltaOp::Div) {
            if other.estimate == 0.0 {
                return Err(SoError::NumericalInstability(
                    "paired bootstrap ratio denominator estimate is zero".to_owned(),
                ));
            }
            let mut min_den = f64::INFINITY;
            let mut max_den = f64::NEG_INFINITY;
            for (b, &d) in other.replicates.iter().enumerate() {
                if d == 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "paired bootstrap ratio denominator hit zero at replicate {b}"
                    )));
                }
                if d < min_den {
                    min_den = d;
                }
                if d > max_den {
                    max_den = d;
                }
            }
            if min_den < 0.0 && max_den > 0.0 {
                unstable = true;
            }
        }

        let est = f(self.estimate, other.estimate);
        if !est.is_finite() {
            return Err(SoError::NumericalInstability(
                "paired bootstrap combination point estimate is non-finite".to_owned(),
            ));
        }

        let b_len = self.replicates.len();
        let mut reps = Vec::with_capacity(b_len);
        for b in 0..b_len {
            let val = f(self.replicates[b], other.replicates[b]);
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "paired bootstrap combination produced non-finite value at replicate {b}"
                )));
            }
            reps.push(val);
        }

        let deltas_out: Option<Arc<[f64]>> = if !matches!(op, BinaryDeltaOp::Arbitrary)
            && (self.jackknife_deltas.is_some() || other.jackknife_deltas.is_some())
        {
            match (self.jackknife_len(), other.jackknife_len()) {
                (Some(u1), Some(u2)) if u1 == u2 => {
                    let rem_div = if matches!(op, BinaryDeltaOp::Div) {
                        let r = (-est).mul_add(other.estimate, self.estimate);
                        if r.is_finite() { r } else { 0.0 }
                    } else {
                        0.0
                    };
                    let mut out = Vec::with_capacity(u1);
                    let mut all_finite = true;
                    for u in 0..u1 {
                        let (Some(d1), Some(d2)) =
                            (self.jackknife_delta_at(u), other.jackknife_delta_at(u))
                        else {
                            all_finite = false;
                            break;
                        };
                        let d = match op {
                            BinaryDeltaOp::Add => d1 + d2,
                            BinaryDeltaOp::Sub => d1 - d2,
                            BinaryDeltaOp::Mul => {
                                let t1 = self.estimate * d2;
                                let t2 = other.estimate * d1;
                                let t3 = d1 * d2;
                                if !t1.is_finite() || !t2.is_finite() || !t3.is_finite() {
                                    all_finite = false;
                                    break;
                                }
                                let mut acc = NeumaierSum::new();
                                acc.add(t1);
                                acc.add(t2);
                                acc.add(t3);
                                acc.sum()
                            }
                            BinaryDeltaOp::Div => {
                                let den_u = other.estimate + d2;
                                if den_u == 0.0 || !den_u.is_finite() {
                                    all_finite = false;
                                    break;
                                }
                                let numer = (-est).mul_add(d2, d1) + rem_div;
                                numer / den_u
                            }
                            BinaryDeltaOp::Arbitrary => unreachable!(),
                        };
                        if !d.is_finite() {
                            all_finite = false;
                            break;
                        }
                        out.push(d);
                    }
                    if all_finite {
                        Some(Arc::from(out))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        let loo_out: Option<Arc<[f64]>> = if let Some(ds) = deltas_out.as_deref() {
            derive_loo_from_deltas(est, ds)
        } else {
            match (
                self.jackknife_loo.as_deref(),
                other.jackknife_loo.as_deref(),
            ) {
                (Some(l1), Some(l2)) if l1.len() == l2.len() => {
                    let mut combined = Vec::with_capacity(l1.len());
                    let mut all_finite = true;
                    for (&a, &b) in l1.iter().zip(l2.iter()) {
                        let v = f(a, b);
                        if !v.is_finite() {
                            all_finite = false;
                            break;
                        }
                        combined.push(v);
                    }
                    if all_finite {
                        Some(Arc::from(combined))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

        Ok(Self::from_validated_parts(
            self.plan.clone(),
            est,
            reps,
            loo_out,
            deltas_out,
            unstable,
            self.had_ratio || other.had_ratio || matches!(op, BinaryDeltaOp::Div),
        ))
    }

    /// Paired sum `self + other` on the shared [`ResamplingPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on plan mismatch or [`SoError::NumericalInstability`] on overflow.
    pub fn try_add(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a + b, BinaryDeltaOp::Add)
    }

    /// Paired difference `self - other` on the shared [`ResamplingPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on plan mismatch or [`SoError::NumericalInstability`] on overflow.
    pub fn try_sub(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a - b, BinaryDeltaOp::Sub)
    }

    /// Paired product `self * other` on the shared [`ResamplingPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on plan mismatch or [`SoError::NumericalInstability`] on overflow.
    pub fn try_mul(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a * b, BinaryDeltaOp::Mul)
    }

    /// Paired ratio `self / other` on the shared [`ResamplingPlan`], rejecting exact-zero
    /// denominators and flagging zero-straddling denominators as [`BootstrapStatus::UnstableDenominator`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on plan mismatch or [`SoError::NumericalInstability`]
    /// if the denominator estimate or any replicate hits zero or division overflows.
    pub fn try_div(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a / b, BinaryDeltaOp::Div)
    }

    /// Scale this estimate by a finite deterministic constant `factor`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `factor` is non-finite, or
    /// [`SoError::NumericalInstability`] if scaling overflows.
    pub fn scale(&self, factor: f64) -> SoResult<Self> {
        if !factor.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "factor".to_owned(),
                index: 0,
            });
        }
        let est = self.estimate * factor;
        if !est.is_finite() {
            return Err(SoError::NumericalInstability(
                "BootstrapEstimate::scale overflowed point estimate".to_owned(),
            ));
        }
        let mut reps = Vec::with_capacity(self.replicates.len());
        for (b, &v) in self.replicates.iter().enumerate() {
            let scaled = v * factor;
            if !scaled.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapEstimate::scale overflowed at replicate {b}"
                )));
            }
            reps.push(scaled);
        }
        let deltas_out: Option<Arc<[f64]>> = self.jackknife_deltas.as_deref().and_then(|ds| {
            let mut out = Vec::with_capacity(ds.len());
            for &d in ds {
                let s = d * factor;
                if !s.is_finite() {
                    return None;
                }
                out.push(s);
            }
            Some(Arc::from(out))
        });
        let loo_out: Option<Arc<[f64]>> = if let Some(ds) = deltas_out.as_deref() {
            derive_loo_from_deltas(est, ds)
        } else {
            self.jackknife_loo.as_deref().and_then(|loo| {
                let mut out = Vec::with_capacity(loo.len());
                for &v in loo {
                    let s = v * factor;
                    if !s.is_finite() {
                        return None;
                    }
                    out.push(s);
                }
                Some(Arc::from(out))
            })
        };
        Ok(Self::from_validated_parts(
            self.plan.clone(),
            est,
            reps,
            loo_out,
            deltas_out,
            self.status == BootstrapStatus::UnstableDenominator,
            self.had_ratio,
        ))
    }

    /// Divide this estimate directly by a finite nonzero deterministic constant `divisor`.
    ///
    /// Performs direct `v / divisor` division across the point estimate, all replicates, and
    /// stored jackknife vectors (rather than multiplying by `1.0 / divisor`) so subnormal
    /// divisors such as `1e-315` do not spuriously overflow and normal divisions incur at most
    /// a single IEEE-754 rounding.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `divisor` is non-finite, [`SoError::InvalidInput`]
    /// if `divisor == 0.0`, or [`SoError::NumericalInstability`] if division overflows.
    pub fn div_scalar(&self, divisor: f64) -> SoResult<Self> {
        if !divisor.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "divisor".to_owned(),
                index: 0,
            });
        }
        if divisor == 0.0 {
            return Err(SoError::InvalidInput(
                "BootstrapEstimate::div_scalar requires a nonzero divisor".to_owned(),
            ));
        }
        let est = self.estimate / divisor;
        if !est.is_finite() {
            return Err(SoError::NumericalInstability(
                "BootstrapEstimate::div_scalar overflowed point estimate".to_owned(),
            ));
        }
        let mut reps = Vec::with_capacity(self.replicates.len());
        for (b, &v) in self.replicates.iter().enumerate() {
            let scaled = v / divisor;
            if !scaled.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapEstimate::div_scalar overflowed at replicate {b}"
                )));
            }
            reps.push(scaled);
        }
        let deltas_out: Option<Arc<[f64]>> = self.jackknife_deltas.as_deref().and_then(|ds| {
            let mut out = Vec::with_capacity(ds.len());
            for &d in ds {
                let s = d / divisor;
                if !s.is_finite() {
                    return None;
                }
                out.push(s);
            }
            Some(Arc::from(out))
        });
        let loo_out: Option<Arc<[f64]>> = if let Some(ds) = deltas_out.as_deref() {
            derive_loo_from_deltas(est, ds)
        } else {
            self.jackknife_loo.as_deref().and_then(|loo| {
                let mut out = Vec::with_capacity(loo.len());
                for &v in loo {
                    let s = v / divisor;
                    if !s.is_finite() {
                        return None;
                    }
                    out.push(s);
                }
                Some(Arc::from(out))
            })
        };
        Ok(Self::from_validated_parts(
            self.plan.clone(),
            est,
            reps,
            loo_out,
            deltas_out,
            self.status == BootstrapStatus::UnstableDenominator,
            self.had_ratio,
        ))
    }

    /// Shift this estimate by a finite deterministic constant `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `offset` is non-finite, or
    /// [`SoError::NumericalInstability`] if addition overflows.
    pub fn shift(&self, offset: f64) -> SoResult<Self> {
        if !offset.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "offset".to_owned(),
                index: 0,
            });
        }
        let est = self.estimate + offset;
        if !est.is_finite() {
            return Err(SoError::NumericalInstability(
                "BootstrapEstimate::shift overflowed point estimate".to_owned(),
            ));
        }
        let mut reps = Vec::with_capacity(self.replicates.len());
        for (b, &v) in self.replicates.iter().enumerate() {
            let shifted = v + offset;
            if !shifted.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapEstimate::shift overflowed at replicate {b}"
                )));
            }
            reps.push(shifted);
        }
        let deltas_out: Option<Arc<[f64]>> = if let Some(ds) = self.jackknife_deltas.clone() {
            Some(ds)
        } else {
            self.jackknife_loo.as_deref().and_then(|loo| {
                let mut out = Vec::with_capacity(loo.len());
                for &v in loo {
                    let d = v - self.estimate;
                    if !d.is_finite() {
                        return None;
                    }
                    out.push(d);
                }
                Some(Arc::from(out))
            })
        };
        let loo_out: Option<Arc<[f64]>> = if let Some(loo) = self.jackknife_loo.as_deref() {
            let mut out = Vec::with_capacity(loo.len());
            let mut ok = true;
            for &v in loo {
                let s = v + offset;
                if !s.is_finite() {
                    ok = false;
                    break;
                }
                out.push(s);
            }
            if ok { Some(Arc::from(out)) } else { None }
        } else if let Some(ds) = deltas_out.as_deref() {
            derive_loo_from_deltas(est, ds)
        } else {
            None
        };
        Ok(Self::from_validated_parts(
            self.plan.clone(),
            est,
            reps,
            loo_out,
            deltas_out,
            self.status == BootstrapStatus::UnstableDenominator,
            self.had_ratio,
        ))
    }

    /// Paired linear combination `intercept + sum_k w_k * terms[k]` over estimates sharing
    /// the exact same nominal [`ResamplingPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `terms` is empty or any operand was produced
    /// under a different nominal plan, [`SoError::NonFiniteInput`] if `intercept` or any
    /// weight is non-finite, or [`SoError::NumericalInstability`] on overflow.
    pub fn try_lincomb(terms: &[(&Self, f64)], intercept: f64) -> SoResult<Self> {
        if terms.is_empty() {
            return Err(SoError::InvalidInput(
                "BootstrapEstimate::try_lincomb requires at least one term".to_owned(),
            ));
        }
        if !intercept.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "intercept".to_owned(),
                index: 0,
            });
        }
        let first = terms[0].0;
        let mut unstable = false;
        let mut had_ratio = false;
        let mut all_have_loo = true;
        let mut all_have_jack = true;
        let mut any_has_deltas = false;
        for (idx, &(est, w)) in terms.iter().enumerate() {
            if !w.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index: idx,
                });
            }
            first.require_same_plan(est)?;
            if est.status == BootstrapStatus::UnstableDenominator {
                unstable = true;
            }
            if est.had_ratio {
                had_ratio = true;
            }
            if est.jackknife_loo.is_none() {
                all_have_loo = false;
            }
            if est.jackknife_deltas.is_some() {
                any_has_deltas = true;
            }
            if est.jackknife_len().is_none() {
                all_have_jack = false;
            }
        }

        let mut est_acc = NeumaierSum::new();
        est_acc.add(intercept);
        for &(est, w) in terms {
            let prod = w * est.estimate;
            if !prod.is_finite() {
                return Err(SoError::NumericalInstability(
                    "BootstrapEstimate::try_lincomb overflowed point estimate term".to_owned(),
                ));
            }
            est_acc.add(prod);
        }
        let est_val = est_acc.sum();
        if !est_val.is_finite() {
            return Err(SoError::NumericalInstability(
                "BootstrapEstimate::try_lincomb overflowed point estimate".to_owned(),
            ));
        }

        let b_len = first.replicates.len();
        let mut reps = Vec::with_capacity(b_len);
        for b in 0..b_len {
            let mut acc = NeumaierSum::new();
            acc.add(intercept);
            for &(est, w) in terms {
                let prod = w * est.replicates[b];
                if !prod.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "BootstrapEstimate::try_lincomb overflowed at replicate {b}"
                    )));
                }
                acc.add(prod);
            }
            let sum = acc.sum();
            if !sum.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapEstimate::try_lincomb overflowed sum at replicate {b}"
                )));
            }
            reps.push(sum);
        }

        let deltas_out: Option<Arc<[f64]>> = if any_has_deltas && all_have_jack {
            let u_len = first.jackknife_len().unwrap_or(0);
            let mut out = Vec::with_capacity(u_len);
            let mut ok = true;
            for u in 0..u_len {
                let mut acc = NeumaierSum::new();
                for &(est, w) in terms {
                    let Some(du) = est.jackknife_delta_at(u) else {
                        ok = false;
                        break;
                    };
                    let prod = w * du;
                    if !prod.is_finite() {
                        ok = false;
                        break;
                    }
                    acc.add(prod);
                }
                let sum = acc.sum();
                if !ok || !sum.is_finite() {
                    ok = false;
                    break;
                }
                out.push(sum);
            }
            if ok { Some(Arc::from(out)) } else { None }
        } else {
            None
        };

        let loo_out: Option<Arc<[f64]>> = if let Some(ds) = deltas_out.as_deref() {
            derive_loo_from_deltas(est_val, ds)
        } else if all_have_loo {
            let u_len = first.jackknife_loo.as_deref().map_or(0, <[f64]>::len);
            let mut out = Vec::with_capacity(u_len);
            let mut ok = true;
            for u in 0..u_len {
                let mut acc = NeumaierSum::new();
                acc.add(intercept);
                for &(est, w) in terms {
                    let Some(loo) = est.jackknife_loo.as_deref() else {
                        ok = false;
                        break;
                    };
                    let prod = w * loo[u];
                    if !prod.is_finite() {
                        ok = false;
                        break;
                    }
                    acc.add(prod);
                }
                let sum = acc.sum();
                if !ok || !sum.is_finite() {
                    ok = false;
                    break;
                }
                out.push(sum);
            }
            if ok { Some(Arc::from(out)) } else { None }
        } else {
            None
        };

        Ok(Self::from_validated_parts(
            first.plan.clone(),
            est_val,
            reps,
            loo_out,
            deltas_out,
            unstable,
            had_ratio,
        ))
    }
}

/// Multi-parameter bootstrap estimate bound to a shared [`ResamplingPlan`] instance.
///
/// Retains a $p$-vector point estimate, a contiguous row-major $B \times p$ replicate
/// matrix, and an optional $U \times p$ delete-1 jackknife matrix so callers can compute
/// the $p \times p$ bootstrap covariance matrix ([`BootstrapJointEstimate::vcov`], matching
/// R `sandwich::vcovBS`) and extract paired scalar components or linear contrasts with zero
/// redundant model refits.
#[derive(Clone)]
pub struct BootstrapJointEstimate {
    plan: ResamplingPlan,
    estimates: Arc<[f64]>,
    replicates: Arc<[f64]>,
    jackknife_loo: Option<Arc<[f64]>>,
    jackknife_deltas: Option<Arc<[f64]>>,
    col_names: Option<Arc<[String]>>,
}

impl fmt::Debug for BootstrapJointEstimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BootstrapJointEstimate")
            .field("n_params", &self.n_params())
            .field("n_replicates", &self.plan.n_replicates())
            .field(
                "has_jackknife",
                &(self.jackknife_loo.is_some() || self.jackknife_deltas.is_some()),
            )
            .finish()
    }
}

impl BootstrapJointEstimate {
    fn validate_joint_core(
        plan: &ResamplingPlan,
        estimates: &[f64],
        replicates_row_major: &[f64],
        col_names: Option<Vec<String>>,
    ) -> SoResult<(usize, Option<Arc<[String]>>)> {
        let p = estimates.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "BootstrapJointEstimate requires at least 1 parameter".to_owned(),
            ));
        }
        for (j, &v) in estimates.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapJointEstimate point estimate[{j}] is non-finite"
                )));
            }
        }
        let b_len = plan.n_replicates();
        let expected_reps = b_len.checked_mul(p).ok_or_else(|| {
            SoError::NumericalInstability(
                "BootstrapJointEstimate replicate size overflow".to_owned(),
            )
        })?;
        if replicates_row_major.len() != expected_reps {
            return Err(SoError::DimensionMismatch {
                context: "BootstrapJointEstimate replicates".to_owned(),
                expected: expected_reps,
                actual: replicates_row_major.len(),
            });
        }
        for (idx, &v) in replicates_row_major.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapJointEstimate replicate entry {idx} is non-finite"
                )));
            }
        }
        let names_arc = if let Some(names) = col_names {
            if names.len() != p {
                return Err(SoError::DimensionMismatch {
                    context: "BootstrapJointEstimate col_names".to_owned(),
                    expected: p,
                    actual: names.len(),
                });
            }
            Some(Arc::from(names))
        } else {
            None
        };
        Ok((p, names_arc))
    }

    fn validate_joint_jackknife(
        plan: &ResamplingPlan,
        p: usize,
        values: Vec<f64>,
        field_name: &str,
    ) -> SoResult<Arc<[f64]>> {
        let Some(u_len) = plan.jackknife_units() else {
            return Err(SoError::InvalidInput(format!(
                "BootstrapJointEstimate {field_name} is not valid for this ResamplingScheme"
            )));
        };
        let expected = u_len.checked_mul(p).ok_or_else(|| {
            SoError::NumericalInstability(
                "BootstrapJointEstimate jackknife size overflow".to_owned(),
            )
        })?;
        if values.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: format!("BootstrapJointEstimate {field_name}"),
                expected,
                actual: values.len(),
            });
        }
        for (idx, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "BootstrapJointEstimate {field_name} entry {idx} is non-finite"
                )));
            }
        }
        Ok(Arc::from(values))
    }

    /// Construct a validated [`BootstrapJointEstimate`] from row-major $B \times p$
    /// bootstrap replicates and optional $U \times p$ delete-1 jackknife matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `estimates` is empty or `jackknife_loo` is
    /// provided for a scheme without jackknife support, [`SoError::DimensionMismatch`] on
    /// buffer size mismatches, or [`SoError::NumericalInstability`] on non-finite values.
    pub fn from_replicates(
        plan: ResamplingPlan,
        estimates: Vec<f64>,
        replicates_row_major: Vec<f64>,
        jackknife_loo_row_major: Option<Vec<f64>>,
        col_names: Option<Vec<String>>,
    ) -> SoResult<Self> {
        let (p, names_arc) =
            Self::validate_joint_core(&plan, &estimates, &replicates_row_major, col_names)?;
        let jackknife_arc = match jackknife_loo_row_major {
            Some(loo) => Some(Self::validate_joint_jackknife(
                &plan,
                p,
                loo,
                "jackknife_loo",
            )?),
            None => None,
        };
        Ok(Self {
            plan,
            estimates: Arc::from(estimates),
            replicates: Arc::from(replicates_row_major),
            jackknife_loo: jackknife_arc,
            jackknife_deltas: None,
            col_names: names_arc,
        })
    }

    /// Construct a validated [`BootstrapJointEstimate`] from row-major $B \times p$
    /// bootstrap replicates and optional $U \times p$ centered delete-1 jackknife delta
    /// matrix $\Delta_{u, j} = \hat{\beta}_{(-u), j} - \hat{\beta}_j$.
    ///
    /// Preserves centered jackknife precision under large offsets (preventing absorption
    /// in `.component(j)` / `.contrast(&c)` BCa acceleration) and derives `jackknife_loo`
    /// whenever all shifted entries remain finite.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `estimates` is empty or `jackknife_deltas` is
    /// provided for a scheme without jackknife support, [`SoError::DimensionMismatch`] on
    /// buffer size mismatches, or [`SoError::NumericalInstability`] on non-finite values.
    pub fn from_replicates_with_deltas(
        plan: ResamplingPlan,
        estimates: Vec<f64>,
        replicates_row_major: Vec<f64>,
        jackknife_deltas_row_major: Option<Vec<f64>>,
        col_names: Option<Vec<String>>,
    ) -> SoResult<Self> {
        let (p, names_arc) =
            Self::validate_joint_core(&plan, &estimates, &replicates_row_major, col_names)?;
        let deltas_arc = match jackknife_deltas_row_major {
            Some(ds) => Some(Self::validate_joint_jackknife(
                &plan,
                p,
                ds,
                "jackknife_deltas",
            )?),
            None => None,
        };
        let loo_arc = deltas_arc.as_deref().and_then(|dmat| {
            let u_len = dmat.len() / p;
            let mut loo = Vec::with_capacity(dmat.len());
            for u in 0..u_len {
                for j in 0..p {
                    let v = estimates[j] + dmat[u * p + j];
                    if !v.is_finite() {
                        return None;
                    }
                    loo.push(v);
                }
            }
            Some(Arc::from(loo))
        });
        Ok(Self {
            plan,
            estimates: Arc::from(estimates),
            replicates: Arc::from(replicates_row_major),
            jackknife_loo: loo_arc,
            jackknife_deltas: deltas_arc,
            col_names: names_arc,
        })
    }

    /// Shared [`ResamplingPlan`] governing this joint estimate.
    #[inline]
    #[must_use]
    pub fn plan(&self) -> &ResamplingPlan {
        &self.plan
    }

    /// Number of parameters $p$.
    #[inline]
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.estimates.len()
    }

    /// Full-sample parameter estimate vector $\hat{\beta} \in \mathbb{R}^p$.
    #[inline]
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.estimates
    }

    /// Row-major $B \times p$ replicate matrix (`replicates[b * p + j]`).
    #[inline]
    #[must_use]
    pub fn replicates(&self) -> &[f64] {
        &self.replicates
    }

    /// Optional row-major $U \times p$ delete-1 jackknife matrix (`loo[u * p + j]`).
    #[inline]
    #[must_use]
    pub fn jackknife_loo(&self) -> Option<&[f64]> {
        self.jackknife_loo.as_deref()
    }

    /// Optional parameter column names.
    #[inline]
    #[must_use]
    pub fn col_names(&self) -> Option<&[String]> {
        self.col_names.as_deref()
    }

    /// Symmetric $p \times p$ sample covariance matrix across the $B$ bootstrap replicates
    /// (`ddof = 1`, matching R `sandwich::vcovBS`).
    #[must_use]
    pub fn vcov(&self) -> Mat<f64> {
        let p = self.n_params();
        let b_len = self.plan.n_replicates();
        let denom = (b_len - 1) as f64;

        let mut max_abs = vec![0.0_f64; p];
        let mut pre_scales = vec![1.0_f64; p];
        let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
        let mut col_buf = Vec::with_capacity(b_len);
        for j in 0..p {
            col_buf.clear();
            for b in 0..b_len {
                col_buf.push(self.replicates[b * p + j]);
            }
            let mu = accurate_mean(&col_buf).unwrap_or(self.estimates[j]);
            let (m_abs, pre) = centered_unit_scale(&col_buf, mu);
            max_abs[j] = m_abs;
            pre_scales[j] = pre;
            if m_abs == 0.0 {
                u_cols.push(Vec::new());
            } else {
                let mj = pre * mu;
                u_cols.push(col_buf.iter().map(|&v| (pre * v - mj) / m_abs).collect());
            }
        }

        let mut out = Mat::<f64>::zeros(p, p);
        for j in 0..p {
            let pre_j = pre_scales[j];
            let sj = max_abs[j];
            if sj == 0.0 {
                continue;
            }
            for k in j..p {
                let pre_k = pre_scales[k];
                let sk = max_abs[k];
                if sk == 0.0 {
                    continue;
                }
                let dot_jk = compensated_dot(&u_cols[j], &u_cols[k]).unwrap_or(0.0);
                let coeff = (dot_jk / denom) / (pre_j * pre_k);
                let scale_prod = sj * sk;
                let cov = if scale_prod.is_finite() && scale_prod >= f64::MIN_POSITIVE {
                    coeff * scale_prod
                } else if !scale_prod.is_finite() {
                    let (lo_s, hi_s) = if sj <= sk { (sj, sk) } else { (sk, sj) };
                    (coeff * lo_s) * hi_s
                } else {
                    let (lo_s, hi_s) = if sj <= sk { (sj, sk) } else { (sk, sj) };
                    (coeff * hi_s) * lo_s
                };
                out[(j, k)] = cov;
                out[(k, j)] = cov;
            }
        }
        out
    }

    /// Per-parameter overflow/subnormal-safe bootstrap standard errors (`ddof = 1`).
    #[must_use]
    pub fn std_errors(&self) -> Vec<f64> {
        let p = self.n_params();
        let b_len = self.plan.n_replicates();
        let denom = (b_len - 1) as f64;
        let mut ses = Vec::with_capacity(p);
        let mut col_buf = Vec::with_capacity(b_len);
        for j in 0..p {
            col_buf.clear();
            for b in 0..b_len {
                col_buf.push(self.replicates[b * p + j]);
            }
            let mu = accurate_mean(&col_buf).unwrap_or(self.estimates[j]);
            let (m_abs, pre_scale) = centered_unit_scale(&col_buf, mu);
            if m_abs == 0.0 {
                ses.push(0.0);
                continue;
            }
            let scaled_mu = pre_scale * mu;
            let mut ssq = NeumaierSum::new();
            for &v in &col_buf {
                let u = (pre_scale * v - scaled_mu) / m_abs;
                ssq.add(u * u);
            }
            let rms = (ssq.sum() / denom).sqrt();
            if pre_scale == 1.0 {
                ses.push(m_abs * rms);
            } else {
                ses.push(m_abs * (rms / pre_scale));
            }
        }
        ses
    }

    /// Extract parameter `index` (`0..n_params()`) as a composable [`BootstrapEstimate`]
    /// sharing the exact same nominal [`ResamplingPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `index >= self.n_params()`.
    pub fn component(&self, index: usize) -> SoResult<BootstrapEstimate> {
        let p = self.n_params();
        if index >= p {
            return Err(SoError::InvalidInput(format!(
                "BootstrapJointEstimate::component index {index} out of bounds for {p} parameter(s)"
            )));
        }
        let b_len = self.plan.n_replicates();
        let reps: Vec<f64> = (0..b_len).map(|b| self.replicates[b * p + index]).collect();
        if let Some(dmat) = self.jackknife_deltas.as_deref() {
            let u_len = dmat.len() / p;
            let deltas: Vec<f64> = (0..u_len).map(|u| dmat[u * p + index]).collect();
            return BootstrapEstimate::from_replicates_with_deltas(
                self.plan.clone(),
                self.estimates[index],
                reps,
                Some(deltas),
            );
        }
        let loo = self.jackknife_loo.as_deref().map(|jmat| {
            let u_len = jmat.len() / p;
            (0..u_len).map(|u| jmat[u * p + index]).collect()
        });
        BootstrapEstimate::from_replicates(self.plan.clone(), self.estimates[index], reps, loo)
    }

    /// Evaluate linear contrast $c^\top \hat{\beta}$ as a composable [`BootstrapEstimate`]
    /// sharing the exact same nominal [`ResamplingPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `weights.len() != self.n_params()`,
    /// [`SoError::NonFiniteInput`] if any weight is non-finite, or
    /// [`SoError::NumericalInstability`] if the contrast overflows.
    pub fn contrast(&self, weights: &[f64]) -> SoResult<BootstrapEstimate> {
        let p = self.n_params();
        if weights.len() != p {
            return Err(SoError::DimensionMismatch {
                context: "BootstrapJointEstimate::contrast weights".to_owned(),
                expected: p,
                actual: weights.len(),
            });
        }
        for (j, &w) in weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index: j,
                });
            }
        }
        let est = so_linalg::compensated_dot(weights, &self.estimates)?;
        let b_len = self.plan.n_replicates();
        let mut reps = Vec::with_capacity(b_len);
        for b in 0..b_len {
            let row = &self.replicates[b * p..(b + 1) * p];
            reps.push(so_linalg::compensated_dot(weights, row)?);
        }
        if let Some(dmat) = self.jackknife_deltas.as_deref() {
            let u_len = dmat.len() / p;
            let mut deltas = Vec::with_capacity(u_len);
            let mut ok = true;
            for u in 0..u_len {
                let row = &dmat[u * p..(u + 1) * p];
                match so_linalg::compensated_dot(weights, row) {
                    Ok(v) => deltas.push(v),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            return BootstrapEstimate::from_replicates_with_deltas(
                self.plan.clone(),
                est,
                reps,
                if ok { Some(deltas) } else { None },
            );
        }
        let loo_out = self.jackknife_loo.as_deref().and_then(|jmat| {
            let u_len = jmat.len() / p;
            let mut out = Vec::with_capacity(u_len);
            for u in 0..u_len {
                let row = &jmat[u * p..(u + 1) * p];
                match so_linalg::compensated_dot(weights, row) {
                    Ok(v) => out.push(v),
                    Err(_) => return None,
                }
            }
            Some(out)
        });
        BootstrapEstimate::from_replicates(self.plan.clone(), est, reps, loo_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sample;

    #[test]
    fn resampling_plan_nominal_identity_time_axis_and_csr_clusters() {
        let ids: Vec<i64> = (0..12).collect();
        let clusters = [10, 10, 20, 20, 20, 30, 30, 30, 30, 40, 40, 40];
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let rows = sample.rows();

        // Nominal identity rejects separately constructed plans even with identical seed=42.
        let p1 = ResamplingPlan::iid(&rows, 50, 42).unwrap();
        let p2 = ResamplingPlan::iid(&rows, 50, 42).unwrap();
        assert!(p1.is_same_plan(&p1.clone()));
        assert!(!p1.is_same_plan(&p2));

        // CSR one-way cluster table preserves first-seen order and variable M^{*(b)}.
        let cplan = ResamplingPlan::one_way_cluster(&rows, 40, 7).unwrap();
        assert_eq!(cplan.n_clusters(), Some(4));
        assert_eq!(cplan.jackknife_units(), Some(4));
        assert_eq!(cplan.cluster_members(0), Some(&[0, 1][..]));
        assert_eq!(cplan.cluster_members(1), Some(&[2, 3, 4][..]));
        assert_eq!(cplan.cluster_members(2), Some(&[5, 6, 7, 8][..]));
        assert_eq!(cplan.cluster_members(3), Some(&[9, 10, 11][..]));

        let mut idx_scratch = Vec::new();
        let mut counts = vec![0_u32; 12];
        for b in 0..40 {
            cplan.draw_replicate_indices(b, &mut idx_scratch).unwrap();
            let total = cplan.draw_replicate_multiplicities(b, &mut counts).unwrap();
            assert_eq!(total, idx_scratch.len());
            let mut from_idx = vec![0_u32; 12];
            for &i in &idx_scratch {
                from_idx[i] += 1;
            }
            assert_eq!(counts, from_idx);
        }

        // Cross-sectional sample without TimeAxis rejected for TimeBlock.
        assert!(matches!(
            ResamplingPlan::time_block(&rows, TimeBlockKind::MovingBlock { block_len: 3 }, 20, 1),
            Err(SoError::InvalidInput(_))
        ));

        // Scrambled, duplicate, and gapped TimeAxis rejected; regular step accepted (including i64 extremes).
        let s_scram = Sample::new(&[0, 1, 2, 3], None)
            .unwrap()
            .with_time_axis(&[10, 20, 15, 30])
            .unwrap();
        assert!(matches!(
            ResamplingPlan::time_block(
                &s_scram.rows(),
                TimeBlockKind::MovingBlock { block_len: 2 },
                20,
                1
            ),
            Err(SoError::InvalidInput(_))
        ));
        let s_dup = Sample::new(&[0, 1, 2, 3], None)
            .unwrap()
            .with_time_axis(&[10, 20, 20, 30])
            .unwrap();
        assert!(matches!(
            ResamplingPlan::time_block(
                &s_dup.rows(),
                TimeBlockKind::CircularBlock { block_len: 2 },
                20,
                1
            ),
            Err(SoError::InvalidInput(_))
        ));
        let s_gap = Sample::new(&[0, 1, 2, 3], None)
            .unwrap()
            .with_time_axis(&[10, 20, 35, 45])
            .unwrap();
        assert!(matches!(
            ResamplingPlan::time_block(
                &s_gap.rows(),
                TimeBlockKind::Stationary { avg_block_len: 2.0 },
                20,
                1
            ),
            Err(SoError::InvalidInput(_))
        ));

        // Regular step with i64::MIN..i64::MAX does not overflow subtraction.
        let s_ext = Sample::new(&[0, 1], None)
            .unwrap()
            .with_time_axis(&[i64::MIN, i64::MAX])
            .unwrap();
        let tplan = ResamplingPlan::time_block(
            &s_ext.rows(),
            TimeBlockKind::MovingBlock { block_len: 1 },
            20,
            1,
        )
        .unwrap();
        assert_eq!(tplan.jackknife_units(), None);
        assert_eq!(s_ext.time_axis(), Some(&[i64::MIN, i64::MAX][..]));
    }

    #[test]
    fn bootstrap_estimate_algebra_status_and_joint_vcov() {
        let sample = Sample::new(&[0, 1, 2, 3, 4], None).unwrap();
        let plan = ResamplingPlan::iid(&sample.rows(), 20, 7).unwrap();
        let plan_dup = ResamplingPlan::iid(&sample.rows(), 20, 7).unwrap();

        let reps_a: Vec<f64> = (0..20).map(|b| 10.0 + (b as f64) * 0.25).collect();
        let reps_b: Vec<f64> = (0..20).map(|b| 2.0 + ((b % 5) as f64) * 0.1).collect();
        let loo_a = vec![10.1, 9.9, 10.2, 9.8, 10.0];
        let loo_b = vec![2.1, 2.0, 1.9, 2.05, 1.95];

        let a = BootstrapEstimate::from_replicates(
            plan.clone(),
            12.0,
            reps_a.clone(),
            Some(loo_a.clone()),
        )
        .unwrap();
        let b = BootstrapEstimate::from_replicates(
            plan.clone(),
            2.2,
            reps_b.clone(),
            Some(loo_b.clone()),
        )
        .unwrap();
        let b_other =
            BootstrapEstimate::from_replicates(plan_dup, 2.2, reps_b.clone(), Some(loo_b.clone()))
                .unwrap();

        // Nominal mismatch rejected across all binary/n-ary ops.
        assert!(matches!(a.try_add(&b_other), Err(SoError::InvalidInput(_))));
        assert!(matches!(a.try_sub(&b_other), Err(SoError::InvalidInput(_))));
        assert!(matches!(a.try_mul(&b_other), Err(SoError::InvalidInput(_))));
        assert!(matches!(a.try_div(&b_other), Err(SoError::InvalidInput(_))));
        assert!(matches!(
            BootstrapEstimate::try_lincomb(&[(&a, 1.0), (&b_other, -1.0)], 0.0),
            Err(SoError::InvalidInput(_))
        ));

        // Paired ratio propagates LOO elementwise.
        let ratio = a.try_div(&b).unwrap();
        assert_eq!(ratio.status(), BootstrapStatus::Ok);
        assert_eq!(ratio.jackknife_loo().unwrap().len(), 5);
        for u in 0..5 {
            assert_eq!(ratio.jackknife_loo().unwrap()[u], loo_a[u] / loo_b[u]);
        }

        // Zero-crossing denominator sets UnstableDenominator and persists through downstream ops.
        let cross_reps: Vec<f64> = (0..20).map(|i| -1.0 + (i as f64) * 0.12).collect();
        let den_cross =
            BootstrapEstimate::from_replicates(plan.clone(), 0.2, cross_reps, None).unwrap();
        let unstable = a.try_div(&den_cross).unwrap();
        assert_eq!(unstable.status(), BootstrapStatus::UnstableDenominator);
        assert_eq!(
            unstable.ci(BootstrapCiMethod::Percentile, 0.95).unwrap(),
            None
        );
        let canceled = unstable.try_sub(&unstable).unwrap();
        assert_eq!(canceled.status(), BootstrapStatus::UnstableDenominator);
        assert_eq!(
            canceled.ci(BootstrapCiMethod::Percentile, 0.95).unwrap(),
            None
        );

        // Degenerate constant replicates return Ok(None).
        let const_est =
            BootstrapEstimate::from_replicates(plan.clone(), 3.0, vec![3.0; 20], None).unwrap();
        assert_eq!(const_est.status(), BootstrapStatus::Degenerate);
        assert_eq!(
            const_est.ci(BootstrapCiMethod::Percentile, 0.95).unwrap(),
            None
        );

        // Joint estimate vcov, component, and contrast parity.
        let mut joint_reps = Vec::with_capacity(40);
        for i in 0..20 {
            joint_reps.push(reps_a[i]);
            joint_reps.push(reps_b[i]);
        }
        let mut joint_loo = Vec::with_capacity(10);
        for u in 0..5 {
            joint_loo.push(loo_a[u]);
            joint_loo.push(loo_b[u]);
        }
        let joint = BootstrapJointEstimate::from_replicates(
            plan,
            vec![12.0, 2.2],
            joint_reps,
            Some(joint_loo),
            Some(vec!["a".to_owned(), "b".to_owned()]),
        )
        .unwrap();
        let vcov = joint.vcov();
        assert!((vcov[(0, 0)].sqrt() - a.std_error()).abs() < 1e-13);
        assert!((vcov[(1, 1)].sqrt() - b.std_error()).abs() < 1e-13);
        assert_eq!(vcov[(0, 1)], vcov[(1, 0)]);

        let c_lin = joint.contrast(&[1.0, -2.0]).unwrap();
        let c_pair = BootstrapEstimate::try_lincomb(&[(&a, 1.0), (&b, -2.0)], 0.0).unwrap();
        assert_eq!(c_lin.replicates(), c_pair.replicates());
        assert_eq!(c_lin.jackknife_loo(), c_pair.jackknife_loo());
    }

    #[test]
    fn vcov_opposite_extreme_scales_and_delta_shift_invariance() {
        let sample = Sample::new(&[0, 1, 2, 3, 4], None).unwrap();
        let plan = ResamplingPlan::iid(&sample.rows(), 10, 11).unwrap();

        // Opposite-scale parameters: sj = 1.7e308, sk = 1e-100, B = 10 -> mean_corr = 10/9 > 1.
        // Previously `(acc.sum() / denom) * sj * sk` overflowed `(10/9) * 1.7e308` to +Inf!
        let mut reps = Vec::with_capacity(20);
        for b in 0..10 {
            let sign = if b % 2 == 0 { 1.0 } else { -1.0 };
            reps.push(sign * 1.7e308);
            reps.push(sign * 1.0e-100);
        }
        let joint =
            BootstrapJointEstimate::from_replicates(plan.clone(), vec![0.0, 0.0], reps, None, None)
                .unwrap();
        let vcov = joint.vcov();
        let expected_cov = (10.0 / 9.0) * 1.7e208;
        assert!(vcov[(0, 1)].is_finite(), "vcov(0,1) overflowed");
        assert!(
            (vcov[(0, 1)] - expected_cov).abs() <= 1e-13 * expected_cov,
            "got {}, expected {}",
            vcov[(0, 1)],
            expected_cov
        );
        assert_eq!(vcov[(0, 1)], vcov[(1, 0)]);

        // Subnormal x huge scale preserves full precision instead of underflowing to 0.
        let s_sub = 1.0e-320_f64;
        let s_big = 1.0e200_f64;
        let mut reps_sub = Vec::with_capacity(20);
        for b in 0..10 {
            let sign = if b % 2 == 0 { 1.0 } else { -1.0 };
            reps_sub.push(sign * s_sub);
            reps_sub.push(sign * s_big);
        }
        let joint_sub = BootstrapJointEstimate::from_replicates(
            plan.clone(),
            vec![0.0, 0.0],
            reps_sub,
            None,
            None,
        )
        .unwrap();
        let vcov_sub = joint_sub.vcov();
        let expected_sub = (10.0 / 9.0) * (s_sub * s_big);
        assert!(vcov_sub[(0, 1)].is_finite() && vcov_sub[(0, 1)] > 0.0);
        assert!((vcov_sub[(0, 1)] - expected_sub).abs() <= 1e-13 * expected_sub);

        // Centered jackknife deltas survive huge offsets (`1e13`) where `estimate + delta == estimate`.
        let base_reps: Vec<f64> = (0..10).map(|b| -0.05 + 0.012 * (b as f64)).collect();
        let base_deltas = vec![-2e-4, -1e-4, 0.0, 0.5e-4, 2.5e-4];
        let base = BootstrapEstimate::from_replicates_with_deltas(
            plan.clone(),
            0.0,
            base_reps.clone(),
            Some(base_deltas.clone()),
        )
        .unwrap();
        let shifted = base.shift(1.0e13).unwrap();
        // Even though `1e13 + delta` absorbs into `1e13` in `jackknife_loo`, BCa stays exact!
        let ci_base = base.ci(BootstrapCiMethod::Bca, 0.90).unwrap().unwrap();
        let ci_shifted = shifted.ci(BootstrapCiMethod::Bca, 0.90).unwrap().unwrap();
        assert!(((ci_shifted.lower - 1.0e13) - ci_base.lower).abs() < 1e-2);
        assert!(((ci_shifted.upper - 1.0e13) - ci_base.upper).abs() < 1e-2);

        // Direct scalar division handles subnormal divisors (`1e-315`) without `1.0 / k` overflow.
        let sub_k = 1.0e-315_f64;
        let sub_reps: Vec<f64> = (0..10).map(|b| (2.0 + 0.1 * (b as f64)) * sub_k).collect();
        let sub_deltas = vec![
            -2.0e-2 * sub_k,
            -1.0e-2 * sub_k,
            0.0,
            1.0e-2 * sub_k,
            2.0e-2 * sub_k,
        ];
        let bs_sub = BootstrapEstimate::from_replicates_with_deltas(
            plan,
            2.5 * sub_k,
            sub_reps,
            Some(sub_deltas),
        )
        .unwrap();
        let bs_rescaled = bs_sub.div_scalar(sub_k).unwrap();
        assert!((bs_rescaled.estimate() - 2.5).abs() < 1e-8);
        assert!(bs_rescaled.std_error().is_finite() && bs_rescaled.std_error() > 0.0);
        let ci_sub = bs_rescaled
            .ci(BootstrapCiMethod::Percentile, 0.90)
            .unwrap()
            .unwrap();
        assert!(ci_sub.lower < bs_rescaled.estimate() && bs_rescaled.estimate() < ci_sub.upper);
        assert!(matches!(
            bs_sub.div_scalar(0.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            bs_sub.div_scalar(-0.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            bs_sub.div_scalar(f64::NAN),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn panel_time_block_and_shared_block_helpers_contract() {
        // 1D duplicate timestamp error explicitly directs callers to `panel_time_block`.
        let s_dup = Sample::new(&[0, 1, 2, 3], None)
            .unwrap()
            .with_time_axis(&[10, 20, 20, 30])
            .unwrap();
        let err = BlockBootstrapPlan::circular_block(&s_dup.rows(), 2, 20, 7).unwrap_err();
        assert!(matches!(err, SoError::InvalidInput(_)));
        assert!(
            err.to_string().contains("panel_time_block"),
            "duplicate 1D TimeBlock error should guide callers to panel_time_block, got: {err}"
        );

        // Unbalanced panel with scrambled row order across T = 4 regular calendar periods (step 10):
        // period 10: rows [5, 1] (2 rows); period 20: rows [0] (1 row);
        // period 30: rows [3, 6, 2] (3 rows); period 40: rows [4, 7] (2 rows).
        let ids = [100, 101, 102, 103, 104, 105, 106, 107];
        let ts = [20, 10, 30, 30, 40, 10, 30, 40];
        let panel_sample = Sample::new(&ids, None)
            .unwrap()
            .with_time_axis(&ts)
            .unwrap();
        let pplan = BlockBootstrapPlan::panel_time_block(
            &panel_sample.rows(),
            TimeBlockKind::CircularBlock { block_len: 2 },
            25,
            99,
        )
        .unwrap();
        assert_eq!(pplan.n_units(), 8);
        assert_eq!(pplan.n_time_periods(), Some(4));
        assert_eq!(pplan.n_clusters(), None);
        assert_eq!(pplan.jackknife_units(), None);

        // Block length validated in distinct periods T=4 (L=5 rejected even though m=8!).
        assert!(matches!(
            BlockBootstrapPlan::panel_time_block(
                &panel_sample.rows(),
                TimeBlockKind::MovingBlock { block_len: 5 },
                25,
                99
            ),
            Err(SoError::InvalidInput(_))
        ));

        // Indices vs multiplicities exact world identity on unbalanced panel.
        let mut idx_scratch = Vec::new();
        let mut counts = vec![0_u32; 8];
        for b in 0..25 {
            pplan.draw_replicate_indices(b, &mut idx_scratch).unwrap();
            let total = pplan.draw_replicate_multiplicities(b, &mut counts).unwrap();
            assert_eq!(total, idx_scratch.len());
            let mut from_idx = vec![0_u32; 8];
            for &r in &idx_scratch {
                from_idx[r] += 1;
            }
            assert_eq!(counts, from_idx);
            // All rows within the same period share identical multiplicity.
            assert_eq!(counts[1], counts[5]);
            assert_eq!(counts[2], counts[3]);
            assert_eq!(counts[3], counts[6]);
            assert_eq!(counts[4], counts[7]);
        }

        // Gapped panel, single-period panel, and cross-sectional sample rejected.
        let s_gap = Sample::new(&[0, 1, 2, 3], None)
            .unwrap()
            .with_time_axis(&[10, 10, 30, 40])
            .unwrap();
        assert!(matches!(
            BlockBootstrapPlan::panel_time_block(
                &s_gap.rows(),
                TimeBlockKind::Stationary { avg_block_len: 2.0 },
                20,
                1
            ),
            Err(SoError::InvalidInput(_))
        ));
        let s_single = Sample::new(&[0, 1, 2], None)
            .unwrap()
            .with_time_axis(&[10, 10, 10])
            .unwrap();
        assert!(matches!(
            BlockBootstrapPlan::panel_time_block(
                &s_single.rows(),
                TimeBlockKind::CircularBlock { block_len: 1 },
                20,
                1
            ),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));
        let s_xsec = Sample::new(&[0, 1, 2, 3], None).unwrap();
        assert!(matches!(
            BlockBootstrapPlan::panel_time_block(
                &s_xsec.rows(),
                TimeBlockKind::MovingBlock { block_len: 2 },
                20,
                1
            ),
            Err(SoError::InvalidInput(_))
        ));

        // BCa unconditionally rejected with UnsupportedOperation on PanelTimeBlock even when
        // Degenerate or UnstableDenominator.
        let deg_panel =
            BootstrapEstimate::from_replicates(pplan.clone(), 1.0, vec![1.0; 25], None).unwrap();
        assert_eq!(deg_panel.status(), BootstrapStatus::Degenerate);
        assert!(matches!(
            deg_panel.ci(BootstrapCiMethod::Bca, 0.95),
            Err(SoError::UnsupportedOperation(_))
        ));
        let denom_reps: Vec<f64> = (0..25)
            .map(|b| if b % 2 == 0 { -1.0 } else { 1.0 })
            .collect();
        let den_panel =
            BootstrapEstimate::from_replicates(pplan.clone(), 0.5, denom_reps, None).unwrap();
        let unstable_panel = deg_panel.try_div(&den_panel).unwrap();
        assert_eq!(
            unstable_panel.status(),
            BootstrapStatus::UnstableDenominator
        );
        assert!(matches!(
            unstable_panel.ci(BootstrapCiMethod::Bca, 0.95),
            Err(SoError::UnsupportedOperation(_))
        ));
        let rep = unstable_panel
            .evidence("panel_ratio", BootstrapCiMethod::Percentile, 0.95)
            .unwrap();
        assert!(
            rep.verified_checks
                .iter()
                .any(|c| c.code == "time_axis_contiguity")
        );
        assert!(
            rep.unverified_assumptions
                .iter()
                .any(|a| a.code == "stationary_panel_calendar_blocks")
        );

        // `draw_time_block_replicate_indices` is bit-identical to 1D ResamplingPlan::time_block.
        let s_ts = Sample::new(&[0, 1, 2, 3, 4, 5], None)
            .unwrap()
            .with_time_axis(&[0, 1, 2, 3, 4, 5])
            .unwrap();
        for kind in [
            TimeBlockKind::MovingBlock { block_len: 3 },
            TimeBlockKind::CircularBlock { block_len: 4 },
            TimeBlockKind::Stationary { avg_block_len: 2.5 },
        ] {
            let plan_1d = ResamplingPlan::time_block(&s_ts.rows(), kind, 15, 777).unwrap();
            assert_eq!(plan_1d.n_time_periods(), Some(6));
            let mut a = Vec::new();
            let mut b_vec = Vec::new();
            for b in 0..15 {
                plan_1d.draw_replicate_indices(b, &mut a).unwrap();
                draw_time_block_replicate_indices(kind, 6, 777, b, &mut b_vec).unwrap();
                assert_eq!(a, b_vec);
            }
        }

        // `with_ratio_check` attaches `denominator_sign_stability` to EvidenceReport.
        let plan_1d = BlockBootstrapPlan::moving_block(&s_ts.rows(), 2, 12, 5).unwrap();
        let sr_like = BootstrapEstimate::from_replicates(
            plan_1d,
            1.2,
            (0..12).map(|b| 1.0 + 0.05 * (b as f64)).collect(),
            None,
        )
        .unwrap()
        .with_ratio_check();
        let sr_rep = sr_like
            .evidence("sharpe", BootstrapCiMethod::Percentile, 0.95)
            .unwrap();
        assert!(sr_rep.verified_checks.iter().any(|c| {
            c.code == "denominator_sign_stability" && c.outcome == crate::CheckOutcome::Passed
        }));
    }

    #[test]
    fn joint_bootstrap_vcov_row_major_matches_col_major_zero_copy() {
        use so_linalg::{mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

        let n_units = 32_usize;
        let n_reps = 64_usize;
        let p = 5_usize;
        let ids: Vec<i64> = (0..n_units).map(|i| (i as i64) + 1).collect();
        let sample = Sample::new(&ids, None).unwrap();
        let plan = ResamplingPlan::iid(&sample.rows(), n_reps, 2026).unwrap();

        let estimates = vec![1.2, -0.45, 0.8, 2.1, -1.35];
        let mut reps_rm = vec![0.0_f64; n_reps * p];
        for b in 0..n_reps {
            let bf = b as f64;
            for j in 0..p {
                let jf = (j + 1) as f64;
                reps_rm[b * p + j] = estimates[j]
                    + 0.05 * ((bf * 0.37 + jf * 1.13).sin())
                    + 0.02 * ((bf + jf).cos());
            }
        }
        let mut reps_cm = vec![0.0_f64; n_reps * p];
        for j in 0..p {
            for b in 0..n_reps {
                reps_cm[j * n_reps + b] = reps_rm[b * p + j];
            }
        }

        let rm_view = mat_ref_row_major(&reps_rm, n_reps, p).unwrap();
        let cm_view = mat_ref_col_major(&reps_cm, n_reps, p).unwrap();
        let rm_slice = rm_view.try_as_row_major_slice().unwrap();
        let cm_as_rm = mat_to_row_major(cm_view);
        assert_eq!(rm_slice, cm_as_rm.as_slice());

        let joint_rm = BootstrapJointEstimate::from_replicates(
            plan.clone(),
            estimates.clone(),
            rm_slice.to_vec(),
            None,
            None,
        )
        .unwrap();
        let joint_cm =
            BootstrapJointEstimate::from_replicates(plan, estimates, cm_as_rm, None, None).unwrap();

        let vcov_rm = joint_rm.vcov();
        let vcov_cm = joint_cm.vcov();
        for i in 0..p {
            for j in 0..p {
                assert_eq!(vcov_rm[(i, j)].to_bits(), vcov_cm[(i, j)].to_bits());
            }
        }
        assert_eq!(joint_rm.std_errors(), joint_cm.std_errors());

        let weights = [1.0, -0.5, 0.25, 0.0, 0.75];
        let c_rm = joint_rm.contrast(&weights).unwrap();
        let c_cm = joint_cm.contrast(&weights).unwrap();
        assert_eq!(c_rm.estimate().to_bits(), c_cm.estimate().to_bits());
        assert_eq!(c_rm.std_error().to_bits(), c_cm.std_error().to_bits());
    }

    #[test]
    fn draw_replicate_cluster_multiplicities_matches_unit_draws() {
        for n_clusters in [7_usize, 260_usize] {
            let mut ids = Vec::new();
            let mut clusters = Vec::new();
            let mut next_id = 1_i64;
            for c in 0..n_clusters {
                let sz = 1 + (c % 4);
                for _ in 0..sz {
                    ids.push(next_id);
                    clusters.push((c as i64) * 3 + 10);
                    next_id += 1;
                }
            }
            let sample = Sample::new(&ids, Some(&clusters)).unwrap();
            let rows = sample.rows();
            let n_reps = 16_usize;
            let plan = ResamplingPlan::one_way_cluster(&rows, n_reps, 777).unwrap();
            let g = plan.n_clusters().unwrap();
            assert_eq!(g, n_clusters);

            let mut idx_buf = Vec::new();
            let mut unit_counts = vec![0_u32; rows.len()];
            let mut cluster_counts = vec![0_u32; g];
            let mut rebuilt_unit_counts = vec![0_u32; rows.len()];

            for b in 0..n_reps {
                plan.draw_replicate_indices(b, &mut idx_buf).unwrap();
                let total_unit = plan
                    .draw_replicate_multiplicities(b, &mut unit_counts)
                    .unwrap();
                let (total_c, n_active_rows, n_active_clusters) = plan
                    .draw_replicate_cluster_multiplicities(b, &mut cluster_counts)
                    .unwrap();

                assert_eq!(total_c, idx_buf.len());
                assert_eq!(total_c, total_unit);
                assert_eq!(
                    n_active_rows,
                    unit_counts.iter().filter(|&&v| v > 0).count()
                );
                assert_eq!(
                    n_active_clusters,
                    cluster_counts.iter().filter(|&&v| v > 0).count()
                );

                rebuilt_unit_counts.fill(0);
                for (c, &kc) in cluster_counts.iter().enumerate() {
                    if kc > 0 {
                        for &row in plan.cluster_members(c).unwrap() {
                            rebuilt_unit_counts[row] = kc;
                        }
                    }
                }
                assert_eq!(rebuilt_unit_counts, unit_counts);

                let mut from_idx = vec![0_u32; rows.len()];
                for &row in &idx_buf {
                    from_idx[row] += 1;
                }
                assert_eq!(from_idx, unit_counts);
            }
        }
    }
}
