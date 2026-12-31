//! Numerically stable descriptive statistics, Hyndman–Fan quantiles,
//! robust location/scale estimators (MAD, Huber, Rousseeuw–Croux $S_n$/$Q_n$),
//! tie-aware ranking, and empirical CDFs.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::f64::consts::SQRT_2;

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ColumnView, ConfInt, HypothesisTest, MissingPolicy, SoError, SoResult, TableView,
    WeightKind, Weights, validate_finite_slice, validate_non_empty, validate_positive,
    validate_probability,
};
use so_dist::{ContinuousDist, StudentT};
use so_infer::{Estimate, GeneratedColumn, Rows};
use so_linalg::{
    accurate_mean, accurate_mean_and_residuals, dd_add_with_err, inf_norm, l2_norm,
    mean_estimate_parts, neumaier_sum, pow2_exponent, scale_by_pow2_exp, sterbenz_anchor, two_prod,
    two_sum, with_fma,
};
use so_special::{NeumaierSum, norm_isf, norm_ppf};

/// Hyndman & Fan (1996) sample quantile definitions (`R1`–`R9`).
///
/// Defaults to [`QuantileMethod::R7`], matching NumPy (`method="linear"`) and
/// R (`type = 7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantileMethod {
    /// Inverse of the empirical distribution function (discontinuous).
    R1,
    /// Inverse ECDF with averaging at discontinuities.
    R2,
    /// Nearest even order statistic (SAS / NumPy `closest_observation`).
    R3,
    /// Piecewise linear interpolation of the ECDF ($p_k = k / n$).
    R4,
    /// Piecewise linear with Hazen plotting positions ($p_k = (k - 0.5) / n$).
    R5,
    /// Weibull plotting positions ($p_k = k / (n + 1)$, SPSS / Excel `PERCENTILE.EXC`).
    R6,
    /// Standard linear interpolation ($p_k = (k - 1) / (n - 1)$, R / NumPy default).
    #[default]
    R7,
    /// Approximately median-unbiased ($p_k = (k - 1/3) / (n + 1/3)$, Hyndman–Fan recommended).
    R8,
    /// Approximately unbiased for normal distributions ($p_k = (k - 3/8) / (n + 1/4)$, Blom).
    R9,
}

/// Tie-breaking rule for 1-based ranking in [`rank_data`].
///
/// Matches `scipy.stats.rankdata` conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TieMethod {
    /// Assign the average of the ranks spanned by each tie group.
    #[default]
    Average,
    /// Assign the minimum rank in each tie group (standard competition ranking).
    Min,
    /// Assign the maximum rank in each tie group.
    Max,
    /// Assign consecutive integers `1, 2, ...` to distinct values with no gaps.
    Dense,
    /// Assign distinct ranks `1..=n` preserving input order within ties.
    Ordinal,
}

/// Comprehensive univariate descriptive summary returned by [`describe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DescribeSummary {
    /// Sample size $n$.
    pub count: usize,
    /// Compensated arithmetic mean.
    pub mean: f64,
    /// Sample standard deviation (`ddof = 1` for $n \ge 2$, `0.0` for $n = 1$).
    pub std: f64,
    /// Sample variance (`ddof = 1` for $n \ge 2$, `0.0` for $n = 1$).
    pub variance: f64,
    /// Minimum observation.
    pub min: f64,
    /// First quartile ($Q_{0.25}$, `R7`).
    pub q25: f64,
    /// Sample median ($Q_{0.50}$, `R7`).
    pub median: f64,
    /// Third quartile ($Q_{0.75}$, `R7`).
    pub q75: f64,
    /// Maximum observation.
    pub max: f64,
    /// Interquartile range ($Q_{0.75} - Q_{0.25}$).
    pub iqr: f64,
    /// Normal-consistent median absolute deviation.
    pub mad: f64,
    /// Unbiased Fisher–Pearson skewness ($G_1$), or `None` if $n < 3$ or zero variance.
    pub skewness: Option<f64>,
    /// Unbiased Fisher excess kurtosis ($G_2$), or `None` if $n < 4$ or zero variance.
    pub kurtosis: Option<f64>,
}

/// Validate that slice `x` is non-empty and finite.
pub(crate) fn validate_non_empty_finite(name: &str, x: &[f64]) -> SoResult<()> {
    validate_non_empty(name, x)?;
    validate_finite_slice(name, x)
}

/// Validate that slice `x` has at least `min_len` finite observations.
pub(crate) fn validate_min_len_finite(
    context: &str,
    name: &str,
    x: &[f64],
    min_len: usize,
) -> SoResult<()> {
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    validate_finite_slice(name, x)
}

/// Validate that `x` and `y` share the same length `>= min_len` and are all finite.
pub(crate) fn validate_same_len_finite(
    context: &str,
    x_name: &str,
    x: &[f64],
    y_name: &str,
    y: &[f64],
    min_len: usize,
) -> SoResult<()> {
    if x.len() != y.len() {
        return Err(SoError::DimensionMismatch {
            context: context.to_owned(),
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    validate_finite_slice(x_name, x)?;
    validate_finite_slice(y_name, y)
}

/// Validate that a significance or miscoverage level `alpha` lies strictly in `(0, 1)`.
pub(crate) fn validate_alpha(name: &str, alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "`{name}` must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Validate that `value` is finite.
pub(crate) fn validate_finite_scalar(name: &str, value: f64) -> SoResult<()> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: name.to_owned(),
            index: 0,
        });
    }
    Ok(())
}

/// Power-of-two standardize a sorted finite sample (`len >= 2`) into dimensionless `O(1)`
/// z-scores `(y_i - mean) / s` (with sample SD `ddof = 1`) without `(yi - mu)` overflow
/// near `±f64::MAX` or underflow on subnormals.
pub(crate) fn standardize_sorted_sample(y: &[f64], context: &str) -> SoResult<Vec<f64>> {
    let max_abs = inf_norm(y);
    if max_abs == 0.0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: sample has zero variance"
        )));
    }
    let exp = pow2_exponent(max_abs);
    let y_sc: Vec<f64> = if exp != 0 {
        y.iter().map(|&v| scale_by_pow2_exp(v, -exp)).collect()
    } else {
        y.to_vec()
    };
    let parts = accurate_mean_and_residuals(&y_sc)?;
    let norm = l2_norm(&parts.residuals);
    if !norm.is_finite() || norm == 0.0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: sample has zero variance"
        )));
    }
    let scale0 = norm / ((y.len() - 1) as f64).sqrt();
    if !scale0.is_finite() || scale0 <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: sample has zero variance"
        )));
    }
    Ok(parts.residuals.iter().map(|&r| r / scale0).collect())
}

/// Map left-tail CDF, right-tail SF, and symmetric absolute-value SF to an exact p-value.
#[inline]
pub(crate) fn symmetric_p_value(cdf: f64, sf: f64, sf_abs: f64, alt: Alternative) -> f64 {
    match alt {
        Alternative::TwoSided => (2.0 * sf_abs).clamp(0.0, 1.0),
        Alternative::Less => cdf.clamp(0.0, 1.0),
        Alternative::Greater => sf.clamp(0.0, 1.0),
    }
}

/// Packed order-preserving 64-bit sort key and original index for cache-friendly sorting
/// and pass-skipping LSD radix sort.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RadixKeyIdx {
    key: u64,
    idx: u32,
}

/// Reusable thread-local scratch buffers for medium/large 64-bit LSD radix sorts
/// (eliminating steady-state heap allocations inside hot `rank_data_into` / `sorted_finite` loops).
struct RadixScratch {
    pairs_a: Vec<RadixKeyIdx>,
    pairs_b: Vec<RadixKeyIdx>,
    keys_a: Vec<u64>,
    keys_b: Vec<u64>,
    hist11: Vec<[u32; 2048]>,
}

impl RadixScratch {
    fn new() -> Self {
        Self {
            pairs_a: Vec::new(),
            pairs_b: Vec::new(),
            keys_a: Vec::new(),
            keys_b: Vec::new(),
            hist11: Vec::new(),
        }
    }

    fn prepare_hist11(&mut self) {
        if self.hist11.len() < 6 {
            self.hist11.resize(6, [0_u32; 2048]);
        } else {
            for h in &mut self.hist11[..6] {
                h.fill(0);
            }
        }
    }
}

/// Cap on retained thread-local scratch length so one-off huge inputs do not pin large memory.
const RADIX_SCRATCH_RETAIN_CAP: usize = 65_536;

thread_local! {
    static RADIX_SCRATCH: RefCell<RadixScratch> = RefCell::new(RadixScratch::new());
}

/// Branchless bijection from finite `f64` to order-preserving `u64` matching `f64::total_cmp`
/// (distinguishing `-0.0 < +0.0`).
#[inline(always)]
fn f64_to_sortable_u64_total(v: f64) -> u64 {
    let bits = v.to_bits();
    let sign_mask = ((bits as i64) >> 63) as u64;
    bits ^ (sign_mask | 0x8000_0000_0000_0000)
}

/// Exact inverse of [`f64_to_sortable_u64_total`] on all finite `f64` values (preserving `-0.0`).
#[inline(always)]
fn sortable_u64_to_f64_total(k: u64) -> f64 {
    let sign_mask = (((k ^ 0x8000_0000_0000_0000) as i64) >> 63) as u64;
    f64::from_bits(k ^ (sign_mask | 0x8000_0000_0000_0000))
}

/// Branchless order-preserving `u64` key matching `cmp_zero_canon` (`-0.0 == +0.0`).
#[inline(always)]
fn f64_to_sortable_u64_canon_zero(v: f64) -> u64 {
    let bits = (v + 0.0).to_bits();
    let sign_mask = ((bits as i64) >> 63) as u64;
    bits ^ (sign_mask | 0x8000_0000_0000_0000)
}

/// 8-bit pass-skipping LSD radix sort on `src` (length `128 < n < 2048`), using `dst` as scratch.
/// Returns `true` if final sorted output resides in `dst` (`false` if in `src`).
fn radix_sort_pairs_8bit(src: &mut [RadixKeyIdx], dst: &mut [RadixKeyIdx], or_diff: u64) -> bool {
    let mut hists = [[0_u32; 256]; 8];
    let mut active_mask = 0_u8;
    for pass in 0..8 {
        if ((or_diff >> (pass * 8)) & 0xFF) != 0 {
            active_mask |= 1_u8 << pass;
        }
    }
    if active_mask == 0 {
        return false;
    }

    for &entry in src.iter() {
        let k = entry.key;
        hists[0][(k & 0xFF) as usize] += 1;
        hists[1][((k >> 8) & 0xFF) as usize] += 1;
        hists[2][((k >> 16) & 0xFF) as usize] += 1;
        hists[3][((k >> 24) & 0xFF) as usize] += 1;
        hists[4][((k >> 32) & 0xFF) as usize] += 1;
        hists[5][((k >> 40) & 0xFF) as usize] += 1;
        hists[6][((k >> 48) & 0xFF) as usize] += 1;
        hists[7][((k >> 56) & 0xFF) as usize] += 1;
    }

    let mut in_dst = false;
    for (pass, hist) in hists.iter().enumerate() {
        if (active_mask & (1_u8 << pass)) == 0 {
            continue;
        }
        let shift = pass * 8;
        let mut offsets = [0_u32; 256];
        let mut acc = 0_u32;
        for (&cnt, off) in hist.iter().zip(offsets.iter_mut()) {
            *off = acc;
            acc += cnt;
        }
        if !in_dst {
            for &entry in src.iter() {
                let b = ((entry.key >> shift) & 0xFF) as usize;
                let pos = offsets[b] as usize;
                offsets[b] += 1;
                dst[pos] = entry;
            }
        } else {
            for &entry in dst.iter() {
                let b = ((entry.key >> shift) & 0xFF) as usize;
                let pos = offsets[b] as usize;
                offsets[b] += 1;
                src[pos] = entry;
            }
        }
        in_dst = !in_dst;
    }
    in_dst
}

/// 11-bit 6-pass pass-skipping LSD radix sort on `src` (length `n >= 2048`), using `dst` and
/// caller-provided `hists` (`6 x 2048`, zeroed). Returns `true` if final output is in `dst`.
fn radix_sort_pairs_11bit(
    src: &mut [RadixKeyIdx],
    dst: &mut [RadixKeyIdx],
    hists: &mut [[u32; 2048]],
    or_diff: u64,
) -> bool {
    const SHIFTS: [usize; 6] = [0, 11, 22, 33, 44, 55];
    const MASKS: [u64; 6] = [0x7FF, 0x7FF, 0x7FF, 0x7FF, 0x7FF, 0x1FF];
    const BINS: [usize; 6] = [2048, 2048, 2048, 2048, 2048, 512];

    let mut active_mask = 0_u8;
    for pass in 0..6 {
        if ((or_diff >> SHIFTS[pass]) & MASKS[pass]) != 0 {
            active_mask |= 1_u8 << pass;
        }
    }
    if active_mask == 0 {
        return false;
    }

    for &entry in src.iter() {
        let k = entry.key;
        hists[0][(k & 0x7FF) as usize] += 1;
        hists[1][((k >> 11) & 0x7FF) as usize] += 1;
        hists[2][((k >> 22) & 0x7FF) as usize] += 1;
        hists[3][((k >> 33) & 0x7FF) as usize] += 1;
        hists[4][((k >> 44) & 0x7FF) as usize] += 1;
        hists[5][((k >> 55) & 0x1FF) as usize] += 1;
    }

    let mut in_dst = false;
    for pass in 0..6 {
        if (active_mask & (1_u8 << pass)) == 0 {
            continue;
        }
        let shift = SHIFTS[pass];
        let mask = MASKS[pass];
        let n_bins = BINS[pass];
        let hist = &mut hists[pass][..n_bins];
        let mut acc = 0_u32;
        for slot in hist.iter_mut() {
            let cnt = *slot;
            *slot = acc;
            acc += cnt;
        }
        if !in_dst {
            for &entry in src.iter() {
                let b = ((entry.key >> shift) & mask) as usize;
                let pos = hist[b] as usize;
                hist[b] = (pos as u32) + 1;
                dst[pos] = entry;
            }
        } else {
            for &entry in dst.iter() {
                let b = ((entry.key >> shift) & mask) as usize;
                let pos = hist[b] as usize;
                hist[b] = (pos as u32) + 1;
                src[pos] = entry;
            }
        }
        in_dst = !in_dst;
    }
    in_dst
}

/// 11-bit 6-pass pass-skipping LSD radix sort on raw `u64` keys (`n >= 1536`).
fn radix_sort_u64_11bit(
    src: &mut [u64],
    dst: &mut [u64],
    hists: &mut [[u32; 2048]],
    or_diff: u64,
) -> bool {
    const SHIFTS: [usize; 6] = [0, 11, 22, 33, 44, 55];
    const MASKS: [u64; 6] = [0x7FF, 0x7FF, 0x7FF, 0x7FF, 0x7FF, 0x1FF];
    const BINS: [usize; 6] = [2048, 2048, 2048, 2048, 2048, 512];

    let mut active_mask = 0_u8;
    for pass in 0..6 {
        if ((or_diff >> SHIFTS[pass]) & MASKS[pass]) != 0 {
            active_mask |= 1_u8 << pass;
        }
    }
    if active_mask == 0 {
        return false;
    }

    for &k in src.iter() {
        hists[0][(k & 0x7FF) as usize] += 1;
        hists[1][((k >> 11) & 0x7FF) as usize] += 1;
        hists[2][((k >> 22) & 0x7FF) as usize] += 1;
        hists[3][((k >> 33) & 0x7FF) as usize] += 1;
        hists[4][((k >> 44) & 0x7FF) as usize] += 1;
        hists[5][((k >> 55) & 0x1FF) as usize] += 1;
    }

    let mut in_dst = false;
    for pass in 0..6 {
        if (active_mask & (1_u8 << pass)) == 0 {
            continue;
        }
        let shift = SHIFTS[pass];
        let mask = MASKS[pass];
        let n_bins = BINS[pass];
        let hist = &mut hists[pass][..n_bins];
        let mut acc = 0_u32;
        for slot in hist.iter_mut() {
            let cnt = *slot;
            *slot = acc;
            acc += cnt;
        }
        if !in_dst {
            for &k in src.iter() {
                let b = ((k >> shift) & mask) as usize;
                let pos = hist[b] as usize;
                hist[b] = (pos as u32) + 1;
                dst[pos] = k;
            }
        } else {
            for &k in dst.iter() {
                let b = ((k >> shift) & mask) as usize;
                let pos = hist[b] as usize;
                hist[b] = (pos as u32) + 1;
                src[pos] = k;
            }
        }
        in_dst = !in_dst;
    }
    in_dst
}

/// Sort an already-validated finite slice `vals` ascending in place matching `f64::total_cmp`
/// bit-for-bit across all size regimes (`<= 16`, `17..=128`, `129..1536`, `>= 1536`).
pub(crate) fn sort_f64_total_in_place(vals: &mut [f64]) {
    let n = vals.len();
    if n <= 1 {
        return;
    }

    let k0 = f64_to_sortable_u64_total(vals[0]);
    if n <= 16 {
        let mut keys = [0_u64; 16];
        let mut or_diff = 0_u64;
        for (slot, &v) in keys[..n].iter_mut().zip(vals.iter()) {
            let k = f64_to_sortable_u64_total(v);
            or_diff |= k ^ k0;
            *slot = k;
        }
        if or_diff == 0 {
            return;
        }
        keys[..n].sort_unstable();
        for (slot, &k) in vals.iter_mut().zip(keys[..n].iter()) {
            *slot = sortable_u64_to_f64_total(k);
        }
        return;
    }

    if n <= 128 {
        let mut keys = [0_u64; 128];
        let mut or_diff = 0_u64;
        for (slot, &v) in keys[..n].iter_mut().zip(vals.iter()) {
            let k = f64_to_sortable_u64_total(v);
            or_diff |= k ^ k0;
            *slot = k;
        }
        if or_diff == 0 {
            return;
        }
        keys[..n].sort_unstable();
        for (slot, &k) in vals.iter_mut().zip(keys[..n].iter()) {
            *slot = sortable_u64_to_f64_total(k);
        }
        return;
    }

    if n > (u32::MAX as usize) {
        vals.sort_unstable_by(f64::total_cmp);
        return;
    }

    let mut run_radix = |scratch: &mut RadixScratch| {
        scratch.keys_a.clear();
        scratch.keys_a.reserve(n);
        let mut or_diff = 0_u64;
        for &v in vals.iter() {
            let k = f64_to_sortable_u64_total(v);
            or_diff |= k ^ k0;
            scratch.keys_a.push(k);
        }
        if or_diff == 0 {
            return;
        }
        if n < 1536 {
            scratch.keys_a[..n].sort_unstable();
            for (slot, &k) in vals.iter_mut().zip(scratch.keys_a[..n].iter()) {
                *slot = sortable_u64_to_f64_total(k);
            }
            return;
        }
        scratch.keys_b.resize(n, 0_u64);
        scratch.prepare_hist11();
        let in_dst = radix_sort_u64_11bit(
            &mut scratch.keys_a[..n],
            &mut scratch.keys_b[..n],
            &mut scratch.hist11[..6],
            or_diff,
        );
        let sorted_keys = if in_dst {
            &scratch.keys_b[..n]
        } else {
            &scratch.keys_a[..n]
        };
        for (slot, &k) in vals.iter_mut().zip(sorted_keys.iter()) {
            *slot = sortable_u64_to_f64_total(k);
        }
        if n > RADIX_SCRATCH_RETAIN_CAP {
            scratch.keys_a = Vec::new();
            scratch.keys_b = Vec::new();
        }
    };

    let used_tls = RADIX_SCRATCH
        .try_with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                run_radix(&mut scratch);
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
    if !used_tls {
        let mut scratch = RadixScratch::new();
        run_radix(&mut scratch);
    }
}

/// Clone and sort a validated non-empty finite slice ascending using `f64::total_cmp` order
/// accelerated by 3-regime 64-bit pass-skipping LSD radix sort.
pub(crate) fn sorted_finite(name: &str, x: &[f64]) -> SoResult<Vec<f64>> {
    validate_non_empty_finite(name, x)?;
    let n = x.len();
    if n <= 128 {
        let mut s = x.to_vec();
        sort_f64_total_in_place(&mut s);
        return Ok(s);
    }
    if n > (u32::MAX as usize) {
        let mut s = x.to_vec();
        s.sort_unstable_by(f64::total_cmp);
        return Ok(s);
    }
    let k0 = f64_to_sortable_u64_total(x[0]);
    let mut out = Vec::with_capacity(n);
    let mut run_sort = |scratch: &mut RadixScratch| {
        scratch.keys_a.clear();
        scratch.keys_a.reserve(n);
        let mut or_diff = 0_u64;
        for &v in x {
            let k = f64_to_sortable_u64_total(v);
            or_diff |= k ^ k0;
            scratch.keys_a.push(k);
        }
        if or_diff == 0 {
            out.resize(n, x[0]);
            return;
        }
        if n < 1536 {
            scratch.keys_a[..n].sort_unstable();
            out.extend(
                scratch.keys_a[..n]
                    .iter()
                    .map(|&k| sortable_u64_to_f64_total(k)),
            );
            return;
        }
        scratch.keys_b.resize(n, 0_u64);
        scratch.prepare_hist11();
        let in_dst = radix_sort_u64_11bit(
            &mut scratch.keys_a[..n],
            &mut scratch.keys_b[..n],
            &mut scratch.hist11[..6],
            or_diff,
        );
        let sorted_keys = if in_dst {
            &scratch.keys_b[..n]
        } else {
            &scratch.keys_a[..n]
        };
        out.extend(sorted_keys.iter().map(|&k| sortable_u64_to_f64_total(k)));
        if n > RADIX_SCRATCH_RETAIN_CAP {
            scratch.keys_a = Vec::new();
            scratch.keys_b = Vec::new();
        }
    };
    let used_tls = RADIX_SCRATCH
        .try_with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                run_sort(&mut scratch);
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
    if !used_tls {
        let mut scratch = RadixScratch::new();
        run_sort(&mut scratch);
    }
    Ok(out)
}

/// Accurate arithmetic mean on an already-validated non-empty finite slice using exact-fallback
/// summation and Knuth `TwoSum` residual refinement.
#[inline]
pub(crate) fn mean_unchecked(x: &[f64]) -> f64 {
    match accurate_mean(x) {
        Ok(mu) => mu,
        Err(_) => NeumaierSum::from_slice(x).sum() / (x.len() as f64),
    }
}

/// Exact power-of-two factor $2^{-512}$ used to pre-scale near-`f64::MAX` slices
/// without mantissa rounding.
const POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);

/// Exact power-of-two factor $2^{+512}$ inverse to [`POW2_NEG_512`].
const POW2_POS_512: f64 = f64::from_bits(((1023 + 512) as u64) << 52);

pub(crate) use so_linalg::exact_pow2_scale as exact_pow2_scale_stats;

/// Decompose `1 / s` for an exact power-of-two `s = 2^e` into `(inv_hi, inv_lo)`
/// such that `(d * inv_hi) * inv_lo == d / s` to 0 ULP across all normal and
/// subnormal scales (`2^-1074 ..= 2^1022`) without `1.0 / s` overflow.
#[inline(always)]
fn pow2_inv_pair(s: f64) -> (f64, f64) {
    if s >= f64::MIN_POSITIVE {
        (1.0 / s, 1.0)
    } else {
        (POW2_POS_512, 1.0 / (s * POW2_POS_512))
    }
}

/// Fused 8-lane Block-256 Pass 1 computing `(plain_sum, min_x, max_x)` on a non-empty slice.
///
/// Any `NaN` or `±Inf` poisons `plain_sum` so `plain_sum.is_finite()` guarantees all entries
/// are finite with zero per-element finiteness branches.
#[inline(always)]
fn pass1_sum_min_max_inner(x: &[f64]) -> (f64, f64, f64) {
    let first = x[0];
    let (chunks, rem) = x.as_chunks::<8>();
    let mut os = [0.0_f64; 8];
    let mut mn = [first; 8];
    let mut mx = [first; 8];

    for block in chunks.chunks(32) {
        let mut bs = [0.0_f64; 8];
        for c in block {
            for l in 0..8 {
                let v = c[l];
                bs[l] += v;
                if v < mn[l] {
                    mn[l] = v;
                }
                if v > mx[l] {
                    mx[l] = v;
                }
            }
        }
        for (o, b) in os.iter_mut().zip(bs) {
            *o += b;
        }
    }

    let mut min_x = first;
    let mut max_x = first;
    for &v in &mn {
        if v < min_x {
            min_x = v;
        }
    }
    for &v in &mx {
        if v > max_x {
            max_x = v;
        }
    }

    let mut s_rem = 0.0_f64;
    for &v in rem {
        s_rem += v;
        if v < min_x {
            min_x = v;
        }
        if v > max_x {
            max_x = v;
        }
    }

    let plain_sum =
        ((os[0] + os[1]) + (os[2] + os[3])) + ((os[4] + os[5]) + (os[6] + os[7])) + s_rem;
    (plain_sum, min_x, max_x)
}

#[inline]
fn pass1_sum_min_max(x: &[f64]) -> (f64, f64, f64) {
    with_fma(
        #[inline(always)]
        || pass1_sum_min_max_inner(x),
    )
}

/// 8-lane Block-256 Pass 2 computing `(sum(v - center), sum((v - center)^2))`.
#[inline(always)]
fn pass2_s1_s2_direct_inner(x: &[f64], center: f64) -> (f64, f64) {
    let (chunks, rem) = x.as_chunks::<8>();
    let mut os1 = [0.0_f64; 8];
    let mut os2 = [0.0_f64; 8];

    for block in chunks.chunks(32) {
        let mut bs1 = [0.0_f64; 8];
        let mut bs2 = [0.0_f64; 8];
        for c in block {
            for l in 0..8 {
                let d = c[l] - center;
                bs1[l] += d;
                bs2[l] += d * d;
            }
        }
        for (o1, b1) in os1.iter_mut().zip(bs1) {
            *o1 += b1;
        }
        for (o2, b2) in os2.iter_mut().zip(bs2) {
            *o2 += b2;
        }
    }

    let mut s1_rem = 0.0_f64;
    let mut s2_rem = 0.0_f64;
    for &v in rem {
        let d = v - center;
        s1_rem += d;
        s2_rem += d * d;
    }

    let s1 =
        ((os1[0] + os1[1]) + (os1[2] + os1[3])) + ((os1[4] + os1[5]) + (os1[6] + os1[7])) + s1_rem;
    let s2 =
        ((os2[0] + os2[1]) + (os2[2] + os2[3])) + ((os2[4] + os2[5]) + (os2[6] + os2[7])) + s2_rem;
    (s1, s2)
}

/// 8-lane Block-256 Pass 2 computing `(sum((v - anchor) - m_y), sum(((v - anchor) - m_y)^2))`
/// when `anchor != 0.0` (Sterbenz-exact shift).
#[inline(always)]
fn pass2_s1_s2_anchored_inner(x: &[f64], anchor: f64, m_y: f64) -> (f64, f64) {
    let (chunks, rem) = x.as_chunks::<8>();
    let mut os1 = [0.0_f64; 8];
    let mut os2 = [0.0_f64; 8];

    for block in chunks.chunks(32) {
        let mut bs1 = [0.0_f64; 8];
        let mut bs2 = [0.0_f64; 8];
        for c in block {
            for l in 0..8 {
                let d = (c[l] - anchor) - m_y;
                bs1[l] += d;
                bs2[l] += d * d;
            }
        }
        for (o1, b1) in os1.iter_mut().zip(bs1) {
            *o1 += b1;
        }
        for (o2, b2) in os2.iter_mut().zip(bs2) {
            *o2 += b2;
        }
    }

    let mut s1_rem = 0.0_f64;
    let mut s2_rem = 0.0_f64;
    for &v in rem {
        let d = (v - anchor) - m_y;
        s1_rem += d;
        s2_rem += d * d;
    }

    let s1 =
        ((os1[0] + os1[1]) + (os1[2] + os1[3])) + ((os1[4] + os1[5]) + (os1[6] + os1[7])) + s1_rem;
    let s2 =
        ((os2[0] + os2[1]) + (os2[2] + os2[3])) + ((os2[4] + os2[5]) + (os2[6] + os2[7])) + s2_rem;
    (s1, s2)
}

/// Equilibration parameters `(prescale, sterbenz_anchor, shifted_mean, pow2_scale)` for
/// scale- and shift-invariant central moment computations on a validated non-empty finite slice.
///
/// Returns `None` if the slice is constant (`min == max`) or has zero centered deviation.
pub(crate) fn equilibrated_center(x: &[f64]) -> Option<(f64, f64, f64, f64)> {
    let mut min_x = x[0];
    let mut max_x = x[0];
    let mut max_abs = x[0].abs();
    for &v in &x[1..] {
        if v < min_x {
            min_x = v;
        }
        if v > max_x {
            max_x = v;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if min_x == max_x {
        return None;
    }

    let px = if max_abs > 1.0e300 { POW2_NEG_512 } else { 1.0 };
    let min_s = min_x * px;
    let max_s = max_x * px;
    let anchor = sterbenz_anchor(min_s, max_s);

    let mu_t = if px == 1.0 && anchor == 0.0 {
        mean_unchecked(x)
    } else {
        let nf = x.len() as f64;
        let mut sum = NeumaierSum::new();
        for &v in x {
            sum.add(v * px - anchor);
        }
        let mu0 = sum.sum() / nf;
        let mut resid = NeumaierSum::new();
        for &v in x {
            resid.add((v * px - anchor) - mu0);
        }
        mu0 + resid.sum() / nf
    };

    let mut max_d = 0.0_f64;
    for &v in x {
        let d = ((v * px - anchor) - mu_t).abs();
        if d > max_d {
            max_d = d;
        }
    }
    if max_d == 0.0 || !max_d.is_finite() {
        return None;
    }
    let scale = exact_pow2_scale_stats(max_d);
    Some((px, anchor, mu_t, scale))
}

/// Power-of-two equilibrated fallback for `(mean, sum_sq_dev)` on extreme-scale or heavy-offset
/// validated non-empty finite slices.
#[cold]
#[inline(never)]
fn mean_and_sse_equilibrated(x: &[f64]) -> (f64, f64) {
    let Some((px, anchor, mu_t, s)) = equilibrated_center(x) else {
        return (x[0], 0.0);
    };
    let mu = if px == 1.0 {
        anchor + mu_t
    } else if anchor != 0.0 {
        (anchor + mu_t) * POW2_POS_512
    } else {
        mean_unchecked(x)
    };
    let (inv_hi, inv_lo) = pow2_inv_pair(s);
    let mut s2 = NeumaierSum::new();
    let mut s1 = NeumaierSum::new();
    if inv_lo == 1.0 {
        for &v in x {
            let u = ((v * px - anchor) - mu_t) * inv_hi;
            s2.add(u * u);
            s1.add(u);
        }
    } else {
        for &v in x {
            let u = (((v * px - anchor) - mu_t) * inv_hi) * inv_lo;
            s2.add(u * u);
            s1.add(u);
        }
    }
    let c = s1.sum();
    let sse_scaled = (s2.sum() - (c * c) / (x.len() as f64)).max(0.0);
    let sse_prescaled = (sse_scaled * s) * s;
    let sse = if px == 1.0 {
        sse_prescaled
    } else {
        (sse_prescaled * POW2_POS_512) * POW2_POS_512
    };
    (mu, sse)
}

#[inline]
fn mean_and_sse_from_pass1(x: &[f64], plain_sum: f64, min_x: f64, max_x: f64) -> (f64, f64) {
    if min_x == max_x {
        return (x[0], 0.0);
    }
    let max_abs = min_x.abs().max(max_x.abs());
    let span = max_x - min_x;
    if max_abs <= 1.0e140_f64 && span >= 1.0e-140_f64 && max_abs <= 1.0e4_f64 * span {
        let nf = x.len() as f64;
        let m0 = plain_sum / nf;
        let anchor = sterbenz_anchor(min_x, max_x);
        let (s1, s2, mu_fast) = if anchor == 0.0 {
            let (s1, s2) = with_fma(
                #[inline(always)]
                || pass2_s1_s2_direct_inner(x, m0),
            );
            (s1, s2, m0 + s1 / nf)
        } else {
            let m_y = m0 - anchor;
            let (s1, s2) = with_fma(
                #[inline(always)]
                || pass2_s1_s2_anchored_inner(x, anchor, m_y),
            );
            (s1, s2, anchor + (m_y + s1 / nf))
        };
        let sse = (s2 - (s1 * s1) / nf).max(0.0);
        let mu = if mu_fast.abs() <= 1024.0_f64 * f64::EPSILON * max_abs {
            mean_unchecked(x)
        } else {
            mu_fast
        };
        (mu, sse)
    } else {
        mean_and_sse_equilibrated(x)
    }
}

/// Two-pass compensated `(mean, sum_sq_dev)` on a validated non-empty finite slice,
/// using an 8-lane Block-256 SIMD fast path on ordinary scales and falling back to
/// power-of-two equilibration on extreme scales (`1e±160`..`1e±308`, subnormals) or heavy offsets.
#[inline]
pub(crate) fn mean_and_sse(x: &[f64]) -> (f64, f64) {
    let (plain_sum, min_x, max_x) = pass1_sum_min_max(x);
    if plain_sum.is_finite() {
        mean_and_sse_from_pass1(x, plain_sum, min_x, max_x)
    } else {
        mean_and_sse_equilibrated(x)
    }
}

/// Validate `x.len() >= min_len` and finiteness (fused into Pass 1 on ordinary finite data),
/// returning `(mean, sum_sq_dev)`.
#[inline]
pub(crate) fn mean_and_sse_validated(
    context: &str,
    name: &str,
    x: &[f64],
    min_len: usize,
) -> SoResult<(f64, f64)> {
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    if x.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let (plain_sum, min_x, max_x) = pass1_sum_min_max(x);
    if !plain_sum.is_finite() {
        validate_finite_slice(name, x)?;
        return Ok(mean_and_sse_equilibrated(x));
    }
    Ok(mean_and_sse_from_pass1(x, plain_sum, min_x, max_x))
}

/// Power-of-two equilibrated fallback for sample variance on validated slices (`x.len() > ddof`).
#[cold]
#[inline(never)]
fn variance_equilibrated(x: &[f64], ddof: usize) -> f64 {
    let Some((px, anchor, mu_t, s)) = equilibrated_center(x) else {
        return 0.0;
    };
    let (inv_hi, inv_lo) = pow2_inv_pair(s);
    let mut s2 = NeumaierSum::new();
    let mut s1 = NeumaierSum::new();
    if inv_lo == 1.0 {
        for &v in x {
            let u = ((v * px - anchor) - mu_t) * inv_hi;
            s2.add(u * u);
            s1.add(u);
        }
    } else {
        for &v in x {
            let u = (((v * px - anchor) - mu_t) * inv_hi) * inv_lo;
            s2.add(u * u);
            s1.add(u);
        }
    }
    let c = s1.sum();
    let sse_scaled = (s2.sum() - (c * c) / (x.len() as f64)).max(0.0);
    let var_prescaled = ((sse_scaled / ((x.len() - ddof) as f64)) * s) * s;
    if px == 1.0 {
        var_prescaled
    } else {
        (var_prescaled * POW2_POS_512) * POW2_POS_512
    }
}

#[inline]
fn variance_from_pass1(x: &[f64], ddof: usize, plain_sum: f64, min_x: f64, max_x: f64) -> f64 {
    if min_x == max_x {
        return 0.0;
    }
    let max_abs = min_x.abs().max(max_x.abs());
    let span = max_x - min_x;
    if max_abs <= 1.0e140_f64 && span >= 1.0e-140_f64 && max_abs <= 1.0e4_f64 * span {
        let nf = x.len() as f64;
        let m0 = plain_sum / nf;
        let anchor = sterbenz_anchor(min_x, max_x);
        let (s1, s2) = if anchor == 0.0 {
            with_fma(
                #[inline(always)]
                || pass2_s1_s2_direct_inner(x, m0),
            )
        } else {
            let m_y = m0 - anchor;
            with_fma(
                #[inline(always)]
                || pass2_s1_s2_anchored_inner(x, anchor, m_y),
            )
        };
        let sse = (s2 - (s1 * s1) / nf).max(0.0);
        sse / ((x.len() - ddof) as f64)
    } else {
        variance_equilibrated(x, ddof)
    }
}

#[inline]
fn variance_validated(context: &str, name: &str, x: &[f64], ddof: usize) -> SoResult<f64> {
    let min_len = ddof.saturating_add(1);
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    let (plain_sum, min_x, max_x) = pass1_sum_min_max(x);
    if !plain_sum.is_finite() {
        validate_finite_slice(name, x)?;
        return Ok(variance_equilibrated(x, ddof));
    }
    Ok(variance_from_pass1(x, ddof, plain_sum, min_x, max_x))
}

/// Overflow-safe linear interpolation between `lo <= hi` at weight `gamma in [0, 1]`.
///
/// Splits opposite-sign endpoints into `(1 - gamma) * lo + gamma * hi` so `hi - lo`
/// never overflows `f64::MAX` (e.g. on `[-1.5e308, +1.5e308]`) and `gamma == 0.0` never
/// evaluates `0.0 * Inf = NaN`.
#[inline]
fn lerp_sorted_pair(lo: f64, hi: f64, gamma: f64) -> f64 {
    if lo == hi || gamma <= 0.0 {
        lo
    } else if gamma >= 1.0 {
        hi
    } else if (lo < 0.0) != (hi < 0.0) {
        (1.0 - gamma) * lo + gamma * hi
    } else {
        lo + gamma * (hi - lo)
    }
}

/// Resolve the `(i_lo, i_hi, gamma)` bracket indices (`0 <= i_lo <= i_hi < n`) and
/// interpolation weight `gamma in [0.0, 1.0]` for Hyndman–Fan `method` on a length-`n` slice.
#[inline]
fn quantile_bracket(n: usize, q: f64, method: QuantileMethod) -> (usize, usize, f64) {
    if n == 1 || q <= 0.0 {
        return (0, 0, 0.0);
    }
    if q >= 1.0 {
        return (n - 1, n - 1, 0.0);
    }
    let nf = n as f64;

    match method {
        QuantileMethod::R1 => {
            let h = nf * q;
            let j = h.floor();
            let fuzz = 4.0 * f64::EPSILON * h.max(1.0);
            let idx_1based = if (h - j).abs() <= fuzz {
                j as usize
            } else {
                (j as usize) + 1
            };
            let idx = idx_1based.clamp(1, n) - 1;
            (idx, idx, 0.0)
        }
        QuantileMethod::R2 => {
            let h = nf * q;
            let j = h.floor();
            let fuzz = 4.0 * f64::EPSILON * h.max(1.0);
            if (h - j).abs() <= fuzz {
                let ju = j as usize;
                if ju == 0 {
                    (0, 0, 0.0)
                } else if ju >= n {
                    (n - 1, n - 1, 0.0)
                } else {
                    (ju - 1, ju, 0.5)
                }
            } else {
                let idx = ((j as usize) + 1).clamp(1, n) - 1;
                (idx, idx, 0.0)
            }
        }
        QuantileMethod::R3 => {
            let idx = ((nf * q).round_ties_even().clamp(1.0, nf) as usize) - 1;
            (idx, idx, 0.0)
        }
        QuantileMethod::R4
        | QuantileMethod::R5
        | QuantileMethod::R6
        | QuantileMethod::R7
        | QuantileMethod::R8
        | QuantileMethod::R9 => {
            let (a, b) = match method {
                QuantileMethod::R4 => (0.0, 1.0),
                QuantileMethod::R5 => (0.5, 0.5),
                QuantileMethod::R6 => (0.0, 0.0),
                QuantileMethod::R7 => (1.0, 1.0),
                QuantileMethod::R8 => (1.0 / 3.0, 1.0 / 3.0),
                QuantileMethod::R9 => (0.375, 0.375),
                QuantileMethod::R1 | QuantileMethod::R2 | QuantileMethod::R3 => (1.0, 1.0),
            };
            let h = ((nf + 1.0 - a - b) * q + a).clamp(1.0, nf);
            let j = (h.floor() as usize).clamp(1, n);
            let gamma = h - (j as f64);
            (j - 1, j.min(n - 1), gamma)
        }
    }
}

/// Evaluate a Hyndman–Fan quantile on an already-validated, ascending-sorted non-empty slice.
#[inline]
pub(crate) fn quantile_sorted_unchecked(sorted: &[f64], q: f64, method: QuantileMethod) -> f64 {
    let (i_lo, i_hi, gamma) = quantile_bracket(sorted.len(), q, method);
    lerp_sorted_pair(sorted[i_lo], sorted[i_hi], gamma)
}

#[cold]
#[inline(never)]
fn err_quantile_empty() -> SoError {
    SoError::InsufficientObservations {
        context: "quantile_sorted".to_owned(),
        required: 1,
        actual: 0,
    }
}

#[cold]
#[inline(never)]
fn err_quantile_q(q: f64) -> SoError {
    if !q.is_finite() {
        SoError::NonFiniteInput {
            name: "q".to_owned(),
            index: 0,
        }
    } else {
        SoError::InvalidInput(format!("q must lie in [0, 1], got {q}"))
    }
}

#[cold]
#[inline(never)]
fn err_quantile_endpoints(first: f64, last: f64, n: usize) -> SoError {
    if !first.is_finite() {
        SoError::NonFiniteInput {
            name: "sorted".to_owned(),
            index: 0,
        }
    } else if !last.is_finite() {
        SoError::NonFiniteInput {
            name: "sorted".to_owned(),
            index: n - 1,
        }
    } else {
        SoError::InvalidInput(format!(
            "quantile_sorted: input slice is not sorted ascending (sorted[0]={first} > sorted[{}]={last})",
            n - 1
        ))
    }
}

#[cold]
#[inline(never)]
fn err_quantile_bracket(
    first: f64,
    last: f64,
    i_lo: usize,
    i_hi: usize,
    lo: f64,
    hi: f64,
) -> SoError {
    if !lo.is_finite() {
        SoError::NonFiniteInput {
            name: "sorted".to_owned(),
            index: i_lo,
        }
    } else if !hi.is_finite() {
        SoError::NonFiniteInput {
            name: "sorted".to_owned(),
            index: i_hi,
        }
    } else {
        SoError::InvalidInput(format!(
            "quantile_sorted: input slice violates ascending order at bracket [{i_lo}, {i_hi}] ({lo}, {hi}) vs endpoints [{first}, {last}]"
        ))
    }
}

/// Evaluate a Hyndman–Fan (1996) sample quantile (`R1`–`R9`) on an already-sorted non-empty
/// slice in $O(1)$ time with zero heap allocations.
///
/// Validates `sorted` is non-empty, `q in [0, 1]`, finite ordered endpoints
/// (`sorted[0] <= sorted[n - 1]`), and finite ordered local interpolation bracket
/// (`sorted[0] <= sorted[i_lo] <= sorted[i_hi] <= sorted[n - 1]`) without scanning the full
/// slice. Callers remain responsible for passing a globally ascending-sorted slice.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `sorted` is empty,
/// [`SoError::NonFiniteInput`] if `q` or any accessed endpoint/bracket entry is non-finite, or
/// [`SoError::InvalidInput`] if `q` lies outside `[0, 1]` or accessed entries violate ascending
/// order.
#[inline]
pub fn quantile_sorted(sorted: &[f64], q: f64, method: QuantileMethod) -> SoResult<f64> {
    let n = sorted.len();
    if n == 0 {
        return Err(err_quantile_empty());
    }
    if !(0.0..=1.0).contains(&q) {
        return Err(err_quantile_q(q));
    }

    let first = sorted[0];
    let last = sorted[n - 1];
    if !(first.is_finite() && last.is_finite() && first <= last) {
        return Err(err_quantile_endpoints(first, last, n));
    }

    let (i_lo, i_hi, gamma) = quantile_bracket(n, q, method);
    let lo = sorted[i_lo];
    let hi = sorted[i_hi];
    if !(lo.is_finite() && hi.is_finite() && lo <= hi && lo >= first && hi <= last) {
        return Err(err_quantile_bracket(first, last, i_lo, i_hi, lo, hi));
    }
    Ok(lerp_sorted_pair(lo, hi, gamma))
}

/// Compute 1-based average ranks and tie sum $\sum (t_k^3 - t_k)$ on a validated finite slice.
pub(crate) fn rank_average_and_tie_sum(x: &[f64]) -> (Vec<f64>, f64) {
    let n = x.len();
    let mut order = vec![0usize; n];
    let _ = sort_order_canon_zero_into(x, true, &mut order);

    let mut ranks = vec![0.0_f64; n];
    let mut tie_sum = 0.0_f64;
    let mut start = 0usize;
    while start < n {
        let val = x[order[start]];
        let mut end = start + 1;
        while end < n && x[order[end]] == val {
            end += 1;
        }
        let count = (end - start) as f64;
        if end - start > 1 {
            tie_sum += count * count * count - count;
        }
        let avg_rank = 0.5 * ((start + 1) as f64 + (end as f64));
        for &idx in &order[start..end] {
            ranks[idx] = avg_rank;
        }
        start = end;
    }
    (ranks, tie_sum)
}

/// Compensated arithmetic mean $\bar{x} = \frac{1}{n}\sum_{i=1}^n x_i$.
///
/// Uses two-pass Neumaier compensation to prevent catastrophic cancellation on
/// large-offset inputs.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is `NaN` or infinite.
pub fn mean(x: &[f64]) -> SoResult<f64> {
    validate_non_empty_finite("x", x)?;
    Ok(mean_unchecked(x))
}

/// Composable unweighted sample mean [`Estimate`] aligned to `rows`.
///
/// Computes the sample mean $\hat{M} = m^{-1}\sum_{i \in S} y_i$ on the $m = \text{rows.len()}$
/// selected units and emits signed contributions $c_i = (y_i - \hat{M}) / m$ in `rows` order.
/// When `rows` selects a subgroup of a larger root sample, the random subgroup denominator is
/// automatically reflected by dividing by $m$ (never by the root sample size $N$).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `y.len() != rows.len()`,
/// [`SoError::InsufficientObservations`] if `rows.len() < 2`,
/// [`SoError::NonFiniteInput`] if `y` contains non-finite values, or
/// [`SoError::NumericalInstability`] if the mean loses critical `f64` point precision relative
/// to sampling uncertainty (in which case subtract a known reference baseline from `y` and
/// shift the null hypothesis accordingly) or if a nonzero contribution overflows or underflows
/// to zero in `f64`.
pub fn mean_estimate(rows: &Rows, y: &[f64]) -> SoResult<Estimate> {
    let m = rows.len();
    if y.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "mean_estimate y".to_owned(),
            expected: m,
            actual: y.len(),
        });
    }
    if m < 2 {
        return Err(SoError::InsufficientObservations {
            context: "mean_estimate requires at least 2 selected units".to_owned(),
            required: 2,
            actual: m,
        });
    }

    let parts = mean_estimate_parts(y).map_err(|err| match err {
        SoError::NonFiniteInput { index, .. } => SoError::NonFiniteInput {
            name: "y".to_owned(),
            index,
        },
        other => other,
    })?;
    Estimate::from_owned_contributions_two_part(
        rows,
        parts.mean,
        parts.mean_lo,
        parts.err_bound,
        parts.contributions,
        "mean",
    )
}

/// Build a local sample-mean [`Estimate`] from primary values `hi`, optional signed low-order
/// per-row limbs `lo_opt`, and non-negative per-row scalar precision bound `extra_err`.
fn two_part_mean_local(
    rows: &Rows,
    hi: &[f64],
    lo_opt: Option<&[f64]>,
    extra_err: f64,
    label: String,
    context: &str,
) -> SoResult<Estimate> {
    let parts = mean_estimate_parts(hi)?;
    if let Some(lo) = lo_opt
        && lo.iter().any(|&v| v != 0.0)
    {
        let m = hi.len();
        let mf = m as f64;
        let lo_parts = accurate_mean_and_residuals(lo)?;
        let ((mean_hi, mean_lo), comb_err) =
            dd_add_with_err(parts.mean, parts.mean_lo, lo_parts.mean, lo_parts.mean_lo)?;
        let total_err = parts.err_bound + lo_parts.err_bound + comb_err + extra_err;
        if !total_err.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "{context}: two-part mean error bound overflowed"
            )));
        }
        let mut contribs = Vec::with_capacity(m);
        for (i, (&c_hi, &r_lo)) in parts
            .contributions
            .iter()
            .zip(lo_parts.residuals.iter())
            .enumerate()
        {
            let c_lo = if r_lo == 0.0 { 0.0 } else { r_lo / mf };
            if !c_lo.is_finite() || (c_hi == 0.0 && r_lo != 0.0 && c_lo == 0.0) {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: two-part contribution not representable at local index {i}"
                )));
            }
            let c = c_hi + c_lo;
            if !c.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: non-finite contribution at local index {i}"
                )));
            }
            contribs.push(c);
        }
        return Estimate::from_owned_contributions_two_part(
            rows, mean_hi, mean_lo, total_err, contribs, label,
        );
    }

    let total_err = parts.err_bound + extra_err;
    if !total_err.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: mean error bound overflowed"
        )));
    }
    Estimate::from_owned_contributions_two_part(
        rows,
        parts.mean,
        parts.mean_lo,
        total_err,
        parts.contributions,
        label,
    )
}

/// Compute the sample mean of a [`GeneratedColumn`] with full first-order propagation of
/// upstream estimation uncertainty.
///
/// Combines the direct sample-mean contributions $(p_i - \bar{p}) / |M|$ on `predicted.rows()`
/// (preserving any two-part low limbs and precision bounds carried by `predicted`) with the
/// upstream pullback along uniform row-wise sensitivities $\alpha_i = +1/|M|$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `predicted.len() < 2`,
/// [`SoError::NumericalInstability`] if mean or contribution arithmetic fails numerically,
/// or propagates errors from [`GeneratedColumn::pullback`] and [`Estimate::try_add_upstream`].
pub fn mean_generated(predicted: &GeneratedColumn) -> SoResult<Estimate> {
    let m = predicted.len();
    if m < 2 {
        return Err(SoError::InsufficientObservations {
            context: "mean_generated requires at least 2 selected units".to_owned(),
            required: 2,
            actual: m,
        });
    }
    let label = format!("mean:{}", predicted.label());
    let local = two_part_mean_local(
        predicted.rows(),
        predicted.values(),
        predicted.values_lo(),
        predicted.err_bound(),
        label,
        "mean_generated",
    )?;
    let inv_m = 1.0 / (m as f64);
    let adjoint = vec![inv_m; m];
    let upstream = predicted.pullback(&adjoint)?;
    local.try_add_upstream(&upstream)
}

/// Compute the mean residual $q = |E|^{-1} \sum_{i \in E} (y_i - p_i)$ of observed outcomes
/// `y` against a [`GeneratedColumn`] `predicted` aligned to the same local rows, propagating
/// upstream estimation uncertainty via row-wise sensitivities $\alpha_i = -1/|E|$.
///
/// Preserves any two-part low limbs and precision bounds carried by `predicted`, records
/// declared support $F \cup E$, and retains both upstream and evaluation leaves in
/// [`so_infer::Explanation`], even when contributions cancel identically to zero.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `y.len() != predicted.len()`,
/// [`SoError::InsufficientObservations`] if `predicted.len() < 2`,
/// [`SoError::NonFiniteInput`] if `y` contains non-finite values,
/// [`SoError::NumericalInstability`] if any residual $y_i - p_i$ or contribution overflows,
/// or propagates errors from [`GeneratedColumn::pullback`] and [`Estimate::try_add_upstream`].
pub fn residual_mean_estimate(predicted: &GeneratedColumn, y: &[f64]) -> SoResult<Estimate> {
    let m = predicted.len();
    if y.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "residual_mean_estimate y".to_owned(),
            expected: m,
            actual: y.len(),
        });
    }
    if m < 2 {
        return Err(SoError::InsufficientObservations {
            context: "residual_mean_estimate requires at least 2 selected units".to_owned(),
            required: 2,
            actual: m,
        });
    }
    validate_finite_slice("y", y)?;

    let preds = predicted.values();
    let label = format!("mean:residual({})", predicted.label());
    let local = if let Some(preds_lo) = predicted.values_lo() {
        let mut res_hi = Vec::with_capacity(m);
        let mut res_lo = Vec::with_capacity(m);
        let mut max_step_err = 0.0_f64;
        for (i, (&yi, (&pi_hi, &pi_lo))) in
            y.iter().zip(preds.iter().zip(preds_lo.iter())).enumerate()
        {
            let ((r_hi, r_lo), step_err) =
                dd_add_with_err(yi, 0.0, -pi_hi, -pi_lo).map_err(|_| {
                    SoError::NumericalInstability(format!(
                        "residual_mean_estimate: non-finite residual at local index {i}"
                    ))
                })?;
            res_hi.push(r_hi);
            res_lo.push(r_lo);
            max_step_err = max_step_err.max(step_err);
        }
        let extra_err = predicted.err_bound() + max_step_err;
        if !extra_err.is_finite() {
            return Err(SoError::NumericalInstability(
                "residual_mean_estimate: residual error bound overflowed".to_owned(),
            ));
        }
        two_part_mean_local(
            predicted.rows(),
            &res_hi,
            Some(&res_lo),
            extra_err,
            label,
            "residual_mean_estimate",
        )?
    } else {
        let mut res_hi = Vec::with_capacity(m);
        let mut res_lo: Option<Vec<f64>> = None;
        for (i, (&yi, &pi)) in y.iter().zip(preds.iter()).enumerate() {
            let (r_hi, r_lo) = two_sum(yi, -pi);
            if !r_hi.is_finite() || !r_lo.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "residual_mean_estimate: non-finite residual at local index {i}"
                )));
            }
            res_hi.push(r_hi);
            if r_lo != 0.0 {
                let lo_vec = res_lo.get_or_insert_with(|| vec![0.0_f64; m]);
                lo_vec[i] = r_lo;
            }
        }
        two_part_mean_local(
            predicted.rows(),
            &res_hi,
            res_lo.as_deref(),
            predicted.err_bound(),
            label,
            "residual_mean_estimate",
        )?
    };
    let neg_inv_m = -1.0 / (m as f64);
    let adjoint = vec![neg_inv_m; m];
    let upstream = predicted.pullback(&adjoint)?;
    local.try_add_upstream(&upstream)
}

/// Extract numeric `response_col` from `table` (aligned to `predicted.rows()`) and compute
/// the mean residual via [`residual_mean_estimate`].
///
/// Checks table row count, response column existence, numeric type (`F64`/`I64`/`Bool`),
/// and finiteness strictly at residual evaluation time.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `table.nrows() != predicted.len()`,
/// [`SoError::InvalidInput`] if `response_col` is missing,
/// [`SoError::UnsupportedOperation`] if `response_col` is categorical, or propagates
/// validation and numerical errors from [`residual_mean_estimate`].
pub fn residual_mean_table(
    predicted: &GeneratedColumn,
    table: &TableView<'_>,
    response_col: &str,
) -> SoResult<Estimate> {
    if table.nrows() != predicted.len() {
        return Err(SoError::DimensionMismatch {
            context: format!("residual_mean_table `{response_col}`"),
            expected: predicted.len(),
            actual: table.nrows(),
        });
    }
    match table.column(response_col)? {
        ColumnView::F64(slice) => residual_mean_estimate(predicted, slice),
        ColumnView::I64(slice) => {
            let y: Vec<f64> = slice.iter().map(|&v| v as f64).collect();
            residual_mean_estimate(predicted, &y)
        }
        ColumnView::Bool(slice) => {
            let y: Vec<f64> = slice.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            residual_mean_estimate(predicted, &y)
        }
        ColumnView::Categorical { .. } => Err(SoError::UnsupportedOperation(format!(
            "residual_mean_table does not support categorical response column `{response_col}`"
        ))),
    }
}

const fn default_missing_raise() -> MissingPolicy {
    MissingPolicy::Raise
}

const fn default_ddof_one() -> usize {
    1
}

/// Configuration for ADR-005 typed weighted descriptive, covariance, correlation, and
/// parametric statistics.
///
/// Explicitly defaults `missing` to [`MissingPolicy::Raise`] (never deriving `Default`,
/// which would inherit [`MissingPolicy::Propagate`]) and `ddof` to `1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightedStatsConfig {
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; `Propagate` is rejected).
    #[serde(default = "default_missing_raise")]
    pub missing: MissingPolicy,
    /// Delta degrees of freedom (`0` or `1`, default `1`).
    #[serde(default = "default_ddof_one")]
    pub ddof: usize,
}

impl Default for WeightedStatsConfig {
    fn default() -> Self {
        Self {
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
            ddof: 1,
        }
    }
}

impl WeightedStatsConfig {
    /// Construct a default configuration (`Uniform` weights, `MissingPolicy::Raise`, `ddof = 1`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set observation weights.
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set the missing-value policy (`Raise` or `Omit`; `Propagate` is rejected at estimation).
    #[must_use]
    pub const fn with_missing(mut self, missing: MissingPolicy) -> Self {
        self.missing = missing;
        self
    }

    /// Set delta degrees of freedom (`0` or `1`).
    #[must_use]
    pub const fn with_ddof(mut self, ddof: usize) -> Self {
        self.ddof = ddof;
        self
    }
}

/// Zero-allocation equilibrated active weight summary shared across `so-stats` weighted
/// descriptive, covariance, correlation, and parametric routines.
pub(crate) struct WeightedEquil {
    pub(crate) kind: WeightKind,
    pub(crate) n_ret: usize,
    pub(crate) n_act: usize,
    pub(crate) n_eff: f64,
    pub(crate) e_w: i32,
    pub(crate) w1: f64,
    pub(crate) analytic_d1: f64,
}

impl WeightedEquil {
    pub(crate) fn from_validated(weights: &Weights, n_ret: usize, context: &str) -> SoResult<Self> {
        weights.validate_len(n_ret)?;
        match weights {
            Weights::Uniform => Ok(Self {
                kind: WeightKind::Uniform,
                n_ret,
                n_act: n_ret,
                n_eff: n_ret as f64,
                e_w: 0,
                w1: n_ret as f64,
                analytic_d1: (n_ret.saturating_sub(1)) as f64,
            }),
            Weights::Frequency(w) => {
                let mut n_act = 0usize;
                let mut n_f = 0_u64;
                for &wi in w {
                    if wi > 0.0 {
                        n_act += 1;
                        n_f += wi as u64;
                    }
                }
                Ok(Self {
                    kind: WeightKind::Frequency,
                    n_ret,
                    n_act,
                    n_eff: n_f as f64,
                    e_w: 0,
                    w1: n_f as f64,
                    analytic_d1: (n_f.saturating_sub(1)) as f64,
                })
            }
            Weights::Analytic(w) | Weights::Sampling(w) => {
                let kind = weights.kind();
                let mut n_act = 0usize;
                let mut w_max = 0.0_f64;
                let mut idx_max = 0usize;
                for (i, &wi) in w.iter().enumerate() {
                    if wi > 0.0 {
                        n_act += 1;
                        if wi > w_max {
                            w_max = wi;
                            idx_max = i;
                        }
                    }
                }
                if n_act == 0 || !w_max.is_finite() || w_max <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "{context}: sum of weights must be strictly positive"
                    )));
                }
                let e_w = pow2_exponent(w_max);
                let w_max_eq = scale_by_pow2_exp(w_max, -e_w);
                let mut w1_acc = NeumaierSum::new();
                let mut rem_acc = NeumaierSum::new();
                for (i, &wi) in w.iter().enumerate() {
                    if wi > 0.0 {
                        let wt = scale_by_pow2_exp(wi, -e_w);
                        if !wt.is_finite() || wt <= 0.0 {
                            return Err(SoError::NumericalInstability(format!(
                                "{context}: weight at index {i} ({wi:e}) underflowed under power-of-two equilibration"
                            )));
                        }
                        w1_acc.add(wt);
                        if i != idx_max {
                            rem_acc.add(wt);
                        }
                    }
                }
                let w1 = w1_acc.sum();
                let rem_sum = rem_acc.sum();
                if !w1.is_finite() || w1 <= 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "{context}: equilibrated weight sum is not finite positive"
                    )));
                }
                let analytic_d1 = if kind == WeightKind::Analytic && n_act >= 2 {
                    let mut rem_cross = NeumaierSum::new();
                    for (i, &wi) in w.iter().enumerate() {
                        if wi > 0.0 && i != idx_max {
                            let wt = scale_by_pow2_exp(wi, -e_w);
                            rem_cross.add(wt * (rem_sum - wt).max(0.0));
                        }
                    }
                    ((2.0 * w_max_eq * rem_sum) + rem_cross.sum()) / w1
                } else {
                    0.0
                };
                Ok(Self {
                    kind,
                    n_ret,
                    n_act,
                    n_eff: n_act as f64,
                    e_w,
                    w1,
                    analytic_d1,
                })
            }
        }
    }

    /// Construct from a raw validated non-negative slice treated as [`WeightKind::Analytic`]
    /// (zero allocation for legacy `weighted_mean` / `weighted_variance` entry points).
    fn from_raw_analytic_slice(weights: &[f64], context: &str) -> SoResult<Self> {
        let n_ret = weights.len();
        let mut n_act = 0usize;
        let mut w_max = 0.0_f64;
        let mut idx_max = 0usize;
        for (i, &wi) in weights.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{context}: weight at index {i} must be non-negative, got {wi}"
                )));
            }
            if wi > 0.0 {
                n_act += 1;
                if wi > w_max {
                    w_max = wi;
                    idx_max = i;
                }
            }
        }
        if n_act == 0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: sum of weights must be strictly positive"
            )));
        }
        let e_w = pow2_exponent(w_max);
        let w_max_eq = scale_by_pow2_exp(w_max, -e_w);
        let mut w1_acc = NeumaierSum::new();
        let mut rem_acc = NeumaierSum::new();
        for (i, &wi) in weights.iter().enumerate() {
            if wi > 0.0 {
                let wt = scale_by_pow2_exp(wi, -e_w);
                if !wt.is_finite() || wt <= 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "{context}: weight at index {i} ({wi:e}) underflowed under power-of-two equilibration"
                    )));
                }
                w1_acc.add(wt);
                if i != idx_max {
                    rem_acc.add(wt);
                }
            }
        }
        let w1 = w1_acc.sum();
        let rem_sum = rem_acc.sum();
        let analytic_d1 = if n_act >= 2 {
            let mut rem_cross = NeumaierSum::new();
            for (i, &wi) in weights.iter().enumerate() {
                if wi > 0.0 && i != idx_max {
                    let wt = scale_by_pow2_exp(wi, -e_w);
                    rem_cross.add(wt * (rem_sum - wt).max(0.0));
                }
            }
            ((2.0 * w_max_eq * rem_sum) + rem_cross.sum()) / w1
        } else {
            0.0
        };
        Ok(Self {
            kind: WeightKind::Analytic,
            n_ret,
            n_act,
            n_eff: n_act as f64,
            e_w,
            w1,
            analytic_d1,
        })
    }

    #[inline]
    pub(crate) fn weight_at(&self, weights: &Weights, idx: usize) -> f64 {
        match weights {
            Weights::Uniform => 1.0,
            Weights::Frequency(w) => w[idx],
            Weights::Analytic(w) | Weights::Sampling(w) => {
                let wi = w[idx];
                if wi > 0.0 {
                    scale_by_pow2_exp(wi, -self.e_w)
                } else {
                    0.0
                }
            }
        }
    }

    /// ADR-005 §1.2D variance/covariance denominator $D_{\text{var}}(\text{ddof})$ for
    /// `ddof in {0, 1}` in the equilibrated weight coordinate system.
    pub(crate) fn variance_denominator(&self, ddof: usize, context: &str) -> SoResult<f64> {
        if ddof > 1 {
            return Err(SoError::InvalidInput(format!(
                "{context}: weighted variance/covariance supports ddof in {{0, 1}}, got {ddof}"
            )));
        }
        match self.kind {
            WeightKind::Uniform => {
                if self.n_ret <= ddof {
                    return Err(SoError::InsufficientObservations {
                        context: context.to_owned(),
                        required: ddof + 1,
                        actual: self.n_ret,
                    });
                }
                Ok((self.n_ret - ddof) as f64)
            }
            WeightKind::Frequency => {
                let n_f = self.n_eff as u64;
                if n_f <= ddof as u64 {
                    return Err(SoError::InsufficientObservations {
                        context: context.to_owned(),
                        required: ddof + 1,
                        actual: n_f as usize,
                    });
                }
                Ok((n_f - ddof as u64) as f64)
            }
            WeightKind::Analytic => {
                if self.n_act <= ddof {
                    return Err(SoError::InsufficientObservations {
                        context: context.to_owned(),
                        required: ddof + 1,
                        actual: self.n_act,
                    });
                }
                let denom = if ddof == 0 { self.w1 } else { self.analytic_d1 };
                if !denom.is_finite() || denom <= 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "{context}: analytic variance denominator is not finite positive"
                    )));
                }
                Ok(denom)
            }
            WeightKind::Sampling => {
                if self.n_act <= ddof {
                    return Err(SoError::InsufficientObservations {
                        context: context.to_owned(),
                        required: ddof + 1,
                        actual: self.n_act,
                    });
                }
                let denom = if ddof == 0 {
                    self.w1
                } else {
                    self.w1 * ((self.n_act - 1) as f64) / (self.n_act as f64)
                };
                if !denom.is_finite() || denom <= 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "{context}: sampling variance denominator is not finite positive"
                    )));
                }
                Ok(denom)
            }
        }
    }
}

/// Subnormal/tiny upscaling threshold $2^{-900}$ for weighted moments.
const WEIGHTED_TINY_THRESHOLD: f64 = f64::from_bits(((1023 - 900) as u64) << 52);

/// Centering parameters `(mean, mean_lo, e_px, anchor, mu0, delta_mu, e_d)` for zero-allocation
/// weighted moments on active entries (`wt > 0`).
pub(crate) struct WeightedCenter1d {
    pub(crate) mean: f64,
    pub(crate) e_px: i32,
    pub(crate) anchor: f64,
    pub(crate) mu0: f64,
    pub(crate) delta_mu: f64,
    pub(crate) e_d: i32,
    pub(crate) is_constant: bool,
}

impl WeightedCenter1d {
    /// Evaluate the prescaled centered deviation $(2^{e_{px}} x - a) - (\mu_0 + \delta_\mu)$
    /// using error-free [`two_sum`] splitting so large-magnitude opposing observations retain
    /// full low-order centering precision.
    #[inline]
    pub(crate) fn deviation_prescaled(&self, x_val: f64) -> f64 {
        let shifted = scale_by_pow2_exp(x_val, self.e_px) - self.anchor;
        let (hi, lo) = two_sum(shifted, -self.mu0);
        hi + (lo - self.delta_mu)
    }
}

/// Compute Sterbenz-anchored, two-pass compensated weighted mean and deviation scale over
/// active observations (`weight_fn(i) > 0`).
///
/// Uses error-free [`two_prod`] / [`two_sum`] splitting with zero heap allocations on
/// ordinary well-conditioned inputs, automatically falling back to `so_linalg::neumaier_sum`
/// (2176-bit `ExactAccumulator`) whenever cancellation risk (`abs_sum > 64 * |sum|`) or
/// intermediate overflow is detected, and power-of-two pre-scaling (`±512`) for near-`f64::MAX`
/// and subnormal (`< 2^-900`) inputs.
pub(crate) fn weighted_center_1d_impl<F>(
    x: &[f64],
    w1: f64,
    weight_fn: F,
    context: &str,
) -> SoResult<WeightedCenter1d>
where
    F: Fn(usize) -> f64,
{
    let mut min_act = f64::INFINITY;
    let mut max_act = f64::NEG_INFINITY;
    let mut max_abs_act = 0.0_f64;
    for (i, &xi) in x.iter().enumerate() {
        if weight_fn(i) > 0.0 {
            if xi < min_act {
                min_act = xi;
            }
            if xi > max_act {
                max_act = xi;
            }
            let ax = xi.abs();
            if ax > max_abs_act {
                max_abs_act = ax;
            }
        }
    }
    if min_act == max_act {
        return Ok(WeightedCenter1d {
            mean: min_act,
            e_px: 0,
            anchor: 0.0,
            mu0: 0.0,
            delta_mu: 0.0,
            e_d: 0,
            is_constant: true,
        });
    }

    let e_px: i32 = if max_abs_act > 1.0e280 {
        -512
    } else if max_abs_act > 0.0 && max_abs_act < WEIGHTED_TINY_THRESHOLD {
        512
    } else {
        0
    };
    let anchor = sterbenz_anchor(
        scale_by_pow2_exp(min_act, e_px),
        scale_by_pow2_exp(max_act, e_px),
    );

    // Pass 1: sum_i wt_i * shifted_i with error-free two_prod and ExactAccumulator fallback.
    let mut s0_acc = NeumaierSum::new();
    let mut abs0 = 0.0_f64;
    for (i, &xi) in x.iter().enumerate() {
        let wt = weight_fn(i);
        if wt > 0.0 {
            let shifted = scale_by_pow2_exp(xi, e_px) - anchor;
            let (p_hi, p_lo) = two_prod(wt, shifted);
            s0_acc.add(p_hi);
            s0_acc.add(p_lo);
            abs0 += p_hi.abs() + p_lo.abs();
        }
    }
    let s0_fast = s0_acc.sum();
    let s0 = if !s0_fast.is_finite() || abs0 > 64.0 * s0_fast.abs() {
        let mut terms = Vec::with_capacity(x.len().saturating_mul(2));
        for (i, &xi) in x.iter().enumerate() {
            let wt = weight_fn(i);
            if wt > 0.0 {
                let shifted = scale_by_pow2_exp(xi, e_px) - anchor;
                let (p_hi, p_lo) = two_prod(wt, shifted);
                terms.push(p_hi);
                terms.push(p_lo);
            }
        }
        neumaier_sum(&terms)?
    } else {
        s0_fast
    };
    let mu0 = s0 / w1;
    if !mu0.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: initial weighted mean is non-finite"
        )));
    }

    // Pass 2: sum_i wt_i * (shifted_i - mu0) with two_sum + two_prod and ExactAccumulator fallback.
    let mut s1_acc = NeumaierSum::new();
    let mut abs1 = 0.0_f64;
    for (i, &xi) in x.iter().enumerate() {
        let wt = weight_fn(i);
        if wt > 0.0 {
            let shifted = scale_by_pow2_exp(xi, e_px) - anchor;
            let (r_hi, r_lo) = two_sum(shifted, -mu0);
            let (ph1, pl1) = two_prod(wt, r_hi);
            let (ph2, pl2) = two_prod(wt, r_lo);
            s1_acc.add(ph1);
            s1_acc.add(pl1);
            s1_acc.add(ph2);
            s1_acc.add(pl2);
            abs1 += ph1.abs() + pl1.abs() + ph2.abs() + pl2.abs();
        }
    }
    let s1_fast = s1_acc.sum();
    let s1 = if !s1_fast.is_finite() || abs1 > 64.0 * s1_fast.abs() {
        let mut terms = Vec::with_capacity(x.len().saturating_mul(4));
        for (i, &xi) in x.iter().enumerate() {
            let wt = weight_fn(i);
            if wt > 0.0 {
                let shifted = scale_by_pow2_exp(xi, e_px) - anchor;
                let (r_hi, r_lo) = two_sum(shifted, -mu0);
                let (ph1, pl1) = two_prod(wt, r_hi);
                let (ph2, pl2) = two_prod(wt, r_lo);
                terms.push(ph1);
                terms.push(pl1);
                terms.push(ph2);
                terms.push(pl2);
            }
        }
        neumaier_sum(&terms)?
    } else {
        s1_fast
    };
    let delta_mu = s1 / w1;
    if !delta_mu.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: refined weighted mean correction is non-finite"
        )));
    }

    let ((s_hi, s_lo), _) = dd_add_with_err(anchor, 0.0, mu0, 0.0)?;
    let ((ms_hi, ms_lo), _) = dd_add_with_err(s_hi, s_lo, delta_mu, 0.0)?;
    let mean = scale_by_pow2_exp(ms_hi + ms_lo, -e_px);
    if !mean.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: weighted mean overflows f64 range"
        )));
    }

    let mut max_d = 0.0_f64;
    for (i, &xi) in x.iter().enumerate() {
        if weight_fn(i) > 0.0 {
            let shifted = scale_by_pow2_exp(xi, e_px) - anchor;
            let (hi, lo) = two_sum(shifted, -mu0);
            let d = (hi + (lo - delta_mu)).abs();
            if d > max_d {
                max_d = d;
            }
        }
    }
    if max_d == 0.0 || !max_d.is_finite() {
        return Ok(WeightedCenter1d {
            mean,
            e_px,
            anchor,
            mu0,
            delta_mu,
            e_d: 0,
            is_constant: true,
        });
    }

    Ok(WeightedCenter1d {
        mean,
        e_px,
        anchor,
        mu0,
        delta_mu,
        e_d: pow2_exponent(max_d),
        is_constant: false,
    })
}

/// Zero-allocation equilibrated weighted sum of squared deviations in scaled coordinates,
/// returning `(mean, sse_scaled, shift_exp)` where true `SSE_w = sse_scaled * 2^(2 * shift_exp)`.
fn weighted_mean_and_scaled_sse_impl<F>(
    x: &[f64],
    w1: f64,
    weight_fn: F,
    context: &str,
) -> SoResult<(f64, f64, i32)>
where
    F: Fn(usize) -> f64,
{
    let c = weighted_center_1d_impl(x, w1, &weight_fn, context)?;
    if c.is_constant {
        return Ok((c.mean, 0.0, 0));
    }
    let mut s2 = NeumaierSum::new();
    for (i, &xi) in x.iter().enumerate() {
        let wt = weight_fn(i);
        if wt > 0.0 {
            let d = c.deviation_prescaled(xi);
            let u = scale_by_pow2_exp(d, -c.e_d);
            s2.add(wt * u * u);
        }
    }
    Ok((c.mean, s2.sum().max(0.0), c.e_d - c.e_px))
}

/// Prepare 1D `(x, weights)` under `missing` (`Raise` zero-copy fast path; `Omit` listwise
/// slicing; `Propagate` and `±Inf` rejected unconditionally).
pub(crate) fn prepare_weighted_1d<'a>(
    x: &'a [f64],
    weights: &'a Weights,
    missing: MissingPolicy,
    context: &str,
) -> SoResult<(std::borrow::Cow<'a, [f64]>, std::borrow::Cow<'a, Weights>)> {
    let n_raw = x.len();
    if let Some(w) = weights.as_slice()
        && w.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} weights"),
            expected: n_raw,
            actual: w.len(),
        });
    }
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    for (index, &v) in x.iter().enumerate() {
        if v.is_infinite() {
            return Err(SoError::NonFiniteInput {
                name: "x".to_owned(),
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
    missing.validate_for_estimation(context)?;

    match missing {
        MissingPolicy::Raise => {
            validate_finite_slice("x", x)?;
            weights.validate_len(n_raw)?;
            Ok((
                std::borrow::Cow::Borrowed(x),
                std::borrow::Cow::Borrowed(weights),
            ))
        }
        MissingPolicy::Omit => {
            let kept_rows = match weights.as_slice() {
                Some(w) => missing.listwise_kept_rows(n_raw, &[("x", x), ("weights", w)])?,
                None => missing.listwise_kept_rows(n_raw, &[("x", x)])?,
            };
            if kept_rows.len() == n_raw {
                weights.validate_len(n_raw)?;
                Ok((
                    std::borrow::Cow::Borrowed(x),
                    std::borrow::Cow::Borrowed(weights),
                ))
            } else {
                let w_sel = weights.select_rows(&kept_rows)?;
                let x_sel: Vec<f64> = kept_rows.iter().map(|&idx| x[idx]).collect();
                Ok((
                    std::borrow::Cow::Owned(x_sel),
                    std::borrow::Cow::Owned(w_sel),
                ))
            }
        }
        MissingPolicy::Propagate => Err(SoError::InvalidInput(format!(
            "{context} does not support MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
        ))),
    }
}

impl WeightedStatsConfig {
    /// Compute the ADR-005 typed weighted mean $\hat{\mu}_w = W_1^{-1}\sum_{i \in \mathcal{A}} w_i x_i$
    /// respecting `self.weights` and `self.missing`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or
    /// [`SoError::NumericalInstability`].
    pub fn mean(&self, x: &[f64]) -> SoResult<f64> {
        let (x_ret, w_ret) =
            prepare_weighted_1d(x, &self.weights, self.missing, "WeightedStatsConfig::mean")?;
        if w_ret.is_uniform() {
            return Ok(mean_unchecked(&x_ret));
        }
        let eq = WeightedEquil::from_validated(&w_ret, x_ret.len(), "WeightedStatsConfig::mean")?;
        let center = weighted_center_1d_impl(
            &x_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::mean",
        )?;
        Ok(center.mean)
    }

    /// Compute the ADR-005 typed weighted variance
    /// $\hat{\sigma}_w^2 = D_{\text{var}}(\text{ddof})^{-1} \sum_{i \in \mathcal{A}} w_i (x_i - \hat{\mu}_w)^2$
    /// with `self.ddof in {0, 1}`:
    /// - `Uniform`: $D_{\text{var}} = n_{\text{ret}} - \text{ddof}$
    /// - `Frequency`: $D_{\text{var}} = N_f - \text{ddof}$
    /// - `Analytic`: $D_{\text{var}} = W_1 - \text{ddof} \cdot (W_2 / W_1)$ (equilibrated)
    /// - `Sampling`: $D_{\text{var}} = W_1 (n_{\text{act}} - \text{ddof}) / n_{\text{act}}$ (matching R `survey::svyvar`)
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or
    /// [`SoError::NumericalInstability`].
    pub fn variance(&self, x: &[f64]) -> SoResult<f64> {
        let (x_ret, w_ret) = prepare_weighted_1d(
            x,
            &self.weights,
            self.missing,
            "WeightedStatsConfig::variance",
        )?;
        if w_ret.is_uniform() {
            if self.ddof > 1 {
                return Err(SoError::InvalidInput(format!(
                    "WeightedStatsConfig::variance: weighted variance/covariance supports ddof in {{0, 1}}, got {}",
                    self.ddof
                )));
            }
            return variance(&x_ret, self.ddof);
        }
        let eq =
            WeightedEquil::from_validated(&w_ret, x_ret.len(), "WeightedStatsConfig::variance")?;
        let denom = eq.variance_denominator(self.ddof, "WeightedStatsConfig::variance")?;
        let (_, sse_scaled, shift_exp) = weighted_mean_and_scaled_sse_impl(
            &x_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::variance",
        )?;
        if sse_scaled == 0.0 {
            return Ok(0.0);
        }
        let var = scale_by_pow2_exp(sse_scaled / denom, 2 * shift_exp);
        if !var.is_finite() {
            return Err(SoError::NumericalInstability(
                "WeightedStatsConfig::variance overflows f64 range".to_owned(),
            ));
        }
        Ok(var.max(0.0))
    }

    /// Compute the ADR-005 typed weighted standard deviation $\sqrt{\hat{\sigma}_w^2}$,
    /// staying finite across the full IEEE-754 range even when variance would overflow `f64::MAX`.
    ///
    /// # Errors
    ///
    /// Propagates validation and numerical errors from [`Self::variance`].
    pub fn std_dev(&self, x: &[f64]) -> SoResult<f64> {
        let (x_ret, w_ret) = prepare_weighted_1d(
            x,
            &self.weights,
            self.missing,
            "WeightedStatsConfig::std_dev",
        )?;
        if w_ret.is_uniform() {
            if self.ddof > 1 {
                return Err(SoError::InvalidInput(format!(
                    "WeightedStatsConfig::std_dev: weighted variance/covariance supports ddof in {{0, 1}}, got {}",
                    self.ddof
                )));
            }
            return std_dev(&x_ret, self.ddof);
        }
        let eq =
            WeightedEquil::from_validated(&w_ret, x_ret.len(), "WeightedStatsConfig::std_dev")?;
        let denom = eq.variance_denominator(self.ddof, "WeightedStatsConfig::std_dev")?;
        let (_, sse_scaled, shift_exp) = weighted_mean_and_scaled_sse_impl(
            &x_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::std_dev",
        )?;
        if sse_scaled == 0.0 {
            return Ok(0.0);
        }
        let sd = scale_by_pow2_exp((sse_scaled / denom).sqrt(), shift_exp);
        if !sd.is_finite() {
            return Err(SoError::NumericalInstability(
                "WeightedStatsConfig::std_dev overflows f64 range".to_owned(),
            ));
        }
        Ok(sd)
    }

    /// Classical one-sample Student-$t$ test of $H_0: \mu = \mu_0$ supporting `Uniform`,
    /// `Frequency` (exact row-replication DoF $N_f - 1$), and `Analytic` (WLS intercept
    /// precision weights with $\text{df} = n_{\text{act}} - 1$).
    ///
    /// Explicitly refuses [`Weights::Sampling`] with [`SoError::UnsupportedOperation`] per
    /// ADR-005 §1.2D (survey weights require Taylor-linearized sandwich inference via
    /// `so_infer::weighted_mean_estimate`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if `self.weights` is [`Weights::Sampling`],
    /// or propagates missing-data, validation, and zero-variance errors.
    pub fn t_test_1samp(
        &self,
        x: &[f64],
        popmean: f64,
        alt: Alternative,
    ) -> SoResult<HypothesisTest> {
        validate_finite_scalar("popmean", popmean)?;
        if matches!(self.weights, Weights::Sampling(_)) {
            return Err(SoError::UnsupportedOperation(
                "t_test_1samp does not support Weights::Sampling (classical i.i.d. Student-t test is invalid under survey sampling weights; use so_infer::weighted_mean_estimate with HC0/CR0)"
                    .to_owned(),
            ));
        }
        let (x_ret, w_ret) = prepare_weighted_1d(
            x,
            &self.weights,
            self.missing,
            "WeightedStatsConfig::t_test_1samp",
        )?;
        let eq = WeightedEquil::from_validated(
            &w_ret,
            x_ret.len(),
            "WeightedStatsConfig::t_test_1samp",
        )?;
        let n_df_base = match eq.kind {
            WeightKind::Uniform => eq.n_ret as f64,
            WeightKind::Frequency => eq.n_eff,
            WeightKind::Analytic => eq.n_act as f64,
            WeightKind::Sampling => {
                return Err(SoError::UnsupportedOperation(
                    "t_test_1samp does not support Weights::Sampling".to_owned(),
                ));
            }
        };
        if n_df_base < 2.0 {
            return Err(SoError::InsufficientObservations {
                context: "WeightedStatsConfig::t_test_1samp".to_owned(),
                required: 2,
                actual: n_df_base as usize,
            });
        }
        let df = n_df_base - 1.0;
        let (mu, sse_scaled, shift_exp) = weighted_mean_and_scaled_sse_impl(
            &x_ret,
            eq.w1,
            |i| eq.weight_at(&w_ret, i),
            "WeightedStatsConfig::t_test_1samp",
        )?;
        if sse_scaled <= 0.0 {
            return Err(SoError::InvalidInput(
                "WeightedStatsConfig::t_test_1samp: active observations have zero variance"
                    .to_owned(),
            ));
        }
        // For Uniform/Frequency/Analytic: Var(mu_hat) = SSE_w / (df * W_1), invariant to w -> c * w.
        let se = scale_by_pow2_exp((sse_scaled / (df * eq.w1)).sqrt(), shift_exp);
        if !se.is_finite() || se <= 0.0 {
            return Err(SoError::NumericalInstability(
                "WeightedStatsConfig::t_test_1samp: standard error is not finite positive"
                    .to_owned(),
            ));
        }
        let t_stat = (mu - popmean) / se;
        let dist = StudentT::new(df)?;
        let p_value = symmetric_p_value(
            dist.cdf(t_stat),
            dist.sf(t_stat),
            dist.sf(t_stat.abs()),
            alt,
        );
        let conf_int = if alt == Alternative::TwoSided {
            let half = dist.isf(0.025) * se;
            Some(ConfInt::new(mu - half, mu + half, 0.95)?)
        } else {
            None
        };
        Ok(HypothesisTest {
            test_name: "One-sample t-test".to_owned(),
            statistic: t_stat,
            p_value,
            df: Some(df),
            alternative: alt,
            estimate: Some(mu),
            null_value: Some(popmean),
            conf_int,
        })
    }
}

/// Weighted arithmetic mean $\bar{x}_w = \frac{\sum w_i x_i}{\sum w_i}$ computed with
/// zero heap allocations using power-of-two weight equilibration and Sterbenz-anchored
/// two-pass compensation.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != weights.len()`,
/// [`SoError::InsufficientObservations`] if empty, [`SoError::NonFiniteInput`]
/// if any entry is non-finite, [`SoError::InvalidInput`] if any weight is
/// negative or total weight is not strictly positive, or [`SoError::NumericalInstability`]
/// if weight equilibration underflows a positive weight or the mean overflows.
pub fn weighted_mean(x: &[f64], weights: &[f64]) -> SoResult<f64> {
    validate_same_len_finite("weighted_mean", "x", x, "weights", weights, 1)?;
    let eq = WeightedEquil::from_raw_analytic_slice(weights, "weighted_mean")?;
    let center = weighted_center_1d_impl(
        x,
        eq.w1,
        |i| {
            let wi = weights[i];
            if wi > 0.0 {
                scale_by_pow2_exp(wi, -eq.e_w)
            } else {
                0.0
            }
        },
        "weighted_mean",
    )?;
    Ok(center.mean)
}

/// Compensated variance $\frac{1}{n - \mathrm{ddof}} \sum_{i=1}^n (x_i - \bar{x})^2$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() <= ddof`,
/// [`SoError::NonFiniteInput`] if any observation is non-finite, or
/// [`SoError::NumericalInstability`] if the true variance overflows `f64::MAX`.
pub fn variance(x: &[f64], ddof: usize) -> SoResult<f64> {
    let var = variance_validated("variance", "x", x, ddof)?;
    if !var.is_finite() {
        return Err(SoError::NumericalInstability(
            "variance overflows f64 range".to_owned(),
        ));
    }
    Ok(var)
}

/// Compensated standard deviation $\sqrt{\operatorname{variance}(x, \mathrm{ddof})}$,
/// equilibrated by an exact power of two to avoid intermediate overflow/underflow
/// across the full IEEE-754 finite range.
///
/// # Errors
///
/// Propagates validation errors from [`variance`], or returns
/// [`SoError::NumericalInstability`] if the true standard deviation overflows `f64::MAX`.
pub fn std_dev(x: &[f64], ddof: usize) -> SoResult<f64> {
    let min_len = ddof.saturating_add(1);
    if x.len() < min_len {
        return Err(SoError::InsufficientObservations {
            context: "variance".to_owned(),
            required: min_len,
            actual: x.len(),
        });
    }
    let (plain_sum, min_x, max_x) = pass1_sum_min_max(x);
    if plain_sum.is_finite() {
        if min_x == max_x {
            return Ok(0.0);
        }
        let max_abs = min_x.abs().max(max_x.abs());
        let span = max_x - min_x;
        if max_abs <= 1.0e140_f64 && span >= 1.0e-140_f64 && max_abs <= 1.0e4_f64 * span {
            let nf = x.len() as f64;
            let m0 = plain_sum / nf;
            let anchor = sterbenz_anchor(min_x, max_x);
            let (s1, s2) = if anchor == 0.0 {
                with_fma(
                    #[inline(always)]
                    || pass2_s1_s2_direct_inner(x, m0),
                )
            } else {
                let m_y = m0 - anchor;
                with_fma(
                    #[inline(always)]
                    || pass2_s1_s2_anchored_inner(x, anchor, m_y),
                )
            };
            let sse = (s2 - (s1 * s1) / nf).max(0.0);
            return Ok((sse / ((x.len() - ddof) as f64)).sqrt());
        }
    } else {
        validate_finite_slice("x", x)?;
    }

    let Some((px, anchor, mu_t, s)) = equilibrated_center(x) else {
        return Ok(0.0);
    };
    let (inv_hi, inv_lo) = pow2_inv_pair(s);
    let mut s2 = NeumaierSum::new();
    let mut s1 = NeumaierSum::new();
    if inv_lo == 1.0 {
        for &v in x {
            let u = ((v * px - anchor) - mu_t) * inv_hi;
            s2.add(u * u);
            s1.add(u);
        }
    } else {
        for &v in x {
            let u = (((v * px - anchor) - mu_t) * inv_hi) * inv_lo;
            s2.add(u * u);
            s1.add(u);
        }
    }
    let c = s1.sum();
    let sse_scaled = (s2.sum() - (c * c) / (x.len() as f64)).max(0.0);
    let sd_prescaled = s * (sse_scaled / ((x.len() - ddof) as f64)).sqrt();
    let sd = if px == 1.0 {
        sd_prescaled
    } else {
        sd_prescaled * POW2_POS_512
    };
    if !sd.is_finite() {
        return Err(SoError::NumericalInstability(
            "std_dev overflows f64 range".to_owned(),
        ));
    }
    Ok(sd)
}

/// Weighted variance with optional reliability-weight unbiased denominator, computed with
/// zero heap allocations using power-of-two weight equilibration and cancellation-free
/// Kish denominator evaluation.
///
/// - When `reliability_weights == false`: population/analytic `ddof = 0` formula
///   $\frac{\sum w_i (x_i - \bar{x}_w)^2}{\sum w_i}$.
/// - When `reliability_weights == true`: Kish unbiased reliability-weight formula
///   $\frac{\sum w_i (x_i - \bar{x}_w)^2}{V_1 - V_2 / V_1}$ where $V_1 = \sum w_i$
///   and $V_2 = \sum w_i^2$.
///
/// # Errors
///
/// Returns validation errors from [`weighted_mean`], [`SoError::InvalidInput`]
/// when `reliability_weights` is `true` and fewer than two positive weights exist, or
/// [`SoError::NumericalInstability`] on overflow or weight equilibration underflow.
pub fn weighted_variance(x: &[f64], weights: &[f64], reliability_weights: bool) -> SoResult<f64> {
    validate_same_len_finite("weighted_variance", "x", x, "weights", weights, 1)?;
    let eq = WeightedEquil::from_raw_analytic_slice(weights, "weighted_variance")?;
    let denom = if reliability_weights {
        if eq.n_act < 2 || eq.analytic_d1 <= 0.0 || !eq.analytic_d1.is_finite() {
            return Err(SoError::InvalidInput(
                "weighted_variance: reliability weights require at least two positive weights"
                    .to_owned(),
            ));
        }
        eq.analytic_d1
    } else {
        eq.w1
    };
    let (_, sse_scaled, shift_exp) = weighted_mean_and_scaled_sse_impl(
        x,
        eq.w1,
        |i| {
            let wi = weights[i];
            if wi > 0.0 {
                scale_by_pow2_exp(wi, -eq.e_w)
            } else {
                0.0
            }
        },
        "weighted_variance",
    )?;
    if sse_scaled == 0.0 {
        return Ok(0.0);
    }
    let var = scale_by_pow2_exp(sse_scaled / denom, 2 * shift_exp);
    if !var.is_finite() {
        return Err(SoError::NumericalInstability(
            "weighted_variance overflows f64 range".to_owned(),
        ));
    }
    Ok(var.max(0.0))
}

/// Sample skewness matching `scipy.stats.skew(x, bias=bias)`.
///
/// - `bias = true`: $g_1 = m_3 / m_2^{3/2}$.
/// - `bias = false`: adjusted Fisher–Pearson $G_1 = \frac{\sqrt{n(n - 1)}}{n - 2} g_1$ ($n \ge 3$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 1$ (or $n < 3$ when `bias == false`),
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or [`SoError::InvalidInput`]
/// if the sample has zero variance.
pub fn skewness(x: &[f64], bias: bool) -> SoResult<f64> {
    let min_len = if bias { 1 } else { 3 };
    validate_min_len_finite("skewness", "x", x, min_len)?;
    let Some((px, anchor, mu_t, s)) = equilibrated_center(x) else {
        return Err(SoError::InvalidInput(
            "skewness: sample has zero variance".to_owned(),
        ));
    };
    let (inv_hi, inv_lo) = pow2_inv_pair(s);
    let mut s2 = NeumaierSum::new();
    let mut s3 = NeumaierSum::new();
    if inv_lo == 1.0 {
        for &v in x {
            let u = ((v * px - anchor) - mu_t) * inv_hi;
            let u2 = u * u;
            s2.add(u2);
            s3.add(u2 * u);
        }
    } else {
        for &v in x {
            let u = (((v * px - anchor) - mu_t) * inv_hi) * inv_lo;
            let u2 = u * u;
            s2.add(u2);
            s3.add(u2 * u);
        }
    }
    let n = x.len() as f64;
    let m2 = s2.sum() / n;
    if m2 <= 0.0 {
        return Err(SoError::InvalidInput(
            "skewness: sample has zero variance".to_owned(),
        ));
    }
    let m3 = s3.sum() / n;
    let g1 = m3 / (m2 * m2.sqrt());
    if bias {
        Ok(g1)
    } else {
        Ok((n * (n - 1.0)).sqrt() / (n - 2.0) * g1)
    }
}

/// Sample kurtosis matching `scipy.stats.kurtosis(x, fisher=fisher, bias=bias)`.
///
/// - `fisher = true`: excess kurtosis (normal $= 0$).
/// - `fisher = false`: Pearson kurtosis (normal $= 3$).
/// - `bias = false`: unbiased adjusted $G_2$ ($n \ge 4$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 1$ (or $n < 4$ when `bias == false`),
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or [`SoError::InvalidInput`]
/// if the sample has zero variance.
pub fn kurtosis(x: &[f64], fisher: bool, bias: bool) -> SoResult<f64> {
    let min_len = if bias { 1 } else { 4 };
    validate_min_len_finite("kurtosis", "x", x, min_len)?;
    let Some((px, anchor, mu_t, s)) = equilibrated_center(x) else {
        return Err(SoError::InvalidInput(
            "kurtosis: sample has zero variance".to_owned(),
        ));
    };
    let (inv_hi, inv_lo) = pow2_inv_pair(s);
    let mut s2 = NeumaierSum::new();
    let mut s4 = NeumaierSum::new();
    if inv_lo == 1.0 {
        for &v in x {
            let u = ((v * px - anchor) - mu_t) * inv_hi;
            let u2 = u * u;
            s2.add(u2);
            s4.add(u2 * u2);
        }
    } else {
        for &v in x {
            let u = (((v * px - anchor) - mu_t) * inv_hi) * inv_lo;
            let u2 = u * u;
            s2.add(u2);
            s4.add(u2 * u2);
        }
    }
    let n = x.len() as f64;
    let m2 = s2.sum() / n;
    if m2 <= 0.0 {
        return Err(SoError::InvalidInput(
            "kurtosis: sample has zero variance".to_owned(),
        ));
    }
    let m4 = s4.sum() / n;
    let b2 = m4 / (m2 * m2);
    let excess = if bias {
        b2 - 3.0
    } else {
        ((n * n - 1.0) * b2 - 3.0 * (n - 1.0) * (n - 1.0)) / ((n - 2.0) * (n - 3.0))
    };
    Ok(if fisher { excess } else { excess + 3.0 })
}

/// Sample quantile at probability `q` in `[0, 1]` using Hyndman–Fan method `method`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if `x` or `q` is non-finite, or
/// [`SoError::InvalidInput`] if `q` lies outside `[0, 1]`.
pub fn quantile(x: &[f64], q: f64, method: QuantileMethod) -> SoResult<f64> {
    validate_probability("q", q)?;
    let sorted = sorted_finite("x", x)?;
    Ok(quantile_sorted_unchecked(&sorted, q, method))
}

/// Evaluate multiple quantiles in `[0, 1]` with a single sort of `x`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if any entry of `x` or `qs` is non-finite, or
/// [`SoError::InvalidInput`] if any probability lies outside `[0, 1]`.
pub fn quantiles(x: &[f64], qs: &[f64], method: QuantileMethod) -> SoResult<Vec<f64>> {
    for &q in qs {
        validate_probability("q", q)?;
    }
    let sorted = sorted_finite("x", x)?;
    Ok(qs
        .iter()
        .map(|&q| quantile_sorted_unchecked(&sorted, q, method))
        .collect())
}

/// Sample median (equivalent to `quantile(x, 0.5, QuantileMethod::R7)`).
///
/// # Errors
///
/// Propagates validation errors from [`quantile`].
pub fn median(x: &[f64]) -> SoResult<f64> {
    quantile(x, 0.5, QuantileMethod::R7)
}

/// Interquartile range $Q_{0.75} - Q_{0.25}$ using Hyndman–Fan `method`.
///
/// # Errors
///
/// Propagates validation errors from [`quantiles`], or returns
/// [`SoError::NumericalInstability`] if $Q_{0.75} - Q_{0.25}$ overflows `f64::MAX`.
pub fn iqr(x: &[f64], method: QuantileMethod) -> SoResult<f64> {
    let sorted = sorted_finite("x", x)?;
    let val = quantile_sorted_unchecked(&sorted, 0.75, method)
        - quantile_sorted_unchecked(&sorted, 0.25, method);
    if !val.is_finite() {
        return Err(SoError::NumericalInstability(
            "iqr overflows f64 range".to_owned(),
        ));
    }
    Ok(val)
}

/// Overflow-safe MAD on an already-sorted non-empty finite slice.
fn mad_from_sorted(sorted: &[f64], scale_to_normal: bool) -> SoResult<f64> {
    let n = sorted.len();
    let med = quantile_sorted_unchecked(sorted, 0.5, QuantileMethod::R7);
    let max_abs = sorted[0].abs().max(sorted[n - 1].abs());
    let px = if max_abs > 1.0e300 { POW2_NEG_512 } else { 1.0 };
    let med_s = med * px;
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v * px - med_s).abs()).collect();
    sort_f64_total_in_place(&mut devs);
    let raw_s = quantile_sorted_unchecked(&devs, 0.5, QuantileMethod::R7);
    let val_s = if scale_to_normal {
        raw_s / norm_ppf(0.75)
    } else {
        raw_s
    };
    let val = if px == 1.0 {
        val_s
    } else {
        val_s * POW2_POS_512
    };
    if !val.is_finite() {
        return Err(SoError::NumericalInstability(
            "mad overflows f64 range".to_owned(),
        ));
    }
    Ok(val)
}

/// Median absolute deviation $\operatorname{median}(|x_i - \operatorname{median}(x)|)$.
///
/// When `scale_to_normal` is `true`, multiplies by the exact normal consistency
/// constant $1 / \Phi^{-1}(3/4) \approx 1.482602218505602$, matching R `mad()`
/// and `scipy.stats.median_abs_deviation(scale="normal")`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if the scaled MAD overflows `f64::MAX`.
pub fn mad(x: &[f64], scale_to_normal: bool) -> SoResult<f64> {
    let sorted = sorted_finite("x", x)?;
    mad_from_sorted(&sorted, scale_to_normal)
}

/// Mean absolute deviation from the arithmetic mean $\frac{1}{n}\sum_{i=1}^n |x_i - \bar{x}|$,
/// computed with zero heap allocations using $2^{-512}$-prescaled, Sterbenz-anchored,
/// two-pass compensated summation across the full IEEE-754 finite range.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if the result overflows `f64::MAX`.
pub fn mean_abs_dev(x: &[f64]) -> SoResult<f64> {
    validate_non_empty_finite("x", x)?;
    let n = x.len();
    if n == 1 {
        return Ok(0.0);
    }
    let mut min_x = x[0];
    let mut max_x = x[0];
    let mut max_abs = x[0].abs();
    for &v in &x[1..] {
        min_x = min_x.min(v);
        max_x = max_x.max(v);
        max_abs = max_abs.max(v.abs());
    }
    if min_x == max_x {
        return Ok(0.0);
    }

    let e_px = if max_abs > 1.0e300 { -512 } else { 0 };
    let min_s = scale_by_pow2_exp(min_x, e_px);
    let max_s = scale_by_pow2_exp(max_x, e_px);
    let anchor = sterbenz_anchor(min_s, max_s);

    let nf = n as f64;
    let mut s0 = NeumaierSum::new();
    for &v in x {
        s0.add(scale_by_pow2_exp(v, e_px) - anchor);
    }
    let mu0 = s0.sum() / nf;

    let mut s1 = NeumaierSum::new();
    for &v in x {
        s1.add((scale_by_pow2_exp(v, e_px) - anchor) - mu0);
    }
    let delta = s1.sum() / nf;

    let mut mad_acc = NeumaierSum::new();
    for &v in x {
        mad_acc.add((((scale_by_pow2_exp(v, e_px) - anchor) - mu0) - delta).abs());
    }
    let mad_val = scale_by_pow2_exp(mad_acc.sum() / nf, -e_px);
    if !mad_val.is_finite() {
        return Err(SoError::NumericalInstability(
            "mean_abs_dev overflows f64 range".to_owned(),
        ));
    }
    Ok(mad_val)
}

/// Symmetric trimmed mean discarding `floor(n * proportion_to_cut)` observations
/// from each tail (matching `scipy.stats.trim_mean`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `proportion_to_cut` is outside `[0, 0.5)`,
/// [`SoError::InsufficientObservations`] if `x` is empty or trimming leaves no elements,
/// or [`SoError::NonFiniteInput`] on non-finite input.
pub fn trimmed_mean(x: &[f64], proportion_to_cut: f64) -> SoResult<f64> {
    validate_finite_scalar("proportion_to_cut", proportion_to_cut)?;
    if !(0.0..0.5).contains(&proportion_to_cut) {
        return Err(SoError::InvalidInput(format!(
            "trimmed_mean: proportion_to_cut must lie in [0, 0.5), got {proportion_to_cut}"
        )));
    }
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let k = ((n as f64) * proportion_to_cut).floor() as usize;
    if 2 * k >= n {
        return Err(SoError::InsufficientObservations {
            context: "trimmed_mean after trimming".to_owned(),
            required: 2 * k + 1,
            actual: n,
        });
    }
    Ok(mean_unchecked(&sorted[k..n - k]))
}

/// Winsorize `x` by clamping the lowest `floor(n * lower_prop)` and highest
/// `floor(n * upper_prop)` order statistics to their boundary values, preserving
/// original element ordering.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if proportions are negative or sum to `>= 1.0`,
/// [`SoError::InsufficientObservations`] if `x` is empty, or [`SoError::NonFiniteInput`]
/// on non-finite inputs.
pub fn winsorize(x: &[f64], lower_prop: f64, upper_prop: f64) -> SoResult<Vec<f64>> {
    validate_finite_scalar("lower_prop", lower_prop)?;
    validate_finite_scalar("upper_prop", upper_prop)?;
    if lower_prop < 0.0 || upper_prop < 0.0 || lower_prop + upper_prop >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "winsorize requires lower_prop >= 0, upper_prop >= 0, lower_prop + upper_prop < 1, got ({lower_prop}, {upper_prop})"
        )));
    }
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let lo_idx = (((n as f64) * lower_prop).floor() as usize).min(n - 1);
    let hi_drop = (((n as f64) * upper_prop).floor() as usize).min(n - 1);
    let hi_idx = (n - 1 - hi_drop).max(lo_idx);
    let lo_val = sorted[lo_idx];
    let hi_val = sorted[hi_idx];
    Ok(x.iter().map(|&v| v.clamp(lo_val, hi_val)).collect())
}

/// Compute lower and upper quantile clamping bounds `(lo, hi)` for winsorization in a single
/// sort using Hyndman–Fan [`QuantileMethod`].
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `x`, `lower_q`, or `upper_q` is non-finite,
/// [`SoError::InvalidInput`] unless `0.0 <= lower_q <= upper_q <= 1.0`, or
/// [`SoError::InsufficientObservations`] if `x` is empty.
pub fn winsorize_bounds(
    x: &[f64],
    lower_q: f64,
    upper_q: f64,
    method: QuantileMethod,
) -> SoResult<(f64, f64)> {
    validate_finite_scalar("lower_q", lower_q)?;
    validate_finite_scalar("upper_q", upper_q)?;
    if !(0.0..=1.0).contains(&lower_q) || !(0.0..=1.0).contains(&upper_q) || lower_q > upper_q {
        return Err(SoError::InvalidInput(format!(
            "winsorize_bounds requires 0 <= lower_q <= upper_q <= 1, got ({lower_q}, {upper_q})"
        )));
    }
    let sorted = sorted_finite("x", x)?;
    let lo = quantile_sorted_unchecked(&sorted, lower_q, method);
    let hi = quantile_sorted_unchecked(&sorted, upper_q, method).max(lo);
    Ok((lo, hi))
}

/// Standardize `x` to zero-mean, unit-SD z-scores $(x_i - \bar{x}) / s_{\mathrm{ddof}}$ in
/// power-of-two equilibrated coordinates (scale- and shift-invariant across the full IEEE-754
/// range, including `[-1.5e308, +1.5e308]` and subnormals).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() <= ddof`,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, [`SoError::InvalidInput`] if `x`
/// has zero variance, or [`SoError::NumericalInstability`] if a standardized score overflows.
pub fn zscore(x: &[f64], ddof: usize) -> SoResult<Vec<f64>> {
    validate_min_len_finite("zscore", "x", x, ddof.saturating_add(1))?;
    let Some((px, anchor, mu_t, s)) = equilibrated_center(x) else {
        return Err(SoError::InvalidInput(
            "zscore: sample has zero variance".to_owned(),
        ));
    };
    let nf = x.len() as f64;
    let (inv_hi, inv_lo) = pow2_inv_pair(s);
    let mut out: Vec<f64> = if inv_lo == 1.0 {
        x.iter()
            .map(|&v| ((v * px - anchor) - mu_t) * inv_hi)
            .collect()
    } else {
        x.iter()
            .map(|&v| (((v * px - anchor) - mu_t) * inv_hi) * inv_lo)
            .collect()
    };
    let u_bar = neumaier_sum(&out)? / nf;
    for val in &mut out {
        *val -= u_bar;
    }
    let norm = l2_norm(&out);
    let sigma_tilde = norm / ((x.len() - ddof) as f64).sqrt();
    if !sigma_tilde.is_finite() || sigma_tilde <= 0.0 {
        return Err(SoError::InvalidInput(
            "zscore: sample has zero variance".to_owned(),
        ));
    }
    for val in &mut out {
        *val /= sigma_tilde;
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(
                "zscore: standardized value overflows f64 range".to_owned(),
            ));
        }
    }
    Ok(out)
}

/// Standardize `x` using non-negative sample `weights` (with optional Kish unbiased
/// `reliability_weights` denominator) in power-of-two equilibrated coordinates.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != weights.len()`,
/// [`SoError::InsufficientObservations`] if empty, [`SoError::NonFiniteInput`] on non-finite
/// entries, [`SoError::InvalidInput`] on negative weights, zero total weight, fewer than two
/// positive weights when `reliability_weights == true`, or zero active variance, or
/// [`SoError::NumericalInstability`] if any standardized entry overflows `f64::MAX`.
pub fn weighted_zscore(
    x: &[f64],
    weights: &[f64],
    reliability_weights: bool,
) -> SoResult<Vec<f64>> {
    validate_same_len_finite("weighted_zscore", "x", x, "weights", weights, 1)?;
    let mut pos_count = 0usize;
    let mut w_max = 0.0_f64;
    for (idx, &w) in weights.iter().enumerate() {
        if w < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "weighted_zscore: weight at index {idx} must be non-negative, got {w}"
            )));
        }
        if w > 0.0 {
            pos_count += 1;
            w_max = w_max.max(w);
        }
    }
    if pos_count == 0 {
        return Err(SoError::InvalidInput(
            "weighted_zscore: sum of weights must be strictly positive".to_owned(),
        ));
    }
    if reliability_weights && pos_count < 2 {
        return Err(SoError::InvalidInput(
            "weighted_zscore: reliability weights require at least two positive weights".to_owned(),
        ));
    }

    let e_w = pow2_exponent(w_max);
    let mut v1 = NeumaierSum::new();
    let mut v2 = NeumaierSum::new();
    for &w in weights {
        if w > 0.0 {
            let wt = scale_by_pow2_exp(w, -e_w);
            v1.add(wt);
            v2.add(wt * wt);
        }
    }
    let s1 = v1.sum();
    let denom = if reliability_weights {
        let d = s1 - v2.sum() / s1;
        if d <= 0.0 || !d.is_finite() {
            return Err(SoError::InvalidInput(
                "weighted_zscore: reliability weights require at least two positive weights"
                    .to_owned(),
            ));
        }
        d
    } else {
        s1
    };

    let mut min_act = f64::INFINITY;
    let mut max_act = f64::NEG_INFINITY;
    let mut max_abs_all = 0.0_f64;
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        max_abs_all = max_abs_all.max(xi.abs());
        if wi > 0.0 {
            min_act = min_act.min(xi);
            max_act = max_act.max(xi);
        }
    }
    if min_act == max_act {
        return Err(SoError::InvalidInput(
            "weighted_zscore: active observations have zero variance".to_owned(),
        ));
    }

    let e_px = if max_abs_all > 1.0e300 { -512 } else { 0 };
    let anchor = sterbenz_anchor(
        scale_by_pow2_exp(min_act, e_px),
        scale_by_pow2_exp(max_act, e_px),
    );

    let mut sum0 = NeumaierSum::new();
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        if wi > 0.0 {
            let wt = scale_by_pow2_exp(wi, -e_w);
            sum0.add(wt * (scale_by_pow2_exp(xi, e_px) - anchor));
        }
    }
    let mu0 = sum0.sum() / s1;

    let mut sum1 = NeumaierSum::new();
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        if wi > 0.0 {
            let wt = scale_by_pow2_exp(wi, -e_w);
            sum1.add(wt * ((scale_by_pow2_exp(xi, e_px) - anchor) - mu0));
        }
    }
    let delta_mu = sum1.sum() / s1;

    let mut max_d_act = 0.0_f64;
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        if wi > 0.0 {
            let d = (((scale_by_pow2_exp(xi, e_px) - anchor) - mu0) - delta_mu).abs();
            max_d_act = max_d_act.max(d);
        }
    }
    if max_d_act == 0.0 || !max_d_act.is_finite() {
        return Err(SoError::InvalidInput(
            "weighted_zscore: active observations have zero variance".to_owned(),
        ));
    }

    let e_d = pow2_exponent(max_d_act);
    let mut num_acc = NeumaierSum::new();
    for (&xi, &wi) in x.iter().zip(weights.iter()) {
        if wi > 0.0 {
            let wt = scale_by_pow2_exp(wi, -e_w);
            let u = scale_by_pow2_exp(
                ((scale_by_pow2_exp(xi, e_px) - anchor) - mu0) - delta_mu,
                -e_d,
            );
            num_acc.add(wt * u * u);
        }
    }
    let sigma_tilde = (num_acc.sum() / denom).sqrt();
    if sigma_tilde <= 0.0 || !sigma_tilde.is_finite() {
        return Err(SoError::InvalidInput(
            "weighted_zscore: active observations have zero variance".to_owned(),
        ));
    }

    let mut out = Vec::with_capacity(x.len());
    for &xi in x {
        let u = scale_by_pow2_exp(
            ((scale_by_pow2_exp(xi, e_px) - anchor) - mu0) - delta_mu,
            -e_d,
        );
        let z = u / sigma_tilde;
        if !z.is_finite() {
            return Err(SoError::NumericalInstability(
                "weighted_zscore: standardized value overflows f64 range".to_owned(),
            ));
        }
        out.push(z);
    }
    Ok(out)
}

/// Streaming Welford/Chan accumulator with dynamic power-of-two scaling for overflow-free
/// online mean, variance, and standard deviation across the full IEEE-754 finite range.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct WelfordAccumulator {
    count: usize,
    mean: f64,
    mean_comp: f64,
    scale_exp: i32,
    scaled_m2: f64,
}

impl WelfordAccumulator {
    /// Construct an empty streaming accumulator (`count == 0`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            mean_comp: 0.0,
            scale_exp: 0,
            scaled_m2: 0.0,
        }
    }

    /// Number of observations accumulated so far.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Ingest one finite observation `x`, leaving `self` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `x` is non-finite, or
    /// [`SoError::NumericalInstability`] on count or arithmetic overflow.
    pub fn update(&mut self, x: f64) -> SoResult<()> {
        if !x.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "x".to_owned(),
                index: 0,
            });
        }
        if self.count == 0 {
            self.count = 1;
            self.mean = x;
            self.mean_comp = 0.0;
            self.scale_exp = 0;
            self.scaled_m2 = 0.0;
            return Ok(());
        }
        let new_count = self.count.checked_add(1).ok_or_else(|| {
            SoError::NumericalInstability("WelfordAccumulator::update count overflowed".to_owned())
        })?;
        let nf = new_count as f64;
        let shift_exp = if x.abs().max(self.mean.abs()) > 1.0e300 {
            1
        } else {
            0
        };
        let d_sh = if shift_exp == 1 {
            (0.5 * x - 0.5 * self.mean) - 0.5 * self.mean_comp
        } else {
            (x - self.mean) - self.mean_comp
        };
        let step = scale_by_pow2_exp(d_sh / nf, shift_exp);
        let (m_hi, e1) = two_sum(self.mean, step);
        let (new_mean, new_mean_comp) = two_sum(m_hi, self.mean_comp + e1);
        if !new_mean.is_finite() || !new_mean_comp.is_finite() {
            return Err(SoError::NumericalInstability(
                "WelfordAccumulator::update mean overflowed".to_owned(),
            ));
        }

        let d2_sh = if shift_exp == 1 {
            (0.5 * x - 0.5 * new_mean) - 0.5 * new_mean_comp
        } else {
            (x - new_mean) - new_mean_comp
        };
        if d_sh == 0.0 || d2_sh == 0.0 {
            self.count = new_count;
            self.mean = new_mean;
            self.mean_comp = new_mean_comp;
            return Ok(());
        }

        let e_d = pow2_exponent(d_sh.abs().max(d2_sh.abs())) + shift_exp;
        let (mut new_exp, mut new_m2) = if self.scaled_m2 == 0.0 {
            let u1 = scale_by_pow2_exp(d_sh, shift_exp - e_d);
            let u2 = scale_by_pow2_exp(d2_sh, shift_exp - e_d);
            (e_d, (u1 * u2).max(0.0))
        } else {
            let target_exp = self.scale_exp.max(e_d);
            let old_rescaled = scale_by_pow2_exp(self.scaled_m2, 2 * (self.scale_exp - target_exp));
            let u1 = scale_by_pow2_exp(d_sh, shift_exp - target_exp);
            let u2 = scale_by_pow2_exp(d2_sh, shift_exp - target_exp);
            (target_exp, old_rescaled + (u1 * u2).max(0.0))
        };
        if new_m2 > 1.0e100 {
            let bump = pow2_exponent(new_m2) / 2;
            if bump > 0 {
                new_m2 = scale_by_pow2_exp(new_m2, -2 * bump);
                new_exp += bump;
            }
        }
        if !new_m2.is_finite() {
            return Err(SoError::NumericalInstability(
                "WelfordAccumulator::update M2 overflowed".to_owned(),
            ));
        }

        self.count = new_count;
        self.mean = new_mean;
        self.mean_comp = new_mean_comp;
        self.scale_exp = new_exp;
        self.scaled_m2 = new_m2;
        Ok(())
    }

    /// Merge another accumulator into `self` via exact Chan–Golub–LeVeque parallel merging,
    /// leaving `self` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NumericalInstability`] on count or arithmetic overflow.
    pub fn merge(&mut self, other: &Self) -> SoResult<()> {
        if other.count == 0 {
            return Ok(());
        }
        if self.count == 0 {
            *self = *other;
            return Ok(());
        }
        let n_a = self.count.checked_add(other.count).ok_or_else(|| {
            SoError::NumericalInstability("WelfordAccumulator::merge count overflowed".to_owned())
        })?;
        let n_b = self.count as f64;
        let n_c = other.count as f64;
        let n_af = n_a as f64;
        let shift_exp = if other.mean.abs().max(self.mean.abs()) > 1.0e300 {
            1
        } else {
            0
        };
        let d_sh = if shift_exp == 1 {
            (0.5 * other.mean - 0.5 * self.mean) + (0.5 * other.mean_comp - 0.5 * self.mean_comp)
        } else {
            (other.mean - self.mean) + (other.mean_comp - self.mean_comp)
        };
        let step = scale_by_pow2_exp((n_c / n_af) * d_sh, shift_exp);
        let (m_hi, e1) = two_sum(self.mean, step);
        let (new_mean, new_mean_comp) = two_sum(m_hi, self.mean_comp + e1);
        if !new_mean.is_finite() || !new_mean_comp.is_finite() {
            return Err(SoError::NumericalInstability(
                "WelfordAccumulator::merge mean overflowed".to_owned(),
            ));
        }

        let w = (n_b / n_af) * n_c;
        let mut target_exp = if self.scaled_m2 > 0.0 && other.scaled_m2 > 0.0 {
            self.scale_exp.max(other.scale_exp)
        } else if self.scaled_m2 > 0.0 {
            self.scale_exp
        } else if other.scaled_m2 > 0.0 {
            other.scale_exp
        } else {
            0
        };
        if d_sh != 0.0 {
            let e_term = pow2_exponent(d_sh.abs()) + shift_exp + (pow2_exponent(w) / 2);
            target_exp = if self.scaled_m2 == 0.0 && other.scaled_m2 == 0.0 {
                e_term
            } else {
                target_exp.max(e_term)
            };
        }

        let m2_b = if self.scaled_m2 > 0.0 {
            scale_by_pow2_exp(self.scaled_m2, 2 * (self.scale_exp - target_exp))
        } else {
            0.0
        };
        let m2_c = if other.scaled_m2 > 0.0 {
            scale_by_pow2_exp(other.scaled_m2, 2 * (other.scale_exp - target_exp))
        } else {
            0.0
        };
        let d_scaled = scale_by_pow2_exp(d_sh, shift_exp - target_exp);
        let mut new_m2 = m2_b + m2_c + w * (d_scaled * d_scaled);
        let mut new_exp = target_exp;
        if new_m2 > 1.0e100 {
            let bump = pow2_exponent(new_m2) / 2;
            if bump > 0 {
                new_m2 = scale_by_pow2_exp(new_m2, -2 * bump);
                new_exp += bump;
            }
        }
        if !new_m2.is_finite() {
            return Err(SoError::NumericalInstability(
                "WelfordAccumulator::merge M2 overflowed".to_owned(),
            ));
        }

        self.count = n_a;
        self.mean = new_mean;
        self.mean_comp = new_mean_comp;
        self.scale_exp = new_exp;
        self.scaled_m2 = new_m2;
        Ok(())
    }

    /// Running arithmetic mean.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.count() == 0`.
    pub fn mean(&self) -> SoResult<f64> {
        if self.count == 0 {
            return Err(SoError::InsufficientObservations {
                context: "WelfordAccumulator::mean".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        Ok(self.mean + self.mean_comp)
    }

    /// Running variance with denominator `count - ddof`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.count() <= ddof`, or
    /// [`SoError::NumericalInstability`] if the true variance overflows `f64::MAX`.
    pub fn variance(&self, ddof: usize) -> SoResult<f64> {
        if self.count <= ddof {
            return Err(SoError::InsufficientObservations {
                context: "WelfordAccumulator::variance".to_owned(),
                required: ddof.saturating_add(1),
                actual: self.count,
            });
        }
        if self.scaled_m2 == 0.0 {
            return Ok(0.0);
        }
        let var = scale_by_pow2_exp(
            self.scaled_m2 / ((self.count - ddof) as f64),
            2 * self.scale_exp,
        );
        if !var.is_finite() {
            return Err(SoError::NumericalInstability(
                "WelfordAccumulator::variance overflows f64 range".to_owned(),
            ));
        }
        Ok(var)
    }

    /// Running standard deviation with denominator `count - ddof`, remaining finite even when
    /// variance overflows `f64::MAX` (e.g., `[-1e308, +1e308]`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.count() <= ddof`, or
    /// [`SoError::NumericalInstability`] if the true standard deviation overflows `f64::MAX`.
    pub fn std_dev(&self, ddof: usize) -> SoResult<f64> {
        if self.count <= ddof {
            return Err(SoError::InsufficientObservations {
                context: "WelfordAccumulator::std_dev".to_owned(),
                required: ddof.saturating_add(1),
                actual: self.count,
            });
        }
        if self.scaled_m2 == 0.0 {
            return Ok(0.0);
        }
        let sd = scale_by_pow2_exp(
            (self.scaled_m2 / ((self.count - ddof) as f64)).sqrt(),
            self.scale_exp,
        );
        if !sd.is_finite() {
            return Err(SoError::NumericalInstability(
                "WelfordAccumulator::std_dev overflows f64 range".to_owned(),
            ));
        }
        Ok(sd)
    }
}

/// Huber M-estimator of location with fixed normal-consistent MAD scale
/// (matching `MASS::huber` when scale is held at MAD).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] on non-finite inputs, [`SoError::InvalidInput`]
/// if `c <= 0`, `tol <= 0`, or `max_iter == 0`, or [`SoError::ConvergenceFailure`]
/// if IRLS does not converge within `max_iter` iterations.
pub fn huber_location(x: &[f64], c: f64, tol: f64, max_iter: usize) -> SoResult<f64> {
    validate_positive("c", c)?;
    validate_positive("tol", tol)?;
    if max_iter == 0 {
        return Err(SoError::InvalidInput(
            "huber_location: max_iter must be at least 1".to_owned(),
        ));
    }
    let sorted = sorted_finite("x", x)?;
    let mut mu = quantile_sorted_unchecked(&sorted, 0.5, QuantileMethod::R7);
    let mut devs: Vec<f64> = sorted.iter().map(|&v| (v - mu).abs()).collect();
    devs.sort_unstable_by(f64::total_cmp);
    let scale = quantile_sorted_unchecked(&devs, 0.5, QuantileMethod::R7) / norm_ppf(0.75);
    if scale == 0.0 {
        return Ok(mu);
    }

    for _ in 0..max_iter {
        let mut w_sum = NeumaierSum::new();
        let mut wx_sum = NeumaierSum::new();
        for &xi in x {
            let r = (xi - mu).abs() / scale;
            let w = if r <= c { 1.0 } else { c / r };
            w_sum.add(w);
            wx_sum.add(w * xi);
        }
        let mu_next = wx_sum.sum() / w_sum.sum();
        if (mu_next - mu).abs() <= tol * scale {
            return Ok(mu_next);
        }
        mu = mu_next;
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "huber_location".to_owned(),
        iterations: max_iter,
        detail: format!("step size exceeded tol * scale ({:.3e})", tol * scale),
    })
}

/// Find the 0-based `k`-th smallest value in the union of two sorted virtual slices
/// `L` (length `nl`, values `y[i] - y[i - 1 - a]`) and `R` (length `nr`, values `y[i + b] - y[i]`).
fn kth_distance_from_sorted(y: &[f64], i: usize, k: usize) -> f64 {
    let nl = i;
    let nr = y.len() - i;
    let yi = y[i];
    let target = k + 1;

    let mut lo = target.saturating_sub(nr);
    let mut hi = target.min(nl);
    while lo < hi {
        let a = lo + (hi - lo) / 2;
        let b = target - a;
        let l_right = yi - y[i - 1 - a];
        let r_left = y[i + b - 1] - yi;
        if l_right < r_left {
            lo = a + 1;
        } else {
            hi = a;
        }
    }
    let a = lo;
    let b = target - a;
    let cand_l = if a > 0 {
        yi - y[i - a]
    } else {
        f64::NEG_INFINITY
    };
    let cand_r = if b > 0 {
        y[i + b - 1] - yi
    } else {
        f64::NEG_INFINITY
    };
    cand_l.max(cand_r)
}

/// Rousseeuw & Croux (1993) highly robust $S_n$ scale estimator in $O(n \log n)$ time.
///
/// Computes $S_n = c_n \cdot 1.1926 \cdot \operatorname{lomed}_i \operatorname{himed}_j |x_i - x_j|$
/// with the Croux & Rousseeuw (1992) finite-sample consistency factor $c_n$
/// (matching R `robustbase::Sn(..., finite.corr = TRUE)`). Achieves 50% breakdown point
/// and 58% Gaussian efficiency without requiring symmetry.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn sn_scale(x: &[f64]) -> SoResult<f64> {
    validate_min_len_finite("sn_scale", "x", x, 2)?;
    let mut y = x.to_vec();
    sort_f64_total_in_place(&mut y);
    let n = y.len();

    let hi_idx = n / 2;
    let mut a = Vec::with_capacity(n);
    for i in 0..n {
        a.push(kth_distance_from_sorted(&y, i, hi_idx));
    }
    sort_f64_total_in_place(&mut a);
    let lomed = a[(n - 1) / 2];

    let cn = match n {
        2 => 0.743,
        3 => 1.851,
        4 => 0.954,
        5 => 1.351,
        6 => 0.993,
        7 => 1.198,
        8 => 1.005,
        9 => 1.131,
        _ if !n.is_multiple_of(2) => (n as f64) / ((n as f64) - 0.9),
        _ => 1.0,
    };
    Ok(cn * 1.1926 * lomed)
}

/// Count pairwise differences `y[j] - y[i] <= threshold` ($i < j$) on sorted `y`,
/// also returning `(max_le, min_gt)` for exact endpoint snapping.
fn count_pairwise_diffs_le(y: &[f64], threshold: f64) -> (u64, f64, f64) {
    let n = y.len();
    let mut count = 0u64;
    let mut max_le = f64::NEG_INFINITY;
    let mut min_gt = f64::INFINITY;
    let mut j = 1usize;

    for (i, &yi) in y.iter().enumerate() {
        if j <= i {
            j = i + 1;
        }
        while j < n && y[j] - yi <= threshold {
            j += 1;
        }
        if j > i + 1 {
            count += (j - i - 1) as u64;
            let cand_le = y[j - 1] - yi;
            if cand_le > max_le {
                max_le = cand_le;
            }
        }
        if j < n {
            let cand_gt = y[j] - yi;
            if cand_gt < min_gt {
                min_gt = cand_gt;
            }
        }
    }
    (count, max_le, min_gt)
}

/// Rousseeuw & Croux (1993) highly robust $Q_n$ scale estimator in $O(n \log n)$ time
/// and $O(1)$ extra space beyond sorting.
///
/// Computes $Q_n = d_n \cdot \frac{1}{\sqrt{2}\,\Phi^{-1}(5/8)} \cdot \{|x_i - x_j| : i < j\}_{(k)}$
/// where $h = \lfloor n / 2 \rfloor + 1$ and $k = \binom{h}{2}$, with Croux & Rousseeuw (1992)
/// finite-sample correction $d_n$ (matching R `robustbase::Qn(..., finite.corr = TRUE)`).
/// Achieves 50% breakdown point and 82% Gaussian efficiency.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn qn_scale(x: &[f64]) -> SoResult<f64> {
    validate_min_len_finite("qn_scale", "x", x, 2)?;
    let mut y = x.to_vec();
    sort_f64_total_in_place(&mut y);
    let n = y.len();
    let h = (n / 2 + 1) as u64;
    let k = h * (h - 1) / 2;

    let (cnt0, _, min_pos) = count_pairwise_diffs_le(&y, 0.0);
    let kth_diff = if cnt0 >= k {
        0.0
    } else {
        let mut lo = min_pos;
        let mut hi = y[n - 1] - y[0];
        for _ in 0..64 {
            if lo >= hi {
                break;
            }
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                let (cnt_lo, _, _) = count_pairwise_diffs_le(&y, lo);
                if cnt_lo >= k {
                    hi = lo;
                }
                break;
            }
            let (cnt, max_le, min_gt) = count_pairwise_diffs_le(&y, mid);
            if cnt >= k {
                hi = max_le;
            } else {
                lo = min_gt;
            }
        }
        hi
    };

    let consistency = 1.0 / (SQRT_2 * norm_ppf(0.625));
    let dn = match n {
        2 => 0.399_356,
        3 => 0.993_65,
        4 => 0.513_21,
        5 => 0.844_01,
        6 => 0.612_20,
        7 => 0.858_77,
        8 => 0.669_93,
        9 => 0.873_44,
        10 => 0.720_14,
        11 => 0.889_06,
        12 => 0.757_43,
        _ if !n.is_multiple_of(2) => (n as f64) / ((n as f64) + 1.4),
        _ => (n as f64) / ((n as f64) + 3.8),
    };
    Ok(dn * consistency * kth_diff)
}

#[inline]
fn cmp_zero_canon(a: f64, b: f64, ascending: bool) -> Ordering {
    let ca = if a == 0.0 { 0.0 } else { a };
    let cb = if b == 0.0 { 0.0 } else { b };
    if ascending {
        ca.total_cmp(&cb)
    } else {
        cb.total_cmp(&ca)
    }
}

/// Fused finiteness validation and 3-regime 64-bit pass-skipping LSD radix sort producing
/// the canonical order permutation (`-0.0 == +0.0`, stable ascending index tie-break) in
/// `order_scratch`. Returns `Ok(true)` if all values in `x` are identical (constant slice).
fn sort_order_canon_zero_into(
    x: &[f64],
    ascending: bool,
    order_scratch: &mut [usize],
) -> SoResult<bool> {
    let n = x.len();
    debug_assert_eq!(n, order_scratch.len());
    if n == 0 {
        return Ok(true);
    }
    let v0 = x[0];
    if !v0.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "x".to_owned(),
            index: 0,
        });
    }
    if n == 1 {
        order_scratch[0] = 0;
        return Ok(true);
    }

    let inv_mask = if ascending { 0_u64 } else { u64::MAX };
    let k0 = f64_to_sortable_u64_canon_zero(v0) ^ inv_mask;

    if n <= 16 {
        let mut pairs = [RadixKeyIdx { key: 0, idx: 0 }; 16];
        let mut or_diff = 0_u64;
        for (i, (&v, slot)) in x.iter().zip(pairs[..n].iter_mut()).enumerate() {
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "x".to_owned(),
                    index: i,
                });
            }
            let k = f64_to_sortable_u64_canon_zero(v) ^ inv_mask;
            or_diff |= k ^ k0;
            *slot = RadixKeyIdx {
                key: k,
                idx: i as u32,
            };
        }
        if or_diff == 0 {
            for (i, slot) in order_scratch.iter_mut().enumerate() {
                *slot = i;
            }
            return Ok(true);
        }
        pairs[..n].sort_unstable();
        for (slot, entry) in order_scratch.iter_mut().zip(pairs[..n].iter()) {
            *slot = entry.idx as usize;
        }
        return Ok(false);
    }

    if n <= 128 {
        let mut pairs = [RadixKeyIdx { key: 0, idx: 0 }; 128];
        let mut or_diff = 0_u64;
        for (i, (&v, slot)) in x.iter().zip(pairs[..n].iter_mut()).enumerate() {
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "x".to_owned(),
                    index: i,
                });
            }
            let k = f64_to_sortable_u64_canon_zero(v) ^ inv_mask;
            or_diff |= k ^ k0;
            *slot = RadixKeyIdx {
                key: k,
                idx: i as u32,
            };
        }
        if or_diff == 0 {
            for (i, slot) in order_scratch.iter_mut().enumerate() {
                *slot = i;
            }
            return Ok(true);
        }
        pairs[..n].sort_unstable();
        for (slot, entry) in order_scratch.iter_mut().zip(pairs[..n].iter()) {
            *slot = entry.idx as usize;
        }
        return Ok(false);
    }

    if n > (u32::MAX as usize) {
        validate_finite_slice("x", x)?;
        for (i, slot) in order_scratch.iter_mut().enumerate() {
            *slot = i;
        }
        order_scratch.sort_unstable_by(|&a, &b| {
            cmp_zero_canon(x[a], x[b], ascending).then_with(|| a.cmp(&b))
        });
        return Ok(x[order_scratch[0]] == x[order_scratch[n - 1]]);
    }

    let mut run_radix = |scratch: &mut RadixScratch| -> SoResult<bool> {
        scratch.pairs_a.clear();
        scratch.pairs_a.reserve(n);
        let mut or_diff = 0_u64;
        for (i, &v) in x.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "x".to_owned(),
                    index: i,
                });
            }
            let k = f64_to_sortable_u64_canon_zero(v) ^ inv_mask;
            or_diff |= k ^ k0;
            scratch.pairs_a.push(RadixKeyIdx {
                key: k,
                idx: i as u32,
            });
        }
        if or_diff == 0 {
            for (i, slot) in order_scratch.iter_mut().enumerate() {
                *slot = i;
            }
            return Ok(true);
        }
        scratch.pairs_b.resize(n, RadixKeyIdx { key: 0, idx: 0 });
        let in_dst = if n < 2048 {
            radix_sort_pairs_8bit(
                &mut scratch.pairs_a[..n],
                &mut scratch.pairs_b[..n],
                or_diff,
            )
        } else {
            scratch.prepare_hist11();
            radix_sort_pairs_11bit(
                &mut scratch.pairs_a[..n],
                &mut scratch.pairs_b[..n],
                &mut scratch.hist11[..6],
                or_diff,
            )
        };
        let sorted = if in_dst {
            &scratch.pairs_b[..n]
        } else {
            &scratch.pairs_a[..n]
        };
        for (slot, entry) in order_scratch.iter_mut().zip(sorted.iter()) {
            *slot = entry.idx as usize;
        }
        if n > RADIX_SCRATCH_RETAIN_CAP {
            scratch.pairs_a = Vec::new();
            scratch.pairs_b = Vec::new();
        }
        Ok(false)
    };

    let tls_result = RADIX_SCRATCH.try_with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            Some(run_radix(&mut scratch))
        } else {
            None
        }
    });
    match tls_result {
        Ok(Some(res)) => res,
        _ => {
            let mut scratch = RadixScratch::new();
            run_radix(&mut scratch)
        }
    }
}

/// Assign 1-based tie-aware ranks into `out` given a pre-validated sorted index slice
/// `sorted_indices` indexing into `x`.
#[inline]
fn assign_ranks_from_sorted_unchecked(
    x: &[f64],
    sorted_indices: &[usize],
    method: TieMethod,
    out: &mut [f64],
) {
    let k = sorted_indices.len();
    let mut start = 0usize;
    let mut dense_rank = 0usize;
    while start < k {
        let val = x[sorted_indices[start]];
        let mut end = start + 1;
        while end < k && x[sorted_indices[end]] == val {
            end += 1;
        }
        dense_rank += 1;
        match method {
            TieMethod::Average => {
                let r = 0.5 * ((start + 1) as f64 + (end as f64));
                for &idx in &sorted_indices[start..end] {
                    out[idx] = r;
                }
            }
            TieMethod::Min => {
                let r = (start + 1) as f64;
                for &idx in &sorted_indices[start..end] {
                    out[idx] = r;
                }
            }
            TieMethod::Max => {
                let r = end as f64;
                for &idx in &sorted_indices[start..end] {
                    out[idx] = r;
                }
            }
            TieMethod::Dense => {
                let r = dense_rank as f64;
                for &idx in &sorted_indices[start..end] {
                    out[idx] = r;
                }
            }
            TieMethod::Ordinal => {
                for (offset, &idx) in sorted_indices[start..end].iter().enumerate() {
                    out[idx] = (start + offset + 1) as f64;
                }
            }
        }
        start = end;
    }
}

/// Zero-allocation in-place 1-based ranking from a caller-provided sorted index permutation
/// (or filtered subset of finite indices) into `out`.
///
/// Each `idx` in `sorted_indices` must satisfy `idx < x.len()` and `x[idx].is_finite()`.
/// Values at indices not present in `sorted_indices` are never accessed (so `x` may contain
/// `NaN` at excluded positions during linear-time subset filtering), and untouched entries
/// of `out` are left unmodified. Ranks `1..=sorted_indices.len()` match [`rank_data_into`]
/// bit-for-bit (`0`-ULP) when `sorted_indices` is a canonical sorted order of `x`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `sorted_indices` is empty,
/// [`SoError::DimensionMismatch`] if `out.len() != x.len()`,
/// [`SoError::InvalidInput`] if any index in `sorted_indices` is `>= x.len()`, or
/// [`SoError::NonFiniteInput`] if `x[idx]` is non-finite for any `idx` in `sorted_indices`.
pub fn rank_from_sorted_indices_into(
    x: &[f64],
    sorted_indices: &[usize],
    method: TieMethod,
    out: &mut [f64],
) -> SoResult<()> {
    if sorted_indices.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "rank_from_sorted_indices_into".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if out.len() != x.len() {
        return Err(SoError::DimensionMismatch {
            context: "rank_from_sorted_indices_into out".to_owned(),
            expected: x.len(),
            actual: out.len(),
        });
    }
    for &idx in sorted_indices {
        let Some(&v) = x.get(idx) else {
            return Err(SoError::InvalidInput(format!(
                "rank_from_sorted_indices_into: index {idx} out of bounds for slice length {}",
                x.len()
            )));
        };
        if !v.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "x".to_owned(),
                index: idx,
            });
        }
    }
    assign_ranks_from_sorted_unchecked(x, sorted_indices, method, out);
    Ok(())
}

/// Zero-allocation in-place 1-based ranking into caller-provided `order_scratch` and `out`
/// buffers according to [`TieMethod`] and sort direction (`ascending`).
///
/// Canonicalizes `-0.0` and `+0.0` as equal so [`TieMethod::Ordinal`] preserves input order
/// across signed zeros, and dispatches across three exact size regimes (`<= 128` inline
/// `(u64, u32)` sort, `129..2048` 8-bit pass-skipping LSD radix sort, `>= 2048` 11-bit
/// 6-pass pass-skipping LSD radix sort) with `0`-ULP parity to comparison-based sorting.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::DimensionMismatch`] if `order_scratch.len() != x.len()` or
/// `out.len() != x.len()`, or [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn rank_data_into(
    x: &[f64],
    method: TieMethod,
    ascending: bool,
    order_scratch: &mut [usize],
    out: &mut [f64],
) -> SoResult<()> {
    let n = x.len();
    if n == 0 {
        return validate_non_empty("x", x);
    }
    if order_scratch.len() != n {
        validate_finite_slice("x", x)?;
        return Err(SoError::DimensionMismatch {
            context: "rank_data_into order_scratch".to_owned(),
            expected: n,
            actual: order_scratch.len(),
        });
    }
    if out.len() != n {
        validate_finite_slice("x", x)?;
        return Err(SoError::DimensionMismatch {
            context: "rank_data_into out".to_owned(),
            expected: n,
            actual: out.len(),
        });
    }

    let is_const = sort_order_canon_zero_into(x, ascending, order_scratch)?;
    if is_const {
        match method {
            TieMethod::Average => out.fill(0.5 * ((n + 1) as f64)),
            TieMethod::Min | TieMethod::Dense => out.fill(1.0),
            TieMethod::Max => out.fill(n as f64),
            TieMethod::Ordinal => {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = (i + 1) as f64;
                }
            }
        }
        return Ok(());
    }

    assign_ranks_from_sorted_unchecked(x, order_scratch, method, out);
    Ok(())
}

/// Assign 1-based ranks to `x` according to [`TieMethod`], matching `scipy.stats.rankdata`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn rank_data(x: &[f64], method: TieMethod) -> SoResult<Vec<f64>> {
    validate_non_empty_finite("x", x)?;
    let n = x.len();
    let mut order = vec![0usize; n];
    let mut ranks = vec![0.0_f64; n];
    rank_data_into(x, method, true, &mut order, &mut ranks)?;
    Ok(ranks)
}

/// Van der Waerden rank-based inverse normal (Rank-Gauss) transformation:
/// $z_i = \Phi^{-1}\!\big(r_i / (n + 1)\big)$ with exact 0-ULP odd symmetry
/// (`rank_gauss(-x, TieMethod::Average) == -rank_gauss(x, TieMethod::Average)`) and
/// upper-tail evaluation via [`so_special::norm_isf`] to avoid `1 - p` cancellation.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn rank_gauss(x: &[f64], method: TieMethod) -> SoResult<Vec<f64>> {
    let mut ranks = rank_data(x, method)?;
    let denom = (x.len() + 1) as f64;
    for r in &mut ranks {
        let two_r = 2.0 * *r;
        *r = if two_r == denom {
            0.0
        } else if two_r < denom {
            norm_ppf(*r / denom)
        } else {
            norm_isf((denom - *r) / denom)
        };
    }
    Ok(ranks)
}

/// Empirical cumulative distribution function returning `(unique_sorted_values, cdf)`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::NonFiniteInput`] if any observation is non-finite.
pub fn ecdf(x: &[f64]) -> SoResult<(Vec<f64>, Vec<f64>)> {
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let nf = n as f64;
    let mut values = Vec::new();
    let mut cdf = Vec::new();
    let mut i = 0usize;
    while i < n {
        let v = sorted[i];
        let mut end = i + 1;
        while end < n && sorted[end] == v {
            end += 1;
        }
        values.push(v);
        cdf.push((end as f64) / nf);
        i = end;
    }
    Ok((values, cdf))
}

/// Compute a comprehensive [`DescribeSummary`] in one pass over sorted data.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if any observation is non-finite, or
/// [`SoError::NumericalInstability`] if summary spread statistics (`variance`, `std`,
/// `iqr`, or `mad`) overflow `f64::MAX`.
pub fn describe(x: &[f64]) -> SoResult<DescribeSummary> {
    let sorted = sorted_finite("x", x)?;
    let n = sorted.len();
    let mu = mean_unchecked(x);
    let (var, std) = if n >= 2 {
        (variance(x, 1)?, std_dev(x, 1)?)
    } else {
        (0.0, 0.0)
    };
    let q25 = quantile_sorted_unchecked(&sorted, 0.25, QuantileMethod::R7);
    let med = quantile_sorted_unchecked(&sorted, 0.50, QuantileMethod::R7);
    let q75 = quantile_sorted_unchecked(&sorted, 0.75, QuantileMethod::R7);
    let iqr_val = q75 - q25;
    if !iqr_val.is_finite() {
        return Err(SoError::NumericalInstability(
            "describe: iqr overflows f64 range".to_owned(),
        ));
    }
    let mad_val = mad_from_sorted(&sorted, true)?;

    let has_spread = sorted[0] < sorted[n - 1];
    let skew_opt = if n >= 3 && has_spread {
        skewness(x, false).ok()
    } else {
        None
    };
    let kurt_opt = if n >= 4 && has_spread {
        kurtosis(x, true, false).ok()
    } else {
        None
    };

    Ok(DescribeSummary {
        count: n,
        mean: mu,
        std,
        variance: var,
        min: sorted[0],
        q25,
        median: med,
        q75,
        max: sorted[n - 1],
        iqr: iqr_val,
        mad: mad_val,
        skewness: skew_opt,
        kurtosis: kurt_opt,
    })
}

/// Out-of-sample predictive $R^2$ comparing predictions `y_pred` against realized values `y_true`.
///
/// Computes
/// $$R^2_{\text{OOS}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\text{SS}_{\text{bench}}},$$
/// where $\text{SS}_{\text{bench}} = \sum_{i=1}^n y_i^2$ when `zero_benchmark` is `true`
/// (Campbell–Thompson zero benchmark) and $\text{SS}_{\text{bench}} = \sum_{i=1}^n (y_i - \bar{y})^2$
/// when `zero_benchmark` is `false` (sample-mean benchmark, matching `sklearn.metrics.r2_score`).
///
/// Uses power-of-two equilibration and compensated centering so extreme scales (`1e-300`..`1e300`)
/// and large constant shifts (`+1e12`) do not overflow, underflow, or suffer catastrophic cancellation.
/// Strictly rejects non-finite entries (`NaN`, `±Inf`) with [`SoError::NonFiniteInput`]—never
/// silently drops missing values.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `y_true.len() != y_pred.len()`,
/// [`SoError::InsufficientObservations`] if `y_true.len() < 2`,
/// [`SoError::NonFiniteInput`] if either slice contains `NaN` or infinite values,
/// [`SoError::InvalidInput`] if the benchmark denominator is zero (all-zero `y_true` under the
/// zero benchmark, or constant `y_true` under the mean benchmark), or
/// [`SoError::NumericalInstability`] if the squared error ratio overflows finite `f64`.
pub fn r2_oos(y_true: &[f64], y_pred: &[f64], zero_benchmark: bool) -> SoResult<f64> {
    let n = y_true.len();
    if n != y_pred.len() {
        return Err(SoError::DimensionMismatch {
            context: "r2_oos".to_owned(),
            expected: n,
            actual: y_pred.len(),
        });
    }
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "r2_oos".to_owned(),
            required: 2,
            actual: n,
        });
    }

    // Zero-allocation ordinary-range fast path (`|y|, |p| <= 1e120`, and non-zero values
    // `>= 1e-120` so squaring cannot overflow or underflow). Any non-finite value, extreme
    // magnitude, or heavy constant shift falls through to the exact pow2-equilibrated path
    // with canonical per-index `NonFiniteInput` reporting.
    const FAST_MAX: f64 = 1.0e120;
    const FAST_MIN: f64 = 1.0e-120;

    if zero_benchmark {
        let mut sy0 = 0.0_f64;
        let mut sy1 = 0.0_f64;
        let mut sy2 = 0.0_f64;
        let mut sy3 = 0.0_f64;
        let mut sr0 = 0.0_f64;
        let mut sr1 = 0.0_f64;
        let mut sr2 = 0.0_f64;
        let mut sr3 = 0.0_f64;
        let mut chk_y0 = 0.0_f64;
        let mut chk_y1 = 0.0_f64;
        let mut chk_p0 = 0.0_f64;
        let mut chk_p1 = 0.0_f64;
        let mut max_y0 = 0.0_f64;
        let mut max_y1 = 0.0_f64;
        let mut max_p0 = 0.0_f64;
        let mut max_p1 = 0.0_f64;

        let chunks = n / 4;
        for c in 0..chunks {
            let base = c * 4;
            let yt0 = y_true[base];
            let yt1 = y_true[base + 1];
            let yt2 = y_true[base + 2];
            let yt3 = y_true[base + 3];
            let yp0 = y_pred[base];
            let yp1 = y_pred[base + 1];
            let yp2 = y_pred[base + 2];
            let yp3 = y_pred[base + 3];
            chk_y0 += yt0 + yt2;
            chk_y1 += yt1 + yt3;
            chk_p0 += yp0 + yp2;
            chk_p1 += yp1 + yp3;
            max_y0 = max_y0.max(yt0.abs()).max(yt2.abs());
            max_y1 = max_y1.max(yt1.abs()).max(yt3.abs());
            max_p0 = max_p0.max(yp0.abs()).max(yp2.abs());
            max_p1 = max_p1.max(yp1.abs()).max(yp3.abs());
            let e0 = yt0 - yp0;
            let e1 = yt1 - yp1;
            let e2 = yt2 - yp2;
            let e3 = yt3 - yp3;
            sy0 += yt0 * yt0;
            sy1 += yt1 * yt1;
            sy2 += yt2 * yt2;
            sy3 += yt3 * yt3;
            sr0 += e0 * e0;
            sr1 += e1 * e1;
            sr2 += e2 * e2;
            sr3 += e3 * e3;
        }
        for i in (chunks * 4)..n {
            let yt = y_true[i];
            let yp = y_pred[i];
            chk_y0 += yt;
            chk_p0 += yp;
            max_y0 = max_y0.max(yt.abs());
            max_p0 = max_p0.max(yp.abs());
            let e = yt - yp;
            sy0 += yt * yt;
            sr0 += e * e;
        }

        let ss_y = (sy0 + sy1) + (sy2 + sy3);
        let ss_res = (sr0 + sr1) + (sr2 + sr3);
        let max_y = max_y0.max(max_y1);
        let max_p = max_p0.max(max_p1);
        let finite_ok = (chk_y0 + chk_y1).is_finite()
            && (chk_p0 + chk_p1).is_finite()
            && max_y.is_finite()
            && max_p.is_finite();
        if finite_ok {
            if max_y == 0.0 {
                return Err(SoError::InvalidInput(
                    "r2_oos: degenerate zero benchmark (all y_true entries are zero)".to_owned(),
                ));
            }
            if (FAST_MIN..=FAST_MAX).contains(&max_y)
                && max_p <= FAST_MAX
                && (max_p == 0.0 || max_p >= FAST_MIN)
                && ss_y.is_finite()
                && ss_y > 0.0
                && ss_res.is_finite()
            {
                if ss_res == 0.0 {
                    return Ok(1.0);
                }
                let ratio_sq = ss_res / ss_y;
                if ratio_sq.is_finite() {
                    return Ok(1.0 - ratio_sq);
                }
            }
        }
    } else {
        // Pass 1: fused sum, min, max over `y_true` with zero heap allocations.
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut min0 = y_true[0];
        let mut min1 = y_true[0];
        let mut max0 = y_true[0];
        let mut max1 = y_true[0];

        let chunks = n / 4;
        for c in 0..chunks {
            let base = c * 4;
            let v0 = y_true[base];
            let v1 = y_true[base + 1];
            let v2 = y_true[base + 2];
            let v3 = y_true[base + 3];
            s0 += v0;
            s1 += v1;
            s2 += v2;
            s3 += v3;
            min0 = min0.min(v0).min(v2);
            min1 = min1.min(v1).min(v3);
            max0 = max0.max(v0).max(v2);
            max1 = max1.max(v1).max(v3);
        }
        for &v in &y_true[chunks * 4..] {
            s0 += v;
            min0 = min0.min(v);
            max0 = max0.max(v);
        }

        let sum_y = (s0 + s1) + (s2 + s3);
        let min_y = min0.min(min1);
        let max_y = max0.max(max1);
        let max_y_abs = min_y.abs().max(max_y.abs());
        let span_y = max_y - min_y;
        // Guard against non-finite inputs, extreme/subnormal magnitudes, constant inputs,
        // and heavy constant shifts (where `max_y_abs >> span_y` would lose precision in `sum_y`).
        if sum_y.is_finite()
            && min_y.is_finite()
            && max_y.is_finite()
            && span_y > 0.0
            && (FAST_MIN..=FAST_MAX).contains(&max_y_abs)
            && max_y_abs <= 1.0e4 * span_y
        {
            let n_f = n as f64;
            let mu = sum_y / n_f;
            let mut sst0 = 0.0_f64;
            let mut sst1 = 0.0_f64;
            let mut sst2 = 0.0_f64;
            let mut sst3 = 0.0_f64;
            let mut sse0 = 0.0_f64;
            let mut sse1 = 0.0_f64;
            let mut sse2 = 0.0_f64;
            let mut sse3 = 0.0_f64;
            let mut cy0 = 0.0_f64;
            let mut cy1 = 0.0_f64;
            let mut chk_p0 = 0.0_f64;
            let mut chk_p1 = 0.0_f64;
            let mut max_p0 = 0.0_f64;
            let mut max_p1 = 0.0_f64;

            for c in 0..chunks {
                let base = c * 4;
                let yt0 = y_true[base];
                let yt1 = y_true[base + 1];
                let yt2 = y_true[base + 2];
                let yt3 = y_true[base + 3];
                let yp0 = y_pred[base];
                let yp1 = y_pred[base + 1];
                let yp2 = y_pred[base + 2];
                let yp3 = y_pred[base + 3];
                chk_p0 += yp0 + yp2;
                chk_p1 += yp1 + yp3;
                max_p0 = max_p0.max(yp0.abs()).max(yp2.abs());
                max_p1 = max_p1.max(yp1.abs()).max(yp3.abs());
                let yc0 = yt0 - mu;
                let yc1 = yt1 - mu;
                let yc2 = yt2 - mu;
                let yc3 = yt3 - mu;
                let e0 = yt0 - yp0;
                let e1 = yt1 - yp1;
                let e2 = yt2 - yp2;
                let e3 = yt3 - yp3;
                cy0 += yc0 + yc2;
                cy1 += yc1 + yc3;
                sst0 += yc0 * yc0;
                sst1 += yc1 * yc1;
                sst2 += yc2 * yc2;
                sst3 += yc3 * yc3;
                sse0 += e0 * e0;
                sse1 += e1 * e1;
                sse2 += e2 * e2;
                sse3 += e3 * e3;
            }
            for i in (chunks * 4)..n {
                let yt = y_true[i];
                let yp = y_pred[i];
                chk_p0 += yp;
                max_p0 = max_p0.max(yp.abs());
                let yc = yt - mu;
                let e = yt - yp;
                cy0 += yc;
                sst0 += yc * yc;
                sse0 += e * e;
            }

            let sum_p = chk_p0 + chk_p1;
            let max_p = max_p0.max(max_p1);
            let sum_yc = cy0 + cy1;
            let sst_raw = (sst0 + sst1) + (sst2 + sst3);
            let sse = (sse0 + sse1) + (sse2 + sse3);
            if sum_p.is_finite()
                && max_p.is_finite()
                && max_p <= FAST_MAX
                && (max_p == 0.0 || max_p >= FAST_MIN)
                && sum_yc.is_finite()
                && sst_raw.is_finite()
                && sse.is_finite()
            {
                let sst = sst_raw - (sum_yc * sum_yc) / n_f;
                if sst.is_finite() && sst > 0.0 {
                    if sse == 0.0 {
                        return Ok(1.0);
                    }
                    let ratio_sq = sse / sst;
                    if ratio_sq.is_finite() {
                        return Ok(1.0 - ratio_sq);
                    }
                }
            }
        }
    }

    // Exact pow2-equilibrated fallback for extreme/subnormal scales, heavy shifts,
    // degenerate benchmarks, and canonical per-index `NonFiniteInput` diagnostics.
    validate_same_len_finite("r2_oos", "y_true", y_true, "y_pred", y_pred, 2)?;

    let max_y = inf_norm(y_true);
    let max_p = inf_norm(y_pred);

    let (bench_norm_s, exp_b) = if zero_benchmark {
        if max_y == 0.0 {
            return Err(SoError::InvalidInput(
                "r2_oos: degenerate zero benchmark (all y_true entries are zero)".to_owned(),
            ));
        }
        let exp = pow2_exponent(max_y);
        let y_s: Vec<f64> = if exp != 0 {
            y_true.iter().map(|&v| scale_by_pow2_exp(v, -exp)).collect()
        } else {
            y_true.to_vec()
        };
        let norm = l2_norm(&y_s);
        if !norm.is_finite() || norm == 0.0 {
            return Err(SoError::InvalidInput(
                "r2_oos: degenerate zero benchmark (all y_true entries are zero)".to_owned(),
            ));
        }
        (norm, exp)
    } else {
        let first = y_true[0];
        if y_true.iter().all(|&v| v == first) {
            return Err(SoError::InvalidInput(
                "r2_oos: degenerate zero-variance benchmark (y_true is constant)".to_owned(),
            ));
        }
        let exp = pow2_exponent(max_y);
        let y_s: Vec<f64> = if exp != 0 {
            y_true.iter().map(|&v| scale_by_pow2_exp(v, -exp)).collect()
        } else {
            y_true.to_vec()
        };
        let parts = accurate_mean_and_residuals(&y_s)?;
        let norm = l2_norm(&parts.residuals);
        if !norm.is_finite() || norm == 0.0 {
            return Err(SoError::InvalidInput(
                "r2_oos: degenerate zero-variance benchmark (y_true is constant)".to_owned(),
            ));
        }
        (norm, exp)
    };

    let max_all = max_y.max(max_p);
    let exp_r = pow2_exponent(max_all);
    let diffs: Vec<f64> = if exp_r != 0 {
        y_true
            .iter()
            .zip(y_pred.iter())
            .map(|(&yt, &yp)| scale_by_pow2_exp(yt, -exp_r) - scale_by_pow2_exp(yp, -exp_r))
            .collect()
    } else {
        y_true
            .iter()
            .zip(y_pred.iter())
            .map(|(&yt, &yp)| yt - yp)
            .collect()
    };
    let res_norm_s = l2_norm(&diffs);
    if res_norm_s == 0.0 {
        return Ok(1.0);
    }

    let ratio = scale_by_pow2_exp(res_norm_s / bench_norm_s, exp_r.saturating_sub(exp_b));
    let ratio_sq = ratio * ratio;
    if !ratio.is_finite() || !ratio_sq.is_finite() {
        return Err(SoError::NumericalInstability(
            "r2_oos: squared error ratio overflowed finite f64 range".to_owned(),
        ));
    }
    Ok(1.0 - ratio_sq)
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;

    use super::*;

    #[test]
    fn compensated_moments_resist_catastrophic_cancellation() {
        let base = 1e9;
        let x = [base + 1.0, base + 2.0, base + 3.0, base + 4.0, base + 5.0];
        assert!((mean(&x).unwrap() - (base + 3.0)).abs() < 1e-12);
        assert!((variance(&x, 1).unwrap() - 2.5).abs() < 1e-12);
        assert!((variance(&x, 0).unwrap() - 2.0).abs() < 1e-12);
        assert!((std_dev(&x, 1).unwrap() - 2.5_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn weighted_moments_match_unweighted_for_equal_weights() {
        let x = [2.0, 4.0, 7.0, 11.0];
        let w = [3.0, 3.0, 3.0, 3.0];
        assert!((weighted_mean(&x, &w).unwrap() - mean(&x).unwrap()).abs() < 1e-14);
        assert!(
            (weighted_variance(&x, &w, false).unwrap() - variance(&x, 0).unwrap()).abs() < 1e-14
        );
        assert!(
            (weighted_variance(&x, &w, true).unwrap() - variance(&x, 1).unwrap()).abs() < 1e-14
        );
    }

    #[test]
    fn skewness_and_kurtosis_match_exact_formulas() {
        // Symmetric data -> zero skewness
        let sym = [-2.0, -1.0, 0.0, 1.0, 2.0];
        assert!(skewness(&sym, true).unwrap().abs() < 1e-15);
        assert!(skewness(&sym, false).unwrap().abs() < 1e-15);
        // m2 = 2.0, m4 = (16+1+0+1+16)/5 = 6.8 => b2 = 1.7, excess = -1.3
        assert!((kurtosis(&sym, true, true).unwrap() - (-1.3)).abs() < 1e-14);
        assert!((kurtosis(&sym, false, true).unwrap() - 1.7).abs() < 1e-14);
        // Unbiased G2 = ((24 * 1.7) - 3 * 16) / (3 * 2) = (40.8 - 48.0) / 6 = -1.2
        assert!((kurtosis(&sym, true, false).unwrap() - (-1.2)).abs() < 1e-14);
        assert!((kurtosis(&sym, false, false).unwrap() - 1.8).abs() < 1e-14);

        // Right-skewed sample [1, 2, 2, 3, 10]
        let skew_x = [1.0, 2.0, 2.0, 3.0, 10.0];
        let g1_biased = skewness(&skew_x, true).unwrap();
        let g1_unbiased = skewness(&skew_x, false).unwrap();
        assert!((g1_unbiased - (20.0_f64.sqrt() / 3.0) * g1_biased).abs() < 1e-14);
        assert!(g1_biased > 1.0);
    }

    #[test]
    fn hyndman_fan_quantiles_r1_through_r9_satisfy_definitions() {
        let x = [10.0, 20.0, 30.0, 40.0];
        // Median at p = 0.5: R5..R9 all equal 25.0; R1=20, R2=25, R3=20, R4=20
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R1).unwrap(), 20.0);
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R2).unwrap(), 25.0);
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R3).unwrap(), 20.0);
        assert_eq!(quantile(&x, 0.5, QuantileMethod::R4).unwrap(), 20.0);
        for m in [
            QuantileMethod::R5,
            QuantileMethod::R6,
            QuantileMethod::R7,
            QuantileMethod::R8,
            QuantileMethod::R9,
        ] {
            assert!((quantile(&x, 0.5, m).unwrap() - 25.0).abs() < 1e-14);
        }
        // R7 quartiles on [10, 20, 30, 40]: h(0.25) = 1.75 -> 17.5, h(0.75) = 3.25 -> 32.5
        let qs = quantiles(&x, &[0.25, 0.75], QuantileMethod::R7).unwrap();
        assert!((qs[0] - 17.5).abs() < 1e-14);
        assert!((qs[1] - 32.5).abs() < 1e-14);
        assert!((iqr(&x, QuantileMethod::R7).unwrap() - 15.0).abs() < 1e-14);
    }

    #[test]
    fn robust_estimators_sn_qn_match_brute_force_and_consistency() {
        // Verify O(n log n) Sn and Qn match brute-force O(n^2) definitions on small & tied samples
        for data in [
            vec![1.0_f64, 2.0, 4.0, 7.0, 11.0, 18.0, 29.0],
            vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],
            vec![-5.0, -2.0, 0.0, 100.0, 1.0, 2.0],
        ] {
            let n = data.len();
            // Brute force Sn
            let mut row_himeds = Vec::with_capacity(n);
            for &xi in &data {
                let mut dists: Vec<f64> = data.iter().map(|&xj| (xi - xj).abs()).collect();
                dists.sort_unstable_by(f64::total_cmp);
                row_himeds.push(dists[n / 2]);
            }
            row_himeds.sort_unstable_by(f64::total_cmp);
            let raw_sn = row_himeds[(n - 1) / 2];
            let cn = match n {
                6 => 0.993,
                7 => 1.198,
                8 => 1.005,
                _ => 1.0,
            };
            assert!(
                (sn_scale(&data).unwrap() - cn * 1.1926 * raw_sn).abs() < 1e-13,
                "Sn mismatch for n={n}"
            );

            // Brute force Qn
            let mut diffs = Vec::new();
            for i in 0..n {
                for j in (i + 1)..n {
                    diffs.push((data[i] - data[j]).abs());
                }
            }
            diffs.sort_unstable_by(f64::total_cmp);
            let h = n / 2 + 1;
            let k = h * (h - 1) / 2;
            let raw_qn = diffs[k - 1];
            let dn = match n {
                6 => 0.612_20,
                7 => 0.858_77,
                8 => 0.669_93,
                _ => 1.0,
            };
            let expected_qn = dn * (1.0 / (SQRT_2 * norm_ppf(0.625))) * raw_qn;
            assert!(
                (qn_scale(&data).unwrap() - expected_qn).abs() < 1e-13,
                "Qn mismatch for n={n}"
            );
        }

        // Gaussian consistency on N(0, 2.5^2)
        let mut rng = SoRng::seed(42);
        let gauss: Vec<f64> = (0..2000).map(|_| 2.5 * rng.standard_normal()).collect();
        assert!((mad(&gauss, true).unwrap() - 2.5).abs() < 0.12);
        assert!((sn_scale(&gauss).unwrap() - 2.5).abs() < 0.12);
        assert!((qn_scale(&gauss).unwrap() - 2.5).abs() < 0.10);

        // Outlier resistance of Huber, trimmed_mean, winsorize
        let mut contaminated = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1000.0];
        let hub = huber_location(&contaminated, 1.345, 1e-10, 100).unwrap();
        assert!((hub - 5.2).abs() < 0.6, "huber={hub}");
        assert!((trimmed_mean(&contaminated, 0.1).unwrap() - 5.5).abs() < 1e-12);
        let w = winsorize(&contaminated, 0.1, 0.1).unwrap();
        assert_eq!(w[0], 2.0);
        assert_eq!(w[9], 9.0);
        contaminated[9] = 10.0;
        let desc = describe(&contaminated).unwrap();
        assert_eq!(desc.count, 10);
        assert!((desc.mean - 5.5).abs() < 1e-14);
        assert!((desc.median - 5.5).abs() < 1e-14);
    }

    #[test]
    fn rank_data_and_ecdf_handle_ties_correctly() {
        let x = [10.0, 30.0, 20.0, 20.0, 40.0];
        assert_eq!(
            rank_data(&x, TieMethod::Average).unwrap(),
            vec![1.0, 4.0, 2.5, 2.5, 5.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Min).unwrap(),
            vec![1.0, 4.0, 2.0, 2.0, 5.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Max).unwrap(),
            vec![1.0, 4.0, 3.0, 3.0, 5.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Dense).unwrap(),
            vec![1.0, 3.0, 2.0, 2.0, 4.0]
        );
        assert_eq!(
            rank_data(&x, TieMethod::Ordinal).unwrap(),
            vec![1.0, 4.0, 2.0, 3.0, 5.0]
        );

        let (vals, probs) = ecdf(&x).unwrap();
        assert_eq!(vals, vec![10.0, 20.0, 30.0, 40.0]);
        assert_eq!(probs, vec![0.2, 0.6, 0.8, 1.0]);
    }

    #[test]
    fn mean_estimate_exact_fixture_constant_huge_and_errors() {
        use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

        // 8-row fixture control subgroup selected in reversed order.
        let ids = [101, 102, 103, 104, 105, 106, 107, 108];
        let site = [8, 8, 2, 2, 7, 7, 3, 3];
        let sample = Sample::new(&ids, Some(&site)).unwrap();
        // Control rows are ids [101, 103, 105, 107] with late = [2, 4, 6, 4].
        // Pass them reversed [107, 105, 103, 101] -> late = [4, 6, 4, 2].
        let ctrl_rows = sample.select(&[107, 105, 103, 101]).unwrap();
        let m = mean_estimate(&ctrl_rows, &[4.0, 6.0, 4.0, 2.0]).unwrap();
        assert!((m.value() - 4.0).abs() < 1e-15);
        assert_eq!(m.support_len(), 4);

        // Contributions are [0, 0.5, 0, -0.5] across 4 distinct clusters => HC0 == CR0 == 0.5.
        let hc0 = m.infer(&InferenceRequest::new(InferenceVcov::Hc0)).unwrap();
        let cr0 = m.infer(&InferenceRequest::new(InferenceVcov::Cr0)).unwrap();
        assert_eq!(hc0.status, InferenceStatus::Ok);
        assert_eq!(cr0.status, InferenceStatus::Ok);
        assert!((hc0.std_error.unwrap().powi(2) - 0.5).abs() < 1e-14);
        assert!((cr0.std_error.unwrap().powi(2) - 0.5).abs() < 1e-14);

        // Non-dyadic constant vector `[0.1, 0.1, 0.1]` must produce exact value and Degenerate SE.
        let s3 = Sample::new(&[1, 2, 3], None).unwrap();
        let c_est = mean_estimate(&s3.rows(), &[0.1, 0.1, 0.1]).unwrap();
        assert_eq!(c_est.value(), 0.1);
        let c_inf = c_est
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        assert_eq!(c_inf.status, InferenceStatus::Degenerate);
        assert_eq!(c_inf.std_error, Some(0.0));

        // Huge finite values overflowing raw sum must stay finite via scaled fallback.
        let huge = mean_estimate(&s3.rows(), &[1e308, 1e308, 1e308]).unwrap();
        assert_eq!(huge.value(), 1e308);
        let huge_diff = mean_estimate(&s3.rows(), &[1e308, 0.0, -1e308]).unwrap();
        assert_eq!(huge_diff.value(), 0.0);

        // Nonzero contribution underflowing to zero (`[0, min_sub] / 2 -> 0`) fails explicitly.
        let s2 = Sample::new(&[1, 2], None).unwrap();
        assert!(matches!(
            mean_estimate(&s2.rows(), &[0.0, f64::from_bits(1)]),
            Err(SoError::NumericalInstability(_))
        ));

        // Round 3 P1: TwoSum cancellation `[2^60, 1, -2^60]` across permutations gives exact 1/3
        // for both `mean` and `mean_estimate`, and unrepresentable `2^53 + [0,2,0,2]` refuses.
        let big = 2.0_f64.powi(60);
        for perm in [[big, 1.0, -big], [-big, big, 1.0], [1.0, -big, big]] {
            assert!((mean(&perm).unwrap() - 1.0 / 3.0).abs() <= f64::EPSILON);
            let me = mean_estimate(&s3.rows(), &perm).unwrap();
            assert!((me.value() - 1.0 / 3.0).abs() <= f64::EPSILON);
        }
        let s4 = Sample::new(&[1, 2, 3, 4], Some(&[0, 0, 1, 1])).unwrap();
        let paired_zero = mean_estimate(&s4.rows(), &[0.0, 2.0, 0.0, 2.0]).unwrap();
        assert_eq!(paired_zero.value(), 1.0);
        assert!(
            (paired_zero
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .std_error
                .unwrap()
                - 0.5)
                .abs()
                < 1e-14
        );
        assert_eq!(
            paired_zero
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .status,
            InferenceStatus::Degenerate
        );
        let b53 = 2.0_f64.powi(53);
        let shifted = mean_estimate(&s4.rows(), &[b53, b53 + 2.0, b53, b53 + 2.0]).unwrap();
        assert_eq!(shifted.value(), b53);
        let shifted_hc = shifted
            .infer(&InferenceRequest::new(InferenceVcov::Hc0).with_null(b53))
            .unwrap();
        assert_eq!(shifted_hc.status, InferenceStatus::Ok);
        assert!((shifted_hc.std_error.unwrap() - 0.5).abs() < 1e-14);
        assert!((shifted_hc.statistic.unwrap() - 2.0).abs() < 1e-14);
        assert!(
            shifted_hc
                .diagnostics
                .iter()
                .any(|d| d.contains("two-part center"))
        );
        let shifted_cr = shifted
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .unwrap();
        assert_eq!(shifted_cr.status, InferenceStatus::Degenerate);
        assert_eq!(shifted_cr.std_error, Some(0.0));

        let m_lo = mean_estimate(&s2.rows(), &[b53 + 2.0, b53 + 4.0]).unwrap();
        let m_hi = mean_estimate(&s2.rows(), &[b53 + 4.0, b53 + 6.0]).unwrap();
        let m_diff = m_hi.try_sub(&m_lo).unwrap();
        assert_eq!(m_diff.value(), 2.0);
        assert_eq!(
            m_diff
                .infer(&InferenceRequest::new(InferenceVcov::Hc0))
                .unwrap()
                .status,
            InferenceStatus::Degenerate
        );

        // Validation errors: dimension mismatch, < 2 rows, non-finite input.
        assert!(matches!(
            mean_estimate(&s3.rows(), &[1.0, 2.0]),
            Err(SoError::DimensionMismatch { .. })
        ));
        let one_row = s3.select(&[1]).unwrap();
        assert!(matches!(
            mean_estimate(&one_row, &[1.0]),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            mean_estimate(&s3.rows(), &[1.0, f64::NAN, 3.0]),
            Err(SoError::NonFiniteInput { .. })
        ));
    }

    #[test]
    fn round4_two_part_mean_contrasts_agree_across_equivalent_forms() {
        use so_infer::{InferenceRequest, InferenceStatus, InferenceVcov, Sample};

        let q = 2.0_f64.powi(-53);
        let ids: Vec<i64> = (0..128).collect();
        let clusters: Vec<i64> = ids.iter().map(|i| i / 2).collect();
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let rows = sample.rows();

        let mut x = Vec::with_capacity(128);
        let mut y = Vec::with_capacity(128);
        for _ in 0..32 {
            x.extend_from_slice(&[0.875, 1.125, 0.875, 1.125 + 4.0 * q]);
            y.extend_from_slice(&[0.875, 1.125, 0.875, 1.125]);
        }
        let d_vec: Vec<f64> = x.iter().zip(&y).map(|(u, v)| u - v).collect();
        let x_m1: Vec<f64> = x.iter().map(|u| u - 1.0).collect();

        let hc = InferenceRequest::new(InferenceVcov::Hc0);
        let cr = InferenceRequest::new(InferenceVcov::Cr0);

        let direct = mean_estimate(&rows, &d_vec).unwrap();
        let mx = mean_estimate(&rows, &x).unwrap();
        let my = mean_estimate(&rows, &y).unwrap();
        let diff_means = mx.try_sub(&my).unwrap();
        let mx_sub_1 = mx.try_sub_const(1.0).unwrap();
        let direct_m1 = mean_estimate(&rows, &x_m1).unwrap();
        let add_remove = direct
            .try_add_const(1.0)
            .unwrap()
            .try_sub_const(1.0)
            .unwrap();
        let ratio_m1 = mx.try_div(&my).unwrap().try_sub_const(1.0).unwrap();

        let expected_hc_se = q * (3.0 / 128.0_f64).sqrt();
        let expected_hc_z = (128.0 / 3.0_f64).sqrt();
        let expected_cr_se = q / 8.0;

        for est in [&direct, &diff_means, &add_remove] {
            assert_eq!(est.value(), q);
            let h = est.infer(&hc).unwrap();
            assert_eq!(h.status, InferenceStatus::Ok);
            assert!((h.std_error.unwrap() / expected_hc_se - 1.0).abs() < 1e-13);
            assert!((h.statistic.unwrap() - expected_hc_z).abs() < 1e-12);

            let c = est.infer(&cr).unwrap();
            assert_eq!(c.status, InferenceStatus::Ok);
            assert!((c.std_error.unwrap() / expected_cr_se - 1.0).abs() < 1e-13);
            assert!((c.statistic.unwrap() - 8.0).abs() < 1e-12);
            assert!(c.p_value.unwrap() < 1e-14);
        }

        // Ratio `(mean(x) / mean(y)) - 1` preserves both point signal `q` and exact CR0 z = 8.
        assert_eq!(ratio_m1.value(), q);
        let r_cr = ratio_m1.infer(&cr).unwrap();
        assert_eq!(r_cr.status, InferenceStatus::Ok);
        assert!((r_cr.statistic.unwrap() - 8.0).abs() < 1e-12);
        // Exact HC0 variance of `mean(x)/mean(y)` includes `-a_lo * v_i` (11.0625 * 32 / 128^2 * q^2).
        let expected_ratio_hc_se = q * (11.0625 * 32.0 / (128.0_f64 * 128.0)).sqrt();
        let r_hc = ratio_m1.infer(&hc).unwrap();
        assert!((r_hc.std_error.unwrap() / expected_ratio_hc_se - 1.0).abs() < 1e-12);

        // `mean(x) - 1`, `mean(x - 1)`, and `mean(x)` with `CR0.with_null(1.0)` all give z = 8.
        for est in [&mx_sub_1, &direct_m1] {
            assert_eq!(est.value(), q);
            let c = est.infer(&cr).unwrap();
            assert_eq!(c.status, InferenceStatus::Ok);
            assert!((c.statistic.unwrap() - 8.0).abs() < 1e-12);
        }

        let mx_hc = mx.infer(&hc.with_null(1.0)).unwrap();
        assert_eq!(mx_hc.status, InferenceStatus::Ok);
        assert!((mx_hc.std_error.unwrap() - 0.125 / 128.0_f64.sqrt()).abs() < 1e-14);
        assert!(mx_hc.statistic.unwrap().abs() < 1e-12);
        assert!(
            !mx_hc
                .diagnostics
                .iter()
                .any(|d| d.contains("two-part center")),
            "ordinary HC0 should not emit low-limb rounding warning"
        );

        let mx_cr = mx.infer(&cr.with_null(1.0)).unwrap();
        let mx_cr_exp = mx.explain(&cr.with_null(1.0)).unwrap();
        assert_eq!(mx_cr.status, InferenceStatus::Ok);
        assert_eq!(mx_cr.estimate, 1.0);
        assert!((mx_cr.statistic.unwrap() - 8.0).abs() < 1e-12);
        assert!(mx_cr.p_value.unwrap() < 1e-14);
        assert!(
            mx_cr
                .diagnostics
                .iter()
                .any(|d| d.contains("two-part center")),
            "CR0 must explain that public f64 estimate rounded away low-order residual"
        );
        assert!(
            mx_cr_exp
                .diagnostics
                .iter()
                .any(|d| d.contains("two-part center"))
        );
    }

    #[test]
    fn generated_mean_and_residual_mean_propagate_custom_upstream_pullback() {
        use so_core::{ColumnView, TableView};
        use so_infer::{
            InferenceRequest, InferenceStatus, InferenceVcov, Sample, StageIdentity,
            UpstreamPullback,
        };
        use std::sync::Arc;

        // Constant-model upstream stage: p_i = theta_hat = mean(d_F) on first 4 rows.
        struct MeanStagePullback {
            fit_rows: Rows,
            stage_id: StageIdentity,
            fit_signed: Vec<f64>,
        }

        impl UpstreamPullback for MeanStagePullback {
            fn pullback(&self, adjoint: &[f64]) -> SoResult<Estimate> {
                let weight_sum: f64 = adjoint.iter().sum();
                let signed: Vec<f64> = self.fit_signed.iter().map(|&c| weight_sum * c).collect();
                Estimate::from_upstream_pullback(
                    &self.fit_rows,
                    &self.stage_id,
                    &signed,
                    "custom:mean_stage",
                )
            }
        }

        let ids = [10, 20, 30, 40, 50, 60];
        let clusters = [1, 1, 2, 2, 3, 3];
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let fit_rows = sample.select(&[10, 20, 30, 40]).unwrap();
        let eval_rows = sample.select(&[30, 40, 50, 60]).unwrap();

        let d_fit = [2.0, 4.0, 6.0, 8.0]; // mean = 5.0, signed = [-0.75, -0.25, 0.25, 0.75]
        let fit_mean = 5.0;
        let fit_signed: Vec<f64> = d_fit.iter().map(|&v| (v - fit_mean) / 4.0).collect();

        let pb = Arc::new(MeanStagePullback {
            fit_rows,
            stage_id: StageIdentity::new(),
            fit_signed: fit_signed.clone(),
        });
        let pred =
            GeneratedColumn::new(eval_rows.clone(), vec![fit_mean; 4], "p_const", pb).unwrap();

        // 1. mean_generated(p) equals fit_mean with full upstream uncertainty (direct terms are 0).
        let mg = mean_generated(&pred).unwrap();
        assert!((mg.value() - 5.0).abs() < 1e-14);
        assert_eq!(mg.support_len(), 6); // F U E = all 6 units
        assert_eq!(mg.leaves().len(), 2);
        let mg_hc0 = mg
            .infer(&InferenceRequest::new(InferenceVcov::Hc0))
            .unwrap();
        assert_eq!(mg_hc0.status, InferenceStatus::Ok);
        let expected_var: f64 = fit_signed.iter().map(|c| c * c).sum();
        assert!((mg_hc0.std_error.unwrap().powi(2) - expected_var).abs() < 1e-14);

        // 2. residual_mean_estimate & residual_mean_table check missing/categorical columns.
        let y_eval = [6.0, 8.0, 10.0, 12.0];
        let rm = residual_mean_estimate(&pred, &y_eval).unwrap();
        assert!((rm.value() - 4.0).abs() < 1e-14);
        assert_eq!(rm.leaves().len(), 2);

        let tbl = TableView::from_columns([("y", ColumnView::F64(&y_eval))]).unwrap();
        let rm_tbl = residual_mean_table(&pred, &tbl, "y").unwrap();
        assert_eq!(rm_tbl.value(), rm.value());
        assert_eq!(
            rm_tbl
                .infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .std_error
                .unwrap()
                .to_bits(),
            rm.infer(&InferenceRequest::new(InferenceVcov::Cr0))
                .unwrap()
                .std_error
                .unwrap()
                .to_bits()
        );
        assert!(matches!(
            residual_mean_table(&pred, &tbl, "missing_y"),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn moments_are_scale_and_shift_invariant_across_ieee754_range() {
        let base = [1.0_f64, 2.0, 3.0, 4.0, 5.0];
        let asym = [1.0_f64, 2.0, 2.0, 4.0, 9.0];
        let exact_sd_base = 2.5_f64.sqrt();
        let ref_skew_biased = skewness(&asym, true).unwrap();
        let ref_skew_unbiased = skewness(&asym, false).unwrap();

        for &scale in &[1e-300_f64, 1e-160, 1e-100, 1.0, 1e100, 1e160, 1e300] {
            let xs: Vec<f64> = base.iter().map(|v| v * scale).collect();
            let ys: Vec<f64> = asym.iter().map(|v| v * scale).collect();

            let k_b = kurtosis(&xs, true, true).unwrap();
            let k_u = kurtosis(&xs, true, false).unwrap();
            assert!(
                k_b.is_finite() && (k_b - (-1.3)).abs() < 1e-14,
                "scale={scale:e}, k_b={k_b}"
            );
            assert!(
                k_u.is_finite() && (k_u - (-1.2)).abs() < 1e-14,
                "scale={scale:e}, k_u={k_u}"
            );

            let s_b = skewness(&ys, true).unwrap();
            let s_u = skewness(&ys, false).unwrap();
            assert!(
                s_b.is_finite() && (s_b - ref_skew_biased).abs() < 1e-14,
                "scale={scale:e}, s_b={s_b}"
            );
            assert!(
                s_u.is_finite() && (s_u - ref_skew_unbiased).abs() < 1e-14,
                "scale={scale:e}, s_u={s_u}"
            );

            let sd = std_dev(&xs, 1).unwrap();
            let expected_sd = exact_sd_base * scale;
            assert!(
                sd.is_finite() && ((sd - expected_sd) / expected_sd).abs() < 1e-14,
                "scale={scale:e}, sd={sd:e}, expected={expected_sd:e}"
            );
        }

        // Shift invariance under +1e13 offset and exact zero-variance constant plateau [0.1; 100].
        let shifted: Vec<f64> = base.iter().map(|v| v + 1e13).collect();
        let shifted_asym: Vec<f64> = asym.iter().map(|v| v + 1e13).collect();
        assert!((kurtosis(&shifted, true, true).unwrap() - (-1.3)).abs() < 1e-14);
        assert!((kurtosis(&shifted, true, false).unwrap() - (-1.2)).abs() < 1e-14);
        assert!((skewness(&shifted_asym, true).unwrap() - ref_skew_biased).abs() < 1e-14);
        assert!((std_dev(&shifted, 1).unwrap() - exact_sd_base).abs() < 1e-14);

        let plateau = [0.1_f64; 100];
        assert_eq!(std_dev(&plateau, 1).unwrap(), 0.0);
        assert!(matches!(
            skewness(&plateau, true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            kurtosis(&plateau, true, true),
            Err(SoError::InvalidInput(_))
        ));

        // Near-f64::MAX opposite-sign values must not overflow v - mu or return Ok(NaN) / Ok(0.0).
        let extreme = [-1.5e308_f64, 1.5e308, 1.5e308, 1.5e308];
        assert!(skewness(&extreme, true).unwrap().is_finite());
        assert!(kurtosis(&extreme, true, true).unwrap().is_finite());
        assert!(std_dev(&extreme, 1).unwrap().is_finite());

        // True variance overflow must return Err(NumericalInstability), NEVER silent Ok(0.0) or Ok(+Inf).
        let huge_var = [1e200_f64, 2e200, 3e200, 4e200, 5e200];
        assert!(matches!(
            variance(&huge_var, 1),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            describe(&huge_var),
            Err(SoError::NumericalInstability(_))
        ));

        // True sample std_dev overflow: sqrt(2) * 1.5e308 > f64::MAX -> Err(NumericalInstability),
        // while population std_dev (ddof = 0) equals 1.5e308 exactly (finite).
        let pair_max = [-1.5e308_f64, 1.5e308];
        assert!(matches!(
            std_dev(&pair_max, 1),
            Err(SoError::NumericalInstability(_))
        ));
        assert_eq!(std_dev(&pair_max, 0).unwrap(), 1.5e308);

        // Overflow-safe quantile interpolation on opposite-sign and same-sign near-f64::MAX arrays.
        assert_eq!(quantile(&pair_max, 0.5, QuantileMethod::R7).unwrap(), 0.0);
        assert_eq!(
            quantile(&[1.5e308, 1.5e308], 0.5, QuantileMethod::R2).unwrap(),
            1.5e308
        );
        let five_max = [-1.5e308_f64, -1.5e308, 0.5e308, 1.5e308, 1.5e308];
        assert_eq!(
            quantile(&five_max, 0.25, QuantileMethod::R7).unwrap(),
            -1.5e308
        );
        // MAD pre-scales before |v - med|: finite when scaled MAD <= f64::MAX, Err when > f64::MAX.
        let mad_five = mad(&five_max, true).unwrap();
        let expected_mad = 1.0e308 / norm_ppf(0.75);
        assert!(
            mad_five.is_finite() && ((mad_five - expected_mad) / expected_mad).abs() < 1e-14,
            "mad_five={mad_five:e}, expected={expected_mad:e}"
        );
        let mad_overflow = [-1.5e308_f64, -1.5e308, 0.0, 1.5e308, 1.5e308];
        assert!(matches!(
            mad(&mad_overflow, true),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            iqr(&five_max, QuantileMethod::R7),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            describe(&five_max),
            Err(SoError::NumericalInstability(_))
        ));

        // Tiny and subnormal describe() must preserve non-zero std, skewness, and kurtosis
        // even when raw variance underflows to 0.0.
        for tiny_arr in [
            [1e-200_f64, 2e-200, 3e-200, 4e-200, 5e-200],
            [5e-324_f64, 1e-323, 1.5e-323, 2.5e-323, 4e-323],
        ] {
            let summary = describe(&tiny_arr).unwrap();
            assert!(summary.std > 0.0 && summary.std.is_finite());
            assert!(summary.skewness.is_some_and(f64::is_finite));
            assert!(summary.kurtosis.is_some_and(f64::is_finite));
        }
    }

    #[test]
    fn issue15_descriptive_primitives_scale_shift_symmetry_and_negatives() {
        // 1. mean_abs_dev: exact value, shift/scale invariance, and [-1.5e308, +1.5e308] safety.
        let base = [1.0, 2.0, 3.0, 4.0, 10.0];
        let mad_ref = mean_abs_dev(&base).unwrap(); // mean=4, devs=[3,2,1,0,6] => 2.4
        assert!((mad_ref - 2.4).abs() < 1e-14);
        assert_eq!(mean_abs_dev(&[42.0]).unwrap(), 0.0);
        assert_eq!(mean_abs_dev(&[7.0; 5]).unwrap(), 0.0);
        let shifted: Vec<f64> = base.iter().map(|&v| v + 1.0e12).collect();
        assert!((mean_abs_dev(&shifted).unwrap() - mad_ref).abs() < 1e-11);
        for &c in &[1.0e-300_f64, 1.0e300_f64] {
            let scaled: Vec<f64> = base.iter().map(|&v| v * c).collect();
            assert!(((mean_abs_dev(&scaled).unwrap() - mad_ref * c) / (mad_ref * c)).abs() < 1e-12);
        }
        assert_eq!(mean_abs_dev(&[-1.5e308, 1.5e308]).unwrap(), 1.5e308);
        assert!(matches!(
            mean_abs_dev(&[1.0, f64::NAN]),
            Err(SoError::NonFiniteInput { .. })
        ));

        // 2. rank_data_into: signed-zero Ordinal order, descending mode, scratch errors.
        let mut ord = [0usize; 4];
        let mut out = [0.0_f64; 4];
        rank_data_into(
            &[0.0, -0.0, 1.0, -1.0],
            TieMethod::Ordinal,
            true,
            &mut ord,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [2.0, 3.0, 4.0, 1.0]);
        rank_data_into(
            &[10.0, 30.0, 20.0, 30.0],
            TieMethod::Average,
            false,
            &mut ord,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [4.0, 1.5, 3.0, 1.5]);
        assert!(matches!(
            rank_data_into(
                &[1.0, 2.0],
                TieMethod::Average,
                true,
                &mut ord,
                &mut out[..2]
            ),
            Err(SoError::DimensionMismatch { .. })
        ));

        // 3. winsorize_bounds: single-sort parity and validation.
        let (lo, hi) = winsorize_bounds(&base, 0.2, 0.8, QuantileMethod::R7).unwrap();
        assert!((lo - quantile(&base, 0.2, QuantileMethod::R7).unwrap()).abs() < 1e-15);
        assert!((hi - quantile(&base, 0.8, QuantileMethod::R7).unwrap()).abs() < 1e-15);
        assert!(matches!(
            winsorize_bounds(&base, 0.8, 0.2, QuantileMethod::R7),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            winsorize_bounds(&base, f64::NAN, 0.5, QuantileMethod::R7),
            Err(SoError::NonFiniteInput { .. })
        ));

        // 4. zscore & weighted_zscore: extreme scales, shifts, constant/weight errors.
        let z_base = zscore(&base, 1).unwrap();
        let mu = mean(&base).unwrap();
        let sd = std_dev(&base, 1).unwrap();
        for (&zi, &xi) in z_base.iter().zip(base.iter()) {
            assert!((zi - (xi - mu) / sd).abs() < 1e-14);
        }
        let z_huge = zscore(&[-1.5e308, 1.5e308], 0).unwrap();
        assert!((z_huge[0] + 1.0).abs() <= 1e-15 && (z_huge[1] - 1.0).abs() <= 1e-15);
        for &c in &[1.0e-300_f64, 1.0e300_f64] {
            let scaled: Vec<f64> = base.iter().map(|&v| v * c).collect();
            let zs = zscore(&scaled, 1).unwrap();
            for (&a, &b) in zs.iter().zip(z_base.iter()) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        assert!(matches!(
            zscore(&[5.0; 4], 1),
            Err(SoError::InvalidInput(_))
        ));

        let w = [1.0, 2.0, 3.0, 2.0, 1.0];
        let wz = weighted_zscore(&base, &w, false).unwrap();
        let wmu = weighted_mean(&base, &w).unwrap();
        let wsd = weighted_variance(&base, &w, false).unwrap().sqrt();
        for (&zi, &xi) in wz.iter().zip(base.iter()) {
            assert!((zi - (xi - wmu) / wsd).abs() < 1e-13);
        }
        assert!(matches!(
            weighted_zscore(&[3.0; 3], &[1.0, 2.0, 1.0], false),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            weighted_zscore(&[1.0, 2.0, 3.0], &[1.0, -0.1, 1.0], false),
            Err(SoError::InvalidInput(_))
        ));

        // 5. rank_gauss: exact 0-ULP odd symmetry on -x and exact 0.0 at median rank (n+1)/2.
        let rg_mid = rank_gauss(&[3.0, 1.0, 2.0, 4.0, 5.0], TieMethod::Average).unwrap();
        assert_eq!(rg_mid[0], 0.0);
        let rg_pos = rank_gauss(&[3.0, 1.0, 2.0, 2.0, 5.0], TieMethod::Average).unwrap();
        let rg_neg = rank_gauss(&[-3.0, -1.0, -2.0, -2.0, -5.0], TieMethod::Average).unwrap();
        for (&a, &b) in rg_pos.iter().zip(rg_neg.iter()) {
            if a == 0.0 {
                assert_eq!(b, 0.0);
            } else {
                assert_eq!(a.to_bits(), (-b).to_bits());
            }
        }

        // 6. WelfordAccumulator: merge invariance, extreme scale [-1e308, +1e308], atomic NaN reject.
        let mut full = WelfordAccumulator::new();
        let mut a = WelfordAccumulator::new();
        let mut b = WelfordAccumulator::new();
        for (i, &v) in base.iter().enumerate() {
            full.update(v).unwrap();
            if i < 2 {
                a.update(v).unwrap();
            } else {
                b.update(v).unwrap();
            }
        }
        a.merge(&b).unwrap();
        assert_eq!(full.count(), 5);
        assert_eq!(a.count(), 5);
        assert!((full.mean().unwrap() - mu).abs() < 1e-14);
        assert!((a.mean().unwrap() - mu).abs() < 1e-14);
        assert!((full.variance(1).unwrap() - variance(&base, 1).unwrap()).abs() < 1e-13);
        assert!((a.variance(1).unwrap() - variance(&base, 1).unwrap()).abs() < 1e-13);

        // Atomic rejection of NaN
        assert!(matches!(
            full.update(f64::NAN),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert_eq!(full.count(), 5);

        // [-1e308, +1e308]: std_dev(1) stays finite to 53 bits while variance(1) reports overflow.
        let mut huge = WelfordAccumulator::new();
        huge.update(-1.0e308).unwrap();
        huge.update(1.0e308).unwrap();
        assert_eq!(huge.mean().unwrap(), 0.0);
        let expected_sd = SQRT_2 * 1.0e308;
        assert!(((huge.std_dev(1).unwrap() - expected_sd) / expected_sd).abs() < 1e-14);
        assert!(matches!(
            huge.variance(1),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn r2_oos_exact_invariance_and_strict_pure_finite_guards() {
        let y = [1.0, 2.0, 3.0, 4.0, 5.0];
        let p = [1.2, 1.9, 3.1, 3.8, 5.2];
        // SS_res = 0.04 + 0.01 + 0.01 + 0.04 + 0.04 = 0.14
        // Mean bench: mean = 3.0, SS_tot = 4 + 1 + 0 + 1 + 4 = 10.0 -> R2 = 1 - 0.14/10 = 0.986
        // Zero bench: SS_zero = 1 + 4 + 9 + 16 + 25 = 55.0 -> R2 = 1 - 0.14/55
        let r2_mean = r2_oos(&y, &p, false).unwrap();
        let r2_zero = r2_oos(&y, &p, true).unwrap();
        assert!((r2_mean - 0.986).abs() < 1e-14);
        assert!((r2_zero - (1.0 - 0.14 / 55.0)).abs() < 1e-14);

        // Perfect predictions -> exact 1.0; benchmark predictions -> 0.0; poor predictions -> < 0.0.
        assert_eq!(r2_oos(&y, &y, false).unwrap(), 1.0);
        assert_eq!(r2_oos(&y, &y, true).unwrap(), 1.0);
        assert!(r2_oos(&y, &[3.0; 5], false).unwrap().abs() < 1e-15);
        assert!(r2_oos(&y, &[0.0; 5], true).unwrap().abs() < 1e-15);
        assert!(r2_oos(&y, &[10.0, -5.0, 20.0, -10.0, 15.0], false).unwrap() < 0.0);

        // Shift invariance (+1e12) for mean benchmark using dyadic residuals (exact after +1e12 shift)
        // and extreme scale invariance (1e-140, 1e140, subnormals).
        let p_dyadic = [1.25, 1.75, 3.25, 3.75, 5.25];
        let r2_dyadic = r2_oos(&y, &p_dyadic, false).unwrap();
        let y_shift: Vec<f64> = y.iter().map(|&v| v + 1e12).collect();
        let p_shift: Vec<f64> = p_dyadic.iter().map(|&v| v + 1e12).collect();
        assert!((r2_oos(&y_shift, &p_shift, false).unwrap() - r2_dyadic).abs() < 1e-14);

        for &scale in &[1e-305_f64, 1e-140, 1e140, 1e300] {
            let ys: Vec<f64> = y.iter().map(|&v| v * scale).collect();
            let ps: Vec<f64> = p.iter().map(|&v| v * scale).collect();
            assert!((r2_oos(&ys, &ps, false).unwrap() - r2_mean).abs() < 1e-12);
            assert!((r2_oos(&ys, &ps, true).unwrap() - r2_zero).abs() < 1e-12);
        }

        // Strict pure-finite rejection (NEVER silently drop NaN/Inf).
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                r2_oos(&[1.0, bad, 3.0], &[1.0, 2.0, 3.0], false),
                Err(SoError::NonFiniteInput { .. })
            ));
            assert!(matches!(
                r2_oos(&[1.0, 2.0, 3.0], &[1.0, bad, 3.0], true),
                Err(SoError::NonFiniteInput { .. })
            ));
        }

        // Dimension mismatch, insufficient obs, zero-variance / all-zero benchmark, overflow.
        assert!(matches!(
            r2_oos(&[1.0, 2.0], &[1.0], false),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            r2_oos(&[], &[], false),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            r2_oos(&[1.0], &[1.0], true),
            Err(SoError::InsufficientObservations { .. })
        ));
        assert!(matches!(
            r2_oos(&[5.0, 5.0, 5.0], &[5.0, 5.1, 4.9], false),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            r2_oos(&[0.0, 0.0, 0.0], &[0.1, 0.2, 0.3], true),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            r2_oos(&[1e-200, 2e-200], &[1e200, 2e200], true),
            Err(SoError::NumericalInstability(_))
        ));
        // Constant y_true + NaN y_pred must still report NonFiniteInput before InvalidInput.
        assert!(matches!(
            r2_oos(&[5.0, 5.0, 5.0], &[5.0, f64::NAN, 5.0], false),
            Err(SoError::NonFiniteInput { name, index: 1 }) if name == "y_pred"
        ));
        assert!(matches!(
            r2_oos(&[0.0, 0.0, 0.0], &[0.0, 0.0, f64::INFINITY], true),
            Err(SoError::NonFiniteInput { name, index: 2 }) if name == "y_pred"
        ));
        // Fast-path parity on larger odd-length ordinary vectors (both mean & zero benchmarks).
        let mut rng = SoRng::seed(42);
        let y_big: Vec<f64> = (0..1025)
            .map(|_| rng.standard_normal() * 3.0 + 1.5)
            .collect();
        let p_big: Vec<f64> = y_big
            .iter()
            .map(|&v| v + rng.standard_normal() * 0.7)
            .collect();
        let mean_y = mean(&y_big).unwrap();
        let sse_ref: f64 = y_big
            .iter()
            .zip(&p_big)
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        let sst_mean_ref: f64 = y_big.iter().map(|&a| (a - mean_y).powi(2)).sum();
        let sst_zero_ref: f64 = y_big.iter().map(|&a| a * a).sum();
        assert!(
            (r2_oos(&y_big, &p_big, false).unwrap() - (1.0 - sse_ref / sst_mean_ref)).abs() < 1e-14
        );
        assert!(
            (r2_oos(&y_big, &p_big, true).unwrap() - (1.0 - sse_ref / sst_zero_ref)).abs() < 1e-14
        );
    }

    #[test]
    fn adr005_weighted_stats_config_mean_variance_t_test_and_refusals() {
        // Explicit default guard: NEVER inherit MissingPolicy::Propagate.
        let def = WeightedStatsConfig::default();
        assert_eq!(def.missing, MissingPolicy::Raise);
        assert_eq!(def.weights, Weights::Uniform);
        assert_eq!(def.ddof, 1);

        // Backwards-compatible serde JSON deserialization.
        let parsed: WeightedStatsConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed, def);

        // Core fixture with dead zero-weight outlier row (index 5).
        let x = [1.2, 2.1, 2.9, 4.2, 5.1, -500.0];
        let fw = [2.0, 1.0, 3.0, 2.0, 1.0, 0.0];
        let aw = [0.5, 1.5, 2.0, 0.8, 1.2, 0.0];
        let pw = [1.5, 0.7, 2.2, 1.1, 0.9, 0.0];

        // 1. Frequency exact row-replication identity (N_f = 9).
        let mut x_exp = Vec::new();
        for (&xi, &wi) in x.iter().zip(fw.iter()) {
            for _ in 0..(wi as usize) {
                x_exp.push(xi);
            }
        }
        for ddof in [0usize, 1] {
            let cfg_f = WeightedStatsConfig::new()
                .with_weights(Weights::frequency(fw.to_vec()).unwrap())
                .with_ddof(ddof);
            assert!((cfg_f.mean(&x).unwrap() - mean(&x_exp).unwrap()).abs() < 1e-14);
            assert!((cfg_f.variance(&x).unwrap() - variance(&x_exp, ddof).unwrap()).abs() < 1e-13);
            assert!((cfg_f.std_dev(&x).unwrap() - std_dev(&x_exp, ddof).unwrap()).abs() < 1e-13);
        }
        // Single compressed row with fw = [3.0] matches expanded [4.5, 4.5, 4.5] (var = 0.0).
        let cfg_f_single = WeightedStatsConfig::new()
            .with_weights(Weights::frequency(vec![3.0]).unwrap())
            .with_ddof(1);
        assert_eq!(cfg_f_single.mean(&[4.5]).unwrap(), 4.5);
        assert_eq!(cfg_f_single.variance(&[4.5]).unwrap(), 0.0);

        // Frequency t_test_1samp matches expanded t_test_1samp identically.
        let cfg_f1 =
            WeightedStatsConfig::new().with_weights(Weights::frequency(fw.to_vec()).unwrap());
        let tf = cfg_f1.t_test_1samp(&x, 2.5, Alternative::TwoSided).unwrap();
        let te = crate::parametric::t_test_1samp(&x_exp, 2.5, Alternative::TwoSided).unwrap();
        assert_eq!(tf.df, te.df);
        assert!((tf.statistic - te.statistic).abs() < 1e-13);
        assert!((tf.p_value - te.p_value).abs() < 1e-13);

        // 2. Analytic matches np.cov(..., aweights=aw) / R cov.wt unbiased & legacy weighted_variance.
        let w1_aw: f64 = aw[..5].iter().sum();
        let w2_aw: f64 = aw[..5].iter().map(|&v| v * v).sum();
        let mu_aw: f64 = x[..5]
            .iter()
            .zip(aw[..5].iter())
            .map(|(&xi, &wi)| wi * xi)
            .sum::<f64>()
            / w1_aw;
        let sse_aw: f64 = x[..5]
            .iter()
            .zip(aw[..5].iter())
            .map(|(&xi, &wi)| wi * (xi - mu_aw).powi(2))
            .sum();
        let var_aw_d0 = sse_aw / w1_aw;
        let var_aw_d1 = sse_aw / (w1_aw - w2_aw / w1_aw);

        let cfg_a0 = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(aw.to_vec()).unwrap())
            .with_ddof(0);
        let cfg_a1 = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(aw.to_vec()).unwrap())
            .with_ddof(1);
        assert!((cfg_a0.mean(&x).unwrap() - mu_aw).abs() < 1e-14);
        assert!((cfg_a0.variance(&x).unwrap() - var_aw_d0).abs() < 1e-14);
        assert!((cfg_a1.variance(&x).unwrap() - var_aw_d1).abs() < 1e-14);
        assert!((weighted_variance(&x, &aw, false).unwrap() - var_aw_d0).abs() < 1e-14);
        assert!((weighted_variance(&x, &aw, true).unwrap() - var_aw_d1).abs() < 1e-14);

        // Cancellation-free Kish denominator on extreme weight ratio [1.0, 1e-18]:
        // exact D_var(1) = 2 * 1.0 * 1e-18 / (1.0 + 1e-18) = 2e-18;
        // x = [0.0, 1.0], mu = 1e-18, SSE = 1e-18 * (1 - 1e-18) => var = 0.5!
        let cfg_ext = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(vec![1.0, 1e-18]).unwrap())
            .with_ddof(1);
        assert!((cfg_ext.variance(&[0.0, 1.0]).unwrap() - 0.5).abs() < 1e-14);

        // 3. Sampling matches R survey::svyvar: D_var(1) = W_1 * (n_act - 1) / n_act.
        let w1_pw: f64 = pw[..5].iter().sum();
        let mu_pw: f64 = x[..5]
            .iter()
            .zip(pw[..5].iter())
            .map(|(&xi, &wi)| wi * xi)
            .sum::<f64>()
            / w1_pw;
        let sse_pw: f64 = x[..5]
            .iter()
            .zip(pw[..5].iter())
            .map(|(&xi, &wi)| wi * (xi - mu_pw).powi(2))
            .sum();
        let svyvar_ref = sse_pw / (w1_pw * 4.0 / 5.0);
        let cfg_p1 = WeightedStatsConfig::new()
            .with_weights(Weights::sampling(pw.to_vec()).unwrap())
            .with_ddof(1);
        assert!((cfg_p1.mean(&x).unwrap() - mu_pw).abs() < 1e-14);
        assert!((cfg_p1.variance(&x).unwrap() - svyvar_ref).abs() < 1e-14);

        // 4. Positive-scale invariance (0-ULP for 8.0*w; < 1e-13 for 7.5*w and 1e120*w).
        let aw_8: Vec<f64> = aw.iter().map(|&v| v * 8.0).collect();
        let pw_8: Vec<f64> = pw.iter().map(|&v| v * 8.0).collect();
        assert_eq!(
            cfg_a1.variance(&x).unwrap().to_bits(),
            WeightedStatsConfig::new()
                .with_weights(Weights::analytic(aw_8).unwrap())
                .variance(&x)
                .unwrap()
                .to_bits()
        );
        assert_eq!(
            cfg_p1.variance(&x).unwrap().to_bits(),
            WeightedStatsConfig::new()
                .with_weights(Weights::sampling(pw_8).unwrap())
                .variance(&x)
                .unwrap()
                .to_bits()
        );
        for factor in [7.5_f64, 1e120_f64, 1e-120_f64] {
            let aw_s: Vec<f64> = aw.iter().map(|&v| v * factor).collect();
            let pw_s: Vec<f64> = pw.iter().map(|&v| v * factor).collect();
            let va = WeightedStatsConfig::new()
                .with_weights(Weights::analytic(aw_s.clone()).unwrap())
                .variance(&x)
                .unwrap();
            let vp = WeightedStatsConfig::new()
                .with_weights(Weights::sampling(pw_s).unwrap())
                .variance(&x)
                .unwrap();
            assert!((va - var_aw_d1).abs() < 1e-13);
            assert!((vp - svyvar_ref).abs() < 1e-13);
            assert!((weighted_variance(&x, &aw_s, true).unwrap() - var_aw_d1).abs() < 1e-13);
            assert!((weighted_mean(&x, &aw_s).unwrap() - mu_aw).abs() < 1e-13);
        }

        // 5. MissingPolicy::Omit drops NaN in x and weights cleanly.
        let x_na = [1.2, f64::NAN, 2.9, 4.2, 5.1, -500.0];
        let w_na = Weights::Analytic(vec![0.5, 1.5, 2.0, f64::NAN, 1.2, 0.0]);
        let cfg_omit = WeightedStatsConfig::new()
            .with_weights(w_na)
            .with_missing(MissingPolicy::Omit);
        let cfg_clean = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(vec![0.5, 2.0, 1.2, 0.0]).unwrap());
        assert_eq!(
            cfg_omit.mean(&x_na).unwrap().to_bits(),
            cfg_clean.mean(&[1.2, 2.9, 5.1, -500.0]).unwrap().to_bits()
        );
        assert_eq!(
            cfg_omit.variance(&x_na).unwrap().to_bits(),
            cfg_clean
                .variance(&[1.2, 2.9, 5.1, -500.0])
                .unwrap()
                .to_bits()
        );

        // 6. Mandatory refusals:
        //    - Sampling on classical t_test_1samp -> UnsupportedOperation
        assert!(matches!(
            cfg_p1.t_test_1samp(&x, 0.0, Alternative::TwoSided),
            Err(SoError::UnsupportedOperation(_))
        ));
        //    - MissingPolicy::Propagate -> InvalidInput
        assert!(matches!(
            WeightedStatsConfig::new()
                .with_missing(MissingPolicy::Propagate)
                .mean(&x),
            Err(SoError::InvalidInput(_))
        ));
        //    - ±Inf under ALL policies -> NonFiniteInput
        let x_inf = [1.0, f64::INFINITY, f64::NAN, 4.0, 5.0, 6.0];
        let w_inf = Weights::Analytic(vec![1.0, 1.0, 1.0, f64::NEG_INFINITY, 1.0, 1.0]);
        for pol in [
            MissingPolicy::Raise,
            MissingPolicy::Omit,
            MissingPolicy::Propagate,
        ] {
            assert!(matches!(
                WeightedStatsConfig::new()
                    .with_weights(Weights::analytic(aw.to_vec()).unwrap())
                    .with_missing(pol)
                    .variance(&x_inf),
                Err(SoError::NonFiniteInput { name, index: 1 }) if name == "x"
            ));
            assert!(matches!(
                WeightedStatsConfig::new()
                    .with_weights(w_inf.clone())
                    .with_missing(pol)
                    .mean(&x),
                Err(SoError::NonFiniteInput { name, index: 3 }) if name == "weights"
            ));
        }
        //    - Fractional Frequency -> InvalidInput
        assert!(matches!(
            WeightedStatsConfig::new()
                .with_weights(Weights::Frequency(vec![1.0, 1.5, 2.0, 1.0, 1.0, 0.0]))
                .variance(&x),
            Err(SoError::InvalidInput(_))
        ));
        //    - All-zero retained weights after Omit -> InvalidInput
        assert!(matches!(
            WeightedStatsConfig::new()
                .with_weights(Weights::Analytic(vec![0.0, 0.0, 5.0]))
                .with_missing(MissingPolicy::Omit)
                .mean(&[1.0, 2.0, f64::NAN]),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn adr005_weighted_stats_cancellation_and_subnormal_regressions() {
        // 1. S1 counterexample 1: [1e16, -1e16, 1.0, 3.0] must match Uniform mean == 1.0 (not 1.5).
        let x_cancel = [1.0e16, -1.0e16, 1.0, 3.0];
        let ones4 = [1.0; 4];
        assert_eq!(mean(&x_cancel).unwrap(), 1.0);
        assert_eq!(weighted_mean(&x_cancel, &ones4).unwrap(), 1.0);
        assert_eq!(
            WeightedStatsConfig::new()
                .with_weights(Weights::frequency(ones4.to_vec()).unwrap())
                .mean(&x_cancel)
                .unwrap(),
            1.0
        );
        assert_eq!(
            WeightedStatsConfig::new()
                .with_weights(Weights::analytic(ones4.to_vec()).unwrap())
                .mean(&x_cancel)
                .unwrap(),
            1.0
        );

        // 2. S1 counterexample 2: multi-tier exact cancellation [2^100, 2^60, 1, -2^100, -2^60, 3].
        let p100 = 2.0_f64.powi(100);
        let p60 = 2.0_f64.powi(60);
        let x_tier = [p100, p60, 1.0, -p100, -p60, 3.0];
        let ones6 = [1.0; 6];
        let expected_tier = 4.0 / 6.0;
        assert!((weighted_mean(&x_tier, &ones6).unwrap() - expected_tier).abs() <= 1e-15);
        assert!(
            (WeightedStatsConfig::new()
                .with_weights(Weights::frequency(ones6.to_vec()).unwrap())
                .mean(&x_tier)
                .unwrap()
                - expected_tier)
                .abs()
                <= 1e-15
        );

        // 3. Weighted two_prod cancellation: w = [3*(1+2^-51), 5*(1+2^-51), 1], x = [5*2^55, -3*2^55, 9].
        let eps = 2.0_f64.powi(-51);
        let w_prod = [3.0 * (1.0 + eps), 5.0 * (1.0 + eps), 1.0];
        let x_prod = [5.0 * 2.0_f64.powi(55), -3.0 * 2.0_f64.powi(55), 9.0];
        // Exact binary64 rational value: 3*(1+2^-51)*5*2^55 + 5*(1+2^-51)*(-3*2^55) + 9
        // where 5*(1+2^-51) rounds to 5 + 3*2^-50 in binary64, leaving (9 - 24) / (9 + 8*2^-51) -> wait:
        // verify against exact two_prod + ExactAccumulator formula directly.
        let exact_num = {
            let (p0h, p0l) = two_prod(w_prod[0], x_prod[0]);
            let (p1h, p1l) = two_prod(w_prod[1], x_prod[1]);
            let (p2h, p2l) = two_prod(w_prod[2], x_prod[2]);
            neumaier_sum(&[p0h, p0l, p1h, p1l, p2h, p2l]).unwrap()
        };
        let exact_den = neumaier_sum(&w_prod).unwrap();
        let exact_mu = exact_num / exact_den;
        let got_wm = weighted_mean(&x_prod, &w_prod).unwrap();
        let got_cfg = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(w_prod.to_vec()).unwrap())
            .mean(&x_prod)
            .unwrap();
        assert!(
            (got_wm - exact_mu).abs() <= 1e-14,
            "got={got_wm}, exact={exact_mu}"
        );
        assert!(
            (got_cfg - exact_mu).abs() <= 1e-14,
            "got={got_cfg}, exact={exact_mu}"
        );

        // 4. S1 counterexample 3: subnormal (< 1e-290) upscaling preserves exact scaled std_dev.
        let x_sub = [f64::from_bits(20), f64::from_bits(40), f64::from_bits(100)];
        let w_sub = [0.3, 0.7, 1.1];
        let x_lifted: Vec<f64> = x_sub.iter().map(|&v| scale_by_pow2_exp(v, 512)).collect();
        let cfg_sub = WeightedStatsConfig::new()
            .with_weights(Weights::analytic(w_sub.to_vec()).unwrap())
            .with_ddof(1);
        let sd_sub = cfg_sub.std_dev(&x_sub).unwrap();
        let sd_lifted = cfg_sub.std_dev(&x_lifted).unwrap();
        let expected_sd_sub = scale_by_pow2_exp(sd_lifted, -512);
        assert_eq!(sd_sub.to_bits(), expected_sd_sub.to_bits());
        let mu_sub = cfg_sub.mean(&x_sub).unwrap();
        let mu_lifted = cfg_sub.mean(&x_lifted).unwrap();
        assert_eq!(
            mu_sub.to_bits(),
            scale_by_pow2_exp(mu_lifted, -512).to_bits()
        );
    }

    #[test]
    fn fast_path_mean_sse_variance_v12_and_equilibrated_parity() {
        let mut rng = SoRng::seed(2026_1229);

        // 1. Fast-path vs equilibrated-fallback parity across odd/even lengths & ordinary scales.
        for &n in &[2usize, 7, 16, 257, 1025] {
            let base: Vec<f64> = (0..n).map(|_| rng.standard_normal() * 2.5 + 10.0).collect();
            for &scale in &[1.0e-100_f64, 1.0, 1.0e100] {
                let x: Vec<f64> = base.iter().map(|&v| v * scale).collect();
                let (m_fast, sse_fast) = mean_and_sse(&x);
                let (m_eq, sse_eq) = mean_and_sse_equilibrated(&x);
                let rel_m = (m_fast - m_eq).abs() / m_eq.abs().max(scale);
                let rel_s = (sse_fast - sse_eq).abs() / sse_eq.max(scale * scale);
                assert!(
                    rel_m <= 1e-14,
                    "n={n} scale={scale:e}: rel_m={rel_m:e} ({m_fast:e} vs {m_eq:e})"
                );
                assert!(
                    rel_s <= 1e-14,
                    "n={n} scale={scale:e}: rel_s={rel_s:e} ({sse_fast:e} vs {sse_eq:e})"
                );

                let v_fast = variance(&x, 1).unwrap();
                let v_eq = variance_equilibrated(&x, 1);
                let rel_v = (v_fast - v_eq).abs() / v_eq.max(scale * scale);
                assert!(rel_v <= 1e-14, "n={n} scale={scale:e}: rel_v={rel_v:e}");
            }
        }

        // 2. Extreme V12 scales (1e±160, 1e±300, subnormals 5e-324) route to equilibrated fallback.
        let unit = [1.0, 2.0, 3.0, 4.0, 5.0];
        let (m_u, sse_u) = mean_and_sse(&unit);
        assert!((m_u - 3.0).abs() < 1e-15 && (sse_u - 10.0).abs() < 1e-15);
        for &scale in &[1.0e-160_f64, 1.0e-300, 1.0e160, 1.0e300] {
            let xs: Vec<f64> = unit.iter().map(|&v| v * scale).collect();
            let (m_s, sse_s) = mean_and_sse(&xs);
            assert!(((m_s / scale) - 3.0).abs() <= 1e-14);
            let sd_s = std_dev(&xs, 1).unwrap();
            let expected_sd = (2.5_f64).sqrt() * scale;
            assert!(((sd_s - expected_sd) / expected_sd).abs() <= 1e-14);
            if scale.abs() <= 1.0e150 && scale.abs() >= 1.0e-150 {
                assert!(((sse_s / (scale * scale)) - 10.0).abs() <= 1e-14);
            }
        }

        // Subnormal 5e-324 slice: pow2_inv_pair must lift without 1/s overflow.
        let sub = [
            f64::from_bits(1),
            f64::from_bits(2),
            f64::from_bits(3),
            f64::from_bits(4),
            f64::from_bits(5),
        ];
        let sd_sub = std_dev(&sub, 1).unwrap();
        let expected_sub = (2.5_f64).sqrt() * f64::from_bits(1);
        assert!(((sd_sub - expected_sub) / expected_sub).abs() <= 1e-14);
        assert!(skewness(&sub, true).unwrap().abs() <= 1e-14);
        assert!((kurtosis(&sub, true, true).unwrap() + 1.3).abs() <= 1e-14);
        let z_sub = zscore(&sub, 1).unwrap();
        let z_unit = zscore(&unit, 1).unwrap();
        for (&a, &b) in z_sub.iter().zip(z_unit.iter()) {
            assert!((a - b).abs() <= 1e-14);
        }

        // 3. Sterbenz shift (1e12 + eps), opposing cancellation ([2^60, 1, -2^60], [1e305, 1e295, -1e305]),
        //    and constant plateau [0.1; 257].
        let shifted: Vec<f64> = unit.iter().map(|&v| 1.0e12 + v).collect();
        let (ms, sses) = mean_and_sse(&shifted);
        assert!((ms - (1.0e12 + 3.0)).abs() <= 1e-15);
        assert!((sses - 10.0).abs() <= 1e-14);
        assert!((variance(&shifted, 1).unwrap() - 2.5).abs() <= 1e-14);

        let cancel_60 = [2.0_f64.powi(60), 1.0, -2.0_f64.powi(60)];
        let (mc60, _) = mean_and_sse(&cancel_60);
        assert_eq!(mc60, 1.0 / 3.0);

        let cancel_305 = [1.0e305, 1.0e295, -1.0e305];
        let (mc305, _) = mean_and_sse(&cancel_305);
        assert!(((mc305 - (1.0e295 / 3.0)) / (1.0e295 / 3.0)).abs() <= 1e-14);

        let plateau = vec![0.1_f64; 257];
        let (mp, ssep) = mean_and_sse(&plateau);
        assert_eq!(mp.to_bits(), 0.1_f64.to_bits());
        assert_eq!(ssep, 0.0);
        assert_eq!(variance(&plateau, 1).unwrap(), 0.0);
        assert_eq!(std_dev(&plateau, 1).unwrap(), 0.0);

        // 4. NonFiniteInput exact index preservation via fused validation.
        let mut bad = vec![1.0_f64; 300];
        bad[273] = f64::NAN;
        assert!(matches!(
            mean_and_sse_validated("ctx", "x", &bad, 2),
            Err(SoError::NonFiniteInput { name, index: 273 }) if name == "x"
        ));
        assert!(matches!(
            variance(&bad, 1),
            Err(SoError::NonFiniteInput { name, index: 273 }) if name == "x"
        ));
        assert!(matches!(
            std_dev(&bad, 1),
            Err(SoError::NonFiniteInput { name, index: 273 }) if name == "x"
        ));
        bad[11] = f64::INFINITY;
        assert!(matches!(
            mean_and_sse_validated("ctx", "x", &bad, 2),
            Err(SoError::NonFiniteInput { name, index: 11 }) if name == "x"
        ));
    }

    #[test]
    fn radix_rank_and_sorted_finite_0_ulp_parity_across_all_three_regimes() {
        use so_core::SoRng;

        let mut rng = SoRng::seed(2026_0902);
        let sizes = [
            1usize, 2, 3, 7, 16, 64, 128, 129, 300, 1024, 2047, 2048, 2049, 4096,
        ];
        let methods = [
            TieMethod::Average,
            TieMethod::Min,
            TieMethod::Max,
            TieMethod::Dense,
            TieMethod::Ordinal,
        ];

        for &n in &sizes {
            let mut datasets: Vec<Vec<f64>> = Vec::new();
            // 1. Uniform random with mixed signs
            datasets.push((0..n).map(|_| rng.standard_normal()).collect());
            // 2. Narrow-exponent z-scored / returns-like data (top bytes identical)
            datasets.push(
                (0..n)
                    .map(|i| 1.0 + 1.0e-5 * (((i * 37) % 97) as f64 - 48.0))
                    .collect(),
            );
            // 3. Heavily tied with -0.0, +0.0, subnormals, and extreme values
            let specials = [
                -1.0e300,
                -f64::from_bits(5),
                -f64::from_bits(1),
                -0.0_f64,
                0.0_f64,
                f64::from_bits(1),
                f64::from_bits(5),
                1.0e300,
            ];
            datasets.push(
                (0..n)
                    .map(|i| specials[(i * 13) % specials.len()])
                    .collect(),
            );
            // 4. Constant slice
            datasets.push(vec![42.5_f64; n]);
            // 5. Reverse sorted
            datasets.push((0..n).map(|i| (n - i) as f64).collect());

            let mut order = vec![0usize; n];
            let mut out = vec![0.0_f64; n];

            for data in &datasets {
                // Verify sorted_finite 0-ULP parity (including -0.0 < +0.0)
                let got_sorted = sorted_finite("x", data).unwrap();
                let mut ref_sorted = data.clone();
                ref_sorted.sort_unstable_by(f64::total_cmp);
                assert_eq!(got_sorted.len(), ref_sorted.len());
                for (a, b) in got_sorted.iter().zip(ref_sorted.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits(), "sorted_finite mismatch at n={n}");
                }

                // Verify quantile 0-ULP parity
                let q_got = quantile(data, 0.37, QuantileMethod::R7).unwrap();
                let q_ref = quantile_sorted_unchecked(&ref_sorted, 0.37, QuantileMethod::R7);
                assert_eq!(q_got.to_bits(), q_ref.to_bits());

                // Verify rank_data_into across all 5 tie methods and both directions
                for &asc in &[true, false] {
                    let mut ref_order: Vec<usize> = (0..n).collect();
                    ref_order.sort_unstable_by(|&a, &b| {
                        cmp_zero_canon(data[a], data[b], asc).then_with(|| a.cmp(&b))
                    });
                    for &m in &methods {
                        rank_data_into(data, m, asc, &mut order, &mut out).unwrap();
                        let mut ref_out = vec![0.0_f64; n];
                        assign_ranks_from_sorted_unchecked(data, &ref_order, m, &mut ref_out);
                        assert_eq!(order, ref_order, "order mismatch n={n} asc={asc}");
                        for (a, b) in out.iter().zip(ref_out.iter()) {
                            assert_eq!(a.to_bits(), b.to_bits(), "rank mismatch n={n} m={m:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rank_from_sorted_indices_into_full_and_nan_subset() {
        let x = [3.0, f64::NAN, 1.0, 2.0, 1.0, f64::INFINITY];
        // Valid finite indices in ascending value order (stable tie-break: 2 before 4)
        let sorted_valid = [2usize, 4, 3, 0];
        let mut out = vec![f64::NAN; x.len()];
        rank_from_sorted_indices_into(&x, &sorted_valid, TieMethod::Average, &mut out).unwrap();
        assert_eq!(out[2], 1.5);
        assert_eq!(out[4], 1.5);
        assert_eq!(out[3], 3.0);
        assert_eq!(out[0], 4.0);
        assert!(out[1].is_nan());
        assert!(out[5].is_nan());

        // Error checks: empty, length mismatch, OOB, non-finite indexed entry
        assert!(matches!(
            rank_from_sorted_indices_into(&x, &[], TieMethod::Average, &mut out),
            Err(SoError::InsufficientObservations { .. })
        ));
        let mut short_out = vec![0.0; 2];
        assert!(matches!(
            rank_from_sorted_indices_into(&x, &sorted_valid, TieMethod::Average, &mut short_out),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            rank_from_sorted_indices_into(&x, &[99], TieMethod::Average, &mut out),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            rank_from_sorted_indices_into(&x, &[1], TieMethod::Average, &mut out),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
    }
}
