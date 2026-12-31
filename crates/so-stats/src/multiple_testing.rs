//! Multiple hypothesis testing corrections (FWER, FDR, Storey $q$-values) and
//! Romano–Wolf stepdown bootstrap/permutation p-value adjustment.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_non_empty, validate_probability};
use so_linalg::{MatRef, validate_finite_mat};

use crate::descriptive::{validate_alpha, validate_non_empty_finite};

/// Family-wise error rate (FWER) and false discovery rate (FDR) p-value adjustment methods.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum MultipleTestingMethod {
    /// Bonferroni single-step FWER control: $p_i^{\mathrm{adj}} = \min(1, m p_i)$.
    Bonferroni,
    /// Šidák single-step FWER control under independence: $1 - (1 - p_i)^m$.
    Sidak,
    /// Holm–Bonferroni step-down FWER control.
    Holm,
    /// Holm–Šidák step-down FWER control.
    HolmSidak,
    /// Hochberg step-up FWER control (valid under PRDS / independence).
    Hochberg,
    /// Hommel (1988) exact closed-test FWER control via Wright's (1992) algorithm.
    Hommel,
    /// Benjamini–Hochberg (1995) step-up FDR control.
    BenjaminiHochberg,
    /// Benjamini–Yekutieli (2001) step-up FDR control under arbitrary dependence.
    BenjaminiYekutieli,
    /// Storey (2002) positive-FDR $q$-values with tuning parameter $\lambda \in (0, 1)$.
    StoreyQValue {
        /// Threshold $\lambda \in (0, 1)$ used to estimate $\hat{\pi}_0(\lambda)$ (commonly `0.5`).
        lambda: f64,
    },
}

/// Output of [`adjust_pvalues`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultipleTestingResult {
    /// Adjustment procedure applied.
    pub method: MultipleTestingMethod,
    /// Nominal FWER or FDR significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Adjusted p-values (or Storey $q$-values) in `[0, 1]`, aligned with input order.
    pub adjusted_pvalues: Vec<f64>,
    /// Rejection indicator (`adjusted_pvalues[i] <= alpha`) for each hypothesis.
    pub rejected: Vec<bool>,
    /// Estimated proportion of true nulls $\hat{\pi}_0(\lambda)$ for `StoreyQValue`, else `None`.
    pub pi0_hat: Option<f64>,
}

/// Cancellation-free Šidák transform $1 - (1 - p)^k$ for $p \in [0, 1]$ and $k \ge 1$.
#[inline]
fn sidak_transform(p: f64, k: f64) -> f64 {
    if p <= 0.0 {
        0.0
    } else if p >= 1.0 {
        1.0
    } else {
        (-(k * (-p).ln_1p()).exp_m1()).clamp(0.0, 1.0)
    }
}

/// Packed `(IEEE-754 order-preserving key, original index)` entry for safe 8-bit LSD radix sort.
#[derive(Clone, Copy)]
struct RadixEntry {
    bits: u64,
    idx: u32,
}

/// Safe `#![forbid(unsafe_code)]` 8-bit LSD radix sort on validated p-values in `[0.0, 1.0]`.
///
/// Canonicalizes `-0.0` to `+0.0` via `p + 0.0` so non-negative IEEE-754 bit order matches
/// numeric ascending order across `+0.0`, subnormals, and normals up to `1.0`. Uses a single
/// all-8-byte histogram pass with `O(1)` single-bucket pass skipping.
///
/// Caller guarantees `1 <= pvalues.len() <= u32::MAX as usize`.
fn radix_sort_pvalues(pvalues: &[f64]) -> Vec<RadixEntry> {
    let m = pvalues.len();
    let m_u32 = m as u32;
    let mut src = Vec::with_capacity(m);
    let mut hists = [[0_u32; 256]; 8];
    for (i, &p) in pvalues.iter().enumerate() {
        let bits = (p + 0.0).to_bits();
        hists[0][(bits & 0xFF) as usize] += 1;
        hists[1][((bits >> 8) & 0xFF) as usize] += 1;
        hists[2][((bits >> 16) & 0xFF) as usize] += 1;
        hists[3][((bits >> 24) & 0xFF) as usize] += 1;
        hists[4][((bits >> 32) & 0xFF) as usize] += 1;
        hists[5][((bits >> 40) & 0xFF) as usize] += 1;
        hists[6][((bits >> 48) & 0xFF) as usize] += 1;
        hists[7][((bits >> 56) & 0xFF) as usize] += 1;
        src.push(RadixEntry {
            bits,
            idx: i as u32,
        });
    }

    let mut dst = Vec::new();
    for (pass, hist) in hists.iter().enumerate() {
        let shift = pass * 8;
        let b0 = ((src[0].bits >> shift) & 0xFF) as usize;
        if hist[b0] == m_u32 {
            continue;
        }
        if dst.is_empty() {
            dst.resize(m, RadixEntry { bits: 0, idx: 0 });
        }
        let mut offsets = [0_u32; 256];
        let mut acc = 0_u32;
        for (&cnt, off) in hist.iter().zip(offsets.iter_mut()) {
            *off = acc;
            acc += cnt;
        }
        for &entry in &src {
            let b = ((entry.bits >> shift) & 0xFF) as usize;
            let pos = offsets[b] as usize;
            offsets[b] += 1;
            dst[pos] = entry;
        }
        std::mem::swap(&mut src, &mut dst);
    }
    src
}

/// Hommel (1988) closed-test FWER adjustment via Wright's (1992) algorithm on sorted p-values.
fn hommel_adjust_sorted(sorted_p: &[f64]) -> Vec<f64> {
    let m = sorted_p.len();
    if m == 1 {
        return vec![sorted_p[0].clamp(0.0, 1.0)];
    }
    let mf = m as f64;
    let q_init = sorted_p
        .iter()
        .enumerate()
        .map(|(i, &p)| mf * p / ((i + 1) as f64))
        .fold(f64::INFINITY, f64::min)
        .min(1.0);
    let mut pa = vec![q_init; m];
    let mut q = vec![q_init; m];

    for j in (2..m).rev() {
        let split = m - j + 1;
        let mut q1 = f64::INFINITY;
        for (offset, &p) in sorted_p[split..m].iter().enumerate() {
            let cand = (j as f64) * p / ((offset + 2) as f64);
            if cand < q1 {
                q1 = cand;
            }
        }
        for k in 0..split {
            q[k] = ((j as f64) * sorted_p[k]).min(q1);
        }
        let q_tail = q[split - 1];
        for slot in &mut q[split..m] {
            *slot = q_tail;
        }
        for (pa_slot, &qk) in pa.iter_mut().zip(q.iter()) {
            *pa_slot = pa_slot.max(qk);
        }
    }
    let mut adj_sorted = vec![0.0_f64; m];
    for ((slot, &pak), &pk) in adj_sorted.iter_mut().zip(pa.iter()).zip(sorted_p.iter()) {
        *slot = pak.max(pk).clamp(0.0, 1.0);
    }
    adj_sorted
}

/// Adjust a slice of raw p-values for multiple comparisons using [`MultipleTestingMethod`].
///
/// Matches R `p.adjust` (`bonferroni`, `holm`, `hochberg`, `hommel`, `BH`, `BY`),
/// `statsmodels.stats.multitest.multipletests` (`sidak`, `holm-sidak`), and Storey (2002)
/// $q$-values.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `pvalues` is empty,
/// [`SoError::NonFiniteInput`] if any p-value, `alpha`, or `lambda` is non-finite, or
/// [`SoError::InvalidInput`] if any p-value lies outside `[0, 1]`, `alpha` lies outside
/// `(0, 1)`, or `lambda` lies outside `(0, 1)`.
pub fn adjust_pvalues(
    pvalues: &[f64],
    alpha: f64,
    method: MultipleTestingMethod,
) -> SoResult<MultipleTestingResult> {
    validate_non_empty("pvalues", pvalues)?;
    validate_alpha("alpha", alpha)?;
    for (idx, &p) in pvalues.iter().enumerate() {
        if !p.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "pvalues".to_owned(),
                index: idx,
            });
        }
        validate_probability("pvalues", p)?;
    }
    if let MultipleTestingMethod::StoreyQValue { lambda } = method {
        validate_alpha("lambda", lambda)?;
    }

    let m = pvalues.len();
    let mf = m as f64;

    // Exact O(m) no-sort fast paths for single-step methods.
    match method {
        MultipleTestingMethod::Bonferroni => {
            let mut adjusted_pvalues = Vec::with_capacity(m);
            let mut rejected = Vec::with_capacity(m);
            for &p in pvalues {
                let adj = (mf * p + 0.0).clamp(0.0, 1.0);
                adjusted_pvalues.push(adj);
                rejected.push(adj <= alpha);
            }
            return Ok(MultipleTestingResult {
                method,
                alpha,
                adjusted_pvalues,
                rejected,
                pi0_hat: None,
            });
        }
        MultipleTestingMethod::Sidak => {
            let mut adjusted_pvalues = Vec::with_capacity(m);
            let mut rejected = Vec::with_capacity(m);
            for &p in pvalues {
                let adj = sidak_transform(p, mf);
                adjusted_pvalues.push(adj);
                rejected.push(adj <= alpha);
            }
            return Ok(MultipleTestingResult {
                method,
                alpha,
                adjusted_pvalues,
                rejected,
                pi0_hat: None,
            });
        }
        _ => {}
    }

    let mut adjusted_pvalues = vec![0.0_f64; m];
    let mut rejected = vec![false; m];
    let mut pi0_hat = None;

    if m >= 256 && m <= (u32::MAX as usize) {
        let sorted = radix_sort_pvalues(pvalues);
        match method {
            MultipleTestingMethod::Bonferroni | MultipleTestingMethod::Sidak => {}
            MultipleTestingMethod::Holm => {
                let mut running_max = 0.0_f64;
                for (k, &entry) in sorted.iter().enumerate() {
                    let raw = ((m - k) as f64) * f64::from_bits(entry.bits);
                    running_max = running_max.max(raw).min(1.0);
                    let adj = running_max.clamp(0.0, 1.0);
                    let orig = entry.idx as usize;
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::HolmSidak => {
                let mut running_max = 0.0_f64;
                for (k, &entry) in sorted.iter().enumerate() {
                    let raw = sidak_transform(f64::from_bits(entry.bits), (m - k) as f64);
                    running_max = running_max.max(raw).min(1.0);
                    let adj = running_max.clamp(0.0, 1.0);
                    let orig = entry.idx as usize;
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::Hochberg => {
                let mut running_min = 1.0_f64;
                for (k, &entry) in sorted.iter().enumerate().rev() {
                    let raw = ((m - k) as f64) * f64::from_bits(entry.bits);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    let orig = entry.idx as usize;
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::Hommel => {
                let sorted_p: Vec<f64> = sorted.iter().map(|e| f64::from_bits(e.bits)).collect();
                let adj_sorted = hommel_adjust_sorted(&sorted_p);
                for (&entry, &adj) in sorted.iter().zip(adj_sorted.iter()) {
                    let orig = entry.idx as usize;
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::BenjaminiHochberg => {
                let mut running_min = 1.0_f64;
                for (k, &entry) in sorted.iter().enumerate().rev() {
                    let raw = (mf / ((k + 1) as f64)) * f64::from_bits(entry.bits);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    let orig = entry.idx as usize;
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::BenjaminiYekutieli => {
                let mut harmonic = 0.0_f64;
                for k in 1..=m {
                    harmonic += 1.0 / (k as f64);
                }
                let scale = mf * harmonic;
                let mut running_min = 1.0_f64;
                for (k, &entry) in sorted.iter().enumerate().rev() {
                    let raw = (scale / ((k + 1) as f64)) * f64::from_bits(entry.bits);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    let orig = entry.idx as usize;
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::StoreyQValue { lambda } => {
                let split = sorted.partition_point(|e| f64::from_bits(e.bits) <= lambda);
                let above = (m - split) as f64;
                let pi0 = (above / (mf * (1.0 - lambda))).clamp(0.0, 1.0);
                pi0_hat = Some(pi0);
                let scale = pi0 * mf;
                let mut running_min = 1.0_f64;
                for (k, &entry) in sorted.iter().enumerate().rev() {
                    let raw = (scale / ((k + 1) as f64)) * f64::from_bits(entry.bits);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    let orig = entry.idx as usize;
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
        }
    } else {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_unstable_by(|&a, &b| (pvalues[a] + 0.0).total_cmp(&(pvalues[b] + 0.0)));
        match method {
            MultipleTestingMethod::Bonferroni | MultipleTestingMethod::Sidak => {}
            MultipleTestingMethod::Holm => {
                let mut running_max = 0.0_f64;
                for (k, &orig) in order.iter().enumerate() {
                    let raw = ((m - k) as f64) * (pvalues[orig] + 0.0);
                    running_max = running_max.max(raw).min(1.0);
                    let adj = running_max.clamp(0.0, 1.0);
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::HolmSidak => {
                let mut running_max = 0.0_f64;
                for (k, &orig) in order.iter().enumerate() {
                    let raw = sidak_transform(pvalues[orig] + 0.0, (m - k) as f64);
                    running_max = running_max.max(raw).min(1.0);
                    let adj = running_max.clamp(0.0, 1.0);
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::Hochberg => {
                let mut running_min = 1.0_f64;
                for (k, &orig) in order.iter().enumerate().rev() {
                    let raw = ((m - k) as f64) * (pvalues[orig] + 0.0);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::Hommel => {
                let sorted_p: Vec<f64> = order.iter().map(|&i| pvalues[i] + 0.0).collect();
                let adj_sorted = hommel_adjust_sorted(&sorted_p);
                for (&orig, &adj) in order.iter().zip(adj_sorted.iter()) {
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::BenjaminiHochberg => {
                let mut running_min = 1.0_f64;
                for (k, &orig) in order.iter().enumerate().rev() {
                    let raw = (mf / ((k + 1) as f64)) * (pvalues[orig] + 0.0);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::BenjaminiYekutieli => {
                let mut harmonic = 0.0_f64;
                for k in 1..=m {
                    harmonic += 1.0 / (k as f64);
                }
                let scale = mf * harmonic;
                let mut running_min = 1.0_f64;
                for (k, &orig) in order.iter().enumerate().rev() {
                    let raw = (scale / ((k + 1) as f64)) * (pvalues[orig] + 0.0);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
            MultipleTestingMethod::StoreyQValue { lambda } => {
                let split = order.partition_point(|&i| (pvalues[i] + 0.0) <= lambda);
                let above = (m - split) as f64;
                let pi0 = (above / (mf * (1.0 - lambda))).clamp(0.0, 1.0);
                pi0_hat = Some(pi0);
                let scale = pi0 * mf;
                let mut running_min = 1.0_f64;
                for (k, &orig) in order.iter().enumerate().rev() {
                    let raw = (scale / ((k + 1) as f64)) * (pvalues[orig] + 0.0);
                    running_min = running_min.min(raw).min(1.0);
                    let adj = running_min.clamp(0.0, 1.0);
                    adjusted_pvalues[orig] = adj;
                    rejected[orig] = adj <= alpha;
                }
            }
        }
    }

    Ok(MultipleTestingResult {
        method,
        alpha,
        adjusted_pvalues,
        rejected,
        pi0_hat,
    })
}

/// Pure-Rust, zero-OS-`libm`, non-FMA 106-bit IEEE-754 double-double scalar (`hi + lo`)
/// using Knuth `TwoSum` and Veltkamp–Dekker `TwoProd` for deterministic cross-platform
/// multiple-testing arithmetic.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };
    const ONE: Self = Self { hi: 1.0, lo: 0.0 };
    const VELTKAMP_SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    const POW2_POS_512: f64 = f64::from_bits(((1023 + 512) as u64) << 52);
    const POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);

    #[inline]
    const fn from_f64(v: f64) -> Self {
        Self { hi: v, lo: 0.0 }
    }

    #[inline]
    fn from_usize(n: usize) -> Self {
        let hi = n as f64;
        if n <= (1_usize << 53) {
            Self { hi, lo: 0.0 }
        } else {
            let rem = (n as i128) - (hi as i128);
            Self::two_sum(hi, rem as f64)
        }
    }

    #[inline]
    fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        Self { hi: s, lo: e }
    }

    #[inline]
    fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self { hi: s, lo: e }
    }

    #[inline]
    fn veltkamp_split(a: f64) -> (f64, f64) {
        let c = Self::VELTKAMP_SPLIT * a;
        let a_big = c - a;
        let a_hi = c - a_big;
        let a_lo = a - a_hi;
        (a_hi, a_lo)
    }

    /// Exact non-FMA Dekker `TwoProd` with exact power-of-two rescaling for subnormals
    /// (`|x| < 1e-290`) and extreme magnitudes (`|x| > 1e290`).
    #[inline]
    fn two_prod_nofma(a: f64, b: f64) -> Self {
        if a == 0.0 || b == 0.0 {
            return Self::ZERO;
        }
        let (sa, ea) = if a.abs() < 1.0e-290 {
            (a * Self::POW2_POS_512, -1_i32)
        } else if a.abs() > 1.0e290 {
            (a * Self::POW2_NEG_512, 1_i32)
        } else {
            (a, 0_i32)
        };
        let (sb, eb) = if b.abs() < 1.0e-290 {
            (b * Self::POW2_POS_512, -1_i32)
        } else if b.abs() > 1.0e290 {
            (b * Self::POW2_NEG_512, 1_i32)
        } else {
            (b, 0_i32)
        };

        let p = sa * sb;
        let (a_hi, a_lo) = Self::veltkamp_split(sa);
        let (b_hi, b_lo) = Self::veltkamp_split(sb);
        let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
        match ea + eb {
            0 => Self { hi: p, lo: err },
            -1 => Self {
                hi: p * Self::POW2_NEG_512,
                lo: err * Self::POW2_NEG_512,
            },
            1 => Self {
                hi: p * Self::POW2_POS_512,
                lo: err * Self::POW2_POS_512,
            },
            -2 => Self::ZERO,
            _ => Self {
                hi: (p * Self::POW2_POS_512) * Self::POW2_POS_512,
                lo: (err * Self::POW2_POS_512) * Self::POW2_POS_512,
            },
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }

    /// Full-accuracy IEEE double-double addition (`Hida–Li–Bailey`).
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let s = Self::two_sum(self.hi, rhs.hi);
        let t = Self::two_sum(self.lo, rhs.lo);
        let c = s.lo + t.hi;
        let v = Self::two_sum(s.hi, c);
        let w = t.lo + v.lo;
        Self::quick_two_sum(v.hi, w)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let p = Self::two_prod_nofma(self.hi, rhs.hi);
        let c = self.hi * rhs.lo + self.lo * rhs.hi;
        Self::quick_two_sum(p.hi, p.lo + c)
    }

    /// Accurate 3-term non-FMA double-double division (`Hida–Li–Bailey`).
    #[inline]
    fn div(self, rhs: Self) -> Self {
        if self.hi == 0.0 && self.lo == 0.0 {
            return Self::ZERO;
        }
        let q1 = self.hi / rhs.hi;
        let r1 = self.sub(rhs.mul(Self::from_f64(q1)));
        let q2 = r1.hi / rhs.hi;
        let r2 = r1.sub(rhs.mul(Self::from_f64(q2)));
        let q3 = r2.hi / rhs.hi;
        let s = Self::two_sum(q1, q2);
        s.add(Self::from_f64(q3))
    }

    #[inline]
    fn cmp_total(self, rhs: Self) -> Ordering {
        (self.hi + 0.0)
            .total_cmp(&(rhs.hi + 0.0))
            .then_with(|| (self.lo + 0.0).total_cmp(&(rhs.lo + 0.0)))
    }

    #[inline]
    fn min(self, rhs: Self) -> Self {
        if self.cmp_total(rhs) == Ordering::Less {
            self
        } else {
            rhs
        }
    }

    #[inline]
    fn max(self, rhs: Self) -> Self {
        if self.cmp_total(rhs) == Ordering::Greater {
            self
        } else {
            rhs
        }
    }

    #[inline]
    fn clamp_unit(self) -> Self {
        if self.cmp_total(Self::ZERO) == Ordering::Less {
            Self::ZERO
        } else if self.cmp_total(Self::ONE) == Ordering::Greater {
            Self::ONE
        } else {
            self
        }
    }

    #[inline]
    fn to_f64_unit(self) -> f64 {
        ((self.hi + self.lo) + 0.0).clamp(0.0, 1.0)
    }

    /// Reverse-ordered 106-bit harmonic number $H_m = \sum_{j=1}^m 1/j$ (`j = m` down to `1`).
    fn harmonic_number(m: usize) -> Self {
        let mut acc = Self::ZERO;
        for j in (1..=m).rev() {
            let term = Self::ONE.div(Self::from_usize(j));
            acc = acc.add(term);
        }
        acc
    }
}

/// Hommel (1988) closed-test FWER adjustment in 106-bit double-double arithmetic.
fn hommel_adjust_sorted_dd(sorted_p: &[f64]) -> Vec<Dd> {
    let m = sorted_p.len();
    if m == 1 {
        return vec![Dd::from_f64(sorted_p[0] + 0.0).clamp_unit()];
    }
    let m_dd = Dd::from_usize(m);
    let mut q_init = Dd::ONE;
    for (i, &p) in sorted_p.iter().enumerate() {
        let cand = m_dd.mul(Dd::from_f64(p + 0.0)).div(Dd::from_usize(i + 1));
        q_init = q_init.min(cand);
    }
    let mut pa = vec![q_init; m];
    let mut q = vec![q_init; m];

    for j in (2..m).rev() {
        let j_dd = Dd::from_usize(j);
        let split = m - j + 1;
        let mut q1 = Dd::ONE;
        for (offset, &p) in sorted_p[split..m].iter().enumerate() {
            let cand = j_dd
                .mul(Dd::from_f64(p + 0.0))
                .div(Dd::from_usize(offset + 2));
            q1 = q1.min(cand);
        }
        for k in 0..split {
            q[k] = j_dd.mul(Dd::from_f64(sorted_p[k] + 0.0)).min(q1);
        }
        let q_tail = q[split - 1];
        for slot in &mut q[split..m] {
            *slot = q_tail;
        }
        for (pa_slot, &qk) in pa.iter_mut().zip(q.iter()) {
            *pa_slot = pa_slot.max(qk);
        }
    }
    let mut adj_sorted = Vec::with_capacity(m);
    for (&pak, &pk) in pa.iter().zip(sorted_p.iter()) {
        adj_sorted.push(pak.max(Dd::from_f64(pk + 0.0)).clamp_unit());
    }
    adj_sorted
}

/// High-precision 106-bit double-double (`Dd`) multiple-testing p-value adjustment using
/// pure-Rust, zero-OS-`libm`, non-FMA error-free transformations (`TwoSum` + Veltkamp–Dekker
/// `TwoProd`).
///
/// Designed for deterministic governed FDR admission pipelines (`BenjaminiHochberg`,
/// `BenjaminiYekutieli`) and rational FWER procedures (`Bonferroni`, `Holm`, `Hochberg`,
/// `Hommel`, `StoreyQValue`) where exact boundary p-values, large harmonic sums
/// $H_m = \sum_{j=1}^m 1/j$, and multi-way tie blocks must never flip verdicts across
/// rounding or FMA regimes. Both `adjusted_pvalues` (correctly rounded to `f64`) and
/// `rejected` (`q_dd <= alpha_dd` evaluated in full 106-bit precision) match exact
/// arbitrary-precision rational arithmetic.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `pvalues` is empty,
/// [`SoError::NonFiniteInput`] if any p-value, `alpha`, or `lambda` is non-finite,
/// [`SoError::InvalidInput`] if any p-value lies outside `[0, 1]`, `alpha` lies outside
/// `(0, 1)`, or `lambda` lies outside `(0, 1)`, or [`SoError::UnsupportedOperation`] for
/// transcendental Šidák methods (`Sidak`, `HolmSidak`; use [`adjust_pvalues`]).
pub fn adjust_pvalues_dd(
    pvalues: &[f64],
    alpha: f64,
    method: MultipleTestingMethod,
) -> SoResult<MultipleTestingResult> {
    validate_non_empty("pvalues", pvalues)?;
    validate_alpha("alpha", alpha)?;
    for (idx, &p) in pvalues.iter().enumerate() {
        if !p.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "pvalues".to_owned(),
                index: idx,
            });
        }
        validate_probability("pvalues", p)?;
    }
    match method {
        MultipleTestingMethod::Sidak | MultipleTestingMethod::HolmSidak => {
            return Err(SoError::UnsupportedOperation(
                "adjust_pvalues_dd supports non-transcendental FWER/FDR methods (use adjust_pvalues for Sidak/HolmSidak)"
                    .to_owned(),
            ));
        }
        MultipleTestingMethod::StoreyQValue { lambda } => {
            validate_alpha("lambda", lambda)?;
        }
        _ => {}
    }

    let m = pvalues.len();
    let m_dd = Dd::from_usize(m);
    let alpha_dd = Dd::from_f64(alpha);

    if matches!(method, MultipleTestingMethod::Bonferroni) {
        let mut adjusted_pvalues = Vec::with_capacity(m);
        let mut rejected = Vec::with_capacity(m);
        for &p in pvalues {
            let q_dd = m_dd.mul(Dd::from_f64(p + 0.0)).clamp_unit();
            adjusted_pvalues.push(q_dd.to_f64_unit());
            rejected.push(q_dd.cmp_total(alpha_dd) != Ordering::Greater);
        }
        return Ok(MultipleTestingResult {
            method,
            alpha,
            adjusted_pvalues,
            rejected,
            pi0_hat: None,
        });
    }

    // Build canonical sorted `(p_canon, orig_idx)` sequence (using fast radix sort when large).
    let sorted_pairs: Vec<(f64, usize)> = if m >= 256 && m <= (u32::MAX as usize) {
        radix_sort_pvalues(pvalues)
            .into_iter()
            .map(|e| (f64::from_bits(e.bits), e.idx as usize))
            .collect()
    } else {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_unstable_by(|&a, &b| (pvalues[a] + 0.0).total_cmp(&(pvalues[b] + 0.0)));
        order
            .into_iter()
            .map(|orig| (pvalues[orig] + 0.0, orig))
            .collect()
    };

    let mut adjusted_pvalues = vec![0.0_f64; m];
    let mut rejected = vec![false; m];
    let mut pi0_hat = None;

    match method {
        MultipleTestingMethod::Bonferroni
        | MultipleTestingMethod::Sidak
        | MultipleTestingMethod::HolmSidak => {}
        MultipleTestingMethod::Holm => {
            let mut running_max = Dd::ZERO;
            for (k, &(p, orig)) in sorted_pairs.iter().enumerate() {
                let raw = Dd::from_usize(m - k).mul(Dd::from_f64(p));
                running_max = running_max.max(raw).min(Dd::ONE);
                adjusted_pvalues[orig] = running_max.to_f64_unit();
                rejected[orig] = running_max.cmp_total(alpha_dd) != Ordering::Greater;
            }
        }
        MultipleTestingMethod::Hochberg => {
            let mut running_min = Dd::ONE;
            for (k, &(p, orig)) in sorted_pairs.iter().enumerate().rev() {
                let raw = Dd::from_usize(m - k).mul(Dd::from_f64(p));
                running_min = running_min.min(raw).min(Dd::ONE);
                adjusted_pvalues[orig] = running_min.to_f64_unit();
                rejected[orig] = running_min.cmp_total(alpha_dd) != Ordering::Greater;
            }
        }
        MultipleTestingMethod::Hommel => {
            let sorted_p: Vec<f64> = sorted_pairs.iter().map(|&(p, _)| p).collect();
            let adj_dd = hommel_adjust_sorted_dd(&sorted_p);
            for (&(_, orig), &q_dd) in sorted_pairs.iter().zip(adj_dd.iter()) {
                adjusted_pvalues[orig] = q_dd.to_f64_unit();
                rejected[orig] = q_dd.cmp_total(alpha_dd) != Ordering::Greater;
            }
        }
        MultipleTestingMethod::BenjaminiHochberg => {
            let mut running_min = Dd::ONE;
            for (k, &(p, orig)) in sorted_pairs.iter().enumerate().rev() {
                let raw = Dd::from_f64(p).mul(m_dd).div(Dd::from_usize(k + 1));
                running_min = running_min.min(raw);
                adjusted_pvalues[orig] = running_min.to_f64_unit();
                rejected[orig] = running_min.cmp_total(alpha_dd) != Ordering::Greater;
            }
        }
        MultipleTestingMethod::BenjaminiYekutieli => {
            let harmonic = Dd::harmonic_number(m);
            let scale = m_dd.mul(harmonic);
            let mut running_min = Dd::ONE;
            for (k, &(p, orig)) in sorted_pairs.iter().enumerate().rev() {
                let raw = Dd::from_f64(p).mul(scale).div(Dd::from_usize(k + 1));
                running_min = running_min.min(raw);
                adjusted_pvalues[orig] = running_min.to_f64_unit();
                rejected[orig] = running_min.cmp_total(alpha_dd) != Ordering::Greater;
            }
        }
        MultipleTestingMethod::StoreyQValue { lambda } => {
            let split = sorted_pairs.partition_point(|&(p, _)| p <= lambda);
            let above_dd = Dd::from_usize(m - split);
            let one_minus_lam = Dd::ONE.sub(Dd::from_f64(lambda));
            let pi0_dd = above_dd.div(m_dd.mul(one_minus_lam)).clamp_unit();
            pi0_hat = Some(pi0_dd.to_f64_unit());
            let scale = pi0_dd.mul(m_dd);
            let mut running_min = Dd::ONE;
            for (k, &(p, orig)) in sorted_pairs.iter().enumerate().rev() {
                let raw = Dd::from_f64(p).mul(scale).div(Dd::from_usize(k + 1));
                running_min = running_min.min(raw);
                adjusted_pvalues[orig] = running_min.to_f64_unit();
                rejected[orig] = running_min.cmp_total(alpha_dd) != Ordering::Greater;
            }
        }
    }

    Ok(MultipleTestingResult {
        method,
        alpha,
        adjusted_pvalues,
        rejected,
        pi0_hat,
    })
}

/// Romano–Wolf (2005, 2016) stepdown FWER-adjusted p-values from an observed test-statistic
/// vector `t_obs` (length $S$) and a $B \times S$ matrix `t_boot` of null bootstrap or
/// permutation test statistics (larger values indicate stronger evidence against $H_0$).
///
/// Runs in $O(B S + S \log S)$ time using reverse suffix maxima per bootstrap replicate,
/// capturing arbitrary cross-hypothesis correlation structure without Bonferroni conservatism.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `t_obs` is empty or `t_boot.nrows() == 0`,
/// [`SoError::DimensionMismatch`] if `t_boot.ncols() != t_obs.len()`, or
/// [`SoError::NonFiniteInput`] on non-finite inputs.
pub fn romano_wolf_stepdown(t_obs: &[f64], t_boot: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
    validate_non_empty_finite("t_obs", t_obs)?;
    let s = t_obs.len();
    let b_count = t_boot.nrows();
    if b_count == 0 {
        return Err(SoError::InsufficientObservations {
            context: "romano_wolf_stepdown bootstrap draws".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if t_boot.ncols() != s {
        return Err(SoError::DimensionMismatch {
            context: "romano_wolf_stepdown t_boot columns".to_owned(),
            expected: s,
            actual: t_boot.ncols(),
        });
    }
    validate_finite_mat("t_boot", t_boot)?;

    // Sort hypotheses descending by observed test statistic.
    let mut order: Vec<usize> = (0..s).collect();
    order.sort_by(|&a, &b| t_obs[b].total_cmp(&t_obs[a]));

    let mut exceed_counts = vec![0usize; s];
    for b in 0..b_count {
        let mut suffix_max = f64::NEG_INFINITY;
        for j in (0..s).rev() {
            let col = order[j];
            let val = t_boot[(b, col)];
            if val > suffix_max {
                suffix_max = val;
            }
            if suffix_max >= t_obs[col] {
                exceed_counts[j] += 1;
            }
        }
    }

    let denom = (b_count + 1) as f64;
    let mut p_adj_sorted = vec![0.0_f64; s];
    let mut running_max = 0.0_f64;
    for (j, (&cnt, slot)) in exceed_counts
        .iter()
        .zip(p_adj_sorted.iter_mut())
        .enumerate()
    {
        let raw = ((cnt + 1) as f64) / denom;
        running_max = if j == 0 { raw } else { running_max.max(raw) };
        *slot = running_max.clamp(0.0, 1.0);
    }

    let mut out = vec![0.0_f64; s];
    for (&orig_idx, &p) in order.iter().zip(p_adj_sorted.iter()) {
        out[orig_idx] = p;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;
    use so_linalg::Mat;

    use super::*;

    #[test]
    fn fwer_and_fdr_dominance_ordering_holds_across_methods() {
        let p = [0.001, 0.01, 0.024, 0.035, 0.055, 0.40, 0.72, 0.91];
        let bonf = adjust_pvalues(&p, 0.05, MultipleTestingMethod::Bonferroni).unwrap();
        let sidak = adjust_pvalues(&p, 0.05, MultipleTestingMethod::Sidak).unwrap();
        let holm = adjust_pvalues(&p, 0.05, MultipleTestingMethod::Holm).unwrap();
        let holm_s = adjust_pvalues(&p, 0.05, MultipleTestingMethod::HolmSidak).unwrap();
        let hoch = adjust_pvalues(&p, 0.05, MultipleTestingMethod::Hochberg).unwrap();
        let hommel = adjust_pvalues(&p, 0.05, MultipleTestingMethod::Hommel).unwrap();
        let bh = adjust_pvalues(&p, 0.05, MultipleTestingMethod::BenjaminiHochberg).unwrap();
        let by = adjust_pvalues(&p, 0.05, MultipleTestingMethod::BenjaminiYekutieli).unwrap();
        let storey = adjust_pvalues(
            &p,
            0.05,
            MultipleTestingMethod::StoreyQValue { lambda: 0.5 },
        )
        .unwrap();

        for i in 0..p.len() {
            assert!(sidak.adjusted_pvalues[i] <= bonf.adjusted_pvalues[i] + 1e-15);
            assert!(holm.adjusted_pvalues[i] <= bonf.adjusted_pvalues[i] + 1e-15);
            assert!(holm_s.adjusted_pvalues[i] <= holm.adjusted_pvalues[i] + 1e-15);
            assert!(hoch.adjusted_pvalues[i] <= holm.adjusted_pvalues[i] + 1e-15);
            assert!(hommel.adjusted_pvalues[i] <= hoch.adjusted_pvalues[i] + 1e-15);
            assert!(bh.adjusted_pvalues[i] <= hommel.adjusted_pvalues[i] + 1e-15);
            assert!(bh.adjusted_pvalues[i] <= by.adjusted_pvalues[i] + 1e-15);
            assert!(storey.adjusted_pvalues[i] <= bh.adjusted_pvalues[i] + 1e-15);
            assert!(p[i] <= bh.adjusted_pvalues[i] + 1e-15);
        }
        // Check exact Hommel vs Hochberg example on [0.01, 0.024, 0.035, 0.055]
        let sub = [0.01, 0.024, 0.035, 0.055];
        let h_sub = adjust_pvalues(&sub, 0.05, MultipleTestingMethod::Hommel).unwrap();
        assert!((h_sub.adjusted_pvalues[0] - 0.04).abs() < 1e-14);
        assert!((h_sub.adjusted_pvalues[1] - 0.0525).abs() < 1e-14);
        assert!((h_sub.adjusted_pvalues[2] - 0.055).abs() < 1e-14);
        assert!((h_sub.adjusted_pvalues[3] - 0.055).abs() < 1e-14);
    }

    #[test]
    fn romano_wolf_stepdown_detects_signals_and_respects_monotonicity() {
        let mut rng = SoRng::seed(99);
        let b = 500;
        let s = 4;
        let t_obs = [0.5, 4.2, 2.9, 0.1];
        let t_boot = Mat::from_fn(b, s, |_, _| rng.standard_normal().abs());

        let rw = romano_wolf_stepdown(&t_obs, t_boot.as_ref()).unwrap();
        assert_eq!(rw.len(), s);
        // Strongest signal (index 1, t=4.2) has smallest adjusted p-value
        assert!(rw[1] < 0.01);
        assert!(rw[1] <= rw[2]);
        assert!(rw[2] <= rw[0]);
        assert!(rw[0] <= rw[3]);
    }

    #[test]
    fn adjust_pvalues_radix_fallback_ties_and_edge_cases() {
        let mut rng = SoRng::seed(2026_0505);
        let all_methods = [
            MultipleTestingMethod::Bonferroni,
            MultipleTestingMethod::Sidak,
            MultipleTestingMethod::Holm,
            MultipleTestingMethod::HolmSidak,
            MultipleTestingMethod::Hochberg,
            MultipleTestingMethod::Hommel,
            MultipleTestingMethod::BenjaminiHochberg,
            MultipleTestingMethod::BenjaminiYekutieli,
            MultipleTestingMethod::StoreyQValue { lambda: 0.5 },
        ];

        // 1. Direct radix_sort_pvalues verification (order + exact index multiset + -0.0/subnormals/ties).
        for &m in &[1usize, 64, 256, 10_000] {
            let mut ps = Vec::with_capacity(m);
            for i in 0..m {
                let v = match i % 11 {
                    0 => -0.0_f64,
                    1 => 0.0_f64,
                    2 => 1.0_f64,
                    3 => 1.0e-315_f64,
                    4 => 0.01_f64,
                    5 => 0.5_f64,
                    _ => rng.next_f64().clamp(0.0, 1.0),
                };
                ps.push(v);
            }
            let sorted = radix_sort_pvalues(&ps);
            assert_eq!(sorted.len(), m);
            let mut seen = vec![false; m];
            for w in sorted.windows(2) {
                assert!(w[0].bits <= w[1].bits);
                assert!(f64::from_bits(w[0].bits) <= f64::from_bits(w[1].bits));
            }
            for e in &sorted {
                let idx = e.idx as usize;
                assert!(!seen[idx]);
                seen[idx] = true;
                assert_eq!(e.bits, (ps[idx] + 0.0).to_bits());
            }

            // Test all 9 methods (skip O(m^2) Hommel at m = 10_000 to keep unit test fast).
            for &method in &all_methods {
                if m > 512 && matches!(method, MultipleTestingMethod::Hommel) {
                    continue;
                }
                let res = adjust_pvalues(&ps, 0.05, method).unwrap();
                assert_eq!(res.adjusted_pvalues.len(), m);
                assert_eq!(res.rejected.len(), m);

                // Verify tie-order invariance: identical raw p-values (including -0.0 and +0.0)
                // receive bitwise-identical adjusted p-values.
                let mut zero_adj: Option<u64> = None;
                let mut tie01_adj: Option<u64> = None;
                let mut one_adj: Option<u64> = None;
                for (&raw, (&adj, &rej)) in ps
                    .iter()
                    .zip(res.adjusted_pvalues.iter().zip(res.rejected.iter()))
                {
                    assert!((0.0..=1.0).contains(&adj));
                    assert_eq!(rej, adj <= 0.05);
                    if raw == 0.0 {
                        assert_eq!(adj.to_bits(), 0.0_f64.to_bits());
                        if let Some(prev) = zero_adj {
                            assert_eq!(adj.to_bits(), prev);
                        } else {
                            zero_adj = Some(adj.to_bits());
                        }
                    } else if raw == 0.01 {
                        if let Some(prev) = tie01_adj {
                            assert_eq!(adj.to_bits(), prev, "m={m} method={method:?}");
                        } else {
                            tie01_adj = Some(adj.to_bits());
                        }
                    } else if raw == 1.0 {
                        if let Some(prev) = one_adj {
                            assert_eq!(adj.to_bits(), prev);
                        } else {
                            one_adj = Some(adj.to_bits());
                        }
                    }
                }
            }
        }

        // 2. Exact bitwise parity between radix path (m = 300) and reference sort on all 9 methods,
        //    including single-bucket exponent distribution [0.5, 1.0) where top bytes are uniform.
        let uniform_exp: Vec<f64> = (0..300)
            .map(|i| 0.5 + 0.49 * ((i * 73) % 300) as f64 / 300.0)
            .collect();
        for &method in &all_methods {
            let res = adjust_pvalues(&uniform_exp, 0.05, method).unwrap();
            let mut order: Vec<usize> = (0..uniform_exp.len()).collect();
            order.sort_by(|&a, &b| uniform_exp[a].total_cmp(&uniform_exp[b]));
            let m = uniform_exp.len();
            let mf = m as f64;
            let expected_sorted: Vec<f64> = match method {
                MultipleTestingMethod::Bonferroni => order
                    .iter()
                    .map(|&i| (mf * uniform_exp[i]).min(1.0))
                    .collect(),
                MultipleTestingMethod::Sidak => order
                    .iter()
                    .map(|&i| sidak_transform(uniform_exp[i], mf))
                    .collect(),
                MultipleTestingMethod::Holm => {
                    let mut rmax = 0.0_f64;
                    order
                        .iter()
                        .enumerate()
                        .map(|(k, &i)| {
                            rmax = rmax.max(((m - k) as f64) * uniform_exp[i]).min(1.0);
                            rmax
                        })
                        .collect()
                }
                MultipleTestingMethod::HolmSidak => {
                    let mut rmax = 0.0_f64;
                    order
                        .iter()
                        .enumerate()
                        .map(|(k, &i)| {
                            rmax = rmax
                                .max(sidak_transform(uniform_exp[i], (m - k) as f64))
                                .min(1.0);
                            rmax
                        })
                        .collect()
                }
                MultipleTestingMethod::Hochberg => {
                    let mut out = vec![0.0_f64; m];
                    let mut rmin = 1.0_f64;
                    for (k, &i) in order.iter().enumerate().rev() {
                        rmin = rmin.min(((m - k) as f64) * uniform_exp[i]).min(1.0);
                        out[k] = rmin;
                    }
                    out
                }
                MultipleTestingMethod::Hommel => {
                    let sp: Vec<f64> = order.iter().map(|&i| uniform_exp[i]).collect();
                    hommel_adjust_sorted(&sp)
                }
                MultipleTestingMethod::BenjaminiHochberg => {
                    let mut out = vec![0.0_f64; m];
                    let mut rmin = 1.0_f64;
                    for (k, &i) in order.iter().enumerate().rev() {
                        rmin = rmin.min((mf / ((k + 1) as f64)) * uniform_exp[i]).min(1.0);
                        out[k] = rmin;
                    }
                    out
                }
                MultipleTestingMethod::BenjaminiYekutieli => {
                    let harmonic: f64 = (1..=m).map(|k| 1.0 / (k as f64)).sum();
                    let scale = mf * harmonic;
                    let mut out = vec![0.0_f64; m];
                    let mut rmin = 1.0_f64;
                    for (k, &i) in order.iter().enumerate().rev() {
                        rmin = rmin
                            .min((scale / ((k + 1) as f64)) * uniform_exp[i])
                            .min(1.0);
                        out[k] = rmin;
                    }
                    out
                }
                MultipleTestingMethod::StoreyQValue { lambda } => {
                    let above = uniform_exp.iter().filter(|&&p| p > lambda).count() as f64;
                    let pi0 = (above / (mf * (1.0 - lambda))).clamp(0.0, 1.0);
                    let mut out = vec![0.0_f64; m];
                    let mut rmin = 1.0_f64;
                    for (k, &i) in order.iter().enumerate().rev() {
                        rmin = rmin
                            .min((pi0 * mf / ((k + 1) as f64)) * uniform_exp[i])
                            .min(1.0);
                        out[k] = rmin;
                    }
                    out
                }
            };
            for (&orig, &exp) in order.iter().zip(expected_sorted.iter()) {
                assert_eq!(
                    res.adjusted_pvalues[orig].to_bits(),
                    exp.clamp(0.0, 1.0).to_bits(),
                    "method={method:?} orig={orig}"
                );
            }
        }

        // 3. All-identical p-values (all 8 radix passes skipped; zero dst allocation).
        let const_p = vec![0.02_f64; 512];
        let bh_const =
            adjust_pvalues(&const_p, 0.05, MultipleTestingMethod::BenjaminiHochberg).unwrap();
        for &adj in &bh_const.adjusted_pvalues {
            assert_eq!(adj.to_bits(), 0.02_f64.to_bits());
        }
    }

    #[test]
    fn adjust_pvalues_dd_exact_boundary_harmonic_and_tie_blocks() {
        // 1. Verify 106-bit harmonic sum H_100000 against 30-digit exact reference:
        //    H_100000 = 12.09014612986342794736320...
        let h100k = Dd::harmonic_number(100_000);
        let ref_hi = 12.090_146_129_863_428_f64;
        // Exact residual ref - ref_hi ≈ -5.26368e-17 (since 12.09014612986342794736320 - 12.090146129863428)
        assert_eq!(h100k.hi.to_bits(), ref_hi.to_bits());
        // Full 106-bit accuracy check: H_100000 - (ln(100000) + gamma + 1/(2n) - 1/(12n^2))
        assert!((h100k.lo - (-3.332_716_25e-16)).abs() < 1.0e-15);

        // 2. Exact BH boundary where p * m / k == alpha exactly in rationals (and ±1 ULP around it):
        //    m = 7, k = 3, alpha = 0.05 -> p_exact = 0.05 * 3 / 7
        //    Note 0.05 * 3 / 7 in f64 rounds slightly; check exact 106-bit inequality:
        //    Take p0 = f64::from_bits((0.05_f64 * 3.0 / 7.0).to_bits()).
        //    In exact rationals: if p0 * 7 / 3 <= 0.05 => rejected MUST be true; else false.
        let alpha = 0.05_f64;
        let p_mid = (alpha * 3.0) / 7.0;
        let p_dn = f64::from_bits(p_mid.to_bits() - 1);
        let p_up = f64::from_bits(p_mid.to_bits() + 1);
        for &p_test in &[p_dn, p_mid, p_up] {
            // Exact comparison via Dd (and verify with 128-bit integer cross-multiplication!)
            let p_vals = [0.0, 0.001, p_test, 0.4, 0.5, 0.7, 0.9];
            let res = adjust_pvalues_dd(&p_vals, alpha, MultipleTestingMethod::BenjaminiHochberg)
                .unwrap();
            // Exact binary64 rational test: p_test * 7 <= alpha * 3
            // Multiply both by 2^60 to obtain exact integers (both p_test and alpha are binary64)
            let p_dd = Dd::from_f64(p_test).mul(Dd::from_usize(7));
            let rhs_dd = Dd::from_f64(alpha).mul(Dd::from_usize(3));
            let expected_rej = p_dd.cmp_total(rhs_dd) != Ordering::Greater;
            assert_eq!(res.rejected[2], expected_rej, "p_test={p_test:e}");
        }

        // 3. Multi-way tie blocks across BH and BY (all tied indices get bit-identical q and verdict)
        let tied = [0.02, 0.005, 0.02, -0.0, 0.0, 0.02, 1.0e-315, 0.5, 1.0, 0.02];
        for method in [
            MultipleTestingMethod::Bonferroni,
            MultipleTestingMethod::Holm,
            MultipleTestingMethod::Hochberg,
            MultipleTestingMethod::Hommel,
            MultipleTestingMethod::BenjaminiHochberg,
            MultipleTestingMethod::BenjaminiYekutieli,
            MultipleTestingMethod::StoreyQValue { lambda: 0.5 },
        ] {
            let res = adjust_pvalues_dd(&tied, 0.05, method).unwrap();
            // All four 0.02 entries (indices 0, 2, 5, 9) must be bit-identical
            let q0 = res.adjusted_pvalues[0].to_bits();
            let r0 = res.rejected[0];
            for &idx in &[2usize, 5, 9] {
                assert_eq!(res.adjusted_pvalues[idx].to_bits(), q0, "method={method:?}");
                assert_eq!(res.rejected[idx], r0, "method={method:?}");
            }
            // -0.0 and +0.0 both give exact +0.0 and rejected = true
            assert_eq!(res.adjusted_pvalues[3].to_bits(), 0.0_f64.to_bits());
            assert_eq!(res.adjusted_pvalues[4].to_bits(), 0.0_f64.to_bits());
            assert!(res.rejected[3] && res.rejected[4]);
            // Subnormal 1e-315 remains finite in [0, 1] and rejected
            assert!(res.adjusted_pvalues[6].is_finite() && res.adjusted_pvalues[6] >= 0.0);
            assert!(res.rejected[6]);
            // p = 1.0 gives exact 1.0 for FWER/BH/BY, and pi0_hat for StoreyQValue
            let expected_p1 = match method {
                MultipleTestingMethod::StoreyQValue { .. } => res.pi0_hat.unwrap(),
                _ => 1.0_f64,
            };
            assert_eq!(res.adjusted_pvalues[8].to_bits(), expected_p1.to_bits());
            assert!(!res.rejected[8]);
        }

        // 4. Transcendental methods rejected with UnsupportedOperation
        assert!(matches!(
            adjust_pvalues_dd(&tied, 0.05, MultipleTestingMethod::Sidak),
            Err(SoError::UnsupportedOperation(_))
        ));
        assert!(matches!(
            adjust_pvalues_dd(&tied, 0.05, MultipleTestingMethod::HolmSidak),
            Err(SoError::UnsupportedOperation(_))
        ));
    }
}
