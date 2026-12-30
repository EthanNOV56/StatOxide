//! Joint Bayesian posterior pairing identity ([`PosteriorDrawPlan`]), composable 2D
//! `(n_chains, n_draws)` posterior quantities ([`PosteriorEstimate`]), and single-source-of-truth
//! 1D chain-matrix convergence/interval diagnostics (Vehtari et al. 2021 split rank-normalized
//! $\hat{R}$, FFT Bulk/Tail ESS, MCSE, ETI, and Chen–Shao shortest contiguous HDI).
//!
//! Shared directly by `so-bayes` (`InferenceData` & `diagnostics`) so zero chain-diagnostic math
//! is duplicated across crates while enforcing nominal `Arc::ptr_eq` pairing discipline.

use std::cell::RefCell;
use std::f64::consts::PI;
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, validate_finite_slice, validate_non_empty};
use so_linalg::accurate_mean;
use so_special::erf::norm_ppf_slice;
use so_special::{NeumaierSum, norm_ppf};

use crate::evidence::EvidenceReport;
use crate::reduce::exact_pow2_scale;
use crate::resample::{centered_unit_scale, quantile_r7_sorted};

const MAX_POSTERIOR_LABEL_BYTES: usize = 128;

fn format_bounded_label(raw: String) -> Arc<str> {
    if raw.len() <= MAX_POSTERIOR_LABEL_BYTES {
        return Arc::from(raw);
    }
    let mut end = MAX_POSTERIOR_LABEL_BYTES.saturating_sub(3);
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    let mut truncated = String::with_capacity(end + 3);
    truncated.push_str(&raw[..end]);
    truncated.push_str("...");
    Arc::from(truncated)
}

#[derive(Debug)]
struct PosteriorPlanInner {
    n_chains: usize,
    n_draws: usize,
    n_warmup: usize,
    thin: usize,
    seed: Option<u64>,
    sampler_name: Arc<str>,
    total_divergences: usize,
}

/// Nominal identity and chain geometry of a single joint MCMC / posterior sampling run.
///
/// Cloning is $O(1)$ and preserves nominal plan identity (`Arc::ptr_eq`). Two separately
/// constructed plans—even with identical `(n_chains, n_draws, n_warmup, seed)`—are distinct
/// and cannot be paired in [`PosteriorEstimate`] arithmetic.
#[derive(Clone)]
pub struct PosteriorDrawPlan {
    inner: Arc<PosteriorPlanInner>,
}

impl fmt::Debug for PosteriorDrawPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PosteriorDrawPlan")
            .field("n_chains", &self.inner.n_chains)
            .field("n_draws", &self.inner.n_draws)
            .field("n_warmup", &self.inner.n_warmup)
            .field("thin", &self.inner.thin)
            .field("seed", &self.inner.seed)
            .field("sampler_name", &self.inner.sampler_name)
            .field("total_divergences", &self.inner.total_divergences)
            .finish()
    }
}

impl PosteriorDrawPlan {
    /// Construct a fresh nominal [`PosteriorDrawPlan`] for a rectangular `(n_chains, n_draws)`
    /// joint posterior sample.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `n_chains == 0` or `n_draws == 0`,
    /// [`SoError::InvalidInput`] if `thin == 0`, or [`SoError::NumericalInstability`] if
    /// `n_chains * n_draws` overflows `usize`.
    pub fn new(
        n_chains: usize,
        n_draws: usize,
        n_warmup: usize,
        thin: usize,
        seed: Option<u64>,
        sampler_name: impl Into<String>,
        total_divergences: usize,
    ) -> SoResult<Self> {
        if n_chains == 0 {
            return Err(SoError::InsufficientObservations {
                context: "PosteriorDrawPlan::new n_chains".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if n_draws == 0 {
            return Err(SoError::InsufficientObservations {
                context: "PosteriorDrawPlan::new n_draws".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if thin == 0 {
            return Err(SoError::InvalidInput(
                "PosteriorDrawPlan::new thin must be >= 1".to_owned(),
            ));
        }
        let _ = n_chains.checked_mul(n_draws).ok_or_else(|| {
            SoError::NumericalInstability("PosteriorDrawPlan total_draws overflow".to_owned())
        })?;
        let raw_name = sampler_name.into();
        let name: Arc<str> = if raw_name.trim().is_empty() {
            Arc::from("unknown")
        } else {
            Arc::from(raw_name)
        };
        Ok(Self {
            inner: Arc::new(PosteriorPlanInner {
                n_chains,
                n_draws,
                n_warmup,
                thin,
                seed,
                sampler_name: name,
                total_divergences,
            }),
        })
    }

    /// Return `true` iff `self` and `other` originate from the exact same nominal plan instance
    /// (`Arc::ptr_eq`).
    #[inline]
    #[must_use]
    pub fn is_same_plan(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Number of parallel chains $C \ge 1$.
    #[inline]
    #[must_use]
    pub fn n_chains(&self) -> usize {
        self.inner.n_chains
    }

    /// Number of retained post-warmup draws per chain $D \ge 1$.
    #[inline]
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.inner.n_draws
    }

    /// Total pooled draws $S = C \cdot D$.
    #[inline]
    #[must_use]
    pub fn total_draws(&self) -> usize {
        self.inner.n_chains * self.inner.n_draws
    }

    /// Number of discarded warmup / adaptation iterations per chain.
    #[inline]
    #[must_use]
    pub fn n_warmup(&self) -> usize {
        self.inner.n_warmup
    }

    /// Thinning stride (`>= 1`, default `1`).
    #[inline]
    #[must_use]
    pub fn thin(&self) -> usize {
        self.inner.thin
    }

    /// Optional deterministic seed recorded by the originating sampler.
    #[inline]
    #[must_use]
    pub fn seed(&self) -> Option<u64> {
        self.inner.seed
    }

    /// Sampler identifier (e.g., `"nuts"`, `"hmc"`, `"slice"`, `"metropolis"`, `"smc"`, `"advi"`).
    #[inline]
    #[must_use]
    pub fn sampler_name(&self) -> &str {
        &self.inner.sampler_name
    }

    /// Total post-warmup divergent transitions recorded across all chains.
    #[inline]
    #[must_use]
    pub fn total_divergences(&self) -> usize {
        self.inner.total_divergences
    }
}

/// Statistical regularity status of a [`PosteriorEstimate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PosteriorStatus {
    /// Non-degenerate finite posterior draws with valid credible intervals.
    Ok,
    /// All $C \cdot D$ draws are identical (`min == max`); intervals withheld (`Ok(None)`).
    Degenerate,
    /// A ratio denominator's posterior draws straddled zero (`min < 0.0 < max`), inducing
    /// Cauchy-like heavy tails with undefined posterior expectation/variance; credible
    /// intervals and MCSE are withheld (`Ok(None)`).
    UnstableDenominator,
}

/// Credible interval construction rule for [`PosteriorEstimate::credible_interval`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PosteriorIntervalKind {
    /// Equal-Tailed Credible Interval $[Q_{\alpha/2}, Q_{1 - \alpha/2}]$ (`R7` linear quantile).
    EqualTailed,
    /// Shortest contiguous Chen–Shao (1999) Highest Posterior Density Interval (`ArviZ::hdi`).
    ShortestHpd,
}

// =============================================================================
// Single-Source-of-Truth 1D Chain-Matrix Diagnostics (Shared with `so-bayes`)
// =============================================================================

fn flatten_chains_checked(
    chains: &[Vec<f64>],
    min_draws: usize,
) -> SoResult<(Vec<f64>, usize, usize)> {
    if chains.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "MCMC chains".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let n_draws = chains[0].len();
    if n_draws < min_draws {
        return Err(SoError::InsufficientObservations {
            context: "draws per MCMC chain".to_owned(),
            required: min_draws,
            actual: n_draws,
        });
    }
    let n_chains = chains.len();
    let total = n_chains.checked_mul(n_draws).ok_or_else(|| {
        SoError::NumericalInstability("MCMC chain draw count overflow".to_owned())
    })?;
    let mut flat = Vec::with_capacity(total);
    for (c, ch) in chains.iter().enumerate() {
        if ch.len() != n_draws {
            return Err(SoError::DimensionMismatch {
                context: format!("MCMC chain {c} length"),
                expected: n_draws,
                actual: ch.len(),
            });
        }
        validate_finite_slice(&format!("chain[{c}]"), ch)?;
        flat.extend_from_slice(ch);
    }
    Ok((flat, n_chains, n_draws))
}

fn validate_matrix_shape(
    draws: &[f64],
    n_chains: usize,
    n_draws: usize,
    min_draws: usize,
) -> SoResult<()> {
    if n_chains == 0 {
        return Err(SoError::InsufficientObservations {
            context: "MCMC chains".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if n_draws < min_draws {
        return Err(SoError::InsufficientObservations {
            context: "draws per MCMC chain".to_owned(),
            required: min_draws,
            actual: n_draws,
        });
    }
    let expected = n_chains.checked_mul(n_draws).ok_or_else(|| {
        SoError::NumericalInstability("MCMC chain draw count overflow".to_owned())
    })?;
    if draws.len() != expected {
        return Err(SoError::DimensionMismatch {
            context: "posterior draw matrix".to_owned(),
            expected,
            actual: draws.len(),
        });
    }
    validate_finite_slice("draws", draws)?;
    Ok(())
}

/// Largest exact power of two (`2^1022`) whose binary64 reciprocal (`2^-1022 == f64::MIN_POSITIVE`)
/// remains a normal IEEE-754 float, guaranteeing bit-exact `x * (1.0 / pow2) == x / pow2`.
const MAX_EXACT_INV_POW2: f64 = f64::from_bits(0x7FD0_0000_0000_0000);

/// Upper cap on per-thread cached workspace size so one-off huge inputs do not retain large
/// buffers across subsequent smaller calls.
const MAX_CACHED_TOTAL: usize = 131_072;
const MAX_CACHED_FFT_K: usize = 65_536;

/// Order-preserving bijection from any finite `f64` to `u64`, canonicalizing `-0.0` to `+0.0`
/// so IEEE-754 equality (`a == b`) matches key equality (`key(a) == key(b)`).
#[inline(always)]
fn f64_to_sortable_u64(x: f64) -> u64 {
    let bits = (x + 0.0).to_bits();
    let mask = ((bits as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
    bits ^ mask
}

/// Fetch element `idx` from the implicit `(2 * n_chains, n_draws / 2)` split-chain matrix
/// without materializing a split copy (for even `n_draws`, identical to `draws[idx]`).
#[inline(always)]
fn split_val_at(draws: &[f64], half: usize, n_draws: usize, is_even: bool, idx: usize) -> f64 {
    if is_even {
        draws[idx]
    } else {
        let hc = idx / half;
        let off = idx - hc * half;
        let c = hc >> 1;
        let start = if (hc & 1) == 0 { 0 } else { n_draws - half };
        draws[c * n_draws + start + off]
    }
}

/// Precomputed Structure-of-Arrays (SoA) radix-4 / radix-2 power-of-two FFT plan of length `k`,
/// used to evaluate length-`2*k` real-signal autocovariance via a half-size complex FFT.
struct SoaFftPlan {
    k: usize,
    bitrev_pairs: Vec<(u32, u32)>,
    w1_re: Vec<f64>,
    w1_im: Vec<f64>,
    w2_re: Vec<f64>,
    w2_im: Vec<f64>,
    w3_re: Vec<f64>,
    w3_im: Vec<f64>,
    rtw_re: Vec<f64>,
    rtw_im: Vec<f64>,
}

impl SoaFftPlan {
    fn new(k: usize) -> Self {
        let mut bitrev_pairs = Vec::new();
        let mut j = 0usize;
        for i in 1..k {
            let mut bit = k >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                bitrev_pairs.push((i as u32, j as u32));
            }
        }

        let log2_k = k.trailing_zeros() as usize;
        let mut w1_re = Vec::new();
        let mut w1_im = Vec::new();
        let mut w2_re = Vec::new();
        let mut w2_im = Vec::new();
        let mut w3_re = Vec::new();
        let mut w3_im = Vec::new();
        let mut len = if (log2_k & 1) == 1 { 8usize } else { 16usize };
        while len <= k {
            let q = len >> 2;
            let step = -(2.0 * PI) / (len as f64);
            for idx in 0..q {
                let a1 = step * (idx as f64);
                let (s1, c1) = a1.sin_cos();
                let (s2, c2) = (2.0 * a1).sin_cos();
                let (s3, c3) = (3.0 * a1).sin_cos();
                w1_re.push(c1);
                w1_im.push(s1);
                w2_re.push(c2);
                w2_im.push(s2);
                w3_re.push(c3);
                w3_im.push(s3);
            }
            len <<= 2;
        }

        let m = k * 2;
        let half_k = k >> 1;
        let r_step = -(2.0 * PI) / (m as f64);
        let mut rtw_re = Vec::with_capacity(half_k);
        let mut rtw_im = Vec::with_capacity(half_k);
        for idx in 0..half_k {
            let (s, c) = (r_step * (idx as f64)).sin_cos();
            rtw_re.push(c);
            rtw_im.push(s);
        }

        Self {
            k,
            bitrev_pairs,
            w1_re,
            w1_im,
            w2_re,
            w2_im,
            w3_re,
            w3_im,
            rtw_re,
            rtw_im,
        }
    }

    fn fft_forward_in_place(&self, re: &mut [f64], im: &mut [f64]) {
        let k = self.k;
        for &(i, j) in &self.bitrev_pairs {
            re.swap(i as usize, j as usize);
            im.swap(i as usize, j as usize);
        }

        let log2_k = k.trailing_zeros() as usize;
        let mut len: usize;
        if (log2_k & 1) == 1 {
            for (rc, ic) in re
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(im.as_chunks_mut::<2>().0.iter_mut())
            {
                let (ar, br) = (rc[0], rc[1]);
                let (ai, bi) = (ic[0], ic[1]);
                rc[0] = ar + br;
                rc[1] = ar - br;
                ic[0] = ai + bi;
                ic[1] = ai - bi;
            }
            len = 8;
        } else {
            for (rc, ic) in re
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(im.as_chunks_mut::<4>().0.iter_mut())
            {
                let (a0r, a1r, a2r, a3r) = (rc[0], rc[1], rc[2], rc[3]);
                let (a0i, a1i, a2i, a3i) = (ic[0], ic[1], ic[2], ic[3]);
                let u0r = a0r + a1r;
                let u0i = a0i + a1i;
                let u1r = a0r - a1r;
                let u1i = a0i - a1i;
                let u2r = a2r + a3r;
                let u2i = a2i + a3i;
                let u3r = a2r - a3r;
                let u3i = a2i - a3i;
                rc[0] = u0r + u2r;
                ic[0] = u0i + u2i;
                rc[2] = u0r - u2r;
                ic[2] = u0i - u2i;
                rc[1] = u1r + u3i;
                ic[1] = u1i - u3r;
                rc[3] = u1r - u3i;
                ic[3] = u1i + u3r;
            }
            len = 16;
        }

        let mut tw_off = 0usize;
        while len <= k {
            let q = len >> 2;
            let w1r = &self.w1_re[tw_off..tw_off + q];
            let w1i = &self.w1_im[tw_off..tw_off + q];
            let w2r = &self.w2_re[tw_off..tw_off + q];
            let w2i = &self.w2_im[tw_off..tw_off + q];
            let w3r = &self.w3_re[tw_off..tw_off + q];
            let w3i = &self.w3_im[tw_off..tw_off + q];
            tw_off += q;
            for (rc, ic) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (r01, r23) = rc.split_at_mut(2 * q);
                let (r0, r1) = r01.split_at_mut(q);
                let (r2, r3) = r23.split_at_mut(q);
                let (i01, i23) = ic.split_at_mut(2 * q);
                let (i0, i1) = i01.split_at_mut(q);
                let (i2, i3) = i23.split_at_mut(q);
                for j in 0..q {
                    let a0r = r0[j];
                    let a0i = i0[j];
                    let a1r = r1[j];
                    let a1i = i1[j];
                    let a2r = r2[j];
                    let a2i = i2[j];
                    let a3r = r3[j];
                    let a3i = i3[j];

                    let x1r = a1r * w2r[j] - a1i * w2i[j];
                    let x1i = a1r * w2i[j] + a1i * w2r[j];
                    let x2r = a2r * w1r[j] - a2i * w1i[j];
                    let x2i = a2r * w1i[j] + a2i * w1r[j];
                    let x3r = a3r * w3r[j] - a3i * w3i[j];
                    let x3i = a3r * w3i[j] + a3i * w3r[j];

                    let u0r = a0r + x1r;
                    let u0i = a0i + x1i;
                    let u1r = a0r - x1r;
                    let u1i = a0i - x1i;
                    let u2r = x2r + x3r;
                    let u2i = x2i + x3i;
                    let u3r = x2r - x3r;
                    let u3i = x2i - x3i;

                    r0[j] = u0r + u2r;
                    i0[j] = u0i + u2i;
                    r2[j] = u0r - u2r;
                    i2[j] = u0i - u2i;
                    r1[j] = u1r + u3i;
                    i1[j] = u1i - u3r;
                    r3[j] = u1r - u3i;
                    i3[j] = u1i + u3r;
                }
            }
            len <<= 2;
        }
    }
}

/// Reusable FFT buffers & cached plan for multi-chain summed real autocovariance.
struct FftWorkspace {
    plan: SoaFftPlan,
    re: Vec<f64>,
    im: Vec<f64>,
    power: Vec<f64>,
    means: Vec<f64>,
}

impl FftWorkspace {
    fn new() -> Self {
        Self {
            plan: SoaFftPlan::new(2),
            re: Vec::new(),
            im: Vec::new(),
            power: Vec::new(),
            means: Vec::new(),
        }
    }

    fn ensure_k(&mut self, k: usize) {
        if self.plan.k != k {
            self.plan = SoaFftPlan::new(k);
        }
        if self.re.len() < k {
            self.re.resize(k, 0.0);
            self.im.resize(k, 0.0);
        }
        if self.power.len() < k + 1 {
            self.power.resize(k + 1, 0.0);
        }
    }

    /// Pack one centered split chain `ch - mean` into the half-size complex FFT buffer,
    /// run one length-`k_fft` forward FFT, accumulate its real power spectrum into
    /// `self.power[0..=k_fft]`, and return the exact sum of squared deviations $\sum (x_t - \bar{x})^2$.
    fn accumulate_chain_power(&mut self, ch: &[f64], mean: f64, k_fft: usize) -> f64 {
        let n = ch.len();
        let half_n = n >> 1;
        let odd_n = (n & 1) == 1;
        let half_k = k_fft >> 1;

        let re = &mut self.re[..k_fft];
        let im = &mut self.im[..k_fft];
        let mut ssq0 = 0.0_f64;
        let mut ssq1 = 0.0_f64;
        for t in 0..half_n {
            let d0 = ch[2 * t] - mean;
            let d1 = ch[2 * t + 1] - mean;
            ssq0 += d0 * d0;
            ssq1 += d1 * d1;
            re[t] = d0;
            im[t] = d1;
        }
        let mut fill_start = half_n;
        if odd_n {
            let d = ch[n - 1] - mean;
            ssq0 += d * d;
            re[half_n] = d;
            im[half_n] = 0.0;
            fill_start = half_n + 1;
        }
        re[fill_start..k_fft].fill(0.0);
        im[fill_start..k_fft].fill(0.0);

        self.plan.fft_forward_in_place(re, im);

        let p = &mut self.power[..k_fft + 1];
        let x0 = re[0] + im[0];
        let xk = re[0] - im[0];
        p[0] += x0 * x0;
        p[k_fft] += xk * xk;
        p[half_k] += re[half_k] * re[half_k] + im[half_k] * im[half_k];

        let rtw_re = &self.plan.rtw_re;
        let rtw_im = &self.plan.rtw_im;
        for j in 1..half_k {
            let ur = re[j];
            let ui = im[j];
            let vr = re[k_fft - j];
            let vi = im[k_fft - j];
            let wr = rtw_re[j];
            let wi = rtw_im[j];
            let er = 0.5 * (ur + vr);
            let ei = 0.5 * (ui - vi);
            let or = 0.5 * (ui + vi);
            let oi = 0.5 * (vr - ur);
            let tr = or * wr - oi * wi;
            let ti = or * wi + oi * wr;
            let x1r = er + tr;
            let x1i = ei + ti;
            let x2r = er - tr;
            let x2i = ei - ti;
            p[j] += x1r * x1r + x1i * x1i;
            p[k_fft - j] += x2r * x2r + x2i * x2i;
        }

        ssq0 + ssq1
    }

    /// Invert the accumulated real-even power spectrum `self.power[0..=k_fft]` in one single
    /// half-size complex FFT and evaluate Geyer's initial positive + initial monotone sequence
    /// ESS (Vehtari et al. 2021 Eq. 10–11).
    fn finalize_ess(&mut self, m: usize, n: usize, w: f64, k_fft: usize) -> f64 {
        let mf = m as f64;
        let nf = n as f64;
        let total = (m * n) as f64;

        let grand_mean = accurate_mean(&self.means).unwrap_or(0.0);
        let mut b_acc = NeumaierSum::new();
        for &cm in &self.means {
            let d = cm - grand_mean;
            b_acc.add(d * d);
        }
        let b = (nf / (mf - 1.0)) * b_acc.sum();

        let var_plus = ((nf - 1.0) / nf) * w + (1.0 / nf) * b;
        if var_plus <= 0.0 || !var_plus.is_finite() {
            return total;
        }
        if w == 0.0 {
            return if b == 0.0 { total } else { 1.0 };
        }

        // Single inverse real-even FFT of `self.power[0..=k_fft]` via conjugate forward FFT:
        // yields lag 2*k in `self.re[k] / k_fft` and lag 2*k + 1 in `-self.im[k] / k_fft`.
        let half_k = k_fft >> 1;
        {
            let p = &self.power[..k_fft + 1];
            let re = &mut self.re[..k_fft];
            let im = &mut self.im[..k_fft];
            let rtw_re = &self.plan.rtw_re;
            let rtw_im = &self.plan.rtw_im;
            re[0] = 0.5 * (p[0] + p[k_fft]);
            im[0] = -0.5 * (p[0] - p[k_fft]);
            re[half_k] = p[half_k];
            im[half_k] = 0.0;
            for j in 1..half_k {
                let pk = p[j];
                let pnk = p[k_fft - j];
                let s = 0.5 * (pk + pnk);
                let d = 0.5 * (pk - pnk);
                let dw_im = d * rtw_im[j];
                let neg_dw_re = -d * rtw_re[j];
                re[j] = s + dw_im;
                im[j] = neg_dw_re;
                re[k_fft - j] = s - dw_im;
                im[k_fft - j] = neg_dw_re;
            }
            self.plan.fft_forward_in_place(re, im);
        }

        let inv_scale = 1.0 / ((k_fft as f64) * mf * (nf - 1.0));
        let inv_var_plus = 1.0 / var_plus;
        let re = &self.re[..k_fft];
        let im = &self.im[..k_fft];
        let max_pairs = n / 2;

        let mut sum_p = NeumaierSum::new();
        let mut has_pair = false;
        let mut min_p = f64::INFINITY;
        for k in 0..max_pairs {
            let ac_even = re[k] * inv_scale;
            let ac_odd = -im[k] * inv_scale;
            let p_k = (1.0 - (w - ac_even) * inv_var_plus) + (1.0 - (w - ac_odd) * inv_var_plus);
            if !p_k.is_finite() || p_k <= 0.0 {
                break;
            }
            if !has_pair {
                min_p = p_k;
                has_pair = true;
            } else if p_k < min_p {
                min_p = p_k;
            }
            sum_p.add(min_p);
        }

        if !has_pair {
            return total;
        }

        let tau_raw = -1.0 + 2.0 * sum_p.sum();
        let min_tau = 1.0 / total.log10().max(1.0);
        let tau = tau_raw.max(min_tau);
        (total / tau).clamp(1.0, total * total.log10().max(1.0))
    }
}

/// Thread-local reusable workspace caching Blom normal scores, radix sort scratch, and FFT plans.
struct PosteriorWorkspace {
    blom_len: usize,
    blom: Vec<f64>,
    radix_a: Vec<u64>,
    radix_b: Vec<u64>,
    small_sort: Vec<(u64, usize)>,
    sub_sort: Vec<(u64, u32)>,
    ranked: Vec<f64>,
    split_buf: Vec<f64>,
    ch_norm: Vec<f64>,
    fft: FftWorkspace,
}

impl PosteriorWorkspace {
    fn new() -> Self {
        Self {
            blom_len: 0,
            blom: Vec::new(),
            radix_a: Vec::new(),
            radix_b: Vec::new(),
            small_sort: Vec::new(),
            sub_sort: Vec::new(),
            ranked: Vec::new(),
            split_buf: Vec::new(),
            ch_norm: Vec::new(),
            fft: FftWorkspace::new(),
        }
    }

    /// Populate cached exact antisymmetric Blom normal scores
    /// $z_r = \Phi^{-1}\bigl(\frac{r + 1 - 3/8}{S + 1/4}\bigr)$ using `norm_ppf_slice`.
    fn ensure_blom(&mut self, total: usize) {
        if self.blom_len == total {
            return;
        }
        self.blom.resize(total, 0.0);
        let half = total / 2;
        if half > 0 {
            if self.ranked.len() < half {
                self.ranked.resize(half, 0.0);
            }
            let denom = (total as f64) + 0.25;
            for (r, slot) in self.ranked[..half].iter_mut().enumerate() {
                *slot = (((r + 1) as f64 - 0.375) / denom).clamp(1e-15, 1.0 - 1e-15);
            }
            norm_ppf_slice(&self.ranked[..half], &mut self.blom[..half]);
            for r in 0..half {
                self.blom[total - 1 - r] = -self.blom[r];
            }
        }
        if (total & 1) == 1 {
            self.blom[half] = 0.0;
        }
        self.blom_len = total;
    }

    /// Copy odd-length chains into `self.split_buf` as a contiguous `(2 * n_chains, n_draws / 2)`
    /// row-major buffer (dropping the middle draw of each chain).
    fn fill_split_odd(&mut self, draws: &[f64], n_chains: usize, n_draws: usize) {
        let half = n_draws / 2;
        let second_start = n_draws - half;
        let total = n_chains * 2 * half;
        self.split_buf.clear();
        self.split_buf.reserve(total);
        for c in 0..n_chains {
            let base = c * n_draws;
            self.split_buf.extend_from_slice(&draws[base..base + half]);
            self.split_buf
                .extend_from_slice(&draws[base + second_start..base + n_draws]);
        }
    }

    /// Blom rank-normal transformation $z_i = \Phi^{-1}\bigl(\frac{r_i - 3/8}{S + 1/4}\bigr)$
    /// using 1-based average ranks for ties directly from `(draws, n_chains, n_draws)` into
    /// `self.ranked[..2 * n_chains * (n_draws / 2)]`.
    ///
    /// Returns `true` if every split draw is identical (short-circuiting all-constant chains).
    fn rank_normalize_split(&mut self, draws: &[f64], n_chains: usize, n_draws: usize) -> bool {
        let half = n_draws / 2;
        let second_start = n_draws - half;
        let is_even = (n_draws & 1) == 0;
        let total = n_chains * 2 * half;

        let (min_v, max_v) = if is_even {
            let mut lo = draws[0];
            let mut hi = draws[0];
            for &v in &draws[..total] {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            (lo, hi)
        } else {
            let mut lo = draws[0];
            let mut hi = draws[0];
            for c in 0..n_chains {
                let base = c * n_draws;
                for &v in &draws[base..base + half] {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
                for &v in &draws[base + second_start..base + n_draws] {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
            }
            (lo, hi)
        };

        let min_k = f64_to_sortable_u64(min_v);
        let max_k = f64_to_sortable_u64(max_v);
        let range_xor = min_k ^ max_k;
        if range_xor == 0 {
            return true;
        }

        self.ensure_blom(total);
        if self.ranked.len() < total {
            self.ranked.resize(total, 0.0);
        }
        let denom = (total as f64) + 0.25;

        if total < 256 || total > u32::MAX as usize {
            self.small_sort.clear();
            self.small_sort.reserve(total);
            if is_even {
                for (i, &v) in draws[..total].iter().enumerate() {
                    self.small_sort.push((f64_to_sortable_u64(v), i));
                }
            } else {
                let mut idx = 0usize;
                for c in 0..n_chains {
                    let base = c * n_draws;
                    for &v in &draws[base..base + half] {
                        self.small_sort.push((f64_to_sortable_u64(v), idx));
                        idx += 1;
                    }
                    for &v in &draws[base + second_start..base + n_draws] {
                        self.small_sort.push((f64_to_sortable_u64(v), idx));
                        idx += 1;
                    }
                }
            }
            self.small_sort.sort_unstable_by_key(|e| e.0);
            let blom = &self.blom[..total];
            let ranked = &mut self.ranked[..total];
            let mut i = 0usize;
            while i < total {
                let ki = self.small_sort[i].0;
                if i + 1 == total || self.small_sort[i + 1].0 != ki {
                    ranked[self.small_sort[i].1] = blom[i];
                    i += 1;
                } else {
                    let mut j = i + 2;
                    while j < total && self.small_sort[j].0 == ki {
                        j += 1;
                    }
                    let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
                    let p = ((avg_rank - 0.375) / denom).clamp(1e-15, 1.0 - 1e-15);
                    let z = norm_ppf(p);
                    for &(_, idx) in &self.small_sort[i..j] {
                        ranked[idx] = z;
                    }
                    i = j;
                }
            }
            return false;
        }

        // 3x9-bit (27-bit) top-differing-prefix LSD radix sort over packed `(prefix << 32) | idx`,
        // followed by exact 64-bit collision & tie resolution.
        const PREFIX_MASK: u64 = (1u64 << 27) - 1;
        let hi_bit = 64 - range_xor.leading_zeros() as usize;
        let base_shift = hi_bit.saturating_sub(27);

        let mut counts = [[0u32; 512]; 3];
        if self.radix_a.len() < total {
            self.radix_a.resize(total, 0);
            self.radix_b.resize(total, 0);
        }
        let radix_a = &mut self.radix_a[..total];
        if is_even {
            for (i, (&v, slot)) in draws[..total].iter().zip(radix_a.iter_mut()).enumerate() {
                let key = f64_to_sortable_u64(v);
                let pref = ((key >> base_shift) & PREFIX_MASK) as u32;
                *slot = ((pref as u64) << 32) | (i as u64);
                counts[0][(pref & 0x1FF) as usize] += 1;
                counts[1][((pref >> 9) & 0x1FF) as usize] += 1;
                counts[2][((pref >> 18) & 0x1FF) as usize] += 1;
            }
        } else {
            let mut idx = 0usize;
            for c in 0..n_chains {
                let base = c * n_draws;
                for &v in &draws[base..base + half] {
                    let key = f64_to_sortable_u64(v);
                    let pref = ((key >> base_shift) & PREFIX_MASK) as u32;
                    radix_a[idx] = ((pref as u64) << 32) | (idx as u64);
                    counts[0][(pref & 0x1FF) as usize] += 1;
                    counts[1][((pref >> 9) & 0x1FF) as usize] += 1;
                    counts[2][((pref >> 18) & 0x1FF) as usize] += 1;
                    idx += 1;
                }
                for &v in &draws[base + second_start..base + n_draws] {
                    let key = f64_to_sortable_u64(v);
                    let pref = ((key >> base_shift) & PREFIX_MASK) as u32;
                    radix_a[idx] = ((pref as u64) << 32) | (idx as u64);
                    counts[0][(pref & 0x1FF) as usize] += 1;
                    counts[1][((pref >> 9) & 0x1FF) as usize] += 1;
                    counts[2][((pref >> 18) & 0x1FF) as usize] += 1;
                    idx += 1;
                }
            }
        }

        let mut in_b = false;
        let total_u32 = total as u32;
        for (pass, hist) in counts.iter_mut().enumerate() {
            let mut skip = false;
            let mut acc = 0u32;
            for slot in hist.iter_mut() {
                let c = *slot;
                if c == total_u32 {
                    skip = true;
                    break;
                }
                *slot = acc;
                acc += c;
            }
            if skip {
                continue;
            }
            let shift = 32 + pass * 9;
            let (src, dst) = if !in_b {
                (&self.radix_a[..total], &mut self.radix_b[..total])
            } else {
                (&self.radix_b[..total], &mut self.radix_a[..total])
            };
            for &e in src {
                let b = ((e >> shift) & 0x1FF) as usize;
                let pos = hist[b] as usize;
                hist[b] = (pos + 1) as u32;
                dst[pos] = e;
            }
            in_b = !in_b;
        }

        let sorted: &[u64] = if in_b {
            &self.radix_b[..total]
        } else {
            &self.radix_a[..total]
        };
        let blom = &self.blom[..total];
        let ranked = &mut self.ranked[..total];
        let sub_sort = &mut self.sub_sort;

        let mut i = 0usize;
        while i < total {
            let ei = sorted[i];
            let pi = (ei >> 32) as u32;
            if i + 1 == total || ((sorted[i + 1] >> 32) as u32) != pi {
                ranked[(ei & 0xFFFF_FFFF) as usize] = blom[i];
                i += 1;
            } else {
                let mut j = i + 2;
                while j < total && ((sorted[j] >> 32) as u32) == pi {
                    j += 1;
                }
                if base_shift == 0 {
                    let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
                    let p = ((avg_rank - 0.375) / denom).clamp(1e-15, 1.0 - 1e-15);
                    let z = norm_ppf(p);
                    for &e in &sorted[i..j] {
                        ranked[(e & 0xFFFF_FFFF) as usize] = z;
                    }
                } else if j - i == 2 {
                    let idx0 = (ei & 0xFFFF_FFFF) as usize;
                    let idx1 = (sorted[i + 1] & 0xFFFF_FFFF) as usize;
                    let k0 = f64_to_sortable_u64(split_val_at(draws, half, n_draws, is_even, idx0));
                    let k1 = f64_to_sortable_u64(split_val_at(draws, half, n_draws, is_even, idx1));
                    if k0 < k1 {
                        ranked[idx0] = blom[i];
                        ranked[idx1] = blom[i + 1];
                    } else if k1 < k0 {
                        ranked[idx1] = blom[i];
                        ranked[idx0] = blom[i + 1];
                    } else {
                        let avg_rank = (i as f64) + 1.5;
                        let p = ((avg_rank - 0.375) / denom).clamp(1e-15, 1.0 - 1e-15);
                        let z = norm_ppf(p);
                        ranked[idx0] = z;
                        ranked[idx1] = z;
                    }
                } else {
                    sub_sort.clear();
                    let idx_first = (ei & 0xFFFF_FFFF) as usize;
                    let k_first =
                        f64_to_sortable_u64(split_val_at(draws, half, n_draws, is_even, idx_first));
                    let mut all_same = true;
                    sub_sort.push((k_first, idx_first as u32));
                    for &e in &sorted[i + 1..j] {
                        let idx = (e & 0xFFFF_FFFF) as usize;
                        let k =
                            f64_to_sortable_u64(split_val_at(draws, half, n_draws, is_even, idx));
                        all_same &= k == k_first;
                        sub_sort.push((k, idx as u32));
                    }
                    if all_same {
                        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
                        let p = ((avg_rank - 0.375) / denom).clamp(1e-15, 1.0 - 1e-15);
                        let z = norm_ppf(p);
                        for &(_, idx) in sub_sort.iter() {
                            ranked[idx as usize] = z;
                        }
                    } else {
                        sub_sort.sort_unstable_by_key(|x| x.0);
                        let sub_len = sub_sort.len();
                        let mut a = 0usize;
                        while a < sub_len {
                            let ka = sub_sort[a].0;
                            if a + 1 == sub_len || sub_sort[a + 1].0 != ka {
                                ranked[sub_sort[a].1 as usize] = blom[i + a];
                                a += 1;
                            } else {
                                let mut b = a + 2;
                                while b < sub_len && sub_sort[b].0 == ka {
                                    b += 1;
                                }
                                let avg_rank = 0.5 * ((i + a + 1) as f64 + ((i + b) as f64));
                                let p = ((avg_rank - 0.375) / denom).clamp(1e-15, 1.0 - 1e-15);
                                let z = norm_ppf(p);
                                for &(_, idx) in &sub_sort[a..b] {
                                    ranked[idx as usize] = z;
                                }
                                a = b;
                            }
                        }
                    }
                }
                i = j;
            }
        }
        false
    }
}

thread_local! {
    static POSTERIOR_WORKSPACE: RefCell<PosteriorWorkspace> =
        RefCell::new(PosteriorWorkspace::new());
}

fn with_posterior_workspace<R>(
    total: usize,
    n_half: usize,
    f: impl FnOnce(&mut PosteriorWorkspace) -> R,
) -> R {
    let k_fft = if n_half >= 2 {
        (2 * n_half - 1).next_power_of_two() >> 1
    } else {
        2
    };
    if total <= MAX_CACHED_TOTAL && k_fft <= MAX_CACHED_FFT_K {
        POSTERIOR_WORKSPACE.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut local = PosteriorWorkspace::new();
                f(&mut local)
            }
        })
    } else {
        let mut local = PosteriorWorkspace::new();
        f(&mut local)
    }
}

/// Classic Gelman–Rubin split-$\hat{R}$ computed on already-split `(m, n)` matrix `split`.
fn split_rhat_core(split: &[f64], m: usize, n: usize) -> f64 {
    let mf = m as f64;
    let nf = n as f64;

    let mut means = Vec::with_capacity(m);
    let mut within_acc = NeumaierSum::new();
    for c in 0..m {
        let ch = &split[c * n..(c + 1) * n];
        if ch.iter().all(|&x| x == ch[0]) {
            means.push(ch[0]);
            continue;
        }
        let mean = accurate_mean(ch).unwrap_or(0.0);
        means.push(mean);
        let mut ssq = NeumaierSum::new();
        for &x in ch {
            let d = x - mean;
            ssq.add(d * d);
        }
        within_acc.add(ssq.sum() / (nf - 1.0));
    }
    let w = within_acc.sum() / mf;
    let grand_mean = accurate_mean(&means).unwrap_or(0.0);
    let mut b_acc = NeumaierSum::new();
    for &cm in &means {
        let d = cm - grand_mean;
        b_acc.add(d * d);
    }
    let b = (nf / (mf - 1.0)) * b_acc.sum();

    if w == 0.0 {
        return if b == 0.0 { 1.0 } else { f64::INFINITY };
    }
    let var_plus = ((nf - 1.0) / nf) * w + (1.0 / nf) * b;
    (var_plus / w).max(1.0).sqrt()
}

/// Fast multi-chain ESS on an already-split `(m, n)` matrix whose entries are bounded with
/// $O(1)$ magnitude and zero catastrophic offset (Blom rank-normal scores in `[-8, 8]` or
/// `{0, 1}` quantile indicators). Preserves exact `V8` constant/stuck-chain guards.
fn ess_core_bounded(split: &[f64], m: usize, n: usize, fft: &mut FftWorkspace) -> f64 {
    let total = (m * n) as f64;
    if n < 2 {
        return total;
    }

    let m_fft = (2 * n - 1).next_power_of_two();
    let k_fft = m_fft >> 1;
    fft.ensure_k(k_fft);
    fft.power[..k_fft + 1].fill(0.0);
    fft.means.clear();
    fft.means.reserve(m);

    let mf = m as f64;
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let inv_nm1 = 1.0 / (nf - 1.0);
    let mut w_acc = NeumaierSum::new();

    for c in 0..m {
        let ch = &split[c * n..(c + 1) * n];
        let first = ch[0];
        let mut all_eq = true;
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let (chunks, rem) = ch.as_chunks::<4>();
        for &[v0, v1, v2, v3] in chunks {
            all_eq &= (v0 == first) & (v1 == first) & (v2 == first) & (v3 == first);
            s0 += v0;
            s1 += v1;
            s2 += v2;
            s3 += v3;
        }
        for &v in rem {
            all_eq &= v == first;
            s0 += v;
        }
        if all_eq {
            fft.means.push(first);
            continue;
        }
        let mean = ((s0 + s1) + (s2 + s3)) * inv_n;
        fft.means.push(mean);
        let ssq = fft.accumulate_chain_power(ch, mean, k_fft);
        w_acc.add(ssq * inv_nm1);
    }

    fft.finalize_ess(m, n, w_acc.sum() / mf, k_fft)
}

/// Location- and scale-invariant multi-chain Effective Sample Size on arbitrary finite
/// scales (`1e-315`..`1.7e308` and large offsets such as `1e13 + noise`) using cached
/// half-size SoA radix-4 real-FFT autocovariance and Geyer's initial positive + initial
/// monotone sequence (Vehtari et al. 2021 Eq. 10–11).
fn ess_core_general(
    split: &[f64],
    m: usize,
    n: usize,
    ch_norm_buf: &mut Vec<f64>,
    fft: &mut FftWorkspace,
) -> f64 {
    let total = (m * n) as f64;
    if n < 2 {
        return total;
    }

    // Center & power-of-two equilibrate globally so FFT norm_sqr() never overflows at 1e200,
    // underflows at 1e-200, or cancels on 1e13 + noise (exact mathematical invariance of ESS).
    let global_mean = accurate_mean(split).unwrap_or(0.0);
    let (max_abs, pre_scale) = centered_unit_scale(split, global_mean);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return total;
    }
    let pow2 = exact_pow2_scale(max_abs);
    let use_mul = (f64::MIN_POSITIVE..=MAX_EXACT_INV_POW2).contains(&pow2);
    let inv_pow2 = if use_mul { 1.0 / pow2 } else { 0.0 };
    let scaled_global_mean = pre_scale * global_mean;

    let m_fft = (2 * n - 1).next_power_of_two();
    let k_fft = m_fft >> 1;
    fft.ensure_k(k_fft);
    fft.power[..k_fft + 1].fill(0.0);
    fft.means.clear();
    fft.means.reserve(m);
    if ch_norm_buf.len() < n {
        ch_norm_buf.resize(n, 0.0);
    }

    let mf = m as f64;
    let nf = n as f64;
    let inv_nm1 = 1.0 / (nf - 1.0);
    let mut w_acc = NeumaierSum::new();

    for c in 0..m {
        let ch = &split[c * n..(c + 1) * n];
        let first = ch[0];
        if ch.iter().all(|&x| x == first) {
            let v = pre_scale * first - scaled_global_mean;
            fft.means
                .push(if use_mul { v * inv_pow2 } else { v / pow2 });
            continue;
        }
        let ch_norm = &mut ch_norm_buf[..n];
        if pre_scale == 1.0 && use_mul {
            for (dst, &x) in ch_norm.iter_mut().zip(ch.iter()) {
                *dst = (x - scaled_global_mean) * inv_pow2;
            }
        } else if use_mul {
            for (dst, &x) in ch_norm.iter_mut().zip(ch.iter()) {
                *dst = (pre_scale * x - scaled_global_mean) * inv_pow2;
            }
        } else {
            for (dst, &x) in ch_norm.iter_mut().zip(ch.iter()) {
                *dst = (pre_scale * x - scaled_global_mean) / pow2;
            }
        }
        let mean = accurate_mean(ch_norm).unwrap_or(0.0);
        fft.means.push(mean);
        let ssq = fft.accumulate_chain_power(ch_norm, mean, k_fft);
        w_acc.add(ssq * inv_nm1);
    }

    fft.finalize_ess(m, n, w_acc.sum() / mf, k_fft)
}

fn r_hat_matrix_validated(draws: &[f64], n_chains: usize, n_draws: usize) -> f64 {
    let half = n_draws / 2;
    let m = n_chains * 2;
    let total = m * half;
    let is_even = (n_draws & 1) == 0;

    with_posterior_workspace(total, half, |ws| {
        if ws.rank_normalize_split(draws, n_chains, n_draws) {
            return 1.0;
        }
        let r_bulk = split_rhat_core(&ws.ranked[..total], m, half);

        let split_slice: &[f64] = if is_even {
            &draws[..total]
        } else {
            ws.fill_split_odd(draws, n_chains, n_draws);
            &ws.split_buf[..total]
        };

        ws.ch_norm.clear();
        ws.ch_norm.extend_from_slice(split_slice);
        ws.ch_norm.sort_unstable_by(f64::total_cmp);
        let med = quantile_r7_sorted(&ws.ch_norm, 0.5);
        let half_scale = split_slice.iter().any(|&x| !(x - med).is_finite());

        // Compute folded |x - median| into `ws.ch_norm` (reusing the buffer) and rank-normalize
        // directly as an even-length `(n_chains, 2 * half)` matrix.
        if half_scale {
            let half_med = 0.5 * med;
            for (dst, &x) in ws.ch_norm.iter_mut().zip(split_slice.iter()) {
                *dst = (0.5 * x - half_med).abs();
            }
        } else {
            for (dst, &x) in ws.ch_norm.iter_mut().zip(split_slice.iter()) {
                *dst = (x - med).abs();
            }
        }
        let folded = std::mem::take(&mut ws.ch_norm);
        let r_tail = if ws.rank_normalize_split(&folded, n_chains, 2 * half) {
            1.0
        } else {
            split_rhat_core(&ws.ranked[..total], m, half)
        };
        ws.ch_norm = folded;

        r_bulk.max(r_tail)
    })
}

fn r_hat_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    Ok(r_hat_matrix_validated(draws, n_chains, n_draws))
}

fn ess_bulk_matrix_validated(draws: &[f64], n_chains: usize, n_draws: usize) -> f64 {
    let half = n_draws / 2;
    let m = n_chains * 2;
    let total = m * half;
    with_posterior_workspace(total, half, |ws| {
        if ws.rank_normalize_split(draws, n_chains, n_draws) {
            return total as f64;
        }
        ess_core_bounded(&ws.ranked[..total], m, half, &mut ws.fft)
    })
}

fn ess_bulk_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    Ok(ess_bulk_matrix_validated(draws, n_chains, n_draws))
}

fn ess_tail_matrix_validated(draws: &[f64], n_chains: usize, n_draws: usize) -> f64 {
    let half = n_draws / 2;
    let m = n_chains * 2;
    let total = m * half;
    let is_even = (n_draws & 1) == 0;

    with_posterior_workspace(total, half, |ws| {
        let split_slice: &[f64] = if is_even {
            &draws[..total]
        } else {
            ws.fill_split_odd(draws, n_chains, n_draws);
            &ws.split_buf[..total]
        };

        ws.ch_norm.clear();
        ws.ch_norm.extend_from_slice(split_slice);
        ws.ch_norm.sort_unstable_by(f64::total_cmp);
        let q05 = quantile_r7_sorted(&ws.ch_norm, 0.05);
        let q95 = quantile_r7_sorted(&ws.ch_norm, 0.95);

        if ws.ranked.len() < total {
            ws.ranked.resize(total, 0.0);
        }
        for (dst, &x) in ws.ranked[..total].iter_mut().zip(split_slice.iter()) {
            *dst = if x <= q05 { 1.0 } else { 0.0 };
        }
        let ess05 = ess_core_bounded(&ws.ranked[..total], m, half, &mut ws.fft);

        for (dst, &x) in ws.ranked[..total].iter_mut().zip(split_slice.iter()) {
            *dst = if x <= q95 { 1.0 } else { 0.0 };
        }
        let ess95 = ess_core_bounded(&ws.ranked[..total], m, half, &mut ws.fft);

        ess05.min(ess95)
    })
}

fn ess_tail_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    Ok(ess_tail_matrix_validated(draws, n_chains, n_draws))
}

fn ess_basic_matrix_validated(draws: &[f64], n_chains: usize, n_draws: usize) -> f64 {
    let half = n_draws / 2;
    let m = n_chains * 2;
    let total = m * half;
    let is_even = (n_draws & 1) == 0;

    with_posterior_workspace(total, half, |ws| {
        if is_even {
            ess_core_general(&draws[..total], m, half, &mut ws.ch_norm, &mut ws.fft)
        } else {
            ws.fill_split_odd(draws, n_chains, n_draws);
            ess_core_general(
                &ws.split_buf[..total],
                m,
                half,
                &mut ws.ch_norm,
                &mut ws.fft,
            )
        }
    })
}

/// Return `(max_abs, pre_scale, rms)` such that sample SD (`ddof = 1`) equals
/// `max_abs * (rms / pre_scale)`, keeping normalized `rms` strictly free of intermediate
/// `f64` overflow even when `SD > f64::MAX` while `SD / sqrt(ESS)` remains finite.
fn normalized_sd_parts(draws: &[f64]) -> (f64, f64, f64) {
    if draws.len() < 2 {
        return (0.0, 1.0, 0.0);
    }
    let mean = accurate_mean(draws).unwrap_or(draws[0]);
    let (max_abs, pre_scale) = centered_unit_scale(draws, mean);
    if max_abs == 0.0 {
        return (0.0, 1.0, 0.0);
    }
    let scaled_mean = pre_scale * mean;
    let mut ssq = NeumaierSum::new();
    for &v in draws {
        let u = (pre_scale * v - scaled_mean) / max_abs;
        ssq.add(u * u);
    }
    let rms = (ssq.sum() / ((draws.len() - 1) as f64)).sqrt();
    (max_abs, pre_scale, rms)
}

fn sample_sd_safe(draws: &[f64]) -> f64 {
    let (max_abs, pre_scale, rms) = normalized_sd_parts(draws);
    if max_abs == 0.0 || rms == 0.0 {
        return 0.0;
    }
    if pre_scale == 1.0 {
        max_abs * rms
    } else {
        max_abs * (rms / pre_scale)
    }
}

fn mcse_mean_matrix_validated(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    let (max_abs, pre_scale, rms) = normalized_sd_parts(draws);
    if max_abs == 0.0 || rms == 0.0 {
        return Ok(0.0);
    }
    let ess = ess_basic_matrix_validated(draws, n_chains, n_draws);
    let mcse_norm = rms / ess.sqrt();
    let mcse = if pre_scale == 1.0 {
        max_abs * mcse_norm
    } else {
        max_abs * (mcse_norm / pre_scale)
    };
    if !mcse.is_finite() {
        return Err(SoError::NumericalInstability(
            "mcse_mean overflowed f64".to_owned(),
        ));
    }
    Ok(mcse)
}

fn mcse_mean_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    mcse_mean_matrix_validated(draws, n_chains, n_draws)
}

fn mcse_sd_matrix_validated(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    let mean = accurate_mean(draws)?;
    let (max_abs, pre_scale) = centered_unit_scale(draws, mean);
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let nf = draws.len() as f64;
    let scaled_mean = pre_scale * mean;
    let mut m2_acc = NeumaierSum::new();
    let mut m4_acc = NeumaierSum::new();
    let mut sq_norm = Vec::with_capacity(draws.len());
    for &x in draws {
        let u = (pre_scale * x - scaled_mean) / max_abs;
        let u2 = u * u;
        m2_acc.add(u2);
        m4_acc.add(u2 * u2);
        sq_norm.push(u2);
    }
    let m2 = m2_acc.sum() / nf;
    if m2 <= 0.0 {
        return Ok(0.0);
    }
    let m4 = m4_acc.sum() / nf;
    let ess_v = ess_basic_matrix_validated(&sq_norm, n_chains, n_draws);
    let var_sd_norm = (m4 - m2 * m2).max(0.0) / (4.0 * m2 * ess_v);
    let sd_norm = var_sd_norm.max(0.0).sqrt();
    let mcse = if pre_scale == 1.0 {
        max_abs * sd_norm
    } else {
        max_abs * (sd_norm / pre_scale)
    };
    if !mcse.is_finite() {
        return Err(SoError::NumericalInstability(
            "mcse_sd overflowed f64".to_owned(),
        ));
    }
    Ok(mcse)
}

fn mcse_sd_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    mcse_sd_matrix_validated(draws, n_chains, n_draws)
}

/// Split-chain basic Effective Sample Size on a contiguous row-major `(n_chains, n_draws)`
/// buffer (used by `so-bayes` PSIS-LOO relative efficiency $r_{\text{eff}}$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid inputs.
pub fn ess_basic_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws_row_major, n_chains, n_draws, 4)?;
    Ok(ess_basic_matrix_validated(
        draws_row_major,
        n_chains,
        n_draws,
    ))
}

/// Vehtari et al. (2021) Split Rank-Normalized $\hat{R} = \max(\hat{R}_{\text{bulk}}, \hat{R}_{\text{tail}})$
/// over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid chain inputs.
pub fn r_hat_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    Ok(r_hat_matrix_validated(&flat, c, d))
}

/// Vehtari et al. (2021) Rank-Normalized Bulk-ESS over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors if chains are empty, ragged, non-finite, or have fewer than 4 draws.
pub fn ess_bulk_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    Ok(ess_bulk_matrix_validated(&flat, c, d))
}

/// Vehtari et al. (2021) Quantile Tail-ESS over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors if chains are empty, ragged, non-finite, or have fewer than 4 draws.
pub fn ess_tail_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    Ok(ess_tail_matrix_validated(&flat, c, d))
}

/// Monte Carlo Standard Error of the posterior mean over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors on invalid chain inputs.
pub fn mcse_mean_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    mcse_mean_matrix_validated(&flat, c, d)
}

/// Monte Carlo Standard Error of the posterior standard deviation over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors on invalid chain inputs.
pub fn mcse_sd_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    mcse_sd_matrix_validated(&flat, c, d)
}

fn validate_prob(prob: f64, ctx: &str) -> SoResult<()> {
    if !prob.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "prob".to_owned(),
            index: 0,
        });
    }
    if !(0.0 < prob && prob < 1.0) {
        return Err(SoError::InvalidInput(format!(
            "{ctx} prob must lie strictly in (0, 1), got {prob}"
        )));
    }
    Ok(())
}

/// Exact shortest contiguous Chen–Shao (1999) Highest Posterior Density Interval (`ArviZ::hdi`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
/// [`SoError::InvalidInput`] if `samples` is empty/non-finite or `prob` is outside `(0, 1)`.
pub fn hdi_samples(samples: &[f64], prob: f64) -> SoResult<(f64, f64)> {
    validate_non_empty("samples", samples)?;
    validate_finite_slice("samples", samples)?;
    validate_prob(prob, "hdi")?;
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 1 {
        return Ok((sorted[0], sorted[0]));
    }
    let interval_idx = ((prob * (n as f64)).floor() as usize).clamp(1, n - 1);
    let n_windows = n - interval_idx;
    let half_scale = !(sorted[n - 1] - sorted[0]).is_finite();
    let mut best_i = 0usize;
    let mut best_width = f64::INFINITY;
    for i in 0..n_windows {
        let hi = sorted[i + interval_idx];
        let lo = sorted[i];
        let w = if half_scale {
            0.5 * hi - 0.5 * lo
        } else {
            hi - lo
        };
        if w < best_width {
            best_width = w;
            best_i = i;
        }
    }
    Ok((sorted[best_i], sorted[best_i + interval_idx]))
}

/// Equal-Tailed Credible Interval (`R7` linear quantile) at central probability mass `prob`.
///
/// # Errors
///
/// Returns validation errors if `samples` is empty/non-finite or `prob` is outside `(0, 1)`.
pub fn eti_samples(samples: &[f64], prob: f64) -> SoResult<(f64, f64)> {
    validate_non_empty("samples", samples)?;
    validate_finite_slice("samples", samples)?;
    validate_prob(prob, "eti")?;
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let alpha = 0.5 * (1.0 - prob);
    Ok((
        quantile_r7_sorted(&sorted, alpha),
        quantile_r7_sorted(&sorted, 1.0 - alpha),
    ))
}

// =============================================================================
// Composable `PosteriorEstimate`
// =============================================================================

/// Composable scalar posterior quantity preserving 2D `(n_chains, n_draws)` row-major
/// Markov chain geometry bound to a nominal [`PosteriorDrawPlan`].
#[derive(Clone)]
pub struct PosteriorEstimate {
    plan: PosteriorDrawPlan,
    draws: Arc<[f64]>,
    label: Arc<str>,
    status: PosteriorStatus,
    had_ratio: bool,
}

impl fmt::Debug for PosteriorEstimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PosteriorEstimate")
            .field("label", &self.label)
            .field("n_chains", &self.plan.n_chains())
            .field("n_draws", &self.plan.n_draws())
            .field("status", &self.status)
            .finish()
    }
}

fn classify_draws_status(draws: &[f64], force_unstable: bool) -> PosteriorStatus {
    if force_unstable {
        return PosteriorStatus::UnstableDenominator;
    }
    let first = draws[0];
    if draws.iter().all(|&v| v == first) {
        PosteriorStatus::Degenerate
    } else {
        PosteriorStatus::Ok
    }
}

impl PosteriorEstimate {
    /// Construct a validated [`PosteriorEstimate`] from a contiguous row-major `(C, D)`
    /// finite draw buffer (`draws[c * D + d]`) tied to `plan`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `draws_row_major.len() != plan.total_draws()`,
    /// or [`SoError::NonFiniteInput`] if any draw is non-finite.
    pub fn from_draws(
        plan: PosteriorDrawPlan,
        draws_row_major: Vec<f64>,
        label: impl Into<String>,
    ) -> SoResult<Self> {
        let expected = plan.total_draws();
        if draws_row_major.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "PosteriorEstimate draws".to_owned(),
                expected,
                actual: draws_row_major.len(),
            });
        }
        validate_finite_slice("draws", &draws_row_major)?;
        let status = classify_draws_status(&draws_row_major, false);
        Ok(Self {
            plan,
            draws: Arc::from(draws_row_major),
            label: format_bounded_label(label.into()),
            status,
            had_ratio: false,
        })
    }

    /// Originating nominal [`PosteriorDrawPlan`].
    #[inline]
    #[must_use]
    pub fn plan(&self) -> &PosteriorDrawPlan {
        &self.plan
    }

    /// Contiguous row-major `(n_chains, n_draws)` posterior draws (`draws[c * n_draws + d]`).
    #[inline]
    #[must_use]
    pub fn draws(&self) -> &[f64] {
        &self.draws
    }

    /// Number of parallel chains $C$.
    #[inline]
    #[must_use]
    pub fn n_chains(&self) -> usize {
        self.plan.n_chains()
    }

    /// Number of retained draws per chain $D$.
    #[inline]
    #[must_use]
    pub fn n_draws(&self) -> usize {
        self.plan.n_draws()
    }

    /// Descriptive label of this posterior quantity.
    #[inline]
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Regularity / denominator stability status.
    #[inline]
    #[must_use]
    pub fn status(&self) -> PosteriorStatus {
        self.status
    }

    #[inline]
    pub(crate) fn had_ratio(&self) -> bool {
        self.had_ratio
    }

    #[inline]
    pub(crate) fn draws_flat(&self) -> &[f64] {
        &self.draws
    }

    /// Pooled posterior mean across all $C \cdot D$ draws.
    #[must_use]
    pub fn mean(&self) -> f64 {
        accurate_mean(&self.draws).unwrap_or(self.draws[0])
    }

    /// Pooled posterior median across all $C \cdot D$ draws (`R7` linear quantile).
    #[must_use]
    pub fn median(&self) -> f64 {
        let mut sorted = self.draws.to_vec();
        sorted.sort_by(f64::total_cmp);
        quantile_r7_sorted(&sorted, 0.5)
    }

    /// Overflow- and subnormal-safe pooled posterior standard deviation (`ddof = 1`).
    #[must_use]
    pub fn sd(&self) -> f64 {
        sample_sd_safe(&self.draws)
    }

    /// Compute an equal-tailed or shortest contiguous HPD credible interval at probability
    /// mass `prob` in `(0, 1)`.
    ///
    /// Returns `Ok(None)` when `status` is [`PosteriorStatus::Degenerate`] or
    /// [`PosteriorStatus::UnstableDenominator`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `prob` is not
    /// strictly inside `(0, 1)`.
    pub fn credible_interval(
        &self,
        kind: PosteriorIntervalKind,
        prob: f64,
    ) -> SoResult<Option<ConfInt>> {
        validate_prob(prob, "PosteriorEstimate::credible_interval")?;
        if self.status != PosteriorStatus::Ok {
            return Ok(None);
        }
        let (lo, hi) = match kind {
            PosteriorIntervalKind::EqualTailed => eti_samples(&self.draws, prob)?,
            PosteriorIntervalKind::ShortestHpd => hdi_samples(&self.draws, prob)?,
        };
        Ok(Some(ConfInt::new(lo, hi, prob)?))
    }

    /// Vehtari et al. (2021) split rank-normalized $\hat{R}$ directly on a contiguous
    /// row-major `(n_chains, n_draws)` draw slice (zero copy).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn r_hat_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
        r_hat_matrix(draws_row_major, n_chains, n_draws)
    }

    /// Vehtari et al. (2021) rank-normalized Bulk-ESS directly on a contiguous
    /// row-major `(n_chains, n_draws)` draw slice (zero copy).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn ess_bulk_matrix(
        draws_row_major: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> SoResult<f64> {
        ess_bulk_matrix(draws_row_major, n_chains, n_draws)
    }

    /// Vehtari et al. (2021) quantile Tail-ESS directly on a contiguous
    /// row-major `(n_chains, n_draws)` draw slice (zero copy).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn ess_tail_matrix(
        draws_row_major: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> SoResult<f64> {
        ess_tail_matrix(draws_row_major, n_chains, n_draws)
    }

    /// Monte Carlo Standard Error of the posterior mean directly on a contiguous
    /// row-major `(n_chains, n_draws)` draw slice (zero copy).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::NumericalInstability`] on invalid inputs.
    pub fn mcse_mean_matrix(
        draws_row_major: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> SoResult<f64> {
        mcse_mean_matrix(draws_row_major, n_chains, n_draws)
    }

    /// Monte Carlo Standard Error of the posterior SD directly on a contiguous
    /// row-major `(n_chains, n_draws)` draw slice (zero copy).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::NumericalInstability`] on invalid inputs.
    pub fn mcse_sd_matrix(
        draws_row_major: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> SoResult<f64> {
        mcse_sd_matrix(draws_row_major, n_chains, n_draws)
    }

    /// Vehtari et al. (2021) split rank-normalized $\hat{R}$ preserving 2D `(C, D)` chain geometry.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.n_draws() < 4`.
    pub fn r_hat(&self) -> SoResult<f64> {
        r_hat_matrix(&self.draws, self.n_chains(), self.n_draws())
    }

    /// Vehtari et al. (2021) rank-normalized Bulk-ESS preserving 2D `(C, D)` chain geometry.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.n_draws() < 4`.
    pub fn ess_bulk(&self) -> SoResult<f64> {
        ess_bulk_matrix(&self.draws, self.n_chains(), self.n_draws())
    }

    /// Vehtari et al. (2021) quantile Tail-ESS preserving 2D `(C, D)` chain geometry.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.n_draws() < 4`.
    pub fn ess_tail(&self) -> SoResult<f64> {
        ess_tail_matrix(&self.draws, self.n_chains(), self.n_draws())
    }

    /// Monte Carlo Standard Error of the posterior mean (`Ok(None)` if [`PosteriorStatus::UnstableDenominator`],
    /// `Ok(Some(0.0))` if [`PosteriorStatus::Degenerate`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.n_draws() < 4`.
    pub fn mcse_mean(&self) -> SoResult<Option<f64>> {
        validate_matrix_shape(&self.draws, self.n_chains(), self.n_draws(), 4)?;
        match self.status {
            PosteriorStatus::UnstableDenominator => Ok(None),
            PosteriorStatus::Degenerate => Ok(Some(0.0)),
            PosteriorStatus::Ok => Ok(Some(mcse_mean_matrix(
                &self.draws,
                self.n_chains(),
                self.n_draws(),
            )?)),
        }
    }

    /// Monte Carlo Standard Error of the posterior SD (`Ok(None)` if [`PosteriorStatus::UnstableDenominator`],
    /// `Ok(Some(0.0))` if [`PosteriorStatus::Degenerate`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `self.n_draws() < 4`.
    pub fn mcse_sd(&self) -> SoResult<Option<f64>> {
        validate_matrix_shape(&self.draws, self.n_chains(), self.n_draws(), 4)?;
        match self.status {
            PosteriorStatus::UnstableDenominator => Ok(None),
            PosteriorStatus::Degenerate => Ok(Some(0.0)),
            PosteriorStatus::Ok => Ok(Some(mcse_sd_matrix(
                &self.draws,
                self.n_chains(),
                self.n_draws(),
            )?)),
        }
    }

    /// Assemble a structured, `serde`-serializable [`EvidenceReport`] separating mechanically
    /// verified MCMC/plan checks from unverified Bayesian modeling assumptions.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `prob` is outside `(0, 1)`.
    pub fn evidence(
        &self,
        interval_kind: PosteriorIntervalKind,
        prob: f64,
    ) -> SoResult<EvidenceReport> {
        crate::evidence::build_posterior_evidence(self, interval_kind, prob)
    }

    fn require_same_plan(&self, other: &Self) -> SoResult<()> {
        if !self.plan.is_same_plan(&other.plan) {
            return Err(SoError::InvalidInput(format!(
                "posterior pairing mismatch: operands do not originate from the same joint PosteriorDrawPlan (left={} {}x{}, seed={:?}; right={} {}x{}, seed={:?})",
                self.plan.sampler_name(),
                self.plan.n_chains(),
                self.plan.n_draws(),
                self.plan.seed(),
                other.plan.sampler_name(),
                other.plan.n_chains(),
                other.plan.n_draws(),
                other.plan.seed(),
            )));
        }
        Ok(())
    }

    fn combine_binary(
        &self,
        other: &Self,
        f: impl Fn(f64, f64) -> f64,
        op_symbol: &str,
        is_div: bool,
    ) -> SoResult<Self> {
        self.require_same_plan(other)?;
        let d_len = self.n_draws();
        let mut unstable = self.status == PosteriorStatus::UnstableDenominator
            || other.status == PosteriorStatus::UnstableDenominator;

        if is_div {
            let mut min_den = f64::INFINITY;
            let mut max_den = f64::NEG_INFINITY;
            for (k, &den) in other.draws.iter().enumerate() {
                if den == 0.0 {
                    let c = k / d_len;
                    let d = k % d_len;
                    return Err(SoError::NumericalInstability(format!(
                        "posterior ratio denominator hit exact zero at chain {c}, draw {d}"
                    )));
                }
                if den < min_den {
                    min_den = den;
                }
                if den > max_den {
                    max_den = den;
                }
            }
            if min_den < 0.0 && max_den > 0.0 {
                unstable = true;
            }
        }

        let mut out = Vec::with_capacity(self.draws.len());
        for (k, (&a, &b)) in self.draws.iter().zip(other.draws.iter()).enumerate() {
            let val = f(a, b);
            if !val.is_finite() {
                let c = k / d_len;
                let d = k % d_len;
                return Err(SoError::NumericalInstability(format!(
                    "posterior combination produced non-finite value at chain {c}, draw {d}"
                )));
            }
            out.push(val);
        }

        let status = classify_draws_status(&out, unstable);
        let label = format_bounded_label(format!("({} {op_symbol} {})", self.label, other.label));
        Ok(Self {
            plan: self.plan.clone(),
            draws: Arc::from(out),
            label,
            status,
            had_ratio: self.had_ratio || other.had_ratio || is_div,
        })
    }

    /// Paired posterior sum `self + other` preserving `(C, D)` Markov chain alignment.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on nominal plan mismatch or
    /// [`SoError::NumericalInstability`] on overflow.
    pub fn try_add(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a + b, "+", false)
    }

    /// Paired posterior difference `self - other` preserving `(C, D)` Markov chain alignment.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on nominal plan mismatch or
    /// [`SoError::NumericalInstability`] on overflow.
    pub fn try_sub(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a - b, "-", false)
    }

    /// Paired posterior product `self * other` preserving `(C, D)` Markov chain alignment.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on nominal plan mismatch or
    /// [`SoError::NumericalInstability`] on overflow.
    pub fn try_mul(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a * b, "*", false)
    }

    /// Paired posterior ratio `self / other` preserving `(C, D)` alignment, rejecting exact-zero
    /// denominator draws (never dropping draws!) and flagging zero-straddling denominators as
    /// [`PosteriorStatus::UnstableDenominator`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on nominal plan mismatch or
    /// [`SoError::NumericalInstability`] if any denominator draw hits exact zero or division overflows.
    pub fn try_div(&self, other: &Self) -> SoResult<Self> {
        self.combine_binary(other, |a, b| a / b, "/", true)
    }

    fn map_unary_scalar(
        &self,
        op_name: &str,
        label_raw: String,
        f: impl Fn(f64) -> f64,
    ) -> SoResult<Self> {
        let d_len = self.n_draws();
        let mut out = Vec::with_capacity(self.draws.len());
        for (k, &v) in self.draws.iter().enumerate() {
            let val = f(v);
            if !val.is_finite() {
                let c = k / d_len;
                let d = k % d_len;
                return Err(SoError::NumericalInstability(format!(
                    "PosteriorEstimate::{op_name} produced non-finite value at chain {c}, draw {d}"
                )));
            }
            out.push(val);
        }
        let status =
            classify_draws_status(&out, self.status == PosteriorStatus::UnstableDenominator);
        Ok(Self {
            plan: self.plan.clone(),
            draws: Arc::from(out),
            label: format_bounded_label(label_raw),
            status,
            had_ratio: self.had_ratio,
        })
    }

    /// Negate every posterior draw (`-self`), preserving `(C, D)` chain geometry and status.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NumericalInstability`] if any draw becomes non-finite.
    pub fn neg(&self) -> SoResult<Self> {
        self.map_unary_scalar("neg", format!("(-{})", self.label), |v| {
            if v == 0.0 { 0.0 } else { -v }
        })
    }

    /// Shift every posterior draw by a finite deterministic constant (`self + offset`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `offset` is non-finite, or
    /// [`SoError::NumericalInstability`] on overflow.
    pub fn shift(&self, offset: f64) -> SoResult<Self> {
        if !offset.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "offset".to_owned(),
                index: 0,
            });
        }
        self.map_unary_scalar("shift", format!("({} + {offset})", self.label), |v| {
            v + offset
        })
    }

    /// Subtract a finite deterministic constant from every posterior draw (`self - rhs`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `rhs` is non-finite, or
    /// [`SoError::NumericalInstability`] on overflow.
    pub fn sub_scalar(&self, rhs: f64) -> SoResult<Self> {
        if !rhs.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "rhs".to_owned(),
                index: 0,
            });
        }
        self.map_unary_scalar("sub_scalar", format!("({} - {rhs})", self.label), |v| {
            v - rhs
        })
    }

    /// Subtract every posterior draw from a finite deterministic constant (`lhs - self`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `lhs` is non-finite, or
    /// [`SoError::NumericalInstability`] on overflow.
    pub fn rsub_scalar(&self, lhs: f64) -> SoResult<Self> {
        if !lhs.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "lhs".to_owned(),
                index: 0,
            });
        }
        self.map_unary_scalar("rsub_scalar", format!("({lhs} - {})", self.label), |v| {
            lhs - v
        })
    }

    /// Scale every posterior draw by a finite deterministic constant (`self * factor`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `factor` is non-finite, or
    /// [`SoError::NumericalInstability`] on overflow.
    pub fn scale(&self, factor: f64) -> SoResult<Self> {
        if !factor.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "factor".to_owned(),
                index: 0,
            });
        }
        self.map_unary_scalar("scale", format!("({} * {factor})", self.label), |v| {
            v * factor
        })
    }

    /// Divide every posterior draw directly by a finite nonzero constant (`self / divisor`).
    ///
    /// Performs direct `v / divisor` division (never multiplying by `1.0 / divisor`) so
    /// subnormal divisors such as `1e-315` remain finite when scaled draws are representable.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `divisor` is non-finite, [`SoError::InvalidInput`]
    /// if `divisor == 0.0`, or [`SoError::NumericalInstability`] on overflow.
    pub fn div_scalar(&self, divisor: f64) -> SoResult<Self> {
        if !divisor.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "divisor".to_owned(),
                index: 0,
            });
        }
        if divisor == 0.0 {
            return Err(SoError::InvalidInput(
                "PosteriorEstimate::div_scalar requires a nonzero divisor".to_owned(),
            ));
        }
        self.map_unary_scalar("div_scalar", format!("({} / {divisor})", self.label), |v| {
            v / divisor
        })
    }

    /// Combine two posterior quantities sharing the exact same nominal [`PosteriorDrawPlan`]
    /// via arbitrary elementwise function `f(left, right)` across all `(C, D)` draws.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on nominal plan mismatch or
    /// [`SoError::NumericalInstability`] if `f` yields any non-finite draw.
    pub fn try_zip_with(&self, other: &Self, f: impl Fn(f64, f64) -> f64) -> SoResult<Self> {
        self.combine_binary(other, f, "zip", false)
    }

    /// Paired posterior linear combination `intercept + sum_k w_k * terms[k]` over posterior
    /// quantities sharing the exact same nominal [`PosteriorDrawPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `terms` is empty or any operand originates from
    /// a different nominal plan, [`SoError::NonFiniteInput`] if `intercept` or any weight is
    /// non-finite, or [`SoError::NumericalInstability`] on overflow.
    pub fn try_lincomb(terms: &[(&Self, f64)], intercept: f64) -> SoResult<Self> {
        if terms.is_empty() {
            return Err(SoError::InvalidInput(
                "PosteriorEstimate::try_lincomb requires at least one term".to_owned(),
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
        for (idx, &(est, w)) in terms.iter().enumerate() {
            if !w.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "weights".to_owned(),
                    index: idx,
                });
            }
            first.require_same_plan(est)?;
            if est.status == PosteriorStatus::UnstableDenominator {
                unstable = true;
            }
            if est.had_ratio {
                had_ratio = true;
            }
        }

        let total = first.draws.len();
        let d_len = first.n_draws();
        let mut out = Vec::with_capacity(total);
        for k in 0..total {
            let mut acc = NeumaierSum::new();
            acc.add(intercept);
            for &(est, w) in terms {
                let prod = w * est.draws[k];
                if !prod.is_finite() {
                    let c = k / d_len;
                    let d = k % d_len;
                    return Err(SoError::NumericalInstability(format!(
                        "PosteriorEstimate::try_lincomb overflowed at chain {c}, draw {d}"
                    )));
                }
                acc.add(prod);
            }
            let sum = acc.sum();
            if !sum.is_finite() {
                let c = k / d_len;
                let d = k % d_len;
                return Err(SoError::NumericalInstability(format!(
                    "PosteriorEstimate::try_lincomb sum overflowed at chain {c}, draw {d}"
                )));
            }
            out.push(sum);
        }

        let status = classify_draws_status(&out, unstable);
        let label = format_bounded_label(format!("lincomb({} terms)", terms.len()));
        Ok(Self {
            plan: first.plan.clone(),
            draws: Arc::from(out),
            label,
            status,
            had_ratio,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posterior_plan_identity_zero_draw_and_extreme_scale_diagnostics() {
        let plan_a = PosteriorDrawPlan::new(2, 20, 10, 1, Some(42), "nuts", 0).unwrap();
        let plan_b = PosteriorDrawPlan::new(2, 20, 10, 1, Some(42), "nuts", 0).unwrap();
        assert!(plan_a.is_same_plan(&plan_a.clone()));
        assert!(!plan_a.is_same_plan(&plan_b));

        let d1: Vec<f64> = (0..40)
            .map(|k| 4.0 + 0.1 * ((k % 7) as f64 - 3.0))
            .collect();
        let d2: Vec<f64> = (0..40)
            .map(|k| 2.0 + 0.05 * ((k % 5) as f64 - 2.0))
            .collect();
        let p1 = PosteriorEstimate::from_draws(plan_a.clone(), d1, "p1").unwrap();
        let p2 = PosteriorEstimate::from_draws(plan_a.clone(), d2.clone(), "p2").unwrap();
        let p2_other = PosteriorEstimate::from_draws(plan_b, d2.clone(), "p2_other").unwrap();
        let ratio_ok = p1.try_div(&p2).unwrap();
        assert_eq!(ratio_ok.status(), PosteriorStatus::Ok);
        assert!(ratio_ok.had_ratio());

        assert!(matches!(
            p1.try_sub(&p2_other),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            p1.try_div(&p2_other),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            PosteriorEstimate::try_lincomb(&[(&p1, 1.0), (&p2_other, -1.0)], 0.0),
            Err(SoError::InvalidInput(_))
        ));

        // Exact zero draw fails loudly naming exact (chain, draw) coordinates.
        let mut d_zero = d2;
        d_zero[27] = 0.0; // chain 1, draw 7
        let p_zero = PosteriorEstimate::from_draws(plan_a.clone(), d_zero, "p_zero").unwrap();
        let err = p1.try_div(&p_zero).unwrap_err();
        assert!(
            matches!(&err, SoError::NumericalInstability(msg) if msg.contains("chain 1, draw 7"))
        );

        // Extreme scale (1e200 and 1e-200) and large offset (1e13 + noise) keep ESS / MCSE finite & invariant!
        let base_draws: Vec<f64> = (0..40)
            .map(|k| ((k as f64) * 0.7).sin() + 0.3 * ((k as f64) * 1.9).cos())
            .collect();
        let p_base =
            PosteriorEstimate::from_draws(plan_a.clone(), base_draws.clone(), "base").unwrap();
        let ess_ref = p_base.ess_bulk().unwrap();
        let mcse_ref = p_base.mcse_mean().unwrap().unwrap();
        let mcse_sd_ref = p_base.mcse_sd().unwrap().unwrap();

        for scale in [1e-200_f64, 1e200] {
            let scaled: Vec<f64> = base_draws.iter().map(|&v| v * scale).collect();
            let p_sc = PosteriorEstimate::from_draws(plan_a.clone(), scaled, "sc").unwrap();
            assert!((p_sc.ess_bulk().unwrap() - ess_ref).abs() < 1e-10);
            assert!(
                (p_sc.mcse_mean().unwrap().unwrap() / scale - mcse_ref).abs() < 1e-12 * mcse_ref
            );
            assert!(
                (p_sc.mcse_sd().unwrap().unwrap() / scale - mcse_sd_ref).abs()
                    < 1e-12 * mcse_sd_ref
            );
        }

        let shifted: Vec<f64> = base_draws.iter().map(|&v| 1.0e13 + v).collect();
        let p_sh = PosteriorEstimate::from_draws(plan_a.clone(), shifted, "shifted").unwrap();
        assert!((p_sh.ess_bulk().unwrap() - ess_ref).abs() < 1e-10);
        assert!((p_sh.mcse_mean().unwrap().unwrap() - mcse_ref).abs() < 1e-3);

        // Direct scalar ops produce descriptive labels and support subnormal direct division.
        let pa = PosteriorEstimate::from_draws(
            plan_a.clone(),
            (0..40).map(|k| 2.0 + 0.05 * (k as f64)).collect(),
            "alpha",
        )
        .unwrap();
        assert_eq!(pa.neg().unwrap().label(), "(-alpha)");
        assert_eq!(pa.shift(1.5).unwrap().label(), "(alpha + 1.5)");
        assert_eq!(pa.sub_scalar(1.5).unwrap().label(), "(alpha - 1.5)");
        assert_eq!(pa.rsub_scalar(10.0).unwrap().label(), "(10 - alpha)");
        assert_eq!(pa.scale(3.0).unwrap().label(), "(alpha * 3)");
        assert_eq!(pa.div_scalar(2.0).unwrap().label(), "(alpha / 2)");
        assert!(matches!(pa.div_scalar(0.0), Err(SoError::InvalidInput(_))));
        assert!(matches!(
            pa.div_scalar(f64::INFINITY),
            Err(SoError::NonFiniteInput { .. })
        ));

        let sub_k = 1.0e-315_f64;
        let p_sub = PosteriorEstimate::from_draws(
            plan_a,
            (0..40).map(|k| (2.5 + 0.01 * (k as f64)) * sub_k).collect(),
            "sub",
        )
        .unwrap();
        let p_sub_div = p_sub.div_scalar(sub_k).unwrap();
        assert!(p_sub_div.label().starts_with("(sub / "));
        assert!(p_sub_div.label().len() <= 128);
        assert!((p_sub_div.mean() - 2.695).abs() < 1e-6);
    }

    /// Direct reference implementation matching `so_linalg::fft::autocovariance_rfft` + `sort_by`
    /// Bulk-ESS algorithm verbatim for parity testing.
    fn reference_ess_bulk(draws: &[f64], n_chains: usize, n_draws: usize) -> f64 {
        let half = n_draws / 2;
        let second_start = n_draws - half;
        let m = n_chains * 2;
        let mut split = Vec::with_capacity(m * half);
        for c in 0..n_chains {
            let base = c * n_draws;
            split.extend_from_slice(&draws[base..base + half]);
            split.extend_from_slice(&draws[base + second_start..base + n_draws]);
        }
        let total = split.len();
        let mut indexed: Vec<(f64, usize)> =
            split.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        indexed.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut ranked = vec![0.0_f64; total];
        let denom = (total as f64) + 0.25;
        let mut i = 0usize;
        while i < total {
            let mut j = i + 1;
            while j < total && indexed[j].0 == indexed[i].0 {
                j += 1;
            }
            let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
            let p = ((avg_rank - 0.375) / denom).clamp(1e-15, 1.0 - 1e-15);
            let z = norm_ppf(p);
            for &(_, idx) in &indexed[i..j] {
                ranked[idx] = z;
            }
            i = j;
        }

        let n = half;
        let total_f = total as f64;
        if n < 2 {
            return total_f;
        }
        let global_mean = accurate_mean(&ranked).unwrap_or(0.0);
        let (max_abs, pre_scale) = centered_unit_scale(&ranked, global_mean);
        if max_abs == 0.0 || !max_abs.is_finite() {
            return total_f;
        }
        let pow2 = exact_pow2_scale(max_abs);
        let scaled_global_mean = pre_scale * global_mean;
        let mf = m as f64;
        let nf = n as f64;
        let scale = nf / (nf - 1.0);
        let mut means = Vec::with_capacity(m);
        let mut acovs = Vec::with_capacity(m);
        let mut ch_norm = vec![0.0_f64; n];
        let mut w_acc = NeumaierSum::new();
        for c in 0..m {
            let ch = &ranked[c * n..(c + 1) * n];
            if ch.iter().all(|&x| x == ch[0]) {
                means.push((pre_scale * ch[0] - scaled_global_mean) / pow2);
                acovs.push(vec![0.0_f64; n]);
                continue;
            }
            for (dst, &x) in ch_norm.iter_mut().zip(ch.iter()) {
                *dst = (pre_scale * x - scaled_global_mean) / pow2;
            }
            means.push(accurate_mean(&ch_norm).unwrap_or(0.0));
            let ac = so_linalg::fft::autocovariance_rfft(&ch_norm).unwrap_or_default();
            w_acc.add(ac[0] * scale);
            acovs.push(ac);
        }
        let w = w_acc.sum() / mf;
        let grand_mean = accurate_mean(&means).unwrap_or(0.0);
        let mut b_acc = NeumaierSum::new();
        for &cm in &means {
            let d = cm - grand_mean;
            b_acc.add(d * d);
        }
        let b = (nf / (mf - 1.0)) * b_acc.sum();
        let var_plus = ((nf - 1.0) / nf) * w + (1.0 / nf) * b;
        if var_plus <= 0.0 || !var_plus.is_finite() {
            return total_f;
        }
        if w == 0.0 {
            return if b == 0.0 { total_f } else { 1.0 };
        }
        let mut mean_acov = vec![0.0_f64; n];
        for ac in &acovs {
            for (dst, &v) in mean_acov.iter_mut().zip(ac.iter()) {
                *dst += scale * v;
            }
        }
        for v in &mut mean_acov {
            *v /= mf;
        }
        let max_pairs = n / 2;
        let mut pairs = Vec::with_capacity(max_pairs);
        for k in 0..max_pairs {
            let p_k = (1.0 - (w - mean_acov[2 * k]) / var_plus)
                + (1.0 - (w - mean_acov[2 * k + 1]) / var_plus);
            if !p_k.is_finite() || p_k <= 0.0 {
                break;
            }
            pairs.push(p_k);
        }
        if pairs.is_empty() {
            return total_f;
        }
        for k in 1..pairs.len() {
            if pairs[k] > pairs[k - 1] {
                pairs[k] = pairs[k - 1];
            }
        }
        let sum_p = NeumaierSum::from_slice(&pairs).sum();
        let tau_raw = -1.0 + 2.0 * sum_p;
        let min_tau = 1.0 / total_f.log10().max(1.0);
        let tau = tau_raw.max(min_tau);
        (total_f / tau).clamp(1.0, total_f * total_f.log10().max(1.0))
    }

    fn test_lcg_normal(state: &mut u64) -> f64 {
        let mut next_u = || {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((*state >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
        };
        let u1 = next_u();
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    #[test]
    fn ess_bulk_exact_parity_ties_stuck_chains_flat_vs_chains_and_validation() {
        let mut state = 0x5EED_E550_u64;

        // 1. Exact parity (< 1e-12) against reference across even, odd, tiny, and 4x2000 shapes
        for &(c, d) in &[
            (1, 4),
            (1, 5),
            (2, 4),
            (2, 5),
            (2, 7),
            (4, 15),
            (4, 63),
            (4, 64),
            (4, 65),
            (4, 201),
            (4, 500),
            (4, 2000),
        ] {
            let mut flat = vec![0.0_f64; c * d];
            for ch in 0..c {
                let mut x = test_lcg_normal(&mut state);
                flat[ch * d] = x;
                for t in 1..d {
                    x = 0.4 * x + 0.84_f64.sqrt() * test_lcg_normal(&mut state);
                    flat[ch * d + t] = x;
                }
            }
            let got = PosteriorEstimate::ess_bulk_matrix(&flat, c, d).unwrap();
            let expected = reference_ess_bulk(&flat, c, d);
            let rel = (got - expected).abs() / expected.abs().max(1.0);
            assert!(
                rel < 1e-12,
                "ess_bulk parity mismatch ({c}x{d}): got={got:.16e}, expected={expected:.16e}, rel={rel:.3e}"
            );

            // Exact bit-for-bit parity between flat-slice API and &[Vec<f64>] chains API.
            let chains_vec: Vec<Vec<f64>> = (0..c)
                .map(|ch| flat[ch * d..(ch + 1) * d].to_vec())
                .collect();
            let got_chains = ess_bulk_chains(&chains_vec).unwrap();
            assert_eq!(
                got.to_bits(),
                got_chains.to_bits(),
                "flat vs chains mismatch for {c}x{d}"
            );
            assert_eq!(
                PosteriorEstimate::r_hat_matrix(&flat, c, d)
                    .unwrap()
                    .to_bits(),
                r_hat_chains(&chains_vec).unwrap().to_bits(),
            );
            assert_eq!(
                PosteriorEstimate::ess_tail_matrix(&flat, c, d)
                    .unwrap()
                    .to_bits(),
                ess_tail_chains(&chains_vec).unwrap().to_bits(),
            );
            assert_eq!(
                PosteriorEstimate::mcse_mean_matrix(&flat, c, d)
                    .unwrap()
                    .to_bits(),
                mcse_mean_chains(&chains_vec).unwrap().to_bits(),
            );
            assert_eq!(
                PosteriorEstimate::mcse_sd_matrix(&flat, c, d)
                    .unwrap()
                    .to_bits(),
                mcse_sd_chains(&chains_vec).unwrap().to_bits(),
            );
        }

        // 2. Heavy ties (including -0.0 / +0.0 equivalence) on both even and odd lengths
        for &d in &[100usize, 200, 201] {
            let mut tied = vec![0.0_f64; 4 * d];
            for (i, slot) in tied.iter_mut().enumerate() {
                *slot = match i % 7 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => 1.25,
                    3 => -3.5,
                    4 => 1.25,
                    5 => 4.0,
                    _ => -3.5,
                };
            }
            let got = PosteriorEstimate::ess_bulk_matrix(&tied, 4, d).unwrap();
            let expected = reference_ess_bulk(&tied, 4, d);
            let rel = (got - expected).abs() / expected.abs().max(1.0);
            assert!(
                rel < 1e-12,
                "heavy ties (d={d}): got={got}, expected={expected}"
            );
        }

        // 3. Adversarial 27-bit prefix collision (extreme outliers + tightly clustered core)
        let mut outlier = vec![0.0_f64; 4 * 250];
        for slot in &mut outlier {
            *slot = 1.0 + 1e-11 * test_lcg_normal(&mut state);
        }
        outlier[17] = 1e100;
        outlier[513] = -1e100;
        let got_out = PosteriorEstimate::ess_bulk_matrix(&outlier, 4, 250).unwrap();
        let ref_out = reference_ess_bulk(&outlier, 4, 250);
        assert!(
            (got_out - ref_out).abs() / ref_out.abs().max(1.0) < 1e-12,
            "outlier prefix collision: got={got_out}, expected={ref_out}"
        );

        // 4. V8 stuck chains (distinct constant chains) -> exact 1.0, all-constant -> exact total,
        // and mixed stuck + moving chains match reference (< 1e-12).
        let mut stuck_8x50 = Vec::with_capacity(8 * 50);
        for c in 0..8 {
            stuck_8x50.extend(std::iter::repeat_n((c + 1) as f64, 50));
        }
        assert_eq!(
            PosteriorEstimate::ess_bulk_matrix(&stuck_8x50, 8, 50).unwrap(),
            1.0
        );
        assert_eq!(ess_basic_matrix(&stuck_8x50, 8, 50).unwrap(), 1.0);
        assert!(
            PosteriorEstimate::r_hat_matrix(&stuck_8x50, 8, 50)
                .unwrap()
                .is_infinite()
        );

        let all_const = vec![-0.0_f64; 4 * 100];
        assert_eq!(
            PosteriorEstimate::ess_bulk_matrix(&all_const, 4, 100).unwrap(),
            400.0
        );
        assert_eq!(
            PosteriorEstimate::r_hat_matrix(&all_const, 4, 100).unwrap(),
            1.0
        );

        let mut mixed = stuck_8x50;
        for slot in &mut mixed[..50] {
            *slot = test_lcg_normal(&mut state);
        }
        let got_mix = PosteriorEstimate::ess_bulk_matrix(&mixed, 8, 50).unwrap();
        let ref_mix = reference_ess_bulk(&mixed, 8, 50);
        assert!(
            (got_mix - ref_mix).abs() / ref_mix.abs().max(1.0) < 1e-12,
            "mixed stuck chains: got={got_mix}, expected={ref_mix}"
        );

        // 4b. Direct O(n^2) non-homologous parity for ess_basic_matrix across odd lengths
        // and extreme scales (subnormal 1e-315, 1e-140, 1e140, +1e7 shift, [-1.7e308, 1.7e308]).
        let mut basic_base = vec![0.0_f64; 4 * 101];
        for slot in &mut basic_base {
            *slot = test_lcg_normal(&mut state);
        }
        let direct_ess_basic = |draws: &[f64], nc: usize, nd: usize| -> f64 {
            let half = nd / 2;
            let second_start = nd - half;
            let m = nc * 2;
            let mut split = Vec::with_capacity(m * half);
            for c in 0..nc {
                let base = c * nd;
                split.extend_from_slice(&draws[base..base + half]);
                split.extend_from_slice(&draws[base + second_start..base + nd]);
            }
            let mf = m as f64;
            let nf = half as f64;
            let total_f = (m * half) as f64;
            let mut means = Vec::with_capacity(m);
            let mut mean_acov = vec![0.0_f64; half];
            let mut w_sum = 0.0_f64;
            for c in 0..m {
                let ch = &split[c * half..(c + 1) * half];
                let mu: f64 = ch.iter().sum::<f64>() / nf;
                means.push(mu);
                for h in 0..half {
                    let mut acc = 0.0_f64;
                    for t in 0..(half - h) {
                        acc += (ch[t] - mu) * (ch[t + h] - mu);
                    }
                    let cov = acc / (nf - 1.0);
                    mean_acov[h] += cov / mf;
                    if h == 0 {
                        w_sum += cov;
                    }
                }
            }
            let w = w_sum / mf;
            let gm: f64 = means.iter().sum::<f64>() / mf;
            let b = (nf / (mf - 1.0)) * means.iter().map(|&cm| (cm - gm) * (cm - gm)).sum::<f64>();
            let var_plus = ((nf - 1.0) / nf) * w + (1.0 / nf) * b;
            let mut pairs = Vec::new();
            for k in 0..(half / 2) {
                let p_k = (1.0 - (w - mean_acov[2 * k]) / var_plus)
                    + (1.0 - (w - mean_acov[2 * k + 1]) / var_plus);
                if !p_k.is_finite() || p_k <= 0.0 {
                    break;
                }
                pairs.push(p_k);
            }
            for k in 1..pairs.len() {
                if pairs[k] > pairs[k - 1] {
                    pairs[k] = pairs[k - 1];
                }
            }
            let sum_p: f64 = pairs.iter().sum();
            let tau = (-1.0 + 2.0 * sum_p).max(1.0 / total_f.log10().max(1.0));
            (total_f / tau).clamp(1.0, total_f * total_f.log10().max(1.0))
        };
        let ref_basic = direct_ess_basic(&basic_base, 4, 101);
        let got_basic = ess_basic_matrix(&basic_base, 4, 101).unwrap();
        assert!(
            (got_basic - ref_basic).abs() / ref_basic.max(1.0) < 1e-12,
            "ess_basic O(n^2) parity: got={got_basic}, expected={ref_basic}"
        );
        for &(scale, tol_vs_unquantized) in &[(1e-315_f64, 1e-7), (1e-140, 1e-12), (1e140, 1e-12)] {
            let scaled: Vec<f64> = basic_base.iter().map(|&v| v * scale).collect();
            let got_sc = ess_basic_matrix(&scaled, 4, 101).unwrap();
            // Exact non-homologous parity on the actual IEEE-754-quantized input (even for
            // subnormal `1e-315`, whose binary64 values carry ~28 mantissa bits).
            let rescaled: Vec<f64> = scaled.iter().map(|&v| v / scale).collect();
            let ref_quantized = direct_ess_basic(&rescaled, 4, 101);
            assert!(
                (got_sc - ref_quantized).abs() / ref_quantized.max(1.0) < 1e-12,
                "ess_basic exact quantized parity ({scale:e}): got={got_sc}, ref_q={ref_quantized}"
            );
            assert!(
                (got_sc - ref_basic).abs() / ref_basic.max(1.0) < tol_vs_unquantized,
                "ess_basic scale invariance ({scale:e}): got={got_sc}, ref={ref_basic}"
            );
        }
        let shifted_basic: Vec<f64> = basic_base.iter().map(|&v| 1e7 + v).collect();
        let got_sh = ess_basic_matrix(&shifted_basic, 4, 101).unwrap();
        assert!(
            (got_sh - ref_basic).abs() / ref_basic.max(1.0) < 1e-8,
            "ess_basic shift invariance (+1e7): got={got_sh}, ref={ref_basic}"
        );

        // 5. Validation errors: tiny chains (n_draws < 4), 0 chains, shape mismatch, NaN / Inf
        // (including middle draw on odd n_draws!).
        assert!(matches!(
            PosteriorEstimate::ess_bulk_matrix(&[1.0, 2.0, 3.0], 1, 3),
            Err(SoError::InsufficientObservations {
                required: 4,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            PosteriorEstimate::ess_bulk_matrix(&[], 0, 4),
            Err(SoError::InsufficientObservations {
                required: 1,
                actual: 0,
                ..
            })
        ));
        assert!(matches!(
            PosteriorEstimate::ess_bulk_matrix(&[1.0; 7], 2, 4),
            Err(SoError::DimensionMismatch {
                expected: 8,
                actual: 7,
                ..
            })
        ));
        let mut with_nan_mid = vec![1.0, 2.0, f64::NAN, 4.0, 5.0];
        assert!(matches!(
            PosteriorEstimate::ess_bulk_matrix(&with_nan_mid, 1, 5),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
        with_nan_mid[2] = f64::INFINITY;
        assert!(matches!(
            PosteriorEstimate::ess_bulk_matrix(&with_nan_mid, 1, 5),
            Err(SoError::NonFiniteInput { index: 2, .. })
        ));
    }

    #[test]
    fn posterior_matrix_diagnostics_row_major_matches_col_major_zero_copy() {
        use so_linalg::{mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

        let n_chains = 4_usize;
        let n_draws = 120_usize;
        let mut draws_rm = vec![0.0_f64; n_chains * n_draws];
        for c in 0..n_chains {
            let mut cur = (c as f64 - 1.5) * 0.25;
            for d in 0..n_draws {
                let df = d as f64;
                let cf = (c + 1) as f64;
                cur =
                    0.55 * cur + 0.7 * (df * 0.29 + cf * 0.91).sin() + 0.3 * (df * 0.13 - cf).cos();
                draws_rm[c * n_draws + d] = cur;
            }
        }
        let mut draws_cm = vec![0.0_f64; n_chains * n_draws];
        for d in 0..n_draws {
            for c in 0..n_chains {
                draws_cm[d * n_chains + c] = draws_rm[c * n_draws + d];
            }
        }

        let rm_view = mat_ref_row_major(&draws_rm, n_chains, n_draws).unwrap();
        let cm_view = mat_ref_col_major(&draws_cm, n_chains, n_draws).unwrap();
        let rm_slice = rm_view.try_as_row_major_slice().unwrap();
        let cm_as_rm = mat_to_row_major(cm_view);
        assert_eq!(rm_slice, cm_as_rm.as_slice());

        let rhat_rm = PosteriorEstimate::r_hat_matrix(rm_slice, n_chains, n_draws).unwrap();
        let rhat_cm = PosteriorEstimate::r_hat_matrix(&cm_as_rm, n_chains, n_draws).unwrap();
        assert!(rhat_rm.is_finite() && rhat_rm > 0.95 && rhat_rm < 1.25);
        assert_eq!(rhat_rm.to_bits(), rhat_cm.to_bits());

        let ess_b_rm = PosteriorEstimate::ess_bulk_matrix(rm_slice, n_chains, n_draws).unwrap();
        let ess_b_cm = PosteriorEstimate::ess_bulk_matrix(&cm_as_rm, n_chains, n_draws).unwrap();
        assert!(ess_b_rm.is_finite() && ess_b_rm > 0.0);
        assert_eq!(ess_b_rm.to_bits(), ess_b_cm.to_bits());

        let ess_t_rm = PosteriorEstimate::ess_tail_matrix(rm_slice, n_chains, n_draws).unwrap();
        let ess_t_cm = PosteriorEstimate::ess_tail_matrix(&cm_as_rm, n_chains, n_draws).unwrap();
        assert!(ess_t_rm.is_finite() && ess_t_rm > 0.0);
        assert_eq!(ess_t_rm.to_bits(), ess_t_cm.to_bits());

        let ess_basic_rm = ess_basic_matrix(rm_slice, n_chains, n_draws).unwrap();
        let ess_basic_cm = ess_basic_matrix(&cm_as_rm, n_chains, n_draws).unwrap();
        assert!(ess_basic_rm.is_finite() && ess_basic_rm > 0.0);
        assert_eq!(ess_basic_rm.to_bits(), ess_basic_cm.to_bits());

        let mcse_m_rm = PosteriorEstimate::mcse_mean_matrix(rm_slice, n_chains, n_draws).unwrap();
        let mcse_m_cm = PosteriorEstimate::mcse_mean_matrix(&cm_as_rm, n_chains, n_draws).unwrap();
        assert!(mcse_m_rm.is_finite() && mcse_m_rm > 0.0);
        assert_eq!(mcse_m_rm.to_bits(), mcse_m_cm.to_bits());

        let mcse_s_rm = PosteriorEstimate::mcse_sd_matrix(rm_slice, n_chains, n_draws).unwrap();
        let mcse_s_cm = PosteriorEstimate::mcse_sd_matrix(&cm_as_rm, n_chains, n_draws).unwrap();
        assert!(mcse_s_rm.is_finite() && mcse_s_rm > 0.0);
        assert_eq!(mcse_s_rm.to_bits(), mcse_s_cm.to_bits());
    }
}
