//! Joint Bayesian posterior pairing identity ([`PosteriorDrawPlan`]), composable 2D
//! `(n_chains, n_draws)` posterior quantities ([`PosteriorEstimate`]), and single-source-of-truth
//! 1D chain-matrix convergence/interval diagnostics (Vehtari et al. 2021 split rank-normalized
//! $\hat{R}$, FFT Bulk/Tail ESS, MCSE, ETI, and Chen–Shao shortest contiguous HDI).
//!
//! Shared directly by `so-bayes` (`InferenceData` & `diagnostics`) so zero chain-diagnostic math
//! is duplicated across crates while enforcing nominal `Arc::ptr_eq` pairing discipline.

use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, validate_finite_slice, validate_non_empty};
use so_linalg::{accurate_mean, axpy, scal};
use so_special::{NeumaierSum, autocovariance_fft, norm_ppf};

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

/// Split each chain in half (dropping the middle draw if `n_draws` is odd), yielding
/// a contiguous `(2 * n_chains, n_draws / 2)` row-major matrix.
fn split_chains_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> (Vec<f64>, usize, usize) {
    let half = n_draws / 2;
    let second_start = n_draws - half;
    let m = n_chains * 2;
    let mut out = Vec::with_capacity(m * half);
    for c in 0..n_chains {
        let base = c * n_draws;
        out.extend_from_slice(&draws[base..base + half]);
        out.extend_from_slice(&draws[base + second_start..base + n_draws]);
    }
    (out, m, half)
}

/// Blom rank-normal transformation $z_i = \Phi^{-1}\bigl(\frac{r_i - 3/8}{S + 1/4}\bigr)$
/// using 1-based average ranks for ties across all pooled split chains (Vehtari et al. 2021).
fn rank_normalize_matrix(split: &[f64]) -> Vec<f64> {
    let total = split.len();
    let mut indexed: Vec<(f64, usize)> = split
        .iter()
        .enumerate()
        .map(|(idx, &val)| (val, idx))
        .collect();
    indexed.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = vec![0.0_f64; total];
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
            out[idx] = z;
        }
        i = j;
    }
    out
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

/// Location- and scale-invariant multi-chain Effective Sample Size using
/// `so_special::autocovariance_fft` and Geyer's initial positive + initial monotone
/// sequence (Vehtari et al. 2021 Eq. 10–11).
fn ess_core_matrix(split: &[f64], m: usize, n: usize) -> f64 {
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
    let scaled_global_mean = pre_scale * global_mean;

    let mf = m as f64;
    let nf = n as f64;
    let scale = nf / (nf - 1.0);

    let mut means = Vec::with_capacity(m);
    let mut acovs = Vec::with_capacity(m);
    let mut ch_norm = vec![0.0_f64; n];
    let mut w_acc = NeumaierSum::new();

    for c in 0..m {
        let ch = &split[c * n..(c + 1) * n];
        if ch.iter().all(|&x| x == ch[0]) {
            means.push((pre_scale * ch[0] - scaled_global_mean) / pow2);
            acovs.push(vec![0.0_f64; n]);
            continue;
        }
        for (dst, &x) in ch_norm.iter_mut().zip(ch.iter()) {
            *dst = (pre_scale * x - scaled_global_mean) / pow2;
        }
        let mean = accurate_mean(&ch_norm).unwrap_or(0.0);
        means.push(mean);
        let ac = autocovariance_fft(&ch_norm);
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
        return total;
    }
    if w == 0.0 {
        return if b == 0.0 { total } else { 1.0 };
    }

    let mut mean_acov = vec![0.0_f64; n];
    for ac in &acovs {
        let _ = axpy(scale, ac, &mut mean_acov);
    }
    scal(1.0 / mf, &mut mean_acov);

    let rho_at = |lag: usize| -> f64 { 1.0 - (w - mean_acov[lag]) / var_plus };

    let max_pairs = n / 2;
    let mut pairs = Vec::with_capacity(max_pairs);
    for k in 0..max_pairs {
        let p_k = rho_at(2 * k) + rho_at(2 * k + 1);
        if !p_k.is_finite() || p_k <= 0.0 {
            break;
        }
        pairs.push(p_k);
    }

    if pairs.is_empty() {
        return total;
    }

    for k in 1..pairs.len() {
        if pairs[k] > pairs[k - 1] {
            pairs[k] = pairs[k - 1];
        }
    }

    let sum_p = NeumaierSum::from_slice(&pairs).sum();
    let tau_raw = -1.0 + 2.0 * sum_p;
    let min_tau = 1.0 / total.log10().max(1.0);
    let tau = tau_raw.max(min_tau);
    (total / tau).clamp(1.0, total * total.log10().max(1.0))
}

fn r_hat_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    let (split, m, n) = split_chains_matrix(draws, n_chains, n_draws);
    let r_bulk = split_rhat_core(&rank_normalize_matrix(&split), m, n);

    let mut flat = split.clone();
    flat.sort_by(f64::total_cmp);
    let med = quantile_r7_sorted(&flat, 0.5);
    let half_scale = split.iter().any(|&x| !(x - med).is_finite());
    let folded: Vec<f64> = if half_scale {
        let half_med = 0.5 * med;
        split.iter().map(|&x| (0.5 * x - half_med).abs()).collect()
    } else {
        split.iter().map(|&x| (x - med).abs()).collect()
    };
    let r_tail = split_rhat_core(&rank_normalize_matrix(&folded), m, n);

    Ok(r_bulk.max(r_tail))
}

fn ess_bulk_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    let (split, m, n) = split_chains_matrix(draws, n_chains, n_draws);
    let ranked = rank_normalize_matrix(&split);
    Ok(ess_core_matrix(&ranked, m, n))
}

fn ess_tail_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    let (split, m, n) = split_chains_matrix(draws, n_chains, n_draws);
    let mut flat = split.clone();
    flat.sort_by(f64::total_cmp);
    let q05 = quantile_r7_sorted(&flat, 0.05);
    let q95 = quantile_r7_sorted(&flat, 0.95);

    let ind05: Vec<f64> = split
        .iter()
        .map(|&x| if x <= q05 { 1.0 } else { 0.0 })
        .collect();
    let ind95: Vec<f64> = split
        .iter()
        .map(|&x| if x <= q95 { 1.0 } else { 0.0 })
        .collect();

    Ok(ess_core_matrix(&ind05, m, n).min(ess_core_matrix(&ind95, m, n)))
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

fn mcse_mean_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
    let (max_abs, pre_scale, rms) = normalized_sd_parts(draws);
    if max_abs == 0.0 || rms == 0.0 {
        return Ok(0.0);
    }
    let (split, m, n) = split_chains_matrix(draws, n_chains, n_draws);
    let ess = ess_core_matrix(&split, m, n);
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

fn mcse_sd_matrix(draws: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws, n_chains, n_draws, 4)?;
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
    let (split_sq, m, n) = split_chains_matrix(&sq_norm, n_chains, n_draws);
    let ess_v = ess_core_matrix(&split_sq, m, n);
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

/// Split-chain basic Effective Sample Size on a contiguous row-major `(n_chains, n_draws)`
/// buffer (used by `so-bayes` PSIS-LOO relative efficiency $r_{\text{eff}}$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid inputs.
pub fn ess_basic_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    validate_matrix_shape(draws_row_major, n_chains, n_draws, 4)?;
    let (split, m, n) = split_chains_matrix(draws_row_major, n_chains, n_draws);
    Ok(ess_core_matrix(&split, m, n))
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
    r_hat_matrix(&flat, c, d)
}

/// Vehtari et al. (2021) Rank-Normalized Bulk-ESS over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors if chains are empty, ragged, non-finite, or have fewer than 4 draws.
pub fn ess_bulk_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    ess_bulk_matrix(&flat, c, d)
}

/// Vehtari et al. (2021) Quantile Tail-ESS over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors if chains are empty, ragged, non-finite, or have fewer than 4 draws.
pub fn ess_tail_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    ess_tail_matrix(&flat, c, d)
}

/// Monte Carlo Standard Error of the posterior mean over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors on invalid chain inputs.
pub fn mcse_mean_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    mcse_mean_matrix(&flat, c, d)
}

/// Monte Carlo Standard Error of the posterior standard deviation over per-chain slices `&[Vec<f64>]`.
///
/// # Errors
///
/// Returns validation errors on invalid chain inputs.
pub fn mcse_sd_chains(chains: &[Vec<f64>]) -> SoResult<f64> {
    let (flat, c, d) = flatten_chains_checked(chains, 4)?;
    mcse_sd_matrix(&flat, c, d)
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
}
