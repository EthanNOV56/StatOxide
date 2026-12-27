//! Formal Bayesian Calibration Diagnostics Suite (`ADR-008` §4.2):
//!
//! - **Simulation-Based Calibration ([`sbc_check`], [`sbc_from_draws`], [`sbc_from_ranks`]):**
//!   Talts et al. (2018) rank statistics with exact discrete tie-breaking, chi-squared and
//!   Kolmogorov–Smirnov uniformity tests, and Säilynoja, Bürkner & Vehtari (2022) exact
//!   simultaneous Binomial ECDF-difference envelopes with deterministic `SoRng` streams
//!   (`1T == 4T` bit-identical ranks).
//! - **Leave-One-Out Probability Integral Transform ([`loo_pit`], [`loo_pit_continuous`],
//!   [`loo_pit_discrete`], [`loo_pit_discrete_cdf`]):**
//!   Gabry et al. (2019) PSIS-LOO importance-weighted PIT with Czado–Gneiting–Held (2009)
//!   randomized discrete PIT and exact simultaneous ECDF uniformity diagnostics.
//! - **ESS-Adjusted Benjamini–Hochberg Calibration Test ([`ess_adjusted_bh_test`],
//!   [`ess_adjusted_bh_test_from_draws`]):**
//!   `posteriordb`-style multi-parameter calibration gate testing both posterior means and
//!   posterior second moments in log-space (`log_ndtr`) with mandatory anti-inflation
//!   $\max \hat{R} \le 1.05$ and $\min \text{ESS}_{\text{bulk}} \ge \texttt{min\_ess}$
//!   floors so stuck or low-ESS chains can never falsely pass.

use std::f64::consts::LN_2;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_finite_slice, validate_positive};
use so_infer::ess_basic_matrix;
use so_linalg::accurate_mean;
use so_special::{betainc, betaincc, gammaincc, lgamma, log_ndtr};

use crate::diagnostics::{
    ess_bulk_matrix, mcse_mean_matrix, psis_smooth_log_weights, r_hat_matrix,
};
use crate::mcmc::InferenceData;

// =============================================================================
// Shared Exact Simultaneous Binomial ECDF-Difference Envelope
// (Säilynoja, Bürkner & Vehtari 2022, Statistics and Computing 32:32)
// =============================================================================

/// Exact $\mathbb{P}(\operatorname{Bin}(n, p) \le k)$ using regularized incomplete beta.
#[inline]
fn binom_cdf(k: usize, n: usize, p: f64) -> f64 {
    if k >= n {
        return 1.0;
    }
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    betaincc((k + 1) as f64, (n - k) as f64, p).clamp(0.0, 1.0)
}

/// Exact $\mathbb{P}(\operatorname{Bin}(n, p) \ge k)$ using regularized incomplete beta.
#[inline]
fn binom_sf_inclusive(k: usize, n: usize, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    betainc(k as f64, (n - k + 1) as f64, p).clamp(0.0, 1.0)
}

/// Exact two-sided pointwise Binomial p-value $2 \min(\mathbb{P}(X \le c), \mathbb{P}(X \ge c))$.
#[inline]
fn binom_two_sided_p(c: usize, n: usize, p: f64) -> f64 {
    let lo = binom_cdf(c, n, p);
    let hi = binom_sf_inclusive(c, n, p);
    (2.0 * lo.min(hi)).min(1.0)
}

/// Smallest $k \in \{0..=n\}$ with $\mathbb{P}(\operatorname{Bin}(n, p) \le k) > \text{thresh}$,
/// or `n + 1` if none exists (impossible for `thresh < 1.0`).
fn binom_lower_strict_bound(n: usize, p: f64, thresh: f64) -> usize {
    if thresh <= 0.0 {
        return 0;
    }
    if thresh >= 1.0 {
        return n + 1;
    }
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if binom_cdf(mid, n, p) > thresh {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if binom_cdf(lo, n, p) > thresh {
        lo
    } else {
        n + 1
    }
}

/// Largest $k \in \{0..=n\}$ with $\mathbb{P}(\operatorname{Bin}(n, p) \ge k) > \text{thresh}$,
/// or `None` if none exists.
fn binom_upper_strict_bound(n: usize, p: f64, thresh: f64) -> Option<usize> {
    if thresh <= 0.0 {
        return Some(n);
    }
    if thresh >= 1.0 {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if binom_sf_inclusive(mid, n, p) > thresh {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if binom_sf_inclusive(lo, n, p) > thresh {
        Some(lo)
    } else {
        None
    }
}

/// Exact acceptance interval `[a, b]` for $N_m \sim \operatorname{Bin}(n, z_m)$ satisfying
/// strictly $p_{\text{pt}}(k; n, z_m) > \gamma$ (equivalently both tails $> \gamma / 2$).
/// Returns `None` if the interval is empty.
fn pointwise_strict_band(n: usize, z: f64, gamma: f64) -> Option<(usize, usize)> {
    if gamma >= 1.0 {
        return None;
    }
    let half = 0.5 * gamma;
    let a = binom_lower_strict_bound(n, z, half);
    let b = binom_upper_strict_bound(n, z, half)?;
    if a <= b && b <= n { Some((a, b)) } else { None }
}

/// Exact simultaneous violation probability
/// $\mathbb{P}_{H_0}(\exists m,\; p_{\text{pt}}(N_m; S, z_m) \le \gamma)$
/// that a uniform sample of size `s` exits the pointwise strict $\gamma$-band at one or
/// more interior grid points `0 < grid[0] < grid[1] < ... < grid[M-1] < 1`.
///
/// Computed **directly without `1.0 - stay_prob` cancellation** by summing non-negative
/// first-exit tail probabilities along the exact multinomial-Markov chain
/// $N_m - N_{m-1} \mid (N_{m-1} = i) \sim \operatorname{Bin}\bigl(S - i,\; \frac{z_m - z_{m-1}}{1 - z_{m-1}}\bigr)$
/// (Säilynoja, Bürkner & Vehtari 2022, Algorithm 1). Accurate down to sub-`1e-300` tail
/// probabilities with zero catastrophic cancellation.
fn exact_simultaneous_viol_prob(s: usize, grid: &[f64], gamma: f64) -> f64 {
    if grid.is_empty() || gamma <= 0.0 {
        return 0.0;
    }
    if gamma >= 1.0 {
        return 1.0;
    }

    let mut bands = Vec::with_capacity(grid.len());
    for &z in grid {
        let Some(band) = pointwise_strict_band(s, z, gamma) else {
            return 1.0;
        };
        bands.push(band);
    }

    let (a0, b0) = bands[0];
    let mut viol = 0.0_f64;
    if a0 > 0 {
        viol += binom_cdf(a0 - 1, s, grid[0]);
    }
    if b0 < s {
        viol += binom_sf_inclusive(b0 + 1, s, grid[0]);
    }

    let mut dp = vec![0.0_f64; s + 1];
    let mut next_dp = vec![0.0_f64; s + 1];

    // Step m = 0: surviving mass of N_0 ~ Bin(s, z_0) inside [a0, b0].
    fill_binomial_row_into(s, grid[0], a0, b0, 1.0, &mut dp);
    let mut prev_a = a0;
    let mut prev_b = b0;
    let mut prev_z = grid[0];

    for m in 1..grid.len() {
        let z = grid[m];
        let p_inc = ((z - prev_z) / (1.0 - prev_z)).clamp(0.0, 1.0);
        let (a_cur, b_cur) = bands[m];

        for slot in &mut next_dp[a_cur..=b_cur] {
            *slot = 0.0;
        }

        let mut any_mass = false;
        for (i, &w_i) in dp.iter().enumerate().take(prev_b + 1).skip(prev_a) {
            if w_i <= 0.0 {
                continue;
            }
            if i > b_cur {
                viol += w_i;
                continue;
            }
            let rem = s - i;
            let k_lo = a_cur.saturating_sub(i);
            let k_hi = (b_cur - i).min(rem);
            if k_lo > k_hi {
                viol += w_i;
                continue;
            }
            let mut exit_p = 0.0_f64;
            if k_lo > 0 {
                exit_p += binom_cdf(k_lo - 1, rem, p_inc);
            }
            if k_hi < rem {
                exit_p += binom_sf_inclusive(k_hi + 1, rem, p_inc);
            }
            viol += w_i * exit_p;
            any_mass = true;
            add_binomial_transition(rem, p_inc, k_lo, k_hi, i, w_i, &mut next_dp);
        }
        for slot in &mut dp[prev_a..=prev_b] {
            *slot = 0.0;
        }
        if !any_mass {
            break;
        }
        std::mem::swap(&mut dp, &mut next_dp);
        prev_a = a_cur;
        prev_b = b_cur;
        prev_z = z;
    }

    viol.clamp(0.0, 1.0)
}

#[inline]
fn log_binom_pmf(n: usize, k: usize, p: f64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    if p <= 0.0 {
        return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if p >= 1.0 {
        return if k == n { 0.0 } else { f64::NEG_INFINITY };
    }
    let nf = n as f64;
    let kf = k as f64;
    lgamma(nf + 1.0) - lgamma(kf + 1.0) - lgamma(nf - kf + 1.0)
        + kf * p.ln()
        + (nf - kf) * (-p).ln_1p()
}

/// Accumulate `weight * P(Bin(n, p) == k)` into `dst[offset + k]` for `k in k_lo..=k_hi`
/// using exact mode-anchored recurrence truncated below `1e-18 * peak`.
fn add_binomial_transition(
    n: usize,
    p: f64,
    k_lo: usize,
    k_hi: usize,
    offset: usize,
    weight: f64,
    dst: &mut [f64],
) {
    if k_lo > k_hi || weight <= 0.0 {
        return;
    }
    if n == 0 || p <= 0.0 {
        if k_lo == 0 {
            dst[offset] += weight;
        }
        return;
    }
    if p >= 1.0 {
        if k_lo <= n && n <= k_hi {
            dst[offset + n] += weight;
        }
        return;
    }

    let mode_raw = (((n + 1) as f64) * p).floor() as usize;
    let k0 = mode_raw.clamp(k_lo, k_hi);
    let p0 = log_binom_pmf(n, k0, p).exp();
    if p0 <= 0.0 || !p0.is_finite() {
        return;
    }
    let cutoff = p0 * 1e-18;
    dst[offset + k0] += weight * p0;

    let ratio_up = p / (1.0 - p);
    let mut pk = p0;
    for k in k0..k_hi {
        pk *= ((n - k) as f64) / ((k + 1) as f64) * ratio_up;
        if pk < cutoff {
            break;
        }
        dst[offset + k + 1] += weight * pk;
    }

    let ratio_dn = (1.0 - p) / p;
    let mut pk_dn = p0;
    for k in (k_lo + 1..=k0).rev() {
        pk_dn *= (k as f64) / ((n - k + 1) as f64) * ratio_dn;
        if pk_dn < cutoff {
            break;
        }
        dst[offset + k - 1] += weight * pk_dn;
    }
}

fn fill_binomial_row_into(
    n: usize,
    p: f64,
    k_lo: usize,
    k_hi: usize,
    weight: f64,
    dst: &mut [f64],
) {
    for slot in &mut dst[k_lo..=k_hi] {
        *slot = 0.0;
    }
    add_binomial_transition(n, p, k_lo, k_hi, 0, weight, dst);
}

/// Exact simultaneous ECDF-difference evaluation on cumulative counts `counts[m]` at
/// interior probabilities `grid[m] in (0, 1)`.
struct SimultaneousEcdfEval {
    grid: Vec<f64>,
    ecdf_diff: Vec<f64>,
    envelope_lower: Vec<f64>,
    envelope_upper: Vec<f64>,
    gamma: f64,
    gamma_obs: f64,
    ecdf_p_value: f64,
    pass_simultaneous_envelope: bool,
}

fn eval_simultaneous_ecdf(
    s: usize,
    grid: Vec<f64>,
    counts: &[usize],
    alpha: f64,
) -> SimultaneousEcdfEval {
    let sf = s as f64;
    let m_len = grid.len();
    let mut ecdf_diff = Vec::with_capacity(m_len);
    let mut gamma_obs = 1.0_f64;

    for (&z, &cnt) in grid.iter().zip(counts.iter()) {
        ecdf_diff.push((cnt as f64) / sf - z);
        let p_pt = binom_two_sided_p(cnt, s, z);
        if p_pt < gamma_obs {
            gamma_obs = p_pt;
        }
    }

    // Exact simultaneous p-value: P_{H0}(Gamma <= gamma_obs) computed directly without cancellation.
    let ecdf_p_value = exact_simultaneous_viol_prob(s, &grid, gamma_obs);

    // Bracket gamma_alpha via geometric halving down to f64::MIN_POSITIVE, then refine with
    // 56 bisection steps for 1-ULP resolution across all alpha in (0, 1) (S3).
    let mut hi = 1.0_f64;
    let mut lo = 0.5_f64;
    while lo > f64::MIN_POSITIVE && exact_simultaneous_viol_prob(s, &grid, lo) > alpha {
        hi = lo;
        lo *= 0.5;
    }
    if exact_simultaneous_viol_prob(s, &grid, lo) > alpha {
        lo = 0.0;
    }
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        if exact_simultaneous_viol_prob(s, &grid, mid) <= alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let gamma = lo;

    let mut envelope_lower = Vec::with_capacity(m_len);
    let mut envelope_upper = Vec::with_capacity(m_len);
    let mut pass = true;
    for (&z, &cnt) in grid.iter().zip(counts.iter()) {
        let (a, b) = pointwise_strict_band(s, z, gamma).unwrap_or((0, s));
        envelope_lower.push((a as f64) / sf - z);
        envelope_upper.push((b as f64) / sf - z);
        if cnt < a || cnt > b {
            pass = false;
        }
    }

    SimultaneousEcdfEval {
        grid,
        ecdf_diff,
        envelope_lower,
        envelope_upper,
        gamma,
        gamma_obs,
        ecdf_p_value,
        pass_simultaneous_envelope: pass,
    }
}

/// Stephens (1970) finite-sample adjusted Kolmogorov survival p-value $\mathbb{P}(D_n \ge d)$.
fn ks_uniform_p_value(d_stat: f64, n: usize) -> f64 {
    if d_stat <= 0.0 {
        return 1.0;
    }
    if d_stat >= 1.0 {
        return 0.0;
    }
    let sq_n = (n as f64).sqrt();
    let lam = (sq_n + 0.12 + 0.11 / sq_n) * d_stat;
    if lam <= 0.0 {
        return 1.0;
    }
    let lam2 = lam * lam;
    let mut sum = 0.0_f64;
    for k in 1..=200 {
        let kf = k as f64;
        let term = (-2.0 * kf * kf * lam2).exp();
        if k % 2 == 1 {
            sum += term;
        } else {
            sum -= term;
        }
        if term < 1e-16 {
            break;
        }
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

// =============================================================================
// 1. Simulation-Based Calibration (`sbc_check`, `sbc_from_draws`, `sbc_from_ranks`)
// =============================================================================

/// Configuration for Simulation-Based Calibration ([`sbc_check`], [`sbc_from_draws`], [`sbc_from_ranks`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SbcConfig {
    /// Number of independent SBC simulations $S$ (default `100`; ignored by `sbc_from_draws`/`sbc_from_ranks`).
    pub n_sims: usize,
    /// Optional target number of thinned posterior draws $L$ per simulation (`None` keeps all draws).
    pub n_post_draws: Option<usize>,
    /// Simultaneous envelope significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Maximum number of interior ECDF grid bins for exact DP envelope evaluation (default `64`).
    pub max_eval_bins: usize,
    /// Explicit deterministic seed for bit-reproducible parallel simulation and tie-breaking.
    pub seed: u64,
}

impl Default for SbcConfig {
    fn default() -> Self {
        Self {
            n_sims: 100,
            n_post_draws: None,
            alpha: 0.05,
            max_eval_bins: 64,
            seed: 42,
        }
    }
}

impl SbcConfig {
    fn validate(&self, require_n_sims: bool) -> SoResult<()> {
        if require_n_sims && self.n_sims < 2 {
            return Err(SoError::InsufficientObservations {
                context: "SbcConfig::n_sims".to_owned(),
                required: 2,
                actual: self.n_sims,
            });
        }
        if let Some(l) = self.n_post_draws
            && l == 0
        {
            return Err(SoError::InvalidInput(
                "SbcConfig::n_post_draws must be >= 1 when specified".to_owned(),
            ));
        }
        if !self.alpha.is_finite() || !(0.0 < self.alpha && self.alpha < 1.0) {
            return Err(SoError::InvalidInput(format!(
                "SbcConfig::alpha must lie strictly in (0, 1), got {}",
                self.alpha
            )));
        }
        if self.max_eval_bins < 2 {
            return Err(SoError::InvalidInput(format!(
                "SbcConfig::max_eval_bins must be >= 2, got {}",
                self.max_eval_bins
            )));
        }
        Ok(())
    }
}

/// Per-parameter Simulation-Based Calibration diagnostic result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SbcParamResult {
    /// Parameter name.
    pub name: String,
    /// Simulation rank statistics $R_r \in \{0, \dots, L\}$ (`n_sims` entries).
    pub ranks: Vec<usize>,
    /// Interior uniform evaluation probabilities $z_m \in (0, 1)$.
    pub grid: Vec<f64>,
    /// Empirical CDF difference $\hat{F}_S(z_m) - z_m$.
    pub ecdf_diff: Vec<f64>,
    /// Exact simultaneous $(1 - \alpha)$ lower envelope in ECDF-difference coordinates.
    pub envelope_lower: Vec<f64>,
    /// Exact simultaneous $(1 - \alpha)$ upper envelope in ECDF-difference coordinates.
    pub envelope_upper: Vec<f64>,
    /// Calibrated pointwise Binomial threshold $\gamma_\alpha$ achieving simultaneous $1 - \alpha$ coverage.
    pub gamma: f64,
    /// Observed minimum pointwise two-sided Binomial p-value across `grid`.
    pub gamma_obs: f64,
    /// Exact simultaneous ECDF uniformity p-value (Säilynoja et al. 2022).
    pub ecdf_p_value: f64,
    /// `true` iff every `ecdf_diff[m]` lies inside `[envelope_lower[m], envelope_upper[m]]`.
    pub pass_simultaneous_envelope: bool,
    /// Pearson uniform chi-squared statistic over rank bins.
    pub chi2_stat: f64,
    /// Degrees of freedom for `chi2_stat` (`n_bins - 1`).
    pub chi2_df: usize,
    /// Pearson uniform chi-squared upper-tail p-value.
    pub chi2_p_value: f64,
    /// Kolmogorov–Smirnov uniformity statistic $D_S$.
    pub ks_stat: f64,
    /// Kolmogorov–Smirnov uniformity p-value.
    pub ks_p_value: f64,
}

/// Full Simulation-Based Calibration report returned by [`sbc_check`], [`sbc_from_draws`],
/// and [`sbc_from_ranks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SbcResult {
    /// Number of SBC simulations $S$.
    pub n_sims: usize,
    /// Maximum rank $L$ (total discrete rank bins $K = L + 1$).
    pub max_rank: usize,
    /// Simultaneous envelope significance level $\alpha$.
    pub alpha: f64,
    /// Per-parameter calibration diagnostics.
    pub params: Vec<SbcParamResult>,
    /// Minimum exact simultaneous ECDF uniformity p-value across all parameters.
    pub min_p_value: f64,
    /// `true` iff all parameters remain inside their simultaneous $(1 - \alpha)$ ECDF envelope.
    pub pass_simultaneous_envelope: bool,
    /// Overall calibration pass flag (`pass_simultaneous_envelope`).
    pub passed: bool,
}

/// Evaluate Simulation-Based Calibration directly from precomputed rank matrix
/// `ranks` indexed as `[sim][param]` with entries in `0..=max_rank`.
///
/// # Errors
///
/// Returns [`SoError`] if `ranks` is empty, ragged, has fewer than 2 simulations,
/// `max_rank == 0`, or any rank exceeds `max_rank`.
pub fn sbc_from_ranks(
    ranks: &[Vec<usize>],
    max_rank: usize,
    param_names: Option<Vec<String>>,
    config: &SbcConfig,
) -> SoResult<SbcResult> {
    config.validate(false)?;
    let n_sims = ranks.len();
    if n_sims < 2 {
        return Err(SoError::InsufficientObservations {
            context: "sbc_from_ranks n_sims".to_owned(),
            required: 2,
            actual: n_sims,
        });
    }
    if max_rank == 0 {
        return Err(SoError::InvalidInput(
            "sbc_from_ranks requires max_rank >= 1".to_owned(),
        ));
    }
    let n_params = ranks[0].len();
    if n_params == 0 {
        return Err(SoError::InvalidInput(
            "sbc_from_ranks requires at least 1 parameter".to_owned(),
        ));
    }
    for (s_idx, row) in ranks.iter().enumerate() {
        if row.len() != n_params {
            return Err(SoError::DimensionMismatch {
                context: format!("sbc_from_ranks row {s_idx}"),
                expected: n_params,
                actual: row.len(),
            });
        }
        for (p_idx, &r) in row.iter().enumerate() {
            if r > max_rank {
                return Err(SoError::InvalidInput(format!(
                    "sbc_from_ranks: rank[{s_idx}][{p_idx}] = {r} exceeds max_rank = {max_rank}"
                )));
            }
        }
    }

    let names = match param_names {
        Some(ns) => {
            if ns.len() != n_params {
                return Err(SoError::DimensionMismatch {
                    context: "sbc_from_ranks param_names".to_owned(),
                    expected: n_params,
                    actual: ns.len(),
                });
            }
            ns
        }
        None => (0..n_params).map(|p| format!("param[{p}]")).collect(),
    };

    let k_bins = max_rank + 1;
    // Build exact discrete grid cutoffs b_m in 1..k_bins (strictly increasing), so
    // z_m = b_m / k_bins is exact for Bin(n_sims, z_m).
    let cutoffs: Vec<usize> = if k_bins <= config.max_eval_bins {
        (1..k_bins).collect()
    } else {
        let m = config.max_eval_bins;
        let mut cs = Vec::with_capacity(m - 1);
        for j in 1..m {
            let b = ((j * k_bins) + m / 2) / m;
            let b = b.clamp(1, k_bins - 1);
            if cs.last().copied() != Some(b) {
                cs.push(b);
            }
        }
        cs
    };
    let grid_base: Vec<f64> = cutoffs
        .iter()
        .map(|&b| (b as f64) / (k_bins as f64))
        .collect();

    // Pearson chi-squared bin boundaries partitioning 0..k_bins into `chi2_bins` bins.
    let chi2_bins = k_bins.min((n_sims / 5).max(2)).min(25);
    let mut chi2_edges = Vec::with_capacity(chi2_bins + 1);
    chi2_edges.push(0usize);
    for b in 1..chi2_bins {
        let edge = (b * k_bins) / chi2_bins;
        if edge > *chi2_edges.last().unwrap_or(&0) && edge < k_bins {
            chi2_edges.push(edge);
        }
    }
    chi2_edges.push(k_bins);
    let actual_chi2_bins = chi2_edges.len() - 1;

    let mut params = Vec::with_capacity(n_params);
    let mut min_p_value = 1.0_f64;
    let mut all_pass = true;

    for (p_idx, name) in names.into_iter().enumerate() {
        let p_ranks: Vec<usize> = ranks.iter().map(|row| row[p_idx]).collect();

        // Cumulative counts N_m = #{r : R_r < b_m}
        let mut counts = vec![0usize; cutoffs.len()];
        for &r in &p_ranks {
            for (c_slot, &b) in counts.iter_mut().zip(cutoffs.iter()) {
                if r < b {
                    *c_slot += 1;
                }
            }
        }

        let ecdf = eval_simultaneous_ecdf(n_sims, grid_base.clone(), &counts, config.alpha);
        if ecdf.ecdf_p_value < min_p_value {
            min_p_value = ecdf.ecdf_p_value;
        }
        if !ecdf.pass_simultaneous_envelope {
            all_pass = false;
        }

        // Pearson chi-squared goodness-of-fit against exact bin probabilities.
        let mut obs_bin = vec![0usize; actual_chi2_bins];
        for &r in &p_ranks {
            let b = chi2_edges
                .partition_point(|&e| e <= r)
                .saturating_sub(1)
                .min(actual_chi2_bins - 1);
            obs_bin[b] += 1;
        }
        let mut chi2_stat = 0.0_f64;
        for (b, &ob) in obs_bin.iter().enumerate() {
            let width = (chi2_edges[b + 1] - chi2_edges[b]) as f64;
            let expected = (n_sims as f64) * (width / (k_bins as f64));
            if expected > 0.0 {
                let diff = (ob as f64) - expected;
                chi2_stat += diff * diff / expected;
            }
        }
        let chi2_df = actual_chi2_bins.saturating_sub(1);
        let chi2_p_value = if chi2_df > 0 {
            gammaincc(0.5 * (chi2_df as f64), 0.5 * chi2_stat).clamp(0.0, 1.0)
        } else {
            1.0
        };

        // KS statistic on mid-bin uniformized ranks u_r = (R_r + 0.5) / K.
        let mut u_sorted: Vec<f64> = p_ranks
            .iter()
            .map(|&r| ((r as f64) + 0.5) / (k_bins as f64))
            .collect();
        u_sorted.sort_by(f64::total_cmp);
        let ks_stat = ks_stat_uniform_sorted(&u_sorted);
        let ks_p_value = ks_uniform_p_value(ks_stat, n_sims);

        params.push(SbcParamResult {
            name,
            ranks: p_ranks,
            grid: ecdf.grid,
            ecdf_diff: ecdf.ecdf_diff,
            envelope_lower: ecdf.envelope_lower,
            envelope_upper: ecdf.envelope_upper,
            gamma: ecdf.gamma,
            gamma_obs: ecdf.gamma_obs,
            ecdf_p_value: ecdf.ecdf_p_value,
            pass_simultaneous_envelope: ecdf.pass_simultaneous_envelope,
            chi2_stat,
            chi2_df,
            chi2_p_value,
            ks_stat,
            ks_p_value,
        });
    }

    Ok(SbcResult {
        n_sims,
        max_rank,
        alpha: config.alpha,
        params,
        min_p_value,
        pass_simultaneous_envelope: all_pass,
        passed: all_pass,
    })
}

/// Compute rank statistic for one simulation `(theta_true, post_draws)` using exact
/// randomized tie-breaking ($\operatorname{DiscreteUniform}(0, n_{\text{eq}})$).
fn compute_sim_ranks(
    theta_true: &[f64],
    post_draws: &[Vec<f64>],
    target_l: usize,
    rng: &mut SoRng,
) -> SoResult<Vec<usize>> {
    let n_params = theta_true.len();
    validate_finite_slice("prior_draw", theta_true)?;
    let n_avail = post_draws.len();
    if n_avail < target_l || target_l == 0 {
        return Err(SoError::InsufficientObservations {
            context: "SBC posterior draws per simulation".to_owned(),
            required: target_l.max(1),
            actual: n_avail,
        });
    }
    for (d_idx, draw) in post_draws.iter().enumerate() {
        if draw.len() != n_params {
            return Err(SoError::DimensionMismatch {
                context: format!("SBC posterior draw {d_idx}"),
                expected: n_params,
                actual: draw.len(),
            });
        }
        validate_finite_slice("posterior_draw", draw)?;
    }

    // Deterministic even thinning if target_l < n_avail.
    let mut ranks = Vec::with_capacity(n_params);
    for (p, &true_val) in theta_true.iter().enumerate() {
        let mut n_less = 0usize;
        let mut n_eq = 0usize;
        for step in 0..target_l {
            let draw_idx = if target_l == n_avail {
                step
            } else {
                (step * n_avail) / target_l
            };
            let v = post_draws[draw_idx][p];
            if v < true_val {
                n_less += 1;
            } else if v == true_val {
                n_eq += 1;
            }
        }
        let tie_shift = if n_eq == 0 {
            0
        } else {
            rng.gen_range_usize(n_eq + 1)?
        };
        ranks.push(n_less + tie_shift);
    }
    Ok(ranks)
}

/// Evaluate Simulation-Based Calibration from precomputed prior draws `[n_sims][n_params]`
/// and posterior draws `[n_sims][n_post_draws][n_params]` using deterministic `SoRng`
/// stream splitting for exact randomized tie-breaking (`1T == 4T` bit-identical).
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-finite draws, or insufficient simulations.
pub fn sbc_from_draws(
    prior_draws: &[Vec<f64>],
    posterior_draws: &[Vec<Vec<f64>>],
    param_names: Option<Vec<String>>,
    config: &SbcConfig,
) -> SoResult<SbcResult> {
    config.validate(false)?;
    let n_sims = prior_draws.len();
    if n_sims < 2 {
        return Err(SoError::InsufficientObservations {
            context: "sbc_from_draws n_sims".to_owned(),
            required: 2,
            actual: n_sims,
        });
    }
    if posterior_draws.len() != n_sims {
        return Err(SoError::DimensionMismatch {
            context: "sbc_from_draws prior vs posterior simulation count".to_owned(),
            expected: n_sims,
            actual: posterior_draws.len(),
        });
    }
    let min_avail = posterior_draws.iter().map(Vec::len).min().unwrap_or(0);
    if min_avail == 0 {
        return Err(SoError::InsufficientObservations {
            context: "sbc_from_draws posterior draws per simulation".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let target_l = match config.n_post_draws {
        Some(l) if l <= min_avail => l,
        Some(l) => {
            return Err(SoError::InsufficientObservations {
                context: "sbc_from_draws posterior draws per simulation".to_owned(),
                required: l,
                actual: min_avail,
            });
        }
        None => min_avail,
    };

    let streams = SoRng::seed(config.seed).split_streams(n_sims);
    let ranks: Vec<Vec<usize>> = (0..n_sims)
        .into_par_iter()
        .map(|s| {
            let mut rng = streams[s].clone();
            compute_sim_ranks(&prior_draws[s], &posterior_draws[s], target_l, &mut rng)
        })
        .collect::<SoResult<Vec<_>>>()?;

    sbc_from_ranks(&ranks, target_l, param_names, config)
}

/// Run Simulation-Based Calibration in parallel over `config.n_sims` independent
/// deterministic `SoRng` streams (`1T == 4T` bit-identical ranks per ADR-008 `I3`).
///
/// The user closure `simulate_and_sample(sim_idx, rng)` draws `(theta_true, y_sim)` from
/// the prior predictive distribution, runs the posterior sampler on `y_sim`, and returns
/// `(theta_true, posterior_draws)` where `theta_true.len() == n_params` and
/// `posterior_draws` is `[n_post_draws][n_params]`.
///
/// # Errors
///
/// Returns [`SoError`] if `n_params == 0`, `config` is invalid, or any simulation fails.
pub fn sbc_check<F>(
    n_params: usize,
    param_names: Option<Vec<String>>,
    config: &SbcConfig,
    simulate_and_sample: F,
) -> SoResult<SbcResult>
where
    F: Fn(usize, &mut SoRng) -> SoResult<(Vec<f64>, Vec<Vec<f64>>)> + Sync,
{
    config.validate(true)?;
    if n_params == 0 {
        return Err(SoError::InvalidInput(
            "sbc_check requires n_params >= 1".to_owned(),
        ));
    }
    let n_sims = config.n_sims;
    let sim_streams = SoRng::seed(config.seed).split_streams(n_sims);

    // Run each simulation on its isolated stream; reserve a deterministic child stream
    // for rank tie-breaking so tie-breaking never disturbs user simulation RNG consumption.
    let raw_results: Vec<(Vec<f64>, Vec<Vec<f64>>)> = (0..n_sims)
        .into_par_iter()
        .map(|s| {
            let mut sim_rng = sim_streams[s].split_stream(0);
            let (theta, post) = simulate_and_sample(s, &mut sim_rng)?;
            if theta.len() != n_params {
                return Err(SoError::DimensionMismatch {
                    context: format!("sbc_check sim {s} theta_true"),
                    expected: n_params,
                    actual: theta.len(),
                });
            }
            Ok((theta, post))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let min_avail = raw_results.iter().map(|(_, p)| p.len()).min().unwrap_or(0);
    if min_avail == 0 {
        return Err(SoError::InsufficientObservations {
            context: "sbc_check posterior draws per simulation".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let target_l = match config.n_post_draws {
        Some(l) if l <= min_avail => l,
        Some(l) => {
            return Err(SoError::InsufficientObservations {
                context: "sbc_check posterior draws per simulation".to_owned(),
                required: l,
                actual: min_avail,
            });
        }
        None => min_avail,
    };

    let ranks: Vec<Vec<usize>> = (0..n_sims)
        .into_par_iter()
        .map(|s| {
            let mut tie_rng = sim_streams[s].split_stream(1);
            let (ref theta, ref post) = raw_results[s];
            compute_sim_ranks(theta, post, target_l, &mut tie_rng)
        })
        .collect::<SoResult<Vec<_>>>()?;

    sbc_from_ranks(&ranks, target_l, param_names, config)
}

fn ks_stat_uniform_sorted(u_sorted: &[f64]) -> f64 {
    let n = u_sorted.len();
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let mut d_max = 0.0_f64;
    for (i, &u) in u_sorted.iter().enumerate() {
        let u_c = u.clamp(0.0, 1.0);
        let d_plus = ((i + 1) as f64) / nf - u_c;
        let d_minus = u_c - (i as f64) / nf;
        d_max = d_max.max(d_plus).max(d_minus);
    }
    d_max
}

// =============================================================================
// 2. PSIS-LOO Probability Integral Transform (`loo_pit`)
//    (Gabry et al. 2019; Czado–Gneiting–Held 2009)
// =============================================================================

/// Configuration for PSIS-LOO Probability Integral Transform ([`loo_pit`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LooPitConfig {
    /// Whether outcomes are discrete (enabling Czado–Gneiting–Held randomized PIT; default `false`).
    pub discrete: bool,
    /// Simultaneous ECDF envelope significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Maximum number of interior ECDF evaluation grid points (default `64`).
    pub max_eval_bins: usize,
    /// Deterministic PRNG seed for discrete randomized PIT tie-breaking.
    pub seed: u64,
}

impl Default for LooPitConfig {
    fn default() -> Self {
        Self {
            discrete: false,
            alpha: 0.05,
            max_eval_bins: 64,
            seed: 42,
        }
    }
}

impl LooPitConfig {
    fn validate(&self) -> SoResult<()> {
        if !self.alpha.is_finite() || !(0.0 < self.alpha && self.alpha < 1.0) {
            return Err(SoError::InvalidInput(format!(
                "LooPitConfig::alpha must lie strictly in (0, 1), got {}",
                self.alpha
            )));
        }
        if self.max_eval_bins < 2 {
            return Err(SoError::InvalidInput(format!(
                "LooPitConfig::max_eval_bins must be >= 2, got {}",
                self.max_eval_bins
            )));
        }
        Ok(())
    }
}

/// Result of PSIS-LOO Probability Integral Transform diagnostics ([`loo_pit`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LooPitResult {
    /// Per-observation LOO-PIT values $u_i \in [0, 1]$ (length $N$).
    pub u_values: Vec<f64>,
    /// Per-observation PSIS Pareto tail shape $\hat{k}_i$ (length $N$).
    pub pareto_k: Vec<f64>,
    /// Number of observations with unreliable PSIS weights ($\hat{k}_i > 0.7$ or non-finite).
    pub n_high_pareto_k: usize,
    /// Interior uniform evaluation grid $z_m \in (0, 1)$.
    pub grid: Vec<f64>,
    /// Empirical CDF difference $\hat{F}_N(z_m) - z_m$.
    pub ecdf_diff: Vec<f64>,
    /// Exact simultaneous $(1 - \alpha)$ lower envelope in ECDF-difference coordinates.
    pub envelope_lower: Vec<f64>,
    /// Exact simultaneous $(1 - \alpha)$ upper envelope in ECDF-difference coordinates.
    pub envelope_upper: Vec<f64>,
    /// Calibrated pointwise Binomial threshold $\gamma_\alpha$.
    pub gamma: f64,
    /// Observed minimum pointwise two-sided Binomial p-value across `grid`.
    pub gamma_obs: f64,
    /// Exact simultaneous ECDF uniformity p-value (Säilynoja et al. 2022).
    pub ecdf_p_value: f64,
    /// `true` iff every `ecdf_diff[m]` lies inside `[envelope_lower[m], envelope_upper[m]]`.
    pub pass_simultaneous_envelope: bool,
    /// One-sample Kolmogorov–Smirnov statistic against $\operatorname{Uniform}(0, 1)$.
    pub ks_stat: f64,
    /// Kolmogorov–Smirnov uniformity p-value.
    pub ks_p_value: f64,
}

fn validate_chain_draw_obs(
    name: &str,
    arr: &[Vec<Vec<f64>>],
    expected_shape: Option<(usize, usize, usize)>,
) -> SoResult<(usize, usize, usize)> {
    if arr.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: format!("{name} chains"),
            required: 1,
            actual: 0,
        });
    }
    let n_chains = arr.len();
    let n_draws = arr[0].len();
    if n_draws < 2 {
        return Err(SoError::InsufficientObservations {
            context: format!("{name} draws per chain"),
            required: 2,
            actual: n_draws,
        });
    }
    let n_obs = arr[0][0].len();
    if n_obs == 0 {
        return Err(SoError::InsufficientObservations {
            context: format!("{name} observations"),
            required: 1,
            actual: 0,
        });
    }
    if let Some((ec, ed, eo)) = expected_shape
        && (n_chains != ec || n_draws != ed || n_obs != eo)
    {
        return Err(SoError::DimensionMismatch {
            context: format!("{name} shape (n_chains, n_draws, n_obs)"),
            expected: ec * ed * eo,
            actual: n_chains * n_draws * n_obs,
        });
    }
    for (c, ch) in arr.iter().enumerate() {
        if ch.len() != n_draws {
            return Err(SoError::DimensionMismatch {
                context: format!("{name}[{c}] draws"),
                expected: n_draws,
                actual: ch.len(),
            });
        }
        for (d, row) in ch.iter().enumerate() {
            if row.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("{name}[{c}][{d}] obs"),
                    expected: n_obs,
                    actual: row.len(),
                });
            }
            validate_finite_slice(&format!("{name}[{c}][{d}]"), row)?;
        }
    }
    Ok((n_chains, n_draws, n_obs))
}

fn psis_weights_for_obs(
    log_lik: &[Vec<Vec<f64>>],
    obs: usize,
    n_chains: usize,
    n_draws: usize,
    total_s: usize,
) -> SoResult<(Vec<f64>, f64)> {
    let mut neg_ll = Vec::with_capacity(total_s);
    let mut max_ll = f64::NEG_INFINITY;
    for ch in log_lik {
        for row in ch {
            let v = row[obs];
            neg_ll.push(-v);
            if v > max_ll {
                max_ll = v;
            }
        }
    }
    let r_eff = if n_draws >= 4 {
        let mut lik_flat = Vec::with_capacity(total_s);
        for ch in log_lik {
            for row in ch {
                lik_flat.push((row[obs] - max_ll).exp());
            }
        }
        let ess_l = ess_basic_matrix(&lik_flat, n_chains, n_draws)?;
        (ess_l / (total_s as f64)).clamp(1e-3, 1.0)
    } else {
        1.0
    };
    let (log_w, k_hat) = psis_smooth_log_weights(&neg_ll, r_eff)?;
    let w: Vec<f64> = log_w.into_iter().map(f64::exp).collect();
    Ok((w, k_hat))
}

fn finalize_loo_pit(
    u_values: Vec<f64>,
    pareto_k: Vec<f64>,
    alpha: f64,
    max_eval_bins: usize,
) -> LooPitResult {
    let n_obs = u_values.len();
    let n_high_pareto_k = pareto_k
        .iter()
        .filter(|&&k| !k.is_finite() || k > 0.7)
        .count();

    let m_bins = n_obs.min(max_eval_bins).max(2);
    let grid: Vec<f64> = (1..m_bins).map(|j| (j as f64) / (m_bins as f64)).collect();
    let mut counts = vec![0usize; grid.len()];
    for &u in &u_values {
        for (c_slot, &z) in counts.iter_mut().zip(grid.iter()) {
            if u <= z {
                *c_slot += 1;
            }
        }
    }
    let ecdf = eval_simultaneous_ecdf(n_obs, grid, &counts, alpha);

    let mut u_sorted = u_values.clone();
    u_sorted.sort_by(f64::total_cmp);
    let ks_stat = ks_stat_uniform_sorted(&u_sorted);
    let ks_p_value = ks_uniform_p_value(ks_stat, n_obs);

    LooPitResult {
        u_values,
        pareto_k,
        n_high_pareto_k,
        grid: ecdf.grid,
        ecdf_diff: ecdf.ecdf_diff,
        envelope_lower: ecdf.envelope_lower,
        envelope_upper: ecdf.envelope_upper,
        gamma: ecdf.gamma,
        gamma_obs: ecdf.gamma_obs,
        ecdf_p_value: ecdf.ecdf_p_value,
        pass_simultaneous_envelope: ecdf.pass_simultaneous_envelope,
        ks_stat,
        ks_p_value,
    }
}

/// Compute PSIS-LOO Probability Integral Transform diagnostics for continuous or discrete
/// outcomes according to `config`.
///
/// - `y`: observed outcomes of length $N$.
/// - `y_rep`: posterior predictive draws `[chain][draw][obs]` matching `log_lik` shape.
/// - `log_lik`: pointwise observation log-likelihoods `[chain][draw][obs]`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid shapes, non-finite values, or fewer than 5 total draws.
pub fn loo_pit(
    y: &[f64],
    y_rep: &[Vec<Vec<f64>>],
    log_lik: &[Vec<Vec<f64>>],
    config: &LooPitConfig,
) -> SoResult<LooPitResult> {
    config.validate()?;
    validate_finite_slice("y", y)?;
    let (n_chains, n_draws, n_obs) = validate_chain_draw_obs("log_lik", log_lik, None)?;
    let _ = validate_chain_draw_obs("y_rep", y_rep, Some((n_chains, n_draws, n_obs)))?;
    if y.len() != n_obs {
        return Err(SoError::DimensionMismatch {
            context: "loo_pit y vs log_lik obs".to_owned(),
            expected: n_obs,
            actual: y.len(),
        });
    }
    if n_obs < 2 {
        return Err(SoError::InsufficientObservations {
            context: "loo_pit observations".to_owned(),
            required: 2,
            actual: n_obs,
        });
    }
    let total_s = n_chains * n_draws;
    if total_s < 5 {
        return Err(SoError::InsufficientObservations {
            context: "loo_pit total draws".to_owned(),
            required: 5,
            actual: total_s,
        });
    }

    let streams = if config.discrete {
        Some(SoRng::seed(config.seed).split_streams(n_obs))
    } else {
        None
    };

    let per_obs: Vec<(f64, f64)> = (0..n_obs)
        .into_par_iter()
        .map(|obs| {
            let (weights, k_hat) = psis_weights_for_obs(log_lik, obs, n_chains, n_draws, total_s)?;
            let yi = y[obs];
            let mut w_less = 0.0_f64;
            let mut w_eq = 0.0_f64;
            let mut idx = 0usize;
            for ch in y_rep {
                for row in ch {
                    let yr = row[obs];
                    let w = weights[idx];
                    if yr < yi {
                        w_less += w;
                    } else if yr == yi {
                        w_eq += w;
                    }
                    idx += 1;
                }
            }
            let u = if let Some(ref st) = streams {
                let mut rng = st[obs].clone();
                let v = rng.next_f64();
                (w_less + v * w_eq).clamp(0.0, 1.0)
            } else {
                (w_less + 0.5 * w_eq).clamp(0.0, 1.0)
            };
            Ok((u, k_hat))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let mut u_values = Vec::with_capacity(n_obs);
    let mut pareto_k = Vec::with_capacity(n_obs);
    for (u, k) in per_obs {
        u_values.push(u);
        pareto_k.push(k);
    }

    Ok(finalize_loo_pit(
        u_values,
        pareto_k,
        config.alpha,
        config.max_eval_bins,
    ))
}

/// Convenience entry point for continuous-outcome PSIS-LOO PIT (Gabry et al. 2019).
///
/// # Errors
///
/// Propagates validation errors from [`loo_pit`].
pub fn loo_pit_continuous(
    y: &[f64],
    y_rep: &[Vec<Vec<f64>>],
    log_lik: &[Vec<Vec<f64>>],
    alpha: f64,
) -> SoResult<LooPitResult> {
    let cfg = LooPitConfig {
        discrete: false,
        alpha,
        ..LooPitConfig::default()
    };
    loo_pit(y, y_rep, log_lik, &cfg)
}

/// Convenience entry point for discrete-outcome randomized PSIS-LOO PIT
/// (Czado–Gneiting–Held 2009) from posterior predictive draws `y_rep`.
///
/// # Errors
///
/// Propagates validation errors from [`loo_pit`].
pub fn loo_pit_discrete(
    y: &[f64],
    y_rep: &[Vec<Vec<f64>>],
    log_lik: &[Vec<Vec<f64>>],
    seed: u64,
    alpha: f64,
) -> SoResult<LooPitResult> {
    let cfg = LooPitConfig {
        discrete: true,
        alpha,
        seed,
        ..LooPitConfig::default()
    };
    loo_pit(y, y_rep, log_lik, &cfg)
}

/// Exact analytical-CDF discrete randomized PSIS-LOO PIT (Czado–Gneiting–Held 2009)
/// using per-draw left/right CDF evaluations $F(y_i - 1 \mid \theta^{(s)})$ (`cdf_lower`)
/// and $F(y_i \mid \theta^{(s)})$ (`cdf_upper`), both indexed `[chain][draw][obs]`.
///
/// Computes $u_i = F_{\text{loo}}(y_i - 1) + V_i \cdot (F_{\text{loo}}(y_i) - F_{\text{loo}}(y_i - 1))$
/// with $V_i \stackrel{\text{i.i.d.}}{\sim} \operatorname{Uniform}(0, 1)$ from deterministic `SoRng`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid shapes, non-finite CDFs, CDFs outside `[0, 1]`, or
/// `cdf_lower > cdf_upper`.
pub fn loo_pit_discrete_cdf(
    cdf_lower: &[Vec<Vec<f64>>],
    cdf_upper: &[Vec<Vec<f64>>],
    log_lik: &[Vec<Vec<f64>>],
    seed: u64,
    alpha: f64,
) -> SoResult<LooPitResult> {
    let cfg = LooPitConfig {
        discrete: true,
        alpha,
        seed,
        ..LooPitConfig::default()
    };
    cfg.validate()?;
    let (n_chains, n_draws, n_obs) = validate_chain_draw_obs("log_lik", log_lik, None)?;
    let _ = validate_chain_draw_obs("cdf_lower", cdf_lower, Some((n_chains, n_draws, n_obs)))?;
    let _ = validate_chain_draw_obs("cdf_upper", cdf_upper, Some((n_chains, n_draws, n_obs)))?;
    if n_obs < 2 {
        return Err(SoError::InsufficientObservations {
            context: "loo_pit_discrete_cdf observations".to_owned(),
            required: 2,
            actual: n_obs,
        });
    }
    let total_s = n_chains * n_draws;
    if total_s < 5 {
        return Err(SoError::InsufficientObservations {
            context: "loo_pit_discrete_cdf total draws".to_owned(),
            required: 5,
            actual: total_s,
        });
    }

    let streams = SoRng::seed(seed).split_streams(n_obs);
    let per_obs: Vec<(f64, f64)> = (0..n_obs)
        .into_par_iter()
        .map(|obs| {
            let (weights, k_hat) = psis_weights_for_obs(log_lik, obs, n_chains, n_draws, total_s)?;
            let mut f_lo = 0.0_f64;
            let mut f_hi = 0.0_f64;
            let mut idx = 0usize;
            for (ch_lo, ch_hi) in cdf_lower.iter().zip(cdf_upper.iter()) {
                for (r_lo, r_hi) in ch_lo.iter().zip(ch_hi.iter()) {
                    let lo = r_lo[obs];
                    let hi = r_hi[obs];
                    if !(0.0..=1.0).contains(&lo) || !(0.0..=1.0).contains(&hi) || lo > hi + 1e-12 {
                        return Err(SoError::InvalidInput(format!(
                            "loo_pit_discrete_cdf: invalid CDF bounds [{lo}, {hi}] at obs {obs}"
                        )));
                    }
                    let w = weights[idx];
                    f_lo += w * lo;
                    f_hi += w * hi.max(lo);
                    idx += 1;
                }
            }
            let mut rng = streams[obs].clone();
            let v = rng.next_f64();
            let u = (f_lo + v * (f_hi - f_lo).max(0.0)).clamp(0.0, 1.0);
            Ok((u, k_hat))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let mut u_values = Vec::with_capacity(n_obs);
    let mut pareto_k = Vec::with_capacity(n_obs);
    for (u, k) in per_obs {
        u_values.push(u);
        pareto_k.push(k);
    }
    Ok(finalize_loo_pit(
        u_values,
        pareto_k,
        alpha,
        cfg.max_eval_bins,
    ))
}

// =============================================================================
// 3. ESS-Adjusted Benjamini–Hochberg Calibration Protocol (`ess_adjusted_bh_test`)
//    (`posteriordb` protocol + ADR-008 `N4` mandatory anti-inflation floor)
// =============================================================================

/// Overflow- and underflow-free sample standard deviation (`ddof = 1`) via half-scaled
/// max-deviation normalization across arbitrary `f64` scales (`1e-300..1e300`).
fn scale_safe_sd(xs: &[f64], mean: f64) -> f64 {
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let mut max_half = 0.0_f64;
    for &v in xs {
        let half_dev = (0.5 * v - 0.5 * mean).abs();
        if half_dev > max_half {
            max_half = half_dev;
        }
    }
    if max_half == 0.0 || !max_half.is_finite() {
        return 0.0;
    }
    let inv_max = 1.0 / max_half;
    let mut ss = 0.0_f64;
    for &v in xs {
        let u = (0.5 * v - 0.5 * mean) * inv_max;
        ss += u * u;
    }
    2.0 * max_half * (ss / ((n - 1) as f64)).sqrt()
}

/// Standardize `xs` into dimensionless `u_i = (x_i - center) / scale` without intermediate
/// `x_i - center` overflow when `x_i` and `center` lie near `±f64::MAX`.
fn standardize_slice(xs: &[f64], center: f64, scale: f64) -> Vec<f64> {
    let half_scale = 0.5 * scale;
    xs.iter()
        .map(|&x| {
            let d = x - center;
            if d.is_finite() {
                d / scale
            } else {
                (0.5 * x - 0.5 * center) / half_scale
            }
        })
        .collect()
}

/// Returns `true` iff all retained split-half entries (omitting odd-`n_draws` midpoints,
/// matching `so_infer::PosteriorEstimate::{r_hat_matrix, ess_bulk_matrix}`) are identical.
fn split_halves_are_constant(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> bool {
    let half = n_draws / 2;
    if n_chains == 0 || half == 0 {
        return true;
    }
    let second_start = n_draws - half;
    let first = draws_row_major[0];
    for c in 0..n_chains {
        let base = c * n_draws;
        for &v in &draws_row_major[base..base + half] {
            if v != first {
                return false;
            }
        }
        for &v in &draws_row_major[base + second_start..base + n_draws] {
            if v != first {
                return false;
            }
        }
    }
    true
}

/// Reference posterior moments for one parameter in [`ess_adjusted_bh_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceMoments {
    /// Parameter name matching `InferenceData::param_names`.
    pub name: String,
    /// Reference posterior mean $\mu_{\text{ref}}$.
    pub mean: f64,
    /// Reference posterior standard deviation $\sigma_{\text{ref}} > 0$.
    pub sd: f64,
    /// Optional MCSE of `mean` when reference comes from finite draws (default `0.0`).
    pub mean_mcse: f64,
    /// Optional MCSE of the reference second central moment $\sigma_{\text{ref}}^2$ (default `0.0`).
    pub second_moment_mcse: f64,
    /// Optional dimensionless MCSE of the normalized second moment
    /// $\mathbb{E}[((\theta - \mu_{\text{ref}}) / \sigma_{\text{ref}})^2]$ (overflow/underflow-safe
    /// at extreme scales `1e±170`; populated automatically by [`Self::from_draws_matrix`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized_second_moment_mcse: Option<f64>,
}

impl ReferenceMoments {
    /// Construct exact (zero-MCSE) analytical reference moments `(mean, sd)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `mean` is non-finite or `sd <= 0`.
    pub fn exact(name: impl Into<String>, mean: f64, sd: f64) -> SoResult<Self> {
        if !mean.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "reference mean".to_owned(),
                index: 0,
            });
        }
        validate_positive("reference sd", sd)?;
        Ok(Self {
            name: name.into(),
            mean,
            sd,
            mean_mcse: 0.0,
            second_moment_mcse: 0.0,
            normalized_second_moment_mcse: None,
        })
    }

    /// Estimate reference moments and their scale-safe MCSEs from a rectangular
    /// `(n_chains, n_draws)` row-major draw matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if the draw matrix is invalid or degenerate.
    pub fn from_draws_matrix(
        name: impl Into<String>,
        draws_row_major: &[f64],
        n_chains: usize,
        n_draws: usize,
    ) -> SoResult<Self> {
        let name_s = name.into();
        let mean = accurate_mean(draws_row_major)?;
        let sd = scale_safe_sd(draws_row_major, mean);
        validate_positive(&format!("reference sd for `{name_s}`"), sd)?;
        let u_norm = standardize_slice(draws_row_major, mean, sd);
        let mean_mcse_norm = mcse_mean_matrix(&u_norm, n_chains, n_draws)?;
        let mean_mcse = mean_mcse_norm * sd;
        let w_tilde: Vec<f64> = u_norm.iter().map(|&u| u * u).collect();
        let norm_m2_mcse = mcse_mean_matrix(&w_tilde, n_chains, n_draws)?;
        let raw_m2_mcse = (norm_m2_mcse * sd) * sd;
        let second_moment_mcse = if raw_m2_mcse.is_finite() {
            raw_m2_mcse
        } else {
            0.0
        };
        Ok(Self {
            name: name_s,
            mean,
            sd,
            mean_mcse,
            second_moment_mcse,
            normalized_second_moment_mcse: Some(norm_m2_mcse),
        })
    }
}

/// Configuration for [`ess_adjusted_bh_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BhCalibrationConfig {
    /// Benjamini–Hochberg false discovery rate level $q \in (0, 1)$ (default `0.001`).
    pub q: f64,
    /// Mandatory upper bound on split rank-normalized $\hat{R}$ (default `1.05`).
    pub max_r_hat: f64,
    /// Mandatory anti-inflation lower bound on Bulk-ESS (default `100.0`).
    pub min_ess: f64,
}

impl Default for BhCalibrationConfig {
    fn default() -> Self {
        Self {
            q: 0.001,
            max_r_hat: 1.05,
            min_ess: 100.0,
        }
    }
}

impl BhCalibrationConfig {
    fn validate(&self) -> SoResult<()> {
        if !self.q.is_finite() || !(0.0 < self.q && self.q < 1.0) {
            return Err(SoError::InvalidInput(format!(
                "BhCalibrationConfig::q must lie strictly in (0, 1), got {}",
                self.q
            )));
        }
        if !self.max_r_hat.is_finite() || self.max_r_hat < 1.0 {
            return Err(SoError::InvalidInput(format!(
                "BhCalibrationConfig::max_r_hat must be finite and >= 1.0, got {}",
                self.max_r_hat
            )));
        }
        validate_positive("min_ess", self.min_ess)?;
        Ok(())
    }
}

/// Which moment failed a Benjamini–Hochberg hypothesis test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TestedMoment {
    /// First moment (posterior mean).
    Mean,
    /// Second central moment $\mathbb{E}[(\theta - \mu_{\text{ref}})^2]$.
    SecondMoment,
}

/// Structured reason why [`ess_adjusted_bh_test`] failed calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CalibrationFailure {
    /// Parameter exceeded `max_r_hat`.
    RhatExceeded {
        /// Parameter name.
        param: String,
        /// Observed split $\hat{R}$.
        r_hat: f64,
        /// Configured upper bound.
        max_r_hat: f64,
    },
    /// Parameter fell below the anti-inflation `min_ess` floor.
    InsufficientEss {
        /// Parameter name.
        param: String,
        /// Observed Bulk-ESS.
        ess_bulk: f64,
        /// Configured lower bound.
        min_ess: f64,
    },
    /// Parameter moment was rejected by Benjamini–Hochberg at level `q`.
    BhRejected {
        /// Parameter name.
        param: String,
        /// Moment tested (`Mean` or `SecondMoment`).
        moment: TestedMoment,
        /// ESS-adjusted z-score.
        z_score: f64,
        /// BH-adjusted p-value.
        bh_p_value: f64,
        /// Configured FDR threshold `q`.
        q: f64,
    },
}

/// Per-parameter result row returned by [`ess_adjusted_bh_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BhParamResult {
    /// Parameter name.
    pub name: String,
    /// Candidate posterior mean.
    pub mean: f64,
    /// Candidate posterior standard deviation.
    pub sd: f64,
    /// Reference posterior mean.
    pub ref_mean: f64,
    /// Reference posterior standard deviation.
    pub ref_sd: f64,
    /// Split rank-normalized $\hat{R}$.
    pub r_hat: f64,
    /// Bulk Effective Sample Size.
    pub ess_bulk: f64,
    /// ESS-adjusted z-score for the posterior mean.
    pub z_mean: f64,
    /// ESS-adjusted z-score for the second central moment $(\theta - \mu_{\text{ref}})^2$.
    pub z_second_moment: f64,
    /// Two-sided raw p-value for the posterior mean.
    pub p_mean: f64,
    /// Two-sided raw p-value for the second central moment.
    pub p_second_moment: f64,
    /// BH-adjusted p-value for the posterior mean.
    pub bh_p_mean: f64,
    /// BH-adjusted p-value for the second central moment.
    pub bh_p_second_moment: f64,
    /// Whether the mean hypothesis was rejected at `q`.
    pub mean_rejected: bool,
    /// Whether the second-moment hypothesis was rejected at `q`.
    pub second_moment_rejected: bool,
}

/// Full report returned by [`ess_adjusted_bh_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BhCalibrationResult {
    /// Configured FDR threshold $q$.
    pub q: f64,
    /// Per-parameter detailed statistics.
    pub params: Vec<BhParamResult>,
    /// All $2d$ z-scores (`[z_mean_0, z_m2_0, z_mean_1, z_m2_1, ...]`).
    pub z_scores: Vec<f64>,
    /// All $2d$ raw two-sided p-values.
    pub p_values: Vec<f64>,
    /// All $2d$ Benjamini–Hochberg adjusted p-values.
    pub bh_adjusted_p_values: Vec<f64>,
    /// Total number of BH-FDR rejections out of $2d$ hypotheses.
    pub bh_rejected: usize,
    /// Maximum split $\hat{R}$ across all tested parameters.
    pub max_r_hat: f64,
    /// Minimum Bulk-ESS across all tested parameters.
    pub min_ess_bulk: f64,
    /// Whether $\max \hat{R} \le \texttt{max\_r\_hat}$.
    pub r_hat_passed: bool,
    /// Whether $\min \text{ESS}_{\text{bulk}} \ge \texttt{min\_ess}$.
    pub ess_passed: bool,
    /// Whether `bh_rejected == 0`.
    pub bh_passed: bool,
    /// Overall pass flag (`r_hat_passed && ess_passed && bh_passed`).
    pub passed: bool,
    /// Detailed list of all failed gates (empty iff `passed == true`).
    pub failures: Vec<CalibrationFailure>,
}

/// Compute two-sided log p-value $\ln(2 \Phi(-|z|))$ without tail underflow.
#[inline]
fn two_sided_log_p_from_z(z: f64) -> f64 {
    if !z.is_finite() {
        return f64::NEG_INFINITY;
    }
    (LN_2 + log_ndtr(-z.abs())).min(0.0)
}

/// Run the ESS-adjusted Benjamini–Hochberg calibration test (`posteriordb` protocol)
/// comparing candidate [`InferenceData`] against reference moments across both posterior
/// means and second central moments, enforcing mandatory anti-inflation $\hat{R}$ and
/// Bulk-ESS floors (`ADR-008` `N4`).
///
/// # Errors
///
/// Returns [`SoError`] if `reference` is empty, a parameter is missing from `idata`,
/// `idata` has fewer than 4 draws per chain, or reference moments/config are invalid.
pub fn ess_adjusted_bh_test(
    idata: &InferenceData,
    reference: &[ReferenceMoments],
    config: &BhCalibrationConfig,
) -> SoResult<BhCalibrationResult> {
    config.validate()?;
    if reference.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "ess_adjusted_bh_test reference parameters".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if idata.n_chains == 0 || idata.n_draws < 4 {
        return Err(SoError::InsufficientObservations {
            context: "ess_adjusted_bh_test draws per chain".to_owned(),
            required: 4,
            actual: idata.n_draws,
        });
    }

    let n_chains = idata.n_chains;
    let n_draws = idata.n_draws;
    let d = reference.len();
    let m_hyp = 2 * d;

    struct RawParamStats {
        name: String,
        mean: f64,
        sd: f64,
        ref_mean: f64,
        ref_sd: f64,
        r_hat: f64,
        ess_bulk: f64,
        z_mean: f64,
        z_m2: f64,
        log_p_mean: f64,
        log_p_m2: f64,
    }

    let mut raw_stats = Vec::with_capacity(d);
    let mut log_ps = Vec::with_capacity(m_hyp);
    let mut max_r_hat = 0.0_f64;
    let mut min_ess_bulk = f64::INFINITY;
    let mut failures = Vec::new();

    for ref_m in reference {
        if !ref_m.mean.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: format!("reference mean `{}`", ref_m.name),
                index: 0,
            });
        }
        validate_positive(&format!("reference sd `{}`", ref_m.name), ref_m.sd)?;
        if !ref_m.mean_mcse.is_finite() || ref_m.mean_mcse < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "reference mean_mcse for `{}` must be finite and >= 0",
                ref_m.name
            )));
        }
        if !ref_m.second_moment_mcse.is_finite() || ref_m.second_moment_mcse < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "reference second_moment_mcse for `{}` must be finite and >= 0",
                ref_m.name
            )));
        }

        if let Some(nm2) = ref_m.normalized_second_moment_mcse
            && (!nm2.is_finite() || nm2 < 0.0)
        {
            return Err(SoError::InvalidInput(format!(
                "reference normalized_second_moment_mcse for `{}` must be finite and >= 0",
                ref_m.name
            )));
        }

        let slice = idata.param_slice(&ref_m.name)?;
        let mean = accurate_mean(slice)?;
        let sd = scale_safe_sd(slice, mean);

        // Evaluate both moments in dimensionless units u_i = (theta_i - ref_mean) / ref_sd
        // so extreme scales (1e±170) never overflow or underflow (S1).
        let u_norm = standardize_slice(slice, ref_m.mean, ref_m.sd);
        let u_finite = u_norm.iter().all(|v| v.is_finite());
        let w_tilde: Vec<f64> = u_norm.iter().map(|&u| u * u).collect();
        let w_tilde_finite = u_finite && w_tilde.iter().all(|v| v.is_finite());

        // Scale-safe diagnostic series: use `u_norm` when finite, else center/scale `slice` by `sd`.
        let diag_theta: Vec<f64> = if u_finite {
            u_norm.clone()
        } else if sd > 0.0 {
            standardize_slice(slice, mean, sd)
        } else {
            vec![0.0_f64; slice.len()]
        };

        let rh = r_hat_matrix(&diag_theta, n_chains, n_draws)?;
        let theta_split_const = split_halves_are_constant(&diag_theta, n_chains, n_draws);
        let eb_theta = if sd <= 0.0 || theta_split_const {
            0.0
        } else {
            ess_bulk_matrix(&diag_theta, n_chains, n_draws)?
        };
        let eb_w = if !w_tilde_finite {
            eb_theta
        } else if split_halves_are_constant(&w_tilde, n_chains, n_draws) {
            0.0
        } else {
            ess_bulk_matrix(&w_tilde, n_chains, n_draws)?
        };
        // Both first- and second-moment chains must satisfy the anti-inflation floor (S2 / N4).
        let eb = eb_theta.min(eb_w);

        // Anti-inflation floor checks (ADR-008 N4): non-finite R-hat or ESS also fails.
        if !rh.is_finite() || rh > max_r_hat {
            max_r_hat = if rh.is_finite() { rh } else { f64::INFINITY };
        }
        if !eb.is_finite() || eb < min_ess_bulk {
            min_ess_bulk = if eb.is_finite() { eb } else { 0.0 };
        }
        if !rh.is_finite() || rh > config.max_r_hat {
            failures.push(CalibrationFailure::RhatExceeded {
                param: ref_m.name.clone(),
                r_hat: rh,
                max_r_hat: config.max_r_hat,
            });
        }
        if !eb.is_finite() || eb < config.min_ess {
            failures.push(CalibrationFailure::InsufficientEss {
                param: ref_m.name.clone(),
                ess_bulk: eb,
                min_ess: config.min_ess,
            });
        }

        let z_mean = if !u_finite {
            (mean - ref_m.mean).signum() * f64::INFINITY
        } else {
            let diff_1_norm = accurate_mean(&u_norm)?;
            let mcse_1_norm = mcse_mean_matrix(&u_norm, n_chains, n_draws)?;
            let se_1_norm = mcse_1_norm.hypot(ref_m.mean_mcse / ref_m.sd);
            if se_1_norm > 0.0 && se_1_norm.is_finite() {
                diff_1_norm / se_1_norm
            } else if diff_1_norm == 0.0 {
                0.0
            } else {
                diff_1_norm.signum() * f64::INFINITY
            }
        };

        let ref_m2_mcse_norm = ref_m
            .normalized_second_moment_mcse
            .unwrap_or_else(|| (ref_m.second_moment_mcse / ref_m.sd) / ref_m.sd);
        let z_m2 = if !w_tilde_finite {
            f64::INFINITY
        } else {
            let mean_w_tilde = accurate_mean(&w_tilde)?;
            let diff_2_norm = mean_w_tilde - 1.0;
            let mcse_2_norm = mcse_mean_matrix(&w_tilde, n_chains, n_draws)?;
            let se_2_norm = mcse_2_norm.hypot(ref_m2_mcse_norm);
            if se_2_norm > 0.0 && se_2_norm.is_finite() {
                diff_2_norm / se_2_norm
            } else if diff_2_norm == 0.0 {
                0.0
            } else {
                diff_2_norm.signum() * f64::INFINITY
            }
        };

        let log_p_mean = two_sided_log_p_from_z(z_mean);
        let log_p_m2 = two_sided_log_p_from_z(z_m2);
        log_ps.push(log_p_mean);
        log_ps.push(log_p_m2);

        raw_stats.push(RawParamStats {
            name: ref_m.name.clone(),
            mean,
            sd,
            ref_mean: ref_m.mean,
            ref_sd: ref_m.sd,
            r_hat: rh,
            ess_bulk: eb,
            z_mean,
            z_m2,
            log_p_mean,
            log_p_m2,
        });
    }

    // Log-space Benjamini–Hochberg step-up procedure across all M = 2*d hypotheses.
    let mut order: Vec<usize> = (0..m_hyp).collect();
    order.sort_by(|&a, &b| log_ps[a].total_cmp(&log_ps[b]).then_with(|| a.cmp(&b)));

    let ln_m = (m_hyp as f64).ln();
    let ln_q = config.q.ln();
    let mut bh_log_p = vec![0.0_f64; m_hyp];
    let mut running_min = 0.0_f64;
    for rank_rev in (0..m_hyp).rev() {
        let idx = order[rank_rev];
        let k = (rank_rev + 1) as f64;
        let adj = (log_ps[idx] + ln_m - k.ln()).min(0.0);
        if adj < running_min {
            running_min = adj;
        }
        bh_log_p[idx] = running_min;
    }

    let mut params = Vec::with_capacity(d);
    let mut z_scores = Vec::with_capacity(m_hyp);
    let mut p_values = Vec::with_capacity(m_hyp);
    let mut bh_adjusted_p_values = Vec::with_capacity(m_hyp);
    let mut bh_rejected = 0usize;

    for (j, st) in raw_stats.into_iter().enumerate() {
        let i_mean = 2 * j;
        let i_m2 = 2 * j + 1;

        let p_mean = st.log_p_mean.exp();
        let p_m2 = st.log_p_m2.exp();
        let bh_p_mean = bh_log_p[i_mean].exp();
        let bh_p_m2 = bh_log_p[i_m2].exp();
        let mean_rejected = bh_log_p[i_mean] <= ln_q;
        let m2_rejected = bh_log_p[i_m2] <= ln_q;

        if mean_rejected {
            bh_rejected += 1;
            failures.push(CalibrationFailure::BhRejected {
                param: st.name.clone(),
                moment: TestedMoment::Mean,
                z_score: st.z_mean,
                bh_p_value: bh_p_mean,
                q: config.q,
            });
        }
        if m2_rejected {
            bh_rejected += 1;
            failures.push(CalibrationFailure::BhRejected {
                param: st.name.clone(),
                moment: TestedMoment::SecondMoment,
                z_score: st.z_m2,
                bh_p_value: bh_p_m2,
                q: config.q,
            });
        }

        z_scores.push(st.z_mean);
        z_scores.push(st.z_m2);
        p_values.push(p_mean);
        p_values.push(p_m2);
        bh_adjusted_p_values.push(bh_p_mean);
        bh_adjusted_p_values.push(bh_p_m2);

        params.push(BhParamResult {
            name: st.name,
            mean: st.mean,
            sd: st.sd,
            ref_mean: st.ref_mean,
            ref_sd: st.ref_sd,
            r_hat: st.r_hat,
            ess_bulk: st.ess_bulk,
            z_mean: st.z_mean,
            z_second_moment: st.z_m2,
            p_mean,
            p_second_moment: p_m2,
            bh_p_mean,
            bh_p_second_moment: bh_p_m2,
            mean_rejected,
            second_moment_rejected: m2_rejected,
        });
    }

    let r_hat_passed = max_r_hat.is_finite() && max_r_hat <= config.max_r_hat;
    let ess_passed = min_ess_bulk.is_finite() && min_ess_bulk >= config.min_ess;
    let bh_passed = bh_rejected == 0;
    let passed = r_hat_passed && ess_passed && bh_passed;

    Ok(BhCalibrationResult {
        q: config.q,
        params,
        z_scores,
        p_values,
        bh_adjusted_p_values,
        bh_rejected,
        max_r_hat,
        min_ess_bulk,
        r_hat_passed,
        ess_passed,
        bh_passed,
        passed,
        failures,
    })
}

/// Convenience entry point computing [`ReferenceMoments`] directly from a reference
/// [`InferenceData`] (e.g., long golden NUTS/posteriordb draws) and running
/// [`ess_adjusted_bh_test`] across all shared parameters.
///
/// # Errors
///
/// Propagates errors from [`ReferenceMoments::from_draws_matrix`] or [`ess_adjusted_bh_test`].
pub fn ess_adjusted_bh_test_from_draws(
    candidate: &InferenceData,
    reference: &InferenceData,
    param_names: Option<&[&str]>,
    config: &BhCalibrationConfig,
) -> SoResult<BhCalibrationResult> {
    let names: Vec<String> = match param_names {
        Some(ns) => ns.iter().map(|&s| s.to_owned()).collect(),
        None => reference.param_names.clone(),
    };
    let mut ref_moments = Vec::with_capacity(names.len());
    for name in &names {
        let slice = reference.param_slice(name)?;
        ref_moments.push(ReferenceMoments::from_draws_matrix(
            name.clone(),
            slice,
            reference.n_chains,
            reference.n_draws,
        )?);
    }
    ess_adjusted_bh_test(candidate, &ref_moments, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcmc::SampleStats;
    use so_dist::{ContinuousDist, DiscreteDist, Normal, Poisson};

    fn make_idata_from_chains(
        param_names: Vec<String>,
        chains_by_param: Vec<Vec<Vec<f64>>>,
    ) -> InferenceData {
        let n_params = param_names.len();
        let n_chains = chains_by_param[0].len();
        let n_draws = chains_by_param[0][0].len();
        let mut draws = vec![vec![vec![0.0; n_params]; n_draws]; n_chains];
        for p in 0..n_params {
            for c in 0..n_chains {
                for d in 0..n_draws {
                    draws[c][d][p] = chains_by_param[p][c][d];
                }
            }
        }
        let unc = draws.clone();
        let stats = SampleStats {
            lp: vec![vec![0.0; n_draws]; n_chains],
            energy: vec![vec![1.0; n_draws]; n_chains],
            diverging: vec![vec![false; n_draws]; n_chains],
            tree_depth: vec![vec![1; n_draws]; n_chains],
            step_size: vec![vec![0.1; n_draws]; n_chains],
            accept_stat: vec![vec![0.8; n_draws]; n_chains],
            n_leapfrog: vec![vec![4; n_draws]; n_chains],
        };
        InferenceData::from_parts(
            param_names,
            n_params,
            n_chains,
            n_draws,
            0,
            draws,
            unc,
            stats,
            None,
            Some(1),
            "test",
        )
        .expect("construct InferenceData")
    }

    #[test]
    fn sbc_check_calibrated_conjugate_normal_and_1t_4t_determinism_i3() {
        // Exact conjugate Normal-Normal model:
        // Prior: theta ~ N(0, 1); Likelihood: y_1..y_m ~ N(theta, sigma^2), sigma = 1, m = 5.
        // Exact posterior: theta | y ~ N(sum(y) / (m + 1), 1 / (m + 1)).
        let cfg = SbcConfig {
            n_sims: 200,
            n_post_draws: Some(39),
            alpha: 0.05,
            max_eval_bins: 40,
            seed: 202604,
        };
        let sim_fn = |_sim_idx: usize, rng: &mut SoRng| -> SoResult<(Vec<f64>, Vec<Vec<f64>>)> {
            let theta_true = rng.standard_normal();
            let m = 5usize;
            let mut sum_y = 0.0_f64;
            for _ in 0..m {
                sum_y += theta_true + rng.standard_normal();
            }
            let post_var = 1.0 / ((m + 1) as f64);
            let post_mean = sum_y * post_var;
            let post_sd = post_var.sqrt();
            let post_draws: Vec<Vec<f64>> = (0..39)
                .map(|_| vec![post_mean + post_sd * rng.standard_normal()])
                .collect();
            Ok((vec![theta_true], post_draws))
        };

        let res_default =
            sbc_check(1, Some(vec!["theta".to_owned()]), &cfg, sim_fn).expect("sbc calibrated");
        assert!(
            res_default.passed,
            "calibrated conjugate Normal SBC should pass envelope; ecdf_p={}, chi2_p={}, ks_p={}",
            res_default.params[0].ecdf_p_value,
            res_default.params[0].chi2_p_value,
            res_default.params[0].ks_p_value
        );
        assert!(res_default.pass_simultaneous_envelope);
        assert!(res_default.min_p_value > 0.05);

        // ADR-008 Invariance I3: 1T == 4T bit-identical ranks & statistics
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1T pool");
        let pool_4t = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("4T pool");
        let r1 = pool_1t
            .install(|| sbc_check(1, Some(vec!["theta".to_owned()]), &cfg, sim_fn))
            .expect("1T sbc");
        let r4 = pool_4t
            .install(|| sbc_check(1, Some(vec!["theta".to_owned()]), &cfg, sim_fn))
            .expect("4T sbc");
        assert_eq!(r1.params[0].ranks, r4.params[0].ranks);
        assert_eq!(
            r1.params[0].ecdf_p_value.to_bits(),
            r4.params[0].ecdf_p_value.to_bits()
        );
    }

    #[test]
    fn sbc_check_catches_misspecified_and_biased_models_n7() {
        let cfg = SbcConfig {
            n_sims: 250,
            n_post_draws: Some(39),
            alpha: 0.05,
            max_eval_bins: 40,
            seed: 999,
        };

        // (a) Deliberately biased sampler (+0.6 shift)
        let res_bias = sbc_check(1, Some(vec!["theta".to_owned()]), &cfg, |_, rng| {
            let theta_true = rng.standard_normal();
            let sum_y: f64 = (0..5).map(|_| theta_true + rng.standard_normal()).sum();
            let post_mean = sum_y / 6.0 + 0.6;
            let post_sd = (1.0_f64 / 6.0).sqrt();
            let post = (0..39)
                .map(|_| vec![post_mean + post_sd * rng.standard_normal()])
                .collect();
            Ok((vec![theta_true], post))
        })
        .expect("biased sbc");
        assert!(!res_bias.pass_simultaneous_envelope);
        assert!(
            res_bias.min_p_value < 0.001,
            "N7 biased SBC expected p < 0.001, got {}",
            res_bias.min_p_value
        );

        // (b) Deliberately overdispersed / underconfident posterior (2.5x true SD)
        let res_over = sbc_check(1, Some(vec!["theta".to_owned()]), &cfg, |_, rng| {
            let theta_true = rng.standard_normal();
            let sum_y: f64 = (0..5).map(|_| theta_true + rng.standard_normal()).sum();
            let post_mean = sum_y / 6.0;
            let post_sd = 2.5 * (1.0_f64 / 6.0).sqrt();
            let post = (0..39)
                .map(|_| vec![post_mean + post_sd * rng.standard_normal()])
                .collect();
            Ok((vec![theta_true], post))
        })
        .expect("overdispersed sbc");
        assert!(!res_over.pass_simultaneous_envelope);
        assert!(
            res_over.min_p_value < 0.001,
            "N7 overdispersed SBC expected p < 0.001, got {}",
            res_over.min_p_value
        );
    }

    #[test]
    fn sbc_discrete_tie_breaking_is_uniform() {
        // Degenerate discrete constant distribution: theta == post_draw == 0 always.
        // Exact DiscreteUniform(0, L) tie-breaking MUST produce uniform ranks!
        let n_sims = 300;
        let l = 19;
        let prior = vec![vec![0.0]; n_sims];
        let post = vec![vec![vec![0.0]; l]; n_sims];
        let cfg = SbcConfig {
            alpha: 0.05,
            seed: 12345,
            ..SbcConfig::default()
        };
        let res = sbc_from_draws(&prior, &post, Some(vec!["d".to_owned()]), &cfg)
            .expect("discrete tie sbc");
        assert!(
            res.pass_simultaneous_envelope,
            "exact discrete tie-breaking must be uniform, p={}",
            res.min_p_value
        );
    }

    #[test]
    fn loo_pit_calibrated_normal_and_poisson_vs_misspecified_n7() {
        let mut rng = SoRng::seed(4242);
        let n_obs = 120;
        let n_chains = 2;
        let n_draws = 150;

        // 1. Calibrated continuous Normal: y_i ~ N(0, 1), posterior draws mu_s ~ N(0, 1/n)
        let y_norm: Vec<f64> = (0..n_obs).map(|_| rng.standard_normal()).collect();
        let mu_hat = accurate_mean(&y_norm).expect("mean");
        let post_sd = (1.0 / (n_obs as f64)).sqrt();
        let mut y_rep_norm = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        let mut ll_norm = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        for c in 0..n_chains {
            for d in 0..n_draws {
                let mu_s = mu_hat + post_sd * rng.standard_normal();
                let dist = Normal::new(mu_s, 1.0).expect("norm");
                for i in 0..n_obs {
                    y_rep_norm[c][d][i] = dist.sample(&mut rng);
                    ll_norm[c][d][i] = dist.log_pdf(y_norm[i]);
                }
            }
        }
        let pit_cal = loo_pit_continuous(&y_norm, &y_rep_norm, &ll_norm, 0.05)
            .expect("calibrated normal loo_pit");
        assert!(
            pit_cal.pass_simultaneous_envelope,
            "calibrated Normal LOO-PIT failed envelope: p={}",
            pit_cal.ecdf_p_value
        );

        // 2. Calibrated discrete Poisson: y_i ~ Poisson(4.0)
        let pois_true = Poisson::new(4.0).expect("pois");
        let y_pois: Vec<f64> = (0..n_obs)
            .map(|_| pois_true.sample(&mut rng) as f64)
            .collect();
        let lam_hat = accurate_mean(&y_pois).expect("mean pois");
        let mut y_rep_p = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        let mut ll_p = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        let mut cdf_lo = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        let mut cdf_hi = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        for c in 0..n_chains {
            for d in 0..n_draws {
                let lam_s = (lam_hat + 0.1 * rng.standard_normal()).max(0.2);
                let dist = Poisson::new(lam_s).expect("pois");
                for i in 0..n_obs {
                    let yi = y_pois[i] as i64;
                    y_rep_p[c][d][i] = dist.sample(&mut rng) as f64;
                    ll_p[c][d][i] = dist.log_pmf(yi);
                    cdf_lo[c][d][i] = if yi == 0 { 0.0 } else { dist.cdf(yi - 1) };
                    cdf_hi[c][d][i] = dist.cdf(yi);
                }
            }
        }
        let pit_pois = loo_pit_discrete(&y_pois, &y_rep_p, &ll_p, 777, 0.05)
            .expect("calibrated poisson loo_pit");
        assert!(
            pit_pois.pass_simultaneous_envelope,
            "calibrated Poisson LOO-PIT failed envelope: p={}",
            pit_pois.ecdf_p_value
        );
        let pit_pois_cdf = loo_pit_discrete_cdf(&cdf_lo, &cdf_hi, &ll_p, 777, 0.05)
            .expect("calibrated poisson cdf loo_pit");
        assert!(
            pit_pois_cdf.pass_simultaneous_envelope,
            "calibrated Poisson analytical-CDF LOO-PIT failed envelope: p={}",
            pit_pois_cdf.ecdf_p_value
        );

        // 3. Misspecified overdispersed model (N7): true y ~ N(0, 3.0^2), fitted model assumes sigma = 0.8
        let y_wide: Vec<f64> = (0..n_obs).map(|_| 3.0 * rng.standard_normal()).collect();
        let mut y_rep_bad = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        let mut ll_bad = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        for c in 0..n_chains {
            for d in 0..n_draws {
                let mu_s = 0.05 * rng.standard_normal();
                let dist = Normal::new(mu_s, 0.8).expect("narrow norm");
                for i in 0..n_obs {
                    y_rep_bad[c][d][i] = dist.sample(&mut rng);
                    ll_bad[c][d][i] = dist.log_pdf(y_wide[i]);
                }
            }
        }
        let pit_bad =
            loo_pit_continuous(&y_wide, &y_rep_bad, &ll_bad, 0.05).expect("misspecified loo_pit");
        assert!(!pit_bad.pass_simultaneous_envelope);
        assert!(
            pit_bad.ecdf_p_value < 0.001,
            "N7 misspecified LOO-PIT expected p < 0.001, got {}",
            pit_bad.ecdf_p_value
        );
    }

    #[test]
    fn ess_adjusted_bh_test_calibrated_vs_biased_and_stuck_chains_n4() {
        let mut rng = SoRng::seed(314159);
        let n_chains = 4;
        let n_draws = 500;
        let refs = vec![
            ReferenceMoments::exact("alpha", 1.5, 0.4).expect("ref alpha"),
            ReferenceMoments::exact("beta", -0.8, 1.2).expect("ref beta"),
        ];
        let cfg = BhCalibrationConfig::default();

        // 1. Calibrated i.i.d. chains -> PASS at q = 0.001
        let mut ch_a = Vec::with_capacity(n_chains);
        let mut ch_b = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            ch_a.push(
                (0..n_draws)
                    .map(|_| 1.5 + 0.4 * rng.standard_normal())
                    .collect(),
            );
            ch_b.push(
                (0..n_draws)
                    .map(|_| -0.8 + 1.2 * rng.standard_normal())
                    .collect(),
            );
        }
        let id_ok = make_idata_from_chains(
            vec!["alpha".to_owned(), "beta".to_owned()],
            vec![ch_a, ch_b],
        );
        let res_ok = ess_adjusted_bh_test(&id_ok, &refs, &cfg).expect("calibrated bh");
        assert!(
            res_ok.passed,
            "calibrated chains failed: {:?}",
            res_ok.failures
        );
        assert_eq!(res_ok.bh_rejected, 0);
        assert!(res_ok.max_r_hat <= 1.05);
        assert!(res_ok.min_ess_bulk >= 100.0);

        // 2. Deliberately biased chains (+0.25 shift on alpha) -> FAIL with BhRejected (N4)
        let mut ch_a_bias = Vec::with_capacity(n_chains);
        let mut ch_b_ok = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            ch_a_bias.push(
                (0..n_draws)
                    .map(|_| 1.75 + 0.4 * rng.standard_normal())
                    .collect(),
            );
            ch_b_ok.push(
                (0..n_draws)
                    .map(|_| -0.8 + 1.2 * rng.standard_normal())
                    .collect(),
            );
        }
        let id_bias = make_idata_from_chains(
            vec!["alpha".to_owned(), "beta".to_owned()],
            vec![ch_a_bias, ch_b_ok],
        );
        let res_bias = ess_adjusted_bh_test(&id_bias, &refs, &cfg).expect("biased bh");
        assert!(!res_bias.passed);
        assert!(!res_bias.bh_passed);
        assert!(res_bias.bh_rejected >= 1);
        assert!(res_bias.failures.iter().any(|f| matches!(
            f,
            CalibrationFailure::BhRejected {
                param,
                moment: TestedMoment::Mean,
                ..
            } if param == "alpha"
        )));

        // 3. Deliberately stuck / low-ESS chains (huge MCSE trying to cheat z-score) -> FAIL (N4)
        // Each chain is stuck near a different constant with tiny jitter (ESS ~ 4, R-hat >> 1.05).
        let offsets = [-0.5, -0.15, 0.15, 0.5];
        let mut ch_a_stuck = Vec::with_capacity(n_chains);
        let mut ch_b_stuck = Vec::with_capacity(n_chains);
        for &off in &offsets {
            ch_a_stuck.push(
                (0..n_draws)
                    .map(|_| 1.5 + off + 1e-4 * rng.standard_normal())
                    .collect(),
            );
            ch_b_stuck.push(
                (0..n_draws)
                    .map(|_| -0.8 + off + 1e-4 * rng.standard_normal())
                    .collect(),
            );
        }
        let id_stuck = make_idata_from_chains(
            vec!["alpha".to_owned(), "beta".to_owned()],
            vec![ch_a_stuck, ch_b_stuck],
        );
        let res_stuck = ess_adjusted_bh_test(&id_stuck, &refs, &cfg).expect("stuck bh");
        assert!(
            !res_stuck.passed,
            "stuck low-ESS chains MUST fail calibration (N4)"
        );
        assert!(!res_stuck.r_hat_passed || !res_stuck.ess_passed);
        assert!(res_stuck.failures.iter().any(|f| matches!(
            f,
            CalibrationFailure::InsufficientEss { .. } | CalibrationFailure::RhatExceeded { .. }
        )));

        // 4. Completely frozen constant chain at exact ref_mean -> FAIL (N4)
        let id_frozen = make_idata_from_chains(
            vec!["alpha".to_owned(), "beta".to_owned()],
            vec![
                vec![vec![1.5; n_draws]; n_chains],
                vec![vec![-0.8; n_draws]; n_chains],
            ],
        );
        let res_frozen = ess_adjusted_bh_test(&id_frozen, &refs, &cfg).expect("frozen bh");
        assert!(!res_frozen.passed);
        assert!(!res_frozen.ess_passed);
        assert_eq!(res_frozen.min_ess_bulk, 0.0);

        // 5. ess_adjusted_bh_test_from_draws between two independent calibrated runs -> PASS
        let mut ch_a2 = Vec::with_capacity(n_chains);
        let mut ch_b2 = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            ch_a2.push(
                (0..n_draws)
                    .map(|_| 1.5 + 0.4 * rng.standard_normal())
                    .collect(),
            );
            ch_b2.push(
                (0..n_draws)
                    .map(|_| -0.8 + 1.2 * rng.standard_normal())
                    .collect(),
            );
        }
        let id_ref = make_idata_from_chains(
            vec!["alpha".to_owned(), "beta".to_owned()],
            vec![ch_a2, ch_b2],
        );
        let res_pair =
            ess_adjusted_bh_test_from_draws(&id_ok, &id_ref, None, &cfg).expect("from_draws bh");
        assert!(
            res_pair.passed,
            "paired calibrated draws failed: {:?}",
            res_pair.failures
        );
    }

    #[test]
    fn simultaneous_ecdf_envelope_exact_calibration_and_consistency() {
        // Verify Säilynoja et al. (2022) exact simultaneous envelope Type-I error rate
        // across 250 independent uniform rank datasets at alpha = 0.05.
        let mut rng = SoRng::seed(8888);
        let n_trials = 250usize;
        let s = 80usize;
        let max_rank = 19usize;
        let cfg = SbcConfig {
            alpha: 0.05,
            max_eval_bins: 20,
            ..SbcConfig::default()
        };
        let mut n_reject = 0usize;
        for _ in 0..n_trials {
            let ranks: Vec<Vec<usize>> = (0..s)
                .map(|_| vec![rng.gen_range_usize(max_rank + 1).expect("rank")])
                .collect();
            let res = sbc_from_ranks(&ranks, max_rank, None, &cfg).expect("sbc_from_ranks");
            let p_res = &res.params[0];
            assert_eq!(
                p_res.pass_simultaneous_envelope,
                p_res.ecdf_p_value > cfg.alpha,
                "envelope flag must agree with exact ecdf_p_value > alpha (p={})",
                p_res.ecdf_p_value
            );
            if !p_res.pass_simultaneous_envelope {
                n_reject += 1;
            }
        }
        let rate = (n_reject as f64) / (n_trials as f64);
        assert!(
            rate <= 0.10,
            "simultaneous envelope empirical Type-I error rate {rate} too high for alpha=0.05"
        );
    }

    #[test]
    fn round1_s1_s2_s3_extreme_scales_split_frozen_and_small_alpha_envelope() {
        let mut rng = SoRng::seed(202612);
        let n_chains = 4;
        let n_draws = 500;
        let cfg = BhCalibrationConfig::default();

        // S1c: Calibrated i.i.d. draws at scale 1e160 must PASS without overflow
        let mut ch_hi = Vec::with_capacity(n_chains);
        let mut ch_hi_ref = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            ch_hi.push(
                (0..n_draws)
                    .map(|_| 1e160 * rng.standard_normal())
                    .collect(),
            );
            ch_hi_ref.push(
                (0..n_draws)
                    .map(|_| 1e160 * rng.standard_normal())
                    .collect(),
            );
        }
        let id_hi = make_idata_from_chains(vec!["theta".to_owned()], vec![ch_hi]);
        let id_hi_ref = make_idata_from_chains(vec!["theta".to_owned()], vec![ch_hi_ref]);
        let ref_hi = vec![ReferenceMoments::exact("theta", 0.0, 1e160).expect("ref 1e160")];
        let res_hi = ess_adjusted_bh_test(&id_hi, &ref_hi, &cfg).expect("S1c 1e160 exact");
        assert!(
            res_hi.passed,
            "S1c 1e160 calibrated failed: {:?}",
            res_hi.failures
        );
        let res_hi_pair = ess_adjusted_bh_test_from_draws(&id_hi, &id_hi_ref, None, &cfg)
            .expect("S1c 1e160 from_draws");
        assert!(
            res_hi_pair.passed,
            "S1c 1e160 from_draws failed: {:?}",
            res_hi_pair.failures
        );

        // S1d: Calibrated i.i.d. draws at scale 1e-170 must PASS, and 10x wrong SD must FAIL
        let mut ch_lo = Vec::with_capacity(n_chains);
        let mut ch_lo_bad = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            ch_lo.push(
                (0..n_draws)
                    .map(|_| 1e-170 * rng.standard_normal())
                    .collect(),
            );
            ch_lo_bad.push(
                (0..n_draws)
                    .map(|_| 1e-169 * rng.standard_normal())
                    .collect(),
            );
        }
        let id_lo = make_idata_from_chains(vec!["theta".to_owned()], vec![ch_lo]);
        let id_lo_bad = make_idata_from_chains(vec!["theta".to_owned()], vec![ch_lo_bad]);
        let ref_lo = vec![ReferenceMoments::exact("theta", 0.0, 1e-170).expect("ref 1e-170")];
        let res_lo = ess_adjusted_bh_test(&id_lo, &ref_lo, &cfg).expect("S1d 1e-170 calibrated");
        assert!(
            res_lo.passed,
            "S1d 1e-170 calibrated falsely failed: {:?}",
            res_lo.failures
        );
        let res_lo_bad = ess_adjusted_bh_test(&id_lo_bad, &ref_lo, &cfg).expect("S1d 1e-170 bad");
        assert!(!res_lo_bad.passed && res_lo_bad.bh_rejected >= 1);

        // S2a: Odd-n_draws split-half frozen chain (only midpoint differs) MUST fail InsufficientEss
        let odd_n = 201usize;
        let c_val = 1.0 / 200.0_f64.sqrt();
        let d_val = -200.0_f64.sqrt();
        let mut frozen_mid_ch = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            let mut row = vec![c_val; odd_n];
            row[100] = d_val;
            frozen_mid_ch.push(row);
        }
        let id_odd_frozen = make_idata_from_chains(vec!["theta".to_owned()], vec![frozen_mid_ch]);
        let ref_std = vec![ReferenceMoments::exact("theta", 0.0, 1.0).expect("ref std")];
        let res_odd = ess_adjusted_bh_test(&id_odd_frozen, &ref_std, &cfg).expect("S2a odd frozen");
        assert!(!res_odd.passed, "S2a odd-midpoint frozen chain must fail!");
        assert!(!res_odd.ess_passed);
        assert!(
            res_odd
                .failures
                .iter()
                .any(|f| matches!(f, CalibrationFailure::InsufficientEss { .. }))
        );

        // S2b: Two-point constant-modulus {-1, +1} chain has zero second-moment variance -> MUST fail
        let mut ch_twopt = Vec::with_capacity(n_chains);
        for _ in 0..n_chains {
            ch_twopt.push(
                (0..n_draws)
                    .map(|_| if rng.next_f64() < 0.5 { -1.0 } else { 1.0 })
                    .collect(),
            );
        }
        let id_twopt = make_idata_from_chains(vec!["theta".to_owned()], vec![ch_twopt]);
        let res_twopt = ess_adjusted_bh_test(&id_twopt, &ref_std, &cfg).expect("S2b two-point");
        assert!(!res_twopt.passed, "S2b constant-modulus chain must fail!");
        assert!(!res_twopt.ess_passed);

        // S3: Small alpha = 1e-15 on all-zero stuck ranks MUST reject (not collapse to [0, S])
        let sbc_small_alpha = sbc_from_ranks(
            &vec![vec![0usize]; 50],
            19,
            None,
            &SbcConfig {
                alpha: 1e-15,
                ..SbcConfig::default()
            },
        )
        .expect("S3 small alpha sbc");
        assert!(
            !sbc_small_alpha.passed && !sbc_small_alpha.pass_simultaneous_envelope,
            "S3 stuck ranks at alpha=1e-15 must fail envelope (gamma={}, p={})",
            sbc_small_alpha.params[0].gamma,
            sbc_small_alpha.min_p_value
        );
        assert!(sbc_small_alpha.params[0].gamma > 0.0);
        assert!(sbc_small_alpha.min_p_value > 0.0 && sbc_small_alpha.min_p_value < 1e-15);
    }

    #[test]
    fn loo_pit_direct_matches_continuous_and_discrete_convenience_wrappers() {
        let mut rng = SoRng::seed(2026);
        let n_chains = 2usize;
        let n_draws = 30usize;
        let n_obs = 24usize;
        let y: Vec<f64> = (0..n_obs).map(|_| rng.standard_normal()).collect();
        let mut y_rep = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        let mut log_lik = vec![vec![vec![0.0; n_obs]; n_draws]; n_chains];
        let norm = Normal::standard();
        for c in 0..n_chains {
            for d in 0..n_draws {
                let mu = 0.05 * rng.standard_normal();
                for i in 0..n_obs {
                    y_rep[c][d][i] = mu + rng.standard_normal();
                    log_lik[c][d][i] = norm.log_pdf(y[i] - mu);
                }
            }
        }
        let res_direct =
            loo_pit(&y, &y_rep, &log_lik, &LooPitConfig::default()).expect("loo_pit continuous");
        let res_conv = loo_pit_continuous(&y, &y_rep, &log_lik, 0.05).expect("loo_pit_continuous");
        assert_eq!(res_direct.u_values, res_conv.u_values);
        assert_eq!(res_direct.ecdf_p_value, res_conv.ecdf_p_value);

        let y_disc: Vec<f64> = y.iter().map(|&v| v.round()).collect();
        let y_rep_disc: Vec<Vec<Vec<f64>>> = y_rep
            .iter()
            .map(|ch| {
                ch.iter()
                    .map(|row| row.iter().map(|&v| v.round()).collect())
                    .collect()
            })
            .collect();
        let cfg_disc = LooPitConfig {
            discrete: true,
            alpha: 0.05,
            seed: 99,
            ..LooPitConfig::default()
        };
        let res_disc = loo_pit(&y_disc, &y_rep_disc, &log_lik, &cfg_disc).expect("loo_pit disc");
        let res_disc_conv =
            loo_pit_discrete(&y_disc, &y_rep_disc, &log_lik, 99, 0.05).expect("loo_pit_discrete");
        assert_eq!(res_disc.u_values, res_disc_conv.u_values);
    }
}
