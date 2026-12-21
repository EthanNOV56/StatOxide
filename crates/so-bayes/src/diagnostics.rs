//! `ArviZ`-grade Bayesian convergence diagnostics, posterior summaries,
//! Pareto-Smoothed Importance Sampling Leave-One-Out CV (PSIS-LOO), WAIC,
//! Bayesian Stacking / Pseudo-BMA+ model comparison, and Savage–Dickey Bayes factors.
//!
//! References:
//! - Vehtari, Gelman, Simpson, Carpenter & Bürkner (2021), *Rank-normalization,
//!   folding, and localization: An improved $\hat{R}$ for assessing convergence of MCMC*,
//!   Bayesian Analysis 16(2): 667–718.
//! - Vehtari, Gelman & Gabry (2017) and Vehtari et al. (2024), *Pareto Smoothed
//!   Importance Sampling*, JMLR 25(72).
//! - Zhang & Stephens (2009), *A New and Efficient Estimation Method for the
//!   Generalized Pareto Distribution*, Technometrics 51(3): 316–325.
//! - Yao, Vehtari, Simpson & Gelman (2018), *Using Stacking to Average Bayesian
//!   Predictive Distributions*, Bayesian Analysis 13(3): 917–1007.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_finite_slice};
use so_infer::{
    PosteriorEstimate, ess_basic_matrix, ess_bulk_chains, ess_tail_chains, eti_samples,
    hdi_samples, mcse_mean_chains, mcse_sd_chains, r_hat_chains,
};
use so_optim::{
    DiffObjective, FistaConfig, OptimConfig, ScalarObjective, minimize_fista,
    project_simplex_in_place,
};
use so_special::{logsumexp, softplus};

use crate::mcmc::InferenceData;

// =============================================================================
// Core Chain Validation & Rank-Normalization Utilities
// =============================================================================

fn validate_chains(chains: &[Vec<f64>], min_draws: usize) -> SoResult<(usize, usize)> {
    if chains.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "MCMC chains".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let n = chains[0].len();
    if n < min_draws {
        return Err(SoError::InsufficientObservations {
            context: "draws per MCMC chain".to_owned(),
            required: min_draws,
            actual: n,
        });
    }
    for (c, ch) in chains.iter().enumerate() {
        if ch.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("MCMC chain {c} length"),
                expected: n,
                actual: ch.len(),
            });
        }
        validate_finite_slice(&format!("chain[{c}]"), ch)?;
    }
    Ok((chains.len(), n))
}

fn pooled_quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// =============================================================================
// Public Convergence & Posterior Summary Diagnostics (Delegated to `so-infer`)
// =============================================================================

/// Vehtari et al. (2021) Split Rank-Normalized $\hat{R} = \max(\hat{R}_{\text{bulk}}, \hat{R}_{\text{tail}})$.
///
/// Requires at least 1 chain with at least 4 draws per chain (each chain is split in half).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid chain inputs.
pub fn r_hat(chains: &[Vec<f64>]) -> SoResult<f64> {
    r_hat_chains(chains)
}

/// Zero-copy Vehtari et al. (2021) Split Rank-Normalized $\hat{R}$ over a contiguous
/// row-major `(n_chains, n_draws)` draw slice.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`], or
/// [`SoError::NonFiniteInput`] on invalid matrix inputs.
pub fn r_hat_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    PosteriorEstimate::r_hat_matrix(draws_row_major, n_chains, n_draws)
}

/// Vehtari et al. (2021) Rank-Normalized Bulk Effective Sample Size (Bulk-ESS)
/// computed via FFT autocovariance.
///
/// # Errors
///
/// Returns validation errors if chains are empty, ragged, non-finite, or have fewer than 4 draws.
pub fn ess_bulk(chains: &[Vec<f64>]) -> SoResult<f64> {
    ess_bulk_chains(chains)
}

/// Zero-copy Vehtari et al. (2021) Rank-Normalized Bulk Effective Sample Size (Bulk-ESS)
/// over a contiguous row-major `(n_chains, n_draws)` draw slice.
///
/// # Errors
///
/// Returns validation errors if the matrix is empty, mismatched, non-finite, or has fewer than 4 draws.
pub fn ess_bulk_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    PosteriorEstimate::ess_bulk_matrix(draws_row_major, n_chains, n_draws)
}

/// Vehtari et al. (2021) Tail Effective Sample Size (Tail-ESS): minimum of the
/// effective sample sizes of the 5% and 95% quantile indicator chains.
///
/// # Errors
///
/// Returns validation errors if chains are empty, ragged, non-finite, or have fewer than 4 draws.
pub fn ess_tail(chains: &[Vec<f64>]) -> SoResult<f64> {
    ess_tail_chains(chains)
}

/// Zero-copy Vehtari et al. (2021) Tail Effective Sample Size (Tail-ESS) over a contiguous
/// row-major `(n_chains, n_draws)` draw slice.
///
/// # Errors
///
/// Returns validation errors if the matrix is empty, mismatched, non-finite, or has fewer than 4 draws.
pub fn ess_tail_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    PosteriorEstimate::ess_tail_matrix(draws_row_major, n_chains, n_draws)
}

/// Monte Carlo Standard Error of the posterior mean: $\widehat{\text{SD}} / \sqrt{\text{ESS}_{\text{mean}}}$.
///
/// # Errors
///
/// Returns validation errors on invalid chain inputs.
pub fn mcse_mean(chains: &[Vec<f64>]) -> SoResult<f64> {
    mcse_mean_chains(chains)
}

/// Zero-copy Monte Carlo Standard Error of the posterior mean over a contiguous
/// row-major `(n_chains, n_draws)` draw slice.
///
/// # Errors
///
/// Returns validation errors on invalid matrix inputs.
pub fn mcse_mean_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    PosteriorEstimate::mcse_mean_matrix(draws_row_major, n_chains, n_draws)
}

/// Monte Carlo Standard Error of the posterior standard deviation (Vehtari et al. 2021).
///
/// # Errors
///
/// Returns validation errors on invalid chain inputs.
pub fn mcse_sd(chains: &[Vec<f64>]) -> SoResult<f64> {
    mcse_sd_chains(chains)
}

/// Zero-copy Monte Carlo Standard Error of the posterior standard deviation over a contiguous
/// row-major `(n_chains, n_draws)` draw slice.
///
/// # Errors
///
/// Returns validation errors on invalid matrix inputs.
pub fn mcse_sd_matrix(draws_row_major: &[f64], n_chains: usize, n_draws: usize) -> SoResult<f64> {
    PosteriorEstimate::mcse_sd_matrix(draws_row_major, n_chains, n_draws)
}

/// Exact shortest contiguous Highest Density Interval (HDI) containing `prob`
/// of empirical posterior samples (matching `ArviZ::hdi`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
/// [`SoError::InvalidInput`] if `prob` is outside `(0, 1)`.
pub fn hdi(samples: &[f64], prob: f64) -> SoResult<(f64, f64)> {
    hdi_samples(samples, prob)
}

/// Equal-Tailed Credible Interval (ETI) at central probability mass `prob`.
///
/// # Errors
///
/// Returns validation errors if `samples` is empty/non-finite or `prob` is outside `(0, 1)`.
pub fn eti(samples: &[f64], prob: f64) -> SoResult<(f64, f64)> {
    eti_samples(samples, prob)
}

fn bfmi_single_chain(ch: &[f64]) -> f64 {
    let n = ch.len() as f64;
    let mean = ch.iter().sum::<f64>() / n;
    let denom: f64 = ch.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 {
        return 1.0;
    }
    let numer: f64 = ch.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0])).sum();
    numer / denom
}

/// Betancourt (2016) Energy Bayesian Fraction of Missing Information (E-BFMI) per chain.
///
/// Values below `0.3` indicate poor momentum-energy exploration (e.g. heavy funnel geometry).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] or [`SoError::NonFiniteInput`].
pub fn bfmi_per_chain(energies: &[Vec<f64>]) -> SoResult<Vec<f64>> {
    let _ = validate_chains(energies, 2)?;
    let mut out = Vec::with_capacity(energies.len());
    for ch in energies {
        out.push(bfmi_single_chain(ch));
    }
    Ok(out)
}

/// Zero-copy Betancourt (2016) Energy Bayesian Fraction of Missing Information (E-BFMI)
/// per chain over a contiguous row-major `(n_chains, n_draws)` energy slice.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
/// [`SoError::NonFiniteInput`], or [`SoError::NumericalInstability`].
pub fn bfmi_per_chain_matrix(
    energies_row_major: &[f64],
    n_chains: usize,
    n_draws: usize,
) -> SoResult<Vec<f64>> {
    if n_chains == 0 {
        return Err(SoError::InsufficientObservations {
            context: "MCMC chains".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if n_draws < 2 {
        return Err(SoError::InsufficientObservations {
            context: "draws per MCMC chain".to_owned(),
            required: 2,
            actual: n_draws,
        });
    }
    let expected = n_chains.checked_mul(n_draws).ok_or_else(|| {
        SoError::NumericalInstability("MCMC chain draw count overflow".to_owned())
    })?;
    if energies_row_major.len() != expected {
        return Err(SoError::DimensionMismatch {
            context: "MCMC energy matrix".to_owned(),
            expected,
            actual: energies_row_major.len(),
        });
    }
    validate_finite_slice("energies", energies_row_major)?;
    let mut out = Vec::with_capacity(n_chains);
    for c in 0..n_chains {
        out.push(bfmi_single_chain(
            &energies_row_major[c * n_draws..(c + 1) * n_draws],
        ));
    }
    Ok(out)
}

/// Per-parameter summary row matching `ArviZ::summary`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSummary {
    /// Parameter name.
    pub name: String,
    /// Posterior sample mean.
    pub mean: f64,
    /// Posterior sample standard deviation (`ddof = 1`).
    pub sd: f64,
    /// Lower bound of the `hdi_prob` Highest Density Interval.
    pub hdi_low: f64,
    /// Upper bound of the `hdi_prob` Highest Density Interval.
    pub hdi_high: f64,
    /// Lower bound of the `hdi_prob` Equal-Tailed Interval.
    pub eti_low: f64,
    /// Upper bound of the `hdi_prob` Equal-Tailed Interval.
    pub eti_high: f64,
    /// Monte Carlo standard error of the mean.
    pub mcse_mean: f64,
    /// Monte Carlo standard error of the standard deviation.
    pub mcse_sd: f64,
    /// Rank-normalized Bulk Effective Sample Size.
    pub ess_bulk: f64,
    /// Quantile Tail Effective Sample Size.
    pub ess_tail: f64,
    /// Split rank-normalized $\hat{R}$.
    pub r_hat: f64,
}

/// Full posterior diagnostic summary table returned by [`summarize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PosteriorSummary {
    /// Credible interval probability level (e.g. `0.94` or `0.95`).
    pub hdi_prob: f64,
    /// Per-parameter diagnostic rows in model declaration order.
    pub params: Vec<ParamSummary>,
    /// Per-chain Energy BFMI values.
    pub bfmi: Vec<f64>,
    /// Total post-warmup divergent transitions across all chains.
    pub n_divergences: usize,
    /// Number of chains summarized.
    pub n_chains: usize,
    /// Number of draws per chain summarized.
    pub n_draws: usize,
}

impl PosteriorSummary {
    /// Look up a parameter's summary row by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ParamSummary> {
        self.params.iter().find(|p| p.name == name)
    }
}

/// Compute a complete `ArviZ`-grade posterior summary table for `idata`.
///
/// # Errors
///
/// Returns validation errors if `hdi_prob` is outside `(0, 1)` or `idata` has fewer than 4 draws.
pub fn summarize(idata: &InferenceData, hdi_prob: f64) -> SoResult<PosteriorSummary> {
    if !hdi_prob.is_finite() || !(0.0 < hdi_prob && hdi_prob < 1.0) {
        return Err(SoError::InvalidInput(format!(
            "summarize hdi_prob must lie strictly in (0, 1), got {hdi_prob}"
        )));
    }
    if idata.n_chains == 0 || idata.n_draws < 4 {
        return Err(SoError::InsufficientObservations {
            context: "summarize draws per chain".to_owned(),
            required: 4,
            actual: idata.n_draws,
        });
    }

    let n_params = idata.param_names.len();
    let mut rows = Vec::with_capacity(n_params);

    for (idx, name) in idata.param_names.iter().enumerate() {
        let pe = if idata.param_index(name) == Some(idx) {
            idata.posterior_estimate(name)?
        } else {
            idata.posterior_estimate_at(idx, name)?
        };
        let mean = pe.mean();
        let sd = pe.sd();
        if !sd.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "summarize posterior SD overflowed f64 for parameter `{name}`"
            )));
        }
        let (hdi_low, hdi_high) = hdi(pe.draws(), hdi_prob)?;
        let (eti_low, eti_high) = eti(pe.draws(), hdi_prob)?;
        let rh = pe.r_hat()?;
        let eb = pe.ess_bulk()?;
        let et = pe.ess_tail()?;
        let mm = pe.mcse_mean()?.unwrap_or(0.0);
        let ms = pe.mcse_sd()?.unwrap_or(0.0);

        rows.push(ParamSummary {
            name: name.clone(),
            mean,
            sd,
            hdi_low,
            hdi_high,
            eti_low,
            eti_high,
            mcse_mean: mm,
            mcse_sd: ms,
            ess_bulk: eb,
            ess_tail: et,
            r_hat: rh,
        });
    }

    let bfmi = bfmi_per_chain(&idata.sample_stats.energy)?;
    Ok(PosteriorSummary {
        hdi_prob,
        params: rows,
        bfmi,
        n_divergences: idata.total_divergences(),
        n_chains: idata.n_chains,
        n_draws: idata.n_draws,
    })
}

// =============================================================================
// PSIS Tail Smoothing (Zhang & Stephens 2009), PSIS-LOO, and WAIC
// =============================================================================

/// Fit Generalized Pareto Distribution $(k, \sigma)$ to sorted strictly positive
/// tail exceedances $0 < x_{(0)} \le \dots \le x_{(M-1)}$ using the Zhang & Stephens (2009)
/// empirical Bayes profile-likelihood estimator with Vehtari et al. (2017/2024) prior
/// shrinkage on $k$.
fn gpd_fit_zhang_stephens(x_sorted: &[f64]) -> (f64, f64) {
    let n = x_sorted.len();
    if n == 0 {
        return (0.0, 1.0);
    }
    let nf = n as f64;
    let x_max = x_sorted[n - 1];
    if !x_max.is_finite() {
        return (f64::INFINITY, f64::NAN);
    }
    let x_mean = x_sorted.iter().sum::<f64>() / nf;
    if x_max <= 1e-15 {
        return (0.0, x_mean.max(1e-15));
    }

    let q_idx = ((0.25 * nf + 0.5).floor() as usize).min(n - 1);
    let x_star = if x_sorted[q_idx] > 0.0 {
        x_sorted[q_idx]
    } else {
        x_mean.max(1e-15)
    };

    let m = 30usize + (nf.sqrt().floor() as usize);
    let mf = m as f64;
    let inv_xmax = 1.0 / x_max;

    let mut b_grid = Vec::with_capacity(m);
    let mut l_prof = Vec::with_capacity(m);

    for j in 1..=m {
        let jf = j as f64;
        let b = inv_xmax + (1.0 - (mf / (jf - 0.5)).sqrt()) / (3.0 * x_star);
        b_grid.push(b);

        let lp = if b.abs() * x_max <= 1e-12 {
            -nf * (x_mean.max(1e-300).ln() + 1.0)
        } else {
            let mut sum_ln = 0.0_f64;
            for &xi in x_sorted {
                let arg = (1.0 - b * xi).max(1e-300);
                sum_ln += arg.ln();
            }
            let k_b = sum_ln / nf;
            let sigma_b = (-k_b / b).max(1e-300);
            -nf * (sigma_b.ln() + k_b + 1.0)
        };
        l_prof.push(lp);
    }

    let l_norm = logsumexp(&l_prof);
    let mut b_hat = 0.0_f64;
    for (&b, &lp) in b_grid.iter().zip(l_prof.iter()) {
        b_hat += b * (lp - l_norm).exp();
    }

    let (k_raw, sigma) = if b_hat.abs() * x_max <= 1e-12 {
        (0.0, x_mean.max(1e-15))
    } else {
        let mut sum_ln = 0.0_f64;
        for &xi in x_sorted {
            let arg = (1.0 - b_hat * xi).max(1e-300);
            sum_ln += arg.ln();
        }
        let k_est = sum_ln / nf;
        let s_est = (-k_est / b_hat).max(1e-15);
        (k_est, s_est)
    };

    // Vehtari et al. (2017/2024) weakly informative prior shrinkage toward k = 0.5
    // stabilizing small tail sample sizes M.
    let k_shrunk = (nf * k_raw + 10.0 * 0.5) / (nf + 10.0);
    (k_shrunk, sigma)
}

/// Overflow-free log-scale Zhang & Stephens (2009) GPD estimator for extreme heavy tails
/// where `d_sorted[i] = shifted[i] - cutoff >= 0` spans $> 700$ log-units (where linear
/// `exp(d) - 1` overflows `f64::MAX` and max-shifted `exp(shifted)` underflows at the
/// lower quartile). Returns `(k_shrunk, ln_sigma)` in the cutoff-relative scale.
fn gpd_fit_log_scale(d_sorted: &[f64]) -> (f64, f64) {
    let n = d_sorted.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let u: Vec<f64> = d_sorted
        .iter()
        .map(|&d| {
            if d <= 0.0 {
                f64::NEG_INFINITY
            } else if d > 40.0 {
                d
            } else {
                d.exp_m1().ln()
            }
        })
        .collect();

    let u_max = u[n - 1];
    if !u_max.is_finite() {
        return (0.0, f64::NEG_INFINITY);
    }

    let q_idx = ((0.25 * nf + 0.5).floor() as usize).min(n - 1);
    let u_star = if u[q_idx].is_finite() {
        u[q_idx]
    } else {
        match u.iter().copied().find(|v| v.is_finite()) {
            Some(first) => first,
            None => return (0.0, f64::NEG_INFINITY),
        }
    };

    let m = 30usize + (nf.sqrt().floor() as usize);
    let mf = m as f64;
    let mut ln_c_grid = Vec::with_capacity(m);
    let mut l_prof = Vec::with_capacity(m);

    for j in 1..=m {
        let jf = j as f64;
        let tj = ((mf / (jf - 0.5)).sqrt() - 1.0) / 3.0;
        let diff_star = u_star - u_max;
        let ratio = if diff_star > -700.0 {
            diff_star.exp() / tj
        } else {
            0.0
        };
        if ratio < 1.0 - 1e-15 {
            let ln_c = tj.ln() - u_star + (-ratio).ln_1p();
            let sum_ln: f64 = u
                .iter()
                .map(|&ui| {
                    if ui.is_finite() {
                        softplus(ln_c + ui)
                    } else {
                        0.0
                    }
                })
                .sum();
            let k_b = sum_ln / nf;
            let ln_sigma_b = k_b.max(1e-300).ln() - ln_c;
            let lp = -nf * (ln_sigma_b + k_b + 1.0);
            ln_c_grid.push(ln_c);
            l_prof.push(lp);
        }
    }

    if ln_c_grid.is_empty() {
        return (f64::INFINITY, f64::NAN);
    }

    let l_norm = logsumexp(&l_prof);
    let weighted_ln_c: Vec<f64> = l_prof
        .iter()
        .zip(ln_c_grid.iter())
        .map(|(&lp, &lc)| (lp - l_norm) + lc)
        .collect();
    let ln_c_hat = logsumexp(&weighted_ln_c);

    let sum_ln: f64 = u
        .iter()
        .map(|&ui| {
            if ui.is_finite() {
                softplus(ln_c_hat + ui)
            } else {
                0.0
            }
        })
        .sum();
    let k_raw = sum_ln / nf;
    let ln_sigma = k_raw.max(1e-300).ln() - ln_c_hat;
    let k_shrunk = (nf * k_raw + 10.0 * 0.5) / (nf + 10.0);
    (k_shrunk, ln_sigma)
}

/// Apply Pareto-Smoothed Importance Sampling (PSIS) tail smoothing to raw log
/// importance weights `log_weights`, returning `(normalized_smoothed_log_weights, pareto_k)`.
///
/// Shared by both [`psis_loo`] and multi-path Pathfinder ([`crate::vi::fit_pathfinder`]).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `log_weights.len() < 5`, or
/// [`SoError::NonFiniteInput`] if entries are non-finite.
pub fn psis_smooth_log_weights(log_weights: &[f64], r_eff: f64) -> SoResult<(Vec<f64>, f64)> {
    let s = log_weights.len();
    if s < 5 {
        return Err(SoError::InsufficientObservations {
            context: "psis_smooth_log_weights".to_owned(),
            required: 5,
            actual: s,
        });
    }
    validate_finite_slice("log_weights", log_weights)?;

    let max_lw = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut shifted: Vec<f64> = log_weights.iter().map(|&lw| lw - max_lw).collect();

    let eff_ratio = if r_eff.is_finite() && r_eff > 0.0 {
        r_eff
    } else {
        1.0
    };
    let sf = s as f64;
    let m_bound_1 = s / 5;
    let m_bound_2 = (3.0 * (sf / eff_ratio).sqrt()).ceil() as usize;
    let tail_m = m_bound_1.min(m_bound_2).max(5).min(s - 1);

    let mut order: Vec<usize> = (0..s).collect();
    let cutoff_idx = s - tail_m - 1;
    let cmp = |&a: &usize, &b: &usize| shifted[a].total_cmp(&shifted[b]).then_with(|| a.cmp(&b));
    let (_, pivot, tail_mut) = order.select_nth_unstable_by(cutoff_idx, cmp);
    tail_mut.sort_unstable_by(cmp);

    let cutoff = shifted[*pivot];
    let tail_indices: &[usize] = tail_mut;
    let mf = tail_m as f64;
    let max_diff = (shifted[tail_indices[tail_m - 1]] - cutoff).max(0.0);

    let k_hat = if max_diff <= 700.0 {
        // Cutoff-relative linear exceedances: x_j = exp(shifted[j] - cutoff) - 1 >= 0
        // (exact down to tiny differences, guaranteed finite for max_diff <= 700).
        let mut x_tail = Vec::with_capacity(tail_m);
        for &idx in tail_indices {
            let diff = (shifted[idx] - cutoff).max(0.0);
            x_tail.push(diff.exp_m1());
        }
        if x_tail[tail_m - 1] <= 1e-15 {
            0.0
        } else {
            let (k, sigma) = gpd_fit_zhang_stephens(&x_tail);
            if k.is_finite() && sigma.is_finite() {
                for (j, &idx) in tail_indices.iter().enumerate() {
                    let p = ((j as f64) + 0.5) / mf;
                    let q = if k.abs() > 1e-6 {
                        sigma * ((1.0 - p).powf(-k) - 1.0) / k
                    } else {
                        -sigma * (1.0 - p).ln()
                    };
                    // Cap smoothed weight at raw maximum (0.0 in max-shifted log scale).
                    let smoothed = (cutoff + q.max(0.0).ln_1p()).min(0.0);
                    shifted[idx] = smoothed;
                }
            }
            k
        }
    } else {
        // Extreme tail span (> 700 log-units): evaluate on max-shifted linear scale when
        // the lower quartile of the tail is well above underflow, or directly in log-space
        // via `gpd_fit_log_scale` when the tail itself spans > 650 log-units.
        let q_idx = ((0.25 * mf + 0.5).floor() as usize).min(tail_m - 1);
        if shifted[tail_indices[q_idx]] > -650.0 {
            let threshold = cutoff.exp();
            let mut x_tail = Vec::with_capacity(tail_m);
            for &idx in tail_indices {
                x_tail.push((shifted[idx].exp() - threshold).max(0.0));
            }
            let (k, sigma) = gpd_fit_zhang_stephens(&x_tail);
            if k.is_finite() && sigma.is_finite() {
                for (j, &idx) in tail_indices.iter().enumerate() {
                    let p = ((j as f64) + 0.5) / mf;
                    let q = if k.abs() > 1e-6 {
                        sigma * ((1.0 - p).powf(-k) - 1.0) / k
                    } else {
                        -sigma * (1.0 - p).ln()
                    };
                    let smoothed = (threshold + q.max(0.0)).max(1e-300).ln().min(0.0);
                    shifted[idx] = smoothed;
                }
            }
            k
        } else {
            let d_tail: Vec<f64> = tail_indices
                .iter()
                .map(|&idx| (shifted[idx] - cutoff).max(0.0))
                .collect();
            let (k, ln_sigma) = gpd_fit_log_scale(&d_tail);
            if k.is_finite() && k > 1e-6 && ln_sigma.is_finite() {
                let ln_k = k.ln();
                for (j, &idx) in tail_indices.iter().enumerate() {
                    let p = ((j as f64) + 0.5) / mf;
                    let log_pow = -k * (-p).ln_1p();
                    let ln_expm1 = if log_pow > 40.0 {
                        log_pow
                    } else {
                        log_pow.exp_m1().ln()
                    };
                    let ln_q = ln_sigma - ln_k + ln_expm1;
                    let smoothed = (cutoff + softplus(ln_q)).min(0.0);
                    shifted[idx] = smoothed;
                }
            }
            k
        }
    };

    let lse = logsumexp(&shifted);
    for lw in &mut shifted {
        *lw -= lse;
    }
    Ok((shifted, k_hat))
}

/// Pareto-Smoothed Importance Sampling Leave-One-Out Cross-Validation result (`psis_loo`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PsisLooResult {
    /// Total expected log pointwise predictive density $\widehat{\text{elpd}}_{\text{loo}}$.
    pub elpd_loo: f64,
    /// LOO Information Criterion $\text{LOOIC} = -2\,\widehat{\text{elpd}}_{\text{loo}}$.
    pub looic: f64,
    /// Effective number of parameters $p_{\text{loo}} = \text{lppd} - \widehat{\text{elpd}}_{\text{loo}}$.
    pub p_loo: f64,
    /// Standard error of `elpd_loo` across observations.
    pub se: f64,
    /// Pointwise $\widehat{\text{elpd}}_{\text{loo}, i}$ for each observation $i$.
    pub elpd_i: Vec<f64>,
    /// Pointwise effective parameter contribution $p_{\text{loo}, i}$.
    pub p_loo_i: Vec<f64>,
    /// Pointwise Pareto tail shape diagnostic $\hat{k}_i$.
    pub pareto_k: Vec<f64>,
    /// Count of observations with $\hat{k} < 0.5$ (good).
    pub n_good: usize,
    /// Count of observations with $0.5 \le \hat{k} < 0.7$ (ok).
    pub n_ok: usize,
    /// Count of observations with $0.7 \le \hat{k} < 1.0$ (bad).
    pub n_bad: usize,
    /// Count of observations with $\hat{k} \ge 1.0$ (very bad).
    pub n_very_bad: usize,
}

/// Widely Applicable Information Criterion (WAIC) result (`waic`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaicResult {
    /// Total expected log pointwise predictive density $\widehat{\text{elpd}}_{\text{waic}}$.
    pub elpd_waic: f64,
    /// $\text{WAIC} = -2\,\widehat{\text{elpd}}_{\text{waic}}$.
    pub waic: f64,
    /// Variance-form effective number of parameters $p_{\text{waic}} = \sum_i \operatorname{Var}_s(\ell_{s,i})$.
    pub p_waic: f64,
    /// Standard error of `elpd_waic` across observations.
    pub se: f64,
    /// Pointwise $\widehat{\text{elpd}}_{\text{waic}, i}$.
    pub elpd_i: Vec<f64>,
    /// Pointwise $p_{\text{waic}, i}$.
    pub p_waic_i: Vec<f64>,
}

fn validate_log_lik(log_lik: &[Vec<Vec<f64>>]) -> SoResult<(usize, usize, usize)> {
    if log_lik.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "log_likelihood chains".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let n_chains = log_lik.len();
    let n_draws = log_lik[0].len();
    if n_draws < 2 {
        return Err(SoError::InsufficientObservations {
            context: "log_likelihood draws per chain".to_owned(),
            required: 2,
            actual: n_draws,
        });
    }
    let n_obs = log_lik[0][0].len();
    if n_obs == 0 {
        return Err(SoError::InsufficientObservations {
            context: "log_likelihood observations".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    for (c, ch) in log_lik.iter().enumerate() {
        if ch.len() != n_draws {
            return Err(SoError::DimensionMismatch {
                context: format!("log_likelihood chain {c} draws"),
                expected: n_draws,
                actual: ch.len(),
            });
        }
        for (d, row) in ch.iter().enumerate() {
            if row.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("log_likelihood[{c}][{d}] obs length"),
                    expected: n_obs,
                    actual: row.len(),
                });
            }
            validate_finite_slice(&format!("log_likelihood[{c}][{d}]"), row)?;
        }
    }
    Ok((n_chains, n_draws, n_obs))
}

fn psis_loo_obs(
    log_lik: &[Vec<Vec<f64>>],
    obs: usize,
    n_chains: usize,
    n_draws: usize,
    total_s: usize,
    ln_s: f64,
) -> SoResult<(f64, f64, f64)> {
    let mut ll_flat = Vec::with_capacity(total_s);
    let mut neg_ll = Vec::with_capacity(total_s);
    let mut max_ll = f64::NEG_INFINITY;
    for chain in log_lik {
        for draw in chain {
            let v = draw[obs];
            ll_flat.push(v);
            neg_ll.push(-v);
            if v > max_ll {
                max_ll = v;
            }
        }
    }

    // Relative efficiency r_eff = ESS(exp(ll - max_ll)) / S (exact R `loo` / ArviZ).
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

    let (mut log_w, k_hat) = psis_smooth_log_weights(&neg_ll, r_eff)?;
    for (lw, &ll) in log_w.iter_mut().zip(ll_flat.iter()) {
        *lw += ll;
    }
    let elpd_obs = logsumexp(&log_w);
    let lppd_obs = logsumexp(&ll_flat) - ln_s;
    let p_obs = lppd_obs - elpd_obs;
    Ok((elpd_obs, p_obs, k_hat))
}

/// Compute Pareto-Smoothed Importance Sampling Leave-One-Out Cross-Validation (PSIS-LOO)
/// from pointwise log-likelihood draws `log_lik` indexed as `[chain][draw][obs]`.
///
/// Uses Zhang & Stephens (2009) GPD tail smoothing and per-observation relative
/// effective sample size $R_{\text{eff}}$ via FFT autocovariance.
///
/// # Errors
///
/// Returns validation errors if `log_lik` is ragged, non-finite, or has fewer than 5 total draws.
pub fn psis_loo(log_lik: &[Vec<Vec<f64>>]) -> SoResult<PsisLooResult> {
    let (n_chains, n_draws, n_obs) = validate_log_lik(log_lik)?;
    let total_s = n_chains * n_draws;
    if total_s < 5 {
        return Err(SoError::InsufficientObservations {
            context: "psis_loo total draws".to_owned(),
            required: 5,
            actual: total_s,
        });
    }

    let ln_s = (total_s as f64).ln();
    let per_obs: Vec<(f64, f64, f64)> = if n_obs >= 32 {
        (0..n_obs)
            .into_par_iter()
            .map(|obs| psis_loo_obs(log_lik, obs, n_chains, n_draws, total_s, ln_s))
            .collect::<SoResult<Vec<_>>>()?
    } else {
        (0..n_obs)
            .map(|obs| psis_loo_obs(log_lik, obs, n_chains, n_draws, total_s, ln_s))
            .collect::<SoResult<Vec<_>>>()?
    };

    let mut elpd_i = Vec::with_capacity(n_obs);
    let mut p_loo_i = Vec::with_capacity(n_obs);
    let mut pareto_k = Vec::with_capacity(n_obs);

    let mut n_good = 0usize;
    let mut n_ok = 0usize;
    let mut n_bad = 0usize;
    let mut n_very_bad = 0usize;

    for (elpd_obs, p_obs, k_hat) in per_obs {
        elpd_i.push(elpd_obs);
        p_loo_i.push(p_obs);
        pareto_k.push(k_hat);

        if !k_hat.is_finite() || k_hat >= 1.0 {
            n_very_bad += 1;
        } else if k_hat >= 0.7 {
            n_bad += 1;
        } else if k_hat >= 0.5 {
            n_ok += 1;
        } else {
            n_good += 1;
        }
    }

    let elpd_loo: f64 = elpd_i.iter().sum();
    let p_loo: f64 = p_loo_i.iter().sum();
    let se = pointwise_se(&elpd_i);

    Ok(PsisLooResult {
        elpd_loo,
        looic: -2.0 * elpd_loo,
        p_loo,
        se,
        elpd_i,
        p_loo_i,
        pareto_k,
        n_good,
        n_ok,
        n_bad,
        n_very_bad,
    })
}

/// Compute Widely Applicable Information Criterion (WAIC, variance form) from
/// pointwise log-likelihood draws `log_lik` indexed as `[chain][draw][obs]`.
///
/// # Errors
///
/// Returns validation errors if `log_lik` is empty, ragged, or non-finite.
pub fn waic(log_lik: &[Vec<Vec<f64>>]) -> SoResult<WaicResult> {
    let (n_chains, n_draws, n_obs) = validate_log_lik(log_lik)?;
    let total_s = n_chains * n_draws;
    let sf = total_s as f64;
    let ln_s = sf.ln();

    let mut elpd_i = Vec::with_capacity(n_obs);
    let mut p_waic_i = Vec::with_capacity(n_obs);
    let mut ll_flat = vec![0.0_f64; total_s];

    for obs in 0..n_obs {
        let mut idx = 0usize;
        let mut sum = 0.0_f64;
        for chain in log_lik {
            for draw in chain {
                let v = draw[obs];
                ll_flat[idx] = v;
                sum += v;
                idx += 1;
            }
        }
        let mean = sum / sf;
        let var = ll_flat
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / (sf - 1.0);
        let lppd = logsumexp(&ll_flat) - ln_s;
        elpd_i.push(lppd - var);
        p_waic_i.push(var);
    }

    let elpd_waic: f64 = elpd_i.iter().sum();
    let p_waic: f64 = p_waic_i.iter().sum();
    let se = pointwise_se(&elpd_i);

    Ok(WaicResult {
        elpd_waic,
        waic: -2.0 * elpd_waic,
        p_waic,
        se,
        elpd_i,
        p_waic_i,
    })
}

fn pointwise_se(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n as f64;
    let mean = vals.iter().sum::<f64>() / nf;
    let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0);
    (nf * var).max(0.0).sqrt()
}

// =============================================================================
// Model Comparison: Bayesian Stacking & Pseudo-BMA / Pseudo-BMA+
// =============================================================================

/// Model weighting strategy for [`compare_models`] (Yao et al. 2018).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightMethod {
    /// Exact Bayesian Stacking maximizing $\sum_i \ln \sum_k w_k \exp(\widehat{\text{elpd}}_{k,i})$
    /// over the probability simplex via `so_optim::minimize_fista` + simplex projection.
    Stacking,
    /// Akaike-style Pseudo-BMA weights $w_k \propto \exp(\Delta \text{elpd}_k)$.
    PseudoBma,
    /// Pseudo-BMA+ regularized with Dirichlet Bayesian Bootstrap (`n_boot` replicates).
    PseudoBmaBb {
        /// Number of Bayesian bootstrap replicates (e.g. `1000`).
        n_boot: usize,
        /// Explicit deterministic PRNG seed.
        seed: u64,
    },
}

/// One row of the model comparison table returned by [`compare_models`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelComparisonRow {
    /// Model name.
    pub name: String,
    /// Zero-based rank (`0` = highest `elpd_loo`).
    pub rank: usize,
    /// Total `elpd_loo`.
    pub elpd_loo: f64,
    /// Effective parameter count `p_loo`.
    pub p_loo: f64,
    /// Difference `elpd_best - elpd_k` (non-negative; `0.0` for top model).
    pub elpd_diff: f64,
    /// Standard error of `elpd_loo`.
    pub se: f64,
    /// Standard error of the pairwise difference `elpd_best_i - elpd_k_i`.
    pub dse: f64,
    /// Optimal predictive model weight $w_k \in [0, 1]$ ($\sum_k w_k = 1$).
    pub weight: f64,
}

/// Full ranked model comparison table returned by [`compare_models`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelComparisonResult {
    /// Weighting method applied.
    pub method: WeightMethod,
    /// Candidate models ranked descending by `elpd_loo`.
    pub rows: Vec<ModelComparisonRow>,
}

struct StackingObjective {
    /// Row-major `n_obs x n_models` matrix of max-shifted likelihoods $a_{i,k} = \exp(\text{elpd}_{k,i} - m_i)$.
    a_row_major: Vec<f64>,
    n_obs: usize,
    n_models: usize,
}

impl ScalarObjective for StackingObjective {
    fn value(&self, w: &[f64]) -> SoResult<f64> {
        let a = so_linalg::mat_ref_row_major(&self.a_row_major, self.n_obs, self.n_models)?;
        let mut dots = vec![0.0_f64; self.n_obs];
        so_linalg::mat_vec_mul_into(a, w, &mut dots)?;
        let acc: f64 = dots.iter().map(|&d| -d.max(1e-300).ln()).sum();
        Ok(acc / (self.n_obs as f64))
    }
}

impl DiffObjective for StackingObjective {
    fn value_and_grad(&self, w: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let a = so_linalg::mat_ref_row_major(&self.a_row_major, self.n_obs, self.n_models)?;
        let mut dots = vec![0.0_f64; self.n_obs];
        so_linalg::mat_vec_mul_into(a, w, &mut dots)?;
        let inv_n = 1.0 / (self.n_obs as f64);
        let mut acc = 0.0_f64;
        for d in &mut dots {
            let safe_dot = d.max(1e-300);
            acc -= safe_dot.ln();
            *d = -inv_n / safe_dot;
        }
        so_linalg::mat_vec_mul_into(a.transpose(), &dots, grad)?;
        Ok(acc * inv_n)
    }
}

/// Compare candidate Bayesian models using PSIS-LOO results and compute optimal
/// model weights via [`WeightMethod::Stacking`], [`WeightMethod::PseudoBma`], or
/// [`WeightMethod::PseudoBmaBb`].
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `models` is empty, or
/// [`SoError::DimensionMismatch`] if candidate models were evaluated on different numbers
/// of observations.
pub fn compare_models(
    models: &[(&str, &PsisLooResult)],
    method: WeightMethod,
) -> SoResult<ModelComparisonResult> {
    if models.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "compare_models".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let k_models = models.len();
    let n_obs = models[0].1.elpd_i.len();
    if n_obs == 0 {
        return Err(SoError::InsufficientObservations {
            context: "compare_models observations".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    for (idx, (_, res)) in models.iter().enumerate() {
        if res.elpd_i.len() != n_obs {
            return Err(SoError::DimensionMismatch {
                context: format!("compare_models model {idx} obs count"),
                expected: n_obs,
                actual: res.elpd_i.len(),
            });
        }
    }

    // Rank models descending by elpd_loo.
    let mut order: Vec<usize> = (0..k_models).collect();
    order.sort_by(|&a, &b| models[b].1.elpd_loo.total_cmp(&models[a].1.elpd_loo));

    let weights: Vec<f64> = if k_models == 1 {
        vec![1.0]
    } else {
        match method {
            WeightMethod::Stacking => {
                let mut a_row_major = Vec::with_capacity(n_obs * k_models);
                for i in 0..n_obs {
                    let mut m_i = f64::NEG_INFINITY;
                    for &ord in &order {
                        m_i = m_i.max(models[ord].1.elpd_i[i]);
                    }
                    for &ord in &order {
                        a_row_major.push((models[ord].1.elpd_i[i] - m_i).exp());
                    }
                }
                let obj = StackingObjective {
                    a_row_major,
                    n_obs,
                    n_models: k_models,
                };
                let w0 = vec![1.0 / (k_models as f64); k_models];
                let cfg = FistaConfig {
                    optim: OptimConfig {
                        max_iter: 2000,
                        grad_tol: 1e-10,
                        f_tol: 1e-14,
                        x_tol: 1e-14,
                    },
                    initial_lipschitz: 1.0,
                    backtrack_factor: 2.0,
                    adaptive_restart: true,
                };
                let res = minimize_fista(
                    &obj,
                    |v, _step, out| {
                        out.copy_from_slice(v);
                        project_simplex_in_place(out, 1.0)
                    },
                    &w0,
                    &cfg,
                )?;
                res.x
            }
            WeightMethod::PseudoBma => {
                let elpds: Vec<f64> = order.iter().map(|&idx| models[idx].1.elpd_loo).collect();
                let lse = logsumexp(&elpds);
                elpds.into_iter().map(|e| (e - lse).exp()).collect()
            }
            WeightMethod::PseudoBmaBb { n_boot, seed } => {
                if n_boot == 0 {
                    return Err(SoError::InvalidInput(
                        "PseudoBmaBb requires n_boot >= 1".to_owned(),
                    ));
                }
                let mut rng = SoRng::seed(seed);
                let mut accum = vec![0.0_f64; k_models];
                let mut dir_w = vec![0.0_f64; n_obs];
                let mut boot_elpds = vec![0.0_f64; k_models];
                let nf = n_obs as f64;
                for _ in 0..n_boot {
                    let mut sum_e = 0.0_f64;
                    for dw in &mut dir_w {
                        let e = rng.standard_exponential();
                        *dw = e;
                        sum_e += e;
                    }
                    let inv_sum = nf / sum_e.max(1e-300);
                    for (slot, &ord) in boot_elpds.iter_mut().zip(order.iter()) {
                        *slot = so_linalg::dot(&dir_w, &models[ord].1.elpd_i)? * inv_sum;
                    }
                    let lse = logsumexp(&boot_elpds);
                    for (acc, &be) in accum.iter_mut().zip(boot_elpds.iter()) {
                        *acc += (be - lse).exp();
                    }
                }
                let inv_b = 1.0 / (n_boot as f64);
                accum.into_iter().map(|w| w * inv_b).collect()
            }
        }
    };

    let best_res = models[order[0]].1;
    let mut rows = Vec::with_capacity(k_models);
    for (rank, (&ord, &w)) in order.iter().zip(weights.iter()).enumerate() {
        let (name, res) = models[ord];
        let elpd_diff = best_res.elpd_loo - res.elpd_loo;
        let dse = if rank == 0 {
            0.0
        } else {
            let diffs: Vec<f64> = best_res
                .elpd_i
                .iter()
                .zip(res.elpd_i.iter())
                .map(|(&a, &b)| a - b)
                .collect();
            pointwise_se(&diffs)
        };
        rows.push(ModelComparisonRow {
            name: name.to_owned(),
            rank,
            elpd_loo: res.elpd_loo,
            p_loo: res.p_loo,
            elpd_diff,
            se: res.se,
            dse,
            weight: w,
        });
    }

    Ok(ModelComparisonResult { method, rows })
}

// =============================================================================
// Savage–Dickey Density Ratio Bayes Factor
// =============================================================================

/// Result of a Savage–Dickey point-null Bayes factor test ([`savage_dickey_bf`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavageDickeyResult {
    /// Point-null hypothesis value $\theta_0$.
    pub null_value: f64,
    /// Analytical prior density $p(\theta_0)$.
    pub prior_density: f64,
    /// Gaussian KDE posterior density estimate $\hat{p}(\theta_0 \mid y)$.
    pub posterior_density: f64,
    /// Silverman Gaussian KDE bandwidth used.
    pub bandwidth: f64,
    /// Bayes factor in favor of the alternative over the null: $\text{BF}_{10} = p(\theta_0) / \hat{p}(\theta_0 \mid y)$.
    pub bf_10: f64,
    /// Bayes factor in favor of the null over the alternative: $\text{BF}_{01} = \hat{p}(\theta_0 \mid y) / p(\theta_0)$.
    pub bf_01: f64,
    /// Log Bayes factor $\ln \text{BF}_{10}$.
    pub log_bf_10: f64,
}

/// Compute the Savage–Dickey density ratio Bayes factor comparing $H_0: \theta = \theta_0$
/// against the nested alternative $H_1$ using Silverman Gaussian KDE for $\hat{p}(\theta_0 \mid y)$.
///
/// # Errors
///
/// Returns validation errors if `posterior_draws` has fewer than 2 draws, inputs are
/// non-finite, or `prior_density_at_null <= 0`.
pub fn savage_dickey_bf(
    posterior_draws: &[f64],
    prior_density_at_null: f64,
    null_value: f64,
) -> SoResult<SavageDickeyResult> {
    if posterior_draws.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "savage_dickey_bf posterior_draws".to_owned(),
            required: 2,
            actual: posterior_draws.len(),
        });
    }
    validate_finite_slice("posterior_draws", posterior_draws)?;
    if !prior_density_at_null.is_finite() || prior_density_at_null <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "prior_density_at_null must be finite and positive, got {prior_density_at_null}"
        )));
    }
    if !null_value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "null_value".to_owned(),
            index: 0,
        });
    }

    let n = posterior_draws.len() as f64;
    let mean = posterior_draws.iter().sum::<f64>() / n;
    let sd = (posterior_draws
        .iter()
        .map(|&x| (x - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0))
        .max(0.0)
        .sqrt();

    let scale_ref = mean.abs().max(null_value.abs()).max(f64::MIN_POSITIVE);
    if !sd.is_finite() || sd <= 64.0 * f64::EPSILON * scale_ref {
        return Err(SoError::NumericalInstability(
            "savage_dickey_bf: posterior draws have zero or degenerate variance; continuous posterior density at null is undefined".to_owned(),
        ));
    }

    let mut sorted = posterior_draws.to_vec();
    sorted.sort_by(f64::total_cmp);
    let iqr = pooled_quantile_sorted(&sorted, 0.75) - pooled_quantile_sorted(&sorted, 0.25);
    let scale = if iqr > 0.0 { sd.min(iqr / 1.34) } else { sd };
    let bandwidth = 0.9 * scale * n.powf(-0.2);
    if !bandwidth.is_finite() || bandwidth <= 0.0 {
        return Err(SoError::NumericalInstability(
            "savage_dickey_bf: KDE bandwidth underflowed to zero".to_owned(),
        ));
    }

    let inv_h = 1.0 / bandwidth;
    let log_norm = -0.5 * (2.0 * PI).ln() - bandwidth.ln() - n.ln();
    let log_kernels: Vec<f64> = posterior_draws
        .iter()
        .map(|&x| {
            let z = (null_value - x) * inv_h;
            -0.5 * z * z
        })
        .collect();
    let log_post_density = log_norm + logsumexp(&log_kernels);
    let posterior_density = log_post_density.exp();
    let log_bf_10 = prior_density_at_null.ln() - log_post_density;
    let bf_10 = log_bf_10.exp();
    let bf_01 = (-log_bf_10).exp();

    Ok(SavageDickeyResult {
        null_value,
        prior_density: prior_density_at_null,
        posterior_density,
        bandwidth,
        bf_10,
        bf_01,
        log_bf_10,
    })
}
