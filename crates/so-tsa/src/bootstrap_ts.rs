//! Dependent time-series resampling and multiple-model forecast evaluation:
//! Rayon-parallel deterministic Circular Block Bootstrap (Politis & Romano 1992),
//! Moving Block Bootstrap (Künsch 1989), Stationary Bootstrap (Politis & Romano 1994),
//! Hansen (2005) Superior Predictive Ability (SPA) test, and Hansen–Lunde–Nason (2011)
//! Model Confidence Set (MCS).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};
use so_infer::{
    BlockBootstrapPlan, BootstrapEstimate, ResamplingScheme, TimeBlockKind,
    collect_bootstrap_outcomes, draw_time_block_replicate_indices,
};
use so_linalg::{MatRef, validate_finite_mat};
use so_special::{NeumaierSum, autocovariance_fft};

use crate::utils::mean_slice;

/// Overflow-safe replicate-local Sterbenz anchor over active bounds `[active_min, active_max]`.
#[inline]
fn sterbenz_anchor(active_min: f64, active_max: f64) -> f64 {
    if active_min > 0.0 && (active_max - active_min) <= active_min {
        active_min
    } else if active_max < 0.0 && (active_max - active_min) <= -active_max {
        active_max
    } else {
        0.0
    }
}

#[inline]
fn normal_pow2(exp: i32) -> f64 {
    f64::from_bits(((1023 + exp) as u64) << 52)
}

/// Exact binary exponent `e` such that `max_mag * 2^(-e) in [1.0, 2.0)` for any positive
/// finite `f64` (including subnormals down to `2^-1074` and values up to `f64::MAX`).
#[inline]
fn exact_bin_exp(max_mag: f64) -> i32 {
    if !max_mag.is_finite() || max_mag <= 0.0 {
        return 0;
    }
    let mut v = max_mag;
    let mut offset = 0_i32;
    if v < normal_pow2(-512) {
        v *= normal_pow2(512);
        offset = -512;
        if v < normal_pow2(-512) {
            v *= normal_pow2(512);
            offset -= 512;
        }
    } else if v >= normal_pow2(512) {
        v *= normal_pow2(-512);
        offset = 512;
    }
    let biased = ((v.to_bits() >> 52) & 0x7ff) as i32;
    (biased - 1023) + offset
}

/// Exact power-of-two scaling `val * 2^exp` in pure Rust (safe across subnormals and `|exp| > 1022`).
#[inline]
fn scale_by_pow2(mut val: f64, mut exp: i32) -> f64 {
    if val == 0.0 || !val.is_finite() || exp == 0 {
        return val;
    }
    while exp > 1023 {
        val *= normal_pow2(1023);
        exp -= 1023;
        if !val.is_finite() {
            return val;
        }
    }
    while exp < -1022 {
        val *= normal_pow2(-1022);
        exp += 1022;
        if val == 0.0 {
            return val;
        }
    }
    val * normal_pow2(exp)
}

fn collect_time_block_samples(
    context: &str,
    kind: TimeBlockKind,
    n: usize,
    n_boot: usize,
    seed: u64,
) -> SoResult<Vec<Vec<usize>>> {
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if n_boot == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context} requires n_boot >= 1"
        )));
    }
    let mut first = Vec::with_capacity(n);
    draw_time_block_replicate_indices(kind, n, seed, 0, &mut first)?;
    if n_boot == 1 {
        return Ok(vec![first]);
    }
    let rest = (1..n_boot)
        .into_par_iter()
        .map(|b| {
            let mut idx = Vec::with_capacity(n);
            draw_time_block_replicate_indices(kind, n, seed, b, &mut idx)?;
            Ok(idx)
        })
        .collect::<SoResult<Vec<_>>>()?;
    let mut samples = Vec::with_capacity(n_boot);
    samples.push(first);
    samples.extend(rest);
    Ok(samples)
}

/// Generate `n_boot` Rayon-parallel deterministic index samples of length `n` via the
/// Politis–Romano (1992) Circular Block Bootstrap (CBB) with fixed block length `block_len`.
///
/// Block starts are drawn uniformly from `0..n` and wrap modulo `n`, eliminating edge
/// under-representation present in non-wrapping moving blocks. Replicate `b` is bit-identical
/// to 1D [`so_infer::ResamplingPlan::circular_block`].
///
/// # Errors
///
/// Returns [`SoError`] if `n == 0`, `block_len == 0`, `block_len > n`, or `n_boot == 0`.
pub fn circular_block_bootstrap(
    n: usize,
    block_len: usize,
    n_boot: usize,
    seed: u64,
) -> SoResult<Vec<Vec<usize>>> {
    collect_time_block_samples(
        "circular_block_bootstrap",
        TimeBlockKind::CircularBlock { block_len },
        n,
        n_boot,
        seed,
    )
}

/// Generate `n_boot` Rayon-parallel deterministic index samples of length `n` via the
/// Künsch (1989) Moving Block Bootstrap (MBB) with fixed block length `block_len`.
///
/// Block starts are drawn uniformly from `0..=(n - block_len)` without wrap-around.
/// Replicate `b` is bit-identical to 1D [`so_infer::ResamplingPlan::moving_block`].
///
/// # Errors
///
/// Returns [`SoError`] if `n == 0`, `block_len == 0`, `block_len > n`, or `n_boot == 0`.
pub fn moving_block_bootstrap(
    n: usize,
    block_len: usize,
    n_boot: usize,
    seed: u64,
) -> SoResult<Vec<Vec<usize>>> {
    collect_time_block_samples(
        "moving_block_bootstrap",
        TimeBlockKind::MovingBlock { block_len },
        n,
        n_boot,
        seed,
    )
}

/// Generate `n_boot` Rayon-parallel deterministic index samples of length `n` via the
/// Politis–Romano (1994) Stationary Bootstrap with geometric block lengths of mean `avg_block_len`.
///
/// At each time step $t \ge 1$, a new random starting index is drawn with probability
/// $p = 1 / \text{avg\_block\_len}$, otherwise the previous index advances modulo `n`.
/// Replicate `b` is bit-identical to 1D [`so_infer::ResamplingPlan::stationary_block`].
///
/// # Errors
///
/// Returns [`SoError`] if `n == 0`, `avg_block_len < 1.0`, `avg_block_len` is non-finite, or `n_boot == 0`.
pub fn stationary_bootstrap(
    n: usize,
    avg_block_len: f64,
    n_boot: usize,
    seed: u64,
) -> SoResult<Vec<Vec<usize>>> {
    collect_time_block_samples(
        "stationary_bootstrap",
        TimeBlockKind::Stationary { avg_block_len },
        n,
        n_boot,
        seed,
    )
}

/// Evaluate a Rayon-parallel paired time-series [`BootstrapEstimate`] over `series`
/// governed by a [`ResamplingScheme::TimeBlock`] [`BlockBootstrapPlan`].
///
/// Shares the exact same `ResamplingPlan` draws as `so-stats` and `so-reg` producers so
/// time-series statistics (e.g., lag-1 autocorrelation or AR parameters) can be combined
/// directly with means or regression coefficients on the same resampled worlds via
/// [`BootstrapEstimate::try_add`], [`BootstrapEstimate::try_sub`], and
/// [`BootstrapEstimate::try_lincomb`].
///
/// Rejects non-`TimeBlock` plans (to prevent silently applying IID/cluster shuffling to
/// serially dependent series) and deterministically reports the smallest failing replicate
/// index $b_{\min}$ if any replicate fails.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `plan.scheme()` is not [`ResamplingScheme::TimeBlock`],
/// [`SoError::DimensionMismatch`] if `series.len() != plan.n_units()`,
/// [`SoError::NonFiniteInput`] if `series` contains non-finite values, or propagates the
/// deterministic first replicate failure.
pub fn bootstrap_ts_with_plan<F>(
    plan: &BlockBootstrapPlan,
    series: &[f64],
    statistic: F,
) -> SoResult<BootstrapEstimate>
where
    F: Fn(&[f64]) -> SoResult<f64> + Sync,
{
    if !matches!(plan.scheme(), ResamplingScheme::TimeBlock(_)) {
        return Err(SoError::InvalidInput(format!(
            "bootstrap_ts_with_plan requires a 1D TimeBlock ResamplingPlan, got {:?}",
            plan.scheme()
        )));
    }
    let m = plan.n_units();
    if series.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_ts_with_plan series".to_owned(),
            expected: m,
            actual: series.len(),
        });
    }
    validate_finite_slice("series", series)?;

    let estimate = statistic(series)?;
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_ts_with_plan: statistic returned non-finite value on full series".to_owned(),
        ));
    }

    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || (Vec::<usize>::with_capacity(m), Vec::<f64>::with_capacity(m)),
            |(idx_scratch, val_scratch), b| {
                plan.draw_replicate_indices(b, idx_scratch)?;
                val_scratch.clear();
                val_scratch.reserve(idx_scratch.len());
                for &t in idx_scratch.iter() {
                    val_scratch.push(series[t]);
                }
                let val = statistic(val_scratch)?;
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "bootstrap_ts_with_plan: statistic returned non-finite value".to_owned(),
                    ));
                }
                Ok(val)
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_ts_with_plan", outcomes)?;

    BootstrapEstimate::from_replicates(plan.clone(), estimate, replicates, None)
}

/// Evaluate fused multiplicity-weighted annualized Sharpe ratio on equilibrated residuals.
/// Evaluate fused multiplicity-weighted annualized Sharpe ratio using replicate-local
/// Sterbenz anchoring and separate numerator/denominator power-of-two exponent tracking.
fn eval_weighted_sharpe<F>(
    raw_returns: &[f64],
    risk_free: f64,
    sppy_mant: f64,
    e_ppy: i32,
    total: usize,
    get_count: F,
) -> SoResult<f64>
where
    F: Fn(usize) -> u32,
{
    if total < 2 {
        return Err(SoError::InsufficientObservations {
            context: "bootstrap_sharpe_with_plan".to_owned(),
            required: 2,
            actual: total,
        });
    }
    let mut active_min = f64::INFINITY;
    let mut active_max = f64::NEG_INFINITY;
    for (t, &r) in raw_returns.iter().enumerate() {
        if get_count(t) != 0 {
            if r < active_min {
                active_min = r;
            }
            if r > active_max {
                active_max = r;
            }
        }
    }
    if active_min == active_max {
        return Err(SoError::NumericalInstability(
            "bootstrap_sharpe_with_plan: active returns collapsed to a constant plateau (zero standard deviation)"
                .to_owned(),
        ));
    }

    let anchor = sterbenz_anchor(active_min, active_max);
    let max_d = if anchor != 0.0 {
        (active_max - anchor).abs().max((active_min - anchor).abs())
    } else {
        active_min.abs().max(active_max.abs())
    };
    let e_d = exact_bin_exp(max_d);

    let total_f = total as f64;
    let mut d_sum = NeumaierSum::new();
    for (t, &r) in raw_returns.iter().enumerate() {
        let c = get_count(t);
        if c != 0 {
            d_sum.add(f64::from(c) * scale_by_pow2(r - anchor, -e_d));
        }
    }
    let d_mean_eq = d_sum.sum() / total_f;

    let mut max_dev_eq = 0.0_f64;
    for (t, &r) in raw_returns.iter().enumerate() {
        if get_count(t) != 0 {
            let dev = (scale_by_pow2(r - anchor, -e_d) - d_mean_eq).abs();
            if dev > max_dev_eq {
                max_dev_eq = dev;
            }
        }
    }
    if !max_dev_eq.is_finite() || max_dev_eq <= 0.0 {
        return Err(SoError::NumericalInstability(
            "bootstrap_sharpe_with_plan: zero or non-finite replicate standard deviation"
                .to_owned(),
        ));
    }

    let mut ssq = NeumaierSum::new();
    for (t, &r) in raw_returns.iter().enumerate() {
        let c = get_count(t);
        if c != 0 {
            let u = (scale_by_pow2(r - anchor, -e_d) - d_mean_eq) / max_dev_eq;
            ssq.add(f64::from(c) * (u * u));
        }
    }
    let sd_eq = max_dev_eq * (ssq.sum() / ((total - 1) as f64)).sqrt();
    if !sd_eq.is_finite() || sd_eq <= 0.0 {
        return Err(SoError::NumericalInstability(
            "bootstrap_sharpe_with_plan: replicate standard deviation collapsed to zero".to_owned(),
        ));
    }
    // Separate denominator exponent: sd_b == sd_mant * 2^{e_sd} with sd_mant in [1, 2).
    let sd_eq_exp = exact_bin_exp(sd_eq);
    let sd_mant = scale_by_pow2(sd_eq, -sd_eq_exp);
    let e_sd = e_d + sd_eq_exp;

    // Separate numerator exponent over {anchor, risk_free, d_mean = d_mean_eq * 2^{e_d}}.
    // Preserves Sterbenz exactness when `anchor ≈ risk_free` and avoids intermediate overflow
    // when `mean - risk_free > f64::MAX` or `|risk_free| >> max |returns|`.
    let a_exp = (anchor != 0.0).then(|| exact_bin_exp(anchor.abs()));
    let rf_exp = (risk_free != 0.0).then(|| exact_bin_exp(risk_free.abs()));
    let dm_exp = (d_mean_eq != 0.0).then(|| e_d + exact_bin_exp(d_mean_eq.abs()));
    let e_num = [a_exp, rf_exp, dm_exp]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);

    let a_s = scale_by_pow2(anchor, -e_num);
    let rf_s = scale_by_pow2(risk_free, -e_num);
    let dm_s = scale_by_pow2(d_mean_eq, e_d - e_num);
    let excess_s = (a_s - rf_s) + dm_s;

    let ratio_mant = (sppy_mant * excess_s) / sd_mant;
    let sr = scale_by_pow2(ratio_mant, e_ppy + (e_num - e_sd));
    if !sr.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_sharpe_with_plan: Sharpe ratio overflowed f64".to_owned(),
        ));
    }
    Ok(sr)
}

/// Evaluate a Rayon-parallel paired time-series Sharpe ratio [`BootstrapEstimate`]
/// $\widehat{\text{SR}} = \sqrt{A}\,(\bar{r} - r_f) / s_r$ (`ddof = 1`) over `returns`
/// governed by a 1D [`ResamplingScheme::TimeBlock`] [`BlockBootstrapPlan`].
///
/// Uses replicate-local Sterbenz anchoring and separate numerator/denominator power-of-two
/// exponent tracking across the full binary64 range (`1e-300..f64::MAX`), single-pass $O(T)$
/// multiplicity evaluation (`4T` bytes per Rayon thread), mandatory `active_min == active_max`
/// constant-plateau rejection (`SoError::NumericalInstability`), and marks `had_ratio = true`
/// so [`BootstrapEstimate::evidence`] records `denominator_sign_stability`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `plan.scheme()` is not 1D `TimeBlock` or
/// `periods_per_year <= 0.0`, [`SoError::DimensionMismatch`] if `returns.len() != plan.n_units()`,
/// [`SoError::NonFiniteInput`] on non-finite `returns`, `risk_free`, or `periods_per_year`, or
/// [`SoError::NumericalInstability`] if the full series or any replicate collapses to a constant
/// plateau (zero standard deviation) or the final Sharpe ratio overflows `f64`.
pub fn bootstrap_sharpe_with_plan(
    plan: &BlockBootstrapPlan,
    returns: &[f64],
    risk_free: f64,
    periods_per_year: f64,
) -> SoResult<BootstrapEstimate> {
    if !matches!(plan.scheme(), ResamplingScheme::TimeBlock(_)) {
        return Err(SoError::InvalidInput(format!(
            "bootstrap_sharpe_with_plan requires a 1D TimeBlock ResamplingPlan, got {:?}",
            plan.scheme()
        )));
    }
    let t_len = plan.n_units();
    if returns.len() != t_len {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_sharpe_with_plan returns".to_owned(),
            expected: t_len,
            actual: returns.len(),
        });
    }
    validate_finite_slice("returns", returns)?;
    if !risk_free.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "risk_free".to_owned(),
            index: 0,
        });
    }
    validate_positive("periods_per_year", periods_per_year)?;

    let sqrt_ppy = periods_per_year.sqrt();
    let e_ppy = exact_bin_exp(sqrt_ppy);
    let sppy_mant = scale_by_pow2(sqrt_ppy, -e_ppy);

    let estimate = eval_weighted_sharpe(returns, risk_free, sppy_mant, e_ppy, t_len, |_| 1)?;

    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || vec![0_u32; t_len],
            |counts, b| {
                let total = plan.draw_replicate_multiplicities(b, counts)?;
                eval_weighted_sharpe(returns, risk_free, sppy_mant, e_ppy, total, |t| counts[t])
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_sharpe_with_plan", outcomes)?;

    Ok(
        BootstrapEstimate::from_replicates(plan.clone(), estimate, replicates, None)?
            .with_ratio_check(),
    )
}

/// Evaluate Künsch (1989) / Politis–Romano (1992b) Blocks-of-Blocks weighted lag-`lag`
/// autocorrelation using replicate-local Sterbenz anchoring and power-of-two equilibration.
fn eval_bob_acf<F>(raw_series: &[f64], lag: usize, get_weight: F) -> SoResult<f64>
where
    F: Fn(usize) -> u32,
{
    let n_pairs = raw_series.len() - lag;
    let mut total_w = 0usize;
    let mut active_min = f64::INFINITY;
    let mut active_max = f64::NEG_INFINITY;
    for t in 0..n_pairs {
        let w = get_weight(t);
        if w != 0 {
            total_w = total_w.checked_add(w as usize).ok_or_else(|| {
                SoError::NumericalInstability(
                    "bootstrap_acf_with_plan: active lag-tuple count overflowed".to_owned(),
                )
            })?;
            let a = raw_series[t];
            let b = raw_series[t + lag];
            let lo = a.min(b);
            let hi = a.max(b);
            if lo < active_min {
                active_min = lo;
            }
            if hi > active_max {
                active_max = hi;
            }
        }
    }
    if total_w < 2 {
        return Err(SoError::InsufficientObservations {
            context: "bootstrap_acf_with_plan active lag tuples".to_owned(),
            required: 2,
            actual: total_w,
        });
    }
    if active_min == active_max {
        return Err(SoError::NumericalInstability(
            "bootstrap_acf_with_plan: active lag tuples collapsed to a constant plateau (zero variance)"
                .to_owned(),
        ));
    }

    let anchor = sterbenz_anchor(active_min, active_max);
    let max_d = if anchor != 0.0 {
        (active_max - anchor).abs().max((active_min - anchor).abs())
    } else {
        active_min.abs().max(active_max.abs())
    };
    let e_d = exact_bin_exp(max_d);

    let mut loc_acc = NeumaierSum::new();
    for t in 0..n_pairs {
        let w = get_weight(t);
        if w != 0 {
            let za = scale_by_pow2(raw_series[t] - anchor, -e_d);
            let zb = scale_by_pow2(raw_series[t + lag] - anchor, -e_d);
            loc_acc.add(f64::from(w) * (za + zb));
        }
    }
    let w_bar = loc_acc.sum() / (2.0 * (total_w as f64));
    if !w_bar.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_acf_with_plan: pooled tuple mean is non-finite".to_owned(),
        ));
    }

    let mut max_abs = 0.0_f64;
    for t in 0..n_pairs {
        if get_weight(t) != 0 {
            let za = scale_by_pow2(raw_series[t] - anchor, -e_d);
            let zb = scale_by_pow2(raw_series[t + lag] - anchor, -e_d);
            let m = (za - w_bar).abs().max((zb - w_bar).abs());
            if m > max_abs {
                max_abs = m;
            }
        }
    }
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return Err(SoError::NumericalInstability(
            "bootstrap_acf_with_plan: zero or non-finite active tuple spread".to_owned(),
        ));
    }

    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();
    for t in 0..n_pairs {
        let w = get_weight(t);
        if w != 0 {
            let wf = f64::from(w);
            let za = scale_by_pow2(raw_series[t] - anchor, -e_d);
            let zb = scale_by_pow2(raw_series[t + lag] - anchor, -e_d);
            let u = (za - w_bar) / max_abs;
            let v = (zb - w_bar) / max_abs;
            num.add(wf * (u * v));
            den.add(wf * (0.5 * (u * u + v * v)));
        }
    }
    let d = den.sum();
    if !d.is_finite() || d <= 0.0 {
        return Err(SoError::NumericalInstability(
            "bootstrap_acf_with_plan: lag-tuple variance collapsed to zero".to_owned(),
        ));
    }
    let rho = (num.sum() / d).clamp(-1.0, 1.0);
    if !rho.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_acf_with_plan: autocorrelation evaluated to non-finite value".to_owned(),
        ));
    }
    Ok(rho)
}

/// Evaluate a Rayon-parallel paired lag-`lag` autocorrelation [`BootstrapEstimate`] over
/// `series` governed by a 1D [`ResamplingScheme::TimeBlock`] [`BlockBootstrapPlan`] using
/// Künsch (1989) / Politis–Romano (1992b) **Blocks-of-Blocks** lag-tuple weighting.
///
/// Weights the $T - k$ authentic physical lag-$k$ tuples $W_t = (Y_t, Y_{t+k})$ by the shared
/// length-$T$ plan multiplicities $m_t^{*(b)}$ ($t = 0, \dots, T - 1 - k$), eliminating the
/// $O(k / L)$ block-stitch discontinuity bias of naive concatenated resampling while composing
/// directly on the exact same `BlockBootstrapPlan` as `bootstrap_mean_with_plan`,
/// `bootstrap_sd_with_plan`, `bootstrap_sharpe_with_plan`, and `OlsModel::bootstrap_with_plan`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `plan.scheme()` is not 1D `TimeBlock` or `lag` lies
/// outside `1..=T - 2`, [`SoError::InsufficientObservations`] if `T < 3` or any replicate has
/// fewer than 2 active lag tuples, [`SoError::DimensionMismatch`] if `series.len() != plan.n_units()`,
/// [`SoError::NonFiniteInput`] on non-finite `series`, or [`SoError::NumericalInstability`] if
/// full or active lag tuples collapse to a constant plateau.
pub fn bootstrap_acf_with_plan(
    plan: &BlockBootstrapPlan,
    series: &[f64],
    lag: usize,
) -> SoResult<BootstrapEstimate> {
    if !matches!(plan.scheme(), ResamplingScheme::TimeBlock(_)) {
        return Err(SoError::InvalidInput(format!(
            "bootstrap_acf_with_plan requires a 1D TimeBlock ResamplingPlan, got {:?}",
            plan.scheme()
        )));
    }
    let t_len = plan.n_units();
    if series.len() != t_len {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_acf_with_plan series".to_owned(),
            expected: t_len,
            actual: series.len(),
        });
    }
    validate_finite_slice("series", series)?;
    if t_len < 3 {
        return Err(SoError::InsufficientObservations {
            context: "bootstrap_acf_with_plan".to_owned(),
            required: 3,
            actual: t_len,
        });
    }
    if lag == 0 || lag > t_len - 2 {
        return Err(SoError::InvalidInput(format!(
            "bootstrap_acf_with_plan requires 1 <= lag <= T - 2 (T={t_len}), got lag={lag}"
        )));
    }

    let estimate = eval_bob_acf(series, lag, |_| 1)?;

    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || vec![0_u32; t_len],
            |counts, b| {
                plan.draw_replicate_multiplicities(b, counts)?;
                eval_bob_acf(series, lag, |t| counts[t])
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_acf_with_plan", outcomes)?;

    BootstrapEstimate::from_replicates(plan.clone(), estimate, replicates, None)
}

// ============================================================================
// Hansen (2005) Superior Predictive Ability (SPA) Test
// ============================================================================

/// Configuration for [`spa_test`] (Hansen 2005).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpaConfig {
    /// Expected geometric block length for stationary bootstrap (default `10.0`).
    pub avg_block_len: f64,
    /// Number of bootstrap replications (default `1000`).
    pub n_boot: usize,
    /// Studentize relative loss differentials by their long-run standard deviation (default `true`).
    pub studentized: bool,
    /// Deterministic 64-bit RNG seed (default `42`).
    pub seed: u64,
}

impl Default for SpaConfig {
    fn default() -> Self {
        Self {
            avg_block_len: 10.0,
            n_boot: 1000,
            studentized: true,
            seed: 42,
        }
    }
}

/// Output of [`spa_test`] (Hansen 2005 Superior Predictive Ability test).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpaResult {
    /// Observed SPA test statistic $T^{\text{SPA}} = \max\left(0, \max_k \sqrt{T}\,\bar{d}_k / s_k\right)$.
    pub statistic: f64,
    /// Lower (least conservative) SPA p-value recentering all negative means.
    pub p_lower: f64,
    /// Consistent Hansen (2005) SPA p-value recentering only strongly inferior models.
    pub p_consistent: f64,
    /// Upper (White's Reality Check, most conservative) SPA p-value with zero recentering.
    pub p_upper: f64,
    /// Mean relative loss differential $\bar{d}_k = \frac{1}{T}\sum_t (L_{t, 0} - L_{t, k})$ per candidate model.
    pub mean_diff: Vec<f64>,
    /// Politis–Romano stationary-bootstrap long-run standard deviation $\hat{\omega}_k$ per model.
    pub omega_hat: Vec<f64>,
    /// Index of the best-performing candidate model maximizing $\bar{d}_k / s_k$.
    pub best_model_index: usize,
    /// Sample size $T$.
    pub n_obs: usize,
    /// Number of candidate models $M$.
    pub n_models: usize,
}

/// Run Hansen's (2005) Superior Predictive Ability (SPA) test comparing `benchmark_loss`
/// (length $T$) against `model_losses` ($T \times M$).
///
/// Null hypothesis $H_0: \max_k \mathbb{E}[L_{t, 0} - L_{t, k}] \le 0$ (no candidate model
/// outperforms the benchmark). Guarantees $p_{\text{lower}} \le p_{\text{consistent}} \le p_{\text{upper}}$.
///
/// # Errors
///
/// Returns [`SoError`] on shape mismatches, empty inputs, non-finite values, or invalid config.
pub fn spa_test(
    benchmark_loss: &[f64],
    model_losses: MatRef<'_, f64>,
    config: &SpaConfig,
) -> SoResult<SpaResult> {
    validate_finite_slice("spa_test benchmark_loss", benchmark_loss)?;
    validate_finite_mat("spa_test model_losses", model_losses)?;
    let t_len = benchmark_loss.len();
    let m = model_losses.ncols();
    if t_len < 4 {
        return Err(SoError::InsufficientObservations {
            context: "spa_test".to_owned(),
            required: 4,
            actual: t_len,
        });
    }
    if m == 0 {
        return Err(SoError::InvalidInput(
            "spa_test requires at least 1 candidate model column".to_owned(),
        ));
    }
    if model_losses.nrows() != t_len {
        return Err(SoError::DimensionMismatch {
            context: "spa_test model_losses rows".to_owned(),
            expected: t_len,
            actual: model_losses.nrows(),
        });
    }
    validate_positive("SpaConfig::avg_block_len", config.avg_block_len)?;
    if config.avg_block_len < 1.0 {
        return Err(SoError::InvalidInput(format!(
            "SpaConfig::avg_block_len must be >= 1.0, got {}",
            config.avg_block_len
        )));
    }
    if config.n_boot == 0 {
        return Err(SoError::InvalidInput(
            "SpaConfig::n_boot must be >= 1".to_owned(),
        ));
    }

    // Relative performance d_{t, k} = L_{t, 0} - L_{t, k} (positive => model k beats benchmark).
    let mut d_cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut mean_diff = Vec::with_capacity(m);
    let mut omega_hat = Vec::with_capacity(m);

    let tf = t_len as f64;
    let sqrt_t = tf.sqrt();
    let q = (1.0 / config.avg_block_len).clamp(1e-12, 1.0);
    let om_q = 1.0 - q;

    // Precompute Hansen (2005) Eq. (5) stationary-bootstrap kernel weights kappa(T, h).
    let mut kappa = vec![0.0_f64; t_len];
    for (h, slot) in kappa.iter_mut().enumerate().skip(1) {
        let hf = h as f64;
        *slot = ((tf - hf) / tf) * om_q.powi(h as i32) + (hf / tf) * om_q.powi((t_len - h) as i32);
    }

    for k in 0..m {
        let col: Vec<f64> = (0..t_len)
            .map(|t| benchmark_loss[t] - model_losses[(t, k)])
            .collect();
        let d_bar = mean_slice(&col);
        let acov = autocovariance_fft(&col);
        let mut lrv = acov[0];
        for (&gh, &kh) in acov.iter().zip(kappa.iter()).skip(1) {
            lrv += 2.0 * kh * gh;
        }
        let om = lrv.max(acov[0]).max(1e-16).sqrt();
        d_cols.push(col);
        mean_diff.push(d_bar);
        omega_hat.push(om);
    }

    let scales: Vec<f64> = if config.studentized {
        omega_hat.clone()
    } else {
        vec![1.0; m]
    };

    let mut obs_stat = 0.0_f64;
    let mut best_model_index = 0usize;
    let mut best_raw = f64::NEG_INFINITY;
    for k in 0..m {
        let score = sqrt_t * mean_diff[k] / scales[k];
        if score > best_raw {
            best_raw = score;
            best_model_index = k;
        }
        if score > obs_stat {
            obs_stat = score;
        }
    }

    // Hansen (2005) consistent recentering threshold -sqrt(2 ln ln T).
    let ln_ln_t = tf.ln().max(1.0001).ln().max(1e-6);
    let thresh = (2.0 * ln_ln_t).sqrt();

    let mu_lower: Vec<f64> = mean_diff.iter().map(|&d| d.min(0.0)).collect();
    let mu_consistent: Vec<f64> = mean_diff
        .iter()
        .zip(omega_hat.iter())
        .map(|(&d, &om)| if sqrt_t * d / om <= -thresh { d } else { 0.0 })
        .collect();

    let sb_kind = TimeBlockKind::Stationary {
        avg_block_len: config.avg_block_len,
    };
    let inv_t = 1.0 / tf;

    // Stream stationary-bootstrap indices in O(T) per-thread scratch instead of materializing B x T.
    let boot_stats: Vec<(f64, f64, f64)> = (0..config.n_boot)
        .into_par_iter()
        .map_init(
            || Vec::<usize>::with_capacity(t_len),
            |idxs, b| -> SoResult<(f64, f64, f64)> {
                draw_time_block_replicate_indices(sb_kind, t_len, config.seed, b, idxs)?;
                let mut t_lo = 0.0_f64;
                let mut t_con = 0.0_f64;
                let mut t_hi = 0.0_f64;
                for k in 0..m {
                    let col = &d_cols[k];
                    let mut sum = NeumaierSum::new();
                    for &ti in idxs.iter() {
                        sum.add(col[ti]);
                    }
                    let d_star = sum.sum() * inv_t;
                    let centered = d_star - mean_diff[k];
                    let inv_s = sqrt_t / scales[k];
                    t_lo = t_lo.max((centered + mu_lower[k]) * inv_s);
                    t_con = t_con.max((centered + mu_consistent[k]) * inv_s);
                    t_hi = t_hi.max(centered * inv_s);
                }
                Ok((t_lo, t_con, t_hi))
            },
        )
        .collect::<SoResult<Vec<_>>>()?;

    let mut c_lo = 0usize;
    let mut c_con = 0usize;
    let mut c_hi = 0usize;
    for &(tl, tc, th) in &boot_stats {
        if tl > obs_stat {
            c_lo += 1;
        }
        if tc > obs_stat {
            c_con += 1;
        }
        if th > obs_stat {
            c_hi += 1;
        }
    }
    let nb = config.n_boot as f64;

    Ok(SpaResult {
        statistic: obs_stat,
        p_lower: (c_lo as f64) / nb,
        p_consistent: (c_con as f64) / nb,
        p_upper: (c_hi as f64) / nb,
        mean_diff,
        omega_hat,
        best_model_index,
        n_obs: t_len,
        n_models: m,
    })
}

// ============================================================================
// Hansen–Lunde–Nason (2011) Model Confidence Set (MCS)
// ============================================================================

/// Equivalence test statistic used in [`model_confidence_set`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McsStat {
    /// Pairwise range statistic $T_R = \max_{i, j \in \mathcal{M}} |t_{ij}|$.
    #[default]
    Range,
    /// Deviation-from-average maximum statistic $T_{\max} = \max_{i \in \mathcal{M}} t_{i \cdot}$.
    Max,
}

/// Configuration for [`model_confidence_set`] (Hansen, Lunde & Nason 2011).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McsConfig {
    /// Significance level $\alpha \in (0, 1)$ defining the $(1 - \alpha)$ Model Confidence Set (default `0.05`).
    pub alpha: f64,
    /// Expected geometric block length for stationary bootstrap (default `10.0`).
    pub avg_block_len: f64,
    /// Number of bootstrap replications (default `1000`).
    pub n_boot: usize,
    /// Equivalence test statistic (`Range` or `Max`).
    pub stat: McsStat,
    /// Deterministic 64-bit RNG seed (default `42`).
    pub seed: u64,
}

impl Default for McsConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            avg_block_len: 10.0,
            n_boot: 1000,
            stat: McsStat::Range,
            seed: 42,
        }
    }
}

/// Result of [`model_confidence_set`] (Hansen, Lunde & Nason 2011).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McsResult {
    /// Indices of models retained in the $(1 - \alpha)$ superior set (`p_values[i] >= alpha`).
    pub included: Vec<usize>,
    /// Indices of models eliminated as inferior (`p_values[i] < alpha`).
    pub excluded: Vec<usize>,
    /// Monotone MCS p-value for each model `0..M` (final surviving model has p-value `1.0`).
    pub p_values: Vec<f64>,
    /// Complete elimination order from worst-performing first to best-performing survivor last.
    pub elimination_order: Vec<usize>,
    /// Sample mean loss per model.
    pub mean_losses: Vec<f64>,
    /// Configured significance level `alpha`.
    pub alpha: f64,
    /// Equivalence statistic used (`Range` or `Max`).
    pub stat: McsStat,
    /// Sample size $T$.
    pub n_obs: usize,
    /// Total number of candidate models $M$.
    pub n_models: usize,
}

/// Compute the Hansen–Lunde–Nason (2011) Model Confidence Set (MCS) over loss matrix
/// `losses` (`T x M`, smaller values indicate better predictive accuracy).
///
/// Sequentially eliminates the worst model using stationary-bootstrap equivalence tests
/// ($T_R$ or $T_{\max}$) until no remaining model can be rejected at level `config.alpha`.
///
/// # Errors
///
/// Returns [`SoError`] if `losses` has fewer than 2 columns or fewer than 4 rows,
/// contains non-finite values, or `config` parameters are invalid.
pub fn model_confidence_set(losses: MatRef<'_, f64>, config: &McsConfig) -> SoResult<McsResult> {
    validate_finite_mat("model_confidence_set losses", losses)?;
    let t_len = losses.nrows();
    let m = losses.ncols();
    if t_len < 4 {
        return Err(SoError::InsufficientObservations {
            context: "model_confidence_set".to_owned(),
            required: 4,
            actual: t_len,
        });
    }
    if m < 2 {
        return Err(SoError::InvalidInput(format!(
            "model_confidence_set requires at least 2 models, got {m}"
        )));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 || config.alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "McsConfig::alpha must lie in (0, 1), got {}",
            config.alpha
        )));
    }

    validate_positive("McsConfig::avg_block_len", config.avg_block_len)?;
    if config.avg_block_len < 1.0 {
        return Err(SoError::InvalidInput(format!(
            "McsConfig::avg_block_len must be >= 1.0, got {}",
            config.avg_block_len
        )));
    }
    if config.n_boot == 0 {
        return Err(SoError::InvalidInput(
            "McsConfig::n_boot must be >= 1".to_owned(),
        ));
    }

    let tf = t_len as f64;
    let inv_t = 1.0 / tf;
    let mut mean_losses = Vec::with_capacity(m);
    for j in 0..m {
        let mut s = NeumaierSum::new();
        for t in 0..t_len {
            s.add(losses[(t, j)]);
        }
        mean_losses.push(s.sum() * inv_t);
    }

    // Stream stationary-bootstrap indices in O(T) per-thread scratch to build B x M means.
    let sb_kind = TimeBlockKind::Stationary {
        avg_block_len: config.avg_block_len,
    };
    let boot_means: Vec<Vec<f64>> = (0..config.n_boot)
        .into_par_iter()
        .map_init(
            || Vec::<usize>::with_capacity(t_len),
            |idxs, b| -> SoResult<Vec<f64>> {
                draw_time_block_replicate_indices(sb_kind, t_len, config.seed, b, idxs)?;
                let mut row = Vec::with_capacity(m);
                for j in 0..m {
                    let mut s = NeumaierSum::new();
                    for &ti in idxs.iter() {
                        s.add(losses[(ti, j)]);
                    }
                    row.push(s.sum() * inv_t);
                }
                Ok(row)
            },
        )
        .collect::<SoResult<Vec<_>>>()?;

    let n_boot = config.n_boot;
    let nb_f = n_boot as f64;
    let mut active: Vec<usize> = (0..m).collect();
    let mut p_values = vec![1.0_f64; m];
    let mut elimination_order = Vec::with_capacity(m);
    let mut prev_p = 0.0_f64;

    while active.len() > 1 {
        let k = active.len();
        let (obs_stat, boot_stats, elim_pos) = match config.stat {
            McsStat::Max => {
                // d_{i.} = L_i - avg_{j in active} L_j
                let avg_loss: f64 =
                    active.iter().map(|&i| mean_losses[i]).sum::<f64>() / (k as f64);
                let d_bar: Vec<f64> = active.iter().map(|&i| mean_losses[i] - avg_loss).collect();

                let boot_d: Vec<Vec<f64>> = boot_means
                    .iter()
                    .map(|bm| {
                        let b_avg: f64 = active.iter().map(|&i| bm[i]).sum::<f64>() / (k as f64);
                        active.iter().map(|&i| bm[i] - b_avg).collect()
                    })
                    .collect();

                let mut se = vec![0.0_f64; k];
                for pos in 0..k {
                    let db = d_bar[pos];
                    let var: f64 = boot_d
                        .iter()
                        .map(|bd| {
                            let diff = bd[pos] - db;
                            diff * diff
                        })
                        .sum::<f64>()
                        / nb_f;
                    se[pos] = var.max(1e-18).sqrt();
                }

                let mut t_max = f64::NEG_INFINITY;
                let mut worst_pos = 0usize;
                for pos in 0..k {
                    let ti = d_bar[pos] / se[pos];
                    if ti > t_max {
                        t_max = ti;
                        worst_pos = pos;
                    }
                }

                let b_stats: Vec<f64> = boot_d
                    .iter()
                    .map(|bd| {
                        let mut mx = f64::NEG_INFINITY;
                        for (&bdv, (&db, &sv)) in bd.iter().zip(d_bar.iter().zip(se.iter())) {
                            mx = mx.max((bdv - db) / sv);
                        }
                        mx
                    })
                    .collect();

                (t_max, b_stats, worst_pos)
            }
            McsStat::Range => {
                // Pairwise t_{ij} = (L_i - L_j) / se(L_i - L_j)
                let mut d_pair = vec![0.0_f64; k * k];
                let mut se_pair = vec![1.0_f64; k * k];
                for a in 0..k {
                    let ia = active[a];
                    for b in (a + 1)..k {
                        let ib = active[b];
                        let dab = mean_losses[ia] - mean_losses[ib];
                        let var: f64 = boot_means
                            .iter()
                            .map(|bm| {
                                let diff = (bm[ia] - bm[ib]) - dab;
                                diff * diff
                            })
                            .sum::<f64>()
                            / nb_f;
                        let s = var.max(1e-18).sqrt();
                        d_pair[a * k + b] = dab;
                        d_pair[b * k + a] = -dab;
                        se_pair[a * k + b] = s;
                        se_pair[b * k + a] = s;
                    }
                }

                let mut t_range = 0.0_f64;
                let mut worst_pos = 0usize;
                let mut worst_score = f64::NEG_INFINITY;
                for a in 0..k {
                    let mut max_a = f64::NEG_INFINITY;
                    for b in 0..k {
                        if a == b {
                            continue;
                        }
                        let t_ab = d_pair[a * k + b] / se_pair[a * k + b];
                        t_range = t_range.max(t_ab.abs());
                        max_a = max_a.max(t_ab);
                    }
                    if max_a > worst_score {
                        worst_score = max_a;
                        worst_pos = a;
                    }
                }

                let b_stats: Vec<f64> = boot_means
                    .par_iter()
                    .map(|bm| {
                        let mut mx = 0.0_f64;
                        for a in 0..k {
                            let ia = active[a];
                            for b in (a + 1)..k {
                                let ib = active[b];
                                let centered = (bm[ia] - bm[ib]) - d_pair[a * k + b];
                                mx = mx.max((centered / se_pair[a * k + b]).abs());
                            }
                        }
                        mx
                    })
                    .collect();

                (t_range, b_stats, worst_pos)
            }
        };

        let exceed = boot_stats.iter().filter(|&&tb| tb > obs_stat).count();
        let p_step = (exceed as f64) / nb_f;
        let p_mcs = p_step.max(prev_p).min(1.0);
        prev_p = p_mcs;

        let elim_model = active.remove(elim_pos);
        p_values[elim_model] = p_mcs;
        elimination_order.push(elim_model);
    }

    if let Some(&survivor) = active.first() {
        p_values[survivor] = 1.0;
        elimination_order.push(survivor);
    }

    let mut included = Vec::new();
    let mut excluded = Vec::new();
    for (idx, &pv) in p_values.iter().enumerate() {
        if pv >= config.alpha {
            included.push(idx);
        } else {
            excluded.push(idx);
        }
    }

    Ok(McsResult {
        included,
        excluded,
        p_values,
        elimination_order,
        mean_losses,
        alpha: config.alpha,
        stat: config.stat,
        n_obs: t_len,
        n_models: m,
    })
}
