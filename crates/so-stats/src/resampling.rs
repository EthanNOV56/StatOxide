//! Deterministic Rayon-parallel resampling methods: nonparametric bootstrap
//! (Percentile, Basic, BCa, and Studentized), leave-one-out jackknife, and
//! two-sample / paired / correlation permutation tests.
//!
//! Every parallel routine splits per-replicate RNG streams via [`SoRng::split_stream`],
//! guaranteeing bit-identical results across thread counts and CPU schedules.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, SoRng, validate_finite_slice,
};
use so_infer::{
    BootstrapEstimate, ResamplingPlan, ResamplingScheme, Rows, bca_ci_endpoints,
    collect_bootstrap_outcomes,
};
use so_linalg::{accurate_mean, accurate_mean_and_residuals, neumaier_sum};
use so_special::NeumaierSum;

use crate::correlation::pearson_r_raw;
use crate::descriptive::{
    QuantileMethod, mean_and_sse, mean_unchecked, quantile_sorted_unchecked, validate_alpha,
    validate_min_len_finite, validate_non_empty_finite, validate_same_len_finite,
};

/// Confidence interval construction method for [`bootstrap_ci`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootstrapMethod {
    /// Efron's percentile interval $[Q_{\alpha/2}(\theta^*), Q_{1-\alpha/2}(\theta^*)]$.
    Percentile,
    /// Basic (reverse-percentile / pivotal) interval $[2\hat{\theta} - Q_{1-\alpha/2}, 2\hat{\theta} - Q_{\alpha/2}]$.
    Basic,
    /// Efron (1987) bias-corrected and accelerated (BCa) interval with exact jackknife acceleration.
    #[default]
    Bca,
    /// Bootstrap-$t$ (studentized) pivotal interval using nested SE estimation.
    Studentized,
}

/// Output of [`bootstrap_ci`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BootstrapResult {
    /// Observed statistic $\hat{\theta}$ evaluated on the original sample.
    pub estimate: f64,
    /// Bootstrap bias estimate $\bar{\theta}^* - \hat{\theta}$.
    pub bias: f64,
    /// Bootstrap standard error (sample SD of replicates, `ddof = 1`).
    pub std_error: f64,
    /// Constructed confidence interval at the requested confidence level.
    pub conf_int: ConfInt,
    /// Interval construction method used.
    pub method: BootstrapMethod,
    /// Number of bootstrap replicates $B$.
    pub n_boot: usize,
    /// All $B$ deterministic bootstrap replicate values in replicate index order.
    pub replicates: Vec<f64>,
}

/// Output of [`jackknife`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JackknifeResult {
    /// Observed statistic $\hat{\theta}$ evaluated on the full sample.
    pub estimate: f64,
    /// Quenouille–Tukey jackknife bias estimate $(n - 1)(\bar{\theta}_{(\cdot)} - \hat{\theta})$.
    pub bias: f64,
    /// Bias-corrected jackknife estimator $n\hat{\theta} - (n - 1)\bar{\theta}_{(\cdot)}$.
    pub bias_corrected_estimate: f64,
    /// Jackknife standard error $\sqrt{\frac{n - 1}{n}\sum_i (\hat{\theta}_{(-i)} - \bar{\theta}_{(\cdot)})^2}$.
    pub std_error: f64,
    /// Leave-one-out replicate values $\hat{\theta}_{(-i)}$ for $i = 0 \dots n - 1$.
    pub leave_one_out: Vec<f64>,
    /// Tukey pseudo-values $\tilde{\theta}_i = n\hat{\theta} - (n - 1)\hat{\theta}_{(-i)}$.
    pub pseudo_values: Vec<f64>,
}

/// Design structure for [`permutation_test`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermutationKind {
    /// Independent two-sample difference-in-means permutation test ($\bar{x} - \bar{y}$).
    #[default]
    TwoSample,
    /// Paired sign-flip randomization test on mean difference $\overline{x - y}$.
    Paired,
    /// Exact shuffle test of Pearson correlation $r(x, y)$.
    Correlation,
}

/// Leave-one-out jackknife bias, standard error, and Tukey pseudo-values.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `data.len() < 2`,
/// [`SoError::NonFiniteInput`] if `data` contains non-finite values, or
/// [`SoError::NumericalInstability`] if `statistic` returns a non-finite value.
pub fn jackknife<F>(data: &[f64], statistic: F) -> SoResult<JackknifeResult>
where
    F: Fn(&[f64]) -> f64,
{
    validate_min_len_finite("jackknife", "data", data, 2)?;
    let n = data.len();
    let nf = n as f64;
    let estimate = statistic(data);
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "jackknife: statistic returned non-finite value on full sample".to_owned(),
        ));
    }

    let mut leave_one_out = Vec::with_capacity(n);
    let mut sub = Vec::with_capacity(n - 1);
    for drop_idx in 0..n {
        sub.clear();
        sub.extend_from_slice(&data[..drop_idx]);
        sub.extend_from_slice(&data[drop_idx + 1..]);
        let val = statistic(&sub);
        if !val.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "jackknife: statistic returned non-finite value when omitting index {drop_idx}"
            )));
        }
        leave_one_out.push(val);
    }

    let (loo_mean, loo_sse) = mean_and_sse(&leave_one_out);
    let bias = (nf - 1.0) * (loo_mean - estimate);
    let bias_corrected_estimate = estimate - bias;
    let std_error = (((nf - 1.0) / nf) * loo_sse).sqrt();
    let pseudo_values: Vec<f64> = leave_one_out
        .iter()
        .map(|&v| nf * estimate - (nf - 1.0) * v)
        .collect();

    Ok(JackknifeResult {
        estimate,
        bias,
        bias_corrected_estimate,
        std_error,
        leave_one_out,
        pseudo_values,
    })
}

/// Compute a fast within-replicate SE for studentized bootstrap (exact jackknife for $n \le 60$,
/// nested 50-draw bootstrap using the replicate's child stream for $n > 60$).
fn inner_se<F>(sample: &[f64], statistic: &F, rng: &mut SoRng) -> SoResult<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let n = sample.len();
    if n <= 60 {
        return Ok(jackknife(sample, statistic)?.std_error);
    }
    const M_INNER: usize = 50;
    let mut inner_vals = Vec::with_capacity(M_INNER);
    let mut buf = vec![0.0_f64; n];
    for _ in 0..M_INNER {
        let idxs = rng.sample_indices_with_replacement(n, n)?;
        for (slot, &idx) in buf.iter_mut().zip(idxs.iter()) {
            *slot = sample[idx];
        }
        let v = statistic(&buf);
        if !v.is_finite() {
            return Err(SoError::NumericalInstability(
                "bootstrap_ci (studentized): inner statistic returned non-finite value".to_owned(),
            ));
        }
        inner_vals.push(v);
    }
    let (_, sse) = mean_and_sse(&inner_vals);
    Ok((sse / ((M_INNER - 1) as f64)).sqrt())
}

/// Deterministic Rayon-parallel nonparametric bootstrap confidence interval.
///
/// Replicate `b` uses `SoRng::seed(seed).split_stream(b as u64)`, guaranteeing bitwise
/// reproducibility regardless of `RAYON_NUM_THREADS`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `data.len() < 2`,
/// [`SoError::InvalidInput`] if `n_boot < 10` or `confidence_level` lies outside `(0, 1)`,
/// [`SoError::NonFiniteInput`] on non-finite input, or [`SoError::NumericalInstability`] if
/// `statistic` yields non-finite values or BCa encounters an outside-hull `z0`, zero
/// jackknife influence variance, or a crossed transformation pole `1 - a * (z0 + z) <= 0`.
pub fn bootstrap_ci<F>(
    data: &[f64],
    statistic: F,
    n_boot: usize,
    confidence_level: f64,
    method: BootstrapMethod,
    seed: u64,
) -> SoResult<BootstrapResult>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    validate_min_len_finite("bootstrap_ci", "data", data, 2)?;
    validate_alpha("confidence_level", confidence_level)?;
    if n_boot < 10 {
        return Err(SoError::InvalidInput(format!(
            "bootstrap_ci requires n_boot >= 10, got {n_boot}"
        )));
    }

    let n = data.len();
    let estimate = statistic(data);
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_ci: statistic returned non-finite value on original sample".to_owned(),
        ));
    }

    let parent = SoRng::seed(seed);
    let alpha = 1.0 - confidence_level;
    let half_alpha = 0.5 * alpha;

    let (replicates, t_pivots) = if method == BootstrapMethod::Studentized {
        let pairs: Vec<(f64, f64)> = (0..n_boot)
            .into_par_iter()
            .map(|b| -> SoResult<(f64, f64)> {
                let mut rng = parent.split_stream(b as u64);
                let idxs = rng.sample_indices_with_replacement(n, n)?;
                let sample: Vec<f64> = idxs.iter().map(|&idx| data[idx]).collect();
                let val = statistic(&sample);
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "bootstrap_ci: statistic returned non-finite value on replicate".to_owned(),
                    ));
                }
                let se_b = inner_se(&sample, &statistic, &mut rng)?;
                let t_val = if se_b > 0.0 {
                    (val - estimate) / se_b
                } else {
                    0.0
                };
                Ok((val, t_val))
            })
            .collect::<SoResult<Vec<_>>>()?;
        let mut reps = Vec::with_capacity(n_boot);
        let mut pivs = Vec::with_capacity(n_boot);
        for (v, t) in pairs {
            reps.push(v);
            pivs.push(t);
        }
        (reps, Some(pivs))
    } else {
        let reps: Vec<f64> = (0..n_boot)
            .into_par_iter()
            .map(|b| -> SoResult<f64> {
                let mut rng = parent.split_stream(b as u64);
                let idxs = rng.sample_indices_with_replacement(n, n)?;
                let sample: Vec<f64> = idxs.iter().map(|&idx| data[idx]).collect();
                let val = statistic(&sample);
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "bootstrap_ci: statistic returned non-finite value on replicate".to_owned(),
                    ));
                }
                Ok(val)
            })
            .collect::<SoResult<Vec<_>>>()?;
        (reps, None)
    };

    let (rep_mean, rep_sse) = mean_and_sse(&replicates);
    let bias = rep_mean - estimate;
    let std_error = (rep_sse / ((n_boot - 1) as f64)).sqrt();

    let mut sorted = replicates.clone();
    sorted.sort_unstable_by(f64::total_cmp);

    let (lo, hi) = if sorted[0] == sorted[n_boot - 1] && sorted[0] == estimate {
        (estimate, estimate)
    } else {
        match method {
            BootstrapMethod::Percentile => (
                quantile_sorted_unchecked(&sorted, half_alpha, QuantileMethod::R7),
                quantile_sorted_unchecked(&sorted, 1.0 - half_alpha, QuantileMethod::R7),
            ),
            BootstrapMethod::Basic => {
                let q_lo = quantile_sorted_unchecked(&sorted, half_alpha, QuantileMethod::R7);
                let q_hi = quantile_sorted_unchecked(&sorted, 1.0 - half_alpha, QuantileMethod::R7);
                (estimate + (estimate - q_hi), estimate + (estimate - q_lo))
            }
            BootstrapMethod::Bca => {
                let jk = jackknife(data, &statistic)?;
                bca_ci_endpoints(
                    estimate,
                    &replicates,
                    &sorted,
                    &jk.leave_one_out,
                    confidence_level,
                )?
            }
            BootstrapMethod::Studentized => {
                let se_hat = jackknife(data, &statistic)?.std_error;
                let effective_se = if se_hat > 0.0 { se_hat } else { std_error };
                let mut pivs = t_pivots.unwrap_or_default();
                pivs.sort_unstable_by(f64::total_cmp);
                let q_lo = quantile_sorted_unchecked(&pivs, half_alpha, QuantileMethod::R7);
                let q_hi = quantile_sorted_unchecked(&pivs, 1.0 - half_alpha, QuantileMethod::R7);
                (
                    estimate - q_hi * effective_se,
                    estimate - q_lo * effective_se,
                )
            }
        }
    };

    let conf_int = ConfInt::new(lo, hi, confidence_level)?;
    Ok(BootstrapResult {
        estimate,
        bias,
        std_error,
        conf_int,
        method,
        n_boot,
        replicates,
    })
}

/// Evaluate a Rayon-parallel paired [`BootstrapEstimate`] for an arbitrary scalar
/// `statistic` over `data` aligned 1-to-1 with `plan.rows()`.
///
/// Reuses $O(m)$ per-thread scratch buffers, preserves variable resampled observation
/// counts $M^{*(b)}$ for unbalanced one-way clusters, computes frame-level LOO/LOCO
/// jackknife vectors when supported by `plan.scheme()`, and deterministically reports the
/// smallest failing replicate index $b_{\min}$ if any replicate fails (never silently
/// dropping failed draws).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `data.len() != plan.n_units()`,
/// [`SoError::NonFiniteInput`] if `data` contains non-finite values, or propagates the
/// deterministic first replicate failure.
pub fn bootstrap_with_plan<F>(
    plan: &ResamplingPlan,
    data: &[f64],
    statistic: F,
) -> SoResult<BootstrapEstimate>
where
    F: Fn(&[f64]) -> SoResult<f64> + Sync,
{
    let m = plan.n_units();
    if data.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_with_plan data".to_owned(),
            expected: m,
            actual: data.len(),
        });
    }
    validate_finite_slice("data", data)?;

    let estimate = statistic(data)?;
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_with_plan: statistic returned non-finite value on full sample".to_owned(),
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
                for &i in idx_scratch.iter() {
                    val_scratch.push(data[i]);
                }
                let val = statistic(val_scratch)?;
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "bootstrap_with_plan: statistic returned non-finite value".to_owned(),
                    ));
                }
                Ok(val)
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_with_plan", outcomes)?;

    let jackknife_loo = match plan.scheme() {
        ResamplingScheme::IidUnits => {
            let mut loo = Vec::with_capacity(m);
            let mut sub = Vec::with_capacity(m - 1);
            let mut ok = true;
            for drop_u in 0..m {
                sub.clear();
                sub.extend_from_slice(&data[..drop_u]);
                sub.extend_from_slice(&data[drop_u + 1..]);
                match statistic(&sub) {
                    Ok(v) if v.is_finite() => loo.push(v),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok { Some(loo) } else { None }
        }
        ResamplingScheme::OneWayCluster => {
            if let Some(g) = plan.jackknife_units() {
                let mut loo = Vec::with_capacity(g);
                let mut dropped = vec![false; m];
                let mut sub = Vec::with_capacity(m);
                let mut ok = true;
                for drop_g in 0..g {
                    let Some(members) = plan.cluster_members(drop_g) else {
                        ok = false;
                        break;
                    };
                    for &idx in members {
                        dropped[idx] = true;
                    }
                    sub.clear();
                    for (idx, &val) in data.iter().enumerate() {
                        if !dropped[idx] {
                            sub.push(val);
                        }
                    }
                    for &idx in members {
                        dropped[idx] = false;
                    }
                    if sub.is_empty() {
                        ok = false;
                        break;
                    }
                    match statistic(&sub) {
                        Ok(v) if v.is_finite() => loo.push(v),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok { Some(loo) } else { None }
            } else {
                None
            }
        }
        ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
    };

    BootstrapEstimate::from_replicates(plan.clone(), estimate, replicates, jackknife_loo)
}

/// Evaluate a Rayon-parallel paired [`BootstrapEstimate`] on a subgroup selection
/// `subgroup_rows` ($\subseteq$ `plan.rows()`) induced from the shared frame `plan`.
///
/// Each replicate restricts the frame's resampled world to units in `subgroup_rows` (failing
/// deterministically if any replicate leaves the subgroup empty or causes `statistic` to fail).
/// Frame-level LOO/LOCO jackknife entries for deleted units/clusters disjoint from
/// `subgroup_rows` reuse the full-subgroup `estimate` identically in $O(1)$ without refitting,
/// guaranteeing 0-ULP paired BCa parity with joint cross-domain pipelines.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `subgroup_data.len() != subgroup_rows.len()`,
/// [`SoError::NonFiniteInput`] on non-finite values, [`SoError::InvalidInput`] if
/// `subgroup_rows` is not a subset of `plan.rows()` on the same root sample, or propagates
/// the deterministic first replicate failure.
pub fn bootstrap_subgroup_with_plan<F>(
    plan: &ResamplingPlan,
    subgroup_rows: &Rows,
    subgroup_data: &[f64],
    statistic: F,
) -> SoResult<BootstrapEstimate>
where
    F: Fn(&[f64]) -> SoResult<f64> + Sync,
{
    let sub_len = subgroup_rows.len();
    if subgroup_data.len() != sub_len {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_subgroup_with_plan subgroup_data".to_owned(),
            expected: sub_len,
            actual: subgroup_data.len(),
        });
    }
    validate_finite_slice("subgroup_data", subgroup_data)?;
    let sub_to_frame = plan.map_subgroup_rows(subgroup_rows)?;

    let m = plan.n_units();
    let mut frame_to_sub = vec![usize::MAX; m];
    for (sub_k, &frame_i) in sub_to_frame.iter().enumerate() {
        frame_to_sub[frame_i] = sub_k;
    }

    let estimate = statistic(subgroup_data)?;
    if !estimate.is_finite() {
        return Err(SoError::NumericalInstability(
            "bootstrap_subgroup_with_plan: statistic returned non-finite value on full subgroup"
                .to_owned(),
        ));
    }

    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || {
                (
                    Vec::<usize>::with_capacity(m),
                    Vec::<f64>::with_capacity(sub_len),
                )
            },
            |(idx_scratch, val_scratch), b| {
                plan.draw_replicate_indices(b, idx_scratch)?;
                val_scratch.clear();
                for &frame_i in idx_scratch.iter() {
                    let sub_k = frame_to_sub[frame_i];
                    if sub_k != usize::MAX {
                        val_scratch.push(subgroup_data[sub_k]);
                    }
                }
                if val_scratch.is_empty() {
                    return Err(SoError::InsufficientObservations {
                        context: "bootstrap_subgroup_with_plan empty subgroup draw".to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                let val = statistic(val_scratch)?;
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "bootstrap_subgroup_with_plan: statistic returned non-finite value"
                            .to_owned(),
                    ));
                }
                Ok(val)
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_subgroup_with_plan", outcomes)?;

    let jackknife_loo = match plan.scheme() {
        ResamplingScheme::IidUnits => {
            let mut loo = Vec::with_capacity(m);
            let mut sub = Vec::with_capacity(sub_len.saturating_sub(1));
            let mut ok = true;
            for &sub_k in &frame_to_sub {
                if sub_k == usize::MAX {
                    // Deleted frame unit is outside the subgroup: exact O(1) invariance.
                    loo.push(estimate);
                    continue;
                }
                if sub_len <= 1 {
                    ok = false;
                    break;
                }
                sub.clear();
                sub.extend_from_slice(&subgroup_data[..sub_k]);
                sub.extend_from_slice(&subgroup_data[sub_k + 1..]);
                match statistic(&sub) {
                    Ok(v) if v.is_finite() => loo.push(v),
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok { Some(loo) } else { None }
        }
        ResamplingScheme::OneWayCluster => {
            if let Some(g) = plan.jackknife_units() {
                let mut loo = Vec::with_capacity(g);
                let mut dropped_sub = vec![false; sub_len];
                let mut sub = Vec::with_capacity(sub_len);
                let mut ok = true;
                for drop_g in 0..g {
                    let Some(members) = plan.cluster_members(drop_g) else {
                        ok = false;
                        break;
                    };
                    let mut touched = 0usize;
                    for &frame_i in members {
                        let sub_k = frame_to_sub[frame_i];
                        if sub_k != usize::MAX {
                            dropped_sub[sub_k] = true;
                            touched += 1;
                        }
                    }
                    if touched == 0 {
                        // Deleted cluster has zero members in subgroup: exact O(1) invariance.
                        loo.push(estimate);
                        continue;
                    }
                    sub.clear();
                    for (sub_k, &val) in subgroup_data.iter().enumerate() {
                        if !dropped_sub[sub_k] {
                            sub.push(val);
                        }
                    }
                    for &frame_i in members {
                        let sub_k = frame_to_sub[frame_i];
                        if sub_k != usize::MAX {
                            dropped_sub[sub_k] = false;
                        }
                    }
                    if sub.is_empty() {
                        ok = false;
                        break;
                    }
                    match statistic(&sub) {
                        Ok(v) if v.is_finite() => loo.push(v),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok { Some(loo) } else { None }
            } else {
                None
            }
        }
        ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
    };

    BootstrapEstimate::from_replicates(plan.clone(), estimate, replicates, jackknife_loo)
}

/// Overflow-safe replicate-local Sterbenz anchor over active bounds `[active_min, active_max]`.
///
/// When all active values share one sign and satisfy `max / min <= 2` (equivalently
/// `max - min <= |min|`), subtracting the anchor is 0-ULP exact in IEEE-754 binary64
/// by Sterbenz's Lemma. Otherwise returns `0.0` (spread is $\Theta(\max |y|)$ so location
/// cancellation cannot occur).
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

/// Replicate-local Sterbenz-anchored, power-of-two equilibrated weighted sample mean.
///
/// Guarantees 0-ULP constant-plateau preservation (`active_min == active_max => active_min`),
/// eliminates ghost-outlier mantissa absorption when an extreme spike is absent from a
/// replicate, and remains exact across `1e-300..1e308` and `1e13 + noise`.
fn weighted_mean_with_counts<F>(values: &[f64], get_count: F, context: &str) -> SoResult<f64>
where
    F: Fn(usize) -> u32,
{
    let mut total = 0usize;
    let mut active_min = f64::INFINITY;
    let mut active_max = f64::NEG_INFINITY;
    for (k, &y) in values.iter().enumerate() {
        let c = get_count(k);
        if c != 0 {
            total = total.checked_add(c as usize).ok_or_else(|| {
                SoError::NumericalInstability(format!("{context}: replicate count overflowed"))
            })?;
            if y < active_min {
                active_min = y;
            }
            if y > active_max {
                active_max = y;
            }
        }
    }
    if total == 0 {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} empty replicate"),
            required: 1,
            actual: 0,
        });
    }
    if active_min == active_max {
        return Ok(active_min);
    }

    let anchor = sterbenz_anchor(active_min, active_max);
    let max_d = if anchor != 0.0 {
        (active_max - anchor).abs().max((active_min - anchor).abs())
    } else {
        active_min.abs().max(active_max.abs())
    };
    let e_d = exact_bin_exp(max_d);

    let mut acc = NeumaierSum::new();
    for (k, &y) in values.iter().enumerate() {
        let c = get_count(k);
        if c != 0 {
            acc.add(f64::from(c) * scale_by_pow2(y - anchor, -e_d));
        }
    }
    let d_mean = scale_by_pow2(acc.sum() / (total as f64), e_d);
    let val = anchor + d_mean;
    if !val.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context} replicate overflowed"
        )));
    }
    Ok(val)
}

/// Fast $O(m)$-scratch Rayon-parallel paired sample-mean bootstrap backed by `plan`.
///
/// Uses frequency multiplicities (`4 * m` bytes per Rayon thread) with replicate-local
/// Sterbenz anchoring and power-of-two equilibrated Neumaier summation so unbalanced cluster
/// draws remain strictly shift-equivariant and immune to ghost-outlier absorption without
/// copying `data`, and computes exact LOO/LOCO jackknife values in $O(m)$ time with automatic
/// cancellation-guarded exact fallback.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `data.len() != plan.n_units()`,
/// [`SoError::NonFiniteInput`] if `data` contains non-finite values, or
/// [`SoError::NumericalInstability`] on overflow.
pub fn bootstrap_mean_with_plan(
    plan: &ResamplingPlan,
    data: &[f64],
) -> SoResult<BootstrapEstimate> {
    let m = plan.n_units();
    if data.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_mean_with_plan data".to_owned(),
            expected: m,
            actual: data.len(),
        });
    }
    validate_finite_slice("data", data)?;

    let estimate = accurate_mean(data)?;
    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || vec![0_u32; m],
            |counts, b| {
                plan.draw_replicate_multiplicities(b, counts)?;
                weighted_mean_with_counts(data, |k| counts[k], "bootstrap_mean_with_plan")
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_mean_with_plan", outcomes)?;

    let jackknife_deltas = match plan.scheme() {
        ResamplingScheme::IidUnits => {
            let mut total_res_acc = NeumaierSum::new();
            for &y in data {
                total_res_acc.add(y - estimate);
            }
            let total_res = total_res_acc.sum();
            let denom = (m - 1) as f64;
            let mut deltas = Vec::with_capacity(m);
            let mut fallback_buf = Vec::new();
            let mut ok = true;
            for (u, &yu) in data.iter().enumerate() {
                let delta = (total_res - (yu - estimate)) / denom;
                let cand = estimate + delta;
                let scale = estimate.abs() + delta.abs();
                let d_val = if delta.is_finite()
                    && cand.is_finite()
                    && (scale == 0.0 || cand.abs() >= 1e-4 * scale)
                {
                    delta
                } else {
                    fallback_buf.clear();
                    fallback_buf.reserve(m - 1);
                    fallback_buf.extend_from_slice(&data[..u]);
                    fallback_buf.extend_from_slice(&data[u + 1..]);
                    match accurate_mean(&fallback_buf) {
                        Ok(v) if v.is_finite() && (v - estimate).is_finite() => v - estimate,
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                };
                deltas.push(d_val);
            }
            if ok { Some(deltas) } else { None }
        }
        ResamplingScheme::OneWayCluster => {
            if let Some(g) = plan.jackknife_units() {
                let mut total_res_acc = NeumaierSum::new();
                for &y in data {
                    total_res_acc.add(y - estimate);
                }
                let total_res = total_res_acc.sum();
                let mut deltas = Vec::with_capacity(g);
                let mut dropped = vec![false; m];
                let mut fallback_buf = Vec::new();
                let mut ok = true;
                for drop_g in 0..g {
                    let Some(members) = plan.cluster_members(drop_g) else {
                        ok = false;
                        break;
                    };
                    let kept = m.saturating_sub(members.len());
                    if kept == 0 {
                        ok = false;
                        break;
                    }
                    let mut c_res = NeumaierSum::new();
                    for &idx in members {
                        c_res.add(data[idx] - estimate);
                    }
                    let delta = (total_res - c_res.sum()) / (kept as f64);
                    let cand = estimate + delta;
                    let scale = estimate.abs() + delta.abs();
                    let d_val = if delta.is_finite()
                        && cand.is_finite()
                        && (scale == 0.0 || cand.abs() >= 1e-4 * scale)
                    {
                        delta
                    } else {
                        for &idx in members {
                            dropped[idx] = true;
                        }
                        fallback_buf.clear();
                        fallback_buf.reserve(kept);
                        for (idx, &y) in data.iter().enumerate() {
                            if !dropped[idx] {
                                fallback_buf.push(y);
                            }
                        }
                        for &idx in members {
                            dropped[idx] = false;
                        }
                        match accurate_mean(&fallback_buf) {
                            Ok(v) if v.is_finite() && (v - estimate).is_finite() => v - estimate,
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    };
                    deltas.push(d_val);
                }
                if ok { Some(deltas) } else { None }
            } else {
                None
            }
        }
        ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
    };

    BootstrapEstimate::from_replicates_with_deltas(
        plan.clone(),
        estimate,
        replicates,
        jackknife_deltas,
    )
}

/// Fast $O(m)$-scratch Rayon-parallel paired subgroup sample-mean bootstrap backed by `plan`.
///
/// Replays the parent frame `plan` draw multiplicities per replicate, evaluates the subgroup
/// mean over `subgroup_rows` ($\subseteq$ `plan.rows()`) using two-part centered residuals
/// from [`accurate_mean_and_residuals`] (with automatic extreme-scale fallback), and computes
/// exact centered $O(m)$ / $O(G)$ delete-1 jackknife deltas (`0.0` for units or clusters
/// outside the subgroup) so subgroup BCa intervals retain full precision even on large-offset
/// data such as `1e13 + noise` where `estimate + delta` absorbs into `estimate`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `subgroup_rows` is empty or any bootstrap
/// replicate draws zero members of `subgroup_rows` (reported deterministically with total
/// failed count and smallest failing replicate index $b_{\min}$), [`SoError::InvalidInput`]
/// if `subgroup_rows` is not a valid subset of `plan.rows()`, [`SoError::DimensionMismatch`]
/// if `subgroup_data.len() != subgroup_rows.len()`, [`SoError::NonFiniteInput`] if
/// `subgroup_data` contains non-finite values, or [`SoError::NumericalInstability`] on overflow.
pub fn bootstrap_subgroup_mean_with_plan(
    plan: &ResamplingPlan,
    subgroup_rows: &Rows,
    subgroup_data: &[f64],
) -> SoResult<BootstrapEstimate> {
    let local_idx = plan.map_subgroup_rows(subgroup_rows)?;
    let s_len = local_idx.len();
    if subgroup_data.len() != s_len {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_subgroup_mean_with_plan subgroup_data".to_owned(),
            expected: s_len,
            actual: subgroup_data.len(),
        });
    }
    validate_finite_slice("subgroup_data", subgroup_data)?;

    let m = plan.n_units();
    let mut frame_to_sub = vec![usize::MAX; m];
    for (sub_k, &frame_i) in local_idx.iter().enumerate() {
        frame_to_sub[frame_i] = sub_k;
    }

    // Two-part exact mean + centered residuals prevent large-offset absorption (e.g. 1e13 + noise)
    // in LOO/LOCO jackknife deltas, while replicates use replicate-local Sterbenz anchoring so
    // outlier-omitting draws are immune to full-sample ghost-outlier cancellation.
    let (estimate, residuals_opt) = match accurate_mean_and_residuals(subgroup_data) {
        Ok(parts) => (parts.mean, Some(parts.residuals)),
        Err(SoError::NumericalInstability(_)) => (accurate_mean(subgroup_data)?, None),
        Err(e) => return Err(e),
    };

    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || vec![0_u32; m],
            |counts, b| {
                plan.draw_replicate_multiplicities(b, counts)?;
                weighted_mean_with_counts(
                    subgroup_data,
                    |sub_k| counts[local_idx[sub_k]],
                    "bootstrap_subgroup_mean_with_plan",
                )
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_subgroup_mean_with_plan", outcomes)?;

    let jackknife_deltas = match plan.scheme() {
        ResamplingScheme::IidUnits => {
            if s_len <= 1 {
                None
            } else if let Some(residuals) = residuals_opt.as_deref() {
                let sum_r = neumaier_sum(residuals).ok();
                let denom = (s_len - 1) as f64;
                if let Some(total_r) = sum_r {
                    let mut deltas = Vec::with_capacity(m);
                    let mut fallback_buf = Vec::new();
                    let mut ok = true;
                    for &sub_k in &frame_to_sub {
                        if sub_k == usize::MAX {
                            deltas.push(0.0);
                            continue;
                        }
                        let d = (total_r - residuals[sub_k]) / denom;
                        let cand = estimate + d;
                        let scale = estimate.abs() + d.abs();
                        let d_val = if d.is_finite()
                            && cand.is_finite()
                            && (scale == 0.0 || cand.abs() >= 1e-4 * scale)
                        {
                            d
                        } else {
                            fallback_buf.clear();
                            fallback_buf.reserve(s_len - 1);
                            fallback_buf.extend_from_slice(&subgroup_data[..sub_k]);
                            fallback_buf.extend_from_slice(&subgroup_data[sub_k + 1..]);
                            match accurate_mean(&fallback_buf) {
                                Ok(v) if v.is_finite() && (v - estimate).is_finite() => {
                                    v - estimate
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        };
                        deltas.push(d_val);
                    }
                    if ok { Some(deltas) } else { None }
                } else {
                    None
                }
            } else {
                let mut deltas = Vec::with_capacity(m);
                let mut fallback_buf = Vec::with_capacity(s_len - 1);
                let mut ok = true;
                for &sub_k in &frame_to_sub {
                    if sub_k == usize::MAX {
                        deltas.push(0.0);
                        continue;
                    }
                    fallback_buf.clear();
                    fallback_buf.extend_from_slice(&subgroup_data[..sub_k]);
                    fallback_buf.extend_from_slice(&subgroup_data[sub_k + 1..]);
                    match accurate_mean(&fallback_buf) {
                        Ok(v) if v.is_finite() && (v - estimate).is_finite() => {
                            deltas.push(v - estimate);
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok { Some(deltas) } else { None }
            }
        }
        ResamplingScheme::OneWayCluster => {
            if s_len <= 1 {
                None
            } else if let Some(g) = plan.jackknife_units() {
                if let Some(residuals) = residuals_opt.as_deref() {
                    let sum_r = neumaier_sum(residuals).ok();
                    if let Some(total_r) = sum_r {
                        let mut deltas = Vec::with_capacity(g);
                        let mut cluster_r = Vec::new();
                        let mut dropped_sub = vec![false; s_len];
                        let mut fallback_buf = Vec::new();
                        let mut ok = true;
                        for drop_g in 0..g {
                            let Some(members) = plan.cluster_members(drop_g) else {
                                ok = false;
                                break;
                            };
                            cluster_r.clear();
                            for &frame_i in members {
                                let sub_k = frame_to_sub[frame_i];
                                if sub_k != usize::MAX {
                                    cluster_r.push(residuals[sub_k]);
                                }
                            }
                            let n_sg = cluster_r.len();
                            if n_sg == 0 {
                                deltas.push(0.0);
                                continue;
                            }
                            let kept = s_len.saturating_sub(n_sg);
                            if kept == 0 {
                                // Dropping this cluster empties the entire subgroup.
                                ok = false;
                                break;
                            }
                            let Ok(c_sum) = neumaier_sum(&cluster_r) else {
                                ok = false;
                                break;
                            };
                            let d = (total_r - c_sum) / (kept as f64);
                            let cand = estimate + d;
                            let scale = estimate.abs() + d.abs();
                            let d_val = if d.is_finite()
                                && cand.is_finite()
                                && (scale == 0.0 || cand.abs() >= 1e-4 * scale)
                            {
                                d
                            } else {
                                for &frame_i in members {
                                    let sub_k = frame_to_sub[frame_i];
                                    if sub_k != usize::MAX {
                                        dropped_sub[sub_k] = true;
                                    }
                                }
                                fallback_buf.clear();
                                fallback_buf.reserve(kept);
                                for (sub_k, &val) in subgroup_data.iter().enumerate() {
                                    if !dropped_sub[sub_k] {
                                        fallback_buf.push(val);
                                    }
                                }
                                for &frame_i in members {
                                    let sub_k = frame_to_sub[frame_i];
                                    if sub_k != usize::MAX {
                                        dropped_sub[sub_k] = false;
                                    }
                                }
                                match accurate_mean(&fallback_buf) {
                                    Ok(v) if v.is_finite() && (v - estimate).is_finite() => {
                                        v - estimate
                                    }
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            };
                            deltas.push(d_val);
                        }
                        if ok { Some(deltas) } else { None }
                    } else {
                        None
                    }
                } else {
                    let mut deltas = Vec::with_capacity(g);
                    let mut dropped_sub = vec![false; s_len];
                    let mut fallback_buf = Vec::with_capacity(s_len);
                    let mut ok = true;
                    for drop_g in 0..g {
                        let Some(members) = plan.cluster_members(drop_g) else {
                            ok = false;
                            break;
                        };
                        let mut n_sg = 0usize;
                        for &frame_i in members {
                            let sub_k = frame_to_sub[frame_i];
                            if sub_k != usize::MAX {
                                dropped_sub[sub_k] = true;
                                n_sg += 1;
                            }
                        }
                        if n_sg == 0 {
                            deltas.push(0.0);
                            continue;
                        }
                        if n_sg == s_len {
                            ok = false;
                            break;
                        }
                        fallback_buf.clear();
                        for (sub_k, &val) in subgroup_data.iter().enumerate() {
                            if !dropped_sub[sub_k] {
                                fallback_buf.push(val);
                            }
                        }
                        for &frame_i in members {
                            let sub_k = frame_to_sub[frame_i];
                            if sub_k != usize::MAX {
                                dropped_sub[sub_k] = false;
                            }
                        }
                        match accurate_mean(&fallback_buf) {
                            Ok(v) if v.is_finite() && (v - estimate).is_finite() => {
                                deltas.push(v - estimate);
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok { Some(deltas) } else { None }
                }
            } else {
                None
            }
        }
        ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
    };

    BootstrapEstimate::from_replicates_with_deltas(
        plan.clone(),
        estimate,
        replicates,
        jackknife_deltas,
    )
}

/// Exact `ddof = 1` sample standard deviation over a finite slice (`len >= 2`), delegating
/// to [`weighted_sd_with_counts`] for uniform constant-plateau, Sterbenz-anchor, and
/// power-of-two equilibration guarantees.
fn exact_slice_sd(values: &[f64], context: &str) -> SoResult<f64> {
    weighted_sd_with_counts(values, |_| 1, context)
}

/// Evaluate weighted `ddof = 1` sample SD over `values` using replicate-local Sterbenz
/// anchoring and replicate-local power-of-two equilibration across active multiplicities
/// supplied by `get_count(k)`, enforcing the mandatory `active_min == active_max => 0.0`
/// constant-plateau guard and immunity to ghost-outlier mantissa absorption.
fn weighted_sd_with_counts<F>(values: &[f64], get_count: F, context: &str) -> SoResult<f64>
where
    F: Fn(usize) -> u32,
{
    let mut total = 0usize;
    let mut active_min = f64::INFINITY;
    let mut active_max = f64::NEG_INFINITY;
    for (k, &y) in values.iter().enumerate() {
        let c = get_count(k);
        if c != 0 {
            total = total.checked_add(c as usize).ok_or_else(|| {
                SoError::NumericalInstability(format!("{context}: replicate count overflowed"))
            })?;
            if y < active_min {
                active_min = y;
            }
            if y > active_max {
                active_max = y;
            }
        }
    }
    if total < 2 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 2,
            actual: total,
        });
    }
    if active_min == active_max {
        return Ok(0.0);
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
    for (k, &y) in values.iter().enumerate() {
        let c = get_count(k);
        if c != 0 {
            d_sum.add(f64::from(c) * scale_by_pow2(y - anchor, -e_d));
        }
    }
    let d_mean_eq = d_sum.sum() / total_f;

    let mut max_dev_eq = 0.0_f64;
    for (k, &y) in values.iter().enumerate() {
        if get_count(k) != 0 {
            let dev = (scale_by_pow2(y - anchor, -e_d) - d_mean_eq).abs();
            if dev > max_dev_eq {
                max_dev_eq = dev;
            }
        }
    }
    if max_dev_eq == 0.0 {
        return Ok(0.0);
    }

    let mut ssq = NeumaierSum::new();
    for (k, &y) in values.iter().enumerate() {
        let c = get_count(k);
        if c != 0 {
            let u = (scale_by_pow2(y - anchor, -e_d) - d_mean_eq) / max_dev_eq;
            ssq.add(f64::from(c) * (u * u));
        }
    }
    let sd_eq = max_dev_eq * (ssq.sum() / ((total - 1) as f64)).sqrt();
    let sd = scale_by_pow2(sd_eq, e_d);
    if !sd.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: replicate standard deviation overflowed f64"
        )));
    }
    Ok(sd)
}

/// Compute exact centered LOO (`IidUnits`) or LOCO (`OneWayCluster`, $G \ge 3$) jackknife
/// deltas $\delta_u = s_{(-u)} - s$ for `ddof = 1` standard deviation, using a cancellation-free
/// algebraic difference with automatic exact direct fallback when a deleted unit/cluster
/// dominates sample variance.
fn compute_sd_jackknife_deltas(
    plan: &ResamplingPlan,
    values: &[f64],
    frame_to_sub: Option<&[usize]>,
    estimate: f64,
) -> Option<Vec<f64>> {
    if matches!(
        plan.scheme(),
        ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_)
    ) {
        return None;
    }
    let n = values.len();
    if estimate <= 0.0 || n < 3 {
        return None;
    }
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &y in values {
        if y < vmin {
            vmin = y;
        }
        if y > vmax {
            vmax = y;
        }
    }
    if vmin == vmax {
        return None;
    }
    let anchor = sterbenz_anchor(vmin, vmax);
    let max_d = if anchor != 0.0 {
        (vmax - anchor).abs().max((vmin - anchor).abs())
    } else {
        vmin.abs().max(vmax.abs())
    };
    let e_d = exact_bin_exp(max_d);

    let mut d_eq = Vec::with_capacity(n);
    let mut sum_d = NeumaierSum::new();
    for &y in values {
        let dk = scale_by_pow2(y - anchor, -e_d);
        d_eq.push(dk);
        sum_d.add(dk);
    }
    let nf = n as f64;
    let mean_eq = sum_d.sum() / nf;

    let mut max_c = 0.0_f64;
    for &dk in &d_eq {
        let a = (dk - mean_eq).abs();
        if a > max_c {
            max_c = a;
        }
    }
    if max_c <= 0.0 || !max_c.is_finite() {
        return None;
    }

    let mut u_vals = Vec::with_capacity(n);
    let mut sum_u_acc = NeumaierSum::new();
    let mut s2_acc = NeumaierSum::new();
    for &dk in &d_eq {
        let u = (dk - mean_eq) / max_c;
        u_vals.push(u);
        sum_u_acc.add(u);
        s2_acc.add(u * u);
    }
    let r_sum = sum_u_acc.sum();
    let s2 = s2_acc.sum();
    if !r_sum.is_finite() || !s2.is_finite() || s2 <= 0.0 {
        return None;
    }
    let full_corr = (r_sum * r_sum) / nf;
    let s2_centered = (s2 - full_corr).max(0.0);
    if s2_centered <= 0.0 {
        return None;
    }
    let rms_full = (s2_centered / (nf - 1.0)).sqrt();

    let eval_drop_delta = |dropped_count: usize,
                           c1: f64,
                           c2: f64,
                           is_dropped: &dyn Fn(usize) -> bool,
                           fallback_buf: &mut Vec<f64>|
     -> Option<f64> {
        let kept = n.checked_sub(dropped_count)?;
        if kept < 2 {
            return None;
        }
        let kept_f = kept as f64;
        let r_kept = r_sum - c1;
        let kept_corr = (r_kept * r_kept) / kept_f;
        let s2_kept = (s2 - c2) - kept_corr;
        if s2_kept.is_finite() && s2_kept > 1e-4 * s2_centered {
            let rms_kept = (s2_kept / (kept_f - 1.0)).sqrt();
            let d_term = c2 + kept_corr - full_corr;
            let v_diff = ((dropped_count as f64) * s2_centered - (nf - 1.0) * d_term)
                / ((nf - 1.0) * (kept_f - 1.0));
            let denom = rms_kept + rms_full;
            if v_diff.is_finite() && denom > 0.0 && denom.is_finite() {
                let delta = scale_by_pow2(max_c * (v_diff / denom), e_d);
                if delta.is_finite() {
                    return Some(delta);
                }
            }
        }
        fallback_buf.clear();
        fallback_buf.reserve(kept);
        for (k, &v) in values.iter().enumerate() {
            if !is_dropped(k) {
                fallback_buf.push(v);
            }
        }
        let sd_kept = exact_slice_sd(fallback_buf, "bootstrap_sd jackknife fallback").ok()?;
        let delta = sd_kept - estimate;
        delta.is_finite().then_some(delta)
    };

    match plan.scheme() {
        ResamplingScheme::IidUnits => {
            let m = plan.n_units();
            let mut deltas = Vec::with_capacity(m);
            let mut fallback_buf = Vec::new();
            for frame_i in 0..m {
                let sub_k = match frame_to_sub {
                    Some(map) => {
                        let k = map[frame_i];
                        if k == usize::MAX {
                            deltas.push(0.0);
                            continue;
                        }
                        k
                    }
                    None => frame_i,
                };
                let uk = u_vals[sub_k];
                let d = eval_drop_delta(1, uk, uk * uk, &|k| k == sub_k, &mut fallback_buf)?;
                deltas.push(d);
            }
            Some(deltas)
        }
        ResamplingScheme::OneWayCluster => {
            let g = plan.jackknife_units()?;
            let mut deltas = Vec::with_capacity(g);
            let mut dropped_sub = vec![false; n];
            let mut fallback_buf = Vec::new();
            for drop_g in 0..g {
                let members = plan.cluster_members(drop_g)?;
                let mut n_sg = 0usize;
                let mut c1_acc = NeumaierSum::new();
                let mut c2_acc = NeumaierSum::new();
                for &frame_i in members {
                    let sub_k = match frame_to_sub {
                        Some(map) => {
                            let k = map[frame_i];
                            if k == usize::MAX {
                                continue;
                            }
                            k
                        }
                        None => frame_i,
                    };
                    dropped_sub[sub_k] = true;
                    n_sg += 1;
                    let uk = u_vals[sub_k];
                    c1_acc.add(uk);
                    c2_acc.add(uk * uk);
                }
                if n_sg == 0 {
                    deltas.push(0.0);
                    continue;
                }
                let d_opt = eval_drop_delta(
                    n_sg,
                    c1_acc.sum(),
                    c2_acc.sum(),
                    &|k| dropped_sub[k],
                    &mut fallback_buf,
                );
                for &frame_i in members {
                    let sub_k = match frame_to_sub {
                        Some(map) => {
                            let k = map[frame_i];
                            if k == usize::MAX {
                                continue;
                            }
                            k
                        }
                        None => frame_i,
                    };
                    dropped_sub[sub_k] = false;
                }
                deltas.push(d_opt?);
            }
            Some(deltas)
        }
        ResamplingScheme::TimeBlock(_) | ResamplingScheme::PanelTimeBlock(_) => None,
    }
}

/// Fast $O(m)$-scratch Rayon-parallel paired sample standard deviation (`ddof = 1`) bootstrap
/// backed by `plan` across all four [`ResamplingScheme`] variants (`IidUnits`, `OneWayCluster`,
/// `TimeBlock`, and `PanelTimeBlock`).
///
/// Enforces an exact `active_min == active_max => 0.0` plateau guard so constant resampled
/// blocks never produce spurious nonzero volatility from floating-point rounding, handles
/// extreme exponent scales (`1e-300..1e308`) and large location shifts (`1e13 + noise`), and
/// computes exact centered LOO/LOCO jackknife deltas when supported by `plan.scheme()`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `data.len() != plan.n_units()`,
/// [`SoError::NonFiniteInput`] if `data` contains non-finite values, or
/// [`SoError::NumericalInstability`] on overflow.
pub fn bootstrap_sd_with_plan(plan: &ResamplingPlan, data: &[f64]) -> SoResult<BootstrapEstimate> {
    let m = plan.n_units();
    if data.len() != m {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_sd_with_plan data".to_owned(),
            expected: m,
            actual: data.len(),
        });
    }
    validate_finite_slice("data", data)?;

    let estimate = weighted_sd_with_counts(data, |_| 1, "bootstrap_sd_with_plan")?;

    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || vec![0_u32; m],
            |counts, b| {
                plan.draw_replicate_multiplicities(b, counts)?;
                weighted_sd_with_counts(data, |k| counts[k], "bootstrap_sd_with_plan")
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_sd_with_plan", outcomes)?;

    let jackknife_deltas = compute_sd_jackknife_deltas(plan, data, None, estimate);

    BootstrapEstimate::from_replicates_with_deltas(
        plan.clone(),
        estimate,
        replicates,
        jackknife_deltas,
    )
}

/// Fast $O(m)$-scratch Rayon-parallel paired subgroup sample standard deviation (`ddof = 1`)
/// bootstrap backed by `plan` across all four [`ResamplingScheme`] variants.
///
/// Replays the parent frame `plan` multiplicities per replicate over `subgroup_rows`
/// ($\subseteq$ `plan.rows()`), rejecting any replicate that draws fewer than 2 subgroup
/// observations (`SoError::InsufficientObservations`), enforcing the exact
/// `active_min == active_max => 0.0` constant-plateau guard, and computing exact centered
/// LOO/LOCO jackknife deltas (`0.0` for units or clusters outside the subgroup).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `subgroup_rows.len() < 2` or any replicate
/// draws fewer than 2 subgroup observations, [`SoError::InvalidInput`] if `subgroup_rows` is
/// not a valid subset of `plan.rows()`, [`SoError::DimensionMismatch`] if
/// `subgroup_data.len() != subgroup_rows.len()`, [`SoError::NonFiniteInput`] on non-finite
/// values, or [`SoError::NumericalInstability`] on overflow.
pub fn bootstrap_subgroup_sd_with_plan(
    plan: &ResamplingPlan,
    subgroup_rows: &Rows,
    subgroup_data: &[f64],
) -> SoResult<BootstrapEstimate> {
    let local_idx = plan.map_subgroup_rows(subgroup_rows)?;
    let s_len = local_idx.len();
    if subgroup_data.len() != s_len {
        return Err(SoError::DimensionMismatch {
            context: "bootstrap_subgroup_sd_with_plan subgroup_data".to_owned(),
            expected: s_len,
            actual: subgroup_data.len(),
        });
    }
    validate_finite_slice("subgroup_data", subgroup_data)?;
    if s_len < 2 {
        return Err(SoError::InsufficientObservations {
            context: "bootstrap_subgroup_sd_with_plan subgroup_rows".to_owned(),
            required: 2,
            actual: s_len,
        });
    }

    let m = plan.n_units();
    let mut frame_to_sub = vec![usize::MAX; m];
    for (sub_k, &frame_i) in local_idx.iter().enumerate() {
        frame_to_sub[frame_i] = sub_k;
    }

    let estimate =
        weighted_sd_with_counts(subgroup_data, |_| 1, "bootstrap_subgroup_sd_with_plan")?;

    let n_boot = plan.n_replicates();
    let outcomes: Vec<SoResult<f64>> = (0..n_boot)
        .into_par_iter()
        .map_init(
            || vec![0_u32; m],
            |counts, b| {
                plan.draw_replicate_multiplicities(b, counts)?;
                weighted_sd_with_counts(
                    subgroup_data,
                    |sub_k| counts[local_idx[sub_k]],
                    "bootstrap_subgroup_sd_with_plan",
                )
            },
        )
        .collect();
    let replicates = collect_bootstrap_outcomes("bootstrap_subgroup_sd_with_plan", outcomes)?;

    let jackknife_deltas =
        compute_sd_jackknife_deltas(plan, subgroup_data, Some(&frame_to_sub), estimate);

    BootstrapEstimate::from_replicates_with_deltas(
        plan.clone(),
        estimate,
        replicates,
        jackknife_deltas,
    )
}

/// Deterministic Rayon-parallel permutation test supporting independent two-sample,
/// paired sign-flip, and correlation randomization designs.
///
/// Computes exact Phipson–Smyth (2010) Monte Carlo p-values $(1 + \#\{\text{extreme}\}) / (B + 1)$
/// using independent child RNG streams (`SoRng::seed(seed).split_stream(b as u64)`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n_perm == 0` or correlation inputs are constant,
/// [`SoError::DimensionMismatch`] for paired/correlation length mismatch,
/// [`SoError::InsufficientObservations`] if samples are too small, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn permutation_test(
    x: &[f64],
    y: &[f64],
    kind: PermutationKind,
    alt: Alternative,
    n_perm: usize,
    seed: u64,
) -> SoResult<HypothesisTest> {
    if n_perm == 0 {
        return Err(SoError::InvalidInput(
            "permutation_test requires n_perm >= 1".to_owned(),
        ));
    }
    let parent = SoRng::seed(seed);

    let (test_name, t_obs, extreme_count) = match kind {
        PermutationKind::TwoSample => {
            validate_non_empty_finite("x", x)?;
            validate_non_empty_finite("y", y)?;
            let n1 = x.len();
            let n2 = y.len();
            let total = n1 + n2;
            let nf1 = n1 as f64;
            let nf2 = n2 as f64;
            let obs = mean_unchecked(x) - mean_unchecked(y);
            let mut pooled = Vec::with_capacity(total);
            pooled.extend_from_slice(x);
            pooled.extend_from_slice(y);
            let total_sum = NeumaierSum::from_slice(&pooled).sum();
            let tol = 1e-12 * obs.abs().max(1.0);

            let count: usize = (0..n_perm)
                .into_par_iter()
                .map(|b| -> SoResult<usize> {
                    let mut rng = parent.split_stream(b as u64);
                    let chosen = rng.sample_indices_without_replacement(total, n1)?;
                    let mut s1 = NeumaierSum::new();
                    for &idx in &chosen {
                        s1.add(pooled[idx]);
                    }
                    let sum1 = s1.sum();
                    let diff = sum1 / nf1 - (total_sum - sum1) / nf2;
                    let hit = match alt {
                        Alternative::Greater => diff >= obs - tol,
                        Alternative::Less => diff <= obs + tol,
                        Alternative::TwoSided => diff.abs() >= obs.abs() - tol,
                    };
                    Ok(usize::from(hit))
                })
                .try_reduce(|| 0usize, |a, b| Ok(a + b))?;
            ("Two-sample permutation test", obs, count)
        }
        PermutationKind::Paired => {
            validate_same_len_finite("permutation_test (paired)", "x", x, "y", y, 1)?;
            let diffs: Vec<f64> = x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
            let nf = diffs.len() as f64;
            let obs = mean_unchecked(&diffs);
            let tol = 1e-12 * obs.abs().max(1.0);

            let count: usize = (0..n_perm)
                .into_par_iter()
                .map(|b| {
                    let mut rng = parent.split_stream(b as u64);
                    let mut s = NeumaierSum::new();
                    for &d in &diffs {
                        if (rng.next_u64() & 1) == 0 {
                            s.add(d);
                        } else {
                            s.add(-d);
                        }
                    }
                    let stat = s.sum() / nf;
                    let hit = match alt {
                        Alternative::Greater => stat >= obs - tol,
                        Alternative::Less => stat <= obs + tol,
                        Alternative::TwoSided => stat.abs() >= obs.abs() - tol,
                    };
                    usize::from(hit)
                })
                .sum();
            ("Paired sign-flip permutation test", obs, count)
        }
        PermutationKind::Correlation => {
            validate_same_len_finite("permutation_test (correlation)", "x", x, "y", y, 3)?;
            let obs = pearson_r_raw(x, y)?;
            let tol = 1e-12;

            let count: usize = (0..n_perm)
                .into_par_iter()
                .map(|b| -> SoResult<usize> {
                    let mut rng = parent.split_stream(b as u64);
                    let mut y_perm = y.to_vec();
                    rng.shuffle(&mut y_perm);
                    let r_perm = pearson_r_raw(x, &y_perm)?;
                    let hit = match alt {
                        Alternative::Greater => r_perm >= obs - tol,
                        Alternative::Less => r_perm <= obs + tol,
                        Alternative::TwoSided => r_perm.abs() >= obs.abs() - tol,
                    };
                    Ok(usize::from(hit))
                })
                .try_reduce(|| 0usize, |a, b| Ok(a + b))?;
            ("Correlation permutation test", obs, count)
        }
    };

    let p_value = ((extreme_count + 1) as f64) / ((n_perm + 1) as f64);
    Ok(HypothesisTest {
        test_name: test_name.to_owned(),
        statistic: t_obs,
        p_value: p_value.clamp(0.0, 1.0),
        df: None,
        alternative: alt,
        estimate: Some(t_obs),
        null_value: Some(0.0),
        conf_int: None,
    })
}

#[cfg(test)]
mod tests {
    use so_special::{norm_cdf, norm_ppf};

    use super::*;

    #[test]
    fn bootstrap_is_bit_reproducible_and_all_four_methods_cover_true_mean() {
        let mut rng = SoRng::seed(2026);
        let data: Vec<f64> = (0..80).map(|_| 5.0 + 2.0 * rng.standard_normal()).collect();

        let b1 = bootstrap_ci(&data, mean_unchecked, 500, 0.95, BootstrapMethod::Bca, 77).unwrap();
        let b2 = bootstrap_ci(&data, mean_unchecked, 500, 0.95, BootstrapMethod::Bca, 77).unwrap();
        assert_eq!(b1.replicates, b2.replicates);
        assert_eq!(b1.conf_int, b2.conf_int);

        for method in [
            BootstrapMethod::Percentile,
            BootstrapMethod::Basic,
            BootstrapMethod::Bca,
            BootstrapMethod::Studentized,
        ] {
            let res = bootstrap_ci(&data, mean_unchecked, 400, 0.95, method, 77).unwrap();
            assert!(
                res.conf_int.contains(5.0),
                "{method:?} CI {:?} missed true mean 5.0",
                res.conf_int
            );
        }
    }

    #[test]
    fn jackknife_removes_biased_variance_bias_exactly() {
        // For biased variance s_n^2 = (n-1)/n * s^2, jackknife bias-corrected estimate equals exact s^2!
        let data = [2.0, 5.0, 7.0, 11.0, 14.0, 19.0];
        let biased_var = |s: &[f64]| {
            let (_, sse) = mean_and_sse(s);
            sse / (s.len() as f64)
        };
        let jk = jackknife(&data, biased_var).unwrap();
        let exact_unbiased = crate::descriptive::variance(&data, 1).unwrap();
        assert!((jk.bias_corrected_estimate - exact_unbiased).abs() < 1e-12);
    }

    #[test]
    fn permutation_tests_are_deterministic_and_detect_effects() {
        let x = [10.0, 11.2, 12.1, 10.8, 11.5, 12.4, 11.9, 10.7];
        let y = [1.2, 2.0, 1.5, 1.8, 2.3, 1.1, 1.9, 2.1];

        let p1 = permutation_test(
            &x,
            &y,
            PermutationKind::TwoSample,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        let p2 = permutation_test(
            &x,
            &y,
            PermutationKind::TwoSample,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        assert_eq!(p1, p2);
        assert!(p1.p_value < 0.01);

        let pp = permutation_test(
            &x,
            &y,
            PermutationKind::Paired,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        assert!(pp.p_value < 0.01);

        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = [1.1, 2.2, 2.9, 4.1, 5.2, 5.8, 7.1, 8.3];
        let pc = permutation_test(
            &a,
            &b,
            PermutationKind::Correlation,
            Alternative::Greater,
            500,
            42,
        )
        .unwrap();
        assert!(pc.p_value < 0.01);
    }

    #[test]
    fn bca_rejects_n60_pole_crossing_with_finite_z0() {
        // n = 60 single-outlier fixture achieving extremal jackknife skewness a ~ 0.1624:
        // paired with a positively median-biased quadratic functional, 0 < p0 < 1 (finite z0)
        // yet 1 - a * (z0 + z_{0.9995}) <= 0 crosses the BCa transformation pole.
        let mut rng = SoRng::seed(9);
        let mut x_pole: Vec<f64> = (0..60)
            .map(|_| 1.0 + 200.0 * rng.standard_normal())
            .collect();
        x_pole[59] = 1.0e6;
        let m_full = mean_unchecked(&x_pole);

        let quadratic_biased_stat = |s: &[f64]| {
            let mb = mean_unchecked(s);
            let diff = mb - m_full;
            mb - 80_000.0 * (diff * diff) / m_full
        };

        // First verify via Percentile on identical draws that 0 < p0 < 1 strictly (finite z0).
        let perc = bootstrap_ci(
            &x_pole,
            quadratic_biased_stat,
            2000,
            0.999,
            BootstrapMethod::Percentile,
            55,
        )
        .expect("percentile CI succeeds on pole fixture");
        let below = perc
            .replicates
            .iter()
            .filter(|&&v| v < perc.estimate)
            .count();
        let equal = perc
            .replicates
            .iter()
            .filter(|&&v| v == perc.estimate)
            .count();
        let p0 = ((below as f64) + 0.5 * (equal as f64)) / (perc.replicates.len() as f64);
        assert!(
            p0 > 0.0 && p0 < 1.0,
            "fixture must have finite z0 (0 < p0 < 1), got p0={p0}"
        );

        let err = bootstrap_ci(
            &x_pole,
            quadratic_biased_stat,
            2000,
            0.999,
            BootstrapMethod::Bca,
            55,
        )
        .expect_err("BCa must reject pole crossing instead of inverting endpoints");
        match err {
            SoError::NumericalInstability(msg) => {
                assert!(
                    msg.contains("pole crossed"),
                    "expected pole-crossing diagnostic, got: {msg}"
                );
            }
            other => panic!("expected NumericalInstability for BCa pole crossing, got {other:?}"),
        }
    }

    #[test]
    fn bca_rejects_outside_hull_estimate_and_zero_jackknife_variance() {
        let mut rng = SoRng::seed(19);
        let x: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
        let m_full = mean_unchecked(&x);

        // Outside-hull below: t0 = 0 < t* for every replicate (p0 == 0 -> z0 = -inf).
        let sq_dev = |s: &[f64]| {
            let d = mean_unchecked(s) - m_full;
            d * d
        };
        let err_lo = bootstrap_ci(&x, sq_dev, 500, 0.95, BootstrapMethod::Bca, 55)
            .expect_err("BCa must reject p0 == 0 without silent clamping");
        match err_lo {
            SoError::NumericalInstability(msg) => {
                assert!(
                    msg.contains("z0 is infinite"),
                    "expected infinite-z0 diagnostic, got: {msg}"
                );
            }
            other => panic!("expected NumericalInstability for p0 == 0, got {other:?}"),
        }

        // Outside-hull above: t0 = 0 > t* for every replicate (p0 == 1 -> z0 = +inf).
        let neg_sq_dev = |s: &[f64]| {
            let d = mean_unchecked(s) - m_full;
            -(d * d)
        };
        let err_hi = bootstrap_ci(&x, neg_sq_dev, 500, 0.95, BootstrapMethod::Bca, 55)
            .expect_err("BCa must reject p0 == 1 without silent clamping");
        match err_hi {
            SoError::NumericalInstability(msg) => {
                assert!(
                    msg.contains("z0 is infinite"),
                    "expected infinite-z0 diagnostic, got: {msg}"
                );
            }
            other => panic!("expected NumericalInstability for p0 == 1, got {other:?}"),
        }

        // Zero jackknife influence variance: sample median on data with 3 central ties has
        // identical LOO medians (5.0) while bootstrap replicates still vary across {1, 2, 5, 8, 9}.
        let tied = [1.0, 2.0, 5.0, 5.0, 5.0, 8.0, 9.0];
        let med_stat = |s: &[f64]| {
            let mut v = s.to_vec();
            v.sort_unstable_by(f64::total_cmp);
            quantile_sorted_unchecked(&v, 0.5, QuantileMethod::R7)
        };
        let err_jk = bootstrap_ci(&tied, med_stat, 200, 0.95, BootstrapMethod::Bca, 11)
            .expect_err("BCa must reject zero jackknife influence variance");
        match err_jk {
            SoError::NumericalInstability(msg) => {
                assert!(
                    msg.contains("influence variance is zero"),
                    "expected zero-influence-variance diagnostic, got: {msg}"
                );
            }
            other => panic!("expected NumericalInstability for zero LOO variance, got {other:?}"),
        }
    }

    #[test]
    fn bca_midrank_ties_and_extreme_scale_invariance() {
        // Symmetric binary data has exact ties `v == estimate` on ~31% of draws; mid-rank p0
        // keeps z0 centered near 0 rather than biased negative by strict `<`.
        let sym = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let res = bootstrap_ci(&sym, mean_unchecked, 600, 0.95, BootstrapMethod::Bca, 42)
            .expect("BCa succeeds on symmetric binary data");
        let below = res.replicates.iter().filter(|&&v| v < res.estimate).count();
        let equal = res
            .replicates
            .iter()
            .filter(|&&v| v == res.estimate)
            .count();
        assert!(equal > 50, "expected substantial exact ties, got {equal}");
        let p0_mid = ((below as f64) + 0.5 * (equal as f64)) / (res.replicates.len() as f64);
        let z0 = norm_ppf(p0_mid);
        let mut sorted = res.replicates.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        // Symmetric LOO values yield acceleration a == 0 exactly.
        let expected_lo = quantile_sorted_unchecked(
            &sorted,
            norm_cdf(2.0 * z0 + norm_ppf(0.025)),
            QuantileMethod::R7,
        );
        let expected_hi = quantile_sorted_unchecked(
            &sorted,
            norm_cdf(2.0 * z0 + norm_ppf(0.975)),
            QuantileMethod::R7,
        );
        assert!((res.conf_int.lower - expected_lo).abs() < 1e-13);
        assert!((res.conf_int.upper - expected_hi).abs() < 1e-13);

        // Scale invariance at 1e150: unnormalized d^3 would overflow f64 (> 1e308), whereas
        // max_abs-normalized acceleration remains finite and equivariant.
        let base = [
            3.0, 5.0, 7.0, 18.0, 43.0, 85.0, 91.0, 98.0, 100.0, 130.0, 230.0, 487.0,
        ];
        let scale = 1.0e150;
        let scaled: Vec<f64> = base.iter().map(|&v| v * scale).collect();
        let b_base = bootstrap_ci(&base, mean_unchecked, 500, 0.95, BootstrapMethod::Bca, 2026)
            .expect("base BCa");
        let b_scaled = bootstrap_ci(
            &scaled,
            mean_unchecked,
            500,
            0.95,
            BootstrapMethod::Bca,
            2026,
        )
        .expect("scaled BCa must not overflow");
        assert!(
            ((b_scaled.conf_int.lower / scale) - b_base.conf_int.lower).abs()
                <= 1e-12 * b_base.conf_int.lower.abs()
        );
        assert!(
            ((b_scaled.conf_int.upper / scale) - b_base.conf_int.upper).abs()
                <= 1e-12 * b_base.conf_int.upper.abs()
        );

        // Subnormal scale invariance at 1e-311: max_abs ~ 3.4e-310 would overflow `1.0 / max_abs`
        // to +Inf, whereas direct `(loo_mean - v) / max_abs` stays exact and finite.
        let sub_scale = 1.0e-311;
        let sub_scaled: Vec<f64> = base.iter().map(|&v| v * sub_scale).collect();
        let b_sub = bootstrap_ci(
            &sub_scaled,
            mean_unchecked,
            500,
            0.95,
            BootstrapMethod::Bca,
            2026,
        )
        .expect("subnormal scaled BCa must not overflow reciprocal");
        assert!(
            ((b_sub.conf_int.lower / sub_scale) - b_base.conf_int.lower).abs()
                <= 1e-10 * b_base.conf_int.lower.abs()
        );
        assert!(
            ((b_sub.conf_int.upper / sub_scale) - b_base.conf_int.upper).abs()
                <= 1e-10 * b_base.conf_int.upper.abs()
        );

        // Basic interval near f64::MAX avoids spurious `2.0 * estimate` overflow.
        let huge = [
            1.0e308,
            1.0e308 * (1.0 - 1.0e-6),
            1.0e308 * (1.0 - 2.0e-6),
            1.0e308 * (1.0 - 3.0e-6),
            1.0e308 * (1.0 - 4.0e-6),
            1.0e308 * (1.0 - 5.0e-6),
        ];
        let b_basic_huge =
            bootstrap_ci(&huge, mean_unchecked, 200, 0.95, BootstrapMethod::Basic, 42)
                .expect("Basic CI near f64::MAX must not overflow 2*estimate");
        assert!(b_basic_huge.conf_int.lower <= b_basic_huge.conf_int.upper);
        assert!(b_basic_huge.conf_int.contains(b_basic_huge.estimate));
    }

    #[test]
    fn bootstrap_subgroup_mean_with_plan_centered_deltas_survive_1e13_and_cluster_loco() {
        use so_infer::{BootstrapCiMethod, Sample};

        // 1. Large-offset IID subgroup (`n = 10_000, |S| = 8_000, y = 1e13 + Exp(1)`):
        //    uncentered LOO `1e13 + delta` absorbs into `1e13`, whereas centered
        //    `jackknife_deltas` preserve exact BCa parity with unshifted `y - 1e13`.
        let n = 10_000usize;
        let ids: Vec<i64> = (0..n as i64).collect();
        let mut rng = SoRng::seed(202641);
        let noise: Vec<f64> = (0..n).map(|_| rng.standard_exponential()).collect();
        let shifted: Vec<f64> = noise.iter().map(|&e| 1.0e13 + e).collect();
        // Quantized unshifted baseline matching exact f64 bits of `shifted - 1e13`.
        let unshifted: Vec<f64> = shifted.iter().map(|&v| v - 1.0e13).collect();

        let mask: Vec<bool> = (0..n).map(|i| i % 5 != 0).collect(); // |S| = 8_000
        let sample = Sample::new(&ids, None).unwrap();
        let plan = ResamplingPlan::iid(&sample.rows(), 199, 77).unwrap();
        let sub_rows = sample.rows().filter(&mask).unwrap();
        let sub_shifted: Vec<f64> = shifted
            .iter()
            .zip(mask.iter())
            .filter_map(|(&v, &keep)| keep.then_some(v))
            .collect();
        let sub_unshifted: Vec<f64> = unshifted
            .iter()
            .zip(mask.iter())
            .filter_map(|(&v, &keep)| keep.then_some(v))
            .collect();

        let bs_sh = bootstrap_subgroup_mean_with_plan(&plan, &sub_rows, &sub_shifted).unwrap();
        let bs_un = bootstrap_subgroup_mean_with_plan(&plan, &sub_rows, &sub_unshifted).unwrap();
        let ci_sh = bs_sh.ci(BootstrapCiMethod::Bca, 0.95).unwrap().unwrap();
        let ci_un = bs_un.ci(BootstrapCiMethod::Bca, 0.95).unwrap().unwrap();
        assert!(ci_sh.lower < bs_sh.estimate() && bs_sh.estimate() < ci_sh.upper);
        let w_sh = ci_sh.upper - ci_sh.lower;
        let w_un = ci_un.upper - ci_un.lower;
        // At 1e13, f64 lattice spacing is 2^-9 ≈ 1.953e-3, bounding replicate/endpoint quantization.
        let ulp_1e13 = 2.0_f64.powi(-9);
        assert!(
            ((ci_sh.lower - 1.0e13) - ci_un.lower).abs() < 4.0 * ulp_1e13,
            "1e13 subgroup BCa lower drift: shifted={}, unshifted={}",
            ci_sh.lower - 1.0e13,
            ci_un.lower
        );
        assert!(
            ((ci_sh.upper - 1.0e13) - ci_un.upper).abs() < 4.0 * ulp_1e13,
            "1e13 subgroup BCa upper drift: shifted={}, unshifted={}",
            ci_sh.upper - 1.0e13,
            ci_un.upper
        );
        assert!(
            (w_sh - w_un).abs() < 4.0 * ulp_1e13,
            "1e13 subgroup BCa width drift: shifted={w_sh}, unshifted={w_un}"
        );

        // 2. OneWayCluster subgroup LOCO: normal multi-cluster subgroup succeeds with BCa,
        //    and when a single cluster contains the entire subgroup (dropping it empties S),
        //    jackknife_deltas is cleanly None so BCa fails explicitly with NumericalInstability.
        let nc = 30usize;
        let c_ids: Vec<i64> = (0..nc as i64).collect();
        let c_grp: Vec<i64> = (0..nc).map(|i| (i / 5) as i64).collect(); // 6 clusters of 5
        let c_sample = Sample::new(&c_ids, Some(&c_grp)).unwrap();
        let c_plan = ResamplingPlan::one_way_cluster(&c_sample.rows(), 99, 13).unwrap();
        let c_mask_multi: Vec<bool> = (0..nc).map(|i| i % 2 == 0).collect();
        let c_sub_multi = c_sample.rows().filter(&c_mask_multi).unwrap();
        let c_vals_multi: Vec<f64> = (0..c_sub_multi.len())
            .map(|k| 1.0e13 + ((k as f64) + 1.0).powi(2) * 0.1)
            .collect();
        let bs_c_multi =
            bootstrap_subgroup_mean_with_plan(&c_plan, &c_sub_multi, &c_vals_multi).unwrap();
        let ci_c_multi = bs_c_multi
            .ci(BootstrapCiMethod::Bca, 0.95)
            .unwrap()
            .unwrap();
        assert!(
            ci_c_multi.lower < bs_c_multi.estimate() && bs_c_multi.estimate() < ci_c_multi.upper
        );

        // Subgroup confined to cluster 0 only -> empty-subgroup replicates fail loudly or
        // jackknife_deltas is None when all replicates happen to include cluster 0.
        let c_mask_one: Vec<bool> = (0..nc).map(|i| i < 5).collect();
        let c_sub_one = c_sample.rows().filter(&c_mask_one).unwrap();
        let c_vals_one = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let res_one = bootstrap_subgroup_mean_with_plan(&c_plan, &c_sub_one, &c_vals_one);
        match res_one {
            Err(SoError::InsufficientObservations { .. }) => {}
            Ok(bs_one) => {
                assert!(matches!(
                    bs_one.ci(BootstrapCiMethod::Bca, 0.95),
                    Err(SoError::NumericalInstability(_))
                ));
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }
}
