//! Seasonal-trend decomposition (Classical, Cleveland 1990 STL, MSTL), econometric
//! business-cycle filters (Hodrick–Prescott via banded SPD Cholesky, Baxter–King,
//! Christiano–Fitzgerald, Hamilton), and FFT-accelerated spectral density estimation
//! (Periodogram & Welch PSD).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_positive};
use so_linalg::{Mat, solve_banded_spd};
use so_reg::OlsModel;
use so_special::{NeumaierSum, rfft};

use crate::utils::{mean_slice, median_slice, safe_norm_sq, validate_series};

/// Classical seasonal decomposition mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecomposeKind {
    /// Additive model $y_t = T_t + S_t + R_t$.
    #[default]
    Additive,
    /// Multiplicative model $y_t = T_t \cdot S_t \cdot R_t$ (requires $y_t > 0$).
    Multiplicative,
}

/// Output of [`classical_decompose`] and [`stl_decompose`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecomposeResult {
    /// Estimated trend-cycle component $T_t$.
    pub trend: Vec<f64>,
    /// Estimated seasonal component $S_t$.
    pub seasonal: Vec<f64>,
    /// Remainder / irregular component $R_t$.
    pub resid: Vec<f64>,
    /// Robustness weights (`1.0` everywhere for classical or non-robust STL).
    pub weights: Vec<f64>,
}

/// Classical centered moving-average seasonal decomposition matching
/// `statsmodels.tsa.seasonal.seasonal_decompose`.
///
/// Boundary entries of `trend` and `resid` where the symmetric moving average is undefined
/// are marked `f64::NAN`.
///
/// # Errors
///
/// Returns [`SoError`] if `period < 2`, `x.len() < 2 * period`, `x` contains non-finite values,
/// or `kind == DecomposeKind::Multiplicative` with any non-positive observation.
pub fn classical_decompose(
    x: &[f64],
    period: usize,
    kind: DecomposeKind,
) -> SoResult<DecomposeResult> {
    if period < 2 {
        return Err(SoError::InvalidInput(format!(
            "classical_decompose requires period >= 2, got {period}"
        )));
    }
    validate_series("classical_decompose", x, 2 * period)?;
    if kind == DecomposeKind::Multiplicative && x.iter().any(|&v| v <= 0.0) {
        return Err(SoError::InvalidInput(
            "multiplicative classical_decompose requires strictly positive observations".to_owned(),
        ));
    }

    let n = x.len();
    let half = period / 2;
    let mut trend = vec![f64::NAN; n];

    if period.is_multiple_of(2) {
        // 2 x m centered moving average with half-weight endpoints.
        let pf = period as f64;
        for t in half..(n - half) {
            let mut sum = 0.5 * (x[t - half] + x[t + half]);
            for &val in &x[(t - half + 1)..(t + half)] {
                sum += val;
            }
            trend[t] = sum / pf;
        }
    } else {
        let pf = period as f64;
        for t in half..(n - half) {
            let sum: f64 = x[(t - half)..=(t + half)].iter().sum();
            trend[t] = sum / pf;
        }
    }

    let mut phase_sum = vec![0.0_f64; period];
    let mut phase_cnt = vec![0usize; period];
    for t in half..(n - half) {
        let detrended = match kind {
            DecomposeKind::Additive => x[t] - trend[t],
            DecomposeKind::Multiplicative => x[t] / trend[t],
        };
        let phase = t % period;
        phase_sum[phase] += detrended;
        phase_cnt[phase] += 1;
    }

    let mut cycle = vec![0.0_f64; period];
    for p in 0..period {
        cycle[p] = if phase_cnt[p] > 0 {
            phase_sum[p] / (phase_cnt[p] as f64)
        } else {
            match kind {
                DecomposeKind::Additive => 0.0,
                DecomposeKind::Multiplicative => 1.0,
            }
        };
    }

    match kind {
        DecomposeKind::Additive => {
            let m = mean_slice(&cycle);
            for v in &mut cycle {
                *v -= m;
            }
        }
        DecomposeKind::Multiplicative => {
            let m = mean_slice(&cycle);
            if m <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "multiplicative seasonal mean became non-positive".to_owned(),
                ));
            }
            for v in &mut cycle {
                *v /= m;
            }
        }
    }

    let mut seasonal = Vec::with_capacity(n);
    let mut resid = Vec::with_capacity(n);
    for t in 0..n {
        let s = cycle[t % period];
        seasonal.push(s);
        let r = if trend[t].is_nan() {
            f64::NAN
        } else {
            match kind {
                DecomposeKind::Additive => x[t] - trend[t] - s,
                DecomposeKind::Multiplicative => x[t] / (trend[t] * s),
            }
        };
        resid.push(r);
    }

    Ok(DecomposeResult {
        trend,
        seasonal,
        resid,
        weights: vec![1.0; n],
    })
}

/// Configuration for Cleveland et al. (1990) STL decomposition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StlConfig {
    /// Seasonal period $n_p \ge 2$.
    pub period: usize,
    /// Seasonal LOESS smoother span (odd $\ge 7$, default `7`).
    pub seasonal: usize,
    /// Optional trend LOESS smoother span (odd $> n_p$; `None` uses Cleveland's formula).
    pub trend: Option<usize>,
    /// Optional low-pass LOESS smoother span (odd $\ge n_p$; `None` uses least odd $\ge n_p$).
    pub low_pass: Option<usize>,
    /// Degree of seasonal local polynomial (`0` or `1`, default `1`).
    pub seasonal_deg: usize,
    /// Degree of trend local polynomial (`0` or `1`, default `1`).
    pub trend_deg: usize,
    /// Degree of low-pass local polynomial (`0` or `1`, default `1`).
    pub low_pass_deg: usize,
    /// Enable Tukey biweight outer robustness iterations (default `true`).
    pub robust: bool,
    /// Number of inner iterations (default `2` when `robust`, else `5`).
    pub inner_iter: Option<usize>,
    /// Number of outer robustness iterations (default `15` when `robust`, else `0`).
    pub outer_iter: Option<usize>,
}

impl StlConfig {
    /// Create a default STL configuration for seasonal `period`.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self {
            period,
            seasonal: 7,
            trend: None,
            low_pass: None,
            seasonal_deg: 1,
            trend_deg: 1,
            low_pass_deg: 1,
            robust: true,
            inner_iter: None,
            outer_iter: None,
        }
    }
}

fn next_odd_at_least(v: usize) -> usize {
    if v.is_multiple_of(2) { v + 1 } else { v }
}

/// Evaluate weighted 1D LOESS of degree 0 or 1 on equally spaced grid `0..y.len()`
/// at arbitrary target coordinate `x0` (supporting boundary extrapolation such as `-1` and `m`).
fn loess_eval_point(y: &[f64], rob_weights: &[f64], span: usize, degree: usize, x0: f64) -> f64 {
    let m = y.len();
    if m == 0 {
        return 0.0;
    }
    if m == 1 {
        return y[0];
    }

    let q = span.min(m);
    let (left, right, max_dist) = if span > m {
        let d_edge = x0.abs().max(((m - 1) as f64 - x0).abs());
        // Cleveland et al. (1990) est() exact unit-spaced bandwidth when span > m.
        let d = d_edge + ((span - m) as f64) * 0.5;
        (0usize, m, d.max(1e-12))
    } else {
        // Select contiguous window of length `q` centered as closely as possible to `x0`.
        let center = x0.round() as isize;
        let half_l = (q / 2) as isize;
        let mut l = center - half_l;
        if l < 0 {
            l = 0;
        }
        if (l as usize) + q > m {
            l = (m - q) as isize;
        }
        let left_u = l as usize;
        let right_u = left_u + q;
        let d_left = (x0 - (left_u as f64)).abs();
        let d_right = (((right_u - 1) as f64) - x0).abs();
        // Expand distance slightly if span == 1 or exact edge.
        let d = d_left.max(d_right).max(1.0);
        (left_u, right_u, d)
    };

    let h9 = 0.999 * max_dist;
    let h1 = 0.001 * max_dist;
    let range = (m - 1) as f64;

    let compute_fit = |use_rob: bool| -> Option<f64> {
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut t0 = 0.0_f64;
        let mut t1 = 0.0_f64;
        for i in left..right {
            let dist = ((i as f64) - x0).abs();
            if dist > h9 {
                continue;
            }
            let tricube = if dist <= h1 {
                1.0
            } else {
                let u = dist / max_dist;
                let om_u3 = 1.0 - u * u * u;
                om_u3 * om_u3 * om_u3
            };
            let w = if use_rob {
                tricube * rob_weights[i]
            } else {
                tricube
            };
            if w <= 0.0 {
                continue;
            }
            let dx = (i as f64) - x0;
            let yi = y[i];
            s0 += w;
            t0 += w * yi;
            if degree >= 1 {
                s1 += w * dx;
                s2 += w * dx * dx;
                t1 += w * dx * yi;
            }
        }
        if s0 <= 1e-300 {
            return None;
        }
        if degree == 0 {
            return Some(t0 / s0);
        }
        // Cleveland et al. (1990) est() local-variance guard: fall back to degree-0
        // weighted mean when support standard deviation <= 0.001 * (m - 1).
        let det = s0 * s2 - s1 * s1;
        let local_var = det / (s0 * s0);
        if local_var > 0.0 && local_var.sqrt() > 0.001 * range {
            Some((s2 * t0 - s1 * t1) / det)
        } else {
            Some(t0 / s0)
        }
    };

    compute_fit(true)
        .or_else(|| compute_fit(false))
        .unwrap_or_else(|| y[(x0.round().clamp(0.0, (m - 1) as f64)) as usize])
}

/// Simple moving average of window `win` reducing length from `v.len()` to `v.len() - win + 1`.
fn moving_average(v: &[f64], win: usize) -> Vec<f64> {
    let out_len = v.len() - win + 1;
    let mut out = Vec::with_capacity(out_len);
    let mut running: f64 = v[..win].iter().sum();
    let inv_w = 1.0 / (win as f64);
    out.push(running * inv_w);
    for i in 1..out_len {
        running += v[i + win - 1] - v[i - 1];
        out.push(running * inv_w);
    }
    out
}

/// Run Cleveland, Cleveland, McRae & Terpenning (1990) STL decomposition using local
/// polynomial (LOESS) smoothers and optional Tukey biweight outer robustness iterations.
///
/// # Errors
///
/// Returns [`SoError`] if `period < 2`, `x.len() < 2 * period`, `seasonal < 3`,
/// polynomial degrees exceed `1`, or `x` contains non-finite values.
pub fn stl_decompose(x: &[f64], config: &StlConfig) -> SoResult<DecomposeResult> {
    let period = config.period;
    if period < 2 {
        return Err(SoError::InvalidInput(format!(
            "stl_decompose requires period >= 2, got {period}"
        )));
    }
    validate_series("stl_decompose", x, 2 * period)?;
    if config.seasonal < 3 || config.seasonal.is_multiple_of(2) {
        return Err(SoError::InvalidInput(format!(
            "stl_decompose requires odd seasonal span >= 3, got {}",
            config.seasonal
        )));
    }
    if config.seasonal_deg > 1 || config.trend_deg > 1 || config.low_pass_deg > 1 {
        return Err(SoError::InvalidInput(
            "stl_decompose supports local polynomial degrees 0 or 1".to_owned(),
        ));
    }

    let n = x.len();
    let n_s = config.seasonal;
    let n_l = match config.low_pass {
        Some(v) => {
            if v < 3 || v.is_multiple_of(2) {
                return Err(SoError::InvalidInput(format!(
                    "stl_decompose requires odd low_pass span >= 3, got {v}"
                )));
            }
            v
        }
        None => next_odd_at_least(period),
    };
    let n_t = match config.trend {
        Some(v) => {
            if v < 3 || v.is_multiple_of(2) {
                return Err(SoError::InvalidInput(format!(
                    "stl_decompose requires odd trend span >= 3, got {v}"
                )));
            }
            v
        }
        None => {
            let raw = (1.5 * (period as f64) / (1.0 - 1.5 / (n_s as f64))).ceil() as usize;
            next_odd_at_least(raw.max(3))
        }
    };

    let n_inner = config
        .inner_iter
        .unwrap_or(if config.robust { 2 } else { 5 });
    let n_outer = config
        .outer_iter
        .unwrap_or(if config.robust { 15 } else { 0 });

    let mut trend = vec![0.0_f64; n];
    let mut seasonal = vec![0.0_f64; n];
    let mut weights = vec![1.0_f64; n];
    let unit_weights = vec![1.0_f64; n];

    let mut detrended = vec![0.0_f64; n];
    let mut deseasonalized = vec![0.0_f64; n];
    let mut c_ext = vec![0.0_f64; n + 2 * period];

    for outer in 0..=n_outer {
        for _ in 0..n_inner.max(1) {
            // Step 1: Detrending
            for ((d_slot, &xi), &ti) in detrended.iter_mut().zip(x.iter()).zip(trend.iter()) {
                *d_slot = xi - ti;
            }

            // Step 2: Cycle-subseries smoothing with 1-cycle extrapolation at both ends.
            for phase in 0..period {
                let mut sub_y = Vec::with_capacity(n / period + 1);
                let mut sub_w = Vec::with_capacity(n / period + 1);
                let mut idx = phase;
                while idx < n {
                    sub_y.push(detrended[idx]);
                    sub_w.push(weights[idx]);
                    idx += period;
                }
                let m = sub_y.len();
                // Extrapolated left point (position -1) -> placed at c_ext[phase]
                c_ext[phase] = loess_eval_point(&sub_y, &sub_w, n_s, config.seasonal_deg, -1.0);
                for k in 0..m {
                    let smoothed =
                        loess_eval_point(&sub_y, &sub_w, n_s, config.seasonal_deg, k as f64);
                    c_ext[period + phase + k * period] = smoothed;
                }
                // Extrapolated right point (position m) -> placed at c_ext[period + phase + m * period]
                let right_pos = period + phase + m * period;
                if right_pos < c_ext.len() {
                    c_ext[right_pos] =
                        loess_eval_point(&sub_y, &sub_w, n_s, config.seasonal_deg, m as f64);
                }
            }

            // Step 3: Low-pass filtering of c_ext: MA(period) -> MA(period) -> MA(3) -> LOESS(n_l).
            let ma1 = moving_average(&c_ext, period);
            let ma2 = moving_average(&ma1, period);
            let ma3 = moving_average(&ma2, 3);
            let mut low_pass = vec![0.0_f64; n];
            for (t, slot) in low_pass.iter_mut().enumerate() {
                *slot = loess_eval_point(&ma3, &unit_weights, n_l, config.low_pass_deg, t as f64);
            }

            // Step 4: Detrend smoothed cycle-subseries -> seasonal.
            for t in 0..n {
                seasonal[t] = c_ext[period + t] - low_pass[t];
            }

            // Step 5: Deseasonalizing.
            for ((d_slot, &xt), &st) in deseasonalized.iter_mut().zip(x.iter()).zip(seasonal.iter())
            {
                *d_slot = xt - st;
            }

            // Step 6: Trend smoothing.
            for (t, slot) in trend.iter_mut().enumerate() {
                *slot =
                    loess_eval_point(&deseasonalized, &weights, n_t, config.trend_deg, t as f64);
            }
        }

        // Outer robustness weight update (skip after final iteration).
        if outer < n_outer {
            let abs_resid: Vec<f64> = (0..n)
                .map(|t| (x[t] - trend[t] - seasonal[t]).abs())
                .collect();
            let h = 6.0 * median_slice(&abs_resid);
            if h <= 1e-12 {
                weights.fill(1.0);
            } else {
                let c1 = 0.001 * h;
                let c9 = 0.999 * h;
                for (w_slot, &r) in weights.iter_mut().zip(abs_resid.iter()) {
                    if r <= c1 {
                        *w_slot = 1.0;
                    } else if r <= c9 {
                        let u = r / h;
                        let om = 1.0 - u * u;
                        *w_slot = om * om;
                    } else {
                        *w_slot = 0.0;
                    }
                }
            }
        }
    }

    let resid: Vec<f64> = (0..n).map(|t| x[t] - trend[t] - seasonal[t]).collect();
    Ok(DecomposeResult {
        trend,
        seasonal,
        resid,
        weights,
    })
}

/// Configuration for Multiple Seasonal-Trend decomposition using LOESS (MSTL; Bandara et al. 2021).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MstlConfig {
    /// Number of outer backfitting sweeps across seasonal periods (default `2`).
    pub iterate: usize,
    /// Enable Tukey biweight robustness inside each STL call (default `true`).
    pub robust: bool,
    /// Seasonal LOESS span applied to each period (odd $\ge 7$, default `7`).
    pub seasonal: usize,
}

impl Default for MstlConfig {
    fn default() -> Self {
        Self {
            iterate: 2,
            robust: true,
            seasonal: 7,
        }
    }
}

/// Output of [`mstl_decompose`] containing one seasonal component per requested period.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MstlResult {
    /// Sorted seasonal periods used in decomposition.
    pub periods: Vec<usize>,
    /// Shared trend component $T_t$.
    pub trend: Vec<f64>,
    /// Seasonal components $S^{(j)}_t$ aligned with `periods`.
    pub seasonals: Vec<Vec<f64>>,
    /// Remainder component $R_t = y_t - T_t - \sum_j S^{(j)}_t$.
    pub resid: Vec<f64>,
}

/// Decompose a time series with multiple seasonal cycles (e.g., hourly data with daily
/// `24` and weekly `168` periods) via iterative MSTL backfitting.
///
/// # Errors
///
/// Returns [`SoError`] if `periods` is empty, any period `< 2`, `x.len() < 2 * max(periods)`,
/// or `x` contains non-finite values.
pub fn mstl_decompose(x: &[f64], periods: &[usize], config: &MstlConfig) -> SoResult<MstlResult> {
    if periods.is_empty() {
        return Err(SoError::InvalidInput(
            "mstl_decompose requires at least one seasonal period".to_owned(),
        ));
    }
    let mut sorted_periods = periods.to_vec();
    sorted_periods.sort_unstable();
    sorted_periods.dedup();
    if sorted_periods[0] < 2 {
        return Err(SoError::InvalidInput(
            "mstl_decompose requires all periods >= 2".to_owned(),
        ));
    }
    let max_p = sorted_periods[sorted_periods.len() - 1];
    validate_series("mstl_decompose", x, 2 * max_p)?;

    let n = x.len();
    let m = sorted_periods.len();
    let mut seasonals = vec![vec![0.0_f64; n]; m];
    let mut deseasonalized = x.to_vec();
    let mut trend = vec![0.0_f64; n];

    let n_sweeps = config.iterate.max(1);
    for _ in 0..n_sweeps {
        for (j, &per) in sorted_periods.iter().enumerate() {
            for (d_slot, &sv) in deseasonalized.iter_mut().zip(seasonals[j].iter()) {
                *d_slot += sv;
            }
            let mut stl_cfg = StlConfig::new(per);
            stl_cfg.robust = config.robust;
            stl_cfg.seasonal = config.seasonal;
            let fit = stl_decompose(&deseasonalized, &stl_cfg)?;
            seasonals[j] = fit.seasonal;
            trend = fit.trend;
            for (d_slot, &sv) in deseasonalized.iter_mut().zip(seasonals[j].iter()) {
                *d_slot -= sv;
            }
        }
    }

    let mut resid = Vec::with_capacity(n);
    for t in 0..n {
        let mut s_tot = 0.0_f64;
        for s in &seasonals {
            s_tot += s[t];
        }
        resid.push(x[t] - trend[t] - s_tot);
    }

    Ok(MstlResult {
        periods: sorted_periods,
        trend,
        seasonals,
        resid,
    })
}

/// Output of Hodrick–Prescott ([`hp_filter`]) and Christiano–Fitzgerald ([`cf_filter`]) filters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrendCycleResult {
    /// Extracted trend component.
    pub trend: Vec<f64>,
    /// Extracted cyclical component (`x - trend`).
    pub cycle: Vec<f64>,
}

/// Hodrick–Prescott (1997) trend-cycle filter solved in exact $O(n)$ time via
/// `so_linalg::solve_banded_spd` on the pentadiagonal SPD matrix $I + \lambda D_2^\top D_2$.
///
/// Standard smoothing parameters: `6.25` (annual), `1600.0` (quarterly), `129600.0` (monthly).
///
/// # Errors
///
/// Returns [`SoError`] if `x.len() < 4`, `x` is non-finite, or `lambda <= 0`.
pub fn hp_filter(x: &[f64], lambda: f64) -> SoResult<TrendCycleResult> {
    validate_series("hp_filter", x, 4)?;
    validate_positive("lambda", lambda)?;
    let n = x.len();

    let mut d0 = vec![1.0 + 6.0 * lambda; n];
    d0[0] = 1.0 + lambda;
    d0[n - 1] = 1.0 + lambda;
    d0[1] = 1.0 + 5.0 * lambda;
    d0[n - 2] = 1.0 + 5.0 * lambda;

    let mut d1 = vec![-4.0 * lambda; n - 1];
    d1[0] = -2.0 * lambda;
    d1[n - 2] = -2.0 * lambda;

    let d2 = vec![lambda; n - 2];

    let trend = solve_banded_spd(&[d0, d1, d2], x)?;
    let cycle: Vec<f64> = x
        .iter()
        .zip(trend.iter())
        .map(|(&xi, &ti)| xi - ti)
        .collect();

    Ok(TrendCycleResult { trend, cycle })
}

/// Baxter–King (1999) fixed-length symmetric approximate band-pass filter.
///
/// Passes oscillations with periods between `low` and `high` (`2.0 <= low < high`),
/// trimming `k` observations from each end to return a cycle vector of length `x.len() - 2 * k`
/// matching `statsmodels.tsa.filters.bk_filter.bkfilter`.
///
/// # Errors
///
/// Returns [`SoError`] if `low < 2.0`, `high <= low`, `k == 0`, `x.len() <= 2 * k`,
/// or inputs are non-finite.
pub fn bk_filter(x: &[f64], low: f64, high: f64, k: usize) -> SoResult<Vec<f64>> {
    validate_positive("low", low)?;
    validate_positive("high", high)?;
    if low < 2.0 || high <= low {
        return Err(SoError::InvalidInput(format!(
            "bk_filter requires 2.0 <= low < high, got low={low}, high={high}"
        )));
    }
    if k == 0 {
        return Err(SoError::InvalidInput(
            "bk_filter requires lead-lag truncation k >= 1".to_owned(),
        ));
    }
    validate_series("bk_filter", x, 2 * k + 1)?;

    let w_low = 2.0 * PI / high;
    let w_high = 2.0 * PI / low;
    let mut b = Vec::with_capacity(k + 1);
    b.push((w_high - w_low) / PI);
    for j in 1..=k {
        let jf = j as f64;
        b.push(((w_high * jf).sin() - (w_low * jf).sin()) / (PI * jf));
    }
    let sum_b = b[0] + 2.0 * b[1..].iter().sum::<f64>();
    let theta = sum_b / ((2 * k + 1) as f64);
    let weights: Vec<f64> = b.iter().map(|&bj| bj - theta).collect();

    let n = x.len();
    let mut cycle = Vec::with_capacity(n - 2 * k);
    for t in k..(n - k) {
        let mut acc = weights[0] * x[t];
        for (j, &wj) in weights.iter().enumerate().skip(1) {
            acc += wj * (x[t - j] + x[t + j]);
        }
        cycle.push(acc);
    }
    Ok(cycle)
}

/// Christiano–Fitzgerald (2003) full-sample asymmetric random-walk band-pass filter.
///
/// Preserves all `n` observations without end-of-sample trimming. When `drift == true`,
/// removes the linear drift $t \cdot (x_{n-1} - x_0)/(n - 1)$ before filtering, matching
/// `statsmodels.tsa.filters.cf_filter.cffilter`.
///
/// # Errors
///
/// Returns [`SoError`] if `low < 2.0`, `high <= low`, `x.len() < 4`, or inputs are non-finite.
pub fn cf_filter(x: &[f64], low: f64, high: f64, drift: bool) -> SoResult<TrendCycleResult> {
    validate_positive("low", low)?;
    validate_positive("high", high)?;
    if low < 2.0 || high <= low {
        return Err(SoError::InvalidInput(format!(
            "cf_filter requires 2.0 <= low < high, got low={low}, high={high}"
        )));
    }
    validate_series("cf_filter", x, 4)?;

    let n = x.len();
    let x_adj: Vec<f64> = if drift {
        let slope = (x[n - 1] - x[0]) / ((n - 1) as f64);
        x.iter()
            .enumerate()
            .map(|(t, &v)| v - slope * (t as f64))
            .collect()
    } else {
        x.to_vec()
    };

    let w_low = 2.0 * PI / high;
    let w_high = 2.0 * PI / low;
    let mut b = Vec::with_capacity(n);
    b.push((w_high - w_low) / PI);
    for j in 1..n {
        let jf = j as f64;
        b.push(((w_high * jf).sin() - (w_low * jf).sin()) / (PI * jf));
    }

    // Prefix sums of b[1..] so partial sums sum_{j=1}^m b[j] are O(1).
    let mut pref = vec![0.0_f64; n];
    for j in 1..n {
        pref[j] = pref[j - 1] + b[j];
    }

    let mut cycle = Vec::with_capacity(n);
    for t in 0..n {
        let mut acc = NeumaierSum::new();
        if t == 0 {
            acc.add(0.5 * b[0] * x_adj[0]);
            for s in 1..(n - 1) {
                acc.add(b[s] * x_adj[s]);
            }
            let w_end = -0.5 * b[0] - pref[n - 2];
            acc.add(w_end * x_adj[n - 1]);
        } else if t == n - 1 {
            let w_start = -0.5 * b[0] - pref[n - 2];
            acc.add(w_start * x_adj[0]);
            for s in 1..(n - 1) {
                acc.add(b[n - 1 - s] * x_adj[s]);
            }
            acc.add(0.5 * b[0] * x_adj[n - 1]);
        } else {
            let w_start = -0.5 * b[0] - pref[t - 1];
            let w_end = -0.5 * b[0] - pref[n - 2 - t];
            acc.add(w_start * x_adj[0]);
            for (s, &xs) in x_adj.iter().enumerate().take(n - 1).skip(1) {
                let d = t.abs_diff(s);
                acc.add(b[d] * xs);
            }
            acc.add(w_end * x_adj[n - 1]);
        }
        cycle.push(acc.sum());
    }

    let trend: Vec<f64> = x
        .iter()
        .zip(cycle.iter())
        .map(|(&xi, &ci)| xi - ci)
        .collect();
    Ok(TrendCycleResult { trend, cycle })
}

/// Output of [`hamilton_filter`] (Hamilton 2018 regression-based trend-cycle filter).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HamiltonFilterResult {
    /// Estimated trend component (fitted regression values for `t >= start_index`).
    pub trend: Vec<f64>,
    /// Estimated cyclical component (regression residuals for `t >= start_index`).
    pub cycle: Vec<f64>,
    /// Fitted OLS coefficients `[intercept, beta_0, ..., beta_{p-1}]`.
    pub coefficients: Vec<f64>,
    /// Index in the original series corresponding to `trend[0]` and `cycle[0]` (`h + p - 1`).
    pub start_index: usize,
}

/// Hamilton (2018) regression filter: regresses $y_{t+h}$ on a constant and
/// $y_t, y_{t-1}, \dots, y_{t-p+1}$ via rank-revealing QR OLS.
///
/// Standard quarterly defaults are `h = 8, p = 4`.
///
/// # Errors
///
/// Returns [`SoError`] if `h == 0`, `p == 0`, `x` is non-finite, or `x.len() <= h + 2 * p + 1`.
pub fn hamilton_filter(x: &[f64], h: usize, p: usize) -> SoResult<HamiltonFilterResult> {
    if h == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "hamilton_filter requires h >= 1 and p >= 1, got h={h}, p={p}"
        )));
    }
    let start_index = h + p - 1;
    validate_series("hamilton_filter", x, start_index + p + 2)?;
    let n_eff = x.len() - start_index;
    let y = &x[start_index..];
    let design = Mat::from_fn(n_eff, p + 1, |row, col| {
        if col == 0 {
            1.0
        } else {
            let t_base = (p - 1) + row;
            x[t_base + 1 - col]
        }
    });

    let fit = OlsModel::fit(design.as_ref(), y, None)?;
    Ok(HamiltonFilterResult {
        trend: fit.fitted,
        cycle: fit.residuals,
        coefficients: fit.coefficients,
        start_index,
    })
}

/// One-sided power spectral density estimate returned by [`periodogram`] and [`welch_psd`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectralDensity {
    /// Normalized frequencies $f_k = k / M \in [0, 0.5]$ (assuming unit sampling rate $f_s = 1$).
    pub frequencies: Vec<f64>,
    /// One-sided power spectral density $P_{xx}(f_k)$.
    pub psd: Vec<f64>,
}

/// Compute the one-sided demeaned periodogram via `so_special::rfft` matching
/// `scipy.signal.periodogram(x, fs=1.0, detrend='constant', scaling='density')`.
///
/// # Errors
///
/// Returns [`SoError`] if `x` has fewer than 2 finite elements.
pub fn periodogram(x: &[f64]) -> SoResult<SpectralDensity> {
    validate_series("periodogram", x, 2)?;
    let n = x.len();
    let m = mean_slice(x);
    let centered: Vec<f64> = x.iter().map(|&v| v - m).collect();
    let spec = rfft(&centered);
    let nf = n as f64;
    let n_bins = spec.len();
    let is_even = n.is_multiple_of(2);

    let mut frequencies = Vec::with_capacity(n_bins);
    let mut psd = Vec::with_capacity(n_bins);
    for (k, z) in spec.iter().enumerate() {
        frequencies.push((k as f64) / nf);
        let scale = if k == 0 || (is_even && k + 1 == n_bins) {
            1.0
        } else {
            2.0
        };
        psd.push(scale * z.norm_sqr() / nf);
    }
    Ok(SpectralDensity { frequencies, psd })
}

/// Compute Welch's (1967) overlapped-segment Hann-windowed one-sided power spectral density
/// via `so_special::rfft`, matching `scipy.signal.welch(x, fs=1.0, window='hann', scaling='density')`.
///
/// # Errors
///
/// Returns [`SoError`] if `nperseg < 2`, `noverlap >= nperseg`, `x.len() < nperseg`,
/// or `x` contains non-finite values.
pub fn welch_psd(x: &[f64], nperseg: usize, noverlap: usize) -> SoResult<SpectralDensity> {
    if nperseg < 2 {
        return Err(SoError::InvalidInput(format!(
            "welch_psd requires nperseg >= 2, got {nperseg}"
        )));
    }
    if noverlap >= nperseg {
        return Err(SoError::InvalidInput(format!(
            "welch_psd requires noverlap ({noverlap}) < nperseg ({nperseg})"
        )));
    }
    validate_series("welch_psd", x, nperseg)?;

    let step = nperseg - noverlap;
    let nf = nperseg as f64;
    // Periodic Hann window matching SciPy's `get_window('hann', nperseg, fftbins=True)`.
    let window: Vec<f64> = (0..nperseg)
        .map(|j| 0.5 * (1.0 - (2.0 * PI * (j as f64) / nf).cos()))
        .collect();
    let win_power = safe_norm_sq(&window)?;
    if win_power <= 1e-300 {
        return Err(SoError::NumericalInstability(
            "welch_psd window has zero power".to_owned(),
        ));
    }

    let n_bins = nperseg / 2 + 1;
    let mut accum = vec![0.0_f64; n_bins];
    let mut seg_buf = vec![0.0_f64; nperseg];
    let mut n_segs = 0usize;

    let mut start = 0usize;
    while start + nperseg <= x.len() {
        let seg = &x[start..(start + nperseg)];
        let m = mean_slice(seg);
        for ((slot, &v), &w) in seg_buf.iter_mut().zip(seg.iter()).zip(window.iter()) {
            *slot = (v - m) * w;
        }
        let spec = rfft(&seg_buf);
        for (acc_slot, z) in accum.iter_mut().zip(spec.iter()) {
            *acc_slot += z.norm_sqr();
        }
        n_segs += 1;
        start += step;
    }

    let is_even = nperseg.is_multiple_of(2);
    let denom = (n_segs as f64) * win_power;
    let mut frequencies = Vec::with_capacity(n_bins);
    let mut psd = Vec::with_capacity(n_bins);
    for (k, &val) in accum.iter().enumerate() {
        frequencies.push((k as f64) / nf);
        let scale = if k == 0 || (is_even && k + 1 == n_bins) {
            1.0
        } else {
            2.0
        };
        psd.push(scale * val / denom);
    }

    Ok(SpectralDensity { frequencies, psd })
}
